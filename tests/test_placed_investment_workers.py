"""Unit tests for per-placement investment capability worker startup and teardown."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_gateway.runtime_placement import LocalProcessRuntimeBackend


def test_placed_investment_workers_use_desk_state_and_stop_cleanly(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  checkout = tmp_path / "ai-excel-addin"
  child_script = checkout / "scripts" / "local_gateway_python_child.py"
  child_script.parent.mkdir(parents=True, exist_ok=True)
  child_script.write_text("# stub\n", encoding="utf-8")

  backend = LocalProcessRuntimeBackend(
    placement_root=tmp_path / "placements",
    org_claim_key="k" * 32,
    checkout=checkout,
    python=str(tmp_path / "venv" / "bin" / "python3"),
  )

  spawned: list[dict[str, Any]] = []
  terminated: list[int] = []
  next_pid = 61000

  class _FakeProc:
    def __init__(self, pid: int) -> None:
      self.pid = pid

    def poll(self) -> int | None:
      return None

  def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
    nonlocal next_pid
    next_pid += 1
    spawned.append({"cmd": list(cmd), "env": dict(kwargs["env"]), "cwd": kwargs["cwd"]})
    return _FakeProc(next_pid)

  monkeypatch.setattr("agent_gateway.runtime_placement.subprocess.Popen", fake_popen)
  monkeypatch.setattr(
    backend,
    "_terminate",
    lambda pid, process=None, *, expected_birth=None: terminated.append(pid) or True,
  )

  desk_state = tmp_path / "placements" / "2" / "user-data" / "users" / "2" / "investment-tools"
  log_dir = tmp_path / "placements" / "2" / "logs"
  log_dir.mkdir(parents=True, exist_ok=True)
  environ = {
    "GATEWAY_LOG_DIR": str(log_dir),
    "INVESTMENT_TOOLS_STATE_DIR": str(desk_state),
    "LOCAL_GATEWAY_RUNTIME_ROOT": str(tmp_path / "runtime"),
    "LOCAL_GATEWAY_RUNTIME_VERSION_ROOT": str(tmp_path / "runtime" / "versions" / "v1"),
    "HANK_PLACEMENT_EPOCH_TOKEN": "epoch-tok-2",
    "HANK_MODEL_PRESET": "dev",
  }

  backend._start_investment_workers("2", environ)

  assert len(spawned) == 2
  assert spawned[0]["cmd"][-1] == "investment-capability-worker"
  assert spawned[1]["cmd"][-1] == "investment-capability-worker-quant"
  assert "INVESTMENT_CAPABILITY_BIND_JSON" not in spawned[0]["env"]
  import json
  quant_bind = json.loads(spawned[1]["env"]["INVESTMENT_CAPABILITY_BIND_JSON"])
  assert quant_bind["capability_id"] == "investment.quant_worker"
  assert quant_bind["model_key"] == "ollama_cloud.deepseek-v4-1-flash"
  assert quant_bind["provider"] == "ollama_cloud"
  for item in spawned:
    assert item["env"]["INVESTMENT_TOOLS_STATE_DIR"] == str(desk_state)
    assert item["env"]["HANK_PLACEMENT_EPOCH_TOKEN"] == "epoch-tok-2"
    assert item["cwd"] == checkout.resolve()

  backend._stop_investment_workers("2")
  assert terminated == [61001, 61002]
  assert "2" not in backend._worker_processes
  assert "2" not in backend._worker_lifelines


def test_placed_investment_workers_noop_without_runtime_root(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  checkout = tmp_path / "ai-excel-addin"
  child_script = checkout / "scripts" / "local_gateway_python_child.py"
  child_script.parent.mkdir(parents=True, exist_ok=True)
  child_script.write_text("# stub\n", encoding="utf-8")

  backend = LocalProcessRuntimeBackend(
    placement_root=tmp_path / "placements",
    org_claim_key="k" * 32,
    checkout=checkout,
    python=str(tmp_path / "venv" / "bin" / "python3"),
  )

  called = False

  def fail_popen(*_args: Any, **_kwargs: Any) -> Any:
    nonlocal called
    called = True
    raise AssertionError("Popen must not be called without LOCAL_GATEWAY_RUNTIME_ROOT")

  monkeypatch.setattr("agent_gateway.runtime_placement.subprocess.Popen", fail_popen)
  backend._start_investment_workers("2", {"INVESTMENT_TOOLS_STATE_DIR": str(tmp_path / "inv")})
  assert not called
