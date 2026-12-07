from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent_gateway.autonomous_runner import NamedRefusal

from .test_autonomous_runner import (
  HMAC_KEY,
  SlowFakeProcess,
  USER_EMAIL,
  USER_ID,
  _APPROVED_CONTINUATION,
  _read_manifest,
  _registry,
  _write_manifest,
)


def test_f3_typed_interrupted_event_without_reaped_exit_rehydrates_instead_of_declining(
  tmp_path: Path,
) -> None:
  """Crash after parent appends typed interrupted terminal event but before committing exit_code."""
  task_id = "bg_3"
  _write_manifest(
    tmp_path,
    task_id=task_id,
    state="running",
    exit_code=None,
    completed_at=None,
    error=None,
    terminal_reason=None,
  )
  events_path = tmp_path / f"{task_id}.events.jsonl"
  events_path.write_text(
    json.dumps(
      {
        "type": "stream_complete",
        "terminal_disposition": "interrupted",
        "reason": "writer_lease_already_held",
        "terminal_reason": "writer_lease_already_held",
        "timestamp": 1700000005.0,
      }
    )
    + "\n",
    encoding="utf-8",
  )

  rehydrated = _registry(tmp_path)

  assert task_id in rehydrated._tasks, f"run was declined: {rehydrated._declined_runs}"
  record = rehydrated._tasks[task_id]
  assert record.state == "interrupted"
  assert record.terminal_reason == "writer_lease_already_held"
  assert record.exit_code is None
  assert record.error is not None
  assert "without a committed process exit" in record.error


def test_f2_restart_reconciles_parked_parent_from_launched_approval_successor(
  tmp_path: Path,
) -> None:
  """Crash after approval successor commits running (delivered launch), before parent updates resumed_as/continued."""
  from agent_gateway.autonomous_run_store import (
    AutonomousRunStore,
    LaunchCause,
    Reserved,
  )
  from agent_gateway.artifact_paths import autonomous_run_store_path

  approval_id = str(_APPROVED_CONTINUATION["approval_id"])
  _write_manifest(
    tmp_path,
    task_id="bg_10",
    state="awaiting_approval",
    exit_code=0,
    completed_at=None,
    resumed_as=[],
    approval_continuation=dict(_APPROVED_CONTINUATION),
  )
  store = AutonomousRunStore(autonomous_run_store_path(tmp_path))
  starting_payload = {
    "manifest_version": 6,
    "task_id": "bg_11",
    "control_run_id": "bg_11",
    "session_id": "bg_11",
    "user_id": USER_ID,
    "owner_user_id": USER_ID,
    "user_email": USER_EMAIL,
    "role": "owner",
    "profile": "analyst",
    "mode": "task",
    "task": "continue",
    "state": "starting",
    "started_at": 1700000100.0,
    "resumed_from": "bg_10",
    "resumed_approval_id": approval_id,
    "resumed_as": [],
  }
  reserved = store.reserve_launch(USER_ID, starting_payload, LaunchCause.approval(approval_id))
  assert isinstance(reserved, Reserved)
  store.begin_handoff(reserved.launch_id)
  store.finish_handoff(reserved.launch_id, {**starting_payload, "state": "running"})

  rehydrated = _registry(tmp_path)

  parent = rehydrated._tasks["bg_10"]
  assert parent.state == "continued"
  assert parent.completed_at is not None
  assert parent.resumed_as == ["bg_11"]
  persisted_parent = _read_manifest(tmp_path, "bg_10")
  assert persisted_parent["state"] == "continued"
  assert persisted_parent["resumed_as"] == ["bg_11"]
  assert persisted_parent["completed_at"] is not None


def test_f2_restart_does_not_mark_parent_continued_from_unlaunched_starting_successor(
  tmp_path: Path,
) -> None:
  """A merely reserved starting successor row that never reached delivered must not close the parent."""
  from agent_gateway.autonomous_run_store import (
    AutonomousRunStore,
    LaunchCause,
    Reserved,
    StoredLaunch,
  )
  from agent_gateway.artifact_paths import autonomous_run_store_path

  approval_id = str(_APPROVED_CONTINUATION["approval_id"])
  _write_manifest(
    tmp_path,
    task_id="bg_12",
    state="awaiting_approval",
    exit_code=0,
    completed_at=None,
    resumed_as=[],
    approval_continuation=dict(_APPROVED_CONTINUATION),
  )
  store = AutonomousRunStore(autonomous_run_store_path(tmp_path))
  starting_payload = {
    "manifest_version": 6,
    "task_id": "bg_13",
    "control_run_id": "bg_13",
    "session_id": "bg_13",
    "user_id": USER_ID,
    "owner_user_id": USER_ID,
    "user_email": USER_EMAIL,
    "role": "owner",
    "profile": "analyst",
    "mode": "task",
    "task": "continue",
    "state": "starting",
    "started_at": 1700000200.0,
    "resumed_from": "bg_12",
    "resumed_approval_id": approval_id,
    "resumed_as": [],
  }
  reserved = store.reserve_launch(USER_ID, starting_payload, LaunchCause.approval(approval_id))
  assert isinstance(reserved, Reserved)

  rehydrated = _registry(tmp_path)

  parent = rehydrated._tasks["bg_12"]
  assert parent.state == "awaiting_approval"
  assert parent.resumed_as == []
  assert parent.completed_at is None
  launch = rehydrated.launch_for(USER_ID, LaunchCause.approval(approval_id))
  assert isinstance(launch, StoredLaunch)
  assert launch.phase != "delivered"


def test_f5_cancel_during_starting_before_spawn_prevents_handoff_without_runtime_error(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """Cancel arriving while start() is suspended at spawn must not raise RuntimeError or orphan cancel_window_open."""
  from agent_gateway import autonomous_runner

  spawn_entered = asyncio.Event()
  allow_spawn = asyncio.Event()
  process = SlowFakeProcess()

  async def gated_exec(*args, **kwargs):
    _ = args, kwargs
    spawn_entered.set()
    await allow_spawn.wait()
    return process

  def _fake_signal(pgid: int, sig: int) -> None:
    _ = pgid
    process.returncode = -int(sig)

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", gated_exec)
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", _fake_signal)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)

  async def _exercise() -> None:
    registry = _registry(tmp_path)
    start_task = asyncio.create_task(
      registry.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="summarize",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )
    await spawn_entered.wait()
    assert len(registry._tasks) == 1
    task_id = next(iter(registry._tasks))
    record = registry._tasks[task_id]
    assert record.state == "starting"
    assert record.proc is None
    assert record.reaper_task is None

    cancel_task = asyncio.create_task(registry.cancel(task_id))
    await asyncio.sleep(0)
    allow_spawn.set()

    cancel_payload = await cancel_task
    assert cancel_payload["state"] == "killed"
    assert record.cancel_window_open is False

    with pytest.raises(NamedRefusal) as exc_info:
      await start_task
    assert exc_info.value.code == "run_cancelled"
    assert task_id not in registry._tasks

  asyncio.run(_exercise())
