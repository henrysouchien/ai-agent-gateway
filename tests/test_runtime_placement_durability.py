"""A replacement or idle stop of a live placed runtime waits for its whole desk to be on the replica."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from agent_gateway import runtime_placement
from agent_gateway.desk_durability import DeskDurable, DeskNotDurable, desk_durability_socket_path
from agent_gateway.runtime_placement import (
  RUNTIME_UNRESPONSIVE_PROBES, RUNTIME_UNRESPONSIVE_WINDOW_SECONDS, LocalProcessRuntimeBackend, RuntimeBusy,
  RuntimePlacement, pid_birth_token,
)
from hank_model_transport.user_runtime_credentials import DeskReplica, UserRuntimeIdentity

_CHECKOUT = Path(__file__).resolve().parents[3]

ORG_KEY = "placement-test-org-authority-at-least-32-bytes"
IDENTITY = UserRuntimeIdentity(
  slug="alice",
  email="alice@example.test", risk_user_id=17, role="invite", capabilities=("research",),
)
APPROVALS_EGRESS_URL = "http://127.0.0.1:18350/egress/approvals"


def _desk(tmp_path: Path) -> DeskReplica:
  return DeskReplica(
    url=str(tmp_path / "replicas"), aws_access_key_id=None, aws_secret_access_key=None,
    aws_session_token=None, expires_at=None,
  )


def _backend(tmp_path: Path, *, litestream: str | None) -> LocalProcessRuntimeBackend:
  return LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path / "placements", org_claim_key=ORG_KEY, litestream_bin=litestream,
    extra_env={"HANK_APPROVALS_EGRESS_URL": APPROVALS_EGRESS_URL}, stop_grace=5.0,
  )


class _Live:
  """A backend holding one placement whose runtime is a real process in its own group."""

  def __init__(self, tmp_path: Path, *, litestream: str | None) -> None:
    self.tmp_path = tmp_path
    self.backend = _backend(tmp_path, litestream=litestream)
    self.process = subprocess.Popen(
      [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True,
    )
    self.backend._processes["17"] = self.process
    bundle = self.backend._mint_bundle("17", IDENTITY, _desk(tmp_path), 1)
    self.placement = self.backend.store.upsert(RuntimePlacement(
      storage_id="17", url="http://127.0.0.1:1", state="ready", backend="local-process",
      handle=str(self.process.pid), handle_birth=pid_birth_token(self.process.pid) or None,
      bundle_path=str(bundle), generation=1, started_at=time.time(), updated_at=time.time(),
    ))
    self.desk = self.backend.placement_root / "17" / "user-data" / "users" / "17"
    (self.desk / "workspace").mkdir(parents=True)
    (self.desk / "workspace" / "note.md").write_bytes(b"x" * 1000)

  def close(self) -> None:
    if self.process.poll() is None:
      os.killpg(self.process.pid, signal.SIGKILL)
    self.process.wait()


@pytest.fixture
def live(tmp_path: Path) -> Iterator[_Live]:
  runtime = _Live(tmp_path, litestream="/unused/litestream")
  try:
    yield runtime
  finally:
    runtime.close()


def test_a_replacement_stop_flushes_the_whole_desk_before_it_signals_the_runtime(
  live: _Live, monkeypatch: pytest.MonkeyPatch,
) -> None:
  seen: list[tuple[Path, int, bool]] = []

  def flush(socket_path: Path, *, desk_bytes: int) -> DeskDurable:
    seen.append((socket_path, desk_bytes, live.process.poll() is None))
    return DeskDurable(1, {})

  monkeypatch.setattr(runtime_placement, "flush_desk_durable", flush)
  stopped = live.backend.stop(live.placement, require_durable=True)
  assert stopped.state == "stopped"
  assert seen == [(desk_durability_socket_path(live.backend.placement_root / "17"), 1000, True)]
  assert live.process.poll() is not None


def test_a_refused_flush_defers_the_stop_and_leaves_the_runtime_and_its_row_untouched(
  live: _Live, monkeypatch: pytest.MonkeyPatch,
) -> None:
  def refuse(*_args: Any, **_kwargs: Any) -> DeskDurable:
    raise DeskNotDurable("the replica is behind", epoch=1)

  monkeypatch.setattr(runtime_placement, "flush_desk_durable", refuse)
  with pytest.raises(DeskNotDurable, match="the replica is behind"):
    live.backend.stop(live.placement, require_durable=True)
  assert live.process.poll() is None
  assert live.backend.store.get("17") == live.placement
  assert live.backend._processes["17"] is live.process


def test_a_replacement_is_deferred_with_the_original_runtime_intact(
  live: _Live, monkeypatch: pytest.MonkeyPatch,
) -> None:
  def refuse(*_args: Any, **_kwargs: Any) -> DeskDurable:
    raise DeskNotDurable("no reply from the desk replica (TimeoutError)")

  monkeypatch.setattr(runtime_placement, "flush_desk_durable", refuse)
  monkeypatch.setattr(
    live.backend, "start", lambda *_args: pytest.fail("a deferred replacement must not start a runtime"),
  )
  with pytest.raises(DeskNotDurable):
    live.backend.replace(live.placement)
  assert live.process.poll() is None
  assert live.backend.store.get("17") == live.placement  # not marked replaced


def test_start_over_a_runtime_that_must_be_replaced_defers_when_its_desk_is_not_durable(
  live: _Live, monkeypatch: pytest.MonkeyPatch,
) -> None:
  def refuse(*_args: Any, **_kwargs: Any) -> DeskDurable:
    raise DeskNotDurable("refused")

  monkeypatch.setattr(runtime_placement, "flush_desk_durable", refuse)
  # A live runtime that never answers its health check must be replaced only once its silence spans the
  # window (`_reuse_ready_placement`): sign-ins before that are refused busy; the one that meets it replaces.
  monkeypatch.setattr(live.backend, "health", lambda _placement: False)
  clock = [0.0]
  monkeypatch.setattr(live.backend, "_clock", lambda: clock[0])
  monkeypatch.setattr(live.backend, "_sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
  for _ in range(RUNTIME_UNRESPONSIVE_PROBES - 1):
    with pytest.raises(RuntimeBusy):
      live.backend.start("17", IDENTITY, _desk(live.tmp_path))
    clock[0] += RUNTIME_UNRESPONSIVE_WINDOW_SECONDS
  with pytest.raises(DeskNotDurable):
    live.backend.start("17", IDENTITY, _desk(live.tmp_path))
  assert live.process.poll() is None


def test_an_ordinary_stop_does_not_ask_for_the_barrier(live: _Live, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(
    runtime_placement, "flush_desk_durable", lambda *_args, **_kwargs: pytest.fail("a plain stop is not deferred"),
  )
  assert live.backend.stop(live.placement).state == "stopped"
  assert live.process.poll() is not None


def test_a_runtime_that_has_already_exited_has_nothing_to_flush_and_stops(
  live: _Live, monkeypatch: pytest.MonkeyPatch,
) -> None:
  os.killpg(live.process.pid, signal.SIGKILL)
  live.process.wait()
  monkeypatch.setattr(
    runtime_placement, "flush_desk_durable", lambda *_args, **_kwargs: pytest.fail("no live runtime to ask"),
  )
  assert live.backend.stop(live.placement, require_durable=True).state == "stopped"


def test_a_backend_without_litestream_has_no_channel_and_never_defers(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  runtime = _Live(tmp_path, litestream=None)
  try:
    monkeypatch.setattr(
      runtime_placement, "flush_desk_durable", lambda *_args, **_kwargs: pytest.fail("there is no replica"),
    )
    assert runtime.backend.stop(runtime.placement, require_durable=True).state == "stopped"
  finally:
    runtime.close()


class _Spawned(Exception):
  pass


@pytest.mark.parametrize("litestream", ["/opt/litestream", None])
def test_desk_sync_is_told_the_channel_socket_only_where_litestream_runs(
  litestream: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  backend = _backend(tmp_path, litestream=litestream)
  restored = subprocess.CompletedProcess([], 0, stdout='{"epoch": 1}', stderr="")
  monkeypatch.setattr(backend, "_run_restore", lambda *_args: restored)
  commands: list[list[str]] = []

  def spawn(_storage_id: str, command: list[str], _environ: Any) -> None:
    commands.append(command)
    raise _Spawned

  monkeypatch.setattr(backend, "_spawn", spawn)
  with pytest.raises(_Spawned):
    backend.start("17", IDENTITY, _desk(tmp_path))
  command = commands[0]
  if litestream is None:
    assert "--durability-socket" not in command
    return
  socket_path = desk_durability_socket_path(backend.placement_root / "17")
  assert command[command.index("--durability-socket") + 1] == str(socket_path)
  assert command.index("--durability-socket") < command.index("--exec")
