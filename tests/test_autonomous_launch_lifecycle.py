"""Comprehensive lifecycle tests for w-0c06f8 (autonomous run launch & cancellation lifecycles).

Covers:
- Exhaustive pure transition tables: ``next_launch_phase`` and ``next_occurrence_phase``.
- ``AutonomousRunStore`` atomic launch operations, unique indexes, and legacy backfill.
- Startup closer ``close_abandoned_launches`` (lease released / held / absent, uncleaned abort, flock skip).
- Real ``AutonomousRegistry.start`` + ``stop_run`` races: cancel before handoff, repeat cancel
  during cleanup, shutdown in reserved, cancel during drain, child exit during drain, publish
  failure after delivery, and concurrent same-cause reservations.
- ``AgentRunScheduleStore`` + ``AgentRunScheduleRunner``: multi-owner same schedule_id, concurrent
  flock serialization, tombstone on delete during claim, retime preservation, legacy claim -> unknown,
  and schedule shutdown mid-fire no-double-launch.
- ``api.jobs.run_owner.ControlPlaneRunOwner.reconcile`` alignment with ``launch_of``.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from agent_gateway.artifact_paths import autonomous_run_store_path
from agent_gateway.autonomous_run_store import (
  AlreadyLaunched,
  Applied,
  AutonomousRunStore,
  FINAL_LAUNCH_PHASES,
  InvalidLaunchTransitionError,
  LAUNCH_EVENTS,
  LAUNCH_PHASES,
  LaunchCause,
  LaunchEvent,
  LaunchPhase,
  LegacyLaunches,
  Lost,
  NoLaunch,
  Reserved,
  StoredLaunch,
  next_launch_phase,
)
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_start import (
  DuplicateControlRunId,
  LaunchCauseAlreadyReserved,
)
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway.control_plane import schedules as schedules_module
from agent_gateway.control_plane.schedules import (
  AgentRunScheduleRunner,
  AgentRunScheduleStore,
  Claimed,
  InvalidOccurrenceTransitionError,
  NotClaimable,
  OCCURRENCE_EVENTS,
  OCCURRENCE_PHASES,
  OccurrenceApplied,
  OccurrenceEvent,
  OccurrenceLost,
  OccurrencePhase,
  next_occurrence_phase,
)
from agent_gateway.named_refusal import NamedRefusal
from agent_gateway.single_user_policy import SingleUserApprovalPolicy
from .test_autonomous_runner import (
  HMAC_KEY,
  USER_EMAIL,
  USER_ID,
  _registry,
)


def _starting_payload(
  task_id: str,
  *,
  control_run_id: str | None = None,
  owner_user_id: str = USER_ID,
  resumed_approval_id: str | None = None,
  owner_lease_path: Path | None = None,
  owner_lease_device: int | None = None,
  owner_lease_inode: int | None = None,
) -> dict[str, Any]:
  cid = control_run_id or task_id
  payload: dict[str, Any] = {
    "manifest_version": 6,
    "task_id": task_id,
    "control_run_id": cid,
    "session_id": task_id,
    "user_id": owner_user_id,
    "owner_user_id": owner_user_id,
    "user_email": USER_EMAIL,
    "role": "owner",
    "profile": "analyst",
    "mode": "task",
    "task": "analyze",
    "state": "starting",
    "started_at": 1700000000.0,
    "resumed_as": [],
  }
  if resumed_approval_id is not None:
    payload["resumed_approval_id"] = resumed_approval_id
  if owner_lease_path is not None:
    payload["owner_lease_path"] = str(owner_lease_path)
  if owner_lease_device is not None:
    payload["owner_lease_device"] = owner_lease_device
  if owner_lease_inode is not None:
    payload["owner_lease_inode"] = owner_lease_inode
  return payload


# ---------------------------------------------------------------------------
# 1. Exhaustive pure transition table tests
# ---------------------------------------------------------------------------


def test_next_launch_phase_exhaustive_table() -> None:
  expected: dict[tuple[Any, Any], str] = {
    (None, "reserve"): "reserved",
    ("reserved", "begin_handoff"): "handing",
    ("reserved", "abort"): "aborted",
    ("reserved", "restart_lease_released"): "aborted",
    ("reserved", "restart_lease_unprovable"): "unknown",
    ("handing", "finish_handoff"): "delivered",
    ("handing", "fail_handoff"): "unknown",
    ("handing", "restart_lease_released"): "unknown",
    ("handing", "restart_lease_unprovable"): "unknown",
  }
  all_phases: list[LaunchPhase | None] = [None, *[cast(LaunchPhase, p) for p in sorted(LAUNCH_PHASES)]]
  all_events: list[LaunchEvent] = [cast(LaunchEvent, e) for e in sorted(LAUNCH_EVENTS)]
  for phase in all_phases:
    for event in all_events:
      if (phase, event) in expected:
        assert next_launch_phase(phase, event) == expected[(phase, event)]
      else:
        with pytest.raises(InvalidLaunchTransitionError):
          next_launch_phase(phase, event)
  # Final phases refuse every event.
  for final_phase in FINAL_LAUNCH_PHASES:
    for event in all_events:
      with pytest.raises(InvalidLaunchTransitionError):
        next_launch_phase(cast(LaunchPhase, final_phase), event)


def test_next_occurrence_phase_exhaustive_table() -> None:
  expected: dict[tuple[Any, Any], str | None] = {
    (None, "claim"): "claimed",
    ("claimed", "launch_delivered"): "launched",
    ("claimed", "standing_lane_handled"): "handled",
    ("claimed", "launch_aborted"): "not_launched",
    ("claimed", "refused"): "not_launched",
    ("claimed", "schedule_unavailable"): "not_launched",
    ("claimed", "launch_unknown"): "unknown",
    ("claimed", "launch_legacy"): "unknown",
    ("claimed", "unprovable"): "unknown",
    ("claimed", "deferred"): None,
  }
  all_phases: list[OccurrencePhase | None] = [None, *[cast(OccurrencePhase, p) for p in sorted(OCCURRENCE_PHASES)]]
  all_events: list[OccurrenceEvent] = [cast(OccurrenceEvent, e) for e in sorted(OCCURRENCE_EVENTS)]
  for phase in all_phases:
    for event in all_events:
      if (phase, event) in expected:
        assert next_occurrence_phase(phase, event) == expected[(phase, event)]
      else:
        with pytest.raises(InvalidOccurrenceTransitionError):
          next_occurrence_phase(phase, event)


# ---------------------------------------------------------------------------
# 2. Run store atomic operations, uniqueness, max_seq, and legacy backfill
# ---------------------------------------------------------------------------


def test_run_store_launch_lifecycle_and_uniqueness(tmp_path: Path) -> None:
  store = AutonomousRunStore(tmp_path / "runs.sqlite3")
  cause = LaunchCause.schedule_occurrence("sched_1", "2026-01-01T00:00:00Z")

  # Reserve inserts launch + starting run atomically.
  res = store.reserve_launch("alice", _starting_payload("bg_0", owner_user_id="alice"), cause)
  assert isinstance(res, Reserved)
  assert res.launch.phase == "reserved"
  assert store.row("bg_0") is not None
  assert store.max_seq() == 0

  # Duplicate control_run_id or cause is refused while reserved.
  dup_id = store.reserve_launch("alice", _starting_payload("bg_1", control_run_id="bg_0", owner_user_id="alice"), LaunchCause.direct())
  assert isinstance(dup_id, AlreadyLaunched)
  assert dup_id.conflict == "run_id"

  dup_cause = store.reserve_launch("alice", _starting_payload("bg_1", owner_user_id="alice"), cause)
  assert isinstance(dup_cause, AlreadyLaunched)
  assert dup_cause.conflict == "cause"

  # Different owner with the SAME schedule_id and due_at succeeds.
  other_owner = store.reserve_launch("bob", _starting_payload("bg_1", owner_user_id="bob"), cause)
  assert isinstance(other_owner, Reserved)

  # Abort frees both control_run_id and cause, deletes starting run row, but max_seq keeps bg_0!
  aborted = store.abort_launch(res.launch_id, reason="cancelled")
  assert isinstance(aborted, Applied)
  assert aborted.launch.phase == "aborted"
  assert aborted.launch.abort_reason == "cancelled"
  assert store.row("bg_0") is None
  assert store.max_seq() == 1  # bg_1 still exists
  assert store.mark_launch_cleaned(res.launch_id) is True

  # Now alice can reserve the same cause and control_run_id again with a new task_id.
  res2 = store.reserve_launch("alice", _starting_payload("bg_2", control_run_id="bg_0", owner_user_id="alice"), cause)
  assert isinstance(res2, Reserved)
  assert isinstance(store.begin_handoff(res2.launch_id), Applied)
  # Abort after begin_handoff loses the race.
  lost_abort = store.abort_launch(res2.launch_id, reason="cancelled")
  assert isinstance(lost_abort, Lost)
  assert lost_abort.current is not None and lost_abort.current.phase == "handing"

  # finish_handoff atomically commits delivered + running.
  running_payload = {**_starting_payload("bg_2", control_run_id="bg_0", owner_user_id="alice"), "state": "running"}
  finished = store.finish_handoff(res2.launch_id, running_payload)
  assert isinstance(finished, Applied)
  assert finished.launch.phase == "delivered"
  row = store.row("bg_2")
  assert row is not None and row.state == "running"

  # fail_handoff on handing -> unknown, run row left starting.
  assert isinstance(store.begin_handoff(other_owner.launch_id), Applied)
  failed = store.fail_handoff(other_owner.launch_id)
  assert isinstance(failed, Applied)
  assert failed.launch.phase == "unknown"
  bob_row = store.row("bg_1")
  assert bob_row is not None and bob_row.state == "starting"


def test_backfill_over_two_old_approval_successors_succeeds_and_neither_relaunches(tmp_path: Path) -> None:
  db_path = autonomous_run_store_path(tmp_path)
  store = AutonomousRunStore(db_path)
  approval_id = "apr_legacy_dup"
  # Insert two old successor rows directly into autonomous_runs (simulating pre-migration DB).
  assert store.insert(
    {**_starting_payload("bg_1", resumed_approval_id=approval_id), "state": "completed"}
  )
  assert store.insert(
    {**_starting_payload("bg_2", resumed_approval_id=approval_id), "state": "failed"}
  )
  # Re-open triggers backfill over both rows without unique-index failure.
  reopened = AutonomousRunStore(db_path)
  found = reopened.launch_for(USER_ID, LaunchCause.approval(approval_id))
  assert isinstance(found, LegacyLaunches)
  assert set(found.runs) == {"bg_1", "bg_2"}
  assert all(item.phase == "legacy" for item in found.launches)


# ---------------------------------------------------------------------------
# 3. Startup closer: close_abandoned_launches
# ---------------------------------------------------------------------------


def test_startup_closer_handles_released_held_unprovable_and_uncleaned_aborts(tmp_path: Path) -> None:
  db_path = autonomous_run_store_path(tmp_path)
  store = AutonomousRunStore(db_path)

  # (a) reserved + lease released on this host -> aborted(launcher_gone) + starting row deleted.
  lease_released = tmp_path / "bg_0.owner.lock"
  lease_released.write_bytes(b"")
  os.chmod(lease_released, 0o600)
  st_rel = lease_released.stat()
  r_rel = store.reserve_launch(
    USER_ID,
    _starting_payload(
      "bg_0",
      owner_lease_path=lease_released,
      owner_lease_device=st_rel.st_dev,
      owner_lease_inode=st_rel.st_ino,
    ),
    LaunchCause.schedule_occurrence("sched_rel", "2026-01-01T00:00:00Z"),
  )
  assert isinstance(r_rel, Reserved)

  # (b) reserved + absent lease (new root) -> unknown, row preserved.
  r_abs = store.reserve_launch(
    USER_ID,
    _starting_payload(
      "bg_1",
      owner_lease_path=tmp_path / "missing.owner.lock",
      owner_lease_device=1,
      owner_lease_inode=2,
    ),
    LaunchCause.schedule_occurrence("sched_abs", "2026-01-01T00:00:00Z"),
  )
  assert isinstance(r_abs, Reserved)

  # (c) handing + lease released -> unknown, row preserved.
  lease_handing = tmp_path / "bg_2.owner.lock"
  lease_handing.write_bytes(b"")
  os.chmod(lease_handing, 0o600)
  st_hand = lease_handing.stat()
  r_hand = store.reserve_launch(
    USER_ID,
    _starting_payload(
      "bg_2",
      owner_lease_path=lease_handing,
      owner_lease_device=st_hand.st_dev,
      owner_lease_inode=st_hand.st_ino,
    ),
    LaunchCause.schedule_occurrence("sched_hand", "2026-01-01T00:00:00Z"),
  )
  assert isinstance(r_hand, Reserved)
  assert isinstance(store.begin_handoff(r_hand.launch_id), Applied)

  # (d) reserved + lease still held -> no transition yet.
  lease_held = tmp_path / "bg_3.owner.lock"
  held_fd = os.open(lease_held, os.O_RDWR | os.O_CREAT, 0o600)
  fcntl.flock(held_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  st_held = os.fstat(held_fd)
  r_held = store.reserve_launch(
    USER_ID,
    _starting_payload(
      "bg_3",
      owner_lease_path=lease_held,
      owner_lease_device=st_held.st_dev,
      owner_lease_inode=st_held.st_ino,
    ),
    LaunchCause.schedule_occurrence("sched_held", "2026-01-01T00:00:00Z"),
  )
  assert isinstance(r_held, Reserved)

  # (e) aborted with cleaned_at=None and leftover scratch files -> closer cleans files & sets cleaned_at.
  r_abort = store.reserve_launch(USER_ID, _starting_payload("bg_4"), LaunchCause.direct())
  assert isinstance(r_abort, Reserved)
  assert isinstance(store.abort_launch(r_abort.launch_id, reason="cancelled"), Applied)
  orphan_events = tmp_path / "bg_4.events.jsonl"
  orphan_events.write_text("{}\n", encoding="utf-8")

  try:
    reg = _registry(tmp_path)

    l_rel = reg._run_store.launch_by_id(r_rel.launch_id)
    assert l_rel is not None and l_rel.phase == "aborted" and l_rel.abort_reason == "launcher_gone"
    assert l_rel.cleaned_at is not None
    assert reg._run_store.row("bg_0") is None

    l_abs = reg._run_store.launch_by_id(r_abs.launch_id)
    assert l_abs is not None and l_abs.phase == "unknown"
    assert reg._run_store.row("bg_1") is not None

    l_hand = reg._run_store.launch_by_id(r_hand.launch_id)
    assert l_hand is not None and l_hand.phase == "unknown"
    assert reg._run_store.row("bg_2") is not None

    l_held = reg._run_store.launch_by_id(r_held.launch_id)
    assert l_held is not None and l_held.phase == "reserved"

    l_abort = reg._run_store.launch_by_id(r_abort.launch_id)
    assert l_abort is not None and l_abort.cleaned_at is not None
    assert not orphan_events.exists()
  finally:
    fcntl.flock(held_fd, fcntl.LOCK_UN)
    os.close(held_fd)


# ---------------------------------------------------------------------------
# 4. Real start() + stop_run() races
# ---------------------------------------------------------------------------


class _ControllableProc:
  """Minimal fake subprocess whose stdin drain and exit are controlled by asyncio.Events."""

  def __init__(
    self,
    *,
    drain_entered: asyncio.Event | None = None,
    drain_release: asyncio.Event | None = None,
    drain_error: BaseException | None = None,
    exit_during_drain: bool = False,
  ) -> None:
    self.pid = 424242
    self.returncode: int | None = None
    self._exit_event = asyncio.Event()
    self.written: list[bytes] = []
    self.closed = False
    self._drain_entered = drain_entered
    self._drain_release = drain_release
    self._drain_error = drain_error
    self._exit_during_drain = exit_during_drain
    self.stdin = self._Stdin(self)
    self.stderr = self._Stderr()
    self._held_fds: list[int] = []

  def hold_pass_fds(self, pass_fds: Any) -> None:
    if pass_fds:
      for fd in pass_fds:
        try:
          self._held_fds.append(os.dup(int(fd)))
        except OSError:
          pass

  def terminate(self) -> None:
    self.finish(-15)

  def kill(self) -> None:
    self.finish(-9)

  class _Stderr:
    async def readline(self) -> bytes:
      return b""

  class _Stdin:
    def __init__(self, owner: _ControllableProc) -> None:
      self._owner = owner

    def write(self, data: bytes) -> None:
      self._owner.written.append(data)

    async def drain(self) -> None:
      if self._owner._drain_entered is not None:
        self._owner._drain_entered.set()
      if self._owner._drain_release is not None:
        await self._owner._drain_release.wait()
      if self._owner._exit_during_drain:
        self._owner.returncode = 1
        self._owner._exit_event.set()
      if self._owner._drain_error is not None:
        raise self._owner._drain_error

    def close(self) -> None:
      self._owner.closed = True

    async def wait_closed(self) -> None:
      pass

  def finish(self, code: int = 0) -> None:
    for fd in self._held_fds:
      try:
        os.close(fd)
      except OSError:
        pass
    self._held_fds.clear()
    self.returncode = code
    self._exit_event.set()

  async def wait(self) -> int:
    await self._exit_event.wait()
    assert self.returncode is not None
    return self.returncode


def test_cancel_before_handoff_writes_nothing_and_repeat_cancel_matches(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway import autonomous_runner

  spawn_entered = asyncio.Event()
  spawn_release = asyncio.Event()
  proc = _ControllableProc()

  async def fake_exec(*args: Any, **kwargs: Any) -> Any:
    _ = args, kwargs
    spawn_entered.set()
    await spawn_release.wait()
    return proc

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", lambda pgid, sig: proc.finish(-15) if sig != 0 else None)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  reg = _registry(tmp_path)
  monkeypatch.setattr(reg, "_signal_owned_process_group", lambda record, sig: proc.finish(-15) if sig != 0 else None)

  async def _run() -> None:
    start_task = asyncio.create_task(
      reg.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="cancel before handoff",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )
    await spawn_entered.wait()
    assert "bg_0" in reg._tasks
    # Launch is currently in `reserved`. Issue two concurrent cancels.
    c1 = asyncio.create_task(reg.cancel("bg_0"))
    await asyncio.sleep(0.02)
    c2 = asyncio.create_task(reg.cancel("bg_0"))
    await asyncio.sleep(0.02)
    spawn_release.set()

    with pytest.raises(NamedRefusal) as refused:
      await start_task
    assert refused.value.code == "run_cancelled"

    r1, r2 = await asyncio.gather(c1, c2)
    assert r1["state"] == "killed"
    assert r2["state"] == "killed"
    # Nothing was ever written to stdin!
    assert proc.written == []
    assert proc.closed is True
    # Launch is aborted & cleaned; run row deleted.
    launch = reg.launch_of(USER_ID, "bg_0")
    assert isinstance(launch, StoredLaunch)
    assert launch.phase == "aborted"
    assert launch.abort_reason == "cancelled"
    assert launch.cleaned_at is not None
    assert reg._run_store.row("bg_0") is None

  asyncio.run(_run())


def test_shutdown_in_reserved_aborts_cleanly_without_writing_credentials(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway import autonomous_runner

  spawn_entered = asyncio.Event()
  spawn_release = asyncio.Event()
  proc = _ControllableProc()

  async def fake_exec(*args: Any, **kwargs: Any) -> Any:
    _ = args, kwargs
    spawn_entered.set()
    await spawn_release.wait()
    return proc

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", lambda pgid, sig: proc.finish(-15) if sig != 0 else None)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  reg = _registry(tmp_path)
  monkeypatch.setattr(reg, "_signal_owned_process_group", lambda record, sig: proc.finish(-15) if sig != 0 else None)

  async def _run() -> None:
    start_task = asyncio.create_task(
      reg.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="shutdown before handoff",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )
    await spawn_entered.wait()
    shutdown_task = asyncio.create_task(reg.shutdown(grace_sec=1.0))
    await asyncio.sleep(0.02)
    spawn_release.set()

    with pytest.raises(NamedRefusal) as refused:
      await start_task
    assert refused.value.code == "run_cancelled"
    await shutdown_task

    assert proc.written == []
    launch = reg.launch_of(USER_ID, "bg_0")
    assert isinstance(launch, StoredLaunch)
    assert launch.phase == "aborted"
    assert launch.abort_reason == "shutdown"
    assert reg._run_store.row("bg_0") is None

  asyncio.run(_run())


def test_cancel_during_drain_keeps_row_and_events_and_settles_killed_via_reaper(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway import autonomous_runner

  drain_entered = asyncio.Event()
  drain_release = asyncio.Event()
  proc = _ControllableProc(drain_entered=drain_entered, drain_release=drain_release)

  async def fake_exec(*args: Any, **kwargs: Any) -> Any:
    _ = args
    proc.hold_pass_fds(kwargs.get("pass_fds"))
    return proc

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", lambda pgid, sig: proc.finish(-15) if sig != 0 else None)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  reg = _registry(tmp_path)
  monkeypatch.setattr(reg, "_signal_owned_process_group", lambda record, sig: proc.finish(-15) if sig != 0 else None)

  async def _run() -> None:
    start_task = asyncio.create_task(
      reg.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="cancel during drain",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    )
    await drain_entered.wait()
    # Launch is now in `handing`. Issue cancel: it must wait on launch_ready, never erase!
    cancel_task = asyncio.create_task(reg.cancel("bg_0"))
    await asyncio.sleep(0.02)
    launch_mid = reg.launch_of(USER_ID, "bg_0")
    assert isinstance(launch_mid, StoredLaunch)
    assert launch_mid.phase == "handing"

    drain_release.set()
    started = await start_task
    assert started["task_id"] == "bg_0"
    cancelled = await cancel_task
    assert cancelled["state"] == "killed"

    # Launch is delivered, row & events file are preserved!
    launch_end = reg.launch_of(USER_ID, "bg_0")
    assert isinstance(launch_end, StoredLaunch)
    assert launch_end.phase == "delivered"
    row = reg._run_store.row("bg_0")
    assert row is not None and row.state == "killed"
    assert (tmp_path / "bg_0.events.jsonl").exists()

  asyncio.run(_run())


def test_child_exit_during_drain_never_writes_running_and_reaper_settles_starting_run(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway import autonomous_runner

  proc = _ControllableProc(exit_during_drain=True)

  async def fake_exec(*args: Any, **kwargs: Any) -> Any:
    _ = args
    proc.hold_pass_fds(kwargs.get("pass_fds"))
    return proc

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", lambda pgid, sig: proc.finish(-15) if sig != 0 else None)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  reg = _registry(tmp_path)
  monkeypatch.setattr(reg, "_signal_owned_process_group", lambda record, sig: proc.finish(-15) if sig != 0 else None)

  async def _run() -> None:
    with pytest.raises(RuntimeError, match="exited during credential handoff"):
      await reg.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="exit during drain",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    record = reg._tasks["bg_0"]
    assert record.reaper_task is not None
    await record.reaper_task

    launch = reg.launch_of(USER_ID, "bg_0")
    assert isinstance(launch, StoredLaunch)
    assert launch.phase == "unknown"
    # Reaper settled the starting run cleanly without ever writing running!
    row = reg._run_store.row("bg_0")
    assert row is not None
    assert row.state in ("killed", "failed")
    assert proc.closed is True

  asyncio.run(_run())


def test_exception_at_publish_after_delivery_deletes_nothing(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway import autonomous_runner

  proc = _ControllableProc()

  async def fake_exec(*args: Any, **kwargs: Any) -> Any:
    _ = args
    proc.hold_pass_fds(kwargs.get("pass_fds"))
    return proc

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", lambda pgid, sig: proc.finish(-15) if sig != 0 else None)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  reg = _registry(tmp_path)

  async def broken_publish(record: Any, state: str) -> None:
    if state == "running":
      raise RuntimeError("publish boom")

  monkeypatch.setattr(reg, "_publish_run_state", broken_publish)
  monkeypatch.setattr(reg, "_signal_owned_process_group", lambda record, sig: proc.finish(-15) if sig != 0 else None)

  async def _run() -> None:
    with pytest.raises(RuntimeError, match="publish boom"):
      await reg.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="publish fails after delivery",
        user_id=USER_ID,
        user_email=USER_EMAIL,
      )
    launch = reg.launch_of(USER_ID, "bg_0")
    assert isinstance(launch, StoredLaunch)
    assert launch.phase == "delivered"
    row = reg._run_store.row("bg_0")
    assert row is not None and row.state == "running"
    assert (tmp_path / "bg_0.events.jsonl").exists()
    proc.finish(0)
    await reg._tasks["bg_0"].reaper_task  # type: ignore[misc]

  asyncio.run(_run())


def test_two_concurrent_reservations_for_same_owner_and_cause_spawn_one_child(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway import autonomous_runner

  spawn_count = 0
  procs: list[_ControllableProc] = []

  async def fake_exec(*args: Any, **kwargs: Any) -> Any:
    nonlocal spawn_count
    _ = args, kwargs
    spawn_count += 1
    p = _ControllableProc()
    procs.append(p)
    return p

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", lambda pgid, sig: None)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  reg = _registry(tmp_path)
  cause = LaunchCause.schedule_occurrence("sched_dup", "2026-01-01T00:00:00Z")

  async def _run() -> None:
    t1 = asyncio.create_task(
      reg.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="first",
        user_id=USER_ID,
        user_email=USER_EMAIL,
        launch_cause=cause,
      )
    )
    t2 = asyncio.create_task(
      reg.start(
        role="owner",
        profile="analyst",
        mode="task",
        task="second",
        user_id=USER_ID,
        user_email=USER_EMAIL,
        launch_cause=cause,
      )
    )
    results = await asyncio.gather(t1, t2, return_exceptions=True)
    successes = [r for r in results if isinstance(r, dict)]
    conflicts = [r for r in results if isinstance(r, LaunchCauseAlreadyReserved)]
    assert len(successes) == 1
    assert len(conflicts) == 1
    assert spawn_count == 1
    for p in procs:
      p.finish(0)
    for task in list(reg._tasks.values()):
      if task.reaper_task is not None:
        await task.reaper_task

  asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Schedule store & runner lifecycle tests
# ---------------------------------------------------------------------------


def _write_due_schedule_record(
  store_path: Path,
  *,
  owner_user_id: str = "alice",
  schedule_id: str = "sched_shared",
  due_at: str = "2026-01-01T00:00:00Z",
) -> None:
  store_path.parent.mkdir(parents=True, exist_ok=True)
  record = {
    "schedule_id": schedule_id,
    "id": None,
    "name": f"sched-{owner_user_id}",
    "kind": "agent_run_schedule",
    "source": "agent-gateway",
    "enabled": True,
    "timezone": "UTC",
    "cadence": {"kind": "interval", "minutes": 60},
    "dispatch": {"profile": "analyst", "mode": "task", "task": "run check"},
    "owner_user_id": owner_user_id,
    "dispatch_role": "owner",
    "raw_user_id": owner_user_id,
    "user_email": f"{owner_user_id}@example.com",
    "channel": "web",
    "created_at": due_at,
    "updated_at": due_at,
    "next_run_at": due_at,
    "last_run_id": None,
    "last_run_at": None,
    "last_status": None,
  }
  store_path.write_text(
    json.dumps({"version": 1, "write_seq": 1, "schedules": [record], "idempotency": {}}),
    encoding="utf-8",
  )


def test_two_owners_same_schedule_id_and_due_time_each_launch_once(tmp_path: Path) -> None:
  users_root = tmp_path / "users"
  _write_due_schedule_record(users_root / "alice" / "agent-run-schedules.json", owner_user_id="alice", schedule_id="sched_same")
  _write_due_schedule_record(users_root / "bob" / "agent-run-schedules.json", owner_user_id="bob", schedule_id="sched_same")
  approval_store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
  launched: list[tuple[str, str]] = []

  class TwoOwnerRegistry(AutonomousRegistry):
    def __init__(self) -> None:
      super().__init__(
        api_dir=tmp_path / "api",
        log_dir=tmp_path / "logs",
        tenant_id="test-product",
        approval_store=approval_store,
        approval_policy=SingleUserApprovalPolicy(),
      )

    def live_user_role(self, user_id: str, user_email: str | None = None) -> str | None:
      return "owner"

    def set_user_event_bus(self, user_event_bus: Any | None) -> None:
      _ = user_event_bus

    async def start(self, **kwargs: Any) -> dict[str, Any]:
      owner = str(kwargs["owner_user_id"])
      cause = kwargs["launch_cause"]
      tid = f"bg_{len(launched)}"
      payload = _starting_payload(tid, owner_user_id=owner)
      res = self._run_store.reserve_launch(owner, payload, cause)
      assert isinstance(res, Reserved)
      assert isinstance(self._run_store.begin_handoff(res.launch_id), Applied)
      assert isinstance(self._run_store.finish_handoff(res.launch_id, {**payload, "state": "running"}), Applied)
      launched.append((owner, tid))
      return {"run_id": tid, "task_id": tid}

  reg = TwoOwnerRegistry()
  stores = {
    "alice": AgentRunScheduleStore(users_root / "alice" / "agent-run-schedules.json"),
    "bob": AgentRunScheduleStore(users_root / "bob" / "agent-run-schedules.json"),
  }
  runner = AgentRunScheduleRunner(
    store_for=lambda owner: stores[owner],
    users_root=users_root,
    autonomous_registry=reg,
    approval_store=approval_store,
    poll_interval_seconds=0,
  )

  results = asyncio.run(runner.fire_due(now=now))
  assert len(results) == 2
  assert {owner for owner, _ in launched} == {"alice", "bob"}
  # Second poll launches nothing.
  assert asyncio.run(runner.fire_due(now=now)) == []


def test_delete_during_claim_leaves_hidden_tombstone_removed_on_settle(tmp_path: Path) -> None:
  store_path = tmp_path / "alice" / "agent-run-schedules.json"
  _write_due_schedule_record(store_path, owner_user_id="alice", schedule_id="sched_del")
  store = AgentRunScheduleStore(store_path)
  now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

  claimed = store.claim_occurrence("sched_del", "tok_1", now=now)
  assert isinstance(claimed, Claimed)

  store.delete("alice", "sched_del")
  # Hidden from list and due scan.
  assert store.list_for_owner("alice") == []
  assert store.due_records(now=now) == []
  # Visible to settle pass!
  assert len(store.claimed_records()) == 1
  assert store.claimed_records()[0]["_tombstone"] is True

  settled = store.settle_occurrence(
    "sched_del",
    claimed.due_at,
    "tok_1",
    event="schedule_unavailable",
    reason="deleted",
    settled_at=now,
  )
  assert isinstance(settled, OccurrenceApplied)
  assert settled.record is None
  # Tombstone is removed after final settlement.
  assert store.claimed_records() == []
  raw = json.loads(store_path.read_text(encoding="utf-8"))
  assert raw["schedules"] == []


def test_retime_during_claim_preserves_new_next_run_at_on_settle(tmp_path: Path) -> None:
  store_path = tmp_path / "alice" / "agent-run-schedules.json"
  _write_due_schedule_record(store_path, owner_user_id="alice", schedule_id="sched_retime")
  store = AgentRunScheduleStore(store_path)
  now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

  claimed = store.claim_occurrence("sched_retime", "tok_1", now=now)
  assert isinstance(claimed, Claimed)

  updated = store.update(
    "alice",
    "sched_retime",
    schedules_module.UpdateAgentRunScheduleRequest(
      kind="agent_run_schedule",
      cadence=schedules_module.AgentRunScheduleCadence(type="daily", time_of_day="10:00"),
    ),
    updated_by="alice",
    live_role="owner",
  )
  retimed_next = updated["next_run_at"]
  assert retimed_next != claimed.due_at

  settled = store.settle_occurrence(
    "sched_retime",
    claimed.due_at,
    "tok_1",
    event="launch_delivered",
    run_id="bg_9",
    settled_at=now,
  )
  assert isinstance(settled, OccurrenceApplied)
  assert settled.record is not None
  assert settled.record["next_run_at"] == retimed_next


def test_schedule_shutdown_mid_fire_never_double_launches(tmp_path: Path) -> None:
  users_root = tmp_path / "users"
  store_path = users_root / "alice" / "agent-run-schedules.json"
  _write_due_schedule_record(store_path, owner_user_id="alice", schedule_id="sched_sd")
  store = AgentRunScheduleStore(store_path)
  approval_store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

  start_delivered = asyncio.Event()
  spawn_count = 0

  class MidFireShutdownRegistry(AutonomousRegistry):
    def __init__(self) -> None:
      super().__init__(
        api_dir=tmp_path / "api",
        log_dir=tmp_path / "logs",
        tenant_id="test-product",
        approval_store=approval_store,
        approval_policy=SingleUserApprovalPolicy(),
      )

    def live_user_role(self, user_id: str, user_email: str | None = None) -> str | None:
      return "owner"

    def set_user_event_bus(self, user_event_bus: Any | None) -> None:
      _ = user_event_bus

    async def start(self, **kwargs: Any) -> dict[str, Any]:
      nonlocal spawn_count
      spawn_count += 1
      tid = f"bg_{spawn_count}"
      cause = kwargs["launch_cause"]
      payload = _starting_payload(tid, owner_user_id="alice")
      res = self._run_store.reserve_launch("alice", payload, cause)
      assert isinstance(res, Reserved)
      assert isinstance(self._run_store.begin_handoff(res.launch_id), Applied)
      assert isinstance(self._run_store.finish_handoff(res.launch_id, {**payload, "state": "running"}), Applied)
      start_delivered.set()
      # Wait here so runner.shutdown() cancels the poll task BEFORE settle_occurrence runs!
      await asyncio.sleep(10)
      return {"run_id": tid, "task_id": tid}

  reg = MidFireShutdownRegistry()
  runner = AgentRunScheduleRunner(
    store_for=lambda _owner: store,
    users_root=users_root,
    autonomous_registry=reg,
    approval_store=approval_store,
    poll_interval_seconds=60,
  )

  async def _run() -> None:
    fire_task = asyncio.create_task(runner.fire_due(now=now))
    await start_delivered.wait()
    fire_task.cancel()
    await asyncio.gather(fire_task, return_exceptions=True)
    assert spawn_count == 1
    # Occurrence is still claimed because fire_due was cancelled before settle.
    assert len(store.claimed_records()) == 1

    # Next poll settles the claimed occurrence from the delivered launch; MUST NOT spawn a second run!
    results = await runner.fire_due(now=now + timedelta(seconds=5))
    assert len(results) == 1
    assert results[0]["status"] == "started"
    assert results[0]["run_id"] == "bg_1"
    assert spawn_count == 1

  asyncio.run(_run())


def test_legacy_running_claim_id_settles_unknown_on_poll(tmp_path: Path) -> None:
  users_root = tmp_path / "users"
  store_path = users_root / "alice" / "agent-run-schedules.json"
  store_path.parent.mkdir(parents=True, exist_ok=True)
  store_path.write_text(
    json.dumps({
      "version": 1,
      "write_seq": 1,
      "schedules": [{
        "schedule_id": "sched_legacy",
        "id": None,
        "name": "legacy-sched",
        "kind": "agent_run_schedule",
        "source": "agent-gateway",
        "enabled": True,
        "timezone": "UTC",
        "cadence": {"kind": "interval", "minutes": 60},
        "dispatch": {"profile": "analyst", "mode": "task", "task": "run"},
        "owner_user_id": "alice",
        "dispatch_role": "owner",
        "raw_user_id": "alice",
        "channel": "web",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "next_run_at": "2026-01-01T00:00:00Z",
        "running_claim_id": "old_claim",
        "running_claimed_at": "2026-01-01T00:00:00Z",
        "running_due_at": "2026-01-01T00:00:00Z",
      }],
      "idempotency": {},
    }),
    encoding="utf-8",
  )
  store = AgentRunScheduleStore(store_path)
  approval_store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  reg = AutonomousRegistry(
    api_dir=tmp_path / "api",
    log_dir=tmp_path / "logs",
    tenant_id="test-product",
    approval_store=approval_store,
    approval_policy=SingleUserApprovalPolicy(),
  )
  runner = AgentRunScheduleRunner(
    store_for=lambda _owner: store,
    users_root=users_root,
    autonomous_registry=reg,
    approval_store=approval_store,
    poll_interval_seconds=0,
  )
  now = datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc)
  results = asyncio.run(runner.fire_due(now=now))
  assert len(results) == 1
  assert results[0]["status"] == "unknown"
  stored = store.get_for_owner("alice", "sched_legacy")
  assert stored is not None
  assert stored["timer_occurrence"]["phase"] == "unknown"
  assert "running_claim_id" not in stored


# ---------------------------------------------------------------------------
# 6. api/jobs/run_owner.py reconcile alignment with launch_of
# ---------------------------------------------------------------------------


def test_jobs_run_owner_reconcile_respects_launch_phases() -> None:
  from agent_gateway.control_plane.runs_helpers import AutonomousRunNotFound
  from api.jobs.records import LaunchClaim, RunRegistration, RunScope
  from api.jobs.write_models import LaunchRefusal, NativeStart
  from api.jobs.run_owner import ControlPlaneRunOwner
  from api.jobs.write_service import WriteRefusal

  now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
  job_id = "job_" + "a" * 32
  run_id = "run_" + "b" * 32
  reg_obj = RunRegistration.model_validate({
    "job_id": job_id,
    "run_id": run_id,
    "admission_key": "adm_1",
    "operation_kind": "initial",
    "scope": RunScope(brief_revision=1, target_artifact=None, rework_finding_ids=()),
    "ordinal": 1,
    "launch_state": "launching",
    "claim": LaunchClaim(claimant="claim_tok", claimed_at=now, expires_at=now + timedelta(minutes=5)),
    "registered_at": now,
  })

  def _make_owner(launch_result: Any, *, run_found: bool) -> ControlPlaneRunOwner:
    owner_mod = MagicMock()

    async def _read(*args: Any, **kwargs: Any) -> Any:
      _ = args, kwargs
      if not run_found:
        raise AutonomousRunNotFound(run_id)
      return SimpleNamespace(run_id=run_id)

    owner_mod.read_autonomous_run = _read
    bridge = MagicMock()
    bridge.run.side_effect = lambda coro: asyncio.run(coro)
    registry = SimpleNamespace(
      launch_of=lambda tenant, rid: launch_result,
      close_abandoned_launches=lambda *, non_blocking=True: None,
    )
    return ControlPlaneRunOwner(
      registry=registry,  # type: ignore[arg-type]
      session=MagicMock(),
      app_state=MagicMock(),
      owner=owner_mod,
      bridge=bridge,
      batch=MagicMock(),
      tenant="alice",
      profile="analyst",
      clock=lambda: now,
    )

  def _launch(phase: Any, abort_reason: str | None = None) -> StoredLaunch:
    return StoredLaunch(
      launch_id=1,
      owner_user_id="alice",
      control_run_id=run_id,
      task_id="bg_1",
      cause_kind="job_attempt",
      cause_key=run_id,
      phase=phase,
      abort_reason=abort_reason,
      cleaned_at=None,
      reserved_at=100.0,
      settled_at=None if phase in ("reserved", "handing") else 101.0,
    )

  # reserved or handing -> owner_unavailable refusal (starts nothing).
  for phase in ("reserved", "handing"):
    owner = _make_owner(_launch(phase), run_found=True)
    with pytest.raises(WriteRefusal) as exc_info:
      owner.reconcile(reg_obj)
    assert exc_info.value.error.type == "owner_unavailable"

  # delivered, unknown, legacy -> NativeStart.
  for res in (_launch("delivered"), _launch("unknown"), LegacyLaunches(launches=(_launch("legacy"),))):
    owner = _make_owner(res, run_found=True)
    ans = owner.reconcile(reg_obj)
    assert isinstance(ans, NativeStart)
    assert ans.native_start_key == run_id

  # aborted(launcher_gone) or NoLaunch -> None (may be claimed & started),
  # even if a raw run row somehow exists without a recorded launch (A5).
  for res in (_launch("aborted", "launcher_gone"), NoLaunch()):
    owner = _make_owner(res, run_found=False)
    assert owner.reconcile(reg_obj) is None
  owner_raw_no_launch = _make_owner(NoLaunch(), run_found=True)
  assert owner_raw_no_launch.reconcile(reg_obj) is None

  # aborted(other reason) -> LaunchRefusal carrying the reason.
  owner = _make_owner(_launch("aborted", "spawn_failed"), run_found=False)
  refusal = owner.reconcile(reg_obj)
  assert isinstance(refusal, LaunchRefusal)
  assert refusal.reason == "spawn_failed"


# =========================================================================
# Wave 5 Audit Regressions (Findings 2, 3, 5 of impl-w-0c06f8.md)
# =========================================================================


def test_rehydrated_non_final_launch_is_closed_on_later_read_and_launch_ready_is_set(
  tmp_path: Path,
) -> None:
  """Finding 2: a launch whose lease was held at startup MUST still close on a later read after rehydrate."""
  log_dir = tmp_path / "runs"
  log_dir.mkdir()
  # Build a valid v8 manifest via a seed registry, then reserve a held-lease launch in the store.
  seed_reg = _registry(log_dir)
  from agent_gateway.autonomous_launch_envelope import AutonomousControlAuthority
  from agent_gateway.autonomous_runner_state import AutonomousTask
  from .test_autonomous_runner import _test_capability_bind
  inbox_path = log_dir / "bg_0.operator-messages.jsonl"
  inbox_path.write_text("", encoding="utf-8")
  st_inbox = inbox_path.stat()
  ledger_path = log_dir / "bg_0.approvals.jsonl"
  ledger_path.write_text("", encoding="utf-8")
  st_ledger = ledger_path.stat()
  lease_path = log_dir / "bg_0.owner-lease"
  lease_fd = os.open(lease_path, os.O_RDWR | os.O_CREAT, 0o600)
  fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  try:
    st = os.fstat(lease_fd)
    seed_task = AutonomousTask(
      task_id="bg_0",
      control_run_id="run-held-lease",
      session_id="bg_0",
      channel_id="0" * 64,
      profile="analyst",
      mode="task",
      user_id="alice",
      user_email="alice@example.com",
      owner_user_id="alice",
      raw_user_id="alice",
      user_slug="alice",
      risk_user_id=101,
      user_aliases=["alice"],
      identity_status="verified",
      role="owner",
      task="daily brief",
      skill=None,
      pack=None,
      deliver=False,
      context=None,
      ticker=None,
      channel=None,
      dev_mode=False,
      dispatch_scope=None,
      cmd=["echo", "ok"],
      log_path=log_dir / "bg_0.log",
      operator_inbox_path=inbox_path,
      approval_decisions_path=ledger_path,
      control_authority=AutonomousControlAuthority(
        control_mode="file",
        admission_ledger_path=str(ledger_path),
        admission_ledger_device=st_ledger.st_dev,
        admission_ledger_inode=st_ledger.st_ino,
        operator_inbox_path=str(inbox_path),
        operator_inbox_device=st_inbox.st_dev,
        operator_inbox_inode=st_inbox.st_ino,
      ),
      state="starting",
      started_at=100.0,
      owner_lease_path=lease_path,
      owner_lease_device=st.st_dev,
      owner_lease_inode=st.st_ino,
      skill_resume_allowed=False,
      admitted_skill_execution_limits=None,
      capability_bind=_test_capability_bind("autonomous"),
    )
    payload = seed_reg._manifest_payload(seed_task)
    store = AutonomousRunStore(autonomous_run_store_path(log_dir))
    res = store.reserve_launch("alice", payload, LaunchCause.direct())
    assert isinstance(res, Reserved)

    # Startup sees the lease still held -> leaves launch reserved and rehydrates bg_0 into _tasks.
    registry = _registry(log_dir)
    assert "bg_0" in registry._tasks
    assert registry._tasks["bg_0"].launch_ready.is_set()
    still_reserved = registry.launch_of("alice", "run-held-lease")
    assert isinstance(still_reserved, StoredLaunch) and still_reserved.phase == "reserved"

    # Lease releases later -> a later close_abandoned_launches() call MUST close it!
    fcntl.flock(lease_fd, fcntl.LOCK_UN)
    os.close(lease_fd)
    lease_fd = -1

    registry.close_abandoned_launches(non_blocking=True)
    closed = registry.launch_of("alice", "run-held-lease")
    assert isinstance(closed, StoredLaunch) and closed.phase == "aborted"
    assert closed.abort_reason == "launcher_gone"
  finally:
    if lease_fd >= 0:
      os.close(lease_fd)


def test_schedule_fire_raising_after_delivery_settles_launched_not_not_launched(
  tmp_path: Path,
) -> None:
  """Finding 3: if start() raises after finish_handoff committed delivered, settle launch_delivered."""
  from agent_gateway.control_plane.schedules import (
    AgentRunScheduleRunner,
    AgentRunScheduleStore,
  )

  log_dir = tmp_path / "runs"
  log_dir.mkdir()
  approval_store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  registry = AutonomousRegistry(
    api_dir=tmp_path / "api",
    log_dir=log_dir,
    tenant_id="test-product",
    approval_store=approval_store,
    approval_policy=SingleUserApprovalPolicy(),
  )
  store_path = tmp_path / "alice" / "agent-run-schedules.json"
  schedule_id = "sched_delivered_then_raise"
  _write_due_schedule_record(store_path, owner_user_id="alice", schedule_id=schedule_id)
  sched_store = AgentRunScheduleStore(store_path)

  async def _deliver_then_raise(**kwargs: Any) -> dict[str, Any]:
    cause = kwargs["launch_cause"]
    payload = _starting_payload("bg_9", control_run_id="run-delivered-then-boom", owner_user_id="alice")
    res = registry._run_store.reserve_launch("alice", payload, cause)
    assert isinstance(res, Reserved)
    assert isinstance(registry._run_store.begin_handoff(res.launch_id), Applied)
    assert isinstance(
      registry._run_store.finish_handoff(res.launch_id, {**payload, "state": "running"}),
      Applied,
    )
    raise RuntimeError("post-delivery event publish failed")

  registry.live_user_role = lambda user_id, user_email=None: "owner"
  registry.start = _deliver_then_raise
  runner = AgentRunScheduleRunner(
    store_for=lambda _owner: sched_store,
    users_root=tmp_path,
    autonomous_registry=registry,
    approval_store=approval_store,
    poll_interval_seconds=0,
  )

  results = asyncio.run(runner.fire_due(now=datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)))
  assert len(results) == 1
  assert results[0]["status"] == "started", results[0]
  assert results[0]["run_id"] == "run-delivered-then-boom"
  reloaded = sched_store.list_for_owner("alice")[0]
  assert reloaded["schedule_id"] == schedule_id
  assert reloaded["last_run_id"] == "run-delivered-then-boom"
  assert reloaded["timer_occurrence"]["phase"] == "launched"


def test_closer_removes_real_start_scratch_files(tmp_path: Path) -> None:
  """Finding 5: closer cleanup removes .operator-messages.jsonl, .owner-lease, .launch-envelope.json."""
  log_dir = tmp_path / "runs"
  log_dir.mkdir()
  store = AutonomousRunStore(autonomous_run_store_path(log_dir))
  res = store.reserve_launch(
    "alice",
    _starting_payload("bg_42", control_run_id="run-cleanup-real", owner_user_id="alice"),
    LaunchCause.direct(),
  )
  assert isinstance(res, Reserved)
  store.abort_launch(res.launch_id, reason="start_failed")

  real_files = [
    log_dir / "bg_42.events.jsonl",
    log_dir / "bg_42.log",
    log_dir / "bg_42.operator-messages.jsonl",
    log_dir / "bg_42.owner-lease",
    log_dir / "bg_42.launch-envelope.json",
  ]
  for path in real_files:
    path.write_text("scratch", encoding="utf-8")

  _registry(log_dir)
  for path in real_files:
    assert not path.exists(), f"{path.name} was not removed by closer"


# =========================================================================
# Wave 13 Regressions (check-2026-12-02/FINDINGS.md w-0c06f8)
# =========================================================================


def _make_wave13_task(
  log_dir: Path,
  *,
  task_id: str,
  control_run_id: str,
  log_handle: Any = None,
  slot_reserved: bool = False,
  lease_path: Path | None = None,
) -> Any:
  from agent_gateway.autonomous_launch_envelope import AutonomousControlAuthority
  from agent_gateway.autonomous_runner_state import AutonomousTask
  from .test_autonomous_runner import _test_capability_bind

  inbox_path = log_dir / f"{task_id}.operator-messages.jsonl"
  inbox_path.write_text("", encoding="utf-8")
  st_inbox = inbox_path.stat()
  ledger_path = log_dir / f"{task_id}.approvals.jsonl"
  ledger_path.write_text("", encoding="utf-8")
  st_ledger = ledger_path.stat()
  actual_lease = lease_path or (log_dir / f"{task_id}.owner-lease")
  if not actual_lease.exists():
    actual_lease.write_text("lease", encoding="utf-8")
  st_lease = actual_lease.stat()
  return AutonomousTask(
    task_id=task_id,
    control_run_id=control_run_id,
    session_id=task_id,
    channel_id="0" * 64,
    profile="analyst",
    mode="task",
    user_id="alice",
    user_email="alice@example.com",
    owner_user_id="alice",
    raw_user_id="alice",
    user_slug="alice",
    risk_user_id=101,
    user_aliases=["alice"],
    identity_status="verified",
    role="owner",
    task="daily brief",
    skill=None,
    pack=None,
    deliver=False,
    context=None,
    ticker=None,
    channel=None,
    dev_mode=False,
    dispatch_scope=None,
    cmd=["echo", "ok"],
    log_path=log_dir / f"{task_id}.log",
    log_handle=log_handle,
    slot_reserved=slot_reserved,
    operator_inbox_path=inbox_path,
    approval_decisions_path=ledger_path,
    control_authority=AutonomousControlAuthority(
      control_mode="file",
      admission_ledger_path=str(ledger_path),
      admission_ledger_device=st_ledger.st_dev,
      admission_ledger_inode=st_ledger.st_ino,
      operator_inbox_path=str(inbox_path),
      operator_inbox_device=st_inbox.st_dev,
      operator_inbox_inode=st_inbox.st_ino,
    ),
    state="starting",
    started_at=100.0,
    owner_lease_path=actual_lease,
    owner_lease_device=st_lease.st_dev,
    owner_lease_inode=st_lease.st_ino,
    skill_resume_allowed=False,
    admitted_skill_execution_limits=None,
    capability_bind=_test_capability_bind("autonomous"),
    launch_committed=False,
  )


def test_wave13_a4_stop_run_handoff_failed_does_not_deadlock_while_launch_handing(
  tmp_path: Path,
) -> None:
  """A4: if fail_handoff fails and launch stays 'handing', stop_run('handoff_failed') must not wait on launch_ready."""
  log_dir = tmp_path / "runs"
  log_dir.mkdir()
  registry = _registry(log_dir)
  record = _make_wave13_task(log_dir, task_id="bg_81", control_run_id="run-a4-handing")
  res = registry._run_store.reserve_launch(
    "alice",
    registry._manifest_payload(record),
    LaunchCause.direct(),
  )
  assert isinstance(res, Reserved)
  assert isinstance(registry._run_store.begin_handoff(res.launch_id), Applied)

  # launch_ready is NOT set yet (it is set only AFTER stop_run returns in _fail_handoff_and_reap).
  assert not record.launch_ready.is_set()
  stopped = asyncio.run(
    asyncio.wait_for(
      registry.stop_run(record, "handoff_failed", error="handoff write failed"),
      timeout=1.0,
    )
  )
  assert stopped is True
  assert record.cancellation_requested is True
  assert record.error == "handoff write failed"


def test_wave13_a2_finalize_start_attempt_cleans_in_memory_record_when_launch_read_fails(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A2: when launch_by_id raises during finalisation, uncommitted task, log_handle, and slot must be released."""
  log_dir = tmp_path / "runs"
  log_dir.mkdir()
  registry = _registry(log_dir)
  log_path = log_dir / "bg_82.log"
  log_handle = log_path.open("w", encoding="utf-8")
  record = _make_wave13_task(
    log_dir,
    task_id="bg_82",
    control_run_id="run-a2-leak",
    log_handle=log_handle,
    slot_reserved=True,
  )
  registry._tasks["bg_82"] = record

  def _boom(_launch_id: int) -> Any:
    raise RuntimeError("sqlite busy")

  monkeypatch.setattr(registry._run_store, "launch_by_id", _boom)

  with pytest.raises(RuntimeError, match="sqlite busy"):
    asyncio.run(
      registry._finalize_start_attempt(
        task_id="bg_82",
        launch_id=999,
        abort_reason="start_failed",
        record=record,
        log_handle=log_handle,
        event_channel_parent=None,
        event_channel_child=None,
        approval_channel_child=None,
        owned_fds=(),
        prepared_session_log=None,
        created_run_files=[],
      )
    )

  assert "bg_82" not in registry._tasks
  assert log_handle.closed is True
  assert record.slot_reserved is False
  assert record.launch_ready.is_set() is True


def test_wave13_a3_rehydrated_handing_launch_closing_to_unknown_keeps_task_in_memory(
  tmp_path: Path,
) -> None:
  """A3: a rehydrated 'handing' launch whose lease is released transitions to 'unknown' and keeps its task."""
  log_dir = tmp_path / "runs"
  log_dir.mkdir()
  seed_reg = _registry(log_dir)
  seed_task = _make_wave13_task(log_dir, task_id="bg_83", control_run_id="run-a3-handing")
  store = AutonomousRunStore(autonomous_run_store_path(log_dir))
  res = store.reserve_launch("alice", seed_reg._manifest_payload(seed_task), LaunchCause.direct())
  assert isinstance(res, Reserved)
  assert isinstance(store.begin_handoff(res.launch_id), Applied)

  # Rehydrate: lease is unlocked (released) -> handing transitions to unknown, task MUST remain in _tasks.
  registry = _registry(log_dir)
  after = registry._run_store.launch_by_id(res.launch_id)
  assert after is not None and after.phase == "unknown"
  assert "bg_83" in registry._tasks
  assert registry._tasks["bg_83"].launch_ready.is_set() is True


def test_wave13_ownerless_legacy_launch_never_matches_tenant_lookup(tmp_path: Path) -> None:
  """Ownerless legacy launch rows (owner_user_id IS NULL) must never match a tenant-scoped launch_of lookup."""
  log_dir = tmp_path / "runs"
  log_dir.mkdir()
  store = AutonomousRunStore(autonomous_run_store_path(log_dir))
  conn = store._connect()
  try:
    conn.execute(
      "INSERT INTO autonomous_launches "
      "(owner_user_id, control_run_id, task_id, cause_kind, cause_key, phase, abort_reason, cleaned_at, reserved_at, settled_at) "
      "VALUES (NULL, 'run-ownerless', 'bg_90', 'unrecorded', NULL, 'legacy', NULL, NULL, 100.0, 101.0)"
    )
    conn.commit()
  finally:
    conn.close()

  assert isinstance(store.launch_of("alice", "run-ownerless"), NoLaunch)
  assert isinstance(store.launch_of("bob", "run-ownerless"), NoLaunch)

