from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_start import DuplicateControlRunId
from agent_gateway.control_plane import schedules as schedules_module
from agent_gateway.single_user_policy import SingleUserApprovalPolicy


def _write_due_schedule(store_path: Path, *, due_at: str = "2026-01-01T00:00:00Z") -> dict[str, Any]:
  record = {
    "kind": "agent_run_schedule",
    "schedule_id": "sched_f1",
    "id": "sched_f1",
    "name": "daily-f1",
    "source": "agent-gateway",
    "enabled": True,
    "timezone": "UTC",
    "cadence": {"type": "daily", "time_of_day": "00:00"},
    "dispatch": {
      "kind": "autonomous",
      "profile": "analyst",
      "mode": "task",
      "task": "Review the portfolio.",
    },
    "owner_user_id": "alice",
    "dispatch_role": "owner",
    "dispatch_revision": 1,
    "dispatch_authored_by": "alice",
    "raw_user_id": "alice",
    "channel": "web",
    "created_at": "2025-12-31T00:00:00Z",
    "updated_at": "2025-12-31T00:00:00Z",
    "next_run_at": due_at,
  }
  store_path.parent.mkdir(parents=True, exist_ok=True)
  store_path.write_text(
    json.dumps({"version": 1, "schedules": [record], "idempotency": {}}),
    encoding="utf-8",
  )
  return record


def test_f1_manual_run_now_does_not_release_inflight_timer_claim(tmp_path: Path) -> None:
  users_root = tmp_path / "users"
  store_path = users_root / "alice" / "agent-run-schedules.json"
  record = _write_due_schedule(store_path)
  store = schedules_module.AgentRunScheduleStore(store_path)
  approval_store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

  timer_entered = asyncio.Event()
  allow_timer_finish = asyncio.Event()
  starts: list[dict[str, Any]] = []

  class InterleavingRegistry(AutonomousRegistry):
    def __init__(self) -> None:
      super().__init__(
        api_dir=tmp_path / "api",
        log_dir=tmp_path / "logs",
        tenant_id="test-product",
        approval_store=approval_store,
        approval_policy=SingleUserApprovalPolicy(),
      )

    def live_user_role(self, user_id: str, user_email: str | None = None) -> str | None:
      _ = user_id, user_email
      return "owner"

    def set_user_event_bus(self, user_event_bus: Any | None) -> None:
      _ = user_event_bus

    async def start(self, **kwargs: Any) -> dict[str, Any]:
      starts.append(dict(kwargs))
      idx = len(starts)
      if idx == 1:
        # Timer launch suspends before completing; manual run-now runs in the middle.
        timer_entered.set()
        await allow_timer_finish.wait()
        run_id = str(kwargs.get("control_run_id") or "bg_timer_1")
        return {"run_id": run_id, "task_id": run_id}
      run_id = f"bg_manual_{idx}"
      return {"run_id": run_id, "task_id": run_id}

  registry = InterleavingRegistry()
  runner = schedules_module.AgentRunScheduleRunner(
    store_for=lambda _owner: store,
    users_root=users_root,
    autonomous_registry=registry,
    approval_store=approval_store,
    poll_interval_seconds=0,
  )

  async def _exercise() -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[dict[str, Any]]]:
    timer_task = asyncio.create_task(runner.fire_due(now=now))
    await timer_entered.wait()

    # Manual run-now finishes while the timer holds its claim.
    manual_result = await runner.fire_record_now(record, live_role="owner", now=now)
    allow_timer_finish.set()
    timer_results = await timer_task

    # Next poll at the same due timestamp must NOT re-launch the already-dispatched occurrence.
    second_poll = await runner.fire_due(now=now + timedelta(seconds=1))
    return timer_results, manual_result, second_poll

  timer_results, manual_result, second_poll = asyncio.run(_exercise())

  assert manual_result is not None and manual_result["status"] == "started"
  assert len(timer_results) == 1
  assert timer_results[0]["status"] == "started"
  assert timer_results[0].get("result_persisted", True) is True
  # Only 2 total starts: 1 timer + 1 manual. Second poll must not fire a duplicate timer run.
  assert second_poll == []
  assert len(starts) == 2
  stored = store.get_for_owner("alice", "sched_f1")
  assert stored is not None
  assert stored["next_run_at"] > "2026-01-01T00:00:00Z"


def test_f1_restart_after_start_before_settle_does_not_double_launch(tmp_path: Path) -> None:
  from agent_gateway.autonomous_run_store import LaunchCause, Reserved

  users_root = tmp_path / "users"
  store_path = users_root / "alice" / "agent-run-schedules.json"
  _write_due_schedule(store_path)
  store = schedules_module.AgentRunScheduleStore(store_path)
  approval_store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

  dispatched_ids: list[str] = []

  class CrashSimRegistry(AutonomousRegistry):
    def __init__(self) -> None:
      super().__init__(
        api_dir=tmp_path / "api",
        log_dir=tmp_path / "logs",
        tenant_id="test-product",
        approval_store=approval_store,
        approval_policy=SingleUserApprovalPolicy(),
      )

    def live_user_role(self, user_id: str, user_email: str | None = None) -> str | None:
      _ = user_id, user_email
      return "owner"

    def set_user_event_bus(self, user_event_bus: Any | None) -> None:
      _ = user_event_bus

    async def start(self, **kwargs: Any) -> dict[str, Any]:
      run_id = f"bg_{len(dispatched_ids) + 1}"
      dispatched_ids.append(run_id)
      cause = kwargs.get("launch_cause") or LaunchCause.direct()
      owner = str(kwargs.get("owner_user_id") or "alice")
      payload = {
        "manifest_version": 6,
        "task_id": run_id,
        "control_run_id": run_id,
        "session_id": run_id,
        "user_id": owner,
        "owner_user_id": owner,
        "state": "starting",
      }
      reserved = self._run_store.reserve_launch(owner, payload, cause)
      assert isinstance(reserved, Reserved)
      self._run_store.begin_handoff(reserved.launch_id)
      self._run_store.finish_handoff(reserved.launch_id, {**payload, "state": "running"})
      return {"run_id": run_id, "task_id": run_id}

  registry = CrashSimRegistry()
  runner = schedules_module.AgentRunScheduleRunner(
    store_for=lambda _owner: store,
    users_root=users_root,
    autonomous_registry=registry,
    approval_store=approval_store,
    poll_interval_seconds=0,
  )

  # Simulate crash after registry.start commits the delivered launch, before settle_occurrence runs.
  claimed = store.claim_occurrence(
    "sched_f1",
    "claim_before_crash",
    root=registry.mutation_lock_root(),
    now=now,
  )
  assert isinstance(claimed, schedules_module.Claimed)

  async def _first_launch_then_crash() -> None:
    await registry.start(
      owner_user_id="alice",
      launch_cause=LaunchCause.schedule_occurrence("sched_f1", claimed.due_at),
    )

  asyncio.run(_first_launch_then_crash())
  assert len(dispatched_ids) == 1

  # Next poll settles the claimed occurrence from the delivered launch without launching again.
  results = asyncio.run(runner.fire_due(now=now + timedelta(seconds=10)))

  assert len(results) == 1
  assert results[0]["status"] == "started"
  assert results[0]["run_id"] == dispatched_ids[0]
  assert len(dispatched_ids) == 1
  stored = store.get_for_owner("alice", "sched_f1")
  assert stored is not None
  assert stored["next_run_at"] > "2026-01-01T00:00:00Z"
  assert stored["timer_occurrence"]["phase"] == "launched"
  assert stored["timer_occurrence"]["run_id"] == dispatched_ids[0]
