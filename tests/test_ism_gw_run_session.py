from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from agent_gateway.direct_turn import DirectTurnBusyError, open_direct_turn
from agent_gateway.event_log import EventLog, RunPhase, TurnRef, UserEventBus
from agent_gateway.server_chat_helpers import _dispatch_chat_turn
from agent_gateway.server_chat_transcripts import (
  _compute_cumulative_session_recap_payload,
  _write_transcript,
  _write_turn_transcript_entry,
)
from agent_gateway.server_models import ChatTurnInputs
from agent_gateway.session import GatewaySession, SessionLife, SessionStream
from agent_gateway.task_registry import EVENT_SCHEMA_VERSION, TaskRegistry, TaskState


def _make_session(session_id: str = "sess_ism_1") -> GatewaySession:
  return GatewaySession(
    session_id=session_id,
    api_key_hash="hash_1",
    created_at=1000,
    expires_at=9999999999,
    user_id="user_1",
    owner_user_id="user_1",
    channel="excel",
  )


@pytest.mark.asyncio
async def test_f1_concurrent_direct_turns_do_not_leave_session_stuck_busy() -> None:
  """F1: Two concurrent open_direct_turn calls must not race past busy check and restore a settled predecessor."""
  session = _make_session("sess_f1_direct")
  policy_entered = asyncio.Event()
  policy_release = asyncio.Event()
  call_count = 0

  async def slow_policy(*args: Any, **kwargs: Any) -> Any:
    nonlocal call_count
    call_count += 1
    policy_entered.set()
    await policy_release.wait()
    return None

  class _FakeRunner:
    _agent_session_log = None
    dispatcher = SimpleNamespace(
      bind_research_file_activity_owner=lambda _fn: None,
      run_context=None,
    )

    def ensure_research_file_activity(self) -> None:
      return None

    def _release_write_lease(self) -> None:
      return None

    def release_research_file_activity_lease_if_owned(self) -> None:
      return None

  class _FakeRuntime:
    def build_runner(self, *_args: Any, **_kwargs: Any) -> _FakeRunner:
      return _FakeRunner()

    async def on_disconnect(self) -> None:
      return None

  async def fake_build_runtime(*_args: Any, **_kwargs: Any) -> _FakeRuntime:
    return _FakeRuntime()

  def fake_prepare_turn(sess: GatewaySession, *_args: Any, **_kwargs: Any) -> Any:
    return SimpleNamespace(session_id=sess.session_id, request=SimpleNamespace(), channel="excel")

  app_state = SimpleNamespace(
    gateway_build_chat_runtime=object(),
    auth=object(),
    autonomous_storage_root=None,
  )

  async def run_one(req_id: str) -> str:
    try:
      async with open_direct_turn(
        session,
        app_state=app_state,
        request_id=req_id,
        prepare_turn_fn=fake_prepare_turn,
        build_runtime_fn=fake_build_runtime,
      ):
        await asyncio.sleep(0)
      return "ok"
    except DirectTurnBusyError:
      return "busy"

  with patch("agent_gateway.direct_turn.tenant_approval_settings", side_effect=slow_policy):
    task_a = asyncio.create_task(run_one("req_a"))
    await asyncio.wait_for(policy_entered.wait(), timeout=2.0)
    task_b = asyncio.create_task(run_one("req_b"))
    await asyncio.sleep(0.02)
    policy_release.set()
    outcomes = await asyncio.gather(task_a, task_b)

  assert sorted(outcomes) == ["busy", "ok"]
  assert session.active_turn is None
  assert session.turn_phase() == "idle"


@pytest.mark.asyncio
async def test_f2_event_bus_second_turn_cancels_cleanup_and_clears_terminated() -> None:
  """F2: Opening turn 2 on the same session cancels turn 1's IDLE eviction and keeps monotonic seqs."""
  bus = UserEventBus()
  bus._cleanup_delay_seconds = 0.05
  ref1 = TurnRef("sess_f2", 1, 1)
  ref2 = TurnRef("sess_f2", 1, 2)

  assert bus.open_turn("user_1", "sess_f2", ref1) == "opened"
  await bus.publish_scoped("user_1", "sess_f2", {"type": "text_delta", "text": "t1"}, scope=ref1)
  assert bus.close_turn("user_1", "sess_f2", ref1) == "closed"

  # Turn 2 begins before turn 1's deferred eviction fires.
  assert bus.open_turn("user_1", "sess_f2", ref2) == "opened"
  await bus.publish_scoped("user_1", "sess_f2", {"type": "text_delta", "text": "t2_a"}, scope=ref2)

  # A scoped subscriber attaching during turn 2 sees OPEN (not FINAL).
  sub = await bus.subscribe_entries("user_1", control_run_id="sess_f2", after_seq=0)
  try:
    assert bus.run_phase("user_1", "sess_f2") is RunPhase.OPEN
  finally:
    await sub.aclose()

  # Even with no subscriber, turn 1's old timer must NOT wipe turn 2's replay or reset seq to 1.
  await asyncio.sleep(0.08)
  await bus.publish_scoped("user_1", "sess_f2", {"type": "text_delta", "text": "t2_b"}, scope=ref2)
  sub2 = await bus.subscribe_entries("user_1", control_run_id="sess_f2", after_seq=1)
  try:
    seqs = [entry.seq for entry in sub2._replay_events]
    assert seqs == [2, 3], f"expected monotonic seqs [2, 3], got {seqs}"
  finally:
    await sub2.aclose()
  await bus.shutdown()


@pytest.mark.asyncio
async def test_f3_expired_session_refuses_late_turn_attachment() -> None:
  """F3: A session expired while a turn was preparing must refuse late attachment in _dispatch_chat_turn."""
  session = _make_session("sess_f3_expired")
  session.life = SessionLife.RETIRING
  event_log = EventLog(session_id=session.session_id, defer_terminal_close=True)
  turn = SessionStream(event_log=event_log, runner_task=None)

  async def _noop_on_event(_event: dict[str, Any]) -> None:
    return None

  prepared = SimpleNamespace(
    session_id=session.session_id,
    request=SimpleNamespace(
      request_id="req_f3",
      context={},
      metadata={},
      capability_execution_resolver=None,
      capability_execution=None,
      ui_blocks_contract=None,
      _bind_commercial_work_start=lambda _x: None,
      _bind_ui_blocks_run=lambda _x: None,
    ),
    channel="excel",
  )

  async def _fake_policy(*_a: Any, **_kw: Any) -> Any:
    return None

  with (
    patch("agent_gateway.server_chat_helpers.tenant_approval_settings", side_effect=_fake_policy),
    pytest.raises(Exception) as exc_info,
  ):
    await _dispatch_chat_turn(
      session,
      ChatTurnInputs(messages=[], request_id="req_f3", context={}, metadata=None, model_key=None),
      turn=turn,
      on_event=_noop_on_event,
      build_chat_runtime=lambda **_kw: None,  # type: ignore[arg-type]
      transcript_dir=None,
      prepared_turn=prepared,  # type: ignore[arg-type]
    )
  assert session.active_turn is None
  assert session.turn_phase() == "idle"
  assert getattr(exc_info.value, "status_code", None) in {401, 409}


def test_f4_transcript_append_failure_does_not_ack_seq(tmp_path: Path) -> None:
  """F4: A failed transcript append must not mark seq as written, so retry and recap still include it."""
  session = _make_session("sess_f4")
  event_log = EventLog(session_id=session.session_id, defer_terminal_close=True)
  entry = event_log.append({"type": "text_delta", "text": "important"})
  assert entry is not None
  active_turn = SessionStream(event_log=event_log, runner_task=None)

  # First attempt fails to open the JSONL file.
  with patch("builtins.open", side_effect=OSError("disk full")):
    _write_turn_transcript_entry(
      active_turn,
      int(entry.seq),
      {"type": "text_delta", "text": "important"},
      transcript_dir=tmp_path,
      session_id=session.session_id,
      user_id=session.user_id,
      channel=session.channel,
      write_transcript=_write_transcript,
    )

  assert int(entry.seq) not in active_turn.transcript_written_seqs

  # Cumulative recap while turn is in memory must still see the event because it is not on disk.
  recap = _compute_cumulative_session_recap_payload(
    session,
    active_turn,
    tmp_path,
    trigger="explicit",
    event_for_wire=lambda e, _log: dict(e.event),
  )
  assert recap["type"] == "session_recap"

  # Storage recovers: retry must now write it to disk and acknowledge the seq.
  _write_turn_transcript_entry(
    active_turn,
    int(entry.seq),
    {"type": "text_delta", "text": "important"},
    transcript_dir=tmp_path,
    session_id=session.session_id,
    user_id=session.user_id,
    channel=session.channel,
    write_transcript=_write_transcript,
  )
  assert int(entry.seq) in active_turn.transcript_written_seqs
  transcript_path = tmp_path / f"{session.session_id}.jsonl"
  assert transcript_path.exists()
  assert "important" in transcript_path.read_text(encoding="utf-8")


def test_f5_task_replay_rejects_idle_as_durable_completion_state() -> None:
  """F5: Replaying a task_completed event with final_state='idle' must fail settlement, not leave an IDLE task."""
  events = [
    {
      "type": "task_registered",
      "event_schema_version": EVENT_SCHEMA_VERSION,
      "task_id": "task_idle_1",
      "task_type": "shell",
      "description": "non-agent task",
      "created_at": 1000.0,
    },
    {
      "type": "task_completed",
      "task_id": "task_idle_1",
      "final_state": "idle",
      "result": {},
      "error": None,
      "completed_at": 1005.0,
    },
  ]
  registry = TaskRegistry()
  registry.load_from_events(events, complete=True)
  entry = registry.get("task_idle_1")
  assert entry is not None
  assert entry.state == TaskState.FAILED
  assert isinstance(entry.error, dict)
  assert entry.error.get("code") == "task_result_settlement_mismatch"
