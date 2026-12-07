from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from agent_gateway.commercial_work_start import (
  CommercialWorkStartGate,
  Consumed,
  ConsumedNotRunnable,
  NotConsumed,
)
from agent_gateway.direct_turn import (
  DirectTurnBusyError,
  compose_session_runtime,
  open_direct_turn,
)
from agent_gateway.event_log import (
  CursorAheadOfRunError,
  EventLog,
  RunPhase,
  TurnRef,
  UserEventBus,
  step_event_run,
)
from agent_gateway.session import (
  GatewaySession,
  SLOT_VACANT,
  SessionLife,
  SessionRegistrationRefused,
  SessionStore,
  SessionStream,
  SlotAttached,
  SlotAttachedOutcome,
  SlotBusy,
  SlotFinishLost,
  SlotFinished,
  SlotLost,
  SlotRefused,
  SlotReserved,
  SlotReservedOutcome,
  SlotSpendRefused,
  TurnClaim,
  step_session_life,
  step_turn_slot,
)
from agent_gateway.single_user_policy import ApprovalSettings
from agent_gateway.work_authorization_consumption import (
  WorkAuthorizationConsumedNotRunnable,
  WorkAuthorizationConsumptionStore,
)


def _make_session(store: SessionStore | None = None, *, session_id: str | None = None) -> GatewaySession:
  if store is not None:
    session = store.create_session("hash", user_id="u1", owner_user_id="u1")
    return session
  return GatewaySession(
    session_id=session_id or f"sess_{uuid4().hex[:8]}",
    api_key_hash="hash",
    created_at=100,
    expires_at=3700,
    user_id="u1",
    owner_user_id="u1",
    incarnation=1,
  )


# ---------------------------------------------------------------------------
# 1. Pure transition table tests: every (state, event) pair
# ---------------------------------------------------------------------------


def test_step_session_life_full_table() -> None:
  assert step_session_life(None, "register") == (SessionLife.LIVE, "registered")
  assert step_session_life(SessionLife.GONE, "register") == (SessionLife.LIVE, "registered")
  assert step_session_life(SessionLife.LIVE, "register") == (SessionLife.LIVE, "refused:id_live")
  assert step_session_life(SessionLife.RETIRING, "register") == (
    SessionLife.RETIRING,
    "refused:prior_retiring",
  )

  assert step_session_life(None, "expire") == (None, "not_found")
  assert step_session_life(SessionLife.GONE, "expire") == (SessionLife.GONE, "not_found")
  assert step_session_life(SessionLife.LIVE, "expire") == (SessionLife.RETIRING, "retiring")
  assert step_session_life(SessionLife.RETIRING, "expire") == (
    SessionLife.RETIRING,
    "already_retiring",
  )

  assert step_session_life(None, "retire_complete") == (None, "refused")
  assert step_session_life(SessionLife.LIVE, "retire_complete") == (SessionLife.LIVE, "refused")
  assert step_session_life(SessionLife.RETIRING, "retire_complete") == (SessionLife.GONE, "gone")
  assert step_session_life(SessionLife.GONE, "retire_complete") == (SessionLife.GONE, "refused")


def test_step_turn_slot_full_table() -> None:
  ref1 = TurnRef("s1", 1, 1)
  ref2 = TurnRef("s1", 1, 2)
  c_chat = TurnClaim(ref1, "chat")
  c_direct = TurnClaim(ref1, "direct")
  c_other = TurnClaim(ref2, "chat")
  turn = SessionStream(event_log=EventLog(session_id="s1"), runner_task=None)

  # VACANT
  assert step_turn_slot(SLOT_VACANT, SessionLife.LIVE, "reserve", new_claim=c_chat) == (
    SlotReserved(c_chat),
    "reserved",
  )
  assert step_turn_slot(SLOT_VACANT, SessionLife.RETIRING, "reserve", new_claim=c_chat) == (
    SLOT_VACANT,
    "refused:session_retired",
  )
  assert step_turn_slot(SLOT_VACANT, SessionLife.GONE, "reserve", new_claim=c_chat) == (
    SLOT_VACANT,
    "refused:session_retired",
  )
  assert step_turn_slot(SLOT_VACANT, SessionLife.LIVE, "attach", claim=c_chat, turn=turn) == (
    SLOT_VACANT,
    "lost:claim_lost",
  )
  assert step_turn_slot(
    SLOT_VACANT, SessionLife.RETIRING, "attach", claim=c_chat, turn=turn, revoked=True
  ) == (SLOT_VACANT, "lost:session_retired")
  assert step_turn_slot(SLOT_VACANT, SessionLife.LIVE, "finish", claim=c_chat) == (
    SLOT_VACANT,
    "lost:claim_lost",
  )
  assert step_turn_slot(SLOT_VACANT, SessionLife.LIVE, "retire") == (SLOT_VACANT, "vacant")

  # RESERVED
  reserved = SlotReserved(c_chat)
  assert step_turn_slot(reserved, SessionLife.LIVE, "reserve", new_claim=c_other) == (
    reserved,
    "busy:preparing",
  )
  assert step_turn_slot(reserved, SessionLife.LIVE, "attach", claim=c_chat, turn=turn) == (
    SlotAttached(c_chat, turn),
    "attached",
  )
  assert step_turn_slot(reserved, SessionLife.LIVE, "attach", claim=c_other, turn=turn) == (
    reserved,
    "lost:claim_lost",
  )
  assert step_turn_slot(reserved, SessionLife.LIVE, "finish", claim=c_chat) == (
    SLOT_VACANT,
    "finished",
  )
  assert step_turn_slot(reserved, SessionLife.LIVE, "finish", claim=c_other) == (
    reserved,
    "lost:claim_lost",
  )
  assert step_turn_slot(reserved, SessionLife.RETIRING, "retire") == (SLOT_VACANT, "revoked")

  # ATTACHED
  attached_chat = SlotAttached(c_chat, turn)
  attached_direct = SlotAttached(c_direct, turn)
  assert step_turn_slot(
    attached_chat, SessionLife.LIVE, "reserve", new_claim=c_other, turn_has_terminal=False
  ) == (attached_chat, "busy:answering")
  assert step_turn_slot(
    attached_chat, SessionLife.LIVE, "reserve", new_claim=c_other, turn_has_terminal=True
  ) == (attached_chat, "busy:settling")
  assert step_turn_slot(attached_chat, SessionLife.LIVE, "attach", claim=c_chat, turn=turn) == (
    attached_chat,
    "lost:claim_lost",
  )
  assert step_turn_slot(attached_chat, SessionLife.LIVE, "finish", claim=c_other) == (
    attached_chat,
    "lost:claim_lost",
  )
  assert step_turn_slot(attached_chat, SessionLife.LIVE, "finish", claim=c_chat) == (
    SLOT_VACANT,
    "finished_replayable",
  )
  assert step_turn_slot(attached_direct, SessionLife.LIVE, "finish", claim=c_direct) == (
    SLOT_VACANT,
    "finished",
  )
  assert step_turn_slot(attached_chat, SessionLife.RETIRING, "retire") == (
    attached_chat,
    "attached",
  )


def test_step_event_run_full_table() -> None:
  r1 = TurnRef("s1", 1, 1)
  r2 = TurnRef("s1", 1, 2)
  r_inc2 = TurnRef("s1", 2, 1)

  # absent
  assert step_event_run(None, None, None, "open_turn", ref=r1) == (RunPhase.OPEN, r1, 1, "opened")
  assert step_event_run(None, None, None, "close_turn", ref=r1) == (None, None, None, "lost")
  assert step_event_run(None, None, None, "finalize", incarnation=1) == (None, None, None, "absent")
  assert step_event_run(None, None, None, "publish", scope=r1) == (None, None, None, "stale")
  assert step_event_run(None, None, None, "publish", scope=None) == (
    RunPhase.OPEN,
    None,
    None,
    "append",
  )

  # OPEN
  assert step_event_run(RunPhase.OPEN, r1, 1, "open_turn", ref=r2) == (
    RunPhase.OPEN,
    r2,
    1,
    "opened",
  )
  assert step_event_run(RunPhase.OPEN, r2, 1, "open_turn", ref=r1) == (
    RunPhase.OPEN,
    r2,
    1,
    "stale",
  )
  assert step_event_run(RunPhase.OPEN, r1, 1, "close_turn", ref=r1) == (
    RunPhase.IDLE,
    r1,
    1,
    "closed",
  )
  assert step_event_run(RunPhase.OPEN, r1, 1, "close_turn", ref=r2) == (
    RunPhase.OPEN,
    r1,
    1,
    "lost",
  )
  assert step_event_run(RunPhase.OPEN, r1, 1, "finalize", incarnation=1) == (
    RunPhase.FINAL,
    r1,
    1,
    "finalized",
  )
  assert step_event_run(RunPhase.OPEN, r_inc2, 2, "finalize", incarnation=1) == (
    RunPhase.OPEN,
    r_inc2,
    2,
    "lost",
  )
  assert step_event_run(RunPhase.OPEN, r1, 1, "publish", scope=r1) == (
    RunPhase.OPEN,
    r1,
    1,
    "append",
  )
  assert step_event_run(RunPhase.OPEN, r1, 1, "publish", scope=1) == (
    RunPhase.OPEN,
    r1,
    1,
    "append",
  )
  assert step_event_run(RunPhase.OPEN, r1, 1, "publish", scope=r2) == (
    RunPhase.OPEN,
    r1,
    1,
    "stale",
  )
  assert step_event_run(RunPhase.OPEN, r1, 1, "evict", version_matches=True, has_reader=False) == (
    RunPhase.OPEN,
    r1,
    1,
    "lost",
  )

  # IDLE
  assert step_event_run(RunPhase.IDLE, r1, 1, "open_turn", ref=r2) == (
    RunPhase.OPEN,
    r2,
    1,
    "opened",
  )
  assert step_event_run(RunPhase.IDLE, r2, 1, "open_turn", ref=r1) == (
    RunPhase.IDLE,
    r2,
    1,
    "stale",
  )
  assert step_event_run(RunPhase.IDLE, r1, 1, "close_turn", ref=r1) == (
    RunPhase.IDLE,
    r1,
    1,
    "lost",
  )
  assert step_event_run(RunPhase.IDLE, r1, 1, "finalize", incarnation=1) == (
    RunPhase.FINAL,
    r1,
    1,
    "finalized",
  )
  assert step_event_run(RunPhase.IDLE, r1, 1, "publish", scope=r1) == (
    RunPhase.IDLE,
    r1,
    1,
    "stale",
  )
  assert step_event_run(RunPhase.IDLE, r1, 1, "publish", scope=1) == (
    RunPhase.IDLE,
    r1,
    1,
    "append",
  )
  assert step_event_run(RunPhase.IDLE, r1, 1, "evict", version_matches=True, has_reader=False) == (
    RunPhase.IDLE,
    r1,
    1,
    "buffer_dropped",
  )
  assert step_event_run(RunPhase.IDLE, r1, 1, "evict", version_matches=True, has_reader=True) == (
    RunPhase.IDLE,
    r1,
    1,
    "lost",
  )

  # FINAL
  assert step_event_run(RunPhase.FINAL, r1, 1, "open_turn", ref=r2) == (
    RunPhase.FINAL,
    r1,
    1,
    "refused:final",
  )
  assert step_event_run(RunPhase.FINAL, r1, 1, "open_turn", ref=r_inc2) == (
    RunPhase.OPEN,
    r_inc2,
    2,
    "opened",
  )
  assert step_event_run(RunPhase.FINAL, r1, 1, "close_turn", ref=r1) == (
    RunPhase.FINAL,
    r1,
    1,
    "lost",
  )
  assert step_event_run(RunPhase.FINAL, r1, 1, "finalize", incarnation=2) == (
    RunPhase.FINAL,
    r1,
    1,
    "lost",
  )
  assert step_event_run(RunPhase.FINAL, r1, 1, "publish", scope=r1) == (
    RunPhase.FINAL,
    r1,
    1,
    "refused:final",
  )
  assert step_event_run(RunPhase.FINAL, None, None, "publish", scope=None) == (
    RunPhase.FINAL,
    None,
    None,
    "append",
  )
  assert step_event_run(RunPhase.FINAL, r1, 1, "evict", version_matches=True, has_reader=False) == (
    None,
    None,
    None,
    "evicted",
  )


# ---------------------------------------------------------------------------
# 2. SessionStore life: incarnation, retirement revokes reservation, register refusal
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_retirement_revokes_reservation_and_blocks_reregister_until_gone() -> None:
  store = SessionStore()
  s1 = _make_session(store)
  assert s1.life is SessionLife.LIVE
  assert s1.incarnation == 1

  # Reserve a turn slot, then expire the session while RESERVED.
  res = s1.reserve_turn("chat")
  assert isinstance(res, SlotReservedOutcome)
  claim = res.claim
  assert s1.turn_phase() == "preparing"

  gate = asyncio.Event()

  async def _slow_hook(_session: GatewaySession) -> None:
    await gate.wait()

  store.add_on_expiry(_slow_hook)
  store.expire_session(s1.session_id)

  # Synchronously: life is RETIRING and reservation is revoked (slot VACANT).
  assert s1.life is SessionLife.RETIRING
  assert s1.turn_phase() == "idle"
  assert store.get_session(s1.session_id) is None

  # Attempting to attach_spending under the revoked claim returns Lost("session_retired")
  # without calling spend().
  spent = False

  def _spend() -> Consumed:
    nonlocal spent
    spent = True
    return Consumed(None)

  turn = SessionStream(event_log=EventLog(session_id=s1.session_id), runner_task=None)
  attach_out = s1.attach_turn_spending(claim, turn, _spend)
  assert attach_out == SlotLost("session_retired")
  assert spent is False

  # Registering a new session under the same id while prior is RETIRING is refused.
  s2 = GatewaySession(
    session_id=s1.session_id,
    api_key_hash="hash",
    created_at=100,
    expires_at=3700,
    user_id="u1",
    owner_user_id="u1",
  )
  with pytest.raises(SessionRegistrationRefused) as exc_info:
    store.register_session(s2)
  assert exc_info.value.reason == "prior_retiring"

  # Release the hook -> s1 becomes GONE -> s2 can now register with incarnation 2.
  gate.set()
  await s1.await_gone()
  assert s1.life is SessionLife.GONE
  store.register_session(s2)
  assert s2.life is SessionLife.LIVE
  assert s2.incarnation == 2


@pytest.mark.asyncio
async def test_attached_slot_blocks_retirement_until_finished() -> None:
  store = SessionStore()
  s1 = _make_session(store)
  res = s1.reserve_turn("chat")
  assert isinstance(res, SlotReservedOutcome)
  turn = SessionStream(event_log=EventLog(session_id=s1.session_id), runner_task=None)
  assert isinstance(s1.attach_turn(res.claim, turn), SlotAttachedOutcome)

  store.expire_session(s1.session_id)
  await s1.await_expiry_hooks_done()
  # Still RETIRING because the attached slot is an expiry blocker.
  assert s1.life is SessionLife.RETIRING
  assert store.sessions.get(s1.session_id) is s1

  # Finishing the turn unblocks retirement -> GONE.
  fin = s1.finish_turn(res.claim)
  assert isinstance(fin, SlotFinished)
  await asyncio.wait_for(s1.await_gone(), timeout=1.0)
  assert s1.life is SessionLife.GONE
  assert s1.session_id not in store.sessions


# ---------------------------------------------------------------------------
# 3. attach_turn_spending 3-outcome paid consume
# ---------------------------------------------------------------------------


def test_attach_turn_spending_three_outcomes() -> None:
  session = _make_session()
  turn = SessionStream(event_log=EventLog(session_id=session.session_id), runner_task=None)

  # Outcome 1: NotConsumed -> stays RESERVED until caller calls finish_turn.
  res1 = session.reserve_turn("chat")
  assert isinstance(res1, SlotReservedOutcome)
  out1 = session.attach_turn_spending(
    res1.claim,
    turn,
    lambda: NotConsumed(code="commercial_work_start_unavailable", message="no", status_code=503),
  )
  assert out1 == SlotSpendRefused(
    kind="not_consumed",
    code="commercial_work_start_unavailable",
    message="no",
    status_code=503,
  )
  assert session.turn_phase() == "preparing"
  assert session.active_turn is None
  assert isinstance(session.finish_turn(res1.claim), SlotFinished)
  assert session.turn_phase() == "idle"

  # Outcome 2: ConsumedNotRunnable -> stays RESERVED, attaches nothing, finish_turn frees slot.
  res2 = session.reserve_turn("chat")
  assert isinstance(res2, SlotReservedOutcome)
  out2 = session.attach_turn_spending(
    res2.claim,
    turn,
    lambda: ConsumedNotRunnable(
      code="commercial_work_authority_consumed_not_runnable",
      message="expired during commit",
      status_code=409,
    ),
  )
  assert out2 == SlotSpendRefused(
    kind="consumed_not_runnable",
    code="commercial_work_authority_consumed_not_runnable",
    message="expired during commit",
    status_code=409,
  )
  assert session.turn_phase() == "preparing"
  assert session.active_turn is None
  assert isinstance(session.finish_turn(res2.claim), SlotFinished)
  assert session.turn_phase() == "idle"

  # Outcome 3: Consumed -> ATTACHED with context.
  res3 = session.reserve_turn("chat")
  assert isinstance(res3, SlotReservedOutcome)
  sentinel_ctx: Any = object()
  out3 = session.attach_turn_spending(
    res3.claim,
    turn,
    lambda: Consumed(context=sentinel_ctx),
  )
  assert isinstance(out3, SlotAttachedOutcome)
  assert out3.context is sentinel_ctx
  assert session.active_turn is turn
  assert session.turn_phase() == "answering"
  assert isinstance(session.finish_turn(res3.claim), SlotFinished)
  assert isinstance(session.finish_turn(res3.claim), SlotFinishLost)


def test_consumption_store_post_commit_expiry_raises_consumed_not_runnable(tmp_path: Path) -> None:
  base = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
  ticks = iter([base, base + timedelta(seconds=120)])
  store = WorkAuthorizationConsumptionStore(
    tmp_path / "consumptions.sqlite3",
    clock=lambda: next(ticks),
  )
  from hank_contracts.commercial_work import VerifiedWorkAuthorization

  auth = VerifiedWorkAuthorization(
    schema_version=4,
    authorization_id=uuid4(),
    token_sha256="sha256:" + ("a" * 64),
    key_id="k1",
    environment="dev",
    execution_context_id=uuid4(),
    workflow_run_id=uuid4(),
    workflow_attempt_group_id=uuid4(),
    workflow_attempt_number=1,
    retry_of_workflow_run_id=None,
    workflow_attempt_kind="initial",
    primary_inference_observability="hank_byok_observed",
    funding_route_id=uuid4(),
    provider="anthropic",
    billing_mode="byok",
    reservation_id=None,
    operation="chat",
    capability_id="session_driver",
    request_id="req-1",
    session_id="sess-1",
    issued_at=int(base.timestamp()) - 10,
    expires_at=int(base.timestamp()) + 60,
    credential_principal="user",
    reserved_spend_microusd=None,
  )
  with pytest.raises(WorkAuthorizationConsumedNotRunnable) as exc_info:
    store.attach_once(auth)
  assert exc_info.value.record is not None
  assert exc_info.value.record.authorization_id == auth.authorization_id
  assert store.get(auth.authorization_id) is not None


# ---------------------------------------------------------------------------
# 4. direct_turn preserves last_replayable_turn and compose_session_runtime takes no slot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_direct_turn_preserves_last_replayable_turn_and_compose_takes_no_slot() -> None:
  from gateway_test_support.approval_policy_test_support import tenant_approval_store

  session = _make_session()
  session.approval_store = tenant_approval_store()

  # Finish a prior chat turn so last_replayable_turn is populated.
  prior_log = EventLog(session_id=session.session_id)
  prior_log.append({"type": "text_delta", "text": "hello"})
  prior_log.append({"type": "stream_complete", "terminal_disposition": "completed"})
  prior_turn = SessionStream(event_log=prior_log, runner_task=None)
  res = session.reserve_turn("chat")
  assert isinstance(res, SlotReservedOutcome)
  assert isinstance(session.attach_turn(res.claim, prior_turn), SlotAttachedOutcome)
  fin = session.finish_turn(res.claim)
  assert isinstance(fin, SlotFinished) and fin.recorded_replayable is True
  assert session.replayable_turn() is prior_turn

  class _FakeRuntime:
    def build_runner(self, _event_log, _sid, _created):
      dispatcher = SimpleNamespace(
        bind_research_file_activity_owner=lambda _fn: None,
        run_context=None,
      )
      return SimpleNamespace(
        dispatcher=dispatcher,
        ensure_research_file_activity=lambda: None,
        _release_write_lease=lambda: None,
        release_research_file_activity_lease_if_owned=lambda: None,
        _agent_session_log=None,
      )

    async def on_disconnect(self) -> None:
      pass

  app_state = SimpleNamespace(
    gateway_build_chat_runtime=MagicMock(),
    auth=MagicMock(),
    autonomous_storage_root=None,
  )

  async def _build_rt(*_a, **_kw):
    return _FakeRuntime()

  def _prep(*_a, **_kw):
    return SimpleNamespace(request=SimpleNamespace(), channel="web")

  async with open_direct_turn(
    session,
    app_state=app_state,
    request_id="req-direct",
    prepare_turn_fn=_prep,
    build_runtime_fn=_build_rt,
  ):
    # During the direct turn, replayable_turn() STILL returns the prior chat turn!
    assert session.turn_phase() == "answering"
    assert session.replayable_turn() is prior_turn
    # A second direct turn is refused as busy.
    with pytest.raises(DirectTurnBusyError):
      async with open_direct_turn(
        session,
        app_state=app_state,
        request_id="req-direct-2",
        prepare_turn_fn=_prep,
        build_runtime_fn=_build_rt,
      ):
        pass
    # compose_session_runtime takes no slot and succeeds while a turn is running.
    async with compose_session_runtime(
      session,
      app_state=app_state,
      request_id="req-cap",
      prepare_turn_fn=_prep,
      build_runtime_fn=_build_rt,
    ):
      pass

  # After direct turn finishes, slot is idle and prior chat turn is STILL replayable!
  assert session.turn_phase() == "idle"
  assert session.replayable_turn() is prior_turn


# ---------------------------------------------------------------------------
# 5. UserEventBus lifecycle: IDLE eviction keeps cursor, follower stays open, 409 ahead
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_event_bus_idle_eviction_preserves_cursor_and_rejects_ahead_cursor() -> None:
  bus = UserEventBus()
  bus._cleanup_delay_seconds = 0.01

  # Absent run + after_seq > 0 raises CursorAheadOfRunError.
  with pytest.raises(CursorAheadOfRunError):
    await bus.subscribe_entries("u1", control_run_id="r1", after_seq=1)

  ref1 = TurnRef("r1", 1, 1)
  assert bus.open_turn("u1", "r1", ref1) == "opened"
  assert await bus.publish_scoped("u1", "r1", {"type": "text_delta", "text": "a"}, scope=ref1) == "append"
  assert await bus.publish_scoped("u1", "r1", {"type": "stream_complete"}, scope=ref1) == "append"
  assert bus.close_turn("u1", "r1", ref1) == "closed"
  assert bus.run_phase("u1", "r1") is RunPhase.IDLE

  # Cursor ahead of issued seq (2) raises CursorAheadOfRunError.
  with pytest.raises(CursorAheadOfRunError):
    await bus.subscribe_entries("u1", control_run_id="r1", after_seq=3)

  # Wait for IDLE buffer eviction.
  await asyncio.sleep(0.05)
  assert bus.run_phase("u1", "r1") is RunPhase.IDLE

  # Follower subscribing with after_seq=0 after IDLE eviction gets replay_truncated
  # and stays open to receive turn 2 starting at seq 3!
  sub = await bus.subscribe_entries("u1", control_run_id="r1", after_seq=0)
  try:
    trunc = await asyncio.wait_for(sub.__anext__(), timeout=1.0)
    assert trunc.event["type"] == "replay_truncated"
    assert trunc.event["dropped_before_seq"] == 3

    ref2 = TurnRef("r1", 1, 2)
    assert bus.open_turn("u1", "r1", ref2) == "opened"
    # Stale ref1 publish is ignored.
    assert await bus.publish_scoped("u1", "r1", {"type": "stale"}, scope=ref1) == "stale"
    assert await bus.publish_scoped("u1", "r1", {"type": "text_delta", "text": "b"}, scope=ref2) == "append"
    ev = await asyncio.wait_for(sub.__anext__(), timeout=1.0)
    assert ev.seq == 3
    assert ev.event["text"] == "b"

    # Finalizing ends the follower stream cleanly.
    assert bus.finalize("u1", "r1", incarnation=1) == "finalized"
    with pytest.raises(StopAsyncIteration):
      await asyncio.wait_for(sub.__anext__(), timeout=1.0)
  finally:
    await sub.aclose()
  await bus.shutdown()


# ---------------------------------------------------------------------------
# 6. Runner cancel before first step & raise in teardown -> slot VACANT + run IDLE
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runner_cancelled_before_first_step_and_teardown_raise_leave_slot_vacant_and_run_idle() -> None:
  from agent_gateway.server_chat_helpers import _close_turn_stream

  bus = UserEventBus()
  session = _make_session()

  # Case A: runner cancelled before its first step (gated on start_signal),
  # with synchronous finish_turn(claim) before cancel() + done_callback.
  res_a = session.reserve_turn("chat")
  assert isinstance(res_a, SlotReservedOutcome)
  claim_a = res_a.claim
  start_a = asyncio.Event()

  async def _gated_runner() -> None:
    await start_a.wait()

  task_a = asyncio.create_task(_gated_runner())

  def _done_a(_t: asyncio.Task) -> None:
    session.finish_turn(claim_a, close_stream=_close_turn_stream)
    bus.close_turn("u1", session.session_id, claim_a.ref)

  task_a.add_done_callback(_done_a)
  # Simulate non-Attached path: finish synchronously before cancel.
  assert isinstance(session.finish_turn(claim_a, close_stream=_close_turn_stream), SlotFinished)
  assert session.turn_phase() == "idle"
  task_a.cancel()
  await asyncio.gather(task_a, return_exceptions=True)
  assert session.turn_phase() == "idle"

  # Case B: runner attaches, opens run turn, and raises inside teardown.
  res_b = session.reserve_turn("chat")
  assert isinstance(res_b, SlotReservedOutcome)
  claim_b = res_b.claim
  turn_b = SessionStream(event_log=EventLog(session_id=session.session_id, defer_terminal_close=True), runner_task=None)
  start_b = asyncio.Event()

  async def _failing_teardown_runner() -> None:
    await start_b.wait()
    try:
      await asyncio.sleep(0)
    finally:
      raise RuntimeError("teardown boom")

  task_b = asyncio.create_task(_failing_teardown_runner())
  turn_b.runner_task = task_b

  def _done_b(_t: asyncio.Task) -> None:
    session.finish_turn(claim_b, close_stream=_close_turn_stream)
    bus.close_turn("u1", session.session_id, claim_b.ref)

  task_b.add_done_callback(_done_b)
  assert isinstance(session.attach_turn(claim_b, turn_b), SlotAttachedOutcome)
  assert bus.open_turn("u1", session.session_id, claim_b.ref) == "opened"
  start_b.set()
  with pytest.raises(RuntimeError, match="teardown boom"):
    await task_b
  await asyncio.sleep(0)
  assert session.turn_phase() == "idle"
  assert session.replayable_turn() is turn_b
  assert bus.run_phase("u1", session.session_id) is RunPhase.IDLE
  await bus.shutdown()


# ---------------------------------------------------------------------------
# 7. Control-plane chat reserves the same slot and never marks duplicate on failed dispatch
# ---------------------------------------------------------------------------


def test_control_plane_chat_refused_while_preparing_and_retry_not_duplicate() -> None:
  import importlib.util
  from fastapi.testclient import TestClient

  mod_path = Path(__file__).parent / "control_plane" / "test_runs_chat_pr4.py"
  spec = importlib.util.spec_from_file_location("_test_runs_chat_pr4", mod_path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  _control_session = mod._control_session
  _headers = mod._headers
  _make_app = mod._make_app

  app = _make_app()
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={"kind": "chat", "message": "initial", "channel": "tui"},
    )
    assert start.status_code == 200, start.text
    chat_sid = start.json()["chat_session_id"]
    session = app.state.auth.session_store.get_session(chat_sid)
    assert session is not None

    # Reserve the slot as if /chat is preparing.
    res = session.reserve_turn("chat")
    assert isinstance(res, SlotReservedOutcome)
    assert session.turn_phase() == "preparing"

    # Control-plane message with request_id is refused 409 and MUST NOT mark parent_message_sent.
    refused = client.post(
      f"/api/control/runs/{chat_sid}/messages",
      headers=_headers(control),
      json={
        "messages": [{"role": "user", "content": "follow-up"}],
        "request_id": "msg-retry-1",
        "context": {"channel": "tui"},
      },
    )
    assert refused.status_code == 409, refused.text

    # Release the preparing reservation; retry with the exact same request_id must be delivered, not duplicate!
    session.finish_turn(res.claim)
    retried = client.post(
      f"/api/control/runs/{chat_sid}/messages",
      headers=_headers(control),
      json={
        "messages": [{"role": "user", "content": "follow-up"}],
        "request_id": "msg-retry-1",
        "context": {"channel": "tui"},
      },
    )
    assert retried.status_code == 200, retried.text
    assert retried.json()["delivery_status"] == "delivered"


# ---------------------------------------------------------------------------
# 10. Wave 5 audit regressions (Findings 1, 2, 4, 9 of impl-w-e204be.md)
# ---------------------------------------------------------------------------


def test_finish_turn_releases_slot_even_when_close_stream_raises() -> None:
  session = _make_session(session_id="sess-close-raises")
  res = session.reserve_turn("chat")
  assert isinstance(res, SlotReservedOutcome)
  turn = SessionStream(event_log=EventLog(), runner_task=None)
  assert isinstance(session.attach_turn(res.claim, turn), SlotAttachedOutcome)

  def _boom(_turn: SessionStream) -> None:
    raise RuntimeError("lease release failed")

  with pytest.raises(RuntimeError, match="lease release failed"):
    session.finish_turn(res.claim, close_stream=_boom)

  # Slot MUST be VACANT, replayable turn recorded, and events set even on closer raise.
  assert session.turn_phase() == "idle"
  assert session.active_turn is None
  assert session.replayable_turn() is turn
  assert turn.settled.is_set()
  # Next turn can immediately reserve.
  res2 = session.reserve_turn("chat")
  assert isinstance(res2, SlotReservedOutcome)


def test_post_insert_consumption_failures_map_to_consumed_not_runnable(tmp_path: Path, monkeypatch) -> None:
  from hank_contracts.commercial_work import VerifiedWorkAuthorization
  from agent_gateway.commercial_work_start import ConsumedNotRunnable, CommercialWorkStartGate

  now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
  store = WorkAuthorizationConsumptionStore(
    tmp_path / "consumptions.sqlite3",
    clock=lambda: now,
  )

  def _auth(req_id: str, token_char: str) -> VerifiedWorkAuthorization:
    return VerifiedWorkAuthorization(
      schema_version=4,
      authorization_id=uuid4(),
      token_sha256="sha256:" + (token_char * 64),
      key_id="k1",
      environment="dev",
      execution_context_id=uuid4(),
      workflow_run_id=uuid4(),
      workflow_attempt_group_id=uuid4(),
      workflow_attempt_number=1,
      retry_of_workflow_run_id=None,
      workflow_attempt_kind="initial",
      primary_inference_observability="hank_byok_observed",
      funding_route_id=uuid4(),
      provider="anthropic",
      billing_mode="byok",
      reservation_id=None,
      operation="chat",
      capability_id="session_driver",
      request_id=req_id,
      session_id="sess-1",
      issued_at=int((now - timedelta(seconds=10)).timestamp()),
      expires_at=int((now + timedelta(seconds=60)).timestamp()),
      credential_principal="user",
      reserved_spend_microusd=None,
    )

  # Case A: _secure_database_files raises OSError after commit (2nd call; 1st is in _connect) -> NEVER NotConsumed!
  secure_calls = 0

  def _fail_post_commit_secure() -> None:
    nonlocal secure_calls
    secure_calls += 1
    if secure_calls >= 2:
      raise OSError("chmod failed")

  monkeypatch.setattr(store, "_secure_database_files", _fail_post_commit_secure)
  with pytest.raises(WorkAuthorizationConsumedNotRunnable) as exc_info:
    store.attach_once(_auth("req-post-commit-oserror", "a"))
  assert exc_info.value.record is None

  # Case B: post-commit readback returns None -> NEVER NotConsumed!
  monkeypatch.setattr(store, "_secure_database_files", lambda: None)
  monkeypatch.setattr(store, "get", lambda _auth_id: None)
  with pytest.raises(WorkAuthorizationConsumedNotRunnable) as exc_info2:
    store.attach_once(_auth("req-not-visible", "b"))
  assert exc_info2.value.record is None

  # CommercialWorkStartGate.consume_outcome maps it to ConsumedNotRunnable (409).
  from agent_gateway.commercial_work_start import PendingCommercialWorkStart
  gate = CommercialWorkStartGate(
    enabled=True,
    claim_verifier=object(),  # type: ignore[arg-type]
    authorization_verifier=object(),  # type: ignore[arg-type]
    consumption_store=store,
    facts_resolver=object(),  # type: ignore[arg-type]
  )
  pending = PendingCommercialWorkStart(
    claim=object(),  # type: ignore[arg-type]
    authorization=_auth("req-gate-not-visible", "c"),
    _gate_binding=gate._binding,
  )
  outcome = gate.consume_outcome(pending)
  assert isinstance(outcome, ConsumedNotRunnable)
  assert outcome.status_code == 409
  assert outcome.reason == "consumed_not_runnable"


def test_chat_route_unexpected_spend_exception_does_not_wedge_session(tmp_path: Path) -> None:
  import importlib.util
  import sqlite3
  from fastapi.testclient import TestClient
  from agent_gateway.server import GatewayServerConfig, create_gateway_app

  mod_path = Path(__file__).parent / "control_plane" / "test_runs_chat_pr4.py"
  spec = importlib.util.spec_from_file_location("_test_runs_chat_pr4_spend", mod_path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)

  consume_calls = 0

  class _ExplodingGate:
    enabled = False

    def verify_claim(self, *_args, **_kwargs):
      return None

    def metered_seat(self, *_args, **_kwargs):
      return None

    def authorize_request(self, *_args, **_kwargs):
      return object()

    def consume_outcome(self, _pending):
      nonlocal consume_calls
      consume_calls += 1
      raise sqlite3.OperationalError("database is locked")

  async def _creds(_api_key: str, _request: Any) -> Any:
    return mod.ResolverResult(
      user_id="alice",
      channel="tui",
      signed_in_person=True,
      auth_config=mod.AuthConfig.from_dict({
        "provider": "anthropic",
        "billing_mode": "byok",
        "api_key": "test-user-secret",
      }),
      credential_principal="user",
      risk_user_id=101,
      model_entitled_capabilities=mod.CAPABILITY_IDS,
      model_entitled_keys=frozenset(mod.INITIAL_MODEL_REGISTRY.models),
    )

  async def _build_rt(session, request, channel, auth_manager, storage_root=None):
    _ = session, channel, auth_manager, storage_root
    ce = mod._bound_capability_execution(request)
    return mod.ChatRuntime(
      system_prompt="system",
      build_runner=lambda event_log, sid, started_at: mod._EchoTurnRunner(event_log, sid, started_at, ce),
      capability_execution=ce,
    )

  app = create_gateway_app(
    GatewayServerConfig(
      identity_resolver=mod.fake_identity_resolver,
      mcp_user_key_lookup=mod.fake_mcp_user_key_lookup,
      jwt_secret="spend-exc-test-secret-0123456789",
      valid_api_keys={mod.API_KEY},
      tenant_id="spend-exc-test",
      credentials_resolver=_creds,
      model_registry=mod.INITIAL_MODEL_REGISTRY,
      model_selection_policy=mod.INITIAL_MODEL_SELECTION_POLICY,
      build_chat_runtime=_build_rt,
      commercial_work_start_gate=_ExplodingGate(),  # type: ignore[arg-type]
    )
  )

  with TestClient(app) as client:
    init = client.post("/api/chat/init", json={"api_key": mod.API_KEY, "user_id": "alice"})
    assert init.status_code == 200, init.text
    sid = init.json()["session_id"]
    token = init.json()["session_token"]
    session = app.state.auth.session_store.get_session(sid)
    assert session is not None

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
      client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"user_id": "alice", "messages": [{"role": "user", "content": "hi"}], "context": {"channel": "tui"}},
      )
    assert consume_calls == 1

    # Session slot MUST NOT be wedged in RESERVED/preparing!
    assert session.turn_phase() == "idle"
    assert session.active_turn is None
    res = session.reserve_turn("chat")
    assert isinstance(res, SlotReservedOutcome)
    session.finish_turn(res.claim)


def test_event_log_first_seq_gives_distinct_active_turn_ids() -> None:
  from agent_gateway.server_chat_control_routes import _turn_id_for_stream

  session = _make_session(session_id="sess-turn-ids")
  t1 = SessionStream(event_log=EventLog(first_seq=1), runner_task=None)
  t2 = SessionStream(event_log=EventLog(first_seq=1), runner_task=None)
  id1 = _turn_id_for_stream(session, t1)
  id2 = _turn_id_for_stream(session, t2)
  assert id1 == t1.turn_id
  assert id2 == t2.turn_id
  assert id1 != id2
  assert id1.startswith("turn_")
  assert id2.startswith("turn_")


@pytest.mark.asyncio
async def test_direct_turn_snapshot_pairs_direct_turn_id_with_direct_turn_cursor() -> None:
  from agent_gateway.server_chat_control_routes import build_conversation_snapshot

  session = _make_session(session_id="sess-direct-snap")
  prior_log = EventLog(session_id="sess-direct-snap")
  for i in range(10):
    prior_log.append({"type": "text_delta", "text": str(i)})
  prior_log.append({"type": "stream_complete", "terminal_disposition": "completed"})
  prior_turn = SessionStream(event_log=prior_log, runner_task=None)
  r1 = session.reserve_turn("chat")
  assert isinstance(r1, SlotReservedOutcome)
  assert isinstance(session.attach_turn(r1.claim, prior_turn), SlotAttachedOutcome)
  session.finish_turn(r1.claim)
  assert session.replayable_turn() is prior_turn

  direct_log = EventLog(session_id="sess-direct-snap", defer_terminal_close=True)
  direct_log.append({"type": "tool_call_start", "tool_name": "read_file"})
  direct_turn = SessionStream(event_log=direct_log, runner_task=None)
  r2 = session.reserve_turn("direct")
  assert isinstance(r2, SlotReservedOutcome)
  assert isinstance(session.attach_turn(r2.claim, direct_turn), SlotAttachedOutcome)
  try:
    snap = await build_conversation_snapshot(session, app_state=SimpleNamespace())
    assert snap.phase == "running"
    assert snap.active_turn_id == direct_turn.turn_id
    # Must pair with direct_turn's cursor (1), NOT prior_turn's cursor (11)!
    assert snap.last_seq == 1
  finally:
    session.finish_turn(r2.claim)


