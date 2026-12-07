from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agent_gateway.direct_turn import (
  DirectTurnBusyError,
  DirectTurnClaimLostError,
  DirectTurnError,
  DirectTurnSessionRetiredError,
  compose_session_runtime,
  open_direct_turn,
)
from agent_gateway.event_log import EventLog
from agent_gateway.runner import AgentRunner
from agent_gateway.session import (
  GatewaySession,
  SessionLife,
  SessionStream,
  SlotAttachedOutcome,
  SlotReservedOutcome,
)
from gateway_test_support.approval_policy_test_support import tenant_approval_store


@pytest.fixture
def direct_setup():
  previous_log = EventLog(session_id="direct-test")
  previous_log.append({"type": "stream_complete", "terminal_disposition": "completed"})
  previous = SessionStream(event_log=previous_log, runner_task=None)
  session = GatewaySession(
    session_id="direct-test",
    api_key_hash="hash",
    created_at=1,
    expires_at=3700,
    user_id="direct-owner",
    owner_user_id="direct-owner",
    channel="test",
    dispatch_scope={"previous": True},
    run_context=None,
    approval_store=tenant_approval_store(),
    last_replayable_turn=previous,
  )
  dispatcher = SimpleNamespace(
    run_context=object(), approval_store=object(),
    bind_research_file_activity_owner=Mock(),
  )
  # Specced from the real runner: a renamed lifecycle member is absent here too,
  # so the direct turn fails these tests instead of passing on a copied name.
  runner = Mock(spec=AgentRunner)
  runner.dispatcher = dispatcher
  runner._agent_session_log = object()
  setattr(session, "_gateway_dispatcher_deps", SimpleNamespace(approval_store=dispatcher.approval_store))
  runtime = SimpleNamespace(
    build_runner=Mock(return_value=runner), on_disconnect=AsyncMock(),
    system_prompt="system",
  )
  prepared = SimpleNamespace(request=object(), channel="test")
  state = SimpleNamespace(
    gateway_build_chat_runtime=object(), auth=object(), autonomous_storage_root=object(),
  )
  return SimpleNamespace(
    session=session, previous=previous, dispatcher=dispatcher, runner=runner,
    runtime=runtime, prepared=prepared, state=state,
    prepare=Mock(return_value=prepared), build=AsyncMock(return_value=runtime),
  )


def opening(setup, **kwargs):
  return open_direct_turn(
    setup.session, app_state=setup.state, request_id="request-test",
    prepare_turn_fn=setup.prepare, build_runtime_fn=setup.build, **kwargs,
  )


def composing(setup, **kwargs):
  return compose_session_runtime(
    setup.session, app_state=setup.state, request_id="request-test",
    prepare_turn_fn=setup.prepare, build_runtime_fn=setup.build, **kwargs,
  )


@pytest.mark.asyncio
async def test_claimed_turn_binds_and_restores(direct_setup):
  s = direct_setup
  async with opening(s, context={"dispatch_scope": {"new": True}}) as turn:
    active = s.session.active_turn
    assert active is not None
    assert active is not s.previous
    assert active.runtime_owner is s.runner
    assert s.session.turn_phase() == "answering"
    assert s.session.replayable_turn() is s.previous
    assert s.session.run_context is s.dispatcher.run_context
    assert s.session.dispatch_scope == {"new": True}
    assert turn.session is s.session
    assert turn.runtime is s.runtime
    assert turn.runner is s.runner
    assert turn.dispatcher is s.dispatcher
    assert turn.prepared_turn is s.prepared
    assert turn.approval_store is s.dispatcher.approval_store
    assert active.event_log is turn.event_log
    assert turn.event_log.defer_terminal_close
  assert s.session.active_turn is None
  assert s.session.turn_phase() == "idle"
  assert s.session.replayable_turn() is s.previous
  assert active.settled.is_set()
  s.runtime.on_disconnect.assert_awaited_once()
  s.runner._release_write_lease.assert_called_once()
  s.runner.release_research_file_activity_lease_if_owned.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy_mode", ["reserved", "attached"])
async def test_busy_refuses_before_preparation(direct_setup, busy_mode):
  s = direct_setup
  res = s.session.reserve_turn("chat")
  assert isinstance(res, SlotReservedOutcome)
  if busy_mode == "attached":
    assert isinstance(s.session.attach_turn(res.claim, s.previous), SlotAttachedOutcome)
  with pytest.raises(DirectTurnBusyError, match="^A turn is already running on this session$"):
    async with opening(s):
      pytest.fail("busy session admitted")
  s.prepare.assert_not_called()
  s.build.assert_not_called()
  if busy_mode == "attached":
    assert s.session.active_turn is s.previous


@pytest.mark.asyncio
async def test_unclaimed_preserves_session_state_even_when_busy(direct_setup):
  s = direct_setup
  res = s.session.reserve_turn("chat")
  assert isinstance(res, SlotReservedOutcome)
  assert isinstance(s.session.attach_turn(res.claim, s.previous), SlotAttachedOutcome)
  scope, run_context = s.session.dispatch_scope, s.session.run_context
  async with composing(s, context={"dispatch_scope": {"new": True}}):
    assert s.session.active_turn is s.previous
    assert s.session.turn_phase() == "settling"
    assert s.session.dispatch_scope is scope
    assert s.session.run_context is run_context
  assert s.session.active_turn is s.previous
  assert s.session.dispatch_scope is scope
  assert s.session.run_context is run_context
  s.runtime.on_disconnect.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("claim", [True, False])
async def test_only_a_claimed_composition_asks_the_build_to_capture_the_turn(direct_setup, claim):
  s = direct_setup
  cm = opening(s) if claim else composing(s)
  async with cm:
    pass
  assert s.prepare.call_args.args[1].claims_turn is claim


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["prepare", "build", "runner", "body", "disconnect", "write", "research"])
async def test_failures_release_and_restore(direct_setup, failure):
  s = direct_setup
  failing = {
    "prepare": s.prepare, "build": s.build, "runner": s.runtime.build_runner,
    "disconnect": s.runtime.on_disconnect, "write": s.runner._release_write_lease,
    "research": s.runner.release_research_file_activity_lease_if_owned,
  }
  if failure in failing:
    failing[failure].side_effect = RuntimeError(failure)
  with pytest.raises(RuntimeError, match=failure):
    async with opening(s):
      if failure == "body":
        raise RuntimeError("body")
  assert s.session.active_turn is None
  assert s.session.turn_phase() == "idle"
  assert s.session.replayable_turn() is s.previous
  if failure not in {"prepare", "build"}:
    s.runtime.on_disconnect.assert_awaited_once()
  if failure not in {"prepare", "build", "runner"}:
    s.runner._release_write_lease.assert_called_once()
    s.runner.release_research_file_activity_lease_if_owned.assert_called_once()


@pytest.mark.asyncio
async def test_active_research_lease_released_after_disconnect_failure(direct_setup):
  s = direct_setup
  lease = SimpleNamespace(release=Mock())
  s.runtime.on_disconnect.side_effect = RuntimeError("disconnect")
  active = None
  with pytest.raises(RuntimeError, match="disconnect"):
    async with opening(s):
      active = s.session.active_turn
      active.research_file_activity_lease = lease
  lease.release.assert_called_once()
  assert active is not None
  assert active.research_file_activity_lease is None
  assert active.settled.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("automatic", [True, False])
async def test_durable_preparation_once(direct_setup, automatic):
  s = direct_setup
  async with opening(s, prepare_durable_context=automatic) as turn:
    if not automatic:
      s.runner._prepare_run_durable_context.assert_not_awaited()
    await turn.prepare_durable_context()
    await turn.prepare_durable_context()
  s.runner._prepare_run_durable_context.assert_awaited_once()
  args, kwargs = s.runner._prepare_run_durable_context.call_args
  assert args == ([], "system")
  assert kwargs["selected_content_committed"] is True
  assert kwargs["runner_id"].startswith("runner_")


@pytest.mark.asyncio
async def test_durable_preparation_skips_missing_log(direct_setup):
  s = direct_setup
  s.runner._agent_session_log = None
  async with opening(s, prepare_durable_context=True):
    pass
  s.runner._prepare_run_durable_context.assert_not_called()


@pytest.mark.asyncio
async def test_durable_nonawaitable_releases_lifecycle(direct_setup):
  s = direct_setup
  s.runner._prepare_run_durable_context = Mock(return_value=None)
  with pytest.raises(TypeError, match="durable run preparation returned a non-awaitable"):
    async with opening(s, prepare_durable_context=True):
      pytest.fail("invalid durable preparation admitted")
  assert s.session.active_turn is None
  s.runtime.on_disconnect.assert_awaited_once()
  s.runner._release_write_lease.assert_called_once()


@pytest.mark.asyncio
async def test_cancellation_releases_lifecycle(direct_setup):
  import asyncio

  s = direct_setup
  active = None
  turn = None
  with pytest.raises(asyncio.CancelledError):
    async with opening(s) as turn:
      active = s.session.active_turn
      raise asyncio.CancelledError()
  assert s.session.active_turn is None
  assert s.session.turn_phase() == "idle"
  assert active is not None
  assert turn is not None
  assert active.settled.is_set()
  assert turn.event_log.append({"type": "after_close"}) is None
  s.runtime.on_disconnect.assert_awaited_once()
  s.runner._release_write_lease.assert_called_once()
  s.runner.release_research_file_activity_lease_if_owned.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("member", ["_release_write_lease", "release_research_file_activity_lease_if_owned"])
async def test_a_runner_without_a_release_member_fails_the_turn(direct_setup, member):
  s = direct_setup
  delattr(s.runner, member)
  with pytest.raises(AttributeError, match=member):
    async with opening(s):
      pass
  assert s.session.active_turn is None
  assert s.session.turn_phase() == "idle"


@pytest.mark.asyncio
async def test_a_runner_without_durable_preparation_fails_the_turn(direct_setup):
  s = direct_setup
  del s.runner._prepare_run_durable_context
  with pytest.raises(AttributeError, match="_prepare_run_durable_context"):
    async with opening(s, prepare_durable_context=True):
      pytest.fail("a turn without its durable run context was admitted")
  assert s.session.active_turn is None


@pytest.mark.asyncio
async def test_retired_session_raises_distinct_retired_error(direct_setup):
  s = direct_setup
  s.session.life = SessionLife.RETIRING
  s.session._retire_slot()
  with pytest.raises(DirectTurnSessionRetiredError) as exc_info:
    async with opening(s):
      pytest.fail("retiring session admitted direct turn")
  assert isinstance(exc_info.value, DirectTurnError)
  assert not isinstance(exc_info.value, DirectTurnBusyError)
  s.prepare.assert_not_called()


@pytest.mark.asyncio
async def test_revoked_claim_during_prepare_raises_distinct_claim_lost_error(direct_setup):
  s = direct_setup

  def _retire_during_prepare(*args, **kwargs):
    s.session.life = SessionLife.RETIRING
    s.session._retire_slot()
    return s.prepared

  s.prepare.side_effect = _retire_during_prepare
  with pytest.raises(DirectTurnClaimLostError) as exc_info:
    async with opening(s):
      pytest.fail("revoked reservation admitted direct turn")
  assert isinstance(exc_info.value, DirectTurnError)
  assert not isinstance(exc_info.value, DirectTurnBusyError)
  assert s.session.active_turn is None
  s.runtime.on_disconnect.assert_not_awaited()
