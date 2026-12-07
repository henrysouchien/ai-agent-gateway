from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import inspect
from typing import Any, AsyncIterator, Mapping
from uuid import uuid4

from .event_log import EventLog
from .session import (
  GatewaySession,
  SessionStream,
  SlotAttachedOutcome,
  SlotBusy,
  SlotLost,
  SlotRefused,
  SlotReservedOutcome,
  session_owner_user_id,
)
from .runner_tool_execution import AgentRunnerDispatcher
from .server_chat_helpers import (
  _close_turn_stream,
  call_build_chat_runtime,
  prepare_session_driver_turn,
)
from .server_models import ChatTurnInputs
from .single_user_policy import pin_approval_settings, tenant_approval_settings


class DirectTurnError(RuntimeError):
  """Base typed error for direct-turn slot transitions."""


class DirectTurnBusyError(DirectTurnError):
  def __init__(self) -> None:
    super().__init__("A turn is already running on this session")


class DirectTurnSessionRetiredError(DirectTurnError):
  def __init__(self, reason: str = "session_retired") -> None:
    self.reason = reason
    super().__init__(f"Session cannot accept a direct turn ({reason})")


class DirectTurnClaimLostError(DirectTurnError):
  def __init__(self, reason: str = "claim_lost") -> None:
    self.reason = reason
    super().__init__(f"Direct turn reservation was lost before attach ({reason})")


@dataclass
class DirectTurnSession:
  session: GatewaySession
  runtime: Any
  runner: Any
  dispatcher: AgentRunnerDispatcher
  event_log: EventLog
  approval_store: Any
  prepared_turn: Any
  _durable_context_prepared: bool = False

  async def prepare_durable_context(self) -> None:
    if self._durable_context_prepared:
      return
    # The runner's own members, read directly: a renamed member fails the turn
    # instead of silently skipping the durable run context.
    if self.runner._agent_session_log is not None:
      pending = self.runner._prepare_run_durable_context(
        [],
        getattr(self.runtime, "system_prompt", None),
        resume_initial_messages=None,
        top_level_user_input=None,
        selected_content_committed=True,
        runner_id=f"runner_{uuid4().hex}",
      )
      if not inspect.isawaitable(pending):
        raise TypeError("durable run preparation returned a non-awaitable")
      await pending
    self._durable_context_prepared = True


@asynccontextmanager
async def compose_session_runtime(
  session: GatewaySession,
  *,
  app_state: Any,
  request_id: str,
  context: Mapping[str, Any] | None = None,
  prepare_durable_context: bool = False,
  prepare_turn_fn: Any = prepare_session_driver_turn,
  build_runtime_fn: Any = call_build_chat_runtime,
  tool_surface: str | None = None,
) -> AsyncIterator[DirectTurnSession]:
  """Compose a read-only session runtime without claiming the session's turn slot."""

  approval_settings = await tenant_approval_settings(
    session.approval_store, session_owner_user_id(session), entry="direct turn",
  )
  with pin_approval_settings(approval_settings):
    async with _run_direct_session(
      session,
      app_state=app_state,
      request_id=request_id,
      context=context,
      claim=None,
      prepare_durable_context=prepare_durable_context,
      prepare_turn_fn=prepare_turn_fn,
      build_runtime_fn=build_runtime_fn,
      tool_surface=tool_surface,
    ) as direct_turn:
      yield direct_turn


@asynccontextmanager
async def open_direct_turn(
  session: GatewaySession,
  *,
  app_state: Any,
  request_id: str,
  context: Mapping[str, Any] | None = None,
  prepare_durable_context: bool = False,
  prepare_turn_fn: Any = prepare_session_driver_turn,
  build_runtime_fn: Any = call_build_chat_runtime,
  tool_surface: str | None = None,
) -> AsyncIterator[DirectTurnSession]:
  """Reserve, attach, run, and finish one direct (tool-door) turn on `session`."""

  reserve_outcome = session.reserve_turn("direct")
  if isinstance(reserve_outcome, SlotBusy):
    raise DirectTurnBusyError()
  if isinstance(reserve_outcome, SlotRefused):
    raise DirectTurnSessionRetiredError(reserve_outcome.reason)
  if not isinstance(reserve_outcome, SlotReservedOutcome):
    raise DirectTurnClaimLostError("unexpected_reserve_outcome")
  claim = reserve_outcome.claim
  try:
    # A direct turn is an interactive entry: it runs under its tenant's policy,
    # read once here; a store that cannot answer refuses it before any call.
    approval_settings = await tenant_approval_settings(
      session.approval_store, session_owner_user_id(session), entry="direct turn",
    )
    with pin_approval_settings(approval_settings):
      async with _run_direct_session(
        session,
        app_state=app_state,
        request_id=request_id,
        context=context,
        claim=claim,
        prepare_durable_context=prepare_durable_context,
        prepare_turn_fn=prepare_turn_fn,
        build_runtime_fn=build_runtime_fn,
        tool_surface=tool_surface,
      ) as direct_turn:
        yield direct_turn
  finally:
    session.finish_turn(claim, close_stream=_close_turn_stream)


@asynccontextmanager
async def _run_direct_session(
  session: GatewaySession,
  *,
  app_state: Any,
  request_id: str,
  context: Mapping[str, Any] | None,
  claim: Any | None,
  prepare_durable_context: bool,
  prepare_turn_fn: Any,
  build_runtime_fn: Any,
  tool_surface: str | None = None,
) -> AsyncIterator[DirectTurnSession]:
  claims_turn = claim is not None
  event_log = EventLog(session_id=session.session_id, defer_terminal_close=True)
  active_turn = SessionStream(event_log=event_log, runner_task=asyncio.current_task())
  runtime = None
  runner = None
  try:
    turn_context = dict(context or {})
    turn_context["channel"] = session.channel
    prepared_turn = prepare_turn_fn(
      session,
      ChatTurnInputs(messages=[], request_id=request_id, context=turn_context,
                     metadata=None, model_key=None, claims_turn=claims_turn,
                     tool_surface=tool_surface),
      build_chat_runtime=app_state.gateway_build_chat_runtime,
    )
    if claims_turn:
      attached = session.attach_turn(claim, active_turn)
      if isinstance(attached, SlotLost):
        raise DirectTurnClaimLostError(attached.reason)
      if not isinstance(attached, SlotAttachedOutcome):
        raise DirectTurnClaimLostError("attach_refused")
      if "dispatch_scope" in turn_context:
        session.dispatch_scope = turn_context["dispatch_scope"]
    runtime = await build_runtime_fn(
      app_state.gateway_build_chat_runtime,
      session=session,
      request=prepared_turn.request,
      channel=prepared_turn.channel,
      auth_manager=app_state.auth,
      storage_root=app_state.autonomous_storage_root,
    )
    runner = runtime.build_runner(event_log, session.session_id, float(session.created_at))
    dispatcher = runner.dispatcher
    dispatcher.bind_research_file_activity_owner(runner.ensure_research_file_activity)
    if claims_turn:
      active_turn.runtime_owner = runner
      session.run_context = dispatcher.run_context
    direct_turn = DirectTurnSession(
      session=session, runtime=runtime, runner=runner, dispatcher=dispatcher,
      prepared_turn=prepared_turn, event_log=event_log,
      approval_store=(
        session._gateway_dispatcher_deps.approval_store
        if session._gateway_dispatcher_deps is not None else None
      ),
    )
    if prepare_durable_context:
      await direct_turn.prepare_durable_context()
    yield direct_turn
  finally:
    try:
      try:
        if runtime is not None:
          await runtime.on_disconnect()
      finally:
        try:
          if runner is not None:
            runner._release_write_lease()
        finally:
          try:
            if runner is not None:
              runner.release_research_file_activity_lease_if_owned()
          finally:
            lease = active_turn.research_file_activity_lease
            active_turn.research_file_activity_lease = None
            if lease is not None:
              lease.release()
    finally:
      if not claims_turn:
        active_turn.settled.set()
        event_log.close()
