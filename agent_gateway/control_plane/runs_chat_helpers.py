from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

from fastapi import HTTPException, Request

from model_authority.binding import CapabilityResolutionError
from agent_gateway.approvals import PendingApprovalBlocksSendError, pending_approvals_blocking_send
from agent_gateway.control_run_lifecycle import CONTROL_RUN_FINAL_STATES_BY_KIND
from agent_gateway.event_log import EventLog
from agent_gateway.runner_introspection import exception_traceback_already_logged
from agent_gateway.session import (
  GatewaySession,
  SessionStream,
  session_owner_user_id,
)

from .runs_helpers import (
  ChatMessage,
  ChatRunResponse,
  _CONTROL_CHAT_TASK_PREFIX,
  _chat_run_from_session,
  _require_run_channel,
  _session_matches_owner,
  _session_owner_user_id,
  _session_has_cancel_event,
  _state_from_session,
)


class _PublishControlEvent(Protocol):
  async def __call__(
    self,
    *,
    user_id: str,
    control_run_id: str,
    event: dict[str, Any],
  ) -> None: ...


class _CleanupControlRun(Protocol):
  async def __call__(
    self,
    user_id: str,
    control_run_id: str,
  ) -> None: ...


log = logging.getLogger(__name__)


def _require_control_session(session: GatewaySession) -> None:
  # A control session is minted by the owner's gateway-key login and spans every
  # run, batch and readable resource the owner holds, while a chat bearer proves
  # only its own session (auth).
  if session.kind != "control":
    raise HTTPException(status_code=401, detail="Control session required")


def _require_chat_session_for_run(authenticated: GatewaySession, target: GatewaySession) -> None:
  # A chat bearer acts only on its own run; a control session acts on runs of its
  # owner in its own channel (auth).
  if authenticated.kind == "chat" and authenticated.session_id == target.session_id:
    return
  if authenticated.kind == "control" and _session_matches_owner(target, _session_owner_user_id(authenticated)):
    _require_run_channel(target.channel, authenticated.channel)
    return
  raise HTTPException(status_code=401, detail="Chat session token or matching control session required for this run")


def _transcript_dir_from_app_state(app_state: Any) -> Path | None:
  config = getattr(app_state, "gateway_config", None)
  raw = getattr(config, "transcript_dir", None)
  if raw is None:
    return None
  return Path(raw)


def _run_state_event(control_run_id: str, state: str) -> dict[str, Any]:
  return {
    "type": "run_state_changed",
    "run_id": control_run_id,
    "control_run_id": control_run_id,
    "kind": "chat",
    "state": state,
    "ts": int(time.time()),
  }


def _refuse_message_to_ended_chat_run(control_run_id: str, state: str) -> None:
  """Refuse a message to a chat run in a state the lifecycle owner says ends it.

  A messageable state takes the message; an active one is left to the one-writer and
  pending-approval refusals, which say to wait; any other state ends the run for good, and
  a follower stops there."""
  if state not in CONTROL_RUN_FINAL_STATES_BY_KIND["chat"]:
    return
  raise HTTPException(
    status_code=409,
    detail={
      "error": "chat_run_not_messageable",
      "state": state,
      "message": (
        f"Chat run {control_run_id} is {state} and takes no more messages; "
        "start a new chat run with POST /control/runs (kind: chat)."
      ),
      "next_call": "POST /control/runs",
    },
  )


def _event_for_run(event: dict[str, Any], control_run_id: str) -> dict[str, Any]:
  event_copy = dict(event)
  event_copy.setdefault("run_id", control_run_id)
  event_copy.setdefault("control_run_id", control_run_id)
  return event_copy


def _latest_user_message_content(messages: list[ChatMessage]) -> str | None:
  for message in reversed(messages):
    if message.role.strip().lower() != "user":
      continue
    content = message.content.strip()
    if content:
      return content
  return None


def _control_message_id(request_id: str | None) -> str:
  normalized = request_id.strip() if isinstance(request_id, str) else ""
  return normalized or str(uuid.uuid4())


def _has_parent_message_event(session: GatewaySession, message_id: str) -> bool:
  return any(
    event.get("type") == "parent_message_sent"
    and (event.get("message_id") == message_id or event.get("request_id") == message_id)
    for event in session.event_history.snapshot()
  )


async def _maybe_call_on_event(callback: Any, event: dict[str, Any], control_run_id: str) -> None:
  if not callable(callback):
    return
  result = callback(event, control_run_id)
  if inspect.isawaitable(result):
    await result


async def _publish_control_event(
  app_state: Any,
  session: GatewaySession,
  control_run_id: str,
  event: dict[str, Any],
  *,
  scope: Any | None = None,
) -> None:
  from agent_gateway.event_log import UserEventBus

  event_copy = _event_for_run(event, control_run_id)
  user_event_bus = getattr(app_state, "user_event_bus", None)
  if user_event_bus is not None:
    if isinstance(user_event_bus, UserEventBus) and scope is not None:
      await user_event_bus.publish_scoped(
        user_id=session_owner_user_id(session),
        control_run_id=control_run_id,
        event=event_copy,
        scope=scope,
      )
    else:
      publisher: _PublishControlEvent | None = getattr(user_event_bus, "publish", None)
      if not callable(publisher):
        raise RuntimeError("session event delivery bus is unavailable")
      await publisher(
        user_id=session_owner_user_id(session),
        control_run_id=control_run_id,
        event=event_copy,
      )
  config = getattr(app_state, "gateway_config", None)
  await _maybe_call_on_event(getattr(config, "on_event", None), event_copy, control_run_id)


async def _cleanup_run_buffer(
  app_state: Any,
  session: GatewaySession,
  control_run_id: str,
) -> None:
  user_event_bus = getattr(app_state, "user_event_bus", None)
  if user_event_bus is not None:
    finalize = getattr(user_event_bus, "finalize", None)
    if not callable(finalize):
      raise RuntimeError("session event delivery cleanup is unavailable")
    finalize(
      session_owner_user_id(session),
      control_run_id,
      incarnation=session.incarnation,
    )


async def _record_chat_parent_message_event(
  *,
  app_state: Any,
  session: GatewaySession,
  messages: list[ChatMessage],
  request_id: str | None,
  scope: Any | None = None,
) -> None:
  message = _latest_user_message_content(messages)
  if message is None:
    return

  control_run_id = session.session_id
  message_id = _control_message_id(request_id)
  if _has_parent_message_event(session, message_id):
    return

  sent_at = time.time()
  event = {
    "type": "parent_message_sent",
    "run_id": control_run_id,
    "control_run_id": control_run_id,
    "session_id": control_run_id,
    "message_id": message_id,
    "request_id": message_id,
    "message": message,
    "channel": session.channel or "web",
    "sender": {
      "session_id": control_run_id,
      "user_id": _session_owner_user_id(session),
    },
    "sent_at": sent_at,
    "ts": sent_at,
  }
  session.event_history.append(event)
  await _publish_control_event(
    app_state,
    session,
    control_run_id,
    event,
    scope=scope,
  )


async def _cancel_control_chat_background_tasks(
  session: GatewaySession,
  *,
  settle_timeout: float = 0.0,
) -> None:
  task_items: list[tuple[str, asyncio.Future[Any]]] = []
  for task_key, task in list(session.control_chat_tasks.items()):
    if not str(task_key).startswith(_CONTROL_CHAT_TASK_PREFIX):
      continue
    task_items.append((task_key, task))

  if not task_items:
    return

  tasks = [task for _task_key, task in task_items]
  if settle_timeout > 0:
    await asyncio.wait(tasks, timeout=settle_timeout)

  for task_key, task in task_items:
    session.control_chat_tasks.pop(task_key, None)
    if not task.done():
      task.cancel()

  await asyncio.gather(*tasks, return_exceptions=True)


async def cleanup_control_chat_tasks(session: GatewaySession) -> None:
  await _cancel_control_chat_background_tasks(session)


async def _finalize_control_chat_task(
  *,
  task: asyncio.Task[Any],
  session: GatewaySession,
  app_state: Any,
  task_key: str,
) -> None:
  state = "failed"
  try:
    result = await task
    state = str(getattr(result, "state", "") or _state_from_session(session, session.event_history.snapshot()))
  except asyncio.CancelledError:
    state = "cancelled"
  except Exception as exc:
    log.warning(
      "control chat turn dispatch failed for %s: %s",
      session.session_id,
      exc,
      exc_info=None if exception_traceback_already_logged(exc) else exc,
    )
    state = "failed"
  finally:
    session.control_chat_tasks.pop(task_key, None)
    if _session_has_cancel_event(session):
      await _cleanup_run_buffer(
        app_state,
        session,
        session.session_id,
      )


async def _dispatch_control_chat_turn(
  *,
  request: Request,
  session: GatewaySession,
  messages: list[ChatMessage],
  request_id: str | None,
  context: dict[str, Any],
  model_key: str | None,
  effort: str | None,
  catalog_revision: str | None,
  deadline_sec: int | None,
  record_parent_message: bool = False,
) -> ChatRunResponse:
  from agent_gateway.server import ChatMessage as ServerChatMessage
  from agent_gateway.server import ChatTurnInputs, _dispatch_chat_turn
  from agent_gateway.server_chat_helpers import (
    TurnAlreadyRunningError,
    _close_turn_stream,
    prepare_session_driver_turn,
    reserve_turn_with_settle_wait,
  )
  from agent_gateway.session import (
    SlotAttachedOutcome,
    SlotBusy,
    SlotLost,
    SlotRefused,
  )

  app_state = request.app.state
  control_run_id = session.session_id
  owner_user_id = session_owner_user_id(session)
  user_event_bus = getattr(app_state, "user_event_bus", None)
  pending_seen = asyncio.Event()
  server_messages = [
    message if isinstance(message, ServerChatMessage) else ServerChatMessage(role=message.role, content=message.content)
    for message in messages
  ]
  inputs = ChatTurnInputs(
    messages=server_messages,
    request_id=request_id,
    context=dict(context),
    metadata=None,
    model_key=model_key,
    effort=effort,
    catalog_revision=catalog_revision,
  )

  # Step 1: Reserve the single turn slot across all four doors.
  reserve_outcome = await reserve_turn_with_settle_wait(session, kind="chat")
  if isinstance(reserve_outcome, SlotRefused):
    raise HTTPException(status_code=401, detail="Session expired")
  if isinstance(reserve_outcome, SlotBusy):
    raise TurnAlreadyRunningError(session.session_id)
  claim = reserve_outcome.claim
  handoff_to_runner = False
  try:
    # Step 2: Under the claim, make every non-spending refusal and prepare.
    pending_approvals = await pending_approvals_blocking_send(session=session, app_state=app_state)
    if pending_approvals:
      raise HTTPException(
        status_code=409, detail=PendingApprovalBlocksSendError(pending_approvals).to_payload(),
      )

    try:
      prepared_turn = prepare_session_driver_turn(
        session,
        inputs,
        build_chat_runtime=app_state.gateway_build_chat_runtime,
      )
    except CapabilityResolutionError as exc:
      raise HTTPException(
        status_code=400,
        detail={
          **exc.to_error(),
          "message": str(exc),
        },
      ) from exc

    async def _on_event(event: dict[str, Any]) -> None:
      event_with_run = _event_for_run(event, control_run_id)
      await _publish_control_event(
        app_state,
        session,
        control_run_id,
        event_with_run,
        scope=claim.ref,
      )
      if event_with_run.get("type") == "tool_approval_request":
        await _publish_control_event(
          app_state,
          session,
          control_run_id,
          _run_state_event(control_run_id, "approval_pending"),
          scope=claim.ref,
        )
        pending_seen.set()

    async def _on_started() -> None:
      if record_parent_message:
        await _record_chat_parent_message_event(
          app_state=app_state,
          session=session,
          messages=messages,
          request_id=request_id,
          scope=claim.ref,
        )

    # Step 3: Create the runner task gated on start_signal with done callback.
    turn = SessionStream(
      event_log=EventLog(session_id=control_run_id, defer_terminal_close=True),
      runner_task=None,
    )
    start_signal = asyncio.Event()
    dispatch_task = asyncio.create_task(
      _dispatch_chat_turn(
        session,
        inputs,
        turn=turn,
        on_event=_on_event,
        build_chat_runtime=app_state.gateway_build_chat_runtime,
        transcript_dir=_transcript_dir_from_app_state(app_state),
        publish_lifecycle_events=True,
        prepared_turn=prepared_turn,
        required_event_delivery=False,
        start_signal=start_signal,
        on_started=_on_started if record_parent_message else None,
      )
    )
    turn.runner_task = dispatch_task

    def _on_runner_done(_task: asyncio.Task[Any]) -> None:
      try:
        session.finish_turn(claim, close_stream=_close_turn_stream)
      finally:
        close_turn = getattr(user_event_bus, "close_turn", None)
        if callable(close_turn):
          close_turn(owner_user_id, control_run_id, claim.ref)

    dispatch_task.add_done_callback(_on_runner_done)
    handoff_to_runner = True

    # Step 4: Attach synchronously; on Lost or any unexpected raise before
    # start_signal.set(), finish(claim) before cancel() so the slot never wedges.
    try:
      attach_outcome = session.attach_turn(claim, turn)
      if not isinstance(attach_outcome, SlotAttachedOutcome):
        session.finish_turn(claim, close_stream=_close_turn_stream)
        dispatch_task.cancel()
        if isinstance(attach_outcome, SlotLost) and attach_outcome.reason == "session_retired":
          raise HTTPException(status_code=401, detail="Session expired")
        raise TurnAlreadyRunningError(session.session_id)

      open_turn = getattr(user_event_bus, "open_turn", None)
      if callable(open_turn):
        open_turn(owner_user_id, control_run_id, claim.ref)
      start_signal.set()
    except BaseException:
      session.finish_turn(claim, close_stream=_close_turn_stream)
      dispatch_task.cancel()
      raise
  finally:
    if not handoff_to_runner:
      session.finish_turn(claim)

  task_key = f"control_chat_turn:{control_run_id}:{id(dispatch_task)}"
  session.control_chat_tasks[task_key] = dispatch_task

  pending_task = asyncio.create_task(pending_seen.wait())
  timeout = float(deadline_sec) if deadline_sec is not None else None
  done, _pending = await asyncio.wait(
    {dispatch_task, pending_task},
    timeout=timeout,
    return_when=asyncio.FIRST_COMPLETED,
  )

  if dispatch_task in done:
    session.control_chat_tasks.pop(task_key, None)
    pending_task.cancel()
    await asyncio.gather(pending_task, return_exceptions=True)
    await dispatch_task
    return _chat_run_from_session(session)

  if pending_task in done:
    await asyncio.gather(pending_task, return_exceptions=True)
  else:
    pending_task.cancel()
    await asyncio.gather(pending_task, return_exceptions=True)

  asyncio.create_task(
    _finalize_control_chat_task(
      task=dispatch_task,
      session=session,
      app_state=app_state,
      task_key=task_key,
    )
  )
  return _chat_run_from_session(session)
