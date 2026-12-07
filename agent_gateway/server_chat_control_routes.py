from __future__ import annotations

import inspect
import logging
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Mapping, TypedDict

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.background import BackgroundTask

from .chat_history import ChatHistoryQuery, read_chat_history
from .approval_store import APPROVAL_STORE_UNAVAILABLE_ERRORS, TURN_CANCELLED_REASON
from .approvals import (
  ApprovalActionError,
  approval_ledger_unavailable_response,
  _cancel_pending_approval_and_unblock,
  _resolve_store_and_policy,
  list_conversation_pending_approval_events,
)
from .event_log import log_has_terminal
from .runner_background_lifecycle import (
  RosterAmbiguous,
  ensure_session_background_runtime,
  get_session_background_runtime,
)
from .server_chat_helpers import (
  _write_transcript as _default_write_transcript,
  _write_transcript_async,
  _write_turn_transcript_entries_async,
  chat_turn_end_state,
  list_session_running_background_work,
)
from . import server_chat_transcripts as _chat_transcripts
from .task_registry import TaskRegistry
from .server_models import ConversationPhase, ConversationSnapshot, ModelVersionSnapshot
from .session import AGENT_TOOL_CALLBACK_PURPOSE, GatewaySession, session_owner_user_id


log = logging.getLogger("agent_gateway.server")


class _BackgroundChildInterruptUnsupportedDetail(TypedDict):
  code: Literal["background_child_interrupt_unsupported"]
  message: str
  task_id: str


def _authorized_chat_session(
  session: GatewaySession,
  requested_session_id: str,
  *,
  get_session: Callable[[str], GatewaySession | None],
  refusal: str,
) -> GatewaySession:
  """Return the session a subscribe/cancel acts on.

  A chat bearer authorizes only the session it was minted for. A control
  bearer may also act on a live session of the same owner; any other
  requested session is refused.
  """
  if requested_session_id == session.session_id:
    return session
  if session.kind == "control":
    target = get_session(requested_session_id)
    owner = session_owner_user_id(session, required=False)
    if target is not None and owner and owner == session_owner_user_id(target, required=False):
      return target
  raise HTTPException(status_code=403, detail=refusal)


def _positive_int_or_none(value: Any) -> int | None:
  if isinstance(value, bool):
    return None
  if isinstance(value, int) and value > 0:
    return value
  if isinstance(value, str) and value.strip().isdigit():
    parsed = int(value.strip())
    return parsed if parsed > 0 else None
  return None


def _turn_id_for_stream(session: GatewaySession, turn: Any) -> str:
  explicit = getattr(turn, "turn_id", None) or getattr(turn, "request_id", None)
  if isinstance(explicit, str) and explicit.strip():
    return explicit.strip()
  event_log = getattr(turn, "event_log", None)
  first_seq = getattr(event_log, "first_seq", None)
  if isinstance(first_seq, int) and first_seq >= 0:
    return f"turn_{session.session_id}_{first_seq}"
  return f"turn_{session.session_id}"


async def _resolve_selected_model_version(
  session: GatewaySession,
  *,
  app_state: Any,
  research_file_id: int | None,
) -> ModelVersionSnapshot | None:
  replayable = session.replayable_turn()
  effective_file_id = (
    _positive_int_or_none(research_file_id)
    or _positive_int_or_none(getattr(session.active_turn, "research_file_id", None))
    or _positive_int_or_none(getattr(replayable, "research_file_id", None))
    or _positive_int_or_none(getattr(session, "research_file_id", None))
  )
  if effective_file_id is None:
    return None
  resolver = getattr(app_state, "current_model_version_resolver", None)
  if not callable(resolver):
    return None
  try:
    raw = resolver(session, effective_file_id)
    if inspect.isawaitable(raw):
      raw = await raw
  except Exception:
    log.debug(
      "current_model_version_resolver failed for research_file_id=%s",
      effective_file_id,
      exc_info=True,
    )
    return None
  if raw is None:
    return None
  if isinstance(raw, ModelVersionSnapshot):
    return raw
  if isinstance(raw, Mapping):
    try:
      return ModelVersionSnapshot.model_validate(dict(raw))
    except ValidationError:
      return None
  return None


async def build_conversation_snapshot(
  session: GatewaySession,
  *,
  app_state: Any,
  research_file_id: int | None = None,
  turn_end_state: Callable[[Any], str] = chat_turn_end_state,
) -> ConversationSnapshot:
  """Single canonical gateway snapshot of conversation phase, cursor, pending cards, and model pointer."""
  pending_cards = await list_conversation_pending_approval_events(
    session=session,
    app_state=app_state,
  )
  active_turn = session.active_turn
  turn = session.replayable_turn()

  phase: ConversationPhase
  ended_reason: str | None = None
  active_turn_id: str | None = None
  cursor_turn: Any = turn
  turn_phase = session.turn_phase()
  if len(pending_cards) > 0:
    phase = "awaiting_approval"
    active_turn_id = _turn_id_for_stream(session, turn) if turn is not None else None
    cursor_turn = turn
  elif turn_phase == "answering" and active_turn is not None:
    phase = "running"
    active_turn_id = _turn_id_for_stream(session, active_turn)
    cursor_turn = active_turn
  elif turn is not None:
    end_state = turn_end_state(turn)
    if end_state in {"interrupted", "cancelled", "failed", "error"}:
      phase = "ended"
      ended_reason = "error" if end_state == "failed" else end_state
    else:
      phase = "idle"
  else:
    phase = "idle"

  last_seq = 0
  if cursor_turn is not None and cursor_turn.event_log is not None:
    last_seq = max(0, int(cursor_turn.event_log.next_seq) - 1)

  selected_model_version = await _resolve_selected_model_version(
    session,
    app_state=app_state,
    research_file_id=research_file_id,
  )
  log_session_id = session.resumed_from_session_id or session.conversation_session_id
  return ConversationSnapshot(
    schema_version=1,
    session_id=session.session_id,
    log_session_id=log_session_id,
    phase=phase,
    ended_reason=ended_reason,
    active_turn_id=active_turn_id,
    last_seq=last_seq,
    pending_cards=pending_cards,
    selected_model_version=selected_model_version,
  )


async def chat_snapshot_response(
  request: Request,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
  turn_end_state: Callable[[Any], str] = chat_turn_end_state,
) -> JSONResponse:
  token = get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  if session.kind != "chat":
    raise HTTPException(status_code=400, detail="Chat session required")
  raw_file_id = request.query_params.get("research_file_id")
  research_file_id: int | None = None
  if raw_file_id is not None and raw_file_id.strip() != "":
    research_file_id = _positive_int_or_none(raw_file_id)
    if research_file_id is None:
      raise HTTPException(status_code=400, detail="research_file_id must be a positive integer")
  try:
    snapshot = await build_conversation_snapshot(
      session,
      app_state=request.app.state,
      research_file_id=research_file_id,
      turn_end_state=turn_end_state,
    )
  except APPROVAL_STORE_UNAVAILABLE_ERRORS as exc:
    return approval_ledger_unavailable_response(exc)
  payload = snapshot.model_dump(mode="json")
  payload["background_work"] = list_session_running_background_work(
    session,
    app_state=request.app.state,
  )
  return JSONResponse(
    content=payload,
    headers={"Cache-Control": "private, no-store"},
  )


async def chat_pending_approvals_response(
  request: Request,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
) -> JSONResponse:
  token = get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  if session.kind != "chat":
    raise HTTPException(status_code=400, detail="Chat session required")
  try:
    pending = await list_conversation_pending_approval_events(
      session=session, app_state=request.app.state,
    )
  except APPROVAL_STORE_UNAVAILABLE_ERRORS as exc:
    return approval_ledger_unavailable_response(exc)
  return JSONResponse(
    content={"schema_version": 1, "pending_approvals": pending},
    headers={"Cache-Control": "private, no-store"},
  )


async def chat_history_response(
  request: Request,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
) -> JSONResponse:
  token = get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  try:
    query = ChatHistoryQuery.model_validate(dict(request.query_params))
  except ValidationError as exc:
    raise RequestValidationError(exc.errors()) from exc
  return JSONResponse(
    content=await read_chat_history(session, query, app_state=request.app.state),
    headers={"Cache-Control": "private, no-store"},
  )


async def chat_subscribe_response(
  request: Request,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
  register_stream_subscriber: Callable[..., Any],
  cleanup_stream_subscriber: Callable[[Any, str], Awaitable[None]],
  stream_subscriber_sse: Callable[..., Any],
  transcript_dir: Path | None,
  log: Any,
  get_session: Callable[[str], Any | None],
) -> StreamingResponse:
  token = get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  if "schema_version" in request.query_params:
    raise HTTPException(
      status_code=400,
      detail="schema_version is set at session init via POST /chat/init; create a new session to change versions",
    )
  requested_session_id = request.query_params.get("session_id") or session.session_id
  session = _authorized_chat_session(
    session,
    requested_session_id,
    get_session=get_session,
    refusal="Cannot subscribe to a different session",
  )

  raw_after_seq = request.query_params.get("after_seq", "0")
  try:
    after_seq = max(int(raw_after_seq), 0)
  except (TypeError, ValueError):
    raise HTTPException(status_code=400, detail="after_seq must be an integer")

  active_turn = session.replayable_turn()
  if active_turn is None:
    raise HTTPException(status_code=404, detail="No active turn for this session")

  subscriber = register_stream_subscriber(
    active_turn,
    after_seq=after_seq,
    client_label=request.query_params.get("client_label") or "subscriber",
  )
  headers = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
  }

  async def cleanup() -> None:
    await cleanup_stream_subscriber(active_turn, subscriber.subscriber_id)

  async def event_generator():
    try:
      async for chunk in stream_subscriber_sse(
        session=session,
        active_turn=active_turn,
        subscriber=subscriber,
        transcript_dir=transcript_dir,
        channel=session.channel,
        write_transcript=True,
        log=log,
      ):
        yield chunk
    finally:
      await cleanup()

  return StreamingResponse(event_generator(), headers=headers, background=BackgroundTask(cleanup))


async def chat_cancel_response(
  request: Request,
  body: Any,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
  cancel_active_turn_runner: Callable[[Any], Awaitable[None]],
  clear_active_turn: Callable[[Any, Any], None],
  get_session: Callable[[str], Any | None],
  turn_end_state: Callable[[Any], str],
) -> JSONResponse:
  """Stop the session's turn and answer what the stop did.

  `turn_state` is how the turn's own log ended, read after the stop:
  `interrupted` for a turn this stop ended, `completed` for one that had
  already finished its answer when the stop took effect. `cancelled` is false
  only for that completed turn, whose answer and record are left as they are.
  """
  received_at = time.monotonic()
  token = get_bearer_token(request.headers.get("Authorization"))
  presented, payload = auth.verify_token_with_payload(token)
  session = _authorized_chat_session(
    presented,
    body.session_id,
    get_session=get_session,
    refusal="Cannot cancel a different session",
  )
  # With no turn, the store-held asks are a person's to end: a person's bearer, or the
  # session's own chat bearer. An agent's control session acting on the session, or a
  # tool-callback bearer, is not, and keeps the "no active turn" answer.
  tool_callback = payload.get("purpose") == AGENT_TOOL_CALLBACK_PURPOSE
  may_end_held_asks = not tool_callback and (
    presented.caller_kind == "human"
    or (presented.kind == "chat" and presented is session)
  )

  attached_turn = session.active_turn
  replayable_turn = session.replayable_turn()
  turn_for_cancel = attached_turn if attached_turn is not None else replayable_turn
  log.info(
    "Chat cancel received | session=%s | turn=%s",
    session.session_id,
    "none" if turn_for_cancel is None else ("running" if attached_turn is not None else "ended"),
  )
  if attached_turn is None and not may_end_held_asks:
    raise HTTPException(status_code=404, detail="No active turn for this session")
  pending = {
    str(entry["approval_id"]): (str(entry["tool_call_id"]), dict(entry))
    for entry in session.pending_tools.values()
    if entry.get("approval_id")
  }
  # A parked turn has already cleared pending_tools; its log still names its asks.
  if turn_for_cancel is not None:
    for entry in turn_for_cancel.event_log.entries:
      event = entry.event
      if event.get("type") == "tool_approval_request" and event.get("approval_id"):
        pending.setdefault(str(event["approval_id"]), (
          str(event["tool_call_id"]),
          {"approval_id": event["approval_id"], "nonce": event.get("nonce")},
        ))
  store, policy = _resolve_store_and_policy(
    target_session=session, app_state=request.app.state,
  )
  if attached_turn is None:
    # No attached runner: check store-held asks; if neither replayable turn nor asks exist, 404.
    if store is not None and may_end_held_asks:
      try:
        held = await store.list_pending_session_approvals(
          tenant_storage_id=session_owner_user_id(session),
          session_ids=frozenset({session.session_id}),
        )
      except APPROVAL_STORE_UNAVAILABLE_ERRORS as exc:
        return approval_ledger_unavailable_response(exc)
      for held_request, held_nonce in held:
        pending.setdefault(held_request.approval_id, (
          held_request.tool_call_id,
          {"approval_id": held_request.approval_id, "nonce": held_nonce},
        ))
    if turn_for_cancel is None and not pending:
      raise HTTPException(status_code=404, detail="No active turn for this session")
  else:
    bg_runtime = get_session_background_runtime(session)
    if bg_runtime is not None:
      bg_runtime.cancel_foreground_child_subtrees()
    await cancel_active_turn_runner(attached_turn)
  cancelled_approval_ids: list[str] = []
  try:
    for approval_id, (tool_call_id, pending_entry) in pending.items():
      if store is None or policy is None:
        raise ApprovalActionError(503, {"error": "Approval subsystem unavailable"})
      durable = await store.get(approval_id, owner_user_id=session_owner_user_id(session))
      if durable is None or durable.session_id != session.session_id:
        continue
      # An ask a person already decided keeps its decision and its grants.
      if durable.state != "pending_user":
        continue
      result = await _cancel_pending_approval_and_unblock(
        target_session=session,
        pending_entry=pending_entry,
        tool_call_id=tool_call_id,
        nonce=pending_entry.get("nonce"),
        decider_id=session_owner_user_id(session),
        decider_role=session.role,
        reason=TURN_CANCELLED_REASON,
        app_state=request.app.state,
        authoritative_store=store,
        authoritative_policy=policy,
        expected_owner_user_id=durable.user_id,
        expected_request_id=durable.request_id,
        expected_run_id=durable.run_id,
        expected_session_id=session.session_id,
        expected_channel=durable.channel,
        release_queue=False,
        fence_if_decided=False,
      )
      if result.get("transitioned") and result.get("identity_matches"):
        cancelled_approval_ids.append(approval_id)
  except ApprovalActionError as exc:
    return JSONResponse(exc.payload, status_code=exc.status_code)
  except APPROVAL_STORE_UNAVAILABLE_ERRORS as exc:
    return approval_ledger_unavailable_response(exc)
  content: dict[str, Any] = {"cancelled": True, "cancelled_approval_ids": cancelled_approval_ids}
  if attached_turn is not None:
    # Read after finish: a turn left without a terminal gets its interrupted one there.
    clear_active_turn(session, attached_turn)
  if turn_for_cancel is not None:
    turn_state = turn_end_state(turn_for_cancel)
    content["turn_state"] = turn_state
    content["cancelled"] = turn_state != "completed"
  if may_end_held_asks and content["cancelled"]:
    ensure_session_background_runtime(session).agent_initiated_turns_suppressed = True
  content["background_work"] = list_session_running_background_work(
    session,
    app_state=request.app.state,
  )
  log.info(
    "Chat cancel answered | session=%s | %.2fs | turn_state=%s | cancelled=%s",
    session.session_id,
    time.monotonic() - received_at,
    content.get("turn_state", "none"),
    content["cancelled"],
  )
  return JSONResponse(content=content)


async def chat_interrupt_background_child_response(
  request: Request,
  task_id: str,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
) -> JSONResponse:
  token = get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  active_turn = session.active_turn
  runtime_owner = active_turn.runtime_owner if active_turn is not None else None
  if runtime_owner is not None:
    interrupt = getattr(runtime_owner, "interrupt_background_task", None)
    if not callable(interrupt):
      detail = _BackgroundChildInterruptUnsupportedDetail(
        code="background_child_interrupt_unsupported",
        message="This runner does not support background child interruption",
        task_id=task_id,
      )
      raise HTTPException(status_code=409, detail=detail)

  resolved_id = task_id
  requested = False
  bg_runtime = get_session_background_runtime(session)
  try:
    if bg_runtime is not None:
      resolved_id, requested = bg_runtime.interrupt_by_id_or_name(
        task_id,
        reason="user_interrupted",
      )
    if not requested and runtime_owner is not None:
      owner_reg = getattr(runtime_owner, "_task_registry", None)
      if isinstance(owner_reg, TaskRegistry) and (
        bg_runtime is None or owner_reg is not bg_runtime.task_registry
      ):
        resolved_id, requested = owner_reg.interrupt_by_id_or_name(
          task_id,
          reason="user_interrupted",
        )
      elif bg_runtime is None:
        interrupt_fn = getattr(runtime_owner, "interrupt_background_task", None)
        if callable(interrupt_fn):
          requested = bool(interrupt_fn(task_id, reason="user_interrupted"))
  except RosterAmbiguous as exc:
    raise HTTPException(
      status_code=409,
      detail={
        "code": "background_child_ambiguous",
        "message": f"Multiple running background children match {task_id!r}: {exc}",
        "task_id": task_id,
      },
    ) from exc

  if not requested and session.admitted_batches:
    batch_reg = getattr(request.app.state, "batch_task_registry", None)
    tasks_map = getattr(batch_reg, "_tasks", None)
    for key in list(session.admitted_batches):
      _owner_uid, batch_id = key
      if task_id in {f"batch_{batch_id}", str(batch_id)}:
        if isinstance(tasks_map, dict):
          batch_task = tasks_map.get(key)
          if batch_task is not None and not batch_task.done():
            batch_task.cancel()
            requested = True
            resolved_id = f"batch_{batch_id}"
            break

  if requested:
    ensure_session_background_runtime(session).agent_initiated_turns_suppressed = True

  return JSONResponse(content={
    "task_id": resolved_id,
    "interrupt_requested": requested,
  })


async def chat_recap_response(
  request: Request,
  body: Any,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
  transcript_dir: Path | None,
  compute_session_recap_payload: Callable[..., dict[str, Any]],
  compute_cumulative_session_recap_payload: Callable[..., dict[str, Any]],
  event_for_wire: Callable[[Any, Any], dict[str, Any]],
  write_transcript: Callable[..., Any],
) -> JSONResponse:
  token = get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  # A chat bearer authorizes only the session it was minted for (auth).
  if body.session_id != session.session_id:
    raise HTTPException(status_code=403, detail="Cannot recap a different session")

  scope = str(body.scope or "active_turn").strip().lower()
  if scope != "active_turn":
    return await _session_cumulative_recap_response(
      scope=scope,
      session=session,
      transcript_dir=transcript_dir,
      compute_cumulative_session_recap_payload=compute_cumulative_session_recap_payload,
      event_for_wire=event_for_wire,
      write_transcript=write_transcript,
    )

  active_turn = session.replayable_turn()
  if active_turn is None:
    raise HTTPException(status_code=404, detail="No active turn for this session")

  custom_writer = None if write_transcript is _default_write_transcript else write_transcript
  recap_payload = compute_session_recap_payload(session, active_turn, trigger="explicit")
  if log_has_terminal(active_turn.event_log):
    await _write_transcript_async(
      transcript_dir,
      session.session_id,
      recap_payload,
      user_id=session.user_id,
      channel=session.channel,
      write_transcript=custom_writer,
    )
  else:
    appended = active_turn.event_log.append(recap_payload)
    if appended is not None:
      await _write_turn_transcript_entries_async(
        active_turn,
        ((int(appended.seq), event_for_wire(appended, active_turn.event_log)),),
        transcript_dir=transcript_dir,
        session_id=session.session_id,
        user_id=session.user_id,
        channel=session.channel,
        write_transcript=custom_writer,
      )
    else:
      await _write_transcript_async(
        transcript_dir,
        session.session_id,
        recap_payload,
        user_id=session.user_id,
        channel=session.channel,
        write_transcript=custom_writer,
      )

  return JSONResponse(content=recap_payload)


async def _session_cumulative_recap_response(
  *,
  scope: str,
  session: Any,
  transcript_dir: Path | None,
  compute_cumulative_session_recap_payload: Callable[..., dict[str, Any]],
  event_for_wire: Callable[[Any, Any], dict[str, Any]],
  write_transcript: Callable[..., Any],
) -> JSONResponse:
  if scope != "session_cumulative":
    raise HTTPException(status_code=400, detail="scope must be active_turn or session_cumulative")
  active_turn = session.replayable_turn()
  recap_payload = compute_cumulative_session_recap_payload(
    session,
    active_turn,
    transcript_dir,
    trigger="explicit",
  )
  custom_writer = None if write_transcript is _default_write_transcript else write_transcript
  if active_turn is not None:
    await _chat_transcripts._catch_up_turn_transcript_async(
      active_turn,
      active_turn.event_log,
      transcript_dir=transcript_dir,
      session_id=session.session_id,
      user_id=session.user_id,
      channel=session.channel,
      event_for_wire_fn=event_for_wire,
      write_transcript=custom_writer,
      warn=log.warning,
    )
  if active_turn is not None and not log_has_terminal(active_turn.event_log):
    appended = active_turn.event_log.append(recap_payload)
    if appended is not None:
      await _write_turn_transcript_entries_async(
        active_turn,
        ((int(appended.seq), recap_payload),),
        transcript_dir=transcript_dir,
        session_id=session.session_id,
        user_id=session.user_id,
        channel=session.channel,
        write_transcript=custom_writer,
      )
    else:
      await _write_transcript_async(
        transcript_dir,
        session.session_id,
        recap_payload,
        user_id=session.user_id,
        channel=session.channel,
        write_transcript=custom_writer,
      )
  else:
    await _write_transcript_async(
      transcript_dir,
      session.session_id,
      recap_payload,
      user_id=session.user_id,
      channel=session.channel,
      write_transcript=custom_writer,
    )
  return JSONResponse(content=recap_payload)



async def chat_todo_get_response(
  request: Request,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
) -> JSONResponse:
  """Current checklist snapshot for the session, with its revision."""
  token = get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  state = getattr(session, "todo_checklist_state", None)
  if state is None:
    from agent_gateway.todo_checklist import ensure_todo_session_state

    state = ensure_todo_session_state(
      session,
      gateway_session_id=getattr(session, "session_id", None) or "",
      scope_to_run=False,
    )
    log = getattr(session, "agent_session_log", None)
    if log is not None:
      await state.load(log)
  return JSONResponse(content=state.checklist.to_payload())


async def chat_todo_patch_response(
  request: Request,
  body: Any,
  *,
  auth: Any,
  get_bearer_token: Callable[[str | None], str],
  append_todo_snapshot: Callable[[Any, dict], Any],
  emit_to_session: Callable[[Any, dict], None],
) -> JSONResponse:
  """Revision-guarded analyst edit: replace the checklist's phases.

  A stale revision is rejected with the current snapshot so the client can
  rebase; the model's in-flight `init`/`done`-all is rejected the same way
  when an analyst edit moves first.
  """
  from agent_gateway.todo_checklist import TodoError

  token = get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  state = getattr(session, "todo_checklist_state", None)
  if state is None:
    from agent_gateway.todo_checklist import ensure_todo_session_state

    state = ensure_todo_session_state(
      session,
      gateway_session_id=getattr(session, "session_id", None) or "",
      scope_to_run=False,
    )
    log = getattr(session, "agent_session_log", None)
    if log is not None:
      await state.load(log)
  expected_revision = getattr(body, "expected_revision", None)
  if expected_revision is None or expected_revision != state.checklist.revision:
    raise HTTPException(
      status_code=409,
      detail={
        "code": "stale_revision",
        "message": f"checklist is at revision {state.checklist.revision}, PATCH was made against {expected_revision}",
        "checklist": state.checklist.to_payload(),
      },
    )
  try:
    updated = state.apply_analyst(
      expected_revision=expected_revision,
      phases=getattr(body, "phases", None),
    )
  except TodoError as exc:
    raise HTTPException(
      status_code=422,
      detail={"code": exc.code, "message": exc.message, **exc.fields},
    )
  # The model's in-flight init/done-all formed at an older revision is rejected
  # on its next call; the edit note (session's state.pending_analyst_note) reaches
  # it at its next request boundary.
  event = {
    "type": "todo_snapshot",
    "gateway_session_id": getattr(session, "gateway_session_id", None)
      or getattr(session, "session_id", None),
    "actor": "analyst",
    "op": "patch",
    "revision": updated.revision,
    "phases": [p.to_payload() for p in updated.phases],
    "analyst_revision": updated.analyst_revision,
    "analyst_change": updated.analyst_change,
  }
  if state.scope_to_run and not event["gateway_session_id"]:
    event["gateway_session_id"] = getattr(session, "session_id", None)
  await append_todo_snapshot(session, event)
  emit_to_session(session, event)
  return JSONResponse(content=updated.to_payload())


__all__ = [
  "build_conversation_snapshot",
  "chat_cancel_response",
  "chat_history_response",
  "chat_pending_approvals_response",
  "chat_snapshot_response",
  "chat_interrupt_background_child_response",
  "chat_recap_response",
  "chat_subscribe_response",
  "chat_todo_get_response",
  "chat_todo_patch_response",
]
