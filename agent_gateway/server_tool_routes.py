from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Mapping
from typing import Any, Callable

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from .approval_policy import ApprovalPolicyMode, ApprovalPolicySetting
from .approval_remote import ApprovalRemoteProtocolError
from .approval_store import (
  APPROVAL_STORE_UNAVAILABLE_ERRORS,
  ApprovalExecutableBindingError,
  ApprovalLedgerUnavailable,
)
from .approvals import (
  ApprovalActionError,
  _record_durable_vote_and_continue,
  _resolve_store_and_policy,
  require_decider_caller,
  require_human_caller,
)
from .control_plane.autonomous_approval_delivery import answer_vote_on_ask_of_ended_run
from .person_connections import PersonConnectionError
from .server_chat_control_routes import build_conversation_snapshot
from .server_models import VoteOutcome
from .session import AuthManager, GatewaySession, session_owner_user_id


CONTINUE_STATUS_CONTINUED: frozenset[str] = frozenset({
  "delivered",
  "already_delivered",
  "successor_running",
})
CONTINUE_STATUS_UNKNOWN: frozenset[str] = frozenset({
  "outcome_unknown",
})
CONTINUE_STATUS_REFUSED: frozenset[str] = frozenset({
  "commercial_reauthorization_refused",
  "not_root",
  "credential_unavailable",
  "session_no_longer_active",
  "policy_generation_changed",
  "tenant_mismatch",
  "not_restorable",
  "fork_load_cut_unavailable",
  "credentials_resolver_unavailable",
  "attach_discovery_unavailable",
  "session_attach_not_found",
  "api_key_match_not_unique",
  "credential_identity_mismatch",
  "session_log_missing",
  "session_log_binding_mismatch",
  "session_log_epoch_mismatch",
  "live_session_log_unavailable",
  "session_restoration_unavailable",
})


def _extract_vote_message(*sources: Mapping[str, Any] | None, fallback: str) -> str:
  for source in sources:
    if not isinstance(source, Mapping):
      continue
    for key in ("message", "reason", "error"):
      val = source.get(key)
      if isinstance(val, str) and val.strip():
        return val.strip()
      if isinstance(val, Mapping):
        nested_msg = val.get("message")
        if isinstance(nested_msg, str) and nested_msg.strip():
          return nested_msg.strip()
  return fallback


def classify_vote_outcome(
  result: Mapping[str, Any],
) -> tuple[VoteOutcome, str | None, str | None]:
  """Map any raw tool-approval result onto the canonical 3-outcome contract.

  Returns ``(vote_outcome, reason_code, message)`` where ``message`` is
  ``None`` on ``continued`` and non-empty on ``refused`` / ``unknown``.
  """
  if result.get("outcome") == "conflict":
    approval = result.get("approval")
    recorded = None
    if isinstance(approval, Mapping):
      recorded = approval.get("decision") or approval.get("state")
    fallback = (
      f"Approval conflict: already decided ({recorded})."
      if isinstance(recorded, str) and recorded.strip()
      else "Approval conflict: already decided."
    )
    return ("refused", "conflict", _extract_vote_message(result, fallback=fallback))

  if result.get("status") == "cancellation_pending":
    return (
      "refused",
      "cancellation_pending",
      _extract_vote_message(
        result,
        fallback="Approval recorded while cancellation is pending.",
      ),
    )

  continuation = result.get("continuation")
  if isinstance(continuation, Mapping):
    raw_status = continuation.get("status")
    if isinstance(raw_status, str) and raw_status.strip():
      status = raw_status.strip()
      if status in CONTINUE_STATUS_CONTINUED:
        return ("continued", status, None)
      if status in CONTINUE_STATUS_UNKNOWN:
        return (
          "unknown",
          status,
          _extract_vote_message(
            continuation,
            result,
            fallback="Outcome unknown — check status before retrying.",
          ),
        )
      if status in CONTINUE_STATUS_REFUSED:
        return (
          "refused",
          status,
          _extract_vote_message(
            continuation,
            result,
            fallback=f"Approval continuation refused ({status}).",
          ),
        )
      return (
        "refused",
        status,
        _extract_vote_message(
          continuation,
          result,
          fallback=f"Approval continuation refused ({status}).",
        ),
      )
    if continuation.get("available") is False:
      return (
        "refused",
        "unavailable",
        _extract_vote_message(
          continuation,
          result,
          fallback="Approval continuation unavailable.",
        ),
      )

  if result.get("continued") is False:
    raw_reason = result.get("reason")
    reason_code = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else "refused"
    return (
      "refused",
      reason_code,
      _extract_vote_message(result, fallback="Approval continuation refused."),
    )

  return ("continued", None, None)


async def _enrich_vote_response(
  result: Mapping[str, Any],
  *,
  session: GatewaySession,
  app_state: Any,
) -> dict[str, Any]:
  vote_outcome, reason_code, message = classify_vote_outcome(result)
  snapshot_payload: dict[str, Any] | None = None
  try:
    snapshot = await build_conversation_snapshot(session, app_state=app_state)
    snapshot_payload = snapshot.model_dump(mode="json")
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    snapshot_payload = None
  enriched = dict(result)
  enriched["vote_outcome"] = vote_outcome
  enriched.setdefault("reason_code", reason_code)
  if "message" not in enriched or enriched["message"] is None:
    enriched["message"] = message
  enriched["snapshot"] = snapshot_payload
  return enriched


async def tool_result_response(
  request: Request,
  payload: Any,
  *,
  auth: AuthManager,
  log: Any,
  on_client_tool_result: Callable[..., Any] | None = None,
) -> JSONResponse:
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)

  pending = session.pending_tools.get(payload.tool_call_id)
  if not pending:
    return JSONResponse({"error": "Unknown tool_call_id"}, status_code=404)

  # One result per tool call (concurrency): the waiting turn reads exactly one
  # result for this call, so a second submission has no reader.
  if pending.get("status") == "received":
    return JSONResponse({"error": "Result already submitted"}, status_code=409)

  # Concurrency: only a call the turn is waiting on as a client tool takes a
  # result; an entry in any other state (an approval awaiting its vote) has no
  # result reader.
  if pending.get("status") != "pending":
    return JSONResponse({"error": "Invalid pending tool state for result submission"}, status_code=409)

  # The nonce binds the result to the issued call (replay): a result carrying
  # another call's nonce was not produced for this one.
  if pending.get("nonce") != payload.nonce:
    return JSONResponse({"error": "Nonce mismatch"}, status_code=409)

  pending["status"] = "received"
  if session.result_queue is None:
    session.result_queue = asyncio.Queue()
  await session.result_queue.put({"result": payload.result, "error": payload.error})

  tool_name = pending.get("tool_name", "?")
  if payload.error:
    has_error_code = (
      isinstance(payload.error, dict)
      and isinstance(payload.error.get("code"), str)
      and bool(payload.error.get("code"))
    )
    log.warning(
      "Tool result: %s | error=true | has_code=%s",
      tool_name,
      has_error_code,
    )
  else:
    if on_client_tool_result is not None:
      try:
        maybe_awaitable = on_client_tool_result(
          session=session,
          tool_name=tool_name,
          result=payload.result,
          model_version=getattr(payload, "model_version", None),
        )
        if asyncio.iscoroutine(maybe_awaitable):
          await maybe_awaitable
      except Exception:
        log.exception("on_client_tool_result failed for %s", tool_name)
    log.info("Tool result: %s | success", tool_name)
  return JSONResponse({"status": "ok"})


async def tool_approval_response(
  request: Request,
  payload: Any,
  *,
  auth: AuthManager,
  record_vote_and_unblock: Callable[..., Any],
) -> JSONResponse:
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  session, caller_kind = auth.verify_token_caller_kind(token)
  try:
    require_decider_caller(caller_kind, session, approved=payload.approved)
  except ApprovalActionError as exc:
    return JSONResponse(exc.payload, status_code=exc.status_code)

  # Add-in tool calls share pending_tools and carry a nonce, but no ask.
  candidates = [
    entry for entry in session.pending_tools.values()
    if entry.get("approval_id") and entry.get("nonce") == payload.nonce
  ]
  if len(candidates) > 1:
    return JSONResponse({"error": "ambiguous_nonce"}, status_code=409)
  pending = candidates[0] if candidates else None
  # A park never consumes the live queue, including while its ask is being
  # persisted. Its dispatcher-owned delivery mode must apply before cleanup.
  if pending is None or pending.get("durable_approval") is True:
    store, policy = _resolve_store_and_policy(
      target_session=session,
      app_state=request.app.state,
    )
    if store is None or policy is None:
      return JSONResponse({"error": "Approval subsystem unavailable"}, status_code=503)
    tenant_storage_id = session_owner_user_id(session)
    try:
      located = await store._locate_request_for_decision(
        tenant_storage_id=tenant_storage_id,
        tool_call_id=payload.tool_call_id,
        nonce=payload.nonce,
      )
    except ApprovalExecutableBindingError as exc:
      return JSONResponse(
        {"error": exc.code},
        status_code=404 if exc.code in {"unknown_nonce", "call_identity_mismatch"} else 409,
      )
    if located is None:
      return JSONResponse({"error": "Unknown tool_call_id"}, status_code=404)
    request_record, locator, original_nonce = located
    if request_record.channel and (
      str(request_record.channel).strip().lower()
      != str(session.channel or "").strip().lower()
    ):
      return JSONResponse({"error": "Unknown tool_call_id"}, status_code=404)
    answer = await answer_vote_on_ask_of_ended_run(
      registry=getattr(request.app.state, "subprocess_registry", None),
      store=store,
      request_record=request_record,
      approved=payload.approved,
    )
    if answer is not None:
      body = (
        await _enrich_vote_response(answer.body, session=session, app_state=request.app.state)
        if answer.status_code < 400 and isinstance(answer.body, Mapping)
        else answer.body
      )
      return JSONResponse(body, status_code=answer.status_code)
    try:
      result = await _record_durable_vote_and_continue(
        authenticated=session,
        tenant_storage_id=tenant_storage_id,
        request_record=request_record,
        locator=locator,
        nonce=original_nonce,
        store=store,
        policy=policy,
        decider_id=session_owner_user_id(session),
        decider_role=getattr(session, "role", None),
        caller_kind=caller_kind,
        decider_signed_in=session.signed_in_person,
        decider_sign_in_method=session.sign_in_method,
        decider_connection_id=session.connection_id,
        approved=payload.approved,
        allow_tool_type=payload.allow_tool_type,
        reason=getattr(payload, "reason", None),
        app_state=request.app.state,
        passkey_assertion=getattr(payload, "passkey_assertion", None),
      )
    except ApprovalActionError as exc:
      return JSONResponse(exc.payload, status_code=exc.status_code)
    enriched = (
      await _enrich_vote_response(result, session=session, app_state=request.app.state)
      if isinstance(result, Mapping)
      else result
    )
    return JSONResponse(enriched)

  try:
    result = await record_vote_and_unblock(
      target_session=session,
      pending_entry=pending,
      tool_call_id=payload.tool_call_id,
      nonce=payload.nonce,
      decider_id=session_owner_user_id(session),
      decider_role=getattr(session, "role", None),
      caller_kind=caller_kind,
      decider_signed_in=session.signed_in_person,
      decider_sign_in_method=session.sign_in_method,
      decider_connection_id=session.connection_id,
      approved=payload.approved,
      allow_tool_type=payload.allow_tool_type,
      reason=getattr(payload, "reason", None),
      app_state=request.app.state,
      passkey_assertion=getattr(payload, "passkey_assertion", None),
    )
  except ApprovalActionError as exc:
    return JSONResponse(exc.payload, status_code=exc.status_code)
  enriched = (
    await _enrich_vote_response(result, session=session, app_state=request.app.state)
    if isinstance(result, Mapping)
    else result
  )
  return JSONResponse(enriched)


class ApprovalPolicyRequest(BaseModel):
  """The body of ``PUT /approval-policy``; an unknown mode is a 422."""

  model_config = ConfigDict(extra="forbid")

  approval_policy: ApprovalPolicyMode


_SETTER_UNRESOLVED_MESSAGE = (
  "This sign-in is not recognised as a login you use yourself, so it cannot change "
  "when you are asked to approve. Sign in again from the app you use yourself."
)
_SETTER_AGENT_MESSAGE = (
  "Only a login you use yourself can change when you are asked to approve. "
  "This request came from a login a program uses."
)
# The setting write is checked as approving (approval_store.set_approval_policy), so it refuses a
# connection that is gone and a live one whose level may not decide: one sentence for each
# (acting coordinator, 3ab35ef321ee).
_SETTER_NOT_LIVE_MESSAGE = (
  "The connection this session uses is no longer live, so it cannot change when you are "
  "asked to approve. Sign in on the web to change it."
)
_SETTER_CONNECTION_MESSAGES = {
  "connection_not_live": _SETTER_NOT_LIVE_MESSAGE,
  "connection_level_refused": (
    "This connection may not change when you are asked to approve. "
    "Change it from the web, signed in, or from a channel that may decide."
  ),
}
_SETTING_BUSY_MESSAGE = (
  "Your approval setting could not be reached just now. Nothing was changed. "
  "Try again in a moment."
)
_SETTING_UNREACHABLE_MESSAGE = (
  "Your approval setting could not be reached. Nothing was changed. "
  "Trying again will not help until Hank's approval store is repaired."
)
_SETTING_OUTCOME_UNCERTAIN_MESSAGE = (
  "Your approval setting could not be confirmed after the request was sent. "
  "It may or may not have been saved; read your approval setting again to see its current value."
)


def _setting_unreachable(
  code: str,
  *,
  retryable: bool,
  outcome_uncertain: bool = False,
) -> JSONResponse:
  """503 for a store that cannot answer: a person's sentence in `error`, the name in `code`."""
  if outcome_uncertain:
    message = _SETTING_OUTCOME_UNCERTAIN_MESSAGE
  elif retryable:
    message = _SETTING_BUSY_MESSAGE
  else:
    message = _SETTING_UNREACHABLE_MESSAGE
  return JSONResponse(
    {
      "error": message,
      "code": code,
      "retryable": retryable,
    },
    status_code=503,
  )


def _approval_policy_body(setting: ApprovalPolicySetting) -> dict[str, Any]:
  return {
    "approval_policy": setting.approval_policy,
    "is_default": setting.is_default,
    "set_at": setting.set_at.isoformat() if setting.set_at is not None else None,
    "set_from_channel": setting.set_from_channel,
  }


async def approval_policy_response(
  request: Request,
  payload: ApprovalPolicyRequest | None,
  *,
  auth: AuthManager,
) -> JSONResponse:
  """Show (``payload=None``) or set the caller's tenant's ``approval_policy``.

  Any session bearer of the tenant may read it; only a human caller may set
  it, and the store refuses any other caller kind too.
  """
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  session, caller_kind = auth.verify_token_caller_kind(token)
  if payload is not None:
    try:
      require_human_caller(
        caller_kind,
        unresolved_message=_SETTER_UNRESOLVED_MESSAGE,
        agent_message=_SETTER_AGENT_MESSAGE,
      )
    except ApprovalActionError as exc:
      return JSONResponse(exc.payload, status_code=exc.status_code)
  store, _policy = _resolve_store_and_policy(
    target_session=session, app_state=request.app.state,
  )
  if store is None:
    return _setting_unreachable("approval_subsystem_unavailable", retryable=False)
  tenant_storage_id = session_owner_user_id(session)
  try:
    if payload is None:
      setting = await store.get_approval_policy(tenant_storage_id=tenant_storage_id)
    else:
      # The setting is the user's, from whichever session they use; the
      # session's channel is recorded when it has one and is absent otherwise.
      channel = session.channel.strip() if isinstance(session.channel, str) else None
      setting = await store.set_approval_policy(
        tenant_storage_id=tenant_storage_id,
        approval_policy=payload.approval_policy,
        decider_id=tenant_storage_id,
        caller_kind=str(caller_kind),
        channel=channel or None,
        decider_connection_id=session.connection_id,
      )
  except PersonConnectionError as exc:
    # The session's connection is gone, or its level may not decide: nothing was written.
    return JSONResponse(
      {"error": _SETTER_CONNECTION_MESSAGES.get(exc.code, _SETTER_NOT_LIVE_MESSAGE), "code": exc.code},
      status_code=403,
    )
  except ApprovalLedgerUnavailable as exc:
    # The store opened nothing it could own, or the ledger was busy: nothing was read or written.
    return _setting_unreachable("approval_ledger_unavailable", retryable=exc.retryable)
  except (ApprovalRemoteProtocolError, sqlite3.Error, OSError) as exc:
    retryable = isinstance(exc, ApprovalRemoteProtocolError)
    if payload is None:
      return _setting_unreachable("approval_ledger_unavailable", retryable=retryable)
    return _setting_unreachable(
      "approval_policy_outcome_uncertain",
      retryable=retryable,
      outcome_uncertain=True,
    )
  return JSONResponse(
    _approval_policy_body(setting), headers={"Cache-Control": "private, no-store"},
  )


__all__ = [
  "ApprovalPolicyRequest",
  "CONTINUE_STATUS_CONTINUED",
  "CONTINUE_STATUS_REFUSED",
  "CONTINUE_STATUS_UNKNOWN",
  "approval_policy_response",
  "classify_vote_outcome",
  "tool_approval_response",
  "tool_result_response",
]
