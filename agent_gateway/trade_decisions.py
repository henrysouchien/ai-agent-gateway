"""The web-started trade decision door: ``POST {prefix}/approvals/trade-decisions``.

A person's confirmed trade decision is recorded only inside that person's own
session, by the door votes use, and only from a fresh web sign-in
(``GatewaySession.signed_in_person``; docs/design/approval-settings-per-user-and-live-order-consent-2026-11-11.md §3d). Risk's server calls it with the person's session
bearer (a chat session or the control-plane session, channel ``web``); the browser
holds no token. The door admits a human caller only, takes the tenant, user and
channel from the session and never from the body, and records through the store's
``record_trade_decision`` operation, which is keyed by the browser-minted
``confirmation_id`` (docs/design/the-keeper-records-and-answers-trade-decisions-2026-11-12.md,
Part 2).

Signed-claim headers are not an identity here: only a session bearer authenticates.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from .approval_policy import (
  TRADE_CONFIRMATION_ID_RE,
  TradeInstruction,
  TradeDecisionError,
  TradeRecord,
  normalize_decider_surface,
)
from .approval_remote import is_unknown_operation_refusal
from .approval_store import APPROVAL_STORE_UNAVAILABLE_ERRORS
from .approvals import (
  ApprovalActionError,
  _resolve_store_and_policy,
  approval_ledger_unavailable_response,
  keeper_witness_instance,
  require_human_caller,
  require_signed_in_person_for_order,
)
from .session import AuthManager, session_owner_user_id

log = logging.getLogger("agent_gateway.trade_decisions")

# The whole store call, from the door's side. A write that finishes after it is safe:
# it is idempotent on the confirmation_id, so the caller's retry finds it.
TRADE_DECISION_RECORD_DEADLINE_SECONDS = 5.0

TRADE_DECISION_RECORD_OPERATION = "trade_decision.record"


class TradeDecisionRequest(BaseModel):
  """The body. Unknown keys are refused; the instructions are validated as `TradeInstruction`s."""

  model_config = ConfigDict(extra="forbid")

  confirmation_id: str
  act: str
  instructions: list[dict[str, Any]]


def _malformed(reason: str) -> JSONResponse:
  return JSONResponse(
    {"error": "malformed_trade_decision", "detail": reason}, status_code=422,
  )


def _parse_record(raw: object) -> tuple[str, TradeRecord] | JSONResponse:
  try:
    body = TradeDecisionRequest.model_validate(raw)
  except ValidationError:
    return _malformed("the body must be exactly confirmation_id, act and instructions")
  if TRADE_CONFIRMATION_ID_RE.fullmatch(body.confirmation_id) is None:
    return _malformed("confirmation_id must be 32 lowercase hex characters")
  try:
    record = TradeRecord(
      act=body.act,  # type: ignore[arg-type]
      instructions=tuple(TradeInstruction.from_json(item) for item in body.instructions),
    )
  except (ValueError, TypeError) as exc:
    return _malformed(str(exc))
  return body.confirmation_id, record


# The event loop holds only weak references to tasks: a write answered by the deadline
# is kept here until it finishes, so it is never collected mid-write.
_IN_FLIGHT_WRITES: set[asyncio.Future[Any]] = set()


def _consume_late_result(task: asyncio.Future[Any]) -> None:
  # Whatever the outcome, retrieve the exception here so a write that finishes after the
  # deadline is not reported as never retrieved; the answer path reads `result()` itself.
  _IN_FLIGHT_WRITES.discard(task)
  if not task.cancelled():
    task.exception()


async def trade_decision_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  # Authenticate before reading the body: a refused caller learns nothing about its shape.
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  session, caller_kind = auth.verify_token_caller_kind(token)
  try:
    require_human_caller(caller_kind)
    # Recording a trade decision is approving an order: a fresh web sign-in only.
    require_signed_in_person_for_order(
      tool_class="irreversible", approving=True, signed_in_person=session.signed_in_person,
      sign_in_method=session.sign_in_method,
    )
  except ApprovalActionError as exc:
    return JSONResponse(exc.payload, status_code=exc.status_code)
  if getattr(session, "channel", None) == "web":
    recheck: Any = getattr(request.app.state, "web_owner_authority_recheck", None)
    if recheck is not None:
      try:
        live_role = await recheck(session)
      except Exception as exc:
        log.warning(
          "Live web owner authority recheck failed at trade decision | error=%s",
          type(exc).__name__,
        )
        return JSONResponse(
          {
            "error": "Owner authority verification unavailable",
            "code": "owner_authority_unavailable",
          },
          status_code=503,
        )
      if live_role != "owner":
        return JSONResponse(
          {
            "error": "Role is not authorized to approve this tool class",
            "code": "owner_authority_revoked",
          },
          status_code=403,
        )
  try:
    raw = await request.json()
  except ValueError:
    return _malformed("the body must be a JSON object")
  parsed = _parse_record(raw)
  if isinstance(parsed, JSONResponse):
    return parsed
  confirmation_id, record = parsed
  store, _policy = _resolve_store_and_policy(
    target_session=session, app_state=request.app.state,
  )
  if store is None:
    return JSONResponse({"error": "Approval subsystem unavailable"}, status_code=503)
  if session.sign_in_method is None:
    # A session that states no sign-in method passed the rule above without the keeper's start
    # fact. At a paper instance a real broker is reachable and such a session decides no order,
    # so the same rule is asked again with the fact, read here under the record's deadline.
    try:
      witness_instance = await asyncio.wait_for(
        keeper_witness_instance(store), timeout=TRADE_DECISION_RECORD_DEADLINE_SECONDS,
      )
      require_signed_in_person_for_order(
        tool_class="irreversible", approving=True, signed_in_person=session.signed_in_person,
        sign_in_method=None,
        witness_instance=None if witness_instance is None else witness_instance.kind,
      )
    except ApprovalActionError as exc:
      return JSONResponse(exc.payload, status_code=exc.status_code)
    except TimeoutError:
      log.warning("trade decision start-fact read not answered within its deadline | failure=true")
      return JSONResponse({"error": "record_not_answered"}, status_code=503)
    except APPROVAL_STORE_UNAVAILABLE_ERRORS as exc:
      return approval_ledger_unavailable_response(exc)
  tenant_storage_id = session_owner_user_id(session)
  channel = session.channel.strip() if isinstance(session.channel, str) else None
  signed_in_at_raw = getattr(session, "signed_in_at", None)
  decider_signed_in_at_str = (
    str(signed_in_at_raw)
    if isinstance(signed_in_at_raw, (int, float)) and not isinstance(signed_in_at_raw, bool)
    else (signed_in_at_raw if isinstance(signed_in_at_raw, str) and signed_in_at_raw.strip() else None)
  )
  decider_surface = normalize_decider_surface(channel)
  write = asyncio.ensure_future(store.record_trade_decision(
    tenant_storage_id=tenant_storage_id,
    user_id=tenant_storage_id,
    decider_id=tenant_storage_id,
    channel=channel or None,
    confirmation_id=confirmation_id,
    record=record,
    decider_signed_in=session.signed_in_person,
    decider_sign_in_method=session.sign_in_method,
    decider_signed_in_at=decider_signed_in_at_str,
    decider_surface=decider_surface,
  ))
  _IN_FLIGHT_WRITES.add(write)
  write.add_done_callback(_consume_late_result)
  done, _pending = await asyncio.wait({write}, timeout=TRADE_DECISION_RECORD_DEADLINE_SECONDS)
  if not done:
    log.warning("trade decision record not answered within its deadline | failure=true")
    return JSONResponse({"error": "record_not_answered"}, status_code=503)
  try:
    reference = write.result()
  except Exception as exc:
    if isinstance(exc, TradeDecisionError) and exc.code == "confirmation_id_reused":
      return JSONResponse({"error": "confirmation_id_reused"}, status_code=422)
    if is_unknown_operation_refusal(exc, TRADE_DECISION_RECORD_OPERATION):
      # A keeper that predates the operation: nothing was recorded; no retry helps.
      return JSONResponse({"error": "keeper_not_ready"}, status_code=503)
    if isinstance(exc, APPROVAL_STORE_UNAVAILABLE_ERRORS):
      return approval_ledger_unavailable_response(exc)
    raise
  return JSONResponse(
    {"decision_reference": reference}, headers={"Cache-Control": "private, no-store"},
  )


__all__ = [
  "TRADE_DECISION_RECORD_DEADLINE_SECONDS",
  "TradeDecisionRequest",
  "trade_decision_response",
]
