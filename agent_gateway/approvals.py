from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from dataclasses import asdict, is_dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol, cast
from urllib.parse import quote

from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from .approval_continuation import (
  ApprovalContinuationOwner,
  ChildContinueRequest,
  ContinuationRefusal,
  RootContinueRequest,
)
from .approval_policy import (
  MONEY_BOUNDARY_TOOL_CLASSES,
  ApprovalGrade,
  ApprovalPolicy,
  ApprovalRequest,
  ApprovalVote,
  PersistentGrant,
  approval_constraint_permits_grant_or_reuse,
  approval_is_executable,
  approval_reuse_scope_authorized,
  derive_approval_grade,
  new_approval_id,
  normalize_decider_surface,
  parse_decider_sign_in_method,
  utc_now,
)
from .approval_store import (
  APPROVAL_STORE_UNAVAILABLE_ERRORS,
  TERMINAL_STATES,
  ApprovalLedgerUnavailable,
  ApprovalExecutableBindingError,
  ApprovalRequestLocator,
  ApprovalRequestStore,
  PersistentGrantCancellationFenced,
  RootTurnRecordError,
  verify_policy_generation,
)
from .person_connections import ConnectionLevel, PersonConnectionError
from .events import CommercialReauthorizationRefusedEvent, event_to_dict
from .policy_controls import effective_allow_tool_type
from .money_confirmation import WITNESS_DECISIONS, witness_order_on_its_instance
from .witness_instance import WitnessInstance, WitnessKind
from .single_user_policy import (
  ORDER_DECISION_REQUIRES_SIGNED_IN_PERSON,
  PasskeyError,
  signed_in_person_may_decide,
)
from .session import CallerKind, GatewaySession, session_owner_user_id
from .undo_token_lifetime import owner_id as undo_owner_id, conversation_id as undo_conversation_id
from .tool_dispatcher import ToolDispatcher
from .tool_dispatcher_approval_lifecycle import build_tool_approval_request_event


log = logging.getLogger("agent_gateway.approvals")

class _RecordVoteWithAutonomousDelivery(Protocol):
  async def __call__(
    self,
    approval_id: str,
    vote: ApprovalVote,
    *,
    delivery: Mapping[str, Any],
  ) -> ApprovalRequest: ...


class ApprovalActionError(Exception):
  def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
    super().__init__(str(payload.get("error") or payload))
    self.status_code = status_code
    self.payload = payload


def approval_ledger_unavailable_response(exc: BaseException) -> JSONResponse:
  """The one door answer to an approval store that cannot answer: 503, named.

  `retryable` is true only when the store said so (`ApprovalLedgerUnavailable`
  busy, local or carried across the approval remote): the same call can succeed
  once the ledger's other holder lets go. Any other refusal is false.
  """
  return JSONResponse(
    status_code=503,
    content={
      "error": "approval_ledger_unavailable",
      "detail": "Approval store unavailable",
      "retryable": bool(getattr(exc, "retryable", False)),
    },
  )


_VOTE_UNRESOLVED_MESSAGE = (
  "This sign-in is not recognised as a person's, so it cannot approve or deny. "
  "Sign in again from the app you use yourself."
)
_VOTE_AGENT_MESSAGE = (
  "Only a person signed in as this user can approve or deny. "
  "This request came from a program acting for the user."
)


_CONNECTION_REFUSED_MESSAGE = (
  "The connection this session decides by is no longer live or may not make this decision. "
  "Connect the channel again, signed in on the web."
)


def caller_kind_from_presence(
  *, signed_in_person: bool, connection_level: ConnectionLevel | None = None,
) -> CallerKind:
  """The one owner of a session's caller kind: `human` exactly when the approval owner
  records the person's presence, else `agent`.

  A key is access only: no key, and nothing a key's holder states, makes a session a
  person's. Presence is `signed_in_person` (a web subject assertion verified for this very
  init) or a live connection the person made while signed in, at level `decides`
  (`connection_level`; Form C section 3.3). A `deny_only` connection leaves the kind `agent`,
  so research's and jobs' labels never read it as a person; the approval doors admit it by
  name for listing and for a denial (`require_decider_caller`). A restored, dispatched,
  child or relay session has no presence and is an agent's. With no credentials resolver
  there is no presence to read: the kind is `agent`.
  """
  return "human" if signed_in_person or connection_level == "decides" else "agent"


def session_connection_level(session: GatewaySession | None) -> ConnectionLevel | None:
  """The level of the live connection a session proved, or None. The store re-checks it at the vote."""
  if session is None or getattr(session, "connection_id", None) is None:
    return None
  return session.connection_level


def require_decider_caller(
  caller_kind: CallerKind | None,
  session: GatewaySession,
  *,
  approved: bool,
  unresolved_message: str = _VOTE_UNRESOLVED_MESSAGE,
  agent_message: str = _VOTE_AGENT_MESSAGE,
) -> None:
  """A decision door's admission: a human caller, or a `deny_only` connection denying.

  The connection's caller kind stays `agent`; it is admitted here by name, and only for
  `approved=False`. Anything else is `require_human_caller`'s refusal.
  """
  if caller_kind != "human" and not approved and session_connection_level(session) == "deny_only":
    return
  require_human_caller(
    caller_kind, unresolved_message=unresolved_message, agent_message=agent_message,
  )


def approval_view_caller_kind(
  caller_kind: CallerKind | None, session: GatewaySession,
) -> CallerKind | None:
  """The kind the approval listing reads: a live `deny_only` connection lists that user's asks
  across channels as a person does, while its own caller kind stays `agent` (Form C build note 8a)."""
  if caller_kind != "human" and session_connection_level(session) == "deny_only":
    return "human"
  return caller_kind


def require_human_caller(
  caller_kind: CallerKind | None,
  *,
  unresolved_message: str = _VOTE_UNRESOLVED_MESSAGE,
  agent_message: str = _VOTE_AGENT_MESSAGE,
) -> None:
  """A decision is a person's act: an approval door admits a human caller only.

  `caller_kind` is what `AuthManager.verify_token_caller_kind` returned for the
  bearer at the door. An agent's bearer (the delegated tool-callback bearer, a
  session opened on an agent client channel, a dispatched run's or a detached
  child's own session) records no vote, yes or no; neither does a session no
  door classified. The approval-policy setting's write applies the same rule
  with its own words.
  """
  if caller_kind == "human":
    return
  if caller_kind is None:
    raise ApprovalActionError(
      403, {"error": unresolved_message, "code": "caller_kind_unresolved"},
    )
  raise ApprovalActionError(
    403, {"error": agent_message, "code": "approval_requires_human_caller"},
  )


_ORDER_DECISION_MESSAGE = (
  "An order can be approved only from a fresh web sign-in. "
  "Open the order in the web app, signed in as this user, and decide it there."
)


def require_signed_in_person_for_order(
  *, tool_class: str, approving: bool, signed_in_person: bool,
  sign_in_method: str | None = None,
  witness_order: WitnessKind | None = None,
  witness_instance: WitnessKind | None = None,
) -> None:
  """Require a fresh sign-in and, when its method is stated, Google for an order.

  The one exception, a development sign-in approving a practice order on a practice
  instance or an order for a proven paper account on a paper instance, is `witness_order`,
  computed only by `money_confirmation.witness_order_on_its_instance`
  (`_require_decider_may_decide`). `witness_instance` is the approval store's start fact: at
  a paper instance a session that states no sign-in method is refused too.
  403 `order_decision_requires_signed_in_person`, shaped like `require_human_caller`'s;
  the caller writes nothing after this raises. A denial passes.
  """
  if signed_in_person_may_decide(
    tool_class=tool_class, approving=approving, signed_in_person=signed_in_person,
    sign_in_method=sign_in_method,
    witness_order=witness_order,
    witness_instance=witness_instance,
  ):
    return
  raise ApprovalActionError(
    403, {"error": _ORDER_DECISION_MESSAGE, "code": ORDER_DECISION_REQUIRES_SIGNED_IN_PERSON},
  )


def _approval_request_to_dict(request_record: ApprovalRequest) -> dict[str, Any]:
  if is_dataclass(request_record):
    encoded = jsonable_encoder(asdict(request_record))
    if isinstance(encoded, dict):
      encoded.pop("notification_policy", None)
      for trade_key in ("trade_act", "trade_instructions"):
        if encoded.get(trade_key) is None:
          encoded.pop(trade_key, None)
      if request_record.trade_instructions is not None:
        # The instruction's own JSON form: a cancel carries no disclosure keys, a placement no expiry.
        encoded["trade_instructions"] = [
          item.to_json() for item in request_record.trade_instructions
        ]
      if encoded.get("notification") is None:
        encoded.pop("notification", None)
    return encoded
  encoded = jsonable_encoder(request_record)
  if isinstance(encoded, dict):
    result = dict(encoded)
    result.pop("notification_policy", None)
    for trade_key in ("trade_act", "trade_instructions"):
      if result.get(trade_key) is None:
        result.pop(trade_key, None)
    if result.get("notification") is None:
      result.pop("notification", None)
    return result
  return {"approval": encoded}


def _approval_replay_result(request_record: ApprovalRequest, *, approved: bool) -> dict[str, Any]:
  requested_decision = "approved" if approved else "denied"
  settled_decision = (
    request_record.state.removeprefix("auto_")
    if request_record.decision is None else request_record.decision
  )
  return {
    "approval": _approval_request_to_dict(request_record),
    "outcome": "already_decided" if requested_decision == settled_decision else "conflict",
    "requested_act": "approve" if approved else "deny",
    "state_unchanged": True,
    "next_call": {
      "method": "GET",
      "path": f"/api/control/approvals/{quote(request_record.approval_id, safe='')}",
    },
  }


def _resolve_store_and_policy(
  *,
  target_session: GatewaySession,
  app_state: Any,
  authoritative_store: ApprovalRequestStore | None = None,
  authoritative_policy: ApprovalPolicy | None = None,
) -> tuple[ApprovalRequestStore | None, ApprovalPolicy | None]:
  if authoritative_store is not None or authoritative_policy is not None:
    return authoritative_store, authoritative_policy
  store = getattr(target_session, "approval_store", None) or getattr(app_state, "gateway_approval_store", None)
  policy = getattr(target_session, "approval_policy", None) or getattr(app_state, "gateway_approval_policy", None)
  return store, policy


class PendingApprovalBlocksSendError(Exception):
  def __init__(self, pending_approvals: list[dict[str, Any]]) -> None:
    super().__init__("approval_pending")
    self.pending_approvals = pending_approvals

  def to_payload(self) -> dict[str, Any]:
    return {
      "error": "approval_pending",
      "message": "An approval request is awaiting your decision in this conversation; approve or deny it before sending a new message.",
      "pending_approvals": self.pending_approvals,
    }


async def list_conversation_pending_approval_events(
  *, session: GatewaySession, app_state: Any,
) -> list[dict[str, Any]]:
  store, _policy = _resolve_store_and_policy(target_session=session, app_state=app_state)
  if store is None:
    return []
  session_ids = {session.session_id, session.conversation_session_id}
  lifetimes = getattr(app_state, "undo_token_lifetimes", None)
  if lifetimes is not None:
    session_ids.update(lifetimes.session_ids(
      owner=undo_owner_id(session), conversation=undo_conversation_id(session),
    ))
  live_sessions = {session.session_id: session}
  auth = getattr(app_state, "auth", None)
  if auth is not None:
    for candidate in list(auth.session_store.sessions.values()):
      if candidate.session_id in session_ids and undo_owner_id(candidate) == undo_owner_id(session):
        live_sessions[candidate.session_id] = candidate
  events: dict[str, dict[str, Any]] = {}
  for live_session in live_sessions.values():
    for approval_id, entry in live_session.pending_tools.items():
      if entry.get("status") != "approval_pending" or entry.get("durable_approval"):
        continue
      nonce = entry.get("nonce")
      if not isinstance(approval_id, str) or not approval_id or not isinstance(nonce, str) or not nonce:
        continue
      req = await store.get(approval_id)
      if (
        req is None
        or req.state != "pending_user"
        or req.delegation_id is not None
        or req.user_id != session_owner_user_id(session)
        or req.approval_id != approval_id
      ):
        continue
      if req.channel and session.channel and req.channel.strip().lower() != session.channel.strip().lower():
        continue
      events[req.approval_id] = build_tool_approval_request_event(
        req,
        nonce=nonce,
        resolved_qualifier=req.blast_radius_summary,
        reason=req.reason,
        allow_persistent_approval=req.persistent_grant_scope is not None,
        ts=req.requested_at.timestamp(),
      )
  pending = await store.list_pending_session_approvals(
    tenant_storage_id=session_owner_user_id(session),
    session_ids=frozenset(s for s in session_ids if s),
  )
  for req, nonce in pending:
    if req.channel and session.channel and req.channel.strip().lower() != session.channel.strip().lower():
      continue
    events[req.approval_id] = build_tool_approval_request_event(
      req,
      nonce=nonce,
      resolved_qualifier=req.blast_radius_summary,
      reason=req.reason,
      allow_persistent_approval=req.persistent_grant_scope is not None,
      ts=req.requested_at.timestamp(),
    )
  return sorted(events.values(), key=lambda event: (event["ts"], event["approval_id"]))


async def pending_approvals_blocking_send(
  *, session: GatewaySession, app_state: Any,
) -> list[dict[str, Any]]:
  try:
    return await list_conversation_pending_approval_events(session=session, app_state=app_state)
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    log.warning(
      "Approval store unavailable during send pre-check; deferring to tool approval enforcement",
      exc_info=True,
    )
    return []


def _approval_matches_authoritative_identity(
  request_record: Any,
  expected: Mapping[str, Any],
) -> bool:
  for field in (
    "approval_id",
    "tool_call_id",
    "user_id",
    "request_id",
    "run_id",
    "session_id",
  ):
    if str(getattr(request_record, field, "") or "") != str(expected.get(field) or ""):
      return False
  actual_channel = str(getattr(request_record, "channel", "") or "").strip().lower()
  expected_channel = str(expected.get("channel") or "").strip().lower()
  return actual_channel == expected_channel


def _approval_resolution_lock(target_session: GatewaySession, approval_id: str) -> Any:
  locks = getattr(target_session, "_approval_resolution_locks", None)
  if locks is None:
    locks = {}
    setattr(target_session, "_approval_resolution_locks", locks)
  lock = locks.get(approval_id)
  if lock is None:
    lock = asyncio.Lock()
    locks[approval_id] = lock
  return lock


async def _is_durably_quarantined(store: ApprovalRequestStore, approval_id: str) -> bool:
  """Check the durable approval_cancellations ledger for a committed quarantine_ask."""
  ask_ended_by: Callable[[str], Awaitable[Any]] | None = getattr(store, "ask_ended_by", None)
  if not callable(ask_ended_by):
    return False
  try:
    ended = await ask_ended_by(approval_id)
  except KeyError:
    return False
  return bool(getattr(ended, "quarantined", False))


async def _revoke_persistent_grants_for_cancel(store: ApprovalRequestStore, approval_id: str) -> None:
  revoke = getattr(store, "revoke_persistent_grants_for_approval", None)
  if not callable(revoke):
    raise RuntimeError("approval store cannot revoke cancellation-raced grants")
  try:
    await store.revoke_persistent_grants_for_approval(approval_id)
  except asyncio.CancelledError:
    # Store audit hooks run after the SQLite commit. Retry once so both a
    # pre-commit cancellation and a post-commit audit cancellation converge on
    # the same durable no-active-grant state.
    await store.revoke_persistent_grants_for_approval(approval_id)


def _replace_queue_with_cancellation(approval_queue: Any, payload: dict[str, Any]) -> None:
  while True:
    try:
      approval_queue.get_nowait()
    except asyncio.QueueEmpty:
      break
  try:
    approval_queue.put_nowait(payload)
  except asyncio.QueueFull as exc:
    raise ApprovalActionError(409, {"error": "Approval cancellation queue unavailable"}) from exc


def _release_cancelled_approval(
  *,
  target_session: GatewaySession,
  pending_entry: dict[str, Any],
  tool_call_id: str,
  approval_id: str,
) -> None:
  pending_entry["status"] = "approval_received"
  pending_entry["_approval_cancelled"] = True
  approval_queue = target_session.approval_queues.get(approval_id)
  if approval_queue is not None:
    _replace_queue_with_cancellation(
      approval_queue,
      {
        "approved": False,
        "allow_tool_type": False,
        "approval_id": approval_id,
      },
    )


def _validate_pending_entry(*, pending_entry: dict[str, Any], tool_call_id: str, target_session: GatewaySession) -> Any:
  if pending_entry.get("status") == "approval_received":
    raise ApprovalActionError(409, {"error": "Approval already submitted"})

  if pending_entry.get("status") != "approval_pending":
    raise ApprovalActionError(409, {"error": "Invalid pending tool state for approval submission"})

  approval_queue = target_session.approval_queues.get(pending_entry["approval_id"])
  if approval_queue is None:
    raise ApprovalActionError(404, {"error": "Missing approval queue for tool call"})

  return approval_queue


async def keeper_witness_instance(store: ApprovalRequestStore) -> WitnessInstance | None:
  """The store's start fact for a development witness, for a decision that turns on it.

  A store whose keeper cannot be read has not answered: "could not read" is neither "no start
  fact" (a development approval refused as a live order's) nor "not a paper instance" (a
  session that states no method passed). It is answered as the unavailable approval store it
  is, `ApprovalLedgerUnavailable`, which every door answers 503 by name.
  """
  try:
    return await store.witness_instance()
  except ApprovalLedgerUnavailable:
    raise
  except APPROVAL_STORE_UNAVAILABLE_ERRORS as exc:
    raise ApprovalLedgerUnavailable(
      "the approval keeper's start fact could not be read",
      retryable=bool(getattr(exc, "retryable", False)),
    ) from exc


def resolve_approval_grade(
  *,
  approved: bool,
  decider_signed_in: bool,
  decider_sign_in_method: str | None = None,
  passkey_verified: bool = False,
  decider_connection_id: str | None = None,
) -> ApprovalGrade | None:
  """Single canonical owner of approval_grade (RFC 3 Part B: authorship-recorded-not-guessed).

  - Denials carry no approval grade (None).
  - Action grade requires a verified per-action passkey assertion and NEVER admits 'development'.
  - Session grade admits a signed-in person session (google or development) or live connection.
  """
  try:
    return derive_approval_grade(
      approved=approved,
      decider_signed_in=decider_signed_in,
      decider_sign_in_method=decider_sign_in_method,
      passkey_verified=passkey_verified,
      decider_connection_id=decider_connection_id,
    )
  except ValueError:
    raise ApprovalActionError(
      403,
      {
        "error": "Development sign-in cannot reach action approval grade",
        "code": "development_cannot_reach_action_grade",
      },
    ) from None


async def _require_decider_may_decide(
  *,
  policy: Any,
  store: ApprovalRequestStore,
  request_record: ApprovalRequest,
  decider_role: str | None,
  decider_signed_in: bool,
  decider_sign_in_method: str | None = None,
  approved: bool,
  app_state: Any = None,
  decider_session: Any = None,
) -> tuple[WitnessKind | None, str | None]:
  """The role and signed-in-person rules for approving, before any vote, replay or re-issue.

  Returns the kind of witness approval this is, a development sign-in's of a practice order
  or of an order for a proven paper account, the cases whose vote records that kind's
  sentence in `WITNESS_DECISIONS`; None for every other decision. The store's start fact
  (`keeper_witness_instance`) is read on the store the vote is recorded on, at this decision,
  and only where the rule turns on it: an approval at the money boundary by a signed-in
  session that states `development` or no method. A keeper that cannot be read is an
  unavailable store there, so nothing is decided on a start fact that was not read.
  """
  effective_decider_role = decider_role
  if (
    approved
    and decider_session is not None
    and getattr(decider_session, "channel", None) == "web"
    and not policy.role_authorized_for_class(
      decider_role="invite",
      tool_class=request_record.tool_class,
    )
  ):
    recheck: Any = getattr(app_state, "web_owner_authority_recheck", None) if app_state is not None else None
    if recheck is not None:
      try:
        effective_decider_role = await recheck(decider_session)
      except Exception as exc:
        log.warning(
          "Live web owner authority recheck failed | approval_id=%s | error=%s",
          request_record.approval_id,
          type(exc).__name__,
        )
        raise ApprovalActionError(
          503,
          {
            "error": "Owner authority verification unavailable",
            "code": "owner_authority_unavailable",
            "approval_id": str(request_record.approval_id),
          },
        ) from None
  if approved and not policy.role_authorized_for_class(
    decider_role=effective_decider_role,
    tool_class=request_record.tool_class,
  ):
    raise ApprovalActionError(
      403,
      {
        "error": "Role is not authorized to approve this tool class",
        "approval_id": str(request_record.approval_id),
        "tool_class": request_record.tool_class,
      },
    )
  turns_on_the_instance = (
    approved
    and decider_signed_in
    and decider_sign_in_method in (None, "development")
    and request_record.tool_class in MONEY_BOUNDARY_TOOL_CLASSES
  )
  witness_instance = await keeper_witness_instance(store) if turns_on_the_instance else None
  witness_order = (
    witness_order_on_its_instance(request_record, witness_instance)
    if turns_on_the_instance and decider_sign_in_method == "development"
    else None
  )
  require_signed_in_person_for_order(
    tool_class=request_record.tool_class,
    approving=approved,
    signed_in_person=decider_signed_in,
    sign_in_method=decider_sign_in_method,
    witness_order=witness_order,
    witness_instance=None if witness_instance is None else witness_instance.kind,
  )
  return witness_order, effective_decider_role


# `decider_signed_in` is the deciding session's `GatewaySession.signed_in_person`, passed by every
# door that records a vote. It defaults to False, the refusing side: a caller that omits it can deny
# an order but never approve one (`single_user_policy.signed_in_person_may_decide`).
async def _record_vote_and_unblock(
  *,
  target_session: GatewaySession,
  pending_entry: dict[str, Any] | None,
  tool_call_id: str,
  nonce: str | None,
  decider_id: str,
  decider_role: str | None,
  caller_kind: CallerKind | None,
  decider_signed_in: bool = False,
  decider_sign_in_method: str | None = None,
  decider_connection_id: str | None = None,
  approved: bool,
  allow_tool_type: bool,
  reason: str | None,
  app_state: Any,
  authoritative_store: Any | None = None,
  authoritative_policy: Any | None = None,
  authoritative_identity: Mapping[str, Any] | None = None,
  autonomous_delivery: Mapping[str, Any] | None = None,
  durable_request: ApprovalRequest | None = None,
  decider_session: GatewaySession | None = None,
  passkey_assertion: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  approval_id = _vote_approval_id(pending_entry, durable_request)
  lock = _approval_resolution_lock(target_session, approval_id)
  live_delivery: list[tuple[ApprovalRequest, dict[str, Any]]] = []
  async with lock:
    result = await _record_vote_and_unblock_locked(
      target_session=target_session,
      approval_id=approval_id,
      pending_entry=pending_entry,
      tool_call_id=tool_call_id,
      nonce=nonce,
      decider_id=decider_id,
      decider_role=decider_role,
      caller_kind=caller_kind,
      decider_signed_in=decider_signed_in,
      decider_sign_in_method=decider_sign_in_method,
      decider_connection_id=decider_connection_id,
      approved=approved,
      allow_tool_type=allow_tool_type,
      reason=reason,
      app_state=app_state,
      authoritative_store=authoritative_store,
      authoritative_policy=authoritative_policy,
      authoritative_identity=authoritative_identity,
      autonomous_delivery=autonomous_delivery,
      durable_request=durable_request,
      live_delivery=live_delivery,
      decider_session=decider_session,
      passkey_assertion=passkey_assertion,
    )
  if not live_delivery:
    return result
  request_record, queue_payload = live_delivery[0]
  approval_id = request_record.approval_id
  verifier = getattr(app_state, "commercial_resume_verifier", None)
  refusal: ContinuationRefusal | None = None
  if autonomous_delivery is None and callable(verifier):
    verify = cast(Callable[..., Awaitable[tuple[Any, ContinuationRefusal | None]]], verifier)
    _, refusal = await verify(
      session=target_session,
      turn_id=pending_entry.get("root_turn_id") if pending_entry is not None else None,
      job_id=request_record.session_id,
      approval_id=approval_id,
    )
  continuation = {
    "status": "delivered",
    "job_id": request_record.session_id,
    "turn_id": pending_entry.get("root_turn_id") if pending_entry is not None else None,
    "tool_call_id": request_record.tool_call_id,
  }
  store, _policy = _resolve_store_and_policy(
    target_session=target_session, app_state=app_state,
    authoritative_store=authoritative_store, authoritative_policy=authoritative_policy,
  )
  # Recheck transient ownership after the remote authority read. Another vote
  # may have delivered or cancelled this same durable decision while it waited.
  async with lock:
    if store is not None and await _is_durably_quarantined(store, str(approval_id)):
      return {"status": "cancellation_pending", "approval": result["approval"]}
    if pending_entry is None or pending_entry.get("status") == "approval_received":
      return result
    approval_queue = _validate_pending_entry(
      pending_entry=pending_entry, tool_call_id=tool_call_id, target_session=target_session,
    )
    if refusal is not None:
      pending_entry["continuation_refused"] = True
      continuation["status"] = "commercial_reauthorization_refused"
      continuation.update(refusal.to_continuation_fields())
      if store is not None:
        await store.record_continuation_refusal(
          approval_id=approval_id, reason_code=refusal.reason_code, message=refusal.message,
          resolvable_by_retry=(refusal.next_call or {}).get("action") == "retry_approve",
        )
      if target_session.agent_session_log is not None:
        await target_session.agent_session_log.append(event_to_dict(
          CommercialReauthorizationRefusedEvent(
            approval_id=approval_id, reason_code=refusal.reason_code, message=refusal.message,
            workflow_state=refusal.workflow_state, next_call=refusal.next_call,
          )
        ))
      active_turn = target_session.active_turn
      if active_turn is not None:
        active_turn.event_log.append({
          "type": "error", "code": "commercial_reauthorization_refused",
          "error": refusal.message, "reason_code": refusal.reason_code,
          "workflow_state": refusal.workflow_state,
        })
      result["continuation"] = continuation
      return result
    if (
      bool(pending_entry.pop("continuation_refused", False))
      and store is not None
    ):
      await store.clear_continuation_refusal(str(approval_id))
    pending_entry["status"] = "approval_received"
    await approval_queue.put(queue_payload)
    if result.get("outcome") == "already_decided":
      result["continuation"] = continuation
  return result


def _vote_approval_id(
  pending_entry: Mapping[str, Any] | None,
  durable_request: ApprovalRequest | None,
) -> str:
  """The ask a vote names: the pending entry's approval id, else the durable request's.

  The one lookup of a vote's ask. An entry or request that names no ask, or neither
  existing, is the door's 404; never an empty id.
  """
  if pending_entry is not None:
    approval_id = pending_entry.get("approval_id")
  elif durable_request is not None:
    approval_id = durable_request.approval_id
  else:
    approval_id = None
  if not isinstance(approval_id, str) or not approval_id:
    raise ApprovalActionError(404, {"error": "Approval request not found"})
  return approval_id


async def _record_vote_and_unblock_locked(
  *,
  target_session: GatewaySession,
  approval_id: str,
  pending_entry: dict[str, Any] | None,
  tool_call_id: str,
  nonce: str | None,
  decider_id: str,
  decider_role: str | None,
  caller_kind: CallerKind | None,
  decider_signed_in: bool = False,
  decider_sign_in_method: str | None = None,
  decider_connection_id: str | None = None,
  approved: bool,
  allow_tool_type: bool,
  reason: str | None,
  app_state: Any,
  authoritative_store: Any | None = None,
  authoritative_policy: Any | None = None,
  authoritative_identity: Mapping[str, Any] | None = None,
  autonomous_delivery: Mapping[str, Any] | None = None,
  durable_request: ApprovalRequest | None = None,
  live_delivery: list[tuple[ApprovalRequest, dict[str, Any]]],
  decider_session: GatewaySession | None = None,
  passkey_assertion: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  voting_session = decider_session if decider_session is not None else target_session
  if pending_entry is not None and pending_entry.get("nonce") != nonce:
    raise ApprovalActionError(409, {"error": "Nonce mismatch"})
  store, policy = _resolve_store_and_policy(
    target_session=target_session,
    app_state=app_state,
    authoritative_store=authoritative_store,
    authoritative_policy=authoritative_policy,
  )

  if store is None or policy is None:
    raise ApprovalActionError(503, {"error": "Approval subsystem unavailable", "approval_id": str(approval_id)})

  loaded_request = durable_request if durable_request is not None else await store.get(str(approval_id))
  if loaded_request is None:
    raise ApprovalActionError(404, {"error": "Approval request not found", "approval_id": str(approval_id)})
  request_record: ApprovalRequest = loaded_request
  if request_record.tool_call_id != tool_call_id:
    raise ApprovalActionError(404, {"error": "Approval request not found", "approval_id": str(approval_id)})
  if authoritative_identity is not None and not _approval_matches_authoritative_identity(
    request_record,
    authoritative_identity,
  ):
    raise ApprovalActionError(404, {"error": "Approval request not found", "approval_id": str(approval_id)})

  approval_queue = (
    target_session.approval_queues.get(approval_id)
    if pending_entry is not None else None
  )


  async def _replay_and_resume_live_queue() -> dict[str, Any]:
    replay = _approval_replay_result(request_record, approved=approved)
    if (
      replay.get("outcome") == "already_decided"
      and approved
      and approval_is_executable(request_record)
      and pending_entry is not None
      and approval_queue is not None
      and pending_entry.get("status") != "approval_received"
    ):
      _validate_pending_entry(
        pending_entry=pending_entry,
        tool_call_id=tool_call_id,
        target_session=target_session,
      )
      live_delivery.append((request_record, {
        "approved": True,
        "allow_tool_type": effective_allow_tool_type(
          request_record.tool_class,
          request_record.tool_name,
          (
            bool(allow_tool_type)
            and approval_constraint_permits_grant_or_reuse(request_record.approval_constraint)
            and approval_reuse_scope_authorized(request_record)
          ),
        ),
        "approval_id": request_record.approval_id,
      }))
    return replay

  # The store's first-terminal-wins transaction protects one decision per call.
  # Terminal replay reads that winner before considering transient queue state.
  if request_record.state == "expired":
    raise ApprovalActionError(410, {"error": "Approval request expired", "approval_id": str(approval_id)})

  # Who may approve is decided before any replay: an approved-but-undelivered ask is delivered by
  # a matching `approved` replay, so that replay needs the same role and signed-in person as the vote.
  witness_approval, effective_decider_role = await _require_decider_may_decide(
    policy=policy,
    store=store,
    request_record=request_record,
    decider_role=decider_role,
    decider_signed_in=decider_signed_in,
    decider_sign_in_method=decider_sign_in_method,
    approved=approved,
    app_state=app_state,
    decider_session=voting_session,
  )

  # Every non-pending submission carrying a passkey assertion (including denials or terminal
  # asks) and every repeat approval on an approved action-grade / passkey ask must pass through
  # the store's passkey replay/refusal check before any live continuation is delivered.
  needs_store_passkey_replay_check = request_record.state != "pending_user" and (
    passkey_assertion is not None
    or (
      approved
      and request_record.state == "approved"
      and (
        request_record.approval_grade == "action"
        or request_record.decider_sign_in_method == "passkey"
        or getattr(request_record, "decider_passkey_credential_id", None) is not None
      )
    )
  )
  if request_record.state in TERMINAL_STATES and not needs_store_passkey_replay_check:
    return await _replay_and_resume_live_queue()

  if request_record.state != "pending_user" and not needs_store_passkey_replay_check:
    raise ApprovalActionError(
      409,
      {
        "error": "Invalid approval request state for approval submission",
        "approval_id": str(approval_id),
        "state": request_record.state,
      },
    )

  if pending_entry is not None and not needs_store_passkey_replay_check:
    approval_queue = _validate_pending_entry(
      pending_entry=pending_entry,
      tool_call_id=tool_call_id,
      target_session=target_session,
    )

  effective_allow = effective_allow_tool_type(
    request_record.tool_class,
    request_record.tool_name,
    (
      allow_tool_type
      and approval_constraint_permits_grant_or_reuse(request_record.approval_constraint)
      and approval_reuse_scope_authorized(request_record)
    ),
  )

  signed_in_at_raw = getattr(voting_session, "signed_in_at", None)
  decider_signed_in_at_str = (
    str(signed_in_at_raw)
    if isinstance(signed_in_at_raw, (int, float)) and not isinstance(signed_in_at_raw, bool)
    else (signed_in_at_raw if isinstance(signed_in_at_raw, str) and signed_in_at_raw.strip() else None)
  )
  parsed_sign_in_method = (
    parse_decider_sign_in_method(decider_sign_in_method)
    if decider_sign_in_method is not None
    else None
  )
  decider_surface = normalize_decider_surface(getattr(voting_session, "channel", None))
  approval_grade = resolve_approval_grade(
    approved=approved,
    decider_signed_in=decider_signed_in,
    decider_sign_in_method=parsed_sign_in_method,
    passkey_verified=False,
    decider_connection_id=decider_connection_id,
  )
  vote = ApprovalVote(
    vote_id=new_approval_id(),
    approval_id=str(approval_id),
    decider_id=decider_id,
    decider_role=effective_decider_role,
    caller_kind=caller_kind,
    decider_signed_in=decider_signed_in,
    decider_connection_id=decider_connection_id,
    approval_grade=approval_grade,
    decider_sign_in_method=parsed_sign_in_method,
    decider_signed_in_at=decider_signed_in_at_str,
    decider_surface=decider_surface,
    decision="approved" if approved else "denied",
    # A development witness's approval of a practice order, or of an order for a proven paper
    # account, is recorded in that kind's words, never as a signed-in person's approval of a
    # live order; the person's own words follow.
    decision_reason=(
      reason if witness_approval is None
      else " ".join(part for part in (WITNESS_DECISIONS[witness_approval], reason) if part)
    ),
    decided_at=utc_now(),
  )
  vote_outcome_status: str | None = None
  try:
    record_vote_typed: Callable[..., Awaitable[Any]] | None = getattr(
      store, "record_vote_typed", None
    )
    if callable(record_vote_typed):
      if passkey_assertion is not None:
        vote_outcome = await record_vote_typed(
          str(approval_id),
          vote,
          autonomous_delivery=autonomous_delivery,
          passkey_assertion=passkey_assertion,
        )
      else:
        vote_outcome = await record_vote_typed(
          str(approval_id),
          vote,
          autonomous_delivery=autonomous_delivery,
        )
      request_record = vote_outcome.request
      vote_outcome_status = str(vote_outcome.status)
    elif autonomous_delivery is None:
      if passkey_assertion is not None:
        record_with_passkey: Callable[..., Awaitable[ApprovalRequest]] | None = getattr(
          store, "record_vote_with_passkey", None
        )
        if not callable(record_with_passkey):
          raise PasskeyError("passkey_assertion_refused")
        request_record = await record_with_passkey(
          str(approval_id),
          vote,
          passkey_assertion=passkey_assertion,
        )
      else:
        if needs_store_passkey_replay_check:
          raise PasskeyError("passkey_assertion_refused")
        request_record = await store.record_vote(str(approval_id), vote)
    else:
      record_with_delivery: _RecordVoteWithAutonomousDelivery | None
      record_with_delivery = getattr(
        store,
        "record_vote_with_autonomous_delivery",
        None,
      )
      if not callable(record_with_delivery):
        raise ApprovalActionError(
          503,
          {
            "error": "Autonomous approval delivery outbox unavailable",
            "approval_id": str(approval_id),
          },
        )
      if passkey_assertion is not None:
        request_record = await record_with_delivery(
          str(approval_id),
          vote,
          delivery=autonomous_delivery,
          passkey_assertion=passkey_assertion,  # type: ignore[call-arg]
        )
      else:
        if needs_store_passkey_replay_check:
          raise PasskeyError("passkey_assertion_refused")
        request_record = await record_with_delivery(
          str(approval_id),
          vote,
          delivery=autonomous_delivery,
        )
  except PasskeyError as exc:
    raise ApprovalActionError(
      403,
      {
        "error": "Passkey verification required or refused",
        "code": exc.code,
        "approval_id": str(approval_id),
      },
    ) from exc
  except PersonConnectionError as exc:
    # The connection the session proved is no longer live, or its level does not admit this
    # decision: the store re-checked it and recorded nothing.
    raise ApprovalActionError(
      403,
      {"error": _CONNECTION_REFUSED_MESSAGE, "code": exc.code, "approval_id": str(approval_id)},
    ) from exc
  except ValueError as exc:
    raise ApprovalActionError(
      409,
      {
        "error": "Approval constraint rejected this decision",
        "approval_id": str(approval_id),
      },
    ) from exc
  if request_record.state == "expired":
    raise ApprovalActionError(410, {"error": "Approval request expired", "approval_id": str(approval_id)})
  if request_record.state not in ("approved", "denied"):
    raise ApprovalActionError(
      409,
      {
        "error": "Approval request did not resolve",
        "approval_id": str(approval_id),
      },
    )
  # Branch on typed vote outcome when available (F4); fallback to decided_at only for test stubs.
  if (
    vote_outcome_status in ("replayed", "lost")
    or (vote_outcome_status is None and request_record.decided_at != vote.decided_at)
  ):
    return await _replay_and_resume_live_queue()

  if pending_entry is not None:
    pending_entry["tool_class"] = request_record.tool_class
    pending_entry["tool_name"] = request_record.tool_name
    pending_entry["allow_tool_type"] = effective_allow

  if await _is_durably_quarantined(store, str(approval_id)):
    return {
      "status": "cancellation_pending",
      "approval": _approval_request_to_dict(request_record),
    }

  await policy.on_resolve(request=request_record)
  if await _is_durably_quarantined(store, str(approval_id)):
    return {
      "status": "cancellation_pending",
      "approval": _approval_request_to_dict(request_record),
    }
  if (
    request_record.state == "approved"
    and approval_constraint_permits_grant_or_reuse(request_record.approval_constraint)
    and approval_reuse_scope_authorized(request_record)
    and effective_allow
    and request_record.persistent_grant_scope
  ):
    try:
      await store.create_persistent_grant(
        PersistentGrant(
          grant_id=new_approval_id(),
          user_id=request_record.user_id,
          tool_name=request_record.tool_name,
          scope_hint=request_record.persistent_grant_scope,
          args_predicate=request_record.args_predicate,
          granted_at=utc_now(),
          expires_at=None,
          revoked_at=None,
          granted_via_approval_id=str(approval_id),
          policy_id=request_record.policy_id,
        )
      )
    except PersistentGrantCancellationFenced:
      if await _is_durably_quarantined(store, str(approval_id)):
        return {
          "status": "cancellation_pending",
          "approval": _approval_request_to_dict(request_record),
        }
      raise ApprovalActionError(
        409,
        {
          "error": "Persistent approval grant is fenced for cancellation",
          "approval_id": str(approval_id),
        },
      ) from None

  if await _is_durably_quarantined(store, str(approval_id)):
    await _revoke_persistent_grants_for_cancel(store, str(approval_id))
    return {
      "status": "cancellation_pending",
      "approval": _approval_request_to_dict(request_record),
    }

  executable = approval_is_executable(request_record)
  if pending_entry is not None and approval_queue is not None:
    if request_record.state == "approved" and executable:
      live_delivery.append((request_record, {
        "approved": True, "allow_tool_type": effective_allow, "approval_id": request_record.approval_id,
      }))
      return {"approval": _approval_request_to_dict(request_record)}
    pending_entry["status"] = "approval_received"
    await approval_queue.put(
      {
        "approved": executable,
        "allow_tool_type": effective_allow,
        "approval_id": str(approval_id),
      }
    )
  log.info(
    "Tool approval: %s | approved=%s allow_tool_type=%s approval_id=%s",
    request_record.tool_name,
    executable,
    effective_allow,
    approval_id,
  )
  return {"approval": _approval_request_to_dict(request_record)}


async def _record_durable_vote_and_continue(
  *,
  authenticated: GatewaySession,
  tenant_storage_id: str,
  request_record: ApprovalRequest,
  locator: ApprovalRequestLocator,
  nonce: str | None,
  store: ApprovalRequestStore,
  policy: ApprovalPolicy,
  decider_id: str,
  decider_role: str | None,
  caller_kind: CallerKind | None,
  decider_signed_in: bool = False,
  decider_sign_in_method: str | None = None,
  decider_connection_id: str | None = None,
  approved: bool,
  allow_tool_type: bool,
  reason: str | None,
  app_state: Any,
  passkey_assertion: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Record a tenant-verified vote without inventing a waiting queue or job."""
  # Refused before the policy-generation re-issue, the vote and the continuation: an approving
  # replay of an approved-but-undelivered ask delivers it, so it needs the same decider.
  _witness_approval, effective_decider_role = await _require_decider_may_decide(
    policy=policy,
    store=store,
    request_record=request_record,
    decider_role=decider_role,
    decider_signed_in=decider_signed_in,
    decider_sign_in_method=decider_sign_in_method,
    approved=approved,
    app_state=app_state,
    decider_session=authenticated,
  )
  # The decision route owns the vote and its one policy-generation check: no vote
  # lands under a generation other than the root turn's. The continuation hook
  # owns execution and executes nothing under another generation.
  if request_record.state == "pending_user" and locator.executable_binding_state == "captured":
    reissued = await _reissue_under_current_policy_generation(
      store=store,
      policy=policy,
      request_record=request_record,
      tenant_storage_id=tenant_storage_id,
      app_state=app_state,
    )
    if reissued is not None:
      return reissued
  result = await _record_vote_and_unblock(
    target_session=authenticated,
    pending_entry=None,
    tool_call_id=request_record.tool_call_id,
    nonce=nonce,
    decider_id=decider_id,
    decider_role=effective_decider_role,
    caller_kind=caller_kind,
    decider_signed_in=decider_signed_in,
    decider_sign_in_method=decider_sign_in_method,
    decider_connection_id=decider_connection_id,
    approved=approved,
    allow_tool_type=allow_tool_type,
    reason=reason,
    app_state=app_state,
    authoritative_store=store,
    authoritative_policy=policy,
    durable_request=request_record,
    passkey_assertion=passkey_assertion,
  )
  if result.get("outcome") == "conflict":
    return result
  if result.get("continuation", {}).get("status") == "commercial_reauthorization_refused":
    return result
  # A matching replay (already_decided) changes no stored decision, so it still
  # reaches the idempotent continuation: an approved, undelivered call is
  # delivered, restored or re-issued here; a delivered one answers already_delivered.
  return await ApprovalContinuationOwner.continue_decided_approval(
    app_state=app_state,
    locator=locator,
    request_record=request_record,
    tenant_storage_id=tenant_storage_id,
    store=store,
    policy=policy,
    result=result,
    reissue_under_current_policy_generation=_reissue_under_current_policy_generation,
  )


async def _reissue_under_current_policy_generation(
  *,
  store: ApprovalRequestStore,
  policy: ApprovalPolicy,
  request_record: ApprovalRequest,
  tenant_storage_id: str,
  app_state: Any,
) -> dict[str, Any] | None:
  """Re-issue a captured root call whose turn's policy generation is not current.

  Nothing is voted, resolved or executed: the store re-issues the call under the
  current generation, the root hook publishes the new ask on the job's durable
  log, and the response names the new approval's decision. A concurrent
  decision that finds the call already re-issued names the same successor and
  publishes nothing. None means the generation still matches, or the call has
  no root turn to compare.
  """
  # Only a root turn records its admitting policy generation; no child durable
  # record carries one, so child calls are not verified here.
  try:
    located = await store._locate_root_turn_for_approval(
      approval_id=request_record.approval_id, tenant_storage_id=tenant_storage_id,
    )
    if located is None:
      return None
    job_id, tool_call_id, nonce, turn_id = located
    record = await store._read_root_turn_for_executor(
      job_id=job_id, turn_id=turn_id, tenant_storage_id=tenant_storage_id,
    )
  except RootTurnRecordError:
    # Unreadable custody is the continuation's to classify.
    return None
  if record is None:
    return None
  current_policy: Any = policy
  generation = await store.record_policy_generation(
    policy_id=current_policy.policy_id,
    policy_version=current_policy.policy_version,
    policy_bundle_hash=current_policy.policy_bundle_hash,
    make_current=False,
  )
  mismatch = verify_policy_generation(record.policy_generation_ref, generation.generation_ref)
  if mismatch is None:
    return None
  try:
    successor, _published_nonce, successor_turn_id, created = await store.reissue_parked_approval(
      approval_id=request_record.approval_id,
      job_id=job_id,
      tool_call_id=tool_call_id,
      nonce=nonce,
      turn_id=turn_id,
      tenant_storage_id=tenant_storage_id,
      generation=generation,
    )
  except (RootTurnRecordError, ApprovalExecutableBindingError) as exc:
    raise ApprovalActionError(
      409,
      {
        "error": "Approval request could not be re-issued under the current policy",
        "approval_id": request_record.approval_id,
        "code": mismatch.code,
      },
    ) from exc
  continuation_owner = getattr(app_state, "approval_continuation_owner", None)
  root_hook = getattr(app_state, "root_continue_hook", None) or (
    continuation_owner.root_driver if continuation_owner is not None else None
  )
  if created and root_hook is None:
    log.warning("Re-issued approval ask unpublished: no root_continue_hook | approval_id=%s", successor.approval_id)
  elif created and root_hook is not None:
    try:
      published = await root_hook(
        RootContinueRequest(
          approval_id=successor.approval_id,
          tenant_storage_id=tenant_storage_id,
          reissued_from=request_record.approval_id,
        )
      )
      if published.status != "policy_generation_changed":
        log.warning(
          "Re-issued approval ask unpublished | approval_id=%s status=%s",
          successor.approval_id, published.status,
        )
    except Exception:
      log.warning("Re-issued approval ask unpublished | approval_id=%s", successor.approval_id, exc_info=True)
  superseded = await store.get(request_record.approval_id)
  return {
    "approval": _approval_request_to_dict(superseded or request_record),
    "continuation": {
      "status": "policy_generation_changed",
      "job_id": job_id,
      "turn_id": successor_turn_id,
      "tool_call_id": tool_call_id,
      "error": ToolDispatcher._approved_binding_error(
        mismatch.code,
        "The approval policy changed since this call parked; it was re-issued for a decision under the current policy.",
        request=successor,
        next_call=(
          "Decide the re-issued approval under the current policy: "
          f"POST /control/runs/{job_id}/approvals/{successor.approval_id} with {{\"approved\": true|false}}"
        ),
      ),
    },
  }


async def _cancel_pending_approval_and_unblock(
  *,
  target_session: GatewaySession,
  pending_entry: dict[str, Any],
  tool_call_id: str,
  nonce: str | None,
  decider_id: str,
  decider_role: str | None,
  reason: str,
  app_state: Any,
  authoritative_store: ApprovalRequestStore,
  authoritative_policy: ApprovalPolicy,
  expected_owner_user_id: str,
  expected_request_id: str,
  expected_run_id: str | None,
  expected_session_id: str,
  expected_channel: str | None,
  autonomous_delivery: Mapping[str, Any] | None = None,
  release_queue: bool = True,
  fence_if_decided: bool = True,
) -> dict[str, Any]:
  """Fail closed at a run-cancellation boundary and release only denial."""

  approval_id = str(pending_entry.get("approval_id") or "").strip()
  if not approval_id:
    raise ApprovalActionError(409, {"error": "Approval cancellation identity unavailable"})
  if pending_entry.get("nonce") != nonce:
    raise ApprovalActionError(409, {"error": "Nonce mismatch"})
  _ = app_state
  store = authoritative_store
  policy = authoritative_policy
  if store is None or policy is None:
    raise ApprovalActionError(
      503,
      {"error": "Approval subsystem unavailable", "approval_id": approval_id},
    )

  # Single-transaction, replayable cancellation or quarantine (§3.3 / §4.6).
  typed_op = store.quarantine_ask if fence_if_decided else store.cancel_undecided
  op_name = "quarantine" if fence_if_decided else "cancel"
  caller_tag = hashlib.sha256(
    f"{decider_id or ''}|{decider_role or ''}|{reason}".encode("utf-8")
  ).hexdigest()[:12]
  cancellation_id = f"{op_name}:{expected_request_id}:{approval_id}:{nonce}:{caller_tag}"
  async def _invoke_cancellation() -> Any:
    return await typed_op(
      approval_id,
      cancellation_id=cancellation_id,
      expected_tool_call_id=tool_call_id,
      expected_user_id=expected_owner_user_id,
      expected_request_id=expected_request_id,
      expected_run_id=expected_run_id,
      expected_session_id=expected_session_id,
      expected_channel=expected_channel,
      decider_id=decider_id,
      decider_role=decider_role,
      decision_reason=reason,
      requested_by=decider_id,
      autonomous_delivery=autonomous_delivery,
    )

  try:
    outcome = await asyncio.shield(_invoke_cancellation())
  except asyncio.CancelledError:
    # Replay with the exact same cancellation_id to learn the committed outcome
    # without re-reading state and misattributing another writer's decision.
    outcome = await _invoke_cancellation()
  except KeyError as exc:
    raise ApprovalActionError(
      404,
      {"error": "Approval request not found", "approval_id": approval_id},
    ) from exc

  lock = _approval_resolution_lock(target_session, approval_id)
  async with lock:
    if outcome.outcome == "refused":
      return {"identity_matches": False, "quarantined": True}

    request_record = outcome.request
    if request_record is None:
      raise ApprovalActionError(
        404,
        {"error": "Approval request not found", "approval_id": approval_id},
      )
    transitioned = outcome.outcome == "applied" and outcome.ended_ask
    resolve_hook_ok = True
    if transitioned:
      try:
        await policy.on_resolve(request=request_record)
      except asyncio.CancelledError:
        resolve_hook_ok = False
        log.warning(
          "Approval cancellation resolve hook was cancelled for %s",
          approval_id,
          exc_info=True,
        )
      except Exception:
        resolve_hook_ok = False
        log.warning(
          "Approval cancellation resolve hook failed for %s",
          approval_id,
          exc_info=True,
        )
    if outcome.outcome == "applied" and resolve_hook_ok:
      try:
        await store.mark_cancellation_effects_done(cancellation_id)
      except Exception:
        pass
    if release_queue and (outcome.outcome == "applied" or fence_if_decided):
      _release_cancelled_approval(
        target_session=target_session,
        pending_entry=pending_entry,
        tool_call_id=tool_call_id,
        approval_id=approval_id,
      )
    if outcome.outcome == "applied" and not resolve_hook_ok:
      raise ApprovalActionError(
        503,
        {
          "error": "Approval cancellation follow-up hook failed",
          "code": "cancellation_resolve_hook_failed",
          "approval_id": approval_id,
          "cancellation_id": cancellation_id,
          "effects_done": False,
          "transitioned": transitioned,
        },
      )
    return {
      "identity_matches": True,
      "transitioned": transitioned,
      "quarantined": request_record.state not in {"denied", "auto_denied"},
      "approval": _approval_request_to_dict(request_record),
    }


__all__ = [
  "ApprovalActionError",
  "require_signed_in_person_for_order",
  "_approval_request_to_dict",
  "_record_durable_vote_and_continue",
  "_cancel_pending_approval_and_unblock",
  "_release_cancelled_approval",
  "_record_vote_and_unblock",
]
