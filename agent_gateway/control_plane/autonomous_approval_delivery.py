from __future__ import annotations

import base64
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
import uuid
import inspect
import json
import logging
import os
from typing import Any, Awaitable, Callable, Mapping, Protocol, cast

from agent_gateway.approval_continuation import (
  ApprovalContinuationOwner,
  ChildContinueOutcome,
  ContinueStatus,
)
from agent_gateway.approvals import _approval_replay_result
from agent_gateway.approval_policy import (
  MONEY_BOUNDARY_TOOL_CLASSES,
  ApprovalRequest,
  ApprovalVote,
  approval_is_executable,
  approval_reuse_fields,
  approval_request_from_projection,
  approval_request_projection,
  utc_now,
)
from agent_gateway.autonomous_runner import (
  AutonomousRegistry,
  AutonomousTask,
  autonomous_child_channel,
)
from agent_gateway.autonomous_runner_state import task_approval_continuations
from agent_gateway.autonomous_approval_channel import (
  AutonomousApprovalChannelParent,
  AutonomousApprovalChannelAuthority,
)
from agent_gateway.autonomous_claim_broker import AutonomousClaimBroker
from agent_gateway.autonomous_credential_handoff import claim_token_sha256
from agent_gateway.approval_store import (
  TERMINAL_STATES,
  ApprovalExecutableBindingError,
  _restore_executable_result,
)
from agent_gateway.tool_dispatch_declarations import canonical_dispatch_tool_name
from agent_gateway.money_confirmation import require_recorded_trade
from agent_gateway.tool_policy_registry import PreparedToolCall
from agent_gateway.tool_redaction import (
  PLANNED_CHANGE_KEY,
  PLANNED_CHANGE_TRUSTED_KEY,
  dispatcher_only_keys_in,
  get_audit_hmac_secret,
  redact_tool_input,
)
from agent_gateway.admission import root_context
from agent_gateway.run_settings import RunSettingsError
from agent_gateway.single_user_policy import (
  ApprovalSettings,
  ApprovalSettingsPinError,
  approval_requires_human,
  resolve_approval_class,
  resolve_approval_constraint,
)
from agent_gateway.agent_session_log import AgentSessionLog
from agent_gateway.agent_session_log_records import AgentSessionRef, resolve_agent_session_id
from hank_model_transport.openai_history_fence import scope_provider_session_id


log = logging.getLogger("agent_gateway.autonomous_approval_delivery")


class _EnsureAutonomousApprovalDeliveryAudited(Protocol):
  async def __call__(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
  ) -> dict[str, Any]: ...


class _AutonomousApprovalDeliveryTransaction(Protocol):
  def __call__(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
    approved: bool,
  ) -> AbstractContextManager[None]: ...


class _RecordAutonomousApprovalDeliveryFailure(Protocol):
  async def __call__(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
    error: str,
  ) -> dict[str, Any]: ...


def autonomous_run_accepts_approval_decisions(
  record: AutonomousTask,
) -> bool:
  if record.state not in {"running", "approval_pending", "remediating", "awaiting_approval", "continued"}:
    return False
  return bool(task_approval_continuations(record)) or (
    record.proc is None or record.proc.returncode is None
  )


def autonomous_decision_unavailable(
  record: AutonomousTask,
) -> str | None:
  if not autonomous_run_accepts_approval_decisions(record):
    return "Autonomous run is not running"
  if task_approval_continuations(record):
    return None
  if type(getattr(
    record,
    "approval_channel",
    None,
  )) is not AutonomousApprovalChannelParent:
    return "Autonomous approval channel unavailable"
  return None


@dataclass(frozen=True, slots=True)
class EndedRunVoteAnswer:
  """A door's whole answer to a vote on an ask whose run is not taking decisions."""

  status_code: int
  body: dict[str, Any]


async def answer_vote_on_ask_of_ended_run(
  *,
  registry: AutonomousRegistry | None,
  store: Any,
  request_record: ApprovalRequest,
  approved: bool,
) -> EndedRunVoteAnswer | None:
  """What a door answers to a vote on a pending ask whose run is not running.

  The registry's ended-run close is the one writer of an ended run's ask, so a
  door asks it to run before it records anything. None: the ask is no
  autonomous run's of this registry, or its run takes decisions (a run parked
  on its ask included), and the door goes on as it always did. Otherwise the
  door records no vote: it answers the denial the close stored, 503 when the
  close could not store one, 409 when the run has not ended either.
  """
  if registry is None or request_record.state != "pending_user" or request_record.run_id is None:
    return None
  run = registry.run_for_owner(request_record.run_id, request_record.user_id)
  if run is None:
    declined = registry.declined_run_for_owner(request_record.run_id, request_record.user_id)
    if declined is not None:
      if approved:
        return EndedRunVoteAnswer(409, {
          "error": (
            f"Autonomous run {declined.control_run_id} could not be read and "
            "cannot accept an approving vote"
          ),
          "code": "run_unreadable",
          "run_id": declined.control_run_id,
          "reason": declined.reason,
        })
      return None
    return None
  if autonomous_run_accepts_approval_decisions(run):
    return None
  if store is None:
    return EndedRunVoteAnswer(503, {
      "error": "approval store unavailable",
      "approval_id": request_record.approval_id,
      "run_id": run.control_run_id,
    })
  if not await registry.close_pending_approvals_of_ended_run(
    run.control_run_id, request_record.user_id, approval_store=store,
  ):
    return EndedRunVoteAnswer(409, {"error": autonomous_decision_unavailable(run)})
  settled = await store.get(request_record.approval_id)
  if settled is None or settled.state not in TERMINAL_STATES:
    return EndedRunVoteAnswer(503, {
      "error": "Autonomous run ended and its pending approval could not be closed",
      "approval_id": request_record.approval_id,
      "run_id": run.control_run_id,
    })
  return EndedRunVoteAnswer(200, _approval_replay_result(settled, approved=approved))


def autonomous_approval_delivery_context(
  record: AutonomousTask,
  *,
  tool_call_id: str,
  nonce: str,
) -> dict[str, str]:
  return {
    "task_id": record.task_id,
    "control_run_id": record.control_run_id,
    "session_id": record.session_id,
    "channel_id": record.channel_id,
    "tool_call_id": tool_call_id,
    "nonce": nonce,
  }


def autonomous_approval_authoritative_identity(
  record: AutonomousTask,
  *,
  approval_id: str,
  tool_call_id: str,
) -> dict[str, str | None]:
  owner_user_id = str(record.owner_user_id or "").strip()
  if not owner_user_id:
    raise ValueError("autonomous run owner_user_id is required")
  return {
    "approval_id": approval_id,
    "tool_call_id": tool_call_id,
    "user_id": owner_user_id,
    "request_id": record.control_run_id,
    "run_id": record.control_run_id,
    "session_id": record.session_id,
    "channel": autonomous_child_channel(record),
  }

@dataclass(frozen=True, slots=True, repr=False)
class DelegatedAutonomousExecutableCapture:
  """Original operands correlated once against the authenticated child launch."""

  approval_id: str
  tool_call_id: str
  nonce: str
  tool_name: str
  job_id: str
  owner_job_id: str
  tenant_storage_id: str
  credential_generation_ref: str | None
  prepared_call: PreparedToolCall
  dispatch_context: Mapping[str, object]
  session_log_path: str | None = None
  pack_cursor: Mapping[str, Any] | None = None


def admit_delegated_executable_capture(
  record: AutonomousTask,
  payload: dict[str, Any],
) -> DelegatedAutonomousExecutableCapture:
  """Read child identity from the verified launch, never from private operands."""

  broker = record.claim_broker
  channel = record.approval_channel
  if (
    type(broker) is not AutonomousClaimBroker
    or type(channel) is not AutonomousApprovalChannelParent
  ):
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  envelope = broker.envelope
  expected_channel = AutonomousApprovalChannelAuthority(
    launch_nonce=envelope.nonce,
    task_id=envelope.task_id,
    control_run_id=envelope.control_run_id,
    session_id=envelope.session_authority.ordinary_authority.session_id,
    channel_id=envelope.channel_id,
  )
  if (
    channel.authority != expected_channel
    or envelope.task_id != record.task_id
    or envelope.control_run_id != record.control_run_id
    or envelope.channel_id != record.channel_id
    or envelope.owner_user_id != record.owner_user_id
    or record.event_channel is None
    or record.event_channel.channel_id != envelope.channel_id
  ):
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  run_job_id = envelope.run_job_id
  if envelope.admitted is not None:
    tenant = envelope.admitted[0].tenant
  else:
    context = root_context(
      envelope.session_authority.to_gateway_session(),
      withheld_tools=frozenset(),
      research_file_id=envelope.workload.research_file_id,
      selection_provenance=envelope.selection_provenance,
    )
    tenant = context.tenant
  credential_generation_ref = payload.get("credential_generation_ref")
  payload_job_id = payload.get("job_id")
  payload_owner_job_id = (
    payload["owner_job_id"]
    if "owner_job_id" in payload
    else payload_job_id
  )
  if (
    tenant is None
    or run_job_id is None
    or type(payload_job_id) is not str
    or not payload_job_id
    or payload_owner_job_id != run_job_id
    or payload.get("tenant_storage_id") != tenant.storage_id
    or tenant.storage_id != envelope.owner_user_id
    or (
      credential_generation_ref is not None
      and type(credential_generation_ref) is not str
    )
    or any(
      type(payload.get(key)) is not str or not payload[key]
      for key in ("approval_id", "tool_call_id", "nonce", "tool_name")
    )
  ):
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  try:
    prepared_call = PreparedToolCall(
      prepared_input=payload["prepared_input"],
      exact_backend=payload["exact_backend"],
    )
    dispatch_context = PreparedToolCall(
      prepared_input=payload["dispatch_context"],
    ).prepared_input
  except (KeyError, TypeError, ValueError):
    raise ApprovalExecutableBindingError("operand_mismatch") from None
  if dispatcher_only_keys_in(prepared_call.materialize_input()):
    raise ApprovalExecutableBindingError("operand_mismatch")
  session_log_path = payload.get("session_log_path")
  if session_log_path is not None:
    authority = envelope.workload.session_log_authority
    if authority is None:
      raise ApprovalExecutableBindingError("call_identity_mismatch")
    if authority.layout == "v2":
      expected_path = authority.active_path
    else:
      agent_id = scope_provider_session_id(
        envelope.workload.profile,
        provider=envelope.bind.provider,
        durable=True,
        openai_epoch=authority.provider_session_epoch,
      )
      expected_path = str(AgentSessionLog.path_for_session(
        authority.base_path,
        AgentSessionRef(
          user_id=tenant.storage_id,
          agent_id=agent_id,
          agent_session_id=resolve_agent_session_id(tenant.storage_id, agent_id),
        ),
      ))
    if session_log_path != expected_path:
      raise ApprovalExecutableBindingError("call_identity_mismatch")
  return DelegatedAutonomousExecutableCapture(
    approval_id=payload["approval_id"],
    tool_call_id=payload["tool_call_id"],
    nonce=payload["nonce"],
    tool_name=payload["tool_name"],
    job_id=payload_job_id,
    owner_job_id=run_job_id,
    tenant_storage_id=tenant.storage_id,
    credential_generation_ref=credential_generation_ref,
    prepared_call=prepared_call,
    dispatch_context=dispatch_context,
    session_log_path=session_log_path,
    pack_cursor=payload.get("pack_cursor"),
  )



async def create_delegated_autonomous_approval(
  *,
  store: Any,
  policy: Any | None,
  record: AutonomousTask,
  event: dict[str, Any],
  private_executable_capture: DelegatedAutonomousExecutableCapture | None = None,
) -> Any:
  """Record the durable row for a request a delegated child authored.

  The child owns no ledger, so this is the only writer of its approval request.
  Every identity field is stamped from the run record before the row exists: a
  child cannot name another run, another session or another user's approval.
  """

  if not isinstance(event, dict):
    raise RuntimeError("autonomous approval request event is invalid")
  approval_id = str(event.get("approval_id") or "").strip()
  tool_call_id = str(event.get("tool_call_id") or "").strip()
  nonce = str(event.get("nonce") or "").strip()
  if not approval_id or not isinstance(event.get("tool_call_id"), str) or not nonce:
    raise RuntimeError(
      "autonomous approval request event is missing its identity"
    )
  try:
    request = approval_request_from_projection(event.get("durable_request"))
  except (TypeError, ValueError) as exc:
    raise RuntimeError(
      "autonomous approval request projection is invalid"
    ) from exc
  if (
    request.approval_id != approval_id
    or request.tool_call_id != tool_call_id
  ):
    raise RuntimeError(
      "autonomous approval request projection disagrees with its event"
    )
  if private_executable_capture is not None and (
    private_executable_capture.approval_id != approval_id
    or private_executable_capture.tool_call_id != tool_call_id
    or private_executable_capture.nonce != nonce
    or private_executable_capture.tool_name != request.tool_name
    or event.get("tool_name") != request.tool_name
  ):
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  # A money call's act is the parent's own declaration for the canonical tool, never
  # the child's claim: a request whose act differs, or a money call that carries no
  # record, is refused before any row exists.
  require_recorded_trade(
    canonical_dispatch_tool_name(request.tool_name),
    request.trade_act,
    request.trade_instructions,
  )
  authoritative_identity = autonomous_approval_authoritative_identity(
    record,
    approval_id=approval_id,
    tool_call_id=tool_call_id,
  )
  broker = record.claim_broker
  if type(broker) is not AutonomousClaimBroker:
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  # The parent's own registration identifies the tool by the policy name the
  # request's name unwraps to, as the code-execution bridge does for its ledger.
  approval_constraint = resolve_approval_constraint(
    request.tool_name,
    policy_tool_name=canonical_dispatch_tool_name(request.tool_name),
  )
  reuse_mode, reuse_key = approval_reuse_fields(approval_constraint, "legacy", None)
  # Never trust a child-projected `planned_change` or `planned_change_trusted`
  # flag across the containment boundary: derive redacted tool arguments from
  # the parent-owned admitted capture when present, and strip child-projected
  # planned-change keys otherwise.
  if private_executable_capture is not None:
    parent_args_redacted = redact_tool_input(
      request.tool_name,
      private_executable_capture.prepared_call.materialize_input(),
      deployment_secret=get_audit_hmac_secret(),
    )
  else:
    parent_args_redacted = {
      key: value
      for key, value in request.tool_args_redacted.items()
      if key not in (PLANNED_CHANGE_KEY, PLANNED_CHANGE_TRUSTED_KEY)
    }
  requested_at = utc_now()
  request = replace(
    request,
    **authoritative_identity,
    tool_args_redacted=parent_args_redacted,
    state="pending_user",
    authorization_mode="HUMAN",
    cache_reference=None,
    grant_reference=None,
    requested_at=requested_at,
    expires_at=None,
    decided_at=None,
    decider_id=None,
    decider_role=None,
    decision=None,
    decision_reason=None,
    state_version=0,
    # The child projects these, and before this they were written into the parent's
    # ledger verbatim. They are not descriptive: approvals.py mints a durable
    # PersistentGrant carrying `args_predicate` when the constraint permits reuse, so a
    # child could name the predicate its own future writes would be pre-approved under.
    # The parent neutralises every reuse/grant field; a delegated approval is decided
    # once, for one write, and grants nothing forward.
    approval_reuse_mode=reuse_mode,
    approval_reuse_key=reuse_key,
    persistent_grant_scope=None,
    args_predicate=None,
    # The child must not choose whether its own write needs a frozen-owner approval.
    # The parent reads the constraint from its own registration of the tool, and for
    # an owner-only tool names the run's owner from its own record; what the child
    # projected is never adopted.
    approval_constraint=approval_constraint,
    required_owner_user_id=(
      authoritative_identity["user_id"]
      if approval_constraint == "fresh_human_owner"
      else None
    ),
    policy_id=str(
      getattr(policy, "policy_id", None) or request.policy_id
    ),
    policy_version=str(
      getattr(policy, "policy_version", None) or request.policy_version
    ),
  )
  # Found by the child's own approval id within its run's identity, never by
  # the provider's tool call id; the binding goes only to that row in one transaction.
  admit_delegated: Any = getattr(store, "admit_delegated_ask", None)
  if admit_delegated is not None:
    binding_dict = (
      {
        "job_id": private_executable_capture.job_id,
        "tool_call_id": private_executable_capture.tool_call_id,
        "nonce": private_executable_capture.nonce,
        "tenant_storage_id": private_executable_capture.tenant_storage_id,
        "tool_name": private_executable_capture.tool_name,
        "prepared_call": private_executable_capture.prepared_call,
        "dispatch_context": private_executable_capture.dispatch_context,
        "credential_generation_ref": private_executable_capture.credential_generation_ref,
      }
      if private_executable_capture is not None
      else None
    )
    admitted_del = await admit_delegated(request, binding=binding_dict)
    if admitted_del.status == "refused" or admitted_del.request is None:
      raise RuntimeError(f"delegated approval admission refused: {admitted_del.refusal_code}")
    stored = admitted_del.request
  else:
    stored, _created = await store.create_or_get_by_approval_id(request)
    if private_executable_capture is not None:
      await store.record_executable_binding(
        approval_id=stored.approval_id,
        job_id=private_executable_capture.job_id,
        tool_call_id=private_executable_capture.tool_call_id,
        nonce=private_executable_capture.nonce,
        tenant_storage_id=private_executable_capture.tenant_storage_id,
        tool_name=private_executable_capture.tool_name,
        prepared_call=private_executable_capture.prepared_call,
        dispatch_context=private_executable_capture.dispatch_context,
        credential_generation_ref=private_executable_capture.credential_generation_ref,
      )
  if private_executable_capture is not None:
    if private_executable_capture.session_log_path is not None:
      continuation_entry = {
        "approval_id": stored.approval_id,
        "job_id": private_executable_capture.job_id,
        "owner_job_id": private_executable_capture.owner_job_id,
        "tool_call_id": private_executable_capture.tool_call_id,
        "nonce": private_executable_capture.nonce,
        "tenant_storage_id": private_executable_capture.tenant_storage_id,
        "session_log_path": private_executable_capture.session_log_path,
        "pack_cursor": (
          dict(private_executable_capture.pack_cursor)
          if private_executable_capture.pack_cursor is not None else None
        ),
      }
      if callable(getattr(record, "put_approval_continuation", None)):
        record.put_approval_continuation(continuation_entry)
      else:
        record.approval_continuation = continuation_entry
  return stored


_OWNER_SETTLED_CUSTODY_FIELDS = frozenset({
  "approval_id", "tool_call_id", "nonce", "tool_name", "request",
  "prepared_payload",
})
# The one tool whose settled plan carries prepared bytes the parent records, and
# the constraint the parent gives it; neither is the child's to choose.
_OWNER_SETTLED_TOOL = "apply_patch_ops"
_OWNER_SETTLED_CONSTRAINT = "standard"


async def settle_owner_prepared_authorization(
  *,
  registry: AutonomousRegistry,
  store: Any,
  policy: Any | None,
  record: AutonomousTask,
  custody: Any,
  app_state: Any = None,
) -> ChildContinueOutcome | None:
  """Record a child's settled prepared authorization and deliver its decision.

  A detached child owns no ledger, yet the apply of its registered raw-patch
  plan runs here and resolves the call's reference to an approval row and the
  prepared bytes written beside it. The child sends both on its private lane
  with no operator-visible request. The parent stamps every identity field from
  the run record, refuses a class that holds for a human, writes the row with
  its bytes, settles it under the owner whose launch the run carries
  (``OWNER_CONTROL_PLANE``) and delivers the decision through the same durable
  outbox a human decision uses, so the child applies only once its row exists.
  The apply route remains the one owner that binds these bytes to the row's
  plan identity.
  """

  if store is None:
    raise RuntimeError(
      "owner-settled approval custody requires the parent's approval store"
    )
  if type(custody) is not dict or set(custody) != _OWNER_SETTLED_CUSTODY_FIELDS:
    raise RuntimeError("owner-settled approval custody frame is invalid")
  approval_id = str(custody["approval_id"] or "").strip()
  tool_call_id = str(custody["tool_call_id"] or "").strip()
  nonce = str(custody["nonce"] or "").strip()
  if not approval_id or not isinstance(custody["tool_call_id"], str) or not nonce:
    raise RuntimeError("owner-settled approval custody is missing its identity")
  try:
    prepared_payload = base64.b64decode(
      custody["prepared_payload"], validate=True,
    )
    request = approval_request_from_projection(custody["request"])
  except (TypeError, ValueError) as exc:
    raise RuntimeError("owner-settled approval custody is invalid") from exc
  if (
    not prepared_payload
    or request.approval_id != approval_id
    or request.tool_call_id != tool_call_id
    or request.tool_name != custody["tool_name"]
  ):
    raise RuntimeError(
      "owner-settled approval custody disagrees with its request"
    )
  if request.tool_name != _OWNER_SETTLED_TOOL:
    raise RuntimeError(
      f"owner-settled custody is registered for {_OWNER_SETTLED_TOOL} only, "
      f"not {request.tool_name!r}"
    )
  # Class, constraint and the human hold come from this process's catalog and
  # the run's launch-pinned approval settings (never the live operator file, a
  # flip of which must not change a run already launched); the child's claimed
  # class and constraint are only checked against them, never adopted.
  tool_class = resolve_approval_class(_OWNER_SETTLED_TOOL)
  if not tool_class:
    raise RuntimeError(
      f"the parent's catalog resolves no approval class for {_OWNER_SETTLED_TOOL}"
    )
  if tool_class in MONEY_BOUNDARY_TOOL_CLASSES:
    raise RuntimeError(
      "a request in the money boundary is held for a human, never settled "
      "under the launch authority"
    )
  if (
    request.tool_class != tool_class
    or request.approval_constraint != _OWNER_SETTLED_CONSTRAINT
  ):
    raise RuntimeError(
      "owner-settled approval custody disagrees with the parent's catalog "
      "class or constraint"
    )
  if record.launch_approval_settings is None:
    raise ApprovalSettingsPinError(
      f"Run {record.control_run_id} carries no launch approval settings"
    )
  try:
    launch_settings = ApprovalSettings.from_record(record.launch_approval_settings)
  except RunSettingsError as exc:
    raise ApprovalSettingsPinError(
      f"Run {record.control_run_id} carries invalid launch approval settings ({exc})"
    ) from exc
  if approval_requires_human(tool_class, _OWNER_SETTLED_CONSTRAINT, launch_settings):
    raise RuntimeError(
      "the run's launch approval settings hold this write for a human; it is "
      "not settled under the launch authority"
    )
  if request.identity_source != "reviewed_change_binding" or not all((
    request.change_set_id,
    request.change_hash,
    request.base_vector_hash,
    request.reviewed_change_binding_digest,
    request.execution_semantics_digest,
  )):
    raise RuntimeError(
      "owner-settled approval custody carries no reviewed-change identity"
    )
  authoritative_identity = autonomous_approval_authoritative_identity(
    record,
    approval_id=approval_id,
    tool_call_id=tool_call_id,
  )
  broker = record.claim_broker
  if type(broker) is not AutonomousClaimBroker:
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  owner_user_id = str(record.owner_user_id or "").strip()
  reuse_mode, reuse_key = approval_reuse_fields(
    _OWNER_SETTLED_CONSTRAINT, "legacy", None,
  )
  requested_at = utc_now()
  request = replace(
    request,
    **authoritative_identity,
    state="pending_user",
    authorization_mode="OWNER_CONTROL_PLANE",
    cache_reference=None,
    grant_reference=None,
    requested_at=requested_at,
    expires_at=None,
    decided_at=None,
    decider_id=None,
    decider_role=None,
    decider_caller_kind=None,
    decision=None,
    decision_reason=None,
    state_version=0,
    # Settled once, for one write; nothing carries forward as a grant.
    approval_reuse_mode=reuse_mode,
    approval_reuse_key=reuse_key,
    persistent_grant_scope=None,
    args_predicate=None,
    approval_constraint=_OWNER_SETTLED_CONSTRAINT,
    required_owner_user_id=None,
    policy_id=str(getattr(policy, "policy_id", None) or request.policy_id),
    policy_version=str(
      getattr(policy, "policy_version", None) or request.policy_version
    ),
  )
  vote = ApprovalVote(
    vote_id=uuid.uuid4().hex,
    approval_id=approval_id,
    decider_id=owner_user_id,
    decider_role=str(record.role or "") or None,
    # The user's launch setting takes effect; no person is casting this vote.
    caller_kind=None,
    decision="approved",
    decision_reason="settled under the authority that signed the run's launch",
    decided_at=requested_at,
  )
  # The decision route takes this lock before it reads a request, so no one
  # can vote on the row between its creation and its settlement.
  delivery_ctx = autonomous_approval_delivery_context(
    record, tool_call_id=tool_call_id, nonce=nonce,
  )
  admit_settled: Any = getattr(store, "admit_owner_settled", None)
  async with record.approval_decision_lock:
    if admit_settled is not None:
      settled_out = await admit_settled(
        request, vote=vote, delivery=delivery_ctx, prepared_payload=prepared_payload,
      )
      if settled_out.status == "refused":
        raise RuntimeError(f"owner-settled admission refused: {settled_out.refusal_code}")
    else:
      await store.create_raw_patch_authorization(
        request, prepared_payload=prepared_payload,
      )
      await store.record_vote_with_autonomous_delivery(
        approval_id,
        vote,
        delivery=delivery_ctx,
      )
  delivery = await store.get_autonomous_approval_delivery(
    approval_id, tool_call_id=tool_call_id, nonce=nonce,
  )
  settled = await store.get(approval_id)
  if delivery is None or settled is None:
    raise RuntimeError(
      "owner-settled approval delivery outbox commit unavailable"
    )
  return await deliver_autonomous_approval_outbox(
    registry=registry,
    store=store,
    record=record,
    request_record=settled,
    delivery=delivery,
    approval_id=approval_id,
    tool_call_id=tool_call_id,
    nonce=nonce,
    approved=True,
    user_id=owner_user_id,
    channel=record.channel,
    app_state=app_state,
  )


@dataclass(frozen=True, slots=True, repr=False)
class DecidedApprovalContinuation:
  """A decided call signed for its successor, and the claim it names.

  ``signed`` goes into the successor's launch envelope and carries only the
  claim's digest. ``claim_token`` is the bearer itself: it stays in the
  parent's memory and reaches the child on its credential pipe alone.
  """

  signed: dict[str, Any]
  claim_token: str | None


def decided_approval_continuation(
  *,
  parked: Mapping[str, Any],
  binding: Any,
  decision: Any,
) -> DecidedApprovalContinuation | ContinueStatus:
  """Sign the decided original call into the successor's launch, or say why not.

  The parent alone reads the ledger. An approval carries the claim token its
  successor's launch will commit, but nothing is claimed here: the claim is
  the call's one execution attempt, and it is committed by
  ``claim_continued_executable_attempt`` only once the successor can run. The
  signed continuation holds the token's digest, never the token, so the launch
  envelope file on disk names which claim the child may use and carries none.
  """

  claim_token: str | None = None
  if decision.state in {"denied", "auto_denied", "expired"}:
    verdict = "denied"
  elif approval_is_executable(decision):
    verdict = "approved"
    claim_token = os.urandom(16).hex()
  else:
    return "not_restorable"
  if "owner_job_id" in parked:
    raw_owner_job_id = parked["owner_job_id"]
    if (
      type(raw_owner_job_id) is not str
      or not raw_owner_job_id
      or raw_owner_job_id != raw_owner_job_id.strip()
    ):
      return "not_restorable"
    owner_job_id = raw_owner_job_id
  else:
    owner_job_id = binding.job_id
  return DecidedApprovalContinuation(
    signed={
      "approval_id": binding.approval_id,
      "job_id": binding.job_id,
      "owner_job_id": owner_job_id,
      "tool_call_id": binding.tool_call_id,
      "nonce": binding.nonce,
      "tenant_storage_id": binding.tenant_storage_id,
      "tool_name": binding.tool_name,
      "decision": verdict,
      "decision_reason": decision.decision_reason,
      "decision_request": approval_request_projection(decision),
      "decision_state_version": decision.state_version,
      "claim_token_sha256": (
        claim_token_sha256(claim_token) if claim_token is not None else None
      ),
      "prepared_input": PreparedToolCall(
        prepared_input=binding.prepared_input,
        exact_backend=binding.exact_backend,
      ).materialize_input(),
      "exact_backend": binding.exact_backend,
      "dispatch_context": PreparedToolCall(
        prepared_input=binding.dispatch_context,
      ).materialize_input(),
      "credential_generation_ref": binding.credential_generation_ref,
      "operand_digest": binding.operand_digest,
      "session_log_path": parked["session_log_path"],
      "pack_cursor": parked["pack_cursor"],
    },
    claim_token=claim_token,
  )


async def claim_continued_executable_attempt(
  *,
  store: Any,
  continuation: Mapping[str, Any],
  claim_token: str | None,
) -> None:
  """Commit the approved call's one execution attempt for its successor.

  The caller is the launch's final consumer frontier: the successor exists but
  holds no credential yet, so it cannot run the call until this returns. Any
  failure before this point leaves the ledger unclaimed and the decision
  redeliverable; a committed claim with no recorded result reads back as
  ``execution_outcome_unknown`` and is never released.
  """

  if continuation["decision"] != "approved":
    return
  if (
    type(claim_token) is not str
    or claim_token_sha256(claim_token) != continuation["claim_token_sha256"]
  ):
    raise ApprovalExecutableBindingError("claim_token_mismatch")
  binding, _decision = await store._read_executable_binding_for_executor(
    approval_id=continuation["approval_id"],
    job_id=continuation["job_id"],
    tool_call_id=continuation["tool_call_id"],
    nonce=continuation["nonce"],
    tenant_storage_id=continuation["tenant_storage_id"],
  )
  completed = await store._claim_executable_binding_for_executor(
    binding=binding,
    decision_state_version=continuation["decision_state_version"],
    claim_token=claim_token,
  )
  if completed is not None:
    raise ApprovalExecutableBindingError("execution_outcome_unknown")


async def record_continued_executable_result(
  *,
  store: Any,
  record: AutonomousTask,
  completed: Any,
) -> None:
  """Record the exact result a successor returned for its parent-claimed call.

  Identity comes from this run's signed launch, never from the child's frame.
  """

  launch = record.launch_approval_continuation
  claim_token = record.launch_approval_claim_token
  if (
    store is None
    or launch is None
    or claim_token is None
    or launch.get("decision") != "approved"
    or type(completed) is not dict
    or any(
      completed.get(key) != launch[key]
      for key in ("approval_id", "job_id", "tool_call_id", "nonce")
    )
  ):
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  result_json = completed.get("result_json")
  try:
    if type(result_json) is not str:
      raise ValueError("completed executable result is not JSON text")
    outcome, error = json.loads(result_json)
    tool_result = (_restore_executable_result(outcome), error)
  except (TypeError, ValueError, ApprovalExecutableBindingError):
    raise ApprovalExecutableBindingError("result_mismatch") from None
  binding, _decision = await store._read_executable_binding_for_executor(
    approval_id=launch["approval_id"],
    job_id=launch["job_id"],
    tool_call_id=launch["tool_call_id"],
    nonce=launch["nonce"],
    tenant_storage_id=launch["tenant_storage_id"],
  )
  await store._complete_executable_binding_for_executor(
    binding=binding,
    decision_state_version=launch["decision_state_version"],
    claim_token=claim_token,
    tool_result=tool_result,
  )



def require_matching_autonomous_delivery(
  record: AutonomousTask,
  delivery: Mapping[str, Any],
  request_record: Any,
  *,
  approval_id: str,
  tool_call_id: str,
  nonce: str,
  approved: bool,
) -> None:
  """Refuse an outbox row whose identity diverges from the durable request.

  Delivering such a row would hand one request's or run's decision to another
  run, so a mismatch is treated as corruption, never delivered.
  """
  from .approvals import _channel_matches

  expected_delivery = {
    "approval_id": approval_id,
    "tool_call_id": tool_call_id,
    "nonce": nonce,
    "task_id": record.task_id,
    "control_run_id": record.control_run_id,
    "session_id": record.session_id,
    "channel_id": record.channel_id,
    "allow_tool_type": False,
  }
  if any(
    delivery.get(field_name) != expected
    for field_name, expected in expected_delivery.items()
  ):
    raise RuntimeError(
      "Autonomous approval delivery outbox identity mismatch"
    )
  if delivery.get("approved") != approved:
    raise ValueError(
      "Approval decision conflicts with the durable autonomous decision"
    )
  expected_request = {
    **autonomous_approval_authoritative_identity(
      record,
      approval_id=approval_id,
      tool_call_id=tool_call_id,
    ),
    "decider_id": str(record.owner_user_id or "").strip(),
  }
  if any(
    (
      not _channel_matches(expected, getattr(request_record, field_name, None))
      if field_name == "channel"
      else getattr(request_record, field_name, None) != expected
    )
    for field_name, expected in expected_request.items()
  ):
    raise RuntimeError(
      "Autonomous approval durable identity mismatch"
    )
  expected_state = "approved" if approved else "denied"
  if getattr(request_record, "state", None) != expected_state:
    raise RuntimeError(
      "Autonomous approval delivery disagrees with durable state"
    )


async def fail_quarantined_autonomous_approval_owner(
  registry: AutonomousRegistry,
  *,
  task_id: Any,
  failure: Exception,
) -> None:
  """Fail the owner run of a quarantined delivery so it never waits on a decision that cannot arrive."""

  fail_owner = getattr(
    registry,
    "fail_autonomous_approval_delivery",
    None,
  )
  if not callable(fail_owner):
    log.error(
      "Autonomous approval quarantine could not fail its owner run"
    )
    return
  outcome = fail_owner(
    task_id,
    error=f"{type(failure).__name__}: {failure}",
  )
  if inspect.isawaitable(outcome):
    await outcome


async def deliver_autonomous_approval_outbox(
  *,
  registry: AutonomousRegistry,
  store: Any,
  record: AutonomousTask,
  request_record: Any,
  delivery: Mapping[str, Any],
  approval_id: str,
  tool_call_id: str,
  nonce: str,
  approved: bool,
  user_id: str,
  channel: str | None,
  app_state: Any = None,
) -> ChildContinueOutcome | None:
  """Keep an approved child's inbox and outbox parked until authority is live."""
  require_matching_autonomous_delivery(
    record,
    delivery,
    request_record,
    approval_id=approval_id,
    tool_call_id=tool_call_id,
    nonce=nonce,
    approved=approved,
  )
  delivery_state = delivery.get("state")
  if delivery_state in {"published", "acknowledged"}:
    return
  if delivery_state != "pending":
    raise RuntimeError(
      "Autonomous approval delivery outbox state is invalid"
    )
  ensure_audited: _EnsureAutonomousApprovalDeliveryAudited | None = getattr(
    store,
    "ensure_autonomous_approval_delivery_audited",
    None,
  )
  if not callable(ensure_audited):
    raise RuntimeError(
      "Autonomous approval delivery audit gate unavailable"
    )
  delivery = await ensure_audited(
    approval_id,
    tool_call_id=tool_call_id,
    nonce=nonce,
  )
  require_matching_autonomous_delivery(
    record,
    delivery,
    request_record,
    approval_id=approval_id,
    tool_call_id=tool_call_id,
    nonce=nonce,
    approved=approved,
  )
  if delivery.get("audit_state") != "ready":
    raise RuntimeError(
      "Autonomous approval delivery audit receipt is not ready"
    )
  if delivery.get("state") != "pending":
    if delivery.get("state") in {"published", "acknowledged"}:
      return
    raise RuntimeError(
      "Autonomous approval delivery outbox state is invalid"
    )
  unavailable = autonomous_decision_unavailable(record)
  if unavailable is not None:
    raise RuntimeError(unavailable)
  append_transaction: _AutonomousApprovalDeliveryTransaction | None = getattr(
    store,
    "autonomous_approval_delivery_append_transaction",
    None,
  )
  if not callable(append_transaction):
    raise RuntimeError(
      "Autonomous approval cancellation fence unavailable"
    )
  duplicate_transaction: _AutonomousApprovalDeliveryTransaction | None = getattr(
    store,
    "autonomous_approval_delivery_duplicate_transaction",
    None,
  )
  if not callable(duplicate_transaction):
    raise RuntimeError(
      "Autonomous approval duplicate recovery unavailable"
    )

  async def publish_to_child_inbox() -> ChildContinueOutcome | None:
    if approval_id in task_approval_continuations(record):
      continued = await ApprovalContinuationOwner(
        autonomous_driver=registry.continue_approval,
      ).continue_autonomous(
        approval_id=approval_id, tenant_storage_id=user_id,
      )
      if continued is not None and continued.status == "commercial_reauthorization_refused":
        return continued
      if continued is not None and continued.status == "successor_running":
        raise RuntimeError("Autonomous approval successor is still running")
      if continued is None or continued.status not in {"delivered", "already_delivered"}:
        raise RuntimeError("Autonomous approval continuation is not restorable")
      with append_transaction(
        approval_id, tool_call_id=tool_call_id, nonce=nonce, approved=approved,
      ):
        pass
      return continued
    effective_app_state = app_state if app_state is not None else registry.app_state
    verifier = getattr(effective_app_state, "commercial_resume_verifier", None)
    if approved and verifier is not None:
      _verified_ws, refusal = await verifier(
        autonomous_run_id=record.control_run_id,
        owner_runner_id=record.task_id,
        expected_billing_mode=record.commercial_billing_mode,
        job_id=str(record.job_id) if record.job_id is not None else record.session_id,
        approval_id=approval_id,
      )
      if refusal is not None:
        return ChildContinueOutcome(
          "commercial_reauthorization_refused",
          str(record.job_id) if record.job_id is not None else record.session_id,
          tool_call_id,
          refusal=refusal,
        )
    await registry.send_approval_decision(
      record.control_run_id,
      user_id=user_id,
      channel=channel,
      approval_id=approval_id,
      tool_call_id=tool_call_id,
      nonce=nonce,
      approved=approved,
      decided_at_ns=int(delivery["decided_at_ns"]),
      delivery_sequence=int(delivery["delivery_sequence"]),
      publication_transaction=lambda: append_transaction(
        approval_id,
        tool_call_id=tool_call_id,
        nonce=nonce,
        approved=approved,
      ),
      sent_reconciliation=lambda: duplicate_transaction(
        approval_id,
        tool_call_id=tool_call_id,
        nonce=nonce,
        approved=approved,
      ),
    )
    return None

  try:
    outcome = await publish_to_child_inbox()
    if outcome is not None and outcome.status == "commercial_reauthorization_refused":
      refusal = outcome.refusal
      if refusal is not None:
        await store.record_continuation_refusal(
          approval_id=approval_id, reason_code=refusal.reason_code, message=refusal.message,
          resolvable_by_retry=(refusal.next_call or {}).get("action") == "retry_approve",
        )
    return outcome
  except BaseException as exc:
    record_failure: _RecordAutonomousApprovalDeliveryFailure | None = getattr(
      store,
      "record_autonomous_approval_delivery_failure",
      None,
    )
    if callable(record_failure) and isinstance(exc, Exception):
      await record_failure(
        approval_id,
        tool_call_id=tool_call_id,
        nonce=nonce,
        error=f"{type(exc).__name__}: {exc}",
      )
    raise


__all__ = [
  "EndedRunVoteAnswer",
  "answer_vote_on_ask_of_ended_run",
  "autonomous_approval_authoritative_identity",
  "create_delegated_autonomous_approval",
  "fail_quarantined_autonomous_approval_owner",
  "autonomous_approval_delivery_context",
  "autonomous_decision_unavailable",
  "autonomous_run_accepts_approval_decisions",
  "DecidedApprovalContinuation",
  "claim_continued_executable_attempt",
  "decided_approval_continuation",
  "deliver_autonomous_approval_outbox",
  "record_continued_executable_result",
  "require_matching_autonomous_delivery",
  "settle_owner_prepared_authorization",
]
