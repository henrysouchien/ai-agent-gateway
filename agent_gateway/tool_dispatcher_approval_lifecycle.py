from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
import logging
import os
import time
from datetime import datetime, timedelta
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal, Mapping, Protocol, TYPE_CHECKING

from .approval_policy import (
  ApprovalConstraint,
  ApprovalReuseMode,
  ApprovalState,
  ApprovalDecision as PolicyApprovalDecision,
  ApprovalRequest as PolicyApprovalRequest,
  RunContext,
  TradeRecord,
  apply_decision_to_request,
  approval_constraint_permits_grant_or_reuse,
  approval_is_executable,
  approval_reuse_fields,
  approval_reuse_scope_authorized,
  approval_request_projection,
  build_approval_request,
  call_policy_safely,
  constrain_approval_decision,
  utc_now,
)
from .approval_enrichment import enrich_trade_approval_args
from .approval_route import (
  ApprovalRoute,
  ParentDelegatedApprovalRoute,
  route_ledger,
)
from .batch_approval_projection import (
  BatchApprovalAdmissionStore,
  abort_unpublished_batch_approval_admission,
  acquire_batch_approval_admission,
  require_batch_stage_run_seq,
)
from hank_model_transport.policy_imports import resolve_server_policy_tool_class
from .secret_boundary import (
  SANITIZATION_FAILED,
  SecretBoundary,
  sanitize_approval_decision_projection,
  sanitize_boundary_value,
  sanitization_failure_tool_input,
)
from .skill_limits import reconcile_skill_admission
from . import tool_redaction as _redaction
from .tool_policy_registry import PreparedToolCall
from .single_user_policy import needs_human_approval
from . import admission

if TYPE_CHECKING:
  from .approval_store import AdmitAskOutcome, ResumeParkedAskOutcome
  from .prepared_business_model_store import PreparedBusinessModelChange


class ApprovalPark(Exception):
  """A physical attempt yielded with its original call still unresolved."""

  __slots__ = (
    "job_id", "original_tool_call_id", "approval_id", "nonce", "root_turn_id",
  )

  def __init__(
    self,
    *,
    job_id: str,
    original_tool_call_id: str,
    approval_id: str,
    nonce: str,
    root_turn_id: str | None = None,
  ) -> None:
    super().__init__("execution awaiting approval")
    self.job_id = job_id
    self.original_tool_call_id = original_tool_call_id
    self.approval_id = approval_id
    self.nonce = nonce
    self.root_turn_id = root_turn_id

  def __str__(self) -> str:
    return "execution awaiting approval"

  def __repr__(self) -> str:
    return "ApprovalPark()"


@dataclass(frozen=True, slots=True, repr=False)
class ExecutableCapture:
  """Private original call operands, separate from public approval data."""

  prepared_call: PreparedToolCall
  dispatch_context: Mapping[str, object]
  job_id: str | None
  tenant_storage_id: str | None
  credential_generation_ref: str | None
  root_turn: admission.RootTurnAdmission | None


class ApprovalLifecycleStore(admission.RootParkStore, Protocol):
  """Durable methods called by one local approval lifecycle."""

  async def get(
    self,
    approval_id: str,
  ) -> PolicyApprovalRequest | None: ...

  async def admit_ask(
    self,
    request: PolicyApprovalRequest,
    *,
    target_state: Literal["pending_user", "auto_approved", "auto_denied"],
    nonce: str | None = None,
    expires_at: datetime | None = None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str | None = None,
    binding: Mapping[str, Any] | None = None,
    root_turn: Mapping[str, Any] | None = None,
    producer: str | None = None,
    prepared_business_model_change: PreparedBusinessModelChange | None = None,
    raw_patch_payload: bytes | None = None,
  ) -> AdmitAskOutcome: ...

  async def resume_parked_ask(
    self,
    approval_id: str,
    *,
    expected_state_version: int,
    binding: Mapping[str, Any] | None = None,
  ) -> ResumeParkedAskOutcome: ...

  async def park_executable_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    dispatch_context: Mapping[str, object],
    credential_generation_ref: str | None,
    expected_state_version: int | None = None,
  ) -> str: ...

  async def get_prepared_business_model_change(
    self,
    *,
    caller_kind: str,
    user_scope: str,
    idempotency_locator: str,
  ) -> PreparedBusinessModelChange | None: ...

  async def enqueue_pending_approval_notification(
    self,
    request: PolicyApprovalRequest,
  ) -> dict[str, Any] | None: ...

  def schedule_approval_notification_delivery(
    self,
    *,
    limit: int = 50,
  ) -> bool: ...


class ApprovalLifecyclePolicy(Protocol):
  """Policy callback invoked after this lifecycle resolves a request."""

  async def on_resolve(
    self,
    *,
    request: PolicyApprovalRequest,
  ) -> None: ...


class _ApprovalLifecycleAuthority(
  ApprovalLifecycleStore,
  BatchApprovalAdmissionStore,
  Protocol,
):
  """The route aggregate needed to reach both lifecycle-local gates."""



async def _record_owner_settled_prepared_authorization(
  *,
  route: ParentDelegatedApprovalRoute,
  request: PolicyApprovalRequest,
  prepared_authorization_payload: bytes,
  os_urandom_fn: Any,
) -> None:
  """Have the parent record a settled request with its prepared bytes.

  The request rides the private capture lane, never the public event stream: no
  operator-visible approval exists. The parent writes the row and bytes, settles
  it and delivers the decision down the approval channel; this returns once that
  decision is admitted, so the apply that follows finds its row.
  """

  writer = route.private_capture_writer
  if writer is None:
    raise RuntimeError(
      "parent-delegated route has no private lane for a prepared authorization"
    )
  nonce = os_urandom_fn(8).hex()
  session = route.session
  approval_queue: asyncio.Queue = asyncio.Queue(maxsize=1)
  session.pending_tools[request.approval_id] = {
    "approval_id": request.approval_id,
    "tool_call_id": request.tool_call_id,
    "nonce": nonce,
    "requested_at": int(time.time()),
    "status": "approval_pending",
    "tool_name": request.tool_name,
    "durable_approval": False,
  }
  current_turn = admission.current_root_turn(session)
  root_turn_id = current_turn.turn_id if current_turn is not None else None
  if root_turn_id is not None:
    session.pending_tools[request.approval_id]["root_turn_id"] = root_turn_id
  session.approval_queues[request.approval_id] = approval_queue
  try:
    await writer({
      "owner_settled_custody": {
        "approval_id": request.approval_id,
        "tool_call_id": request.tool_call_id,
        "nonce": nonce,
        "tool_name": request.tool_name,
        "request": approval_request_projection(request),
        "prepared_payload": base64.b64encode(
          prepared_authorization_payload
        ).decode("ascii"),
      },
    })
    decision = await approval_queue.get()
  finally:
    session.pending_tools.pop(request.approval_id, None)
    session.approval_queues.pop(request.approval_id, None)
  if (
    decision.get("approval_id") != request.approval_id
    or decision.get("approved") is not True
  ):
    raise RuntimeError(
      "parent did not record the prepared authorization it was asked to settle"
    )


async def _run_delegated_approval_lifecycle(
  *,
  route: ParentDelegatedApprovalRoute,
  executable_capture: ExecutableCapture | None,
  request: PolicyApprovalRequest,
  tool_input: dict[str, Any],
  qualifier: str,
  reason: str | None,
  await_user_approval_via_pending_tools_fn: Any,
  utc_now_fn: Any,
  os_urandom_fn: Any,
  run_context: RunContext,
  prepared_authorization_payload: bytes | None,
) -> dict[str, Any]:
  """Author the request here; the parent records the row and decides it.

  This run owns no ledger or policy. The parent records its private capture and
  public request in order. A restorable child then parks; legacy callers without
  a durable journal retain their live decision queue.

  A delegated run shares the interactive owner's class/constraint decision,
  including the operator's careful-run mode. Only calls that owner says need
  a human are sent to the parent decision channel.
  """

  if not needs_human_approval(request.tool_class, request.approval_constraint):
    if prepared_authorization_payload is not None:
      # The apply of these bytes runs in the parent, which owns the only ledger
      # that can resolve their reference: the parent records the settled row
      # and bytes, and its decision is this call's authority to apply.
      await _record_owner_settled_prepared_authorization(
        route=route,
        request=request,
        prepared_authorization_payload=prepared_authorization_payload,
        os_urandom_fn=os_urandom_fn,
      )
    decided_at = utc_now_fn()
    request = replace(
      request,
      state="auto_approved",
      decision="auto_approved",
      authorization_mode="OWNER_CONTROL_PLANE",
      expires_at=None,
      decided_at=decided_at,
      decider_id=run_context.user_id,
      decider_role=run_context.decider_role,
      reason=reason or "",
    )
    return {
      "approved": True,
      "allow_tool_type": False,
      "request": request,
      "tool_input": tool_input,
    }

  request = replace(
    request,
    state="pending_user",
    authorization_mode="HUMAN",
  )
  decision = PolicyApprovalDecision(
    outcome="request_user_approval",
    reason=reason or "",
    allow_persistent_grant=False,
  )
  nonce = os_urandom_fn(8).hex()
  park: ApprovalPark | None = None
  if executable_capture is not None and route.private_capture_writer is not None:
    # The capture below is the run owner's first sight of this approval: before
    # it, the owner must hold every load the run sent, so no person is shown an
    # approval whose continuation could replay a call from a lost load.
    call_row_reporter = route.session.autonomous_call_row_reporter
    if call_row_reporter is not None:
      loads_refusal = await call_row_reporter.ensure_loads_recorded()
      if loads_refusal is not None:
        raise RuntimeError(
          f"approval not requested: the run's tool loads are not recorded ({loads_refusal})"
        )
    prepared = executable_capture.prepared_call
    owner_context = getattr(route.session, "admitted_job_context", None)
    owner_job_id = (
      getattr(route.session, "_autonomous_job_id", None)
      or (owner_context.job_id if owner_context is not None else None)
      or run_context.session_id
      or executable_capture.job_id
    )
    await route.private_capture_writer({
      "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id,
      "nonce": nonce,
      "tool_name": request.tool_name,
      "prepared_input": prepared.materialize_input(),
      "exact_backend": prepared.exact_backend,
      "dispatch_context": dict(executable_capture.dispatch_context),
      "job_id": executable_capture.job_id,
      "owner_job_id": owner_job_id,
      "tenant_storage_id": executable_capture.tenant_storage_id,
      "credential_generation_ref": executable_capture.credential_generation_ref,
      "session_log_path": (
        str(route.session.agent_session_log.path)
        if route.session.agent_session_log is not None else None
      ),
      "pack_cursor": getattr(route.session, "_autonomous_pack_cursor", None),
    })
    if executable_capture.job_id is not None and route.session.agent_session_log is not None:
      park = ApprovalPark(
        job_id=executable_capture.job_id,
        original_tool_call_id=request.tool_call_id,
        approval_id=request.approval_id,
        nonce=nonce,
      )
  approval = await await_user_approval_via_pending_tools_fn(
    request,
    decision,
    nonce=nonce,
    resolved_qualifier=qualifier,
    allow_persistent=False,
    durable_request=approval_request_projection(request),
    park=park,
  )
  if approval.get("approval_id") != request.approval_id:
    raise RuntimeError(
      "delegated approval decision named a different approval"
    )
  approved = approval.get("approved")
  if type(approved) is not bool:
    raise RuntimeError(
      "delegated approval decision carried an invalid outcome"
    )
  request = replace(
    request,
    state="approved" if approved else "denied",
    decision="approved" if approved else "denied",
    decided_at=utc_now_fn(),
    decider_id=run_context.user_id,
    decider_role=run_context.decider_role,
  )
  return {
    "approved": approved,
    "allow_tool_type": False,
    "request": request,
    "tool_input": tool_input,
  }


async def run_approval_lifecycle(
  *,
  route: ApprovalRoute,
  session: Any | None,
  producer_session: Any | None,
  executable_capture: ExecutableCapture | None,
  root_turn_admission: admission.RootTurnAdmission | None = None,
  tool_call_id: str,
  tool_name: str,
  tool_input: dict[str, Any],
  qualifier: str,
  reason: str,
  allow_persistent: bool,
  approval_constraint: ApprovalConstraint = "standard",
  approval_reuse_mode: ApprovalReuseMode = "legacy",
  approval_reuse_key: str | None = None,
  trade_record: TradeRecord | None = None,
  approval_identity: Mapping[str, Any] | None = None,
  prepared_authorization_payload: bytes | None = None,
  prepared_business_model_change: Mapping[str, Any] | None = None,
  resume_approval_request: PolicyApprovalRequest | None = None,
  approval_args_redacted: dict[str, Any] | None = None,
  approval_args_hash: str | None = None,
  resolve_run_context_fn: Any,
  current_skill_admission_fn: Any,
  redact_for_approval_request_fn: Any,
  resolve_tool_class_fn: Any,
  await_user_approval_via_pending_tools_fn: Any,
  build_approval_request_fn: Any = build_approval_request,
  call_policy_safely_fn: Any = call_policy_safely,
  apply_decision_to_request_fn: Any = apply_decision_to_request,
  utc_now_fn: Any = utc_now,
  os_urandom_fn: Any = os.urandom,
  secret_boundary: SecretBoundary | None = None,
) -> dict[str, Any]:
  arguments = dict(locals())
  # Batch scope belongs to the executing producer, not its parent's ledger.
  batch_admission = acquire_batch_approval_admission(arguments["producer_session"])
  arguments["batch_admission"] = batch_admission
  try:
    return await _run_approval_lifecycle_impl(**arguments)
  except BaseException:
    if batch_admission is not None and not batch_admission.published:
      await abort_unpublished_batch_approval_admission(batch_admission)
    raise
  finally:
    if batch_admission is not None:
      batch_admission.release()


async def _run_approval_lifecycle_impl(
  *,
  route: ApprovalRoute[
    _ApprovalLifecycleAuthority,
    ApprovalLifecyclePolicy,
  ],
  session: Any | None,
  producer_session: Any | None,
  executable_capture: ExecutableCapture | None,
  root_turn_admission: admission.RootTurnAdmission | None = None,
  tool_call_id: str,
  tool_name: str,
  tool_input: dict[str, Any],
  qualifier: str,
  reason: str,
  allow_persistent: bool,
  approval_constraint: ApprovalConstraint = "standard",
  approval_reuse_mode: ApprovalReuseMode = "legacy",
  approval_reuse_key: str | None = None,
  trade_record: TradeRecord | None = None,
  approval_identity: Mapping[str, Any] | None = None,
  prepared_authorization_payload: bytes | None = None,
  prepared_business_model_change: Mapping[str, Any] | None = None,
  resume_approval_request: PolicyApprovalRequest | None = None,
  approval_args_redacted: dict[str, Any] | None = None,
  approval_args_hash: str | None = None,
  resolve_run_context_fn: Any,
  current_skill_admission_fn: Any,
  redact_for_approval_request_fn: Any,
  resolve_tool_class_fn: Any,
  await_user_approval_via_pending_tools_fn: Any,
  build_approval_request_fn: Any = build_approval_request,
  call_policy_safely_fn: Any = call_policy_safely,
  apply_decision_to_request_fn: Any = apply_decision_to_request,
  utc_now_fn: Any = utc_now,
  os_urandom_fn: Any = os.urandom,
  batch_admission: Any | None = None,
  secret_boundary: SecretBoundary | None = None,
) -> dict[str, Any]:
  ledger = route_ledger(route)
  if isinstance(route, ParentDelegatedApprovalRoute):
    store = None
    policy = None
  elif ledger is not None:
    store = ledger.store
    policy = ledger.policy
  else:
    raise RuntimeError("approval lifecycle has no admitted route")
  run_context = resolve_run_context_fn()
  active_admission = current_skill_admission_fn()
  reconciled_admission = reconcile_skill_admission(
    skill_name=run_context.skill,
    execution_limits=run_context.admitted_skill_execution_limits,
    active_admission=active_admission,
  )
  if reconciled_admission is not None:
    run_context = replace(
      run_context,
      skill=reconciled_admission.skill_name,
      admitted_skill_execution_limits=(
        reconciled_admission.execution_limits
      ),
    )
  if (approval_args_redacted is None) is not (approval_args_hash is None):
    raise ValueError("approval argument override requires redacted args and hash")
  if approval_args_hash is None:
    redacted, args_hash = redact_for_approval_request_fn(tool_name, tool_input)
  else:
    redacted = dict(approval_args_redacted or {})
    args_hash = approval_args_hash
  redacted = sanitize_boundary_value(
    redacted,
    sink="approval_request",
    boundary=secret_boundary,
  )
  if not isinstance(redacted, dict):
    redacted = sanitization_failure_tool_input()
  safe_reason = sanitize_boundary_value(
    reason or None,
    sink="approval_request",
    boundary=secret_boundary,
  )
  if safe_reason is not None and not isinstance(safe_reason, str):
    safe_reason = SANITIZATION_FAILED
  # An owner-only call is decided by the user the run acts for; no caller names it.
  required_owner_user_id = (
    run_context.user_id if approval_constraint == "fresh_human_owner" else None
  )
  request_reuse_mode, request_reuse_key = approval_reuse_fields(
    approval_constraint,
    approval_reuse_mode,
    approval_reuse_key,
  )
  build_request_kwargs = {
    "tool_call_id": tool_call_id,
    "tool_name": tool_name,
    "tool_class": resolve_tool_class_fn(tool_name),
    "tool_args_redacted": redacted,
    "args_hash": args_hash,
    "run_context": run_context,
    "reason": safe_reason,
    "approval_constraint": approval_constraint,
    "required_owner_user_id": required_owner_user_id,
    "approval_reuse_mode": request_reuse_mode,
    "approval_reuse_key": request_reuse_key,
  }
  if approval_identity is not None:
    build_request_kwargs["approval_identity"] = approval_identity
  if trade_record is not None:
    build_request_kwargs["trade_record"] = trade_record
  request = (
    resume_approval_request
    if resume_approval_request is not None
    else build_approval_request_fn(**build_request_kwargs)
  )
  if resume_approval_request is not None and (
    request.approval_constraint != approval_constraint
    or request.required_owner_user_id != required_owner_user_id
    or request.approval_reuse_mode != request_reuse_mode
    or request.approval_reuse_key != request_reuse_key
  ):
    raise RuntimeError(
      "prepared approval constraint changed; replan and reauthorize"
    )
  if request.approval_reuse_mode == "disabled":
    allow_persistent = False
  if batch_admission is not None:
    batch_admission.bind_request(request=request, store=store)
  if hasattr(request, "__dataclass_fields__"):
    policy_id = (
      getattr(policy, "policy_id", None)
      or getattr(request, "policy_id", None)
      or "single-user"
    )
    policy_version = (
      getattr(policy, "policy_version", None)
      or getattr(request, "policy_version", None)
      or "1"
    )
    request = replace(
      request,
      policy_id=str(policy_id),
      policy_version=str(policy_version),
    )
  if isinstance(route, ParentDelegatedApprovalRoute):
    return await _run_delegated_approval_lifecycle(
      route=route,
      executable_capture=executable_capture,
      request=request,
      tool_input=tool_input,
      qualifier=qualifier,
      reason=safe_reason,
      await_user_approval_via_pending_tools_fn=(
        await_user_approval_via_pending_tools_fn
      ),
      utc_now_fn=utc_now_fn,
      os_urandom_fn=os_urandom_fn,
      run_context=run_context,
      prepared_authorization_payload=prepared_authorization_payload,
    )
  assert ledger is not None
  store = ledger.store
  policy = ledger.policy
  resumed_parked = False
  resumed_nonce: str | None = None
  prepared_bm_record: Any = None
  if resume_approval_request is not None:
    if prepared_business_model_change is None:
      raise RuntimeError("prepared approval resume requires its BusinessModel identity")
    resume_binding_payload: dict[str, Any] | None = None
    if (
      executable_capture is not None
      and executable_capture.job_id is not None
      and executable_capture.tenant_storage_id is not None
    ):
      resume_binding_payload = {
        "job_id": executable_capture.job_id,
        "tenant_storage_id": executable_capture.tenant_storage_id,
        "tool_call_id": tool_call_id,
        "tool_name": tool_name,
        "nonce": os_urandom_fn(8).hex(),
        "prepared_call": executable_capture.prepared_call,
        "dispatch_context": executable_capture.dispatch_context,
        "credential_generation_ref": executable_capture.credential_generation_ref,
      }
    resumed = await store.resume_parked_ask(
      request.approval_id,
      expected_state_version=request.state_version,
      binding=resume_binding_payload,
    )
    if resumed.status != "resumed":
      if resumed.request is not None:
        return {
          "approved": resumed.request.state in {"approved", "auto_approved"},
          "allow_tool_type": False,
          "request": resumed.request,
          "tool_input": tool_input,
          "policy_modified_tool_args": False,
        }
      raise RuntimeError(f"parked approval {request.approval_id} lost before resume")
    if resumed.request is not None:
      request = resumed.request
    resumed_nonce = resumed.nonce
    resumed_parked = True
  elif prepared_business_model_change is not None:
    from .prepared_business_model_store import (
      PreparedBusinessModelChange,
      PreparedBusinessModelLifecycle,
    )

    prepared_bytes = prepared_business_model_change["prepared_payload"]
    if not isinstance(prepared_bytes, bytes):
      raise RuntimeError("prepared BusinessModel authorization payload must be bytes")
    existing = await store.get_prepared_business_model_change(
      caller_kind=str(prepared_business_model_change["caller_kind"]),
      user_scope=str(prepared_business_model_change["user_scope"]),
      idempotency_locator=str(prepared_business_model_change["idempotency_locator"]),
    )
    if existing is not None:
      supplied_intent = str(prepared_business_model_change["intent_digest"])
      terminal_non_executable = existing.lifecycle in {
        PreparedBusinessModelLifecycle.DENIED,
        PreparedBusinessModelLifecycle.EXPIRED,
        PreparedBusinessModelLifecycle.SUPERSEDED_PRECOMMIT,
      }
      immutable_matches = (
        existing.prepared_payload == prepared_bytes
        and existing.change_set_id == str(prepared_business_model_change["change_set_id"])
        and existing.change_hash == str(prepared_business_model_change["change_hash"])
        and existing.base_vector_hash == str(prepared_business_model_change["base_vector_hash"])
        and existing.prepared_payload_digest
        == str(prepared_business_model_change["prepared_payload_digest"])
      )
      if (
        existing.lifecycle is PreparedBusinessModelLifecycle.PENDING
        and not immutable_matches
      ):
        existing = None
      elif existing.intent_digest != supplied_intent or (
        not terminal_non_executable and not immutable_matches
      ):
        raise RuntimeError("FMS skill-run locator conflicts with its prepared BusinessModel intent")
    if existing is None:
      prepared_bm_record = PreparedBusinessModelChange(
        schema_version="prepared-business-model-change.v1",
        caller_kind=str(prepared_business_model_change["caller_kind"]),
        user_scope=str(prepared_business_model_change["user_scope"]),
        idempotency_locator=str(prepared_business_model_change["idempotency_locator"]),
        intent_digest=str(prepared_business_model_change["intent_digest"]),
        prepared_payload=prepared_bytes,
        change_set_id=str(prepared_business_model_change["change_set_id"]),
        change_hash=str(prepared_business_model_change["change_hash"]),
        base_vector_hash=str(prepared_business_model_change["base_vector_hash"]),
        prepared_payload_digest=str(prepared_business_model_change["prepared_payload_digest"]),
        lifecycle=PreparedBusinessModelLifecycle.PENDING,
        created_at=request.requested_at.isoformat(),
        expires_at=(request.expires_at.isoformat() if request.expires_at is not None else None),
        approval_id=request.approval_id,
        approval_chain_id=request.approval_chain_id,
      )

  if resumed_parked:
    decision = PolicyApprovalDecision(
      outcome="request_user_approval",
      reason=request.decision_reason or "Resumed parked approval",
    )
    policy_modified_tool_args = False
    final_tool_input = tool_input
  else:
    raw_args = dict(tool_input)
    try:
      decision = await call_policy_safely_fn(policy, request, raw_args, run_context)
    finally:
      raw_args.clear()
      del raw_args

    decision = constrain_approval_decision(request, decision)
    decision, raw_modified_tool_args = sanitize_approval_decision_projection(
      decision,
      sink="approval_decision",
      boundary=secret_boundary,
    )
    policy_modified_tool_args = raw_modified_tool_args is not None
    request = apply_decision_to_request_fn(request, decision)
    final_tool_input = (
      raw_modified_tool_args
      if raw_modified_tool_args is not None
      else tool_input
    )
  allow_persistent = allow_persistent and not policy_modified_tool_args

  if decision.outcome == "auto_approve":
    admitted = await store.admit_ask(
      request,
      target_state="auto_approved",
      decider_id=run_context.user_id,
      decider_role=run_context.decider_role,
      decision_reason=decision.reason,
      prepared_business_model_change=prepared_bm_record,
      raw_patch_payload=prepared_authorization_payload,
    )
    if admitted.status == "refused" or admitted.request is None:
      raise RuntimeError(f"approval admission refused: {admitted.refusal_code}")
    request = admitted.request
    await policy.on_resolve(request=request)
    return {
      "approved": request.state == "auto_approved",
      "allow_tool_type": False,
      "request": request,
      "tool_input": final_tool_input,
      "policy_modified_tool_args": policy_modified_tool_args,
    }

  if decision.outcome == "auto_deny":
    admitted = await store.admit_ask(
      request,
      target_state="auto_denied",
      decider_id=run_context.user_id,
      decider_role=run_context.decider_role,
      decision_reason=decision.reason,
      prepared_business_model_change=prepared_bm_record,
      raw_patch_payload=prepared_authorization_payload,
    )
    if admitted.status == "refused" or admitted.request is None:
      raise RuntimeError(f"approval admission refused: {admitted.refusal_code}")
    request = admitted.request
    await policy.on_resolve(request=request)
    return {
      "approved": False,
      "allow_tool_type": False,
      "request": request,
      "policy_modified_tool_args": policy_modified_tool_args,
    }

  nonce = resumed_nonce or os_urandom_fn(8).hex()
  root_turn = (
    executable_capture.root_turn
    if executable_capture is not None
    else root_turn_admission
  )
  park: ApprovalPark | None = None
  expires_at = (
    utc_now_fn() + timedelta(seconds=decision.expiry_seconds)
    if decision.expiry_seconds is not None
    else None
  )
  if resumed_parked:
    if (
      executable_capture is not None
      and executable_capture.job_id is not None
      and executable_capture.tenant_storage_id is not None
    ):
      park = ApprovalPark(
        job_id=executable_capture.job_id,
        original_tool_call_id=tool_call_id,
        approval_id=request.approval_id,
        nonce=nonce,
        root_turn_id=root_turn.turn_id if root_turn is not None else None,
      )
  else:
    binding_payload: dict[str, Any] | None = None
    if executable_capture is not None:
      if executable_capture.job_id is None or executable_capture.tenant_storage_id is None:
        logging.getLogger("agent_gateway.approval_capture").warning(
          "approval_capture_without_job_context | tool_name=%s | tool_call_id=%s"
          " | missing_job_id=%s | missing_tenant_storage_id=%s",
          tool_name,
          tool_call_id,
          executable_capture.job_id is None,
          executable_capture.tenant_storage_id is None,
        )
      else:
        binding_payload = {
          "job_id": executable_capture.job_id,
          "tenant_storage_id": executable_capture.tenant_storage_id,
          "tool_call_id": tool_call_id,
          "tool_name": tool_name,
          "prepared_call": executable_capture.prepared_call,
          "dispatch_context": executable_capture.dispatch_context,
          "credential_generation_ref": executable_capture.credential_generation_ref,
        }
    root_turn_payload: dict[str, Any] | None = None
    if root_turn is not None:
      root_turn_payload = {
        "job_id": root_turn.job_id,
        "turn_id": root_turn.turn_id,
        "tenant_storage_id": (executable_capture.tenant_storage_id if executable_capture is not None and executable_capture.tenant_storage_id else request.user_id),
      }
    admitted = await store.admit_ask(
      request,
      target_state="pending_user",
      nonce=nonce,
      expires_at=expires_at,
      binding=binding_payload,
      root_turn=root_turn_payload,
      prepared_business_model_change=prepared_bm_record,
      raw_patch_payload=prepared_authorization_payload,
    )
    if admitted.status == "refused" or admitted.request is None:
      raise RuntimeError(f"approval admission refused: {admitted.refusal_code}")
    request = admitted.request
    if admitted.nonce:
      nonce = admitted.nonce
    if binding_payload is not None:
      park = ApprovalPark(
        job_id=str(binding_payload["job_id"]),
        original_tool_call_id=tool_call_id,
        approval_id=request.approval_id,
        nonce=nonce,
        root_turn_id=root_turn.turn_id if root_turn is not None else None,
      )
  enqueue_notification = getattr(store, "enqueue_pending_approval_notification", None)
  if enqueue_notification is not None:
    try:
      await enqueue_notification(request)
      schedule_notification_delivery = getattr(store, "schedule_approval_notification_delivery", None)
      if schedule_notification_delivery is not None:
        schedule_notification_delivery()
    except Exception:
      logging.getLogger("agent_gateway.approval_notifications").warning(
        "Failed to enqueue approval notification intent for %s | failure=true",
        request.approval_id,
      )
  approval = await await_user_approval_via_pending_tools_fn(
    request,
    decision,
    nonce=nonce,
    resolved_qualifier=qualifier,
    allow_persistent=(
      allow_persistent
      and approval_constraint_permits_grant_or_reuse(request.approval_constraint)
    ),
    batch_admission=batch_admission,
    park=park,
  )
  latest = await store.get(request.approval_id)
  if latest is not None:
    request = latest
  executable = approval_is_executable(request)
  return {
    "approved": executable,
    "allow_tool_type": (
      executable
      and approval_constraint_permits_grant_or_reuse(request.approval_constraint)
      and approval_reuse_scope_authorized(request)
      and bool(approval.get("allow_tool_type"))
    ),
    "request": request,
    "tool_input": final_tool_input,
    "policy_modified_tool_args": policy_modified_tool_args,
  }


async def await_user_approval_via_pending_tools(
  *,
  session: Any,
  append_event_fn: Callable[[dict[str, Any]], Any] | None,
  request: PolicyApprovalRequest,
  decision: PolicyApprovalDecision,
  nonce: str,
  resolved_qualifier: str,
  allow_persistent: bool,
  log: logging.Logger,
  batch_admission: Any | None = None,
  durable_request: dict[str, Any] | None = None,
  park: ApprovalPark | None = None,
) -> dict[str, Any]:
  """Publish the ask, then park the call or wait on the session's live queue.

  A call with a durable executable binding raises its ``park`` once the ask is
  published. Its pending entry identifies durable delivery before publication,
  so even a vote during the durable log append reaches the original call through
  its Continue hook. A call without one waits on the live queue until the decision
  arrives or the owning turn cancels this task. The pending projection is removed
  whichever way this ends.
  """

  approval_queue: asyncio.Queue = asyncio.Queue(maxsize=1)
  pending_entry = {
    "approval_id": request.approval_id,
    "tool_call_id": request.tool_call_id,
    "nonce": nonce,
    "requested_at": int(time.time()),
    "status": "approval_pending",
    "tool_name": request.tool_name,
    "resolved_qualifier": resolved_qualifier,
    "durable_approval": park is not None,
  }
  current_turn = admission.current_root_turn(session)
  resolved_root_turn_id = (
    park.root_turn_id
    if park is not None and park.root_turn_id is not None
    else (current_turn.turn_id if current_turn is not None else None)
  )
  if resolved_root_turn_id is not None:
    pending_entry["root_turn_id"] = resolved_root_turn_id
  planned_change = request.tool_args_redacted.get("planned_change")
  if request.tool_args_redacted.get(_redaction.PLANNED_CHANGE_TRUSTED_KEY) is True and isinstance(
    planned_change, dict
  ):
    # Control-plane stage harnesses need only the trusted plan projection. Do
    # not duplicate the agent-authored judgment (which can be very large) into
    # the live pending-tool registry.
    pending_entry["planned_change"] = deepcopy(planned_change)
  if batch_admission is not None:
    pending_entry["stage_run_seq"] = require_batch_stage_run_seq(session)
  session.pending_tools[request.approval_id] = pending_entry
  session.approval_queues[request.approval_id] = approval_queue
  try:
    if batch_admission is not None:
      batch_admission.publish_pending()

    approval_event = build_tool_approval_request_event(
      request,
      nonce=nonce,
      resolved_qualifier=resolved_qualifier,
      reason=decision.reason,
      allow_persistent_approval=allow_persistent and decision.allow_persistent_grant,
    )
    if batch_admission is not None:
      approval_event["stage_run_seq"] = pending_entry["stage_run_seq"]
    if durable_request is not None:
      # The delegated route's up-path: the parent creates the durable row from
      # this projection before the frame becomes operator-visible.
      approval_event["durable_request"] = durable_request
    if append_event_fn is not None:
      append_event_fn(approval_event)
    session_log = getattr(session, "agent_session_log", None)
    if session_log is not None:
      try:
        await session_log.append(approval_event)
      except Exception:
        log.warning(
          "Failed to persist approval request event for %s | failure=true",
          request.tool_call_id,
        )

    if park is not None:
      raise park
    return await approval_queue.get()
  finally:
    session.pending_tools.pop(request.approval_id, None)
    session.approval_queues.pop(request.approval_id, None)


def build_tool_approval_request_event(
  request: PolicyApprovalRequest,
  *,
  nonce: str,
  resolved_qualifier: str,
  reason: str | None,
  allow_persistent_approval: bool,
  ts: float | None = None,
) -> dict[str, Any]:
  """The ask a parked or waiting call publishes to its live and durable logs."""
  return {
    "type": "tool_approval_request",
    "tool_call_id": request.tool_call_id,
    "approval_id": request.approval_id,
    "nonce": nonce,
    "tool_name": request.tool_name,
    "tool_input": request.tool_args_redacted,
    "resolved_qualifier": resolved_qualifier,
    "reason": reason,
    "allow_persistent_approval": allow_persistent_approval,
    "ts": time.time() if ts is None else ts,
  }


def redact_for_approval_request(
  tool_name: str,
  tool_input: dict[str, Any],
  *,
  enrich_trade_approval_args_fn: Any = enrich_trade_approval_args,
) -> tuple[dict[str, Any], str]:
  secret = _redaction.get_audit_hmac_secret()
  key_id = _redaction.get_audit_hmac_key_id()
  redacted = _redaction.redact_tool_input(
    tool_name,
    tool_input,
    deployment_secret=secret,
    key_id=key_id,
    redaction_scope="fresh_raw",
  )
  redacted = enrich_trade_approval_args_fn(tool_name, redacted)
  args_hash = hash_approval_arguments(tool_input)
  return redacted, args_hash


def hash_approval_arguments(tool_input: dict[str, Any]) -> str:
  secret = _redaction.get_audit_hmac_secret()
  key_id = _redaction.get_audit_hmac_key_id()
  return _redaction.hmac_value(
    tool_input,
    deployment_secret=secret,
    key_id=key_id,
  )


def resolve_run_context(
  *,
  run_context: RunContext,
  session: Any | None,
) -> RunContext:
  owner_user_id = str(getattr(session, "owner_user_id", None) or "").strip()
  if owner_user_id and run_context.user_id != owner_user_id:
    return replace(run_context, user_id=owner_user_id)
  return run_context


def resolve_tool_class(
  tool_name: str,
  *,
  mcp: Any,
  resolve_server_policy_tool_class_fn: Any = resolve_server_policy_tool_class,
) -> str:
  is_mcp_tool = getattr(mcp, "is_mcp_tool", None)
  get_server_for_tool = getattr(mcp, "get_server_for_tool", None)
  server = (
    get_server_for_tool(tool_name)
    if callable(is_mcp_tool) and callable(get_server_for_tool) and is_mcp_tool(tool_name)
    else None
  )
  policy_tool_name = tool_name
  if server:
    original_tool_name = getattr(mcp, "get_original_tool_name", None)
    if callable(original_tool_name):
      policy_tool_name = original_tool_name(tool_name)
  return resolve_server_policy_tool_class_fn(
    tool_name,
    policy_tool_name=policy_tool_name,
    runtime_server=server,
  )


def approved_call_executor(
  dispatcher: Any,
  approved_call: Any,
) -> Any:
  """Select the single approved-binding executor for ``dispatcher``'s admitted route."""

  route = getattr(dispatcher, "_approval_route", None)
  if isinstance(route, ParentDelegatedApprovalRoute):
    session = route.session
    continuation = getattr(session, "_autonomous_approval_continuation", None)
    if (
      isinstance(continuation, Mapping)
      and not getattr(session, "_autonomous_approval_continuation_consumed", False)
      and continuation.get("approval_id") == approved_call.approval_id
      and continuation.get("job_id") == approved_call.job_id
      and continuation.get("tool_call_id") == approved_call.tool_call_id
      and continuation.get("nonce") == approved_call.nonce
    ):
      claim_token = getattr(session, "autonomous_approval_claim_token", None)
      setattr(session, "_autonomous_approval_continuation_consumed", True)
      session.autonomous_approval_claim_token = None
      return dispatcher.parent_decided_executor(
        continuation,
        claim_token=claim_token,
      )
  return dispatcher
