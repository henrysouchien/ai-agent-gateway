"""Host-private approval continuation contracts and single continuation owner.

These requests carry route-verified tenant identity, not model arguments or a new
execution grant. ``ApprovalContinuationOwner`` executes the 7-step continuation
pipeline across all four run kinds (``root``, ``child``, ``workflow_stage``,
``autonomous``) through injected ``ContinuationDriver`` callables so package
layering holds without importing ``api.*``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from .skill_limits import skill_admission_of_approval

if TYPE_CHECKING:
  from .approval_policy import ApprovalRequest
  from .approval_store import ApprovalRequestLocator, ApprovalRequestStore

log = logging.getLogger(__name__)

ContinuationRunKind = Literal["root", "child", "workflow_stage", "autonomous"]

ContinueStatus = Literal[
  "delivered",
  "already_delivered",
  "successor_running",
  "outcome_unknown",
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
]

RootSessionRestoreStatus = Literal[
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
]


@dataclass(frozen=True)
class RootContinueRequest:
  """Root approval ID and tenant storage identity verified by the calling route.

  ``reissued_from`` names the approval this one re-issued under the current
  policy generation: the host publishes the new ask on the job's durable log
  instead of delivering anything.
  """

  approval_id: str
  tenant_storage_id: str
  reissued_from: str | None = None


@dataclass(frozen=True)
class ContinuationRefusal:
  reason_code: str
  workflow_state: str | None = None
  message: str = ""
  next_call: dict[str, Any] | None = None

  def to_continuation_fields(self) -> dict[str, Any]:
    return {
      "reason_code": self.reason_code,
      "workflow_state": self.workflow_state,
      "message": self.message,
      "next_call": self.next_call,
    }


@dataclass(frozen=True)
class RootContinueOutcome:
  """Root delivery status and source-owned execution references, when known."""

  status: ContinueStatus
  job_id: str | None = None
  turn_id: str | None = None
  tool_call_id: str | None = None
  refusal: ContinuationRefusal | None = None


RootContinueHook = Callable[[RootContinueRequest], Awaitable[RootContinueOutcome]]


@dataclass(frozen=True)
class WorkflowContinueRequest:
  """Workflow approval, parked physical task, and route-verified tenant identity."""

  approval_id: str
  parked_task_id: str
  tenant_storage_id: str


@dataclass(frozen=True)
class WorkflowContinueOutcome:
  """Workflow delivery status and references resolved by its owning adapter."""

  status: ContinueStatus
  job_id: str | None = None
  tool_call_id: str | None = None


WorkflowContinueHook = Callable[
  [WorkflowContinueRequest], Awaitable[WorkflowContinueOutcome]
]


@dataclass(frozen=True)
class ChildContinueRequest:
  """Non-root approval ID and tenant storage identity verified by the route."""

  approval_id: str
  tenant_storage_id: str


@dataclass(frozen=True)
class ChildContinueOutcome:
  """Non-root delivery status and references resolved by the child adapter."""

  status: ContinueStatus
  job_id: str | None = None
  tool_call_id: str | None = None
  # Human-readable reason for a status that is not a delivery; the status stays
  # the machine-read field and no consumer branches on this text.
  detail: str | None = None
  refusal: ContinuationRefusal | None = None


ChildContinueHook = Callable[[ChildContinueRequest], Awaitable[ChildContinueOutcome]]


class ContinuationDriver(Protocol):
  """Injected host driver for a continuation run kind."""

  async def __call__(self, request: Any) -> Any: ...


class ApprovalContinuationOwner:
  """Single owner of post-decision approval continuation across all four run kinds."""

  def __init__(
    self,
    *,
    approval_store: Any = None,
    policy: Any = None,
    root_driver: RootContinueHook | None = None,
    child_driver: ChildContinueHook | None = None,
    workflow_driver: WorkflowContinueHook | None = None,
    autonomous_driver: Callable[..., Awaitable[ChildContinueOutcome | None]] | None = None,
  ) -> None:
    self.approval_store = approval_store
    self.policy = policy
    self.root_driver = root_driver
    self.child_driver = child_driver
    self.workflow_driver = workflow_driver
    self.autonomous_driver = autonomous_driver

  async def continue_root(self, request: RootContinueRequest) -> RootContinueOutcome:
    if self.root_driver is None:
      return RootContinueOutcome("not_restorable")
    return await self.root_driver(request)

  async def continue_child(self, request: ChildContinueRequest) -> ChildContinueOutcome:
    if self.child_driver is None:
      return ChildContinueOutcome("not_restorable")
    return await self.child_driver(request)

  async def continue_workflow(self, request: WorkflowContinueRequest) -> WorkflowContinueOutcome:
    if self.workflow_driver is None:
      return WorkflowContinueOutcome("not_restorable")
    return await self.workflow_driver(request)

  async def continue_autonomous(
    self,
    *,
    approval_id: str,
    tenant_storage_id: str,
  ) -> ChildContinueOutcome | None:
    if self.autonomous_driver is None:
      return None
    return await self.autonomous_driver(
      approval_id=approval_id,
      tenant_storage_id=tenant_storage_id,
    )

  @classmethod
  async def continue_decided_approval(
    cls,
    *,
    app_state: Any,
    locator: Any,
    request_record: Any,
    tenant_storage_id: str,
    store: Any,
    policy: Any,
    result: dict[str, Any],
    reissue_under_current_policy_generation: Callable[..., Awaitable[dict[str, Any] | None]],
  ) -> dict[str, Any]:
    """Dispatch a decided approval through the configured owner or driver hooks.

    The continuation is an entry: the held call and the turn it resumes run
    under the request tenant's ``approval_policy`` as the store holds it now,
    read once here; a store that cannot answer refuses the continuation.
    """
    from .single_user_policy import pin_approval_settings, tenant_approval_settings

    approval_settings = await tenant_approval_settings(
      store, tenant_storage_id, entry="approval continuation",
    )
    with pin_approval_settings(approval_settings):
      return await cls._continue_decided_approval(
        app_state=app_state,
        locator=locator,
        request_record=request_record,
        tenant_storage_id=tenant_storage_id,
        store=store,
        policy=policy,
        result=result,
        reissue_under_current_policy_generation=reissue_under_current_policy_generation,
      )

  @classmethod
  async def _continue_decided_approval(
    cls,
    *,
    app_state: Any,
    locator: Any,
    request_record: Any,
    tenant_storage_id: str,
    store: Any,
    policy: Any,
    result: dict[str, Any],
    reissue_under_current_policy_generation: Callable[..., Awaitable[dict[str, Any] | None]],
  ) -> dict[str, Any]:
    owner: ApprovalContinuationOwner | None = getattr(
      app_state, "approval_continuation_owner", None,
    )
    root_hook: RootContinueHook | None = getattr(app_state, "root_continue_hook", None)
    if root_hook is None and owner is not None:
      root_hook = owner.root_driver
    if root_hook is None:
      result["continuation"] = {
        "available": False,
        "unavailable_owner": "root_continue_hook",
        "job_id": locator.job_id,
        "executable_binding_state": locator.executable_binding_state,
      }
      return result
    try:
      root_outcome = await root_hook(
        RootContinueRequest(
          approval_id=locator.approval_id,
          tenant_storage_id=tenant_storage_id,
        )
      )
    except asyncio.CancelledError as exc:
      if exc.args != ("caller_aborted",):
        raise
      result["continuation"] = {
        "status": "cancelled",
        "reason": "caller_aborted",
      }
      return result
    except Exception:
      log.warning(
        "Root approval continuation failed | approval_id=%s",
        locator.approval_id,
        exc_info=True,
      )
      result["continuation"] = {
        "status": "outcome_unknown",
        "failed_owner": "root_continue_hook",
      }
      return result
    if root_outcome.status != "not_root":
      approval_state = (result.get("approval") or {}).get("state")
      if root_outcome.status == "policy_generation_changed" and approval_state == "approved":
        reissued = await reissue_under_current_policy_generation(
          store=store,
          policy=policy,
          request_record=request_record,
          tenant_storage_id=tenant_storage_id,
          app_state=app_state,
        )
        if reissued is not None:
          return reissued
      result["continuation"] = {
        "status": root_outcome.status,
        "job_id": root_outcome.job_id,
        "turn_id": root_outcome.turn_id,
        "tool_call_id": root_outcome.tool_call_id,
      }
      if root_outcome.refusal is not None:
        result["continuation"].update(root_outcome.refusal.to_continuation_fields())
      await cls._record_continuation_outcome(
        store, locator, request_record, root_outcome.status, root_outcome.refusal,
      )
      return result
    child_hook: ChildContinueHook | None = getattr(app_state, "child_continue_hook", None)
    if child_hook is None and owner is not None:
      child_hook = owner.child_driver
    if child_hook is None:
      result["continuation"] = {
        "available": False,
        "unavailable_owner": "child_continue_hook",
        "job_id": locator.job_id,
        "executable_binding_state": locator.executable_binding_state,
      }
      return result
    try:
      child_outcome = await child_hook(
        ChildContinueRequest(
          approval_id=locator.approval_id,
          tenant_storage_id=tenant_storage_id,
        )
      )
    except Exception:
      log.warning(
        "Child approval continuation failed | approval_id=%s",
        locator.approval_id,
      )
      result["continuation"] = {
        "status": "outcome_unknown",
        "failed_owner": "child_continue_hook",
        "job_id": locator.job_id,
      }
      return result
    result["continuation"] = {
      "status": child_outcome.status,
      "job_id": child_outcome.job_id,
      "tool_call_id": child_outcome.tool_call_id,
    }
    if child_outcome.refusal is not None:
      result["continuation"].update(child_outcome.refusal.to_continuation_fields())
    if child_outcome.detail is not None:
      result["continuation"]["detail"] = child_outcome.detail
    await cls._record_continuation_outcome(
      store, locator, request_record, child_outcome.status, child_outcome.refusal,
    )
    return result

  @staticmethod
  async def _record_continuation_outcome(
    store: ApprovalRequestStore | None,
    locator: ApprovalRequestLocator | None,
    request_record: ApprovalRequest | None,
    status: str, refusal: ContinuationRefusal | None,
  ) -> None:
    approval_id = (
      locator.approval_id
      if locator is not None
      else (request_record.approval_id if request_record is not None else None)
    )
    if store is None or approval_id is None:
      return
    if status == "commercial_reauthorization_refused" and refusal is not None:
      await store.record_continuation_refusal(
        approval_id=approval_id, reason_code=refusal.reason_code, message=refusal.message,
        resolvable_by_retry=(refusal.next_call or {}).get("action") == "retry_approve",
      )
    elif (
      status in {"delivered", "already_delivered"}
      and locator is not None
      and locator.continuation_refusal is not None
    ):
      await store.clear_continuation_refusal(approval_id)

  @staticmethod
  async def locate_root_turn(
    *,
    approval_store: Any,
    request: RootContinueRequest,
    undelivered: Callable[..., RootContinueOutcome],
  ) -> tuple[str, str, str, str, Any, Any, Any] | RootContinueOutcome:
    """Step 1 (root): locate root turn and read executable binding."""
    from .approval_store import ApprovalExecutableBindingError, RootTurnRecordError

    try:
      located = await approval_store._locate_root_turn_for_approval(
        approval_id=request.approval_id,
        tenant_storage_id=request.tenant_storage_id,
      )
    except RootTurnRecordError as exc:
      return undelivered(
        "tenant_mismatch" if exc.code == "tenant_mismatch" else "not_restorable"
      )
    if located is None:
      locator = await approval_store.locate_request(
        approval_id=request.approval_id,
        tenant_storage_id=request.tenant_storage_id,
      )
      if locator is not None and locator.executable_binding_state == "not_restorable":
        return undelivered("not_restorable")
      return RootContinueOutcome("not_root")
    job_id, tool_call_id, nonce, turn_id = located
    try:
      record = await approval_store._read_root_turn_for_executor(
        job_id=job_id,
        turn_id=turn_id,
        tenant_storage_id=request.tenant_storage_id,
      )
      if record is None:
        return undelivered(
          "not_restorable",
          job_id=job_id,
          turn_id=turn_id,
          tool_call_id=tool_call_id,
        )
      binding, decision = await approval_store._read_executable_binding_for_executor(
        approval_id=request.approval_id,
        job_id=job_id,
        tool_call_id=tool_call_id,
        nonce=nonce,
        tenant_storage_id=request.tenant_storage_id,
      )
    except (RootTurnRecordError, ApprovalExecutableBindingError) as exc:
      return undelivered(
        "tenant_mismatch" if exc.code == "tenant_mismatch" else "not_restorable",
        job_id=job_id,
        turn_id=turn_id,
        tool_call_id=tool_call_id,
      )
    return job_id, tool_call_id, nonce, turn_id, record, binding, decision

  @staticmethod
  async def verify_root_policy_generation(
    *,
    approval_store: Any,
    policy: Any,
    record: Any,
  ) -> bool:
    """Step 2 (root): verify root turn policy generation matches current policy."""
    from .approval_store import verify_policy_generation

    generation = await approval_store.record_policy_generation(
      policy_id=policy.policy_id,
      policy_version=policy.policy_version,
      policy_bundle_hash=policy.policy_bundle_hash,
      make_current=False,
    )
    return (
      verify_policy_generation(
        record.policy_generation_ref, generation.generation_ref
      )
      is None
    )

  @staticmethod
  async def locate_non_root_request(
    *,
    approval_store: Any,
    request: ChildContinueRequest,
  ) -> tuple[Any, Any, str, str, str] | ChildContinueOutcome:
    """Step 1 (child/workflow/autonomous): locate non-root approval request."""
    from .approval_store import ApprovalExecutableBindingError, RootTurnRecordError

    try:
      located = await approval_store._locate_request_for_decision(
        tenant_storage_id=request.tenant_storage_id,
        approval_id=request.approval_id,
      )
    except (RootTurnRecordError, ApprovalExecutableBindingError) as exc:
      return ChildContinueOutcome(
        "tenant_mismatch" if exc.code == "tenant_mismatch" else "not_restorable"
      )
    if located is None:
      existing = await approval_store.get(request.approval_id)
      foreign = (
        existing is not None and existing.user_id != request.tenant_storage_id
      )
      return ChildContinueOutcome("tenant_mismatch" if foreign else "not_restorable")
    approval, locator, nonce = located
    job_id, tool_call_id = locator.job_id, locator.tool_call_id
    if (
      locator.executable_binding_state != "captured"
      or job_id is None
      or nonce is None
      or not approval.session_id
    ):
      return ChildContinueOutcome("not_restorable", job_id, tool_call_id)
    return approval, locator, nonce, job_id, tool_call_id

  @staticmethod
  async def claim_or_report_non_root_binding(
    *,
    approval_store: Any,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
  ) -> tuple[Any, ContinueStatus | None]:
    """Step 2 (child): read executable binding and check completed result."""
    from .approval_store import ApprovalExecutableBindingError

    try:
      binding, _decision = await approval_store._read_executable_binding_for_executor(
        approval_id=approval_id,
        job_id=job_id,
        tool_call_id=tool_call_id,
        nonce=nonce,
        tenant_storage_id=tenant_storage_id,
      )
      if (
        await approval_store._read_completed_executable_result_for_executor(
          binding=binding
        )
        is not None
      ):
        return None, "already_delivered"
      return binding, None
    except ApprovalExecutableBindingError as exc:
      if exc.code == "execution_outcome_unknown":
        return None, "outcome_unknown"
      return (
        None,
        "tenant_mismatch" if exc.code == "tenant_mismatch" else "not_restorable",
      )

  @staticmethod
  async def extract_parked_capability_bind(
    approval_store: Any,
    approval_id: str,
    tenant_storage_id: str,
  ) -> Any:
    """Read the capability bind from this ask's authoritative root snapshot."""
    from model_authority.bind import CapabilityBind

    if approval_store is None:
      return None
    located = await approval_store._locate_root_turn_for_approval(
      approval_id=approval_id, tenant_storage_id=tenant_storage_id,
    )
    if located is None:
      return None
    job_id, _tool_call_id, _nonce, turn_id = located
    record = await approval_store._read_root_turn_for_executor(
      job_id=job_id, turn_id=turn_id, tenant_storage_id=tenant_storage_id,
    )
    if record is None:
      return None
    return CapabilityBind.from_json(json.loads(record.capability_bind_json))

  @staticmethod
  async def extract_pre_revision_parked_capability_bind(
    session_log: Any,
    tool_call_id: str | None,
  ) -> Any:
    """Read the bind of the assistant message that made a call, from the journal given.

    Two parks use this: a delegated park that recorded no bind (the park itself
    was found by its approval id), and a sub-agent's ask, which has no root-turn
    snapshot, read from the sub-agent's own journal.
    """
    if session_log is None or not tool_call_id:
      return None
    from model_authority.bind import CapabilityBind

    entries, _ = await session_log.query(
      event_types={"assistant_message"},
    )
    for entry in reversed(entries):
      ev = entry.event
      blocks = ev.get("content_blocks")
      if not isinstance(blocks, list) or not any(
        isinstance(block, Mapping)
        and block.get("type") == "tool_use"
        and block.get("id") == tool_call_id
        for block in blocks
      ):
        continue
      raw_bind = (ev.get("usage") or {}).get("capability_bind")
      if raw_bind is None:
        return None
      return CapabilityBind.from_json(raw_bind)
    return None

  @staticmethod
  def validate_parked_bind_authority(parked_bind: Any, initial_bind: Any) -> bool:
    """True when the parked bind preserves capability, run_mode, and principal."""
    return bool(
      parked_bind.capability_id == initial_bind.capability_id
      and parked_bind.run_mode == initial_bind.run_mode
      and parked_bind.credential_principal == initial_bind.credential_principal
    )

  @staticmethod
  def parked_bind_revival(
    parked_bind: Any,
    initial_bind: Any,
    resolver: Any,
    credential_generation_ref: str | None,
  ) -> tuple[Any, Any]:
    """The bind and lane a parked call revives in.

    The turn's Anthropic generation ref names that provider's credential, so it
    replaces the credential of an Anthropic bind only; a hop on another
    provider keeps its own. A bind on another model than the turn started on
    is a fallback hop.
    """
    from hank_model_transport.providers.anthropic_oauth import is_anthropic_generation_ref

    bind = parked_bind
    if (
      isinstance(credential_generation_ref, str)
      and bind.provider == "anthropic"
      and is_anthropic_generation_ref(credential_generation_ref)
    ):
      bind = bind.model_copy(update={"credential_ref": credential_generation_ref})
    lane = (
      "fallback_hop"
      if bind.model_key != initial_bind.model_key
      else resolver.selection_lane(initial_bind)
    )
    return bind, lane

  @classmethod
  async def rebind_parked_capability_execution(
    cls,
    *,
    approval_store: Any,
    approval_id: str,
    tenant_storage_id: str,
    initial_bind: Any,
    session: Any,
    capability_resolver: Callable[[Any], Any],
    credential_generation_ref: str | None,
    job_id: str,
  ) -> tuple[Any, Any, Any, ContinueStatus | None]:
    """Step 4 composition root: reauthorize parked CapabilityBind and materialize execution."""
    from hank_model_transport.capability_execution import materialize_frozen_bind
    from hank_model_transport.providers.anthropic_oauth import is_anthropic_generation_ref
    from model_authority.binding import CapabilityResolutionError

    bind = initial_bind
    parked_bind = await cls.extract_parked_capability_bind(
      approval_store, approval_id, tenant_storage_id,
    )
    if parked_bind is not None:
      if not cls.validate_parked_bind_authority(parked_bind, bind):
        return bind, None, None, "not_restorable"
      bind = parked_bind

    resolver: Any = None
    try:
      resolver = await asyncio.to_thread(capability_resolver, session)
      resolver = replace(
        resolver,
        auth_context=replace(resolver.auth_context, run_mode=bind.run_mode),
      )
      bind, lane = cls.parked_bind_revival(
        bind, initial_bind, resolver, credential_generation_ref,
      )
      execution = await asyncio.to_thread(
        materialize_frozen_bind,
        resolver,
        bind,
        selection_lane=lane,
        user_scope=session.risk_user_id or None,
        base_config=session.auth_config or {},
      )
    except CapabilityResolutionError as exc:
      if exc.code == "credential_unavailable":
        if (
          resolver is not None
          and session.session_id != job_id
          and credential_generation_ref is None
          and not is_anthropic_generation_ref(bind.credential_ref)
        ):
          handles = (
            resolver.auth_context.user_provider_handles
            if bind.credential_principal == "user"
            else resolver.auth_context.service_provider_handles
          )
          current_handle = handles.get(bind.provider)
          if current_handle is not None and current_handle.handle_id != bind.credential_ref:
            return bind, resolver, None, "session_no_longer_active"
        return bind, resolver, None, "credential_unavailable"
      raise
    return bind, resolver, execution, None

  @classmethod
  async def restore_runner_parked_capability_execution(
    cls,
    runner: Any,
    *,
    unmaterializable_executor_cls: Any,
  ) -> None:
    """Step 4 composition root for runner-hosted continuations."""
    from .tool_dispatcher import _ParentDecidedExecutor
    from hank_model_transport.capability_execution import (
      BoundCapabilityExecution,
      materialize_frozen_bind,
    )
    from model_authority.binding import CapabilityResolutionError
    from model_authority.selection import project_fallback_chain

    approved_call = getattr(runner, "_resume_approved_call", None)
    if approved_call is None:
      return
    initial_execution = getattr(runner, "_capability_execution", None)
    if not isinstance(initial_execution, BoundCapabilityExecution):
      return
    resolver = initial_execution.resolver
    if resolver is None:
      return
    initial_bind = initial_execution.bind
    executor = getattr(runner, "_resume_approved_executor", None)
    continuation = (
      executor.continuation if isinstance(executor, _ParentDecidedExecutor) else None
    )

    if isinstance(executor, _ParentDecidedExecutor):
      restorable, parked_bind = await runner._parked_capability_bind_from_log(
        approved_call.approval_id, approved_call.tool_call_id,
      )
      if not restorable:
        from .runner_hooks_lifecycle import _MissingParkedBindExecutor

        runner._resume_approved_executor = _MissingParkedBindExecutor(
          runner._dispatcher,
        )
        return
      if parked_bind is None:
        # A park from before parks recorded their bind: the runner's own bind.
        return
    else:
      dispatcher = runner._dispatcher
      spawning_turn = getattr(dispatcher, "capture_spawning_turn", None)
      context = spawning_turn().context if spawning_turn is not None else None
      tenant = getattr(context, "tenant", None)
      approval_store = getattr(dispatcher, "_approval_store", None)
      parked_bind = (
        await cls.extract_parked_capability_bind(
          approval_store, approved_call.approval_id, tenant.storage_id,
        )
        if approval_store is not None and tenant is not None
        else None
      )
      if parked_bind is None:
        # A sub-agent's ask has no root-turn snapshot: its bind is the one its
        # own journal's assistant message carried when it made the call.
        parked_bind = await cls.extract_pre_revision_parked_capability_bind(
          getattr(runner, "_agent_session_log", None), approved_call.tool_call_id,
        )
      if parked_bind is None:
        return
    if not cls.validate_parked_bind_authority(parked_bind, initial_bind):
      raise ValueError("resumed approved capability bind changes execution authority")
    raw_gen = (
      continuation.get("credential_generation_ref")
      if isinstance(continuation, Mapping)
      else None
    )
    parked_bind, lane = cls.parked_bind_revival(
      parked_bind, initial_bind, resolver, raw_gen if isinstance(raw_gen, str) else None,
    )
    if parked_bind == initial_bind:
      return
    gateway_session = getattr(runner, "_gateway_session", None)
    # A session's 0 names no Risk user: the absent scope. Its slug is a spend
    # label, never a credential scope.
    user_scope = getattr(gateway_session, "risk_user_id", 0) or None
    try:
      parked_execution = materialize_frozen_bind(
        resolver,
        parked_bind,
        selection_lane=lane,
        user_scope=user_scope,
        base_config=runner._auth_config,
      )
    except CapabilityResolutionError:
      if executor is not None:
        setattr(
          runner,
          "_resume_approved_executor",
          unmaterializable_executor_cls(
            runner._dispatcher,
            executor=executor,
            parked_bind=parked_bind,
          ),
        )
      return
    runner._install_capability_execution({}, parked_execution)
    spawning_context = runner._dispatcher.capture_spawning_turn().context
    if (
      parked_execution.bind.model_key != initial_bind.model_key
      and spawning_context is not None
      and spawning_context.selection_snapshot is not None
    ):
      role = resolver._fallback_role(
        initial_bind,
        spawning_context.selection_snapshot,
        spawning_context.selection_provenance.role
        if spawning_context.selection_provenance is not None
        else None,
      )
      chain = project_fallback_chain(
        resolver.registry,
        resolver.selection_policy,
        initial_bind.capability_id,
        role,
        selection_snapshot=spawning_context.selection_snapshot,
      )
      for idx, entry in enumerate(chain.entries):
        if entry.model_key == parked_execution.bind.model_key:
          progress = resolver._fallback_progress_for(
            spawning_context.selection_snapshot,
            initial_bind.capability_id,
            role,
            initial_bind.model_key,
            initial_bind.selection_source,
            create=True,
          )
          if progress is not None:
            progress.positions[resolver._fallback_position(parked_execution.bind)] = idx
          break

  @staticmethod
  def restore_skill_admission(concrete_runner: Any, binding: Any, *, skill: object) -> bool:
    """Step 5: restore the parked skill_run_id and the admission the parked call was asked under."""
    parked_skill_run_id = binding.dispatch_context.get("skill_run_id")
    if parked_skill_run_id is not None:
      concrete_runner._activate_skill_run_id(parked_skill_run_id)
    try:
      skill_admission = skill_admission_of_approval(skill)
    except (TypeError, ValueError):
      return False
    concrete_runner._continued_skill_admission = skill_admission
    return bool(concrete_runner._skill_run_id == parked_skill_run_id)

  @staticmethod
  async def execute_approved_binding(
    *,
    runner: Any,
    concrete_runner: Any,
    binding: Any,
    nonce: str,
    original_start: Mapping[str, Any],
    job_id: str,
  ) -> bool:
    """Step 6: execute the approved binding once via ToolDispatcher and append its result."""
    from .runner_session_events import build_tool_call_complete_event
    from .runner_state import ToolResultContext
    from .runner_tool_execution import retained_tool_result_entry
    from .secret_boundary import sanitize_boundary_value, sanitize_tool_event
    from .tool_dispatch_classification import build_dispatch_record, resolve_dispatch_entry
    from .tool_result_semantics import classify_semantic_tool_error

    tool_call_id = binding.tool_call_id
    concrete_runner._runner_id = original_start["runner_id"]
    dispatcher = runner._dispatcher
    started_at = time.monotonic()
    admitted, admission_error = await dispatcher.admit_approved_binding(
      approval_id=binding.approval_id,
      job_id=job_id,
      tool_call_id=tool_call_id,
      nonce=nonce,
    )
    if admission_error is not None:
      result, error = None, admission_error
    else:
      assert admitted is not None
      result, error = await dispatcher.execute_admitted_binding(
        admitted,
        abort_event=None,
        on_executed_prepared_call=None,
      )
    if error is not None and str(error.get("code", "")).endswith("execution_outcome_unknown"):
      return False
    semantic_error = classify_semantic_tool_error(result)
    server = original_start.get("server")
    duration_ms = int((time.monotonic() - started_at) * 1000)
    event = build_tool_call_complete_event(
      tool_call_id=tool_call_id,
      tool_name=binding.tool_name,
      result=result,
      error=error,
      duration_ms=duration_ms,
      server=server,
      dispatch=build_dispatch_record(
        entry=resolve_dispatch_entry(
          binding.tool_name,
          origin=dispatcher.route_origin_for_tool(binding.tool_name),
        ),
        result=result,
        error=error,
        semantic_error=semantic_error,
      ),
      semantic_error=semantic_error,
    )
    result_entry = (
      runner._make_error_result(
        tool_call_id,
        str(error.get("code", "tool_error")),
        str(error.get("message", "Tool failed")),
        data=error.get("data"),
      )
      if error is not None
      else {
        "type": "tool_result",
        "tool_use_id": tool_call_id,
        "content": json.dumps(
          runner._annotate_result(result, tool_name=binding.tool_name),
          default=str,
        ),
        **({"is_error": True} if event["is_error"] else {}),
      }
    )
    extra_blocks = []
    if admission_error is None:
      assert admitted is not None
      extra_blocks = await concrete_runner._call_on_tool_result(
        ToolResultContext(
          tool_name=binding.tool_name,
          tool_input=dict(binding.prepared_input),
          redacted_tool_input=original_start.get("tool_input"),
          result=result,
          error=error,
          duration_ms=duration_ms,
          tool_call_id=tool_call_id,
          session_id=job_id,
          server=server,
          result_entry=result_entry,
          dispatch=event["dispatch"],
          registry_scope=admitted.registry_scope,
          skill_run_id=cast(str | None, binding.dispatch_context.get("skill_run_id")),
          job_id=cast(str | None, binding.dispatch_context.get("job_id")) or binding.job_id,
          workspace_dir=cast(str | None, binding.dispatch_context.get("workspace_dir")),
          batch_id=cast(int | str | None, binding.dispatch_context.get("batch_id")),
          boundary_sanitizer=lambda value, sink: sanitize_boundary_value(
            value,
            sink=sink,
            boundary=concrete_runner._secret_boundary,
          ),
        )
      )
    _live_entry, durable_entry = runner._compact_model_tool_result_entry(
      result_entry,
      tool_name=binding.tool_name,
      retained_entry=retained_tool_result_entry(
        result_entry,
        boundary=concrete_runner._secret_boundary,
      ),
    )
    event["final_tool_result_blocks"] = [dict(durable_entry), *extra_blocks]
    event = sanitize_tool_event(
      event,
      sink="tool_complete",
      boundary=concrete_runner._secret_boundary,
    )
    await concrete_runner._append_durable_event(event)
    concrete_runner._append(event)
    return True

  @staticmethod
  def emit_continuation_run_state(
    session: Any,
    turn_event_log: Any,
    *,
    run_kind: ContinuationRunKind,
  ) -> None:
    """Step 7: emit root ``run_state_changed`` only when ``run_kind == 'root'``."""
    if run_kind != "root" or session is None or turn_event_log is None:
      return
    from .server_chat_helpers import _chat_run_state_event, _chat_turn_state_from_events

    session.event_history.append(
      _chat_run_state_event(
        session.session_id,
        _chat_turn_state_from_events([entry.event for entry in turn_event_log.entries]),
      )
    )
