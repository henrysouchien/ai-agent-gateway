from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
import asyncio
import contextlib
import copy
import hashlib
import inspect
import json
import logging
import os
import time
from pathlib import Path
from typing import AbstractSet, Any, Awaitable, Callable, cast, Dict, get_args, Mapping, Optional, Protocol, Sequence, TYPE_CHECKING, TypeGuard

from pydantic import ValidationError
from model_authority.bind import CapabilityBind
from hank_model_transport.capability_execution import BoundCapabilityExecution
from hank_model_transport.user_provider_keys import parse_user_key_handle_id

from agent_workflow_contracts.next_call import next_call as build_next_call
from agent_workflow_contracts.tool_registration import (
  RegisteredToolIdentity,
  ToolRegistrationCatalog,
  ToolRegistrationDeclaration,
  UnknownToolRegistrationError,
  validate_tool_registration_catalog,
  validate_tool_registration_declaration,
)

from .admission import ParentContext
from . import admission
from .registry_scope import DeclaredRegistryScope, NoRegistryScope, RegistryScope
from .events import ApprovalDecisionSource
from hank_model_transport.providers.anthropic_oauth import is_anthropic_generation_ref
from .approval_policy import (
  ApprovalConstraint,
  ApprovalConstraintError,
  ApprovalReuseMode,
  ApprovalDecision as PolicyApprovalDecision,
  ApprovalRequest as PolicyApprovalRequest,
  RunContext,
  ToolClass,
  TradeRecord,
  approval_is_executable,
  approval_request_from_projection,
  trade_act_for_tool,
  utc_now,
)
from .approval_store import (
  ApprovalExecutableBindingError,
  ExecutableApprovalBinding,
  _executable_result_json,
)
from .approval_enrichment import enrich_trade_approval_args
from .approval_route import (
  NO_APPROVAL_ROUTE,
  ApprovalRoute,
  route_carries_prepared_authorization,
  route_ledger,
  route_session,
  NoApprovalRoute,
  ParentDelegatedApprovalRoute,
  route_policy,
  route_store,
)
from .event_log import EventLog
from .single_user_policy import (
  MONEY_CALL_WITHOUT_CAPTURED_APPROVAL,
  approval_constraint_for_mode,
  needs_human_approval,
  resolve_approval_constraint,
)
from .tool_registration import RefusedMcpRoute, UnknownRegisteredMcpToolDescriptorError
from .execution_identity import DispatchIdentity
from .investment_capability_claim import (
  INVESTMENT_CAPABILITY_CLAIM_SERVER,
  INVESTMENT_DESK_STATE_SERVER,
  INVESTMENT_DESK_STATE_TOOLS,
  INVESTMENT_CAPABILITY_FACADE_TOOLS,
  INVESTMENT_READBACK_FACADE_TOOLS,
  INVESTMENT_JOB_PRINCIPAL_TOOLS,
  InvestmentCapabilityClaimError,
  investment_capability_claim_unavailable_error,
  investment_capability_signing_available,
  issue_investment_capability_claim,
  issue_investment_job_principal_claim,
)
from .mcp_client_catalog import tool_argument_guidance
from .mcp_client import McpInvocationReport, RegisteredMcpPlannedToolCall, RegisteredMcpToolCall, registered_mcp_dispatch_scope
from hank_model_transport.policy_imports import (
  load_server_policy_module,
  authority_policy_denies_tool,
  resolve_effective_role,
  resolve_server_policy_tool_class,
)
from .secret_boundary import (
  SANITIZATION_FAILED,
  SecretBoundary,
  sanitize_boundary_value,
)
from .tool_policy_registry import (
  ApprovalCacheKeyCall,
  InputPreparationCall,
  OutcomeCall,
  PreparedToolCall,
  RedactionCall,
  SourceIdentityCall,
  ToolInputPreparationError,
  ToolPolicyImplementationRegistry,
)
from .tool_result_semantics import classify_semantic_tool_error
from .skill_context import current_skill, current_skill_admission, reset_current_skill, set_current_skill
from .skill_limits import reconcile_skill_admission, skill_admission_of_approval
from . import tool_dispatcher_audit as _audit_helpers
from . import tool_dispatcher_approval_lifecycle as _approval_lifecycle_helpers
from .tool_dispatcher_approval_lifecycle import ApprovalPark
from .tool_redaction import (
  CONFIRMATION_KEY,
  PLANNED_CHANGE_KEY,
  PLANNED_CHANGE_TRUSTED_KEY,
  DISPATCHER_ONLY_KEY_CODE,
  dispatcher_only_key_message,
  dispatcher_only_keys_in,
)
from . import money_confirmation as _money_confirmation
from . import tool_dispatcher_runtime as _runtime_helpers
from . import tool_dispatcher_skill_tools as _skill_tool_helpers
from .tool_dispatcher_helpers import (
  ApprovalKeyQualifier as ApprovalKeyQualifier,
  InterceptContext as InterceptContext,
  InterceptDecision as InterceptDecision,
  InterceptResult as InterceptResult,
  LocalToolHandler as LocalToolHandler,
  NeedsApprovalCallback as NeedsApprovalCallback,
  PlannedWritePlanningRejected as PlannedWritePlanningRejected,
  ToolExecutionContext as ToolExecutionContext,
  TrustedToolPlan as TrustedToolPlan,
  TrustedToolPlanError as TrustedToolPlanError,
  ToolInterceptor as ToolInterceptor,
  ToolResult as ToolResult,
  active_local_tool_schema as _active_local_tool_schema_helper,
  format_expected_type as _format_expected_type_helper,
  json_type_name as _json_type_name_helper,
  matches_json_type as _matches_json_type_helper,
  run_interceptors as _run_interceptors_helper,
  tool_input_schema_error as _tool_input_schema_error_helper,
  validate_against_local_schema as _validate_against_local_schema_helper,
  validate_local_tool_input as _validate_local_tool_input_helper,
)
from .tool_dispatch_classification import (
  DispatchEntry,
  OUTCOME_OK,
  ToolResultSettlement,
  is_mcp_validation_error as _is_mcp_validation_error,
  settle_catalogless_tool_result,
)

from .session import session_research_binding

if TYPE_CHECKING:
  from .approval_store import TargetedPreparedReconciliationResult
  from .runner_tool_execution import ApprovedBindingExecutor
  from .mcp_client import McpClientManager
  from .session import GatewaySession
  from .prepared_business_model_store import (
    PreparedBusinessModelChange,
    PreparedBusinessModelLifecycle,
  )

log = logging.getLogger("agent_gateway.dispatcher")


_PORTFOLIO_SCOPE_FIELDS = frozenset({"portfolio_id", "portfolio_name"})
_CATALOG_ACTION_UNSET = object()
_TOOL_CLASSES = frozenset(get_args(ToolClass))

# The MCP metadata keys Risk reads a money call's decision from. Only
# ``_call_mcp_tool`` sets them, from the call's claim; a caller cannot.
APPROVAL_ID_META_KEY = "hank/approval-id"
APPROVAL_CLAIM_META_KEY = "hank/approval-claim"
CANCEL_INSTRUCTION_META_KEY = "hank/cancel-instruction-id"
_APPROVAL_META_KEYS = frozenset({
  APPROVAL_ID_META_KEY,
  APPROVAL_CLAIM_META_KEY,
  CANCEL_INSTRUCTION_META_KEY,
})


@dataclass(frozen=True, slots=True, repr=False)
class _ExecutionClaim:
  """One executable binding's claim: the approval id and its bearer token.

  The token is a bearer of one execution. It reaches the wire only as the MCP
  call's metadata and is written nowhere else, so the object never prints it.
  """

  approval_id: str
  token: str
  # Set for a cancel, from the instruction its request recorded at the ask.
  cancel_instruction_id: str | None = None

  def __repr__(self) -> str:
    return f"_ExecutionClaim(approval_id={self.approval_id!r})"


@dataclass(slots=True, repr=False)
class _ParentClaimedAttempt:
  """What a contained child's dispatch reached for its parent-claimed call.

  The parent claimed the one execution attempt in its own ledger and learns the
  outcome only from the child's returned frame. ``may_have_executed`` is set at
  the claim frontier, immediately before the handler runs; a call refused
  earlier never sets it. ``result_known`` is set only when the call returned
  an outcome the parent may record as completed.

  ``claim`` is the parent's claim, handed to the child on its launch pipe for
  the one call named by ``call_identity`` (approval id, tool call id, nonce).
  ``take_claim`` gives it out once, to that call only.
  """

  may_have_executed: bool = False
  result_known: bool = False
  claim: _ExecutionClaim | None = None
  call_identity: tuple[str, str, str] | None = None

  @classmethod
  def for_continuation(
    cls, continuation: Mapping[str, Any], claim_token: str | None,
  ) -> "_ParentClaimedAttempt":
    """The attempt of a signed continuation's one call and the claim it names."""

    if claim_token is None:
      return cls()
    return cls(
      claim=_ExecutionClaim(continuation["approval_id"], claim_token),
      call_identity=(
        continuation["approval_id"],
        continuation["tool_call_id"],
        continuation["nonce"],
      ),
    )

  def take_claim(self, binding: ExecutableApprovalBinding) -> _ExecutionClaim | None:
    claim = self.claim
    if claim is None or self.call_identity != (
      binding.approval_id, binding.tool_call_id, binding.nonce,
    ):
      return None
    self.claim = None
    return claim


@dataclass(frozen=True, slots=True, repr=False)
class _VerifiedExecutableApproval:
  """Private execution authority read with the exact durable operands."""

  binding: ExecutableApprovalBinding
  decision: PolicyApprovalRequest
  # A contained child holds no ledger: the parent already claimed this attempt
  # in its own ledger and records the child's returned result there.
  parent_attempt: _ParentClaimedAttempt | None = None


class ToolDispatcherApprovalStore(Protocol):
  """Private executable bindings and prepared-plan custody used by dispatch."""

  async def get(
    self,
    approval_id: str,
  ) -> PolicyApprovalRequest | None: ...

  async def _read_executable_binding_for_executor(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
  ) -> tuple[ExecutableApprovalBinding, PolicyApprovalRequest]: ...

  async def _read_completed_executable_result_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
  ) -> ToolResult | None: ...

  async def _claim_executable_binding_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
    decision_state_version: int,
    claim_token: str,
  ) -> ToolResult | None: ...

  async def _complete_executable_binding_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
    decision_state_version: int,
    claim_token: str,
    tool_result: ToolResult,
  ) -> None: ...

  async def get_prepared_business_model_change(
    self,
    *,
    caller_kind: str,
    user_scope: str,
    idempotency_locator: str,
  ) -> PreparedBusinessModelChange | None: ...

  async def reconcile_prepared_business_model_change(
    self,
    *,
    caller_kind: str,
    user_scope: str,
    idempotency_locator: str,
  ) -> TargetedPreparedReconciliationResult: ...

  async def transition_prepared_business_model_change(
    self,
    *,
    caller_kind: str,
    user_scope: str,
    idempotency_locator: str,
    expected: PreparedBusinessModelLifecycle,
    target: PreparedBusinessModelLifecycle,
    approval_id: str | None = None,
    approval_chain_id: str | None = None,
    execution_receipt: bytes | None = None,
    restoration_digest: str | None = None,
    checkpoint_id: str | None = None,
    consumed_at: str | None = None,
  ) -> PreparedBusinessModelChange: ...


class _ToolDispatcherApprovalAuthority(
  ToolDispatcherApprovalStore,
  _approval_lifecycle_helpers._ApprovalLifecycleAuthority,
  Protocol,
):
  """The route aggregate needed by dispatch and its lifecycle delegate."""


def resolve_registered_addin_declaration(
  catalog: ToolRegistrationCatalog | None,
  tool_name: str,
) -> ToolRegistrationDeclaration | None:
  """Resolve one exact add-in declaration without bare-name fallback."""

  if catalog is None:
    return None
  try:
    declaration = catalog.by_identity(RegisteredToolIdentity(
      route_kind="addin_relay",
      logical_server_id=None,
      logical_name=tool_name,
    ))
  except UnknownToolRegistrationError:
    return None
  policy = declaration.semantics.input_preparation_policy
  if (
    declaration.identity.route_kind != "addin_relay"
    or policy.policy_id != "addin-workbook-context"
    or policy.version != "v1"
  ):
    raise RuntimeError(
      "registered add-in route lacks exact workbook preparation"
    )
  return declaration


def execute_registered_addin_input_preparation(
  catalog: ToolRegistrationCatalog,
  registry: ToolPolicyImplementationRegistry,
  declaration: ToolRegistrationDeclaration,
  tool_input: Mapping[str, Any],
  trusted_context: object | None,
) -> PreparedToolCall:
  """Execute one authoritative registered add-in input policy."""

  canonical = validate_tool_registration_declaration(declaration)
  exact = resolve_registered_addin_declaration(
    catalog,
    canonical.identity.logical_name,
  )
  if exact is None or exact != canonical:
    raise RuntimeError("registered add-in declaration is not authoritative")
  return registry.execute_input_preparation(
    exact.semantics.input_preparation_policy,
    InputPreparationCall(
      exact.identity,
      tool_input,
      trusted_context,
    ),
  )


def _schema_properties(schema: Any) -> dict[str, Any]:
  if not isinstance(schema, dict):
    return {}
  properties = schema.get("properties")
  if isinstance(properties, dict):
    return properties
  return {}


def _scope_text(value: Any) -> str | None:
  if not isinstance(value, str):
    return None
  return value if value.strip() else None


def business_model_skill_run_spent_error(*, autonomous: bool) -> dict[str, Any]:
  """Refuse a BusinessModel retry under a run whose authorized plan failed before commit.

  The prepare-once plan is keyed by the run, so a retry needs a fresh one. In an
  interactive turn only activating a skill other than the current one mints a
  run (``invoke_skill``), and both BusinessModel skills grant the door. An
  autonomous run keeps one identity for the whole run, so nothing inside it can
  re-plan; the repair is a new run.
  """

  if autonomous:
    return {
      "code": "planned_write_replan_and_reauthorize_required",
      "message": (
        "This run's BusinessModel plan failed before commit and is spent: an "
        "autonomous run keeps one run identity, so no call in it can re-plan. "
        "Dispatch a new run to persist the BusinessModel."
      ),
      "data": {
        "reason": "skill_run_failed_precommit",
        "fix": "dispatch a new run for the BusinessModel persist; this run cannot retry it",
        "next_call": None,
      },
    }
  skill = (
    "build-model"
    if current_skill() == "business-model-construction"
    else "business-model-construction"
  )
  return {
    "code": "planned_write_replan_and_reauthorize_required",
    "message": (
      "This BusinessModel skill run's authorized plan failed before commit and "
      f"is spent; activate {skill} to start a fresh skill run, then retry."
    ),
    "data": {
      "reason": "skill_run_failed_precommit",
      "next_call": build_next_call("invoke_skill", {"skill_name": skill}),
    },
  }


@dataclass(frozen=True)
class _SpawningTurn:
  """The admitted scope a fork keeps from the turn that spawned it."""

  context: ParentContext | None
  root_turn: admission.RootTurnAdmission | None


class _BoundaryEventLogProjection:
  """Sanitize dispatcher-owned durable events while preserving log reads."""

  def __init__(self, owner: "ToolDispatcher") -> None:
    self._owner = owner

  def append(self, event: dict[str, Any]) -> Any | None:
    return self._owner._append_event(event)

  def __getattr__(self, name: str) -> Any:
    event_log = self._owner._event_log
    if event_log is None:
      raise AttributeError(name)
    return getattr(event_log, name)


class ResearchFileActivityOwnerUnavailable(RuntimeError):
  """A tool requested research-file activity before its run owner was bound."""

  code = "research_file_activity_owner_unavailable"
  retryable = False


@dataclass(frozen=True)
class AdmittedApprovedBinding:
  binding: ExecutableApprovalBinding
  decision: PolicyApprovalRequest
  context: Any
  registry_scope: DeclaredRegistryScope
  dispatch_context: Mapping[str, Any]
  completed: ToolResult | None


@dataclass(frozen=True)
class _ParentDecidedExecutor:
  dispatcher: ToolDispatcher
  continuation: Mapping[str, Any]
  # The parent's claim for this one call, spent by its single send.
  attempt: _ParentClaimedAttempt = field(
    default_factory=_ParentClaimedAttempt, repr=False,
  )

  async def admit_approved_binding(
    self, *, approval_id: str, job_id: str, tool_call_id: str, nonce: str,
  ) -> tuple[AdmittedApprovedBinding | None, dict[str, Any] | None]:
    return await self.dispatcher._admit_parent_decided_call(
      approval_id=approval_id,
      continuation=self.continuation, job_id=job_id,
      tool_call_id=tool_call_id, nonce=nonce,
    )

  async def execute_admitted_binding(
    self, admitted: AdmittedApprovedBinding, *,
    abort_event: asyncio.Event | None,
    on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
  ) -> ToolResult:
    return await self.dispatcher._execute_parent_admitted_binding(
      admitted, continuation=self.continuation, attempt=self.attempt,
      abort_event=abort_event,
      on_executed_prepared_call=on_executed_prepared_call,
    )


class ToolDispatcher:
  """Route tool calls to local handlers or MCP servers.

  The dispatcher is the policy boundary between model output and real tool
  execution. For each tool call it can:

  1. run interceptors
  2. request human approval
  3. execute a local Python handler
  4. fall back to an MCP server tool
  5. return structured warnings or errors
  """

  def __init__(
    self,
    mcp_client: "McpClientManager",
    local_tool_handlers: Dict[str, LocalToolHandler] | None = None,
    needs_approval: Callable[..., bool] | None = None,
    event_log: EventLog | None = None,
    approval_key_qualifier: ApprovalKeyQualifier | None = None,
    interceptors: Sequence[ToolInterceptor] | None = None,
    session_id: str = "",
    mcp_session_inject_servers: set[str] | None = None,
    mcp_meta_inject_servers: frozenset[str] | None = None,
    identity: DispatchIdentity | None = None,
    user_id: str | None = None,
    risk_user_id: int | None = None,
    channel: str | None = None,
    role: str | None = None,
    credentials_resolver_active: bool = False,
    session: Any | None = None,
    approval_route: ApprovalRoute = NO_APPROVAL_ROUTE,
    get_tool_definitions: Callable[[], list[dict[str, Any]]] | None = None,
    allowed_mcp_tools_by_server: Mapping[str, AbstractSet[str]] | None = None,
    commercial_work_start: Any | None = None,
    commercial_irreversible_recheck: Callable[[Any], None] | None = None,
    commercial_mcp_servers: frozenset[str] | None = None,
    local_tool_class_resolver: Callable[[str], ToolClass] | None = None,
    local_catalog_action_resolver: Callable[[str], Any | None] | None = None,
    plan_validator: Callable[..., Mapping[str, Any]] | None = None,
    plan_review_renderer: Callable[..., dict[str, Any]] | None = None,
    tool_registration_catalog: ToolRegistrationCatalog | None = None,
    tool_policy_implementations: ToolPolicyImplementationRegistry | None = None,
    input_preparation_context_factory: (
      Callable[[ToolRegistrationDeclaration], object | None] | None
    ) = None,
    redaction_context_factory: (
      Callable[[ToolRegistrationDeclaration], object | None] | None
    ) = None,
    *,
    capability_bind: CapabilityBind,
    run_context: RunContext,
    # A sealed child's refusal of a call before its handler or scope is read
    # (an on-demand tool not yet loaded): the typed error to return, or None.
    call_gate: Callable[[str], Mapping[str, Any] | None] | None = None,
  ) -> None:
    self._mcp = mcp_client
    self._capability_bind = capability_bind
    self._local = local_tool_handlers or {}
    self._plan_validator = plan_validator
    self._plan_review_renderer = plan_review_renderer
    if (local_tool_class_resolver is None) != (
      local_catalog_action_resolver is None
    ):
      raise ValueError(
        "local tool class and catalog action resolvers must be provided together"
      )
    if local_tool_class_resolver is not None and session is not None:
      raise ValueError(
        "caller-owned local tool policy is available only without a host session"
      )
    self._local_tool_classes: dict[str, ToolClass] | None = None
    self._local_catalog_actions: dict[str, Any | None] | None = None
    if (tool_registration_catalog is None) != (
      tool_policy_implementations is None
    ):
      raise ValueError(
        "tool registration catalog and policy implementations must be provided together"
      )
    self._tool_registration_catalog = (
      validate_tool_registration_catalog(tool_registration_catalog)
      if tool_registration_catalog is not None
      else None
    )
    if (
      tool_policy_implementations is not None
      and type(tool_policy_implementations)
      is not ToolPolicyImplementationRegistry
    ):
      raise TypeError(
        "tool_policy_implementations must be an exact ToolPolicyImplementationRegistry"
      )
    if tool_policy_implementations is not None:
      assert self._tool_registration_catalog is not None
      tool_policy_implementations.validate_catalog(
        self._tool_registration_catalog
      )
    if (
      input_preparation_context_factory is not None
      and not callable(input_preparation_context_factory)
    ):
      raise TypeError("input_preparation_context_factory must be callable")
    if (
      input_preparation_context_factory is not None
      and tool_policy_implementations is None
    ):
      raise ValueError(
        "input preparation context requires registered policy implementations"
      )
    if (
      redaction_context_factory is not None
      and not callable(redaction_context_factory)
    ):
      raise TypeError("redaction_context_factory must be callable")
    if (
      redaction_context_factory is not None
      and tool_policy_implementations is None
    ):
      raise ValueError(
        "redaction context requires registered policy implementations"
      )
    if (
      self._tool_registration_catalog is not None
      and redaction_context_factory is None
    ):
      raise ValueError(
        "registered tool catalog requires a redaction context factory"
      )
    self._tool_policy_implementations = tool_policy_implementations
    self._input_preparation_context_factory = (
      input_preparation_context_factory
    )
    self._redaction_context_factory = redaction_context_factory
    self._prepared_tool_input_redactor = (
      self._redact_catalogless_prepared_tool_input
      if self._tool_registration_catalog is None
      else self._redact_registered_prepared_tool_input
    )
    self._raw_history_input_redactor = (
      self._redact_catalogless_raw_history_input
      if self._tool_registration_catalog is None
      else self._redact_registered_raw_history_input
    )
    if (
      local_tool_class_resolver is not None
      and local_catalog_action_resolver is not None
    ):
      local_tool_classes: dict[str, ToolClass] = {}
      local_catalog_actions: dict[str, Any | None] = {}
      for local_tool_name, local_handler in self._local.items():
        tool_class = local_tool_class_resolver(local_tool_name)
        if type(tool_class) is not str or tool_class not in _TOOL_CLASSES:
          raise ValueError(
            f"invalid local tool class for {local_tool_name!r}: {tool_class!r}"
          )
        catalog_action = local_catalog_action_resolver(local_tool_name)
        self._planned_handler_hooks(
          local_tool_name,
          local_handler,
          catalog_action=catalog_action,
        )
        local_tool_classes[local_tool_name] = tool_class
        local_catalog_actions[local_tool_name] = catalog_action
      self._local_tool_classes = local_tool_classes
      self._local_catalog_actions = local_catalog_actions
    self._needs_approval = self._normalize_needs_approval(needs_approval)
    self._event_log = event_log
    self._boundary_event_log = _BoundaryEventLogProjection(self)
    self._approval_key_qualifier = approval_key_qualifier
    self._interceptors: Sequence[ToolInterceptor] = list(interceptors or [])
    self._session_id = session_id
    self._mcp_session_inject_servers = mcp_session_inject_servers or set()
    self._mcp_meta_inject_servers = mcp_meta_inject_servers or frozenset()
    if identity is not None:
      # D-B6-1: one identity value, not five arguments assembled per call
      # site. Passing both would let the two disagree, so it is refused.
      if (
        session is not None
        or user_id is not None
        or risk_user_id is not None
        or channel is not None
        or credentials_resolver_active
      ):
        raise ValueError(
          "dispatch identity supersedes the separate identity arguments"
        )
      if not isinstance(identity, DispatchIdentity):
        raise TypeError("dispatcher identity must be a DispatchIdentity")
      session = identity.session
      user_id = identity.user_id
      risk_user_id = identity.risk_user_id
      channel = identity.channel
      credentials_resolver_active = identity.credentials_resolver_active
    self._identity = identity
    self._spawning_turn: _SpawningTurn | None = None
    self._execution_identity = (
      identity.execution if identity is not None else None
    )
    self._user_id = user_id
    self._risk_user_id = risk_user_id
    self._channel = channel
    self._role = resolve_effective_role(role)
    self._credentials_resolver_active = credentials_resolver_active
    self._approval_route = approval_route
    # Execution identity owns auth, source-pack state and tool calls. The
    # approval route independently owns the ledger and decision queue, which
    # can belong to the parent of this executing session.
    self._source_pack_session = session
    self._session = session
    self._run_context = run_context
    self._research_file_activity_owner = self._refuse_unbound_research_file_activity
    self._get_tool_definitions = get_tool_definitions
    self._call_gate = call_gate
    self._commercial_work_start = commercial_work_start
    self._commercial_irreversible_recheck = commercial_irreversible_recheck
    self._commercial_mcp_servers = commercial_mcp_servers or frozenset()
    self._secret_boundary = SecretBoundary()
    if allowed_mcp_tools_by_server is None:
      self._allowed_mcp_tools_by_server = None
    elif isinstance(allowed_mcp_tools_by_server, Mapping):
      # Kept by reference, never copied: the interactive scope is a live
      # derivation over the session's activation fold (T3-I12), and a snapshot
      # here would re-open the desync the fold closes.
      self._allowed_mcp_tools_by_server = allowed_mcp_tools_by_server
    else:
      self._allowed_mcp_tools_by_server = {
        str(server_name): {str(tool_name) for tool_name in tool_names}
        for server_name, tool_names in allowed_mcp_tools_by_server.items()
      }

  @property
  def _approval_store(self) -> _ToolDispatcherApprovalAuthority | None:
    """The durable ledger the admitted route owns, if it owns one."""

    return route_store(self._approval_route)

  def _durable_business_model_store(self) -> ToolDispatcherApprovalStore:
    """Return the ledger admitted for the prepared BusinessModel path."""

    ledger = route_ledger(self._approval_route)
    if ledger is not None:
      return ledger.store
    raise TrustedToolPlanError(
      "prepared BusinessModel lifecycle requires durable local approval custody"
    )

  @property
  def _approval_policy(
    self,
  ) -> _approval_lifecycle_helpers.ApprovalLifecyclePolicy | None:
    """The opaque policy handle the admitted route owns, if it owns one."""

    return route_policy(self._approval_route)

  @property
  def session(self) -> Any | None:
    return self._session

  def replace_capability_bind(
    self, bind: CapabilityBind | BoundCapabilityExecution,
  ) -> None:
    """Install a sibling bind, or an authorized seat-to-user execution."""
    if isinstance(bind, BoundCapabilityExecution):
      execution = bind
      bind = execution.bind
    else:
      execution = None
    current = self._capability_bind
    same_authority = (
      bind.capability_id == current.capability_id
      and bind.run_mode == current.run_mode
    )
    if execution is not None:
      resolver = execution.resolver
      tenant_id = (
        self._execution_identity.tenant_id
        if self._execution_identity is not None
        else getattr(self._session, "tenant_id", None)
      )
      work_start = self._commercial_work_start
      if not (
        same_authority
        and current.credential_principal == "service"
        and bind.credential_principal == "user"
        and parse_user_key_handle_id(bind.credential_ref) == (self._risk_user_id, bind.provider)
        and resolver is not None
        and resolver.risk_user_id == self._risk_user_id
        and resolver.auth_context.actor_id == self._user_id
        and resolver.auth_context.tenant_id == tenant_id
        and (
          work_start is None
          or work_start.authorization.credential_principal == "user"
        )
        and (
          resolver.commercial_work_authorization is None
          or resolver.commercial_work_authorization.credential_principal == "user"
        )
      ):
        raise ValueError("replacement capability bind changes execution authority")
      execution.validate()
      resolver.authorize_bind(bind)
    elif not same_authority or bind.credential_principal != current.credential_principal:
      raise ValueError("replacement capability bind changes execution authority")
    self._capability_bind = bind

  def local_tool_handlers(self) -> Mapping[str, LocalToolHandler]:
    """The configured local handlers, as rebound for the current job."""

    return self._local

  def bind_secret_boundary(self, boundary: SecretBoundary) -> None:
    """Bind lifecycle-local secret knowledge supplied by the owning runner."""

    if not isinstance(boundary, SecretBoundary):
      raise TypeError("dispatcher secret boundary must be SecretBoundary")
    self._secret_boundary = boundary

  def bind_research_file_activity_owner(
    self, ensure_activity: Callable[[Path, int], bool]
  ) -> None:
    """Project the constructed runner's one research activity operation."""

    self._research_file_activity_owner = ensure_activity

  def _ensure_research_file_activity(
    self, workspace_dir: Path, research_file_id: int
  ) -> bool:
    return self._research_file_activity_owner(workspace_dir, research_file_id)

  @staticmethod
  def _refuse_unbound_research_file_activity(
    _workspace_dir: Path, _research_file_id: int
  ) -> bool:
    raise ResearchFileActivityOwnerUnavailable(
      "research-file activity requires the constructed run's activity owner"
    )

  @property
  def run_context(self) -> RunContext:
    """The current declaration bound to this dispatcher."""

    return self._run_context

  def rebind_run_context(self, run_context: RunContext) -> None:
    """Install the new declaration after an inline skill activates its run."""

    self._run_context = run_context

  @property
  def plan_validator(self) -> Callable[..., Mapping[str, Any]] | None:
    """Identity authority inherited by delegated dispatchers."""
    return self._plan_validator

  @property
  def plan_review_renderer(self) -> Callable[..., dict[str, Any]] | None:
    """Product review projection inherited with its plan validator."""
    return self._plan_review_renderer

  def capture_spawning_turn(self) -> _SpawningTurn:
    """Capture the submitting turn before a fork worker can be scheduled."""
    return _SpawningTurn(
      context=self._executing_context(),
      root_turn=self._executing_root_turn(),
    )

  def fork_child(
    self,
    *,
    event_log: EventLog,
    session_id: str,
    capability_bind: CapabilityBind,
    spawning_turn: _SpawningTurn,
    identity: DispatchIdentity | None,
    session: GatewaySession | None,
    approval_route: ApprovalRoute | None,
    local_handler_scopes: Mapping[
      str, Callable[[LocalToolHandler], LocalToolHandler]
    ] | None = None,
    extra_local_handlers: Mapping[str, LocalToolHandler] | None = None,
    excluded_tools: AbstractSet[str] | Sequence[str] | None = None,
    call_gate: Callable[[str], Mapping[str, Any] | None] | None = None,
  ) -> "ToolDispatcher":
    """Return the dispatcher a fork child runs on.

    The clone records its boundary events in ``event_log`` under
    ``session_id``; the parent's log and session are untouched. Each
    ``local_handler_scopes`` entry replaces that stock local handler with
    ``scope(stock)``. A fork narrows what its parent already dispatches
    locally; it never adds a route the parent lacks, so a missing stock
    handler raises ``KeyError``. The clone keeps the spawning turn's admitted
    job context and root-turn admission: a later turn on the same session
    moves the session's, never the fork's.
    An independently admitted child identity takes precedence over that
    inherited scope and never links its calls to the parent's root turn.
    The fork dispatcher carries the bind of the execution the fork runs,
    so a rotation re-binds runner and dispatcher as one object. A fork runs
    under this dispatcher's credential mode, whatever the child identity
    carries: it never makes a weaker MCP identity check than its parent.
    Its call gate is the fork's own ceiling, never a closure over its parent's
    mutable sealed tool set.
    """

    local = dict(self._local)
    for tool_name, scope in (local_handler_scopes or {}).items():
      stock = local.get(tool_name)
      if not callable(stock):
        raise KeyError(tool_name)
      local[tool_name] = scope(stock)
    for tool_name, handler in (extra_local_handlers or {}).items():
      local[tool_name] = handler
    for excluded in (excluded_tools or ()):
      local.pop(excluded, None)
    clone = copy.copy(self)
    clone._local = local
    clone._call_gate = call_gate
    clone._event_log = event_log
    clone._session_id = session_id
    clone._capability_bind = capability_bind
    clone._boundary_event_log = _BoundaryEventLogProjection(clone)
    clone._spawning_turn = spawning_turn
    if identity is not None:
      clone._identity = replace(
        identity, credentials_resolver_active=self._credentials_resolver_active,
      )
      clone._execution_identity = identity.execution
      clone._user_id = identity.user_id
      clone._risk_user_id = identity.risk_user_id
      clone._channel = identity.channel
      clone._session = session
      clone._source_pack_session = session
      clone._approval_route = cast(ApprovalRoute, approval_route)
    return clone

  def _append_event(self, event: dict[str, Any]) -> Any | None:
    if self._event_log is None:
      return None
    projected = sanitize_boundary_value(
      event,
      sink="dispatcher_event",
      boundary=self._secret_boundary,
    )
    if not isinstance(projected, dict):
      projected = {
        "type": "dispatcher_boundary_failure",
        "message": SANITIZATION_FAILED,
      }
    return self._event_log.append(projected)

  @property
  def mcp_client(self) -> "McpClientManager":
    return self._mcp

  def bind_tool_definitions(
    self,
    definitions: Sequence[Mapping[str, Any]] | Callable[[], Sequence[Mapping[str, Any]]],
  ) -> None:
    """Bind a catalog snapshot or a live catalog owner."""
    if callable(definitions):
      self._get_tool_definitions = lambda: [dict(item) for item in definitions()]
    else:
      items = cast(list[dict[str, Any]], list(definitions))
      self._get_tool_definitions = lambda: list(items)

  def get_tool_definitions(self) -> list[dict[str, Any]]:
    """Return the exact tool catalog enforced by this dispatcher."""
    if self._get_tool_definitions is not None:
      return list(self._get_tool_definitions())
    if self._mcp is not None:
      return list(self._mcp.get_tool_definitions())
    return []

  def ensure_gateway_local_tool_handler(self, tool_name: str) -> bool:
    return _skill_tool_helpers.ensure_gateway_local_tool_handler(
      tool_name,
      local_handlers=self._local,
      session=self._session,
      current_skill_fn=current_skill,
    )

  def _active_local_tool_schema(
    self,
    tool_name: str,
  ) -> tuple[Mapping[str, Any] | None, Dict[str, Any] | None]:
    return _active_local_tool_schema_helper(self._get_tool_definitions, tool_name)

  @staticmethod
  def _json_type_name(value: Any) -> str:
    return _json_type_name_helper(value)

  @classmethod
  def _matches_json_type(cls, value: Any, expected_type: Any) -> bool:
    return _matches_json_type_helper(value, expected_type)

  @classmethod
  def _format_expected_type(cls, expected_type: Any) -> str:
    return _format_expected_type_helper(expected_type)

  def _tool_input_schema_error(
    self,
    tool_name: str,
    *,
    message: str,
    details: Dict[str, Any],
  ) -> Dict[str, Any]:
    return _tool_input_schema_error_helper(tool_name, message=message, details=details)

  def _validate_against_local_schema(
    self,
    tool_name: str,
    tool_input: Any,
    schema: Mapping[str, Any],
  ) -> Dict[str, Any] | None:
    return _validate_against_local_schema_helper(
      tool_name,
      tool_input,
      schema,
      json_type_name_fn=self._json_type_name,
      matches_json_type_fn=self._matches_json_type,
      format_expected_type_fn=self._format_expected_type,
      tool_input_schema_error_fn=self._tool_input_schema_error,
    )

  def _validate_local_tool_input(
    self,
    tool_call_id: str,
    tool_name: str,
    tool_input: Any,
  ) -> Dict[str, Any] | None:
    return _validate_local_tool_input_helper(
      tool_call_id,
      tool_name,
      tool_input,
      local_tool_handlers=self._local,
      get_tool_definitions=self._get_tool_definitions,
      event_log=(
        self._boundary_event_log
        if self._event_log is not None
        else None
      ),
      active_local_tool_schema_fn=self._active_local_tool_schema,
      validate_against_local_schema_fn=self._validate_against_local_schema,
    )

  async def _run_interceptors(
    self,
    tool_call_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
  ) -> InterceptResult:
    return await _run_interceptors_helper(
      tool_call_id,
      tool_name,
      tool_input,
      interceptors=self._interceptors,
      event_log=(
        self._boundary_event_log
        if self._event_log is not None
        else None
      ),
      session_id=self._session_id,
      log=log,
    )

  @staticmethod
  def _catalog_action(tool_name: str) -> Any | None:
    """Read the embedding application's explicitly bound action catalog."""
    policy = load_server_policy_module()
    resolver = getattr(policy, "catalog_action_for_tool", None)
    return resolver(tool_name) if resolver is not None else None

  def _resolved_catalog_action(self, tool_name: str) -> Any | None:
    if self._local_catalog_actions is not None and tool_name in self._local:
      return self._local_catalog_actions[tool_name]
    return self._catalog_action(tool_name)

  @staticmethod
  def _catalog_planning_identity(tool_name: str) -> str | None:
    """Read the one authoritative action catalog; never infer from a handler."""

    action = ToolDispatcher._catalog_action(tool_name)
    return None if action is None else action.planning_identity

  @staticmethod
  def _planned_handler_hooks(
    tool_name: str,
    handler: LocalToolHandler,
    *,
    catalog_action: Any = _CATALOG_ACTION_UNSET,
  ) -> tuple[str, Callable[..., Any], Callable[..., Any]] | None:
    action = (
      ToolDispatcher._catalog_action(tool_name)
      if catalog_action is _CATALOG_ACTION_UNSET
      else catalog_action
    )
    required_identity = None if action is None else action.planning_identity
    identity_marker = getattr(handler, "PLANNING_IDENTITY", None)
    planner = getattr(handler, "plan_change", None)
    executor = getattr(handler, "execute_prepared_change", None)
    if (
      identity_marker is None
      and not callable(planner)
      and not callable(executor)
    ):
      if required_identity is not None:
        raise TrustedToolPlanError(
          f"catalogued exact-write tool {tool_name!r} lost its planning hooks"
        )
      return None
    if (
      identity_marker is None
      or not callable(planner)
      or not callable(executor)
    ):
      raise TrustedToolPlanError(
        "planned local handler must declare identity, planner, and exact executor"
      )
    if identity_marker not in {"change_set", "reviewed_change_binding"}:
      raise TrustedToolPlanError(
        f"unsupported planning identity: {identity_marker!r}"
      )
    if required_identity is not None and identity_marker != required_identity:
      raise TrustedToolPlanError(
        f"handler planning identity for {tool_name!r} differs from ACTION_CATALOG"
      )
    return str(identity_marker), planner, executor

  async def _plan_local_write(
    self,
    hooks: tuple[str, Callable[..., Any], Callable[..., Any]],
    tool_input: Dict[str, Any],
    *,
    call_index: int,
    tool_ctx: ToolExecutionContext,
    own_prepared: Callable[[Any], None] | None = None,
  ) -> tuple[TrustedToolPlan, Callable[..., Any]]:
    if self._plan_validator is None:
      raise TrustedToolPlanError("planned local handler requires an identity validator")
    identity_source, planner, executor = hooks
    planned = planner(tool_input, call_index=call_index, tool_ctx=tool_ctx)
    if inspect.isawaitable(planned):
      planned = await planned
    if type(planned) is not tuple or len(planned) != 2:
      raise TrustedToolPlanError(
        "planned local handler must return exactly (identity, prepared_payload)"
      )
    identity, prepared = planned
    if own_prepared is not None:
      own_prepared(prepared)
    trusted_plan = TrustedToolPlan.create(
      identity_source=identity_source,
      identity=identity,
      prepared=prepared,
      validator=self._plan_validator,
      review_renderer=self._plan_review_renderer,
    )
    tool_ctx.trusted_plan = trusted_plan
    return trusted_plan, executor

  def _owner_failure_error(
    self,
    tool_name: str,
    tool_input: Mapping[str, Any],
    exc: Exception,
    *,
    code: str,
    tool_call_id: str,
  ) -> dict[str, Any]:
    """The owner's own failure, carried to the agent rather than renamed.

    A planner or local tool that raised instead of returning a coded refusal still
    said what failed: its exception type and message (redacted at this boundary),
    the owner's code, field, fix and ``next_call`` when the exception carries them.
    A pydantic ``ValidationError`` is a stored model the owner constructed and its
    own schema rejected: it names the model and the dotted field of its first
    error. Absent the owner's own ``next_call``, the next call is this call again
    with the named field repaired. ``code`` names the stage that failed.

    An exception that names neither a field nor a ``next_call`` is an unexpected
    implementation failure: the same call is not offered again, the failure is marked
    ``retryable: False`` and carries this call's ``tool_call_id``, the identity
    ``research`` routes give as ``request_id``.
    """
    raw_data = getattr(exc, "data", None)
    data: Mapping[str, Any] = raw_data if isinstance(raw_data, Mapping) else {}
    error_type = type(exc).__name__
    reason = self._secret_boundary.redact_text(str(exc)).strip() or error_type
    field = getattr(exc, "field", None) or data.get("field")
    model: str | None = None
    if isinstance(exc, ValidationError):
      model = exc.title
      first = exc.errors(include_input=False)[:1]
      field = ".".join(str(part) for part in first[0]["loc"]) if first else None
    owner_code = getattr(exc, "code", None)
    fix = getattr(exc, "fix", None) or data.get("fix")
    next_call = getattr(exc, "next_call", None) or data.get("next_call")
    field_name = field if isinstance(field, str) and field else None
    unexpected = field_name is None and not isinstance(next_call, Mapping)
    if isinstance(next_call, Mapping):
      repair: dict[str, Any] = {"next_call": dict(next_call)}
    elif field_name is not None:
      repair = {
        "next_call": build_next_call(tool_name, copy.deepcopy(dict(tool_input)))
      }
    else:
      repair = {}
    return {
      "code": code,
      "message": f"Tool '{tool_name}' raised {error_type}: {reason}",
      # ``error.data`` is where the model reads a refusal's repair facts.
      "data": {
        "error_type": error_type,
        "reason": reason,
        "field": field_name,
        **({"model": model} if model else {}),
        **({"owner_code": owner_code} if isinstance(owner_code, str) else {}),
        **({"fix": self._secret_boundary.redact_text(fix)} if isinstance(fix, str) else {}),
        **({"retryable": False, "tool_call_id": tool_call_id} if unexpected else {}),
        **repair,
      },
    }

  @staticmethod
  def _prepared_business_model_authorization(
    tool_name: str,
    trusted_plan: TrustedToolPlan,
  ) -> dict[str, Any] | None:
    if tool_name != "fms_persist_business_model":
      return None
    gateway_prepared = trusted_plan.prepared
    outer_prepared = getattr(gateway_prepared, "prepared", None)
    completion = getattr(outer_prepared, "completion", None)
    finalizer = getattr(completion, "finalizer", None)
    prepared_accept = getattr(finalizer, "prepared_accept", None)
    serializer = getattr(prepared_accept, "to_canonical_bytes", None)
    if prepared_accept is None or not callable(serializer):
      # Blocked/non-success verdicts intentionally carry no accepted business
      # model. They still execute through the generic exact-plan lifecycle;
      # only an actual accept is eligible for the stronger durable replay row.
      if (
        finalizer is None
        and prepared_accept is None
        and hasattr(completion, "projection")
      ):
        return None
      raise TrustedToolPlanError(
        "business-model exact plan lost its immutable accept payload"
      )
    prepared_bytes = serializer()
    if not isinstance(prepared_bytes, bytes):
      raise TrustedToolPlanError("business-model prepared payload is not bytes")
    return {
      "caller_kind": prepared_accept.caller_kind,
      "user_scope": prepared_accept.user_scope,
      "idempotency_locator": prepared_accept.idempotency_locator,
      "intent_digest": prepared_accept.intent_digest,
      "prepared_payload": prepared_bytes,
      "prepared_payload_digest": hashlib.sha256(prepared_bytes).hexdigest(),
      "change_set_id": trusted_plan.change_set_id,
      "change_hash": trusted_plan.change_hash,
      "base_vector_hash": trusted_plan.base_vector_hash,
    }

  def _new_tool_execution_context(
    self,
    *,
    tool_call_id: str,
    tool_name: str,
    qualifier: str,
    abort_event: asyncio.Event | None,
    skill_run_id: str | None,
    step_id: str | None,
    workspace_dir: str | None,
    batch_id: int | str | None,
    registry_scope: DeclaredRegistryScope,
  ) -> ToolExecutionContext:
    run_context = self._resolve_run_context()
    # An autonomous session names its physical control run and, for a jobs-store
    # run, its durable job: every call in it (a ``run_agent`` child's included,
    # which dispatches on its parent's session) binds those, so a build ledger row
    # carries the job, the control run, and the call. An interactive session names
    # neither, so a top-level skill run stays its own binding.
    enclosing_control_run_id = _scope_text(
      getattr(self._session, "autonomous_control_run_id", None)
    )
    enclosing_jobs_store_job_id = _scope_text(
      getattr(self._session, "autonomous_jobs_store_job_id", None)
    )
    return ToolExecutionContext(
      registry_scope=replace(registry_scope),
      tool_call_id=tool_call_id,
      tool_name=tool_name,
      event_log=(
        self._boundary_event_log
        if self._event_log is not None
        else None
      ),
      resolved_qualifier=qualifier,
      abort_event=abort_event,
      skill_run_id=skill_run_id,
      job_id=(
        enclosing_jobs_store_job_id
        or getattr(run_context, "job_id", None)
        or skill_run_id
        or run_context.run_id
      ),
      step_id=step_id,
      workspace_dir=workspace_dir,
      batch_id=batch_id,
      request_id=run_context.request_id,
      run_id=enclosing_control_run_id or run_context.run_id,
      user_id=run_context.user_id,
      profile=run_context.profile,
      profile_name=run_context.profile_name,
      capability_bind=self._capability_bind,
      ui_blocks_run=run_context.ui_blocks_run,
      redact_text=self._secret_boundary.redact_text,
      research_file_activity_owner=self._ensure_research_file_activity,
    )

  async def dispatch(
    self,
    tool_call_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    *,
    call_index: int = 0,
    advertised_tool_names: AbstractSet[str] | None = None,
    abort_event: asyncio.Event | None = None,
    skill_run_id: str | None = None,
    step_id: str | None = None,
    workspace_dir: str | None = None,
    batch_id: int | str | None = None,
    capture_readable_resource_snapshot: bool = False,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: (
      Callable[[PreparedToolCall], None] | None
    ) = None,
  ) -> ToolResult:
    """Execute one tool call while owning any private planning snapshot."""
    if type(allow_uncertain_mcp_replay) is not bool:
      raise TypeError("allow_uncertain_mcp_replay must be an exact bool")
    try:
      prepared_call = self.prepare_tool_call(
        tool_name,
        tool_input,
      )
    except ToolInputPreparationError as exc:
      return None, exc.materialize_error()
    except Exception as exc:
      log.error(
        "Tool input preparation failed for %s | exception_type=%s",
        tool_name,
        type(exc).__name__,
      )
      return None, {
        "code": "tool_input_preparation_failed",
        "message": f"Tool '{tool_name}' input could not be prepared for dispatch.",
      }
    return await self.dispatch_prepared(
      tool_call_id,
      tool_name,
      prepared_call,
      call_index=call_index,
      advertised_tool_names=advertised_tool_names,
      abort_event=abort_event,
      skill_run_id=skill_run_id,
      step_id=step_id,
      workspace_dir=workspace_dir,
      batch_id=batch_id,
      capture_readable_resource_snapshot=capture_readable_resource_snapshot,
      allow_uncertain_mcp_replay=allow_uncertain_mcp_replay,
      on_executed_prepared_call=on_executed_prepared_call,
    )

  def prepare_tool_call(
    self,
    tool_name: str,
    tool_input: Mapping[str, Any],
  ) -> PreparedToolCall:
    """Prepare one immutable call before redaction, approval, and retry."""

    forged = dispatcher_only_keys_in(tool_input)
    if forged:
      raise ToolInputPreparationError({
        "code": DISPATCHER_ONLY_KEY_CODE,
        "message": dispatcher_only_key_message(tool_name, forged),
      })
    tool_input = self._coerce_stringified_json_fields(tool_name, dict(tool_input))
    tool_input = self._apply_research_scope_default(tool_name, tool_input)

    if (
      tool_name not in self._local
      and self._mcp.is_mcp_tool(tool_name)
      and callable(getattr(self._mcp, "uses_registered_tool_catalog", None))
      and self._mcp.uses_registered_tool_catalog()
    ):
      return self._mcp.prepare_registered_tool_input(
        tool_name,
        tool_input,
        self._portfolio_dispatch_scope(),
      )
    declaration = self._registered_code_declaration(tool_name)
    if declaration is not None:
      registry = self._tool_policy_implementations
      context_factory = self._input_preparation_context_factory
      if registry is None or context_factory is None:
        raise RuntimeError(
          "registered code input-preparation runtime is not configured"
        )
      return registry.execute_input_preparation(
        declaration.semantics.input_preparation_policy,
        InputPreparationCall(
          declaration.identity,
          tool_input,
          context_factory(declaration),
        ),
      )
    return PreparedToolCall(
      self.resolve_effective_tool_input(tool_name, dict(tool_input))
    )

  async def prepare_tool_call_async(
    self,
    tool_name: str,
    tool_input: Mapping[str, Any],
  ) -> PreparedToolCall:
    """Prepare through the async entry point shared by runners and bridges."""
    return self.prepare_tool_call(tool_name, tool_input)

  def _registered_code_declaration(
    self,
    tool_name: str,
  ) -> ToolRegistrationDeclaration | None:
    if tool_name != "code_execute" or tool_name not in self._local:
      return None
    declaration = self.registered_tool_declaration(tool_name)
    if declaration is None:
      return None
    if declaration.identity.route_kind != "local_handler":
      raise RuntimeError(
        "registered code_execute route must be an exact local_handler"
      )
    if (
      declaration.semantics.input_preparation_policy.policy_id
      != "code-execution-backend"
    ):
      raise RuntimeError(
        "registered code_execute route lacks exact backend preparation"
      )
    return declaration

  def registered_tool_declaration(
    self,
    tool_name: str,
  ) -> ToolRegistrationDeclaration | None:
    """Resolve one exact installed local or live MCP declaration."""

    catalog = self._tool_registration_catalog
    if catalog is None:
      return None
    if tool_name in self._local:
      try:
        return catalog.by_identity(RegisteredToolIdentity(
          route_kind="local_handler",
          logical_server_id=None,
          logical_name=tool_name,
        ))
      except LookupError:
        return None
    if (
      not self._mcp.is_mcp_tool(tool_name)
      or not callable(getattr(self._mcp, "uses_registered_tool_catalog", None))
      or not self._mcp.uses_registered_tool_catalog()
    ):
      return None
    if TYPE_CHECKING:
      get_descriptor = self._mcp.get_registered_mcp_tool_descriptor
    else:
      get_descriptor = getattr(
        self._mcp,
        "get_registered_mcp_tool_descriptor",
        None,
      )
    if not callable(get_descriptor):
      raise RuntimeError("registered MCP descriptor lookup is not configured")
    try:
      live_declaration = get_descriptor(tool_name).declaration
    except UnknownRegisteredMcpToolDescriptorError:
      live_declaration = self._declared_down_tool_declaration(tool_name)
      if live_declaration is None:
        raise
    declaration = validate_tool_registration_declaration(live_declaration)
    if catalog.by_identity(declaration.identity) != declaration:
      raise RuntimeError(
        "live registered MCP declaration does not match dispatcher catalog"
      )
    return declaration

  def redact_prepared_tool_input(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> dict[str, object]:
    """Redact through the live route, or generically when no route is active."""

    if type(prepared_call) is not PreparedToolCall:
      raise TypeError("prepared_call must be an exact PreparedToolCall")
    return self._prepared_tool_input_redactor(tool_name, prepared_call)

  def redact_raw_tool_input_for_history(
    self,
    tool_name: str,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]:
    """Project raw provider input through the construction-selected owner."""

    return self._raw_history_input_redactor(tool_name, tool_input)

  @staticmethod
  def _redact_catalogless_prepared_tool_input(
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> dict[str, object]:
    from .runner_tool_audit import redact_tool_input_for_event

    return redact_tool_input_for_event(
      tool_name,
      prepared_call.materialize_input(),
    )

  @staticmethod
  def _redact_catalogless_raw_history_input(
    tool_name: str,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]:
    from .runner_tool_audit import redact_tool_input_for_event

    return redact_tool_input_for_event(tool_name, dict(tool_input))

  def _redact_registered_prepared_tool_input(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> dict[str, object]:
    self.ensure_gateway_local_tool_handler(tool_name)
    if tool_name in self._local:
      declaration = self._required_registered_tool_declaration(tool_name)
      return self._redact_registered_declaration_input(
        declaration,
        prepared_call.materialize_input(),
      )
    if self._mcp.is_mcp_tool(tool_name):
      down_declaration = self._declared_down_tool_declaration(tool_name)
      if down_declaration is not None:
        return self._redact_registered_declaration_input(
          down_declaration,
          prepared_call.materialize_input(),
        )
      return self._mcp.redact_registered_tool_input(
        tool_name,
        prepared_call,
      )
    return self._redact_catalogless_prepared_tool_input(
      tool_name,
      prepared_call,
    )

  def _redact_registered_raw_history_input(
    self,
    tool_name: str,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]:
    self.ensure_gateway_local_tool_handler(tool_name)
    if tool_name not in self._local:
      down_declaration = self._declared_down_tool_declaration(tool_name)
      if down_declaration is not None:
        return self._redact_registered_declaration_input(
          down_declaration,
          tool_input,
        )
      return self._mcp.redact_registered_raw_tool_input(
        tool_name,
        tool_input,
      )
    declaration = self._required_registered_tool_declaration(tool_name)
    return self._redact_registered_declaration_input(
      declaration,
      tool_input,
    )

  def _redact_registered_declaration_input(
    self,
    declaration: ToolRegistrationDeclaration,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]:
    registry = cast(
      ToolPolicyImplementationRegistry,
      self._tool_policy_implementations,
    )
    context_factory = cast(
      Callable[[ToolRegistrationDeclaration], object | None],
      self._redaction_context_factory,
    )
    result = registry.execute_redaction(
      declaration.semantics.redaction_policy,
      RedactionCall(
        declaration.identity,
        tool_input,
        context_factory(declaration),
      ),
    )
    return result.materialize_input()

  def _declared_down_tool_declaration(
    self,
    tool_name: str,
  ) -> ToolRegistrationDeclaration | None:
    """The catalog declaration of a declared MCP tool whose server failed its
    startup connect: it has no live descriptor, so its history lines are redacted
    and its approval classified through the declaration, by this dispatcher's
    declaration-level owners."""
    if self._tool_registration_catalog is None:
      return None
    lookup = getattr(self._mcp, "get_declared_down_tool_declaration", None)
    if not callable(lookup):
      return None
    declaration = lookup(tool_name)
    if declaration is None:
      return None
    return validate_tool_registration_declaration(declaration)

  def _required_registered_tool_declaration(
    self,
    tool_name: str,
  ) -> ToolRegistrationDeclaration:
    catalog = cast(ToolRegistrationCatalog, self._tool_registration_catalog)
    if tool_name in self._local:
      return catalog.by_identity(RegisteredToolIdentity(
        route_kind="local_handler",
        logical_server_id=None,
        logical_name=tool_name,
      ))
    descriptor = self._mcp.get_registered_mcp_tool_descriptor(tool_name)
    declaration = validate_tool_registration_declaration(
      descriptor.declaration
    )
    if catalog.by_identity(declaration.identity) != declaration:
      raise RuntimeError(
        "live registered MCP declaration does not match dispatcher catalog"
      )
    return declaration

  def settle_tool_result(
    self,
    tool_name: str,
    dispatch_entry: DispatchEntry | None,
    result: Any,
    error: Mapping[str, Any] | None,
    semantic_error: Mapping[str, Any] | None = None,
    *,
    prepared_call: PreparedToolCall,
  ) -> ToolResultSettlement:
    """Settle outcome and sources through one route-owned policy mode."""

    declaration = self.registered_tool_declaration(tool_name)
    if declaration is None:
      return settle_catalogless_tool_result(
        entry=dispatch_entry,
        result=result,
        error=error,
        semantic_error=semantic_error,
      )
    outcome = self.settle_registered_outcome(
      declaration,
      result,
      error,
      semantic_error,
    )
    if outcome != OUTCOME_OK:
      return ToolResultSettlement(outcome=outcome)
    registry = self._tool_policy_implementations
    assert registry is not None
    sources = registry.execute_source_identity(
      declaration.semantics.source_identity_policy,
      SourceIdentityCall(
        declaration.identity,
        result,
        prepared_call.materialize_input(),
        tool_name,
      ),
    )
    return ToolResultSettlement(outcome=outcome, sources=sources.identities)

  def registered_outcomes_configured(self) -> bool:
    """Return whether this dispatcher was built with registered policy owners."""

    return self._tool_policy_implementations is not None

  def uses_registered_tool_catalog(self) -> bool:
    """Return whether this dispatcher owns registered tool policy."""

    return self._tool_registration_catalog is not None

  def settle_registered_outcome(
    self,
    declaration: ToolRegistrationDeclaration,
    result: Any,
    error: Mapping[str, Any] | None,
    semantic_error: Mapping[str, Any] | None = None,
  ) -> str:
    """Execute the outcome policy owned by one exact registered route."""

    registry = self._tool_policy_implementations
    if registry is None:
      raise RuntimeError("registered outcome implementations are not configured")
    return registry.execute_outcome(
      declaration.semantics.outcome_policy,
      OutcomeCall(result, error, semantic_error),
    )

  def settle_registered_addin_outcome(
    self,
    tool_name: str,
    result: Any,
    error: Mapping[str, Any] | None,
    semantic_error: Mapping[str, Any] | None = None,
  ) -> str:
    """Execute outcome semantics for one exact registered add-in route."""

    catalog = cast(ToolRegistrationCatalog, self._tool_registration_catalog)
    declaration = catalog.by_identity(RegisteredToolIdentity(
      route_kind="addin_relay",
      logical_server_id=None,
      logical_name=tool_name,
    ))
    return self.settle_registered_outcome(
      declaration,
      result,
      error,
      semantic_error,
    )

  def _registered_approval_declaration(
    self,
    tool_name: str,
  ) -> ToolRegistrationDeclaration | None:
    """Return the exact installed route declaration that owns approval."""

    return self.registered_tool_declaration(tool_name)

  @staticmethod
  def _approval_constraint(
    tool_name: str,
    declaration: ToolRegistrationDeclaration | None,
  ) -> ApprovalConstraint:
    """The constraint a call's registration states, read where the request is built."""

    if declaration is None:
      return resolve_approval_constraint(tool_name)
    return approval_constraint_for_mode(declaration.semantics.approval.mode)

  def registered_approval_requirement(
    self,
    declaration: ToolRegistrationDeclaration,
    prepared_call: PreparedToolCall,
    trusted_plan: TrustedToolPlan | None = None,
  ) -> tuple[bool, str | None]:
    """Return the owner's class decision and the registration's exact reuse key."""

    registry = self._tool_policy_implementations
    if registry is None:
      raise RuntimeError("registered approval runtime is not configured")
    if type(prepared_call) is not PreparedToolCall:
      raise TypeError("prepared_call must be an exact PreparedToolCall")

    policy = declaration.semantics.approval
    approval_required = needs_human_approval(
      declaration.semantics.effect,
      approval_constraint_for_mode(policy.mode),
    )
    if not approval_required or policy.cache_key is None:
      return approval_required, None
    return True, registry.execute_approval_cache_key(
      policy.cache_key,
      ApprovalCacheKeyCall(
        declaration.identity,
        prepared_call.prepared_input,
        prepared_call.exact_backend,
        (
          trusted_plan.approval_identity()
          if trusted_plan is not None
          else None
        ),
      ),
    )

  def registered_addin_declaration(
    self,
    tool_name: str,
  ) -> ToolRegistrationDeclaration | None:
    """Return the exact registered add-in declaration when configured."""

    return resolve_registered_addin_declaration(
      self._tool_registration_catalog,
      tool_name,
    )

  def required_registered_addin_declaration(
    self,
    tool_name: str,
  ) -> ToolRegistrationDeclaration:
    declaration = resolve_registered_addin_declaration(
      self._tool_registration_catalog,
      tool_name,
    )
    if declaration is None:
      raise LookupError(f"registered add-in tool not found: {tool_name}")
    return declaration

  def redact_registered_addin_tool_input(
    self,
    declaration: ToolRegistrationDeclaration,
    prepared_call: PreparedToolCall,
  ) -> dict[str, object]:
    exact = self.required_registered_addin_declaration(
      declaration.identity.logical_name
    )
    if exact != declaration:
      raise RuntimeError(
        "registered add-in declaration is not authoritative"
      )
    return self._redact_registered_declaration_input(
      exact,
      prepared_call.materialize_input(),
    )

  def redact_registered_addin_raw_tool_input(
    self,
    tool_name: str,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]:
    declaration = self.required_registered_addin_declaration(tool_name)
    return self._redact_registered_declaration_input(
      declaration,
      tool_input,
    )

  def prepare_registered_addin_tool_call(
    self,
    declaration: ToolRegistrationDeclaration,
    tool_input: Mapping[str, Any],
    trusted_context: object | None,
  ) -> PreparedToolCall:
    """Execute one exact add-in input policy in the gateway registry."""

    catalog = self._tool_registration_catalog
    registry = self._tool_policy_implementations
    if catalog is None or registry is None:
      raise RuntimeError(
        "registered add-in policy implementations are not configured"
      )
    return execute_registered_addin_input_preparation(
      catalog,
      registry,
      declaration,
      tool_input,
      trusted_context,
    )

  @staticmethod
  def _approved_binding_error(
    code: str,
    message: str,
    *,
    request: PolicyApprovalRequest | None = None,
    next_call: str | Mapping[str, Any] | None = None,
  ) -> dict[str, Any]:
    """Expose approval state and its authenticated reader, never operands."""

    return {
      "code": code,
      "message": message,
      "data": {
        "next_call": (
          next_call
          if next_call is not None
          else {"method": "GET", "path": "/control/approvals"}
        ),
        **(
          {
            "approval_id": request.approval_id,
            "tool_call_id": request.tool_call_id,
            "state": request.state,
          }
          if request is not None
          else {}
        ),
      },
    }

  def _admit_binding(
    self, *, binding: ExecutableApprovalBinding,
    decision: PolicyApprovalRequest, context: Any,
    completed: ToolResult | None,
  ) -> tuple[AdmittedApprovedBinding | None, dict[str, Any] | None]:
    """Parse the persisted scope once at binding admission."""

    raw = binding.dispatch_context.get("registry_scope")
    registry_scope: DeclaredRegistryScope
    if isinstance(raw, Mapping) and dict(raw) == {"scope_type": "none"}:
      registry_scope = NoRegistryScope()
    elif (
      isinstance(raw, Mapping)
      and set(raw) == {"scope_type", "scope_id", "store_dir"}
      and raw["scope_type"] in ("session", "run")
      and isinstance(raw["scope_id"], str) and raw["scope_id"]
      and isinstance(raw["store_dir"], str) and raw["store_dir"]
    ):
      registry_scope = RegistryScope(
        scope_type="session" if raw["scope_type"] == "session" else "run",
        scope_id=raw["scope_id"],
        store_dir=raw["store_dir"],
      )
    else:
      settled = completed is not None or not approval_is_executable(decision)
      if "registry_scope" not in binding.dispatch_context and settled:
        # A binding stored before the scope carrier has no registry_scope key.
        # When its call already settled, or its decision never executes it,
        # the outcome is replayed or settled as recorded: an approved call
        # executes at most once and a decided call is never re-solicited. The
        # binding declared no registry, so its replay persists no citation rows.
        registry_scope = NoRegistryScope()
      else:
        error = self._approved_binding_error(
          "approval_binding_registry_scope_missing",
          "The durable call has a missing or malformed registry_scope field.",
          request=decision,
          next_call=(
            "Return this call's recorded outcome to its job; do not retry or "
            "reauthorize this call."
            if settled
            else build_next_call(
              binding.tool_name,
              PreparedToolCall(binding.prepared_input, binding.exact_backend).materialize_input(),
            )
          ),
        )
        error["data"]["field"] = "registry_scope"
        return None, error
    dispatch_context = dict(binding.dispatch_context)
    dispatch_context.pop("registry_scope", None)
    dispatch_context.pop("job_id", None)
    dispatch_context.pop("build_run_id", None)
    dispatch_context.pop("fms_resume", None)
    return AdmittedApprovedBinding(
      binding=binding, decision=decision, context=context,
      registry_scope=registry_scope, dispatch_context=dispatch_context,
      completed=completed,
    ), None

  async def admit_approved_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
  ) -> tuple[AdmittedApprovedBinding | None, dict[str, Any] | None]:
    """Authenticate and admit the original call before executing or replaying."""

    context = self._executing_context()
    if context is None:
      return None, self._approved_binding_error(
        "approval_execution_context_missing",
        "Continue the original admitted job before executing its approval.",
      )
    if context.job_id != job_id:
      attempt_lineage = (
        self._identity.attempt_lineage if self._identity is not None else None
      )
      if attempt_lineage is None or not await attempt_lineage(job_id):
        return None, self._approved_binding_error(
          "approval_binding_call_identity_mismatch",
          "The captured execution is not the original job or its admitted resume successor.",
          next_call=(
            "Continue the original admitted job or its registered resume successor; "
            "do not execute this call from another job."
          ),
        )
    if context.tenant is None:
      return None, self._approved_binding_error(
        "approval_binding_tenant_mismatch",
        "The executing job has no authenticated tenant binding.",
      )
    store = self._approval_store
    if store is None:
      return None, self._approved_binding_error(
        "approval_binding_missing_binding",
        "The original admitted approval ledger is unavailable.",
      )
    try:
      binding, decision = await store._read_executable_binding_for_executor(
        approval_id=approval_id,
        job_id=job_id,
        tool_call_id=tool_call_id,
        nonce=nonce,
        tenant_storage_id=context.tenant.storage_id,
      )
      completed = await store._read_completed_executable_result_for_executor(
        binding=binding,
      )
    except ApprovalExecutableBindingError as exc:
      return None, self._approved_binding_error(
        f"approval_binding_{exc.code}",
        (
          "The original call's execution attempt has no settled outcome."
          if exc.code == "execution_outcome_unknown"
          else "The original call's approval binding could not be authenticated."
        ),
        next_call=(
          "Return the original call's unknown effect outcome to its job; "
          "do not retry or reauthorize this call."
          if exc.code == "execution_outcome_unknown"
          else None
        ),
      )
    return self._admit_binding(
      context=context, binding=binding, decision=decision, completed=completed,
    )

  async def execute_admitted_binding(
    self, admitted: AdmittedApprovedBinding, *,
    abort_event: asyncio.Event | None,
    on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
  ) -> ToolResult:
    if admitted.completed is not None:
      return admitted.completed
    return await self._settle_decided_binding(
      admitted=admitted,
      tool_call_id=admitted.binding.tool_call_id,
      abort_event=abort_event,
      on_executed_prepared_call=on_executed_prepared_call,
      parent_attempt=None,
    )

  async def execute_approved_binding(
    self, *, approval_id: str, job_id: str, tool_call_id: str, nonce: str,
    abort_event: asyncio.Event | None,
    on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
  ) -> ToolResult:
    admitted, error = await self.admit_approved_binding(
      approval_id=approval_id,
      job_id=job_id, tool_call_id=tool_call_id, nonce=nonce,
    )
    if error is not None:
      return None, error
    assert admitted is not None
    return await self.execute_admitted_binding(
      admitted, abort_event=abort_event,
      on_executed_prepared_call=on_executed_prepared_call,
    )

  def parent_decided_executor(
    self,
    continuation: Mapping[str, Any],
    *,
    claim_token: str | None = None,
  ) -> "ApprovedBindingExecutor":
    """Bind a signed launch continuation as the resumed call's executor.

    ``claim_token`` is the parent's claim, read from the child's launch pipe
    and checked against the signed continuation's digest. It is named by this
    continuation's one call, once.
    """

    return _ParentDecidedExecutor(
      self, dict(continuation),
      _ParentClaimedAttempt.for_continuation(continuation, claim_token),
    )

  async def _admit_parent_decided_call(
    self,
    *,
    approval_id: str,
    continuation: Mapping[str, Any],
    job_id: str,
    tool_call_id: str,
    nonce: str,
  ) -> tuple[AdmittedApprovedBinding | None, dict[str, Any] | None]:
    """Run the parent-decided original call from its signed launch continuation.

    A contained child never opens the parent's approval ledger. The parent read
    the decided request and executable binding from that ledger, claimed the
    attempt there, and signed them into this launch; the child returns the
    result over its private channel for the parent to record.
    """

    context = self._executing_context()
    if context is None:
      return None, self._approved_binding_error(
        "approval_execution_context_missing",
        "Continue the original admitted job before executing its approval.",
      )
    if (
      context.tenant is None
      or continuation.get("approval_id") != approval_id
      or continuation.get("job_id") != job_id
      or continuation.get("tool_call_id") != tool_call_id
      or continuation.get("nonce") != nonce
      or continuation.get("tenant_storage_id") != context.tenant.storage_id
    ):
      return None, self._approved_binding_error(
        "approval_binding_call_identity_mismatch",
        "The signed continuation is not the executing job's original call.",
      )
    if context.job_id != job_id:
      attempt_lineage = (
        self._identity.attempt_lineage if self._identity is not None else None
      )
      if attempt_lineage is None or not await attempt_lineage(job_id):
        return None, self._approved_binding_error(
          "approval_binding_call_identity_mismatch",
          "The signed continuation is not the executing job's original call.",
        )
    try:
      decision = approval_request_from_projection(
        continuation["decision_request"]
      )
      binding = ExecutableApprovalBinding(
        approval_id=continuation["approval_id"],
        job_id=job_id,
        tool_call_id=tool_call_id,
        nonce=nonce,
        tenant_storage_id=continuation["tenant_storage_id"],
        tool_name=continuation["tool_name"],
        prepared_input=continuation["prepared_input"],
        dispatch_context=continuation["dispatch_context"],
        exact_backend=continuation["exact_backend"],
        credential_generation_ref=continuation["credential_generation_ref"],
        operand_digest=continuation["operand_digest"],
      )
    except (KeyError, TypeError, ValueError, ApprovalExecutableBindingError):
      return None, self._approved_binding_error(
        "approval_binding_operand_mismatch",
        "The signed continuation does not carry the original call's operands.",
      )
    if (
      decision.approval_id != binding.approval_id
      or decision.tool_call_id != tool_call_id
      or decision.tool_name != binding.tool_name
    ):
      return None, self._approved_binding_error(
        "approval_binding_call_identity_mismatch",
        "The signed decision is not the original call's approval.",
      )
    return self._admit_binding(
      context=context, binding=binding, decision=decision, completed=None,
    )

  async def _execute_parent_admitted_binding(
    self, admitted: AdmittedApprovedBinding, *,
    continuation: Mapping[str, Any], attempt: _ParentClaimedAttempt,
    abort_event: asyncio.Event | None,
    on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
  ) -> ToolResult:
    binding = admitted.binding
    result = await self._settle_decided_binding(
      admitted=admitted,
      tool_call_id=binding.tool_call_id,
      abort_event=abort_event,
      on_executed_prepared_call=on_executed_prepared_call,
      parent_attempt=attempt,
    )
    route = self._approval_route
    writer = (
      route.private_capture_writer
      if isinstance(route, ParentDelegatedApprovalRoute) else None
    )
    if (
      continuation.get("decision") == "approved"
      and writer is not None
      and attempt.result_known
    ):
      # The parent holds the claim and completes it only with an outcome the
      # call actually returned; a refused, raised or uncertain call sends no
      # frame, so its claim stays outcome-unknown. The child has no ledger
      # path to record anything itself.
      attempt.result_known = False  # one frame per attempt: a later send has none
      try:
        result_json = _executable_result_json(result)
      except (TypeError, ValueError):
        return None, self._approved_binding_error(
          "approval_binding_result_mismatch",
          "The original call returned, but its exact outcome could not be retained.",
          next_call=(
            "Return this persistence failure to the original call's owner; "
            "inspect its effect rather than executing the call again."
          ),
        )
      await writer({
        "completed_executable_result": {
          "approval_id": binding.approval_id,
          "job_id": binding.job_id,
          "tool_call_id": binding.tool_call_id,
          "nonce": binding.nonce,
          "result_json": result_json,
        },
      })
    return result

  async def _settle_decided_binding(
    self,
    *,
    admitted: AdmittedApprovedBinding,
    tool_call_id: str,
    abort_event: asyncio.Event | None,
    on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
    parent_attempt: _ParentClaimedAttempt | None,
  ) -> ToolResult:
    """Settle one read decision: deny it, or execute its exact prepared call."""
    context = admitted.context
    binding = admitted.binding
    decision = admitted.decision

    if decision.state in {"denied", "auto_denied"}:
      await self._record_durable_approval_decided(
        tool_call_id,
        binding.tool_name,
        outcome="denied",
        decision_source="durable_approval_denied",
        request=decision,
      )
      return None, self._approved_binding_error(
        "policy_denied" if decision.state == "auto_denied" else "user_denied",
        self._approval_denial_message(decision),
        request=decision,
        next_call="Return the denied decision to the original job without executing or retrying this call.",
      )
    if decision.state == "expired":
      return None, self._approved_binding_error(
        "approval_expired",
        "The canonical approval is expired; the stored call was not executed.",
        request=decision,
        next_call="Return the expired decision to the original caller; a new invocation must obtain its own authorization.",
      )
    if decision.state in {"created", "pending_user"}:
      return None, self._approved_binding_error(
        "awaiting_approval",
        "The original approval is still awaiting its authenticated decision.",
        request=decision,
      )
    if not approval_is_executable(decision):
      return None, self._approved_binding_error(
        "approval_execution_not_authorized",
        "The canonical decision does not satisfy its original authorization constraint.",
        request=decision,
      )
    if context.tool_ids is not None and binding.tool_name not in context.tool_ids:
      return None, self._approved_binding_error(
        "approval_execution_grant_mismatch",
        "The original call is not in the captured job's executable tool grant.",
        request=decision,
      )
    credential_generation_ref = (
      self._capability_bind.credential_ref
      if is_anthropic_generation_ref(self._capability_bind.credential_ref)
      else None
    )
    if credential_generation_ref != binding.credential_generation_ref:
      return None, self._approved_binding_error(
        "approval_credential_generation_mismatch",
        "Continue with the original bound credential generation before execution.",
        request=decision,
      )

    prepared_call = PreparedToolCall(
      binding.prepared_input,
      binding.exact_backend,
    )
    verified = _VerifiedExecutableApproval(
      binding=binding,
      decision=decision,
      parent_attempt=parent_attempt,
    )
    try:
      skill_admission = skill_admission_of_approval(decision.skill)
    except (TypeError, ValueError):
      return None, self._approved_binding_error(
        "approval_binding_operand_mismatch",
        "The durable call lacks its exact original execution context.",
        request=decision,
      )
    # A call asked under a skill admission runs under it, as its original dispatch did.
    # A call asked under none leaves the executing context as it is.
    admission_token = (
      set_current_skill(skill_admission) if skill_admission is not None else None
    )
    try:
      try:
        execution = self._dispatch_prepared_with_approval(
          tool_call_id,
          binding.tool_name,
          prepared_call,
          executable_approval=verified,
          registry_scope=admitted.registry_scope,
          abort_event=abort_event,
          on_executed_prepared_call=on_executed_prepared_call,
          **cast(dict[str, Any], admitted.dispatch_context),
        )
      except TypeError:
        return None, self._approved_binding_error(
          "approval_binding_operand_mismatch",
          "The durable call lacks its exact original execution context.",
          request=decision,
        )
      return await execution
    finally:
      if admission_token is not None:
        reset_current_skill(admission_token)

  async def dispatch_prepared(
    self,
    tool_call_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    *,
    call_index: int = 0,
    advertised_tool_names: AbstractSet[str] | None = None,
    abort_event: asyncio.Event | None = None,
    skill_run_id: str | None = None,
    step_id: str | None = None,
    workspace_dir: str | None = None,
    batch_id: int | str | None = None,
    capture_readable_resource_snapshot: bool = False,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: (
      Callable[[PreparedToolCall], None] | None
    ) = None,
  ) -> ToolResult:
    """Dispatch one exact prepared call without executing preparation again."""

    return await self._dispatch_prepared_with_approval(
      tool_call_id,
      tool_name,
      prepared_call,
      registry_scope=replace(self._run_context.registry_scope),
      call_index=call_index,
      advertised_tool_names=advertised_tool_names,
      abort_event=abort_event,
      skill_run_id=skill_run_id,
      step_id=step_id,
      workspace_dir=workspace_dir,
      batch_id=batch_id,
      capture_readable_resource_snapshot=capture_readable_resource_snapshot,
      allow_uncertain_mcp_replay=allow_uncertain_mcp_replay,
      on_executed_prepared_call=on_executed_prepared_call,
    )

  async def _dispatch_prepared_with_approval(
    self,
    tool_call_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    *,
    registry_scope: DeclaredRegistryScope,
    call_index: int,
    advertised_tool_names: AbstractSet[str] | None,
    abort_event: asyncio.Event | None,
    skill_run_id: str | None,
    step_id: str | None,
    workspace_dir: str | None,
    batch_id: int | str | None,
    capture_readable_resource_snapshot: bool,
    allow_uncertain_mcp_replay: bool,
    on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
    executable_approval: _VerifiedExecutableApproval | None = None,
  ) -> ToolResult:
    """Own and dispatch the original prepared call through native approval."""


    if executable_approval is not None:
      binding = executable_approval.binding
      if (
        binding.tool_call_id != tool_call_id
        or binding.tool_name != tool_name
        or binding.prepared_input != prepared_call.prepared_input
        or binding.exact_backend != prepared_call.exact_backend
        or executable_approval.decision.approval_id != binding.approval_id
        or executable_approval.decision.tool_call_id != binding.tool_call_id
        or executable_approval.decision.tool_name != binding.tool_name
        or not approval_is_executable(executable_approval.decision)
      ):
        return None, self._approved_binding_error(
          "approval_binding_operand_mismatch",
          "The durable approval does not authorize this exact prepared call.",
          request=executable_approval.decision,
        )
      if (
        type(call_index) is not int
        or any(
          value is not None and not isinstance(value, str)
          for value in (skill_run_id, step_id, workspace_dir)
        )
        or (batch_id is not None and type(batch_id) not in {int, str})
        or type(capture_readable_resource_snapshot) is not bool
        or type(allow_uncertain_mcp_replay) is not bool
      ):
        return None, self._approved_binding_error(
          "approval_binding_operand_mismatch",
          "The stored execution context is not a valid original dispatch context.",
          request=executable_approval.decision,
        )

    if type(prepared_call) is not PreparedToolCall:
      raise TypeError("prepared_call must be an exact PreparedToolCall")
    if type(allow_uncertain_mcp_replay) is not bool:
      raise TypeError("allow_uncertain_mcp_replay must be an exact bool")
    prepared_to_close: Any | None = None

    def own_prepared(prepared: Any) -> None:
      nonlocal prepared_to_close
      prepared_to_close = prepared

    try:
      return await self._dispatch(
        tool_call_id,
        tool_name,
        prepared_call.materialize_input(),
        call_index=call_index,
        advertised_tool_names=advertised_tool_names,
        original_prepared_call=prepared_call,
        registry_scope=registry_scope,
        abort_event=abort_event,
        skill_run_id=skill_run_id,
        step_id=step_id,
        workspace_dir=workspace_dir,
        batch_id=batch_id,
        capture_readable_resource_snapshot=capture_readable_resource_snapshot,
        allow_uncertain_mcp_replay=allow_uncertain_mcp_replay,
        on_executed_prepared_call=on_executed_prepared_call,
        executable_approval=executable_approval,
        registered_prepared_call=(
          prepared_call
          if (
            self._registered_code_declaration(tool_name) is not None
            or self._registered_approval_declaration(tool_name) is not None
            or (
              tool_name not in self._local
              and self._mcp.is_mcp_tool(tool_name)
              and callable(
                getattr(self._mcp, "uses_registered_tool_catalog", None)
              )
              and self._mcp.uses_registered_tool_catalog()
            )
          )
          else None
        ),
        own_prepared=own_prepared,
      )
    except _money_confirmation.MoneyConfirmationRefused as refusal:
      # No confirmation, no ask: the refusal leaves nothing parked (see
      # ``_run_approval_lifecycle``).
      return None, refusal.error
    finally:
      close = getattr(prepared_to_close, "close", None)
      if callable(close):
        close()

  def route_origin_for_tool(self, tool_name: str) -> str | None:
    """Return the exact live dispatcher route kind, or ``None`` if ambiguous."""

    is_local = tool_name in self._local
    try:
      is_mcp = bool(self._mcp.is_mcp_tool(tool_name))
    except Exception:
      return None
    if is_local == is_mcp:
      return None
    return "local" if is_local else "mcp"

  async def _dispatch(
    self,
    tool_call_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    *,
    advertised_tool_names: AbstractSet[str] | None,
    original_prepared_call: PreparedToolCall,
    registry_scope: DeclaredRegistryScope,
    call_index: int = 0,
    abort_event: asyncio.Event | None = None,
    skill_run_id: str | None = None,
    step_id: str | None = None,
    workspace_dir: str | None = None,
    batch_id: int | str | None = None,
    capture_readable_resource_snapshot: bool = False,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: (
      Callable[[PreparedToolCall], None] | None
    ) = None,
    registered_prepared_call: PreparedToolCall | None = None,
    executable_approval: _VerifiedExecutableApproval | None = None,
    own_prepared: Callable[[Any], None],
  ) -> ToolResult:
    """Execute one tool call and return `(result, error)`.

    Args:
      tool_call_id: Provider-emitted tool id.
      tool_name: Tool name selected by the model.
      tool_input: JSON-like tool payload.
      call_index: Zero-based tool index for the current turn.

    Returns:
      A tuple of `(result, error)` where exactly one side is usually `None`.

    Notes:
      - Local handlers receive `tool_ctx` and `call_index` keyword arguments.
      - Interceptor warnings are attached to successful dict results under
        `_interceptor_warnings`.
    """
    self.ensure_gateway_local_tool_handler(tool_name)
    is_local_tool = tool_name in self._local
    lifecycle_tool_name = tool_name
    get_original_tool_name = getattr(self._mcp, "get_original_tool_name", None)
    if callable(get_original_tool_name):
      try:
        lifecycle_tool_name = str(
          get_original_tool_name(tool_name) or tool_name
        )
      except Exception:
        lifecycle_tool_name = tool_name
    if authority_policy_denies_tool(
      session=self._session,
      role=self._role,
      tool_name=tool_name,
      is_local=is_local_tool,
      profile_name=getattr(self._run_context, "profile_name", None),
      mcp_server=(
        self._mcp.get_server_for_tool(tool_name)
        if not is_local_tool and self._mcp.is_mcp_tool(tool_name)
        else None
      ),
    ):
      return None, {
        "code": "role_policy_denied",
        "message": (
          f"Role '{self._role}' is not authorized to execute '{tool_name}' in this "
          "session, so it did not run: running it needs authority this session "
          "does not hold, and calling it again here returns this same refusal."
        ),
      }

    if abort_event is not None and abort_event.is_set():
      raise asyncio.CancelledError()

    if self._call_gate is not None:
      gate_refusal = self._call_gate(tool_name)
      if gate_refusal is not None:
        return None, dict(gate_refusal)

    input_schema_error = self._validate_local_tool_input(tool_call_id, tool_name, tool_input)
    if input_schema_error is not None:
      return None, input_schema_error

    ir = await self._run_interceptors(
      tool_call_id,
      tool_name,
      tool_input,
    )
    if not ir.proceed:
      return None, ir.error
    if executable_approval is not None:
      try:
        intercepted_call = PreparedToolCall(
          tool_input,
          original_prepared_call.exact_backend,
        )
      except (TypeError, ValueError):
        intercepted_call = None
      if (
        intercepted_call is None
        or intercepted_call.prepared_input
        != executable_approval.binding.prepared_input
      ):
        return None, self._approved_binding_error(
          "approval_binding_operand_mismatch",
          "The call operands changed after durable authorization.",
          request=executable_approval.decision,
        )
    registered_code_declaration = self._registered_code_declaration(tool_name)
    registered_approval_declaration = (
      self._registered_approval_declaration(tool_name)
    )
    if (
      registered_approval_declaration is not None
      and registered_prepared_call is None
    ):
      return None, {
        "code": "tool_input_preparation_failed",
        "message": (
          f"Tool '{tool_name}' lacks its exact prepared call; dispatch was denied."
        ),
      }
    qualifier = (
      registered_prepared_call.exact_backend
      if registered_code_declaration is not None
      and registered_prepared_call is not None
      else ""
    )
    if qualifier is None:
      return None, {
        "code": "tool_input_preparation_failed",
        "message": "Registered code execution lost its exact backend.",
      }
    if (
      registered_code_declaration is None
      and self._approval_key_qualifier is not None
    ):
      try:
        qualifier = self._approval_key_qualifier(tool_name, tool_input) or ""
      except Exception:
        qualifier = ""

    local_handler = self._local.get(tool_name)
    resolved_step_id = str(step_id or "").strip() or (
      f"skill-step:{str(skill_run_id).strip()}"
      if str(skill_run_id or "").strip()
      else None
    )
    tool_ctx: ToolExecutionContext | None = None
    trusted_plan: TrustedToolPlan | None = None
    registered_mcp_call: RegisteredMcpToolCall | None = None
    planned_executor: Callable[..., Any] | None = None
    prepared_business_model_record: PreparedBusinessModelChange | None = None
    prepared_business_model_context: (
      tuple[ToolDispatcherApprovalStore, dict[str, Any]] | None
    ) = None
    # This claims one original call attempt, not exactly-once effects. A raised
    # or cancelled consumer leaves its claim intact; no retry or time takeover.
    # ``execution_claim`` is what the call may name to Risk: its own claim, or a
    # contained child's parent claim, given out once and only to its own call.
    execution_claim: _ExecutionClaim | None = None
    execution_result_known = False

    async def claim_original_call() -> ToolResult | None:
      nonlocal execution_claim
      store = self._approval_store
      if executable_approval is None:
        return None
      # A cancel's instruction is the one its request recorded at the ask; the
      # claim carries that id to the wire and nothing else supplies it.
      recorded_cancel = _money_confirmation.recorded_cancel_instruction(
        executable_approval.decision,
      )
      cancel_instruction_id = (
        recorded_cancel.instruction_id if recorded_cancel is not None else None
      )
      if executable_approval.parent_attempt is not None:
        # The parent's claim already stands, and its late-cancel check ran in its
        # ``continue_approval`` before the claim; from here the call may run.
        executable_approval.parent_attempt.may_have_executed = True
        parent_claim = executable_approval.parent_attempt.take_claim(
          executable_approval.binding,
        )
        execution_claim = (
          replace(parent_claim, cancel_instruction_id=cancel_instruction_id)
          if parent_claim is not None else None
        )
        return None
      if _money_confirmation.cancel_instruction_lapsed(
        executable_approval.decision, utc_now(),
      ):
        # Refused before the claim: nothing is claimed, so the binding stays
        # unclaimed and the person asks again for a new instruction.
        return None, self._approved_binding_error(
          _money_confirmation.INSTRUCTION_LAPSED,
          "The cancel instruction lapsed before this approval. Nothing was cancelled.",
          request=executable_approval.decision,
          next_call=(
            "Do not retry this call. Ask to cancel the order again; that composes "
            "a new instruction for a new approval."
          ),
        )
      assert store is not None, "captured executable approval requires its ledger"
      claim_token = os.urandom(16).hex()
      try:
        completed = await store._claim_executable_binding_for_executor(
          binding=executable_approval.binding,
          decision_state_version=executable_approval.decision.state_version,
          claim_token=claim_token,
        )
      except ApprovalExecutableBindingError as exc:
        return None, self._approved_binding_error(
          f"approval_binding_{exc.code}",
          "The original call could not acquire its single execution attempt.",
          next_call=(
            "Return this call's current outcome to its original job; do not "
            "retry a claimed call or create another approval for it."
          ),
        )
      if completed is not None:
        return completed
      execution_claim = _ExecutionClaim(
        executable_approval.binding.approval_id,
        claim_token,
        cancel_instruction_id=cancel_instruction_id,
      )
      return None

    def note_unknown_execution(
      error: dict[str, Any],
      invocation_report: McpInvocationReport | None = None,
    ) -> None:
      """Mark a failed call that may have run: its effect outcome is unknown.

      A claimed call (its own claim, or a parent attempt that may have run)
      returns that outcome to its job. An MCP call the client sent and got no
      result for, and does not replay on a dropped response stream (anything
      but a declared idempotent read), may have run too: the model is told
      that, not that it failed.
      """
      if error.get("code") == MONEY_CALL_WITHOUT_CAPTURED_APPROVAL:
        # Refused before send: the effect is known to be none. The parent's
        # claim stays outcome-unknown through the invocation report alone.
        return
      attempt = (
        executable_approval.parent_attempt
        if executable_approval is not None else None
      )
      claimed = execution_claim is not None or (
        attempt is not None and attempt.may_have_executed
      )
      sent_without_result = (
        invocation_report is not None
        and invocation_report.certainty == "unknown"
        and not invocation_report.replays_dropped_stream
      )
      if not (claimed or sent_without_result):
        return
      data = error.setdefault("data", {})
      data["execution_outcome"] = "unknown"
      if claimed:
        data["next_call"] = (
          "Return the original call's unknown effect outcome to its job; "
          "do not retry or reauthorize this call."
        )
        return
      cause = str(error.get("message") or "").strip()
      error["message"] = (
        "This call was sent and may have run; its result was not received"
        + (f" ({cause})" if cause else "")
        + "."
      )
      if data.get("next_call") is None:
        data["next_call"] = (
          "Check the current state of what this call changes before calling "
          "it again; do not report it as failed."
        )
    if local_handler is not None:
      tool_ctx = self._new_tool_execution_context(
        registry_scope=registry_scope,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        qualifier=qualifier,
        abort_event=abort_event,
        skill_run_id=skill_run_id,
        step_id=resolved_step_id,
        workspace_dir=workspace_dir,
        batch_id=batch_id,
      )
      if executable_approval is not None:
        fms_resume = executable_approval.binding.dispatch_context.get("fms_resume")
        if isinstance(fms_resume, Mapping):
          raw_clock = fms_resume.get("run_clock_iso")
          raw_run_id = fms_resume.get("run_id")
          if isinstance(raw_clock, str) and raw_clock.strip():
            tool_ctx.planned_run_clock_iso = raw_clock.strip()
          if isinstance(raw_run_id, str) and raw_run_id.strip():
            tool_ctx.planned_run_id = raw_run_id.strip()
      if (
        tool_name == "fms_persist_business_model"
        and route_ledger(self._approval_route) is not None
        and str(skill_run_id or "").strip()
      ):
        from .prepared_business_model_store import PreparedBusinessModelLifecycle

        run_context = self._resolve_run_context()
        user_scope = str(run_context.user_id or "").strip()
        if not user_scope:
          return None, {
            "code": "planned_write_authorization_unavailable",
            "message": "BusinessModel exact planning requires a trusted user scope.",
          }
        durable = await self._durable_business_model_store().get_prepared_business_model_change(
          caller_kind="fms_persist",
          user_scope=user_scope,
          idempotency_locator=str(skill_run_id).strip(),
        )
        if durable is not None:
          if durable.lifecycle is PreparedBusinessModelLifecycle.SUPERSEDED_PRECOMMIT:
            return None, business_model_skill_run_spent_error(
              autonomous=self._resolve_run_context().autonomous,
            )
          if durable.lifecycle in {
            PreparedBusinessModelLifecycle.DENIED,
            PreparedBusinessModelLifecycle.EXPIRED,
          }:
            return None, {
              "code": "planned_write_authorization_state_invalid",
              "message": "The durable BusinessModel plan is terminal and cannot execute.",
            }
          tool_ctx.durable_business_model_payload = durable.prepared_payload
      try:
        catalog_action = self._resolved_catalog_action(tool_name)
        planned_hooks = self._planned_handler_hooks(
          tool_name,
          local_handler,
          catalog_action=catalog_action,
        )
        if planned_hooks is not None:
          trusted_plan, planned_executor = await self._plan_local_write(
            planned_hooks,
            tool_input,
            call_index=call_index,
            tool_ctx=tool_ctx,
            own_prepared=own_prepared,
          )
      except PlannedWritePlanningRejected as exc:
        return exc.tool_result()
      except (ApprovalConstraintError, TrustedToolPlanError) as exc:
        log.error(
          "Invalid exact-plan contract for %s | exception_type=%s",
          tool_name,
          type(exc).__name__,
        )
        return None, {
          "code": "planned_write_contract_invalid",
          "message": f"Tool '{tool_name}' has an invalid exact-write planning contract.",
        }
      except Exception as exc:
        log.error(
          "Exact-write planning failed for %s | exception_type=%s",
          tool_name,
          type(exc).__name__,
        )
        return None, self._owner_failure_error(
          tool_name, tool_input, exc, code="planned_write_planning_failed", tool_call_id=tool_call_id
        )
    elif (
      registered_approval_declaration is not None
      and registered_approval_declaration.identity.route_kind == "mcp"
      and registered_approval_declaration.semantics.planning_policy.policy_id
      != "none"
      and executable_approval is None
    ):
      try:
        assert registered_prepared_call is not None
        trusted_scope = registered_mcp_dispatch_scope(
          user_id=self._resolve_run_context().user_id,
          dispatch_scope={
            **(self._portfolio_dispatch_scope() or {}),
            # Planning binds the run the executor will receive in MCP meta;
            # the apply route refuses a plan whose run differs.
            **self._mcp_meta_run_context(
              skill_run_id=skill_run_id,
              workspace_dir=workspace_dir,
            ),
            "registry_scope": self._resolve_run_context().registry_scope,
          },
        )
        registered_mcp_call = (
          self._mcp.classify_registered_mcp_prepared_tool_call(
            tool_name,
            registered_prepared_call,
            trusted_scope,
          )
        )
      except PlannedWritePlanningRejected as exc:
        return exc.tool_result()
      except Exception as exc:
        log.error(
          "Registered MCP planning failed for %s | exception_type=%s",
          tool_name,
          type(exc).__name__,
        )
        return None, self._owner_failure_error(
          tool_name, tool_input, exc, code="planned_write_planning_failed", tool_call_id=tool_call_id
        )

    registered_approval_reuse_key: str | None = None
    if executable_approval is not None:
      # The canonical decision already owns approval; a restored raw-patch
      # call must not recreate a plan or evaluate plan-bound cache policies.
      static_needs_approval = True
    elif registered_approval_declaration is not None:
      assert registered_prepared_call is not None
      if registered_mcp_call is not None:
        static_needs_approval = registered_mcp_call.approval_required
        registered_approval_reuse_key = registered_mcp_call.approval_reuse_key
      else:
        static_needs_approval, registered_approval_reuse_key = (
          self.registered_approval_requirement(
            registered_approval_declaration,
            registered_prepared_call,
            trusted_plan,
          )
        )
    else:
      static_needs_approval = self._needs_approval(
        tool_name,
        tool_input,
        qualifier,
      )
    dynamic_ask = ir.pending_ask is not None
    approval_reuse_mode: ApprovalReuseMode
    approval_reuse_key: str | None
    if registered_approval_declaration is None:
      approval_reuse_mode = "legacy"
      approval_reuse_key = None
    elif dynamic_ask or registered_approval_reuse_key is None:
      approval_reuse_mode = "disabled"
      approval_reuse_key = None
    else:
      approval_reuse_mode = "exact"
      approval_reuse_key = registered_approval_reuse_key
    final_tool_input = tool_input
    approval_request_record: PolicyApprovalRequest | None = None
    registered_prepared_authorization = (
      registered_mcp_call.prepared_authorization
      if registered_mcp_call is not None
      else None
    )
    exact_plan_active = (
      trusted_plan is not None
      or registered_prepared_authorization is not None
    )

    if exact_plan_active:
      if isinstance(self._approval_route, NoApprovalRoute):
        return None, {
          "code": "approval_route_absent",
          "message": (
            f"Tool '{tool_name}' has no admitted approval route for its "
            "exact-write plan."
          ),
        }
      # Only a registered raw-patch authorization is applied from the approval
      # ledger (its reference resolves to a row and prepared bytes the ledger
      # owner wrote). A BusinessModel or reviewed-change plan executes in this
      # process on its own custody (the FMS checkpoint in the research repo).
      if (
        registered_prepared_authorization is not None
        and not route_carries_prepared_authorization(
          self._approval_route,
          human_hold=needs_human_approval(
            self._resolve_tool_class(tool_name),
            self._approval_constraint(tool_name, registered_approval_declaration),
          ),
        )
      ):
        return None, {
          "code": "planned_write_prepared_custody_unsupported",
          "message": (
            f"Tool '{tool_name}' needs durable prepared-payload custody, "
            "which the parent-delegated approval route does not carry."
          ),
        }

      allow_persistent = not dynamic_ask
      approval_reason = ir.pending_ask.message if ir.pending_ask is not None else ""

      try:
        prepared_authorization_payload: bytes | None = None
        prepared_business_model_change = (
          self._prepared_business_model_authorization(
            tool_name,
            trusted_plan,
          )
          if trusted_plan is not None
          and route_ledger(self._approval_route) is not None
          else None
        )
        resume_approval_request = None
        skip_approval_lifecycle = False
        if prepared_business_model_change is not None:
          prepared_business_model_store = self._durable_business_model_store()
          prepared_business_model_context = (
            prepared_business_model_store,
            prepared_business_model_change,
          )
          from .approval_store import PreparedReconciliationConflict
          from .prepared_business_model_store import PreparedBusinessModelLifecycle

          async def reconcile_pending_business_model_record(
            record: PreparedBusinessModelChange,
          ) -> PreparedBusinessModelChange:
            reconciliation = await prepared_business_model_store.reconcile_prepared_business_model_change(
              caller_kind=record.caller_kind,
              user_scope=record.user_scope,
              idempotency_locator=record.idempotency_locator,
            )
            if reconciliation.conflict is PreparedReconciliationConflict.MISSING_APPROVAL:
              raise TrustedToolPlanError(
                "durable FMS BusinessModel plan lost its approval request"
              )
            if reconciliation.conflict is PreparedReconciliationConflict.LINEAGE_CONFLICT:
              raise TrustedToolPlanError(
                "durable FMS BusinessModel plan conflicts with its approval lineage"
              )
            if reconciliation.conflict is PreparedReconciliationConflict.UNKNOWN_APPROVAL_STATE:
              raise TrustedToolPlanError(
                "durable FMS BusinessModel plan has an unknown approval state"
              )
            if reconciliation.conflict is PreparedReconciliationConflict.CAS_CONFLICT:
              raise TrustedToolPlanError(
                "durable FMS BusinessModel plan reconciliation compare-and-swap lost"
              )
            if reconciliation.record is None:
              raise TrustedToolPlanError(
                "durable FMS BusinessModel plan disappeared during reconciliation"
              )
            return reconciliation.record

          prepared_business_model_record = await prepared_business_model_store.get_prepared_business_model_change(
            caller_kind=str(prepared_business_model_change["caller_kind"]),
            user_scope=str(prepared_business_model_change["user_scope"]),
            idempotency_locator=str(
              prepared_business_model_change["idempotency_locator"]
            ),
          )
          if prepared_business_model_record is not None:
            supplied_intent = str(prepared_business_model_change["intent_digest"])
            immutable_matches = (
              prepared_business_model_record.intent_digest == supplied_intent
              and prepared_business_model_record.prepared_payload
              == prepared_business_model_change["prepared_payload"]
              and prepared_business_model_record.change_set_id
              == str(prepared_business_model_change["change_set_id"])
              and prepared_business_model_record.change_hash
              == str(prepared_business_model_change["change_hash"])
              and prepared_business_model_record.base_vector_hash
              == str(prepared_business_model_change["base_vector_hash"])
              and prepared_business_model_record.prepared_payload_digest
              == str(prepared_business_model_change["prepared_payload_digest"])
            )
            if (
              prepared_business_model_record.lifecycle
              is PreparedBusinessModelLifecycle.SUPERSEDED_PRECOMMIT
            ):
              if prepared_business_model_record.intent_digest != supplied_intent:
                raise TrustedToolPlanError(
                  "FMS skill-run locator conflicts with its terminal intent"
                )
              return None, business_model_skill_run_spent_error(
                autonomous=self._resolve_run_context().autonomous,
              )
            if prepared_business_model_record.lifecycle in {
              PreparedBusinessModelLifecycle.DENIED,
              PreparedBusinessModelLifecycle.EXPIRED,
            }:
              return None, {
                "code": "planned_write_authorization_state_invalid",
                "message": "The durable BusinessModel plan is terminal and cannot execute.",
              }
            if not immutable_matches:
              if (
                prepared_business_model_record.lifecycle
                is PreparedBusinessModelLifecycle.PENDING
              ):
                prepared_business_model_record = (
                  await reconcile_pending_business_model_record(
                    prepared_business_model_record
                  )
                )
                if (
                  prepared_business_model_record.lifecycle
                  is PreparedBusinessModelLifecycle.PENDING
                ):
                  prepared_business_model_record = None
                elif prepared_business_model_record.lifecycle in {
                  PreparedBusinessModelLifecycle.DENIED,
                  PreparedBusinessModelLifecycle.EXPIRED,
                }:
                  return None, {
                    "code": "planned_write_authorization_state_invalid",
                    "message": (
                      "The original BusinessModel approval was denied."
                      if prepared_business_model_record.lifecycle
                      is PreparedBusinessModelLifecycle.DENIED
                      else "The durable BusinessModel plan expired."
                    ),
                  }
                else:
                  raise TrustedToolPlanError(
                    "FMS skill-run locator conflicts with its prepared BusinessModel plan"
                  )
              else:
                raise TrustedToolPlanError(
                  "FMS skill-run locator conflicts with its prepared BusinessModel plan"
                )
          if prepared_business_model_record is not None:
            if (
              prepared_business_model_record.lifecycle
              is PreparedBusinessModelLifecycle.PENDING
            ):
              prepared_business_model_record = (
                await reconcile_pending_business_model_record(
                  prepared_business_model_record
                )
              )
              if prepared_business_model_record.lifecycle in {
                PreparedBusinessModelLifecycle.DENIED,
                PreparedBusinessModelLifecycle.EXPIRED,
              }:
                return None, {
                  "code": "planned_write_authorization_state_invalid",
                  "message": (
                    "The original BusinessModel approval was denied."
                    if prepared_business_model_record.lifecycle
                    is PreparedBusinessModelLifecycle.DENIED
                    else "The durable BusinessModel plan expired."
                  ),
                }
            resume_approval_request = await prepared_business_model_store.get(
              prepared_business_model_record.approval_id
            )
            if resume_approval_request is None:
              raise TrustedToolPlanError(
                "durable FMS BusinessModel plan lost its approval request"
              )
            if (
              prepared_business_model_record.lifecycle
              is PreparedBusinessModelLifecycle.PENDING
              and str(resume_approval_request.state)
              in {
                "approved",
                "auto_approved",
                "denied",
                "auto_denied",
                "expired",
              }
            ):
              prepared_business_model_record = (
                await reconcile_pending_business_model_record(
                  prepared_business_model_record
                )
              )
              if prepared_business_model_record.lifecycle in {
                PreparedBusinessModelLifecycle.DENIED,
                PreparedBusinessModelLifecycle.EXPIRED,
              }:
                return None, {
                  "code": "planned_write_authorization_state_invalid",
                  "message": (
                    "The original BusinessModel approval was denied."
                    if prepared_business_model_record.lifecycle
                    is PreparedBusinessModelLifecycle.DENIED
                    else "The durable BusinessModel plan expired."
                  ),
                }
              resume_approval_request = await prepared_business_model_store.get(
                prepared_business_model_record.approval_id
              )
              if resume_approval_request is None:
                raise TrustedToolPlanError(
                  "durable FMS BusinessModel plan lost its approval request"
                )
            if prepared_business_model_record.lifecycle in {
              PreparedBusinessModelLifecycle.AUTHORIZED,
              PreparedBusinessModelLifecycle.CONSUMED,
            }:
              skip_approval_lifecycle = True
        approval_args_redacted: dict[str, Any] | None = None
        approval_args_hash: str | None = None
        if registered_prepared_authorization is not None:
          prepared_authorization_payload = (
            registered_prepared_authorization.prepared_payload
          )
          approval_args_redacted = (
            registered_prepared_authorization.materialize_approval_display()
          )
          approval_args_hash = (
            registered_prepared_authorization.approval_arguments_hash
          )
        elif (
          trusted_plan is not None
          and trusted_plan.identity_source == "change_set"
        ):
          if registered_approval_declaration is not None:
            assert registered_prepared_call is not None
            approval_args_redacted, approval_args_hash = (
              self._redact_registered_prepared_for_approval(
                tool_name,
                registered_prepared_call,
              )
            )
          else:
            approval_args_redacted, approval_args_hash = (
              self._redact_for_approval_request(tool_name, tool_input)
            )
          approval_args_redacted = {
            **approval_args_redacted,
            PLANNED_CHANGE_KEY: trusted_plan.approval_review(),
            PLANNED_CHANGE_TRUSTED_KEY: True,
          }
        execution_context = self._executing_context()
        lifecycle = (
          {
            "approved": True,
            "allow_tool_type": False,
            "request": executable_approval.decision,
            "tool_input": tool_input,
            "decision_source": "durable_approved_binding",
          }
          if executable_approval is not None
          else
          {
            "approved": True,
            "allow_tool_type": False,
            "request": resume_approval_request,
            "tool_input": tool_input,
            "decision_source": "prepared_business_model_resume",
          }
          if skip_approval_lifecycle
          else await self._run_approval_lifecycle(
            executable_capture=_approval_lifecycle_helpers.ExecutableCapture(
              prepared_call=original_prepared_call,
              dispatch_context={
                "registry_scope": (
                  {
                    "scope_type": registry_scope.scope_type,
                    "scope_id": registry_scope.scope_id,
                    "store_dir": registry_scope.store_dir,
                  }
                  if isinstance(registry_scope, RegistryScope)
                  else {"scope_type": "none"}
                ),
                "call_index": call_index,
                "advertised_tool_names": (
                  sorted(advertised_tool_names)
                  if advertised_tool_names is not None else None
                ),
                "skill_run_id": skill_run_id,
                **({"job_id": self._run_context.job_id} if self._run_context.job_id else {}),
                "step_id": step_id,
                "workspace_dir": workspace_dir,
                "batch_id": batch_id,
                "capture_readable_resource_snapshot": capture_readable_resource_snapshot,
                "allow_uncertain_mcp_replay": allow_uncertain_mcp_replay,
                **(
                  {
                    "fms_resume": {
                      "run_clock_iso": tool_ctx.planned_run_clock_iso,
                      "run_id": tool_ctx.planned_run_id,
                    }
                  }
                  if tool_ctx is not None and tool_ctx.planned_run_clock_iso
                  else {}
                ),
              },
              job_id=execution_context.job_id if execution_context is not None else None,
              tenant_storage_id=(
                execution_context.tenant.storage_id
                if execution_context is not None and execution_context.tenant is not None
                else None
              ),
              credential_generation_ref=(
                self._capability_bind.credential_ref
                if is_anthropic_generation_ref(self._capability_bind.credential_ref)
                else None
              ),
              root_turn=self._executing_root_turn(),
            ),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_input=tool_input,
            qualifier=qualifier,
            reason=approval_reason,
            allow_persistent=allow_persistent,
            approval_constraint=self._approval_constraint(
              tool_name,
              registered_approval_declaration,
            ),
            approval_reuse_mode=approval_reuse_mode,
            approval_reuse_key=approval_reuse_key,
            approval_identity=(
              registered_prepared_authorization.approval_identity
              if registered_prepared_authorization is not None
              else trusted_plan.approval_identity()
              if trusted_plan is not None
              else None
            ),
            prepared_authorization_payload=prepared_authorization_payload,
            prepared_business_model_change=prepared_business_model_change,
            resume_approval_request=resume_approval_request,
            approval_args_redacted=approval_args_redacted,
            approval_args_hash=approval_args_hash,
            skill_run_id=skill_run_id,
            workspace_dir=workspace_dir,
            batch_id=batch_id,
          )
        )
      except ApprovalPark:
        raise
      except Exception as exc:
        log.error(
          "Durable exact-write authorization failed for %s | exception_type=%s | error=%s",
          tool_name,
          type(exc).__name__,
          exc,
        )
        return None, {
          "code": "planned_write_authorization_persistence_failed",
          "message": (
            f"Tool '{tool_name}' could not persist its exact-write authorization."
          ),
        }

      approval_request_record = lifecycle.get("request")
      if prepared_business_model_context is not None:
        prepared_business_model_store, prepared_business_model_change = (
          prepared_business_model_context
        )
        from .prepared_business_model_store import PreparedBusinessModelLifecycle

        prepared_business_model_record = (
          await prepared_business_model_store.get_prepared_business_model_change(
            caller_kind=str(prepared_business_model_change["caller_kind"]),
            user_scope=str(prepared_business_model_change["user_scope"]),
            idempotency_locator=str(
              prepared_business_model_change["idempotency_locator"]
            ),
          )
        )
        if prepared_business_model_record is None:
          raise TrustedToolPlanError(
            "durable FMS BusinessModel plan disappeared after authorization"
          )
        if lifecycle.get("approved"):
          if (
            prepared_business_model_record.lifecycle
            is PreparedBusinessModelLifecycle.PENDING
          ):
            prepared_business_model_record = await prepared_business_model_store.transition_prepared_business_model_change(
              caller_kind=prepared_business_model_record.caller_kind,
              user_scope=prepared_business_model_record.user_scope,
              idempotency_locator=prepared_business_model_record.idempotency_locator,
              expected=PreparedBusinessModelLifecycle.PENDING,
              target=PreparedBusinessModelLifecycle.AUTHORIZED,
              approval_id=prepared_business_model_record.approval_id,
              approval_chain_id=prepared_business_model_record.approval_chain_id,
            )
          elif (
            prepared_business_model_record.lifecycle
            is PreparedBusinessModelLifecycle.SUPERSEDED_PRECOMMIT
          ):
            return None, business_model_skill_run_spent_error(
              autonomous=self._resolve_run_context().autonomous,
            )
          elif prepared_business_model_record.lifecycle in {
            PreparedBusinessModelLifecycle.DENIED,
            PreparedBusinessModelLifecycle.EXPIRED,
          }:
            return None, {
              "code": "planned_write_authorization_state_invalid",
              "message": "The durable BusinessModel plan is terminal and cannot execute.",
            }
          elif (
            prepared_business_model_record.lifecycle
            is PreparedBusinessModelLifecycle.AUTHORIZED
            and prepared_business_model_record.approval_id
            != getattr(approval_request_record, "approval_id", None)
          ):
            original_request = await prepared_business_model_store.get(
              prepared_business_model_record.approval_id
            )
            if original_request is None or original_request.state not in {
              "approved",
              "auto_approved",
            }:
              raise TrustedToolPlanError(
                "authorized FMS BusinessModel plan lost its original approval"
              )
            approval_request_record = original_request
            lifecycle["request"] = original_request
        elif (
          prepared_business_model_record.lifecycle
          is PreparedBusinessModelLifecycle.PENDING
          and prepared_business_model_record.approval_id
          == getattr(approval_request_record, "approval_id", None)
        ):
          prepared_business_model_record = await prepared_business_model_store.transition_prepared_business_model_change(
            caller_kind=prepared_business_model_record.caller_kind,
            user_scope=prepared_business_model_record.user_scope,
            idempotency_locator=prepared_business_model_record.idempotency_locator,
            expected=PreparedBusinessModelLifecycle.PENDING,
            target=PreparedBusinessModelLifecycle.DENIED,
            approval_id=prepared_business_model_record.approval_id,
            approval_chain_id=prepared_business_model_record.approval_chain_id,
          )
      try:
        if approval_request_record is None:
          raise TrustedToolPlanError("approval lifecycle returned no durable request")
        if trusted_plan is not None:
          trusted_plan.verify_approval_request(approval_request_record)
        else:
          assert registered_prepared_authorization is not None
          expected_identity = dict(
            registered_prepared_authorization.approval_identity
          )
          actual_identity = {
            field_name: getattr(
              approval_request_record,
              field_name,
              None,
            )
            for field_name in expected_identity
          }
          if actual_identity != expected_identity:
            raise TrustedToolPlanError(
              "approval row is not bound to the registered MCP plan"
            )
      except TrustedToolPlanError as exc:
        log.error(
          "Unbound exact-write approval for %s | exception_type=%s",
          tool_name,
          type(exc).__name__,
        )
        return None, self._approved_binding_error(
          "planned_write_authorization_identity_invalid",
          f"Tool '{tool_name}' approval did not bind the exact planned identity.",
          request=approval_request_record,
        )

      if tool_ctx is not None:
        tool_ctx.approval_id = approval_request_record.approval_id
        tool_ctx.approval_chain_id = approval_request_record.approval_chain_id
      if lifecycle.get("policy_modified_tool_args"):
        self._emit_approval_decided(
          tool_call_id,
          tool_name,
          outcome="approved",
          decision_source="planned_write_reinvocation_required",
          allow_tool_type_applied=lifecycle["allow_tool_type"],
          request=approval_request_record,
        )
        return None, {
          "code": "planned_write_reinvocation_required",
          "message": (
            f"Tool '{tool_name}' arguments changed during authorization; "
            "submit a new invocation so the exact change can be replanned."
          ),
        }
      if not lifecycle.get("approved"):
        error_code, decision_source = self._approval_refusal_code_and_source(
          approval_request_record
        )
        error_dict: Dict[str, Any] = {
          "code": error_code,
          "message": self._approval_denial_message(approval_request_record),
        }
        if approval_request_record is not None:
          error_dict["data"] = {
            "approval_id": approval_request_record.approval_id,
            "tool_call_id": tool_call_id,
          }
        self._emit_approval_decided(
          tool_call_id,
          tool_name,
          outcome="denied",
          decision_source=lifecycle.get("decision_source") or decision_source,
          allow_tool_type_applied=lifecycle["allow_tool_type"],
          request=approval_request_record,
        )
        return None, error_dict

      final_tool_input = lifecycle.get("tool_input", tool_input)
      approval_modified_prepared_input = final_tool_input != tool_input
      # A registered prepared call executes the bytes its registration prepared,
      # so arguments an approval decision rewrote could never reach the tool:
      # executing would run bytes other than the ones the approval row records.
      if (
        registered_prepared_call is not None
        and approval_modified_prepared_input
      ):
        return None, {
          "code": "tool_input_preparation_failed",
          "message": (
            f"Tool '{tool_name}' input changed after preparation; dispatch was denied."
          ),
        }
      if isinstance(registered_mcp_call, RegisteredMcpPlannedToolCall):
        final_tool_input = registered_mcp_call.materialize_authorized_input(
          approval_request_record.approval_id
        )
      self._emit_approval_decided(
        tool_call_id,
        tool_name,
        outcome="approved",
        decision_source=(
          lifecycle.get("decision_source")
          or (
            "delegated_auto_approved"
            if getattr(approval_request_record, "state", None) == "auto_approved"
            else "user_approved"
          )
        ),
        allow_tool_type_applied=lifecycle["allow_tool_type"],
        request=approval_request_record,
      )

    elif executable_approval is not None:
      approval_request_record = executable_approval.decision
      if tool_ctx is not None:
        tool_ctx.approval_id = approval_request_record.approval_id
        tool_ctx.approval_chain_id = approval_request_record.approval_chain_id
      if (
        registered_approval_declaration is not None
        and registered_approval_declaration.identity.route_kind == "mcp"
        and registered_approval_declaration.semantics.planning_policy.policy_id
        == "raw-patch-ops"
      ):
        from .raw_patch_authorization_store import encode_reference

        # The existing outward owner restores the immutable prepared payload,
        # verifies these original operands, and owns claim/receipt concurrency.
        final_tool_input = {
          **tool_input,
          "authorization_ref": encode_reference(approval_request_record.approval_id),
        }
      await self._record_durable_approval_decided(
        tool_call_id,
        tool_name,
        outcome="approved",
        decision_source="durable_approved_binding",
        request=approval_request_record,
      )

    elif static_needs_approval or dynamic_ask:
      if not isinstance(self._approval_route, NoApprovalRoute):
        allow_persistent = not dynamic_ask
        approval_reason = ir.pending_ask.message if ir.pending_ask is not None else ""
        approval_args_redacted: dict[str, Any] | None = None
        approval_args_hash: str | None = None
        if registered_approval_declaration is not None:
          assert registered_prepared_call is not None
          approval_args_redacted, approval_args_hash = (
            self._redact_registered_prepared_for_approval(
              tool_name,
              registered_prepared_call,
            )
          )
        execution_context = self._executing_context()
        lifecycle = await self._run_approval_lifecycle(
          executable_capture=_approval_lifecycle_helpers.ExecutableCapture(
            prepared_call=original_prepared_call,
            dispatch_context={
              "registry_scope": (
                {
                  "scope_type": registry_scope.scope_type,
                  "scope_id": registry_scope.scope_id,
                  "store_dir": registry_scope.store_dir,
                }
                if isinstance(registry_scope, RegistryScope)
                else {"scope_type": "none"}
              ),
              "call_index": call_index,
              "advertised_tool_names": (
                sorted(advertised_tool_names)
                if advertised_tool_names is not None else None
              ),
              "skill_run_id": skill_run_id,
              **({"job_id": self._run_context.job_id} if self._run_context.job_id else {}),
              "step_id": step_id,
              "workspace_dir": workspace_dir,
              "batch_id": batch_id,
              "capture_readable_resource_snapshot": capture_readable_resource_snapshot,
              "allow_uncertain_mcp_replay": allow_uncertain_mcp_replay,
              **(
                {
                  "fms_resume": {
                    "run_clock_iso": tool_ctx.planned_run_clock_iso,
                    "run_id": tool_ctx.planned_run_id,
                  }
                }
                if tool_ctx is not None and tool_ctx.planned_run_clock_iso
                else {}
              ),
            },
            job_id=execution_context.job_id if execution_context is not None else None,
            tenant_storage_id=(
              execution_context.tenant.storage_id
              if execution_context is not None and execution_context.tenant is not None
              else None
            ),
            credential_generation_ref=(
              self._capability_bind.credential_ref
              if is_anthropic_generation_ref(self._capability_bind.credential_ref)
              else None
            ),
            root_turn=self._executing_root_turn(),
          ),
          tool_call_id=tool_call_id,
          tool_name=tool_name,
          tool_input=tool_input,
          qualifier=qualifier,
          reason=approval_reason,
          allow_persistent=allow_persistent,
          approval_constraint=self._approval_constraint(
            tool_name,
            registered_approval_declaration,
          ),
          approval_reuse_mode=approval_reuse_mode,
          approval_reuse_key=approval_reuse_key,
          approval_args_redacted=approval_args_redacted,
          approval_args_hash=approval_args_hash,
          skill_run_id=skill_run_id,
          workspace_dir=workspace_dir,
          batch_id=batch_id,
        )
        approval_request_record = lifecycle.get("request")
        if not lifecycle.get("approved"):
          error_code, decision_source = self._approval_refusal_code_and_source(
            approval_request_record
          )
          error_dict = {
            "code": error_code,
            "message": self._approval_denial_message(approval_request_record),
          }
          if approval_request_record is not None:
            error_dict["data"] = {
              "approval_id": approval_request_record.approval_id,
              "tool_call_id": tool_call_id,
            }
          self._emit_approval_decided(
            tool_call_id,
            tool_name,
            outcome="denied",
            decision_source=lifecycle.get("decision_source") or decision_source,
            allow_tool_type_applied=lifecycle["allow_tool_type"],
            request=approval_request_record,
          )
          return None, error_dict
        final_tool_input = lifecycle["tool_input"] if "tool_input" in lifecycle else tool_input
        approval_modified_prepared_input = final_tool_input != tool_input
        # Same rule as the exact-plan branch: a registered prepared call cannot
        # carry arguments the approval decision rewrote.
        if (
          registered_prepared_call is not None
          and approval_modified_prepared_input
        ):
          return None, {
            "code": "tool_input_preparation_failed",
            "message": (
              f"Tool '{tool_name}' input changed after preparation; dispatch was denied."
            ),
          }
        self._emit_approval_decided(
          tool_call_id,
          tool_name,
          outcome="approved",
          decision_source=(
            "delegated_auto_approved"
            if getattr(approval_request_record, "state", None) == "auto_approved"
            else "user_approved"
          ),
          allow_tool_type_applied=lifecycle["allow_tool_type"],
          request=approval_request_record,
        )
      else:
        return None, {
          "code": "approval_required",
          "message": f"Tool '{tool_name}' requires approval but no approval handler is configured",
        }

    result: Optional[Any]
    error: Optional[Dict[str, Any]]
    if self._resolve_tool_class(tool_name) == "irreversible":
      if self._commercial_work_start is not None:
        recheck = self._commercial_irreversible_recheck
        if recheck is None:
          return None, {
            "code": "commercial_irreversible_authority_unavailable",
            "message": "Fresh commercial authority is unavailable.",
          }
        try:
          recheck(self._commercial_work_start)
        except Exception:
          return None, {
            "code": "commercial_irreversible_authority_invalid",
            "message": "Fresh commercial authority is invalid or expired.",
          }
    if local_handler is not None:
      input_schema_error = self._validate_local_tool_input(tool_call_id, tool_name, final_tool_input)
      if input_schema_error is not None:
        return None, input_schema_error

      if tool_ctx is None:
        raise AssertionError("local tool execution context was not created")
      local_kwargs: dict[str, Any] = {
        "call_index": call_index,
        "tool_ctx": tool_ctx,
      }
      if trusted_plan is not None:
        if (
          planned_executor is None
          or tool_ctx.trusted_plan is not trusted_plan
          or approval_request_record is None
          or not tool_ctx.approval_id
          or not tool_ctx.approval_chain_id
        ):
          return None, self._approved_binding_error(
            "planned_write_trusted_plan_lost",
            f"Tool '{tool_name}' lost its trusted exact-write authorization.",
            request=approval_request_record,
          )
        executor_parameters = inspect.signature(
          planned_executor
        ).parameters
        assert approval_request_record is not None
        assert tool_ctx.approval_id
        assert tool_ctx.approval_chain_id
        try:
          trusted_plan.verify_approval_request(
            approval_request_record
          )
        except TrustedToolPlanError as exc:
          log.error(
            "Exact-write authorization drift for %s | exception_type=%s",
            tool_name,
            type(exc).__name__,
          )
          return None, self._approved_binding_error(
            "planned_write_trusted_plan_lost",
            f"Tool '{tool_name}' lost its trusted exact-write authorization.",
            request=approval_request_record,
          )
        exact_kwargs = {
          "authorized_identity": trusted_plan.identity,
          "approval_id": tool_ctx.approval_id,
          "approval_chain_id": tool_ctx.approval_chain_id,
          **local_kwargs,
        }
        if "approval_request" in executor_parameters or any(
          parameter.kind is inspect.Parameter.VAR_KEYWORD
          for parameter in executor_parameters.values()
        ):
          exact_kwargs["approval_request"] = approval_request_record
        completed = await claim_original_call()
        if completed is not None:
          return completed
        if on_executed_prepared_call is not None:
          on_executed_prepared_call(
            registered_prepared_call
            if isinstance(registered_prepared_call, PreparedToolCall)
            else PreparedToolCall(final_tool_input)
          )
        try:
          exact_result = planned_executor(
            trusted_plan.prepared,
            **exact_kwargs,
          )
          if inspect.isawaitable(exact_result):
            exact_result = await exact_result
        except Exception as exc:
          log.error(
            "Exact-write execution failed for %s | exception_type=%s",
            tool_name,
            type(exc).__name__,
          )
          result, error = None, self._owner_failure_error(
            tool_name, final_tool_input, exc, code="local_tool_failed", tool_call_id=tool_call_id
          )
          note_unknown_execution(error)
        else:
          if type(exact_result) is not tuple or len(exact_result) != 2:
            raise TrustedToolPlanError(
              "exact planned-write executor must return a ToolResult pair"
            )
          result, error = exact_result
          execution_result_known = True
      else:
        if capture_readable_resource_snapshot:
          local_kwargs["capture_readable_resource_snapshot"] = True
        completed = await claim_original_call()
        if completed is not None:
          return completed
        if on_executed_prepared_call is not None:
          on_executed_prepared_call(
            registered_prepared_call
            if isinstance(registered_prepared_call, PreparedToolCall)
            else PreparedToolCall(final_tool_input)
          )
        try:
          result, error = await local_handler(final_tool_input, **local_kwargs)
        except Exception as exc:
          log.error(
            "Local tool failed for %s | exception_type=%s",
            tool_name,
            type(exc).__name__,
          )
          result, error = None, self._owner_failure_error(
            tool_name, final_tool_input, exc, code="local_tool_failed", tool_call_id=tool_call_id
          )
          note_unknown_execution(error)
        else:
          execution_result_known = True
    elif self._mcp.is_mcp_tool(tool_name):
      server = self._mcp.get_server_for_tool(tool_name)
      if (
        self._commercial_work_start is not None
        and server not in self._commercial_mcp_servers
      ):
        return None, {
          "code": "commercial_mcp_destination_denied",
          "message": "Commercial work cannot be dispatched to this MCP destination.",
        }
      per_user_server = bool(
        server
        and callable(getattr(self._mcp, "is_per_user_server", None))
        and self._mcp.is_per_user_server(server)
      )
      # Every MCP call reports whether its outcome is known: a call sent with
      # no result back may have run, and note_unknown_execution says so.
      invocation_report = McpInvocationReport(certainty="settled")
      if server and server in self._mcp_meta_inject_servers:
        meta, resolved_risk_user_id = await self._mcp_base_meta(
          tool_call_id=tool_call_id,
          skill_run_id=skill_run_id,
          workspace_dir=workspace_dir,
          batch_id=batch_id,
        )
        if (
          server == INVESTMENT_CAPABILITY_CLAIM_SERVER
          and lifecycle_tool_name in INVESTMENT_JOB_PRINCIPAL_TOOLS
        ) or (
          server == INVESTMENT_DESK_STATE_SERVER
          and lifecycle_tool_name in INVESTMENT_DESK_STATE_TOOLS
        ):
          run_context = self._resolve_run_context()
          executing_context = self._executing_context()
          try:
            claim_signer = getattr(self._mcp, "_user_claim_signer", None)
            broker_sign = getattr(claim_signer, "sign_investment_job_principal_claim", None)
            if (
              not investment_capability_signing_available()
              and callable(broker_sign)
            ):
              meta["investment_capability_claim"] = await asyncio.to_thread(
                broker_sign,
                tool_name=lifecycle_tool_name,
                jti=str(tool_call_id or ""),
              )
            else:
              meta["investment_capability_claim"] = (
                issue_investment_job_principal_claim(
                  user_id=str(resolved_risk_user_id or ""),
                  tenant=executing_context.tenant if executing_context is not None else None,
                  session_id=str(self._session_id or run_context.session_id or ""),
                  channel=str(self._channel or run_context.channel or ""),
                  tool_name=lifecycle_tool_name,
                  request_id=str(run_context.request_id or ""),
                  jti=str(tool_call_id or ""),
                )
              )
          except InvestmentCapabilityClaimError:
            return None, investment_capability_claim_unavailable_error(
              subject=f"tool '{lifecycle_tool_name}'",
            )
        elif (
          server == INVESTMENT_CAPABILITY_CLAIM_SERVER
          and lifecycle_tool_name in INVESTMENT_CAPABILITY_FACADE_TOOLS
        ):
          run_context = self._resolve_run_context()
          if (
            lifecycle_tool_name == "start_investment_run"
            and "external_refs" in final_tool_input
          ):
            return None, {
              "code": "investment_external_refs_not_allowed",
              "message": (
                "Investment run provenance references cannot be supplied by "
                "the model."
              ),
            }
          active_admission = current_skill_admission()
          try:
            reconciled_admission = reconcile_skill_admission(
              skill_name=run_context.skill,
              execution_limits=(
                run_context.admitted_skill_execution_limits
              ),
              active_admission=active_admission,
            )
          except (TypeError, ValueError):
            return None, investment_capability_claim_unavailable_error(
              subject=f"tool '{lifecycle_tool_name}'",
            )
          if reconciled_admission is None:
            if (
              lifecycle_tool_name in INVESTMENT_READBACK_FACADE_TOOLS
              and run_context.skill is None
              and active_admission is None
            ):
              trusted_skill = None
              admitted_limits = None
              effective_skill_run_id = str(
                skill_run_id
                or run_context.run_id
                or self._session_id
                or run_context.session_id
                or run_context.request_id
                or ""
              )
            else:
              return None, investment_capability_claim_unavailable_error(
                subject=f"tool '{lifecycle_tool_name}'",
              )
          else:
            trusted_skill = reconciled_admission.skill_name
            admitted_limits = reconciled_admission.execution_limits
            effective_skill_run_id = str(skill_run_id or "")
          trusted_research_file_id: int | None = None
          if lifecycle_tool_name == "start_quant_research":
            trusted_research_file_id = run_context.research_file_id
            request_payload = final_tool_input.get("request")
            if not isinstance(request_payload, dict):
              return None, {
                "code": "invalid_input",
                "message": (
                  "start_quant_research requires 'request' to be a JSON object "
                  "(not a JSON string)."
                ),
              }
            request_research_file_id = request_payload.get("research_file_id")
            if (
              isinstance(trusted_research_file_id, bool)
              or not isinstance(trusted_research_file_id, int)
              or not 1 <= trusted_research_file_id < (1 << 63)
              or isinstance(request_research_file_id, bool)
              or not isinstance(request_research_file_id, int)
              or request_research_file_id != trusted_research_file_id
            ):
              return None, investment_capability_claim_unavailable_error(
                subject=f"tool '{lifecycle_tool_name}'",
              )
          executing_context = self._executing_context()
          try:
            claim_signer = getattr(self._mcp, "_user_claim_signer", None)
            broker_sign = getattr(claim_signer, "sign_investment_capability_claim", None)
            if (
              not investment_capability_signing_available()
              and callable(broker_sign)
            ):
              meta["investment_capability_claim"] = await asyncio.to_thread(
                broker_sign,
                tool_name=lifecycle_tool_name,
                jti=str(tool_call_id or ""),
                skill_run_id=effective_skill_run_id,
                policy_bundle_hash=str(run_context.policy_bundle_hash or "") or None,
              )
            else:
              meta["investment_capability_claim"] = (
                issue_investment_capability_claim(
                  user_id=str(resolved_risk_user_id or ""),
                  tenant=executing_context.tenant if executing_context is not None else None,
                  session_id=str(self._session_id or run_context.session_id or ""),
                  skill_run_id=effective_skill_run_id,
                  channel=str(self._channel or run_context.channel or ""),
                  tool_name=lifecycle_tool_name,
                  request_id=str(run_context.request_id or ""),
                  jti=str(tool_call_id or ""),
                  skill=trusted_skill,
                  admitted_skill_execution_limits=admitted_limits,
                  policy_bundle_hash=str(run_context.policy_bundle_hash or ""),
                  research_file_id=trusted_research_file_id,
                )
              )
          except InvestmentCapabilityClaimError:
            return None, investment_capability_claim_unavailable_error(
              subject=f"tool '{lifecycle_tool_name}'",
            )
        completed = await claim_original_call()
        if completed is not None:
          return completed
        result, error = await ToolDispatcher._call_mcp_tool(
          self,
          tool_name,
          final_tool_input,
          prepared_call=registered_prepared_call,
          meta=meta,
          abort_event=abort_event,
          gateway_session=self._session if per_user_server else None,
          allow_uncertain_replay=allow_uncertain_mcp_replay,
          on_executed_prepared_call=on_executed_prepared_call,
          invocation_report=invocation_report,
          claim=execution_claim,
        )
      elif server and per_user_server:
        completed = await claim_original_call()
        if completed is not None:
          return completed
        result, error = await ToolDispatcher._call_mcp_tool(
          self,
          tool_name,
          final_tool_input,
          prepared_call=registered_prepared_call,
          abort_event=abort_event,
          gateway_session=self._session,
          allow_uncertain_replay=allow_uncertain_mcp_replay,
          on_executed_prepared_call=on_executed_prepared_call,
          invocation_report=invocation_report,
          claim=execution_claim,
        )
      elif server and server in self._mcp_session_inject_servers:
        final_tool_input = {**final_tool_input, "_session_id": self._session_id}
        completed = await claim_original_call()
        if completed is not None:
          return completed
        result, error = await ToolDispatcher._call_mcp_tool(
          self,
          tool_name,
          final_tool_input,
          prepared_call=registered_prepared_call,
          abort_event=abort_event,
          allow_uncertain_replay=allow_uncertain_mcp_replay,
          on_executed_prepared_call=on_executed_prepared_call,
          invocation_report=invocation_report,
          claim=execution_claim,
        )
      else:
        completed = await claim_original_call()
        if completed is not None:
          return completed
        result, error = await ToolDispatcher._call_mcp_tool(
          self,
          tool_name,
          final_tool_input,
          prepared_call=registered_prepared_call,
          abort_event=abort_event,
          allow_uncertain_replay=allow_uncertain_mcp_replay,
          on_executed_prepared_call=on_executed_prepared_call,
          invocation_report=invocation_report,
          claim=execution_claim,
        )
      execution_result_known = invocation_report.certainty == "settled"
      if not execution_result_known and error is not None:
        note_unknown_execution(error, invocation_report)
    else:
      refused_route = getattr(self._mcp, "get_refused_mcp_route", lambda _name: None)(
        tool_name
      )
      if isinstance(refused_route, RefusedMcpRoute):
        result, error = None, refused_route.call_error()
      else:
        result, error = None, {
          "code": "unknown_tool",
          "message": (
            f"Unknown tool: {tool_name}. No tool by that name exists in this "
            "session, so nothing ran; the names that run are the ones in your tool list."
          ),
        }

    if ir.warnings and error is None and result is not None and isinstance(result, dict):
      result = dict(result)
      result["_interceptor_warnings"] = ir.warnings

    if (
      prepared_business_model_context is not None
      and prepared_business_model_record is not None
      and prepared_business_model_record.lifecycle.value == "AUTHORIZED"
      and isinstance(result, dict)
      and isinstance(result.get("receipt"), dict)
    ):
      prepared_business_model_store, _ = prepared_business_model_context
      from .prepared_business_model_store import PreparedBusinessModelLifecycle

      receipt_payload = dict(result["receipt"])
      receipt_bytes = json.dumps(
        receipt_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
      ).encode("utf-8")
      receipt_status = str(receipt_payload.get("status") or "")
      if receipt_status == "FAILED_PRECOMMIT":
        error_data = result.get("error")
        error_data = error_data.get("data") if isinstance(error_data, dict) else None
        restoration = (
          error_data.get("restore")
          if isinstance(error_data, dict) and isinstance(error_data.get("restore"), dict)
          else None
        )
        file_restoration = (
          restoration.get("file")
          if isinstance(restoration, dict)
          and isinstance(restoration.get("file"), dict)
          else None
        )
        exact_restoration_proved = (
          isinstance(file_restoration, dict)
          and file_restoration.get("restored") is True
          and isinstance(file_restoration.get("target"), str)
          and bool(str(file_restoration.get("target")).strip())
          and isinstance(file_restoration.get("base_digest"), str)
          and len(str(file_restoration.get("base_digest"))) == 64
          and all(
            char in "0123456789abcdef"
            for char in str(file_restoration.get("base_digest"))
          )
        )
        if not exact_restoration_proved:
          result = None
          error = {
            "code": "planned_write_recovery_evidence_missing",
            "message": (
              "BusinessModel precommit failure did not prove exact restoration; "
              "the skill-run remains non-terminal for operator recovery."
            ),
          }
        else:
          restoration_bytes = json.dumps(
            restoration,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
          ).encode("utf-8")
          prepared_business_model_record = await prepared_business_model_store.transition_prepared_business_model_change(
            caller_kind=prepared_business_model_record.caller_kind,
            user_scope=prepared_business_model_record.user_scope,
            idempotency_locator=prepared_business_model_record.idempotency_locator,
            expected=PreparedBusinessModelLifecycle.AUTHORIZED,
            target=PreparedBusinessModelLifecycle.SUPERSEDED_PRECOMMIT,
            approval_id=prepared_business_model_record.approval_id,
            approval_chain_id=prepared_business_model_record.approval_chain_id,
            execution_receipt=receipt_bytes,
            restoration_digest=hashlib.sha256(restoration_bytes).hexdigest(),
          )
      elif receipt_status in {
        "COMMITTED",
        "COMMITTED_OUTBOX_FAILED",
        "COMMITTED_UNVERIFIED",
        "PARTIAL",
        "REPLAYED",
      }:
        child_refs = receipt_payload.get("child_refs")
        checkpoint_id = next(
          (
            str(ref.get("value"))
            for ref in child_refs
            if isinstance(ref, dict) and ref.get("kind") == "accept_checkpoint_id"
          ),
          None,
        ) if isinstance(child_refs, list) else None
        if checkpoint_id is not None:
          prepared_business_model_record = await prepared_business_model_store.transition_prepared_business_model_change(
            caller_kind=prepared_business_model_record.caller_kind,
            user_scope=prepared_business_model_record.user_scope,
            idempotency_locator=prepared_business_model_record.idempotency_locator,
            expected=PreparedBusinessModelLifecycle.AUTHORIZED,
            target=PreparedBusinessModelLifecycle.CONSUMED,
            approval_id=prepared_business_model_record.approval_id,
            approval_chain_id=prepared_business_model_record.approval_chain_id,
            execution_receipt=receipt_bytes,
            checkpoint_id=checkpoint_id,
            consumed_at=utc_now().isoformat(),
          )

    semantic_error = classify_semantic_tool_error(result)
    audit_outcome = self.settle_tool_result(
      tool_name,
      None,
      result,
      error,
      semantic_error,
      prepared_call=original_prepared_call,
    ).outcome if approval_request_record is not None else None

    if (
      executable_approval is not None
      and executable_approval.parent_attempt is not None
      and execution_result_known
    ):
      executable_approval.parent_attempt.result_known = True
    if (
      execution_claim is not None
      and executable_approval is not None
      and executable_approval.parent_attempt is None
      and execution_result_known
    ):
      assert executable_approval is not None
      store = self._approval_store
      assert store is not None
      try:
        await store._complete_executable_binding_for_executor(
          binding=executable_approval.binding,
          decision_state_version=executable_approval.decision.state_version,
          claim_token=execution_claim.token,
          tool_result=(result, error),
        )
      except ApprovalExecutableBindingError as exc:
        return None, self._approved_binding_error(
          f"approval_binding_{exc.code}",
          "The original call returned, but its exact outcome could not be retained.",
          next_call=(
            "Return this persistence failure to the original call's owner; "
            "inspect its effect rather than executing the call again."
          ),
        )

    await _audit_helpers.emit_execution_audit(
      approval_request_record,
      final_tool_input,
      approval_store=self._approval_store,
      outcome="success" if audit_outcome == OUTCOME_OK else "tool_error",
      error_summary=(
        str(error)[:500]
        if error is not None
        else semantic_error.get("message") if semantic_error is not None else None
      ),
      boundary_sanitizer=lambda value, sink: sanitize_boundary_value(
        value,
        sink=sink,
        boundary=self._secret_boundary,
      ),
    )
    return result, error

  def requires_approval(self, tool_name: str, tool_input: Dict[str, Any]) -> bool:
    """Return True when dispatch may enter an approval-owned wait.

    Exact-write handlers enter the durable approval lifecycle after planning
    even when their static tool policy is already allowed. The runner must not
    wrap that lifecycle in its generic tool timeout; the approval lifecycle has
    its own expiry and returns an approval-specific result.
    """
    route_absent = isinstance(self._approval_route, NoApprovalRoute)
    if route_absent:
      return False
    registered_declaration = self._registered_approval_declaration(tool_name)
    if registered_declaration is not None:
      registered_static_needs_approval = needs_human_approval(
        registered_declaration.semantics.effect,
        approval_constraint_for_mode(registered_declaration.semantics.approval.mode),
      )
      return self._requires_approval_with_qualifier(
        tool_name,
        tool_input,
        "",
        registered_static_needs_approval=registered_static_needs_approval,
      )
    qualifier = ""
    if (
      self._registered_code_declaration(tool_name) is None
      and self._approval_key_qualifier is not None
    ):
      try:
        qualifier = self._approval_key_qualifier(tool_name, tool_input) or ""
      except Exception:
        qualifier = ""
    return self._requires_approval_with_qualifier(
      tool_name,
      tool_input,
      qualifier,
    )

  def requires_approval_prepared(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> bool:
    """Classify one already-prepared call without selecting its route again."""

    if type(prepared_call) is not PreparedToolCall:
      raise TypeError("prepared_call must be an exact PreparedToolCall")
    tool_input = prepared_call.materialize_input()
    registered_declaration = self._registered_approval_declaration(tool_name)
    if registered_declaration is not None:
      if (
        registered_declaration.semantics.planning_policy.policy_id != "none"
      ):
        # Exact-write planning happens inside dispatch.  Timeout
        # classification runs before that boundary and therefore cannot
        # derive a plan-bound approval reuse key yet.  Such calls may enter
        # the approval lifecycle, so classify them conservatively without
        # executing the reuse-key policy against an absent plan.
        return True
      registered_static_needs_approval = (
        self.registered_approval_requirement(
          registered_declaration,
          prepared_call,
        )[0]
      )
      return self._requires_approval_with_qualifier(
        tool_name,
        tool_input,
        prepared_call.exact_backend or "",
        registered_static_needs_approval=registered_static_needs_approval,
      )
    if self._registered_code_declaration(tool_name) is not None:
      qualifier = prepared_call.exact_backend
      if qualifier is None:
        raise RuntimeError("registered code call lacks its exact backend")
    else:
      qualifier = ""
      if self._approval_key_qualifier is not None:
        try:
          qualifier = self._approval_key_qualifier(tool_name, tool_input) or ""
        except Exception:
          qualifier = ""
    return self._requires_approval_with_qualifier(
      tool_name,
      tool_input,
      qualifier,
    )

  def _requires_approval_with_qualifier(
    self,
    tool_name: str,
    tool_input: Dict[str, Any],
    qualifier: str,
    *,
    registered_static_needs_approval: bool | None = None,
  ) -> bool:
    if registered_static_needs_approval is True:
      return True
    if (
      registered_static_needs_approval is None
      and self._needs_approval(tool_name, tool_input, qualifier)
    ):
      return True
    if isinstance(self._approval_route, NoApprovalRoute):
      return False

    try:
      action = self._resolved_catalog_action(tool_name)
    except TrustedToolPlanError:
      # Dispatch will return the precise invalid-contract error. Keep the
      # generic timeout from masking that approval-bound planning path.
      return True
    if action is not None and action.planning_identity is not None:
      return True

    local_handler = self._local.get(tool_name)
    if local_handler is None:
      return False
    try:
      return self._planned_handler_hooks(
        tool_name,
        local_handler,
        catalog_action=action,
      ) is not None
    except TrustedToolPlanError:
      return True

  async def _run_approval_lifecycle(
    self,
    *,
    executable_capture: _approval_lifecycle_helpers.ExecutableCapture | None,
    tool_call_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    qualifier: str,
    reason: str,
    allow_persistent: bool,
    approval_constraint: ApprovalConstraint = "standard",
    approval_reuse_mode: ApprovalReuseMode = "legacy",
    approval_reuse_key: str | None = None,
    approval_identity: Mapping[str, Any] | None = None,
    prepared_authorization_payload: bytes | None = None,
    prepared_business_model_change: Mapping[str, Any] | None = None,
    resume_approval_request: PolicyApprovalRequest | None = None,
    approval_args_redacted: dict[str, Any] | None = None,
    approval_args_hash: str | None = None,
    skill_run_id: str | None = None,
    workspace_dir: str | None = None,
    batch_id: int | str | None = None,
  ) -> dict[str, Any]:
    # Every ask a capturing route raises passes here, the delegated child's too: it
    # authors its own ask on its own dispatcher. A money call's confirmation is read
    # from Risk first, goes on the ask, and is recorded on the request as its act and
    # instructions; with none, MoneyConfirmationRefused leaves no ask raised and
    # nothing parked. The act is the tool's own declaration, read before Risk is.
    original_tool_name = self._original_tool_name(tool_name)
    trade_record: TradeRecord | None = None
    if (
      _money_confirmation.needs_confirmation(original_tool_name)
      and self._resolve_tool_class(tool_name) == "irreversible"
    ):
      act = _money_confirmation.declared_trade_act(original_tool_name)

      async def read_risk(read_tool: str, read_input: dict[str, Any]) -> tuple[Any, Any]:
        return await self._read_risk_for_ask(
          read_tool,
          read_input,
          tool_call_id=tool_call_id,
          skill_run_id=skill_run_id,
          workspace_dir=workspace_dir,
          batch_id=batch_id,
        )

      confirmation = await _money_confirmation.read_money_confirmation(
        original_tool_name,
        tool_input,
        read_risk,
      )
      trade_record = _money_confirmation.trade_record_for_confirmation(
        original_tool_name, act, confirmation,
      )
      if approval_args_redacted is None or approval_args_hash is None:
        approval_args_redacted, approval_args_hash = self._redact_for_approval_request(
          tool_name,
          tool_input,
        )
      # Set after the arguments are hashed: the hash is over the model's input.
      approval_args_redacted = {**approval_args_redacted, CONFIRMATION_KEY: confirmation}
    return await _approval_lifecycle_helpers.run_approval_lifecycle(
      route=self._approval_route,
      session=route_session(self._approval_route),
      producer_session=self._session,
      executable_capture=executable_capture,
      tool_call_id=tool_call_id,
      tool_name=tool_name,
      tool_input=tool_input,
      qualifier=qualifier,
      reason=reason,
      allow_persistent=allow_persistent,
      approval_constraint=approval_constraint,
      approval_reuse_mode=approval_reuse_mode,
      approval_reuse_key=approval_reuse_key,
      trade_record=trade_record,
      approval_identity=approval_identity,
      prepared_authorization_payload=prepared_authorization_payload,
      prepared_business_model_change=prepared_business_model_change,
      resume_approval_request=resume_approval_request,
      approval_args_redacted=approval_args_redacted,
      approval_args_hash=approval_args_hash,
      resolve_run_context_fn=self._resolve_run_context,
      current_skill_admission_fn=current_skill_admission,
      redact_for_approval_request_fn=self._redact_for_approval_request,
      resolve_tool_class_fn=self._resolve_tool_class,
      await_user_approval_via_pending_tools_fn=self._await_user_approval_via_pending_tools,
      secret_boundary=getattr(self, "_secret_boundary", None),
    )

  async def run_registered_addin_approval_lifecycle(
    self,
    *,
    declaration: ToolRegistrationDeclaration,
    tool_call_id: str,
    prepared_call: PreparedToolCall,
    reason: str,
    allow_persistent: bool,
    approval_reuse_mode: ApprovalReuseMode,
    approval_reuse_key: str | None,
  ) -> dict[str, Any]:
    """Run approval with the exact add-in declaration's registered effect."""

    tool_input = prepared_call.materialize_input()
    approval_args_redacted, approval_args_hash = (
      self._redact_registered_declaration_for_approval(
        declaration,
        prepared_call,
      )
    )

    return await _approval_lifecycle_helpers.run_approval_lifecycle(
      route=self._approval_route,
      session=route_session(self._approval_route),
      producer_session=self._session,
      executable_capture=None,
      tool_call_id=tool_call_id,
      tool_name=declaration.identity.logical_name,
      tool_input=tool_input,
      qualifier="",
      reason=reason,
      allow_persistent=allow_persistent,
      approval_constraint=self._approval_constraint(
        declaration.identity.logical_name,
        declaration,
      ),
      approval_reuse_mode=approval_reuse_mode,
      approval_reuse_key=approval_reuse_key,
      approval_args_redacted=approval_args_redacted,
      approval_args_hash=approval_args_hash,
      resolve_run_context_fn=self._resolve_run_context,
      current_skill_admission_fn=current_skill_admission,
      redact_for_approval_request_fn=self._redact_for_approval_request,
      resolve_tool_class_fn=(
        lambda _tool_name: cast(ToolClass, declaration.semantics.effect)
      ),
      await_user_approval_via_pending_tools_fn=self._await_user_approval_via_pending_tools,
      secret_boundary=getattr(self, "_secret_boundary", None),
    )

  async def _await_user_approval_via_pending_tools(
    self,
    request: PolicyApprovalRequest,
    decision: PolicyApprovalDecision,
    *,
    nonce: str,
    resolved_qualifier: str,
    allow_persistent: bool,
    batch_admission: Any | None = None,
    durable_request: dict[str, Any] | None = None,
    park: ApprovalPark | None = None,
  ) -> dict[str, Any]:
    return await _approval_lifecycle_helpers.await_user_approval_via_pending_tools(
      session=(
        batch_admission.carrier.session
        if batch_admission is not None
        else route_session(self._approval_route)
      ),
      append_event_fn=self._boundary_event_log.append,
      request=request,
      decision=decision,
      nonce=nonce,
      resolved_qualifier=resolved_qualifier,
      allow_persistent=allow_persistent,
      log=log,
      batch_admission=batch_admission,
      durable_request=durable_request,
      park=park,
    )

  def _executing_context(self) -> ParentContext | None:
    """Read this execution's admitted context without deriving missing scope."""
    if self._identity is not None:
      return self._identity.context
    if self._spawning_turn is not None:
      return self._spawning_turn.context
    if self._session is not None:
      return getattr(self._session, "admitted_job_context", None)
    return None

  def _executing_root_turn(self) -> admission.RootTurnAdmission | None:
    """Read root admission only for this session's non-child execution."""
    if self._identity is not None:
      return None
    if self._spawning_turn is not None:
      return self._spawning_turn.root_turn
    ctx = self._executing_context()
    if ctx is None or ctx.children is not None:
      return None
    return admission.current_root_turn(self._session)

  def _resolve_run_context(self) -> RunContext:
    return _approval_lifecycle_helpers.resolve_run_context(
      run_context=self._run_context,
      session=self._session,
    )

  def _resolve_tool_class(self, tool_name: str) -> str:
    registered_declaration = self._registered_approval_declaration(tool_name)
    if registered_declaration is not None:
      return registered_declaration.semantics.effect
    if self._local_tool_classes is not None and tool_name in self._local:
      return self._local_tool_classes[tool_name]
    return _approval_lifecycle_helpers.resolve_tool_class(
      tool_name, mcp=self._mcp, resolve_server_policy_tool_class_fn=resolve_server_policy_tool_class
    )

  def _redact_for_approval_request(self, tool_name: str, tool_input: Dict[str, Any]) -> tuple[dict[str, Any], str]:
    return _approval_lifecycle_helpers.redact_for_approval_request(
      tool_name,
      tool_input,
    )

  def _redact_registered_prepared_for_approval(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> tuple[dict[str, Any], str]:
    return self._registered_approval_projection(
      tool_name,
      prepared_call,
      self.redact_prepared_tool_input(tool_name, prepared_call),
    )

  def _redact_registered_declaration_for_approval(
    self,
    declaration: ToolRegistrationDeclaration,
    prepared_call: PreparedToolCall,
  ) -> tuple[dict[str, Any], str]:
    return self._registered_approval_projection(
      declaration.identity.logical_name,
      prepared_call,
      self._redact_registered_declaration_input(
        declaration,
        prepared_call.materialize_input(),
      ),
    )

  def _registered_approval_projection(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
    redacted: Mapping[str, object],
  ) -> tuple[dict[str, Any], str]:
    enriched = enrich_trade_approval_args(
      tool_name,
      redacted,
    )
    return (
      enriched,
      _approval_lifecycle_helpers.hash_approval_arguments(
        prepared_call.materialize_input()
      ),
    )

  def _mcp_tool_argument_guidance(self, tool_name: str) -> str | None:
    guidance_name = tool_name
    get_original_tool_name = getattr(self._mcp, "get_original_tool_name", None)
    if callable(get_original_tool_name):
      try:
        guidance_name = str(get_original_tool_name(tool_name) or tool_name)
      except Exception:
        guidance_name = tool_name
    return tool_argument_guidance(guidance_name)

  def resolve_effective_tool_input(self, tool_name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
    return self._apply_dispatch_scope_default(tool_name, tool_input)

  def _apply_research_scope_default(
    self, tool_name: str, tool_input: Dict[str, Any],
  ) -> Dict[str, Any]:
    """Scope a research-file workspace tool to the session's active file.

    Only a tool whose schema has ``research_file_id`` is touched. An omitted id
    defaults to the active file when the schema requires it, or when the tool
    selects a model by ``model_path``/``context_ref`` and the caller gave no
    ``model_path``. Elsewhere an omitted id keeps its own meaning (a child's
    admission and a status/cancel call are not narrowed by chat selection). A
    required ``ticker`` is filled only when the effective id is the active
    file, so a ticker never describes another file. Explicit values are never
    overwritten.
    """

    schema = self.tool_input_schema(tool_name)
    properties = _schema_properties(schema)

    def omitted(field_name: str) -> bool:
      current = tool_input.get(field_name)
      return current is None or (isinstance(current, str) and not current.strip())

    original_name = tool_name
    get_original_tool_name = getattr(self._mcp, "get_original_tool_name", None)
    if callable(get_original_tool_name):
      try:
        original_name = str(get_original_tool_name(tool_name) or tool_name)
      except Exception:
        original_name = tool_name

    if original_name in {"filings_search", "transcripts_search"} and "universe" in properties:
      if (
        omitted("universe")
        and omitted("document_id")
        and omitted("sector")
        and omitted("cursor")
      ):
        executing_context = self._executing_context()
        binding = session_research_binding(
          self._session, executing_context=executing_context,
        )
        context_binding = getattr(executing_context, "research_binding", None)
        active_ticker = getattr(binding, "ticker", None) or (
          getattr(context_binding, "ticker", None)
          if context_binding is not None
          else None
        )
        if isinstance(active_ticker, str) and active_ticker.strip():
          return {**tool_input, "universe": [active_ticker.strip().upper()]}
      return tool_input

    if "research_file_id" not in properties:
      return tool_input
    required = schema.get("required", ())

    view = tool_input.get("view")
    default_corpus_scope = (
      original_name == "corpus_state"
      and (view is None or view in {"overview", "mapping_rows"})
      and tool_input.get("roles") is None
      and tool_input.get("statements") is None
      and omitted("plane")
      and omitted("page")
    )
    default_file = omitted("research_file_id") and (
      "research_file_id" in required
      or (
        ("model_path" in properties or "context_ref" in properties)
        and omitted("model_path")
      )
    )
    fill_ticker = "ticker" in required and omitted("ticker")
    if not default_file and not fill_ticker and not default_corpus_scope:
      return tool_input
    executing_context = self._executing_context()
    binding = session_research_binding(
      self._session, executing_context=executing_context,
    )
    context_binding = getattr(executing_context, "research_binding", None)
    scope = getattr(binding, "binding_scope", None)
    if (
      scope is None
      and context_binding is not None
      and getattr(context_binding, "research_file_id", None) is None
    ):
      scope = getattr(context_binding, "binding_scope", None)
    if binding.research_file_id is None and scope is None:
      return tool_input
    additions: Dict[str, Any] = {}
    # A caller-named ticker other than the active file's is a different
    # company's selector: the active file is not its default.
    stated_ticker = tool_input.get("ticker")
    active_ticker = getattr(binding, "ticker", None) or (
      getattr(context_binding, "ticker", None) if context_binding is not None else None
    )
    names_other_company = (
      isinstance(stated_ticker, str)
      and bool(stated_ticker.strip())
      and active_ticker is not None
      and stated_ticker.strip().upper() != str(active_ticker).strip().upper()
    )
    if default_file and binding.research_file_id is not None and not names_other_company:
      additions["research_file_id"] = binding.research_file_id
    effective_file_id = additions.get("research_file_id", tool_input.get("research_file_id"))
    matches_active_file = (
      effective_file_id is not None
      and (
        binding.research_file_id is None
        or str(effective_file_id).strip() == str(binding.research_file_id)
      )
    )
    if (
      fill_ticker
      and binding.ticker is not None
      and binding.research_file_id is not None
      and matches_active_file
    ):
      additions["ticker"] = binding.ticker
    if (
      default_corpus_scope
      and scope is not None
      and matches_active_file
      and not names_other_company
    ):
      if scope.statements:
        additions["statements"] = list(scope.statements)
      if scope.roles and view in {None, "mapping_rows"}:
        additions["roles"] = list(scope.roles)
    return {**tool_input, **additions} if additions else tool_input

  def _apply_dispatch_scope_default(self, tool_name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
    if tool_name in self._local:
      return tool_input
    if not self._mcp.is_mcp_tool(tool_name):
      return tool_input
    if not isinstance(tool_input, dict):
      return tool_input
    server = self._mcp.get_server_for_tool(tool_name)
    if not self._is_portfolio_mcp_server(server):
      return tool_input
    if self._has_explicit_portfolio_scope(tool_input):
      return tool_input
    scope = self._portfolio_dispatch_scope()
    if scope is None:
      return tool_input
    accepted_fields = self._portfolio_scope_fields_for_tool(tool_name, server)
    if not accepted_fields:
      return tool_input
    additions: dict[str, str] = {}
    portfolio_id = _scope_text(scope.get("portfolio_id"))
    portfolio_name = _scope_text(scope.get("portfolio_name"))
    if "portfolio_id" in accepted_fields and portfolio_id is not None:
      additions["portfolio_id"] = portfolio_id
    if "portfolio_name" in accepted_fields and portfolio_name is not None:
      additions["portfolio_name"] = portfolio_name
    if not additions:
      return tool_input
    return {**tool_input, **additions}

  @staticmethod
  def _is_portfolio_mcp_server(server: str | None) -> TypeGuard[str]:
    return (
      isinstance(server, str)
      and server.startswith("portfolio-")
      and server.endswith("-mcp")
    )

  @staticmethod
  def _has_explicit_portfolio_scope(tool_input: dict[str, Any]) -> bool:
    for key in _PORTFOLIO_SCOPE_FIELDS:
      if key not in tool_input:
        continue
      value = tool_input.get(key)
      if value is None:
        continue
      if isinstance(value, str) and not value.strip():
        continue
      return True
    return False

  def _portfolio_dispatch_scope(self) -> dict[str, Any] | None:
    scope = getattr(self._session, "dispatch_scope", None)
    if not isinstance(scope, dict):
      return None
    if scope.get("kind") != "portfolio":
      return None
    if scope.get("source") not in {"active_default", "user_selected"}:
      return None
    if _scope_text(scope.get("portfolio_name")) is None:
      return None
    return scope

  @staticmethod
  def _mcp_meta_run_context(
    *,
    skill_run_id: str | None,
    workspace_dir: str | None,
  ) -> dict[str, str]:
    """The run identity a registered MCP call carries in its meta."""

    context: dict[str, str] = {}
    routed_skill_run_id = str(skill_run_id or "").strip()
    if routed_skill_run_id:
      context["skill_run_id"] = routed_skill_run_id
    if workspace_dir is not None:
      context["workspace_dir"] = workspace_dir
    return context

  async def _mcp_base_meta(
    self,
    *,
    tool_call_id: str,
    skill_run_id: str | None,
    workspace_dir: str | None,
    batch_id: int | str | None,
  ) -> tuple[dict[str, Any], int | None]:
    """The identity every call to a meta-injected MCP server carries.

    The money call and the read of Risk made at its ask are both built here, so
    the read runs under the identity and meta the call will.
    """

    resolved_risk_user_id = (
      self._risk_user_id
      if (
        isinstance(self._risk_user_id, int)
        and not isinstance(self._risk_user_id, bool)
        and self._risk_user_id > 0
      )
      else None
    )
    if self._credentials_resolver_active and resolved_risk_user_id is None:
      raise RuntimeError("MCP meta user_id is required in strict mode")
    meta: dict[str, Any] = {
      "session_id": self._session_id,
      "user_id": str(resolved_risk_user_id) if resolved_risk_user_id is not None else None,
      "channel": self._channel,
      "role": self._role,
    }
    # A gateway-minted session carries an issuer for the delegated bearer an
    # agent tool callback presents (purpose=agent_tool_callback, one per turn);
    # a session without one (a runtime child restored from launch secrets)
    # presents its own token, whose stored purpose already names the runtime.
    # The issuer is awaited: a placed runtime states the bearer to its edge off
    # the event loop, and a refused statement raises before any call is sent.
    callback_issuer: Callable[[str], Awaitable[str]] | None = getattr(
      self._session, "tool_callback_token_issuer", None,
    )
    caller_session_token = getattr(self._session, "session_token", None)
    if callable(callback_issuer):
      meta["session_token"] = await callback_issuer(
        str(self._run_context.request_id or tool_call_id or self._session_id)
      )
    elif caller_session_token is not None:
      meta["session_token"] = caller_session_token
    research_binding = session_research_binding(
      self._session, executing_context=self._executing_context(),
    )
    if research_binding.research_file_id is not None:
      meta["research_file_id"] = research_binding.research_file_id
    meta.update(
      self._mcp_meta_run_context(
        skill_run_id=skill_run_id,
        workspace_dir=workspace_dir,
      )
    )
    # A session-scoped run keeps its ``[S_N]`` rows in the session registry,
    # which the run id in this meta does not name; a product route a tool
    # calls back into reads them only from the scope it is handed. A run
    # scope is the run id above, so it adds nothing.
    declared_registry_scope = self._resolve_run_context().registry_scope
    if (
      isinstance(declared_registry_scope, RegistryScope)
      and declared_registry_scope.scope_type == "session"
    ):
      meta["registry_scope_type"] = declared_registry_scope.scope_type
      meta["registry_scope_id"] = declared_registry_scope.scope_id
    if batch_id is not None:
      meta["batch_id"] = str(batch_id)
    return meta, resolved_risk_user_id

  async def _read_risk_for_ask(
    self,
    read_tool: str,
    read_input: dict[str, Any],
    *,
    tool_call_id: str,
    skill_run_id: str | None,
    workspace_dir: str | None,
    batch_id: int | str | None,
  ) -> tuple[Any, Any]:
    """Call one of Risk's confirmation reads as the money call itself would be sent.

    It never replays on an unknown outcome: composing a cancel confirmation stores
    an instruction each time it runs.
    """

    exposed_name = self._mcp.resolve_tool_name(_money_confirmation.READS_SERVER, read_tool)
    if exposed_name is None:
      return None, {"code": "unknown_tool", "message": f"Unknown tool: {read_tool}"}
    server = self._mcp.get_server_for_tool(exposed_name)
    per_user_server = bool(
      server
      and callable(getattr(self._mcp, "is_per_user_server", None))
      and self._mcp.is_per_user_server(server)
    )
    kwargs: dict[str, Any] = {"allow_uncertain_replay": False}
    if server and server in self._mcp_meta_inject_servers:
      kwargs["meta"], _ = await self._mcp_base_meta(
        tool_call_id=tool_call_id,
        skill_run_id=skill_run_id,
        workspace_dir=workspace_dir,
        batch_id=batch_id,
      )
      if per_user_server:
        kwargs["gateway_session"] = self._session
    elif server and per_user_server:
      kwargs["gateway_session"] = self._session
    elif server and server in self._mcp_session_inject_servers:
      read_input = {**read_input, "_session_id": self._session_id}
    return await self._mcp.call_tool(exposed_name, read_input, **kwargs)

  def tool_input_schema(
    self, tool_name: str, server: str | None = None,
  ) -> Mapping[str, Any]:
    """The named tool's full input schema, from its live definition."""

    if tool_name in self._local:
      schema, _error = self._active_local_tool_schema(tool_name)
      if schema is not None:
        return schema
    if server is None and self._mcp.is_mcp_tool(tool_name):
      server = self._mcp.get_server_for_tool(tool_name)
    try:
      definitions = self._get_tool_definitions() if self._get_tool_definitions is not None else ()
    except Exception:
      return {}
    original_name = self._original_tool_name(tool_name)
    candidate_names = {tool_name, original_name}
    if server:
      candidate_names.add(f"mcp__{server}__{original_name}")
    for definition in definitions:
      if not isinstance(definition, Mapping):
        continue
      if str(definition.get("name") or "") not in candidate_names:
        continue
      schema = definition.get("input_schema")
      if schema is None:
        schema = definition.get("inputSchema")
      return schema if isinstance(schema, Mapping) else {}
    return {}

  def _portfolio_scope_fields_for_tool(self, tool_name: str, server: str) -> set[str]:
    return set(_schema_properties(self.tool_input_schema(tool_name, server))) & _PORTFOLIO_SCOPE_FIELDS

  def _coerce_stringified_json_fields(
    self, tool_name: str, tool_input: Dict[str, Any],
  ) -> Dict[str, Any]:
    """Replace a stringified array/object argument with its parsed value.

    A string that parses to the schema's expected array/object is the model's
    stringified form of that field (the D-5 judgment evidence), so every door
    receives the typed value. Anything else passes through untouched: the tool
    that owns the field's validation answers it.
    """

    properties = _schema_properties(self.tool_input_schema(tool_name))
    if not properties:
      return tool_input
    coerced: Dict[str, Any] | None = None
    for field_name, field_schema in properties.items():
      if not isinstance(field_schema, Mapping) or field_name not in tool_input:
        continue
      value = tool_input[field_name]
      if not isinstance(value, str):
        continue
      expected_types = field_schema.get("type")
      if isinstance(expected_types, str):
        expected_types = [expected_types]
      if not isinstance(expected_types, (list, tuple)):
        continue
      stripped = value.strip()
      expected = next(
        (
          kind for kind, opener in (("array", "["), ("object", "{"))
          if kind in expected_types and stripped.startswith(opener)
        ),
        None,
      )
      if expected is None:
        continue
      try:
        parsed = json.loads(stripped)
      except json.JSONDecodeError:
        continue
      if not isinstance(parsed, list if expected == "array" else dict):
        continue
      if coerced is None:
        coerced = dict(tool_input)
      coerced[field_name] = parsed
    return coerced if coerced is not None else tool_input

  def _original_tool_name(self, tool_name: str) -> str:
    get_original_tool_name = getattr(self._mcp, "get_original_tool_name", None)
    if callable(get_original_tool_name):
      try:
        original = str(get_original_tool_name(tool_name) or tool_name)
        if original:
          return original
      except Exception:
        pass
    if tool_name.startswith("mcp__"):
      parts = tool_name.split("__", 2)
      if len(parts) == 3 and parts[2]:
        return parts[2]
    return tool_name

  async def _call_mcp_tool(
    self,
    tool_name: str,
    tool_input: Dict[str, Any],
    *,
    prepared_call: PreparedToolCall | None = None,
    meta: Dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: Any | None = None,
    allow_uncertain_replay: bool = True,
    on_executed_prepared_call: (
      Callable[[PreparedToolCall], None] | None
    ) = None,
    invocation_report: McpInvocationReport,
    claim: _ExecutionClaim | None = None,
  ) -> ToolResult:
    # The class is the add-in's own registration, never Risk's manifest. A money
    # call that names no claim is refused here before anything is sent; the
    # check reads only the passed claim, never ``meta``.
    is_money_call = self._resolve_tool_class(tool_name) == "irreversible"
    if is_money_call and claim is None:
      # A parent may already hold a claim for this call and learn its outcome
      # only from the child's result frame. A refusal is no result to record:
      # the claim stays outcome-unknown, as for any call refused after it.
      invocation_report.certainty = "unknown"
      return None, self._approved_binding_error(
        MONEY_CALL_WITHOUT_CAPTURED_APPROVAL,
        f"Tool '{tool_name}' is a money call and carries no captured approval "
        "claim; nothing was sent.",
        next_call=(
          "Do not retry this call. A money call runs only from an approval a "
          "person decided on a route that captured it."
        ),
      )
    kwargs: Dict[str, Any] = {}
    # The caller cannot name an approval: these keys are set below from the
    # passed claim alone, and any incoming copy is dropped.
    effective_meta = {
      key: value
      for key, value in (meta or {}).items()
      if key not in _APPROVAL_META_KEYS
    }
    if is_money_call:
      assert claim is not None
      effective_meta[APPROVAL_ID_META_KEY] = claim.approval_id
      effective_meta[APPROVAL_CLAIM_META_KEY] = claim.token
      if (
        claim.cancel_instruction_id is not None
        and trade_act_for_tool(self._original_tool_name(tool_name)) == "cancel_order"
      ):
        # The instruction the cancel's request recorded; never an argument or a
        # caller's ``meta`` (dropped above). A cancel that recorded none names none.
        effective_meta[CANCEL_INSTRUCTION_META_KEY] = claim.cancel_instruction_id
    commercial = self._commercial_work_start
    server = self._mcp.get_server_for_tool(tool_name)
    if commercial is not None and server in self._commercial_mcp_servers:
      commercial_claim = commercial.claim
      authorization = commercial.authorization
      effective_meta["hank_commercial"] = {
        "tool_name": tool_name,
        "execution_context_id": str(commercial_claim.context_id),
        "work_authorization_id": str(authorization.authorization_id),
        "workflow_run_id": str(authorization.workflow_run_id),
        "entitlement_revision": commercial_claim.entitlement_revision,
        "request_id": authorization.request_id,
        "session_id": authorization.session_id,
        "operation": authorization.operation,
        "capability_id": authorization.capability_id,
        "provider": authorization.provider,
        "billing_mode": authorization.billing_mode,
      }
    if effective_meta:
      kwargs["meta"] = effective_meta
    if abort_event is not None:
      kwargs["abort_event"] = abort_event
    if gateway_session is not None:
      kwargs["gateway_session"] = gateway_session
    kwargs["allow_uncertain_replay"] = allow_uncertain_replay
    transport_input: Dict[str, Any] | PreparedToolCall = tool_input
    if prepared_call is not None:
      if type(prepared_call) is not PreparedToolCall:
        raise TypeError("prepared_call must be an exact PreparedToolCall")
      transport_input = PreparedToolCall(
        tool_input,
        prepared_call.exact_backend,
      )
    if on_executed_prepared_call is not None:
      executed_prepared_call = (
        transport_input
        if isinstance(transport_input, PreparedToolCall)
        else PreparedToolCall(transport_input)
      )
      on_executed_prepared_call(executed_prepared_call)
    # The call has no deadline, and a callback late in it presents the turn's delegated
    # bearer: the session keeps that bearer's edge binding stated while the call runs.
    keep_bound = getattr(self._session, "tool_callback_binding_keeper", None)
    presented = effective_meta.get("session_token")
    binding_kept = keep_bound(presented) if callable(keep_bound) and isinstance(presented, str) else None
    async with (
      binding_kept
      if isinstance(binding_kept, contextlib.AbstractAsyncContextManager)
      else contextlib.nullcontext()
    ):
      result, error = await self._mcp.call_tool_reporting(
        tool_name,
        transport_input,
        invocation_report=invocation_report,
        **kwargs,
      )
    if isinstance(error, dict) and "tool_usage_hint" not in error and _is_mcp_validation_error(error):
      hint = self._mcp_tool_argument_guidance(tool_name)
      if hint:
        error = dict(error)
        error["tool_usage_hint"] = hint
    if result is not None and error is None:
      policy = load_server_policy_module()
      capture = getattr(policy, "capture_tool_source_pack", None)
      if capture is not None:
        capture(tool_name, self._source_pack_session, result, tool_input, log)
    return result, error


  @staticmethod
  def _normalize_needs_approval(
    needs_approval: Callable[..., bool] | None,
  ) -> NeedsApprovalCallback:
    return _runtime_helpers.normalize_needs_approval(needs_approval)

  @staticmethod
  def _approval_refusal_code_and_source(
    request: PolicyApprovalRequest | None,
  ) -> tuple[str, ApprovalDecisionSource]:
    state = request.state if request is not None else None
    if state == "auto_denied":
      return "policy_denied", "policy_denied"
    if state == "expired":
      return "approval_expired", "expired"
    return "user_denied", "user_denied"

  @staticmethod
  def _approval_denial_message(request: PolicyApprovalRequest | None) -> str:
    """Who refused the call, with the decider's reason; the call did not run."""
    reason = request.decision_reason if request is not None else None
    because = f": {reason}" if reason else ""
    state = request.state if request is not None else None
    if state == "auto_denied":
      return f"The approval policy denied this call{because}. It did not run."
    if state == "expired":
      return "The approval request expired before anyone decided it. The call did not run."
    return (
      f"The user declined this call{because}. It did not run; whether anything "
      "runs in its place is the user's choice."
    )

  def _emit_approval_decided(
    self,
    tool_call_id: str,
    tool_name: str,
    *,
    outcome: str,
    decision_source: ApprovalDecisionSource,
    allow_tool_type_applied: bool,
    request: PolicyApprovalRequest | None = None,
    decision_reason: str | None = None,
    approval_id: str | None = None,
  ) -> dict[str, Any] | None:
    return _audit_helpers.emit_approval_decided(
      self._boundary_event_log,
      tool_call_id,
      tool_name,
      outcome=outcome,
      decision_source=decision_source,
      allow_tool_type_applied=allow_tool_type_applied,
      approval_id=request.approval_id if request is not None else approval_id,
      decision_reason=request.decision_reason if request is not None else decision_reason,
      vote_decided_at=request.decided_at if request is not None else None,
      time_fn=time.time,
    )

  async def _record_durable_approval_decided(
    self,
    tool_call_id: str,
    tool_name: str,
    *,
    outcome: str,
    decision_source: ApprovalDecisionSource,
    request: PolicyApprovalRequest | None = None,
  ) -> None:
    """Record a durable binding's decision where its ask is recorded.

    The ask reaches the live log and the session's durable log at the park;
    the decision arrives in a later Continue, whose live log the replayed
    transcript never reads, so it is persisted to the durable log as well.
    """
    event = self._emit_approval_decided(
      tool_call_id,
      tool_name,
      outcome=outcome,
      decision_source=decision_source,
      allow_tool_type_applied=False,
      request=request,
    )
    session_log = getattr(self._session, "agent_session_log", None)
    if event is None or session_log is None:
      return
    try:
      await session_log.append(event)
    except Exception:
      log.warning(
        "Failed to persist approval decided event for %s | failure=true",
        tool_call_id,
      )
