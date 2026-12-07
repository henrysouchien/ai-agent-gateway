"""Host-side admission: the one producer of a job's admitted context.

``admit(request, parent, owners=...)`` is the D2 seam of
``docs/design/execution-boundary-consolidation-design-2026-09-24.md`` §3. It
reads the owner registrations handed to it in ``owners`` and returns an
``AdmittedContext`` or the existing owner's refusal; it writes nothing. The
context holds the exact tool and approval authorities its consumers execute;
``AdmittedContextWire`` is only their journal projection. Its side effects
are log lines: one ``admitted`` line and one line per unknown name.

``budget_share`` records observed remaining spend, including overruns and an
unknown value; ``runner_soft_budget`` owns spend containment. Fresh spawns
default to depth two (root 0 → lead 1 → worker 2); the bound is
``AdmissionOwners.containment.max_spawn_depth``, which ``ContainmentSettings``
reads from the ``max_spawn_depth`` run setting, and a negative value disables it. At
the deepest tier the executable grant omits ``run_agent``; continuations retain
their original grant and lineage without applying a fresh-spawn bound.
"""

from __future__ import annotations

from collections.abc import Iterable

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Generic, Literal, Protocol, TypeVar, cast, get_args, overload
from types import MappingProxyType
from uuid import uuid4

from agent_workflow_contracts import AdmittedTask, OperationUnavailable, ResolvedAuthority
from agent_workflow_contracts.models import (
  AdmittedContextWire,
  AdmittedLineage,
  AdmittedResearchBinding,
  AdmittedTenant,
  DeclaredToolNotHeld,
  SelectionPresetLayer,
  SelectionPresetProvenance,
  SelectionProvenance,
)
from model_authority.bind import CapabilityBind
from model_authority.binding import RunMode
from pydantic import JsonValue
from model_authority.selection import ProductModelSelectionPolicy, SelectionSnapshot

from hank_model_transport.capability_execution import (
  BoundCapabilityExecution,
  CapabilityExecutionResolver,
  preset_selection_snapshot,
)
from .approval_route import (
  ApprovalRoute,
  DurableLocalApprovalRoute,
  NoApprovalRoute,
  child_approval_route,
  route_policy,
  session_approval_route,
)
from .child_environment import AUTONOMOUS_CHILD_ENVIRONMENT, CHILD_ENVIRONMENT_ALLOWLISTS
from .containment_settings import ContainmentSettings
from hank_model_transport.policy_imports import require_inherited_role
from .role_validation import require_exact_role
from .session import session_owner_user_id
from .sub_agent_helpers import RUN_AGENT_TOOL_NAME
from .tool_availability import SkillDeclaration, ToolAnswer, ToolRulesDocument, tool_answer_record
from .approval_store import SQLiteApprovalStore
from hank_model_transport.providers.anthropic_oauth import is_anthropic_generation_ref

log = logging.getLogger("agent_gateway.admission")

# The closed refusal vocabulary is the typed schema of ``Refusal.reason``; every refusal this module returns names one of these.
RefusalReason = Literal[
  "session_unauthenticated",
  "tenant_mismatch",
  "grant_exceeds_parent",
  "invite_effect_not_allowed",
  "handle_not_granted",
  "binding_not_granted",
  "binding_ambiguous",
  "depth_exceeded",
]
Placement = Literal["in_process", "local_stub", "hosted_stub"]


@dataclass(frozen=True, slots=True)
class Refusal:
  reason: RefusalReason
  owner: str
  detail: str
  classification: Literal["resource"] | None = None
  next_call: str | None = None


@dataclass(frozen=True, slots=True)
class SpawnRequest:
  """One request to start a job from a registered operation (design §3.1)."""

  operation: str
  task: str
  brief_ref: str | None = None
  handles: tuple[str, ...] = ()
  binding: AdmittedResearchBinding | None = None
  effort: str | None = None
  role: str | None = None
  # A published preset name that starts a new subtree scope (design §6.4).
  model_preset: str | None = None
  # Context names this spawn already holds (batch producer handles, portfolio).
  supplied_context_keys: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ContinueRequest:
  """Continue the exact job resolved by the existing task registry."""

  job_id: str
  cause: Literal["continuation", "revive", "placement_lost"] = "continuation"
  message: str | None = None


@dataclass(frozen=True, slots=True)
class MessageRequest:
  """Send within the existing tree roster; references do not grant access."""

  from_job_id: str
  to_job_id: str
  body: str
  handle_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HandleRequest:
  """Read a handle as the job identified by the trusted caller context."""

  handle: str
  reader_job_id: str


@dataclass(frozen=True, slots=True)
class ParentContext:
  """What ``admit`` narrows from.

  The root is minted from the turn's session by :func:`root_context`; at the
  root ``children`` and ``tool_ids`` are ``None``: the session may start any
  operation its catalog resolves. What a child of the root has is the
  tool-availability owner's answer, bounded by the user's settings and the
  authority view. ``tool_answer`` is this context's own answer when it was
  admitted in this process: a child's owner question takes it as its
  ``parent_answer``.
  """

  tenant: AdmittedTenant | None
  research_binding: AdmittedResearchBinding
  children: tuple[str, ...] | None
  tool_ids: frozenset[str] | None
  withheld: frozenset[str]
  handle_grants: frozenset[str]
  remaining_usd: float | None
  job_id: str | None
  depth: int
  approval_route: ApprovalRoute[object, object]
  selection_snapshot: SelectionSnapshot | None = None
  # Provenance of this context's own bind; descendants inherit its preset.
  selection_provenance: SelectionProvenance | None = None
  tool_answer: ToolAnswer | None = None


@dataclass(frozen=True, slots=True)
class RootTurnAdmission:
  """One turn's exact root authority, captured before its first tool call."""

  job_id: str | None
  turn_id: str
  tenant: AdmittedTenant | None
  capability_bind: CapabilityBind
  credential_generation_ref: str | None
  tool_grant: Mapping[str, object]
  research_binding: AdmittedResearchBinding
  selection_snapshot: SelectionSnapshot | None
  selection_provenance: SelectionProvenance | None
  approval_route_kind: str
  approval_route: ApprovalRoute[Any, Any] = field(repr=False, compare=False)
  policy_generation_ref: str | None = None


def admit_root_turn(
  context: ParentContext,
  *,
  execution: BoundCapabilityExecution,
  tool_grant: Mapping[str, object],
  approval_route: ApprovalRoute[Any, Any],
) -> RootTurnAdmission:
  """Capture owner facts without selecting authority or materializing credentials."""

  bind = execution.bind
  return RootTurnAdmission(
    job_id=context.job_id,
    turn_id="turn:" + uuid4().hex,
    tenant=context.tenant,
    capability_bind=bind,
    credential_generation_ref=(
      bind.credential_ref if is_anthropic_generation_ref(bind.credential_ref) else None
    ),
    tool_grant=MappingProxyType(dict(tool_grant)),
    research_binding=context.research_binding,
    selection_snapshot=context.selection_snapshot,
    selection_provenance=context.selection_provenance,
    approval_route_kind=_approval_route_name(approval_route),
    approval_route=approval_route,
  )


def capture_root_turn(session: Any, admission: RootTurnAdmission) -> None:
  """Install the exact admission the root park closure reads."""

  session.admitted_root_turn = admission


def current_root_turn(session: Any) -> RootTurnAdmission | None:
  """Read the captured turn; never infer it from a session or skill identity."""

  return getattr(session, "admitted_root_turn", None)


async def record_root_turn_admission(
  store: SQLiteApprovalStore,
  admission: RootTurnAdmission,
) -> RootTurnAdmission:
  """Persist the route owner's policy generation, then the private root snapshot."""

  policy = route_policy(admission.approval_route)
  if policy is None or admission.job_id is None or admission.tenant is None:
    return admission
  generation = await store.record_policy_generation(
    policy_id=cast(Any, policy).policy_id,
    policy_version=cast(Any, policy).policy_version,
    policy_bundle_hash=cast(Any, policy).policy_bundle_hash,
  )
  recorded = replace(admission, policy_generation_ref=generation.generation_ref)
  await store.record_root_turn(
    job_id=admission.job_id,
    turn_id=recorded.turn_id,
    tenant_storage_id=admission.tenant.storage_id,
    capability_bind=recorded.capability_bind.to_json(),
    credential_generation_ref=recorded.credential_generation_ref,
    effective_grant=recorded.tool_grant,
    research_binding=recorded.research_binding.model_dump(mode="json"),
    selection_snapshot=(
      recorded.selection_snapshot.to_json()
      if recorded.selection_snapshot is not None else {}
    ),
    selection_provenance=(
      recorded.selection_provenance.model_dump(mode="json")
      if recorded.selection_provenance is not None else None
    ),
    approval_route_kind=recorded.approval_route_kind,
    policy_generation_ref=generation.generation_ref,
  )
  return recorded


class RootParkStore(Protocol):
  """The ledger operation used to attach a root turn's parked executable."""

  async def link_root_turn_executable_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    turn_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
  ) -> None: ...


async def link_root_park(
  store: RootParkStore,
  admission: RootTurnAdmission,
  *,
  approval_id: str,
  tool_call_id: str,
  nonce: str,
) -> None:
  """Attach an existing executable binding without copying its private operands."""

  if admission.job_id is None or admission.tenant is None:
    return
  await store.link_root_turn_executable_binding(
    approval_id=approval_id,
    job_id=admission.job_id,
    turn_id=admission.turn_id,
    tool_call_id=tool_call_id,
    nonce=nonce,
    tenant_storage_id=admission.tenant.storage_id,
  )


def root_preset_layer(
  selection_policy: ProductModelSelectionPolicy | None,
  *,
  chosen_by_session: bool,
) -> SelectionPresetLayer | None:
  """Project the winning preset's layer without selecting a model or role map."""

  if chosen_by_session:
    return "request"
  if selection_policy is None:
    return None
  return selection_policy.default_preset_source or "policy_default"


def default_root_provenance(
  selection_policy: ProductModelSelectionPolicy | None,
) -> SelectionProvenance:
  """Record a root with no requested role, effort or session preset."""

  return SelectionProvenance(
    role=None, role_source=None, effort_source=None, preset=None,
    preset_layer=root_preset_layer(selection_policy, chosen_by_session=False),
  )


def root_context(
  session: Any | None,
  *,
  withheld_tools: frozenset[str],
  research_file_id: int | None,
  ticker: str | None = None,
  remaining_usd: float | None = None,
  selection_snapshot: SelectionSnapshot | None = None,
  selection_provenance: SelectionProvenance | None,
  job_id: str | None = None,
  tool_answer: ToolAnswer | None = None,
) -> ParentContext:
  """Capture a root turn with its owner's provenance; never re-root a child.

  Explicit ``None`` records an unavailable original selection source.
  ``job_id`` names the job this root executes as (a job-launched run, or the
  job an approval continuation parked under); ``None`` roots the session's own.
  """

  admitted: ParentContext | None = getattr(session, "admitted_job_context", None)
  if admitted is not None and admitted.children is not None:
    return admitted

  tenant = (
    AdmittedTenant(
      tenant_id=getattr(session, "tenant_id", None),
      storage_id=session_owner_user_id(session),
      role=require_inherited_role(session),
    )
    if session is not None
    else None
  )
  context = root_context_from_identity(
    tenant=tenant,
    job_id=getattr(session, "session_id", None) if job_id is None else job_id,
    tool_ids=None,
    withheld_tools=withheld_tools,
    research_binding=AdmittedResearchBinding(
      research_file_id=research_file_id,
      ticker=ticker,
    ),
    approval_route=session_approval_route(session),
    remaining_usd=remaining_usd,
    selection_snapshot=selection_snapshot,
    selection_provenance=selection_provenance,
    tool_answer=tool_answer,
  )
  if session is not None:
    capture_job_context(session, context)
  return context


def root_context_from_identity(
  *,
  tenant: AdmittedTenant | None,
  job_id: str | None,
  tool_ids: frozenset[str] | None,
  withheld_tools: frozenset[str],
  research_binding: AdmittedResearchBinding,
  approval_route: ApprovalRoute[object, object],
  remaining_usd: float | None = None,
  selection_snapshot: SelectionSnapshot | None = None,
  selection_provenance: SelectionProvenance | None,
  tool_answer: ToolAnswer | None = None,
) -> ParentContext:
  """Mint from an authenticated edge's identity, live roster and control owner.

  Sessionless schedule/control edges supply these owner facts directly, not a
  synthetic GatewaySession. ``None`` tool IDs retain the session catalog's root
  scope; the grant loop applies withheld tools to a supplied roster.
  Selection provenance is required; explicit ``None`` retains an unknown source.
  """

  return ParentContext(
    tenant=tenant,
    research_binding=research_binding,
    children=None,
    tool_ids=tool_ids,
    withheld=frozenset(withheld_tools),
    handle_grants=frozenset(),
    remaining_usd=remaining_usd,
    job_id=job_id,
    depth=0,
    approval_route=approval_route,
    selection_snapshot=selection_snapshot,
    selection_provenance=selection_provenance,
    tool_answer=tool_answer,
  )


def capture_job_context(session: Any, context: ParentContext) -> None:
  """Install the scope a session's tools narrow from: its turn root, or the
  exact child context of the job it executes."""

  session.admitted_job_context = context


def current_parent_context(session: Any) -> ParentContext:
  """Read the turn-captured root or exact child context without minting scope."""

  context: ParentContext | None = session.admitted_job_context
  assert context is not None, "the authenticated turn edge must capture its context"
  return context


@dataclass(frozen=True, slots=True)
class OperationRegistration:
  """The operation catalog's facts for one resolved operation.

  ``route_ceiling`` is what the child may be granted (canonical route ids; the
  caller projects them onto live dispatcher names): the tool-availability
  owner's *available* set when ``tool_answer`` is given, else the operation's
  declared ceiling. ``operation_routes`` are the routes the operation brings
  itself (its private MCP routes and artifact doors): they may extend the
  parent's visible surface, but remain narrowed by its withheld set.
  ``route_tool_names`` maps a canonical route id to the tool name the parent's
  withheld set reads; an absent id is its own name. ``declared_tool_ids`` are
  the ids of ``route_ceiling`` the operation declares: a declared one with no
  live route is named on the wire. ``on_demand`` are the granted tools the
  child has on demand, in the grant's id form; its tools array is the rest.
  ``role`` and ``effort`` are the operation's declared model role and exact
  effort (``AgentOperationSnapshot``); a spawn's own value wins, and an absent
  one leaves the authority's slot default in force.
  """

  name: str
  execution_class: str
  route_ceiling: frozenset[str]
  operation_routes: frozenset[str]
  route_tool_names: Mapping[str, str] = field(default_factory=dict)
  children: tuple[str, ...] = ()
  role: str | None = None
  effort: str | None = None
  # Declared tools the child does not get, each with the layer or owner that
  # withheld it. ``admit`` copies them onto the wire so the run record has them.
  declared_tools_not_held: tuple[DeclaredToolNotHeld, ...] = ()
  declared_tool_ids: frozenset[str] = frozenset()
  on_demand: frozenset[str] = frozenset()
  # The owner's answer ``route_ceiling`` was read from. Present: the answer
  # already bounds the child by its parent's answer (or, at a root, by the
  # user's settings and the authority view), so ``admit`` does not read
  # ``parent.tool_ids`` again. The answer rides the admitted context as the
  # run's admission record; it is not on the signed wire.
  tool_answer: ToolAnswer | None = None


@dataclass(frozen=True, slots=True)
class ToolQuestion:
  """What an admission or a run's start asks the tool-availability owner, in the gateway's facts.

  The package cannot read the product's defaults, registration or authority,
  so a ``ToolAnswerer`` the product supplies builds the owner's inputs from
  these facts and calls ``answer_tools``. Tool ids are canonical
  (``mcp__<server>__<tool>`` for an MCP tool). ``skills`` are the skills in
  play, each with what it declares (none for an unattended run, one for a
  child operation or a direct skill, several for a pack). ``placement_servers``
  are the MCP servers with a live route for this run; ``local_routes`` the
  local tools it has a route for. ``authority_session`` is the session (or
  the launch's subject facts) the authority view is built from.
  ``parent_answer`` is the parent's own answer: ``None`` at a root, whose bound
  is the user's settings (``user_rules``) and the authority view.
  """

  run_kind: Literal["skill_run", "unattended_run", "operation_child"]
  agent_type: str
  authority_session: Any
  tenant: str | None
  skills: tuple[SkillDeclaration, ...] = ()
  placement_servers: frozenset[str] = frozenset()
  local_routes: frozenset[str] = frozenset()
  parent_answer: ToolAnswer | None = None
  user_rules: ToolRulesDocument | None = None
  launch_rules: ToolRulesDocument | None = None
  # The launch's jobs-store identity, never ParentContext.job_id's session fallback.
  job_id: str | None = None


ToolAnswerer = Callable[[ToolQuestion], ToolAnswer]
"""The product's answer for one child admission (``agent.autonomous.launch_admission``)."""


class ToolAnswererRequired(ValueError):
  """An operation-enabled entry has no application tool authority."""

  def __init__(self) -> None:
    super().__init__(
      "run_agent construction requires a ToolAnswerer; supply tool_answerer= "
      "with your application's callable from ToolQuestion to ToolAnswer "
      "(built with answer_tools, ProductDefaults and AuthorityView)."
    )


class AgentTypeRequired(ValueError):
  """An operation-enabled entry has no explicit agent type."""

  def __init__(self) -> None:
    super().__init__(
      "run_agent construction requires an explicit agent type; "
      "supply agent_type= with the name used by your tool-availability defaults."
    )


@dataclass(frozen=True, slots=True)
class AdmittedChildIdentity:
  """The user an autonomous child runs as, from the authenticated launch edge.

  ``admit`` binds it to the parent tenant (``user_id`` is the tenant's
  ``storage_id``, ``role`` its exact role) and returns it on the admitted
  context; the launch seals the child's session authority from it.
  """

  user_id: str
  raw_user_id: str
  user_email: str | None
  user_slug: str | None
  risk_user_id: int
  user_aliases: tuple[str, ...]
  identity_status: str
  role: str


@dataclass(frozen=True, slots=True)
class AdmissionOwners:
  """The owner objects ``admit`` reads; nothing here is written.

  No session is read here: what a session may use at all is the authority
  view, an input to the tool-availability owner's answer the operation
  registration carries, and the child's dispatcher enforces it at the call.
  """

  operation: OperationRegistration
  capability_execution_resolver: CapabilityExecutionResolver
  # The route registry: whether a declared route id has a registered route.
  route_registered: Callable[[str], bool]
  resolve_tool_authority: Callable[
    [frozenset[str]],
    ResolvedAuthority | OperationUnavailable,
  ]
  # The process's containment bounds; ``_admit_spawn`` reads the spawn depth.
  containment: ContainmentSettings
  env_names: frozenset[str] = frozenset()
  outputs: frozenset[str] = frozenset()
  frozen_bind: CapabilityBind | None = None
  # The launch edge's user facts for an autonomous child (``None``: the child
  # runs inside its parent's session identity).
  identity: AdmittedChildIdentity | None = None


@dataclass(frozen=True, slots=True)
class ContinuationOwners:
  """Durable authority, not a fresh operation catalog or model resolver.

  The registry resolves ``task`` and its existing resume path validates durable
  routes and definitions. ``research_binding`` comes from that task's admitted
  inputs. Missing historical context projections do not discard those facts.
  """

  task: AdmittedTask
  research_binding: AdmittedResearchBinding
  env_names: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class MessageOwners:
  """Facts resolved by the existing roster and durable output owner."""

  recipient_tenant: AdmittedTenant | None
  outputs: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class HandleOwners:
  """Current outputs of the reader job and its descendants, not message refs."""

  outputs: frozenset[str] = frozenset()


_AuthorityT = TypeVar("_AuthorityT", ResolvedAuthority, AdmittedTask)


@dataclass(frozen=True, slots=True)
class AdmittedContext(Generic[_AuthorityT]):
  """Wire facts plus the exact fresh or durable authority execution consumes.

  ``tool_answer`` is the tool-availability owner's answer the grant was read
  from: the run's admission record (what it was shown, what it has on demand,
  and every tool asked for and not given, with its reason). It is not signed.
  """

  wire: AdmittedContextWire
  tool_authority: _AuthorityT
  approval_route: ApprovalRoute[object, object]
  identity: AdmittedChildIdentity | None = None
  tool_answer: ToolAnswer | None = None


_NOT_HERE_OWNER: Mapping[str, str] = MappingProxyType({
  "surface": "surface",
  "posture": "containment",
  "placement": "placement",
  "prerequisite": "prerequisite",
  "parent": "parent",
  "authority": "authority",
  "unregistered": "registration",
  "unknown_group": "settings",
})


def declared_not_here_entries(
  answer: ToolAnswer | None,
  declared: frozenset[str],
) -> tuple[DeclaredToolNotHeld, ...]:
  """The declared tools an answer did not give, each with its layer or owner.

  ``denied_by`` names the layer that switched a tool off (``settings.product``,
  ``settings.user``, ``settings.launch``) or the owner of the fact or rule that
  withheld it; ``code`` is the answer's reason.
  """

  if answer is None:
    return ()
  return tuple(
    DeclaredToolNotHeld(
      tool=entry.tool,
      denied_by=(
        f"settings.{entry.layer or 'product'}"
        if entry.reason == "setting"
        else _NOT_HERE_OWNER.get(entry.reason, entry.reason)
      ),
      code=entry.reason,
      reason=entry.detail[:512],
    )
    for entry in answer.not_here
    if entry.tool in declared
  )


def context_for_child(
  admitted: AdmittedContext[_AuthorityT],
  *,
  job_id: str,
) -> ParentContext:
  """Bind a registry job ID to the authority its descendants may narrow."""

  wire = admitted.wire
  return ParentContext(
    tenant=wire.tenant,
    research_binding=wire.research_binding,
    children=wire.children,
    tool_ids=frozenset(wire.tool_grant),
    withheld=frozenset(wire.withheld_tools),
    handle_grants=frozenset(wire.handle_grants),
    remaining_usd=wire.budget_share,
    job_id=job_id,
    depth=wire.lineage.depth,
    approval_route=admitted.approval_route,
    selection_snapshot=(
      SelectionSnapshot.from_json(wire.selection_snapshot)
      if wire.selection_snapshot is not None
      else None
    ),
    selection_provenance=wire.selection_provenance,
    tool_answer=admitted.tool_answer,
  )


@overload
def admit(
  request: SpawnRequest,
  parent: ParentContext,
  *,
  owners: AdmissionOwners,
) -> AdmittedContext[ResolvedAuthority] | Refusal | OperationUnavailable: ...


@overload
def admit(
  request: ContinueRequest,
  parent: ParentContext,
  *,
  owners: ContinuationOwners,
) -> AdmittedContext[AdmittedTask] | Refusal: ...


@overload
def admit(
  request: MessageRequest,
  parent: ParentContext,
  *,
  owners: MessageOwners,
) -> ParentContext | Refusal: ...


@overload
def admit(
  request: HandleRequest,
  parent: ParentContext,
  *,
  owners: HandleOwners,
) -> ParentContext | Refusal: ...


def admit(
  request: SpawnRequest | ContinueRequest | MessageRequest | HandleRequest,
  parent: ParentContext,
  *,
  owners: AdmissionOwners | ContinuationOwners | MessageOwners | HandleOwners,
) -> (
  AdmittedContext[ResolvedAuthority]
  | AdmittedContext[AdmittedTask]
  | ParentContext
  | Refusal
  | OperationUnavailable
):
  """Narrow registered spawn, durable continuation, message or read authority."""

  if isinstance(request, MessageRequest):
    assert isinstance(owners, MessageOwners)
    return _admit_message(request, parent, owners=owners)
  if isinstance(request, HandleRequest):
    assert isinstance(owners, HandleOwners)
    return _admit_handle(request, parent, owners=owners)
  if isinstance(request, ContinueRequest):
    assert isinstance(owners, ContinuationOwners)
    return _admit_continuation(request, parent, owners=owners)
  assert isinstance(owners, AdmissionOwners)
  return _admit_spawn(request, parent, owners=owners)


def _admit_spawn(
  request: SpawnRequest,
  parent: ParentContext,
  *,
  owners: AdmissionOwners,
) -> AdmittedContext[ResolvedAuthority] | Refusal | OperationUnavailable:
  """Derive one child's admitted context, or refuse it (design §3.2-3.4).

  A resolver that cannot bind raises its own ``CapabilityResolutionError``;
  admission adds no refusal around it.
  """

  # B1 spawn depth: this is the one enforcement for launches that carry no run_agent grant (workflow, fork, autonomous); the grant projection below uses the same setting.
  max_spawn_depth = owners.containment.max_spawn_depth
  if max_spawn_depth >= 0 and parent.depth >= max_spawn_depth:
    return Refusal(
      reason="depth_exceeded",
      owner="admission spawn containment",
      detail=(
        f"Spawn depth {parent.depth} has reached the configured maximum "
        f"{max_spawn_depth}."
      ),
      classification="resource",
      next_call=(
        "Return an ordinary final response with your partial work to your "
        "parent; the parent can spawn the remaining work."
      ),
    )
  child_depth = parent.depth + 1

  identity = owners.identity
  if identity is not None:
    require_exact_role(identity.role)
    tenant = parent.tenant
    if (
      tenant is None
      or identity.user_id != tenant.storage_id
      or identity.role != tenant.role
    ):
      return Refusal(
        reason="tenant_mismatch",
        owner="admission tenant",
        detail=(
          f"child identity {identity.user_id!r} ({identity.role}) is not the "
          "parent tenant's owner"
        ),
      )

  registration = owners.operation
  if parent.children is not None and request.operation not in parent.children:
    allowed = ", ".join(sorted(parent.children)) if parent.children else "(none)"
    return Refusal(
      reason="grant_exceeds_parent",
      owner="admission tool_grant",
      detail=(
        f"operation {request.operation!r} is not among the parent's children "
        f"(allowed: {allowed})"
      ),
    )
  ungranted_handles = sorted(
    set(request.handles) - parent.handle_grants - owners.outputs
  )
  if ungranted_handles:
    return Refusal(
      reason="handle_not_granted",
      owner="admission handle_grants",
      detail="handles not granted to the parent: " + ", ".join(ungranted_handles),
    )
  parent_binding = parent.research_binding
  requested_binding = request.binding
  if requested_binding is None:
    research_binding = parent_binding
  else:
    if (
      parent_binding.research_file_id is not None
      and requested_binding.research_file_id is not None
      and requested_binding.research_file_id != parent_binding.research_file_id
    ):
      return Refusal(
        reason="binding_not_granted",
        owner="admission research_binding",
        detail=(
          f"research_file_id {requested_binding.research_file_id} is not the "
          f"parent's bound research file {parent_binding.research_file_id}"
        ),
      )
    if (
      parent_binding.research_file_id is not None
      and requested_binding.research_file_id is None
      and requested_binding.ticker is not None
      and (
        parent_binding.ticker is None
        or requested_binding.ticker != parent_binding.ticker
      )
    ):
      return Refusal(
        reason="binding_ambiguous",
        owner="admission research_binding",
        detail=(
          f"ticker-only child delegation requested for '{requested_binding.ticker}' "
          f"under research-bound parent ({parent_binding.research_file_id}); "
          "cross-issuer work requires explicit research_file_id or coverage-set authority"
        ),
      )
    research_binding = AdmittedResearchBinding(
      research_file_id=(
        requested_binding.research_file_id
        if requested_binding.research_file_id is not None
        else parent_binding.research_file_id
      ),
      ticker=(
        requested_binding.ticker
        if requested_binding.ticker is not None
        else parent_binding.ticker
      ),
      binding_scope=(
        requested_binding.binding_scope
        if requested_binding.binding_scope is not None
        else parent_binding.binding_scope
      ),
    )

  # A frozen bind never reselects; an explicit preset scopes this subtree.
  subtree_snapshot = (
    preset_selection_snapshot(
      owners.capability_execution_resolver.selection_policy, request.model_preset,
    )
    if owners.frozen_bind is None and request.model_preset is not None
    else None
  )
  selection_snapshot = (
    subtree_snapshot if subtree_snapshot is not None else parent.selection_snapshot
  )
  requested_role = request.role if request.role is not None else registration.role
  requested_effort = request.effort if request.effort is not None else registration.effort
  capability_bind = (
    owners.frozen_bind
    if owners.frozen_bind is not None
    else owners.capability_execution_resolver.select_bind(
      registration.execution_class,
      role=requested_role,
      effort=requested_effort,
      selection_snapshot=selection_snapshot,
    )
  )
  # The lane decides the credentials a revival may spend (C1 ee450375); an
  # inheriting child carries the lane of the parent execution it inherits.
  selection_lane = owners.capability_execution_resolver.selection_lane(capability_bind)
  placement = _placement_for_run_mode(capability_bind.run_mode)
  env_projection = _environment_projection(placement, owners.env_names)
  if owners.frozen_bind is not None:
    selection_provenance = None
  else:
    parent_provenance = parent.selection_provenance
    recorded_role = _tier_selected_for_bind(
      requested_role,
      owners.capability_execution_resolver,
      registration.execution_class,
      selection_snapshot,
    )
    selection_provenance = SelectionProvenance(
      role=recorded_role,
      role_source=(
        "spawn" if request.role is not None
        else "operation" if registration.role is not None
        else (parent_provenance.role_source if parent_provenance is not None else None)
      ),
      effort_source=(
        "spawn" if request.effort is not None
        else "operation" if registration.effort is not None
        else None
      ),
      preset=(
        SelectionPresetProvenance(
          name=request.model_preset,
          scope="subtree",
          policy_revision=subtree_snapshot.policy_revision,
        )
        if subtree_snapshot is not None and request.model_preset is not None
        else parent_provenance.preset if parent_provenance is not None else None
      ),
      preset_layer=(
        "request"
        if subtree_snapshot is not None and request.model_preset is not None
        else parent_provenance.preset_layer if parent_provenance is not None else None
      ),
    )

  children = registration.children
  # The owner's answer bounds the child by its parent's answer, or at a root
  # (no parent tool ids) by the user's settings and the authority view (TA9).
  # A parent whose answer is not in hand (a continued parent) is still read
  # by its tool ids here.
  owner_answered = registration.tool_answer is not None
  owner_bounded = owner_answered and (
    parent.tool_ids is None or parent.tool_answer is not None
  )
  granted: list[str] = []
  unrouted: list[str] = []
  not_held = list(registration.declared_tools_not_held)
  for tool_id in sorted(registration.route_ceiling):
    # An entry the owner does not answer names only declared routes.
    declared = not owner_answered or tool_id in registration.declared_tool_ids
    if not owners.route_registered(tool_id):
      if not declared:
        unrouted.append(tool_id)
        continue
      log.warning(
        "route_unregistered: %s declares %s, which has no live route; "
        "admitted without it",
        registration.name,
        tool_id,
      )
      if owner_answered:
        not_held.append(DeclaredToolNotHeld(
          tool=tool_id,
          denied_by="placement",
          code="route_unregistered",
          reason="no live route to it at admission",
        ))
      continue
    policy_name = registration.route_tool_names.get(tool_id, tool_id)
    # An entry the owner does not answer still reads "no parent tool ids" as
    # "the parent holds everything it does not withhold".
    parent_holds = (
      owner_bounded
      or tool_id in registration.operation_routes
      or parent.tool_ids is None
      or tool_id in parent.tool_ids
    )
    withheld = tool_id in parent.withheld or policy_name in parent.withheld
    if not parent_holds or withheld:
      if declared and owner_answered:
        not_held.append(DeclaredToolNotHeld(
          tool=tool_id,
          denied_by="parent",
          code="withheld_by_parent" if withheld else "not_held_by_parent",
          reason=(
            "the parent withholds it" if withheld
            else "the parent does not hold it"
          ),
        ))
      continue
    if tool_id == RUN_AGENT_TOOL_NAME and (
      not children
      or (max_spawn_depth >= 0 and child_depth >= max_spawn_depth)  # B1 grant projection: same owner and setting as the admit() depth_exceeded arm
    ):
      continue
    granted.append(tool_id)

  if unrouted:
    log.info(
      "route_unregistered: %s has %d available tool(s) with no live route, "
      "not granted: %s",
      registration.name,
      len(unrouted),
      ", ".join(unrouted),
    )
  tool_authority = owners.resolve_tool_authority(frozenset(granted))
  if isinstance(tool_authority, OperationUnavailable):
    return tool_authority

  grant_ids = tuple(entry.tool_id for entry in tool_authority.grant.tools)
  approval_route = child_approval_route(parent.approval_route)
  context = AdmittedContextWire(
    tenant=parent.tenant,
    research_binding=research_binding,
    capability_bind=capability_bind,
    selection_snapshot=(
      cast(dict[str, JsonValue], selection_snapshot.to_json())
      if selection_snapshot is not None
      else None
    ),
    selection_provenance=selection_provenance,
    selection_lane=selection_lane,
    children=children,
    tool_grant=grant_ids,
    on_demand_tool_ids=tuple(
      tool_id for tool_id in grant_ids if tool_id in registration.on_demand
    ),
    withheld_tools=tuple(sorted(parent.withheld)),
    declared_tools_not_held=tuple(sorted(not_held, key=lambda entry: entry.tool)),
    budget_share=parent.remaining_usd,
    env_projection=env_projection,
    approval_route=_approval_route_name(approval_route),
    handle_grants=tuple(sorted(request.handles)),
    placement=placement,
    lineage=AdmittedLineage(parent_job_id=parent.job_id, depth=child_depth),
  )
  log.info(
    "admitted %s: %s; tool answer: %s",
    registration.name,
    context.model_dump_json(),
    tool_answer_record(registration.tool_answer) if registration.tool_answer is not None else None,
  )
  return AdmittedContext(
    context, tool_authority, approval_route, identity,
    tool_answer=registration.tool_answer,
  )


def _admit_continuation(
  request: ContinueRequest,
  parent: ParentContext,
  *,
  owners: ContinuationOwners,
) -> AdmittedContext[AdmittedTask] | Refusal:
  task = owners.task
  snapshot = task.execution_snapshot
  # The existing resume owner resolves executable tasks and validates their
  # snapshot, bind, routes and definitions before this pure authority step.
  assert snapshot is not None
  assert task.model_bind is not None
  placement = _placement_for_run_mode(task.model_bind.run_mode)
  env_projection = _environment_projection(placement, owners.env_names)
  original = snapshot.admitted_context
  if original is not None and original.tenant != parent.tenant:
    return Refusal(
      reason="tenant_mismatch",
      owner="admission tenant",
      detail=f"job {request.job_id!r} belongs to a different tenant",
    )
  approval_route = child_approval_route(parent.approval_route)
  if original is None:
    # Older executable tasks have a complete durable grant without this newer
    # journal projection. Preserve that authority; never reselect or recompile.
    # They declared no child operations or historical spend observation.
    context = AdmittedContextWire(
      tenant=parent.tenant,
      research_binding=owners.research_binding,
      capability_bind=task.model_bind,
      children=(),
      tool_grant=tuple(entry.tool_id for entry in task.tool_grant.tools),
      withheld_tools=tuple(sorted(parent.withheld)),
      budget_share=None,
      env_projection=env_projection,
      approval_route=_approval_route_name(approval_route),
      handle_grants=tuple(sorted({
        grant.content_id for grant in task.content_read_grants
      })),
      placement=placement,
      lineage=AdmittedLineage(parent_job_id=parent.job_id, depth=parent.depth + 1),
    )
  else:
    context = original.model_copy(update={
      "capability_bind": task.model_bind,
      "tool_grant": tuple(entry.tool_id for entry in task.tool_grant.tools),
      # Narrow future descendants without replacing this task's durable grant.
      "withheld_tools": tuple(sorted(parent.withheld.union(original.withheld_tools))),
      "research_binding": owners.research_binding,
      "approval_route": _approval_route_name(approval_route),
      **(
        {
          "placement": placement,
          "env_projection": env_projection,
        }
        if request.cause == "placement_lost"
        else {}
      ),
    })
  log.info("admitted %s: %s", request.job_id, context.model_dump_json())
  return AdmittedContext(context, task, approval_route)


def _context_with_outputs(
  context: ParentContext,
  outputs: frozenset[str],
) -> ParentContext:
  if outputs <= context.handle_grants:
    return context
  return replace(context, handle_grants=context.handle_grants | outputs)


def _admit_message(
  request: MessageRequest,
  sender: ParentContext,
  *,
  owners: MessageOwners,
) -> ParentContext | Refusal:
  if sender.tenant is None or owners.recipient_tenant is None:
    return Refusal(
      "session_unauthenticated", "admission tenant",
      "messaging requires authenticated sender and recipient identities",
    )
  if sender.tenant != owners.recipient_tenant:
    return Refusal(
      "tenant_mismatch", "admission tenant",
      f"recipient {request.to_job_id!r} belongs to a different tenant",
    )
  admitted = _context_with_outputs(sender, owners.outputs)
  ungranted = sorted(set(request.handle_refs) - admitted.handle_grants)
  if ungranted:
    return Refusal(
      "handle_not_granted", "admission handle_grants",
      "handles not granted to the sender: " + ", ".join(ungranted),
    )
  log.info("admitted message %s -> %s", sender.job_id, request.to_job_id)
  return admitted


def _admit_handle(
  request: HandleRequest,
  reader: ParentContext,
  *,
  owners: HandleOwners,
) -> ParentContext | Refusal:
  if reader.tenant is None:
    return Refusal(
      "session_unauthenticated", "admission tenant",
      "handle reads require an authenticated reader identity",
    )
  admitted = _context_with_outputs(reader, owners.outputs)
  if request.handle not in admitted.handle_grants:
    return Refusal(
      "handle_not_granted", "admission handle_grants",
      f"handle {request.handle!r} is not granted to the reader",
    )
  log.info("admitted handle %s for %s", request.handle, reader.job_id)
  return admitted


def _approval_route_name(
  route: ApprovalRoute[object, object],
) -> Literal["no_approval_route", "parent_delegated", "durable_local"]:
  """Label the admitted route at the root or child edge."""

  if isinstance(route, NoApprovalRoute):
    return "no_approval_route"
  if isinstance(route, DurableLocalApprovalRoute):
    return "durable_local"
  return "parent_delegated"


# Total over RunMode. fleet has no admit caller today.
_PLACEMENT_BY_RUN_MODE: dict[RunMode, Placement] = {
  "interactive": "in_process",
  "fleet": "in_process",
  "batch": "in_process",
  "autonomous": "local_stub",
  "cron": "local_stub",
}
assert set(_PLACEMENT_BY_RUN_MODE) == set(get_args(RunMode))


def _placement_for_run_mode(run_mode: str) -> Placement:
  """Subprocess for the autonomous runner's modes; every other mode stays in process."""
  return _PLACEMENT_BY_RUN_MODE[cast(RunMode, run_mode)]


def _env_contract_for_placement(placement: Placement) -> str | None:
  if placement == "local_stub":
    return AUTONOMOUS_CHILD_ENVIRONMENT
  return None


def _tier_selected_for_bind(
  requested_role: str | None,
  resolver: Any,
  capability_id: str,
  selection_snapshot: SelectionSnapshot | None,
) -> str | None:
  """The tier select_bind uses when the request names no role.

  Same substitution as binding: a requested role wins; otherwise the channel
  slot default's tier, else the slot default's tier. A concrete model default
  selects no tier.
  """
  if requested_role is not None:
    return requested_role
  defaults: Any = None
  if selection_snapshot is not None:
    defaults = selection_snapshot.frozen_slot(capability_id)
  else:
    policy = getattr(resolver, "selection_policy", None)
    capabilities = getattr(policy, "capabilities", None)
    if isinstance(capabilities, Mapping):
      defaults = capabilities.get(capability_id)
  if defaults is None:
    return None
  channel = str(getattr(resolver, "trusted_channel", None) or "").strip()
  by_channel = getattr(defaults, "by_channel", {})
  channel_default = by_channel.get(channel) if channel else None
  slot_default = channel_default if channel_default is not None else defaults.default
  if (
    getattr(slot_default, "kind", None) == "tier"
    and getattr(slot_default, "tier", None) is not None
  ):
    return slot_default.tier
  return None


def _environment_projection(
  placement: Placement,
  env_names: frozenset[str],
) -> tuple[str, ...]:
  env_contract = _env_contract_for_placement(placement)
  if env_contract is None:
    return ()
  contract = CHILD_ENVIRONMENT_ALLOWLISTS[env_contract]
  projection: list[str] = []
  for name in sorted(env_names):
    if name in contract:
      projection.append(name)
    else:
      log.warning(
        "env_name_unknown: %s is not in the %s launch contract; omitted",
        name,
        env_contract,
      )
  return tuple(projection)


_TEAM_WRITE_TOOL_PREFIXES: dict[str, tuple[str, ...]] = {
  "fms_staging": ("fms_stage_", "fms_draft_", "fms_mutate_working_"),
  "fms_commit": ("fms_", "model_persist_", "model_commit_"),
  "thesis_write": ("thesis_write", "thesis_update", "research_file_write", "update_thesis"),
  "excel_write": ("excel_write", "excel_set_", "workbook_write"),
}
_ALL_TEAM_WRITE_PREFIXES: tuple[str, ...] = tuple(
  prefix for prefixes in _TEAM_WRITE_TOOL_PREFIXES.values() for prefix in prefixes
)
_TEAM_MONEY_BOUNDARY_PREFIXES: tuple[str, ...] = (
  "execute_trade",
  "place_order",
  "cancel_order",
  "submit_order",
)


def narrow_tools_for_write_scope(
  candidate_tools: Iterable[str],
  *,
  write_scope: str,
  mode: str,
) -> tuple[str, ...]:
  """Intersect a team member's candidate tools with its admitted write_scope (TEAM-INV-1/2).

  Never widens ActiveSkillToolAuthority or admits money-boundary tools without ApprovalPark.
  """
  allowed_write_prefixes: tuple[str, ...] = ()
  if mode != "analyst_readonly" and write_scope != "none":
    allowed_write_prefixes = _TEAM_WRITE_TOOL_PREFIXES.get(write_scope, ())
  admitted: list[str] = []
  for tool in candidate_tools:
    if any(tool.startswith(p) for p in _TEAM_MONEY_BOUNDARY_PREFIXES):
      continue
    is_write_tool = any(tool.startswith(p) for p in _ALL_TEAM_WRITE_PREFIXES)
    if is_write_tool:
      if allowed_write_prefixes and any(tool.startswith(p) for p in allowed_write_prefixes):
        admitted.append(tool)
      continue
    admitted.append(tool)
  return tuple(dict.fromkeys(admitted))


__all__ = [
  "AdmittedChildIdentity",
  "AdmittedContext",
  "AdmissionOwners",
  "ContinuationOwners",
  "ContinueRequest",
  "HandleOwners",
  "HandleRequest",
  "MessageOwners",
  "MessageRequest",
  "OperationRegistration",
  "ParentContext",
  "Refusal",
  "RootTurnAdmission",
  "SpawnRequest",
  "ToolAnswerer",
  "ToolAnswererRequired",
  "AgentTypeRequired",
  "ToolQuestion",
  "admit",
  "admit_root_turn",
  "capture_job_context",
  "capture_root_turn",
  "context_for_child",
  "current_parent_context",
  "current_root_turn",
  "declared_not_here_entries",
  "link_root_park",
  "narrow_tools_for_write_scope",
  "record_root_turn_admission",
  "root_context",
  "root_context_from_identity",
]
