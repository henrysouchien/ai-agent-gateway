from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import logging
import re
import shutil
import time
import uuid
from collections.abc import AsyncGenerator, Coroutine
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, Literal, Mapping, Optional, Set

import jwt
from fastapi import HTTPException

from agent_workflow_contracts import WorkflowContentPage
from agent_workflow_contracts.models import AdmittedResearchBinding, AdmittedTenant, SelectionProvenance
from agent_gateway.user_identity_mapping import parse_storage_identity

from .approval_route import NO_APPROVAL_ROUTE, ApprovalRoute
from .auth import validate_user_key_providers
from model_authority.bind import CapabilityBind
from model_authority.binding import (
  CapabilityId,
  CredentialHandle,
  CredentialPrincipal,
  ModelSelectionIntent,
)
from model_authority.capabilities import CAPABILITY_IDS, SESSION_DRIVER_CAPABILITY
from .events import DEFAULT_SCHEMA_VERSION
from .event_log import EventLog, TurnRef, log_has_terminal
from .mcp_activation import DerivedToolNames, McpActivationFold
from .person_connections import ConnectionLevel
from .session_event_history import SessionEventHistory
from .input_requests import InputAnswerWaiters, InputContinuation
from .session_capabilities import normalize_session_capabilities
from hank_model_transport.policy_imports import require_inherited_role
from hank_model_transport.user_provider_keys import is_user_key_provider, user_key_handle_id, user_key_marker
from .ttl_policy import SESSION_TTL, TtlResolver, default_ttl_resolver, resolve_ttl_seconds

if TYPE_CHECKING:
  from .admission import ParentContext, ToolAnswerer
  from .agent_session_log import AgentSessionLog, AgentSessionLogLocation
  from .agent_session_log_layout import AutonomousSessionLogAuthority
  from .approval_audit import ApprovalAuditEmitter
  from .approval_policy import RunContext
  from .call_row_lane import CallRowReporter, PartyLoad
  from .autonomous_approval_channel import AutonomousApprovalChannelChild
  from .autonomous_launch_envelope import AutonomousControlAuthority
  from .batch_approval_projection import BatchApprovalScope
  from .code_execution._backends._kernel import KernelState
  from .code_execution._frame_reader import FrameReader
  from .runner_fork_agents import LearningForkConfig
  from .operation_catalog import AgentOperationCatalog
  from hank_model_transport.multi_user.billing import SessionUsageSummary
  from .tool_result_spill import SpillSink
  from .dispatcher_factory import GatewayDispatcherDeps

CallerKind = Literal["human", "agent"]

#: The session's run attribution when its init context names none. An absent
#: field defaults on its own; a present malformed value is refused at this parser.
DEFAULT_RUN_ATTRIBUTION: dict[str, str] = {"case": "none", "purpose": "unknown", "agent": "unknown"}
_RUN_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{1,200}$")
_RUN_FIELDS = frozenset(DEFAULT_RUN_ATTRIBUTION)


class PresentRunMustBeMapping(ValueError):
  """A present `context.run` of null is not an absent run."""

  def __init__(self) -> None:
    super().__init__("context.run must be a mapping")


def normalize_run_attribution(raw: Any) -> dict[str, str]:
  """The `{case, purpose, agent}` a session records from an init `context.run`.

  An absent run (`None`) or an absent field defaults. A present run must be an
  object of only those keys. A present null, or any other present value that
  is not a slug of at most 200 characters, is refused. A well-formed value is
  case-folded, never truncated.
  """

  if raw is None:
    return dict(DEFAULT_RUN_ATTRIBUTION)
  if not isinstance(raw, Mapping):
    raise ValueError("context.run must be an object")
  if set(raw.keys()) - _RUN_FIELDS:
    raise ValueError("context.run contains unknown keys")
  normalized: dict[str, str] = {}
  for key, default in DEFAULT_RUN_ATTRIBUTION.items():
    if key not in raw:
      normalized[key] = default
      continue
    val = raw[key]
    if val is None:
      raise ValueError(f"context.run.{key} must be a non-empty slug")
    if isinstance(val, str) and _RUN_SLUG_RE.fullmatch(val):
      normalized[key] = val.lower()
      continue
    raise ValueError(f"context.run.{key} must match [A-Za-z0-9._-]{{1,200}}")
  return normalized


def init_context_run_attribution(context: Any) -> dict[str, str]:
  """The run an init context names, before any session is created or expired.

  An absent `run` key defaults. A present null is refused here: it is not an
  absent run. A present object is parsed by `normalize_run_attribution`.
  """

  if context is not None and "run" in context:
    raw = context["run"]
    if raw is None:
      raise PresentRunMustBeMapping()
    return normalize_run_attribution(raw)
  return dict(DEFAULT_RUN_ATTRIBUTION)


def run_attribution_spend_attrs(run_attribution: Mapping[str, Any] | None) -> dict[str, str]:
  """The `api_spend_events.attrs_json` keys a session's run attribution books."""

  run = normalize_run_attribution(run_attribution)
  return {f"run_{key}": run[key] for key in DEFAULT_RUN_ATTRIBUTION}


#: The environment every launch packet exports; a client puts these in its init context.
RUN_ATTRIBUTION_ENV: Mapping[str, str] = MappingProxyType(
  {"case": "HANK_RUN_CASE", "purpose": "HANK_RUN_PURPOSE", "agent": "AGENT_NAME"}
)


def run_context_from_env(environ: Mapping[str, str]) -> dict[str, dict[str, str]]:
  """The init-context fragment `{"run": {...}}` a client sends from its environment.

  An unset or empty variable is omitted, so the gateway defaults that field.
  A present non-empty value is stripped and case-folded; if it is not a slug
  of at most 200 characters, this raises rather than dropping the field.
  """

  run: dict[str, str] = {}
  for field_name, variable in RUN_ATTRIBUTION_ENV.items():
    raw_val = environ.get(variable)
    if raw_val is None or raw_val == "":
      continue
    folded = raw_val.strip().lower()
    if not _RUN_SLUG_RE.fullmatch(folded):
      raise ValueError(f"Invalid {variable} run attribution slug: {raw_val!r}")
    run[field_name] = folded
  return {"run": run} if run else {}


JWT_ALGORITHM = "HS256"
JWT_HS256_MIN_SECRET_BYTES = 32
SESSION_EXPIRY_RETRY_SECONDS = 0.05
OnSessionExpiry = Callable[["GatewaySession"], Awaitable[None] | None]
SessionExpiryBlocker = Callable[["GatewaySession"], int]
WorkflowOutputReader = Callable[[str, str, int], Awaitable[WorkflowContentPage]]
WorkflowSettlementObstructionReader = Callable[[], tuple[Any, ...]]


def _normalize_optional_identity_value(value: str | None) -> str | None:
  normalized = value.strip() if isinstance(value, str) else value
  return normalized or None


class SessionLife(str, Enum):
  """Recorded lifecycle of a GatewaySession object owned by SessionStore."""

  LIVE = "LIVE"
  RETIRING = "RETIRING"
  GONE = "GONE"


class SessionRegistrationRefused(ValueError):
  """Refusal to register a session under an id whose prior object is LIVE or RETIRING."""

  def __init__(self, reason: Literal["id_live", "prior_retiring"], message: str) -> None:
    self.reason = reason
    super().__init__(message)


SessionLifeEvent = Literal["register", "expire", "retire_complete"]


def step_session_life(
  life: SessionLife | None,
  event: SessionLifeEvent,
) -> tuple[SessionLife | None, str]:
  """Pure transition table for a session's life (none -> LIVE -> RETIRING -> GONE)."""

  if event == "register":
    if life is None or life is SessionLife.GONE:
      return SessionLife.LIVE, "registered"
    if life is SessionLife.LIVE:
      return SessionLife.LIVE, "refused:id_live"
    return SessionLife.RETIRING, "refused:prior_retiring"
  if event == "expire":
    if life is None or life is SessionLife.GONE:
      return life, "not_found"
    if life is SessionLife.LIVE:
      return SessionLife.RETIRING, "retiring"
    return SessionLife.RETIRING, "already_retiring"
  if event == "retire_complete":
    if life is SessionLife.RETIRING:
      return SessionLife.GONE, "gone"
    return life, "refused"
  return life, "refused"


TurnKind = Literal["chat", "continuation", "direct"]
TurnPhase = Literal["idle", "preparing", "answering", "settling"]


@dataclass(eq=False)
class TurnClaim:
  """Opaque handle held by one request; compared by identity."""

  ref: TurnRef
  kind: TurnKind


@dataclass(frozen=True)
class SlotVacant:
  pass


@dataclass(frozen=True)
class SlotReserved:
  claim: TurnClaim


@dataclass(frozen=True)
class SlotAttached:
  claim: TurnClaim
  turn: "SessionStream"


TurnSlot = SlotVacant | SlotReserved | SlotAttached
SLOT_VACANT = SlotVacant()


@dataclass(frozen=True)
class SlotReservedOutcome:
  claim: TurnClaim


@dataclass(frozen=True)
class SlotBusy:
  phase: TurnPhase
  vacated: asyncio.Event


@dataclass(frozen=True)
class SlotRefused:
  reason: str


SlotReserveOutcome = SlotReservedOutcome | SlotBusy | SlotRefused


@dataclass(frozen=True)
class SlotAttachedOutcome:
  context: Any = None


@dataclass(frozen=True)
class SlotLost:
  reason: str = "claim_lost"


@dataclass(frozen=True)
class SlotSpendRefused:
  kind: Literal["not_consumed", "consumed_not_runnable"]
  code: str
  message: str
  status_code: int


SlotAttachOutcome = SlotAttachedOutcome | SlotLost | SlotSpendRefused


@dataclass(frozen=True)
class SlotFinished:
  turn: "SessionStream | None" = None
  recorded_replayable: bool = False


@dataclass(frozen=True)
class SlotFinishLost:
  reason: str = "claim_lost"


SlotFinishOutcome = SlotFinished | SlotFinishLost
TurnSlotEvent = Literal["reserve", "attach", "finish", "retire"]


def step_turn_slot(
  slot: TurnSlot,
  life: SessionLife,
  event: TurnSlotEvent,
  *,
  claim: TurnClaim | None = None,
  new_claim: TurnClaim | None = None,
  turn: "SessionStream | None" = None,
  revoked: bool = False,
  turn_has_terminal: bool = False,
) -> tuple[TurnSlot, str]:
  """Pure transition table for a session's single-writer turn slot."""

  if isinstance(slot, SlotVacant):
    if event == "reserve":
      if life is SessionLife.LIVE and new_claim is not None:
        return SlotReserved(new_claim), "reserved"
      return SLOT_VACANT, "refused:session_retired"
    if event == "attach":
      return SLOT_VACANT, ("lost:session_retired" if revoked else "lost:claim_lost")
    if event == "finish":
      return SLOT_VACANT, "lost:claim_lost"
    if event == "retire":
      return SLOT_VACANT, "vacant"
    return SLOT_VACANT, "refused"

  if isinstance(slot, SlotReserved):
    if event == "reserve":
      return slot, "busy:preparing"
    if event == "attach":
      if claim is slot.claim and turn is not None:
        return SlotAttached(slot.claim, turn), "attached"
      return slot, ("lost:session_retired" if revoked else "lost:claim_lost")
    if event == "finish":
      if claim is slot.claim:
        return SLOT_VACANT, "finished"
      return slot, "lost:claim_lost"
    if event == "retire":
      return SLOT_VACANT, "revoked"
    return slot, "refused"

  # SlotAttached
  if event == "reserve":
    return slot, ("busy:settling" if turn_has_terminal else "busy:answering")
  if event == "attach":
    return slot, "lost:claim_lost"
  if event == "finish":
    if claim is slot.claim:
      if slot.claim.kind in ("chat", "continuation"):
        return SLOT_VACANT, "finished_replayable"
      return SLOT_VACANT, "finished"
    return slot, "lost:claim_lost"
  if event == "retire":
    return slot, "attached"
  return slot, "refused"


def _default_close_turn_stream(active_turn: "SessionStream") -> None:
  """Close a turn's stream on slot finish: terminal if missing, close log, release leases."""

  disconnect_handle = active_turn.client_disconnect_handle
  if disconnect_handle is not None:
    disconnect_handle.cancel()
    active_turn.client_disconnect_handle = None
  event_log = active_turn.event_log
  if not log_has_terminal(event_log):
    if not any(entry.event.get("type") == "interrupted" for entry in event_log.entries):
      event_log.append({"type": "interrupted", "reason": "turn_cancelled"})
    event_log.append({
      "type": "stream_complete",
      "terminal_disposition": "interrupted",
      "reason": "turn_cancelled",
    })
  if not event_log.closed:
    event_log.close()
  lease = active_turn.research_file_activity_lease
  active_turn.research_file_activity_lease = None
  if lease is not None:
    lease.release()


def session_owner_user_id(
  session: "GatewaySession | Any | None",
  *,
  required: bool = True,
) -> str:
  """Return the canonical event-bus owner for a trusted session."""

  owner_user_id = getattr(session, "owner_user_id", None) if session is not None else None
  if not owner_user_id and required:
    raise ValueError("session owner_user_id is required")
  return owner_user_id if owner_user_id is not None else ""


def session_research_binding(
  session: Any | None,
  *,
  executing_context: Any | None = None,
) -> AdmittedResearchBinding:
  """Resolve tool defaults from the executing job or its session's selected file.

  An admitted file owns a child's scope. Ordinary chat may instead select a file
  without starting a research turn; handler assembly records that selection on
  the session, not in private local-tool closures. Both placements read here.
  """

  context = (
    executing_context
    if executing_context is not None
    else getattr(session, "admitted_job_context", None)
  )
  binding = getattr(context, "research_binding", None)
  if binding is not None and binding.research_file_id is not None:
    return binding
  # A child with no research binding cannot inherit its parent's selection.
  if context is not None and getattr(context, "children", None) is not None:
    return AdmittedResearchBinding(research_file_id=None, ticker=None)
  return getattr(session, "tool_research_binding", None) or AdmittedResearchBinding(
    research_file_id=None, ticker=None,
  )


def _normalize_required_tenant_id(tenant_id: str | None) -> str:
  normalized = str(tenant_id or "").strip()
  if not normalized:
    raise ValueError("tenant_id is required to bind session credentials")
  return normalized


def _session_credential_provider(
  session: "GatewaySession",
  provider: str | None,
) -> str:
  normalized = str(provider or "").strip().lower()
  configured = ""
  if isinstance(session.auth_config, dict):
    configured = str(session.auth_config.get("provider") or "").strip().lower()
  if normalized and configured and normalized != configured:
    raise ValueError("credential provider does not match session auth_config")
  if not normalized:
    normalized = configured
  if not normalized:
    raise ValueError("credential provider is required to bind session credentials")
  return normalized


def _session_actor_id(session: "GatewaySession") -> str:
  owner_user_id = getattr(session, "owner_user_id", None)
  user_id = getattr(session, "user_id", None)
  normalized = str(owner_user_id or user_id or "").strip()
  if not normalized:
    raise ValueError("session owner identity is required to bind user credentials")
  return normalized


def _normalize_session_aliases(
  *,
  owner_user_id: str,
  raw_user_id: str | None,
  user_slug: str | None,
  user_email: str | None,
  user_aliases: tuple[str, ...] | list[str] | None,
) -> tuple[str, ...]:
  aliases: list[str] = []

  def add(value: str | None) -> None:
    normalized = value.strip() if isinstance(value, str) else value
    if normalized and normalized not in aliases:
      aliases.append(normalized)

  add(owner_user_id)
  if user_aliases:
    for alias in user_aliases:
      add(str(alias))
  add(raw_user_id)
  add(user_slug)
  add(user_email.strip().lower() if isinstance(user_email, str) else user_email)
  return tuple(aliases)


@dataclass
class StreamSubscriber:
  """One connected client reading a session's active turn stream."""

  subscriber_id: str
  connected_at: float
  last_sent_seq: int
  queue: asyncio.Queue
  client_label: str | None = None
  pump_task: asyncio.Task[Any] | None = None


@dataclass
class SessionStream:
  """Live stream state for one turn."""

  event_log: EventLog
  runner_task: asyncio.Task[Any] | None
  turn_id: str = field(default_factory=lambda: f"turn_{uuid.uuid4().hex[:12]}")
  research_file_id: int | None = None
  research_file_activity_lease: Any | None = field(default=None, repr=False)
  runtime_owner: Any | None = field(default=None, repr=False)
  subscribers: Dict[str, StreamSubscriber] = field(default_factory=dict)
  transcript_written_seqs: set[int] = field(default_factory=set)
  session: GatewaySession | None = field(default=None, repr=False, compare=False)
  client_disconnect_handle: asyncio.TimerHandle | None = None
  #: Set once this turn has finished and vacated the session slot.
  settled: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

  @property
  def is_running(self) -> bool:
    return self.runner_task is not None and not self.runner_task.done()

  @property
  def in_progress(self) -> bool:
    """Whether the turn is still running and has not published its terminal event."""

    return self.is_running and not log_has_terminal(self.event_log)


@dataclass
class RequestToolPrefix:
  """The Anthropic request tool list a session keeps prefix-stable.

  `anchor` is the non-deferred wire tool list the session's first Anthropic
  request sent; later requests re-send it unchanged and carry every other tool
  as `defer_loading`.  `exposed` holds the definitions of tools a tool_result
  referenced (`exposed_tools`), so a tool that later leaves the advertised set
  keeps a definition for the reference still in history.  Both live on the
  session, not the runner: a runner serves one request, the session serves
  every turn, and the history that carries the references spans them.  A
  session rebuilt from durable state starts empty and re-anchors on its next
  request.
  """

  anchor: list[dict[str, Any]] | None = None
  exposed: dict[str, dict[str, Any]] = field(default_factory=dict)
  framing_tool: dict[str, Any] | None = None


#: What a session is for. The kind lives in the session store only (`GatewaySession.kind`,
#: `SessionStore._session_kinds`), never in the bearer. `relay` is the IBKR relay's sign-in: its one
#: reader is `AuthManager.verify_relay_token`; every other verify entry refuses it.
SessionKind = Literal["chat", "control", "relay"]
RELAY_SESSION_NOT_ADMITTED = "relay_session_not_admitted"


@dataclass
class GatewaySession:
  """Mutable per-user runtime state.

  A session owns approval queues, approved tool types, loaded MCP servers, and
  code execution state in addition to the authentication metadata used by
  `AuthManager`.
  """

  session_id: str
  api_key_hash: str
  created_at: int
  expires_at: int
  user_id: str
  user_email: str | None = None
  risk_user_id: int = 0
  role: Literal["owner", "invite"] = "invite"
  capabilities: frozenset[str] = field(default_factory=frozenset)
  model_entitled_capabilities: frozenset[str] = field(default_factory=frozenset)
  model_entitled_keys: frozenset[str] = field(default_factory=frozenset)
  enrolled_user_key_providers: frozenset[str] = frozenset()
  unavailable_user_key_providers: frozenset[str] = frozenset()
  kind: SessionKind = "chat"
  auth_config: dict[str, Any] | None = field(default=None, repr=False)
  session_token: str | None = field(default=None, repr=False)
  tenant_id: str | None = None
  session_credential_handle: CredentialHandle | None = None
  allow_service_for_interactive: bool = False
  #: Set only by /chat/init for a keyless session-driver provider opened under a
  #: verified commercial claim. It holds no credential: each turn binds only the
  #: metered seat a verified V4 mints, else refuses with ``user_key_missing``.
  metered_pending_provider: str | None = None
  capability_run_overrides: Mapping[CapabilityId, ModelSelectionIntent] = field(
    default_factory=lambda: MappingProxyType({})
  )
  #: The authenticated run's model-preset name, frozen at init beside
  #: ``capability_run_overrides``; it outranks saved user and firm presets.
  model_preset: str | None = None
  channel: Optional[str] = None
  #: The `{case, purpose, agent}` the init context's `run` claims, each field
  #: defaulted on its own; informational, never part of resume ownership.
  run_attribution: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_RUN_ATTRIBUTION))
  owner_user_id: str | None = None
  raw_user_id: str | None = None
  user_slug: str | None = None
  user_aliases: tuple[str, ...] = field(default_factory=tuple)

  identity_status: str | None = None
  is_public: bool = False
  schema_version: int = DEFAULT_SCHEMA_VERSION
  life: SessionLife = SessionLife.LIVE
  incarnation: int = 0
  slot: TurnSlot = field(default_factory=lambda: SLOT_VACANT)
  #: The most recently finished chat or continuation turn. Written only by
  #: ``finish_turn``; read by reconnect, snapshot, Stop, and recaps.
  last_replayable_turn: Optional[SessionStream] = None
  #: Admitted batches running on this session's token, keyed
  #: ``(owner_user_id, batch_id)``. Written and cleared only by
  #: ``BatchTaskRegistry`` (admission, cancel, terminal). A batch is a unit of
  #: work beside the turn slot, not in it: a turn's tool may dispatch a batch
  #: that outlives the turn, and the turn's own clear must not end the batch.
  admitted_batches: Set[tuple[str, int]] = field(default_factory=set)
  cached_usage: SessionUsageSummary | None = None
  pending_tools: Dict[str, Dict] = field(default_factory=dict)
  # The single writer of load state (T3-I12): every MCP server load and every
  # local load and unload, in order. The loaded-server set, the deferred-tool
  # set, the dispatcher allowlist and `loaded_local_tools` are all derived from
  # this fold; none of them is stored, so none of them can disagree with another.
  mcp_activation_fold: McpActivationFold = field(default_factory=McpActivationFold)
  request_tool_prefix: RequestToolPrefix = field(
    default_factory=RequestToolPrefix,
    init=False,
    repr=False,
    compare=False,
  )
  last_turn_context_message: str | None = field(
    default=None,
    init=False,
    repr=False,
    compare=False,
  )
  approval_queues: Dict[str, asyncio.Queue] = field(default_factory=dict)
  gateway_local_skill_tools: list[dict[str, Any]] = field(
    default_factory=list,
    init=False,
    repr=False,
    compare=False,
  )
  # The single admitted answer to "what authorizes this run's exact planned
  # write, and whose ledger records the decision". `approval_store` /
  # `approval_policy` below are a projection of this route written only by
  # admission; no consumer may test them to infer the run's authority.
  approval_route: ApprovalRoute = NO_APPROVAL_ROUTE
  admitted_job_context: ParentContext | None = field(default=None, repr=False, compare=False)
  # Ordinary-chat file selection is tool context, not admitted child authority.
  tool_research_binding: AdmittedResearchBinding | None = field(default=None, repr=False, compare=False)
  approval_store: Any | None = None
  approval_policy: Any | None = None
  tool_sequence: int = 0
  result_queue: Optional[asyncio.Queue] = None
  code_execution_work_dir: Optional[str] = None
  code_execution_frame_reader: FrameReader | None = field(default=None, repr=False, compare=False)
  code_execution_kernels: Dict[str, KernelState] = field(default_factory=dict, repr=False, compare=False)
  request_id: str | None = None
  run_context: RunContext | None = field(default=None, repr=False)
  agent_session_log: AgentSessionLog | None = field(default=None, repr=False)
  # The root agent's working checklist for this session: folded from the
  # journal's `todo_snapshot` events at runtime assembly, shared by the `todo`
  # tool, the run loop's stop-time check and the analyst `PATCH` door.
  todo_checklist_state: Any | None = field(default=None, repr=False, compare=False)
  # The existing interactive log an init-time resume bound this session to.
  # The session-log factory opens exactly this path instead of minting one
  # keyed by `session_id`.
  resume_log_path: Path | None = None
  # The session id that log was created under. The durable log is the
  # conversation, so whatever is keyed by its session — the session-scoped
  # citation registry above all — is keyed by this id, not the resumed one.
  resumed_from_session_id: str | None = None
  # The caller's existing log an init-time fork seeds its history from: read
  # once, never bound; this session's own log is minted from `session_id`.
  fork_source_log_path: Path | None = None
  approval_audit_emitter: ApprovalAuditEmitter | None = field(
    default=None,
    repr=False,
  )
  autonomous_jobs_store_job_id: str | None = None
  autonomous_input_continuation: InputContinuation | None = None
  autonomous_input_continuation_consumed: bool = False
  autonomous_task_id: str | None = None
  autonomous_channel_id: str | None = None
  autonomous_launch_nonce: str | None = None
  # Projected only from the authenticated autonomous launch envelope.
  autonomous_selection_provenance: SelectionProvenance | None = None
  autonomous_control_authority: AutonomousControlAuthority | None = field(
    default=None,
    repr=False,
  )
  autonomous_approval_channel: AutonomousApprovalChannelChild | None = field(
    default=None,
    repr=False,
  )
  # The parent's claim token for the one approved call this child continues.
  # Read from the launch pipe by the child entry, handed to the executor once
  # and cleared; never persisted, never in a repr. ``None`` outside such a
  # child; a call that needs a claim and finds none holds no claim, and the
  # executor refuses it.
  autonomous_approval_claim_token: str | None = field(
    default=None,
    repr=False,
    compare=False,
  )
  # Built by the run owner's child entry; handed to every runner that child
  # builds. Absent outside such a child.
  autonomous_call_row_reporter: CallRowReporter | None = field(
    default=None,
    repr=False,
  )
  input_answer_waiters: InputAnswerWaiters | None = field(default=None, repr=False, compare=False)
  # The run's load rows as PartyLoad (control_run_id, load_seq, party, record): the
  # launch envelope's in envelope order (run chain, oldest run first), then each
  # load this run reports. ONE append-only list, shared by reference with every
  # session derived from this one (never rebound), so a session derived before a
  # load still sees it. Each party's fold takes its own lineage's rows from here,
  # and a learning fork rebuilt cold applies its recorded cut to them.
  autonomous_load_rows: list[PartyLoad] = field(
    default_factory=list,
    repr=False,
  )
  # This run's own control run id: half of a learning fork's launch cut point.
  autonomous_control_run_id: str | None = None
  # The run chain this run resumed from, oldest first, ending at this run's own id;
  # it places a learning fork's cut among the runs, loads or not. Empty outside a run.
  autonomous_run_chain: tuple[str, ...] = field(default=(), repr=False)
  # The party keys whose rows this session's fold holds: the root's ("root",), a
  # registry child's lineage task ids. None when the fold is not a party lineage
  # (a learning fork holds a snapshot): no cut can name it, so none is recorded.
  autonomous_load_party_keys: tuple[str, ...] | None = field(default=None, repr=False)
  autonomous_control_event_log: EventLog | None = field(default=None, repr=False)
  autonomous_session_log_authority: AutonomousSessionLogAuthority | None = field(
    default=None,
    repr=False,
  )
  autonomous_session_log_location: AgentSessionLogLocation | None = field(
    default=None,
    repr=False,
  )
  batch_approval_projected: bool | None = None
  batch_approval_scope: BatchApprovalScope | None = field(default=None, repr=False)
  batch_run_ref: Any | None = None
  batch_id: int | None = None
  batch_stage_run_seq: int | None = None
  tool_result_spill_sink: SpillSink | None = field(default=None, repr=False)
  control_chat_tasks: Dict[str, asyncio.Task[Any]] = field(default_factory=dict)
  event_history: SessionEventHistory = field(default_factory=SessionEventHistory)
  initial_message: str = ""
  dispatch_scope: dict[str, Any] | None = None
  stage_skill_route: dict[str, str] | None = None
  purpose: str | None = None
  #: Who this session is for, minted positively by the door that creates it
  #: (the person's presence decides, `caller_kind_from_presence`, with or without a credentials
  #: resolver; at chat init and at the control session door. A dispatched run's session and the
  #: runtime child set `agent`). A product door
  #: that needs the caller's kind reads it and refuses a session no door
  #: classified. Distinct from `purpose`, which is the turn's context purpose
  #: and is rewritten on every /api/chat turn.
  caller_kind: CallerKind | None = None
  #: True only when this session was minted in this gateway process from a web subject
  #: assertion verified for that very init (chat init or control-session mint), or, in a
  #: placed runtime, from an init that presented its own placement's web door key (only the
  #: edge holds it, and it presents it after verifying a fresh assertion). False for every
  #: roster key whatever its channel, the Excel pane's Google dialog (it resolves
  #: to a roster key), every restored session and every dispatched or child session. Deciding
  #: an order reads it (`approving_an_order_requires_signed_in_person`).
  signed_in_person: bool = False
  #: Risk's optional verified sign-in method. Only the money decider reads it.
  sign_in_method: Literal["google", "development", "unknown"] | None = None
  #: Original authentication epoch timestamp (seconds) when the person signed in.
  signed_in_at: int | None = None
  #: The live connection this session proved (Form C section 3.3), and its level. Set by the
  #: door that verifies the connection's own credential; None for every other session, which
  #: is then a person's only by `signed_in_person`. The store re-checks `connection_id` at
  #: every vote and setting write, so a revoke ends it on an open session.
  connection_id: str | None = None
  connection_level: ConnectionLevel | None = None
  #: Mints the per-turn delegated bearer an agent tool callback presents (the
  #: AuthManager sets it when it issues or verifies this session's token); the
  #: dispatcher injects that bearer into MCP meta instead of the session's own.
  #: Awaited: a placed runtime states the bearer to its edge before returning it.
  tool_callback_token_issuer: Callable[[str], Coroutine[Any, Any, str]] | None = field(
    default=None, repr=False, compare=False,
  )
  tool_callback_tokens: Dict[str, str] = field(default_factory=dict, repr=False, compare=False)
  #: turn id -> the expiry last stated to the edge for that turn's callback bearer.
  tool_callback_binding_expiry: Dict[str, int] = field(default_factory=dict, repr=False, compare=False)
  #: Keeps the binding of the callback bearer one tool call presents stated while that call
  #: is in flight (the AuthManager sets it with the issuer); the dispatcher holds it open
  #: around the call.
  tool_callback_binding_keeper: Callable[[str], contextlib.AbstractAsyncContextManager[None]] | None = field(
    default=None, repr=False, compare=False,
  )
  learn_memory_nudge_turns: int = 0
  learn_skill_nudge_iters: int = 0
  learning_fork_config: LearningForkConfig | None = field(default=None, repr=False)
  learning_fork_operation_catalog: AgentOperationCatalog | None = field(
    default=None,
    repr=False,
  )
  learning_fork_tool_answerer: ToolAnswerer | None = field(default=None, repr=False)
  learning_fork_ledger: Any | None = field(default=None, repr=False)
  learning_fork_registry: Any | None = field(default=None, repr=False)
  workflow_output_reader: WorkflowOutputReader | None = field(
    default=None,
    repr=False,
  )
  workflow_settlement_obstruction: WorkflowSettlementObstructionReader | None = field(
    default=None,
    repr=False,
    compare=False,
  )
  _gateway_dispatcher_deps: GatewayDispatcherDeps | None = field(
    default=None,
    repr=False,
    compare=False,
  )
  commercial_work_starts_by_turn: dict[str, Any] = field(
    default_factory=dict, repr=False, compare=False,
  )
  _capability_selections_bound: bool = field(default=False, repr=False)
  _turn_counter: int = field(default=0, repr=False)
  _revoked_claims: set[int] = field(default_factory=set, repr=False, compare=False)
  _slot_vacated: asyncio.Event = field(default_factory=asyncio.Event, repr=False, compare=False)
  _expiry_hooks_complete: bool = field(default=False, repr=False)
  _expiry_hooks_done: asyncio.Event = field(default_factory=asyncio.Event, repr=False, compare=False)
  _gone_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False, compare=False)
  _final_expiry_hook_index: int = field(default=0, repr=False)
  _expiry_task: asyncio.Task[None] | None = field(default=None, repr=False)
  _expiry_retry_handle: asyncio.TimerHandle | None = field(
    default=None,
    repr=False,
  )

  def __post_init__(self) -> None:
    self.enrolled_user_key_providers = validate_user_key_providers(
      self.enrolled_user_key_providers, field_name="enrolled_user_key_providers",
    )
    self.unavailable_user_key_providers = validate_user_key_providers(
      self.unavailable_user_key_providers, field_name="unavailable_user_key_providers",
    )
    if self.enrolled_user_key_providers & self.unavailable_user_key_providers:
      raise ValueError("user-key provider enrollment cannot be both known and unavailable")
    if self.owner_user_id is not None:
      self.owner_user_id = parse_storage_identity(self.owner_user_id).storage_id
    if isinstance(self.slot, SlotVacant):
      self._slot_vacated.set()

  @property
  def active_turn(self) -> SessionStream | None:
    """The currently attached turn stream, or None when VACANT or RESERVED."""

    if isinstance(self.slot, SlotAttached):
      return self.slot.turn
    return None

  def turn_phase(self) -> TurnPhase:
    """Single canonical reader of 'is a turn in flight'."""

    if isinstance(self.slot, SlotVacant):
      return "idle"
    if isinstance(self.slot, SlotReserved):
      return "preparing"
    return "settling" if log_has_terminal(self.slot.turn.event_log) else "answering"

  def replayable_turn(self) -> SessionStream | None:
    """Return the attached chat/continuation turn, else the last replayable turn."""

    if isinstance(self.slot, SlotAttached) and self.slot.claim.kind in ("chat", "continuation"):
      return self.slot.turn
    return self.last_replayable_turn

  def reserve_turn(self, kind: TurnKind) -> SlotReserveOutcome:
    """Reserve this session's single writer slot synchronously."""

    candidate = TurnClaim(
      ref=TurnRef(
        session_id=self.session_id,
        incarnation=self.incarnation,
        turn_no=self._turn_counter + 1,
      ),
      kind=kind,
    )
    turn_has_terminal = (
      isinstance(self.slot, SlotAttached)
      and log_has_terminal(self.slot.turn.event_log)
    )
    next_slot, outcome = step_turn_slot(
      self.slot,
      self.life,
      "reserve",
      new_claim=candidate,
      turn_has_terminal=turn_has_terminal,
    )
    if outcome == "reserved":
      self._turn_counter += 1
      self.slot = next_slot
      self._slot_vacated.clear()
      return SlotReservedOutcome(claim=candidate)
    if outcome == "refused:session_retired":
      return SlotRefused(reason="session_retired")
    if outcome == "busy:preparing":
      return SlotBusy(phase="preparing", vacated=self._slot_vacated)
    if outcome == "busy:settling":
      return SlotBusy(phase="settling", vacated=self._slot_vacated)
    return SlotBusy(phase="answering", vacated=self._slot_vacated)

  def attach_turn(self, claim: TurnClaim, turn: SessionStream) -> SlotAttachedOutcome | SlotLost:
    """Attach a turn stream under a held reservation claim synchronously."""

    revoked = id(claim) in self._revoked_claims
    next_slot, outcome = step_turn_slot(
      self.slot,
      self.life,
      "attach",
      claim=claim,
      turn=turn,
      revoked=revoked,
    )
    if outcome == "attached":
      self.slot = next_slot
      turn.session = self
      return SlotAttachedOutcome()
    reason = outcome.split(":", 1)[1] if ":" in outcome else "claim_lost"
    return SlotLost(reason=reason)

  def attach_turn_spending(
    self,
    claim: TurnClaim,
    turn: SessionStream,
    spend: Callable[[], Any],
  ) -> SlotAttachOutcome:
    """Check the claim, execute the one-time spend, and attach only on Consumed."""

    if not (isinstance(self.slot, SlotReserved) and self.slot.claim is claim):
      reason = "session_retired" if id(claim) in self._revoked_claims else "claim_lost"
      return SlotLost(reason=reason)
    outcome = spend()
    kind = getattr(outcome, "reason", None)
    if kind == "not_consumed":
      return SlotSpendRefused(
        kind="not_consumed",
        code=str(outcome.code),
        message=str(outcome.message),
        status_code=int(outcome.status_code),
      )
    if kind == "consumed_not_runnable":
      return SlotSpendRefused(
        kind="consumed_not_runnable",
        code=str(outcome.code),
        message=str(outcome.message),
        status_code=int(outcome.status_code),
      )
    attached = self.attach_turn(claim, turn)
    if isinstance(attached, SlotLost):
      return attached
    return SlotAttachedOutcome(context=getattr(outcome, "context", None))

  def finish_turn(
    self,
    claim: TurnClaim,
    *,
    close_stream: Callable[[SessionStream], None] | None = None,
  ) -> SlotFinishOutcome:
    """Release a RESERVED or ATTACHED claim synchronously."""

    prev_slot = self.slot
    next_slot, outcome = step_turn_slot(
      prev_slot,
      self.life,
      "finish",
      claim=claim,
    )
    if outcome.startswith("lost:"):
      return SlotFinishLost(reason=outcome.split(":", 1)[1])
    if isinstance(prev_slot, SlotAttached):
      turn = prev_slot.turn
      closer = close_stream if close_stream is not None else _default_close_turn_stream
      recorded_replayable = outcome == "finished_replayable"
      try:
        closer(turn)
      finally:
        self.slot = next_slot
        if recorded_replayable:
          self.last_replayable_turn = turn
        turn.settled.set()
        self._slot_vacated.set()
      return SlotFinished(turn=turn, recorded_replayable=recorded_replayable)
    self.slot = next_slot
    self._slot_vacated.set()
    return SlotFinished(turn=None, recorded_replayable=False)

  def _retire_slot(self) -> None:
    """Apply session retirement to the slot in the same loop step as LIVE -> RETIRING."""

    prev_slot = self.slot
    next_slot, outcome = step_turn_slot(prev_slot, self.life, "retire")
    if outcome == "revoked" and isinstance(prev_slot, SlotReserved):
      self._revoked_claims.add(id(prev_slot.claim))
      self.slot = next_slot
      self._slot_vacated.set()

  async def await_expiry_hooks_done(self) -> None:
    await self._expiry_hooks_done.wait()

  async def await_gone(self) -> None:
    await self._gone_event.wait()

  @property
  def conversation_session_id(self) -> str:
    """The session id the durable log was created under: the origin's after an init-time resume."""

    return self.resumed_from_session_id or self.session_id

  @property
  def loaded_local_tools(self) -> DerivedToolNames:
    """The local tools this session has loaded, folded from its load records.

    Read-only: a load or unload is a record appended to `mcp_activation_fold`.
    """

    return DerivedToolNames(lambda: self.mcp_activation_fold.loaded_local_tools)


def child_gateway_session(
  parent: GatewaySession,
  *,
  session_id: str,
  tenant: AdmittedTenant | None,
  auth_config: Mapping[str, Any],
  user_id: str,
  user_email: str | None,
  load_party_key: str | None = None,
) -> GatewaySession:
  """Mint a child with its own load state and the run's existing reporter."""
  child = GatewaySession(
    session_id=session_id,
    api_key_hash=parent.api_key_hash,
    created_at=parent.created_at,
    expires_at=parent.expires_at,
    user_id=user_id,
    user_email=user_email,
    risk_user_id=parent.risk_user_id,
    owner_user_id=tenant.storage_id if tenant is not None else None,
    role=tenant.role if tenant is not None else require_inherited_role(parent),
    capabilities=normalize_session_capabilities(getattr(parent, "capabilities", ())),
    enrolled_user_key_providers=parent.enrolled_user_key_providers,
    unavailable_user_key_providers=parent.unavailable_user_key_providers,
    auth_config=dict(auth_config),
    channel=parent.channel,
    run_attribution=dict(parent.run_attribution),
    is_public=parent.is_public,
    tenant_id=tenant.tenant_id if tenant is not None else None,
  )
  child.mcp_activation_fold = parent.mcp_activation_fold.for_party(
    load_party_key if load_party_key is not None else session_id,
  )
  if parent.autonomous_call_row_reporter is not None:
    child.autonomous_call_row_reporter = parent.autonomous_call_row_reporter
  child.autonomous_load_rows = parent.autonomous_load_rows
  child.autonomous_control_run_id = parent.autonomous_control_run_id
  child.autonomous_run_chain = parent.autonomous_run_chain
  child.autonomous_load_party_keys = (
    load_party_key if load_party_key is not None else session_id,
  )
  return child


def bind_session_capability_selections(
  session: GatewaySession,
  *,
  run_overrides: Mapping[CapabilityId, ModelSelectionIntent],
  model_preset: str | None = None,
) -> None:
  """Freeze normalized role selections and the run preset exactly once."""

  if session._capability_selections_bound:
    raise ValueError("session capability selections are already bound")
  normalized = dict(run_overrides)
  for capability_id in normalized:
    if capability_id not in CAPABILITY_IDS:
      raise ValueError(f"unknown capability_id: {capability_id!r}")
    if capability_id in {SESSION_DRIVER_CAPABILITY, "node.fork"}:
      raise ValueError(f"{capability_id} cannot be selected at session init")
  for capability_id, intent in normalized.items():
    if not isinstance(intent, ModelSelectionIntent):
      raise TypeError(
        f"{capability_id} model override must be stable-key selection intent"
      )
  session.capability_run_overrides = MappingProxyType(normalized)
  session.model_preset = model_preset
  session._capability_selections_bound = True


def service_credential_handle_id(*, tenant_id: str, provider: str) -> str:
  """The deployment's one credential slot for a provider family.

  A service-principal credential is named by this slot, so a bind frozen under
  it reauthorizes in any later context that holds the slot's credential.
  """

  return f"service:{tenant_id}:capability:{provider}"


def bind_session_credentials(
  session: GatewaySession,
  *,
  tenant_id: str,
  credential_principal: CredentialPrincipal,
  provider: str | None = None,
  allow_service_for_interactive: bool = False,
  handle_id: str | None = None,
) -> CredentialHandle:
  """Attach secret-free credential provenance to a gateway session.

  The principal must come from a trusted resolver or server-owned policy. It is
  never inferred from the credential payload, billing mode, or channel.
  """

  normalized_tenant_id = _normalize_required_tenant_id(tenant_id)
  if getattr(session, "session_credential_handle", None) is not None:
    raise ValueError("session credentials are already bound")
  existing_tenant_id = getattr(session, "tenant_id", None)
  if existing_tenant_id is not None and existing_tenant_id != normalized_tenant_id:
    raise ValueError("credential tenant does not match existing session tenant_id")
  actor_id = (
    _session_actor_id(session)
    if credential_principal == "user"
    else None
  )
  credential_provider = _session_credential_provider(session, provider)
  credential_source = (session.auth_config or {}).get("credential_source")
  generation_ref = (
    credential_source.get("generation_ref")
    if credential_provider == "anthropic" and isinstance(credential_source, Mapping)
    else None
  )
  user_key = user_key_marker(session.auth_config or {})
  if user_key is not None:
    handle_id = user_key_handle_id(
      risk_user_id=user_key.risk_user_id, provider=credential_provider,
    )
  elif (
    credential_principal == "user"
    and is_user_key_provider(credential_provider)
    and (session.auth_config or {}).get("auth_mechanism") == "api_key"
    and (session.auth_config or {}).get("entitlement_kind") == "commercial_byok"
  ):
    # Credit-exhausted session starts have a user API route but no leased
    # material. The capability materializer resolves this exact user's pool.
    handle_id = user_key_handle_id(
      risk_user_id=session.risk_user_id, provider=credential_provider,
    )
  if handle_id is None and generation_ref is None and credential_principal == "service":
    handle_id = service_credential_handle_id(
      tenant_id=normalized_tenant_id, provider=credential_provider,
    )
  handle = CredentialHandle(
    handle_id=handle_id or generation_ref or f"cred_{uuid.uuid4().hex}",
    provider=credential_provider,
    principal=credential_principal,
    tenant_id=normalized_tenant_id,
    actor_id=actor_id,
  )
  session.tenant_id = normalized_tenant_id
  session.session_credential_handle = handle
  session.allow_service_for_interactive = bool(allow_service_for_interactive)
  return handle


def attach_session_credential_handle(
  session: GatewaySession,
  handle: CredentialHandle,
  *,
  allow_service_for_interactive: bool = False,
) -> None:
  """Attach an existing immutable handle, preserving its opaque identity."""

  if getattr(session, "session_credential_handle", None) is not None:
    raise ValueError("session credentials are already bound")
  provider = _session_credential_provider(session, None)
  if handle.provider != provider:
    raise ValueError("credential handle provider does not match session auth_config")
  existing_tenant_id = getattr(session, "tenant_id", None)
  if existing_tenant_id is not None and existing_tenant_id != handle.tenant_id:
    raise ValueError("credential handle tenant does not match session tenant_id")
  expected_actor = _session_actor_id(session)
  if handle.principal == "user" and handle.actor_id != expected_actor:
    raise ValueError("user credential handle actor does not match session owner")
  session.tenant_id = handle.tenant_id
  session.session_credential_handle = handle
  session.allow_service_for_interactive = bool(allow_service_for_interactive)


class SessionStore:
  """In-memory session registry. A session lives until it is explicitly expired.

  ``expires_at`` is the token's issue-time lifetime hint for clients; nothing
  here enforces it.
  """

  def __init__(
    self,
    ttl: int = 3600,
    *,
    ttl_resolver: TtlResolver = default_ttl_resolver,
  ) -> None:
    self.ttl = ttl
    self.ttl_resolver = ttl_resolver
    self.sessions: Dict[str, GatewaySession] = {}
    self._session_kinds: Dict[str, SessionKind] = {}
    self._incarnation_counter: int = 0
    self._on_expiry: OnSessionExpiry | None = None
    self._on_expiry_hooks: list[OnSessionExpiry] = []
    self._on_final_expiry_hooks: list[OnSessionExpiry] = []
    self._expiry_blockers: list[SessionExpiryBlocker] = []
    self._resume_log_locks: Dict[Path, tuple[asyncio.Lock, int]] = {}

  @contextlib.asynccontextmanager
  async def hold_log_resume(self, path: Path) -> AsyncGenerator[None, None]:
    """Serialize resume-check, prior-session expiry wait, and new-session binding for one log."""
    target = Path(path).resolve(strict=False)
    entry = self._resume_log_locks.get(target)
    if entry is None:
      lock = asyncio.Lock()
      self._resume_log_locks[target] = (lock, 1)
    else:
      lock, waiters = entry
      self._resume_log_locks[target] = (lock, waiters + 1)
    try:
      async with lock:
        yield
    finally:
      cur = self._resume_log_locks.get(target)
      if cur is not None:
        cur_lock, cur_waiters = cur
        if cur_waiters <= 1:
          self._resume_log_locks.pop(target, None)
        else:
          self._resume_log_locks[target] = (cur_lock, cur_waiters - 1)

  def set_on_expiry(self, hook: OnSessionExpiry) -> None:
    """Replace the session-expiry cleanup hook.

    Prefer ``add_on_expiry`` when composing multiple cleanup owners.
    """
    self._on_expiry = hook
    self._on_expiry_hooks = [hook]

  def add_on_expiry(self, hook: OnSessionExpiry) -> None:
    """Register immediate cleanup run exactly once when expiry begins."""
    self._on_expiry_hooks.append(hook)

  def add_on_final_expiry(self, hook: OnSessionExpiry) -> None:
    """Register teardown deferred until every runtime owner is finished."""

    self._on_final_expiry_hooks.append(hook)

  def add_expiry_blocker(self, blocker: SessionExpiryBlocker) -> None:
    """Register a side-effect-free runtime-ownership count for expiry."""

    if not callable(blocker):
      raise TypeError("session expiry blocker must be callable")
    self._expiry_blockers.append(blocker)

  def create_session(
    self,
    api_key_hash: str,
    *,
    user_id: str,
    user_email: str | None = None,
    risk_user_id: int = 0,
    role: Literal["owner", "invite"] = "invite",
    capabilities: frozenset[str] | set[str] | tuple[str, ...] | list[str] = frozenset(),
    model_entitled_capabilities: frozenset[str] = frozenset(),
    model_entitled_keys: frozenset[str] = frozenset(),
    enrolled_user_key_providers: frozenset[str] = frozenset(),
    unavailable_user_key_providers: frozenset[str] = frozenset(),
    kind: SessionKind = "chat",
    auth_config: dict[str, Any] | None = None,
    ttl_seconds: int | None = None,
    schema_version: int = DEFAULT_SCHEMA_VERSION,
    owner_user_id: str | None = None,
    raw_user_id: str | None = None,
    user_slug: str | None = None,
    user_aliases: tuple[str, ...] | list[str] | None = None,
    identity_status: str | None = None,
    tenant_id: str | None = None,
    credential_principal: CredentialPrincipal | None = None,
    session_credential_handle: CredentialHandle | None = None,
    allow_service_for_interactive: bool = False,
  ) -> GatewaySession:
    now = int(time.time())
    session_id = f"sess_{uuid.uuid4().hex}"
    normalized_user_id = user_id
    ttl = (
      resolve_ttl_seconds(self.ttl_resolver, normalized_user_id, SESSION_TTL, self.ttl)
      if ttl_seconds is None
      else int(ttl_seconds)
    )
    try:
      normalized_risk_user_id = int(risk_user_id or 0)
    except (TypeError, ValueError):
      normalized_risk_user_id = 0
    normalized_owner_user_id = owner_user_id
    if normalized_owner_user_id is None:
      normalized_owner_user_id = str(normalized_risk_user_id) if normalized_risk_user_id > 0 else user_id
    normalized_raw_user_id = _normalize_optional_identity_value(raw_user_id) or normalized_user_id
    normalized_user_slug = _normalize_optional_identity_value(user_slug)
    if (
      normalized_user_slug is None
      and normalized_risk_user_id > 0
      and normalized_raw_user_id != normalized_owner_user_id
      and not normalized_raw_user_id.isdecimal()
    ):
      normalized_user_slug = normalized_raw_user_id
    normalized_identity_status = (
      _normalize_optional_identity_value(identity_status)
      or ("fallback_canonical" if normalized_risk_user_id > 0 else "legacy_user_id_fallback")
    )
    session = GatewaySession(
      session_id=session_id,
      api_key_hash=api_key_hash,
      created_at=now,
      expires_at=now + ttl,
      user_id=normalized_user_id,
      user_email=user_email,
      risk_user_id=normalized_risk_user_id,
      role=role,
      capabilities=normalize_session_capabilities(capabilities),
      model_entitled_capabilities=frozenset(model_entitled_capabilities),
      model_entitled_keys=frozenset(model_entitled_keys),
      enrolled_user_key_providers=enrolled_user_key_providers,
      unavailable_user_key_providers=unavailable_user_key_providers,
      kind=kind,
      auth_config=dict(auth_config) if auth_config is not None else None,
      owner_user_id=normalized_owner_user_id,
      raw_user_id=normalized_raw_user_id,
      user_slug=normalized_user_slug,
      user_aliases=_normalize_session_aliases(
        owner_user_id=normalized_owner_user_id,
        raw_user_id=normalized_raw_user_id,
        user_slug=normalized_user_slug,
        user_email=user_email,
        user_aliases=user_aliases,
      ),
      identity_status=normalized_identity_status,
      tenant_id=(
        _normalize_required_tenant_id(tenant_id)
        if tenant_id is not None
        else None
      ),
      allow_service_for_interactive=bool(allow_service_for_interactive),
      schema_version=int(schema_version),
      result_queue=asyncio.Queue(),
    )
    if credential_principal is not None and session_credential_handle is not None:
      raise ValueError(
        "provide credential_principal or session_credential_handle, not both"
      )
    if credential_principal is not None:
      bind_session_credentials(
        session,
        tenant_id=_normalize_required_tenant_id(tenant_id),
        credential_principal=credential_principal,
        allow_service_for_interactive=allow_service_for_interactive,
      )
    elif session_credential_handle is not None:
      if tenant_id is not None and session_credential_handle.tenant_id != session.tenant_id:
        raise ValueError("credential handle tenant does not match session tenant_id")
      attach_session_credential_handle(
        session,
        session_credential_handle,
        allow_service_for_interactive=allow_service_for_interactive,
      )
    self._incarnation_counter += 1
    session.incarnation = self._incarnation_counter
    session.life = SessionLife.LIVE
    self.sessions[session_id] = session
    self._session_kinds[session_id] = kind
    return session

  def register_session(self, session: GatewaySession) -> None:
    """Register an already-constructed session with exact caller authority."""

    if type(session) is not GatewaySession:
      raise TypeError("registered session must be an exact GatewaySession")
    if (
      not session.session_id
      or not session.api_key_hash
      or session.expires_at <= session.created_at
      or session.kind not in {"chat", "control"}
      or session.life is not SessionLife.LIVE
    ):
      raise ValueError("registered session is invalid")
    existing = self.sessions.get(session.session_id)
    existing_life = existing.life if existing is not None else None
    _next_life, outcome = step_session_life(existing_life, "register")
    if outcome == "refused:id_live":
      raise SessionRegistrationRefused("id_live", "session_id is already registered")
    if outcome == "refused:prior_retiring":
      raise SessionRegistrationRefused("prior_retiring", "prior session under session_id is retiring")
    self._incarnation_counter += 1
    session.incarnation = self._incarnation_counter
    session.life = SessionLife.LIVE
    self.sessions[session.session_id] = session
    self._session_kinds[session.session_id] = session.kind

  def get_session(self, session_id: str) -> Optional[GatewaySession]:
    session = self.sessions.get(session_id)
    if session is None or session.life is not SessionLife.LIVE:
      return None
    return session

  def visible_sessions_snapshot(self) -> tuple[GatewaySession, ...]:
    """Return sessions that are LIVE."""

    return tuple(
      session
      for session in tuple(self.sessions.values())
      if session.life is SessionLife.LIVE
    )

  def live_session_bound_to_log(self, path: Path) -> GatewaySession | None:
    """Return the visible session whose durable log is `path`, if any.

    A session is bound to a log once it was resumed onto it
    (`resume_log_path`) or once its first turn opened it
    (`agent_session_log`). Paths compare after resolution.
    """

    target = Path(path).resolve(strict=False)
    for session in self.visible_sessions_snapshot():
      bound_log = session.agent_session_log
      bound_paths = (
        session.resume_log_path,
        bound_log.path if bound_log is not None else None,
      )
      if any(
        candidate is not None
        and Path(candidate).resolve(strict=False) == target
        for candidate in bound_paths
      ):
        return session
    return None

  def _begin_retirement(self, session: GatewaySession) -> str:
    next_life, outcome = step_session_life(session.life, "expire")
    if outcome == "retiring" and next_life is SessionLife.RETIRING:
      session.life = SessionLife.RETIRING
      session._retire_slot()
    return outcome

  def expire_session(self, session_id: str) -> None:
    session = self.sessions.get(session_id)
    if session is None:
      return
    outcome = self._begin_retirement(session)
    if outcome == "not_found":
      return
    try:
      loop = asyncio.get_running_loop()
    except RuntimeError:
      if (
        self._expiry_blocked(session)
        or self._immediate_expiry_hooks()
        or self._on_final_expiry_hooks
      ):
        return
      session._expiry_hooks_complete = True
      session._expiry_hooks_done.set()
      session.life = SessionLife.GONE
      if self.sessions.get(session_id) is session:
        self.sessions.pop(session_id, None)
        self._session_kinds.pop(session_id, None)
      self._cleanup_session_files(session)
      session._gone_event.set()
      return
    task = session._expiry_task
    if task is None or task.done():
      task = loop.create_task(
        self._expire_session_async(session),
        name=f"{session.session_id}:expiry",
      )
      session._expiry_task = task

  async def expire_session_async(self, session_id: str) -> None:
    session = self.sessions.get(session_id)
    if session is None:
      return
    outcome = self._begin_retirement(session)
    if outcome == "not_found":
      return
    task = session._expiry_task
    if task is None or task.done():
      task = asyncio.create_task(
        self._expire_session_async(session),
        name=f"{session.session_id}:expiry",
      )
      session._expiry_task = task
    if task is not asyncio.current_task():
      await asyncio.shield(task)

  async def _expire_session_async(self, session: GatewaySession) -> None:
    handle = session._expiry_retry_handle
    if handle is not None:
      handle.cancel()
      session._expiry_retry_handle = None
    if not session._expiry_hooks_complete:
      await self._safe_expiry_hooks(session, self._immediate_expiry_hooks())
      session._expiry_hooks_complete = True
      session._expiry_hooks_done.set()
    if self._expiry_blocked(session):
      self._schedule_expiry_retry(session)
      return
    if not await self._run_final_expiry_hooks(session):
      self._schedule_expiry_retry(session)
      return
    self._cleanup_session_files(session)
    next_life, _ = step_session_life(session.life, "retire_complete")
    if next_life is SessionLife.GONE:
      session.life = SessionLife.GONE
    if self.sessions.get(session.session_id) is session:
      self.sessions.pop(session.session_id, None)
      self._session_kinds.pop(session.session_id, None)
    session._gone_event.set()

  def _schedule_expiry_retry(self, session: GatewaySession) -> None:
    existing = session._expiry_retry_handle
    if existing is not None and not existing.cancelled():
      return
    loop = asyncio.get_running_loop()

    def retry() -> None:
      session._expiry_retry_handle = None
      if self.sessions.get(session.session_id) is session:
        self.expire_session(session.session_id)

    session._expiry_retry_handle = loop.call_later(
      SESSION_EXPIRY_RETRY_SECONDS,
      retry,
    )

  def _immediate_expiry_hooks(self) -> tuple[OnSessionExpiry, ...]:
    hooks = list(self._on_expiry_hooks)
    if not hooks and self._on_expiry is not None:
      hooks = [self._on_expiry]
    return tuple(hooks)

  async def _safe_expiry_hooks(
    self,
    session: GatewaySession,
    hooks: tuple[OnSessionExpiry, ...],
  ) -> None:
    for hook in hooks:
      try:
        result = hook(session)
        if inspect.isawaitable(result):
          await result
      except Exception:
        pass

  async def _run_final_expiry_hooks(self, session: GatewaySession) -> bool:
    """Advance retry-safe final teardown without skipping a failed hook."""

    hooks = tuple(self._on_final_expiry_hooks)
    while session._final_expiry_hook_index < len(hooks):
      hook = hooks[session._final_expiry_hook_index]
      try:
        result = hook(session)
        if inspect.isawaitable(result):
          await result
      except Exception:
        return False
      session._final_expiry_hook_index += 1
    return True

  def _expiry_blocked(self, session: GatewaySession) -> bool:
    if isinstance(session.slot, SlotAttached):
      return True
    for blocker in tuple(self._expiry_blockers):
      try:
        count = blocker(session)
      except Exception:
        return True
      if type(count) is not int or count < 0 or count != 0:
        return True
    return False

  @staticmethod
  def _cleanup_session_files(session: GatewaySession) -> None:
    if session.code_execution_work_dir:
      shutil.rmtree(session.code_execution_work_dir, ignore_errors=True)
      session.code_execution_work_dir = None
    session.tool_result_spill_sink = None


#: The purpose claim of a delegated bearer minted for an agent tool's callback into
#: a product route. The gateway signs it; a bearer cannot drop the claim, so a
#: product route that reads it knows the caller is an agent, never a human.
AGENT_TOOL_CALLBACK_PURPOSE = "agent_tool_callback"
#: The stored purpose of a detached runtime child's session (set at launch).
AUTONOMOUS_RUNTIME_SESSION_PURPOSE = "autonomous_runtime"
def parse_recorded_caller_kind(event: Mapping[str, object]) -> CallerKind | None:
  """The caller kind a stored attach event recorded, parsed strictly.

  An absent key (an attach written before caller kinds were recorded) and a null
  value (the writing session had no caller kind) are both unclassified, which every
  door that reads the kind refuses; any value but `human` or `agent` is corrupt.
  """
  if "caller_kind" not in event:
    return None
  value = event["caller_kind"]
  if value is None:
    return None
  if value == "human":
    return "human"
  if value == "agent":
    return "agent"
  raise ValueError(f"attach caller_kind must be 'human', 'agent' or null, got {value!r}")


_TOOL_CALLBACK_TOKEN_TURNS_KEPT = 8
# How long a placed runtime's edge routes a tool-callback bearer after the runtime last stated
# it. The runtime restates it once less than half remains: at each dispatch, and on a timer
# while a tool call presenting it is in flight (an MCP tool call has no deadline), so the
# binding lasts as long as the work that uses it and lapses this long after the work ends.
# `session.expires_at` is a client hint the store never enforces, so it is not this lifetime.
_TOOL_CALLBACK_BINDING_SECONDS = 7200
_TOOL_CALLBACK_BINDING_RECHECK_SECONDS = _TOOL_CALLBACK_BINDING_SECONDS // 8

log = logging.getLogger(__name__)


class AuthManager:
  """Issue and verify JWT session tokens for the gateway HTTP API."""

  def __init__(
    self,
    secret: str,
    valid_keys: Set[str],
    session_store: SessionStore,
    relay_identities: Mapping[str, Mapping[str, Any]] | None = None,
  ) -> None:
    # Anyone holding the secret can mint a session for any user, and an HS256 key
    # shorter than the hash output is brute-forceable from one issued token (RFC 7518
    # §3.2), so a short secret is an auth hole, not a configuration preference.
    if len(secret.encode("utf-8")) < JWT_HS256_MIN_SECRET_BYTES:
      raise ValueError(
        f"JWT signing secret must be at least {JWT_HS256_MIN_SECRET_BYTES} bytes for {JWT_ALGORITHM}"
      )
    self._secret = secret
    self._valid_keys = set(valid_keys)
    self._requires_api_key = bool(self._valid_keys)
    self.session_store = session_store
    # The relay key set: sha256(key) -> the person's identity row. It is no part of `_valid_keys`, so
    # no door that validates an API key admits a relay key; `chat_init` asks `relay_identity` first.
    self._relay_identities: dict[str, dict[str, Any]] = {
      digest: dict(row) for digest, row in (relay_identities or {}).items()
    }
    # A placed runtime's edge routes a bearer only by a hash it bound; the delegated tool
    # callback bearer is minted here, so its hash is stated to the edge before it is used.
    self._tool_callback_registrar: Callable[[str, int], None] | None = None
    # (session id, turn id) -> the statement of that turn's bearer the edge has not answered yet.
    self._tool_callback_statements: dict[tuple[str, str], asyncio.Future[None]] = {}
    # session id -> the timer restating that session's own bearer while its run lives elsewhere.
    self._session_bearer_keepers: dict[str, asyncio.Task[None]] = {}

  def bind_tool_callback_registrar(self, registrar: Callable[[str, int], None] | None) -> None:
    """Set who learns each tool-callback bearer's (sha256 hex, binding expiry); None: nobody."""
    self._tool_callback_registrar = registrar

  @staticmethod
  def hash_api_key(api_key: str) -> str:
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    return digest[:16]

  @staticmethod
  def get_bearer_token(authorization: Optional[str]) -> str:
    """Return the bearer: the only proof of which user's sessions and runs the caller may act on."""
    if not authorization or not authorization.startswith("Bearer "):
      raise HTTPException(status_code=401, detail="Missing Authorization header")
    return authorization.split(" ", 1)[1]

  def relay_identity(self, api_key: str) -> dict[str, Any] | None:
    """The identity row of a relay key, by the key's sha256; None when the key is no relay key.

    An empty or whitespace key is no relay key, whatever the set holds.
    """
    if not api_key.strip():
      return None
    row = self._relay_identities.get(hashlib.sha256(api_key.encode("utf-8")).hexdigest())
    return None if row is None else dict(row)

  def register_api_key(self, api_key: str) -> None:
    """Admit a credential to the authoritative valid-key set."""
    self._valid_keys.add(api_key)

  def revoke_api_key(self, api_key: str) -> None:
    """Remove a credential without changing the initial authentication mode."""
    self._valid_keys.discard(api_key)

  def validate_api_key(self, api_key: str) -> None:
    """Partition holders of a configured gateway key from everyone else at session init.

    An initially empty key set means no partition, by `create_agent`'s contract
    (`easy.py`: any non-empty key is accepted); a deployment that must partition
    configures keys, and the product composition root (`api/auth.py`) refuses to
    boot without them. Revoking keys never changes that initial mode.
    """
    if not api_key:
      raise HTTPException(status_code=401, detail="Missing API key")
    if self._requires_api_key and api_key not in self._valid_keys:
      raise HTTPException(status_code=401, detail="Invalid API key")

  def issue_token(self, session: GatewaySession) -> str:
    token = jwt.encode(self._token_payload(session), self._secret, algorithm=JWT_ALGORITHM)
    session.session_token = token
    self._bind_tool_callback_issuer(session)
    return token

  async def issue_tool_callback_token(self, session: GatewaySession, *, turn_id: str) -> str:
    """The delegated bearer an agent tool callback presents on `session`'s behalf
    during one turn: the session's identity, role, channel and entitlements with
    `purpose=agent_tool_callback`, minted once per turn and cached on the session.

    A placed runtime's edge has bound the bearer by the time it is returned: a refused
    statement raises here, so no caller presents a bearer the edge would not route."""
    if type(turn_id) is not str or not turn_id.strip():
      raise ValueError("tool callback token requires a turn id")
    tokens = session.tool_callback_tokens
    token = tokens.get(turn_id)
    if token is None:
      payload = {
        **self._token_payload(session),
        "purpose": AGENT_TOOL_CALLBACK_PURPOSE,
        "turn_id": turn_id,
      }
      token = jwt.encode(payload, self._secret, algorithm=JWT_ALGORITHM)
    # Raises when the edge did not bind it; nothing is cached, so the next call retries.
    await self._state_tool_callback_binding(session, turn_id, token)
    # A sibling call of this turn may have cached the bearer while this one waited.
    cached = tokens.get(turn_id)
    if cached is not None:
      return cached
    while len(tokens) >= _TOOL_CALLBACK_TOKEN_TURNS_KEPT:
      evicted = next(iter(tokens))
      del tokens[evicted]
      session.tool_callback_binding_expiry.pop(evicted, None)
    tokens[turn_id] = token
    return token

  async def _state_tool_callback_binding(self, session: GatewaySession, turn_id: str, token: str) -> None:
    """State `token`'s hash to the edge unless more than half its binding is still ahead.

    The registrar is a blocking call to the edge, which also proxies every stream of this
    runtime: it runs in a worker thread, so the event loop keeps serving while the edge
    answers. Calls of one turn that arrive while its statement is in flight share that
    statement and its refusal; session state changes only here, on the loop.
    """
    registrar = self._tool_callback_registrar
    if registrar is None:
      return
    statement_key = (session.session_id, turn_id)
    while (stating := self._tool_callback_statements.get(statement_key)) is not None:
      await asyncio.wait([stating])
      if not stating.cancelled():
        stating.result()
        return
      # The call that owned the statement was cancelled before the edge answered.
    now = int(time.time())
    if session.tool_callback_binding_expiry.get(turn_id, 0) - now > _TOOL_CALLBACK_BINDING_SECONDS // 2:
      return
    expires_at = now + _TOOL_CALLBACK_BINDING_SECONDS
    stating = asyncio.ensure_future(
      asyncio.to_thread(registrar, hashlib.sha256(token.encode("utf-8")).hexdigest(), expires_at)
    )
    self._tool_callback_statements[statement_key] = stating
    try:
      await stating
    finally:
      del self._tool_callback_statements[statement_key]
    session.tool_callback_binding_expiry[turn_id] = expires_at

  @contextlib.asynccontextmanager
  async def keep_tool_callback_bound(self, session: GatewaySession, token: str) -> AsyncGenerator[None, None]:
    """Hold `token`'s edge binding stated for as long as one tool call presenting it runs.

    The statement made at dispatch covers a bounded time and the call has no deadline, so a
    callback late in a long call would otherwise meet an edge that no longer routes it. A
    token that is not one of `session`'s callback bearers is left alone.
    """
    turn_id = next(
      (turn for turn, kept in session.tool_callback_tokens.items() if kept == token), None,
    )
    if self._tool_callback_registrar is None or turn_id is None:
      yield
      return

    async def restate() -> None:
      while True:
        await asyncio.sleep(_TOOL_CALLBACK_BINDING_RECHECK_SECONDS)
        try:
          await self._state_tool_callback_binding(session, turn_id, token)
        except Exception as exc:
          # Several rechecks fit in the binding still ahead, so the next one retries.
          log.warning("tool callback binding was not restated in flight: %s", exc)

    keeper = asyncio.create_task(restate())
    try:
      yield
    finally:
      keeper.cancel()

  @contextlib.asynccontextmanager
  async def keep_session_bearer_bound(self, session: GatewaySession) -> AsyncGenerator[None, None]:
    """Keep `session.session_token`'s edge binding stated while an interactive turn runs.

    Interactive `/chat/init` sessions start with a 60m edge TTL; long-running turns (e.g.,
    multi-specialist TeamBoard synthesis) can run past 60m while actively executing. Restating
    the session bearer on the edge's callback-bearer door extends `bearer_expiry` for the same
    placement and generation so `/chat/subscribe` reconnects never abort with `401: session
    expired`, while idle sessions still expire on their original TTL.
    """
    registrar = self._tool_callback_registrar
    token = session.session_token
    if registrar is None or not token:
      yield
      return
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

    async def state() -> None:
      await asyncio.to_thread(registrar, token_hash, int(time.time()) + _TOOL_CALLBACK_BINDING_SECONDS)

    async def restate() -> None:
      try:
        await state()
      except Exception as exc:
        log.warning("active turn session bearer binding was not restated on start: %s", exc)
      while True:
        await asyncio.sleep(_TOOL_CALLBACK_BINDING_RECHECK_SECONDS)
        try:
          await state()
        except Exception as exc:
          log.warning("active turn session bearer binding was not restated in flight: %s", exc)

    keeper = asyncio.create_task(restate())
    try:
      yield
    finally:
      keeper.cancel()
      with contextlib.suppress(asyncio.CancelledError):
        await keeper

  async def issue_autonomous_session_token(self, session: GatewaySession) -> str:
    """Register `session` and mint the bearer handed to its autonomous run, bound at the edge.

    The run lives in another process with no issuer of its own, so it and its sub-agents
    present this bearer on every tool callback; only this process can state it to a placed
    runtime's edge. It returns once the edge has bound it, so the run starts only with a
    bearer the edge routes, and keeps it stated until `expire_autonomous_session`. A refused
    statement raises and leaves no session behind.
    """
    self.session_store.register_session(session)
    try:
      token = self.issue_token(session)
      registrar = self._tool_callback_registrar
      if registrar is not None:
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

        async def state() -> None:
          await asyncio.to_thread(registrar, token_hash, int(time.time()) + _TOOL_CALLBACK_BINDING_SECONDS)

        await state()

        async def restate() -> None:
          while True:
            await asyncio.sleep(_TOOL_CALLBACK_BINDING_RECHECK_SECONDS)
            try:
              await state()
            except Exception as exc:
              # Several rechecks fit in the binding still ahead, so the next one retries.
              log.warning("autonomous session bearer binding was not restated: %s", exc)

        self._release_session_bearer(session.session_id)
        self._session_bearer_keepers[session.session_id] = asyncio.create_task(restate())
      return token
    except BaseException:
      self._release_session_bearer(session.session_id)
      self.session_store.expire_session(session.session_id)
      raise

  async def expire_autonomous_session(self, session_id: str) -> None:
    """The run has ended: its bearer is no longer restated (the edge's binding lapses on its
    stated expiry) and its session expires, so this runtime refuses the bearer at once."""
    self._release_session_bearer(session_id)
    await self.session_store.expire_session_async(session_id)

  def _release_session_bearer(self, session_id: str) -> None:
    keeper = self._session_bearer_keepers.pop(session_id, None)
    if keeper is not None:
      keeper.cancel()

  def _bind_tool_callback_issuer(self, session: GatewaySession) -> None:
    session.tool_callback_token_issuer = (
      lambda turn_id: self.issue_tool_callback_token(session, turn_id=turn_id)
    )
    session.tool_callback_binding_keeper = (
      lambda token: self.keep_tool_callback_bound(session, token)
    )

  def _token_payload(self, session: GatewaySession) -> dict[str, Any]:
    return {
      "session_id": session.session_id,
      "api_key_hash": session.api_key_hash,
      "created_at": session.created_at,
      "expires_at": session.expires_at,
      "user_id": session.user_id,
      "user_email": session.user_email,
      "risk_user_id": session.risk_user_id,
      "role": session.role,
      "capabilities": sorted(session.capabilities),
      "model_entitled_capabilities": sorted(session.model_entitled_capabilities),
      "model_entitled_keys": sorted(session.model_entitled_keys),
      "channel": session.channel,
      "is_public": session.is_public,
      "schema_version": session.schema_version,
    }

  def _decode_token(self, token: str) -> dict[str, Any]:
    try:
      payload = jwt.decode(token, self._secret, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError as exc:
      raise HTTPException(status_code=401, detail="Invalid session token") from exc

    if "kind" in payload or "session_class" in payload:
      raise HTTPException(status_code=401, detail="Session class claims are forbidden")
    if "purpose" in payload or "turn_id" in payload:
      turn_id = payload.get("turn_id")
      if (
        payload.get("purpose") != AGENT_TOOL_CALLBACK_PURPOSE
        or type(turn_id) is not str
        or not turn_id.strip()
      ):
        raise HTTPException(status_code=401, detail="Invalid delegated bearer claims")

    session_id = payload.get("session_id")
    api_key_hash = payload.get("api_key_hash")
    expires_at = payload.get("expires_at")

    required_claims = (
      "risk_user_id",
      "role",
      "capabilities",
      "model_entitled_capabilities",
      "model_entitled_keys",
      "channel",
      "is_public",
      "schema_version",
    )
    if (
      not session_id
      or not api_key_hash
      or not expires_at
      or any(claim not in payload for claim in required_claims)
    ):
      raise HTTPException(status_code=401, detail="Invalid session payload")

    session = self.session_store.get_session(session_id)
    if not session or session.api_key_hash != api_key_hash:
      raise HTTPException(status_code=401, detail="Unknown session")
    stored_kind = self.session_store._session_kinds.get(session_id)
    if (
      stored_kind not in {"chat", "control", "relay"}
      or session.kind != stored_kind
    ):
      raise HTTPException(status_code=401, detail="Session kind integrity check failed")

    # A bearer cannot reassert a different user, email, risk user or a higher
    # role than the session store recorded when it issued the session.
    token_user_id = payload.get("user_id")
    if not isinstance(token_user_id, str) or not token_user_id.strip():
      raise HTTPException(status_code=401, detail="Invalid session user_id")
    if token_user_id != session.user_id:
      raise HTTPException(status_code=401, detail="Session user mismatch")
    token_user_email = payload.get("user_email")
    if token_user_email != session.user_email:
      raise HTTPException(status_code=401, detail="Session user email mismatch")

    token_risk_user_id = payload["risk_user_id"]
    try:
      token_risk_user_id = int(token_risk_user_id)
    except (TypeError, ValueError) as exc:
      raise HTTPException(status_code=401, detail="Invalid session risk_user_id") from exc
    if token_risk_user_id != session.risk_user_id:
      raise HTTPException(status_code=401, detail="Session risk user mismatch")

    token_role = payload["role"]
    if token_role not in {"owner", "invite"}:
      raise HTTPException(status_code=401, detail="Invalid session role")
    if token_role != session.role:
      raise HTTPException(status_code=401, detail="Session role mismatch")

    try:
      token_capabilities = normalize_session_capabilities(payload["capabilities"])
    except ValueError as exc:
      raise HTTPException(status_code=401, detail="Invalid session capabilities") from exc
    if token_capabilities != session.capabilities:
      raise HTTPException(status_code=401, detail="Session capabilities mismatch")
    token_model_capabilities = frozenset(
      str(value or "").strip()
      for value in payload["model_entitled_capabilities"]
      if str(value or "").strip()
    )
    token_model_keys = frozenset(
      str(value or "").strip()
      for value in payload["model_entitled_keys"]
      if str(value or "").strip()
    )
    # Model entitlements are a grant the gateway recorded at issue time; a
    # bearer cannot widen which capabilities or model keys it may run beyond
    # the store's copy.
    if token_model_capabilities != session.model_entitled_capabilities:
      raise HTTPException(status_code=401, detail="Session model capability entitlements mismatch")
    if token_model_keys != session.model_entitled_keys:
      raise HTTPException(status_code=401, detail="Session model key entitlements mismatch")

    channel = payload["channel"]
    is_public = payload["is_public"]
    payload["risk_user_id"] = token_risk_user_id
    payload["role"] = token_role
    payload["capabilities"] = sorted(token_capabilities)
    payload["model_entitled_capabilities"] = sorted(token_model_capabilities)
    payload["model_entitled_keys"] = sorted(token_model_keys)
    payload["channel"] = channel if isinstance(channel, str) else None
    payload["is_public"] = is_public if isinstance(is_public, bool) else False
    session.channel = payload["channel"]
    session.is_public = payload["is_public"]
    # The schema version partitions sessions minted under a different token
    # layout: the store's recorded version, not the bearer's claim, says which
    # layout this session's payload follows.
    token_schema_version = payload["schema_version"]
    try:
      token_schema_version = int(token_schema_version)
    except (TypeError, ValueError) as exc:
      raise HTTPException(status_code=401, detail="Invalid session schema_version") from exc
    if token_schema_version != session.schema_version:
      raise HTTPException(status_code=401, detail="Session schema version mismatch")
    payload["schema_version"] = token_schema_version

    return payload

  def _verify(self, token: str, *, admit_relay: bool) -> tuple[GatewaySession, dict[str, Any]]:
    payload = self._decode_token(token)
    session_id = str(payload["session_id"])
    session = self.session_store.get_session(session_id)
    if session is None:
      raise HTTPException(status_code=401, detail="Unknown session")
    if session.kind == "relay" and not admit_relay:
      raise HTTPException(status_code=401, detail=RELAY_SESSION_NOT_ADMITTED)
    if payload.get("purpose") != AGENT_TOOL_CALLBACK_PURPOSE:
      session.session_token = token
    self._bind_tool_callback_issuer(session)
    return session, payload

  def verify_token_with_payload(self, token: str) -> tuple[GatewaySession, dict[str, Any]]:
    """The one default verify core: a session of kind `relay` is refused here, for every door."""
    return self._verify(token, admit_relay=False)

  def verify_relay_token(self, token: str) -> GatewaySession:
    """The one admit: every session `verify_token` accepts, plus a `relay` session.

    Its one caller is `api/auth.py`'s `verify_relay_request_session`, which the IBKR relay's two
    routes reach through `_authenticate_ibkr_request`.
    """
    session, _payload = self._verify(token, admit_relay=True)
    return session

  def verify_token_caller_kind(self, token: str) -> tuple[GatewaySession, CallerKind | None]:
    """The session plus who presents it, classified positively on both sides:
    `agent` for the delegated tool-callback bearer (its gateway-signed claim), else
    the caller kind the session's door minted (`human` or `agent`); None for a
    session no door classified, which the reader refuses rather than attributes."""
    session, payload = self.verify_token_with_payload(token)
    if payload.get("purpose") == AGENT_TOOL_CALLBACK_PURPOSE:
      return session, "agent"
    return session, session.caller_kind

  def verify_token(self, token: str) -> GatewaySession:
    session, _payload = self.verify_token_with_payload(token)

    return session


__all__ = [
  "AGENT_TOOL_CALLBACK_PURPOSE",
  "DEFAULT_RUN_ATTRIBUTION",
  "PresentRunMustBeMapping",
  "init_context_run_attribution",
  "normalize_run_attribution",
  "run_attribution_spend_attrs",
  "run_context_from_env",
  "RUN_ATTRIBUTION_ENV",
  "AUTONOMOUS_RUNTIME_SESSION_PURPOSE",
  "CallerKind",
  "parse_recorded_caller_kind",
  "AuthManager",
  "GatewaySession",
  "RELAY_SESSION_NOT_ADMITTED",
  "SessionKind",
  "SessionStore",
  "bind_session_capability_selections",
  "session_owner_user_id",
]
