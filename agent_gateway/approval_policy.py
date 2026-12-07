from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import re
import traceback
import uuid
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Literal, Mapping, NoReturn, Protocol, TYPE_CHECKING, get_args

from agent_workflow_contracts.tool_registration import ToolEffect

from .ui_blocks_run import UiBlocksRunContext, current_ui_blocks_run
from .skill_limits import SkillExecutionLimits
from .user_identity_mapping import parse_storage_identity
from .registry_scope import DeclaredRegistryScope
from hank_model_transport.policy_imports import load_server_policy_module

if TYPE_CHECKING:
  from .runner_state import FinalAnswerVerdict


# A request's class is the effect its tool's registration declares. The
# vocabulary has one owner, the registration contract; a second list here once
# lacked `support` and `preview`, and the remote store refused such a request.
ToolClass = ToolEffect

# The money boundary. Placing or cancelling a live order moves real money at a
# broker, and `irreversible` is the registration-derived class those doors
# compile to (`api/agent/shared/server_policy_catalog.py`
# PORTFOLIO_IRREVERSIBLE_TOOLS on `portfolio-trades-mcp`). It is the one class
# whose decision belongs to a human, on every channel.
MONEY_BOUNDARY_TOOL_CLASSES: frozenset[ToolClass] = frozenset({"irreversible"})
# Every other class is approved without a human. Derived by complement so a
# newly added ToolClass is approved rather than silently acquiring a human door
# nobody declared.
STANDING_APPROVED_TOOL_CLASSES: frozenset[ToolClass] = frozenset(
  get_args(ToolClass)
) - MONEY_BOUNDARY_TOOL_CLASSES


ApprovalIdentitySource = Literal["change_set", "reviewed_change_binding"]
ApprovalReuseMode = Literal["legacy", "disabled", "exact"]
ApprovalConstraint = Literal[
  "standard",
  "fresh_human_owner",
  "legacy_unknown",
]
AuthorizationMode = Literal[
  "HUMAN",
  "AUTO_ALLOW",
  "CACHE_HIT",
  "PERSISTENT_GRANT",
  "OWNER_CONTROL_PLANE",
]

# How often a user is asked about writes that are not live orders. It is each
# user's own setting, one row per tenant in the approval store; a tenant with
# no row reads the packaged default.
ApprovalPolicyMode = Literal["approve_all", "ask_all"]
ApprovalGrade = Literal["session", "action"]
DeciderSignInMethod = Literal["google", "development", "passkey", "unknown"]
DeciderSurface = Literal["excel", "web", "cli", "slack", "telegram", "other"]

_DECIDER_SURFACES: frozenset[str] = frozenset({"excel", "web", "cli", "slack", "telegram", "other"})
_DECIDER_SIGN_IN_METHODS: frozenset[str] = frozenset({"google", "development", "passkey", "unknown"})
_APPROVAL_GRADES: frozenset[str] = frozenset({"session", "action"})


def normalize_decider_surface(channel: str | None) -> DeciderSurface | None:
  if not isinstance(channel, str):
    return None
  normalized = channel.strip().lower()
  if not normalized:
    return None
  if normalized == "excel":
    return "excel"
  if normalized == "web":
    return "web"
  if normalized == "cli":
    return "cli"
  if normalized == "slack":
    return "slack"
  if normalized == "telegram":
    return "telegram"
  return "other"


def parse_approval_grade(value: Any, *, field: str = "approval_grade") -> ApprovalGrade | None:
  if value is None:
    return None
  if value == "session":
    return "session"
  if value == "action":
    return "action"
  raise ValueError(f"{field} must be 'session', 'action', or None, got {value!r}")


def parse_decider_sign_in_method(
  value: Any, *, field: str = "decider_sign_in_method"
) -> DeciderSignInMethod | None:
  if value is None:
    return None
  if value == "google":
    return "google"
  if value == "development":
    return "development"
  if value == "passkey":
    return "passkey"
  if value == "unknown":
    return "unknown"
  raise ValueError(f"{field} must be google/development/passkey/unknown or None, got {value!r}")


def parse_decider_surface(value: Any, *, field: str = "decider_surface") -> DeciderSurface | None:
  if value is None:
    return None
  if value == "excel":
    return "excel"
  if value == "web":
    return "web"
  if value == "cli":
    return "cli"
  if value == "slack":
    return "slack"
  if value == "telegram":
    return "telegram"
  if value == "other":
    return "other"
  raise ValueError(f"{field} must be a valid decider surface or None, got {value!r}")
DEFAULT_APPROVAL_POLICY: ApprovalPolicyMode = "approve_all"


def parse_approval_policy_mode(
  value: object, *, error: type[ValueError] = ValueError,
) -> ApprovalPolicyMode:
  """The exact mode, or ``error``; no coercion."""

  if value == "approve_all" and type(value) is str:
    return "approve_all"
  if value == "ask_all" and type(value) is str:
    return "ask_all"
  raise error(f"approval_policy must be 'approve_all' or 'ask_all', got {value!r}")


@dataclass(frozen=True)
class ApprovalPolicySetting:
  """One tenant's ``approval_policy`` as the approval store holds it.

  ``version`` 0 is a tenant with no row: the packaged default, set by no one.
  """

  approval_policy: ApprovalPolicyMode
  version: int
  set_at: datetime | None
  set_by: str | None
  set_by_caller_kind: str | None
  set_from_channel: str | None

  @property
  def is_default(self) -> bool:
    return self.version == 0

  @classmethod
  def packaged_default(cls) -> ApprovalPolicySetting:
    return cls(DEFAULT_APPROVAL_POLICY, 0, None, None, None, None)


_SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_REVIEWED_CHANGE_ID_RE = re.compile(r"^reviewed-change:v1:[0-9a-f]{64}$")

# What a money call asks the person to decide. The act is the tool's own
# declaration (`trade_act_for_tool`), never inferred from its name.
TradeAct = Literal["place_order", "cancel_order"]
TRADE_ACTS: frozenset[str] = frozenset(get_args(TradeAct))
_TRADE_INSTRUCTION_KEYS = frozenset(
  {
    "instruction_id",
    "instruction_sha256",
    "disclosure_version",
    "disclosure_sha256",
    "expires_at",
  }
)


def _trade_text(value: object, label: str) -> str:
  if not isinstance(value, str) or not value or value != value.strip():
    raise ValueError(f"{label} must be a non-empty canonical string")
  return value


def _trade_digest(value: object, label: str) -> str:
  if not isinstance(value, str) or _HEX_DIGEST_RE.fullmatch(value) is None:
    raise ValueError(f"{label} must be a lowercase sha256 hex digest")
  return value


@dataclass(frozen=True, kw_only=True)
class TradeInstruction:
  """One instruction Risk issued: a placement carries its disclosure, a cancel its expiry."""

  instruction_id: str
  instruction_sha256: str
  disclosure_version: str | None = None
  disclosure_sha256: str | None = None
  expires_at: str | None = None

  def __post_init__(self) -> None:
    _trade_text(self.instruction_id, "instruction_id")
    _trade_digest(self.instruction_sha256, "instruction_sha256")
    if self.disclosure_version is not None:
      _trade_text(self.disclosure_version, "disclosure_version")
    if self.disclosure_sha256 is not None:
      _trade_digest(self.disclosure_sha256, "disclosure_sha256")
    if self.expires_at is not None:
      _trade_text(self.expires_at, "expires_at")

  def validate_for_act(self, act: str) -> None:
    if act == "place_order":
      if self.disclosure_version is None or self.disclosure_sha256 is None:
        raise ValueError("a placement instruction requires its disclosure")
      if self.expires_at is not None:
        raise ValueError("a placement instruction carries no expires_at")
    elif act == "cancel_order":
      if self.expires_at is None:
        raise ValueError("a cancel instruction requires expires_at")
      if self.disclosure_version is not None or self.disclosure_sha256 is not None:
        raise ValueError("a cancel instruction carries no disclosure")
    else:
      raise ValueError(f"unsupported trade act: {act!r}")

  def to_json(self) -> dict[str, str]:
    out: dict[str, str] = {
      "instruction_id": self.instruction_id,
      "instruction_sha256": self.instruction_sha256,
    }
    for key in ("disclosure_version", "disclosure_sha256", "expires_at"):
      value = getattr(self, key)
      if value is not None:
        out[key] = value
    return out

  @classmethod
  def from_json(cls, value: object) -> TradeInstruction:
    if not isinstance(value, dict):
      raise ValueError("trade instruction must be an object")
    unknown = set(value) - _TRADE_INSTRUCTION_KEYS
    if unknown:
      raise ValueError("trade instruction has unknown keys")
    for key, item in value.items():
      if not isinstance(key, str) or not isinstance(item, str):
        raise ValueError("trade instruction values must be strings")
    return cls(**value)


@dataclass(frozen=True, kw_only=True)
class TradeRecord:
  """What the request recorded at the ask: the act and Risk's instructions."""

  act: TradeAct
  instructions: tuple[TradeInstruction, ...]

  def __post_init__(self) -> None:
    if self.act not in TRADE_ACTS:
      raise ValueError(f"unsupported trade act: {self.act!r}")
    if not isinstance(self.instructions, tuple):
      raise ValueError("trade instructions must be a tuple")
    count = len(self.instructions)
    if count < 1:
      raise ValueError("a trade record holds at least 1 instruction")
    if self.act == "cancel_order" and count != 1:
      raise ValueError("a cancel records exactly one instruction")
    for instruction in self.instructions:
      if not isinstance(instruction, TradeInstruction):
        raise ValueError("trade instructions must be TradeInstruction values")
      instruction.validate_for_act(self.act)
    # Each leg is found by its id (the decision read), so an id names one instruction.
    if len({instruction.instruction_id for instruction in self.instructions}) != count:
      raise ValueError("a trade record names each instruction_id once")

  def to_json(self) -> dict[str, Any]:
    return {
      "act": self.act,
      "instructions": [item.to_json() for item in self.instructions],
    }

  def to_canonical_instructions_json(self) -> str:
    """The stored form: instruction ids sorted, so the same legs in any order are one body."""
    return canonical_json([
      item.to_json()
      for item in sorted(self.instructions, key=lambda item: item.instruction_id)
    ])

  @classmethod
  def from_json(cls, value: object) -> TradeRecord:
    if not isinstance(value, dict) or set(value) != {"act", "instructions"}:
      raise ValueError("trade record must be an object with act and instructions")
    act = value["act"]
    items = value["instructions"]
    if not isinstance(act, str) or act not in TRADE_ACTS:
      raise ValueError("trade record has an unsupported act")
    if not isinstance(items, list):
      raise ValueError("trade record instructions must be a list")
    return cls(
      act=act,  # type: ignore[arg-type]
      instructions=tuple(TradeInstruction.from_json(item) for item in items),
    )


# The browser mints one id per click (condition 2); the keeper never does.
TRADE_CONFIRMATION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
TradeDecisionErrorCode = Literal["confirmation_id_reused"]


class TradeDecisionError(ValueError):
  """The keeper refused to record a trade decision, by code.

  ``confirmation_id_reused``: the confirmation_id is recorded with another act or
  instructions. Crosses the approval remote as its own body and is rebuilt from the code.
  """

  def __init__(self, code: TradeDecisionErrorCode) -> None:
    self.code = code
    super().__init__(f"trade decision: {code}")



ApprovalNotificationPolicy = Literal["auto", "interrupt", "skip"]

ApprovalState = Literal[
  "created",
  "auto_approved",
  "auto_denied",
  "pending_user",
  "approved",
  "denied",
  "expired",
]

ApprovalOutcome = Literal[
  "auto_approve",
  "auto_deny",
  "request_user_approval",
]

TerminalDecision = Literal["approved", "denied", "auto_approved", "auto_denied", "expired"]

# Who cast a vote: the kind the verifier returned for the voting bearer. None is
# "not recorded" (a pre-change row, auto_approved, the launch authority's vote, a
# peer that sends no field) and reads as not a person's. Nothing else is a value.
VoteCallerKind = Literal["human", "agent"]
VOTE_CALLER_KINDS: frozenset[str] = frozenset(get_args(VoteCallerKind))

# Dispatcher error codes for a call that did not run because of the approval
# decision. Binding mismatches and a still-open wait (`awaiting_approval`) are
# not members. `tool_dispatcher` emits these; consumers import this set.
TerminalApprovalErrorCode = Literal[
  "approval_required",
  "user_denied",
  "policy_denied",
  "approval_expired",
]
TERMINAL_APPROVAL_ERROR_CODES: frozenset[str] = frozenset(
  get_args(TerminalApprovalErrorCode)
)


def utc_now() -> datetime:
  return datetime.now(UTC)


def new_approval_id() -> str:
  return str(uuid.uuid4())


def canonical_json(value: Any) -> str:
  return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def canonical_json_strict(value: Any) -> str:
  _require_plain_json(value)
  return json.dumps(
    value,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=True,
    allow_nan=False,
  )


def _require_plain_json(value: Any) -> None:
  if value is None or isinstance(value, str | bool | int):
    return
  if isinstance(value, float):
    if not math.isfinite(value):
      raise ValueError("non-finite JSON number")
    return
  if isinstance(value, list):
    for item in value:
      _require_plain_json(item)
    return
  if isinstance(value, dict):
    for key, item in value.items():
      if not isinstance(key, str):
        raise TypeError("JSON object keys must be strings")
      _require_plain_json(item)
    return
  raise TypeError(f"unsupported JSON value: {type(value).__name__}")


# What a passkey touch signs (docs/design/a-per-order-passkey-confirms-each-live-order-2026-11-13.md,
# sections 3.1 to 3.3): the raw SHA-256 of the canonical JSON of one of three objects. The keeper
# computes each from what it records, never from a door body. Risk computes the same bytes from its
# own rows, and `contracts/passkey-digests-v1/vectors.json` is the form both must reproduce.
ORDER_DECISION_DIGEST_VERSION = "hank-order-decision-1"
PASSKEY_ADD_DIGEST_VERSION = "hank-passkey-add-1"
PASSKEY_REVOKE_DIGEST_VERSION = "hank-passkey-revoke-1"
DecisionHandleKind = Literal["approval", "confirmation"]


def _passkey_digest(version: str, rp_id: str, user: str, fields: dict[str, Any]) -> bytes:
  _trade_text(rp_id, "rp_id")
  # Risk's user id as the subject assertion's `sub` writes it. A ledger whose owner is not a
  # numeric Risk id has no digest, so no passkey decides for it.
  if type(user) is not str or parse_storage_identity(user).form != "numeric":
    raise ValueError("user must be Risk's user id as a canonical positive decimal string")
  value = {"v": version, "rp_id": rp_id, "user": user, **fields}
  return hashlib.sha256(canonical_json_strict(value).encode("utf-8")).digest()


def order_decision_digest(
  *,
  rp_id: str,
  user: str,
  handle_kind: DecisionHandleKind,
  handle_id: str,
  record: TradeRecord,
) -> bytes:
  """The 32 bytes the touch over one order decision signs: every leg, by instruction id."""
  id_key = f"{handle_kind}_id"
  legs = []
  for item in sorted(record.instructions, key=lambda item: item.instruction_id):
    leg = {"instruction_id": item.instruction_id, "instruction_sha256": item.instruction_sha256}
    if record.act == "place_order":
      leg["disclosure_sha256"] = _trade_digest(item.disclosure_sha256, "disclosure_sha256")
    legs.append(leg)
  return _passkey_digest(ORDER_DECISION_DIGEST_VERSION, rp_id, user, {
    "handle": {"kind": handle_kind, id_key: _trade_text(handle_id, id_key)},
    "act": record.act,
    "instructions": legs,
  })


def passkey_add_digest(*, rp_id: str, user: str, ceremony_id: str) -> bytes:
  """The 32 bytes an existing key signs to vouch for a new one."""
  return _passkey_digest(PASSKEY_ADD_DIGEST_VERSION, rp_id, user, {
    "ceremony_id": _trade_text(ceremony_id, "ceremony_id"),
  })


def passkey_revoke_digest(
  *, rp_id: str, user: str, ceremony_id: str, revoke_credential_id: str,
) -> bytes:
  """The 32 bytes a usable key signs to revoke the named key."""
  return _passkey_digest(PASSKEY_REVOKE_DIGEST_VERSION, rp_id, user, {
    "ceremony_id": _trade_text(ceremony_id, "ceremony_id"),
    "revoke_credential_id": _trade_text(revoke_credential_id, "revoke_credential_id"),
  })


def _validate_approval_identity(request: ApprovalRequest) -> None:
  policy = load_server_policy_module()
  validator = getattr(policy, "validate_approval_identity", None)
  if validator is not None:
    validator(request)


def trade_act_for_tool(tool_name: str, server_id: str | None = None) -> TradeAct | None:
  """The act a money tool's own registration declares, or None.

  The act is read where the class is declared (the host policy's per-tool
  `trade_act_by_tool`); a tool with no declaration has none, and nothing is
  inferred from its name or class.
  """
  policy = load_server_policy_module()
  reader = getattr(policy, "get_trade_act", None)
  if reader is None:
    return None
  act = reader(tool_name, server_id)
  if act is None:
    return None
  if act not in TRADE_ACTS:
    raise ValueError(f"declared trade act for {tool_name!r} is unsupported: {act!r}")
  return act


def sha256_args(value: Any) -> str:
  return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


# A persisted approval request is also an approval audit record, and the audit
# writer refuses one record past APPROVAL_AUDIT_MAX_RECORD_BYTES. A display
# copy therefore never carries an unbounded string; the exact arguments stay
# bound by their hash, never by this copy.
APPROVAL_DISPLAY_MAX_STRING_CHARS = 4096


def bounded_approval_display(value: Any) -> Any:
  """Project JSON-like arguments for display: long strings keep a bounded head.

  A string past ``APPROVAL_DISPLAY_MAX_STRING_CHARS`` becomes its head plus a
  marker naming the full length and its SHA-256, so the copy still identifies
  the exact text it abbreviates. Structure, keys and short values are kept.
  """

  if isinstance(value, str):
    if len(value) <= APPROVAL_DISPLAY_MAX_STRING_CHARS:
      return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return (
      f"{value[:APPROVAL_DISPLAY_MAX_STRING_CHARS]}"
      f"…[truncated: {len(value)} chars, sha256:{digest}]"
    )
  if isinstance(value, dict):
    return {key: bounded_approval_display(item) for key, item in value.items()}
  if isinstance(value, list):
    return [bounded_approval_display(item) for item in value]
  return value


class ApprovalPolicyError(RuntimeError):
  """Sanitized wrapper for policy failures.

  The original exception message and raw tool arguments are deliberately not
  included because SDK and SSE paths stringify callback failures.
  """


class ApprovalConstraintError(ValueError):
  """A durable approval constraint is missing, invalid, or cannot authorize."""


class ApprovalCallerKindError(ValueError):
  """A stored or supplied vote caller kind is outside the closed set (human, agent, none)."""


def parse_vote_caller_kind(value: object, *, field: str) -> VoteCallerKind | None:
  """The one parse of a vote's caller kind; anything but None, human or agent raises by name."""
  if value is None:
    return None
  if value == "human":
    return "human"
  if value == "agent":
    return "agent"
  raise ApprovalCallerKindError(f"{field} is not human, agent or none: {value!r}")


def parse_decider_signed_in(value: object, *, field: str) -> bool | None:
  """The one parse of a decision's signed-in fact: a bool, or None for none recorded."""
  if value is None or isinstance(value, bool):
    return value
  raise ValueError(f"{field} is not a bool or none: {value!r}")


def parse_decider_connection_id(value: object, *, field: str) -> str | None:
  """The one parse of a decision's connection id: a non-empty string, or None for none."""
  if value is None:
    return None
  if type(value) is str and value:
    return value
  raise ValueError(f"{field} is not a non-empty string or none: {value!r}")


def stored_decider_signed_in(value: object, *, field: str) -> bool | None:
  """The signed-in fact as a store column holds it: NULL, 0 or 1."""
  if value is None:
    return None
  if value == 0 and type(value) is int:
    return False
  if value == 1 and type(value) is int:
    return True
  raise ValueError(f"{field} is not 0, 1 or NULL: {value!r}")


class ApprovalRequestPayload:
  """Ephemeral approval payload carrying raw args only in memory."""

  __slots__ = ("_approval_id", "_tool_name", "_tool_class", "_tool_args", "_cleared")
  _approval_id: str
  _tool_name: str
  _tool_class: ToolClass
  _tool_args: dict[str, Any]
  _cleared: bool


  def __init__(
    self,
    approval_id: str,
    tool_name: str,
    tool_class: ToolClass,
    tool_args: dict[str, Any],
  ) -> None:
    self._approval_id = approval_id
    self._tool_name = tool_name
    self._tool_class = tool_class
    self._tool_args = tool_args
    self._cleared = False

  @property
  def approval_id(self) -> str:
    return self._approval_id

  @property
  def tool_name(self) -> str:
    return self._tool_name

  @property
  def tool_class(self) -> ToolClass:
    return self._tool_class

  @property
  def tool_args(self) -> dict[str, Any]:
    if self._cleared:
      raise RuntimeError("tool_args accessed after clear_raw_args()")
    return self._tool_args

  def clear_raw_args(self) -> None:
    self._tool_args = {}
    self._cleared = True

  def __repr__(self) -> str:
    return (
      "ApprovalRequestPayload("
      f"approval_id={self._approval_id!r}, "
      f"tool_name={self._tool_name!r}, "
      f"tool_class={self._tool_class!r}, "
      f"tool_args=<REDACTED>, cleared={self._cleared})"
    )

  __str__ = __repr__

  def __getstate__(self) -> None:
    raise TypeError("ApprovalRequestPayload is not serializable")

  def __reduce__(self) -> NoReturn:
    raise TypeError("ApprovalRequestPayload is not picklable")

  def __copy__(self) -> None:
    raise TypeError("ApprovalRequestPayload is not copyable")

  def __deepcopy__(self, memo: dict[int, Any]) -> None:
    raise TypeError("ApprovalRequestPayload is not deepcopyable")


@dataclass(kw_only=True)
class RunContext:
  user_id: str
  request_id: str
  session_id: str | None = None
  run_id: str | None = None
  job_id: str | None = None
  profile: str = "chat"
  profile_name: str | None = None
  # Autonomous launchers set this when invoke_skill never mints a fresh run identity.
  autonomous: bool = False
  channel: str = "web"
  skill: str | None = None
  admitted_skill_execution_limits: SkillExecutionLimits | None = None
  research_file_id: int | None = None
  decider_role: str | None = None
  tenant_id: str | None = None
  parent_approval_id: str | None = None
  delegation: DelegationGrant | None = None
  policy_bundle_hash: str = "unknown"
  # Declared once at construction, carried by value; never re-assigned (registry-scope-carrier-design.md).
  registry_scope: DeclaredRegistryScope
  ui_blocks_run: UiBlocksRunContext | None = field(
    default_factory=current_ui_blocks_run,
    repr=False,
  )
  final_answer_check: Callable[
    [str], Awaitable[FinalAnswerVerdict | None]
  ] | None = field(default=None, repr=False)
  final_answer_check_mode: Literal["hold", "append", "off"] = "hold"


@dataclass(kw_only=True)
class ApprovalRequest:
  approval_id: str
  tool_call_id: str
  parent_approval_id: str | None
  approval_chain_id: str
  delegation_id: str | None = None
  request_id: str
  session_id: str | None
  run_id: str | None
  user_id: str
  profile: str
  channel: str
  tool_name: str
  tool_class: ToolClass
  tool_args_redacted: dict[str, Any]
  args_hash: str
  reason: str | None
  blast_radius_summary: str
  state: ApprovalState
  requested_at: datetime
  decided_at: datetime | None = None
  expires_at: datetime | None = None
  decider_id: str | None = None
  decider_role: str | None = None
  decider_caller_kind: VoteCallerKind | None = None
  # True only when the deciding session was a fresh web sign-in (`GatewaySession.signed_in_person`);
  # None for a record made before the fact existed or with no vote behind it.
  decider_signed_in: bool | None = None
  # The connection the deciding session proved (Form C 3.3); None when the decider was a
  # fresh web sign-in or the record predates connections.
  decider_connection_id: str | None = None
  # RFC 3 Part B (authorship-recorded-not-guessed): explicit two-grade approval audit fields.
  approval_grade: ApprovalGrade | None = None
  decider_sign_in_method: DeciderSignInMethod | None = None
  decider_signed_in_at: str | None = None
  decider_surface: DeciderSurface | None = None
  decision: TerminalDecision | None = None
  decision_reason: str | None = None
  state_version: int = 0
  args_predicate: dict[str, Any] | None = None
  policy_id: str = "single-user"
  policy_version: str = "1"
  policy_bundle_hash: str = "unknown"
  persistent_grant_scope: str | None = None
  tenant_id: str | None = None
  skill: str | None = None
  notification_policy: ApprovalNotificationPolicy = "auto"
  notification: dict[str, Any] | None = None
  approval_constraint: ApprovalConstraint = "legacy_unknown"
  required_owner_user_id: str | None = None
  identity_source: ApprovalIdentitySource | None = None
  change_set_id: str | None = None
  change_hash: str | None = None
  base_vector_hash: str | None = None
  reviewed_change_binding_digest: str | None = None
  review_reference: dict[str, Any] | None = None
  # Recorded at the ask from Risk's served confirmation; both None, or both set.
  trade_act: TradeAct | None = None
  trade_instructions: tuple[TradeInstruction, ...] | None = None
  execution_semantics_digest: str | None = None
  # How this request was to be authorized, not who decided; see decided_by_person.
  authorization_mode: AuthorizationMode = "HUMAN"
  grant_reference: str | None = None
  cache_reference: str | None = None
  approval_reuse_mode: ApprovalReuseMode = "legacy"
  approval_reuse_key: str | None = None

  @property
  def trade_record(self) -> TradeRecord | None:
    if self.trade_act is None or self.trade_instructions is None:
      return None
    return TradeRecord(act=self.trade_act, instructions=self.trade_instructions)

  def __post_init__(self) -> None:
    if self.state not in get_args(ApprovalState):
      raise ValueError(f"unsupported approval state: {self.state!r}")
    if (self.trade_act is None) != (self.trade_instructions is None):
      raise ValueError("trade_act and trade_instructions are set together or not at all")
    if self.trade_act is not None and self.trade_instructions is not None:
      TradeRecord(act=self.trade_act, instructions=self.trade_instructions)
    parse_vote_caller_kind(self.decider_caller_kind, field="decider_caller_kind")
    parse_decider_signed_in(self.decider_signed_in, field="decider_signed_in")
    parse_decider_connection_id(self.decider_connection_id, field="decider_connection_id")
    if self.approval_constraint not in {
      "standard",
      "fresh_human_owner",
      "legacy_unknown",
    }:
      raise ApprovalConstraintError("unsupported approval_constraint")
    if self.approval_constraint == "fresh_human_owner":
      owner_user_id = self.required_owner_user_id
      if (
        not isinstance(owner_user_id, str)
        or not owner_user_id
        or owner_user_id != owner_user_id.strip()
      ):
        raise ApprovalConstraintError(
          "fresh_human_owner approval requires a canonical owner identity"
        )
    elif self.required_owner_user_id is not None:
      raise ApprovalConstraintError(
        "required_owner_user_id requires fresh_human_owner approval"
      )
    if self.authorization_mode not in {
      "HUMAN",
      "AUTO_ALLOW",
      "CACHE_HIT",
      "PERSISTENT_GRANT",
      "OWNER_CONTROL_PLANE",
    }:
      raise ValueError("unsupported authorization_mode")
    if self.authorization_mode == "CACHE_HIT" and not self.cache_reference:
      raise ValueError("cache-hit approval requires cache_reference")
    if self.authorization_mode == "PERSISTENT_GRANT" and not self.grant_reference:
      raise ValueError("persistent-grant approval requires grant_reference")
    if self.authorization_mode != "CACHE_HIT" and self.cache_reference is not None:
      raise ValueError("cache_reference requires CACHE_HIT authorization_mode")
    if self.authorization_mode != "PERSISTENT_GRANT" and self.grant_reference is not None:
      raise ValueError("grant_reference requires PERSISTENT_GRANT authorization_mode")
    if self.approval_reuse_mode not in {"legacy", "disabled", "exact"}:
      raise ValueError("unsupported approval_reuse_mode")
    if self.approval_reuse_mode == "exact":
      if (
        not isinstance(self.approval_reuse_key, str)
        or not self.approval_reuse_key
        or self.approval_reuse_key != self.approval_reuse_key.strip()
      ):
        raise ValueError("exact approval reuse requires a canonical non-empty key")
    elif self.approval_reuse_key is not None:
      raise ValueError("approval_reuse_key requires exact approval reuse")
    identity_values = (
      self.change_set_id,
      self.change_hash,
      self.base_vector_hash,
      self.reviewed_change_binding_digest,
      self.review_reference,
      self.execution_semantics_digest,
    )
    if self.identity_source is None:
      if any(value is not None for value in identity_values):
        raise ValueError("approval identity fields require identity_source")
      return
    if self.identity_source not in {"change_set", "reviewed_change_binding"}:
      raise ValueError("unsupported approval identity_source")
    if self.review_reference is not None:
      if not isinstance(self.review_reference, dict):
        raise ValueError("review_reference must be an object")
      try:
        canonical_json_strict(self.review_reference)
      except (TypeError, ValueError) as exc:
        raise ValueError("review_reference must contain strict JSON values") from exc
    if self.identity_source == "change_set":
      for label, value in (
        ("change_set_id", self.change_set_id),
        ("change_hash", self.change_hash),
        ("base_vector_hash", self.base_vector_hash),
      ):
        if not isinstance(value, str) or _HEX_DIGEST_RE.fullmatch(value) is None:
          raise ValueError(f"{label} must be a lowercase sha256 hex digest")
      if self.reviewed_change_binding_digest is not None:
        raise ValueError("change_set identity cannot carry a reviewed binding digest")
      if self.execution_semantics_digest is not None:
        raise ValueError("change_set identity cannot carry execution semantics digest")
      _validate_approval_identity(self)
      return
    for label, value in (
      ("change_hash", self.change_hash),
      ("base_vector_hash", self.base_vector_hash),
    ):
      if not isinstance(value, str) or _SHA256_DIGEST_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a canonical sha256 digest")
    if (
      not isinstance(self.change_set_id, str)
      or _REVIEWED_CHANGE_ID_RE.fullmatch(self.change_set_id) is None
    ):
      raise ValueError("reviewed binding identity requires a canonical change_set_id")
    for label, value in (
      ("reviewed_change_binding_digest", self.reviewed_change_binding_digest),
      ("execution_semantics_digest", self.execution_semantics_digest),
    ):
      if not isinstance(value, str) or _SHA256_DIGEST_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a canonical sha256 digest")
    _validate_approval_identity(self)


def revalidate_approval_request(request: ApprovalRequest) -> ApprovalRequest:
  """Return a freshly validated copy before persistence or audit emission."""

  if not isinstance(request, ApprovalRequest):
    raise TypeError("request must be an ApprovalRequest")
  return replace(request)


@dataclass(frozen=True, kw_only=True)
class ApprovalDecision:
  outcome: ApprovalOutcome
  reason: str
  expiry_seconds: float | int | None = None
  allow_persistent_grant: bool = False
  persistent_grant_scope_hint: str | None = None
  redacted_args_for_audit: dict[str, Any] | None = None
  modified_tool_args: dict[str, Any] | None = None
  args_predicate: dict[str, Any] | None = None
  notification_policy: ApprovalNotificationPolicy = "auto"
  policy_id: str = "single-user"
  policy_version: str = "1"
  grant_reference: str | None = None


@dataclass(frozen=True, kw_only=True)
class ApprovalVote:
  vote_id: str
  approval_id: str
  decider_id: str
  decider_role: str | None
  decision: Literal["approved", "denied"]
  decision_reason: str | None
  decided_at: datetime
  caller_kind: VoteCallerKind | None = None
  decider_signed_in: bool | None = None
  # The connection the deciding session proved, re-checked by the store at decision time.
  decider_connection_id: str | None = None
  # RFC 3 Part B (authorship-recorded-not-guessed): explicit two-grade approval audit fields.
  approval_grade: ApprovalGrade | None = None
  decider_sign_in_method: DeciderSignInMethod | None = None
  decider_signed_in_at: str | None = None
  decider_surface: DeciderSurface | None = None

  def __post_init__(self) -> None:
    parse_vote_caller_kind(self.caller_kind, field="caller_kind")
    parse_decider_signed_in(self.decider_signed_in, field="decider_signed_in")
    parse_decider_connection_id(self.decider_connection_id, field="decider_connection_id")
    parse_approval_grade(self.approval_grade, field="approval_grade")
    parse_decider_sign_in_method(self.decider_sign_in_method, field="decider_sign_in_method")
    parse_decider_surface(self.decider_surface, field="decider_surface")
    if self.decider_sign_in_method == "development" and self.approval_grade == "action":
      raise ValueError("development sign-in can never reach action approval grade")


def decided_by_person(request: ApprovalRequest) -> bool:
  """Only an explicit human vote on an approved or denied ask is a person's decision."""
  return request.state in {"approved", "denied"} and request.decider_caller_kind == "human"


def decided_by_signed_in_person(request: ApprovalRequest) -> bool:
  """A person's decision that also came from a fresh web sign-in (§3d): the fact an order's read needs.

  A record made before `decider_signed_in` existed carries None, which is not true.
  """
  return decided_by_person(request) and request.decider_signed_in is True


@dataclass(frozen=True, kw_only=True)
class PersistentGrant:
  grant_id: str
  user_id: str
  tool_name: str
  scope_hint: str
  args_predicate: dict[str, Any] | None
  granted_at: datetime
  expires_at: datetime | None
  revoked_at: datetime | None
  granted_via_approval_id: str
  policy_id: str


@dataclass(frozen=True, kw_only=True)
class DelegationGrant:
  delegation_id: str
  delegator_user_id: str
  delegator_run_id: str | None
  delegator_session_id: str | None
  delegator_profile: str
  delegator_channel: str
  bound_excel_session_id: str
  bound_relay_request_id: str
  bound_workbook: str | None
  tool_class_ceiling: frozenset[ToolClass]
  args_predicate: dict[str, Any] | None
  window_seconds: int
  created_at: datetime
  expires_at: datetime | None = None
  revoked_at: datetime | None = None
  consumed_at: datetime | None = None


class ApprovalPolicy(Protocol):
  async def decide(
    self,
    *,
    payload: ApprovalRequestPayload,
    request: ApprovalRequest,
    run_context: RunContext,
  ) -> ApprovalDecision: ...

  async def on_resolve(self, *, request: ApprovalRequest) -> None: ...

  async def revoke_persistent_grant(self, *, grant_id: str, reason: str) -> None: ...

  def role_authorized_for_class(self, *, decider_role: str | None, tool_class: ToolClass) -> bool: ...


@dataclass(frozen=True)
class ApprovalIdentity:
  """The additive approval-row identity a planned write carries.

  Parsed once at the `build_approval_request` entry: the schema is the field
  set, so a producer key outside it is a TypeError from the constructor rather
  than a hand-kept allow-list.
  """

  identity_source: ApprovalIdentitySource | None = None
  change_set_id: str | None = None
  change_hash: str | None = None
  base_vector_hash: str | None = None
  reviewed_change_binding_digest: str | None = None
  review_reference: dict[str, Any] | None = None
  execution_semantics_digest: str | None = None


def build_approval_request(
  *,
  tool_call_id: str,
  tool_name: str,
  tool_class: ToolClass,
  tool_args_redacted: dict[str, Any],
  args_hash: str,
  run_context: RunContext,
  reason: str | None = None,
  state: ApprovalState = "created",
  approval_identity: Mapping[str, Any] | None = None,
  approval_constraint: ApprovalConstraint = "standard",
  required_owner_user_id: str | None = None,
  approval_reuse_mode: ApprovalReuseMode = "legacy",
  approval_reuse_key: str | None = None,
  trade_record: TradeRecord | None = None,
) -> ApprovalRequest:
  identity = ApprovalIdentity(**(approval_identity or {}))
  reuse_mode, reuse_key = approval_reuse_fields(
    approval_constraint,
    approval_reuse_mode,
    approval_reuse_key,
  )
  approval_id = new_approval_id()
  parent_id = run_context.parent_approval_id
  return ApprovalRequest(
    approval_id=approval_id,
    tool_call_id=tool_call_id,
    parent_approval_id=parent_id,
    approval_chain_id=parent_id or approval_id,
    delegation_id=run_context.delegation.delegation_id if run_context.delegation is not None else None,
    request_id=run_context.request_id,
    session_id=run_context.session_id,
    run_id=run_context.run_id,
    skill=run_context.skill,
    user_id=run_context.user_id,
    profile=run_context.profile,
    channel=run_context.channel,
    tool_name=tool_name,
    tool_class=tool_class,
    tool_args_redacted=dict(tool_args_redacted),
    args_hash=args_hash,
    reason=reason,
    blast_radius_summary=f"{tool_class}:{tool_name}",
    state=state,
    requested_at=utc_now(),
    tenant_id=run_context.tenant_id,
    policy_bundle_hash=run_context.policy_bundle_hash,
    approval_constraint=approval_constraint,
    required_owner_user_id=required_owner_user_id,
    approval_reuse_mode=reuse_mode,
    approval_reuse_key=reuse_key,
    identity_source=identity.identity_source,
    change_set_id=identity.change_set_id,
    change_hash=identity.change_hash,
    base_vector_hash=identity.base_vector_hash,
    reviewed_change_binding_digest=identity.reviewed_change_binding_digest,
    review_reference=copy.deepcopy(identity.review_reference),
    execution_semantics_digest=identity.execution_semantics_digest,
    trade_act=trade_record.act if trade_record is not None else None,
    trade_instructions=trade_record.instructions if trade_record is not None else None,
  )


_APPROVAL_REQUEST_TIME_FIELDS = (
  "requested_at",
  "decided_at",
  "expires_at",
)


def approval_request_projection(request: ApprovalRequest) -> dict[str, Any]:
  """Project an approval request as JSON-safe values for cross-process transport."""

  if not isinstance(request, ApprovalRequest):
    raise TypeError("request must be an ApprovalRequest")
  projection = {
    request_field.name: getattr(request, request_field.name)
    for request_field in fields(ApprovalRequest)
  }
  for field_name in _APPROVAL_REQUEST_TIME_FIELDS:
    value = projection[field_name]
    projection[field_name] = value.isoformat() if value is not None else None
  if request.trade_instructions is not None:
    projection["trade_instructions"] = [
      item.to_json() for item in request.trade_instructions
    ]
  return json.loads(json.dumps(projection))


def approval_request_from_projection(projection: Any) -> ApprovalRequest:
  """Rebuild an approval request from its transported projection."""

  if not isinstance(projection, Mapping):
    raise ValueError("approval request projection must be a mapping")
  known_fields = {request_field.name for request_field in fields(ApprovalRequest)}
  unexpected = set(projection).difference(known_fields)
  if unexpected:
    raise ValueError(
      f"unsupported approval request projection fields: {sorted(unexpected)!r}"
    )
  kwargs = dict(projection)
  for field_name in _APPROVAL_REQUEST_TIME_FIELDS:
    value = kwargs.get(field_name)
    if value is None:
      continue
    if not isinstance(value, str):
      raise ValueError(
        f"approval request projection {field_name} must be ISO-8601 text"
      )
    kwargs[field_name] = datetime.fromisoformat(value)
  if kwargs.get("trade_instructions") is not None:
    items = kwargs["trade_instructions"]
    if not isinstance(items, (list, tuple)):
      raise ValueError("approval request projection trade_instructions must be a list")
    kwargs["trade_instructions"] = tuple(TradeInstruction.from_json(item) for item in items)
  return ApprovalRequest(**kwargs)


def approval_constraint_permits_grant_or_reuse(approval_constraint: str) -> bool:
  """Whether a request of this constraint may mint a lasting grant or reuse one.

  Only a `standard` request may. A `fresh_human_owner` request is its owner's
  alone each time, and a `legacy_unknown` one never authorizes anything.
  """

  return approval_constraint == "standard"


def approval_reuse_fields(
  approval_constraint: ApprovalConstraint,
  approval_reuse_mode: ApprovalReuseMode,
  approval_reuse_key: str | None,
) -> tuple[ApprovalReuseMode, str | None]:
  """The reuse mode and key a new request carries.

  The constraint decides. A `fresh_human_owner` request is never reused, so it
  carries mode `disabled` and no key whatever its producer computed; any other
  constraint carries what the producer computed.
  """

  if approval_constraint == "fresh_human_owner":
    return "disabled", None
  return approval_reuse_mode, approval_reuse_key


def constrain_approval_decision(
  request: ApprovalRequest,
  decision: ApprovalDecision,
) -> ApprovalDecision:
  """Shape the policy decision to the request's constraint and reuse mode.

  A `fresh_human_owner` request, whatever its stored reuse mode, takes no grant,
  no scope hint, no grant reference and no predicate, and no policy settles it:
  an `auto_approve` outcome becomes `request_user_approval`.
  """

  constrained = decision
  scope = constrained.persistent_grant_scope_hint
  if request.approval_constraint == "fresh_human_owner":
    return replace(
      constrained,
      outcome=(
        "request_user_approval"
        if constrained.outcome == "auto_approve"
        else constrained.outcome
      ),
      reason=(
        "The request is its owner's to decide; no policy settles it for them"
        if constrained.outcome == "auto_approve"
        else constrained.reason
      ),
      allow_persistent_grant=False,
      persistent_grant_scope_hint=None,
      grant_reference=None,
      args_predicate=None,
    )
  if request.approval_reuse_mode == "disabled":
    return replace(
      constrained,
      allow_persistent_grant=False,
      persistent_grant_scope_hint=None,
      grant_reference=None,
    )
  if request.approval_reuse_mode == "exact":
    scope_matches = scope == request.approval_reuse_key
    return replace(
      constrained,
      allow_persistent_grant=(
        constrained.allow_persistent_grant and scope_matches
      ),
      persistent_grant_scope_hint=(
        scope
        if scope_matches
        and (
          constrained.allow_persistent_grant
          or constrained.grant_reference is not None
        )
        else None
      ),
      grant_reference=(
        constrained.grant_reference if scope_matches else None
      ),
    )
  if (
    not constrained.allow_persistent_grant
    and constrained.grant_reference is None
  ):
    return replace(constrained, persistent_grant_scope_hint=None)
  return constrained


def derive_approval_grade(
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
  if not approved:
    return None
  if passkey_verified:
    if decider_sign_in_method == "development":
      raise ValueError("development sign-in can never reach action approval grade")
    return "action"
  if decider_signed_in or decider_connection_id is not None:
    return "session"
  return None


def approval_is_executable(request: ApprovalRequest) -> bool:
  """Return whether the durable request can authorize its exact mutation.

  A `legacy_unknown` request never executes (money, integrity): a durable row
  whose constraint is unknown authorizes nothing, whatever state it reached, so
  a replayed or resumed approval cannot run it. A `fresh_human_owner` request
  runs only on a human vote by its frozen owner (money): an approval by any
  other decider, owner role or not, is recorded and does not execute.

  For voted approvals, the stored `approval_grade` IS the admission rule
  (RFC 3 Part B, authorship-recorded-not-guessed):
  - Money-boundary classes (`MONEY_BOUNDARY_TOOL_CLASSES`) require `action` grade.
  - All other classes require `session` or `action` grade.
  """

  if request.approval_constraint == "legacy_unknown":
    return False
  if request.state == "auto_approved":
    if request.tool_class in MONEY_BOUNDARY_TOOL_CLASSES:
      return False
    if request.approval_constraint == "fresh_human_owner":
      return False
    return True
  if request.state != "approved":
    return False
  if request.approval_constraint == "fresh_human_owner":
    if request.decider_id != request.required_owner_user_id:
      return False
  if request.tool_class in MONEY_BOUNDARY_TOOL_CLASSES:
    if request.approval_grade == "action":
      return True
    if (
      request.approval_grade == "session"
      and request.decider_sign_in_method == "development"
    ):
      from .money_confirmation import decided_by_witness
      return decided_by_witness(request) is not None
    return False
  return request.approval_grade in ("session", "action")


def approval_reuse_scope_authorized(request: ApprovalRequest) -> bool:
  """Return whether the stored policy decision authorized this request's reuse."""

  if request.approval_constraint == "fresh_human_owner":
    return False
  scope = request.persistent_grant_scope
  if not isinstance(scope, str) or not scope:
    return False
  if request.approval_reuse_mode == "legacy":
    return True
  if request.approval_reuse_mode == "exact":
    return scope == request.approval_reuse_key
  return False


def apply_decision_to_request(request: ApprovalRequest, decision: ApprovalDecision) -> ApprovalRequest:
  decision = constrain_approval_decision(request, decision)
  authorization_mode: AuthorizationMode = request.authorization_mode
  grant_reference = request.grant_reference
  if decision.grant_reference is not None:
    authorization_mode = "PERSISTENT_GRANT"
    grant_reference = decision.grant_reference
  elif decision.outcome == "auto_approve" and authorization_mode == "HUMAN":
    authorization_mode = "AUTO_ALLOW"
  return replace(
    request,
    args_predicate=copy.deepcopy(decision.args_predicate),
    persistent_grant_scope=decision.persistent_grant_scope_hint,
    policy_id=decision.policy_id,
    policy_version=decision.policy_version,
    reason=decision.reason,
    notification_policy=decision.notification_policy,
    authorization_mode=authorization_mode,
    grant_reference=grant_reference,
  )


async def call_policy_safely(
  policy: ApprovalPolicy,
  request: ApprovalRequest,
  raw_tool_args: dict[str, Any],
  run_context: RunContext,
) -> ApprovalDecision:
  """Call `policy.decide()` without leaking raw args in propagated exceptions."""

  _alias = raw_tool_args
  del raw_tool_args
  args_copy: dict[str, Any] | None = None
  payload: ApprovalRequestPayload | None = None
  caught: BaseException | None = None
  try:
    args_copy = dict(_alias)
    payload = ApprovalRequestPayload(
      request.approval_id,
      request.tool_name,
      request.tool_class,
      args_copy,
    )
    return await policy.decide(payload=payload, request=request, run_context=run_context)
  except BaseException as exc:
    caught = exc
  finally:
    if caught is not None and caught.__traceback__ is not None:
      traceback.clear_frames(caught.__traceback__)
    if payload is not None:
      payload.clear_raw_args()
    if args_copy is not None:
      args_copy.clear()
    del args_copy
    del payload
    del _alias

  if isinstance(caught, asyncio.CancelledError):
    del caught
    raise asyncio.CancelledError from None
  if caught is not None:
    del caught
  raise ApprovalPolicyError(
    "approval policy failed (raw args and original exception detail redacted)"
  ) from None


def decision_latency_ms(request: ApprovalRequest, *, now: datetime | None = None) -> int | None:
  decided_at = now or request.decided_at
  if decided_at is None:
    return None
  return max(0, int((decided_at.timestamp() - request.requested_at.timestamp()) * 1000))
