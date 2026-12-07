from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import inspect
import json
import logging
import os
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
  TYPE_CHECKING,
  Any,
  Awaitable,
  Callable,
  Dict,
  Iterable,
  List,
  Literal,
  Mapping,
  Optional,
  Protocol,
  Set,
  Tuple,
)

from fastapi import HTTPException
from pydantic import (
  BaseModel,
  ConfigDict,
  Field,
  PrivateAttr,
  field_validator,
  model_validator,
)
from pydantic_core import PydanticCustomError

from .auth import CredentialsResolver
from .approval_continuation import (
  ApprovalContinuationOwner,
  ChildContinueHook,
  RootContinueHook,
  WorkflowContinueHook,
)
from model_authority.bind import CapabilityBind
from model_authority.binding import CredentialHandle
from model_authority.capabilities import SESSION_DRIVER_CAPABILITY
from hank_model_transport.capability_execution import (
  BoundCapabilityExecution,
  CapabilityAdapterResolver,
  CapabilityExecutionResolver,
  MaterializedCredential,
)
from model_authority.registry import ModelLifecycle, ProductModelRegistry, SelectionSource
from model_authority.selection import ProductModelSelectionPolicy, SelectionSnapshot
from agent_workflow_contracts.models import SelectionProvenance
from .model_preferences import ModelPreferenceStore
from .autonomous_capability_handoff import AutonomousCapabilityBindingResolver
from .claim_signing_authority import GatewayClaimSigningAuthority
from .control_skill_catalog import ControlSkillCatalog
from .skill_limits import AutonomousSkillAdmissionPolicyResolver
from model_authority.thinking import parse_effort
from hank_contracts.commercial_work import (
  COMMERCIAL_CLAIM_HEADER,
  COMMERCIAL_WORK_AUTHORIZATION_HEADER,
  WORK_AUTHORIZATION_ISSUER,
)
from hank_contracts.commercial_claims import COMMERCIAL_CLAIM_ISSUER
from hank_contracts.agent_api import (
  AGENT_API_CLAIM_AUDIENCE as _AGENT_API_CLAIM_AUDIENCE,
  AGENT_API_CLAIM_HEADERS as _AGENT_API_CLAIM_HEADERS,
)
from .event_log import EventLog
from .mcp_client import McpClientManager
from hank_model_transport.providers import ModelProvider
from hank_model_transport.providers.agent_sdk import AgentSDKConfig
from .runner import AgentRunner
from .sdk_runner import AgentSDKRunner
from .selected_content import SelectedContentAdmission
from .session import AuthManager, GatewaySession
from .tool_redaction import get_audit_hmac_key_id, get_audit_hmac_secret
from .tool_settings_store import ToolSettingsStoreFor

if TYPE_CHECKING:
  from .control_plane.batches import BatchBackend
  from .control_plane.schedules import OperatorScheduleBackend
  from hank_contracts.commercial_work import (
    CommercialWorkStartContext,
  )
  from .commercial_work_start import (
    CommercialWorkStartGate,
  )
  from .ui_blocks_run import UiBlocksRunContext

SystemPrompt = str | List[Tuple[str, bool]]
ExecutionLocationResolver = Callable[[str], Optional[str]]

class BuildChatRuntime(Protocol):
  async def __call__(
    self,
    session: GatewaySession,
    request: "ChatRequest",
    channel: str | None,
    auth_manager: AuthManager | None,
    /,
    *,
    storage_root: Path | None = None,
  ) -> "ChatRuntime": ...


SelectedContentAdmitter = Callable[
  [GatewaySession, "ChatRequest"],
  Awaitable[SelectedContentAdmission] | SelectedContentAdmission,
]


class BuildRunner(Protocol):
  async def run(
    self,
    *,
    messages: list[dict[str, object]],
    system_prompt: SystemPrompt | None = None,
  ) -> None: ...


DispatchScopeValidator = Callable[
  [GatewaySession, dict[str, Any]],
  Awaitable[dict[str, Any] | None] | dict[str, Any] | None,
]
ControlProfileNamesProvider = Callable[[], Iterable[str]]
ControlProfileLoader = Callable[[str], Any]


class ServiceAuthConfigResolver(Protocol):
  def __call__(
    self, handle: CredentialHandle, *, user_scope: Any = None,
  ) -> MaterializedCredential: ...


class ServiceAdmissionCheck(Protocol):
  def __call__(
    self,
    handle: CredentialHandle,
    *,
    risk_user_id: int,
    auth_config: Mapping[str, Any] | None = None,
  ) -> bool: ...


class ScheduledRetentionSweeper(Protocol):
  interval_seconds: float

  def sweep(self) -> Any: ...

_AGENT_API_CLAIM_CLOCK_SKEW_SECONDS = 60
_AGENT_API_CLAIM_NONCE_HEX_LENGTH = 32
_ARTIFACT_DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_ARTIFACT_ORIGIN_VALUES = frozenset({"product", "harness", "import"})
_ARTIFACT_ORIGIN_FILTER_VALUES = frozenset({"all", *_ARTIFACT_ORIGIN_VALUES})
_ARTIFACT_VISIBILITY_VALUES = frozenset({"default", "sandbox", "archived"})
_ARTIFACT_VISIBILITY_FILTER_VALUES = frozenset({"default", "sandbox", "archived", "all"})
_ARTIFACT_INDEX_RECENT_LIMIT = 5
_DEFAULT_CHAT_PROFILE = "analyst"
_CHAT_PROFILE_ALIASES = {"hank": "analyst", "hank-community": "community"}
_ACTIVE_TURN_GRACE_SECONDS = 60.0
#: How long a follow-up message waits for the previous turn's post-terminal
#: teardown before the session is reported as not released.
_ACTIVE_TURN_SETTLE_WAIT_SECONDS = 30.0
#: Per-subscriber SSE queue bound (resource): pump_stream_subscriber awaits
#: subscriber.queue.put(entry), bounding per-subscriber queued entries while
#: the turn writes EventLog without blocking on slow subscribers.
_STREAM_SUBSCRIBER_QUEUE_MAX = 256
_STREAM_SUBSCRIBER_KEEPALIVE_SECONDS = 15.0
_SIDECAR_SLUG_RE = re.compile(r"[^a-z0-9-]+")
log = logging.getLogger("agent_gateway.server")
_STREAM_SUBSCRIBER_DONE = object()
_COMMERCIAL_BODY_TOKEN_KEYS = frozenset({
  "commercial_claim",
  "commercial_claim_token",
  "commercial_execution_claim",
  "commercial_execution_claim_token",
  "commercial_work_authorization",
  "commercial_work_authorization_token",
  "hank_commercial_claim",
  "hank_work_authorization",
  "work_authorization",
  "work_authorization_token",
  "x_hank_commercial_claim",
  "x_hank_work_authorization",
})
_COMMERCIAL_TOKEN_ISSUERS = frozenset({
  COMMERCIAL_CLAIM_ISSUER,
  WORK_AUTHORIZATION_ISSUER,
})


def _normalized_body_key(value: str) -> str:
  return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _is_commercial_jwt(value: str) -> bool:
  if not 1 <= len(value) <= 4096:
    return False
  segments = value.split(".")
  if len(segments) != 3 or any(not segment for segment in segments):
    return False
  try:
    payload_segment = segments[1]
    padding = "=" * (-len(payload_segment) % 4)
    payload = json.loads(base64.b64decode(
      payload_segment + padding,
      altchars=b"-_",
      validate=True,
    ))
  # Not base64 or not JSON: binascii.Error, UnicodeDecodeError, JSONDecodeError and the
  # plain ValueError b64decode raises for a non-ASCII str are all ValueErrors.
  except ValueError:
    return False
  if not isinstance(payload, dict):
    return False
  issuer = payload.get("iss")
  return type(issuer) is str and issuer in _COMMERCIAL_TOKEN_ISSUERS


def _looks_like_commercial_jwt(value: str) -> bool:
  """The whole string, or any whitespace-separated word in it (trailing sentence
  punctuation stripped), is a commercial JWT: a token pasted into a message that
  runs on into prose is still bearer material. A word is at most 4,096
  characters for the check, so the scan stays linear in the text."""
  if _is_commercial_jwt(value):
    return True
  return any(
    _is_commercial_jwt(word.rstrip(".,;:!?)\"'"))
    for word in value.split()
    if word.count(".") >= 2
  )


def _assert_no_commercial_bearer_material(value: Any) -> None:
  """Credential containment: commercial bearer tokens are header-only, so they
  never land in the persisted request body, transcript or logs."""
  stack = [value]
  seen: set[int] = set()
  while stack:
    current = stack.pop()
    if isinstance(current, Mapping):
      identity = id(current)
      if identity in seen:
        continue
      seen.add(identity)
      for key, item in current.items():
        if (
          isinstance(key, str)
          and _normalized_body_key(key) in _COMMERCIAL_BODY_TOKEN_KEYS
        ):
          raise PydanticCustomError(
            "commercial_bearer_material_forbidden",
            "commercial bearer material is accepted only in the "
            "X-Hank-Commercial-Claim and X-Hank-Work-Authorization headers",
          )
        stack.append(item)
    elif isinstance(current, (list, tuple)):
      identity = id(current)
      if identity in seen:
        continue
      seen.add(identity)
      stack.extend(current)
    elif isinstance(current, str) and _looks_like_commercial_jwt(current):
      raise PydanticCustomError(
        "commercial_bearer_material_forbidden",
        "commercial bearer material is accepted only in the "
        "X-Hank-Commercial-Claim and X-Hank-Work-Authorization headers",
      )


SessionResumeRefusalReason = Literal[
  "not_found",
  "ambiguous",
  "no_ownership_record",
  "in_use",
]


class SessionResumeResolver(Protocol):
  """Find the caller's own interactive log for an init-time resume.

  Receives the caller as `chat_init` resolved it and the presented session
  id. Returns the log path when exactly one of the caller's logs carries an
  attach record naming this `user_id`, `channel` and `api_key_hash`, else the
  refusal reason. It opens no file outside the caller's own filename and
  creates or modifies none.
  """

  def __call__(
    self,
    *,
    resume_session_id: str,
    user_id: str,
    channel: str | None,
    api_key_hash: str,
  ) -> Path | SessionResumeRefusalReason: ...


class ChatInitRequest(BaseModel):
  """Request body for `POST /chat/init`."""

  model_config = ConfigDict(extra="forbid")

  api_key: str = Field(..., min_length=1)
  schema_version: int | None = None
  user_id: str | None = None
  user_email: str | None = None
  request_id: str | None = None
  subject_assertion: str | None = None
  edge_excel_auth_at_assertion: str | None = None
  context: Dict[str, Any] = Field(default_factory=dict)
  anthropic_auth_mode: Optional[str] = None
  anthropic_api_key: Optional[str] = None
  anthropic_auth_token: Optional[str] = None
  capability_selections: Dict[str, "CapabilitySelection"] = Field(
    default_factory=dict
  )
  # A published model-preset name: the authenticated run level above the
  # user's saved preset, frozen for the session's root turns.
  model_preset: str | None = Field(default=None, strict=True)
  resume_session_id: str | None = None
  # When true and `resume_session_id` names a session with an in-progress turn
  # owned by this caller, re-issue a fresh bearer token bound to that live
  # session with its ConversationSnapshot instead of returning 409 in_use.
  attach_if_in_use: bool = False
  # A log the caller owns that this new session forks from: its history is
  # the new session's starting context, its session is left alone.
  fork_from_session_id: str | None = None

  @field_validator("model_preset")
  @classmethod
  def _non_blank_model_preset(cls, value: str | None) -> str | None:
    if value is None:
      return None
    name = value.strip()
    if not name:
      raise ValueError("model_preset must be a non-empty preset name")
    return name

  @model_validator(mode="after")
  def _resume_or_fork(self) -> "ChatInitRequest":
    if self.resume_session_id is not None and self.fork_from_session_id is not None:
      raise ValueError("resume_session_id and fork_from_session_id are mutually exclusive")
    return self


class CapabilitySelection(BaseModel):
  """Strict stable-key run selection for one internal capability."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  model_key: str = Field(strict=True, min_length=1)
  effort: str | None = Field(default=None, strict=True)

  @model_validator(mode="after")
  def _normalize_and_require_selection(self) -> "CapabilitySelection":
    model_key = self.model_key.strip()
    if not model_key:
      raise ValueError("capability selection model_key must be non-empty")
    effort = (
      parse_effort(self.effort, field_name="capability selection effort").value
      if self.effort is not None
      else None
    )
    object.__setattr__(self, "model_key", model_key)
    object.__setattr__(self, "effort", effort)
    return self


class CapabilityRateTier(BaseModel):
  """Whole-request prices at or above a prompt-size threshold."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  min_input_tokens: int
  input_cost_per_mtok: float
  output_cost_per_mtok: float
  cache_read_cost_per_mtok: float
  cache_write_cost_per_mtok: float


class CapabilityRates(BaseModel):
  """Per-million-token prices from the model authority's rate files."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  input_cost_per_mtok: float
  output_cost_per_mtok: float
  cache_read_cost_per_mtok: float
  cache_write_cost_per_mtok: float
  tiers: List[CapabilityRateTier]


class CapabilityChoice(BaseModel):
  """Presentation-only session-eligible stable model choice.

  ``rates`` is ``"unknown"`` when the authority's rate files do not price the
  model; an unpriced model is never shown as free.
  """

  model_config = ConfigDict(extra="forbid", frozen=True)

  model_key: str
  label: str
  supported_efforts: List[str]
  default_effort: str
  lifecycle: ModelLifecycle
  rates: CapabilityRates | Literal["unknown"]


class CapabilityRoleChoice(BaseModel):
  """What one model role binds to for this capability, at what price, or why not.

  ``unavailable`` is the resolver's typed refusal code; ``model_key`` on an
  unavailable role is the refused candidate when the refusal names one.
  """

  model_config = ConfigDict(extra="forbid", frozen=True)

  role: str
  model_key: str | None
  label: str | None
  route: str | None
  effort: str | None
  rates: CapabilityRates | Literal["unknown"]
  unavailable: str | None = None
  detail: str | None = None


class CapabilityChoiceSelection(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  model_key: str
  label: str
  effort: str
  reason: SelectionSource


class CapabilityChoiceNotice(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  code: str
  message: str
  model_key: str | None = None
  reason: str | None = None


class CapabilityChoiceResponse(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  capability: str
  catalog_revision: str
  policy_revision: str
  selected: CapabilityChoiceSelection | None
  notices: List[CapabilityChoiceNotice]
  choices: List[CapabilityChoice]
  roles: List[CapabilityRoleChoice]


class ModelPreferenceUpdate(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  model_key: str = Field(min_length=1)
  effort: str | None = None
  catalog_revision: str | None = None

  @model_validator(mode="after")
  def _normalize(self) -> "ModelPreferenceUpdate":
    model_key = self.model_key.strip()
    if not model_key:
      raise ValueError("preference model_key must be non-empty")
    object.__setattr__(self, "model_key", model_key)
    if self.effort is not None:
      object.__setattr__(
        self,
        "effort",
        parse_effort(self.effort, field_name="preference effort").value,
      )
    if self.catalog_revision is not None:
      object.__setattr__(
        self,
        "catalog_revision",
        self.catalog_revision.strip() or None,
      )
    return self


class ModelPreferenceResponse(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  capability: str
  model_key: str | None
  effort: str | None


class ModelPresetUpdate(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  name: str = Field(min_length=1)


class ModelPresetResponse(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  name: str | None
  policy_revision: str | None
  updated_at: int | None
  # The preset names the door accepts, so a client can list them before selecting.
  known_preset_names: list[str]


ConversationPhase = Literal["idle", "running", "awaiting_approval", "ended"]
VoteOutcome = Literal["continued", "refused", "unknown"]


class ModelVersionSnapshot(BaseModel):
  """Financial model pointer resolved for the conversation's research file."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  research_file_id: int
  model_id: str
  version: int
  pointer_epoch: int | None = None


class ConversationSnapshot(BaseModel):
  """Single authoritative gateway snapshot of conversation phase and state."""

  model_config = ConfigDict(extra="forbid")

  schema_version: Literal[1] = 1
  session_id: str
  log_session_id: str | None = None
  phase: ConversationPhase
  ended_reason: str | None = None
  active_turn_id: str | None = None
  last_seq: int = 0
  pending_cards: list[dict[str, Any]] = Field(default_factory=list)
  selected_model_version: ModelVersionSnapshot | None = None


class ChatInitResponse(BaseModel):
  """Response body returned after a session token is issued."""

  user_id: str
  session_token: str
  session_id: str
  expires_at: int
  schema_version: int
  capability_choices: Dict[str, CapabilityChoiceResponse]
  # Entitlements the resolver supplied that name no registered capability:
  # they grant nothing and are reported so the operator can correct the grant.
  unknown_model_entitled_capabilities: list[str] = Field(default_factory=list)
  resumed_from_session_id: str | None = None
  forked_from_session_id: str | None = None
  snapshot: ConversationSnapshot | None = None


class ChatMessage(BaseModel):
  """Single plain-text chat message sent to the gateway."""

  role: str
  content: str


class UiBlocksContractPin(BaseModel):
  contract_version: int = Field(strict=True)


def _parse_positive_int_env(name: str, default: int) -> int:
  raw = os.getenv(name)
  if raw is None or not raw.strip():
    return default
  try:
    value = int(raw.strip())
  except ValueError:
    return default
  return value if value > 0 else default


CHAT_ATTACHMENTS_CONTRACT = "chat-attachments-v1"
CHAT_ATTACHMENT_MAX_COUNT = 8
CHAT_ATTACHMENT_MAX_BYTES = 20 * 1024 * 1024
CHAT_ATTACHMENT_MAX_BASE64_BYTES = ((CHAT_ATTACHMENT_MAX_BYTES + 2) // 3) * 4
CHAT_ATTACHMENT_MAX_TOTAL_BYTES = max(50 * 1024 * 1024, CHAT_ATTACHMENT_MAX_BYTES)
CHAT_ATTACHMENT_MAX_TOTAL_BASE64_BYTES = (
  (CHAT_ATTACHMENT_MAX_TOTAL_BYTES + 2) // 3
) * 4
_CHAT_ATTACHMENT_NAME_RE = re.compile(r"^[a-z][a-z0-9._-]{0,127}$")
_CHAT_ATTACHMENT_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHAT_ATTACHMENT_MEDIA_TYPES_BY_SUFFIX = {
  ".txt": "text/plain",
  ".md": "text/markdown",
  ".markdown": "text/markdown",
  ".json": "application/json",
  ".csv": "text/csv",
  ".tsv": "text/tab-separated-values",
  ".html": "text/html",
  ".htm": "text/html",
  ".xml": "application/xml",
  ".yaml": "application/yaml",
  ".yml": "application/yaml",
  ".pdf": "application/pdf",
  ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def _expected_attachment_input_name(index: int) -> str:
  return "source_document" if index == 1 else f"source_document_{index}"


class ChatAttachmentV1(BaseModel):
  """Closed current-turn attachment envelope supporting UTF-8 text and base64 binaries."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  schema_version: Literal["chat-attachment/1"]
  input_name: str
  display_name: str
  media_type: str
  encoding: Literal["utf-8", "base64"] = "utf-8"
  content_bytes: int = Field(gt=0, le=CHAT_ATTACHMENT_MAX_BYTES)
  content_sha256: str
  content_b64: str = Field(min_length=4, max_length=CHAT_ATTACHMENT_MAX_BASE64_BYTES)
  _decoded_content: bytes = PrivateAttr(default=b"")
  @field_validator("input_name")
  @classmethod
  def _validate_input_name(cls, value: str) -> str:
    if _CHAT_ATTACHMENT_NAME_RE.fullmatch(value) is None:
      raise ValueError("input_name is invalid")
    return value

  @field_validator("display_name")
  @classmethod
  def _validate_display_name(cls, value: str) -> str:
    normalized = unicodedata.normalize("NFC", value).strip()
    if value != normalized:
      raise ValueError(
        "display_name must be NFC-normalized without surrounding whitespace"
      )
    if not value or "/" in value or "\\" in value or value in {".", ".."}:
      raise ValueError("display_name must be a basename")
    if any(unicodedata.category(character) == "Cc" for character in value):
      raise ValueError("display_name contains control characters")
    if len(value.encode("utf-8")) > 255:
      raise ValueError("display_name exceeds 255 UTF-8 bytes")
    return value

  @field_validator("content_sha256")
  @classmethod
  def _validate_content_sha256(cls, value: str) -> str:
    if _CHAT_ATTACHMENT_SHA256_RE.fullmatch(value) is None:
      raise ValueError("content_sha256 must be 64 lowercase hex characters")
    return value

  @model_validator(mode="after")
  def _validate_content(self) -> "ChatAttachmentV1":
    suffix = next(
      (
        candidate
        for candidate in sorted(
          _CHAT_ATTACHMENT_MEDIA_TYPES_BY_SUFFIX,
          key=len,
          reverse=True,
        )
        if self.display_name.lower().endswith(candidate)
      ),
      None,
    )
    expected_media_type = (
      _CHAT_ATTACHMENT_MEDIA_TYPES_BY_SUFFIX.get(suffix)
      if suffix is not None
      else None
    )
    if expected_media_type is None or self.media_type != expected_media_type:
      raise ValueError(
        "media_type does not match the allowlisted display_name suffix"
      )
    if not self.content_b64 or self.content_b64.startswith("data:"):
      raise ValueError("content_b64 must be canonical base64 without a data URL prefix")
    try:
      decoded = base64.b64decode(self.content_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
      raise ValueError("content_b64 is not valid base64") from exc
    if base64.b64encode(decoded).decode("ascii") != self.content_b64:
      raise ValueError("content_b64 is not canonical base64")
    if len(decoded) != self.content_bytes:
      raise ValueError("content_bytes does not match decoded content")
    if len(decoded) > CHAT_ATTACHMENT_MAX_BYTES:
      raise ValueError("attachment exceeds the per-file byte limit")
    if self.encoding == "utf-8":
      try:
        decoded.decode("utf-8")
      except UnicodeDecodeError as exc:
        raise ValueError("attachment content must be valid UTF-8") from exc
    if hashlib.sha256(decoded).hexdigest() != self.content_sha256:
      raise ValueError("content_sha256 does not match decoded content")
    self._decoded_content = decoded
    return self

  def decoded_bytes(self) -> bytes:
    return self._decoded_content


class InvestmentArtifactSelection(BaseModel):
  """Untrusted coordinates for one explicit bounded Investment view."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  artifact_id: str = Field(min_length=1, max_length=256)
  view: Literal["summary", "excerpt"]

  @field_validator("artifact_id")
  @classmethod
  def _validate_artifact_id(cls, value: str) -> str:
    if value != value.strip() or any(
      ord(character) < 32 or ord(character) == 127 for character in value
    ):
      raise ValueError("artifact_id is invalid")
    return value


class ChoiceCardSelection(BaseModel):
  """Structured 1-click choice-card decision submitted alongside a user chat turn (w-9fd71d §3.4)."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  block_id: str | None = Field(default=None, min_length=1, max_length=256)
  ui_blocks_id: str | None = Field(default=None, min_length=1, max_length=256)
  decision_kind: str = Field(min_length=1, max_length=128)
  options: tuple[Dict[str, Any], ...] = Field(min_length=2)
  hank_recommended_option_id: str = Field(min_length=1, max_length=128)
  human_chosen_option_id: str = Field(min_length=1, max_length=128)
  chosen_note: str | None = Field(default=None, max_length=4_000)
  context: Any = None


class ChatRequest(BaseModel):
  """Request body for `POST /chat`.

  `messages` is the new user turn; when a durable session log is attached the
  runner rebuilds prior turns from it and reads only the last user message.
  `context` is intentionally free-form; `context["channel"]` is the most common
  field used to shape runtime behavior per frontend.
  """

  model_config = ConfigDict(extra="forbid")

  messages: List[ChatMessage]
  user_id: str | None = None
  request_id: str | None = None
  context: Dict[str, Any] = Field(default_factory=dict)
  metadata: Dict[str, Any] = Field(default_factory=dict)
  model_key: Optional[str] = None
  effort: Optional[str] = None
  catalog_revision: Optional[str] = None
  ui_blocks_contract: UiBlocksContractPin | None = None
  attachments: tuple[ChatAttachmentV1, ...] = ()
  investment_artifact_selection: InvestmentArtifactSelection | None = None
  choice_card_selection: ChoiceCardSelection | None = None
  drain_trailing: bool = False
  _commercial_work_start: "CommercialWorkStartContext | None" = PrivateAttr(
    default=None
  )
  _ui_blocks_run: "UiBlocksRunContext | None" = PrivateAttr(default=None)
  _capability_execution: BoundCapabilityExecution | None = PrivateAttr(
    default=None
  )
  _capability_execution_resolver: CapabilityExecutionResolver | None = PrivateAttr(
    default=None
  )
  _selection_snapshot: SelectionSnapshot | None = PrivateAttr(default=None)
  _selection_provenance: SelectionProvenance | None = PrivateAttr(default=None)
  # False only for a read-only composition (open_direct_turn claim_active_turn=False):
  # the runtime build then captures no root or job onto the session.
  _claims_turn: bool = PrivateAttr(default=True)
  # The surface the turn's tool answer is asked for when it is not the channel's own.
  _tool_surface: str | None = PrivateAttr(default=None)

  @property
  def claims_turn(self) -> bool:
    return self._claims_turn

  @property
  def tool_surface(self) -> str | None:
    return self._tool_surface

  @property
  def selection_snapshot(self) -> SelectionSnapshot | None:
    return self._selection_snapshot

  @property
  def selection_provenance(self) -> SelectionProvenance | None:
    return self._selection_provenance

  @model_validator(mode="before")
  @classmethod
  def _reject_commercial_bearer_material(cls, value: Any) -> Any:
    _assert_no_commercial_bearer_material(value)
    return value

  @model_validator(mode="before")
  @classmethod
  def _normalize_selection(cls, value: Any) -> Any:
    if not isinstance(value, dict):
      return value
    normalized = dict(value)
    if "model_key" in value and value.get("model_key") is not None:
      model_key = str(value.get("model_key") or "").strip()
      if not model_key:
        raise ValueError("model_key must be non-empty when supplied")
      normalized["model_key"] = model_key
    if "effort" in value:
      effort = value.get("effort")
      if effort is not None:
        normalized["effort"] = parse_effort(effort).value
    return normalized

  @model_validator(mode="after")
  def _require_complete_explicit_selection(self) -> "ChatRequest":
    if self.catalog_revision is not None and self.model_key is None:
      raise ValueError("catalog_revision requires an explicit model_key")
    if len(self.attachments) > CHAT_ATTACHMENT_MAX_COUNT:
      raise ValueError(
        f"attachments cannot contain more than {CHAT_ATTACHMENT_MAX_COUNT} files"
      )
    if sum(item.content_bytes for item in self.attachments) > CHAT_ATTACHMENT_MAX_TOTAL_BYTES:
      raise ValueError("attachments exceed the aggregate decoded byte limit")
    if sum(len(item.content_b64) for item in self.attachments) > (
      CHAT_ATTACHMENT_MAX_TOTAL_BASE64_BYTES
    ):
      raise ValueError("attachments exceed the aggregate base64 byte limit")
    for index, attachment in enumerate(self.attachments, start=1):
      expected_name = _expected_attachment_input_name(index)
      if attachment.input_name != expected_name:
        raise ValueError(
          f"attachments[{index - 1}].input_name must be {expected_name!r}"
        )
    return self

  @property
  def commercial_work_start(self) -> "CommercialWorkStartContext | None":
    return self._commercial_work_start

  def _bind_commercial_work_start(
    self, context: "CommercialWorkStartContext | None"
  ) -> None:
    self._commercial_work_start = context

  @property
  def ui_blocks_run(self) -> "UiBlocksRunContext | None":
    return self._ui_blocks_run

  def _bind_ui_blocks_run(self, context: "UiBlocksRunContext | None") -> None:
    self._ui_blocks_run = context

  @property
  def capability_execution(self) -> BoundCapabilityExecution | None:
    return self._capability_execution

  @property
  def capability_bind(self) -> CapabilityBind | None:
    execution = self._capability_execution
    return execution.bind if execution is not None else None

  @property
  def bound_provider(self) -> ModelProvider | None:
    execution = self._capability_execution
    return execution.provider if execution is not None else None

  @property
  def bound_auth_config(self) -> Mapping[str, Any] | None:
    execution = self._capability_execution
    return execution.auth_config if execution is not None else None

  @property
  def capability_execution_resolver(self) -> CapabilityExecutionResolver | None:
    return self._capability_execution_resolver

  def _bind_capability_execution_resolver(
    self,
    resolver: CapabilityExecutionResolver,
  ) -> None:
    if self._capability_execution_resolver is not None:
      raise ValueError("capability execution resolver is already bound for this turn")
    if not isinstance(resolver, CapabilityExecutionResolver):
      raise TypeError(
        "capability execution resolver must be CapabilityExecutionResolver"
      )
    execution = self._capability_execution
    if execution is None:
      raise ValueError(
        "session.driver must be bound before the capability execution resolver"
      )
    capability_bind = execution.bind
    if capability_bind.run_mode != resolver.auth_context.run_mode:
      raise ValueError(
        "capability execution resolver auth mode does not match session.driver"
      )
    self._capability_execution_resolver = resolver

  def _bind_session_driver(
    self,
    *,
    capability_execution: BoundCapabilityExecution,
    capability_execution_resolver: CapabilityExecutionResolver | None = None,
  ) -> None:
    if self._capability_execution is not None:
      raise ValueError("session.driver is already bound for this turn")
    if not isinstance(capability_execution, BoundCapabilityExecution):
      raise TypeError(
        "session.driver must be a BoundCapabilityExecution"
      )
    capability_execution.validate()
    capability_bind = capability_execution.bind
    if capability_bind.capability_id != SESSION_DRIVER_CAPABILITY:
      raise ValueError("chat requests require a session.driver capability bind")
    self._capability_execution = capability_execution
    if capability_execution_resolver is not None:
      self._bind_capability_execution_resolver(capability_execution_resolver)


class ChatRecapRequest(BaseModel):
  """Request body for `POST /chat/recap`."""

  session_id: str = Field(..., min_length=1)
  scope: str = "active_turn"


class ChatCancelRequest(BaseModel):
  """Request body for `POST /chat/cancel`."""

  session_id: str = Field(..., min_length=1)


class ChatTodoPatchRequest(BaseModel):
  """Request body for `PATCH /chat/todo`."""

  expected_revision: int = Field(..., ge=0)
  phases: list[dict[str, Any]]


def _resolve_chat_profile_name(context: Mapping[str, Any] | None) -> str:
  raw_profile = None
  for key in ("profile", "profile_name", "agent_id", "agent", "system_prompt_key"):
    raw_profile = (context or {}).get(key)
    if raw_profile is not None:
      break
  if raw_profile is None:
    return _DEFAULT_CHAT_PROFILE
  if not isinstance(raw_profile, str):
    raise HTTPException(status_code=400, detail="context.profile must be a string when provided")
  profile_name = raw_profile.strip().lower()
  if not profile_name:
    return _DEFAULT_CHAT_PROFILE
  return _CHAT_PROFILE_ALIASES.get(profile_name, profile_name)


@dataclass
class ChatTurnInputs:
  messages: list[ChatMessage]
  request_id: str | None
  context: dict[str, Any] | None
  metadata: dict[str, Any] | None
  model_key: str | None
  effort: str | None = None
  catalog_revision: str | None = None
  ui_blocks_contract: UiBlocksContractPin | None = None
  attachments: tuple[ChatAttachmentV1, ...] = ()
  investment_artifact_selection: InvestmentArtifactSelection | None = None
  commercial_work_start: "CommercialWorkStartContext | None" = field(
    default=None,
    repr=False,
  )
  claims_turn: bool = True
  # The surface the turn's tool answer is asked for, when it is not the
  # session's channel's own (the capability read's `?surface=`); set by the
  # gateway's own routes, never read from a client's context.
  tool_surface: str | None = None


@dataclass(frozen=True)
class PreparedChatTurn:
  session_id: str
  request: ChatRequest
  channel: str | None
  selection_snapshot: SelectionSnapshot | None = None


@dataclass
class ChatTurnResult:
  session_id: str
  request_id: str | None
  state: str
  events: list[dict[str, Any]]


class ToolResultRequest(BaseModel):
  """Submit the result of a client-executed tool call.

  The built-in backend tools do not normally use this path, but the endpoint is
  available for custom runtimes that stage tool execution on the client side.
  """

  tool_call_id: str
  nonce: str
  result: Optional[Dict[str, Any]] = None
  error: Optional[Dict[str, Any]] = None
  model_version: Optional[Dict[str, Any]] = None


class ToolApprovalRequest(BaseModel):
  """Approve or deny a pending tool call."""

  tool_call_id: str
  nonce: str
  approved: bool
  allow_tool_type: bool = False
  reason: str | None = None
  passkey_assertion: Dict[str, Any] | None = None

  @field_validator("reason")
  @classmethod
  def _normalize_reason(cls, value: str | None) -> str | None:
    return (value.strip() or None) if value is not None else None


def _empty_tool_definitions() -> List[Dict[str, Any]]:
  return []


@dataclass
class ChatRuntime:
  """Per-request runtime wiring returned by `build_chat_runtime`.

  Attributes:
    system_prompt: Prompt string or cached prompt blocks for the request.
    build_runner: Factory that receives `(event_log, session_id, started_at)`
      and returns a structural `BuildRunner` or `None`.
    get_tool_definitions: Callback returning the tool schemas visible to the
      model for this request.
    build_dispatcher: Reserved callback slot for custom dispatcher builders.
    capability_execution: Exact immutable provider, credential, model, effort,
      bind, and transport consumed by the runtime.
    purpose: Request purpose used for definition-time policy filtering.
    excluded_tools: Optional tool names hidden from the runtime.
    execution_location: Optional resolver used to annotate tool events with
      metadata such as `backend`, `client`, or a channel-specific location.
    on_usage: Optional request-scoped usage hook.
    on_tool_result: Optional request-scoped tool result hook.
    on_tool_timing: Optional request-scoped tool timing hook.
    disconnect_handler: Optional request-scoped disconnect hook invoked when the
      client connection is closed mid-stream.
    post_runner_init: Optional callback invoked after runner construction.
    compaction_trigger: Optional token threshold for provider-side compaction.
    compaction_instructions: Optional provider-specific compaction instructions.
    tool_answer: The turn's tool-availability answer, computed once where the
      turn is composed.
    answer_tool_definitions: Callback returning the provider definition of every
      tool in ``tool_answer.available`` by tool id (not only the array's tools);
      the tool door and the capability read render from it.
  """

  system_prompt: SystemPrompt
  build_runner: Callable[[EventLog, str, float], BuildRunner]
  capability_execution: BoundCapabilityExecution
  get_tool_definitions: Callable[[], List[Dict[str, Any]]] = field(
    default_factory=lambda: _empty_tool_definitions
  )
  build_dispatcher: Callable[["RequestContext"], Any] | None = None
  excluded_tools: Optional[Set[str]] = None
  execution_location: Optional[ExecutionLocationResolver] = None
  on_usage: Optional[Callable[..., Any]] = None
  on_tool_result: Optional[Callable[..., Any]] = None
  on_tool_timing: Optional[Callable[..., Any]] = None
  disconnect_handler: Optional[Callable[[], Awaitable[None] | None]] = None
  post_runner_init: Optional[Callable[[Any], None]] = None
  compaction_trigger: int | None = None
  compaction_instructions: str | None = None
  purpose: str | None = None
  turn_context_message: Optional[str] = None
  tool_answer: Any | None = None
  answer_tool_definitions: Callable[[], Dict[str, Dict[str, Any]]] | None = None
  _disconnect_called: bool = field(default=False, init=False, repr=False)

  def __post_init__(self) -> None:
    execution = self.capability_execution
    if not isinstance(execution, BoundCapabilityExecution):
      raise TypeError(
        "ChatRuntime.capability_execution must be BoundCapabilityExecution"
      )
    execution.validate()
    if execution.bind.capability_id != SESSION_DRIVER_CAPABILITY:
      raise ValueError(
        "ChatRuntime requires a session.driver capability execution"
      )

  @property
  def capability_bind(self) -> CapabilityBind:
    return self.capability_execution.bind

  @property
  def provider(self) -> ModelProvider:
    return self.capability_execution.provider

  @property
  def resolved_provider_name(self) -> str:
    return self.capability_execution.bind.provider

  async def on_disconnect(self) -> None:
    if self._disconnect_called:
      return
    self._disconnect_called = True
    if self.disconnect_handler is None:
      return
    try:
      result = self.disconnect_handler()
      if inspect.isawaitable(result):
        await result
    except Exception as exc:
      logging.getLogger("agent_gateway.server").warning("ChatRuntime.on_disconnect failed: %s", exc)


def _build_runner_with_started_at(
  build_runner: Callable[[EventLog, str, float], BuildRunner],
  event_log: EventLog,
  session_id: str,
  started_at: float,
) -> BuildRunner:
  return build_runner(event_log, session_id, started_at)


async def call_build_chat_runtime(
  build_chat_runtime: BuildChatRuntime,
  *,
  session: GatewaySession,
  request: "ChatRequest",
  channel: str | None,
  auth_manager: AuthManager | None,
  storage_root: Path | None = None,
) -> "ChatRuntime":
  return await build_chat_runtime(
    session,
    request,
    channel,
    auth_manager,
    storage_root=storage_root,
  )


@dataclass
class RequestContext:
  """Mutable request-scoped objects shared across dispatch layers."""

  session: GatewaySession
  event_log: EventLog
  result_queue: asyncio.Queue
  mcp_client: Optional[McpClientManager]
  run_context: Any | None = None


@dataclass
class GatewayServerConfig:
  """Configuration for `create_gateway_app()`.

  Attributes:
    auth_manager: Optional pre-built `AuthManager`. When omitted, the server
      creates one from `jwt_secret`, `valid_api_keys`, and `session_ttl`.
    default_provider: Informational default provider for the app.
    jwt_secret: JWT signing secret used when `auth_manager` is omitted.
    session_ttl: Session lifetime in seconds.
    valid_api_keys: API keys accepted by `POST /chat/init`.
    cors_origins: Allowed CORS origins.
    cors_allow_headers: Allowed CORS headers.
    cors_allow_methods: Allowed CORS methods.
    tenant_id: Validated deployment tenant used for secret-free credential
      provenance. Deployments that bind capabilities must set this explicitly.
    allow_service_credentials_for_interactive: Server-owned default policy for
      interactive use of service credentials when no resolver overrides it.
    credentials_resolver: Optional init-time resolver for per-user credentials.
    dispatch_scope_validator: Optional dispatch-time validator for structured
      portfolio scopes. The callback may canonicalize the redacted scope or
      raise an HTTPException to stop run creation; any other failure is logged
      and the requested scope is dispatched.
    commercial_work_start_gate: Optional default-off gate that verifies header
      authority and persists one-time consumption before runtime construction.
    mcp_client: Optional shared `McpClientManager`.
    mcp_meta_inject_servers: Optional immutable set of MCP servers that receive
      server-derived invocation identity metadata.
    sdk_config: Optional `AgentSDKConfig` when using `AgentSDKRunner`.
    compaction_trigger: Default compaction threshold.
    compaction_instructions: Default compaction instructions.
    model_registry: Required stable execution-identity authority.
    model_selection_policy: Required product default and selection policy.
    model_preference_store: Durable account-wide per-capability preference
      store. Preferences remain intent and are re-admitted for each session.
    service_provider_handles: Secret-free service credential provenance by
      provider family.
    service_auth_config_resolver: Trusted server callback that materializes the
      selected service credential after principal resolution, called as
      `resolver(handle, user_scope=<effective run scope>)`.
    service_admission: Trusted, user-scoped admission of owner seats and Bedrock
      service credentials for user-key providers. Absent admits no such service
      handle; deployment API keys never qualify.
    capability_adapter_resolver: Trusted callback that returns the exact
      adapter implementation for a bound adapter ID. Preparation uses it to
      validate credential material and exact effort before any durable or
      billable side effect. Startup closure resolves every adapter named by a
      gateway-executed registry entry through it at construction; the callback
      vouches for the implementations it maps, whereas without it only
      installed adapters with matching `adapter_route_support` declarations
      are admitted.
    autonomous_capability_binding_resolver: Trusted server callback that
      resolves and materializes the exact profile/skill-aware session-driver
      bind before an autonomous subprocess is launched. Resume requests carry
      the persisted bind as an exact requirement.
    autonomous_selection_policy: The binding callback's selection policy,
      retained by the registry for root snapshots before launch admission.
    autonomous_skill_admission_policy_resolver: Trusted synchronous callback
      deriving the static resume fact and execution limits coherently for a
      new skill admission. Resumed admissions inherit persisted facts. A
      skill name the adapter does not define is refused with
      ``AutonomousLaunchAdmissionRefused``, the launch doors' typed refusal.
    autonomous_launch_prewarm: Optional product callback the registry runs on
      a daemon thread at each autonomous launch with the launch's typed
      ticker, so the parent can refresh shared state the contained child only
      reads. Never awaited: it can neither delay nor fail a launch.
    autonomous_api_dir: Optional application API directory containing the
      autonomous child entry point. Application identity is supplied separately
      through identity_resolver and mcp_user_key_lookup.
    claim_signing_authority: Process-local claim signer loaded from a one-shot
      descriptor before the gateway application is imported.
    channel_profile_allowlist: Optional mapping from authoritative session
      channel to profile names allowed on that channel. Channels absent from
      the mapping are unrestricted.
    build_chat_runtime: Required async callback that returns a `ChatRuntime`.
    on_event: Optional event observer invoked for every appended `EventLog`
      entry.
    on_tool_result: Optional app-level tool result hook.
    on_usage: Optional app-level usage hook.
    on_tool_timing: Optional app-level tool timing hook.
    on_session_created: Optional app-level hook invoked after session creation
      and before the init response is issued.
    session_resume_resolver: Application lookup for `resume_session_id` at
      init: returns the caller's own existing interactive log or a refusal
      reason. Without it every resume is refused as `not_found`.
    root_continue_hook: Optional host-private root approval delivery adapter.
      The caller supplies route-verified tenant storage identity.
    workflow_continue_hook: Optional host-private workflow approval delivery
      adapter. It resolves the session-owned service for the parked task.
    child_continue_hook: Optional host-private non-root approval delivery
      adapter. It restores the owning session runtime and selects the workflow
      or ordinary child continuation for the parked task.
      No hook is exposed through model arguments or public workflow schemas.
      An omitted hook leaves that continuation consumer uninstalled.
    on_startup: Optional startup callback.
    on_shutdown: Optional shutdown callback.
    transcript_dir: Optional directory where request and event transcripts are
      written as JSONL files.
    transcript_retention_days: Age horizon in days for the chat transcript
      sweep. Defaults to 0, which deletes nothing; a positive value unlinks
      transcripts and their `.meta.json` sidecars older than that many days.
    retention_sweeper: Optional synchronous retention sweeper injected by an
      application owner. Package consumers default to no sweep.
    control_skills_dir: Optional directory backing control-plane skill list/read
      endpoints. When omitted, the package uses `AGENT_GATEWAY_SKILLS_DIR` if
      set, otherwise an empty package-local directory.
    control_skill_catalog: Optional injected control-plane catalog. It is
      mutually exclusive with an explicitly supplied `control_skills_dir`.
    control_profile_names_provider: Optional application-owned provider for
      the profile names exposed by the control plane.
    control_profile_loader: Optional application-owned canonical loader for
      profiles exposed by the control plane.
    skill_application: Optional opaque application-owned compiled skill view
      passed only to application batch execution. Gateway does not inspect it.
    batch_backend: Optional application-owned batch execution and persistence.
    operator_schedule_backend: Optional operator scheduler and jobs API.
      User-owned agent-run schedules do not require this backend.
    tool_settings_store_for: Application-owned store of each tenant's tool
      settings, named by storage id (`tool_settings_store.ToolSettingsStore`).
      Without it `/control/tool-settings` answers 503
      `tool_settings_store_not_configured`.
    identity_resolver: Optional canonical account identity resolver shared by
      interactive, control, and autonomous sessions.
    mcp_user_key_lookup: Application lookup for the exact MCP key passed into
      an autonomous child's narrowed credential environment.
    audit_hmac_secret_resolver: Callback returning the approval-audit HMAC
      secret bytes. Defaults to agent_gateway's environment-backed resolver.
    audit_hmac_key_id_resolver: Callback returning the approval-audit HMAC key
      id. Defaults to agent_gateway's environment-backed resolver.
    tool_input_redactor: Optional app-specific redactor used before approval
      audit persistence. Package consumers can omit this; arguments are copied
      without redaction when no app policy is provided.
    log_name: Logger name for the server.
    prefix: Route prefix, usually `/api`.
  """

  auth_manager: Optional[AuthManager] = None
  default_provider: ModelProvider | None = None
  jwt_secret: str = field(default_factory=lambda: secrets.token_hex(32))
  session_ttl: int = 3600
  valid_api_keys: Set[str] = field(default_factory=set)
  cors_origins: List[str] = field(default_factory=lambda: ["http://localhost:3002"])
  cors_allow_headers: List[str] = field(
    default_factory=lambda: [
      "Authorization",
      "Content-Type",
      COMMERCIAL_CLAIM_HEADER,
      COMMERCIAL_WORK_AUTHORIZATION_HEADER,
      *_AGENT_API_CLAIM_HEADERS.values(),
    ]
  )
  cors_allow_methods: List[str] = field(
    default_factory=lambda: [
      "GET",
      "POST",
      "PUT",
      "DELETE",
      "PATCH",
      "OPTIONS",
    ]
  )
  tenant_id: str | None = None
  allow_service_credentials_for_interactive: bool = False
  credentials_resolver: CredentialsResolver | None = None
  dispatch_scope_validator: DispatchScopeValidator | None = None
  commercial_work_start_gate: "CommercialWorkStartGate | None" = None
  mcp_client: Optional[McpClientManager] = None
  mcp_meta_inject_servers: frozenset[str] | None = None
  tool_registration_catalog: Any | None = None
  tool_policy_implementations: Any | None = None
  server_policy: Any | None = None
  redaction_context_factory: Callable[[Any], object | None] | None = None
  sdk_config: AgentSDKConfig | None = None
  compaction_trigger: int | None = None
  compaction_instructions: str | None = None
  model_registry: ProductModelRegistry | None = None
  model_selection_policy: ProductModelSelectionPolicy | None = None
  model_preference_store: ModelPreferenceStore | None = None
  service_provider_handles: Mapping[str, CredentialHandle] = field(default_factory=dict)
  service_auth_config_resolver: ServiceAuthConfigResolver | None = None
  service_admission: ServiceAdmissionCheck | None = None
  capability_adapter_resolver: CapabilityAdapterResolver | None = None
  autonomous_capability_binding_resolver: (
    AutonomousCapabilityBindingResolver | None
  ) = None
  autonomous_selection_policy: ProductModelSelectionPolicy | None = None
  autonomous_skill_admission_policy_resolver: (
    AutonomousSkillAdmissionPolicyResolver | None
  ) = None
  autonomous_launch_prewarm: Callable[[str | None], None] | None = None
  # The jobs database the product mounts, resolved once at gateway start by its owner. The
  # autonomous registry hands it, with its own run store, to each child as parent-only authority.
  jobs_store_path: Path | None = None
  claim_signing_authority: GatewayClaimSigningAuthority | None = None
  channel_profile_allowlist: Mapping[str, frozenset[str]] | None = None
  build_chat_runtime: Optional[BuildChatRuntime] = None
  selected_content_admitter: SelectedContentAdmitter | None = None
  on_event: Optional[Callable[..., Any]] = None
  on_tool_result: Optional[Callable[..., Any]] = None
  on_client_tool_result: Optional[Callable[..., Any]] = None
  on_usage: Optional[Callable[..., Any]] = None
  on_tool_timing: Optional[Callable[..., Any]] = None
  on_session_created: Optional[Callable[[GatewaySession, str, ChatInitRequest], None]] = None
  session_resume_resolver: SessionResumeResolver | None = None
  on_startup: Optional[Callable[..., Any]] = None
  on_shutdown: Optional[Callable[..., Any]] = None
  transcript_dir: Optional[Path] = None
  transcript_retention_days: int = 0
  retention_sweeper: ScheduledRetentionSweeper | None = None
  control_skills_dir: Optional[Path] = None
  control_skill_catalog: ControlSkillCatalog | None = None
  control_profile_names_provider: ControlProfileNamesProvider | None = None
  control_profile_loader: ControlProfileLoader | None = None
  skill_application: object | None = None
  batch_backend: BatchBackend | None = None
  operator_schedule_backend: OperatorScheduleBackend | None = None
  tool_settings_store_for: ToolSettingsStoreFor | None = None
  identity_resolver: Callable[..., Any] | None = None
  mcp_user_key_lookup: Callable[..., dict[str, Any] | None] | None = None
  audit_hmac_secret_resolver: Callable[[], bytes] = get_audit_hmac_secret
  audit_hmac_key_id_resolver: Callable[[], str] = get_audit_hmac_key_id
  tool_input_redactor: Optional[Callable[..., dict[str, Any]]] = None
  log_name: str = "gateway"
  prefix: str = "/api"
  autonomous_api_dir: Path | None = None
  approval_continuation_owner: ApprovalContinuationOwner | None = None
  root_continue_hook: RootContinueHook | None = None
  workflow_continue_hook: WorkflowContinueHook | None = None
  child_continue_hook: ChildContinueHook | None = None
