from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
import hashlib
import hmac
import inspect
import json
import re
import sqlite3
from typing import Any, Literal, Protocol, get_args
from urllib.parse import urlsplit

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa, utils as asym_utils

from .approval_policy import (
  MONEY_BOUNDARY_TOOL_CLASSES,
  ApprovalConstraint,
  ApprovalDecision,
  ApprovalPolicyMode,
  ApprovalPolicySetting,
  ApprovalRequest,
  ApprovalRequestPayload,
  RunContext,
  parse_approval_policy_mode,
)
from hank_model_transport.policy_imports import (
  load_server_policy_module,
  resolve_effective_role,
  resolve_server_policy_tool_class,
)

from .witness_instance import WitnessKind, witness_kind
from .run_settings import RunSettingsError

# A money call (class ``irreversible``) runs only on a claim its owner's
# decision left; a call that names none is refused by this name before
# anything is sent, at the dispatcher and at the SDK runner's permission check.
MONEY_CALL_WITHOUT_CAPTURED_APPROVAL = "money_call_without_captured_approval"


class ApprovalSettingsPinError(RuntimeError):
  """A run carries no launch approval settings, so it cannot start or resume."""


class ApprovalSettingsUnbound(RuntimeError):
  """A decision ran outside any entry that bound its tenant's approval policy."""


@dataclass(frozen=True)
class ApprovalSettings:
  """The approval setting one decision reads, from the one owner."""

  approval_policy: ApprovalPolicyMode

  def record(self) -> dict[str, object]:
    """The form a launch or a persisted run carries across a process."""

    return {"approval_policy": self.approval_policy}

  @classmethod
  def from_record(cls, record: Mapping[str, object]) -> ApprovalSettings:
    """Parse a carried record; unknown keys and modes are refused."""

    if set(record) != {"approval_policy"}:
      raise RunSettingsError(f"approval settings record keys: {sorted(record)}")
    return cls(parse_approval_policy_mode(record["approval_policy"], error=RunSettingsError))


# Every entry binds once: an interactive turn, the tool door and an approval
# continuation bind the tenant's row from the approval store; a headless run
# binds the record it took at launch and keeps it for its whole life. There is
# no unbound reading: a decision with nothing bound is an error at this owner.
_pinned: ContextVar[ApprovalSettings | None] = ContextVar(
  "approval_settings_pin", default=None,
)


def current_approval_settings() -> ApprovalSettings:
  """The value the current entry bound; raises when no entry bound one."""

  pinned = _pinned.get()
  if pinned is None:
    raise ApprovalSettingsUnbound(
      "no approval policy is bound: this decision ran outside every entry that binds one "
      "(a chat turn, the tool door, an approval continuation, a headless launch or run), so "
      "the entry that started it did not bind its tenant's setting"
    )
  return pinned


def bound_approval_settings() -> ApprovalSettings | None:
  """What an enclosing entry bound, for an entry that may run nested in another."""

  return _pinned.get()


@contextmanager
def pin_approval_settings(settings: ApprovalSettings) -> Iterator[ApprovalSettings]:
  """Bind the approval setting for one turn or run."""

  token = _pinned.set(settings)
  try:
    yield settings
  finally:
    _pinned.reset(token)


class ApprovalPolicyReader(Protocol):
  async def get_approval_policy(self, *, tenant_storage_id: str) -> ApprovalPolicySetting: ...


async def tenant_approval_settings(
  store: ApprovalPolicyReader | None, tenant_storage_id: str, *, entry: str,
) -> ApprovalSettings:
  """The tenant's row through the store port, read once at ``entry``.

  A store that cannot answer raises its own error, and an entry that reaches
  no store cannot read the setting: either refuses the entry.
  """

  if store is None:
    raise ApprovalSettingsUnbound(
      f"{entry} reaches no approval store, so the approval policy of tenant "
      f"{tenant_storage_id!r} cannot be read"
    )
  try:
    setting = await store.get_approval_policy(tenant_storage_id=tenant_storage_id)
  except sqlite3.OperationalError as exc:
    from .approval_store import classify_approval_store_operational_error

    raise classify_approval_store_operational_error(exc) from exc
  return ApprovalSettings(setting.approval_policy)


@asynccontextmanager
async def launching_for_owner(
  store: ApprovalPolicyReader | None, owner_user_id: str, *, entry: str,
) -> AsyncIterator[ApprovalSettings]:
  """The one way a launch with no turn around it binds: its owner's row.

  The control door's dispatch and resume, a schedule fire and a batch dispatch
  read the run owner's row from the gateway's approval store here and bind it
  for the launch, which stores that copy on the run.
  """

  settings = await tenant_approval_settings(store, owner_user_id, entry=entry)
  with pin_approval_settings(settings):
    yield settings


# Registered effects that never need a human on their own: `support` is the
# read-support effect (file/memory/doc/web reads); `preview` is deliberately
# absent because it produces a proposal or artifact, so a careful run asks.
_NO_CARD_CLASSES = frozenset({"read", "pure_transform", "support"})


def approval_requires_human(
  tool_class: str,
  approval_constraint: ApprovalConstraint,
  settings: ApprovalSettings,
) -> bool:
  """The class decision shared by dispatch admission and durable decisions.

  A ``fresh_human_owner`` request keeps its frozen human authority under every
  setting. A live order or a cancel asks under every setting and policy mode;
  ``ask_all`` also asks for every other class outside the read-like ones.
  """

  if approval_constraint == "fresh_human_owner":
    return True
  if tool_class in MONEY_BOUNDARY_TOOL_CLASSES:
    return True
  return settings.approval_policy == "ask_all" and tool_class not in _NO_CARD_CLASSES


def needs_human_approval(
  tool_class: str,
  approval_constraint: ApprovalConstraint = "standard",
) -> bool:
  """Read the operator settings in one place, then apply the pure class rule."""

  return approval_requires_human(
    tool_class, approval_constraint, current_approval_settings(),
  )


def resolve_approval_class(
  tool_name: str,
  *,
  policy_tool_name: str | None = None,
  runtime_server: str | None = None,
) -> str:
  """The registered class the owner decides on: local effect, else MCP class.

  A name the local registration does not own is an MCP tool; with no bound
  host policy there is no registry to ask and the MCP resolver answers.
  """

  policy_module = load_server_policy_module()
  if policy_module is not None and not runtime_server:
    local_effect = policy_module.get_local_tool_registration_effect(
      policy_tool_name or tool_name,
    )
    if local_effect is not None:
      return local_effect
  return resolve_server_policy_tool_class(
    tool_name,
    policy_tool_name=policy_tool_name,
    runtime_server=runtime_server,
  )


def approval_constraint_for_mode(approval_mode: str | None) -> ApprovalConstraint:
  """The request constraint a registered approval mode states.

  A registration whose approval mode is ``always`` says the tool's call is its
  owner's alone: it asks under every setting and only the vote of the user the
  call acts for executes it. Any other mode, or no registration, leaves the
  call to the class rule.
  """

  return "fresh_human_owner" if approval_mode == "always" else "standard"


def resolve_approval_constraint(
  tool_name: str,
  *,
  policy_tool_name: str | None = None,
  runtime_server: str | None = None,
) -> ApprovalConstraint:
  """The registered constraint the owner decides on, read beside the class.

  The host policy answers for any tool its registration knows, local or MCP
  (an MCP tool is identified by the runtime server or, failing that, the server
  policy that owns its name). A tool no registration owns, or a call with no
  bound host policy, is ``standard``.
  """

  policy_module = load_server_policy_module()
  if policy_module is None:
    return "standard"
  return approval_constraint_for_mode(
    policy_module.get_tool_registration_approval_mode(
      policy_tool_name or tool_name,
      runtime_server=runtime_server,
    ),
  )


def requires_approval(
  tool_name: str,
  tool_input: dict[str, Any] | None = None,
  qualifier: str = "",
) -> bool:
  """Owner callback for name-based dependency-injection callers."""

  _ = tool_input, qualifier
  return needs_human_approval(
    resolve_approval_class(tool_name),
    resolve_approval_constraint(tool_name),
  )


class SingleUserApprovalPolicy:
  """The one owner of which classes need a human, for every channel.

  The approve-all default asks only at the money boundary, which no setting
  waives. Careful runs may select ask-all for
  other writes. Reads and pure transforms, including code execution, need no
  card in any mode; containment belongs to the backend.
  """

  policy_id = "single-user"
  policy_version = "6"

  def __init__(self, *, store: Any | None = None) -> None:
    self._store = store
    try:
      source = inspect.getsource(type(self))
    except Exception:
      source = type(self).__name__
    self.policy_bundle_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()

  async def decide(
    self,
    *,
    payload: ApprovalRequestPayload,
    request: ApprovalRequest,
    run_context: RunContext,
  ) -> ApprovalDecision:
    _ = payload, run_context
    # An approval whose constraint is unknown (a row from before the column)
    # never executes (money, integrity): it is denied here and the agent
    # replans for a fresh approval.
    if request.approval_constraint == "legacy_unknown":
      return ApprovalDecision(
        outcome="auto_deny",
        reason="Approval constraint is unknown; replan and obtain a fresh approval",
        allow_persistent_grant=False,
        policy_id=self.policy_id,
        policy_version=self.policy_version,
      )
    # Fresh-owner requests retain their frozen human authority under every setting.
    if needs_human_approval(request.tool_class, request.approval_constraint):
      _class_reasons = {
        "state_write": "Saving or changing data requires your approval",
        "preview": "This step requires your approval before running",
        "irreversible": "This action cannot be undone and requires your approval",
      }
      return ApprovalDecision(
        outcome="request_user_approval",
        reason=(
          "Exact promotion requires a fresh decision by its frozen owner"
          if request.approval_constraint == "fresh_human_owner"
          else _class_reasons.get(
            request.tool_class,
            "This step requires your approval before running",
          )
        ),
        allow_persistent_grant=False,
        policy_id=self.policy_id,
        policy_version=self.policy_version,
      )
    return ApprovalDecision(
      outcome="auto_approve",
      reason="The operator approval policy requires no human decision for this class",
      allow_persistent_grant=False,
      policy_id=self.policy_id,
      policy_version=self.policy_version,
    )

  async def on_resolve(self, *, request: ApprovalRequest) -> None:
    return None

  async def revoke_persistent_grant(self, *, grant_id: str, reason: str) -> None:
    _ = reason
    if self._store is not None:
      await self._store.revoke_persistent_grant(grant_id)

  def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
    """Only the `owner` role may approve a live order.

    An order spends money in the owner's brokerage account; an `invite`
    collaborator shares the research desk, not that account, so its vote on an
    `irreversible` call is refused. Other classes retain their run's role authority.
    """

    if tool_class in MONEY_BOUNDARY_TOOL_CLASSES:
      return resolve_effective_role(decider_role) == "owner"
    return True


#: The refusal's `code`: an order was approved (or a trade decision recorded) by a session
#: that is not a fresh web sign-in or states a non-Google sign-in method.
ORDER_DECISION_REQUIRES_SIGNED_IN_PERSON = "order_decision_requires_signed_in_person"


def signed_in_person_may_decide(
  *, tool_class: str, approving: bool, signed_in_person: bool,
  sign_in_method: str | None = None,
  witness_order: WitnessKind | None = None,
  witness_instance: WitnessKind | None = None,
) -> bool:
  """Whether the deciding session may cast this decision on a call of `tool_class`.

  Approving a live order (a class at the money boundary) needs the session's
  `signed_in_person`: a roster key rests in a file a process under the user's login
  can read, so no connection approves an order, at any level.
  When Risk states a sign-in method, only Google may approve at this boundary, with one
  exception: a `development` sign-in may approve when `witness_order` names a kind, which
  only `money_confirmation.witness_order_on_its_instance` computes (every instruction of
  the call was served by Risk as a practice order and the keeper was started with the
  router's `--risk-practice-broker`, or every one as an order for a proven paper account
  and the keeper was started with `--risk-paper-broker`). `unknown` is refused whatever
  the order.
  An absent claim retains the existing signed-in-person verdict, except at a keeper started
  as a paper instance (`witness_instance`, the approval store's `witness_instance()`): a
  real broker is reachable there, so a session that states no method approves nothing at
  this boundary. A keeper that cannot be read answers no start fact; such a keeper records
  no vote either, so the approval does not complete.
  Every other decision, and every denial, is open to any human caller. Recording a
  trade decision is approving an order: its door asks with `approving=True` and the
  money class. This sits beside `SingleUserApprovalPolicy.role_authorized_for_class`,
  the owner-role rule it extends.
  """

  if approving and tool_class in MONEY_BOUNDARY_TOOL_CLASSES:
    if not signed_in_person:
      return False
    if sign_in_method == "google":
      return True
    if sign_in_method is None:
      return witness_kind(witness_instance) != "paper"
    return sign_in_method == "development" and witness_kind(witness_order) is not None
  return True


# ---------------------------------------------------------------------------
# Per-order WebAuthn passkey verification & ceremony rules
# (docs/design/a-per-order-passkey-confirms-each-live-order-2026-11-13.md).
# Pure Layer-1 cryptographic and input-boundary owner: zero I/O, zero api.* imports.
# ---------------------------------------------------------------------------

ORDER_DECISION_REQUIRES_PASSKEY = "order_decision_requires_passkey"
PASSKEY_ASSERTION_REFUSED = "passkey_assertion_refused"
PASSKEY_REGISTRATION_REFUSED = "passkey_registration_refused"
PASSKEY_REQUIRES_SIGNED_IN_PERSON = "passkey_requires_signed_in_person"
PASSKEY_STEP_UP_REQUIRED = "passkey_step_up_required"
PASSKEY_UNKNOWN_CREDENTIAL = "passkey_unknown_credential"

PasskeyErrorCode = Literal[
  "order_decision_requires_passkey",
  "passkey_assertion_refused",
  "passkey_registration_refused",
  "passkey_requires_signed_in_person",
  "passkey_step_up_required",
  "passkey_unknown_credential",
]
PASSKEY_ERROR_CODES: frozenset[str] = frozenset(get_args(PasskeyErrorCode))

DecisionKind = Literal["person_on_the_spot", "standing_instruction"]
DECISION_KINDS: frozenset[str] = frozenset(get_args(DecisionKind))

PasskeyAlgorithm = Literal[-7, -8, -257]
PASSKEY_ALGORITHMS: frozenset[int] = frozenset({-7, -8, -257})

PasskeyCeremonyPurpose = Literal["add_vouch", "revoke"]
PASSKEY_CEREMONY_PURPOSES: frozenset[str] = frozenset(get_args(PasskeyCeremonyPurpose))

PasskeyRegistrationMode = Literal["R1", "R2"]
PASSKEY_REGISTRATION_MODES: frozenset[str] = frozenset(get_args(PasskeyRegistrationMode))

PasskeyTransport = Literal["usb", "nfc", "ble", "smart-card", "hybrid", "internal"]
PASSKEY_TRANSPORTS: frozenset[str] = frozenset(get_args(PasskeyTransport))

PASSKEY_CEREMONY_TTL_SECONDS = 120
PASSKEY_VOUCH_TICKET_TTL_SECONDS = 120
PASSKEY_REGISTER_CEREMONY_TTL_SECONDS = 300
PASSKEY_REAUTH_MAX_AGE_SECONDS = 300
PASSKEY_REAUTH_CLOCK_SKEW_SECONDS = 5
PASSKEY_R2_HOLD_SECONDS = 86_400

_B64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_CEREMONY_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_ASSERTION_INPUT_KEYS = frozenset({
  "credential_id",
  "authenticator_data",
  "client_data_json",
  "signature",
})
_REGISTRATION_REQUIRED_KEYS = frozenset({
  "ceremony_id",
  "credential_id",
  "attestation_object",
  "client_data_json",
})
_REGISTRATION_OPTIONAL_KEYS = frozenset({"label", "transports"})
_CLIENT_DATA_REQUIRED_KEYS = frozenset({"type", "challenge", "origin"})
_CLIENT_DATA_ALLOWED_KEYS = _CLIENT_DATA_REQUIRED_KEYS | frozenset({
  "crossOrigin",
  "topOrigin",
  "tokenBinding",
})
_TOKEN_BINDING_STATUSES = frozenset({"present", "supported", "not-supported"})
_FLAG_UP = 0x01
_FLAG_UV = 0x04
_FLAG_BE = 0x08
_FLAG_BS = 0x10
_FLAG_AT = 0x40
_FLAG_ED = 0x80
_MAX_CREDENTIAL_ID_BYTES = 1023
_MAX_CLIENT_DATA_BYTES = 16_384
_MAX_ATTESTATION_BYTES = 65_536
_MAX_AUTH_DATA_BYTES = 8_192
_MAX_SIGNATURE_BYTES = 1_024
_MAX_CBOR_DEPTH = 8


class PasskeyError(ValueError):
  """A refusal of passkey ceremony or assertion verification, by closed code only.

  Never echoes any request value, credential id, challenge, origin, or user input.
  """

  def __init__(self, code: PasskeyErrorCode) -> None:
    if type(code) is not str or code not in PASSKEY_ERROR_CODES:
      raise ValueError("unsupported passkey error code")
    self.code: PasskeyErrorCode = code
    super().__init__(f"passkey: {code}")


def encode_b64url_unpadded(raw: bytes) -> str:
  if type(raw) is not bytes:
    raise TypeError("expected bytes")
  return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def decode_b64url_strict(
  value: object,
  *,
  max_bytes: int,
  error_code: PasskeyErrorCode,
) -> tuple[str, bytes]:
  if (
    type(value) is not str
    or not value
    or len(value) % 4 == 1
    or _B64URL_RE.fullmatch(value) is None
  ):
    raise PasskeyError(error_code)
  padded = value + ("=" * ((4 - (len(value) % 4)) % 4))
  try:
    decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
  except Exception:
    raise PasskeyError(error_code) from None
  if (
    not decoded
    or len(decoded) > max_bytes
    or encode_b64url_unpadded(decoded) != value
  ):
    raise PasskeyError(error_code)
  return value, decoded


def parse_decision_kind(value: object, *, field: str) -> DecisionKind | None:
  if value is None:
    return None
  if value == "person_on_the_spot" and type(value) is str:
    return "person_on_the_spot"
  if value == "standing_instruction" and type(value) is str:
    return "standing_instruction"
  raise ValueError(f"{field} is not a supported decision_kind")


def reauth_is_fresh(reauth_at: object, *, now_epoch_seconds: int) -> bool:
  """Bounded fresh web re-authentication: -5 <= keeper_now - reauth_at <= 300."""
  if type(reauth_at) is not int or type(now_epoch_seconds) is not int:
    return False
  age = now_epoch_seconds - reauth_at
  return -PASSKEY_REAUTH_CLOCK_SKEW_SECONDS <= age <= PASSKEY_REAUTH_MAX_AGE_SECONDS


def _canonical_origin(origin: object) -> str:
  if type(origin) is not str or not origin or origin != origin.strip() or origin.endswith("/"):
    raise ValueError("passkey origin must be a canonical origin without trailing slash")
  parts = urlsplit(origin)
  if parts.path or parts.query or parts.fragment or parts.username or parts.password:
    raise ValueError("passkey origin must carry scheme and host[:port] only")
  host = parts.hostname
  if host is None or parts.netloc != parts.netloc.lower() or parts.scheme != parts.scheme.lower():
    raise ValueError("passkey origin must use lowercase scheme and host")
  if parts.scheme == "https":
    return origin
  if parts.scheme == "http" and host in {"localhost", "127.0.0.1"}:
    return origin
  raise ValueError("passkey origin must be https or localhost http")


@dataclass(frozen=True, kw_only=True)
class PasskeyRpConfig:
  """Deployment-owned relying-party configuration at the keeper.

  `rp_id` and `allowed_origins` come exclusively from keeper configuration,
  never from request bodies, CORS lists, or stored tool arguments.
  """

  rp_id: str
  allowed_origins: frozenset[str]
  user_handle_secret: bytes

  def __post_init__(self) -> None:
    if (
      type(self.rp_id) is not str
      or not self.rp_id
      or self.rp_id != self.rp_id.strip().lower()
      or any(ch in self.rp_id for ch in ("/", ":", " ", "\t", "\n", "\r", "\x00"))
    ):
      raise ValueError("rp_id must be a canonical lowercase hostname")
    if isinstance(self.allowed_origins, (set, list, tuple)):
      origins = frozenset(_canonical_origin(item) for item in self.allowed_origins)
      object.__setattr__(self, "allowed_origins", origins)
    elif type(self.allowed_origins) is frozenset:
      for item in self.allowed_origins:
        _canonical_origin(item)
    else:
      raise ValueError("allowed_origins must be a non-empty collection of canonical origins")
    if not self.allowed_origins:
      raise ValueError("allowed_origins must not be empty")
    if type(self.user_handle_secret) is not bytes or len(self.user_handle_secret) < 16:
      raise ValueError("user_handle_secret must be at least 16 raw bytes")

  @property
  def rp_id_hash(self) -> bytes:
    return hashlib.sha256(self.rp_id.encode("utf-8")).digest()

  def opaque_user_handle(self, risk_user_id: str) -> bytes:
    if type(risk_user_id) is not str or not risk_user_id:
      raise ValueError("risk_user_id must be a non-empty string")
    return hmac.new(
      self.user_handle_secret,
      f"hank-passkey-user-v1:{risk_user_id}".encode("utf-8"),
      hashlib.sha256,
    ).digest()


DEFAULT_LOCAL_PASSKEY_ORIGINS: frozenset[str] = frozenset({
  "http://localhost:3000",
  "http://localhost:3010",
  "http://localhost:3810",
  "http://localhost:5173",
  "http://localhost:8000",
  "http://localhost:8010",
  "https://localhost:3002",
  "https://localhost:8010",
  "http://127.0.0.1:3000",
  "http://127.0.0.1:3010",
  "http://127.0.0.1:3810",
  "http://127.0.0.1:8000",
  "http://127.0.0.1:8010",
})


def resolve_passkey_rp_config(
  environ: Mapping[str, str],
  *,
  audit_hmac_secret: bytes,
) -> PasskeyRpConfig:
  """Build deployment-owned ``PasskeyRpConfig`` from environment and keeper secret.

  Defaults to ``localhost`` with standard local web/taskpane origins when
  ``HANK_PASSKEY_RP_ID`` is unset; in production set ``HANK_PASSKEY_RP_ID``
  (and optionally ``HANK_PASSKEY_ALLOWED_ORIGINS`` as a comma-separated list).
  """
  rp_id = (environ.get("HANK_PASSKEY_RP_ID") or "localhost").strip().lower()
  raw_origins = (environ.get("HANK_PASSKEY_ALLOWED_ORIGINS") or "").strip()
  if raw_origins:
    origins = frozenset(item.strip() for item in raw_origins.split(",") if item.strip())
  elif rp_id == "localhost":
    origins = DEFAULT_LOCAL_PASSKEY_ORIGINS
  else:
    origins = frozenset({f"https://{rp_id}"})
  user_handle_secret = hmac.new(
    audit_hmac_secret,
    b"hank-passkey-user-handle-v1",
    hashlib.sha256,
  ).digest()
  return PasskeyRpConfig(
    rp_id=rp_id,
    allowed_origins=origins,
    user_handle_secret=user_handle_secret,
  )


@dataclass(frozen=True, kw_only=True)
class PasskeyAssertionInput:
  """Parsed WebAuthn assertion envelope (`extra='forbid'`, exact base64url strings)."""

  credential_id: str
  credential_id_bytes: bytes
  authenticator_data: bytes
  client_data_json: bytes
  signature: bytes

  @classmethod
  def parse(cls, raw: object) -> PasskeyAssertionInput:
    if type(raw) is cls:
      return raw
    if not isinstance(raw, Mapping) or set(raw) != _ASSERTION_INPUT_KEYS:
      raise PasskeyError("passkey_assertion_refused")
    cred_id, cred_bytes = decode_b64url_strict(
      raw["credential_id"],
      max_bytes=_MAX_CREDENTIAL_ID_BYTES,
      error_code="passkey_assertion_refused",
    )
    _, auth_data = decode_b64url_strict(
      raw["authenticator_data"],
      max_bytes=_MAX_AUTH_DATA_BYTES,
      error_code="passkey_assertion_refused",
    )
    _, client_data = decode_b64url_strict(
      raw["client_data_json"],
      max_bytes=_MAX_CLIENT_DATA_BYTES,
      error_code="passkey_assertion_refused",
    )
    _, sig = decode_b64url_strict(
      raw["signature"],
      max_bytes=_MAX_SIGNATURE_BYTES,
      error_code="passkey_assertion_refused",
    )
    return cls(
      credential_id=cred_id,
      credential_id_bytes=cred_bytes,
      authenticator_data=auth_data,
      client_data_json=client_data,
      signature=sig,
    )

  def matches_stored_bytes(
    self,
    *,
    credential_id: str | None,
    authenticator_data: bytes | None,
    client_data_json: bytes | None,
    signature: bytes | None,
  ) -> bool:
    if (
      type(credential_id) is not str
      or type(authenticator_data) is not bytes
      or type(client_data_json) is not bytes
      or type(signature) is not bytes
    ):
      return False
    return (
      hmac.compare_digest(self.credential_id.encode("ascii"), credential_id.encode("ascii"))
      and hmac.compare_digest(self.authenticator_data, authenticator_data)
      and hmac.compare_digest(self.client_data_json, client_data_json)
      and hmac.compare_digest(self.signature, signature)
    )


@dataclass(frozen=True, kw_only=True)
class PasskeyRegistrationInput:
  """Parsed WebAuthn registration envelope (`extra='forbid'`, zero silent fallbacks)."""

  ceremony_id: str
  credential_id: str
  credential_id_bytes: bytes
  attestation_object: bytes
  client_data_json: bytes
  label: str
  transports: tuple[PasskeyTransport, ...]

  @classmethod
  def parse(cls, raw: object) -> PasskeyRegistrationInput:
    if type(raw) is cls:
      return raw
    if not isinstance(raw, Mapping):
      raise PasskeyError("passkey_registration_refused")
    keys = set(raw)
    if not (_REGISTRATION_REQUIRED_KEYS <= keys <= (_REGISTRATION_REQUIRED_KEYS | _REGISTRATION_OPTIONAL_KEYS)):
      raise PasskeyError("passkey_registration_refused")
    ceremony_id = raw["ceremony_id"]
    if type(ceremony_id) is not str or _CEREMONY_ID_RE.fullmatch(ceremony_id) is None:
      raise PasskeyError("passkey_registration_refused")
    cred_id, cred_bytes = decode_b64url_strict(
      raw["credential_id"],
      max_bytes=_MAX_CREDENTIAL_ID_BYTES,
      error_code="passkey_registration_refused",
    )
    _, attestation_bytes = decode_b64url_strict(
      raw["attestation_object"],
      max_bytes=_MAX_ATTESTATION_BYTES,
      error_code="passkey_registration_refused",
    )
    _, client_data = decode_b64url_strict(
      raw["client_data_json"],
      max_bytes=_MAX_CLIENT_DATA_BYTES,
      error_code="passkey_registration_refused",
    )
    if "label" in raw:
      label = raw["label"]
      if (
        type(label) is not str
        or not label
        or label != label.strip()
        or len(label) > 128
        or "\x00" in label
      ):
        raise PasskeyError("passkey_registration_refused")
    else:
      label = "Passkey"
    if "transports" in raw:
      raw_transports = raw["transports"]
      if not isinstance(raw_transports, (list, tuple)):
        raise PasskeyError("passkey_registration_refused")
      seen_transports: list[PasskeyTransport] = []
      for item in raw_transports:
        if type(item) is not str or item not in PASSKEY_TRANSPORTS:
          raise PasskeyError("passkey_registration_refused")
        typed_transport: PasskeyTransport = item  # type: ignore[assignment]
        if typed_transport not in seen_transports:
          seen_transports.append(typed_transport)
      transports = tuple(sorted(seen_transports))
    else:
      transports = ()
    return cls(
      ceremony_id=ceremony_id,
      credential_id=cred_id,
      credential_id_bytes=cred_bytes,
      attestation_object=attestation_bytes,
      client_data_json=client_data,
      label=label,
      transports=transports,
    )


@dataclass(frozen=True, kw_only=True)
class VerifiedPasskeyRegistration:
  credential_id: str
  public_key_cose: bytes
  alg: PasskeyAlgorithm
  sign_count: int
  aaguid: str
  label: str
  transports: tuple[PasskeyTransport, ...]


@dataclass(frozen=True, kw_only=True)
class VerifiedPasskeyAssertion:
  credential_id: str
  sign_count: int
  authenticator_data: bytes
  client_data_json: bytes
  signature: bytes


@dataclass(frozen=True, kw_only=True)
class VerifiedPasskeyEvidence:
  """Verified passkey evidence persisted by the keeper for downstream readers."""

  credential_id: str
  decision_kind: DecisionKind
  authenticator_data: bytes
  client_data_json: bytes
  signature: bytes
  decided_at: datetime


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
  out: dict[str, Any] = {}
  for key, value in pairs:
    if key in out:
      raise ValueError("duplicate clientDataJSON key")
    out[key] = value
  return out


def _reject_non_json_constant(_value: str) -> Any:
  raise ValueError("non-JSON constant")


def _verify_client_data_json(
  client_data_bytes: bytes,
  *,
  expected_type: Literal["webauthn.get", "webauthn.create"],
  expected_challenge: bytes,
  allowed_origins: frozenset[str],
  error_code: PasskeyErrorCode,
) -> None:
  if type(expected_challenge) is not bytes or len(expected_challenge) != 32:
    raise PasskeyError(error_code)
  try:
    parsed = json.loads(
      client_data_bytes.decode("utf-8", errors="strict"),
      object_pairs_hook=_reject_duplicate_json_keys,
      parse_constant=_reject_non_json_constant,
    )
  except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
    raise PasskeyError(error_code) from None
  if not isinstance(parsed, dict):
    raise PasskeyError(error_code)
  keys = set(parsed)
  if not (_CLIENT_DATA_REQUIRED_KEYS <= keys <= _CLIENT_DATA_ALLOWED_KEYS):
    raise PasskeyError(error_code)
  ceremony_type = parsed["type"]
  challenge_text = parsed["challenge"]
  origin = parsed["origin"]
  if (
    type(ceremony_type) is not str
    or ceremony_type != expected_type
    or type(challenge_text) is not str
    or type(origin) is not str
  ):
    raise PasskeyError(error_code)
  expected_challenge_b64 = encode_b64url_unpadded(expected_challenge)
  if not hmac.compare_digest(
    challenge_text.encode("utf-8", "surrogatepass"),
    expected_challenge_b64.encode("ascii"),
  ):
    raise PasskeyError(error_code)
  if origin not in allowed_origins:
    raise PasskeyError(error_code)
  if "crossOrigin" in parsed and parsed["crossOrigin"] is not False:
    raise PasskeyError(error_code)
  if "topOrigin" in parsed:
    raise PasskeyError(error_code)
  if "tokenBinding" in parsed:
    tb = parsed["tokenBinding"]
    if not isinstance(tb, dict) or not ({"status"} <= set(tb) <= {"status", "id"}):
      raise PasskeyError(error_code)
    if type(tb["status"]) is not str or tb["status"] not in _TOKEN_BINDING_STATUSES:
      raise PasskeyError(error_code)
    if "id" in tb and (type(tb["id"]) is not str or not tb["id"]):
      raise PasskeyError(error_code)


def _cbor_head(major: int, arg: int) -> bytes:
  prefix = major << 5
  if arg < 24:
    return bytes((prefix | arg,))
  if arg <= 0xFF:
    return bytes((prefix | 24, arg))
  if arg <= 0xFFFF:
    return bytes((prefix | 25,)) + arg.to_bytes(2, "big")
  if arg <= 0xFFFFFFFF:
    return bytes((prefix | 26,)) + arg.to_bytes(4, "big")
  if arg <= 0xFFFFFFFFFFFFFFFF:
    return bytes((prefix | 27,)) + arg.to_bytes(8, "big")
  raise ValueError("CBOR integer argument exceeds 64 bits")


def cbor_encode_canonical(value: object) -> bytes:
  """Encode a CBOR value using CTAP2 / RFC 8949 canonical encoding."""
  if value is False:
    return b"\xf4"
  if value is True:
    return b"\xf5"
  if value is None:
    return b"\xf6"
  if type(value) is int:
    if value >= 0:
      return _cbor_head(0, value)
    return _cbor_head(1, -1 - value)
  if type(value) is bytes:
    return _cbor_head(2, len(value)) + value
  if type(value) is str:
    encoded = value.encode("utf-8")
    return _cbor_head(3, len(encoded)) + encoded
  if isinstance(value, (list, tuple)):
    return _cbor_head(4, len(value)) + b"".join(cbor_encode_canonical(item) for item in value)
  if isinstance(value, Mapping):
    encoded_pairs = [
      (cbor_encode_canonical(k), cbor_encode_canonical(v))
      for k, v in value.items()
    ]
    encoded_pairs.sort(key=lambda pair: (len(pair[0]), pair[0]))
    if len({pair[0] for pair in encoded_pairs}) != len(encoded_pairs):
      raise ValueError("duplicate CBOR map key")
    return _cbor_head(5, len(encoded_pairs)) + b"".join(k + v for k, v in encoded_pairs)
  raise TypeError(f"unsupported CBOR value type: {type(value).__name__}")


def _cbor_read_arg(buf: bytes, offset: int, info: int) -> tuple[int, int]:
  if info < 24:
    return info, offset
  widths = {24: 1, 25: 2, 26: 4, 27: 8}
  width = widths.get(info)
  if width is None or offset + width > len(buf):
    raise ValueError("invalid or truncated CBOR argument")
  return int.from_bytes(buf[offset : offset + width], "big"), offset + width


def _cbor_decode_from(buf: bytes, offset: int, *, depth: int = 0) -> tuple[Any, int]:
  if depth > _MAX_CBOR_DEPTH or offset >= len(buf):
    raise ValueError("truncated or overly nested CBOR")
  initial = buf[offset]
  major = initial >> 5
  info = initial & 0x1F
  arg, pos = _cbor_read_arg(buf, offset + 1, info)
  if major == 0:
    return arg, pos
  if major == 1:
    return -1 - arg, pos
  if major == 2:
    if pos + arg > len(buf):
      raise ValueError("truncated CBOR byte string")
    return buf[pos : pos + arg], pos + arg
  if major == 3:
    if pos + arg > len(buf):
      raise ValueError("truncated CBOR text string")
    return buf[pos : pos + arg].decode("utf-8", errors="strict"), pos + arg
  if major == 4:
    if arg > 1024:
      raise ValueError("CBOR array exceeds limit")
    items: list[Any] = []
    for _ in range(arg):
      item, pos = _cbor_decode_from(buf, pos, depth=depth + 1)
      items.append(item)
    return items, pos
  if major == 5:
    if arg > 1024:
      raise ValueError("CBOR map exceeds limit")
    mapping: dict[Any, Any] = {}
    for _ in range(arg):
      key, pos = _cbor_decode_from(buf, pos, depth=depth + 1)
      if not isinstance(key, (int, str, bytes)) or type(key) is bool:
        raise ValueError("unsupported CBOR map key")
      if key in mapping:
        raise ValueError("duplicate CBOR map key")
      val, pos = _cbor_decode_from(buf, pos, depth=depth + 1)
      mapping[key] = val
    return mapping, pos
  if major == 7:
    if info == 20:
      return False, pos
    if info == 21:
      return True, pos
    if info == 22:
      return None, pos
  raise ValueError("unsupported CBOR major/simple value")


def _parse_and_build_cose_public_key(
  cose_map: object,
  *,
  error_code: PasskeyErrorCode,
) -> tuple[PasskeyAlgorithm, Any, bytes]:
  if not isinstance(cose_map, dict) or any(type(k) is not int for k in cose_map):
    raise PasskeyError(error_code)
  kty = cose_map.get(1)
  alg = cose_map.get(3)
  if type(kty) is not int or type(alg) is not int or alg not in PASSKEY_ALGORITHMS:
    raise PasskeyError(error_code)
  if alg == -7:
    if (
      set(cose_map) != {1, 3, -1, -2, -3}
      or kty != 2
      or cose_map[-1] != 1
      or type(cose_map[-1]) is not int
      or type(cose_map[-2]) is not bytes
      or type(cose_map[-3]) is not bytes
      or len(cose_map[-2]) != 32
      or len(cose_map[-3]) != 32
    ):
      raise PasskeyError(error_code)
    x = int.from_bytes(cose_map[-2], "big")
    y = int.from_bytes(cose_map[-3], "big")
    try:
      pub_key: Any = ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key()
    except ValueError:
      raise PasskeyError(error_code) from None
    canonical = cbor_encode_canonical({1: 2, 3: -7, -1: 1, -2: cose_map[-2], -3: cose_map[-3]})
    return -7, pub_key, canonical
  if alg == -8:
    if (
      set(cose_map) != {1, 3, -1, -2}
      or kty != 1
      or cose_map[-1] != 6
      or type(cose_map[-1]) is not int
      or type(cose_map[-2]) is not bytes
      or len(cose_map[-2]) != 32
    ):
      raise PasskeyError(error_code)
    try:
      pub_key = ed25519.Ed25519PublicKey.from_public_bytes(cose_map[-2])
    except ValueError:
      raise PasskeyError(error_code) from None
    canonical = cbor_encode_canonical({1: 1, 3: -8, -1: 6, -2: cose_map[-2]})
    return -8, pub_key, canonical
  if (
    set(cose_map) != {1, 3, -1, -2}
    or kty != 3
    or type(cose_map[-1]) is not bytes
    or type(cose_map[-2]) is not bytes
    or len(cose_map[-1]) < 256
    or cose_map[-1][0] == 0
    or len(cose_map[-2]) < 3
    or cose_map[-2][0] == 0
  ):
    raise PasskeyError(error_code)
  n_int = int.from_bytes(cose_map[-1], "big")
  e_int = int.from_bytes(cose_map[-2], "big")
  if e_int < 65537 or e_int % 2 == 0:
    raise PasskeyError(error_code)
  try:
    pub_key = rsa.RSAPublicNumbers(e_int, n_int).public_key()
  except ValueError:
    raise PasskeyError(error_code) from None
  canonical = cbor_encode_canonical({1: 3, 3: -257, -1: cose_map[-1], -2: cose_map[-2]})
  return -257, pub_key, canonical


def _verify_auth_data_header(
  auth_data: bytes,
  *,
  expected_rp_id_hash: bytes,
  require_attested_credential: bool,
  error_code: PasskeyErrorCode,
) -> tuple[int, int]:
  if len(auth_data) < 37:
    raise PasskeyError(error_code)
  rp_id_hash = auth_data[:32]
  if not hmac.compare_digest(rp_id_hash, expected_rp_id_hash):
    raise PasskeyError(error_code)
  flags = auth_data[32]
  if (flags & _FLAG_UP) == 0 or (flags & _FLAG_UV) == 0:
    raise PasskeyError(error_code)
  if (flags & _FLAG_BE) == 0 and (flags & _FLAG_BS) != 0:
    raise PasskeyError(error_code)
  has_at = (flags & _FLAG_AT) != 0
  if has_at is not require_attested_credential:
    raise PasskeyError(error_code)
  sign_count = int.from_bytes(auth_data[33:37], "big")
  return flags, sign_count


def verify_passkey_registration(
  registration: PasskeyRegistrationInput | Mapping[str, object],
  *,
  expected_challenge: bytes,
  rp_config: PasskeyRpConfig,
) -> VerifiedPasskeyRegistration:
  """Verify a `webauthn.create` registration response per §3.3a & §9."""
  parsed = PasskeyRegistrationInput.parse(registration)
  _verify_client_data_json(
    parsed.client_data_json,
    expected_type="webauthn.create",
    expected_challenge=expected_challenge,
    allowed_origins=rp_config.allowed_origins,
    error_code="passkey_registration_refused",
  )
  try:
    att_obj, end_pos = _cbor_decode_from(parsed.attestation_object, 0)
  except (UnicodeDecodeError, ValueError):
    raise PasskeyError("passkey_registration_refused") from None
  if (
    end_pos != len(parsed.attestation_object)
    or not isinstance(att_obj, dict)
    or set(att_obj) != {"fmt", "attStmt", "authData"}
  ):
    raise PasskeyError("passkey_registration_refused")
  fmt = att_obj["fmt"]
  att_stmt = att_obj["attStmt"]
  auth_data = att_obj["authData"]
  if (
    type(fmt) is not str
    or not fmt
    or not isinstance(att_stmt, dict)
    or type(auth_data) is not bytes
    or len(auth_data) > _MAX_AUTH_DATA_BYTES
  ):
    raise PasskeyError("passkey_registration_refused")
  if fmt == "none" and att_stmt != {}:
    raise PasskeyError("passkey_registration_refused")
  flags, sign_count = _verify_auth_data_header(
    auth_data,
    expected_rp_id_hash=rp_config.rp_id_hash,
    require_attested_credential=True,
    error_code="passkey_registration_refused",
  )
  if len(auth_data) < 55:
    raise PasskeyError("passkey_registration_refused")
  aaguid_hex = auth_data[37:53].hex()
  cred_len = int.from_bytes(auth_data[53:55], "big")
  if cred_len < 1 or cred_len > _MAX_CREDENTIAL_ID_BYTES or 55 + cred_len >= len(auth_data):
    raise PasskeyError("passkey_registration_refused")
  attested_cred_bytes = auth_data[55 : 55 + cred_len]
  if not hmac.compare_digest(attested_cred_bytes, parsed.credential_id_bytes):
    raise PasskeyError("passkey_registration_refused")
  try:
    cose_map, next_offset = _cbor_decode_from(auth_data, 55 + cred_len)
    if (flags & _FLAG_ED) != 0:
      ext_map, next_offset = _cbor_decode_from(auth_data, next_offset)
      if not isinstance(ext_map, dict):
        raise ValueError("extensions must be a CBOR map")
  except (UnicodeDecodeError, ValueError):
    raise PasskeyError("passkey_registration_refused") from None
  if next_offset != len(auth_data):
    raise PasskeyError("passkey_registration_refused")
  alg, _pub_key, canonical_cose = _parse_and_build_cose_public_key(
    cose_map,
    error_code="passkey_registration_refused",
  )
  return VerifiedPasskeyRegistration(
    credential_id=parsed.credential_id,
    public_key_cose=canonical_cose,
    alg=alg,
    sign_count=sign_count,
    aaguid=aaguid_hex,
    label=parsed.label,
    transports=parsed.transports,
  )


def verify_passkey_assertion(
  assertion: PasskeyAssertionInput | Mapping[str, object],
  *,
  expected_challenge: bytes,
  rp_config: PasskeyRpConfig,
  public_key_cose: bytes,
  expected_alg: int,
) -> VerifiedPasskeyAssertion:
  """Verify a `webauthn.get` assertion per §3.4 checks 2 to 5."""
  parsed = PasskeyAssertionInput.parse(assertion)
  _verify_client_data_json(
    parsed.client_data_json,
    expected_type="webauthn.get",
    expected_challenge=expected_challenge,
    allowed_origins=rp_config.allowed_origins,
    error_code="passkey_assertion_refused",
  )
  flags, sign_count = _verify_auth_data_header(
    parsed.authenticator_data,
    expected_rp_id_hash=rp_config.rp_id_hash,
    require_attested_credential=False,
    error_code="passkey_assertion_refused",
  )
  if (flags & _FLAG_ED) != 0:
    try:
      ext_map, end_offset = _cbor_decode_from(parsed.authenticator_data, 37)
    except (UnicodeDecodeError, ValueError):
      raise PasskeyError("passkey_assertion_refused") from None
    if not isinstance(ext_map, dict) or end_offset != len(parsed.authenticator_data):
      raise PasskeyError("passkey_assertion_refused")
  elif len(parsed.authenticator_data) != 37:
    raise PasskeyError("passkey_assertion_refused")

  if type(public_key_cose) is not bytes or type(expected_alg) is not int:
    raise PasskeyError("passkey_assertion_refused")
  try:
    cose_map, cose_end = _cbor_decode_from(public_key_cose, 0)
  except (UnicodeDecodeError, ValueError):
    raise PasskeyError("passkey_assertion_refused") from None
  if cose_end != len(public_key_cose):
    raise PasskeyError("passkey_assertion_refused")
  alg, pub_key, _canonical_cose = _parse_and_build_cose_public_key(
    cose_map,
    error_code="passkey_assertion_refused",
  )
  if alg != expected_alg:
    raise PasskeyError("passkey_assertion_refused")

  signed_payload = parsed.authenticator_data + hashlib.sha256(parsed.client_data_json).digest()
  try:
    if alg == -7:
      r_val, s_val = asym_utils.decode_dss_signature(parsed.signature)
      if asym_utils.encode_dss_signature(r_val, s_val) != parsed.signature:
        raise PasskeyError("passkey_assertion_refused")
      pub_key.verify(parsed.signature, signed_payload, ec.ECDSA(hashes.SHA256()))
    elif alg == -8:
      if len(parsed.signature) != 64:
        raise PasskeyError("passkey_assertion_refused")
      pub_key.verify(parsed.signature, signed_payload)
    else:
      pub_key.verify(parsed.signature, signed_payload, padding.PKCS1v15(), hashes.SHA256())
  except (InvalidSignature, ValueError):
    raise PasskeyError("passkey_assertion_refused") from None

  return VerifiedPasskeyAssertion(
    credential_id=parsed.credential_id,
    sign_count=sign_count,
    authenticator_data=parsed.authenticator_data,
    client_data_json=parsed.client_data_json,
    signature=parsed.signature,
  )


def advance_passkey_sign_count(*, stored_count: int, presented_count: int) -> int | None:
  """Enforce §3.4 check 6 & build-filing note 3 sign-count progression.

  - Stored > 0 requires presented > stored (a presented 0 is refused and resets nothing).
  - Stored 0 with presented > 0 advances 0 -> presented via CAS.
  - Stored 0 with presented 0 (synced passkey) leaves count at 0 (`None` = no CAS needed).
  """
  if (
    type(stored_count) is not int
    or type(presented_count) is not int
    or stored_count < 0
    or presented_count < 0
  ):
    raise PasskeyError("passkey_assertion_refused")
  if stored_count > 0:
    if presented_count <= stored_count:
      raise PasskeyError("passkey_assertion_refused")
    return presented_count
  if presented_count > 0:
    return presented_count
  return None

