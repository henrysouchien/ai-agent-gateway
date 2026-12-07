"""Total classification of one tool dispatch, and the retry decision.

Three status dialects reach the tool boundary today — ``status == "error"`` /
``success is False`` (the semantic classifier), ``status == "success"`` (the
corpus/parser extraction chain) and ``status == "ok"`` (the vendor and
computation partial extractors).  Each was read by a different consumer, and
nothing settled a single normalized answer, which is how a rate-limited vendor
payload could reach the citation minting path and mint a source
(``ToolResultContext`` carries no ``semantic_error``, and the vendor extractor
success-checks only ``gsheets_read_range``).

This module absorbs all three into one total function.  ``classify_tool_outcome``
answers with a single normalized outcome, and source identities are extracted
**only inside the ``ok`` arm** — the 429-minting hole closes by sequencing, not
by another guard.

``classify_semantic_tool_error`` is re-exported here so the runner derives the
event's ``semantic_error`` payload from this module; the payload itself stays
on the event (D-B1-4) with ``dispatch.outcome`` riding beside it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any, Literal

from agent_workflow_contracts import CatalogToolEntry

from .capability_resolution import (
  canonical_dispatch_tool_name,
  lookup_catalog_entry,
)
from .tool_dispatch_source_identity import read_source_identities
from .tool_result_semantics import (
  classify_semantic_tool_error,
  status_error_has_detail,
)


DispatchOutcome = Literal[
  "ok",
  "cancelled",
  "error_timeout",
  "error_rate_limited",
  "error_transport",
  "error_semantic",
]

OUTCOME_OK = "ok"
OUTCOME_CANCELLED = "cancelled"
OUTCOME_TIMEOUT = "error_timeout"
OUTCOME_RATE_LIMITED = "error_rate_limited"
OUTCOME_TRANSPORT = "error_transport"
OUTCOME_SEMANTIC = "error_semantic"

ALL_DISPATCH_OUTCOMES: frozenset[str] = frozenset(
  {
    OUTCOME_OK,
    OUTCOME_CANCELLED,
    OUTCOME_TIMEOUT,
    OUTCOME_RATE_LIMITED,
    OUTCOME_TRANSPORT,
    OUTCOME_SEMANTIC,
  }
)

# Only these outcomes are ever retried; everything else is a settled answer.
RETRYABLE_OUTCOMES: frozenset[str] = frozenset(
  {OUTCOME_TRANSPORT, OUTCOME_TIMEOUT, OUTCOME_RATE_LIMITED}
)

_RATE_LIMIT_ERROR_CODES = frozenset({"rate_limited", "broker_rate_limited"})
_TIMEOUT_ERROR_CODES = frozenset({"tool_timeout", "timeout"})
_CANCELLED_ERROR_CODES = frozenset({"cancelled"})
_TRANSPORT_ERROR_CODES = frozenset(
  {
    "internal_error",
    "transport_error",
    "mcp_transport_error",
    "connection_error",
    "server_unavailable",
    "sheets_unavailable",
    "broker_session_expired",
  }
)
# Structural refusals: the call was decided, not attempted.  Never retried.
_POLICY_ERROR_CODES = frozenset(
  {
    "tool_excluded",
    "mcp_tool_not_allowed",
    "role_policy_denied",
    "tool_not_advertised",
    "invalid_tool_input_schema",
    "invalid_input",
    "call_intent_not_recorded",
  }
)
_POLICY_ERROR_CODE_PREFIXES = ("planned_write_",)
# A server the MCP manager has recorded down and is already recovering off every
# call's path: the typed answer is settled. A dispatch retry only waits on the
# same refusal (the manager's recovery, not the caller, is the retry owner).
_SERVER_DOWN_SUB_CODE = "mcp_server_unavailable"
# A producer's typed refusal to answer because a provider it depends on is
# unavailable: an upstream failure the caller can only wait out, never retried
# in-process (its outcome stays semantic).
_UPSTREAM_ERROR_CODES = frozenset({"transaction_provider_unavailable"})

# Untyped tool-transport text is classified here; retry_eligible below is the
# containment owner that prevents write and approval replay.
_RATE_LIMIT_TEXT_RE = re.compile(
  r"\b(?:429|too many requests|rate[ _-]?limit(?:ed|ing)?|overload(?:ed)?)\b",
  re.IGNORECASE,
)
_STATUS_CODE_RE = re.compile(r"\b(400|401|403|404|429|5\d\d)\b")
_TRANSIENT_ERROR_PATTERNS = (
  re.compile(r"\b(?:429|5\d\d)\b", re.IGNORECASE),
  re.compile(r"\btoo many requests\b", re.IGNORECASE),
  re.compile(r"\brate(?:\s+limit(?:ed|ing)?|\s+limited)\b", re.IGNORECASE),
  re.compile(r"\boverload(?:ed)?\b", re.IGNORECASE),
  re.compile(r"\bservice unavailable\b", re.IGNORECASE),
  re.compile(r"\bserver error\b", re.IGNORECASE),
  re.compile(r"\binternal server error\b", re.IGNORECASE),
  re.compile(r"\b(?:api)?connectionerror\b", re.IGNORECASE),
  re.compile(r"\bapitimeouterror\b", re.IGNORECASE),
  re.compile(r"\btransporterror\b", re.IGNORECASE),
  re.compile(r"\bstreamerror\b", re.IGNORECASE),
  re.compile(r"\btimeout(?:error)?\b", re.IGNORECASE),
  re.compile(r"\btimed out\b", re.IGNORECASE),
  re.compile(r"\bconnection (?:reset|aborted|refused|closed)\b", re.IGNORECASE),
)


@dataclass(frozen=True, slots=True)
class DispatchEntry:
  """Everything the boundary knows about one tool before it dispatches.

  ``catalog_entry`` is the platform catalog's description of this tool
  (D-B1-2's end state): the declaration table is construction-only input to
  ``snapshot_platform_catalog`` and has no dispatch-time reader.
  """

  tool_name: str
  canonical_name: str
  route_id: str
  catalog_entry: CatalogToolEntry | None = None

  @property
  def effect(self) -> str | None:
    return self.catalog_entry.effect if self.catalog_entry is not None else None

  @property
  def idempotent(self) -> bool | None:
    return self.catalog_entry.idempotent if self.catalog_entry is not None else None


@dataclass(frozen=True, slots=True)
class ToolResultSettlement:
  """One owner-produced outcome and its successful source identities."""

  outcome: str
  sources: tuple[Mapping[str, Any], ...] = ()


def build_route_id(
  *,
  tool_name: str,
  server: str | None = None,
  provider_id: str | None = None,
) -> str:
  """Name the route a call actually took, from facts already local."""

  segments: list[str] = []
  server_text = str(server or "").strip()
  segments.append(f"mcp:{server_text}" if server_text else "local")
  provider_text = str(provider_id or "").strip()
  if provider_text:
    segments.append(f"provider:{provider_text}")
  segments.append(str(tool_name or ""))
  return "/".join(segments)


def resolve_dispatch_entry(
  tool_name: str,
  *,
  origin: str | None = None,
  server: str | None = None,
  original_tool_name: str | None = None,
  provider_id: str | None = None,
) -> DispatchEntry:
  canonical_name = canonical_dispatch_tool_name(
    original_tool_name if original_tool_name is not None else tool_name
  )
  return DispatchEntry(
    tool_name=str(tool_name or ""),
    canonical_name=canonical_name,
    route_id=build_route_id(
      tool_name=tool_name,
      server=server,
      provider_id=provider_id,
    ),
    catalog_entry=lookup_catalog_entry(
      tool_name,
      origin=origin,
      server=server,
      original_tool_name=original_tool_name,
    ),
  )


def _error_text(payload: Mapping[str, Any] | None) -> str:
  if not isinstance(payload, Mapping):
    return ""
  parts: list[str] = []
  for key in ("code", "error_type", "sub_code", "message", "detail", "reason", "status"):
    value = payload.get(key)
    if value is not None and str(value).strip():
      parts.append(str(value).strip())
  return " ".join(parts)


def _is_transport(codes: frozenset[str], text: str) -> bool:
  if codes & _TRANSPORT_ERROR_CODES:
    return True
  match = _STATUS_CODE_RE.search(text)
  if match is not None and match.group(1).startswith("5"):
    return True
  return any(pattern.search(text) for pattern in _TRANSIENT_ERROR_PATTERNS)


def _is_policy_refusal(code: str) -> bool:
  if code in _POLICY_ERROR_CODES:
    return True
  return any(code.startswith(prefix) for prefix in _POLICY_ERROR_CODE_PREFIXES)


_MCP_VALIDATION_ERROR_CODES = frozenset({"invalid_input", "validation_error"})
_MCP_VALIDATION_ERROR_MARKERS = (
  "validation error",
  "missing required argument",
  "unexpected keyword argument",
  "[type=missing_argument]",
  "[type=unexpected_keyword_argument]",
)


def is_mcp_validation_error(error: Mapping[str, Any]) -> bool:
  """True iff a tool-error payload describes MCP argument validation failure."""
  code = str(error.get("code") or "").strip().lower()
  sub_code = str(error.get("sub_code") or "").strip().lower()
  if code in _MCP_VALIDATION_ERROR_CODES or sub_code in _MCP_VALIDATION_ERROR_CODES:
    return True
  message = str(error.get("message") or "").lower()
  return any(marker in message for marker in _MCP_VALIDATION_ERROR_MARKERS)


def _classify_failure_payload(payload: Mapping[str, Any] | None) -> str:
  """Normalize one failure payload (dispatcher error or semantic error)."""

  fields = payload if isinstance(payload, Mapping) else {}
  # `code` and `error_type` (a REST code relayed by an MCP, beside or instead of
  # the MCP's own `code`) both name the failure; `sub_code` qualifies it. Every
  # rule reads `error_type` wherever it reads `code`, as the family table in
  # `classify_tool_error_type` does.
  named = frozenset(
    value
    for key in ("code", "error_type")
    if (value := str(fields.get(key) or "").strip().lower())
  )
  sub_code = str(fields.get("sub_code") or "").strip().lower()
  codes = named | ({sub_code} if sub_code else frozenset())
  text = _error_text(payload)
  if named & _CANCELLED_ERROR_CODES:
    return OUTCOME_CANCELLED
  if codes & _TIMEOUT_ERROR_CODES:
    return OUTCOME_TIMEOUT
  if sub_code == _SERVER_DOWN_SUB_CODE or bool(codes & _UPSTREAM_ERROR_CODES):
    # Before text matching: a relayed connect error, or an owner message naming
    # the 503 its REST route returned, must not make a settled refusal retryable.
    return OUTCOME_SEMANTIC
  if codes & _RATE_LIMIT_ERROR_CODES:
    return OUTCOME_RATE_LIMITED
  if any(_is_policy_refusal(code) for code in codes):
    # Before text matching, and for a refusal the owner types in `sub_code` too
    # (`tool_status_error` / `invalid_input`): its message interpolates the
    # caller's values, and a number in it is not a status code. "document offsets
    # run 517-59298" was retried four times as a 5xx.
    return OUTCOME_SEMANTIC
  if _RATE_LIMIT_TEXT_RE.search(text):
    return OUTCOME_RATE_LIMITED
  if _is_transport(codes, text):
    return OUTCOME_TRANSPORT
  return OUTCOME_SEMANTIC


def _success_signal_satisfied(
  signal: Mapping[str, Any] | None,
  result: Any,
) -> bool | None:
  """Evaluate a declared success signal.

  ``None`` means the signal is inapplicable — no declaration, or a payload
  shape the signal cannot speak about — which keeps today's behavior
  (D-B1-5).
  """

  if signal is None:
    return None
  if not isinstance(result, Mapping):
    return None
  kind = str(signal.get("kind") or "")
  if kind != "status_equals":
    return None
  field = str(signal.get("field") or "status")
  values = tuple(str(value) for value in (signal.get("values") or ()))
  raw = result.get(field)
  if raw is None:
    return False
  return str(raw).strip().lower() in {value.strip().lower() for value in values}


def classify_tool_outcome(
  entry: DispatchEntry | None,
  result: Any,
  error: Mapping[str, Any] | None,
  semantic_error: Mapping[str, Any] | None = None,
) -> str:
  """Settle one normalized outcome for a completed tool dispatch.

  Total over the three status dialects: the dispatcher's ``error`` dict, the
  result-borne semantic failure, and the tool's declared success signal.
  """

  if isinstance(error, Mapping):
    return _classify_failure_payload(error)

  failure = semantic_error
  if failure is None:
    failure = classify_semantic_tool_error(result)
  if isinstance(failure, Mapping):
    return _classify_failure_payload(failure)

  described = entry.catalog_entry if entry is not None else None
  signal = described.success_signal if described is not None else None
  satisfied = _success_signal_satisfied(signal, result)
  if satisfied is False:
    return OUTCOME_SEMANTIC
  return OUTCOME_OK


ToolErrorType = Literal[
  "bad_input", "integrity_refusal", "confirmation_required", "not_permitted", "needs_decision",
  "upstream_failure", "timeout", "interrupted", "operational_failure",
]


def classify_tool_error_type(
  error: Mapping[str, Any] | None,
  result: Any = None,
  semantic_error: Mapping[str, Any] | None = None,
) -> ToolErrorType:
  """Project the owner's error family into the gateway's closed vocabulary."""
  if isinstance(error, Mapping):
    primary = error
  elif isinstance(result, Mapping) and isinstance(result.get("error"), Mapping):
    primary = result["error"]
  elif isinstance(result, Mapping):
    primary = result
  elif isinstance(semantic_error, Mapping):
    primary = semantic_error
  else:
    primary = {}
  payloads = [primary]
  nested_data = primary.get("data")
  if isinstance(nested_data, Mapping):
    payloads.append(nested_data)
  if error is None and isinstance(result, Mapping):
    payloads.append(result)
    result_data = result.get("data")
    if isinstance(result_data, Mapping):
      payloads.append(result_data)
  if isinstance(semantic_error, Mapping):
    payloads.append(semantic_error)
  declared_types: dict[str, ToolErrorType] = {
    "bad_input": "bad_input",
    "not_found": "integrity_refusal",
    "integrity_refusal": "integrity_refusal",
    "confirmation_required": "confirmation_required",
    "not_permitted": "not_permitted",
    "needs_decision": "needs_decision",
    "upstream_failure": "upstream_failure",
    "timeout": "timeout",
    "interrupted": "interrupted",
    "operational_failure": "operational_failure",
    # Risk's typed question (`listing_asked`: letters naming several listings,
    # or none in the stated market): nothing ran, and the call runs once the
    # caller writes the person's pick. A bad input, never an operational
    # failure; the question and candidates ride in the payload unchanged.
    "asked": "bad_input",
  }
  for payload in payloads:
    for key in ("type", "error_type", "code", "sub_code"):
      if key in payload and not isinstance(payload[key], str):
        return "operational_failure"
  for payload in payloads:
    for key in ("type", "error_type"):
      if key in payload:
        trimmed = payload[key].strip()
        if not trimmed:
          return "operational_failure"
        if trimmed in declared_types:
          return declared_types[trimmed]
  # A producer that is not one of the declared families above still names a
  # code, under `code`/`sub_code` or (a REST code relayed by an MCP) under
  # `error_type`; every code rule below reads all three.
  codes = [
    value.strip().lower()
    for payload in payloads
    for key in ("error_type", "code", "sub_code")
    if isinstance(value := payload.get(key), str)
  ]
  if any("timeout" in value for value in codes):
    return "timeout"
  if any(value in {"cancelled", "interrupted"} for value in codes):
    return "interrupted"
  # Untyped ``spill_unavailable`` fallback for other or legacy producers
  # (``tool_result_spill`` emits ``type`` directly on every ``SpillReadError``
  # for ``declared_types`` above: ``bad_input`` for caller-bad-ref,
  # ``operational_failure`` for owner I/O/integrity/size faults, and
  # ``integrity_refusal`` for unadmitted members).
  if (
    is_mcp_validation_error(primary)
    or any(
      value.startswith("invalid_")
      or value in {
        "arguments_do_not_fit", "validation_error", "bad_input",
        "workflow_invalid_input", "spill_unavailable",
      }
      for value in codes
    )
  ):
    return "bad_input"
  if any(
    value in {"not_found", "permission_denied", "unknown_tool", "spill_access_denied"}
    or value.endswith("_not_found")
    for value in codes
  ):
    return "integrity_refusal"
  # Refused authority (operations contract §3: 403 / exit 5): the caller's role,
  # session or profile does not hold what the call needs; the owner's next_call
  # names the recourse.
  if any(
    value in {
      "role_policy_denied", "approval_denied", "user_denied", "policy_denied",
      "operation_unavailable", "skill_not_allowed",
    }
    for value in codes
  ):
    return "not_permitted"
  if "needs_decision" in codes:
    return "needs_decision"
  if _SERVER_DOWN_SUB_CODE in codes or _UPSTREAM_ERROR_CODES.intersection(codes):
    return "upstream_failure"
  # A producer's own `validation_error: true` says the caller's input was
  # refused before anything changed (the Risk research adapter marks every typed
  # caller refusal this way, e.g. `fms_invalid_judgment` for an unverified
  # citation); its code names the reason, not a family this table knows. Every
  # named family above outranks it; the outcome inference below does not, since
  # it reads the refusal's text, which carries caller-supplied aliases.
  if any(payload.get("validation_error") is True for payload in payloads):
    return "bad_input"
  outcome = classify_tool_outcome(
    None, result,
    error if isinstance(error, Mapping) else None,
    semantic_error if isinstance(semantic_error, Mapping) else None,
  )
  if outcome == OUTCOME_TIMEOUT:
    return "timeout"
  if outcome == OUTCOME_CANCELLED:
    return "interrupted"
  if outcome in {OUTCOME_TRANSPORT, OUTCOME_RATE_LIMITED}:
    return "upstream_failure"
  return "operational_failure"


def extract_source_identities(
  entry: DispatchEntry | None,
  result: Any,
) -> tuple[Mapping[str, Any], ...]:
  """Extract the source identities a successful payload carries.

  ``build_dispatch_record`` only reaches this on the ``ok`` arm — that
  sequencing is what closes the 429-minting hole. The declared success signal
  is re-checked here so the helper is honest standalone too: a failed payload
  yields no identities no matter who asks.
  """

  described = entry.catalog_entry if entry is not None else None
  if described is None:
    return ()
  if _success_signal_satisfied(described.success_signal, result) is False:
    return ()
  return read_source_identities(described.source_identity, result)


def settle_catalogless_tool_result(
  *,
  entry: DispatchEntry | None,
  result: Any,
  error: Mapping[str, Any] | None,
  semantic_error: Mapping[str, Any] | None = None,
) -> ToolResultSettlement:
  """Settle the compatibility dispatch contract without a registration."""

  outcome = classify_tool_outcome(entry, result, error, semantic_error)
  sources: tuple[Mapping[str, Any], ...] = ()
  if outcome == OUTCOME_OK:
    sources = extract_source_identities(entry, result)
  return ToolResultSettlement(outcome=outcome, sources=sources)


def build_dispatch_record(
  *,
  entry: DispatchEntry | None,
  result: Any,
  error: Mapping[str, Any] | None,
  semantic_error: Mapping[str, Any] | None = None,
  attempts: int = 1,
  retries_exhausted: bool = False,
) -> dict[str, Any]:
  """Build the unconditional ``dispatch`` block for one tool call.

  ``sources`` is plural and stays empty unless the outcome is ``ok`` — the
  sequencing that closes the 429-minting hole.
  """

  settlement = settle_catalogless_tool_result(
    entry=entry,
    result=result,
    error=error,
    semantic_error=semantic_error,
  )
  return build_dispatch_record_from_sources(
    entry=entry,
    outcome=settlement.outcome,
    sources=settlement.sources,
    attempts=attempts,
    retries_exhausted=retries_exhausted,
  )


def build_dispatch_record_for_outcome(
  *,
  entry: DispatchEntry | None,
  result: Any,
  outcome: str,
  attempts: int = 1,
  retries_exhausted: bool = False,
) -> dict[str, Any]:
  """Build a dispatch block from its route-owned settled outcome."""

  sources: tuple[Mapping[str, Any], ...] = ()
  if outcome == OUTCOME_OK:
    sources = extract_source_identities(entry, result)
  return build_dispatch_record_from_sources(
    entry=entry,
    outcome=outcome,
    sources=sources,
    attempts=attempts,
    retries_exhausted=retries_exhausted,
  )


def build_dispatch_record_from_sources(
  *,
  entry: DispatchEntry | None,
  outcome: str,
  sources: tuple[Mapping[str, Any], ...],
  attempts: int = 1,
  retries_exhausted: bool = False,
) -> dict[str, Any]:
  """Project a settled outcome and its owner-produced source identities."""

  record: dict[str, Any] = {
    "outcome": outcome,
    "attempts": int(attempts),
    "route_id": entry.route_id if entry is not None else "",
    "sources": [_materialize_source_identity(source) for source in sources],
  }
  if retries_exhausted:
    record["retries_exhausted"] = True
  return record


def _materialize_source_identity(source: Mapping[str, Any]) -> dict[str, Any]:
  return {
    str(key): _materialize_source_value(value)
    for key, value in source.items()
  }


def _materialize_source_value(value: Any) -> Any:
  if isinstance(value, Mapping):
    return {
      str(key): _materialize_source_value(child)
      for key, child in value.items()
    }
  if isinstance(value, (list, tuple)):
    return [_materialize_source_value(child) for child in value]
  return value


# --------------------------------------------------------------------------
# B-2 retry
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RetryPolicy:
  """The one transport retry setting: attempts after the first and the backoff.

  Tool dispatch retries (this module's ``retry_decision``) and the provider
  stream retry loop (``runner_stream_turn``) both read ``TRANSPORT_RETRY_POLICY``;
  neither carries a count or a delay of its own. Delay for the completed
  1-based attempt ``n`` is ``base_delay_seconds * backoff_factor ** (n - 1)``.
  Attempts are measured by the callers (``dispatch_retries_exhausted``,
  ``stream_retry`` events). A provider's own retry (SDK ``max_retries``) is
  zero, so this is the only retry writer. Whole autonomous sessions are
  single-attempt because replay could repeat completed effects.
  """

  max_retries: int = 3
  base_delay_seconds: float = 2.0
  backoff_factor: float = 2.0
  # Retry never re-enters an approval round-trip.
  allow_when_approval_required: bool = False


TRANSPORT_RETRY_POLICY = RetryPolicy()


# Retry eligibility (here and in retry_decision) protects against replaying writes and
# approval round-trips and classifies transport failures only; it does not park or retry
# usage-limit exhaustion.
def retry_eligible(entry: DispatchEntry | None) -> bool:
  """Reads retry by default; writes never, regardless of annotation."""

  if entry is None or entry.catalog_entry is None:
    return False
  if entry.effect != "read":
    return False
  return entry.idempotent is not False


def retry_decision(
  entry: DispatchEntry | None,
  outcome: str,
  attempt: int,
  policy: RetryPolicy = TRANSPORT_RETRY_POLICY,
  *,
  needs_approval: bool = False,
  aborted: bool = False,
) -> str:
  """Return ``"retry"`` or ``"settle"`` for one completed attempt.

  ``attempt`` is 1-based: the first dispatch is attempt 1, so at most
  ``policy.max_retries`` further attempts follow.
  """

  if outcome not in RETRYABLE_OUTCOMES:
    return "settle"
  if aborted:
    return "settle"
  if needs_approval and not policy.allow_when_approval_required:
    return "settle"
  if not retry_eligible(entry):
    return "settle"
  if attempt >= 1 + max(0, int(policy.max_retries)):
    return "settle"
  return "retry"


def retry_backoff_seconds(
  attempt: int,
  policy: RetryPolicy = TRANSPORT_RETRY_POLICY,
) -> float:
  """Exponential backoff for the completed 1-based ``attempt``."""

  return policy.base_delay_seconds * (policy.backoff_factor ** (max(0, int(attempt) - 1)))


__all__ = [
  "ALL_DISPATCH_OUTCOMES",
  "DispatchEntry",
  "DispatchOutcome",
  "OUTCOME_CANCELLED",
  "OUTCOME_OK",
  "OUTCOME_RATE_LIMITED",
  "OUTCOME_SEMANTIC",
  "OUTCOME_TIMEOUT",
  "OUTCOME_TRANSPORT",
  "RETRYABLE_OUTCOMES",
  "RetryPolicy",
  "TRANSPORT_RETRY_POLICY",
  "ToolResultSettlement",
  "build_dispatch_record",
  "build_dispatch_record_for_outcome",
  "build_dispatch_record_from_sources",
  "build_route_id",
  "classify_semantic_tool_error",
  "classify_tool_outcome",
  "extract_source_identities",
  "is_mcp_validation_error",
  "resolve_dispatch_entry",
  "retry_backoff_seconds",
  "retry_decision",
  "retry_eligible",
  "settle_catalogless_tool_result",
  "status_error_has_detail",
]
