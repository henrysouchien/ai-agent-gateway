from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import json
import logging
import re
from typing import Any

from .auth import PUBLIC_AUTH_CONFIG_FIELDS
from .code_execution._tool_defs import CODE_JOB_COMPLETE_EVENT_TYPE
from hank_model_transport.capability_execution import BoundCapabilityExecution
from hank_model_transport.providers.anthropic_oauth import ANTHROPIC_PUBLIC_AUTH_CONFIG_FIELDS
from hank_model_transport.providers.credential_pool import POOL_PUBLIC_AUTH_CONFIG_FIELDS
from .ui_blocks_metrics import record as record_package_counter


REDACTED_SECRET = "<redacted-secret>"
SANITIZATION_FAILED = "<secret-sanitization-failed>"
UNSUPPORTED_VALUE = "<unsupported-boundary-value>"

# Redaction fails closed: every string value in an auth_config registers as
# secret material unless its key is in the public field set declared by the
# credential contract owners (auth.py, providers/anthropic_oauth.py, and
# providers/credential_pool.py). A provider adding a new credential key is
# redacted by default instead of silently escaping the boundary.
_NON_SECRET_AUTH_CONFIG_FIELDS: frozenset[str] = (
  PUBLIC_AUTH_CONFIG_FIELDS
  | ANTHROPIC_PUBLIC_AUTH_CONFIG_FIELDS
  | POOL_PUBLIC_AUTH_CONFIG_FIELDS
)
_MIN_SUBSTRING_SECRET_LENGTH = 8
_PROJECTED_BLOCK_TYPES = frozenset({"tool_use", "server_tool_use", "tool_result"})
# A retained tool-result preview keeps this many characters of the serialized,
# already-sanitized value; the cut never precedes the sanitization.
_TOOL_RESULT_PREVIEW_CHARS = 150
# Depth is a stack bound, not a coverage budget: nothing walked here is larger
# than what the model itself wrote, so an over-deep subtree is dropped where it
# is found instead of voiding the value around it.
_MAX_DEPTH = 32
_LOG = logging.getLogger("agent_gateway.secret_boundary")

# These patterns intentionally recognize credential material, not suspicious key
# names. Short examples such as ``sk-example`` and ordinary prose remain intact.
_HIGH_CONFIDENCE_PATTERNS = (
  re.compile(r"\bsk-ant-(?:api\d{2}|oat\d{2})-[A-Za-z0-9_-]{16,}\b"),
  re.compile(r"\bsk-(?:(?:proj|svcacct)-)?[A-Za-z0-9_-]{24,}\b"),
  re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b", re.IGNORECASE),
  re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----.*?"
    r"-----END (?:[A-Z0-9]+ )?PRIVATE KEY-----",
    re.DOTALL,
  ),
)


class SecretBoundary:
  """Lifecycle-local secret knowledge for model and persistence boundaries.

  The object is intentionally neither serializable nor backed by process-global
  registration. A runner owns it for exactly the lifetime of one bound capability
  execution.
  """

  __slots__ = ("_exact_values", "_json_escaped_values")

  def __init__(self, exact_values: tuple[str, ...] = ()) -> None:
    self._exact_values = tuple(
      sorted(
        {
          value
          for value in exact_values
          if isinstance(value, str)
          and value.strip()
        },
        key=len,
        reverse=True,
      )
    )
    # A registered secret also appears in its JSON-string encoding wherever a
    # tool's payload was serialized to JSON text (a `tool_result` block's
    # `content`). That is the same secret, not a new credential pattern, and
    # it follows the same length rule as the raw form.
    self._json_escaped_values = tuple(
      sorted(
        {
          escaped
          for secret in self._exact_values
          if len(secret) >= _MIN_SUBSTRING_SECRET_LENGTH
          and (escaped := json.dumps(secret)[1:-1]) != secret
        },
        key=len,
        reverse=True,
      )
    )

  @classmethod
  def from_capability_execution(
    cls,
    execution: BoundCapabilityExecution,
  ) -> "SecretBoundary":
    if not isinstance(execution, BoundCapabilityExecution):
      raise TypeError("secret registration requires BoundCapabilityExecution")
    return cls.from_auth_config(execution.auth_config)

  @classmethod
  def from_auth_config(
    cls,
    auth_config: Mapping[str, Any],
  ) -> "SecretBoundary":
    """Register exact active credential material from a typed auth mapping."""

    if not isinstance(auth_config, Mapping):
      raise TypeError("secret registration requires an auth config mapping")
    values = tuple(
      value.strip()
      for key, value in auth_config.items()
      if key not in _NON_SECRET_AUTH_CONFIG_FIELDS
      and isinstance(value, str)
      and value.strip()
    )
    return cls(values)

  def __reduce__(self) -> Any:
    raise TypeError("SecretBoundary is lifecycle-local and not serializable")

  def __getstate__(self) -> Any:
    raise TypeError("SecretBoundary is lifecycle-local and not serializable")

  def extended_for_capability_execution(
    self,
    execution: BoundCapabilityExecution,
  ) -> "SecretBoundary":
    refreshed = type(self).from_capability_execution(execution)
    return type(self)((*self._exact_values, *refreshed._exact_values))

  def sanitize(self, value: Any, *, sink: str) -> Any:
    del sink  # Sink is explicit at call sites and reserved for value-free metrics.
    return self._sanitize(value, depth=0, active=set())

  def _sanitize(
    self,
    value: Any,
    *,
    depth: int,
    active: set[int],
  ) -> Any:
    if depth > _MAX_DEPTH:
      return UNSUPPORTED_VALUE
    if value is None or isinstance(value, (bool, int, float)):
      return value
    if isinstance(value, str):
      return self._sanitize_string(value)
    if isinstance(value, bytes):
      return UNSUPPORTED_VALUE

    container_id = id(value)
    if container_id in active:
      _observe_sanitization_failure()
      return SANITIZATION_FAILED
    if isinstance(value, Mapping):
      active.add(container_id)
      try:
        sanitized: dict[Any, Any] = {}
        for raw_key, raw_value in value.items():
          key = (
            self._sanitize_string(raw_key)
            if isinstance(raw_key, str)
            else raw_key
            if raw_key is None or isinstance(raw_key, (bool, int, float))
            else UNSUPPORTED_VALUE
          )
          if key in sanitized:
            _observe_sanitization_failure()
            return SANITIZATION_FAILED
          sanitized[key] = self._sanitize(
            raw_value,
            depth=depth + 1,
            active=active,
          )
        return sanitized
      finally:
        active.remove(container_id)
    if isinstance(value, (list, tuple, set, frozenset)):
      active.add(container_id)
      try:
        return [
          self._sanitize(
            item,
            depth=depth + 1,
            active=active,
          )
          for item in value
        ]
      finally:
        active.remove(container_id)
    return UNSUPPORTED_VALUE

  def redact_text(self, value: str) -> str:
    """Redact registered material from one string, without walking a payload.

    This is the primitive a producer of unfiltered process or filesystem text
    uses on its own output (`run_bash` stdout, `file_read` content,
    `code_execute` streams): those bytes are the one place a credential this
    process never handed out can still appear, because the model chose to read
    a file or dump an environment.
    """

    if type(value) is not str:
      raise TypeError("secret redaction requires exact text")
    return self._sanitize_string(value)

  def _sanitize_string(self, value: str) -> str:
    sanitized = value
    for secret in self._exact_values:
      if len(secret) >= _MIN_SUBSTRING_SECRET_LENGTH:
        sanitized = sanitized.replace(secret, REDACTED_SECRET)
      elif sanitized == secret:
        sanitized = REDACTED_SECRET
    for escaped in self._json_escaped_values:
      sanitized = sanitized.replace(escaped, REDACTED_SECRET)
    for pattern in _HIGH_CONFIDENCE_PATTERNS:
      sanitized = pattern.sub(REDACTED_SECRET, sanitized)
    return sanitized


def sanitize_boundary_value(
  value: Any,
  *,
  sink: str,
  boundary: SecretBoundary | None = None,
) -> Any:
  """Return a safe projection, using a fixed tombstone on sanitizer failure."""

  try:
    return (boundary or SecretBoundary()).sanitize(value, sink=sink)
  except Exception:
    _observe_sanitization_failure()
    return SANITIZATION_FAILED


def _observe_sanitization_failure(*, reason: str = "projection_failure") -> None:
  """Emit value-free evidence that a boundary projection failed closed."""

  record_package_counter("secret_boundary_sanitization_failed")
  _LOG.warning(
    "Secret boundary sanitization failed; fixed tombstone emitted",
    extra={"data": {"reason": reason}},
  )


def retained_tool_result_preview(
  result: Any,
  *,
  boundary: SecretBoundary | None = None,
) -> str:
  """Return the short log rendering of a tool result, safe to retain.

  The whole normalized value is sanitized before it is serialized, and the
  serialized text is cut afterwards, so no cut can land inside a credential and
  leave a prefix the patterns no longer recognize. `result` is not mutated.
  """

  normalized = json.loads(json.dumps(result, default=str))
  safe = sanitize_boundary_value(
    normalized,
    sink="tool_result_preview",
    boundary=boundary,
  )
  return json.dumps(safe)[:_TOOL_RESULT_PREVIEW_CHARS]


def sanitize_context_boundary_value(
  context: Any,
  value: Any,
  *,
  sink: str,
) -> Any:
  """Use a ToolResultContext's runner-owned boundary without persisting it."""

  sanitizer = getattr(context, "boundary_sanitizer", None)
  if callable(sanitizer):
    try:
      return sanitizer(value, sink)
    except Exception:
      _observe_sanitization_failure()
      return SANITIZATION_FAILED
  return sanitize_boundary_value(value, sink=sink)


def sanitization_failure_tool_input() -> dict[str, str]:
  return {"_boundary_error": SANITIZATION_FAILED}


def sanitization_failure_tool_block(block_type: str) -> dict[str, Any]:
  """Return a structurally valid, value-free typed block tombstone."""

  safe_id = "boundary-sanitization-failed"
  if block_type in {"tool_use", "server_tool_use"}:
    return {
      "type": block_type,
      "id": safe_id,
      "name": "boundary_sanitization_failed",
      "input": sanitization_failure_tool_input(),
    }
  return {
    "type": "tool_result",
    "tool_use_id": safe_id,
    "content": SANITIZATION_FAILED,
    "is_error": True,
  }


def sanitize_approval_decision_projection(
  decision: Any,
  *,
  sink: str,
  boundary: SecretBoundary | None = None,
) -> tuple[Any, dict[str, Any] | None]:
  """Separate a policy decision's durable projection from raw execution args."""

  raw_modified = getattr(decision, "modified_tool_args", None)
  raw_modified = dict(raw_modified) if isinstance(raw_modified, Mapping) else None
  projected_fields = sanitize_boundary_value(
    {
      "reason": getattr(decision, "reason", ""),
      "persistent_grant_scope_hint": getattr(
        decision,
        "persistent_grant_scope_hint",
        None,
      ),
      "redacted_args_for_audit": getattr(
        decision,
        "redacted_args_for_audit",
        None,
      ),
      "args_predicate": getattr(decision, "args_predicate", None),
      "policy_id": getattr(decision, "policy_id", "single-user"),
      "policy_version": getattr(decision, "policy_version", "1"),
      "grant_reference": getattr(decision, "grant_reference", None),
    },
    sink=sink,
    boundary=boundary,
  )
  if not isinstance(projected_fields, dict):
    projected_fields = {
      "reason": SANITIZATION_FAILED,
      "persistent_grant_scope_hint": None,
      "redacted_args_for_audit": None,
      "args_predicate": None,
      "policy_id": "boundary-failure",
      "policy_version": "0",
      "grant_reference": None,
    }
  updates = {
    "reason": (
      projected_fields["reason"]
      if isinstance(projected_fields.get("reason"), str)
      else SANITIZATION_FAILED
    ),
    "persistent_grant_scope_hint": (
      projected_fields.get("persistent_grant_scope_hint")
      if isinstance(projected_fields.get("persistent_grant_scope_hint"), str)
      else None
    ),
    "redacted_args_for_audit": (
      projected_fields.get("redacted_args_for_audit")
      if isinstance(projected_fields.get("redacted_args_for_audit"), dict)
      else None
    ),
    "args_predicate": (
      projected_fields.get("args_predicate")
      if isinstance(projected_fields.get("args_predicate"), dict)
      else None
    ),
    "policy_id": (
      projected_fields.get("policy_id")
      if isinstance(projected_fields.get("policy_id"), str)
      else "boundary-failure"
    ),
    "policy_version": (
      projected_fields.get("policy_version")
      if isinstance(projected_fields.get("policy_version"), str)
      else "0"
    ),
    "grant_reference": (
      projected_fields.get("grant_reference")
      if isinstance(projected_fields.get("grant_reference"), str)
      else None
    ),
    "modified_tool_args": None,
  }
  if raw_modified is not None:
    updates.update({
      "allow_persistent_grant": False,
      "persistent_grant_scope_hint": None,
      "grant_reference": None,
    })
  try:
    return replace(decision, **updates), raw_modified
  except Exception:
    _observe_sanitization_failure()
    fallback_updates = {
      **updates,
      "reason": SANITIZATION_FAILED,
      "persistent_grant_scope_hint": None,
      "redacted_args_for_audit": None,
      "args_predicate": None,
      "grant_reference": None,
    }
    return replace(decision, **fallback_updates), raw_modified


def sanitize_tool_event(
  event: Mapping[str, Any],
  *,
  sink: str,
  boundary: SecretBoundary | None = None,
) -> dict[str, Any]:
  """Project every text this process retains or streams from an event.

  A settled `result` and its serialized copy in `final_tool_result_blocks` are
  projected like the rest: the live event keeps its raw payload for the model's
  next turn, while the durable, streamed and replayed copies are new
  containers with registered credentials and high-confidence credential
  patterns removed. Public content, types, tool ids and correlation survive.
  A server or tool can echo a credential it was never handed — a file the
  model read, a child's stdout, an error body — so no returned payload is
  assumed clean. Tool input, the settled error and dispatch record, guard and
  error prose, resource content and typed blocks cross here too.
  """

  projected = dict(event)
  event_type = str(projected.get("type") or "")
  tool_input_fields = ("tool_input", "display")
  fields: tuple[str, ...] = ()
  if event_type in {
    "tool_call_start",
    "tool_call_interrupted",
    "tool_execute_request",
    "tool_approval_request",
  }:
    fields = tool_input_fields
  elif event_type == "tool_calls_planned" and isinstance(projected.get("calls"), list):
    # Match the start event's projection: IDs and tool names are opaque handles,
    # not authored prose. Redacting them would split one call into two UI cards.
    safe_calls: list[Any] = []
    for call in projected["calls"]:
      if isinstance(call, Mapping):
        safe_call = dict(call)
        for field in tool_input_fields:
          if field in safe_call:
            safe_call[field] = sanitize_boundary_value(
              safe_call[field], sink=sink, boundary=boundary,
            )
        safe_calls.append(safe_call)
      else:
        safe_calls.append(call)
    projected["calls"] = safe_calls
  elif event_type in {"tool_call_complete", CODE_JOB_COMPLETE_EVENT_TYPE}:
    # A server authors `error`/`semantic_error`, and `dispatch` carries source
    # URLs this process lifted out of the payload — a token in a query string
    # is the shape here. `result` and its serialized copy in
    # `final_tool_result_blocks` are the payload itself, retained verbatim by
    # the durable and streamed copies, so they cross the owner as well.
    fields = ("error", "semantic_error", "dispatch", "result")
    if isinstance(projected.get("final_tool_result_blocks"), list):
      projected["final_tool_result_blocks"] = _sanitize_typed_blocks(
        projected["final_tool_result_blocks"],
        sink=sink,
        boundary=boundary,
        every_block=True,
      )
  elif event_type == "tool_output_chunk":
    fields = ("text", "content")
  elif event_type in {"error", "run_error", "stream_retry"}:
    fields = ("error", "message", "detail", "reason")
  elif event_type == "runtime_guard":
    # Guard messages were runner-authored constants until the delivery
    # nudges began echoing the parent's dispatch objective (CUR-E2E-08
    # observability) — free prose that every other durable copy of the
    # objective already routes through this boundary.
    fields = ("message",)
  elif event_type in {"readable_resource_ready", "artifact_ready"}:
    fields = ("content", "artifact", "metadata")

  for field in fields:
    if field in projected:
      projected[field] = sanitize_boundary_value(
        projected[field],
        sink=sink,
        boundary=boundary,
      )

  blocks_field = None
  if event_type == "assistant_message":
    blocks_field = "content_blocks"
  elif event_type == "runtime_guard":
    blocks_field = "draft_content_blocks"
  if blocks_field is not None and isinstance(projected.get(blocks_field), list):
    projected[blocks_field] = _sanitize_typed_blocks(
      projected[blocks_field],
      sink=sink,
      boundary=boundary,
    )
  if event_type == "user_message":
    for field in ("content", "analyst_content"):
      if isinstance(projected.get(field), list):
        projected[field] = _sanitize_typed_blocks(
          projected[field],
          sink=sink,
          boundary=boundary,
        )
  return projected


def _sanitize_typed_blocks(
  blocks: list[Any],
  *,
  sink: str,
  boundary: SecretBoundary | None,
  every_block: bool = False,
) -> list[Any]:
  """Project typed content blocks into new containers.

  A `tool_use` block is the model's authorship; a `tool_result` block is a
  tool's returned payload replayed into the transcript. Both are retained
  renderings and cross the owner here. Other block types (user text) pass
  through unchanged unless `every_block` marks the whole list as a settled
  tool result's rendering.
  """

  projected: list[Any] = []
  for block in blocks:
    block_type = str(block.get("type") or "") if isinstance(block, Mapping) else ""
    if not isinstance(block, Mapping) or not (
      every_block or block_type in _PROJECTED_BLOCK_TYPES
    ):
      projected.append(dict(block) if isinstance(block, Mapping) else block)
      continue

    safe_block = sanitize_boundary_value(block, sink=sink, boundary=boundary)
    if isinstance(safe_block, dict):
      projected.append(safe_block)
      continue

    # Correlation belongs to the envelope, not the resource-limited payload.
    # Sanitize it independently so tombstoning a body cannot rename a call.
    identity = {
      key: block[key]
      for key in ("type", "id", "name", "tool_use_id", "tool_call_id", "tool_name")
      if key in block
    }
    safe_identity = sanitize_boundary_value(identity, sink=sink, boundary=boundary)
    if block_type in _PROJECTED_BLOCK_TYPES:
      tombstone = sanitization_failure_tool_block(block_type)
    else:
      tombstone = {"type": block_type or "text", "text": SANITIZATION_FAILED}
    if isinstance(safe_identity, dict):
      tombstone.update(safe_identity)
    projected.append(tombstone)
  return projected


__all__ = [
  "REDACTED_SECRET",
  "SANITIZATION_FAILED",
  "SecretBoundary",
  "sanitize_boundary_value",
  "retained_tool_result_preview",
  "sanitize_approval_decision_projection",
  "sanitize_context_boundary_value",
  "sanitize_tool_event",
  "sanitization_failure_tool_block",
  "sanitization_failure_tool_input",
]
