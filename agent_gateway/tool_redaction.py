from __future__ import annotations

import hashlib
import logging
import hmac
import json
import os
import re
from collections.abc import Mapping
from typing import Any

log = logging.getLogger("agent_gateway.tool_redaction")


HMAC_KEY_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
DEV_AUDIT_HMAC_SECRET = "dev-secret"
_STRICT_AUDIT_ENVIRONMENTS = frozenset({"production", "prod", "staging", "stage"})
_ENVIRONMENT_SEALED_ENV = "HANK_ENVIRONMENT_SEALED"


class AuditHmacSecretError(RuntimeError):
  """Raised when a strict runtime lacks a valid non-development audit HMAC secret."""

# Approval-request keys only the dispatcher may set: planned_change from its trusted
# plan, and confirmation from the read of Risk it makes at a money call's ask. A
# model can never supply them: every entry that admits model input refuses a call
# carrying one, by name (`dispatcher_only_keys_in`), so nothing downstream of an
# entry, the approval projections included, ever sees one in tool input.
PLANNED_CHANGE_KEY = "planned_change"
PLANNED_CHANGE_TRUSTED_KEY = "planned_change_trusted"
CONFIRMATION_KEY = "confirmation"
DISPATCHER_ONLY_KEY_CODE = "dispatcher_only_key"
DISPATCHER_ONLY_APPROVAL_KEYS = frozenset({PLANNED_CHANGE_KEY, PLANNED_CHANGE_TRUSTED_KEY, CONFIRMATION_KEY})


def dispatcher_only_keys_in(value: Mapping[str, Any]) -> list[str]:
  """The dispatcher-only approval keys a model-supplied input carries, sorted."""

  return sorted(key for key in value if key in DISPATCHER_ONLY_APPROVAL_KEYS)


def dispatcher_only_key_message(tool_name: str, keys: list[str]) -> str:
  names = ", ".join(keys)
  return (
    f"Tool '{tool_name}' input carries dispatcher-only key(s): {names}. "
    "Only the dispatcher sets these; call the tool again without them."
  )




def _is_strict_audit_environment(environ: Mapping[str, str] | None = None) -> bool:
  env = os.environ if environ is None else environ
  environment = str(env.get("ENVIRONMENT", "")).strip().lower()
  if environment in _STRICT_AUDIT_ENVIRONMENTS:
    return True
  if _ENVIRONMENT_SEALED_ENV not in env:
    return False
  from .child_environment import environment_sealed
  return environment_sealed(env)


def derive_placement_audit_hmac_secret(
  placement_secret: str | bytes,
  *,
  storage_id: str,
) -> str:
  """Derive a per-placement audit HMAC secret from the placement's sealed secret."""
  secret_bytes = (
    placement_secret.encode("utf-8")
    if isinstance(placement_secret, str)
    else bytes(placement_secret)
  )
  normalized_storage_id = str(storage_id or "").strip()
  if not secret_bytes:
    raise AuditHmacSecretError("placement_secret is required to derive a placement audit HMAC secret")
  if not normalized_storage_id:
    raise AuditHmacSecretError("storage_id is required to derive a placement audit HMAC secret")
  return hmac.new(
    secret_bytes,
    f"hank-placement-audit-hmac-v1:{normalized_storage_id}".encode("utf-8"),
    hashlib.sha256,
  ).hexdigest()


def placement_audit_hmac_key_id(storage_id: str, generation: int) -> str:
  """Return the validated audit HMAC key id for one placed runtime generation."""
  normalized_storage_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(storage_id or "").strip())
  if not normalized_storage_id:
    raise ValueError("storage_id is required for placement audit HMAC key id")
  if not isinstance(generation, int) or generation < 0:
    raise ValueError("generation must be a non-negative integer")
  key_id = f"placement-{normalized_storage_id}-g{generation}"
  validate_hmac_key_id(key_id)
  return key_id


def get_audit_hmac_secret() -> bytes:
  secret = os.getenv("GATEWAY_AUDIT_HMAC_SECRET", "").strip()
  strict = _is_strict_audit_environment()
  if not secret:
    if strict:
      raise AuditHmacSecretError(
        "GATEWAY_AUDIT_HMAC_SECRET is required in production, staging, and sealed "
        "placed runtimes; refusing to sign audit records with the public development secret"
      )
    log.warning(
      "GATEWAY_AUDIT_HMAC_SECRET is not set; audit args-hash HMAC is keyed "
      "on the public dev-secret constant | failure=true"
    )
    secret = DEV_AUDIT_HMAC_SECRET
  elif strict and secret == DEV_AUDIT_HMAC_SECRET:
    raise AuditHmacSecretError(
      "GATEWAY_AUDIT_HMAC_SECRET must not be the public development secret in "
      "production, staging, or sealed placed runtimes"
    )
  return secret.encode("utf-8")


def get_audit_hmac_key_id() -> str:
  key_id = os.getenv("GATEWAY_AUDIT_HMAC_KEY_ID", "key-1").strip() or "key-1"
  validate_hmac_key_id(key_id)
  return key_id


def validate_hmac_key_id(key_id: str) -> None:
  if not HMAC_KEY_ID_RE.fullmatch(key_id):
    raise ValueError("GATEWAY_AUDIT_HMAC_KEY_ID must match [A-Za-z0-9_.-]{1,64}")


def hmac_value(value: Any, *, deployment_secret: bytes, key_id: str | None = None) -> str:
  resolved_key_id = key_id or get_audit_hmac_key_id()
  validate_hmac_key_id(resolved_key_id)
  digest = hmac.new(
    deployment_secret,
    _canonical_leaf(value).encode("utf-8"),
    hashlib.sha256,
  ).hexdigest()
  return f"hmac-sha256-v1:{resolved_key_id}:{digest}"


def redact_tool_input(
  tool_name: str,
  tool_input: dict[str, Any] | None,
  *,
  server_name: str | None = None,
  deployment_secret: bytes,
  redaction_scope: str = "fresh_raw",
  key_id: str | None = None,
) -> dict[str, Any]:
  _ = tool_name, server_name, deployment_secret, redaction_scope, key_id
  from .secret_boundary import sanitize_boundary_value, sanitization_failure_tool_input

  sanitized = sanitize_boundary_value(tool_input or {}, sink="tool_input")
  return sanitized if isinstance(sanitized, dict) else sanitization_failure_tool_input()


def _canonical_leaf(value: Any) -> str:
  if isinstance(value, bytes):
    return value.hex()
  if isinstance(value, (str, int, float, bool)) or value is None:
    return str(value)
  return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
