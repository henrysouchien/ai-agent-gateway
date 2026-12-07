from __future__ import annotations

import hashlib
import hmac
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Callable, Literal, Mapping

from model_authority.binding import CredentialHandle
from hank_model_transport.capability_execution import MaterializedCredential


AUTONOMOUS_CREDENTIAL_HANDOFF_ENV = (
  "AGENT_AUTONOMOUS_CREDENTIAL_HANDOFF"
)
AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN = "stdin-json-v1"

_HANDOFF_FIELDS = frozenset({
  "version",
  "transport",
  "credential_handle",
  "auth_config",
  "session_token",
  "approval_claim_token",
})
_HANDLE_FIELDS = frozenset({
  "handle_id",
  "provider",
  "principal",
  "tenant_id",
  "actor_id",
})


@dataclass(frozen=True, slots=True)
class AutonomousLaunchSecrets:
  """Non-persisted secrets delivered through the inherited launch pipe."""

  credential: MaterializedCredential
  session_token: str | None
  # The parent's claim for the one approved call this launch continues, or None.
  # It lives in the child's memory only; the signed continuation holds its digest.
  approval_claim_token: str | None = field(default=None, repr=False)


def _closed_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
  payload: dict[str, Any] = {}
  for key, value in pairs:
    if key in payload:
      raise ValueError(
        "autonomous credential handoff contains duplicate fields"
      )
    payload[key] = value
  return payload


def _require_closed_fields(
  payload: dict[str, Any],
  *,
  expected: frozenset[str],
  object_name: str,
) -> None:
  fields = set(payload)
  if fields != expected:
    raise ValueError(
      f"autonomous credential handoff {object_name} has invalid fields"
    )


def _handle_payload(handle: CredentialHandle) -> dict[str, str | None]:
  return {
    "handle_id": handle.handle_id,
    "provider": handle.provider,
    "principal": handle.principal,
    "tenant_id": handle.tenant_id,
    "actor_id": handle.actor_id,
  }


def encode_autonomous_credential_handoff(
  materialized: MaterializedCredential,
  *,
  session_token: str | None = None,
  approval_claim_token: str | None = None,
) -> bytes:
  """Encode launch secrets for the anonymous subprocess pipe."""

  if not isinstance(materialized, MaterializedCredential):
    raise TypeError(
      "autonomous credential handoff requires MaterializedCredential"
    )
  if session_token is not None and (
    type(session_token) is not str
    or not session_token
    or session_token != session_token.strip()
  ):
    raise ValueError("autonomous session token must be canonical text")
  if approval_claim_token is not None and (
    type(approval_claim_token) is not str
    or not approval_claim_token
    or approval_claim_token != approval_claim_token.strip()
  ):
    raise ValueError("autonomous approval claim token must be canonical text")
  payload = {
    "version": 2,
    "transport": AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN,
    "credential_handle": _handle_payload(materialized.handle),
    "auth_config": dict(materialized.auth_config),
    "session_token": session_token,
    "approval_claim_token": approval_claim_token,
  }
  try:
    return json.dumps(
      payload,
      sort_keys=True,
      separators=(",", ":"),
      ensure_ascii=False,
    ).encode("utf-8")
  except (TypeError, ValueError) as exc:
    raise ValueError(
      "autonomous credential material is not JSON serializable"
    ) from exc


def claim_token_sha256(claim_token: str) -> str:
  """The digest a signed continuation holds in place of its claim token."""

  return hashlib.sha256(claim_token.encode("utf-8")).hexdigest()


_CLAIM_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class ApprovalLaunchClaim:
  """The claim a signed approval continuation names, parsed once at admission.

  An approved call names the digest of its claim token; a denied one names
  none. ``claim_token_sha256`` is exactly 64 lowercase hex or ``None``.
  """

  decision: Literal["approved", "denied"]
  claim_token_sha256: str | None

  @classmethod
  def parse(cls, continuation: object) -> "ApprovalLaunchClaim":
    if not isinstance(continuation, Mapping):
      raise ValueError("autonomous approval continuation must be an object")
    decision = continuation.get("decision")
    if decision not in ("approved", "denied"):
      raise ValueError(
        "autonomous approval continuation decision must be approved or denied"
      )
    digest = continuation.get("claim_token_sha256")
    if digest is not None and (
      type(digest) is not str or _CLAIM_DIGEST.fullmatch(digest) is None
    ):
      raise ValueError(
        "autonomous approval continuation claim digest must be 64 lowercase hex"
      )
    if decision == "approved" and digest is None:
      raise ValueError(
        "autonomous approved continuation names no claim token digest"
      )
    if decision == "denied" and digest is not None:
      raise ValueError(
        "autonomous continuation names a claim token digest "
        "though its call is not approved"
      )
    for job_field in ("job_id", "owner_job_id"):
      if job_field in continuation:
        raw_job = continuation[job_field]
        if (
          type(raw_job) is not str
          or not raw_job
          or raw_job != raw_job.strip()
        ):
          raise ValueError(
            f"autonomous approval continuation {job_field} must be a canonical non-empty string"
          )
    return cls(decision=decision, claim_token_sha256=digest)


def continuation_owner_job_id(continuation: Mapping[str, Any]) -> str:
  """Return the verified run-owner job id named by a signed approval continuation."""

  if "job_id" not in continuation:
    raise ValueError("autonomous approval continuation requires job_id")
  job_id = continuation["job_id"]
  if type(job_id) is not str or not job_id or job_id != job_id.strip():
    raise ValueError(
      "autonomous approval continuation job_id must be a canonical non-empty string"
    )
  if "owner_job_id" in continuation:
    owner_job_id = continuation["owner_job_id"]
    if (
      type(owner_job_id) is not str
      or not owner_job_id
      or owner_job_id != owner_job_id.strip()
    ):
      raise ValueError(
        "autonomous approval continuation owner_job_id must be a canonical non-empty string"
      )
    return owner_job_id
  return job_id


def require_claim_token_for_continuation(
  claim: ApprovalLaunchClaim | None, claim_token: str | None,
) -> None:
  """Refuse a launch whose claim token is not the one its signed launch names."""

  expected = claim.claim_token_sha256 if claim is not None else None
  if expected is None:
    if claim_token is not None:
      raise ValueError(
        "autonomous approval claim token was handed to a launch that names none"
      )
    return
  if claim_token is None:
    raise ValueError(
      "autonomous approval claim token is missing for the signed launch"
    )
  if not hmac.compare_digest(
    claim_token_sha256(claim_token).encode("ascii"), expected.encode("ascii"),
  ):
    raise ValueError(
      "autonomous approval claim token does not match the signed launch"
    )


def read_autonomous_launch_secrets(
  *,
  expected_handle_id: str,
  expected_provider: str,
  expected_principal: str,
  expected_tenant_id: str,
  expected_actor_id: str | None,
  stream: BinaryIO | None = None,
  validate_admission: Callable[[CredentialHandle], None] | None = None,
) -> AutonomousLaunchSecrets:
  """Read and validate launch secrets from the inherited stdin pipe."""

  source = stream if stream is not None else sys.stdin.buffer
  try:
    raw = source.read()
  finally:
    if stream is None:
      source.close()
  if not isinstance(raw, bytes) or not raw:
    raise ValueError("autonomous credential handoff is missing")
  try:
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_closed_object)
  except (UnicodeDecodeError, json.JSONDecodeError) as exc:
    raise ValueError("autonomous credential handoff is invalid") from exc
  if not isinstance(payload, dict):
    raise ValueError("autonomous credential handoff must be an object")
  _require_closed_fields(
    payload,
    expected=_HANDOFF_FIELDS,
    object_name="payload",
  )
  if payload["version"] != 2:
    raise ValueError("autonomous credential handoff version is unsupported")
  if payload["transport"] != AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN:
    raise ValueError("autonomous credential handoff transport is invalid")

  raw_handle = payload["credential_handle"]
  if not isinstance(raw_handle, dict):
    raise ValueError(
      "autonomous credential handoff credential_handle must be an object"
    )
  _require_closed_fields(
    raw_handle,
    expected=_HANDLE_FIELDS,
    object_name="credential_handle",
  )
  try:
    handle = CredentialHandle(
      handle_id=raw_handle["handle_id"],
      provider=raw_handle["provider"],
      principal=raw_handle["principal"],
      tenant_id=raw_handle["tenant_id"],
      actor_id=raw_handle["actor_id"],
    )
  except (TypeError, ValueError) as exc:
    raise ValueError(
      "autonomous credential handoff handle is invalid"
    ) from exc
  if (
    handle.handle_id != expected_handle_id
    or handle.provider != expected_provider
    or handle.principal != expected_principal
    or handle.tenant_id != expected_tenant_id
    or handle.actor_id != expected_actor_id
  ):
    raise ValueError(
      "autonomous credential handoff does not match the signed launch"
    )
  if validate_admission is not None:
    validate_admission(handle)

  auth_config = payload["auth_config"]
  if not isinstance(auth_config, dict):
    raise ValueError(
      "autonomous credential handoff auth_config must be an object"
    )
  configured_provider = auth_config.get("provider")
  if (
    not isinstance(configured_provider, str)
    or configured_provider.strip().lower() != handle.provider
  ):
    raise ValueError(
      "autonomous credential handoff provider does not match its handle"
    )
  session_token = payload["session_token"]
  if session_token is not None and (
    type(session_token) is not str
    or not session_token
    or session_token != session_token.strip()
  ):
    raise ValueError("autonomous session token is invalid")
  approval_claim_token = payload["approval_claim_token"]
  if approval_claim_token is not None and (
    type(approval_claim_token) is not str
    or not approval_claim_token
    or approval_claim_token != approval_claim_token.strip()
  ):
    raise ValueError("autonomous approval claim token is invalid")
  return AutonomousLaunchSecrets(
    credential=MaterializedCredential(
      handle=handle,
      auth_config=auth_config,
    ),
    session_token=session_token,
    approval_claim_token=approval_claim_token,
  )


def read_autonomous_credential_handoff(
  *,
  expected_handle_id: str,
  expected_provider: str,
  expected_principal: str,
  expected_tenant_id: str,
  expected_actor_id: str | None,
  stream: BinaryIO | None = None,
  validate_admission: Callable[[CredentialHandle], None] | None = None,
) -> MaterializedCredential:
  """Compatibility projection for callers that only consume the credential."""

  return read_autonomous_launch_secrets(
    expected_handle_id=expected_handle_id,
    expected_provider=expected_provider,
    expected_principal=expected_principal,
    expected_tenant_id=expected_tenant_id,
    expected_actor_id=expected_actor_id,
    stream=stream,
    validate_admission=validate_admission,
  ).credential


__all__ = [
  "AUTONOMOUS_CREDENTIAL_HANDOFF_ENV",
  "AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN",
  "AutonomousLaunchSecrets",
  "claim_token_sha256",
  "ApprovalLaunchClaim",
  "continuation_owner_job_id",
  "require_claim_token_for_continuation",
  "encode_autonomous_credential_handoff",
  "read_autonomous_launch_secrets",
  "read_autonomous_credential_handoff",
]
