"""Per-order WebAuthn passkey enrollment, management, and challenge doors.

Exposes the person-session passkey doors specified in
``docs/design/a-per-order-passkey-confirms-each-live-order-2026-11-13.md``:
- ``GET {prefix}/approvals/passkeys``
- ``POST {prefix}/approvals/passkeys/register/begin``
- ``POST {prefix}/approvals/passkeys/register/finish``
- ``POST {prefix}/approvals/passkeys/ceremony/begin``
- ``POST {prefix}/approvals/passkeys/vouch/finish``
- ``POST {prefix}/approvals/passkeys/{credential_id}/revoke``
- ``POST {prefix}/approvals/{approval_id}/passkey-challenge``

Every door stays thin and delegates through the approval store port
(``SQLiteApprovalStore`` unplaced, or ``RemoteApprovalRequestStore`` ->
``RuntimeApprovalService`` placed).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from .approval_policy import (
  MONEY_BOUNDARY_TOOL_CLASSES,
  order_decision_digest,
)
from .approval_store import APPROVAL_STORE_UNAVAILABLE_ERRORS
from .approvals import _resolve_store_and_policy
from .connection_ceremony import PRESENCE_GRANT_HEADER
from .session import AuthManager, GatewaySession, session_owner_user_id
from .single_user_policy import (
  PasskeyError,
  encode_b64url_unpadded,
)

_NO_STORE = {"Cache-Control": "private, no-store"}

_PASSKEY_REFUSAL_STATUS: dict[str, int] = {
  "order_decision_requires_passkey": 403,
  "passkey_assertion_refused": 403,
  "passkey_registration_refused": 403,
  "passkey_requires_signed_in_person": 403,
  "passkey_step_up_required": 403,
  "passkey_subsystem_unavailable": 503,
  "passkey_unknown_credential": 404,
}


class RegisterBeginRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  vouch_ticket_id: str | None = None


class CeremonyBeginRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  purpose: Literal["add_vouch", "revoke"]
  target_credential_id: str | None = None


class VouchFinishRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  ceremony_id: str
  assertion: dict[str, Any]


class RevokePasskeyRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  ceremony_id: str | None = None
  assertion: dict[str, Any] | None = None


def _refusal(code: str, status: int, **extra: Any) -> JSONResponse:
  return JSONResponse({"code": code, "error": code, **extra}, status_code=status, headers=_NO_STORE)


def _session_reauth_epoch(session: GatewaySession) -> int | None:
  """Return fresh reauth epoch seconds from a signed-in non-development person session."""
  if not session.signed_in_person or session.sign_in_method == "development":
    return None
  raw = session.signed_in_at
  if isinstance(raw, datetime):
    return int(raw.astimezone(UTC).timestamp())
  if isinstance(raw, str) and raw.strip():
    try:
      parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
      if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
      return int(parsed.astimezone(UTC).timestamp())
    except ValueError:
      return None
  return None


def _require_signed_in_person(request: Request, *, auth: AuthManager) -> tuple[GatewaySession, str] | JSONResponse:
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  session, caller_kind = auth.verify_token_caller_kind(token)
  if caller_kind != "human" or not session.signed_in_person:
    return _refusal("passkey_requires_signed_in_person", 403)
  if session.sign_in_method == "development":
    return _refusal("passkey_requires_signed_in_person", 403)
  return session, session_owner_user_id(session)


async def _read_json_body(request: Request) -> dict[str, Any] | JSONResponse:
  raw = await request.body()
  if not raw or not raw.strip():
    return {}
  try:
    parsed = await request.json()
  except Exception:
    return _refusal("malformed_passkey_request", 422)
  if not isinstance(parsed, dict):
    return _refusal("malformed_passkey_request", 422)
  return parsed


async def list_passkeys_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  verified = _require_signed_in_person(request, auth=auth)
  if isinstance(verified, JSONResponse):
    return verified
  session, owner_user_id = verified
  store, _ = _resolve_store_and_policy(target_session=session, app_state=request.app.state)
  if store is None:
    return _refusal("passkey_subsystem_unavailable", 503)
  try:
    result = await store.passkey_list(tenant_storage_id=owner_user_id)
  except PasskeyError as exc:
    return _refusal(exc.code, _PASSKEY_REFUSAL_STATUS.get(exc.code, 403))
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    return _refusal("passkey_subsystem_unavailable", 503)

  return JSONResponse(result, headers=_NO_STORE)


async def register_begin_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  verified = _require_signed_in_person(request, auth=auth)
  if isinstance(verified, JSONResponse):
    return verified
  session, owner_user_id = verified
  body = await _read_json_body(request)
  if isinstance(body, JSONResponse):
    return body
  try:
    parsed = RegisterBeginRequest.model_validate(body)
  except ValidationError:
    return _refusal("malformed_passkey_request", 422)

  store, _ = _resolve_store_and_policy(target_session=session, app_state=request.app.state)
  if store is None:
    return _refusal("passkey_subsystem_unavailable", 503)
  presence_grant = request.headers.get(PRESENCE_GRANT_HEADER)
  reauth_at = None if parsed.vouch_ticket_id is not None else _session_reauth_epoch(session)
  try:
    opts = await store.passkey_register_begin(
      tenant_storage_id=owner_user_id,
      vouch_ticket_id=parsed.vouch_ticket_id,
      reauth_at=reauth_at,
      presence_grant=presence_grant,
    )
  except PasskeyError as exc:
    return _refusal(exc.code, _PASSKEY_REFUSAL_STATUS.get(exc.code, 403))
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    return _refusal("passkey_subsystem_unavailable", 503)

  user_name = session.user_email or owner_user_id
  return JSONResponse(
    {
      "ceremony_id": opts["ceremony_id"],
      "mode": opts["mode"],
      "challenge": opts["challenge"],
      "rp": {"id": opts["rp_id"], "name": "Hank"},
      "user": {
        "id": opts["user_handle"],
        "name": user_name,
        "displayName": user_name,
      },
      "pubKeyCredParams": [
        {"type": "public-key", "alg": alg} for alg in opts["pub_key_cred_params"]
      ],
      "authenticatorSelection": {
        "userVerification": opts["user_verification"],
        "residentKey": "preferred",
      },
      "attestation": "none",
      "excludeCredentials": [
        {"type": "public-key", "id": cid} for cid in opts["exclude_credential_ids"]
      ],
      "expires_at": opts["expires_at"],
    },
    headers=_NO_STORE,
  )


async def register_finish_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  verified = _require_signed_in_person(request, auth=auth)
  if isinstance(verified, JSONResponse):
    return verified
  session, owner_user_id = verified
  body = await _read_json_body(request)
  if isinstance(body, JSONResponse):
    return body

  store, _ = _resolve_store_and_policy(target_session=session, app_state=request.app.state)
  if store is None:
    return _refusal("passkey_subsystem_unavailable", 503)
  presence_grant = request.headers.get(PRESENCE_GRANT_HEADER)
  reauth_at = _session_reauth_epoch(session)
  try:
    result = await store.passkey_register_finish(
      tenant_storage_id=owner_user_id,
      registration=body,
      reauth_at=reauth_at,
      presence_grant=presence_grant,
    )
  except PasskeyError as exc:
    return _refusal(exc.code, _PASSKEY_REFUSAL_STATUS.get(exc.code, 403))
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    return _refusal("passkey_subsystem_unavailable", 503)

  return JSONResponse(result, status_code=201, headers=_NO_STORE)


async def ceremony_begin_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  verified = _require_signed_in_person(request, auth=auth)
  if isinstance(verified, JSONResponse):
    return verified
  session, owner_user_id = verified
  body = await _read_json_body(request)
  if isinstance(body, JSONResponse):
    return body
  try:
    parsed = CeremonyBeginRequest.model_validate(body)
  except ValidationError:
    return _refusal("malformed_passkey_request", 422)

  store, _ = _resolve_store_and_policy(target_session=session, app_state=request.app.state)
  if store is None:
    return _refusal("passkey_subsystem_unavailable", 503)
  presence_grant = request.headers.get(PRESENCE_GRANT_HEADER)
  try:
    result = await store.passkey_ceremony_begin(
      tenant_storage_id=owner_user_id,
      purpose=parsed.purpose,
      target_credential_id=parsed.target_credential_id,
      presence_grant=presence_grant,
    )
  except PasskeyError as exc:
    return _refusal(exc.code, _PASSKEY_REFUSAL_STATUS.get(exc.code, 403))
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    return _refusal("passkey_subsystem_unavailable", 503)

  return JSONResponse(result, headers=_NO_STORE)


async def vouch_finish_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  verified = _require_signed_in_person(request, auth=auth)
  if isinstance(verified, JSONResponse):
    return verified
  session, owner_user_id = verified
  body = await _read_json_body(request)
  if isinstance(body, JSONResponse):
    return body
  try:
    parsed = VouchFinishRequest.model_validate(body)
  except ValidationError:
    return _refusal("malformed_passkey_request", 422)

  store, _ = _resolve_store_and_policy(target_session=session, app_state=request.app.state)
  if store is None:
    return _refusal("passkey_subsystem_unavailable", 503)
  presence_grant = request.headers.get(PRESENCE_GRANT_HEADER)
  try:
    result = await store.passkey_vouch_finish(
      tenant_storage_id=owner_user_id,
      ceremony_id=parsed.ceremony_id,
      assertion=parsed.assertion,
      presence_grant=presence_grant,
    )
  except PasskeyError as exc:
    return _refusal(exc.code, _PASSKEY_REFUSAL_STATUS.get(exc.code, 403))
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    return _refusal("passkey_subsystem_unavailable", 503)

  return JSONResponse(result, headers=_NO_STORE)


async def revoke_passkey_response(
  request: Request,
  credential_id: str,
  *,
  auth: AuthManager,
) -> JSONResponse:
  verified = _require_signed_in_person(request, auth=auth)
  if isinstance(verified, JSONResponse):
    return verified
  session, owner_user_id = verified
  body = await _read_json_body(request)
  if isinstance(body, JSONResponse):
    return body
  try:
    parsed = RevokePasskeyRequest.model_validate(body)
  except ValidationError:
    return _refusal("malformed_passkey_request", 422)

  store, _ = _resolve_store_and_policy(target_session=session, app_state=request.app.state)
  if store is None:
    return _refusal("passkey_subsystem_unavailable", 503)
  presence_grant = request.headers.get(PRESENCE_GRANT_HEADER)
  reauth_at = _session_reauth_epoch(session)
  try:
    result = await store.passkey_revoke(
      tenant_storage_id=owner_user_id,
      credential_id=credential_id,
      ceremony_id=parsed.ceremony_id,
      assertion=parsed.assertion,
      reauth_at=reauth_at,
      presence_grant=presence_grant,
    )
  except PasskeyError as exc:
    return _refusal(exc.code, _PASSKEY_REFUSAL_STATUS.get(exc.code, 403))
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    return _refusal("passkey_subsystem_unavailable", 503)

  return JSONResponse(result, headers=_NO_STORE)


async def approval_passkey_challenge_response(
  request: Request,
  approval_id: str,
  *,
  auth: AuthManager,
) -> JSONResponse:
  """Compute the §3.1 order-decision challenge and usable allowCredentials for one pending approval."""
  verified = _require_signed_in_person(request, auth=auth)
  if isinstance(verified, JSONResponse):
    return verified
  session, owner_user_id = verified
  store, _ = _resolve_store_and_policy(target_session=session, app_state=request.app.state)
  if store is None:
    return _refusal("passkey_subsystem_unavailable", 503)
  try:
    approval = await store.get(approval_id)
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    return _refusal("passkey_subsystem_unavailable", 503)
  if approval is None or approval.user_id != owner_user_id:
    return _refusal("approval_not_found", 404)
  if approval.state != "pending_user":
    return _refusal("approval_not_pending", 409)
  if approval.tool_class not in MONEY_BOUNDARY_TOOL_CLASSES or approval.trade_record is None:
    return _refusal("approval_does_not_require_passkey", 400)

  try:
    listed = await store.passkey_list(tenant_storage_id=owner_user_id)
  except PasskeyError as exc:
    return _refusal(exc.code, _PASSKEY_REFUSAL_STATUS.get(exc.code, 403))
  except APPROVAL_STORE_UNAVAILABLE_ERRORS:
    return _refusal("passkey_subsystem_unavailable", 503)

  rp_id = listed.get("rp_id")
  allow_ids = listed.get("usable_credential_ids") or []
  if not isinstance(rp_id, str) or not rp_id.strip():
    return _refusal("passkey_subsystem_unavailable", 503)

  try:
    digest = order_decision_digest(
      rp_id=rp_id,
      user=owner_user_id,
      handle_kind="approval",
      handle_id=approval_id,
      record=approval.trade_record,
    )
  except ValueError:
    return _refusal("passkey_assertion_refused", 403)

  return JSONResponse(
    {
      "approval_id": approval_id,
      "challenge": encode_b64url_unpadded(digest),
      "rp_id": rp_id,
      "allow_credentials": [{"type": "public-key", "id": cid} for cid in allow_ids],
      "has_usable_passkey": bool(allow_ids),
      "user_verification": "required",
    },
    headers=_NO_STORE,
  )
