"""The connection ceremony's doors, at the approval owner.

``POST {prefix}/approvals/connections/codes``, ``POST {prefix}/approvals/connections/redeem``,
``GET {prefix}/approvals/connections``, ``PATCH`` and ``DELETE {prefix}/approvals/connections/{connection_id}``
(docs/queue/connection-ceremony-routes-at-the-approval-owner.md, "The route contract";
docs/design/a-person-connects-a-channel-and-keys-carry-no-holder-word-2026-11-12.md
section 3.2).

Person-session doors in the trade decision door's form: Risk's server calls them with the
person's session bearer, and only a fresh web sign-in (``GatewaySession.signed_in_person``)
connects, re-levels or revokes a channel. A signed-claim request, or any session without
that presence, writes nothing. The person is the session's owner, never the body; the
record is the keeper's, reached through the store port, so every door is one store call.
Error bodies carry a ``code`` and never echo a request value.

Terminal redemption (``POST {prefix}/approvals/connections/redeem``, ``hank connect``) spends a
single-use ``cli`` code over the person's authenticated terminal session and mints a 128-bit
device credential stored only as its sha256. Later terminal sessions present that credential in
``X-Hank-Connection-Credential`` at session init to bind verified presence.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError

from .approval_remote import is_unknown_operation_refusal
from .approval_store import APPROVAL_STORE_UNAVAILABLE_ERRORS
from .approvals import _resolve_store_and_policy, caller_kind_from_presence
from .person_connections import (
  CONNECTION_CODE_LENGTH,
  TERMINAL_CREDENTIAL_LENGTH,
  ConnectionChannel,
  ConnectionLevel,
  PersonConnection,
  PersonConnectionError,
  hash_session_id,
  hash_terminal_credential,
  new_terminal_credential,
  normalise_code,
)
from .session import (
  AGENT_TOOL_CALLBACK_PURPOSE,
  AUTONOMOUS_RUNTIME_SESSION_PURPOSE,
  AuthManager,
  GatewaySession,
  session_owner_user_id,
)

CONNECTION_REQUIRES_SIGNED_IN_PERSON = "connection_requires_signed_in_person"

# Henry's wording (henry-items 329; Form C section 6, Decision 1), shown by the web page
# before the person creates a code for a terminal or the pane.
LOCAL_CREDENTIAL_CAVEAT = (
  "Programs that run on this computer under your login, including AI agents, can use this "
  "connection to approve or deny requests as you. Orders always need you to confirm on the "
  "web. You can revoke this connection, or set it to deny-only, at any time in your Hank "
  "settings."
)
_CAVEAT_CHANNELS = frozenset({"excel", "cli"})

_CONNECTION_ID_RE = re.compile(r"[0-9a-f]{32}")
_CODE_RE = re.compile(rf"[A-Z2-7]{{{CONNECTION_CODE_LENGTH}}}")
_TERMINAL_CREDENTIAL_RE = re.compile(rf"[0-9a-f]{{{TERMINAL_CREDENTIAL_LENGTH}}}")
_MAX_SUBJECT_DISPLAY_LENGTH = 64
_REFUSAL_STATUS: dict[str, int] = {
  "too_many_open_codes": 429,
  "unknown_connection": 404,
  "unknown_code": 404,
  "code_expired": 410,
  "code_consumed": 409,
  "already_connected": 409,
  "code_wrong_channel": 403,
  "code_wrong_person": 403,
  "connection_requires_signed_in_person": 403,
}

# The router verifies a fresh web sign-in and sends the keeper's single-use grant with the
# person's request; the door passes it through. Unplaced (a local store), it is not read.
PRESENCE_GRANT_HEADER = "X-Hank-Presence-Grant"
# Presented by a connected terminal (`hank connect`) at session init; never stored raw.
CONNECTION_CREDENTIAL_HEADER = "X-Hank-Connection-Credential"

_NO_STORE = {"Cache-Control": "private, no-store"}


class MintCodeRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  channel: ConnectionChannel
  level: ConnectionLevel = "decides"


class SetLevelRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  level: ConnectionLevel


class RedeemCliConnectionRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  code: StrictStr
  subject_display: StrictStr = "terminal"


def _refusal(code: str, status: int, **extra: Any) -> JSONResponse:
  return JSONResponse({"code": code, **extra}, status_code=status, headers=_NO_STORE)


def _malformed() -> JSONResponse:
  return _refusal("malformed_connection_request", 422)


def _iso(moment: datetime | None) -> str | None:
  return None if moment is None else moment.isoformat()


def _expiry(moment: datetime) -> str:
  """A code's expiry for the wire: ISO 8601 UTC with `Z`, whole seconds (the record stores it so)."""
  return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def connection_body(connection: PersonConnection) -> dict[str, Any]:
  return {
    "connection_id": connection.connection_id,
    "channel": connection.channel,
    "subject_display": connection.subject_display,
    "level": connection.level,
    "created_at": _iso(connection.created_at),
    "revoked_at": _iso(connection.revoked_at),
  }


def _signed_in_session(request: Request, auth: AuthManager) -> GatewaySession | JSONResponse:
  """The caller's session, only when a person presents it from a fresh web sign-in. Authenticates
  before any body is read; the delegated tool-callback bearer of the same session is an agent's."""
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  session, caller_kind = auth.verify_token_caller_kind(token)
  if caller_kind != "human" or not session.signed_in_person:
    return _refusal(CONNECTION_REQUIRES_SIGNED_IN_PERSON, 403)
  return session


async def _read_object(request: Request) -> object | JSONResponse:
  try:
    return await request.json()
  except ValueError:
    return _malformed()


async def _through_store(
  request: Request, session: GatewaySession, operation: str,
  call: Callable[[Any, str], Awaitable[JSONResponse]],
) -> JSONResponse:
  """One store call for the session's person, with the refusals every door answers alike."""
  store, _policy = _resolve_store_and_policy(
    target_session=session, app_state=request.app.state,
  )
  if store is None:
    return _refusal("approval_subsystem_unavailable", 503)
  try:
    return await call(store, session_owner_user_id(session))
  except PersonConnectionError as exc:
    status = _REFUSAL_STATUS.get(exc.code)
    if status is None:
      raise
    return _refusal(exc.code, status)
  except Exception as exc:
    if is_unknown_operation_refusal(exc, operation):
      # A keeper that predates the operation: nothing was recorded; no retry helps.
      return _refusal("keeper_not_ready", 503)
    if isinstance(exc, APPROVAL_STORE_UNAVAILABLE_ERRORS):
      return _refusal(
        "approval_ledger_unavailable", 503,
        retryable=bool(getattr(exc, "retryable", False)),
      )
    raise


async def mint_code_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  session = _signed_in_session(request, auth)
  if isinstance(session, JSONResponse):
    return session
  raw = await _read_object(request)
  if isinstance(raw, JSONResponse):
    return raw
  try:
    body = MintCodeRequest.model_validate(raw)
  except ValidationError:
    return _malformed()
  created_by_session = hash_session_id(session.session_id)
  grant = request.headers.get(PRESENCE_GRANT_HEADER)

  async def mint(store: Any, person: str) -> JSONResponse:
    minted = await store.connection_code_mint(
      tenant_storage_id=person, channel=body.channel, level=body.level,
      created_by_session=created_by_session, presence_grant=grant,
    )
    return JSONResponse(
      {
        "code": minted.code,
        "channel": minted.channel,
        "level": minted.level,
        "expires_at": _expiry(minted.expires_at),
        "target": {"email": session.user_email},
        "caveat": LOCAL_CREDENTIAL_CAVEAT if minted.channel in _CAVEAT_CHANNELS else None,
      },
      status_code=201, headers=_NO_STORE,
    )

  return await _through_store(request, session, "connection.code_mint", mint)


async def list_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  session = _signed_in_session(request, auth)
  if isinstance(session, JSONResponse):
    return session

  async def listing(store: Any, person: str) -> JSONResponse:
    record = await store.connection_list(tenant_storage_id=person)
    return JSONResponse(
      {
        "connections": [connection_body(item) for item in record.connections],
        "open_codes": [
          {
            "channel": code.channel,
            "level": code.level,
            "expires_at": _expiry(code.expires_at),
          }
          for code in record.open_codes
        ],
      },
      headers=_NO_STORE,
    )

  return await _through_store(request, session, "connection.list", listing)


async def set_level_response(
  request: Request, connection_id: str, *, auth: AuthManager,
) -> JSONResponse:
  session = _signed_in_session(request, auth)
  if isinstance(session, JSONResponse):
    return session
  raw = await _read_object(request)
  if isinstance(raw, JSONResponse):
    return raw
  try:
    body = SetLevelRequest.model_validate(raw)
  except ValidationError:
    return _malformed()
  if _CONNECTION_ID_RE.fullmatch(connection_id) is None:
    return _refusal("unknown_connection", 404)

  async def set_level(store: Any, person: str) -> JSONResponse:
    connection = await store.connection_set_level(
      tenant_storage_id=person, connection_id=connection_id, level=body.level,
      presence_grant=request.headers.get(PRESENCE_GRANT_HEADER),
    )
    return JSONResponse(connection_body(connection), headers=_NO_STORE)

  return await _through_store(request, session, "connection.set_level", set_level)


async def revoke_response(
  request: Request, connection_id: str, *, auth: AuthManager,
) -> JSONResponse:
  session = _signed_in_session(request, auth)
  if isinstance(session, JSONResponse):
    return session
  if _CONNECTION_ID_RE.fullmatch(connection_id) is None:
    return _refusal("unknown_connection", 404)

  async def revoke(store: Any, person: str) -> JSONResponse:
    connection = await store.connection_revoke(
      tenant_storage_id=person, connection_id=connection_id,
      presence_grant=request.headers.get(PRESENCE_GRANT_HEADER),
    )
    return JSONResponse(connection_body(connection), headers=_NO_STORE)

  return await _through_store(request, session, "connection.revoke", revoke)


def _valid_subject_display(raw: str) -> str | None:
  cleaned = raw.strip()
  if not cleaned or len(cleaned) > _MAX_SUBJECT_DISPLAY_LENGTH:
    return None
  if any(not ch.isprintable() or ch in "\r\n\t" for ch in cleaned):
    return None
  return cleaned


async def redeem_cli_response(request: Request, *, auth: AuthManager) -> JSONResponse:
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  session, token_payload = auth.verify_token_with_payload(token)
  if token_payload.get("purpose") == AGENT_TOOL_CALLBACK_PURPOSE:
    return _refusal("code_wrong_channel", 403)
  if session.channel is not None and session.channel != "cli":
    return _refusal("code_wrong_channel", 403)
  raw = await _read_object(request)
  if isinstance(raw, JSONResponse):
    return raw
  try:
    body = RedeemCliConnectionRequest.model_validate(raw)
  except ValidationError:
    return _malformed()
  normalized_code = normalise_code(body.code)
  subject_display = _valid_subject_display(body.subject_display)
  if _CODE_RE.fullmatch(normalized_code) is None or subject_display is None:
    return _malformed()
  credential = new_terminal_credential()
  subject = hash_terminal_credential(credential)

  async def redeem(store: Any, person: str) -> JSONResponse:
    connection = await store.connection_redeem_for_person(
      tenant_storage_id=person,
      code=normalized_code,
      channel="cli",
      subject=subject,
      subject_display=subject_display,
    )
    return JSONResponse(
      {
        **connection_body(connection),
        "credential": credential,
        "target": {"email": session.user_email},
        "caveat": LOCAL_CREDENTIAL_CAVEAT,
      },
      status_code=201,
      headers=_NO_STORE,
    )

  return await _through_store(request, session, "connection.redeem_for_person", redeem)


async def bind_terminal_connection(
  request: Request,
  session: GatewaySession,
  *,
  app_state: Any,
  claimed_channel: str | None = None,
  context: Mapping[str, Any] | None = None,
) -> None:
  """Bind a verified live `cli` connection from `X-Hank-Connection-Credential`, or leave `agent`."""
  session.connection_id = None
  session.connection_level = None
  session.caller_kind = caller_kind_from_presence(signed_in_person=session.signed_in_person)
  if isinstance(context, Mapping) and context.get("purpose") == AUTONOMOUS_RUNTIME_SESSION_PURPOSE:
    return
  effective_channel = session.channel if session.channel is not None else claimed_channel
  if effective_channel != "cli":
    return
  supplied = request.headers.getlist(CONNECTION_CREDENTIAL_HEADER)
  if len(supplied) != 1:
    return
  credential = supplied[0].strip().lower()
  if _TERMINAL_CREDENTIAL_RE.fullmatch(credential) is None:
    return
  store, _policy = _resolve_store_and_policy(target_session=session, app_state=app_state)
  if store is None:
    return
  try:
    verified = await store.connection_verify(
      tenant_storage_id=session_owner_user_id(session),
      channel="cli",
      subject=hash_terminal_credential(credential),
    )
  except Exception as exc:
    if is_unknown_operation_refusal(exc, "connection.verify") or isinstance(
      exc, APPROVAL_STORE_UNAVAILABLE_ERRORS
    ):
      return
    raise
  if verified is None:
    return
  session.connection_id = verified.connection_id
  session.connection_level = verified.level
  session.caller_kind = caller_kind_from_presence(
    signed_in_person=session.signed_in_person,
    connection_level=verified.level,
  )


__all__ = [
  "CONNECTION_CREDENTIAL_HEADER",
  "PRESENCE_GRANT_HEADER",
  "CONNECTION_REQUIRES_SIGNED_IN_PERSON",
  "LOCAL_CREDENTIAL_CAVEAT",
  "bind_terminal_connection",
  "connection_body",
  "list_response",
  "mint_code_response",
  "redeem_cli_response",
  "revoke_response",
  "set_level_response",
]
