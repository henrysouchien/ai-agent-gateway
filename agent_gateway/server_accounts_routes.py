"""Authenticated product routes for the signed-in user's Accounts (w-852676, Piece 11).

All routes act strictly on the authenticated session's user. Request payloads never
accept a user_id, risk_user_id, store path, or file path.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Mapping

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from hank_model_transport.user_provider_keys import UserProviderKeyError

from .accounts import (
  AccountsOperationError,
  SubscriptionLoader,
  UserKeyClientProtocol,
  add_user_api_key,
  build_user_accounts_document,
  set_user_account_status,
)
from .session import AuthManager, GatewaySession
from .user_provider_keys_client import EnrolmentRefused

ACCOUNTS_ROUTE_PREFIX = "/api/accounts"


class _AddApiKeyRequest(BaseModel):
  model_config = ConfigDict(extra="forbid", strict=True)
  api_key: str
  label: str = "web"


def _session_identity(session: GatewaySession) -> tuple[str, int, bool]:
  user_id = str(getattr(session, "owner_user_id", None) or getattr(session, "user_id", "") or "").strip()
  risk_user_id = int(getattr(session, "risk_user_id", 0) or 0)
  is_owner = bool(risk_user_id == 1 or getattr(session, "role", "") == "owner")
  return user_id, risk_user_id, is_owner


def _json_no_store(payload: dict[str, Any], *, status_code: int = 200) -> JSONResponse:
  return JSONResponse(payload, status_code=status_code, headers={"Cache-Control": "no-store"})


def _handle_accounts_error(exc: Exception) -> HTTPException:
  if isinstance(exc, AccountsOperationError):
    return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message})
  if isinstance(exc, EnrolmentRefused):
    return HTTPException(status_code=400, detail={"code": exc.code, "message": str(exc)})
  if isinstance(exc, UserProviderKeyError):
    return HTTPException(status_code=502, detail={"code": "provider_key_error", "message": str(exc)})
  return HTTPException(status_code=500, detail={"code": "accounts_error", "message": "Account operation failed."})


def build_accounts_router(
  *,
  auth: AuthManager,
  environ_provider: Callable[[], Mapping[str, str] | None] | None = None,
  risk_client_provider: Callable[[], UserKeyClientProtocol | None] | None = None,
  subscription_loader: SubscriptionLoader | None = None,
) -> APIRouter:
  """Build authenticated ``/api/accounts`` routes bound to ``auth``."""
  router = APIRouter(prefix=ACCOUNTS_ROUTE_PREFIX, tags=["accounts"])

  def _authenticate(request: Request) -> GatewaySession:
    token = auth.get_bearer_token(request.headers.get("authorization"))
    return auth.verify_token(token)

  def _deps() -> tuple[Mapping[str, str] | None, UserKeyClientProtocol | None]:
    env = environ_provider() if environ_provider is not None else None
    client = risk_client_provider() if risk_client_provider is not None else None
    return env, client

  @router.get("")
  async def get_accounts(request: Request) -> JSONResponse:
    session = _authenticate(request)
    user_id, risk_user_id, is_owner = _session_identity(session)
    env, client = _deps()
    try:
      doc = await asyncio.to_thread(
        build_user_accounts_document,
        user_id=user_id,
        risk_user_id=risk_user_id,
        is_owner=is_owner,
        environ=env,
        risk_client=client,
        subscription_loader=subscription_loader,
      )
    except Exception as exc:
      raise _handle_accounts_error(exc) from None
    return _json_no_store(doc)

  @router.post("/{provider}/api-key")
  async def post_api_key(provider: str, payload: _AddApiKeyRequest, request: Request) -> JSONResponse:
    session = _authenticate(request)
    user_id, risk_user_id, is_owner = _session_identity(session)
    env, client = _deps()
    try:
      doc = await asyncio.to_thread(
        add_user_api_key,
        user_id=user_id,
        risk_user_id=risk_user_id,
        provider=provider,
        api_key=payload.api_key,
        label=payload.label,
        is_owner=is_owner,
        environ=env,
        risk_client=client,
        subscription_loader=subscription_loader,
      )
    except Exception as exc:
      raise _handle_accounts_error(exc) from None
    return _json_no_store(doc, status_code=201)

  @router.post("/{provider}/{account_id}/disable")
  async def disable_account(provider: str, account_id: str, request: Request) -> JSONResponse:
    session = _authenticate(request)
    user_id, risk_user_id, is_owner = _session_identity(session)
    env, client = _deps()
    try:
      doc = await asyncio.to_thread(
        set_user_account_status,
        user_id=user_id,
        risk_user_id=risk_user_id,
        provider=provider,
        account_id=account_id,
        operation="disable",
        is_owner=is_owner,
        environ=env,
        risk_client=client,
        subscription_loader=subscription_loader,
      )
    except Exception as exc:
      raise _handle_accounts_error(exc) from None
    return _json_no_store(doc)

  @router.post("/{provider}/{account_id}/enable")
  async def enable_account(provider: str, account_id: str, request: Request) -> JSONResponse:
    session = _authenticate(request)
    user_id, risk_user_id, is_owner = _session_identity(session)
    env, client = _deps()
    try:
      doc = await asyncio.to_thread(
        set_user_account_status,
        user_id=user_id,
        risk_user_id=risk_user_id,
        provider=provider,
        account_id=account_id,
        operation="enable",
        is_owner=is_owner,
        environ=env,
        risk_client=client,
        subscription_loader=subscription_loader,
      )
    except Exception as exc:
      raise _handle_accounts_error(exc) from None
    return _json_no_store(doc)

  @router.delete("/{provider}/{account_id}")
  async def delete_account(provider: str, account_id: str, request: Request) -> JSONResponse:
    session = _authenticate(request)
    user_id, risk_user_id, is_owner = _session_identity(session)
    env, client = _deps()
    try:
      doc = await asyncio.to_thread(
        set_user_account_status,
        user_id=user_id,
        risk_user_id=risk_user_id,
        provider=provider,
        account_id=account_id,
        operation="remove",
        is_owner=is_owner,
        environ=env,
        risk_client=client,
        subscription_loader=subscription_loader,
      )
    except Exception as exc:
      raise _handle_accounts_error(exc) from None
    return _json_no_store(doc)

  return router
