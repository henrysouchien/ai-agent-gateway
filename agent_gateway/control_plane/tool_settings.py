"""The user's tool-settings route: read and replace their rules document.

Design ``docs/design/tool-availability-settings-one-owner-2026-11-11.md``,
*The settings*. The route asks one store, the application's
(``GatewayServerConfig.tool_settings_store_for``), and nothing else: it accepts
no approval key and writes nothing to the approval store. Anyone signed in
reads their own document. Only a person changes it, known by the caller kind of
the bearer (``AuthManager.verify_token_caller_kind``), never by channel or
role; a shared community login has no one who may change it. A write answers
only after the store says it is durable.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from agent_gateway.session import AuthManager, CallerKind, GatewaySession, session_owner_user_id
from agent_gateway.session_capabilities import is_shared_community_session
from agent_gateway.tool_availability import ToolRulesError
from agent_gateway.tool_settings_store import (
  ToolSettingsStore,
  ToolSettingsStoreFor,
  ToolSettingsStoreUnavailable,
  ToolSettingsUnreadable,
  decode_tool_settings_json,
  empty_tool_settings_document,
)


_NO_STORE = {"Cache-Control": "private, no-store"}


def _refusal(status_code: int, code: str, message: str, **fields: Any) -> JSONResponse:
  return JSONResponse(
    {"error": code, "message": message, **fields},
    status_code=status_code,
    headers=_NO_STORE,
  )


def tool_settings_unreadable_response(exc: ToolSettingsUnreadable) -> JSONResponse:
  return _refusal(
    409,
    "tool_settings_unreadable",
    f"Your stored tool settings ({exc.source}) cannot be read ({exc.where}: {exc.problem}) "
    f"and were left as they are: {exc.repair}.",
    source=exc.source,
    where=exc.where,
    problem=exc.problem,
    repair=exc.repair,
  )


def tool_settings_store_unavailable_response(exc: ToolSettingsStoreUnavailable) -> JSONResponse:
  return _refusal(
    503,
    "tool_settings_store_unavailable",
    f"Your tool settings could not be read or stored ({exc.source}: {exc.problem}); "
    "nothing was changed. Try again, and read them back with `hank control tool-settings`.",
    source=exc.source,
    problem=exc.problem,
  )


_NOT_CONFIGURED = (
  503,
  "tool_settings_store_not_configured",
  "This gateway was started without a tool settings store, so tool settings "
  "cannot be read or changed here.",
)


def _writer_refusal(session: GatewaySession, caller_kind: CallerKind | None) -> JSONResponse | None:
  """Only a person changes their tool settings; an agent's change is another door's."""
  if caller_kind is None:
    return _refusal(
      403,
      "tool_settings_login_unrecognised",
      "This login is not recognised as a login you use yourself, so it cannot change "
      "your tool settings. Sign in again from the app you use yourself.",
    )
  if caller_kind != "human":
    return _refusal(
      403,
      "tool_settings_need_your_own_login",
      "This request came from a login a program uses, so it cannot change your tool "
      "settings. Change them from a login you use yourself.",
    )
  if is_shared_community_session(session):
    return _refusal(
      403,
      "tool_settings_shared_login",
      "This login is shared by many people, so it runs on the product's tool "
      "defaults and its tool settings cannot be changed.",
    )
  return None


def build_tool_settings_router(
  *,
  auth: AuthManager,
  store_for: ToolSettingsStoreFor | None,
) -> APIRouter:
  router = APIRouter(prefix="/tool-settings")

  async def _answer(
    request: Request,
    *,
    writes: bool,
    act: Callable[[ToolSettingsStore], Awaitable[JSONResponse]],
  ) -> JSONResponse:
    token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
    session, caller_kind = auth.verify_token_caller_kind(token)
    if writes:
      refusal = _writer_refusal(session, caller_kind)
      if refusal is not None:
        return refusal
    if store_for is None:
      return _refusal(*_NOT_CONFIGURED)
    try:
      return await act(store_for(session_owner_user_id(session)))
    except ToolSettingsUnreadable as exc:
      return tool_settings_unreadable_response(exc)
    except ToolSettingsStoreUnavailable as exc:
      return tool_settings_store_unavailable_response(exc)

  @router.get("", response_model=None)
  async def get_tool_settings(request: Request) -> JSONResponse:
    """The signed-in user's rules document; the empty document when they have none."""

    async def act(store: ToolSettingsStore) -> JSONResponse:
      settings = await asyncio.to_thread(store.read_tool_settings)
      return JSONResponse(settings.to_json(), headers=_NO_STORE)

    return await _answer(request, writes=False, act=act)

  @router.put("", response_model=None)
  async def put_tool_settings(request: Request) -> JSONResponse:
    """Replace the user's whole rules document; answers once it is durable."""

    async def act(store: ToolSettingsStore) -> JSONResponse:
      try:
        document = decode_tool_settings_json(await request.body(), source="submitted tool settings")
        settings = await asyncio.to_thread(store.replace_tool_settings, document)
      except ToolRulesError as exc:
        return _refusal(
          422,
          "tool_settings_refused",
          f"The tool settings were not saved: {exc.where}: {exc.problem}.",
          where=exc.where,
          problem=exc.problem,
        )
      return JSONResponse(settings.to_json(), headers=_NO_STORE)

    return await _answer(request, writes=True, act=act)

  @router.delete("", response_model=None)
  async def reset_tool_settings(request: Request) -> JSONResponse:
    """Remove the user's stored settings, readable or not, so the product defaults apply."""

    async def act(store: ToolSettingsStore) -> JSONResponse:
      await asyncio.to_thread(store.reset_tool_settings)
      return JSONResponse(empty_tool_settings_document(), headers=_NO_STORE)

    return await _answer(request, writes=True, act=act)

  return router


__all__ = [
  "build_tool_settings_router",
  "tool_settings_store_unavailable_response",
  "tool_settings_unreadable_response",
]
