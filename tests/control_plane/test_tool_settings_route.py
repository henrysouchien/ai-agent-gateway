from __future__ import annotations

import asyncio
import json
from typing import NoReturn

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_gateway.control_plane import create_control_plane_router
from agent_gateway.approvals import caller_kind_from_presence
from agent_gateway.session import AuthManager, SessionStore
from gateway_test_support.signed_in_session import sign_in
from agent_gateway.session_capabilities import SHARED_COMMUNITY_SUBJECT_CAPABILITY
from agent_gateway.tool_availability import ToolRulesDocument
from agent_gateway.tool_settings_store import (
  ToolSettingsStoreFor,
  accept_tool_settings,
  parse_stored_tool_settings,
)


_SECRET = "tool-settings-route-secret-0123456789"
_URL = "/api/control/tool-settings"


class _NoSkills:
  def list_skills(self) -> tuple:
    return ()

  def list_unlisted_skill_names(self) -> tuple:
    return ()

  def resolve_skill(self, selector: object) -> NoReturn:
    raise AssertionError("tool-settings tests resolve no skill")


class _TextStore:
  """Stand-in for the application's store: one JSON text per tenant."""

  def __init__(self, texts: dict[str, str], storage_id: str) -> None:
    self._texts = texts
    self._storage_id = storage_id

  def read_tool_settings(self) -> ToolRulesDocument:
    text = self._texts.get(self._storage_id)
    if text is None:
      return ToolRulesDocument()
    return parse_stored_tool_settings(text, source="stand-in store")

  def replace_tool_settings(self, document: object) -> ToolRulesDocument:
    settings = accept_tool_settings(document)
    self.read_tool_settings()
    self._texts[self._storage_id] = json.dumps(settings.to_json())
    return settings

  def reset_tool_settings(self) -> None:
    self._texts.pop(self._storage_id, None)


def _app(store_for: ToolSettingsStoreFor | None) -> tuple[TestClient, AuthManager]:
  auth = AuthManager(secret=_SECRET, valid_keys={"gateway-key"}, session_store=SessionStore(ttl=3600))
  app = FastAPI()
  app.include_router(
    create_control_plane_router(
      auth=auth,
      credentials_resolver=None,
      tenant_id=None,
      allow_service_credentials_for_interactive=False,
      route_prefix="/api",
      control_skill_catalog=_NoSkills(),
      tool_settings_store_for=store_for,
    ),
    prefix="/api/control",
  )
  return TestClient(app), auth


@pytest.fixture
def texts() -> dict[str, str]:
  return {}


@pytest.fixture
def gateway(texts: dict[str, str]) -> tuple[TestClient, AuthManager]:
  return _app(lambda storage_id: _TextStore(texts, storage_id))


def _bearer(
  auth: AuthManager,
  *,
  owner: str = "7",
  channel: str = "tui",
  capabilities: frozenset[str] = frozenset(),
  presence: str = "signed_in",
) -> dict[str, str]:
  """A control bearer. `presence`: `signed_in` (a person), `agent` (a key with no presence), or
  `unclassified` (a session no door classified)."""
  session = auth.session_store.create_session(
    api_key_hash="hash", user_id=f"user-{owner}", owner_user_id=owner,
    kind="control", capabilities=capabilities,
  )
  session.channel = channel
  if presence == "signed_in":
    sign_in(session)
  elif presence == "agent":
    session.caller_kind = caller_kind_from_presence(signed_in_person=False)
  return {"Authorization": f"Bearer {auth.issue_token(session)}"}


_DOCUMENT = {
  "version": 1,
  "rules": [{"when": {"agent_type": "analyst"}, "groups": {"fred-mcp": "off"}}],
}


def test_a_document_written_by_a_person_reads_back(gateway: tuple[TestClient, AuthManager]) -> None:
  client, auth = gateway
  headers = _bearer(auth)

  assert client.get(_URL, headers=headers).json() == {"version": 1, "rules": []}

  written = client.put(_URL, headers=headers, json=_DOCUMENT)
  assert written.status_code == 200, written.text
  assert written.json() == _DOCUMENT
  assert client.get(_URL, headers=_bearer(auth, channel="excel")).json() == _DOCUMENT
  assert client.get(_URL, headers=_bearer(auth, owner="8")).json() == {"version": 1, "rules": []}


@pytest.mark.parametrize(
  ("body", "where", "problem"),
  [
    (
      {
        "version": 1,
        "rules": [
          {"when": {"agent_type": "analyst"}, "groups": {"fred-mcp": "off"}},
          {"when": {"surface": "excel"}, "groups": {"fred-mcp": "shown"}},
        ],
      },
      "rules[1].groups.fred-mcp",
      "conflicts with rules[0]",
    ),
    ({"version": 1, "rules": [], "approval_policy": "ask_all"}, "document", "unknown key 'approval_policy'"),
    ('{"version": 1, "rules": [], "version": 1}', "document", "duplicate key 'version'"),
    ("{not json", "document", "is not JSON"),
    ({"version": 1, "rules": [{"groups": {"fred-mcp": ["off"]}}]}, "rules[0].groups.fred-mcp", "must be one of"),
    ({"version": 1, "rules": [{"groups": {"fred-mcp": {}}}]}, "rules[0].groups.fred-mcp", "must be one of"),
    ('{"version": 1, "rules": [{"groups": {"fred-mcp": "\\ud800"}}]}', "rules[0].groups.fred-mcp", "cannot be stored"),
    ('{"version": 1, "rules": [{"groups": {"\\ud800": "off"}}]}', "rules[0].groups", "cannot be stored"),
  ],
)
def test_a_refused_document_answers_the_finding_and_keeps_the_stored_one(
  gateway: tuple[TestClient, AuthManager], body: object, where: str, problem: str,
) -> None:
  client, auth = gateway
  headers = _bearer(auth)
  client.put(_URL, headers=headers, json=_DOCUMENT)

  content = body if isinstance(body, str) else json.dumps(body)
  refused = client.put(_URL, headers={**headers, "Content-Type": "application/json"}, content=content)

  assert refused.status_code == 422
  assert refused.json()["error"] == "tool_settings_refused"
  assert refused.json()["where"] == where
  assert problem in refused.json()["problem"]
  assert client.get(_URL, headers=headers).json() == _DOCUMENT


def test_a_login_a_program_uses_cannot_change_them(
  gateway: tuple[TestClient, AuthManager], texts: dict[str, str],
) -> None:
  client, auth = gateway
  session = auth.session_store.create_session(
    api_key_hash="hash", user_id="user-7", owner_user_id="7", kind="chat",
  )
  session.channel = "excel"
  session.caller_kind = "human"
  auth.issue_token(session)
  assert session.tool_callback_token_issuer is not None
  callback = {"Authorization": f"Bearer {asyncio.run(session.tool_callback_token_issuer('turn-1'))}"}

  for headers, code in (
    (_bearer(auth, channel="mcp", presence="agent"), "tool_settings_need_your_own_login"),
    (callback, "tool_settings_need_your_own_login"),
    (_bearer(auth, channel="public", presence="unclassified"), "tool_settings_login_unrecognised"),
  ):
    for method in ("PUT", "DELETE"):
      refused = client.request(method, _URL, headers=headers, json=_DOCUMENT)
      assert refused.status_code == 403
      assert refused.json()["error"] == code

  assert texts == {}
  assert client.get(_URL, headers=callback).json() == {"version": 1, "rules": []}


def test_a_shared_community_login_cannot_change_them(gateway: tuple[TestClient, AuthManager]) -> None:
  client, auth = gateway
  headers = _bearer(
    auth, channel="discord", capabilities=frozenset({SHARED_COMMUNITY_SUBJECT_CAPABILITY}),
  )

  refused = client.put(_URL, headers=headers, json=_DOCUMENT)

  assert refused.status_code == 403
  assert refused.json()["error"] == "tool_settings_shared_login"


def test_an_unreadable_stored_value_is_refused_until_reset(
  gateway: tuple[TestClient, AuthManager], texts: dict[str, str],
) -> None:
  client, auth = gateway
  headers = _bearer(auth)
  texts["7"] = '{"version": 2, "rules": []}'

  for response in (client.get(_URL, headers=headers), client.put(_URL, headers=headers, json=_DOCUMENT)):
    assert response.status_code == 409
    assert response.json()["error"] == "tool_settings_unreadable"
    assert response.json()["source"] == "stand-in store"
    assert response.json()["where"] == "version"
    assert "tool-settings-reset" in response.json()["repair"]
  assert texts["7"] == '{"version": 2, "rules": []}'

  reset = client.delete(_URL, headers=headers)
  assert reset.status_code == 200
  assert reset.json() == {"version": 1, "rules": []}
  assert client.put(_URL, headers=headers, json=_DOCUMENT).json() == _DOCUMENT


def test_a_gateway_without_a_store_answers_not_configured() -> None:
  client, auth = _app(None)

  for method in ("GET", "PUT", "DELETE"):
    response = client.request(method, _URL, headers=_bearer(auth), json=_DOCUMENT)
    assert response.status_code == 503
    assert response.json()["error"] == "tool_settings_store_not_configured"


def test_the_application_factory_wires_the_store_into_the_route(monkeypatch, tmp_path) -> None:
  from gateway_test_support.control_plane_autonomous import API_KEY, _make_app

  texts = {"alice": json.dumps(_DOCUMENT)}
  app = _make_app(
    monkeypatch, tmp_path, tool_settings_store_for=lambda storage_id: _TextStore(texts, storage_id),
  )

  with TestClient(app) as client:
    session = client.post(
      "/api/control/session",
      json={"api_key": API_KEY, "user_id": "alice", "user_email": "alice@example.com", "context": {}},
    ).json()
    response = client.get(_URL, headers={"Authorization": f"Bearer {session['session_token']}"})

  assert response.status_code == 200
  assert response.json() == _DOCUMENT


def test_the_application_answers_a_chat_turns_unreadable_or_unavailable_store_through_its_handlers(
  monkeypatch, tmp_path,
) -> None:
  import asyncio

  from starlette.requests import Request
  from starlette.responses import Response

  from gateway_test_support.control_plane_autonomous import _make_app
  from agent_gateway.tool_settings_store import ToolSettingsStoreUnavailable, ToolSettingsUnreadable

  app = _make_app(
    monkeypatch, tmp_path, tool_settings_store_for=lambda storage_id: _TextStore({}, storage_id),
  )
  request = Request({"type": "http", "method": "POST", "path": "/api/chat", "headers": []})

  async def _answer(exc: Exception) -> Response:
    answered = app.exception_handlers[type(exc)](request, exc)
    if isinstance(answered, Response):
      return answered
    return await answered

  unreadable = asyncio.run(
    _answer(ToolSettingsUnreadable("stand-in store", "version", "version 2 is not known"))
  )
  assert unreadable.status_code == 409
  body = json.loads(bytes(unreadable.body))
  assert body["error"] == "tool_settings_unreadable"
  assert body["source"] == "stand-in store"
  assert body["where"] == "version"
  assert "tool-settings-reset" in body["repair"]

  unavailable = asyncio.run(
    _answer(ToolSettingsStoreUnavailable("stand-in store", "database is locked"))
  )
  assert unavailable.status_code == 503
  body = json.loads(bytes(unavailable.body))
  assert body["error"] == "tool_settings_store_unavailable"
  assert body["problem"] == "database is locked"
