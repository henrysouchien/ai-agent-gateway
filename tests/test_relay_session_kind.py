"""The relay key's session: minted at chat init, admitted by one verify entry, refused by every other.

Design: docs/design/the-relay-holds-a-relay-only-key-2026-11-12.md (section 3.4 to 3.7, tests 2 and 3).
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from agent_gateway.approval_audit import ApprovalAuditEmitter
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.audit_writer import JSONLAuditWriter
from agent_gateway.auth import AuthConfig, ResolverResult
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway.server import ChatRuntime, GatewayServerConfig, create_gateway_app
from agent_gateway.server_artifact_helpers import _artifact_auth_dependency
from agent_gateway.session import AuthManager, GatewaySession, SessionStore
from gateway_test_support.control_plane_identity import fake_identity_resolver, fake_mcp_user_key_lookup
from hank_model_transport.capability_execution import MaterializedCredential
from model_authority.capabilities import CAPABILITY_IDS
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

from test_key_access_only_presence_caller_kind import (
  API_KEY,
  HMAC_KEY,
  _SERVICE_HANDLE,
  _autonomous_capability_binding,
  _headers,
  _install_pending_approval,
  _NoopPolicy,
  _NoopRunner,
  _run,
  _session,
  _undecided,
  _with_model_entitlements,
)

RELAY_KEY = "relay-only-test-key"
SECRET = "relay-session-test-secret-0123456789"
RELAY_ROW = {"slug": "alice", "email": "alice@example.test", "risk_user_id": 101}


def _digest(key: str) -> str:
  return hashlib.sha256(key.encode("utf-8")).hexdigest()


class _Rig:
  def __init__(self, app: FastAPI, store: SQLiteApprovalStore, policy: _NoopPolicy) -> None:
    self.app = app
    self.store = store
    self.policy = policy
    self.resolver_calls: list[str] = []
    self.hook_calls: list[str] = []

  @property
  def auth(self) -> AuthManager:
    return self.app.state.auth

  def sessions(self) -> list[GatewaySession]:
    return list(self.auth.session_store.sessions.values())


def _rig(tmp_path: Path, *, relay_keys: dict[str, dict[str, object]] | None = None) -> _Rig:
  calls: dict[str, list[str]] = {"resolver": [], "hook": []}

  async def _resolver(api_key: str, _request: Any) -> ResolverResult:
    calls["resolver"].append(api_key)
    return ResolverResult(
      user_id="alice",
      channel="cli",
      signed_in_person=True,
      auth_config=AuthConfig.from_dict(
        {"provider": "anthropic", "billing_mode": "byok", "api_key": "test-user-secret"}
      ),
      credential_principal="user",
      risk_user_id=101,
      model_entitled_capabilities=CAPABILITY_IDS,
      model_entitled_keys=frozenset(INITIAL_MODEL_REGISTRY.models),
    )

  async def _build_chat_runtime(session, request, channel, auth_manager, *, storage_root=None):
    _ = session, channel, auth_manager, storage_root
    return ChatRuntime(
      system_prompt="test",
      build_runner=lambda event_log, _sid, _started_at: _NoopRunner(
        event_log=event_log, capability_execution=request.capability_execution,
      ),
      capability_execution=request.capability_execution,
    )

  auth = AuthManager(
    secret=SECRET, valid_keys={API_KEY}, session_store=SessionStore(),
    relay_identities={_digest(RELAY_KEY): RELAY_ROW} if relay_keys is None else relay_keys,
  )
  app = create_gateway_app(
    GatewayServerConfig(
      identity_resolver=fake_identity_resolver,
      mcp_user_key_lookup=fake_mcp_user_key_lookup,
      jwt_secret=SECRET,
      valid_api_keys={API_KEY},
      auth_manager=auth,
      tenant_id="test-product",
      allow_service_credentials_for_interactive=True,
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      service_provider_handles={"anthropic": _SERVICE_HANDLE},
      service_auth_config_resolver=lambda handle, *, user_scope=None: MaterializedCredential(
        handle=handle,
        auth_config={"provider": "anthropic", "billing_mode": "byok", "api_key": "test-secret"},
      ),
      build_chat_runtime=_build_chat_runtime,
      autonomous_capability_binding_resolver=_autonomous_capability_binding,
      claim_signing_authority=GatewayClaimSigningAuthority(HMAC_KEY),
      credentials_resolver=_resolver,
      on_session_created=lambda session, _api_key, _payload: calls["hook"].append(session.session_id),
    )
  )
  writer = JSONLAuditWriter(tmp_path / "audit")
  emitter = ApprovalAuditEmitter(writer=writer, deployment_secret=b"approval-test-secret", key_id="test-key")
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3", audit_emitter=emitter)
  policy = _NoopPolicy()
  app.state.gateway_approval_audit_writer = writer
  app.state.gateway_approval_audit_emitter = emitter
  app.state.gateway_approval_store = store
  app.state.subprocess_registry._approval_store = store
  app.state.gateway_approval_policy = policy
  rig = _Rig(app, store, policy)
  rig.resolver_calls = calls["resolver"]
  rig.hook_calls = calls["hook"]
  return rig


def _relay_init(client: TestClient, **extra: Any):
  return client.post(
    "/api/chat/init",
    json={"api_key": RELAY_KEY, "context": {"channel": "relay"}, **extra},
  )


def _open_relay(client: TestClient) -> dict[str, Any]:
  response = _relay_init(client)
  assert response.status_code == 200, response.text
  return response.json()


def _open_chat(client: TestClient) -> dict[str, Any]:
  response = client.post(
    "/api/chat/init",
    json={"api_key": API_KEY, "user_id": "alice", "context": {"channel": "cli"}},
  )
  assert response.status_code == 200, response.text
  return _with_model_entitlements(client, response.json())


def _refused(response: Any) -> None:
  assert response.status_code == 401, response.text
  assert response.json() == {"detail": "relay_session_not_admitted"}


# --- test 2: chat init in the runtime ---------------------------------------------------------


def test_a_relay_key_claiming_the_relay_channel_mints_a_relay_session_and_touches_no_chat_owner(
  tmp_path: Path,
) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    response = _relay_init(client)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["capability_choices"] == {}
    assert body["user_id"] == "alice"
    session = rig.auth.session_store.get_session(body["session_id"])
    assert session is not None
    assert (session.kind, session.role, session.channel, session.caller_kind) == (
      "relay", "invite", "relay", "agent",
    )
    assert (session.risk_user_id, session.user_email) == (101, "alice@example.test")
    assert session.capabilities == frozenset()
    assert session.model_entitled_capabilities == frozenset()
    assert session.model_entitled_keys == frozenset()
    assert rig.auth.session_store._session_kinds[session.session_id] == "relay"
    # The kind lives in the store, never in the bearer.
    claims = jwt.decode(body["session_token"], SECRET, algorithms=["HS256"])
    assert "kind" not in claims and "session_class" not in claims
    assert claims["channel"] == "relay" and claims["role"] == "invite"
    assert rig.resolver_calls == [] and rig.hook_calls == []


@pytest.mark.parametrize("context", [None, {}, {"channel": ""}, {"channel": "cli"}, {"channel": "excel"}])
def test_a_relay_key_that_claims_no_relay_channel_gets_401_channel_mismatch_and_mints_nothing(
  tmp_path: Path, context: dict[str, Any] | None,
) -> None:
  rig = _rig(tmp_path)
  body: dict[str, Any] = {"api_key": RELAY_KEY}
  if context is not None:
    body["context"] = context
  with TestClient(rig.app) as client:
    response = client.post("/api/chat/init", json=body)
    assert response.status_code == 401, response.text
    assert response.json()["error"] == "channel_mismatch"
    assert rig.sessions() == []
    assert rig.resolver_calls == [] and rig.hook_calls == []


@pytest.mark.parametrize("field", ["resume_session_id", "fork_from_session_id"])
def test_a_relay_key_refuses_resume_and_fork_by_name_and_mints_nothing(tmp_path: Path, field: str) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    response = _relay_init(client, **{field: "sess_" + "0" * 32})
    assert response.status_code == 409, response.text
    assert response.json() == {"error": "session_resume_refused", "reason": "relay_key"}
    assert rig.sessions() == []
    assert rig.resolver_calls == [] and rig.hook_calls == []


def test_a_roster_key_still_opens_a_chat_session_through_the_resolver(tmp_path: Path) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    chat = _open_chat(client)
    assert _session(rig.app, chat).kind == "chat"
    assert rig.resolver_calls == [API_KEY] and len(rig.hook_calls) == 1


def test_a_relay_key_is_refused_at_the_control_session_mint_and_at_chat_init_without_a_relay_set(
  tmp_path: Path,
) -> None:
  rig = _rig(tmp_path)
  absent = _rig(tmp_path / "absent", relay_keys={})
  with TestClient(rig.app) as client, TestClient(absent.app) as absent_client:
    minted = client.post(
      "/api/control/session",
      json={"api_key": RELAY_KEY, "user_id": "alice", "context": {"channel": "relay"}},
    )
    assert minted.status_code == 401 and minted.json() == {"detail": "Invalid API key"}
    assert rig.sessions() == []
    # A relay key whose hash is not in the set is refused at chat init.
    refused = absent_client.post(
      "/api/chat/init", json={"api_key": RELAY_KEY, "context": {"channel": "relay"}},
    )
    assert refused.status_code == 401 and refused.json() == {"detail": "Invalid API key"}
    assert absent.sessions() == []


# --- test 3: the default refusal and the one admit ---------------------------------------------


def test_every_default_verify_entry_refuses_a_relay_session_and_only_the_relay_entry_admits_it(
  tmp_path: Path,
) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    relay = _open_relay(client)
    chat = _open_chat(client)
    token = relay["session_token"]
    for entry in (
      rig.auth.verify_token, rig.auth.verify_token_caller_kind, rig.auth.verify_token_with_payload,
    ):
      with pytest.raises(HTTPException) as refused:
        entry(token)
      assert (refused.value.status_code, refused.value.detail) == (401, "relay_session_not_admitted")
    admitted = rig.auth.verify_relay_token(token)
    assert admitted.session_id == relay["session_id"] and admitted.kind == "relay"
    # The relay entry accepts every session the default entry accepts.
    assert rig.auth.verify_relay_token(chat["session_token"]).session_id == chat["session_id"]
    assert rig.auth.verify_token(chat["session_token"]).session_id == chat["session_id"]


def test_the_direct_verify_callers_refuse_a_relay_session(tmp_path: Path) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    token = _open_relay(client)["session_token"]
    bearer = {"Authorization": f"Bearer {token}"}
    # server.py: the model-preference reader and the chat send door call verify_token_with_payload.
    _refused(client.get("/api/capability-choices/session.driver", headers=bearer))
    _refused(client.post("/api/chat", headers=bearer, json={"messages": [{"role": "user", "content": "hi"}]}))
    # server_artifact_helpers: the artifact door.
    request = Request({
      "type": "http", "method": "GET", "path": "/", "query_string": b"", "app": rig.app,
      "headers": [(b"authorization", f"Bearer {token}".encode())],
    })
    with pytest.raises(HTTPException) as refused:
      _artifact_auth_dependency(request)
    assert (refused.value.status_code, refused.value.detail) == (401, "relay_session_not_admitted")


def test_a_raw_relay_key_is_refused_at_chat_send_and_by_every_session_door(tmp_path: Path) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    raw = {"Authorization": f"Bearer {RELAY_KEY}"}
    sent = client.post("/api/chat", headers=raw, json={"messages": [{"role": "user", "content": "hi"}]})
    assert sent.status_code == 401 and sent.json() == {"detail": "Invalid session token"}
    assert client.get("/api/control/approvals", headers=raw).status_code == 401
    assert rig.sessions() == [] and rig.resolver_calls == []


def test_a_relay_session_cannot_open_the_control_plane_or_list_approvals(tmp_path: Path) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    bearer = _headers(_open_relay(client))
    _refused(client.get("/api/control/approvals", headers=bearer))
    _refused(client.get("/api/control/runs", headers=bearer))


def test_a_relay_session_decides_nothing_at_the_three_approval_doors(tmp_path: Path) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    chat = _open_chat(client)
    approval, queue = _install_pending_approval(
      app=rig.app, store=rig.store, chat_payload=chat, user_id="alice", channel="cli",
    )
    nonce = next(iter(_session(rig.app, chat).pending_tools.values()))["nonce"]
    relay = _headers(_open_relay(client))

    # The control-plane vote (`resolve_approval`).
    _refused(client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=relay, json={"approved": True},
    ))
    # The chat door's vote.
    _refused(client.post(
      "/api/chat/tool-approval", headers=relay,
      json={"tool_call_id": approval.tool_call_id, "nonce": nonce, "approved": True},
    ))
    # The web-started trade decision.
    _refused(client.post(
      "/api/approvals/trade-decisions", headers=relay,
      json={
        "confirmation_id": "c" * 32, "act": "place_order",
        "instructions": [{
          "instruction_id": "leg-1", "instruction_sha256": "a" * 64,
          "disclosure_version": "v1", "disclosure_sha256": "b" * 64,
        }],
      },
    ))

    assert _undecided(rig.store, approval, queue, rig.policy)
    connection = sqlite3.connect(rig.store.path)
    try:
      assert connection.execute("SELECT COUNT(*) FROM trade_decisions").fetchone() == (0,)
    finally:
      connection.close()


def test_the_store_registers_no_relay_session_and_a_bearer_claiming_a_kind_is_refused(tmp_path: Path) -> None:
  rig = _rig(tmp_path)
  with TestClient(rig.app) as client:
    relay = _open_relay(client)
    session = rig.auth.session_store.get_session(relay["session_id"])
    assert session is not None
    now = int(time.time())
    forged = GatewaySession(
      session_id="sess_" + "1" * 32, api_key_hash="hash", created_at=now, expires_at=now + 60,
      user_id="alice", kind="relay",
    )
    with pytest.raises(ValueError, match="registered session is invalid"):
      rig.auth.session_store.register_session(forged)
    claims = jwt.decode(relay["session_token"], SECRET, algorithms=["HS256"])
    with_kind = jwt.encode({**claims, "kind": "relay"}, SECRET, algorithm="HS256")
    for entry in (rig.auth.verify_relay_token, rig.auth.verify_token):
      with pytest.raises(HTTPException) as refused:
        entry(with_kind)
      assert (refused.value.status_code, refused.value.detail) == (401, "Session class claims are forbidden")


def test_the_local_backend_drops_the_relay_key_set_beside_the_roster_from_the_runtime_environment(
  tmp_path: Path,
) -> None:
  from agent_gateway.runtime_placement import LocalProcessRuntimeBackend

  backend = LocalProcessRuntimeBackend(
    checkout=Path(__file__).resolve().parents[3],
    placement_root=tmp_path / "placements",
    org_claim_key="relay-session-test-org-claim-key-at-least-32-bytes",
    extra_env={
      "HANK_APPROVALS_EGRESS_URL": "http://127.0.0.1:18350/egress/approvals",
      "GATEWAY_USER_KEYS": "[]",
      "GATEWAY_RELAY_KEYS": '[{"key_sha256": "' + "a" * 64 + '"}]',
    },
  )
  environ = backend._environment(tmp_path / "placements" / "17" / "user-data", "17")
  assert "GATEWAY_RELAY_KEYS" not in environ and "GATEWAY_USER_KEYS" not in environ
