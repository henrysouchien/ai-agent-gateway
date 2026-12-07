from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_gateway.approval_audit import ApprovalAuditEmitter
from agent_gateway.approval_policy import ApprovalRequest, utc_now
from agent_gateway.autonomous_capability_handoff import AutonomousCapabilityBinding
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.audit_writer import JSONLAuditWriter
from agent_gateway.auth import AuthConfig, ResolverResult
from agent_gateway.approvals import caller_kind_from_presence
from agent_gateway.autonomous_runner_start import _narrowed_mcp_gateway_user_keys
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway import AgentRunner
from agent_gateway.server import ChatRuntime, GatewayServerConfig, create_gateway_app
from agent_gateway.user_identity_mapping import placed_children_key_row
from agent_gateway.tool_availability import ToolRulesDocument
from agent_gateway.tool_settings_store import accept_tool_settings, parse_stored_tool_settings
from gateway_test_support.control_plane_identity import fake_identity_resolver, fake_mcp_user_key_lookup
from gateway_test_support.signed_in_session import sign_in_session
from hank_model_transport.capability_execution import MaterializedCredential
from hank_model_transport.user_runtime_credentials import (
  DeskReplica,
  UserRuntimeIdentity,
  mint_user_runtime_credentials,
)
from model_authority.bind import CapabilityBind
from model_authority.binding import CredentialHandle
from model_authority.capabilities import CAPABILITY_IDS
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

API_KEY = "key-presence-test-key"
HMAC_KEY = "key-presence-test-hmac-key-at-least-32-bytes"
_MODEL_ENTRY = INITIAL_MODEL_REGISTRY.require("anthropic.claude-opus-5")
_SERVICE_HANDLE = CredentialHandle(
  handle_id="service:key-presence:anthropic",
  provider="anthropic",
  principal="service",
  tenant_id="test-product",
  actor_id=None,
)


def _run(coro):
  return asyncio.run(coro)


def _autonomous_capability_binding(request) -> AutonomousCapabilityBinding:
  handle = _SERVICE_HANDLE
  return AutonomousCapabilityBinding(
    bind=request.required_bind
    or CapabilityBind(
      schema_version="1.0",
      capability_id="session.driver",
      model_key=_MODEL_ENTRY.key,
      provider=_MODEL_ENTRY.provider,
      upstream_model=_MODEL_ENTRY.upstream_model,
      adapter=_MODEL_ENTRY.adapter,
      protocol_profile=_MODEL_ENTRY.protocol_profile,
      route=_MODEL_ENTRY.route,
      effort="high",
      credential_principal="service",
      credential_ref=handle.handle_id,
      run_mode=request.run_mode,
      registry_revision=INITIAL_MODEL_REGISTRY.revision,
      policy_revision=INITIAL_MODEL_SELECTION_POLICY.revision,
      selection_source="capability_default",
    ),
    materialized_credential=MaterializedCredential(
      handle=handle,
      auth_config={"provider": handle.provider, "auth_mode": "api", "api_key": "test-secret"},
    ),
  )


class _NoopPolicy:
  policy_bundle_hash = "test-policy-bundle"

  def __init__(self) -> None:
    self.resolved: list[str] = []

  async def decide(self, *, payload, request, run_context):
    raise AssertionError("decide is not used by these tests")

  async def on_resolve(self, *, request: ApprovalRequest) -> None:
    self.resolved.append(request.approval_id)

  async def revoke_persistent_grant(self, *, grant_id: str, reason: str) -> None:
    _ = grant_id, reason

  def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
    _ = decider_role, tool_class
    return True


class _NoopRunner(AgentRunner):
  def __init__(self, event_log=None, capability_execution: Any = None) -> None:
    self._event_log = event_log
    self._noop_capability_execution = capability_execution

  @property
  def capability_execution(self) -> Any:
    return self._noop_capability_execution

  def bind_selected_content(self, bindings) -> None:
    _ = bindings

  async def run(self, messages, system_prompt=None, *, resume_initial_messages=None, **_kwargs: Any) -> None:
    _ = messages, system_prompt, resume_initial_messages
    if self._event_log is not None:
      self._event_log.append({"type": "stream_complete", "terminal_disposition": "completed", "usage": {}})


def _session(app, session_payload: dict[str, Any]):
  session = app.state.auth.session_store.get_session(session_payload["session_id"])
  assert session is not None
  return session


def _headers(session_payload: dict[str, Any]) -> dict[str, str]:
  return {"Authorization": f"Bearer {session_payload['session_token']}"}


def _with_model_entitlements(client: TestClient, session_payload: dict[str, Any]) -> dict[str, Any]:
  app = client.app
  assert isinstance(app, FastAPI)
  session = _session(app, session_payload)
  session.model_entitled_capabilities = CAPABILITY_IDS
  session.model_entitled_keys = frozenset(INITIAL_MODEL_REGISTRY.models)
  payload = dict(session_payload)
  payload["session_token"] = app.state.auth.issue_token(session)
  return payload


def _with_role(app, session_payload: dict[str, Any], role: str) -> dict[str, Any]:
  session = _session(app, session_payload)
  session.role = role
  updated = dict(session_payload)
  updated["session_token"] = app.state.auth.issue_token(session)
  return updated


def _install_pending_approval(
  *, app, store: SQLiteApprovalStore, chat_payload: dict[str, Any], user_id: str, channel: str,
) -> tuple[ApprovalRequest, asyncio.Queue]:
  tool_call_id = f"tool-{uuid.uuid4().hex}"
  approval_id = f"appr-{uuid.uuid4().hex}"
  now = utc_now()
  record = ApprovalRequest(
    approval_id=approval_id,
    tool_call_id=tool_call_id,
    parent_approval_id=None,
    approval_chain_id=approval_id,
    delegation_id=None,
    request_id=f"req-{approval_id}",
    session_id=chat_payload["session_id"],
    run_id=f"skill-run-{approval_id}",
    user_id=user_id,
    profile="chat",
    channel=channel,
    tool_name="execute_trade",
    tool_class="external_write",
    tool_args_redacted={"ticker": "AAPL"},
    args_hash=f"hash-{approval_id}",
    reason="needs approval",
    blast_radius_summary="test approval",
    state="pending_user",
    requested_at=now,
    decided_at=None,
    decider_id=None,
    decision=None,
    approval_constraint="standard",
    required_owner_user_id=None,
    persistent_grant_scope=None,
    policy_id="test-policy",
    policy_version="1",
    policy_bundle_hash="test-policy-bundle",
  )
  _run(store.create(record))
  session = _session(app, chat_payload)
  queue: asyncio.Queue = asyncio.Queue(maxsize=1)
  session.pending_tools[approval_id] = {
    "approval_id": approval_id,
    "tool_call_id": tool_call_id,
    "nonce": f"nonce-{approval_id}",
    "requested_at": int(time.time()),
    "status": "approval_pending",
    "tool_name": record.tool_name,
    "tool_input": dict(record.tool_args_redacted),
    "resolved_qualifier": "external_write:execute_trade",
    "reason": record.reason,
    "allow_persistent_approval": False,
  }
  session.approval_queues[approval_id] = queue
  return record, queue


def _decide_at_chat_door(client: TestClient, bearer: str, approval, nonce: str, *, approved: bool):
  return client.post(
    "/api/chat/tool-approval",
    headers={"Authorization": f"Bearer {bearer}"},
    json={"tool_call_id": approval.tool_call_id, "nonce": nonce, "approved": approved},
  )


def _undecided(store: SQLiteApprovalStore, approval, queue, policy) -> bool:
  after = _run(store.get(approval.approval_id))
  return after is not None and after.state == "pending_user" and queue.empty() and policy.resolved == []


def _make_app(tmp_path: Path, presence: list[bool], *, tool_settings_store_for=None):
  """The approval-door test app, with a resolver whose init has presence `presence[0]` on channel `cli`.

  The credential is the same either way: presence is the init's, never the credential's."""

  async def _resolver(_api_key: str, _request: Any) -> ResolverResult:
    return ResolverResult(
      user_id="alice",
      channel="cli",
      signed_in_person=presence[0],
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

  app = create_gateway_app(
    GatewayServerConfig(
      identity_resolver=fake_identity_resolver,
      mcp_user_key_lookup=fake_mcp_user_key_lookup,
      jwt_secret="key-presence-test-secret-0123456789",
      valid_api_keys={API_KEY},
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
      tool_settings_store_for=tool_settings_store_for,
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
  return app, store, policy


def _open(client: TestClient, door: str) -> dict[str, Any]:
  response = client.post(
    f"/api/{door}",
    json={"api_key": API_KEY, "user_id": "alice", "context": {"channel": "cli"}},
  )
  assert response.status_code == 200, response.text
  return _with_model_entitlements(client, response.json())


_ORDER_BODY = {
  "confirmation_id": "c" * 32,
  "act": "place_order",
  "instructions": [{
    "instruction_id": "leg-1", "instruction_sha256": "a" * 64,
    "disclosure_version": "v1", "disclosure_sha256": "b" * 64,
  }],
}


def test_the_caller_kind_is_human_exactly_when_presence_is_recorded() -> None:
  assert caller_kind_from_presence(signed_in_person=True) == "human"
  assert caller_kind_from_presence(signed_in_person=False) == "agent"


@pytest.mark.parametrize("approved", [True, False])
def test_a_plain_session_with_no_presence_is_an_agent_and_decides_nothing(tmp_path, approved) -> None:
  app, store, policy = _make_app(tmp_path, [False])
  with TestClient(app) as client:
    chat = _open(client, "chat/init")
    control = _with_role(app, _open(client, "control/session"), "owner")
    assert _session(app, chat).caller_kind == "agent"
    assert _session(app, control).caller_kind == "agent"
    assert _session(app, control).signed_in_person is False
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", channel="cli",
    )
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]

    at_chat = _decide_at_chat_door(client, chat["session_token"], approval, nonce, approved=approved)
    at_control = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": approved},
    )

    for refused in (at_chat, at_control):
      assert refused.status_code == 403, refused.text
      assert refused.json()["code"] == "approval_requires_human_caller"
    assert _undecided(store, approval, queue, policy)


def test_a_plain_session_with_no_presence_cannot_record_a_trade_decision_or_write_the_setting(tmp_path) -> None:
  app, _store, _policy = _make_app(tmp_path, [False])
  with TestClient(app) as client:
    for door in ("chat/init", "control/session"):
      headers = _headers(_open(client, door))
      decision = client.post("/api/approvals/trade-decisions", headers=headers, json=_ORDER_BODY)
      assert decision.status_code == 403, decision.text
      assert decision.json()["code"] == "approval_requires_human_caller"
      for setting in ("ask_all", "approve_all"):
        written = client.put("/api/approval-policy", headers=headers, json={"approval_policy": setting})
        assert written.status_code == 403, written.text
        assert written.json()["code"] == "approval_requires_human_caller"
    shown = client.get("/api/approval-policy", headers=_headers(_open(client, "control/session")))
    assert shown.status_code == 200
    assert shown.json()["is_default"] is True


@pytest.mark.parametrize("approved", [True, False])
def test_a_signed_in_web_session_decides_through_the_control_vote(tmp_path, approved) -> None:
  app, store, _policy = _make_app(tmp_path, [True])
  with TestClient(app) as client:
    chat = _open(client, "chat/init")
    control = _with_role(app, _open(client, "control/session"), "owner")
    assert _session(app, chat).caller_kind == "human"
    assert _session(app, control).caller_kind == "human"
    assert _session(app, control).signed_in_person is True
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", channel="cli",
    )

    decided = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": approved},
    )

    assert decided.status_code == 200, decided.text
    state = "approved" if approved else "denied"
    assert decided.json()["approval"]["state"] == state
    assert queue.get_nowait()["approved"] is approved
    after = _run(store.get(approval.approval_id))
    assert after is not None and after.state == state


def test_a_signed_in_web_session_decides_at_the_chat_door_and_writes_the_setting(tmp_path) -> None:
  app, store, _policy = _make_app(tmp_path, [True])
  with TestClient(app) as client:
    chat = _open(client, "chat/init")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", channel="cli",
    )
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]
    decided = _decide_at_chat_door(client, chat["session_token"], approval, nonce, approved=False)
    assert decided.status_code == 200, decided.text
    assert queue.get_nowait()["approved"] is False

    written = client.put(
      "/api/approval-policy", headers=_headers(chat), json={"approval_policy": "ask_all"},
    )
    assert written.status_code == 200, written.text
    assert written.json()["approval_policy"] == "ask_all"


def test_the_signed_in_test_session_helper_gives_a_plain_session_presence(tmp_path) -> None:
  app, store, policy = _make_app(tmp_path, [False])
  with TestClient(app) as client:
    chat = _open(client, "chat/init")
    control = _with_role(app, _open(client, "control/session"), "owner")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", channel="cli",
    )
    path = f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}"
    assert client.post(path, headers=_headers(control), json={"approved": True}).status_code == 403
    assert _undecided(store, approval, queue, policy)

    signed_in = sign_in_session(app, control)
    assert (signed_in.signed_in_person, signed_in.caller_kind) == (True, "human")
    decided = client.post(path, headers=_headers(control), json={"approved": True})
    assert decided.status_code == 200, decided.text


def test_a_signed_in_session_records_an_order_decision(tmp_path) -> None:
  app, _store, _policy = _make_app(tmp_path, [True])
  with TestClient(app) as client:
    headers = _headers(_open(client, "control/session"))
    recorded = client.post("/api/approvals/trade-decisions", headers=headers, json=_ORDER_BODY)
    assert recorded.status_code == 200, recorded.text


class _TextStore:
  """One JSON text per tenant, standing in for the application's tool-settings store."""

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
    self._texts[self._storage_id] = json.dumps(settings.to_json())
    return settings

  def reset_tool_settings(self) -> None:
    self._texts.pop(self._storage_id, None)


_SETTINGS = {
  "version": 1,
  "rules": [{"when": {"agent_type": "analyst"}, "groups": {"fred-mcp": "off"}}],
}


def test_tool_settings_are_written_only_with_presence(tmp_path) -> None:
  presence = [False]
  texts: dict[str, str] = {}
  app, _store, _policy = _make_app(
    tmp_path, presence, tool_settings_store_for=lambda storage_id: _TextStore(texts, storage_id),
  )
  url = "/api/control/tool-settings"
  with TestClient(app) as client:
    plain_headers = _headers(_open(client, "control/session"))
    refused = client.put(url, headers=plain_headers, json=_SETTINGS)
    assert refused.status_code == 403, refused.text
    assert refused.json()["error"] == "tool_settings_need_your_own_login"
    assert texts == {}

    presence[0] = True
    signed_in_headers = _headers(_open(client, "control/session"))
    written = client.put(url, headers=signed_in_headers, json=_SETTINGS)
    assert written.status_code == 200, written.text
    assert client.get(url, headers=signed_in_headers).json() == _SETTINGS


def _lookup(entry: dict[str, Any] | None):
  return lambda _user_id, _email: entry


def _mcp_entry(**overrides: Any) -> dict[str, Any]:
  entry: dict[str, Any] = {
    "key": "mcp-key", "slug": "alice", "email": "alice@example.test",
    "risk_user_id": 101, "channel": "mcp", "role": "owner",
  }
  entry.update(overrides)
  return entry


def test_the_narrowed_child_roster_carries_the_childs_identity_and_no_holder() -> None:
  # An older roster row may still state a holder; the child's row copies none of it.
  narrowed = _narrowed_mcp_gateway_user_keys(
    mcp_user_key_lookup=_lookup(_mcp_entry(holder="person")), user_id="alice", user_email=None,
  )
  assert json.loads(narrowed) == [_mcp_entry()]


@pytest.mark.parametrize("channel", ["web", "cli", "excel", "tui", "telegram", "discord", "relay", ""])
def test_a_child_is_never_a_person_so_its_roster_row_is_the_mcp_row(channel: str) -> None:
  with pytest.raises(RuntimeError, match="a child is never a person"):
    _narrowed_mcp_gateway_user_keys(
      mcp_user_key_lookup=_lookup(_mcp_entry(channel=channel)), user_id="alice", user_email=None,
    )


def test_the_placed_runtimes_children_row_is_the_mcp_row_and_states_no_holder(tmp_path) -> None:
  bundle = mint_user_runtime_credentials(
    org_claim_key="presence-test-org-authority-at-least-32-bytes",
    identity=UserRuntimeIdentity(
      slug="alice", email="alice@example.test",
      risk_user_id=17, role="owner", capabilities=("research",),
    ),
    storage_id="17",
    desk=DeskReplica(
      url=str(tmp_path / "replicas"), aws_access_key_id=None, aws_secret_access_key=None,
      aws_session_token=None, expires_at=None,
    ),
    generation=1,
  )
  row = placed_children_key_row(bundle, "owner", bundle.user.capabilities)
  assert row["channel"] == "mcp"
  assert "holder" not in row


def test_a_resolver_result_has_no_holder() -> None:
  auth_config = AuthConfig.from_dict(
    {"provider": "anthropic", "billing_mode": "byok", "api_key": "test-user-secret"}
  )
  result = ResolverResult(
    user_id="alice", channel="cli", auth_config=auth_config, credential_principal="user",
  )
  assert result.signed_in_person is False
  stated_holder: dict[str, Any] = {
    "user_id": "alice", "channel": "cli", "auth_config": auth_config,
    "credential_principal": "user", "holder": "person",
  }
  with pytest.raises(TypeError):
    ResolverResult(**stated_holder)
