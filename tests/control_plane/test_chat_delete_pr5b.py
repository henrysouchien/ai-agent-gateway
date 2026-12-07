from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
import time
import uuid
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from gateway_test_support.control_plane_identity import fake_identity_resolver, fake_mcp_user_key_lookup

from agent_gateway.approval_audit import ApprovalAuditEmitter
from agent_gateway.approval_policy import ApprovalRequest, ApprovalRequestPayload, RunContext, utc_now
from agent_gateway.approval_store import RUN_CANCELLED_REASON, SQLiteApprovalStore
from agent_gateway.audit_writer import JSONLAuditWriter
from model_authority.binding import CredentialHandle
from hank_model_transport.capability_execution import BoundCapabilityExecution
from model_authority.capabilities import CAPABILITY_IDS
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY
from agent_gateway.event_log import EventLog
from agent_gateway.runner import AgentRunner
from agent_gateway.server import (
  ChatRequest,
  ChatRuntime,
  GatewayServerConfig,
  create_gateway_app,
)
from hank_model_transport.capability_execution import (
  MaterializedCredential,
)
from agent_gateway.session import AuthManager, GatewaySession
from agent_gateway.tool_policy_registry import PreparedToolCall


API_KEY = "chat-delete-pr5b-key"
_SERVICE_HANDLE = CredentialHandle(
  handle_id="service:chat-delete-pr5b:anthropic",
  provider="anthropic",
  principal="service",
  tenant_id="chat-delete-pr5b",
  actor_id=None,
)
_SERVICE_MATERIAL = MaterializedCredential(
  handle=_SERVICE_HANDLE,
  auth_config={
    "provider": "anthropic",
    "api_key": "test-key",
    "billing_mode": "byok",
    "rate_table_version": "test",
  },
)


def _materialize_service_credential(
  handle: CredentialHandle,
  *,
  user_scope: object = None,
) -> MaterializedCredential:
  if handle is not _SERVICE_HANDLE:
    raise RuntimeError("unknown test credential handle")
  return _SERVICE_MATERIAL


def _run(coro):
  return asyncio.run(coro)


class _NoopPolicy:
  policy_bundle_hash = "test-policy-bundle"

  def __init__(self) -> None:
    self.resolved: list[str] = []
    self.authorization_checks: list[tuple[str | None, str]] = []

  async def decide(
    self,
    *,
    payload: ApprovalRequestPayload,
    request: ApprovalRequest,
    run_context: RunContext,
  ):
    raise AssertionError("decide is not used by chat DELETE tests")

  async def on_resolve(self, *, request: ApprovalRequest) -> None:
    self.resolved.append(request.approval_id)

  async def revoke_persistent_grant(self, *, grant_id: str, reason: str) -> None:
    _ = grant_id, reason

  def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
    self.authorization_checks.append((decider_role, tool_class))
    return decider_role == "owner"


class _ApprovalHoldingRunner(AgentRunner):
  def __init__(
    self,
    *,
    event_log: EventLog,
    session: GatewaySession,
    store: SQLiteApprovalStore,
    approval_id_holder: list[str],
    capability_execution: BoundCapabilityExecution,
  ) -> None:
    self._event_log = event_log
    self._session = session
    self._store = store
    self._approval_id_holder = approval_id_holder
    self._capability_execution = capability_execution
    self._selected_content_bindings_bound = False

  async def run(
    self,
    messages: list[dict[str, Any]],
    system_prompt: str | list[tuple[str, bool]] | None = None,
    *,
    resume_initial_messages: list[dict[str, Any]] | None = None,
  ) -> None:
    _ = messages, system_prompt, resume_initial_messages
    tool_call_id = f"tool-{uuid.uuid4().hex}"
    approval_id = f"appr-{uuid.uuid4().hex}"
    self._approval_id_holder.append(approval_id)
    now = utc_now()
    await self._store.create(
      ApprovalRequest(
        approval_id=approval_id,
        tool_call_id=tool_call_id,
        parent_approval_id=None,
        approval_chain_id=approval_id,
        request_id=f"req-{approval_id}",
        session_id=self._session.session_id,
        run_id=f"skill-run-{approval_id}",
        user_id=self._session.user_id,
        profile="chat",
        channel="tui",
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
        persistent_grant_scope=None,
        policy_id="test-policy",
        policy_version="1",
        policy_bundle_hash="test-policy-bundle",
      )
    )
    queue: asyncio.Queue = asyncio.Queue(maxsize=1)
    nonce = f"nonce-{approval_id}"
    self._session.pending_tools[approval_id] = {
      "approval_id": approval_id,
      "tool_call_id": tool_call_id,
      "nonce": nonce,
      "requested_at": int(time.time()),
      "status": "approval_pending",
      "tool_name": "execute_trade",
      "tool_input": {"ticker": "AAPL"},
      "resolved_qualifier": "external_write:execute_trade:AAPL",
      "reason": "needs approval",
      "allow_persistent_approval": False,
    }
    self._session.approval_queues[approval_id] = queue
    self._event_log.append(
      {
        "type": "tool_approval_request",
        "tool_call_id": tool_call_id,
        "approval_id": approval_id,
        "nonce": nonce,
        "tool_name": "execute_trade",
        "tool_input": {"ticker": "AAPL"},
        "resolved_qualifier": "external_write:execute_trade:AAPL",
        "reason": "needs approval",
        "allow_persistent_approval": False,
      }
    )
    decision = await queue.get()
    self._event_log.append(
      {
        "type": "tool_approval_decided",
        "tool_call_id": tool_call_id,
        "approval_id": approval_id,
        "approved": bool(decision.get("approved")),
        "decision_source": "user_denied",
      }
    )
    self._event_log.append({"type": "stream_complete", "usage": {}})


def _make_app(tmp_path):
  seen_events: list[dict[str, Any]] = []
  approval_ids: list[str] = []
  app_holder: dict[str, Any] = {}

  async def _build_chat_runtime(
    session: GatewaySession,
    request: ChatRequest,
    channel: str | None,
    auth_manager: AuthManager | None,
    *,
    storage_root: Path | None = None,
  ) -> ChatRuntime:
    _ = channel, auth_manager
    capability_execution = request.capability_execution
    assert capability_execution is not None
    return ChatRuntime(
      system_prompt="system",
      build_runner=lambda event_log, _sid, _started_at: _ApprovalHoldingRunner(
        event_log=event_log,
        session=session,
        store=app_holder["app"].state.gateway_approval_store,
        approval_id_holder=approval_ids,
        capability_execution=capability_execution,
      ),
      capability_execution=capability_execution,
    )

  def _on_event(event: dict[str, Any], _session_id: str) -> None:
    seen_events.append(dict(event))

  app = create_gateway_app(
    GatewayServerConfig(
      identity_resolver=fake_identity_resolver,
      mcp_user_key_lookup=fake_mcp_user_key_lookup,
      jwt_secret="chat-delete-pr5b-test-secret-0123456789",
      valid_api_keys={API_KEY},
      tenant_id="chat-delete-pr5b",
      allow_service_credentials_for_interactive=True,
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      service_provider_handles={"anthropic": _SERVICE_HANDLE},
      service_auth_config_resolver=_materialize_service_credential,
      build_chat_runtime=_build_chat_runtime,
      on_event=_on_event,
    )
  )
  writer = JSONLAuditWriter(tmp_path / "audit")
  emitter = ApprovalAuditEmitter(
    writer=writer,
    deployment_secret=b"approval-test-secret",
    key_id="test-key",
  )
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3", audit_emitter=emitter)
  policy = _NoopPolicy()
  app.state.gateway_approval_audit_writer = writer
  app.state.gateway_approval_audit_emitter = emitter
  app.state.gateway_approval_store = store
  app.state.gateway_approval_policy = policy
  app_holder["app"] = app
  return app, store, policy, seen_events, approval_ids


def _control_session(
  app: FastAPI,
  client: TestClient,
  user_id: str,
) -> dict[str, Any]:
  response = client.post(
    "/api/control/session",
    json={"api_key": API_KEY, "user_id": user_id, "context": {"channel": "tui"}},
  )
  assert response.status_code == 200, response.text
  payload = response.json()
  session = app.state.auth.session_store.get_session(payload["session_id"])
  assert session is not None
  session.model_entitled_capabilities = CAPABILITY_IDS
  session.model_entitled_keys = frozenset(INITIAL_MODEL_REGISTRY.models)
  payload["session_token"] = app.state.auth.issue_token(session)
  return payload


def _headers(session_payload: dict[str, Any]) -> dict[str, str]:
  return {"Authorization": f"Bearer {session_payload['session_token']}"}


def _with_role(app: FastAPI, session_payload: dict[str, Any], role: str) -> dict[str, Any]:
  session = app.state.auth.session_store.get_session(session_payload["session_id"])
  assert session is not None
  session.role = role
  updated = dict(session_payload)
  updated["session_token"] = app.state.auth.issue_token(session)
  return updated


def test_chat_delete_denies_pending_approval_unblocks_loop_and_expires_session(tmp_path) -> None:
  app, store, policy, seen_events, approval_ids = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _with_role(app, _control_session(app, client, "alice"), "invite")
    dispatch = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={"kind": "chat", "message": "place trade", "channel": "tui"},
    )
    assert dispatch.status_code == 200, dispatch.text
    run_payload = dispatch.json()
    assert run_payload["run"]["state"] == "approval_pending"
    assert run_payload["run"]["pending_approval"] is not None
    assert approval_ids
    assert run_payload["run"]["pending_approval"]["approval_id"] == approval_ids[0]
    session = app.state.auth.session_store.get_session(run_payload["chat_session_id"])
    assert session is not None

    deleted = client.delete(f"/api/control/runs/{run_payload['chat_session_id']}", headers=_headers(control))
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["state"] == "cancelled"
    retained_states = [event.get("state") for event in session.event_history.snapshot() if event.get("type") == "run_state_changed"]
    assert retained_states == ["running", "cancelled"]

    request_record = _run(store.get(approval_ids[0]))
    assert request_record is not None
    assert request_record.state == "denied"
    assert request_record.decider_id == "alice"
    assert request_record.decision == "denied"
    assert request_record.decision_reason == RUN_CANCELLED_REASON
    assert _vote_count(store, approval_ids[0]) == 0
    assert policy.resolved == [approval_ids[0]]
    assert policy.authorization_checks == []
    assert app.state.auth.session_store.get_session(run_payload["chat_session_id"]) is None

    for _ in range(20):
      if any(event.get("type") == "tool_approval_decided" for event in seen_events):
        break
      time.sleep(0.05)
    decided_events = [event for event in seen_events if event.get("type") == "tool_approval_decided"]
    assert decided_events
    assert decided_events[-1]["decision_source"] == "user_denied"
    assert decided_events[-1]["approved"] is False


def _vote_count(store: SQLiteApprovalStore, approval_id: str) -> int:
  with sqlite3.connect(store.path) as conn:
    row = conn.execute(
      "SELECT COUNT(*) FROM approval_votes WHERE approval_id = ?",
      (approval_id,),
    ).fetchone()
  return int(row[0])


def _dispatch_pending_chat_run(
  app: FastAPI,
  client: TestClient,
  approval_ids: list[str],
) -> tuple[dict[str, Any], dict[str, Any], GatewaySession]:
  control = _with_role(app, _control_session(app, client, "alice"), "invite")
  dispatch = client.post(
    "/api/control/runs",
    headers=_headers(control),
    json={"kind": "chat", "message": "place trade", "channel": "tui"},
  )
  assert dispatch.status_code == 200, dispatch.text
  run_payload = dispatch.json()
  assert run_payload["run"]["state"] == "approval_pending"
  assert approval_ids
  session = app.state.auth.session_store.get_session(run_payload["chat_session_id"])
  assert session is not None
  return control, run_payload, session


def _retained_run_states(session: GatewaySession) -> list[str | None]:
  return [
    event.get("state")
    for event in session.event_history.snapshot()
    if event.get("type") == "run_state_changed"
  ]


def test_chat_delete_after_approval_resolved_keeps_first_terminal_and_cancels_run(tmp_path) -> None:
  app, store, policy, _seen_events, approval_ids = _make_app(tmp_path)
  with TestClient(app) as client:
    control, run_payload, session = _dispatch_pending_chat_run(app, client, approval_ids)
    chat_session_id = run_payload["chat_session_id"]
    _run(
      store.transition_state(
        approval_ids[0],
        "approved",
        decider_id="alice",
        decision="approved",
        decision_reason="reviewed",
      )
    )

    deleted = client.delete(f"/api/control/runs/{chat_session_id}", headers=_headers(control))
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["state"] == "cancelled"
    assert _retained_run_states(session) == ["running", "cancelled"]

    request_record = _run(store.get(approval_ids[0]))
    assert request_record is not None
    assert request_record.state == "approved"
    assert request_record.decision == "approved"
    assert request_record.decision_reason == "reviewed"
    assert _vote_count(store, approval_ids[0]) == 0
    assert policy.resolved == []
    assert app.state.auth.session_store.get_session(chat_session_id) is None


@pytest.mark.parametrize("failure", ["durable_request_missing", "terminalize_error"])
def test_chat_delete_cancels_run_before_raising_approval_error(tmp_path, monkeypatch, failure) -> None:
  app, store, _policy, _seen_events, approval_ids = _make_app(tmp_path)
  with TestClient(app) as client:
    control, run_payload, session = _dispatch_pending_chat_run(app, client, approval_ids)
    chat_session_id = run_payload["chat_session_id"]
    if failure == "durable_request_missing":
      async def _missing(approval_id: str):
        _ = approval_id
        return None

      monkeypatch.setattr(store, "get", _missing)
      expected_status, expected_error = 404, "Approval request not found"
    else:
      async def _boom(*args: Any, **kwargs: Any):
        _ = args, kwargs
        raise RuntimeError("injected terminalize failure")

      monkeypatch.setattr(store, "cancel_undecided", _boom)
      monkeypatch.setattr(store, "quarantine_ask", _boom)
      expected_status = 503
      expected_error = "Chat run was cancelled but pending approval settlement failed"

    deleted = client.delete(f"/api/control/runs/{chat_session_id}", headers=_headers(control))
    assert deleted.status_code == expected_status, deleted.text
    assert deleted.json()["detail"]["error"] == expected_error
    assert _retained_run_states(session) == ["running", "cancelled"]
    assert app.state.auth.session_store.get_session(chat_session_id) is None


def test_chat_delete_cancels_durable_parked_approval_when_pending_tools_is_empty(tmp_path) -> None:
  app, store, policy, _seen_events, approval_ids = _make_app(tmp_path)
  with TestClient(app) as client:
    control, run_payload, session = _dispatch_pending_chat_run(app, client, approval_ids)
    chat_session_id = run_payload["chat_session_id"]
    request_record = _run(store.get(approval_ids[0]))
    assert request_record is not None
    # ApprovalPark pops the in-memory entry; only the durable parked row remains.
    session.pending_tools.clear()
    _run(
      store.record_executable_binding(
        approval_id=request_record.approval_id,
        job_id="job-parked",
        tool_call_id=request_record.tool_call_id,
        nonce="nonce-parked",
        tenant_storage_id=request_record.user_id,
        tool_name=request_record.tool_name,
        prepared_call=PreparedToolCall(prepared_input={"ticker": "AAPL"}, exact_backend="remote"),
        dispatch_context={"registry_scope": {"scope_type": "none"}},
        credential_generation_ref=None,
      )
    )
    assert [parked.approval_id for parked in _run(store.list_parked_requests(request_record.user_id))] == [
      approval_ids[0]
    ]

    deleted = client.delete(f"/api/control/runs/{chat_session_id}", headers=_headers(control))
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["state"] == "cancelled"
    assert _retained_run_states(session) == ["running", "cancelled"]

    cancelled = _run(store.get(approval_ids[0]))
    assert cancelled is not None
    assert cancelled.state == "denied"
    assert cancelled.decision == "denied"
    assert cancelled.decision_reason == RUN_CANCELLED_REASON
    assert _vote_count(store, approval_ids[0]) == 0
    assert policy.resolved == [approval_ids[0]]
    assert policy.authorization_checks == []
    assert _run(store.list_parked_requests(request_record.user_id)) == []
    assert app.state.auth.session_store.get_session(chat_session_id) is None
