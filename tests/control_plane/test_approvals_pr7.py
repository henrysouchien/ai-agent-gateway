from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

import httpx

from agent_gateway_cli.control.client import ControlSession
from agent_gateway_cli.transport import AsyncGatewayTransport, GatewayEndpoint

from gateway_test_support.control_plane_identity import fake_identity_resolver, fake_mcp_user_key_lookup
from gateway_test_support.approval_policy_test_support import launching_under
from gateway_test_support.host_policy import owner_session_host_policy
from gateway_test_support.signed_in_session import sign_in_session
from agent_gateway import AgentRunner
from agent_gateway.autonomous_capability_handoff import AutonomousCapabilityBinding
from agent_gateway.autonomous_event_channel import (
  adopt_inherited_autonomous_event_channel,
)
from agent_gateway.autonomous_launch_envelope import (
  AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
  AUTONOMOUS_RUNTIME_SESSION_PURPOSE,
)
from agent_gateway.approval_audit import ApprovalAuditEmitter
from agent_gateway.approval_notifications import ApprovalNotificationDestination, NotificationRefused
from agent_gateway.approval_continuation import (
  ChildContinueOutcome,
  ChildContinueRequest,
  RootContinueOutcome,
  RootContinueRequest,
)
from agent_gateway.approval_policy import (
  ApprovalPolicyMode,
  ApprovalRequest,
  ApprovalRequestPayload,
  ApprovalVote,
  DelegationGrant,
  RunContext,
  TradeInstruction,
  build_approval_request,
  utc_now,
  decided_by_person,
  approval_is_executable,
  sha256_args,
)
from agent_gateway.registry_scope import RegistryScope
from agent_gateway.approval_remote import (
  ApprovalRemoteMigrationIncomplete,
  ApprovalRemoteProtocolError,
  ApprovalRemoteStaleReservation,
)
from agent_gateway.approval_store import (
  RUN_CANCELLED_REASON,
  RUN_ENDED_REASON,
  ApprovalLedgerUnavailable,
  CanonicalPreparedToolCall,
  SQLiteApprovalStore,
)
from agent_gateway.approvals import ApprovalActionError, _record_vote_and_unblock
from agent_gateway.money_confirmation import PAPER_WITNESS_DECISION, PRACTICE_WITNESS_DECISION
from agent_gateway.witness_instance import WitnessInstance
from agent_gateway.auth import AuthConfig, ResolverResult
from agent_gateway.audit_writer import JSONLAuditWriter
from model_authority.bind import CapabilityBind
from model_authority.binding import CredentialHandle
from model_authority.capabilities import CAPABILITY_IDS
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY
from hank_model_transport.capability_execution import MaterializedCredential
from agent_gateway.control_plane import approvals as approvals_module
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway.server import ChatRuntime, GatewayServerConfig, create_gateway_app
from agent_gateway.tool_policy_registry import PreparedToolCall


API_KEY = "approvals-pr7-key"
HMAC_KEY = "approvals-pr7-test-hmac-key-at-least-32-bytes"
_MODEL_ENTRY = INITIAL_MODEL_REGISTRY.require("anthropic.claude-opus-5")
_SERVICE_HANDLE = CredentialHandle(
  handle_id="service:approvals-pr7:anthropic",
  provider="anthropic",
  principal="service",
  tenant_id="test-product",
  actor_id=None,
)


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
      auth_config={
        "provider": handle.provider,
        "auth_mode": "api",
        "api_key": "approvals-pr7-test-secret",
      },
    ),
  )


_FAKE_PROCESS_PIDS = count(90_000)
_FAKE_PROCESSES: dict[int, "_FakeAutonomousProcess"] = {}


class _FakeStdin:
  def __init__(self) -> None:
    self.buffer = bytearray()

  def write(self, payload: bytes) -> None:
    self.buffer.extend(payload)

  async def drain(self) -> None:
    return None

  def close(self) -> None:
    return None

  async def wait_closed(self) -> None:
    return None


class _FakeAutonomousProcess:
  def __init__(self, inherited_event_fd: int) -> None:
    self.pid = next(_FAKE_PROCESS_PIDS)
    self._returncode: int | None = None
    self._inherited_fds = [inherited_event_fd]
    self._event_channel = None
    self.stdin = _FakeStdin()
    _FAKE_PROCESSES[self.pid] = self

  @property
  def returncode(self) -> int | None:
    return self._returncode

  @returncode.setter
  def returncode(self, value: int | None) -> None:
    self._returncode = value
    if value is not None:
      self._close_child_endpoints()

  def start_event_channel(self, channel_id: str) -> None:
    inherited_fd = self._inherited_fds.pop(0)
    self._event_channel = adopt_inherited_autonomous_event_channel(
      inherited_fd,
      channel_id=channel_id,
    )
    self._event_channel.start(timeout_seconds=1)

  def _close_child_endpoints(self) -> None:
    if self._event_channel is not None:
      self._event_channel.close()
      self._event_channel = None
    for inherited_fd in self._inherited_fds:
      if inherited_fd >= 0:
        os.close(inherited_fd)
    self._inherited_fds.clear()

  async def wait(self) -> int:
    while self.returncode is None:
      await asyncio.sleep(0.01)
    return self.returncode

  def retain_inherited_fds(self, inherited_fds: tuple[int, ...]) -> None:
    self._inherited_fds.extend(os.dup(fd) for fd in inherited_fds)

  def terminate(self) -> None:
    if self.returncode is None:
      self.returncode = -15

  def kill(self) -> None:
    if self.returncode is None:
      self.returncode = -9


def _patch_fake_autonomous_spawn(
  monkeypatch,
  autonomous_runner,
  fake_exec,
) -> None:
  async def retaining_fake_exec(*args: Any, **kwargs: Any):
    process = await fake_exec(*args, **kwargs)
    envelope = json.loads(
      Path(kwargs["env"][AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8")
    )
    process.start_event_channel(envelope["channel_id"])
    process.retain_inherited_fds(tuple(kwargs["pass_fds"][1:]))
    return process

  monkeypatch.setattr(
    autonomous_runner.asyncio,
    "create_subprocess_exec",
    retaining_fake_exec,
  )
  monkeypatch.setattr(
    autonomous_runner,
    "_get_process_group_id",
    lambda pid: pid,
  )

  def signal_process_group(process_group_id: int, signal_number: int) -> None:
    process = _FAKE_PROCESSES[process_group_id]
    process.returncode = -signal_number

  monkeypatch.setattr(
    autonomous_runner,
    "_signal_process_group",
    signal_process_group,
  )


def _run(coro):
  return asyncio.run(coro)


class _NoopPolicy:
  policy_id = "test-policy"
  policy_version = "1"
  policy_bundle_hash = "test-policy-bundle"

  def __init__(self, *, owner_only_classes: set[str] | None = None) -> None:
    self.owner_only_classes = set(owner_only_classes or set())
    self.resolved: list[str] = []
    self.authorization_checks: list[tuple[str | None, str]] = []

  async def decide(
    self,
    *,
    payload: ApprovalRequestPayload,
    request: ApprovalRequest,
    run_context: RunContext,
  ):
    raise AssertionError("decide is not used by PR7 endpoint tests")

  async def on_resolve(self, *, request: ApprovalRequest) -> None:
    self.resolved.append(request.approval_id)

  async def revoke_persistent_grant(self, *, grant_id: str, reason: str) -> None:
    _ = grant_id, reason

  def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
    self.authorization_checks.append((decider_role, tool_class))
    if tool_class in self.owner_only_classes:
      return decider_role == "owner"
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

  async def run(
    self,
    messages,
    system_prompt=None,
    *,
    resume_initial_messages=None,
    **_kwargs: Any,
  ) -> None:
    _ = messages, system_prompt, resume_initial_messages
    if self._event_log is not None:
      self._event_log.append({"type": "stream_complete", "terminal_disposition": "completed", "usage": {}})




def _make_app(
  tmp_path,
  policy: _NoopPolicy | None = None,
  *,
  session_resume_resolver=None,
  allow_service_credentials_for_interactive: bool = False,
  credentials_resolver=None,
  valid_api_keys: set[str] | None = None,
):
  async def _build_chat_runtime(session, request, channel, auth_manager, *, storage_root: Path | None = None):
    _ = session, channel, auth_manager, storage_root
    return ChatRuntime(
      system_prompt="test",
      build_runner=lambda event_log, _sid, _started_at: _NoopRunner(event_log=event_log, capability_execution=request.capability_execution),
      capability_execution=request.capability_execution,
    )

  app = create_gateway_app(
    GatewayServerConfig(
      identity_resolver=fake_identity_resolver,
      mcp_user_key_lookup=fake_mcp_user_key_lookup,
      jwt_secret="approvals-pr7-test-secret-0123456789",
      valid_api_keys=valid_api_keys or {API_KEY},
      credentials_resolver=credentials_resolver,
      tenant_id="test-product",
      allow_service_credentials_for_interactive=allow_service_credentials_for_interactive,
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      service_provider_handles={"anthropic": _SERVICE_HANDLE},
      service_auth_config_resolver=lambda handle, *, user_scope=None: MaterializedCredential(
        handle=handle,
        auth_config={
          "provider": "anthropic",
          "billing_mode": "byok",
          "api_key": "approvals-pr7-test-secret",
        },
      ),
      build_chat_runtime=_build_chat_runtime,
      autonomous_capability_binding_resolver=_autonomous_capability_binding,
      claim_signing_authority=GatewayClaimSigningAuthority(HMAC_KEY),
      session_resume_resolver=session_resume_resolver,
    )
  )
  writer = JSONLAuditWriter(tmp_path / "audit")
  emitter = ApprovalAuditEmitter(
    writer=writer,
    deployment_secret=b"approval-test-secret",
    key_id="test-key",
  )
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3", audit_emitter=emitter)
  resolved_policy = policy or _NoopPolicy()
  app.state.gateway_approval_audit_writer = writer
  app.state.gateway_approval_audit_emitter = emitter
  app.state.gateway_approval_store = store
  # One approval store per gateway: the run registry holds the same one.
  app.state.subprocess_registry._approval_store = store
  app.state.gateway_approval_policy = resolved_policy
  return app, store, resolved_policy, writer


async def _start_launching_under(
  registry: Any, *, approval_policy: ApprovalPolicyMode = "approve_all", **launch: Any,
) -> Any:
  """Start an autonomous run directly, under the setting a launch entry always binds."""

  with launching_under(approval_policy):
    return await registry.start(**launch)


def _control_session(
  client: TestClient, user_id: str, *, channel: str = "tui", signed_in: bool | None = None,
) -> dict[str, Any]:
  """A control session of this app. No credentials resolver is wired here, so a plain init is
  an agent's: a session that decides is signed in through `sign_in_session`, by default every
  channel but `mcp` (the program's own)."""
  response = client.post(
    "/api/control/session",
    json={"api_key": API_KEY, "user_id": user_id, "context": {"channel": channel}},
  )
  assert response.status_code == 200, response.text
  return _with_model_entitlements(client, response.json(), signed_in=signed_in, channel=channel)


def _chat_session(
  client: TestClient, user_id: str, *, channel: str = "tui", signed_in: bool | None = None,
) -> dict[str, Any]:
  response = client.post(
    "/api/chat/init",
    json={"api_key": API_KEY, "user_id": user_id, "context": {"channel": channel}},
  )
  assert response.status_code == 200, response.text
  return _with_model_entitlements(client, response.json(), signed_in=signed_in, channel=channel)


def _with_model_entitlements(
  client: TestClient,
  session_payload: dict[str, Any],
  *,
  signed_in: bool | None = None,
  channel: str | None = None,
) -> dict[str, Any]:
  app = client.app
  assert isinstance(app, FastAPI)
  if signed_in or (signed_in is None and channel is not None and channel != "mcp"):
    sign_in_session(app, session_payload)
  session = app.state.auth.session_store.get_session(
    session_payload["session_id"]
  )
  assert session is not None
  session.model_entitled_capabilities = CAPABILITY_IDS
  session.model_entitled_keys = frozenset(INITIAL_MODEL_REGISTRY.models)
  payload = dict(session_payload)
  payload["session_token"] = app.state.auth.issue_token(session)
  return payload


def _headers(session_payload: dict[str, Any]) -> dict[str, str]:
  return {"Authorization": f"Bearer {session_payload['session_token']}"}


def _session(app, session_payload: dict[str, Any]):
  session = app.state.auth.session_store.get_session(session_payload["session_id"])
  assert session is not None
  return session


def _with_role(app, session_payload: dict[str, Any], role: str) -> dict[str, Any]:
  session = _session(app, session_payload)
  session.role = role
  updated = dict(session_payload)
  updated["session_token"] = app.state.auth.issue_token(session)
  return updated


def _approval_record(
  *,
  chat_payload: dict[str, Any],
  tool_call_id: str,
  approval_id: str,
  user_id: str,
  delegation_id: str | None = None,
  channel: str = "tui",
  tool_name: str = "execute_trade",
  tool_class: str = "external_write",
  state: str = "pending_user",
  persistent_grant_scope: str | None = None,
  approval_constraint: str = "standard",
  required_owner_user_id: str | None = None,
) -> ApprovalRequest:
  now = utc_now()
  return ApprovalRequest(
    approval_id=approval_id,
    tool_call_id=tool_call_id,
    parent_approval_id=None,
    approval_chain_id=approval_id,
    delegation_id=delegation_id,
    request_id=f"req-{approval_id}",
    session_id=chat_payload["session_id"],
    run_id=f"skill-run-{approval_id}",
    user_id=user_id,
    profile="chat",
    channel=channel,
    tool_name=tool_name,
    tool_class=tool_class,  # type: ignore[arg-type]
    tool_args_redacted={"ticker": "AAPL"},
    args_hash=f"hash-{approval_id}",
    reason="needs approval",
    blast_radius_summary="test approval",
    state=state,  # type: ignore[arg-type]
    requested_at=now,
    decided_at=now if state in {"approved", "denied", "expired"} else None,
    decider_id="prior" if state in {"approved", "denied"} else None,
    decision=state if state in {"approved", "denied", "expired"} else None,  # type: ignore[arg-type]
    approval_constraint=approval_constraint,  # type: ignore[arg-type]
    required_owner_user_id=required_owner_user_id,
    persistent_grant_scope=persistent_grant_scope,
    policy_id="test-policy",
    policy_version="1",
    policy_bundle_hash="test-policy-bundle",
  )


def _install_pending_approval(
  *,
  app,
  store: SQLiteApprovalStore,
  chat_payload: dict[str, Any],
  user_id: str,
  delegation_id: str | None = None,
  channel: str = "tui",
  tool_name: str = "execute_trade",
  tool_class: str = "external_write",
  state: str = "pending_user",
  persistent_grant_scope: str | None = None,
  approval_constraint: str = "standard",
  required_owner_user_id: str | None = None,
  record_changes: dict[str, Any] | None = None,
) -> tuple[ApprovalRequest, asyncio.Queue]:
  tool_call_id = f"tool-{uuid.uuid4().hex}"
  approval_id = f"appr-{uuid.uuid4().hex}"
  request_record = _approval_record(
    chat_payload=chat_payload,
    tool_call_id=tool_call_id,
    approval_id=approval_id,
    user_id=user_id,
    delegation_id=delegation_id,
    channel=channel,
    tool_name=tool_name,
    tool_class=tool_class,
    state=state,
    persistent_grant_scope=persistent_grant_scope,
    approval_constraint=approval_constraint,
    required_owner_user_id=required_owner_user_id,
  )
  if record_changes:
    request_record = replace(request_record, **record_changes)
  _run(store.create(request_record))

  session = _session(app, chat_payload)
  queue: asyncio.Queue = asyncio.Queue(maxsize=1)
  session.pending_tools[approval_id] = {
    "approval_id": approval_id,
    "tool_call_id": tool_call_id,
    "nonce": f"nonce-{approval_id}",
    "requested_at": int(time.time()),
    "status": "approval_pending",
    "tool_name": request_record.tool_name,
    "tool_input": dict(request_record.tool_args_redacted),
    "resolved_qualifier": f"{tool_class}:{tool_name}",
    "reason": request_record.reason,
    "allow_persistent_approval": persistent_grant_scope is not None,
  }
  session.approval_queues[approval_id] = queue
  return request_record, queue


def _install_captured_approval(
  *,
  store: SQLiteApprovalStore,
  chat_payload: dict[str, Any],
  user_id: str,
  job_id: str | None = None,
  tool_class: str = "external_write",
) -> tuple[ApprovalRequest, str]:
  approval_id = f"appr-{uuid.uuid4().hex}"
  prepared = PreparedToolCall(
    {"ticker": "AAPL", "token": "private-original-operand"},
    exact_backend="remote",
  )
  approval = replace(
    _approval_record(
      chat_payload=chat_payload,
      approval_id=approval_id,
      tool_call_id=f"tool-{uuid.uuid4().hex}",
      user_id=user_id,
      tool_class=tool_class,
    ),
    args_hash=sha256_args(prepared.materialize_input()),
  )
  nonce = f"nonce-{approval_id}"
  _run(store.create(approval))
  _run(store.record_executable_binding(
    approval_id=approval.approval_id,
    job_id=job_id if job_id is not None else f"child-{approval_id}",
    tool_call_id=approval.tool_call_id,
    nonce=nonce,
    tenant_storage_id=user_id,
    tool_name=approval.tool_name,
    prepared_call=prepared,
    dispatch_context={"call_index": 0, "registry_scope": {"scope_type": "none"}},
    credential_generation_ref="private-original-generation",
  ))
  return approval, nonce


def _link_sdk_root_approval(store: SQLiteApprovalStore, approval: ApprovalRequest) -> None:
  session_id = approval.session_id
  assert session_id is not None
  generation = _run(store.record_policy_generation(
    policy_id=approval.policy_id,
    policy_version=approval.policy_version,
    policy_bundle_hash=approval.policy_bundle_hash,
  ))
  _run(store.record_root_turn(
    job_id=session_id,
    turn_id=f"turn-{approval.approval_id}",
    tenant_storage_id=approval.user_id,
    capability_bind={
      "model_key": _MODEL_ENTRY.key,
      "provider": _MODEL_ENTRY.provider,
      "credential_ref": _SERVICE_HANDLE.handle_id,
    },
    credential_generation_ref=None,
    effective_grant={"tool_ids": [approval.tool_name], "withheld_tools": []},
    research_binding=None,
    selection_snapshot={"role": "owner", "effort": "high"},
    approval_route_kind="DurableLocalApprovalRoute",
    policy_generation_ref=generation.generation_ref,
  ))
  _run(store.link_root_turn_executable_binding(approval_id=approval.approval_id, job_id=session_id,
  turn_id=f"turn-{approval.approval_id}",
  tool_call_id=approval.tool_call_id,
  nonce=f"nonce-{approval.approval_id}",
  tenant_storage_id=approval.user_id,))


def _create_delegation_grant(
  store: SQLiteApprovalStore,
  *,
  delegation_id: str,
  delegator_user_id: str,
  excel_session_id: str,
  delegator_channel: str = "web",
) -> DelegationGrant:
  grant = DelegationGrant(
    delegation_id=delegation_id,
    delegator_user_id=delegator_user_id,
    delegator_run_id="delegator-run",
    delegator_session_id="delegator-session",
    delegator_profile="orchestrator",
    delegator_channel=delegator_channel,
    bound_excel_session_id=excel_session_id,
    bound_relay_request_id=f"relay-{delegation_id}",
    bound_workbook="Book1.xlsx",
    tool_class_ceiling=frozenset({"external_write"}),
    args_predicate=None,
    window_seconds=300,
    created_at=utc_now(),
  )
  return _run(store.create_delegation_grant(grant))


def _set_session_channel(app, session_id: str, channel: str) -> None:
  # Test sessions don't bind context.channel to session.channel (it stays None),
  # which would make _channel_matches always true and bypass the cross-channel
  # delegation path. Set distinct channels so the delegation gating is genuinely
  # exercised (mirrors the real excel-channel taskpane vs orchestrator-channel split).
  sess = app.state.auth.session_store.get_session(session_id)
  assert sess is not None, f"session not found: {session_id}"
  sess.channel = channel


def _install_autonomous_pending_approval(
  *,
  app,
  store: SQLiteApprovalStore,
  run_id: str,
  user_id: str,
  channel: str = "tui",
  tool_class: str = "state_write",
) -> ApprovalRequest:
  record = app.state.subprocess_registry._find_by_control_run_id(run_id)
  assert record is not None
  tool_call_id = f"tool-{uuid.uuid4().hex}"
  approval_id = f"appr-{uuid.uuid4().hex}"
  request_record = ApprovalRequest(
    approval_id=approval_id,
    tool_call_id=tool_call_id,
    parent_approval_id=None,
    approval_chain_id=approval_id,
    request_id=run_id,
    session_id=record.session_id,
    run_id=run_id,
    user_id=user_id,
    profile="analyst",
    channel=channel,
    tool_name="memory_write",
    tool_class=tool_class,  # type: ignore[arg-type]
    tool_args_redacted={"file": "notes/approval.md", "content": "<hash:test>"},
    args_hash=f"hash-{approval_id}",
    reason="Tool requires user approval",
    blast_radius_summary="state_write:memory_write",
    state="pending_user",
    requested_at=utc_now(),
    approval_constraint="standard",
    persistent_grant_scope="state_write:memory_write",
    policy_id="test-policy",
    policy_version="1",
    policy_bundle_hash="test-policy-bundle",
  )
  _run(store.create(request_record))
  event = {
    "type": "tool_approval_request",
    "approval_id": approval_id,
    "tool_call_id": tool_call_id,
    "nonce": f"nonce-{approval_id}",
    "tool_name": "memory_write",
    "tool_input": dict(request_record.tool_args_redacted),
    "resolved_qualifier": "",
    "reason": request_record.reason,
    "allow_persistent_approval": True,
    "ts": time.time(),
  }
  record.event_lines.append(event)
  return request_record


def _install_batch_pending_approval(
  *,
  app,
  store: SQLiteApprovalStore,
  batch_id: int,
  owner_user_id: str,
  channel: str = "tui",
  request_id_override: str | None = None,
  expires_at=None,
) -> tuple[ApprovalRequest, asyncio.Queue]:
  run_id = f"batch_{batch_id}"
  session_id = f"batch-stage-{batch_id}-{owner_user_id}"
  tool_call_id = f"tool-batch-{batch_id}-{owner_user_id}"
  approval_id = f"approval-batch-{batch_id}-{owner_user_id}"
  request_record = replace(
    _approval_record(
      chat_payload={"session_id": session_id},
      tool_call_id=tool_call_id,
      approval_id=approval_id,
      user_id=owner_user_id,
      channel=channel,
    ),
    request_id=request_id_override or run_id,
    run_id=run_id,
    profile="analyst",
    expires_at=expires_at,
  )
  _run(store.create(request_record))
  queue: asyncio.Queue = asyncio.Queue(maxsize=1)
  batch_session = SimpleNamespace(
    session_id=session_id,
    user_id=owner_user_id,
    user_email=None,
    channel=channel,
    role="owner",
    approval_store=store,
    approval_policy=app.state.gateway_approval_policy,
    pending_tools={
      approval_id: {
        "approval_id": approval_id,
        "tool_call_id": tool_call_id,
        "nonce": f"nonce-{approval_id}",
        "status": "approval_pending",
        "tool_name": request_record.tool_name,
        "tool_input": dict(request_record.tool_args_redacted),
        "resolved_qualifier": "external_write:execute_trade:AAPL",
        "reason": request_record.reason,
        "allow_persistent_approval": False,
      }
    },
    approval_queues={approval_id: queue},
  )
  app.state.batch_task_registry.approval_projections.register_session(
    batch_id=batch_id,
    owner_user_id=owner_user_id,
    channel=channel,
    session=batch_session,
  )
  return request_record, queue


def _install_pinned_batch_pending_approval(
  *,
  app,
  durable_store: SQLiteApprovalStore,
  projection_policy: _NoopPolicy,
  batch_id: int,
  approval_id: str,
  session_store: SQLiteApprovalStore | None = None,
  session_policy: _NoopPolicy | None = None,
  reason: str = "projection-only approval",
) -> tuple[ApprovalRequest, asyncio.Queue]:
  run_id = f"batch_{batch_id}"
  session_id = f"batch-stage-{approval_id}"
  tool_call_id = f"tool-{approval_id}"
  request_record = replace(
    _approval_record(
      chat_payload={"session_id": session_id},
      tool_call_id=tool_call_id,
      approval_id=approval_id,
      user_id="alice",
      channel="tui",
      tool_class="state_write",
    ),
    request_id=run_id,
    run_id=run_id,
    profile="analyst",
    reason=reason,
  )
  _run(durable_store.create(request_record))
  queue: asyncio.Queue = asyncio.Queue(maxsize=1)
  batch_session = SimpleNamespace(
    session_id=session_id,
    user_id="alice",
    channel="tui",
    approval_store=session_store or durable_store,
    approval_policy=session_policy or projection_policy,
    pending_tools={
      approval_id: {
        "approval_id": approval_id,
        "tool_call_id": tool_call_id,
        "nonce": f"nonce-{approval_id}",
        "status": "approval_pending",
      }
    },
    approval_queues={approval_id: queue},
  )
  app.state.batch_task_registry.approval_projections.register_session(
    batch_id=batch_id,
    owner_user_id="alice",
    channel="tui",
    session=batch_session,
    store=durable_store,
    policy=projection_policy,
  )
  return request_record, queue


@pytest.mark.parametrize("approved", [True, False])
def test_pending_chat_approval_blocks_sends_and_survives_resume(tmp_path, approved) -> None:
  resume_paths: dict[str, Path] = {}
  app, store, _policy, _writer = _make_app(
    tmp_path,
    session_resume_resolver=lambda **kwargs: resume_paths.get(kwargs["resume_session_id"], "not_found"),
    allow_service_credentials_for_interactive=True,
  )
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    approval, nonce = _install_captured_approval(
      store=store, chat_payload=chat, user_id="alice",
    )
    expected = [{
      "type": "tool_approval_request",
      "tool_call_id": approval.tool_call_id,
      "approval_id": approval.approval_id,
      "nonce": nonce,
      "tool_name": approval.tool_name,
      "tool_input": approval.tool_args_redacted,
      "resolved_qualifier": approval.blast_radius_summary,
      "reason": approval.reason,
      "allow_persistent_approval": False,
      "ts": approval.requested_at.timestamp(),
    }]
    send = {"messages": [{"role": "user", "content": "Continue"}]}

    def assert_parked(payload) -> None:
      read = client.get("/api/chat/pending-approvals", headers=_headers(payload))
      assert read.status_code == 200, read.text
      assert read.headers["Cache-Control"] == "private, no-store"
      assert read.json() == {"schema_version": 1, "pending_approvals": expected}
      refused = client.post("/api/chat", headers=_headers(payload), json=send)
      assert refused.status_code == 409, refused.text
      assert refused.json()["error"] == "approval_pending"
      assert refused.json()["pending_approvals"] == expected

    assert_parked(chat)
    for unrelated in (_chat_session(client, "alice"), _chat_session(client, "bob")):
      read = client.get("/api/chat/pending-approvals", headers=_headers(unrelated))
      assert read.json() == {"schema_version": 1, "pending_approvals": []}
    control = _control_session(client, "alice")
    assert client.get("/api/chat/pending-approvals", headers=_headers(control)).status_code == 400
    assert client.get("/api/chat/pending-approvals").status_code == 401
    resume_paths[chat["session_id"]] = tmp_path / f"{chat['session_id']}.jsonl"
    resumed_response = client.post("/api/chat/init", json={
      "api_key": API_KEY, "user_id": "alice", "context": {"channel": "tui"},
      "resume_session_id": chat["session_id"],
    })
    assert resumed_response.status_code == 200, resumed_response.text
    resumed = _with_model_entitlements(client, resumed_response.json())
    assert_parked(resumed)
    # A second reattach must include the first resumed session even though it
    # never ran a turn. Its own parked ask remains part of this conversation.
    second_approval, second_nonce = _install_captured_approval(
      store=store, chat_payload=resumed, user_id="alice",
    )
    resume_paths[resumed["session_id"]] = resume_paths[chat["session_id"]]
    again_response = client.post("/api/chat/init", json={
      "api_key": API_KEY, "user_id": "alice", "context": {"channel": "tui"},
      "resume_session_id": resumed["session_id"],
    })
    assert again_response.status_code == 200, again_response.text
    again = _with_model_entitlements(client, again_response.json())
    read = client.get("/api/chat/pending-approvals", headers=_headers(again))
    assert [(item["approval_id"], item["nonce"]) for item in read.json()["pending_approvals"]] == [
      (approval.approval_id, nonce), (second_approval.approval_id, second_nonce),
    ]
    for record in (approval, second_approval):
      _run(store.record_vote(record.approval_id, ApprovalVote(
        vote_id=f"vote-{record.approval_id}", approval_id=record.approval_id,
        decider_id="alice", decider_role="owner",
        decision="approved" if approved else "denied",
        decision_reason="test decision", decided_at=utc_now(),
      )))
    assert client.get("/api/chat/pending-approvals", headers=_headers(again)).json()["pending_approvals"] == []
    admitted = client.post("/api/chat", headers=_headers(again), json=send)
    assert admitted.status_code == 200, admitted.text


def test_pending_control_chat_approval_does_not_consume_message_request_id(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path, allow_service_credentials_for_interactive=True)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    started = client.post(
      "/api/control/runs", headers=_headers(control),
      json={"kind": "chat", "message": "Start a chat", "channel": "tui"},
    )
    assert started.status_code == 200, started.text
    chat = {"session_id": started.json()["chat_session_id"]}
    session = _session(app, chat)
    approval, nonce = _install_captured_approval(
      store=store, chat_payload=chat, user_id="alice",
    )
    expected = [{
      "type": "tool_approval_request",
      "tool_call_id": approval.tool_call_id,
      "approval_id": approval.approval_id,
      "nonce": nonce,
      "tool_name": approval.tool_name,
      "tool_input": approval.tool_args_redacted,
      "resolved_qualifier": approval.blast_radius_summary,
      "reason": approval.reason,
      "allow_persistent_approval": False,
      "ts": approval.requested_at.timestamp(),
    }]
    path = f"/api/control/runs/{chat['session_id']}/messages"
    send = {
      "messages": [{"role": "user", "content": "Continue"}],
      "request_id": "msg-retry-1",
    }
    refused = client.post(path, headers=_headers(control), json=send)
    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"]["error"] == "approval_pending"
    assert refused.json()["detail"]["pending_approvals"] == expected
    assert not any(
      event.get("type") == "parent_message_sent"
      for event in session.event_history.snapshot()
    )

    _run(store.record_vote(approval.approval_id, ApprovalVote(
      vote_id=f"vote-{approval.approval_id}", approval_id=approval.approval_id,
      decider_id="alice", decider_role="owner", decision="approved",
      decision_reason="test decision", decided_at=utc_now(),
    )))
    admitted = client.post(path, headers=_headers(control), json=send)
    assert admitted.status_code == 200, admitted.text
    assert admitted.json()["delivery_status"] == "delivered"
    assert admitted.json()["message_id"] == "msg-retry-1"
    parent_events = [
      event for event in session.event_history.snapshot()
      if event.get("type") == "parent_message_sent"
    ]
    assert len(parent_events) == 1
    assert parent_events[0]["request_id"] == "msg-retry-1"


@pytest.mark.parametrize(("store_error", "retryable"), [
  (ApprovalLedgerUnavailable("approval ledger busy: database is locked", retryable=True), True),
  (ApprovalLedgerUnavailable("approval store file is unavailable"), False),
  (ApprovalRemoteProtocolError("tunnel timed out", code="unavailable"), False),
  (ApprovalRemoteMigrationIncomplete("migrating"), True),
  (ApprovalRemoteStaleReservation("stale generation"), False),
  (OSError("lock unavailable"), False),
  (sqlite3.OperationalError("database is locked"), False),
])
def test_unavailable_approval_ledger_refuses_pending_read_but_not_chat(
  tmp_path, monkeypatch, caplog, store_error, retryable,
) -> None:
  app, _store, _policy, _writer = _make_app(tmp_path, allow_service_credentials_for_interactive=True)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    control = _control_session(client, "alice")
    reads: list[frozenset[str]] = []

    async def unavailable(*, tenant_storage_id: str, session_ids: frozenset[str]):
      assert tenant_storage_id == "alice"
      reads.append(session_ids)
      raise store_error

    monkeypatch.setattr(
      app.state.gateway_approval_store, "list_pending_session_approvals", unavailable,
    )
    read = client.get("/api/chat/pending-approvals", headers=_headers(chat))
    assert read.status_code == 503, read.text
    assert read.json()["error"] == "approval_ledger_unavailable"
    assert read.json()["retryable"] is retryable
    assert reads
    assert all(chat["session_id"] in session_ids for session_ids in reads)
    caplog.set_level(logging.WARNING, logger="agent_gateway.approvals")
    for path, session, body in (
      (
        "/api/chat", chat,
        {"messages": [{"role": "user", "content": "A plain turn"}]},
      ),
      (
        "/api/control/runs", control,
        {"kind": "chat", "message": "A plain turn", "channel": "tui"},
      ),
    ):
      reads.clear()
      caplog.clear()
      admitted = client.post(path, headers=_headers(session), json=body)
      assert admitted.status_code == 200, admitted.text
      expected_session_id = (
        chat["session_id"] if path == "/api/chat" else admitted.json()["chat_session_id"]
      )
      assert reads
      assert all(expected_session_id in session_ids for session_ids in reads)
      assert any(
        record.name == "agent_gateway.approvals" and record.levelno == logging.WARNING
        for record in caplog.records
      )


@pytest.mark.parametrize("persistent_grant_scope", [None, "external_write:execute_trade"])
def test_live_pending_chat_approval_projects_ledger_fields(tmp_path, persistent_grant_scope) -> None:
  app, store, _policy, _writer = _make_app(tmp_path, allow_service_credentials_for_interactive=True)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    approval = _approval_record(
      chat_payload=chat, tool_call_id="live-call", approval_id="live-ask",
      user_id="alice", persistent_grant_scope=persistent_grant_scope,
    )
    _run(store.create(approval))
    nonce = "live-entry-nonce"
    _session(app, chat).pending_tools[approval.approval_id] = {
      "approval_id": approval.approval_id,
      "tool_call_id": approval.tool_call_id,
      "nonce": nonce,
      "requested_at": 0,
      "status": "approval_pending",
      "tool_name": "stale-tool-name",
      "resolved_qualifier": "stale qualifier",
      "durable_approval": False,
    }
    expected = [{
      "type": "tool_approval_request",
      "tool_call_id": approval.tool_call_id,
      "approval_id": approval.approval_id,
      "nonce": nonce,
      "tool_name": approval.tool_name,
      "tool_input": approval.tool_args_redacted,
      "resolved_qualifier": approval.blast_radius_summary,
      "reason": approval.reason,
      "allow_persistent_approval": bool(persistent_grant_scope),
      "ts": approval.requested_at.timestamp(),
    }]
    read = client.get("/api/chat/pending-approvals", headers=_headers(chat))
    assert read.status_code == 200, read.text
    assert read.json() == {"schema_version": 1, "pending_approvals": expected}
    refused = client.post(
      "/api/chat", headers=_headers(chat),
      json={"messages": [{"role": "user", "content": "Continue"}]},
    )
    assert refused.status_code == 409, refused.text
    assert refused.json()["pending_approvals"] == expected


@pytest.mark.parametrize("approval_id", [None, "missing-ledger-row"])
def test_unrecorded_live_pending_approval_does_not_block_chat(tmp_path, approval_id) -> None:
  app, _store, _policy, _writer = _make_app(tmp_path, allow_service_credentials_for_interactive=True)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    entry = {
      "nonce": "unrecorded-nonce",
      "requested_at": int(time.time()),
      "status": "approval_pending",
      "tool_name": "execute_trade",
      "resolved_qualifier": "unrecorded approval",
      "durable_approval": False,
    }
    if approval_id is not None:
      entry["approval_id"] = approval_id
    _session(app, chat).pending_tools["unrecorded-call"] = entry
    read = client.get("/api/chat/pending-approvals", headers=_headers(chat))
    assert read.status_code == 200, read.text
    assert read.json() == {"schema_version": 1, "pending_approvals": []}
    admitted = client.post(
      "/api/chat", headers=_headers(chat),
      json={"messages": [{"role": "user", "content": "Continue"}]},
    )
    assert admitted.status_code == 200, admitted.text


def test_delegated_and_other_session_approvals_do_not_block_chat(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path, allow_service_credentials_for_interactive=True)
  with TestClient(app) as client:
    parent = _chat_session(client, "alice")
    delegated = _approval_record(
      chat_payload=parent, tool_call_id="delegated-call", approval_id="delegated-ask",
      user_id="alice", delegation_id="delegated-child",
    )
    _run(store.create(delegated))
    _link_sdk_root_approval(store, delegated)
    child = _chat_session(client, "alice")
    autonomous, _nonce = _install_captured_approval(
      store=store, chat_payload=child, user_id="alice",
    )
    assert autonomous.session_id != parent["session_id"]
    assert client.get("/api/chat/pending-approvals", headers=_headers(parent)).json()["pending_approvals"] == []
    admitted = client.post(
      "/api/chat", headers=_headers(parent),
      json={"messages": [{"role": "user", "content": "Continue"}]},
    )
    assert admitted.status_code == 200, admitted.text


def test_durable_identity_read_survives_client_and_gateway_restart(tmp_path) -> None:
  app, store, _, _ = _make_app(tmp_path)
  target = _approval_record(
    chat_payload={"session_id": "retired-telegram-session"},
    tool_call_id="target-call",
    approval_id="target-approval",
    user_id="alice",
    channel="telegram",
  )
  terminal = replace(
    target,
    approval_id="terminal-approval",
    tool_call_id="terminal-call",
    state="denied",
    decision="denied",
    decided_at=utc_now(),
    decider_id="alice",
    decision_reason="not this trade",
  )
  unrelated = replace(target, approval_id="unrelated-approval", tool_call_id="unrelated-call")
  foreign = replace(target, approval_id="foreign-approval", tool_call_id="foreign-call", user_id="bob")
  other_channel = replace(target, approval_id="excel-approval", tool_call_id="excel-call", channel="excel")
  for record in (target, terminal, unrelated, foreign, other_channel):
    _run(store.create(record))

  async def read_with_new_bot_client(current_app, control, approval_id):
    async with AsyncGatewayTransport(
      endpoint=GatewayEndpoint(base_url="http://testserver", api_key="not-used", channel="telegram"),
      http_transport=httpx.ASGITransport(app=current_app),
    ) as transport:
      return await transport.get_approval(approval_id, control_session=control)

  for gateway_generation in range(2):
    if gateway_generation:
      app, store, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
      control_payload = _control_session(client, "alice", channel="telegram")
      _set_session_channel(app, control_payload["session_id"], "telegram")
      control = ControlSession(
        token=control_payload["session_token"],
        session_id=control_payload["session_id"],
        expires_at=control_payload["expires_at"],
        channel="telegram",
        owner_user_id=control_payload["identity"]["owner_user_id"],
        mcp_authority=control_payload["identity"]["mcp_authority"],
      )
      # Neither gateway generation has a live chat session or pending-tool map.
      assert all(session.kind == "control" for session in app.state.auth.session_store.visible_sessions_snapshot())
      for _ in range(2):
        read = _run(read_with_new_bot_client(app, control, target.approval_id))
        assert read["approval_id"] == target.approval_id
        assert read["tool_call_id"] == target.tool_call_id
        assert read["state"] == "pending_user"
        assert "approvals" not in read
        assert "nonce" not in read
        assert all(record.approval_id not in json.dumps(read) for record in (unrelated, foreign, other_channel))
      decided = _run(read_with_new_bot_client(app, control, terminal.approval_id))
      assert decided["state"] == "denied"
      assert decided["decision_reason"] == "not this trade"
      missing = client.get("/api/control/approvals/not-found", headers=_headers(control_payload))
      assert missing.status_code == 404
      for hidden in (foreign,):
        response = client.get(f"/api/control/approvals/{hidden.approval_id}", headers=_headers(control_payload))
        assert response.status_code == missing.status_code
        assert response.content == missing.content
        assert hidden.approval_id not in response.text
      assert client.get(
        f"/api/control/approvals/{other_channel.approval_id}", headers=_headers(control_payload),
      ).status_code == 200
    assert _run(store.get(target.approval_id)) == target
    assert _run(store.get(terminal.approval_id)) == terminal


def test_durable_identity_read_keeps_control_auth_across_channels(tmp_path) -> None:
  app, store, _, _ = _make_app(tmp_path)
  approval = _approval_record(
    chat_payload={"session_id": "retired-session"},
    tool_call_id="delegated-call",
    approval_id="delegated-approval",
    user_id="alice",
    channel="excel",
    delegation_id="delegation-read",
  )
  _run(store.create(approval))
  with TestClient(app) as client:
    control = _control_session(client, "alice", channel="telegram")
    _set_session_channel(app, control["session_id"], "telegram")
    chat = _chat_session(client, "alice", channel="telegram")
    path = f"/api/control/approvals/{approval.approval_id}"
    assert client.get(path).status_code == 401
    assert client.get(path, headers=_headers(chat)).status_code == 401
    assert client.get(path, headers=_headers(control)).status_code == 200
    _create_delegation_grant(
      store,
      delegation_id="delegation-read",
      delegator_user_id="alice",
      excel_session_id="retired-session",
      delegator_channel="telegram",
    )
    response = client.get(path, headers=_headers(control))
    assert response.status_code == 200, response.text
    assert response.json()["approval_id"] == approval.approval_id


def test_durable_identity_read_uses_authenticated_canonical_and_raw_owner_ids(tmp_path) -> None:
  app, store, _, _ = _make_app(tmp_path)
  canonical = _approval_record(
    chat_payload={"session_id": "retired-session"},
    tool_call_id="canonical-call",
    approval_id="canonical-approval",
    user_id="42",
    channel="telegram",
  )
  legacy = replace(canonical, approval_id="raw-owner-approval", tool_call_id="raw-owner-call", user_id="alice")
  foreign = replace(canonical, approval_id="foreign-owner-approval", tool_call_id="foreign-owner-call", user_id="bob")
  for record in (canonical, legacy, foreign):
    _run(store.create(record))

  with TestClient(app) as client:
    control = _control_session(client, "alice", channel="telegram")
    authenticated = _session(app, control)
    authenticated.owner_user_id = "42"
    authenticated.risk_user_id = 42
    authenticated.raw_user_id = "alice"
    authenticated.user_id = "alice"
    authenticated.channel = "telegram"
    control["session_token"] = app.state.auth.issue_token(authenticated)
    for expected in (canonical, legacy):
      response = client.get(f"/api/control/approvals/{expected.approval_id}", headers=_headers(control))
      assert response.status_code == 200, response.text
      assert response.json()["approval_id"] == expected.approval_id
      assert response.json()["user_id"] == expected.user_id
      assert _run(store.get(expected.approval_id)) == expected
    missing = client.get("/api/control/approvals/absent", headers=_headers(control))
    hidden = client.get(f"/api/control/approvals/{foreign.approval_id}", headers=_headers(control))
    assert hidden.status_code == missing.status_code == 404
    assert hidden.content == missing.content
    assert foreign.approval_id not in hidden.text
    assert _run(store.get(foreign.approval_id)) == foreign


def test_control_approval_list_resolve_unblocks_queue_persists_grant_and_audits(tmp_path) -> None:
  app, store, policy, writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _with_role(app, _control_session(client, "alice"), "owner")
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="alice",
      tool_name="memory_write",
      tool_class="state_write",
      persistent_grant_scope="state_write:memory_write",
    )

    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    approvals = listed.json()["approvals"]
    assert [item["approval_id"] for item in approvals] == [approval.approval_id]
    assert approvals[0]["state"] == "pending_user"

    response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True, "allow_tool_type": True, "reason": "looks safe"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["approval"]["approval_id"] == approval.approval_id
    assert body["approval"]["state"] == "approved"
    assert body["approval"]["decider_id"] == "alice"

    assert policy.resolved == [approval.approval_id]
    assert queue.get_nowait() == {
      "approved": True,
      "allow_tool_type": True,
      "approval_id": approval.approval_id,
    }

    grant = _run(
      store.find_persistent_grant(
        user_id="alice",
        tool_name="memory_write",
        scope_hint="state_write:memory_write",
      )
    )
    assert grant is not None
    entries, _cursor = _run(writer.query(owner_user_id="alice", approval_id=approval.approval_id, event_type="vote_recorded"))
    assert len(entries) == 1
    assert entries[0].decider_id == "alice"
    assert entries[0].decider_role == "owner"
    assert entries[0].decision_reason == "looks safe"


def test_a_vote_on_a_busy_approval_ledger_is_the_named_retryable_refusal(
  tmp_path, monkeypatch,
) -> None:
  from agent_gateway import approval_store

  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _with_role(app, _control_session(client, "alice"), "owner")
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice",
    )
    url = f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}"
    monkeypatch.setattr(approval_store, "_SQLITE_BUSY_TIMEOUT_SECONDS", 0.05)
    # Another connection holds the ledger's write lock while the vote is recorded.
    holder = sqlite3.connect(store.path, isolation_level=None)
    try:
      holder.execute("BEGIN IMMEDIATE")
      busy = client.post(url, headers=_headers(control), json={"approved": True})
    finally:
      holder.close()
    assert busy.status_code == 503, busy.text
    assert busy.json() == {
      "error": "approval_ledger_unavailable",
      "detail": "Approval store unavailable",
      "retryable": True,
    }
    held = _run(store.get(approval.approval_id))
    assert held is not None and held.state == "pending_user"
    assert queue.empty()

    retried = client.post(url, headers=_headers(control), json={"approved": True})
    assert retried.status_code == 200, retried.text
    assert retried.json()["approval"]["state"] == "approved"


def test_control_approval_uses_canonical_owner_for_fresh_owner_vote(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice-control-alias")
    chat = _chat_session(client, "alice-chat-alias")
    outsider = _control_session(client, "bob")
    control_session = _session(app, control)
    chat_session = _session(app, chat)
    control_session.owner_user_id = "101"
    control_session.risk_user_id = 101
    control_session.role = "owner"
    chat_session.owner_user_id = "101"
    chat_session.risk_user_id = 101
    control["session_token"] = app.state.auth.issue_token(control_session)
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="101",
      approval_constraint="fresh_human_owner",
      required_owner_user_id="101",
    )

    owner_list = client.get("/api/control/approvals", headers=_headers(control))
    outsider_list = client.get("/api/control/approvals", headers=_headers(outsider))
    cross_user = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(outsider),
      json={"approved": True},
    )
    assert owner_list.status_code == 200, owner_list.text
    assert [item["approval_id"] for item in owner_list.json()["approvals"]] == [
      approval.approval_id
    ]
    assert outsider_list.status_code == 200, outsider_list.text
    assert outsider_list.json()["approvals"] == []
    assert cross_user.status_code == 404
    assert queue.empty()

    response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={
        "approved": True,
        "allow_tool_type": False,
        "reason": "canonical owner confirms",
      },
    )

    assert response.status_code == 200, response.text
    resolved = response.json()["approval"]
    assert resolved["state"] == "approved"
    assert resolved["decider_id"] == "101"
    assert resolved["required_owner_user_id"] == "101"
    assert queue.get_nowait()["approved"] is True


def test_fresh_owner_money_request_does_not_run_on_another_owner_vote(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(
    tmp_path,
    _NoopPolicy(owner_only_classes={"irreversible"}),
  )
  with TestClient(app) as client:
    control = _control_session(client, "101")
    chat = _chat_session(client, "101")
    control_session = _session(app, control)
    control_session.role = "owner"
    # A money-class approval is a fresh web sign-in's; this case is about the frozen owner.
    control_session.signed_in_person = True
    control["session_token"] = app.state.auth.issue_token(control_session)
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="101",
      tool_class="irreversible",
      approval_constraint="fresh_human_owner",
      required_owner_user_id="202",
    )

    response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True},
    )

    assert response.status_code == 200, response.text
    assert response.json()["approval"]["decider_id"] == "101"
    assert queue.get_nowait()["approved"] is False


def test_control_approval_endpoints_reject_chat_session_tokens(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="alice",
    )

    listed = client.get("/api/control/approvals", headers=_headers(chat))
    assert listed.status_code == 401
    assert listed.json()["detail"] == "Control session required"

    response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(chat),
      json={"approved": True},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Control session required"
    retry_response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}/notifications/retry",
      headers=_headers(chat),
    )
    assert retry_response.status_code == 401
    assert retry_response.json()["detail"] == "Control session required"
    assert queue.empty()


def test_control_approval_notification_retry_requeues_failed_outbox_with_redacted_response(tmp_path) -> None:
  async def failing_sender(_row: dict[str, Any]) -> None:
    raise NotificationRefused("telegram down")

  app, store, _policy, _writer = _make_app(tmp_path)
  store._notification_destination_resolver = lambda _request: [
    ApprovalNotificationDestination(channel="telegram", destination="chat-private")
  ]
  store._notification_sender = failing_sender
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="alice",
    )
    _run(store.enqueue_pending_approval_notification(approval))
    assert _run(store.deliver_pending_approval_notifications()) == 1
    failed_rows = _run(store.list_approval_notification_outbox(approval.approval_id))
    assert failed_rows[0]["state"] == "failed_retryable"
    assert failed_rows[0]["destination"] == "chat-private"
    store._notification_sender = None

    response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}/notifications/retry",
      headers=_headers(control),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body == {
      "status": "queued",
      "approval_id": approval.approval_id,
      "requeued": 1,
      "delivery_scheduled": False,
      "notification": {"state": "pending", "channels": ["telegram"]},
    }
    assert "chat-private" not in response.text
    assert "message" not in body
    requeued_rows = _run(store.list_approval_notification_outbox(approval.approval_id))
    assert requeued_rows[0]["state"] == "pending"
    assert requeued_rows[0]["last_error"] is None

    repeat = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}/notifications/retry",
      headers=_headers(control),
    )

    assert repeat.status_code == 200, repeat.text
    assert repeat.json() == {
      "status": "queued",
      "approval_id": approval.approval_id,
      "requeued": 0,
      "delivery_scheduled": False,
      "notification": {"state": "pending", "channels": ["telegram"]},
    }
    assert queue.empty()


def test_control_approvals_projects_unknown_deliveries_and_resends_parked_ask_by_tenant(
  tmp_path,
) -> None:
  async def unconfirmed_sender(_row: dict[str, Any]) -> None:
    raise TimeoutError("provider response lost after send")

  app, store, _policy, _writer = _make_app(tmp_path)
  store._notification_destination_resolver = lambda _request: [
    ApprovalNotificationDestination(channel="telegram", destination="chat-unknown-1")
  ]
  store._notification_sender = unconfirmed_sender
  with TestClient(app) as client:
    control = _control_session(client, "alice", channel="cli")
    owner_id = str(control["identity"]["owner_user_id"])
    parked = build_approval_request(
      tool_call_id="tool-parked-unknown",
      tool_name="execute_trade",
      tool_class="irreversible",
      tool_args_redacted={"ticker": "MSFT"},
      args_hash="hash-parked-unknown",
      run_context=RunContext(
        user_id=owner_id,
        request_id="req-parked-unknown",
        session_id="sess-parked-web",
        run_id="run-parked-web",
        profile="analyst",
        channel="web",
        registry_scope=RegistryScope("run", "run-parked-web", str(tmp_path)),
      ),
    )
    admitted = _run(
      store.admit_ask(
        parked,
        target_state="pending_user",
        nonce="nonce-parked-1",
        binding={
          "job_id": "job-parked-unknown",
          "tenant_storage_id": owner_id,
          "tool_call_id": parked.tool_call_id,
          "tool_name": parked.tool_name,
          "prepared_call": CanonicalPreparedToolCall(
            prepared_input={"ticker": "MSFT"},
            exact_backend="local",
          ),
          "dispatch_context": {},
          "credential_generation_ref": None,
        },
      )
    )
    assert admitted.request is not None
    _run(store.enqueue_pending_approval_notification(admitted.request))
    assert _run(store.deliver_pending_approval_notifications()) == 1
    store._notification_sender = None

    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    listed_item = next(
      item
      for item in listed.json()["approvals"]
      if item["approval_id"] == admitted.request.approval_id
    )
    notification = listed_item["notification"]
    assert notification["state"] == "delivery_unknown"
    assert notification["channels"] == ["telegram"]
    assert len(notification["unknown_deliveries"]) == 1
    unknown_entry = notification["unknown_deliveries"][0]
    assert unknown_entry["channel"] == "telegram"
    assert unknown_entry["destination"] == "chat-unknown-1"
    assert isinstance(unknown_entry["attempt_id"], str) and unknown_entry["attempt_id"]
    assert unknown_entry["unknown_cause"] == "send_unconfirmed"

    stale = client.post(
      f"/api/control/runs/{listed_item['session_id']}/approvals/{admitted.request.approval_id}/notifications/resend",
      headers=_headers(control),
      json={
        "channel": unknown_entry["channel"],
        "destination": unknown_entry["destination"],
        "attempt_id": "stale-attempt",
        "accept_duplicate": True,
      },
    )
    assert stale.status_code == 200, stale.text
    assert stale.json()["status"] == "not_resent"
    assert stale.json()["requeued"] == 0

    resent = client.post(
      f"/api/control/runs/{listed_item['session_id']}/approvals/{admitted.request.approval_id}/notifications/resend",
      headers=_headers(control),
      json={
        "channel": unknown_entry["channel"],
        "destination": unknown_entry["destination"],
        "attempt_id": unknown_entry["attempt_id"],
        "accept_duplicate": True,
      },
    )
    assert resent.status_code == 200, resent.text
    assert resent.json() == {
      "status": "queued",
      "approval_id": admitted.request.approval_id,
      "requeued": 1,
      "delivery_scheduled": False,
      "notification": {"state": "pending", "channels": ["telegram"]},
    }


@pytest.mark.parametrize("decision_channel", ["tui", "cli"])
def test_control_approval_list_resolve_routes_approval_pending_autonomous_decision_to_child_inbox(
  monkeypatch,
  tmp_path,
  decision_channel,
) -> None:
  from agent_gateway import autonomous_runner

  constructed_sessions: list[Any] = []
  original_session = approvals_module.GatewaySession

  def capture_session(**kwargs: Any):
    session = original_session(**kwargs)
    assert session.owner_user_id == kwargs["user_id"]
    constructed_sessions.append(session)
    return session

  monkeypatch.setattr(approvals_module, "GatewaySession", capture_session)

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "approval bridge test",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    autonomous_session = app.state.auth.session_store.get_session(run_id)
    assert autonomous_session is not None
    assert autonomous_session.kind == "chat"
    assert autonomous_session.purpose == AUTONOMOUS_RUNTIME_SESSION_PURPOSE
    assert autonomous_session.pending_tools == {}
    approval = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="alice",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"
    record.owner_user_id = "alice"
    control = _control_session(client, "alice", channel=decision_channel)

    listed = client.get("/api/control/approvals", headers=_headers(control))
    record.user_id = "henry"
    assert listed.status_code == 200, listed.text
    approvals = listed.json()["approvals"]
    assert [item["approval_id"] for item in approvals] == [approval.approval_id]
    assert approvals[0]["session_id"] == run_id
    assert approvals[0]["run_id"] == run_id

    response = client.post(
      f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True, "allow_tool_type": False, "reason": "reviewed diff"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["state"] == "approved"
    assert response.json()["approval"]["decider_caller_kind"] == "human"
    assert policy.resolved == [approval.approval_id]
    assert len(constructed_sessions) == 1
    assert constructed_sessions[0].owner_user_id == "alice"

    delivery = _run(
      store.get_autonomous_approval_delivery(
        approval.approval_id,
        tool_call_id=approval.tool_call_id,
        nonce=f"nonce-{approval.approval_id}",
      )
    )
    assert delivery is not None
    assert delivery["approved"] is True
    assert delivery["allow_tool_type"] is False
    assert record.approval_decisions_path is None
    assert record.approval_channel is not None

    decided = _run(store.get(approval.approval_id))
    for requested_vote, outcome in ((True, "already_decided"), (False, "conflict")):
      replay = client.post(
        f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
        headers=_headers(control),
        json={"approved": requested_vote, "reason": "retry must not replace the vote"},
      )
      assert replay.status_code == 200, replay.text
      result = replay.json()
      assert result["outcome"] == outcome
      assert result["state_unchanged"] is True
      assert result["requested_act"] == ("approve" if requested_vote else "deny")
      readback = client.get(result["next_call"]["path"], headers=_headers(control))
      assert readback.status_code == 200, readback.text
      assert readback.json() == result["approval"]
      assert _run(store.get(approval.approval_id)) == decided
      assert policy.resolved == [approval.approval_id]
      replayed_delivery = _run(store.get_autonomous_approval_delivery(
        approval.approval_id,
        tool_call_id=approval.tool_call_id,
        nonce=f"nonce-{approval.approval_id}",
      ))
      assert replayed_delivery is not None
      assert replayed_delivery["approved"] is True

    # A terminal vote made through another native consumer has no outbox.
    # Replaying it must not create/deliver an autonomous effect.
    record.state = "approval_pending"
    no_outbox = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="alice",
    )
    settled = _run(store.record_vote(no_outbox.approval_id, ApprovalVote(
      vote_id="native-denial",
      approval_id=no_outbox.approval_id,
      decider_id="alice",
      decider_role="owner",
      decision="denied",
      decision_reason="native owner already declined",
      decided_at=utc_now(),
    )))
    events_before = list(record.event_lines)
    for requested_vote, outcome in ((False, "already_decided"), (True, "conflict")):
      replay = client.post(
        f"/api/control/runs/{run_id}/approvals/{no_outbox.approval_id}",
        headers=_headers(control),
        json={"approved": requested_vote},
      )
      assert replay.status_code == 200, replay.text
      assert replay.json()["outcome"] == outcome
      assert replay.json()["state_unchanged"] is True
      assert _run(store.get(no_outbox.approval_id)) == settled
      assert _run(store.get_autonomous_approval_delivery(
        no_outbox.approval_id,
        tool_call_id=no_outbox.tool_call_id,
        nonce=f"nonce-{no_outbox.approval_id}",
      )) is None
      assert policy.resolved == [approval.approval_id]
      assert record.event_lines == events_before


def test_a_human_on_another_channel_retries_a_failed_autonomous_delivery_without_a_404(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "Audit the tracker",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app, store=store, run_id=run_id, user_id="alice",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"
    record.owner_user_id = "alice"
    human_elsewhere = _control_session(client, "alice", channel="cli")
    url = f"/api/control/runs/{run_id}/approvals/{approval.approval_id}"

    real_deliver = approvals_module.deliver_autonomous_approval_outbox
    attempts: list[str] = []

    async def fail_first_delivery(**kwargs: Any):
      attempts.append(kwargs["channel"])
      if len(attempts) == 1:
        raise OSError("inbox unavailable")
      return await real_deliver(**kwargs)

    monkeypatch.setattr(approvals_module, "deliver_autonomous_approval_outbox", fail_first_delivery)
    first = client.post(url, headers=_headers(human_elsewhere), json={"approved": True})
    assert first.status_code == 409, first.text
    retried = client.post(url, headers=_headers(human_elsewhere), json={"approved": True})

    assert retried.status_code == 200, retried.text
    assert attempts and set(attempts) == {record.channel}


def test_replaying_an_undelivered_order_approval_is_checked_as_the_vote_is(monkeypatch, tmp_path) -> None:
  # An order's approval was recorded and its delivery is still in the outbox. A signed-in web
  # session whose role may not approve an order replays `approved`: the replay delivers a decision
  # on an order, so it is refused as the vote itself would be, before the outbox is touched
  # (audit eb7a2341a883; c3771f0bce). The product-minted session is the web key's, role `invite`.
  from agent_gateway import autonomous_runner
  from agent_gateway.control_plane.autonomous_approval_delivery import autonomous_approval_delivery_context

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, _policy, _writer = _order_app(tmp_path, role="invite", policy=_NoopPolicy(owner_only_classes={"irreversible"}))
  with TestClient(app) as client:
    control = _session_for_key(client, "/api/control/session", "web-key")
    session = _session(app, control)
    assert (session.caller_kind, session.signed_in_person, session.role) == ("human", True, "invite")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "Place it", "channel": "web"},
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app, store=store, run_id=run_id, user_id="101", channel="web", tool_class="irreversible",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"
    record.owner_user_id = "101"
    vote = ApprovalVote(
      vote_id=f"vote-{approval.approval_id}", approval_id=approval.approval_id,
      decider_id="101", decider_role="owner", decision="approved",
      decision_reason=None, decided_at=utc_now(),
    )
    _run(store.record_vote_with_autonomous_delivery(
      approval.approval_id, vote,
      delivery=autonomous_approval_delivery_context(
        record, tool_call_id=approval.tool_call_id, nonce=f"nonce-{approval.approval_id}",
      ),
    ))
    delivered: list[str] = []

    async def record_delivery(**kwargs: Any):
      delivered.append(kwargs["approval_id"])

    monkeypatch.setattr(approvals_module, "deliver_autonomous_approval_outbox", record_delivery)
    refused = client.post(
      f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": True},
    )

    assert refused.status_code == 403, refused.text
    assert "Role is not authorized to approve this tool class" in refused.json()["error"]
    assert delivered == []


def test_replaying_an_undelivered_order_approval_needs_a_fresh_sign_in(monkeypatch, tmp_path) -> None:
  # An order's approval was recorded and its delivery is still in the outbox. A `human` owner who
  # is not a fresh sign-in (what a `decides` connection gives) replays `approved`: the role is
  # allowed, so only the signed-in-person rule can refuse it, before the outbox is touched.
  from agent_gateway import autonomous_runner
  from agent_gateway.control_plane.autonomous_approval_delivery import autonomous_approval_delivery_context

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  policy = _NoopPolicy(owner_only_classes={"irreversible"})
  app, store, _policy, _writer = _order_app(tmp_path, role="owner", policy=policy)
  with TestClient(app) as client:
    control = _session_for_key(client, "/api/control/session", "restored-web-key")
    session = _session(app, control)
    assert (session.caller_kind, session.signed_in_person) == ("human", False)
    assert policy.role_authorized_for_class(decider_role=session.role, tool_class="irreversible")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "Place it", "channel": "web"},
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app, store=store, run_id=run_id, user_id="101", channel="web", tool_class="irreversible",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"
    record.owner_user_id = "101"
    vote = ApprovalVote(
      vote_id=f"vote-{approval.approval_id}", approval_id=approval.approval_id,
      decider_id="101", decider_role="owner", decision="approved",
      decision_reason=None, decided_at=utc_now(),
    )
    _run(store.record_vote_with_autonomous_delivery(
      approval.approval_id, vote,
      delivery=autonomous_approval_delivery_context(
        record, tool_call_id=approval.tool_call_id, nonce=f"nonce-{approval.approval_id}",
      ),
    ))
    delivered: list[str] = []

    async def record_delivery(**kwargs: Any):
      delivered.append(kwargs["approval_id"])

    monkeypatch.setattr(approvals_module, "deliver_autonomous_approval_outbox", record_delivery)
    refused = client.post(
      f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": True},
    )

    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "order_decision_requires_signed_in_person"
    assert delivered == []


@pytest.mark.parametrize("decision_channel", ["tui", "cli"])
def test_batch_approval_list_and_vote_use_canonical_owner_and_exact_durable_join(
  tmp_path,
  monkeypatch,
  decision_channel,
) -> None:
  monkeypatch.setattr(
    approvals_module,
    "_session_owner_user_id",
    lambda _session: "1",
  )
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control_payload = _control_session(client, "henry", channel=decision_channel)
    approval, queue = _install_batch_pending_approval(
      app=app,
      store=store,
      batch_id=59,
      owner_user_id="1",
    )

    listed = client.get("/api/control/approvals", headers=_headers(control_payload))
    assert listed.status_code == 200, listed.text
    assert [item["approval_id"] for item in listed.json()["approvals"]] == [
      approval.approval_id
    ]
    assert listed.json()["approvals"][0]["run_id"] == "batch_59"

    response = client.post(
      f"/api/control/runs/batch_59/approvals/{approval.approval_id}",
      headers=_headers(control_payload),
      json={"approved": True, "reason": "reviewed batch write"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["state"] == "approved"
    assert response.json()["approval"]["decider_caller_kind"] == "human"
    assert policy.resolved == [approval.approval_id]
    assert queue.get_nowait() == {
      "approved": True,
      "allow_tool_type": False,
      "approval_id": approval.approval_id,
    }


def test_batch_approval_endpoints_pin_projection_store_and_policy_across_same_id_abc(
  tmp_path,
) -> None:
  app_policy = _NoopPolicy()
  session_policy = _NoopPolicy()
  projection_policy = _NoopPolicy()
  app, app_store, _, _writer = _make_app(tmp_path, app_policy)
  session_store = SQLiteApprovalStore(tmp_path / "session-approvals.sqlite3")
  projection_store = SQLiteApprovalStore(tmp_path / "projection-approvals.sqlite3")
  with TestClient(app) as client:
    control = _with_role(app, _control_session(client, "alice"), "owner")
    approval, queue = _install_pinned_batch_pending_approval(
      app=app,
      durable_store=projection_store,
      projection_policy=projection_policy,
      batch_id=71,
      approval_id="approval-same-id-abc",
      session_store=session_store,
      session_policy=session_policy,
      reason="projection-C",
    )
    _run(app_store.create(replace(approval, reason="application-A")))
    _run(session_store.create(replace(approval, reason="session-B")))

    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    assert [item["approval_id"] for item in listed.json()["approvals"]] == [
      approval.approval_id
    ]
    assert listed.json()["approvals"][0]["reason"] == "projection-C"
    response = client.post(
      f"/api/control/runs/batch_71/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True, "reason": "pin C"},
    )

    assert response.status_code == 200, response.text
    app_record = _run(app_store.get(approval.approval_id))
    session_record = _run(session_store.get(approval.approval_id))
    projection_record = _run(projection_store.get(approval.approval_id))
    assert app_record is not None
    assert session_record is not None
    assert projection_record is not None
    assert app_record.state == "pending_user"
    assert session_record.state == "pending_user"
    assert projection_record.state == "approved"
    assert app_policy.resolved == []
    assert session_policy.resolved == []
    assert projection_policy.resolved == [approval.approval_id]
    assert app_policy.authorization_checks == []
    assert session_policy.authorization_checks == []
    assert projection_policy.authorization_checks == [("owner", "state_write")]
    assert queue.get_nowait()["approved"] is True


def test_batch_approval_projection_only_store_is_listed_and_resolved(tmp_path) -> None:
  app, app_store, app_policy, _writer = _make_app(tmp_path)
  projection_store = SQLiteApprovalStore(tmp_path / "projection-only.sqlite3")
  projection_policy = _NoopPolicy()
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    approval, queue = _install_pinned_batch_pending_approval(
      app=app,
      durable_store=projection_store,
      projection_policy=projection_policy,
      batch_id=72,
      approval_id="approval-projection-only",
      session_store=app_store,
      session_policy=app_policy,
    )

    assert _run(app_store.get(approval.approval_id)) is None
    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    assert [item["approval_id"] for item in listed.json()["approvals"]] == [
      approval.approval_id
    ]
    response = client.post(
      f"/api/control/runs/batch_72/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": False, "reason": "projection only"},
    )
    assert response.status_code == 200, response.text
    projection_record = _run(projection_store.get(approval.approval_id))
    assert projection_record is not None
    assert projection_record.state == "denied"
    assert _run(app_store.get(approval.approval_id)) is None
    assert projection_policy.resolved == [approval.approval_id]
    assert app_policy.resolved == []
    assert queue.get_nowait()["approved"] is False


def test_batch_approval_rejects_cross_user_run_and_durable_identity_mismatch(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    bob = _control_session(client, "bob")
    approval, queue = _install_batch_pending_approval(
      app=app,
      store=store,
      batch_id=60,
      owner_user_id="alice",
    )

    for session_payload, run_id in (
      (bob, "batch_60"),
      (alice, "batch_61"),
    ):
      response = client.post(
        f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
        headers=_headers(session_payload),
        json={"approved": True},
      )
      assert response.status_code == 404
    assert queue.empty()

    mismatched, mismatch_queue = _install_batch_pending_approval(
      app=app,
      store=store,
      batch_id=62,
      owner_user_id="alice",
      request_id_override="batch_999",
    )
    assert [item["approval_id"] for item in client.get(
      "/api/control/approvals",
      headers=_headers(alice),
    ).json()["approvals"]] == [approval.approval_id]
    response = client.post(
      f"/api/control/runs/batch_62/approvals/{mismatched.approval_id}",
      headers=_headers(alice),
      json={"approved": True},
    )
    assert response.status_code == 404
    assert queue.empty()
    assert mismatch_queue.empty()


def test_batch_approval_delivers_late_authenticated_vote_after_old_expiry(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    approval, queue = _install_batch_pending_approval(
      app=app,
      store=store,
      batch_id=61,
      owner_user_id="alice",
      expires_at=datetime(2000, 1, 1, tzinfo=UTC),
    )
    pending_record = _run(store.get(approval.approval_id))
    assert pending_record is not None
    assert pending_record.state == "pending_user"
    response = client.post(
      f"/api/control/runs/batch_61/approvals/{approval.approval_id}",
      headers=_headers(alice),
      json={"approved": True},
    )
    assert response.status_code == 200, response.text
    approved_record = _run(store.get(approval.approval_id))
    assert approved_record is not None
    assert approved_record.state == "approved"
    assert approved_record.decider_id == "alice"
    delivered = queue.get_nowait()
    assert delivered["approved"] is True
    assert queue.empty()


def test_cancel_autonomous_run_denies_pending_approval_and_clears_queue(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.control_plane import runs_helpers

  constructed_sessions: list[Any] = []
  original_session = runs_helpers.GatewaySession

  def capture_session(**kwargs: Any):
    session = original_session(**kwargs)
    assert session.owner_user_id == kwargs["user_id"]
    constructed_sessions.append(session)
    return session

  monkeypatch.setattr(runs_helpers, "GatewaySession", capture_session)


  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "1")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "approval cancel bridge test",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="1",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"
    record.owner_user_id = "1"
    record.user_id = "henry"

    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    assert [item["approval_id"] for item in listed.json()["approvals"]] == [approval.approval_id]

    cancelled = client.delete(f"/api/control/runs/{run_id}", headers=_headers(control))
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["state"] == "cancelled"
    assert cancelled.json()["pending_approvals_close"] == {"status": "closed", "reason": None}
    assert constructed_sessions == []

    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "denied"
    assert stored.decider_id == "1"
    assert stored.decision == "denied"
    assert stored.decision_reason == RUN_CANCELLED_REASON
    assert _vote_count(store, approval.approval_id) == 0
    assert policy.resolved == []

    after_cancel = client.get("/api/control/approvals", headers=_headers(control))
    assert after_cancel.status_code == 200, after_cancel.text
    assert after_cancel.json()["approvals"] == []

    assert record is not None
    delivery = _run(
      store.get_autonomous_approval_delivery(
        approval.approval_id,
        tool_call_id=approval.tool_call_id,
        nonce=f"nonce-{approval.approval_id}",
      )
    )
    assert delivery is None
    assert record.approval_decisions_path is None
    assert record.approval_channel is None


def _vote_count(store: SQLiteApprovalStore, approval_id: str) -> int:
  # Through the store's own connection: a bare `sqlite3.connect` is never closed by
  # `with` and is freed only by the cyclic GC (its statement cache refers back to it),
  # so its close lands at a random later allocation, outside the ledger's custody lock;
  # as the last connection it unlinks the -wal/-shm the gateway is checking mid-open.
  with store._connection() as conn:
    row = conn.execute(
      "SELECT COUNT(*) FROM approval_votes WHERE approval_id = ?",
      (approval_id,),
    ).fetchone()
  return int(row[0])


def test_chat_run_delete_cancels_pending_approval_without_vote_row(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="alice",
    )

    deleted = client.delete(
      f"/api/control/runs/{chat['session_id']}",
      headers=_headers(control),
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["state"] == "cancelled"

    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "denied"
    assert stored.decision == "denied"
    assert stored.decision_reason == RUN_CANCELLED_REASON
    assert stored.decider_id == "alice"
    assert _vote_count(store, approval.approval_id) == 0
    assert policy.resolved == [approval.approval_id]
    assert policy.authorization_checks == []
    assert queue.get_nowait() == {
      "approved": False,
      "allow_tool_type": False,
      "approval_id": approval.approval_id,
    }
    assert app.state.auth.session_store.get_session(chat["session_id"]) is None


def test_chat_run_delete_after_approval_resolved_keeps_first_terminal(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    chat = _chat_session(client, "alice")
    approval, _queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="alice",
    )
    _run(
      store.transition_state(
        approval.approval_id,
        "approved",
        decider_id="alice",
        decision="approved",
        decision_reason="reviewed",
      )
    )

    deleted = client.delete(
      f"/api/control/runs/{chat['session_id']}",
      headers=_headers(control),
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["state"] == "cancelled"

    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "approved"
    assert stored.decision == "approved"
    assert stored.decision_reason == "reviewed"
    assert _vote_count(store, approval.approval_id) == 0
    assert policy.resolved == []
    assert app.state.auth.session_store.get_session(chat["session_id"]) is None


@pytest.mark.parametrize(
  ("action", "decision_event"),
  [
    ("cancel", "tool_approval_decided"),
    ("cancel", "approval_decision_sent"),
    ("cancel", None),
    ("shutdown", "tool_approval_decided"),
    ("shutdown", "approval_decision_sent"),
    ("shutdown", None),
  ],
)
def test_stopping_run_preserves_acknowledged_grants_and_shutdown_grants(
  monkeypatch,
  tmp_path,
  action: str,
  decision_event: str | None,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import PersistentGrant
  from agent_gateway.control_plane.autonomous_approval_delivery import autonomous_approval_delivery_context

  async def fake_exec(*args, **kwargs):
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous", "profile": "analyst", "mode": "task",
        "task": "preserve an earlier persistent approval", "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app, store=store, run_id=run_id, user_id="alice",
    )
    registry = app.state.subprocess_registry
    record = registry._find_by_control_run_id(run_id)
    assert record is not None

    async def earn_grant() -> PersistentGrant:
      vote = ApprovalVote(
        vote_id=f"vote-{approval.approval_id}",
        approval_id=approval.approval_id,
        decider_id="alice", decider_role="owner",
        decision="approved", decision_reason="allow_tool_type",
        decided_at=utc_now(),
      )
      if action == "cancel":
        await store.record_vote_with_autonomous_delivery(
          approval.approval_id, vote,
          delivery=autonomous_approval_delivery_context(
            record, tool_call_id=approval.tool_call_id, nonce=f"nonce-{approval.approval_id}",
          ),
        )
      else:
        await store.record_vote(approval.approval_id, vote)
      return await store.create_persistent_grant(PersistentGrant(
        grant_id=f"grant-{approval.approval_id}", user_id="alice",
        tool_name=approval.tool_name, scope_hint=str(approval.persistent_grant_scope),
        args_predicate=None, granted_at=utc_now(), expires_at=None, revoked_at=None,
        granted_via_approval_id=approval.approval_id, policy_id=approval.policy_id,
      ))

    grant = _run(earn_grant())
    if action == "cancel":
      nonce = f"nonce-{approval.approval_id}"
      with store.autonomous_approval_delivery_append_transaction(
        approval.approval_id, tool_call_id=approval.tool_call_id, nonce=nonce, approved=True,
      ):
        pass
      delivery = _run(store.get_autonomous_approval_delivery(
        approval.approval_id, tool_call_id=approval.tool_call_id, nonce=nonce,
      ))
      assert delivery is not None
      _run(store.acknowledge_autonomous_approval_delivery(
        approval.approval_id, task_id=record.task_id, control_run_id=record.control_run_id,
        session_id=record.session_id, channel_id=record.channel_id,
        tool_call_id=approval.tool_call_id, nonce=nonce, approved=True,
        decided_at_ns=delivery["decided_at_ns"],
      ))
      record.event_lines = []
    if decision_event is not None:
      record.event_lines.append({
        "type": decision_event,
        "approval_id": approval.approval_id,
        "tool_call_id": approval.tool_call_id,
      })
    if action == "cancel":
      cancelled = client.delete(f"/api/control/runs/{run_id}", headers=_headers(control))
      assert cancelled.status_code == 200, cancelled.text
      assert cancelled.json()["pending_approvals_close"] == {"status": "closed", "reason": None}
    else:
      assert client.portal is not None
      client.portal.call(registry.shutdown)
      assert record.shutdown_requested is True
      restarted = autonomous_runner.AutonomousRegistry(
        api_dir=registry._api_dir,
        log_dir=registry._log_dir,
        approval_store=store,
      )
      rehydrated = restarted.run_for_task(record.task_id)
      assert rehydrated is not None
      assert rehydrated.shutdown_requested is True
      _run(restarted.close_pending_approvals_of_terminal_runs())
    assert _run(store.find_persistent_grant(
      user_id="alice", tool_name=approval.tool_name, scope_hint=grant.scope_hint,
    )) == grant


def test_shutdown_during_cancel_window_preserves_grant_fence_after_restart(
  monkeypatch, tmp_path,
) -> None:
  from dataclasses import replace

  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import PersistentGrant
  from agent_gateway.approval_store import PersistentGrantCancellationFenced
  from agent_gateway.control_plane.autonomous_approval_delivery import autonomous_approval_delivery_context

  async def fake_exec(*args, **kwargs):
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous", "profile": "analyst", "mode": "task",
        "task": "cancel before gateway shutdown", "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app, store=store, run_id=run_id, user_id="alice",
    )
    registry = app.state.subprocess_registry
    record = registry._find_by_control_run_id(run_id)
    assert record is not None

    async def earn_grant() -> PersistentGrant:
      vote = ApprovalVote(
        vote_id=f"vote-{approval.approval_id}",
        approval_id=approval.approval_id,
        decider_id="alice", decider_role="owner",
        decision="approved", decision_reason="allow_tool_type",
        decided_at=utc_now(),
      )
      await store.record_vote_with_autonomous_delivery(
        approval.approval_id, vote,
        delivery=autonomous_approval_delivery_context(
          record, tool_call_id=approval.tool_call_id, nonce=f"nonce-{approval.approval_id}",
        ),
      )
      return await store.create_persistent_grant(PersistentGrant(
        grant_id=f"grant-{approval.approval_id}", user_id="alice",
        tool_name=approval.tool_name, scope_hint=str(approval.persistent_grant_scope),
        args_predicate=None, granted_at=utc_now(), expires_at=None, revoked_at=None,
        granted_via_approval_id=approval.approval_id, policy_id=approval.policy_id,
      ))

    grant = _run(earn_grant())
    assert grant.revoked_at is None
    record.cancellation_requested = True
    record.cancel_window_open = True
    registry._checked_manifest_write(record, phase="cancellation request")
    registry._approval_store = None
    assert client.portal is not None
    try:
      client.portal.call(registry.shutdown)
    finally:
      registry._approval_store = store
    assert record.state == "killed"
    assert record.shutdown_requested is False
    assert _run(store.find_persistent_grant(
      user_id="alice", tool_name=approval.tool_name, scope_hint=grant.scope_hint,
    )) == grant
    restarted = autonomous_runner.AutonomousRegistry(
      api_dir=registry._api_dir, log_dir=registry._log_dir, approval_store=store,
    )
    rehydrated = restarted.run_for_task(record.task_id)
    assert rehydrated is not None
    assert rehydrated.shutdown_requested is False
    _run(restarted.close_pending_approvals_of_terminal_runs())
    assert _run(store.find_persistent_grant(
      user_id="alice", tool_name=approval.tool_name, scope_hint=grant.scope_hint,
    )) is None
    with pytest.raises(PersistentGrantCancellationFenced):
      _run(store.create_persistent_grant(replace(grant, grant_id="late-window-grant")))


@pytest.mark.parametrize("message_id", ["x" * 2049, " leading", "trailing ", "\nleading", "trailing\t", ""])
def test_operator_message_id_is_rejected_at_http_entry(tmp_path, message_id: str) -> None:
  app, _store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    response = client.post(
      "/api/control/runs/not-dispatched/messages",
      headers=_headers(control),
      json={"message": "steer", "message_id": message_id},
    )
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("message_id", ["x", "x" * 2048, "interior\ttab", "interior\nnewline"])
def test_operator_message_id_round_trips_at_full_length_and_on_replay(
  monkeypatch,
  tmp_path,
  message_id: str,
) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, _store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous", "profile": "analyst", "mode": "task",
        "task": "operator ID replay", "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    path = f"/api/control/runs/{start.json()['run_id']}/messages"
    for delivery_status in ("delivered", "duplicate"):
      response = client.post(
        path, headers=_headers(control),
        json={"message": "steer", "message_id": message_id},
      )
      assert response.status_code == 200, response.text
      assert response.json()["message_id"] == message_id
      assert response.json()["delivery_status"] == delivery_status


def test_autonomous_cancel_fences_undelivered_approval_grant_after_stopping_run(
  monkeypatch,
  tmp_path,
) -> None:
  """Cancel stops the process before fencing a committed but undelivered grant."""
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "approval cancellation race",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="alice",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"

    grant_committed = threading.Event()
    cancellation_fence_committed = threading.Event()
    release_approval = threading.Event()
    release_cancellation = threading.Event()
    original_create_grant = store.create_persistent_grant
    original_fence = store.quarantine_ask

    async def pause_after_grant_commit(*args: Any, **kwargs: Any) -> Any:
      created = await original_create_grant(*args, **kwargs)
      grant_committed.set()
      while not release_approval.is_set():
        await asyncio.sleep(0.001)
      return created

    async def track_cancellation_fence(*args: Any, **kwargs: Any) -> Any:
      result = await original_fence(*args, **kwargs)
      cancellation_fence_committed.set()
      while not release_cancellation.is_set():
        await asyncio.sleep(0.001)
      return result

    monkeypatch.setattr(
      store,
      "create_persistent_grant",
      pause_after_grant_commit,
    )
    monkeypatch.setattr(
      store,
      "quarantine_ask",
      track_cancellation_fence,
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
      try:
        approve_future = executor.submit(
          client.post,
          f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
          headers=_headers(control),
          json={
            "approved": True,
            "allow_tool_type": True,
            "reason": "approve before cancellation",
          },
        )
        assert grant_committed.wait(timeout=2)
        record.event_lines = []
        cancel_future = executor.submit(
          client.delete,
          f"/api/control/runs/{run_id}",
          headers=_headers(control),
        )
        assert cancellation_fence_committed.wait(timeout=2)
        assert record.proc is not None
        assert record.proc.returncode is not None
        release_approval.set()
        approve_response = approve_future.result(timeout=3)
        release_cancellation.set()
        cancel_response = cancel_future.result(timeout=3)
      finally:
        # A failed wait above must fail the test, not leave a handler paused
        # on its release event while the executor's exit waits for it.
        release_approval.set()
        release_cancellation.set()

    assert approve_response.status_code == 409, approve_response.text
    assert cancel_response.status_code == 200, cancel_response.text
    assert cancel_response.json()["state"] == "cancelled"
    assert cancel_response.json()["pending_approvals_close"] == {
      "status": "closed",
      "reason": None,
    }
    assert record.proc is not None
    assert record.proc.returncode is not None
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "approved"
    assert record.approval_decisions_path is None
    assert record.approval_channel is None
    assert _run(
      store.find_persistent_grant(
        user_id="alice",
        tool_name=approval.tool_name,
        scope_hint=str(approval.persistent_grant_scope),
      )
    ) is None


def test_autonomous_cancel_stops_run_then_denies_ask_without_delivery(
  monkeypatch,
  tmp_path,
) -> None:
  """A late approve conflicts with the closed ask and creates no delivery or grant."""
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "cancellation wins approval race",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="alice",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"

    terminalized = threading.Event()
    release_cancellation = threading.Event()
    original_cancel = store.cancel_undecided

    async def pause_after_terminalization(
      *args: Any,
      **kwargs: Any,
    ) -> Any:
      result = await original_cancel(*args, **kwargs)
      if result.ended_ask:
        terminalized.set()
        while not release_cancellation.is_set():
          await asyncio.sleep(0.001)
      return result

    monkeypatch.setattr(
      store,
      "cancel_undecided",
      pause_after_terminalization,
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
      try:
        cancel_future = executor.submit(
          client.delete,
          f"/api/control/runs/{run_id}",
          headers=_headers(control),
        )
        assert terminalized.wait(timeout=2)
        approve_future = executor.submit(
          client.post,
          f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
          headers=_headers(control),
          json={
            "approved": True,
            "allow_tool_type": True,
            "reason": "late approval",
          },
        )
        approve_response = approve_future.result(timeout=3)
        release_cancellation.set()
        cancel_response = cancel_future.result(timeout=3)
      finally:
        release_cancellation.set()

    assert approve_response.status_code == 200, approve_response.text
    assert approve_response.json()["outcome"] == "conflict"
    assert approve_response.json()["requested_act"] == "approve"
    assert approve_response.json()["state_unchanged"] is True
    assert approve_response.json()["approval"]["state"] == "denied"
    assert cancel_response.status_code == 200, cancel_response.text
    assert cancel_response.json()["state"] == "cancelled"
    assert record.proc is not None
    assert record.proc.returncode is not None
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "denied"
    delivery = _run(
      store.get_autonomous_approval_delivery(
        approval.approval_id,
        tool_call_id=approval.tool_call_id,
        nonce=f"nonce-{approval.approval_id}",
      )
    )
    assert delivery is None
    assert cancel_response.json()["pending_approvals_close"] == {
      "status": "closed",
      "reason": None,
    }
    assert record.approval_decisions_path is None
    assert record.approval_channel is None
    assert _run(
      store.find_persistent_grant(
        user_id="alice",
        tool_name=approval.tool_name,
        scope_hint=str(approval.persistent_grant_scope),
      )
    ) is None


def test_a_vote_on_a_pending_ask_of_an_ended_run_is_settled_by_the_ended_run_close(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "approval timeout bridge test",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="alice",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"

    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    assert [item["approval_id"] for item in listed.json()["approvals"]] == [approval.approval_id]

    # The record reads failed while its reaper has not settled it yet.
    record.state = "failed"
    record.exit_code = 1
    record.completed_at = time.time()

    after_failure = client.get("/api/control/approvals", headers=_headers(control))
    assert after_failure.status_code == 200, after_failure.text
    assert after_failure.json()["approvals"] == []

    response = client.post(
      f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True, "allow_tool_type": False, "reason": "too late"},
    )

    # No process is left to receive the vote: the ended run's close settles the
    # ask, the vote records nothing, and the door answers the stored denial.
    assert response.status_code == 200, response.text
    assert response.json()["outcome"] == "conflict"
    assert response.json()["approval"]["decision_reason"] == RUN_ENDED_REASON
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert (stored.state, stored.decision_reason) == ("denied", RUN_ENDED_REASON)
    assert policy.resolved == []

    # Once the row is decided the vote owner answers, its expiry included,
    # though the run still is not running.
    second = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="alice",
    )
    _run(store.transition_state(second.approval_id, "expired"))
    expired = client.post(
      f"/api/control/runs/{run_id}/approvals/{second.approval_id}",
      headers=_headers(control),
      json={"approved": True, "allow_tool_type": False, "reason": "too late"},
    )
    assert expired.status_code == 410, expired.text
    assert expired.json()["error"] == "Approval request expired"

    # A decided row that names another session is not this run's to read.
    foreign = replace(
      approval, approval_id="appr-foreign", approval_chain_id="appr-foreign",
      tool_call_id="tool-foreign", session_id="another-session",
    )
    _run(store.create(foreign))
    _run(store.transition_state("appr-foreign", "denied"))
    record.event_lines.append({
      "type": "tool_approval_request", "approval_id": "appr-foreign",
      "tool_call_id": "tool-foreign", "nonce": "nonce-appr-foreign",
    })
    foreign_vote = client.post(
      f"/api/control/runs/{run_id}/approvals/appr-foreign",
      headers=_headers(control),
      json={"approved": True, "allow_tool_type": False, "reason": "not mine"},
    )
    assert foreign_vote.status_code == 404, foreign_vote.text
    # The vote owner's refusal; the route's own 404 reads "Run approval not found".
    assert foreign_vote.json()["error"] == "Approval request not found"
    assert record.proc is not None
    record.proc.returncode = 1


def test_a_late_vote_on_the_ask_of_a_run_whose_process_exited_reads_the_denial(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "approval process exit bridge test",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="alice",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"

    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    assert [item["approval_id"] for item in listed.json()["approvals"]] == [approval.approval_id]

    assert record.proc is not None
    record.proc.returncode = 1

    # The reaper settles the run and the registry closes the ask it left.
    deadline = time.monotonic() + 10
    stored = _run(store.get(approval.approval_id))
    while stored is not None and stored.state == "pending_user" and time.monotonic() < deadline:
      time.sleep(0.01)
      stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert (stored.state, stored.decision_reason) == ("denied", RUN_ENDED_REASON)

    after_process_exit = client.get("/api/control/approvals", headers=_headers(control))
    assert after_process_exit.status_code == 200, after_process_exit.text
    assert after_process_exit.json()["approvals"] == []

    response = client.post(
      f"/api/control/runs/{run_id}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True, "allow_tool_type": False, "reason": "process already exited"},
    )

    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["outcome"] == "conflict"
    assert answer["state_unchanged"] is True
    assert (answer["approval"]["state"], answer["approval"]["decision_reason"]) == (
      "denied", RUN_ENDED_REASON,
    )
    assert policy.resolved == []


def test_cancel_closes_an_ask_the_runs_events_do_not_name(
  monkeypatch,
  tmp_path,
) -> None:
  """The cancel route finds asks from the run's events, for their nonces. A row
  no event names is outside both of its denial passes; the run's settlement
  reads the store and closes it."""
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "an ask written before its event",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app,
      store=store,
      run_id=run_id,
      user_id="alice",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    # The row was written; its request event never reached the run's log.
    record.event_lines[:] = [
      event for event in record.event_lines
      if event.get("approval_id") != approval.approval_id
    ]

    cancelled = client.delete(f"/api/control/runs/{run_id}", headers=_headers(control))

    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["state"] == "cancelled"
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert (stored.state, stored.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert _vote_count(store, approval.approval_id) == 0


def test_role_class_precheck_blocks_approval_but_allows_denial_for_invite(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path, policy=_NoopPolicy(owner_only_classes={"external_write"}))
  with TestClient(app) as client:
    control = _with_role(app, _control_session(client, "alice"), "invite")
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(app=app, store=store, chat_payload=chat, user_id="alice")

    blocked = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True},
    )
    assert blocked.status_code == 403, blocked.text
    after_block = _run(store.get(approval.approval_id))
    assert after_block is not None
    assert after_block.state == "pending_user"
    assert policy.authorization_checks == [("invite", "external_write")]
    assert queue.empty()

    denied = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": False, "reason": "cancel"},
    )
    assert denied.status_code == 200, denied.text
    assert denied.json()["approval"]["state"] == "denied"
    assert queue.get_nowait() == {
      "approved": False,
      "allow_tool_type": False,
      "approval_id": approval.approval_id,
    }
    assert policy.authorization_checks == [("invite", "external_write")]


def test_control_approval_wrong_run_and_cross_user_are_404(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    alice_control = _control_session(client, "alice")
    bob_chat = _chat_session(client, "bob")
    bob_approval, _queue = _install_pending_approval(app=app, store=store, chat_payload=bob_chat, user_id="bob")

    wrong_run = client.post(
      f"/api/control/runs/not-a-run/approvals/{bob_approval.approval_id}",
      headers=_headers(alice_control),
      json={"approved": True},
    )
    cross_user = client.post(
      f"/api/control/runs/{bob_chat['session_id']}/approvals/{bob_approval.approval_id}",
      headers=_headers(alice_control),
      json={"approved": True},
    )

    assert wrong_run.status_code == 404
    assert cross_user.status_code == 404


@pytest.mark.parametrize("human_channel", ["web", "cli"])
def test_human_control_lists_and_decides_excel_ask_across_channels(tmp_path, human_channel) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    web_control = _control_session(client, "alice", channel=human_channel)
    excel_chat = _chat_session(client, "alice", channel="excel")
    _session(app, excel_chat).channel = "excel"
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=excel_chat,
      user_id="alice",
      channel="excel",
    )

    listed = client.get("/api/control/approvals", headers=_headers(web_control))
    assert listed.status_code == 200, listed.text
    assert [item["approval_id"] for item in listed.json()["approvals"]] == [approval.approval_id]

    response = client.post(
      f"/api/control/runs/{excel_chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(web_control),
      json={"approved": True},
    )

    assert response.status_code == 200, response.text
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "approved"
    assert stored.decider_caller_kind == "human"
    assert decided_by_person(stored)
    with store._connection() as conn:
      assert tuple(conn.execute(
        "SELECT caller_kind FROM approval_votes WHERE approval_id = ?", (approval.approval_id,),
      ).fetchone()) == ("human",)
    assert queue.get_nowait()["approved"] is True


def test_delegated_chat_approval_visible_and_resolvable_cross_channel(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    web_control = _control_session(client, "alice", channel="web")
    excel_chat = _chat_session(client, "alice", channel="excel")
    _set_session_channel(app, web_control["session_id"], "web")
    _set_session_channel(app, excel_chat["session_id"], "excel")
    delegation_id = f"deleg-{uuid.uuid4().hex}"
    grant = _create_delegation_grant(
      store,
      delegation_id=delegation_id,
      delegator_user_id="alice",
      excel_session_id=excel_chat["session_id"],
    )
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=excel_chat,
      user_id="alice",
      delegation_id=grant.delegation_id,
      channel="excel",
    )

    listed = client.get("/api/control/approvals", headers=_headers(web_control))
    assert listed.status_code == 200, listed.text
    approvals = listed.json()["approvals"]
    assert [item["approval_id"] for item in approvals] == [approval.approval_id]
    assert approvals[0]["delegation_id"] == delegation_id
    assert approvals[0]["channel"] == "excel"

    response = client.post(
      f"/api/control/runs/{excel_chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(web_control),
      json={"approved": True, "allow_tool_type": False, "reason": "delegated review"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["approval"]["state"] == "approved"
    assert response.json()["approval"]["decider_id"] == "alice"
    assert policy.resolved == [approval.approval_id]
    assert queue.get_nowait() == {
      "approved": True,
      "allow_tool_type": False,
      "approval_id": approval.approval_id,
    }


def test_agent_caller_lists_a_delegated_cross_channel_ask(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    web_control = _control_session(client, "alice", channel="web")
    excel_chat = _chat_session(client, "alice", channel="excel")
    _set_session_channel(app, web_control["session_id"], "web")
    _set_session_channel(app, excel_chat["session_id"], "excel")
    _session(app, web_control).caller_kind = "agent"
    delegation_id = f"deleg-{uuid.uuid4().hex}"
    grant = _create_delegation_grant(
      store,
      delegation_id=delegation_id,
      delegator_user_id="alice",
      excel_session_id=excel_chat["session_id"],
    )
    approval, _queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=excel_chat,
      user_id="alice",
      delegation_id=grant.delegation_id,
      channel="excel",
    )

    listed = client.get("/api/control/approvals", headers=_headers(web_control))

    assert listed.status_code == 200, listed.text
    approvals = listed.json()["approvals"]
    assert [item["approval_id"] for item in approvals] == [approval.approval_id]
    assert approvals[0]["delegation_id"] == delegation_id


def test_chat_tool_approval_endpoint_records_ordinary_user_denial(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(app=app, store=store, chat_payload=chat, user_id="alice")
    session = _session(app, chat)
    pending = next(iter(session.pending_tools.values()))

    response = client.post(
      "/api/chat/tool-approval",
      headers=_headers(chat),
      json={
        "tool_call_id": approval.tool_call_id,
        "nonce": pending["nonce"],
        "approved": False,
        "allow_tool_type": True,
      },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["approval"]["state"] == "denied"
    assert payload["approval"]["decision_reason"] is None
    assert policy.resolved == [approval.approval_id]
    assert queue.get_nowait() == {
      "approved": False,
      "allow_tool_type": False,
      "approval_id": approval.approval_id,
    }
    assert pending["allow_tool_type"] is False
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "denied"
    assert stored.decision_reason is None


def test_delegated_chat_approval_hidden_from_non_delegator_cross_channel(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    bob_control = _control_session(client, "bob", channel="web")
    excel_chat = _chat_session(client, "alice", channel="excel")
    delegation_id = f"deleg-{uuid.uuid4().hex}"
    grant = _create_delegation_grant(
      store,
      delegation_id=delegation_id,
      delegator_user_id="alice",
      excel_session_id=excel_chat["session_id"],
    )
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=excel_chat,
      user_id="alice",
      delegation_id=grant.delegation_id,
      channel="excel",
    )

    listed = client.get("/api/control/approvals", headers=_headers(bob_control))
    assert listed.status_code == 200, listed.text
    assert listed.json()["approvals"] == []

    response = client.post(
      f"/api/control/runs/{excel_chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(bob_control),
      json={"approved": True, "reason": "not mine"},
    )

    assert response.status_code == 404, response.text
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "pending_user"
    assert queue.empty()


def test_agent_cross_channel_listing_still_requires_matching_delegator(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    alice_control = _control_session(client, "alice", channel="web")
    excel_chat = _chat_session(client, "alice", channel="excel")
    _set_session_channel(app, alice_control["session_id"], "web")
    _session(app, alice_control).caller_kind = "agent"
    _set_session_channel(app, excel_chat["session_id"], "excel")
    delegation_id = f"deleg-{uuid.uuid4().hex}"
    grant = _create_delegation_grant(
      store,
      delegation_id=delegation_id,
      delegator_user_id="carol",
      excel_session_id=excel_chat["session_id"],
    )
    approval, queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=excel_chat,
      user_id="alice",
      delegation_id=grant.delegation_id,
      channel="excel",
    )

    listed = client.get("/api/control/approvals", headers=_headers(alice_control))
    assert listed.status_code == 200, listed.text
    assert listed.json()["approvals"] == []

    response = client.post(
      f"/api/control/runs/{excel_chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(alice_control),
      json={"approved": True, "reason": "wrong delegator"},
    )
    assert response.status_code == 403, response.text
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert stored.state == "pending_user"
    assert queue.empty()


def test_terminal_replay_is_read_only_and_expired_approval_stays_expired(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    chat = _chat_session(client, "alice")
    terminal, _terminal_queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="alice",
      state="approved",
    )
    expired, _expired_queue = _install_pending_approval(
      app=app,
      store=store,
      chat_payload=chat,
      user_id="alice",
      state="expired",
    )

    terminal_response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{terminal.approval_id}",
      headers=_headers(control),
      json={"approved": True},
    )
    expired_response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{expired.approval_id}",
      headers=_headers(control),
      json={"approved": True},
    )

    assert terminal_response.status_code == 200
    assert terminal_response.json()["outcome"] == "already_decided"
    assert terminal_response.json()["state_unchanged"] is True
    assert expired_response.status_code == 410

    terminal_retry = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{terminal.approval_id}/notifications/retry",
      headers=_headers(control),
    )
    expired_retry = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{expired.approval_id}/notifications/retry",
      headers=_headers(control),
    )

    assert terminal_retry.status_code == 409
    assert terminal_retry.json()["error"] == "Approval request already resolved"
    assert expired_retry.status_code == 409
    assert expired_retry.json()["error"] == "Approval request already resolved"


def test_chat_tool_approval_endpoint_uses_shared_helper(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(app=app, store=store, chat_payload=chat, user_id="alice")
    session = _session(app, chat)
    pending = next(iter(session.pending_tools.values()))

    response = client.post(
      "/api/chat/tool-approval",
      headers=_headers(chat),
      json={
        "tool_call_id": approval.tool_call_id,
        "nonce": pending["nonce"],
        "approved": True,
        "allow_tool_type": False,
      },
    )
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["state"] == "approved"
    assert policy.resolved == [approval.approval_id]
    assert queue.get_nowait() == {
      "approved": True,
      "allow_tool_type": False,
      "approval_id": approval.approval_id,
    }


def test_control_captured_approval_votes_after_cache_clear_and_stale_address(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice-control-alias")
    chat = _chat_session(client, "alice-chat-alias")
    for payload in (control, chat):
      owner_session = _session(app, payload)
      owner_session.owner_user_id = "101"
      owner_session.risk_user_id = 101
    control = _with_role(app, control, "owner")
    approval, nonce = _install_captured_approval(
      store=store,
      chat_payload=chat,
      user_id="101",
    )
    session = _session(app, chat)
    session.pending_tools[approval.approval_id] = {
      "approval_id": approval.approval_id,
      "tool_call_id": approval.tool_call_id,
      "nonce": nonce,
      "status": "approval_pending",
    }
    session.approval_queues[approval.approval_id] = asyncio.Queue(maxsize=1)
    session.pending_tools.clear()
    session.approval_queues.clear()

    response = client.post(
      f"/api/control/runs/stale-receiving-address/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True, "reason": "current owner decision"},
    )
    assert response.status_code == 200, response.text
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert (stored.state, stored.decider_id, stored.decider_role, stored.decision_reason) == (
      "approved", "101", "owner", "current owner decision",
    )
    assert response.json()["continuation"] == {
      "available": False,
      "unavailable_owner": "root_continue_hook",
      "job_id": f"child-{approval.approval_id}",
      "executable_binding_state": "captured",
    }
    for private_value in ("private-original-operand", "private-original-generation", nonce):
      assert private_value not in response.text
    assert session.pending_tools == {}
    assert session.approval_queues == {}

    replay = client.post(
      f"/api/control/runs/another-address/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": False, "reason": "cannot replace durable decision"},
    )
    assert replay.status_code == 200, replay.text
    assert replay.json()["outcome"] == "conflict"
    assert replay.json()["requested_act"] == "deny"
    assert _run(store.get(approval.approval_id)) == stored
    assert policy.resolved == [approval.approval_id]


def test_control_lists_parked_approval_without_live_session_entry(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _with_role(app, _chat_session(client, "alice"), "owner")
    control = _with_role(app, _control_session(client, "alice"), "owner")
    web_control = _control_session(client, "alice", channel="web")
    bob_control = _control_session(client, "bob")
    approval, nonce = _install_captured_approval(
      store=store,
      chat_payload=chat,
      user_id="alice",
    )
    session = _session(app, chat)
    assert approval.approval_id not in session.pending_tools

    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    approvals = listed.json()["approvals"]
    assert [item["approval_id"] for item in approvals] == [approval.approval_id]
    assert approvals[0]["state"] == "pending_user"
    assert approvals[0]["tool_call_id"] == approval.tool_call_id
    assert "nonce" not in approvals[0]
    for private_value in ("private-original-operand", "private-original-generation", nonce):
      assert private_value not in listed.text

    session.pending_tools[approval.approval_id] = {
      "approval_id": approval.approval_id,
      "tool_call_id": approval.tool_call_id,
      "nonce": nonce,
      "status": "approval_pending",
    }
    live_and_parked = client.get("/api/control/approvals", headers=_headers(control))
    assert [item["approval_id"] for item in live_and_parked.json()["approvals"]] == [
      approval.approval_id
    ]
    session.pending_tools.clear()

    for outsider in (bob_control,):
      hidden = client.get("/api/control/approvals", headers=_headers(outsider))
      assert hidden.status_code == 200, hidden.text
      assert hidden.json()["approvals"] == []
    assert [item["approval_id"] for item in client.get(
      "/api/control/approvals", headers=_headers(web_control),
    ).json()["approvals"]] == [approval.approval_id]

    decided = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(web_control),
      json={"approved": True, "reason": "found it parked"},
    )
    assert decided.status_code == 200, decided.text
    assert policy.resolved == [approval.approval_id]
    after_decision = client.get("/api/control/approvals", headers=_headers(control))
    assert after_decision.status_code == 200, after_decision.text
    assert after_decision.json()["approvals"] == []


def test_captured_approval_keeps_auth_tenant_and_current_role_policy(tmp_path) -> None:
  app, store, policy, _writer = _make_app(
    tmp_path,
    policy=_NoopPolicy(owner_only_classes={"external_write"}),
  )
  with TestClient(app) as client:
    old_chat = _with_role(app, _chat_session(client, "alice"), "owner")
    current_chat = _with_role(app, _chat_session(client, "alice"), "invite")
    bob_chat = _chat_session(client, "bob")
    web_control = _with_role(app, _control_session(client, "alice", channel="web"), "invite")
    approval, nonce = _install_captured_approval(
      store=store,
      chat_payload=old_chat,
      user_id="alice",
    )
    continuations: list[Any] = []

    async def unexpected_continuation(request):
      continuations.append(request)
      raise AssertionError("An unauthorized vote must not reach continuation")

    app.state.root_continue_hook = unexpected_continuation
    payload = {
      "tool_call_id": approval.tool_call_id,
      "nonce": nonce,
      "approved": True,
      "role": "owner",
      "user_id": "alice",
    }
    unauthenticated = client.post("/api/chat/tool-approval", json=payload)
    assert unauthenticated.status_code == 401
    cross_tenant = client.post(
      "/api/chat/tool-approval",
      headers=_headers(bob_chat),
      json=payload,
    )
    assert cross_tenant.status_code == 404
    assert approval.approval_id not in cross_tenant.text
    assert nonce not in cross_tenant.text
    channel_denied = client.post(
      f"/api/control/runs/old-address/approvals/{approval.approval_id}",
      headers=_headers(web_control),
      json={"approved": True},
    )
    assert channel_denied.status_code == 403
    wrong_nonce = client.post(
      "/api/chat/tool-approval",
      headers=_headers(current_chat),
      json={**payload, "nonce": "not-the-original-nonce"},
    )
    assert wrong_nonce.status_code == 404
    role_denied = client.post(
      "/api/chat/tool-approval",
      headers=_headers(current_chat),
      json=payload,
    )
    for private_value in ("private-original-operand", "private-original-generation", nonce):
      assert private_value not in role_denied.text
    pending = _run(store.get(approval.approval_id))
    assert pending == approval
    assert policy.resolved == []
    assert continuations == []
    binding, canonical = _run(store._read_executable_binding_for_executor(approval_id=approval.approval_id, job_id=f"child-{approval.approval_id}",
    tool_call_id=approval.tool_call_id,
    nonce=nonce,
    tenant_storage_id="alice",))
    assert canonical == approval
    assert _run(store._read_completed_executable_result_for_executor(binding=binding)) is None


def test_current_invite_control_can_deny_captured_approval_without_executing_it(tmp_path) -> None:
  app, store, policy, _writer = _make_app(
    tmp_path,
    policy=_NoopPolicy(owner_only_classes={"external_write"}),
  )
  with TestClient(app) as client:
    chat = _with_role(app, _chat_session(client, "alice"), "owner")
    control = _with_role(app, _control_session(client, "alice"), "invite")
    approval, nonce = _install_captured_approval(
      store=store,
      chat_payload=chat,
      user_id="alice",
    )
    denied = client.post(
      f"/api/control/runs/stale-address/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": False},
    )
    assert denied.status_code == 200, denied.text
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert (stored.state, stored.decider_id, stored.decider_role) == ("denied", "alice", "invite")
    assert policy.resolved == [approval.approval_id]
    binding, canonical = _run(store._read_executable_binding_for_executor(approval_id=approval.approval_id, job_id=f"child-{approval.approval_id}",
    tool_call_id=approval.tool_call_id,
    nonce=nonce,
    tenant_storage_id="alice",))
    assert canonical == stored
    assert _run(store._read_completed_executable_result_for_executor(binding=binding)) is None


def test_linked_live_sdk_approval_uses_original_queue_once_without_native_restore(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice",
    )
    _link_sdk_root_approval(store, approval)
    response = client.post(
      f"/api/control/runs/stale-address/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True},
    )
    assert response.status_code == 200, response.text
    assert "continuation" not in response.json()
    assert queue.get_nowait() == {
      "approved": True,
      "allow_tool_type": False,
      "approval_id": approval.approval_id,
    }
    replay = client.post(
      f"/api/control/runs/stale-address/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": False},
    )
    assert replay.status_code == 200, replay.text
    assert replay.json()["outcome"] == "conflict"
    assert replay.json()["requested_act"] == "deny"
    assert queue.empty()
    assert policy.resolved == [approval.approval_id]
    locator = _run(store.locate_request(
      approval_id=approval.approval_id, tenant_storage_id="alice",
    ))
    assert locator is not None
    assert locator.executable_binding_state == "not_restorable"


@pytest.mark.parametrize("settled_approved", [True, False])
@pytest.mark.parametrize("requested_approved", [True, False])
@pytest.mark.parametrize("clear_pending", [True, False])
def test_control_terminal_approval_replay_reports_owner_fact_without_mutation(
  tmp_path, settled_approved, requested_approved, clear_pending,
) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice",
    )
    _link_sdk_root_approval(store, approval)
    path = f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}"
    settled = client.post(path, headers=_headers(control), json={"approved": settled_approved})
    assert settled.status_code == 200, settled.text
    assert queue.get_nowait()["approved"] is settled_approved
    stored = _run(store.get(approval.approval_id))
    if clear_pending:
      session = _session(app, chat)
      session.pending_tools.clear()
      session.approval_queues.clear()

    continuations: list[RootContinueRequest | ChildContinueRequest] = []
    if requested_approved != settled_approved:
      async def unexpected_continuation(request: RootContinueRequest | ChildContinueRequest) -> None:
        continuations.append(request)
        raise AssertionError("A conflicting replay must not reach continuation")

      app.state.root_continue_hook = unexpected_continuation
      app.state.child_continue_hook = unexpected_continuation

    replay = client.post(
      path, headers=_headers(control),
      json={"approved": requested_approved, "reason": "must not overwrite the first vote"},
    )
    assert replay.status_code == 200, replay.text
    result = replay.json()
    assert result["outcome"] == (
      "already_decided" if requested_approved == settled_approved else "conflict"
    )
    assert result["requested_act"] == ("approve" if requested_approved else "deny")
    assert result["state_unchanged"] is True
    assert result["approval"] == settled.json()["approval"]
    assert result["next_call"] == {
      "method": "GET", "path": f"/api/control/approvals/{approval.approval_id}",
    }
    if requested_approved != settled_approved:
      assert continuations == []
      assert "continuation" not in result
    assert _run(store.get(approval.approval_id)) == stored
    assert policy.resolved == [approval.approval_id]
    assert queue.empty()


@pytest.mark.parametrize("winner_approved", [True, False])
@pytest.mark.parametrize("requested_approved", [True, False])
def test_concurrent_vote_loser_uses_terminal_replay_owner(
  tmp_path, monkeypatch, winner_approved, requested_approved,
) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice",
    )
    original_record_vote_typed = store.record_vote_typed
    winners = []

    async def record_after_winner(approval_id, vote, **kwargs):
      winner = await original_record_vote_typed(
        approval_id,
        ApprovalVote(
          vote_id="winning-vote", approval_id=approval_id, decider_id="first-decider",
          decider_role="owner", decision="approved" if winner_approved else "denied",
          decision_reason="first vote wins",
          decided_at=datetime.fromisoformat("2026-10-30T00:00:00+00:00"),
        ),
      )
      winners.append(winner.request)
      return await original_record_vote_typed(approval_id, vote, **kwargs)

    monkeypatch.setattr(store, "record_vote_typed", record_after_winner)
    result = _run(_record_vote_and_unblock(
      target_session=_session(app, chat), pending_entry=None,
      tool_call_id=approval.tool_call_id, nonce=None,
      decider_id="later-decider", decider_role="owner",
      caller_kind="human", decider_signed_in=False,
      approved=requested_approved, allow_tool_type=False, reason="later vote",
      app_state=app.state, durable_request=approval,
    ))
    assert result["outcome"] == (
      "already_decided" if requested_approved == winner_approved else "conflict"
    )
    assert result["state_unchanged"] is True
    assert result["approval"]["decider_id"] == "first-decider"
    assert _run(store.get(approval.approval_id)) == winners[0]
    assert policy.resolved == []
    assert queue.empty()


def test_terminal_replay_retains_pending_card_nonce_boundary(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", state="denied",
    )
    session = _session(app, chat)
    with pytest.raises(ApprovalActionError) as error:
      _run(_record_vote_and_unblock(
        target_session=session, pending_entry=session.pending_tools[approval.approval_id],
        tool_call_id=approval.tool_call_id, nonce="wrong-card",
        decider_id="alice", decider_role="owner", approved=False,
        caller_kind="human", decider_signed_in=False,
        allow_tool_type=False, reason=None, app_state=app.state,
      ))
    assert error.value.status_code == 409
    assert error.value.payload["error"] == "Nonce mismatch"
    assert _run(store.get(approval.approval_id)) == approval
    assert queue.empty()


def test_ended_sdk_approval_accepts_durable_vote_without_fabricating_native_call(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice")
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice",
    )
    _link_sdk_root_approval(store, approval)
    session = _session(app, chat)
    session.pending_tools.clear()
    session.approval_queues.clear()
    response = client.post(
      f"/api/control/runs/no-longer-live/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True},
    )
    assert response.status_code == 200, response.text
    stored = _run(store.get(approval.approval_id))
    assert stored is not None and stored.state == "approved"
    assert response.json()["continuation"] == {
      "available": False,
      "unavailable_owner": "root_continue_hook",
      "job_id": chat["session_id"],
      "executable_binding_state": "not_restorable",
    }
    assert queue.empty()
    assert policy.resolved == [approval.approval_id]
    locator = _run(store.locate_request(
      approval_id=approval.approval_id, tenant_storage_id="alice",
    ))
    assert locator is not None
    assert locator.job_id == chat["session_id"]
    assert locator.executable_binding_state == "not_restorable"


def test_child_hook_consumes_committed_vote_and_reports_failure_without_retry(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  child_requests: list[ChildContinueRequest] = []
  failed_approval_ids: set[str] = set()

  async def classify_root(request: RootContinueRequest) -> RootContinueOutcome:
    root = await store._locate_root_turn_for_approval(
      approval_id=request.approval_id,
      tenant_storage_id=request.tenant_storage_id,
    )
    assert root is None
    return RootContinueOutcome(status="not_root")

  async def consume_child_vote(request: ChildContinueRequest) -> ChildContinueOutcome:
    located = await store._locate_request_for_decision(
      approval_id=request.approval_id,
      tenant_storage_id=request.tenant_storage_id,
    )
    assert located is not None
    decision, locator, _nonce = located
    # The real durable decision must be visible to the installed consumer,
    # not merely queued or projected as an approved HTTP response.
    assert decision.state == "approved"
    assert decision.decider_id == request.tenant_storage_id
    assert decision.decided_at is not None
    child_requests.append(request)
    if request.approval_id in failed_approval_ids:
      raise RuntimeError("private-child-adapter-fault")
    # This fixture has no restored runtime: do not claim an execution effect.
    return ChildContinueOutcome(
      status="not_restorable",
      job_id=locator.job_id,
      tool_call_id=locator.tool_call_id,
    )

  with TestClient(app) as client:
    app.state.root_continue_hook = classify_root
    app.state.child_continue_hook = consume_child_vote
    control = _with_role(app, _control_session(client, "alice"), "owner")
    chat = _chat_session(client, "alice")
    approvals: list[ApprovalRequest] = []
    for fail_delivery in (False, True):
      approval, _nonce = _install_captured_approval(
        store=store,
        chat_payload=chat,
        user_id="alice",
      )
      approvals.append(approval)
      if fail_delivery:
        failed_approval_ids.add(approval.approval_id)
      response = client.post(
        f"/api/control/runs/not-the-owning-address/approvals/{approval.approval_id}",
        headers=_headers(control),
        json={
          "approved": True,
          "tenant_storage_id": "bob",
          "parked_task_id": "invented-task",
        },
      )
      assert response.status_code == 200, response.text
      stored = _run(store.get(approval.approval_id))
      assert stored is not None and stored.state == "approved"
      if fail_delivery:
        assert response.json()["continuation"] == {
          "status": "outcome_unknown",
          "failed_owner": "child_continue_hook",
          "job_id": f"child-{approval.approval_id}",
        }
        assert "private-child-adapter-fault" not in response.text
      else:
        assert response.json()["continuation"] == {
          "status": "not_restorable",
          "job_id": f"child-{approval.approval_id}",
          "tool_call_id": approval.tool_call_id,
        }
    assert child_requests == [
      ChildContinueRequest(approval.approval_id, "alice")
      for approval in approvals
    ]
    assert policy.resolved == [approval.approval_id for approval in approvals]


def test_child_vote_response_carries_the_outcome_detail_beside_the_status(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  reason = (
    "Run bg_662 cannot continue its approved call: its park predates the "
    "approval-settings pin, so no launch policy was recorded. Re-run it from the start."
  )

  async def classify_root(request: RootContinueRequest) -> RootContinueOutcome:
    _ = request
    return RootContinueOutcome(status="not_root")

  async def refuse_child(request: ChildContinueRequest) -> ChildContinueOutcome:
    located = await store._locate_request_for_decision(
      approval_id=request.approval_id,
      tenant_storage_id=request.tenant_storage_id,
    )
    assert located is not None
    _decision, locator, _nonce = located
    return ChildContinueOutcome(
      "not_restorable", locator.job_id, locator.tool_call_id, detail=reason,
    )

  with TestClient(app) as client:
    app.state.root_continue_hook = classify_root
    app.state.child_continue_hook = refuse_child
    control = _with_role(app, _control_session(client, "alice"), "owner")
    chat = _chat_session(client, "alice")
    approval, _nonce = _install_captured_approval(
      store=store, chat_payload=chat, user_id="alice",
    )
    response = client.post(
      f"/api/control/runs/not-the-owning-address/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True},
    )

    assert response.status_code == 200, response.text
    assert response.json()["continuation"] == {
      "status": "not_restorable",
      "job_id": f"child-{approval.approval_id}",
      "tool_call_id": approval.tool_call_id,
      "detail": reason,
    }


def test_unrestricted_autonomous_launch_row_is_listed_and_votable_from_web(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import approval_request_projection
  from agent_gateway.control_plane.autonomous_approval_delivery import (
    create_delegated_autonomous_approval,
  )

  async def fake_exec(*args, **kwargs):
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice", channel="web")
    registry = app.state.subprocess_registry
    assert client.portal is not None
    started = client.portal.call(lambda: _start_launching_under(
      registry, role="owner", profile="analyst", mode="task", task="unrestricted approval",
      user_id="alice", user_email="alice@example.test", channel=None,
    ))
    record = registry._find_by_control_run_id(started["run_id"])
    assert record is not None
    assert record.channel is None
    request = _approval_record(
      chat_payload={"session_id": record.session_id},
      tool_call_id="unrestricted-tool-call",
      approval_id="unrestricted-approval",
      user_id="alice",
      channel="child-projection-is-not-authority",
      # A delegated ask of a tool that carries no trade record: the channel is the subject.
      tool_name="native_write",
    )
    nonce = "unrestricted-original-nonce"
    event = {
      "type": "tool_approval_request",
      "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id,
      "nonce": nonce,
      "tool_name": request.tool_name,
      "tool_input": dict(request.tool_args_redacted),
      "durable_request": approval_request_projection(request),
    }
    stored = client.portal.call(lambda: create_delegated_autonomous_approval(
      store=store, policy=policy, record=record, event=event,
    ))
    assert stored.channel == "cli"
    assert record.channel is None
    record.event_lines.append(event)
    record.state = "approval_pending"
    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    assert [row["approval_id"] for row in listed.json()["approvals"]] == [
      request.approval_id,
    ]
    response = client.post(
      f"/api/control/runs/{record.control_run_id}/approvals/{request.approval_id}",
      headers=_headers(control),
      json={"approved": True, "reason": "authorized web vote"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["state"] == "approved"
    assert response.json()["approval"]["channel"] == "cli"
    assert record.channel is None
    delivery = _run(store.get_autonomous_approval_delivery(
      request.approval_id, tool_call_id=request.tool_call_id, nonce=nonce,
    ))
    assert delivery is not None
    assert delivery["approved"] is True


def test_root_continuation_caller_abort_returns_typed_cancellation(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _with_role(app, _control_session(client, "alice"), "owner")
    approval, _nonce = _install_captured_approval(
      store=store,
      chat_payload=chat,
      user_id="alice",
      job_id=chat["session_id"],
    )
    session = _session(app, chat)
    session.owner_user_id = "alice"
    _link_sdk_root_approval(store, approval)

    async def cancel_connected_approval(request: RootContinueRequest) -> RootContinueOutcome:
      task = asyncio.current_task()
      assert task is not None
      task.cancel("caller_aborted")
      await asyncio.sleep(0)
      raise AssertionError("task.cancel did not interrupt the continuation")

    app.state.root_continue_hook = cancel_connected_approval
    response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(chat),
      json={"approved": True, "reason": "caller abort witness"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["continuation"] == {
      "status": "cancelled",
      "reason": "caller_aborted",
    }


def test_unrestricted_autonomous_launch_with_delegated_ask_cancels_and_reconciles(
  monkeypatch,
  tmp_path,
) -> None:
  """Audit 464affedf69c P1: an autonomous run started with ``channel=None`` writes
  its delegated ask under the child's concrete channel (``cli``); ``DELETE /api/control/runs/{id}``
  and startup reconciliation compare against the same channel fact (`autonomous_approval_channel`)
  so the ask is denied ``run_cancelled`` and the run ends cancelled."""
  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import approval_request_projection
  from agent_gateway.control_plane.autonomous_approval_delivery import (
    create_delegated_autonomous_approval,
  )

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice", channel="web")
    registry = app.state.subprocess_registry
    assert client.portal is not None
    started = client.portal.call(lambda: _start_launching_under(
      registry, role="owner", profile="analyst", mode="task", task="unrestricted cancel",
      user_id="alice", user_email="alice@example.test", channel=None,
    ))
    record = registry._find_by_control_run_id(started["run_id"])
    assert record is not None and record.channel is None
    request = _approval_record(
      chat_payload={"session_id": record.session_id},
      tool_call_id="unrestricted-cancel-call",
      approval_id="unrestricted-cancel-approval",
      user_id="alice",
      channel="child-projection",
      # A delegated ask of a tool that carries no trade record: the channel is the subject.
      tool_name="native_write",
    )
    nonce = "unrestricted-cancel-nonce"
    event = {
      "type": "tool_approval_request",
      "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id,
      "nonce": nonce,
      "tool_name": request.tool_name,
      "tool_input": dict(request.tool_args_redacted),
      "durable_request": approval_request_projection(request),
    }
    stored = client.portal.call(lambda: create_delegated_autonomous_approval(
      store=store, policy=policy, record=record, event=event,
    ))
    assert stored.channel == "cli"
    record.event_lines.append(event)
    record.state = "approval_pending"

    cancelled = client.delete(
      f"/api/control/runs/{record.control_run_id}",
      headers=_headers(control),
    )
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["state"] == "cancelled"
    after = _run(store.get(request.approval_id))
    assert after is not None
    assert (after.state, after.decision_reason) == ("denied", RUN_CANCELLED_REASON)

    # Restart reconciliation over a parked channel=None run whose ask was denied
    # RUN_CANCELLED_REASON before registry.cancel wrote the terminal manifest.
    record.state = "awaiting_approval"
    record.cancellation_requested = False
    record.completed_at = None
    record.approval_continuation = {
      "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id,
      "nonce": nonce,
      "job_id": record.task_id,
    }
    assert registry._write_task_manifest(record, checked=True)
    restarted = autonomous_runner.AutonomousRegistry(
      api_dir=registry._api_dir,
      log_dir=registry._log_dir,
      approval_store=store,
    )
    rehydrated = restarted._find_by_control_run_id(record.control_run_id)
    assert rehydrated is not None
    assert rehydrated.channel is None
    assert rehydrated.state == "killed"
    assert rehydrated.cancellation_requested is True


def test_autonomous_cancel_still_terminates_run_when_approval_close_raises(
  monkeypatch,
  tmp_path,
) -> None:
  """CANCEL-STOPS-THE-RUN-FIRST-2026-11-11: ``DELETE /api/control/runs/{id}``
  stops the run first; a failure closing the pending ask in the store does not
  skip ``registry.cancel`` or fail the cancel, and is reported in
  ``pending_approvals_close``."""
  from agent_gateway import autonomous_runner

  async def fake_exec(*args, **kwargs):
    _ = args
    return _FakeAutonomousProcess(os.dup(kwargs["pass_fds"][0]))

  _patch_fake_autonomous_spawn(monkeypatch, autonomous_runner, fake_exec)
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", HMAC_KEY)
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice", channel="web")
    start = client.post(
      "/api/control/runs",
      headers=_headers(control),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "approval close raises after run cancel",
        "channel": "web",
      },
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    approval = _install_autonomous_pending_approval(
      app=app, store=store, run_id=run_id, user_id="alice", channel="web",
    )
    record = app.state.subprocess_registry._find_by_control_run_id(run_id)
    assert record is not None
    record.state = "approval_pending"

    async def broken_terminalize(*_args: Any, **_kwargs: Any) -> Any:
      raise RuntimeError("Approval store write failed")

    monkeypatch.setattr(store, "cancel_undecided", broken_terminalize)
    cancelled = client.delete(f"/api/control/runs/{run_id}", headers=_headers(control))
    assert cancelled.status_code == 200, cancelled.text
    body = cancelled.json()
    assert body["state"] == "cancelled"
    assert body["pending_approvals_close"]["status"] == "not_yet_closed"
    assert "Approval store write failed" in body["pending_approvals_close"]["reason"]
    assert record.proc is not None and record.proc.returncode is not None
    after = _run(store.get(approval.approval_id))
    assert after is not None and after.state == "pending_user"

# ---------------------------------------------------------------------------
# a decision is a human caller's: both approval doors
# ---------------------------------------------------------------------------


def _decide_at_chat_door(client: TestClient, bearer: str, approval, nonce: str, *, approved: bool):
  return client.post(
    "/api/chat/tool-approval",
    headers={"Authorization": f"Bearer {bearer}"},
    json={"tool_call_id": approval.tool_call_id, "nonce": nonce, "approved": approved},
  )


def _undecided(store: SQLiteApprovalStore, approval, queue, policy) -> bool:
  after = _run(store.get(approval.approval_id))
  return after is not None and after.state == "pending_user" and queue.empty() and policy.resolved == []


def test_chat_door_refuses_the_tool_callback_bearer_and_takes_the_persons_own(tmp_path) -> None:
  # The dispatcher hands an MCP server this delegated bearer for the person's session.
  # At the approval door it is an agent's: it records no vote, yes or no.
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    approval, queue = _install_pending_approval(app=app, store=store, chat_payload=chat, user_id="alice")
    session = _session(app, chat)
    nonce = next(iter(session.pending_tools.values()))["nonce"]
    callback_bearer = asyncio.run(app.state.auth.issue_tool_callback_token(session, turn_id="turn-1"))

    for approved in (True, False):
      refused = _decide_at_chat_door(client, callback_bearer, approval, nonce, approved=approved)
      assert refused.status_code == 403, refused.text
      assert refused.json()["code"] == "approval_requires_human_caller"
    assert _undecided(store, approval, queue, policy)

    decided = _decide_at_chat_door(client, chat["session_token"], approval, nonce, approved=True)
    assert decided.status_code == 200, decided.text
    assert decided.json()["approval"]["state"] == "approved"
    assert decided.json()["approval"]["decider_caller_kind"] == "human"


def test_a_session_on_the_agent_client_channel_decides_nothing_at_either_door(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice", channel="mcp")
    control = _with_role(app, _control_session(client, "alice", channel="mcp"), "owner")
    approval, queue = _install_pending_approval(app=app, store=store, chat_payload=chat, user_id="alice")
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]

    at_chat = _decide_at_chat_door(client, chat["session_token"], approval, nonce, approved=True)
    at_control = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": False},
    )

    for refused in (at_chat, at_control):
      assert refused.status_code == 403, refused.text
      assert refused.json()["code"] == "approval_requires_human_caller"
    assert _undecided(store, approval, queue, policy)


def test_a_runs_own_session_decides_nothing_on_a_persons_channel(tmp_path) -> None:
  # A dispatched run's session and a detached child's are minted `agent` whatever the
  # channel; so is a control session an agent program opened.
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice")
    control = _with_role(app, _control_session(client, "alice"), "owner")
    approval, queue = _install_pending_approval(app=app, store=store, chat_payload=chat, user_id="alice")
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]
    _session(app, chat).caller_kind = "agent"
    _session(app, control).caller_kind = "agent"

    at_chat = _decide_at_chat_door(client, chat["session_token"], approval, nonce, approved=True)
    at_control = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control),
      json={"approved": True},
    )

    for refused in (at_chat, at_control):
      assert refused.status_code == 403, refused.text
      assert refused.json()["code"] == "approval_requires_human_caller"
    assert _undecided(store, approval, queue, policy)


def test_a_session_no_door_classified_decides_nothing(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    opened = client.post("/api/chat/init", json={"api_key": API_KEY, "user_id": "alice"})
    assert opened.status_code == 200, opened.text
    chat = _with_model_entitlements(client, opened.json())
    # A roster-less init classifies its session `agent`; what no door classified is a session
    # restored from an attach that recorded no kind, which keeps `None`.
    _session(app, chat).caller_kind = None
    approval, queue = _install_pending_approval(app=app, store=store, chat_payload=chat, user_id="alice")
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]

    refused = _decide_at_chat_door(client, chat["session_token"], approval, nonce, approved=True)

    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "caller_kind_unresolved"
    assert _undecided(store, approval, queue, policy)


@pytest.mark.parametrize("has_run_id", [False, True])
@pytest.mark.parametrize("parked", [False, True])
def test_mcp_chat_cancel_terminalizes_turn_ask_without_vote(tmp_path, parked, has_run_id) -> None:
  from agent_gateway.event_log import EventLog
  from agent_gateway.session import SessionStream, SlotReservedOutcome

  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice", channel="mcp")
    session = _session(app, chat)
    approval, _queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", channel="mcp",
    )
    if not has_run_id:
      with store._connection() as conn:
        conn.execute("UPDATE approval_requests SET run_id = NULL WHERE approval_id = ?", (approval.approval_id,))
    event_log = EventLog()
    pending = session.pending_tools[approval.approval_id]
    event_log.append({
      "type": "tool_approval_request", "approval_id": approval.approval_id,
      "tool_call_id": approval.tool_call_id, "nonce": pending["nonce"],
    })
    reserve = session.reserve_turn("chat")
    assert isinstance(reserve, SlotReservedOutcome)
    session.attach_turn(reserve.claim, SessionStream(event_log=event_log, runner_task=None))
    if parked:
      session.pending_tools.clear()
      session.approval_queues.clear()
    cancelled = client.post(
      "/api/chat/cancel", headers=_headers(chat), json={"session_id": session.session_id},
    )
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json() == {
      "cancelled": True, "cancelled_approval_ids": [approval.approval_id], "turn_state": "interrupted", "background_work": [],
    }
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert (stored.state, stored.decision_reason) == ("denied", "turn_cancelled")
    assert not decided_by_person(stored)
    assert _vote_count(store, approval.approval_id) == 0
    assert policy.resolved == [approval.approval_id]
    assert session.active_turn is None


def test_chat_cancel_ends_only_pending_asks_and_keeps_a_decided_asks_grant(tmp_path) -> None:
  from agent_gateway.approval_policy import PersistentGrant
  from agent_gateway.event_log import EventLog
  from agent_gateway.session import SessionStream, SlotReservedOutcome

  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice", channel="mcp")
    session = _session(app, chat)
    decided, _decided_queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", channel="mcp",
      tool_name="memory_write", tool_class="state_write",
      persistent_grant_scope="state_write:memory_write",
    )
    pending, _pending_queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", channel="mcp",
    )
    _run(store.record_vote(decided.approval_id, ApprovalVote(
      vote_id="vote-a", approval_id=decided.approval_id, decider_id="alice",
      decider_role="owner", decision="approved", decision_reason="allow_tool_type",
      decided_at=utc_now(), caller_kind="human",
    )))
    grant = _run(store.create_persistent_grant(PersistentGrant(
      grant_id="grant-a", user_id="alice", tool_name=decided.tool_name,
      scope_hint=str(decided.persistent_grant_scope), args_predicate=None,
      granted_at=utc_now(), expires_at=None, revoked_at=None,
      granted_via_approval_id=decided.approval_id, policy_id=decided.policy_id,
    )))
    event_log = EventLog()
    for approval in (decided, pending):
      event_log.append({
        "type": "tool_approval_request", "approval_id": approval.approval_id,
        "tool_call_id": approval.tool_call_id, "nonce": f"nonce-{approval.approval_id}",
      })
    session.pending_tools.pop(decided.approval_id)
    session.approval_queues.pop(decided.approval_id)
    reserve = session.reserve_turn("chat")
    assert isinstance(reserve, SlotReservedOutcome)
    session.attach_turn(reserve.claim, SessionStream(event_log=event_log, runner_task=None))

    cancelled = client.post(
      "/api/chat/cancel", headers=_headers(chat), json={"session_id": session.session_id},
    )

    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json() == {
      "cancelled": True, "cancelled_approval_ids": [pending.approval_id], "turn_state": "interrupted", "background_work": [],
    }
    ended = _run(store.get(pending.approval_id))
    kept = _run(store.get(decided.approval_id))
    assert ended is not None and ended.state == "denied"
    assert kept is not None and kept.state == "approved"
    assert _run(store.find_persistent_grant(
      user_id="alice", tool_name=decided.tool_name, scope_hint=str(decided.persistent_grant_scope),
    )) == grant


def test_chat_cancel_after_the_turn_is_gone_ends_the_sessions_pending_asks(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice", channel="mcp")
    other = _chat_session(client, "alice", channel="mcp")
    session = _session(app, chat)
    approval, _nonce = _install_captured_approval(store=store, chat_payload=chat, user_id="alice")
    sibling, _sibling_nonce = _install_captured_approval(store=store, chat_payload=other, user_id="alice")
    # A parked turn whose grace window ended: no active turn, no live pending entry.
    session.pending_tools.clear()
    session.approval_queues.clear()
    assert session.active_turn is None

    cancelled = client.post(
      "/api/chat/cancel", headers=_headers(chat), json={"session_id": session.session_id},
    )

    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json() == {
      "cancelled": True, "cancelled_approval_ids": [approval.approval_id], "background_work": [],
    }
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert (stored.state, stored.decision_reason) == ("denied", "turn_cancelled")
    assert not decided_by_person(stored)
    assert _vote_count(store, approval.approval_id) == 0
    untouched = _run(store.get(sibling.approval_id))
    assert untouched is not None and untouched.state == "pending_user"

    again = client.post(
      "/api/chat/cancel", headers=_headers(chat), json={"session_id": session.session_id},
    )
    assert again.status_code == 404, again.text


def _turnless_session_with_held_ask(
  app,
  store,
  client,
  *,
  retain_pending_entry=False,
  with_finished_parked_turn=False,
):
  from agent_gateway.event_log import EventLog
  from agent_gateway.session import SessionStream, SlotReservedOutcome

  chat = _chat_session(client, "alice", channel="mcp")
  session = _session(app, chat)
  approval, nonce = _install_captured_approval(store=store, chat_payload=chat, user_id="alice")
  if with_finished_parked_turn:
    event_log = EventLog()
    event_log.append({
      "type": "tool_approval_request",
      "approval_id": approval.approval_id,
      "tool_call_id": approval.tool_call_id,
      "nonce": nonce,
    })
    event_log.append({"type": "stream_complete", "usage": {}})
    reserve = session.reserve_turn("chat")
    assert isinstance(reserve, SlotReservedOutcome)
    session.attach_turn(reserve.claim, SessionStream(event_log=event_log, runner_task=None))
    session.finish_turn(reserve.claim)
    assert session.replayable_turn() is not None
  if retain_pending_entry:
    # The turn ended but its live pending entry was never cleared.
    session.pending_tools[approval.tool_call_id] = {
      "approval_id": approval.approval_id, "tool_call_id": approval.tool_call_id,
    }
  else:
    session.pending_tools.clear()
  session.approval_queues.clear()
  assert session.active_turn is None
  return chat, session, approval


@pytest.mark.parametrize("with_finished_parked_turn", [False, True])
@pytest.mark.parametrize("retain_pending_entry", [False, True])
def test_chat_cancel_of_a_turnless_session_ends_no_ask_for_an_agent_caller(
  tmp_path, retain_pending_entry, with_finished_parked_turn,
) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat, session, approval = _turnless_session_with_held_ask(
      app,
      store,
      client,
      retain_pending_entry=retain_pending_entry,
      with_finished_parked_turn=with_finished_parked_turn,
    )
    agent_control = _control_session(client, "alice", channel="mcp")
    callback_bearer = asyncio.run(app.state.auth.issue_tool_callback_token(session, turn_id="turn-1"))

    for headers in (_headers(agent_control), {"Authorization": f"Bearer {callback_bearer}"}):
      refused = client.post(
        "/api/chat/cancel", headers=headers, json={"session_id": session.session_id},
      )
      assert refused.status_code == 404, refused.text
      assert refused.json()["detail"] == "No active turn for this session"
      stored = _run(store.get(approval.approval_id))
      assert stored is not None and stored.state == "pending_user"
      assert _vote_count(store, approval.approval_id) == 0

    own = client.post(
      "/api/chat/cancel", headers=_headers(chat), json={"session_id": session.session_id},
    )
    assert own.status_code == 200, own.text
    assert own.json()["cancelled_approval_ids"] == [approval.approval_id]


def test_chat_cancel_of_a_turnless_session_ends_the_asks_for_a_persons_control_session(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    _chat, session, approval = _turnless_session_with_held_ask(app, store, client)
    person = _control_session(client, "alice", channel="cli")

    cancelled = client.post(
      "/api/chat/cancel", headers=_headers(person), json={"session_id": session.session_id},
    )

    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json() == {
      "cancelled": True, "cancelled_approval_ids": [approval.approval_id], "background_work": [],
    }
    stored = _run(store.get(approval.approval_id))
    assert stored is not None
    assert (stored.state, stored.decision_reason) == ("denied", "turn_cancelled")
    assert _vote_count(store, approval.approval_id) == 0


def test_ask_all_mcp_run_parks_until_human_control_decides(tmp_path, owner_session_host_policy) -> None:
  from agent_gateway import EventLog, ToolDispatcher
  from agent_gateway.admission import capture_job_context, root_context
  from agent_gateway.approval_route import DurableLocalApprovalRoute
  from agent_gateway.mcp_client import McpClientManager
  from agent_gateway.registry_scope import RegistryScope
  from agent_gateway.secret_boundary import SecretBoundary
  from agent_gateway.single_user_policy import SingleUserApprovalPolicy, pin_approval_settings, tenant_approval_settings
  from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark
  from gateway_test_support.capability_execution_test_support import stub_capability_execution_resolver
  from hank_model_transport.policy_imports import configure_server_policy
  owner_session_host_policy.get_local_tool_registration_effect = lambda _name: "state_write"

  app, store, _, _writer = _make_app(tmp_path)
  configure_server_policy(owner_session_host_policy)
  policy = SingleUserApprovalPolicy(store=store)
  app.state.gateway_approval_policy = policy
  with TestClient(app) as client:
    chat = _with_role(app, _chat_session(client, "alice", channel="mcp"), "owner")
    agent = _control_session(client, "alice", channel="mcp")
    human = _control_session(client, "alice", channel="cli")
    session = _session(app, chat)
    session.approval_route = DurableLocalApprovalRoute(store, policy, session)
    context = root_context(
      session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None,
    )
    capture_job_context(session, replace(context, job_id="mcp-parked-job"))
    executed: list[dict[str, Any]] = []

    async def native_write(tool_input, **_kwargs):
      executed.append(tool_input)
      return {"ok": True}, None

    dispatcher = ToolDispatcher(
      capability_bind=stub_capability_execution_resolver().resolve("session.driver").bind,
      mcp_client=McpClientManager(config_path=None),
      local_tool_handlers={"native_write": native_write},
      needs_approval=lambda *_args: True,
      event_log=EventLog(), session=session, role="owner",
      approval_route=session.approval_route,
      run_context=RunContext(
        user_id="alice", request_id="mcp-turn", session_id=session.session_id,
        registry_scope=RegistryScope("run", "mcp-parked-job", str(tmp_path)),
      ),
    )
    dispatcher.bind_secret_boundary(SecretBoundary(()))

    async def park():
      await store.set_approval_policy(
        tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
        caller_kind="human", channel="cli",
      )
      settings = await tenant_approval_settings(store, "alice", entry="test mcp turn")
      with pin_approval_settings(settings), pytest.raises(ApprovalPark) as parked:
        result = await dispatcher.dispatch_prepared(
          "mcp-write", "native_write", PreparedToolCall({"ticker": "MSFT"}),
        )
        raise AssertionError(f"Call did not park: {result!r}")
      return parked.value.approval_id

    approval_id = _run(park())
    pending = _run(store.get(approval_id))
    assert pending is not None and pending.state == "pending_user"
    assert executed == []
    path = f"/api/control/runs/{session.session_id}/approvals/{approval_id}"
    refused = client.post(path, headers=_headers(agent), json={"approved": True})
    assert refused.status_code == 403
    assert _run(store.get(approval_id)) == pending
    assert _vote_count(store, approval_id) == 0
    approved = client.post(path, headers=_headers(human), json={"approved": True})
    assert approved.status_code == 200, approved.text
    decided = _run(store.get(approval_id))
    assert decided is not None and decided.state == "approved"
    assert decided_by_person(decided)


# --- §3d: approving an order needs a fresh web sign-in -------------------------------------

# A key is access only: only `web-key` stands for a session minted from a freshly verified web
# subject assertion, and it alone is a person's (caller kind `human`). Every other key here is a plain
# key on its channel, whose session is an agent's. `restored-web-key` is a web session a restart rebuilt.
_ORDER_KEYS: dict[str, tuple[str, bool]] = {
  "cli-key": ("cli", False),
  "tui-key": ("tui", False),
  "telegram-key": ("telegram", False),
  "excel-key": ("excel", False),
  "restored-web-key": ("web", False),
  "web-key": ("web", True),
}
_NOT_SIGNED_IN_KEYS = [key for key, (_channel, signed_in) in _ORDER_KEYS.items() if not signed_in]
_ORDER_BODY = {
  "confirmation_id": "c" * 32,
  "act": "place_order",
  "instructions": [{
    "instruction_id": "leg-1", "instruction_sha256": "a" * 64,
    "disclosure_version": "v1", "disclosure_sha256": "b" * 64,
  }],
}


def _order_resolver(
  role: Literal["owner", "invite"] = "owner",
  *, sign_in_method: Literal["google", "development", "unknown"] | None = None,
):
  async def resolve(api_key: str, _init_request: Any) -> ResolverResult:
    channel, signed_in = _ORDER_KEYS[api_key]
    return ResolverResult(
      user_id="101", channel=channel, signed_in_person=signed_in,
      sign_in_method=sign_in_method,
      auth_config=AuthConfig.from_dict(
        {"provider": "anthropic", "billing_mode": "byok", "api_key": "operator-key"},
      ),
      credential_principal="service", allow_service_for_interactive=True,
      risk_user_id=101, role=role, user_email="alice@example.com",
      model_entitled_capabilities=frozenset(INITIAL_MODEL_SELECTION_POLICY.capabilities),
      model_entitled_keys=frozenset(INITIAL_MODEL_REGISTRY.models),
    )

  return resolve


def _order_app(
  tmp_path, *, role: Literal["owner", "invite"] = "owner", policy: _NoopPolicy | None = None,
  sign_in_method: Literal["google", "development", "unknown"] | None = None,
):
  return _make_app(
    tmp_path, policy, credentials_resolver=_order_resolver(role, sign_in_method=sign_in_method),
    valid_api_keys=set(_ORDER_KEYS),
  )


def _mint_for_key(client: TestClient, path: str, key: str) -> dict[str, Any]:
  response = client.post(
    path, json={"api_key": key, "user_id": "101", "context": {"channel": _ORDER_KEYS[key][0]}},
  )
  assert response.status_code == 200, response.text
  return _with_model_entitlements(client, response.json())


def _session_for_key(client: TestClient, path: str, key: str) -> dict[str, Any]:
  """The session a person who is present but not freshly signed in would hold.

  A key session is an agent's, so no mint door gives this session today: it is what a live channel
  connection will give (Form C section 3.2), a `human` caller with no `signed_in_person`. The stored
  session is marked `human` so the order rule (a person who is not a fresh sign-in may deny an order,
  never approve one) stays proven at every door.
  """
  payload = _mint_for_key(client, path, key)
  if not _ORDER_KEYS[key][1]:
    assert isinstance(client.app, FastAPI)
    session = client.app.state.auth.session_store.get_session(payload["session_id"])
    assert session is not None
    session.caller_kind = "human"
  return payload


def _decider_signed_in(store: SQLiteApprovalStore, approval_id: str) -> list[int | None]:
  with store._connection() as conn:
    return [
      row[0] for row in conn.execute(
        "SELECT decider_signed_in FROM approval_votes WHERE approval_id = ?", (approval_id,),
      )
    ]


@pytest.mark.parametrize("channel", ["tui", "web", "excel", "cli", "telegram", "discord"])
def test_a_roster_less_session_is_an_agent_whatever_channel_it_claims_and_decides_nothing(
  tmp_path, channel,
) -> None:
  # No credentials resolver: there is one shared key and no presence to read, so the claimed
  # channel no longer makes a person. Both inits give `agent`, and every decision door refuses it.
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    control = _control_session(client, "alice", channel=channel, signed_in=False)
    chat = _chat_session(client, "alice", channel=channel, signed_in=False)
    for payload in (control, chat):
      session = _session(app, payload)
      assert (session.caller_kind, session.signed_in_person) == ("agent", False)
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", tool_class="external_write",
      channel=channel,
    )
    refused = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": True},
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "approval_requires_human_caller"
    denied = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": False},
    )
    assert denied.status_code == 403, denied.text
    assert _decider_signed_in(store, approval.approval_id) == []
    assert _undecided(store, approval, queue, policy)


def test_the_mint_doors_set_presence_and_the_caller_kind_from_the_resolvers_answer(tmp_path) -> None:
  app, _store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    for key, (_channel, signed_in) in _ORDER_KEYS.items():
      for path in ("/api/chat/init", "/api/control/session"):
        session = _session(app, _mint_for_key(client, path, key))
        assert session.signed_in_person is signed_in, (key, path)
        assert session.caller_kind == ("human" if signed_in else "agent"), (key, path)


@pytest.mark.parametrize("sign_in_method", ["google", "development", "unknown", None])
@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("door", ["control", "chat"])
def test_money_decider_uses_stated_sign_in_method_only_for_approval(
  tmp_path, sign_in_method, approved, door,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method=sign_in_method)
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    for payload in (chat, control):
      session = _session(app, payload)
      assert session.sign_in_method == sign_in_method
      assert session.signed_in_person is True
      assert session.caller_kind == "human"
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
    )
    if door == "control":
      path = f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}"
      headers = _headers(control)
      body = {"approved": approved}
    else:
      path = "/api/chat/tool-approval"
      headers = _headers(chat)
      nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]
      body = {
        "tool_call_id": approval.tool_call_id, "nonce": nonce,
        "approved": approved, "allow_tool_type": False,
      }
    response = client.post(path, headers=headers, json=body)
    if approved and sign_in_method in {"development", "unknown"}:
      assert response.status_code == 403, response.text
      assert response.json() == {
        "code": "order_decision_requires_signed_in_person",
        "error": (
          "An order can be approved only from a fresh web sign-in. "
          "Open the order in the web app, signed in as this user, and decide it there."
        ),
      }
      assert _vote_count(store, approval.approval_id) == 0
      assert queue.empty()
    else:
      assert response.status_code == 200, response.text
      assert response.json()["approval"]["state"] == ("approved" if approved else "denied")
      assert _decider_signed_in(store, approval.approval_id) == [1]
      # Without a per-action passkey, a money-boundary vote records session grade and is not executable.
      assert queue.get_nowait()["approved"] is False


@pytest.mark.parametrize(
  ("owner_method", "decider_method", "expected_status"),
  [("google", "development", 403), ("development", "google", 200)],
)
def test_money_decider_reads_the_control_deciders_method_not_the_run_owners(
  tmp_path, owner_method, decider_method, expected_status,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method=owner_method)
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    _session(app, control).sign_in_method = decider_method
    assert _session(app, chat).sign_in_method == owner_method
    assert _session(app, control).sign_in_method == decider_method
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
    )
    response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": True},
    )
    assert response.status_code == expected_status, response.text
    if expected_status == 403:
      assert response.json()["code"] == "order_decision_requires_signed_in_person"
      assert _vote_count(store, approval.approval_id) == 0
      assert queue.empty()
    else:
      assert response.json()["approval"]["state"] == "approved"
      assert _vote_count(store, approval.approval_id) == 1
      assert queue.get_nowait()["approved"] is False


def test_development_sign_in_does_not_change_a_non_money_approval(tmp_path) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method="development")
  with TestClient(app) as client:
    control = _mint_for_key(client, "/api/control/session", "web-key")
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="external_write",
    )
    response = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": True},
    )
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["state"] == "approved"
    assert queue.get_nowait()["approved"] is True


_PRACTICE_SENTENCE = (
  "This is a practice order on this test installation. Approving it sends nothing to a broker "
  "and does not change your holdings."
)
_PAPER_SENTENCE = (
  "This order is for account ****4567, at Interactive Brokers through this installation's paper "
  "connection. The account has the kind of number Interactive Brokers gives paper accounts, and "
  "Interactive Brokers listed it just now. Approving sends the order to that account."
)
# Risk's statement on one instruction and the fact the confirmation records, by witness kind.
_WITNESS_STATEMENTS: dict[str, tuple[str, dict[str, str]]] = {
  "practice": ("practice_order", {"sentence": _PRACTICE_SENTENCE}),
  "paper": ("paper_order", {
    "sentence": _PAPER_SENTENCE, "account": "****4567", "port_class": "paper", "route": "direct",
    "read_at": "2026-11-18T15:00:00+00:00",
  }),
}


def _trade_record_changes(
  *, witness: tuple[str, ...] = (), args: dict[str, Any] | None = None, cancel: bool = False,
) -> dict[str, Any]:
  """A placement's or a cancel's request as the ask records it: Risk's confirmation, its instruction.

  ``witness`` names the kinds the confirmation records: none for a live order, one for a
  practice or a paper-account order, both for a record no read of Risk can have written.
  """

  if cancel:
    instruction: dict[str, Any] = {
      "act": "cancel", "tool": "cancel_order", "instruction_id": "c1",
      "instruction_sha256": "a" * 64, "expires_at": "2099-01-01T00:00:00+00:00",
      "account_id": "acct-1", "provider": "ibkr", "brokerage_order_id": "brk-77",
      "order": None, "order_statement": None,
    }
    confirmation = instruction
    recorded = TradeInstruction(
      instruction_id="c1", instruction_sha256="a" * 64, expires_at="2099-01-01T00:00:00+00:00",
    )
  else:
    instruction = {"preview_id": "p1", "instruction_sha256": "a" * 64, "is_executable": True}
    confirmation = {
      "act": "placement", "tool": "execute_trade",
      "disclosure": {"version": "v1", "disclosure_text_sha256": "b" * 64, "disclosure_body": "Body."},
      "previews": [instruction],
    }
    recorded = TradeInstruction(
      instruction_id="p1", instruction_sha256="a" * 64,
      disclosure_version="v1", disclosure_sha256="b" * 64,
    )
  for kind in witness:
    field, statement = _WITNESS_STATEMENTS[kind]
    instruction[field] = dict(statement)
    confirmation[kind] = True
  default_args = {"order_id": "brk-77"} if cancel else {"preview_id": "p1"}
  return {
    "tool_args_redacted": {**(args or default_args), "confirmation": confirmation},
    "trade_act": "cancel_order" if cancel else "place_order",
    "trade_instructions": (recorded,),
  }


# The keeper's start fact by the word these cases use: the router's `--risk-practice-broker`, its
# `--risk-paper-broker --risk-paper-account ****4567`, and a paper instance started for another
# account than the one Risk states.
_WITNESS_INSTANCES: dict[str, WitnessInstance] = {
  "practice": WitnessInstance(kind="practice"),
  "paper": WitnessInstance(kind="paper", paper_account="****4567"),
  "paper for another account": WitnessInstance(kind="paper", paper_account="****9999"),
}


def _keeper_states(
  store: SQLiteApprovalStore, monkeypatch: pytest.MonkeyPatch, answer: str | None | BaseException,
) -> None:
  """The keeper's start fact, as the placed store answers it (`instance.witness_broker`).

  A word names one of `_WITNESS_INSTANCES`; None is a keeper with no start fact; an exception is
  a keeper the placed store could not read.
  """

  async def witness_instance() -> WitnessInstance | None:
    if isinstance(answer, BaseException):
      raise answer
    return None if answer is None else _WITNESS_INSTANCES[answer]

  monkeypatch.setattr(store, "witness_instance", witness_instance)


def _decide_order(client: TestClient, app, door: str, chat, control, approval, approved: bool):
  if door == "control":
    return client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": approved, "reason": "looks right"},
    )
  nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]
  return client.post("/api/chat/tool-approval", headers=_headers(chat), json={
    "tool_call_id": approval.tool_call_id, "nonce": nonce,
    "approved": approved, "allow_tool_type": False, "reason": "looks right",
  })


@pytest.mark.parametrize("door", ["control", "chat"])
def test_a_development_sign_in_approves_a_practice_order_on_a_practice_instance(
  tmp_path, monkeypatch, door,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method="development")
  _keeper_states(store, monkeypatch, "practice")
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
      record_changes=_trade_record_changes(witness=("practice",)),
    )
    response = _decide_order(client, app, door, chat, control, approval, True)
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["state"] == "approved"
    assert queue.get_nowait()["approved"] is True
    stored = _run(store.get(approval.approval_id))
    assert stored is not None and stored.approval_grade == "session" and approval_is_executable(stored)
    # The record says a development witness approved a practice order, never a person's real order.
    assert stored.decision_reason is not None
    assert stored.decision_reason.startswith(PRACTICE_WITNESS_DECISION)
    assert response.json()["approval"]["decision_reason"] == stored.decision_reason


@pytest.mark.parametrize("door", ["control", "chat"])
@pytest.mark.parametrize(("method", "practice_record", "start_fact", "args"), [
  # A record that is not practice, at a practice instance.
  ("development", False, "practice", None),
  # A practice record at a keeper with no start fact.
  ("development", True, None, None),
  # The practice fact supplied by the call's arguments, not by Risk's read.
  ("development", False, "practice", {"preview_id": "p1", "practice": True,
                                      "practice_order": {"sentence": _PRACTICE_SENTENCE}}),
  # An unrecognised method, whatever the order.
  ("unknown", True, "practice", None),
])
def test_a_development_approval_of_anything_but_a_practice_order_at_a_practice_instance_is_refused(
  tmp_path, monkeypatch, door, method, practice_record, start_fact, args,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method=method)
  _keeper_states(store, monkeypatch, start_fact)
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
      record_changes=_trade_record_changes(
        witness=("practice",) if practice_record else (), args=args,
      ),
    )
    response = _decide_order(client, app, door, chat, control, approval, True)
    assert response.status_code == 403, response.text
    assert response.json()["code"] == "order_decision_requires_signed_in_person"
    assert _vote_count(store, approval.approval_id) == 0
    assert queue.empty()
    # Denying it stays open, in the person's own words.
    denied = _decide_order(client, app, door, chat, control, approval, False)
    assert denied.status_code == 200, denied.text
    assert denied.json()["approval"]["state"] == "denied"
    assert denied.json()["approval"]["decision_reason"] == "looks right"


def test_a_google_approval_of_a_practice_order_is_a_persons_unchanged(tmp_path, monkeypatch) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method="google")
  _keeper_states(store, monkeypatch, "practice")
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
      record_changes=_trade_record_changes(witness=("practice",)),
    )
    response = _decide_order(client, app, "control", chat, control, approval, True)
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["decision_reason"] == "looks right"
    assert queue.get_nowait()["approved"] is False


# --- an order for a proven paper account, on a paper instance (ruling
# PAPER-ACCOUNT-TESTS-RUN-UNATTENDED-2026-11-18) -------------------------------------------


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("door", ["control", "chat"])
def test_a_development_sign_in_approves_a_paper_account_order_on_a_paper_instance(
  tmp_path, monkeypatch, door, cancel,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method="development")
  _keeper_states(store, monkeypatch, "paper")
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
      tool_name="cancel_order" if cancel else "execute_trade",
      record_changes=_trade_record_changes(witness=("paper",), cancel=cancel),
    )
    response = _decide_order(client, app, door, chat, control, approval, True)
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["state"] == "approved"
    assert queue.get_nowait()["approved"] is True
    stored = _run(store.get(approval.approval_id))
    assert stored is not None and stored.approval_grade == "session" and approval_is_executable(stored)
    # The record says a development witness approved what Risk stated was a paper-account order,
    # in the paper words and not the practice ones; the person's own words follow.
    assert stored.decision_reason == f"{PAPER_WITNESS_DECISION} looks right"
    assert stored.decision_reason is not None
    assert not stored.decision_reason.startswith(PRACTICE_WITNESS_DECISION)
    assert response.json()["approval"]["decision_reason"] == stored.decision_reason


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("door", ["control", "chat"])
@pytest.mark.parametrize(("method", "record", "start_fact", "args"), [
  # A live-account instruction on a paper instance: Risk did not serve it as paper.
  ("development", (), "paper", None),
  # Risk says paper; the keeper has no start fact.
  ("development", ("paper",), None, None),
  # Risk says paper; the keeper was started as a practice instance.
  ("development", ("paper",), "practice", None),
  # Risk says paper, for an account the keeper was not started for.
  ("development", ("paper",), "paper for another account", None),
  # A practice record at a paper instance.
  ("development", ("practice",), "paper", None),
  # A record that says both, which no read of Risk writes.
  ("development", ("practice", "paper"), "paper", None),
  # The paper fact supplied by the call's arguments, not by Risk's read.
  ("development", (), "paper", {
    "preview_id": "p1", "order_id": "brk-77", "paper": True,
    "paper_order": dict(_WITNESS_STATEMENTS["paper"][1]),
  }),
  # An unrecognised method, whatever the order.
  ("unknown", ("paper",), "paper", None),
  # No stated method at a paper instance: a real broker is reachable there.
  (None, ("paper",), "paper", None),
  (None, (), "paper", None),
])
def test_anything_but_a_development_approval_of_a_paper_order_at_a_paper_instance_is_refused(
  tmp_path, monkeypatch, door, cancel, method, record, start_fact, args,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method=method)
  _keeper_states(store, monkeypatch, start_fact)
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
      tool_name="cancel_order" if cancel else "execute_trade",
      record_changes=_trade_record_changes(witness=record, args=args, cancel=cancel),
    )
    response = _decide_order(client, app, door, chat, control, approval, True)
    assert response.status_code == 403, response.text
    assert response.json()["code"] == "order_decision_requires_signed_in_person"
    assert _vote_count(store, approval.approval_id) == 0
    assert queue.empty()
    # Denying it stays open, in the person's own words.
    denied = _decide_order(client, app, door, chat, control, approval, False)
    assert denied.status_code == 200, denied.text
    assert denied.json()["approval"]["state"] == "denied"
    assert denied.json()["approval"]["decision_reason"] == "looks right"


@pytest.mark.parametrize("door", ["control", "chat"])
@pytest.mark.parametrize("method", ["development", None])
def test_an_order_is_not_approved_on_a_keeper_whose_start_fact_cannot_be_read(
  tmp_path, monkeypatch, door, method,
) -> None:
  # "Could not read" is not "no start fact": a development approval is not refused as a live
  # order's, and a session that states no method is not passed as if the instance were not paper.
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method=method)
  _keeper_states(store, monkeypatch, ApprovalRemoteProtocolError("tunnel timed out", code="unavailable"))
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
      record_changes=_trade_record_changes(witness=("paper",)),
    )
    response = _decide_order(client, app, door, chat, control, approval, True)
    assert response.status_code == 503, response.text
    assert response.json()["error"] == "approval_ledger_unavailable"
    assert _vote_count(store, approval.approval_id) == 0
    assert queue.empty()


@pytest.mark.parametrize("method", ["google", None])
def test_a_sign_in_that_needs_no_start_fact_never_reads_it_or_reads_none(
  tmp_path, monkeypatch, method,
) -> None:
  # A Google approval is a person's whatever the instance, and never asks the keeper. A session
  # that states no method asks, and where the keeper states no paper instance it approves as before.
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method=method)
  _keeper_states(
    store, monkeypatch,
    AssertionError("a Google approval read the start fact") if method == "google" else None,
  )
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
      record_changes=_trade_record_changes(witness=("paper",)),
    )
    response = _decide_order(client, app, "control", chat, control, approval, True)
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["decision_reason"] == "looks right"
    assert queue.get_nowait()["approved"] is False


def test_a_google_approval_of_a_paper_account_order_at_a_paper_instance_is_a_persons(
  tmp_path, monkeypatch,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path, sign_in_method="google")
  _keeper_states(store, monkeypatch, "paper")
  with TestClient(app) as client:
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    control = _mint_for_key(client, "/api/control/session", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
      record_changes=_trade_record_changes(witness=("paper",)),
    )
    response = _decide_order(client, app, "control", chat, control, approval, True)
    assert response.status_code == 200, response.text
    assert response.json()["approval"]["decision_reason"] == "looks right"
    assert queue.get_nowait()["approved"] is False


@pytest.mark.parametrize("key", _NOT_SIGNED_IN_KEYS)
def test_the_control_vote_refuses_approving_an_order_without_a_fresh_sign_in(tmp_path, key) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    control = _session_for_key(client, "/api/control/session", key)
    chat = _session_for_key(client, "/api/chat/init", key)
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
    )
    path = f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}"
    refused = client.post(path, headers=_headers(control), json={"approved": True})
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "order_decision_requires_signed_in_person"
    assert _vote_count(store, approval.approval_id) == 0
    assert _run(store.get(approval.approval_id)) == approval
    assert queue.empty()
    # Denying the same order stays open to the same session.
    denied = client.post(path, headers=_headers(control), json={"approved": False})
    assert denied.status_code == 200, denied.text
    assert denied.json()["approval"]["state"] == "denied"
    assert _decider_signed_in(store, approval.approval_id) == [0]


def test_the_control_vote_records_a_fresh_web_sign_ins_approval_of_an_order(tmp_path) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    control = _session_for_key(client, "/api/control/session", "web-key")
    chat = _session_for_key(client, "/api/chat/init", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
    )
    path = f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}"
    approved = client.post(path, headers=_headers(control), json={"approved": True})
    assert approved.status_code == 200, approved.text
    assert approved.json()["approval"]["state"] == "approved"
    assert _decider_signed_in(store, approval.approval_id) == [1]
    recorded = _run(store.get(approval.approval_id))
    assert recorded is not None and recorded.decider_signed_in is True
    assert recorded.approval_grade == "session"
    assert queue.get_nowait()["approved"] is False


@pytest.mark.parametrize("key", _NOT_SIGNED_IN_KEYS)
def test_the_chat_tool_approval_refuses_approving_an_order_without_a_fresh_sign_in(
  tmp_path, key,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    chat = _session_for_key(client, "/api/chat/init", key)
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
    )
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]
    body = {"tool_call_id": approval.tool_call_id, "nonce": nonce, "allow_tool_type": False}
    refused = client.post(
      "/api/chat/tool-approval", headers=_headers(chat), json={**body, "approved": True},
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "order_decision_requires_signed_in_person"
    assert _vote_count(store, approval.approval_id) == 0
    assert queue.empty()
    denied = client.post(
      "/api/chat/tool-approval", headers=_headers(chat), json={**body, "approved": False},
    )
    assert denied.status_code == 200, denied.text
    assert denied.json()["approval"]["state"] == "denied"


def test_the_chat_tool_approval_records_a_fresh_web_sign_ins_approval_of_an_order(tmp_path) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    chat = _session_for_key(client, "/api/chat/init", "web-key")
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
    )
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]
    approved = client.post(
      "/api/chat/tool-approval", headers=_headers(chat),
      json={
        "tool_call_id": approval.tool_call_id, "nonce": nonce, "approved": True,
        "allow_tool_type": False,
      },
    )
    assert approved.status_code == 200, approved.text
    assert _decider_signed_in(store, approval.approval_id) == [1]
    assert queue.get_nowait()["approved"] is False


@pytest.mark.parametrize("key", _NOT_SIGNED_IN_KEYS)
@pytest.mark.parametrize("approved", [True, False])
def test_a_plain_key_session_records_no_approval_of_any_class(tmp_path, key, approved) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    control = _mint_for_key(client, "/api/control/session", key)
    chat = _mint_for_key(client, "/api/chat/init", key)
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="external_write",
    )
    refused = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": approved},
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "approval_requires_human_caller"
    assert _vote_count(store, approval.approval_id) == 0
    assert queue.empty()


def test_a_fresh_web_sign_in_still_records_a_non_order_approval(tmp_path) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    control = _mint_for_key(client, "/api/control/session", "web-key")
    chat = _mint_for_key(client, "/api/chat/init", "web-key")
    approval, _queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="external_write",
    )
    approved = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": True},
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["approval"]["state"] == "approved"
    assert _decider_signed_in(store, approval.approval_id) == [1]


def _trade_decision_rows(store: SQLiteApprovalStore) -> list[tuple[str, int | None]]:
  with store._connection() as conn:
    return [
      (row[0], row[1]) for row in conn.execute(
        "SELECT reference, decider_signed_in FROM trade_decisions"
      )
    ]


@pytest.mark.parametrize("key", _NOT_SIGNED_IN_KEYS)
def test_the_trade_decision_door_refuses_a_session_that_is_not_a_fresh_sign_in(tmp_path, key) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    control = _session_for_key(client, "/api/control/session", key)
    _session(app, control).approval_store = store
    refused = client.post(
      "/api/approvals/trade-decisions", headers=_headers(control), json=_ORDER_BODY,
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "order_decision_requires_signed_in_person"
    assert _trade_decision_rows(store) == []


def test_the_trade_decision_door_records_a_fresh_web_sign_in_with_the_fact(tmp_path) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    control = _session_for_key(client, "/api/control/session", "web-key")
    # A session carries the store its gateway composed when it was minted; ours replaces it.
    _session(app, control).approval_store = store
    recorded = client.post(
      "/api/approvals/trade-decisions", headers=_headers(control), json=_ORDER_BODY,
    )
    assert recorded.status_code == 200, recorded.text
    assert _trade_decision_rows(store) == [(recorded.json()["decision_reference"], 1)]


def _approve_as_signed_in_person(store: SQLiteApprovalStore, approval: ApprovalRequest) -> ApprovalRequest:
  """A fresh web sign-in's approval recorded in the ledger, with nothing delivered."""
  return _run(store.record_vote(approval.approval_id, ApprovalVote(
    vote_id=f"vote-{approval.approval_id}", approval_id=approval.approval_id, decider_id="101",
    decider_role="owner", decision="approved", decision_reason="decided on the web",
    decided_at=utc_now(), caller_kind="human", decider_signed_in=True,
  )))


@pytest.mark.parametrize("key", _NOT_SIGNED_IN_KEYS)
def test_an_unsigned_approving_replay_of_an_undelivered_order_is_refused_on_both_live_doors(
  tmp_path, key,
) -> None:
  app, store, _policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    control = _session_for_key(client, "/api/control/session", key)
    chat = _session_for_key(client, "/api/chat/init", key)
    approval, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
    )
    decided = _approve_as_signed_in_person(store, approval)
    assert decided.state == "approved" and decided.approval_grade == "session"
    assert not approval_is_executable(decided)
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]
    refused = client.post(
      "/api/chat/tool-approval", headers=_headers(chat),
      json={
        "tool_call_id": approval.tool_call_id, "nonce": nonce, "approved": True,
        "allow_tool_type": False,
      },
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "order_decision_requires_signed_in_person"
    assert queue.empty()
    refused = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": True},
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "order_decision_requires_signed_in_person"
    assert queue.empty()
    # Denying stays open: a replay that delivers nothing.
    denied = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": False},
    )
    assert denied.status_code == 200, denied.text
    assert queue.empty()


@pytest.mark.parametrize("key", _NOT_SIGNED_IN_KEYS)
def test_an_unsigned_approving_replay_of_an_undelivered_captured_order_starts_no_continuation(
  tmp_path, key,
) -> None:
  app, store, policy, _writer = _order_app(tmp_path)
  with TestClient(app) as client:
    control = _session_for_key(client, "/api/control/session", key)
    chat = _session_for_key(client, "/api/chat/init", key)
    approval, _nonce = _install_captured_approval(
      store=store, chat_payload=chat, user_id="101", tool_class="irreversible",
    )
    decided = _approve_as_signed_in_person(store, approval)
    assert decided.state == "approved"
    refused = client.post(
      f"/api/control/runs/{chat['session_id']}/approvals/{approval.approval_id}",
      headers=_headers(control), json={"approved": True},
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "order_decision_requires_signed_in_person"
    assert policy.resolved == []
    assert _run(store.get(approval.approval_id)) == decided


def test_a_money_request_is_executable_only_when_action_grade_decided_it() -> None:
  base = replace(
    _approval_record(
      chat_payload={"session_id": "s"}, tool_call_id="t", approval_id="a", user_id="101",
      tool_class="irreversible", state="approved",
    ),
    decider_caller_kind="human",
  )
  assert not approval_is_executable(base)
  assert not approval_is_executable(replace(base, approval_grade="session", decider_signed_in=True))
  assert approval_is_executable(replace(base, approval_grade="action", decider_signed_in=False))
  assert approval_is_executable(replace(base, approval_grade="action", decider_signed_in=True))
  # A non-money request accepts session or action grade, never None.
  other = replace(base, tool_class="external_write")
  assert not approval_is_executable(other)
  assert approval_is_executable(replace(other, approval_grade="session"))
  assert approval_is_executable(replace(other, approval_grade="action"))


def _stored(store: SQLiteApprovalStore, approval_id: str) -> ApprovalRequest:
  found = _run(store.get(approval_id))
  assert found is not None
  return found


def _connect_session(
  app, store: SQLiteApprovalStore, payload: dict[str, Any], *, level: Literal["decides", "deny_only"],
) -> str:
  """Stand a session in for what a later unit's door will set from a connection's own credential.

  Nothing sets `connection_id` yet; the record is real (minted and redeemed at the store) and the
  session's kind comes from the one presence function, so the doors and the store are proven as
  they will be used.
  """
  from agent_gateway.approvals import caller_kind_from_presence

  minted = _run(store.connection_code_mint(
    tenant_storage_id="alice", channel="telegram", level=level, created_by_session="s" * 64,
  ))
  connection = _run(store.connection_redeem(
    code=minted.code, channel="telegram", subject=f"tg-{payload['session_id']}",
    subject_display="@alice",
  ))
  session = _session(app, payload)
  session.connection_id = connection.connection_id
  session.connection_level = connection.level
  session.caller_kind = caller_kind_from_presence(
    signed_in_person=False, connection_level=connection.level,
  )
  return connection.connection_id


def test_a_connection_decides_at_its_level_and_a_revoke_ends_it_on_the_open_session(tmp_path) -> None:
  app, store, policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice", signed_in=False)
    connection_id = _connect_session(app, store, chat, level="decides")
    assert (_session(app, chat).caller_kind, _session(app, chat).signed_in_person) == ("human", False)
    first, _queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", tool_class="external_write",
    )
    nonce = next(iter(_session(app, chat).pending_tools.values()))["nonce"]
    approved = _decide_at_chat_door(client, chat["session_token"], first, nonce, approved=True)
    assert approved.status_code == 200, approved.text
    recorded = _stored(store, first.approval_id)
    assert (recorded.state, recorded.decider_connection_id) == ("approved", connection_id)
    assert recorded.decider_signed_in is False

    second, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", tool_class="external_write",
    )
    nonce = next(
      entry["nonce"] for entry in _session(app, chat).pending_tools.values()
      if entry["approval_id"] == second.approval_id
    )
    _run(store.connection_revoke(tenant_storage_id="alice", connection_id=connection_id))
    refused = _decide_at_chat_door(client, chat["session_token"], second, nonce, approved=True)
    assert refused.status_code == 403, refused.text
    assert refused.json()["code"] == "connection_not_live"
    denied = _decide_at_chat_door(client, chat["session_token"], second, nonce, approved=False)
    assert denied.status_code == 403 and denied.json()["code"] == "connection_not_live"
    assert queue.empty()
    assert _stored(store, second.approval_id).state == "pending_user"


def test_a_deny_only_connection_denies_and_lists_but_never_approves_and_stays_an_agent(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice", signed_in=False)
    control = _control_session(client, "alice", signed_in=False)
    connection_id = _connect_session(app, store, chat, level="deny_only")
    _connect_session(app, store, control, level="deny_only")  # a second live deny_only connection
    assert _session(app, chat).caller_kind == "agent"
    _session(app, chat).channel = "excel"
    ask, queue = _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", tool_class="external_write",
      channel="excel",
    )
    # It lists the user's asks from another channel, as a person does.
    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    assert [a["approval_id"] for a in listed.json()["approvals"]] == [ask.approval_id]
    path = f"/api/control/runs/{chat['session_id']}/approvals/{ask.approval_id}"
    approving = client.post(path, headers=_headers(control), json={"approved": True})
    assert approving.status_code == 403, approving.text
    assert approving.json()["code"] == "approval_requires_human_caller"
    assert _stored(store, ask.approval_id).state == "pending_user" and queue.empty()
    denying = client.post(path, headers=_headers(control), json={"approved": False})
    assert denying.status_code == 200, denying.text
    recorded = _stored(store, ask.approval_id)
    assert (recorded.state, recorded.decider_caller_kind) == ("denied", "agent")
    assert recorded.decider_connection_id == _session(app, control).connection_id
    assert recorded.decider_connection_id != connection_id


def test_a_session_without_a_connection_or_a_sign_in_lists_only_its_own_channel(tmp_path) -> None:
  app, store, _policy, _writer = _make_app(tmp_path)
  with TestClient(app) as client:
    chat = _chat_session(client, "alice", channel="excel", signed_in=False)
    _session(app, chat).channel = "excel"
    control = _control_session(client, "alice", channel="tui", signed_in=False)
    _install_pending_approval(
      app=app, store=store, chat_payload=chat, user_id="alice", channel="excel",
    )
    listed = client.get("/api/control/approvals", headers=_headers(control))
    assert listed.status_code == 200, listed.text
    assert listed.json()["approvals"] == []
