from __future__ import annotations

import asyncio
import logging
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast, get_args
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from hank_contracts.commercial_claims import VerifiedCommercialClaim
from hank_contracts.commercial_work import CommercialWorkStartContext

from commercial_runtime import CommercialGatewayRuntime, build_commercial_gateway_runtime

from agent_gateway.admission import (
  admit_root_turn,
  capture_root_turn,
  record_root_turn_admission,
  root_context,
)
from agent_gateway.approval_continuation import (
  ApprovalContinuationOwner,
  ChildContinueOutcome,
  ContinuationRefusal,
  ContinueStatus,
  RootContinueOutcome,
)
from agent_gateway.approval_policy import (
  ApprovalDecision as PolicyApprovalDecision,
  ApprovalRequest,
  ApprovalVote,
  RunContext,
  build_approval_request,
  new_approval_id,
  utc_now,
)
from agent_gateway.approval_route import bind_session_approval_route
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.approvals import _record_vote_and_unblock
from agent_gateway.autonomous_approval_channel import (
  AutonomousApprovalChannelAuthority,
  create_autonomous_approval_channel,
)
from agent_gateway.autonomous_runner import AutonomousRegistry, AutonomousTask
from agent_gateway.commercial_authority_client import HttpCommercialAuthorityClient
from agent_gateway.commercial_work_authorization import VerifiedWorkAuthorization
from agent_gateway.control_plane.approvals import build_approvals_router
from agent_gateway.control_plane.autonomous_approval_drainer import AutonomousApprovalDeliveryCoordinator
from agent_gateway.control_plane.autonomous_approval_delivery import (
  autonomous_approval_delivery_context,
  deliver_autonomous_approval_outbox,
)
from agent_gateway.event_log import EventLog
from agent_gateway.events import (
  CommercialReauthorizationRefusedEvent,
  TYPED_EVENT_TYPES,
  event_from_dict,
  event_to_dict,
)
from agent_gateway.registry_scope import RegistryScope
from agent_gateway.server_models import ToolApprovalRequest
from agent_gateway.server_tool_routes import tool_approval_response
from agent_gateway.session import AuthManager, SessionStore, SessionStream
from agent_gateway.session import SlotReservedOutcome
from agent_gateway.single_user_policy import SingleUserApprovalPolicy
from agent_gateway.tool_dispatcher_approval_lifecycle import await_user_approval_via_pending_tools
from agent_gateway.tool_policy_registry import PreparedToolCall
from gateway_test_support.capability_execution_test_support import stub_capability_execution_resolver
from control_plane.manifest_helpers import write_v6_manifest


def _refusal() -> ContinuationRefusal:
  return ContinuationRefusal(
    "risk_unavailable",
    workflow_state="started",
    message="Your approval is saved — approve again in a moment to continue.",
    next_call={"method": "POST", "path": "/api/control/approvals/approval-1"},
  )


def _request(
  tmp_path: Path, *, session_id: str, run_id: str | None = None,
) -> ApprovalRequest:
  return build_approval_request(
    tool_call_id="call-1",
    tool_name="registered_write",
    tool_class="state_write",
    tool_args_redacted={"ticker": "AAPL"},
    args_hash="args-hash",
    state="pending_user",
    run_context=RunContext(
      user_id="alice",
      request_id=run_id or "request-1",
      session_id=session_id,
      run_id=run_id,
      channel="cli",
      registry_scope=RegistryScope("run", "test-run", str(tmp_path)),
    ),
  )


def test_commercial_refusal_is_a_continue_status() -> None:
  assert "commercial_reauthorization_refused" in get_args(ContinueStatus)


@pytest.mark.parametrize("run_kind", ["root", "child"])
def test_continuation_owner_preserves_commercial_refusal(run_kind: str, tmp_path: Path) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request = await store.create(_request(tmp_path, session_id="job-1"))
    refusal = _refusal()
    root_outcome = (
      RootContinueOutcome(
        "commercial_reauthorization_refused", "job-1", "turn-1", "call-1",
        refusal=refusal,
      )
      if run_kind == "root" else RootContinueOutcome("not_root")
    )
    root_hook = AsyncMock(return_value=root_outcome)
    child_hook = AsyncMock(return_value=ChildContinueOutcome(
      "commercial_reauthorization_refused", "job-1", "call-1", refusal=refusal,
    ))
    reissue = AsyncMock()
    result = await ApprovalContinuationOwner.continue_decided_approval(
      app_state=SimpleNamespace(root_continue_hook=root_hook, child_continue_hook=child_hook),
      locator=SimpleNamespace(
        approval_id=request.approval_id, job_id="job-1",
        executable_binding_state="captured", continuation_refusal=None,
      ),
      request_record=request,
      tenant_storage_id="alice",
      store=store,
      policy=None,
      result={"approval": {"state": "approved"}},
      reissue_under_current_policy_generation=reissue,
    )
    assert result["continuation"] == {
      "status": "commercial_reauthorization_refused",
      "job_id": "job-1",
      "tool_call_id": "call-1",
      **({"turn_id": "turn-1"} if run_kind == "root" else {}),
      **refusal.to_continuation_fields(),
    }
    assert result["approval"]["state"] == "approved"
    assert child_hook.await_count == (1 if run_kind == "child" else 0)
    reissue.assert_not_awaited()
    located = await store.locate_request(approval_id=request.approval_id, tenant_storage_id="alice")
    assert located is not None and located.continuation_refusal == {
      "reason_code": refusal.reason_code, "message": refusal.message,
      "resolvable_by_retry": False,
    }

  asyncio.run(case())


@pytest.mark.parametrize("run_kind", ["root", "child"])
@pytest.mark.parametrize("status", ["delivered", "already_delivered"])
@pytest.mark.parametrize("previously_refused", [False, True])
def test_continuation_clears_only_a_recorded_refusal(
  run_kind: str, status: ContinueStatus, previously_refused: bool,
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request = await store.create(_request(tmp_path, session_id="job-1"))
    if previously_refused:
      refusal = _refusal()
      await store.record_continuation_refusal(
        approval_id=request.approval_id, reason_code=refusal.reason_code,
        message=refusal.message, resolvable_by_retry=False,
      )
    locator = await store.locate_request(
      approval_id=request.approval_id, tenant_storage_id="alice",
    )
    assert locator is not None
    clear = AsyncMock(wraps=store.clear_continuation_refusal)
    monkeypatch.setattr(store, "clear_continuation_refusal", clear)
    root_hook = AsyncMock(return_value=(
      RootContinueOutcome(status, "job-1", "turn-1", "call-1")
      if run_kind == "root" else RootContinueOutcome("not_root")
    ))
    result = await ApprovalContinuationOwner.continue_decided_approval(
      app_state=SimpleNamespace(
        root_continue_hook=root_hook,
        child_continue_hook=AsyncMock(return_value=ChildContinueOutcome(status, "job-1", "call-1")),
      ),
      locator=locator,
      request_record=request,
      tenant_storage_id="alice",
      store=store,
      policy=None,
      result={"approval": {"state": "approved"}},
      reissue_under_current_policy_generation=AsyncMock(),
    )
    assert result["continuation"]["status"] == status
    if previously_refused:
      clear.assert_awaited_once_with(request.approval_id)
    else:
      clear.assert_not_awaited()
    cleared = await store.locate_request(
      approval_id=request.approval_id, tenant_storage_id="alice",
    )
    assert cleared is not None and cleared.continuation_refusal is None

  asyncio.run(case())


@pytest.mark.parametrize("with_optional_fields", [False, True])
def test_commercial_refusal_event_round_trips(with_optional_fields: bool) -> None:
  event = CommercialReauthorizationRefusedEvent(
    approval_id="approval-1",
    reason_code="risk_unavailable",
    message="Your approval is saved.",
    workflow_state="started" if with_optional_fields else None,
    next_call={"method": "POST", "path": "/approve"} if with_optional_fields else None,
  )
  payload = event_to_dict(event)
  assert payload["type"] == "commercial_reauthorization_refused"
  assert payload["type"] in TYPED_EVENT_TYPES
  assert payload["ts"] > 0
  assert event_from_dict(payload) == event


@pytest.mark.parametrize("concurrent_winner", [False, True])
def test_production_live_queue_refusal_saves_vote_and_matching_replay_delivers_once(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, concurrent_winner: bool,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    policy = SingleUserApprovalPolicy(store=store)
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice", role="owner")
    route = bind_session_approval_route(session, store, policy)
    context = root_context(
      session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None,
    )
    admission = await record_root_turn_admission(store, admit_root_turn(
      context,
      execution=stub_capability_execution_resolver().resolve("session.driver"),
      tool_grant={"tool_ids": context.tool_ids, "withheld_tools": sorted(context.withheld)},
      approval_route=route,
    ))
    capture_root_turn(session, admission)
    session_log = SimpleNamespace(append=AsyncMock())
    session.agent_session_log = cast(Any, session_log)
    res = session.reserve_turn("chat")
    assert isinstance(res, SlotReservedOutcome)
    session.attach_turn(
      res.claim,
      SessionStream(
        event_log=EventLog(session_id=session.session_id), runner_task=None,
      ),
    )
    request = _request(tmp_path, session_id=session.session_id)
    await store.create(request)
    approval_task = asyncio.create_task(await_user_approval_via_pending_tools(
      session=session, append_event_fn=None, request=request,
      decision=PolicyApprovalDecision(outcome="request_user_approval", reason="Review"),
      nonce="nonce-real", resolved_qualifier="q", allow_persistent=False,
      log=logging.getLogger("test"),
    ))
    await asyncio.sleep(0)
    pending = session.pending_tools[request.approval_id]
    approval_queue = session.approval_queues[request.approval_id]
    assert pending["root_turn_id"] == admission.turn_id
    session_log.append.reset_mock()
    clear = AsyncMock(wraps=store.clear_continuation_refusal)
    monkeypatch.setattr(store, "clear_continuation_refusal", clear)
    refusal = _refusal()
    verifier = AsyncMock(return_value=(None, refusal))

    async def verify_without_approval_lock(**_kwargs: Any):
      lock = getattr(session, "_approval_resolution_locks")[request.approval_id]
      assert not lock.locked()
      return verifier.return_value

    verifier.side_effect = verify_without_approval_lock
    app_state = SimpleNamespace(commercial_resume_verifier=verifier)
    record_vote_typed = store.record_vote_typed

    async def save_vote(approval_id: str, vote: ApprovalVote, **kwargs: Any):
      if concurrent_winner:
        winner = replace(
          vote, vote_id=new_approval_id(),
          decided_at=vote.decided_at + timedelta(seconds=1),
        )
        await record_vote_typed(approval_id, winner, **kwargs)
      return await record_vote_typed(approval_id, vote, **kwargs)

    record_vote_spy = AsyncMock(side_effect=save_vote)
    monkeypatch.setattr(store, "record_vote_typed", record_vote_spy)
    resolve_spy = AsyncMock(wraps=policy.on_resolve)
    monkeypatch.setattr(policy, "on_resolve", resolve_spy)
    vote_args = {
      "target_session": session,
      "pending_entry": pending,
      "tool_call_id": request.tool_call_id,
      "nonce": "nonce-real",
      "decider_id": "alice",
      "decider_role": "owner",
      "caller_kind": "human",
      "decider_signed_in": True,
      "approved": True,
      "allow_tool_type": False,
      "reason": "Reviewed",
      "app_state": app_state,
      "authoritative_store": store,
      "authoritative_policy": policy,
    }
    result = await _record_vote_and_unblock(**vote_args)
    saved = await store.get(request.approval_id)
    assert saved is not None and saved.state == "approved"
    assert result["approval"]["state"] == "approved"
    assert result["continuation"] == {
      "status": "commercial_reauthorization_refused",
      "job_id": session.session_id,
      "turn_id": admission.turn_id,
      "tool_call_id": request.tool_call_id,
      **refusal.to_continuation_fields(),
    }
    assert approval_queue.empty()
    assert pending["status"] == "approval_pending"
    assert pending["continuation_refused"] is True
    assert not approval_task.done()
    clear.assert_not_awaited()
    verifier.assert_awaited_once_with(
      session=session, turn_id=admission.turn_id, job_id=session.session_id,
      approval_id=request.approval_id,
    )
    session_log.append.assert_awaited_once()
    assert session_log.append.await_args is not None
    refusal_event = event_from_dict(session_log.append.await_args.args[0])
    assert isinstance(refusal_event, CommercialReauthorizationRefusedEvent)
    assert refusal_event.approval_id == request.approval_id
    assert refusal_event.reason_code == refusal.reason_code
    assert refusal_event.message == refusal.message
    assert session.active_turn is not None
    assert session.active_turn.event_log.entries[-1].event == {
      "type": "error", "code": "commercial_reauthorization_refused",
      "error": refusal.message, "reason_code": refusal.reason_code,
      "workflow_state": refusal.workflow_state,
    }
    located = await store.locate_request(approval_id=request.approval_id, tenant_storage_id="alice")
    assert located is not None and located.continuation_refusal == {
      "reason_code": refusal.reason_code, "message": refusal.message, "resolvable_by_retry": False,
    }

    # A matching approve retries authority, not the saved decision.
    still_refused = await _record_vote_and_unblock(**vote_args)
    assert still_refused["outcome"] == "already_decided"
    assert still_refused["continuation"]["status"] == "commercial_reauthorization_refused"
    assert approval_queue.empty()
    assert not approval_task.done()
    clear.assert_not_awaited()
    verifier.return_value = (None, None)
    replay = await _record_vote_and_unblock(**vote_args)
    assert replay["outcome"] == "already_decided"
    assert replay["continuation"]["status"] == "delivered"
    assert await approval_task == {
      "approved": True, "allow_tool_type": False, "approval_id": request.approval_id,
    }
    assert pending["status"] == "approval_received"
    assert "continuation_refused" not in pending
    assert session.pending_tools == {}
    assert session.approval_queues == {}
    clear.assert_awaited_once_with(request.approval_id)
    assert approval_queue.empty()
    cleared = await store.locate_request(approval_id=request.approval_id, tenant_storage_id="alice")
    assert cleared is not None and cleared.continuation_refusal is None

    duplicate = await _record_vote_and_unblock(**vote_args)
    assert duplicate["outcome"] == "already_decided"
    assert approval_queue.empty()
    assert verifier.await_count == 3
    assert record_vote_spy.await_count == 1
    assert resolve_spy.await_count == (0 if concurrent_winner else 1)
    unchanged = await store.get(request.approval_id)
    assert unchanged is not None and unchanged.decided_at == saved.decided_at

  asyncio.run(case())


@pytest.mark.parametrize("with_verifier", [False, True])
def test_ordinary_production_live_approval_never_clears_a_refusal(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_verifier: bool,
) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    policy = SingleUserApprovalPolicy(store=store)
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice", role="owner")
    request = await store.create(_request(tmp_path, session_id=session.session_id))
    clear = AsyncMock(wraps=store.clear_continuation_refusal)
    monkeypatch.setattr(store, "clear_continuation_refusal", clear)
    verifier = AsyncMock(return_value=(None, None))
    task = asyncio.create_task(await_user_approval_via_pending_tools(
      session=session, append_event_fn=None, request=request,
      decision=PolicyApprovalDecision(outcome="request_user_approval", reason="Review"),
      nonce="nonce-real", resolved_qualifier="q", allow_persistent=False,
      log=logging.getLogger("test"),
    ))
    await asyncio.sleep(0)
    result = await _record_vote_and_unblock(
      target_session=session,
      pending_entry=session.pending_tools[request.approval_id],
      tool_call_id=request.tool_call_id,
      nonce="nonce-real",
      decider_id="alice",
      decider_role="owner",
      caller_kind="human",
      decider_signed_in=True,
      approved=True,
      allow_tool_type=False,
      reason="Reviewed",
      app_state=SimpleNamespace(commercial_resume_verifier=verifier if with_verifier else None),
      authoritative_store=store,
      authoritative_policy=policy,
    )
    assert result["approval"]["state"] == "approved"
    assert await task == {
      "approved": True, "allow_tool_type": False, "approval_id": request.approval_id,
    }
    clear.assert_not_awaited()
    assert verifier.await_count == (1 if with_verifier else 0)
    assert session.pending_tools == {}
    assert session.approval_queues == {}

  asyncio.run(case())


@pytest.mark.parametrize("job_id", ["job-1", None])
def test_autonomous_refusal_keeps_child_parked_and_outbox_uncommitted(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_id: str | None,
) -> None:
  async def case() -> None:
    audit = SimpleNamespace(emit_audit_for_lifecycle_event=AsyncMock())
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3", audit_emitter=cast(Any, audit))
    record = SimpleNamespace(
      task_id="bg-1", control_run_id="run-1", session_id="session-1",
      channel_id="b" * 64, owner_user_id="alice", channel="cli",
      state="awaiting_approval", proc=None, job_id=job_id,
      approval_continuation=None, resumed_as=[],
    )
    request = _request(tmp_path, session_id=record.session_id, run_id=record.control_run_id)
    await store.create(request)
    request = await store.record_vote_with_autonomous_delivery(
      request.approval_id,
      ApprovalVote(
        vote_id=new_approval_id(), approval_id=request.approval_id,
        decider_id="alice", decider_role="owner", decision="approved",
        decision_reason="Reviewed", decided_at=utc_now(),
        decider_signed_in=True,
      ),
      delivery=autonomous_approval_delivery_context(cast(Any, record), tool_call_id="call-1", nonce="nonce-1"),
    )
    delivery = await store.get_autonomous_approval_delivery(
      request.approval_id, tool_call_id="call-1", nonce="nonce-1",
    )
    assert delivery is not None and delivery["state"] == "pending"
    refusal = _refusal()
    verifier = AsyncMock()
    continued = ChildContinueOutcome(
      "commercial_reauthorization_refused",
      job_id=job_id or record.control_run_id, tool_call_id="call-1", refusal=refusal,
    )
    registry = SimpleNamespace(
      app_state=SimpleNamespace(commercial_resume_verifier=verifier),
      continue_approval=AsyncMock(return_value=continued),
      send_approval_decision=AsyncMock(),
    )
    pair = create_autonomous_approval_channel(authority=AutonomousApprovalChannelAuthority(
      launch_nonce="a" * 32, task_id=record.task_id,
      control_run_id=record.control_run_id, session_id=record.session_id,
      channel_id=record.channel_id,
    ))
    record.approval_channel = pair.parent
    record.approval_continuation = {"approval_id": request.approval_id}
    append = Mock(wraps=store.autonomous_approval_delivery_append_transaction)
    failure = AsyncMock(wraps=store.record_autonomous_approval_delivery_failure)
    monkeypatch.setattr(store, "autonomous_approval_delivery_append_transaction", append)
    monkeypatch.setattr(store, "record_autonomous_approval_delivery_failure", failure)
    try:
      outcome = await deliver_autonomous_approval_outbox(
        registry=cast(Any, registry), store=store, record=cast(Any, record), request_record=request,
        delivery=delivery, approval_id=request.approval_id, tool_call_id="call-1",
        nonce="nonce-1", approved=True, user_id="alice", channel="cli",
      )
      assert outcome is not None and outcome.status == "commercial_reauthorization_refused"
      assert outcome.refusal == refusal
      assert outcome.job_id == (job_id or record.control_run_id)
      verifier.assert_not_awaited()
      registry.continue_approval.assert_awaited_once_with(
        approval_id=request.approval_id, tenant_storage_id="alice",
      )
      registry.send_approval_decision.assert_not_awaited()
      failure.assert_not_awaited()
      append.assert_not_called()
      assert record.state == "awaiting_approval"
      assert record.resumed_as == []
      uncommitted = await store.get_autonomous_approval_delivery(
        request.approval_id, tool_call_id="call-1", nonce="nonce-1",
      )
      assert uncommitted is not None and uncommitted["state"] == "pending"
      assert uncommitted["attempt_count"] == delivery["attempt_count"]
    finally:
      pair.close()

  asyncio.run(case())


class _ReservationRisk:
  """Stub only Risk's HTTP boundary; retain the real signed client and verifier."""

  def __init__(self, authorization: VerifiedWorkAuthorization, reason_code: str | None) -> None:
    self.authorization = authorization
    self.reason_code = reason_code
    self.requests: list[dict[str, Any]] = []

  def post(self, url: str, *, content: bytes, headers: dict[str, str], timeout: float) -> httpx.Response:
    request = httpx.Request("POST", url, content=content, headers=headers)
    assert request.url.path == "/internal/commercial/live-reservation"
    assert headers["x-hank-request-signature"].startswith("v1=")
    authorization = self.authorization
    payload = json.loads(content)
    assert payload == {
      "environment": authorization.environment,
      "authorization_id": str(authorization.authorization_id),
      "workflow_run_id": str(authorization.workflow_run_id),
      "execution_context_id": str(authorization.execution_context_id),
      "reservation_id": str(authorization.reservation_id),
      "request_id": authorization.request_id,
      "session_id": authorization.session_id,
    }
    self.requests.append(payload)
    return httpx.Response(200, request=request, json={
      "environment": authorization.environment,
      "reservation_id": str(authorization.reservation_id),
      "workflow_run_id": str(authorization.workflow_run_id),
      "live": self.reason_code is None,
      "workflow_state": "started",
      "reservation_state": "reserved",
      "reason_code": self.reason_code,
      "usable_until": datetime(2030, 1, 1, tzinfo=timezone.utc).isoformat(),
    })


def _commercial_autonomous_runtime(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  record: AutonomousTask,
  *,
  reason_code: str | None,
  bind_authority: bool = True,
) -> tuple[CommercialGatewayRuntime, _ReservationRisk]:
  key = Ed25519PrivateKey.generate().public_key().public_bytes(
    Encoding.PEM, PublicFormat.SubjectPublicKeyInfo,
  ).decode()
  trust_path = tmp_path / "commercial-trust.json"
  trust_path.write_text(json.dumps({
    "schema_version": 1,
    "environment": "dev",
    "claim_public_keys": {"claim-key-1": key},
    "work_authorization_public_keys": {"work-key-1": key},
    "work_authorization_retired_at": {"work-key-1": None},
    "manifest_versions": ["manifest-v1"],
    "payer_policy_versions": ["payer-v1"],
    "budget_policy_versions": ["budget-v1"],
    "shadow_rate_versions": ["rates-v1"],
    "work_manifest_version": "manifest-v1",
    "capability_required_scopes": {"portfolio.review": ["portfolio.read"]},
    "capability_allowed_operations": {"portfolio.review": ["messages.create"]},
    "primary_provider": "anthropic",
    "primary_operation": "messages.create",
    "primary_capability_id": "portfolio.review",
    "primary_profile": "analyst",
    "allowed_channels": ["cli"],
    "commercial_mcp_servers": ["portfolio-trades-mcp"],
  }), encoding="utf-8")
  trust_path.chmod(0o600)
  runtime = build_commercial_gateway_runtime({
    "COMMERCIAL_GATEWAY_ENABLED": "true",
    "COMMERCIAL_ENVIRONMENT": "dev",
    "COMMERCIAL_GATEWAY_TRUST_CONFIG_PATH": str(trust_path),
    "COMMERCIAL_GATEWAY_SERVICE_HMAC_SECRET": "s" * 32,
    "COMMERCIAL_GATEWAY_SERVICE_KEY_ID": "gateway-test-1",
    "COMMERCIAL_RISK_BASE_URL": "https://risk.internal.example",
    "COMMERCIAL_STATE_DIR": str(tmp_path / "commercial"),
    "USER_DATA_DIR": str(tmp_path / "data"),
  })
  assert runtime is not None and runtime.consumption_store is not None
  now = int(datetime.now(timezone.utc).timestamp())
  authorization = VerifiedWorkAuthorization(
    schema_version=3, key_id="work-key-1", token_sha256="sha256:" + "a" * 64,
    authorization_id=UUID("11111111-1111-4111-8111-111111111111"),
    environment="dev",
    execution_context_id=UUID("22222222-2222-4222-8222-222222222222"),
    workflow_run_id=UUID("33333333-3333-4333-8333-333333333333"),
    workflow_attempt_group_id=UUID("33333333-3333-4333-8333-333333333333"),
    workflow_attempt_number=1, retry_of_workflow_run_id=None,
    workflow_attempt_kind="initial", primary_inference_observability="hank_metered",
    funding_route_id=UUID("44444444-4444-4444-8444-444444444444"),
    provider="anthropic", billing_mode="metered",
    reservation_id=UUID("55555555-5555-4555-8555-555555555555"),
    operation="messages.create", capability_id="portfolio.review",
    request_id=record.control_run_id, session_id=record.session_id,
    issued_at=now, expires_at=now + 120,
    credential_principal="service", reserved_spend_microusd=1_000_000,
  )
  claim = VerifiedCommercialClaim(
    schema_version=1, key_id="claim-key-1", subject=f"user:{record.owner_user_id}",
    environment="dev", surface="hp1",
    commercial_account_id=UUID("66666666-6666-4666-8666-666666666666"),
    agreement_id=UUID("77777777-7777-4777-8777-777777777777"),
    agreement_terms_revision=2, offer_code="hp1_pro", effective_scopes=("portfolio.read",),
    entitlement_revision=42, payer_policy_version="payer-v1", budget_policy_version="budget-v1",
    shadow_rate_version="rates-v1", manifest_version="manifest-v1",
    authorized_work_start_deadline=now + 300, usage_accept_until=now + 3600,
    issued_at=now, expires_at=now + 300, context_id=authorization.execution_context_id,
  )
  monkeypatch.setattr(runtime.consumption_store, "_clock", lambda: datetime.fromtimestamp(
    now + 1, timezone.utc,
  ))
  work_start = CommercialWorkStartContext(
    authorization=authorization, claim=claim,
    consumption=runtime.consumption_store.attach_once(authorization),
  )
  record.commercial_billing_mode = runtime.record_autonomous_launch_start(
    control_run_id=record.control_run_id, task_id=record.task_id, session_id=record.session_id,
    work_start=work_start if bind_authority else None,
    inherited_billing_mode=None if bind_authority else "metered",
  )
  assert record.commercial_billing_mode == "metered"
  risk = _ReservationRisk(authorization, reason_code)
  runtime.authority_client = HttpCommercialAuthorityClient(
    base_url="https://risk.internal.example", environment="dev",
    key_id="gateway-test-1", secret=b"s" * 32, post=risk.post,
  )
  return runtime, risk


def _autonomous_approval_registry(
  tmp_path: Path,
) -> tuple[AutonomousRegistry, AutonomousTask, SQLiteApprovalStore]:
  audit = SimpleNamespace(emit_audit_for_lifecycle_event=AsyncMock())
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3", audit_emitter=cast(Any, audit))
  write_v6_manifest(
    tmp_path, "bg_1", control_run_id="run-1", channel="cli",
    mode="once", skill=None, context=None,
  )
  registry = AutonomousRegistry(
    api_dir=Path(__file__).resolve().parents[3] / "api", log_dir=tmp_path,
    approval_store=store, approval_policy=SingleUserApprovalPolicy(store=store),
  )
  record = registry.run_for_task("bg_1")
  assert record is not None
  return registry, record, store


def _autonomous_approval_app(
  registry: AutonomousRegistry,
  store: SQLiteApprovalStore,
  runtime: CommercialGatewayRuntime | None,
) -> tuple[FastAPI, dict[str, str]]:
  app = FastAPI()
  sessions = SessionStore(ttl=3600)
  owner = sessions.create_session(
    api_key_hash="test", user_id="alice", owner_user_id="alice", role="owner", kind="control",
  )
  owner.channel = "cli"
  owner.caller_kind = "human"
  owner.signed_in_person = True
  auth = AuthManager("commercial-approval-test-secret-0123456789", set(), sessions)
  headers = {"Authorization": f"Bearer {auth.issue_token(owner)}"}
  app.state.auth = auth
  app.state.gateway_approval_store = store
  app.state.gateway_approval_policy = SingleUserApprovalPolicy(store=store)
  app.state.subprocess_registry = registry
  app.state.commercial_gateway_runtime = runtime
  app.state.commercial_resume_verifier = (
    runtime.verify_resumed_turn_reservation if runtime is not None else None
  )
  registry.app_state = app.state

  async def root_continue(_request: Any) -> RootContinueOutcome:
    return RootContinueOutcome("not_root", None, None, None)

  async def child_continue(request: Any) -> ChildContinueOutcome:
    outcome = await registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id=request.tenant_storage_id,
    )
    assert outcome is not None
    return outcome

  app.state.root_continue_hook = root_continue
  app.state.child_continue_hook = child_continue
  app.include_router(
    build_approvals_router(auth=auth, autonomous_registry=registry), prefix="/api/control",
  )

  @app.post("/chat/tool-approval")
  async def chat_approval(request: Request, payload: ToolApprovalRequest) -> JSONResponse:
    return await tool_approval_response(
      request, payload, auth=auth, record_vote_and_unblock=_record_vote_and_unblock,
    )

  return app, headers


@pytest.mark.parametrize("contained", [False, True])
def test_real_autonomous_inbox_and_drainer_wait_for_risk_then_deliver_once(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contained: bool,
) -> None:
  async def case() -> None:
    registry, record, store = _autonomous_approval_registry(tmp_path)
    runtime, risk = _commercial_autonomous_runtime(
      tmp_path, monkeypatch, record, reason_code="reservation_window_expired",
    )
    record.state = "approval_pending"
    record.launch_nonce = "a" * 32
    request = await store.create(_request(
      tmp_path, session_id=record.session_id, run_id=record.control_run_id,
    ))
    event = {
      "type": "tool_approval_request", "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id, "nonce": "nonce-1",
      "tool_name": request.tool_name, "tool_input": request.tool_args_redacted,
      "allow_persistent_approval": False,
    }
    if contained:
      event["task_id"] = "contained-child-1"
      event["sub_agent_id"] = "contained-child-1"
    record.event_lines = [event]
    pair = create_autonomous_approval_channel(authority=AutonomousApprovalChannelAuthority(
      launch_nonce=record.launch_nonce, task_id=record.task_id,
      control_run_id=record.control_run_id, session_id=record.session_id,
      channel_id=record.channel_id,
    ))
    record.approval_channel = pair.parent
    app, headers = _autonomous_approval_app(registry, store, runtime)
    drainer = AutonomousApprovalDeliveryCoordinator(
      store=store, registry=registry, app_state=app.state,
    )
    app.state.autonomous_approval_delivery_coordinator = drainer
    clear = AsyncMock(wraps=store.clear_continuation_refusal)
    monkeypatch.setattr(store, "clear_continuation_refusal", clear)
    path = f"/api/control/runs/{record.control_run_id}/approvals/{request.approval_id}"

    async def assert_parked() -> None:
      assert pair.parent.decisions_sent == 0
      row = await store.get_autonomous_approval_delivery(
        request.approval_id, tool_call_id=request.tool_call_id, nonce="nonce-1",
      )
      assert row is not None and row["state"] == "pending"
      assert row["attempt_count"] == 0
      assert row["last_error"] is None and row["quarantined_at"] is None
      assert not record.approval_delivery_quarantined
      locator = await store.locate_request(
        approval_id=request.approval_id, tenant_storage_id="alice",
      )
      assert locator is not None and locator.continuation_refusal is not None
      assert locator.continuation_refusal["reason_code"] == "reservation_window_expired"
      clear.assert_not_awaited()

    try:
      async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        first = await client.post(path, headers=headers, json={"approved": True})
        assert first.status_code == 200, first.text
        assert first.json()["continuation"]["status"] == "commercial_reauthorization_refused"
        assert first.json()["continuation"]["reason_code"] == "reservation_window_expired"
        await assert_parked()
        assert len(risk.requests) == 1
        assert await drainer.drain_once() == 1
        assert await drainer.drain_once() == 1
        await assert_parked()
        assert len(risk.requests) == 1
        assert drainer.fatal_error is None

        risk.reason_code = None
        resumed = await client.post(path, headers=headers, json={"approved": True})
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["outcome"] == "already_decided"
        assert pair.parent.decisions_sent == 1
        received = await asyncio.to_thread(pair.child.receive)
        assert received.decision.approval_id == request.approval_id
        assert received.decision.approved and not received.duplicate
        clear.assert_awaited_once_with(request.approval_id)
        locator = await store.locate_request(
          approval_id=request.approval_id, tenant_storage_id="alice",
        )
        assert locator is not None and locator.continuation_refusal is None
        published = await store.get_autonomous_approval_delivery(
          request.approval_id, tool_call_id=request.tool_call_id, nonce="nonce-1",
        )
        assert published is not None and published["state"] == "published"
        assert published["attempt_count"] == 1 and published["quarantined_at"] is None
        duplicate = await client.post(path, headers=headers, json={"approved": True})
        assert duplicate.status_code == 200, duplicate.text
        assert pair.parent.decisions_sent == 1
        assert len(risk.requests) == 2
        clear.assert_awaited_once()
    finally:
      await drainer.shutdown()
      pair.close()

  asyncio.run(case())


@pytest.mark.parametrize("door", ["chat", "control"])
@pytest.mark.parametrize("reason_code", ["reservation_window_expired", "reservation_not_found"])
def test_real_parked_autonomous_both_doors_refuse_before_successor_start(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, reason_code: str,
) -> None:
  async def case() -> None:
    registry, record, store = _autonomous_approval_registry(tmp_path)
    runtime, risk = _commercial_autonomous_runtime(
      tmp_path, monkeypatch, record, reason_code="reservation_window_expired",
      bind_authority=reason_code != "reservation_not_found",
    )
    request = await store.create(_request(
      tmp_path, session_id=record.session_id, run_id=record.control_run_id,
    ))
    await store.record_executable_binding(
      approval_id=request.approval_id, job_id=record.task_id,
      tool_call_id=request.tool_call_id, nonce="nonce-1", tenant_storage_id="alice",
      tool_name=request.tool_name, prepared_call=PreparedToolCall({"ticker": "AAPL"}),
      dispatch_context={"call_index": 0, "registry_scope": {"scope_type": "none"}},
      credential_generation_ref=None,
    )
    record.state = "awaiting_approval"
    record.approval_continuation = {
      "approval_id": request.approval_id, "session_log_path": str(tmp_path / "session.jsonl"),
      "pack_cursor": None,
    }
    app, headers = _autonomous_approval_app(registry, store, runtime)
    start = AsyncMock()
    monkeypatch.setattr(registry, "start", start)
    if door == "chat":
      path = "/chat/tool-approval"
      payload = {"tool_call_id": request.tool_call_id, "nonce": "nonce-1", "approved": True}
    else:
      path = f"/api/control/runs/{record.control_run_id}/approvals/{request.approval_id}"
      payload = {"approved": True}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      for _ in range(2):
        response = await client.post(path, headers=headers, json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["approval"]["state"] == "approved"
        assert response.json()["continuation"]["status"] == "commercial_reauthorization_refused"
        assert response.json()["continuation"]["reason_code"] == reason_code
        start.assert_not_awaited()
        assert record.state == "awaiting_approval" and record.resumed_as == []
        locator = await store.locate_request(
          approval_id=request.approval_id, tenant_storage_id="alice",
        )
        assert locator is not None and locator.continuation_refusal is not None
        assert locator.continuation_refusal["reason_code"] == reason_code
    assert len(risk.requests) == (0 if reason_code == "reservation_not_found" else 2)

  asyncio.run(case())


@pytest.mark.parametrize("with_runtime", [False, True])
def test_ordinary_autonomous_control_approval_never_clears_continuation_refusal(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_runtime: bool,
) -> None:
  async def case() -> None:
    registry, record, store = _autonomous_approval_registry(tmp_path)
    runtime = None
    if with_runtime:
      runtime, _risk = _commercial_autonomous_runtime(tmp_path, monkeypatch, record, reason_code=None)
    record.state = "approval_pending"
    record.launch_nonce = "a" * 32
    request = await store.create(_request(
      tmp_path, session_id=record.session_id, run_id=record.control_run_id,
    ))
    record.event_lines = [{
      "type": "tool_approval_request", "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id, "nonce": "nonce-1", "tool_name": request.tool_name,
    }]
    pair = create_autonomous_approval_channel(authority=AutonomousApprovalChannelAuthority(
      launch_nonce=record.launch_nonce, task_id=record.task_id,
      control_run_id=record.control_run_id, session_id=record.session_id, channel_id=record.channel_id,
    ))
    record.approval_channel = pair.parent
    app, headers = _autonomous_approval_app(registry, store, runtime)
    clear = AsyncMock(wraps=store.clear_continuation_refusal)
    monkeypatch.setattr(store, "clear_continuation_refusal", clear)
    try:
      async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for _ in range(2):
          response = await client.post(
            f"/api/control/runs/{record.control_run_id}/approvals/{request.approval_id}",
            headers=headers, json={"approved": True},
          )
          assert response.status_code == 200, response.text
          assert response.json()["approval"]["state"] == "approved"
          clear.assert_not_awaited()
        assert pair.parent.decisions_sent == 1
    finally:
      pair.close()

  asyncio.run(case())



def test_denied_autonomous_ask_delivers_when_metered_authority_row_is_missing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  import sqlite3

  async def case() -> None:
    registry, record, store = _autonomous_approval_registry(tmp_path)
    runtime, risk = _commercial_autonomous_runtime(
      tmp_path, monkeypatch, record, reason_code="reservation_window_expired",
    )
    assert runtime.consumption_store is not None
    with sqlite3.connect(runtime.consumption_store.path) as conn:
      conn.execute("DELETE FROM commercial_turn_authority_bindings")
    record.state = "approval_pending"
    record.launch_nonce = "d" * 32
    request = await store.create(_request(
      tmp_path, session_id=record.session_id, run_id=record.control_run_id,
    ))
    record.event_lines = [{
      "type": "tool_approval_request", "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id, "nonce": "nonce-deny-1",
      "tool_name": request.tool_name, "tool_input": request.tool_args_redacted,
      "allow_persistent_approval": False,
    }]
    pair = create_autonomous_approval_channel(authority=AutonomousApprovalChannelAuthority(
      launch_nonce=record.launch_nonce, task_id=record.task_id,
      control_run_id=record.control_run_id, session_id=record.session_id,
      channel_id=record.channel_id,
    ))
    record.approval_channel = pair.parent
    app, headers = _autonomous_approval_app(registry, store, runtime)
    try:
      async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        denied = await client.post(
          f"/api/control/runs/{record.control_run_id}/approvals/{request.approval_id}",
          headers=headers, json={"approved": False},
        )
        assert denied.status_code == 200, denied.text
        assert denied.json()["approval"]["state"] == "denied"
        assert "continuation" not in denied.json()
        assert pair.parent.decisions_sent == 1
        received = await asyncio.to_thread(pair.child.receive)
        assert received.decision.approval_id == request.approval_id
        assert received.decision.approved is False
        assert risk.requests == []
        published = await store.get_autonomous_approval_delivery(
          request.approval_id, tool_call_id=request.tool_call_id, nonce="nonce-deny-1",
        )
        assert published is not None and published["state"] == "published"
    finally:
      pair.close()

  asyncio.run(case())

@pytest.mark.parametrize("billing_mode", [None, "unmetered", "byok", "metered"])
def test_autonomous_billing_mode_survives_manifest_rehydration(
  tmp_path: Path, billing_mode: Literal["unmetered", "byok", "metered"] | None,
) -> None:
  registry, record, _store = _autonomous_approval_registry(tmp_path)
  record.commercial_billing_mode = billing_mode
  assert registry._write_task_manifest(record)
  restored = AutonomousRegistry(api_dir=registry._api_dir, log_dir=tmp_path).run_for_task(record.task_id)
  assert restored is not None and restored.commercial_billing_mode == billing_mode


@pytest.mark.parametrize("billing_mode", ["unknown", 1, [], {}])
def test_autonomous_manifest_refuses_invalid_billing_mode(tmp_path: Path, billing_mode: Any) -> None:
  write_v6_manifest(tmp_path, "bg_1", commercial_billing_mode=billing_mode)
  registry = AutonomousRegistry(api_dir=Path(__file__).resolve().parents[3] / "api", log_dir=tmp_path)
  assert registry.run_for_task("bg_1") is None
  declined = registry.declined_run_for_owner("bg_1", "alice")
  assert declined is not None and "commercial_billing_mode" in declined.reason
