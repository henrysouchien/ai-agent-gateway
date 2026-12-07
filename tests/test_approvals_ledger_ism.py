"""Module tests reproducing and verifying w-0af2a2 (Approvals ledger ISM findings F1, F2, F3, F5)."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_gateway.approval_notifications import ApprovalNotificationDestination
from agent_gateway.approval_policy import (
  ApprovalRequest,
  ApprovalVote,
  PersistentGrant,
  new_approval_id,
  utc_now,
)
from agent_gateway.approval_store import (
  CanonicalPreparedToolCall,
  SQLiteApprovalStore,
)
from agent_gateway.approvals import _cancel_pending_approval_and_unblock
from agent_gateway.session import SessionStore
from agent_gateway.single_user_policy import SingleUserApprovalPolicy
from api.runtime_approval_service import RuntimeApprovalService


def _make_request(
  *,
  approval_id: str | None = None,
  tool_call_id: str = "tc-1",
  user_id: str = "101",
  session_id: str = "sess-1",
  state: str = "created",
) -> ApprovalRequest:
  now = utc_now()
  return ApprovalRequest(
    approval_id=approval_id or new_approval_id(),
    tool_call_id=tool_call_id,
    parent_approval_id=None,
    approval_chain_id=new_approval_id(),
    user_id=user_id,
    profile="default",
    request_id="req-1",
    run_id="run-1",
    session_id=session_id,
    channel="excel",
    tool_name="update_model",
    tool_class="external_write",
    args_hash="a" * 64,
    tool_args_redacted={},
    reason="test",
    blast_radius_summary="update model",
    skill=None,
    state=state,  # type: ignore[arg-type]
    state_version=0,
    requested_at=now,
    decided_at=None,
    expires_at=None,
    decider_id=None,
    decider_role=None,
    decision=None,
    decision_reason=None,
    policy_id="single-user",
    policy_version="1",
    policy_bundle_hash="b" * 64,
    approval_constraint="standard",
  )


def test_f1_reissue_clears_previous_voters_identity_fields(tmp_path: Path) -> None:
  """F1b: Re-issuing an approved-but-unexecuted parked root ask must clear ALL voter identity fields."""
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")

  async def go() -> ApprovalRequest:
    gen1 = await store.record_policy_generation(
      policy_id="single-user", policy_version="1", policy_bundle_hash="1" * 64, make_current=True,
    )
    req = _make_request(state="created")
    await store.create(req)
    await store.record_root_turn(
      job_id="job-1", turn_id="turn-1", tenant_storage_id="101",
      capability_bind={"provider": "anthropic"}, credential_generation_ref=None,
      effective_grant={"role": "owner"}, research_binding=None,
      selection_snapshot={"model": "sonnet"}, approval_route_kind="local",
      policy_generation_ref=gen1.generation_ref,
    )
    nonce = await store.park_executable_binding(
      approval_id=req.approval_id, job_id="job-1", tool_call_id=req.tool_call_id,
      nonce="nonce-1", tenant_storage_id="101", tool_name=req.tool_name,
      prepared_call=CanonicalPreparedToolCall(prepared_input={"a": 1}, exact_backend="local"),
      dispatch_context={"session_id": req.session_id}, credential_generation_ref=None,
    )
    await store.link_root_turn_executable_binding(
      approval_id=req.approval_id, job_id="job-1", turn_id="turn-1",
      tool_call_id=req.tool_call_id, nonce=nonce, tenant_storage_id="101",
    )
    pending = await store.transition_state(req.approval_id, "pending_user", expected_state_version=0)
    await store.record_vote(
      pending.approval_id,
      ApprovalVote(
        vote_id=new_approval_id(),
        approval_id=pending.approval_id,
        decider_id="101",
        decider_role="owner",
        decision="approved",
        decision_reason="looks good",
        decided_at=utc_now(),
        caller_kind="human",
        decider_signed_in=True,
        decider_connection_id=None,
        approval_grade="session",
        decider_sign_in_method="google",
        decider_signed_in_at="1700000000",
        decider_surface="excel",
      ),
    )
    gen2 = await store.record_policy_generation(
      policy_id="single-user", policy_version="2", policy_bundle_hash="2" * 64, make_current=True,
    )
    successor, _new_nonce, _new_turn_id, created = await store.reissue_parked_approval(
      approval_id=pending.approval_id, job_id="job-1", tool_call_id=req.tool_call_id,
      nonce=nonce, turn_id="turn-1", tenant_storage_id="101", generation=gen2,
    )
    assert created is True
    loaded = await store.get(successor.approval_id)
    assert loaded is not None
    return loaded

  successor = asyncio.run(go())
  assert successor.state == "pending_user"
  assert successor.decider_id is None
  assert successor.decider_role is None
  assert successor.decider_caller_kind is None
  assert successor.decider_signed_in is None
  assert successor.decider_connection_id is None
  assert successor.approval_grade is None
  assert successor.decider_sign_in_method is None
  assert successor.decider_signed_in_at is None
  assert successor.decider_surface is None


def test_f1_atomic_first_park_prevents_stranded_created_ask(tmp_path: Path) -> None:
  """F1a: First park commits binding, root link, and pending_user atomically so no created ask is stranded."""
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")

  async def go() -> tuple[ApprovalRequest, str]:
    gen1 = await store.record_policy_generation(
      policy_id="single-user", policy_version="1", policy_bundle_hash="1" * 64, make_current=True,
    )
    req = _make_request(state="created")
    await store.create(req)
    await store.record_root_turn(
      job_id="job-1", turn_id="turn-1", tenant_storage_id="101",
      capability_bind={"provider": "anthropic"}, credential_generation_ref=None,
      effective_grant={"role": "owner"}, research_binding=None,
      selection_snapshot={"model": "sonnet"}, approval_route_kind="local",
      policy_generation_ref=gen1.generation_ref,
    )
    return await store.park_root_call_pending(
      approval_id=req.approval_id,
      job_id="job-1",
      tool_call_id=req.tool_call_id,
      nonce="nonce-atomic",
      tenant_storage_id="101",
      tool_name=req.tool_name,
      prepared_call=CanonicalPreparedToolCall(prepared_input={"a": 1}, exact_backend="local"),
      dispatch_context={"session_id": req.session_id},
      credential_generation_ref=None,
      turn_id="turn-1",
      expected_state_version=req.state_version,
      expires_at=utc_now() + timedelta(minutes=5),
    )

  published, nonce = asyncio.run(go())
  assert published.state == "pending_user"
  assert nonce == "nonce-atomic"


def test_f2_notification_processing_crash_recovers_instead_of_stranding(tmp_path: Path) -> None:
  """F2: A crash after claiming a notification row must not strand rows forever in processing."""
  db_path = tmp_path / "approvals.sqlite3"
  sent: list[str] = []

  def _destinations(_req: ApprovalRequest) -> list[ApprovalNotificationDestination]:
    return [
      ApprovalNotificationDestination(channel="email", destination="a@example.com"),
      ApprovalNotificationDestination(channel="telegram", destination="12345"),
    ]

  async def _crash_on_first(row: dict[str, Any]) -> None:
    raise KeyboardInterrupt("simulated abrupt process exit during first send")

  store1 = SQLiteApprovalStore(
    db_path,
    notification_destination_resolver=_destinations,
    notification_sender=_crash_on_first,
  )

  async def phase1() -> str:
    req = _make_request(state="created")
    await store1.create(req)
    pending = await store1.transition_state(req.approval_id, "pending_user", expected_state_version=0)
    await store1.enqueue_pending_approval_notification(pending)
    with pytest.raises(KeyboardInterrupt):
      await store1.deliver_pending_approval_notifications(limit=10)
    return pending.approval_id

  approval_id = asyncio.run(phase1())

  async def _succeed(row: dict[str, Any]) -> None:
    sent.append(f"{row['channel']}:{row['destination']}")

  # Simulate process restart with a fresh SQLiteApprovalStore on the same DB.
  store2 = SQLiteApprovalStore(
    db_path,
    notification_destination_resolver=_destinations,
    notification_sender=_succeed,
  )

  async def phase2() -> tuple[list[dict[str, Any]], int, dict[str, Any] | None]:
    # Second destination was never even attempted before crash — must still be deliverable!
    delivered = await store2.deliver_pending_approval_notifications(limit=10)
    # First destination was abandoned mid-send — must be recoverable as failed_retryable, not stranded.
    await store2.maintain_pending()
    outbox = await store2.list_approval_notification_outbox(approval_id)
    projection = await store2.get_approval_notification_projection(approval_id)
    return outbox, delivered, projection

  outbox, delivered, projection = asyncio.run(phase2())
  states = {f"{row['channel']}:{row['destination']}": row["state"] for row in outbox}
  assert delivered >= 1, f"second unsent row was stranded: states={states}"
  assert "processing" not in states.values(), f"abandoned processing row stayed stranded: {states}"
  assert projection is not None and projection.get("state") != "pending", projection


def test_f3_pending_only_chat_cancel_does_not_fence_winning_approval(tmp_path: Path) -> None:
  """F3: A losing pending-only chat cancel must not fence the winning approval's grants."""
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  policy = SingleUserApprovalPolicy(store=store)
  session = SessionStore(ttl=3600).create_session(api_key_hash="h", user_id="101", role="owner")
  session.channel = "excel"
  session.signed_in_person = True

  async def go() -> tuple[dict[str, Any], bool]:
    from dataclasses import replace as dc_replace
    req = dc_replace(_make_request(session_id=session.session_id, state="created"), persistent_grant_scope="scope-1")
    await store.create(req)
    pending = await store.transition_state(req.approval_id, "pending_user", expected_state_version=0)
    # Concurrent vote wins BEFORE chat cancel executes:
    await store.record_vote(
      pending.approval_id,
      ApprovalVote(
        vote_id=new_approval_id(),
        approval_id=pending.approval_id,
        decider_id="101",
        decider_role="owner",
        decision="approved",
        decision_reason="approved before cancel",
        decided_at=utc_now(),
        caller_kind="human",
        decider_signed_in=True,
        approval_grade="session",
        decider_sign_in_method="google",
        decider_surface="excel",
      ),
    )
    cancel_result = await _cancel_pending_approval_and_unblock(
      target_session=session,
      pending_entry={"approval_id": pending.approval_id, "nonce": "n1"},
      tool_call_id=pending.tool_call_id,
      nonce="n1",
      decider_id="101",
      decider_role="owner",
      reason="turn cancelled",
      app_state=SimpleNamespace(),
      authoritative_store=store,
      authoritative_policy=policy,
      expected_owner_user_id=pending.user_id,
      expected_request_id=pending.request_id,
      expected_run_id=pending.run_id,
      expected_session_id=session.session_id,
      expected_channel=pending.channel,
      release_queue=False,
      fence_if_decided=False,
    )
    # Winning approval must still be allowed to mint a grant (not fenced by losing cancel):
    grant = PersistentGrant(
      grant_id=new_approval_id(),
      user_id="101",
      tool_name=pending.tool_name,
      scope_hint="scope-1",
      args_predicate=None,
      granted_at=utc_now(),
      expires_at=utc_now() + timedelta(hours=1),
      revoked_at=None,
      granted_via_approval_id=pending.approval_id,
      policy_id="single-user",
    )
    await store.create_persistent_grant(grant)
    found = await store.find_persistent_grant(
      user_id="101", tool_name=pending.tool_name, scope_hint="scope-1",
    )
    return cancel_result, found is not None

  result, grant_minted = asyncio.run(go())
  assert result["transitioned"] is False
  assert grant_minted is True


def test_f5_placed_maintenance_advances_prepared_reconciliation_cursor(tmp_path: Path) -> None:
  """F5: RuntimeApprovalService._maintain_once must preserve prepared_cursor across ticks."""
  import hashlib
  from agent_gateway.prepared_business_model_store import (
    PreparedBusinessModelChange,
    PreparedBusinessModelLifecycle,
  )

  service = RuntimeApprovalService(
    services_root=tmp_path / "services",
    audit_hmac_secret=b"s" * 32,
    audit_hmac_key_id="k1",
  )

  async def go() -> str:
    slot = service._slot("101")
    slot.subsystem = service._compose("101")
    store = slot.subsystem.store
    payload_bytes = b"{}"
    payload_digest = hashlib.sha256(payload_bytes).hexdigest()
    # Create 101 prepared plans: first 100 stay pending_user, 101st is approved.
    target_locator = ""
    for i in range(101):
      req = _make_request(tool_call_id=f"tc-{i:03d}", state="created")
      await store.create(req)
      pending = await store.transition_state(req.approval_id, "pending_user", expected_state_version=0)
      locator = f"loc-{i:03d}"
      digest = hashlib.sha256(locator.encode("utf-8")).hexdigest()
      await store.insert_or_verify_prepared_business_model_change(
        PreparedBusinessModelChange(
          schema_version="prepared-business-model-change.v1",
          caller_kind="human",
          user_scope="101",
          idempotency_locator=locator,
          intent_digest=digest,
          prepared_payload=payload_bytes,
          change_set_id=digest,
          change_hash=digest,
          base_vector_hash=digest,
          prepared_payload_digest=payload_digest,
          lifecycle=PreparedBusinessModelLifecycle.PENDING,
          created_at=utc_now().isoformat(),
          approval_id=pending.approval_id,
          approval_chain_id=pending.approval_chain_id,
        )
      )
      if i == 100:
        target_locator = locator
        await store.record_vote(
          pending.approval_id,
          ApprovalVote(
            vote_id=new_approval_id(),
            approval_id=pending.approval_id,
            decider_id="101",
            decider_role="owner",
            decision="approved",
            decision_reason="ok",
            decided_at=utc_now(),
            caller_kind="human",
            decider_signed_in=True,
            approval_grade="session",
            decider_sign_in_method="google",
            decider_surface="excel",
          ),
        )
    # Two ticks of _maintain_once: page 1 scans first 100, page 2 must advance cursor to 101st!
    await service._maintain_once()
    await service._maintain_once()
    plan = await store.get_prepared_business_model_change(
      caller_kind="human", user_scope="101", idempotency_locator=target_locator,
    )
    assert plan is not None
    return plan.lifecycle.value

  lifecycle = asyncio.run(go())
  assert lifecycle == "AUTHORIZED"
