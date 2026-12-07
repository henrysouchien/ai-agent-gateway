"""Unmocked Wave 7 outer-entrypoint & SQLite proofs for w-7d6211 (P1-P5, P7)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from agent_gateway.approval_route import DurableLocalApprovalRoute
from agent_gateway.approval_store import CanonicalPreparedToolCall, SQLiteApprovalStore
from agent_gateway.approvals import ApprovalActionError, _cancel_pending_approval_and_unblock
from agent_gateway.tool_dispatcher_approval_lifecycle import (
  run_approval_lifecycle,
)
from test_approvals_ledger_ism import _make_request


@pytest.mark.asyncio
async def test_p1_resume_parked_ask_does_not_rerun_policy_or_update_request(tmp_path: Path):
  """P1: resuming a parked ask calls store.resume_parked_ask and skips policy re-evaluation."""
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite")
  req = _make_request()
  admitted = await store.admit_ask(
    req,
    target_state="pending_user",
    nonce="nonce-parked-1",
  )
  assert admitted.status == "admitted"
  assert admitted.request is not None
  parked = admitted.request

  policy_called = False

  async def _forbid_policy(*a, **kw):
    nonlocal policy_called
    policy_called = True
    raise AssertionError("policy must not be re-run when resuming a parked ask")

  seen_nonce: list[str] = []

  from dataclasses import replace
  from test_approval_vote_lifecycle import _vote

  async def _fake_wait(request, decision, *, nonce, **kw):
    seen_nonce.append(nonce)
    vote = replace(
      _vote(request.approval_id),
      decider_id=request.user_id,
      approval_grade="action",
    )
    updated = await store.record_vote(request.approval_id, vote)
    return {"approved": True, "allow_tool_type": False, "request": updated}

  class _DummyPolicy:
    async def on_resolve(self, *, request):
      pass

  from agent_gateway.approval_policy import RunContext
  from agent_gateway.registry_scope import RegistryScope
  from agent_gateway.session import SessionStore

  session = SessionStore(ttl=3600).create_session(
    api_key_hash="h", user_id=parked.user_id, role="owner"
  )
  route = DurableLocalApprovalRoute(store, _DummyPolicy(), session)
  run_ctx = RunContext(
    user_id=parked.user_id,
    request_id=parked.request_id,
    session_id=parked.session_id,
    run_id=parked.run_id or "run-1",
    profile="analyst",
    channel=parked.channel,
    registry_scope=RegistryScope("run", "test-run", str(tmp_path)),
  )
  out = await run_approval_lifecycle(
    route=route,
    session=None,
    producer_session=None,
    executable_capture=None,
    tool_call_id=parked.tool_call_id,
    tool_name=parked.tool_name,
    tool_input={"ticker": "AAPL"},
    qualifier="q",
    reason="resume",
    allow_persistent=False,
    resolve_run_context_fn=lambda: run_ctx,
    current_skill_admission_fn=lambda: None,
    redact_for_approval_request_fn=lambda _n, a: (a, parked.args_hash),
    resolve_tool_class_fn=lambda _n: "trade",
    call_policy_safely_fn=_forbid_policy,
    apply_decision_to_request_fn=lambda r, d: r,
    await_user_approval_via_pending_tools_fn=_fake_wait,
    utc_now_fn=lambda: datetime.now(timezone.utc),
    os_urandom_fn=lambda n: b"\x00" * n,
    resume_approval_request=parked,
    prepared_business_model_change={"idempotency_locator": "loc-1"},
  )
  assert policy_called is False
  assert seen_nonce == ["nonce-parked-1"]
  assert out["request"].state == "approved"
  assert out["request"].approval_id == parked.approval_id


@pytest.mark.asyncio
async def test_p2_resend_unknown_notification_works_without_attempt_id_including_null_migrated_rows(
  tmp_path: Path,
):
  """P2: person can resend a delivery_unknown notification without attempt_id (including NULL legacy rows)."""
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite")
  req = _make_request()
  admitted = await store.admit_ask(req, target_state="pending_user", nonce="n1")
  assert admitted.request is not None
  aid = admitted.request.approval_id
  now_iso = datetime.now(timezone.utc).isoformat()
  with store._connection() as conn:
    conn.execute(
      """
      INSERT INTO approval_notification_outbox (
        approval_id, channel, destination, state, message, dedupe_key,
        attempt_count, created_at, updated_at, attempt_id, unknown_cause
      ) VALUES (?, 'email', 'alice@example.test', 'delivery_unknown', 'msg', 'dedupe-1',
                1, ?, ?, NULL, 'legacy_unconfirmed')
      """,
      (aid, now_iso, now_iso),
    )
    conn.commit()

  res = await store.resend_unknown_approval_notification(
    aid,
    "email",
    "alice@example.test",
    attempt_id=None,
    accept_duplicate=True,
  )
  assert res["requeued"] == 1
  rows = await store.list_approval_notification_outbox(aid)
  email_row = next(r for r in rows if r["channel"] == "email")
  assert email_row["state"] == "pending"


@pytest.mark.asyncio
async def test_p3_repeat_admission_refuses_when_policy_outcome_or_binding_differs(tmp_path: Path):
  """P3: repeat admit_ask with same 5 identity fields but different target_state or binding is refused."""
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite")
  req = _make_request()
  prepared_call = CanonicalPreparedToolCall(
    prepared_input={"x": 1},
    exact_backend="local",
  )
  first = await store.admit_ask(
    req,
    target_state="pending_user",
    nonce="n-first",
    binding={
      "job_id": "job-1",
      "tenant_storage_id": req.user_id,
      "tool_call_id": req.tool_call_id,
      "tool_name": req.tool_name,
      "prepared_call": prepared_call,
      "dispatch_context": {},
      "credential_generation_ref": None,
    },
  )
  assert first.status == "admitted"

  # Different policy outcome (auto_approved vs pending_user) -> refused
  conflict_outcome = await store.admit_ask(
    req,
    target_state="auto_approved",
    decider_id="user-1",
    decider_role="owner",
  )
  assert conflict_outcome.status == "refused"
  assert conflict_outcome.refusal_code == "approval_id_conflict"

  # Different binding job_id -> refused
  conflict_binding = await store.admit_ask(
    req,
    target_state="pending_user",
    nonce="n-second",
    binding={
      "job_id": "job-DIFFERENT",
      "tenant_storage_id": req.user_id,
      "tool_call_id": req.tool_call_id,
      "tool_name": req.tool_name,
      "prepared_call": prepared_call,
      "dispatch_context": {},
      "credential_generation_ref": None,
    },
  )
  assert conflict_binding.status == "refused"
  assert conflict_binding.refusal_code == "approval_id_conflict"


@pytest.mark.asyncio
async def test_p4_failed_cancel_resolve_hook_leaves_effects_owed(tmp_path: Path):
  """P4: when policy.on_resolve raises after cancellation, mark_cancellation_effects_done is NOT called."""
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite")
  req = _make_request()
  admitted = await store.admit_ask(req, target_state="pending_user", nonce="n-p4")
  assert admitted.request is not None
  aid = admitted.request.approval_id

  class _FailingPolicy:
    async def on_resolve(self, *, request):
      raise RuntimeError("downstream notification webhook failed")

  with pytest.raises(ApprovalActionError) as exc_info:
    await _cancel_pending_approval_and_unblock(
      target_session=SimpleNamespace(),  # type: ignore[arg-type]
      pending_entry={"approval_id": aid, "nonce": "n-p4"},
      tool_call_id=admitted.request.tool_call_id,
      nonce="n-p4",
      decider_id=admitted.request.user_id,
      decider_role="owner",
      reason="user_cancelled",
      app_state=SimpleNamespace(),
      authoritative_store=store,
      authoritative_policy=_FailingPolicy(),  # type: ignore[arg-type]
      expected_owner_user_id=admitted.request.user_id,
      expected_request_id=admitted.request.request_id,
      expected_run_id=admitted.request.run_id,
      expected_session_id=admitted.request.session_id or "",
      expected_channel=admitted.request.channel,
      release_queue=False,
      fence_if_decided=False,
    )
  assert exc_info.value.status_code == 503
  assert exc_info.value.payload["code"] == "cancellation_resolve_hook_failed"
  assert exc_info.value.payload["effects_done"] is False
  assert exc_info.value.payload["transitioned"] is True
  with store._connection() as conn:
    row = conn.execute(
      "SELECT effects_done_at FROM approval_cancellations WHERE approval_id = ?",
      (aid,),
    ).fetchone()
  assert row is not None
  assert row["effects_done_at"] is None
