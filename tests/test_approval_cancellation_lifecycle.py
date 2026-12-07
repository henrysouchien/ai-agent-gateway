"""Cancellation and quarantine lifecycles by identity (design 2026-11-30, 3.3 & 4.6, slice S3)."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.approval_notifications import ApprovalNotificationDestination  # noqa: E402
from agent_gateway.approval_policy import (  # noqa: E402
  ApprovalVote,
  PersistentGrant,
  new_approval_id,
  utc_now,
)
from agent_gateway.approval_store import (  # noqa: E402
  CancellationOutcome,
  CanonicalPreparedToolCall,
  SQLiteApprovalStore,
  cancellation_outcome,
)
from agent_gateway.approvals import _cancel_pending_approval_and_unblock  # noqa: E402
from agent_gateway.session import SessionStore  # noqa: E402
from agent_gateway.single_user_policy import SingleUserApprovalPolicy  # noqa: E402
from test_approvals_ledger_ism import _make_request  # noqa: E402


def _vote(approval_id: str, decision: str = "approved", decider_id: str = "101") -> ApprovalVote:
  return ApprovalVote(
    vote_id=f"vote-{new_approval_id()}",
    approval_id=approval_id,
    decider_id=decider_id,
    decider_role="owner",
    decision=decision,  # type: ignore[arg-type]
    decision_reason=None,
    decided_at=utc_now(),
    caller_kind="human",
  )


def _grant(approval_id: str, user_id: str = "101") -> PersistentGrant:
  return PersistentGrant(
    grant_id=new_approval_id(),
    user_id=user_id,
    tool_name="update_model",
    scope_hint="scope-1",
    args_predicate=None,
    granted_at=utc_now(),
    expires_at=None,
    revoked_at=None,
    granted_via_approval_id=approval_id,
    policy_id="single_user",
  )


def test_cancellation_outcome_pure_table() -> None:
  assert cancellation_outcome("cancel_undecided", "created", identity_matches=True) == ("applied", True)
  assert cancellation_outcome("cancel_undecided", "pending_user", identity_matches=True) == ("applied", True)
  for terminal in ("approved", "denied", "auto_approved", "auto_denied", "expired"):
    assert cancellation_outcome("cancel_undecided", terminal, identity_matches=True) == ("lost", False)
    assert cancellation_outcome("quarantine_ask", terminal, identity_matches=True) == ("applied", False)
  assert cancellation_outcome("quarantine_ask", "created", identity_matches=True) == ("applied", True)
  assert cancellation_outcome("quarantine_ask", "pending_user", identity_matches=True) == ("applied", True)
  assert cancellation_outcome("cancel_undecided", "pending_user", identity_matches=False) == ("refused", False)
  assert cancellation_outcome("quarantine_ask", "approved", identity_matches=False) == ("refused", False)
  with pytest.raises(ValueError):
    cancellation_outcome("bogus", "pending_user", identity_matches=True)  # type: ignore[arg-type]


def test_cancel_undecided_cancels_created_and_pending_and_replays_by_id(tmp_path: Path) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")

  async def _case() -> None:
    req = _make_request(state="created")
    await store.create(req)
    cid = f"cancel:turn-1:{req.approval_id}"
    res1 = await store.cancel_undecided(
      req.approval_id,
      cancellation_id=cid,
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="cancelled_before_park",
      requested_by="101",
    )
    assert isinstance(res1, CancellationOutcome)
    assert res1.outcome == "applied"
    assert res1.ended_ask is True
    assert res1.execution == "prevented"
    loaded = await store.get(req.approval_id)
    assert loaded is not None and loaded.state == "denied"

    # Replay with same id + same operands returns the stored result without error.
    res2 = await store.cancel_undecided(
      req.approval_id,
      cancellation_id=cid,
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="cancelled_before_park",
      requested_by="101",
    )
    assert res2.outcome == "applied"
    assert res2.ended_ask is True

    # Reusing the same id with different operands is refused without touching the stored row.
    res3 = await store.cancel_undecided(
      req.approval_id,
      cancellation_id=cid,
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="different_reason",
      requested_by="101",
    )
    assert res3.outcome == "refused"
    assert res3.refusal_code == "cancellation_id_reused"

  asyncio.run(_case())


def test_cancel_undecided_that_loses_to_vote_leaves_grant_live_and_no_fence(tmp_path: Path) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)

  async def _case() -> None:
    req = replace(_make_request(state="created"), persistent_grant_scope="scope-1")
    await store.create(req)
    pending = await store.transition_state(req.approval_id, "pending_user", expected_state_version=0)
    await store.record_vote(pending.approval_id, _vote(pending.approval_id, "approved"))
    grant = _grant(pending.approval_id, user_id=req.user_id)
    await store.create_persistent_grant(grant)

    res = await store.cancel_undecided(
      pending.approval_id,
      cancellation_id=f"cancel:chat:{pending.approval_id}",
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="chat_cancel",
      requested_by="101",
    )
    assert res.outcome == "lost"
    assert res.ended_ask is False
    assert res.found_state == "approved"

    # Grant is still live and no fence was installed.
    with sqlite3.connect(path) as conn:
      fenced = conn.execute(
        "SELECT COUNT(*) FROM persistent_grant_cancellation_fences WHERE approval_id = ?",
        (pending.approval_id,),
      ).fetchone()[0]
      revoked = conn.execute(
        "SELECT revoked_at FROM persistent_grants WHERE grant_id = ?",
        (grant.grant_id,),
      ).fetchone()[0]
    assert fenced == 0
    assert revoked is None

  asyncio.run(_case())


def test_cancel_then_quarantine_of_same_ask_both_complete_and_quarantine_blocks_unclaimed_binding(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)

  async def _case() -> None:
    req = replace(_make_request(state="created"), persistent_grant_scope="scope-1")
    await store.create(req)
    await store.record_executable_binding(
      approval_id=req.approval_id,
      job_id=req.run_id or "run-1",
      tool_call_id=req.tool_call_id,
      nonce="nonce-q-1",
      tenant_storage_id=req.user_id,
      tool_name=req.tool_name,
      prepared_call=CanonicalPreparedToolCall(prepared_input={"x": 1}, exact_backend="local"),
      dispatch_context={"session_id": req.session_id},
      credential_generation_ref=None,
    )
    pending = await store.transition_state(req.approval_id, "pending_user", expected_state_version=0)
    await store.record_vote(pending.approval_id, _vote(pending.approval_id, "approved"))
    grant = _grant(pending.approval_id, user_id=req.user_id)
    await store.create_persistent_grant(grant)

    # First: cancel_undecided loses to the approval.
    c_res = await store.cancel_undecided(
      pending.approval_id,
      cancellation_id=f"cancel:teardown:{pending.approval_id}",
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="run_teardown",
      requested_by="101",
    )
    assert c_res.outcome == "lost"

    # Second: quarantine_ask under its own id fences, revokes the grant, and cancels the unclaimed binding.
    q_res = await store.quarantine_ask(
      pending.approval_id,
      cancellation_id=f"quarantine:teardown:{pending.approval_id}",
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="run_teardown",
      requested_by="101",
    )
    assert q_res.outcome == "applied"
    assert q_res.ended_ask is False
    assert q_res.execution == "prevented"
    assert grant.grant_id in q_res.revoked_grant_ids

    with sqlite3.connect(path) as conn:
      exec_state = conn.execute(
        "SELECT execution_state FROM approval_executable_bindings WHERE approval_id = ?",
        (pending.approval_id,),
      ).fetchone()[0]
      fenced = conn.execute(
        "SELECT COUNT(*) FROM persistent_grant_cancellation_fences WHERE approval_id = ?",
        (pending.approval_id,),
      ).fetchone()[0]
      revoked = conn.execute(
        "SELECT revoked_at FROM persistent_grants WHERE grant_id = ?",
        (grant.grant_id,),
      ).fetchone()[0]
    assert exec_state == "cancelled"
    assert fenced == 1
    assert revoked is not None

  asyncio.run(_case())


def test_interrupted_chat_cancel_losing_to_approval_does_not_revoke_winners_grant(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)
  policy = SingleUserApprovalPolicy(store=store)
  session = SessionStore(ttl=3600).create_session(api_key_hash="h", user_id="101", role="owner")
  session.channel = "excel"
  session.signed_in_person = True

  async def _case() -> None:
    req = replace(_make_request(session_id=session.session_id, state="created"), persistent_grant_scope="scope-1")
    await store.create(req)
    pending = await store.transition_state(req.approval_id, "pending_user", expected_state_version=0)
    await store.record_vote(pending.approval_id, _vote(pending.approval_id, "approved"))
    grant = _grant(pending.approval_id, user_id=req.user_id)
    await store.create_persistent_grant(grant)

    pending_entry: dict[str, Any] = {
      "approval_id": pending.approval_id,
      "nonce": "n-1",
      "queue": asyncio.Queue(),
    }
    session.pending_tools[pending.tool_call_id] = pending_entry

    res = await _cancel_pending_approval_and_unblock(
      app_state=None,
      target_session=session,
      pending_entry=pending_entry,
      tool_call_id=pending.tool_call_id,
      nonce="n-1",
      decider_id="101",
      decider_role="owner",
      reason="chat_cancel",
      authoritative_store=store,
      authoritative_policy=policy,
      expected_owner_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      fence_if_decided=False,
    )
    assert res["transitioned"] is False
    with sqlite3.connect(path) as conn:
      revoked = conn.execute(
        "SELECT revoked_at FROM persistent_grants WHERE grant_id = ?",
        (grant.grant_id,),
      ).fetchone()[0]
      fenced = conn.execute(
        "SELECT COUNT(*) FROM persistent_grant_cancellation_fences WHERE approval_id = ?",
        (pending.approval_id,),
      ).fetchone()[0]
    assert revoked is None
    assert fenced == 0

  asyncio.run(_case())


def test_abort_unpublished_approval_installs_fence_and_closes_outbox(tmp_path: Path) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(
    path,
    notification_destination_resolver=lambda _r: [
      ApprovalNotificationDestination(channel="telegram", destination="chat-1")
    ],
  )

  async def _case() -> None:
    req = _make_request(state="created")
    await store.create(req)
    pending = await store.transition_state(req.approval_id, "pending_user", expected_state_version=0)
    await store.enqueue_pending_approval_notification(pending)
    updated, transitioned, identity_matches = await store.abort_unpublished_approval(
      pending.approval_id,
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id or "run-1",
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="batch_abort",
    )
    assert identity_matches is True
    assert transitioned is True
    assert updated.state == "denied"
    rows = await store.list_approval_notification_outbox(pending.approval_id)
    assert len(rows) == 1
    assert rows[0]["state"] == "closed"
    assert rows[0]["closed_from"] == "pending"
    with sqlite3.connect(path) as conn:
      fenced = conn.execute(
        "SELECT COUNT(*) FROM persistent_grant_cancellation_fences WHERE approval_id = ?",
        (pending.approval_id,),
      ).fetchone()[0]
    assert fenced == 1

  asyncio.run(_case())
