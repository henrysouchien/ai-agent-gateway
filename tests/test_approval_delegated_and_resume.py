"""Delegated, owner-settled, and prepared-resume ask admissions (design §3.1 & §4.2, S5d)."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.approval_policy import ApprovalVote, utc_now  # noqa: E402
from agent_gateway.approval_store import (  # noqa: E402
  AdmitAskOutcome,
  CanonicalPreparedToolCall,
  SQLiteApprovalStore,
)
from test_approvals_ledger_ism import _make_request  # noqa: E402


def test_admit_delegated_ask_writes_pending_user_and_binding_in_one_tx_without_owed_outbox(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)

  async def _case() -> None:
    req = _make_request(state="pending_user")
    res = await store.admit_delegated_ask(
      req,
      binding={
        "job_id": "child-job-1",
        "tenant_storage_id": req.user_id,
        "tool_call_id": req.tool_call_id,
        "nonce": "nonce-del-1",
        "tool_name": req.tool_name,
        "prepared_call": CanonicalPreparedToolCall(prepared_input={"k": 1}, exact_backend="local"),
        "dispatch_context": {"session_id": req.session_id},
        "credential_generation_ref": None,
      },
    )
    assert isinstance(res, AdmitAskOutcome)
    assert res.status == "admitted"
    assert res.request is not None and res.request.state == "pending_user"
    assert res.nonce == "nonce-del-1"
    # Delegated ask is NEVER notified (no `owed` row).
    assert await store.list_approval_notification_outbox(req.approval_id) == []

    # Idempotent replay returns already_admitted with the first nonce.
    res2 = await store.admit_delegated_ask(req)
    assert res2.status == "already_admitted"
    assert res2.nonce == "nonce-del-1"

    with sqlite3.connect(path) as conn:
      custody, nonce = conn.execute(
        "SELECT custody, nonce FROM approval_requests WHERE approval_id = ?",
        (req.approval_id,),
      ).fetchone()
    assert custody == "delegated"
    assert nonce == "nonce-del-1"

  asyncio.run(_case())


def test_admit_owner_settled_writes_approved_vote_raw_patch_and_delivery_in_one_tx(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)

  async def _case() -> None:
    req = replace(_make_request(state="pending_user"), request_id="run-1", run_id="run-1")
    vote = ApprovalVote(
      vote_id="vote-settled-1",
      approval_id=req.approval_id,
      decider_id=req.user_id,
      decider_role="owner",
      caller_kind=None,
      decision="approved",
      decision_reason="settled under launch authority",
      decided_at=utc_now(),
    )
    res = await store.admit_owner_settled(
      req,
      vote=vote,
      delivery={
        "task_id": req.request_id,
        "control_run_id": "run-1",
        "session_id": req.session_id or "sess-1",
        "channel_id": "a" * 64,
        "tool_call_id": req.tool_call_id,
        "nonce": "nonce-set-1",
      },
      prepared_payload=b'{"patch":"bytes"}',
    )
    assert res.status == "admitted"
    assert res.request is not None and res.request.state == "approved"
    assert await store.list_approval_notification_outbox(req.approval_id) == []

    with sqlite3.connect(path) as conn:
      state, custody = conn.execute(
        "SELECT state, custody FROM approval_requests WHERE approval_id = ?",
        (req.approval_id,),
      ).fetchone()
      votes = conn.execute(
        "SELECT COUNT(*) FROM approval_votes WHERE approval_id = ?",
        (req.approval_id,),
      ).fetchone()[0]
      deliveries = conn.execute(
        "SELECT COUNT(*) FROM autonomous_approval_delivery_outbox WHERE approval_id = ?",
        (req.approval_id,),
      ).fetchone()[0]
    assert state == "approved"
    assert custody == "settled"
    assert votes == 1
    assert deliveries == 1

  asyncio.run(_case())


def test_resume_parked_ask_keeps_pending_user_and_nonce_or_returns_lost_when_decided(
  tmp_path: Path,
) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")

  async def _case() -> None:
    req = _make_request(state="created")
    admitted = await store.admit_ask(
      req,
      target_state="pending_user",
      nonce="nonce-resume-1",
      binding={
        "job_id": "job-r",
        "tenant_storage_id": req.user_id,
        "tool_call_id": req.tool_call_id,
        "tool_name": req.tool_name,
        "prepared_call": CanonicalPreparedToolCall(prepared_input={"a": 1}, exact_backend="local"),
        "dispatch_context": {"session_id": req.session_id},
        "credential_generation_ref": None,
      },
    )
    assert admitted.request is not None
    resumed = await store.resume_parked_ask(
      admitted.request.approval_id,
      expected_state_version=admitted.request.state_version,
    )
    assert resumed.status == "resumed"
    assert resumed.nonce == "nonce-resume-1"
    assert resumed.request is not None and resumed.request.state == "pending_user"

    # Once decided, resume_parked_ask returns lost instead of mutating or re-running policy.
    await store.record_vote(
      admitted.request.approval_id,
      ApprovalVote(
        vote_id="v-r", approval_id=admitted.request.approval_id, decider_id="101",
        decider_role="owner", decision="approved", decision_reason=None,
        decided_at=utc_now(), caller_kind="human",
      ),
    )
    lost = await store.resume_parked_ask(
      admitted.request.approval_id,
      expected_state_version=admitted.request.state_version,
    )
    assert lost.status == "lost"
    assert lost.found_state == "approved"

  asyncio.run(_case())
