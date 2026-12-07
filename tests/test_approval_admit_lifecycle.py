"""Single-transaction ask admission (design 2026-11-30, 3.1 & 4.2, slice S4)."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.approval_notifications import ApprovalNotificationDestination  # noqa: E402
from agent_gateway.approval_policy import (  # noqa: E402
  ApprovalDecision as PolicyApprovalDecision,
  ApprovalPolicyError,
  ApprovalRequest,
  RunContext,
  utc_now,
)
from agent_gateway.approval_route import DurableLocalApprovalRoute  # noqa: E402
from agent_gateway.approval_store import (  # noqa: E402
  AdmitAskOutcome,
  CanonicalPreparedToolCall,
  SQLiteApprovalStore,
)
from agent_gateway.registry_scope import RegistryScope  # noqa: E402
from agent_gateway.session import SessionStore  # noqa: E402
from agent_gateway.tool_dispatcher_approval_lifecycle import run_approval_lifecycle  # noqa: E402
from test_approvals_ledger_ism import _make_request  # noqa: E402


def test_admit_ask_inserts_directly_in_resulting_state_and_is_idempotent(tmp_path: Path) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(
    path,
    notification_destination_resolver=lambda _r: [
      ApprovalNotificationDestination(channel="telegram", destination="chat-1")
    ],
  )

  async def _case() -> None:
    req = _make_request(state="created")
    res1 = await store.admit_ask(
      req,
      target_state="pending_user",
      nonce="nonce-first",
      expires_at=utc_now() + timedelta(minutes=5),
    )
    assert isinstance(res1, AdmitAskOutcome)
    assert res1.status == "admitted"
    assert res1.request is not None and res1.request.state == "pending_user"
    assert res1.nonce == "nonce-first"

    # Outbox has the `owed` row written in the admitting transaction.
    outbox = await store.list_approval_notification_outbox(req.approval_id)
    assert len(outbox) == 1 and outbox[0]["state"] == "owed"

    # Enqueue replaces `owed` with destination `pending` in one transaction.
    await store.enqueue_pending_approval_notification(res1.request)
    outbox2 = await store.list_approval_notification_outbox(req.approval_id)
    assert len(outbox2) == 1 and outbox2[0]["state"] == "pending"

    # Replay with same approval_id & identity returns AlreadyAdmitted with the FIRST nonce.
    res2 = await store.admit_ask(
      req,
      target_state="pending_user",
      nonce="nonce-second-ignored",
      expires_at=utc_now() + timedelta(minutes=5),
    )
    assert res2.status == "already_admitted"
    assert res2.nonce == "nonce-first"

    # Replay with different operands is refused.
    other = _make_request(approval_id=req.approval_id, tool_call_id="different-tc", state="created")
    res3 = await store.admit_ask(
      other,
      target_state="pending_user",
      nonce="nonce-third",
      expires_at=utc_now() + timedelta(minutes=5),
    )
    assert res3.status == "refused"
    assert res3.refusal_code == "approval_id_conflict"

    # Stored custody is `live` and nonce is persisted in approval_requests.
    with sqlite3.connect(path) as conn:
      row = conn.execute(
        "SELECT state, custody, nonce, producer FROM approval_requests WHERE approval_id = ?",
        (req.approval_id,),
      ).fetchone()
    assert row[0] == "pending_user"
    assert row[1] == "live"
    assert row[2] == "nonce-first"
    assert row[3] is not None

  asyncio.run(_case())


def test_admit_ask_with_binding_sets_custody_binding_and_auto_decision_writes_no_owed_row(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)

  async def _case() -> None:
    req = _make_request(state="created")
    res = await store.admit_ask(
      req,
      target_state="pending_user",
      nonce="nonce-bound",
      expires_at=utc_now() + timedelta(minutes=5),
      binding={
        "job_id": "job-1",
        "tenant_storage_id": req.user_id,
        "tool_call_id": req.tool_call_id,
        "tool_name": req.tool_name,
        "prepared_call": CanonicalPreparedToolCall(prepared_input={"k": 1}, exact_backend="local"),
        "dispatch_context": {"session_id": req.session_id},
        "credential_generation_ref": None,
      },
    )
    assert res.status == "admitted"
    with sqlite3.connect(path) as conn:
      custody, nonce, producer = conn.execute(
        "SELECT custody, nonce, producer FROM approval_requests WHERE approval_id = ?",
        (req.approval_id,),
      ).fetchone()
      binding_nonce = conn.execute(
        "SELECT nonce FROM approval_executable_bindings WHERE approval_id = ?",
        (req.approval_id,),
      ).fetchone()[0]
    assert custody == "binding"
    assert nonce == "nonce-bound"
    assert producer is None
    assert binding_nonce == "nonce-bound"

    # Auto-approved ask writes directly as auto_approved and writes NO outbox row.
    req2 = _make_request(state="created")
    res2 = await store.admit_ask(
      req2,
      target_state="auto_approved",
      decider_id="101",
      decider_role="owner",
      decision_reason="policy_auto",
    )
    assert res2.status == "admitted"
    assert res2.request is not None and res2.request.state == "auto_approved"
    assert await store.list_approval_notification_outbox(req2.approval_id) == []

  asyncio.run(_case())


def test_asking_call_cancelled_during_policy_leaves_no_created_row(tmp_path: Path) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)

  class _CancellingPolicy:
    policy_id = "test-cancel"
    policy_version = "1"

    async def evaluate(self, _request: ApprovalRequest, _raw_args: dict[str, Any], _ctx: RunContext) -> PolicyApprovalDecision:
      raise asyncio.CancelledError("caller cancelled during policy")

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      return None

  async def _case() -> None:
    run_context = RunContext(
      user_id="101",
      request_id="req-cancel-1",
      session_id="sess-1",
      run_id="run-1",
      profile="analyst",
      channel="web",
      registry_scope=RegistryScope("run", "test-run", str(tmp_path)),
    )
    session = SessionStore(ttl=3600).create_session(api_key_hash="h", user_id="101", role="owner")
    with pytest.raises((asyncio.CancelledError, ApprovalPolicyError)):
      await run_approval_lifecycle(
        route=DurableLocalApprovalRoute(store, _CancellingPolicy(), session),
        session=session,
        producer_session=session,
        executable_capture=None,
        tool_call_id="tc-cancel-1",
        tool_name="update_model",
        tool_input={"x": 1},
        qualifier="model",
        reason="test",
        allow_persistent=False,
        resolve_run_context_fn=lambda: run_context,
        current_skill_admission_fn=lambda: None,
        redact_for_approval_request_fn=lambda _tn, _ti: ({}, "hash-cancel"),
        resolve_tool_class_fn=lambda _tn: "external_write",
        await_user_approval_via_pending_tools_fn=lambda *_a, **_kw: None,
      )

  asyncio.run(_case())
  with sqlite3.connect(path) as conn:
    count = conn.execute("SELECT COUNT(*) FROM approval_requests").fetchone()[0]
  assert count == 0
