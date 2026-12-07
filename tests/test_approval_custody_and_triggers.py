"""Ledger custody lock, legacy created cutover, supersessions and scoped SQLite triggers (design §4.1, §4.5, §4.7, S5a/S5b)."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
import sys
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.approval_policy import ApprovalVote, utc_now  # noqa: E402
from agent_gateway.approval_store import (  # noqa: E402
  ApprovalLedgerCustodyUnavailable,
  SQLiteApprovalStore,
)
from test_approvals_ledger_ism import _make_request  # noqa: E402


def test_custody_flock_refuses_second_composer_and_cancels_legacy_created_at_cutover(tmp_path: Path) -> None:
  path = tmp_path / "approvals.sqlite3"
  # Seed a legacy `created` row using a non-custodial handle first.
  bare = SQLiteApprovalStore(path)
  legacy = _make_request(state="created")
  asyncio.run(bare.create(legacy))

  first = SQLiteApprovalStore(path, take_custody=True)
  try:
    custody_file = Path(f"{path}.custody")
    assert custody_file.is_file()
    assert stat.S_IMODE(os.stat(custody_file).st_mode) == 0o600

    # A second composer is refused custody immediately.
    with pytest.raises(ApprovalLedgerCustodyUnavailable):
      SQLiteApprovalStore(path, take_custody=True)

    # Legacy `created` row was cancelled at cutover with reason `unparked_at_cutover`.
    loaded = asyncio.run(first.get(legacy.approval_id))
    assert loaded is not None and loaded.state == "denied"
    ended = asyncio.run(first.ask_ended_by(legacy.approval_id))
    assert ended.kind == "cancellation"
    assert ended.reason == "unparked_at_cutover"

    with sqlite3.connect(path) as conn:
      epoch1 = conn.execute("SELECT epoch FROM ledger_custody WHERE custody_id = 1").fetchone()[0]
    assert epoch1 == first._custody_epoch
  finally:
    first.close_custody()

  # After release, a new composer can take custody and writes a fresh epoch.
  second = SQLiteApprovalStore(path, take_custody=True)
  try:
    with sqlite3.connect(path) as conn:
      epoch2 = conn.execute("SELECT epoch FROM ledger_custody WHERE custody_id = 1").fetchone()[0]
    assert epoch2 == second._custody_epoch
    assert epoch2 != epoch1
  finally:
    second.close_custody()


def test_scoped_sqlite_triggers_refuse_old_revision_writes_but_allow_quarantine_on_legacy_denied(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)
  req = _make_request(state="created")
  asyncio.run(store.admit_ask(req, target_state="pending_user", nonce="n-trig"))

  # Raw SQL simulating an old binary without supersession/cancellation/vote rows must abort.
  with sqlite3.connect(path) as conn:
    with pytest.raises(sqlite3.IntegrityError):
      conn.execute(
        "UPDATE approval_requests SET state = 'expired' WHERE approval_id = ?",
        (req.approval_id,),
      )
    with pytest.raises(sqlite3.IntegrityError):
      conn.execute(
        "UPDATE approval_requests SET state = 'denied' WHERE approval_id = ?",
        (req.approval_id,),
      )
    with pytest.raises(sqlite3.IntegrityError):
      conn.execute(
        "INSERT INTO persistent_grant_cancellation_fences (approval_id, fenced_at) VALUES (?, '2035-01-01T00:00:00Z')",
        (req.approval_id,),
      )

  # A legitimate cancel_undecided succeeds and ask_ended_by reports cancellation.
  res = asyncio.run(
    store.cancel_undecided(
      req.approval_id,
      cancellation_id=f"cancel:t:{req.approval_id}",
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="user_cancelled",
      requested_by="101",
    )
  )
  assert res.outcome == "applied"
  ended = asyncio.run(store.ask_ended_by(req.approval_id))
  assert ended.kind == "cancellation"
  assert ended.reason == "user_cancelled"

  # A follow-up quarantine_ask on the already-denied row succeeds without tripping triggers.
  q_res = asyncio.run(
    store.quarantine_ask(
      req.approval_id,
      cancellation_id=f"quarantine:t:{req.approval_id}",
      expected_tool_call_id=req.tool_call_id,
      expected_user_id=req.user_id,
      expected_request_id=req.request_id,
      expected_run_id=req.run_id,
      expected_session_id=req.session_id or "sess-1",
      expected_channel=req.channel,
      decision_reason="teardown",
      requested_by="101",
    )
  )
  assert q_res.outcome == "applied"


def test_ask_ended_by_covers_vote_policy_and_undecided(tmp_path: Path) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")

  async def _case() -> None:
    r_pend = _make_request(state="created")
    await store.admit_ask(r_pend, target_state="pending_user", nonce="n1")
    assert (await store.ask_ended_by(r_pend.approval_id)).kind == "undecided"

    vote = ApprovalVote(
      vote_id="v1", approval_id=r_pend.approval_id, decider_id="101",
      decider_role="owner", decision="approved", decision_reason=None,
      decided_at=utc_now(), caller_kind="human",
    )
    await store.record_vote(r_pend.approval_id, vote)
    ended_vote = await store.ask_ended_by(r_pend.approval_id)
    assert ended_vote.kind == "vote"
    assert ended_vote.vote_id == "v1"

    r_auto = _make_request(state="created")
    await store.admit_ask(
      r_auto, target_state="auto_approved",
      decider_id="101", decider_role="owner", decision_reason="auto_rule",
    )
    ended_pol = await store.ask_ended_by(r_auto.approval_id)
    assert ended_pol.kind == "policy"

  asyncio.run(_case())


def test_admit_ask_binds_raw_patch_payload_atomically(tmp_path: Path) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals_raw_patch.sqlite3")

  async def _case() -> None:
    req = _make_request(state="created")
    payload = b'{"ops":[{"cell":"A1","op":"set","value":42}]}'
    admitted = await store.admit_ask(
      req,
      target_state="pending_user",
      nonce="n-raw-patch",
      raw_patch_payload=payload,
    )
    assert admitted.status == "admitted"
    assert admitted.request is not None
    assert admitted.request.state == "pending_user"
    bound = await store.get_raw_patch_prepared_authorization(approval_id=req.approval_id)
    assert bound is not None
    assert bound.prepared_payload == payload

  asyncio.run(_case())


def test_trigger_refuses_not_recorded_custody_insert(tmp_path: Path) -> None:
  import sqlite3

  path = tmp_path / "approvals_custody_trg.sqlite3"
  SQLiteApprovalStore(path)
  with sqlite3.connect(path) as conn:
    with pytest.raises(sqlite3.IntegrityError, match="custody=not_recorded"):
      conn.execute(
        """
        INSERT INTO approval_requests (
          approval_id, tool_call_id, request_id, session_id, user_id, profile,
          tool_name, tool_class, tool_args_redacted, args_hash, reason,
          state, state_version, requested_at, custody
        ) VALUES (
          'ap-bad-custody', 'tc-1', 'req-1', 's-1', '101', 'default',
          'tool', 'irreversible', '{}', 'h', 'r',
          'pending_user', 0, '2035-01-01T00:00:00+00:00', 'not_recorded'
        )
        """
      )


def test_maintain_pending_refuses_non_custodial_handle_while_custodian_holds_lock(
  tmp_path: Path,
) -> None:
  path = tmp_path / "approvals_maintain_custody.sqlite3"
  custodian = SQLiteApprovalStore(path, take_custody=True)
  try:
    non_custodial = SQLiteApprovalStore(path, take_custody=False)
    with pytest.raises(ApprovalLedgerCustodyUnavailable):
      asyncio.run(non_custodial.maintain_pending())
  finally:
    custodian.close_custody()
