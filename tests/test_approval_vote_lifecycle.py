"""The vote is a typed operation that refuses before it inserts (design 2026-11-30, 4.3, slice S2)."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.approval_policy import ApprovalVote  # noqa: E402
from agent_gateway.approval_store import ApprovalNotDecidable, SQLiteApprovalStore  # noqa: E402
from test_approvals_ledger_ism import _make_request  # noqa: E402


def _vote(approval_id: str, decision: str = "approved") -> ApprovalVote:
  return ApprovalVote(
    vote_id=f"vote-{decision}", approval_id=approval_id, decider_id="101",
    decider_role="owner", decision=decision, decision_reason=None,  # type: ignore[arg-type]
    decided_at=datetime(2035, 1, 1, tzinfo=UTC), caller_kind="human",
  )


def _vote_rows(path: Path, approval_id: str) -> int:
  with sqlite3.connect(path) as conn:
    return conn.execute("SELECT COUNT(*) FROM approval_votes WHERE approval_id = ?", (approval_id,)).fetchone()[0]


def test_vote_on_a_created_ask_is_refused_and_leaves_nothing(tmp_path: Path) -> None:
  path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(path)

  async def _case() -> None:
    request = _make_request(state="created")
    await store.create(request)
    with pytest.raises(ApprovalNotDecidable):
      await store.record_vote(request.approval_id, _vote(request.approval_id))
    loaded = await store.get(request.approval_id)
    assert loaded is not None and loaded.state == "created"

  asyncio.run(_case())
  assert _vote_rows(path, _make_request().approval_id) == 0
  with sqlite3.connect(path) as conn:
    assert conn.execute("SELECT COUNT(*) FROM approval_votes").fetchone()[0] == 0


def test_vote_on_a_pending_ask_still_decides_it(tmp_path: Path) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")

  async def _case() -> None:
    request = _make_request(state="created")
    await store.create(request)
    pending = await store.transition_state(request.approval_id, "pending_user", expected_state_version=0)
    decided = await store.record_vote(pending.approval_id, _vote(pending.approval_id))
    assert decided.state == "approved"
    replay = await store.record_vote(pending.approval_id, _vote(pending.approval_id))
    assert replay.decided_at == decided.decided_at

  asyncio.run(_case())


def test_record_vote_typed_returns_decided_replayed_and_lost(tmp_path: Path) -> None:
  from datetime import timedelta

  store = SQLiteApprovalStore(tmp_path / "approvals_typed.sqlite3")

  async def _case() -> None:
    request = _make_request(state="created")
    admitted = await store.admit_ask(request, target_state="pending_user", nonce="n-typed")
    assert admitted.request is not None
    v1 = _vote(admitted.request.approval_id, "approved")
    first = await store.record_vote_typed(admitted.request.approval_id, v1)
    assert first.status == "decided"
    assert first.request.state == "approved"

    # Exact same vote object (identical decided_at) must still report replayed,
    # proving VoteOutcome comes directly from the SQLite write rather than
    # post-hoc decided_at comparison.
    exact_replay = await store.record_vote_typed(admitted.request.approval_id, v1)
    assert exact_replay.status == "replayed"
    assert exact_replay.request.state == "approved"

    v_replay = ApprovalVote(
      vote_id="vote-replay",
      approval_id=admitted.request.approval_id,
      decider_id="101",
      decider_role="owner",
      decision="approved",
      decision_reason=None,
      decided_at=v1.decided_at + timedelta(seconds=1),
      caller_kind="human",
    )
    replayed = await store.record_vote_typed(admitted.request.approval_id, v_replay)
    assert replayed.status == "replayed"

    v_lost = ApprovalVote(
      vote_id="vote-lost",
      approval_id=admitted.request.approval_id,
      decider_id="202",
      decider_role="owner",
      decision="denied",
      decision_reason="too late",
      decided_at=v1.decided_at + timedelta(seconds=2),
      caller_kind="human",
    )
    lost = await store.record_vote_typed(admitted.request.approval_id, v_lost)
    assert lost.status == "lost"

  asyncio.run(_case())
