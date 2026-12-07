"""A vote on the pending ask of an ended autonomous run settles through the run's close.

The registry's ended-run close is the one writer of an ended run's pending ask.
The chat door (``/chat/tool-approval``) and the control door
(``/runs/{run_id}/approvals/{approval_id}``) each ask it to run before they
record a vote, and answer from the row it left: no vote is recorded, nothing is
continued or delivered. A run that is still open (or parked on its ask) gets
the vote as before. The asks here are stored the way the parent stores a
delegated child's ask, so each door finds them by the call and nonce.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from agent_gateway.approval_continuation import (
  ChildContinueOutcome,
  RootContinueOutcome,
)
from agent_gateway.approval_policy import (
  ApprovalRequest,
  sha256_args,
  utc_now,
)
from agent_gateway.approval_store import (
  RUN_CANCELLED_REASON,
  RUN_ENDED_REASON,
  SQLiteApprovalStore,
)
from agent_gateway.approvals import _record_vote_and_unblock
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_state import (
  AutonomousTask,
  autonomous_child_channel,
)
from agent_gateway.control_plane.approvals import build_approvals_router
from agent_gateway.server_tool_routes import tool_approval_response
from agent_gateway.session import AuthManager, GatewaySession, SessionStore
from agent_gateway.tool_policy_registry import PreparedToolCall
from gateway_test_support.approval_policy_test_support import FixedOutcomeApprovalPolicy

from .test_autonomous_completion_evidence import _OWNER, _log_dir, _record
from .test_ended_run_closes_pending_asks import _PENDING_READ, _remote

_KEY = "door-closes-ended-run-ask"
_NONCE = "nonce-of-the-childs-ask"
_NOT_RUNNING = "Autonomous run is not running"


@dataclass
class _Desk:
  store: SQLiteApprovalStore
  registry: AutonomousRegistry
  record: AutonomousTask
  approval_id: str
  tool_call_id: str
  state: SimpleNamespace
  auth: AuthManager
  voters: dict[str, GatewaySession]
  continued: list[str]
  db_path: Path

  def votes(self) -> int:
    with sqlite3.connect(self.db_path) as conn:
      row = conn.execute(
        "SELECT COUNT(*) FROM approval_votes WHERE approval_id = ?",
        (self.approval_id,),
      ).fetchone()
    return int(row[0])

  async def row(self) -> ApprovalRequest:
    row = await self.store.get(self.approval_id)
    assert row is not None
    return row

  async def delivery(self) -> dict[str, Any] | None:
    return await self.store.get_autonomous_approval_delivery(
      self.approval_id, tool_call_id=self.tool_call_id, nonce=_NONCE,
    )

  async def chat_vote(self, *, approved: bool) -> tuple[int, dict[str, Any]]:
    token = self.auth.issue_token(self.voters["chat"])
    request = Request({
      "type": "http", "app": SimpleNamespace(state=self.state),
      "headers": [(b"authorization", f"Bearer {token}".encode())],
    })
    payload = SimpleNamespace(
      tool_call_id=self.tool_call_id, nonce=_NONCE, approved=approved, allow_tool_type=False,
    )
    response = await tool_approval_response(
      request, payload, auth=self.auth, record_vote_and_unblock=_record_vote_and_unblock,
    )
    return response.status_code, json.loads(bytes(response.body))

  async def control_vote(self, *, approved: bool) -> tuple[int, dict[str, Any]]:
    app = FastAPI()
    app.state = self.state  # type: ignore[assignment]
    app.include_router(
      build_approvals_router(auth=self.auth, autonomous_registry=self.registry),
      prefix="/api/control",
    )
    token = self.auth.issue_token(self.voters["control"])
    async with httpx.AsyncClient(
      transport=httpx.ASGITransport(app=app), base_url="http://gateway",
    ) as client:
      response = await client.post(
        f"/api/control/runs/{self.record.control_run_id}/approvals/{self.approval_id}",
        headers={"Authorization": f"Bearer {token}"},
        json={"approved": approved},
      )
    return response.status_code, response.json()


def _voter(sessions: SessionStore, session_id: str, kind: str, channel: str) -> GatewaySession:
  now = 1_900_000_000
  session = GatewaySession(
    session_id=session_id, api_key_hash=AuthManager.hash_api_key(_KEY),
    created_at=now - 3600, expires_at=now + 36_000, user_id=_OWNER, owner_user_id=_OWNER,
    user_email="owner@example.test", role="owner", kind=kind,  # type: ignore[arg-type]
    channel=channel, caller_kind="human",
  )
  sessions.register_session(session)
  return session


async def _desk(
  tmp_path: Path,
  *,
  run_state: str,
  captured: bool = True,
  remote: bool = False,
  run_exited: bool = False,
  parked: bool = False,
  registered: bool = True,
  without: frozenset[str] = frozenset(),
) -> _Desk:
  """One autonomous run in ``run_state`` holding one pending ask of a delegated child."""
  log_dir = _log_dir(tmp_path)
  db_path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(db_path)
  seen_by_gateway = _remote(store, without) if remote else store
  registry = AutonomousRegistry(
    api_dir=tmp_path / "api", log_dir=log_dir, approval_store=seen_by_gateway,
  )
  record = _record(log_dir)
  record.state = run_state
  if run_exited:
    record.proc = SimpleNamespace(returncode=1)
  if registered:
    registry._tasks[record.task_id] = record

  approval_id = f"appr-{record.task_id}"
  tool_call_id = f"call-{record.task_id}"
  prepared = PreparedToolCall({"file": "notes/a.md", "content": "private"}, exact_backend="remote")
  request = ApprovalRequest(
    approval_id=approval_id,
    tool_call_id=tool_call_id,
    parent_approval_id=None,
    approval_chain_id=approval_id,
    profile="analyst",
    tool_name="memory_write",
    tool_class="state_write",
    tool_args_redacted={"file": "notes/a.md", "content": "<hash:test>"},
    args_hash=sha256_args(prepared.materialize_input()),
    reason="Tool requires user approval",
    blast_radius_summary="state_write:memory_write",
    state="pending_user",
    requested_at=utc_now(),
    approval_constraint="standard",
    persistent_grant_scope="state_write:memory_write",
    policy_id="test-policy",
    policy_version="1",
    policy_bundle_hash="test-policy-bundle",
    request_id=record.control_run_id,
    session_id=record.session_id,
    run_id=record.control_run_id,
    user_id=_OWNER,
    channel=autonomous_child_channel(record),
  )
  await store.create_or_get_by_approval_id(request)
  if captured:
    await store.record_executable_binding(
      approval_id=approval_id, job_id=record.task_id, tool_call_id=tool_call_id,
      nonce=_NONCE, tenant_storage_id=_OWNER, tool_name=request.tool_name,
      prepared_call=prepared,
      dispatch_context={"call_index": 0, "registry_scope": {"scope_type": "none"}},
      credential_generation_ref=None,
    )
  if parked:
    record.approval_continuation = {
      "approval_id": approval_id, "job_id": record.task_id, "tool_call_id": tool_call_id,
      "nonce": _NONCE, "tenant_storage_id": _OWNER,
    }
  record.event_lines = [{
    "type": "tool_approval_request", "approval_id": approval_id,
    "tool_call_id": tool_call_id, "nonce": _NONCE, "tool_name": request.tool_name,
    "tool_input": dict(request.tool_args_redacted),
  }]

  continued: list[str] = []

  async def root_continue(request: Any) -> RootContinueOutcome:
    continued.append(f"root:{request.approval_id}")
    return RootContinueOutcome("not_root")

  async def child_continue(request: Any) -> ChildContinueOutcome:
    continued.append(f"child:{request.approval_id}")
    return ChildContinueOutcome("delivered", job_id=record.task_id, tool_call_id=tool_call_id)

  sessions = SessionStore()
  channel = autonomous_child_channel(record)
  voters = {
    "chat": _voter(sessions, "voter-chat", "chat", channel),
    "control": _voter(sessions, "voter-control", "control", channel),
  }
  state = SimpleNamespace(
    gateway_approval_store=seen_by_gateway,
    gateway_approval_policy=FixedOutcomeApprovalPolicy("request_user_approval"),
    subprocess_registry=registry,
    root_continue_hook=root_continue,
    child_continue_hook=child_continue,
  )
  return _Desk(
    store=store, registry=registry, record=record, approval_id=approval_id,
    tool_call_id=tool_call_id, state=state,
    auth=AuthManager("s" * 32, {_KEY}, sessions), voters=voters, continued=continued,
    db_path=db_path,
  )


async def _observe(desk: _Desk) -> dict[str, Any]:
  row = await desk.row()
  return {
    "state": row.state,
    "decision": row.decision,
    "reason": row.decision_reason,
    "decider": row.decider_id,
    "votes": desk.votes(),
    "delivery": await desk.delivery(),
    "continued": list(desk.continued),
  }


# Where a door finds the ask: the chat door by the call and nonce of a captured ask;
# the control door by the approval id, through the captured ask's durable vote or,
# for an ask nothing captured, through the run's own request event.
_DOORS = [("chat", True), ("control", True), ("control", False)]


async def _vote(desk: _Desk, door: str, *, approved: bool) -> tuple[int, dict[str, Any]]:
  vote = desk.chat_vote if door == "chat" else desk.control_vote
  return await vote(approved=approved)


def _run(scenario: Any) -> Any:
  return asyncio.run(scenario)


_ENDED = [("failed", RUN_ENDED_REASON), ("killed", RUN_CANCELLED_REASON)]


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("run_state, reason", _ENDED)
@pytest.mark.parametrize("door, captured", _DOORS)
def test_a_vote_on_the_ask_of_an_ended_run_answers_the_close_and_records_nothing(
  tmp_path: Path,
  door: str,
  captured: bool,
  run_state: str,
  reason: str,
  approved: bool,
  remote: bool,
) -> None:
  """Before: the chat door and the control door (captured ask) recorded the vote and
  continued the call; the control door (uncaptured ask) answered 409 and left the row."""

  async def scenario() -> tuple[int, dict[str, Any], dict[str, Any]]:
    desk = await _desk(tmp_path, run_state=run_state, captured=captured, remote=remote)
    status, body = await _vote(desk, door, approved=approved)
    return status, body, await _observe(desk)

  status, body, observed = _run(scenario())

  assert status == 200
  assert body["outcome"] == ("conflict" if approved else "already_decided")
  assert body["state_unchanged"] is True
  assert body["approval"]["state"] == "denied"
  assert body["approval"]["decision_reason"] == reason
  assert "continuation" not in body
  assert observed == {
    "state": "denied", "decision": "denied", "reason": reason, "decider": _OWNER,
    "votes": 0, "delivery": None, "continued": [],
  }


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("door, captured", _DOORS)
@pytest.mark.parametrize("how", ["service_without_the_read", "read_raises"])
def test_a_vote_on_an_ask_the_close_could_not_close_answers_503_and_records_nothing(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  how: str,
  door: str,
  captured: bool,
  approved: bool,
) -> None:
  async def scenario() -> tuple[int, dict[str, Any], dict[str, Any]]:
    desk = await _desk(
      tmp_path, run_state="failed", captured=captured,
      remote=how == "service_without_the_read",
      without=frozenset({_PENDING_READ}) if how == "service_without_the_read" else frozenset(),
    )
    if how == "read_raises":
      async def unreadable(**_kwargs: Any) -> Any:
        raise OSError("approval store is unreadable")

      monkeypatch.setattr(desk.store, "list_pending_requests_for_run", unreadable)
    status, body = await _vote(desk, door, approved=approved)
    return status, body, await _observe(desk)

  status, body, observed = _run(scenario())

  assert status == 503
  assert body == {
    "error": "Autonomous run ended and its pending approval could not be closed",
    "approval_id": "appr-bg_7",
    "run_id": "run-7",
  }
  assert observed == {
    "state": "pending_user", "decision": None, "reason": None, "decider": None,
    "votes": 0, "delivery": None, "continued": [],
  }


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("door, captured", _DOORS)
def test_a_vote_on_the_ask_of_a_run_parked_on_it_is_recorded_as_before(
  tmp_path: Path,
  door: str,
  captured: bool,
  approved: bool,
) -> None:
  async def scenario() -> tuple[int, dict[str, Any], dict[str, Any]]:
    desk = await _desk(tmp_path, run_state="awaiting_approval", captured=captured, parked=True)
    status, body = await _vote(desk, door, approved=approved)
    return status, body, await _observe(desk)

  status, body, observed = _run(scenario())

  decision = "approved" if approved else "denied"
  assert (observed["state"], observed["reason"], observed["votes"]) == (decision, None, 1)
  if captured:
    assert status == 200
    assert body["approval"]["state"] == decision
    assert body["continuation"] == {"status": "delivered", "job_id": "bg_7", "tool_call_id": "call-bg_7"}
    assert observed["continued"] == ["root:appr-bg_7", "child:appr-bg_7"]
  else:
    # The uncaptured ask is decided through the run's outbox; this desk has no live
    # channel to deliver it on, which the door answers as it did before the close.
    assert (status, body) == (409, {"error": "autonomous approval delivery durable audit is unavailable"})
    assert observed["delivery"] is not None


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("door, captured", _DOORS)
def test_a_vote_on_an_ask_that_is_no_autonomous_runs_of_this_registry_is_unchanged(
  tmp_path: Path,
  door: str,
  captured: bool,
  approved: bool,
) -> None:
  async def scenario() -> tuple[int, dict[str, Any], dict[str, Any]]:
    desk = await _desk(tmp_path, run_state="failed", captured=captured, registered=False)
    status, body = await _vote(desk, door, approved=approved)
    return status, body, await _observe(desk)

  status, body, observed = _run(scenario())

  if captured:
    decision = "approved" if approved else "denied"
    assert status == 200
    assert body["approval"]["state"] == decision
    assert (observed["state"], observed["reason"], observed["votes"]) == (decision, None, 1)
    assert observed["continued"] == ["root:appr-bg_7", "child:appr-bg_7"]
  else:
    assert (status, body) == (404, {"error": "Run approval not found"})
    assert observed["state"] == "pending_user"
    assert observed["votes"] == 0


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("door, captured", _DOORS)
def test_a_vote_on_the_ask_of_a_run_that_neither_ended_nor_takes_decisions_answers_409(
  tmp_path: Path,
  door: str,
  captured: bool,
  approved: bool,
) -> None:
  """The run's process is gone but its reaper has not settled it: not terminal, and no
  one is left to receive a decision."""

  async def scenario() -> tuple[int, dict[str, Any], dict[str, Any]]:
    desk = await _desk(tmp_path, run_state="running", captured=captured, run_exited=True)
    status, body = await _vote(desk, door, approved=approved)
    return status, body, await _observe(desk)

  status, body, observed = _run(scenario())

  assert (status, body) == (409, {"error": _NOT_RUNNING})
  assert observed == {
    "state": "pending_user", "decision": None, "reason": None, "decider": None,
    "votes": 0, "delivery": None, "continued": [],
  }
