from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal, get_args

import pytest
from fastapi.testclient import TestClient

from agent_gateway.approval_continuation import ContinueStatus
from agent_gateway.auth import AuthConfig, ResolverResult
from agent_gateway.event_log import EventLog
from agent_gateway.server import ChatRuntime, GatewayServerConfig, create_gateway_app
from agent_gateway.server_chat_control_routes import build_conversation_snapshot
from agent_gateway.server_models import ModelVersionSnapshot
from agent_gateway.server_tool_routes import (
  CONTINUE_STATUS_CONTINUED,
  CONTINUE_STATUS_REFUSED,
  CONTINUE_STATUS_UNKNOWN,
  classify_vote_outcome,
)
from agent_gateway.session import SessionStream
from agent_gateway.session import SlotReservedOutcome
from gateway_test_support.control_plane_identity import fake_identity_resolver
from model_authority.capabilities import CAPABILITY_IDS
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY


def _make_gateway_app(
  tmp_path: Path,
  *,
  resume_log_path: Path | None = None,
  current_model_version_resolver: Any = None,
):
  async def _creds_resolver(_api_key: str, _payload: Any) -> ResolverResult:
    return ResolverResult(
      user_id="alice",
      channel="excel",
      signed_in_person=True,
      auth_config=AuthConfig.from_dict(
        {"provider": "anthropic", "billing_mode": "byok", "api_key": "operator-key"}
      ),
      credential_principal="service",
      allow_service_for_interactive=True,
      risk_user_id=101,
      role="owner",
      user_email="alice@example.com",
      model_entitled_capabilities=CAPABILITY_IDS,
      model_entitled_keys=frozenset(INITIAL_MODEL_REGISTRY.models),
    )

  async def _build_chat_runtime(
    _session: Any,
    _request: Any,
    _channel: Any,
    _auth_manager: Any,
    *,
    storage_root: Path | None = None,
  ) -> ChatRuntime:
    raise RuntimeError("unused in snapshot unit tests")

  def _resume_resolver(
    *,
    resume_session_id: str,
    user_id: str,
    channel: str | None,
    api_key_hash: str,
  ) -> Path | Literal["not_found"]:
    if resume_log_path is not None and resume_session_id:
      return resume_log_path
    return "not_found"

  app = create_gateway_app(
    GatewayServerConfig(
      credentials_resolver=_creds_resolver,
      identity_resolver=fake_identity_resolver,
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      session_resume_resolver=_resume_resolver,
      build_chat_runtime=_build_chat_runtime,
      tenant_id="tenant-test",
    )
  )
  if current_model_version_resolver is not None:
    app.state.current_model_version_resolver = current_model_version_resolver
  return app


def test_classify_vote_outcome_exhaustively_covers_all_continue_statuses() -> None:
  """Fail-closed contract: every ContinueStatus literal maps to continued/refused/unknown."""
  all_statuses = set(get_args(ContinueStatus))
  assert len(all_statuses) == 22

  # Pairwise disjoint and complete partition.
  assert CONTINUE_STATUS_CONTINUED.isdisjoint(CONTINUE_STATUS_UNKNOWN)
  assert CONTINUE_STATUS_CONTINUED.isdisjoint(CONTINUE_STATUS_REFUSED)
  assert CONTINUE_STATUS_UNKNOWN.isdisjoint(CONTINUE_STATUS_REFUSED)
  assert (
    CONTINUE_STATUS_CONTINUED | CONTINUE_STATUS_UNKNOWN | CONTINUE_STATUS_REFUSED
  ) == all_statuses

  for status in sorted(all_statuses):
    outcome, reason_code, message = classify_vote_outcome(
      {"approval": {"state": "approved"}, "continuation": {"status": status}}
    )
    assert reason_code == status
    if status in CONTINUE_STATUS_CONTINUED:
      assert outcome == "continued"
      assert message is None
    elif status in CONTINUE_STATUS_UNKNOWN:
      assert outcome == "unknown"
      assert isinstance(message, str) and message.strip()
    else:
      assert outcome == "refused"
      assert isinstance(message, str) and message.strip()

  # cancellation_pending, conflict, and live-queue delivery.
  outcome, reason_code, message = classify_vote_outcome(
    {"status": "cancellation_pending", "approval": {"state": "approved"}}
  )
  assert outcome == "refused"
  assert reason_code == "cancellation_pending"
  assert message

  outcome, reason_code, message = classify_vote_outcome(
    {"outcome": "conflict", "approval": {"decision": "denied"}}
  )
  assert outcome == "refused"
  assert reason_code == "conflict"
  assert message and "denied" in message

  outcome, reason_code, message = classify_vote_outcome(
    {"status": "ok", "approval": {"state": "approved"}}
  )
  assert outcome == "continued"
  assert reason_code is None
  assert message is None


def test_chat_init_attach_if_in_use_reattaches_running_turn_and_streams_subscribe(
  tmp_path: Path,
) -> None:
  log_path = tmp_path / "sess_prior.jsonl"
  log_path.write_text("", encoding="utf-8")

  def _model_resolver(_session: Any, research_file_id: int) -> ModelVersionSnapshot:
    return ModelVersionSnapshot(
      research_file_id=research_file_id,
      model_id="mdl_nvda",
      version=3,
      pointer_epoch=5,
    )

  app = _make_gateway_app(
    tmp_path,
    resume_log_path=log_path,
    current_model_version_resolver=_model_resolver,
  )

  with TestClient(app) as client:
    # 1. Initial connect returns idle snapshot.
    init1 = client.post(
      "/api/chat/init",
      json={
        "api_key": "test-key",
        "schema_version": 1,
        "context": {"channel": "excel", "research_file_id": 17},
      },
    )
    assert init1.status_code == 200, init1.text
    body1 = init1.json()
    session_id = body1["session_id"]
    assert body1["snapshot"]["phase"] == "idle"
    assert body1["snapshot"]["last_seq"] == 0
    assert body1["snapshot"]["selected_model_version"] == {
      "research_file_id": 17,
      "model_id": "mdl_nvda",
      "version": 3,
      "pointer_epoch": 5,
    }

    # 2. Simulate an in-progress active turn bound to log_path.
    session = app.state.auth.session_store.get_session(session_id)
    assert session is not None
    session.resume_log_path = log_path

    class _RunningTask:
      def done(self) -> bool:
        return False

    ev_log = EventLog(session_id=session_id, first_seq=1)
    ev_log.append({"type": "text_delta", "text": "Streaming live..."})
    ev_log.append({"type": "text_delta", "text": " still running."})
    res = session.reserve_turn("chat")
    assert isinstance(res, SlotReservedOutcome)
    session.attach_turn(
      res.claim,
      SessionStream(
        event_log=ev_log,
        runner_task=_RunningTask(),  # type: ignore[arg-type]
        research_file_id=17,
        session=session,
      ),
    )

    # 3. Strict single-writer init (attach_if_in_use=False, default) still returns 409 in_use.
    strict_res = client.post(
      "/api/chat/init",
      json={
        "api_key": "test-key",
        "schema_version": 1,
        "resume_session_id": session_id,
        "context": {"channel": "excel"},
      },
    )
    assert strict_res.status_code == 409
    assert strict_res.json()["reason"] == "in_use"
    assert strict_res.json()["in_use_session_id"] == session_id

    # 4. Interactive reload (attach_if_in_use=True) returns 200 with fresh bearer bound to prior_session
    #    and live ConversationSnapshot (phase="running", last_seq=2), without expiring prior_session.
    attach_res = client.post(
      "/api/chat/init",
      json={
        "api_key": "test-key",
        "schema_version": 1,
        "resume_session_id": session_id,
        "attach_if_in_use": True,
        "context": {"channel": "excel"},
      },
    )
    assert attach_res.status_code == 200, attach_res.text
    attach_body = attach_res.json()
    assert attach_body["session_id"] == session_id
    assert attach_body["snapshot"]["phase"] == "running"
    assert attach_body["snapshot"]["last_seq"] == 2
    assert attach_body["snapshot"]["active_turn_id"]
    assert attach_body["snapshot"]["selected_model_version"]["model_id"] == "mdl_nvda"
    new_token = attach_body["session_token"]

    # 5. GET /api/chat/snapshot with the re-issued bearer returns the same running snapshot.
    snap_res = client.get(
      "/api/chat/snapshot",
      headers={"Authorization": f"Bearer {new_token}"},
    )
    assert snap_res.status_code == 200, snap_res.text
    snap_body = snap_res.json()
    assert snap_body["phase"] == "running"
    assert snap_body["last_seq"] == 2

    # 6. Complete the turn and verify GET /api/chat/subscribe?after_seq=0 replays live events.
    ev_log.append({"type": "stream_complete", "terminal_disposition": "completed"})
    sub_res = client.get(
      "/api/chat/subscribe?after_seq=0",
      headers={"Authorization": f"Bearer {new_token}"},
    )
    assert sub_res.status_code == 200
    assert "Streaming live..." in sub_res.text
    assert "stream_complete" in sub_res.text


@pytest.mark.asyncio
async def test_build_conversation_snapshot_ended_phase(tmp_path: Path) -> None:
  app = _make_gateway_app(tmp_path)
  with TestClient(app) as client:
    init_res = client.post(
      "/api/chat/init",
      json={
        "api_key": "test-key",
        "schema_version": 1,
        "context": {"channel": "excel"},
      },
    )
    assert init_res.status_code == 200
    session_id = init_res.json()["session_id"]
    session = app.state.auth.session_store.get_session(session_id)
    assert session is not None

    ev_log = EventLog(session_id=session_id, first_seq=1)
    ev_log.append({"type": "text_delta", "text": "Partial"})
    ev_log.append({"type": "stream_complete", "terminal_disposition": "interrupted"})
    session.last_replayable_turn = SessionStream(
      event_log=ev_log,
      runner_task=None,
      session=session,
    )

    snap = await build_conversation_snapshot(session, app_state=app.state)
    assert snap.phase == "ended"
    assert snap.ended_reason == "interrupted"
    assert snap.last_seq == 2
    assert snap.active_turn_id is None
