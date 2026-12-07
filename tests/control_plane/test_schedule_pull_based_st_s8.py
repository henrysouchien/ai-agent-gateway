"""Unmocked tests for SnapTrade pull-based analysis / operator-schedule isolation (w-3f8ffc, ST.S8)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_gateway.autonomous import RunOutput
from agent_gateway.control_plane.schedules import (
  AgentRunScheduleRunner,
  AgentRunScheduleStore,
  build_schedules_router,
)
from agent_gateway.session import AuthManager, SessionStore


class _NeverStartRegistry:
  def __init__(self) -> None:
    self.start_calls: list[dict[str, Any]] = []
    self._tenant_id = "test-tenant"
    self._approval_store = None
    self._approval_policy = None
    self.selection_policy = None

  def live_user_role(self, _user_id: str, _user_email: str | None) -> str:
    return "owner"

  async def start(self, **kwargs: Any) -> dict[str, Any]:
    self.start_calls.append(kwargs)
    raise AssertionError("cross-user operator schedule must never start")


def test_fire_record_refuses_cross_user_operator_authored_schedule(tmp_path: Path) -> None:
  store = AgentRunScheduleStore(tmp_path / "schedules.json")
  registry = _NeverStartRegistry()
  runner = AgentRunScheduleRunner(
    store_for=lambda _uid: store,
    autonomous_registry=registry,  # type: ignore[arg-type]
    approval_store=None,
  )
  record = {
    "schedule_id": "sched_cross_user",
    "name": "operator-pushed-briefing",
    "owner_user_id": "customer-42",
    "raw_user_id": "customer-42",
    "created_by": "operator-1",
    "dispatch_authored_by": "operator-1",
    "dispatch_role": "invite",
    "channel": "web",
    "dispatch": {
      "profile": "analyst",
      "mode": "task",
      "task": "Review holdings",
    },
  }
  result = asyncio.run(runner.fire_record_now(record, live_role="invite"))
  assert result is not None
  assert result["status"] == "failed"
  assert result["reason"] == "operator_schedule_cross_user_refused"
  assert "ST.S8" in result["error"]
  assert registry.start_calls == []


def test_operator_schedule_route_refuses_cross_user_target_params(tmp_path: Path) -> None:
  store = SessionStore(ttl=3600)
  auth = AuthManager(
    "test-secret-st-s8-at-least-32-bytes!!",
    {"test-key"},
    store,
  )
  session = store.create_session(
    "api-key-hash",
    user_id="operator-1",
    owner_user_id="operator-1",
    raw_user_id="operator-1",
    risk_user_id=1,
    role="owner",
    kind="control",
  )
  token = auth.issue_token(session)

  create_calls: list[tuple[Any, ...]] = []

  class _FakeJobs:
    async def create_schedule(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
      create_calls.append((args, kwargs))
      return {"status": "ok"}

  backend = SimpleNamespace(jobs=_FakeJobs())
  schedule_store = AgentRunScheduleStore(tmp_path / "schedules.json")
  app = FastAPI()
  app.include_router(
    build_schedules_router(
      auth=auth,
      operator_schedule_backend=backend,  # type: ignore[arg-type]
      agent_schedule_store_for=lambda _uid: schedule_store,
    ),
    prefix="/api/control",
  )

  with TestClient(app) as client:
    resp = client.post(
      "/api/control/schedules",
      headers={"Authorization": f"Bearer {token}"},
      json={
        "source": "jobs-mcp",
        "name": "push-to-customer",
        "job_type": "analyst_briefing",
        "frequency": "daily",
        "params": {"user_id": "customer-99"},
      },
    )

  assert resp.status_code == 403, resp.text
  detail = resp.json()["detail"]
  assert detail["error"] == "operator_schedule_pull_only_refused"
  assert "ST.S8" in detail["message"]
  assert create_calls == []


def test_telegram_summary_refuses_cross_user_operator_delivery(monkeypatch) -> None:
  from api.agent.autonomous import delivery

  posts: list[tuple[str, dict[str, Any]]] = []

  class _FakeRequests:
    @staticmethod
    def post(url: str, *, json: dict[str, Any], timeout: int = 10) -> Any:
      posts.append((url, json))
      raise AssertionError("Telegram HTTP post must never be called for cross-user delivery")

  monkeypatch.setattr(delivery, "_telegram_held", lambda: False)
  monkeypatch.setattr(
    delivery,
    "telegram_credentials_for_profile",
    lambda _profile: ("bot-token", "chat-123"),
  )
  run_output = RunOutput(
    response="Trade ideas for holdings",
    tools_used=[],
    usage={},
    error=None,
    timed_out=False,
  )
  delivered = delivery.send_telegram_summary(
    "analyst",
    run_output,
    "briefing.md",
    requests_module=_FakeRequests,
    schedule_authored_by="operator-1",
    owner_user_id="customer-42",
  )
  assert delivered is False
  assert posts == []


def test_new_account_starts_with_zero_active_schedules_strictly_opt_in(tmp_path: Path) -> None:
  """Henry 2026-12-03 decision (1c): zero schedules active by default on new accounts."""
  session_store = SessionStore(ttl=3600)
  auth = AuthManager(
    "test-secret-st-s8-opt-in-32-bytes!!",
    {"test-key"},
    session_store,
  )
  customer_session = session_store.create_session(
    "api-key-hash",
    user_id="customer-new-101",
    owner_user_id="customer-new-101",
    raw_user_id="customer-new-101",
    risk_user_id=101,
    role="invite",
    kind="chat",
  )
  token = auth.issue_token(customer_session)

  class _FakeScheduler:
    def list_jobs(self) -> list[dict[str, Any]]:
      return [{"name": "daily-risk-pack", "enabled": True, "label": "com.henrychien.daily-risk-pack"}]

  class _FakeJobs:
    async def list_schedules(self) -> list[dict[str, Any]]:
      return [{"schedule_id": "op-1", "name": "operator-job", "enabled": True, "job_type": "pack", "frequency": "daily"}]

  backend = SimpleNamespace(scheduler=_FakeScheduler(), jobs=_FakeJobs(), label_prefix="com.henrychien.")
  app = FastAPI()
  app.include_router(
    build_schedules_router(
      auth=auth,
      operator_schedule_backend=backend,  # type: ignore[arg-type]
      agent_schedule_store_for=lambda uid: AgentRunScheduleStore(tmp_path / uid / "schedules.json"),
    ),
    prefix="/api/control",
  )

  with TestClient(app) as client:
    resp = client.get(
      "/api/control/schedules",
      headers={"Authorization": f"Bearer {token}"},
    )
  assert resp.status_code == 200, resp.text
  assert resp.json() == {"schedules": []}


def test_scheduled_risk_review_defaults_to_monitoring_only_unless_trade_ideas_opted_in(
  tmp_path: Path,
) -> None:
  """Henry 2026-12-03 decision (1c): scheduled daily risk/briefing runs stay monitoring-only unless opted in."""
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.control_plane.schedules import CreateAgentRunScheduleRequest
  from agent_gateway.single_user_policy import SingleUserApprovalPolicy

  session_store = SessionStore(ttl=3600)
  session = session_store.create_session(
    "api-key-hash",
    user_id="customer-77",
    owner_user_id="customer-77",
    raw_user_id="customer-77",
    risk_user_id=77,
    role="invite",
    kind="chat",
  )
  schedule_store = AgentRunScheduleStore(tmp_path / "schedules.json")
  approval_store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  approval_policy = SingleUserApprovalPolicy(store=approval_store)

  class _CapturingRegistry:
    def __init__(self) -> None:
      self.start_calls: list[dict[str, Any]] = []
      self._tenant_id = "test-tenant"
      self._approval_store = approval_store
      self._approval_policy = approval_policy
      self.selection_policy = None

    def set_user_event_bus(self, _bus: Any) -> None:
      return None

    def live_user_role(self, _user_id: str, _user_email: str | None) -> str:
      return "invite"

    async def start(self, **kwargs: Any) -> dict[str, Any]:
      self.start_calls.append(kwargs)
      return {"run_id": f"run-{len(self.start_calls)}", "status": "started"}

  registry = _CapturingRegistry()
  runner = AgentRunScheduleRunner(
    store_for=lambda _uid: schedule_store,
    autonomous_registry=registry,  # type: ignore[arg-type]
    approval_store=approval_store,
  )

  default_record = schedule_store.create(
    CreateAgentRunScheduleRequest.model_validate({
      "kind": "agent_run_schedule",
      "name": "daily-risk-monitoring",
      "timezone": "America/New_York",
      "cadence": {"type": "daily", "time_of_day": "08:00"},
      "dispatch": {
        "kind": "autonomous",
        "profile": "advisor",
        "mode": "skill",
        "skill": "risk-review",
      },
    }),
    session,
  )
  assert "trade_ideas_opt_in" not in default_record["dispatch"]

  opted_in_record = schedule_store.create(
    CreateAgentRunScheduleRequest.model_validate({
      "kind": "agent_run_schedule",
      "name": "daily-risk-with-ideas",
      "timezone": "America/New_York",
      "cadence": {"type": "daily", "time_of_day": "08:30"},
      "dispatch": {
        "kind": "autonomous",
        "profile": "advisor",
        "mode": "skill",
        "skill": "risk-review",
        "trade_ideas_opt_in": True,
      },
    }),
    session,
  )
  assert opted_in_record["dispatch"]["trade_ideas_opt_in"] is True

  res_default = asyncio.run(runner.fire_record_now(default_record, live_role="invite"))
  assert res_default is not None and res_default["status"] == "started"
  assert len(registry.start_calls) == 1
  assert "Do not generate unsolicited trade ideas" in (registry.start_calls[0]["context"] or "")

  res_opt_in = asyncio.run(runner.fire_record_now(opted_in_record, live_role="invite"))
  assert res_opt_in is not None and res_opt_in["status"] == "started"
  assert len(registry.start_calls) == 2
  assert "trade_ideas_opt_in=true" in (registry.start_calls[1]["context"] or "")
