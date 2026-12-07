"""Session run attribution: case, purpose and agent ride the session.

`/api/chat/init` takes `context.run`; the session records it, the log's `attach`
event writes it, children inherit it, and every spend row the session books
carries `run_case`, `run_purpose`, `run_agent`. An absent field defaults; a
present malformed `context.run` — including null — is refused.
"""

from __future__ import annotations

# ruff: noqa: E402

import asyncio
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.runner_session_events import build_attach_event
from agent_gateway.session import (
  DEFAULT_RUN_ATTRIBUTION,
  AuthManager,
  GatewaySession,
  child_gateway_session,
  normalize_run_attribution,
  run_attribution_spend_attrs,
  run_context_from_env,
)
from control_plane.test_dispatch_pr5b import (
  API_KEY as DISPATCH_API_KEY,
  _headers as _dispatch_headers,
  _make_app as _make_dispatch_app,
  _with_model_entitlements,
)
from hank_model_transport.spend_metering import ambient_spend_attrs
from test_session_resume import (
  API_KEY as RESUME_API_KEY,
  _events,
  _make_app,
  _ready_session,
  _ResumeResolver,
  _turn,
)
from test_server_multi_user import _ReplayProvider
from test_spend_metering import (
  _drain,
  _install_sdk,
  _meter,
  _Provider,
  _ok_step,
  _risk_session,
  _rows,
  _runner,
  _sdk_result,
  _sdk_runner,
)

LONG_CASE = "excel-pane-approve-button-disappears-from-the-accessibility-tree-when-the-artifact-tab-activates"
RUN = {"case": "live-run-token-efficiency", "purpose": "witness", "agent": "tokens"}
NONE_UNKNOWN = {"case": "none", "purpose": "unknown", "agent": "unknown"}


# ── the normalizer: each field its own claim ───────────────────────────────────────


def test_default_attribution_names_no_case_purpose_or_agent() -> None:
  assert DEFAULT_RUN_ATTRIBUTION == NONE_UNKNOWN
  assert GatewaySession(
    session_id="s", api_key_hash="k", created_at=0, expires_at=1, user_id="u",
  ).run_attribution == NONE_UNKNOWN


@pytest.mark.parametrize("raw", [None, {}])
def test_an_absent_run_or_field_reads_as_the_defaults(raw: Any) -> None:
  assert normalize_run_attribution(raw) == NONE_UNKNOWN
  assert normalize_run_attribution({"agent": "RUNNER"}) == {
    "case": "none", "purpose": "unknown", "agent": "runner",
  }


def test_a_present_null_field_is_refused() -> None:
  with pytest.raises(ValueError, match=r"context\.run\.case must be a non-empty slug"):
    normalize_run_attribution({"case": None, "purpose": "witness"})


def test_well_formed_fields_are_case_folded_never_truncated() -> None:
  assert len(LONG_CASE) == 96
  sent = {"case": LONG_CASE, "purpose": "sitting-leg", "agent": "TOKENS"}
  assert normalize_run_attribution(sent) == {
    "case": LONG_CASE, "purpose": "sitting-leg", "agent": "tokens",
  }
  boundary = {"case": "C" * 200, "purpose": "P.q_r-1", "agent": "A" * 200}
  assert normalize_run_attribution(boundary) == {
    "case": "c" * 200, "purpose": "p.q_r-1", "agent": "a" * 200,
  }


@pytest.mark.parametrize("raw", ["TOKENS", ["case"], 7, 12])
def test_a_present_non_object_run_is_refused(raw: Any) -> None:
  with pytest.raises(ValueError, match="context.run must be an object"):
    normalize_run_attribution(raw)


def test_unknown_run_keys_are_refused() -> None:
  with pytest.raises(ValueError, match="context.run contains unknown keys"):
    normalize_run_attribution({"case": "c", "Cas": "typo"})


@pytest.mark.parametrize(
  ("key", "bad"),
  [
    ("case", "has space"),
    ("case", "live run!"),
    ("case", ""),
    ("purpose", "a/b"),
    ("purpose", "x" * 201),
    ("agent", 12),
    ("agent", ["a"]),
    ("agent", True),
    ("case", "ünï"),
    ("case", "line\nbreak"),
    ("purpose", "trailing\n"),
    ("agent", {"nested": "x"}),
  ],
)
def test_a_present_malformed_field_is_refused(key: str, bad: Any) -> None:
  raw = {"case": "ok", "purpose": "witness", "agent": "EDGE", key: bad}
  with pytest.raises(ValueError, match=rf"context\.run\.{key} must match"):
    normalize_run_attribution(raw)


def test_spend_attrs_name_the_three_ledger_keys() -> None:
  assert run_attribution_spend_attrs(RUN) == {
    "run_case": RUN["case"], "run_purpose": RUN["purpose"], "run_agent": RUN["agent"],
  }
  assert run_attribution_spend_attrs(None) == {
    "run_case": "none", "run_purpose": "unknown", "run_agent": "unknown",
  }


def test_the_environment_fragment_omits_unset_and_refuses_malformed() -> None:
  assert run_context_from_env({}) == {}
  assert run_context_from_env({"HANK_RUN_CASE": ""}) == {}
  assert run_context_from_env({"AGENT_NAME": "TOKENS "}) == {"run": {"agent": "tokens"}}
  assert run_context_from_env({"HANK_RUN_CASE": "  live"}) == {"run": {"case": "live"}}
  assert run_context_from_env(
    {"AGENT_NAME": "TOKENS", "HANK_RUN_CASE": "c", "HANK_RUN_PURPOSE": "witness", "PATH": "/bin"},
  ) == {"run": {"agent": "tokens", "case": "c", "purpose": "witness"}}
  assert run_context_from_env({"HANK_RUN_PURPOSE": "edit-loop"}) == {"run": {"purpose": "edit-loop"}}
  with pytest.raises(ValueError, match="Invalid HANK_RUN_CASE run attribution slug"):
    run_context_from_env({"HANK_RUN_CASE": "my case"})
  with pytest.raises(ValueError, match="Invalid HANK_RUN_CASE run attribution slug"):
    run_context_from_env({"HANK_RUN_CASE": "   "})
  with pytest.raises(ValueError, match="Invalid HANK_RUN_CASE run attribution slug"):
    run_context_from_env({"HANK_RUN_CASE": "c" * 201})


# ── the attach event ───────────────────────────────────────────────────────────────


def _attach(run: Any) -> dict[str, Any]:
  return build_attach_event(
    gateway_session_id="sess", started_at=1.0, client_kind="cli", hostname="host",
    user_id="alice", channel="cli", api_key_hash="abc", caller_kind="human", run=run,
  )


def test_attach_event_writes_the_run_beside_the_owner_fields() -> None:
  event = _attach(RUN)
  assert event["run"] == RUN
  assert (event["user_id"], event["channel"], event["api_key_hash"]) == ("alice", "cli", "abc")


def test_attach_event_without_a_run_reads_none_unknown_unknown() -> None:
  assert _attach(None)["run"] == NONE_UNKNOWN
  assert build_attach_event(
    gateway_session_id="sess", started_at=1.0, client_kind="cli", hostname="host",
    user_id="alice", channel="cli", api_key_hash="abc", caller_kind="human",
  )["run"] == NONE_UNKNOWN


def test_attach_event_names_the_autonomous_run_its_writer_attaches_as() -> None:
  # A chat session's attach names no run; an autonomous run's names its control run.
  assert "control_run_id" not in _attach(RUN)
  assert build_attach_event(
    gateway_session_id="bg_7", started_at=1.0, client_kind="autonomous", hostname="host",
    user_id="7", channel="mcp", api_key_hash=None, caller_kind="agent", control_run_id="run-7",
  )["control_run_id"] == "run-7"


# ── /api/chat/init → session → attach event ────────────────────────────────────────


def _init(client: TestClient, context: dict[str, Any] | None, **extra: Any) -> dict[str, Any]:
  payload: dict[str, Any] = {"api_key": RESUME_API_KEY, "user_id": "alice", **extra}
  if context is not None:
    payload["context"] = context
  response = client.post("/api/chat/init", json=payload)
  assert response.status_code == 200, response.text
  return response.json()


def _session_run(client: TestClient, init: dict[str, Any]) -> dict[str, str]:
  session = client.app.state.auth.session_store.get_session(init["session_id"])  # type: ignore[attr-defined]
  assert session is not None
  return session.run_attribution


def _first_attach(tmp_path: Path, context: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, str]]:
  logs_dir = tmp_path / "logs"
  app = _make_app(logs_dir, _ReplayProvider(["ok"]), None)
  with TestClient(app) as client:
    init = _init(client, context)
    run = _session_run(client, init)
    ready = _ready_session(client, init)
    _turn(client, ready, "hello")
  log_path = logs_dir / f"agentsess_{init['session_id']}_alice.jsonl"
  [attach] = [event for event in _events(log_path) if event["type"] == "attach"]
  return attach, run


@pytest.mark.parametrize(
  ("context", "expected"),
  [
    pytest.param({"channel": "excel", "run": RUN}, RUN, id="valid"),
    pytest.param(
      {"channel": "excel", "run": {"case": LONG_CASE, "purpose": "sitting-leg", "agent": "RUNNER"}},
      {"case": LONG_CASE, "purpose": "sitting-leg", "agent": "runner"},
      id="96-char-queue-slug-is-never-truncated",
    ),
    pytest.param(
      {"channel": "excel", "run": {"case": "c", "purpose": "Witness", "agent": "TOKENS"}},
      {"case": "c", "purpose": "witness", "agent": "tokens"},
      id="case-folded",
    ),
    pytest.param({"channel": "excel"}, NONE_UNKNOWN, id="no-run"),
    pytest.param(None, NONE_UNKNOWN, id="no-context"),
  ],
)
def test_init_records_run_on_the_session_and_the_first_attach_event(
  tmp_path: Path, context: dict[str, Any] | None, expected: dict[str, str],
) -> None:
  attach, session_run = _first_attach(tmp_path, context)
  assert session_run == expected
  assert attach["run"] == expected
  assert (attach["user_id"], attach["channel"]) == ("alice", "excel")


@pytest.mark.parametrize(
  "run",
  [
    "TOKENS",
    {"case": "live run!", "purpose": "witness", "agent": 12},
    {"case": "c", "Cas": "typo"},
    {"agent": ""},
    {"case": None},
  ],
)
def test_init_refuses_a_present_malformed_run(tmp_path: Path, run: Any) -> None:
  app = _make_app(tmp_path / "logs", _ReplayProvider(["ok"]), None)
  with TestClient(app) as client:
    response = client.post(
      "/api/chat/init",
      json={"api_key": RESUME_API_KEY, "user_id": "alice", "context": {"channel": "excel", "run": run}},
    )
  assert response.status_code == 422, response.text
  assert response.json()["error"] == "invalid_run_attribution"


def test_control_session_refuses_a_present_malformed_run() -> None:
  app = _make_dispatch_app({})
  with TestClient(app) as client:
    response = client.post(
      "/api/control/session",
      json={
        "api_key": DISPATCH_API_KEY,
        "user_id": "alice",
        "context": {"channel": "tui", "run": {"agent": "live run!"}},
      },
    )
  assert response.status_code == 422, response.text
  assert "context.run.agent" in response.json()["message"]


def _session_ids(client: TestClient) -> set[str]:
  return set(client.app.state.auth.session_store.sessions)  # type: ignore[attr-defined]


def test_a_present_null_run_is_refused_before_any_session_mutation(tmp_path: Path) -> None:
  logs_dir = tmp_path / "logs"
  resolver = _ResumeResolver()
  app = _make_app(logs_dir, _ReplayProvider(["one", "two"]), resolver)
  with TestClient(app) as client:
    first = _init(client, {"channel": "excel", "run": RUN})
    _turn(client, _ready_session(client, first), "first")
    log_path = logs_dir / f"agentsess_{first['session_id']}_alice.jsonl"
    resolver.outcomes[first["session_id"]] = log_path
    prior = client.app.state.auth.session_store.get_session(first["session_id"])  # type: ignore[attr-defined]
    assert prior is not None
    before = _session_ids(client)
    for run in (None, {"case": None}):
      response = client.post(
        "/api/chat/init",
        json={
          "api_key": RESUME_API_KEY,
          "user_id": "alice",
          "resume_session_id": first["session_id"],
          "context": {"channel": "excel", "run": run},
        },
      )
      assert response.status_code == 422, response.text
      assert _session_ids(client) == before
      assert client.app.state.auth.session_store.get_session(first["session_id"]) is prior  # type: ignore[attr-defined]
    fresh = client.post(
      "/api/chat/init",
      json={"api_key": RESUME_API_KEY, "user_id": "alice", "context": {"channel": "excel", "run": None}},
    )
    assert fresh.status_code == 422, fresh.text
    assert _session_ids(client) == before

  control = _make_dispatch_app({})
  with TestClient(control) as client:
    before = _session_ids(client)
    response = client.post(
      "/api/control/session",
      json={"api_key": DISPATCH_API_KEY, "user_id": "alice", "context": {"channel": "tui", "run": None}},
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == "context.run must be a mapping"
    assert _session_ids(client) == before
    field_null = client.post(
      "/api/control/session",
      json={
        "api_key": DISPATCH_API_KEY,
        "user_id": "alice",
        "context": {"channel": "tui", "run": {"case": None}},
      },
    )
    assert field_null.status_code == 422, field_null.text
    assert _session_ids(client) == before


def test_signed_envelope_carries_the_parent_run_and_not_agent_name(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  """`runs.py` and `continue_approval` both enter `AutonomousRegistry.start`.

  The signed envelope, not `AGENT_NAME`, is what the authenticated child records.
  """
  import os
  from contextlib import ExitStack
  from types import SimpleNamespace

  from agent_gateway import autonomous_runner
  from agent_gateway.control_plane import autonomous_approval_delivery
  from test_autonomous_capability_handoff import _FakeProcess, _registry

  root = Path(__file__).resolve().parents[3]
  monkeypatch.syspath_prepend(str(root))
  monkeypatch.syspath_prepend(str(root / "api"))
  from api.agent.autonomous.child_authentication import authenticate_autonomous_child

  monkeypatch.setenv("AGENT_NAME", "NOT-THE-RUN")
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", lambda *_args: None)
  admitted: list[Any] = []
  child_envs: list[dict[str, str]] = []

  async def fake_exec(*_args: Any, **kwargs: Any) -> _FakeProcess:
    child_env = dict(kwargs["env"])
    child_envs.append(child_env)

    def duplicate_optional(name: str) -> int | None:
      return os.dup(int(child_env[name])) if name in child_env else None

    admission = authenticate_autonomous_child(
      os.dup(int(child_env["AGENT_AUTONOMOUS_EVENT_CHANNEL_FD"])),
      os.dup(int(child_env["AGENT_AUTONOMOUS_CLAIM_BROKER_FD"])),
      duplicate_optional("AGENT_AUTONOMOUS_APPROVAL_CHANNEL_FD"),
      inherited_session_log_root_fd=duplicate_optional("AGENT_SESSION_LOG_ROOT_FD"),
      inherited_session_log_active_fd=duplicate_optional("AGENT_SESSION_LOG_ACTIVE_FD"),
      inherited_session_log_meta_fd=duplicate_optional("AGENT_SESSION_LOG_META_FD"),
      environ=child_env,
    )
    with ExitStack() as resources:
      resources.callback(admission.event_channel.close)
      resources.callback(admission.claim_signer.close)
      resources.callback(admission.verified_session_log.close)
      if admission.approval_channel is not None:
        resources.callback(admission.approval_channel.close)
      admitted.append(admission.gateway_session)
      assert admission.envelope.run_attribution == RUN
    return _FakeProcess()

  monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
  registry = _registry(tmp_path)

  async def launch() -> Any:
    payload = await registry.start(
      role="owner", profile="analyst", mode="skill", skill="risk.scan",
      user_id="42", user_email="owner@example.com", owner_user_id="42",
      run_attribution=dict(RUN),
    )
    await registry.wait(payload["task_id"], timeout_sec=1)
    return payload

  payload = asyncio.run(launch())
  assert child_envs
  assert "AGENT_NAME" not in child_envs[0]
  assert "HANK_RUN_CASE" not in child_envs[0]
  assert "HANK_RUN_PURPOSE" not in child_envs[0]
  child = admitted[0]
  assert child.run_attribution == RUN
  attach = build_attach_event(
    gateway_session_id=child.session_id, started_at=1.0, client_kind="cli", hostname="host",
    user_id=child.user_id, channel=child.channel, api_key_hash=child.api_key_hash,
    caller_kind=child.caller_kind,
    run=child.run_attribution,
  )
  assert attach["run"] == RUN
  assert run_attribution_spend_attrs(child.run_attribution) == {
    "run_case": RUN["case"], "run_purpose": RUN["purpose"], "run_agent": RUN["agent"],
  }
  record = registry._tasks[payload["task_id"]]
  assert record.run_attribution == RUN

  launches: list[dict[str, Any]] = []

  async def capture_start(**kwargs: Any) -> dict[str, str]:
    launches.append(kwargs)
    return {"run_id": "run-successor", "task_id": "bg_successor"}

  class _Store:
    async def _locate_request_for_decision(self, **_kwargs: Any) -> Any:
      return (
        SimpleNamespace(session_id=record.task_id),
        SimpleNamespace(job_id="job-1", tool_call_id="call-1"),
        "nonce-1",
      )

    async def _read_executable_binding_for_executor(self, **_kwargs: Any) -> Any:
      return (SimpleNamespace(), SimpleNamespace(decision="approved", decision_reason=None))

    async def _read_completed_executable_result_for_executor(self, **_kwargs: Any) -> None:
      return None

  record.state = "awaiting_approval"
  record.reaper_task = None
  record.approval_continuation = {"approval_id": "ap-1"}
  monkeypatch.setattr(registry, "_approval_store", _Store())
  monkeypatch.setattr(registry, "start", capture_start)
  monkeypatch.setattr(
    autonomous_approval_delivery,
    "decided_approval_continuation",
    lambda **_kwargs: autonomous_approval_delivery.DecidedApprovalContinuation(
      signed={"approval_id": "ap-1", "decision": "denied"}, claim_token=None,
    ),
  )

  async def continue_parked() -> Any:
    return await registry.continue_approval(approval_id="ap-1", tenant_storage_id="42")

  outcome = asyncio.run(continue_parked())
  assert outcome is not None and outcome.status == "delivered"
  assert launches[0]["run_attribution"] == record.run_attribution == RUN



def test_resume_ownership_ignores_run_and_each_attach_records_its_own(tmp_path: Path) -> None:
  logs_dir = tmp_path / "logs"
  resolver = _ResumeResolver()
  with TestClient(_make_app(logs_dir, _ReplayProvider(["one"]), resolver)) as client:
    first = _init(client, {"channel": "excel", "run": RUN})
    _turn(client, _ready_session(client, first), "first")
  log_path = logs_dir / f"agentsess_{first['session_id']}_alice.jsonl"
  resolver.outcomes[first["session_id"]] = log_path

  other = {"case": "another-case", "purpose": "replay", "agent": "RUNNER"}
  folded_other = {"case": "another-case", "purpose": "replay", "agent": "runner"}
  with TestClient(_make_app(logs_dir, _ReplayProvider(["two"]), resolver)) as client:
    resumed = _init(
      client, {"channel": "excel", "run": other}, resume_session_id=first["session_id"],
    )
    _turn(client, _ready_session(client, resumed), "second")

  # The resolver is asked only for the three owner fields: `run` never enters.
  assert resolver.calls == [{
    "resume_session_id": first["session_id"],
    "user_id": "alice",
    "channel": "excel",
    "api_key_hash": AuthManager.hash_api_key(RESUME_API_KEY),
  }]
  attaches = [event for event in _events(log_path) if event["type"] == "attach"]
  assert [event["run"] for event in attaches] == [RUN, folded_other]


# ── children inherit ───────────────────────────────────────────────────────────────


def _parent(**changes: Any) -> GatewaySession:
  return dataclasses.replace(_risk_session("parent"), channel="cli", run_attribution=dict(RUN), **changes)


def test_child_gateway_session_inherits_a_copy_of_the_run() -> None:
  parent = _parent()
  child = child_gateway_session(
    parent, session_id="child", tenant=None, auth_config={"provider": "anthropic"},
    user_id="alice", user_email=None,
  )
  assert child.run_attribution == RUN
  assert child.run_attribution is not parent.run_attribution


def _control_session(client: TestClient, app: Any, run: dict[str, Any] | None) -> dict[str, Any]:
  context: dict[str, Any] = {"channel": "tui"}
  if run is not None:
    context["run"] = run
  response = client.post(
    "/api/control/session",
    json={"api_key": DISPATCH_API_KEY, "user_id": "alice", "context": context},
  )
  assert response.status_code == 200, response.text
  return _with_model_entitlements(app, response.json())


def test_control_session_binds_run_and_dispatched_chat_runs_inherit_it() -> None:
  captured: dict[str, Any] = {}
  app = _make_dispatch_app(captured)
  with TestClient(app) as client:
    control = _control_session(client, app, RUN)
    stored_control = app.state.auth.session_store.get_session(control["session_id"])
    assert stored_control is not None and stored_control.run_attribution == RUN

    dispatched = client.post(
      "/api/control/runs",
      headers=_dispatch_headers(control),
      json={"kind": "chat", "message": "go", "channel": "tui", "context": {"run": {"agent": "spoofed"}}},
    )
    assert dispatched.status_code == 200, dispatched.text
    body = dispatched.json()
    chat_session = app.state.auth.session_store.get_session(body["chat_session_id"])
    assert chat_session is not None
    assert chat_session.run_attribution == RUN
    assert captured["request_context"]["run"] == RUN

    # A continuation carries the run session's own attribution, not the request's.
    captured.clear()
    continued = client.post(
      f"/api/control/runs/{body['chat_session_id']}/messages",
      headers={"Authorization": f"Bearer {body['chat_session_token']}"},
      json={
        "messages": [{"role": "user", "content": "go"}, {"role": "user", "content": "again"}],
        "context": {"run": {"agent": "spoofed"}},
        "request_id": "again-1",
      },
    )
    assert continued.status_code == 200, continued.text
    assert captured["request_context"]["run"] == RUN


def test_control_session_without_a_run_dispatches_runs_that_read_the_defaults() -> None:
  captured: dict[str, Any] = {}
  app = _make_dispatch_app(captured)
  with TestClient(app) as client:
    control = _control_session(client, app, None)
    dispatched = client.post(
      "/api/control/runs",
      headers=_dispatch_headers(control),
      json={"kind": "chat", "message": "go", "channel": "tui"},
    )
    assert dispatched.status_code == 200, dispatched.text
    chat_session = app.state.auth.session_store.get_session(dispatched.json()["chat_session_id"])
    assert chat_session is not None and chat_session.run_attribution == NONE_UNKNOWN
    assert captured["request_context"]["run"] == NONE_UNKNOWN


# ── the spend row ──────────────────────────────────────────────────────────────────


def _attrs(row: dict[str, Any]) -> dict[str, Any]:
  return json.loads(row["attrs_json"]) if row["attrs_json"] else {}


def _run_keys(attrs: dict[str, Any]) -> dict[str, Any]:
  return {key: value for key, value in attrs.items() if key.startswith("run_")}


EXPECTED_SPEND = {"run_case": RUN["case"], "run_purpose": RUN["purpose"], "run_agent": RUN["agent"]}


def test_a_runner_turn_books_the_sessions_run_on_its_spend_row() -> None:
  session = dataclasses.replace(_risk_session("sess-spend"), run_attribution=dict(RUN))
  runner, _ = _runner(_Provider(_ok_step()), session=session)

  asyncio.run(runner.run(messages=[{"role": "user", "content": "go"}]))

  [row] = _rows()
  assert row["call_site"] == "chat_turn"
  assert _run_keys(_attrs(row)) == EXPECTED_SPEND
  assert _attrs(row)["capability_id"]  # the meter's own attrs survive


def test_a_session_with_no_attribution_books_none_unknown_unknown() -> None:
  runner, _ = _runner(_Provider(_ok_step()), session=_risk_session("sess-spend"))
  asyncio.run(runner.run(messages=[{"role": "user", "content": "go"}]))
  [row] = _rows()
  assert _run_keys(_attrs(row)) == {
    "run_case": "none", "run_purpose": "unknown", "run_agent": "unknown",
  }


def test_a_metered_call_a_tool_makes_mid_turn_inherits_the_sessions_run(monkeypatch: pytest.MonkeyPatch) -> None:
  session = dataclasses.replace(_risk_session("sess-spend"), run_attribution=dict(RUN))
  runner, _ = _runner(_Provider(_ok_step()), session=session)

  async def tool_model_call(*args: Any, **kwargs: Any) -> Any:
    meter = _meter(_Provider(_ok_step()), call_site="citation_judge")
    meter.enforce()
    meter.record(tokens={}, shadow_cost_usd=0.1)
    return None

  monkeypatch.setattr(runner, "_execute_tool_call_unattributed", tool_model_call)
  asyncio.run(runner.execute_tool_call("test-id", "test-model-tool", {}))

  [row] = _rows()
  assert row["call_site"] == "citation_judge"
  assert _run_keys(_attrs(row)) == EXPECTED_SPEND


def test_an_sdk_run_books_the_sessions_run(monkeypatch: pytest.MonkeyPatch) -> None:
  class _StreamEvent:
    event = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "x"}}

  _install_sdk(monkeypatch, [_StreamEvent(), _sdk_result()])
  session = dataclasses.replace(_risk_session("sess-sdk-spend"), run_attribution=dict(RUN))
  runner = _sdk_runner(session=session)
  original = runner._handle_stream_event

  def during_stream(event: dict[str, Any]) -> None:
    meter = _meter(_Provider(_ok_step()), call_site="sdk_stream")
    meter.enforce()
    meter.record(tokens={}, shadow_cost_usd=0.01)
    original(event)

  monkeypatch.setattr(runner, "_handle_stream_event", during_stream)
  asyncio.run(runner.run([{"role": "user", "content": "go"}]))

  rows = _rows()
  by_site = {row["call_site"]: row for row in rows}
  assert set(by_site) == {"sdk_stream", "agent_sdk"}
  assert _run_keys(_attrs(by_site["sdk_stream"])) == EXPECTED_SPEND
  assert _run_keys(_attrs(by_site["agent_sdk"])) == EXPECTED_SPEND


def test_a_call_outside_any_session_books_no_run_keys() -> None:
  asyncio.run(_drain(_meter(_Provider(_ok_step()))))
  [row] = _rows()
  assert _run_keys(_attrs(row)) == {}


def test_ambient_attrs_nest_and_the_callers_explicit_attrs_win() -> None:
  with ambient_spend_attrs(run_case="outer", run_agent="A"):
    with ambient_spend_attrs(run_case="inner"):
      inner = _meter(_Provider(_ok_step()), attrs={"run_agent": "explicit", "x": 1})
    outer = _meter(_Provider(_ok_step()))
  after = _meter(_Provider(_ok_step()))
  for meter in (inner, outer, after):
    asyncio.run(_drain(meter))

  inner_row, outer_row, after_row = (_attrs(row) for row in _rows())
  assert _run_keys(inner_row) == {"run_case": "inner", "run_agent": "explicit"} and inner_row["x"] == 1
  assert _run_keys(outer_row) == {"run_case": "outer", "run_agent": "A"}
  assert _run_keys(after_row) == {}
