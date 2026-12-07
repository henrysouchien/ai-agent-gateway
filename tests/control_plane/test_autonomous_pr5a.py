from __future__ import annotations

import asyncio
import fcntl
import hashlib
from itertools import count
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import httpx2
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from agent_gateway.autonomous_launch_envelope import (
  AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
  verify_autonomous_launch_envelope,
)
from model_authority.bind import CapabilityBind
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY
from agent_gateway.control_plane import runs_helpers as helpers_module
from agent_gateway.control_plane import runs_models as models_module
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway.launch_facts import LaunchFacts
from agent_gateway.skill_limits import (
  AutonomousSkillAdmissionPolicy,
  SkillExecutionLimits,
)
from agent_gateway.session import GatewaySession
from agent_gateway.tool_availability import parse_tool_rules_document

from .manifest_helpers import TASK_MANIFEST_VERSION, read_run_manifest, store_run_manifest, write_v6_manifest
from gateway_test_support.control_plane_identity import fake_identity_resolver
from gateway_test_support.control_plane_autonomous import (
  API_KEY,
  HMAC_KEY,
  _MODEL_ENTRY,
  _SERVICE_HANDLE,
  _install_fake_spawn,
  _make_app,
)


def test_control_plane_run_status_vocab_normalizes_internal_states() -> None:
  assert helpers_module._autonomous_state("blocked") == "failed"
  assert helpers_module._autonomous_state("budget_limited") == "interrupted"
  assert helpers_module._autonomous_state("remediating") == "running"
  assert helpers_module._TERMINAL_RUN_STATES == {
    "completed",
    "failed",
    "interrupted",
    "cancelled",
    "paused",
  }


def test_chat_run_projection_ignores_child_terminal_events() -> None:
  session = GatewaySession(
    session_id="parent-chat",
    api_key_hash="hash",
    created_at=100,
    expires_at=200,
    user_id="alice",
  )
  session.event_history.append({
    "type": "error",
    "error": "child failed",
    "sub_agent_id": "sub0:spawned",
  })
  session.event_history.append({
    "type": "stream_complete",
    "terminal_disposition": "completed",
    "sub_agent_id": "sub0:resumed",
  })
  session.event_history.append({
    "type": "stream_complete",
    "terminal_disposition": "interrupted",
  })

  run = helpers_module._chat_run_from_session(session)

  assert run.state == "interrupted"




def _write_resumable_skill(skills_dir: Path) -> None:
  skills_dir.mkdir(parents=True, exist_ok=True)
  (skills_dir / "resumable-skill.md").write_text(
    """---
name: resumable-skill
execution_class: node.implement
description: Resumable test skill
agent_callable: true
resumable: true
mutation_mode: read_only
required_context: []
requires_portfolio_context: false
catalog: false
semantic_metadata:
  contract_name: skill-metadata
  schema_version: '2'
  catalog_version: skill-catalog/2
  skill_id: resumable-skill
  tool_refs: []
  allowed_effects: [read]
  approval_constraints: [runtime_policy]
  output_contracts:
    - owner: platform
      contract_name: skill-result-envelope
      schema_version: '1'
  credential_requirements: []
  scheduling:
    eligibility: ineligible
    opt_in: not_required
---
Run the resumable test skill.
""",
    encoding="utf-8",
  )


def test_dispatch_leaves_skill_launchability_to_the_runner(
  monkeypatch,
  tmp_path,
) -> None:
  """A skill the catalog marks unlaunchable is dispatched like any other.

  Launchability is not a 422 at dispatch. ``autonomous_run_allowed`` is a
  warning the launcher records (AS37), not a refusal here.
  """
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  (skills_dir / "dev-only-skill.md").write_text(
    (skills_dir / "resumable-skill.md")
    .read_text(encoding="utf-8")
    .replace("resumable-skill", "dev-only-skill")
    .replace("catalog: false", "catalog: true")
    .replace(
      "description: Resumable test skill",
      "description: Dev-only test skill\n"
      "blocked_reason: Skill 'dev-only-skill' requires trusted autonomous "
      "dev-mode authority and cannot be launched by the control plane.",
    ),
    encoding="utf-8",
  )
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    headers = _headers(_control_session(client, "alice"))
    blocked = client.post(
      "/api/control/runs",
      headers=headers,
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "dev-only-skill",
      },
    )
    launched = client.post(
      "/api/control/runs",
      headers=headers,
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
      },
    )

  assert blocked.status_code == 200, blocked.text
  assert launched.status_code == 200, launched.text
  assert sorted(task.skill for task in app.state.subprocess_registry._tasks.values()) == [
    "dev-only-skill",
    "resumable-skill",
  ]
  assert len(processes) == 2


def test_dispatch_of_a_skill_the_directory_does_not_define_is_refused_typed(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    refused = client.post(
      "/api/control/runs",
      headers=_headers(_control_session(client, "alice")),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "absent-skill",
      },
    )

  assert refused.status_code == 422, refused.text
  assert refused.json()["detail"]["code"] == "operation_unavailable"
  assert "Skill 'absent-skill' not found" in refused.json()["detail"]["detail"]
  assert processes == []


class _EmptyControlSkillCatalog:
  def list_skills(self) -> tuple:
    return ()

  def list_unlisted_skill_names(self) -> tuple:
    return ()

  def resolve_skill(self, _name: object) -> object:
    raise AssertionError("empty control catalog has no detail")


def test_control_catalog_and_explicit_directory_are_mutually_exclusive(
  monkeypatch,
  tmp_path,
) -> None:
  with pytest.raises(ValueError, match="mutually exclusive"):
    _make_app(
      monkeypatch,
      tmp_path,
      control_skills_dir=tmp_path / "skills",
      control_skill_catalog=_EmptyControlSkillCatalog(),
    )


def test_injected_control_and_admission_avoid_directory_fallback(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import server as server_module

  def fail_directory_fallback(*_args, **_kwargs):
    raise AssertionError("injected product catalogs must not use a directory")

  monkeypatch.setattr(
    server_module,
    "_default_control_skills_dir",
    fail_directory_fallback,
  )
  monkeypatch.setattr(
    server_module,
    "DirectoryControlSkillCatalog",
    fail_directory_fallback,
  )
  def resolver(_skill: str) -> AutonomousSkillAdmissionPolicy:
    return AutonomousSkillAdmissionPolicy(
      False,
      SkillExecutionLimits(),
    )

  app = _make_app(
    monkeypatch,
    tmp_path,
    control_skill_catalog=_EmptyControlSkillCatalog(),
    admission_policy_resolver=resolver,
  )

  assert (
    app.state.subprocess_registry._autonomous_skill_admission_policy_resolver
    is resolver
  )


def test_external_control_and_admission_share_one_resolved_default_root(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import server as server_module

  calls: list[bool] = []
  skills_dir = tmp_path / "external-skills"
  skills_dir.mkdir()

  def resolve_default() -> Path:
    calls.append(True)
    return skills_dir

  monkeypatch.setattr(
    server_module,
    "_default_control_skills_dir",
    resolve_default,
  )

  app = _make_app(
    monkeypatch,
    tmp_path,
    admission_policy_resolver=None,
  )

  assert calls == [True]
  assert app.state.subprocess_registry is not None


def _autonomous_log_dir(tmp_path: Path) -> Path:
  path = tmp_path / "autonomous-logs"
  path.mkdir(parents=True, exist_ok=True)
  return path


def test_gateway_app_without_autonomous_api_dir_retains_source_default(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway.server_artifact_helpers import _default_autonomous_api_dir

  app = _make_app(
    monkeypatch,
    tmp_path,
    autonomous_api_dir=None,
  )

  assert (
    app.state.subprocess_registry._api_dir.resolve()
    == _default_autonomous_api_dir().resolve()
  )


def _write_rehydrate_manifest(
  tmp_path: Path,
  task_id: str = "bg_0",
  *,
  user_id: str = "alice",
  user_email: str | None = "alice@example.com",
  control_run_id: str | None = None,
  state: str = "completed",
  skill: str | None = "earnings-review",
  mode: str = "skill",
  channel: str | None = "tui",
  completed_at: float | None = 125.0,
  exit_code: int | None = 0,
  error: str | None = None,
  context: str | None = "Original work packet",
) -> dict[str, Any]:
  log_dir = _autonomous_log_dir(tmp_path)
  capability_bind = CapabilityBind(
    schema_version="1.0",
    capability_id="session.driver",
    model_key=_MODEL_ENTRY.key,
    provider=_MODEL_ENTRY.provider,
    upstream_model=_MODEL_ENTRY.upstream_model,
    adapter=_MODEL_ENTRY.adapter,
    protocol_profile=_MODEL_ENTRY.protocol_profile,
    route=_MODEL_ENTRY.route,
    effort="high",
    credential_principal="service",
    credential_ref=_SERVICE_HANDLE.handle_id,
    run_mode="autonomous",
    registry_revision=INITIAL_MODEL_REGISTRY.revision,
    policy_revision=INITIAL_MODEL_SELECTION_POLICY.revision,
    selection_source="capability_default",
  )
  return write_v6_manifest(
    log_dir,
    task_id,
    control_run_id=control_run_id or task_id,
    user_id=user_id,
    user_email=user_email,
    mode=mode,
    task=None if mode == "skill" else "summarize",
    skill=skill,
    skill_resume_allowed=(mode == "skill" and skill == "resumable-skill"),
    context=context,
    channel=channel,
    cmd=[sys.executable, "-m", "agent.autonomous", "--profile", "analyst"],
    state=state,
    exit_code=exit_code,
    error=error,
    completed_at=completed_at,
    capability_bind=capability_bind.to_json(),
  )


def _write_rehydrate_events(tmp_path: Path, task_id: str, events: list[dict[str, Any]]) -> None:
  log_dir = _autonomous_log_dir(tmp_path)
  (log_dir / f"{task_id}.events.jsonl").write_text(
    "".join(json.dumps(event) + "\n" for event in events),
    encoding="utf-8",
  )


def _readable_resource_event(
  *,
  resource_id: str = "rr:daily-note",
  control_run_id: str = "run-readable",
  skill_run_id: str = "skill-readable",
  content: str = "## Daily note\n\nCaptured markdown.\n",
  content_class: str = "human_readable",
) -> dict[str, Any]:
  content_bytes = content.encode("utf-8")
  digest = hashlib.sha256(content_bytes).hexdigest()
  return {
    "type": "readable_resource_ready",
    "resource_id": resource_id,
    "run_id": control_run_id,
    "control_run_id": control_run_id,
    "skill_run_id": skill_run_id,
    "contract_name": "MarkdownNote",
    "content_type": "text/markdown",
    "content_class": content_class,
    "content_snapshot_id": f"sha256:{digest}",
    "content_sha256": digest,
    "content_bytes": len(content_bytes),
    "content": content,
    "truncated": False,
    "title": "daily/2026-06-12.md",
    "source_path": "daily/2026-06-12.md",
    "byte_start": 0,
    "byte_end": len(content_bytes),
    "tool_name": "memory_write",
    "created_at": "2026-06-12T15:46:49Z",
    "ts": 190,
  }




def _control_session(
  client: TestClient,
  user_id: str,
  *,
  email: str | None = None,
  channel: str | None = "tui",
) -> dict[str, Any]:
  payload: dict[str, Any] = {
    "api_key": API_KEY,
    "user_id": user_id,
    "user_email": email or f"{user_id}@example.com",
    "context": {},
  }
  if channel is not None:
    payload["context"]["channel"] = channel
  response = client.post(
    "/api/control/session",
    json=payload,
  )
  assert response.status_code == 200, response.text
  return response.json()


def _headers(session: dict[str, Any]) -> dict[str, str]:
  return {"Authorization": f"Bearer {session['session_token']}"}


@pytest.mark.parametrize(
  ("stored_role", "live_role"),
  [("invite", "owner"), ("owner", "invite")],
)
def test_autonomous_resume_uses_live_role_in_both_directions(
  monkeypatch,
  tmp_path,
  stored_role: str,
  live_role: str,
) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    session_payload = _control_session(client, "alice")
    session = app.state.auth.session_store.get_session(session_payload["session_id"])
    assert session is not None
    session.role = stored_role
    headers = {
      "Authorization": f"Bearer {app.state.auth.issue_token(session)}"
    }
    started = client.post(
      "/api/control/runs",
      headers=headers,
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "context": "Original work packet",
      },
    )
    assert started.status_code == 200, started.text
    original = app.state.subprocess_registry._tasks["bg_0"]
    assert original.role == stored_role
    original.dev_mode = True  # Historical manifests may retain this retired field.
    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    processes[0].returncode = 1

    session.role = live_role
    headers = {
      "Authorization": f"Bearer {app.state.auth.issue_token(session)}"
    }
    resumed = client.post(
      "/api/control/runs/bg_0/resume",
      headers=headers,
      json={},
    )
    assert resumed.status_code == 200, resumed.text
    resumed_record = app.state.subprocess_registry._tasks["bg_1"]
    assert resumed_record.role == live_role
    assert resumed_record.dev_mode is False
    assert "--dev" not in resumed_record.cmd
    assert "ANALYST_DEV_MODE" not in envs[1]


def test_autonomous_start_and_resume_seal_the_dispatching_sessions_capabilities(
  monkeypatch,
  tmp_path,
) -> None:
  """POST /api/control/runs and its resume hand the dispatching session's capabilities to the
  launch: the child's sealed session holds them, so an enrolled invite admitted at launch can
  dispatch the route admission checked (R24 operation-admission (1))."""
  processes, envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  def sealed(env: dict[str, str]) -> tuple[str, ...]:
    return verify_autonomous_launch_envelope(
      HMAC_KEY,
      Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
    ).session_authority.ordinary_authority.capabilities

  with TestClient(app) as client:
    session_payload = _control_session(client, "alice")
    session = app.state.auth.session_store.get_session(session_payload["session_id"])
    assert session is not None
    session.capabilities = frozenset({"enrolled_idea_workbench_write"})
    headers = {"Authorization": f"Bearer {app.state.auth.issue_token(session)}"}
    started = client.post(
      "/api/control/runs",
      headers=headers,
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "context": "Original work packet",
      },
    )
    assert started.status_code == 200, started.text
    assert sealed(envs[0]) == ("enrolled_idea_workbench_write",)

    original = app.state.subprocess_registry._tasks["bg_0"]
    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    processes[0].returncode = 1
    session.capabilities = frozenset({"team_workspace_write"})
    headers = {"Authorization": f"Bearer {app.state.auth.issue_token(session)}"}
    resumed = client.post("/api/control/runs/bg_0/resume", headers=headers, json={})
    assert resumed.status_code == 200, resumed.text
    # Resume follows current authority: the resuming session's capabilities, not the original's.
    assert sealed(envs[1]) == ("team_workspace_write",)






def test_gateway_lifespan_creates_and_shuts_down_autonomous_registry(monkeypatch, tmp_path) -> None:
  app = _make_app(monkeypatch, tmp_path)
  calls: list[float] = []
  original_shutdown = app.state.subprocess_registry.shutdown

  async def spy_shutdown(*args, **kwargs):
    calls.append(time.time())
    return await original_shutdown(*args, **kwargs)

  app.state.subprocess_registry.shutdown = spy_shutdown

  with TestClient(app):
    assert app.state.subprocess_registry is not None

  assert len(calls) == 1


def test_autonomous_control_endpoints_spawn_read_logs_cancel_and_enforce_user_scope(monkeypatch, tmp_path) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    bob = _control_session(client, "bob", email="bob@example.com")

    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "earnings-review",
        "context": "Review AAPL earnings",
        "ticker": "AAPL",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    start_payload = start.json()
    assert start_payload["task_id"] == "bg_0"
    assert start_payload["run"]["run_id"] == "bg_0"
    assert start_payload["run"]["state"] == "running"
    assert "--ticker" in start_payload["cmd"]
    assert start_payload["cmd"][start_payload["cmd"].index("--ticker") + 1] == "AAPL"

    envelope = verify_autonomous_launch_envelope(
      HMAC_KEY,
      Path(envs[0][AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
    )
    authority = envelope.session_authority.ordinary_authority
    assert authority.user_id == "alice"
    assert authority.user_email == "alice@example.com"
    assert "AGENT_API_CLAIM_USER_EMAIL" not in envs[0]
    assert "AGENT_API_USER_CLAIM_HMAC_KEY" not in envs[0]
    assert "AGENT_AUTONOMOUS_EVENTS_PATH" not in envs[0]

    record = app.state.subprocess_registry._tasks["bg_0"]
    record.log_path.write_text("line 1\nline 2\n", encoding="utf-8")

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    assert detail.status_code == 200, detail.text
    body = detail.json()
    task_id = record.task_id
    assert body["user_id"] == "alice"
    assert body["record_paths"]["events"].endswith(f"{task_id}.events.jsonl")
    assert body["record_paths"]["log"].endswith(f"{task_id}.log")

    logs = client.get("/api/control/runs/bg_0/logs?tail=1", headers=_headers(alice))
    assert logs.status_code == 200, logs.text
    assert logs.json()["log_lines"] == ["line 2"]
    assert logs.json()["more_available"] is True

    assert client.get("/api/control/runs/bg_0", headers=_headers(bob)).status_code == 404
    assert client.get("/api/control/runs/bg_0/logs", headers=_headers(bob)).status_code == 404
    assert client.delete("/api/control/runs/bg_0", headers=_headers(bob)).status_code == 404

    cancel = client.delete("/api/control/runs/bg_0", headers=_headers(alice))
    assert cancel.status_code == 200, cancel.text
    assert cancel.json()["state"] == "cancelled"
    assert processes[0].returncode == -15


def test_live_two_user_run_matrix_is_disjoint_and_cross_user_actions_are_404(
  monkeypatch,
  tmp_path,
) -> None:
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry
  sequence = count()

  async def fake_start(**kwargs: Any) -> dict[str, str]:
    task_id = f"bg_live_{next(sequence)}"
    log_path = tmp_path / f"{task_id}.log"
    log_path.write_text("", encoding="utf-8")
    registry._tasks[task_id] = SimpleNamespace(
      task_id=task_id,
      control_run_id=task_id,
      session_id=task_id,
      profile=kwargs["profile"],
      mode=kwargs["mode"],
      skill=kwargs.get("skill"),
      task=kwargs.get("task"),
      ticker=kwargs.get("ticker"),
      channel=kwargs.get("channel"),
      user_id=kwargs["user_id"],
      owner_user_id=kwargs["owner_user_id"],
      raw_user_id=kwargs["user_id"],
      user_slug=kwargs.get("user_slug"),
      risk_user_id=kwargs.get("risk_user_id") or 0,
      user_email=kwargs.get("user_email"),
      user_aliases=list(kwargs.get("user_aliases") or []),
      identity_status=kwargs.get("identity_status") or "legacy_user_id_fallback",
      job_id=kwargs.get("job_id"),
      state="running",
      exit_code=None,
      error=None,
      proc=SimpleNamespace(returncode=None),
      operator_inbox_path=None,
      owner_lifeline_fd=None,
      approval_channel=None,
      event_channel=None,
      event_channel_acknowledgement=None,
      terminal_manifest_committed=False,
      events_evidence_status="missing",
      log_handle=None,
      started_at=time.time(),
      completed_at=None,
      event_lines=[],
      resumed_from=None,
      resumed_as=[],
      dispatch_scope=kwargs.get("dispatch_scope"),
      schedule_id=None,
      schedule_name=None,
      capability_bind=None,
      admitted_context=None,
      process_reap=None,
      log_path=log_path,
      events_path=None,
      tool_result_spill_dir=None,
      child_completion=None,
      shutdown_window_expiry=None,
      pause_requested_at_ns=None,
      cancellation_requested=False,
      shutdown_requested=False,
      is_owned_by=(
        lambda owner_user_id, _owner=str(kwargs.get("owner_user_id") or "").strip(): (
          bool(_owner) and _owner == str(owner_user_id or "").strip()
        )
      ),
      cmd=["recorded-fake-run"],
    )
    return {"task_id": task_id, "run_id": task_id}

  def fake_logs(task_id: str, *, tail: int) -> dict[str, Any]:
    lines = registry._tasks[task_id].log_path.read_text(encoding="utf-8").splitlines()
    return {"lines": lines[-tail:] if tail else [], "total_lines": len(lines)}

  async def fake_cancel(task_id: str) -> dict[str, Any]:
    record = registry._tasks[task_id]
    record.state = "killed"
    record.cancellation_requested = True
    record.proc.returncode = -15
    record.completed_at = time.time()
    return {"task_id": task_id, "state": "killed"}

  async def fake_shutdown() -> None:
    # fake_start owns no native subprocess resources; retire its fake records
    # through the same cancellation implementation used by this matrix.
    for task_id in registry._tasks:
      await fake_cancel(task_id)

  monkeypatch.setattr(registry, "start", fake_start)
  monkeypatch.setattr(registry, "logs", fake_logs)
  monkeypatch.setattr(registry, "cancel", fake_cancel)
  monkeypatch.setattr(registry, "shutdown", fake_shutdown)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    bob = _control_session(client, "bob")
    starts: dict[str, dict[str, Any]] = {}
    for owner, session in (("alice", alice), ("bob", bob)):
      response = client.post(
        "/api/control/runs",
        headers=_headers(session),
        json={
          "kind": "autonomous",
          "profile": "analyst",
          "mode": "task",
          "task": f"Review {owner}'s portfolio",
          "channel": "tui",
        },
      )
      assert response.status_code == 200, response.text
      starts[owner] = response.json()

    for owner, session in (("alice", alice), ("bob", bob)):
      listed = client.get(
        "/api/control/runs?kind=autonomous",
        headers=_headers(session),
      )
      assert listed.status_code == 200, listed.text
      assert [run["run_id"] for run in listed.json()["runs"]] == [
        starts[owner]["run_id"]
      ]

    for owner, session, other_session in (
      ("alice", alice, bob),
      ("bob", bob, alice),
    ):
      run_id = starts[owner]["run_id"]
      record = app.state.subprocess_registry._find_by_control_run_id(run_id)
      assert record is not None
      record.log_path.write_text(f"{owner} only\n", encoding="utf-8")

      detail = client.get(f"/api/control/runs/{run_id}", headers=_headers(session))
      logs = client.get(f"/api/control/runs/{run_id}/logs", headers=_headers(session))
      assert detail.status_code == 200, detail.text
      assert detail.json()["owner_user_id"] == owner
      assert logs.status_code == 200, logs.text
      assert logs.json()["log_lines"] == [f"{owner} only"]

      assert client.get(
        f"/api/control/runs/{run_id}", headers=_headers(other_session)
      ).status_code == 404
      assert client.get(
        f"/api/control/runs/{run_id}/logs", headers=_headers(other_session)
      ).status_code == 404
      assert client.delete(
        f"/api/control/runs/{run_id}", headers=_headers(other_session)
      ).status_code == 404
      assert record.proc is not None and record.proc.returncode is None

    for owner, session in (("alice", alice), ("bob", bob)):
      cancelled = client.delete(
        f"/api/control/runs/{starts[owner]['run_id']}",
        headers=_headers(session),
      )
      assert cancelled.status_code == 200, cancelled.text
      assert cancelled.json()["state"] == "cancelled"

def test_autonomous_control_route_requires_and_uses_installed_claim_authority(
  monkeypatch,
  tmp_path,
) -> None:
  calls: list[dict[str, Any]] = []
  payload = {
    "kind": "autonomous",
    "profile": "analyst",
    "mode": "task",
    "task": "summarize",
    "channel": "tui",
  }

  installed_app = _make_app(monkeypatch, tmp_path)
  record = SimpleNamespace(
    task_id="bg_stub",
    control_run_id="bg_stub",
    owner_user_id="alice",
    event_lines=[],
    cancellation_requested=False,
    shutdown_requested=False,
    log_path=tmp_path / "bg_stub.log",
    started_at=1,
    cmd=["stub-runner"],
  )

  async def stub_start(**kwargs):
    assert type(
      installed_app.state.gateway_claim_signing_authority
    ) is GatewayClaimSigningAuthority
    calls.append(dict(kwargs))
    return {"task_id": record.task_id}

  installed_app.state.subprocess_registry.start = stub_start
  installed_app.state.subprocess_registry.run_for_owner = (
    lambda _control_run_id, _owner_user_id: record
  )
  monkeypatch.setattr(
    helpers_module,
    "_autonomous_run_from_task",
    lambda _record, *, registry, pending_approval_refs: models_module.AutonomousRunResponse(
      kind="autonomous",
      run_id=record.control_run_id,
      task_id=record.task_id,
      agent="hank",
      profile="analyst",
      mode="task",
      skill=None,
      task="summarize",
      ticker=None,
      channel="tui",
      user_id="alice",
      state="running",
      started_at="1970-01-01T00:00:01+00:00",
      ended_at=None,
      cost_usd=None,
      skill_run_ids=[],
      current_verdict=None,
    ),
  )
  with TestClient(installed_app) as client:
    installed_session = _control_session(client, "alice")
    accepted = client.post(
      "/api/control/runs",
      headers=_headers(installed_session),
      json=payload,
    )

  assert accepted.status_code == 200, accepted.text
  assert accepted.json()["run_id"] == "bg_stub"
  assert len(calls) == 1

  absent_app = _make_app(
    monkeypatch,
    tmp_path,
    claim_signing_authority_installed=False,
  )
  with TestClient(absent_app) as client:
    absent_session = _control_session(client, "bob")
    rejected = client.post(
      "/api/control/runs",
      headers=_headers(absent_session),
      json=payload,
    )

  assert rejected.status_code == 500
  assert rejected.json() == {
    "detail": "autonomous dispatch requires installed claim-signing authority"
  }
  assert len(calls) == 1


def test_autonomous_runs_are_scoped_by_canonical_owner_alias(monkeypatch, tmp_path) -> None:
  invocations: list[dict[str, Any]] = []
  _processes, envs = _install_fake_spawn(
    monkeypatch,
    invocations=invocations,
  )
  def resolve_identity(user_id, **kwargs):
    if user_id not in ("henry", "1"):
      return fake_identity_resolver(user_id, **kwargs)
    identity = fake_identity_resolver(
      user_id,
      risk_user_id=1,
      user_email="henry@example.com",
    )
    identity.user_slug = "henry"
    identity.aliases = ("1", "henry", "henry@example.com")
    identity.identity_status = "gateway_user_key_mapping"
    return identity

  def lookup_key(user_id, user_email):
    assert user_id == "1"
    assert user_email == "henry@example.com"
    return {
      "key": API_KEY,
      "channel": "mcp",
      "slug": "henry",
      "email": "henry@example.com",
      "risk_user_id": 1,
      "role": "owner",
    }
  application_api_dir = tmp_path / "installed-application-api"
  application_api_dir.mkdir()
  app = _make_app(
    monkeypatch,
    tmp_path,
    autonomous_api_dir=application_api_dir,
    identity_resolver=resolve_identity,
    mcp_user_key_lookup=lookup_key,
  )

  with TestClient(app) as client:
    henry_mcp = _control_session(client, "henry", email="henry@example.com")
    henry_web = _control_session(client, "1", email="henry@example.com")
    alice = _control_session(client, "alice", email="alice@example.com")

    assert henry_mcp["user_id"] == "1"
    assert henry_mcp["user_slug"] == "henry"
    assert henry_web["user_id"] == "1"

    start = client.post(
      "/api/control/runs",
      headers=_headers(henry_mcp),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "earnings-review",
        "context": "Review AAPL earnings",
        "ticker": "AAPL",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    start_run = start.json()["run"]
    assert start_run["user_id"] == "1"
    assert start_run["owner_user_id"] == "1"
    assert start_run["raw_user_id"] == "henry"
    assert start_run["user_slug"] == "henry"
    assert start_run["risk_user_id"] == 1
    assert start_run["user_email"] == "henry@example.com"
    assert start_run["user_aliases"] == ["1", "henry", "henry@example.com"]
    assert start_run["identity_status"] == "gateway_user_key_mapping"
    assert "max_budget_usd" not in start_run
    envelope = verify_autonomous_launch_envelope(
      HMAC_KEY,
      Path(envs[0][AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
    )
    authority = envelope.session_authority.ordinary_authority
    assert authority.user_id == "1"
    assert authority.raw_user_id == "henry"
    assert "AUTONOMOUS_USER_ID" not in envs[0]
    assert "AUTONOMOUS_RAW_USER_ID" not in envs[0]
    assert Path(invocations[0]["cwd"]).resolve() == application_api_dir.resolve()
    assert json.loads(envs[0]["GATEWAY_USER_KEYS"]) == [
      {
        "key": API_KEY,
        "slug": "henry",
        "email": "henry@example.com",
        "risk_user_id": 1,
        "channel": "mcp",
        "role": "owner",
      }
    ]

    manifest = read_run_manifest(_autonomous_log_dir(tmp_path))
    assert manifest["manifest_version"] == TASK_MANIFEST_VERSION
    assert manifest["owner_user_id"] == "1"
    assert manifest["user_id"] == "1"
    assert manifest["raw_user_id"] == "henry"
    assert manifest["user_slug"] == "henry"
    assert manifest["user_aliases"] == ["1", "henry", "henry@example.com"]
    assert "max_budget_usd" not in manifest

    detail = client.get("/api/control/runs/bg_0", headers=_headers(henry_web))
    assert detail.status_code == 200
    detail_run = detail.json()
    assert detail_run["user_id"] == "1"
    assert detail_run["owner_user_id"] == "1"
    assert detail_run["raw_user_id"] == "henry"
    assert detail_run["user_slug"] == "henry"
    assert detail_run["risk_user_id"] == 1
    assert detail_run["user_email"] == "henry@example.com"
    assert detail_run["user_aliases"] == ["1", "henry", "henry@example.com"]
    assert detail_run["identity_status"] == "gateway_user_key_mapping"
    listed = client.get("/api/control/runs?kind=autonomous", headers=_headers(henry_web))
    assert listed.status_code == 200
    listed_run = listed.json()["runs"][0]
    assert listed_run["owner_user_id"] == "1"
    assert listed_run["raw_user_id"] == "henry"
    assert listed_run["identity_status"] == "gateway_user_key_mapping"
    assert client.get("/api/control/runs/bg_0", headers=_headers(alice)).status_code == 404


def test_autonomous_dispatch_persists_redacted_dispatch_scope(monkeypatch, tmp_path) -> None:
  _processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  dispatch_scope = {
    "kind": "portfolio",
    "source": "user_selected",
    "portfolio_name": "taxable_combined",
    "portfolio_id": None,
    "display_name": "Taxable Combined",
  }

  with TestClient(app) as client:
    alice = _control_session(client, "alice", channel="web", email="alice@example.com")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "Review risk drift.",
        "dispatch_scope": dispatch_scope,
      },
    )

    assert start.status_code == 200, start.text
    start_payload = start.json()
    assert start_payload["run"]["dispatch_scope"] == dispatch_scope
    assert "--context" not in start_payload["cmd"]
    assert all("Portfolio:" not in part for part in start_payload["cmd"])
    envelope = verify_autonomous_launch_envelope(
      HMAC_KEY,
      Path(envs[0][AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
    )
    assert envelope.session_authority.dispatch_scope is not None
    assert envelope.session_authority.dispatch_scope.receipt() == dispatch_scope

    manifest = read_run_manifest(_autonomous_log_dir(tmp_path))
    assert manifest["dispatch_scope"] == dispatch_scope

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    assert detail.status_code == 200, detail.text
    assert detail.json()["dispatch_scope"] == dispatch_scope
    listed = client.get("/api/control/runs?kind=autonomous", headers=_headers(alice))
    assert listed.status_code == 200, listed.text
    assert listed.json()["runs"][0]["dispatch_scope"] == dispatch_scope


def test_autonomous_dispatch_rejects_unredacted_dispatch_scope(monkeypatch, tmp_path) -> None:
  _processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", channel="web")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "Review risk drift.",
        "dispatch_scope": {
          "kind": "portfolio",
          "source": "user_selected",
          "portfolio_name": "taxable_combined",
          "account_id": "acc-1",
        },
      },
    )

  assert response.status_code == 422, response.text
  assert envs == []


def test_autonomous_dispatch_rejects_dispatch_scope_mismatch_before_spawn(monkeypatch, tmp_path) -> None:
  _processes, envs = _install_fake_spawn(monkeypatch)

  async def validator(_session, scope: dict[str, Any]) -> dict[str, Any]:
    assert scope["portfolio_name"] == "taxable_combined"
    assert scope["portfolio_id"] == "portfolio-2"
    raise HTTPException(
      status_code=422,
      detail={
        "error": "dispatch_scope_portfolio_mismatch",
        "field": "dispatch_scope",
      },
    )

  app = _make_app(monkeypatch, tmp_path, dispatch_scope_validator=validator)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", channel="web")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "Review risk drift.",
        "dispatch_scope": {
          "kind": "portfolio",
          "source": "user_selected",
          "portfolio_name": "taxable_combined",
          "portfolio_id": "portfolio-2",
        },
      },
    )

  assert response.status_code == 422, response.text
  assert response.json()["detail"]["error"] == "dispatch_scope_portfolio_mismatch"
  assert envs == []


def test_autonomous_reaper_terminalizes_approval_pending_process_exit(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  async def run_case():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
      alice = await client.post(
        "/api/control/session",
        json={
          "api_key": API_KEY,
          "user_id": "alice",
          "user_email": "alice@example.com",
          "context": {"channel": "tui"},
        },
      )
      assert alice.status_code == 200, alice.text
      headers = _headers(alice.json())
      start = await client.post(
        "/api/control/runs",
        headers=headers,
        json={
          "kind": "autonomous",
          "profile": "analyst",
          "mode": "task",
          "task": "approval pending exit",
          "channel": "tui",
        },
      )
      assert start.status_code == 200, start.text

      record = app.state.subprocess_registry._tasks["bg_0"]
      record.state = "approval_pending"
      processes[0].returncode = 1
      assert record.reaper_task is not None
      await asyncio.wait_for(asyncio.shield(record.reaper_task), timeout=2.0)

      detail = await client.get("/api/control/runs/bg_0", headers=headers)
      assert detail.status_code == 200, detail.text
      return record, detail.json()

  record, detail = asyncio.run(run_case())

  assert record.state == "failed"
  assert record.completed_at is not None
  assert record.error == (
    "Process exited with code 1; "
    "autonomous event channel failed: AutonomousEventChannelProtocolError: "
    "autonomous event channel closed before END"
  )
  assert detail["state"] == "failed"
  assert any(
    event.get("type") == "run_state_changed" and event.get("state") == "failed"
    for event in record.event_lines or ()
  )


def _rehydrated_owner_scope_responses(monkeypatch, tmp_path):
  _write_rehydrate_manifest(
    tmp_path,
    "bg_4",
    control_run_id="run-rehydrated",
    user_id="alice",
    user_email="alice@example.com",
    state="completed",
    completed_at=200.0,
  )
  _write_rehydrate_events(
    tmp_path,
    "bg_4",
    [
      {
        "type": "text_delta",
        "run_id": "run-rehydrated",
        "control_run_id": "run-rehydrated",
        "skill_run_id": "skill-run-1",
        "ts": 180,
      },
      {
        "type": "skill_result_captured",
        "run_id": "run-rehydrated",
        "control_run_id": "run-rehydrated",
        "skill_run_id": "skill-run-1",
        "skill": "monitoring-init",
        "cost_usd": 0.12,
        "verdict_echo": {
          "verdict_token": "monitor",
          "confidence": "medium",
          "one_line_summary": "Watch the setup",
        },
        "fms_results": [
          {
            "proposal_id": "prop-monitoring-1",
            "status": "staged",
            "expires_at": 195.0,
            "subcommand": "propose_monitoring_init",
            "ticker": "STWD",
            "readback": {"research_file_id": 2042},
          }
        ],
        "ts": 190,
      },
      {
        "type": "stream_complete",
        "terminal_disposition": "completed",
        "run_id": "run-rehydrated",
        "control_run_id": "run-rehydrated",
        "ts": 199,
      },
    ],
  )
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    bob = _control_session(client, "bob", email="bob@example.com")

    listed = client.get("/api/control/runs?kind=autonomous", headers=_headers(alice))
    detail = client.get("/api/control/runs/run-rehydrated", headers=_headers(alice))
    bob_listed = client.get("/api/control/runs?kind=autonomous", headers=_headers(bob))
    bob_detail = client.get("/api/control/runs/run-rehydrated", headers=_headers(bob))

  return listed, detail, bob_listed, bob_detail


def test_rehydrated_autonomous_run_is_owner_scoped(monkeypatch, tmp_path) -> None:
  listed, detail, bob_listed, bob_detail = _rehydrated_owner_scope_responses(monkeypatch, tmp_path)
  assert listed.status_code == 200, listed.text
  runs = listed.json()["runs"]
  assert [run["run_id"] for run in runs] == ["run-rehydrated"]
  assert runs[0]["state"] == "completed"
  assert detail.status_code == 200, detail.text
  assert detail.json()["run_id"] == "run-rehydrated"
  assert bob_listed.status_code == 200
  assert bob_listed.json()["runs"] == []
  assert bob_detail.status_code == 404


def test_rehydrated_autonomous_run_event_derived_fields(monkeypatch, tmp_path) -> None:
  listed, detail, _bob_listed, _bob_detail = _rehydrated_owner_scope_responses(monkeypatch, tmp_path)
  runs = listed.json()["runs"]
  assert runs[0]["cost_usd"] == 0.12
  assert runs[0]["skill_run_ids"] == ["skill-run-1"]
  assert runs[0]["current_verdict"] == {
    "verdict_token": "monitor",
    # A log written before the one scale holds a lower-case label; it reads as its label.
    "confidence": "MEDIUM",
    "one_line_summary": "Watch the setup",
    "skill_run_id": "skill-run-1",
  }
  assert runs[0]["staged_proposals"] == [
    {
      "proposal_id": "prop-monitoring-1",
      "status": "staged",
      "requires_apply": True,
      "expires_at": "1970-01-01T00:03:15Z",
      "subcommand": "propose_monitoring_init",
      "ticker": "STWD",
      "research_file_id": 2042,
      "skill_run_id": "skill-run-1",
    }
  ]
  detail_payload = detail.json()
  assert detail_payload["cost_usd"] == 0.12
  assert {
    "kind": "skill_run",
    "ref": "skill-run-1",
    "skill_run_id": "skill-run-1",
  } in detail_payload["terminal_receipt"]["result_refs"]


def _rehydrated_readable_resource_responses(monkeypatch, tmp_path):
  content = "## Daily note\n\nCaptured markdown.\n"
  _write_rehydrate_manifest(
    tmp_path,
    "bg_4",
    control_run_id="run-readable",
    user_id="alice",
    user_email="alice@example.com",
    state="completed",
    completed_at=200.0,
  )
  _write_rehydrate_events(
    tmp_path,
    "bg_4",
    [
      _readable_resource_event(content=content),
      _readable_resource_event(
        resource_id="rr:dev-only",
        control_run_id="run-readable",
        skill_run_id="skill-dev",
        content="{}",
        content_class="dev_only",
      ),
      _readable_resource_event(
        resource_id="rr:mislabeled",
        control_run_id="other-run",
        skill_run_id="skill-mislabeled",
        content="## Mislabeled\n",
      ),
    ],
  )
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    bob = _control_session(client, "bob", email="bob@example.com")

    listed = client.get("/api/control/readable-resources?limit=24", headers=_headers(alice))
    filtered = client.get("/api/control/readable-resources?run_id=run-readable", headers=_headers(alice))
    detail = client.get("/api/control/readable-resources/rr:daily-note", headers=_headers(alice))
    mislabeled = client.get("/api/control/readable-resources/rr:mislabeled", headers=_headers(alice))
    bob_detail = client.get("/api/control/readable-resources/rr:daily-note", headers=_headers(bob))
    run_detail = client.get("/api/control/runs/run-readable", headers=_headers(alice))
    bob_run_detail = client.get("/api/control/runs/run-readable", headers=_headers(bob))

  return listed, filtered, detail, mislabeled, bob_detail, run_detail, bob_run_detail


def test_readable_resources_rehydrated_run_remains_owner_scoped(monkeypatch, tmp_path) -> None:
  _listed, _filtered, _detail, _spoofed, _bob_detail, run_detail, bob_run_detail = (
    _rehydrated_readable_resource_responses(monkeypatch, tmp_path)
  )
  assert run_detail.status_code == 200, run_detail.text
  assert run_detail.json()["state"] == "completed"
  assert bob_run_detail.status_code == 404


def test_readable_resources_list_detail_visible_rehydrated_snapshots(monkeypatch, tmp_path) -> None:
  content = "## Daily note\n\nCaptured markdown.\n"
  listed, filtered, detail, mislabeled, bob_detail, _run_detail, _bob_run_detail = (
    _rehydrated_readable_resource_responses(monkeypatch, tmp_path)
  )
  assert listed.status_code == 200, listed.text
  payload = listed.json()
  assert payload["next_cursor"] is None
  listed_by_id = {
    resource["resource_id"]: resource
    for resource in payload["readable_resources"]
  }
  assert set(listed_by_id) == {"rr:daily-note", "rr:mislabeled"}
  listed_resource = listed_by_id["rr:daily-note"]
  assert listed_resource["control_run_id"] == "run-readable"
  assert listed_resource["skill_run_id"] == "skill-readable"
  assert listed_resource["content_class"] == "human_readable"
  assert "content" not in listed_resource
  assert filtered.status_code == 200
  assert {
    resource["resource_id"]
    for resource in filtered.json()["readable_resources"]
  } == {"rr:daily-note", "rr:mislabeled"}
  assert detail.status_code == 200, detail.text
  detail_payload = detail.json()
  assert detail_payload["content"] == content
  assert detail_payload["content_sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()
  # A snapshot read from this owner's run is served under that run's ids,
  # whatever run id the event itself carries.
  assert mislabeled.status_code == 200, mislabeled.text
  assert mislabeled.json()["control_run_id"] == "run-readable"
  assert bob_detail.status_code == 404


def _terminal_cost_detail(monkeypatch, tmp_path):
  _write_rehydrate_manifest(
    tmp_path,
    "bg_5",
    control_run_id="run-cost",
    user_id="alice",
    state="completed",
    completed_at=210.0,
  )
  _write_rehydrate_events(
    tmp_path,
    "bg_5",
    [
      {
        "type": "turn_complete",
        "run_id": "run-cost",
        "control_run_id": "run-cost",
        "turn": 1,
        "usage": {"input_tokens": 100, "output_tokens": 20, "estimated_cost": 0.03},
      },
      {
        "type": "turn_complete",
        "run_id": "run-cost",
        "control_run_id": "run-cost",
        "turn": 2,
        "usage": {"input_tokens": 200, "output_tokens": 40, "estimated_cost": 0.04},
      },
      {
        "type": "stream_complete",
        "run_id": "run-cost",
        "control_run_id": "run-cost",
        "usage": {"input_tokens": 300, "output_tokens": 60, "estimated_cost": 0.08},
      },
    ],
  )
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    detail = client.get("/api/control/runs/run-cost", headers=_headers(alice))

  return detail


def test_rehydrated_terminal_cost_run_is_visible(monkeypatch, tmp_path) -> None:
  detail = _terminal_cost_detail(monkeypatch, tmp_path)
  assert detail.status_code == 200, detail.text


def test_run_cost_prefers_terminal_stream_complete_total(monkeypatch, tmp_path) -> None:
  detail = _terminal_cost_detail(monkeypatch, tmp_path)
  assert detail.json()["cost_usd"] == 0.08


def _soft_budget_abort_detail(monkeypatch, tmp_path):
  _write_rehydrate_manifest(
    tmp_path,
    "bg_8",
    control_run_id="run-soft-abort",
    user_id="alice",
    state="completed",
    exit_code=1,
    error=None,
    completed_at=210.0,
  )
  _write_rehydrate_events(
    tmp_path,
    "bg_8",
    [
      {
        "type": "interrupted",
        "reason": "soft_budget_abort",
        "kind": "turns",
        "observed": 152,
        "threshold": 100,
        "grace_turns": 2,
        "run_id": "run-soft-abort",
        "control_run_id": "run-soft-abort",
        "ts": 208,
      },
      {
        "type": "stream_complete",
        "terminal_disposition": "interrupted",
        "reason": "soft_budget_abort",
        "run_id": "run-soft-abort",
        "control_run_id": "run-soft-abort",
        "ts": 209,
      },
    ],
  )
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    detail = client.get("/api/control/runs/run-soft-abort", headers=_headers(alice))

  return detail


def test_soft_budget_abort_projects_interrupted_run_state(monkeypatch, tmp_path) -> None:
  detail = _soft_budget_abort_detail(monkeypatch, tmp_path)
  assert detail.status_code == 200, detail.text
  payload = detail.json()
  assert payload["state"] == "interrupted"
  assert payload["ended_at"] is not None
  assert payload["terminal_receipt"]["disposition"] == "interrupted"


def test_blocked_run_projects_failed_and_resume_route_accepts_it(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "context": "Original work packet",
      },
    )
    assert start.status_code == 200, start.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    record.state = "blocked"
    record.exit_code = 1
    record.completed_at = time.time()
    processes[0].returncode = 1

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    resumed = client.post("/api/control/runs/bg_0/resume", headers=_headers(alice), json={})

  assert detail.status_code == 200, detail.text
  assert detail.json()["state"] == "failed"
  assert detail.json()["resumable"] is True
  assert resumed.status_code == 200, resumed.text
  assert resumed.json()["resumed_from"] == "bg_0"


def _inbox_kinds(record) -> list[str]:
  return [
    json.loads(line)["kind"]
    for line in record.operator_inbox_path.read_text(encoding="utf-8").splitlines()
  ]


def _wait_for_settled_state(client: TestClient, run_id: str, headers) -> dict[str, Any]:
  # Bounds a hang, never a speed.
  deadline = time.monotonic() + 30
  while True:
    payload = client.get(f"/api/control/runs/{run_id}", headers=headers).json()
    if payload["state"] != "running" or time.monotonic() >= deadline:
      return payload
    time.sleep(0.02)


def test_dispatch_and_resume_on_a_busy_approval_ledger_are_the_named_retryable_refusal(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import approval_store

  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)
  dispatch = {
    "kind": "autonomous",
    "profile": "analyst",
    "mode": "skill",
    "skill": "resumable-skill",
    "context": "Original work packet",
  }
  refusal = {
    "error": "approval_ledger_unavailable",
    "detail": "Approval store unavailable",
    "retryable": True,
  }

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    first = client.post("/api/control/runs", headers=_headers(alice), json=dispatch)
    assert first.status_code == 200, first.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    record.state = "failed"
    record.exit_code = 1
    record.completed_at = time.time()
    processes[0].returncode = 1

    # The launch reads its owner's approval_policy row from the gateway's ledger.
    # Another opener holds the ledger's custody lock, so that read is refused.
    monkeypatch.setattr(approval_store, "_CUSTODY_WAIT_SECONDS", 0.05)
    ledger_dir = app.state.gateway_approval_store.path.parent
    holder = os.open(ledger_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
      fcntl.flock(holder, fcntl.LOCK_EX)
      busy_dispatch = client.post("/api/control/runs", headers=_headers(alice), json=dispatch)
      busy_resume = client.post("/api/control/runs/bg_0/resume", headers=_headers(alice), json={})
    finally:
      os.close(holder)

    assert busy_dispatch.status_code == 503, busy_dispatch.text
    assert busy_dispatch.json() == refusal
    assert busy_resume.status_code == 503, busy_resume.text
    assert busy_resume.json() == refusal
    assert sorted(app.state.subprocess_registry._tasks) == ["bg_0"]

    dispatched = client.post("/api/control/runs", headers=_headers(alice), json=dispatch)
    resumed = client.post("/api/control/runs/bg_0/resume", headers=_headers(alice), json={})

  assert dispatched.status_code == 200, dispatched.text
  assert resumed.status_code == 200, resumed.text
  assert resumed.json()["resumed_from"] == "bg_0"


def test_pause_route_stops_a_resumable_run_that_resume_then_continues(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    bob = _control_session(client, "bob", email="bob@example.com")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "context": "Original work packet",
      },
    )
    assert start.status_code == 200, start.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    live = client.get("/api/control/runs/bg_0", headers=_headers(alice)).json()
    assert live["state"] == "running"
    assert live["pausable"] is True
    assert live["resumable"] is False

    foreign = client.post("/api/control/runs/bg_0/pause", headers=_headers(bob))
    assert foreign.status_code == 404, foreign.text
    assert _inbox_kinds(record) == []

    first = client.post("/api/control/runs/bg_0/pause", headers=_headers(alice))
    repeat = client.post("/api/control/runs/bg_0/pause", headers=_headers(alice))
    assert first.status_code == 200, first.text
    assert repeat.status_code == 200, repeat.text
    assert first.json()["state"] == repeat.json()["state"] == "running"
    assert _inbox_kinds(record) == ["operator_pause"]

    # The child stops at its safe boundary: its paused root terminal is
    # acknowledged over the event channel, then it exits cleanly.
    processes[0]._event_channel.complete(
      {
        "type": "stream_complete",
        "terminal_disposition": "interrupted",
        "reason": "operator_pause",
      },
      timeout_seconds=20,
    )
    processes[0].returncode = 0
    paused = _wait_for_settled_state(client, "bg_0", _headers(alice))
    assert paused["state"] == "paused"
    assert paused["resumable"] is True
    assert paused["pausable"] is False
    assert paused["terminal_receipt"]["disposition"] == "paused"

    again = client.post("/api/control/runs/bg_0/pause", headers=_headers(alice))
    assert again.status_code == 200, again.text
    assert again.json()["state"] == "paused"
    assert _inbox_kinds(record) == ["operator_pause"]

    resumed = client.post("/api/control/runs/bg_0/resume", headers=_headers(alice), json={})

  assert resumed.status_code == 200, resumed.text
  assert resumed.json()["resumed_from"] == "bg_0"


def test_pause_route_refuses_a_task_run_naming_cancel_and_steer(
  monkeypatch,
  tmp_path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "Review the portfolio",
      },
    )
    assert start.status_code == 200, start.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    live = client.get("/api/control/runs/bg_0", headers=_headers(alice)).json()
    refused = client.post("/api/control/runs/bg_0/pause", headers=_headers(alice))
    inbox = _inbox_kinds(record)

  assert live["pausable"] is False
  assert refused.status_code == 409, refused.text
  assert refused.json()["detail"]["error"] == "autonomous_run_not_resumable"
  assert refused.json()["detail"]["alternatives"] == ["cancel", "steer"]
  assert inbox == []


def _turn_estimate_cost_detail(monkeypatch, tmp_path):
  _write_rehydrate_manifest(
    tmp_path,
    "bg_6",
    control_run_id="run-live-cost",
    user_id="alice",
    state="completed",
    completed_at=220.0,
  )
  _write_rehydrate_events(
    tmp_path,
    "bg_6",
    [
      {
        "type": "turn_complete",
        "run_id": "run-live-cost",
        "control_run_id": "run-live-cost",
        "turn": 1,
        "usage": {"input_tokens": 100, "output_tokens": 20, "estimated_cost": 0.01},
      },
      {
        "type": "turn_complete",
        "run_id": "run-live-cost",
        "control_run_id": "run-live-cost",
        "turn": 2,
        "usage": {"input_tokens": 200, "output_tokens": 40, "estimated_cost": 0.02},
      },
    ],
  )
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    detail = client.get("/api/control/runs/run-live-cost", headers=_headers(alice))

  return detail


def test_rehydrated_turn_cost_run_is_visible(monkeypatch, tmp_path) -> None:
  detail = _turn_estimate_cost_detail(monkeypatch, tmp_path)
  assert detail.status_code == 200, detail.text


def test_run_cost_sums_turn_estimates_when_terminal_total_missing(monkeypatch, tmp_path) -> None:
  detail = _turn_estimate_cost_detail(monkeypatch, tmp_path)
  assert detail.json()["cost_usd"] == 0.03


def test_autonomous_state_passes_interrupted_through() -> None:
  from agent_gateway.control_plane.runs import _autonomous_state

  assert _autonomous_state("interrupted") == "interrupted"


def _interrupted_terminal_detail(
  monkeypatch,
  tmp_path,
  *,
  reason: str = "client_disconnect",
  pause_requested_at_ns: int | None = None,
) -> httpx2.Response:
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  _write_rehydrate_manifest(
    tmp_path,
    "bg_9",
    control_run_id="run-interrupted-terminal",
    user_id="alice",
    state="completed",
    skill="resumable-skill",
    exit_code=0,
    error=None,
    completed_at=220.0,
  )
  if pause_requested_at_ns is not None:
    stored = read_run_manifest(_autonomous_log_dir(tmp_path), "bg_9")
    stored["pause_requested_at_ns"] = pause_requested_at_ns
    store_run_manifest(_autonomous_log_dir(tmp_path), stored)
  _write_rehydrate_events(
    tmp_path,
    "bg_9",
    [
      {
        "type": "stream_complete",
        "terminal_disposition": "interrupted",
        "reason": reason,
        "run_id": "run-interrupted-terminal",
        "control_run_id": "run-interrupted-terminal",
        "ts": 219,
      }
    ],
  )
  app = _make_app(
    monkeypatch,
    tmp_path,
    control_skills_dir=skills_dir,
  )

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    detail = client.get(
      "/api/control/runs/run-interrupted-terminal",
      headers=_headers(alice),
    )

  return detail


def test_rehydrated_terminal_run_is_visible(monkeypatch, tmp_path) -> None:
  detail = _interrupted_terminal_detail(monkeypatch, tmp_path)
  assert detail.status_code == 200, detail.text


def test_interrupted_terminal_projects_resumable_interrupted_control_run(
  monkeypatch,
  tmp_path,
) -> None:
  detail = _interrupted_terminal_detail(monkeypatch, tmp_path)
  payload = detail.json()
  assert payload["state"] == "interrupted"
  assert payload["resumable"] is True


def test_rehydrated_operator_pause_terminal_projects_resumable_paused_run(
  monkeypatch,
  tmp_path,
) -> None:
  detail = _interrupted_terminal_detail(
    monkeypatch, tmp_path, reason="operator_pause", pause_requested_at_ns=1,
  )
  payload = detail.json()
  assert payload["state"] == "paused"
  assert payload["resumable"] is True
  assert payload["pausable"] is False
  assert payload["error"] is None
  assert payload["terminal_receipt"]["disposition"] == "paused"


@pytest.mark.parametrize(
  ("internal_state", "projected_state"),
  [
    ("starting", "starting"),
    ("queued", "queued"),
    ("remediating", "running"),
  ],
)
def test_autonomous_messageable_matches_operator_message_acceptance(
  monkeypatch,
  tmp_path,
  internal_state: str,
  projected_state: str,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert start.status_code == 200, start.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    record.state = internal_state

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    message = client.post(
      "/api/control/runs/bg_0/messages",
      headers=_headers(alice),
      json={"message": "continue", "message_id": f"msg-{internal_state}"},
    )

  assert detail.status_code == 200, detail.text
  assert detail.json()["state"] == projected_state
  assert detail.json()["messageable"] is False
  assert message.status_code == 500, message.text
  assert message.json()["detail"] == "Autonomous run is not accepting messages"


def test_autonomous_child_stream_complete_keeps_parent_messageable(
  monkeypatch,
  tmp_path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "summarize",
      },
    )
    assert start.status_code == 200, start.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    assert record.event_lines is not None
    record.event_lines.append({
      "type": "stream_complete",
      "terminal_disposition": "completed",
      "sub_agent_id": "sub0:spawned",
    })

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    message = client.post(
      "/api/control/runs/bg_0/messages",
      headers=_headers(alice),
      json={
        "message": "continue parent work",
        "message_id": "msg-after-child-complete",
      },
    )

  assert detail.status_code == 200, detail.text
  assert detail.json()["state"] == "running"
  assert detail.json()["messageable"] is True
  assert message.status_code == 200, message.text
  assert message.json()["delivery_status"] == "delivered"


def _exercise_rehydrated_interrupted_resume(monkeypatch, tmp_path):
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  _write_rehydrate_manifest(
    tmp_path,
    "bg_0",
    state="running",
    completed_at=None,
    exit_code=None,
    skill="resumable-skill",
  )
  _write_rehydrate_events(
    tmp_path,
    "bg_0",
    [
      {
        "type": "text_delta",
        "text": "persisted event",
        "run_id": "bg_0",
        "control_run_id": "bg_0",
        "ts": 321,
      }
    ],
  )
  log_dir = _autonomous_log_dir(tmp_path)
  (log_dir / "bg_0.log").write_text("rehydrated log line\n", encoding="utf-8")
  (log_dir / "bg_0.operator-messages.jsonl").write_text(
    '{"message_id":"op-1","message":"operator context","sent_at":300}\n',
    encoding="utf-8",
  )
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    resumed = client.post(
      "/api/control/runs/bg_0/resume",
      headers=_headers(alice),
      json={"message": "resume safely", "request_id": "resume-rehydrated"},
    )

  return detail, resumed, processes, app


def test_rehydrated_interrupted_resumable_skill_uses_existing_resume_flow(monkeypatch, tmp_path) -> None:
  detail, resumed, processes, app = _exercise_rehydrated_interrupted_resume(monkeypatch, tmp_path)
  assert detail.status_code == 200, detail.text
  assert detail.json()["state"] == "interrupted"
  assert detail.json()["resumable"] is True

  assert resumed.status_code == 200, resumed.text
  payload = resumed.json()
  assert payload["resumed_from"] == "bg_0"
  assert payload["run"]["run_id"] == "bg_1"
  assert payload["run"]["resumed_from"] == "bg_0"
  assert payload["run"]["state"] == "running"
  assert len(processes) == 1
  original = app.state.subprocess_registry._tasks["bg_0"]
  assert original.state == "interrupted"
  assert original.error == "gateway restarted while run was active"
  assert original.proc is None
  assert original.resumed_as == ["bg_1"]
  resumed_record = app.state.subprocess_registry._tasks["bg_1"]
  assert resumed_record.context is not None
  assert "state=interrupted" in resumed_record.context
  assert "operator context" in resumed_record.context
  assert "rehydrated log line" in resumed_record.context


def test_rehydrated_interrupted_resume_uses_durable_event_evidence(monkeypatch, tmp_path) -> None:
  detail, _resumed, _processes, app = _exercise_rehydrated_interrupted_resume(monkeypatch, tmp_path)
  assert detail.json()["ended_at"] == "1970-01-01T00:05:21Z"
  original = app.state.subprocess_registry._tasks["bg_0"]
  assert original.completed_at == 321.0
  resumed_record = app.state.subprocess_registry._tasks["bg_1"]
  assert resumed_record.context is not None
  assert "persisted event" in resumed_record.context


def test_autonomous_resume_starts_linked_run_for_resumable_interrupted_skill(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "context": "Original work packet",
        "ticker": "MSFT",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text

    original = app.state.subprocess_registry._tasks["bg_0"]
    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    processes[0].returncode = 1
    original.log_path.write_text("prior log line\n", encoding="utf-8")
    original.operator_inbox_path.write_text(
      '{"message_id":"op-1","message":"tighten scope","sent_at":1}\n',
      encoding="utf-8",
    )

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    assert detail.status_code == 200, detail.text
    assert detail.json()["resumable"] is True

    resumed = client.post(
      "/api/control/runs/bg_0/resume",
      headers=_headers(alice),
      json={"message": "resume from the latest safe point", "request_id": "resume-1"},
    )
    assert resumed.status_code == 200, resumed.text
    payload = resumed.json()
    assert payload["resumed_from"] == "bg_0"
    assert payload["run"]["run_id"] == "bg_1"
    assert payload["run"]["resumed_from"] == "bg_0"
    assert payload["run"]["state"] == "running"

    assert original.resumed_as == ["bg_1"]
    resumed_record = app.state.subprocess_registry._tasks["bg_1"]
    assert resumed_record.context is not None
    assert "Original work packet" in resumed_record.context
    assert "resume from the latest safe point" in resumed_record.context
    assert "tighten scope" in resumed_record.context
    assert "prior log line" in resumed_record.context


_OBJECTIVE = "Job job_1, brief revision 1, for the analyst.\nScope: build the model."


def _signed_objective(env: dict[str, str]) -> str | None:
  return verify_autonomous_launch_envelope(
    HMAC_KEY,
    Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
  ).workload.objective


def test_a_skill_dispatch_carries_its_objective_and_owner_resume_copies_it(
  monkeypatch,
  tmp_path,
) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "ticker": "MSFT",
        "objective": f"  {_OBJECTIVE}\n",
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    original = app.state.subprocess_registry._tasks["bg_0"]
    assert original.objective == _OBJECTIVE
    assert _signed_objective(envs[0]) == _OBJECTIVE

    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    processes[0].returncode = 1
    resumed = client.post(
      "/api/control/runs/bg_0/resume",
      headers=_headers(alice),
      json={"message": "resume from the latest safe point"},
    )
    assert resumed.status_code == 200, resumed.text

  successor = app.state.subprocess_registry._tasks["bg_1"]
  assert successor.resumed_from == "bg_0"
  assert successor.objective == _OBJECTIVE
  assert _signed_objective(envs[1]) == _OBJECTIVE


def test_autonomous_dispatch_refuses_an_objective_outside_skill_mode_or_without_text(
  monkeypatch,
  tmp_path,
) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  cases = (
    ({"mode": "task", "task": "summarize", "objective": _OBJECTIVE}, "objective requires mode='skill'"),
    ({"mode": "pack", "pack": "daily-risk-pack", "objective": _OBJECTIVE}, "objective requires mode='skill'"),
    ({"mode": "once", "objective": _OBJECTIVE}, "objective requires mode='skill'"),
    ({"objective": _OBJECTIVE}, "objective requires mode='skill'"),
    ({"mode": "skill", "skill": "earnings-review", "objective": "  \n "}, "objective must be non-empty text"),
    ({"mode": "skill", "skill": "earnings-review", "objective": "a\x00b"}, "objective must not contain NUL"),
  )

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    for overrides, expected_detail in cases:
      response = client.post(
        "/api/control/runs",
        headers=_headers(alice),
        json={"kind": "autonomous", "profile": "analyst", **overrides},
      )
      assert response.status_code == 422, response.text
      assert expected_detail in response.text

  assert app.state.subprocess_registry._tasks == {}
  assert processes == []
  assert envs == []


_TOOL_RULES = {
  "version": 1,
  "rules": [
    {"when": {"run_kind": "skill_run"}, "groups": {"portfolio-trading-mcp": "off"}},
    {"groups": {"roam-research": "on_demand"}},
  ],
}


def test_a_dispatch_stores_its_tool_rules_and_an_owner_resume_carries_them(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "ticker": "MSFT",
        "tool_rules": _TOOL_RULES,
        "channel": "tui",
      },
    )
    assert start.status_code == 200, start.text
    original = app.state.subprocess_registry._tasks["bg_0"]
    assert original.launch_tool_rules == parse_tool_rules_document(_TOOL_RULES, source="test")
    assert read_run_manifest(_autonomous_log_dir(tmp_path))["launch_tool_rules"] == _TOOL_RULES

    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    processes[0].returncode = 1
    resumed = client.post(
      "/api/control/runs/bg_0/resume",
      headers=_headers(alice),
      json={"message": "resume from the latest safe point"},
    )
    assert resumed.status_code == 200, resumed.text

  assert app.state.subprocess_registry._tasks["bg_1"].launch_tool_rules == parse_tool_rules_document(
    _TOOL_RULES, source="test",
  )
  assert read_run_manifest(_autonomous_log_dir(tmp_path), "bg_1")["launch_tool_rules"] == _TOOL_RULES


def test_a_dispatch_without_tool_rules_writes_a_manifest_without_the_key(
  monkeypatch,
  tmp_path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert start.status_code == 200, start.text

  assert app.state.subprocess_registry._tasks["bg_0"].launch_tool_rules is None
  assert "launch_tool_rules" not in read_run_manifest(_autonomous_log_dir(tmp_path))


@pytest.mark.parametrize(
  ("tool_rules", "finding"),
  [
    ({"version": 2, "rules": []}, "control-door launch tool_rules: version: must be 1"),
    (
      {"version": 1, "rules": [{"groups": {"fred-mcp": "hidden"}}]},
      "control-door launch tool_rules: rules[0].groups.fred-mcp",
    ),
    (
      {"version": 1, "rules": [{"groups": {"fred-mcp": ["off"]}}]},
      "control-door launch tool_rules: rules[0].groups.fred-mcp",
    ),
    (
      {
        "version": 1,
        "rules": [
          {"when": {"skill": "comp-sheet"}, "groups": {"fred-mcp": "off"}},
          {"when": {"run_kind": "skill_run"}, "groups": {"fred-mcp": "shown"}},
        ],
      },
      "control-door launch tool_rules: rules[1].groups.fred-mcp: conflicts with rules[0]",
    ),
  ],
)
def test_a_dispatch_with_tool_rules_that_do_not_parse_is_refused_at_the_door(
  monkeypatch,
  tmp_path,
  tool_rules: dict[str, Any],
  finding: str,
) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize",
        "tool_rules": tool_rules,
      },
    )

  assert response.status_code == 422, response.text
  assert finding in response.text
  assert app.state.subprocess_registry._tasks == {}
  assert processes == []
  assert envs == []


def test_frozen_true_resume_fact_survives_source_deletion_and_control_reads(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    started = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
      },
    )
    assert started.status_code == 200, started.text
    original = app.state.subprocess_registry._tasks["bg_0"]
    assert original.skill_resume_allowed is True
    original.state = "interrupted"
    original.completed_at = time.time()
    processes[0].returncode = 1
    skill_path = skills_dir / "resumable-skill.md"
    skill_path.write_text(
      skill_path.read_text(encoding="utf-8").replace(
        "resumable: true",
        "resumable: false",
      ),
      encoding="utf-8",
    )
    app.state.subprocess_registry._autonomous_skill_admission_policy_resolver = (
      lambda _skill: (_ for _ in ()).throw(
        AssertionError("control and resume must not consult current source")
      )
    )

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    skill_path.unlink()
    deleted_detail = client.get(
      "/api/control/runs/bg_0",
      headers=_headers(alice),
    )
    listing = client.get("/api/control/runs", headers=_headers(alice))
    message = client.post(
      "/api/control/runs/bg_0/messages",
      headers=_headers(alice),
      json={"message": "continue", "message_id": "frozen-message"},
    )

    assert detail.status_code == 200, detail.text
    assert detail.json()["resumable"] is True
    assert deleted_detail.status_code == 200, deleted_detail.text
    assert deleted_detail.json()["resumable"] is True
    assert listing.status_code == 200, listing.text
    assert next(
      item for item in listing.json()["runs"] if item["run_id"] == "bg_0"
    )["resumable"] is True
    assert message.status_code == 200, message.text
    assert message.json()["delivery_status"] == "delivered"
    assert message.json()["run"]["resumed_from"] == "bg_0"
    successor = app.state.subprocess_registry._tasks["bg_1"]
    assert successor.skill_resume_allowed is True
    cancelled = client.delete(
      "/api/control/runs/bg_1",
      headers=_headers(alice),
    )
    assert cancelled.status_code == 200, cancelled.text


def test_frozen_false_resume_fact_survives_later_source_promotion(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  skill_path = skills_dir / "resumable-skill.md"
  skill_path.write_text(
    skill_path.read_text(encoding="utf-8").replace(
      "resumable: true",
      "resumable: false",
    ),
    encoding="utf-8",
  )
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    started = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
      },
    )
    assert started.status_code == 200, started.text
    original = app.state.subprocess_registry._tasks["bg_0"]
    assert original.skill_resume_allowed is False
    original.state = "interrupted"
    original.completed_at = time.time()
    processes[0].returncode = 1
    skill_path.write_text(
      skill_path.read_text(encoding="utf-8").replace(
        "resumable: false",
        "resumable: true",
      ),
      encoding="utf-8",
    )

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    resumed = client.post(
      "/api/control/runs/bg_0/resume",
      headers=_headers(alice),
      json={},
    )

    assert detail.status_code == 200, detail.text
    assert detail.json()["resumable"] is False
    assert resumed.status_code == 409, resumed.text
    assert resumed.json()["detail"] == "Autonomous run is not resumable"


def test_autonomous_resume_allows_only_one_active_replacement(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  monkeypatch.setenv("AGENT_GATEWAY_AUTONOMOUS_MAX_RUNNING", "3")
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)
  original_start = app.state.subprocess_registry.start

  async def delayed_start(*args, **kwargs):
    await asyncio.sleep(0.05)
    return await original_start(*args, **kwargs)

  app.state.subprocess_registry.start = delayed_start

  async def run_concurrent_resume():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
      alice = await client.post(
        "/api/control/session",
        json={
          "api_key": API_KEY,
          "user_id": "alice",
          "user_email": "alice@example.com",
          "context": {"channel": "tui"},
        },
      )
      assert alice.status_code == 200, alice.text
      headers = _headers(alice.json())
      start = await client.post(
        "/api/control/runs",
        headers=headers,
        json={
          "kind": "autonomous",
          "profile": "analyst",
          "mode": "skill",
          "skill": "resumable-skill",
          "context": "Original work packet",
        },
      )
      assert start.status_code == 200, start.text

      original = app.state.subprocess_registry._tasks["bg_0"]
      original.state = "failed"
      original.exit_code = 1
      original.completed_at = time.time()
      processes[0].returncode = 1

      first, second = await asyncio.gather(
        client.post("/api/control/runs/bg_0/resume", headers=headers, json={"request_id": "resume-1"}),
        client.post("/api/control/runs/bg_0/resume", headers=headers, json={"request_id": "resume-2"}),
      )
      replacement = app.state.subprocess_registry._tasks["bg_1"]
      processes[1].returncode = 0
      if replacement.reaper_task is not None:
        await replacement.reaper_task
      return original, first, second

  original, first, second = asyncio.run(run_concurrent_resume())

  statuses = sorted([first.status_code, second.status_code])
  assert statuses == [200, 409]
  assert original.resumed_as == ["bg_1"]
  assert set(app.state.subprocess_registry._tasks) == {"bg_0", "bg_1"}


@pytest.mark.parametrize("replacement_state", ["queued", "waiting"])
def test_autonomous_resume_blocks_existing_queued_or_waiting_replacement(
  monkeypatch,
  tmp_path,
  replacement_state: str,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  monkeypatch.setenv("AGENT_GATEWAY_AUTONOMOUS_MAX_RUNNING", "3")
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    first = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "context": "Original work packet",
      },
    )
    second = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "context": "Replacement already queued",
      },
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text

    original = app.state.subprocess_registry._tasks["bg_0"]
    replacement = app.state.subprocess_registry._tasks["bg_1"]
    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    original.resumed_as = ["bg_1"]
    replacement.state = replacement_state
    processes[0].returncode = 1

    resumed = client.post("/api/control/runs/bg_0/resume", headers=_headers(alice), json={})

  assert resumed.status_code == 409, resumed.text
  assert resumed.json()["detail"] == "Autonomous run already has an active resume"
  assert set(app.state.subprocess_registry._tasks) == {"bg_0", "bg_1"}


def test_autonomous_resume_context_preserves_recovery_packet_when_original_context_is_large(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "context": "ORIGINAL-" + ("x" * 20000),
      },
    )
    assert start.status_code == 200, start.text

    original = app.state.subprocess_registry._tasks["bg_0"]
    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    processes[0].returncode = 1
    original.event_lines = [
      {
        "type": "tool_call_start",
        "tool_call_id": "tool-1",
        "tool_name": "fmp_fetch",
        "tool_input": {
          "endpoint": "income_statement",
          "symbol": "NVDA",
          "large": "x" * 2000,
        },
      },
      {
        "type": "tool_call_complete",
        "tool_call_id": "tool-1",
        "tool_name": "fmp_fetch",
        "result": {
          "status": "success",
          "rows": [{"period": "Q1 FY2027", "revenue": 44.06}],
          "large": "y" * 5000,
        },
        "duration_ms": 123,
        "server": "fmp-mcp",
        "is_error": False,
      },
      {
        "type": "tool_call_complete",
        "tool_call_id": "tool-2",
        "tool_name": "fms_report_earnings_review",
        "error": {"message": "judgment missing dashboard_headline"},
        "duration_ms": 42,
        "is_error": True,
      },
    ]
    original.log_path.write_text("prior log line\n", encoding="utf-8")
    original.operator_inbox_path.write_text(
      '{"message_id":"op-1","message":"tighten scope","sent_at":1}\n',
      encoding="utf-8",
    )

    resumed = client.post(
      "/api/control/runs/bg_0/resume",
      headers=_headers(alice),
      json={"message": "resume from the latest safe point"},
    )
    assert resumed.status_code == 200, resumed.text

  resumed_context = app.state.subprocess_registry._tasks["bg_1"].context or ""
  assert "resume from the latest safe point" in resumed_context
  assert "tighten scope" in resumed_context
  assert "Prior completed tool results for recovery" in resumed_context
  assert "fmp_fetch" in resumed_context
  assert "income_statement" in resumed_context
  assert "Q1 FY2027" in resumed_context
  assert "fms_report_earnings_review" in resumed_context
  assert "judgment missing dashboard_headline" in resumed_context
  assert "prior log line" in resumed_context
  assert "Do not repeat durable writes" in resumed_context


def test_autonomous_resume_rejects_non_resumable_skill(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  skills_dir.mkdir()
  (skills_dir / "one-shot.md").write_text(
    """---
name: one-shot
execution_class: node.implement
description: One shot test skill
agent_callable: true
resumable: false
---
Run once.
""",
    encoding="utf-8",
  )
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "one-shot",
        "context": "Original work packet",
      },
    )
    assert start.status_code == 200, start.text

    original = app.state.subprocess_registry._tasks["bg_0"]
    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    processes[0].returncode = 1

    resumed = client.post("/api/control/runs/bg_0/resume", headers=_headers(alice), json={})
    assert resumed.status_code == 409
    assert resumed.json()["detail"] == "Autonomous run is not resumable"
    assert set(app.state.subprocess_registry._tasks) == {"bg_0"}


def test_autonomous_resume_rejects_model_writer_skill_even_when_metadata_resumable(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  skills_dir.mkdir()
  (skills_dir / "model-update.md").write_text(
    """---
name: model-update
execution_class: node.mutate
description: Model update writer
agent_callable: true
resumable: true
mutation_mode: model_writer
required_context: []
requires_portfolio_context: false
catalog: false
semantic_metadata:
  contract_name: skill-metadata
  schema_version: '2'
  catalog_version: skill-catalog/2
  skill_id: model-update
  tool_refs: []
  allowed_effects: [state_write]
  approval_constraints: [runtime_policy]
  output_contracts:
    - owner: platform
      contract_name: skill-result-envelope
      schema_version: '1'
  credential_requirements: []
  scheduling:
    eligibility: ineligible
    opt_in: not_required
---
Update the model.
""",
    encoding="utf-8",
  )
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "model-update",
        "context": "Original work packet",
        "ticker": "MSFT",
      },
    )
    assert start.status_code == 200, start.text

    original = app.state.subprocess_registry._tasks["bg_0"]
    original.state = "failed"
    original.exit_code = 1
    original.completed_at = time.time()
    processes[0].returncode = 1

    detail = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    assert detail.status_code == 200, detail.text
    assert detail.json()["resumable"] is False

    resumed = client.post("/api/control/runs/bg_0/resume", headers=_headers(alice), json={})
    assert resumed.status_code == 409
    assert resumed.json()["detail"] == "Autonomous run is not resumable"
    assert set(app.state.subprocess_registry._tasks) == {"bg_0"}


def test_autonomous_dispatch_requires_control_session(monkeypatch, tmp_path) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    chat_session = app.state.auth.session_store.create_session(
      api_key_hash="test-hash",
      user_id="alice",
      user_email="alice@example.com",
      kind="chat",
    )
    chat_session.channel = "tui"
    chat_token = app.state.auth.issue_token(chat_session)

    response = client.post(
      "/api/control/runs",
      headers={"Authorization": f"Bearer {chat_token}"},
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )

    assert response.status_code == 401
    assert app.state.subprocess_registry._tasks == {}


def test_autonomous_dispatch_rejects_control_session_channel_override(monkeypatch, tmp_path) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", channel="tui")

    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "summarize",
        "channel": "excel",
      },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Channel mismatch"
    assert app.state.subprocess_registry._tasks == {}


def test_autonomous_dispatch_applies_the_channels_profile_allowlist(monkeypatch, tmp_path) -> None:
  """A session on a channel admitted only to `community` cannot launch a run as
  `analyst`: the dispatch applies the channel's profile allowlist as chat init
  does, with chat init's answer. A permitted profile launches; a channel the
  allowlist does not name is unrestricted."""
  processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(
    monkeypatch, tmp_path,
    channel_profile_allowlist={"discord": frozenset({"community"})},
  )

  with TestClient(app) as client:
    discord = _control_session(client, "alice", channel="discord")
    refused = client.post(
      "/api/control/runs",
      headers=_headers(discord),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert refused.status_code == 403, refused.text
    assert refused.json()["detail"] == "Profile 'analyst' is not permitted on channel 'discord'"
    assert app.state.subprocess_registry._tasks == {}
    assert processes == []

    permitted = client.post(
      "/api/control/runs",
      headers=_headers(discord),
      json={"kind": "autonomous", "profile": "community", "mode": "task", "task": "summarize"},
    )
    assert permitted.status_code == 200, permitted.text

    tui = _control_session(client, "bob", channel="tui")
    unrestricted = client.post(
      "/api/control/runs",
      headers=_headers(tui),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert unrestricted.status_code == 200, unrestricted.text
  assert len(processes) == 2


def test_autonomous_dispatch_rejects_retired_dev_mode_before_spawn(monkeypatch, tmp_path) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    web_session = _control_session(client, "alice", channel="web")
    cli_session = _control_session(client, "bob", channel="cli")

    for session in (web_session, cli_session):
      for retired_value in (True, False):
        payload = {
          "kind": "autonomous",
          "profile": "analyst",
          "mode": "skill",
          "skill": "earnings-review",
          "context": "Retired dev authority must not be accepted.",
          "ticker": "AAPL",
          "dev_mode": retired_value,
        }
        response = client.post(
          "/api/control/runs",
          headers=_headers(session),
          json=payload,
        )

        assert response.status_code == 422
        assert "dev_mode" in response.text

  assert app.state.subprocess_registry._tasks == {}
  assert processes == []
  assert envs == []


def test_autonomous_dispatch_ignores_retired_qa_bridge_header(monkeypatch, tmp_path) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  monkeypatch.setenv("APP_ENV", "test")
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    web_session = _control_session(client, "alice", channel="web")

    response = client.post(
      "/api/control/runs",
      headers={
        **_headers(web_session),
        "X-Agent-Control-QA-Bridge": "fixture-approval-artifact",
      },
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "earnings-review",
        "context": "A retired QA header must not bypass the web guard.",
        "dev_mode": True,
      },
    )

  assert response.status_code == 422
  assert "dev_mode" in response.text
  assert app.state.subprocess_registry._tasks == {}
  assert processes == []
  assert envs == []


def test_autonomous_dispatch_validation_error_returns_422_and_releases_slot(monkeypatch, tmp_path) -> None:
  _processes, envs = _install_fake_spawn(monkeypatch)
  monkeypatch.setenv("AGENT_GATEWAY_AUTONOMOUS_MAX_RUNNING", "1")
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    invalid = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "task",
        "task": "summarize",
        "context": "task mode should not pass separate context",
      },
    )
    assert invalid.status_code == 422
    assert invalid.json()["detail"] == (
      "autonomous launch workload fields are incompatible with its mode "
      "(mode='task'; offending fields: context)"
    )

    valid = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert valid.status_code == 200, valid.text
    assert valid.json()["run_id"] == "bg_1"
    record = app.state.subprocess_registry._tasks["bg_1"]
    assert record.dev_mode is False
    assert record.cmd == [
      sys.executable,
      "-m",
      "agent.autonomous",
      "--profile",
      "analyst",
      "--task",
      "summarize",
    ]
    assert "ANALYST_DEV_MODE" not in envs[-1]


def test_autonomous_dispatch_refuses_out_of_domain_research_file_id(monkeypatch, tmp_path) -> None:
  """The safety case: no run is started for a value outside the supported range.

  2**63 is not a research file id. Before the domain rule got one owner it passed the
  schema, was signed into the launch envelope, written to the manifest and crossed argv,
  and only died with a bare ValueError inside the child — after the process was spawned.
  """
  processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    for rejected in (0, -1, 1.5, True, "1", 1 << 63):
      response = client.post(
        "/api/control/runs",
        headers=_headers(alice),
        json={
          "kind": "autonomous",
          "profile": "analyst",
          "mode": "skill",
          "skill": "earnings-review",
          "research_file_id": rejected,
        },
      )
      assert response.status_code == 422, (rejected, response.text)

    assert processes == []
    assert app.state.subprocess_registry._tasks == {}

    accepted = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "earnings-review",
        "research_file_id": (1 << 63) - 1,
      },
    )
    assert accepted.status_code == 200, accepted.text


def test_autonomous_dispatch_accepts_module_safe_profile_names(monkeypatch, tmp_path) -> None:
  _processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "custom_research_profile",
        "mode": "task",
        "task": "summarize",
      },
    )

    assert response.status_code == 200, response.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    assert record.profile == "custom_research_profile"
    assert record.cmd[:5] == [
      sys.executable,
      "-m",
      "agent.autonomous",
      "--profile",
      "custom_research_profile",
    ]


def test_control_profiles_lists_backend_available_profiles(monkeypatch, tmp_path) -> None:
  _install_fake_spawn(monkeypatch)
  profiles = {
    "analyst": SimpleNamespace(
      name="analyst",
      channel_context="excel",
      supports_autonomous_execution=True,
    ),
    "advisor": SimpleNamespace(
      name="advisor",
      channel_context="excel",
      supports_autonomous_execution=True,
    ),
    "research_producer": SimpleNamespace(
      name="research_producer",
      channel_context="excel",
      supports_autonomous_execution=True,
    ),
    "community": SimpleNamespace(
      name="community",
      channel_context="discord",
      supports_autonomous_execution=True,
    ),
    "interactive_only": SimpleNamespace(
      name="interactive_only",
      channel_context="excel",
      supports_autonomous_execution=False,
    ),
  }
  app = _make_app(
    monkeypatch,
    tmp_path,
    control_profile_names_provider=lambda: profiles,
    control_profile_loader=profiles.__getitem__,
  )

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    response = client.get("/api/control/profiles", headers=_headers(alice))

    assert response.status_code == 200, response.text
    profile_names = {entry["name"] for entry in response.json()["profiles"]}
    assert profile_names == {
      "analyst",
      "advisor",
      "research_producer",
      "community",
    }


def test_autonomous_dispatch_admits_the_community_profile(
  monkeypatch,
  tmp_path,
) -> None:
  """Dispatch hands the profile to the runner; community supports autonomous execution."""
  processes, _envs = _install_fake_spawn(monkeypatch)
  profiles = {
    "community": SimpleNamespace(
      name="community",
      supports_autonomous_execution=True,
    ),
  }
  app = _make_app(
    monkeypatch,
    tmp_path,
    control_profile_names_provider=lambda: profiles,
    control_profile_loader=profiles.__getitem__,
  )

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "community",
        "mode": "task",
        "task": "summarize",
      },
    )

  assert response.status_code == 200, response.text
  assert len(processes) == 1


def test_autonomous_dispatch_rejects_unknown_profile_with_422(
  monkeypatch,
  tmp_path,
) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  profiles = {
    "analyst": SimpleNamespace(name="analyst", supports_autonomous_execution=True),
  }
  app = _make_app(
    monkeypatch,
    tmp_path,
    control_profile_names_provider=lambda: profiles,
    control_profile_loader=profiles.__getitem__,
  )

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "no_such_profile_probe",
        "mode": "task",
        "task": "summarize",
      },
    )

  assert response.status_code == 422, response.text
  assert "Unknown profile" in response.json()["detail"]
  assert len(processes) == 0


def test_autonomous_run_response_preserves_waiting_and_queued_states(monkeypatch, tmp_path) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert start.status_code == 200, start.text
    record = app.state.subprocess_registry._tasks["bg_0"]

    record.state = "queued"
    queued = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    assert queued.status_code == 200, queued.text
    assert queued.json()["state"] == "queued"

    record.state = "waiting"
    waiting = client.get("/api/control/runs/bg_0", headers=_headers(alice))
    assert waiting.status_code == 200, waiting.text
    assert waiting.json()["state"] == "waiting"


@pytest.mark.parametrize("state", ["queued", "waiting"])
def test_autonomous_cancel_terminalizes_queued_and_waiting_runs(monkeypatch, tmp_path, state: str) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert start.status_code == 200, start.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    record.state = state

    cancel = client.delete("/api/control/runs/bg_0", headers=_headers(alice))

  assert cancel.status_code == 200, cancel.text
  assert cancel.json()["state"] == "cancelled"
  assert processes[0].returncode == -15
  assert record.state == "killed"


def test_autonomous_waiting_run_accepts_operator_message(monkeypatch, tmp_path) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    start = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert start.status_code == 200, start.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    record.state = "waiting"

    response = client.post(
      "/api/control/runs/bg_0/messages",
      headers=_headers(alice),
      json={"message": "continue with read-only scope", "message_id": "op-waiting-1"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["delivery_status"] == "delivered"
    assert response.json()["run"]["state"] == "waiting"
    assert record.operator_inbox_path is not None
    assert "continue with read-only scope" in record.operator_inbox_path.read_text(encoding="utf-8")


def _start_ended_resumable_run(
  client: TestClient,
  app: Any,
  processes: list[Any],
  alice: dict[str, Any],
  *,
  internal_state: str,
  skill: str | None,
) -> None:
  body: dict[str, Any] = {"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"}
  if skill is not None:
    body = {"kind": "autonomous", "profile": "analyst", "mode": "skill", "skill": skill}
  start = client.post("/api/control/runs", headers=_headers(alice), json=body)
  assert start.status_code == 200, start.text
  record = app.state.subprocess_registry._tasks["bg_0"]
  record.state = internal_state
  record.exit_code = 1
  record.completed_at = time.time()
  processes[0].returncode = 1


def test_message_to_an_interrupted_resumable_run_continues_it_with_the_message(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    _start_ended_resumable_run(
      client, app, processes, alice, internal_state="interrupted", skill="resumable-skill"
    )

    response = client.post(
      "/api/control/runs/bg_0/messages",
      headers=_headers(alice),
      json={"message": "pick this up from the cache", "message_id": "revive-1"},
    )

  assert response.status_code == 200, response.text
  assert response.json()["delivery_status"] == "delivered"
  assert response.json()["message_id"] == "revive-1"
  assert response.json()["run"]["resumed_from"] == "bg_0"
  resumed_record = app.state.subprocess_registry._tasks["bg_1"]
  assert resumed_record.context is not None
  assert "pick this up from the cache" in resumed_record.context


def test_message_to_a_parked_run_on_a_busy_approval_ledger_is_the_named_retryable_refusal(
  monkeypatch,
  tmp_path,
) -> None:
  from agent_gateway import approval_store

  processes, _envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)
  message = {"message": "pick this up from the cache", "message_id": "busy-1"}

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    _start_ended_resumable_run(
      client, app, processes, alice, internal_state="interrupted", skill="resumable-skill"
    )

    # Reviving the run reads its owner's approval settings from the ledger.
    monkeypatch.setattr(approval_store, "_CUSTODY_WAIT_SECONDS", 0.05)
    ledger_dir = app.state.gateway_approval_store.path.parent
    holder = os.open(ledger_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
      fcntl.flock(holder, fcntl.LOCK_EX)
      busy = client.post("/api/control/runs/bg_0/messages", headers=_headers(alice), json=message)
    finally:
      os.close(holder)

    assert busy.status_code == 503, busy.text
    assert busy.json() == {
      "error": "approval_ledger_unavailable",
      "detail": "Approval store unavailable",
      "retryable": True,
    }
    assert sorted(app.state.subprocess_registry._tasks) == ["bg_0"]

    released = client.post("/api/control/runs/bg_0/messages", headers=_headers(alice), json=message)

  assert released.status_code == 200, released.text
  assert released.json()["run"]["resumed_from"] == "bg_0"


def test_message_to_a_settled_run_stays_terminal(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    _start_ended_resumable_run(
      client, app, processes, alice, internal_state="finished", skill=None
    )

    response = client.post(
      "/api/control/runs/bg_0/messages",
      headers=_headers(alice),
      json={"message": "one more thing", "message_id": "late-1"},
    )

  assert response.status_code == 409, response.text
  assert "not resumable" in response.json()["detail"]
  assert "bg_1" not in app.state.subprocess_registry._tasks


def test_autonomous_dispatch_records_in_flight_count_without_refusing(monkeypatch, tmp_path) -> None:
  _install_fake_spawn(monkeypatch)
  monkeypatch.setenv("AGENT_GATEWAY_AUTONOMOUS_MAX_RUNNING", "1")
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    first = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert first.status_code == 200, first.text

    second = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize again"},
    )
    assert second.status_code == 200, second.text
    registry = app.state.subprocess_registry
    assert registry._tasks["bg_0"].autonomous_in_flight_at_start == 1
    assert registry._tasks["bg_1"].autonomous_in_flight_at_start == 2
    assert registry._manifest_payload(registry._tasks["bg_1"])[
      "autonomous_in_flight_at_start"
    ] == 2


def test_autonomous_resume_while_origin_holds_a_slot_is_not_refused(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  monkeypatch.setenv("AGENT_GATEWAY_AUTONOMOUS_MAX_RUNNING", "1")
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice", email="alice@example.com")
    started = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
      },
    )
    assert started.status_code == 200, started.text
    original = app.state.subprocess_registry._tasks["bg_0"]
    original.state = "interrupted"
    original.completed_at = time.time()
    processes[0].returncode = 1

    resumed = client.post(
      "/api/control/runs/bg_0/resume",
      headers=_headers(alice),
      json={},
    )

  assert resumed.status_code == 200, resumed.text
  assert resumed.json()["resumed_from"] == "bg_0"


def test_autonomous_run_reads_logs_and_cancel_are_channel_scoped(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    tui = _control_session(client, "alice", channel="tui")
    excel = _control_session(client, "alice", channel="excel")

    start = client.post(
      "/api/control/runs",
      headers=_headers(tui),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert start.status_code == 200, start.text
    run_id = start.json()["run_id"]
    record = app.state.subprocess_registry._tasks[run_id]
    record.log_path.write_text("scoped log\n", encoding="utf-8")

    wrong_list = client.get("/api/control/runs?kind=autonomous", headers=_headers(excel))
    assert wrong_list.status_code == 200
    assert wrong_list.json()["runs"] == []

    wrong_status = client.get(f"/api/control/runs/{run_id}", headers=_headers(excel))
    assert wrong_status.status_code == 404

    wrong_logs = client.get(f"/api/control/runs/{run_id}/logs", headers=_headers(excel))
    assert wrong_logs.status_code == 404

    wrong_cancel = client.delete(f"/api/control/runs/{run_id}", headers=_headers(excel))
    assert wrong_cancel.status_code == 404
    assert processes[0].returncode is None

    chat_session = app.state.auth.session_store.create_session(
      api_key_hash="test-hash",
      user_id="alice",
      user_email="alice@example.com",
      kind="chat",
    )
    chat_session.channel = "tui"
    chat_headers = {"Authorization": f"Bearer {app.state.auth.issue_token(chat_session)}"}

    chat_list = client.get("/api/control/runs", headers=chat_headers)
    assert chat_list.status_code == 401

    chat_status = client.get(f"/api/control/runs/{run_id}", headers=chat_headers)
    assert chat_status.status_code == 401

    chat_logs = client.get(f"/api/control/runs/{run_id}/logs", headers=chat_headers)
    assert chat_logs.status_code == 401

    chat_cancel = client.delete(f"/api/control/runs/{run_id}", headers=chat_headers)
    assert chat_cancel.status_code == 401
    assert processes[0].returncode is None

    right_list = client.get("/api/control/runs?kind=autonomous", headers=_headers(tui))
    assert right_list.status_code == 200
    assert [run["run_id"] for run in right_list.json()["runs"]] == [run_id]

    right_status = client.get(f"/api/control/runs/{run_id}", headers=_headers(tui))
    assert right_status.status_code == 200
    assert right_status.json()["run_id"] == run_id

    right_logs = client.get(f"/api/control/runs/{run_id}/logs", headers=_headers(tui))
    assert right_logs.status_code == 200
    assert right_logs.json()["log_lines"] == ["scoped log"]

    right_cancel = client.delete(f"/api/control/runs/{run_id}", headers=_headers(tui))
    assert right_cancel.status_code == 200
    assert right_cancel.json()["state"] == "cancelled"


def test_gateway_shutdown_terminates_inflight_autonomous_process(monkeypatch, tmp_path) -> None:
  processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "task", "task": "summarize"},
    )
    assert response.status_code == 200, response.text
    assert processes[0].returncode is None

  assert processes[0].returncode == -15




def test_autonomous_dispatch_once_mode_rejects_task_skill_ticker_and_context(monkeypatch, tmp_path) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    for field, value in (
      ("skill", "earnings-review"),
      ("task", "summarize"),
      ("pack", "daily-risk-pack"),
      ("ticker", "AAPL"),
      ("context", "extra background"),
    ):
      response = client.post(
        "/api/control/runs",
        headers=_headers(alice),
        json={
          "kind": "autonomous",
          "profile": "analyst",
          "mode": "once",
          field: value,
        },
      )

      assert response.status_code == 422, response.text
      assert "mode='once' does not accept skill, task, pack, ticker, or context" in response.text

  assert app.state.subprocess_registry._tasks == {}
  assert processes == []
  assert envs == []


@pytest.mark.parametrize(
  "field,value",
  [
    ("model_version_ref", True),
    ("model_version_ref", {"model_id": ""}),
    ("model_version_ref", {"model_id": "m", "version": 0}),
    ("model_version_ref", {"model_id": "m", "version": 1, "extra": 1}),
    ("model_version_ref", {"model_id": "m", "version": "7"}),
    ("model_version_ref", {"model_id": "m", "version": True}),
    ("forecast_assumption_set_ref", {"junk": 1}),
    ("scenario_set_ref", "scn_" + "0" * 32),
    ("critical_factors_ref", []),
    ("critical_factors_ref", {"artifact_id": "cf", "content_sha256": "short"}),
    ("source_bundle_id", ""),
    ("source_bundle_id", 7),
  ],
)
def test_autonomous_dispatch_refuses_a_malformed_ref_with_a_typed_422(
  monkeypatch, tmp_path, field: str, value: object,
) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        field: value,
      },
    )

  assert response.status_code == 422, response.text
  assert field in json.dumps(response.json()["detail"])
  assert processes == []
  assert envs == []


def test_autonomous_dispatch_admits_well_formed_refs(monkeypatch, tmp_path) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  skills_dir = tmp_path / "skills"
  _write_resumable_skill(skills_dir)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills_dir)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "resumable-skill",
        "model_version_ref": {"model_id": "model-1", "version": 7},
        "scenario_set_ref": {"set_id": "scn_" + "0" * 32, "content_sha256": "a" * 64},
        "source_bundle_id": "bundle-1",
      },
    )

  assert response.status_code == 200, response.text
  record = app.state.subprocess_registry._tasks["bg_0"]
  assert record.launch_facts == {
    "model_version_ref": {"model_id": "model-1", "version": 7},
    "scenario_set_ref": {
      "schema_version": "scenario-set-ref.v1",
      "set_id": "scn_" + "0" * 32,
      "content_sha256": "a" * 64,
    },
    "source_bundle_id": "bundle-1",
  }


def test_autonomous_dispatch_persists_typed_industry_and_artifact_ref(
  monkeypatch,
  tmp_path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "summarize-artifact",
        "industry": "  Enterprise Software  ",
        "artifact_ref": {
          "artifact_id": "art-doc-9",
          "content_sha256": "f" * 64,
        },
      },
    )

  assert response.status_code == 200, response.text
  record = app.state.subprocess_registry._tasks["bg_0"]
  assert record.launch_facts == {
    "industry": "Enterprise Software",
    "artifact_ref": {
      "schema_version": "artifact-ref.v1",
      "artifact_id": "art-doc-9",
      "content_sha256": "f" * 64,
    },
  }
  facts = LaunchFacts.from_record(record)
  assert facts.supplied()["industry"] == "Enterprise Software"
  assert facts.supplied()["artifact"] == facts.artifact_ref


def test_autonomous_dispatch_task_and_skill_modes_are_mutually_exclusive(monkeypatch, tmp_path) -> None:
  processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  cases = (
    (
      {"mode": "task", "task": "summarize", "skill": "earnings-review"},
      "mode='task' does not accept skill",
    ),
    ({"mode": "task"}, "mode='task' requires task"),
    ({"mode": "task", "task": "   "}, "mode='task' requires task"),
    (
      {"mode": "skill", "skill": "earnings-review", "task": "summarize"},
      "mode='skill' does not accept task",
    ),
    ({"mode": "skill"}, "mode='skill' requires skill"),
  )

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    for overrides, expected_detail in cases:
      response = client.post(
        "/api/control/runs",
        headers=_headers(alice),
        json={"kind": "autonomous", "profile": "analyst", **overrides},
      )

      assert response.status_code == 422, response.text
      assert expected_detail in response.text

  assert app.state.subprocess_registry._tasks == {}
  assert processes == []
  assert envs == []


def test_autonomous_dispatch_once_mode_accepts_the_mcp_serializer_explicit_nulls(monkeypatch, tmp_path) -> None:
  _processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "once",
        "skill": None,
        "context": None,
        "ticker": None,
        "channel": None,
      },
    )

    assert response.status_code == 200, response.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    assert record.cmd == [
      sys.executable,
      "-m",
      "agent.autonomous",
      "--profile",
      "analyst",
    ]


def test_autonomous_dispatch_skill_mode_keeps_ticker_and_context(monkeypatch, tmp_path) -> None:
  _processes, _envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    alice = _control_session(client, "alice")

    response = client.post(
      "/api/control/runs",
      headers=_headers(alice),
      json={
        "kind": "autonomous",
        "profile": "analyst",
        "mode": "skill",
        "skill": "earnings-review",
        "ticker": "AAPL",
        "context": "focus on guidance",
      },
    )

    assert response.status_code == 200, response.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    assert "--skill" in record.cmd
    assert "--task" not in record.cmd


def test_agent_run_schedule_dispatch_rejects_the_opposite_mode_field() -> None:
  from pydantic import ValidationError

  from agent_gateway.control_plane.schedules import AgentRunScheduleDispatch

  assert AgentRunScheduleDispatch(
    kind="autonomous",
    profile="analyst",
    mode="task",
    task="summarize",
  ).task == "summarize"
  assert AgentRunScheduleDispatch(
    kind="autonomous",
    profile="analyst",
    mode="skill",
    skill="earnings-review",
    ticker="AAPL",
  ).skill == "earnings-review"

  with pytest.raises(ValidationError, match="task-mode schedule dispatch does not accept skill"):
    AgentRunScheduleDispatch(
      kind="autonomous",
      profile="analyst",
      mode="task",
      task="summarize",
      skill="earnings-review",
    )
  with pytest.raises(ValidationError, match="skill-mode schedule dispatch does not accept task"):
    AgentRunScheduleDispatch(
      kind="autonomous",
      profile="analyst",
      mode="skill",
      skill="earnings-review",
      task="summarize",
    )


def test_control_dispatch_carries_pack_workload_to_the_child_argv(
  monkeypatch,
  tmp_path,
) -> None:
  """A scheduled pack workload survives the whole carrier chain.

  `AutonomousRunner.start` and `build_autonomous_cmd` have always accepted
  `mode="pack"`; the HTTP request model and the route dropped it, so the only
  way to run a pack was to hand-compose `python -m agent.autonomous --pack`
  outside the gateway. This pins the dispatch path as the single lane.
  """

  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    session = _control_session(client, "alice")
    started = client.post(
      "/api/control/runs",
      headers=_headers(session),
      json={
        "kind": "autonomous",
        "profile": "advisor",
        "mode": "pack",
        "pack": "daily-risk-pack",
      },
    )

    assert started.status_code == 200, started.text
    record = app.state.subprocess_registry._tasks[started.json()["task_id"]]
    assert record.pack == "daily-risk-pack"
    assert record.cmd[1:] == [
      "-m",
      "agent.autonomous",
      "--profile",
      "advisor",
      "--pack",
      "daily-risk-pack",
    ]


def test_control_dispatch_carries_deliver_false_to_the_child(monkeypatch, tmp_path) -> None:
  """A no-deliver dispatch reaches the child as --no-deliver, never as a delivering run.

  PM E2E campaign children dispatch through this route; dropping the field
  defaulted the registry to deliver=True and the child sent external output.
  """
  processes, envs = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  body = {
    "kind": "autonomous",
    "profile": "analyst",
    "mode": "skill",
    "skill": "earnings-review",
    "ticker": "AAPL",
  }

  with TestClient(app) as client:
    session = _control_session(client, "alice")
    rejected = client.post(
      "/api/control/runs",
      headers=_headers(session),
      json={**body, "deliver": "false"},
    )
    assert rejected.status_code == 422, rejected.text
    assert processes == []

    suppressed = client.post(
      "/api/control/runs",
      headers=_headers(session),
      json={**body, "deliver": False},
    )
    delivering = client.post(
      "/api/control/runs",
      headers=_headers(session),
      json=body,
    )

    assert suppressed.status_code == 200, suppressed.text
    assert delivering.status_code == 200, delivering.text
    suppressed_record = app.state.subprocess_registry._tasks[suppressed.json()["task_id"]]
    delivering_record = app.state.subprocess_registry._tasks[delivering.json()["task_id"]]
    assert suppressed_record.deliver is False
    assert "--no-deliver" in suppressed.json()["cmd"]
    assert delivering_record.deliver is True
    assert "--no-deliver" not in delivering.json()["cmd"]
    workloads = [
      verify_autonomous_launch_envelope(
        HMAC_KEY,
        Path(env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV]).read_text(encoding="utf-8"),
      ).workload
      for env in envs
    ]
    assert [workload.deliver for workload in workloads] == [False, True]


def test_control_dispatch_keeps_pack_mode_exclusive(monkeypatch, tmp_path) -> None:
  app = _make_app(monkeypatch, tmp_path)

  with TestClient(app) as client:
    session = _control_session(client, "alice")
    missing_pack = client.post(
      "/api/control/runs",
      headers=_headers(session),
      json={"kind": "autonomous", "profile": "advisor", "mode": "pack"},
    )
    with_skill = client.post(
      "/api/control/runs",
      headers=_headers(session),
      json={
        "kind": "autonomous",
        "profile": "advisor",
        "mode": "pack",
        "pack": "daily-risk-pack",
        "skill": "risk-review",
      },
    )
    pack_on_once = client.post(
      "/api/control/runs",
      headers=_headers(session),
      json={
        "kind": "autonomous",
        "profile": "advisor",
        "mode": "once",
        "pack": "daily-risk-pack",
      },
    )

  assert missing_pack.status_code == 422, missing_pack.text
  assert "mode='pack' requires pack" in missing_pack.text
  assert with_skill.status_code == 422, with_skill.text
  assert pack_on_once.status_code == 422, pack_on_once.text


@pytest.mark.parametrize("state", ["running", "interrupted"])
@pytest.mark.parametrize("door", ["resume", "messages"])
def test_job_bound_run_http_continuation_requires_job(monkeypatch, tmp_path, state, door):
  processes, _ = _install_fake_spawn(monkeypatch)
  skills = tmp_path / "skills"
  _write_resumable_skill(skills)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills)
  with TestClient(app) as client:
    alice = _control_session(client, "alice")
    started = client.post("/api/control/runs", headers=_headers(alice),
      json={"kind": "autonomous", "profile": "analyst", "mode": "skill",
        "skill": "resumable-skill"})
    assert started.status_code == 200, started.text
    record = app.state.subprocess_registry._tasks["bg_0"]
    record.job_id = "job_" + "1" * 32
    record.state = state
    if state == "interrupted":
      record.completed_at = time.time()
      processes[0].returncode = 1
    response = client.post(f"/api/control/runs/bg_0/{door}", headers=_headers(alice),
      json={} if door == "resume" else {"message": "continue", "message_id": "direct-1"})
    assert response.status_code == 409, response.text
    verb = "steer" if state == "running" else "resume"
    assert f"hank job {verb} {record.job_id}" in response.json()["detail"]
    assert len(processes) == 1
    assert record.resumed_as == []
