from __future__ import annotations

from pathlib import Path

from agent_gateway.autonomous_launch_envelope import AutonomousControlAuthority
from agent_gateway.autonomous_runner import AutonomousRegistry, AutonomousTask
from model_authority.bind import CapabilityBind
from agent_gateway.skill_limits import SkillExecutionLimits
from agent_gateway.control_plane.runs_helpers import (
  _autonomous_result_refs,
  _autonomous_run_from_task,
  _autonomous_terminal_receipt,
)

from .manifest_helpers import write_v6_manifest


def _run_record(
  tmp_path: Path,
  *,
  state: str,
  completed_at: float | None,
  exit_code: int | None,
  error: str | None,
  terminal_reason: str | None = None,
  control_run_id: str = "bg_1",
  events: list[dict] | None = None,
) -> AutonomousTask:
  manifest = write_v6_manifest(
    tmp_path / "autonomous",
    "bg_1",
  )
  return AutonomousTask(
    task_id="bg_1",
    control_run_id=control_run_id,
    session_id="bg_1",
    channel_id=manifest["channel_id"],
    user_id="user-1",
    user_email="user@example.com",
    role="owner",
    profile="analyst",
    mode="skill",
    task=None,
    skill="thesis-review",
    pack=None,
    deliver=True,
    context=None,
    ticker="FOO",
    channel="cli",
    dev_mode=False,
    dispatch_scope=None,
    cmd=list(manifest["cmd"]),
    log_path=Path(manifest["log_path"]),
    operator_inbox_path=Path(manifest["operator_inbox_path"]),
    approval_decisions_path=None,
    control_authority=AutonomousControlAuthority.from_receipt(
      manifest["control_authority"]
    ),
    owner_lease_path=Path(manifest["owner_lease_path"]),
    owner_lease_device=manifest["owner_lease_device"],
    owner_lease_inode=manifest["owner_lease_inode"],
    started_at=1784980000,
    skill_resume_allowed=False,
    admitted_skill_execution_limits=SkillExecutionLimits(),
    state=state,
    completed_at=completed_at,
    exit_code=exit_code,
    error=error,
    terminal_reason=terminal_reason,
    event_lines=list(events or []),
    owner_user_id="user-1",
    raw_user_id="raw-user-1",
    user_slug="user-1",
    risk_user_id=1,
    user_aliases=["user-1"],
    identity_status="resolved",
    capability_bind=CapabilityBind.model_validate(
      manifest["capability_bind"]
    ),
  )


def test_terminal_receipt_is_exact_and_carries_stable_result_references(
  tmp_path: Path,
) -> None:
  events = [
    {
      "type": "skill_result_captured",
      "skill_run_id": "skill/run 1",
      "artifact_refs": ["artifact://one", "artifact://one", "", 7],
      "proposal_ids": ["proposal-1", "proposal-1"],
      "output_memory_file": "skills/review/output.md",
    },
    {
      "type": "skill_result_captured",
      "skill_run_id": "skill/run 1",
      "artifact_refs": ["artifact://two"],
      "output_memory_file": "skills/review/output.md",
    },
  ]
  record = _run_record(
    tmp_path,
    state="completed",
    completed_at=1784980800,
    exit_code=0,
    error=None,
    control_run_id="bg/receipt 1",
  )

  receipt = _autonomous_terminal_receipt(
    record,
    state="completed",
    events=events,
  )

  assert receipt is not None
  assert receipt.model_dump() == {
    "run_id": "bg/receipt 1",
    "disposition": "completed",
    "exit_code": 0,
    "error": None,
    "failure_cause": None,
    "terminal_reason": None,
    "completed_at": "2026-07-25T12:00:00Z",
    "log_ref": "/control/runs/bg%2Freceipt%201/logs",
    "result_refs": [
      {
        "kind": "skill_run",
        "ref": "skill/run 1",
        "skill_run_id": "skill/run 1",
      },
      {
        "kind": "artifact",
        "ref": "artifact://one",
        "skill_run_id": "skill/run 1",
      },
      {
        "kind": "proposal",
        "ref": "proposal-1",
        "skill_run_id": "skill/run 1",
      },
      {
        "kind": "output_memory",
        "ref": "skills/review/output.md",
        "skill_run_id": "skill/run 1",
      },
      {
        "kind": "artifact",
        "ref": "artifact://two",
        "skill_run_id": "skill/run 1",
      },
    ],
  }


def test_terminal_receipt_is_absent_until_record_is_settled(
  tmp_path: Path,
) -> None:
  record = _run_record(
    tmp_path,
    state="running",
    completed_at=None,
    exit_code=None,
    error=None,
  )

  assert _autonomous_terminal_receipt(
    record,
    state="running",
    events=[],
  ) is None
  assert _autonomous_terminal_receipt(
    record,
    state="completed",
    events=[],
  ) is None


def test_terminal_receipt_carries_typed_writer_lease_reason(
  tmp_path: Path,
) -> None:
  record = _run_record(
    tmp_path,
    state="interrupted",
    completed_at=1784980800,
    exit_code=0,
    error=None,
    terminal_reason="writer_lease_already_held",
  )

  receipt = _autonomous_terminal_receipt(
    record,
    state="interrupted",
    events=[],
  )

  assert receipt is not None
  assert receipt.disposition == "interrupted"
  assert receipt.terminal_reason == "writer_lease_already_held"


def test_run_projection_exposes_exact_failed_receipt_and_nonterminal_none(
  tmp_path: Path,
) -> None:
  failed_record = _run_record(
      tmp_path,
      state="failed",
      completed_at=1784980800,
      exit_code=75,
      error="provider unavailable",
      events=[
        {
          "type": "skill_result_captured",
          "skill_run_id": "skill-run-failed",
          "artifact_refs": ["artifact://partial"],
          "output_memory_file": None,
        }
      ],
  )
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=tmp_path / "autonomous")
  registry._tasks[failed_record.task_id] = failed_record
  failed = _autonomous_run_from_task(failed_record, registry=registry, pending_approval_refs=[])

  assert failed.exit_code == 75
  assert failed.error == "provider unavailable"
  assert failed.terminal_receipt is not None
  assert failed.terminal_receipt.model_dump() == {
    "run_id": "bg_1",
    "disposition": "failed",
    "exit_code": 75,
    "error": "provider unavailable",
    "failure_cause": None,
    "terminal_reason": None,
    "completed_at": "2026-07-25T12:00:00Z",
    "log_ref": "/control/runs/bg_1/logs",
    "result_refs": [
      {
        "kind": "skill_run",
        "ref": "skill-run-failed",
        "skill_run_id": "skill-run-failed",
      },
      {
        "kind": "artifact",
        "ref": "artifact://partial",
        "skill_run_id": "skill-run-failed",
      },
    ],
  }

  running_record = _run_record(
      tmp_path,
      state="running",
      completed_at=None,
      exit_code=None,
      error=None,
  )
  registry._tasks[running_record.task_id] = running_record
  running = _autonomous_run_from_task(running_record, registry=registry, pending_approval_refs=[])
  assert running.terminal_receipt is None
  assert running.exit_code is None
  assert running.error is None


def test_failed_terminal_receipt_retains_typed_fms_failure_cause(
  tmp_path: Path,
) -> None:
  record = _run_record(
    tmp_path,
    state="failed",
    completed_at=1784980800,
    exit_code=1,
    error="artifact_id: needs the id of the comparative-analysis artifact",
    events=[
      {
        "type": "skill_result_captured",
        "skill_run_id": "39ff5cd3aadd3afb57cf2cebe2c7f4d8",
        "fms_results": [
          {
            "tool_name": "fms_comps_note",
            "status": "error",
            "error_type": "prerequisite_missing",
            "invariant": "comparative_analysis_artifact_required",
            "message": "artifact_id: needs the id of the comparative-analysis artifact",
            "next_call": {
              "tool": "list_skill_artifacts",
              "args": {"ticker": "CRM"},
            },
          }
        ],
      }
    ],
  )
  receipt = _autonomous_terminal_receipt(record, state="failed", events=record.event_lines or [])
  assert receipt is not None
  assert receipt.failure_cause is not None
  assert receipt.failure_cause.model_dump() == {
    "tool_name": "fms_comps_note",
    "code": "prerequisite_missing",
    "invariant": "comparative_analysis_artifact_required",
    "message": "artifact_id: needs the id of the comparative-analysis artifact",
    "next_call": {
      "tool": "list_skill_artifacts",
      "args": {"ticker": "CRM"},
    },
  }


def test_task_mode_incompatible_context_refusal_names_context_field() -> None:
  import pytest
  from agent_gateway.autonomous_launch_envelope import AutonomousLaunchWorkload

  with pytest.raises(ValueError) as exc_info:
    AutonomousLaunchWorkload(
      profile="analyst",
      mode="task",
      task="Run analysis",
      skill=None,
      pack=None,
      context='{"mode":"dev"}',
      ticker=None,
      research_file_id=None,
      dev_mode=False,
      deliver=False,
    )
  message = str(exc_info.value)
  assert "autonomous launch workload fields are incompatible with its mode" in message
  assert "mode='task'" in message
  assert "context" in message


def test_emit_approval_decided_never_precedes_vote_commit_timestamp() -> None:
  from datetime import UTC, datetime
  from agent_gateway.tool_dispatcher_audit import emit_approval_decided

  class _EventLog:
    def __init__(self) -> None:
      self.events: list[dict[str, object]] = []

    def append(self, event: dict[str, object]) -> None:
      self.events.append(event)

  log = _EventLog()
  vote_time = datetime(2026, 11, 4, 16, 58, 20, tzinfo=UTC)
  # Skewed local clock 5s earlier than vote_decided_at -> clamped to vote_time.
  emitted_skewed = emit_approval_decided(
    log,
    "call-1",
    "code_execute",
    outcome="approved",
    decision_source="durable_approved_binding",
    allow_tool_type_applied=False,
    approval_id="appr-1",
    vote_decided_at=vote_time,
    time_fn=lambda: vote_time.timestamp() - 5.0,
  )
  assert emitted_skewed is not None
  assert emitted_skewed["ts"] == vote_time.timestamp()

  # Normal continuation 15s after vote_decided_at -> preserves later delivery time (>= vote_time).
  emitted_later = emit_approval_decided(
    log,
    "call-2",
    "code_execute",
    outcome="approved",
    decision_source="durable_approved_binding",
    allow_tool_type_applied=False,
    approval_id="appr-2",
    vote_decided_at=vote_time,
    time_fn=lambda: vote_time.timestamp() + 15.0,
  )
  assert emitted_later is not None
  assert emitted_later["ts"] == vote_time.timestamp() + 15.0
  assert emitted_later["ts"] >= vote_time.timestamp()


def test_tool_dispatcher_emit_approval_decided_wires_request_vote_decided_at(
  monkeypatch,
) -> None:
  from dataclasses import replace
  from datetime import UTC, datetime
  from agent_gateway import tool_dispatcher as td_mod
  from agent_gateway.approval_policy import RunContext, build_approval_request
  from agent_gateway.event_log import EventLog
  from agent_gateway.mcp_client import McpClientManager
  from agent_gateway.registry_scope import NoRegistryScope
  from agent_gateway.tool_dispatcher import ToolDispatcher
  from gateway_test_support.autonomous_launch_test_support import _bind

  vote_time = datetime(2026, 11, 4, 17, 0, 10, tzinfo=UTC)
  run_ctx = RunContext(
    user_id="42", request_id="run-1", session_id="bg_1", registry_scope=NoRegistryScope(),
  )
  req = replace(
    build_approval_request(
      tool_call_id="call-disp",
      tool_name="code_execute",
      tool_class="irreversible",
      tool_args_redacted={},
      args_hash="h",
      state="approved",
      run_context=run_ctx,
    ),
    decided_at=vote_time,
  )
  events = EventLog()
  dispatcher = ToolDispatcher(
    capability_bind=_bind(),
    mcp_client=McpClientManager(config_path=None),
    event_log=events,
    role="owner",
    run_context=run_ctx,
  )
  monkeypatch.setattr(td_mod.time, "time", lambda: vote_time.timestamp() - 3.0)
  emitted = dispatcher._emit_approval_decided(
    "call-disp",
    "code_execute",
    outcome="approved",
    decision_source="durable_approved_binding",
    allow_tool_type_applied=False,
    request=req,
  )
  assert emitted is not None
  assert emitted["ts"] == vote_time.timestamp()



def test_result_references_ignore_uncaptured_and_malformed_values() -> None:
  assert _autonomous_result_refs(
    [
      {"type": "skill_run_started", "skill_run_id": "not-a-result"},
      {
        "type": "skill_result_captured",
        "skill_run_id": "",
        "artifact_refs": "not-a-list",
        "output_memory_file": None,
      },
    ]
  ) == []
