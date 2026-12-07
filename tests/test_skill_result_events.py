# ruff: noqa: E402

from __future__ import annotations

import sys
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_workflow_contracts import (
  AgentOperationRef,
  AttemptRef,
  ExecutionSettlement,
  OrdinaryDelegationTaskRef,
  OutcomeRequirement,
  ResultRequirement,
  TaskResultProvenance,
  sha256_digest,
)
from agent_gateway.skill_result_events import (
  build_skill_result_captured_event,
  extract_last_failed_door_answer,
)
from agent_gateway.sub_agent_result_contract import (
  FinalNarrativeArtifactReference,
  build_task_result,
)


def _report_result() -> dict[str, Any]:
  return _task_result(
    execution=ExecutionSettlement(status="succeeded"),
    include_narrative=True,
  )


def _task_result(
  *,
  execution: ExecutionSettlement,
  include_narrative: bool,
) -> dict[str, Any]:
  requirement = ResultRequirement(
    mode="narrative",
    terminal_narrative="required",
    outcome=OutcomeRequirement(required=False, source="none"),
  )
  operation = AgentOperationRef(
    namespace="research",
    name="test-skill",
    version="1.0",
    digest=sha256_digest({"operation": "research.test-skill/1.0"}),
  )
  digest = sha256_digest({"fixture": "skill-result"})
  result = build_task_result(
    logical_task=OrdinaryDelegationTaskRef(
      delegation_id="skill-run-1",
      operation=operation,
    ),
    attempt=AttemptRef(
      attempt_number=1,
      attempt_id="skill-attempt-1",
      physical_task_id="skill-child-1",
    ),
    requirement=requirement,
    provenance=TaskResultProvenance(
      admitted_task_digest=digest,
      model_bind_digest=digest,
      capability_binding_digest=digest,
      tool_grant_digest=digest,
    ),
    execution=execution,
    outcome=None,
    terminal_narrative=(
      FinalNarrativeArtifactReference(
        artifact_id=f"sha256:{hashlib.sha256(b'done').hexdigest()}",
        artifact_ref="final-narrative://skill-child-1",
        content_sha256=hashlib.sha256(b"done").hexdigest(),
        content_chars=4,
        content_bytes=4,
        terminal_event_seq=1,
      )
      if include_narrative
      else None
    ),
    projection=None,
  )
  return result.model_dump(mode="json")


def _captured_event(
  result: dict[str, Any],
  error: dict[str, Any] | None = None,
) -> dict[str, Any]:
  event = build_skill_result_captured_event(
    skill_run_id="skill-run-1",
    skill="test-skill",
    ticker=None,
    scope="portfolio",
    portfolio_id=None,
    entries=[],
    result=result,
    error=error,
  )
  assert event is not None
  return event


def test_skill_result_event_accepts_only_validated_report_as_success() -> None:
  event = _captured_event(_report_result())

  assert event["exit_code"] == 0
  assert event["outcome"] == "success"
  assert event["status"] == "not_assessed"
  assert event["error"] is None
  assert event["approval_outcome"] is None
  assert event["approval_id"] is None
  assert event["approval_tool_name"] is None


def test_skill_result_event_uses_canonical_execution_settlement_for_failure() -> None:
  event = _captured_event(_task_result(
    execution=ExecutionSettlement(
      status="interrupted",
      terminal_reason="timeout: provider timed out",
    ),
    include_narrative=False,
  ))

  assert event["exit_code"] == 1
  assert event["outcome"] == "error"
  assert event["status"] == "interrupted"
  assert event["error"] == "Sub-agent ended with timeout: provider timed out"


def test_skill_result_event_rejects_success_claim_from_error() -> None:
  event = _captured_event(
    _report_result(),
    {
      "code": "provider_failed",
      "message": "provider failed",
      "child_outcome": "success",
    },
  )

  assert event["exit_code"] == 1
  assert event["outcome"] == "error"
  assert event["status"] == "error"
  assert event["error"] == "provider failed"


def test_skill_result_event_treats_recoverable_fms_error_as_failure() -> None:
  event = build_skill_result_captured_event(
    skill_run_id="skill-run-fms-error",
    skill="test-skill",
    ticker=None,
    scope="portfolio",
    portfolio_id=None,
    entries=[{
      "type": "tool_call_complete",
      "tool_name": "fms_persist_test_artifact",
      "result": {
        "status": "error",
        "subcommand": "persist_test_artifact",
        "mutation_mode": "model_writer",
        "error": {
          "type": "INVALID_JUDGMENT",
          "message": "active research file is required",
          "recoverable": True,
        },
      },
    }],
    result=_report_result(),
    error=None,
  )
  assert event is not None

  assert event["exit_code"] == 1
  assert event["outcome"] == "error"
  assert event["status"] == "blocked"
  assert event["fms_results"][0]["status"] == "error"
  assert event["error"] == "active research file is required"


def _gate_door(**fields: Any) -> dict[str, Any]:
  return {
    "type": "tool_call_complete",
    "tool_name": "fms_persist_scenario_set",
    "result": {
      "status": "staged",
      "subcommand": "persist_scenario_set",
      "mutation_mode": "model_writer",
      **fields,
    },
  }


def test_skill_result_event_reports_the_door_gate_code() -> None:
  event = _event_for_entries([_gate_door(gate_code="INSUFFICIENT_DATA")])

  assert event["gate_code"] == "INSUFFICIENT_DATA"


def test_skill_result_event_does_not_read_a_gate_from_the_verdict_echo() -> None:
  event = _event_for_entries([
    _gate_door(verdict_echo={"verdict": "SCENARIOS_BUILT"}),
  ])

  assert event["gate_code"] is None
  assert event["verdict_echo"] == {"verdict": "SCENARIOS_BUILT"}


def test_skill_result_event_fails_at_the_owner_on_an_unknown_gate_code() -> None:
  with pytest.raises(RuntimeError, match="gate_code must be one of"):
    _event_for_entries([_gate_door(gate_code="SCENARIOS_BUILT")])


_REFUSED_CONTEXT_DOOR = {
  "type": "tool_call_complete",
  "tool_name": "get_scenario_set_context",
  "result": {
    "status": "error",
    "error": "research_file_id must be a positive integer",
    "validation_error": True,
  },
}
_ACCEPTED_TERMINAL_DOOR = {
  "type": "tool_call_complete",
  "tool_name": "fms_persist_scenario_set",
  "result": {
    "status": "staged",
    "subcommand": "persist_scenario_set",
    "mutation_mode": "model_writer",
  },
}


def _event_for_entries(
  entries: list[dict[str, Any]],
  *,
  result: dict[str, Any] | None = None,
  canonical_result_evidence_authoritative: bool = False,
) -> dict[str, Any]:
  event = build_skill_result_captured_event(
    skill_run_id="skill-run-doors",
    skill="test-skill",
    ticker=None,
    scope="portfolio",
    portfolio_id=None,
    entries=entries,
    result=result if result is not None else _report_result(),
    error=None,
    canonical_result_evidence_authoritative=canonical_result_evidence_authoritative,
  )
  assert event is not None
  return event


def test_skill_result_event_refused_context_door_is_not_success() -> None:
  event = _event_for_entries([_REFUSED_CONTEXT_DOOR])

  assert event["exit_code"] == 1
  assert event["outcome"] == "error"
  assert event["status"] == "blocked"
  assert event["error"] == "research_file_id must be a positive integer"
  assert event["last_failed_door_answer"]["tool_name"] == "get_scenario_set_context"


def test_skill_result_event_accepted_terminal_door_supersedes_refused_context_door() -> None:
  event = _event_for_entries([_REFUSED_CONTEXT_DOOR, _ACCEPTED_TERMINAL_DOOR])

  assert event["exit_code"] == 0
  assert event["outcome"] == "success"
  assert event["status"] == "not_assessed"
  assert event["error"] is None


def test_skill_result_event_refused_context_door_after_accepted_terminal_door_is_not_success() -> None:
  event = _event_for_entries([_ACCEPTED_TERMINAL_DOOR, _REFUSED_CONTEXT_DOOR])

  assert event["exit_code"] == 1
  assert event["status"] == "blocked"


def test_skill_result_event_without_door_events_keeps_process_outcome() -> None:
  event = _event_for_entries([
    {"type": "tool_call_complete", "tool_name": "read_file", "result": {"status": "ok"}},
  ])

  assert event["exit_code"] == 0
  assert event["outcome"] == "success"
  assert event["error"] is None


def test_skill_result_event_authoritative_path_accepted_door_supersedes_refusal() -> None:
  # Durable settlement (canonical_result_evidence_authoritative=True) used to
  # drop the entry-derived terminal doors, so a refused context door that a
  # later accepted persist superseded still read blocked (audit P1 on
  # ace98b0426). The doors that answered decide, on every path.
  event = _event_for_entries(
    [_REFUSED_CONTEXT_DOOR, _ACCEPTED_TERMINAL_DOOR],
    canonical_result_evidence_authoritative=True,
  )

  assert event["exit_code"] == 0
  assert event["outcome"] == "success"
  assert event["error"] is None


_REFUSED_TERMINAL_DOOR = {
  "type": "tool_call_complete",
  "tool_name": "fms_persist_scenario_set",
  "result": {
    "status": "error",
    "subcommand": "persist_scenario_set",
    "mutation_mode": "model_writer",
    "error": {
      "type": "INVALID_JUDGMENT",
      "message": "judgment must be an object",
      "recoverable": True,
    },
  },
}
_STAGED_TERMINAL_DOOR = {
  "type": "tool_call_complete",
  "tool_name": "fms_persist_scenario_set",
  "result": {
    "status": "staged",
    "subcommand": "persist_scenario_set",
    "mutation_mode": "model_writer",
    "proposal_id": "proposal-1",
  },
}


def _cell(*door_completions: dict[str, Any]) -> dict[str, Any]:
  """A ``code_execute`` completion whose ledger kept these door completions."""

  return {
    "type": "tool_call_complete",
    "tool_name": "code_execute",
    "result": {
      "return_code": 0,
      "nested_calls": [
        {"operation": completion["tool_name"], "completion": completion}
        for completion in door_completions
      ],
    },
  }


def test_skill_result_event_door_accepted_in_a_cell_supersedes_a_direct_refusal() -> None:
  # MSCI work-up, 2026-11-19: the stage's door refused a direct call and then
  # accepted the call a code cell made. The capture read only the refusal, so
  # a staged proposal was recorded blocked and the stages behind it pruned.
  event = _event_for_entries([_REFUSED_TERMINAL_DOOR, _cell(_STAGED_TERMINAL_DOOR)])

  assert event["exit_code"] == 0
  assert event["outcome"] == "success"
  assert event["status"] == "not_assessed"
  assert event["error"] is None
  assert [item["status"] for item in event["fms_results"]] == ["error", "staged"]
  assert event["fms_results"][-1] == {
    **_STAGED_TERMINAL_DOOR["result"],
    "tool_name": "fms_persist_scenario_set",
  }
  assert event["proposal_ids"] == ["proposal-1"]
  assert event["last_failed_door_answer"] is None


def test_skill_result_event_direct_refusal_after_a_door_accepted_in_a_cell_decides() -> None:
  event = _event_for_entries([_cell(_STAGED_TERMINAL_DOOR), _REFUSED_TERMINAL_DOOR])

  assert event["exit_code"] == 1
  assert event["status"] == "blocked"
  assert event["error"] == "judgment must be an object"
  assert [item["status"] for item in event["fms_results"]] == ["staged", "error"]
  assert event["last_failed_door_answer"]["tool_name"] == "fms_persist_scenario_set"


def test_skill_result_event_reads_a_cell_s_doors_in_ledger_order_before_the_cell() -> None:
  event = _event_for_entries([
    _cell(_STAGED_TERMINAL_DOOR, _REFUSED_TERMINAL_DOOR),
    _REFUSED_CONTEXT_DOOR,
    _cell(_REFUSED_TERMINAL_DOOR, _STAGED_TERMINAL_DOOR),
  ])

  assert [item["status"] for item in event["fms_results"]] == [
    "staged", "error", "error", "staged",
  ]
  assert event["exit_code"] == 0
  assert event["last_failed_door_answer"]["tool_name"] == "get_scenario_set_context"


def test_skill_result_event_ignores_a_door_answer_inside_an_ordinary_tool_s_result() -> None:
  # A tool's result is its own data. Only the code cell's ledger is written by
  # the host, so a lookalike `nested_calls` from any other tool settles nothing.
  lookalike = {**_cell(_STAGED_TERMINAL_DOOR), "tool_name": "web_fetch"}

  event = _event_for_entries([_REFUSED_TERMINAL_DOOR, lookalike])

  assert event["exit_code"] == 1
  assert event["status"] == "blocked"
  assert [item["status"] for item in event["fms_results"]] == ["error"]
  assert event["proposal_ids"] == []
  assert event["last_failed_door_answer"]["tool_name"] == "fms_persist_scenario_set"


def test_skill_result_event_counts_compactions_from_single_pass_entries() -> None:
  event = build_skill_result_captured_event(
    skill_run_id="skill-run-1",
    skill="test-skill",
    ticker=None,
    scope="portfolio",
    portfolio_id=None,
    entries=iter([
      {"type": "compaction"},
      SimpleNamespace(event={"type": "compaction"}),
      {"type": "tool_call_complete"},
    ]),
    result=_report_result(),
    error=None,
  )
  assert event is not None

  assert event["compaction_count"] == 2


def test_skill_result_event_preserves_exact_lifecycle_identity() -> None:
  event = build_skill_result_captured_event(
    skill_run_id="skill-run-identity",
    skill="test-skill",
    ticker=None,
    scope="portfolio",
    portfolio_id="portfolio-1",
    entries=[{
      "type": "artifact_ready",
      "ticker": "PCTY",
      "artifact_path": "artifacts/PCTY/report.json",
    }],
    result=_report_result(),
    error=None,
  )
  assert event is not None

  assert {
    field_name: event[field_name]
    for field_name in (
      "skill_run_id",
      "skill",
      "scope",
      "ticker",
      "portfolio_id",
    )
  } == {
    "skill_run_id": "skill-run-identity",
    "skill": "test-skill",
    "scope": "portfolio",
    "ticker": None,
    "portfolio_id": "portfolio-1",
  }


def test_skill_result_event_deep_owns_nested_receipt_values() -> None:
  artifact_event = {
    "type": "artifact_ready",
    "artifact_path": "artifacts/report.json",
    "metadata": {"tags": ["original"]},
  }

  event = build_skill_result_captured_event(
    skill_run_id="skill-run-owned-receipt",
    skill="test-skill",
    ticker=None,
    scope="portfolio",
    portfolio_id="portfolio-1",
    entries=[artifact_event],
    result=_report_result(),
    error=None,
  )
  assert event is not None
  artifact_event["metadata"]["tags"].append("mutated")

  assert event["artifact_events"][0]["metadata"]["tags"] == ["original"]


def test_skill_result_event_rejects_non_json_nested_receipt_values() -> None:
  with pytest.raises(RuntimeError, match="contains non-JSON value object"):
    build_skill_result_captured_event(
      skill_run_id="skill-run-invalid-receipt",
      skill="test-skill",
      ticker=None,
      scope="portfolio",
      portfolio_id="portfolio-1",
      entries=[{
        "type": "artifact_ready",
        "artifact_path": "artifacts/report.json",
        "metadata": {"invalid": object()},
      }],
      result=_report_result(),
      error=None,
    )


@pytest.mark.parametrize(
  ("scope", "ticker", "portfolio_id"),
  [
    ("ticker", "PCTY", "portfolio-1"),
    ("portfolio", "PCTY", None),
    ("ticker", None, "portfolio-1"),
    ("ticker", None, None),
  ],
)
def test_skill_result_event_rejects_invalid_lifecycle_identity(
  scope: str,
  ticker: str | None,
  portfolio_id: str | None,
) -> None:
  with pytest.raises(ValueError):
    build_skill_result_captured_event(
      skill_run_id="skill-run-invalid",
      skill="test-skill",
      ticker=ticker,
      scope=scope,  # type: ignore[arg-type]
      portfolio_id=portfolio_id,
      entries=[],
      result=_report_result(),
      error=None,
    )


def test_awaiting_approval_has_no_terminal_skill_result_event() -> None:
  result = _task_result(
    execution=ExecutionSettlement(
      status="awaiting_approval",
      terminal_reason="approval_required",
    ),
    include_narrative=False,
  )

  event = build_skill_result_captured_event(
    skill_run_id="skill-run-parked",
    skill="test-skill",
    ticker=None,
    scope="portfolio",
    portfolio_id=None,
    entries=[],
    result=result,
    error=None,
  )

  assert event is None


def _tool_complete(tool_name: str, result: dict[str, Any]) -> SimpleNamespace:
  return SimpleNamespace(event={"type": "tool_call_complete", "tool_name": tool_name, "result": result})


_REFUSED_ANSWER = {"status": "error", "error_type": "invalid_request", "next_call": None}


def test_last_failed_door_answer_is_cleared_by_later_success_of_same_tool() -> None:
  entries = [_tool_complete("get_filings", _REFUSED_ANSWER), _tool_complete("get_filings", {"status": "ok"})]
  assert extract_last_failed_door_answer(entries) is None


def test_last_failed_door_answer_survives_success_of_another_tool() -> None:
  entries = [_tool_complete("tool_a", _REFUSED_ANSWER), _tool_complete("tool_b", {"status": "ok"})]
  assert extract_last_failed_door_answer(entries) == {
    "tool_name": "tool_a", "code": "invalid_request", "next_call": None,
  }


def test_last_failed_door_answer_names_a_call_that_failed_with_no_result() -> None:
  failed = SimpleNamespace(event={
    "type": "tool_call_complete",
    "tool_name": "fms_propose_fundamental_research",
    "result": None,
    "error": {"code": "internal_error", "message": "boom"},
  })
  assert extract_last_failed_door_answer([failed]) == {
    "tool_name": "fms_propose_fundamental_research",
    "code": "internal_error",
    "next_call": None,
  }
  recovered = [failed, _tool_complete("fms_propose_fundamental_research", {"status": "ok"})]
  assert extract_last_failed_door_answer(recovered) is None
