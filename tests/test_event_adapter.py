from __future__ import annotations

import pytest

from agent_gateway.event_adapter import (
  ControlV1Adapter,
  V1_FIELD_PROJECTION,
  V1_WIRE_EVENT_TYPES,
  V1Adapter,
  adapt_event,
  split_control_attribution,
)
from agent_gateway.runner_session_events import REFUSAL_GUIDANCE, build_refusal_event


def test_v1_wire_projection_covers_every_v1_type() -> None:
  assert len(V1_WIRE_EVENT_TYPES) == 51
  assert V1_WIRE_EVENT_TYPES
  assert set(V1_FIELD_PROJECTION) == set(V1_WIRE_EVENT_TYPES)
  assert all("type" in fields for fields in V1_FIELD_PROJECTION.values())
  assert {"soft_budget_steer", "soft_budget_final"} <= V1_WIRE_EVENT_TYPES
  assert "todo_snapshot" in V1_WIRE_EVENT_TYPES
  assert "input_requested" in V1_WIRE_EVENT_TYPES
  assert "team_status" in V1_WIRE_EVENT_TYPES
  assert "blocked" not in V1_WIRE_EVENT_TYPES
  assert "blocked" not in V1_FIELD_PROJECTION
  assert "remediating" not in V1_WIRE_EVENT_TYPES
  assert "remediating" not in V1_FIELD_PROJECTION


def test_ui_blocks_ready_projection_preserves_every_event_field() -> None:
  event = {
    "type": "ui_blocks_ready",
    "product_id": "research-web",
    "session_id": "sess-1",
    "skill_run_id": None,
    "turn_key": "turn-key",
    "emission_index": 2,
    "ui_blocks_id": "ub_deadbeefdeadbeef",
    "contract_version": 1,
    "payload": {"kind": "hank_ui_blocks.v1", "contract_version": 1, "blocks": []},
    "text_fallback": "Fallback",
    "ts": 123.5,
  }
  assert adapt_event(event, 1) == event


def test_v1_projection_covers_current_emitter_fixture_shapes() -> None:
  fixtures = [
    {"type": "text_delta", "text": "hello"},
    {"type": "thinking_delta", "text": "thinking"},
    {
      "type": "tool_call_start",
      "tool_call_id": "toolu_1",
      "tool_name": "build_model",
      "tool_input": {"ticker": "MSFT"},
      "execution_location": "backend",
      "call_index": 0,
      "server": "portfolio-reads-mcp",
      "started_at": 1000.0,
      "parent_assistant_message_seq": 7,
    },
    {
      "type": "tool_call_complete",
      "tool_call_id": "toolu_1",
      "tool_name": "build_model",
      "result": {"ok": True},
      "error": None,
      "duration_ms": 12,
      "server": "portfolio-reads-mcp",
      "is_error": False,
      "semantic_error": None,
      "execution_location": "backend",
      "final_tool_result_blocks": [{"type": "tool_result"}],
    },
    {
      "type": "tool_call_interrupted",
      "tool_call_id": "toolu_1",
      "tool_name": "build_model",
      "tool_input": {"ticker": "MSFT"},
      "original_started_at": 1000.0,
      "discovered_at": 1010.0,
      "tool_risk": "write",
      "runner_id": "runner-1",
      "role": "writer",
      "sub_agent_id": "sub0:sess_1",
    },
    {"type": "tool_output_chunk", "tool_call_id": "toolu_1", "tool_name": "code_execute", "stream": "stdout", "text": "line", "seq": 1},
    {"type": "tool_execute_request", "tool_call_id": "toolu_1", "nonce": "nonce", "expires_at": 123, "tool_name": "persist_workbook_update", "tool_input": {}},
    {"type": "interceptor_decision", "tool_call_id": "toolu_1", "tool_name": "bash", "action": "deny", "code": "blocked", "message": "blocked"},
    {
      "type": "stream_retry",
      "attempt": 1,
      "error": "retry",
      "settlement": "preserve_partial",
      "resumed_text_chars": 0,
      "resumed_reasoning_chars": 0,
      "discarded_text_chars": 0,
      "discarded_reasoning_chars": 0,
      "retained_text_chars": 120,
      "retained_reasoning_chars": 64,
    },
    {"type": "credential_refreshed", "provider": "anthropic", "kind": "auth", "status_code": 401},
    {
      "type": "model_fallback",
      "from": {"model_key": "anthropic.claude-opus-5-5", "label": "Claude Opus 5.5", "provider": "anthropic", "upstream_model": "claude-opus-5-5", "effort": "high"},
      "to": {"model_key": "codex.gpt-6-1-sol", "label": "GPT-6.1 Sol", "provider": "codex", "upstream_model": "gpt-6.1-sol", "effort": "high"},
      "reason": "usage_limit",
      "reset_at": 1791600000.0,
      "role": "deep",
      "chain_index": 0,
      "skipped": [],
    },
    {"type": "compaction", "chars": 123},
    {
      "type": "turn_complete",
      "turn": 1,
      "usage": {"input_tokens": 1},
      "est_input_tokens": 900,
      "request_input_tokens": 1000,
      "context_window": 200_000,
    },
    {
      "type": "tool_calls_planned",
      "turn": 1,
      "calls": [{"tool_call_id": "toolu_1", "tool_name": "get_quote", "tool_input": {}, "display": None}],
    },
    {"type": "soft_budget_steer", "kind": "turns", "observed": 100, "threshold": 100},
    {"type": "soft_budget_final", "kind": "cost", "observed": 1.5, "threshold": 1.0},
    {"type": "runtime_guard", "guard": "final_answer", "message": "continue"},
    {"type": "operator_pause", "reason": "operator_pause", "safe_boundary": "before_turn"},
    {"type": "citation_check_started", "turn": 1, "mode": "hold"},
    {
      "type": "answer_revision_started", "turn": 1,
      "mode": "hold", "violation_count": 2,
    },
    {"type": "citation_hold_active", "mode": "hold"},
    {
      "type": "citation_validation",
      "schema_version": 1,
      "turn": 1,
      "violations": [],
      "violation_count": 0,
      "revised": True,
      "warning_codes": [],
      "registry_scope": "session",
    },
    {"type": "heartbeat", "timestamp": 1, "elapsed_s": 61, "last_progress_s": 55, "events": 2},
    {
      "type": "interrupted",
      "reason": "recovered_on_attach",
      "runner_id": "runner-1",
      "role": "writer",
      "last_completed_seq": 42,
      "recovered_by_runner_id": "runner-2",
      "recovered_at": 1010.0,
      "safe_boundary": "before_turn",
    },
    {
      "type": "interrupted",
      "reason": "soft_budget_abort",
      "runner_id": "runner-1",
      "role": "writer",
      "last_completed_seq": 43,
      "kind": "turns",
      "observed": 152,
      "threshold": 100,
      "grace_turns": 2,
    },
    {
      "type": "stream_complete",
      "terminal_disposition": "interrupted",
      "reason": "operator_pause",
      "usage": {"input_tokens": 1},
    },
    {"type": "stream_error", "error": "serialize"},
    {"type": "error", "error": "failed"},
    {"type": "tool_approval_request", "tool_call_id": "toolu_1", "approval_id": "appr_1", "nonce": "nonce", "tool_name": "bash", "tool_input": {}, "resolved_qualifier": "bash", "reason": "ask", "allow_persistent_approval": True, "ts": 1.0},
    {"type": "tool_approval_decided", "tool_call_id": "toolu_1", "tool_name": "bash", "outcome": "approved", "decision_source": "user_approved", "allow_tool_type_applied": True, "ts": 1.0},
    {
      "type": "approval_delivery_acknowledged",
      "launch_nonce": "b" * 32,
      "delivery_sequence": 1,
      "approval_id": "appr_1",
      "tool_call_id": "toolu_1",
      "nonce": "nonce",
      "task_id": "bg_1",
      "control_run_id": "run_1",
      "session_id": "sess_1",
      "channel_id": "a" * 64,
      "approved": True,
      "allow_tool_type": False,
      "decided_at_ns": 1,
    },
    {"type": "headless_auto_deny", "tool_call_id": "toolu_1", "tool_name": "bash", "reason": "blocked", "source": "static"},
    {"type": "skill_run_started", "skill_run_id": "run-1", "skill": "model-review", "ticker": "MSFT", "ts": 1.0, "scope": "ticker", "portfolio_id": None},
    {
      "type": "skill_result_captured",
      "skill_run_id": "run-1",
      "skill": "sniff-test",
      "ticker": "MSFT",
      "scope": "ticker",
      "portfolio_id": None,
      "exit_code": 0,
      "outcome": "success",
      "status": "noop",
      "gate_code": "PROCEED",
      "artifact_refs": ["artifacts/MSFT/sniff-test/result.json"],
      "proposal_ids": [],
      "verdict_echo": {"verdict": "PROCEED"},
      "fms_results": [{"status": "noop"}],
      "artifact_events": [{"type": "artifact_ready"}],
      "output_memory_file": "skills/sniff-test/2026-06-11-run.md",
      "cost_usd": 0.01,
      "duration_s": 12.3,
      "compaction_count": 2,
      "error": None,
      "warnings": [],
      "approval_outcome": None,
      "approval_id": None,
      "approval_tool_name": None,
    },
    {"type": "typed_recommendations_extracted", "skill": "model-review", "workflow_name": "build-model", "scope": "ticker", "ticker": "MSFT", "portfolio_id": None, "recommendations_count": 1, "verdict_code": "MODEL_HAS_ISSUES", "validation_errors": [], "warnings": [], "source_artifact_path": "skills/model-review.md", "ts": 1.0},
    {
      "type": "artifact_ready",
      "skill_run_id": "run-1",
      "ticker": "MSFT",
      "skill": "model-review",
      "subcommand": "report_model_review",
      "mutation_mode": "preview",
      "artifact_ref": "artifact.json",
      "artifact_id": "artifact-1",
      "artifact_path": "artifact.json",
      "binary_artifact_path": None,
      "proposal_id": None,
      "contract_name": "ModelReview",
      "data_source": "live",
      "status": "noop",
      "gate_code": "PROCEED",
      "sidecar_hash": "sha256:" + "ab" * 32,
      "verdict_echo": {"verdict": "PROCEED"},
      "ts": 1.0,
      "scope": "ticker",
      "portfolio_id": None,
    },
    {
      "type": "ui_blocks_ready",
      "session_id": "sess_1",
      "skill_run_id": None,
      "turn_key": "turn-key",
      "emission_index": 0,
      "ui_blocks_id": "ub_deadbeefdeadbeef",
      "contract_version": 1,
      "payload": {"kind": "hank_ui_blocks.v1", "contract_version": 1, "blocks": []},
      "text_fallback": "Fallback",
      "ts": 1.0,
    },
    {
      "type": "workflow_output_attached",
      "assistant_message_seq": 12,
      "kind": "workflow_primary_output",
      "delivery_envelope": {
        "schema_version": "1.0",
        "workflow_run_id": "workflow-1",
        "phase_number": 2,
        "revision": 1,
        "primary": {"name": "synthesis"},
      },
      "read": {
        "action": "output",
        "workflow_run_id": "workflow-1",
        "output_id": "sha256:" + "b" * 64,
      },
    },
    {"type": "artifact_failed", "skill_run_id": "run-1", "ticker": "MSFT", "skill": "model-review", "error_code": "validation", "error_detail": "bad", "source_path": "source.md", "tool_call_id": "toolu_1", "ts": 1.0},
    {"type": "artifact_unavailable", "ticker": "MSFT", "skill": "model-review", "reason": "stale", "affordance": "rerun", "ts": 1.0},
    {"type": "aggregate_ready", "skill_run_id": "run-1", "ticker": "MSFT", "view_model_id": "vm-1", "trigger": {"kind": "artifact_ready", "source": "model-review"}, "sources_complete": True, "ts": 1.0},
    {"type": "artifact_updated", "skill_run_id": "run-1", "ticker": "MSFT", "skill": "model-review", "artifact_id": "artifact-1", "contract_name": "ModelReview", "partial_view_model": {"status": "partial"}, "ts": 1.0},
    {
      "type": "task_registered",
      "task_id": "bg_0",
      "owner_runner_id": "runner-1",
      "owner_role": "writer",
      "sub_agent_id": "sub0:sess_1",
      "parent_turn_id": "turn-1",
      "call_index": 0,
      "task_type": "background",
      "provider_name": "anthropic",
      "model": "claude-sonnet-4-6",
      "original_task_id": "bg_original",
      "agent_name": "researcher",
      "parent_session_id": "sess_1",
      "metadata": {"resumable": True},
      "started_at": 1000.0,
    },
    {
      "type": "task_completed",
      "task_id": "bg_0",
      "owner_runner_id": "runner-1",
      "owner_role": "writer",
      "sub_agent_id": "sub0:sess_1",
      "parent_turn_id": "turn-1",
      "call_index": 0,
      "task_type": "background",
      "provider_name": "anthropic",
      "model": "claude-sonnet-4-6",
      "original_task_id": "bg_original",
      "final_state": "completed",
      "completed_at": 1010.0,
      "result": {"response": "done"},
      "error": None,
    },
    {
      "type": "parent_message_sent",
      "task_id": "bg_0",
      "owner_runner_id": "runner-1",
      "owner_role": "writer",
      "sub_agent_id": "sub0:sess_1",
      "parent_turn_id": "turn-1",
      "call_index": 0,
      "task_type": "background",
      "provider_name": "anthropic",
      "model": "claude-sonnet-4-6",
      "original_task_id": "bg_original",
      "message_id": "msg-1",
      "sender": {"session_id": "sess_1", "user_id": "alice"},
      "sent_at": 1005.0,
      "message": "continue",
    },
    {
      "type": "parent_message_consumed",
      "task_id": "bg_0",
      "message_id": "msg-1",
      "parent_message_seq": 40,
      "consumer_turn": 2,
      "assistant_message_seq": 45,
      "consumed_at": 1006.0,
    },
    {"type": "session_recap", "session_id": "sess_1", "seq_range": (1, 3), "started_at": 1.0, "ended_at": 2.0, "trigger": "turn_end", "artifacts": [], "verdicts": [], "approvals": [], "tool_calls_summary": {"total_calls": 0, "successes": 0, "errors": 0, "by_tool_name": {}, "by_server": {}}, "failures": [], "usage": None, "ts": 2.0},
  ]

  for event in fixtures:
    allowed = V1_FIELD_PROJECTION[event["type"]]
    assert set(event) <= allowed, event["type"]


def test_v1_adapter_delivers_turn_usage_diagnostics_whole() -> None:
  # The projection enumerates top-level fields only: `usage` is a nested mapping that
  # passes whole, so provider ids and thinking counts reach the wire without an entry.
  usage = {
    "input_tokens": 3,
    "provider_response_id": "msg_1",
    "provider_request_id": "req_1",
    "service_tier": "standard",
    "rate_limit": {"retry-after": "2"},
    "thinking_chars": 40,
    "redacted_thinking_blocks": 1,
  }
  event = {"type": "turn_complete", "turn": 1, "usage": usage}
  assert V1Adapter().transform(event) == event


def test_v1_adapter_delivers_model_fallback_notice_fields() -> None:
  event = {
    "type": "model_fallback",
    "from": {"model_key": "anthropic.claude-opus-5-5", "label": "Claude Opus 5.5", "provider": "anthropic", "upstream_model": "claude-opus-5-5", "effort": "high"},
    "to": {"model_key": "codex.gpt-6-1-sol", "label": "GPT-6.1 Sol", "provider": "codex", "upstream_model": "gpt-6.1-sol", "effort": "high"},
    "reason": "usage_limit",
    "reset_at": 1791600000.0,
    "role": "deep",
    "chain_index": 0,
    "skipped": [{"model_key": "anthropic.claude-sonnet-5-5", "code": "credential_unavailable"}],
  }
  adapted = V1Adapter().transform({**event, "future_only": "strip-me"})
  assert adapted == event
  # A child's hop reaches the parent stream attributed to that child.
  child_hop = {**event, "sub_agent_id": "sub0:sess-parent"}
  assert adapt_event(child_hop, 1) == child_hop


def test_v1_adapter_preserves_artifact_ready_origin() -> None:
  adapted = V1Adapter().transform(
    {
      "type": "artifact_ready",
      "skill_run_id": "readback-toolu_1",
      "ticker": "PCTY",
      "skill": "quantifying-risk",
      "artifact_id": "a-1",
      "origin": "readback",
      "future_only": "strip-me",
    }
  )
  assert adapted is not None

  assert adapted["origin"] == "readback"
  assert "future_only" not in adapted


def test_citation_validation_projection_carries_content_findings() -> None:
  # A content finding is surfaced to the analyst: a jsonl row is not that.
  findings = [{
    "code": "cited_row_mismatch", "figure": "185.93", "span_start": 40, "span_end": 46,
    "cited": ["S3"], "matched_rows": ["S3"],
  }]
  event = {"type": "citation_validation", "turn": 2, "violations": [], "violation_count": 0, "content_findings": findings}
  adapted = adapt_event(event, 1)
  assert adapted is not None and adapted["content_findings"] == findings


def test_citation_validation_projection_carries_what_code_rendered() -> None:
  renderings = [{
    "kind": "date_in_figures", "original": "2025-12-31", "rendered": "31 December 2025",
    "span_start": 6, "span_end": 22,
  }]
  event = {"type": "citation_validation", "turn": 2, "violations": [], "violation_count": 0, "renderings": renderings}
  adapted = adapt_event(event, 1)
  assert adapted is not None and adapted["renderings"] == renderings


@pytest.mark.parametrize("revised", [False, True])
def test_citation_validation_projection_preserves_revision_status(revised: bool) -> None:
  event = {
    "type": "citation_validation",
    "turn": 1,
    "violations": [],
    "violation_count": 0,
    "revised": revised,
  }
  assert adapt_event(event, 1) == event


@pytest.mark.parametrize("value", [0, 22, "22", 2.5, True, -1, None])
def test_citation_validation_projection_carries_repair_clauses_applied_as_produced(value: object) -> None:
  # The adapter projects the citation layer's own event; it neither coerces nor drops the
  # count. The pane parses it at the wire's entry and refuses a malformed value there.
  event = {"type": "citation_validation", "turn": 2, "violations": [], "violation_count": 0, "repair_clauses_applied": value}
  assert adapt_event(event, 1) == event


def test_citation_validation_projection_keeps_an_absent_repair_count_absent() -> None:
  event = {"type": "citation_validation", "turn": 2, "violations": [], "violation_count": 0}
  adapted = adapt_event(event, 1)
  assert adapted is not None and "repair_clauses_applied" not in adapted


def test_citation_validation_tiered_wire_projection_surfaces_only_plane1_errors_and_derivations() -> None:
  """Plane 1 vs Plane 2 wire boundary: clean tiered turns omit advisory prose AND derivation-only
  content_findings so every clean checked turn displays its `Checks · N claims checked, 0 flagged`
  confirmation, while failing turns surface Plane 1 hard_integrity faults and derivations."""
  clean_turn = {
    "type": "citation_validation",
    "schema_version": 1,
    "turn": 3,
    "total_claims_detected": 120,
    "violations": [
      {"claim_text": "38%", "reason": "no_citation", "detector": "regex", "code": "no_citation"},
      {"claim_text": "$13.6B", "reason": "unmarked: matches [S1]", "detector": "regex", "code": "unmarked_row_match"},
    ],
    "violation_count": 2,
    "passes_hard_integrity": True,
    "hard_integrity_count": 0,
    "advisory_prose_count": 3,
    "content_findings": [
      {"code": "cited_value_unmatched", "figure": "30.6%", "span_start": 10, "span_end": 15, "cited": ["S1"], "matched_rows": []},
      {"code": "derived_from_cited_rows", "figure": "65.5%", "span_start": 20, "span_end": 25, "cited": ["S1"], "matched_rows": ["derived:ratio: 8947 / 13662"]},
    ],
    "judge_enabled": False,
    "judge_called": False,
    "warning_codes": ["judge_auth_missing", "capability_role_unavailable"],
  }
  adapted_clean = adapt_event(clean_turn, 1)
  assert adapted_clean is not None
  assert adapted_clean["violations"] == []
  assert adapted_clean["violation_count"] == 0
  assert adapted_clean["total_claims_detected"] == 120
  assert adapted_clean["passes_hard_integrity"] is True
  assert adapted_clean["hard_integrity_count"] == 0
  assert adapted_clean["advisory_prose_count"] == 3
  assert "content_findings" not in adapted_clean
  assert adapted_clean["warning_codes"] == []

  failing_turn = {
    **clean_turn,
    "violations": [
      *clean_turn["violations"],
      {"claim_text": "[S99]", "reason": "fabricated_index", "detector": "regex", "code": "fabricated_index"},
    ],
    "violation_count": 3,
    "passes_hard_integrity": False,
    "hard_integrity_count": 2,
    "content_findings": [
      {"code": "cited_value_unmatched", "figure": "30.6%", "span_start": 10, "span_end": 15, "cited": ["S1"], "matched_rows": []},
      {"code": "unverified_not_in_tool_results", "figure": "$99,888M", "span_start": 30, "span_end": 38, "cited": [], "matched_rows": []},
      {"code": "derived_from_cited_rows", "figure": "65.5%", "span_start": 20, "span_end": 25, "cited": ["S1"], "matched_rows": ["derived:ratio: 8947 / 13662"]},
    ],
  }
  adapted_fail = adapt_event(failing_turn, 1)
  assert adapted_fail is not None
  assert [v["code"] for v in adapted_fail["violations"]] == ["fabricated_index"]
  assert adapted_fail["violation_count"] == 1
  assert [f["code"] for f in adapted_fail["content_findings"]] == [
    "unverified_not_in_tool_results",
    "derived_from_cited_rows",
  ]
  assert adapted_fail["passes_hard_integrity"] is False


def test_adapt_event_keeps_tool_calls_planned_turn_and_calls() -> None:
  calls = [
    {
      "tool_call_id": "toolu_1",
      "tool_name": "get_quote",
      "tool_input": {"ticker": "NVDA"},
      "display": {"label": "Get quote", "detail": "NVDA"},
    },
    {"tool_call_id": "toolu_2", "tool_name": "get_news", "tool_input": {}, "display": None},
  ]
  adapted = adapt_event(
    {"type": "tool_calls_planned", "turn": 1, "calls": calls, "future_only": "strip-me"},
    1,
  )

  assert adapted == {"type": "tool_calls_planned", "turn": 1, "calls": calls}


def test_v1_adapter_keeps_stream_guard_heartbeat_payload() -> None:
  adapted = V1Adapter().transform(
    {
      "type": "heartbeat",
      "elapsed_s": 61,
      "last_progress_s": 55,
      "events": 2,
      "future_only": "strip-me",
    }
  )

  assert adapted == {
    "type": "heartbeat",
    "elapsed_s": 61,
    "last_progress_s": 55,
    "events": 2,
  }


def test_v1_adapter_projects_refusal_notice_from_provider_stop_details() -> None:
  event = build_refusal_event(
    {
      "type": "refusal",
      "category": "reasoning_extraction",
      "explanation": "The request asks for internal reasoning.",
    }
  )

  assert V1Adapter().transform({**event, "future_only": "strip-me"}) == {
    "type": "refusal",
    "category": "reasoning_extraction",
    "explanation": "The request asks for internal reasoning.",
    "guidance": REFUSAL_GUIDANCE,
  }
  assert V1Adapter().transform(build_refusal_event(None)) == {
    "type": "refusal",
    "category": None,
    "explanation": None,
    "guidance": REFUSAL_GUIDANCE,
  }


def test_v1_adapter_strips_unknown_fields_for_known_type() -> None:
  adapted = V1Adapter().transform(
    {
      "type": "tool_call_start",
      "tool_call_id": "toolu_1",
      "tool_name": "build_model",
      "tool_input": {"ticker": "MSFT"},
      "execution_location": "backend",
      "future_only": "strip-me",
    }
  )

  assert adapted == {
    "type": "tool_call_start",
    "tool_call_id": "toolu_1",
    "tool_name": "build_model",
    "tool_input": {"ticker": "MSFT"},
    "execution_location": "backend",
  }


@pytest.mark.parametrize(
  ("raw_state", "projected_state"),
  [
    ("budget_limited", "interrupted"),
    ("blocked", "failed"),
    ("remediating", "running"),
    ("killed", "cancelled"),
    ("interrupted", "interrupted"),
  ],
)
def test_control_v1_adapter_normalizes_run_state_changed_states(raw_state: str, projected_state: str) -> None:
  adapted = ControlV1Adapter().transform(
    {
      "type": "run_state_changed",
      "run_id": "bg_1",
      "control_run_id": "bg_1",
      "state": raw_state,
      "ts": 100,
      "future_only": "strip-me",
    }
  )

  assert adapted == {
    "type": "run_state_changed",
    "run_id": "bg_1",
    "control_run_id": "bg_1",
    "state": projected_state,
    "ts": 100,
  }


def test_control_v1_adapter_projects_event_channel_overflow_finding() -> None:
  finding = {"bound": "event_count", "limit": 100000, "event_count": 99998, "event_bytes": 12345}
  adapted = ControlV1Adapter().transform(
    {
      "type": "event_channel_overflow_finding",
      "run_id": "bg_1",
      "control_run_id": "bg_1",
      "finding": finding,
      "future_only": "strip-me",
    }
  )

  assert adapted == {
    "type": "event_channel_overflow_finding",
    "run_id": "bg_1",
    "control_run_id": "bg_1",
    "finding": finding,
  }


def test_v1_adapter_preserves_artifact_ready_fms_metadata() -> None:
  event = {
    "type": "artifact_ready",
    "skill_run_id": "run-1",
    "ticker": "MSFT",
    "skill": "sniff-test",
    "subcommand": "report_sniff_test",
    "mutation_mode": "preview",
    "artifact_ref": "artifacts/MSFT/sniff-test/result.json",
    "artifact_id": "result",
    "artifact_path": "artifacts/MSFT/sniff-test/result.json",
    "binary_artifact_path": None,
    "proposal_id": None,
    "contract_name": "sniff-test",
    "data_source": "live",
    "status": "noop",
    "gate_code": "PROCEED",
    "sidecar_hash": "sha256:" + "ab" * 32,
    "verdict_echo": {"verdict": "PROCEED"},
    "ts": 1.0,
    "scope": "ticker",
    "portfolio_id": None,
    "future_only": "strip-me",
  }

  adapted = V1Adapter().transform(event)

  assert adapted == {key: value for key, value in event.items() if key != "future_only"}


def test_v1_adapter_skips_unknown_type() -> None:
  assert V1Adapter().transform({"type": "future_event", "value": 1}) is None


def test_adapt_event_rejects_unsupported_schema_version() -> None:
  with pytest.raises(ValueError, match="schema_version=99"):
    adapt_event({"type": "text_delta", "text": "hello"}, 99)


def test_tool_output_chunk_inner_seq_is_preserved() -> None:
  adapted = adapt_event(
    {
      "type": "tool_output_chunk",
      "tool_call_id": "toolu_1",
      "tool_name": "code_execute",
      "stream": "stdout",
      "text": "line",
      "seq": 5,
      "future_only": "strip-me",
    },
    1,
  )

  assert adapted == {
    "type": "tool_output_chunk",
    "tool_call_id": "toolu_1",
    "tool_name": "code_execute",
    "stream": "stdout",
    "text": "line",
    "seq": 5,
  }


def test_artifact_failed_preserves_tool_call_id() -> None:
  adapted = adapt_event(
    {
      "type": "artifact_failed",
      "skill_run_id": "run-1",
      "ticker": None,
      "skill": "_html",
      "error_code": "tool_write_failed",
      "error_detail": "bad html",
      "source_path": None,
      "tool_call_id": "tool_html",
      "future_only": "strip-me",
      "ts": 1.0,
    },
    1,
  )

  assert adapted == {
    "type": "artifact_failed",
    "skill_run_id": "run-1",
    "ticker": None,
    "skill": "_html",
    "error_code": "tool_write_failed",
    "error_detail": "bad html",
    "source_path": None,
    "tool_call_id": "tool_html",
    "ts": 1.0,
  }


def test_credential_refreshed_preserves_current_runner_fields() -> None:
  adapted = adapt_event(
    {
      "type": "credential_refreshed",
      "provider": "anthropic",
      "kind": "auth",
      "status_code": 401,
      "future_only": "strip-me",
    },
    1,
  )

  assert adapted == {
    "type": "credential_refreshed",
    "provider": "anthropic",
    "kind": "auth",
    "status_code": 401,
  }


def test_dispatch_record_is_session_log_only_and_never_reaches_the_wire() -> None:
  """D-B1-3: `dispatch` rides the session log, not the v1 wire projection."""

  assert "dispatch" not in V1_FIELD_PROJECTION["tool_call_complete"]

  adapted = V1Adapter().transform(
    {
      "type": "tool_call_complete",
      "tool_call_id": "toolu_1",
      "tool_name": "filings_search",
      "result": {"status": "success"},
      "error": None,
      "duration_ms": 12,
      "server": "research-corpus-mcp",
      "is_error": False,
      "dispatch": {
        "outcome": "ok",
        "attempts": 1,
        "route_id": "mcp:research-corpus-mcp/filings_search",
        "sources": [
          {
            "document_id": "edgar:0000789019-26-000012",
            "source_kind": "filing",
            "source_url": "https://www.sec.gov/Archives/msft-10k.htm",
          }
        ],
      },
    }
  )

  assert adapted is not None
  assert "dispatch" not in adapted
  assert adapted["is_error"] is False


def test_split_control_attribution_separates_declared_keys_and_keeps_undeclared_payload() -> None:
  event = {
    "type": "run_state_changed",
    "run_id": "run-1",
    "state": "running",
    "control_run_id": "ctl-1",
    "undeclared": "kept",
    "sub_agent_id": "sub-1",
  }

  attribution, payload = split_control_attribution(event)

  assert attribution == {"run_id": "run-1", "control_run_id": "ctl-1", "sub_agent_id": "sub-1"}
  assert list(attribution) == ["run_id", "control_run_id", "sub_agent_id"]
  assert payload == {"type": "run_state_changed", "state": "running", "undeclared": "kept"}
  assert list(payload) == ["type", "state", "undeclared"]


def test_split_control_attribution_without_attribution_keys_returns_event_payload() -> None:
  event = {"type": "text_delta", "text": "hello"}

  attribution, payload = split_control_attribution(event)

  assert attribution == {}
  assert payload == event


def test_split_control_attribution_does_not_mutate_input() -> None:
  event = {"type": "text_delta", "run_id": "run-1", "text": "hello"}

  split_control_attribution(event)

  assert event == {"type": "text_delta", "run_id": "run-1", "text": "hello"}


def test_stamped_skill_result_captured_task_id_is_attribution_and_survives_control_projection() -> None:
  stamped = {
    "type": "skill_result_captured",
    "skill_run_id": "skill-run-1",
    "skill": "fingerprint-research",
    "scope": "ticker",
    "ticker": "FOO",
    "portfolio_id": None,
    "run_id": "bg-1",
    "control_run_id": "bg-1",
    "task_id": "task-1",
  }

  attribution, payload = split_control_attribution(stamped)
  wire = ControlV1Adapter().transform(stamped)

  assert attribution == {"run_id": "bg-1", "control_run_id": "bg-1", "task_id": "task-1"}
  assert "task_id" not in payload
  assert payload["skill_run_id"] == "skill-run-1"
  assert wire is not None
  assert wire["task_id"] == "task-1"


@pytest.mark.parametrize("adapter", [V1Adapter(), ControlV1Adapter()])
def test_terminal_registry_count_survives_projection_without_unknown_fields(adapter):
  event = {
    "type": "stream_complete", "terminal_disposition": "completed",
    "registry_count": 17, "unknown": "private",
  }
  assert adapter.transform(event) == {
    "type": "stream_complete", "terminal_disposition": "completed", "registry_count": 17,
  }
  assert event["unknown"] == "private"
