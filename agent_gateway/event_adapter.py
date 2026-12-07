from __future__ import annotations

from typing import Final, Literal, Protocol, get_args

from .control_run_lifecycle import canonical_control_run_state
from .events import DEFAULT_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS


# Terminal disposition vocabulary for a physically settled stream attempt.
# Awaiting approval leaves the logical job open for durable continuation.
TerminalDisposition = Literal["completed", "interrupted", "awaiting_approval"]
TERMINAL_DISPOSITIONS: Final[frozenset[str]] = frozenset(
  get_args(TerminalDisposition)
)

def _fields(*names: str) -> frozenset[str]:
  return frozenset({"type", "product_id", *names})


V1_WIRE_EVENT_TYPES: frozenset[str] = frozenset(
  {
    "text_delta",
    "thinking_delta",
    "tool_call_start",
    "tool_call_complete",
    "tool_call_interrupted",
    "tool_output_chunk",
    "tool_execute_request",
    "interceptor_decision",
    "stream_retry",
    "credential_refreshed",
    "model_fallback",
    "compaction",
    "turn_complete",
    "tool_calls_planned",
    "soft_budget_steer",
    "soft_budget_final",
    "runtime_guard",
    "todo_snapshot",
    "refusal",
    "operator_pause",
    "citation_validation",
    "citation_check_started",
    "answer_revision_started",
    "citation_hold_active",
    "heartbeat",
    "interrupted",
    "stream_complete",
    "stream_error",
    "error",
    "tool_approval_request",
    "tool_approval_decided",
    "approval_delivery_acknowledged",
    "headless_auto_deny",
    "skill_run_started",
    "skill_result_captured",
    "typed_recommendations_extracted",
    "artifact_ready",
    "ui_blocks_ready",
    "workflow_output_attached",
    "artifact_failed",
    "artifact_unavailable",
    "aggregate_ready",
    "artifact_updated",
    "task_registered",
    "task_completed",
    "agent_completion",
    "parent_message_sent",
    "parent_message_consumed",
    "input_requested",
    "session_recap",
    "team_status",
  }
)

V1_FIELD_PROJECTION: dict[str, frozenset[str]] = {
  "text_delta": _fields("text"),
  "thinking_delta": _fields("text"),
  "tool_call_start": _fields(
    "tool_call_id",
    "tool_name",
    "tool_input",
    "execution_location",
    "call_index",
    "server",
    "started_at",
    "parent_assistant_message_seq",
    "display",
  ),
  "tool_call_complete": _fields(
    "tool_call_id",
    "tool_name",
    "result",
    "error",
    "duration_ms",
    "server",
    "is_error",
    "semantic_error",
    "execution_location",
    "final_tool_result_blocks",
    "display",
  ),
  "tool_call_interrupted": _fields(
    "tool_call_id",
    "tool_name",
    "tool_input",
    "original_started_at",
    "discovered_at",
    "reason",
    "tool_risk",
    "runner_id",
    "role",
    "sub_agent_id",
  ),
  "tool_output_chunk": _fields("tool_call_id", "tool_name", "stream", "text", "seq"),
  "tool_execute_request": _fields("tool_call_id", "nonce", "expires_at", "tool_name", "tool_input", "display"),
  "interceptor_decision": _fields("tool_call_id", "tool_name", "action", "code", "message"),
  "stream_retry": _fields(
    "attempt",
    "error",
    "settlement",
    "resumed_text_chars",
    "resumed_reasoning_chars",
    "discarded_text_chars",
    "discarded_reasoning_chars",
    "retained_text_chars",
    "retained_reasoning_chars",
  ),
  "credential_refreshed": _fields("provider", "kind", "status_code", "auth_mode", "reason"),
  "model_fallback": _fields("from", "to", "reason", "reset_at", "role", "chain_index", "skipped", "sub_agent_id", "outcome", "primary_failure"),
  "compaction": _fields("chars"),
  "turn_complete": _fields(
    "turn",
    "usage",
    "context_window",
    "est_input_tokens",
    "request_input_tokens",
  ),
  "tool_calls_planned": _fields("turn", "calls"),
  "soft_budget_steer": _fields("kind", "observed", "threshold", "sub_agent_id"),
  "soft_budget_final": _fields("kind", "observed", "threshold", "sub_agent_id"),
  "runtime_guard": _fields("guard", "message"),
  "todo_snapshot": _fields(
    "gateway_session_id",
    "actor",
    "op",
    "revision",
    "phases",
    "analyst_revision",
    "analyst_change",
  ),
  "refusal": _fields("category", "explanation", "guidance"),
  "operator_pause": _fields("reason", "safe_boundary"),
  "citation_check_started": _fields("turn", "mode"),
  "answer_revision_started": _fields("turn", "mode", "violation_count"),
  "citation_hold_active": _fields("mode"),
  "citation_validation": _fields(
    "schema_version",
    "turn",
    "violations",
    "violation_count",
    "passes_hard_integrity",
    "hard_integrity_count",
    "advisory_prose_count",
    # Plane 1 value-attribution findings (`cited_row_mismatch`, scale/text gaps, arithmetic/tool
    # mismatches) plus `derived_from_cited_*` derivation proofs.
    "content_findings",
    # What code rewrote in the answer before it was delivered (`kind`, `original`, `rendered`,
    # `span_start`, `span_end` in the delivered text): a date written in figures, rendered in
    # words; a known internal name, rendered in its plain form. Absent when code rewrote nothing.
    "renderings",
    # Statements a hold repair rewrote (each now cites a source or is marked unsourced): the
    # citation layer's own count, absent on a record with no repair. Projected as produced; the
    # wire's reader parses it.
    "repair_clauses_applied",
    "revised",
    "validator_error_code",
    "warning_codes",
    "pending_task_count",
    "total_claims_detected",
    "total_sources_in_registry",
    "registry_scope",
    "judge_enabled",
    "judge_called",
    "judge_path",
    "duration_ms",
  ),
  "heartbeat": _fields("timestamp", "elapsed_s", "last_progress_s", "events"),
  "interrupted": _fields(
    "reason",
    "runner_id",
    "role",
    "last_completed_seq",
    "recovered_by_runner_id",
    "recovered_at",
    "safe_boundary",
    "kind",
    "observed",
    "threshold",
    "grace_turns",
  ),
  "stream_complete": _fields(
    "usage",
    "terminal_disposition",
    "reason",
    "job_id",
    "root_turn_id",
    "approval_id",
    "original_tool_call_id",
    "registry_count",
  ),
  "stream_error": _fields("error"),
  # ``code`` and the fields after it type a terminal a provider failure ended
  # (``runner_session_events.provider_failure_error``); any other terminal
  # carries ``error`` alone.
  "error": _fields("error", "code", "transient", "attempts", "status_code", "work_retained"),
  "tool_approval_request": _fields(
    "tool_call_id",
    "approval_id",
    "job_id",
    "root_turn_id",
    "original_tool_call_id",
    "nonce",
    "tool_name",
    "tool_input",
    "resolved_qualifier",
    "reason",
    "allow_persistent_approval",
    "ts",
  ),
  "tool_approval_decided": _fields(
    "tool_call_id",
    "tool_name",
    "outcome",
    "decision_source",
    "allow_tool_type_applied",
    "approval_id",
    "decision_reason",
    "ts",
  ),
  "approval_delivery_acknowledged": _fields(
    "launch_nonce",
    "delivery_sequence",
    "approval_id",
    "tool_call_id",
    "nonce",
    "task_id",
    "control_run_id",
    "session_id",
    "channel_id",
    "approved",
    "allow_tool_type",
    "decided_at_ns",
  ),
  "headless_auto_deny": _fields("tool_call_id", "tool_name", "reason", "source"),
  "skill_run_started": _fields("skill_run_id", "skill", "ticker", "ts", "scope", "portfolio_id"),
  "skill_result_captured": _fields(
    "skill_run_id",
    "skill",
    "ticker",
    "scope",
    "portfolio_id",
    "exit_code",
    "outcome",
    "status",
    "gate_code",
    "artifact_refs",
    "proposal_ids",
    "verdict_echo",
    "fms_results",
    "last_failed_door_answer",
    "artifact_events",
    "output_memory_file",
    "cost_usd",
    "duration_s",
    "compaction_count",
    "error",
    "warnings",
    "approval_outcome",
    "approval_id",
    "approval_tool_name",
  ),
  "typed_recommendations_extracted": _fields(
    "skill",
    "workflow_name",
    "scope",
    "ticker",
    "portfolio_id",
    "recommendations_count",
    "verdict_code",
    "validation_errors",
    "warnings",
    "source_artifact_path",
    "ts",
  ),
  "artifact_ready": _fields(
    "skill_run_id",
    "ticker",
    "skill",
    "subcommand",
    "mutation_mode",
    "artifact_ref",
    "artifact_id",
    "artifact_path",
    "binary_artifact_path",
    "proposal_id",
    "contract_name",
    "data_source",
    "status",
    "gate_code",
    "sidecar_hash",
    "verdict_echo",
    "ts",
    "scope",
    "portfolio_id",
    "origin",
  ),
  "ui_blocks_ready": _fields(
    "session_id",
    "skill_run_id",
    "turn_key",
    "emission_index",
    "ui_blocks_id",
    "contract_version",
    "payload",
    "text_fallback",
    "ts",
  ),
  "team_status": _fields(
    "team_run_id",
    "phase",
    "envelope_tier",
    "playbook",
    "round",
    "max_rounds",
    "turns_used",
    "turns_budget",
    "budget_wrap_up_requested",
    "board_head_seq",
    "latest_summary",
    "open_findings",
    "members",
    "ts",
  ),
  "workflow_output_attached": _fields(
    "assistant_message_seq",
    "kind",
    "delivery_envelope",
    "read",
  ),
  "artifact_failed": _fields(
    "skill_run_id",
    "ticker",
    "skill",
    "error_code",
    "error_detail",
    "source_path",
    "tool_call_id",
    "ts",
  ),
  "artifact_unavailable": _fields("ticker", "skill", "reason", "affordance", "ts"),
  "aggregate_ready": _fields("skill_run_id", "ticker", "view_model_id", "trigger", "sources_complete", "ts"),
  "artifact_updated": _fields(
    "skill_run_id",
    "ticker",
    "skill",
    "artifact_id",
    "contract_name",
    "partial_view_model",
    "ts",
  ),
  "task_registered": _fields(
    "task_id",
    "owner_runner_id",
    "owner_role",
    "sub_agent_id",
    "parent_turn_id",
    "call_index",
    "task_type",
    "provider_name",
    "model",
    "original_task_id",
    "agent_name",
    "parent_session_id",
    "metadata",
    "started_at",
  ),
  "task_completed": _fields(
    "task_id",
    "owner_runner_id",
    "owner_role",
    "sub_agent_id",
    "parent_turn_id",
    "call_index",
    "task_type",
    "provider_name",
    "model",
    "original_task_id",
    "final_state",
    "completed_at",
    "result",
    "error",
  ),
  "agent_completion": _fields(
    "event_id",
    "fingerprint",
    "task_id",
    "envelope",
    "ts",
  ),
  "parent_message_sent": _fields(
    "task_id",
    "owner_runner_id",
    "owner_role",
    "sub_agent_id",
    "parent_turn_id",
    "call_index",
    "task_type",
    "provider_name",
    "model",
    "original_task_id",
    "message_id",
    "sender",
    "sent_at",
    "message",
  ),
  "input_requested": _fields("decision_id", "tool_call_id", "request", "requested_at"),
  "parent_message_consumed": _fields(
    "task_id",
    "message_id",
    "parent_message_seq",
    "consumer_turn",
    "assistant_message_seq",
    "consumed_at",
  ),
  "session_recap": _fields(
    "session_id",
    "seq_range",
    "started_at",
    "ended_at",
    "trigger",
    "artifacts",
    "verdicts",
    "approvals",
    "tool_calls_summary",
    "failures",
    "usage",
    "ts",
  ),
}

CONTROL_V1_ATTRIBUTION_FIELDS = frozenset({"run_id", "control_run_id", "sub_agent_id", "task_id"})
CONTROL_V1_EXTENSION_EVENT_TYPES: frozenset[str] = frozenset(
  {
    "run_state_changed",
    "events_dropped",
    "replay_truncated",
    "malformed_autonomous_event",
    "event_channel_overflow_finding",
  }
)
CONTROL_V1_WIRE_EVENT_TYPES: frozenset[str] = V1_WIRE_EVENT_TYPES | CONTROL_V1_EXTENSION_EVENT_TYPES
CONTROL_V1_FIELD_PROJECTION: dict[str, frozenset[str]] = {
  event_type: fields | CONTROL_V1_ATTRIBUTION_FIELDS
  for event_type, fields in V1_FIELD_PROJECTION.items()
}
CONTROL_V1_FIELD_PROJECTION.update(
  {
    # `kind` is the publisher's statement of what the run is (`ControlRunKind`): a follower needs
    # it to know which states end the run.
    "run_state_changed": _fields("run_id", "control_run_id", "kind", "state", "ts"),
    "events_dropped": _fields(
      "run_id",
      "control_run_id",
      "count",
      "oldest_ts",
      "dropped_through_seq",
    ),
    "replay_truncated": _fields("run_id", "control_run_id", "dropped_before_seq"),
    "malformed_autonomous_event": _fields("run_id", "control_run_id", "raw"),
    "event_channel_overflow_finding": _fields("run_id", "control_run_id", "finding"),
  }
)


PLANE1_WIRE_VIOLATION_CODES: frozenset[str] = frozenset({
  "fabricated_index",
  "citation_machinery",
  "stated_arithmetic_mismatch",
})
PLANE1_WIRE_HARD_CONTENT_FINDING_CODES: frozenset[str] = frozenset({
  "cited_row_scale_undeclared",
  "cited_row_text_incomplete",
  "cited_row_mismatch",
  "stated_arithmetic_mismatch",
  "unverified_not_in_tool_results",
  "unverified_contradicted_label",
})
PLANE1_WIRE_DERIVATION_FINDING_CODES: frozenset[str] = frozenset({
  "derived_from_cited_rows",
  "derived_from_cited_operands",
})
PLANE1_WIRE_CONTENT_FINDING_CODES: frozenset[str] = (
  PLANE1_WIRE_HARD_CONTENT_FINDING_CODES | PLANE1_WIRE_DERIVATION_FINDING_CODES
)
_DISABLED_JUDGE_NON_WARNINGS: frozenset[str] = frozenset({
  "judge_auth_missing",
  "capability_role_unavailable",
})


def _project_plane1_citation_validation(event: dict, projected: dict) -> dict:
  """Filter advisory prose heuristics out of user-facing wire `citation_validation` payloads.

  Internal `EventLog` and `citation_validation.jsonl` retain the complete `advisory_prose`
  record. When a tiered validator record (`passes_hard_integrity` present) crosses onto the
  client wire, only Plane 1 `HARD_INTEGRITY` violations/findings are surfaced to `Checks`
  banners. Derivation-only `derived_from_cited_*` records are omitted on clean turns
  (`violation_count == 0`, no hard content findings, no repair/error) so client surfaces
  always emit their clean `Checks · N claims checked, 0 flagged` summary instead of an
  unheaded derivations-only block that hides the `Checks` line.
  """
  if "passes_hard_integrity" not in event:
    return projected
  raw_violations = projected.get("violations")
  hard_violations: list[dict] = []
  if isinstance(raw_violations, list):
    hard_violations = [
      v for v in raw_violations
      if isinstance(v, dict) and v.get("code") in PLANE1_WIRE_VIOLATION_CODES
    ]
    projected["violations"] = hard_violations
    if "violation_count" not in projected or (
      isinstance(projected.get("violation_count"), int)
      and not isinstance(projected.get("violation_count"), bool)
    ):
      projected["violation_count"] = len(hard_violations)
  elif "violation_count" not in projected:
    projected["violation_count"] = 0
  raw_findings = projected.get("content_findings")
  if isinstance(raw_findings, list):
    hard_findings = [
      f for f in raw_findings
      if isinstance(f, dict) and f.get("code") in PLANE1_WIRE_HARD_CONTENT_FINDING_CODES
    ]
    wire_findings = [
      f for f in raw_findings
      if isinstance(f, dict) and f.get("code") in PLANE1_WIRE_CONTENT_FINDING_CODES
    ]
    repaired_raw = projected.get("repair_clauses_applied")
    has_repair = (
      isinstance(repaired_raw, int)
      and not isinstance(repaired_raw, bool)
      and repaired_raw > 0
    )
    has_actionable_banner = bool(
      hard_violations
      or hard_findings
      or projected.get("validator_error_code")
      or has_repair
    )
    if wire_findings and has_actionable_banner:
      projected["content_findings"] = wire_findings
    else:
      projected.pop("content_findings", None)
  if event.get("judge_enabled") is False and isinstance(projected.get("warning_codes"), list):
    projected["warning_codes"] = [
      code for code in projected["warning_codes"]
      if code not in _DISABLED_JUDGE_NON_WARNINGS
    ]
  return projected


class SchemaAdapter(Protocol):
  def transform(self, event: dict) -> dict | None: ...


class V1Adapter:
  def transform(self, event: dict) -> dict | None:
    event_type = event.get("type")
    if event_type not in V1_WIRE_EVENT_TYPES:
      return None
    allowed_keys = V1_FIELD_PROJECTION.get(str(event_type), frozenset())
    projected = {key: value for key, value in event.items() if key in allowed_keys}
    if event_type == "citation_validation":
      return _project_plane1_citation_validation(event, projected)
    return projected


class ControlV1Adapter:
  def transform(self, event: dict) -> dict | None:
    event_type = event.get("type")
    if event_type not in CONTROL_V1_WIRE_EVENT_TYPES:
      return None
    allowed_keys = CONTROL_V1_FIELD_PROJECTION.get(str(event_type), frozenset())
    projected = {key: value for key, value in event.items() if key in allowed_keys}
    if event_type == "run_state_changed" and "state" in projected:
      projected["state"] = canonical_control_run_state(projected["state"])
    elif event_type == "citation_validation":
      return _project_plane1_citation_validation(event, projected)
    return projected


ADAPTERS: dict[int, SchemaAdapter] = {
  DEFAULT_SCHEMA_VERSION: V1Adapter(),
}
CONTROL_ADAPTERS: dict[int, SchemaAdapter] = {
  DEFAULT_SCHEMA_VERSION: ControlV1Adapter(),
}


def adapt_event(event: dict, schema_version: int) -> dict | None:
  adapter = ADAPTERS.get(schema_version)
  if adapter is None:
    raise ValueError(f"No adapter for schema_version={schema_version}")
  return adapter.transform(event)


def adapt_control_event(event: dict, schema_version: int) -> dict | None:
  adapter = CONTROL_ADAPTERS.get(schema_version)
  if adapter is None:
    raise ValueError(f"No control adapter for schema_version={schema_version}")
  return adapter.transform(event)


def split_control_attribution(event: dict) -> tuple[dict, dict]:
  """Split an event into (attribution, payload) on `CONTROL_V1_ATTRIBUTION_FIELDS`.

  Payload keeps every remaining key, declared or not, so a strict consumer still sees
  undeclared keys.
  """
  attribution = {key: value for key, value in event.items() if key in CONTROL_V1_ATTRIBUTION_FIELDS}
  payload = {key: value for key, value in event.items() if key not in CONTROL_V1_ATTRIBUTION_FIELDS}
  return attribution, payload


__all__ = [
  "ADAPTERS",
  "CONTROL_ADAPTERS",
  "CONTROL_V1_EXTENSION_EVENT_TYPES",
  "CONTROL_V1_FIELD_PROJECTION",
  "CONTROL_V1_WIRE_EVENT_TYPES",
  "DEFAULT_SCHEMA_VERSION",
  "PLANE1_WIRE_CONTENT_FINDING_CODES",
  "PLANE1_WIRE_VIOLATION_CODES",
  "SUPPORTED_SCHEMA_VERSIONS",
  "ControlV1Adapter",
  "SchemaAdapter",
  "V1Adapter",
  "V1_FIELD_PROJECTION",
  "V1_WIRE_EVENT_TYPES",
  "adapt_control_event",
  "adapt_event",
  "split_control_attribution",
]
