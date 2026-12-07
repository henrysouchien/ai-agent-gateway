from __future__ import annotations

# ruff: noqa: E402

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY
from agent_gateway.easy import create_agent
from model_authority.bind import CapabilityBind
from agent_gateway.event_log import EventLog
from agent_gateway.events import (
  RecapFailure,
  SessionRecapEvent,
  event_from_dict,
  event_to_dict,
)
from hank_model_transport.multi_user.billing import SessionUsageSummary
from hank_model_transport.providers import ModelProvider, StreamEvent
from hank_model_transport.providers.base import ModelInfo
from agent_gateway.runner import AgentRunner
from agent_gateway.secret_boundary import SecretBoundary
from agent_gateway.sdk_runner import AgentSDKRunner
from agent_gateway.server import ChatRuntime, GatewayServerConfig, create_gateway_app
from agent_gateway.server_models import SystemPrompt
from agent_gateway.session import SessionStream, SlotReservedOutcome
from agent_gateway.session_recap import (
  compute_recap,
  compute_recap_from_events,
  emit_recap_then_terminal,
  fold_run_measurements,
)


def test_compute_recap_buckets_renderer_visible_events() -> None:
  event_log = EventLog(session_id="session-1")
  event_log.append(
    {
      "type": "artifact_ready",
      "artifact_id": "artifact-1",
      "skill": "earnings-scenarios",
      "contract_name": "earnings-scenarios",
      "ticker": "PCTY",
      "artifact_path": "artifacts/research/PCTY/earnings-scenarios.json",
      "ts": 2.0,
    }
  )
  event_log.append(
    {
      "type": "skill_result_captured",
      "skill_run_id": "run-1",
      "skill": "earnings-scenarios",
      "ticker": "PCTY",
      "verdict_echo": {
        "verdict_token": "SCENARIOS_BUILT",
        "confidence": "HIGH",
        "materiality_cushion": 3.15,
        "one_line_summary": "FY28 base case clears materiality",
      },
      "ts": 3.0,
    }
  )
  event_log.append(
    {
      "type": "tool_approval_decided",
      "tool_call_id": "toolu_1",
      "tool_name": "run_bash",
      "outcome": "approved",
      "decision_source": "user_approved",
      "allow_tool_type_applied": True,
      "ts": 4.0,
    }
  )
  event_log.append(
    {
      "type": "tool_call_start",
      "tool_call_id": "toolu_1",
      "tool_name": "mcp__excel__read_range",
      "server": "excel",
      "ts": 5.0,
    }
  )
  event_log.append(
    {
      "type": "tool_call_complete",
      "tool_call_id": "toolu_1",
      "tool_name": "mcp__excel__read_range",
      "server": "excel",
      "is_error": False,
      "ts": 6.0,
    }
  )
  event_log.append({"type": "artifact_failed", "error_detail": "artifact validation failed", "ts": 7.0})
  event_log.append({"type": "soft_budget_steer", "kind": "turns", "observed": 100, "threshold": 100, "ts": 8.0})
  event_log.append({
    "type": "interrupted",
    "reason": "soft_budget_abort",
    "kind": "turns",
    "observed": 152,
    "threshold": 100,
    "grace_turns": 2,
    "ts": 9.0,
  })

  recap = compute_recap(
    event_log,
    session_id="session-1",
    started_at=1.0,
    trigger="turn_end",
  )

  assert recap.session_id == "session-1"
  assert recap.seq_range == (1, 8)
  assert [artifact.artifact_id for artifact in recap.artifacts] == ["artifact-1"]
  assert [verdict.verdict_token for verdict in recap.verdicts] == ["SCENARIOS_BUILT"]
  assert [approval.decision_source for approval in recap.approvals] == ["user_approved"]
  assert recap.tool_calls_summary.total_calls == 1
  assert recap.tool_calls_summary.successes == 1
  assert recap.tool_calls_summary.errors == 0
  assert recap.tool_calls_summary.by_tool_name == {"mcp__excel__read_range": 1}
  assert recap.tool_calls_summary.by_server == {"excel": 1}
  assert [failure.failure_type for failure in recap.failures] == [
    "artifact_failed",
    "soft_budget_abort",
  ]
  assert recap.failures[-1].detail == "kind=turns observed=152 threshold=100 grace_turns=2"

def test_recap_keeps_every_produced_decision_source() -> None:
  # Sources the dispatcher emits outside the human-ask path: a parked call
  # decided through Continue, and an exact write whose arguments changed
  # during authorization. The recap names each, never a timeout nothing
  # produced, and building it at turn end never raises.
  event_log = EventLog(session_id="session-park")
  for call, outcome, source in (
    ("call-approved", "approved", "durable_approved_binding"),
    ("call-denied", "denied", "durable_approval_denied"),
    ("call-replan", "approved", "planned_write_reinvocation_required"),
    ("call-bm-resume", "approved", "prepared_business_model_resume"),
  ):
    event_log.append({
      "type": "tool_approval_decided",
      "tool_call_id": call,
      "tool_name": "memory_write",
      "outcome": outcome,
      "decision_source": source,
      "allow_tool_type_applied": False,
      "ts": 1.0,
    })

  recap = compute_recap(event_log, session_id="session-park", started_at=0.0, trigger="turn_end")

  assert [(a.tool_call_id, a.outcome, a.decision_source) for a in recap.approvals] == [
    ("call-approved", "approved", "durable_approved_binding"),
    ("call-denied", "denied", "durable_approval_denied"),
    ("call-replan", "approved", "planned_write_reinvocation_required"),
    ("call-bm-resume", "approved", "prepared_business_model_resume"),
  ]
  assert all(approval.state == "decided" for approval in recap.approvals)
  assert all(approval.approval_id is None for approval in recap.approvals)
  assert all(approval.requested_at is None for approval in recap.approvals)
  assert all(approval.request_emitted_at_seq is None for approval in recap.approvals)
  assert all(approval.decided_at == 1.0 for approval in recap.approvals)
  assert event_from_dict(event_to_dict(recap)) == recap


def test_recap_keeps_pending_request_then_folds_its_later_decision() -> None:
  approval_id = "e5058f2c-d5fc-4630-89aa-d94e2f2913aa"
  request = {
    "type": "tool_approval_request",
    "approval_id": approval_id,
    "tool_call_id": "call_m7rb8fso",
    "tool_name": "code_execute",
    "nonce": "request-nonce",
    "tool_input": {"code": "private tool input"},
    "resolved_qualifier": "kernel",
    "reason": "Kernel execution needs approval",
    "allow_persistent_approval": False,
    "ts": 1001.25,
  }
  # Exercise the public event schema before the terminal recap consumes it.
  request_wire = event_to_dict(event_from_dict(request))
  assert request_wire["approval_id"] == approval_id
  event_log = EventLog(
    session_id="session-park",
    first_seq=24,
    defer_terminal_close=True,
  )
  event_log.append(request_wire)

  emit_recap_then_terminal(
    event_log,
    {"type": "stream_complete", "usage": {}},
    session_id="session-park",
    started_at=1000.0,
  )

  assert [entry.event["type"] for entry in event_log.entries] == [
    "tool_approval_request", "session_recap", "stream_complete",
  ]
  pending = event_from_dict(event_log.entries[1].event)
  assert isinstance(pending, SessionRecapEvent)
  assert len(pending.approvals) == 1
  approval = pending.approvals[0]
  assert (approval.approval_id, approval.tool_call_id, approval.tool_name) == (
    approval_id, "call_m7rb8fso", "code_execute",
  )
  assert approval.state == "pending"
  assert approval.outcome is None
  assert approval.decision_source is None
  assert approval.allow_tool_type_applied is None
  assert approval.requested_at == 1001.25
  assert approval.decided_at is None
  assert approval.request_emitted_at_seq == 24
  assert approval.decision_emitted_at_seq is None
  assert approval.emitted_at_seq == 24
  assert approval.ts == 1001.25
  assert event_from_dict(event_to_dict(pending)) == pending

  event_log.append(event_to_dict(event_from_dict({
    "type": "tool_approval_decided",
    "approval_id": approval_id,
    "tool_call_id": "call_m7rb8fso",
    "tool_name": "code_execute",
    "outcome": "denied",
    "decision_source": "user_denied",
    "allow_tool_type_applied": False,
    "ts": 1004.5,
  })))
  decided = compute_recap(
    event_log, session_id="session-park", started_at=1000.0, trigger="explicit",
  )

  assert len(decided.approvals) == 1
  approval = decided.approvals[0]
  assert (approval.approval_id, approval.tool_call_id, approval.tool_name) == (
    approval_id, "call_m7rb8fso", "code_execute",
  )
  assert (approval.state, approval.outcome, approval.decision_source) == (
    "decided", "denied", "user_denied",
  )
  assert approval.allow_tool_type_applied is False
  assert approval.requested_at == 1001.25
  assert approval.decided_at == 1004.5
  assert approval.request_emitted_at_seq == 24
  assert approval.decision_emitted_at_seq == 27
  assert approval.emitted_at_seq == 27
  assert approval.ts == 1004.5
  assert event_from_dict(event_to_dict(decided)) == decided


def test_recap_preserves_distinct_approval_ids_for_the_same_call() -> None:
  requests = [
    {
      "type": "tool_approval_request",
      "approval_id": approval_id,
      "tool_call_id": call_id,
      "tool_name": tool_name,
      "nonce": f"nonce-{approval_id}",
      "tool_input": {},
      "ts": ts,
    }
    for approval_id, call_id, tool_name, ts in (
      ("approval-first", "call-reused", "code_execute", 10.0),
      ("approval-second", "call-reused", "code_execute", 11.0),
      ("approval-third", "call-other", "memory_write", 12.0),
    )
  ]
  recap = compute_recap_from_events(
    [*requests, {
      "type": "tool_approval_decided",
      "approval_id": "approval-first",
      "tool_call_id": "call-reused",
      "tool_name": "code_execute",
      "outcome": "approved",
      "decision_source": "user_approved",
      "allow_tool_type_applied": True,
      "ts": 13.0,
    }],
    session_id="session-multiple", started_at=9.0, trigger="explicit",
  )

  assert [
    (a.approval_id, a.tool_call_id, a.state, a.outcome, a.requested_at, a.decided_at)
    for a in recap.approvals
  ] == [
    ("approval-first", "call-reused", "decided", "approved", 10.0, 13.0),
    ("approval-second", "call-reused", "pending", None, 11.0, None),
    ("approval-third", "call-other", "pending", None, 12.0, None),
  ]
  assert recap.failures == []
  assert event_from_dict(event_to_dict(recap)) == recap


@pytest.mark.parametrize(("request_id", "decision_id"), [
  ("approval-raised", None),
  (None, "approval-raised"),
  (None, None),
])
def test_recap_associates_historical_records_with_an_absent_approval_id(
  request_id: str | None, decision_id: str | None,
) -> None:
  recap = compute_recap_from_events(
    [{
      "type": "tool_approval_request",
      "approval_id": request_id,
      "tool_call_id": "call-historical",
      "tool_name": "run_bash",
      "nonce": "nonce-historical",
      "tool_input": {},
      "ts": 10.0,
    }, {
      "type": "tool_approval_decided",
      "approval_id": decision_id,
      "tool_call_id": "call-historical",
      "tool_name": "run_bash",
      "outcome": "approved",
      "decision_source": "user_approved",
      "allow_tool_type_applied": False,
      "ts": 11.0,
    }],
    session_id="session-historical", started_at=9.0, trigger="explicit",
  )

  assert len(recap.approvals) == 1
  approval = recap.approvals[0]
  assert approval.approval_id == (decision_id if decision_id is not None else request_id)
  assert approval.state == "decided"
  assert approval.requested_at == 10.0
  assert approval.decided_at == 11.0
  assert event_from_dict(event_to_dict(recap)) == recap


@pytest.mark.parametrize(("event_type", "patch"), [
  ("tool_approval_request", {"approval_id": True}),
  ("tool_approval_request", {"tool_call_id": 7}),
  ("tool_approval_request", {"tool_input": "DO_NOT_EXPOSE_PRIVATE_INPUT"}),
  ("tool_approval_decided", {"approval_id": 42}),
  ("tool_approval_decided", {"tool_name": False}),
  ("tool_approval_decided", {"outcome": "DO_NOT_EXPOSE_PRIVATE_INPUT"}),
  ("tool_approval_decided", {"decision_source": {"DO_NOT_EXPOSE_PRIVATE_INPUT": 1}}),
  ("tool_approval_decided", {"ts": "DO_NOT_EXPOSE_PRIVATE_INPUT"}),
])
def test_unreadable_approval_is_a_finding_not_a_missing_terminal_recap(
  event_type: str, patch: dict[str, Any],
) -> None:
  event_log = EventLog(session_id="session-unreadable", first_seq=41)
  malformed = {
    "type": event_type,
    "approval_id": "approval-malformed",
    "tool_call_id": "call-malformed",
    "tool_name": "code_execute",
    "nonce": "private-nonce",
    "tool_input": {"code": "DO_NOT_EXPOSE_PRIVATE_INPUT"},
    "outcome": "denied",
    "decision_source": "user_denied",
    "allow_tool_type_applied": False,
    "ts": 10.0,
    **patch,
  }
  source = event_log.append(malformed)
  assert source is not None

  emit_recap_then_terminal(
    event_log,
    {"type": "stream_complete", "usage": {}},
    session_id="session-unreadable",
    started_at=9.0,
  )

  assert [entry.event["type"] for entry in event_log.entries] == [
    event_type, "session_recap", "stream_complete",
  ]
  recap = event_from_dict(event_log.entries[1].event)
  assert isinstance(recap, SessionRecapEvent)
  assert recap.approvals == []
  assert recap.failures == [RecapFailure(
    failure_type="approval_record_unreadable",
    detail=f"{event_type} at seq 41: approval projection unreadable",
    emitted_at_seq=41,
    ts=source.timestamp,
  )]
  assert "DO_NOT_EXPOSE_PRIVATE_INPUT" not in json.dumps(event_to_dict(recap))
  assert "private-nonce" not in json.dumps(event_to_dict(recap))
  assert event_from_dict(event_to_dict(recap)) == recap

  restored = compute_recap_from_events(
    [malformed], session_id="session-unreadable", started_at=9.0, trigger="explicit",
  )
  assert restored.approvals == []
  assert restored.failures[0].failure_type == "approval_record_unreadable"
  assert restored.failures[0].emitted_at_seq == 1


def test_unreadable_decision_does_not_erase_its_pending_request() -> None:
  recap = compute_recap_from_events(
    [{
      "type": "tool_approval_request",
      "approval_id": "approval-pending",
      "tool_call_id": "call-pending",
      "tool_name": "code_execute",
      "nonce": "pending-nonce",
      "tool_input": {},
      "ts": 10.0,
    }, {
      "type": "tool_approval_decided",
      "approval_id": False,
      "tool_call_id": "call-pending",
      "tool_name": "code_execute",
      "outcome": "denied",
      "decision_source": "user_denied",
      "allow_tool_type_applied": False,
      "ts": 11.0,
    }],
    session_id="session-pending", started_at=9.0, trigger="explicit",
  )

  assert len(recap.approvals) == 1
  assert recap.approvals[0].approval_id == "approval-pending"
  assert recap.approvals[0].state == "pending"
  assert recap.approvals[0].outcome is None
  assert recap.approvals[0].decided_at is None
  assert recap.failures[0].failure_type == "approval_record_unreadable"
  assert recap.failures[0].emitted_at_seq == 2



def test_compute_recap_consumes_the_canonical_tool_error_fold() -> None:
  event_log = EventLog(session_id="session-fold")
  event_log.append({
    "type": "tool_call_complete",
    "tool_call_id": "tool-success",
    "tool_name": "lookup",
    "is_error": False,
    "error": {"code": "diagnostic_only"},
    "semantic_error": {"code": "diagnostic_only"},
  })
  event_log.append({
    "type": "tool_call_complete",
    "tool_call_id": "tool-failure",
    "tool_name": "lookup",
    "is_error": True,
    "result": {"status": "success"},
  })

  recap = compute_recap(
    event_log,
    session_id="session-fold",
    started_at=1.0,
    trigger="turn_end",
  )

  assert recap.tool_calls_summary.successes == 1
  assert recap.tool_calls_summary.errors == 1


def test_compute_recap_carries_the_run_counts_other_owners_report() -> None:
  event_log = EventLog(session_id="session-counts")
  event_log.append({
    "type": "skill_run_started",
    "skill_run_id": "run-1",
    "skill": "dcf-relative-valuation",
    "lease_fence_bytes": 812,
  })
  event_log.append({"type": "approval_decision_sent", "decisions_sent": 1, "frame_bytes": 410})
  event_log.append({"type": "approval_decision_sent", "decisions_sent": 2, "frame_bytes": 388})
  event_log.append({
    "type": "learning_fork_launched",
    "in_flight": 2,
    "retained_bytes": 9000,
    "day_invocations": 3,
    "day_charged_microusd": 6_000_000,
  })
  event_log.append({"type": "fork_measurements", "turns": 4, "suffix_tokens": 25000})
  for index, tool_name in enumerate(
    ["mcp__model-engine__model_scenario", "model_sensitivity", "get_quote"]
  ):
    event_log.append({
      "type": "tool_call_start",
      "tool_call_id": f"call-{index}",
      "tool_name": tool_name,
    })

  recap = compute_recap(
    event_log,
    session_id="session-counts",
    started_at=1.0,
    trigger="turn_end",
  )

  assert recap.tool_calls_summary.measurements == {
    "lease_fence_bytes": 812,
    "decisions_sent": 2,
    "frame_bytes": 410,
    "in_flight": 2,
    "retained_bytes": 9000,
    "day_invocations": 3,
    "day_charged_microusd": 6_000_000,
    "turns": 4,
    "suffix_tokens": 25000,
    "model_calls": 2,
  }
  assert event_from_dict(event_to_dict(recap)) == recap
  assert fold_run_measurements([entry.event for entry in event_log.entries]) == {
    "lease_fence_bytes": 812,
    "decisions_sent": 2,
    "frame_bytes": 410,
    "in_flight": 2,
    "retained_bytes": 9000,
    "day_invocations": 3,
    "day_charged_microusd": 6_000_000,
    "turns": 4,
    "suffix_tokens": 25000,
  }


def test_emit_recap_then_terminal_orders_recap_before_stream_complete() -> None:
  event_log = EventLog(session_id="session-1")
  event_log.append(
    {
      "type": "artifact_ready",
      "artifact_id": "artifact-1",
      "skill": "html-artifact",
      "contract_name": "HtmlArtifact",
      "ticker": None,
      "artifact_path": "artifacts/research/html-artifact.json",
      "ts": 2.0,
    }
  )

  emit_recap_then_terminal(
    event_log,
    {"type": "stream_complete", "usage": {}},
    session_id="session-1",
    started_at=1.0,
  )

  entries = event_log.entries
  assert [entry.event["type"] for entry in entries] == ["artifact_ready", "session_recap", "stream_complete"]
  assert event_log.closed is True
  recap = event_from_dict(entries[1].event)
  assert isinstance(recap, SessionRecapEvent)
  assert recap.artifacts[0].artifact_id == "artifact-1"
  assert recap.seq_range == (1, 1)
  assert entries[1].event["seq_range"] == [1, 1]


def test_zero_usage_recap_is_exact_json_for_the_event_channel() -> None:
  from agent_gateway.autonomous_event_channel import _canonical_json_bytes

  event_log = EventLog(session_id="session-1")
  usage = SessionUsageSummary(
    user_id="7", session_id="session-1", request_id="request",
    input_tokens=0, output_tokens=0, cache_read_tokens=0,
    cache_creation_tokens=0, cost=0.0, turns=0, channel="cli",
    started_at=1.0, ended_at=2.0,
  )

  emit_recap_then_terminal(
    event_log,
    {"type": "stream_complete", "usage": {}},
    session_id="session-1",
    started_at=1.0,
    usage=usage,
  )

  recap = event_log.entries[0].event
  assert recap["type"] == "session_recap"
  assert recap["usage"]["usage_event_ids"] == []
  _canonical_json_bytes(recap, max_bytes=1_000_000)


def test_emit_recap_then_terminal_captures_terminal_error_as_pending_failure() -> None:
  event_log = EventLog(session_id="session-1")

  emit_recap_then_terminal(
    event_log,
    {"type": "error", "error": "provider failed", "ts": 4.0},
    session_id="session-1",
    started_at=1.0,
  )

  entries = event_log.entries
  assert [entry.event["type"] for entry in entries] == ["session_recap", "error"]
  recap = event_from_dict(entries[0].event)
  assert isinstance(recap, SessionRecapEvent)
  assert recap.failures[0].failure_type == "terminal_error"
  assert recap.failures[0].detail == "provider failed"
  assert recap.failures[0].emitted_at_seq == 2
  assert recap.seq_range == (1, 2)


def test_emit_recap_then_terminal_can_skip_recap_for_sub_agent_logs() -> None:
  event_log = EventLog(session_id="sub0:session-1")

  emit_recap_then_terminal(
    event_log,
    {"type": "stream_complete", "usage": {}},
    session_id="sub0:session-1",
    started_at=1.0,
    emit_recap=False,
  )

  assert [entry.event["type"] for entry in event_log.entries] == ["stream_complete"]


def test_emit_recap_then_terminal_respects_explicit_pending_failure_seq() -> None:
  event_log = EventLog(session_id="session-1")
  failure = RecapFailure(
    failure_type="soft_budget_abort",
    detail="kind=cost observed=1.5 threshold=1.0 grace_turns=2",
    emitted_at_seq=42,
    ts=5.0,
  )

  emit_recap_then_terminal(
    event_log,
    {"type": "stream_complete", "usage": {}},
    session_id="session-1",
    started_at=1.0,
    pending_failure=failure,
  )

  recap = event_from_dict(event_log.entries[0].event)
  assert isinstance(recap, SessionRecapEvent)
  assert recap.failures[0].emitted_at_seq == 42
  assert recap.seq_range == (1, 42)


def test_agent_runner_append_wraps_terminal_events_with_recap() -> None:
  event_log = EventLog(session_id="session-1")
  runner = AgentRunner.__new__(AgentRunner)
  runner._log = event_log
  runner._full_session_id = "session-1"
  runner._session_started_at = 1.0
  runner._emit_session_recap = True
  runner._secret_boundary = SecretBoundary()

  AgentRunner._append(runner, {"type": "stream_complete", "usage": {}})

  assert [entry.event["type"] for entry in event_log.entries] == ["session_recap", "stream_complete"]


def test_agent_runner_append_skips_recap_when_disabled() -> None:
  event_log = EventLog(session_id="sub0:session-1")
  runner = AgentRunner.__new__(AgentRunner)
  runner._log = event_log
  runner._full_session_id = "sub0:session-1"
  runner._session_started_at = 1.0
  runner._emit_session_recap = False

  AgentRunner._append(runner, {"type": "stream_complete", "usage": {}})

  assert [entry.event["type"] for entry in event_log.entries] == ["stream_complete"]




def test_sdk_runner_append_wraps_terminal_events_with_recap() -> None:
  event_log = EventLog(session_id="session-1")
  runner = AgentSDKRunner.__new__(AgentSDKRunner)
  runner._log = event_log
  runner._session_id = "session-1"
  runner._session_started_at = 1.0
  runner._emit_session_recap = True
  runner._secret_boundary = SecretBoundary()

  AgentSDKRunner._append(runner, {"type": "error", "error": "sdk failed"})

  assert [entry.event["type"] for entry in event_log.entries] == ["session_recap", "error"]


def _run(coro):
  return asyncio.run(coro)


class _NoopBuildRunner:
  async def run(
    self,
    *,
    messages: list[dict[str, object]],
    system_prompt: SystemPrompt | None = None,
  ) -> None:
    _ = messages, system_prompt


def _build_noop_runner(
  event_log: EventLog,
  session_id: str,
  started_at: float,
) -> _NoopBuildRunner:
  _ = event_log, session_id, started_at
  return _NoopBuildRunner()


def _make_recap_app(transcript_dir: Path | None = None):
  async def _build_chat_runtime(
    session,
    request,
    channel,
    auth_manager,
    *,
    storage_root: Path | None = None,
  ):
    _ = session, channel, auth_manager, storage_root
    return ChatRuntime(
      system_prompt="test",
      build_runner=_build_noop_runner,
      capability_execution=request.capability_execution,
    )

  return create_gateway_app(
    GatewayServerConfig(
      jwt_secret="session-recap-test-secret-0123456789",
      valid_api_keys={"gateway-key"},
      tenant_id="test-product",
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      build_chat_runtime=_build_chat_runtime,
      transcript_dir=transcript_dir,
    )
  )


async def _init_session(client: httpx.AsyncClient, *, user_id: str = "alice") -> dict[str, Any]:
  response = await client.post("/api/chat/init", json={"api_key": "gateway-key", "user_id": user_id})
  assert response.status_code == 200, response.text
  return response.json()


def _headers(session_info: dict[str, Any]) -> dict[str, str]:
  return {"Authorization": f"Bearer {session_info['session_token']}"}


def _attach_active_turn(session, *, closed: bool = False) -> SessionStream:
  event_log = EventLog(session_id=session.session_id)
  event_log.append(
    {
      "type": "artifact_ready",
      "artifact_id": "artifact-1",
      "skill": "html-artifact",
      "contract_name": "HtmlArtifact",
      "ticker": "PCTY",
      "artifact_path": "artifacts/research/PCTY/html-artifact.json",
      "ts": 2.0,
    }
  )
  if closed:
    event_log.append({"type": "stream_complete", "usage": {}, "ts": 3.0})
  active_turn = SessionStream(event_log=event_log, runner_task=None)
  reserve = session.reserve_turn("chat")
  assert isinstance(reserve, SlotReservedOutcome)
  session.attach_turn(reserve.claim, active_turn)
  return active_turn


def _attach_deferred_terminal_turn(session) -> SessionStream:
  event_log = EventLog(session_id=session.session_id, defer_terminal_close=True)
  event_log.append(
    {
      "type": "artifact_ready",
      "artifact_id": "artifact-1",
      "skill": "html-artifact",
      "contract_name": "HtmlArtifact",
      "artifact_path": "artifacts/research/PCTY/html-artifact.json",
      "ts": 2.0,
    }
  )
  event_log.append({"type": "stream_complete", "usage": {}, "ts": 3.0})
  active_turn = SessionStream(event_log=event_log, runner_task=None)
  reserve = session.reserve_turn("chat")
  assert isinstance(reserve, SlotReservedOutcome)
  session.attach_turn(reserve.claim, active_turn)
  return active_turn


def _transcript_events(transcript_dir: Path, session_id: str) -> list[dict[str, Any]]:
  path = transcript_dir / f"{session_id}.jsonl"
  if not path.exists():
    return []
  return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_transcript_event(transcript_dir: Path, session_id: str, event: dict[str, Any]) -> None:
  path = transcript_dir / f"{session_id}.jsonl"
  with open(path, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(event) + "\n")


def _usage_summary(session_id: str, *, request_id: str = "req-1") -> SessionUsageSummary:
  entry = INITIAL_MODEL_REGISTRY.require("anthropic.claude-opus-5")
  bind = CapabilityBind(
    schema_version="1.0",
    capability_id="session.driver",
    model_key=entry.key,
    provider=entry.provider,
    upstream_model=entry.upstream_model,
    adapter=entry.adapter,
    protocol_profile=entry.protocol_profile,
    route=entry.route,
    effort="high",
    credential_principal="user",
    credential_ref="test-user:anthropic",
    run_mode="interactive",
    registry_revision=INITIAL_MODEL_REGISTRY.revision,
    policy_revision=INITIAL_MODEL_SELECTION_POLICY.revision,
    selection_source="capability_default",
  )
  return SessionUsageSummary(
    user_id="alice",
    session_id=session_id,
    request_id=request_id,
    input_tokens=11,
    output_tokens=7,
    cache_read_tokens=0,
    cache_creation_tokens=0,
    cost=0.0123,
    turns=1,
    channel="excel",
    model=bind.upstream_model,
    provider=bind.provider,
    usage_event_count=1,
    usage_event_ids=(f"usage:{session_id}:{request_id}",),
    capability_bind=bind.to_json(),
    provider_reported_model="claude-opus-5-20260801",
    started_at=1.0,
    ended_at=2.0,
  )


def test_session_recap_usage_identity_survives_event_round_trip() -> None:
  usage = _usage_summary("session-identity")
  recap = compute_recap(
    EventLog(session_id="session-identity"),
    session_id="session-identity",
    started_at=1.0,
    trigger="explicit",
    usage=usage,
  )

  restored = event_from_dict(event_to_dict(recap))

  assert isinstance(restored, SessionRecapEvent)
  assert restored.usage is not None
  assert restored.usage.capability_bind == usage.capability_bind
  assert restored.usage.provider_reported_model == "claude-opus-5-20260801"
  assert restored.usage.capability_bind is not None
  assert {
    field: restored.usage.capability_bind[field]
    for field in (
      "capability_id",
      "model_key",
      "provider",
      "upstream_model",
    )
  } == {
    "capability_id": "session.driver",
    "model_key": "anthropic.claude-opus-5",
    "provider": "anthropic",
    "upstream_model": "claude-opus-5",
  }


def test_post_chat_recap_appends_to_open_event_log(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      active_turn = _attach_active_turn(session)
      session.cached_usage = _usage_summary(session.session_id)

      response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session.session_id, "scope": "active_turn"},
      )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["type"] == "session_recap"
    assert payload["trigger"] == "explicit"
    assert payload["usage"]["session_id"] == session.session_id
    assert [entry.event["type"] for entry in active_turn.event_log.entries] == [
      "artifact_ready",
      "session_recap",
    ]
    assert active_turn.transcript_written_seqs == {2}
    transcript_events = _transcript_events(tmp_path, session.session_id)
    assert [event["type"] for event in transcript_events] == ["session_recap"]
    assert transcript_events[0]["trigger"] == "explicit"
    assert transcript_events[0]["usage"]["session_id"] == session.session_id

  _run(case())


def test_post_chat_recap_closed_log_writes_transcript_only(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      active_turn = _attach_active_turn(session, closed=True)

      response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session.session_id, "scope": "active_turn"},
      )

    assert response.status_code == 200, response.text
    assert [entry.event["type"] for entry in active_turn.event_log.entries] == ["artifact_ready", "stream_complete"]
    transcript_events = _transcript_events(tmp_path, session.session_id)
    assert [event["type"] for event in transcript_events] == ["session_recap"]
    assert transcript_events[0]["trigger"] == "explicit"

  _run(case())


def test_post_chat_recap_deferred_post_terminal_writes_transcript_only(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      active_turn = _attach_deferred_terminal_turn(session)

      response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session.session_id, "scope": "active_turn"},
      )

    assert response.status_code == 200, response.text
    assert active_turn.event_log.closed is False
    assert [entry.event["type"] for entry in active_turn.event_log.entries] == [
      "artifact_ready",
      "stream_complete",
    ]
    assert [event["type"] for event in _transcript_events(tmp_path, session.session_id)] == ["session_recap"]

  _run(case())


def test_post_chat_recap_auth_scope_and_missing_active_turn_errors(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      alice = await _init_session(client, user_id="alice")
      bob = await _init_session(client, user_id="bob")

      missing_auth = await client.post("/api/chat/recap", json={"session_id": alice["session_id"]})
      assert missing_auth.status_code == 401

      wrong_session = await client.post(
        "/api/chat/recap",
        headers=_headers(bob),
        json={"session_id": alice["session_id"], "scope": "active_turn"},
      )
      assert wrong_session.status_code == 403

      no_active = await client.post(
        "/api/chat/recap",
        headers=_headers(alice),
        json={"session_id": alice["session_id"], "scope": "active_turn"},
      )
      assert no_active.status_code == 404

      session = app.state.auth.session_store.get_session(alice["session_id"])
      assert session is not None
      _attach_active_turn(session)

      cumulative = await client.post(
        "/api/chat/recap",
        headers=_headers(alice),
        json={"session_id": alice["session_id"], "scope": "session_cumulative"},
      )
      assert cumulative.status_code == 200
      assert cumulative.json()["type"] == "session_recap"

      invalid_scope = await client.post(
        "/api/chat/recap",
        headers=_headers(alice),
        json={"session_id": alice["session_id"], "scope": "unknown"},
      )
      assert invalid_scope.status_code == 400

  _run(case())


def test_post_chat_recap_session_cumulative_uses_transcript_without_active_turn(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session_id = session_info["session_id"]
      _append_transcript_event(
        tmp_path,
        session_id,
        {
          "type": "artifact_ready",
          "artifact_id": "artifact-old",
          "skill": "html-artifact",
          "contract_name": "HtmlArtifact",
          "artifact_path": "artifacts/research/MSFT/html-artifact.json",
          "ts": 2.0,
        },
      )
      _append_transcript_event(
        tmp_path,
        session_id,
        {
          "type": "session_recap",
          "session_id": session_id,
          "seq_range": [1, 1],
          "trigger": "explicit",
          "ts": 3.0,
        },
      )

      response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session_id, "scope": "session_cumulative"},
      )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["type"] == "session_recap"
    assert payload["seq_range"] == [1, 1]
    assert [artifact["artifact_id"] for artifact in payload["artifacts"]] == ["artifact-old"]
    assert [event["type"] for event in _transcript_events(tmp_path, session_id)] == [
      "artifact_ready",
      "session_recap",
      "session_recap",
    ]

  _run(case())


def test_post_chat_recap_session_cumulative_includes_unwritten_active_turn(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      _append_transcript_event(
        tmp_path,
        session.session_id,
        {
          "type": "artifact_ready",
          "artifact_id": "artifact-old",
          "skill": "html-artifact",
          "contract_name": "HtmlArtifact",
          "artifact_path": "artifacts/research/MSFT/html-artifact.json",
          "ts": 2.0,
        },
      )
      active_turn = _attach_active_turn(session)

      response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session.session_id, "scope": "session_cumulative"},
      )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["seq_range"] == [1, 2]
    assert [artifact["artifact_id"] for artifact in payload["artifacts"]] == ["artifact-old", "artifact-1"]
    assert [entry.event["type"] for entry in active_turn.event_log.entries] == [
      "artifact_ready",
      "session_recap",
    ]
    assert active_turn.transcript_written_seqs == {1, 2}
    assert [event["type"] for event in _transcript_events(tmp_path, session.session_id)] == [
      "artifact_ready",
      "artifact_ready",
      "session_recap",
    ]

  _run(case())


def test_post_chat_recap_session_cumulative_flushes_closed_active_turn(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      active_turn = _attach_active_turn(session, closed=True)

      response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session.session_id, "scope": "session_cumulative"},
      )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["seq_range"] == [1, 2]
    assert active_turn.transcript_written_seqs == {1, 2}
    assert [event["type"] for event in _transcript_events(tmp_path, session.session_id)] == [
      "artifact_ready",
      "stream_complete",
      "session_recap",
    ]

  _run(case())


def test_post_chat_recap_session_cumulative_deferred_post_terminal_is_transcript_only(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      active_turn = _attach_deferred_terminal_turn(session)

      response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session.session_id, "scope": "session_cumulative"},
      )

    assert response.status_code == 200, response.text
    assert active_turn.event_log.closed is False
    assert [entry.event["type"] for entry in active_turn.event_log.entries] == [
      "artifact_ready",
      "stream_complete",
    ]
    assert [event["type"] for event in _transcript_events(tmp_path, session.session_id)] == [
      "artifact_ready",
      "stream_complete",
      "session_recap",
    ]

  _run(case())


def test_session_gc_writes_recap_transcript(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      _attach_active_turn(session)
      session.cached_usage = _usage_summary(session.session_id)

      await app.state.auth.session_store.expire_session_async(session.session_id)

    transcript_events = _transcript_events(tmp_path, session.session_id)
    assert [event["type"] for event in transcript_events] == ["session_recap"]
    assert transcript_events[0]["trigger"] == "session_gc"
    assert transcript_events[0]["usage"]["session_id"] == session.session_id
    assert session.active_turn is None

  _run(case())


def test_session_gc_without_active_turn_is_noop(tmp_path: Path) -> None:
  async def case() -> None:
    app = _make_recap_app(tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      await app.state.auth.session_store.expire_session_async(session.session_id)

    assert _transcript_events(tmp_path, session.session_id) == []

  _run(case())


class _UsageClient:
  pass


class _UsageProvider(ModelProvider):
  name = "anthropic"

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    _ = config
    return True

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = config, timeout
    return _UsageClient()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = client, timeout

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(
      id=model,
      provider=self.name,
      supports_thinking=True,
      max_output_tokens=16_384,
    )

  def build_request_params(
    self,
    *,
    model: str,
    messages: list[dict[str, Any]],
    system_prompt: str | list[tuple[str, bool]] | None,
    tools: list[dict[str, Any]],
    max_tokens: int,
    **kwargs: Any,
  ) -> dict[str, Any]:
    _ = model, messages, system_prompt, tools, max_tokens, kwargs
    return {}

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = client, params
    yield StreamEvent(type="message_start", input_tokens=3)
    yield StreamEvent(type="text_delta", text="done")
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "done"})
    yield StreamEvent(type="usage_update", output_tokens=5)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


def test_create_agent_usage_summary_populates_cached_usage_without_observer() -> None:
  async def case() -> None:
    app = create_agent(
      "test",
      provider=_UsageProvider(),
      model_key="anthropic.claude-opus-5-5",
      valid_api_keys={"gateway-key"},
      jwt_secret="session-recap-create-agent-secret-0123456789",
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(
        session_info["session_id"]
      )
      assert session is not None
      session.model_entitled_capabilities = frozenset({"session.driver"})
      session.model_entitled_keys = frozenset({
        "anthropic.claude-opus-5-5"
      })
      session_info["session_token"] = app.state.auth.issue_token(session)
      async with client.stream(
        "POST",
        "/api/chat",
        headers=_headers(session_info),
        json={
          "messages": [{"role": "user", "content": "hello"}],
          "user_id": "alice",
          "context": {},
        },
      ) as response:
        if response.status_code != 200:
          await response.aread()
        assert response.status_code == 200, response.text
        async for _line in response.aiter_lines():
          pass

      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      assert session.cached_usage is not None
      assert session.cached_usage.session_id == session.session_id

      recap_response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session.session_id, "scope": "active_turn"},
      )

    assert recap_response.status_code == 200, recap_response.text
    assert recap_response.json()["usage"]["session_id"] == session_info["session_id"]

  _run(case())


def test_create_agent_recap_keeps_delegated_child_tree_total_while_row_summary_stays_root_only(
  monkeypatch: Any,
) -> None:
  from dataclasses import replace
  import agent_gateway.easy as easy_mod
  from hank_model_transport.multi_user.billing import UsageEvent, _UsageAggregator

  row_summaries: list[SessionUsageSummary] = []
  runner_holder: list[Any] = [None]
  real_runner = easy_mod.AgentRunner

  def _capturing_runner(*args: Any, **kwargs: Any):
    runner = real_runner(*args, **kwargs)
    runner_holder[0] = runner
    return runner

  monkeypatch.setattr(easy_mod, "AgentRunner", _capturing_runner)

  async def _on_usage(event: UsageEvent) -> None:
    runner = runner_holder[0]
    assert runner is not None
    child = _UsageAggregator(
      user_id=event.user_id,
      session_id=f"sub0:{event.session_id}",
      request_id=event.request_id,
      channel=event.channel,
      parent=runner._aggregator,
    )
    await child.record(
      replace(
        event,
        session_id=f"sub0:{event.session_id}",
        input_tokens=100,
      )
    )

  async def case() -> None:
    app = create_agent(
      "test",
      provider=_UsageProvider(),
      model_key="anthropic.claude-opus-5-5",
      valid_api_keys={"gateway-key"},
      jwt_secret="session-recap-create-agent-secret-0123456789",
      on_usage=_on_usage,
      on_session_summary=row_summaries.append,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      session.model_entitled_capabilities = frozenset({"session.driver"})
      session.model_entitled_keys = frozenset({"anthropic.claude-opus-5-5"})
      session_info["session_token"] = app.state.auth.issue_token(session)
      async with client.stream(
        "POST",
        "/api/chat",
        headers=_headers(session_info),
        json={"messages": [{"role": "user", "content": "hello"}], "user_id": "alice", "context": {}},
      ) as response:
        assert response.status_code == 200
        async for _ in response.aiter_lines():
          pass

      recap_response = await client.post(
        "/api/chat/recap",
        headers=_headers(session_info),
        json={"session_id": session_info["session_id"], "scope": "active_turn"},
      )

    assert len(row_summaries) == 1
    assert row_summaries[0].input_tokens == 3
    assert row_summaries[0].turns == 1
    assert recap_response.status_code == 200, recap_response.text
    recap_usage = recap_response.json()["usage"]
    assert recap_usage["input_tokens"] == 103
    assert recap_usage["turns"] == 2

  _run(case())
