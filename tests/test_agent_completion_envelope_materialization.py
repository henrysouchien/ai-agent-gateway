# ruff: noqa: E402

from __future__ import annotations
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
from gateway_test_support.run_context_test_support import run_context_for_test
from agent_gateway.registry_scope import NoRegistryScope

import asyncio
import hashlib
import html
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import JsonValue, ValidationError


ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.agent_session_log import (
  AgentSessionLog,
  IdempotentEventConflictError,
)
from agent_gateway.events import AgentCompletionEvent, event_from_dict, event_to_dict
from agent_gateway.event_log import EventLog
from agent_gateway.runner import AgentRunner
from agent_gateway.final_narrative_artifact import publish_final_narrative
from agent_gateway.sub_agent_result_contract import (
  TERMINAL_TOOL_RESULT_RETURN_CONTRACT,
  canonical_projection,
  report_contract_ref,
  terminal_narrative_content_handle,
)
from agent_gateway.runner_background_tasks import (
  DEFAULT_PARENT_RESULT_MAX_INLINE_BYTES,
  ParentResultMaterializationError,
  agent_completion_notification,
  agent_completion_message_id,
  build_agent_completion_envelope,
  ordinary_parent_result_policy,
)
from agent_gateway.runner_background_lifecycle import (
  RunnerBackgroundLifecycleMixin,
)
from agent_gateway.task_registry import (
  TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES,
  TaskEntry,
  TaskRegistry,
  TaskState,
)
from agent_gateway.runner_run_loop import _agent_completion_contract_error
from agent_gateway.mcp_client import McpClientManager
from agent_gateway.tool_dispatcher import ToolDispatcher, ToolResult
from agent_workflow_contracts import (
  ActivityHandle,
  AgentCompletionEnvelope,
  AgentOperationRef,
  AnalyticalOutcome,
  AttemptRef,
  AuthoredSummaryWithResultHandle,
  CanonicalProjection,
  ChildEvidenceProjection,
  ContentHandle,
  ContentReadGrant,
  ContractRef,
  EvidenceObservation,
  ExecutionSettlement,
  NamedArtifact,
  ObservedSourceEvidenceRef,
  OrdinaryDelegationTaskRef,
  ParentResultPolicy,
  ProjectionInline,
  ResultHandle,
  TaskObservation,
  TaskResult,
  TaskResultProvenance,
  TaskResultValues,
  TerminalNarrativeInlineExact,
  TranscriptHandle,
  UsageObservation,
  WorkflowNodeTaskRef,
  canonical_json_bytes,
)
from gateway_test_support.capability_execution_test_support import stub_runner_capability_execution


def _digest(value: str) -> str:
  return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _contract(name: str) -> ContractRef:
  return ContractRef(
    namespace="agent-workflow",
    name=name,
    version="v1",
    digest=_digest(f"contract:{name}"),
  )


def _operation() -> AgentOperationRef:
  return AgentOperationRef(
    namespace="agent-workflow",
    name="research",
    version="v1",
    digest=_digest("operation:research"),
  )


def _text_handle(text: str) -> ContentHandle:
  encoded = text.encode("utf-8")
  digest = hashlib.sha256(encoded).hexdigest()
  return ContentHandle(
    content_id=f"sha256:{digest}",
    content_sha256=digest,
    content_bytes=len(encoded),
    content_chars=len(text),
    contract=_contract("terminal-narrative"),
    media_type="text/markdown; charset=utf-8",
    encoding="utf-8",
    retention="durable",
  )


def _ordinary_task() -> OrdinaryDelegationTaskRef:
  return OrdinaryDelegationTaskRef(
    delegation_id="delegation-1",
    operation=_operation(),
  )


def _attempt() -> AttemptRef:
  return AttemptRef(
    attempt_number=1,
    attempt_id="attempt-1",
    physical_task_id="bg-1",
  )


def _task_result(
  text: str,
  *,
  logical_task: OrdinaryDelegationTaskRef | WorkflowNodeTaskRef | None = None,
  projection: CanonicalProjection | None = None,
) -> TaskResult:
  narrative = _text_handle(text)
  return TaskResult(
    task_result_id="task-result-1",
    logical_task=logical_task or _ordinary_task(),
    attempt=_attempt(),
    execution=ExecutionSettlement(status="succeeded"),
    outcome=AnalyticalOutcome(
      disposition="complete",
      assessment_source="domain_tool",
    ),
    evidence=EvidenceObservation(),
    values=TaskResultValues(
      terminal_narrative=narrative,
      projection=projection,
    ),
    observation=TaskObservation(
      transcript=TranscriptHandle(
        kind="child_transcript",
        owner_id="bg-1",
      ),
      activity=ActivityHandle(
        kind="child_activity",
        owner_id="bg-1",
      ),
      usage=UsageObservation(output_tokens=10),
    ),
    provenance=TaskResultProvenance(
      admitted_task_digest=_digest("admitted"),
      model_bind_digest=_digest("model"),
      capability_binding_digest=_digest("capability"),
      tool_grant_digest=_digest("tools"),
    ),
  )


def _read_grant(source: ContentHandle) -> ContentReadGrant:
  return ContentReadGrant(
    grant_id=f"grant:{source.content_sha256}",
    content_id=source.content_id,
    scope="direct_parent",
    principal_id="parent-1",
  )


def test_direct_narrative_defaults_to_exact_terminal_message() -> None:
  text = "Complete child report, with no clipping."
  result = _task_result(text)
  policy = ordinary_parent_result_policy(result)

  envelope = build_agent_completion_envelope(
    result,
    policy=policy,
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )

  assert policy == ParentResultPolicy(
    preferred="terminal_narrative_inline_exact",
    max_inline_bytes=DEFAULT_PARENT_RESULT_MAX_INLINE_BYTES,
    on_overflow="result_handle",
  )
  materialization = envelope.parent_materialization
  assert isinstance(materialization, TerminalNarrativeInlineExact)
  assert materialization.kind == "terminal_narrative_inline_exact"
  assert materialization.content == text
  assert materialization.complete is True
  assert envelope.task_result_ref.task_result_id == result.task_result_id


def test_oversized_narrative_delivers_handle_without_reading_or_preview() -> None:
  text = "x" * 10_000
  result = _task_result(text)
  reader_called = False

  def reader(_result: TaskResult) -> str:
    nonlocal reader_called
    reader_called = True
    return text

  envelope = build_agent_completion_envelope(
    result,
    policy=ParentResultPolicy(
      preferred="terminal_narrative_inline_exact",
      max_inline_bytes=100,
      on_overflow="result_handle",
    ),
    terminal_narrative_reader=reader,
    read_grant_factory=_read_grant,
  )

  assert reader_called is False
  materialization = envelope.parent_materialization
  assert materialization is not None
  assert materialization.kind == "result_handle"
  assert materialization.source.content_chars == len(text)
  wire = envelope.model_dump(mode="json")
  assert "x" * 101 not in str(wire)
  assert "text_truncated" not in str(wire)


def test_overflow_uses_only_explicit_operation_authored_summary() -> None:
  text = "full canonical answer" * 100
  result = _task_result(text)
  envelope = build_agent_completion_envelope(
    result,
    policy=ParentResultPolicy(
      preferred="terminal_narrative_inline_exact",
      max_inline_bytes=64,
      on_overflow="authored_summary_with_result_handle",
    ),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
    authored_summary="Authored synthesis.",
  )
  materialization = envelope.parent_materialization
  assert isinstance(materialization, AuthoredSummaryWithResultHandle)
  assert materialization.kind == "authored_summary_with_result_handle"
  assert materialization.summary == "Authored synthesis."

  with pytest.raises(
    ParentResultMaterializationError,
    match="operation-authored summary",
  ):
    build_agent_completion_envelope(
      result,
      policy=ParentResultPolicy(
        preferred="terminal_narrative_inline_exact",
        max_inline_bytes=64,
        on_overflow="authored_summary_with_result_handle",
      ),
      terminal_narrative_reader=lambda _result: text,
      read_grant_factory=_read_grant,
    )


def test_projection_policy_preserves_exact_typed_value() -> None:
  value = {"coverage": "complete", "count": 2}
  raw = canonical_json_bytes(value)
  digest = hashlib.sha256(raw).hexdigest()
  contract = _contract("research-projection")
  projection = CanonicalProjection(
    contract=contract,
    content=ContentHandle(
      content_id=f"sha256:{digest}",
      content_sha256=digest,
      content_bytes=len(raw),
      content_chars=len(raw.decode("utf-8")),
      contract=contract,
      media_type="application/json",
      encoding="utf-8",
      retention="durable",
    ),
    inline_view=value,
  )
  result = _task_result("narrative remains canonical", projection=projection)

  envelope = build_agent_completion_envelope(
    result,
    policy=ParentResultPolicy(
      preferred="projection_inline",
      max_inline_bytes=1_000,
      on_overflow="fail",
    ),
    terminal_narrative_reader=lambda _result: "unused",
    read_grant_factory=_read_grant,
  )

  materialization = envelope.parent_materialization
  assert isinstance(materialization, ProjectionInline)
  assert materialization.kind == "projection_inline"
  assert materialization.value == value


def _projection_only_result() -> tuple[TaskResult, JsonValue]:
  value: JsonValue = {
    "tool_name": "fms_propose_demo",
    "result": {"status": "staged", "proposal_id": "proposal-1"},
  }
  raw = canonical_json_bytes(value)
  digest = hashlib.sha256(raw).hexdigest()
  contract = _contract("terminal-tool-result")
  projection = CanonicalProjection(
    contract=contract,
    content=ContentHandle(
      content_id=f"sha256:{digest}",
      content_sha256=digest,
      content_bytes=len(raw),
      content_chars=len(raw.decode("utf-8")),
      contract=contract,
      media_type="application/json",
      encoding="utf-8",
      retention="durable",
    ),
    inline_view=value,
  )
  payload = _task_result("placeholder").model_dump(mode="json")
  payload["values"] = {
    "terminal_narrative": None,
    "projection": projection.model_dump(mode="json"),
    "artifacts": [],
  }
  return TaskResult.model_validate(payload), value


def test_projection_only_result_derives_inline_parent_delivery() -> None:
  result, value = _projection_only_result()
  policy = ordinary_parent_result_policy(result)

  envelope = build_agent_completion_envelope(
    result,
    policy=policy,
    terminal_narrative_reader=lambda _result: "must not be read",
    read_grant_factory=_read_grant,
  )

  assert policy.preferred == "projection_inline"
  materialization = envelope.parent_materialization
  assert isinstance(materialization, ProjectionInline)
  assert materialization.kind == "projection_inline"
  assert materialization.value == value


@pytest.mark.asyncio
@pytest.mark.parametrize(
  "policy",
  [
    None,
    ParentResultPolicy(
      preferred="result_handle",
      max_inline_bytes=1,
      on_overflow="result_handle",
    ),
  ],
  ids=["derived_projection", "explicit_result_handle"],
)
async def test_background_completion_honors_projection_result_policy(
  tmp_path: Path,
  policy: ParentResultPolicy | None,
) -> None:
  class _Harness(RunnerBackgroundLifecycleMixin):
    def __init__(self) -> None:
      self._journal = AgentSessionLog(tmp_path / "session.jsonl")
      self._agent_session_log = self._journal
      self._workspace_dir = str(tmp_path)
      self._runner_id = "parent-runner"

    async def _append_durable_event(self, event: dict[str, object]) -> object:
      return await self._journal.append(event)

  result, value = _projection_only_result()
  assert len(canonical_json_bytes(value)) == 88
  entry = TaskEntry(
    task_id=result.attempt.physical_task_id,
    task_type="background_agent",
    task_result=result,
    result=result.model_dump(mode="json"),
    parent_result_policy=policy,
  )

  runner = _Harness()
  prior_events, _ = await runner._journal.query(event_types={"agent_completion"})
  assert prior_events == []
  await runner._ensure_agent_completion_published(entry)

  assert entry.completion_envelope is not None
  materialization = entry.completion_envelope.parent_materialization
  if policy is None:
    assert isinstance(materialization, ProjectionInline)
    assert materialization.kind == "projection_inline"
    assert materialization.value == value
  else:
    assert isinstance(materialization, ResultHandle)
    assert materialization.kind == "result_handle"
    assert result.values.projection is not None
    assert materialization.source == result.values.projection.content
    assert materialization.read_grant.principal_id == "parent-runner"
  events, _ = await runner._journal.query(event_types={"agent_completion"})
  assert len(events) == 1
  assert events[0].event["envelope"] == entry.completion_envelope.model_dump(mode="json")


@pytest.mark.asyncio
async def test_background_completion_publishes_projection_without_workspace(
  tmp_path: Path,
) -> None:
  class _Harness(RunnerBackgroundLifecycleMixin):
    def __init__(self) -> None:
      self._journal = AgentSessionLog(tmp_path / "session.jsonl")
      self._agent_session_log = self._journal
      self._workspace_dir = None
      self._runner_id = "parent-runner"

    async def _append_durable_event(self, event: dict[str, object]) -> object:
      return await self._journal.append(event)

  result, value = _projection_only_result()
  entry = TaskEntry(
    task_id=result.attempt.physical_task_id,
    task_type="background_agent",
    task_result=result,
    result=result.model_dump(mode="json"),
  )

  await _Harness()._ensure_agent_completion_published(entry)

  assert entry.completion_envelope is not None
  materialization = entry.completion_envelope.parent_materialization
  assert isinstance(materialization, ProjectionInline)
  assert materialization.kind == "projection_inline"
  assert materialization.value == value


@pytest.mark.asyncio
async def test_background_terminal_settlement_without_content_survives_replay(
  tmp_path: Path,
) -> None:
  class _Harness(RunnerBackgroundLifecycleMixin):
    def __init__(self) -> None:
      self._journal = AgentSessionLog(tmp_path / "session.jsonl")
      self._agent_session_log = self._journal
      self._workspace_dir = None
      self._runner_id = "parent-runner"

    async def _append_durable_event(self, event: dict[str, object]) -> object:
      return await self._journal.append(event)

  payload = _task_result("unpublished").model_dump(mode="json")
  payload["execution"] = {
    "status": "cancelled",
    "terminal_reason": "cancelled: user stopped the child",
  }
  payload["values"] = {}
  payload["outcome"] = None
  result = TaskResult.model_validate(payload)
  entry = TaskEntry(
    task_id=result.attempt.physical_task_id,
    task_type="background_agent",
    task_result=result,
    result=result.model_dump(mode="json"),
  )
  runner = _Harness()
  await runner._ensure_agent_completion_published(entry)
  envelope = entry.completion_envelope
  assert envelope is not None
  assert envelope.parent_materialization is None
  assert envelope.settlement_projection.execution_status == "cancelled"
  terminal_reason = result.execution.terminal_reason
  assert terminal_reason is not None
  assert envelope.settlement_projection.terminal_reason == terminal_reason

  notification = agent_completion_notification(entry, envelope, timestamp=1.0)
  assert notification.inline_payload()[1] is None
  assert terminal_reason in notification.format_xml()
  assert notification.payload["parent_materialization"] is None
  entry.completion_envelope = None
  await _Harness()._ensure_agent_completion_published(entry)
  assert entry.completion_envelope == envelope
  events, _ = await runner._journal.query(event_types={"agent_completion"})
  assert len(events) == 1


@pytest.mark.asyncio
async def test_pre_reason_failed_completion_replays_published_bytes(
  tmp_path: Path,
) -> None:
  class _Harness(RunnerBackgroundLifecycleMixin):
    def __init__(self) -> None:
      self._journal = AgentSessionLog(tmp_path / "session.jsonl")
      self._agent_session_log = self._journal
      self._workspace_dir = str(tmp_path)
      self._runner_id = "parent-runner"

    async def _append_durable_event(self, event: dict[str, object]) -> object:
      return await self._journal.append(event)

  text = "STATUS: BLOCKED"
  payload = _task_result(text).model_dump(mode="json")
  payload["execution"] = {
    "status": "failed",
    "terminal_reason": "required tool fms_report_build_model was not invoked",
  }
  payload["values"]["terminal_narrative"] = terminal_narrative_content_handle(
    publish_final_narrative(
      workspace_dir=tmp_path,
      sub_agent_id="bg-1",
      terminal_event_seq=1,
      text=text,
    )
  ).model_dump(mode="json")
  result = TaskResult.model_validate(payload)
  envelope_payload = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  ).model_dump(mode="json")
  # Historical durable publication predates terminal_reason in the projection.
  del envelope_payload["settlement_projection"]["terminal_reason"]
  envelope = AgentCompletionEnvelope.model_validate(envelope_payload)
  event = event_to_dict(AgentCompletionEvent(
    task_id=result.attempt.physical_task_id,
    envelope=envelope,
    ts=1.0,
  ))
  runner = _Harness()
  published = await runner._journal.append(event)
  entry = TaskEntry(
    task_id=result.attempt.physical_task_id,
    task_type="background_agent",
    task_result=result,
    result=result.model_dump(mode="json"),
  )

  await runner._ensure_agent_completion_published(entry)

  assert entry.completion_envelope is not None
  assert canonical_json_bytes(entry.completion_envelope.model_dump(mode="json")) == (
    canonical_json_bytes(envelope_payload)
  )
  stored, _ = await runner._journal.query(event_types={"agent_completion"})
  assert [row.event for row in stored] == [published.event]
  runner._workspace_dir = None
  entry.completion_envelope = None
  await runner._ensure_agent_completion_published(entry)
  assert entry.completion_envelope is not None
  assert canonical_json_bytes(entry.completion_envelope.model_dump(mode="json")) == (
    canonical_json_bytes(envelope_payload)
  )


@pytest.mark.asyncio
@pytest.mark.parametrize("reason_unit", ["x", '\u754c&"\n'])
async def test_long_failure_reason_still_queues_completion(
  tmp_path: Path,
  reason_unit: str,
) -> None:
  class _NoDispatchDispatcher(ToolDispatcher):
    async def dispatch(self, *args: object, **kwargs: object) -> ToolResult:
      raise AssertionError("settlement does not dispatch tools")
  _dispatcher_execution_557 = stub_runner_capability_execution(
        provider=SimpleNamespace(name="anthropic"),
        model="claude-sonnet-4-6",
        effort="none",
      )

  runner = AgentRunner(
    event_log=EventLog(),
    dispatcher=_NoDispatchDispatcher(
      capability_bind=_dispatcher_execution_557.bind,
      run_context=run_context_for_test(registry_scope=NoRegistryScope()),
      mcp_client=McpClientManager(config_path=None),
      local_tool_handlers={},
      event_log=EventLog(),
      session_id="parent-session",
    ),
    session_id="parent-session",
    user_id="test-user",
    billing_mode="byok",
    rate_table_version="test",
    capability_execution=_dispatcher_execution_557,
    agent_session_log=AgentSessionLog(tmp_path / "session.jsonl"),
  )
  runner._runner_id = "parent-runner"
  reason = ("remote failure: " + reason_unit * 40_000).strip()
  payload = _task_result("unpublished").model_dump(mode="json")
  payload["execution"] = {"status": "failed", "terminal_reason": reason}
  payload["values"] = {}
  payload["outcome"] = None
  result = TaskResult.model_validate(payload)
  entry = runner._task_registry.register(
    "background_agent",
    task_id=result.attempt.physical_task_id,
  )
  entry.task_result = result
  runner._task_registry.transition(entry.task_id, TaskState.RUNNING)

  await runner._finalize_background_agent(
    entry,
    final_state=TaskState.FAILED,
    result=result.model_dump(mode="json"),
    error=None,
  )

  assert entry.state == TaskState.FAILED
  notifications = runner._notification_queue.peek()
  assert len(notifications) == 1
  notification = notifications[0]
  payload_json, omission_reason = notification.inline_payload()
  assert omission_reason is None
  assert payload_json is not None
  assert len(html.escape(payload_json).encode("utf-8")) <= (
    TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES
  )
  projected_reason = notification.payload["settlement_projection"]["terminal_reason"]
  assert projected_reason.endswith("...[truncated]")
  assert reason.startswith(projected_reason.removesuffix("...[truncated]"))
  assert entry.task_result.execution.terminal_reason == reason
  assert entry.completion_envelope is not None
  assert notification.payload == entry.completion_envelope.model_dump(mode="json")
  await runner._finalize_background_agent(
    entry,
    final_state=TaskState.FAILED,
    result=result.model_dump(mode="json"),
    error=None,
  )
  assert runner._notification_queue.pending_count == 1


def test_completion_identity_is_stable_and_event_round_trips() -> None:
  text = "Exact result"
  result = _task_result(text)
  envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )
  assert envelope.message_id == agent_completion_message_id(result)
  assert agent_completion_message_id(result) == agent_completion_message_id(result)

  event = AgentCompletionEvent(task_id="bg-1", envelope=envelope, ts=123.5)
  payload = event_to_dict(event)
  assert event_from_dict(payload) == event
  assert payload["event_id"] == event.event_id
  assert payload["fingerprint"] == event.fingerprint
  assert payload["envelope"]["message_id"] == envelope.message_id
  with pytest.raises(ValueError, match="fingerprint conflicts"):
    event_from_dict({**payload, "fingerprint": _digest("conflict")})
  with pytest.raises(ValueError, match="event_id conflicts"):
    event_from_dict({key: value for key, value in payload.items() if key != "event_id"})

  notification = agent_completion_notification(
    SimpleNamespace(
      task_id="bg-1",
      agent_name="researcher",
      notification_generation=1,
      metadata={},
    ),
    envelope,
    timestamp=123.5,
  )
  assert notification.inline_payload()[1] is None
  assert notification.payload == envelope.model_dump(mode="json")


@pytest.mark.asyncio
async def test_agent_completion_append_is_atomic_idempotent_and_fail_closed(
  tmp_path: Path,
) -> None:
  text = "Exact result"
  result = _task_result(text)
  envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )
  first = event_to_dict(AgentCompletionEvent(
    task_id="bg-1",
    envelope=envelope,
    ts=123.5,
  ))
  replay = event_to_dict(AgentCompletionEvent(
    task_id="bg-1",
    envelope=envelope,
    ts=124.5,
  ))
  session_path = tmp_path / "session.jsonl"
  session_log = AgentSessionLog(session_path)
  competing_writer = AgentSessionLog(session_path)

  accepted = await asyncio.gather(
    session_log.append(first),
    competing_writer.append(replay),
  )
  assert [entry.seq for entry in accepted] == [1, 1]
  stored, _ = await session_log.query(event_types={"agent_completion"})
  assert len(stored) == 1

  other_text = "Conflicting result"
  other_result = _task_result(other_text)
  other_envelope = build_agent_completion_envelope(
    other_result,
    policy=ordinary_parent_result_policy(other_result),
    terminal_narrative_reader=lambda _result: other_text,
    read_grant_factory=_read_grant,
  )
  conflict = event_to_dict(AgentCompletionEvent(
    task_id="bg-1",
    envelope=other_envelope,
    ts=125.5,
  ))
  assert conflict["event_id"] == first["event_id"]
  assert conflict["fingerprint"] != first["fingerprint"]
  with pytest.raises(IdempotentEventConflictError, match="conflicts"):
    await session_log.append(conflict)


def test_workflow_node_result_cannot_enter_direct_parent_completion() -> None:
  workflow_task = WorkflowNodeTaskRef(
    workflow_run_id="workflow-1",
    plan_id="plan-1",
    phase_number=1,
    revision=1,
    node_id="research",
    operation=_operation(),
  )
  result = _task_result("workflow child report", logical_task=workflow_task)

  with pytest.raises(
    ParentResultMaterializationError,
    match="workflow aggregation",
  ):
    build_agent_completion_envelope(
      result,
      policy=ParentResultPolicy(
        preferred="terminal_narrative_inline_exact",
        max_inline_bytes=1_000,
        on_overflow="result_handle",
      ),
      terminal_narrative_reader=lambda _result: "workflow child report",
      read_grant_factory=_read_grant,
    )


def test_artifact_only_result_does_not_emit_an_unreadable_handle() -> None:
  result_payload = _task_result("placeholder").model_dump(mode="json")
  artifact = _text_handle("artifact bytes")
  result_payload["values"] = {
    "terminal_narrative": None,
    "projection": None,
    "artifacts": [
      NamedArtifact(name="primary", content=artifact).model_dump(mode="json")
    ],
  }
  result = TaskResult.model_validate(result_payload)

  with pytest.raises(
    ParentResultMaterializationError,
    match="artifact-only result content has no registered direct-parent reader",
  ):
    build_agent_completion_envelope(
      result,
      policy=ParentResultPolicy(
        preferred="result_handle",
        max_inline_bytes=1,
        on_overflow="result_handle",
      ),
      terminal_narrative_reader=lambda _result: "unused",
      read_grant_factory=_read_grant,
    )


def test_envelope_omits_child_evidence_when_the_child_observed_nothing() -> None:
  """Absent means none: pre-B-4 payloads and digests must replay byte-identically."""

  text = "Exact result"
  result = _task_result(text)
  envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )

  assert envelope.child_evidence is None
  assert envelope.stage_refs == {}
  payload = envelope.model_dump(mode="json")
  assert "child_evidence" not in payload
  assert "stage_refs" not in payload
  assert "terminal_reason" not in payload["settlement_projection"]
  # A historical row that never carried the field still validates and still
  # dumps to exactly the bytes it was recorded with, so the durable event's
  # digest over it is unchanged.
  replayed = AgentCompletionEnvelope.model_validate(payload)
  assert replayed.model_dump(mode="json") == payload
  assert canonical_json_bytes(replayed.model_dump(mode="json")) == canonical_json_bytes(payload)
  recorded = event_to_dict(AgentCompletionEvent(task_id="bg-1", envelope=replayed, ts=123.5))
  assert recorded["fingerprint"] == event_to_dict(
    AgentCompletionEvent(task_id="bg-1", envelope=envelope, ts=123.5)
  )["fingerprint"]


def test_envelope_carries_the_child_evidence_projection_when_the_child_read() -> None:
  text = "Exact result"
  result_payload = _task_result(text).model_dump(mode="json")
  result_payload["evidence"] = EvidenceObservation(
    observed_sources=(
      ObservedSourceEvidenceRef(
        source_kind="filing",
        document_id="edgar:0000789019-26-000012",
        produced_by_tool="filings_read",
        source_url="https://www.sec.gov/Archives/msft-10k.htm",
      ),
    ),
    tools_used=("filings_read",),
  ).model_dump(mode="json")
  result = TaskResult.model_validate(result_payload)

  envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )

  assert envelope.child_evidence is not None
  assert envelope.child_evidence.evidence_tools == ("filings_read",)
  assert [ref.document_id for ref in envelope.child_evidence.observed_sources] == [
    "edgar:0000789019-26-000012",
  ]
  payload = envelope.model_dump(mode="json")
  assert payload["child_evidence"]["observed_sources"][0]["produced_by_tool"] == "filings_read"
  assert AgentCompletionEnvelope.model_validate(payload) == envelope


def test_a_completion_notice_counts_the_child_observed_sources_instead_of_listing_them() -> None:
  # The foreground return keeps these records from the model; a notice that
  # carried them was mostly records (31k characters for one finished child).
  text = "Exact result"
  result_payload = _task_result(text).model_dump(mode="json")
  result_payload["evidence"] = EvidenceObservation(
    observed_sources=(
      ObservedSourceEvidenceRef(
        source_kind="filing",
        document_id="edgar:0000789019-26-000012",
        produced_by_tool="filings_read",
        source_url="https://www.sec.gov/Archives/msft-10k.htm",
      ),
    ),
    tools_used=("filings_read",),
  ).model_dump(mode="json")
  result = TaskResult.model_validate(result_payload)
  envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )

  notification = agent_completion_notification(
    SimpleNamespace(
      task_id="bg-1", agent_name="explore", notification_generation=1,
      metadata={}, admitted_task=None,
    ),
    envelope,
    timestamp=123.5,
  )

  assert notification.payload["child_evidence"] == {
    "evidence_tools": ["filings_read"],
    "observed_source_count": 1,
  }
  assert "edgar:0000789019-26-000012" not in notification.format_xml()
  # What the parent reads the result with is still there, and the envelope keeps its records.
  assert notification.payload["parent_materialization"] == envelope.model_dump(mode="json")["parent_materialization"]
  assert envelope.child_evidence is not None and len(envelope.child_evidence.observed_sources) == 1


def test_child_evidence_projection_must_record_an_observation() -> None:
  with pytest.raises(ValidationError, match="must record an observation"):
    ChildEvidenceProjection()


def _terminal_door_result(door_result: dict[str, JsonValue]) -> TaskResult:
  payload = _task_result("placeholder").model_dump(mode="json")
  payload["values"] = {
    "terminal_narrative": None,
    "projection": canonical_projection(
      contract=report_contract_ref(TERMINAL_TOOL_RESULT_RETURN_CONTRACT),
      value={"tool_name": "fms_propose_critical_factors", "result": door_result},
    ).model_dump(mode="json"),
    "artifacts": [],
  }
  return TaskResult.model_validate(payload)


_CF_REF = {"skill": "critical-factors", "artifact_id": "cf-1", "content_sha256": "c" * 64}


@pytest.mark.parametrize(
  ("preview_bytes", "kind"),
  [(0, "projection_inline"), (DEFAULT_PARENT_RESULT_MAX_INLINE_BYTES, "result_handle")],
)
def test_envelope_carries_the_terminal_doors_refs_in_every_arm(
  preview_bytes: int,
  kind: str,
) -> None:
  # The critical-factors door answers ~365 KB; its child overflowed to a handle
  # 4 of 4, and the parent's next named child found no critical_factors_ref.
  result = _terminal_door_result({
    "status": "staged",
    "readback": {**_CF_REF, "contract_name": "CriticalFactors", "ticker": "PCTY"},
    "preview": "x" * preview_bytes,
  })

  envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: "must not be read",
    read_grant_factory=_read_grant,
  )

  assert envelope.parent_materialization is not None
  assert envelope.parent_materialization.kind == kind
  payload = envelope.model_dump(mode="json")
  assert payload["stage_refs"] == {"critical_factors_ref": _CF_REF}
  assert AgentCompletionEnvelope.model_validate(payload) == envelope


def test_envelope_names_no_refs_a_door_did_not_mint() -> None:
  refused = _terminal_door_result({"status": "error", "gate_code": "STOP", "readback": None})
  report_value = {"summary": "Canonical child summary.", "result": {"readback": _CF_REF}}
  report = _task_result("placeholder", projection=canonical_projection(
    contract=_contract("research-projection"), value=report_value,
  ))

  for result in (refused, report):
    envelope = build_agent_completion_envelope(
      result,
      policy=ParentResultPolicy(
        preferred="projection_inline", max_inline_bytes=1_000, on_overflow="fail",
      ),
      terminal_narrative_reader=lambda _result: "unused",
      read_grant_factory=_read_grant,
    )
    assert "stage_refs" not in envelope.model_dump(mode="json")


def test_run_loop_rejects_a_clipped_normalized_completion_envelope() -> None:
  assert _agent_completion_contract_error(
    tool_uses=[(
      "tool-1",
      "run_agent",
      {"task": "research", "background": False},
    )],
    tool_result_blocks=[{
      "type": "tool_result",
      "tool_use_id": "tool-1",
      "content": (
        '{"schema_version":"1.0","message_id":"agent-completion:'
        + "a" * 64
        + '","task_result_ref":...<truncated>'
      ),
    }],
  ) == (
    "agent_completion_contract_invalid: normalized run_agent result was not "
    "a complete AgentCompletionEnvelope after context materialization "
    "(JSONDecodeError)."
  )


def test_run_loop_accepts_a_complete_normalized_completion_envelope() -> None:
  text = "Exact result"
  result = _task_result(text)
  envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )
  assert _agent_completion_contract_error(
    tool_uses=[(
      "tool-1",
      "run_agent",
      {"task": "research", "background": False},
    )],
    tool_result_blocks=[{
      "type": "tool_result",
      "tool_use_id": "tool-1",
      "content": envelope.model_dump_json(),
    }],
  ) is None


# --- CUR-E2E-08: handle-shaped deliveries must self-describe ---------------


def _handle_shaped_envelope(text: str) -> AgentCompletionEnvelope:
  result = _task_result(text)
  return build_agent_completion_envelope(
    result,
    policy=ParentResultPolicy(
      preferred="terminal_narrative_inline_exact",
      max_inline_bytes=100,
      on_overflow="result_handle",
    ),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )


def test_handle_delivery_notification_summary_carries_dispatch_objective() -> None:
  """A bare result_handle notification names the parent's own dispatch.

  CUR-E2E-08: five identically-named children, a constant summary, and a
  hex task_id gave the parent nothing to map a mid-recovery delivery back
  to its own tracking; the unread result was later called "outstanding".
  """
  envelope = _handle_shaped_envelope("x" * 4_000)
  materialization = envelope.parent_materialization
  assert materialization is not None
  assert materialization.kind == "result_handle"

  notification = agent_completion_notification(
    SimpleNamespace(
      task_id="bg-1",
      agent_name="explore",
      notification_generation=1,
      metadata={},
      admitted_task=SimpleNamespace(
        objective="TRACK 3 — VRT margin trend across the last four quarters",
      ),
    ),
    envelope,
    timestamp=123.5,
  )

  assert "TRACK 3 — VRT margin trend" in notification.summary
  assert "get_agent_result_content" in notification.summary
  assert "settled, not running" in notification.summary
  # The identity travels in the summary only: the durable envelope payload
  # is untouched.
  assert notification.payload == envelope.model_dump(mode="json")
  assert notification.inline_payload()[1] is None
  # Bounded under the 2000-char render truncation with room to spare.
  assert len(notification.summary) < 800


def test_handle_delivery_notification_summary_echo_is_bounded() -> None:
  envelope = _handle_shaped_envelope("x" * 4_000)
  notification = agent_completion_notification(
    SimpleNamespace(
      task_id="bg-1",
      agent_name="explore",
      notification_generation=1,
      metadata={"admitted_task": {"objective": "T" * 5_000}},
      admitted_task=None,
    ),
    envelope,
    timestamp=123.5,
  )
  assert "TTTT" in notification.summary
  assert len(notification.summary) < 800


def test_handle_delivery_notification_summary_fails_open_without_objective() -> None:
  envelope = _handle_shaped_envelope("x" * 4_000)
  notification = agent_completion_notification(
    SimpleNamespace(
      task_id="bg-1",
      agent_name="explore",
      notification_generation=1,
      metadata={},
    ),
    envelope,
    timestamp=123.5,
  )
  assert "get_agent_result_content" in notification.summary
  assert "Dispatched objective" not in notification.summary




# --- CUR-E2E-08: recording that the parent read the delivered handle -------


def test_mark_result_content_read_requires_matching_delivered_handle() -> None:
  registry = TaskRegistry()
  entry = registry.register("background_agent")
  envelope = _handle_shaped_envelope("x" * 4_000)
  materialization = envelope.parent_materialization
  assert materialization is not None
  content_id = materialization.source.content_id

  # No envelope yet: refused.
  assert registry.mark_result_content_read(
    entry.task_id, content_id=content_id
  ) is False

  entry.completion_envelope = envelope
  # Wrong content: refused.
  assert registry.mark_result_content_read(
    entry.task_id, content_id="sha256:" + "0" * 64
  ) is False
  assert entry.result_content_read is False
  # Unknown task: refused.
  assert registry.mark_result_content_read(
    "no-such-task", content_id=content_id
  ) is False
  # Exact delivered handle: recorded, idempotently.
  assert registry.mark_result_content_read(
    entry.task_id, content_id=content_id
  ) is True
  assert entry.result_content_read is True
  assert registry.mark_result_content_read(
    entry.task_id, content_id=content_id
  ) is True


def test_mark_result_content_read_refuses_inline_materialization() -> None:
  registry = TaskRegistry()
  entry = registry.register("background_agent")
  text = "Exact result"
  result = _task_result(text)
  entry.completion_envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )
  materialization = entry.completion_envelope.parent_materialization
  assert materialization is not None
  content_id = materialization.source.content_id
  assert registry.mark_result_content_read(
    entry.task_id, content_id=content_id
  ) is False
  assert entry.result_content_read is False


def test_build_agent_completion_envelope_demotes_to_handle_when_full_envelope_exceeds_transport_bound(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import agent_gateway.runner_background_tasks as rbt

  # Narrative fits under DEFAULT_PARENT_RESULT_MAX_INLINE_BYTES (20 KB),
  # but combined with child_evidence it exceeds TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES (32 KB).
  text = "A" * 19_000
  result = _task_result(text)
  large_evidence = {
    "evidence_tools": [f"tool-{'x' * 110}-{i}" for i in range(120)],
  }
  monkeypatch.setattr(rbt, "build_child_evidence_projection", lambda _r: large_evidence)

  envelope = build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: text,
    read_grant_factory=_read_grant,
  )
  assert envelope.parent_materialization is not None
  assert envelope.parent_materialization.kind == "result_handle"

  notification = agent_completion_notification(
    SimpleNamespace(
      task_id="bg-oversize",
      agent_name="diligence-child",
      notification_generation=1,
      metadata={},
    ),
    envelope,
    timestamp=1.0,
  )
  _, omission = notification.inline_payload()
  assert omission is None
