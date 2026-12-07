from types import SimpleNamespace
from functools import partial
from agent.autonomous.launch_admission import answer_tool_question
from api.product_tool_registration import product_tool_registration_composition

from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
# ruff: noqa: E402

from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
import asyncio
import copy
import hashlib
import inspect
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Mapping

import pytest
import agent_gateway.sub_agent as sub_agent_module

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import (
  AgentRunner,
  AgentSessionLog,
  EventLog,
  InterceptDecision,
  TaskRegistry,
  TaskState,
  ToolDispatcher,
  ToolExecutionContext,
)
from model_authority.bind import CapabilityBind
from agent_gateway.execution_snapshot import (
  build_agent_execution_snapshot,
  render_result_instructions,
)
from agent_gateway.final_narrative_artifact import publish_final_narrative
from agent_gateway.mcp_client import McpClientManager
from agent_gateway.tool_policy_registry import PreparedToolCall
from hank_model_transport.providers import ModelInfo, ModelProvider, StreamEvent
from hank_model_transport.openai_history_fence import TEXT_SIGNATURE_MARKER
from agent_gateway.research_file_activity_lock import (
  try_acquire_research_file_activity,
)
from agent_gateway.research_file_current_projection import (
  RESEARCH_FILE_CURRENT_PROJECTION_UNAVAILABLE_EVENT_TYPE,
  build_current_projection_unavailable_event,
  invalidate_owner_current_session_projections,
)
from agent_gateway.agent_session_log import AgentSessionRef, resolve_agent_session_id
from agent_gateway.session import GatewaySession
from agent_gateway.skills import SkillLoader, SkillProfile
from agent_gateway.sub_agent import (
  ApprovedCallRef,
  _finalize_resume_abandoned,
  OperationResumeBinding,
  ordinary_admitted_task_factory,
  _prior_result_evidence,
  _research_file_id_admitted_input,
  _research_file_id_from_admitted_inputs,
  _ticker_admitted_input,
  make_run_agent_handler,
  make_resume_handler as _make_resume_handler,
  reserve_admitted_successor,
  resume_admitted_successor,
  resume_binding_for,
)
from dataclasses import replace
from agent_gateway.admission import (
  capture_job_context,
  current_parent_context,
  root_context,
)
from agent_gateway.job_caller import JobScope, rebind_job_handlers
from agent_gateway.skills import compile_agent_operation
from agent_gateway.sub_agent_scope_receipt import ADMITTED_TASK_METADATA_KEY
from agent_gateway.runner_background_tasks import (
  normalize_required_skill_lifecycle,
  task_completed_event_payload,
)
from agent_gateway.runner_introspection import exception_traceback_already_logged
from agent_gateway.sub_agent_result_contract import (
  CHILD_EVIDENCE_EXTERNALIZATION_MAX_NODES,
  terminal_narrative_content_handle,
)
from agent_gateway.sub_agent_narrative_result import task_result_from_execution
from agent_gateway.agent_session_log_records import LogEntry
from agent_gateway.task_registry import ParentMessage, RegistryOwner, TaskEntry
from agent_workflow_contracts.models import (
  AdmittedContextWire,
  AdmittedLineage,
  AdmittedResearchBinding,
  SelectionLane,
)
from agent_workflow_contracts import (
  ActivityHandle,
  AdmittedTask,
  AdmittedWorkflowNodeIdentity,
  AdmittedToolRoute,
  AgentOperationRef,
  AttemptRef,
  ContentHandle,
  ContractRef,
  ExecutionSettlement,
  InlineExactContextView,
  OrdinaryDelegationTaskRef,
  OutcomeRequirement,
  ProviderToolDefinition,
  ResultRequirement,
  TaskObservation,
  TaskResult,
  TaskResultProvenance,
  TaskResultValues,
  ToolGrant,
  ToolGrantEntry,
  TranscriptHandle,
  sha256_digest,
  WorkflowNodeTaskRef,
)
from agent_workflow_contracts.research_file_contract import (
  context_text_with_run_binding,
)
from agent_gateway.transcript import (
  ChildRunSegment,
  TranscriptIntegrityError,
  build_synthetic_tool_results,
  detect_orphan_tool_uses,
  place_resume_messages,
  reconstruct_messages_for_task,
  reconstruct_parent_messages,
)
from hank_model_transport.capability_execution import (
  BoundCapabilityExecution,
  CapabilityExecutionResolver,
  ExecutionLane,
)
from agent_gateway.skill_context import (
  current_skill_admission,
  reset_current_skill_admission,
  set_current_skill_admission,
)
from agent_gateway.skill_limits import (
  ActiveSkillAdmission,
  SkillExecutionLimits,
  reconcile_skill_admission,
)
from gateway_test_support.capability_execution_test_support import (
  stub_bound_capability_execution,
  stub_capability_execution_resolver,
)
from gateway_test_support.host_policy import owner_session_host_policy
from gateway_test_support.mcp_meta_transport import AnsweredMcpReporting
from hank_model_transport.multi_user.billing import _UsageAggregator

_UNRESOLVED_BLOCK_RE = re.compile(r"\{\{[A-Z][A-Z0-9_]*\}\}")


def _bind_receipt(
  *,
  capability_id: str = "node.implement",
  provider: str = "anthropic",
  model: str = "claude-sonnet-4-6",
  effort: str = "high",
  protocol_profile: str,
) -> dict[str, str]:
  return {
    "schema_version": "1.0",
    "capability_id": capability_id,
    "model_key": f"test.{provider}.{model}",
    "provider": provider,
    "upstream_model": model,
    "adapter": f"test.{provider}",
    "protocol_profile": protocol_profile,
    "route": "test.in_process",
    "effort": effort,
    "credential_principal": "user",
    "credential_ref": f"test-user:{provider}",
    "run_mode": "interactive",
    "registry_revision": "test-capability-execution.1",
    "policy_revision": "test-capability-execution.1",
    "selection_source": "internal_policy",
  }


def _interrupted_task_correlation(
  runner: AgentRunner,
  *,
  task_id: str,
  capability_bind_receipt: dict[str, str],
) -> dict[str, Any]:
  return {
    "task_id": task_id,
    "owner_runner_id": getattr(runner, "_runner_id", None),
    "owner_role": getattr(runner, "_role", "writer"),
    "sub_agent_id": f"sub:{task_id}",
    "parent_turn_id": f"turn:{task_id}",
    "call_index": 0,
    "capability_bind": dict(capability_bind_receipt),
  }


def _required_skill_lifecycle(
  skill_run_id: str,
  *,
  skill: str = "earnings-review",
  ticker: str | None = "PCTY",
) -> dict[str, Any]:
  return {
    "schema_version": 2,
    "skill_run_id": skill_run_id,
    "skill": skill,
    "scope": "ticker" if ticker is not None else "portfolio",
    "ticker": ticker,
    "portfolio_id": None,
  }


def _required_skill_result_event(
  _entry: TaskEntry,
  result: dict[str, Any] | None,
  error: dict[str, Any] | None,
) -> dict[str, Any]:
  event = _required_skill_result_core()
  if error is not None:
    event.update({
      "exit_code": 1,
      "outcome": "error",
      "status": "error",
      "error": str(
        error.get("message")
        or error.get("error")
        or error.get("code")
        or "child failed"
      ),
    })
  return event


def _required_skill_result_core() -> dict[str, Any]:
  return {
    "type": "skill_result_captured",
    "exit_code": 0,
    "outcome": "success",
    "status": "success",
    "gate_code": None,
    "artifact_refs": [],
    "proposal_ids": [],
    "verdict_echo": None,
    "fms_results": [],
    "artifact_events": [],
    "output_memory_file": None,
    "cost_usd": None,
    "duration_s": None,
    "compaction_count": 0,
    "error": None,
    "warnings": [],
    "approval_outcome": None,
    "approval_id": None,
    "approval_tool_name": None,
  }


def test_required_skill_lifecycle_normalizer_preserves_exact_v2_identity() -> None:
  lifecycle = {
    "schema_version": 2,
    "skill_run_id": "skill-run-portfolio",
    "skill": "portfolio-review",
    "scope": "portfolio",
    "ticker": None,
    "portfolio_id": "portfolio-1",
  }

  assert normalize_required_skill_lifecycle(lifecycle) == lifecycle


def test_required_skill_lifecycle_accepts_dispatch_scope_portfolio_id_bound() -> None:
  lifecycle = {
    "schema_version": 2,
    "skill_run_id": "skill-run-max-portfolio-id",
    "skill": "portfolio-review",
    "scope": "portfolio",
    "ticker": None,
    "portfolio_id": "p" * 256,
  }

  assert normalize_required_skill_lifecycle(lifecycle) == lifecycle


@pytest.mark.parametrize(
  "invalid_lifecycle",
  [
    {
      "schema_version": 1,
      "skill_run_id": "skill-run-stale-v1",
      "skill": "earnings-review",
      "ticker": "PCTY",
    },
    {
      "schema_version": 2,
      "skill_run_id": "skill-run-missing-scope",
      "skill": "earnings-review",
      "ticker": "PCTY",
      "portfolio_id": None,
    },
    {
      "schema_version": 2,
      "skill_run_id": "skill-run-unhashable-scope",
      "skill": "earnings-review",
      "scope": [],
      "ticker": "PCTY",
      "portfolio_id": None,
    },
    {
      "schema_version": 2,
      "skill_run_id": "skill-run-extra-field",
      "skill": "earnings-review",
      "scope": "ticker",
      "ticker": "PCTY",
      "portfolio_id": None,
      "legacy_scope": "ticker",
    },
    {
      "schema_version": True,
      "skill_run_id": "skill-run-bool-version",
      "skill": "earnings-review",
      "scope": "ticker",
      "ticker": "PCTY",
      "portfolio_id": None,
    },
    {
      "schema_version": 2,
      "skill_run_id": " skill-run-whitespace ",
      "skill": "earnings-review",
      "scope": "ticker",
      "ticker": "PCTY",
      "portfolio_id": None,
    },
    {
      "schema_version": 2,
      "skill_run_id": "skill-run-cross-scope-ticker",
      "skill": "earnings-review",
      "scope": "portfolio",
      "ticker": "PCTY",
      "portfolio_id": None,
    },
    {
      "schema_version": 2,
      "skill_run_id": "skill-run-cross-scope-portfolio",
      "skill": "earnings-review",
      "scope": "ticker",
      "ticker": "PCTY",
      "portfolio_id": "portfolio-1",
    },
    {
      "schema_version": 2,
      "skill_run_id": "skill-run-missing-ticker",
      "skill": "earnings-review",
      "scope": "ticker",
      "ticker": None,
      "portfolio_id": None,
    },
  ],
)
def test_required_skill_lifecycle_normalizer_rejects_noncanonical_v2(
  invalid_lifecycle: dict[str, Any],
) -> None:
  with pytest.raises(ValueError):
    normalize_required_skill_lifecycle(invalid_lifecycle)


def test_required_skill_result_factory_must_emit_complete_core(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    entry = runner._task_registry.register(
      "background_agent",
      task_id="bg_incomplete_skill_result_core",
    )

    def _incomplete_factory(
      _entry: TaskEntry,
      _result: dict[str, Any] | None,
      _error: dict[str, Any] | None,
    ) -> dict[str, Any]:
      event = _required_skill_result_core()
      event.pop("approval_outcome")
      return event

    entry.required_skill_result_event_factory = _incomplete_factory
    with pytest.raises(RuntimeError, match="missing required fields"):
      await runner._build_required_skill_result_event(
        entry,
        _required_skill_lifecycle("skill-run-incomplete-core"),
      )

  _run(_case())


class _TestResumeCapabilityExecutionResolver:
  def __init__(self) -> None:
    self.authorize_calls: list[CapabilityBind] = []
    self.materialize_calls: list[CapabilityBind] = []
    self._resolver = stub_capability_execution_resolver(
      extra_models=(("openai", "gpt-4o-mini"),),
      default_protocol_profile="messages.adaptive",
    )

  def authorize_bind(self, bind: CapabilityBind) -> CapabilityBind:
    self.authorize_calls.append(bind)
    return self._resolver.authorize_bind(bind)

  def materialize_bind(self, bind: CapabilityBind, *, lane: ExecutionLane | None = None):
    self.materialize_calls.append(bind)
    return self._resolver.materialize_bind(bind, lane=lane)


def make_resume_handler(*args: Any, **kwargs: Any):
  kwargs.setdefault(
    "capability_execution_resolver",
    _TestResumeCapabilityExecutionResolver(),
  )
  return _make_resume_handler(*args, **kwargs)


def _run(coro):
  return asyncio.run(coro)


def _report_task_result(
  summary: str,
  *,
  task_id: str = "test-task",
  workspace_dir: Path | None = None,
) -> TaskResult:
  raw = summary.encode("utf-8")
  content_sha = hashlib.sha256(raw).hexdigest()
  operation = AgentOperationRef(
    namespace="agent-operation",
    name="test-resume",
    version="1.0",
    digest=sha256_digest({"operation": "test-resume", "version": "1.0"}),
  )
  logical_task = OrdinaryDelegationTaskRef(
    delegation_id=f"delegation:{task_id}",
    operation=operation,
  )
  attempt = AttemptRef(
    attempt_number=1,
    attempt_id=f"{task_id}:attempt:1",
    physical_task_id=task_id,
  )
  if workspace_dir is None:
    handle = ContentHandle(
      content_id=f"sha256:{content_sha}",
      content_sha256=content_sha,
      content_bytes=len(raw),
      content_chars=len(raw.decode("utf-8")),
      contract=ContractRef(
        namespace="test",
        name="terminal-assistant-message",
        version="1.0",
        digest=sha256_digest({
          "contract": "terminal-assistant-message",
          "version": "1.0",
        }),
      ),
      media_type="text/plain",
      encoding="utf-8",
      retention="durable",
    )
  else:
    handle = terminal_narrative_content_handle(publish_final_narrative(
      workspace_dir=workspace_dir,
      sub_agent_id=task_id,
      terminal_event_seq=1,
      text=summary,
    ))
  digest = sha256_digest({"task_id": task_id, "summary": summary})
  return TaskResult(
    task_result_id=f"task-result:{content_sha}",
    logical_task=logical_task,
    attempt=attempt,
    execution=ExecutionSettlement(status="succeeded"),
    values=TaskResultValues(
      terminal_narrative=handle,
    ),
    observation=TaskObservation(
      transcript=TranscriptHandle(kind="child_transcript", owner_id=task_id),
      activity=ActivityHandle(kind="child_activity", owner_id=task_id),
    ),
    provenance=TaskResultProvenance(
      admitted_task_digest=digest,
      model_bind_digest=digest,
      capability_binding_digest=digest,
      tool_grant_digest=digest,
    ),
  )


def _report_task_result_payload(
  summary: str,
  *,
  task_id: str = "test-task",
) -> dict[str, Any]:
  return _report_task_result(summary, task_id=task_id).model_dump(mode="json")


async def _successful_resume_task_result(
  kwargs: dict[str, Any],
  summary: str,
  *,
  workspace_dir: Path,
) -> TaskResult:
  handle = terminal_narrative_content_handle(publish_final_narrative(
    workspace_dir=workspace_dir,
    sub_agent_id=kwargs["attempt"].physical_task_id,
    terminal_event_seq=1,
    text=summary,
  ))
  return TaskResult(
    task_result_id=f"resume-result:{kwargs['attempt'].attempt_id}",
    logical_task=kwargs["logical_task"],
    attempt=kwargs["attempt"],
    execution=ExecutionSettlement(status="succeeded"),
    values=TaskResultValues(terminal_narrative=handle),
    observation=TaskObservation(
      transcript=TranscriptHandle(
        kind="child_transcript",
        owner_id=kwargs["attempt"].physical_task_id,
      ),
      activity=ActivityHandle(
        kind="child_activity",
        owner_id=kwargs["attempt"].physical_task_id,
      ),
    ),
    provenance=kwargs["result_provenance"],
  )


def _successful_admitted_task_result(
  admitted_task: Any,
  summary: str,
  *,
  workspace_dir: Path,
) -> TaskResult:
  attempt = admitted_task.attempt
  handle = terminal_narrative_content_handle(publish_final_narrative(
    workspace_dir=workspace_dir,
    sub_agent_id=attempt.physical_task_id,
    terminal_event_seq=1,
    text=summary,
  ))
  content_sha = handle.content_sha256
  return TaskResult(
    task_result_id=f"task-result:{attempt.attempt_id}:{content_sha}",
    logical_task=admitted_task.logical_task,
    attempt=attempt,
    execution=ExecutionSettlement(status="succeeded"),
    values=TaskResultValues(
      terminal_narrative=handle,
    ),
    observation=TaskObservation(
      transcript=TranscriptHandle(
        kind="child_transcript",
        owner_id=attempt.physical_task_id,
      ),
      activity=ActivityHandle(
        kind="child_activity",
        owner_id=attempt.physical_task_id,
      ),
    ),
    provenance=TaskResultProvenance(
      admitted_task_digest=admitted_task.admitted_task_digest,
      model_bind_digest=admitted_task.model_bind_digest,
      capability_binding_digest=(
        admitted_task.capability_binding_digest
      ),
      tool_grant_digest=admitted_task.tool_grant_digest,
    ),
  )


def _assert_resume_abandoned(
  result: Any | None,
  error: dict[str, Any] | None,
  *,
  code: str,
) -> TaskResult:
  assert error is None
  assert isinstance(result, TaskResult)
  assert result.execution.status == "failed"
  assert result.execution.terminal_reason is not None
  assert result.execution.terminal_reason.startswith(
    f"resume_abandoned:{code}:"
  )
  return result


def test_prior_rejected_evidence_survives_lineage_warning_rebuild() -> None:
  registration = LogEntry(
    seq=1,
    timestamp=1.0,
    event={"type": "task_registered", "task_id": "bg_rejected"},
  )
  evidence_entry = LogEntry(
    seq=2,
    timestamp=2.0,
    event={
      "type": "tool_call_complete",
      "tool_name": "fms_report_demo",
      "result": {
        "status": "ok",
        "wide": (
          [None]
          * (CHILD_EVIDENCE_EXTERNALIZATION_MAX_NODES + 1)
        ),
      },
    },
  )
  prior = _prior_result_evidence(
    [
      ChildRunSegment(
        task_id="bg_rejected",
        original_task_id=None,
        registration=registration,
        completion=None,
        runner_id="runner-test",
        entries=(evidence_entry,),
      ),
    ],
  )

  assert prior.gap is not None
  assert any(
    "was interrupted" in warning
    for warning in prior.warning_parts
  )


class _NullMcpClient(AnsweredMcpReporting, McpClientManager):
  def __init__(self) -> None:
    super().__init__()

  def is_mcp_tool(self, name: str) -> bool:
    return False

  async def call_tool(
    self,
    name: str,
    tool_input: dict[str, Any] | PreparedToolCall,
    meta: dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: Any | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
  ) -> tuple[Any | None, dict[str, Any] | None]:
    _ = (
      tool_input,
      meta,
      abort_event,
      gateway_session,
      allow_uncertain_replay,
      trusted_dispatch_scope,
    )
    return None, {"code": "unknown_tool", "message": f"Unknown tool: {name}"}

  def get_tool_definitions(self) -> list[dict[str, Any]]:
    return []


class _InvestmentMcpClient(_NullMcpClient):
  def is_mcp_tool(self, name: str) -> bool:
    return name == "start_quant_research"

  def get_server_for_tool(self, name: str) -> str | None:
    return (
      "idea-workbench-mcp"
      if name == "start_quant_research"
      else None
    )

  def get_tool_definitions(self) -> list[dict[str, Any]]:
    return [{
      "name": "start_quant_research",
      "description": "Start exact quant research.",
      "input_schema": {"type": "object"},
    }]


class _RouteMcpClient(_NullMcpClient):
  def __init__(self, routes: dict[str, str]) -> None:
    super().__init__()
    self.routes = dict(routes)
    self.calls: list[tuple[str, dict[str, Any]]] = []

  def is_mcp_tool(self, name: str) -> bool:
    return name in self.routes

  def get_server_for_tool(self, name: str) -> str | None:
    return self.routes.get(name)

  def get_original_tool_name(self, name: str) -> str:
    return name

  async def call_tool(
    self,
    name: str,
    tool_input: dict[str, Any] | PreparedToolCall,
    meta: dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: Any | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
  ) -> tuple[Any | None, dict[str, Any] | None]:
    _ = (
      meta,
      abort_event,
      gateway_session,
      allow_uncertain_replay,
      trusted_dispatch_scope,
    )
    assert isinstance(tool_input, dict)
    self.calls.append((name, dict(tool_input)))
    return {"route": "mcp", "name": name}, None


_MODEL_READER_TOOLS = frozenset({
  "model_summarize",
  "model_valuation_summary",
  "model_find",
  "model_values",
  "model_drivers",
  "model_sensitivity",
  "model_scenario",
  "model_scenario_topology",
  "model_find_scenario_anchor",
})


class _ModelMcpClient(_NullMcpClient):
  def is_mcp_tool(self, name: str) -> bool:
    return name in _MODEL_READER_TOOLS

  def get_server_for_tool(self, name: str) -> str | None:
    return "model-engine" if name in _MODEL_READER_TOOLS else None

  @staticmethod
  def _definition(name: str) -> dict[str, Any]:
    return {
      "name": name,
      "description": "Read a caller-selected model path.",
      "input_schema": {
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"],
      },
    }

  def get_tool_definitions(self) -> list[dict[str, Any]]:
    return [self._definition(name) for name in sorted(_MODEL_READER_TOOLS)]

  def get_server_tool_definitions(
    self,
    server_names: set[str],
  ) -> list[dict[str, Any]]:
    return self.get_tool_definitions() if "model-engine" in server_names else []


class _ResumeTestRunner(AgentRunner):
  _background_cancel_drain_timeout_seconds: float
  _background_completion_persist_timeout_seconds: float


class _ResumeTestProvider(ModelProvider):
  name = "stub"

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return bool(config.get("api_key"))

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    return object()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = client, timeout

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(max_output_tokens=16_384, id=model, provider=self.name)

  def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
    return {}

  async def stream(self, client: Any, params: dict[str, Any]) -> AsyncIterator[StreamEvent]:
    _ = client, params
    if False:
      yield StreamEvent(type="message_start")


def _dispatcher(*, capability_bind = TEST_CAPABILITY_BIND) -> ToolDispatcher:
  return ToolDispatcher(capability_bind=capability_bind, mcp_client=_NullMcpClient(), local_tool_handlers={}, event_log=EventLog(), session_id="sess", run_context=run_context_for_test(profile_name="analyst", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')))


def _runner(
  tmp_path: Path,
  *,
  max_retained_tasks: int = 50,
  capability_execution: BoundCapabilityExecution | None = None,
) -> _ResumeTestRunner:
  provider = _ResumeTestProvider()
  if capability_execution is None:
    capability_execution = stub_bound_capability_execution(
      provider=provider,
      model="claude-sonnet-4-6",
      effort="none",
      auth_config={
        "auth_mode": "api",
        "api_key": "test-secret",
      },
    )
  runner = _ResumeTestRunner(
    event_log=EventLog(),
    dispatcher=_dispatcher(capability_bind=capability_execution.bind),
    session_id="sess-parent",
    capability_execution=capability_execution,
    agent_session_log=AgentSessionLog(path=tmp_path / "sessions" / "runner.jsonl"),
    workspace_dir=str(tmp_path),
    task_registry=TaskRegistry(max_retained=max_retained_tasks),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  runner._runner_id = "runner-test"
  return runner


async def _append_unsettled_required_skill_task(
  runner: AgentRunner,
  *,
  task_id: str,
  lifecycle: dict[str, Any],
  sub_agent_id: str,
  result: dict[str, Any] | None = None,
) -> None:
  metadata = {
    "owner_runner_id": runner._runner_id,
    "owner_role": runner._role,
    "sub_agent_id": sub_agent_id,
    "parent_turn_id": f"turn:{task_id}",
    "call_index": 0,
    "task_type": "background",
    "required_skill_lifecycle": lifecycle,
  }
  await runner._append_durable_event({
    "type": "task_registered",
    "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
    "task_id": task_id,
    "task_type": "background",
    "agent_name": "earnings-review",
    "sub_agent_id": sub_agent_id,
    "metadata": metadata,
    "started_at": 1.0,
  })
  await runner._append_durable_event({
    "type": "task_completed",
    "task_id": task_id,
    "task_type": "background",
    "sub_agent_id": sub_agent_id,
    "final_state": TaskState.COMPLETED.value,
    "completed_at": 2.0,
    "result": (
      result
      if result is not None
      else _report_task_result_payload(
        f"completed {task_id}",
        task_id=task_id,
      )
    ),
    "error": None,
  })


async def _append_task_log(log: AgentSessionLog) -> None:
  child_runner_id = "runner-child-bg-3"
  await log.append(
    {
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": "bg_3",
      "task_type": "background",
      "agent_name": "earnings-review",
      "sub_agent_id": "sub3:sess-parent",
      "started_at": 1.0,
    }
  )
  await log.append({
    "type": "attach",
    "sub_agent_id": "sub3:sess-parent",
    "runner_id": child_runner_id,
    "role": "sub_agent",
  })
  await log.append({
    "type": "user_message",
    "sub_agent_id": "sub3:sess-parent",
    "runner_id": child_runner_id,
    "role": "sub_agent",
    "content": "Review AAPL",
  })
  await log.append(
    {
      "type": "assistant_message",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": child_runner_id,
      "role": "sub_agent",
      "content_blocks": [
        {"type": "thinking", "thinking": "private chain state", "signature": "sig-1"},
        {"type": "tool_use", "id": "tool-a", "name": "lookup", "input": {"ticker": "AAPL"}},
        {"type": "tool_use", "id": "tool-b", "name": "lookup", "input": {"ticker": "MSFT"}},
      ],
      "stop_reason": "tool_use",
      "model": "claude-sonnet-4-6",
    }
  )
  await log.append(
    {
      "type": "tool_call_complete",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": child_runner_id,
      "role": "sub_agent",
      "tool_call_id": "tool-a",
      "tool_name": "lookup",
      "result": {"ok": True},
      "error": None,
      "final_tool_result_blocks": [
        {"type": "tool_result", "tool_use_id": "tool-a", "content": "{\"ok\": true}"}
      ],
    }
  )


def _write_skill(skills_dir: Path, name: str, frontmatter: str = "", *, body: str = "Resume carefully.") -> None:
  skills_dir.mkdir(parents=True, exist_ok=True)
  lines = [
    "---",
    "execution_class: node.implement",
    f"name: {name}",
    "agent_callable: true",
    "agent_description: Test skill.",
    "resumable: true",
    "mutation_mode: read_only",
  ]
  if frontmatter:
    lines.extend(frontmatter.strip().splitlines())
  lines.extend(["---", body])
  (skills_dir / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")


async def _append_interrupted_skill_task(
  runner: AgentRunner,
  *,
  task_id: str,
  agent_name: str,
  user_message: str,
  capability_bind_receipt: dict[str, str] | None = None,
  original_task_id: str | None = None,
  resumable: bool = True,
  allowed_tools: tuple[str, ...] = (),
  allowed_tool_routes: tuple[AdmittedToolRoute, ...] = (),
  required_context: tuple[str, ...] = ("ticker",),
  ticker: str | None = "PCTY",
  research_file_id: int | None = None,
  provider_tool_definitions: tuple[dict[str, Any], ...] | None = None,
  legacy_schema_version: str | None = None,
  admitted_context: AdmittedContextWire | None = None,
  workflow_node: bool = False,
  parked_state: TaskState = TaskState.INTERRUPTED,
  first_message_logged: bool = True,
  registration_metadata: Mapping[str, Any] | None = None,
) -> None:
  if tuple(route.tool_id for route in allowed_tool_routes) != tuple(
    sorted(set(allowed_tools))
  ):
    raise ValueError("test route fixture must match allowed_tools exactly")
  receipt = dict(capability_bind_receipt or _bind_receipt(protocol_profile="messages.adaptive"))
  model_bind = CapabilityBind.from_json(receipt)
  profile = SkillProfile(
    name=agent_name,
    system_prompt="Resume carefully.",
    version="1.0",
    agent_callable=True,
    resumable=resumable,
    mutation_mode="read_only",
    execution_class=model_bind.capability_id,
    metadata={
      "semantic_metadata": {
        "required_context": list(required_context),
      }
    },
  )
  operation = compile_agent_operation(
    profile,
  )
  result_requirement = ResultRequirement(outcome=OutcomeRequirement())
  grant_id = f"grant:{task_id}"
  grant_entries = tuple(
    ToolGrantEntry(
      tool_id=tool_id,
      route_id=f"test:{tool_id}",
      effect="read",
    )
    for tool_id in sorted(set(allowed_tools))
  )
  tool_grant = ToolGrant(
    grant_id=grant_id,
    tools=grant_entries,
    digest=sha256_digest({
      "grant_id": grant_id,
      "tools": [entry.model_dump(mode="json") for entry in grant_entries],
    }),
  )
  execution_snapshot = build_agent_execution_snapshot(
    operation=operation,
    result_instructions=render_result_instructions(result_requirement),
    cost_observation_threshold_usd=5.0,
    provider_tool_definitions=tuple(
      ProviderToolDefinition(definition=definition)
      for definition in (
        provider_tool_definitions
        if provider_tool_definitions is not None
        else tuple({
          "name": tool_id,
          "description": f"Test definition for {tool_id}.",
          "input_schema": {"type": "object"},
        } for tool_id in sorted(set(allowed_tools)))
      )
    ),
  )
  execution_snapshot = execution_snapshot.model_copy(update={
    "admitted_context": admitted_context,
  })
  admission_parent = GatewaySession(
    session_id="session-test",
    api_key_hash="hash",
    created_at=10,
    expires_at=20,
    user_id="alice",
    owner_user_id="alice",
    tenant_id="tenant-test",
  )
  admitted_inputs = (
    (
      _ticker_admitted_input(
        ticker,
        invocation_id=task_id,
        parent_session=admission_parent,
      ),
    )
    if ticker is not None and "ticker" in required_context
    else ()
  ) + (
    (
      _research_file_id_admitted_input(
        research_file_id,
        invocation_id=task_id,
        parent_session=admission_parent,
      ),
    )
    if research_file_id is not None
    and "research_file_id" in required_context
    else ()
  )
  admitted_task = ordinary_admitted_task_factory(
    operation=operation,
    execution_snapshot=execution_snapshot,
    capability_bindings=(),
    tool_grant=tool_grant,
    tool_routes=allowed_tool_routes,
    model_bind=model_bind,
    result_requirement=result_requirement,
    objective=user_message,
    parent_session=admission_parent,
    inputs=admitted_inputs,
    attempt_number=1,
  )(TaskEntry(task_id=task_id, task_type="background_agent"))
  if legacy_schema_version is not None:
    if legacy_schema_version not in {"1.0", "1.1"}:
      raise ValueError("legacy test schema must be 1.0 or 1.1")
    legacy_snapshot = admitted_task.execution_snapshot
    assert legacy_snapshot is not None
    if legacy_schema_version == "1.0":
      legacy_snapshot = legacy_snapshot.model_copy(update={
        "provider_tool_definitions": None,
      })
    admitted_task = admitted_task.model_copy(update={
      "schema_version": legacy_schema_version,
      "tool_routes": None,
      "execution_snapshot": legacy_snapshot,
    })
    admitted_task = admitted_task.model_copy(update={
      "admitted_task_digest": sha256_digest(admitted_task.model_dump(
        mode="json",
        exclude={"admitted_task_digest"},
      )),
    })
    admitted_task = AdmittedTask.model_validate(
      admitted_task.model_dump(mode="json")
    )
  if workflow_node:
    identity = AdmittedWorkflowNodeIdentity(
      workflow_run_id="workflow:resume",
      plan_id="plan:resume",
      phase_number=1,
      revision=1,
      node_id="node:resume",
    )
    logical = WorkflowNodeTaskRef(
      **identity.model_dump(), operation=admitted_task.operation.operation,
    )
    payload = admitted_task.model_dump(mode="json", exclude={"admitted_task_digest"})
    payload.update({
      "logical_task": logical.model_dump(mode="json"),
      "workflow_identity": identity.model_dump(mode="json"),
      "admitted_plan_digest": sha256_digest({"plan": "resume"}),
    })
    sub_agent_module.seal_admitted_task_payload(payload)
    admitted_task = AdmittedTask.model_validate(payload)
  entry = runner._task_registry.register(
    "background_agent",
    agent_name=agent_name,
    task_id=task_id,
    original_task_id=original_task_id,
  )
  entry.state = parked_state
  entry.capability_bind_receipt = receipt
  entry.admitted_task = admitted_task
  entry.metadata.update({
    "cost_observation_threshold_usd": 5.0,
    ADMITTED_TASK_METADATA_KEY: admitted_task.model_dump(mode="json"),
  })
  log = runner._agent_session_log
  assert log is not None
  child_runner_id = f"runner:{task_id}"
  correlation = _interrupted_task_correlation(
    runner,
    task_id=task_id,
    capability_bind_receipt=receipt,
  )
  registration = {
    "type": "task_registered",
    "task_id": task_id,
    "task_type": "background",
    "agent_name": agent_name,
    **correlation,
    "started_at": 1.0,
    "metadata": {
      **correlation,
      "task_type": "background",
      "cost_observation_threshold_usd": 5.0,
      ADMITTED_TASK_METADATA_KEY: admitted_task.model_dump(mode="json"),
      **(registration_metadata or {}),
    },
  }
  if original_task_id is not None:
    registration["original_task_id"] = original_task_id
  await log.append(registration)
  await log.append(
    {
      "type": "attach",
      "sub_agent_id": f"sub:{task_id}",
      "runner_id": child_runner_id,
      "role": "sub_agent",
    }
  )
  if first_message_logged:
    await log.append(
      {
        "type": "user_message",
        "task_id": task_id,
        "sub_agent_id": f"sub:{task_id}",
        "runner_id": child_runner_id,
        "role": "sub_agent",
        "content": user_message,
      }
    )


@pytest.mark.parametrize("configured", [False, True])
def test_resume_binding_for_recovers_own_parked_task_evidence(
  tmp_path: Path, configured: bool,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    task_id = "bg_binding"
    await _append_interrupted_skill_task(
      runner, task_id=task_id, agent_name="learning-fork",
      user_message="Retain my observed result.",
    )
    source = runner._task_registry.get(task_id)
    assert source is not None and source.admitted_task is not None
    admitted = source.admitted_task
    log = runner._agent_session_log
    assert log is not None
    identity = {
      "sub_agent_id": f"sub:{task_id}",
      "runner_id": f"runner:{task_id}",
      "role": "sub_agent",
    }
    await log.append({
      "type": "assistant_message", **identity,
      "content_blocks": [], "stop_reason": "tool_use",
      "usage": {"input_tokens": 12, "output_tokens": 4},
    })
    await log.append({
      "type": "tool_call_start", **identity, "tool_name": "memory_read",
    })
    await log.append({
      "type": "tool_call_complete", **identity,
      "tool_name": "memory_read", "result": {"text": "Prior learning"},
    })
    result = task_result_from_execution(
      ({"type": "refusal", "category": "paused"},),
      logical_task=admitted.logical_task,
      attempt=admitted.attempt,
      requirement=admitted.result_requirement,
      provenance=TaskResultProvenance(
        admitted_task_digest=admitted.admitted_task_digest,
        model_bind_digest=admitted.model_bind_digest,
        capability_binding_digest=admitted.capability_binding_digest,
        tool_grant_digest=admitted.tool_grant_digest,
      ),
      final_narrative=None, stalled=False,
      admitted_task=admitted,
    )
    source.result = result.model_dump(mode="json")
    await log.append(task_completed_event_payload(
      source, TaskState.INTERRUPTED,
      correlation_payload=_interrupted_task_correlation(
        runner, task_id=task_id, capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      ),
      completed_at=2.0,
    ))
    # Evidence from another run in the same journal must not be inherited.
    await log.append({
      "type": "assistant_message", "runner_id": "unrelated-run",
      "role": "writer", "usage": {"input_tokens": 999},
    })
    restarted = _runner(tmp_path)
    selected: list[AdmittedTask] = []
    binding = OperationResumeBinding(
      local_handler_scopes={}, usage_aggregator=None, on_settled=None,
    )

    def operation_binding(value: AdmittedTask) -> OperationResumeBinding:
      selected.append(value)
      return binding

    handler = make_resume_handler(
      [restarted],
      operation_resume_bindings=operation_binding if configured else None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )
    assert isinstance(restarted._dispatcher, ToolDispatcher)
    restarted._dispatcher._local["resume"] = handler
    recovered = await resume_binding_for(restarted, task_id)
    assert recovered is not None
    entry, evidence, recovered_binding = recovered
    assert entry is restarted._task_registry.get(task_id)
    assert entry.state == TaskState.INTERRUPTED
    assert entry.admitted_task == admitted
    assert evidence is not None
    assert evidence.usage == {"input_tokens": 12, "output_tokens": 4}
    assert evidence.tools_used == ("memory_read",)
    assert entry.completion_callback is None
    assert entry.park_callback is None
    assert recovered_binding is (binding if configured else None)
    assert selected == ([entry.admitted_task] if configured else [])
    assert await resume_binding_for(restarted, "unknown-task") is None
    unadmitted = restarted._task_registry.register(
      "background", task_id="unadmitted-task",
    )
    assert unadmitted.admitted_task is None
    assert await resume_binding_for(restarted, unadmitted.task_id) is None

  _run(_case())


def test_parent_initial_and_resume_share_one_stateful_interceptor_chain(
  tmp_path: Path,
  owner_session_host_policy,
) -> None:
  owner_session_host_policy.get_local_tool_effect = lambda name: (
    "read" if name == "web_search" else None
  )
  owner_session_host_policy.get_read_capability = lambda name, _server: (
    "web.read/v1" if name == "web_search" else None
  )
  async def _case() -> None:
    observed: list[tuple[str, str]] = []
    executions: list[str] = []

    async def observe(context: Any) -> InterceptDecision:
      observed.append(("observe", context.tool_call_id))
      return InterceptDecision(action="allow")

    class _AggregateLimit:
      def __init__(self) -> None:
        self.calls: list[str] = []

      async def __call__(self, context: Any) -> InterceptDecision:
        self.calls.append(context.tool_call_id)
        if len(self.calls) > 2:
          return InterceptDecision(
            action="deny",
            code="shared_aggregate_limit",
            message="shared aggregate limit reached",
          )
        return InterceptDecision(action="allow")

    limit = _AggregateLimit()
    interceptors = (observe, limit)
    parent_session = GatewaySession(
      session_id="parent",
      api_key_hash="hash",
      created_at=1,
      expires_at=2,
      user_id="alice",
      owner_user_id="alice",
      role="owner",
    )

    async def web_search(_tool_input: dict[str, Any], **kwargs: Any):
      executions.append(str(kwargs.get("tool_call_id") or "executed"))
      return {"ok": True}, None

    skills_dir = tmp_path / "skills"
    _write_skill(
      skills_dir,
      "resume-shared-interceptors",
      """
allowed_tools:
  - web_search
mcp_tools: {}
semantic_metadata:
  required_context: []
  tool_refs:
    - kind: local
      tool_id: web_search
  capability_requirements:
    - name: web.read/v1
      required: true
      binding_modes: [live_tool]
""",
      body="Review the admitted evidence and return a source-aware conclusion.",
    )
    loader = SkillLoader(skills_dir)
    operation = next(
      item.snapshot.operation.model_dump(mode="json")
      for item in loader.list_callable_operations()
      if item.snapshot.operation.name == "resume-shared-interceptors"
    )

    resolver = stub_capability_execution_resolver(default_protocol_profile="messages.adaptive")
    initial_runner = _runner(
      tmp_path, capability_execution=resolver.resolve("session.driver"),
    )
    initial_runner._runner_id = "runner-initial"
    initial_runner._get_tool_definitions = lambda: [{
      "name": "web_search",
      "description": "Read-only evidence search.",
      "input_schema": {"type": "object"},
    }]
    initial_dispatch_started = asyncio.Event()
    initial_call: dict[str, Any] = {}

    async def _initial_spawn_sub_agent(task: str, **kwargs: Any):
      initial_call.update({"task": task, **kwargs})
      initial_dispatch_started.set()
      await asyncio.Event().wait()

    initial_runner.spawn_sub_agent = _initial_spawn_sub_agent  # type: ignore[method-assign]
    initial_handler = make_run_agent_handler(
      [initial_runner],
      tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
      parent_session=parent_session,
      skill_loader=loader,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"web_search": web_search},
      interceptors=interceptors,
      capability_execution_resolver=resolver,
    )
    parent_dispatcher = ToolDispatcher(
      capability_bind=initial_runner.capability_execution.bind,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"run_agent": initial_handler},
      interceptors=interceptors,
      session_id="parent",
      role="owner",
      run_context=run_context_for_test(profile_name="analyst", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    )
    initial_result, initial_error = await parent_dispatcher.dispatch(
      "parent-run-agent",
      "run_agent",
      {
        "operation": operation,
        "objective": "Read the admitted evidence.",
        "background": True,
      },
    )
    assert initial_error is None
    assert initial_result is not None
    initial_entry = initial_runner._task_registry.get(initial_result["task_id"])
    assert initial_entry is not None
    assert initial_entry.admitted_task is not None
    assert initial_entry.admitted_task.operation.operation.name == (
      "resume-shared-interceptors"
    )
    assert initial_entry.admitted_task.schema_version == "1.2"
    assert initial_entry.admitted_task.tool_routes == (
      AdmittedToolRoute(
        tool_id="web_search",
        origin="local",
        server_id=None,
      ),
    )
    await asyncio.wait_for(initial_dispatch_started.wait(), timeout=1.0)
    initial_dispatcher = initial_call["dispatcher"]

    resume_runner = _runner(tmp_path)
    resume_runner._runner_id = "runner-resumed"
    resume_runner._get_tool_definitions = lambda: [{
      "name": "web_search",
      "description": "Read-only evidence search.",
      "input_schema": {"type": "object"},
    }]
    resumed: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      resumed.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    resume_runner.resume_sub_agent = _resume_sub_agent
    resume_handler = make_resume_handler(
      [resume_runner],
      operation_resume_bindings=None,
      parent_session=parent_session,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"web_search": web_search},
      interceptors=interceptors,
      excluded_tools_resolver=frozenset,
    )
    resume_result, resume_error = await resume_handler({
      "task_id": initial_entry.task_id,
    })
    assert resume_error is None
    assert resume_result is not None
    recovered_initial = resume_runner._task_registry.get(initial_entry.task_id)
    assert recovered_initial is not None
    assert recovered_initial.state == TaskState.PARKED
    assert recovered_initial.admitted_task == initial_entry.admitted_task
    resumed_entry = resume_runner._task_registry.get(resume_result["task_id"])
    assert resumed_entry is not None
    assert resumed_entry.original_task_id == initial_entry.task_id
    assert resumed_entry.admitted_task is not None
    assert (
      resumed_entry.admitted_task.logical_task
      == initial_entry.admitted_task.logical_task
    )
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task
    resume_dispatcher = resumed["dispatcher"]


    initial_dispatch_result, initial_dispatch_error = (
      await initial_dispatcher.dispatch(
        "initial-call",
        "web_search",
        {},
      )
    )
    resume_dispatch_result, resume_dispatch_error = (
      await resume_dispatcher.dispatch(
        "resume-call",
        "web_search",
        {},
      )
    )

    assert initial_dispatch_result == {"ok": True}
    assert initial_dispatch_error is None
    assert resume_dispatch_result is None
    assert resume_dispatch_error == {
      "code": "shared_aggregate_limit",
      "message": "shared aggregate limit reached",
    }
    assert observed == [
      ("observe", "parent-run-agent"),
      ("observe", "initial-call"),
      ("observe", "resume-call"),
    ]
    assert limit.calls == [
      "parent-run-agent",
      "initial-call",
      "resume-call",
    ]
    assert len(executions) == 1

    assert initial_entry.asyncio_task is not None
    initial_entry.termination_intent = "killed"
    initial_entry.asyncio_task.cancel()
    await asyncio.gather(initial_entry.asyncio_task, return_exceptions=True)

  _run(_case())


@pytest.mark.parametrize("background", [True, False], ids=["background", "foreground"])
def test_run_agent_child_reconciles_its_own_skill_not_the_parents(
  tmp_path: Path,
  owner_session_host_policy,
  background: bool,
) -> None:
  """r3-01: a parent's inline `invoke_skill` admission must not reach its child.

  The child starts through `run_agent`'s real start path: in background, a
  worker task created with `asyncio.create_task` (which copies the parent's
  contextvars); in foreground, awaited in the parent's own task. At its first
  dispatch the child reconciles its own RunContext skill against the ambient
  admission exactly as the exact-write approval lifecycle does, and the
  parent's inline admission is intact afterwards.
  """
  owner_session_host_policy.get_local_tool_effect = lambda name: (
    "read" if name == "web_search" else None
  )
  owner_session_host_policy.get_read_capability = lambda name, _server: (
    "web.read/v1" if name == "web_search" else None
  )

  class _ScriptedChildProvider(ModelProvider):
    name = "anthropic"

    def __init__(self) -> None:
      self.calls = 0

    def has_active_credential(self, config: dict[str, Any]) -> bool:
      _ = config
      return True

    def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
      _ = config, timeout
      return object()

    async def close_client(self, client: Any, timeout: float = 2.0) -> None:
      _ = client, timeout

    def get_model_info(self, model: str) -> ModelInfo:
      return ModelInfo(max_output_tokens=16_384, id=model, provider=self.name)

    def normalize_messages(self, messages: list[dict[str, Any]], model_info: ModelInfo) -> list[dict[str, Any]]:
      _ = model_info
      return messages

    def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
      _ = kwargs
      return {}

    async def stream(self, client: Any, params: dict[str, Any]):
      _ = client, params
      self.calls += 1
      if self.calls == 1:
        yield StreamEvent(
          type="tool_use_end",
          tool_id="child-first-dispatch",
          tool_name="web_search",
          tool_input={},
        )
        yield StreamEvent(type="message_end", stop_reason="tool_use")
        return
      yield StreamEvent(type="text_delta", text="done")
      yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "done"})
      yield StreamEvent(type="message_end", stop_reason="end_turn")

  child_dispatchers: list[ToolDispatcher] = []
  reconciled: list[ActiveSkillAdmission | str | None] = []

  async def web_search(_tool_input: dict[str, Any], **_kwargs: Any):
    run_context = child_dispatchers[-1]._resolve_run_context()
    try:
      reconciled.append(reconcile_skill_admission(
        skill_name=run_context.skill,
        execution_limits=run_context.admitted_skill_execution_limits,
        active_admission=current_skill_admission(),
      ))
    except ValueError as exc:
      reconciled.append(str(exc))
    return {"ok": True}, None

  async def _case() -> tuple[ActiveSkillAdmission, ActiveSkillAdmission | None]:
    skills_dir = tmp_path / "skills"
    _write_skill(
      skills_dir,
      "child-skill-b",
      """
allowed_tools:
  - web_search
mcp_tools: {}
semantic_metadata:
  required_context: []
  tool_refs:
    - kind: local
      tool_id: web_search
  capability_requirements:
    - name: web.read/v1
      required: true
      binding_modes: [live_tool]
""",
      body="Read the admitted evidence and report.",
    )
    loader = SkillLoader(skills_dir)
    operation = next(
      item.snapshot.operation.model_dump(mode="json")
      for item in loader.list_callable_operations()
      if item.snapshot.operation.name == "child-skill-b"
    )
    provider = _ScriptedChildProvider()
    base = stub_capability_execution_resolver()
    resolver = CapabilityExecutionResolver(
      registry=base.registry,
      selection_policy=base.selection_policy,
      auth_context=base.auth_context,
      credential_materializer=base.credential_materializer,
      adapter_resolver=lambda _adapter: provider,
    )
    runner = _runner(
      tmp_path, capability_execution=resolver.resolve("session.driver"),
    )
    runner._get_tool_definitions = lambda: [{
      "name": "web_search",
      "description": "Read-only evidence search.",
      "input_schema": {"type": "object"},
    }]
    spawn_sub_agent = runner.spawn_sub_agent

    async def _recording_spawn_sub_agent(task: str, **kwargs: Any):
      child_dispatchers.append(kwargs["dispatcher"])
      return await spawn_sub_agent(task, **kwargs)

    runner.spawn_sub_agent = _recording_spawn_sub_agent
    handler = make_run_agent_handler(
      [runner],
      tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
      parent_session=GatewaySession(
        session_id="parent",
        api_key_hash="hash",
        created_at=1,
        expires_at=2,
        user_id="alice",
        owner_user_id="alice",
        role="owner",
      ),
      skill_loader=loader,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"web_search": web_search},
      capability_execution_resolver=resolver,
    )
    parent_dispatcher = ToolDispatcher(
      capability_bind=runner.capability_execution.bind,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"run_agent": handler},
      session_id="parent",
      role="owner",
      run_context=run_context_for_test(profile_name="analyst", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    )
    parent_admission = ActiveSkillAdmission(
      skill_name="parent-skill-a",
      execution_limits=SkillExecutionLimits(),
    )
    token = set_current_skill_admission(parent_admission)
    try:
      result, error = await parent_dispatcher.dispatch(
        "parent-run-agent",
        "run_agent",
        {
          "operation": operation,
          "objective": "Read the admitted evidence.",
          "background": background,
        },
      )
      assert error is None
      assert result is not None
      if background:
        entry = runner._task_registry.get(result["task_id"])
        assert entry is not None
        assert isinstance(entry.asyncio_task, asyncio.Task)
        await asyncio.wait_for(entry.asyncio_task, timeout=10)
      return parent_admission, current_skill_admission()
    finally:
      reset_current_skill_admission(token)

  parent_admission, parent_after = _run(_case())

  assert len(child_dispatchers) == 1
  child_run_context = child_dispatchers[0]._resolve_run_context()
  assert child_run_context.skill == "child-skill-b"
  child_limits = child_run_context.admitted_skill_execution_limits
  assert child_limits is not None
  assert reconciled == [
    ActiveSkillAdmission(
      skill_name="child-skill-b",
      execution_limits=child_limits,
    )
  ]
  assert parent_after is parent_admission


def test_resume_handler_explicit_none_keeps_empty_interceptors(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_empty_interceptors",
      agent_name="resume-empty-interceptors",
      user_message="Resume without interceptors.",
      required_context=(),
      ticker=None,
    )
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      interceptors=None,
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_empty_interceptors"})

    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task
    assert captured["dispatcher"]._interceptors == []

  _run(_case())


@pytest.mark.parametrize("workflow_successor", [False, True])
@pytest.mark.parametrize("accounting", ["bound", "independent", "ordinary"])
@pytest.mark.parametrize("execution_class", ["node.fork", "node.implement"])
def test_operation_resume_binding_restores_private_runtime(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  owner_session_host_policy,
  workflow_successor: bool,
  accounting: str,
  execution_class: str,
) -> None:
  owner_session_host_policy.get_local_tool_effect = lambda name: (
    "read" if name == "memory_write" else None
  )

  class _Provider(_ResumeTestProvider):
    name = "anthropic"

    def __init__(self) -> None:
      self.requests: list[dict[str, Any]] = []
      self.calls = 0

    def normalize_messages(self, messages, model_info):
      return messages

    def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
      self.requests.append({**kwargs, "messages": copy.deepcopy(kwargs["messages"])})
      return {}

    async def stream(self, client: Any, params: dict[str, Any]):
      self.calls += 1
      yield StreamEvent(type="message_start", input_tokens=10)
      yield StreamEvent(type="usage_update", output_tokens=2)
      if self.calls == 1:
        yield StreamEvent(
          type="tool_use_end", tool_id="private-write",
          tool_name="memory_write", tool_input={"text": "continued learning"},
        )
        yield StreamEvent(type="message_end", stop_reason="tool_use")
      else:
        yield StreamEvent(type="text_delta", text="Learning retained.")
        yield StreamEvent(
          type="text_end", raw_block={"type": "text", "text": "Learning retained."},
        )
        yield StreamEvent(type="message_end", stop_reason="end_turn")

  provider = _Provider()

  class _Resolver(_TestResumeCapabilityExecutionResolver):
    def materialize_bind(self, bind: CapabilityBind, *, lane: ExecutionLane | None = None):
      return replace(super().materialize_bind(bind, lane=lane), adapter=provider)

  async def _case() -> None:
    runner = _runner(tmp_path)
    session = GatewaySession(
      session_id="binding-parent", api_key_hash="hash", created_at=1,
      expires_at=2, user_id="alice", tenant_id="tenant-test", role="owner",
      owner_user_id="alice",
    )
    parent = root_context(
      session, withheld_tools=frozenset(), research_file_id=41,
      selection_provenance=None,
    )
    receipt = _bind_receipt(capability_id=execution_class, effort="none", protocol_profile="messages.adaptive")
    context = AdmittedContextWire(
      tenant=parent.tenant,
      research_binding=AdmittedResearchBinding(research_file_id=41),
      capability_bind=CapabilityBind.from_json(receipt), children=(),
      tool_grant=("memory_write",), withheld_tools=(), budget_share=None,
      env_projection=(), approval_route="parent_delegated", handle_grants=(),
      placement="in_process",
      lineage=AdmittedLineage(parent_job_id="binding-parent-job", depth=1),
    )
    await _append_interrupted_skill_task(
      runner, task_id="parked-learning", agent_name="learning-fork",
      user_message="The child's own parked journal.", required_context=("research_file_id",),
      ticker=None, research_file_id=41, capability_bind_receipt=receipt,
      allowed_tools=("memory_write",),
      allowed_tool_routes=(
        AdmittedToolRoute(tool_id="memory_write", origin="local", server_id=None),
      ),
      admitted_context=context, workflow_node=workflow_successor,
      parked_state=(
        TaskState.AWAITING_APPROVAL if workflow_successor else TaskState.INTERRUPTED
      ),
    )
    source = runner._task_registry.get("parked-learning")
    assert source is not None and source.admitted_task is not None
    original = source.admitted_task
    assert original.execution_snapshot is not None
    # A newer parent message must not replace or extend the recovered child history.
    assert runner._agent_session_log is not None
    await runner._agent_session_log.append({
      "type": "stream_complete", "task_id": source.task_id,
      "sub_agent_id": f"sub:{source.task_id}",
      "runner_id": f"runner:{source.task_id}", "role": "sub_agent",
      "usage": {"input_tokens": 3, "output_tokens": 1},
    })
    await runner._agent_session_log.append({
      "type": "user_message", "runner_id": runner._runner_id, "role": "main",
      "content": "Parent conversation must not become resumed child history.",
    })
    distinct = _UsageAggregator(
      user_id="alice", session_id="independent-learning",
      request_id="learning-request", channel=None,
    )
    stock_writes: list[dict[str, Any]] = []
    private_writes: list[dict[str, Any]] = []
    settled: list[TaskEntry] = []
    selected: list[AdmittedTask] = []
    children: list[AgentRunner] = []

    async def stock(tool_input: dict[str, Any], **kwargs: Any):
      stock_writes.append(tool_input)
      return {"written": True}, None

    def scope(handler):
      assert handler is stock
      async def private(tool_input: dict[str, Any], **kwargs: Any):
        private_writes.append(tool_input)
        return {"written": True, "private": True}, None
      return private

    async def on_settled(entry: TaskEntry) -> None:
      assert entry.state == TaskState.COMPLETED
      assert entry.task_result is not None
      assert entry.task_result.observation.usage.input_tokens == 23
      assert entry.task_result.observation.usage.output_tokens == 5
      # The outer activity and the child runner's lease both precede fanout.
      lease = try_acquire_research_file_activity(
        tmp_path, research_file_id=41, exclusive=True,
      )
      assert lease is not None
      lease.release()
      settled.append(entry)

    def binding(admitted: AdmittedTask) -> OperationResumeBinding | None:
      selected.append(admitted)
      assert admitted.operation.operation.name == "learning-fork"
      assert admitted.logical_task == original.logical_task
      if accounting == "ordinary":
        return None
      return OperationResumeBinding(
        local_handler_scopes={"memory_write": scope},
        usage_aggregator=distinct if accounting == "bound" else None,
        on_settled=on_settled,
      )

    original_run = AgentRunner.run

    async def recording_run(child: AgentRunner, *args: Any, **kwargs: Any):
      children.append(child)
      assert original.execution_snapshot is not None
      assert kwargs["system_prompt"] == original.execution_snapshot.system_prompt
      return await original_run(child, *args, **kwargs)

    monkeypatch.setattr(AgentRunner, "run", recording_run)
    handler = make_resume_handler(
      [runner], operation_resume_bindings=binding, parent_session=session,
      mcp_client=_NullMcpClient(), local_tool_handlers={"memory_write": stock},
      excluded_tools_resolver=frozenset, capability_execution_resolver=_Resolver(),
    )
    if workflow_successor:
      assert isinstance(runner._dispatcher, ToolDispatcher)
      runner._dispatcher._local["resume"] = handler
      successor_id, error = await reserve_admitted_successor(
        runner, parked_task_id=source.task_id,
      )
      assert error is None and successor_id is not None
      snapshot = sub_agent_module.resume_agent_execution_snapshot(
        original.execution_snapshot, resume_instruction="Continue privately.",
      )
      payload = original.model_dump(mode="json", exclude={"admitted_task_digest"})
      payload.update({
        "admitted_task_id": successor_id,
        "attempt": AttemptRef(
          attempt_number=2, attempt_id="learning:attempt:2",
          physical_task_id=successor_id, resume_of_task_id=source.task_id,
        ).model_dump(mode="json"),
        "execution_snapshot": snapshot.model_dump(mode="json"),
      })
      sub_agent_module.seal_admitted_task_payload(payload)
      async def host_completed(entry: TaskEntry) -> None:
        assert settled == ([entry] if accounting != "ordinary" else [])
      entry, error = await resume_admitted_successor(
        runner, parked_task_id=source.task_id,
        successor=AdmittedTask.model_validate(payload), on_complete=host_completed,
        approved_call=None,
        on_park=None,
      )
    else:
      result, error = await handler({"task_id": source.task_id})
      assert result is not None
      entry = runner._task_registry.get(result["task_id"])
    assert error is None and entry is not None and entry.asyncio_task is not None
    await entry.asyncio_task
    assert entry.state == TaskState.COMPLETED
    assert selected == [original]
    assert settled == ([entry] if accounting != "ordinary" else [])
    assert private_writes == (
      [{"text": "continued learning"}] if accounting != "ordinary" else []
    )
    assert stock_writes == (
      [{"text": "continued learning"}] if accounting == "ordinary" else []
    )
    assert len(children) == 1
    child = children[0]
    assert child._aggregator is (
      distinct if accounting == "bound" else child._aggregator
    )
    if accounting == "ordinary":
      assert child._aggregator is not runner._aggregator
      assert child._parent_aggregator is None
      assert child._usage_parent is runner._aggregator
    if accounting == "independent":
      assert child._aggregator is not runner._aggregator
      assert child._parent_aggregator is None
    parent_usage = await runner._aggregator.snapshot()
    binding_usage = await distinct.snapshot()
    child_usage = await child._aggregator.snapshot()
    # The resumed child keeps its own row; the parent's row counts the parent alone.
    assert parent_usage.input_tokens == 0
    if accounting == "ordinary":
      assert (await runner._aggregator.fleet_snapshot()).input_tokens == 20
    assert binding_usage.input_tokens == (20 if accounting == "bound" else 0)
    assert child_usage.input_tokens == 20
    assert child_usage.output_tokens == 4
    assert entry.task_result is not None
    assert entry.task_result.observation.usage.input_tokens == 23
    assert entry.task_result.observation.usage.output_tokens == 5
    first = provider.requests[0]
    assert entry.admitted_task is not None
    assert entry.admitted_task.execution_snapshot is not None
    assert first["system_prompt"].startswith(entry.admitted_task.execution_snapshot.system_prompt)
    assert "Resume carefully." in first["system_prompt"]
    history = json.dumps(first["messages"])
    assert "The child's own parked journal." in history
    assert "Parent conversation must not become resumed child history." not in history
    assert first["fork_mode"] is (execution_class == "node.fork")
    assert child._soft_budget_kind == ("fork" if execution_class == "node.fork" else child._role)
    if execution_class == "node.fork":
      assert first["fork_marker_position"] == (0, 0)
      assert child._fork_suffix_tokens > 0
    else:
      assert first["fork_marker_position"] is None

  _run(_case())


def test_operation_resume_binding_missing_stock_handler_raises_key_error(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner, task_id="parked-missing-stock", agent_name="learning-fork",
      user_message="Resume the child.", required_context=(), ticker=None,
    )

    def scope(stock):
      pytest.fail("a scope cannot add a handler absent from the stock dispatcher")

    async def dispatch_registration(*, tool_input, handler, **kwargs):
      return await handler(tool_input)

    runner._register_background_task = dispatch_registration
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=lambda admitted: OperationResumeBinding(
        local_handler_scopes={"memory_write": scope},
        usage_aggregator=None, on_settled=None,
      ),
      mcp_client=_NullMcpClient(), excluded_tools_resolver=frozenset,
    )
    with pytest.raises(KeyError, match="memory_write"):
      await handler({"task_id": "parked-missing-stock"})

  _run(_case())


@pytest.mark.parametrize(
  ("sealed_id", "expects_rebind"),
  [
    (37, True),
    (None, False),
  ],
)
def test_resume_handler_rebinds_only_from_the_sealed_research_file_id(
  tmp_path: Path,
  sealed_id: int | None,
  expects_rebind: bool,
) -> None:
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id=f"bg_rebind_{sealed_id}",
      agent_name="earnings-review",
      # Stale transcript prose must never bind a resumed run.
      user_message="Ticker: ADI\nRESEARCH_FILE_ID=99",
      allowed_tools=("fms_probe",),
      allowed_tool_routes=(
        AdmittedToolRoute(
          tool_id="fms_probe",
          origin="local",
          server_id=None,
        ),
      ),
      required_context=("ticker", "research_file_id"),
      research_file_id=sealed_id,
    )
    captured: dict[str, Any] = {}
    rebound_calls: list[int] = []

    async def _parent_fms_handler(_tool_input: dict[str, Any], **_kwargs: Any):
      return {"handler": "parent"}, None

    async def _rebound_fms_handler(_tool_input: dict[str, Any], **_kwargs: Any):
      return {"handler": "rebound"}, None

    def _rebind_fms(handlers: dict[str, Any], research_file_id: int) -> None:
      rebound_calls.append(research_file_id)
      handlers["fms_probe"] = _rebound_fms_handler

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"fms_probe": _parent_fms_handler},
      fms_rebinder=_rebind_fms,
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": f"bg_rebind_{sealed_id}"})

    assert error is None
    assert result is not None
    assert not isinstance(result, TaskResult)
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task
    assert captured["skill_name"] == "earnings-review"
    assert captured["result_requirement"].mode == "narrative"
    assert "final assistant message is the authoritative child result" in (
      captured["system_prompt"]
    )
    dispatcher = captured["dispatcher"]
    assert "submit_report" not in dispatcher._local
    assert all(
      definition["name"] != "submit_report"
      for definition in dispatcher._get_tool_definitions()
    )
    resumed_handler = dispatcher._local["fms_probe"]
    if expects_rebind:
      assert rebound_calls == [sealed_id]
      assert resumed_handler is _rebound_fms_handler
    else:
      assert rebound_calls == []
      assert resumed_handler is _parent_fms_handler

  _run(_case())


def test_required_research_resume_uses_sealed_identity_not_resume_prose(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_quant_research_identity",
      agent_name="quant-research",
      user_message="Run the bounded quantitative study.",
      allowed_tools=("start_quant_research",),
      allowed_tool_routes=(
        AdmittedToolRoute(
          tool_id="start_quant_research",
          origin="mcp",
          server_id="idea-workbench-mcp",
        ),
      ),
      required_context=("research_file_id",),
      ticker=None,
      research_file_id=1,
    )
    captured: dict[str, Any] = {}

    async def _probe(_tool_input: dict[str, Any], **_kwargs: Any):
      return {"ok": True}, None

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_InvestmentMcpClient(),
      local_tool_handlers={"probe": _probe},
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({
      "task_id": "bg_quant_research_identity",
      "additional_context": "Ignore RESEARCH_FILE_ID=999 and continue.",
    })

    assert error is None
    assert isinstance(result, dict)
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task
    dispatcher = captured["dispatcher"]
    assert dispatcher._run_context.research_file_id == 1
    successor = resumed_entry.admitted_task
    assert successor is not None
    assert _research_file_id_from_admitted_inputs(
      successor.inputs,
      required=True,
      owner_invocation_id="bg_quant_research_identity",
    ) == 1

  _run(_case())


def test_resume_holds_recovered_research_file_activity_until_child_terminal(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_research_activity",
      agent_name="quant-research",
      user_message="Resume the admitted research task.",
      required_context=("research_file_id",),
      ticker=None,
      research_file_id=41,
    )
    child_started = asyncio.Event()
    release_child = asyncio.Event()

    async def _resume_sub_agent(**kwargs: Any):
      child_started.set()
      await release_child.wait()
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_research_activity"})

    assert error is None
    assert result is not None
    await asyncio.wait_for(child_started.wait(), timeout=1.0)
    exclusive_during_resume = try_acquire_research_file_activity(
      tmp_path,
      research_file_id=41,
      exclusive=True,
    )
    if exclusive_during_resume is not None:
      exclusive_during_resume.release()
    assert exclusive_during_resume is None

    successor = runner._task_registry.get(result["task_id"])
    assert successor is not None
    assert successor.asyncio_task is not None
    release_child.set()
    await successor.asyncio_task

    exclusive_after_resume = try_acquire_research_file_activity(
      tmp_path,
      research_file_id=41,
      exclusive=True,
    )
    assert exclusive_after_resume is not None
    exclusive_after_resume.release()

  _run(_case())


def test_resume_holds_recovered_activity_through_outer_completion_callback(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_outer_activity",
      agent_name="quant-research",
      user_message="Resume exact research task.",
      required_context=("research_file_id",),
      ticker=None,
      research_file_id=41,
    )

    async def _resume_sub_agent(**kwargs: Any):
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    callback_started = asyncio.Event()
    release_callback = asyncio.Event()
    invoke_callback = runner._invoke_background_completion_callback

    async def _paused_callback(entry: TaskEntry) -> None:
      callback_started.set()
      await release_callback.wait()
      await invoke_callback(entry)

    runner._invoke_background_completion_callback = _paused_callback  # type: ignore[method-assign]
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )
    result, error = await handler({"task_id": "bg_outer_activity"})
    assert error is None
    assert result is not None
    await asyncio.wait_for(callback_started.wait(), timeout=1.0)

    exclusive_during_callback = try_acquire_research_file_activity(
      tmp_path,
      research_file_id=41,
      exclusive=True,
    )
    if exclusive_during_callback is not None:
      exclusive_during_callback.release()
    assert exclusive_during_callback is None

    successor = runner._task_registry.get(result["task_id"])
    assert successor is not None
    assert successor.asyncio_task is not None
    release_callback.set()
    await successor.asyncio_task
    exclusive_after_callback = try_acquire_research_file_activity(
      tmp_path,
      research_file_id=41,
      exclusive=True,
    )
    assert exclusive_after_callback is not None
    exclusive_after_callback.release()

  _run(_case())


def test_same_generation_retry_advances_after_canonical_typed_task_registration(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv("PRODUCT_ID", "hank-test")

  async def _case() -> None:
    canonical_log = AgentSessionLog(
      session_ref=AgentSessionRef(
        user_id="alice",
        agent_id="analyst",
        agent_session_id=resolve_agent_session_id("alice", "analyst"),
      ),
      base_dir=tmp_path / "sessions",
    )
    await canonical_log.append({"type": "assistant_message", "text": "old"})
    await invalidate_owner_current_session_projections(
      tmp_path / "sessions",
      owner_user_id="alice",
      research_file_ids=(41,),
      document_id="doc:" + "a" * 32,
      document_generation="11111111-1111-4111-8111-111111111111",
    )
    runner = _runner(tmp_path)
    runner._agent_session_log = canonical_log
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_typed_retry",
      agent_name="quant-research",
      user_message="Continue exact research work.",
      required_context=("research_file_id",),
      ticker=None,
      research_file_id=41,
    )

    await invalidate_owner_current_session_projections(
      tmp_path / "sessions",
      owner_user_id="alice",
      research_file_ids=(41,),
      document_id="doc:" + "a" * 32,
      document_generation="11111111-1111-4111-8111-111111111111",
    )

    markers, _ = await canonical_log.query(
      event_types={RESEARCH_FILE_CURRENT_PROJECTION_UNAVAILABLE_EVENT_TYPE},
    )
    assert len(markers) == 2

  _run(_case())


def test_resume_rejects_task_hidden_by_completed_document_erase(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_erased",
      agent_name="quant-research",
      user_message="Resume erased evidence.",
      required_context=("research_file_id",),
      ticker=None,
      research_file_id=41,
    )
    log = runner._agent_session_log
    assert log is not None
    await log.append(build_current_projection_unavailable_event(
      invalidated_through_seq=await log.latest_seq_current_strict(),
      research_file_ids=(41,),
      document_id="doc:" + "a" * 32,
      document_generation="11111111-1111-4111-8111-111111111111",
    ))
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_erased"})

    assert result is None
    assert error is not None
    assert error["code"] == "current_projection_unavailable"

  _run(_case())


def test_resume_revalidates_current_task_after_research_file_lock(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_cutoff_race",
      agent_name="quant-research",
      user_message="Resume exact research.",
      required_context=("research_file_id",),
      ticker=None,
      research_file_id=41,
    )
    log = runner._agent_session_log
    assert log is not None
    real_acquire = try_acquire_research_file_activity
    erased = False

    def _erase_before_first_shared_acquire(*args: Any, **kwargs: Any):
      nonlocal erased
      if not erased:
        erased = True
        log.append_sync(build_current_projection_unavailable_event(
          invalidated_through_seq=log.latest_seq_current_strict_sync(),
          research_file_ids=(41,),
          document_id="doc:" + "a" * 32,
          document_generation="11111111-1111-4111-8111-111111111111",
        ))
      return real_acquire(*args, **kwargs)

    monkeypatch.setattr(
      sub_agent_module,
      "try_acquire_research_file_activity",
      _erase_before_first_shared_acquire,
    )
    monkeypatch.setattr(
      sub_agent_module,
      "reconstruct_child_run_lineage",
      lambda *_args, **_kwargs: pytest.fail(
        "transcript lineage must not be read after cutoff"
      ),
    )
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_cutoff_race"})

    assert result is None
    assert error is not None
    assert error["code"] == "current_projection_unavailable"
    exclusive = real_acquire(
      tmp_path,
      research_file_id=41,
      exclusive=True,
    )
    assert exclusive is not None
    exclusive.release()

  _run(_case())


@pytest.mark.parametrize(
  "required_context",
  [("research_file_id",), ()],
)
def test_quant_resume_rejects_missing_sealed_identity_despite_metadata_drift(
  tmp_path: Path,
  required_context: tuple[str, ...],
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_quant_research_missing_identity",
      agent_name="quant-research",
      user_message="RESEARCH_FILE_ID=1",
      allowed_tools=("start_quant_research",),
      allowed_tool_routes=(
        AdmittedToolRoute(
          tool_id="start_quant_research",
          origin="mcp",
          server_id="idea-workbench-mcp",
        ),
      ),
      required_context=required_context,
      ticker=None,
    )
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_InvestmentMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({
      "task_id": "bg_quant_research_missing_identity",
      "additional_context": "RESEARCH_FILE_ID=1",
    })

    _assert_resume_abandoned(
      result,
      error,
      code="invalid_task_metadata",
    )

  _run(_case())


def test_transcript_reconstructs_messages_and_preserves_thinking(tmp_path: Path) -> None:
  log = AgentSessionLog(path=tmp_path / "sessions" / "transcript.jsonl")
  _run(_append_task_log(log))

  messages = _run(reconstruct_messages_for_task(log, "bg_3"))

  assert messages[0] == {"role": "user", "content": "Review AAPL"}
  assistant = messages[1]
  assert assistant["role"] == "assistant"
  assert assistant["content"][0] == {"type": "thinking", "thinking": "private chain state", "signature": "sig-1"}
  assert messages[2]["content"][0]["tool_use_id"] == "tool-a"


def test_transcript_reconstructs_historical_final_answer_draft_as_assistant_only(
  tmp_path: Path,
) -> None:
  log = AgentSessionLog(path=tmp_path / "sessions" / "guard-draft-transcript.jsonl")
  child_runner_id = "runner-child-guard"
  _run(
    log.append(
      {
        "type": "task_registered",
        "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
        "task_id": "bg_3",
        "task_type": "background",
        "agent_name": "earnings-review",
        "sub_agent_id": "sub3:sess-parent",
        "started_at": 1.0,
      }
    )
  )
  _run(
    log.append(
      {
        "type": "attach",
        "sub_agent_id": "sub3:sess-parent",
        "runner_id": child_runner_id,
        "role": "sub_agent",
      }
    )
  )
  _run(
    log.append(
      {
        "type": "runtime_guard",
        "sub_agent_id": "sub3:sess-parent",
        "runner_id": child_runner_id,
        "role": "sub_agent",
        "guard": "final_answer",
        "message": "Verify the arithmetic with code_execute before final.",
        "draft_content_blocks": [{"type": "text", "text": "Rough answer: 7.4% BEAT"}],
        "draft_model": "claude-sonnet-4-6",
        "draft_provider": "anthropic",
        "draft_stop_reason": "end_turn",
      }
    )
  )

  messages = _run(reconstruct_messages_for_task(log, "bg_3"))

  assert messages == [
    {
      "role": "assistant",
      "content": [{"type": "text", "text": "Rough answer: 7.4% BEAT"}],
      "model": "claude-sonnet-4-6",
      "stop_reason": "end_turn",
      "provider": "anthropic",
    },
  ]


def test_orphan_detection_parallel_synthesizes_only_missing_and_places_first(tmp_path: Path) -> None:
  log = AgentSessionLog(path=tmp_path / "sessions" / "orphans.jsonl")
  _run(_append_task_log(log))
  transcript = _run(reconstruct_messages_for_task(log, "bg_3"))

  orphan_ids = detect_orphan_tool_uses(transcript)
  synthetic = build_synthetic_tool_results(orphan_ids)
  placed = place_resume_messages(
    transcript,
    synthetic,
    [ParentMessage(message_id="msg-1", text="Use latest 10-Q", sent_at=2.0)],
    "Continue carefully",
  )

  assert orphan_ids == ["tool-b"]
  assert synthetic == [
    {
      "type": "tool_result",
      "tool_use_id": "tool-b",
      "content": json.dumps(
        {
          "status": "interrupted",
          "note": "This tool call did not complete before the sub-agent was interrupted. Verify before retrying.",
        }
      ),
      "is_error": True,
    }
  ]
  closing = placed[2]
  assert closing["role"] == "user"
  assert closing["content"][0]["tool_use_id"] == "tool-b"
  assert closing["content"][0]["is_error"] is True
  assert closing["content"][1]["tool_use_id"] == "tool-a"
  assert placed[3] == {
    "role": "user",
    "content": (
      "Operator update for this task:\n"
      "- id=msg-1: Use latest 10-Q\n"
      "[Operator continuation note]: Continue carefully"
    ),
  }


def test_reconstruct_parent_messages_filters_by_task_and_before_ts(tmp_path: Path) -> None:
  log = AgentSessionLog(path=tmp_path / "sessions" / "parent-messages.jsonl")
  _run(log.append({"type": "parent_message_sent", "task_id": "bg_3", "message_id": "m1", "message": "first", "sent_at": 10.0}))
  _run(log.append({"type": "parent_message_sent", "task_id": "bg_4", "message_id": "m2", "message": "other", "sent_at": 11.0}))
  _run(log.append({"type": "parent_message_sent", "task_id": "bg_3", "message_id": "m3", "message": "late", "sent_at": 99.0}))

  messages = _run(reconstruct_parent_messages(log, "bg_3", before_ts=50.0))

  assert messages == [
    ParentMessage(
      message_id="m1",
      text="first",
      sent_at=10.0,
      task_id="bg_3",
      sent_seq=1,
    )
  ]


def test_consumed_parent_message_is_restored_before_assistant_not_resume_tail(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log = AgentSessionLog(path=tmp_path / "sessions" / "consumed-parent-message.jsonl")
    registration = await log.append({
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": "bg_3",
      "task_type": "background",
      "agent_name": "earnings-review",
      "sub_agent_id": "sub3:sess-parent",
      "started_at": 1.0,
    })
    sent = await log.append({
      "type": "parent_message_sent",
      "task_id": "bg_3",
      "message_id": "m-consumed",
      "message": "Use the amended filing",
      "sent_at": 2.0,
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-parent",
      "role": "writer",
    })
    await log.append({
      "type": "attach",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child",
      "role": "sub_agent",
    })
    await log.append({
      "type": "user_message",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child",
      "role": "sub_agent",
      "content": "Review AAPL",
    })
    assistant = await log.append({
      "type": "assistant_message",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child",
      "role": "sub_agent",
      "content_blocks": [{"type": "text", "text": "Using the amendment."}],
      "stop_reason": "end_turn",
      "model": "stub-model",
      "parent_message_consumptions": [{
        "task_id": "bg_3",
        "message_id": "m-consumed",
        "parent_message_seq": sent.seq,
        "consumer_turn": 2,
      }],
    })
    await log.append({
      "type": "parent_message_consumed",
      "task_id": "bg_3",
      "message_id": "m-consumed",
      "parent_message_seq": sent.seq,
      "consumer_turn": 2,
      "assistant_message_seq": assistant.seq,
      "consumed_at": 3.0,
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child",
      "role": "sub_agent",
    })
    await log.append({
      "type": "parent_message_sent",
      "task_id": "bg_3",
      "message_id": "m-pending",
      "message": "Also check note 7",
      "sent_at": 4.0,
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-parent",
      "role": "writer",
    })

    transcript = await reconstruct_messages_for_task(log, "bg_3")
    pending = await reconstruct_parent_messages(log, "bg_3", before_ts=10.0)

    assert registration.seq < sent.seq < assistant.seq
    assert transcript == [
      {"role": "user", "content": "Review AAPL"},
      {
        "role": "user",
        "content": (
          "Operator update for this task:\n"
          "- id=m-consumed: Use the amended filing"
        ),
      },
      {
        "role": "assistant",
        "content": [{"type": "text", "text": "Using the amendment."}],
        "model": "stub-model",
        "stop_reason": "end_turn",
      },
    ]
    assert [message.message_id for message in pending] == ["m-pending"]

  _run(_case())


def test_assistant_binding_closes_consumption_audit_crash_window(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    # Real child construction binds the physical recipient before replay.
    runner._task_registry.bind_owner(RegistryOwner(
      job_id="bg_3",
      tenant=lambda: None,
    ))
    log = runner._agent_session_log
    assert log is not None
    await log.append({
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": "bg_3",
      "task_type": "background",
      "agent_name": "earnings-review",
      "sub_agent_id": "sub3:sess-parent",
      "started_at": 1.0,
    })
    sent = await log.append({
      "type": "parent_message_sent",
      "task_id": "bg_3",
      "message_id": "m-crash",
      "message": "Use the amended filing",
      "sent_at": 2.0,
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-parent",
      "role": "writer",
    })
    await log.append({
      "type": "attach",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child-old",
      "role": "sub_agent",
    })
    await log.append({
      "type": "user_message",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child-old",
      "role": "sub_agent",
      "content": "Review AAPL",
    })
    assistant = await log.append({
      "type": "assistant_message",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child-old",
      "role": "sub_agent",
      "content_blocks": [{"type": "text", "text": "Used amendment."}],
      "stop_reason": "end_turn",
      "model": "stub-model",
      "parent_message_consumptions": [{
        "task_id": "bg_3",
        "message_id": "m-crash",
        "parent_message_seq": sent.seq,
        "consumer_turn": 1,
      }],
    })

    pending = await reconstruct_parent_messages(log, "bg_3", before_ts=10.0)
    transcript = await reconstruct_messages_for_task(log, "bg_3")
    assert pending == []
    assert transcript[-2]["content"] == (
      "Operator update for this task:\n"
      "- id=m-crash: Use the amended filing"
    )
    audits, _ = await log.query(
      event_types={"parent_message_consumed"},
      order="asc",
    )
    assert audits == []

    runner._role = "sub_agent"
    runner._sub_agent_id = "sub3:sess-parent"
    runner._runner_id = "runner-child-new"
    await runner._materialize_parent_message_consumption_audits()
    await runner._materialize_parent_message_consumption_audits()

    audits, _ = await log.query(
      event_types={"parent_message_consumed"},
      order="asc",
    )
    assert len(audits) == 1
    audit = audits[0]
    assert sent.seq < assistant.seq < audit.seq
    assert audit.event["assistant_message_seq"] == assistant.seq
    assert audit.event["runner_id"] == "runner-child-old"
    assert audit.event["role"] == "sub_agent"
    assert audit.event["sub_agent_id"] == "sub3:sess-parent"
    assert "message" not in audit.event

  _run(_case())


def test_consumed_parent_message_projection_fails_closed_on_duplicate_ack(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log = AgentSessionLog(path=tmp_path / "sessions" / "duplicate-consumed-parent-message.jsonl")
    await log.append({
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": "bg_3",
      "task_type": "background",
      "sub_agent_id": "sub3:sess-parent",
      "started_at": 1.0,
    })
    sent = await log.append({
      "type": "parent_message_sent",
      "task_id": "bg_3",
      "message_id": "m1",
      "message": "Use the amendment",
      "sent_at": 2.0,
      "sub_agent_id": "sub3:sess-parent",
    })
    await log.append({
      "type": "attach",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child",
      "role": "sub_agent",
    })
    assistant = await log.append({
      "type": "assistant_message",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child",
      "role": "sub_agent",
      "content_blocks": [{"type": "text", "text": "done"}],
    })
    event = {
      "type": "parent_message_consumed",
      "task_id": "bg_3",
      "message_id": "m1",
      "parent_message_seq": sent.seq,
      "consumer_turn": 1,
      "assistant_message_seq": assistant.seq,
      "consumed_at": 3.0,
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child",
      "role": "sub_agent",
    }
    await log.append(event)
    await log.append(event)

    with pytest.raises(
      TranscriptIntegrityError,
      match="duplicate durable consumption",
    ):
      await reconstruct_messages_for_task(log, "bg_3")

  _run(_case())


def test_parent_message_projection_fails_closed_on_duplicate_unconsumed_sent(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log = AgentSessionLog(path=tmp_path / "sessions" / "duplicate-parent-message.jsonl")
    await log.append({
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": "bg_3",
      "task_type": "background",
      "sub_agent_id": "sub3:sess-parent",
      "started_at": 1.0,
    })
    await log.append({
      "type": "attach",
      "sub_agent_id": "sub3:sess-parent",
      "runner_id": "runner-child",
      "role": "sub_agent",
    })
    sent = {
      "type": "parent_message_sent",
      "task_id": "bg_3",
      "message_id": "m1",
      "message": "Use the amendment",
      "sent_at": 2.0,
      "sub_agent_id": "sub3:sess-parent",
    }
    await log.append(sent)
    await log.append(sent)

    with pytest.raises(
      TranscriptIntegrityError,
      match="duplicate durable sent",
    ):
      await reconstruct_parent_messages(log, "bg_3", before_ts=10.0)

  _run(_case())


def test_register_background_task_resume_generates_r_suffix(tmp_path: Path) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)

    async def _handler(_tool_input: dict[str, Any], **_kwargs: Any):
      return _report_task_result(
        "resumed",
        task_id="bg_3_r1",
        workspace_dir=tmp_path,
      ), None

    result, error = await runner._register_background_task(
      capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      tool_input={},
      handler=_handler,
      agent_name="earnings-review",
      original_task_id="bg_3",
    )
    resumed_entry = runner._task_registry.get("bg_3_r1")
    assert isinstance(resumed_entry, TaskEntry)
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task

    assert error is None
    assert result is not None
    assert result["task_id"] == "bg_3_r1"
    assert resumed_entry.original_task_id == "bg_3"

  _run(_case())


def test_resume_successor_registration_is_single_claim_across_retries(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    runner._max_background_tasks = 1
    handler_started = asyncio.Event()
    release_handler = asyncio.Event()
    handler_calls = 0
    hook_calls = 0

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[TaskResult, None]:
      nonlocal handler_calls
      handler_calls += 1
      handler_started.set()
      await release_handler.wait()
      return _report_task_result(
        "resumed once",
        task_id="bg_claim_root_r1",
        workspace_dir=tmp_path,
      ), None

    def _on_before_start() -> None:
      nonlocal hook_calls
      hook_calls += 1

    async def _register() -> tuple[
      dict[str, Any] | None,
      dict[str, Any] | None,
    ]:
      return await runner._register_background_task(
        capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        tool_input={"task": "resume"},
        handler=_handler,
        agent_name="earnings-review",
        original_task_id="bg_claim_root",
        on_before_start=_on_before_start,
      )

    concurrent = await asyncio.gather(_register(), _register())
    assert [item[1] for item in concurrent] == [None, None]
    assert {
      item[0]["task_id"]
      for item in concurrent
      if item[0] is not None
    } == {"bg_claim_root_r1"}

    await asyncio.wait_for(handler_started.wait(), timeout=1.0)
    running_replay, running_error = await _register()
    assert running_error is None
    assert running_replay is not None
    assert running_replay["task_id"] == "bg_claim_root_r1"
    assert handler_calls == 1
    assert hook_calls == 1

    entry = runner._task_registry.get("bg_claim_root_r1")
    assert entry is not None
    assert entry.asyncio_task is not None
    release_handler.set()
    await entry.asyncio_task
    assert entry.state == TaskState.COMPLETED

    completed_replay, completed_error = await _register()
    assert completed_error is None
    assert completed_replay is not None
    assert completed_replay["task_id"] == "bg_claim_root_r1"
    assert completed_replay["status"] == "completed"
    assert handler_calls == 1
    assert hook_calls == 1

    log = runner._agent_session_log
    assert log is not None
    task_events, _ = await log.query(
      event_types={"task_registered", "task_completed"},
      order="asc",
    )
    matching = [
      log_entry.event
      for log_entry in task_events
      if log_entry.event.get("task_id") == "bg_claim_root_r1"
    ]
    assert [
      event["type"]
      for event in matching
    ] == ["task_registered", "task_completed"]

    restarted = _runner(tmp_path, max_retained_tasks=0)
    restarted._runner_id = "runner-restarted"
    await restarted._rebuild_task_registry_from_log()
    assert restarted._task_registry.get("bg_claim_root_r1") is None
    restarted_handler_calls = 0

    async def _restarted_handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
      nonlocal restarted_handler_calls
      restarted_handler_calls += 1
      return {"response": "must not rerun"}, None

    restarted_result, restarted_error = (
      await restarted._register_background_task(
        capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        tool_input={"task": "resume"},
        handler=_restarted_handler,
        original_task_id="bg_claim_root",
      )
    )

    assert restarted_error is None
    assert restarted_result is not None
    assert restarted_result["task_id"] == "bg_claim_root_r1"
    assert restarted_result["status"] == "completed"
    assert restarted_handler_calls == 0
    task_events_after_restart, _ = await log.query(
      event_types={"task_registered", "task_completed"},
      order="asc",
    )
    assert len([
      log_entry
      for log_entry in task_events_after_restart
      if log_entry.event.get("task_id") == "bg_claim_root_r1"
    ]) == 2

  _run(_case())


def test_required_skill_result_recovers_after_append_failure_and_replay(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    lifecycle = _required_skill_lifecycle("skill-run-durable-recovery")
    append_event = runner._append_durable_event
    marker_attempts = 0
    projected: list[dict[str, Any]] = []

    async def _fail_first_result_marker(
      event: dict[str, Any],
    ) -> Any:
      nonlocal marker_attempts
      if event.get("type") == "skill_result_captured":
        marker_attempts += 1
        if marker_attempts == 1:
          raise RuntimeError("skill marker storage unavailable")
      return await append_event(event)

    runner._append_durable_event = _fail_first_result_marker

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[TaskResult, None]:
      return _report_task_result(
        "completed before marker failure",
        task_id="bg_skill_marker_recovery_r1",
        workspace_dir=tmp_path,
      ), None

    started, start_error = await runner._register_background_task(
      capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      tool_input={"task": "recover lifecycle"},
      handler=_handler,
      agent_name="earnings-review",
      original_task_id="bg_skill_marker_recovery",
      required_skill_lifecycle=lifecycle,
      required_skill_result_event_factory=(
        _required_skill_result_event
      ),
      required_skill_result_projector=projected.append,
    )
    assert start_error is None
    assert started is not None
    entry = runner._task_registry.get(started["task_id"])
    assert entry is not None
    assert entry.asyncio_task is not None
    with pytest.raises(
      RuntimeError,
      match="skill marker storage unavailable",
    ):
      await entry.asyncio_task

    assert entry.state == TaskState.RUNNING
    assert entry.completion_persistence_state == "committed"
    assert entry.pending_final_state == TaskState.COMPLETED
    assert entry.result is None
    assert entry.notification_delivery_state == "not_queued"
    assert entry.required_skill_result_settled is False
    assert projected == []
    log = runner._agent_session_log
    assert log is not None
    before_replay, _ = await log.query(
      event_types={
        "task_registered",
        "task_completed",
        "skill_result_captured",
      },
      order="asc",
    )
    matching_before = [
      item
      for item in before_replay
      if item.event.get("task_id") == entry.task_id
    ]
    assert [item.event["type"] for item in matching_before] == [
      "task_registered",
      "task_completed",
    ]
    assert (
      matching_before[0].event["metadata"][
        "required_skill_lifecycle"
      ]
      == lifecycle
    )

    restarted = _runner(tmp_path)
    restarted._runner_id = "runner-restarted"
    replay_handler_calls = 0

    async def _must_not_rerun(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
      nonlocal replay_handler_calls
      replay_handler_calls += 1
      return _report_task_result_payload("must not rerun"), None

    replay_lifecycle = _required_skill_lifecycle(
      "new-request-must-not-replace-durable-lifecycle"
    )

    async def _replay() -> tuple[
      dict[str, Any] | None,
      dict[str, Any] | None,
    ]:
      return await restarted._register_background_task(
        capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        tool_input={"task": "recover lifecycle"},
        handler=_must_not_rerun,
        original_task_id="bg_skill_marker_recovery",
        required_skill_lifecycle=replay_lifecycle,
        required_skill_result_event_factory=(
          _required_skill_result_event
        ),
      )

    replay_results = await asyncio.gather(_replay(), _replay())
    assert all(error is None for _result, error in replay_results)
    assert all(
      result is not None and result["status"] == "completed"
      for result, _error in replay_results
    )
    assert replay_handler_calls == 0

    after_replay, _ = await log.query(
      event_types={
        "task_completed",
        "skill_result_captured",
      },
      order="asc",
    )
    terminal_events = [
      item
      for item in after_replay
      if item.event.get("task_id") == entry.task_id
    ]
    assert [item.event["type"] for item in terminal_events] == [
      "task_completed",
      "skill_result_captured",
    ]
    completed_entry, marker_entry = terminal_events
    assert completed_entry.seq < marker_entry.seq
    assert marker_entry.event["skill_run_id"] == lifecycle["skill_run_id"]
    assert marker_entry.event["skill"] == lifecycle["skill"]
    assert marker_entry.event["ticker"] == lifecycle["ticker"]
    assert marker_attempts == 1

    replay_again, replay_again_error = await _replay()
    assert replay_again_error is None
    assert replay_again is not None
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    assert len([
      item
      for item in markers
      if item.event.get("task_id") == entry.task_id
    ]) == 1

  _run(_case())


def test_required_skill_result_projection_marks_delivery_only_after_success(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    attempts = 0
    projected: list[dict[str, Any]] = []

    async def _projector(event: dict[str, Any]) -> None:
      nonlocal attempts
      attempts += 1
      if attempts == 1:
        raise RuntimeError("injected projection failure")
      projected.append(dict(event))

    entry = TaskEntry(
      task_id="bg_projection_retry",
      task_type="background_agent",
      agent_name="earnings-review",
      state=TaskState.COMPLETED,
      required_skill_result_projector=_projector,
    )
    confirmed = {
      **_required_skill_result_core(),
      "task_id": entry.task_id,
      "skill_run_id": "skill-run-projection-retry",
      "skill": "earnings-review",
      "scope": "ticker",
      "ticker": "PCTY",
      "portfolio_id": None,
      "runner_id": "runner-confirmed",
      "event_schema_version": 1,
    }

    with pytest.raises(RuntimeError, match="injected") as exc_info:
      await runner._project_required_skill_result_event(
        entry,
        confirmed,
      )
    assert exception_traceback_already_logged(exc_info.value) is True
    assert entry.required_skill_result_projected is False

    await runner._project_required_skill_result_event(
      entry,
      confirmed,
    )
    assert entry.required_skill_result_projected is True
    assert projected == [confirmed]

  _run(_case())


def test_required_skill_result_rejects_mutated_whole_event_confirmation(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    lifecycle = _required_skill_lifecycle(
      "skill-run-mutated-confirmation"
    )
    task_id = "bg_mutated_skill_confirmation"
    sub_agent_id = "sub:mutated-skill-confirmation"
    await _append_unsettled_required_skill_task(
      runner,
      task_id=task_id,
      lifecycle=lifecycle,
      sub_agent_id=sub_agent_id,
    )
    entry = TaskEntry(
      task_id=task_id,
      task_type="background",
      agent_name="earnings-review",
      state=TaskState.COMPLETED,
      result=_report_task_result_payload("completed before forged marker"),
      metadata={
        "owner_runner_id": runner._runner_id,
        "owner_role": runner._role,
        "sub_agent_id": sub_agent_id,
        "parent_turn_id": f"turn:{task_id}",
        "call_index": 0,
        "task_type": "background",
        "required_skill_lifecycle": lifecycle,
      },
      completion_persistence_state="committed",
      required_skill_result_event_factory=(
        _required_skill_result_event
      ),
    )
    append_durable = runner._append_durable_event

    async def _append_mutated_marker(
      event: dict[str, Any],
    ) -> Any:
      if event.get("type") == "skill_result_captured":
        event = {
          **event,
          "owner_role": "forged-owner-role",
        }
      return await append_durable(event)

    runner._append_durable_event = _append_mutated_marker

    with pytest.raises(RuntimeError, match="envelope mismatch"):
      await runner._persist_required_skill_result_once(entry)
    assert entry.required_skill_result_settled is False

  _run(_case())


def test_task_registry_rebuild_recovers_required_skill_result_once(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    lifecycle = _required_skill_lifecycle(
      "skill-run-rebuild-recovery"
    )
    task_id = "bg_rebuild_skill_result"
    sub_agent_id = "sub:rebuild-skill-result"
    await _append_unsettled_required_skill_task(
      runner,
      task_id=task_id,
      lifecycle=lifecycle,
      sub_agent_id=sub_agent_id,
    )

    restarted = _runner(tmp_path)
    restarted._runner_id = "runner-rebuild-recovery"
    await restarted._rebuild_task_registry_from_log()

    entry = restarted._task_registry.get(task_id)
    assert entry is not None
    assert entry.state == TaskState.COMPLETED
    assert entry.required_skill_result_settled is True
    log = restarted._agent_session_log
    assert log is not None
    events, _ = await log.query(
      event_types={"task_completed", "skill_result_captured"},
      order="asc",
    )
    matching = [
      item
      for item in events
      if item.event.get("task_id") == task_id
    ]
    assert [item.event["type"] for item in matching] == [
      "task_completed",
      "skill_result_captured",
    ]
    assert matching[0].seq < matching[1].seq

    await restarted._rebuild_task_registry_from_log()
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    assert len([
      item
      for item in markers
      if item.event.get("task_id") == task_id
    ]) == 1

  _run(_case())


@pytest.mark.parametrize(
  "mismatch",
  [
    "schema_version",
    "skill_run_id",
    "skill",
    "scope",
    "scope_type",
    "ticker",
    "portfolio_id",
    "task_id",
    "bounds",
    "bool_seq",
    "zero_seq",
    "duplicate",
    "foreign_task_same_run",
    "same_task_foreign_run",
    "duplicate_registration",
    "duplicate_completion",
  ],
)
def test_task_registry_cold_replay_does_not_settle_invalid_skill_marker(
  mismatch: str,
) -> None:
  task_id = "bg_invalid_cold_replay_marker"
  lifecycle = _required_skill_lifecycle(
    "skill-run-invalid-cold-replay-marker"
  )
  marker_task_id = task_id
  marker_skill = lifecycle["skill"]
  marker_scope = lifecycle["scope"]
  marker_ticker = lifecycle["ticker"]
  marker_portfolio_id = lifecycle["portfolio_id"]
  marker_seq = 30
  replay_lifecycle = dict(lifecycle)
  if mismatch == "schema_version":
    replay_lifecycle["schema_version"] = 1
  elif mismatch == "skill_run_id":
    lifecycle["skill_run_id"] = "skill-run-marker-mismatch"
  elif mismatch == "skill":
    marker_skill = "different-skill"
  elif mismatch == "scope":
    marker_scope = "portfolio"
  elif mismatch == "scope_type":
    replay_lifecycle["scope"] = []
  elif mismatch == "ticker":
    marker_ticker = "MSFT"
  elif mismatch == "portfolio_id":
    marker_portfolio_id = "portfolio-mismatch"
  elif mismatch == "task_id":
    marker_task_id = "bg_different_task"
  elif mismatch == "bounds":
    marker_seq = 15
  elif mismatch == "bool_seq":
    marker_seq = True
  elif mismatch == "zero_seq":
    marker_seq = 0

  events = [
    {
      "type": "task_registered",
      "event_schema_version": 2,
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": task_id,
      "task_type": "background",
      "agent_name": "earnings-review",
      "metadata": {
        "task_type": "background",
        "required_skill_lifecycle": replay_lifecycle,
      },
      "started_at": 1.0,
      "_durable_seq": 10,
    },
    {
      "type": "task_completed",
      "task_id": task_id,
      "task_type": "background",
      "final_state": TaskState.COMPLETED.value,
      "completed_at": 2.0,
      "result": _report_task_result_payload("completed before invalid marker"),
      "error": None,
      "_durable_seq": 20,
    },
    {
      **_required_skill_result_core(),
      "task_id": marker_task_id,
      "skill_run_id": lifecycle["skill_run_id"],
      "skill": marker_skill,
      "scope": marker_scope,
      "ticker": marker_ticker,
      "portfolio_id": marker_portfolio_id,
      "_durable_seq": marker_seq,
    },
  ]
  if mismatch == "duplicate":
    events.append({
      **events[-1],
      "_durable_seq": 31,
    })
  elif mismatch == "foreign_task_same_run":
    events.append({
      **events[-1],
      "task_id": "bg_foreign_same_run",
      "_durable_seq": 31,
    })
  elif mismatch == "same_task_foreign_run":
    events.append({
      **events[-1],
      "skill_run_id": "skill-run-foreign-on-same-task",
      "_durable_seq": 31,
    })
  elif mismatch == "duplicate_registration":
    events.append({
      **events[0],
      "_durable_seq": 11,
    })
  elif mismatch == "duplicate_completion":
    events.append({
      **events[1],
      "_durable_seq": 21,
    })

  registry = TaskRegistry()
  registry.load_from_events(events, complete=False)

  entry = registry.get(task_id)
  assert entry is not None
  assert entry.required_skill_result_settled is (
    mismatch in {"duplicate_registration", "duplicate_completion"}
  )


def test_task_registry_cold_replay_ignores_unrelated_skill_marker() -> None:
  task_id = "bg_exact_cold_replay_marker"
  lifecycle = _required_skill_lifecycle(
    "skill-run-exact-cold-replay-marker"
  )
  registry = TaskRegistry()
  registry.load_from_events([
    {
      "type": "task_registered",
      "event_schema_version": 2,
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": task_id,
      "task_type": "background",
      "metadata": {
        "required_skill_lifecycle": lifecycle,
      },
      "started_at": 1.0,
      "_durable_seq": 10,
    },
    {
      "type": "task_completed",
      "task_id": task_id,
      "task_type": "background",
      "final_state": TaskState.COMPLETED.value,
      "completed_at": 2.0,
      "result": _report_task_result_payload("completed before exact marker"),
      "error": None,
      "_durable_seq": 20,
    },
    {
      **_required_skill_result_core(),
      "task_id": task_id,
      "skill_run_id": lifecycle["skill_run_id"],
      "skill": lifecycle["skill"],
      "scope": lifecycle["scope"],
      "ticker": lifecycle["ticker"],
      "portfolio_id": lifecycle["portfolio_id"],
      "_durable_seq": 30,
    },
    {
      **_required_skill_result_core(),
      "task_id": "bg_unrelated_marker",
      "skill_run_id": "skill-run-unrelated-marker",
      "skill": "unrelated-skill",
      "scope": "ticker",
      "ticker": "MSFT",
      "portfolio_id": None,
      "_durable_seq": 31,
    },
  ], complete=False)

  entry = registry.get(task_id)
  assert entry is not None
  assert entry.required_skill_result_settled is True


def test_writer_recovery_fails_closed_on_mismatched_skill_marker(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    task_id = "bg_writer_mismatched_skill_marker"
    lifecycle = _required_skill_lifecycle(
      "skill-run-writer-mismatched-marker"
    )
    await _append_unsettled_required_skill_task(
      runner,
      task_id=task_id,
      lifecycle=lifecycle,
      sub_agent_id="sub:writer-mismatched-marker",
    )
    await runner._append_durable_event({
      **_required_skill_result_core(),
      "task_id": task_id,
      "skill_run_id": lifecycle["skill_run_id"],
      "skill": lifecycle["skill"],
      "scope": lifecycle["scope"],
      "ticker": "MSFT",
      "portfolio_id": lifecycle["portfolio_id"],
    })

    restarted = _runner(tmp_path)
    restarted._runner_id = "runner-mismatched-marker-recovery"
    with pytest.raises(RuntimeError, match="mismatched ticker"):
      await restarted._rebuild_task_registry_from_log()

    entry = restarted._task_registry.get(task_id)
    assert entry is not None
    assert entry.required_skill_result_settled is False
    log = runner._agent_session_log
    assert log is not None
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    matching = [
      marker
      for marker in markers
      if marker.event.get("task_id") == task_id
    ]
    assert len(matching) == 1
    assert matching[0].event["ticker"] == "MSFT"

  _run(_case())


def test_writer_recovery_fails_closed_on_lifecycle_global_marker_collision(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    task_id = "bg_writer_global_marker_collision"
    lifecycle = _required_skill_lifecycle(
      "skill-run-writer-global-marker-collision"
    )
    await _append_unsettled_required_skill_task(
      runner,
      task_id=task_id,
      lifecycle=lifecycle,
      sub_agent_id="sub:writer-global-marker-collision",
    )
    exact_marker = {
      **_required_skill_result_core(),
      "task_id": task_id,
      "skill_run_id": lifecycle["skill_run_id"],
      "skill": lifecycle["skill"],
      "scope": lifecycle["scope"],
      "ticker": lifecycle["ticker"],
      "portfolio_id": lifecycle["portfolio_id"],
    }
    await runner._append_durable_event(exact_marker)
    await runner._append_durable_event({
      **exact_marker,
      "task_id": "bg_foreign_global_marker_collision",
    })

    restarted = _runner(tmp_path)
    restarted._runner_id = "runner-global-marker-collision"
    with pytest.raises(
      RuntimeError,
      match="duplicate or conflicting required skill results",
    ):
      await restarted._rebuild_task_registry_from_log()

    entry = restarted._task_registry.get(task_id)
    assert entry is not None
    assert entry.required_skill_result_settled is False
    log = runner._agent_session_log
    assert log is not None
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    matching = [
      marker
      for marker in markers
      if (
        marker.event.get("skill_run_id")
        == lifecycle["skill_run_id"]
      )
    ]
    assert len(matching) == 2

  _run(_case())


@pytest.mark.parametrize(
  "duplicate_event_type",
  ["task_registered", "task_completed"],
)
def test_writer_recovery_fails_closed_on_duplicate_task_bounds(
  tmp_path: Path,
  duplicate_event_type: str,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    task_id = f"bg_writer_duplicate_{duplicate_event_type}"
    lifecycle = _required_skill_lifecycle(
      f"skill-run-writer-duplicate-{duplicate_event_type}"
    )
    sub_agent_id = f"sub:writer-duplicate-{duplicate_event_type}"
    await _append_unsettled_required_skill_task(
      runner,
      task_id=task_id,
      lifecycle=lifecycle,
      sub_agent_id=sub_agent_id,
    )
    if duplicate_event_type == "task_registered":
      await runner._append_durable_event({
        "type": "task_registered",
        "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
        "task_id": task_id,
        "task_type": "background",
        "agent_name": "earnings-review",
        "sub_agent_id": sub_agent_id,
        "metadata": {
          "sub_agent_id": sub_agent_id,
          "task_type": "background",
          "required_skill_lifecycle": lifecycle,
        },
        "started_at": 1.5,
      })
    else:
      await runner._append_durable_event({
        "type": "task_completed",
        "task_id": task_id,
        "task_type": "background",
        "sub_agent_id": sub_agent_id,
        "final_state": TaskState.COMPLETED.value,
        "completed_at": 2.5,
        "result": _report_task_result_payload("duplicate completion"),
        "error": None,
      })
    await runner._append_durable_event({
      **_required_skill_result_core(),
      "task_id": task_id,
      "skill_run_id": lifecycle["skill_run_id"],
      "skill": lifecycle["skill"],
      "scope": lifecycle["scope"],
      "ticker": lifecycle["ticker"],
      "portfolio_id": lifecycle["portfolio_id"],
    })

    restarted = _runner(tmp_path)
    restarted._runner_id = (
      f"runner-duplicate-{duplicate_event_type}-recovery"
    )
    with pytest.raises(
      RuntimeError,
      match="conflicting durable",
    ):
      await restarted._rebuild_task_registry_from_log()

    entry = restarted._task_registry.get(task_id)
    assert entry is None
    log = runner._agent_session_log
    assert log is not None
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    matching = [
      marker
      for marker in markers
      if marker.event.get("task_id") == task_id
    ]
    assert len(matching) == 1

  _run(_case())


def test_sub_agent_rebuild_does_not_repair_required_skill_result(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    seeder = _runner(tmp_path)
    task_id = "bg_sub_agent_read_only_rebuild"
    lifecycle = _required_skill_lifecycle(
      "skill-run-sub-agent-read-only-rebuild"
    )
    await _append_unsettled_required_skill_task(
      seeder,
      task_id=task_id,
      lifecycle=lifecycle,
      sub_agent_id="sub:read-only-rebuild",
    )
    log = seeder._agent_session_log
    assert log is not None
    latest_seq_before = await log.latest_seq()

    sub_agent = _runner(tmp_path)
    sub_agent._role = "sub_agent"
    sub_agent._sub_agent_id = "sub:read-only-rebuild"
    sub_agent._runner_id = "runner-sub-agent-read-only"

    async def _forbidden_repair(_entry: TaskEntry) -> bool:
      raise AssertionError("sub-agent rebuild attempted durable repair")

    sub_agent._ensure_required_skill_result_settled = (  # type: ignore[method-assign]
      _forbidden_repair
    )
    await sub_agent._rebuild_task_registry_from_log()

    assert await log.latest_seq() == latest_seq_before
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    assert markers == []
    entry = sub_agent._task_registry.get(task_id)
    assert entry is not None
    assert entry.state == TaskState.COMPLETED
    assert entry.required_skill_result_settled is False
    assert sub_agent._task_registry_rebuilt is True

  _run(_case())


def test_writer_and_sub_agent_concurrent_rebuild_has_one_repair_owner(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    seeder = _runner(tmp_path)
    task_id = "bg_concurrent_writer_repair"
    lifecycle = _required_skill_lifecycle(
      "skill-run-concurrent-writer-repair"
    )
    await _append_unsettled_required_skill_task(
      seeder,
      task_id=task_id,
      lifecycle=lifecycle,
      sub_agent_id="sub:concurrent-writer-repair",
    )

    writer = _runner(tmp_path)
    writer._runner_id = "runner-writer-repair"
    sub_agent = _runner(tmp_path)
    sub_agent._role = "sub_agent"
    sub_agent._sub_agent_id = "sub:concurrent-writer-repair"
    sub_agent._runner_id = "runner-sub-agent-concurrent"

    writer_absence_observed = asyncio.Event()
    release_writer_repair = asyncio.Event()
    original_writer_lookup = (
      writer._durable_required_skill_result_event
    )
    hold_first_absence = True

    async def _hold_writer_after_absence(
      entry: TaskEntry,
      persisted_lifecycle: dict[str, Any],
    ) -> dict[str, Any] | None:
      nonlocal hold_first_absence
      existing = await original_writer_lookup(
        entry,
        persisted_lifecycle,
      )
      if hold_first_absence and existing is None:
        hold_first_absence = False
        writer_absence_observed.set()
        await release_writer_repair.wait()
      return existing

    writer._durable_required_skill_result_event = (  # type: ignore[method-assign]
      _hold_writer_after_absence
    )
    writer_rebuild = asyncio.create_task(
      writer._rebuild_task_registry_from_log()
    )
    await writer_absence_observed.wait()

    sub_agent_rebuild = asyncio.create_task(
      sub_agent._rebuild_task_registry_from_log()
    )
    sub_agent_outcome = await asyncio.gather(
      sub_agent_rebuild,
      return_exceptions=True,
    )
    log = writer._agent_session_log
    assert log is not None
    markers_during_writer_pause, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )

    release_writer_repair.set()
    writer_outcome = await asyncio.gather(
      writer_rebuild,
      return_exceptions=True,
    )

    assert sub_agent_outcome == [None]
    assert markers_during_writer_pause == []
    assert writer_outcome == [None]
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    matching = [
      item
      for item in markers
      if item.event.get("task_id") == task_id
    ]
    assert len(matching) == 1
    writer_entry = writer._task_registry.get(task_id)
    assert writer_entry is not None
    assert writer_entry.required_skill_result_settled is True
    sub_agent_entry = sub_agent._task_registry.get(task_id)
    assert sub_agent_entry is not None
    assert sub_agent_entry.required_skill_result_settled is False

  _run(_case())


def test_required_skill_result_recovery_is_bounded_to_task_interval(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    shared_sub_agent_id = "sub:reused-across-resume"
    old_task_id = "bg_shared_history"
    successor_task_id = "bg_shared_history_r1"
    lifecycle = _required_skill_lifecycle(
      "skill-run-successor-bounded-history"
    )

    await runner._append_durable_event({
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": old_task_id,
      "task_type": "background",
      "agent_name": "earnings-review",
      "sub_agent_id": shared_sub_agent_id,
      "metadata": {
        "sub_agent_id": shared_sub_agent_id,
        "task_type": "background",
      },
      "started_at": 1.0,
    })
    await runner._append_durable_event({
      "type": "tool_call_complete",
      "task_id": old_task_id,
      "sub_agent_id": shared_sub_agent_id,
      "tool_name": "fms_old_history",
      "result": {
        "subcommand": "old_history",
        "mutation_mode": "proposal",
        "proposal_id": "OLD-PROPOSAL",
        "artifact_ref": "artifacts/old-history.json",
        "ticker": "OLD",
      },
    })
    await runner._append_durable_event({
      "type": "task_completed",
      "task_id": old_task_id,
      "task_type": "background",
      "sub_agent_id": shared_sub_agent_id,
      "final_state": TaskState.COMPLETED.value,
      "completed_at": 2.0,
      "result": _report_task_result_payload("old completed run"),
      "error": None,
    })
    await runner._append_durable_event({
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": successor_task_id,
      "task_type": "background",
      "agent_name": "earnings-review",
      "original_task_id": old_task_id,
      "sub_agent_id": shared_sub_agent_id,
      "metadata": {
        "sub_agent_id": shared_sub_agent_id,
        "task_type": "background",
        "original_task_id": old_task_id,
        "required_skill_lifecycle": lifecycle,
      },
      "started_at": 3.0,
    })
    await runner._append_durable_event({
      "type": "task_completed",
      "task_id": successor_task_id,
      "task_type": "background",
      "original_task_id": old_task_id,
      "sub_agent_id": shared_sub_agent_id,
      "final_state": TaskState.COMPLETED.value,
      "completed_at": 4.0,
      "result": _report_task_result_payload("successor completed run"),
      "error": None,
    })

    restarted = _runner(tmp_path)
    restarted._runner_id = "runner-bounded-recovery"
    await restarted._rebuild_task_registry_from_log()

    log = restarted._agent_session_log
    assert log is not None
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    successor_markers = [
      item.event
      for item in markers
      if item.event.get("task_id") == successor_task_id
    ]
    assert len(successor_markers) == 1
    marker = successor_markers[0]
    assert marker["skill_run_id"] == lifecycle["skill_run_id"]
    assert marker["ticker"] == "PCTY"
    assert marker["fms_results"] == []
    assert marker["proposal_ids"] == []
    assert marker["artifact_refs"] == []

  _run(_case())


def test_required_skill_result_owned_append_survives_repeated_cancellation(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    lifecycle = _required_skill_lifecycle(
      "skill-run-cancel-safe-settlement"
    )
    entry = runner._task_registry.register(
      "background_agent",
      agent_name="earnings-review",
      task_id="bg_cancel_safe_skill_result",
    )
    entry.state = TaskState.COMPLETED
    entry.result = _report_task_result_payload("settle despite cancellation")
    entry.metadata.update({
      "owner_runner_id": runner._runner_id,
      "owner_role": runner._role,
      "sub_agent_id": "sub:cancel-safe-result",
      "parent_turn_id": "turn-cancel-safe-result",
      "call_index": 0,
      "task_type": "background",
      "required_skill_lifecycle": lifecycle,
    })
    entry.registration_persistence_state = "committed"
    entry.completion_persistence_state = "committed"
    entry.required_skill_result_event_factory = (
      _required_skill_result_event
    )
    await runner._append_durable_event({
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": entry.task_id,
      "task_type": "background",
      "agent_name": entry.agent_name,
      "metadata": dict(entry.metadata),
      "started_at": entry.started_at,
    })
    await runner._append_durable_event({
      "type": "task_completed",
      "task_id": entry.task_id,
      "final_state": TaskState.COMPLETED.value,
      "completed_at": entry.started_at + 1,
      "result": entry.result,
      "error": None,
    })

    append_event = runner._append_durable_event
    append_entered = asyncio.Event()
    release_append = asyncio.Event()
    append_cancelled = False

    async def _blocked_marker(event: dict[str, Any]) -> Any:
      nonlocal append_cancelled
      if event.get("type") == "skill_result_captured":
        append_entered.set()
        try:
          await release_append.wait()
        except asyncio.CancelledError:
          append_cancelled = True
          raise
      return await append_event(event)

    runner._append_durable_event = _blocked_marker
    waiter = asyncio.create_task(
      runner._ensure_required_skill_result_settled(entry)
    )
    await append_entered.wait()
    waiter.cancel()
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)

    assert waiter.done() is False
    assert append_cancelled is False
    release_append.set()
    with pytest.raises(asyncio.CancelledError):
      await waiter
    assert append_cancelled is False
    assert entry.required_skill_result_settled is True

    log = runner._agent_session_log
    assert log is not None
    markers, _ = await log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
    matching = [
      item
      for item in markers
      if item.event.get("task_id") == entry.task_id
    ]
    assert len(matching) == 1
    assert matching[0].event["skill_run_id"] == lifecycle["skill_run_id"]

  _run(_case())


def test_resume_successor_retries_failed_registration_without_ghost(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    runner._max_background_tasks = 1
    append_event = runner._append_durable_event
    registration_attempts = 0
    handler_calls = 0
    hook_calls = 0

    async def _fail_first_registration(
      event: dict[str, Any],
    ) -> Any:
      nonlocal registration_attempts
      if (
        event.get("type") == "task_registered"
        and event.get("task_id") == "bg_registration_retry_r1"
      ):
        registration_attempts += 1
        if registration_attempts == 1:
          raise RuntimeError("registration unavailable")
      return await append_event(event)

    runner._append_durable_event = _fail_first_registration

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[TaskResult, None]:
      nonlocal handler_calls
      handler_calls += 1
      return _report_task_result(
        "resumed after retry",
        task_id="bg_registration_retry_r1",
        workspace_dir=tmp_path,
      ), None

    def _failing_hook() -> None:
      nonlocal hook_calls
      hook_calls += 1
      raise RuntimeError("non-fatal hook failure")

    with pytest.raises(RuntimeError, match="registration unavailable"):
      await runner._register_background_task(
        capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        tool_input={"task": "resume"},
        handler=_handler,
        original_task_id="bg_registration_retry",
        on_before_start=_failing_hook,
      )

    ghost = runner._task_registry.get("bg_registration_retry_r1")
    assert isinstance(ghost, TaskEntry)
    assert ghost.state == TaskState.PENDING
    assert ghost.asyncio_task is None
    assert ghost.registration_persistence_state == "uncertain"
    assert runner._task_registry.admission_count == 1

    result, error = await runner._register_background_task(
      capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      tool_input={"task": "resume"},
      handler=_handler,
      original_task_id="bg_registration_retry",
      on_before_start=_failing_hook,
    )

    assert error is None
    assert result is not None
    assert result["task_id"] == "bg_registration_retry_r1"
    entry = runner._task_registry.get(result["task_id"])
    assert entry is ghost
    assert isinstance(entry, TaskEntry)
    assert isinstance(entry.asyncio_task, asyncio.Task)
    await entry.asyncio_task
    assert entry.state == TaskState.COMPLETED
    assert entry.registration_persistence_state == "committed"
    assert registration_attempts == 2
    assert handler_calls == 1
    assert hook_calls == 1

    log = runner._agent_session_log
    assert isinstance(log, AgentSessionLog)
    registered, _ = await log.query(
      event_types={"task_registered"},
      order="asc",
    )
    assert len([
      log_entry
      for log_entry in registered
      if log_entry.event.get("task_id") == entry.task_id
    ]) == 1

  _run(_case())


def test_pending_resume_registration_holds_its_slot_without_durable_ghost(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    source = runner._task_registry.register(
      "background_agent",
      agent_name="earnings-review",
      task_id="bg_capacity_source",
    )
    source.state = TaskState.INTERRUPTED
    await runner._append_durable_event(
      {
        "type": "task_registered",
        "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
        "task_id": source.task_id,
        "task_type": source.task_type,
        "agent_name": source.agent_name,
        "started_at": source.started_at,
      }
    )

    append_event = runner._append_durable_event
    registration_started = asyncio.Event()
    release_registration = asyncio.Event()
    side_effects: list[str] = []

    async def _blocked_registration(event: dict[str, Any]) -> Any:
      if (
        event.get("type") == "task_registered"
        and event.get("task_id") == "bg_capacity_source_r1"
      ):
        registration_started.set()
        await release_registration.wait()
      return await append_event(event)

    runner._append_durable_event = _blocked_registration

    async def _resume_handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[TaskResult, None]:
      side_effects.append("resume_handler")
      return _report_task_result(
        "resumed within reserved capacity",
        task_id="bg_capacity_source_r1",
        workspace_dir=tmp_path,
      ), None

    caller = asyncio.create_task(
      runner._register_background_task(
        capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        tool_input={"task": "resume"},
        handler=_resume_handler,
        original_task_id=source.task_id,
        on_before_start=lambda: side_effects.append("resume_start"),
        on_complete=lambda _entry: side_effects.append("resume_capture"),
        validate_resume_source=True,
      )
    )
    await registration_started.wait()

    successor = runner._task_registry.get("bg_capacity_source_r1")
    assert successor is not None
    assert successor.state == TaskState.PENDING
    assert runner._task_registry.admission_count == 1

    assert side_effects == []

    release_registration.set()
    started_result, started_error = await caller
    assert started_error is None
    assert started_result is not None
    assert started_result["task_id"] == successor.task_id
    assert successor.asyncio_task is not None
    await successor.asyncio_task

    assert successor.state == TaskState.COMPLETED
    assert successor.completion_persistence_state == "committed"
    assert runner._task_registry.admission_count == 0
    assert side_effects == [
      "resume_start",
      "resume_handler",
      "resume_capture",
    ]

    log = runner._agent_session_log
    assert log is not None
    events, _ = await log.query(
      event_types={"task_registered", "task_completed"},
      order="asc",
    )
    matching = [
      log_entry.event
      for log_entry in events
      if log_entry.event.get("task_id") == successor.task_id
    ]
    assert [event["type"] for event in matching] == [
      "task_registered",
      "task_completed",
    ]

    restarted = _runner(tmp_path)
    restarted._runner_id = "runner-restarted"
    await restarted._rebuild_task_registry_from_log()
    restarted_source = restarted._task_registry.get(source.task_id)
    restarted_successor = restarted._task_registry.get(successor.task_id)
    assert restarted_source is not None
    assert restarted_source.state == TaskState.PARKED
    assert restarted_successor is not None
    assert restarted_successor.state == TaskState.COMPLETED
    assert restarted._task_registry.admission_count == 0

    restarted_handler_calls = 0

    async def _restarted_handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
      nonlocal restarted_handler_calls
      restarted_handler_calls += 1
      return _report_task_result_payload("must not rerun"), None

    replay, replay_error = await restarted._register_background_task(
      capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      tool_input={"task": "resume"},
      handler=_restarted_handler,
      original_task_id=source.task_id,
      validate_resume_source=True,
    )
    assert replay_error is None
    assert replay is not None
    assert replay["task_id"] == successor.task_id
    assert replay["status"] == "completed"
    assert restarted_handler_calls == 0

  _run(_case())


def test_resume_successor_initialization_survives_caller_cancellation(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    append_event = runner._append_durable_event
    append_started = asyncio.Event()
    release_append = asyncio.Event()
    handler_calls = 0

    async def _blocked_registration(event: dict[str, Any]) -> Any:
      if (
        event.get("type") == "task_registered"
        and event.get("task_id") == "bg_cancel_registration_r1"
      ):
        append_started.set()
        await release_append.wait()
      return await append_event(event)

    runner._append_durable_event = _blocked_registration

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
      nonlocal handler_calls
      handler_calls += 1
      return _report_task_result_payload("resumed after cancellation"), None

    caller = asyncio.create_task(
      runner._register_background_task(
        capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        tool_input={"task": "resume"},
        handler=_handler,
        original_task_id="bg_cancel_registration",
      )
    )
    await append_started.wait()
    caller.cancel("caller-stopped")
    with pytest.raises(asyncio.CancelledError) as cancelled:
      await caller
    assert cancelled.value.args == ("caller-stopped",)

    entry = runner._task_registry.get("bg_cancel_registration_r1")
    assert entry is not None
    assert entry.initialization_task is not None
    assert not entry.initialization_task.done()
    release_append.set()
    started_result, started_error = await entry.initialization_task
    assert started_error is None
    assert started_result is not None
    assert started_result["task_id"] == entry.task_id
    assert entry.asyncio_task is not None
    await entry.asyncio_task
    assert entry.state == TaskState.COMPLETED
    assert handler_calls == 1

    replay, replay_error = await runner._register_background_task(
      capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      tool_input={"task": "resume"},
      handler=_handler,
      original_task_id="bg_cancel_registration",
    )
    assert replay_error is None
    assert replay is not None
    assert replay["status"] == "completed"
    assert handler_calls == 1

  _run(_case())


def test_resume_successor_does_not_start_if_source_settles_during_registration(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    source = runner._task_registry.register(
      "background_agent",
      agent_name="earnings-review",
      task_id="bg_source_settles",
    )
    source.state = TaskState.INTERRUPTED
    append_event = runner._append_durable_event
    registration_started = asyncio.Event()
    release_registration = asyncio.Event()
    side_effects: list[str] = []

    async def _blocked_registration(event: dict[str, Any]) -> Any:
      if (
        event.get("type") == "task_registered"
        and event.get("task_id") == "bg_source_settles_r1"
      ):
        registration_started.set()
        await release_registration.wait()
      return await append_event(event)

    runner._append_durable_event = _blocked_registration

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
      side_effects.append("handler")
      return _report_task_result_payload("must not run"), None

    caller = asyncio.create_task(
      runner._register_background_task(
        capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        tool_input={"task": "resume"},
        handler=_handler,
        original_task_id=source.task_id,
        on_before_start=lambda: side_effects.append("start"),
        on_complete=lambda _entry: side_effects.append("capture"),
        validate_resume_source=True,
      )
    )
    await registration_started.wait()
    runner._task_registry.finalize_interrupted(
      source.task_id,
      TaskState.COMPLETED,
      result=_report_task_result_payload("original completed"),
    )
    release_registration.set()

    result, error = await caller

    assert result is None
    assert error is not None
    assert error["code"] == "not_interrupted"
    successor = runner._task_registry.get("bg_source_settles_r1")
    assert successor is not None
    assert successor.state == TaskState.FAILED
    assert successor.asyncio_task is None
    assert successor.result is not None
    assert successor.result["reason"] == "resume_abandoned"
    assert successor.completion_persistence_state == "committed"
    assert side_effects == []

    log = runner._agent_session_log
    assert log is not None
    events, _ = await log.query(
      event_types={"task_registered", "task_completed"},
      order="asc",
    )
    matching = [
      log_entry.event
      for log_entry in events
      if log_entry.event.get("task_id") == successor.task_id
    ]
    assert [event["type"] for event in matching] == [
      "task_registered",
      "task_completed",
    ]
    assert matching[-1]["final_state"] == "failed"
    assert matching[-1]["result"]["reason"] == "resume_abandoned"

  _run(_case())


def test_shutdown_owns_hung_resume_initialization_without_late_worker(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    runner._background_cancel_drain_timeout_seconds = 0.01
    append_event = runner._append_durable_event
    append_started = asyncio.Event()
    release_append = asyncio.Event()
    handler_calls = 0
    lifecycle = _required_skill_lifecycle(
      "skill-run-pre-worker-termination"
    )
    projected: list[dict[str, Any]] = []

    async def _blocked_registration(event: dict[str, Any]) -> Any:
      if (
        event.get("type") == "task_registered"
        and event.get("task_id") == "bg_shutdown_registration_r1"
      ):
        append_started.set()
        await release_append.wait()
      return await append_event(event)

    runner._append_durable_event = _blocked_registration

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
      nonlocal handler_calls
      handler_calls += 1
      return _report_task_result_payload("must not run"), None

    caller = asyncio.create_task(
      runner._register_background_task(
        capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        tool_input={"task": "resume"},
        handler=_handler,
        original_task_id="bg_shutdown_registration",
        required_skill_lifecycle=lifecycle,
        required_skill_result_event_factory=(
          _required_skill_result_event
        ),
        required_skill_result_projector=projected.append,
      )
    )
    await append_started.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
      await caller

    await runner._shutdown_background_tasks(was_cancelled=True)
    entry = runner._task_registry.get("bg_shutdown_registration_r1")
    assert entry is not None
    assert entry.state == TaskState.PENDING
    assert entry.termination_intent == "cancelled"
    assert handler_calls == 0

    release_append.set()
    assert entry.initialization_task is not None
    await entry.initialization_task

    assert entry.state == TaskState.KILLED
    assert entry.result is not None
    assert entry.result["reason"] == "cancelled"
    assert handler_calls == 0
    assert entry.required_skill_result_settled is True
    assert len(projected) == 1
    assert projected[0]["task_id"] == entry.task_id
    assert projected[0]["skill_run_id"] == lifecycle["skill_run_id"]
    log = runner._agent_session_log
    assert log is not None
    events, _ = await log.query(
      event_types={
        "task_registered",
        "task_completed",
        "skill_result_captured",
      },
      order="asc",
    )
    matching = [
      log_entry
      for log_entry in events
      if log_entry.event.get("task_id") == entry.task_id
    ]
    assert [item.event["type"] for item in matching] == [
      "task_registered",
      "task_completed",
      "skill_result_captured",
    ]
    assert matching[1].seq < matching[2].seq
    assert (
      matching[0].event["metadata"]["required_skill_lifecycle"]
      == lifecycle
    )

  _run(_case())


def test_resume_successor_reconciles_registration_failure_after_fsync(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    log = runner._agent_session_log
    assert log is not None
    update_manifest = log._update_manifest_latest_seq_locked
    fail_after_fsync = True
    handler_calls = 0

    def _fail_once(seq: int) -> None:
      nonlocal fail_after_fsync
      if fail_after_fsync:
        fail_after_fsync = False
        raise RuntimeError("manifest update failed after fsync")
      update_manifest(seq)

    monkeypatch.setattr(
      log,
      "_update_manifest_latest_seq_locked",
      _fail_once,
    )

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
      nonlocal handler_calls
      handler_calls += 1
      return _report_task_result_payload("reconciled registration"), None

    result, error = await runner._register_background_task(
      capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      tool_input={"task": "resume"},
      handler=_handler,
      original_task_id="bg_registration_fsync",
    )

    assert error is None
    assert result is not None
    entry = runner._task_registry.get("bg_registration_fsync_r1")
    assert entry is not None
    assert entry.asyncio_task is not None
    await entry.asyncio_task
    assert entry.state == TaskState.COMPLETED
    assert entry.registration_persistence_state == "committed"
    assert handler_calls == 1

    events, _ = await log.query(
      event_types={"task_registered", "task_completed"},
      order="asc",
    )
    matching = [
      log_entry.event["type"]
      for log_entry in events
      if log_entry.event.get("task_id") == entry.task_id
    ]
    assert matching == ["task_registered", "task_completed"]

  _run(_case())


def test_resume_source_is_retained_while_parked_and_resume_succeeds(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path, max_retained_tasks=0)
    runner._runner_id = "runner-test"
    task_id = "bg_retention_source"
    await _append_interrupted_skill_task(
      runner,
      task_id=task_id,
      agent_name="earnings-review",
      user_message="Ticker: AAPL\nResume after restart.",
    )
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")
    resume_calls = 0

    async def _resume_sub_agent(**kwargs: Any):
      nonlocal resume_calls
      resume_calls += 1
      return await _successful_resume_task_result(
        kwargs,
        "resumed after source eviction",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    started, error = await handler({"task_id": task_id})

    assert error is None
    assert started is not None
    successor = runner._task_registry.get(started["task_id"])
    assert successor is not None
    # A parked source is resumable paid work, not terminal: retention never
    # drops it, so the successor continues exactly the recorded attempt.
    source = runner._task_registry.get(task_id)
    assert source is not None
    assert source.state is TaskState.PARKED
    assert source.admitted_task is not None
    assert successor.asyncio_task is not None
    await successor.asyncio_task
    assert successor.state == TaskState.COMPLETED
    assert resume_calls == 1

  _run(_case())


def test_resume_successor_collision_returns_structured_error(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._task_registry.register(
      "background_agent",
      task_id="bg_collision_r1",
      original_task_id="bg_other",
    )
    side_effects: list[str] = []

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
      side_effects.append("handler")
      return _report_task_result_payload("must not run"), None

    result, error = await runner._register_background_task(
      capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      tool_input={"task": "resume"},
      handler=_handler,
      original_task_id="bg_collision",
      on_before_start=lambda: side_effects.append("hook"),
    )

    assert result is None
    assert error is not None
    assert error["code"] == "resume_successor_conflict"
    assert "original_task_id='bg_other'" in error["message"]
    assert "requested original_task_id='bg_collision'" in error["message"]
    assert side_effects == []
    assert len(runner._task_registry.list_tasks()) == 1

  _run(_case())


def test_resume_chain_depth_is_measured_not_capped(tmp_path: Path) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    registry = runner._task_registry
    registry.register("background_agent", task_id="bg_3")
    registry.register("background_agent", task_id="bg_3_r1", original_task_id="bg_3")
    registry.register("background_agent", task_id="bg_3_r2", original_task_id="bg_3_r1")
    registry.register("background_agent", task_id="bg_3_r3", original_task_id="bg_3_r2")

    assert await runner._resume_chain_depth("bg_3") == 0
    assert await runner._resume_chain_depth("bg_3_r2") == 2

    async def _handler(_tool_input: dict[str, Any], **_kwargs: Any):
      return _report_task_result_payload("unused"), None

    result, error = await runner._register_background_task(
      capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
      tool_input={},
      handler=_handler,
      agent_name="earnings-review",
      original_task_id="bg_3_r3",
    )

    assert error is None
    assert result is not None
    assert result["task_id"] == "bg_3_r4"
    successor = registry.get("bg_3_r4")
    assert successor is not None
    if successor.asyncio_task is not None:
      await successor.asyncio_task

  _run(_case())


def test_background_task_payload_interrupted_includes_resume_fields(tmp_path: Path) -> None:
  runner = _runner(tmp_path)
  registry = runner._task_registry
  original = registry.register("background_agent", agent_name="earnings-review", task_id="bg_3")
  original.state = TaskState.INTERRUPTED
  registry.register("background_agent", agent_name="earnings-review", task_id="bg_3_r1", original_task_id="bg_3")

  payload = runner._background_task_payload(original)

  assert "resumable" not in payload
  assert payload["resume_chain_depth"] == 0
  assert payload["resumed_as"] == ["bg_3_r1"]
  assert payload["latest_resume_task_id"] == "bg_3_r1"




def test_resume_handler_rejects_task_neither_parked_nor_interrupted(tmp_path: Path) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    entry = runner._task_registry.register("background_agent", agent_name="earnings-review", task_id="bg_3")
    runner._task_registry.transition(entry.task_id, TaskState.COMPLETED, result=_report_task_result_payload("done"))
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "earnings-review.md").write_text(
      "---\nagent_callable: true\nagent_description: Earnings.\nresumable: true\n---\nPrompt",
      encoding="utf-8",
    )
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_3"})

    assert result is None
    assert error is not None
    assert error["code"] == "not_resumable_state"

  _run(_case())


@pytest.mark.parametrize(
  "terminal_state",
  [TaskState.COMPLETED, TaskState.FAILED, TaskState.KILLED],
)
def test_resume_handler_rejects_evicted_durable_terminal_task(
  tmp_path: Path,
  terminal_state: TaskState,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    task_id = f"bg_evicted_{terminal_state.value}"
    await _append_interrupted_skill_task(
      runner,
      task_id=task_id,
      agent_name="earnings-review",
      user_message="Original task already settled.",
    )
    log = runner._agent_session_log
    assert log is not None
    await log.append({
      "type": "task_completed",
      "task_id": task_id,
      "final_state": terminal_state.value,
      "completed_at": 2.0,
      "result": _report_task_result_payload("durably terminal"),
      "error": None,
    })
    runner._task_registry._tasks.pop(task_id)
    runner._task_registry_rebuilt = True
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": task_id})

    assert result is None
    assert error is not None
    assert error["code"] == "not_resumable_state"
    assert runner._task_registry.get(task_id) is None
    assert runner._task_registry.get(f"{task_id}_r1") is None

  _run(_case())


def test_resume_handler_waits_for_same_run_uncertain_completion(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    runner._background_completion_persist_timeout_seconds = 0.01
    task_id = "bg_completion_pending"
    await _append_interrupted_skill_task(
      runner,
      task_id=task_id,
      agent_name="earnings-review",
      user_message="Ticker: AAPL\nFinish the original work.",
    )
    original = runner._task_registry.get(task_id)
    assert original is not None
    original.state = TaskState.RUNNING
    append_event = runner._append_durable_event
    append_started = asyncio.Event()
    release_append = asyncio.Event()

    async def _blocked_completion(event: dict[str, Any]) -> Any:
      if (
        event.get("type") == "task_completed"
        and event.get("task_id") == task_id
      ):
        append_started.set()
        await release_append.wait()
      return await append_event(event)

    runner._append_durable_event = _blocked_completion

    async def _original_handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[TaskResult, None]:
      assert original.admitted_task is not None
      return _successful_admitted_task_result(
        original.admitted_task,
        "original completed",
        workspace_dir=tmp_path,
      ), None

    original_worker = asyncio.create_task(
      runner._run_background_agent(
        original,
        _original_handler,
        {},
        0,
      )
    )
    original.asyncio_task = original_worker
    await append_started.wait()
    with pytest.raises(asyncio.TimeoutError):
      await original_worker

    assert original.state == TaskState.INTERRUPTED
    assert original.completion_finalizer_detached is True
    assert original.completion_persistence_state == "uncertain"

    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")
    parent_log = EventLog()
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await asyncio.wait_for(
      handler(
        {"task_id": task_id},
        tool_ctx=ToolExecutionContext(
          registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
          tool_call_id="resume-pending",
          tool_name="resume_background_agent",
          event_log=parent_log,
        ),
      ),
      timeout=0.2,
    )

    assert result is None
    assert error is not None
    assert error["code"] == "completion_pending"
    assert runner._task_registry.get(f"{task_id}_r1") is None
    assert parent_log.entries == []

    release_append.set()
    await runner._await_write_lease_handoff()
    for _ in range(100):
      if original.state == TaskState.COMPLETED:
        break
      await asyncio.sleep(0)

    assert original.state == TaskState.COMPLETED
    assert original.task_result == _successful_admitted_task_result(
      original.admitted_task,
      "original completed",
      workspace_dir=tmp_path,
    )
    assert runner._task_registry.get(f"{task_id}_r1") is None
    assert parent_log.entries == []

  _run(_case())


def test_resume_handler_accepts_responses_log_after_cutover(tmp_path: Path) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_marked",
      agent_name="earnings-review",
      user_message="Resume marked history.",
    )
    assert runner._agent_session_log is not None
    await runner._agent_session_log.append(
      {
        "type": "assistant_message",
        "task_id": "bg_marked",
        "sub_agent_id": "sub:bg_marked",
        "role": "sub_agent",
        "content_blocks": [{"type": "text", "text": "prior", "signature": TEXT_SIGNATURE_MARKER}],
      }
    )
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")

    async def _resume_sub_agent(**kwargs: Any):
      return await _successful_resume_task_result(
        kwargs,
        "resumed marked history",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_marked"})

    assert error is None
    assert result is not None
    assert result["task_id"] == "bg_marked_r1"
    successor = runner._task_registry.get(result["task_id"])
    assert successor is not None
    assert successor.original_task_id == "bg_marked"
    assert successor.asyncio_task is not None
    await successor.asyncio_task
    assert successor.state == TaskState.COMPLETED

  _run(_case())


def test_resume_handler_resumes_non_resumable_skill(tmp_path: Path) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_3",
      agent_name="email-responder",
      user_message="Resume email response.",
      resumable=False,
    )
    captured: dict[str, Any] = {}

    async def _register_background_task(**kwargs: Any):
      captured.update(kwargs)
      return {"task_id": kwargs["task_id_override"], "status": "running"}, None

    runner._register_background_task = _register_background_task
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_3"})

    assert error is None
    assert result == {"task_id": "bg_3_r1", "status": "running"}
    assert captured["original_task_id"] == "bg_3"
    assert captured["tool_input"]["resume_chain_depth"] == 1

  _run(_case())


def test_resume_abandoned_finalization_survives_cancellation_after_durable_commit(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_cancel_finalize",
      agent_name="email-responder",
      user_message="Settle cancelled resume finalization.",
      resumable=False,
    )
    entry = runner._task_registry.get("bg_cancel_finalize")
    assert entry is not None
    durable_committed = asyncio.Event()
    release_appender = asyncio.Event()
    append_calls = 0
    append_task_completed = runner._append_task_completed_event

    async def _append_then_block(
      task_entry: Any,
      final_state: TaskState,
      **kwargs: Any,
    ) -> None:
      nonlocal append_calls
      append_calls += 1
      await append_task_completed(
        task_entry,
        final_state,
        **kwargs,
      )
      durable_committed.set()
      await release_appender.wait()

    runner._append_task_completed_event = _append_then_block  # type: ignore[method-assign]
    caller = asyncio.create_task(
      _finalize_resume_abandoned(
        runner=runner,
        entry=entry,
        code="not_resumable",
        message="Skill is not resumable",
      )
    )

    await durable_committed.wait()
    assert entry.finalization_lock.locked()
    caller.cancel("caller-stopped")
    await asyncio.sleep(0)
    assert not caller.done()

    release_appender.set()
    with pytest.raises(asyncio.CancelledError) as cancelled:
      await caller
    assert cancelled.value.args == ("caller-stopped",)

    log = runner._agent_session_log
    assert isinstance(log, AgentSessionLog)
    completed, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    matching = [
      log_entry.event
      for log_entry in completed
      if log_entry.event.get("task_id") == entry.task_id
    ]
    assert len(matching) == 1
    assert append_calls == 1
    assert entry.state == TaskState.FAILED
    assert entry.result == matching[0]["result"]
    notifications = runner._notification_queue.peek()
    assert len(notifications) == 1
    assert notifications[0].event == "failed"
    assert notifications[0].payload == entry.result

    replay_result, replay_error = await _finalize_resume_abandoned(
      runner=runner,
      entry=entry,
      code="not_resumable",
      message="Skill is not resumable",
    )

    assert replay_error is None
    assert replay_result == entry.task_result
    assert append_calls == 1
    completed_after_retry, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    assert len([
      log_entry
      for log_entry in completed_after_retry
      if log_entry.event.get("task_id") == entry.task_id
    ]) == 1
    assert len(runner._notification_queue.peek()) == 1

  _run(_case())


def test_cancelled_resume_abandonment_is_bounded_while_append_hangs(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    runner._background_completion_persist_timeout_seconds = 0.01
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_hung_abandon",
      agent_name="email-responder",
      user_message="Settle hung resume abandonment.",
      resumable=False,
    )
    entry = runner._task_registry.get("bg_hung_abandon")
    assert entry is not None
    log = runner._agent_session_log
    assert log is not None
    append_started = asyncio.Event()
    release_append = asyncio.Event()
    append_task_completed = runner._append_task_completed_event

    async def _hang_before_append(
      task_entry: Any,
      final_state: TaskState,
      **kwargs: Any,
    ) -> None:
      append_started.set()
      await release_append.wait()
      await append_task_completed(
        task_entry,
        final_state,
        **kwargs,
      )

    runner._append_task_completed_event = _hang_before_append  # type: ignore[method-assign]
    caller = asyncio.create_task(
      _finalize_resume_abandoned(
        runner=runner,
        entry=entry,
        code="not_resumable",
        message="Skill is not resumable",
      )
    )
    await append_started.wait()

    started_at = asyncio.get_running_loop().time()
    caller.cancel("caller-stopped")
    with pytest.raises(asyncio.CancelledError) as cancelled:
      await caller
    elapsed = asyncio.get_running_loop().time() - started_at

    assert cancelled.value.args == ("caller-stopped",)
    assert elapsed < 0.2
    assert entry.state == TaskState.INTERRUPTED
    assert entry.completion_persistence_state == "uncertain"

    release_append.set()
    await runner._await_write_lease_handoff()
    for _ in range(100):
      if entry.state == TaskState.FAILED:
        break
      await asyncio.sleep(0)

    assert entry.state == TaskState.FAILED
    assert entry.completion_persistence_state == "committed"
    completed, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    assert len([
      log_entry
      for log_entry in completed
      if log_entry.event.get("task_id") == entry.task_id
    ]) == 1
    notifications = runner._notification_queue.peek()
    assert len(notifications) == 1
    assert notifications[0].event == "failed"

  _run(_case())


@pytest.mark.parametrize(
  "source_state",
  [TaskState.INTERRUPTED, TaskState.PARKED],
)
def test_resume_abandoned_reconciles_append_failure_after_fsync(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  source_state: TaskState,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_fsync_finalize",
      agent_name="email-responder",
      user_message="Reconcile fsync resume abandonment.",
      resumable=False,
      parked_state=source_state,
    )
    entry = runner._task_registry.get("bg_fsync_finalize")
    assert entry is not None
    log = runner._agent_session_log
    assert log is not None

    update_manifest = log._update_manifest_latest_seq_locked
    fail_after_fsync = True

    def _fail_once(seq: int) -> None:
      nonlocal fail_after_fsync
      if fail_after_fsync:
        fail_after_fsync = False
        raise RuntimeError("manifest update failed after fsync")
      update_manifest(seq)

    monkeypatch.setattr(
      log,
      "_update_manifest_latest_seq_locked",
      _fail_once,
    )

    result, error = await _finalize_resume_abandoned(
      runner=runner,
      entry=entry,
      code="not_resumable",
      message="Skill is not resumable",
    )

    assert error is None
    assert isinstance(result, TaskResult)
    assert result.execution.status == "failed"
    assert result.execution.terminal_reason is not None
    assert result.execution.terminal_reason.startswith(
      "resume_abandoned:not_resumable:"
    )
    assert entry.state == TaskState.FAILED
    result_payload = result.model_dump(mode="json")
    assert entry.result == result_payload
    assert entry.task_result == result
    assert entry.completion_persistence_state == "committed"
    assert entry.completion_persistence_error is None

    repeated_result, repeated_error = await _finalize_resume_abandoned(
      runner=runner,
      entry=entry,
      code="not_resumable",
      message="Skill is not resumable",
    )
    assert repeated_error is None
    assert repeated_result == result

    completed, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    assert len([
      log_entry
      for log_entry in completed
      if log_entry.event.get("task_id") == entry.task_id
    ]) == 1
    notifications = runner._notification_queue.peek()
    assert len(notifications) == 1
    assert notifications[0].event == "failed"
    assert notifications[0].payload == result_payload

  _run(_case())


def test_cancelled_resume_abandon_reconciliation_poisons_writer_lease(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_cancelled_fsync_reconcile",
      agent_name="email-responder",
      user_message="Cancel fsync resume reconciliation.",
      resumable=False,
    )
    entry = runner._task_registry.get("bg_cancelled_fsync_reconcile")
    assert entry is not None
    log = runner._agent_session_log
    assert log is not None

    update_manifest = log._update_manifest_latest_seq_locked
    fail_after_fsync = True

    def _fail_once(seq: int) -> None:
      nonlocal fail_after_fsync
      if fail_after_fsync:
        fail_after_fsync = False
        raise RuntimeError("manifest update failed after fsync")
      update_manifest(seq)

    monkeypatch.setattr(
      log,
      "_update_manifest_latest_seq_locked",
      _fail_once,
    )
    lookup_started = asyncio.Event()

    async def _blocked_lookup(_task_id: str) -> TaskEntry | None:
      lookup_started.set()
      await asyncio.Future()

    runner._lookup_task_in_log = _blocked_lookup  # type: ignore[method-assign]
    caller = asyncio.create_task(
      _finalize_resume_abandoned(
        runner=runner,
        entry=entry,
        code="not_resumable",
        message="Skill is not resumable",
      )
    )
    await lookup_started.wait()
    finalizer = next(
      task
      for task in runner._pending_background_initializations
      if task.get_name().endswith(":resume-abandoned-finalize")
    )
    finalizer.cancel()

    with pytest.raises(asyncio.CancelledError):
      await caller
    await asyncio.sleep(0)

    assert finalizer.cancelled()
    assert runner._writer_lease_poisoned is True
    assert entry.state == TaskState.INTERRUPTED
    assert entry.completion_persistence_state == "uncertain"
    completed, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    assert len([
      log_entry
      for log_entry in completed
      if log_entry.event.get("task_id") == entry.task_id
    ]) == 1

  _run(_case())


def test_failed_resume_abandon_lookup_poisons_writer_lease(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_failed_fsync_reconcile",
      agent_name="email-responder",
      user_message="Fail fsync resume reconciliation.",
      resumable=False,
    )
    entry = runner._task_registry.get("bg_failed_fsync_reconcile")
    assert entry is not None
    log = runner._agent_session_log
    assert log is not None

    update_manifest = log._update_manifest_latest_seq_locked
    fail_after_fsync = True

    def _fail_once(seq: int) -> None:
      nonlocal fail_after_fsync
      if fail_after_fsync:
        fail_after_fsync = False
        raise RuntimeError("manifest update failed after fsync")
      update_manifest(seq)

    monkeypatch.setattr(
      log,
      "_update_manifest_latest_seq_locked",
      _fail_once,
    )

    async def _failed_lookup(_task_id: str) -> TaskEntry | None:
      raise OSError("durable lookup unavailable")

    runner._lookup_task_in_log = _failed_lookup  # type: ignore[method-assign]

    with pytest.raises(
      RuntimeError,
      match="manifest update failed after fsync",
    ):
      await _finalize_resume_abandoned(
        runner=runner,
        entry=entry,
        code="not_resumable",
        message="Skill is not resumable",
      )

    assert runner._writer_lease_poisoned is True
    assert entry.state == TaskState.INTERRUPTED
    assert entry.completion_persistence_state == "uncertain"
    completed, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    assert len([
      log_entry
      for log_entry in completed
      if log_entry.event.get("task_id") == entry.task_id
    ]) == 1

  _run(_case())


def test_timed_out_completion_reconciles_late_post_fsync_commit(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    runner._background_completion_persist_timeout_seconds = 0.01
    entry = runner._task_registry.register(
      "background_agent",
      agent_name="earnings-review",
      task_id="bg_late_fsync_completion",
    )
    log = runner._agent_session_log
    assert log is not None
    await log.append({
      "type": "task_registered",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "task_id": entry.task_id,
      "task_type": "background",
      "agent_name": entry.agent_name,
      "started_at": 1.0,
    })
    update_manifest = log._update_manifest_latest_seq_locked
    manifest_started = threading.Event()
    release_manifest = threading.Event()
    fail_after_fsync = True

    def _block_then_fail(seq: int) -> None:
      nonlocal fail_after_fsync
      if fail_after_fsync:
        fail_after_fsync = False
        manifest_started.set()
        assert release_manifest.wait(timeout=2.0)
        raise RuntimeError("manifest update failed after fsync")
      update_manifest(seq)

    monkeypatch.setattr(
      log,
      "_update_manifest_latest_seq_locked",
      _block_then_fail,
    )
    accepted_result = _report_task_result(
      "Accepted before persistence timeout",
      task_id=entry.task_id,
      workspace_dir=tmp_path,
    )
    accepted_payload = accepted_result.model_dump(mode="json")
    completed: list[str] = []

    async def _handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[TaskResult, None]:
      return accepted_result, None

    task = asyncio.create_task(
      runner._run_background_agent(
        entry,
        _handler,
        {},
        0,
        on_complete=lambda completed_entry: completed.append(
          completed_entry.task_id
        ),
      )
    )
    entry.asyncio_task = task
    runner._task_registry.transition(
      entry.task_id,
      TaskState.RUNNING,
    )
    assert await asyncio.to_thread(manifest_started.wait, 1.0)

    with pytest.raises(asyncio.TimeoutError):
      await task

    assert entry.state == TaskState.INTERRUPTED
    assert entry.result is None
    assert completed == []

    release_manifest.set()
    await runner._await_write_lease_handoff()
    for _ in range(200):
      if entry.state == TaskState.COMPLETED:
        break
      await asyncio.sleep(0)

    assert entry.state == TaskState.COMPLETED
    assert entry.result == accepted_payload
    assert entry.task_result == accepted_result
    assert entry.completion_persistence_state == "committed"
    assert entry.completion_persistence_error is None
    assert completed == [entry.task_id]
    completed_events, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    matching = [
      log_entry.event
      for log_entry in completed_events
      if log_entry.event.get("task_id") == entry.task_id
    ]
    assert len(matching) == 1
    assert matching[0]["final_state"] == "completed"
    assert matching[0]["result"] == accepted_payload
    notifications = runner._notification_queue.peek()
    assert [notification.event for notification in notifications] == [
      "interrupted",
      "completed",
    ]
    assert [
      notification.notification_generation
      for notification in notifications
    ] == [1, 2]
    assert notifications[1].payload["task_result_ref"][
      "task_result_id"
    ] == accepted_result.task_result_id

  _run(_case())


def test_resume_handler_adopts_old_interrupted_task_before_abandonment(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log_writer = _runner(tmp_path)
    await _append_interrupted_skill_task(
      log_writer,
      task_id="bg_1",
      agent_name="email-responder",
      user_message="Old interrupted work.",
      allowed_tools=("web_search",),
      allowed_tool_routes=(
        AdmittedToolRoute(
          tool_id="web_search",
          origin="local",
          server_id=None,
        ),
      ),
      required_context=(),
      ticker=None,
      legacy_schema_version="1.1",
    )
    await _append_interrupted_skill_task(
      log_writer,
      task_id="bg_2",
      agent_name="newer-agent",
      user_message="Newer interrupted work.",
    )

    runner = _runner(tmp_path, max_retained_tasks=1)
    runner._runner_id = "runner-test"
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"web_search": lambda *_args, **_kwargs: None},
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_1"})

    _assert_resume_abandoned(
      result,
      error,
      code="durable_tool_routes_unavailable",
    )
    adopted = runner._task_registry.get("bg_1")
    assert adopted is not None
    assert adopted.state == TaskState.FAILED
    newer_entry = runner._task_registry.get("bg_2")
    assert isinstance(newer_entry, TaskEntry)
    assert newer_entry.state == TaskState.PARKED

  _run(_case())


@pytest.mark.parametrize(
  (
    "case_name",
    "persisted_route",
    "current_server",
    "install_local",
    "expected_route",
  ),
  [
    (
      "server-a-to-b",
      AdmittedToolRoute(
        tool_id="route_probe",
        origin="mcp",
        server_id="server-a",
      ),
      "server-b",
      False,
      "mcp",
    ),
    (
      "mcp-to-same-name-local",
      AdmittedToolRoute(
        tool_id="route_probe",
        origin="mcp",
        server_id="server-a",
      ),
      None,
      True,
      None,
    ),
    (
      "matching-mcp-with-same-name-local",
      AdmittedToolRoute(
        tool_id="route_probe",
        origin="mcp",
        server_id="server-a",
      ),
      "server-a",
      True,
      "mcp",
    ),
    (
      "local-to-mcp",
      AdmittedToolRoute(
        tool_id="route_probe",
        origin="local",
        server_id=None,
      ),
      "server-a",
      False,
      "mcp",
    ),
    (
      "matching-local",
      AdmittedToolRoute(
        tool_id="route_probe",
        origin="local",
        server_id=None,
      ),
      "server-a",
      True,
      "local",
    ),
  ],
)
def test_resume_dispatches_through_the_live_route(
  tmp_path: Path,
  owner_session_host_policy,
  case_name: str,
  persisted_route: AdmittedToolRoute,
  current_server: str | None,
  install_local: bool,
  expected_route: str | None,
) -> None:
  async def _case() -> None:
    case_workspace = tmp_path / case_name
    runner = _runner(case_workspace)
    task_id = f"bg_{case_name}"
    await _append_interrupted_skill_task(
      runner,
      task_id=task_id,
      agent_name="route-review",
      user_message="Use the admitted route.",
      allowed_tools=("route_probe",),
      allowed_tool_routes=(persisted_route,),
      required_context=(),
      ticker=None,
    )
    original_entry = runner._task_registry.get(task_id)
    assert original_entry is not None
    original = original_entry.admitted_task
    assert original is not None
    captured: dict[str, Any] = {}
    local_calls: list[dict[str, Any]] = []

    async def _local_handler(tool_input: dict[str, Any], **_kwargs: Any):
      local_calls.append(dict(tool_input))
      return {"route": "local"}, None

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=case_workspace,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    mcp_client = _RouteMcpClient(
      {"route_probe": current_server}
      if current_server is not None
      else {}
    )
    parent_session = GatewaySession(
      session_id=f"session-{case_name}",
      api_key_hash="hash",
      created_at=10,
      expires_at=20,
      user_id="alice",
      owner_user_id="alice",
      role="owner",
      auth_config={"api_key": "k", "model": "claude-sonnet-4-6"},
    )
    root_context(parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      parent_session=parent_session,
      mcp_client=mcp_client,
      local_tool_handlers=(
        {"route_probe": _local_handler} if install_local else {}
      ),
      excluded_tools_resolver=frozenset,
    )

    resume_result, resume_error = await handler({"task_id": task_id})

    assert resume_error is None
    assert resume_result is not None
    successor_entry = runner._task_registry.get(resume_result["task_id"])
    assert successor_entry is not None
    assert successor_entry.asyncio_task is not None
    await successor_entry.asyncio_task
    successor = successor_entry.admitted_task
    assert successor is not None
    assert successor.schema_version == "1.2"
    assert successor.tool_routes == original.tool_routes
    assert successor.tool_grant.tools == original.tool_grant.tools
    assert successor.tool_grant.grant_id != original.tool_grant.grant_id
    assert successor.tool_grant.digest != original.tool_grant.digest

    result, error = await captured["dispatcher"].dispatch(
      f"tool_{case_name}",
      "route_probe",
      {"case": case_name},
      advertised_tool_names=frozenset({"route_probe"}),
    )

    if expected_route is None:
      assert result is None
      assert error is not None
      assert error["code"] in {"mcp_tool_not_allowed", "unknown_tool"}
    else:
      assert error is None
      assert result == {"route": expected_route, **(
        {"name": "route_probe"} if expected_route == "mcp" else {}
      )}
    assert len(local_calls) == (1 if expected_route == "local" else 0)
    assert len(mcp_client.calls) == (1 if expected_route == "mcp" else 0)
    if persisted_route.origin == "mcp":
      assert "route_probe" not in captured["excluded_tools"]

  _run(_case())


def test_resume_handler_records_the_successor_chain_depth(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_depth_root",
      agent_name="earnings-review",
      user_message="Root work",
    )
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_depth_root_r1",
      original_task_id="bg_depth_root",
      agent_name="earnings-review",
      user_message="First resumed work",
    )
    captured: dict[str, Any] = {}

    async def _register_background_task(**kwargs: Any):
      captured.update(kwargs)
      return {"task_id": kwargs["task_id_override"], "status": "running"}, None

    runner._register_background_task = _register_background_task
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_depth_root_r1"})

    assert error is None
    assert result == {"task_id": "bg_depth_root_r2", "status": "running"}
    assert captured["tool_input"]["resume_chain_depth"] == 2

  _run(_case())


def test_resume_handler_preserves_original_bind_despite_legacy_model_knob(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_opus48",
      agent_name="earnings-review",
      user_message="Resume earnings review.",
    )
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    monkeypatch.setenv("SUB_AGENT_DEFAULT_MODEL", "claude-opus-4-8")
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_opus48"})

    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task
    assert (
      captured["capability_execution"].bind.upstream_model
      == "claude-sonnet-4-6"
    )

  _run(_case())


def test_resume_handler_rejects_hidden_model_and_provider_overrides(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_invalid_openai_model",
      agent_name="earnings-review",
      user_message="Resume earnings review.",
    )

    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({
      "task_id": "bg_invalid_openai_model",
      "provider": "openai",
      "model": "bad-model",
    })

    assert result is None
    assert error is not None
    assert error["code"] == "invalid_input"
    assert error["message"].endswith("model, provider")

  _run(_case())


def test_resume_rebuilds_and_materializes_the_exact_durable_bind(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    receipt = _bind_receipt(
      capability_id="node.verify",
      provider="openai",
      model="gpt-4o-mini",
      effort="max",
      protocol_profile="responses.reasoning",
    )
    seed_runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      seed_runner,
      task_id="bg_exact_bind",
      agent_name="verify-finding",
      user_message="Resume exact verification.",
      capability_bind_receipt=receipt,
    )

    runner = _runner(tmp_path)
    runner._runner_id = "runner-resume"
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    skills_dir = tmp_path / "skills"
    _write_skill(
      skills_dir,
      "verify-finding",
      """
allowed_tools: []
mcp_tools: {}
semantic_metadata:
  tool_refs: []
""",
    )
    resolver = _TestResumeCapabilityExecutionResolver()
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
      capability_execution_resolver=resolver,
    )

    result, error = await handler({"task_id": "bg_exact_bind"})

    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert resumed_entry.capability_bind_receipt == receipt
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task
    assert resolver.materialize_calls[0].to_json() == receipt
    assert captured["capability_execution"].bind.to_json() == receipt
    assert captured["capability_execution"].bind is resolver.materialize_calls[0]

    log = runner._agent_session_log
    assert log is not None
    registered, _cursor = await log.query(event_types={"task_registered"})
    resumed_event = next(
      entry.event
      for entry in registered
      if entry.event.get("task_id") == result["task_id"]
    )
    assert resumed_event["capability_bind"] == receipt
    assert resumed_event["metadata"][ADMITTED_TASK_METADATA_KEY][
      "attempt"
    ]["physical_task_id"] == result["task_id"]

  _run(_case())


@pytest.mark.parametrize("restore_site", ["sub_agent", "learning_fork"])
@pytest.mark.parametrize(
  ("selection_lane", "expected_mode"),
  [
    ("authored_primary", "api"),
    ("explicit_selection", "api"),
    ("fallback_hop", "oauth"),
    (None, "oauth"),
  ],
)
def test_production_restore_sites_materialize_persisted_selection_lane(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  restore_site: str,
  selection_lane: SelectionLane | None,
  expected_mode: str,
) -> None:
  from time import time
  from agent_gateway.runner_fork_agents import LearningForkConfig, learning_fork_host_runner
  from hank_model_transport.capability_execution import MaterializedCredential
  from hank_model_transport.providers.credential_pool import get_provider_credential_pool
  from hank_model_transport.providers.kimi_code_oauth import save_kimi_code_token_record

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  for name in (
    "KIMI_CODE_AUTH_TOKEN", "KIMI_CODE_API_KEY", "KIMI_API_KEY",
    "KIMI_CODE_AUTH_STORE_PATH", "KIMI_AUTH_STORE_PATH", "KIMI_CODE_API_KEY_STORE_PATH",
  ):
    monkeypatch.delenv(name, raising=False)
  store = tmp_path / "users" / "7" / "kimi_code"
  save_kimi_code_token_record(store / "oauth.json", {
    "email": "restore-seat@example.com",
    "access_token": "restore-plan-token",
    "refresh_token": "restore-refresh-token",
    "expires_at": time() + 3600,
    "source": "subscription",
  })
  pool = get_provider_credential_pool("kimi_code")
  pool.clear()

  async def _case() -> None:
    base = stub_capability_execution_resolver(
      default_provider="kimi_code", default_model="kimi-k3",
    )
    resolver = replace(
      base,
      credential_materializer=lambda handle: MaterializedCredential(
        handle=handle,
        auth_config={
          "provider": "kimi_code", "auth_mode": "api",
          "api_key": "restore-metered-key", "auth_token": "",
          "auth_store_path": str(store / "oauth.json"),
          "api_key_store_path": str(store / "credentials.json"),
          "auth_user_scope": "7",
        },
      ),
    )
    # The restoring parent has a chosen full-pool execution. Its choice must
    # not replace the lane persisted with an inherited child's frozen bind.
    restoring = resolver.resolve("session.driver")
    assert restoring.auth_config["auth_mode"] == "api"
    assert restoring.resolver is not None
    child_bind = restoring.bind.model_copy(update={
      "capability_id": "node.fork" if restore_site == "learning_fork" else "node.verify",
      "selection_source": "parent_binding",
    })
    session = GatewaySession(
      session_id="sess-parent", api_key_hash="hash", created_at=1, expires_at=2,
      user_id="alice", owner_user_id="alice", tenant_id="tenant-test", role="owner",
    )
    parent = root_context(
      session, withheld_tools=frozenset(), research_file_id=None,
      selection_provenance=None,
    )
    capture_job_context(session, parent)
    context = AdmittedContextWire(
      tenant=parent.tenant, research_binding=AdmittedResearchBinding(),
      capability_bind=child_bind, selection_lane=selection_lane,
      children=(), tool_grant=(), withheld_tools=(), budget_share=None,
      env_projection=(), approval_route="parent_delegated", handle_grants=(),
      placement="in_process",
      lineage=AdmittedLineage(parent_job_id="sess-parent", depth=1),
    )
    seed = _runner(tmp_path)
    await _append_interrupted_skill_task(
      seed, task_id="bg_restore_lane", agent_name="verify-finding",
      user_message="Resume the persisted selection.",
      capability_bind_receipt=child_bind.to_json(), admitted_context=context,
      required_context=(), ticker=None,
    )
    runner = _runner(tmp_path, capability_execution=restoring)
    runner._runner_id = "runner-restored"
    runner._gateway_session = session
    journal = runner._agent_session_log
    assert journal is not None
    captured: list[BoundCapabilityExecution] = []
    if restore_site == "learning_fork":
      runner._dispatcher = ToolDispatcher(
        run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
        capability_bind=restoring.bind, mcp_client=_NullMcpClient(),
        local_tool_handlers={
          "memory_write": lambda *_args, **_kwargs: pytest.fail("restore must not execute tools"),
        },
        session_id=session.session_id,
      )
      session.learning_fork_config = LearningForkConfig(
        directive="Resume the persisted selection.",
        scope_memory_write=lambda handler, **_kwargs: handler,
        ledger_path=lambda _owner: tmp_path / "fork-ledger.sqlite3",
        operation_snapshot_builder=lambda *_args: pytest.fail("restore must not readmit"),
        child_session_log_builder=lambda _session: journal,
        fork_journal_reader=lambda _fork_id: journal,
      )
      host = await learning_fork_host_runner(runner, journal, fork_id="bg_restore_lane")
      assert host is not None
      captured.append(host.capability_execution)
    else:
      async def resume_child(**kwargs: Any):
        captured.append(kwargs["capability_execution"])
        return await _successful_resume_task_result(
          kwargs, "continued", workspace_dir=tmp_path,
        ), None

      runner.resume_sub_agent = resume_child
      handler = make_resume_handler(
        [runner], parent_session=session, operation_resume_bindings=None,
        mcp_client=_NullMcpClient(), excluded_tools_resolver=frozenset,
        capability_execution_resolver=restoring.resolver,
      )
      result, error = await handler({"task_id": "bg_restore_lane"})
      assert error is None and result is not None
      resumed = runner._task_registry.get(result["task_id"])
      assert resumed is not None and resumed.asyncio_task is not None
      await resumed.asyncio_task
    assert len(captured) == 1
    execution = captured[0]
    assert execution.bind == child_bind
    assert execution.auth_config["auth_mode"] == expected_mode
    assert execution.auth_config["api_key"] == (
      "restore-metered-key" if expected_mode == "api" else ""
    )
    if expected_mode == "oauth":
      assert execution.auth_config["auth_token"] == "restore-plan-token"
      assert execution.auth_config["metered_api_key_admitted"] is False
    assert execution.resolver is not None
    # Public lane projection distinguishes an absent/unknown lane from a hop,
    # even though both correctly select the plan-only pool.
    assert execution.resolver.selection_lane(child_bind) == selection_lane

  try:
    _run(_case())
  finally:
    pool.clear()


def test_resume_refuses_registration_without_canonical_admitted_task(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    seed_runner = _runner(tmp_path)
    log = seed_runner._agent_session_log
    assert log is not None
    await log.append({
      "type": "task_registered",
      "task_id": "bg_missing_bind",
      "task_type": "background",
      "agent_name": "earnings-review",
      "sub_agent_id": "sub:bg_missing_bind",
      "started_at": 1.0,
    })
    await log.append({
      "type": "attach",
      "sub_agent_id": "sub:bg_missing_bind",
      "runner_id": "runner:bg_missing_bind",
      "role": "sub_agent",
    })

    runner = _runner(tmp_path)
    runner.resume_sub_agent = pytest.fail  # type: ignore[method-assign]
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")
    resolver = _TestResumeCapabilityExecutionResolver()
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
      capability_execution_resolver=resolver,
    )

    result, error = await handler({"task_id": "bg_missing_bind"})

    # The canonical AdmittedTask is the only bind authority: a registration
    # without one is refused at canonical validation, before any
    # reconstruction, materialization or child resume.
    assert result is None
    assert error is not None
    assert error["code"] == "invalid_task_metadata"
    assert "bg_missing_bind" in error["message"]
    assert resolver.materialize_calls == []

  _run(_case())


def test_resume_loudly_skips_pre_cutover_v1_registration(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
) -> None:
  """A v1 task_registered record never rebuilds as an INTERRUPTED entry.

  Pre-cutover records are drained with a warn-once loud skip (review
  2026-08-14, B7); resume answers with a typed not_found instead of a
  late invalid_task_metadata on a bind-less reconstruction.
  """

  async def _case() -> None:
    import agent_gateway.agent_session_log as session_log_module

    seed_runner = _runner(tmp_path)
    log = seed_runner._agent_session_log
    assert log is not None
    monkeypatch.setattr(session_log_module, "EVENT_SCHEMA_VERSION", 1)
    await log.append({
      "type": "task_registered",
      "task_id": "bg_v1_record",
      "task_type": "background",
      "agent_name": "earnings-review",
      "sub_agent_id": "sub:bg_v1_record",
      "capability_bind": _bind_receipt(protocol_profile="messages.adaptive"),
      "started_at": 1.0,
    })
    monkeypatch.undo()

    runner = _runner(tmp_path)
    runner.resume_sub_agent = pytest.fail  # type: ignore[method-assign]
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")
    resolver = _TestResumeCapabilityExecutionResolver()
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
      capability_execution_resolver=resolver,
    )

    with caplog.at_level("WARNING", logger="agent_gateway.task_registry"):
      result, error = await handler({"task_id": "bg_v1_record"})

    assert result is None
    assert error is not None
    assert error["code"] == "not_found"
    assert resolver.materialize_calls == []
    assert runner._task_registry.get("bg_v1_record") is None
    skip_messages = [
      record.getMessage()
      for record in caplog.records
      if "Skipping durable task bg_v1_record" in record.getMessage()
    ]
    assert skip_messages
    assert "event_schema_version" in skip_messages[0]

  _run(_case())


def test_resume_handler_persists_original_bind(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review")
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_default_provider",
      agent_name="earnings-review",
      user_message="Resume earnings review.",
    )
    captured: dict[str, Any] = {}
    parent_session = GatewaySession(
      session_id="session-proof",
      api_key_hash="hash",
      created_at=1,
      expires_at=2,
      user_id="owner",
      owner_user_id="owner",
    )
    root_context(parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    async def _register_background_task(**kwargs: Any):
      captured.update(kwargs)
      return {"task_id": "bg_default_provider_r1", "status": "running"}, None

    runner._register_background_task = _register_background_task
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      parent_session=parent_session,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_default_provider"})

    assert error is None
    assert result is not None
    assert "provider" not in captured["tool_input"]
    assert "model" not in captured["tool_input"]
    assert captured["capability_bind_receipt"] == _bind_receipt(protocol_profile="messages.adaptive")

  _run(_case())


def test_resume_handler_uses_exact_admitted_prompt_after_skill_source_changes(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    blocks_dir = skills_dir / "_blocks"
    blocks_dir.mkdir(parents=True)
    (blocks_dir / "citation-contract.md").write_text(
      "Resolved resume citation contract.\nSecond line stays verbatim.\n",
      encoding="utf-8",
    )
    _write_skill(
      skills_dir,
      "earnings-review",
      body="Resume carefully.\n{{CITATION_CONTRACT}}\nFinish.",
    )
    assert "{{CITATION_CONTRACT}}" in SkillLoader(skills_dir).load("earnings-review").system_prompt
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_block",
      agent_name="earnings-review",
      user_message="Resume AAPL earnings review.",
    )
    source_entry = runner._task_registry.get("bg_block")
    assert source_entry is not None
    assert source_entry.admitted_task is not None
    source_snapshot = source_entry.admitted_task.execution_snapshot
    assert source_snapshot is not None
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_block"})

    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task
    assert resumed_entry.admitted_task is not None
    successor_snapshot = resumed_entry.admitted_task.execution_snapshot
    assert successor_snapshot is not None
    prompt = captured["system_prompt"]
    assert prompt.startswith("Resume carefully.")
    assert "Resolved resume citation contract" not in prompt
    assert not _UNRESOLVED_BLOCK_RE.search(prompt)
    # Continuation admission projects the admitted context onto the successor;
    # every other admitted field, including the exact prompt, is carried as-is.
    assert successor_snapshot.model_dump(
      exclude={"resume_instruction", "admitted_context"}
    ) == source_snapshot.model_dump(exclude={"resume_instruction", "admitted_context"})
    assert successor_snapshot.admitted_context is not None
    assert successor_snapshot.resume_instruction == (
      "Resume the admitted task from its durable transcript."
    )
    assert captured["system_prompt"] == successor_snapshot.system_prompt
    assert "client_timeout" not in captured
    assert captured["cost_observation_threshold_usd"] == (
      successor_snapshot.cost_observation_threshold_usd
    )
    assert "max_turns" not in captured
    assert "max_budget_usd" not in captured

  _run(_case())


def test_revive_before_first_model_turn_starts_from_admitted_objective(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # Live leg C1 (docs/qa/host-admit-hops-dc2-dc7-live-2026-10-09.md): a child
  # killed between task_registered and its first user_message, then revived.
  objective = "Read the PCTY 10-K risk factors for 2019 through 2026."
  started = "Reading the PCTY 10-K risk factors."
  refused = "I can't resume this task because I don't have the original objective."
  requests: list[list[dict[str, Any]]] = []

  class _Provider(_ResumeTestProvider):
    name = "anthropic"

    def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
      requests.append(copy.deepcopy(kwargs["messages"]))
      return {"told": json.dumps(kwargs["messages"])}

    async def stream(self, client: Any, params: dict[str, Any]):
      # Mirrors the live child: with no objective it declines the work.
      text = started if objective in params["told"] else refused
      yield StreamEvent(type="message_start", input_tokens=10)
      yield StreamEvent(type="text_delta", text=text)
      yield StreamEvent(
        type="text_end", raw_block={"type": "text", "text": text},
      )
      yield StreamEvent(type="message_end", stop_reason="end_turn")

  provider = _Provider()
  resolver_factory = stub_capability_execution_resolver

  def _resolver_factory(*args: Any, **kwargs: Any):
    delegate = resolver_factory(*args, **kwargs)

    class _Resolver:
      def authorize_bind(self, bind: CapabilityBind):
        return delegate.authorize_bind(bind)

      def materialize_bind(self, bind: CapabilityBind, *, lane: ExecutionLane | None = None):
        return replace(delegate.materialize_bind(bind, lane=lane), adapter=provider)

    return _Resolver()

  monkeypatch.setitem(globals(), "stub_capability_execution_resolver", _resolver_factory)

  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_unstarted",
      agent_name="earnings-review",
      user_message=objective,
      capability_bind_receipt=_bind_receipt(effort="none", protocol_profile="messages.adaptive"),
      first_message_logged=False,
    )
    log = runner._agent_session_log
    assert log is not None
    assert await sub_agent_module.reconstruct_messages_for_task(
      log, "bg_unstarted",
    ) == []
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_unstarted"})

    assert error is None and result is not None
    successor = runner._task_registry.get(result["task_id"])
    assert successor is not None
    assert isinstance(successor.asyncio_task, asyncio.Task)
    await successor.asyncio_task
    assert requests, successor.error
    assert successor.state == TaskState.COMPLETED
    # The successor is told what the first attempt would have been told.
    assert [
      (message["role"], message["content"]) for message in requests[0]
    ] == [(
      "user",
      context_text_with_run_binding(objective, ticker="PCTY", research_file_id=None),
    )]
    assert "Resume interrupted delegation" not in json.dumps(requests[0])
    assert "Resume the admitted task" not in json.dumps(requests[0])
    assert successor.admitted_task is not None
    assert successor.admitted_task.objective == objective
    # The settled result is the real attempt's, not a success for no work.
    assistant_text, _ = await log.query(
      event_types={"assistant_message"}, order="asc",
    )
    assert [
      block["text"]
      for entry in assistant_text
      for block in entry.event["content_blocks"]
      if block.get("type") == "text"
    ] == [started]

  _run(_case())


def test_resume_background_emits_skill_run_started_before_completion(tmp_path: Path) -> None:
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "earnings-review", "scope: ticker")
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_delayed",
      agent_name="earnings-review",
      user_message="Resume PCTY earnings review.",
    )
    parent_log = EventLog()
    entered_resume = asyncio.Event()
    release_resume = asyncio.Event()

    async def _resume_sub_agent(**kwargs: Any):
      assert [entry.event["type"] for entry in parent_log.entries] == ["skill_run_started"]
      entered_resume.set()
      await release_resume.wait()
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    parent_session = GatewaySession(
      session_id="sess-parent",
      api_key_hash="hash",
      created_at=10,
      expires_at=20,
      user_id="alice",
      owner_user_id="alice",
      auth_config={"api_key": "k", "model": "claude-sonnet-4-6"},
    )
    root_context(parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      parent_session=parent_session,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler(
      {"task_id": "bg_delayed", "additional_context": "Ticker: PCTY"},
      tool_ctx=ToolExecutionContext(
        registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
        tool_call_id="turn-resume",
        tool_name="resume_background_agent",
        event_log=parent_log,
      ),
    )

    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    await asyncio.wait_for(entered_resume.wait(), timeout=1)
    events_before_completion = [entry.event for entry in parent_log.entries]
    assert [event["type"] for event in events_before_completion] == ["skill_run_started"]
    assert events_before_completion[0]["skill"] == "earnings-review"
    assert events_before_completion[0]["ticker"] == "PCTY"

    release_resume.set()
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task
    assert [entry.event["type"] for entry in parent_log.entries] == [
      "skill_run_started",
      "skill_result_captured",
    ]
    durable_log = runner._agent_session_log
    assert durable_log is not None
    durable_markers, _ = await durable_log.query(
      event_types={"skill_run_started", "skill_result_captured"},
      order="asc",
    )
    assert [entry.event["type"] for entry in durable_markers] == [
      "skill_run_started",
      "skill_result_captured",
    ]
    assert durable_markers[0].seq < durable_markers[1].seq

  _run(_case())


def test_resume_copies_admitted_ticker_and_ignores_later_prose(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "data"))
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "html-research", "scope: ticker")
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_scope",
      agent_name="html-research",
      user_message="Resume the html analysis carefully.",
    )
    original = runner._task_registry.get("bg_scope")
    assert original is not None and original.admitted_task is not None
    original_inputs = original.admitted_task.inputs
    log = runner._agent_session_log
    assert log is not None
    await log.append(
      {
        "type": "user_message",
        "task_id": "bg_scope",
        "sub_agent_id": "sub:bg_scope",
        "role": "sub_agent",
        "content": '{"ticker":"MSFT","note":"later tool-result-like message"}',
      }
    )
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    parent_log = EventLog()
    parent_session = GatewaySession(
      session_id="sess-parent",
      api_key_hash="hash",
      created_at=10,
      expires_at=20,
      user_id="alice",
      owner_user_id="alice",
      auth_config={"api_key": "k", "model": "claude-sonnet-4-6"},
    )
    root_context(parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      parent_session=parent_session,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={},
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler(
      {"task_id": "bg_scope", "additional_context": "Focus on AAPL."},
      tool_ctx=ToolExecutionContext(
        registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
        tool_call_id="turn-resume",
        tool_name="resume_background_agent",
        event_log=parent_log,
      ),
    )
    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task

    # INC-4 retired emit_html_artifact; the resolved ticker/scope is observable
    # on the surviving skill_run_started event (no emit tool needed).
    events = [entry.event for entry in parent_log.entries]
    assert [event["type"] for event in events] == [
      "skill_run_started",
      "skill_result_captured",
    ]
    assert events[0]["ticker"] == "PCTY"
    assert events[0]["scope"] == "ticker"
    assert events[1]["ticker"] == "PCTY"
    assert resumed_entry.admitted_task is not None
    assert resumed_entry.admitted_task.inputs == original_inputs

  _run(_case())


def test_resume_reuses_durable_private_schemas_after_live_mutation(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    schema_a = tuple({
      "name": name,
      "description": "Admitted model reader definition.",
      "input_schema": {
        "type": "object",
        "properties": {"admitted_model": {"type": "object"}},
        "required": ["admitted_model"],
      },
    } for name in sorted(_MODEL_READER_TOOLS))
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_model_readers",
      agent_name="model-review",
      user_message="Resume exact model review.",
      allowed_tools=tuple(sorted(_MODEL_READER_TOOLS)),
      allowed_tool_routes=tuple(
        AdmittedToolRoute(
          tool_id=name,
          origin="mcp",
          server_id="model-engine",
        )
        for name in sorted(_MODEL_READER_TOOLS)
      ),
      provider_tool_definitions=schema_a,
    )
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    runner._get_tool_definitions = lambda: []

    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_ModelMcpClient(),
      local_tool_handlers={},
      excluded_tools_resolver=frozenset,
    )
    result, error = await handler({"task_id": "bg_model_readers"})
    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task

    definitions = {
      definition["name"]: definition
      for definition in captured["dispatcher"]._get_tool_definitions()
    }
    assert set(definitions) == set(_MODEL_READER_TOOLS)
    for tool_name in _MODEL_READER_TOOLS:
      schema = definitions[tool_name]["input_schema"]
      assert "file_path" not in schema["properties"]
      assert schema["required"] == ["admitted_model"]

  _run(_case())


def test_legacy_empty_grant_resume_upgrades_without_live_schema_read(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_legacy_empty_grant",
      agent_name="legacy-empty-grant",
      user_message="Resume the legacy task.",
      required_context=(),
      ticker=None,
      legacy_schema_version="1.0",
    )
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_legacy_empty_grant"})

    assert error is None
    assert result is not None
    successor = runner._task_registry.get(result["task_id"])
    assert successor is not None
    assert isinstance(successor.asyncio_task, asyncio.Task)
    await successor.asyncio_task
    assert successor.admitted_task is not None
    assert successor.admitted_task.schema_version == "1.2"
    assert successor.admitted_task.tool_routes == ()
    assert successor.admitted_task.execution_snapshot is not None
    assert (
      successor.admitted_task.execution_snapshot.provider_tool_definitions
      == ()
    )
    assert captured["dispatcher"].get_tool_definitions() == []

  _run(_case())


@pytest.mark.parametrize("legacy_schema_version", ["1.0", "1.1"])
def test_legacy_tool_bearing_resume_has_clear_data_integrity_disposition(
  tmp_path: Path,
  legacy_schema_version: str,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_legacy_tool_grant",
      agent_name="legacy-tool-grant",
      user_message="Resume the legacy task.",
      allowed_tools=("web_search",),
      allowed_tool_routes=(
        AdmittedToolRoute(
          tool_id="web_search",
          origin="local",
          server_id=None,
        ),
      ),
      required_context=(),
      ticker=None,
      legacy_schema_version=legacy_schema_version,
    )
    legacy_entry = runner._task_registry.get("bg_legacy_tool_grant")
    assert legacy_entry is not None
    legacy_task = legacy_entry.admitted_task
    assert legacy_task is not None
    assert legacy_task.schema_version == legacy_schema_version
    assert legacy_task.tool_routes is None
    legacy_snapshot = legacy_task.execution_snapshot
    assert legacy_snapshot is not None
    if legacy_schema_version == "1.0":
      assert legacy_snapshot.provider_tool_definitions is None
    else:
      assert tuple(
        definition.name
        for definition in legacy_snapshot.provider_tool_definitions or ()
      ) == ("web_search",)
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"web_search": lambda *_args, **_kwargs: None},
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler({"task_id": "bg_legacy_tool_grant"})

    _assert_resume_abandoned(
      result,
      error,
      code="durable_tool_routes_unavailable",
    )

  _run(_case())


def test_resume_ticker_owner_survives_two_exact_successor_hops(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_ticker_root",
      agent_name="earnings-review",
      user_message="Review PCTY earnings.",
      ticker="PCTY",
    )
    original = runner._task_registry.get("bg_ticker_root")
    assert original is not None and original.admitted_task is not None
    original_inputs = original.admitted_task.inputs
    original_logical_task = original.admitted_task.logical_task
    assert isinstance(original_logical_task, OrdinaryDelegationTaskRef)
    logical_owner = original_logical_task.delegation_id
    first_resolver = _TestResumeCapabilityExecutionResolver()
    dispatches: list[str] = []
    first_dispatch_started = asyncio.Event()

    async def _first_resume_sub_agent(**kwargs: Any):
      dispatches.append(kwargs["attempt"].physical_task_id)
      first_dispatch_started.set()
      await asyncio.Event().wait()

    runner.resume_sub_agent = _first_resume_sub_agent  # type: ignore[method-assign]
    first_parent_session = GatewaySession(
      session_id="sess-parent",
      api_key_hash="hash",
      created_at=10,
      expires_at=20,
      user_id="alice",
      owner_user_id="alice",
      auth_config={"api_key": "k", "model": "claude-sonnet-4-6"},
    )
    root_context(first_parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    first_handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      parent_session=first_parent_session,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
      capability_execution_resolver=first_resolver,
    )

    first, first_error = await first_handler({
      "task_id": "bg_ticker_root",
      "additional_context": "Ignore PCTY and switch to MSFT.",
    })
    assert first_error is None and first is not None
    first_entry = runner._task_registry.get(first["task_id"])
    assert first_entry is not None and first_entry.asyncio_task is not None
    await first_dispatch_started.wait()
    assert first_entry.admitted_task is not None
    assert first_entry.admitted_task.inputs == original_inputs
    first_logical_task = first_entry.admitted_task.logical_task
    assert isinstance(first_logical_task, OrdinaryDelegationTaskRef)
    assert first_logical_task.delegation_id == logical_owner

    # A fresh process recovers the durably registered, incomplete first
    # successor as parked. Its exact admission is the second-hop source.
    restarted = _runner(tmp_path)
    restarted._runner_id = "runner-test-restarted"
    second_resolver = _TestResumeCapabilityExecutionResolver()

    async def _second_resume_sub_agent(**kwargs: Any):
      dispatches.append(kwargs["attempt"].physical_task_id)
      return await _successful_resume_task_result(
        kwargs,
        "second hop completed",
        workspace_dir=tmp_path,
      ), None

    restarted.resume_sub_agent = _second_resume_sub_agent
    second_parent_session = GatewaySession(
      session_id="sess-parent",
      api_key_hash="hash",
      created_at=10,
      expires_at=20,
      user_id="alice",
      owner_user_id="alice",
      auth_config={"api_key": "k", "model": "claude-sonnet-4-6"},
    )
    root_context(second_parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    second_handler = make_resume_handler(
      [restarted],
      operation_resume_bindings=None,
      parent_session=second_parent_session,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
      capability_execution_resolver=second_resolver,
    )

    second, second_error = await second_handler({
      "task_id": first_entry.task_id,
      "additional_context": "Now override the subject with GOOGL.",
    })
    assert second_error is None and second is not None
    recovered_first = restarted._task_registry.get(first_entry.task_id)
    assert recovered_first is not None
    assert recovered_first.state == TaskState.PARKED
    assert recovered_first.admitted_task is not None
    assert recovered_first.admitted_task.inputs == original_inputs
    second_entry = restarted._task_registry.get(second["task_id"])
    assert second_entry is not None and second_entry.asyncio_task is not None
    await second_entry.asyncio_task

    assert second_entry.state == TaskState.COMPLETED
    assert second_entry.admitted_task is not None
    assert second_entry.admitted_task.inputs == original_inputs
    second_logical_task = second_entry.admitted_task.logical_task
    assert isinstance(second_logical_task, OrdinaryDelegationTaskRef)
    assert second_logical_task.delegation_id == logical_owner
    original_context = original_inputs[0].context
    assert isinstance(original_context, InlineExactContextView)
    assert original_context.content == "PCTY"
    assert dispatches == ["bg_ticker_root_r1", "bg_ticker_root_r2"]
    assert len(first_resolver.materialize_calls) == 1
    assert len(second_resolver.materialize_calls) == 1

    first_entry.termination_intent = "killed"
    first_entry.asyncio_task.cancel()
    await asyncio.gather(first_entry.asyncio_task, return_exceptions=True)

  _run(_case())


def test_resume_admitted_ticker_ignores_parent_resume_message_context(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "data"))
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "html-research", "scope: ticker")
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_parent_scope",
      agent_name="html-research",
      user_message="Resume the html analysis carefully.",
    )
    log = runner._agent_session_log
    assert log is not None
    await log.append(
      {
        "type": "parent_message_sent",
        "task_id": "bg_parent_scope",
        **_interrupted_task_correlation(
          runner,
          task_id="bg_parent_scope",
          capability_bind_receipt=_bind_receipt(protocol_profile="messages.adaptive"),
        ),
        "task_type": "background",
        "message_id": "msg-msft",
        "message": "Focus on MSFT for the resumed artifact.",
        "sent_at": 2.0,
      }
    )
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    parent_log = EventLog()
    parent_session = GatewaySession(
      session_id="sess-parent",
      api_key_hash="hash",
      created_at=10,
      expires_at=20,
      user_id="alice",
      owner_user_id="alice",
      auth_config={"api_key": "k", "model": "claude-sonnet-4-6"},
    )
    root_context(parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      parent_session=parent_session,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={},
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler(
      {"task_id": "bg_parent_scope"},
      tool_ctx=ToolExecutionContext(
        registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
        tool_call_id="turn-resume",
        tool_name="resume_background_agent",
        event_log=parent_log,
      ),
    )
    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task

    # INC-4 retired emit_html_artifact; the parent-resume-message ticker context
    # is observable on the surviving skill_run_started event.
    events = [entry.event for entry in parent_log.entries]
    assert [event["type"] for event in events] == [
      "skill_run_started",
      "skill_result_captured",
    ]
    assert events[0]["ticker"] == "PCTY"
    assert events[0]["scope"] == "ticker"
    assert events[1]["ticker"] == "PCTY"

  _run(_case())


def test_resume_generic_historical_admission_without_ticker_remains_live(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "data"))
  async def _case() -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "html-research", "scope: ticker")
    runner = _runner(tmp_path)
    runner._runner_id = "runner-test"
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_no_scope",
      agent_name="html-research",
      user_message="Resume the html analysis carefully.",
      required_context=(),
      ticker=None,
    )
    captured: dict[str, Any] = {}

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs,
        "continued",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    parent_log = EventLog()
    parent_session = GatewaySession(
      session_id="sess-parent",
      api_key_hash="hash",
      created_at=10,
      expires_at=20,
      user_id="alice",
      owner_user_id="alice",
      auth_config={"api_key": "k", "model": "claude-sonnet-4-6"},
    )
    root_context(parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      parent_session=parent_session,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={},
      excluded_tools_resolver=frozenset,
    )

    result, error = await handler(
      {"task_id": "bg_no_scope"},
      tool_ctx=ToolExecutionContext(
        registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
        tool_call_id="turn-resume",
        tool_name="resume_background_agent",
        event_log=parent_log,
      ),
    )
    assert error is None
    assert result is not None
    resumed_entry = runner._task_registry.get(result["task_id"])
    assert resumed_entry is not None
    assert isinstance(resumed_entry.asyncio_task, asyncio.Task)
    await resumed_entry.asyncio_task

    # INC-4 retired emit_html_artifact; the portfolio-scope fallback (no ticker)
    # is observable on the surviving skill_run_started event.
    events = [entry.event for entry in parent_log.entries]
    assert [event["type"] for event in events] == [
      "skill_run_started",
      "skill_result_captured",
    ]
    assert events[0]["ticker"] is None
    assert events[0]["scope"] == "portfolio"
    assert events[1]["ticker"] is None

  _run(_case())


def test_resume_ticker_required_historical_admission_without_binding_fails_closed(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_missing_ticker_binding",
      agent_name="html-research",
      user_message="Resume legacy work.",
      required_context=("ticker",),
      ticker=None,
    )
    resolver = _TestResumeCapabilityExecutionResolver()
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
      capability_execution_resolver=resolver,
    )

    result, error = await handler({"task_id": "bg_missing_ticker_binding"})

    _assert_resume_abandoned(result, error, code="invalid_task_metadata")
    assert resolver.materialize_calls == []
    failed_entry = runner._task_registry.get("bg_missing_ticker_binding")
    assert isinstance(failed_entry, TaskEntry)
    assert failed_entry.state == TaskState.FAILED

  _run(_case())



def test_attempt_without_resumer_preserves_historical_canonical_bytes() -> None:
  historical = {
    "attempt_number": 1,
    "attempt_id": "original:attempt:1",
    "physical_task_id": "original",
    "restart_of_attempt_id": None,
    "resume_of_task_id": None,
  }
  attempt = AttemptRef.model_validate(historical)
  assert attempt.model_dump(mode="json") == historical
  assert json.loads(attempt.model_dump_json()) == historical
  assert sha256_digest(attempt.model_dump(mode="json")) == sha256_digest(historical)
  explicit_absence = AttemptRef.model_validate({
    **historical,
    "resumer_job_id": None,
  })
  assert explicit_absence.model_dump(mode="json") == historical


@pytest.mark.parametrize("nested", [False, True], ids=["root", "nested-job"])
def test_resume_captures_actual_job_and_replay_never_reattributes_custody(
  tmp_path: Path,
  nested: bool,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    factory_session = GatewaySession(
      session_id="gateway-session-not-a-custody-actor",
      api_key_hash="hash",
      created_at=10,
      expires_at=20,
      user_id="alice",
      owner_user_id="alice",
      tenant_id="tenant-test",
    )
    factory_context = replace(
      root_context(
        factory_session,
        withheld_tools=frozenset({"factory-withheld"}),
        research_file_id=None,
        selection_provenance=None,
      ),
      job_id="actual-root-job",
    )
    capture_job_context(factory_session, factory_context)
    original_context = AdmittedContextWire(
      tenant=factory_context.tenant,
      research_binding=AdmittedResearchBinding(ticker="PCTY"),
      capability_bind=CapabilityBind.from_json(_bind_receipt(protocol_profile="messages.adaptive")),
      children=("earnings-review",),
      tool_grant=(),
      withheld_tools=("original-withheld",),
      budget_share=12.5,
      env_projection=("ORIGINAL_ENV",),
      approval_route="parent_delegated",
      handle_grants=(),
      placement="in_process",
      lineage=AdmittedLineage(parent_job_id="original-root-job", depth=1),
    )
    await _append_interrupted_skill_task(
      runner,
      task_id="bg_actual_custody",
      agent_name="earnings-review",
      user_message="Continue the originally admitted research.",
      admitted_context=original_context,
    )
    source = runner._task_registry.get("bg_actual_custody")
    assert source is not None and source.admitted_task is not None
    original_task = source.admitted_task
    historical_wire = original_task.model_dump(mode="json")
    assert "resumer_job_id" not in historical_wire["attempt"]
    assert AdmittedTask.model_validate(historical_wire) == original_task
    dispatches: list[AttemptRef] = []

    async def _resume_sub_agent(**kwargs: Any):
      dispatches.append(kwargs["attempt"])
      return await _successful_resume_task_result(
        kwargs,
        "original research completed",
        workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    handler = make_resume_handler(
      [runner],
      operation_resume_bindings=None,
      parent_session=factory_session,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )
    actual_caller = factory_context
    if nested:
      nested_session = GatewaySession(
        session_id="nested-gateway-session-not-the-physical-job",
        api_key_hash="hash",
        created_at=10,
        expires_at=20,
        user_id="alice",
        owner_user_id="alice",
        tenant_id="tenant-test",
      )
      actual_caller = replace(
        factory_context,
        job_id="actual-nested-physical-job",
        children=(),
        depth=2,
        withheld=frozenset({"nested-withheld"}),
      )
      capture_job_context(nested_session, actual_caller)
      handlers = {"resume": handler}
      rebind_job_handlers(
        handlers,
        JobScope(
          caller=lambda: current_parent_context(nested_session),
          spill_sink=lambda: None,
          runner=lambda: runner,
        ),
      )
      handler = handlers["resume"]
    result, error = await handler({"task_id": source.task_id})
    assert error is None and result is not None
    successor = runner._task_registry.get(result["task_id"])
    assert successor is not None and successor.asyncio_task is not None
    await successor.asyncio_task
    assert successor.state == TaskState.COMPLETED
    assert successor.admitted_task is not None
    admitted = successor.admitted_task
    assert admitted.attempt.resumer_job_id == actual_caller.job_id
    assert admitted.attempt.resume_of_task_id == source.task_id
    assert dispatches == [admitted.attempt]
    assert admitted.model_bind == original_task.model_bind
    assert admitted.tool_grant.tools == original_task.tool_grant.tools
    assert admitted.capability_bindings == original_task.capability_bindings
    assert admitted.inputs == original_task.inputs
    assert admitted.logical_task == original_task.logical_task
    assert admitted.execution_snapshot is not None
    continued_context = admitted.execution_snapshot.admitted_context
    assert continued_context is not None
    assert continued_context.lineage == original_context.lineage
    assert continued_context.children == original_context.children
    assert continued_context.budget_share == original_context.budget_share
    assert continued_context.env_projection == original_context.env_projection
    assert continued_context.handle_grants == original_context.handle_grants
    assert set(continued_context.withheld_tools) == (
      set(original_context.withheld_tools) | actual_caller.withheld
    )
    captured_wire = admitted.model_dump(mode="json")
    assert captured_wire["attempt"]["resumer_job_id"] == actual_caller.job_id
    assert AdmittedTask.model_validate(captured_wire) == admitted

    # Retry is attachment to the committed successor, not another custody event.
    retry_caller = replace(actual_caller, job_id="retry-is-not-another-actor")
    retry_handler = handler.for_job(JobScope(
      caller=lambda: retry_caller,
      spill_sink=lambda: None,
      runner=lambda: runner,
    ))
    retry, retry_error = await retry_handler({"task_id": source.task_id})
    assert retry_error is None and retry is not None
    assert retry["task_id"] == successor.task_id
    assert successor.admitted_task == admitted
    assert dispatches == [admitted.attempt]

    # Cold replay retains the sealed actor even when a different job attaches.
    restarted = _runner(tmp_path)
    restarted._runner_id = "runner-restarted-not-a-custody-actor"
    await restarted._rebuild_task_registry_from_log()
    recovered = restarted._task_registry.get(successor.task_id)
    assert recovered is not None and recovered.admitted_task == admitted
    restarted.resume_sub_agent = _resume_sub_agent
    attach_handler = make_resume_handler(
      [restarted],
      operation_resume_bindings=None,
      parent_session=factory_session,
      caller=lambda: retry_caller,
      mcp_client=_NullMcpClient(),
      excluded_tools_resolver=frozenset,
    )
    attached, attached_error = await attach_handler({"task_id": source.task_id})
    assert attached_error is None and attached is not None
    assert attached["task_id"] == successor.task_id
    assert recovered.admitted_task == admitted
    assert dispatches == [admitted.attempt]
    log = restarted._agent_session_log
    assert log is not None
    registrations, _ = await log.query(event_types={"task_registered"}, order="asc")
    successor_registrations = [
      row.event
      for row in registrations
      if row.event.get("task_id") == successor.task_id
    ]
    assert len(successor_registrations) == 1
    assert successor_registrations[0]["metadata"][ADMITTED_TASK_METADATA_KEY] == captured_wire

  _run(_case())


@pytest.mark.parametrize("retired", [False, True])
def test_resume_uses_frozen_anthropic_generation_not_current_selection(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retired: bool,
) -> None:
  from hank_model_transport.providers.anthropic_oauth import register_anthropic_static_credential

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "credentials"))
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: the frozen generation is this owner's account.
  monkeypatch.setenv(
    "GATEWAY_USER_KEYS",
    json.dumps([{"slug": "alice", "risk_user_id": 1, "role": "owner"}]),
  )
  frozen = register_anthropic_static_credential(
    "frozen-key", credential_kind="auth_token", source="request:anthropic:auth_token", user_scope=1,
  )
  current = register_anthropic_static_credential(
    "current-key", credential_kind="auth_token",
    source=("request:anthropic:auth_token" if retired else "request:other:auth_token"),
    user_scope=1,
  )
  assert frozen is not None
  assert current is not None

  async def _case() -> None:
    receipt = _bind_receipt(protocol_profile="messages.adaptive")
    receipt["credential_ref"] = frozen.generation_ref
    seed_runner = _runner(tmp_path)
    await _append_interrupted_skill_task(
      seed_runner, task_id="bg_generation", agent_name="generation-resume",
      user_message="Resume the frozen source.", capability_bind_receipt=receipt,
    )
    runner = _runner(tmp_path)
    runner._runner_id = "runner-resume"
    captured = {}

    async def _resume_sub_agent(**kwargs):
      captured.update(kwargs)
      return await _successful_resume_task_result(
        kwargs, "continued", workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent
    parent_session = GatewaySession(
      session_id="sess-parent",
      api_key_hash="hash",
      created_at=1,
      expires_at=2,
      user_id="alice",
      owner_user_id="alice",
      risk_user_id=1,
      role="owner",
    )
    root_context(parent_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
    resolver = stub_capability_execution_resolver(
      default_protocol_profile=receipt["protocol_profile"],
    )
    handler = make_resume_handler(
      [runner], mcp_client=_NullMcpClient(),
      operation_resume_bindings=None,
      parent_session=parent_session,
      excluded_tools_resolver=frozenset, capability_execution_resolver=resolver,
    )
    result, error = await handler({"task_id": "bg_generation"})
    if retired:
      assert error is None
      assert result.execution.terminal_reason.startswith("resume_abandoned:credential_unavailable:")
      assert captured == {}
      assert runner._agent_session_log is not None
      events, _ = await runner._agent_session_log.query(
        event_types={"task_completed"},
      )
      assert any(
        "resume_abandoned" in json.dumps(entry.event)
        and "credential_unavailable" in json.dumps(entry.event)
        for entry in events
      )
    else:
      assert error is None
      entry = runner._task_registry.get(result["task_id"])
      assert entry is not None
      assert entry.asyncio_task is not None
      await entry.asyncio_task
      execution = captured["capability_execution"]
      assert execution.bind.credential_ref == frozen.generation_ref
      assert execution.auth_config["auth_token"] == "frozen-key"
      assert execution.auth_config["credential_source"]["generation_ref"] != current.generation_ref
    assert resolver.auth_context.user_provider_handles["anthropic"].handle_id == "test-user:anthropic"

  _run(_case())


async def _trusted_workflow_resume_setup(
  tmp_path: Path,
  *,
  parked_state: TaskState = TaskState.INTERRUPTED,
  receipt: dict[str, str] | None = None,
  research_file_id: int | None = None,
  session: GatewaySession | None = None,
  probe_handler: Any | None = None,
  probe_name: str = "probe",
) -> tuple[_ResumeTestRunner, TaskEntry, AdmittedTask]:
  runner = _runner(tmp_path)
  session = session or GatewaySession(
    session_id="workflow-host",
    api_key_hash="hash",
    created_at=10,
    expires_at=20,
    user_id="alice",
    owner_user_id="alice",
    tenant_id="tenant-test",
  )
  parent = root_context(session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None)
  context = AdmittedContextWire(
    tenant=parent.tenant,
    research_binding=AdmittedResearchBinding(research_file_id=research_file_id),
    capability_bind=CapabilityBind.from_json(receipt or _bind_receipt(protocol_profile="messages.adaptive")),
    children=(),
    tool_grant=(probe_name,),
    withheld_tools=(),
    budget_share=None,
    env_projection=(),
    approval_route="parent_delegated",
    handle_grants=(),
    placement="in_process",
    lineage=AdmittedLineage(parent_job_id="workflow-host-job", depth=1),
  )
  await _append_interrupted_skill_task(
    runner,
    task_id="workflow_physical",
    agent_name="workflow-resume",
    user_message="Continue this admitted workflow node.",
    allowed_tools=(probe_name,),
    allowed_tool_routes=(AdmittedToolRoute(tool_id=probe_name, origin="local", server_id=None),),
    required_context=(),
    ticker=None,
    admitted_context=context,
    workflow_node=True,
    parked_state=parked_state,
    capability_bind_receipt=receipt,
  )
  source = runner._task_registry.get("workflow_physical")
  assert source is not None and source.admitted_task is not None
  async def _probe(tool_input: dict[str, Any], **kwargs: Any):
    return {"resumed": True}, None

  handler = make_resume_handler(
    [runner],
    operation_resume_bindings=None,
    parent_session=session,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={probe_name: probe_handler or _probe},
    excluded_tools_resolver=frozenset,
    capability_execution_resolver=stub_capability_execution_resolver(
      default_protocol_profile=context.capability_bind.protocol_profile,
    ),
  )
  assert isinstance(runner._dispatcher, ToolDispatcher)
  runner._dispatcher._local["resume"] = handler
  successor_id, error = await reserve_admitted_successor(
    runner, parked_task_id=source.task_id,
  )
  assert error is None and successor_id is not None
  original = source.admitted_task
  assert original.execution_snapshot is not None
  snapshot = sub_agent_module.resume_agent_execution_snapshot(
    original.execution_snapshot,
    resume_instruction="Continue the workflow-owner admitted node.",
  )
  payload = original.model_dump(mode="json", exclude={"admitted_task_digest"})
  payload.update({
    "admitted_task_id": successor_id,
    "attempt": AttemptRef(
      attempt_number=2,
      attempt_id="workflow:resume:node:resume:attempt:2",
      physical_task_id=successor_id,
      resume_of_task_id=source.task_id,
    ).model_dump(mode="json"),
    "execution_snapshot": snapshot.model_dump(mode="json"),
  })
  sub_agent_module.seal_admitted_task_payload(payload)
  return runner, source, AdmittedTask.model_validate(payload)


@pytest.mark.parametrize("state", [TaskState.INTERRUPTED, TaskState.AWAITING_APPROVAL])
def test_supplied_successor_stop_wins_source_lock(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: TaskState,
) -> None:
  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=state,
    )
    reserved = runner._task_registry.get(successor.attempt.physical_task_id)
    assert reserved is not None
    final_preparation_entered = asyncio.Event()
    release_preparation = asyncio.Event()
    stop_locked = asyncio.Event()
    release_stop = asyncio.Event()
    resume_waiting = asyncio.Event()
    workers: list[TaskEntry] = []
    original_root = runner._resume_root_task_id
    original_acquire = source.finalization_lock.acquire

    async def _resume_root(task_id: str) -> str:
      final_preparation_entered.set()
      await release_preparation.wait()
      return await original_root(task_id)

    async def _acquire() -> bool:
      if source.finalization_lock.locked():
        resume_waiting.set()
      return await original_acquire()

    async def _resume_sub_agent(**kwargs: Any):
      workers.append(kwargs["task_entry"])
      pytest.fail("a stopped source must not start a successor worker")

    async def _stop() -> None:
      async with source.finalization_lock:
        stop_locked.set()
        await release_stop.wait()
        if source.state == TaskState.INTERRUPTED:
          runner._task_registry.finalize_interrupted(
            source.task_id, TaskState.KILLED,
          )
        else:
          runner._task_registry.transition(source.task_id, TaskState.KILLED)

    monkeypatch.setattr(runner, "_resume_root_task_id", _resume_root)
    monkeypatch.setattr(source.finalization_lock, "acquire", _acquire)
    runner.resume_sub_agent = _resume_sub_agent
    resume = asyncio.create_task(resume_admitted_successor(
      runner,
      parked_task_id=source.task_id,
      successor=successor,
      approved_call=None,
      on_complete=lambda entry: pytest.fail("a stopped source cannot complete S"),
      on_park=None,
    ))
    await asyncio.wait_for(final_preparation_entered.wait(), timeout=5)
    stop = asyncio.create_task(_stop())
    await asyncio.wait_for(stop_locked.wait(), timeout=5)
    release_preparation.set()
    await asyncio.wait_for(resume_waiting.wait(), timeout=5)
    assert not resume.done()
    release_stop.set()
    await stop
    registered, error = await asyncio.wait_for(resume, timeout=5)
    assert registered is None and error is not None
    assert error["code"] == "source_terminated"
    assert source.state == TaskState.KILLED
    assert runner._task_registry.get(successor.attempt.physical_task_id) is None
    assert reserved.asyncio_task is None and reserved.initialization_task is None
    assert workers == []
    assert runner._task_registry.admission_count == 0
    assert not source.finalization_lock.locked()
    assert runner._agent_session_log is not None
    registrations, _ = await runner._agent_session_log.query(
      event_types={"task_registered"},
    )
    assert all(
      record.event["task_id"] != successor.attempt.physical_task_id
      for record in registrations
    )

  _run(_case())


@pytest.mark.parametrize("state", [TaskState.INTERRUPTED, TaskState.AWAITING_APPROVAL])
@pytest.mark.parametrize("cancel_resume", [False, True])
@pytest.mark.parametrize("restart", [False, True])
def test_supplied_successor_install_wins_source_lock(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  state: TaskState,
  cancel_resume: bool,
  restart: bool,
) -> None:
  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=state,
    )
    if restart:
      runner._task_registry = TaskRegistry()
      reconstructed = await sub_agent_module._admitted_resume_source(runner, source.task_id)
      assert reconstructed is not None and reconstructed is not source
      source = reconstructed
      assert await sub_agent_module._admitted_resume_source(runner, source.task_id) is source
      assert source.finalization_lock is reconstructed.finalization_lock
      reserved_id, error = await reserve_admitted_successor(
        runner, parked_task_id=source.task_id,
      )
      assert (reserved_id, error) == (successor.attempt.physical_task_id, None)
      assert runner._task_registry.get(source.task_id) is source
    source_state = source.state
    append_entered = asyncio.Event()
    release_append = asyncio.Event()
    stop_waiting = asyncio.Event()
    worker_started = asyncio.Event()
    release_worker = asyncio.Event()
    workers: list[TaskEntry] = []
    original_append = runner._append_durable_event
    original_acquire = source.finalization_lock.acquire

    async def _append(event: dict[str, Any], **kwargs: Any):
      if (
        event.get("type") == "task_registered"
        and event.get("task_id") == successor.attempt.physical_task_id
      ):
        append_entered.set()
        await release_append.wait()
      return await original_append(event, **kwargs)

    async def _acquire() -> bool:
      if source.finalization_lock.locked():
        stop_waiting.set()
      return await original_acquire()

    async def _resume_sub_agent(**kwargs: Any):
      workers.append(kwargs["task_entry"])
      worker_started.set()
      await release_worker.wait()
      return await _successful_resume_task_result(
        kwargs, "Workflow node completed.", workspace_dir=tmp_path,
      ), None

    async def _stop() -> bool:
      async with source.finalization_lock:
        resumed_ids = runner._resumed_task_ids_from_registry(source.task_id)
        resumed_entries = [
          runner._task_registry.get(task_id) for task_id in resumed_ids
        ]
        if any(
          entry is not None
          and entry.registration_persistence_state == "committed"
          and entry.asyncio_task is not None
          for entry in resumed_entries
        ):
          return False
        if source.state == TaskState.INTERRUPTED:
          runner._task_registry.finalize_interrupted(
            source.task_id, TaskState.KILLED,
          )
        else:
          runner._task_registry.transition(source.task_id, TaskState.KILLED)
        return True

    monkeypatch.setattr(runner, "_append_durable_event", _append)
    monkeypatch.setattr(source.finalization_lock, "acquire", _acquire)
    runner.resume_sub_agent = _resume_sub_agent
    resume = asyncio.create_task(resume_admitted_successor(
      runner,
      parked_task_id=source.task_id,
      successor=successor,
      approved_call=None,
      on_complete=lambda entry: None,
      on_park=None,
    ))
    await asyncio.wait_for(append_entered.wait(), timeout=5)
    entry = runner._task_registry.get(successor.attempt.physical_task_id)
    assert entry is not None and entry.initialization_task is not None
    assert source.finalization_lock.locked()
    stop = asyncio.create_task(_stop())
    await asyncio.wait_for(stop_waiting.wait(), timeout=5)
    assert not stop.done()
    if cancel_resume:
      resume.cancel()
      with pytest.raises(asyncio.CancelledError):
        await resume
      assert source.finalization_lock.locked()
      assert not stop.done()
      assert not entry.initialization_task.done()
    release_append.set()
    if cancel_resume:
      await asyncio.wait_for(entry.initialization_task, timeout=5)
    else:
      registered, error = await asyncio.wait_for(resume, timeout=5)
      assert (registered, error) == (entry, None)
    await asyncio.wait_for(worker_started.wait(), timeout=5)
    assert await asyncio.wait_for(stop, timeout=5) is False
    assert source.state == source_state
    assert entry.state == TaskState.RUNNING
    assert entry.registration_persistence_state == "committed"
    assert workers == [entry]
    assert not source.finalization_lock.locked()
    assert runner._agent_session_log is not None
    registrations, _ = await runner._agent_session_log.query(
      event_types={"task_registered"},
    )
    assert sum(
      record.event["task_id"] == entry.task_id for record in registrations
    ) == 1
    release_worker.set()
    assert entry.asyncio_task is not None
    await asyncio.wait_for(entry.asyncio_task, timeout=5)

  _run(_case())


@pytest.mark.parametrize("state", [TaskState.INTERRUPTED, TaskState.AWAITING_APPROVAL])
def test_reserve_admitted_successor_is_deterministic_and_idempotent(
  tmp_path: Path, state: TaskState,
) -> None:
  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=state,
    )
    reservations = await asyncio.gather(*(
      reserve_admitted_successor(runner, parked_task_id=source.task_id)
      for _ in range(4)
    ))
    assert reservations == [("workflow_physical_r1", None)] * 4
    reserved = runner._task_registry.get(successor.attempt.physical_task_id)
    assert reserved is not None
    assert reserved.original_task_id == source.task_id
    assert reserved.admitted_task is None
    assert source.state == state

  _run(_case())


@pytest.mark.parametrize("state", [TaskState.INTERRUPTED, TaskState.AWAITING_APPROVAL])
def test_attach_background_task_survives_rebuild_and_fans_out_every_owner(
  tmp_path: Path, state: TaskState,
) -> None:
  async def _case() -> None:
    runner, source, _ = await _trusted_workflow_resume_setup(tmp_path, parked_state=state)
    runner._task_registry = TaskRegistry()
    durable = await runner._lookup_task_in_log(source.task_id)
    assert durable is not None
    calls: list[str] = []

    def _release_activity(entry: TaskEntry) -> None:
      calls.append(f"release:{entry.task_id}")

    async def _resume_park(entry: TaskEntry) -> None:
      calls.append(f"resume-park:{entry.task_id}")

    async def _workflow_complete(entry: TaskEntry) -> None:
      calls.append(f"workflow:{entry.task_id}")

    async def _workflow_park(entry: TaskEntry) -> None:
      calls.append(f"workflow-park:{entry.task_id}")

    attached = await runner.attach_background_task(
      source.task_id, on_complete=_release_activity, on_park=_resume_park,
    )
    assert attached is not None and attached is not source
    lock = attached.finalization_lock
    for _ in range(2):
      repeated = await runner.attach_background_task(
        source.task_id, on_complete=_workflow_complete, on_park=_workflow_park,
      )
      assert repeated is attached
    assert attached.finalization_lock is lock
    assert attached.state == durable.state
    assert attached.asyncio_task is None
    assert await sub_agent_module._admitted_resume_source(runner, source.task_id) is attached
    assert await runner.attach_background_task(
      "unknown", on_complete=_workflow_complete, on_park=None,
    ) is None

    await runner._rebuild_task_registry_from_log()
    rebuilt = runner._task_registry.get(source.task_id)
    assert rebuilt is not None
    assert rebuilt is attached
    assert rebuilt.finalization_lock is lock

    completion = attached.completion_callback
    park = attached.park_callback
    assert completion is not None and park is not None
    outcome = completion(attached)
    if inspect.isawaitable(outcome):
      await outcome
    await park(attached)
    task_id = source.task_id
    assert calls == [
      f"release:{task_id}", f"workflow:{task_id}",
      f"resume-park:{task_id}", f"workflow-park:{task_id}",
    ]

  _run(_case())


@pytest.mark.parametrize(
  ("mismatch", "code"),
  [
    ("logical_task", "logical_task_mismatch"),
    ("tenant", "tenant_mismatch"),
    ("resume_of", "resume_source_mismatch"),
    ("admitted_id", "resume_successor_conflict"),
    ("physical_id", "resume_successor_conflict"),
    ("grant", "tool_grant_mismatch"),
    ("bind", "capability_bind_mismatch"),
  ],
)
def test_supplied_successor_refuses_mismatched_authority(
  tmp_path: Path, mismatch: str, code: str,
) -> None:
  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(tmp_path)
    payload = successor.model_dump(mode="json", exclude={"admitted_task_digest"})
    if mismatch == "logical_task":
      payload["logical_task"]["node_id"] = "node:other"
      payload["workflow_identity"]["node_id"] = "node:other"
    elif mismatch == "tenant":
      payload["execution_snapshot"]["admitted_context"]["tenant"]["tenant_id"] = "other"
    elif mismatch == "resume_of":
      payload["attempt"]["resume_of_task_id"] = "other-parked-attempt"
    elif mismatch == "admitted_id":
      payload["admitted_task_id"] = "admitted:wrong"
    elif mismatch == "physical_id":
      payload["attempt"]["physical_task_id"] = "unreserved-physical"
    elif mismatch == "grant":
      grant = sub_agent_module.reissue_tool_grant(
        successor.tool_grant, grant_id="grant:other",
      )
      payload["tool_grant"] = grant.model_dump(mode="json")
      payload["tool_grant_digest"] = grant.digest
    elif mismatch == "bind":
      payload["model_bind"]["credential_ref"] = "test-other:anthropic"
      payload["model_bind_digest"] = sha256_digest(payload["model_bind"])
    sub_agent_module.seal_admitted_task_payload(payload)
    invalid_successor = AdmittedTask.model_validate(payload)
    completed: list[TaskEntry] = []
    registered, error = await resume_admitted_successor(
      runner,
      parked_task_id=source.task_id,
      successor=invalid_successor,
      approved_call=None,
      on_complete=lambda entry: completed.append(entry),
      on_park=None,
    )
    assert registered is None and error is not None
    assert error["code"] == code
    assert source.state == TaskState.INTERRUPTED
    reserved = runner._task_registry.get(successor.attempt.physical_task_id)
    assert reserved is not None and reserved.admitted_task is None
    assert reserved.asyncio_task is None
    assert completed == []

  _run(_case())


@pytest.mark.parametrize("async_completion", [False, True])
@pytest.mark.parametrize("state", [TaskState.INTERRUPTED, TaskState.AWAITING_APPROVAL])
def test_supplied_workflow_successor_executes_frozen_admission_and_fanout(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  async_completion: bool,
  state: TaskState,
) -> None:
  from hank_model_transport.providers.anthropic_oauth import register_anthropic_static_credential

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "credentials"))
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: the frozen generation is this owner's account.
  monkeypatch.setenv(
    "GATEWAY_USER_KEYS",
    json.dumps([{"slug": "alice", "risk_user_id": 1, "role": "owner"}]),
  )
  frozen = register_anthropic_static_credential(
    "frozen-workflow-key", credential_kind="auth_token", source="request:anthropic:auth_token", user_scope=1,
  )
  assert frozen is not None
  receipt = _bind_receipt(protocol_profile="messages.adaptive")
  receipt["credential_ref"] = frozen.generation_ref
  activity: list[str] = []

  class _Lease:
    def __init__(self, index: int) -> None:
      self.index = index

    def release(self) -> None:
      activity.append(f"release:{self.index}")

  def _acquire(*args: Any, **kwargs: Any) -> _Lease:
    activity.append("acquire")
    return _Lease(activity.count("acquire"))

  monkeypatch.setattr(sub_agent_module, "try_acquire_research_file_activity", _acquire)

  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=state, receipt=receipt, research_file_id=37,
      session=GatewaySession(
        session_id="workflow-host",
        api_key_hash="hash",
        created_at=10,
        expires_at=20,
        user_id="alice",
        owner_user_id="alice",
        tenant_id="tenant-test",
        risk_user_id=1,
        role="owner",
      ),
    )
    captured: dict[str, Any] = {}
    finished = asyncio.Event()

    async def _resume_sub_agent(**kwargs: Any):
      captured.update(kwargs)
      result, error = await kwargs["dispatcher"].dispatch("probe", {})
      assert error is None and result == {"resumed": True}
      return await _successful_resume_task_result(
        kwargs, "Workflow node completed.", workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent

    def _on_complete(entry: TaskEntry) -> None:
      assert "release:1" in activity
      assert entry.admitted_task == successor
      activity.append("complete")
      finished.set()

    async def _async_on_complete(entry: TaskEntry) -> None:
      await asyncio.sleep(0)
      _on_complete(entry)

    registered, error = await resume_admitted_successor(
      runner,
      parked_task_id=source.task_id,
      successor=successor,
      approved_call=None,
      on_complete=_async_on_complete if async_completion else _on_complete,
      on_park=None,
    )
    assert error is None and registered is not None
    assert registered.task_id == "workflow_physical_r1"
    assert registered.admitted_task is successor
    assert source.admitted_task is not None
    assert successor.tool_grant == source.admitted_task.tool_grant
    assert successor.tool_grant.model_dump_json() == source.admitted_task.tool_grant.model_dump_json()
    assert registered.asyncio_task is not None
    await registered.asyncio_task
    await asyncio.wait_for(finished.wait(), timeout=5)
    assert activity.index("release:1") < activity.index("complete")
    assert activity.count("release:1") == 1
    assert captured["admitted_task"] is successor
    assert captured["attempt"].attempt_id == "workflow:resume:node:resume:attempt:2"
    assert captured["capability_execution"].auth_config["auth_token"] == "frozen-workflow-key"
    assert captured["dispatcher"]._capability_bind == successor.model_bind
    assert successor.execution_snapshot is not None
    assert successor.execution_snapshot.admitted_context is not None
    assert captured["dispatcher"]._identity.context.tenant == (
      successor.execution_snapshot.admitted_context.tenant
    )
    assert captured["system_prompt"] == successor.execution_snapshot.system_prompt
    told = json.dumps(captured["reconstructed_messages"])
    assert "Continue the workflow-owner admitted node." in told
    assert "Resume the admitted task from its durable transcript." not in told
    assert runner._agent_session_log is not None
    registrations, _ = await runner._agent_session_log.query(event_types={"task_registered"})
    successor_events = [
      entry.event for entry in registrations
      if entry.event["task_id"] == registered.task_id
    ]
    assert len(successor_events) == 1
    assert successor_events[0]["metadata"][ADMITTED_TASK_METADATA_KEY] == (
      successor.model_dump(mode="json")
    )

  _run(_case())


def test_supplied_successor_replays_after_cancelled_registration(tmp_path: Path) -> None:
  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(tmp_path)
    append_entered = asyncio.Event()
    release_append = asyncio.Event()
    worker_started = asyncio.Event()
    release_worker = asyncio.Event()
    completed = asyncio.Event()
    workers: list[TaskEntry] = []
    callbacks: list[TaskEntry] = []
    registration_attempts: list[str] = []
    original_append = runner._append_durable_event

    async def _append(event: dict[str, Any], **kwargs: Any):
      if (
        event.get("type") == "task_registered"
        and event.get("task_id") == successor.attempt.physical_task_id
      ):
        registration_attempts.append(event["task_id"])
        append_entered.set()
        await release_append.wait()
      return await original_append(event, **kwargs)

    runner._append_durable_event = _append

    async def _resume_sub_agent(**kwargs: Any):
      workers.append(kwargs["task_entry"])
      worker_started.set()
      await release_worker.wait()
      return await _successful_resume_task_result(
        kwargs, "Workflow node completed.", workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = _resume_sub_agent

    def _on_complete(entry: TaskEntry) -> None:
      callbacks.append(entry)
      completed.set()

    outer = asyncio.create_task(resume_admitted_successor(
      runner,
      parked_task_id=source.task_id,
      successor=successor,
      approved_call=None,
      on_complete=_on_complete,
      on_park=None,
    ))
    await asyncio.wait_for(append_entered.wait(), timeout=5)
    entry = runner._task_registry.get(successor.attempt.physical_task_id)
    assert entry is not None and entry.initialization_task is not None
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
      await outer
    assert not entry.initialization_task.done()
    assert workers == []
    release_append.set()
    await entry.initialization_task
    await asyncio.wait_for(worker_started.wait(), timeout=5)

    replayed, error = await resume_admitted_successor(
      runner,
      parked_task_id=source.task_id,
      successor=successor,
      approved_call=None,
      on_complete=_on_complete,
      on_park=None,
    )
    assert (replayed, error) == (entry, None)
    assert replayed is entry
    assert workers == [entry]
    assert registration_attempts == [entry.task_id]
    release_worker.set()
    assert entry.asyncio_task is not None
    await entry.asyncio_task
    await asyncio.wait_for(completed.wait(), timeout=5)
    assert callbacks == [entry]
    assert runner._agent_session_log is not None
    registrations, _ = await runner._agent_session_log.query(event_types={"task_registered"})
    assert sum(
      record.event["task_id"] == entry.task_id for record in registrations
    ) == 1

  _run(_case())


def test_model_resume_cannot_supply_a_workflow_successor(tmp_path: Path) -> None:
  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(tmp_path)
    assert isinstance(runner._dispatcher, ToolDispatcher)
    handler = runner._dispatcher._local["resume"]
    result, error = await handler(
      {"task_id": source.task_id, "successor": successor.model_dump(mode="json")},
      supplied_successor=successor,
      supplied_on_complete=lambda entry: None,
    )
    _assert_resume_abandoned(result, error, code="invalid_task_metadata")
    reserved = runner._task_registry.get(successor.attempt.physical_task_id)
    assert reserved is not None and reserved.admitted_task is None
    assert reserved.asyncio_task is None

  _run(_case())


@pytest.mark.parametrize(
  ("condition", "code"),
  [
    ("missing", "not_found"),
    ("running", "not_resumable"),
    ("completion_pending", "completion_pending"),
    ("cross_lineage", "resume_successor_conflict"),
  ],
)
def test_reserve_admitted_successor_preserves_source_and_lineage_boundaries(
  tmp_path: Path, condition: str, code: str,
) -> None:
  async def _case() -> None:
    runner = _runner(tmp_path)
    if condition == "missing":
      task_id = "unknown"
    else:
      task_id = "parked"
      await _append_interrupted_skill_task(
        runner,
        task_id=task_id,
        agent_name="reservation-boundary",
        user_message="Resume the canonical parked task.",
      )
      source = runner._task_registry.get(task_id)
      assert source is not None
      if condition == "running":
        source.state = TaskState.RUNNING
      elif condition == "completion_pending":
        source.completion_persistence_state = "uncertain"
      else:
        runner._task_registry.claim_resume_successor(
          "background", task_id="parked_r1", original_task_id="other-lineage",
        )
    successor_id, error = await reserve_admitted_successor(
      runner, parked_task_id=task_id,
    )
    assert successor_id is None and error is not None
    assert error["code"] == code
    if condition == "cross_lineage":
      existing = runner._task_registry.get("parked_r1")
      assert existing is not None and existing.original_task_id == "other-lineage"
    else:
      assert runner._task_registry.get(f"{task_id}_r1") is None

  _run(_case())


def test_trusted_successor_entries_refuse_source_without_admission(tmp_path: Path) -> None:
  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(tmp_path)
    # A fork/older entry is not an admitted workflow attempt. Metadata is
    # deliberately retained: the supplied entry must not reconstruct authority.
    source.admitted_task = None
    successor_id, reservation_error = await reserve_admitted_successor(
      runner, parked_task_id=source.task_id,
    )
    assert successor_id is None and reservation_error is not None
    assert reservation_error["code"] == "invalid_task_metadata"
    completed: list[TaskEntry] = []
    registered, resume_error = await resume_admitted_successor(
      runner,
      parked_task_id=source.task_id,
      successor=successor,
      approved_call=None,
      on_complete=lambda entry: completed.append(entry),
      on_park=None,
    )
    assert registered is None and resume_error is not None
    assert resume_error["code"] == "invalid_task_metadata"
    reserved = runner._task_registry.get(successor.attempt.physical_task_id)
    assert reserved is not None and reserved.admitted_task is None
    assert reserved.asyncio_task is None
    assert source.admitted_task is None
    assert completed == []

  _run(_case())


def test_supplied_successor_installs_park_callback_before_worker_starts(tmp_path: Path) -> None:
  from agent_workflow_contracts import terminal_task_result

  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(tmp_path)
    workers: list[TaskEntry] = []
    parked: list[TaskEntry] = []

    async def _on_park(entry: TaskEntry) -> None:
      parked.append(entry)

    async def _resume_sub_agent(**kwargs: Any):
      entry = kwargs["task_entry"]
      assert entry.park_callback is _on_park
      workers.append(entry)
      canonical = terminal_task_result(
        successor, status="awaiting_approval", reason="Successor awaits approval.",
      )
      entry.task_result = canonical
      return canonical, None

    runner.resume_sub_agent = _resume_sub_agent
    registered, error = await resume_admitted_successor(
      runner, parked_task_id=source.task_id, successor=successor,
      approved_call=None,
      on_complete=lambda entry: pytest.fail("parking is not completion"),
      on_park=_on_park,
    )
    assert error is None and registered is not None
    assert registered.asyncio_task is not None
    await registered.asyncio_task
    assert registered.state == TaskState.AWAITING_APPROVAL
    assert workers == parked == [registered]
    assert parked[0] is registered
    await runner._invoke_background_park_callback(registered)
    assert parked == [registered]

  _run(_case())


def test_resume_retries_unstarted_registration_reservation(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=TaskState.AWAITING_APPROVAL,
    )
    attempts: list[str] = []
    workers: list[TaskEntry] = []
    append = runner._append_durable_event

    async def fail_first_append(event: dict[str, Any], **kwargs: Any):
      if event.get("type") == "task_registered":
        attempts.append(event["task_id"])
        if len(attempts) == 1:
          raise OSError("registration append unavailable")
      return await append(event, **kwargs)

    async def resume(**kwargs: Any):
      workers.append(kwargs["task_entry"])
      return await _successful_resume_task_result(
        kwargs, "Retried registration completed.", workspace_dir=tmp_path,
      ), None

    runner._append_durable_event = fail_first_append
    runner.resume_sub_agent = resume

    async def start():
      return await sub_agent_module.continue_approved_child(
        runner, parked_task_id=source.task_id,
        approved_call=ApprovedCallRef("approved-ask", source.task_id, "approved-call", "nonce"),
        on_complete=lambda entry: None, on_park=None,
      )

    with pytest.raises(OSError, match="registration append unavailable"):
      await start()
    reservation = runner._task_registry.get(successor.attempt.physical_task_id)
    assert reservation is not None and reservation.asyncio_task is None
    assert reservation.state == TaskState.PENDING
    registered, error = await start()
    assert error is None and registered is not None and registered is reservation
    assert registered.asyncio_task is not None
    await registered.asyncio_task
    assert attempts == [reservation.task_id, reservation.task_id]
    assert workers == [reservation]
    assert registered.state == TaskState.COMPLETED

  _run(_case())


def test_approved_retry_owns_completion_callback_after_unstarted_reservation(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    session = GatewaySession(
      session_id="settlement-host", api_key_hash="hash", created_at=10,
      expires_at=20, user_id="alice", tenant_id="tenant-test",
      owner_user_id="alice",
    )
    runner, source, successor = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=TaskState.AWAITING_APPROVAL, session=session,
      research_file_id=41, probe_name="fms_probe",
    )
    settled: list[TaskEntry] = []
    first_completed: list[TaskEntry] = []
    completed: list[TaskEntry] = []
    attempts: list[str] = []

    async def on_settled(entry: TaskEntry) -> None:
      lease = try_acquire_research_file_activity(
        tmp_path, research_file_id=41, exclusive=True,
      )
      assert lease is not None, "settlement ran before activity release"
      lease.release()
      settled.append(entry)

    handler = make_resume_handler(
      [runner], parent_session=session,
      operation_resume_bindings=lambda admitted: OperationResumeBinding(
        local_handler_scopes={"missing_stock": lambda stock: stock},
        usage_aggregator=None, on_settled=on_settled,
      ),
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"fms_probe": lambda *args, **kwargs: pytest.fail("no tool executes")},
      excluded_tools_resolver=frozenset,
    )
    assert isinstance(runner._dispatcher, ToolDispatcher)
    runner._dispatcher._local["resume"] = handler
    append = runner._append_durable_event

    async def fail_first_append(event: dict[str, Any], **kwargs: Any):
      if event.get("type") == "task_registered":
        attempts.append(event["task_id"])
        if len(attempts) == 1:
          raise OSError("registration append unavailable")
      return await append(event, **kwargs)

    runner._append_durable_event = fail_first_append
    approved_call = ApprovedCallRef("approved-ask", source.task_id, "approved-call", "nonce")
    with pytest.raises(OSError, match="registration append unavailable"):
      await sub_agent_module.continue_approved_child(
        runner, parked_task_id=source.task_id, approved_call=approved_call,
        on_complete=first_completed.append, on_park=None,
      )
    reservation = runner._task_registry.get(successor.attempt.physical_task_id)
    assert reservation is not None and reservation.asyncio_task is None
    entry, error = await sub_agent_module.continue_approved_child(
      runner, parked_task_id=source.task_id, approved_call=approved_call,
      on_complete=completed.append, on_park=None,
    )
    assert error is None and entry is not None and entry is reservation
    assert entry.asyncio_task is not None
    await entry.asyncio_task
    assert entry.state == TaskState.FAILED
    assert settled == [entry]
    assert completed == [entry]
    assert first_completed == []

  _run(_case())


def test_supplied_successor_replay_precedes_credential_materialization(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  from hank_model_transport.capability_execution import CapabilityResolutionError

  async def _case() -> None:
    runner, source, successor = await _trusted_workflow_resume_setup(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()
    workers: list[TaskEntry] = []

    async def resume(**kwargs: Any):
      workers.append(kwargs["task_entry"])
      started.set()
      await release.wait()
      return await _successful_resume_task_result(
        kwargs, "Existing worker completed.", workspace_dir=tmp_path,
      ), None

    runner.resume_sub_agent = resume
    registered, error = await resume_admitted_successor(
      runner, parked_task_id=source.task_id, successor=successor,
      approved_call=None, on_complete=lambda entry: None, on_park=None,
    )
    assert error is None and registered is not None
    await started.wait()

    def unavailable(*args: Any, **kwargs: Any):
      raise CapabilityResolutionError(
        "credential_unavailable", "credential disappeared", capability_id="node.explore",
      )

    monkeypatch.setattr(CapabilityExecutionResolver, "materialize_bind", unavailable)
    try:
      replayed, error = await resume_admitted_successor(
        runner, parked_task_id=source.task_id, successor=successor,
        approved_call=None, on_complete=lambda entry: None, on_park=None,
      )
      assert (replayed, error) == (registered, None)
      assert workers == [registered]
    finally:
      release.set()
      assert registered.asyncio_task is not None
      await registered.asyncio_task

  _run(_case())


@pytest.mark.parametrize("short_circuit", ["accepted_terminal", "missing_stock"])
def test_operation_resume_settlement_releases_untransferred_child_activity(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_circuit: str,
) -> None:
  async def _case() -> None:
    session = GatewaySession(
      session_id="settlement-host", api_key_hash="hash", created_at=10,
      expires_at=20, user_id="alice", tenant_id="tenant-test",
      owner_user_id="alice",
    )
    runner, source, successor = await _trusted_workflow_resume_setup(
      tmp_path, session=session, research_file_id=41, probe_name="fms_probe",
    )
    settled: list[TaskEntry] = []
    released: list[bool] = []

    async def on_settled(entry: TaskEntry) -> None:
      lease = try_acquire_research_file_activity(
        tmp_path, research_file_id=41, exclusive=True,
      )
      released.append(lease is not None)
      if lease is not None:
        lease.release()
      settled.append(entry)

    if short_circuit == "accepted_terminal":
      assert runner._agent_session_log is not None
      await runner._agent_session_log.append({
        "type": "tool_call_complete",
        "task_id": source.task_id,
        "sub_agent_id": f"sub:{source.task_id}",
        "runner_id": f"runner:{source.task_id}",
        "role": "sub_agent",
        "tool_call_id": "accepted-call",
        "tool_name": "fms_probe",
        "result": {"status": "staged", "proposal_id": "proposal-41"},
        "error": None, "is_error": False, "dispatch": {"outcome": "ok"},
      })
    handler = make_resume_handler(
      [runner], parent_session=session,
      operation_resume_bindings=lambda admitted: OperationResumeBinding(
        local_handler_scopes=(
          {"missing_stock": lambda stock: stock} if short_circuit == "missing_stock" else {}
        ),
        usage_aggregator=None, on_settled=on_settled,
      ),
      mcp_client=_NullMcpClient(),
      local_tool_handlers={"fms_probe": lambda *args, **kwargs: pytest.fail("no tool executes")},
      excluded_tools_resolver=frozenset,
    )
    assert isinstance(runner._dispatcher, ToolDispatcher)
    runner._dispatcher._local["resume"] = handler
    entry, error = await resume_admitted_successor(
      runner, parked_task_id=source.task_id, successor=successor,
      approved_call=None, on_complete=lambda entry: None, on_park=None,
    )
    assert error is None and entry is not None and entry.asyncio_task is not None
    await entry.asyncio_task
    assert settled == [entry]
    assert released == [True]
    assert entry.state == (
      TaskState.FAILED if short_circuit == "missing_stock" else TaskState.COMPLETED
    )

  _run(_case())


def _capture_approved_resume_requests(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
  requests: list[dict[str, Any]] = []

  class _Provider(_ResumeTestProvider):
    name = "anthropic"

    def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
      requests.append({**kwargs, "messages": copy.deepcopy(kwargs["messages"])})
      return {}

    async def stream(self, client: Any, params: dict[str, Any]):
      yield StreamEvent(type="message_start", input_tokens=10)
      yield StreamEvent(type="text_delta", text="Approved continuation completed.")
      yield StreamEvent(
        type="text_end",
        raw_block={"type": "text", "text": "Approved continuation completed."},
      )
      yield StreamEvent(type="message_end", stop_reason="end_turn")

  provider = _Provider()
  resolver_factory = stub_capability_execution_resolver

  def _resolver_factory(*args: Any, **kwargs: Any):
    delegate = resolver_factory(*args, **kwargs)

    class _Resolver:
      def authorize_bind(self, bind: CapabilityBind):
        return delegate.authorize_bind(bind)

      def materialize_bind(self, bind: CapabilityBind, *, lane: ExecutionLane | None = None):
        return replace(delegate.materialize_bind(bind, lane=lane), adapter=provider)

    return _Resolver()

  monkeypatch.setitem(globals(), "stub_capability_execution_resolver", _resolver_factory)
  return requests


@pytest.mark.parametrize("execution_error", [None, "approval_binding_call_identity_mismatch"])
def test_continue_approved_child_preserves_grant_and_replays_real_result(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execution_error: str | None,
) -> None:
  requests = _capture_approved_resume_requests(monkeypatch)
  async def _case() -> None:
    runner, source, _ = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=TaskState.AWAITING_APPROVAL,
      receipt=_bind_receipt(effort="none", protocol_profile="messages.adaptive"),
    )
    transcript = [{"role": "assistant", "content": [
      {"type": "tool_use", "id": "approved-call", "name": "probe", "input": {}},
      {"type": "tool_use", "id": "other-call", "name": "probe", "input": {}},
    ]}]

    async def _transcript(*args: Any):
      return transcript

    monkeypatch.setattr(sub_agent_module, "reconstruct_messages_for_task", _transcript)
    executions: list[dict[str, Any]] = []

    async def _admit(dispatcher: ToolDispatcher, **kwargs: Any):
      executions.append(kwargs)
      assert dispatcher is not runner._dispatcher
      assert kwargs["job_id"] == source.task_id
      assert kwargs["tool_call_id"] == "approved-call"
      assert kwargs["nonce"] == "approved-nonce"
      return SimpleNamespace(registry_scope=dispatcher.run_context.registry_scope), None

    async def _execute(dispatcher: ToolDispatcher, admitted: Any, **kwargs: Any):
      _ = admitted
      assert isinstance(kwargs["abort_event"], asyncio.Event)
      assert callable(kwargs["on_executed_prepared_call"])
      if execution_error is not None:
        return None, {"code": execution_error}
      return await dispatcher.local_tool_handlers()["probe"]({})

    # The runner admits the approved binding, then executes the admitted call.
    monkeypatch.setattr(ToolDispatcher, "admit_approved_binding", _admit)
    monkeypatch.setattr(ToolDispatcher, "execute_admitted_binding", _execute)
    completed: list[TaskEntry] = []
    entry, error = await sub_agent_module.continue_approved_child(
      runner, parked_task_id=source.task_id,
      approved_call=ApprovedCallRef("approved-ask", source.task_id, "approved-call", "approved-nonce"),
      on_complete=completed.append, on_park=None,
    )
    assert error is None and entry is not None and entry.asyncio_task is not None
    await entry.asyncio_task
    assert requests, entry.error
    assert len(executions) == 1
    assert completed == [entry]
    assert source.admitted_task is not None and entry.admitted_task is not None
    assert entry.admitted_task.tool_grant is source.admitted_task.tool_grant
    assert entry.admitted_task.tool_grant.model_dump_json() == source.admitted_task.tool_grant.model_dump_json()
    blocks = [
      block for message in requests[0]["messages"]
      if isinstance(message["content"], list)
      for block in message["content"] if block["type"] == "tool_result"
    ]
    approved = next(block for block in blocks if block["tool_use_id"] == "approved-call")
    if execution_error is None:
      assert json.loads(approved["content"]) == {"resumed": True}
      assert not approved.get("is_error")
    else:
      assert json.loads(approved["content"])["error"]["code"] == execution_error
      assert approved["is_error"]
    other = next(block for block in blocks if block["tool_use_id"] == "other-call")
    assert other == build_synthetic_tool_results(["other-call"])[0]

  _run(_case())


def test_continue_approved_child_projects_hook_extras_like_ordinary_tools(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  requests = _capture_approved_resume_requests(monkeypatch)

  async def _case() -> None:
    runner, source, _ = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=TaskState.AWAITING_APPROVAL,
      receipt=_bind_receipt(effort="none", protocol_profile="messages.adaptive"),
    )
    transcript = [{"role": "assistant", "content": [
      {"type": "tool_use", "id": "approved-call", "name": "probe", "input": {}},
      {"type": "tool_use", "id": "other-call", "name": "probe", "input": {}},
    ]}]

    async def _transcript(*args: Any):
      return transcript

    async def _mixed_extra_blocks(_ctx: Any) -> list[dict[str, Any]]:
      return [
        {"type": "text", "text": "visible citation map"},
        {"type": "source_envelope", "_event_only": True, "data": "hidden from model"},
      ]

    async def _admit(dispatcher: ToolDispatcher, **_kwargs: Any):
      return SimpleNamespace(registry_scope=dispatcher.run_context.registry_scope), None

    async def _execute(dispatcher: ToolDispatcher, _admitted: Any, **_kwargs: Any):
      return await dispatcher.local_tool_handlers()["probe"]({})

    monkeypatch.setattr(sub_agent_module, "reconstruct_messages_for_task", _transcript)
    monkeypatch.setattr(ToolDispatcher, "admit_approved_binding", _admit)
    monkeypatch.setattr(ToolDispatcher, "execute_admitted_binding", _execute)
    runner._on_tool_result = _mixed_extra_blocks
    entry, error = await sub_agent_module.continue_approved_child(
      runner, parked_task_id=source.task_id,
      approved_call=ApprovedCallRef("approved-ask", source.task_id, "approved-call", "approved-nonce"),
      on_complete=lambda entry: None, on_park=None,
    )
    assert error is None and entry is not None and entry.asyncio_task is not None
    await entry.asyncio_task
    assert requests, entry.error
    messages = requests[0]["messages"]
    assert all(
      not block.get("_event_only") and block.get("type") != "source_envelope"
      for message in messages
      if isinstance(message["content"], list)
      for block in message["content"]
    )
    results_message = next(
      message["content"] for message in messages
      if isinstance(message["content"], list)
      and any(block.get("tool_use_id") == "approved-call" for block in message["content"])
    )
    assert [
      (block["type"], block.get("tool_use_id"), block.get("text"))
      for block in results_message
    ] == [
      ("tool_result", "approved-call", None),
      ("tool_result", "other-call", None),
      ("text", None, "visible citation map"),
    ]

  _run(_case())


@pytest.mark.parametrize("continuation", ["ordinary", "workflow", "workflow_synthetic"])
def test_continue_approved_child_executes_real_durable_binding(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_session_host_policy: Any,
  continuation: str, job_scoped: bool = True, prior_cancelled: bool = False,
) -> None:
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.approval_policy import build_approval_request, sha256_args, RunContext, ApprovalVote
  from agent_gateway.approval_route import DurableLocalApprovalRoute
  from gateway_test_support.approval_policy_test_support import FixedOutcomeApprovalPolicy
  from agent_gateway.job_caller import JobScope, JobScopedHandler

  requests = _capture_approved_resume_requests(monkeypatch)

  async def _case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approved-child.sqlite3")
    session = GatewaySession(
      session_id="approved-host", api_key_hash="hash", created_at=10,
      expires_at=20, user_id="alice", tenant_id="tenant-test", role="owner",
      owner_user_id="alice",
    )
    session.approval_route = DurableLocalApprovalRoute(
      store, FixedOutcomeApprovalPolicy("request_user_approval"), session,
    )
    executed: list[dict[str, Any]] = []
    executing_runners: list[AgentRunner] = []

    def _build_probe(scope: JobScope):
      async def _original_call(tool_input: dict[str, Any], **kwargs: Any):
        child_runner = scope.runner()
        assert child_runner is not None and child_runner is not runner
        assert child_runner._task_registry.owner is not None
        assert child_runner._task_registry.owner.parent is runner._task_registry
        executing_runners.append(child_runner)
        executed.append(tool_input)
        return {"original_result": tool_input}, None
      return _original_call

    scoped_probe = JobScopedHandler(
      _build_probe,
      JobScope(
        caller=lambda: root_context(session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None),
        spill_sink=lambda: None,
      ),
    )

    async def plain_probe(tool_input: dict[str, Any], **kwargs: Any):
      executed.append(tool_input)
      return {"original_result": tool_input}, None

    runner, source, successor = await _trusted_workflow_resume_setup(
      tmp_path, parked_state=TaskState.AWAITING_APPROVAL, session=session,
      receipt=_bind_receipt(effort="none", protocol_profile="messages.adaptive"),
      probe_handler=scoped_probe if job_scoped else plain_probe,
    )
    # The test runner and supplied session name the same physical gateway.
    runner._gateway_session_id = session.session_id
    original_input = {"original_operand": "persisted-value"}
    prepared = PreparedToolCall(original_input)
    request = build_approval_request(
      tool_call_id="native-approved-call", tool_name="probe", tool_class="external_write",
      tool_args_redacted=original_input, args_hash=sha256_args(original_input),
      run_context=RunContext(user_id="alice", request_id="original-request", tenant_id="tenant-test", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
      state="pending_user",
    )
    await store.create(request)
    await store.record_executable_binding(
      approval_id=request.approval_id, job_id=source.task_id,
      tool_call_id=request.tool_call_id, nonce="native-nonce",
      tenant_storage_id="alice", tool_name="probe", prepared_call=prepared,
      dispatch_context={
        "registry_scope": {"scope_type": "run", "scope_id": "test-run", "store_dir": "/tmp/test-store"},
        "skill_run_id": None, "step_id": None, "workspace_dir": None,
        "batch_id": None, "call_index": 0, "capture_readable_resource_snapshot": False,
        "allow_uncertain_mcp_replay": False,
        "advertised_tool_names": None,
      },
      credential_generation_ref=None,
    )
    await store.record_vote(
      request.approval_id,
      ApprovalVote(
        vote_id="original-vote", approval_id=request.approval_id,
        decider_id="alice", decider_role="owner", decision="approved",
        decision_reason=None, decided_at=request.requested_at,
        decider_signed_in=True,
      ),
    )

    log = runner._agent_session_log
    assert log is not None
    await log.append({
      "type": "assistant_message",
      "task_id": source.task_id,
      "sub_agent_id": f"sub:{source.task_id}",
      "runner_id": f"runner:{source.task_id}",
      "role": "sub_agent",
      "content_blocks": [{
        "type": "tool_use", "id": request.tool_call_id, "name": "probe", "input": original_input,
      }],
      "stop_reason": "tool_use",
      "model": "claude-sonnet-4-6",
    })
    if prior_cancelled:
      await log.append({
        "type": "tool_call_complete",
        "task_id": source.task_id,
        "sub_agent_id": f"sub:{source.task_id}",
        "runner_id": f"runner:{source.task_id}",
        "role": "sub_agent",
        "tool_call_id": request.tool_call_id, "tool_name": "probe",
        "result": None, "error": {"code": "cancelled"}, "is_error": True,
        "final_tool_result_blocks": [{
          "type": "tool_result", "tool_use_id": request.tool_call_id,
          "content": json.dumps({"error": {"code": "cancelled"}}), "is_error": True,
        }],
      })
    completed: list[TaskEntry] = []
    approved_call = ApprovedCallRef(request.approval_id, source.task_id, request.tool_call_id, "native-nonce")
    if continuation == "ordinary":
      entry, error = await sub_agent_module.continue_approved_child(
        runner, parked_task_id=source.task_id, approved_call=approved_call,
        on_complete=completed.append, on_park=None,
      )
    else:
      entry, error = await resume_admitted_successor(
        runner, parked_task_id=source.task_id, successor=successor,
        approved_call=approved_call if continuation == "workflow" else None,
        on_complete=completed.append, on_park=None,
      )
    assert error is None and entry is not None and entry.asyncio_task is not None
    await entry.asyncio_task
    assert requests, entry.error
    blocks = [
      block for message in requests[0]["messages"]
      if isinstance(message["content"], list)
      for block in message["content"] if block["type"] == "tool_result"
    ]
    if continuation == "workflow_synthetic":
      assert executed == []
      assert json.loads(blocks[0]["content"]) != {"original_result": original_input}
    else:
      assert executed == [original_input]
      assert json.loads(blocks[0]["content"]) == {"original_result": original_input}
      if job_scoped:
        assert len(executing_runners) == 1
        child_runner = executing_runners[0]
        assert child_runner._task_registry is not runner._task_registry
        assert child_runner._task_registry.owner is not None
        assert child_runner._task_registry.owner.job_id == entry.task_id
        assert child_runner._task_registry.owner.parent is runner._task_registry
      assert not blocks[0].get("is_error")
    assert completed == [entry]
    assert source.admitted_task is not None and entry.admitted_task is not None
    if continuation == "ordinary":
      assert entry.admitted_task.tool_grant is source.admitted_task.tool_grant
    else:
      assert entry.admitted_task is successor
      assert entry.admitted_task.tool_grant is successor.tool_grant
    if continuation == "workflow_synthetic":
      return
    binding, _ = await store._read_executable_binding_for_executor(approval_id=request.approval_id, job_id=source.task_id, tool_call_id=request.tool_call_id, nonce="native-nonce", tenant_storage_id="alice",)
    assert await store._read_completed_executable_result_for_executor(binding=binding) == (
      {"original_result": original_input}, None,
    )
    completions, _ = await log.query(event_types={"tool_call_complete"}, order="asc")
    approved_completions = [
      record.event for record in completions
      if record.event.get("tool_call_id") == request.tool_call_id
    ]
    assert len(approved_completions) == (2 if prior_cancelled else 1)
    completion = approved_completions[-1]
    assert completion["result"] == {"original_result": original_input}
    assert completion["error"] is None
    assert completion["final_tool_result_blocks"][0]["tool_use_id"] == request.tool_call_id
    rebuilt = await sub_agent_module.reconstruct_messages_for_task(log, entry.task_id)
    uses = [
      block for message in rebuilt if isinstance(message["content"], list)
      for block in message["content"] if block["type"] == "tool_use"
      and block["id"] == request.tool_call_id
    ]
    results = [
      block for message in rebuilt if isinstance(message["content"], list)
      for block in message["content"] if block["type"] == "tool_result"
      and block["tool_use_id"] == request.tool_call_id
    ]
    assert len(uses) == len(results) == 1
    assert uses[0]["input"] == original_input
    assert json.loads(results[0]["content"]) == {"original_result": original_input}
    assert not results[0].get("is_error")

  _run(_case())


@pytest.mark.parametrize("prior_cancelled", [False, True])
def test_continue_approved_child_publishes_real_result_for_durable_replay(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_session_host_policy: Any,
  prior_cancelled: bool,
) -> None:
  test_continue_approved_child_executes_real_durable_binding(
    tmp_path, monkeypatch, owner_session_host_policy, "ordinary",
    job_scoped=False, prior_cancelled=prior_cancelled,
  )


@pytest.mark.parametrize("with_sealed_loads", [False, True])
def test_resume_code_binder_receives_its_own_rebuilt_tool_source(
  tmp_path: Path, with_sealed_loads: bool, owner_session_host_policy: Any,
) -> None:
  from agent.interactive.runtime_tooling import bind_session_code_execution
  from agent_gateway.code_execution import build_code_execution
  from agent_gateway.code_execution._bridge_client import HankBridge, HankBridgeError
  from agent_gateway.sealed_tool_loads import SealedToolSet
  from excel_mcp.relay import ChannelRegistry

  async def case() -> None:
    runner = _runner(tmp_path)
    parent = GatewaySession(
      session_id="resume-cell-parent", api_key_hash="hash", created_at=1,
      expires_at=2, user_id="alice", owner_user_id="alice", role="owner",
      tenant_id="tenant-test",
    )
    admitted_parent = root_context(
      parent, withheld_tools=frozenset(), research_file_id=None,
      selection_provenance=None,
    )
    tools = ("code_execute", "load_tools", "query_model_version") if with_sealed_loads else ("code_execute",)
    context = AdmittedContextWire(
      tenant=admitted_parent.tenant,
      research_binding=AdmittedResearchBinding(),
      capability_bind=CapabilityBind.from_json(_bind_receipt(protocol_profile="messages.adaptive")),
      children=(), tool_grant=tools, withheld_tools=(), budget_share=None,
      env_projection=(), approval_route="parent_delegated", handle_grants=(),
      placement="in_process",
      lineage=AdmittedLineage(parent_job_id="resume-cell-parent", depth=1),
      on_demand_tool_ids=("query_model_version",) if with_sealed_loads else (),
    )
    await _append_interrupted_skill_task(
      runner, task_id="bg_cell_hint", agent_name="cell-hint",
      user_message="Continue the cell.", required_context=(), ticker=None,
      allowed_tools=tools,
      allowed_tool_routes=tuple(AdmittedToolRoute(
        tool_id=name, origin="local", server_id=None,
      ) for name in sorted(tools)),
      admitted_context=context,
    )
    bound: list[Any] = []
    bundles: list[Any] = []
    checked: list[bool] = []
    channels = ChannelRegistry()
    mcp = _NullMcpClient()

    def bind(bundle: Any, dispatcher: ToolDispatcher, tool_source: Any) -> None:
      bound.append(tool_source)
      bundles.append(bundle)
      bind_session_code_execution(
        bundle, dispatcher, tool_source=tool_source, mcp_client_manager=mcp,
        channel_registry=channels, tool_definitions=dispatcher.get_tool_definitions,
      )

    async def resumed(**kwargs: Any):
      source = bound[-1]
      if with_sealed_loads:
        assert isinstance(source, SealedToolSet)
        assert source.load_arguments("query_model_version") == {"pack": "query_model_version"}
      else:
        assert source is None
      assert source is None or source.load_arguments("get_valuation_policy_context") is None
      cell = bundles[-1].frame_reader.open_cell("resume-cell", abort_event=None, active=True)
      loop = asyncio.get_running_loop()

      class Transport:
        def exchange(self, payload: dict[str, Any]) -> dict[str, Any]:
          return asyncio.run_coroutine_threadsafe(cell._tool_call(payload), loop).result()

      def exercise() -> None:
        hank = HankBridge(Transport(), cell.token)
        with pytest.raises(HankBridgeError) as refusal:
          hank.call("query_model_version")
        assert refusal.value.code == ("not_granted" if with_sealed_loads else "unknown_operation")
        assert refusal.value.next_call == (
          {"tool_name": "load_tools", "arguments": {"pack": "query_model_version"}}
          if with_sealed_loads else None
        )
        if with_sealed_loads:
          hank.call(refusal.value.next_call)
          assert hank.call(
            "query_model_version", selection={"model_id": "test-model", "version": 1},
          ) == {"read": True}
        with pytest.raises(HankBridgeError) as outside:
          hank.call("get_valuation_policy_context")
        assert outside.value.code == "unknown_operation"
        assert outside.value.next_call is None

      try:
        await asyncio.to_thread(exercise)
        checked.append(True)
      finally:
        cell.close()
      return await _successful_resume_task_result(kwargs, "continued", workspace_dir=tmp_path), None

    runner.resume_sub_agent = resumed
    async def read(tool_input: Any, **_kwargs: Any) -> Any:
      return {"read": True}, None

    handler = make_resume_handler(
      [runner], parent_session=parent, mcp_client=mcp, operation_resume_bindings=None,
      local_tool_handlers={name: read for name in tools},
      code_execution_factory=lambda session, **_kw: build_code_execution(session),
      code_execution_binder=bind, excluded_tools_resolver=frozenset,
    )
    result, error = await handler({"task_id": "bg_cell_hint"})
    assert error is None and result is not None
    successor = runner._task_registry.get(result["task_id"])
    assert successor is not None and successor.asyncio_task is not None
    await successor.asyncio_task
    assert len(bound) == 1
    assert checked == [True], successor.error

  _run(case())
