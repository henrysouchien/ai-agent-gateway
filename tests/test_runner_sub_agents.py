from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_gateway.approval_route import (
  DurableLocalApprovalRoute,
  child_approval_route,
  route_session,
)
from agent_gateway.agent_session_log import AgentSessionLog
from agent_gateway.call_row_lane import CallRowReporter
from agent_gateway.agent_session_log_records import LogEntry as SessionLogEntry, QueryCursor
from agent_gateway.mcp_activation import McpActivationFold
from agent_gateway import AgentRunner, ToolDispatcher
from hank_model_transport.capability_execution import BoundCapabilityExecution
from agent_gateway.containment_settings import ContainmentSettings
from agent_gateway.event_log import EventLog
from agent_gateway.session import GatewaySession
from hank_model_transport.providers import ModelInfo, ModelProvider
from hank_model_transport.providers.base import StreamEvent
from hank_model_transport.message_prefix import is_cacheable_message_block
from hank_model_transport.providers.anthropic import AnthropicProvider
from agent_gateway.runner_budget import CostAccumulator
from agent_gateway.mcp_client import McpClientManager
from hank_model_transport.multi_user.billing import _UsageAggregator
import agent_gateway.runner as gateway_runner
import agent_gateway.runner_sub_agents as runner_sub_agents
import agent_gateway.runner_stream_turn as runner_stream_turn
from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark
from agent_gateway.tool_policy_registry import PreparedToolCall
from agent_gateway.session_recap import compute_recap
from agent_gateway.sub_agent_result_evidence import SubAgentResultEvidence
from agent_gateway.task_registry import TaskEntry, TaskRegistry
from agent_gateway.sub_agent import seal_admitted_task_payload
from agent_workflow_contracts import (
  AgentOperationRef,
  AdmittedTask,
  AttemptRef,
  OrdinaryDelegationTaskRef,
  OutcomeRequirement,
  ResultRequirement,
  TaskResult,
  TaskResultProvenance,
  sha256_digest,
)
from gateway_test_support.admitted_authority_test_support import (
  SOURCE_TOOL_ID,
  provenance_of,
  sealed_admitted_task,
)
from gateway_test_support.capability_execution_test_support import (
  stub_bound_capability_execution,
)


class _Provider(ModelProvider):
  name = "child-provider"

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return config.get("api_key") == "child-secret"

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(
      id=model,
      provider=self.name,
      max_output_tokens=64_000,
      supports_thinking=True,
    )


_DIGEST = "sha256:" + "1" * 64
_OPERATION = AgentOperationRef(
  namespace="agent-operation",
  name="test-child",
  version="1",
  digest=_DIGEST,
)
_LOGICAL_TASK = OrdinaryDelegationTaskRef(
  delegation_id="delegation:test-child",
  operation=_OPERATION,
)
_ATTEMPT = AttemptRef(
  attempt_number=1,
  attempt_id="attempt:test-child:1",
  physical_task_id="task:test-child",
)
_PROVENANCE = TaskResultProvenance(
  admitted_task_digest=_DIGEST,
  model_bind_digest=_DIGEST,
  capability_binding_digest=_DIGEST,
  tool_grant_digest=_DIGEST,
)
_RESULT = ResultRequirement(
  mode="narrative",
  terminal_narrative="required",
  outcome=OutcomeRequirement(required=False, source="none"),
)


def _execution(capability_id: str = "node.explore") -> BoundCapabilityExecution:
  return stub_bound_capability_execution(
    provider=_Provider(),
    model="child-model",
    effort="medium",
    capability_id=capability_id,
    credential_principal="user",
    auth_config={
      "api_key": "child-secret",
    },
  )


class _Dispatcher(ToolDispatcher):
  def __init__(self, *, capability_bind = TEST_CAPABILITY_BIND) -> None:
    self._capability_bind = capability_bind
    self._event_log = EventLog()
    self._session_id = "parent-session"
    # ToolDispatcher.capture_spawning_turn reads these; this stub skips its constructor.
    self._identity = None
    self._spawning_turn = None
    self._session = None

  def get_tool_definitions(self) -> list[dict[str, Any]]:
    return [{
      "name": "web_search",
      "description": "Search the web",
      "input_schema": {"type": "object"},
    }]


class _ParentProvider(ModelProvider):
  name = "parent-provider"

def _approval_dispatcher(
  parent_session: GatewaySession,
  executing_session: GatewaySession,
*, capability_bind = TEST_CAPABILITY_BIND) -> ToolDispatcher:
  return ToolDispatcher(
    capability_bind=capability_bind,
    mcp_client=McpClientManager(),
    event_log=EventLog(),
    session_id="parent-session",
    session=executing_session,
    approval_route=child_approval_route(DurableLocalApprovalRoute(
      object(),
      object(),
      parent_session,
    )),
    get_tool_definitions=_Dispatcher(capability_bind=capability_bind).get_tool_definitions,
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )


class _EventLog(EventLog):
  pass


class _ChildRunner:
  instances: list["_ChildRunner"] = []
  approval_result: dict[str, object]
  _fork_mode: bool
  _fork_marker_position: tuple[int, int]


  def __init__(self, **kwargs: Any) -> None:
    self._task_registry = TaskRegistry()
    self.kwargs = kwargs
    self._runner_id = f"runner-{kwargs['session_id']}"
    self._approval_park: ApprovalPark | None = None
    self.run_kwargs: dict[str, object] | None = None
    self.closed = False
    self.instances.append(self)

  async def run(self, **kwargs: object) -> None:
    self.run_kwargs = kwargs
    self.kwargs["event_log"].append({
      "type": "stream_complete",
      "usage": {"input_tokens": 11, "output_tokens": 7},
    })

  async def force_close(self, timeout: float = 2.0) -> None:
    assert timeout == 2.0
    self.closed = True

  def ensure_research_file_activity(self, workspace_dir: Path, research_file_id: int) -> bool:
    # No FMS door runs in these children; record the request like a real run would hold it.
    self.activity_requests = [*getattr(self, "activity_requests", []), (workspace_dir, research_file_id)]
    return True


class _FailedRetrievalChildRunner(_ChildRunner):
  """A child whose only granted source-capability retrieval failed."""

  async def run(self, **kwargs: object) -> None:
    self.run_kwargs = kwargs
    self.kwargs["event_log"].append({
      "type": "tool_call_complete",
      "tool_call_id": "call-web-search",
      "tool_name": SOURCE_TOOL_ID,
      "is_error": True,
    })
    self.kwargs["event_log"].append({
      "type": "stream_complete",
      "usage": {"input_tokens": 11, "output_tokens": 7},
    })


class _MeasuringChildRunner(_ChildRunner):
  """A child whose structured reads advance the run's shared count."""

  async def run(self, **kwargs: object) -> None:
    self.run_kwargs = kwargs
    for count in (2, 3, 4):
      self.kwargs["event_log"].append({
        "type": "interceptor_measurement",
        "tool_call_id": f"call-read-{count}",
        "tool_name": "get_quote",
        "measurement": {"structured_reads": count},
      })
    self.kwargs["event_log"].append({
      "type": "stream_complete",
      "usage": {"input_tokens": 11, "output_tokens": 7},
    })


_TERMINAL_TOOL = "fms_propose_position_initiation_predecision"
_TERMINAL_RESULT = {
  "status": "staged",
  "proposal_id": "proposal-1",
  "artifact_ref": "artifacts/PCTY/predecision.json",
}


class _TerminalToolChildRunner(_ChildRunner):
  async def run(self, **kwargs: object) -> None:
    self.run_kwargs = kwargs
    assert self.kwargs["terminal_tool_result_ids"] == {_TERMINAL_TOOL}
    self.kwargs["event_log"].append({
      "type": "tool_call_start",
      "tool_name": _TERMINAL_TOOL,
    })
    self.kwargs["event_log"].append({
      "type": "tool_call_complete",
      "tool_name": _TERMINAL_TOOL,
      "result": dict(_TERMINAL_RESULT),
      "dispatch": {"outcome": "ok"},
      "is_error": False,
      "error": None,
      "semantic_error": None,
    })
    self.kwargs["event_log"].append({
      "type": "stream_complete",
      "usage": {"input_tokens": 11, "output_tokens": 7},
    })


class _PersistSeveralChildRunner(_ChildRunner):
  """A child whose operation persists two units and then reports."""

  async def run(self, **kwargs: object) -> None:
    self.run_kwargs = kwargs
    assert self.kwargs["terminal_tool_result_ids"] == set()
    for _ in range(2):
      self.kwargs["event_log"].append({
        "type": "tool_call_start",
        "tool_name": _TERMINAL_TOOL,
      })
      self.kwargs["event_log"].append({
        "type": "tool_call_complete",
        "tool_name": _TERMINAL_TOOL,
        "result": dict(_TERMINAL_RESULT),
        "dispatch": {"outcome": "ok"},
        "is_error": False,
        "error": None,
        "semantic_error": None,
      })
    self.kwargs["event_log"].append({
      "type": "stream_complete",
      "usage": {"input_tokens": 11, "output_tokens": 7},
    })


class _CancelledAfterTerminalChildRunner(_TerminalToolChildRunner):
  async def run(self, **kwargs: object) -> None:
    await super().run(**kwargs)
    raise asyncio.CancelledError


class _ApprovalChildRunner(_ChildRunner):
  approved = True

  async def run(self, **kwargs: object) -> None:
    self.run_kwargs = kwargs
    dispatcher = self.kwargs["dispatcher"]
    approval_task = asyncio.create_task(
      dispatcher._await_user_approval_via_pending_tools(
        SimpleNamespace(
          approval_id="approval-start-quant",
          tool_call_id="call-start-quant",
          tool_name="start_quant_research",
          tool_args_redacted={"request": {"research_file_id": 42}},
        ),
        SimpleNamespace(
          reason="state mutation requires approval",
          allow_persistent_grant=False,
        ),
        nonce="nonce-start-quant",
        resolved_qualifier="",
        allow_persistent=False,
      )
    )
    session = route_session(dispatcher._approval_route)
    assert dispatcher._session is not session
    for _ in range(100):
      if "approval-start-quant" in session.approval_queues:
        break
      await asyncio.sleep(0)
    else:
      raise AssertionError("child approval was not registered on parent session")
    session.approval_queues["approval-start-quant"].put_nowait({
      "approved": self.approved,
      "allow_tool_type": False,
      "approval_id": "approval-start-quant",
    })
    self.approval_result = await approval_task
    assert session.pending_tools == {}
    assert session.approval_queues == {}
    dispatcher._event_log.append({
      "type": "tool_call_complete",
      "tool_call_id": "call-start-quant",
      "tool_name": "start_quant_research",
      "result": {"approved": self.approved},
    })
    self.kwargs["event_log"].append({
      "type": "stream_complete",
      "usage": {"input_tokens": 11, "output_tokens": 7},
    })


class _SessionLog(AgentSessionLog):
  def __init__(self, text: str) -> None:
    self.text = text

  async def query(self, **kwargs: Any) -> tuple[list[SessionLogEntry], QueryCursor | None]:
    assert kwargs["event_types"] == {"assistant_message"}
    return [SessionLogEntry(seq=41, timestamp=0.0, event={
      "type": "assistant_message",
      "stop_reason": "end_turn",
      "logical_response_id": "logical-test-response",
      "logical_response_segment_ordinal": 0,
      "content_blocks": [{"type": "text", "text": self.text}],
    })], None


def _parent(
  tmp_path: Path,
  *,
  session_log: _SessionLog | AgentSessionLog | None,
  containment: ContainmentSettings = ContainmentSettings(max_concurrent_children=2),
) -> AgentRunner:
  runner = object.__new__(AgentRunner)
  runner._task_registry = TaskRegistry()
  runner._sub_agent_config = None
  runner._provider = _ParentProvider()
  runner._auth_config = {"api_key": "parent"}
  runner._full_session_id = "parent-session"
  runner._log = EventLog()
  runner._stream_stall_timeout = 12.0
  runner._mcp_client = None
  runner._mcp_activation_fold = McpActivationFold()
  runner._get_tool_definitions = lambda: []
  runner._on_tool_result = None
  runner._on_usage = None
  runner._on_session_summary = None
  runner._on_late_usage_event = None
  runner._on_tool_timing = None
  runner._usage_user_id = "alice"
  runner._request_id = "req-1"
  runner._billing_mode = "metered"
  runner._rate_table_version = "v1"
  runner._channel = "web"
  runner._usage_ledger_dlq_path = tmp_path / "usage-ledger-dlq.jsonl"
  runner._on_metric = None
  runner._compaction_trigger = 80
  runner._tool_call_timeout = 13.0
  runner._aggregator = _UsageAggregator(
    user_id="alice",
    session_id="parent-session",
    request_id="req-1",
    channel="web",
    rate_table_version="v1",
    billing_mode="metered",
  )
  runner._containment = containment
  runner._agent_session_log = session_log
  runner._spill_dir_provider = None
  runner._skill_run_id = "skill-run"
  runner._workspace_dir = str(tmp_path)
  runner._context_surfaces_provider = None
  runner._context_surfaces_static = []
  runner._commercial_usage_producer = None
  runner._batch_id = None
  return runner


def _spawn(parent: AgentRunner, **overrides: Any):
  capability_execution = overrides['capability_execution'] if 'capability_execution' in overrides else _execution()
  kwargs = {
    "capability_execution": capability_execution,
    "skill_name": "explore",
    "logical_task": _LOGICAL_TASK,
    "attempt": _ATTEMPT,
    "result_requirement": _RESULT,
    "result_provenance": _PROVENANCE,
    "dispatcher": _Dispatcher(capability_bind=capability_execution.bind),
  }
  kwargs.update(overrides)
  child_runner_ref: list[Any] = []
  return asyncio.run(parent.spawn_sub_agent(
    "research this", bind_job_runner=child_runner_ref.append, **kwargs,
  ))


def _resume(parent: AgentRunner, **overrides: Any):
  capability_execution = overrides['capability_execution'] if 'capability_execution' in overrides else _execution()
  kwargs = {
    "original_task_id": "task:prior",
    "reconstructed_messages": [{"role": "user", "content": "resume"}],
    "parent_messages": [],
    "usage_aggregator": parent._aggregator,
    "capability_execution": capability_execution,
    "skill_name": "explore",
    "logical_task": _LOGICAL_TASK,
    "attempt": _ATTEMPT,
    "result_requirement": _RESULT,
    "result_provenance": _PROVENANCE,
    "dispatcher": _Dispatcher(capability_bind=capability_execution.bind),
  }
  kwargs.update(overrides)
  child_runner_ref: list[Any] = []
  return asyncio.run(parent.resume_sub_agent(
    bind_job_runner=child_runner_ref.append, **kwargs,
  ))


@pytest.mark.parametrize("method", ["spawn", "resume"])
def test_child_constructor_preserves_explicit_empty_activation_fold(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  method: str,
) -> None:
  _ChildRunner.instances.clear()
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  parent_fold = parent._mcp_activation_fold
  parent_fold.record("parent-before", source="load_tools", definitions=())
  child_fold = parent_fold.for_party("child")
  sibling_fold = parent_fold.for_party("sibling")
  assert not child_fold
  invoke = _spawn if method == "spawn" else _resume

  # Capture the actual spawn/resume constructor arguments without running a
  # model, then exercise the real constructor rather than the stub's storage.
  with monkeypatch.context() as patch:
    patch.setattr(gateway_runner, "AgentRunner", _ChildRunner)
    patch.setattr(gateway_runner, "EventLog", _EventLog)
    for fold in (child_fold, sibling_fold):
      result, error = invoke(parent, mcp_activation_fold=fold)
      assert error is None
      assert isinstance(result, TaskResult)

  child = AgentRunner(**_ChildRunner.instances[-2].kwargs)
  sibling = AgentRunner(**_ChildRunner.instances[-1].kwargs)
  assert child._mcp_activation_fold is child_fold
  assert sibling._mcp_activation_fold is sibling_fold
  assert child_fold.records == ()

  parent_fold.record("parent-after", source="load_tools", definitions=())
  sibling._mcp_activation_fold.record(
    "sibling-only", source="load_tools", definitions=(),
  )
  assert child._mcp_activation_fold.records == ()
  child_record = child._mcp_activation_fold.record(
    "child-only", source="load_tools", definitions=(),
  )
  assert child_fold.records == (child_record,)
  assert [record.group for record in parent_fold.records] == [
    "parent-before", "parent-after",
  ]
  assert [record.group for record in sibling_fold.records] == ["sibling-only"]



def test_spawn_sub_agent_materializes_exact_terminal_message(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _ChildRunner.instances.clear()
  terminal = "A complete research report with a material caveat."
  parent = _parent(tmp_path, session_log=_SessionLog(terminal))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(parent)

  assert error is None
  assert isinstance(result, TaskResult)
  assert result.execution.status == "succeeded"
  assert result.logical_task == _LOGICAL_TASK
  assert result.attempt == _ATTEMPT
  assert result.values.terminal_narrative is not None
  assert result.values.terminal_narrative.content_chars == len(terminal)
  assert result.values.projection is None
  child = _ChildRunner.instances[0]
  assert [tool["name"] for tool in child.kwargs["get_tool_definitions"]()] == [
    "web_search"
  ]
  assert child.run_kwargs == {
    "messages": [{"role": "user", "content": "research this", "origin": "client"}],
    "system_prompt": None,
  }
  assert child.closed is True


def test_spawn_sub_agent_never_injects_a_result_submission_tool(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  _spawn(parent)

  names = {
    tool["name"]
    for tool in _ChildRunner.instances[-1].kwargs["get_tool_definitions"]()
  }
  assert "submit_report" not in names


class _ReporterChildRunner(_ChildRunner):
  _call_row_reporter: CallRowReporter | None = None

  def bind_call_row_reporter(self, reporter: CallRowReporter) -> None:
    self._call_row_reporter = reporter


@pytest.mark.parametrize("method", ["spawn", "resume"])
@pytest.mark.parametrize("parent_has_reporter", [True, False])
def test_a_sub_agent_spawned_or_resumed_holds_its_parents_call_row_reporter_or_none(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  method: str,
  parent_has_reporter: bool,
) -> None:
  # spawn covers the bind in `spawn_sub_agent`, resume the one in `resume_sub_agent`;
  # a parent with no reporter (a runner outside a run owner's child) hands none.
  _ReporterChildRunner.instances.clear()
  reporter = CallRowReporter(has_approval_channel=False, send_frame=lambda _frame: None)
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  if parent_has_reporter:
    parent.bind_call_row_reporter(reporter)
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ReporterChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(parent) if method == "spawn" else _resume(parent)

  assert error is None
  assert result is not None
  child = _ReporterChildRunner.instances[-1]
  assert isinstance(child, _ReporterChildRunner)
  assert child._call_row_reporter is (reporter if parent_has_reporter else None)


def test_child_measurements_reach_the_parent_session_recap(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _MeasuringChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  _spawn(parent)

  recap = compute_recap(
    parent._log,
    session_id="parent",
    started_at=0.0,
    trigger="turn_end",
  )
  assert recap.tool_calls_summary.measurements == {"structured_reads": 4}


@pytest.mark.parametrize("method", ["spawn", "resume"])
def test_named_child_projects_accepted_terminal_tool_result(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  method: str,
) -> None:
  _TerminalToolChildRunner.instances.clear()
  admitted = sealed_admitted_task(
    logical_task=_LOGICAL_TASK,
    attempt=_ATTEMPT,
    result_requirement=_RESULT,
    tool_id=_TERMINAL_TOOL,
  )
  parent = _parent(tmp_path, session_log=_SessionLog("must not be read"))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _TerminalToolChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = (
    _spawn(
      parent,
      admitted_task=admitted,
      result_provenance=provenance_of(admitted),
    )
    if method == "spawn"
    else _resume(
      parent,
      admitted_task=admitted,
      result_provenance=provenance_of(admitted),
    )
  )

  assert error is None
  assert result is not None
  assert result.execution.status == "succeeded"
  assert result.values.terminal_narrative is None
  assert result.values.projection is not None
  assert result.values.projection.inline_view == {
    "tool_name": _TERMINAL_TOOL,
    "result": _TERMINAL_RESULT,
  }


@pytest.mark.parametrize("method", ["spawn", "resume"])
def test_child_that_persists_several_units_settles_on_its_narrative(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  method: str,
) -> None:
  _PersistSeveralChildRunner.instances.clear()
  admitted = sealed_admitted_task(
    logical_task=_LOGICAL_TASK,
    attempt=_ATTEMPT,
    result_requirement=_RESULT,
    tool_id=_TERMINAL_TOOL,
    terminal_on_persist=False,
  )
  report = "Persisted FY2024 and FY2025; FY2023 remains."
  parent = _parent(tmp_path, session_log=_SessionLog(report))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _PersistSeveralChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = (
    _spawn(
      parent,
      admitted_task=admitted,
      result_provenance=provenance_of(admitted),
    )
    if method == "spawn"
    else _resume(
      parent,
      admitted_task=admitted,
      result_provenance=provenance_of(admitted),
    )
  )

  assert error is None
  assert result is not None
  assert result.execution.status == "succeeded"
  assert result.values.projection is None
  assert result.values.terminal_narrative is not None
  assert result.values.terminal_narrative.content_chars == len(report)


@pytest.mark.parametrize("prefix_content", [
  "Recovered child objective",
  [
    {"type": "text", "text": "Recovered child objective"},
    {"type": "text", "text": ""},
  ],
])
def test_resume_fork_thinking_only_max_tokens_history_pins_cacheable_block(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  prefix_content: Any,
) -> None:
  _ChildRunner.instances.clear()
  admitted = sealed_admitted_task(
    logical_task=_LOGICAL_TASK,
    attempt=_ATTEMPT,
    result_requirement=_RESULT,
  )
  admitted = admitted.model_copy(update={
    "operation": admitted.operation.model_copy(update={"execution_class": "node.fork"}),
  })
  # max_tokens can park a stream after thinking without producing visible text.
  messages = [
    {"role": "user", "content": prefix_content},
    {"role": "assistant", "content": [
      {"type": "thinking", "thinking": "Unfinished reasoning", "signature": "signature"},
    ]},
    {"role": "user", "content": "Continue the parked child"},
  ]
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _resume(
    parent,
    reconstructed_messages=messages,
    admitted_task=admitted,
    result_provenance=provenance_of(admitted),
  )

  assert error is None
  assert result is not None
  child = _ChildRunner.instances[-1]
  assert child._fork_mode is True
  assert child._fork_marker_position == (0, 0)
  assert child.run_kwargs is not None
  assert child.run_kwargs["resume_initial_messages"] == messages
  provider = AnthropicProvider()
  request = provider.build_request_params(
    model="claude-sonnet-5",
    messages=messages,
    system_prompt=None,
    tools=[],
    max_tokens=4096,
    fork_mode=child._fork_mode,
    fork_marker_position=child._fork_marker_position,
  )
  marked = [
    (message_index, block_index, block)
    for message_index, message in enumerate(request["messages"])
    for block_index, block in enumerate(message["content"])
    if isinstance(block, dict) and "cache_control" in block
  ]
  assert [(message_index, block_index) for message_index, block_index, _ in marked] == [(0, 0)]
  assert is_cacheable_message_block(marked[0][2])
  assert request["messages"][1]["content"] == messages[1]["content"]
  parent_request = provider.build_request_params(
    model="claude-sonnet-5",
    messages=messages[:1],
    system_prompt=None,
    tools=[],
    max_tokens=4096,
  )
  assert request["messages"][0] == parent_request["messages"][0]


def test_resume_short_circuits_prior_terminal_success_before_provider(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _ChildRunner.instances.clear()
  admitted = sealed_admitted_task(
    logical_task=_LOGICAL_TASK,
    attempt=_ATTEMPT,
    result_requirement=_RESULT,
    tool_id=_TERMINAL_TOOL,
  )
  parent = _parent(tmp_path, session_log=_SessionLog("must not be read"))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ChildRunner)

  result, error = _resume(
    parent,
    admitted_task=admitted,
    result_provenance=provenance_of(admitted),
    prior_evidence=SubAgentResultEvidence(
      usage={"tool_calls": 1},
      tools_used=(_TERMINAL_TOOL,),
      fms_results=({"tool_name": _TERMINAL_TOOL, **_TERMINAL_RESULT},),
      artifact_events=(),
      warning_parts=(),
    ),
    prior_terminal_tool_result={
      "tool_name": _TERMINAL_TOOL,
      "result": _TERMINAL_RESULT,
    },
  )

  assert error is None
  assert result is not None
  assert result.execution.status == "succeeded"
  assert result.values.projection is not None
  assert isinstance(result.values.projection.inline_view, dict)
  assert result.values.projection.inline_view["result"] == _TERMINAL_RESULT
  assert _ChildRunner.instances == []


def test_terminal_success_wins_cancellation_after_durable_tool_event(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  admitted = sealed_admitted_task(
    logical_task=_LOGICAL_TASK,
    attempt=_ATTEMPT,
    result_requirement=_RESULT,
    tool_id=_TERMINAL_TOOL,
  )
  parent = _parent(tmp_path, session_log=_SessionLog("must not be read"))
  monkeypatch.setattr(
    gateway_runner,
    "AgentRunner",
    _CancelledAfterTerminalChildRunner,
  )
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(
    parent,
    admitted_task=admitted,
    result_provenance=provenance_of(admitted),
  )

  assert error is None
  assert result is not None
  assert result.execution.status == "succeeded"
  assert result.values.projection is not None


def test_spawn_sub_agent_uses_exact_child_skill_run_identity(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _ChildRunner.instances.clear()
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(parent, skill_run_id="child-skill-run")

  assert error is None
  assert isinstance(result, TaskResult)
  assert _ChildRunner.instances[0].kwargs["skill_run_id"] == "child-skill-run"


class _ActivityClock:
  def __init__(self) -> None:
    self.now = 0.0
    self.guard_poll = asyncio.Event()

  async def wait_for_guard(self) -> None:
    self.guard_poll.clear()
    await self.guard_poll.wait()


@pytest.fixture
def _activity_clock(monkeypatch: pytest.MonkeyPatch) -> _ActivityClock:
  clock = _ActivityClock()
  virtual_time = SimpleNamespace(**{
    **vars(time),
    "monotonic": lambda: clock.now,
  })
  # Replace module bindings, not time.monotonic globally: asyncio's scheduler
  # keeps its real clock, while both liveness guards share frozen virtual time.
  monkeypatch.setattr(runner_sub_agents, "time", virtual_time)
  monkeypatch.setattr(gateway_runner, "time", virtual_time)
  monkeypatch.setattr(runner_stream_turn, "time", virtual_time)

  async def wait_for_child(*args: Any, **kwargs: Any):
    result = await asyncio.wait(*args, **kwargs)
    clock.guard_poll.set()
    # The guard checks activity synchronously after this return, before the
    # waiting child can resume and advance virtual time again.
    return result

  monkeypatch.setattr(runner_sub_agents, "asyncio", SimpleNamespace(**{
    **vars(asyncio),
    "wait": wait_for_child,
  }))
  for child_cls in (
    _WedgedChildRunner, _HeartbeatOnlyChildRunner, _ToolInFlightChildRunner,
  ):
    monkeypatch.setattr(child_cls, "activity_clock", clock, raising=False)
  return clock


class _WedgedChildRunner(_ChildRunner):
  """A child whose inner await never resolves and that emits nothing."""

  cancelled = False
  activity_clock: _ActivityClock

  async def run(self, **kwargs: object) -> None:
    self.run_kwargs = kwargs
    try:
      self.activity_clock.now += 0.1
      await asyncio.Event().wait()
    except asyncio.CancelledError:
      self.cancelled = True
      raise


class _HeartbeatOnlyChildRunner(_ChildRunner):
  """A live child whose only events, past the gap, are stream heartbeats."""

  cancelled = False
  activity_clock: _ActivityClock

  async def run(self, **kwargs: object) -> None:
    try:
      for _ in range(10):
        self.activity_clock.now += 0.02
        self.kwargs["event_log"].append({
          "type": "heartbeat",
          "elapsed_s": 0,
          "last_progress_s": 0,
          "events": 1,
        })
        await self.activity_clock.wait_for_guard()
    except asyncio.CancelledError:
      self.cancelled = True
      raise
    await super().run(**kwargs)


class _ToolInFlightChildRunner(_ChildRunner):
  """A child silent past the gap while one of its tool calls is running."""

  cancelled = False
  activity_clock: _ActivityClock

  async def run(self, **kwargs: object) -> None:
    event_log = self.kwargs["event_log"]
    event_log.append({
      "type": "tool_call_start",
      "tool_call_id": "call-1",
      "tool_name": "web_search",
      "tool_input": {"query": "filings"},
    })
    try:
      self.activity_clock.now += 0.2
      await self.activity_clock.wait_for_guard()
    except asyncio.CancelledError:
      self.cancelled = True
      raise
    event_log.append({
      "type": "tool_call_complete",
      "tool_call_id": "call-1",
      "tool_name": "web_search",
      "result": {"results": []},
    })
    await super().run(**kwargs)


_SHORT_SILENCE = ContainmentSettings(
  max_concurrent_children=2, child_silence_timeout_seconds=0.05,
)


@pytest.fixture
def _short_guard_poll(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(runner_sub_agents, "STREAM_GUARD_POLL_INTERVAL", 0.01)


@pytest.mark.usefixtures("_short_guard_poll")
def test_wedged_child_is_cancelled_by_the_activity_guard(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  _activity_clock: _ActivityClock,
) -> None:
  _ChildRunner.instances.clear()
  parent = _parent(
    tmp_path, session_log=_SessionLog("never reached"), containment=_SHORT_SILENCE,
  )
  monkeypatch.setattr(gateway_runner, "AgentRunner", _WedgedChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(parent)

  child = _ChildRunner.instances[-1]
  assert isinstance(child, _WedgedChildRunner)
  assert child.cancelled is True
  assert child.closed is True
  assert error is None
  assert result is not None
  assert result.execution.status == "interrupted"
  assert result.execution.terminal_reason is not None
  assert result.execution.terminal_reason.startswith(
    "stalled: Sub-agent stalled: no activity for"
  )
  errors = [
    entry.event
    for entry in child.kwargs["event_log"].entries
    if entry.event.get("type") == "error"
  ]
  assert [event["error_sub_code"] for event in errors] == ["stalled"]


@pytest.mark.usefixtures("_short_guard_poll")
@pytest.mark.parametrize(
  "child_cls",
  [_HeartbeatOnlyChildRunner, _ToolInFlightChildRunner],
  ids=["heartbeats-only", "tool-in-flight"],
)
def test_live_child_outlasts_the_activity_gap(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  child_cls: type[_ChildRunner],
  _activity_clock: _ActivityClock,
) -> None:
  _ChildRunner.instances.clear()
  parent = _parent(
    tmp_path, session_log=_SessionLog("Done."), containment=_SHORT_SILENCE,
  )
  monkeypatch.setattr(gateway_runner, "AgentRunner", child_cls)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(parent)

  child = _ChildRunner.instances[-1]
  assert getattr(child, "cancelled") is False
  assert error is None
  assert isinstance(result, TaskResult)
  assert result.execution.status == "succeeded"


class _ToolInputStreamingProvider(_Provider):
  """A child provider composing a large tool input: deltas only, past the gap."""

  def __init__(
    self,
    clock: _ActivityClock,
    heartbeat: asyncio.Event,
    guard_poll: asyncio.Event,
  ) -> None:
    self.clock = clock
    self.heartbeat = heartbeat
    self.guard_poll = guard_poll

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> object:
    return object()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    return None

  def build_request_params(self, **_kwargs: Any) -> dict[str, Any]:
    return {}

  async def stream(self, client: Any, params: dict[str, Any]):
    for _ in range(12):
      self.heartbeat.clear()
      self.clock.now += 0.025
      yield StreamEvent(type="tool_use_delta", tool_input_json="x")
      await self.heartbeat.wait()
      # Do not finish before the parent has checked activity at this time.
      # Without heartbeat observation, that check cancels the child once the
      # virtual stream duration exceeds the activity gap.
      self.guard_poll.clear()
      await self.guard_poll.wait()
    yield StreamEvent(type="text_delta", text="Done.")
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "Done."})
    yield StreamEvent(type="message_end", stop_reason="end_turn")


def test_real_child_streaming_tool_input_outlasts_the_activity_gap(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  _activity_clock: _ActivityClock,
) -> None:
  silence = ContainmentSettings(
    max_concurrent_children=2, child_silence_timeout_seconds=0.1,
  )
  monkeypatch.setattr(runner_sub_agents, "STREAM_GUARD_POLL_INTERVAL", 0.01)
  monkeypatch.setattr(runner_stream_turn, "STREAM_PROGRESS_LOG_INTERVAL", 0.02)
  monkeypatch.setattr(gateway_runner, "STREAM_GUARD_POLL_INTERVAL", 0.02)
  clock = _activity_clock
  heartbeat = asyncio.Event()
  guard_poll = clock.guard_poll
  parent = _parent(
    tmp_path,
    session_log=AgentSessionLog(tmp_path / "session.jsonl"),
    containment=silence,
  )
  execution = stub_bound_capability_execution(
    provider=_ToolInputStreamingProvider(clock, heartbeat, guard_poll),
    model="child-model",
    effort="medium",
    capability_id="node.explore",
    credential_principal="user",
    auth_config={"api_key": "child-secret"},
  )
  observed: list[object] = []

  def observe(event: dict[str, Any], _sid: str) -> None:
    observed.append(event.get("type"))
    if event.get("type") == "heartbeat":
      heartbeat.set()

  result, error = _spawn(
    parent,
    capability_execution=execution,
    on_sub_event=observe,
  )

  assert error is None
  assert isinstance(result, TaskResult)
  assert result.execution.status == "succeeded"
  # The stream's only runner-visible output before its text is the guard's
  # heartbeat, and that is what kept the parent from calling the child wedged.
  first_text = observed.index("text_delta")
  assert observed[:first_text]
  assert set(observed[:first_text]) == {"heartbeat"}
  assert "error" not in observed
  assert clock.now > silence.child_silence_timeout_seconds


class _RefusingChildProvider(_Provider):
  """A child provider that delivers text, then stops with ``refusal``."""

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> object:
    return object()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    return None

  def build_request_params(self, **_kwargs: Any) -> dict[str, Any]:
    return {}

  async def stream(self, client: Any, params: dict[str, Any]):
    yield StreamEvent(type="text_delta", text="Partial findings.")
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "Partial findings."})
    yield StreamEvent(
      type="message_end",
      stop_reason="refusal",
      stop_details={
        "type": "refusal",
        "category": "reasoning_extraction",
        "explanation": "The request asks for internal reasoning.",
      },
    )


def test_refused_child_settles_with_refusal_signal_and_keeps_its_narrative(
  tmp_path: Path,
) -> None:
  from agent_gateway.sub_agent_narrative_result import (
    read_task_result_terminal_narrative,
  )
  from agent_gateway.sub_agent_skill_state import classify_child_outcome

  parent = _parent(tmp_path, session_log=AgentSessionLog(tmp_path / "session.jsonl"))
  execution = stub_bound_capability_execution(
    provider=_RefusingChildProvider(),
    model="child-model",
    effort="medium",
    capability_id="node.explore",
    credential_principal="user",
    auth_config={"api_key": "child-secret"},
  )
  observed: list[dict[str, Any]] = []

  result, error = _spawn(
    parent,
    capability_execution=execution,
    on_sub_event=lambda event, _sid: observed.append(dict(event)),
  )

  assert error is None
  assert isinstance(result, TaskResult)
  assert result.execution.status == "interrupted"
  assert result.execution.terminal_reason == "refusal: reasoning_extraction"
  assert read_task_result_terminal_narrative(
    result,
    workspace_dir=str(tmp_path),
  ) == "Partial findings."
  classification = classify_child_outcome(result.model_dump(mode="json"), None)
  assert classification.succeeded is False
  assert classification.error is not None
  assert classification.error["code"] == "refusal: reasoning_extraction"
  types = [event.get("type") for event in observed]
  assert "refusal" in types
  assert not {"error", "run_error"} & set(types)


@pytest.mark.parametrize("method", ["spawn", "resume"])
def test_child_cost_accumulator_carries_observation_threshold(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  method: str,
) -> None:
  _ChildRunner.instances.clear()
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = (
    _spawn(parent, cost_observation_threshold_usd=3.0)
    if method == "spawn"
    else _resume(parent, cost_observation_threshold_usd=3.0)
  )

  assert error is None
  assert isinstance(result, TaskResult)
  child_kwargs = _ChildRunner.instances[0].kwargs
  accumulator = child_kwargs["_cost_accumulator"]
  assert isinstance(accumulator, CostAccumulator)
  assert accumulator.observation_threshold_usd == pytest.approx(3.0)
  accumulator.add(1.25)
  assert accumulator.total == pytest.approx(1.25)
  assert accumulator.observation_threshold_crossed is False


@pytest.mark.parametrize("method", ["spawn", "resume"])
def test_child_without_threshold_gets_plain_cost_accumulator(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  method: str,
) -> None:
  _ChildRunner.instances.clear()
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(parent) if method == "spawn" else _resume(parent)

  assert error is None
  assert isinstance(result, TaskResult)
  accumulator = _ChildRunner.instances[0].kwargs["_cost_accumulator"]
  assert isinstance(accumulator, CostAccumulator)
  assert accumulator.observation_threshold_usd is None


@pytest.mark.parametrize("method,approved", [
  ("spawn", True),
  ("spawn", False),
  ("resume", True),
  ("resume", False),
])
def test_child_approval_uses_parent_session_and_parent_visible_child_log(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  method: str,
  approved: bool,
) -> None:
  from agent_gateway.admission import capture_job_context, root_context_from_identity
  from agent_workflow_contracts.models import AdmittedResearchBinding

  _ChildRunner.instances.clear()
  parent_events: list[tuple[dict[str, Any], str]] = []
  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  parent._log = EventLog(
    on_event=lambda event, session_id: parent_events.append(
      (event, session_id)
    ),
    session_id="parent-session",
  )
  parent._log.append({"type": "text_delta", "text": "before child"})
  parent_session = GatewaySession(
    session_id="parent-session",
    api_key_hash="hash",
    created_at=1,
    expires_at=2,
    user_id="owner",
    owner_user_id="owner",
  )
  child_session = GatewaySession(
    session_id="sub0:parent-session",
    api_key_hash="hash",
    created_at=1,
    expires_at=2,
    user_id="owner",
    owner_user_id="owner",
  )
  capability_execution = _execution()
  dispatcher = _approval_dispatcher(parent_session, child_session, capability_bind=capability_execution.bind)
  capture_job_context(child_session, root_context_from_identity(
    tenant=None,
    job_id=child_session.session_id,
    tool_ids=frozenset(),
    withheld_tools=frozenset(),
    research_binding=AdmittedResearchBinding(research_file_id=42),
    approval_route=dispatcher._approval_route,
    selection_provenance=None,
  ))
  _ApprovalChildRunner.approved = approved
  monkeypatch.setattr(gateway_runner, "AgentRunner", _ApprovalChildRunner)

  result, error = (
    _spawn(parent, capability_execution=capability_execution, dispatcher=dispatcher, sub_session=child_session)
    if method == "spawn"
    else _resume(parent, capability_execution=capability_execution, dispatcher=dispatcher, sub_session=child_session)
  )

  assert error is None
  assert isinstance(result, TaskResult)
  approval_event, delivery_session_id = next(
    item for item in parent_events
    if item[0]["type"] == "tool_approval_request"
  )
  assert approval_event == {
    "type": "tool_approval_request",
    "tool_call_id": "call-start-quant",
    "approval_id": "approval-start-quant",
    "nonce": "nonce-start-quant",
    "tool_name": "start_quant_research",
    "tool_input": {"request": {"research_file_id": 42}},
    "resolved_qualifier": "",
    "reason": "state mutation requires approval",
    "allow_persistent_approval": False,
    "ts": approval_event["ts"],
    "sub_agent_id": "sub0:parent-session",
  }
  assert delivery_session_id == "parent-session"
  assert [entry.seq for entry in parent._log.entries] == [1, 2]
  assert parent._log.entries[1].event == approval_event
  assert dispatcher._event_log is _ChildRunner.instances[0].kwargs[
    "event_log"
  ]
  assert dispatcher._session_id == "parent-session"
  assert _ChildRunner.instances[0].approval_result == {
    "approved": approved,
    "allow_tool_type": False,
    "approval_id": "approval-start-quant",
  }
  assert parent_session.pending_tools == {}
  assert parent_session.approval_queues == {}
  assert dispatcher._session is child_session
  assert child_session.pending_tools == {}
  assert child_session.approval_queues == {}


@pytest.mark.parametrize("method", ["spawn", "resume"])
def test_child_runner_owns_captured_session_and_job_handler_context(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  method: str,
) -> None:
  from agent_gateway.admission import (
    capture_job_context,
    current_parent_context,
    root_context_from_identity,
  )
  from agent_gateway.approval_route import NoApprovalRoute
  from agent_workflow_contracts.models import AdmittedResearchBinding

  parent = _parent(tmp_path, session_log=_SessionLog("Done."))
  parent_session = GatewaySession(
    session_id="parent-session",
    api_key_hash="hash",
    created_at=1,
    expires_at=2,
    user_id="parent-owner",
    owner_user_id="parent-owner",
  )
  child_session = GatewaySession(
    session_id="sub0:parent-session",
    api_key_hash="hash",
    created_at=1,
    expires_at=2,
    user_id="child-alias",
    owner_user_id="child-owner",
  )
  for session, research_file_id in ((parent_session, 11), (child_session, 42)):
    capture_job_context(session, root_context_from_identity(
      tenant=None,
      job_id=session.session_id,
      tool_ids=frozenset(),
      withheld_tools=frozenset(),
      research_binding=AdmittedResearchBinding(research_file_id=research_file_id),
      approval_route=NoApprovalRoute(),
      selection_provenance=None,
    ))
  parent._gateway_session = parent_session
  parent._context_research_file_id = 11
  child_context = current_parent_context(child_session)
  bound_runners: list[AgentRunner] = []
  handler_contexts = []

  def bind_job_runner(runner: AgentRunner) -> None:
    bound_runners.append(runner)
    job_handler = lambda: current_parent_context(runner._gateway_session)
    handler_contexts.append(job_handler)

  class SessionChildRunner(AgentRunner):
    async def run(self, *args: Any, **kwargs: Any) -> None:
      self._runner_id = f"runner-{self._full_session_id}"
      assert handler_contexts[0]() is child_context
      self._log.append({
        "type": "stream_complete",
        "usage": {"input_tokens": 11, "output_tokens": 7},
      })

    async def force_close(self, timeout: float = 2.0) -> None:
      pass

  monkeypatch.setattr(gateway_runner, "AgentRunner", SessionChildRunner)
  capability_execution = _execution()
  kwargs = {
    "capability_execution": capability_execution,
    "skill_name": "explore",
    "logical_task": _LOGICAL_TASK,
    "attempt": _ATTEMPT,
    "result_requirement": _RESULT,
    "result_provenance": _PROVENANCE,
    "dispatcher": _approval_dispatcher(parent_session, child_session, capability_bind=capability_execution.bind),
    "sub_session": child_session,
    "bind_job_runner": bind_job_runner,
  }
  result, error = asyncio.run(
    parent.spawn_sub_agent("research this", **kwargs)
    if method == "spawn"
    else parent.resume_sub_agent(
      original_task_id="task:prior",
      reconstructed_messages=[{"role": "user", "content": "resume"}],
      parent_messages=[],
      usage_aggregator=parent._aggregator,
      **kwargs,
    )
  )

  assert error is None
  assert isinstance(result, TaskResult)
  assert len(bound_runners) == 1
  child_runner = bound_runners[0]
  assert child_runner._gateway_session is child_session
  assert child_runner._role == "sub_agent"
  assert child_runner._sub_agent_id == child_session.session_id
  assert child_runner._context_research_file_id == child_context.research_binding.research_file_id
  assert child_runner._usage_user_id == "child-owner"
  assert handler_contexts[0]() is child_context
  assert handler_contexts[0]() is not current_parent_context(parent_session)


def test_spawn_sub_agent_requires_durable_terminal_message_log(
  tmp_path: Path,
) -> None:
  with pytest.raises(
    ValueError,
    match="narrative child execution requires a durable session log",
  ):
    _spawn(_parent(tmp_path, session_log=None))


def _admitted_entry() -> TaskEntry:
  """A registry entry carrying the authority frozen at admission (B-3)."""

  admitted = sealed_admitted_task(
    logical_task=_LOGICAL_TASK,
    attempt=_ATTEMPT,
    result_requirement=_RESULT,
  )
  return TaskEntry(
    task_id=_ATTEMPT.physical_task_id,
    task_type="agent",
    admitted_task=admitted,
  )


def test_spawn_settlement_derives_the_outcome_from_admitted_authority(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  # The runner-to-constructor handoff (B-3): ``spawn_sub_agent`` passes the
  # entry's admitted task into settlement, so the derivation sees the grant
  # and the bindings frozen at admission. Drop that pass and the settled
  # result carries no outcome at all.
  _ChildRunner.instances.clear()
  entry = _admitted_entry()
  assert entry.admitted_task is not None
  parent = _parent(tmp_path, session_log=_SessionLog("Partial findings."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _FailedRetrievalChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(
    parent,
    result_provenance=provenance_of(entry.admitted_task),
    task_entry=entry,
  )

  assert error is None
  assert isinstance(result, TaskResult)
  assert result.execution.status == "succeeded"
  assert result.outcome is not None
  assert result.outcome.assessment_source == "mechanically_derived"
  # The grant intersected with the source-capability binding is exactly
  # ``web_search``; its only retrieval failed.
  assert result.outcome.disposition == "insufficient_evidence"
  assert result.outcome.unmet_requirements == (SOURCE_TOOL_ID,)


def test_spawn_settlement_without_an_admitted_entry_derives_no_outcome(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  # The negative control on the same execution: with no admitted authority in
  # scope no assessment occurred, so the settled result stays unqualified.
  # Together with the test above this pins that the outcome is read from the
  # admitted task and never from the ambient tool surface.
  _ChildRunner.instances.clear()
  parent = _parent(tmp_path, session_log=_SessionLog("Partial findings."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _FailedRetrievalChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _spawn(parent)

  assert error is None
  assert isinstance(result, TaskResult)
  assert result.execution.status == "succeeded"
  assert result.outcome is None


def test_resume_settlement_derives_the_outcome_from_admitted_authority(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  # The second settlement site: ``resume_sub_agent`` threads the same admitted
  # authority, so a resumed segment settles with a mechanical qualifier too.
  _ChildRunner.instances.clear()
  entry = _admitted_entry()
  assert entry.admitted_task is not None
  parent = _parent(tmp_path, session_log=_SessionLog("Partial findings."))
  monkeypatch.setattr(gateway_runner, "AgentRunner", _FailedRetrievalChildRunner)
  monkeypatch.setattr(gateway_runner, "EventLog", _EventLog)

  result, error = _resume(
    parent,
    result_provenance=provenance_of(entry.admitted_task),
    task_entry=entry,
  )

  assert error is None
  assert isinstance(result, TaskResult)
  assert result.execution.status == "succeeded"
  assert result.outcome is not None
  assert result.outcome.assessment_source == "mechanically_derived"
  assert result.outcome.disposition == "insufficient_evidence"
  assert result.outcome.unmet_requirements == (SOURCE_TOOL_ID,)


class _ApprovalParkProvider(_Provider):
  def __init__(self, cleanup_failure: str) -> None:
    self.cleanup_failure = cleanup_failure
    self.stream_calls = 0
    self.closed_clients: list[object] = []

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(
      id=model, provider=self.name,
      max_output_tokens=64_000, supports_thinking=True,
      input_cost_per_mtok=1_000_000,
      output_cost_per_mtok=1_000_000,
      cache_read_cost_per_mtok=1_000_000,
    )

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> object:
    return object()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    self.closed_clients.append(client)
    if self.cleanup_failure == "close_error":
      raise RuntimeError("provider resource close failed")
    if self.cleanup_failure == "close_cancel":
      raise asyncio.CancelledError

  def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
    return kwargs

  async def stream(self, client: Any, params: dict[str, Any]):
    self.stream_calls += 1
    yield StreamEvent(type="message_start", input_tokens=11, cache_read_tokens=4)
    for call_id, query in (
      ("call-completed-sibling", "completed"),
      ("call-needs-approval", "pending"),
      ("call-unscheduled", "later"),
    ):
      payload = {"query": query}
      yield StreamEvent(
        type="tool_use_end",
        tool_id=call_id, tool_name=SOURCE_TOOL_ID, tool_input=payload,
        raw_block={
          "type": "tool_use", "id": call_id,
          "name": SOURCE_TOOL_ID, "input": payload,
        },
      )
    yield StreamEvent(type="usage_update", output_tokens=7)
    yield StreamEvent(type="message_end", stop_reason="tool_use", request_input_tokens=15)


class _ApprovalParkCodeResource:
  def __init__(self, *, cancel_close: bool) -> None:
    self.cancel_close = cancel_close
    self.closed = False

  async def aclose(self) -> None:
    self.closed = True
    if self.cancel_close:
      raise asyncio.CancelledError


def _exercise_approval_park_child(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  *,
  resumed: bool,
  cleanup_failure: str,
) -> None:
  from agent_gateway.admission import capture_job_context, root_context_from_identity
  from agent_gateway.approval_route import NoApprovalRoute
  from agent_workflow_contracts.models import AdmittedResearchBinding

  async def case() -> None:
    journal = AgentSessionLog(tmp_path / "native-child.jsonl")
    provider = _ApprovalParkProvider(cleanup_failure)
    execution = stub_bound_capability_execution(
      provider=provider, model="child-model", effort="medium",
      capability_id="node.explore", credential_principal="user",
      auth_config={"api_key": "child-secret"},
    )
    definitions = [{
      "name": SOURCE_TOOL_ID,
      "description": "Read admitted evidence",
      "input_schema": {"type": "object"},
    }]
    completed_inputs: list[dict[str, Any]] = []

    async def handler(tool_input: dict[str, Any], **_kwargs: Any):
      completed_inputs.append(dict(tool_input))
      return {"value": "completed evidence"}, None

    dispatcher = ToolDispatcher(
      mcp_client=McpClientManager(config_path=None),
      local_tool_handlers={SOURCE_TOOL_ID: handler},
      get_tool_definitions=lambda: definitions,
      capability_bind=execution.bind,
      role="owner",
      needs_approval=lambda *_args: False,
      run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    )
    parent = AgentRunner(
      event_log=EventLog(), dispatcher=dispatcher,
      session_id="parent-session", capability_execution=execution,
      user_id="child-owner", billing_mode="byok", rate_table_version="v1",
      agent_session_log=journal, workspace_dir=tmp_path,
    )
    admitted = sealed_admitted_task(
      logical_task=_LOGICAL_TASK, attempt=_ATTEMPT, result_requirement=_RESULT,
    )
    admission_payload = admitted.model_dump(mode="json")
    admission_payload.pop("admitted_task_digest")
    admission_payload["model_bind"] = execution.bind.model_dump(mode="json")
    admission_payload["model_bind_digest"] = sha256_digest(execution.bind)
    seal_admitted_task_payload(admission_payload)
    admitted = AdmittedTask.model_validate(admission_payload)
    entry = parent._task_registry.register(
      "agent", task_id=admitted.attempt.physical_task_id,
    )
    entry.admitted_task = admitted
    child_session = GatewaySession(
      session_id="sub0:parent-session", api_key_hash="hash",
      created_at=1, expires_at=2, user_id="child-owner",
      owner_user_id="child-owner",
    )
    capture_job_context(child_session, root_context_from_identity(
      tenant=None,
      job_id=admitted.attempt.physical_task_id,
      tool_ids=frozenset({SOURCE_TOOL_ID}), withheld_tools=frozenset(),
      research_binding=AdmittedResearchBinding(), approval_route=NoApprovalRoute(),
      selection_provenance=None,
    ))
    kernel: Any = _ApprovalParkCodeResource(
      cancel_close=cleanup_failure == "code_cancel",
    )
    reader: Any = _ApprovalParkCodeResource(cancel_close=False)
    child_session.code_execution_kernels["test"] = kernel
    child_session.code_execution_frame_reader = reader
    park = ApprovalPark(
      job_id=admitted.attempt.physical_task_id,
      original_tool_call_id="call-needs-approval",
      approval_id="approval-child", nonce="private-child-nonce",
    )
    original_dispatch = dispatcher.dispatch_prepared

    async def dispatch_prepared(
      tool_call_id: str,
      tool_name: str,
      prepared_call: PreparedToolCall,
      **kwargs: Any,
    ):
      if tool_call_id == park.original_tool_call_id:
        assert prepared_call.materialize_input() == {"query": "pending"}
        raise park
      return await original_dispatch(tool_call_id, tool_name, prepared_call, **kwargs)

    monkeypatch.setattr(dispatcher, "dispatch_prepared", dispatch_prepared)
    original_append = journal.append_sync

    def append_with_fault(event: dict[str, Any]):
      if (
        cleanup_failure in {"commit_error", "nonawait_commit"}
        and event.get("type") == "stream_complete"
        and event.get("terminal_disposition") == "awaiting_approval"
      ):
        raise OSError("park journal unavailable")
      if cleanup_failure == "commit_error" and event.get("type") == "run_error":
        raise OSError("failure journal unavailable")
      return original_append(event)

    monkeypatch.setattr(journal, "append_sync", append_with_fault)
    prior = SubAgentResultEvidence(
      usage={
        "input_tokens": 19, "output_tokens": 3,
        "cache_read_input_tokens": 2, "estimated_cost": 0.25,
      },
      tools_used=("prior_tool",), fms_results=(),
      artifact_events=(), warning_parts=(),
    )
    bound_runners: list[AgentRunner] = []
    # Exact admission remains the result authority even if the separately
    # supplied model/capability/grant provenance projections differ.
    provenance = TaskResultProvenance(
      admitted_task_digest=admitted.admitted_task_digest,
      model_bind_digest=_DIGEST,
      capability_binding_digest=_DIGEST,
      tool_grant_digest=_DIGEST,
    )
    kwargs = {
      "capability_execution": execution, "skill_name": "explore",
      "logical_task": _LOGICAL_TASK, "attempt": _ATTEMPT,
      "result_requirement": _RESULT, "result_provenance": provenance,
      "dispatcher": dispatcher, "task_entry": entry,
      "admitted_task": admitted, "sub_session": child_session,
      "bind_job_runner": bound_runners.append,
    }
    result: TaskResult | None = None
    try:
      result, error = (
        await parent.resume_sub_agent(
          original_task_id="task:prior",
          reconstructed_messages=[{"role": "user", "content": "resume"}],
          parent_messages=[], prior_evidence=prior,
          usage_aggregator=parent._aggregator, **kwargs,
        )
        if resumed
        else await parent.spawn_sub_agent("research this", **kwargs)
      )
      assert error is None
    except asyncio.CancelledError:
      assert cleanup_failure in {"close_cancel", "code_cancel"}
      result = entry.task_result
    assert isinstance(result, TaskResult)
    expected_status = (
      "awaiting_approval" if cleanup_failure == "clean"
      else "cancelled" if cleanup_failure in {"close_cancel", "code_cancel"}
      else "failed"
    )
    assert result.execution.status == expected_status
    child = bound_runners[0]
    assert type(child) is AgentRunner
    assert child._active_client is None
    assert len(provider.closed_clients) == 1
    assert provider.stream_calls == 1
    assert completed_inputs == [{"query": "completed"}]
    assert kernel.closed and reader.closed
    assert child_session.code_execution_kernels == {}
    assert child_session.code_execution_frame_reader is None
    assert child._task_registry.owner is not None
    assert child._task_registry.owner.job_id == admitted.attempt.physical_task_id
    assert child._task_registry._owner_completed is (cleanup_failure != "clean")
    assert parent._task_registry._child_registries[admitted.attempt.physical_task_id] is child._task_registry
    durable_entries, _ = await journal.query(order="asc", runner_id=child._runner_id)
    durable_events = [item.event for item in durable_entries]
    awaiting = [
      event for event in durable_events
      if event.get("type") == "stream_complete"
      and event.get("terminal_disposition") == "awaiting_approval"
    ]
    if cleanup_failure in {"commit_error", "nonawait_commit"}:
      assert awaiting == []
      if cleanup_failure == "commit_error":
        assert child._terminal_closure_event is not None
        assert child._terminal_closure_event["terminal_disposition"] == "awaiting_approval"
        assert child._approval_park is park
      else:
        assert (
          child._terminal_closure_event is None
          or child._terminal_closure_event.get("terminal_disposition") != "awaiting_approval"
        )
        assert child._approval_park is None
    else:
      assert len(awaiting) == 1
      assert child._terminal_closure_event is not None
      assert child._terminal_closure_event["terminal_disposition"] == "awaiting_approval"
      assert child._approval_park is park
      assert awaiting[0]["usage"]["input_tokens"] == 11
      assert awaiting[0]["usage"]["output_tokens"] == 7
    for events in ([item.event for item in child._log.entries], durable_events):
      assert any(
        event.get("type") == "tool_call_complete"
        and event.get("tool_call_id") == "call-completed-sibling"
        for event in events
      )
      if cleanup_failure == "clean":
        assert not any(
          event.get("type") in {"tool_call_complete", "tool_call_interrupted"}
          and event.get("tool_call_id") in {"call-needs-approval", "call-unscheduled"}
          for event in events
        )
        assert not {"error", "run_error", "interrupted", "skill_result"} & {
          event.get("type") for event in events
        }
    if cleanup_failure == "clean":
      assert result.logical_task == admitted.logical_task
      assert result.attempt == admitted.attempt
      assert result.provenance == provenance_of(admitted)
      assert result.observation.transcript.owner_id == admitted.attempt.physical_task_id
      assert result.observation.activity.owner_id == admitted.attempt.physical_task_id
      usage = result.observation.usage
      assert usage.input_tokens == (30 if resumed else 11)
      assert usage.output_tokens == (10 if resumed else 7)
      assert usage.cached_input_tokens == (6 if resumed else 4)
      assert usage.cost_usd == (22.25 if resumed else 22.0)
      assert result.evidence.tools_used == (
        ("prior_tool", SOURCE_TOOL_ID, SOURCE_TOOL_ID)
        if resumed else (SOURCE_TOOL_ID, SOURCE_TOOL_ID)
      )
      assert result.outcome is None
      assert result.values.terminal_narrative is None
      assert result.values.projection is None
      assert result.values.artifacts == ()
      assert park.nonce not in result.model_dump_json()
      assert not any(park.nonce in str(event) for event in durable_events)

  asyncio.run(case())


@pytest.mark.parametrize(
  "cleanup_failure",
  ["clean", "close_error", "close_cancel", "code_cancel", "commit_error", "nonawait_commit"],
)
def test_spawn_approval_park_preserves_admission_usage_and_owner(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  cleanup_failure: str,
) -> None:
  _exercise_approval_park_child(
    monkeypatch, tmp_path, resumed=False, cleanup_failure=cleanup_failure,
  )


@pytest.mark.parametrize(
  "cleanup_failure",
  ["clean", "close_error", "close_cancel", "code_cancel", "commit_error", "nonawait_commit"],
)
def test_resume_approval_park_preserves_admission_usage_and_owner(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  cleanup_failure: str,
) -> None:
  _exercise_approval_park_child(
    monkeypatch, tmp_path, resumed=True, cleanup_failure=cleanup_failure,
  )
