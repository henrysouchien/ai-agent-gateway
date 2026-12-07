from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from functools import partial
from agent.autonomous.launch_admission import answer_tool_question
from api.product_tool_registration import product_tool_registration_composition
# ruff: noqa: E402

from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import (
  AgentRunner,
  AgentSessionLog,
  EventLog,
  McpClientManager,
  ParentMessage,
  TaskRegistry,
  TaskState,
  ToolDispatcher,
)
from hank_model_transport.providers import (
  CostEstimate,
  ModelInfo,
)
from agent_gateway.sub_agent_messages import make_send_message_handler
from agent_gateway.runner import StreamTurnResult
from gateway_test_support.capability_execution_test_support import (
  stub_runner_capability_execution,
)
from gateway_test_support.host_policy import owner_session_host_policy
from agent_gateway.admission import default_root_provenance, ParentContext
from agent_gateway.approval_route import NoApprovalRoute
from agent_gateway.task_registry import RegistryOwner
from agent_workflow_contracts.models import AdmittedResearchBinding, AdmittedTenant


_TENANT = AdmittedTenant(tenant_id=None, storage_id="alice", role="owner")
_ROOT_JOB = "sess-root"


def _job_context(
  job_id: str,
  *,
  tenant: AdmittedTenant | None = _TENANT,
  handle_grants: frozenset[str] = frozenset(),
) -> ParentContext:
  return ParentContext(
    tenant=tenant,
    research_binding=AdmittedResearchBinding(),
    children=None,
    tool_ids=None,
    withheld=frozenset(),
    handle_grants=handle_grants,
    remaining_usd=None,
    job_id=job_id,
    depth=0 if job_id == _ROOT_JOB else 1,
    approval_route=NoApprovalRoute(),
  )


def _root_caller() -> ParentContext:
  return _job_context(_ROOT_JOB)


def _root_registry(
  *,
  inbox: asyncio.Queue[ParentMessage] | None = None,
  tenant: AdmittedTenant | None = _TENANT,
) -> TaskRegistry:
  return TaskRegistry(owner=RegistryOwner(
    job_id=_ROOT_JOB,
    tenant=lambda: tenant,
    inbox=inbox,
  ))


def _bind_receipt() -> dict[str, str]:
  return {
    "capability_id": "node.implement",
    "provider": "anthropic",
    "model": "claude-sonnet-4-6",
    "effort": "high",
    "policy_id": "test-policy",
    "policy_version": "1",
    "credential_principal": "user",
    "run_mode": "interactive",
  }


def _run(coro):
  return asyncio.run(coro)


class _NullMcpClient(McpClientManager):
  def __init__(self) -> None:
    super().__init__(config_path=None)


class _RegistryRunner:
  def __init__(self, registry: TaskRegistry | None) -> None:
    self._task_registry = registry


class _DurableRegistryRunner(_RegistryRunner):
  _runner_id = "runner_new"
  _role = "writer"
  _full_session_id = "sess-parent"
  _usage_user_id = "alice"

  def __init__(self, registry: TaskRegistry | None) -> None:
    super().__init__(registry)
    self.events: list[dict[str, Any]] = []
    self.order: list[str] = []

  async def _append_durable_event(self, event: dict[str, Any]) -> Any:
    self.order.append("append")
    self.events.append(dict(event))
    return SimpleNamespace(seq=len(self.events))


class _RecordingQueue(asyncio.Queue[ParentMessage]):
  def __init__(self, order: list[str]) -> None:
    super().__init__()
    self.order = order

  async def put(self, item: ParentMessage) -> None:
    self.order.append("put")
    await super().put(item)


class _FailingQueue(asyncio.Queue[ParentMessage]):
  async def put(self, item: ParentMessage) -> None:
    _ = item
    raise RuntimeError("queue closed")


class _StubProvider:
  name = "stub"

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return True

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = config, timeout
    return object()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = client, timeout

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(id=model, provider=self.name, max_output_tokens=16_384)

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
    if False:
      yield

  def estimate_cost(
    self,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
  ) -> CostEstimate:
    _ = model, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens
    return CostEstimate()


def _make_dispatcher(event_log: EventLog | None = None) -> ToolDispatcher:
  return ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    event_log=event_log or EventLog(),
    session_id="sess-send-message",
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )


def test_make_send_message_handler_delivers_message_by_task_id() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.RUNNING)
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)

  result, error = _run(handler({"to": entry.task_id, "message": "Check the appendix"}))

  assert error is None
  assert result is not None
  assert result["status"] == "queued"
  assert result["task_id"] == entry.task_id
  assert result["message_id"]
  parent_message = entry.message_inbox.get_nowait()
  assert parent_message.text == "Check the appendix"
  assert parent_message.message_id in entry.delivered_messages


def test_make_send_message_handler_emits_parent_message_sent_with_correlation() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  entry.capability_bind_receipt = _bind_receipt()
  entry.metadata.update(
    {
      "owner_runner_id": "runner_old",
      "owner_role": "writer",
      "sub_agent_id": "sub0:sess-parent",
      "parent_turn_id": "turn-1",
      "call_index": 0,
      "task_type": "background",
      "capability_bind": _bind_receipt(),
    }
  )
  registry.transition(entry.task_id, TaskState.RUNNING)
  runner = _DurableRegistryRunner(registry)
  handler = make_send_message_handler([runner], caller=_root_caller)

  result, error = _run(handler({"to": entry.task_id, "message": "Check the appendix"}))

  assert error is None
  assert result is not None
  assert len(runner.events) == 1
  event = runner.events[0]
  assert result["status"] == "accepted"
  assert result["task_id"] == entry.task_id
  assert result["message_id"] == event["message_id"]
  assert event["type"] == "parent_message_sent"
  assert event["task_id"] == entry.task_id
  assert event["owner_runner_id"] == "runner_old"
  assert event["owner_role"] == "writer"
  assert event["sub_agent_id"] == "sub0:sess-parent"
  assert event["parent_turn_id"] == "turn-1"
  assert event["call_index"] == 0
  assert event["task_type"] == "background"
  assert event["capability_bind"] == _bind_receipt()
  assert event["message"] == "Check the appendix"
  assert event["message_id"]
  parent_message = entry.message_inbox.get_nowait()
  assert parent_message.message_id == event["message_id"]
  assert parent_message.sent_at == event["sent_at"]


def test_make_send_message_handler_emits_before_deliver() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.RUNNING)
  runner = _DurableRegistryRunner(registry)
  entry.message_inbox = _RecordingQueue(runner.order)
  handler = make_send_message_handler([runner], caller=_root_caller)

  result, error = _run(handler({"to": entry.task_id, "message": "Check ordering"}))

  assert error is None
  assert result is not None
  assert result["status"] == "accepted"
  assert result["task_id"] == entry.task_id
  assert result["message_id"] == runner.events[0]["message_id"]
  assert runner.order == ["append", "put"]


def test_make_send_message_handler_is_idempotent_for_delivered_message_id() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  entry.accepted_parent_messages["msg-existing"] = ParentMessage(
    message_id="msg-existing",
    text="Replay",
    sent_at=1.0,
  )
  entry.delivered_messages.add("msg-existing")
  registry.transition(entry.task_id, TaskState.RUNNING)
  runner = _DurableRegistryRunner(registry)
  handler = make_send_message_handler([runner], caller=_root_caller)

  result, error = _run(handler({"to": entry.task_id, "message": "Replay", "message_id": "msg-existing"}))

  assert error is None
  assert result == {
    "status": "queued",
    "task_id": entry.task_id,
    "message_id": "msg-existing",
  }
  assert runner.events == []
  assert entry.message_inbox.empty()


def test_send_message_uses_trusted_tool_call_identity_for_terminal_replay() -> None:
  async def _case() -> None:
    registry = _root_registry()
    entry = registry.register("background_agent", agent_name="writer")
    registry.transition(entry.task_id, TaskState.RUNNING)
    runner = _DurableRegistryRunner(registry)
    handler = make_send_message_handler([runner], caller=_root_caller)
    tool_ctx = SimpleNamespace(tool_call_id="toolu-send-1")

    first, first_error = await handler(
      {
        "to": entry.task_id,
        "message": "Check margins",
        "message_id": "model-spoofed-id",
      },
      tool_ctx=tool_ctx,
    )
    registry.transition(entry.task_id, TaskState.COMPLETED)
    replay, replay_error = await handler(
      {"to": entry.task_id, "message": "Check margins"},
      tool_ctx=tool_ctx,
    )
    conflict, conflict_error = await handler(
      {"to": entry.task_id, "message": "Check revenue"},
      tool_ctx=tool_ctx,
    )
    missing_identity, missing_identity_error = await handler(
      {
        "to": entry.task_id,
        "message": "Check margins",
        "message_id": "model-spoofed-id",
      },
      tool_ctx=SimpleNamespace(),
    )

    assert first_error is None
    assert replay_error is None
    assert first == replay == {
      "status": "accepted",
      "task_id": entry.task_id,
      "message_id": "toolu-send-1",
    }
    assert conflict is None
    assert conflict_error is not None
    assert conflict_error["code"] == "message_id_conflict"
    assert missing_identity is None
    assert missing_identity_error is not None
    assert missing_identity_error["code"] == "message_control_identity_invalid"
    assert len(runner.events) == 1

  _run(_case())


def test_send_message_and_completion_lock_order_is_truthful() -> None:
  async def _send_first() -> None:
    registry = _root_registry()
    entry = registry.register("background_agent", agent_name="writer")
    registry.transition(entry.task_id, TaskState.RUNNING)
    runner = _DurableRegistryRunner(registry)
    append_started = asyncio.Event()
    release_append = asyncio.Event()
    original_append = runner._append_durable_event

    async def _blocking_append(event: dict[str, Any]) -> Any:
      append_started.set()
      await release_append.wait()
      return await original_append(event)

    runner._append_durable_event = _blocking_append
    handler = make_send_message_handler([runner], caller=_root_caller)
    send = asyncio.create_task(handler({
      "to": entry.task_id,
      "message": "Accepted before completion",
      "message_id": "send-first",
    }))
    await append_started.wait()

    async def _complete() -> None:
      async with entry.finalization_lock:
        registry.transition(entry.task_id, TaskState.COMPLETED)

    completion = asyncio.create_task(_complete())
    await asyncio.sleep(0)
    assert not completion.done()
    release_append.set()
    result, error = await send
    await completion
    replay, replay_error = await handler({
      "to": entry.task_id,
      "message": "Accepted before completion",
      "message_id": "send-first",
    })
    assert error is None
    assert replay_error is None
    assert result == replay
    assert result is not None and result["status"] == "accepted"

  async def _completion_first() -> None:
    registry = _root_registry()
    entry = registry.register("background_agent", agent_name="writer")
    registry.transition(entry.task_id, TaskState.RUNNING)
    runner = _DurableRegistryRunner(registry)
    handler = make_send_message_handler([runner], caller=_root_caller)
    completion_started = asyncio.Event()
    release_completion = asyncio.Event()

    async def _complete() -> None:
      async with entry.finalization_lock:
        completion_started.set()
        await release_completion.wait()
        registry.transition(entry.task_id, TaskState.COMPLETED)

    completion = asyncio.create_task(_complete())
    await completion_started.wait()
    send = asyncio.create_task(handler({
      "to": entry.task_id,
      "message": "Too late",
      "message_id": "complete-first",
    }))
    await asyncio.sleep(0)
    assert not send.done()
    release_completion.set()
    await completion
    result, error = await send
    assert result is None
    assert error is not None and error["code"] == "already_completed"
    assert runner.events == []

  async def _case() -> None:
    await _send_first()
    await _completion_first()

  _run(_case())


def test_task_registry_rehydrates_acceptance_for_terminal_replay() -> None:
  correlation = {
    "owner_runner_id": "runner-parent",
    "owner_role": "writer",
    "sub_agent_id": "sub3:sess-parent",
    "parent_turn_id": "turn-3",
    "call_index": 3,
    "capability_bind": _bind_receipt(),
  }
  registry = _root_registry()
  registry.load_from_events([
    {
      "type": "task_registered",
      "event_schema_version": 2,
      "task_id": "bg_3",
      "task_type": "background_agent",
      "started_at": 1.0,
      **correlation,
      "metadata": {**correlation, "task_type": "background"},
      "_durable_seq": 1,
    },
    {
      "type": "parent_message_sent",
      "task_id": "bg_3",
      **correlation,
      "task_type": "background",
      "message_id": "toolu-replay",
      "message": "Use amended filing",
      "sent_at": 2.0,
      "_durable_seq": 2,
    },
    {
      "type": "task_completed",
      "task_id": "bg_3",
      **correlation,
      "task_type": "background",
      "final_state": "completed",
      "completed_at": 3.0,
      "result": {"response": "done"},
      "error": None,
      "_durable_seq": 3,
    },
  ], complete=False)
  entry = registry.get("bg_3")
  assert entry is not None
  assert entry.delivered_messages == {"toolu-replay"}
  assert entry.accepted_parent_messages["toolu-replay"] == ParentMessage(
    message_id="toolu-replay",
    text="Use amended filing",
    sent_at=2.0,
    task_id="bg_3",
    sent_seq=2,
  )
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)
  result, error = _run(handler({
    "to": "bg_3",
    "message": "Use amended filing",
    "message_id": "toolu-replay",
  }))
  assert error is None
  assert result is not None and result["status"] == "accepted"
  conflict, conflict_error = _run(handler({
    "to": "bg_3",
    "message": "Ignore amended filing",
    "message_id": "toolu-replay",
  }))
  assert conflict is None
  assert conflict_error is not None
  assert conflict_error["code"] == "message_id_conflict"


def test_replayed_parked_job_accepts_a_new_message() -> None:
  correlation = {
    "owner_runner_id": "runner-parent",
    "owner_role": "writer",
    "sub_agent_id": "sub3:sess-parent",
    "parent_turn_id": "turn-3",
    "call_index": 3,
    "capability_bind": _bind_receipt(),
  }
  registry = _root_registry()
  registry.load_from_events([{
    "type": "task_registered",
    "event_schema_version": 2,
    "task_id": "bg_3",
    "task_type": "background_agent",
    "started_at": 1.0,
    **correlation,
    "metadata": {**correlation, "task_type": "background"},
    "_durable_seq": 1,
  }], complete=False)
  entry = registry.get("bg_3")
  assert entry is not None
  assert entry.state is TaskState.PARKED
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)

  result, error = _run(handler({"to": "bg_3", "message": "Continue with the amendment"}))

  assert error is None
  assert result is not None
  assert result["status"] == "queued"
  assert entry.message_inbox.get_nowait().text == "Continue with the amendment"


def test_message_from_a_rehydrated_runner_replays_with_the_registration_task_type() -> None:
  correlation = {
    "owner_runner_id": "runner-parent",
    "owner_role": "writer",
    "sub_agent_id": "sub3:sess-parent",
    "parent_turn_id": "turn-3",
    "call_index": 3,
    "capability_bind": _bind_receipt(),
  }
  registration = {
    "type": "task_registered",
    "event_schema_version": 2,
    "task_id": "bg_3",
    "task_type": "background_agent",
    "started_at": 1.0,
    **correlation,
    "metadata": {**correlation, "task_type": "background"},
    "_durable_seq": 1,
  }
  rehydrated = _root_registry()
  rehydrated.load_from_events([dict(registration)], complete=False)
  runner = _DurableRegistryRunner(rehydrated)
  handler = make_send_message_handler([runner], caller=_root_caller)

  result, error = _run(handler({"to": "bg_3", "message": "Continue with the amendment"}))

  assert error is None
  assert result is not None
  [sent] = runner.events
  assert sent["task_type"] == "background"
  replayed = _root_registry()
  replayed.load_from_events([dict(registration), {**sent, "_durable_seq": 2}], complete=False)
  entry = replayed.get("bg_3")
  assert entry is not None
  assert entry.task_type == "background_agent"
  assert [message.text for message in entry.accepted_parent_messages.values()] == [
    "Continue with the amendment",
  ]


def test_task_registry_rejects_duplicate_durable_message_identity() -> None:
  correlation = {
    "owner_runner_id": "runner-parent",
    "owner_role": "writer",
    "sub_agent_id": "sub3:sess-parent",
    "parent_turn_id": "turn-3",
    "call_index": 3,
    "capability_bind": _bind_receipt(),
  }
  registry = _root_registry()
  events = [
    {
      "type": "task_registered",
      "event_schema_version": 2,
      "task_id": "bg_3",
      "task_type": "background_agent",
      "started_at": 1.0,
      **correlation,
      "metadata": {**correlation, "task_type": "background"},
      "_durable_seq": 1,
    },
    {
      "type": "parent_message_sent",
      "task_id": "bg_3",
      **correlation,
      "task_type": "background",
      "message_id": "duplicate",
      "message": "one",
      "sent_at": 2.0,
      "_durable_seq": 2,
    },
    {
      "type": "parent_message_sent",
      "task_id": "bg_3",
      **correlation,
      "task_type": "background",
      "message_id": "duplicate",
      "message": "one",
      "sent_at": 2.1,
      "_durable_seq": 3,
    },
  ]
  with pytest.raises(ValueError, match="duplicate durable parent-message"):
    registry.load_from_events(events, complete=False)


@pytest.mark.parametrize(
  "tamper",
  [
    "sub_agent_id",
    "owner_runner_id",
    "task_type",
  ],
)
def test_task_registry_rejects_parent_message_authority_mismatch(
  tamper: str,
) -> None:
  correlation = {
    "owner_runner_id": "runner-parent",
    "owner_role": "writer",
    "sub_agent_id": "sub3:sess-parent",
    "parent_turn_id": "turn-3",
    "call_index": 3,
    "capability_bind": _bind_receipt(),
  }
  sent = {
    "type": "parent_message_sent",
    "task_id": "bg_3",
    **correlation,
    "task_type": "background",
    "message_id": "toolu-forged",
    "message": "Use amendment",
    "sent_at": 2.0,
    "_durable_seq": 2,
  }
  if tamper == "sub_agent_id":
    sent["sub_agent_id"] = "sub-forged:sess-parent"
  elif tamper == "owner_runner_id":
    sent["owner_runner_id"] = "runner-forged"
  else:
    sent["task_type"] = "workflow_node"
  events = [
    {
      "type": "task_registered",
      "event_schema_version": 2,
      "task_id": "bg_3",
      "task_type": "background_agent",
      "started_at": 1.0,
      **correlation,
      "metadata": {**correlation, "task_type": "background"},
      "_durable_seq": 1,
    },
    sent,
  ]

  with pytest.raises(ValueError, match="invalid durable parent-message"):
    _root_registry().load_from_events(events, complete=False)


@pytest.mark.parametrize(
  "tamper",
  ["sent_before_registration", "duplicate_registration", "duplicate_completion"],
)
def test_task_registry_rejects_ambiguous_parent_message_lifecycle(
  tamper: str,
) -> None:
  correlation = {
    "owner_runner_id": "runner-parent",
    "owner_role": "writer",
    "sub_agent_id": "sub3:sess-parent",
    "parent_turn_id": "turn-3",
    "call_index": 3,
    "capability_bind": _bind_receipt(),
  }
  registration = {
    "type": "task_registered",
    "event_schema_version": 2,
    "task_id": "bg_3",
    "task_type": "background_agent",
    "started_at": 1.0,
    **correlation,
    "metadata": {**correlation, "task_type": "background"},
    "_durable_seq": 1,
  }
  sent = {
    "type": "parent_message_sent",
    "task_id": "bg_3",
    **correlation,
    "task_type": "background",
    "message_id": "toolu-window",
    "message": "Use amendment",
    "sent_at": 2.0,
    "_durable_seq": 2,
  }
  completion = {
    "type": "task_completed",
    "task_id": "bg_3",
    **correlation,
    "task_type": "background",
    "final_state": "completed",
    "completed_at": 3.0,
    "result": {"response": "done"},
    "error": None,
    "_durable_seq": 3,
  }
  if tamper == "sent_before_registration":
    sent["_durable_seq"] = 1
    registration["_durable_seq"] = 2
    events = [sent, registration]
  elif tamper == "duplicate_registration":
    duplicate = {**registration, "_durable_seq": 2}
    sent["_durable_seq"] = 3
    events = [registration, duplicate, sent]
  else:
    duplicate = {**completion, "_durable_seq": 4}
    events = [registration, sent, completion, duplicate]

  with pytest.raises(ValueError, match="ambiguous|invalid"):
    _root_registry().load_from_events(events, complete=False)


def test_task_registry_rejects_parent_message_after_completion() -> None:
  correlation = {
    "owner_runner_id": "runner-parent",
    "owner_role": "writer",
    "sub_agent_id": "sub3:sess-parent",
    "parent_turn_id": "turn-3",
    "call_index": 3,
    "capability_bind": _bind_receipt(),
  }
  events = [
    {
      "type": "task_registered",
      "event_schema_version": 2,
      "task_id": "bg_3",
      "task_type": "background_agent",
      "started_at": 1.0,
      **correlation,
      "metadata": {**correlation, "task_type": "background"},
      "_durable_seq": 1,
    },
    {
      "type": "task_completed",
      "task_id": "bg_3",
      **correlation,
      "task_type": "background",
      "final_state": "completed",
      "completed_at": 2.0,
      "result": {"response": "done"},
      "error": None,
      "_durable_seq": 2,
    },
    {
      "type": "parent_message_sent",
      "task_id": "bg_3",
      **correlation,
      "task_type": "background",
      "message_id": "toolu-too-late",
      "message": "Post completion",
      "sent_at": 3.0,
      "_durable_seq": 3,
    },
  ]

  with pytest.raises(ValueError, match="invalid durable parent-message"):
    _root_registry().load_from_events(events, complete=False)


def test_make_send_message_handler_updates_delivered_messages_after_successful_put() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.RUNNING)
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)

  result, error = _run(handler({"to": entry.task_id, "message": "Track me", "message_id": "msg-new"}))

  assert error is None
  assert result == {
    "status": "queued",
    "task_id": entry.task_id,
    "message_id": "msg-new",
  }
  assert entry.delivered_messages == {"msg-new"}


def test_make_send_message_handler_replays_exact_id_and_rejects_content_conflict() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.RUNNING)
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)
  request = {
    "to": entry.task_id,
    "message": "Use the amended filing",
    "message_id": "msg-retry",
  }

  first, first_error = _run(handler(request))
  replay, replay_error = _run(handler(request))
  conflict, conflict_error = _run(handler({
    **request,
    "message": "Use a different filing",
  }))

  assert first_error is None
  assert replay_error is None
  assert first == replay == {
    "status": "queued",
    "task_id": entry.task_id,
    "message_id": "msg-retry",
  }
  assert entry.message_inbox.qsize() == 1
  assert conflict is None
  assert conflict_error == {
    "code": "message_id_conflict",
    "message": "message_id was already accepted with different content",
  }


def test_make_send_message_handler_preserves_resume_identity_and_content() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.RUNNING)
  restored = ParentMessage(
    message_id="msg-resumed",
    text="Use the amended filing",
    sent_at=1.0,
    task_id="bg-original",
    sent_seq=42,
  )
  entry.accepted_parent_messages[restored.message_id] = restored
  entry.delivered_messages.add(restored.message_id)
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)

  replay, replay_error = _run(handler({
    "to": entry.task_id,
    "message": restored.text,
    "message_id": restored.message_id,
  }))
  conflict, conflict_error = _run(handler({
    "to": entry.task_id,
    "message": "Use another filing",
    "message_id": restored.message_id,
  }))

  assert replay_error is None
  assert replay == {
    "status": "accepted",
    "task_id": entry.task_id,
    "message_id": restored.message_id,
  }
  assert conflict is None
  assert conflict_error == {
    "code": "message_id_conflict",
    "message": "message_id was already accepted with different content",
  }
  assert entry.message_inbox.empty()


@pytest.mark.parametrize(
  "message_id",
  [123, "", " padded ", "x" * 513, "🧪" * 129],
)
def test_make_send_message_handler_rejects_noncanonical_message_id(
  message_id: object,
) -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.RUNNING)
  runner = _DurableRegistryRunner(registry)
  handler = make_send_message_handler([runner], caller=_root_caller)

  result, error = _run(handler({
    "to": entry.task_id,
    "message": "Use the amended filing",
    "message_id": message_id,
  }))

  assert result is None
  assert error == {
    "code": "invalid_input",
    "message": "message_id must be bounded canonical non-empty text",
  }
  assert runner.events == []
  assert entry.message_inbox.empty()


def test_make_send_message_handler_does_not_update_delivered_messages_when_put_raises() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  entry.message_inbox = _FailingQueue()
  registry.transition(entry.task_id, TaskState.RUNNING)
  runner = _DurableRegistryRunner(registry)
  handler = make_send_message_handler([runner], caller=_root_caller)

  with pytest.raises(RuntimeError, match="queue closed"):
    _run(handler({"to": entry.task_id, "message": "Track me", "message_id": "msg-failed"}))

  assert len(runner.events) == 1
  assert runner.events[0]["message_id"] == "msg-failed"
  assert "msg-failed" not in entry.delivered_messages


@pytest.mark.parametrize(
  "state",
  [TaskState.RUNNING, TaskState.IDLE, TaskState.PARKED],
)
def test_make_send_message_handler_delivers_message_by_agent_name(
  state: TaskState,
) -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.RUNNING)
  registry.transition(entry.task_id, state)
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)

  result, error = _run(handler({"to": "writer", "message": "Focus on the risks"}))

  assert error is None
  assert result is not None
  assert result["status"] == "queued"
  assert result["task_id"] == entry.task_id
  assert result["message_id"]
  parent_message = entry.message_inbox.get_nowait()
  assert parent_message.text == "Focus on the risks"


def test_make_send_message_handler_returns_ambiguous_target_for_duplicate_names() -> None:
  registry = _root_registry()
  first = registry.register("background_agent", agent_name="writer")
  second = registry.register("background_agent", agent_name="writer")
  first.started_at = 1.0
  second.started_at = 2.0
  registry.transition(first.task_id, TaskState.RUNNING)
  registry.transition(second.task_id, TaskState.RUNNING)
  registry.park(second.task_id)
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)

  result, error = _run(handler({"to": "writer", "message": "Status?"}))

  assert result is None
  assert error == {
    "code": "ambiguous_target",
    "message": "Multiple live agents named 'writer': bg_0, bg_1. Use task_id instead.",
  }


def test_make_send_message_handler_returns_not_on_roster_for_unknown_target() -> None:
  handler = make_send_message_handler([_RegistryRunner(_root_registry())], caller=_root_caller)

  result, error = _run(handler({"to": "missing", "message": "Ping"}))

  assert result is None
  assert error is not None and error["code"] == "not_on_roster"


def test_make_send_message_handler_returns_already_completed_for_terminal_task() -> None:
  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.COMPLETED, result={"response": "done"})
  handler = make_send_message_handler([_RegistryRunner(registry)], caller=_root_caller)

  result, error = _run(handler({"to": entry.task_id, "message": "One more thing"}))

  assert result is None
  assert error == {"code": "already_completed", "message": f"Agent {entry.task_id} already finished"}


def test_make_send_message_handler_returns_error_when_runner_not_initialized() -> None:
  handler = make_send_message_handler([None], caller=_root_caller)

  result, error = _run(handler({"to": "bg_0", "message": "Ping"}))

  assert result is None
  assert error == {"code": "internal_error", "message": "Runner not initialized"}


def test_make_send_message_handler_returns_error_when_registry_not_configured() -> None:
  handler = make_send_message_handler([object()], caller=_root_caller)

  result, error = _run(handler({"to": "bg_0", "message": "Ping"}))

  assert result is None
  assert error == {"code": "not_available", "message": "Task registry not configured"}


@pytest.mark.parametrize(
  ("tool_input", "expected_message"),
  [
    ({}, "'to' is required"),
    ({"to": "", "message": "Ping"}, "'to' is required"),
    ({"to": 123, "message": "Ping"}, "'to' is required"),
    ({"to": "bg_0"}, "'message' is required"),
    ({"to": "bg_0", "message": ""}, "'message' is required"),
    ({"to": "bg_0", "message": 123}, "'message' is required"),
  ],
)
def test_make_send_message_handler_validates_required_fields(
  tool_input: dict[str, Any],
  expected_message: str,
) -> None:
  handler = make_send_message_handler([_RegistryRunner(_root_registry())], caller=_root_caller)

  result, error = _run(handler(tool_input))

  assert result is None
  assert error == {"code": "invalid_input", "message": expected_message}


def test_parent_message_dataclass_round_trips_through_queue() -> None:
  inbox: asyncio.Queue[ParentMessage] = asyncio.Queue()
  message = ParentMessage(message_id="msg-1", text="Check appendix", sent_at=123.0)

  _run(inbox.put(message))

  assert inbox.get_nowait() == message


def test_run_drains_message_inbox_and_injects_parent_messages_between_turns() -> None:
  async def _case() -> None:
    inbox: asyncio.Queue[ParentMessage] = asyncio.Queue()
    runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id="sess-send-message",
      capability_execution=stub_runner_capability_execution(
        provider=_StubProvider(),
        auth_config={"api_key": "k"},
        model="stub-model",
        effort="none",
      ),
      get_tool_definitions=lambda: [],
      message_inbox=inbox,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    seen_messages: list[list[dict[str, Any]]] = []

    async def _fake_stream_turn(**kwargs: Any):
      seen_messages.append(list(kwargs["current_messages"]))
      if len(seen_messages) == 1:
        await inbox.put(ParentMessage(message_id="msg-1", text="Focus on regressions", sent_at=1.0))
        await inbox.put(ParentMessage(message_id="msg-2", text="Skip polish", sent_at=2.0))
        return object(), StreamTurnResult(
          full_text="working",
          stop_reason="pause_turn",
          content_blocks=[{"type": "text", "text": "working"}],
        )
      return object(), StreamTurnResult(
        full_text="done",
        stop_reason="end_turn",
        content_blocks=[{"type": "text", "text": "done"}],
      )

    runner._stream_turn = _fake_stream_turn

    await runner.run(
      messages=[{"role": "user", "content": "Start"}],
      system_prompt="You are helpful.",
    )

    assert len(seen_messages) == 2
    assert seen_messages[1][-1] == {
      "role": "user",
      "content": (
        "Operator update for this task:\n"
        "- id=msg-1: Focus on regressions\n"
        "- id=msg-2: Skip polish"
      ),
      "origin": "runner",
    }
    assert seen_messages[1][1]["role"] == "assistant"
    assert inbox.empty()

  _run(_case())


def test_message_accepted_during_the_final_turn_is_delivered_before_finishing() -> None:
  async def _case() -> None:
    inbox: asyncio.Queue[ParentMessage] = asyncio.Queue()
    runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id="sess-send-message",
      capability_execution=stub_runner_capability_execution(
        provider=_StubProvider(),
        auth_config={"api_key": "k"},
        model="stub-model",
        effort="none",
      ),
      get_tool_definitions=lambda: [],
      message_inbox=inbox,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    seen_messages: list[list[dict[str, Any]]] = []

    async def _fake_stream_turn(**kwargs: Any):
      seen_messages.append(list(kwargs["current_messages"]))
      if len(seen_messages) == 1:
        # The parent's send is accepted while the model is producing what it
        # meant to be its final answer.
        await inbox.put(
          ParentMessage(message_id="msg-late", text="Tell your sibling", sent_at=1.0)
        )
        return object(), StreamTurnResult(
          full_text="first answer",
          stop_reason="end_turn",
          content_blocks=[{"type": "text", "text": "first answer"}],
        )
      return object(), StreamTurnResult(
        full_text="answer after the message",
        stop_reason="end_turn",
        content_blocks=[{"type": "text", "text": "answer after the message"}],
      )

    runner._stream_turn = _fake_stream_turn

    await runner.run(
      messages=[{"role": "user", "content": "Start"}],
      system_prompt="You are helpful.",
    )

    assert len(seen_messages) == 2
    # The model sees its own earlier answer, then the late message.
    assert [message["role"] for message in seen_messages[1]] == [
      "user",
      "assistant",
      "user",
    ]
    assert seen_messages[1][1]["content"] == [
      {"type": "text", "text": "first answer"},
    ]
    assert seen_messages[1][-1] == {
      "role": "user",
      "content": "Operator update for this task:\n- id=msg-late: Tell your sibling",
      "origin": "runner",
    }
    assert inbox.empty()

  _run(_case())


def test_send_message_durable_event_exists_when_queue_put_fails(tmp_path: Path) -> None:
  async def _case() -> None:
    log = AgentSessionLog(path=tmp_path / "sessions" / "send-message-crash-window.jsonl")
    registry = _root_registry()
    entry = registry.register("background_agent", agent_name="writer")
    entry.message_inbox = _FailingQueue()
    registry.transition(entry.task_id, TaskState.RUNNING)
    runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id="sess-send-message",
      capability_execution=stub_runner_capability_execution(
        provider=_StubProvider(),
        auth_config={"api_key": "k"},
        model="stub-model",
        effort="none",
      ),
      agent_session_log=log,
      task_registry=registry,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    runner._runner_id = "runner-test"
    handler = make_send_message_handler([runner], caller=_root_caller)

    with pytest.raises(RuntimeError, match="queue closed"):
      await handler({"to": entry.task_id, "message": "Persist before delivery", "message_id": "msg-crash"})

    assert entry.message_inbox.empty()
    assert "msg-crash" not in entry.delivered_messages
    entries, _ = await log.query(event_types={"parent_message_sent"}, order="asc")
    assert len(entries) == 1
    assert entries[0].event["message_id"] == "msg-crash"
    assert entries[0].event["message"] == "Persist before delivery"

  _run(_case())


def test_send_message_persists_event_and_child_sees_parent_message_envelope(tmp_path: Path) -> None:
  async def _case() -> None:
    log = AgentSessionLog(path=tmp_path / "sessions" / "send-message-to-child.jsonl")
    registry = _root_registry()
    entry = registry.register("background_agent", agent_name="writer")
    entry.metadata["sub_agent_id"] = "sub0:sess-send-message"
    registry.transition(entry.task_id, TaskState.RUNNING)
    parent_runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id="sess-send-message",
      capability_execution=stub_runner_capability_execution(
        provider=_StubProvider(),
        auth_config={"api_key": "k"},
        model="stub-model",
        effort="none",
      ),
      agent_session_log=log,
      task_registry=registry,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    parent_runner._runner_id = "runner-parent"
    handler = make_send_message_handler([parent_runner], caller=_root_caller)

    result, error = await handler({"to": entry.task_id, "message": "Focus on regressions", "message_id": "msg-live"})

    assert error is None
    assert result == {
      "status": "accepted",
      "task_id": entry.task_id,
      "message_id": "msg-live",
    }
    entries, _ = await log.query(event_types={"parent_message_sent"}, order="asc")
    assert len(entries) == 1
    assert entries[0].event["message_id"] == "msg-live"

    child_runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id="sess-child",
      capability_execution=stub_runner_capability_execution(
        provider=_StubProvider(),
        auth_config={"api_key": "k"},
        model="stub-model",
        effort="none",
      ),
      agent_session_log=log,
      get_tool_definitions=lambda: [],
      task_registry=TaskRegistry(owner=RegistryOwner(
        job_id=entry.task_id,
        tenant=lambda: _TENANT,
        inbox=entry.message_inbox,
        parent=registry,
      )),
      message_inbox=entry.message_inbox,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    child_runner._role = "sub_agent"
    child_runner._sub_agent_id = "sub0:sess-send-message"
    seen_messages: list[list[dict[str, Any]]] = []

    async def _fake_stream_turn(**kwargs: Any):
      seen_messages.append(list(kwargs["current_messages"]))
      if len(seen_messages) == 1:
        return object(), StreamTurnResult(
          full_text="working",
          stop_reason="pause_turn",
          content_blocks=[{"type": "text", "text": "working"}],
        )
      return object(), StreamTurnResult(
        full_text="done",
        stop_reason="end_turn",
        content_blocks=[{"type": "text", "text": "done"}],
      )

    child_runner._stream_turn = _fake_stream_turn
    await child_runner.run(messages=[{"role": "user", "content": "Start"}])

    assert seen_messages[0][-1] == {
      "role": "user",
      "content": (
        "Operator update for this task:\n"
        "- id=msg-live: Focus on regressions"
      ),
      "origin": "runner",
    }
    consumed_entries, _ = await log.query(
      event_types={"parent_message_consumed"},
      order="asc",
    )
    assert len(consumed_entries) == 1
    consumed = consumed_entries[0]
    assert consumed.event["type"] == "parent_message_consumed"
    assert consumed.event["task_id"] == entry.task_id
    assert consumed.event["message_id"] == "msg-live"
    assert consumed.event["parent_message_seq"] == entries[0].seq
    assert consumed.event["consumer_turn"] == 1
    assert consumed.event["runner_id"]
    assert consumed.event["role"] == "sub_agent"
    assert consumed.event["assistant_message_seq"] < consumed.seq
    assert consumed.event["assistant_message_seq"] > entries[0].seq
    assert "message" not in consumed.event

    await child_runner._materialize_parent_message_consumption_audits()
    replayed_entries, _ = await log.query(
      event_types={"parent_message_consumed"},
      order="asc",
    )
    assert len(replayed_entries) == 1

  _run(_case())


def test_a_new_sibling_does_not_validate_another_childs_consumption(tmp_path: Path) -> None:
  # Every child of one session writes under the same sub_agent_id namespace.
  # A child started after its sibling consumed a message must replay only its
  # own consumption facts, not refuse to start on the sibling's.
  async def _case() -> None:
    log = AgentSessionLog(path=tmp_path / "sessions" / "sibling-consumption.jsonl")
    registry = _root_registry()
    first = registry.register("background_agent", agent_name="writer")
    later = registry.register("background_agent", agent_name="writer")
    for entry in (first, later):
      entry.metadata["sub_agent_id"] = "sub0:sess-send-message"
      registry.transition(entry.task_id, TaskState.RUNNING)
    parent_runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id="sess-send-message",
      capability_execution=stub_runner_capability_execution(
        provider=_StubProvider(),
        auth_config={"api_key": "k"},
        model="stub-model",
        effort="none",
      ),
      agent_session_log=log,
      task_registry=registry,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    parent_runner._runner_id = "runner-parent"
    handler = make_send_message_handler([parent_runner], caller=_root_caller)
    _result, error = await handler(
      {"to": first.task_id, "message": "Tell your sibling", "message_id": "msg-first"}
    )
    assert error is None

    def _child(entry: Any, runner_id: str) -> AgentRunner:
      runner = AgentRunner(
        event_log=EventLog(),
        dispatcher=_make_dispatcher(),
        session_id="sess-child",
        capability_execution=stub_runner_capability_execution(
          provider=_StubProvider(),
          auth_config={"api_key": "k"},
          model="stub-model",
          effort="none",
        ),
        agent_session_log=log,
        get_tool_definitions=lambda: [],
        task_registry=TaskRegistry(owner=RegistryOwner(
          job_id=entry.task_id,
          tenant=lambda: _TENANT,
          inbox=entry.message_inbox,
          parent=registry,
        )),
        message_inbox=entry.message_inbox,
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      )
      runner._runner_id = runner_id
      runner._role = "sub_agent"
      runner._sub_agent_id = "sub0:sess-send-message"

      async def _fake_stream_turn(**_kwargs: Any):
        return object(), StreamTurnResult(
          full_text="done",
          stop_reason="end_turn",
          content_blocks=[{"type": "text", "text": "done"}],
        )

      runner._stream_turn = _fake_stream_turn
      return runner

    await _child(first, "runner-first").run(messages=[{"role": "user", "content": "Start"}])
    consumed_before, _ = await log.query(
      event_types={"parent_message_consumed"}, order="asc",
    )
    assert [e.event["task_id"] for e in consumed_before] == [first.task_id]

    later_runner = _child(later, "runner-later")
    await later_runner.run(messages=[{"role": "user", "content": "Start"}])

    consumed_after, _ = await log.query(
      event_types={"parent_message_consumed"}, order="asc",
    )
    assert [e.seq for e in consumed_after] == [e.seq for e in consumed_before]
    run_errors, _ = await log.query(event_types={"run_error"}, order="asc")
    assert run_errors == []

  _run(_case())


def test_root_message_consumption_preserves_exact_writer_lineage(tmp_path: Path) -> None:
  async def _case() -> None:
    log = AgentSessionLog(path=tmp_path / "sessions" / "send-message-to-root.jsonl")
    inbox: asyncio.Queue[ParentMessage] = asyncio.Queue()
    registry = _root_registry(inbox=inbox)
    runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id=_ROOT_JOB,
      capability_execution=stub_runner_capability_execution(
        provider=_StubProvider(),
        auth_config={"api_key": "k"},
        model="stub-model",
        effort="none",
      ),
      agent_session_log=log,
      task_registry=registry,
      get_tool_definitions=lambda: [],
      message_inbox=inbox,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    handler = make_send_message_handler(
      [runner],
      caller=_root_caller,
    )
    seen_messages: list[list[dict[str, Any]]] = []

    async def _fake_stream_turn(**kwargs: Any):
      seen_messages.append(list(kwargs["current_messages"]))
      if len(seen_messages) == 1:
        result, error = await handler({
          "to": _ROOT_JOB,
          "message": "Found a restatement in Q3",
          "message_id": "msg-root",
        })
        assert error is None
        assert result == {
          "status": "accepted",
          "task_id": _ROOT_JOB,
          "message_id": "msg-root",
        }
        return object(), StreamTurnResult(
          full_text="working",
          stop_reason="pause_turn",
          content_blocks=[{"type": "text", "text": "working"}],
        )
      return object(), StreamTurnResult(
        full_text="done",
        stop_reason="end_turn",
        content_blocks=[{"type": "text", "text": "done"}],
      )

    runner._stream_turn = _fake_stream_turn
    await runner.run(messages=[{"role": "user", "content": "Start"}])

    assert len(seen_messages) == 2
    assert "Found a restatement in Q3" in seen_messages[1][-1]["content"]
    assert inbox.empty()
    sent_entries, _ = await log.query(
      event_types={"parent_message_sent"}, order="asc",
    )
    assistant_entries, _ = await log.query(
      event_types={"assistant_message"}, order="asc",
    )
    consumed_entries, _ = await log.query(
      event_types={"parent_message_consumed"}, order="asc",
    )
    error_entries, _ = await log.query(
      event_types={"run_error", "error", "run_interrupted"}, order="asc",
    )
    assert registry.get(_ROOT_JOB) is None
    assert error_entries == []
    assert len(sent_entries) == len(consumed_entries) == 1
    assert len(assistant_entries) == 2
    sent = sent_entries[0]
    assistant = assistant_entries[1]
    consumed = consumed_entries[0]
    assert assistant.event["parent_message_consumptions"] == [{
      "task_id": _ROOT_JOB,
      "message_id": "msg-root",
      "parent_message_seq": sent.seq,
      "consumer_turn": 2,
    }]
    assert consumed.event["task_id"] == sent.event["task_id"] == _ROOT_JOB
    assert consumed.event["message_id"] == sent.event["message_id"] == "msg-root"
    assert consumed.event["parent_message_seq"] == sent.seq
    assert consumed.event["assistant_message_seq"] == assistant.seq
    assert consumed.event["consumer_turn"] == 2
    assert sent.seq < assistant.seq < consumed.seq
    assert (
      sent.event["runner_id"]
      == assistant.event["runner_id"]
      == consumed.event["runner_id"]
      == runner._runner_id
    )
    assert sent.event["role"] == assistant.event["role"] == consumed.event["role"] == "writer"
    assert all("sub_agent_id" not in entry.event for entry in (sent, assistant, consumed))
    assert "message" not in consumed.event

    await runner._materialize_parent_message_consumption_audits()
    replayed_entries, _ = await log.query(
      event_types={"parent_message_consumed"}, order="asc",
    )
    assert [(entry.seq, entry.event) for entry in replayed_entries] == [
      (consumed.seq, consumed.event),
    ]

  _run(_case())


@pytest.mark.parametrize(
  ("conflicting_field", "conflicting_value"),
  [("runner_id", "runner-other"), ("role", "sub_agent")],
)
def test_root_message_consumption_rejects_conflicting_writer_lineage(
  tmp_path: Path,
  conflicting_field: str,
  conflicting_value: str,
) -> None:
  async def _case() -> None:
    log = AgentSessionLog(path=tmp_path / "sessions" / "root-lineage-conflict.jsonl")
    inbox: asyncio.Queue[ParentMessage] = asyncio.Queue()
    registry = _root_registry(inbox=inbox)
    runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id=_ROOT_JOB,
      capability_execution=stub_runner_capability_execution(
        provider=_StubProvider(),
        auth_config={"api_key": "k"},
        model="stub-model",
        effort="none",
      ),
      agent_session_log=log,
      task_registry=registry,
      message_inbox=inbox,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    runner._runner_id = "runner-root"
    await runner._emit_attach_event()
    handler = make_send_message_handler(
      [runner],
      caller=_root_caller,
    )
    result, error = await handler({
      "to": _ROOT_JOB,
      "message": "Found a restatement in Q3",
      "message_id": "msg-root-conflict",
    })
    assert error is None
    assert result is not None and result["status"] == "accepted"
    accepted = inbox.get_nowait()
    assistant = await log.append({
      "type": "assistant_message",
      "runner_id": runner._runner_id,
      "role": runner._role,
      "parent_message_consumptions": [{
        "task_id": accepted.task_id,
        "message_id": accepted.message_id,
        "parent_message_seq": accepted.sent_seq,
        "consumer_turn": 2,
      }],
      conflicting_field: conflicting_value,
    })

    with pytest.raises(RuntimeError):
      await runner._materialize_parent_message_consumption_audits(
        assistant_message_seq=assistant.seq,
        expected_messages=[accepted],
      )
    consumed_entries, _ = await log.query(
      event_types={"parent_message_consumed"}, order="asc",
    )
    assert consumed_entries == []

  _run(_case())


def test_spawned_child_message_is_consumed_by_historical_root_writer(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  owner_session_host_policy: Any,
) -> None:
  from dataclasses import replace
  import json
  from uuid import uuid4
  from collections.abc import AsyncIterator

  from agent_gateway.admission import current_parent_context, root_context
  from agent_gateway.approval_route import bind_session_approval_route
  from hank_model_transport.providers import ModelProvider, StreamEvent
  from agent_gateway.session import GatewaySession
  from agent_gateway.skills import SkillLoader
  from agent_gateway.sub_agent import make_run_agent_handler, make_send_message_tool_def
  from agent_gateway.tool_dispatcher_helpers import LocalToolHandler
  from gateway_test_support.capability_execution_test_support import (
    stub_capability_execution_resolver,
  )

  owner_session_host_policy.get_local_tool_effect = {"send_message": "read"}.get
  skills_dir = tmp_path / "skills"
  skills_dir.mkdir()
  (skills_dir / "report-to-parent.md").write_text(
    """---
name: report-to-parent
execution_class: node.implement
version: '1.0'
agent_callable: true
agent_description: Report filing evidence to the parent.
mutation_mode: read_only
resumable: true
allowed_tools:
  - send_message
mcp_tools: {}
semantic_metadata:
  required_context: []
  tool_refs:
    - kind: local
      tool_id: send_message
  capability_requirements:
    - name: corpus.read/v1
      required: true
      binding_modes: [live_tool]
---
Send the filing evidence to the parent, then return a short conclusion.
""",
    encoding="utf-8",
  )
  loader = SkillLoader(skills_dir)
  operation = next(
    item.snapshot.operation.model_dump(mode="json")
    for item in loader.list_callable_operations()
    if item.snapshot.operation.name == "report-to-parent"
  )
  message_id = "msg-spawned-child-root"
  message_text = "Found a restatement in Q3"

  class SendingChildProvider(ModelProvider):
    name = "anthropic"

    def __init__(self) -> None:
      self.turn = 0
      self.recipient_job_id = _ROOT_JOB
      self.receipts: list[dict[str, Any]] = []

    def has_active_credential(self, config: dict[str, Any]) -> bool:
      return bool(config.get("api_key"))

    def create_client(
      self, config: dict[str, Any], *, timeout: float | None = None,
    ) -> object:
      return object()

    async def close_client(self, client: object, timeout: float = 2.0) -> None:
      pass

    def get_model_info(self, model: str) -> ModelInfo:
      return ModelInfo(id=model, provider=self.name, max_output_tokens=16_384)

    def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
      return kwargs

    async def stream(
      self, client: object, params: dict[str, Any],
    ) -> AsyncIterator[StreamEvent]:
      self.turn += 1
      assert "send_message" in {
        definition["name"] for definition in params["tools"]
      }
      if self.turn == 1:
        tool_input = {"to": self.recipient_job_id, "message": message_text}
        yield StreamEvent(
          type="tool_use_start",
          tool_id=message_id,
          tool_name="send_message",
        )
        yield StreamEvent(
          type="tool_use_end",
          tool_id=message_id,
          tool_name="send_message",
          tool_input=tool_input,
          raw_block={
            "type": "tool_use",
            "id": message_id,
            "name": "send_message",
            "input": tool_input,
          },
        )
        yield StreamEvent(type="message_end", stop_reason="tool_use")
        return
      for message in params["messages"]:
        content = message.get("content")
        if isinstance(content, list):
          for block in content:
            if (
              isinstance(block, dict)
              and block.get("type") == "tool_result"
              and block.get("tool_use_id") == message_id
            ):
              assert not block.get("is_error")
              self.receipts.append(json.loads(block["content"]))
      assert self.receipts == [{
        "status": "accepted",
        "task_id": self.recipient_job_id,
        "message_id": message_id,
      }]
      text = "Reported the restatement to the parent."
      yield StreamEvent(type="text_delta", text=text)
      yield StreamEvent(type="text_end", raw_block={"type": "text", "text": text})
      yield StreamEvent(type="message_end", stop_reason="end_turn")

  async def _case() -> None:
    log = AgentSessionLog(tmp_path / "sessions" / "spawned-child-root.jsonl")
    provider = SendingChildProvider()
    resolver = replace(
      stub_capability_execution_resolver(),
      adapter_resolver=lambda _adapter: provider,
    )
    execution = resolver.resolve("session.driver")
    parent_session = GatewaySession(
      session_id=_ROOT_JOB,
      api_key_hash="hash",
      created_at=1,
      expires_at=2,
      user_id="alice",
      owner_user_id="alice",
      role="owner",
      tenant_id=None,
      channel="cli",
      auth_config=dict(execution.auth_config),
    )
    bind_session_approval_route(parent_session, None, None)
    context = root_context(
      parent_session,
      withheld_tools=frozenset(),
      research_file_id=None,
      selection_provenance=default_root_provenance(resolver.selection_policy),
    )
    inbox: asyncio.Queue[ParentMessage] = asyncio.Queue()
    registry = _root_registry(inbox=inbox, tenant=context.tenant)
    assert registry.owner is not None
    provider.recipient_job_id = registry.owner.job_id

    def make_root_runner(
      journal: AgentSessionLog,
      root_registry: TaskRegistry,
      root_inbox: asyncio.Queue[ParentMessage],
    ) -> tuple[AgentRunner, dict[str, LocalToolHandler], ToolDispatcher]:
      runner_ref: list[Any] = []
      local_handlers: dict[str, LocalToolHandler] = {
        "send_message": make_send_message_handler(
          runner_ref,
          caller=lambda: current_parent_context(parent_session),
        ),
      }
      definitions = [make_send_message_tool_def()]
      event_log = EventLog()
      dispatcher = ToolDispatcher(
        capability_bind=execution.bind,
        mcp_client=_NullMcpClient(),
        local_tool_handlers=local_handlers,
        event_log=event_log,
        session_id=parent_session.session_id,
        role=parent_session.role,
        get_tool_definitions=lambda: definitions,
        run_context=run_context_for_test(profile_name="analyst", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
      )
      root_runner = AgentRunner(
        event_log=event_log,
        dispatcher=dispatcher,
        session_id=parent_session.session_id,
        gateway_session=parent_session,
        capability_execution=execution,
        agent_session_log=journal,
        task_registry=root_registry,
        get_tool_definitions=dispatcher.get_tool_definitions,
        message_inbox=root_inbox,
        workspace_dir=str(tmp_path),
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      )
      runner_ref.append(root_runner)
      return root_runner, local_handlers, dispatcher

    runner, _, root_dispatcher = make_root_runner(log, registry, inbox)
    child_runner_ref: list[AgentRunner] = []
    admitted_tasks: list[Any] = []
    spawn_sub_agent = runner.spawn_sub_agent

    async def record_spawn(task: str, **kwargs: Any):
      admitted_tasks.append(kwargs["admitted_task"])
      bind_job_runner = kwargs["bind_job_runner"]

      def record_child(child: AgentRunner) -> None:
        child_runner_ref.append(child)
        bind_job_runner(child)

      kwargs["bind_job_runner"] = record_child
      return await spawn_sub_agent(task, **kwargs)

    monkeypatch.setattr(runner, "spawn_sub_agent", record_spawn)
    # This host-composed operation binds its public producer to the actual child.
    # The default copied root handler rebinds caller scope, but retains its writer.
    operation_local_handlers: dict[str, LocalToolHandler] = {
      "send_message": make_send_message_handler(
        child_runner_ref,
        caller=lambda: current_parent_context(parent_session),
      ),
    }
    spawn_handler = make_run_agent_handler(
      [runner],
      tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
      parent_session=parent_session,
      skill_loader=loader,
      mcp_client=_NullMcpClient(),
      local_tool_handlers=operation_local_handlers,
      capability_execution_resolver=resolver,
      declared_local_tool_definitions=lambda requested: [
        definition for definition in root_dispatcher.get_tool_definitions()
        if definition["name"] in requested
      ],
    )
    seen_messages: list[list[dict[str, Any]]] = []

    async def root_stream_turn(**kwargs: Any):
      seen_messages.append(list(kwargs["current_messages"]))
      if len(seen_messages) == 1:
        result, error = await spawn_handler({
          "operation": operation,
          "objective": "Report the Q3 restatement to the parent.",
          "background": False,
        })
        assert error is None
        assert result is not None
        return object(), StreamTurnResult(
          full_text="Waiting for the filing report.",
          stop_reason="pause_turn",
          content_blocks=[{"type": "text", "text": "Waiting for the filing report."}],
        )
      return object(), StreamTurnResult(
        full_text="The child reported the Q3 restatement.",
        stop_reason="end_turn",
        content_blocks=[{"type": "text", "text": "The child reported the Q3 restatement."}],
      )

    runner._stream_turn = root_stream_turn
    await runner.run(messages=[{"role": "user", "content": "Review the filing."}])
    assert len(child_runner_ref) == len(admitted_tasks) == 1
    child = child_runner_ref[0]
    assert child._task_registry.owner is not None
    child_job_id = child._task_registry.owner.job_id
    assert child_job_id == admitted_tasks[0].attempt.physical_task_id
    assert child_job_id != _ROOT_JOB
    assert provider.turn == 2
    assert len(seen_messages) == 2
    assert message_text in seen_messages[1][-1]["content"]
    assert inbox.empty()
    assert registry.get(_ROOT_JOB) is None
    sent_entries, _ = await log.query(event_types={"parent_message_sent"}, order="asc")
    consumed_entries, _ = await log.query(event_types={"parent_message_consumed"}, order="asc")
    assistant_entries, _ = await log.query(event_types={"assistant_message"}, order="asc")
    root_assistants = [
      entry for entry in assistant_entries
      if entry.event.get("runner_id") == runner._runner_id
    ]
    error_entries, _ = await log.query(
      event_types={"run_error", "error", "run_interrupted"}, order="asc",
    )
    assert error_entries == []
    assert len(sent_entries) == len(consumed_entries) == 1
    assert len(root_assistants) == 2
    sent = sent_entries[0]
    assistant = root_assistants[1]
    consumed = consumed_entries[0]
    assert sent.event["task_id"] == consumed.event["task_id"] == _ROOT_JOB
    assert sent.event["sender"]["job_id"] == child_job_id
    assert sent.event["runner_id"] == child._runner_id != runner._runner_id
    assert sent.event["role"] == "sub_agent"
    assert sent.event["sub_agent_id"] == child._sub_agent_id
    assert sent.event["evidence"] is True
    assert assistant.event["parent_message_consumptions"] == [{
      "task_id": _ROOT_JOB,
      "message_id": message_id,
      "parent_message_seq": sent.seq,
      "consumer_turn": 2,
    }]
    assert consumed.event["message_id"] == sent.event["message_id"] == message_id
    assert consumed.event["parent_message_seq"] == sent.seq
    assert consumed.event["assistant_message_seq"] == assistant.seq
    assert consumed.event["consumer_turn"] == 2
    assert sent.seq < assistant.seq < consumed.seq
    assert assistant.event["runner_id"] == consumed.event["runner_id"] == runner._runner_id
    assert assistant.event["role"] == consumed.event["role"] == "writer"
    assert all("sub_agent_id" not in entry.event for entry in (assistant, consumed))
    assert "message" not in consumed.event
    attaches, _ = await log.query(event_types={"attach"}, order="asc")
    assert any(
      entry.seq < sent.seq
      and entry.event["runner_id"] == sent.event["runner_id"]
      and entry.event["role"] == "sub_agent"
      and entry.event["sub_agent_id"] == child._sub_agent_id
      for entry in attaches
    )
    assert any(
      entry.seq < assistant.seq
      and entry.event["runner_id"] == assistant.event["runner_id"]
      and entry.event["role"] == "writer"
      and "sub_agent_id" not in entry.event
      for entry in attaches
    )

    replay_inbox: asyncio.Queue[ParentMessage] = asyncio.Queue()
    replay, _, _ = make_root_runner(
      log,
      _root_registry(inbox=replay_inbox, tenant=context.tenant),
      replay_inbox,
    )
    replay._runner_id = f"runner_{uuid4().hex}"
    assert replay._runner_id != runner._runner_id
    await replay._emit_attach_event()
    await replay._materialize_parent_message_consumption_audits()
    await replay._materialize_parent_message_consumption_audits()
    replayed, _ = await log.query(event_types={"parent_message_consumed"}, order="asc")
    assert [(entry.seq, entry.event) for entry in replayed] == [
      (consumed.seq, consumed.event),
    ]

    # Corrupt both consumer facts consistently: a later real attach still cannot
    # authorize an earlier assistant, even when its audit writer agrees.
    conflicting_log = AgentSessionLog(tmp_path / "sessions" / "conflicting-root-writer.jsonl")
    journal_entries, _ = await log.query(order="asc")
    for entry in journal_entries:
      event = dict(entry.event)
      if entry.seq in (assistant.seq, consumed.seq):
        event["runner_id"] = replay._runner_id
      copied = await conflicting_log.append(event)
      assert copied.seq == entry.seq
    conflicting, _, _ = make_root_runner(
      conflicting_log,
      _root_registry(tenant=context.tenant),
      asyncio.Queue(),
    )
    with pytest.raises(RuntimeError):
      await conflicting._materialize_parent_message_consumption_audits()
    conflicting_consumed, _ = await conflicting_log.query(
      event_types={"parent_message_consumed"}, order="asc",
    )
    assert [(entry.seq, entry.event) for entry in conflicting_consumed] == [
      (consumed.seq, {**consumed.event, "runner_id": replay._runner_id}),
    ]

  _run(_case())


_CITED = "sha256:" + "a" * 64


def _running_child(registry: TaskRegistry, name: str) -> Any:
  entry = registry.register("background_agent", agent_name=name)
  registry.transition(entry.task_id, TaskState.RUNNING)
  return entry


def _child_handler(registry: TaskRegistry, job_id: str, **context: Any):
  return make_send_message_handler(
    [_RegistryRunner(registry)],
    caller=lambda: _job_context(job_id, **context),
  )


def test_sibling_message_is_delivered_as_the_senders_evidence() -> None:
  registry = _root_registry()
  sender = _running_child(registry, "reader")
  recipient = _running_child(registry, "writer")

  result, error = _run(_child_handler(registry, sender.task_id)({
    "to": recipient.task_id,
    "message": "Revenue mix is 93/7 in FY2026",
  }))

  assert error is None
  assert result is not None and result["task_id"] == recipient.task_id
  delivered = recipient.message_inbox.get_nowait()
  assert delivered.sender_job_id == sender.task_id
  assert delivered.evidence is True
  assert sender.message_inbox.empty()


def test_parent_send_to_its_child_is_a_steer_not_evidence() -> None:
  registry = _root_registry()
  child = _running_child(registry, "writer")

  _, error = _run(make_send_message_handler(
    [_RegistryRunner(registry)],
    caller=_root_caller,
  )({"to": child.task_id, "message": "Stop after section 2"}))

  assert error is None
  assert child.message_inbox.get_nowait().evidence is False


def test_child_message_reaches_the_root_jobs_inbox() -> None:
  inbox: asyncio.Queue[ParentMessage] = asyncio.Queue(maxsize=64)
  registry = _root_registry(inbox=inbox)
  child = _running_child(registry, "writer")

  result, error = _run(_child_handler(registry, child.task_id)({
    "to": _ROOT_JOB,
    "message": "Found a restatement in Q3",
  }))

  assert error is None
  assert result is not None and result["task_id"] == _ROOT_JOB
  delivered = inbox.get_nowait()
  assert (delivered.sender_job_id, delivered.evidence) == (child.task_id, True)


def test_root_mailbox_full_is_reported_without_dropping() -> None:
  inbox: asyncio.Queue[ParentMessage] = asyncio.Queue(maxsize=1)
  registry = _root_registry(inbox=inbox)
  child = _running_child(registry, "writer")
  handler = _child_handler(registry, child.task_id)

  _run(handler({"to": _ROOT_JOB, "message": "first"}))
  result, error = _run(handler({"to": _ROOT_JOB, "message": "second"}))

  assert result is None and error is not None
  assert error["code"] == "mailbox_full"
  assert inbox.get_nowait().text == "first"


def test_linked_child_registry_puts_grandchildren_on_the_tree_roster() -> None:
  root = _root_registry()
  lead = _running_child(root, "lead")
  worker_sibling = _running_child(root, "other")
  lead_registry = TaskRegistry(
    id_prefix="lead",
    owner=RegistryOwner(
      job_id=lead.task_id,
      tenant=lambda: _TENANT,
      inbox=lead.message_inbox,
      parent=root,
    ),
  )
  worker = _running_child(lead_registry, "worker")

  # The worker reaches its parent's sibling through the linked registries.
  _, error = _run(_child_handler(lead_registry, worker.task_id)({
    "to": worker_sibling.task_id,
    "message": "question",
  }))
  assert error is None
  assert worker_sibling.message_inbox.get_nowait().sender_job_id == worker.task_id
  # The root addresses the grandchild without sharing a task dict.
  _, error = _run(make_send_message_handler(
    [_RegistryRunner(root)],
    caller=_root_caller,
  )({"to": worker.task_id, "message": "go on"}))
  assert error is None
  assert worker.task_id not in {entry.task_id for entry in root.list_tasks()}
  assert worker.message_inbox.get_nowait().evidence is True


def test_job_in_another_tree_is_not_on_roster() -> None:
  mine = _root_registry()
  sender = _running_child(mine, "reader")
  other = TaskRegistry(
    id_prefix="other",
    owner=RegistryOwner(job_id="sess-other", tenant=lambda: _TENANT),
  )
  stranger = _running_child(other, "writer")

  result, error = _run(_child_handler(mine, sender.task_id)({
    "to": stranger.task_id,
    "message": "hello",
  }))

  assert result is None and error is not None
  assert error["code"] == "not_on_roster"
  assert stranger.message_inbox.empty()


def test_sender_of_another_tenant_is_refused_by_admission() -> None:
  registry = _root_registry()
  recipient = _running_child(registry, "writer")
  intruder = AdmittedTenant(tenant_id=None, storage_id="mallory", role="owner")

  result, error = _run(_child_handler(registry, "bg_x", tenant=intruder)({
    "to": recipient.task_id,
    "message": "hello",
  }))

  assert result is None and error is not None
  assert error["code"] == "tenant_mismatch"
  assert recipient.message_inbox.empty()


def test_sender_cannot_cite_a_handle_it_does_not_hold() -> None:
  registry = _root_registry()
  sender = _running_child(registry, "reader")
  recipient = _running_child(registry, "writer")

  result, error = _run(_child_handler(registry, sender.task_id)({
    "to": recipient.task_id,
    "message": "see this",
    "handle_refs": [_CITED],
  }))

  assert result is None and error is not None
  assert error["code"] == "handle_not_granted"
  assert recipient.message_inbox.empty()


def test_a_cited_handle_is_delivered_but_grants_the_recipient_nothing() -> None:
  from agent_gateway.admission import HandleOwners, HandleRequest, Refusal, admit

  registry = _root_registry()
  sender = _running_child(registry, "reader")
  recipient = _running_child(registry, "writer")

  _, error = _run(_child_handler(
    registry,
    sender.task_id,
    handle_grants=frozenset({_CITED}),
  )({
    "to": recipient.task_id,
    "message": "the DCF is here",
    "handle_refs": [_CITED],
  }))
  assert error is None
  delivered = recipient.message_inbox.get_nowait()
  assert delivered.handle_refs == (_CITED,)

  read = admit(
    HandleRequest(handle=_CITED, reader_job_id=recipient.task_id),
    _job_context(recipient.task_id),
    owners=HandleOwners(outputs=frozenset()),
  )
  assert isinstance(read, Refusal)
  assert read.reason == "handle_not_granted"


def test_evidence_messages_render_with_sender_provenance() -> None:
  from agent_gateway.task_registry import format_parent_messages_for_model

  rendered = format_parent_messages_for_model([
    ParentMessage(message_id="m1", text="Stop early", sent_at=1.0),
    ParentMessage(
      message_id="m2",
      text="Margin is 31%",
      sent_at=2.0,
      sender_job_id="bg_1",
      handle_refs=(_CITED,),
      evidence=True,
    ),
  ])

  assert "Operator update for this task:\n- id=m1: Stop early" in rendered
  assert f"- id=m2 from=bg_1 handles={_CITED}: Margin is 31%" in rendered


def test_send_message_handles_long_messages_via_inline_extension_spill_and_compaction(
  tmp_path: Path,
) -> None:
  from agent_gateway.sub_agent_messages import (
    PARENT_MESSAGE_MAX_CHARS,
    PARENT_MESSAGE_SPILL_THRESHOLD_CHARS,
    enqueue_parent_message,
  )

  registry = _root_registry()
  entry = registry.register("background_agent", agent_name="writer")
  registry.transition(entry.task_id, TaskState.RUNNING)
  runner = _RegistryRunner(registry)

  # 1. >12,000 chars without spill target succeeds inline up to 64,000 chars.
  medium_body = "A" * (PARENT_MESSAGE_SPILL_THRESHOLD_CHARS + 5_000)
  res1, err1 = _run(
    enqueue_parent_message(runner, task_id=entry.task_id, message=medium_body, message_id="msg-med")
  )
  assert err1 is None
  assert res1 is not None and res1["status"] == "queued"
  delivered1 = entry.message_inbox.get_nowait()
  assert delivered1.text == medium_body

  # 2. >12,000 chars with spill_dir spills full body and delivers compact head+tail notice.
  res2, err2 = _run(
    enqueue_parent_message(
      runner,
      task_id=entry.task_id,
      message=medium_body,
      message_id="msg-spilled",
      spill_dir=tmp_path,
    )
  )
  assert err2 is None
  assert res2 is not None and res2.get("spilled") is True and "spill_path" in res2
  assert Path(res2["spill_path"]).read_text(encoding="utf-8") == medium_body
  delivered2 = entry.message_inbox.get_nowait()
  assert "[parent message spilled:" in delivered2.text
  assert len(delivered2.text) <= PARENT_MESSAGE_SPILL_THRESHOLD_CHARS

  # 3. >64,000 chars without spill target compacts head+tail with explicit notice instead of failing.
  huge_body = "HEAD-" + ("X" * (PARENT_MESSAGE_MAX_CHARS + 10_000)) + "-TAIL"
  res3, err3 = _run(
    enqueue_parent_message(runner, task_id=entry.task_id, message=huge_body, message_id="msg-huge")
  )
  assert err3 is None
  assert res3 is not None and res3.get("compacted") is True
  delivered3 = entry.message_inbox.get_nowait()
  assert delivered3.text.startswith("HEAD-")
  assert delivered3.text.endswith("-TAIL")
  assert "[parent message compacted:" in delivered3.text
  assert len(delivered3.text) <= PARENT_MESSAGE_MAX_CHARS
