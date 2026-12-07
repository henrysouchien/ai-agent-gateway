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

from gateway_test_support.host_policy import owner_session_host_policy

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import (
  AgentRunner,
  COORDINATOR_DEFAULT_PREAMBLE,
  CoordinatorConfig,
  EventLog,
  ToolDispatcher,
  make_run_agent_handler,
)
from hank_model_transport.providers import (
  ModelInfo,
  ModelProvider,
)
from model_authority.bind import CapabilityBind
from model_authority.binding import CapabilityId, ModelSelectionIntent
from model_authority.selection import SelectionSnapshot
from hank_model_transport.capability_execution import (
  BoundCapabilityExecution,
  CapabilityExecutionResolver,
  ExecutionLane,
)
from agent_gateway.containment_settings import ContainmentSettings
from agent_gateway.mcp_client import McpClientManager
from model_authority.current import INITIAL_MODEL_REGISTRY
from hank_model_transport.providers import AnthropicProvider, StreamEvent
from gateway_test_support.capability_execution_test_support import (
  stub_capability_execution_resolver,
  stub_runner_capability_execution,
)
from gateway_test_support.child_task_result import succeeded_child_task_result
from gateway_test_support.tool_catalog_test_support import OWNER_GATEWAY_SESSION


def _run(coro):
  return asyncio.run(coro)


class _NullMcpClient(McpClientManager):
  def __init__(self) -> None:
    super().__init__(config_path=None)


class _PromptCaptureProvider(ModelProvider):
  name = "capture"

  def __init__(self, name: str = "capture") -> None:
    self.name = name
    self.system_prompts: list[str | list[tuple[str, bool]] | None] = []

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
    _ = model, messages, tools, max_tokens, kwargs
    self.system_prompts.append(system_prompt)
    return {}

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = client, params
    yield StreamEvent(type="message_start", input_tokens=1)
    yield StreamEvent(type="text_delta", text="ok")
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "ok"})
    yield StreamEvent(type="usage_update", output_tokens=1)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


class _StubRunner:
  _spill_dir_provider = None
  _containment = ContainmentSettings()
  capability_execution: BoundCapabilityExecution

  def __init__(self) -> None:
    self._full_session_id = "session-coordinator"
    self.calls: list[dict[str, Any]] = []
    # sub_agent reads the child's scope from the parent's declared run_context.
    self._dispatcher = SimpleNamespace(
      run_context=run_context_for_test(profile_name="analyst",
        registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
      ),
    )

  async def spawn_sub_agent(self, task: str, **kwargs: Any):
    self.calls.append({"task": task, **kwargs})
    return succeeded_child_task_result(kwargs), None

  def _get_tool_definitions(self) -> list[dict[str, str]]:
    return [
      {"name": "file_glob"},
      {"name": "file_read"},
      {"name": "memory_read"},
      {"name": "web_search"},
    ]


class _CapabilityResolver(CapabilityExecutionResolver):
  calls: list[dict[str, object]]

  def __init__(self) -> None:
    object.__setattr__(self, "registry", INITIAL_MODEL_REGISTRY)
    object.__setattr__(self, "calls", [])

  def select_bind(
    self,
    capability_id: CapabilityId,
    *,
    explicit_intent: ModelSelectionIntent | None = None,
    saved_preference: ModelSelectionIntent | None = None,
    parent_bind: CapabilityBind | None = None,
    role: str | None = None,
    effort: str | None = None,
    selection_snapshot: SelectionSnapshot | None = None,
  ) -> CapabilityBind:
    self.calls.append({
      "capability_id": capability_id,
      "explicit_intent": explicit_intent,
      "saved_preference": saved_preference,
      "parent_bind": parent_bind,
    })
    entry = INITIAL_MODEL_REGISTRY.require("anthropic.claude-opus-5")
    bind = CapabilityBind(
      schema_version="1.0",
      capability_id=capability_id,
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
      registry_revision="test.1",
      policy_revision="test.1",
      selection_source="internal_policy",
    )
    return bind

  def materialize_bind(
    self, bind: CapabilityBind, *, lane: ExecutionLane | None = None,
  ) -> BoundCapabilityExecution:
    entry = INITIAL_MODEL_REGISTRY.require(bind.model_key)
    return BoundCapabilityExecution(
      bind=bind,
      registry=INITIAL_MODEL_REGISTRY,
      adapter=AnthropicProvider(),
      auth_config={"provider": entry.provider, "api_key": "coordinator-test-key"},
    )


async def _dummy_tool(_tool_input, **_kwargs):
  return {"ok": True}, None


def _make_dispatcher(event_log: EventLog | None = None) -> ToolDispatcher:
  return ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    event_log=event_log or EventLog(),
    session_id="sess-coordinator",
    run_context=run_context_for_test(profile_name="analyst", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )


@pytest.fixture
def worker_tool_policy(owner_session_host_policy):
  owner_session_host_policy.get_local_tool_effect = lambda name: (
    "read" if name in {"file_glob", "file_read", "memory_read", "web_search"} else None
  )


def test_coordinator_config_defaults() -> None:
  config = CoordinatorConfig()

  assert config.enabled is False
  assert config.auto_notify is True
  assert config.max_workers == 3
  assert "do not poll running workers" in COORDINATOR_DEFAULT_PREAMBLE
  assert "automatic completion notifications" in COORDINATOR_DEFAULT_PREAMBLE


def test_coordinator_preamble_injected_into_string_system_prompt() -> None:
  provider = _PromptCaptureProvider()
  runner = AgentRunner(
    event_log=EventLog(),
    dispatcher=_make_dispatcher(),
    session_id="sess-coordinator",
    capability_execution=stub_runner_capability_execution(
      provider=provider,
      model="stub-model",
      effort="none",
    ),
    coordinator=CoordinatorConfig(enabled=True),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  _run(runner.run(messages=[{"role": "user", "content": "hello"}], system_prompt="Base prompt"))

  assert provider.system_prompts == [f"{COORDINATOR_DEFAULT_PREAMBLE}\n\nBase prompt"]


def test_coordinator_custom_preamble_overrides_default_for_prompt_blocks() -> None:
  provider = _PromptCaptureProvider()
  runner = AgentRunner(
    event_log=EventLog(),
    dispatcher=_make_dispatcher(),
    session_id="sess-coordinator",
    capability_execution=stub_runner_capability_execution(
      provider=provider,
      model="stub-model",
      effort="none",
    ),
    coordinator=CoordinatorConfig(enabled=True, preamble="Custom coordinator preamble"),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  _run(
    runner.run(
      messages=[{"role": "user", "content": "hello"}],
      system_prompt=[("Base prompt", True)],
    )
  )

  assert provider.system_prompts == [[
    ("Custom coordinator preamble", False),
    ("Base prompt", True),
  ]]


def test_coordinator_disabled_does_not_inject_preamble() -> None:
  provider = _PromptCaptureProvider()
  runner = AgentRunner(
    event_log=EventLog(),
    dispatcher=_make_dispatcher(),
    session_id="sess-coordinator",
    capability_execution=stub_runner_capability_execution(
      provider=provider,
      model="stub-model",
      effort="none",
    ),
    coordinator=CoordinatorConfig(enabled=False, preamble="Should not appear"),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  _run(runner.run(messages=[{"role": "user", "content": "hello"}], system_prompt="Base prompt"))

  assert provider.system_prompts == ["Base prompt"]


@pytest.mark.usefixtures("worker_tool_policy")
def test_make_run_agent_handler_subtracts_only_parent_exclusions() -> None:
  runner = _StubRunner()
  resolver = stub_capability_execution_resolver(
    default_provider="anthropic", default_model="claude-opus-5",
  )
  runner.capability_execution = resolver.resolve("session.driver")
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    parent_session=OWNER_GATEWAY_SESSION,
    skill_loader=None,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={
      "file_read": _dummy_tool,
      "memory_read": _dummy_tool,
      "file_glob": _dummy_tool,
      "web_search": _dummy_tool,
    },
    excluded_tools={"memory_read"},
    capability_execution_resolver=resolver,
  )

  result, error = _run(handler({"objective": "Collect", "background": False}))

  assert error is None
  assert result == succeeded_child_task_result(runner.calls[0])
  excluded = runner.calls[0]["excluded_tools"]
  assert "memory_read" in excluded
  assert "file_glob" not in excluded
  assert "run_agent" not in excluded
  worker_tools = runner.calls[0]["dispatcher"]._local
  assert set(worker_tools) == {"file_glob", "file_read", "web_search"}
  assert worker_tools["file_read"] is _dummy_tool
  assert "report_door" not in runner.calls[0]


def test_coordinator_max_workers_overrides_max_background_tasks() -> None:
  provider = _PromptCaptureProvider()
  runner = AgentRunner(
    event_log=EventLog(),
    dispatcher=_make_dispatcher(),
    session_id="sess-coordinator",
    capability_execution=stub_runner_capability_execution(
      provider=provider,
      model="stub-model",
      effort="none",
    ),
    containment=ContainmentSettings(max_concurrent_children=1),
    coordinator=CoordinatorConfig(enabled=True, max_workers=5),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  assert runner._max_background_tasks == 5
  assert runner._task_registry._max_inflight == 5


@pytest.mark.usefixtures("worker_tool_policy")
def test_make_run_agent_handler_uses_authenticated_worker_bind() -> None:
  runner = _StubRunner()
  resolver = stub_capability_execution_resolver(
    default_provider="anthropic", default_model="claude-opus-5",
  )
  runner.capability_execution = resolver.resolve("session.driver")
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    parent_session=OWNER_GATEWAY_SESSION,
    skill_loader=None,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={"file_read": _dummy_tool, "web_search": _dummy_tool},
    capability_execution_resolver=resolver,
  )

  result, error = _run(handler({"objective": "Collect", "background": False}))

  assert error is None
  assert result == succeeded_child_task_result(runner.calls[0])
  assert runner.calls[0]["capability_execution"].bind.provider == "anthropic"
  assert runner.calls[0]["capability_execution"].bind.upstream_model == "claude-opus-5"


def test_make_run_agent_handler_rejects_provider_selection_input() -> None:
  runner = _StubRunner()
  resolver = _CapabilityResolver()
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    skill_loader=None,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    capability_execution_resolver=resolver,
  )

  result, error = _run(handler({"objective": "Collect", "provider": "openai"}))

  assert result is None
  assert error is not None
  assert error["code"] == "invalid_input"
  assert error["message"] == "unknown run_agent input fields: provider"
  assert resolver.calls == []
  assert runner.calls == []


def test_make_run_agent_handler_rejects_model_selection_input() -> None:
  runner = _StubRunner()
  resolver = _CapabilityResolver()
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    skill_loader=None,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    capability_execution_resolver=resolver,
  )

  result, error = _run(handler({"objective": "Collect", "model": "gpt-4o-mini"}))

  assert result is None
  assert error is not None
  assert error["code"] == "invalid_input"
  assert error["message"] == "unknown run_agent input fields: model"
  assert resolver.calls == []
  assert runner.calls == []
