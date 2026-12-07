from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from functools import partial
from agent.autonomous.launch_admission import answer_tool_question
from api.product_tool_registration import product_tool_registration_composition
# ruff: noqa: E402

from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
import asyncio
from dataclasses import replace
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import (
  AgentRunner,
  EventLog,
  SkillLoader,
  ToolDispatcher,
  make_run_agent_handler,
  parse_skill_file,
)
from hank_model_transport.providers import (
  ModelInfo,
  ModelProvider,
)
from model_authority.binding import CapabilityResolutionError
from model_authority.current import INITIAL_MODEL_REGISTRY
from hank_model_transport.capability_execution import (
  BoundCapabilityExecution,
  CapabilityExecutionResolver,
)
from agent_gateway.mcp_client import McpClientManager
from hank_model_transport.providers import CodexProvider, OpenAIProvider, StreamEvent, XAIProvider
from gateway_test_support.capability_execution_test_support import (
  stub_bound_capability_execution,
  stub_capability_execution_resolver,
)
from gateway_test_support.tool_catalog_test_support import OWNER_GATEWAY_SESSION


def _run(coro):
  return asyncio.run(coro)


class _NullMcpClient:
  def is_mcp_tool(self, _name: str) -> bool:
    return False

  async def call_tool(self, name: str, _tool_input: dict[str, Any]):
    return None, {"code": "unknown_tool", "message": f"Unknown tool: {name}"}

  def get_tool_definitions(self) -> list[dict[str, Any]]:
    return []


class _RecordingProvider(ModelProvider):
  def __init__(self, name: str) -> None:
    self.name = name
    self.created_configs: list[dict[str, Any]] = []
    self.request_tools: list[list[dict[str, Any]]] = []

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return bool(config.get("api_key"))

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = timeout
    self.created_configs.append(dict(config))
    return object()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = client, timeout

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(
      id=model,
      provider=self.name,
      supports_thinking=True,
      input_cost_per_mtok=0.0,
      output_cost_per_mtok=0.0,
      cache_read_cost_per_mtok=0.0,
      cache_write_cost_per_mtok=0.0,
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
    _ = model, messages, system_prompt, max_tokens, kwargs
    self.request_tools.append(list(tools))
    return {}

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = client, params
    text = f"{self.name} response"
    yield StreamEvent(type="message_start", input_tokens=1)
    yield StreamEvent(type="text_delta", text=text)
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": text})
    yield StreamEvent(type="usage_update", output_tokens=1)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


def _execution(
  provider: _RecordingProvider,
  model: str,
  *,
  capability_id: str = "node.implement",
) -> BoundCapabilityExecution:
  return stub_bound_capability_execution(
    provider=provider,
    model=model,
    effort="high",
    capability_id=capability_id,
    credential_principal="user",
    auth_config={
      "api_key": f"{provider.name}-key",
      "max_tokens": 16_000,
    },
  )


class _StubRunner:
  def __init__(self) -> None:
    self._full_session_id = "session-cross-provider"
    self._agent_session_log = object()
    self._dispatcher = _make_dispatcher()
    self.calls: list[dict[str, Any]] = []
    self.durable_events: list[dict[str, Any]] = []

  async def _append_durable_event(
    self,
    event: dict[str, Any],
  ) -> object:
    self.durable_events.append(dict(event))
    return object()

  async def _confirm_durable_skill_event(
    self,
    event: dict[str, Any],
  ) -> dict[str, Any] | None:
    return next(
      (
        dict(durable_event)
        for durable_event in self.durable_events
        if durable_event == event
      ),
      None,
    )

  async def spawn_sub_agent(self, task: str, **kwargs: Any):
    self.calls.append({"task": task, **kwargs})
    return {"response": "ok"}, None


def _make_dispatcher(
  event_log: EventLog | None = None,
  *,
  get_tool_definitions: Any | None = None,
) -> ToolDispatcher:
  return ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=McpClientManager(config_path=None),
    local_tool_handlers={},
    event_log=event_log or EventLog(),
    session_id="sess-parent",
    get_tool_definitions=get_tool_definitions,
    run_context=run_context_for_test(profile_name="analyst", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )


def _make_runner(provider: _RecordingProvider) -> AgentRunner:
  return AgentRunner(
    event_log=EventLog(),
    dispatcher=_make_dispatcher(),
    session_id="sess-parent",
    capability_execution=_execution(
      provider,
      "claude-sonnet-4-6",
      capability_id="session.driver",
    ),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )


def _write_skill(skills_dir: Path, name: str, body: str) -> None:
  skills_dir.mkdir(parents=True, exist_ok=True)
  (skills_dir / f"{name}.md").write_text(body, encoding="utf-8")




def test_bound_execution_rejects_provider_family_mismatch() -> None:
  execution = _execution(_RecordingProvider("openai"), "gpt-4o-mini")
  with pytest.raises(CapabilityResolutionError, match="does not match"):
    BoundCapabilityExecution(
      bind=execution.bind,
      registry=execution.registry,
      adapter=_RecordingProvider("anthropic"),
      auth_config=execution.auth_config,
    )


def test_run_agent_rejects_raw_provider_and_model_selection_before_spawn() -> None:
  runner = _StubRunner()
  resolver = stub_capability_execution_resolver()
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    parent_session=OWNER_GATEWAY_SESSION,
    skill_loader=None,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    capability_execution_resolver=resolver,
  )

  with patch.object(
    CapabilityExecutionResolver,
    "resolve",
    autospec=True,
    side_effect=CapabilityExecutionResolver.resolve,
  ) as resolve_spy:
    result, error = _run(handler({
      "background": False,
      "task": "Collect",
      "provider": "openai",
      "model": "gpt-4o-mini",
    }))

  assert result is None
  assert error is not None
  assert error["code"] == "invalid_input"
  resolve_spy.assert_not_called()
  assert runner.calls == []


def test_run_agent_rejects_provider_only_before_resolver_or_spawn() -> None:
  runner = _StubRunner()
  resolver = stub_capability_execution_resolver()
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    skill_loader=None,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    capability_execution_resolver=resolver,
  )

  with patch.object(
    CapabilityExecutionResolver,
    "resolve",
    autospec=True,
    side_effect=CapabilityExecutionResolver.resolve,
  ) as resolve_spy:
    result, error = _run(handler({"task": "Collect", "provider": "openai"}))

  assert result is None
  assert error is not None
  assert error["code"] == "invalid_input"
  resolve_spy.assert_not_called()
  assert runner.calls == []


def test_run_agent_rejects_bare_upstream_model() -> None:
  runner = _StubRunner()
  resolver = stub_capability_execution_resolver()
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    skill_loader=None,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    capability_execution_resolver=resolver,
  )

  with patch.object(
    CapabilityExecutionResolver,
    "resolve",
    autospec=True,
    side_effect=CapabilityExecutionResolver.resolve,
  ) as resolve_spy:
    result, error = _run(handler({
      "background": False,
      "task": "Collect",
      "model": "gpt-4o-mini",
    }))

  assert result is None
  assert error is not None
  assert error["code"] == "invalid_input"
  resolve_spy.assert_not_called()
  assert runner.calls == []


def test_skill_profile_parses_provider_frontmatter(tmp_path: Path) -> None:
  skill_path = tmp_path / "worker.md"
  skill_path.write_text(
    "---\nexecution_class: node.implement\nprovider: openai\n---\nUse the OpenAI worker.\n",
    encoding="utf-8",
  )

  profile = parse_skill_file(skill_path)

  assert profile.provider == "openai"


def test_run_agent_rejects_legacy_skill_and_task_selectors(tmp_path: Path) -> None:
  skills_dir = tmp_path / "skills"
  _write_skill(
    skills_dir,
    "openai-worker",
    (
      "---\nexecution_class: node.implement\nagent_callable: true\nagent_description: Uses the OpenAI worker.\n"
      "provider: openai\nmodel: gpt-4o-mini\nmutation_mode: read_only\n"
      "---\nUse the OpenAI worker."
    ),
  )
  runner = _StubRunner()
  resolver = stub_capability_execution_resolver()
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    skill_loader=SkillLoader(skills_dir),
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    capability_execution_resolver=resolver,
  )

  with patch.object(
    CapabilityExecutionResolver,
    "resolve",
    autospec=True,
    side_effect=CapabilityExecutionResolver.resolve,
  ) as resolve_spy:
    result, error = _run(handler({
      "agent": "openai-worker",
      "task": "Collect",
      "background": False,
    }))

  assert result is None
  assert error is not None
  assert error["code"] == "invalid_input"
  resolve_spy.assert_not_called()
  assert runner.calls == []




@pytest.mark.parametrize(
  ("provider_type", "model", "input_tokens", "expected"),
  [
    (XAIProvider, "grok-4.6", 199_999, 0.405998),
    (XAIProvider, "grok-4.6", 200_000, 0.812),
    (OpenAIProvider, "gpt-6-astra", 272_000, 2.77),
    (OpenAIProvider, "gpt-6-astra", 272_001, 5.51502),
  ],
)
def test_long_context_threshold_inclusivity(provider_type, model, input_tokens, expected) -> None:
  assert provider_type().estimate_cost(model, input_tokens, 1_000).total == pytest.approx(expected)


@pytest.mark.parametrize(
  ("provider_type", "model", "uncached", "cached", "written", "expected"),
  [
    (XAIProvider, "grok-4.6", 100_000, 100_000, 0, 0.512),
    (OpenAIProvider, "gpt-6-astra", 172_000, 100_000, 0, 1.87),
    (OpenAIProvider, "gpt-6-astra", 172_001, 100_000, 0, 3.71502),
    (CodexProvider, "gpt-6-astra", 0, 0, 300_000, 7.575),
  ],
)
def test_long_context_tier_counts_all_prompt_tokens(
  provider_type, model, uncached, cached, written, expected,
) -> None:
  estimate = provider_type().estimate_cost(
    model, uncached, 1_000, cache_read_tokens=cached, cache_creation_tokens=written,
  )
  assert estimate.total == pytest.approx(expected)


@pytest.mark.parametrize("provider_type", [CodexProvider, OpenAIProvider, XAIProvider])
def test_unknown_rate_model_keeps_warn_and_zero(provider_type, monkeypatch, caplog) -> None:
  import hank_model_transport.providers.base as provider_base

  support = provider_type.adapter_route_support()
  template = next(entry for entry in INITIAL_MODEL_REGISTRY.models.values() if support.supports(entry))
  model = "unpriced-future-model"
  entry = replace(
    template, key=f"{provider_type.name}.unpriced", upstream_model=model,
    reported_identities=frozenset({model}),
  )
  monkeypatch.setattr(
    provider_base, "INITIAL_MODEL_REGISTRY",
    replace(INITIAL_MODEL_REGISTRY, models={entry.key: entry}),
  )

  assert provider_type().estimate_cost(model, 1000, 2000, cache_read_tokens=3000).total == 0
  assert any(record.levelname == "WARNING" and model in record.getMessage() for record in caplog.records)
