from __future__ import annotations
from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND

import asyncio
import dataclasses
import json
import logging
import socket
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, AsyncIterator, Mapping

import httpx
import pytest

import agent_gateway.runner_stream_turn as runner_stream_turn
import agent_gateway.server as gateway_server
import agent_gateway.server_chat_helpers as chat_helpers
import agent_gateway.server_models as server_models
from agent_gateway.agent_session_log import AgentSessionLog
import agent_gateway.context_builder as context_builder
from agent_gateway.context_builder import SessionContextBuilder
from agent_gateway.event_log import EventLog, LogEntry
from agent_gateway.mcp_client import McpClientManager
from hank_model_transport.providers import AnthropicProvider, OpenAIProvider
from hank_model_transport.providers.agent_sdk import AgentSDKConfig, SDK_PINNED_VERSION
from hank_model_transport.providers.base import ModelInfo, ModelProvider, StreamEvent, stream_error
from agent_gateway.runner import AgentRunner
from hank_model_transport.runtime_helpers import merge_refreshed_auth_config
from agent_gateway.sdk_runner import AgentSDKRunner
from agent_gateway.server import ChatRuntime
from agent_gateway.session import GatewaySession, SessionStream, StreamSubscriber
from agent_gateway.session import SlotReservedOutcome
from agent_gateway.tool_dispatcher import ToolDispatcher, _SpawningTurn
from agent_gateway.runner_tool_audit import redact_tool_input_for_event
from agent_gateway.tool_dispatch_classification import (
  ToolResultSettlement,
  settle_catalogless_tool_result,
)
from agent_gateway.tool_policy_registry import PreparedToolCall
from gateway_test_support.capability_execution_test_support import (
  stub_bound_capability_execution,
)
from gateway_test_support.sdk_capability_execution_test_support import stub_sdk_capability_execution
from gateway_test_support.streaming_transport import _patch_asgi_transport_streaming


def _run(coro):
  return asyncio.run(coro)


def _chat_payload() -> dict[str, Any]:
  return {
    "user_id": "alice",
    "messages": [{"role": "user", "content": "hello"}],
    "context": {},
  }


def _native_execution(
  provider: ModelProvider | None = None,
  *,
  api_key: str = "test-key",
):
  active_provider = provider or AnthropicProvider()
  return stub_bound_capability_execution(
    provider=active_provider,
    model="claude-sonnet-5",
    effort="none",
    auth_config={
      "api_key": api_key,
      "max_tokens": 256,
    },
  )




async def _init_session(client: httpx.AsyncClient) -> dict[str, Any]:
  response = await client.post("/api/chat/init", json={"api_key": "gateway-key", "user_id": "alice"})
  assert response.status_code == 200, response.text
  return response.json()


async def _read_sse_event(response: httpx.Response) -> dict[str, Any]:
  async for line in response.aiter_lines():
    if line.startswith("data: "):
      return _unwrap_sse_payload(json.loads(line[6:]))
  raise AssertionError("Expected at least one SSE event")


async def _collect_sse_events(response: httpx.Response) -> list[dict[str, Any]]:
  events: list[dict[str, Any]] = []
  async for line in response.aiter_lines():
    if line.startswith("data: "):
      events.append(_unwrap_sse_payload(json.loads(line[6:])))
  return events


async def _read_sse_payload(response: httpx.Response) -> dict[str, Any]:
  async for line in response.aiter_lines():
    if line.startswith("data: "):
      return json.loads(line[6:])
  raise AssertionError("Expected at least one SSE payload")


def _unwrap_sse_payload(payload: dict[str, Any]) -> dict[str, Any]:
  candidate = payload.get("event")
  if isinstance(payload.get("seq"), int) and isinstance(candidate, dict) and isinstance(candidate.get("type"), str):
    return candidate
  return payload


async def _read_until_event_type(response: httpx.Response, event_type: str) -> dict[str, Any]:
  async for line in response.aiter_lines():
    if not line.startswith("data: "):
      continue
    event = _unwrap_sse_payload(json.loads(line[6:]))
    if event.get("type") == event_type:
      return event
  raise AssertionError(f"Expected SSE event type {event_type!r}")


async def _wait_for(predicate, timeout: float, interval: float = 0.05) -> float:
  started = time.perf_counter()
  while True:
    if predicate():
      return time.perf_counter() - started
    elapsed = time.perf_counter() - started
    if elapsed >= timeout:
      raise AssertionError(f"Condition not met within {timeout:.2f}s")
    await asyncio.sleep(interval)


async def _expire_session_and_shutdown_bus(app, session_id: str) -> None:
  await app.state.auth.session_store.expire_session_async(session_id)
  await app.state.user_event_bus.shutdown()


def _find_free_port() -> int:
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    return int(sock.getsockname()[1])


def _null_mcp_client() -> McpClientManager:
  return McpClientManager(inline_servers={})


class _TrackingClient:
  def __init__(self) -> None:
    self.closed = False


class _DisconnectTrackingProvider(ModelProvider):
  name = "disconnect-tracking"

  def __init__(self) -> None:
    self.closed_clients: list[_TrackingClient] = []

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return True

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = config, timeout
    return _TrackingClient()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = timeout
    client.closed = True
    self.closed_clients.append(client)

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(max_output_tokens=16_384, id=model, provider=self.name)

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


class _ObservedAgentRunner(AgentRunner):
  def __init__(self, *args: Any, **kwargs: Any) -> None:
    super().__init__(*args, **kwargs)
    self.cancelled_calls = 0

  async def run(
    self,
    messages: list[dict[str, Any]],
    system_prompt: str | list[tuple[str, bool]] | None = None,
    *,
    resume_initial_messages=None,
  ) -> None:
    try:
      await super().run(
        messages=messages,
        system_prompt=system_prompt,
        resume_initial_messages=resume_initial_messages,
      )
    except asyncio.CancelledError:
      self.cancelled_calls += 1
      raise


class _RetryableDisconnectError(Exception):
  pass


class _HangingClient:
  def __init__(self) -> None:
    self.closed = False
    self.release = asyncio.Event()


class _HangingProvider(ModelProvider):
  name = "hanging"

  def __init__(self, *, text: str = "hello", retry_on_close: bool = True) -> None:
    self.text = text
    self.retry_on_close = retry_on_close
    self.close_calls = 0

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return True

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = config, timeout
    return _HangingClient()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = timeout
    self.close_calls += 1
    client.closed = True
    client.release.set()

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(max_output_tokens=16_384, id=model, provider=self.name)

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
    _ = params
    yield StreamEvent(type="message_start", input_tokens=1)
    yield StreamEvent(type="text_delta", text=self.text)
    await client.release.wait()
    if self.retry_on_close:
      raise _RetryableDisconnectError("stream closed")

  def is_retryable_error(self, exc: Exception) -> bool:
    return isinstance(exc, _RetryableDisconnectError)


class _CompletingProvider(ModelProvider):
  name = "complete"

  def __init__(self, *, text: str = "done") -> None:
    self.text = text
    self.close_calls = 0

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return True

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = config, timeout
    return _TrackingClient()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = timeout
    self.close_calls += 1
    client.closed = True

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(max_output_tokens=16_384, id=model, provider=self.name)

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
    yield StreamEvent(type="message_start", input_tokens=1)
    yield StreamEvent(type="text_delta", text=self.text)
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": self.text})
    yield StreamEvent(type="usage_update", output_tokens=1)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


class _ToolCaptureCompletingProvider(_CompletingProvider):
  def __init__(self) -> None:
    super().__init__()
    self.tool_names: list[str] = []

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
    self.tool_names = [str(tool["name"]) for tool in tools]
    return super().build_request_params(
      model=model,
      messages=messages,
      system_prompt=system_prompt,
      tools=tools,
      max_tokens=max_tokens,
      **kwargs,
    )


class _ReleaseCompletingProvider(_CompletingProvider):
  name = "release-complete"

  def __init__(self, *, text: str = "done") -> None:
    super().__init__(text=text)
    self.release = asyncio.Event()

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = client, params
    yield StreamEvent(type="message_start", input_tokens=1)
    yield StreamEvent(type="text_delta", text=self.text)
    await self.release.wait()
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": self.text})
    yield StreamEvent(type="usage_update", output_tokens=1)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


class _CredentialFailureProvider(ModelProvider):
  name = "anthropic"

  def __init__(self) -> None:
    self.stream_calls = 0
    self.created_api_keys: list[str] = []
    self.rotated_failures: list[Any] = []

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return bool(config.get("api_key"))

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = timeout
    self.created_api_keys.append(str(config.get("api_key", "")))
    return _TrackingClient()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = timeout
    client.closed = True

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(max_output_tokens=16_384, id=model, provider=self.name)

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

  def next_credential(
    self,
    config: Mapping[str, Any],
    failure: Any,
  ) -> dict[str, Any] | None:
    _ = config
    self.rotated_failures.append(failure)
    return {"api_key": "new-key", "provider": "anthropic", "billing_mode": "byok"}

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = client, params
    self.stream_calls += 1
    if self.stream_calls == 1:
      raise stream_error("rate limit exceeded", "rate_limit_exceeded")
    yield StreamEvent(type="message_start", input_tokens=1)
    yield StreamEvent(type="text_delta", text="rotated")
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "rotated"})
    yield StreamEvent(type="usage_update", output_tokens=1)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


class _ToolCallProvider(ModelProvider):
  name = "tool-call"

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return True

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = config, timeout
    return _TrackingClient()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = timeout
    client.closed = True

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(max_output_tokens=16_384, id=model, provider=self.name)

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
    yield StreamEvent(type="message_start", input_tokens=1)
    yield StreamEvent(type="tool_use_end", tool_id="tool_1", tool_name="hang_tool", tool_input={})
    yield StreamEvent(type="message_end", stop_reason="end_turn")


class _HangingDispatcher:
  def __init__(self, *, cancel_delay: float) -> None:
    self.cancel_delay = cancel_delay
    self.dispatch_calls = 0
    self.cancelled_calls = 0
    self.run_context = run_context_for_test(
      registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
    )

  def bind_research_file_activity_owner(self, ensure_activity: Any) -> None:
    self.ensure_research_file_activity = ensure_activity

  async def dispatch(
    self,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
    abort_event: asyncio.Event | None = None,
  ) -> tuple[Any, dict[str, Any] | None]:
    _ = tool_call_id, tool_name, tool_input, call_index
    self.dispatch_calls += 1
    if abort_event is not None:
      await abort_event.wait()
      self.cancelled_calls += 1
      raise asyncio.CancelledError()
    try:
      await asyncio.Future()
    except asyncio.CancelledError:
      self.cancelled_calls += 1
      await asyncio.sleep(self.cancel_delay)
      raise
    raise AssertionError("a never-resolved future cannot complete")

  async def prepare_tool_call_async(
    self,
    tool_name: str,
    tool_input: dict[str, Any],
  ) -> PreparedToolCall:
    _ = tool_name
    return PreparedToolCall(dict(tool_input))

  async def dispatch_prepared(
    self,
    tool_call_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    **kwargs: Any,
  ) -> tuple[Any, dict[str, Any] | None]:
    return await self.dispatch(
      tool_call_id,
      tool_name,
      prepared_call.materialize_input(),
      **kwargs,
    )

  def requires_approval(self, tool_name: str, tool_input: dict[str, Any]) -> bool:
    _ = tool_name, tool_input
    return False

  def capture_spawning_turn(self) -> _SpawningTurn:
    return _SpawningTurn(context=None, root_turn=None)

  @staticmethod
  def redact_prepared_tool_input(
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> dict[str, Any]:
    return redact_tool_input_for_event(
      tool_name,
      prepared_call.materialize_input(),
    )

  @staticmethod
  def redact_raw_tool_input_for_history(
    tool_name: str,
    tool_input: Mapping[str, Any],
  ) -> dict[str, Any]:
    return redact_tool_input_for_event(tool_name, dict(tool_input))

  @staticmethod
  def settle_tool_result(
    _tool_name: str,
    dispatch_entry: Any,
    result: Any,
    error: Any,
    semantic_error: Any = None,
    **_kwargs: Any,
  ) -> ToolResultSettlement:
    return settle_catalogless_tool_result(
      entry=dispatch_entry,
      result=result,
      error=error,
      semantic_error=semantic_error,
    )


class _ManualAsyncIterator:
  def __init__(self) -> None:
    self.close_calls = 0
    self.closed = False

  async def aclose(self) -> None:
    self.close_calls += 1
    self.closed = True


class _HangingQueryIterator:
  def __init__(self) -> None:
    self.close_calls = 0
    self.closed = False
    self._released = asyncio.Event()
    self._sent_first = False

  def __aiter__(self):
    return self

  async def __anext__(self):
    if not self._sent_first:
      self._sent_first = True
      return types.SimpleNamespace(event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "sdk"}})
    await self._released.wait()
    raise StopAsyncIteration

  async def aclose(self) -> None:
    self.close_calls += 1
    self.closed = True
    self._released.set()


def _install_fake_agent_sdk(monkeypatch: pytest.MonkeyPatch, iterator_factory) -> None:
  class _HookMatcher:
    def __init__(self, *, hooks: list[Any]) -> None:
      self.hooks = hooks

  class _ClaudeAgentOptions:
    def __init__(self, **kwargs: Any) -> None:
      self.kwargs = kwargs

  class _ClaudeSDKClient:
    def __init__(self, *, options: Any) -> None:
      self.options = options
      self.iterator = None
      self.connected = False

    async def connect(self) -> None:
      self.connected = True

    async def query(self, *, prompt: Any) -> None:
      self.iterator = iterator_factory(prompt, self.options)

    def receive_response(self):
      return self.iterator

    async def disconnect(self) -> None:
      iterator = self.iterator
      self.iterator = None
      if iterator is not None:
        await iterator.aclose()
      self.connected = False

  module = types.ModuleType("claude_agent_sdk")
  module.__dict__.update({
    "__version__": SDK_PINNED_VERSION,
    "HookMatcher": _HookMatcher,
    "ClaudeAgentOptions": _ClaudeAgentOptions,
    "ClaudeSDKClient": _ClaudeSDKClient,
  })
  monkeypatch.setitem(sys.modules, "claude_agent_sdk", module)


def _make_dispatcher(event_log: EventLog | None = None) -> ToolDispatcher:
  return ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_null_mcp_client(),
    local_tool_handlers={},
    event_log=event_log or EventLog(),
    session_id="sess-stream-lifecycle",
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )


def test_close_client_handles_real_anthropic_contract() -> None:
  async def case() -> None:
    anthropic = pytest.importorskip("anthropic")
    provider = AnthropicProvider()
    client = anthropic.AsyncAnthropic(api_key="test-key")

    assert hasattr(client, "close")
    assert not hasattr(client, "aclose")
    assert getattr(client, "_client").is_closed is False

    await provider.close_client(client)

    assert getattr(client, "_client").is_closed is True

  _run(case())


def test_close_client_handles_real_openai_contract() -> None:
  async def case() -> None:
    import openai
    provider = OpenAIProvider()
    client = openai.AsyncOpenAI(api_key="test-key")

    assert client.is_closed() is False

    await provider.close_client(client)

    assert client.is_closed() is True

  _run(case())


def test_disconnect_cleanup_removes_subscriber_without_cancelling_turn(
  make_test_app, monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setattr(server_models, "_ACTIVE_TURN_GRACE_SECONDS", 0.5)
  async def case() -> None:
    provider = _HangingProvider()
    app = make_test_app(provider=provider, runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        lines = response.aiter_lines()
        async for line in lines:
          if line.startswith("data: "):
            first_event = _unwrap_sse_payload(json.loads(line[6:]))
            break
        else:
          raise AssertionError("Expected first SSE event")
        assert first_event["type"] == "text_delta"
        result_queue: asyncio.Queue = asyncio.Queue()
        session.result_queue = result_queue
        session.pending_tools["pending-client-tool"] = {
          "status": "pending",
          "nonce": "client-tool-nonce",
        }

      elapsed = await _wait_for(
        lambda: session.active_turn is not None
        and session.active_turn.subscribers == {}
        and session.active_turn.is_running,
        timeout=1.0,
        interval=0.001,
      )

      assert elapsed < 1.0
      assert session.active_turn.client_disconnect_handle is not None
      assert session.turn_phase() != "idle"
      assert app.state.test_state.disconnect_hook_calls == 0
      assert getattr(app.state.test_state.runner, "cancelled_calls", 0) == 0
      assert provider.close_calls == 0
      assert session.result_queue is result_queue
      assert session.pending_tools["pending-client-tool"]["status"] == "pending"
      assert result_queue.empty()
      async with client.stream(
        "GET",
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq=0",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
      ) as subscriber_response:
        assert subscriber_response.status_code == 200
        subscriber_lines = subscriber_response.aiter_lines()
        async for line in subscriber_lines:
          if line.startswith("data: "):
            break
        else:
          raise AssertionError("Expected resumed SSE event")
        assert session.active_turn.subscribers
        assert session.active_turn.client_disconnect_handle is None
        await asyncio.sleep(0.6)
        assert session.pending_tools["pending-client-tool"]["status"] == "pending"
        assert session.active_turn.client_disconnect_handle is None
        assert session.active_turn.subscribers
        assert result_queue.empty()
        tool_response = await client.post(
          "/api/chat/tool-result",
          headers={"Authorization": f"Bearer {session_info['session_token']}"},
          json={
            "tool_call_id": "pending-client-tool",
            "nonce": "client-tool-nonce",
            "result": {"value": "completed-after-reconnect"},
          },
        )
        assert tool_response.status_code == 200
        assert tool_response.json() == {"status": "ok"}
        assert result_queue.get_nowait() == {
          "result": {"value": "completed-after-reconnect"},
          "error": None,
        }
        assert result_queue.empty()

      await _expire_session_and_shutdown_bus(app, session_info["session_id"])
      assert app.state.test_state.disconnect_hook_calls == 1
      assert getattr(app.state.test_state.runner, "cancelled_calls", 0) == 1
      assert provider.close_calls >= 1
      assert session.turn_phase() == "idle"
      assert session.active_turn is None

  _run(case())


def test_chat_cancel_endpoint_cancels_backend_turn(make_test_app) -> None:
  async def case() -> None:
    provider = _HangingProvider()
    app = make_test_app(provider=provider, runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        first_event = await _read_sse_event(response)
        assert first_event["type"] == "text_delta"

      await _wait_for(
        lambda: session.active_turn is not None
        and session.active_turn.subscribers == {}
        and session.active_turn.is_running,
        timeout=1.0,
      )
      runtime = app.state.test_state.runtime
      assert runtime is not None
      disconnect_handler = runtime.disconnect_handler
      assert disconnect_handler is not None
      result_queue: asyncio.Queue = asyncio.Queue()
      session.result_queue = result_queue
      session.pending_tools["pending-client-tool"] = {
        "status": "pending",
        "nonce": "client-tool-nonce",
      }
      disconnect_results: list[dict[str, Any]] = []

      async def observe_disconnect() -> None:
        assert session.result_queue is result_queue
        assert "pending-client-tool" not in session.pending_tools
        disconnect_results.append(result_queue.get_nowait())
        assert result_queue.empty()
        assert disconnect_results[0]["result"] is None
        assert disconnect_results[0]["error"]["code"] == "caller_aborted"
        await disconnect_handler()

      runtime.disconnect_handler = observe_disconnect

      cancel_response = await client.post(
        "/api/chat/cancel",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json={"session_id": session_info["session_id"]},
      )
      assert cancel_response.status_code == 200
      assert cancel_response.json() == {
        "cancelled": True, "cancelled_approval_ids": [], "turn_state": "interrupted", "background_work": [],
      }
      assert session.active_turn is None
      assert len(disconnect_results) == 1
      assert session.turn_phase() == "idle"
      assert app.state.test_state.disconnect_hook_calls == 1
      assert getattr(app.state.test_state.runner, "cancelled_calls", 0) == 1
      assert provider.close_calls >= 1
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_disconnected_pending_client_call_settles_and_accepts_next_turn(
  make_test_app, monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setattr(server_models, "_ACTIVE_TURN_GRACE_SECONDS", 0.05)

  class _ClientCallProvider(_CompletingProvider):
    def __init__(self) -> None:
      super().__init__()
      self.stream_calls = 0

    async def stream(self, client: Any, params: dict[str, Any]):
      self.stream_calls += 1
      if self.stream_calls == 1:
        async for event in _ToolCallProvider().stream(client, params):
          yield event
      else:
        async for event in super().stream(client, params):
          yield event

  class _PendingClientDispatcher(_HangingDispatcher):
    def __init__(self, session) -> None:
      super().__init__(cancel_delay=0)
      self.session = session
      self.started = asyncio.Event()
      self.outcome: dict[str, Any] | None = None

    async def dispatch(
      self, tool_call_id, tool_name, tool_input, **kwargs,
    ) -> tuple[Any, dict[str, Any] | None]:
      self.dispatch_calls += 1
      self.session.pending_tools[tool_call_id] = {
        "status": "pending", "nonce": "client-tool-nonce",
      }
      self.started.set()
      outcome: dict[str, Any] = await self.session.result_queue.get()
      self.outcome = outcome
      return outcome["result"], outcome["error"]

  async def case() -> None:
    dispatchers: list[_PendingClientDispatcher] = []

    def make_dispatcher(event_log, session_id, session):
      dispatcher = _PendingClientDispatcher(session)
      dispatchers.append(dispatcher)
      return dispatcher

    app = make_test_app(
      provider=_ClientCallProvider(),
      runner_class=_ObservedAgentRunner,
      dispatcher=make_dispatcher,
      tool_definitions=[{
        "name": "hang_tool",
        "description": "Wait for the pane result",
        "input_schema": {"type": "object", "properties": {}},
      }],
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}
      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        # Keep the iterator alive until the explicit response close: the
        # streaming test transport treats iterator finalization as disconnect.
        lines = response.aiter_lines()
        async for line in lines:
          if line.startswith("data: "):
            event = _unwrap_sse_payload(json.loads(line[6:]))
            if event["type"] == "tool_call_start":
              break
        else:
          raise AssertionError("Expected tool_call_start")
        dispatcher = dispatchers[0]
        await asyncio.wait_for(dispatcher.started.wait(), timeout=1.0)
        active_turn = session.active_turn
        assert active_turn is not None
        assert active_turn.session is session
        assert active_turn.subscribers
        runner = app.state.test_state.runner
        # A connected working pane has no call deadline, even past the
        # reconnect window used only after the last subscriber leaves.
        await asyncio.sleep(0.1)
        assert dispatcher.outcome is None
        assert session.pending_tools["tool_1"]["status"] == "pending"
        assert active_turn.client_disconnect_handle is None
        assert active_turn.is_running

      assert active_turn.subscribers == {}
      assert active_turn.client_disconnect_handle is not None or dispatcher.outcome is not None
      await _wait_for(lambda: dispatcher.outcome is not None, timeout=1.0, interval=0.001)
      await asyncio.wait_for(active_turn.settled.wait(), timeout=2.0)
      assert dispatcher.outcome is not None
      assert dispatcher.outcome["result"] is None
      assert dispatcher.outcome["error"]["code"] == "pane_disconnected"
      assert dispatcher.outcome["error"]["message"]
      assert session.pending_tools == {}
      assert session.result_queue.empty()
      assert active_turn.event_log.has_terminal
      assert not active_turn.is_running
      assert session.turn_phase() == "idle"
      assert runner.cancelled_calls == 0

      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200, response.text
        events = await _collect_sse_events(response)
        assert any(event["type"] == "stream_complete" for event in events)
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_chat_cancel_rejects_different_session(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      other = await client.post("/api/chat/init", json={"api_key": "gateway-key", "user_id": "bob"})
      assert other.status_code == 200
      other_session = other.json()

      cancel_response = await client.post(
        "/api/chat/cancel",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json={"session_id": other_session["session_id"]},
      )

      assert cancel_response.status_code == 403
      assert cancel_response.json()["detail"] == "Cannot cancel a different session"
      await app.state.user_event_bus.shutdown()

  _run(case())


async def _init_control_session(client: httpx.AsyncClient, user_id: str) -> dict[str, Any]:
  response = await client.post(
    "/api/control/session",
    json={"api_key": "gateway-key", "user_id": user_id, "context": {"channel": "mcp"}},
  )
  assert response.status_code == 200, response.text
  return response.json()


async def _start_detached_turn(app, client: httpx.AsyncClient, session_info: dict[str, Any]):
  session = app.state.auth.session_store.get_session(session_info["session_id"])
  assert session is not None
  async with client.stream(
    "POST",
    "/api/chat",
    headers={"Authorization": f"Bearer {session_info['session_token']}"},
    json=_chat_payload(),
  ) as response:
    assert response.status_code == 200
    assert (await _read_sse_event(response))["type"] == "text_delta"
  await _wait_for(
    lambda: session.active_turn is not None
    and session.active_turn.subscribers == {}
    and session.active_turn.is_running,
    timeout=1.0,
  )
  return session


def test_control_bearer_cancels_same_owner_chat_session(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      control = await _init_control_session(client, "alice")
      session = await _start_detached_turn(app, client, session_info)

      cancel_response = await client.post(
        "/api/chat/cancel",
        headers={"Authorization": f"Bearer {control['session_token']}"},
        json={"session_id": session_info["session_id"]},
      )

      assert cancel_response.status_code == 200
      assert cancel_response.json() == {
        "cancelled": True, "cancelled_approval_ids": [], "turn_state": "interrupted", "background_work": [],
      }
      assert session.active_turn is None
      assert getattr(app.state.test_state.runner, "cancelled_calls", 0) == 1
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_control_bearer_subscribes_same_owner_chat_session(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      control = await _init_control_session(client, "alice")
      session = await _start_detached_turn(app, client, session_info)

      async with client.stream(
        "GET",
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq=0",
        headers={"Authorization": f"Bearer {control['session_token']}"},
      ) as subscriber_response:
        assert subscriber_response.status_code == 200
        assert (await _read_sse_event(subscriber_response))["type"] == "text_delta"
        assert session.active_turn.subscribers

      await app.state.user_event_bus.shutdown()

  _run(case())


def test_control_bearer_refused_for_different_owner_chat_session(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      other_control = await _init_control_session(client, "bob")
      session = await _start_detached_turn(app, client, session_info)
      other_session = app.state.auth.session_store.get_session(other_control["session_id"])
      assert other_session is not None
      other_session.owner_user_id = "2"
      headers = {"Authorization": f"Bearer {other_control['session_token']}"}

      cancel_response = await client.post(
        "/api/chat/cancel", headers=headers, json={"session_id": session_info["session_id"]},
      )
      subscribe_response = await client.get(
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq=0", headers=headers,
      )

      assert cancel_response.status_code == 403
      assert cancel_response.json()["detail"] == "Cannot cancel a different session"
      assert subscribe_response.status_code == 403
      assert subscribe_response.json()["detail"] == "Cannot subscribe to a different session"
      assert session.active_turn is not None
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_chat_cancel_no_active_turn_returns_404(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)

      cancel_response = await client.post(
        "/api/chat/cancel",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json={"session_id": session_info["session_id"]},
      )

      assert cancel_response.status_code == 404
      assert cancel_response.json()["detail"] == "No active turn for this session"
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_chat_cancel_missing_or_unknown_bearer_returns_401(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      body = {"session_id": session_info["session_id"]}

      missing_auth = await client.post("/api/chat/cancel", json=body)
      assert missing_auth.status_code == 401

      unknown_bearer = await client.post(
        "/api/chat/cancel",
        headers={"Authorization": "Bearer not-a-real-token"},
        json=body,
      )
      assert unknown_bearer.status_code == 401
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_chat_cancel_does_not_persist_assistant_message(make_test_app) -> None:
  async def case() -> None:
    provider = _HangingProvider()
    app = make_test_app(provider=provider, runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        first_event = await _read_sse_event(response)
        assert first_event["type"] == "text_delta"

      await _wait_for(
        lambda: session.active_turn is not None
        and session.active_turn.subscribers == {}
        and session.active_turn.is_running,
        timeout=1.0,
      )

      cancel_response = await client.post(
        "/api/chat/cancel",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json={"session_id": session_info["session_id"]},
      )

      assert cancel_response.status_code == 200
      assert cancel_response.json() == {
        "cancelled": True, "cancelled_approval_ids": [], "turn_state": "interrupted", "background_work": [],
      }
      event_types = [entry.event.get("type") for entry in app.state.test_state.event_log.entries]
      assert "assistant_message" not in event_types
      await app.state.user_event_bus.shutdown()

  _run(case())


class _CloseDrainsStreamProvider(_HangingProvider):
  """A model call that never ends by itself, on a client whose close returns only once the stream has ended."""

  def __init__(self) -> None:
    super().__init__(retry_on_close=False)
    self.stream_calls = 0
    self.stream_ended = asyncio.Event()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = timeout
    self.close_calls += 1
    await self.stream_ended.wait()
    client.closed = True

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = client, params
    self.stream_calls += 1
    try:
      yield StreamEvent(type="message_start", input_tokens=1)
      yield StreamEvent(type="text_delta", text=self.text)
      await asyncio.Event().wait()
    finally:
      self.stream_ended.set()


def test_chat_cancel_ends_a_model_call_in_flight_without_waiting_on_the_provider(make_test_app) -> None:
  # R10-05, 2026-11-17: the stop waited on the provider client's close before it
  # cancelled the runner, so the model call in flight ran on behind the stop.
  async def case() -> None:
    provider = _CloseDrainsStreamProvider()
    app = make_test_app(provider=provider, runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}
      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        assert (await _read_sse_event(response))["type"] == "text_delta"

      # The bound only stops a hung test: before the repair this request never returned.
      cancel_response = await asyncio.wait_for(
        client.post("/api/chat/cancel", headers=headers, json={"session_id": session_info["session_id"]}),
        timeout=10.0,
      )

      assert cancel_response.status_code == 200
      assert cancel_response.json() == {
        "cancelled": True, "cancelled_approval_ids": [], "turn_state": "interrupted", "background_work": [],
      }
      assert provider.stream_ended.is_set()
      assert provider.stream_calls == 1
      assert getattr(app.state.test_state.runner, "cancelled_calls", 0) == 1
      events = [entry.event for entry in app.state.test_state.event_log.entries]
      assert [
        event["terminal_disposition"] for event in events if event.get("type") == "stream_complete"
      ] == ["interrupted"]
      assert not [event for event in events if event.get("type") in {"tool_call_start", "assistant_message"}]
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_chat_cancel_does_not_wait_past_its_bound_on_a_disconnect_hook_that_never_returns(
  make_test_app, monkeypatch: pytest.MonkeyPatch,
) -> None:
  # The stop's teardown hook is bounded (`_STOP_DISCONNECT_HOOK_SECONDS`): a hook
  # that never returns is cancelled, and the stop still answers for the runner it ended.
  monkeypatch.setattr(chat_helpers, "_STOP_DISCONNECT_HOOK_SECONDS", 0.05)

  async def case() -> None:
    hook_entered = asyncio.Event()
    hook_cancelled = asyncio.Event()

    async def stuck_teardown(_state: Any) -> None:
      hook_entered.set()
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError:
        hook_cancelled.set()
        raise

    app = make_test_app(provider=_HangingProvider(retry_on_close=False), on_disconnect=stuck_teardown)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}
      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        assert (await _read_sse_event(response))["type"] == "text_delta"

      # The bound only stops a hung test: without the hook bound this request never returns.
      cancel_response = await asyncio.wait_for(
        client.post("/api/chat/cancel", headers=headers, json={"session_id": session_info["session_id"]}),
        timeout=10.0,
      )

      assert hook_entered.is_set()
      assert hook_cancelled.is_set()
      assert cancel_response.status_code == 200
      assert cancel_response.json() == {
        "cancelled": True, "cancelled_approval_ids": [], "turn_state": "interrupted", "background_work": [],
      }
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_a_stop_marks_the_runner_stopped_before_its_task_sees_the_cancel() -> None:
  # Stop order: the mark lands in the step that learns of the stop, so the
  # runner's own task never resumes into a planned tool or model request unmarked.
  async def case() -> list[bool]:
    class Owner:
      stopped = False

      def request_stop(self) -> None:
        self.stopped = True

    owner = Owner()
    seen: list[bool] = []

    async def runner() -> None:
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError:
        seen.append(owner.stopped)
        raise

    task = asyncio.create_task(runner())
    await asyncio.sleep(0)
    active_turn = types.SimpleNamespace(
      client_disconnect_handle=None, runner_task=task, runtime_owner=owner,
    )
    await chat_helpers._cancel_active_turn_runner(active_turn)  # pyright: ignore[reportArgumentType]
    return seen

  assert _run(case()) == [True]


def test_chat_cancel_after_the_turn_completed_leaves_it_completed_with_its_answer(make_test_app) -> None:
  # R10-05, 2026-11-17: a stop that reached a turn already finished was answered
  # "cancelled", and the client dropped an answer the gateway had kept.
  async def case() -> None:
    app = make_test_app(provider=_CompletingProvider(text="the answer"))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}
      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        streamed = await _collect_sse_events(response)
      assert [
        event["terminal_disposition"] for event in streamed if event.get("type") == "stream_complete"
      ] == ["completed"]
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      await _wait_for(lambda: session.turn_phase() == "idle", timeout=5.0)

      cancel_response = await client.post(
        "/api/chat/cancel", headers=headers, json={"session_id": session_info["session_id"]},
      )

      assert cancel_response.status_code == 200
      assert cancel_response.json() == {
        "cancelled": False, "cancelled_approval_ids": [], "turn_state": "completed", "background_work": [],
      }
      events = [entry.event for entry in app.state.test_state.event_log.entries]
      assert [
        event["terminal_disposition"] for event in events if event.get("type") == "stream_complete"
      ] == ["completed"]
      assert not [event for event in events if event.get("type") == "interrupted"]
      assert "the answer" in "".join(
        str(event.get("text", "")) for event in events if event.get("type") == "text_delta"
      )
      await app.state.user_event_bus.shutdown()

  _run(case())


class _TwoToolCallProvider(_ToolCallProvider):
  name = "two-tool-call"

  def __init__(self) -> None:
    self.stream_calls = 0

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = client, params
    self.stream_calls += 1
    yield StreamEvent(type="message_start", input_tokens=1)
    yield StreamEvent(type="tool_use_end", tool_id="tool_1", tool_name="hang_tool", tool_input={})
    yield StreamEvent(type="tool_use_end", tool_id="tool_2", tool_name="hang_tool", tool_input={})
    yield StreamEvent(type="message_end", stop_reason="end_turn")


class _WriteInFlightDispatcher(_HangingDispatcher):
  """A tool call that has been sent and does not watch the abort event: only its task's cancel ends it."""

  async def dispatch(
    self,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
    abort_event: asyncio.Event | None = None,
  ) -> tuple[Any, dict[str, Any] | None]:
    _ = tool_call_id, tool_name, tool_input, call_index, allow_uncertain_mcp_replay
    _ = on_executed_prepared_call, abort_event
    self.dispatch_calls += 1
    try:
      await asyncio.Future()
    except asyncio.CancelledError:
      self.cancelled_calls += 1
      raise
    raise AssertionError("a never-resolved future cannot complete")


def test_a_repeated_chat_cancel_still_ends_the_tool_call_in_flight_and_records_its_outcome(make_test_app) -> None:
  # A second stop (a second press, the first cancel request's connection dropping)
  # arrived while the first was still in its teardown and cancelled the dispatch
  # task again: the runner was never cancelled, the tool call in flight ran on
  # with no outcome recorded, and the turn was closed as a stream error.
  async def case() -> None:
    provider = _TwoToolCallProvider()
    dispatcher = _WriteInFlightDispatcher(cancel_delay=0.0)
    hook_entered = asyncio.Event()
    hook_release = asyncio.Event()

    async def slow_teardown(_state: Any) -> None:
      hook_entered.set()
      await hook_release.wait()

    app = make_test_app(
      provider=provider,
      dispatcher=dispatcher,
      on_disconnect=slow_teardown,
      tool_definitions=[
        {
          "name": "hang_tool",
          "description": "Runs until cancelled",
          "input_schema": {"type": "object", "properties": {}},
        }
      ],
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}
      body = {"session_id": session_info["session_id"]}
      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        await _read_until_event_type(response, "tool_call_start")

      first = asyncio.create_task(client.post("/api/chat/cancel", headers=headers, json=body))
      await asyncio.wait_for(hook_entered.wait(), timeout=10.0)
      second = asyncio.create_task(client.post("/api/chat/cancel", headers=headers, json=body))
      for _ in range(20):
        await asyncio.sleep(0)
      hook_release.set()
      first_response, second_response = await asyncio.wait_for(asyncio.gather(first, second), timeout=10.0)

      assert first_response.status_code == 200
      assert second_response.status_code in {200, 404}
      assert dispatcher.dispatch_calls == 1
      assert dispatcher.cancelled_calls == 1
      assert provider.stream_calls == 1
      events = [entry.event for entry in app.state.test_state.event_log.entries]
      assert [event["tool_call_id"] for event in events if event.get("type") == "tool_call_start"] == ["tool_1"]
      [tool_complete] = [event for event in events if event.get("type") == "tool_call_complete"]
      assert tool_complete["tool_call_id"] == "tool_1"
      assert tool_complete["is_error"] is True
      assert tool_complete["error"]["code"] == "cancelled"
      assert [
        event["terminal_disposition"] for event in events if event.get("type") == "stream_complete"
      ] == ["interrupted"]
      assert not [event for event in events if event.get("type") == "error"]
      assert first_response.json() == {
        "cancelled": True, "cancelled_approval_ids": [], "turn_state": "interrupted", "background_work": [],
      }
      await app.state.user_event_bus.shutdown()

  _run(case())


@pytest.mark.parametrize("stopped_during", ["model_call", "tool_call", "tool_call_ended_by_its_abort"])
def test_chat_cancel_is_recorded_in_the_session_log_as_the_callers_stop(
  make_test_app, tmp_path: Path, stopped_during: str,
) -> None:
  # R10 rerun, 2026-11-17: the stop cancelled the runner without its cause, so the
  # session log recorded a person's Stop as `graceful_shutdown`, and the next
  # turn's history could not say that the person had stopped the turn.
  # R10-02 run 3, 2026-11-18 (press 3): a tool call that watches the abort event
  # (every MCP call) ends with its own bare `CancelledError()` before the task's
  # cancel lands, and the turn was still recorded `graceful_shutdown`.
  async def case() -> None:
    session_log = AgentSessionLog(path=tmp_path / "sessions" / "stopped.jsonl")
    hang_tool = {
      "name": "hang_tool",
      "description": "Runs until cancelled",
      "input_schema": {"type": "object", "properties": {}},
    }
    app = (
      make_test_app(provider=_HangingProvider(), runner_kwargs={"agent_session_log": session_log})
      if stopped_during == "model_call"
      else make_test_app(
        provider=_TwoToolCallProvider(),
        dispatcher=(
          _WriteInFlightDispatcher(cancel_delay=0.0)
          if stopped_during == "tool_call"
          else _HangingDispatcher(cancel_delay=0.0)
        ),
        tool_definitions=[hang_tool],
        runner_kwargs={"agent_session_log": session_log},
      )
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}
      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        await _read_until_event_type(
          response, "text_delta" if stopped_during == "model_call" else "tool_call_start",
        )

      cancel_response = await asyncio.wait_for(
        client.post("/api/chat/cancel", headers=headers, json={"session_id": session_info["session_id"]}),
        timeout=10.0,
      )

      assert cancel_response.json() == {
        "cancelled": True, "cancelled_approval_ids": [], "turn_state": "interrupted", "background_work": [],
      }
      interruptions, _ = await session_log.query(event_types={"interrupted"})
      assert [entry.event["reason"] for entry in interruptions] == ["caller_aborted"]
      # The stopped turn replays as closed: the closed-turn line, where it ended.
      replay = await SessionContextBuilder(agent_session_log=session_log).build()
      assert replay[-1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": context_builder._STOPPED_TURN_MARKER}],
      }
      # The turn's own event log ends every call it started, as the session log
      # does, so a reader of either never has a call left open.
      wire = [entry.event for entry in app.state.test_state.event_log.entries]
      started = {event["tool_call_id"] for event in wire if event.get("type") == "tool_call_start"}
      ended = {
        event["tool_call_id"] for event in wire
        if event.get("type") in {"tool_call_complete", "tool_call_interrupted"}
      }
      assert started == ended == (set() if stopped_during == "model_call" else {"tool_1"})
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_no_double_disconnect_firing(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        await _read_sse_event(response)

      assert app.state.test_state.disconnect_hook_calls == 0

      await _expire_session_and_shutdown_bus(app, session_info["session_id"])
      assert app.state.test_state.disconnect_hook_calls == 1
      await app.state.test_state.runtime.on_disconnect()

      assert app.state.test_state.disconnect_hook_calls == 1

  _run(case())


def test_on_disconnect_default_no_op() -> None:
  runtime = ChatRuntime(
    system_prompt="test",
    build_runner=lambda event_log, sid, _started_at: AgentRunner(
      event_log=event_log,
      dispatcher=_make_dispatcher(event_log),
      session_id=sid,
      capability_execution=_native_execution(),
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    ),
    capability_execution=_native_execution(),
  )

  _run(runtime.on_disconnect())
  _run(runtime.on_disconnect())

  assert runtime._disconnect_called is True


def test_on_disconnect_agent_runner_closes_client() -> None:
  async def case() -> None:
    provider = _DisconnectTrackingProvider()
    runner = AgentRunner(
      event_log=EventLog(),
      dispatcher=_make_dispatcher(),
      session_id="sess-disconnect",
      capability_execution=_native_execution(provider),
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )
    client = provider.create_client({}, timeout=None)
    runner._set_client(client)
    runtime = ChatRuntime(
      system_prompt="test",
      build_runner=lambda _event_log, _sid, _started_at: runner,
      capability_execution=runner.capability_execution,
      disconnect_handler=runner.on_disconnect,
    )

    await runtime.on_disconnect()

    assert runner._disconnected is True
    assert runner._active_client is None
    assert client.closed is True
    assert provider.closed_clients == [client]

  _run(case())


def test_on_disconnect_sdk_runner_closes_iterator() -> None:
  async def case() -> None:
    capability_execution = stub_sdk_capability_execution()
    runner = AgentSDKRunner(
      event_log=EventLog(),
      session_id="sess-sdk",
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=capability_execution,
      system_prompt="test",
    )
    iterator = _ManualAsyncIterator()
    runner._query_iter = iterator
    runtime = ChatRuntime(
      system_prompt="test",
      build_runner=lambda _event_log, _sid, _started_at: runner,
      capability_execution=capability_execution,
      disconnect_handler=runner.on_disconnect,
    )

    await runtime.on_disconnect()

    assert runner._query_iter is None
    assert iterator.closed is True
    assert iterator.close_calls == 1

  _run(case())


def test_on_disconnect_idempotent() -> None:
  calls: list[str] = []

  async def _handler() -> None:
    calls.append("disconnect")

  runtime = ChatRuntime(
    system_prompt="test",
    build_runner=lambda event_log, sid, _started_at: AgentRunner(
      event_log=event_log,
      dispatcher=_make_dispatcher(event_log),
      session_id=sid,
      capability_execution=_native_execution(),
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    ),
    capability_execution=_native_execution(),
    disconnect_handler=_handler,
  )

  _run(runtime.on_disconnect())
  _run(runtime.on_disconnect())

  assert calls == ["disconnect"]


def test_client_disconnect_keeps_turn_running_and_rejects_new_post(make_test_app) -> None:
  async def case() -> None:
    provider = _HangingProvider()
    app = make_test_app(provider=provider)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        await _read_sse_event(response)

      elapsed = await _wait_for(
        lambda: session.active_turn is not None and session.active_turn.is_running and not session.active_turn.subscribers,
        timeout=2.0,
      )

      assert elapsed < 2.0
      assert session.turn_phase() != "idle"

      conflict = await client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      )
      assert conflict.status_code == 409

      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_disconnect_works_with_externally_built_runtime_no_handler(make_test_app) -> None:
  async def case() -> None:
    provider = _HangingProvider()
    app = make_test_app(
      provider=provider,
      runner_class=_ObservedAgentRunner,
      attach_disconnect_handler=False,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        await _read_sse_event(response)
        runtime = app.state.test_state.runtime
        assert runtime is not None
        assert callable(runtime.disconnect_handler)

      elapsed = await _wait_for(
        lambda: session.active_turn is not None and session.active_turn.is_running and not session.active_turn.subscribers,
        timeout=2.0,
      )

      assert elapsed < 2.0
      assert session.turn_phase() != "idle"
      assert provider.close_calls == 0
      assert getattr(app.state.test_state.runner, "cancelled_calls", 0) == 0
      assert getattr(app.state.test_state.runner, "_disconnected", False) is False
      assert app.state.test_state.disconnect_hook_calls == 0

      await _expire_session_and_shutdown_bus(app, session_info["session_id"])
      assert provider.close_calls >= 1
      assert getattr(app.state.test_state.runner, "cancelled_calls", 0) == 1
      assert getattr(app.state.test_state.runner, "_disconnected", False) is True

  _run(case())


def test_completed_grace_allows_new_post_with_real_uvicorn(make_test_app) -> None:
  async def case() -> None:
    uvicorn = pytest.importorskip("uvicorn")
    app = make_test_app(
      provider=_CompletingProvider(),
      runner_class=_ObservedAgentRunner,
      attach_disconnect_handler=False,
    )
    try:
      port = _find_free_port()
    except PermissionError as exc:
      pytest.skip(f"loopback sockets are unavailable in this environment: {exc}")
    config = uvicorn.Config(
      app,
      host="127.0.0.1",
      port=port,
      log_level="error",
      access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
      await _wait_for(lambda: bool(server.started), timeout=5.0, interval=0.01)

      async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=5.0) as client:
        session_info = await _init_session(client)

        async with client.stream(
          "POST",
          "/api/chat",
          headers={"Authorization": f"Bearer {session_info['session_token']}"},
          json=_chat_payload(),
        ) as response:
          assert response.status_code == 200
          events = await _collect_sse_events(response)
          assert any(event.get("type") == "stream_complete" for event in events)

        started = time.perf_counter()
        while True:
          async with client.stream(
            "POST",
            "/api/chat",
            headers={"Authorization": f"Bearer {session_info['session_token']}"},
            json=_chat_payload(),
          ) as response:
            if response.status_code == 200:
              break
            assert response.status_code == 409
          elapsed = time.perf_counter() - started
          if elapsed >= 2.0:
            raise AssertionError("Expected reconnect to succeed within 2s against real uvicorn")
          await asyncio.sleep(0.05)

        assert time.perf_counter() - started < 2.0
        runtime = app.state.test_state.runtime
        assert runtime is not None
        assert callable(runtime.disconnect_handler)
        assert app.state.test_state.disconnect_hook_calls == 0

    finally:
      server.should_exit = True
      thread.join(timeout=5.0)
      if thread.is_alive():
        server.force_exit = True
        thread.join(timeout=5.0)
      assert not thread.is_alive()

  _run(case())


def test_second_request_after_subscriber_disconnect_gets_409(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        await _read_sse_event(response)

      await _wait_for(
        lambda: session.active_turn is not None and session.active_turn.is_running and not session.active_turn.subscribers,
        timeout=2.0,
      )

      started = time.perf_counter()
      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 409
      assert time.perf_counter() - started < 3.0
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_concurrent_request_still_gets_409(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider())

    async with (
      httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as first_client,
      httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as second_client,
    ):
      session_info = await _init_session(first_client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with first_client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        await _read_sse_event(response)

        conflict = await second_client.post(
          "/api/chat",
          headers={"Authorization": f"Bearer {session_info['session_token']}"},
          json=_chat_payload(),
        )
        assert conflict.status_code == 409

      await _wait_for(
        lambda: session.active_turn is not None and session.active_turn.is_running and not session.active_turn.subscribers,
        timeout=2.0,
      )
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_disconnect_does_not_emit_stream_retry(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        await _read_sse_event(response)

      await _wait_for(
        lambda: session.active_turn is not None and session.active_turn.is_running and not session.active_turn.subscribers,
        timeout=2.0,
      )

      event_types = [entry.event.get("type") for entry in app.state.test_state.event_log.entries]
      assert "stream_retry" not in event_types
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_normal_stream_completion_unchanged(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_CompletingProvider(text="done"))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        events = await _collect_sse_events(response)

      texts = "".join(event.get("text", "") for event in events if event.get("type") == "text_delta")
      event_types = [event.get("type") for event in events]
      assert texts == "done"
      assert "stream_complete" in event_types
      assert "stream_retry" not in event_types

  _run(case())


def test_normalizer_purpose_is_admitted_on_chat(
  make_test_app,
) -> None:
  async def case() -> None:
    provider = _ToolCaptureCompletingProvider()
    app = make_test_app(provider=provider)

    async with httpx.AsyncClient(
      transport=httpx.ASGITransport(app=app),
      base_url="http://test",
    ) as client:
      init_response = await client.post(
        "/api/chat/init",
        json={
          "api_key": "gateway-key",
          "user_id": "alice",
          "context": {"purpose": "normalizer"},
        },
      )
      assert init_response.status_code == 200, init_response.text
      session_info = init_response.json()
      session = app.state.auth.session_store.get_session(
        session_info["session_id"]
      )
      assert session is not None
      assert session.purpose is None
      assert app.state.test_state.runtime is None
      assert provider.tool_names == []

      payload = _chat_payload()
      payload["context"]["purpose"] = "normalizer"

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=payload,
      ) as response:
        assert response.status_code == 200
        events = await _collect_sse_events(response)

    assert "stream_complete" in [event.get("type") for event in events]
    assert session.purpose == "normalizer"

  _run(case())


def test_chat_stream_emits_wire_envelope(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_CompletingProvider(text="done"))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        payload = await _read_sse_payload(response)

      assert payload["seq"] == 1
      assert payload["session_id"] == session_info["session_id"]
      assert payload["schema_version"] == 1
      assert payload["event"]["type"] == "text_delta"
      assert payload["event"]["text"] == "done"

  _run(case())


def test_subscribe_replays_active_turn_events(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        first_payload = await _read_sse_payload(response)
        assert first_payload["seq"] == 1
        assert first_payload["event"]["type"] == "text_delta"

      async with client.stream(
        "GET",
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq=0",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
      ) as subscriber_response:
        assert subscriber_response.status_code == 200
        replayed_payload = await _read_sse_payload(subscriber_response)

      assert replayed_payload["seq"] == 1
      assert replayed_payload["session_id"] == session_info["session_id"]
      assert replayed_payload["schema_version"] == 1
      assert replayed_payload["event"]["type"] == "text_delta"
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_subscribe_live_fanout_keeps_post_and_subscriber_connected(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        post_payload = await _read_sse_payload(response)
        assert post_payload["seq"] == 1

        async with client.stream(
          "GET",
          f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq=0",
          headers={"Authorization": f"Bearer {session_info['session_token']}"},
        ) as subscriber_response:
          assert subscriber_response.status_code == 200
          await _wait_for(
            lambda: session.active_turn is not None and len(session.active_turn.subscribers) == 2,
            timeout=1.0,
          )
          subscriber_payload = await _read_sse_payload(subscriber_response)

      assert subscriber_payload["seq"] == post_payload["seq"]
      assert subscriber_payload["event"]["type"] == post_payload["event"]["type"]
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_slow_subscriber_pump_is_flow_controlled_through_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
  async def case() -> None:
    monkeypatch.setattr(gateway_server, "_STREAM_SUBSCRIBER_QUEUE_MAX", 1)
    event_log = EventLog(session_id="sess-slow")
    event_log.append({"type": "text_delta", "text": "one"})
    event_log.append({"type": "text_delta", "text": "two"})
    event_log.append({"type": "stream_complete", "terminal_disposition": "completed"})
    active_turn = SessionStream(event_log=event_log, runner_task=None)

    subscriber = gateway_server._register_stream_subscriber(
      active_turn,
      after_seq=0,
      client_label="slow",
    )

    # The pump waits on the full queue instead of dropping the subscriber.
    await asyncio.sleep(0.05)
    assert subscriber.pump_task is not None and not subscriber.pump_task.done()

    first = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
    assert (first.seq, first.event["text"]) == (1, "one")
    second = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
    assert (second.seq, second.event["text"]) == (2, "two")
    third = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
    assert (third.seq, third.event["type"]) == (3, "stream_complete")
    assert await asyncio.wait_for(subscriber.queue.get(), timeout=1.0) is gateway_server._STREAM_SUBSCRIBER_DONE

    await asyncio.wait_for(subscriber.pump_task, timeout=1.0)
    await gateway_server._cleanup_stream_subscriber(active_turn, subscriber.subscriber_id)

  _run(case())


_NVDA_SESSION_ID = "sess_0fe7f8faf35648baaade82d44984381e"
_NVDA_TOTAL_ENTRIES = 646_255
_NVDA_AFTER_SEQ = 187_720


def _nvda_event_log() -> EventLog:
  """The NVDA B turn's log: seq == journal line number, 646,255 entries ending in `stream_complete`.

  Every entry is a light placeholder except the terminal `stream_complete`, which the
  subscriber pump treats identically to the recorded journal's lines.
  """
  real_events: dict[int, dict[str, Any]] = {
    _NVDA_TOTAL_ENTRIES: {"type": "stream_complete", "terminal_disposition": "completed"}
  }
  interior = {"type": "thinking_delta", "text": "x"}
  event_log = EventLog(session_id=_NVDA_SESSION_ID)
  event_log._entries = [
    LogEntry(seq=seq, timestamp=0.0, event=real_events.get(seq, interior))
    for seq in range(1, _NVDA_TOTAL_ENTRIES + 1)
  ]
  event_log._next_seq = _NVDA_TOTAL_ENTRIES + 1
  event_log._has_terminal = True
  event_log._closed = True
  return event_log


def test_nvda_journal_late_subscriber_after_seq_187720_replays_backlog_to_stream_complete() -> None:
  async def case() -> None:
    active_turn = SessionStream(event_log=_nvda_event_log(), runner_task=None)
    subscriber = gateway_server._register_stream_subscriber(
      active_turn,
      after_seq=_NVDA_AFTER_SEQ,
      client_label="late-reconnect",
    )
    assert subscriber.queue.maxsize == 256

    async def drain() -> list[LogEntry]:
      edges: list[LogEntry] = []
      delivered = 0
      while True:
        item = await subscriber.queue.get()
        if item is gateway_server._STREAM_SUBSCRIBER_DONE:
          return edges
        delivered += 1
        assert item.seq == _NVDA_AFTER_SEQ + delivered
        if delivered <= 3 or item.seq >= _NVDA_TOTAL_ENTRIES - 10:
          edges.append(item)
        elif item.seq in (_NVDA_AFTER_SEQ + 256, _NVDA_AFTER_SEQ + 257):
          edges.append(item)

    edges = await asyncio.wait_for(drain(), timeout=120.0)
    assert subscriber.pump_task is not None
    await asyncio.wait_for(subscriber.pump_task, timeout=5.0)
    await gateway_server._cleanup_stream_subscriber(active_turn, subscriber.subscriber_id)

    assert edges[0].seq == _NVDA_AFTER_SEQ + 1
    assert {entry.seq for entry in edges} >= {_NVDA_AFTER_SEQ + 256, _NVDA_AFTER_SEQ + 257}
    last = edges[-1]
    assert last.seq == _NVDA_TOTAL_ENTRIES
    assert last.event["type"] == "stream_complete"
    assert last.event["terminal_disposition"] == "completed"
    assert last.seq - _NVDA_AFTER_SEQ == 458_535

  _run(case())


def test_clear_active_turn_during_backlog_drain_preserves_inflight_subscriber_through_stream_complete(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def case() -> None:
    monkeypatch.setattr(gateway_server, "_STREAM_SUBSCRIBER_QUEUE_MAX", 2)
    event_log = EventLog(session_id="sess-grace")
    for index in range(6):
      event_log.append({"type": "text_delta", "text": f"t{index + 1}"})
    event_log.append({"type": "stream_complete", "terminal_disposition": "completed"})
    event_log.close()
    active_turn = SessionStream(event_log=event_log, runner_task=None)
    session = GatewaySession(
      session_id="sess-grace",
      api_key_hash="hash",
      created_at=1,
      expires_at=2,
      user_id="alice",
    )
    res = session.reserve_turn("chat")
    assert isinstance(res, SlotReservedOutcome)
    session.attach_turn(res.claim, active_turn)

    subscriber = gateway_server._register_stream_subscriber(
      active_turn,
      after_seq=0,
      client_label="mid-drain",
    )
    assert subscriber.queue.maxsize == 2

    first = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
    second = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
    assert (first.seq, second.seq) == (1, 2)
    # The pump is parked on the full queue, mid-backlog, when the turn finishes.
    await asyncio.sleep(0.05)
    assert subscriber.pump_task is not None and not subscriber.pump_task.done()

    chat_helpers.finish_attached_turn(session, active_turn)

    assert session.active_turn is None
    assert session.last_replayable_turn is active_turn
    assert not subscriber.pump_task.done()

    drained: list[LogEntry] = []
    while True:
      item = await asyncio.wait_for(subscriber.queue.get(), timeout=1.0)
      if item is gateway_server._STREAM_SUBSCRIBER_DONE:
        break
      drained.append(item)

    assert [entry.seq for entry in drained] == [3, 4, 5, 6, 7]
    assert [entry.event["type"] for entry in drained[:-1]] == ["text_delta"] * 4
    assert drained[-1].event["type"] == "stream_complete"
    await asyncio.wait_for(subscriber.pump_task, timeout=1.0)
    await gateway_server._cleanup_stream_subscriber(active_turn, subscriber.subscriber_id)

  _run(case())


async def _next_sse_payload(lines: AsyncIterator[str]) -> dict[str, Any]:
  async for line in lines:
    if line.startswith("data: "):
      return json.loads(line[6:])
  raise AssertionError("Expected at least one SSE payload")


async def _drain_sse_payloads(lines: AsyncIterator[str]) -> list[dict[str, Any]]:
  return [json.loads(line[6:]) async for line in lines if line.startswith("data: ")]


async def _subscribe_payloads(
  client: httpx.AsyncClient,
  headers: Mapping[str, str],
  session_id: str,
  after_seq: int,
) -> list[dict[str, Any]]:
  async with client.stream(
    "GET",
    f"/api/chat/subscribe?session_id={session_id}&after_seq={after_seq}",
    headers=headers,
  ) as response:
    assert response.status_code == 200
    # A stream that loops on `:keepalive` instead of ending trips this timeout.
    return await asyncio.wait_for(_drain_sse_payloads(response.aiter_lines()), timeout=5.0)


def _assert_interrupted_terminal(payloads: list[dict[str, Any]]) -> None:
  types = [payload["event"]["type"] for payload in payloads]
  assert "interrupted" in types
  assert types[-1] == "stream_complete"
  assert payloads[-1]["event"]["terminal_disposition"] == "interrupted"
  seqs = [payload["seq"] for payload in payloads]
  assert seqs == sorted(set(seqs))


def test_explicit_cancel_delivers_terminal_to_attached_and_late_subscribers(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}

      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        lines = response.aiter_lines()
        first = await _next_sse_payload(lines)
        assert (first["seq"], first["event"]["type"]) == (1, "text_delta")
        active_turn = session.active_turn
        assert active_turn is not None

        cancel_response = await client.post(
          "/api/chat/cancel",
          headers=headers,
          json={"session_id": session_info["session_id"]},
        )
        assert cancel_response.status_code == 200
        attached = await asyncio.wait_for(_drain_sse_payloads(lines), timeout=5.0)

      assert session.active_turn is None
      assert session.last_replayable_turn is active_turn
      _assert_interrupted_terminal(attached)

      late = await _subscribe_payloads(client, headers, session_info["session_id"], 1)
      _assert_interrupted_terminal(late)
      assert late[-1]["seq"] == attached[-1]["seq"]
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_session_expiry_delivers_terminal_to_attached_and_late_subscribers(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}

      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        lines = response.aiter_lines()
        first = await _next_sse_payload(lines)
        assert (first["seq"], first["event"]["type"]) == (1, "text_delta")
        active_turn = session.active_turn
        assert active_turn is not None

        await chat_helpers._cleanup_active_turn_on_expiry(session)
        attached = await asyncio.wait_for(_drain_sse_payloads(lines), timeout=5.0)

      assert session.active_turn is None
      assert session.last_replayable_turn is active_turn
      _assert_interrupted_terminal(attached)

      subscriber = gateway_server._register_stream_subscriber(
        active_turn,
        after_seq=1,
        client_label="late",
      )
      chunks: list[bytes] = []

      async def consume_late() -> None:
        async for chunk in gateway_server._stream_subscriber_sse(
          session=session,
          active_turn=active_turn,
          subscriber=subscriber,
          transcript_dir=None,
          channel=None,
          write_transcript=False,
          log=logging.getLogger("test.stream_lifecycle"),
        ):
          chunks.append(chunk)

      await asyncio.wait_for(consume_late(), timeout=5.0)
      late = [json.loads(chunk[len(b"data: "):]) for chunk in chunks if chunk.startswith(b"data: ")]
      _assert_interrupted_terminal(late)
      assert late[-1]["seq"] == attached[-1]["seq"]
      assert active_turn.subscribers == {}
      await app.state.user_event_bus.shutdown()

  _run(case())


def test_pump_exception_delivers_terminal_error_to_attached_and_late_subscribers(
  make_test_app, monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setattr(gateway_server, "_STREAM_SUBSCRIBER_KEEPALIVE_SECONDS", 0.05)
  real_pump = chat_helpers._pump_stream_subscriber
  pump_after_seqs: list[int] = []

  async def failing_first_pump(
    active_turn: SessionStream,
    subscriber: StreamSubscriber,
    after_seq: int,
    **kwargs: Any,
  ) -> None:
    pump_after_seqs.append(after_seq)
    if len(pump_after_seqs) > 1:
      await real_pump(active_turn, subscriber, after_seq, **kwargs)
      return
    async for entry in active_turn.event_log.iter_from(after_seq):
      await subscriber.queue.put(entry)
      if entry.seq == 1:
        raise RuntimeError("pump failure after seq 1")

  monkeypatch.setattr(chat_helpers, "_pump_stream_subscriber", failing_first_pump)

  async def case() -> None:
    app = make_test_app(provider=_HangingProvider(), runner_class=_ObservedAgentRunner)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}

      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        attached = await asyncio.wait_for(_drain_sse_payloads(response.aiter_lines()), timeout=5.0)

      active_turn = session.active_turn
      assert active_turn is not None
      assert [payload["event"]["type"] for payload in attached] == ["text_delta", "error"]
      assert attached[-1]["event"]["error"] == "pump failure after seq 1"
      assert active_turn.event_log.closed
      assert active_turn.event_log.entries[-1].event == {
        "type": "error",
        "error": "pump failure after seq 1",
      }

      late = await _subscribe_payloads(client, headers, session_info["session_id"], 1)
      assert [payload["event"]["type"] for payload in late] == ["error"]
      assert late[-1]["event"]["error"] == "pump failure after seq 1"
      assert late[-1]["seq"] == attached[-1]["seq"]
      assert pump_after_seqs == [0, 1]
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


class _BacklogProvider(_CompletingProvider):
  name = "backlog"

  def __init__(self, *, deltas: int = 700) -> None:
    super().__init__()
    self.deltas = deltas

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = client, params
    yield StreamEvent(type="message_start", input_tokens=1)
    for index in range(self.deltas):
      yield StreamEvent(type="text_delta", text=f"d{index} ")
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "backlog"})
    yield StreamEvent(type="usage_update", output_tokens=1)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


def test_subscribe_after_seq_replays_backlog_over_two_queues_to_stream_complete(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_BacklogProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}

      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        seen_seqs: list[int] = []
        async for line in response.aiter_lines():
          if line.startswith("data: "):
            seen_seqs.append(json.loads(line[6:])["seq"])
          if len(seen_seqs) == 2:
            break
      assert seen_seqs == [1, 2]

      await _wait_for(
        lambda: session.active_turn is None or session.active_turn.event_log.has_terminal,
        timeout=10.0,
      )
      async with client.stream(
        "GET",
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq=2",
        headers=headers,
      ) as subscriber_response:
        assert subscriber_response.status_code == 200
        replayed = [
          json.loads(line[6:])
          async for line in subscriber_response.aiter_lines()
          if line.startswith("data: ")
        ]

      seqs = [payload["seq"] for payload in replayed]
      delta_seqs = [payload["seq"] for payload in replayed if payload["event"]["type"] == "text_delta"]
      assert len(seqs) > 2 * gateway_server._STREAM_SUBSCRIBER_QUEUE_MAX
      assert delta_seqs == list(range(3, 701))
      assert seqs == sorted(set(seqs))
      assert replayed[-1]["event"]["type"] == "stream_complete"
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


class _CutAfterFrames(httpx.SyncByteStream):
  """A POST /chat body that ends in a read error after `frames` SSE data frames."""

  def __init__(self, inner: httpx.SyncByteStream, frames: int) -> None:
    self._inner = inner
    self._frames = frames

  def __iter__(self):
    buffer = b""
    delivered = 0
    for chunk in self._inner:
      buffer += chunk
      while b"\n\n" in buffer:
        frame, buffer = buffer.split(b"\n\n", 1)
        yield frame + b"\n\n"
        if frame.startswith(b"data: "):
          delivered += 1
        if delivered == self._frames:
          raise httpx.ReadError("stream cut for the test")

  def close(self) -> None:
    self._inner.close()


class _CuttingTransport(httpx.BaseTransport):
  def __init__(self, frames: int) -> None:
    self._inner = httpx.HTTPTransport()
    self._frames = frames
    self.subscribe_after_seqs: list[str] = []

  def handle_request(self, request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/chat/subscribe"):
      self.subscribe_after_seqs.append(request.url.params["after_seq"])
    response = self._inner.handle_request(request)
    if request.method == "POST" and request.url.path.endswith("/chat"):
      assert isinstance(response.stream, httpx.SyncByteStream)
      return httpx.Response(
        response.status_code,
        headers=response.headers,
        stream=_CutAfterFrames(response.stream, self._frames),
        extensions=response.extensions,
      )
    return response

  def close(self) -> None:
    self._inner.close()


def test_gateway_transport_reconnect_after_seq_2_receives_backlog_to_stream_complete(make_test_app) -> None:
  from agent_gateway_cli.transport import GatewayEndpoint, GatewayTransport, MemorySessionHolder

  uvicorn = pytest.importorskip("uvicorn")
  app = make_test_app(provider=_BacklogProvider())
  try:
    port = _find_free_port()
  except PermissionError as exc:
    pytest.skip(f"loopback sockets are unavailable in this environment: {exc}")
  server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False))
  server.install_signal_handlers = lambda: None
  thread = threading.Thread(target=server.run, daemon=True)
  thread.start()

  try:
    deadline = time.perf_counter() + 5.0
    while not server.started:
      assert time.perf_counter() < deadline, "uvicorn did not start"
      time.sleep(0.01)

    cutting = _CuttingTransport(frames=2)
    endpoint = GatewayEndpoint(
      base_url=f"http://127.0.0.1:{port}", api_key="gateway-key", channel=None, user_id="alice",
    )
    transport = GatewayTransport(
      endpoint=endpoint,
      http_transport=cutting,
      sleep_fn=lambda _seconds: None,
      reconnect_delays=(0.0,),
    )
    try:
      envelopes = [
        envelope
        for envelope in transport.stream_turn(MemorySessionHolder(), message="hello")
        if envelope.seq is not None
      ]
    finally:
      transport.close()

    seqs = [envelope.seq for envelope in envelopes if envelope.seq is not None]
    delta_seqs = [
      envelope.seq
      for envelope in envelopes
      if envelope.seq is not None and envelope.event["type"] == "text_delta"
    ]
    assert cutting.subscribe_after_seqs == ["2"]
    assert len(seqs) - 2 > 2 * gateway_server._STREAM_SUBSCRIBER_QUEUE_MAX
    assert delta_seqs == list(range(1, 701))
    assert seqs == sorted(set(seqs))
    assert envelopes[-1].event["type"] == "stream_complete"
  finally:
    server.should_exit = True
    thread.join(timeout=5.0)
    if thread.is_alive():
      server.force_exit = True
      thread.join(timeout=5.0)
    assert not thread.is_alive()


def test_subscribe_resume_cursor_replays_tail_through_terminal(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_CompletingProvider(text="done"))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        payloads = []
        async for line in response.aiter_lines():
          if line.startswith("data: "):
            payloads.append(json.loads(line[6:]))

      assert payloads[0]["seq"] == 1
      async with client.stream(
        "GET",
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq=1",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
      ) as subscriber_response:
        assert subscriber_response.status_code == 200
        replayed = []
        async for line in subscriber_response.aiter_lines():
          if line.startswith("data: "):
            replayed.append(json.loads(line[6:]))

      assert replayed
      assert all(payload["seq"] > 1 for payload in replayed)
      assert replayed[-1]["event"]["type"] in {"stream_complete", "error"}

  _run(case())


def test_subscribe_after_grace_clear_replays_completed_turn(make_test_app, monkeypatch: pytest.MonkeyPatch) -> None:
  # A client whose idle read tripped during the quiet tail reconnects after the
  # turn's grace clear (ETN :8253, 2026-10-13: turn 144 done 02:56:26Z, re-subscribe
  # 02:57:42Z met 404). The finished log still replays through its terminal.
  monkeypatch.setattr(chat_helpers, "_ACTIVE_TURN_GRACE_SECONDS", 0.05)
  async def case() -> None:
    app = make_test_app(provider=_CompletingProvider(text="done"))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        payloads = []
        async for line in response.aiter_lines():
          if line.startswith("data: "):
            payloads.append(json.loads(line[6:]))
      assert payloads[-1]["event"]["type"] == "stream_complete"
      last_seq = payloads[-1]["seq"]

      await _wait_for(lambda: session.active_turn is None, timeout=2.0)
      assert session.last_replayable_turn is not None

      async with client.stream(
        "GET",
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq={last_seq - 1}",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
      ) as subscriber_response:
        assert subscriber_response.status_code == 200
        replayed = []
        async for line in subscriber_response.aiter_lines():
          if line.startswith("data: "):
            replayed.append(json.loads(line[6:]))

      assert [payload["seq"] for payload in replayed] == [last_seq]
      assert replayed[-1]["event"]["type"] == "stream_complete"

      # The next turn's attach drops the parked one.
      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        async for _line in response.aiter_lines():
          pass

  _run(case())


def test_subscribe_persists_reconnected_tail_to_transcript(make_test_app, tmp_path: Path) -> None:
  async def case() -> None:
    provider = _ReleaseCompletingProvider(text="tail")
    app = make_test_app(provider=provider, transcript_dir=tmp_path)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        first_payload = await _read_sse_payload(response)

      assert first_payload["event"]["type"] == "text_delta"
      await _wait_for(
        lambda: session.active_turn is not None
        and session.active_turn.is_running
        and session.active_turn.subscribers == {},
        timeout=1.0,
      )

      provider.release.set()
      async with client.stream(
        "GET",
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq={first_payload['seq']}",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
      ) as subscriber_response:
        assert subscriber_response.status_code == 200
        replayed = await _collect_sse_events(subscriber_response)

      assert replayed[-1]["type"] in {"stream_complete", "error"}
      transcript_path = tmp_path / f"{session_info['session_id']}.jsonl"
      transcript_events = [json.loads(line) for line in transcript_path.read_text(encoding="utf-8").splitlines()]
      event_types = [event.get("type") for event in transcript_events]
      assert event_types.count("text_delta") == 1
      assert "turn_complete" in event_types
      assert "stream_complete" in event_types

  _run(case())


def test_subscribe_auth_and_no_active_turn_errors(make_test_app) -> None:
  async def case() -> None:
    app = make_test_app(provider=_CompletingProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      alice = await _init_session(client)
      bob_response = await client.post("/api/chat/init", json={"api_key": "gateway-key", "user_id": "bob"})
      assert bob_response.status_code == 200
      bob = bob_response.json()

      missing_auth = await client.get(f"/api/chat/subscribe?session_id={alice['session_id']}")
      assert missing_auth.status_code == 401

      wrong_user = await client.get(
        f"/api/chat/subscribe?session_id={alice['session_id']}",
        headers={"Authorization": f"Bearer {bob['session_token']}"},
      )
      assert wrong_user.status_code == 403

      no_active = await client.get(
        f"/api/chat/subscribe?session_id={alice['session_id']}",
        headers={"Authorization": f"Bearer {alice['session_token']}"},
      )
      assert no_active.status_code == 404

  _run(case())


def test_subscribe_uses_sse_comment_keepalive_without_event_log_heartbeat(make_test_app, monkeypatch: pytest.MonkeyPatch) -> None:
  async def case() -> None:
    monkeypatch.setattr(gateway_server, "_STREAM_SUBSCRIBER_KEEPALIVE_SECONDS", 0.01)
    app = make_test_app(provider=_HangingProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        first_payload = await _read_sse_payload(response)
        assert first_payload["seq"] == 1

      async with client.stream(
        "GET",
        f"/api/chat/subscribe?session_id={session_info['session_id']}&after_seq=1",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
      ) as subscriber_response:
        assert subscriber_response.status_code == 200
        async for line in subscriber_response.aiter_lines():
          if line == ":keepalive":
            break
        else:
          raise AssertionError("Expected keepalive comment")

      event_types = [entry.event.get("type") for entry in app.state.test_state.event_log.entries]
      assert "heartbeat" not in event_types
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_credential_rotation_retries_stream_with_new_auth_config(monkeypatch: pytest.MonkeyPatch) -> None:
  async def case() -> None:
    monkeypatch.setattr(
      runner_stream_turn,
      "TRANSPORT_RETRY_POLICY",
      dataclasses.replace(runner_stream_turn.TRANSPORT_RETRY_POLICY, base_delay_seconds=0.0),
    )
    provider = _CredentialFailureProvider()
    event_log = EventLog()
    _dispatcher_execution_1556 = _native_execution(
            provider,
            api_key="old-key",
          )
    runner = AgentRunner(
      event_log=event_log,
      dispatcher=ToolDispatcher(
        capability_bind=_dispatcher_execution_1556.bind,
        mcp_client=_null_mcp_client(),
        local_tool_handlers={},
        event_log=event_log,
        session_id="sess-refresh",
        run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
      ),
      session_id="sess-refresh",
      capability_execution=_dispatcher_execution_1556,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    )

    await runner.run(
      messages=[{"role": "user", "content": "hello"}],
      system_prompt="test",
    )

    events = [entry.event for entry in event_log.entries]
    assert provider.rotated_failures and provider.rotated_failures[0].kind == "rate_limit"
    assert provider.created_api_keys == ["old-key", "new-key"]
    assert any(event.get("type") == "credential_refreshed" for event in events)
    assert "".join(event.get("text", "") for event in events if event.get("type") == "text_delta") == "rotated"
    assert any(event.get("type") == "stream_complete" for event in events)

  _run(case())


def test_merge_refreshed_auth_config_preserves_runtime_controls_and_normalizes() -> None:
  merged = merge_refreshed_auth_config(
    {
      "auth_mode": " api ",
      "api_key": "old-key",
      "auth_token": "old-token",
      "provider": "anthropic",
      "max_tokens": 256,
    },
    {
      "auth_mode": "api",
      "api_key": "new-key",
      "auth_token": 123,
    },
  )

  assert merged == {
    "auth_mode": "api",
    "api_key": "new-key",
    "auth_token": "123",
    "provider": "anthropic",
    "max_tokens": 256,
  }


def test_merge_refreshed_auth_config_drops_selection_and_keeps_bound_values() -> None:
  merged = merge_refreshed_auth_config(
    {"api_key": "old-key", "provider": "anthropic", "max_tokens": 256},
    {
      "api_key": "new-key",
      "model_key": "anthropic.claude-opus-5",
      "provider": "openai",
      "max_tokens": 9,
    },
  )

  assert merged == {
    "api_key": "new-key",
    "auth_token": "",
    "auth_mode": "api",
    "provider": "anthropic",
    "max_tokens": 9,
  }


def test_runner_apply_refreshed_auth_config_updates_request_and_runner_config() -> None:
  event_log = EventLog()
  _dispatcher_execution_1625 = _native_execution(
        _CompletingProvider(),
        api_key="old-key",
      )
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=ToolDispatcher(
      capability_bind=_dispatcher_execution_1625.bind,
      mcp_client=_null_mcp_client(),
      local_tool_handlers={},
      event_log=event_log,
      session_id="sess-refresh",
      run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    ),
    session_id="sess-refresh",
    capability_execution=_dispatcher_execution_1625,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  request_config = {
    "api_key": "old-key",
    "auth_mode": "api",
    "provider": "complete",
    "max_tokens": 256,
    "billing_mode": "",
    "rate_table_version": None,
  }

  runner._apply_refreshed_auth_config(
    request_config,
    {
      "api_key": "new-key",
      "auth_mode": "api",
      "auth_token": "tok",
      "billing_mode": "metered",
      "rate_table_version": "2026-04-08",
    },
  )

  expected = {
    "auth_mode": "api",
    "api_key": "new-key",
    "auth_token": "tok",
    "provider": "complete",
    "max_tokens": 256,
    "billing_mode": "byok",
    "rate_table_version": "unknown",
  }
  assert request_config == {
    **expected,
    "model": "claude-sonnet-5",
    "effort": "none",
    "thinking_enabled_requested": False,
  }
  assert runner._auth_config == expected
  assert runner._billing_mode == "byok"
  assert runner._rate_table_version == "unknown"
  summary = _run(runner._aggregator.snapshot())
  assert summary.billing_mode == "byok"
  assert summary.rate_table_version == "unknown"


def test_normal_completion_creates_no_pending_disconnect_task(make_test_app, monkeypatch: pytest.MonkeyPatch) -> None:
  async def case() -> None:
    disconnect_tasks: list[asyncio.Task[Any]] = []
    original_create_task = gateway_server.asyncio.create_task

    def _record_create_task(coro, *args: Any, **kwargs: Any):
      task = original_create_task(coro, *args, **kwargs)
      coro_name = getattr(getattr(coro, "cr_code", None), "co_name", "")
      if coro_name == "_safe_fire_disconnect":
        disconnect_tasks.append(task)
      return task

    monkeypatch.setattr(gateway_server.asyncio, "create_task", _record_create_task)
    app = make_test_app(provider=_CompletingProvider())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        await _collect_sse_events(response)

      await asyncio.sleep(0)

      assert disconnect_tasks == []
      assert all(task.done() for task in disconnect_tasks)

  _run(case())


def test_sdk_runner_client_disconnect_keeps_turn_running(make_test_app, monkeypatch: pytest.MonkeyPatch) -> None:
  async def case() -> None:
    iterators: list[_HangingQueryIterator] = []

    def _iterator_factory(_prompt: str, _options: Any):
      iterator = _HangingQueryIterator()
      iterators.append(iterator)
      return iterator

    _install_fake_agent_sdk(monkeypatch, _iterator_factory)
    app = make_test_app(
      provider=None,
      runner_class=AgentSDKRunner,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        event = await _read_sse_event(response)
        assert event["type"] == "text_delta"

      elapsed = await _wait_for(
        lambda: session.active_turn is not None and session.active_turn.is_running and not session.active_turn.subscribers,
        timeout=2.0,
      )

      assert elapsed < 2.0
      assert session.turn_phase() != "idle"
      assert iterators and iterators[0].close_calls == 0

      await _expire_session_and_shutdown_bus(app, session_info["session_id"])
      assert iterators and iterators[0].close_calls >= 1

  _run(case())


def test_sdk_runner_second_request_after_disconnect_gets_409(make_test_app, monkeypatch: pytest.MonkeyPatch) -> None:
  async def case() -> None:
    def _iterator_factory(_prompt: str, _options: Any):
      return _HangingQueryIterator()

    _install_fake_agent_sdk(monkeypatch, _iterator_factory)
    app = make_test_app(
      provider=None,
      runner_class=AgentSDKRunner,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 200
        await _read_sse_event(response)

      await _wait_for(
        lambda: session.active_turn is not None and session.active_turn.is_running and not session.active_turn.subscribers,
        timeout=2.0,
      )

      started = time.perf_counter()
      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as response:
        assert response.status_code == 409
      assert time.perf_counter() - started < 3.0
      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


def test_tool_call_in_flight_disconnect_preserves_running_turn(make_test_app) -> None:
  async def case() -> None:
    dispatcher = _HangingDispatcher(cancel_delay=2.0)
    app = make_test_app(
      provider=_ToolCallProvider(),
      dispatcher=dispatcher,
      tool_definitions=[
        {
          "name": "hang_tool",
          "description": "Hang until cancelled",
          "input_schema": {"type": "object", "properties": {}},
        }
      ],
      tool_call_timeout=2.0,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      assert session is not None

      stream = client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      )
      response = await stream.__aenter__()
      assert response.status_code == 200
      event = await _read_until_event_type(response, "tool_call_start")
      assert event["type"] == "tool_call_start"

      disconnect_started = time.perf_counter()
      await stream.__aexit__(None, None, None)
      elapsed = time.perf_counter() - disconnect_started

      assert elapsed < 1.0
      assert dispatcher.cancelled_calls == 0
      assert session.turn_phase() != "idle"
      assert session.active_turn is not None
      assert session.active_turn.is_running
      assert session.active_turn.subscribers == {}

      async with client.stream(
        "POST",
        "/api/chat",
        headers={"Authorization": f"Bearer {session_info['session_token']}"},
        json=_chat_payload(),
      ) as retry_response:
        assert retry_response.status_code == 409

      await _expire_session_and_shutdown_bus(app, session_info["session_id"])
      assert dispatcher.cancelled_calls == 1
      assert session.turn_phase() == "idle"
      assert session.active_turn is None

  _run(case())


def _settling_session(*, terminal: bool) -> tuple[GatewaySession, Any, SessionStream]:
  event_log = EventLog(session_id="sess-settling")
  event_log.append({"type": "text_delta", "text": "answer"})
  if terminal:
    event_log.append({"type": "stream_complete", "usage": {}})
  active_turn = SessionStream(event_log=event_log, runner_task=None)
  session = GatewaySession(
    session_id="sess-settling",
    api_key_hash="hash",
    created_at=1,
    expires_at=3700,
    user_id="alice",
    owner_user_id="alice",
  )
  res = session.reserve_turn("chat")
  assert isinstance(res, SlotReservedOutcome)
  session.attach_turn(res.claim, active_turn)
  return session, res.claim, active_turn


def test_follow_up_waits_for_a_terminated_turn_to_release_the_session() -> None:
  # R1-08, 2026-09-17: the analyst's third question was refused with "a turn
  # is already running" and lost, because the heavy turn's teardown was still
  # running after its terminal event had already reached the client.
  async def case() -> None:
    session, claim, _active_turn = _settling_session(terminal=True)
    waiter = asyncio.ensure_future(
      chat_helpers.reserve_turn_with_settle_wait(session, kind="chat")
    )
    await asyncio.sleep(0)
    assert not waiter.done()

    session.finish_turn(claim)

    outcome = await asyncio.wait_for(waiter, timeout=1.0)
    assert isinstance(outcome, SlotReservedOutcome)

  _run(case())


def test_follow_up_does_not_wait_for_a_turn_that_is_still_answering() -> None:
  # No terminal event yet: the turn is genuinely running and admission still
  # refuses it rather than queueing behind it.
  async def case() -> None:
    session, _claim, _active_turn = _settling_session(terminal=False)

    outcome = await asyncio.wait_for(
      chat_helpers.reserve_turn_with_settle_wait(session, kind="chat"),
      timeout=1.0,
    )
    assert getattr(outcome, "phase", None) == "answering"

  _run(case())


def test_follow_up_reports_a_turn_that_never_releases_the_session(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def case() -> None:
    session, _claim, _active_turn = _settling_session(terminal=True)

    outcome = await chat_helpers.reserve_turn_with_settle_wait(
      session, kind="chat", timeout=0.05,
    )
    assert getattr(outcome, "phase", None) == "settling"

  _run(case())


class _HoldingAfterTerminalRunner(AgentRunner):
  """Keeps the session past its own terminal event, like a deferred drain."""

  holds: list[asyncio.Event] = []

  async def run(
    self,
    messages: list[dict[str, Any]],
    system_prompt: str | list[tuple[str, bool]] | None = None,
    *,
    resume_initial_messages=None,
  ) -> None:
    await super().run(
      messages=messages,
      system_prompt=system_prompt,
      resume_initial_messages=resume_initial_messages,
    )
    if type(self).holds:
      await type(self).holds.pop(0).wait()


def test_next_turn_streams_while_the_previous_turn_is_still_settling(
  make_test_app,
  tmp_path: Path,
) -> None:
  # CF-1, 2026-09-18: after a turn whose citation validation was still
  # draining, the next turn on that session streamed zero events and wrote
  # zero events to its session log while the run executed and was billed.
  async def case() -> None:
    drain = asyncio.Event()
    _HoldingAfterTerminalRunner.holds = [drain]
    app = make_test_app(
      provider=_CompletingProvider(text="answer"),
      runner_class=_HoldingAfterTerminalRunner,
      transcript_dir=tmp_path,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}

      first_events: list[dict[str, Any]] = []

      async def first_turn() -> None:
        async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as first:
          assert first.status_code == 200
          first_events.extend(await _collect_sse_events(first))

      # The chat log stays open past its terminal while the turn drains, so the
      # first response ends only when the turn does; the ASGI transport buffers
      # the whole body, so the terminal is observed on the session's log.
      first_task = asyncio.ensure_future(first_turn())
      session = None
      for _ in range(500):
        session = app.state.auth.session_store.get_session(session_info["session_id"])
        if session.active_turn is not None and session.active_turn.event_log.has_terminal:
          break
        await asyncio.sleep(0.01)
      assert session is not None and session.active_turn is not None
      assert session.active_turn.event_log.has_terminal
      assert not session.active_turn.settled.is_set()
      assert not first_task.done()

      second_status: list[int] = []
      second_events: list[dict[str, Any]] = []

      async def second_turn() -> None:
        async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as second:
          second_status.append(second.status_code)
          second_events.extend(await _collect_sse_events(second))

      follow_up = asyncio.ensure_future(second_turn())
      await asyncio.sleep(0.1)
      assert not follow_up.done(), "the follow-up answered before the previous turn released the session"

      drain.set()
      await asyncio.wait_for(asyncio.gather(first_task, follow_up), timeout=5.0)
      assert any(event.get("type") == "stream_complete" for event in first_events)

      assert second_status == [200]
      second_types = [event.get("type") for event in second_events]
      assert "text_delta" in second_types
      assert "stream_complete" in second_types

      transcript_path = tmp_path / f"{session_info['session_id']}.jsonl"
      transcript = [json.loads(line) for line in transcript_path.read_text(encoding="utf-8").splitlines()]
      transcript_types = [entry.get("type") for entry in transcript]
      assert transcript_types.count("chat_request") == 2
      assert transcript_types.count("stream_complete") == 2

      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())


class _TrailingRecordRunner(AgentRunner):
  """Writes a citation record after its terminal, like a late validation."""

  async def run(
    self,
    messages: list[dict[str, Any]],
    system_prompt: str | list[tuple[str, bool]] | None = None,
    *,
    resume_initial_messages=None,
  ) -> None:
    await super().run(
      messages=messages,
      system_prompt=system_prompt,
      resume_initial_messages=resume_initial_messages,
    )
    await asyncio.sleep(0.01)
    self._log.append({
      "type": "citation_validation",
      "schema_version": 1,
      "turn": 1,
      "violations": [],
      "violation_count": 0,
    })


def test_chat_record_after_terminal_reaches_stream_and_transcript(
  make_test_app,
  tmp_path: Path,
) -> None:
  async def case() -> None:
    app = make_test_app(
      provider=_CompletingProvider(text="answer"),
      runner_class=_TrailingRecordRunner,
      transcript_dir=tmp_path,
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
      session_info = await _init_session(client)
      headers = {"Authorization": f"Bearer {session_info['session_token']}"}
      async with client.stream("POST", "/api/chat", headers=headers, json=_chat_payload()) as response:
        assert response.status_code == 200
        events = await _collect_sse_events(response)

      stream_types = [event.get("type") for event in events]
      assert stream_types[-2:] == ["stream_complete", "citation_validation"]
      session = app.state.auth.session_store.get_session(session_info["session_id"])
      replayable = session.replayable_turn()
      assert replayable is not None
      assert replayable.event_log.closed is True

      transcript_path = tmp_path / f"{session_info['session_id']}.jsonl"
      transcript_types = [
        json.loads(line).get("type")
        for line in transcript_path.read_text(encoding="utf-8").splitlines()
      ]
      assert transcript_types[-2:] == ["stream_complete", "citation_validation"]

      await _expire_session_and_shutdown_bus(app, session_info["session_id"])

  _run(case())
