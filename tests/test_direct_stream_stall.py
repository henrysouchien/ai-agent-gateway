# ruff: noqa: E402
from __future__ import annotations

import asyncio
import importlib
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from hank_model_transport.capability_execution import BoundCapabilityExecution
from hank_model_transport.auth import ProviderCredentialFailure
from hank_model_transport.multi_user.billing import UsageEvent
from agent_gateway.provider_summarize import ProviderSummarizeResult, provider_summarize
from hank_model_transport.providers import CostEstimate, ModelInfo, ModelProvider, StreamEvent
from hank_model_transport.rate_limit import AnthropicTokenBucket
from hank_model_transport import streaming as runner_streaming
from hank_model_transport.send_prompt import send_prompt
from model_authority.bind import FailoverCapabilityBind
from model_authority.binding import CapabilityEffort
from gateway_test_support.capability_execution_test_support import stub_bound_capability_execution
from gateway_test_support.transport_runtime import TEST_SEND_PROMPT_RUNTIME

summary_module = importlib.import_module("agent_gateway.provider_summarize")


class _DirectStreamProvider(ModelProvider):
  name = "anthropic"

  def __init__(self, scenario: str) -> None:
    self.scenario = scenario
    self.client = object()
    self.closed_clients: list[Any] = []
    self.stream_closed = False
    self.stream_elapsed = 0.0
    self.heartbeat_count = 0
    self.provider_timeout = asyncio.TimeoutError("provider transport timeout")
    # A depleted local bucket. 300 rpm refills one request every 0.2s, longer
    # than the 0.05s stall timeout the tests install; 2000 rpm refills one every
    # 0.03s, shorter than it.
    self.bucket = AnthropicTokenBucket(
      rpm=2000 if scenario == "queued_then_delayed" else 300,
    )
    self.waited_seconds = 0.0

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return bool(config.get("api_key"))

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(
      id=model,
      provider=self.name,
      max_output_tokens=4096,
      supports_thinking=True,
    )

  def create_client(
    self, config: dict[str, Any], *, timeout: float | None = None,
  ) -> object:
    return self.client

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    assert self.stream_closed
    self.closed_clients.append(client)

  def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
    return kwargs

  def estimate_cost(
    self,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
  ) -> CostEstimate:
    return CostEstimate(total=0.0042)

  async def stream(self, client: Any, params: dict[str, Any]) -> AsyncIterator[StreamEvent]:
    started_at = time.monotonic()
    try:
      if self.scenario in {"queued", "queued_then_silent", "queued_then_delayed"}:
        # Request preparation can outlast a refill; queue from dispatch rather
        # than letting fixture construction consume the wait under test.
        self.bucket._rpm_tokens = 0.0
        self.bucket._last_refill = time.monotonic()
        self.waited_seconds = await self.bucket.acquire()
        if self.scenario == "queued_then_silent":
          await asyncio.Event().wait()
          return
        if self.scenario == "queued_then_delayed":
          # Peer silence after the queue (0.04s) is under the stall timeout,
          # but queue plus silence (~0.07s) is over it.
          await asyncio.sleep(0.04)
      if self.scenario == "silent":
        self.heartbeat_count += 1
        yield StreamEvent(type="heartbeat")
        await asyncio.Event().wait()
        return
      if self.scenario == "provider_timeout":
        raise self.provider_timeout
      yield StreamEvent(
        type="message_start",
        input_tokens=10,
        cache_read_tokens=2,
        cache_creation_tokens=3,
        provider_wait_ms=17,
        provider_reported_model=params["model"],
      )
      if self.scenario == "thinking":
        while True:
          await asyncio.sleep(0.005)
          yield StreamEvent(type="thinking_delta", thinking_text="still reasoning")
      if self.scenario in {"heartbeats", "ready_heartbeats"}:
        while True:
          if self.scenario == "heartbeats":
            await asyncio.sleep(0.005)
          self.heartbeat_count += 1
          yield StreamEvent(type="heartbeat")
      for text in "abcdefghij":
        await asyncio.sleep(0.01)
        yield StreamEvent(type="text_delta", text=text)
      yield StreamEvent(type="usage_update", output_tokens=4, reasoning_tokens=1)
      yield StreamEvent(type="message_end", stop_reason="end_turn")
    finally:
      self.stream_elapsed = time.monotonic() - started_at
      self.stream_closed = True


def _execution(
  provider: _DirectStreamProvider, effort: CapabilityEffort = "none",
) -> BoundCapabilityExecution:
  return stub_bound_capability_execution(
    provider=provider,
    model="claude-opus-5",
    effort=effort,
    auth_config={"max_tokens": 4096},
  )


async def _call_direct(
  consumer: str,
  execution: BoundCapabilityExecution,
  usage_events: list[UsageEvent],
  liveness: list[dict[str, Any]],
) -> ProviderSummarizeResult | str:
  if consumer == "summary":
    return await provider_summarize(
      capability_execution=execution,
      messages=[{"role": "user", "content": "summarize"}],
      system_prompt=None,
      max_tokens=4096,
      on_event=liveness.append,
    )
  return await send_prompt(
    "hello",
    runtime=TEST_SEND_PROMPT_RUNTIME,
    capability_execution=execution,
    user_id="alice",
    on_usage=usage_events.append,
    completion_record_root=None,
  )


@pytest.fixture
def small_stall_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(runner_streaming, "STREAM_STALL_TIMEOUT", 0.05)
  monkeypatch.setattr(runner_streaming, "STREAM_THINKING_STALL_TIMEOUT", 0.09)


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
@pytest.mark.parametrize("effort, stall_timeout", [("none", 0.05), ("high", 0.09)])
def test_direct_stream_silent_peer_bounds_blocked_next_event(
  consumer: str,
  effort: CapabilityEffort,
  stall_timeout: float,
  small_stall_timeouts: None,
) -> None:
  provider = _DirectStreamProvider("silent")
  usage_events: list[UsageEvent] = []
  liveness: list[dict[str, Any]] = []

  async def run() -> None:
    with pytest.raises(runner_streaming.StreamStallError) as caught:
      await asyncio.wait_for(
        _call_direct(consumer, _execution(provider, effort), usage_events, liveness),
        timeout=0.4,
      )
    assert "stall" in str(caught.value).lower()
    assert caught.value.stall_seconds >= stall_timeout

  asyncio.run(run())

  assert provider.heartbeat_count == 1
  assert provider.closed_clients == [provider.client]
  assert usage_events == []
  assert liveness == []


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
def test_direct_stream_sustained_progress_has_no_total_duration_cap(
  consumer: str,
  small_stall_timeouts: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setattr(summary_module, "STREAM_PROGRESS_LOG_INTERVAL", 0)
  provider = _DirectStreamProvider("progress")
  execution = _execution(provider)
  usage_events: list[UsageEvent] = []
  liveness: list[dict[str, Any]] = []

  async def run() -> ProviderSummarizeResult | str:
    return await _call_direct(consumer, execution, usage_events, liveness)

  result = asyncio.run(run())

  assert provider.stream_elapsed > runner_streaming.STREAM_STALL_TIMEOUT
  assert provider.closed_clients == [provider.client]
  if isinstance(result, ProviderSummarizeResult):
    assert result.text == "abcdefghij"
    assert result.usage["input_tokens"] == 10
    assert result.usage["output_tokens"] == 4
    assert result.usage["reasoning_tokens_observed"] == 1
    assert result.usage["cache_read_input_tokens"] == 2
    assert result.usage["cache_creation_input_tokens"] == 3
    assert result.usage["provider_wait_ms"] == 17
    assert result.usage["provider_reported_model"] == execution.bind.upstream_model
    assert result.usage["capability_bind"] == execution.bind.to_json()
    assert [event["events"] for event in liveness] == list(range(1, 14))
    assert all(event["type"] == "heartbeat" for event in liveness)
    assert usage_events == []
  else:
    assert result == "abcdefghij"
    assert len(usage_events) == 1
    usage = usage_events[0]
    assert usage.input_tokens == 10
    assert usage.output_tokens == 4
    assert usage.reasoning_tokens_observed == 1
    assert usage.cache_read_tokens == 2
    assert usage.cache_creation_tokens == 3
    assert usage.cost_usd == 0.0042
    assert usage.provider_reported_model == execution.bind.upstream_model
    assert usage.capability_bind == execution.bind.to_json()


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
@pytest.mark.parametrize("scenario", ["heartbeats", "ready_heartbeats"])
def test_direct_stream_heartbeats_after_start_do_not_reset_progress(
  consumer: str,
  scenario: str,
  small_stall_timeouts: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setattr(summary_module, "STREAM_PROGRESS_LOG_INTERVAL", 0)
  provider = _DirectStreamProvider(scenario)
  usage_events: list[UsageEvent] = []
  liveness: list[dict[str, Any]] = []

  async def run() -> None:
    with pytest.raises(runner_streaming.StreamStallError) as caught:
      await asyncio.wait_for(
        _call_direct(consumer, _execution(provider), usage_events, liveness),
        timeout=0.4,
      )
    assert "stall" in str(caught.value).lower()

  asyncio.run(run())

  assert provider.heartbeat_count >= 2
  assert provider.closed_clients == [provider.client]
  if consumer == "summary":
    assert len(liveness) == 1
    assert liveness[0]["events"] == 1
  else:
    assert len(usage_events) == 1
    assert usage_events[0].input_tokens == 10
    assert usage_events[0].output_tokens == 0


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
def test_direct_stream_thinking_deltas_do_not_reset_progress(
  consumer: str,
  small_stall_timeouts: None,
) -> None:
  provider = _DirectStreamProvider("thinking")

  async def run() -> None:
    with pytest.raises(runner_streaming.StreamStallError) as caught:
      await asyncio.wait_for(
        _call_direct(consumer, _execution(provider), [], []), timeout=0.4,
      )
    assert "stall" in str(caught.value).lower()

  asyncio.run(run())

  assert provider.closed_clients == [provider.client]

@pytest.mark.parametrize("consumer", ["summary", "prompt"])
def test_direct_stream_preserves_provider_timeout_error(
  consumer: str,
  small_stall_timeouts: None,
) -> None:
  provider = _DirectStreamProvider("provider_timeout")

  async def run() -> None:
    with pytest.raises(asyncio.TimeoutError) as caught:
      await _call_direct(consumer, _execution(provider), [], [])
    assert caught.value is provider.provider_timeout

  asyncio.run(run())

  assert provider.closed_clients == [provider.client]


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
def test_direct_stream_local_bucket_wait_is_not_a_stall(
  consumer: str,
  small_stall_timeouts: None,
) -> None:
  provider = _DirectStreamProvider("queued")
  usage_events: list[UsageEvent] = []

  async def run() -> ProviderSummarizeResult | str:
    return await asyncio.wait_for(
      _call_direct(consumer, _execution(provider), usage_events, []), timeout=1.0,
    )

  result = asyncio.run(run())

  assert provider.waited_seconds > runner_streaming.STREAM_STALL_TIMEOUT
  text = result.text if isinstance(result, ProviderSummarizeResult) else result
  assert text == "abcdefghij"
  assert provider.closed_clients == [provider.client]


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
def test_direct_stream_stall_clock_restarts_after_local_wait(
  consumer: str,
  small_stall_timeouts: None,
) -> None:
  provider = _DirectStreamProvider("queued_then_silent")

  async def run() -> None:
    with pytest.raises(runner_streaming.StreamStallError):
      await asyncio.wait_for(
        _call_direct(consumer, _execution(provider), [], []), timeout=1.0,
      )

  asyncio.run(run())

  assert provider.waited_seconds > runner_streaming.STREAM_STALL_TIMEOUT
  assert provider.closed_clients == [provider.client]


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
def test_direct_stream_peer_silence_counts_only_after_local_queue(
  consumer: str,
  small_stall_timeouts: None,
) -> None:
  provider = _DirectStreamProvider("queued_then_delayed")

  async def run() -> ProviderSummarizeResult | str:
    return await asyncio.wait_for(
      _call_direct(consumer, _execution(provider), [], []), timeout=1.0,
    )

  result = asyncio.run(run())

  assert provider.waited_seconds + 0.04 > runner_streaming.STREAM_STALL_TIMEOUT
  text = result.text if isinstance(result, ProviderSummarizeResult) else result
  assert text == "abcdefghij"


class _RotatingProvider(_DirectStreamProvider):
  """First client's stream stalls; the sibling credential's stream completes."""

  def __init__(self) -> None:
    super().__init__("silent")
    self.clients: list[Any] = []

  def create_client(
    self, config: dict[str, Any], *, timeout: float | None = None,
  ) -> object:
    client = {"api_key": config["api_key"]}
    self.clients.append(client)
    return client

  def classify_credential_failure(self, exc: Exception) -> ProviderCredentialFailure | None:
    if isinstance(exc, runner_streaming.StreamStallError):
      return ProviderCredentialFailure(provider=self.name, kind="transport")
    return None

  def next_credential(
    self, config: Any, failure: ProviderCredentialFailure,
  ) -> dict[str, Any] | None:
    if config["api_key"] == "key-1":
      return {**config, "api_key": "key-2"}
    return None

  async def stream(self, client: Any, params: dict[str, Any]) -> AsyncIterator[StreamEvent]:
    self.scenario = "silent" if client is self.clients[0] else "ok"
    async for event in super().stream(client, params):
      yield event


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
def test_direct_stream_stall_rotates_to_sibling_credential(
  consumer: str,
  small_stall_timeouts: None,
) -> None:
  provider = _RotatingProvider()
  execution = stub_bound_capability_execution(
    provider=provider,
    model="claude-opus-5",
    effort="none",
    auth_config={"max_tokens": 4096, "api_key": "key-1"},
  )

  async def run() -> ProviderSummarizeResult | str:
    return await asyncio.wait_for(
      _call_direct(consumer, execution, [], []), timeout=1.0,
    )

  result = asyncio.run(run())

  text = result.text if isinstance(result, ProviderSummarizeResult) else result
  assert text == "abcdefghij"
  assert [client["api_key"] for client in provider.clients] == ["key-1", "key-2"]
  assert provider.closed_clients == provider.clients


class _CyclingStallProvider(_RotatingProvider):
  """All credentials stall and next_credential cycles back to key-1."""

  def next_credential(
    self, config: Any, failure: ProviderCredentialFailure,
  ) -> dict[str, Any] | None:
    return {
      **config,
      "api_key": "key-2" if config["api_key"] == "key-1" else "key-1",
    }

  async def stream(self, client: Any, params: dict[str, Any]) -> AsyncIterator[StreamEvent]:
    self.scenario = "silent"
    async for event in _DirectStreamProvider.stream(self, client, params):
      yield event


@pytest.mark.parametrize("consumer", ["summary", "prompt"])
def test_direct_stream_stall_rotation_stops_on_credential_cycle(
  consumer: str,
  small_stall_timeouts: None,
) -> None:
  provider = _CyclingStallProvider()
  execution = stub_bound_capability_execution(
    provider=provider,
    model="claude-opus-5",
    effort="none",
    auth_config={"max_tokens": 4096, "api_key": "key-1"},
  )

  async def run() -> None:
    with pytest.raises(runner_streaming.StreamStallError):
      await asyncio.wait_for(
        _call_direct(consumer, execution, [], []), timeout=1.0,
      )

  asyncio.run(run())

  assert [client["api_key"] for client in provider.clients] == ["key-1", "key-2"]
  assert provider.closed_clients == provider.clients


def test_provider_summarize_failover_rebinds_effort_and_records_answer_attribution(
  small_stall_timeouts: None,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  primary_provider = _DirectStreamProvider("silent")
  failover_provider = _DirectStreamProvider("ok")
  failover_provider.name = "openai"
  seen_params: list[dict[str, Any]] = []
  original_build = failover_provider.build_request_params

  def record_params(**kwargs: Any) -> dict[str, Any]:
    built = original_build(**kwargs)
    seen_params.append(built)
    return built

  monkeypatch.setattr(failover_provider, "build_request_params", record_params)
  primary_execution = stub_bound_capability_execution(
    provider=primary_provider,
    model="claude-opus-5",
    effort="high",
    auth_config={"max_tokens": 4096, "api_key": "ant-key"},
  )
  base_failover = stub_bound_capability_execution(
    provider=failover_provider,
    model="gpt-6.1-sol",
    effort="none",
    auth_config={"max_tokens": 4096, "api_key": "oai-key"},
  )
  failover_bind = FailoverCapabilityBind.from_json({
    **base_failover.bind.to_json(),
    "failed_over_from": primary_execution.bind.model_key,
    "requested_role": "default",
  })
  failover_execution = replace(base_failover, bind=failover_bind)

  def fake_rotated_execution(
    current: BoundCapabilityExecution,
    exc: Exception,
    attempted: set[str] | None = None,
  ) -> BoundCapabilityExecution | None:
    _ = exc
    if current is primary_execution:
      if attempted is not None:
        attempted.add("oai-key")
      return failover_execution
    return None

  monkeypatch.setattr(summary_module, "rotated_execution", fake_rotated_execution)

  result = asyncio.run(
    provider_summarize(
      capability_execution=primary_execution,
      messages=[{"role": "user", "content": "summarize"}],
      system_prompt=None,
      max_tokens=4096,
    )
  )

  assert result.text == "abcdefghij"
  assert len(seen_params) == 1
  assert seen_params[0]["thinking_level"].value == "none"
  assert seen_params[0]["effort_resolution"].effective.value == "none"
  assert result.usage["capability_bind"] == failover_execution.bind.to_json()
  assert result.usage["tier"] == "failover"
  assert result.usage["failover_reason"] == "out_of_credit"
  assert result.usage["failed_over_from"] == primary_execution.bind.model_key
