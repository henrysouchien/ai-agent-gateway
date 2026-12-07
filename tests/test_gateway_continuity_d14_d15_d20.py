from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from agent_gateway import server_compaction
from agent_gateway.context_builder import SessionContextBuilder
from agent_gateway.runner_state import user_turn_message
from hank_model_transport.providers.anthropic import AnthropicProvider
from hank_model_transport.providers.base import (
  STOP_REASONS,
  StreamEvent,
  normalize_stop_reason,
)
from hank_model_transport.providers.tool_input import ToolInputParseError


class _FakeAsyncStream:
  def __init__(self, events: list[Any]) -> None:
    self._events = list(events)
    self.response = SimpleNamespace(headers={})

  async def __aenter__(self) -> "_FakeAsyncStream":
    return self

  async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
    return False

  def __aiter__(self) -> "_FakeAsyncStream":
    self._iter = iter(self._events)
    return self

  async def __anext__(self) -> Any:
    try:
      return next(self._iter)
    except StopIteration as exc:
      raise StopAsyncIteration from exc


class _FakeAnthropicClient:
  def __init__(self, events: list[Any]) -> None:
    self._events = events
    self.messages = SimpleNamespace(stream=self._stream)
    self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

  def _stream(self, **_: Any) -> _FakeAsyncStream:
    return _FakeAsyncStream(self._events)


def _anthropic_truncated_tool_events(stop_reason: str) -> list[Any]:
  return [
    SimpleNamespace(
      type="message_start",
      message=SimpleNamespace(
        id="msg_1",
        model="claude-sonnet-4-6",
        usage=SimpleNamespace(
          input_tokens=10,
          output_tokens=0,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
        ),
      ),
    ),
    SimpleNamespace(
      type="content_block_start",
      content_block=SimpleNamespace(
        type="tool_use",
        id="toolu_trunc_1",
        name="build_model",
      ),
    ),
    SimpleNamespace(
      type="content_block_delta",
      delta=SimpleNamespace(
        type="input_json_delta",
        partial_json='{"ticker": "AAPL", "period": "annu',
      ),
    ),
    SimpleNamespace(type="content_block_stop"),
    SimpleNamespace(
      type="message_delta",
      delta=SimpleNamespace(stop_reason=stop_reason, stop_details=None),
      usage=SimpleNamespace(
        input_tokens=10,
        output_tokens=100,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
      ),
    ),
  ]


def test_d14_anthropic_max_tokens_inside_tool_call_emits_truncated_event_and_max_tokens() -> None:
  provider = AnthropicProvider()
  client = _FakeAnthropicClient(_anthropic_truncated_tool_events("max_tokens"))

  async def _collect() -> list[StreamEvent]:
    return [ev async for ev in provider.stream(client, {"model": "claude-sonnet-4-6", "messages": []})]

  events = asyncio.run(_collect())
  types = [ev.type for ev in events]
  assert "tool_use_truncated" in types
  assert "tool_use_end" not in types
  truncated = next(ev for ev in events if ev.type == "tool_use_truncated")
  assert truncated.tool_id == "toolu_trunc_1"
  assert truncated.tool_name == "build_model"
  assert '{"ticker": "AAPL"' in truncated.tool_input_json
  end = next(ev for ev in events if ev.type == "message_end")
  assert end.stop_reason == "max_tokens"


def test_d14_anthropic_malformed_tool_call_on_tool_use_stop_still_raises() -> None:
  provider = AnthropicProvider()
  client = _FakeAnthropicClient(_anthropic_truncated_tool_events("tool_use"))

  async def _collect() -> list[StreamEvent]:
    return [ev async for ev in provider.stream(client, {"model": "claude-sonnet-4-6", "messages": []})]

  with pytest.raises(ToolInputParseError):
    asyncio.run(_collect())


def test_d15_normalize_stop_reason_closed_vocabulary() -> None:
  assert normalize_stop_reason("end_turn") == ("end_turn", None)
  assert normalize_stop_reason("stop_sequence") == ("end_turn", "stop_sequence")
  assert normalize_stop_reason("model_context_window_exceeded") == (
    "context_window_exceeded",
    "model_context_window_exceeded",
  )
  assert normalize_stop_reason("content_filter") == ("refusal", "content_filter")
  assert normalize_stop_reason("pause_turn") == ("pause_turn", None)
  assert normalize_stop_reason("compaction") == ("compaction", None)
  assert normalize_stop_reason("max_output_tokens") == ("max_tokens", "max_output_tokens")
  assert normalize_stop_reason("vendor_future_stop") == ("error", "vendor_future_stop")
  assert normalize_stop_reason("", saw_tool_use=False) == ("end_turn", None)
  assert normalize_stop_reason("", saw_tool_use=True) == ("tool_use", None)
  for raw in (
    "end_turn",
    "stop_sequence",
    "model_context_window_exceeded",
    "content_filter",
    "pause_turn",
    "compaction",
    "vendor_future_stop",
  ):
    mapped, _ = normalize_stop_reason(raw)
    assert mapped in STOP_REASONS


def test_d15_anthropic_normalizes_model_context_window_exceeded_and_stop_sequence() -> None:
  provider = AnthropicProvider()

  async def _end_event(raw_stop: str) -> StreamEvent:
    events_in = [
      SimpleNamespace(
        type="message_start",
        message=SimpleNamespace(
          id="msg_1",
          model="claude-sonnet-4-6",
          usage=SimpleNamespace(input_tokens=5, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0),
        ),
      ),
      SimpleNamespace(
        type="message_delta",
        delta=SimpleNamespace(stop_reason=raw_stop, stop_details=None),
        usage=None,
      ),
    ]
    client = _FakeAnthropicClient(events_in)
    events = [ev async for ev in provider.stream(client, {"model": "claude-sonnet-4-6", "messages": []})]
    return next(ev for ev in events if ev.type == "message_end")

  ctx_end = asyncio.run(_end_event("model_context_window_exceeded"))
  assert ctx_end.stop_reason == "context_window_exceeded"
  assert (ctx_end.stop_details or {}).get("raw_stop_reason") == "model_context_window_exceeded"

  seq_end = asyncio.run(_end_event("stop_sequence"))
  assert seq_end.stop_reason == "end_turn"
  assert (seq_end.stop_details or {}).get("raw_stop_reason") == "stop_sequence"


def test_d20_compaction_uses_typed_origin_ignoring_unprefixed_runner_nudges() -> None:
  messages = [
    {"role": "user", "content": "Build a full valuation model for MSFT", "origin": "client"},
    {"role": "assistant", "content": [{"type": "text", "text": "Drafting..."}]},
    user_turn_message("This run has not called fms_report_build_model yet."),
    {"role": "assistant", "content": [{"type": "text", "text": "Checking..."}]},
    user_turn_message("Restate ONLY the verified figures with citations."),
  ]
  assert messages[2]["origin"] == "runner"
  assert messages[4]["origin"] == "runner"
  assert server_compaction.is_runner_injected_user_message(messages[0]) is False
  assert server_compaction.is_runner_injected_user_message(messages[2]) is True
  assert server_compaction.is_runner_injected_user_message(messages[4]) is True
  assert server_compaction._latest_user_prompt_index(messages) == 0
  assert server_compaction._extract_root_deliverable(messages) == "Build a full valuation model for MSFT"


def test_d20_context_builder_preserves_durable_origin_and_marks_recap_runner() -> None:
  builder = SessionContextBuilder(SimpleNamespace())  # type: ignore[arg-type]
  client_msg = builder._entry_to_message(
    "user_message",
    {"type": "user_message", "content": "Analyze AAPL", "origin": "client"},
  )
  runner_msg = builder._entry_to_message(
    "user_message",
    {"type": "user_message", "content": "Continue from where you left off.", "origin": "runner"},
  )
  recap_msg = builder._entry_to_message(
    "session_recap",
    {"type": "session_recap", "summary": "done"},
  )
  assert isinstance(client_msg, dict) and client_msg.get("origin") == "client"
  assert isinstance(runner_msg, dict) and runner_msg.get("origin") == "runner"
  assert isinstance(recap_msg, dict) and recap_msg.get("origin") == "runner"


def test_d15_anthropic_clean_eof_without_terminal_stop_reason_fails_closed() -> None:
  events = [
    SimpleNamespace(
      type="message_start",
      message=SimpleNamespace(
        id="msg_eof",
        model="claude-sonnet-4-6",
        usage=SimpleNamespace(input_tokens=10, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0),
      ),
    ),
    SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type="text", text="")),
    SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="Partial analyst text")),
    SimpleNamespace(type="content_block_stop"),
    # Clean EOF with NO message_delta(stop_reason=...)
  ]
  provider = AnthropicProvider()

  async def _collect():
    return [ev async for ev in provider.stream(_FakeAnthropicClient(events), {"model": "claude-sonnet-4-6", "messages": []})]

  out = asyncio.run(_collect())
  end_ev = [e for e in out if e.type == "message_end"][-1]
  assert end_ev.stop_reason == "error"
  assert (end_ev.stop_details or {}).get("raw_stop_reason") == "missing_terminal_stop_reason"


def test_d14_openai_responses_incomplete_max_output_tokens_with_open_tool_emits_truncated() -> None:
  from hank_model_transport.providers import openai_responses_helpers as oai

  state = oai._ResponsesStreamState()
  state.current_block_type = "tool_use"
  state.current_item = {"type": "function_call", "call_id": "call_1", "id": "fc_1", "name": "build_model"}
  state.current_tool_json = '{"ticker":"CDNS","drivers":['

  events = oai.map_event(
    {
      "type": "response.incomplete",
      "response": {
        "id": "resp_1",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {"input_tokens": 50, "output_tokens": 100},
      },
    },
    state,
  )
  assert events[0].type == "tool_use_truncated"
  assert events[0].tool_name == "build_model"
  assert events[-1].type == "message_end"
  assert events[-1].stop_reason == "max_tokens"


def test_d15_codex_unknown_incomplete_reason_returns_error() -> None:
  from hank_model_transport.providers import codex_helpers

  assert codex_helpers._map_stop_reason(
    {"status": "incomplete", "incomplete_details": {"reason": "mystery_provider_stop"}},
    saw_tool_use=False,
  ) == "error"


def test_d18_sub_agent_skill_state_respects_verdict_echo_stop_on_staged() -> None:
  from agent_gateway import sub_agent_skill_state

  staged_stop = {
    "status": "staged",
    "gate_code": "PROCEED",
    "verdict_echo": {"verdict": "STOP"},
  }
  assert sub_agent_skill_state._door_refused(staged_stop) is True
  assert sub_agent_skill_state.terminal_fms_result_disposition(staged_stop) == "failure"


def test_d20_context_builder_marks_synthetic_terminal_result_runner() -> None:
  builder = SessionContextBuilder(SimpleNamespace())  # type: ignore[arg-type]
  groups = builder._entries_to_message_groups([
    SimpleNamespace(
      seq=1,
      event={
        "type": "tool_call_complete",
        "tool_call_id": "orphan_call_1",
        "tool_name": "lookup",
        "result": {"ok": True},
      },
    )  # type: ignore[list-item]
  ])
  replayed = [msg for group in groups for msg in group]
  assert len(replayed) == 1
  assert replayed[0]["role"] == "user"
  assert replayed[0].get("origin") == "runner"


def test_d15_anthropic_whitespace_only_stop_reason_fails_closed() -> None:
  events = [
    SimpleNamespace(
      type="message_start",
      message=SimpleNamespace(
        id="msg_ws",
        model="claude-sonnet-4-6",
        usage=SimpleNamespace(input_tokens=10, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0),
      ),
    ),
    SimpleNamespace(type="message_delta", delta=SimpleNamespace(stop_reason="   ", stop_details=None), usage=None),
  ]
  provider = AnthropicProvider()
  out = asyncio.run(
    (lambda: _collect_events(provider.stream(_FakeAnthropicClient(events), {"model": "claude-sonnet-4-6", "messages": []})))()
  )
  end_ev = [e for e in out if e.type == "message_end"][-1]
  assert end_ev.stop_reason == "error"
  assert (end_ev.stop_details or {}).get("raw_stop_reason") == "missing_terminal_stop_reason"


async def _collect_events(aiter: Any) -> list[Any]:
  return [ev async for ev in aiter]


def test_d14_codex_incomplete_max_output_tokens_with_open_tool_emits_truncated() -> None:
  from hank_model_transport.providers import codex_helpers

  state = codex_helpers._ResponsesStreamState()
  state.current_block_type = "tool_use"
  state.current_tool_id = "call_1|fc_1"
  state.current_tool_name = "build_model"
  state.current_tool_json = '{"ticker":"CDNS"'
  events = codex_helpers._map_event(
    {
      "type": "response.incomplete",
      "response": {
        "id": "resp_c1",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {"input_tokens": 20, "output_tokens": 50},
      },
    },
    state,
  )
  assert events[0].type == "tool_use_truncated"
  assert events[0].tool_name == "build_model"
  assert events[-1].type == "message_end"
  assert events[-1].stop_reason == "max_tokens"


def test_d18_sub_agent_skill_state_stop_never_weakened_by_insufficient_data_and_reports_effective_code() -> None:
  from agent_gateway import sub_agent_skill_state

  # Explicit STOP with echoed INSUFFICIENT_DATA must STILL be refused (Round 2 regression fix)
  stop_with_insuff = {
    "status": "staged",
    "gate_code": "STOP",
    "verdict_echo": {"verdict": "INSUFFICIENT_DATA"},
    "tool_name": "fms_propose_thesis",
  }
  assert sub_agent_skill_state._door_refused(stop_with_insuff) is True
  assert sub_agent_skill_state.terminal_fms_result_disposition(stop_with_insuff) == "failure"

  # Staged PROCEED with echoed STOP must report error code "STOP", never "PROCEED"
  proceed_with_stop = {
    "status": "staged",
    "gate_code": "PROCEED",
    "verdict_echo": {"verdict": "STOP"},
    "tool_name": "fms_propose_thesis",
  }
  cls = sub_agent_skill_state._door_result_classification(
    door_results=[proceed_with_stop], process_outcome="completed",
  )
  assert cls.succeeded is False
  assert cls.error is not None and cls.error["code"] == "STOP"
  assert "STOP" in cls.error["message"]


def test_d20_transcript_user_event_preserves_origin() -> None:
  from agent_gateway import transcript

  runner_msg = transcript._message_from_user_event({"content": "Continue.", "origin": "runner"})
  client_msg = transcript._message_from_user_event({"content": "Analyze CDNS", "origin": "client"})
  assert runner_msg.get("origin") == "runner"
  assert client_msg.get("origin") == "client"
