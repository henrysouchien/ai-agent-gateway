# ruff: noqa: E402

import asyncio
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from hank_model_transport.providers import CodexProvider
from model_authority.thinking import ThinkingLevel
import hank_model_transport.providers.codex_helpers as codex_helpers
from hank_model_transport.providers.codex import (
  CodexCredentialExpired,
  _ResponsesStreamState,
  _convert_messages,
  _convert_tools,
  _extract_account_id,
  _map_event,
  _parse_sse,
  _resolve_codex_url,
)
from hank_model_transport.providers.codex_helpers import (
  JWT_CLAIM_PATH,
  _encode_text_signature_v1,
)




def _fake_jwt(account_id: str) -> str:
  def _segment(value: dict) -> str:
    raw = json.dumps(value, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

  return ".".join(
    [
      _segment({"alg": "none", "typ": "JWT"}),
      _segment({JWT_CLAIM_PATH: {"chatgpt_account_id": account_id}}),
      "signature",
    ]
  )


def test_extract_account_id_reads_chatgpt_claim() -> None:
  token = _fake_jwt("acct_123")

  assert _extract_account_id(token) == "acct_123"


def test_extract_account_id_rejects_invalid_token() -> None:
  with pytest.raises(ValueError, match="Failed to extract accountId"):
    _extract_account_id("not-a-jwt")


def test_build_headers_uses_current_codex_subscription_identity() -> None:
  headers = codex_helpers._build_headers(None, None, "acct_123", "token")

  assert headers["originator"] == "codex_cli_rs"
  assert headers["User-Agent"] == "codex_cli_rs/0.144.0"
  assert headers["chatgpt-account-id"] == "acct_123"
  assert headers["OpenAI-Beta"] == "responses=experimental"


def test_build_headers_allows_explicit_identity_override() -> None:
  headers = codex_helpers._build_headers(
    {"originator": "configured", "User-Agent": "configured/1"},
    {"originator": "request", "User-Agent": "request/2"},
    "acct_123",
    "token",
  )

  assert headers["originator"] == "request"
  assert headers["User-Agent"] == "request/2"


def test_codex_has_active_credential_accepts_auth_token() -> None:
  provider = CodexProvider()

  assert provider.has_active_credential({"auth_mode": "oauth", "auth_token": _fake_jwt("acct_123")}) is True
  assert provider.has_active_credential({"auth_mode": "oauth", "auth_token": "   "}) is False


def test_codex_gpt56_sol_model_info_reads_authority_limits_and_rates() -> None:
  provider = CodexProvider()

  model_info = provider.get_model_info("gpt-5.6-sol")

  assert model_info.id == "gpt-5.6-sol"
  assert model_info.provider == "codex"
  assert model_info.context_window == 272_000
  assert model_info.input_cost_per_mtok == 4.00
  assert model_info.output_cost_per_mtok == 20.00
  assert model_info.supports_thinking is True
  assert model_info.supports_vision is True


@pytest.mark.parametrize(
  ("model_id", "context_window"),
  [
    ("gpt-6-astra", 272_000),
    ("gpt-6-sol", 200_000),
    ("gpt-5.6-terra", 272_000),
    ("gpt-5.6-sol", 272_000),
    ("gpt-5.6-luna", 272_000),
  ],
)
def test_codex_context_window_comes_from_the_authority_entry(model_id: str, context_window: int) -> None:
  provider = CodexProvider()

  assert provider.get_model_info(model_id).context_window == context_window


def test_codex_terra_effective_compaction_trigger_is_reachable() -> None:
  from agent_gateway.containment_settings import ContainmentSettings
  from agent_gateway.runner_limits import effective_compaction_trigger

  provider = CodexProvider()

  trigger = effective_compaction_trigger(
    160_000, provider.get_model_info("gpt-5.6-terra"), ContainmentSettings(),
  )

  assert trigger == 231_200


def test_codex_gpt56_sol_cost_estimation_is_non_zero() -> None:
  provider = CodexProvider()

  estimate = provider.estimate_cost("gpt-5.6-sol", 1_000, 500, cache_read_tokens=100)

  assert estimate.total > 0
  assert estimate.input_cost > 0
  assert estimate.output_cost > 0
  assert estimate.cache_read_cost > 0


@pytest.mark.parametrize(
  "model",
  [
    "gpt-5.9-experimental",
    "gpt-6-nova",
    # Listed by the authority for the openai.responses adapter only.
    "gpt-5.6",
  ],
)
def test_model_without_a_codex_authority_entry_is_refused(model: str) -> None:
  with pytest.raises(ValueError, match="admits no codex.responses entry"):
    CodexProvider().get_model_info(model)


def test_new_authority_entry_is_served_from_its_compat_alone(monkeypatch) -> None:
  # Adding a model is an authority data change: an entry with no gateway code
  # and no rate row is served, its limits and reasoning vocabulary read from compat.
  from gateway_test_support.model_defaults import compat_for_profile
  from model_authority.registry import ModelRegistryEntry, ProductModelRegistry
  from model_authority.schema import SCHEMA
  import hank_model_transport.providers.base as provider_base

  entry = ModelRegistryEntry(
    key="codex.gpt-5-7-sol",
    label="GPT-5.7 Sol",
    provider="codex",
    upstream_model="gpt-5.7-sol",
    adapter="codex.responses",
    protocol_profile="codex.reasoning",
    route="codex.chatgpt",
    lifecycle="active",
    capabilities={"session.driver": "user_selectable"},
    supported_efforts=frozenset({"none", "low", "medium", "high", "xhigh", "max"}),
    default_effort="medium",
    features=frozenset({"tools", "streaming"}),
    reported_identities=frozenset({"gpt-5.7-sol"}),
    compat=compat_for_profile("codex.reasoning"),
  )
  monkeypatch.setattr(
    provider_base,
    "INITIAL_MODEL_REGISTRY",
    ProductModelRegistry(schema=SCHEMA, revision="test", models={entry.key: entry}),
  )
  provider = CodexProvider()

  info = provider.get_model_info("gpt-5.7-sol")
  params = provider.build_request_params(
    model="gpt-5.7-sol",
    messages=[{"role": "user", "content": "hello"}],
    system_prompt="system",
    tools=[],
    max_tokens=1024,
    thinking_level=ThinkingLevel.XHIGH,
  )

  assert info.provider == "codex"
  assert info.supports_thinking is True
  assert info.supports_tool_use is True
  assert info.context_window == 200_000
  assert info.input_cost_per_mtok == info.output_cost_per_mtok == 0.0
  # The compat declares no reasoning summary, so only the effort is sent.
  assert params["reasoning"] == {"effort": "xhigh"}




def test_build_request_params_omits_unsupported_temperature() -> None:
  provider = CodexProvider()

  params = provider.build_request_params(
    model="gpt-5.6-sol",
    messages=[{"role": "user", "content": "hello"}],
    system_prompt="system",
    tools=[],
    max_tokens=1024,
    temperature=0.0,
  )

  assert "temperature" not in params


def test_build_request_params_preserves_reasoning_effort_clamps() -> None:
  provider = CodexProvider()

  sol_params = provider.build_request_params(
    model="gpt-5.6-sol",
    messages=[{"role": "user", "content": "hello"}],
    system_prompt="system",
    tools=[],
    max_tokens=1024,
    thinking_level=ThinkingLevel.MINIMAL,
  )
  astra_params = provider.build_request_params(
    model="gpt-6-astra",
    messages=[{"role": "user", "content": "hello"}],
    system_prompt="system",
    tools=[],
    max_tokens=1024,
    thinking_level=ThinkingLevel.NONE,
  )

  assert sol_params["reasoning"]["effort"] == "low"
  # gpt-6-astra cannot turn reasoning off: "none" clamps up to its lowest effort.
  assert astra_params["reasoning"]["effort"] == "low"


def test_resolve_codex_url_normalizes_backend_api_variants() -> None:
  assert _resolve_codex_url("https://chatgpt.com/backend-api") == "https://chatgpt.com/backend-api/codex/responses"
  assert _resolve_codex_url("https://chatgpt.com/backend-api/codex") == "https://chatgpt.com/backend-api/codex/responses"
  assert _resolve_codex_url("https://chatgpt.com/backend-api/codex/responses") == "https://chatgpt.com/backend-api/codex/responses"


def test_convert_tools_uses_gateway_input_schema_and_null_strict() -> None:
  converted = _convert_tools(
    [
      {
        "name": "read_file",
        "description": "Read a file",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
      }
    ],
    strict=None,
  )

  assert converted == [
    {
      "type": "function",
      "name": "read_file",
      "description": "Read a file",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
      "strict": None,
    }
  ]


def test_convert_messages_translates_same_model_assistant_text_and_tool_history() -> None:
  provider = CodexProvider()
  model_info = provider.get_model_info("gpt-5.6-luna")
  messages = [
    {
      "role": "assistant",
      "provider": "codex",
      "model": "gpt-5.6-luna",
      "content": [
        {
          "type": "thinking",
          "thinking": "",
          "thinkingSignature": json.dumps({"type": "reasoning", "id": "rs_1", "summary": []}),
        },
        {
          "type": "text",
          "text": "Plan complete.",
          "textSignature": _encode_text_signature_v1("msg_text", "final_answer"),
        },
        {
          "type": "tool_use",
          "id": "call_1|fc_item_1",
          "name": "read_file",
          "input": {"path": "README.md"},
        },
      ],
    },
    {
      "role": "user",
      "content": [
        {
          "type": "tool_result",
          "tool_use_id": "call_1|fc_item_1",
          "content": "{\"ok\": true}",
        }
      ],
    },
  ]

  converted = _convert_messages(messages, model_info)

  assert converted[0] == {"type": "reasoning", "id": "rs_1", "summary": []}
  assert converted[1] == {
    "type": "message",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Plan complete.", "annotations": []}],
    "status": "completed",
    "id": "msg_text",
    "phase": "final_answer",
  }
  assert converted[2] == {
    "type": "function_call",
    "call_id": "call_1",
    "id": "fc_item_1",
    "name": "read_file",
    "arguments": "{\"path\": \"README.md\"}",
  }
  assert converted[3] == {
    "type": "function_call_output",
    "call_id": "call_1",
    "output": "{\"ok\": true}",
  }


def test_normalize_messages_missing_tool_result_carries_native_error() -> None:
  provider = CodexProvider()
  model_info = provider.get_model_info("gpt-5.6-sol")
  messages = [
    {
      "role": "assistant",
      "content": [
        {"type": "tool_use", "id": "call_1", "name": "lookup", "input": {}},
      ],
    },
    {"role": "assistant", "content": [{"type": "text", "text": "continuing"}]},
  ]

  normalized = provider.normalize_messages(messages, model_info)
  result = normalized[1]["content"][0]
  assert result["is_error"] is True
  assert result["tool_name"] == "lookup"
  converted = _convert_messages(normalized, model_info)
  assert json.loads(converted[1]["output"]) == {
    "error": {
      "code": "missing_tool_result",
      "message": "No result provided",
      "data": {"next_call": None},
    },
  }


def test_normalize_messages_normalizes_cross_model_tool_ids() -> None:
  provider = CodexProvider()
  model_info = provider.get_model_info("gpt-5.6-sol")
  messages = [
    {
      "role": "assistant",
      "provider": "codex",
      "model": "gpt-5.1-codex-mini",
      "content": [
        {
          "type": "tool_use",
          "id": "call 1|bad item__",
          "name": "read_file",
          "input": {"path": "README.md"},
        }
      ],
    },
    {
      "role": "user",
      "content": [
        {
          "type": "tool_result",
          "tool_use_id": "call 1|bad item__",
          "content": "{\"ok\": true}",
        }
      ],
    },
  ]

  normalized = provider.normalize_messages(messages, model_info)
  assistant_block = normalized[0]["content"][0]
  tool_result_block = normalized[1]["content"][0]

  assert assistant_block["id"] == "call_1|fc_bad_item"
  assert tool_result_block["tool_use_id"] == "call_1|fc_bad_item"

  converted = _convert_messages(normalized, model_info)
  assert converted[0] == {
    "type": "function_call",
    "call_id": "call_1",
    "name": "read_file",
    "arguments": "{\"path\": \"README.md\"}",
  }
  assert converted[1] == {
    "type": "function_call_output",
    "call_id": "call_1",
    "output": "{\"ok\": true}",
  }


def test_parse_sse_and_map_event_translate_raw_responses_stream(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import agent_gateway.runner_tool_audit as runner_tool_audit

  monkeypatch.setattr(
    runner_tool_audit,
    "redact_tool_input_for_event",
    lambda *_args, **_kwargs: (_ for _ in ()).throw(
      AssertionError("provider mapper cannot own history redaction")
    ),
  )
  state = _ResponsesStreamState()
  payload = (
    'data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1","summary":[]}}\n\n'
    # Field set and shapes come from a real captured stream: part.added always carries an
    # empty text, part.done echoes the completed part, and the server's summary text never
    # carries a trailing separator -- which is why the durable rebuild uses "\n\n".join().
    'data: {"type":"response.reasoning_summary_part.added","item_id":"rs_1","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":""},"sequence_number":2}\n\n'
    'data: {"type":"response.reasoning_summary_text.delta","item_id":"rs_1","output_index":0,"summary_index":0,"delta":"thinking","sequence_number":3}\n\n'
    'data: {"type":"response.reasoning_summary_part.done","item_id":"rs_1","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":"thinking"},"sequence_number":4}\n\n'
    'data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"thinking"}]}}\n\n'
    'data: {"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}\n\n'
    'data: {"type":"response.content_part.added","part":{"type":"output_text","text":""}}\n\n'
    'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
    'data: {"type":"response.output_item.done","item":{"type":"message","id":"msg_1","phase":"final_answer","content":[{"type":"output_text","text":"hello"}]}}\n\n'
    'data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_item_1","call_id":"call_1","name":"lookup","arguments":""}}\n\n'
    'data: {"type":"response.function_call_arguments.delta","delta":"{\\"path\\":\\""}\n\n'
    'data: {"type":"response.function_call_arguments.delta","delta":"README.md\\"}"}\n\n'
    'data: {"type":"response.output_item.done","item":{"type":"function_call","id":"fc_item_1","call_id":"call_1","name":"lookup","arguments":"{\\"path\\":\\"README.md\\"}"}}\n\n'
    'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":2},"output_tokens":7,"output_tokens_details":{"reasoning_tokens":3}}}}\n\n'
  )

  parsed, rest = _parse_sse(payload)
  assert rest == ""

  events = []
  for item in parsed:
    events.extend(_map_event(item, state))

  # A single summary part yields ONE thinking_delta. The mapper used to emit a second
  # "\n\n" delta on part.done, which no "\n\n".join() rebuild ever produces.
  assert [event.type for event in events] == [
    "thinking_delta",
    "thinking_end",
    "text_delta",
    "text_end",
    "tool_use_start",
    "tool_use_delta",
    "tool_use_delta",
    "tool_use_end",
    "message_start",
    "usage_update",
    "message_end",
  ]

  # Select by type rather than index: a change in how many deltas a block emits should
  # not silently re-point every assertion below it at the wrong event.
  def _only(event_type: str):
    matches = [event for event in events if event.type == event_type]
    assert len(matches) == 1, f"expected exactly one {event_type}, got {len(matches)}"
    return matches[0]

  thinking_end = _only("thinking_end")
  assert thinking_end.thinking_text == "thinking"
  assert thinking_end.raw_block["thinkingSignature"] == json.dumps(
    {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "thinking"}]},
    separators=(",", ":"),
  )

  text_end = _only("text_end")
  assert text_end.text == "hello"
  assert text_end.raw_block["textSignature"] == _encode_text_signature_v1("msg_1", "final_answer")

  tool_use_end = _only("tool_use_end")
  assert tool_use_end.tool_id == "call_1|fc_item_1"
  assert tool_use_end.tool_name == "lookup"
  assert tool_use_end.tool_input == {"path": "README.md"}
  assert tool_use_end.raw_block["input"] == {"path": "README.md"}
  assert tool_use_end.tool_input_json == "{\"path\":\"README.md\"}"

  message_start = _only("message_start")
  assert message_start.input_tokens == 8
  assert message_start.cache_read_tokens == 2

  usage_update = _only("usage_update")
  assert usage_update.output_tokens == 7
  assert usage_update.reasoning_tokens == 3

  message_end = _only("message_end")
  assert message_end.stop_reason == "tool_use"
  assert message_end.request_input_tokens == 10


@pytest.mark.parametrize("terminal_type", ["response.done", "response.completed"])
@pytest.mark.parametrize(
  ("usage", "request_input_tokens", "billed_input", "cached"),
  [
    ({"input_tokens": 100, "input_tokens_details": {"cached_tokens": 25}}, 100, 75, 25),
    ({"input_tokens": 100}, 100, 100, 0),
    ({"input_tokens": 0}, 0, 0, 0),
    ({}, None, 0, 0),
    ({"input_tokens": None}, None, 0, 0),
    ({"input_tokens_details": {"cached_tokens": 25}}, None, 0, 25),
    (None, None, 0, 0),
  ],
)
def test_stream_reports_absolute_request_input_separately_from_billing(
  terminal_type: str,
  usage: dict[str, Any] | None,
  request_input_tokens: int | None,
  billed_input: int,
  cached: int,
) -> None:
  response: dict[str, Any] = {"status": "completed"}
  if usage is not None:
    response["usage"] = {**usage, "output_tokens": 7}
  payload = "data: " + json.dumps({"type": terminal_type, "response": response}) + "\n\n"

  def handle_request(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)

  async def collect():
    provider = CodexProvider()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
      provider._client_state[client] = {
        "token": _fake_jwt("acct_test"),
        "account_id": "acct_test",
        "endpoint_url": "https://codex.example/responses",
        "init_headers": {},
      }
      return [event async for event in provider.stream(client, {"model": "gpt-6-sol"})]

  events = asyncio.run(collect())
  assert [event.type for event in events] == ["message_start", "usage_update", "message_end"]
  assert (events[0].input_tokens, events[0].cache_read_tokens) == (billed_input, cached)
  assert events[1].output_tokens == (7 if usage is not None else 0)
  assert events[2].request_input_tokens == request_input_tokens
  assert events[2].stop_reason == "end_turn"


def test_normalize_messages_converts_compaction_to_text_and_truncates() -> None:
  provider = CodexProvider()
  model_info = provider.get_model_info("gpt-5.6-sol")
  messages = [
    {"role": "user", "content": "old history"},
    {
      "role": "assistant",
      "content": [
        {"type": "compaction", "content": "summary"},
        {"type": "text", "text": "answer"},
      ],
    },
    {"role": "user", "content": "next"},
  ]

  normalized = provider.normalize_messages(messages, model_info)

  assert len(normalized) == 2
  first_block = normalized[0]["content"][0]
  assert first_block["type"] == "text"
  assert "summary" in first_block["text"]
  assert not any(
    isinstance(block, dict) and block.get("type") == "compaction"
    for message in normalized
    if isinstance(content := message.get("content"), list)
    for block in content
  )


def _reasoning_events(part_texts: list[str], *, item_id: str = "rs_1", final_summary: Any = ...) -> list[dict[str, Any]]:
  """Build a protocol-shaped reasoning stream.

  Shapes follow a real captured stream: part.added carries an empty text, deltas carry the
  content, and the server's summary parts never end with a separator. Every part gets a
  .done -- INCLUDING the last one. Omitting the final .done is exactly what hid this defect
  in the openai twin of this mapper through a full review round, because the stray separator
  only lands after the final part.
  """
  events: list[dict[str, Any]] = [
    {"type": "response.output_item.added",
     "item": {"type": "reasoning", "id": item_id, "summary": [], "encrypted_content": "ENC"}},
  ]
  for index, text in enumerate(part_texts):
    events.append({"type": "response.reasoning_summary_part.added", "item_id": item_id,
                   "summary_index": index, "part": {"type": "summary_text", "text": ""}})
    events.append({"type": "response.reasoning_summary_text.delta", "item_id": item_id,
                   "summary_index": index, "delta": text})
    events.append({"type": "response.reasoning_summary_part.done", "item_id": item_id,
                   "summary_index": index, "part": {"type": "summary_text", "text": text}})
  done_item: dict[str, Any] = {"type": "reasoning", "id": item_id, "encrypted_content": "ENC"}
  if final_summary is ...:
    done_item["summary"] = [{"type": "summary_text", "text": text} for text in part_texts]
  elif final_summary is not None:
    done_item["summary"] = final_summary
  events.append({"type": "response.output_item.done", "item": done_item})
  return events


def _drive_thinking(events: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
  """Return one (streamed, durable, signature) triple per reasoning block.

  `streamed` is the concatenation of every thinking_delta -- exactly what a streaming client
  accumulates. `durable` is the thinking_end block a transcript persists. They are built by
  different code paths and must agree.
  """
  state = _ResponsesStreamState()
  blocks: list[tuple[str, str, str]] = []
  streamed: list[str] = []
  for raw in events:
    for mapped in _map_event(raw, state):
      if mapped.type == "thinking_delta":
        streamed.append(mapped.thinking_text or "")
      elif mapped.type == "thinking_end":
        blocks.append(("".join(streamed), mapped.thinking_text or "", mapped.signature or ""))
        streamed = []
  return blocks


def test_single_part_reasoning_summary_has_no_trailing_separator() -> None:
  (streamed, durable, _), = _drive_thinking(_reasoning_events(["only"]))
  assert streamed == durable == "only"


def test_multi_part_reasoning_summary_streams_what_it_persists() -> None:
  (streamed, durable, _), = _drive_thinking(_reasoning_events(["first", "second", "third"]))
  assert durable == "first\n\nsecond\n\nthird"
  assert streamed == durable


def test_consecutive_reasoning_items_start_without_a_leading_separator() -> None:
  """One response can carry several reasoning items -- a live capture showed six.

  Each output_item.added opens a fresh block, so the second item must not inherit a
  separator from the first.
  """
  events = _reasoning_events(["a1", "a2"], item_id="rs_1") + _reasoning_events(["b1", "b2"], item_id="rs_2")
  blocks = _drive_thinking(events)
  assert [durable for _, durable, _ in blocks] == ["a1\n\na2", "b1\n\nb2"]
  assert [streamed for streamed, _, _ in blocks] == [durable for _, durable, _ in blocks]


def test_reasoning_signature_replays_the_server_item_verbatim() -> None:
  """The signature is what same-model replay sends back to the model.

  It is serialized from the event's item, so the mapper's own text bookkeeping must never
  appear in it -- live traffic carries ~4KB of encrypted_content per reasoning item that has
  to survive byte for byte.
  """
  (_, _, signature), = _drive_thinking(_reasoning_events(["first", "second"]))
  replayed = json.loads(signature)
  assert [part["text"] for part in replayed["summary"]] == ["first", "second"]
  assert replayed["encrypted_content"] == "ENC"


def test_reasoning_without_a_final_summary_keeps_the_streamed_text() -> None:
  """The one path where this fix changes the DURABLE text, not just the stream.

  When the final item omits a summary list, finalization cannot rebuild and keeps whatever
  was accumulated. That text reaches the model again on cross-model replay, where
  normalize_messages converts a thinking block to plain assistant text -- so a stray trailing
  separator here would become model input, not just a display artifact.
  """
  (streamed, durable, _), = _drive_thinking(_reasoning_events(["first", "second"], final_summary=None))
  assert durable == "first\n\nsecond"
  assert streamed == durable


def _drive_tool_call(
  seeded_arguments: str,
  deltas: list[str],
  *,
  done_arguments: str | None = None,
) -> tuple[str, str]:
  """Return (streamed, durable) argument JSON for one function call.

  `done_arguments=None` omits the field from output_item.done, which forces finalization to
  fall back on the accumulator (`current_tool_json`) -- the only way to observe what the
  delta handler actually built.
  """
  state = _ResponsesStreamState()
  events: list[dict[str, Any]] = [
    {"type": "response.output_item.added",
     "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1",
              "name": "lookup", "arguments": seeded_arguments}},
  ]
  events.extend({"type": "response.function_call_arguments.delta", "delta": d} for d in deltas)
  done_item: dict[str, Any] = {"type": "function_call", "id": "fc_1", "call_id": "call_1",
                               "name": "lookup"}
  if done_arguments is not None:
    done_item["arguments"] = done_arguments
  events.append({"type": "response.output_item.done", "item": done_item})

  streamed: list[str] = []
  durable = ""
  for raw in events:
    for mapped in _map_event(raw, state):
      if mapped.type == "tool_use_delta":
        streamed.append(mapped.tool_input_json or "")
      elif mapped.type == "tool_use_end":
        durable = mapped.tool_input_json or ""
  return "".join(streamed), durable


def test_seeded_tool_arguments_are_replaced_by_authoritative_deltas() -> None:
  """A backend that seeds arguments AND repeats them as deltas must not double them.

  Pre-fix the seed stayed in the accumulator and the deltas appended to it, yielding
  '{"path":"README.md"}{"path":"README.md"}' -- which no longer parses as one object.
  Matches the guard openai_responses_helpers.py already carries.
  """
  streamed, durable = _drive_tool_call('{"path":"README.md"}', ['{"path":"', 'README.md"}'])
  assert durable == '{"path":"README.md"}'
  assert streamed == durable


def test_tool_arguments_without_deltas_keep_the_seeded_snapshot() -> None:
  """The guard must not clear the seed when no deltas ever arrive.

  This is the xAI shape -- complete call in output_item.added, no separate delta events --
  so a fix that reset the accumulator unconditionally would erase the arguments entirely.
  """
  _, durable = _drive_tool_call('{"path":"README.md"}', [])
  assert durable == '{"path":"README.md"}'


def test_authoritative_done_arguments_still_win_over_the_accumulator() -> None:
  """function_call_arguments.done overwrites whatever the deltas built."""
  state = _ResponsesStreamState()
  for raw in [
    {"type": "response.output_item.added",
     "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1",
              "name": "lookup", "arguments": ""}},
    {"type": "response.function_call_arguments.delta", "delta": '{"path":"tru'},
    {"type": "response.function_call_arguments.done", "arguments": '{"path":"truncated.md"}'},
    {"type": "response.output_item.done",
     "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup"}},
  ]:
    events = _map_event(raw, state)
  assert [e.tool_input_json for e in events if e.type == "tool_use_end"] == [
    '{"path":"truncated.md"}'
  ]


def test_consecutive_tool_calls_each_get_their_own_arguments() -> None:
  """Two calls on ONE state must not contaminate each other.

  Both calls carry a seed AND non-empty deltas -- that combination is what makes this test
  bite. What isolates the calls is the reset at call 2's output_item.added, NOT anything at
  finalization, which is why no reset lives there. Without that reset, call 1's flag survives,
  call 2 skips the replace branch, and its deltas concatenate onto its seed as
  '{"b":2}{"b":2}'. Reviews r1 and r2 both flagged weaker versions of this test: r1 for
  claiming to guard a finalization reset it never exercised, r2 for giving call 2 no deltas,
  which left the flag unread and the assertion vacuous.
  """
  state = _ResponsesStreamState()
  durable: list[str] = []
  for raw in [
    {"type": "response.output_item.added",
     "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1",
              "name": "lookup", "arguments": '{"a":1}'}},
    {"type": "response.function_call_arguments.delta", "delta": '{"a":'},
    {"type": "response.function_call_arguments.delta", "delta": '1}'},
    {"type": "response.output_item.done",
     "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup"}},
    {"type": "response.output_item.added",
     "item": {"type": "function_call", "id": "fc_2", "call_id": "call_2",
              "name": "lookup", "arguments": '{"b":2}'}},
    # Call 2 carries BOTH a seed and real deltas: that is what exercises the seed-site reset.
    # With call 1's flag still set, the replace branch is skipped and these concatenate onto
    # the seed as '{"b":2}{"b":2}'. (r2 caught the earlier version, which gave call 2 no
    # deltas and so never read the flag at all.)
    {"type": "response.function_call_arguments.delta", "delta": '{"b":'},
    {"type": "response.function_call_arguments.delta", "delta": '2}'},
    {"type": "response.output_item.done",
     "item": {"type": "function_call", "id": "fc_2", "call_id": "call_2", "name": "lookup"}},
  ]:
    durable.extend(e.tool_input_json or "" for e in _map_event(raw, state) if e.type == "tool_use_end")
  assert durable == ['{"a":1}', '{"b":2}']


def test_empty_argument_delta_does_not_discard_the_seeded_snapshot() -> None:
  """Over-correction guard: a zero-length delta must not wipe a valid seed.

  The replace-on-first-delta branch is gated on a non-empty delta. Without that gate an
  empty delta clears the snapshot, and a finalization that omits arguments then degrades the
  whole call to "{}" -- a regression the fix itself would have introduced. Review r1 caught
  this; the same gate was applied to the OpenAI twin, which had it too.
  """
  _, durable = _drive_tool_call('{"path":"README.md"}', [""])
  assert durable == '{"path":"README.md"}'


def test_finalized_arguments_survive_a_stale_completed_item() -> None:
  """The accumulator outranks output_item.done.arguments, and must keep doing so.

  function_call_arguments.done is the streaming contract's finalization event and writes
  through to the accumulator. Review r1 proposed reordering this to match the OpenAI mapper;
  review r2 refuted it with this case -- a stale item snapshot would silently replace
  explicitly finalized arguments. The mappers disagree here on purpose.
  """
  state = _ResponsesStreamState()
  durable: list[str] = []
  for raw in [
    {"type": "response.output_item.added",
     "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1",
              "name": "lookup", "arguments": ""}},
    {"type": "response.function_call_arguments.delta", "delta": '{"path":"README.md"}'},
    {"type": "response.function_call_arguments.done", "arguments": '{"path":"README.md"}'},
    {"type": "response.output_item.done",
     "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1",
              "name": "lookup", "arguments": '{"path":"READ"}'}},
  ]:
    durable.extend(e.tool_input_json or "" for e in _map_event(raw, state) if e.type == "tool_use_end")
  assert durable == ['{"path":"README.md"}']


def test_accumulator_reaches_finalization_when_the_item_omits_arguments() -> None:
  """Fallback path: nothing on the completed item -> use what the deltas built."""
  _, durable = _drive_tool_call("", ['{"path":"', 'README.md"}'])
  assert durable == '{"path":"README.md"}'


def test_stream_reports_response_diagnostics_and_keeps_reasoning_item_verbatim() -> None:
  """response.id / service_tier / reasoning_tokens / x-request-id / rate-limit headers reach the events.

  The reasoning item (encrypted_content + summary) must still land whole in thinking_end.
  """
  reasoning_item = {"type": "reasoning", "id": "rs_1", "encrypted_content": "ENC",
                    "summary": [{"type": "summary_text", "text": "weighed it"}]}
  stream_events: list[dict[str, Any]] = [
    {"type": "response.created", "response": {"id": "resp_abc", "model": "gpt-6-sol", "status": "in_progress"}},
    *_reasoning_events(["weighed it"]),
    {"type": "response.completed", "response": {
      "id": "resp_abc", "model": "gpt-6-sol", "status": "completed", "service_tier": "priority",
      "usage": {"input_tokens": 10, "output_tokens": 9, "output_tokens_details": {"reasoning_tokens": 5}},
    }},
  ]
  payload = "".join("data: " + json.dumps(item) + "\n\n" for item in stream_events)

  def handle_request(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={
      "content-type": "text/event-stream",
      "X-Request-Id": "req_123",
      "x-ratelimit-remaining-requests": "99",
      "x-ratelimit-reset-tokens": "1s",
      "retry-after": "3",
    }, content=payload)

  async def collect():
    provider = CodexProvider()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
      provider._client_state[client] = {
        "token": _fake_jwt("acct_test"),
        "account_id": "acct_test",
        "endpoint_url": "https://codex.example/responses",
        "init_headers": {},
      }
      return [event async for event in provider.stream(client, {"model": "gpt-6-sol"})]

  events = asyncio.run(collect())
  start = next(event for event in events if event.type == "message_start")
  end = next(event for event in events if event.type == "message_end")
  usage = next(event for event in events if event.type == "usage_update")
  thinking = next(event for event in events if event.type == "thinking_end")
  assert start.provider_response_id == "resp_abc"
  assert start.provider_request_id == "req_123"
  assert start.rate_limit == {
    "x-ratelimit-remaining-requests": "99",
    "x-ratelimit-reset-tokens": "1s",
    "retry-after": "3",
  }
  assert (end.provider_response_id, end.service_tier) == ("resp_abc", "priority")
  assert usage.reasoning_tokens == 5
  assert thinking.raw_block["thinking"] == "weighed it"
  assert json.loads(thinking.raw_block["signature"]) == reasoning_item


def test_stream_without_diagnostics_leaves_the_fields_unset() -> None:
  state = _ResponsesStreamState()
  events = _map_event({"type": "response.completed", "response": {"status": "completed"}}, state)
  start, _, end = events
  assert (start.provider_response_id, start.provider_request_id, start.rate_limit) == (None, None, None)
  assert (end.provider_response_id, end.service_tier) == (None, None)


def test_error_event_carries_its_own_error_code() -> None:
  with pytest.raises(RuntimeError, match="Codex error: limited") as caught:
    _map_event(
      {"type": "error", "code": "rate_limit_exceeded", "message": "limited"},
      _ResponsesStreamState(),
    )

  assert getattr(caught.value, "error_code", None) == "rate_limit_exceeded"


def test_response_failed_event_carries_its_own_error_code() -> None:
  with pytest.raises(RuntimeError, match="^failed$") as caught:
    _map_event(
      {"type": "response.failed", "response": {"error": {"code": "server_error", "message": "failed"}}},
      _ResponsesStreamState(),
    )

  assert getattr(caught.value, "error_code", None) == "server_error"


def _stream_status(status: int, body: dict[str, Any] | str) -> Exception:
  def handle_request(request: httpx.Request) -> httpx.Response:
    if isinstance(body, str):
      return httpx.Response(status, text=body, request=request)
    return httpx.Response(status, json=body, request=request)

  async def collect() -> None:
    provider = CodexProvider()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
      provider._client_state[client] = {
        "token": _fake_jwt("acct_test"),
        "account_id": "acct_test",
        "endpoint_url": "https://codex.example/responses",
        "init_headers": {},
      }
      async for _event in provider.stream(client, {"model": "gpt-6-astra"}):
        pass

  with pytest.raises(Exception) as caught:
    asyncio.run(collect())
  return caught.value


def test_expired_authentication_token_is_a_typed_credential_error() -> None:
  exc = _stream_status(401, {"error": {"message": "Provided authentication token is expired."}})

  assert isinstance(exc, CodexCredentialExpired)
  assert not isinstance(exc, httpx.HTTPStatusError)
  assert exc.status_code == 401
  provider = CodexProvider()
  failure = provider.classify_credential_failure(exc)
  assert failure is not None
  assert failure.kind == "auth"
  assert provider.is_retryable_error(exc) is False


def test_expired_authentication_token_with_signin_suffix_is_typed() -> None:
  exc = _stream_status(
    401,
    {"error": {"message": "Provided authentication token is expired. Please try signing in again."}},
  )

  assert isinstance(exc, CodexCredentialExpired)
  assert not isinstance(exc, httpx.HTTPStatusError)
  assert exc.status_code == 401

def test_a_different_codex_401_stays_a_raw_http_status_error() -> None:
  exc = _stream_status(401, {"error": {"message": "Incorrect API key provided"}})

  assert isinstance(exc, httpx.HTTPStatusError)
  assert not isinstance(exc, CodexCredentialExpired)


def test_usage_limit_reached_429_is_a_rate_limit_with_reset() -> None:
  exc = _stream_status(
    429,
    {
      "error": {
        "type": "usage_limit_reached",
        "message": "You have hit your ChatGPT usage limit",
        "resets_in_seconds": 373114,
      },
    },
  )
  before = time.time()
  failure = CodexProvider().classify_credential_failure(exc)

  assert failure is not None
  assert failure.kind == "rate_limit"
  assert failure.error_code == "usage_limit_reached"
  assert failure.status_code == 429
  assert failure.reset_at == pytest.approx(before + 373114, abs=2.0)


def test_usage_not_included_429_keeps_the_shared_verdict() -> None:
  exc = _stream_status(
    429,
    {"error": {"type": "usage_not_included", "message": "Your plan does not include this usage limit"}},
  )
  failure = CodexProvider().classify_credential_failure(exc)

  assert failure is not None
  assert failure.kind == "billing"
  assert failure.error_code == "usage_not_included"


@pytest.mark.parametrize(
  ("body", "expected_reset", "warning"),
  [
    ('{"error":{"resets_at":2000000000,"resets_in_seconds":60}}', 2000000000, None),
    ('{"error":{"resets_at":"private-invalid","resets_in_seconds":60}}', None, "malformed resets_at (type=str)"),
    ('{"error":{"resets_at":null}}', None, "malformed resets_at (type=NoneType)"),
    ('{"error":{"resets_at":"NaN","resets_in_seconds":60}}', None, "malformed resets_at (type=str)"),
    ('{"error":{"resets_at":"Infinity","resets_in_seconds":60}}', None, "malformed resets_at (type=str)"),
    ('{"error":{"resets_at":"-Infinity"}}', None, "malformed resets_at (type=str)"),
    ('not-json-private', None, "unreadable body"),
    ('{"error":{"resets_in_seconds":60}}', 1900000060, None),
    # An instant field never becomes a delay, and a delay field never a past reset.
    ('{"error":{"resets_at":60,"resets_in_seconds":60}}', None, "malformed resets_at (type=int)"),
    ('{"error":{"resets_at":0}}', None, "malformed resets_at (type=int)"),
    ('{"error":{"resets_at":-60}}', None, "malformed resets_at (type=int)"),
    ('{"error":{"resets_at":"2030-03-17T17:46:40Z"}}', 1900000000, None),
    ('{"error":{"resets_in_seconds":0}}', None, "malformed resets_in_seconds (type=int)"),
    ('{"error":{"resets_in_seconds":-3600}}', None, "malformed resets_in_seconds (type=int)"),
    ('{"error":{"resets_in_seconds":"private-invalid"}}', None, "malformed resets_in_seconds (type=str)"),
    ('{"error":{"resets_in_seconds":null}}', None, "malformed resets_in_seconds (type=NoneType)"),
    ('{"error":{}}', None, None),
  ],
)
def test_usage_limit_reset_metadata_preserves_verdict(body, expected_reset, warning, monkeypatch, caplog) -> None:
  from hank_model_transport.providers import codex_helpers

  monkeypatch.setattr(codex_helpers.time, "time", lambda: 1900000000)
  response = httpx.Response(
    429, text=body, request=httpx.Request("POST", "https://example.invalid"),
  )
  exc = httpx.HTTPStatusError("usage_limit_reached", request=response.request, response=response)
  setattr(exc, "error_code", "usage_limit_reached")
  with caplog.at_level("WARNING", logger="agent_gateway.providers.codex"):
    failure = CodexProvider().classify_credential_failure(exc)
  assert failure is not None
  assert failure.kind == "rate_limit"
  assert failure.status_code == 429
  assert failure.error_code == "usage_limit_reached"
  assert failure.reset_at == expected_reset
  if warning is None:
    assert not caplog.records
  else:
    assert len(caplog.records) == 1
    assert warning in caplog.records[0].getMessage()
    assert "private" not in caplog.text
