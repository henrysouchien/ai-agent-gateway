from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest

from agent_gateway.auth import AuthConfig
from hank_model_transport.auth import ProviderCredentialFailure
from hank_model_transport.providers import installed_adapter_route_support
from hank_model_transport.providers import base as provider_base
from hank_model_transport.providers.google_antigravity import GoogleAntigravityProvider
from hank_model_transport.providers.google import GoogleGenerateContentProvider
from hank_model_transport.providers.ollama_cloud import OllamaCloudProvider
from hank_model_transport.providers.ollama import OllamaLocalProvider
from gateway_test_support.model_defaults import compat_for_profile
from model_authority.capabilities import GATEWAY_EXECUTED_CAPABILITY_IDS
from model_authority.registry import ModelRegistryEntry, ProductModelRegistry
from model_authority.schema import SCHEMA
from model_authority.thinking import ThinkingLevel


_PROVIDERS = (
  GoogleAntigravityProvider,
  OllamaCloudProvider,
)

# One gateway-executed entry per installed subscription route. Protocol
# profiles are the ones each adapter declares; admission refuses any other
# combination.
_ADMITTED_ROUTES = (
  (
    "google_antigravity.gemini-fixture",
    "google_antigravity",
    "gemini-fixture",
    "google_antigravity.code_assist",
    "generate_content.standard",
    "google.antigravity",
  ),
  (
    "ollama_cloud.qwen-fixture",
    "ollama_cloud",
    "qwen-fixture",
    "ollama_cloud.chat_completions",
    "chat_completions.standard",
    "ollama.cloud",
  ),
)

_ANTIGRAVITY_MODEL = "gemini-fixture"
_OLLAMA_MODEL = "qwen-fixture"
_TOKEN = "test-token"
_PROJECT = "test-project"
_API_KEY = "test-api-key"
_TEXT = "hi"
_VISIBLE = "visible-answer"
_HIDDEN_THOUGHT = "hidden-thought"
_HIDDEN_REASON = "hidden-reason"
_TOP_THINKING = "top-thinking"
_TOP_REASONING = "top-reasoning"
_OUTPUT_CAP = 65_536
_ANTIGRAVITY_SSE_LINE = (
  'data: {"response": {"candidates": [{"content": {"parts": [{"text": "hi"}]}, '
  '"finishReason": "STOP"}]}}'
)


def _entry(
  key: str,
  provider: str,
  upstream: str,
  adapter: str,
  profile: str,
  route: str,
) -> ModelRegistryEntry:
  return ModelRegistryEntry(
    key=key,
    label=key,
    provider=provider,
    upstream_model=upstream,
    adapter=adapter,
    protocol_profile=profile,
    route=route,
    lifecycle="active",
    capabilities={"session.driver": "user_selectable"},
    supported_efforts=frozenset({"none"}),
    default_effort="none",
    features=frozenset({"streaming"}),
    reported_identities=frozenset({upstream}),
    compat=compat_for_profile(profile),
  )


def _registry() -> ProductModelRegistry:
  entries = [_entry(*row) for row in _ADMITTED_ROUTES]
  return ProductModelRegistry(
    schema=SCHEMA,
    revision="subscription-transport-test",
    models={entry.key: entry for entry in entries},
  )


def _json_error(message: str, **fields: str) -> bytes:
  return json.dumps({"error": {"message": message, **fields}}).encode()


def _sse(*events: dict[str, Any]) -> bytes:
  return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()


def _chat_sse(*events: dict[str, Any]) -> bytes:
  """A chat-completions body: the data frames, then the `[DONE]` sentinel that closes it."""
  return _sse(*events) + b"data: [DONE]\n\n"


def _active_config(provider_name: str) -> dict[str, object]:
  if provider_name == "google_antigravity":
    return {"auth_token": _TOKEN, "project_id": _PROJECT}
  if provider_name == "ollama_cloud":
    return {"api_key": _API_KEY}
  return {}


def _request_json(request: httpx.Request) -> dict[str, object]:
  parsed = json.loads(request.content)
  assert isinstance(parsed, dict)
  return {str(key): value for key, value in parsed.items()}


async def _stream_status(
  provider: Any,
  *,
  status: int,
  body: bytes,
  headers: dict[str, str] | None = None,
  model: str = _ANTIGRAVITY_MODEL,
  config: dict[str, object] | None = None,
) -> Exception:
  """The exception ``stream`` raises for a non-200, headers included."""

  def handle(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(status, headers=headers or {}, content=body)

  client_config: dict[str, object] = dict(config or _active_config(provider.name))
  client_config["_transport"] = httpx.MockTransport(handle)
  client = provider.create_client(client_config)
  try:
    stream = provider.stream(client, {"model": model})
    try:
      async for _event in stream:
        pass
    except Exception as exc:
      return exc
    raise AssertionError(f"{provider.name} stream did not raise for HTTP {status}")
  finally:
    await provider.close_client(client)


def _classify(provider_cls: type, **kwargs: Any) -> ProviderCredentialFailure | None:
  provider = provider_cls()
  exc = asyncio.run(_stream_status(provider, **kwargs))
  assert isinstance(exc, httpx.HTTPStatusError)
  return provider.classify_credential_failure(exc)


def test_fixture_routes_are_admitted() -> None:
  registry = _registry()
  supports = installed_adapter_route_support()
  registry.admit_adapter_support(
    supports,
    executed_capability_ids=GATEWAY_EXECUTED_CAPABILITY_IDS,
  )

  assert len(registry.models) == len(_ADMITTED_ROUTES)
  for entry in registry.models.values():
    support = supports[entry.adapter]
    assert support.supports(entry)
    assert entry.route in support.routes


@pytest.mark.parametrize(
  "body",
  [
    _json_error("slow down"),
    _json_error("Quota exceeded", status="RESOURCE_EXHAUSTED"),
  ],
  ids=["plain", "quota-exhausted"],
)
@pytest.mark.parametrize("provider_cls", _PROVIDERS, ids=["google_antigravity", "ollama_cloud"])
def test_429_is_rate_limit_with_retry_after(provider_cls: type, body: bytes) -> None:
  # "quota" / RESOURCE_EXHAUSTED is a billing word in the generic classifier.
  # On 429 it stays a rate limit, and Retry-After is the reset.
  before = time.time()
  failure = _classify(
    provider_cls,
    status=429,
    body=body,
    headers={"Retry-After": "30"},
  )

  assert failure is not None
  assert failure.kind == "rate_limit"
  assert failure.reset_at == pytest.approx(before + 30, abs=2)


@pytest.mark.parametrize("provider_cls", _PROVIDERS, ids=["google_antigravity", "ollama_cloud"])
def test_401_is_auth(provider_cls: type) -> None:
  failure = _classify(provider_cls, status=401, body=_json_error("invalid credential"))

  assert failure is not None
  assert failure.kind == "auth"


@pytest.mark.parametrize("provider_cls", _PROVIDERS, ids=["google_antigravity", "ollama_cloud"])
def test_403_is_billing(provider_cls: type) -> None:
  failure = _classify(provider_cls, status=403, body=_json_error("forbidden"))

  assert failure is not None
  assert failure.kind == "billing"


@pytest.mark.parametrize("provider_cls", _PROVIDERS, ids=["google_antigravity", "ollama_cloud"])
def test_400_is_not_a_credential_failure(provider_cls: type) -> None:
  # The phrase would be a rate limit on a 429. Status 400 is not a hop.
  failure = _classify(
    provider_cls,
    status=400,
    body=_json_error("too many requests", status="RESOURCE_EXHAUSTED"),
  )

  assert failure is None


@pytest.mark.parametrize(
  ("status", "retryable"),
  [(503, True), (429, False)],
  ids=["503", "429"],
)
@pytest.mark.parametrize("provider_cls", _PROVIDERS, ids=["google_antigravity", "ollama_cloud"])
def test_status_retryability(provider_cls: type, status: int, retryable: bool) -> None:
  provider = provider_cls()
  exc = asyncio.run(_stream_status(provider, status=status, body=_json_error("unavailable")))

  assert isinstance(exc, httpx.HTTPStatusError)
  assert provider.is_retryable_error(exc) is retryable


@pytest.mark.parametrize("provider_cls", _PROVIDERS, ids=["google_antigravity", "ollama_cloud"])
def test_connect_error_is_retryable(provider_cls: type) -> None:
  assert provider_cls().is_retryable_error(httpx.ConnectError("connection refused")) is True


_IN_BAND_400 = {"error": {"code": 400, "message": "Request contains an invalid argument.", "status": "INVALID_ARGUMENT"}}
_PROGRESS_CHUNK = {"response": {"candidates": [{"content": {"role": "model", "parts": [{"text": "partial"}]}}]}}


def test_antigravity_in_band_400_before_any_progress_is_the_request_answer() -> None:
  provider = GoogleAntigravityProvider()
  exc = asyncio.run(_stream_status(provider, status=200, body=_sse(_IN_BAND_400)))

  assert exc.__class__.__name__ == "_GeminiStatusError"
  assert provider.is_retryable_error(exc) is False


def test_antigravity_in_band_400_after_progress_is_a_dropped_attempt() -> None:
  # PAYC :8256 2026-10-13: 9.8 s of streamed thinking, then INVALID_ARGUMENT;
  # the byte-identical request replayed 200. The attempt is retried, not killed.
  provider = GoogleAntigravityProvider()
  exc = asyncio.run(_stream_status(provider, status=200, body=_sse(_PROGRESS_CHUNK, _IN_BAND_400)))

  assert exc.__class__.__name__ == "_GeminiStatusError"
  assert provider.is_retryable_error(exc) is True
  assert provider.classify_credential_failure(exc) is None


def test_antigravity_credential_requires_token_and_project() -> None:
  provider = GoogleAntigravityProvider()
  both: dict[str, object] = {"auth_token": _TOKEN, "project_id": _PROJECT}
  token_only: dict[str, object] = {"auth_token": _TOKEN}
  project_only: dict[str, object] = {"project_id": _PROJECT}
  blank_token: dict[str, object] = {"auth_token": "  ", "project_id": _PROJECT}
  blank_project: dict[str, object] = {"auth_token": _TOKEN, "project_id": "  "}

  assert provider.has_active_credential(both) is True
  assert provider.has_active_credential(token_only) is False
  assert provider.has_active_credential(project_only) is False
  assert provider.has_active_credential(blank_token) is False
  assert provider.has_active_credential(blank_project) is False
  assert provider.has_active_credential({}) is False


def test_ollama_cloud_credential_is_api_key() -> None:
  provider = OllamaCloudProvider()
  keyed: dict[str, object] = {"api_key": _API_KEY}
  blank: dict[str, object] = {"api_key": " "}
  other: dict[str, object] = {"auth_token": _TOKEN}

  assert provider.has_active_credential(keyed) is True
  assert provider.has_active_credential({}) is False
  assert provider.has_active_credential(blank) is False
  assert provider.has_active_credential(other) is False

@pytest.mark.parametrize("timeout", [None, 37.0, 420.0])
def test_ollama_cloud_client_preserves_callers_read_bound(timeout) -> None:
  client = OllamaCloudProvider().create_client({"api_key": _API_KEY}, timeout=timeout)
  try:
    assert client.timeout.read == timeout
  finally:
    asyncio.run(client.aclose())

@pytest.mark.parametrize("provider_cls", [OllamaLocalProvider, OllamaCloudProvider])
def test_ollama_stall_error_is_a_transport_failure(provider_cls) -> None:
  failure = provider_cls().classify_credential_failure(
    provider_base.StreamStallError(0.01),
  )

  assert failure is not None
  assert failure.kind == "transport"


def test_ollama_local_httpx_transport_error_keeps_retry_path_while_cloud_rotates() -> None:
  blip = httpx.ReadError("peer reset")
  assert OllamaLocalProvider().classify_credential_failure(blip) is None
  cloud_failure = OllamaCloudProvider().classify_credential_failure(blip)
  assert cloud_failure is not None
  assert cloud_failure.kind == "transport"

def test_antigravity_create_client_without_project_id_names_login() -> None:
  provider = GoogleAntigravityProvider()
  missing: dict[str, object] = {"auth_token": _TOKEN}
  blank: dict[str, object] = {"auth_token": _TOKEN, "project_id": "  "}

  for config in (missing, blank):
    with pytest.raises(RuntimeError, match="agent auth login"):
      provider.create_client(config)


def test_antigravity_stream_wire(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(provider_base, "INITIAL_MODEL_REGISTRY", _registry())
  seen: dict[str, httpx.Request] = {}

  def handle(request: httpx.Request) -> httpx.Response:
    seen["request"] = request
    return httpx.Response(
      200,
      headers={"content-type": "text/event-stream"},
      content=f"{_ANTIGRAVITY_SSE_LINE}\n\n".encode(),
    )

  async def collect() -> list[Any]:
    provider = GoogleAntigravityProvider()
    config: dict[str, object] = {
      "auth_token": _TOKEN,
      "project_id": _PROJECT,
      "_transport": httpx.MockTransport(handle),
    }
    client = provider.create_client(config)
    try:
      info = provider.get_model_info(_ANTIGRAVITY_MODEL)
      effort = provider.resolve_effort(
        requested=ThinkingLevel.NONE,
        model=_ANTIGRAVITY_MODEL,
        model_info=info,
        max_tokens=16,
      )
      params = provider.build_request_params(
        model=_ANTIGRAVITY_MODEL,
        messages=[{"role": "user", "content": "hello"}],
        system_prompt=None,
        tools=[],
        max_tokens=16,
        effort_resolution=effort,
      )
      return [event async for event in provider.stream(client, params)]
    finally:
      await provider.close_client(client)

  events = asyncio.run(collect())
  request = seen["request"]
  body = _request_json(request)
  inner = body["request"]

  assert request.method == "POST"
  assert request.url.path == "/v1internal:streamGenerateContent"
  assert request.url.params["alt"] == "sse"
  assert request.headers["authorization"] == f"Bearer {_TOKEN}"
  assert body["project"] == _PROJECT
  assert isinstance(inner, dict)
  assert "contents" in inner
  contents = inner["contents"]
  assert isinstance(contents, list) and contents
  assert "hello" in json.dumps(contents)
  assert any(
    event.type in {"text_delta", "text_end"} and event.text == _TEXT
    for event in events
  )
  assert any(
    event.type == "message_end" and event.stop_reason == "end_turn"
    for event in events
  )


def test_ollama_cloud_stream_wire(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(provider_base, "INITIAL_MODEL_REGISTRY", _registry())
  seen: dict[str, httpx.Request] = {}

  def handle(request: httpx.Request) -> httpx.Response:
    seen["request"] = request
    return httpx.Response(
      200,
      headers={"content-type": "text/event-stream"},
      content=_chat_sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
    )

  async def collect() -> None:
    provider = OllamaCloudProvider()
    config: dict[str, object] = {
      "api_key": _API_KEY,
      "_transport": httpx.MockTransport(handle),
    }
    client = provider.create_client(config)
    try:
      info = provider.get_model_info(_OLLAMA_MODEL)
      effort = provider.resolve_effort(
        requested=ThinkingLevel.NONE,
        model=_OLLAMA_MODEL,
        model_info=info,
        max_tokens=16,
      )
      params = provider.build_request_params(
        model=_OLLAMA_MODEL,
        messages=[
          {"role": "user", "content": "hello"},
          {
            "role": "assistant",
            "content": [
              {"type": "thinking", "thinking": _HIDDEN_THOUGHT},
              {"type": "reasoning", "text": _HIDDEN_REASON},
              {"type": "text", "text": _VISIBLE},
            ],
            "thinking": _TOP_THINKING,
            "reasoning": _TOP_REASONING,
            "reasoning_content": _HIDDEN_REASON,
          },
          {"role": "user", "content": "continue"},
        ],
        system_prompt=None,
        tools=[],
        max_tokens=_OUTPUT_CAP + 4096,
        effort_resolution=effort,
      )
      async for _event in provider.stream(client, params):
        pass
    finally:
      await provider.close_client(client)

  asyncio.run(collect())
  request = seen["request"]
  body = _request_json(request)
  raw = request.content.decode()
  messages = body["messages"]

  assert request.method == "POST"
  assert request.url.path == "/v1/chat/completions"
  assert request.headers["authorization"] == f"Bearer {_API_KEY}"
  assert isinstance(messages, list)
  for message in messages:
    assert isinstance(message, dict)
    assert "thinking" not in message
    assert "reasoning" not in message
    assert "reasoning_content" not in message
  # Omitted, not demoted into content. A strip that only drops the key still
  # fails if the thinking text is copied onto the wire.
  assert _HIDDEN_THOUGHT not in raw
  assert _HIDDEN_REASON not in raw
  assert _TOP_THINKING not in raw
  assert _TOP_REASONING not in raw
  assert _VISIBLE in raw
  assert body["max_completion_tokens"] == _OUTPUT_CAP


@pytest.mark.parametrize("provider", ["google_antigravity", "ollama_cloud"])
def test_auth_config_accepts_provider(provider: str) -> None:
  config = AuthConfig.from_dict({"provider": provider, "billing_mode": "byok"})

  assert config.provider == provider


def test_antigravity_tool_schemas_are_reduced_to_the_wire_subset() -> None:
  """Code Assist 400s on `$defs`/`$ref`, list `type`, `const`,
  `exclusiveMinimum` and `uniqueItems` (live 2026-10-11, 31 violations over
  11 tools). The adapter inlines refs and drops what the Schema proto has no
  field for, instead of passing `input_schema` through."""
  from hank_model_transport.providers.google_antigravity import _convert_tools

  tools = [{
    "name": "probe",
    "description": "probe tool",
    "input_schema": {
      "$defs": {
        "Item": {"type": "object", "properties": {"id": {"type": "string"}}},
      },
      "type": "object",
      "properties": {
        "item": {"$ref": "#/$defs/Item"},
        "maybe": {"type": ["string", "null"]},
        "mode": {"const": "fast", "exclusiveMinimum": 0, "uniqueItems": True},
        "flag": {"const": True, "type": "boolean"},
        "level": {"enum": ["low", 3]},
      },
      "required": ["item"],
    },
  }]

  (block,) = _convert_tools(tools)
  (declaration,) = block["functionDeclarations"]
  parameters = declaration["parameters"]
  dumped = json.dumps(parameters)

  assert "$defs" not in dumped
  assert "$ref" not in dumped
  assert "exclusiveMinimum" not in dumped
  assert "uniqueItems" not in dumped
  assert parameters["properties"]["item"] == {
    "type": "object",
    "properties": {"id": {"type": "string"}},
  }
  assert parameters["properties"]["maybe"] == {"type": "string", "nullable": True}
  assert parameters["properties"]["mode"] == {"enum": ["fast"]}
  # The wire's enum is strings only: a boolean const keeps its type and loses
  # the enum, and a mixed enum keeps its strings.
  assert parameters["properties"]["flag"] == {"type": "boolean"}
  assert parameters["properties"]["level"] == {"enum": ["low"]}
  assert parameters["required"] == ["item"]


def test_both_gemini_adapters_reduce_the_fms_persist_shape_to_the_wire_subset() -> None:
  """Live 2026-10-12: Code Assist 400'd on ``patternProperties`` from the
  fms_persist forecast-set declarations eleven turns in, after the first
  sanitizer landed. The shape below is that declaration's period map
  (api/agent/shared/tool_defs/fms_persist.py ``_FORECAST_SET_*``), inlined so the
  package test runs without the product checkout. Both google.generate_content
  adapters share one reducer, so the public wire cannot regress separately."""
  from hank_model_transport.providers import google as google_public
  from hank_model_transport.providers.google_tool_schema import WIRE_DROPPED_SCHEMA_KEYS
  from hank_model_transport.providers.google_antigravity import _convert_tools as antigravity_convert

  period_map = {
    "type": "object",
    "patternProperties": {
      r"^[12][0-9]{3}$": {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "minItems": 1,
      },
    },
    "additionalProperties": False,
    "minProperties": 1,
  }
  tools = [{
    "name": "fms_set_forecast",
    "description": "persist a forecast set",
    "input_schema": {
      "type": "object",
      "properties": {
        "values": period_map,
        "refs": {"$ref": "#/$defs/Map"},
        "critical_factors_ref": {
          "type": "object",
          "required": ["artifact_id", "content_sha256"],
          "additionalProperties": True,
        },
      },
      "$defs": {"Map": period_map},
      "required": ["values", "undeclared_prop"],
    },
  }]

  def _keys(node: Any, found: set[str]) -> None:
    if isinstance(node, dict):
      for key, value in node.items():
        found.add(key)
        _keys(value, found)
    elif isinstance(node, list):
      for value in node:
        _keys(value, found)

  for convert in (google_public._convert_tools, antigravity_convert):
    (block,) = convert(tools)
    (declaration,) = block["functionDeclarations"]
    seen: set[str] = set()
    _keys(declaration["parameters"], seen)
    offenders = seen & (WIRE_DROPPED_SCHEMA_KEYS | {"$ref", "const"})
    assert not offenders, f"{convert.__module__} leaves wire-rejected keys: {sorted(offenders)}"
    # The meaningful shape survives: the period map is still a typed object
    # whose array item type is intact.
    refs = declaration["parameters"]["properties"]["refs"]
    assert refs["type"] == "object"
    assert refs["minProperties"] == 1
    assert declaration["parameters"]["required"] == ["values"]
    assert "required" not in declaration["parameters"]["properties"]["critical_factors_ref"]



def test_ollama_cloud_compacted_and_empty_assistant_turns_never_serialize_nil_content(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setattr(provider_base, "INITIAL_MODEL_REGISTRY", _registry())
  provider = OllamaCloudProvider()
  info = provider.get_model_info(_OLLAMA_MODEL)
  effort = provider.resolve_effort(
    requested=ThinkingLevel.NONE,
    model=_OLLAMA_MODEL,
    model_info=info,
    max_tokens=16,
  )
  params = provider.build_request_params(
    model=_OLLAMA_MODEL,
    messages=[
      {"role": "user", "content": "covered turn"},
      {
        "role": "assistant",
        "content": [{"type": "compaction", "content": "Compacted prefix summary"}],
        "stop_reason": "compaction",
      },
      {
        "role": "assistant",
        "content": [
          {"type": "thinking", "thinking": "planning call"},
          {"type": "tool_use", "id": "call_1", "name": "lookup", "input": {"q": "pcty"}},
        ],
      },
      {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}],
      },
      {"role": "assistant", "content": [], "stop_reason": "end_turn"},
      {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "thinking only"}],
        "stop_reason": "end_turn",
      },
      {"role": "user", "content": "continue"},
    ],
    system_prompt="sys",
    tools=[],
    max_tokens=256,
    effort_resolution=effort,
  )
  wire = params["messages"]
  assert all(isinstance(m.get("content"), str) for m in wire)
  assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool", "user"]
  assert "Compacted prefix summary" in wire[1]["content"]
  assert wire[2]["content"] == ""
  assert wire[2]["tool_calls"][0]["id"] == "call_1"


def test_ollama_tool_call_accumulator_preserves_repeated_brace_prefix_deltas() -> None:
  from hank_model_transport.providers.ollama import _ToolCallAccumulator

  acc = _ToolCallAccumulator(0)
  deltas = [
    '{"',
    'judgment": ',
    '{"',
    'company": ',
    '{',
    '"name": "PCTY"',
    '}}}',
  ]
  for i, delta in enumerate(deltas):
    raw = {
      "id": "call_1" if i == 0 else "",
      "function": {"name": "fms_persist_business_model" if i == 0 else "", "arguments": delta},
    }
    emitted = acc.apply(raw)
    assert emitted == delta
  assert acc.arguments == '{"judgment": {"company": {"name": "PCTY"}}}'


_DIAGNOSTIC_HEADERS = {
  "content-type": "text/event-stream",
  "x-request-id": "req-1",
  "x-ratelimit-remaining-requests": "99",
  "x-ratelimit-reset-requests": "1s",
  "retry-after": "3",
}
_DIAGNOSTIC_RATE_LIMIT = {
  "x-ratelimit-remaining-requests": "99",
  "x-ratelimit-reset-requests": "1s",
  "retry-after": "3",
}


def _collect_events(
  provider: Any,
  config: dict[str, object],
  body: bytes,
  model: str,
) -> list[Any]:
  def handle(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers=_DIAGNOSTIC_HEADERS, content=body)

  async def collect() -> list[Any]:
    client = provider.create_client({**config, "_transport": httpx.MockTransport(handle)})
    try:
      return [event async for event in provider.stream(client, {"model": model})]
    finally:
      await provider.close_client(client)

  return asyncio.run(collect())


def _chat_completions_body(reasoning_key: str) -> bytes:
  return _chat_sse(
    {"id": "chatcmpl-1", "model": "m", "choices": [{"delta": {reasoning_key: "weigh it"}}]},
    {"id": "chatcmpl-1", "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
    {
      "id": "chatcmpl-1",
      "choices": [],
      "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 7,
        "completion_tokens_details": {"reasoning_tokens": 5},
      },
    },
  )


@pytest.mark.parametrize("reasoning_key", ["reasoning", "reasoning_content", "thinking"])
@pytest.mark.parametrize(
  ("provider_cls", "config", "model"),
  [
    (OllamaLocalProvider, {"api_key": ""}, "llama-fixture"),
    (OllamaCloudProvider, {"api_key": _API_KEY}, _OLLAMA_MODEL),
  ],
  ids=["ollama-local", "ollama-cloud"],
)
def test_chat_completions_stream_surfaces_reasoning_ids_headers_and_reasoning_tokens(
  provider_cls: type,
  config: dict[str, object],
  model: str,
  reasoning_key: str,
) -> None:
  events = _collect_events(provider_cls(), config, _chat_completions_body(reasoning_key), model)
  start = next(event for event in events if event.type == "message_start")
  end = next(event for event in events if event.type == "message_end")
  usage = next(event for event in events if event.type == "usage_update")

  assert [event.thinking_text for event in events if event.type == "thinking_delta"] == ["weigh it"]
  assert next(event for event in events if event.type == "thinking_end").raw_block == {
    "type": "thinking", "thinking": "weigh it",
  }
  assert start.provider_response_id == "chatcmpl-1"
  assert start.provider_request_id == "req-1"
  assert start.rate_limit == _DIAGNOSTIC_RATE_LIMIT
  assert end.provider_response_id == "chatcmpl-1"
  assert usage.reasoning_tokens == 5


def test_chat_completions_reasoning_key_priority_is_first_non_empty() -> None:
  body = _chat_sse(
    {"choices": [{"delta": {"reasoning": "", "reasoning_content": "second", "thinking": "third"}}]},
    {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
  )
  events = _collect_events(OllamaLocalProvider(), {"api_key": ""}, body, "llama-fixture")
  start = next(event for event in events if event.type == "message_start")

  assert [event.thinking_text for event in events if event.type == "thinking_delta"] == ["second"]
  assert start.provider_response_id is None
  assert start.rate_limit == _DIAGNOSTIC_RATE_LIMIT


def test_google_stream_reports_response_id_and_response_headers() -> None:
  body = _sse({
    "responseId": "gem-resp-1",
    "candidates": [{"content": {"role": "model", "parts": [{"text": _TEXT}]}, "finishReason": "STOP"}],
  })
  events = _collect_events(
    GoogleGenerateContentProvider(), {"api_key": _API_KEY}, body, "gemini-fixture",
  )
  start = next(event for event in events if event.type == "message_start")
  end = next(event for event in events if event.type == "message_end")

  assert (start.provider_response_id, start.provider_request_id) == ("gem-resp-1", "req-1")
  assert start.rate_limit == _DIAGNOSTIC_RATE_LIMIT
  assert end.provider_response_id == "gem-resp-1"


def test_antigravity_stream_reports_response_id_and_response_headers() -> None:
  body = _sse({
    "response": {
      "responseId": "ag-resp-1",
      "candidates": [{"content": {"parts": [{"text": _TEXT}]}, "finishReason": "STOP"}],
    },
  })
  events = _collect_events(
    GoogleAntigravityProvider(),
    {"auth_token": _TOKEN, "project_id": _PROJECT},
    body,
    _ANTIGRAVITY_MODEL,
  )
  start = next(event for event in events if event.type == "message_start")
  end = next(event for event in events if event.type == "message_end")

  assert (start.provider_response_id, start.provider_request_id) == ("ag-resp-1", "req-1")
  assert start.rate_limit == _DIAGNOSTIC_RATE_LIMIT
  assert end.provider_response_id == "ag-resp-1"


def test_response_diagnostics_yields_nothing_without_the_headers() -> None:
  from hank_model_transport.providers.response_diagnostics import response_diagnostics

  assert response_diagnostics(httpx.Headers({"content-type": "text/event-stream"})) == (None, None)
  assert response_diagnostics(None) == (None, None)


def test_chat_completions_start_without_response_headers_carries_no_rate_limit() -> None:
  def handle(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
      200,
      headers={"content-type": "text/event-stream"},
      content=_chat_sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
    )

  async def collect() -> list[Any]:
    provider = OllamaLocalProvider()
    client = provider.create_client({"api_key": "", "_transport": httpx.MockTransport(handle)})
    try:
      return [event async for event in provider.stream(client, {"model": "llama-fixture"})]
    finally:
      await provider.close_client(client)

  start = next(event for event in asyncio.run(collect()) if event.type == "message_start")

  assert (start.provider_request_id, start.rate_limit) == (None, None)



@pytest.mark.parametrize(
  "limit_message",
  [
    "you (henrysouchien) have reached your monthly usage limit, add usage credits: https://ollama.com/settings",
    "you (henrysouchien) have reached your hourly usage limit",
  ],
  ids=["monthly-limit", "hourly-limit"],
)
def test_ollama_cloud_429_without_retry_after_demotes_account_without_invented_reset_and_recovers_when_credits_restored(
  tmp_path: Any,
  monkeypatch: pytest.MonkeyPatch,
  limit_message: str,
) -> None:
  from hank_model_transport.providers.credential_pool import (
    get_provider_credential_pool,
    select_pool_candidate,
  )
  from hank_model_transport.providers.ollama_cloud import resolve_ollama_cloud_pool_candidates

  monkeypatch.delenv("OLLAMA_CLOUD_API_KEY", raising=False)
  monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
  store = tmp_path / "ollama_cloud" / "credentials.json"
  store.parent.mkdir(parents=True, exist_ok=True)
  store.write_text(
    json.dumps({
      "version": 1,
      "accounts": [
        {"identity": "api-key-exhausted", "api_key": "key-exhausted", "source": "api_key"},
        {"identity": "api-key-active", "api_key": "key-active", "source": "api_key"},
      ],
    }),
    encoding="utf-8",
  )
  pool = get_provider_credential_pool("ollama_cloud")
  pool.clear()
  try:
    provider = OllamaCloudProvider()
    config = {
      "provider": "ollama_cloud",
      "auth_mode": "api",
      "api_key": "key-exhausted",
      "account_identity": "api-key-exhausted",
      "auth_store_path": str(store),
    }
    failure = _classify(
      OllamaCloudProvider,
      status=429,
      body=_json_error(limit_message),
    )
    assert failure is not None
    assert failure.kind == "rate_limit"
    assert failure.reset_at is None

    rotated = provider.next_credential(config, failure)
    assert rotated is not None
    assert rotated["api_key"] == "key-active"
    assert rotated["account_identity"] == "api-key-active"
    assert pool.blocked_until("api-key-exhausted") == 0.0
    assert pool.is_demoted("api-key-exhausted") is True

    # Subsequent selection and prepare_credential prefer the non-demoted sibling.
    candidates, _ = resolve_ollama_cloud_pool_candidates(config)
    selected = select_pool_candidate(candidates, pool=pool)
    assert selected is not None and selected.key == "api-key-active"
    prepared = asyncio.run(provider.prepare_credential(config))
    assert prepared is not None and prepared["api_key"] == "key-active"
    token_only_config = {
      "provider": "ollama_cloud",
      "auth_mode": "api",
      "api_key": "key-exhausted",
      "auth_store_path": str(store),
    }
    prepared_token_only = asyncio.run(provider.prepare_credential(token_only_config))
    assert prepared_token_only is not None and prepared_token_only["api_key"] == "key-active"
    assert prepared_token_only["account_identity"] == "api-key-active"
    # A transient transport break on the active sibling does not rotate back onto the demoted account.
    blip = provider.classify_credential_failure(httpx.ReadError("peer reset"))
    assert blip is not None and blip.kind == "transport"
    assert provider.next_credential(rotated, blip) is None

    # Concurrency 429s do not demote or park the active account, do not rotate onto a demoted account,
    # and remain retryable when no fresh sibling is available.
    conc_exc = asyncio.run(
      _stream_status(provider, status=429, body=_json_error("too many concurrent requests"))
    )
    assert isinstance(conc_exc, httpx.HTTPStatusError)
    conc_failure = provider.classify_credential_failure(conc_exc)
    assert conc_failure is not None and conc_failure.reset_at is None
    assert provider.is_retryable_error(conc_exc) is True
    assert provider.next_credential(rotated, conc_failure) is None
    assert pool.blocked_until("api-key-active") == 0.0
    assert pool.is_demoted("api-key-active") is False

    # When credits are added / hourly limit resets on the first account and the second account later 429s,
    # rotation recovers back onto the first account because no wall-clock timer locked it out.
    recovered = provider.next_credential(rotated, failure)
    assert recovered is not None
    assert recovered["api_key"] == "key-exhausted"
    assert recovered["account_identity"] == "api-key-exhausted"
  finally:
    pool.clear()
