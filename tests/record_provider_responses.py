"""Record and replay model-provider wire responses (test tooling only).

Case ``docs/queue/provider-response-corpus-recorded.md``. The corpus file
``tests/fixtures/providers/recorded_responses.json`` holds, for every installed
adapter and event class, one real provider response (status, non-secret headers,
exact ordered body chunks, redacted) and the typed outcome the adapter's own
``ModelProvider.stream`` produced from it.

Adapters and routes are derived from ``installed_adapter_providers()``; only the
per-adapter *scenario facts* (which credential family materialises the config,
which registry model to ask) are tabulated here, and a test fails when the table and
the installed set disagree.

Capture (needs credentials from the supported credential setup; run from the
checkout root, ``USER_DATA_DIR`` and ``HOME`` of the isolated instance):

    .venv/bin/python3 packages/agent-gateway/tests/record_provider_responses.py \
        capture --adapter <id> --class <class> --out <staging.json>

Replay never touches the network: the adapter's own ``stream`` runs against a
transport that serves the recorded bytes, so the code under test is the real
request/parse path, not a re-implementation.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator, Mapping, Sequence

import httpx
import httpx2

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_PATH = Path(__file__).resolve().parent / "fixtures" / "providers" / "recorded_responses.json"
SCHEMA = "provider-recorded-responses/1"

# Event classes of the case (R1..R6).
EVENT_CLASSES: dict[str, str] = {
  "text_usage": "R1",
  "tool_use": "R2",
  "reasoning": "R3",
  "token_limit": "R4",
  "invalid_request": "R5",
  "invalid_credential": "R6",
}

SUCCESS_CLASSES = ("text_usage", "tool_use", "reasoning", "token_limit")
REJECTION_CLASSES = ("invalid_request", "invalid_credential")

PROMPTS = {
  "text_usage": "Reply with the single word: pong",
  "tool_use": "Call the record_number tool with n=7. Write nothing else.",
  "reasoning": "How many integers from 1 to 100 are divisible by 3 or by 5 but not by both? Think it through carefully, then answer with the number only.",
  "token_limit": "Count upward from 1 to 300 in English words, separated by single spaces.",
  "invalid_request": "Reply with the single word: pong",
  "invalid_credential": "Reply with the single word: pong",
}

RECORD_NUMBER_TOOL = {
  "name": "record_number",
  "description": "Record one integer.",
  "input_schema": {
    "type": "object",
    "properties": {"n": {"type": "integer", "description": "The integer to record."}},
    "required": ["n"],
  },
}

INVALID_MODEL_ID = "recorder-invalid-model-id"
INVALID_CREDENTIAL_VALUE = "invalid-credential-for-recorded-rejection"


# ---------------------------------------------------------------------------
# Adapter table: scenario facts only. Ids/routes/classes come from the install.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class AdapterFacts:
  """Facts the installed adapter declaration does not carry.

  ``credential_provider`` is the key of ``api.credentials.get_provider_config``
  (``None``: the adapter has no credential-setup entry; its transport is named in
  ``transport_note``). ``credential_fields`` are the config keys that carry secret
  material. ``http`` is False for adapters whose emitted events are not an HTTP
  body at the ``ModelProvider.stream`` seam.
  """

  credential_provider: str | None
  credential_fields: tuple[str, ...]
  replay_config: Callable[[], dict[str, Any]]
  http: bool = True
  preferred_model: str | None = None
  no_credential_boundary: str | None = None
  transport_note: str | None = None


def _fake_codex_jwt() -> str:
  def part(obj: Mapping[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")

  claim = {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-replay-synthetic"}}
  return ".".join((part({"alg": "none", "typ": "JWT"}), part(claim), "c2lnbmF0dXJl"))


ADAPTER_FACTS: dict[str, AdapterFacts] = {
  "anthropic.messages": AdapterFacts(
    "anthropic", ("api_key", "auth_token", "refresh_token"),
    lambda: {"provider": "anthropic", "auth_mode": "api", "api_key": "sk-ant-replay-synthetic"},
  ),
  "anthropic.bedrock": AdapterFacts(
    "anthropic_bedrock", ("api_key",),
    lambda: {"provider": "anthropic_bedrock", "auth_mode": "api", "api_key": "replay-synthetic-handle",
             "aws_region": "us-east-1"},
  ),
  "anthropic.agent_sdk": AdapterFacts(
    "anthropic", ("api_key", "auth_token", "refresh_token"),
    lambda: {"provider": "anthropic", "auth_mode": "api", "api_key": "sk-ant-replay-synthetic"},
    transport_note=(
      "AgentSDKProvider declares no stream of its own: ModelProvider.stream is the inherited "
      "AnthropicProvider Messages SSE path. The Claude Agent SDK subprocess message transport "
      "(sdk_runner) is a separate emitted-event surface named in the corpus `sdk_transport` entry."
    ),
  ),
  "codex.responses": AdapterFacts(
    "codex", ("api_key", "auth_token"),
    lambda: {"provider": "codex", "auth_mode": "oauth", "auth_token": _fake_codex_jwt()},
  ),
  "copilot.responses": AdapterFacts(
    "copilot", ("auth_token",),
    lambda: {"provider": "copilot", "auth_mode": "oauth", "auth_token": "replay-synthetic-token"},
  ),
  "google.generate_content": AdapterFacts(
    "google", ("api_key", "auth_token", "refresh_token"),
    lambda: {"provider": "google", "auth_mode": "api", "api_key": "replay-synthetic-key"},
  ),
  "google_antigravity.code_assist": AdapterFacts(
    "google_antigravity", ("auth_token", "refresh_token"),
    lambda: {"provider": "google_antigravity", "auth_mode": "oauth",
             "auth_token": "replay-synthetic-token", "project_id": "replay-synthetic-project"},
  ),
  "kimi_code.chat_completions": AdapterFacts(
    "kimi_code", ("api_key", "auth_token", "refresh_token"),
    lambda: {"provider": "kimi_code", "auth_mode": "api", "api_key": "replay-synthetic-key"},
  ),
  "muse.responses": AdapterFacts(
    "muse", ("api_key",),
    lambda: {"provider": "muse", "auth_mode": "api", "api_key": "replay-synthetic-key"},
  ),
  "ollama.chat_completions": AdapterFacts(
    "ollama", (),
    lambda: {"provider": "ollama", "base_url": "http://127.0.0.1:11434"},
    no_credential_boundary=(
      "OllamaLocalProvider.has_active_credential is a daemon-presence probe: the local daemon "
      "on ollama.local takes no credential, so no invalid-credential rejection exists to record."
    ),
    preferred_model="kimi-k3:cloud",
  ),
  "ollama_cloud.chat_completions": AdapterFacts(
    "ollama_cloud", ("api_key",),
    lambda: {"provider": "ollama_cloud", "auth_mode": "api", "api_key": "replay-synthetic-key"},
    preferred_model="deepseek-v4.1-flash",
  ),
  "openai.responses": AdapterFacts(
    "openai", ("api_key", "auth_token"),
    lambda: {"provider": "openai", "auth_mode": "api", "api_key": "sk-replay-synthetic"},
  ),
  "xai.responses": AdapterFacts(
    "xai", ("api_key", "auth_token", "refresh_token"),
    lambda: {"provider": "xai", "auth_mode": "api", "api_key": "xai-replay-synthetic"},
  ),
}


# C1 ruling f16cd24f amends Done-criterion 1 to the credentialed adapters: these seven have
# no credential an isolated instance carries and are the Remainder owned by KEY-POOL-2
# (Henry item 74 asks whether the operator pools may serve them). The gap text is the
# exact credential gap observed with ``api.credentials.get_provider_config`` on a private
# user-data root seeded by ``local_gateway_isolated._seed_host_credential_stores`` with the
# deployment-owner scope; it is never a declaration-backed unsupported class.
CREDENTIAL_REMAINDER_OWNER = "KEY-POOL-2"
CREDENTIAL_REMAINDER_RULING = "C1 f16cd24f"
CREDENTIAL_REMAINDER: dict[str, str] = {
  "anthropic.messages": (
    "anthropic: has_active_credential False. The seeded anthropic/oauth.json holds only static "
    "credentials sourced env:ANTHROPIC_AUTH_TOKEN(S) and pool:anthropic:*; the isolated launcher "
    "strips the *_API_KEY env and service pool bindings from the gateway, so exact lookup reports "
    "them unobservable"
  ),
  "anthropic.agent_sdk": (
    "anthropic (shared credential family with anthropic.messages): has_active_credential False for "
    "the same reason; AgentSDKProvider also admits no registry model of its own, so the request "
    "cannot be built until the Anthropic credential and model admission exist"
  ),
  "anthropic.bedrock": (
    "anthropic_bedrock: no AWS_BEDROCK_ROLE_ARN / AWS_BEDROCK_EXTERNAL_ID / AWS_BEDROCK_REGION "
    "binding; get_bedrock_config returns empty AWS fields and no handle"
  ),
  "openai.responses": (
    "openai: no OPENAI_API_KEY or key-pool entry reaches an isolated gateway (API_KEY env and "
    "service pools are stripped from the gateway child); has_active_credential False"
  ),
  "xai.responses": (
    "xai: ~/.local/state/hank/data/xai/oauth.json is a rotating OAuth grant the launcher never "
    "seeds, and no xAI API key is configured; has_active_credential False"
  ),
  "google.generate_content": (
    "google: no google/oauth.json or google/credentials.json store and no GOOGLE_API_KEY / "
    "GEMINI_API_KEY; has_active_credential False"
  ),
  "copilot.responses": (
    "copilot: no copilot/oauth.json store on the host; has_active_credential False"
  ),
}


# A credentialed adapter whose subscription refuses every call: the gap is the provider's own
# quota 429, observed live, not a declaration-backed unsupported class. Routed by the lead to
# C1/Henry (quota reset or extra-usage purchase); R1-R5 stay open until a real response exists.
QUOTA_GAP: dict[str, dict[str, Any]] = {
  "kimi_code.chat_completions": {
    "http_status": 429,
    "body": (
      '{"error":{"message":"You\'ve reached your monthly usage limit for this billing cycle. '
      'Your quota will reset in the next cycle. To continue now, purchase extra usage or upgrade '
      'your plan: https://www.kimi.com/settings/subscription?tab=quota",'
      '"type":"exceeded_current_quota_error"}}'
    ),
    "observed_at": [
      "2026-11-08T21:47:21Z", "2026-11-08T21:47:26Z", "2026-11-08T21:47:29Z",
      "2026-11-08T21:47:33Z", "2026-11-08T21:47:37Z", "2026-11-08T21:57:18Z",
    ],
    "observation_note": (
      "five 429s on the first pass (R1-R5 calls) and one retry of R1 ten minutes later; the "
      "retry is machine-ledger event 56d97982c3504968a223a45c3713a239 (status rate_limit, "
      "http_status 429, auth_kind oauth_subscription)"
    ),
  },
}


def installed() -> dict[str, tuple[type, Any]]:
  """Adapter id -> (provider class, route-support declaration), from the install."""
  from hank_model_transport.providers import installed_adapter_providers

  providers = installed_adapter_providers()
  return {
    adapter_id: (provider_class, provider_class.adapter_route_support())
    for adapter_id, provider_class in providers.items()
  }


def derived_matrix() -> list[tuple[str, str]]:
  """Every (adapter, class) the denominator requires, before unsupported reasons."""
  return [(adapter_id, cls) for adapter_id in sorted(installed()) for cls in EVENT_CLASSES]


# ---------------------------------------------------------------------------
# Wire tape: capture and replay at the httpx transport boundary
# ---------------------------------------------------------------------------

_LIBS = (httpx, httpx2)


def _lib_of(client_cls: type) -> Any:
  return httpx2 if client_cls.__module__.startswith("httpx2") else httpx


@dataclasses.dataclass
class Exchange:
  """One request/response pair seen at the transport."""

  method: str = ""
  url: str = ""
  request_json: Any = None
  status: int = 0
  reason: str = ""
  headers: list[tuple[str, str]] = dataclasses.field(default_factory=list)
  chunks: list[bytes] = dataclasses.field(default_factory=list)


class Tape:
  """Collects the exchanges of one capture."""

  def __init__(self) -> None:
    self.exchanges: list[Exchange] = []


def _recording_transport_cls(lib: Any) -> type:
  class RecordingTransport(lib.AsyncBaseTransport):
    def __init__(self, tape: Tape) -> None:
      self._tape = tape
      self._inner = lib.AsyncHTTPTransport()

    async def handle_async_request(self, request: Any) -> Any:
      # The tape keeps the entity body as the server sent it; asking for identity
      # coding keeps those bytes redactable and replayable without a codec.
      request.headers["accept-encoding"] = "identity"
      exchange = Exchange(method=request.method, url=_strip_query_values(str(request.url)))
      try:
        exchange.request_json = json.loads(request.content or b"null")
      except ValueError:
        exchange.request_json = None
      self._tape.exchanges.append(exchange)
      response = await self._inner.handle_async_request(request)
      exchange.status = response.status_code
      phrase = response.extensions.get("reason_phrase")
      exchange.reason = phrase.decode("latin-1") if isinstance(phrase, bytes) else ""
      exchange.headers = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in response.headers.raw]

      class Tee(lib.AsyncByteStream):
        async def __aiter__(self_inner) -> AsyncIterator[bytes]:
          async for chunk in response.stream:
            exchange.chunks.append(bytes(chunk))
            yield chunk

        async def aclose(self_inner) -> None:
          await response.aclose()

      return lib.Response(
        response.status_code,
        headers=response.headers.raw,
        stream=Tee(),
        extensions=response.extensions,
      )

    async def aclose(self) -> None:
      await self._inner.aclose()

  return RecordingTransport


Chunker = Callable[[int, bytes], Sequence[bytes]]


def _replay_transport_cls(lib: Any) -> type:
  class ReplayTransport(lib.AsyncBaseTransport):
    def __init__(self, exchanges: Sequence[Mapping[str, Any]], chunker: Chunker | None) -> None:
      self._exchanges = list(exchanges)
      self._chunker = chunker
      self.served = 0

    async def handle_async_request(self, request: Any) -> Any:
      if self.served >= len(self._exchanges):
        raise RuntimeError("replay transport: the adapter made more requests than were recorded")
      index = self.served
      self.served += 1
      recorded = self._exchanges[index]
      body = decode_body(recorded["response"]["chunks"])
      chunks = [bytes(c) for c in (self._chunker(index, body) if self._chunker else decode_chunks(
        recorded["response"]["chunks"]))]

      class Replay(lib.AsyncByteStream):
        async def __aiter__(self_inner) -> AsyncIterator[bytes]:
          for chunk in chunks:
            yield chunk
            await asyncio.sleep(0)

      headers = [
        (k.encode("latin-1"), v.encode("latin-1"))
        for k, v in recorded["response"]["headers"]
        if k.lower() not in ("content-length", "transfer-encoding")
      ]
      return lib.Response(
        recorded["response"]["status"],
        headers=headers,
        stream=Replay(),
        request=request,
      )

  return ReplayTransport


_FACTORIES: list[Callable[[Any], Any]] = []
_ORIGINAL_INITS: dict[Any, Any] = {}


def _install_client_patch() -> None:
  if _ORIGINAL_INITS:
    return
  for lib in _LIBS:
    cls = lib.AsyncClient
    _ORIGINAL_INITS[cls] = cls.__init__

    def patched(self: Any, *args: Any, _orig: Any = cls.__init__, _lib: Any = lib, **kwargs: Any) -> None:
      if _FACTORIES:
        kwargs["transport"] = _FACTORIES[-1](_lib)
        kwargs["mounts"] = None
        kwargs["trust_env"] = False
      _orig(self, *args, **kwargs)

    cls.__init__ = patched


def _uninstall_client_patch() -> None:
  for cls, original in _ORIGINAL_INITS.items():
    cls.__init__ = original
  _ORIGINAL_INITS.clear()


@contextlib.contextmanager
def _inject_transport(make: Callable[[Any], Any]) -> Iterator[None]:
  """Make every ``AsyncClient`` (httpx and httpx2) built inside use ``make(lib)``.

  Only construction is intercepted; a client keeps its transport after the block exits, so
  several replay clients can coexist.
  """
  _install_client_patch()
  _FACTORIES.append(make)
  try:
    yield
  finally:
    _FACTORIES.pop()
    if not _FACTORIES:
      _uninstall_client_patch()


@contextlib.contextmanager
def recording(tape: Tape) -> Iterator[None]:
  classes = {lib: _recording_transport_cls(lib) for lib in _LIBS}
  with _inject_transport(lambda lib: classes[lib](tape)):
    yield


@contextlib.contextmanager
def replaying(exchanges: Sequence[Mapping[str, Any]], chunker: Chunker | None = None) -> Iterator[list[Any]]:
  classes = {lib: _replay_transport_cls(lib) for lib in _LIBS}
  transports: list[Any] = []

  def make(lib: Any) -> Any:
    transport = classes[lib](exchanges, chunker)
    transports.append(transport)
    return transport

  with _inject_transport(make):
    yield transports


def _strip_query_values(url: str) -> str:
  head, _, query = url.partition("?")
  if not query:
    return head
  names = [pair.split("=", 1)[0] for pair in query.split("&")]
  return head + "?" + "&".join(f"{name}=<redacted>" for name in names)


# ---------------------------------------------------------------------------
# Body encoding (reversible) and redaction
# ---------------------------------------------------------------------------


def encode_chunk(chunk: bytes) -> dict[str, Any]:
  try:
    return {"enc": "utf8", "data": chunk.decode("utf-8")}
  except UnicodeDecodeError:
    return {"enc": "base64", "data": base64.b64encode(chunk).decode("ascii")}


def decode_chunk(entry: Mapping[str, Any]) -> bytes:
  if entry["enc"] == "utf8":
    return str(entry["data"]).encode("utf-8")
  if entry["enc"] == "base64":
    return base64.b64decode(entry["data"])
  raise ValueError(f"unknown chunk encoding {entry['enc']!r}")


def decode_chunks(entries: Sequence[Mapping[str, Any]]) -> list[bytes]:
  return [decode_chunk(entry) for entry in entries]


def decode_body(entries: Sequence[Mapping[str, Any]]) -> bytes:
  return b"".join(decode_chunks(entries))


# Redaction is fail-closed: a header, JSON key or value is kept only because it is named
# below; everything else is replaced. A new provider field is therefore redacted until
# someone reads it and adds it here, never published until someone notices.
REDACTED = "<redacted>"
# Response headers the corpus needs: protocol framing and content negotiation, plus
# non-identifying cache/security policy. Every other header (cookies, trace and session
# state, request ids, rate-limit and plan facts, error echoes) keeps only its name.
HEADER_KEEP = frozenset({
  "access-control-allow-origin", "cache-control", "cf-cache-status", "connection",
  "content-encoding", "content-length", "content-type", "cross-origin-opener-policy", "date",
  "referrer-policy", "retry-after", "server", "strict-transport-security", "transfer-encoding",
  "vary", "x-content-type-options",
})
# JSON keys (lower-cased) whose string and numeric values are protocol, content, model or
# usage facts. A value under any other key is replaced: strings by ``x`` of the same byte
# length (body framing is byte-exact), numbers by zeros, request values by ``REDACTED``.
BODY_KEEP_KEYS = frozenset({
  # protocol and content
  "type", "role", "object", "status", "code", "param", "message", "detail", "error", "event",
  "content", "text", "delta", "reasoning", "reasoning_content", "arguments", "partial_json",
  "name", "description", "instructions", "model", "modelversion", "finish_reason", "finishreason",
  "stop_reason", "stop_sequence", "effort", "summary", "verbosity", "service_tier", "tool_choice",
  "truncation", "phase", "mode", "context", "context_compression", "protection_type", "reason",
  "required", "prompt_cache_retention", "system_fingerprint", "include", "includethoughts",
  "include_usage", "requesttype", "mimetype", "n",
  # request shape
  "maxoutputtokens", "max_output_tokens", "max_tokens", "last_step_index", "parallel_tool_calls",
  "store", "stream", "strict", "temperature", "top_p", "top_logprobs", "frequency_penalty",
  "presence_penalty", "method",
  # usage and sequencing numbers
  "input_tokens", "output_tokens", "total_tokens", "prompt_tokens", "completion_tokens",
  "cached_tokens", "cache_write_tokens", "reasoning_tokens", "text_tokens", "image_tokens",
  "num_requests", "prompttokencount", "candidatestokencount", "totaltokencount",
  "thoughtstokencount", "index", "output_index", "content_index", "summary_index",
  "sequence_number", "created", "created_at", "completed_at", "used_percent",
  "window_duration_mins", "resets_at",
})
# Provider-generated object ids the walking property needs to stay distinct (tool-call
# pairing). Kept as ``x`` padding plus a per-body ordinal: equal ids stay equal, no id text survives.
BODY_ID_KEYS = frozenset({
  "id", "call_id", "item_id", "response_id", "responseid", "tool_call_id", "tool_use_id", "message_id",
})
KEY_SHAPE_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_.$-]{0,63}")
LONG_DIGITS_RE = re.compile(r"\d{6,}")
EMAIL_RE = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
TOKEN_RES = {
  "bearer": re.compile(rb"(?i)Bearer\s+[A-Za-z0-9._~+/=-]{12,}"),
  "sk_key": re.compile(rb"\bsk-[A-Za-z0-9_-]{16,}"),
  "jwt": re.compile(rb"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"),
  "google_api_key": re.compile(rb"\bAIza[0-9A-Za-z_-]{30,}"),
  "google_oauth": re.compile(rb"\bya29\.[0-9A-Za-z_-]{20,}"),
  "xai_key": re.compile(rb"\bxai-[A-Za-z0-9]{20,}"),
  "home_path": re.compile(rb"/Users/[A-Za-z0-9._-]+"),
}
_JSON_TOKEN_RE = re.compile(
  rb'"(?:[^"\\]|\\.)*"|[{}\[\],:]'
  rb"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![^\s\"{}\[\],:])|[^\s\"{}\[\],:]+",
  re.DOTALL,
)
_SSE_FIELDS = frozenset({b"event", b"data", b"id", b"retry"})
_SSE_EVENT_NAME_RE = re.compile(rb"[A-Za-z0-9._-]+")
_JSON_LITERALS = frozenset({b"true", b"false", b"null", b"DONE"})


def _same_length(match_len: int) -> bytes:
  return b"x" * match_len


def _redact_body_allowlist(body: bytes, bump: Callable[[str], None]) -> bytes:
  """Same-length, allowlist-driven redaction of a JSON or SSE body.

  Tokenises the bytes (strings, numbers, structure, bare words), tracks the object key that
  governs each value, and rewrites every value whose key is not in ``BODY_KEEP_KEYS``.
  Text outside JSON is kept only as SSE framing (``event: <name>``, ``data:``, ``[DONE]``).
  """
  out = bytearray(body)
  frames: list[list[Any]] = []  # [kind ("o"|"a"), governing key (lower-case str|None), expecting_key]
  ordinals: dict[bytes, int] = {}
  pending: bytes | None = None

  def governing() -> str | None:
    return frames[-1][1] if frames else None

  for match in _JSON_TOKEN_RE.finditer(body):
    token, start, end = match.group(0), match.start(), match.end()
    first = token[:1]
    consumed_pending, pending = pending, None
    if first == b"{":
      frames.append(["o", None, True])
    elif first == b"[":
      frames.append(["a", governing(), False])
    elif first in (b"}", b"]"):
      if frames:
        frames.pop()
    elif first == b",":
      if frames and frames[-1][0] == "o":
        frames[-1][1], frames[-1][2] = None, True
    elif first == b":":
      pending = consumed_pending
      if frames and frames[-1][0] == "o":
        frames[-1][2] = False
    elif first == b'"':
      inner = token[1:-1]
      if frames and frames[-1][0] == "o" and frames[-1][2]:
        # A key. Protocol keys are short identifiers; anything else is a data-bearing key.
        text = inner.decode("latin-1")
        if KEY_SHAPE_RE.fullmatch(text) and not LONG_DIGITS_RE.search(text):
          frames[-1][1] = text.lower()
        else:
          out[start + 1:end - 1] = _same_length(len(inner))
          frames[-1][1] = ""
          bump("body_key_shape")
        continue
      key = governing()
      if key in BODY_KEEP_KEYS:
        continue
      if key in BODY_ID_KEYS and len(inner) >= 8:
        ordinal = str(ordinals.setdefault(inner, len(ordinals) + 1)).encode("ascii")
        out[start + 1:end - 1] = _same_length(len(inner) - len(ordinal)) + ordinal
        bump("body_id_pseudonymized")
        continue
      if inner and set(inner) != {0x78}:
        bump("body_value_not_allowlisted")
      out[start + 1:end - 1] = _same_length(len(inner))
    elif frames:
      if token[:1].isdigit() or token[:1] == b"-":
        if governing() not in BODY_KEEP_KEYS:
          if token.strip(b"0.-+eE"):
            bump("body_value_not_allowlisted")
          # ``0`` plus trailing blanks: same width, still one valid JSON number token.
          out[start:end] = b"0" + b" " * (len(token) - 1)
      elif token not in _JSON_LITERALS:
        bump("body_outside_json")
        out[start:end] = _same_length(len(token))
    elif token in _SSE_FIELDS and consumed_pending is None:
      pending = token
    elif consumed_pending == b"event" and _SSE_EVENT_NAME_RE.fullmatch(token):
      continue
    else:
      bump("body_outside_json")
      out[start:end] = _same_length(len(token))
  return bytes(out)


def redact_body(body: bytes, secrets: Sequence[str]) -> tuple[bytes, dict[str, int]]:
  """Same-length redaction: offsets and framing are untouched, only value text changes."""
  counts: dict[str, int] = {}

  def bump(rule: str) -> None:
    counts[rule] = counts.get(rule, 0) + 1

  out = body
  for secret in sorted({s for s in secrets if s and len(s) >= 6}, key=len, reverse=True):
    needle = secret.encode("utf-8")
    if needle in out:
      bump("known_secret")
      out = out.replace(needle, _same_length(len(needle)))
  out = _redact_body_allowlist(out, bump)
  out = EMAIL_RE.sub(lambda m: (bump("email"), _same_length(len(m.group(0))))[1], out)
  for rule, regex in TOKEN_RES.items():
    out = regex.sub(lambda m, rule=rule: (bump(rule), _same_length(len(m.group(0))))[1], out)
  return out, counts


def redact_headers(
  headers: Sequence[tuple[str, str]], secrets: Sequence[str],
) -> tuple[list[tuple[str, str]], dict[str, int]]:
  counts: dict[str, int] = {}
  out: list[tuple[str, str]] = []
  for name, value in headers:
    redacted = value
    if name.lower() not in HEADER_KEEP:
      redacted = REDACTED
      counts["header_not_allowlisted"] = counts.get("header_not_allowlisted", 0) + 1
    else:
      for secret in secrets:
        if secret and len(secret) >= 6 and secret in redacted:
          redacted = redacted.replace(secret, "x" * len(secret))
          counts["known_secret"] = counts.get("known_secret", 0) + 1
    out.append((name, redacted))
  return out, counts


def redact_request(request_json: Any, secrets: Sequence[str]) -> tuple[Any, dict[str, int]]:
  """Request JSON: values survive only under ``BODY_KEEP_KEYS``; the rest become ``REDACTED`` / ``0``."""
  counts: dict[str, int] = {}

  def bump(rule: str) -> None:
    counts[rule] = counts.get(rule, 0) + 1

  def walk(node: Any, key: str | None) -> Any:
    if isinstance(node, dict):
      out: dict[str, Any] = {}
      for name, value in node.items():
        if KEY_SHAPE_RE.fullmatch(name) and not LONG_DIGITS_RE.search(name):
          out[name] = walk(value, name.lower())
        else:
          bump("request_key_shape")
          out[REDACTED] = walk(value, "")
      return out
    if isinstance(node, list):
      return [walk(item, key) for item in node]
    if isinstance(node, bool) or node is None or key in BODY_KEEP_KEYS:
      return node
    if isinstance(node, str):
      if node != REDACTED:
        bump("request_value_not_allowlisted")
      return REDACTED
    if isinstance(node, (int, float)):
      if node != 0:
        bump("request_value_not_allowlisted")
      return type(node)(0)
    return node

  text = json.dumps(request_json, ensure_ascii=False)
  for secret in sorted({s for s in secrets if s and len(s) >= 6}, key=len, reverse=True):
    text = text.replace(secret, REDACTED)
  return walk(json.loads(text), None), counts


def split_like(redacted: bytes, original_chunks: Sequence[bytes]) -> list[bytes]:
  out, offset = [], 0
  for chunk in original_chunks:
    out.append(redacted[offset:offset + len(chunk)])
    offset += len(chunk)
  return out


def secrets_from_config(config: Mapping[str, Any], fields: Sequence[str]) -> list[str]:
  """Every credential-bearing string in a config: named fields, plus identity fields."""
  values: list[str] = []
  for key, value in config.items():
    if not isinstance(value, str) or len(value) < 6:
      continue
    lowered = key.lower()
    if key in fields or any(w in lowered for w in ("token", "key", "secret", "identity", "project", "account", "id")):
      if lowered in ("provider", "auth_mode", "route", "placement", "auth_mechanism"):
        continue
      values.append(value)
  return values


# ---------------------------------------------------------------------------
# Outcomes: the typed result of running ModelProvider.stream
# ---------------------------------------------------------------------------

ID_FIELDS = ("provider_response_id", "provider_request_id")


async def collect(provider: Any, client: Any, params: dict[str, Any]) -> tuple[list[Any], BaseException | None]:
  events: list[Any] = []
  error: BaseException | None = None
  try:
    async for event in provider.stream(client, params):
      events.append(event)
  except Exception as exc:  # noqa: BLE001 - the outcome records any failure class
    error = exc
  return events, error


def redaction_comparable(outcome: Mapping[str, Any]) -> dict[str, Any]:
  """Comparison view across redaction: non-empty ids map to ordinals; empty stays empty.

  Never stored as ``expected``: corpus/fuzz replay checks use ``comparable()`` directly so a
  dropped, empty, or altered ``tool_id`` fails replay against the pseudonymized id.
  """
  keep = comparable(outcome)
  ordinals: dict[Any, int] = {}
  keep["tool_calls"] = [
    {
      **call,
      "id": f"call-{ordinals.setdefault(call['id'], len(ordinals) + 1)}" if call.get("id") else "",
    }
    for call in keep["tool_calls"]
  ]
  return keep


def summarize(provider: Any, events: Sequence[Any], error: BaseException | None) -> dict[str, Any]:
  """Semantic outcome: adapter tool-call ids kept, no provider-specific reasoning text."""
  text: list[str] = []
  thinking = 0
  sequence: list[str] = []
  calls: list[dict[str, Any]] = []
  open_call: dict[str, Any] | None = None
  usage = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}
  start_count = end_count = 0
  stop_reason = ""
  request_input_tokens: int | None = None
  for event in events:
    kind = event.type
    if not sequence or sequence[-1] != kind:
      sequence.append(kind)
    usage["input"] += event.input_tokens
    usage["output"] += event.output_tokens
    usage["reasoning"] += event.reasoning_tokens
    usage["cache_read"] += event.cache_read_tokens
    usage["cache_write"] += event.cache_creation_tokens
    if kind == "message_start":
      start_count += 1
    elif kind == "message_end":
      end_count += 1
      stop_reason = event.stop_reason
      request_input_tokens = event.request_input_tokens
    elif kind == "text_delta":
      text.append(str(event.text))
    elif kind == "thinking_delta":
      thinking += len(event.thinking_text)
    elif kind == "tool_use_start":
      open_call = {"id": event.tool_id, "name": event.tool_name, "fragments": [], "input": None}
      calls.append(open_call)
    elif kind == "tool_use_delta" and open_call is not None:
      open_call["fragments"].append(event.tool_input_json)
    elif kind == "tool_use_end" and open_call is not None:
      open_call["input"] = event.tool_input
      open_call = None
  outcome: dict[str, Any] = {
    "events": sequence,
    "message_start": start_count,
    "message_end": end_count,
    "stop_reason": stop_reason,
    "text": "".join(text),
    "thinking_chars_positive": thinking > 0,
    "tool_calls": [
      {"id": c["id"], "name": c["name"], "arguments": "".join(c["fragments"]), "input": c["input"]}
      for c in calls
    ],
    "usage": usage,
    "request_input_tokens": request_input_tokens,
    "error": None,
  }
  if error is not None:
    failure = provider.classify_credential_failure(error)
    outcome["error"] = {
      "type": type(error).__name__,
      "status_code": _status_of(error),
      "error_code": getattr(error, "error_code", None) or getattr(error, "code", None) or None,
      "credential_failure": failure.kind if failure is not None else None,
      "retryable": bool(provider.is_retryable_error(error)),
      "context_length": bool(provider.is_context_length_error(error)),
    }
    if outcome["error"]["error_code"] is not None:
      outcome["error"]["error_code"] = str(outcome["error"]["error_code"])
  return outcome


def _status_of(exc: BaseException) -> int | None:
  status = getattr(exc, "status_code", None)
  if status is None:
    status = getattr(getattr(exc, "response", None), "status_code", None)
  return status if isinstance(status, int) else None


# ---------------------------------------------------------------------------
# Request construction (shared by capture and replay)
# ---------------------------------------------------------------------------


def _entries_for(adapter_id: str) -> list[Any]:
  """Registry entries an adapter serves: its own, else those its declaration admits.

  ``anthropic.agent_sdk`` declares no registry entries of its own; its declaration (provider,
  profiles, route) admits the ``anthropic.messages`` entries on ``anthropic.public``.
  """
  from model_authority.current import INITIAL_MODEL_REGISTRY

  own = [e for e in INITIAL_MODEL_REGISTRY.models.values() if e.adapter == adapter_id]
  if own:
    return own
  _, support = installed()[adapter_id]
  return [
    e for e in INITIAL_MODEL_REGISTRY.models.values()
    if e.provider == support.provider and e.route in support.routes
    and e.protocol_profile in support.protocol_profiles
  ]


def model_for(adapter_id: str, provider: Any, *, want_thinking: bool = False) -> str:
  """The adapter's recorded-call model: its declared preference, else the cheapest registry fit."""
  preferred = ADAPTER_FACTS[adapter_id].preferred_model
  candidates: list[tuple[float, str]] = []
  for entry in _entries_for(adapter_id):
    if entry.lifecycle == "retired" or "tools" not in entry.features:
      continue
    try:
      info = provider.get_model_info(entry.upstream_model)
    except Exception:  # noqa: BLE001 - not every registry entry is admissible to this class
      continue
    if want_thinking and not info.supports_thinking:
      continue
    if preferred is not None and entry.upstream_model == preferred:
      return preferred
    price = (info.input_cost_per_mtok or 0.0) + (info.output_cost_per_mtok or 0.0)
    candidates.append((price if info.rates_known else 1e9, entry.upstream_model))
  if not candidates:
    raise LookupError(f"no registry model for {adapter_id} (thinking={want_thinking})")
  return min(candidates)[1]


def route_of(adapter_id: str, model: str) -> str:
  """The registry route this adapter serves ``model`` on."""
  routes = sorted({entry.route for entry in _entries_for(adapter_id) if entry.upstream_model == model})
  if len(routes) != 1:
    raise LookupError(f"{adapter_id}/{model}: expected one registry route, found {routes}")
  return routes[0]


def _admissible_models(adapter_id: str, provider: Any) -> list[str]:
  out = []
  for entry in _entries_for(adapter_id):
    if entry.lifecycle == "retired" or "tools" not in entry.features:
      continue
    try:
      provider.get_model_info(entry.upstream_model)
    except Exception:  # noqa: BLE001 - the adapter refuses this entry
      continue
    out.append(entry.upstream_model)
  return out


def reasoning_supported(adapter_id: str, provider: Any) -> str | None:
  """None when a thinking-capable model exists or support cannot be derived; else the reason.

  When the adapter admits no registry model at all (``anthropic.agent_sdk`` builds no model info)
  nothing can be claimed unsupported, so the class stays a missing recording.
  """
  if not _admissible_models(adapter_id, provider):
    return None
  try:
    model_for(adapter_id, provider, want_thinking=True)
  except LookupError:
    return (
      f"every tool-capable model registry entry served by adapter {adapter_id} declares thinking_mode "
      "'none' (supported_efforts ['none']): reasoning cannot be requested through this adapter, so "
      "it declares no requested-reasoning event class (any thinking_delta events a model emits "
      "unprompted are recorded in the text, tool and token-limit classes)"
    )
  return None


_EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def _efforts_of(adapter_id: str, model: str) -> list[str]:
  for entry in _entries_for(adapter_id):
    if entry.upstream_model == model:
      return [e for e in _EFFORT_ORDER if e in entry.supported_efforts]
  raise LookupError(f"{adapter_id}/{model}: not a registry entry")


def effort_for(adapter_id: str, model: str, event_class: str) -> str:
  """The registry-declared effort the call asks for: none where allowed, else the lowest."""
  efforts = _efforts_of(adapter_id, model)
  if event_class == "reasoning":
    thinking = [e for e in efforts if e != "none"]
    return "medium" if "medium" in thinking else thinking[0]
  return efforts[0]


def token_limit_supported(adapter_id: str, provider: Any) -> str | None:
  """None when the adapter's request carries an output-token limit; else the reason."""
  if not _admissible_models(adapter_id, provider):
    return None
  spec = request_spec(adapter_id, provider, "token_limit")
  params = build_params(provider, spec)
  limit = int(spec["max_tokens"])

  def carries(value: Any) -> bool:
    if isinstance(value, bool):
      return False
    if isinstance(value, int):
      return value == limit
    if isinstance(value, Mapping):
      return any(carries(v) for v in value.values())
    if isinstance(value, (list, tuple)):
      return any(carries(v) for v in value)
    return False

  if carries(params):
    return None
  return (
    f"the request adapter {adapter_id} builds carries no output-token limit (max_tokens={limit} "
    "is absent from its wire request), so the provider is never asked to stop at a token limit"
  )


def request_spec(adapter_id: str, provider: Any, event_class: str, model: str | None = None) -> dict[str, Any]:
  thinking = event_class == "reasoning"
  chosen = model or model_for(adapter_id, provider, want_thinking=thinking)
  spec: dict[str, Any] = {
    "model": chosen,
    "prompt": PROMPTS[event_class],
    "tools": [RECORD_NUMBER_TOOL] if event_class == "tool_use" else [],
    "max_tokens": {"text_usage": 256, "tool_use": 512, "reasoning": 2048, "token_limit": 16,
                   "invalid_request": 64, "invalid_credential": 64}[event_class],
    "thinking_level": effort_for(adapter_id, chosen, event_class),
    "override_model_on_wire": INVALID_MODEL_ID if event_class == "invalid_request" else None,
  }
  return spec


def build_params(provider: Any, spec: Mapping[str, Any]) -> dict[str, Any]:
  from model_authority.thinking import ThinkingLevel

  model = spec["model"]
  max_tokens = int(spec["max_tokens"])
  resolution = provider.resolve_effort(
    requested=ThinkingLevel(spec["thinking_level"]), model=model,
    model_info=provider.get_model_info(model), max_tokens=max_tokens,
  )
  params = provider.build_request_params(
    model=model,
    messages=[{"role": "user", "content": [{"type": "text", "text": spec["prompt"]}]}],
    system_prompt=None,
    tools=[dict(t) for t in spec["tools"]],
    max_tokens=max_tokens,
    thinking_level=ThinkingLevel(spec["thinking_level"]),
    effort_resolution=resolution,
  )
  override = spec.get("override_model_on_wire")
  if override:
    if "model" not in params:
      raise LookupError("adapter request carries no model field to invalidate")
    params["model"] = override
  return params


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def provider_for(adapter_id: str) -> Any:
  provider_class, _ = installed()[adapter_id]
  return provider_class()


def replay_config(adapter_id: str) -> dict[str, Any]:
  return ADAPTER_FACTS[adapter_id].replay_config()


class Replayer:
  """One adapter client over a replay transport, reusable across mutated replays.

  ``run`` swaps the served exchanges/chunking and runs the adapter's own
  ``ModelProvider.stream``; the client, request building and parse path are the
  adapter's, only the bytes come from the tape.
  """

  def __init__(self, recording: Mapping[str, Any], adapter_id: str) -> None:
    self.recording = recording
    self.adapter_id = adapter_id
    self.provider = provider_for(adapter_id)
    self._transports: list[Any] = []
    self._client: Any = None
    self._params: dict[str, Any] | None = None

  async def __aenter__(self) -> "Replayer":
    with replaying(self.recording["exchanges"], None) as transports:
      self._transports = transports
      self._client = self.provider.create_client(replay_config(self.adapter_id))
    self._params = build_params(self.provider, self.recording["request_spec"])
    return self

  async def __aexit__(self, *exc: Any) -> None:
    await self.provider.close_client(self._client)

  async def run(
    self, *, chunker: Chunker | None = None, exchanges: Sequence[Mapping[str, Any]] | None = None,
  ) -> tuple[list[Any], BaseException | None]:
    for transport in self._transports:
      transport._exchanges = list(exchanges if exchanges is not None else self.recording["exchanges"])
      transport._chunker = chunker
      transport.served = 0
    assert self._params is not None
    return await collect(self.provider, self._client, dict(self._params))

  def outcome(self, events: Sequence[Any], error: BaseException | None) -> dict[str, Any]:
    return summarize(self.provider, events, error)


async def replay_outcome(
  recording: Mapping[str, Any], adapter_id: str, *, chunker: Chunker | None = None,
  exchanges: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
  """Run the adapter's own ``stream`` over the recorded exchanges; return its outcome."""
  async with Replayer(recording, adapter_id) as replayer:
    events, error = await replayer.run(chunker=chunker, exchanges=exchanges)
    return replayer.outcome(events, error)


def comparable(outcome: Mapping[str, Any]) -> dict[str, Any]:
  """The shared semantics two replays of one recording must agree on."""
  keep = dict(outcome)
  keep.pop("request_input_tokens", None)
  return keep


# ---------------------------------------------------------------------------
# Corpus file
# ---------------------------------------------------------------------------


def load_corpus(path: Path = CORPUS_PATH) -> dict[str, Any]:
  return json.loads(path.read_text(encoding="utf-8"))


def save_corpus(corpus: Mapping[str, Any], path: Path = CORPUS_PATH) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(corpus, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def empty_corpus(source_revision: str) -> dict[str, Any]:
  return {
    "schema": SCHEMA,
    "source_revision": source_revision,
    "event_classes": dict(EVENT_CLASSES),
    "adapters": {},
  }


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------


def _git_revision() -> str:
  import subprocess

  env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
  return subprocess.run(
    ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, env=env,
  ).stdout.strip()


def _load_config(adapter_id: str) -> dict[str, Any]:
  facts = ADAPTER_FACTS[adapter_id]
  if facts.credential_provider is None:
    raise RuntimeError(f"{adapter_id} has no credential-setup entry")
  if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
  from api.credentials import get_provider_config

  # The isolated gateway resolves operator seats for the deployment owner's scope.
  return dict(get_provider_config(
    facts.credential_provider, user_scope=os.environ.get("RECORDER_USER_SCOPE", "1"),
  ))


def _invalid_credential_config(config: Mapping[str, Any], adapter_id: str) -> dict[str, Any]:
  bad = dict(config)
  facts = ADAPTER_FACTS[adapter_id]
  mode = str(bad.get("auth_mode", "")).lower()
  for field in facts.credential_fields:
    if field in bad and isinstance(bad[field], str) and bad[field]:
      bad[field] = INVALID_CREDENTIAL_VALUE
  if adapter_id == "codex.responses":
    bad["auth_token"] = _fake_codex_jwt()
    bad["api_key"] = ""
    bad["auth_mode"] = "oauth"
  if mode == "oauth":
    for field in ("refresh_token", "auth_store_path"):
      if field in bad:
        bad[field] = "" if field == "refresh_token" else bad[field]
  return bad


def _ledger_rows(call_site: str, adapter_id: str, event_class: str) -> list[dict[str, Any]]:
  """The machine spend-ledger rows this capture wrote (matched by call_site + attrs)."""
  import sqlite3

  from model_authority import spend_ledger

  path = Path(os.environ.get(spend_ledger.LEDGER_PATH_ENV) or spend_ledger.DEFAULT_LEDGER_PATH).expanduser()
  if not path.exists():
    return []
  con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
  try:
    con.row_factory = sqlite3.Row
    rows = con.execute(
      "SELECT event_id, provider, model_or_endpoint, status, auth_kind, credential_tier, input_tokens, "
      "output_tokens, reasoning_tokens, shadow_cost_usd, payg_cost_usd, call_site, instance_id, "
      "error_type, http_status FROM api_spend_events WHERE call_site = ? "
      "AND json_extract(attrs_json, '$.adapter') = ? AND json_extract(attrs_json, '$.event_class') = ? "
      "ORDER BY ts", (call_site, adapter_id, event_class),
    ).fetchall()
  finally:
    con.close()
  return [dict(r) for r in rows]


async def capture_class(
  adapter_id: str, event_class: str, *, run_label: str, credential_source: str,
  command: str, config_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Run one real call through the adapter and return its corpus recording."""
  from hank_model_transport.host_runtime import STANDARD_SEND_PROMPT_RUNTIME
  from hank_model_transport.spend_metering import ProviderCallMeter
  from hank_model_transport.streaming import STREAM_STALL_TIMEOUT

  provider_class, support = installed()[adapter_id]
  provider = provider_class()
  facts = ADAPTER_FACTS[adapter_id]
  config = dict(config_override) if config_override is not None else _load_config(adapter_id)
  secrets = secrets_from_config(config, facts.credential_fields)
  if event_class == "invalid_credential":
    config = _invalid_credential_config(config, adapter_id)
  spec = request_spec(adapter_id, provider, event_class)
  call_site = f"provider_corpus_recorder:{run_label}"
  tape = Tape()
  client = None
  with recording(tape):
    client = provider.create_client(config, timeout=STREAM_STALL_TIMEOUT)
    try:
      params = build_params(provider, spec)
      meter = ProviderCallMeter(
        provider=provider, runtime=STANDARD_SEND_PROMPT_RUNTIME, provider_name=provider.name,
        model=spec["model"], model_key=None, config=config, call_site=call_site,
        attrs={"recorder_run": run_label, "adapter": adapter_id, "event_class": event_class},
      )
      events: list[Any] = []
      error: BaseException | None = None
      try:
        async for event in meter.stream(client, params):
          events.append(event)
      except Exception as exc:  # noqa: BLE001
        error = exc
    finally:
      await provider.close_client(client)
  live_outcome = summarize(provider, events, error)
  if not tape.exchanges:
    raise RuntimeError("no exchange reached the transport: nothing to record")

  redactions: dict[str, int] = {}
  exchanges: list[dict[str, Any]] = []
  for exchange in tape.exchanges:
    headers, hcounts = redact_headers(exchange.headers, secrets)
    body, bcounts = redact_body(b"".join(exchange.chunks), secrets)
    for source in (hcounts, bcounts):
      for rule, n in source.items():
        redactions[rule] = redactions.get(rule, 0) + n
    chunks = split_like(body, exchange.chunks)
    request_json, rcounts = redact_request(exchange.request_json, secrets)
    for rule, n in rcounts.items():
      redactions[rule] = redactions.get(rule, 0) + n
    exchanges.append({
      "request": {"method": exchange.method, "url": exchange.url, "json": request_json},
      "response": {
        "status": exchange.status,
        "reason": exchange.reason,
        "headers": [[k, v] for k, v in headers],
        "chunks": [encode_chunk(c) for c in chunks],
      },
    })
  _assert_no_secrets(exchanges, secrets)

  recording_entry: dict[str, Any] = {
    "route": route_of(adapter_id, spec["model"]),
    "routes_declared": sorted(support.routes),
    "model": spec["model"],
    "request_spec": spec,
    "exchanges": exchanges,
    "redactions": redactions,
    "capture": {
      "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
      "command": command,
      "credential_source": credential_source,
      "config_keys": sorted(config),
      "transport": "httpx AsyncClient transport tee (ModelProvider.stream seam)",
      "request_encoding_note": "accept-encoding forced to identity at the recording transport so bodies are the server's bytes",
      "recorder_revision": _git_revision(),
      "spend_ledger_call_site": call_site,
      "ledger_rows": _ledger_rows(call_site, adapter_id, event_class),
    },
  }
  # Expected outcome is what the adapter does with the *redacted* bytes, and must
  # match what it did live (redaction changes no event semantics or tool-call id shape).
  redacted_outcome = await replay_outcome(recording_entry, adapter_id)
  live_pipes = ["|" in str(c.get("id") or "") for c in live_outcome["tool_calls"]]
  redacted_pipes = ["|" in str(c.get("id") or "") for c in redacted_outcome["tool_calls"]]
  if redaction_comparable(redacted_outcome) != redaction_comparable(live_outcome) or live_pipes != redacted_pipes:
    raise RuntimeError(
      "redaction changed the outcome: "
      + json.dumps({"live": live_outcome, "redacted": redacted_outcome}, default=str)[:2000]
    )
  recording_entry["expected"] = redacted_outcome
  return recording_entry


def _assert_no_secrets(exchanges: Sequence[Mapping[str, Any]], secrets: Sequence[str]) -> None:
  blob = json.dumps(exchanges, ensure_ascii=False)
  for secret in secrets:
    if secret and len(secret) >= 6 and secret in blob:
      raise RuntimeError("a credential value survived redaction; refusing to write the recording")
  violations = [v for exchange in exchanges for v in allowlist_violations(exchange)]
  if violations:
    raise RuntimeError(
      "recording holds values outside the redaction allowlist; refusing to write it: "
      + ", ".join(sorted(set(violations)))
    )


def redact_recording_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
  """Offline re-redaction of a recorded entry with the current allowlist (idempotent).

  Used by ``merge`` so staged JSON is never trusted, and to re-scrub the committed corpus
  when the allowlist tightens. The recorded ``expected`` outcome is untouched; callers
  replay the result and compare.
  """
  out = copy.deepcopy(dict(entry))
  counts: dict[str, int] = dict(out.get("redactions", {}))

  def bump(source: Mapping[str, int]) -> None:
    for rule, n in source.items():
      counts[rule] = counts.get(rule, 0) + n

  for exchange in out["exchanges"]:
    request = exchange["request"]
    request["url"] = _strip_query_values(request["url"])
    request["json"], rcounts = redact_request(request["json"], ())
    bump(rcounts)
    response = exchange["response"]
    headers, hcounts = redact_headers([(k, v) for k, v in response["headers"]], ())
    response["headers"] = [[k, v] for k, v in headers]
    bump(hcounts)
    original = decode_chunks(response["chunks"])
    body, bcounts = redact_body(b"".join(original), ())
    response["chunks"] = [encode_chunk(c) for c in split_like(body, original)]
    bump(bcounts)
  out["redactions"] = counts
  return out


def _rescrubbed(adapter_id: str, event_class: str, entry: Mapping[str, Any]) -> dict[str, Any]:
  """Re-redact ``entry`` and prove the adapter still reaches the recorded outcome and no value is outside the allowlists."""
  scrubbed = redact_recording_entry(entry)
  violations = [v for exchange in scrubbed["exchanges"] for v in allowlist_violations(exchange)]
  if violations:
    raise RuntimeError(f"{adapter_id}/{event_class}: re-redaction left: {', '.join(sorted(set(violations)))}")
  outcome = asyncio.run(replay_outcome(scrubbed, adapter_id))
  if redaction_comparable(outcome) != redaction_comparable(scrubbed["expected"]):
    raise RuntimeError(f"{adapter_id}/{event_class}: re-redaction changed the replayed outcome")
  scrubbed["expected"] = outcome
  return scrubbed


def _body_text_violations(text: str, violations: list[str]) -> None:
  def walk(node: Any, key: str | None) -> None:
    if isinstance(node, dict):
      for name, value in node.items():
        if not KEY_SHAPE_RE.fullmatch(name) or LONG_DIGITS_RE.search(name):
          violations.append("body key shape")
        walk(value, name.lower())
    elif isinstance(node, list):
      for item in node:
        walk(item, key)
    elif isinstance(node, bool) or node is None or key in BODY_KEEP_KEYS:
      return
    elif isinstance(node, str):
      masked = bool(re.fullmatch(r"x*", node)) or (key in BODY_ID_KEYS and re.fullmatch(r"x+\d+", node))
      if not masked:
        violations.append(f"body value under key {key!r}")
    elif node != 0:
      violations.append(f"body number under key {key!r}")

  with contextlib.suppress(ValueError):
    walk(json.loads(text), None)
    return
  for line in text.replace("\r", "").split("\n"):
    line = line.strip()
    if not line:
      continue
    field, _, payload = line.partition(":")
    payload = payload.strip()
    if field == "event" and re.fullmatch(r"[A-Za-z0-9._-]+", payload):
      continue
    if field == "data" and payload == "[DONE]":
      continue
    if field == "data":
      try:
        walk(json.loads(payload), None)
      except ValueError:
        violations.append("body data frame is not JSON")
      continue
    if field in ("", "id", "retry") and re.fullmatch(r"x*", payload):
      continue
    violations.append("body line outside SSE framing")


def allowlist_violations(exchange: Mapping[str, Any]) -> list[str]:
  """Names (never values) of everything in a recorded exchange the allowlists do not cover.

  Independent of the redactors: it reads the stored exchange and checks each header, request
  value and body value against ``HEADER_KEEP`` / ``BODY_KEEP_KEYS`` / ``BODY_ID_KEYS`` and the
  secret shapes, so a name the redactor never heard of fails here.
  """
  violations: list[str] = []
  request, response = exchange["request"], exchange["response"]
  _, _, query = str(request["url"]).partition("?")
  for pair in filter(None, query.split("&")):
    if pair.partition("=")[2] != REDACTED:
      violations.append("request url query value")
  walked = redact_request(request["json"], ())[0]
  if walked != request["json"]:
    violations.append("request json value outside allowlist")
  for name, value in response["headers"]:
    if name.lower() in HEADER_KEEP:
      if any(r.search(value.encode("utf-8")) for r in (EMAIL_RE, *TOKEN_RES.values())):
        violations.append(f"header {name.lower()} holds a secret shape")
    elif value != REDACTED:
      violations.append(f"header {name.lower()} not allowlisted")
  body = decode_body(response["chunks"])
  try:
    _body_text_violations(body.decode("utf-8"), violations)
  except UnicodeDecodeError:
    violations.append("body is not UTF-8")
  for rule, regex in (("email", EMAIL_RE), *TOKEN_RES.items()):
    if regex.search(body):
      violations.append(f"body holds a {rule} shape")
  return violations


def build_corpus(staged: Mapping[str, Mapping[str, Any]], *, revision: str,
                 extras: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
  """Assemble the committed corpus: staged recordings plus declaration-derived unsupported rows.

  A class with neither a staged recording nor a declaration-backed reason is written as
  ``missing`` so the corpus test fails on it; nothing here invents a recording or a reason.
  """
  corpus = empty_corpus(revision)
  for adapter_id, (provider_class, support) in sorted(installed().items()):
    facts = ADAPTER_FACTS[adapter_id]
    classes: dict[str, Any] = {}
    for event_class in EVENT_CLASSES:
      if adapter_id in CREDENTIAL_REMAINDER and event_class not in staged.get(adapter_id, {}):
        classes[event_class] = {
          "status": "remainder", "owner": CREDENTIAL_REMAINDER_OWNER,
          "ruling": CREDENTIAL_REMAINDER_RULING, "reason": CREDENTIAL_REMAINDER[adapter_id],
        }
        continue
      if adapter_id in QUOTA_GAP and event_class not in staged.get(adapter_id, {}):
        classes[event_class] = {"status": "quota_gap", "gap": QUOTA_GAP[adapter_id]}
        continue
      reason: str | None = None
      if event_class == "reasoning":
        reason = reasoning_supported(adapter_id, provider_class())
      elif event_class == "invalid_credential":
        reason = facts.no_credential_boundary
      elif event_class == "token_limit":
        reason = token_limit_supported(adapter_id, provider_class())
      if reason is not None:
        classes[event_class] = {"status": "unsupported", "reason": reason}
      elif event_class in staged.get(adapter_id, {}):
        classes[event_class] = {"status": "captured", "recording": staged[adapter_id][event_class]}
      else:
        classes[event_class] = {"status": "missing"}
    entry: dict[str, Any] = {
      "provider_class": provider_class.__name__,
      "routes": sorted(support.routes),
      "protocol_profiles": sorted(support.protocol_profiles),
      "classes": classes,
    }
    if facts.transport_note:
      entry["transport_note"] = facts.transport_note
    if extras and adapter_id in extras:
      entry.update(extras[adapter_id])
    corpus["adapters"][adapter_id] = entry
  return corpus


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest="cmd", required=True)
  cap = sub.add_parser("capture")
  cap.add_argument("--adapter", required=True)
  cap.add_argument("--class", dest="event_class", required=True, choices=sorted(EVENT_CLASSES))
  cap.add_argument("--out", required=True, help="staging JSON the recording is merged into")
  cap.add_argument("--credential-source", required=True,
                   help="reference naming where the credential came from (never a value)")
  cap.add_argument("--run-label", default=None)
  sub.add_parser("matrix")
  rel = sub.add_parser("relink", help="re-read each staged recording's spend-ledger rows")
  rel.add_argument("--staged", nargs="+", required=True)
  rsc = sub.add_parser("rescrub", help="offline: re-redact every committed recording with the current allowlist")
  rsc.add_argument("--corpus", default=str(CORPUS_PATH))
  mrg = sub.add_parser("merge")
  mrg.add_argument("--staged", nargs="+", required=True)
  mrg.add_argument("--revision", required=True)
  mrg.add_argument("--out", default=str(CORPUS_PATH))
  args = parser.parse_args(argv)
  if args.cmd == "matrix":
    for adapter_id, event_class in derived_matrix():
      print(adapter_id, event_class)
    return 0
  if args.cmd == "relink":
    for name in args.staged:
      path = Path(name)
      data = json.loads(path.read_text())
      for adapter_id, classes in data.items():
        for event_class, recording_entry in classes.items():
          if event_class == "_extras":
            continue
          capture = recording_entry["capture"]
          capture["ledger_rows"] = _ledger_rows(capture["spend_ledger_call_site"], adapter_id, event_class)
      path.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    return 0
  if args.cmd == "merge":
    staged: dict[str, dict[str, Any]] = {}
    extras: dict[str, dict[str, Any]] = {}
    for name in args.staged:
      for adapter_id, classes in json.loads(Path(name).read_text()).items():
        for event_class, recording_entry in classes.items():
          if event_class == "_extras":
            extras.setdefault(adapter_id, {}).update(recording_entry)
          else:
            staged.setdefault(adapter_id, {})[event_class] = _rescrubbed(adapter_id, event_class, recording_entry)
    save_corpus(build_corpus(staged, revision=args.revision, extras=extras), Path(args.out))
    return 0
  if args.cmd == "rescrub":
    corpus = load_corpus(Path(args.corpus))
    for adapter_id, adapter in corpus["adapters"].items():
      for event_class, cls_entry in adapter["classes"].items():
        if cls_entry["status"] == "captured":
          cls_entry["recording"] = _rescrubbed(adapter_id, event_class, cls_entry["recording"])
    save_corpus(corpus, Path(args.corpus))
    return 0
  label = args.run_label or uuid.uuid4().hex[:8]
  command = " ".join(["record_provider_responses.py", *(argv if argv is not None else sys.argv[1:])])
  recording_entry = asyncio.run(capture_class(
    args.adapter, args.event_class, run_label=label, credential_source=args.credential_source, command=command,
  ))
  out = Path(args.out)
  staged_file = json.loads(out.read_text()) if out.exists() else {}
  staged_file.setdefault(args.adapter, {})[args.event_class] = recording_entry
  out.write_text(json.dumps(staged_file, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
  print(json.dumps({"adapter": args.adapter, "class": args.event_class,
                    "status": recording_entry["exchanges"][-1]["response"]["status"],
                    "expected": recording_entry["expected"]}, default=str))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
