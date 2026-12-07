"""The recorded model-provider response corpus and its typed replay.

Case ``docs/queue/provider-response-corpus-recorded.md`` (Done-criterion 2, 3).

The denominator is derived, never listed: ``installed_adapter_providers()`` gives
the adapters, ``AdapterRouteSupport`` their routes, and ``record_provider_responses``
the six event classes (R1 text+usage, R2 tool use, R3 reasoning, R4 token-limit stop,
R5 invalid-request rejection, R6 invalid-credential rejection). Each (adapter, class)
is either a captured real recording or an unsupported entry whose reason is
re-derived here from the adapter's own declaration; a missing recording is a failure,
never a skip.

Replay runs the adapter's real ``ModelProvider.stream`` over the recorded bytes
(``record_provider_responses.Replayer``), so a regression in any adapter's request or
parse path changes a recorded outcome.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

import httpx
import pytest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
  sys.path.insert(0, str(TESTS_DIR))

import record_provider_responses as rec  # noqa: E402

_SECRET_SHAPES = (
  re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{12,}"),
  re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
  re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\."),
  re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
  re.compile(r"/Users/[A-Za-z0-9._-]+"),
)

CORPUS = rec.load_corpus()
INSTALLED = rec.installed()


def _entries() -> list[tuple[str, str, dict]]:
  out = []
  for adapter_id, entry in sorted(CORPUS["adapters"].items()):
    for event_class, cls_entry in sorted(entry["classes"].items()):
      out.append((adapter_id, event_class, cls_entry))
  return out


def _captured() -> list[tuple[str, str, dict]]:
  return [(a, c, e) for a, c, e in _entries() if e["status"] == "captured"]


def _run(coro):
  return asyncio.run(coro)


def _unsupported_reason(adapter_id: str, event_class: str) -> str | None:
  """The reason the adapter's own declaration gives for lacking a class, else None."""
  provider_class, _ = INSTALLED[adapter_id]
  facts = rec.ADAPTER_FACTS[adapter_id]
  if event_class == "reasoning":
    return rec.reasoning_supported(adapter_id, provider_class())
  if event_class == "invalid_credential":
    return facts.no_credential_boundary
  if event_class == "token_limit":
    return rec.token_limit_supported(adapter_id, provider_class())
  return None


def test_adapter_facts_table_matches_installed_adapters() -> None:
  assert set(rec.ADAPTER_FACTS) == set(INSTALLED)


def test_live_capture_client_has_a_finite_read_bound(monkeypatch) -> None:
  bounds: list[float | None] = []

  class Provider:
    def create_client(self, config, *, timeout=None):
      bounds.append(timeout)
      raise httpx.ReadTimeout("capture stream went silent")

  adapter_id = "ollama_cloud.chat_completions"
  monkeypatch.setattr(rec, "installed", lambda: {adapter_id: (Provider, object())})
  monkeypatch.setattr(rec, "request_spec", lambda *args: {"model": "test-model"})

  with pytest.raises(httpx.ReadTimeout, match="capture stream went silent"):
    _run(rec.capture_class(
      adapter_id, "text_usage", run_label="bounded", credential_source="test",
      command="offline factory regression", config_override={"api_key": "test-key"},
    ))

  assert len(bounds) == 1 and bounds[0] is not None and 0 < bounds[0] < float("inf")


def test_corpus_denominator_is_the_installed_adapters_by_event_classes() -> None:
  assert CORPUS["schema"] == rec.SCHEMA
  assert set(CORPUS["adapters"]) == set(INSTALLED)
  assert CORPUS["event_classes"] == rec.EVENT_CLASSES
  for adapter_id, entry in CORPUS["adapters"].items():
    assert set(entry["classes"]) == set(rec.EVENT_CLASSES), adapter_id


@pytest.mark.parametrize("adapter_id", sorted(INSTALLED))
def test_adapter_entry_states_its_declaration(adapter_id: str) -> None:
  provider_class, support = INSTALLED[adapter_id]
  entry = CORPUS["adapters"][adapter_id]
  assert entry["provider_class"] == provider_class.__name__
  assert entry["routes"] == sorted(support.routes)
  assert entry["protocol_profiles"] == sorted(support.protocol_profiles)


@pytest.mark.parametrize(
  "adapter_id,event_class,entry", _entries(), ids=lambda v: v if isinstance(v, str) else "",
)
def test_every_class_is_captured_or_declaration_unsupported(adapter_id, event_class, entry) -> None:
  if adapter_id in rec.CREDENTIAL_REMAINDER:
    assert entry == {
      "status": "remainder", "owner": rec.CREDENTIAL_REMAINDER_OWNER,
      "ruling": rec.CREDENTIAL_REMAINDER_RULING, "reason": rec.CREDENTIAL_REMAINDER[adapter_id],
    }, f"{adapter_id}/{event_class}: a remainder adapter holds a recording or a different record"
    return
  if entry["status"] == "quota_gap":
    assert adapter_id in rec.QUOTA_GAP and entry == {"status": "quota_gap", "gap": rec.QUOTA_GAP[adapter_id]}
    assert entry["gap"]["http_status"] == 429 and "exceeded_current_quota_error" in entry["gap"]["body"]
    return
  reason = _unsupported_reason(adapter_id, event_class)
  if reason is not None:
    assert entry["status"] == "unsupported"
    assert entry["reason"] == reason
    assert "credential" not in entry["reason"].lower() or event_class == "invalid_credential"
    return
  assert entry["status"] == "captured", (
    f"{adapter_id}/{event_class}: no recording; a missing credential or failed recorder "
    "is incomplete work, not an unsupported class"
  )


@pytest.mark.parametrize(
  "adapter_id,event_class,entry", _captured(), ids=lambda v: v if isinstance(v, str) else "",
)
def test_recording_provenance(adapter_id, event_class, entry) -> None:
  recording = entry["recording"]
  _, support = INSTALLED[adapter_id]
  assert recording["route"] in support.routes
  assert set(recording["routes_declared"]) == set(support.routes)
  capture = recording["capture"]
  assert re.fullmatch(r"[0-9a-f]{40}", capture["recorder_revision"])
  assert capture["command"].startswith("record_provider_responses.py capture")
  assert capture["credential_source"] and not any(
    shape.search(capture["credential_source"]) for shape in _SECRET_SHAPES
  )
  assert capture["ledger_rows"], "the capture has no spend-ledger correlation"
  for row in capture["ledger_rows"]:
    assert row["call_site"] == capture["spend_ledger_call_site"]
  assert recording["exchanges"], "no recorded response"
  for exchange in recording["exchanges"]:
    assert exchange["response"]["status"] >= 100
    assert exchange["response"]["headers"]




@pytest.mark.parametrize(
  "adapter_id,event_class,entry", _captured(), ids=lambda v: v if isinstance(v, str) else "",
)
def test_recording_is_redacted(adapter_id, event_class, entry) -> None:
  for exchange in entry["recording"]["exchanges"]:
    text = json.dumps(exchange, ensure_ascii=False)
    for shape in _SECRET_SHAPES:
      assert not shape.search(text), (adapter_id, event_class, shape.pattern)
    # Every header, request value and body value must be covered by an allowlist
    # (names only in the failure; never values).
    violations = rec.allowlist_violations(exchange)
    assert not violations, (adapter_id, event_class, sorted(set(violations)))


def _synthetic_exchange(headers, body: bytes, request_json=None) -> dict:
  return {
    "request": {"method": "POST", "url": "https://provider.invalid/v1/x", "json": request_json},
    "response": {"status": 200, "reason": "OK", "headers": headers, "chunks": [rec.encode_chunk(body)]},
  }


def test_allowlist_scan_rejects_what_it_does_not_name() -> None:
  clean = _synthetic_exchange(
    [["Content-Type", "application/json"]], b'{"model": "m", "usage": {"input_tokens": 3}}',
  )
  assert rec.allowlist_violations(clean) == []
  unlisted_header = _synthetic_exchange(
    [["X-Codex-Turn-State", "opaque-state-value"]], b'{"model": "m"}',
  )
  assert rec.allowlist_violations(unlisted_header) == ["header x-codex-turn-state not allowlisted"]
  unlisted_body = _synthetic_exchange(
    [["Content-Type", "application/json"]], b'{"model": "m", "sessionId": "abc-session-1", "tier": 123456789}',
  )
  assert sorted(rec.allowlist_violations(unlisted_body)) == [
    "body number under key 'tier'", "body value under key 'sessionid'",
  ]
  unlisted_request = _synthetic_exchange(
    [["Content-Type", "application/json"]], b"{}", {"model": "m", "sessionId": "abc-session-1"},
  )
  assert rec.allowlist_violations(unlisted_request) == ["request json value outside allowlist"]
  prose = _synthetic_exchange([["Content-Type", "text/plain"]], b"Account 4417 is suspended")
  assert rec.allowlist_violations(prose) == ["body line outside SSE framing"]


def test_headers_keep_only_allowlisted_names_case_insensitively() -> None:
  headers = [
    ("Content-Type", "text/event-stream"), ("CONTENT-LENGTH", "12"), ("X-Codex-Turn-State", "gAAAA-opaque"),
    ("proxy-status", "client-address-token"), ("Set-Cookie", "sid=abc"), ("X-Brand-New-Header", "v"),
  ]
  redacted, counts = rec.redact_headers(headers, ())
  assert redacted == [
    ("Content-Type", "text/event-stream"), ("CONTENT-LENGTH", "12"), ("X-Codex-Turn-State", rec.REDACTED),
    ("proxy-status", rec.REDACTED), ("Set-Cookie", rec.REDACTED), ("X-Brand-New-Header", rec.REDACTED),
  ]
  assert counts == {"header_not_allowlisted": 4}


def test_json_body_values_survive_only_under_allowlisted_keys() -> None:
  body = (
    b'{"model":"m","apiKey":"AKEY-123456","Account-Id":"acct-98765","user_id":123456789,'
    b'"user":"safety-id-0001","nested":{"accessToken":"tok-abcdef","tags":["a-secret","b-secret"],'
    b'"id":"resp_abcdef123456","call_id":"resp_abcdef123456","other_id":"resp_zzzzzz999999"},'
    b'"usage":{"input_tokens":17,"weird_count":4242},"text":"pong"}'
  )
  redacted, _ = rec.redact_body(body, ())
  assert len(redacted) == len(body)
  parsed = json.loads(redacted)
  assert parsed["model"] == "m" and parsed["text"] == "pong" and parsed["usage"]["input_tokens"] == 17
  for secret in (b"AKEY-123456", b"acct-98765", b"123456789", b"safety-id-0001", b"tok-abcdef",
                 b"a-secret", b"b-secret", b"abcdef123456", b"zzzzzz999999"):
    assert secret not in redacted
  assert parsed["usage"]["weird_count"] == 0
  assert parsed["nested"]["id"] == parsed["nested"]["call_id"] != parsed["nested"]["other_id"]
  assert re.fullmatch(r"x+\d+", parsed["nested"]["id"])
  assert rec.allowlist_violations(_synthetic_exchange([["Content-Type", "application/json"]], redacted)) == []


def test_sse_framing_survives_and_text_outside_it_does_not() -> None:
  body = (
    b"event: response.created\ndata: {\"id\":\"resp_abcdef123456\",\"sessionId\":\"sess-777\"}\n\n"
    b"id: evt-12345\n: keep-alive-note\ndata: [DONE]\n\n"
  )
  redacted, _ = rec.redact_body(body, ())
  assert len(redacted) == len(body)
  assert redacted.startswith(b"event: response.created\ndata: {")
  assert redacted.endswith(b"data: [DONE]\n\n")
  for secret in (b"abcdef123456", b"sess-777", b"evt-12345", b"keep-alive-note"):
    assert secret not in redacted
  assert rec.allowlist_violations(_synthetic_exchange([["Content-Type", "text/event-stream"]], redacted)) == []


def test_request_json_values_survive_only_under_allowlisted_keys() -> None:
  request = {"model": "m", "sessionId": "sess-777", "input": [{"role": "user", "content": "hi"}],
             "trajectory_id": "6105e153", "max_tokens": 16, "account": 424242}
  redacted, counts = rec.redact_request(request, ())
  assert redacted == {"model": "m", "sessionId": rec.REDACTED, "input": [{"role": "user", "content": "hi"}],
                      "trajectory_id": rec.REDACTED, "max_tokens": 16, "account": 0}
  assert counts == {"request_value_not_allowlisted": 3}


def test_summarize_preserves_tool_call_ids_and_catches_lost_ids() -> None:
  from types import SimpleNamespace

  def ev(kind: str, **kw):
    defaults = dict(
      type=kind, input_tokens=0, output_tokens=0, reasoning_tokens=0,
      cache_read_tokens=0, cache_creation_tokens=0, stop_reason="",
      request_input_tokens=None, text="", thinking_text="",
      tool_id="", tool_name="", tool_input_json="", tool_input=None,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)

  provider = SimpleNamespace()
  composite = [
    ev("message_start"),
    ev("tool_use_start", tool_id="xxxx3|xxxx2", tool_name="record_number"),
    ev("tool_use_delta", tool_input_json='{"n":7}'),
    ev("tool_use_end", tool_id="xxxx3|xxxx2", tool_input={"n": 7}),
    ev("message_end", stop_reason="tool_use", input_tokens=10, output_tokens=5),
  ]
  dropped = [
    ev("message_start"),
    ev("tool_use_start", tool_id="", tool_name="record_number"),
    ev("tool_use_delta", tool_input_json='{"n":7}'),
    ev("tool_use_end", tool_id="", tool_input={"n": 7}),
    ev("message_end", stop_reason="tool_use", input_tokens=10, output_tokens=5),
  ]
  stripped_suffix = [
    ev("message_start"),
    ev("tool_use_start", tool_id="xxxx3", tool_name="record_number"),
    ev("tool_use_delta", tool_input_json='{"n":7}'),
    ev("tool_use_end", tool_id="xxxx3", tool_input={"n": 7}),
    ev("message_end", stop_reason="tool_use", input_tokens=10, output_tokens=5),
  ]
  out_composite = rec.summarize(provider, composite, None)
  out_dropped = rec.summarize(provider, dropped, None)
  out_stripped = rec.summarize(provider, stripped_suffix, None)
  assert out_composite["tool_calls"][0]["id"] == "xxxx3|xxxx2"
  assert out_dropped["tool_calls"][0]["id"] == ""
  assert rec.comparable(out_dropped) != rec.comparable(out_composite)
  assert rec.comparable(out_stripped) != rec.comparable(out_composite)
  # Cross-redaction equivalence accepts renamed non-empty ids, never a dropped id.
  out_raw = rec.summarize(provider, [
    ev("message_start"),
    ev("tool_use_start", tool_id="call_abc|fc_def", tool_name="record_number"),
    ev("tool_use_delta", tool_input_json='{"n":7}'),
    ev("tool_use_end", tool_id="call_abc|fc_def", tool_input={"n": 7}),
    ev("message_end", stop_reason="tool_use", input_tokens=10, output_tokens=5),
  ], None)
  assert rec.redaction_comparable(out_composite) == rec.redaction_comparable(out_raw)
  assert rec.redaction_comparable(out_dropped) != rec.redaction_comparable(out_raw)


@pytest.mark.parametrize(
  "adapter_id,event_class,entry", _captured(), ids=lambda v: v if isinstance(v, str) else "",
)
def test_chunks_round_trip_reversibly(adapter_id, event_class, entry) -> None:
  for exchange in entry["recording"]["exchanges"]:
    chunks = exchange["response"]["chunks"]
    assert [rec.encode_chunk(c) for c in rec.decode_chunks(chunks)] == chunks


@pytest.mark.parametrize(
  "adapter_id,event_class,entry", _captured(), ids=lambda v: v if isinstance(v, str) else "",
)
def test_replay_through_the_adapter_stream_equals_the_recorded_outcome(adapter_id, event_class, entry) -> None:
  recording = entry["recording"]
  outcome = _run(rec.replay_outcome(recording, adapter_id))
  assert rec.comparable(outcome) == rec.comparable(recording["expected"])


def _classify(expected: dict) -> str:
  if expected["error"] is not None:
    return "error"
  return "success"


@pytest.mark.parametrize(
  "adapter_id,event_class,entry", _captured(), ids=lambda v: v if isinstance(v, str) else "",
)
def test_recorded_outcome_has_the_class_semantics(adapter_id, event_class, entry) -> None:
  expected = entry["recording"]["expected"]
  if event_class in rec.REJECTION_CLASSES:
    error = expected["error"]
    assert error is not None, "a rejection class recorded a successful completion"
    assert error["status_code"] is not None and 400 <= error["status_code"] < 500
    assert expected["message_end"] == 0
    if event_class == "invalid_credential":
      assert error["credential_failure"] in {"auth", "billing"}, error
    else:
      assert error["credential_failure"] != "auth", error
    return
  assert expected["error"] is None, expected["error"]
  assert expected["message_start"] == 1 and expected["message_end"] == 1
  assert expected["events"][-1] == "message_end"
  usage = expected["usage"]
  assert usage["input"] > 0 and usage["output"] > 0, usage
  if event_class == "text_usage":
    assert expected["text"].strip()
    assert not expected["tool_calls"]
  elif event_class == "tool_use":
    assert expected["tool_calls"], "no tool call recorded"
    for call in expected["tool_calls"]:
      assert call["id"] and not re.fullmatch(r"call-\d+", call["id"]), call["id"]
      assert call["name"] == "record_number"
      assert isinstance(call["input"], dict) and json.loads(call["arguments"] or "{}") == call["input"]
  elif event_class == "reasoning":
    assert (
      expected["thinking_chars_positive"] or "thinking_end" in expected["events"] or usage["reasoning"] > 0
    ), "the recording shows no reasoning"
  elif event_class == "token_limit":
    assert expected["stop_reason"].lower() in {"max_tokens", "length", "max_output_tokens", "incomplete"}, expected


def _framing(exchange: dict) -> str:
  content_type = next(
    (v for k, v in exchange["response"]["headers"] if k.lower() == "content-type"), "",
  ).split(";")[0].strip().lower()
  return content_type or "unknown"


def test_report_adapter_class_and_framing_coverage(request: pytest.FixtureRequest) -> None:
  entries = _entries()
  captured = [e for e in entries if e[2]["status"] == "captured"]
  unsupported = [e for e in entries if e[2]["status"] == "unsupported"]
  remainder = [e for e in entries if e[2]["status"] == "remainder"]
  quota = [e for e in entries if e[2]["status"] == "quota_gap"]
  framings: dict[str, int] = {}
  for _, _, entry in captured:
    for exchange in entry["recording"]["exchanges"]:
      key = _framing(exchange)
      framings[key] = framings.get(key, 0) + 1
  lines = [
    f"provider corpus: {len(INSTALLED)} adapters x {len(rec.EVENT_CLASSES)} classes = {len(entries)} cells",
    f"captured {len(captured)}, declaration-unsupported {len(unsupported)}, "
    f"{rec.CREDENTIAL_REMAINDER_OWNER} credential remainder {len(remainder)} "
    f"({', '.join(sorted({a for a, _, _ in remainder}))}); quota gap {len(quota)} "
    f"({', '.join(sorted({a for a, _, _ in quota}))})",
    "framing by response content-type: " + ", ".join(f"{k} x{v}" for k, v in sorted(framings.items())),
  ]
  for adapter_id, event_class, entry in unsupported:
    lines.append(f"unsupported {adapter_id}/{event_class}: {entry['reason']}")
  reporter = request.config.pluginmanager.get_plugin("terminalreporter")
  if reporter is not None:
    reporter.write_line("")
    for line in lines:
      reporter.write_line(line)
  assert len(captured) + len(unsupported) + len(remainder) + len(quota) == len(INSTALLED) * len(rec.EVENT_CLASSES)
