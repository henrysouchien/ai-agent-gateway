from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_gateway.runner_run_loop import _try_reactive_compaction_retry
from agent_gateway.server_compaction import _extract_root_deliverable
from api.auth import is_excel_dev_bootstrap_enabled
from excel_chat_qa_harness.dispatch import mint_and_submit
from hank_model_transport.providers import codex_helpers, openai_responses_helpers
from hank_model_transport.providers.tool_input import ToolInputError


def test_d14_openai_responses_defers_partial_tool_call_until_incomplete_truncation() -> None:
  state = openai_responses_helpers._ResponsesStreamState()
  added = openai_responses_helpers.map_event(
    {
      "type": "response.output_item.added",
      "item": {"type": "function_call", "call_id": "call_1", "id": "fc_1", "name": "write_file"},
    },
    state,
  )
  assert [e.type for e in added] == ["tool_use_start"]
  # Partial JSON arrives at output_item.done BEFORE response.incomplete(max_output_tokens).
  done = openai_responses_helpers.map_event(
    {
      "type": "response.output_item.done",
      "item": {
        "type": "function_call",
        "call_id": "call_1",
        "id": "fc_1",
        "name": "write_file",
        "arguments": '{"path": "a.txt", "content": "unterminated',
      },
    },
    state,
  )
  assert done == []
  terminal = openai_responses_helpers.map_event(
    {
      "type": "response.incomplete",
      "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
    },
    state,
  )
  assert [e.type for e in terminal] == ["tool_use_truncated", "message_start", "message_end"]
  assert terminal[-1].stop_reason == "max_tokens"


def test_d14_codex_defers_partial_tool_call_and_maps_cancelled_to_error() -> None:
  state = codex_helpers._ResponsesStreamState()
  codex_helpers._map_event(
    {
      "type": "response.output_item.added",
      "item": {"type": "function_call", "call_id": "call_2", "id": "fc_2", "name": "write_file"},
    },
    state,
  )
  done = codex_helpers._map_event(
    {
      "type": "response.output_item.done",
      "item": {
        "type": "function_call",
        "call_id": "call_2",
        "id": "fc_2",
        "name": "write_file",
        "arguments": '{"partial": true',
      },
    },
    state,
  )
  assert done == []
  terminal = codex_helpers._map_event(
    {
      "type": "response.incomplete",
      "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
    },
    state,
  )
  assert terminal[0].type == "tool_use_truncated"
  assert terminal[-1].stop_reason == "max_tokens"

  # D15: cancelled Codex response maps to error, never end_turn.
  assert codex_helpers._map_stop_reason({"status": "cancelled"}, saw_tool_use=False) == "error"


def test_d14_openai_responses_raises_malformed_tool_json_on_completed() -> None:
  state = openai_responses_helpers._ResponsesStreamState()
  openai_responses_helpers.map_event(
    {
      "type": "response.output_item.added",
      "item": {"type": "function_call", "call_id": "call_3", "id": "fc_3", "name": "write_file"},
    },
    state,
  )
  openai_responses_helpers.map_event(
    {
      "type": "response.output_item.done",
      "item": {
        "type": "function_call",
        "call_id": "call_3",
        "id": "fc_3",
        "name": "write_file",
        "arguments": '{"bad": ',
      },
    },
    state,
  )
  with pytest.raises(ToolInputError):
    openai_responses_helpers.map_event(
      {"type": "response.completed", "response": {"status": "completed"}},
      state,
    )


@pytest.mark.asyncio
async def test_d15_paid_unapplied_summary_advances_usage_before_stream() -> None:
  """After a paid-but-unapplied summary, next_usage_before advances so summary tokens are not emitted twice."""
  usage_totals: dict[str, Any] = {"input_tokens": 100, "output_tokens": 20}
  usage_before_stream: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0}
  emitted: list[dict[str, Any]] = []

  class _FakeRunner:
    def _build_usage_event(self, *, model: str, usage_totals: dict[str, Any]) -> Any:
      return SimpleNamespace(model=model, usage=dict(usage_totals), cost_usd=0.01)

    async def _call_on_usage(self, event: Any) -> None:
      emitted.append(event.usage)

  def _delta_state(before: dict[str, Any], after: dict[str, Any]) -> Any:
    delta = {
      k: int(after.get(k, 0)) - int(before.get(k, 0))
      for k in ("input_tokens", "output_tokens")
    }
    return SimpleNamespace(usage=delta, has_tokens=any(v > 0 for v in delta.values()))

  async def _paid_unapplied_compaction(*, force: bool = False) -> bool:
    assert force is True
    # Summarizer spends 50/10 tokens and emits its own usage receipt, then returns False.
    usage_totals["input_tokens"] += 50
    usage_totals["output_tokens"] += 10
    emitted.append({"input_tokens": 50, "output_tokens": 10})
    return False

  retried, _, _, next_before = await _try_reactive_compaction_retry(
    _FakeRunner(),
    client=object(),
    config={},
    apply_portable_compaction=_paid_unapplied_compaction,
    is_context_window=True,
    reactive_retry_attempted=False,
    portable_compaction_applied=False,
    effective_compaction_trigger=100_000,
    native_compaction=False,
    settle_stream_usage=True,
    upstream_model="test-model",
    usage_before_stream=usage_before_stream,
    usage_totals=usage_totals,
    usage_delta_state_fn=_delta_state,
  )
  assert retried is False
  assert len(emitted) == 2
  # Remaining delta from next_before to usage_totals must be 0 (no 3rd duplicate receipt).
  assert next_before is not None
  remaining = _delta_state(next_before, usage_totals)
  assert remaining.has_tokens is False


def test_d20_compaction_prefers_client_root_over_unmarked_nudge_and_unwraps_operator_steer() -> None:
  messages = [
    {"role": "user", "origin": "client", "content": "Build the NVDA DCF model."},
    {"role": "assistant", "content": "Working on it."},
    {"role": "user", "content": "Legacy unmarked nudge text without origin."},
  ]
  assert _extract_root_deliverable(messages) == "Build the NVDA DCF model."

  steered = [
    {"role": "user", "origin": "client", "content": "Build the NVDA DCF model."},
    {
      "role": "user",
      "origin": "client",
      "content": "Operator update for this task:\n- id=op_1: Switch terminal growth to 3.5%.",
    },
  ]
  assert _extract_root_deliverable(steered) == "Switch terminal growth to 3.5%."


def test_auth_dev_bootstrap_refused_on_hosted_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("EXCEL_DEV_BOOTSTRAP_ISOLATED", "1")
  monkeypatch.setenv("EXCEL_DEV_BOOTSTRAP_EMAIL", "dev@example.com")
  monkeypatch.setenv("AWS_EXECUTION_ENV", "AWS_ECS_FARGATE")
  assert is_excel_dev_bootstrap_enabled() is False


@pytest.mark.asyncio
async def test_qa_dispatch_ui_card_fails_closed_without_policy_reader() -> None:
  async def _list_workbooks(*, user_id: str) -> list[dict[str, Any]]:
    return [{"gateway_session_id": "excel-1", "name": "Model.xlsx", "qa_ready": True}]

  relay = SimpleNamespace(list_workbooks=_list_workbooks)
  prepared, err = await mint_and_submit(
    relay=relay,  # type: ignore[arg-type]
    approval_store=object(),
    user_id="user_1",
    owner_user_id="user_1",
    gateway_session_id="gw_1",
    text="Update B2",
    approval_mode="ui_card",
    delegator_run_id="run_1",
    delegator_profile="analyst",
  )
  assert prepared is None
  assert err is not None
  assert err["http_status"] == 502
  assert err["code"] == "approval_policy_reader_unavailable"
