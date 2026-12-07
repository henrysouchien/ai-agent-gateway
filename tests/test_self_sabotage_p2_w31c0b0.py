from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from agent_gateway.approval_policy import TradeInstruction, TradeRecord
from agent_gateway.runner_hooks_lifecycle import RunnerHooksLifecycleMixin
from agent_gateway.runner_run_loop import MAX_TURNS_SYNTHESIS_REMINDER, RunnerRunLoopMixin
from agent_gateway.runner_soft_budget import SoftBudgetLadder
from agent_gateway.server_models import CHAT_ATTACHMENT_MAX_BYTES
from api.agent.shared.tool_defs.team import TEAM_ADD_MEMBER_TOOL_DEF
from mcp_servers.agents_mcp.gateway_client_helpers import PendingApproval, _pending_entry_payload


def test_f20_team_spawn_turn_budget_has_no_schema_maximum() -> None:
  props = TEAM_ADD_MEMBER_TOOL_DEF["input_schema"]["properties"]
  assert "maximum" not in props["turn_budget"]


def test_f22_attachment_limit_has_no_env_override_symbol() -> None:
  import agent_gateway.server_models as sm

  assert CHAT_ATTACHMENT_MAX_BYTES == 20 * 1024 * 1024
  assert not hasattr(sm, "CHAT_ATTACHMENT_MAX_BYTES_ENV")


def test_f25_trade_record_has_no_upper_bound_and_display_shows_all_instructions() -> None:
  instructions = tuple(
    TradeInstruction(
      instruction_id=f"ins_{i}",
      instruction_sha256="a" * 64,
      disclosure_version="v1",
      disclosure_sha256="b" * 64,
    )
    for i in range(300)
  )
  record = TradeRecord(act="place_order", instructions=instructions)
  assert len(record.instructions) == 300

  # Approval display shows every instruction (no 20-item cut).
  entry = PendingApproval(
    pending_id="p1",
    tool_name="place_order",
    tool_input={"instructions": [{"id": f"ins_{i}"} for i in range(35)]},
    hint="Approve basket",
    tool_call_id="tc_1",
    approval_id="ap_1",
    turn_state=SimpleNamespace(session=SimpleNamespace(session_id="sess_1")),  # type: ignore[arg-type]
    streaming_client=None,  # type: ignore[arg-type]
    response=None,  # type: ignore[arg-type]
    line_iter=None,  # type: ignore[arg-type]
    nonce="n1",
  )
  payload = _pending_entry_payload("p1", entry)
  assert len(payload["tool_input"]["instructions"]) == 35


@pytest.mark.asyncio
async def test_f34_supported_spend_ceiling_emits_final_before_abort() -> None:
  """Supported per-run dollar ceiling lets the agent emit a final answer before aborting."""

  class _Harness(RunnerHooksLifecycleMixin, RunnerRunLoopMixin):
    def __init__(self) -> None:
      self._events: list[dict[str, Any]] = []
      self._interrupted: list[tuple[str, dict[str, Any]]] = []
      self._request_boundary_stop_reason: str | None = None

    def _commercial_budget_stop_fields(self) -> dict[str, int] | None:
      return None

    def _append(self, event: dict[str, Any]) -> None:
      self._events.append(event)

    async def _emit_interrupted_event(
      self, reason: str, *, extra_fields: dict[str, Any] | None = None
    ) -> None:
      self._interrupted.append((reason, dict(extra_fields or {})))

  h = _Harness()
  h.set_spend_ceiling_usd(3.0)
  h._spend_ceiling_spent_usd = 3.25
  ladder = SoftBudgetLadder(turn_threshold=None, final_factor=2.0, grace_turns=2)
  # Until the ceiling's final fires, a forced final names the turn budget.
  assert h._forced_final_reminder_text == MAX_TURNS_SYNTHESIS_REMINDER

  first = await h._observe_provider_request_boundary(
    ladder,
    turn_count=2,
    continuing_segment=False,
    build_soft_budget_steer_event=lambda k, o, t: {"type": "steer", "kind": k, "obs": o, "thr": t},
    build_soft_budget_final_event=lambda k, o, t: {"type": "final", "kind": k, "obs": o, "thr": t},
    logger=logging.getLogger("test"),
  )
  assert first is not None
  assert first.stage == "final"
  assert any(e.get("type") == "budget_exceeded" for e in h._events)
  assert h._interrupted == []
  # The model is told the dollar ceiling, in dollars, not a turn budget.
  assert first.kind == "spend_usd"
  assert any(e.get("type") == "final" and e["kind"] == "spend_usd" for e in h._events)
  spend_notice = h._forced_final_reminder_text
  assert "$3.25" in spend_notice and "$3.00" in spend_notice
  assert "turn budget" not in spend_notice

  second = await h._observe_provider_request_boundary(
    ladder,
    turn_count=3,
    continuing_segment=False,
    build_soft_budget_steer_event=lambda k, o, t: {"type": "steer", "kind": k, "obs": o, "thr": t},
    build_soft_budget_final_event=lambda k, o, t: {"type": "final", "kind": k, "obs": o, "thr": t},
    logger=logging.getLogger("test"),
  )
  assert second is not None
  assert second.stage == "abort"
  assert h._request_boundary_stop_reason == "budget_exceeded"
  assert len(h._interrupted) == 1
