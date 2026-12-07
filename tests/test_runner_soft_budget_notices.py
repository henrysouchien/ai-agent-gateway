"""Soft-budget steer and forced-final notices tell the model to state skipped parts plainly."""
from __future__ import annotations

from agent_gateway.runner_run_loop import MAX_TURNS_SYNTHESIS_REMINDER
from agent_gateway.runner_soft_budget import SOFT_BUDGET_STEER_NOTICE


def test_step_budget_notices_require_naming_skipped_parts_and_offering_continuation() -> None:
  for notice in (SOFT_BUDGET_STEER_NOTICE, MAX_TURNS_SYNTHESIS_REMINDER):
    lowered = notice.lower()
    assert "ran out of steps" in lowered
    assert "never another reason" in lowered
    assert "offer to continue" in lowered
    assert "next message" in lowered
