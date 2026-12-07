import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.approval_enrichment import enrich_trade_approval_args  # noqa: E402


_SPOOFED_SUMMARIES = {
  "approval_summary": {"ticker": "SPOOFED"},
  "approvalSummary": {"ticker": "SPOOFED"},
  "preview_summary": {"ticker": "SPOOFED"},
  "previewSummary": {"ticker": "SPOOFED"},
  "trade_preview": {"ticker": "SPOOFED"},
  "tradePreview": {"ticker": "SPOOFED"},
}


def test_proposal_apply_approval_declares_model_writer_undo_retirement() -> None:
  token_id = f"undo_{'a' * 32}"

  enriched = enrich_trade_approval_args(
    "apply_patch_proposal",
    {
      "proposal_id": "proposal-dcf",
      "confirm_apply": True,
      "source_model_writer_undo_token_id": token_id,
      "source_model_writer_undo_expires_at": 1_800_000_000.0,
      "source_model_writer_undo_effect": "retired_after_apply",
    },
  )

  assert token_id in enriched["consequence"]
  assert "permanently retires" in enriched["consequence"]
  assert enriched["approval_summary"] == {
    "proposal_id": "proposal-dcf",
    "model_writer_undo": {
      "status": "will_be_retired_by_apply",
      "undo_token_id": token_id,
      "undo_expires_at": 1_800_000_000.0,
    },
    "operator_choice": (
      "Approve to promote the Thesis proposal, or deny and use "
      "fms_undo_model_writer_commit before the receipt expires."
    ),
  }


def test_proposal_apply_approval_does_not_invent_undo_retirement() -> None:
  payload = {
    "proposal_id": "proposal-final-review",
    "confirm_apply": True,
  }

  assert enrich_trade_approval_args("apply_patch_proposal", payload) == payload


@pytest.mark.parametrize(
  ("tool_name", "arguments"),
  [
    ("execute_trade", {"preview_id": "pv-1"}),
    ("mcp__portfolio-trades-mcp__execute_trade", {"preview_id": "pv-1"}),
    ("execute_option_trade", {"preview_id": "pv-1"}),
    ("execute_futures_roll", {"preview_id": "pv-1"}),
    ("execute_basket_trade", {"preview_ids": '["pv-1","pv-2"]'}),
    ("cancel_order", {"account_id": "acct-1", "order_id": "ord-1"}),
  ],
)
def test_money_call_approval_args_drop_every_model_supplied_summary(
  tool_name: str, arguments: dict[str, object]
) -> None:
  # The card for a money call is what Risk served at the ask, never a summary the
  # call's own arguments carry; the enrichment adds none of its own.
  assert enrich_trade_approval_args(tool_name, {**arguments, **_SPOOFED_SUMMARIES}) == arguments


def test_non_money_tool_keeps_its_arguments() -> None:
  arguments = {"preview_id": "pv-1", "approval_summary": {"note": "kept"}}

  assert enrich_trade_approval_args("memory_write", arguments) == arguments
