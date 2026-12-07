from __future__ import annotations

import math
from typing import Any, Mapping

from .money_confirmation import MONEY_CONFIRMED_TOOLS

# Fields a model might use to hand the card a summary of its own. A money call's
# card is what Risk served at the ask (``confirmation``, set by the dispatcher),
# so none of these survives on it.
_SUMMARY_ALIAS_FIELDS = frozenset({
  "approval_summary",
  "approvalSummary",
  "preview_summary",
  "previewSummary",
  "trade_preview",
  "tradePreview",
})


def enrich_trade_approval_args(
  tool_name: str,
  approval_args: Mapping[str, Any] | None,
) -> dict[str, Any]:
  """Attach trusted decision evidence to irreversible approval payloads."""

  enriched = dict(approval_args or {})
  normalized_tool = _policy_tool_name(tool_name)
  if normalized_tool == "apply_patch_proposal":
    undo_token_id = _text(
      enriched.get("source_model_writer_undo_token_id")
    )
    undo_effect = _text(enriched.get("source_model_writer_undo_effect"))
    undo_expires_at = enriched.get("source_model_writer_undo_expires_at")
    if (
      undo_token_id
      and undo_effect == "retired_after_apply"
      and isinstance(undo_expires_at, (int, float))
      and not isinstance(undo_expires_at, bool)
      and math.isfinite(undo_expires_at)
    ):
      consequence = (
        "Applying this proposal permanently retires the bound model-writer Undo "
        f"receipt {undo_token_id}. Deny this apply to preserve the restore option."
      )
      enriched["consequence"] = consequence
      enriched["approval_summary"] = {
        "proposal_id": _text(enriched.get("proposal_id")),
        "model_writer_undo": {
          "status": "will_be_retired_by_apply",
          "undo_token_id": undo_token_id,
          "undo_expires_at": float(undo_expires_at),
        },
        "operator_choice": (
          "Approve to promote the Thesis proposal, or deny and use "
          "fms_undo_model_writer_commit before the receipt expires."
        ),
      }
  if normalized_tool in MONEY_CONFIRMED_TOOLS:
    for field in _SUMMARY_ALIAS_FIELDS:
      enriched.pop(field, None)
  return enriched


def _text(value: Any) -> str:
  return str(value or "").strip()


def _policy_tool_name(tool_name: str) -> str:
  if tool_name.startswith("mcp__"):
    parts = tool_name.split("__", 2)
    if len(parts) == 3:
      return parts[2]
  return tool_name


__all__ = ["enrich_trade_approval_args"]
