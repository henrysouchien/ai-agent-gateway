"""Small, store-independent envelope for reviews of agent outputs."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence


DECISION_RECORD_SCHEMA_VERSION = 1


def build_decision_record(
  *,
  actor: str,
  verdict: str,
  object_kind: str,
  object_ref: Mapping[str, Any],
  reason: str | None = None,
  reason_tag: str | None = None,
  run: Mapping[str, Any] | None = None,
  decided_at: float | str | None = None,
) -> dict[str, Any]:
  """Describe a decision without constraining the owning seam's vocabulary."""
  record: dict[str, Any] = {
    "schema_version": DECISION_RECORD_SCHEMA_VERSION,
    "actor": actor,
    "verdict": verdict,
    "object_kind": object_kind,
    "object_ref": dict(object_ref),
    "reason": (reason.strip() or None) if reason is not None else None,
    "decided_at": time.time() if decided_at is None else decided_at,
  }
  normalized_tag = reason_tag.strip() if isinstance(reason_tag, str) else ""
  if normalized_tag:
    record["reason_tag"] = normalized_tag
  if run:
    record["run"] = dict(run)
  return record


def build_choice_card_decision_record(
  *,
  actor: str,
  decision_kind: str,
  options: Sequence[Mapping[str, Any]],
  hank_recommended_option_id: str,
  human_chosen_option_id: str,
  chosen_note: str | None = None,
  context: Any = None,
  ui_blocks_id: str | None = None,
  block_id: str | None = None,
  run: Mapping[str, Any] | None = None,
  decided_at: float | str | None = None,
) -> dict[str, Any]:
  """Build a canonical decision_record for a 1-click choice-card selection (w-9fd71d §3.4)."""
  if human_chosen_option_id == hank_recommended_option_id:
    verdict = "confirmed_recommended"
  elif human_chosen_option_id == "other":
    verdict = "other_note"
  else:
    verdict = "overrode_recommended"
  object_ref: dict[str, Any] = {
    "decision_kind": decision_kind,
    "options": [dict(opt) for opt in options],
    "hank_recommended_option_id": hank_recommended_option_id,
    "human_chosen_option_id": human_chosen_option_id,
  }
  if chosen_note is not None and chosen_note.strip():
    object_ref["chosen_note"] = chosen_note.strip()
  if context is not None:
    object_ref["context"] = context
  if ui_blocks_id is not None:
    object_ref["ui_blocks_id"] = ui_blocks_id
  if block_id is not None:
    object_ref["block_id"] = block_id
  return build_decision_record(
    actor=actor,
    verdict=verdict,
    object_kind="choice_card",
    object_ref=object_ref,
    reason=chosen_note,
    run=run,
    decided_at=decided_at,
  )


def run_pointer_from_context(tool_ctx: Any) -> dict[str, Any] | None:
  """Keep available trajectory join keys from an execution context."""
  pointer: dict[str, Any] = {}
  for key in ("session_id", "request_id", "skill_run_id", "control_run_id", "tool_call_id"):
    value = tool_ctx.get(key) if isinstance(tool_ctx, Mapping) else getattr(tool_ctx, key, None)
    if value is not None and value != "":
      pointer[key] = value
  return pointer or None
