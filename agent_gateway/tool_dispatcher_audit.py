from __future__ import annotations

from datetime import datetime
import logging
import time
import inspect
from typing import Any, Callable

from .events import ApprovalDecisionSource

log = logging.getLogger("agent_gateway.tool_dispatcher_audit")


async def emit_execution_audit(
  request: Any | None,
  raw_tool_args: dict[str, Any],
  *,
  approval_store: Any | None,
  outcome: str,
  error_summary: str | None = None,
  boundary_sanitizer: Any | None = None,
) -> None:
  if request is None or approval_store is None:
    return
  emitter = getattr(approval_store, "audit_emitter", None)
  emit = getattr(emitter, "emit_execution_outcome", None) if emitter is not None else None
  if emit is None:
    log.warning(
      "Execution audit skipped: approval store has no audit emitter for %s (%s) | failure=true",
      getattr(request, "tool_name", "?"),
      outcome,
    )
    return
  raw_args = dict(raw_tool_args)
  try:
    kwargs = {
      "request": request,
      "raw_tool_args": raw_args,
      "outcome": outcome,
      "error_summary": error_summary,
    }
    try:
      parameters = inspect.signature(emit).parameters
    except (TypeError, ValueError):
      parameters = {}
    sanitizer_aware = (
      boundary_sanitizer is not None
      and "boundary_sanitizer" in parameters
    )
    if sanitizer_aware:
      kwargs["boundary_sanitizer"] = boundary_sanitizer
    elif boundary_sanitizer is not None:
      projected_args = boundary_sanitizer(
        raw_args,
        "approval_audit",
      )
      kwargs["raw_tool_args"] = (
        projected_args
        if isinstance(projected_args, dict)
        else {"_boundary_error": "<secret-sanitization-failed>"}
      )
      projected_error = boundary_sanitizer(
        error_summary,
        "approval_audit",
      )
      kwargs["error_summary"] = (
        projected_error
        if projected_error is None or isinstance(projected_error, str)
        else "<secret-sanitization-failed>"
      )
    await emit(**kwargs)
  finally:
    raw_args.clear()
    del raw_args


def _decided_at_epoch_seconds(value: Any) -> float | None:
  if value is None or isinstance(value, bool):
    return None
  if isinstance(value, datetime):
    return float(value.timestamp())
  if isinstance(value, (int, float)):
    return float(value)
  if isinstance(value, str) and value.strip():
    normalized = value.strip()
    if normalized.endswith("Z"):
      normalized = normalized[:-1] + "+00:00"
    try:
      return float(datetime.fromisoformat(normalized).timestamp())
    except ValueError:
      return None
  return None


def emit_approval_decided(
  event_log: Any | None,
  tool_call_id: str,
  tool_name: str,
  *,
  outcome: str,
  decision_source: ApprovalDecisionSource,
  allow_tool_type_applied: bool,
  approval_id: str | None = None,
  decision_reason: str | None = None,
  vote_decided_at: Any | None = None,
  time_fn: Callable[[], float] = time.time,
) -> dict[str, Any] | None:
  """Append the decision to ``event_log``; returns the appended event."""
  if event_log is None:
    return None
  observed_ts = float(time_fn())
  vote_epoch = _decided_at_epoch_seconds(vote_decided_at)
  if vote_epoch is not None and observed_ts < vote_epoch:
    observed_ts = vote_epoch
  event = {
    "type": "tool_approval_decided",
    "tool_call_id": tool_call_id,
    "tool_name": tool_name,
    "outcome": outcome,
    "decision_source": decision_source,
    "allow_tool_type_applied": allow_tool_type_applied,
    "ts": observed_ts,
  }
  if approval_id is not None:
    event["approval_id"] = approval_id
  if decision_reason is not None:
    event["decision_reason"] = decision_reason
  event_log.append(event)
  return event


__all__ = [
  "emit_approval_decided",
  "emit_execution_audit",
]
