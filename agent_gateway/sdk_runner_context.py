from __future__ import annotations

import copy
import inspect
import json
from typing import Any, Callable, Mapping, Sequence

from . import sdk_runner_helpers as _sdk_runner_helpers
from .model_bound_wire import serialize_model_bound_result
from .registry_scope import DeclaredRegistryScope
from .runner import ToolResultContext
from .secret_boundary import sanitize_boundary_value
from .tool_result_semantics import classify_semantic_tool_error


def normalize_context_surfaces(surfaces: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
  return [
    dict(surface)
    for surface in (surfaces or [])
    if isinstance(surface, dict)
  ]


def context_surface_records(runner: Any, *, logger: Any) -> list[dict[str, Any]]:
  if runner._context_surfaces_provider is None:
    return runner._normalize_context_surfaces(runner._context_surfaces_static)
  try:
    return runner._normalize_context_surfaces(runner._context_surfaces_provider())
  except Exception as exc:
    logger.warning(
      "[%s] context surface provider failed (non-fatal) | exception_type=%s",
      runner._sid,
      type(exc).__name__,
    )
    return runner._normalize_context_surfaces(runner._context_surfaces_static)


async def call_on_usage(
  runner: Any,
  usage_event: Any,
  *,
  logger: Any,
  usage_state: str = "succeeded",
  emit_commercial: bool = True,
) -> None:
  producer = getattr(runner, "_commercial_usage_producer", None)
  if emit_commercial and producer is not None:
    await producer.emit(usage_event, usage_state=usage_state)
  recorded = await runner._aggregator.record(usage_event)
  await runner._aggregator.set_turns(runner._num_turns)
  if not recorded or runner._summary_emitted:
    if producer is not None:
      mark_late = getattr(producer, "mark_late", None)
      if callable(mark_late):
        try:
          late_result = mark_late(usage_event.event_id)
          if inspect.isawaitable(late_result):
            await late_result
        except Exception as exc:
          logger.warning(
            "[%s] late commercial reconciliation failed | exception_type=%s",
            runner._sid,
            type(exc).__name__,
          )
    logger.warning("[%s] Usage event arrived after session summary emission: %s", runner._sid, usage_event.event_id)
    await runner._call_on_late_usage_event(usage_event)
    return
  if runner._on_usage is None:
    return
  try:
    result = runner._on_usage(usage_event)
    if inspect.isawaitable(result):
      await result
  except Exception as exc:
    logger.warning(
      "[%s] on_usage hook failed (non-fatal) | exception_type=%s",
      runner._sid,
      type(exc).__name__,
    )


async def call_on_late_usage_event(runner: Any, usage_event: Any, *, logger: Any) -> None:
  if runner._on_late_usage_event is None:
    return
  try:
    result = runner._on_late_usage_event(usage_event)
    if inspect.isawaitable(result):
      await result
  except Exception as exc:
    logger.warning(
      "[%s] on_late_usage_event hook failed (non-fatal) | exception_type=%s",
      runner._sid,
      type(exc).__name__,
    )


async def call_on_session_summary(runner: Any, summary: Any, *, logger: Any) -> None:
  producer = runner._commercial_usage_producer
  if producer is not None:
    reconcile = getattr(producer, "reconcile", None)
    if callable(reconcile):
      try:
        result = reconcile(summary)
        if not inspect.isawaitable(result):
          raise TypeError(
            f"object {type(result).__name__} can't be used in 'await' expression"
          )
        await result
      except Exception as exc:
        logger.warning(
          "[%s] commercial usage reconciliation failed | exception_type=%s",
          runner._sid,
          type(exc).__name__,
        )
  if runner._on_session_summary is None:
    return
  try:
    result = runner._on_session_summary(summary)
    if inspect.isawaitable(result):
      await result
  except Exception as exc:
    logger.warning(
      "[%s] on_session_summary hook failed (non-fatal) | exception_type=%s",
      runner._sid,
      type(exc).__name__,
    )


def call_on_tool_timing(
  runner: Any,
  *,
  tool_name: str,
  server: str | None,
  duration_ms: int,
  is_error: bool,
  result_bytes: int,
  logger: Any,
  tool_call_id: str | None = None,
  request_id: str | None = None,
) -> None:
  if runner._on_tool_timing is None:
    return
  try:
    kwargs: dict[str, Any] = {}
    if runner._on_tool_timing_accepts_context_surfaces:
      kwargs["context_surfaces"] = runner._context_surface_records()
    if getattr(runner, "_on_tool_timing_accepts_tool_call_id", False):
      kwargs["tool_call_id"] = tool_call_id
    if getattr(runner, "_on_tool_timing_accepts_request_id", False):
      kwargs["request_id"] = request_id
    if runner._on_tool_timing_accepts_user_id:
      kwargs["user_id"] = runner._usage_user_id
    runner._on_tool_timing(
      runner._session_id,
      tool_name,
      server,
      duration_ms,
      is_error,
      result_bytes,
      **kwargs,
    )
  except Exception as exc:
    logger.warning(
      "[%s] on_tool_timing hook failed (non-fatal) | exception_type=%s",
      runner._sid,
      type(exc).__name__,
    )


async def call_on_tool_result(runner: Any, ctx: ToolResultContext, *, logger: Any) -> list[dict[str, Any]]:
  if runner._on_tool_result is None:
    return []
  try:
    extra_blocks = await runner._on_tool_result(ctx)
  except Exception as exc:
    logger.warning(
      "[%s] on_tool_result hook failed (non-fatal) | exception_type=%s",
      runner._sid,
      type(exc).__name__,
    )
    return []
  if not extra_blocks:
    return []
  if isinstance(extra_blocks, list):
    return [block for block in extra_blocks if isinstance(block, dict)]
  return []


def build_prompt(messages: list[dict[str, Any]]) -> str:
  normalized: list[tuple[str, str]] = []
  for message in messages:
    role = str(message.get("role") or "user").strip().lower() or "user"
    content = str(message.get("content") or "")
    if not content:
      continue
    normalized.append((role, content))

  if not normalized:
    return ""
  if len(normalized) == 1 and normalized[0][0] == "user":
    return normalized[0][1]

  transcript = "\n\n".join(f"{role.upper()}: {content}" for role, content in normalized[:-1])
  last_role, last_content = normalized[-1]
  if last_role == "user":
    if transcript:
      return (
        "You are continuing a stateless conversation. Use the transcript below as prior context.\n\n"
        f"{transcript}\n\n"
        "Respond to the latest user message below.\n\n"
        f"USER: {last_content}"
      )
    return last_content

  combined = "\n\n".join(f"{role.upper()}: {content}" for role, content in normalized)
  return (
    "You are continuing a stateless conversation. Use the transcript below as prior context and continue appropriately.\n\n"
    f"{combined}"
  )


def make_result_entry(
  tool_call_id: str,
  result: Any | None,
  error: dict[str, Any] | None,
  *,
  is_error: bool | None = None,
) -> dict[str, Any]:
  if error is not None:
    return {
      "type": "tool_result",
      "tool_use_id": tool_call_id,
      "content": serialize_model_bound_result({"error": error}),
      "is_error": True,
    }
  entry: dict[str, Any] = {
    "type": "tool_result",
    "tool_use_id": tool_call_id,
    "content": serialize_model_bound_result(result),
  }
  if is_error is None:
    is_error = classify_semantic_tool_error(result) is not None
  if is_error:
    entry["is_error"] = True
  return entry


def format_additional_context(
  *,
  tool_name: str,
  result_entry: dict[str, Any],
  extra_blocks: Sequence[dict[str, Any]],
) -> str | None:
  parts: list[str] = []
  parsed = _sdk_runner_helpers.parse_result_payload(result_entry.get("content"))
  if isinstance(parsed, dict):
    warning = parsed.get("_runner_warning") or parsed.get("warning")
    if isinstance(warning, str) and warning.strip():
      parts.append(f"WARNING: {warning.strip()}")

    if result_entry.get("is_error") is True:
      summary = _sdk_runner_helpers.summarize_error_payload(parsed)
      parts.append(
        f"ERROR: The previous tool call ({tool_name}) returned a structured error: {summary}. "
        "Treat this result as a failure."
      )

  for block in extra_blocks:
    if block.get("_event_only"):
      continue
    block_type = str(block.get("type") or "")
    if block_type == "text":
      text = str(block.get("text") or "").strip()
      if text:
        parts.append(text)
      continue
    parts.append(json.dumps(block, default=str))

  if not parts:
    return None
  return "\n\n".join(part for part in parts if part)


async def run_tool_result_hooks(
  runner: Any,
  *,
  tool_call_id: str,
  tool_name: str,
  tool_input: dict[str, Any],
  redacted_tool_input: dict[str, Any],
  result: Any | None,
  error: dict[str, Any] | None,
  completion_event: Mapping[str, Any],
  registry_scope: DeclaredRegistryScope,
  logger: Any,
) -> tuple[str | None, dict[str, Any]]:
  """Run the result hook over the model copy, as the native runner does.

  Returns the additional context and the post-hook `tool_result` entry: the
  entry is the model copy the hook may have rewritten (content, `is_error`).
  """
  duration_ms = int(completion_event["duration_ms"])
  result_entry = runner._make_result_entry(
    tool_call_id,
    result,
    error,
    is_error=bool(completion_event["is_error"]),
  )
  provider_id_for_tool: Callable[[str], str | None] | None = (
    runner._provider_id_for_tool
  )
  extra_blocks = await runner._call_on_tool_result(
    ToolResultContext(
      registry_scope=copy.copy(registry_scope),
      tool_name=tool_name,
      tool_input=dict(tool_input),
      redacted_tool_input=copy.deepcopy(redacted_tool_input),
      result=result,
      error=error,
      duration_ms=duration_ms,
      tool_call_id=tool_call_id,
      session_id=runner._session_id,
      server=_sdk_runner_helpers.server_for_tool(tool_name),
      result_entry=result_entry,
      provider_id=(provider_id_for_tool(tool_name) if callable(provider_id_for_tool) else None),
      skill_run_id=runner._skill_run_id,
      workspace_dir=runner._workspace_dir,
      batch_id=getattr(runner, "_batch_id", None),
      dispatch=completion_event["dispatch"],
      boundary_sanitizer=lambda value, sink: sanitize_boundary_value(
        value,
        sink=sink,
        boundary=getattr(runner, "_secret_boundary", None),
      ),
    )
  )
  additional_context = runner._format_additional_context(
    tool_name=tool_name,
    result_entry=result_entry,
    extra_blocks=extra_blocks,
  )
  if additional_context:
    logger.info("[%s] Injecting additionalContext for %s", runner._sid, tool_name)
  return additional_context, result_entry


__all__ = [
  "run_tool_result_hooks",
  "build_prompt",
  "call_on_late_usage_event",
  "call_on_session_summary",
  "call_on_tool_result",
  "call_on_tool_timing",
  "call_on_usage",
  "context_surface_records",
  "format_additional_context",
  "make_result_entry",
  "normalize_context_surfaces",
]
