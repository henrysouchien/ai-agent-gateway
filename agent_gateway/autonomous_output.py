from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Pattern, Sequence, TypedDict

from ._io import _atomic_write_json, _read_json_object

_STATE_JSON_MARKER = "## STATE_UPDATE_JSON"
_JSON_FENCE_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_FENCE_OPENER_RE = re.compile(r"```json\s*(?=\{)")
_CLOSING_FENCE_RE = re.compile(r"\s*```")

class ApprovalReferences(TypedDict, total=False):
  approval_id: str
  job_id: str
  original_tool_call_id: str
  root_turn_id: str


@dataclass
class RunOutput:
  response: str
  tools_used: list[str]
  usage: dict[str, Any]
  error: str | None
  timed_out: bool
  operator_paused: bool = False
  exit_reason: str | None = None
  post_run_guard: dict[str, Any] | None = None
  session_recap: dict[str, Any] | None = None
  approval_refs: ApprovalReferences | None = None


def _extract_summary(text: str, limit: int = 1500) -> str:
  stripped = str(text or "").strip()
  if len(stripped) <= limit:
    return stripped
  return stripped[: limit - 3].rstrip() + "..."


def _ensure_string_list(value: Any) -> list[str]:
  if not isinstance(value, list):
    return []
  items: list[str] = []
  for item in value:
    if item is None:
      continue
    text = str(item).strip()
    if text:
      items.append(text)
  return items


def collect_run_output(
  event_log: Any,
  timed_out: bool,
  *,
  run_output_cls: type[RunOutput] = RunOutput,
) -> RunOutput:
  text_parts: list[str] = []
  tool_calls: list[str] = []
  usage: dict[str, Any] = {}
  session_recap: dict[str, Any] | None = None
  error_msg: str | None = None
  operator_paused = False
  terminal_seen = False
  exit_reason: str | None = None
  approval_refs: ApprovalReferences | None = None

  for entry in event_log.entries:
    event = entry.event
    event_type = event.get("type")
    if event_type == "session_recap":
      session_recap = event
      continue
    # A deferred log can carry a recap after terminal settlement. Keep the
    # first terminal's outcome and usage while reading those later snapshots.
    if terminal_seen:
      continue
    if event_type == "stream_retry":
      if event.get("settlement") != "preserve_partial":
        text_parts.clear()
        tool_calls.clear()
    elif event_type == "text_delta":
      text_parts.append(str(event.get("text", "")))
    elif event_type == "tool_call_start":
      tool_calls.append(str(event.get("tool_name", "")))
    elif event_type == "stream_complete":
      terminal_seen = True
      event_usage = event.get("usage")
      if isinstance(event_usage, dict):
        usage = event_usage
      disposition = event.get("terminal_disposition")
      if disposition == "awaiting_approval":
        exit_reason = "awaiting_approval"
        approval_refs = {}
        for key in ("approval_id", "job_id", "original_tool_call_id", "root_turn_id"):
          value = event.get(key)
          if isinstance(value, str) and value:
            approval_refs[key] = value
      elif disposition not in {"completed", "interrupted"}:
        error_msg = f"invalid_terminal_disposition: {disposition!r}"
      elif disposition == "interrupted":
        reason = str(event.get("reason") or "unspecified")
        if reason == "operator_pause":
          operator_paused = True
        elif reason == "timeout":
          pass
        else:
          error_msg = f"Autonomous run interrupted: {reason}"
    elif event_type == "operator_pause":
      operator_paused = True
    elif event_type == "interrupted" and event.get("reason") == "operator_pause":
      operator_paused = True
    elif event_type == "error":
      error_msg = str(event.get("error", "Autonomous run encountered an error"))
      terminal_seen = True

  if not terminal_seen:
    error_msg = "missing_terminal_event"

  return run_output_cls(
    response="".join(text_parts).strip(),
    tools_used=tool_calls,
    usage=usage,
    error=error_msg,
    timed_out=timed_out,
    operator_paused=operator_paused,
    session_recap=session_recap,
    exit_reason=exit_reason,
    approval_refs=approval_refs,
  )


def run_output_exit_code(run_output: RunOutput) -> int:
  if run_output.timed_out:
    return 124
  if run_output.exit_reason == "post_run_guard_failed":
    return 1
  if run_output.error:
    return 1
  return 0


def run_output_outcome(run_output: RunOutput) -> str:
  if run_output.timed_out:
    return "timeout"
  if run_output.exit_reason:
    return run_output.exit_reason
  if run_output.error:
    return "error"
  if run_output.operator_paused:
    return "operator_pause"
  return "success"


def mark_post_run_guard_failure(
  run_output: RunOutput,
  *,
  guard: str,
  message: str,
  details: dict[str, Any] | None = None,
) -> None:
  payload = {
    "guard": guard,
    "message": message,
  }
  if details:
    payload.update(details)
  run_output.error = message
  run_output.exit_reason = "post_run_guard_failed"
  run_output.post_run_guard = payload


def load_state(
  state_dir: str | Path,
  state_file: str = "state.json",
) -> dict[str, Any]:
  return _read_json_object(Path(state_dir) / state_file)


def save_state(
  state_dir: str | Path,
  state: dict[str, Any],
  state_file: str = "state.json",
) -> None:
  _atomic_write_json(Path(state_dir) / state_file, dict(state))


def extract_state_update(
  text: str,
  *,
  state_json_marker: str = _STATE_JSON_MARKER,
  json_fence_re: Pattern[str] = _JSON_FENCE_RE,
) -> dict[str, Any]:
  if not str(text or "").strip():
    return {}

  # One raw_decode parser serves every fence regex, so a "}" plus fence inside a JSON
  # string literal never truncates a block.
  opener_re, closer_re = _fence_parsers(json_fence_re)
  decoder = json.JSONDecoder()
  blocks: list[tuple[int, int, dict[str, Any]]] = []
  position = 0
  while (opener := opener_re.search(text, position)) is not None:
    brace_idx = _fence_brace_index(text, opener)
    if brace_idx < 0:
      position = max(opener.end(), opener.start() + 1)
      continue
    try:
      payload, end = decoder.raw_decode(text, brace_idx)
    except json.JSONDecodeError:
      position = max(opener.end(), opener.start() + 1)
      continue
    close_end = _fence_close_end(
      text,
      opener_start=opener.start(),
      brace_idx=brace_idx,
      end=end,
      json_fence_re=json_fence_re,
      closer_re=closer_re,
    )
    if close_end is not None and isinstance(payload, dict):
      blocks.append((opener.start(), close_end, payload))
      position = close_end
    else:
      position = max(opener.end(), opener.start() + 1)
  # The last outside-block marker is authoritative. blocks is ascending and disjoint,
  # so a marker inside a decoded block skips the whole block in one step.
  section_start = 0
  search_end = len(text)
  block_idx = len(blocks) - 1
  while (marker_idx := text.rfind(state_json_marker, 0, search_end)) >= 0:
    while block_idx >= 0 and blocks[block_idx][0] >= marker_idx:
      block_idx -= 1
    if block_idx >= 0 and marker_idx < blocks[block_idx][1]:
      search_end = blocks[block_idx][0]
      block_idx -= 1
      continue
    section_start = marker_idx
    break

  for start, _end, payload in reversed(blocks):
    if start >= section_start:
      return payload
  return {}


_CAPTURE_BRACE_GROUP_RE = re.compile(r"(?:\((?:\?P<[^>]+>)?)+\\\{.*?\\\}(?:\))+")


def _fence_parsers(json_fence_re: Pattern[str]) -> tuple[Pattern[str], Pattern[str]]:
  pattern = json_fence_re.pattern
  if pattern in (_JSON_FENCE_RE.pattern, _JSON_FENCE_OPENER_RE.pattern):
    if json_fence_re.flags == _JSON_FENCE_RE.flags:
      return _JSON_FENCE_OPENER_RE, _CLOSING_FENCE_RE
    return (
      re.compile(_JSON_FENCE_OPENER_RE.pattern, json_fence_re.flags),
      re.compile(_CLOSING_FENCE_RE.pattern, json_fence_re.flags),
    )
  if isinstance(pattern, str) and (group_match := _CAPTURE_BRACE_GROUP_RE.search(pattern)) is not None:
    prefix = pattern[: group_match.start()]
    suffix = pattern[group_match.end() :]
    try:
      return (
        re.compile(prefix + r"(?=\{)", json_fence_re.flags),
        re.compile(suffix or r"\s*```", json_fence_re.flags),
      )
    except re.error:
      pass
  return json_fence_re, _CLOSING_FENCE_RE


def _fence_close_end(
  text: str,
  *,
  opener_start: int,
  brace_idx: int,
  end: int,
  json_fence_re: Pattern[str],
  closer_re: Pattern[str],
) -> int | None:
  if json_fence_re is _JSON_FENCE_RE or json_fence_re is _JSON_FENCE_OPENER_RE:
    close_match = closer_re.match(text, end)
    return close_match.end() if close_match is not None else None
  # Validate the custom regex itself against the fence with the decoded JSON object
  # replaced by a stub ("{\n}" when multi-line, "{}" when single-line) free of inner
  # "}" or backticks, so inline flags like (?s:...) and custom closers are honored.
  stub = "{\n}" if "\n" in text[brace_idx:end] else "{}"
  prefix_len = brace_idx - opener_start
  probe = text[opener_start:brace_idx] + stub + text[end:]
  fence_match = json_fence_re.match(probe)
  if fence_match is None:
    return None
  if fence_match.end() > prefix_len + len(stub):
    return end + (fence_match.end() - prefix_len - len(stub))
  close_match = closer_re.match(text, end)
  return close_match.end() if close_match is not None else None
def _fence_brace_index(text: str, opener: re.Match[str]) -> int:
  if opener.lastindex and opener.start(1) >= 0 and text[opener.start(1):opener.start(1) + 1] == "{":
    return opener.start(1)
  if text[opener.end():opener.end() + 1] == "{":
    return opener.end()
  return text.find("{", opener.start(), opener.end())


def build_state_payload(
  previous_state: dict[str, Any],
  model_state: dict[str, Any],
  run_output: RunOutput,
  model_name: str = "",
  briefing_file: str = "",
  connected_servers: Iterable[str] | None = None,
  active_servers: Iterable[str] | None = None,
  extract_summary_fn: Callable[[str], str] | None = None,
  ensure_string_list_fn: Callable[[Any], list[str]] | None = None,
) -> dict[str, Any]:
  state: dict[str, Any] = {}
  if isinstance(previous_state, dict):
    state.update(previous_state)
  outcome = run_output_outcome(run_output)
  if outcome == "success" and isinstance(model_state, dict):
    state.update(model_state)

  summary_fn = extract_summary_fn or _extract_summary
  connected_server_names = sorted({str(name) for name in (connected_servers or []) if str(name).strip()})
  active_server_names = sorted({str(name) for name in (active_servers or []) if str(name).strip()})

  state["last_run"] = datetime.now(tz=timezone.utc).isoformat()
  state["model"] = model_name
  state["briefing_file"] = briefing_file
  state["timed_out"] = run_output.timed_out
  state["operator_paused"] = run_output.operator_paused
  state["last_outcome"] = outcome
  state["connected_servers"] = connected_server_names
  state["active_servers"] = active_server_names
  state["tools_used"] = sorted({name for name in run_output.tools_used if name})
  state["usage"] = run_output.usage
  state["session_recap"] = run_output.session_recap
  state["last_summary"] = summary_fn(run_output.response)
  if outcome == "awaiting_approval" and run_output.approval_refs is not None:
    state["approval_refs"] = dict(run_output.approval_refs)
  else:
    state.pop("approval_refs", None)

  if run_output.error:
    state["error"] = run_output.error
  else:
    state.pop("error", None)

  string_list_fn = ensure_string_list_fn or _ensure_string_list
  alerts = string_list_fn(state.get("alerts"))
  next_session = string_list_fn(state.get("next_session"))
  if alerts:
    state["alerts"] = alerts
  if next_session:
    state["next_session"] = next_session

  return state


def format_run_summary(
  run_output: RunOutput,
  label: str | None = None,
  state: dict[str, Any] | None = None,
  format_state_fn: Callable[[dict[str, Any]], str] | None = None,
  extract_summary_fn: Callable[..., str] | None = None,
) -> str:
  status = "timed out" if run_output.timed_out else "completed"
  if run_output.exit_reason == "awaiting_approval" and not run_output.timed_out:
    status = "awaiting approval"
  elif run_output.exit_reason == "post_run_guard_failed" and not run_output.timed_out:
    status = "post-run guard failed"
  elif run_output.error and not run_output.timed_out:
    status = "failed"
  elif run_output.operator_paused:
    status = "operator paused"

  usage = run_output.usage if isinstance(run_output.usage, dict) else {}
  in_tokens = usage.get("input_tokens", "?")
  out_tokens = usage.get("output_tokens", "?")
  est_cost = usage.get("estimated_cost", "?")
  tools_used = sorted({name for name in run_output.tools_used if name})
  tools_preview = ", ".join(tools_used[:8]) if tools_used else "none"
  if len(tools_used) > 8:
    tools_preview += f", ... (+{len(tools_used) - 8})"

  lines = [
    label or "Autonomous run",
    f"Status: {status}",
  ]
  if run_output.exit_reason == "awaiting_approval" and run_output.approval_refs:
    approval_id = run_output.approval_refs.get("approval_id")
    if approval_id:
      lines.append(f"Approval: {approval_id}")
  if isinstance(state, dict) and state.get("briefing_file"):
    lines.append(f"Briefing: {state['briefing_file']}")
  lines.extend([
    f"Usage: in={in_tokens} out={out_tokens} est_cost={est_cost}",
    f"Tools: {tools_preview}",
  ])

  if state and format_state_fn is not None:
    formatted_state = str(format_state_fn(state) or "").strip()
    if formatted_state:
      lines.extend(["", *formatted_state.splitlines()])

  summary = str(run_output.response or "").strip()
  if summary:
    lines.extend(["", "Summary:", summary])
  if run_output.exit_reason:
    lines.extend(["", f"Exit reason: {run_output.exit_reason}"])
  if run_output.post_run_guard:
    guard_name = run_output.post_run_guard.get("guard")
    if guard_name:
      lines.append(f"Post-run guard: {guard_name}")
  if run_output.error:
    lines.extend(["", f"Error: {run_output.error}"])

  return "\n".join(lines)


__all__ = [
  "RunOutput",
  "build_state_payload",
  "collect_run_output",
  "extract_state_update",
  "format_run_summary",
  "load_state",
  "mark_post_run_guard_failure",
  "run_output_exit_code",
  "run_output_outcome",
  "save_state",
]
