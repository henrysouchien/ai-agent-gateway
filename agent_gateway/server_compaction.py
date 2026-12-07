from __future__ import annotations

import copy
import json
import logging
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from hank_model_transport.capability_execution import BoundCapabilityExecution
from .child_result_trust import UNTRUSTED_CHILD_RESULTS_POLICY
from .provider_summarize import ProviderSummarizeResult, provider_summarize
from hank_model_transport.providers.base import ModelProvider
from hank_model_transport.runtime_helpers import select_run_max_tokens
from .runner_limits import compressible_message_tokens, estimate_tokens
from .runner_run_loop_defaults import CONTINUE_NUDGE
from model_authority.thinking import ThinkingLevel, parse_effort


LOGGER = logging.getLogger("agent_gateway.server_compaction")

TAIL_TOKEN_BUDGET = 24_000
MIN_COMPACT_GAIN_TOKENS = 60_000
SUMMARY_MAX_TOKENS = 8_192
# Output a summariser that spent SUMMARY_MAX_TOKENS reasoning gets on its one
# retry, on top of SUMMARY_MAX_TOKENS, fitted to the model's output ceiling.
SUMMARY_REASONING_ALLOWANCE_TOKENS = 16_384
RENDER_CHAR_BUDGET = 600_000
ACTIVE_INSTRUCTIONS_MAX_CHARS = 24_000
MIN_SUMMARY_CHARS = 200
CONTINUATION_NUDGE = "[History was compacted into the summary above. Continue the task from that summary.]"
PORTABLE_COMPACTION_ENV = "AGENT_GATEWAY_PORTABLE_COMPACTION"

DEFAULT_SERVER_COMPACTION_INSTRUCTIONS = """You are compacting a long tool-using agent conversation.

Do not call tools. Do not ask follow-up questions. Return text only.

Write the durable summary inside a <summary>...</summary> block.

The summary must preserve:
- the original root user deliverable on the very first line (never narrow the overall task deliverable to an in-flight invoke_skill stage's local output format such as a '## Skill Summary' receipt; an inline skill is one step inside the root deliverable)
- current working state and unfinished work across the full root deliverable
- if the conversation has been in a read-only inspection or diagnostic loop without yet committing a mutation/write batch (e.g., persisting correspondence, editing a model document, or rebuilding), explicitly state that no write has been committed yet and name the concrete next write/mutation call to execute immediately instead of re-reading the same state
- open tool threads, tool names, tool call ids, and expected next tool results
- decisions made, the rationale for those decisions, and rejected alternatives
- errors encountered and how they were fixed
- explicit user feedback and constraints
- exact identifiers, file paths, commands, URLs, tickers, dates, numbers, and code snippets that are needed to continue
- every number, quote or fact kept from a tool result keeps the `[S<n>]` source-map marker that result issued for it, written as it was shown; a fact kept without its marker is no longer citable

Prefer conclusions and state over raw bulk data. Include raw data only when it is necessary for the next step.
The <summary> content replaces the conversation you are compacting: after compaction it is the only record of that conversation left in the model context. The system prompt and any more recent messages not given to you here stay in context as they are."""

_SUMMARY_STRING_LIMIT = 2_000
_SUMMARY_LIST_PREVIEW_ITEMS = 3
_SUMMARY_MAX_DEPTH = 4
_SUMMARY_BULK_KEYS = {
  "articles",
  "content",
  "data",
  "documents",
  "filings",
  "final_tool_result_blocks",
  "holdings",
  "markdown",
  "metrics",
  "positions",
  "raw",
  "rows",
  "sections",
  "tables",
  "text",
}


@dataclass(frozen=True)
class CompactResult:
  applied: bool
  messages: list[dict[str, Any]]
  anchor_block: dict[str, Any] | None
  reason: str
  est_before: int
  est_after: int
  summary_chars: int
  # One usage per summarising provider call, in request order, each under the
  # bind that served it; empty when no summary was requested.
  summarize_usages: tuple[dict[str, Any], ...]


class SummaryResponseRejected(RuntimeError):
  def __init__(self, message: str, *, usage: dict[str, Any] | None = None) -> None:
    super().__init__(message)
    self.usage = usage


class SummaryEffortUnsupported(RuntimeError):
  """The bound turn effort cannot be preserved by the summary request."""


def portable_compaction_enabled() -> bool:
  value = os.environ.get(PORTABLE_COMPACTION_ENV)
  if value is None:
    return True
  return str(value).strip().lower() not in {"0", "false", "no"}


def _json_chars(value: Any) -> int:
  return len(json.dumps(value, ensure_ascii=False, default=str))


def _estimate_messages(messages: list[dict[str, Any]]) -> int:
  if not messages:
    return 0
  return estimate_tokens(json.dumps(messages, ensure_ascii=False, default=str))


def should_portable_compact(
  *,
  est_total_tokens: int,
  est_summarize_tokens: int,
  trigger: int | None,
  native_compaction: bool,
  failed_est_at: int | None = None,
  turn_count: int | None = None,
  last_compact_turn: int | None = None,
  last_compact_failed_turn: int | None = None,
  force: bool = False,
  est_static_floor_tokens: int = 0,
) -> tuple[bool, str]:
  if not portable_compaction_enabled():
    return False, "disabled_by_env"
  if native_compaction:
    return False, "native_model"
  if trigger is None or trigger <= 0:
    return False, "disabled"
  floor_tokens = max(0, int(est_static_floor_tokens))
  compressible_tokens = compressible_message_tokens(est_total_tokens, est_static_floor_tokens=floor_tokens)
  min_gain = (
    min(MIN_COMPACT_GAIN_TOKENS, max(1, int(trigger) // 2))
    if trigger is not None and 1_000 <= int(trigger) < MIN_COMPACT_GAIN_TOKENS
    else MIN_COMPACT_GAIN_TOKENS
  )
  effective_trigger = (
    max(min_gain + TAIL_TOKEN_BUDGET, int(trigger) - floor_tokens)
    if floor_tokens > 0 and trigger is not None and int(trigger) >= MIN_COMPACT_GAIN_TOKENS
    else (max(1, int(trigger) - floor_tokens) if floor_tokens > 0 and trigger is not None else trigger)
  )
  if not force and effective_trigger is not None and compressible_tokens < effective_trigger:
    return False, "below_trigger"
  if not force and turn_count is not None and last_compact_failed_turn == turn_count:
    return False, "failed_cooldown"
  if (
    not force
    and failed_est_at is not None
    and compressible_tokens < max(0, int(failed_est_at) - floor_tokens) + min_gain
  ):
    return False, "failed_cooldown"
  if not force and turn_count is not None and last_compact_turn == turn_count:
    return False, "already_compacted_turn"
  if est_summarize_tokens < min_gain:
    return False, "insufficient_gain"
  return True, "force" if force else "triggered"

def _omitted_marker(value: Any) -> str:
  if isinstance(value, str):
    return f"<omitted text chars={len(value)}>"
  if isinstance(value, dict):
    return f"<omitted object keys={len(value)}>"
  if isinstance(value, (list, tuple)):
    return f"<omitted list items={len(value)}>"
  return f"<omitted {type(value).__name__}>"


def _compact_for_summary(value: Any, *, depth: int = 0) -> Any:
  if depth >= _SUMMARY_MAX_DEPTH:
    return _omitted_marker(value)
  if isinstance(value, dict):
    compacted: dict[str, Any] = {}
    for key, item in value.items():
      key_text = str(key)
      if key_text in _SUMMARY_BULK_KEYS:
        compacted[key_text] = _omitted_marker(item)
      else:
        compacted[key_text] = _compact_for_summary(item, depth=depth + 1)
    return compacted
  if isinstance(value, (list, tuple)):
    if len(value) > _SUMMARY_LIST_PREVIEW_ITEMS:
      preview = [
        _compact_for_summary(item, depth=depth + 1)
        for item in value[:_SUMMARY_LIST_PREVIEW_ITEMS]
      ]
      preview.append(f"<omitted {len(value) - _SUMMARY_LIST_PREVIEW_ITEMS} item(s)>")
      return preview
    return [_compact_for_summary(item, depth=depth + 1) for item in value]
  if isinstance(value, str) and len(value) > _SUMMARY_STRING_LIMIT:
    return f"{value[:_SUMMARY_STRING_LIMIT]}... <truncated chars={len(value)}>"
  return value


def _content_text(content: Any) -> str:
  if isinstance(content, str):
    return content
  if not isinstance(content, list):
    return json.dumps(_compact_for_summary(content), ensure_ascii=False, default=str)
  parts: list[str] = []
  for block in content:
    if not isinstance(block, dict):
      parts.append(json.dumps(_compact_for_summary(block), ensure_ascii=False, default=str))
      continue
    block_type = str(block.get("type") or "")
    if block_type == "text":
      text = str(block.get("text") or "").strip()
      if text:
        parts.append(text)
    elif block_type == "thinking":
      thinking = str(block.get("thinking") or "").strip()
      if thinking:
        parts.append(f"[thinking] {thinking}")
    elif block_type in {"tool_use", "server_tool_use"}:
      name = str(block.get("name") or "tool")
      tool_id = str(block.get("id") or "")
      payload = json.dumps(_compact_for_summary(block.get("input")), ensure_ascii=False, default=str)
      parts.append(f"[tool_use] id={tool_id} name={name} input={payload}")
    elif block_type == "tool_result":
      tool_use_id = str(block.get("tool_use_id") or "")
      payload = json.dumps(_compact_for_summary(block.get("content")), ensure_ascii=False, default=str)
      parts.append(f"[tool_result] tool_use_id={tool_use_id} content={payload}")
    elif block_type == "compaction":
      summary = str(block.get("content") or "").strip()
      parts.append(f"[compaction] {summary}" if summary else "[compaction]")
    else:
      parts.append(json.dumps(_compact_for_summary(block), ensure_ascii=False, default=str))
  return "\n".join(part for part in parts if part).strip()


def render_messages_for_summary(
  messages: list[dict[str, Any]],
  *,
  char_budget: int = RENDER_CHAR_BUDGET,
) -> str:
  rendered: list[str] = []
  used = 0
  for index, message in enumerate(messages, start=1):
    role = str(message.get("role") or "unknown")
    provider = str(message.get("provider") or "")
    model = str(message.get("model") or "")
    stop_reason = str(message.get("stop_reason") or "")
    details = " ".join(
      part for part in [
        f"provider={provider}" if provider else "",
        f"model={model}" if model else "",
        f"stop={stop_reason}" if stop_reason else "",
      ] if part
    )
    body = _content_text(message.get("content")).strip()
    header = f"message[{index}] role={role}" + (f" {details}" if details else "")
    item = f"{header}\n{body}".strip()
    separator = "\n\n" if rendered else ""
    next_len = len(separator) + len(item)
    if used + next_len > char_budget:
      remaining = max(0, char_budget - used - len(separator))
      if remaining > 80:
        rendered.append(separator + item[:remaining] + f"\n[summary input truncated at {char_budget} chars]")
      break
    rendered.append(separator + item)
    used += next_len
  return "".join(rendered).strip()


def build_summary_prompt(rendered: str, instructions: str | None) -> str:
  compact_instructions = (instructions or DEFAULT_SERVER_COMPACTION_INSTRUCTIONS).strip()
  return (
    f"{compact_instructions}\n\n"
    "Conversation transcript to compact:\n"
    "<conversation>\n"
    f"{rendered.strip()}\n"
    "</conversation>\n\n"
    "Return text only. Write the durable summary inside <summary>...</summary> tags."
  ).strip()


def _tool_use_ids(message: dict[str, Any]) -> set[str]:
  content = message.get("content")
  if not isinstance(content, list):
    return set()
  return {
    str(block.get("id") or "")
    for block in content
    if isinstance(block, dict) and block.get("type") in {"tool_use", "server_tool_use"} and block.get("id")
  }


def _tool_result_ids(message: dict[str, Any]) -> set[str]:
  content = message.get("content")
  if not isinstance(content, list):
    return set()
  return {
    str(block.get("tool_use_id") or "")
    for block in content
    if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id")
  }


def _call_batch_start(messages: list[dict[str, Any]], index: int) -> int:
  """Index of the earliest assistant message whose tool calls the result
  message at `index` answers (its own index when no call is found)."""
  remaining = set(_tool_result_ids(messages[index]))
  start = index
  for call_index in range(index - 1, -1, -1):
    matched = _tool_use_ids(messages[call_index]) & remaining
    if matched:
      start = call_index
      remaining -= matched
      if not remaining:
        break
  return start


def split_messages_for_compact(
  messages: list[dict[str, Any]],
  *,
  tail_token_budget: int = TAIL_TOKEN_BUDGET,
  preserve_tool_result_ids: frozenset[str] | set[str] = frozenset(),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
  # The verbatim tail is a chronological suffix of complete units (a tool_use
  # message with its tool_result message, or one standalone message), bounded by
  # `tail_token_budget`. A unit that carries an undelivered result takes the
  # whole calling batch and every later continuation with it.
  tail_start = len(messages)
  preserve_start = len(messages)
  tail_messages: list[dict[str, Any]] | None = None
  used_tokens = 0
  if preserve_tool_result_ids:
    preserve_start = min(
      (
        _call_batch_start(messages, idx)
        for idx, msg in enumerate(messages)
        if _tool_result_ids(msg) & preserve_tool_result_ids
      ),
      default=len(messages),
    )
    if preserve_start < len(messages):
      tail_start = preserve_start
      tail_messages = copy.deepcopy(messages[tail_start:])
      preserve_tokens = _estimate_messages(tail_messages)
      if preserve_tokens > tail_token_budget:
        from .tool_result_compaction import (
          MODEL_TOOL_RESULT_MIN_CHARS,
          truncate_model_tool_result_content,
        )

        result_blocks = [
          block
          for msg in tail_messages
          if isinstance(msg.get("content"), list)
          for block in msg["content"]
          if isinstance(block, dict)
          and block.get("type") == "tool_result"
          and isinstance(block.get("content"), str)
        ]
        if result_blocks:
          # Subtract the exact non-result framing tokens of `tail_messages` and
          # floor per-block projection at `MODEL_TOOL_RESULT_MIN_CHARS` (4,000 chars,
          # `tool_result_compaction.py:17`) so undelivered results within the minimum
          # projection floor stay verbatim while oversized blocks are compacted in
          # place to fit `tail_token_budget` (`docs/design/harness-context-and-kernel-pass-through-2026-10-24.md:249`).
          result_tokens = sum(estimate_tokens(block["content"]) for block in result_blocks)
          non_result_tokens = max(0, preserve_tokens - result_tokens)
          available_result_tokens = max(0, tail_token_budget - non_result_tokens)
          per_block_max_chars = max(
            MODEL_TOOL_RESULT_MIN_CHARS,
            (available_result_tokens * 4) // len(result_blocks),
          )
          original_contents = [block["content"] for block in result_blocks]
          for _ in range(2):
            for block, raw_content in zip(result_blocks, original_contents):
              if len(raw_content) > per_block_max_chars:
                compacted_text, _ = truncate_model_tool_result_content(
                  raw_content,
                  tool_name="tool_result",
                  max_chars=per_block_max_chars,
                )
                block["content"] = compacted_text
            preserve_tokens = _estimate_messages(tail_messages)
            if preserve_tokens <= tail_token_budget or per_block_max_chars <= MODEL_TOOL_RESULT_MIN_CHARS:
              break
            excess_chars = ((preserve_tokens - tail_token_budget) * 4) // len(result_blocks) + 4
            per_block_max_chars = max(MODEL_TOOL_RESULT_MIN_CHARS, per_block_max_chars - excess_chars)
      used_tokens = preserve_tokens
  index = tail_start - 1
  while index >= 0:
    message = messages[index]
    result_ids = _tool_result_ids(message)
    if result_ids:
      if index <= 0 or not result_ids <= _tool_use_ids(messages[index - 1]):
        index -= 1
        continue
      unit = [dict(messages[index - 1]), dict(message)]
      start = index - 1
    elif _tool_use_ids(message):
      index -= 1
      continue
    else:
      unit = [dict(message)]
      start = index

    unit_tokens = _estimate_messages(unit)
    if used_tokens + unit_tokens > tail_token_budget:
      break
    if start <= 0 or _estimate_messages(messages[:start]) < max(MIN_COMPACT_GAIN_TOKENS, tail_token_budget):
      break
    tail_start = start
    used_tokens += unit_tokens
    index = start - 1

  if tail_messages is not None and tail_start < preserve_start:
    final_tail = [dict(message) for message in messages[tail_start:preserve_start]] + tail_messages
  elif tail_messages is not None:
    final_tail = tail_messages
  else:
    final_tail = [dict(message) for message in messages[tail_start:]]
  return (
    [dict(message) for message in messages[:tail_start]],
    final_tail,
  )


def apply_compaction_anchor(
  tail: list[dict[str, Any]],
  summary: str,
  *,
  provider: str,
  model: str,
) -> list[dict[str, Any]]:
  retained = []
  for message in tail:
    message = dict(message)
    if isinstance(message.get("content"), list):
      message["content"] = [
        block for block in message["content"]
        if not isinstance(block, dict) or block.get("type") != "compaction"
      ]
    if message.get("content"):
      retained.append(message)
  if not str(summary or "").strip():
    return retained or [{"role": "user", "content": CONTINUATION_NUDGE}]
  anchor_block = {"type": "compaction", "content": summary}
  anchor = {
    "role": "assistant",
    "content": [anchor_block],
    "provider": provider,
    "model": model,
    "stop_reason": "compaction",
  }
  # The summary is context, not the request: the nudge right after it tells the
  # next request to continue the task, ahead of any verbatim tail.
  return [anchor, {"role": "user", "content": CONTINUATION_NUDGE}, *retained]


_ANALYSIS_RE = re.compile(r"<analysis\b[^>]*>.*?</analysis>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_ANALYSIS_RE = re.compile(r"<analysis\b[^>]*>.*\Z", re.IGNORECASE | re.DOTALL)
_ANALYSIS_BODY_RE = re.compile(r"<analysis\b[^>]*>(.*?)(?:</analysis>|\Z)", re.IGNORECASE | re.DOTALL)
_SUMMARY_OPEN_TAG_RE = re.compile(r"<summary\b[^>]*>", re.IGNORECASE)
_SUMMARY_CLOSE_TAG_RE = re.compile(r"</summary\s*>", re.IGNORECASE)
_SUMMARY_OPEN_RE = re.compile(r"<summary\b", re.IGNORECASE)
# A reply that is this module's summary document, not an answer.
_SUMMARY_DOCUMENT_RE = re.compile(
  r"\s*(?:<analysis\b[^>]*>.*?</analysis>\s*)?<summary\b[^>]*>",
  re.IGNORECASE | re.DOTALL,
)
COMPACTION_SUMMARY_ANSWER_ERROR = (
  "compaction_summary_answer: the conversation history was condensed during this turn "
  "and the model replied with that condensed summary instead of continuing your request, "
  "so the reply was not used as the answer. Ask again or say \"continue\" to resume "
  "from the condensed history."
)


def is_compaction_summary_answer(text: str) -> bool:
  """Whether a model reply is a compaction summary document rather than an answer.

  The run loop asks this of a reply to the first request after a compaction;
  such a reply ends the turn with ``COMPACTION_SUMMARY_ANSWER_ERROR`` instead
  of becoming the answer.
  """
  return _SUMMARY_DOCUMENT_RE.match(str(text or "")) is not None


def _extract_summary_body(text: str) -> str:
  """The body of the model's `<summary>` block.

  The block runs from the last opener before the last close (or before the end,
  when the output budget cut the block off): a tag the model only mentions
  earlier, as reasoning about the requested format does, does not open it.
  """
  closes = list(_SUMMARY_CLOSE_TAG_RE.finditer(text))
  end = closes[-1].start() if closes else len(text)
  openers = list(_SUMMARY_OPEN_TAG_RE.finditer(text, 0, end))
  if not openers:
    return re.sub(r"</?summary\b[^>]*>", "", text, flags=re.IGNORECASE).strip()
  return text[openers[-1].end():end].strip()


def _strip_analysis_and_extract_summary(text: str) -> str:
  """The `<summary>` body of a model response, without its `<analysis>` scratchpad.

  A response the output budget cut off inside `<analysis>` (so `<summary>` is
  absent or only just opened) would leave less than ``MIN_SUMMARY_CHARS``;
  the analysis is then the only account of the conversation the model wrote,
  so it is kept, ahead of whatever `<summary>` text followed it.
  """
  raw = str(text or "")
  without_analysis = _ANALYSIS_RE.sub("", raw)
  # An `<analysis>` left open ends the text, unless a `<summary>` follows it:
  # one inside the summary body is the summary's own wording.
  summary_open = _SUMMARY_OPEN_RE.search(without_analysis)
  head = without_analysis if summary_open is None else without_analysis[:summary_open.start()]
  without_analysis = (
    _UNCLOSED_ANALYSIS_RE.sub("", head) + without_analysis[len(head):]
  ).strip()
  extracted = _extract_summary_body(without_analysis)
  if len(extracted) >= MIN_SUMMARY_CHARS:
    return extracted
  analysis = "\n".join(body.strip() for body in _ANALYSIS_BODY_RE.findall(raw) if body.strip())
  salvaged = "\n\n".join(part for part in (analysis, extracted) if part).strip()
  return salvaged if len(salvaged) >= MIN_SUMMARY_CHARS else extracted


_ROOT_DELIVERABLE_LINE_PREFIX = "Root deliverable: "
# `(?<!\s)`: a match starts only where a whitespace run starts, which is where the leftmost
# match starts anyway, so `.sub` still takes the leading whitespace with the receipt. Without
# it every position of a long whitespace run retried `\s*` (quadratic: 1.8 s for 12,500 spaces).
_STAGE_ONLY_RECEIPT_RE = re.compile(
  r"(?i)(?<!\s)\s*(?:final\s+|the\s+)?deliverable\s+of\s+(?:the\s+|this\s+)?(?:\*+)?current\s+stage(?:\*+)?[^.\n]*?##\s*Skill\s+Summary[^.\n]*?\.",
)
_TASK_HEADING_RE = re.compile(
  r"(?:^|\n)#+\s*Task[^\n]*\n+([^\n]+)",
  re.IGNORECASE,
)


# `SessionContextBuilder` replays a `session_recap` event as a user-role
# message under this heading (e.g. after an approval pause).
PREVIOUS_TURN_RECAP_HEADER = "## Previous turn recap"
_RUNNER_USER_TEXT_PREFIXES = (
  "[System:",
  "<background-",
  "<operator-",
  "<task-",
  "[History was compacted",
  "You stopped with ",
  "Current checklist (",
  "The analyst edited the checklist:",
  "[tool_result]",
  PREVIOUS_TURN_RECAP_HEADER,
)
_RUNNER_USER_TEXTS = frozenset({CONTINUATION_NUDGE, CONTINUE_NUDGE})


def is_runner_injected_user_text(text: str) -> bool:
  """Whether a user message's text is the runner's own words, not the analyst's.

  Owner of the text half of that fact for the compaction header and the todo
  checklist's turn scan: the max-tokens and continue nudges, system notices,
  background/operator/task notifications, the compaction continuation,
  checklist reminders, analyst-edit notes and the replayed previous-turn recap.
  """
  stripped = text.strip()
  return stripped in _RUNNER_USER_TEXTS or stripped.startswith(_RUNNER_USER_TEXT_PREFIXES)


def is_runner_injected_user_message(message: Mapping[str, Any]) -> bool:
  """Whether a user message was injected by the runner rather than sent by the analyst.

  Typed ``origin`` (``"runner"`` / ``"client"``) is authoritative whenever present
  (stamped by ``user_turn_message`` and replayed from durable ``user_message``
  rows). Prose-prefix sniffing is used only for unmarked legacy dicts.
  """
  origin = message.get("origin")
  if origin == "runner":
    return True
  if origin == "client":
    return False
  return is_runner_injected_user_text(_content_text(message.get("content")).strip())


def _real_user_prompt_text(message: dict[str, Any]) -> str | None:
  """The text of a user message that carries the analyst's request, else ``None``.

  Continuation nudges, checklist reminders, terminal-door reminders, citation
  revise instructions and analyst-edit notes carry ``origin="runner"``, and a
  ``tool_result`` batch is a tool's.
  """
  if str(message.get("role") or "") != "user":
    return None
  content = message.get("content")
  if isinstance(content, list) and any(
    isinstance(block, dict) and block.get("type") == "tool_result" for block in content
  ):
    return None
  if is_runner_injected_user_message(message):
    return None
  text = _content_text(content).strip()
  if not text:
    return None
  return text


def _latest_user_prompt_index(messages: list[dict[str, Any]]) -> int | None:
  explicit_client_index: int | None = None
  fallback_index: int | None = None
  for index in range(len(messages) - 1, -1, -1):
    if _real_user_prompt_text(messages[index]) is not None:
      if messages[index].get("origin") == "client":
        explicit_client_index = index
        break
      if fallback_index is None:
        fallback_index = index
  return explicit_client_index if explicit_client_index is not None else fallback_index


def _current_turn_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """The messages from the analyst's latest request on: an earlier request's
  skills and compaction headers describe a task that is finished."""
  latest = _latest_user_prompt_index(messages)
  return messages if latest is None else messages[latest:]


def _compaction_texts(messages: list[dict[str, Any]]) -> list[str]:
  texts: list[str] = []
  for message in messages:
    content = message.get("content")
    if not isinstance(content, list):
      continue
    for block in content:
      if isinstance(block, dict) and block.get("type") == "compaction":
        texts.append(str(block.get("content") or "").strip())
  return texts


def _message_has_inline_skill_or_stage_narrowing(messages: list[dict[str, Any]], summary: str) -> bool:
  if _STAGE_ONLY_RECEIPT_RE.search(summary) is not None or "## Skill Summary" in summary:
    return True
  current_turn = _current_turn_messages(messages)
  for message in current_turn:
    content = message.get("content")
    if not isinstance(content, list):
      continue
    for block in content:
      if isinstance(block, dict) and block.get("type") in {"tool_use", "server_tool_use"} and block.get("name") == "invoke_skill":
        return True
  return any(
    text.startswith(_ROOT_DELIVERABLE_LINE_PREFIX) or "## Skill Summary" in text
    for text in _compaction_texts(current_turn)
  )


def _extract_root_deliverable(messages: list[dict[str, Any]]) -> str | None:
  """The current turn's request: the latest real user prompt's first line.

  Only when no user prompt survives in ``messages`` (every one was compacted
  into an anchor) does the anchor's own ``Root deliverable:`` line, or its
  ``Task`` heading, stand for it.
  """
  latest = _latest_user_prompt_index(messages)
  current_turn = messages if latest is None else messages[latest:]
  if latest is not None:
    text = _real_user_prompt_text(messages[latest]) or ""
    head = text.split("\n\n## Current Session Context", 1)[0].strip()
    non_empty_lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
    if non_empty_lines:
      first_line = non_empty_lines[0]
      if (
        first_line in {"Operator update for this task:", "Operator evidence for this task:"}
        and len(non_empty_lines) > 1
      ):
        steer_line = non_empty_lines[1]
        steer_line = re.sub(r"^-\s*id=[^:]+:\s*", "", steer_line).strip()
        if steer_line:
          first_line = steer_line
      return first_line
  compactions = _compaction_texts(current_turn)
  for comp_text in compactions:
    if comp_text.startswith(_ROOT_DELIVERABLE_LINE_PREFIX):
      first = comp_text.splitlines()[0][len(_ROOT_DELIVERABLE_LINE_PREFIX):].strip()
      if first:
        return first
  for comp_text in compactions:
    match = _TASK_HEADING_RE.search(_STAGE_ONLY_RECEIPT_RE.sub("", comp_text))
    if match:
      task_line = match.group(1).strip()
      if task_line:
        return task_line
  return None


def _tool_payload_dicts(content: Any) -> list[dict[str, Any]]:
  if isinstance(content, dict):
    return [content]
  if isinstance(content, str):
    candidates = [content]
  elif isinstance(content, list):
    candidates = [
      str(item.get("text") or "") if isinstance(item, dict) else str(item)
      for item in content
      if not isinstance(item, dict) or item.get("type") == "text"
    ]
  else:
    return []
  payloads: list[dict[str, Any]] = []
  for candidate in candidates:
    try:
      parsed = json.loads(candidate)
    except (TypeError, ValueError):
      continue
    if isinstance(parsed, dict):
      payloads.append(parsed)
  return payloads


_STATE_MAP_LIST_LIMIT = 40
_STATE_MAP_ID_CHARS = 200
_STATE_MAP_DESCRIPTION_CHARS = 80
_ROOT_CAUSE_LIST_KEYS = ("root_causes", "findings", "failed_checks")
_ROOT_CAUSE_CODE_KEYS = ("code", "check_id")
_ROOT_CAUSE_TOOLS = frozenset({"check_model", "build_model"})


def _state_map_id(value: Any) -> str | None:
  if isinstance(value, bool) or not isinstance(value, (str, int)):
    return None
  text = str(value).strip()
  return text if text and len(text) <= _STATE_MAP_ID_CHARS else None


def _payload_item_ids(source: dict[str, Any]) -> list[str]:
  found: list[str] = []
  value = _state_map_id(source.get("item_id"))
  if value is not None:
    found.append(value)
  item_ids = source.get("item_ids")
  if isinstance(item_ids, list):
    found.extend(text for text in (_state_map_id(item) for item in item_ids) if text is not None)
  ops = source.get("ops")
  if isinstance(ops, list):
    for op in ops:
      if isinstance(op, dict):
        value = _state_map_id(op.get("item_id"))
        if value is not None:
          found.append(value)
  return found


def _payload_root_cause_codes(source: dict[str, Any]) -> list[str]:
  found: list[str] = []
  containers: list[dict[str, Any]] = [source]
  for nested_key in ("evaluated_view", "validation"):
    nested = source.get(nested_key)
    if isinstance(nested, dict):
      containers.append(nested)
  for container in containers:
    for key in _ROOT_CAUSE_LIST_KEYS:
      entries = container.get(key)
      if not isinstance(entries, list):
        continue
      for entry in entries:
        if isinstance(entry, dict):
          matched_code = False
          for code_key in _ROOT_CAUSE_CODE_KEYS:
            value = _state_map_id(entry.get(code_key))
            if value is not None:
              found.append(value)
              matched_code = True
          if not matched_code:
            root_item = _state_map_id(entry.get("root_item_id"))
            reason = _state_map_id(entry.get("reason"))
            if root_item is not None:
              found.append(f"{root_item}:{reason}" if reason is not None else root_item)
        else:
          value = _state_map_id(entry)
          if value is not None:
            found.append(value)
  return found


def _describe_kernel_local(value: Any) -> str:
  if isinstance(value, dict):
    kind = value.get("type")
    text = str(kind).strip() if isinstance(kind, str) and kind.strip() else "?"
    shape = value.get("shape")
    if shape is not None:
      text += shape if isinstance(shape, str) else json.dumps(shape, separators=(",", ":"), default=str)
    return text[:_STATE_MAP_DESCRIPTION_CHARS]
  return str(value).strip()[:_STATE_MAP_DESCRIPTION_CHARS]


def _payload_kernel_locals(source: dict[str, Any]) -> dict[str, str]:
  value = source.get("kernel_locals")
  found: dict[str, str] = {}
  if isinstance(value, dict):
    for name, description in value.items():
      text = _describe_kernel_local(description)
      if str(name).strip() and text:
        found[str(name).strip()] = text
  elif isinstance(value, list):
    for entry in value:
      if isinstance(entry, dict) and str(entry.get("name") or "").strip():
        text = _describe_kernel_local({key: item for key, item in entry.items() if key != "name"})
        found[str(entry["name"]).strip()] = text
      elif isinstance(entry, str):
        name, _, description = entry.partition(":")
        if name.strip():
          found[name.strip()] = description.strip()[:_STATE_MAP_DESCRIPTION_CHARS] or "?"
  return found


def _state_map_list(label: str, values: list[str]) -> str:
  return f"{label}=[{', '.join(values[-_STATE_MAP_LIST_LIMIT:])}]"


_ISSUED_SOURCE_MARKER = re.compile(r"\[S(\d+)\]")
# Financial-read tools inline `[S<n>]` cell markers directly into their
# rendered `tool_result` body and omit those rows from `[citation envelope]`.
_INLINE_ISSUED_SOURCE_TOOLS = frozenset({"read_statement", "read_line_item", "find_line_items"})


def _extract_deterministic_state_map(
  messages: list[dict[str, Any]],
  *,
  kernel_locals: Mapping[str, Any] | None = None,
) -> str | None:
  """One `[STATE MAP]` line of the identifiers a model cannot re-derive after
  compaction, read from the current turn's tool calls and results and the
  kernel's live `user_ns` variable map. None when the turn carries none.

  `issued_sources=S1..S<max>` is the session source registry's range as the
  turn's tool results showed it: rows are minted contiguously, so the highest
  marker is the range (R33 B2-7: 1,137 rows issued before the cut, none in the
  summary, and the model told the analyst the chips were not surfaced)."""
  research_file_id: int | str | None = None
  context_ref: str | None = None
  revision: int | str | None = None
  inspected_items: dict[str, None] = {}
  open_root_causes: dict[str, None] | None = None
  live_locals: dict[str, str] = {}
  if isinstance(kernel_locals, Mapping):
    for name, description in kernel_locals.items():
      text = _describe_kernel_local(description)
      if str(name).strip() and text:
        live_locals[str(name).strip()] = text
  tool_names: dict[str, str] = {}
  issued_max = 0
  for message in _current_turn_messages(messages):
    content = message.get("content")
    if not isinstance(content, list):
      continue
    for block in content:
      if not isinstance(block, dict):
        continue
      block_type = block.get("type")
      if block_type == "tool_use":
        name = str(block.get("name") or "")
        tool_names[str(block.get("id") or "")] = name
        block_input = block.get("input")
        sources = [block_input] if isinstance(block_input, dict) else []
        is_model_document = name == "model_document"
        is_root_cause_tool = False
      elif block_type == "tool_result":
        name = tool_names.get(str(block.get("tool_use_id") or ""), "")
        sources = _tool_payload_dicts(block.get("content"))
        is_model_document = name == "model_document"
        is_root_cause_tool = name in _ROOT_CAUSE_TOOLS
      elif block_type == "text" and message.get("role") == "user":
        # Only actual citation-envelope blocks issue `[S<n>]` source handles;
        # never scan arbitrary user prose for `[S99999]` markers.
        raw_text = str(block.get("text") or "")
        if raw_text.lstrip().startswith("[citation envelope]"):
          for index in _ISSUED_SOURCE_MARKER.findall(raw_text):
            issued_max = max(issued_max, int(index))
        continue
      else:
        continue
      if is_root_cause_tool:
        open_root_causes = {}
      for source in sources:
        value = source.get("research_file_id")
        if isinstance(value, (int, str)) and not isinstance(value, bool) and str(value).strip():
          research_file_id = value
        value = source.get("context_ref")
        if isinstance(value, str) and value.strip():
          context_ref = value.strip()
        value = source.get("revision")
        if is_model_document and isinstance(value, (int, str)) and not isinstance(value, bool) and str(value).strip():
          revision = value
        if is_model_document:
          for item_id in _payload_item_ids(source):
            inspected_items.pop(item_id, None)
            inspected_items[item_id] = None
        if is_root_cause_tool and open_root_causes is not None:
          for code in _payload_root_cause_codes(source):
            open_root_causes[code] = None
        if block_type == "tool_result":
          for local_name, description in _payload_kernel_locals(source).items():
            if description:
              live_locals[local_name] = description
      if block_type == "tool_result" and name.split("__")[-1] in _INLINE_ISSUED_SOURCE_TOOLS:
        for index in _ISSUED_SOURCE_MARKER.findall(json.dumps(block.get("content"), ensure_ascii=False)):
          issued_max = max(issued_max, int(index))
  parts: list[str] = []
  if research_file_id is not None:
    parts.append(f"research_file_id={research_file_id}")
  if context_ref is not None:
    parts.append(f"context_ref={context_ref}")
  if revision is not None:
    parts.append(f"model_document_revision={revision}")
  if inspected_items:
    parts.append(_state_map_list("inspected_items", list(inspected_items)))
  if open_root_causes is not None:
    parts.append(_state_map_list("open_root_causes", list(open_root_causes)))
  if live_locals:
    parts.append(_state_map_list("kernel_locals", [f"{name}:{kind}" for name, kind in live_locals.items()]))
  if issued_max:
    parts.append(f"issued_sources=S1..S{issued_max}")
  if not parts:
    return None
  return "[STATE MAP] " + " | ".join(parts)


def _with_root_deliverable_line(cleaned: str, messages: list[dict[str, Any]]) -> str:
  if not cleaned.startswith(_ROOT_DELIVERABLE_LINE_PREFIX) and not _message_has_inline_skill_or_stage_narrowing(messages, cleaned):
    return cleaned
  root_deliverable = _extract_root_deliverable(messages)
  cleaned = _STAGE_ONLY_RECEIPT_RE.sub("", cleaned).strip()
  if not root_deliverable:
    return cleaned
  lines = cleaned.splitlines()
  if lines and lines[0].startswith(_ROOT_DELIVERABLE_LINE_PREFIX):
    lines[0] = f"{_ROOT_DELIVERABLE_LINE_PREFIX}{root_deliverable}"
    return "\n".join(lines).strip()
  return f"{_ROOT_DELIVERABLE_LINE_PREFIX}{root_deliverable}\n\n{cleaned}"


# A loaded skill (`invoke_skill`) or methodology section (`docs_fetch`) is text
# the model was told to follow for the rest of the request, but a summary only
# paraphrases it (the rendered path sees a truncated preview). The anchor therefore
# carries the current request's instruction results verbatim after the summary,
# and a later compaction carries that block forward from the anchor it replaces.
_INSTRUCTION_TOOLS = frozenset({"invoke_skill", "docs_fetch"})
_METHODOLOGY_DOC_PREFIXES = ("sia:methodology/", "methodology/")
_ACTIVE_INSTRUCTIONS_HEADER = (
  "[ACTIVE INSTRUCTIONS] Skill and methodology text loaded for the current request, "
  "verbatim from its tool results; it still governs the remaining work."
)
_ACTIVE_INSTRUCTION_ENTRY_RE = re.compile(r"(?m)^<<< ((?:invoke_skill|docs_fetch) \{.*\}) >>>$")


def _is_governing_instruction_call(tool_name: Any, tool_input: Any) -> bool:
  if tool_name == "invoke_skill":
    return True
  if tool_name == "docs_fetch" and isinstance(tool_input, Mapping):
    doc_id = str(tool_input.get("doc_id") or "").strip()
    return doc_id.startswith(_METHODOLOGY_DOC_PREFIXES)
  return False


def _is_governing_carried_entry_key(entry_key: str) -> bool:
  if entry_key.startswith("invoke_skill "):
    return True
  if entry_key.startswith("docs_fetch "):
    try:
      parsed = json.loads(entry_key[len("docs_fetch "):])
    except Exception:
      return False
    return _is_governing_instruction_call("docs_fetch", parsed)
  return False


def _carried_instruction_entries(anchor_text: str) -> dict[str, str]:
  start = anchor_text.find(_ACTIVE_INSTRUCTIONS_HEADER)
  if start < 0:
    return {}
  block = anchor_text[start + len(_ACTIVE_INSTRUCTIONS_HEADER):]
  matches = list(_ACTIVE_INSTRUCTION_ENTRY_RE.finditer(block))
  ends = [match.start() for match in matches[1:]] + [len(block)]
  return {
    match.group(1): block[match.end():end].strip()
    for match, end in zip(matches, ends)
  }


_OMITTED_INSTRUCTION_MARKER = "[omitted older instruction to bound compaction size; re-fetch if needed]"


def _extract_active_instructions(
  messages: list[dict[str, Any]],
  *,
  tail_messages: list[dict[str, Any]] | None = None,
  max_chars: int = ACTIVE_INSTRUCTIONS_MAX_CHARS,
) -> str | None:
  """The `[ACTIVE INSTRUCTIONS]` block for the current request, None when it loaded none.

  One entry per distinct call (tool name plus exact input); a repeated call keeps
  its latest text. Total verbatim payload is bounded by ``max_chars`` (keeping
  the most recently loaded entries verbatim and replacing older overflow entries
  with a 1-line re-fetch pointer) so repeated compactions never suffer floor creep.
  """
  entries: dict[str, str] = {}
  calls: dict[str, str] = {}
  retained_tail = [] if tail_messages is None else tail_messages
  # The retained tail sets the request scope, but its instructions remain verbatim.
  current_turn = _current_turn_messages(messages + retained_tail)
  summarized_count = max(0, len(current_turn) - len(retained_tail))
  for message in current_turn[:summarized_count]:
    content = message.get("content")
    if not isinstance(content, list):
      continue
    for block in content:
      if not isinstance(block, dict):
        continue
      block_type = block.get("type")
      if block_type == "compaction":
        for carried_key, carried_text in _carried_instruction_entries(str(block.get("content") or "")).items():
          if carried_text != _OMITTED_INSTRUCTION_MARKER and _is_governing_carried_entry_key(carried_key):
            entries.pop(carried_key, None)
            entries[carried_key] = carried_text
      elif block_type == "tool_use" and _is_governing_instruction_call(
        block.get("name"), block.get("input")
      ):
        call_input = json.dumps(block.get("input") or {}, ensure_ascii=False, sort_keys=True, default=str)
        calls[str(block.get("id") or "")] = f"{block['name']} {call_input}"
      elif block_type == "tool_result" and str(block.get("tool_use_id") or "") in calls:
        key = calls[str(block.get("tool_use_id") or "")]
        for payload in _tool_payload_dicts(block.get("content")):
          text = payload.get("content")
          if isinstance(text, str) and text.strip():
            entries.pop(key, None)
            entries[key] = text.strip()
  if not entries:
    return None

  budget = max(0, int(max_chars))
  ordered_items = list(entries.items())
  kept_reversed: list[tuple[str, str]] = []
  used = 0
  for idx, (key, text) in enumerate(reversed(ordered_items)):
    entry_len = len(text)
    if used + entry_len <= budget:
      kept_reversed.append((key, text))
      used += entry_len
    elif idx == 0 and budget > 0:
      # Always keep at least a bounded prefix of the most recently loaded instruction.
      suffix = f"\n[instruction truncated at {budget} chars; re-fetch if needed]"
      keep_len = max(0, budget - len(suffix))
      kept_reversed.append((key, text[:keep_len].rstrip() + suffix))
      used = budget
    else:
      kept_reversed.append((key, _OMITTED_INSTRUCTION_MARKER))

  return "\n\n".join([
    _ACTIVE_INSTRUCTIONS_HEADER,
    *(f"<<< {key} >>>\n{text}" for key, text in reversed(kept_reversed)),
  ])


def _with_state_map(
  cleaned: str,
  messages: list[dict[str, Any]],
  *,
  kernel_locals: Mapping[str, Any] | None,
) -> str:
  state_map = _extract_deterministic_state_map(messages, kernel_locals=kernel_locals)
  if state_map is None:
    return cleaned
  cleaned = re.sub(r"(?m)^\[STATE MAP\][^\n]*\n*", "", cleaned).strip()
  lines = cleaned.splitlines()
  for position, line in enumerate(lines):
    if line.startswith(_ROOT_DELIVERABLE_LINE_PREFIX):
      return "\n".join([*lines[:position + 1], state_map, *lines[position + 1:]]).strip()
  return f"{state_map}\n\n{cleaned}".strip()


def _ensure_root_deliverable_header(
  summary: str,
  messages: list[dict[str, Any]],
  *,
  kernel_locals: Mapping[str, Any] | None = None,
  tail_messages: list[dict[str, Any]] | None = None,
) -> str:
  cleaned = str(summary or "").strip()
  if not cleaned:
    return cleaned
  # A summarizer that copied the replaced anchor's block does not author it.
  cleaned = cleaned.split(_ACTIVE_INSTRUCTIONS_HEADER, 1)[0].strip()
  request_messages = messages + ([] if tail_messages is None else tail_messages)
  cleaned = _with_root_deliverable_line(cleaned, request_messages)
  cleaned = _with_state_map(cleaned, messages, kernel_locals=kernel_locals)
  active = _extract_active_instructions(messages, tail_messages=tail_messages)
  return cleaned if active is None else f"{cleaned}\n\n{active}"


def _summary_tools(provider: ModelProvider, tools: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  if tools and getattr(provider, "supports_tool_choice_none", False) is True:
    return [dict(tool) for tool in tools], {"tool_choice": "none"}
  return [], {}


def _require_exact_summary_effort(
  *,
  capability_execution: BoundCapabilityExecution,
) -> ThinkingLevel:
  capability_execution.validate()
  provider = capability_execution.provider
  config = dict(capability_execution.auth_config)
  model = capability_execution.bind.upstream_model
  requested = parse_effort(
    capability_execution.bind.effort,
    field_name="portable_compaction.effort",
  )
  if requested is None:
    raise SummaryEffortUnsupported("Portable compaction requires a bound effort")
  model_info = provider.get_model_info(model)
  max_tokens_selection = select_run_max_tokens(
    config,
    model_info=model_info,
    requested=SUMMARY_MAX_TOKENS,
  )
  summary_max_tokens = max_tokens_selection.value
  resolution = provider.resolve_effort(
    requested=requested,
    model=model,
    model_info=model_info,
    max_tokens=summary_max_tokens,
    auth_mode=config.get("auth_mode"),
    base_url=config.get("base_url") or config.get("baseURL"),
    compat=config.get("compat"),
  )
  if resolution.requested != requested or resolution.effective != requested:
    raise SummaryEffortUnsupported(
      (
        f"Portable compaction cannot preserve bound effort {requested.value!r} "
        f"for {provider.name}:{model} with max_tokens={summary_max_tokens}"
      )
    )
  return requested


def _reasoning_retry_max_tokens(
  result: ProviderSummarizeResult,
  summary: str,
  capability_execution: BoundCapabilityExecution,
) -> int | None:
  """The output limit for one retry when reasoning spent the summary's limit, else None.

  Only a reply that reasoned, stopped at its output limit and wrote less than
  MIN_SUMMARY_CHARS of summary retries, and only when the model's output
  ceiling leaves room above the limit it already had.
  """
  if not (
    result.saw_reasoning
    and result.stop_reason == "max_tokens"
    and len(summary.strip()) < MIN_SUMMARY_CHARS
  ):
    return None
  model_info = capability_execution.provider.get_model_info(capability_execution.bind.upstream_model)
  retry = select_run_max_tokens(
    dict(capability_execution.auth_config),
    model_info=model_info,
    requested=SUMMARY_MAX_TOKENS + SUMMARY_REASONING_ALLOWANCE_TOKENS,
  ).value
  return retry if retry > result.max_tokens else None


async def summarize_messages(
  messages: list[dict[str, Any]],
  instructions: str | None,
  *,
  capability_execution: BoundCapabilityExecution,
  tools: list[dict[str, Any]] | None = None,
  system_prompt: str | None = None,
  on_event: Callable[[dict[str, Any]], object] | None = None,
  session_id: str | None = None,
  kernel_locals: Mapping[str, Any] | None = None,
  tail_messages: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
  """The summary and each provider call's own usage, in request order.

  Every element is one summarising request, under the bind that served it; a
  consumer prices and publishes each as its own call, never their sum.
  """
  if not isinstance(capability_execution, BoundCapabilityExecution):
    raise TypeError(
      "portable compaction requires a BoundCapabilityExecution"
    )
  capability_execution.validate()
  if capability_execution.resolver is None:
    raise ValueError("portable compaction requires a CapabilityExecutionResolver")
  capability_execution = capability_execution.resolver.resolve(
    "session.compact",
    parent_bind=capability_execution.bind,
  )
  provider = capability_execution.provider
  compact_instructions = (instructions or DEFAULT_SERVER_COMPACTION_INSTRUCTIONS).strip()
  summarize_tools, request_kwargs = _summary_tools(provider, tools)
  _require_exact_summary_effort(
    capability_execution=capability_execution,
  )

  # Preserve the session's byte-identical system prompt on the raw path so
  # provider KV prompt caches hit across the shared (system + tools + history)
  # prefix; fall back to UNTRUSTED_CHILD_RESULTS_POLICY when absent or on the
  # rendered-transcript fallback path.
  raw_system_prompt = (
    system_prompt
    if isinstance(system_prompt, str) and system_prompt.strip()
    else UNTRUSTED_CHILD_RESULTS_POLICY
  )

  # The summary is the text the model wrote, never its reasoning: reasoning
  # restates this summarising instruction, and an anchor built from it reads to
  # the next request as a request to summarise. A reply cut off before it wrote
  # enough text is summary_too_short.
  async def _summarize(
    request: dict[str, Any],
    *,
    effective_system_prompt: str = UNTRUSTED_CHILD_RESULTS_POLICY,
  ) -> tuple[str, list[dict[str, Any]]]:
    result = await provider_summarize(
      capability_execution=capability_execution,
      system_prompt=effective_system_prompt,
      max_tokens=SUMMARY_MAX_TOKENS,
      on_event=on_event,
      session_id=session_id,
      **request,
    )
    if result.saw_tool_use:
      raise SummaryResponseRejected("Summary generation returned tool_use", usage=result.usage)
    usages = [result.usage]
    summary = _strip_analysis_and_extract_summary(result.text)
    retry_max_tokens = _reasoning_retry_max_tokens(result, summary, capability_execution)
    if retry_max_tokens is not None:
      # Where reasoning shares the output limit, a summariser can spend all of
      # SUMMARY_MAX_TOKENS thinking and stop before it writes the summary; one
      # retry carries a reasoning allowance on top. The retry only adds a
      # chance: when it fails, the first reply stands (summary_too_short).
      try:
        retry = await provider_summarize(
          capability_execution=capability_execution,
          system_prompt=effective_system_prompt,
          max_tokens=retry_max_tokens,
          on_event=on_event,
          session_id=session_id,
          **request,
        )
      except Exception as exc:
        LOGGER.warning(
          "portable compaction reasoning-allowance retry failed | exception_type=%s",
          type(exc).__name__,
        )
      else:
        usages.append({
          **retry.usage,
          "reasoning_allowance_retry": {
            "first_max_tokens": result.max_tokens,
            "max_tokens": retry.max_tokens,
          },
        })
        if retry.saw_tool_use:
          LOGGER.warning("portable compaction reasoning-allowance retry returned tool_use; ignored")
        else:
          summary = _strip_analysis_and_extract_summary(retry.text)
    # Never let deterministic header/state-map/active-instruction augmentation
    # inflate an unusably short model summary past MIN_SUMMARY_CHARS.
    if len(summary.strip()) < MIN_SUMMARY_CHARS:
      return summary.strip(), usages
    return _ensure_root_deliverable_header(summary, messages, kernel_locals=kernel_locals, tail_messages=tail_messages), usages

  prior_usages: list[dict[str, Any]] = []
  if _json_chars(messages) <= RENDER_CHAR_BUDGET:
    raw_messages = [dict(message) for message in messages]
    raw_messages.append({"role": "user", "content": compact_instructions})
    try:
      return await _summarize(
        {
          "messages": raw_messages,
          "tools": summarize_tools,
          "request_kwargs": request_kwargs,
        },
        effective_system_prompt=raw_system_prompt,
      )
    except SummaryResponseRejected as exc:
      if exc.usage is not None:
        prior_usages.append(exc.usage)
      LOGGER.warning(
        "Raw portable compaction summarize returned tool_use; retrying rendered fallback without tools"
      )
    except Exception as exc:
      if not provider.is_context_length_error(exc):
        raise
      LOGGER.warning("Raw portable compaction summarize exceeded context; retrying rendered fallback")
  rendered = render_messages_for_summary(messages)
  prompt = build_summary_prompt(rendered, compact_instructions)
  summary, usages = await _summarize({
    "messages": [{"role": "user", "content": prompt}],
    "tools": [],
  })
  return summary, [*prior_usages, *usages]


async def maybe_compact_current_messages(
  messages: list[dict[str, Any]],
  instructions: str | None,
  *,
  capability_execution: BoundCapabilityExecution,
  trigger: int | None,
  est_total_tokens: int,
  turn_count: int | None = None,
  last_compact_turn: int | None = None,
  last_compact_failed_turn: int | None = None,
  failed_est_at: int | None = None,
  est_static_floor_tokens: int = 0,
  tail_token_budget: int = TAIL_TOKEN_BUDGET,
  preserve_tool_result_ids: frozenset[str] | set[str] = frozenset(),
  tools: list[dict[str, Any]] | None = None,
  system_prompt: str | None = None,
  force: bool = False,
  on_event: Callable[[dict[str, Any]], object] | None = None,
  session_id: str | None = None,
  kernel_locals: Mapping[str, Any] | None = None,
) -> CompactResult:
  if not isinstance(capability_execution, BoundCapabilityExecution):
    raise TypeError(
      "portable compaction requires a BoundCapabilityExecution"
    )
  capability_execution.validate()
  provider = capability_execution.provider
  model = capability_execution.bind.upstream_model
  model_info = provider.get_model_info(model)
  original_messages = [dict(message) for message in messages]
  to_summarize, tail = split_messages_for_compact(
    messages,
    tail_token_budget=tail_token_budget,
    preserve_tool_result_ids=preserve_tool_result_ids,
  )
  # Older logs grafted their anchor onto the following assistant batch.
  # Its summary belongs to the replaced prefix, not to the verbatim tail.
  for message in tail:
    content = message.get("content")
    if isinstance(content, list):
      anchors = [
        block for block in content
        if isinstance(block, dict) and block.get("type") == "compaction"
      ]
      if anchors:
        to_summarize.append({**message, "content": anchors})
  est_summarize_tokens = _estimate_messages(to_summarize)
  should_compact, reason = should_portable_compact(
    est_total_tokens=est_total_tokens,
    est_static_floor_tokens=est_static_floor_tokens,
    est_summarize_tokens=est_summarize_tokens,
    trigger=trigger,
    native_compaction=model_info.supports_native_compaction,
    failed_est_at=failed_est_at,
    turn_count=turn_count,
    last_compact_turn=last_compact_turn,
    last_compact_failed_turn=last_compact_failed_turn,
    force=force,
  )
  if not should_compact:
    return CompactResult(
      applied=False,
      messages=original_messages,
      anchor_block=None,
      reason=reason,
      est_before=est_total_tokens,
      est_after=est_total_tokens,
      summary_chars=0,
      summarize_usages=(),
    )

  summary, usages = await summarize_messages(
    to_summarize,
    instructions,
    capability_execution=capability_execution,
    tools=tools,
    system_prompt=system_prompt,
    on_event=on_event,
    session_id=session_id,
    kernel_locals=kernel_locals,
    tail_messages=tail,
  )
  summary = summary.strip()
  summary_chars = len(summary)
  if summary_chars < MIN_SUMMARY_CHARS:
    return CompactResult(
      applied=False,
      messages=original_messages,
      anchor_block=None,
      reason="summary_too_short",
      est_before=est_total_tokens,
      est_after=est_total_tokens,
      summary_chars=summary_chars,
      summarize_usages=tuple(usages),
    )

  compacted_messages = apply_compaction_anchor(
    tail,
    summary,
    provider=capability_execution.bind.provider,
    model=model,
  )
  anchor_block = dict(compacted_messages[0]["content"][0])
  floor_tokens = (
    max(0, int(est_static_floor_tokens))
    if est_static_floor_tokens > 0
    else max(0, int(est_total_tokens) - (est_summarize_tokens + _estimate_messages(tail)))
  )
  est_after = floor_tokens + _estimate_messages(compacted_messages)
  return CompactResult(
    applied=True,
    messages=compacted_messages,
    anchor_block=anchor_block,
    reason=reason,
    est_before=est_total_tokens,
    est_after=est_after,
    summary_chars=summary_chars,
    summarize_usages=tuple(usages),
  )

__all__ = [
  "TAIL_TOKEN_BUDGET",
  "MIN_COMPACT_GAIN_TOKENS",
  "SUMMARY_MAX_TOKENS",
  "SUMMARY_REASONING_ALLOWANCE_TOKENS",
  "RENDER_CHAR_BUDGET",
  "ACTIVE_INSTRUCTIONS_MAX_CHARS",
  "MIN_SUMMARY_CHARS",
  "SummaryEffortUnsupported",
  "CONTINUATION_NUDGE",
  "COMPACTION_SUMMARY_ANSWER_ERROR",
  "PORTABLE_COMPACTION_ENV",
  "DEFAULT_SERVER_COMPACTION_INSTRUCTIONS",
  "CompactResult",
  "should_portable_compact",
  "render_messages_for_summary",
  "build_summary_prompt",
  "split_messages_for_compact",
  "apply_compaction_anchor",
  "is_compaction_summary_answer",
  "summarize_messages",
  "maybe_compact_current_messages",
  "portable_compaction_enabled",
]
