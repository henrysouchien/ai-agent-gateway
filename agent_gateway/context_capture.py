"""Injected context-capture protocol and operational event helpers."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Protocol, Sequence


class ContextCapture(Protocol):
  def persist(
    self,
    *,
    surfaces: list[dict[str, Any]],
    rendered_system_prompt: str | list[tuple[str, bool]] | None,
  ) -> str | None:
    """Persist optional operational context without affecting execution.

    Returns the content-addressed system_prompt_hash if persisted.
    """


def _operational_surfaces(surfaces: list[dict[str, Any]]) -> list[dict[str, Any]]:
  return [dict(surface) for surface in surfaces]


def canonical_manifest_digest(
  surfaces: list[dict[str, Any]],
  system_prompt_hash: str | None,
) -> str:
  """Return stable plain JSON for callers that suppress repeat events."""
  return json.dumps(
    {
      "system_prompt_hash": system_prompt_hash,
      "surfaces": _operational_surfaces(surfaces),
    },
    sort_keys=True,
    ensure_ascii=True,
    separators=(",", ":"),
    default=str,
  )

def build_context_manifest_event(
  *,
  surfaces: list[dict[str, Any]],
  system_prompt_hash: str | None,
  session_id: str,
  request_id: str | None,
  turn: int | None,
  invocation: int | None = None,
) -> dict[str, Any]:
  event: dict[str, Any] = {
    "type": "context_manifest",
    "session_id": session_id,
    "request_id": request_id,
    "turn": turn,
    "system_prompt_hash": system_prompt_hash,
    "surfaces": _operational_surfaces(surfaces),
  }
  if invocation is not None:
    event["invocation"] = invocation
  return event


def _without_cache_markers(part: Any) -> Any:
  """``part`` without the provider's cache markers.

  A marker is the ``cache_control`` key of a message, a system block, a tool
  definition or a content block (a tool result's inner blocks included). The
  walk follows lists and ``content`` only, so a ``cache_control`` inside a
  tool call's input or a tool's schema is payload and stays in the hash.
  """
  if isinstance(part, (list, tuple)):
    return [_without_cache_markers(item) for item in part]
  if isinstance(part, dict):
    unmarked = {key: item for key, item in part.items() if key != "cache_control"}
    if isinstance(unmarked.get("content"), (list, tuple)):
      unmarked["content"] = _without_cache_markers(unmarked["content"])
    return unmarked
  return part


def _content_hash(value: Any) -> str:
  canonical = json.dumps(
    _without_cache_markers(value),
    sort_keys=True,
    ensure_ascii=True,
    separators=(",", ":"),
    default=str,
  )
  return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _message_hash(message: Any) -> str:
  # A bare-string ``content`` and its one-text-block form are the same message:
  # Anthropic renders the block form only on the message holding its cache
  # marker, so the form changes when the marker moves on.
  if isinstance(message, dict) and isinstance(message.get("content"), str):
    message = {**message, "content": [{"type": "text", "text": message["content"]}]}
  return _content_hash(message)


def request_hashes(
  params: Mapping[str, Any],
  *,
  system: Any,
  tools: Any,
  messages: Sequence[Any],
) -> dict[str, Any]:
  """Content hashes of one provider request: system, tools, and each message in order.

  Read from the provider's rendered ``params`` where it names the part
  (``system`` / ``instructions`` / ``systemInstruction``, ``tools``,
  ``messages`` / ``input`` / ``contents``), else from the value handed to the
  provider's request builder. Each hash is 16 hex of the SHA-256 of the part's
  canonical JSON; list order is kept, so a reordered tool list hashes
  differently. Two things that move with the provider's cache marker and not
  with content are left out, so an unchanged message hashes the same in every
  request: ``cache_control`` keys, and the difference between a bare-string
  message ``content`` and its one-text-block form. No content is recorded.
  """
  def rendered(*names: str, default: Any) -> Any:
    for name in names:
      value = params.get(name)
      if value is not None:
        return value
    return default

  sent_messages = rendered("messages", "input", "contents", default=messages)
  if not isinstance(sent_messages, (list, tuple)):
    sent_messages = messages
  return {
    "system": _content_hash(
      rendered("system", "instructions", "systemInstruction", default=system)
    ),
    "tools": _content_hash(rendered("tools", default=tools)),
    "messages": [_message_hash(message) for message in sent_messages],
  }


def build_request_messages_event(
  *,
  hashes: Mapping[str, Any],
  session_id: str,
  request_id: str | None,
  turn: int | None,
  attempt: int,
  built_messages: Sequence[Any],
  carries_tail_reminders: bool,
  tail_base: Any | None,
) -> dict[str, Any]:
  """What one provider request sent, as content hashes (``request_hashes``).

  One record per issued request (each retry attempt is its own), where
  ``context_manifest`` is written only when the prompt or surfaces change.
  Two consecutive records of a stream differ at the message indexes whose
  content changed. ``tail_reminder_index`` names the message that carries
  this request's tail reminders (it differs from the same index of the next
  request for that reason alone); None when the request carried none.

  ``tail_base_hash`` is that message without the reminders, the hash the same
  index has in the next request when nothing else changed. ``tail_base`` is
  the history message the reminders were appended to (None when they are a
  message of their own), and ``built_messages`` the list handed to the
  provider's request builder. The base is hashed as handed over, so the field
  is None where the provider renders that message into another form: there
  the two hashes would not be comparable.
  """
  message_hashes = hashes["messages"]
  message_count = len(message_hashes)
  carries = carries_tail_reminders and message_count > 0
  rendered_unchanged = (
    carries
    and len(built_messages) > 0
    and _message_hash(built_messages[-1]) == message_hashes[-1]
  )
  return {
    "type": "request_messages",
    "session_id": session_id,
    "request_id": request_id,
    "turn": turn,
    "attempt": attempt,
    "request_hashes": dict(hashes),
    "tail_reminder_index": message_count - 1 if carries else None,
    "tail_base_hash": (
      _message_hash(tail_base)
      if tail_base is not None and rendered_unchanged
      else None
    ),
  }


__all__ = [
  "ContextCapture",
  "build_context_manifest_event",
  "build_request_messages_event",
  "canonical_manifest_digest",
  "request_hashes",
]
