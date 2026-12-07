"""Display-only base-chat pages from the session's existing durable log."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict, cast

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .agent_session_log import AgentSessionLog, LogEntry, QueryCursor
from .runner_session_events import USER_MESSAGE_ORIGIN_RUNNER, USER_MESSAGE_ORIGINS
from .session import GatewaySession


class ChatHistoryQuery(BaseModel):
  model_config = ConfigDict(extra="forbid")

  limit: int = Field(default=50, ge=1, le=200)
  before_seq: int | None = Field(default=None, ge=1)


class ChatPromotionRef(TypedDict):
  session_id: str
  source_turn_id: str


class ChatHistoryEntry(TypedDict):
  seq: int
  role: Literal["user", "assistant"]
  content: str
  timestamp: float
  promotion_ref: ChatPromotionRef | None


class ChatHistoryPage(TypedDict):
  schema_version: Literal[2]
  entries: list[ChatHistoryEntry]
  next_before_seq: int | None


def _text_content(content: str | list[dict[str, Any]]) -> str:
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    return _text_blocks(content)
  raise TypeError("analyst content must be text or a content block list")


def _text_blocks(blocks: list[dict[str, Any]]) -> str:
  # Only text is displayable. In particular, thinking, tool calls/results,
  # images and structured/actionable blocks never cross this read surface.
  return "".join(block["text"] for block in blocks if block["type"] == "text")

class HistoryAnalystContentUnavailable(Exception):
  def __init__(self, seq: int):
    super().__init__(seq)
    self.seq = seq


def promotion_conversation_id(
  log: AgentSessionLog, *, resolves: Callable[[str], bool],
) -> str | None:
  """Publish only a first-attach id that resolves back to this log."""
  attaches, _ = log.query_sync(
    event_types={"attach"}, role="writer", order="asc", limit=1,
  )
  if not attaches:
    return None
  conversation = attaches[0].event.get("gateway_session_id")
  if not isinstance(conversation, str) or re.fullmatch(r"sess_[0-9a-f]{32}", conversation) is None:
    return None
  return conversation if resolves(conversation) else None


def history_entry(entry: LogEntry, *, conversation: str | None) -> ChatHistoryEntry | None:
  event = entry.event
  if (
    event.get("role") != "writer"
    or event.get("type") not in {"user_message", "assistant_message"}
    or event.get("sub_agent_id") is not None
    or event.get("client_kind") == "operator"
  ):
    return None
  role: Literal["user", "assistant"] = (
    "user" if event["type"] == "user_message" else "assistant"
  )
  if role == "user" and "analyst_content" not in event:
    raise HistoryAnalystContentUnavailable(entry.seq)
  if role == "user" and "origin" in event:
    origin = event["origin"]
    if origin not in USER_MESSAGE_ORIGINS:
      raise ValueError(f"unknown user_message origin at seq {entry.seq}: {origin!r}")
    if origin == USER_MESSAGE_ORIGIN_RUNNER:
      return None
  content = (
    _text_content(event["analyst_content"])
    if role == "user" else _text_blocks(event["content_blocks"])
  )
  if not content:
    return None
  return {
    "seq": entry.seq, "role": role, "content": content, "timestamp": entry.timestamp,
    "promotion_ref": (
      {"session_id": conversation, "source_turn_id": str(entry.seq)}
      if conversation is not None else None
    ),
  }



async def read_chat_history(
  session: GatewaySession,
  query: ChatHistoryQuery,
  *,
  app_state: Any = None,
) -> ChatHistoryPage:
  resolver_for = cast(
    Callable[[GatewaySession, Path], Callable[[str], bool]] | None,
    getattr(app_state, "chat_history_promotion_resolver_for", None),
  )
  if resolver_for is not None and not callable(resolver_for):
    raise TypeError("chat_history_promotion_resolver_for must be callable")
  session_log = session.agent_session_log
  if session_log is None:
    path = session.resume_log_path
    if path is None:
      path = session.fork_source_log_path
    if path is None:
      return {"schema_version": 2, "entries": [], "next_before_seq": None}
    # Init's resume resolver already bound ownership. A read must not create an
    # active file or repair rotation metadata before the first resumed turn.
    session_log = await asyncio.to_thread(
      AgentSessionLog,
      path=path,
      _create_active_on_open=False,
      _repair_manifest_on_open=False,
    )
  conversation = (
    await asyncio.to_thread(
      promotion_conversation_id, session_log,
      resolves=resolver_for(session, session_log.path),
    )
    if resolver_for is not None else None
  )

  raw_entries, cursor = await session_log.query(
    event_types={"user_message", "assistant_message"},
    role="writer",
    order="desc",
    limit=query.limit,
    cursor=(
      QueryCursor(after_seq=query.before_seq, direction="desc")
      if query.before_seq is not None
      else None
    ),
  )
  entries: list[ChatHistoryEntry] = []
  for entry in reversed(raw_entries):
    try:
      projected = history_entry(entry, conversation=conversation)
    except HistoryAnalystContentUnavailable as exc:
      raise HTTPException(
        status_code=409,
        detail={"code": "history_analyst_content_unavailable", "seq": exc.seq},
      ) from exc
    if projected is not None:
      entries.append(projected)
  return {
    "schema_version": 2,
    "entries": entries,
    # Keep paging even when every raw record in a page is display-invisible.
    "next_before_seq": cursor.after_seq if cursor is not None else None,
  }
