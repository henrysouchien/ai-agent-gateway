from __future__ import annotations

import asyncio
import json
import time
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from .agent_session_log import AgentSessionLog, LogEntry
from hank_model_transport.providers.base import truncate_to_last_compaction
from .research_file_current_projection import load_research_file_current_projection
from .secret_boundary import sanitize_tool_event
from .server_compaction import PREVIOUS_TURN_RECAP_HEADER
from .skill_lifecycle import drain_owned_lifecycle_task

Message = dict[str, Any]


@dataclass
class _InterruptedRunContext:
  interruption: LogEntry
  tool_interruptions: list[LogEntry]
  sub_agent_summaries: list[dict[str, Any]]
  covered_tail_seqs: set[int]


@dataclass
class _ReplayToolBatch:
  messages: list[Message]
  result_blocks: list[dict[str, Any]]
  deferred_extras: list[dict[str, Any]]


# What the model is shown of a ``session_recap`` on later turns. The log event is
# the billing and audit record (it embeds ``usage.context_surfaces``, ids, clocks,
# seq ranges); the model needs only what its own replayed messages do not already
# say: the run's counts and failures, artifacts, verdicts, approvals and the
# token/cost totals. The projection is a pure function of the stored event, so a
# recap renders to identical bytes on every later turn and never perturbs the
# cached prefix.
_RECAP_ARTIFACT_FIELDS = ("artifact_id", "skill", "contract_name", "ticker", "artifact_path")
_RECAP_VERDICT_FIELDS = (
  "skill_run_id", "skill", "ticker", "verdict_token", "confidence",
  "materiality_cushion", "one_line_summary",
)
_RECAP_APPROVAL_FIELDS = ("tool_name", "outcome", "decision_source", "allow_tool_type_applied")
_RECAP_FAILURE_FIELDS = ("failure_type", "detail")
_RECAP_TOOL_CALLS_FIELDS = ("total_calls", "successes", "errors", "by_tool_name", "measurements")
_RECAP_USAGE_FIELDS = (
  "input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens",
  "cost", "turns", "model",
)

# What the model is shown where a turn recorded as `caller_aborted` ends (a
# person's Stop, the session expiring, a research-file cancel). It stands in the
# assistant's place, so the stopped prompt stays in the history (the person may
# say "continue") without reading as a request that still waits for an answer.
_STOPPED_TURN_MARKER = (
  "[Session log] This turn was stopped before it finished. The request above "
  "is closed, not pending: do not resume or answer it unless the user asks."
)


def _pick(source: Any, fields: tuple[str, ...]) -> dict[str, Any]:
  if not isinstance(source, dict):
    return {}
  return {name: source[name] for name in fields if name in source}


def _recap_replay_projection(event: dict[str, Any]) -> dict[str, Any]:
  projection: dict[str, Any] = {"trigger": event.get("trigger")}
  for key, fields in (
    ("artifacts", _RECAP_ARTIFACT_FIELDS),
    ("verdicts", _RECAP_VERDICT_FIELDS),
    ("approvals", _RECAP_APPROVAL_FIELDS),
    ("failures", _RECAP_FAILURE_FIELDS),
  ):
    items = event.get(key)
    if isinstance(items, list) and items:
      projection[key] = [_pick(item, fields) for item in items]
  projection["tool_calls_summary"] = _pick(event.get("tool_calls_summary"), _RECAP_TOOL_CALLS_FIELDS)
  usage = _pick(event.get("usage"), _RECAP_USAGE_FIELDS)
  if usage:
    projection["usage"] = usage
  return projection


async def rows_outside_run_chain(
  agent_session_log: AgentSessionLog,
  run_chain: tuple[str, ...],
) -> Callable[[LogEntry], bool]:
  """The rows of a stream many runs share that belong to no run of ``run_chain``.

  Every autonomous run of one owner, profile and provider appends to one
  stream. A writer's ``attach`` row names the run it attaches as
  (``control_run_id``) and opens that run's segment, which the next writer's
  attach closes: the writer lease admits one writer at a time, so each row in
  between is that run's, whoever appended it (its runner, its dispatcher, its
  sub-agents, and the next writer settling it on recovery). A run also writes
  before its writer attaches (a fork seed, a continued call's result); such a
  row carries no ``runner_id`` and names its run itself, wherever it sits.
  """

  attaches, _ = await agent_session_log.query_current_strict(
    event_types={"attach"},
    role="writer",
    order="asc",
  )
  segment_starts = [entry.seq for entry in attaches]
  segment_in_chain = [
    entry.event.get("control_run_id") in run_chain for entry in attaches
  ]

  def outside(entry: LogEntry) -> bool:
    event = entry.event
    if event.get("runner_id") is None and "control_run_id" in event:
      return event["control_run_id"] not in run_chain
    segment = bisect_right(segment_starts, entry.seq) - 1
    return segment < 0 or not segment_in_chain[segment]

  return outside


@dataclass
class SessionContextBuilder:
  """Build replay context from a durable session log.

  The replay is the parent writer's model-visible state: every current entry
  after the projection cutoff or durable summary, minus child (`sub_agent`)
  rows, cut at the last compaction block exactly as the provider request is.
  A forked session's log opens with one `fork_seed` event holding its source
  log's replay at fork time; that seed is the prefix until a summary covers it.
  On a stream many runs share, `run_chain` keeps the replay to those runs' rows.
  """

  agent_session_log: AgentSessionLog
  # The log this session forked from, read once to seed `agent_session_log`.
  fork_source_log: AgentSessionLog | None = None
  # The resume chain this replay is of, oldest run first and the run asking
  # last, when the log is an autonomous stream (`rows_outside_run_chain`);
  # None when the whole log is one session's.
  run_chain: tuple[str, ...] | None = None

  async def _rows_outside_replay(self) -> Callable[[LogEntry], bool]:
    if self.run_chain is None:
      return lambda _entry: False
    return await rows_outside_run_chain(self.agent_session_log, self.run_chain)

  async def build(self) -> list[Message]:
    fork_source_log = self.fork_source_log
    if fork_source_log is not None:
      async def ensure_fork_seed() -> None:
        # Any seed, even one a later projection cutoff hides, means the source
        # was already copied: it is copied once and never read again.
        seeded, _ = await self.agent_session_log.query_current_strict(
          event_types={"fork_seed"},
          limit=1,
          exclude_entry=await self._rows_outside_replay(),
        )
        if not seeded:
          await self.agent_session_log.append({
            "type": "fork_seed",
            "source_log_path": str(fork_source_log.path),
            "messages": await SessionContextBuilder(
              agent_session_log=fork_source_log,
              run_chain=self.run_chain,
            ).build(),
            # Written before this run's writer attaches: the seed names it.
            **(
              {"control_run_id": self.run_chain[-1]}
              if self.run_chain is not None else {}
            ),
          })

      # A cancelled first turn finishes cancelling only once the seed is
      # durable: the accepted POST already made this log the workbook's, a
      # later resume of it carries no source to seed from, and the turn's
      # writer ownership must outlive the lookup and append.
      seed_task = asyncio.ensure_future(ensure_fork_seed())
      try:
        await asyncio.shield(seed_task)
      except asyncio.CancelledError:
        await drain_owned_lifecycle_task(seed_task)
        raise
    snapshot_max_seq = await self.agent_session_log.latest_seq_current_strict()
    current_projection = await load_research_file_current_projection(
      self.agent_session_log,
      snapshot_max_seq=snapshot_max_seq,
    )
    outside_replay = await self._rows_outside_replay()

    def hidden(entry: LogEntry) -> bool:
      return current_projection.excludes(entry) or outside_replay(entry)

    current_query = {
      "before_seq": snapshot_max_seq,
      "exclude_entry": lambda entry: (
        hidden(entry)
        or entry.event.get("role") == "sub_agent"
      ),
    }
    summaries, _ = await self.agent_session_log.query_current_strict(
      event_types={"summary"},
      order="desc",
      limit=1,
      **current_query,
    )
    latest_summary = summaries[0] if summaries else None

    state_updates, _ = await self.agent_session_log.query_current_strict(
      event_types={"state_update"},
      order="desc",
      limit=1,
      **current_query,
    )
    latest_state_update = state_updates[0] if state_updates else None
    todo_snapshots, _ = await self.agent_session_log.query_current_strict(
      event_types={"todo_snapshot"},
      order="desc",
      limit=1,
      **current_query,
    )
    latest_todo_snapshot = todo_snapshots[0] if todo_snapshots else None
    fork_seeds, _ = await self.agent_session_log.query_current_strict(
      event_types={"fork_seed"},
      order="desc",
      limit=1,
      **current_query,
    )
    fork_seed = fork_seeds[0] if fork_seeds else None
    interrupted_context = await self._latest_interrupted_run_context(
      cutoff_seq=current_projection.cutoff_seq,
      hidden=hidden,
      snapshot_max_seq=snapshot_max_seq,
    )

    tail_after_seq = current_projection.cutoff_seq + 1
    if latest_summary is not None:
      covers = latest_summary.event.get("covers") or {}
      covers_to_seq = int(covers.get("to_seq", 0) or 0)
      tail_after_seq = max(covers_to_seq + 1, tail_after_seq)
      if fork_seed is not None and covers_to_seq >= fork_seed.seq:
        fork_seed = None
    tail_entries, _ = await self.agent_session_log.query_current_strict(
      after_seq=tail_after_seq,
      order="asc",
      **current_query,
    )

    # A child shares the log file but is its own session: its outcome reached
    # the parent through the parent's own tool result or reply, never its rows.
    tail_entries = [
      entry
      for entry in tail_entries
      if entry.event.get("type") not in {"summary", "state_update", "fork_seed", "todo_snapshot"}
      and entry.event.get("role") != "sub_agent"
    ]
    if interrupted_context is not None:
      tail_entries = [
        entry for entry in tail_entries if entry.seq not in interrupted_context.covered_tail_seqs
      ]
    if latest_summary is not None and latest_summary.event.get("summary_kind") == "portable_compaction":
      # These blocks predate the prefix-only summary. A retained calling
      # batch may contain an old anchor, but it no longer defines a cutoff.
      tail_entries = [
        replace(entry, event={
          **entry.event,
          "content_blocks": [
            block for block in entry.event["content_blocks"]
            if not isinstance(block, dict) or block.get("type") != "compaction"
          ],
        })
        if entry.seq < latest_summary.seq and isinstance(entry.event.get("content_blocks"), list)
        else entry
        for entry in tail_entries
      ]
    tail_groups = self._entries_to_message_groups(tail_entries)
    tail_messages = [message for group in tail_groups for message in group]

    messages: list[Message] = []
    if fork_seed is not None:
      messages.extend(fork_seed.event["messages"])
    if latest_summary is not None:
      summary_message = self._summary_to_message(latest_summary)
      if summary_message is not None:
        messages.append(summary_message)
    if latest_state_update is not None:
      messages.append(self._state_update_to_message(latest_state_update))
    if latest_todo_snapshot is not None:
      messages.append(self._todo_snapshot_to_message(latest_todo_snapshot))
    if interrupted_context is not None:
      messages.append(self._interrupted_run_to_message(interrupted_context, latest_state_update))
    messages.extend(tail_messages)
    return truncate_to_last_compaction(messages, compaction_as_text=False)

  async def aging_stubs(self) -> dict[str, str]:
    """``tool_use_id -> stub`` for every logged result registered to age.

    The receipt records the stub on its durable ``tool_call_complete``
    (``aging_stub``); a runner whose history is rebuilt from the log reloads
    them so results from earlier turns age too (``tool_result_aging``).
    """

    outside_replay = await self._rows_outside_replay()
    entries, _ = await self.agent_session_log.query_current_strict(
      event_types={"tool_call_complete"},
      exclude_entry=lambda entry: (
        entry.event.get("role") == "sub_agent" or outside_replay(entry)
      ),
    )
    return {
      entry.event["tool_call_id"]: entry.event["aging_stub"]
      for entry in entries
      if isinstance(entry.event.get("tool_call_id"), str)
      and isinstance(entry.event.get("aging_stub"), str)
    }

  async def _latest_interrupted_run_context(
    self,
    *,
    cutoff_seq: int,
    hidden: Callable[[LogEntry], bool],
    snapshot_max_seq: int,
  ) -> _InterruptedRunContext | None:
    lifecycle_entries, _ = await self.agent_session_log.query_current_strict(
      event_types={"attach", "detach", "interrupted"},
      role="writer",
      after_seq=cutoff_seq + 1,
      before_seq=snapshot_max_seq,
      order="desc",
      limit=100,
      exclude_entry=hidden,
    )
    if not lifecycle_entries:
      return None

    before_seq: int | None = None
    if lifecycle_entries[0].event.get("type") == "attach":
      before_seq = lifecycle_entries[0].seq - 1

    previous_lifecycle = [
      entry for entry in lifecycle_entries if before_seq is None or entry.seq <= before_seq
    ]
    if not previous_lifecycle:
      return None

    segment_entries: list[LogEntry] = []
    segment_start_seq = 0
    for entry in previous_lifecycle:
      segment_entries.append(entry)
      if entry.event.get("type") == "attach":
        segment_start_seq = entry.seq
        break

    interruption = next(
      (entry for entry in segment_entries if entry.event.get("type") == "interrupted"),
      None,
    )
    if interruption is None:
      return None
    if interruption.event.get("reason") == "caller_aborted":
      # A stop is no recovery context: it replays where the stopped turn ended.
      return None

    window_end_seq = before_seq if before_seq is not None else snapshot_max_seq
    window_start_after = max(
      segment_start_seq + 1,
      cutoff_seq + 1,
    )
    tool_interruptions, _ = await self.agent_session_log.query_current_strict(
      event_types={"tool_call_interrupted"},
      after_seq=window_start_after,
      before_seq=window_end_seq,
      order="asc",
      exclude_entry=hidden,
    )
    window_entries, _ = await self.agent_session_log.query_current_strict(
      after_seq=window_start_after,
      before_seq=window_end_seq,
      order="asc",
      exclude_entry=hidden,
    )
    covered_tail_seqs = {interruption.seq}
    covered_tail_seqs.update(
      entry.seq for entry in tool_interruptions
      if not entry.event.get("final_tool_result_blocks")
    )
    return _InterruptedRunContext(
      interruption=interruption,
      tool_interruptions=tool_interruptions,
      sub_agent_summaries=self._summarize_sub_agent_work(window_entries),
      covered_tail_seqs=covered_tail_seqs,
    )

  def _summary_to_message(self, entry: LogEntry) -> Message | None:
    text = str(entry.event.get("text") or "").strip()
    if not text:
      return None
    if entry.event.get("summary_kind") == "portable_compaction":
      return {
        "role": "assistant",
        "content": [{"type": "compaction", "content": text}],
        "provider": entry.event.get("source_provider"),
        "model": entry.event.get("source_model"),
        "stop_reason": "compaction",
      }
    return {
      "role": "user",
      "content": f"## Prior session summary\n\n{text}",
    }

  def _interrupted_run_to_message(
    self,
    context: _InterruptedRunContext,
    latest_state_update: LogEntry | None,
  ) -> Message:
    event = context.interruption.event
    reason = str(event.get("reason") or "unknown")
    runner_id = str(event.get("runner_id") or "unknown")
    last_completed_seq = event.get("last_completed_seq")

    sections = [
      "## Previous run interrupted",
      "",
      f"Reason: {reason}",
      f"Interrupted at: {self._format_timestamp(context.interruption.timestamp)}",
      f"Runner: {runner_id}",
    ]
    if last_completed_seq is not None:
      sections.append(f"Last completed event: seq {last_completed_seq}")
    recovered_by = event.get("recovered_by_runner_id")
    if recovered_by:
      sections.append(f"Recovered by runner: {recovered_by}")

    if context.tool_interruptions:
      sections.extend(["", "Interrupted tool calls:"])
      for entry in context.tool_interruptions[:5]:
        tool_event = entry.event
        tool_name = str(tool_event.get("tool_name") or "unknown_tool")
        tool_call_id = str(tool_event.get("tool_call_id") or "unknown_id")
        tool_risk = str(tool_event.get("tool_risk") or "side_effecting")
        started_at = tool_event.get("original_started_at")
        line = f"- `{tool_name}` (`{tool_call_id}`), risk {tool_risk}"
        if started_at is not None:
          line += f", started at {started_at}"
        sections.append(line)
      remaining = len(context.tool_interruptions) - 5
      if remaining > 0:
        sections.append(f"- ...and {remaining} more interrupted tool call(s)")

    if context.sub_agent_summaries:
      sections.extend(["", "Sub-agent work available from the interrupted run:"])
      for summary in context.sub_agent_summaries[:5]:
        sections.append(self._format_sub_agent_summary(summary))
      remaining = len(context.sub_agent_summaries) - 5
      if remaining > 0:
        sections.append(f"- ...and {remaining} more sub-agent(s)")

    state_lines = self._interrupted_state_lines(latest_state_update)
    if state_lines:
      sections.extend(["", "Latest state flags:"])
      sections.extend(state_lines)

    sections.extend(
      [
        "",
        (
          "No automatic retry has been performed. Treat this as interrupted context; "
          "verify freshness and external side effects before relying on it."
        ),
      ]
    )
    return {
      "role": "user",
      "content": "\n".join(sections),
    }

  def _state_update_to_message(self, entry: LogEntry) -> Message:
    payload = entry.event.get("payload", {})
    if not isinstance(payload, dict):
      payload = {}

    sections: list[str] = []
    alerts = payload.get("alerts")
    if isinstance(alerts, list) and alerts:
      sections.append("Active alerts:\n" + "\n".join(f"- {item}" for item in alerts))

    data_flags = payload.get("data_flags")
    if isinstance(data_flags, list) and data_flags:
      sections.append("Data flags:\n" + "\n".join(f"- {item}" for item in data_flags))

    active_servers = payload.get("active_servers")
    if isinstance(active_servers, list) and active_servers:
      sections.append("Active MCP servers: " + ", ".join(str(item) for item in active_servers))

    regime = payload.get("regime")
    if isinstance(regime, str) and regime.strip():
      sections.append(f"Regime: {regime.strip()}")

    next_session = payload.get("next_session")
    if isinstance(next_session, list) and next_session:
      sections.append("Next session:\n" + "\n".join(f"- {item}" for item in next_session if str(item).strip()))

    error = payload.get("error")
    if isinstance(error, str) and error.strip():
      sections.append(f"Previous run error: {error.strip()}")

    body = "\n\n".join(section for section in sections if section).strip()
    if not body:
      body = "No structured state was recorded."
    return {
      "role": "user",
      "content": f"## Previous run state\n\n{body}",
      "origin": "runner",
    }

  def _todo_snapshot_to_message(self, entry: LogEntry) -> Message:
    from .todo_checklist import render_checklist_projection, TodoChecklist

    checklist = TodoChecklist.from_payload(entry.event)
    return {"role": "user", "content": render_checklist_projection(checklist), "origin": "runner"}

  def _summarize_sub_agent_work(self, entries: list[LogEntry]) -> list[dict[str, Any]]:
    by_sub_agent: dict[str, dict[str, Any]] = {}
    for entry in entries:
      event = entry.event
      sub_agent_id = event.get("sub_agent_id")
      if not sub_agent_id:
        continue
      sub_agent_key = str(sub_agent_id)
      summary = by_sub_agent.setdefault(
        sub_agent_key,
        {
          "sub_agent_id": sub_agent_key,
          "first_seq": entry.seq,
          "last_seq": entry.seq,
          "event_count": 0,
          "tool_call_count": 0,
          "interrupted_tool_count": 0,
          "task_id": None,
          "agent_name": None,
          "status": None,
        },
      )
      summary["event_count"] += 1
      summary["last_seq"] = entry.seq
      event_type = str(event.get("type") or "")
      if event_type == "tool_call_start":
        summary["tool_call_count"] += 1
      elif event_type == "tool_call_interrupted":
        summary["interrupted_tool_count"] += 1
        summary["status"] = "interrupted"
      elif event_type == "interrupted":
        summary["status"] = f"interrupted: {event.get('reason') or 'unknown'}"
      elif event_type == "detach" and summary.get("status") is None:
        summary["status"] = str(event.get("reason") or "detached")
      elif event_type == "task_registered":
        summary["task_id"] = event.get("task_id")
        summary["agent_name"] = event.get("agent_name")
      elif event_type == "task_completed":
        summary["task_id"] = event.get("task_id") or summary.get("task_id")
        summary["status"] = str(event.get("final_state") or "completed")

    return sorted(by_sub_agent.values(), key=lambda item: int(item["first_seq"]))

  def _format_sub_agent_summary(self, summary: dict[str, Any]) -> str:
    label = f"`{summary['sub_agent_id']}`"
    if summary.get("agent_name"):
      label = f"{summary['agent_name']} ({label})"
    fragments = [
      f"- {label}: {summary['event_count']} event(s)",
      f"{summary['tool_call_count']} tool call(s)",
      f"last seq {summary['last_seq']}",
    ]
    if summary.get("task_id"):
      fragments.append(f"task {summary['task_id']}")
    if summary.get("status"):
      fragments.append(f"status {summary['status']}")
    if summary.get("interrupted_tool_count"):
      fragments.append(f"{summary['interrupted_tool_count']} interrupted tool call(s)")
    return ", ".join(fragments)

  def _interrupted_state_lines(self, latest_state_update: LogEntry | None) -> list[str]:
    if latest_state_update is None:
      return []
    payload = latest_state_update.event.get("payload", {})
    if not isinstance(payload, dict):
      return []

    lines: list[str] = []
    error = payload.get("error")
    if isinstance(error, str) and error.strip():
      lines.append(f"- error: {error.strip()}")

    for label, key in (("data flag", "data_flags"), ("alert", "alerts")):
      values = payload.get(key)
      if not isinstance(values, list):
        continue
      for item in values[:5]:
        text = str(item).strip()
        if text:
          lines.append(f"- {label}: {text}")
      remaining = len(values) - 5
      if remaining > 0:
        lines.append(f"- ...and {remaining} more {label}(s)")
    return lines

  def _format_timestamp(self, timestamp: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(timestamp))

  def _entries_to_message_groups(self, entries: list[LogEntry]) -> list[list[Message]]:
    groups: list[list[Message]] = []
    batches: list[_ReplayToolBatch] = []
    pending_calls: dict[str, _ReplayToolBatch] = {}
    # A parked call has no settlement until Continue appends its real
    # tool_call_complete. Approval asks open in the current run, by call id.
    asked_approvals: dict[str, str] = {}
    parked_approvals: dict[str, str] = {}

    for entry in entries:
      event = entry.event
      event_type = str(event.get("type") or "")
      if event_type == "tool_approval_request":
        asked_approvals[str(event.get("tool_call_id") or "")] = str(event.get("approval_id") or "")
      elif event_type == "tool_approval_decided":
        asked_approvals.pop(str(event.get("tool_call_id") or ""), None)
      elif event_type == "stream_complete":
        if event.get("terminal_disposition") == "awaiting_approval":
          parked_id = event.get("original_tool_call_id")
          if parked_id:
            parked_approvals[str(parked_id)] = str(
              event.get("approval_id") or asked_approvals.get(str(parked_id), "")
            )
          else:
            parked_approvals.update(asked_approvals)
        asked_approvals = {}
      rendered = self._entry_to_message(event_type, event)
      if rendered is None:
        continue
      if (
        event_type in {"tool_call_complete", "tool_call_interrupted"}
        and isinstance(rendered, dict)
        and isinstance(rendered["content"], list)
      ):
        event_batch = pending_calls.get(str(event.get("tool_call_id") or ""))
        terminal_context: list[dict[str, Any]] = []
        for block in rendered["content"]:
          if block.get("type") != "tool_result":
            extras = event_batch.deferred_extras if event_batch is not None else terminal_context
            extras.append(block)
            continue
          tool_id = str(block.get("tool_use_id") or "")
          batch = pending_calls.pop(tool_id, None)
          if batch is not None:
            batch.result_blocks.append(block)
          else:
            # A summary or projection boundary can omit the call but retain its settlement.
            terminal_context.append({
              "type": "text",
              "text": (
                f"[Session log] Terminal result for `{tool_id}` (call outside replayed context): "
                + json.dumps(block, default=str)
              ),
            })
        if terminal_context:
          groups.append([{"role": "user", "content": terminal_context, "origin": "runner"}])
        continue
      for message in rendered if isinstance(rendered, list) else [rendered]:
        group = [message]
        groups.append(group)
        content = message["content"]
        if message["role"] == "user" and isinstance(content, list):
          # An inline tool_result already answers its call in place.
          for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
              pending_calls.pop(str(block.get("tool_use_id") or ""), None)
        if message["role"] == "assistant" and isinstance(content, list):
          tool_ids = [str(block["id"]) for block in content if block.get("type") == "tool_use"]
          if tool_ids:
            batch = _ReplayToolBatch(group, [], [])
            batches.append(batch)
            for tool_id in tool_ids:
              pending_calls[tool_id] = batch

    # Replay projection only, never written: a parked call still unsettled
    # here reads as awaiting the user's approval rather than as orphaned.
    for tool_id, approval_id in parked_approvals.items():
      batch = pending_calls.pop(tool_id, None)
      if batch is not None:
        batch.result_blocks.append({
          "type": "tool_result",
          "tool_use_id": tool_id,
          "content": json.dumps({"status": "awaiting_approval", "approval_id": approval_id}),
        })

    # Parking can stop dispatch before another call in the same assistant
    # batch even starts. Keep its absence explicit in replay, without
    # settling the durable call or replacing a result recorded later.
    for tool_id, batch in pending_calls.items():
      batch.result_blocks.append({
        "type": "tool_result",
        "tool_use_id": tool_id,
        "is_error": True,
        "content": json.dumps({
          "error": {
            "code": "tool_interrupted",
            "message": "The run ended without a tool result; execution may not have completed.",
          },
        }),
      })

    for batch in batches:
      if batch.result_blocks:
        # Recovery may settle later in the log; replay the owning assistant
        # and all its results together, before any later user text.
        batch.messages.append({
          "role": "user",
          "content": [*batch.result_blocks, *batch.deferred_extras],
        })
    return groups

  def _entry_to_message(self, event_type: str, event: dict[str, Any]) -> Message | list[Message] | None:
    event = sanitize_tool_event(event, sink="context_replay")
    if event_type == "user_message":
      user_msg: Message = {
        "role": "user",
        "content": event.get("content", ""),
      }
      origin = event.get("origin")
      if origin in {"client", "runner"}:
        user_msg["origin"] = origin
      return user_msg
    if event_type == "session_recap":
      return {
        "role": "user",
        "content": f"{PREVIOUS_TURN_RECAP_HEADER}\n\n" + json.dumps(_recap_replay_projection(event), sort_keys=True, default=str),
        "origin": "runner",
      }

    if event_type == "assistant_message":
      content_blocks = event.get("content_blocks")
      message: Message = {
        "role": "assistant",
        "content": content_blocks if isinstance(content_blocks, list) else event.get("content", ""),
      }
      if event.get("model"):
        message["model"] = event["model"]
      if event.get("stop_reason"):
        message["stop_reason"] = event["stop_reason"]
      # build_assistant_message_event records `provider`; logs written before
      # it did lack the field, and those messages keep converting thinking.
      if event.get("provider"):
        message["provider"] = event["provider"]
      return message

    if event_type == "runtime_guard" and event.get("guard") == "final_answer":
      messages: list[Message] = []
      draft_content_blocks = event.get("draft_content_blocks")
      if isinstance(draft_content_blocks, list):
        draft_message: Message = {
          "role": "assistant",
          "content": draft_content_blocks,
        }
        if event.get("draft_model"):
          draft_message["model"] = event["draft_model"]
        if event.get("draft_stop_reason"):
          draft_message["stop_reason"] = event["draft_stop_reason"]
        if event.get("draft_provider"):
          draft_message["provider"] = event["draft_provider"]
        messages.append(draft_message)
      return messages or None

    if event_type in {"tool_call_complete", "tool_call_interrupted"}:
      final_blocks = event.get("final_tool_result_blocks")
      if isinstance(final_blocks, list):
        blocks = [
          dict(block)
          for block in final_blocks
          if isinstance(block, dict) and not block.get("_event_only")
        ]
        if blocks:
          return {"role": "user", "content": blocks}

    if event_type == "tool_call_complete":
      tool_call_id = str(event.get("tool_call_id") or "")
      if not tool_call_id:
        return None
      error = event.get("error")
      if error is not None:
        content = json.dumps({"error": error}, default=str)
        block: dict[str, Any] = {
          "type": "tool_result",
          "tool_use_id": tool_call_id,
          "content": content,
          "is_error": True,
        }
      else:
        block = {
          "type": "tool_result",
          "tool_use_id": tool_call_id,
          "content": json.dumps(event.get("result"), default=str),
        }
        if event.get("is_error") is True:
          block["is_error"] = True
      return {
        "role": "user",
        "content": [block],
      }

    if event_type == "tool_call_interrupted":
      tool_name = str(event.get("tool_name") or "unknown_tool")
      tool_risk = str(event.get("tool_risk") or "side_effecting")
      started_at = event.get("original_started_at")
      fragments = [
        f"Previous run interrupted tool `{tool_name}`.",
        f"Risk: {tool_risk}.",
      ]
      if started_at is not None:
        fragments.insert(1, f"Original start time: {started_at}.")
      return {
        "role": "user",
        "content": "[Session log] " + " ".join(fragments),
      }

    if event_type == "interrupted":
      reason = str(event.get("reason") or "unknown")
      if reason == "caller_aborted":
        return {
          "role": "assistant",
          "content": [{"type": "text", "text": _STOPPED_TURN_MARKER}],
        }
      return {
        "role": "user",
        "content": f"[Session log] Previous run ended with interruption reason: {reason}.",
      }

    return None


__all__ = ["Message", "SessionContextBuilder"]
