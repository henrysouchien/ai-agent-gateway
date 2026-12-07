from __future__ import annotations

from dataclasses import dataclass, replace
import asyncio
import copy
import json
import logging
import time
import types
import uuid
from typing import Awaitable, Callable, Iterable, Literal, Mapping, Protocol, Sequence, TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union, cast

from agent_workflow_contracts import AdmittedTask, AgentCompletionEnvelope

from model_authority.spend_ledger import spend_context
from hank_model_transport.spend_metering import ambient_spend_attrs

from .session import run_attribution_spend_attrs
from .context_capture import ContextCapture, build_context_manifest_event, canonical_manifest_digest
from .event_adapter import TerminalDisposition
from .fork_request_handoff import (
  ForkRequestHandoff,
  build_mid_turn_handoff,
  build_post_turn_handoff,
  fork_credential_identity_available,
)
from .learning_fork_trigger import (
  LearningReceiptDelivery,
  claim_learning_receipts,
  flush_learning_fork_events,
  settle_learning_receipts,
  submit_learning_fork_after_turn,
  successful_memory_write_from_events,
)
from .runner_fork_agents import fork_suffix_messages
from .skill_lifecycle import drain_owned_lifecycle_task
from .runner_limits import (
  ContextPressureReminderDecision,
  TokenEstimateSnapshot,
  context_pressure_reminder_decision as _context_pressure_reminder_decision,
  effective_compaction_trigger as _effective_compaction_trigger,
  model_context_window as _model_context_window,
  system_prompt_estimate_text as _system_prompt_estimate_text,
  token_estimate_snapshot as _token_estimate_snapshot,
)
from .session_recap import build_context_composition_event, context_chars_by_group
from .server_compaction import (
  COMPACTION_SUMMARY_ANSWER_ERROR,
  CONTINUATION_NUDGE,
  MIN_COMPACT_GAIN_TOKENS,
  is_compaction_summary_answer,
  maybe_compact_current_messages,
  portable_compaction_enabled,
)
from .runner_prompt_rules import (
  last_user_message,
  prepend_system_prompt_preamble as _prepend_system_prompt_preamble,
)
from .runner_background_lifecycle import _attach_task_callback
from .runner_background_tasks import (
  dispatch_objective_echo,
  prepare_background_task_registration,
  task_registered_event_payload,
)
from .runner_cleanup import attach_cleanup_failure
from .runner_run_loop_defaults import (
  CONTINUE_NUDGE as _CONTINUE_NUDGE,
  MAX_NOTIFICATIONS_PER_TURN as _MAX_NOTIFICATIONS_PER_TURN,
  MAX_TOKENS_NUDGE as _MAX_TOKENS_NUDGE,
)
from .runner_session_lifecycle import _runner_attr
from .secret_boundary import (
  sanitize_tool_event,
  sanitization_failure_tool_input,
)
from .skill_completion_wal import TopLevelSkillCompletionEffectPlan
from .skill_context import reset_current_skill, set_current_skill
from .skill_limits import ActiveSkillAdmission
from .runner_session_events import (
  build_user_message_event as _build_user_message_event,
  USER_MESSAGE_ORIGIN_CLIENT,
  USER_MESSAGE_ORIGIN_RUNNER,
  UserMessageOrigin,
  build_todo_snapshot_event as _build_todo_snapshot_event,
  build_assistant_message_event as _build_assistant_message_event,
  build_chat_done_log_data as _build_chat_done_log_data,
  build_context_pressure_reminder as _build_context_pressure_reminder,
  build_context_warning_log_data as _build_context_warning_log_data,
  build_soft_budget_final_event as _build_soft_budget_final_event,
  build_soft_budget_steer_event as _build_soft_budget_steer_event,
  build_refusal_event as _build_refusal_event,
  build_runtime_guard_event as _build_runtime_guard_event,
  build_stream_complete_event as _build_stream_complete_event,
  build_token_estimate_log_data as _build_token_estimate_log_data,
  build_tool_calls_planned_event as _build_tool_calls_planned_event,
  build_turn_complete_event as _build_turn_complete_event,
  build_turn_complete_log_data as _build_turn_complete_log_data,
)
from .todo_checklist import (
  TodoSessionState,
  todo_session_state as _todo_session_state,
)
from .runner_soft_budget import (
  SoftBudgetAction,
  SoftBudgetLadder,
  soft_budget_steer_notice,
)
from .commercial_work_start import commercial_budget_stop_fields
from .runner_notifications import build_child_trust_policy as _build_child_trust_policy
from .runner_state import (
  FinalAnswerVerdict,
  NoToolUseTurnOutcome,
  SessionDrainState,
  TurnReminderState,
  assistant_turn_message as _assistant_turn_message,
  background_tasks_completed_user_message as _background_tasks_completed_user_message,
  budget_cost_progress as _budget_cost_progress,
  execute_tool_use_loop as _execute_tool_use_loop,
  model_visible_extra_blocks as _model_visible_extra_blocks,
  no_tool_use_turn_outcome as _no_tool_use_turn_outcome,
  normalized_run_config as _normalized_run_config,
  request_messages_aged as _request_messages_aged,
  request_messages_with_reminders as _request_messages_with_reminders,
  session_drain_state as _session_drain_state,
  stream_turn_log_summary as _stream_turn_log_summary,
  sub_agent_batch_error as _sub_agent_batch_error,
  turn_reminder_state as _turn_reminder_state,
  usage_cache_status as _usage_cache_status,
  user_turn_message as _user_turn_message,
  StreamTurnResult,
  StreamTurnFailure,
)
from hank_model_transport.runtime_helpers import (
  empty_usage_totals as _empty_usage_totals,
  select_run_max_tokens as _select_run_max_tokens,
)
from .runner_usage import (
  turn_usage_payload as _turn_usage_payload,
  usage_delta_state as _usage_delta_state,
  usage_snapshot,
)
from .task_registry import (
  TaskState,
  # … existing members remain; the state owner import sits beside it
  COORDINATOR_DEFAULT_PREAMBLE,
  CoordinatorConfig,
  NotificationQueue,
  ParentMessage,
  TaskEntry,
  TaskNotification,
  TaskState,
  format_parent_messages_for_model,
)
from .tool_dispatcher_approval_lifecycle import ApprovalPark

if TYPE_CHECKING:
  from .agent_session_log import AgentSessionLog
  from .agent_session_log_records import LogEntry
  from hank_model_transport.capability_execution import BoundCapabilityExecution
  from .containment_settings import ContainmentSettings
  from .context_builder import SessionContextBuilder
  from .event_log import EventLog
  from hank_model_transport.multi_user.billing import SessionUsageSummary, UsageEvent, _UsageAggregator
  from hank_model_transport.providers.base import CostEstimate, ModelInfo, ModelProvider
  from .runner_budget import CostAccumulator
  from .runner_tool_execution import AgentRunnerDispatcher
  from .skill_lifecycle import TopLevelSkillLifecycleMetadata
  from .task_registry import TaskRegistry
  from .sub_agent_result_evidence import SubAgentResultEvidence
  from .workflow_output_attachment import WorkflowOutputAttachment

log = logging.getLogger("agent_gateway.runner")

class _BuildChatDoneLogData(Protocol):
  def __call__(
    self,
    *,
    session_id: str,
    elapsed_s: float,
    turns: int,
    tools: Iterable[str],
    usage_totals: Dict[str, int],
    cost: float,
  ) -> Dict[str, Any]: ...


class _BuildStreamCompleteEvent(Protocol):
  def __call__(
    self,
    *,
    usage_totals: Dict[str, int],
    estimated_cost: float,
    est_system_tokens: int,
    est_tools_tokens: int,
    todo_measurements: Dict[str, int] | None = None,
    terminal_disposition: TerminalDisposition = "completed",
  ) -> Dict[str, Any]: ...


class _BuildContextWarningLogData(Protocol):
  def __call__(
    self,
    *,
    session_id: str,
    est_tokens: int,
    context_limit: int,
    turn: int | None = None,
  ) -> Dict[str, Any]: ...


class _BuildTokenEstimateLogData(Protocol):
  def __call__(
    self,
    *,
    session_id: str,
    est_system_tokens: int,
    est_messages_tokens: int,
    est_tools_tokens: int,
    est_total_tokens: int,
    message_count: int,
    tool_count: int,
    turn: int | None = None,
  ) -> Dict[str, Any]: ...


class _TokenEstimateSnapshot(Protocol):
  def __call__(
    self,
    *,
    system_text: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
  ) -> TokenEstimateSnapshot: ...




class _SessionDrainState(Protocol):
  def __call__(
    self,
    running_entries: List[Any],
    *,
    shutdown_failed: bool,
    unsettled_workflow_obstructions: int = 0,
  ) -> SessionDrainState: ...


class _BuildRuntimeGuardEvent(Protocol):
  def __call__(
    self,
    *,
    guard: str,
    message: str,
  ) -> Dict[str, Any]: ...


class _BuildContextPressureReminder(Protocol):
  def __call__(self, *, pct: int) -> str: ...


class _ContextPressureReminderDecision(Protocol):
  def __call__(
    self,
    *,
    est_tokens: int,
    context_limit: int,
    next_threshold_pct: int,
    initial_threshold_pct: int,
    step_pct: int,
  ) -> ContextPressureReminderDecision: ...


class _NoToolUseTurnOutcome(Protocol):
  def __call__(
    self,
    *,
    content_blocks: List[Any],
    provider: str,
    model: str,
    stop_reason: str | None,
    pending_notification_count: int,
    max_tokens_continuations: int,
    max_tokens_nudge: str,
  ) -> NoToolUseTurnOutcome: ...


def _assistant_content_blocks_for_persistence(
  dispatcher: Any,
  content_blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
  """Project assistant tool inputs for durable and presentation sinks."""

  projected = copy.deepcopy(content_blocks)
  for block in projected:
    if (
      not isinstance(block, dict)
      or block.get("type") not in {"tool_use", "server_tool_use"}
    ):
      continue
    tool_input = block.get("input")
    if not isinstance(tool_input, dict):
      block["input"] = sanitization_failure_tool_input()
      continue
    try:
      redacted = dispatcher.redact_raw_tool_input_for_history(
        str(block.get("name") or "tool"),
        tool_input,
      )
    except Exception:
      redacted = sanitization_failure_tool_input()
    block["input"] = (
      redacted
      if isinstance(redacted, dict)
      else sanitization_failure_tool_input()
    )
  return projected


def _provider_startup_error_message(provider: Any, exc: BaseException) -> str:
  """The typed terminal for a provider client-creation failure.

  A credential error the owner typed carries its own code and next call; that
  typed terminal surfaces here (`credential_unavailable` for a retired,
  superseded or removed generation, `store_unreadable` for an unreadable
  store), never a bare "could not create client". Anything else keeps the
  existing provider-startup wording.
  """
  credential_code = getattr(exc, "code", None)
  if credential_code in {"credential_unavailable", "store_unreadable"}:
    next_call = getattr(exc, "next_call", None)
    message = f"{credential_code}: {exc}"
    if next_call:
      message = f"{message} | next: {next_call}"
    return message
  provider_name = str(getattr(provider, "name", "unknown") or "unknown")
  return f"Provider startup failed: could not create client for provider={provider_name}."


def _planned_tool_calls(
  dispatcher: Any,
  tool_uses: list[tuple[str, str, dict[str, Any]]],
  display_for: Callable[[str, dict[str, Any]], dict[str, str] | None],
) -> list[dict[str, Any]]:
  """Project one model turn's tool uses, in model order, for the wire.

  Inputs go through the same raw-input projection the persisted assistant
  message uses; ``display`` is built from that redacted input exactly as
  ``tool_call_start`` builds its own.
  """

  blocks = _assistant_content_blocks_for_persistence(
    dispatcher,
    [
      {"type": "tool_use", "id": tool_id, "name": tool_name, "input": tool_input}
      for tool_id, tool_name, tool_input in tool_uses
    ],
  )
  return [
    {
      "tool_call_id": block["id"],
      "tool_name": block["name"],
      "tool_input": block["input"],
      "display": display_for(block["name"], block["input"]),
    }
    for block in blocks
  ]


def _settle_held_repair_turn(
  runner: Any,
  turn: StreamTurnResult,
  transform: Callable[[str], str] | None,
  *,
  logger: logging.Logger,
  turn_count: int,
) -> Callable[[str], str] | None:
  """What a hold repair's splice does after a reply; returns the transform the
  next turn carries (a tool turn keeps it), or ``None`` once the reply is consumed.

  A completed reply was spliced and emitted by the stream. A reply the
  provider cut off at ``max_tokens``, or paused (``pause_turn``, ``compaction``:
  the loop continues the same reply), stays held: the continuation's text is
  appended to it and the whole reply spliced once. A reply that failed
  mid-stream, or an empty reply, settles on the draft, so the client that
  cleared its draft on ``answer_revision_started`` shows the whole answer again
  and no clause is replaced by a fragment (audits 1b7646d5b287, d2b4f6e6e466)."""
  if transform is None or turn.tool_uses:
    return transform
  if turn.stop_reason == "end_turn" and turn.full_text:
    return None
  if turn.stop_reason in ("max_tokens", "pause_turn", "compaction"):
    held = turn.full_text
    logger.info(
      "[%s] Repair reply stopped on %s at turn %d; holding %d chars for its continuation",
      runner._sid, turn.stop_reason, turn_count, len(held),
    )
    # An empty tail is the settlement signal: a continuation that fails or
    # comes back empty settles on the draft, never on the cut-off prefix.
    return lambda tail: transform(held + tail) if tail else transform("")
  settled = transform("")
  turn.full_text = settled
  turn.content_blocks = [
    block for block in turn.content_blocks
    if not (isinstance(block, dict) and block.get("type") == "text")
  ] + [{"type": "text", "text": settled}]
  runner._append({"type": "text_delta", "text": settled})
  return None


def _tool_result_ids(messages: list[dict[str, Any]]) -> set[str]:
  return {
    str(block["tool_use_id"])
    for message in messages
    for content in (message.get("content"),)
    for block in (
      content if isinstance(content, list) else []
    )
    if (
      isinstance(block, dict)
      and block.get("type") == "tool_result"
      and isinstance(block.get("tool_use_id"), str)
      and block["tool_use_id"]
    )
  }


def _agent_completion_contract_error(
  *,
  tool_uses: list[tuple[str, str, dict[str, Any]]],
  tool_result_blocks: list[dict[str, Any]],
) -> str | None:
  """Validate newly normalized foreground run-agent deliveries.

  Existing non-envelope results are left to the executor cutover.  Once a
  result identifies itself as an AgentCompletionEnvelope, however, it must
  remain fully parseable after model-context materialization.  This detects a
  generic tool-result compactor turning that envelope into a clipped prefix.
  """

  foreground_ids = {
    tool_use_id
    for tool_use_id, tool_name, tool_input in tool_uses
    if (
      tool_name == "run_agent"
      and isinstance(tool_input, dict)
      and tool_input.get("background", True) is False
    )
  }
  if not foreground_ids:
    return None
  for block in tool_result_blocks:
    if (
      not isinstance(block, dict)
      or block.get("tool_use_id") not in foreground_ids
      or block.get("is_error") is True
    ):
      continue
    content = block.get("content")
    if not isinstance(content, str):
      continue
    identifies_completion = (
      "agent-completion:" in content
      or '"task_result_ref"' in content
      or '"parent_materialization"' in content
    )
    if not identifies_completion:
      continue
    try:
      payload = json.loads(content)
      AgentCompletionEnvelope.model_validate(payload)
    except Exception as exc:
      return (
        "agent_completion_contract_invalid: normalized run_agent result "
        "was not a complete AgentCompletionEnvelope after context "
        f"materialization ({type(exc).__name__})."
      )
  return None


def _acknowledge_consumed_background_results(
  runner: Any,
  *,
  consumed_tool_result_ids: set[str],
) -> None:
  pending = getattr(
    runner,
    "_pending_background_result_acks",
    None,
  )
  if not isinstance(pending, dict):
    return
  for tool_use_id in consumed_tool_result_ids:
    acknowledgement = pending.pop(tool_use_id, None)
    if (
      not isinstance(acknowledgement, tuple)
      or len(acknowledgement) != 2
    ):
      continue
    task_id, notification_generation = acknowledgement
    if (
      isinstance(task_id, str)
      and isinstance(notification_generation, int)
      and not isinstance(notification_generation, bool)
    ):
      runner._task_registry.mark_notification_payload_retrieved(
        task_id,
        notification_generation=notification_generation,
      )
      acknowledgement_key = (task_id, notification_generation)
      for pending_tool_use_id, pending_acknowledgement in list(
        pending.items()
      ):
        if pending_acknowledgement == acknowledgement_key:
          pending.pop(pending_tool_use_id, None)


def _discard_unavailable_background_result_acks(
  runner: Any,
  *,
  available_tool_result_ids: set[str],
) -> None:
  pending = getattr(
    runner,
    "_pending_background_result_acks",
    None,
  )
  recovery_pairs = getattr(
    runner,
    "_background_ack_recovery_pairs",
    None,
  )
  if not isinstance(pending, dict) or not isinstance(
    recovery_pairs,
    set,
  ):
    return
  for tool_use_id, acknowledgement in list(pending.items()):
    if tool_use_id in available_tool_result_ids:
      continue
    pending.pop(tool_use_id, None)
    if (
      isinstance(acknowledgement, tuple)
      and len(acknowledgement) == 2
      and isinstance(acknowledgement[0], str)
      and isinstance(acknowledgement[1], int)
      and not isinstance(acknowledgement[1], bool)
    ):
      recovery_pairs.add(acknowledgement)


async def _record_intervention(
  runner: Any,
  logger: logging.Logger,
  *,
  guard: str,
  message: str,
  **detail: Any,
) -> None:
  """Journal one loop intervention with the text it injected or the reason it
  acted. Durable-only, like the delivery nudges: never on the client wire,
  never replayed into context. A failed write is logged and dropped."""
  try:
    await runner._append_durable_event({
      **_build_runtime_guard_event(guard=guard, message=message),
      **detail,
    })
  except Exception as exc:
    logger.warning(
      "[%s] %s record suppressed | exception_type=%s",
      runner._sid,
      guard,
      type(exc).__name__,
    )


def _tool_calls_skipped_after_stop(
  tool_result_blocks: Sequence[Any],
) -> set[str]:
  """Call ids the tool loop answered with its skip error instead of
  dispatching, because an earlier result ended the turn."""
  skipped: set[str] = set()
  for block in tool_result_blocks:
    if not isinstance(block, dict) or block.get("is_error") is not True:
      continue
    content = block.get("content")
    if not isinstance(content, str):
      continue
    try:
      payload = json.loads(content)
    except ValueError:
      continue
    error = payload.get("error") if isinstance(payload, dict) else None
    if (
      isinstance(error, dict)
      and error.get("code") == "tool_skipped_after_terminal_result"
    ):
      skipped.add(str(block.get("tool_use_id") or ""))
  return skipped


async def _send_todo_reminder(
  runner: Any,
  todo_state: TodoSessionState,
  *,
  answer_turn: int | None,
  current_messages: list[dict[str, Any]],
  logger: logging.Logger,
  user_turn_message: Callable[[Any], Dict[str, Any]],
) -> None:
  """Append the stop-time checklist reminder (§6) and record it as a
  ``todo_reminder`` snapshot; ``answer_turn`` is the model turn whose reply
  carried the answer, ``None`` for a stop that wrote none."""
  reminder_text = todo_state.next_reminder(answer_turn=answer_turn)
  current_messages.append(user_turn_message(reminder_text))
  await _record_intervention(
    runner,
    logger,
    guard="todo_reminder",
    message=reminder_text,
  )
  try:
    await runner._append_durable_event(
      _build_todo_snapshot_event(
        todo_state.checklist,
        actor="agent",
        op="todo_reminder",
        gateway_session_id=todo_state.gateway_session_id,
      )
    )
  except Exception as exc:
    logger.warning(
      "[%s] todo reminder record suppressed | exception_type=%s",
      runner._sid,
      type(exc).__name__,
    )


def _unread_settled_handle_entries(runner: Any) -> list[Any]:
  """Settled tasks whose delivered result handle was never read (CUR-E2E-08).

  These are NOT delivery obligations and NOT success blockers: the
  notification was rendered and acked, the settlement is real, and finish
  stays allowed after one ignored reminder. The predicate is deliberately
  narrow: a terminal entry, an envelope whose materialization is a bare
  ``result_handle`` (an authored summary already delivers usable inline
  text), a notification the model has already consumed (``delivered`` —
  queued/omitted states are owned by the existing delivery machinery), an
  unexercised read grant, and settlement this writer owns.
  """
  entries: list[Any] = []
  for entry in runner._task_registry.list_tasks():
    if not getattr(entry, "completed", False):
      continue
    if getattr(entry, "result_content_read", False):
      continue
    if getattr(entry, "notification_delivery_state", None) != "delivered":
      continue
    envelope = getattr(entry, "completion_envelope", None)
    materialization = getattr(envelope, "parent_materialization", None)
    if getattr(materialization, "kind", None) != "result_handle":
      continue
    settlement_owned = (
      not bool(getattr(entry, "reconstructed_from_log", False))
      or getattr(runner, "_role", None) == "writer"
    )
    if not settlement_owned:
      continue
    entries.append(entry)
  return entries


#: Tasks named per reminder turn. The arms slice to this bound BEFORE adding
#: to the reminded set, so an over-cap fan-out gets its remaining tasks named
#: at the next stop boundary instead of being silently marked reminded.
_UNREAD_HANDLE_NUDGE_MAX_TASKS = 10

#: The forced-final turn the soft-budget ladder (or the final-answer clamp)
#: opens exists to settle the run with what it has; unless the model is
#: told so, it spends that turn launching more work
#: (m1-eval-research-build-journey-errors).
MAX_TURNS_SYNTHESIS_REMINDER = (
  "The turn budget for this request is spent. This is your final turn: do not "
  "start new work or call tools. Write your answer now from what you have, say "
  "plainly which parts of the request you did not get to because you ran out "
  "of steps (never another reason), and offer to continue them in the next "
  "message."
)


def spend_ceiling_synthesis_reminder(spent_usd: float, ceiling_usd: float) -> str:
  """The forced-final reminder when the run's dollar spend ceiling opened it."""

  return (
    f"The spend ceiling for this request is reached: ${spent_usd:.2f} spent "
    f"against a ${ceiling_usd:.2f} ceiling. This is your final turn: do not "
    "start new work or call tools. Write your answer now from the evidence "
    "already produced, and say plainly what is incomplete."
  )


def _declared_doors_when_none_called(
  doors: frozenset[str],
  entries: Iterable[Any],
  messages: Iterable[Any],
) -> tuple[str, ...]:
  """The declared doors, sorted, when the run called none of them; else ().

  One called door settles the run's result: a skill with several doors names
  alternatives, and a refused call has its own answer. A call counts from the
  run's log (``tool_call_start``) or from the transcript's ``tool_use`` blocks,
  so a resumed run whose log starts empty still sees its earlier calls.
  """

  called = {
    event.get("tool_name")
    for entry in entries
    if isinstance(event := getattr(entry, "event", None), dict)
    and event.get("type") == "tool_call_start"
  }
  for message in messages:
    content = message.get("content") if isinstance(message, dict) else None
    if message.get("role") != "assistant" if isinstance(message, dict) else True:
      continue
    if isinstance(content, list):
      called.update(
        block.get("name")
        for block in content
        if isinstance(block, dict) and block.get("type") == "tool_use"
      )
  if doors & called:
    return ()
  return tuple(sorted(doors))


def _unread_result_handle_nudge(entries: list[Any]) -> str:
  lines: list[str] = []
  for entry in entries[:_UNREAD_HANDLE_NUDGE_MAX_TASKS]:
    materialization = getattr(
      getattr(entry, "completion_envelope", None),
      "parent_materialization",
      None,
    )
    content_id = getattr(
      getattr(materialization, "source", None), "content_id", ""
    )
    grant_id = getattr(
      getattr(materialization, "read_grant", None), "grant_id", ""
    )
    echo = dispatch_objective_echo(entry) or "objective unavailable"
    lines.append(
      f"- task {getattr(entry, 'task_id', '')} ({echo}): "
      f"get_agent_result_content(content_id=\"{content_id}\", "
      f"read_grant_id=\"{grant_id}\")"
    )
  listing = "\n".join(lines)
  return (
    "[System: The following background task result(s) were delivered as "
    "content handles and have never been read:\n"
    f"{listing}\n"
    "Each of these tasks is SETTLED — completed, not running, not "
    "outstanding. Before finishing, either read each result now and "
    "integrate it, or state explicitly in your answer that it was not "
    "integrated and why. Do not describe any of these tasks as still "
    "running or outstanding.]"
  )


def _pending_omitted_background_task_ids(runner: Any) -> list[str]:
  return [
    entry.task_id
    for entry in runner._task_registry.list_tasks()
    if entry.notification_delivery_state in {
      "payload_omitted",
      "queue_omitted",
    }
  ]


def _async_task_fingerprint(task: Any) -> tuple[Any, ...]:
  if task is None:
    return ("none",)
  done = getattr(task, "done", None)
  if not callable(done):
    return ("malformed", id(task), type(task).__name__)
  try:
    is_done = bool(done())
  except Exception as exc:
    return (
      "inspection_error",
      id(task),
      type(task).__name__,
      type(exc).__name__,
    )
  return ("task", id(task), is_done)


def _task_collection_snapshot(
  values: Any,
) -> tuple[bool, tuple[tuple[Any, ...], ...]]:
  try:
    tasks = tuple(values or ())
  except Exception:
    return True, (("malformed_collection", id(values)),)
  fingerprints = tuple(
    sorted(
      (_async_task_fingerprint(task) for task in tasks),
      key=repr,
    )
  )
  unfinished = any(
    fingerprint[0] != "none"
    and (
      fingerprint[0] != "task"
      or fingerprint[2] is not True
    )
    for fingerprint in fingerprints
  )
  return unfinished, fingerprints


def _completion_task_collection_read(
  values: Any,
  fingerprints: tuple[tuple[Any, ...], ...],
) -> dict[str, Any]:
  """Project the owner's task inspection, retaining unknown collections."""

  inspectable = (
    isinstance(values, (set, frozenset, list, tuple))
    and not any(row[0] == "malformed_collection" for row in fingerprints)
  )
  return {
    "count": len(fingerprints) if inspectable else None,
    "refs": [
      {
        "ref": str(row[1]) if len(row) > 1 else None,
        "done": row[2] if row and row[0] == "task" and len(row) > 2 else None,
        "inspection": row[0] if row else "unknown",
      }
      for row in fingerprints
    ] if inspectable else None,
  }


def _background_success_snapshot(
  runner: Any,
  *,
  completion_read: dict[str, Any] | None = None,
) -> tuple[tuple[str, ...], tuple[Any, ...]]:
  """Return blockers and an immutable terminal-settlement fingerprint."""

  blockers: list[str] = []
  registry = runner._task_registry
  self_task = getattr(runner, "_admitted_self_task", None)
  # The runner's own admitted job settles after this child-obligation fence.
  entries = [
    entry for entry in registry.list_tasks()
    if entry is not self_task
  ]

  pending_initializations = getattr(
    runner, "_pending_background_initializations", None
  )
  initialization_unfinished, initialization_fingerprint = (
    _task_collection_snapshot(pending_initializations)
  )
  if initialization_unfinished:
    blockers.append("background_initialization_or_reconciliation")
  pending_completion_appends = getattr(
    runner, "_pending_background_completion_appends", None
  )
  completion_unfinished, completion_fingerprint = (
    _task_collection_snapshot(pending_completion_appends)
  )
  if completion_unfinished:
    blockers.append("background_completion_persistence")

  entry_fingerprints: list[tuple[Any, ...]] = []
  for entry in entries:
    initialization_task = _async_task_fingerprint(
      getattr(entry, "initialization_task", None)
    )
    required_skill_result_task = _async_task_fingerprint(
      getattr(entry, "required_skill_result_task", None)
    )
    metadata = getattr(entry, "metadata", {})
    required_skill_lifecycle = (
      metadata.get("required_skill_lifecycle")
      if isinstance(metadata, dict)
      else None
    )
    requires_skill_result = (
      isinstance(metadata, dict)
      and "required_skill_lifecycle" in metadata
    )
    required_skill_result_settled = bool(
      getattr(entry, "required_skill_result_settled", False)
    )
    state = getattr(entry, "state", None)
    state_value = getattr(state, "value", str(state))
    pending_final_state = getattr(entry, "pending_final_state", None)
    pending_final_state_value = getattr(
      pending_final_state,
      "value",
      str(pending_final_state),
    )
    completion_persistence_state = str(
      getattr(entry, "completion_persistence_state", "")
    )
    terminal_state_values = {
      TaskState.COMPLETED.value,
      TaskState.FAILED.value,
      TaskState.KILLED.value,
    }
    terminal_committed = (
      completion_persistence_state == "committed"
      and (
        state_value in terminal_state_values
        or pending_final_state_value in terminal_state_values
      )
    )
    settlement_owned = (
      not bool(getattr(entry, "reconstructed_from_log", False))
      or getattr(runner, "_role", None) == "writer"
    )
    entry_fingerprints.append((
      str(getattr(entry, "task_id", "")),
      str(state_value),
      int(getattr(entry, "notification_generation", 0)),
      str(getattr(entry, "notification_delivery_state", "")),
      str(getattr(entry, "registration_persistence_state", "")),
      completion_persistence_state,
      bool(getattr(entry, "completion_finalizer_detached", False)),
      pending_final_state_value,
      bool(getattr(entry, "start_hook_invoked", False)),
      bool(getattr(entry, "completion_callback_invoked", False)),
      requires_skill_result,
      repr(required_skill_lifecycle),
      required_skill_result_settled,
      terminal_committed,
      settlement_owned,
      required_skill_result_task,
      initialization_task,
    ))
    if (
      requires_skill_result
      and terminal_committed
      and settlement_owned
      and not required_skill_result_settled
    ):
      blockers.append("background_required_skill_result_settlement")
    if (
      bool(getattr(entry, "completion_finalizer_detached", False))
      or completion_persistence_state in {"in_flight", "uncertain"}
      or initialization_task[0] not in {"none", "task"}
      or (
        initialization_task[0] == "task"
        and initialization_task[2] is not True
      )
    ):
      blockers.append("background_finalization")

  pending_delivery_states = {
    "queued",
    "payload_omitted",
    "queue_omitted",
  }
  if any(
    getattr(entry, "notification_delivery_state", None)
    in pending_delivery_states
    for entry in entries
  ):
    blockers.append("background_result_delivery")

  queue = runner._notification_queue
  try:
    queued_notifications = tuple(queue.peek())
    queue_pending_count = int(queue.pending_count)
  except Exception as exc:
    queued_notifications = ()
    queue_pending_count = -1
    blockers.append("notification_queue_uninspectable")
    queue_fingerprint: tuple[Any, ...] = (
      "inspection_error",
      type(exc).__name__,
    )
  else:
    queue_fingerprint = tuple(
      (
        getattr(notification, "_queue_token", None),
        str(getattr(notification, "task_id", "")),
        getattr(notification, "notification_generation", None),
        str(getattr(notification, "event", "")),
        getattr(notification, "omission_reason_override", None),
      )
      for notification in queued_notifications
    )
    if queue_pending_count > 0:
      blockers.append("background_result_delivery")

  pending_acknowledgements = getattr(
    runner,
    "_pending_background_result_acks",
    None,
  )
  if not isinstance(pending_acknowledgements, dict):
    blockers.append("background_result_acknowledgement_malformed")
    acknowledgement_fingerprint: tuple[Any, ...] = (
      "malformed",
      type(pending_acknowledgements).__name__,
      id(pending_acknowledgements),
    )
  else:
    if pending_acknowledgements:
      blockers.append("background_result_acknowledgement")
    acknowledgement_fingerprint = tuple(
      sorted(
        (
          str(tool_use_id),
          (
            "valid",
            acknowledgement[0],
            acknowledgement[1],
          )
          if (
            isinstance(acknowledgement, tuple)
            and len(acknowledgement) == 2
            and isinstance(acknowledgement[0], str)
            and isinstance(acknowledgement[1], int)
            and not isinstance(acknowledgement[1], bool)
          )
          else (
            "malformed",
            type(acknowledgement).__name__,
            id(acknowledgement),
          ),
        )
        for tool_use_id, acknowledgement
        in pending_acknowledgements.items()
      )
    )

  try:
    delivery_obligations = runner._background_delivery_grace_obligations()
  except Exception as exc:
    blockers.append("background_delivery_obligations_uninspectable")
    obligation_fingerprint: tuple[Any, ...] = (
      "inspection_error",
      type(exc).__name__,
    )
  else:
    obligation_fingerprint = tuple(
      sorted(
        (
          str(task_id),
          int(generation),
          str(phase),
          int(credits),
        )
        for (task_id, generation, phase), credits
        in delivery_obligations.items()
      )
    )
    if delivery_obligations:
      blockers.append("background_result_delivery")

  fingerprint = (
    int(getattr(registry, "_seq", 0)),
    tuple(sorted(entry_fingerprints)),
    initialization_fingerprint,
    completion_fingerprint,
    int(getattr(queue, "_next_queue_token", 0)),
    queue_pending_count,
    queue_fingerprint,
    acknowledgement_fingerprint,
    obligation_fingerprint,
  )
  if completion_read is not None:
    queue_inspectable = queue_pending_count != -1
    acknowledgements_inspectable = isinstance(pending_acknowledgements, dict)
    obligations_inspectable = (
      "background_delivery_obligations_uninspectable" not in blockers
    )
    completion_read.update({
      "blockers": list(dict.fromkeys(blockers)),
      "pending_initializations": _completion_task_collection_read(
        pending_initializations, initialization_fingerprint
      ),
      "pending_completion_appends": _completion_task_collection_read(
        pending_completion_appends, completion_fingerprint
      ),
      "notifications": {
        "count": queue_pending_count if queue_inspectable else None,
        "refs": [
          {
            "queue_token": row[0],
            "task_id": row[1],
            "notification_generation": row[2],
            "event": row[3],
            "omission_reason_override": row[4],
          }
          for row in queue_fingerprint
        ] if queue_inspectable else None,
      },
      "pending_acknowledgements": {
        "count": (
          len(acknowledgement_fingerprint)
          if acknowledgements_inspectable else None
        ),
        "refs": [
          {
            "tool_use_id": tool_use_id,
            "task_id": row[1] if row[0] == "valid" else None,
            "notification_generation": row[2] if row[0] == "valid" else None,
            "inspection": row[0],
          }
          for tool_use_id, row in acknowledgement_fingerprint
        ] if acknowledgements_inspectable else None,
      },
      "delivery_obligations": {
        "count": len(obligation_fingerprint) if obligations_inspectable else None,
        "refs": [
          {
            "task_id": task_id,
            "notification_generation": generation,
            "phase": phase,
            "credits": credits,
          }
          for task_id, generation, phase, credits in obligation_fingerprint
        ] if obligations_inspectable else None,
      },
    })
  return tuple(dict.fromkeys(blockers)), fingerprint


def _omitted_background_result_nudge(task_ids: list[str]) -> str:
  shown = task_ids[:20]
  remaining = len(task_ids) - len(shown)
  suffix = (
    f" and {remaining} more listed by task_id='*'"
    if remaining > 0
    else ""
  )
  return (
    "[System: Background result payload delivery is still required for exact "
    f"task IDs {', '.join(shown)}{suffix}. Retrieve each exact task ID now, "
    "following opaque cursors through the final page. Do not finish while "
    "these explicitly omitted results remain retained.]"
  )

def _require_fresh_runner(summary_emitted: bool) -> None:
  if summary_emitted:
    raise RuntimeError(
      "AgentRunner is single-use; construct a new runner for subsequent runs"
    )



def _merge_usage_totals(usage_totals: Dict[str, Any], usage: dict[str, Any] | None) -> None:
  if not usage:
    return
  for key in (
    "input_tokens",
    "output_tokens",
    "reasoning_tokens_observed",
    "provider_units",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
  ):
    usage_totals[key] = int(usage_totals.get(key, 0) or 0) + int(usage.get(key, 0) or 0)
  accumulated_units = usage_totals.setdefault("provider_unit_deltas", {})
  if not isinstance(accumulated_units, dict):
    accumulated_units = {}
    usage_totals["provider_unit_deltas"] = accumulated_units
  for operation, count in dict(usage.get("provider_unit_deltas") or {}).items():
    accumulated_units[str(operation)] = int(accumulated_units.get(str(operation), 0) or 0) + int(count or 0)
  wait_ms = int(usage.get("provider_wait_ms", 0) or 0)
  if wait_ms:
    usage_totals["provider_wait_ms"] = (
      int(usage_totals.get("provider_wait_ms", 0) or 0) + wait_ms
    )
  for key in (
    "capability_bind",
    "provider_reported_model",
    "tier",
    "failover_reason",
    "failed_over_from",
  ):
    value = usage.get(key)
    if value is not None:
      usage_totals[key] = value


def _is_anchor_only_compaction_message(message: dict[str, Any] | None) -> bool:
  if not isinstance(message, dict) or message.get("role") != "assistant":
    return False
  if str(message.get("stop_reason") or "") != "compaction":
    return False
  content = message.get("content")
  return (
    isinstance(content, list)
    and len(content) == 1
    and isinstance(content[0], dict)
    and content[0].get("type") == "compaction"
  )


@dataclass(frozen=True, slots=True)
class _NoToolTurnOutcome:
  action: Literal["break", "continue"]
  delivery_epoch_active: bool
  delivery_turn_compelled: bool
  delivered_notifications: list[TaskNotification]
  learning_real_final_response: bool
  max_tokens_continuation_pending: bool
  max_tokens_continuations: int
  terminal_failure: tuple[str, str] | None
  terminal_success_reason: str | None
  final_answer_check_performed: bool
  terminal_door_reminder_performed: bool
  # A hold repair's splice still pending for the next reply.
  next_turn_text_transform: Callable[[str], str] | None = None
  # This answer's max_tokens segments so far, for the final answer check.
  continued_answer_text: str = ""


@dataclass(frozen=True, slots=True)
class _ToolTurnOutcome:
  action: Literal["break", "continue"]
  delivery_epoch_active: bool
  delivery_turn_compelled: bool
  terminal_failure: tuple[str, str] | None
  terminal_success_reason: str | None
  approval_park: ApprovalPark | None = None


def _deliver_todo_analyst_note(
  todo_state: TodoSessionState | None,
  current_messages: list[dict[str, Any]],
  user_turn_message: Callable[[Any], Dict[str, Any]],
) -> str | None:
  """An analyst edit accepted while the turn ran reaches the model at the
  next request boundary, once; delivering it marks the revision seen.
  Returns the note delivered, if any."""
  if todo_state is None:
    return None
  note = todo_state.take_analyst_note()
  if note is not None:
    current_messages.append(user_turn_message(note))
  return note



def _anchored_compaction_estimate(
  est_total_tokens: int,
  last_real_input: int | None,
  last_real_est: int | None,
) -> int:
  if last_real_input is None:
    return est_total_tokens
  est_delta = max(0, est_total_tokens - last_real_est) if last_real_est is not None else 0
  return last_real_input + est_delta


async def _try_reactive_compaction_retry(
  runner: Any,
  *,
  client: Any,
  config: dict[str, Any],
  apply_portable_compaction: Callable[..., Awaitable[bool]],
  is_context_window: bool,
  reactive_retry_attempted: bool,
  portable_compaction_applied: bool,
  effective_compaction_trigger: int | None,
  native_compaction: bool,
  settle_stream_usage: bool = False,
  upstream_model: str = "",
  usage_before_stream: dict[str, Any] | None = None,
  usage_totals: dict[str, Any] | None = None,
  usage_delta_state_fn: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
) -> tuple[bool, Any, float, dict[str, Any] | None]:
  """Attempt one reactive portable compaction and client rebuild on context-window exhaustion."""
  settled_cost = 0.0
  next_usage_before = usage_before_stream
  if (
    is_context_window
    and settle_stream_usage
    and usage_before_stream is not None
    and usage_totals is not None
    and usage_delta_state_fn is not None
  ):
    # Freeze and settle this billable provider request BEFORE awaiting
    # reactive compaction so a paid summarizer is never double-counted
    # into this request's delta and compaction errors cannot drop spend.
    pre_retry_usage_state = usage_delta_state_fn(usage_before_stream, usage_totals)
    if pre_retry_usage_state.has_tokens:
      pre_retry_usage_event = runner._build_usage_event(
        model=upstream_model, usage_totals=pre_retry_usage_state.usage,
      )
      settled_cost = pre_retry_usage_event.cost_usd
      await runner._call_on_usage(pre_retry_usage_event)
      next_usage_before = dict(usage_totals)
  if not (
    is_context_window
    and not reactive_retry_attempted
    and not portable_compaction_applied
    and effective_compaction_trigger is not None
    and not native_compaction
  ):
    return False, client, settled_cost, next_usage_before
  applied = await apply_portable_compaction(force=True)
  if usage_totals is not None:
    # Any paid summarizer call already emitted its own usage receipt inside
    # apply_portable_compaction; advance the baseline even when unapplied so
    # the stream's final usage delta never emits a duplicate receipt.
    next_usage_before = dict(usage_totals)
  if not applied:
    return False, client, settled_cost, next_usage_before
  try:
    await runner._close_client(client, timeout=2.0)
  except Exception:
    pass
  await runner._prepare_credential(config)
  rebuilt = runner._provider.create_client(config)
  runner._set_client(rebuilt)
  return True, rebuilt, settled_cost, next_usage_before


class RunnerRunLoopMixin:
  _on_runner_id_assigned: Callable[[str], None] | None = None
  _stream_started_at: float | None = None
  _approval_park: ApprovalPark | None = None
  _continued_skill_admission: ActiveSkillAdmission | None = None
  _request_reminders_carried: Mapping[str, object] = types.MappingProxyType({})
  _final_answer_check: Callable[
    [str], Awaitable[FinalAnswerVerdict | None]
  ] | None = None
  _final_answer_check_mode: Literal["hold", "append", "off"] = "hold"

  def background_completion_read(self) -> tuple[dict[str, Any], tuple[Any, ...]]:
    """Copy native background facts and the exact terminal fence fingerprint."""

    facts: dict[str, Any] = {}
    _, fingerprint = _background_success_snapshot(self, completion_read=facts)
    return facts, fingerprint

  if TYPE_CHECKING:
    _agent_session_log: AgentSessionLog | None
    _admitted_self_task: TaskEntry | None
    _admitted_self_prior_evidence: SubAgentResultEvidence | None
    _capability_execution: BoundCapabilityExecution
    _compaction_instructions: str | None
    _context_builder: SessionContextBuilder | None
    _tool_result_aging_stubs: dict[str, str]
    _context_capture: ContextCapture | None
    _context_pressure_next_reminder_pct: int
    _background_notifications_enabled: bool
    _notification_queue: NotificationQueue
    _cost_accumulator: CostAccumulator
    _soft_budget_kind: str
    _durable_attach_emitted: bool
    _fork_suffix_tokens: int
    _first_text_at: float | None
    _last_context_manifest_digest: str | None
    _last_assistant_message_seq: int | None
    _message_inbox: asyncio.Queue[ParentMessage] | None
    _last_durable_seq: int
    _mid_turn_fork_handoff: ForkRequestHandoff | None
    _full_session_id: str
    _gateway_session_id: str
    _gateway_session: Any
    _parent_turn_id: str | None
    _role: str
    _sub_agent_id: str | None
    _runner_id: str | None
    _request_id: str
    _usage_user_id: str
    _aggregator: _UsageAggregator
    _log: EventLog
    _parent_aggregator: _UsageAggregator | None
    _task_registry: TaskRegistry
    _top_level_skill_started_committed: bool
    _summary_emitted: bool
    _session_usage_summary: SessionUsageSummary | None

    async def _acquire_writer_lease_and_recover(self) -> None: ...
    def _background_delivery_grace_credit_limit(self) -> int: ...
    _full_session_id: str
    _provider: ModelProvider
    _sid: str
    _top_level_skill_completion_effect_plan: (
      TopLevelSkillCompletionEffectPlan | None
    )
    _top_level_skill_lifecycle: TopLevelSkillLifecycleMetadata | None

    def _append(self, event: Dict[str, Any]) -> Any | None: ...
    def _credential_session_id(self) -> str | None: ...
    def _resumed_task_ids_from_registry(self, task_id: str) -> list[str]: ...
    async def _execute_resume_approved_call(
      self,
      messages: List[Dict[str, Any]],
      base_kwargs: Dict[str, Any],
    ) -> None: ...


    async def _append_durable_event(
      self,
      event: Dict[str, Any],
    ) -> Any | None: ...

    async def _await_write_lease_handoff(self) -> bool: ...
    async def _restore_resume_approved_capability_execution(self) -> None: ...


    async def _call_on_before_stream_complete(
      self,
      terminal_event: Dict[str, Any] | None = None,
    ) -> None: ...

    async def _call_on_session_summary(
      self,
      summary: SessionUsageSummary,
      *,
      reconciled: SessionUsageSummary | None = None,
    ) -> None: ...

    async def _close_client(
      self,
      client: object,
      timeout: float = 2.0,
    ) -> None: ...



    async def _emit_operator_pause_event(
      self,
      safe_boundary: str,
    ) -> None: ...


    async def _emit_run_error_event(
      self,
      exc: BaseException,
      *,
      phase: str = "run",
      server_terminal_cause: str | None = None,
    ) -> None: ...


    async def _emit_interrupted_event(
      self,
      reason: str,
      *,
      extra_fields: Dict[str, Any] | None = None,
    ) -> None: ...

    def _estimate_usage_cost(
      self,
      model: str,
      usage_totals: Dict[str, Any],
    ) -> CostEstimate: ...
    async def _settle_run_closure(
      self,
      *,
      clean_detach_reason: str,
      run_error: BaseException | None,
    ) -> bool: ...

    def _context_surface_records(self) -> list[dict[str, Any]]: ...

    async def force_close(self, timeout: float = 2.0) -> None: ...
    @staticmethod
    def _inject_system_prompt_reminder(
      system_prompt: Optional[Union[str, List[Tuple[str, bool]]]],
      reminder: str,
    ) -> Optional[Union[str, List[Tuple[str, bool]]]]: ...



    async def _prepare_top_level_skill_result(
      self,
      terminal_event: Dict[str, Any],
    ) -> Dict[str, Any] | None: ...

    def _ack_delivered_notifications(
      self,
      delivered: Sequence[TaskNotification],
    ) -> int: ...

    def _operator_pause_requested(self) -> bool: ...

    async def _wait_for_background_notification(self) -> bool: ...

    def _workflow_settlement_obstructed(self) -> bool: ...

    def _declared_turn_end_doors(self) -> frozenset[str]: ...

    def _publish_top_level_skill_settlement(
      self,
      error: BaseException | None,
    ) -> bool: ...

    def _release_research_file_activity_after_children(self) -> None: ...

    def _release_selected_content_activity_after_children(self) -> None: ...

    async def _shutdown_background_tasks(
      self,
      was_cancelled: bool,
    ) -> None: ...

    def _shutdown_interrupted_reason(
      self,
    ) -> tuple[str, Dict[str, Any]]: ...

    def _top_level_server_terminal_cause(self) -> str | None: ...

    def _unsettled_workflow_obstruction_count(self) -> int: ...


    def _background_delivery_grace_obligations(
      self,
    ) -> dict[tuple[str, int, str], int]: ...


    async def _append_user_message_event(
      self,
      message: Dict[str, Any],
      *,
      analyst_turn: bool = False,
      origin: UserMessageOrigin = USER_MESSAGE_ORIGIN_CLIENT,
    ) -> LogEntry | None: ...

    async def _emit_attach_event(self) -> None: ...

    async def _emit_top_level_skill_started(self) -> bool: ...

    async def _materialize_parent_message_consumption_audits(
      self,
      *,
      assistant_message_seq: int | None = None,
      expected_messages: list[ParentMessage] | None = None,
    ) -> None: ...

    async def _prepare_top_level_skill_system_prompt(
      self,
      proposed_prompt: Optional[Union[str, List[Tuple[str, bool]]]],
    ) -> Optional[Union[str, List[Tuple[str, bool]]]]: ...

    async def _rebuild_task_registry_from_log(self) -> None: ...

    async def _lookup_task_in_log(self, task_id: str) -> TaskEntry | None: ...

    def _task_correlation_payload(self, entry: TaskEntry) -> Dict[str, Any]: ...

    async def _finalize_admitted_self_task(
      self,
      entry: TaskEntry,
      *,
      run_error: BaseException | None,
      was_cancelled: bool,
      prior_evidence: SubAgentResultEvidence | None,
    ) -> None: ...

    def _write_lease_metadata(self) -> None: ...

    _auth_config: Dict[str, Any]
    _compaction_trigger: int | None
    _containment: ContainmentSettings
    _coordinator: CoordinatorConfig | None
    _dispatcher: AgentRunnerDispatcher
    _pending_workflow_output_attachments: dict[
      str,
      WorkflowOutputAttachment,
    ]
    _portable_compaction_failed_est_at: int | None
    _portable_compaction_floor_warned: bool
    _portable_compaction_last_failed_turn: int | None
    _portable_compaction_last_turn: int | None
    _prepared_top_level_terminal_event: Dict[str, Any] | None
    _sub_agent_semaphore: asyncio.Semaphore | None
    _top_level_skill_result_committed: bool
    _top_level_skill_result_failure: BaseException | None
    _top_level_skill_result_failure_code: str | None

    async def _acknowledge_parent_messages_consumed(
      self,
      parent_messages: list[ParentMessage],
      *,
      consumer_turn: int,
    ) -> None: ...

    async def _append_assistant_message_event(
      self,
      *,
      content_blocks: List[Dict[str, Any]],
      stop_reason: str | None,
      stop_details: Dict[str, Any] | None = None,
      model: str,
      usage: Dict[str, Any],
      parent_messages: list[ParentMessage] | None = None,
      consumer_turn: int | None = None,
      logical_response_id: str | None = None,
      logical_response_segment_ordinal: int | None = None,
      continued_from_assistant_message_seq: int | None = None,
      workflow_output_attachments: (
        list[WorkflowOutputAttachment] | None
      ) = None,
    ) -> LogEntry | None: ...

    def _background_task_reminder_text(self) -> str: ...

    def _build_notification_reminder(self) -> str: ...

    def _build_usage_event(
      self,
      *,
      model: str,
      usage_totals: Dict[str, Any],
    ) -> UsageEvent: ...

    async def _call_on_usage(self, usage_event: UsageEvent) -> None: ...

    def _default_tool_definitions(self) -> List[Dict[str, Any]]: ...

    def _display_for_tool(
      self,
      tool_name: str,
      redacted_input: Dict[str, Any] | None,
    ) -> Dict[str, str] | None: ...

    async def _emit_error_event(self, error: str) -> None: ...

    async def _emit_stub_response(
      self,
      messages: List[Dict[str, Any]],
    ) -> None: ...

    def _effective_excluded_tools(self) -> set[str]: ...

    def _ensure_sub_agent_semaphore(self) -> asyncio.Semaphore: ...

    async def _execute_single_tool(
      self,
      tool_id: str,
      tool_name: str,
      tool_input: Dict[str, Any],
      base_kwargs: Dict[str, Any],
      call_index: int = 0,
    ) -> Tuple[Dict[str, Any], str, List[Dict[str, Any]]]: ...

    def _filter_excluded_tool_definitions(
      self,
      tools: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]: ...

    @staticmethod
    def _make_error_result(
      tool_use_id: str,
      code: str,
      message: str,
      sub_code: str = "",
      data: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]: ...

    def _notification_delivery_set(
      self,
    ) -> Tuple[TaskNotification, ...]: ...

    def _preflight_top_level_skill_run(
      self,
      messages: List[Dict[str, Any]],
      resume_initial_messages: List[Dict[str, Any]] | None,
    ) -> Dict[str, Any] | None: ...

    async def _prepare_credential(self, config: Dict[str, Any]) -> bool: ...

    def _set_client(self, client: object) -> None: ...

    async def _stream_turn(
      self,
      *,
      client: object,
      config: Dict[str, Any],
      model_info: ModelInfo,
      system_prompt: Optional[Union[str, List[Tuple[str, bool]]]],
      current_messages: List[Dict[str, Any]],
      base_kwargs: Dict[str, Any],
      max_tokens: int,
      turn_count: int,
      turn_t0: float,
      turn_t0_mono: float,
      system_chars: int,
      tools_chars: int,
      usage_totals: Dict[str, Any],
      text_transform: Callable[[str], str] | None = None,
      request_reminders: Sequence[str] = (),
    ) -> Tuple[object, StreamTurnResult] | StreamTurnFailure | None: ...

  async def _prepare_run_durable_context(
    self,
    messages: List[Dict[str, Any]],
    system_prompt: Optional[Union[str, List[Tuple[str, bool]]]],
    *,
    resume_initial_messages: List[Dict[str, Any]] | None,
    top_level_user_input: dict[str, Any] | None,
    selected_content_committed: bool,
    runner_id: str,
  ) -> tuple[
    List[Dict[str, Any]],
    Optional[Union[str, List[Tuple[str, bool]]]],
    bool,
  ]:
    self._runner_id = runner_id
    if self._on_runner_id_assigned is not None:
      self._on_runner_id_assigned(runner_id)
    self._last_durable_seq = 0
    self._last_assistant_message_seq = None
    self._durable_attach_emitted = False
    if self._role == "writer":
      await self._acquire_writer_lease_and_recover()
    await self._emit_attach_event()
    if self._role == "writer":
      self._write_lease_metadata()
    if self._role == "sub_agent":
      await self._materialize_parent_message_consumption_audits()
    await self._rebuild_task_registry_from_log()
    if self._admitted_self_task is not None:
      supplied_entry = self._admitted_self_task
      reconstructed = await self._lookup_task_in_log(supplied_entry.task_id)
      if reconstructed is not None:
        entry = self._task_registry.adopt_reconstructed(reconstructed)
        entry.completion_callback = _attach_task_callback(
          entry.completion_callback, supplied_entry.completion_callback,
        )
        entry.park_callback = _attach_task_callback(
          entry.park_callback, supplied_entry.park_callback,
        )
      else:
        # A fresh own job journals the conversation it starts from: the
        # inherited prefix before its registration, the opening user message
        # after it (transcript.ChildRunSegment.initial_context).
        if resume_initial_messages is not None:
          for message in resume_initial_messages[:-1]:
            if message["role"] == "assistant":
              content = message["content"]
              await self._append_durable_event(_build_assistant_message_event(
                content_blocks=(
                  [{"type": "text", "text": content}]
                  if isinstance(content, str) else content
                ),
                stop_reason=message.get("stop_reason"),
                model=message.get("model"),
                provider=message.get("provider"),
                usage={},
              ))
            else:
              await self._append_user_message_event(message)
        entry = self._task_registry._tasks.setdefault(
          supplied_entry.task_id, supplied_entry,
        )
        admitted = cast(AdmittedTask, entry.admitted_task)
        entry.metadata["admitted_task"] = admitted.model_dump(mode="json")
        if entry.parent_result_policy is not None:
          entry.metadata["parent_result_policy"] = (
            entry.parent_result_policy.model_dump(mode="json")
          )
        prepare_background_task_registration(
          entry,
          tool_input={},
          capability_bind_receipt=self._capability_execution.bind.to_json(),
          owner_runner_id=self._runner_id,
          owner_role=self._role,
          sub_agent_id_for_call_index=lambda _index: self._full_session_id,
          parent_turn_id=self._parent_turn_id,
          original_task_id=entry.original_task_id,
        )
        await self._append_durable_event(
          task_registered_event_payload(
            entry,
            correlation_payload=self._task_correlation_payload(entry),
            agent_name=entry.agent_name,
            parent_session_id=self._gateway_session_id,
          )
        )
        entry.registration_persistence_state = "committed"
        entry.registration_persistence_error = None
        if resume_initial_messages is not None:
          tail = resume_initial_messages[-1]
          if tail.get("role") == "assistant":
            # The continuation's tail can be an assistant turn (the parked
            # stage's transcript ends where its ladder was spent); journal
            # it with its own role, never as a fresh user message.
            content = tail.get("content")
            content_blocks: list[dict[str, Any]] = (
              [{"type": "text", "text": content}]
              if isinstance(content, str)
              else [
                block
                for block in (content or [])
                if isinstance(block, dict)
              ]
            )
            await self._append_durable_event(_build_assistant_message_event(
              content_blocks=content_blocks,
              stop_reason=tail.get("stop_reason"),
              model=tail.get("model"),
              provider=tail.get("provider"),
              usage={},
            ))
          else:
            await self._append_user_message_event(tail)
      self._admitted_self_task = entry
    if (
      self._context_builder is not None
      and self._containment.tool_result_aging_after_replies is not None
    ):
      # The history below is rebuilt from the log, so the stubs the earlier
      # turns' receipts registered are reloaded with it.
      self._tool_result_aging_stubs.update(
        await self._context_builder.aging_stubs()
      )
    if resume_initial_messages is not None:
      messages = [dict(message) for message in resume_initial_messages]
      # A parked transcript can end on an assistant turn with no pending
      # tool call. Claude 4.5/5.x reject assistant-prefill, and the cache
      # breakpoint requires a user-final request, so continue with the same
      # durable user nudge a live max_tokens ladder would append.
      if messages and messages[-1].get("role") == "assistant":
        content = messages[-1].get("content")
        has_pending_tool_use = isinstance(content, list) and any(
          isinstance(block, dict)
          and block.get("type") in {"tool_use", "server_tool_use"}
          for block in content
        )
        if not has_pending_tool_use:
          nudge_text = (
            _runner_attr(self, "_MAX_TOKENS_NUDGE", _MAX_TOKENS_NUDGE)
            if messages[-1].get("stop_reason") == "max_tokens"
            else _CONTINUE_NUDGE
          )
          user_turn_message = _runner_attr(
            self, "_user_turn_message", _user_turn_message,
          )
          nudge_message = user_turn_message(nudge_text)
          await self._append_user_message_event(
            nudge_message, origin=USER_MESSAGE_ORIGIN_RUNNER,
          )
          messages.append(nudge_message)
    elif self._context_builder is not None:
      # Autonomous / server-authoritative path: context_builder is the source
      # of truth; the incoming `messages` carries only the new user turn.
      prior_messages = await self._context_builder.build()
      new_user_input = (
        top_level_user_input
        if top_level_user_input is not None
        else last_user_message(messages)
      )
      if new_user_input is not None:
        user_entry = await self._append_user_message_event(
          new_user_input, analyst_turn=True,
        )
        selected_content_committed = user_entry is not None
        if (
          top_level_user_input is not None
          and user_entry is None
        ):
          raise RuntimeError(
            "Top-level skill user_message was not durably "
            "persisted"
          )
      messages = prior_messages + ([new_user_input] if new_user_input is not None else [])
    else:
      # Durable-log path without a replay policy: preserve caller-provided
      # messages without injecting prior durable history.
      new_user_input = (
        top_level_user_input
        if top_level_user_input is not None
        else last_user_message(messages)
      )
      if new_user_input is not None:
        user_entry = await self._append_user_message_event(
          new_user_input, analyst_turn=True,
        )
        selected_content_committed = user_entry is not None
        if (
          top_level_user_input is not None
          and user_entry is None
        ):
          raise RuntimeError(
            "Top-level skill user_message was not durably "
            "persisted"
          )
      messages = [dict(message) for message in messages]
    if top_level_user_input is not None:
      await self._emit_top_level_skill_started()
      system_prompt = (
        await self._prepare_top_level_skill_system_prompt(
          system_prompt
        )
      )
    return messages, system_prompt, selected_content_committed


  def _prepare_delivery_epoch_turn(
    self,
    *,
    active_delivery_obligation: tuple[str, int, str] | None,
    delivery_epoch_forced_final: bool,
    delivery_grace_credit_limit: int | None,
    delivery_grace_credits: dict[tuple[str, int, str], int],
    delivery_grace_credits_granted: int,
    delivery_turn_compelled: bool,
    model_visible_synthesis_credits_granted: int,
    model_visible_tool_result_generation: int,
    pending_model_visible_tool_result_ids: set[str],
  ) -> tuple[
    int,
    int,
    int,
    bool,
    bool,
    dict[tuple[str, int, str], int],
    tuple[str, int, str] | None,
  ]:
    if delivery_grace_credit_limit is None:
      delivery_grace_credit_limit = (
        self._background_delivery_grace_credit_limit()
      )
    pending_acknowledgements = getattr(
      self,
      "_pending_background_result_acks",
      {},
    )
    if isinstance(pending_acknowledgements, dict):
      for tool_use_id, acknowledgement in list(
        pending_acknowledgements.items()
      ):
        if (
          not isinstance(acknowledgement, tuple)
          or len(acknowledgement) != 2
          or not isinstance(acknowledgement[0], str)
          or not isinstance(acknowledgement[1], int)
          or isinstance(acknowledgement[1], bool)
        ):
          continue
        task_id, notification_generation = acknowledgement
        if acknowledgement in self._background_ack_recovery_pairs:
          phase = "recovery_acknowledgement"
        else:
          phase = "acknowledgement"
        acknowledgement_obligation = (
          task_id,
          notification_generation,
          phase,
        )
        if (
          phase == "acknowledgement"
          and acknowledgement_obligation
          in delivery_grace_credits
          and delivery_grace_credits[
            acknowledgement_obligation
          ] <= 0
        ):
          self._background_ack_recovery_pairs.add(
            acknowledgement
          )
          for duplicate_id, duplicate in list(
            pending_acknowledgements.items()
          ):
            if duplicate == acknowledgement:
              pending_acknowledgements.pop(
                duplicate_id,
                None,
              )
    obligations = self._background_delivery_grace_obligations()
    if (
      (
        pending_model_visible_tool_result_ids
        # B-3: in the forced-final epoch the synthesis obligation is minted
        # unconditionally — this is the completion reserve that elicits a
        # terminal narrative the forced-final result settles on. Still
        # credit-capped below by the one synthesis credit and by
        # delivery_grace_credit_limit.
        or delivery_epoch_forced_final
      )
      and not obligations
    ):
      obligations[
        (
          "model_visible_tool_results",
          model_visible_tool_result_generation,
          "synthesis",
        )
      ] = 1
    for obligation, requested_credits in obligations.items():
      if obligation in delivery_grace_credits:
        continue
      available_credits = max(
        0,
        delivery_grace_credit_limit
        - delivery_grace_credits_granted,
      )
      if obligation[2] == "synthesis":
        available_credits = min(
          available_credits,
          max(
            0,
            1 - model_visible_synthesis_credits_granted,
          ),
        )
      granted_credits = min(
        max(0, int(requested_credits)),
        available_credits,
      )
      delivery_grace_credits[obligation] = granted_credits
      delivery_grace_credits_granted += granted_credits
      if obligation[2] == "synthesis":
        model_visible_synthesis_credits_granted += (
          granted_credits
        )
    # Credits count the turns that *cannot* settle a delivery: the
    # compelled ones, where the loop re-invokes the provider itself
    # (a continuation the model never completed, or a delivery nudge
    # after it tried to stop). A completed turn acks what was rendered
    # to it, so it makes progress on its own and is not charged --
    # otherwise a parent that legitimately keeps working between
    # deliveries, which is exactly what a staged fan-out does, spends a
    # budget sized for draining a queue and dies mid-flight. The frozen
    # forced-final epoch stays metered unconditionally: there the run was
    # told to finish and every turn is a delivery turn.
    metered_delivery_turn = (
      delivery_epoch_forced_final or delivery_turn_compelled
    )
    delivery_turn_compelled = False
    if metered_delivery_turn:
      active_delivery_obligation = next(
        (
          obligation
          for obligation in obligations
          if delivery_grace_credits.get(obligation, 0) > 0
        ),
        None,
      )
    return (
      delivery_grace_credit_limit,
      delivery_grace_credits_granted,
      model_visible_synthesis_credits_granted,
      delivery_turn_compelled,
      metered_delivery_turn,
      obligations,
      active_delivery_obligation,
    )

  @property
  def _forced_final_reminder_text(self) -> str:
    """What the forced-final turn tells the model was exhausted: the dollar
    spend ceiling once its final has been issued, else the turn budget."""
    ceiling = getattr(self, "_spend_ceiling_usd", None)
    if ceiling is not None and getattr(self, "_spend_ceiling_final_issued", False):
      return spend_ceiling_synthesis_reminder(
        float(getattr(self, "_spend_ceiling_spent_usd", 0.0)), float(ceiling),
      )
    return MAX_TURNS_SYNTHESIS_REMINDER

  async def _observe_provider_request_boundary(
    self,
    ladder: SoftBudgetLadder,
    *,
    turn_count: int,
    continuing_segment: bool,
    build_soft_budget_steer_event: Callable[[str, float, float], Dict[str, Any]],
    build_soft_budget_final_event: Callable[[str, float, float], Dict[str, Any]],
    logger: logging.Logger,
  ) -> SoftBudgetAction | None:
    """Provider-request boundary: reserved spend, then the soft ladder.

    A metered job whose ledger has reached reserved_spend_microusd ends
    here, before the next provider request, in the interrupted shape the
    soft-budget abort uses. rulings-index WA-ACCOUNT-BUDGET.
    """
    commercial_budget = self._commercial_budget_stop_fields()
    if commercial_budget is not None:
      self._request_boundary_stop_reason = "commercial_budget_reached"
      await self._emit_interrupted_event(
        "commercial_budget_reached",
        extra_fields=commercial_budget,
      )
      return SoftBudgetAction(
        kind="turns",
        stage="abort",
        observed=float(commercial_budget["spent_microusd"]),
        threshold=float(commercial_budget["reserved_spend_microusd"]),
      )
    spend_ceiling = getattr(self, "_spend_ceiling_usd", None)
    if spend_ceiling is not None and spend_ceiling > 0.0:
      spent_usd = float(getattr(self, "_spend_ceiling_spent_usd", 0.0))
      if spent_usd >= spend_ceiling:
        if not bool(getattr(self, "_spend_ceiling_final_issued", False)):
          self._spend_ceiling_final_issued = True
          self._append({
            "type": "budget_exceeded",
            "total_cost": round(spent_usd, 6),
            "budget": float(spend_ceiling),
          })
          self._append(build_soft_budget_final_event("spend_usd", spent_usd, float(spend_ceiling)))
          return SoftBudgetAction(
            kind="spend_usd",
            stage="final",
            observed=spent_usd,
            threshold=float(spend_ceiling),
          )
        self._request_boundary_stop_reason = "budget_exceeded"
        await self._emit_interrupted_event(
          "budget_exceeded",
          extra_fields={
            "total_cost": round(spent_usd, 6),
            "budget": float(spend_ceiling),
          },
        )
        return SoftBudgetAction(
          kind="spend_usd",
          stage="abort",
          observed=spent_usd,
          threshold=float(spend_ceiling),
        )
    action = await self._observe_soft_budget(
      ladder,
      turn_count=turn_count,
      continuing_segment=continuing_segment,
      build_soft_budget_steer_event=build_soft_budget_steer_event,
      build_soft_budget_final_event=build_soft_budget_final_event,
      logger=logger,
    )
    if action is not None and action.stage == "abort":
      self._request_boundary_stop_reason = "soft_budget_abort"
    return action

  def _commercial_budget_stop_fields(self) -> dict[str, int] | None:
    """Metered reserved spend already reached, else None.

    The ledger lives on the work-start context the usage producer holds.
    Children share that producer, so they share the ledger. A byok ticket
    has no reservation and never stops. rulings-index WA-ACCOUNT-BUDGET.
    """
    return commercial_budget_stop_fields(
      getattr(self, "_commercial_usage_producer", None)
    )

  async def _observe_soft_budget(
    self,
    ladder: SoftBudgetLadder,
    *,
    turn_count: int,
    continuing_segment: bool = False,
    build_soft_budget_steer_event: Callable[[str, float, float], Dict[str, Any]],
    build_soft_budget_final_event: Callable[[str, float, float], Dict[str, Any]],
    logger: logging.Logger,
  ) -> SoftBudgetAction | None:
    """Observe the run's one soft-budget ladder and record what fired.

    Steer and final append their events; the abort stages the
    ``interrupted`` event with the counters. The caller turns the stage into
    loop control (steer notice, forced-final epoch, break).
    """
    action = ladder.observe(
      turn_count=turn_count,
      continuing_segment=continuing_segment,
    )
    if action is None:
      return None
    if action.stage == "abort":
      logger.warning(
        "[%s] Soft budget abort | kind=%s observed=%s threshold=%s grace_turns=%d",
        self._sid,
        action.kind,
        action.observed,
        action.threshold,
        ladder.grace_turns,
      )
      await self._emit_interrupted_event(
        "soft_budget_abort",
        extra_fields={
          "kind": action.kind,
          "observed": action.observed,
          "threshold": action.threshold,
          "grace_turns": ladder.grace_turns,
        },
      )
      return action
    build = (
      build_soft_budget_final_event
      if action.stage == "final"
      else build_soft_budget_steer_event
    )
    self._append(build(action.kind, action.observed, action.threshold))
    return action

  async def _prepare_terminal_run(
    self,
    *,
    terminal_assistant_turn_message: Callable[[], Dict[str, Any]],
    build_chat_done_log_data: _BuildChatDoneLogData,
    build_stream_complete_event: _BuildStreamCompleteEvent,
    todo_measurements: dict[str, int] | None,
    chat_t0: float,
    client: object,
    current_messages: list[dict[str, Any]],
    emit_terminal_failure: Callable[[str, str], Awaitable[None]],
    initial_estimate: TokenEstimateSnapshot,
    logger: logging.Logger,
    terminal_interruption_reason: str | None,
    terminal_success_reason: str | None,
    time_module: types.ModuleType,
    tools_used: list[str],
    turn_count: int,
    estimated_cost: float,
    usage_cache_status: Callable[[Dict[str, int]], str],
    usage_totals: Dict[str, Any],
  ) -> None:
    terminal_snapshot_before: tuple[Any, ...] | None = None
    staged_terminal_events: list[dict[str, Any]] = []
    if terminal_success_reason is not None:
      (
        terminal_blockers,
        terminal_snapshot_before,
      ) = _background_success_snapshot(self)
      if terminal_blockers:
        await emit_terminal_failure(
          "background_delivery_incomplete",
          "background_delivery_incomplete: successful completion was "
          "refused while background work or result delivery remained "
          f"unsettled ({', '.join(terminal_blockers)}).",
        )
        return

    total_elapsed = time_module.time() - chat_t0
    cache_status = usage_cache_status(usage_totals)
    completion_event = build_stream_complete_event(
      usage_totals=usage_totals,
      estimated_cost=estimated_cost,
      est_system_tokens=initial_estimate.est_system_tokens,
      est_tools_tokens=initial_estimate.est_tools_tokens,
      todo_measurements=todo_measurements,
    )
    terminal_event = completion_event
    if terminal_interruption_reason is not None:
      terminal_event["terminal_disposition"] = "interrupted"
      terminal_event["reason"] = terminal_interruption_reason
    if terminal_success_reason is not None:
      # Success hooks may derive durable receipts from the proposed terminal
      # event. Stage those receipts until the post-hook settlement snapshot
      # proves that the proposal is still current.
      self._terminal_success_staged_events = staged_terminal_events
    terminal_hook_error: Exception | None = None
    try:
      await self._call_on_before_stream_complete(terminal_event)
      if terminal_success_reason is not None:
        await self._prepare_top_level_skill_result(terminal_event)
    except Exception as exc:
      terminal_hook_error = exc
    finally:
      if terminal_success_reason is not None:
        self._terminal_success_staged_events = None

    # Generic bookkeeping hooks cannot veto execution. The lifecycle owner
    # separately resolves the named-skill policy's prepared result and terminal.
    if terminal_hook_error is not None:
      log.warning(
        "terminal settlement hook failed (%s: %s) — proceeding with the "
        "run's real result; bookkeeping never vetoes completed work",
        type(terminal_hook_error).__name__,
        terminal_hook_error,
      )

    if terminal_success_reason is not None:
      # Require a stable, quiescent terminal proposal: a generation published
      # and drained during the hook is still a change. The lifecycle owner
      # commits this proposal before publishing its receipts and terminal.
      (
        terminal_blockers,
        terminal_snapshot_after,
      ) = _background_success_snapshot(self)
      if (
        terminal_blockers
        or terminal_snapshot_after != terminal_snapshot_before
      ):
        staged_terminal_events.clear()
        changed_suffix = (
          "state changed"
          if terminal_snapshot_after != terminal_snapshot_before
          else "state remained unsettled"
        )
        await emit_terminal_failure(
          "background_delivery_incomplete",
          "background_delivery_incomplete: successful completion was "
          "refused because background work or result delivery "
          f"{changed_suffix} at the terminal boundary"
          + (
            f" ({', '.join(terminal_blockers)})."
            if terminal_blockers
            else "."
          ),
        )
        return

      self._post_turn_fork_handoff = None
      if (
        getattr(
          self,
          "_last_request_message_marker_position",
          None,
        )
        is not None
      ):
        if not fork_credential_identity_available(self):
          if not getattr(
            self,
            "_post_turn_fork_identity_unavailable_logged",
            False,
          ):
            logger.info(
              "[%s] Post-turn fork capture unavailable: no visible "
              "credential identity (session_id=%s)",
              self._sid,
              self._full_session_id,
            )
            self._post_turn_fork_identity_unavailable_logged = True
        else:
          try:
            self._post_turn_fork_handoff = build_post_turn_handoff(
              self,
              current_messages,
              terminal_assistant_turn_message(),
            )
          except Exception:
            logger.warning(
              "[%s] Post-turn fork capture failed | failure=true",
              self._sid,
            )
      else:
        logger.info(
          "[%s] Post-turn fork capture unavailable: the last request "
          "has no message prefix boundary",
          self._sid,
        )

    if len(staged_terminal_events) > 1:
      staged_terminal_events.clear()
      await emit_terminal_failure(
        "terminal_receipt_cardinality_invalid",
        "terminal_receipt_cardinality_invalid: terminal settlement "
        "produced more than one staged success receipt.",
      )
      return
    if any(
      event.get("type") in {
        "skill_run_started",
        "skill_result_captured",
      }
      for event in staged_terminal_events
    ):
      staged_terminal_events.clear()
      await emit_terminal_failure(
        "terminal_receipt_ownership_invalid",
        "terminal_receipt_ownership_invalid: a generic terminal "
        "hook attempted to emit an AgentRunner-owned skill "
        "lifecycle marker.",
      )
      return
    self._terminal_closure_receipts = staged_terminal_events
    self._terminal_closure_event = terminal_event

    if terminal_success_reason is not None:
      logger.info(
        "[%s] Chat done | %.1fs total | %d turns | tools=%s | tokens in=%d out=%d | cache=%s | cost=$%.4f",
        self._sid,
        total_elapsed,
        turn_count,
        tools_used or "none",
        usage_totals["input_tokens"],
        usage_totals["output_tokens"],
        cache_status,
        estimated_cost,
        extra={
          "data": build_chat_done_log_data(
            session_id=self._sid,
            elapsed_s=total_elapsed,
            turns=turn_count,
            tools=tools_used,
            usage_totals=usage_totals,
            cost=estimated_cost,
          )
        },
      )
    else:
      logger.info(
        "[%s] Chat interrupted | %.1fs total | %d turns | reason=%s",
        self._sid,
        total_elapsed,
        turn_count,
        terminal_interruption_reason,
      )

    try:
      await self._close_client(client, timeout=5.0)
    except Exception as exc:
      logger.warning(
        "[%s] client close after completed stream failed (non-fatal): %s",
        self._sid,
        exc,
      )
      await self._emit_run_error_event(exc, phase="client_close_after_stream_complete")

  async def _consume_parent_messages(
    self,
    *,
    current_messages: list[dict[str, Any]],
    format_parent_messages: Callable[[list[ParentMessage]], str],
    is_child_logical_response: bool,
    max_tokens_continuation_pending: bool,
    max_tokens_continuations: int,
    pending_parent_message_acks: dict[tuple[str, int], ParentMessage],
    queue_empty: type[BaseException],
    reset_logical_response_lineage: Callable[[], None],
    user_turn_message: Callable[..., Dict[str, Any]],
    continued_answer_text: str = "",
  ) -> tuple[bool, int, str]:
    parent_messages: list[ParentMessage] = []
    if self._message_inbox is not None:
      while not self._message_inbox.empty():
        try:
          parent_messages.append(
            self._message_inbox.get_nowait()
          )
        except queue_empty:
          break
    if parent_messages:
      # Guidance changed the task: the next reply is a new answer, not the
      # continuation of a max_tokens-cut one.
      continued_answer_text = ""
      if (
        is_child_logical_response
        and max_tokens_continuation_pending
      ):
        # Parent/operator guidance changes the task semantics. The next
        # provider response is not a continuation of the pre-update
        # partial, even though that partial ended at max_tokens.
        reset_logical_response_lineage()
        max_tokens_continuation_pending = False
        max_tokens_continuations = 0
      operator_msgs = [
        message for message in parent_messages
        if getattr(message, "origin", None) == "operator_inbox"
      ]
      non_operator_msgs = [
        message for message in parent_messages
        if getattr(message, "origin", None) != "operator_inbox"
      ]
      if non_operator_msgs:
        current_messages.append(
          user_turn_message(format_parent_messages(non_operator_msgs), origin="runner")
        )
      if operator_msgs:
        operator_formatted = format_parent_messages(operator_msgs)
        current_messages.append(
          user_turn_message(operator_formatted, origin="client")
        )
      else:
        operator_formatted = ""
      pending_parent_message_acks.update({
        (message.task_id, message.sent_seq): message
        for message in parent_messages
        if (
          message.task_id is not None
          and message.sent_seq is not None
        )
      })
      if operator_msgs:
        steer_event = _runner_attr(
          self, "_build_user_message_event", _build_user_message_event
        )(
          content=operator_formatted,
          client_kind="operator",
          received_at=_runner_attr(self, "time", time).time(),
          selected_content=(),
          operator_messages=[
            {"message_id": m.message_id, "sent_at": m.sent_at}
            for m in operator_msgs
          ],
        )
        self._append(steer_event)
        await self._append_durable_event(steer_event)
    return max_tokens_continuation_pending, max_tokens_continuations, continued_answer_text

  def _log_turn_context_estimate(
    self,
    *,
    base_kwargs: Dict[str, Any],
    build_context_warning_log_data: _BuildContextWarningLogData,
    build_token_estimate_log_data: _BuildTokenEstimateLogData,
    context_limit: int,
    context_warning_pct: int,
    current_messages: list[dict[str, Any]],
    initial_estimate: TokenEstimateSnapshot,
    logger: logging.Logger,
    system_text: str,
    token_estimate_snapshot: _TokenEstimateSnapshot,
    turn_count: int,
  ) -> TokenEstimateSnapshot:
    estimate_snapshot = initial_estimate
    if turn_count > 1:
      current_tools = base_kwargs.get("tools") or []
      turn_estimate = token_estimate_snapshot(
        system_text=system_text,
        messages=current_messages,
        tools=current_tools,
      )
      estimate_snapshot = turn_estimate
      if turn_estimate.est_total_tokens > context_limit * context_warning_pct / 100:
        logger.warning(
          "[%s] Context usage high | est=%d tokens (%.0f%% of %dk limit)",
          self._sid,
          turn_estimate.est_total_tokens,
          turn_estimate.est_total_tokens / context_limit * 100,
          context_limit // 1000,
          extra={
            "data": build_context_warning_log_data(
              session_id=self._sid,
              turn=turn_count,
              est_tokens=turn_estimate.est_total_tokens,
              context_limit=context_limit,
            )
          },
        )
      logger.info(
        "[%s] Turn %d pre-request | est=%d tokens",
        self._sid,
        turn_count,
        turn_estimate.est_total_tokens,
        extra={
          "data": build_token_estimate_log_data(
            session_id=self._sid,
            turn=turn_count,
            est_system_tokens=turn_estimate.est_system_tokens,
            est_messages_tokens=turn_estimate.est_messages_tokens,
            est_tools_tokens=turn_estimate.est_tools_tokens,
            est_total_tokens=turn_estimate.est_total_tokens,
            message_count=turn_estimate.message_count,
            tool_count=turn_estimate.tool_count,
          )
        },
      )
    return estimate_snapshot

  async def _close_and_snapshot_usage(
    self,
    *,
    time_module: types.ModuleType,
    drain_state: Any,
  ) -> SessionUsageSummary:
    """Close the run's aggregator; return its own billing row.

    The session's own billing row counts this run alone; the recap and the
    commercial reconciliation read the whole dispatch tree's total, kept on
    `_session_usage_summary`.
    """
    await self._aggregator.close()
    snapshot_kwargs: dict[str, Any] = {
      "ended_at": time_module.time(),
      "drain_complete": drain_state.drain_complete,
      "in_flight_task_count": drain_state.in_flight_task_count,
      "context_surfaces": self._context_surface_records(),
      "stream_started_at": self._stream_started_at,
      "first_text_at": self._first_text_at,
    }
    self._session_usage_summary = await self._aggregator.fleet_snapshot(
      **snapshot_kwargs,
    )
    return await self._aggregator.snapshot(**snapshot_kwargs)

  async def _close_snapshot_and_emit_usage(
    self,
    *,
    time_module: types.ModuleType,
    drain_state: Any,
    logger: logging.Logger,
  ) -> None:
    """Close the run's aggregator and deliver its row to `on_session_summary`.

    Neither step is allowed to fail the run: a failed snapshot still marks the
    summary emitted, with no row to deliver.
    """
    row_summary: SessionUsageSummary | None = None
    try:
      row_summary = await self._close_and_snapshot_usage(
        time_module=time_module, drain_state=drain_state,
      )
    except Exception as exc:
      logger.error(
        "[%s] session summary snapshot failed (non-fatal) | exception_type=%s",
        self._sid,
        type(exc).__name__,
      )
    try:
      await self._emit_session_summary(row_summary)
    except Exception as exc:
      logger.error(
        "[%s] session summary emission failed (non-fatal) | exception_type=%s",
        self._sid,
        type(exc).__name__,
      )

  async def _emit_session_summary(
    self, row_summary: SessionUsageSummary | None,
  ) -> None:
    self._summary_emitted = True
    if row_summary is not None:
      await self._call_on_session_summary(
        row_summary,
        reconciled=self._session_usage_summary,
      )

  async def _finalize_run(
    self,
    *,
    clean_detach_reason: str,
    learning_real_final_response: bool,
    learning_receipt_delivery: LearningReceiptDelivery | None,
    learning_tool_calling_iters: int,
    logger: logging.Logger,
    run_error: BaseException | None,
    session_drain_state: _SessionDrainState,
    task_state_cls: type[TaskState],
    terminal_success_reason: str | None,
    time_module: types.ModuleType,
    was_cancelled: bool,
  ) -> None:
    finalizer_errors: list[BaseException] = []
    settlement_succeeded = False
    if (
      isinstance(run_error, asyncio.CancelledError)
      and not run_error.args
      and getattr(self, "_disconnected", False)
    ):
      # A stopped run's cancellation is the caller's stop, whatever raised it.
      # The stop sets the tool abort event before it cancels this task, so a
      # tool call in flight (an MCP call, a local handler) or a model stream
      # ends first with the bare `CancelledError()` of its abort, and the
      # task's own cancel, which names the cause, lands later or never. The
      # run's own stop boundaries already name it `caller_aborted`.
      run_error = asyncio.CancelledError("caller_aborted").with_traceback(
        run_error.__traceback__
      )
    try:
      from .skill_context import clear_current_skill

      clear_current_skill()
    except Exception:
      pass
    running_entries = self._task_registry.list_tasks(state=task_state_cls.RUNNING)
    drain_state = session_drain_state(
      running_entries,
      # Children survive the parent turn; session teardown owns the kill, so
      # turn end has no shutdown that could fail.
      shutdown_failed=False,
      unsettled_workflow_obstructions=(
        self._unsettled_workflow_obstruction_count()
      ),
    )
    if self._parent_aggregator is None:
      # Close the aggregator and deliver the row to `on_session_summary` (the
      # cost record) before the closure settlement: a runner task that is
      # cancelled, timed out or shut down mid-settlement never reaches a clean
      # detach, and its row must still be written exactly once. The task is
      # shielded so that cancelling this waiter does not abandon the write.
      usage_task = asyncio.create_task(
        self._close_snapshot_and_emit_usage(
          time_module=time_module,
          drain_state=drain_state,
          logger=logger,
        )
      )
      try:
        await asyncio.shield(usage_task)
      except asyncio.CancelledError as exc:
        finalizer_errors.append(exc)
        try:
          await drain_owned_lifecycle_task(usage_task)
        except asyncio.CancelledError:
          pass
        except Exception as drain_exc:
          logger.error(
            "[%s] session summary emission failed (non-fatal) | exception_type=%s",
            self._sid,
            type(drain_exc).__name__,
          )
    else:
      self._summary_emitted = True
    try:
      flush_learning_fork_events(self)
      settlement_succeeded = await self._settle_run_closure(
        clean_detach_reason=clean_detach_reason,
        run_error=run_error or (finalizer_errors[0] if finalizer_errors else None),
      )
    except asyncio.CancelledError as exc:
      was_cancelled = True
      if not isinstance(run_error, asyncio.CancelledError):
        run_error = exc
      if exc.__cause__ is not None:
        finalizer_errors.append(exc.__cause__)
    except BaseException as exc:
      finalizer_errors.append(exc)
    finally:
      self._run_closure_deferred = False
    self_task = self._admitted_self_task
    # Only a durably registered own job has a journal entry to settle.
    if (
      self_task is not None
      and self_task.registration_persistence_state == "committed"
    ):
      try:
        await self._finalize_admitted_self_task(
          self_task,
          run_error=run_error or (finalizer_errors[0] if finalizer_errors else None),
          was_cancelled=was_cancelled,
          prior_evidence=self._admitted_self_prior_evidence,
        )
      except BaseException as exc:
        finalizer_errors.append(exc)
    try:
      await self._await_write_lease_handoff()
    except BaseException as exc:
      finalizer_errors.append(exc)
    try:
      await self.force_close()
    except BaseException as exc:
      finalizer_errors.append(exc)
    try:
      self._release_research_file_activity_after_children()
    except BaseException as exc:
      finalizer_errors.append(exc)
    try:
      self._release_selected_content_activity_after_children()
    except BaseException as exc:
      finalizer_errors.append(exc)
    self._background_delivery_grace_active = False
    self._background_ack_recovery_pairs.clear()
    cancellation = next(
      (exc for exc in (run_error, *finalizer_errors) if isinstance(exc, asyncio.CancelledError)),
      None,
    )
    task = asyncio.current_task()
    if cancellation is None and task is not None and task.cancelling():
      cancellation = asyncio.CancelledError()
    if cancellation is not None and not isinstance(run_error, asyncio.CancelledError):
      run_error = cancellation
    if self._top_level_skill_lifecycle is not None:
      settlement_error = (
        finalizer_errors[0]
        if finalizer_errors
        else (
          run_error
          if not self._top_level_skill_started_committed
          else None
        )
      )
      try:
        self._publish_top_level_skill_settlement(
          settlement_error
        )
      except BaseException as exc:
        finalizer_errors.append(exc)
    learning_turn_success = (
      settlement_succeeded
      and run_error is None
      and not was_cancelled
      and not finalizer_errors
      and terminal_success_reason is not None
    )
    settle_learning_receipts(
      self,
      learning_receipt_delivery,
      success=learning_turn_success,
    )
    if learning_turn_success:
      submit_learning_fork_after_turn(
        self,
        handoff=getattr(self, "_post_turn_fork_handoff", None),
        tool_calling_iters=learning_tool_calling_iters,
        foreground_memory_write=successful_memory_write_from_events(
          getattr(self._log, "entries", ()),
          fork=False,
        ),
        completed=True,
        real_final_response=learning_real_final_response,
        errored=False,
        aborted=False,
        cancelled=False,
      )
    if run_error is not None:
      if finalizer_errors:
        for finalizer_error in finalizer_errors:
          cleanup_detail = attach_cleanup_failure(
            run_error,
            finalizer_error,
          )
          try:
            self._append({
              "type": "run_error",
              "phase": "run_finalizer",
              "error_type": type(finalizer_error).__name__,
              "error": cleanup_detail,
              "message": cleanup_detail,
            })
          except Exception:
            pass
        raise run_error from finalizer_errors[0]
      raise run_error
    if finalizer_errors:
      primary_finalizer_error = finalizer_errors[0]
      for finalizer_error in finalizer_errors[1:]:
        attach_cleanup_failure(
          primary_finalizer_error,
          finalizer_error,
        )
      raise primary_finalizer_error

  async def _record_provider_request_context(
    self,
    *,
    build_runtime_guard_event: _BuildRuntimeGuardEvent,
    delivered_notifications: list[TaskNotification],
    delivered_notifications_recorded: bool,
    delivery_request_nudge_message: dict[str, Any] | None,
    delivery_request_nudge_recorded: bool,
    logger: logging.Logger,
    pending_notifications_at_render: int,
    rendered_notification_chars: int,
    request_reminders: Sequence[tuple[str, str]],
    turn_count: int,
    turn_system_prompt: Optional[Union[str, List[Tuple[str, bool]]]],
  ) -> tuple[bool, bool]:
    if self._context_capture is not None:
      surfaces = self._context_surface_records()
      try:
        system_prompt_hash = await asyncio.to_thread(
          self._context_capture.persist,
          surfaces=surfaces,
          rendered_system_prompt=turn_system_prompt,
        )
        digest = canonical_manifest_digest(
          surfaces,
          system_prompt_hash,
        )
        if digest != self._last_context_manifest_digest:
          manifest_event = build_context_manifest_event(
            surfaces=surfaces,
            system_prompt_hash=system_prompt_hash,
            session_id=self._full_session_id,
            request_id=self._request_id,
            turn=turn_count,
          )
          await self._append_durable_event(manifest_event)
          self._append(manifest_event)
          self._last_context_manifest_digest = digest
      except Exception as exc:
        logger.warning(
          "[%s] context capture failed; manifest suppressed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )
    if delivered_notifications and not delivered_notifications_recorded:
      # Durable render record (CUR-E2E-08 observability): which
      # request boundary showed each queued notification to the
      # model. Identifiers only — the notification's summary/payload
      # is untrusted child content and stays out of unsanitized
      # event fields. Durable-only, like context_manifest: never on
      # the client wire, ignored by every fold. Sits at request
      # preparation so the record means "carried by an issued request";
      # a request the provider failed to process can still leave a
      # record whose notifications were never acked, so forensics
      # dedupe by (task_id, notification_generation). Observability
      # never vetoes work: append failures are logged and suppressed.
      delivered_notifications_recorded = True
      try:
        await self._append_durable_event({
          "type": "background_notifications_rendered",
          "turn": turn_count,
          "request_id": self._request_id,
          "pending_count": pending_notifications_at_render,
          "rendered_chars": rendered_notification_chars,
          "notifications": [
            {
              "task_id": str(getattr(notification, "task_id", "")),
              "notification_generation": getattr(
                notification, "notification_generation", None
              ),
              "event": str(getattr(notification, "event", "")),
            }
            for notification in delivered_notifications
          ],
        })
      except Exception as exc:
        logger.warning(
          "[%s] notification render record suppressed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )
    if (
      delivery_request_nudge_message is not None
      and not delivery_request_nudge_recorded
    ):
      # The matching durable record for the request-scoped delivery
      # nudge — emitted here, at request preparation, so it attests a
      # nudge an issued request actually carried.
      delivery_request_nudge_recorded = True
      try:
        await self._append_durable_event(
          build_runtime_guard_event(
            guard="omitted_background_result_nudge",
            message=str(
              (delivery_request_nudge_message.get("content") or "")
            ),
          )
        )
      except Exception as exc:
        logger.warning(
          "[%s] delivery nudge record suppressed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )
    # Each tail reminder is recorded when it appears or changes: a reminder
    # absent from a request is forgotten, so its return is recorded again.
    carried: dict[str, object] = {}
    for guard, text in request_reminders:
      if not text:
        continue
      try:
        # The background-task status restates elapsed seconds and tool counts
        # on every request; what it reports is which tasks are running.
        carried[guard] = (
          tuple(sorted(
            str(entry.task_id)
            for entry in self._task_registry.list_tasks(
              state=TaskState.RUNNING
            )
          ))
          if guard == "request_reminder_background_tasks"
          else text
        )
        if self._request_reminders_carried.get(guard) == carried[guard]:
          continue
        await self._append_durable_event({
          **build_runtime_guard_event(guard=guard, message=text),
          "turn": turn_count,
        })
      except Exception as exc:
        logger.warning(
          "[%s] %s record suppressed | exception_type=%s",
          self._sid,
          guard,
          type(exc).__name__,
        )
    self._request_reminders_carried = carried
    return delivered_notifications_recorded, delivery_request_nudge_recorded

  def _child_trust_reminder(self, base_kwargs: Dict[str, Any]) -> str:
    # The child-result trust policy rides the system prompt only where child
    # results can arrive: run_agent is advertised to this run, or a child
    # notification is already queued (background tasks and forks enqueue
    # without the run_agent tool).
    child_results_possible = (
      self._notification_queue.pending_count > 0
      or any(
        tool.get("name") == "run_agent"
        for tool in base_kwargs.get("tools") or []
      )
    )
    return _build_child_trust_policy() if child_results_possible else ""

  def _append_tool_calls_planned(self, turn: Any, turn_count: int) -> None:
    if turn.tool_uses:
      self._append(_build_tool_calls_planned_event(
        turn=turn_count,
        calls=_planned_tool_calls(
          self._dispatcher,
          turn.tool_uses,
          self._display_for_tool,
        ),
      ))

  def _record_context_composition(
    self,
    turn: Any,
    turn_count: int,
    turn_system_prompt: Any,
    request_reminders: Sequence[str],
    base_kwargs: Dict[str, Any],
    system_chars: int,
  ) -> None:
    """One ``context_composition`` event per provider request
    (``session_recap.CONTEXT_COMPOSITION_FIELDS``): what the request carried,
    per disclosure layer. Counters, not names; the names are already in the
    log's tool events. Sizes fold as the run's peak; the invoked counts are
    cumulative so the peak is the total. ``reminders`` is the system prompt's
    growth past the base prompt (the child-result trust policy) plus the
    request-tail reminder text. A measurement, never a gate."""
    self._context_tools_invoked += len(turn.tool_uses)
    self._context_skills_invoked += sum(
      1 for _tid, tool_name, _input in turn.tool_uses
      if tool_name == "invoke_skill"
    )
    try:
      system_total = len(_system_prompt_estimate_text(turn_system_prompt))
      self._append(build_context_composition_event(
        turn=turn_count,
        group_chars=self._context_group_chars,
        system_total=system_total,
        reminders=max(0, system_total - system_chars) + sum(
          len(reminder) for reminder in request_reminders
        ),
        tools_advertised=len(base_kwargs.get("tools") or []),
        tools_invoked=self._context_tools_invoked,
        skills_invoked=self._context_skills_invoked,
      ))
    except Exception as exc:
      log.warning(
        "[%s] context composition suppressed | exception_type=%s",
        self._sid,
        type(exc).__name__,
      )

  async def _prepare_provider_request(
    self,
    *,
    active_delivery_obligation: tuple[str, int, str] | None,
    base_kwargs: Dict[str, Any],
    build_context_pressure_reminder: _BuildContextPressureReminder,
    build_runtime_guard_event: _BuildRuntimeGuardEvent,
    context_limit: int,
    context_pressure_reminder_decision: _ContextPressureReminderDecision,
    current_messages: list[dict[str, Any]],
    delivered_notifications: list[TaskNotification],
    delivered_notifications_recorded: bool,
    delivery_request_nudge_message: dict[str, Any] | None,
    delivery_request_nudge_recorded: bool,
    wrap_up_reminder_text: str | None,
    logger: logging.Logger,
    max_tokens: int,
    last_ordinary_turn: int | None,
    pending_notifications_at_render: int,
    system_prompt: Optional[Union[str, List[Tuple[str, bool]]]],
    system_prompt_estimate_text: Callable[[Any], str],
    token_estimate_snapshot: _TokenEstimateSnapshot,
    turn_count: int,
    turn_reminder: TurnReminderState,
    user_turn_message: Callable[..., Dict[str, Any]],
  ) -> tuple[
    int | None,
    str | None,
    dict[str, Any] | None,
    Optional[Union[str, List[Tuple[str, bool]]]],
    tuple[str, ...],
    bool,
    bool,
    int,
  ]:
    if bool(getattr(self, "_fork_mode", False)):
      # Fork suffix size is a measurement (``fork_measurements``), never a
      # stop: the fork runs to its own final message.
      self._fork_suffix_tokens = token_estimate_snapshot(
        system_text="",
        messages=fork_suffix_messages(
          current_messages,
          getattr(self, "_fork_marker_position"),
        ),
        tools=[],
      ).est_messages_tokens
    if (
      active_delivery_obligation is not None
      and active_delivery_obligation[2]
      in {"exact_retrieval", "ack_recovery"}
    ):
      omitted_nudge_text = _omitted_background_result_nudge(
        [active_delivery_obligation[0]]
      )
      delivery_request_nudge_message = user_turn_message(
        omitted_nudge_text
      )
      current_messages.append(
        delivery_request_nudge_message
      )

    # The child-result trust policy is a standing instruction, so it stays
    # system-authored: the system prompt carries it, the same bytes on every
    # request, where child results are possible. Everything that changes from
    # request to request — the queued notifications included — rides the
    # request tail (``_request_messages_with_reminders``), so the system
    # prompt stays byte-stable and a notice does not send the whole history
    # uncached. Context pressure is decided from the request's size, so the
    # estimate carries every other reminder and the decision's reminder joins
    # the tail after.
    turn_system_prompt = (
      self._inject_system_prompt_reminder(
        system_prompt,
        turn_reminder.trust_policy,
      )
      if turn_reminder.trust_policy
      else system_prompt
    )
    standing_reminders = (
      turn_reminder.notifications,
      turn_reminder.text,
      wrap_up_reminder_text or "",
    )
    request_estimate = token_estimate_snapshot(
      system_text=system_prompt_estimate_text(turn_system_prompt),
      messages=_request_messages_with_reminders(
        _request_messages_aged(
          current_messages,
          self._containment,
          self._tool_result_aging_stubs,
        ),
        standing_reminders,
      ),
      tools=base_kwargs.get("tools") or [],
    )
    containment = self._containment
    context_pressure = context_pressure_reminder_decision(
      est_tokens=request_estimate.est_total_tokens,
      context_limit=context_limit,
      next_threshold_pct=getattr(
        self,
        "_context_pressure_next_reminder_pct",
        containment.context_pressure_reminder_pct,
      ),
      initial_threshold_pct=containment.context_pressure_reminder_pct,
      step_pct=containment.context_pressure_reminder_step_pct,
    )
    self._context_pressure_next_reminder_pct = (
      context_pressure.next_threshold_pct
    )
    context_pressure_reminder = (
      build_context_pressure_reminder(
        pct=context_pressure.reminder_pct,
      )
      if context_pressure.reminder_pct is not None
      else ""
    )
    request_reminders = (context_pressure_reminder, *standing_reminders)
    (
      delivered_notifications_recorded,
      delivery_request_nudge_recorded,
    ) = await self._record_provider_request_context(
      build_runtime_guard_event=build_runtime_guard_event,
      delivered_notifications=delivered_notifications,
      delivered_notifications_recorded=(
        delivered_notifications_recorded
      ),
      delivery_request_nudge_message=delivery_request_nudge_message,
      delivery_request_nudge_recorded=(
        delivery_request_nudge_recorded
      ),
      logger=logger,
      pending_notifications_at_render=(
        pending_notifications_at_render
      ),
      rendered_notification_chars=len(turn_reminder.notifications),
      request_reminders=(
        ("request_reminder_context_pressure", context_pressure_reminder),
        ("request_reminder_background_tasks", turn_reminder.text),
        ("request_reminder_wrap_up", wrap_up_reminder_text or ""),
      ),
      turn_count=turn_count,
      turn_system_prompt=turn_system_prompt,
    )
    return (
      last_ordinary_turn,
      wrap_up_reminder_text,
      delivery_request_nudge_message,
      turn_system_prompt,
      request_reminders,
      delivered_notifications_recorded,
      delivery_request_nudge_recorded,
      request_estimate.est_total_tokens,
    )

  async def _emit_turn_terminal_error(
    self,
    turn: StreamTurnResult,
    *,
    after_compaction: bool,
  ) -> bool:
    """Emit the error that ends the run on this response; whether there was one."""
    if turn.stop_reason in {"error", "aborted"}:
      raw_reason = (
        turn.stop_details.get("raw_stop_reason")
        if isinstance(turn.stop_details, dict)
        else None
      )
      raw_suffix = f" (raw_stop_reason={raw_reason!r})" if raw_reason else ""
      await self._emit_error_event(
        "provider_turn_error: provider response ended with "
        f"stop_reason={turn.stop_reason!r}{raw_suffix} before completing the turn."
      )
      return True
    # A summary is never the answer: a reply to the request right after a
    # compaction that restates the compacted history ends the turn, once.
    if after_compaction and not turn.tool_uses and is_compaction_summary_answer(turn.full_text):
      await self._emit_error_event(COMPACTION_SUMMARY_ANSWER_ERROR)
      return True
    return False

  async def _handle_no_tool_turn(
    self,
    *,
    assistant_turn_message: Callable[..., Dict[str, Any]],
    background_tasks_completed_user_message: Callable[[], Dict[str, Any]],
    build_runtime_guard_event: _BuildRuntimeGuardEvent,
    current_messages: list[dict[str, Any]],
    delivered_notifications: list[TaskNotification],
    delivery_epoch_active: bool,
    delivery_epoch_forced_final: bool,
    delivery_turn_compelled: bool,
    is_child_logical_response: bool,
    learning_real_final_response: bool,
    logger: logging.Logger,
    mark_terminal_interruption: Callable[[str], None],
    max_tokens_continuation_pending: bool,
    max_tokens_continuations: int,
    max_tokens_nudge: str,
    last_ordinary_turn: int | None,
    no_tool_use_turn_outcome: _NoToolUseTurnOutcome,
    todo_state: TodoSessionState | None,
    persist_assistant_message_once: Callable[[], Awaitable[int]],
    task_state_cls: type[TaskState],
    terminal_failure: tuple[str, str] | None,
    terminal_success_reason: str | None,
    turn: StreamTurnResult,
    turn_count: int,
    unread_handle_reminded_task_ids: set[str],
    upstream_model: str,
    user_turn_message: Callable[..., Dict[str, Any]],
    final_answer_check_performed: bool = False,
    terminal_door_reminder_performed: bool = False,
    next_turn_text_transform: Callable[[str], str] | None = None,
    continued_answer_text: str = "",
  ) -> _NoToolTurnOutcome:
    def finish(action: Literal["break", "continue"]) -> _NoToolTurnOutcome:
      return _NoToolTurnOutcome(
        action=action,
        delivery_epoch_active=delivery_epoch_active,
        delivery_turn_compelled=delivery_turn_compelled,
        delivered_notifications=delivered_notifications,
        learning_real_final_response=learning_real_final_response,
        max_tokens_continuation_pending=max_tokens_continuation_pending,
        max_tokens_continuations=max_tokens_continuations,
        terminal_failure=terminal_failure,
        terminal_success_reason=terminal_success_reason,
        final_answer_check_performed=final_answer_check_performed,
        terminal_door_reminder_performed=terminal_door_reminder_performed,
        next_turn_text_transform=next_turn_text_transform,
        continued_answer_text=continued_answer_text,
      )

    if turn.stop_reason == "end_turn" and bool(turn.full_text.strip()):
      learning_real_final_response = True
    # Returns the ordinal the assistant message was persisted with, so the
    # max_tokens warning below names the same segment as the durable record.
    logical_response_segment_ordinal = await persist_assistant_message_once()
    if turn.stop_reason == "refusal":
      # The provider declined to continue. The delivered text stays the turn's
      # output; the client is told why, and nothing is reset or retried.
      self._append(_build_refusal_event(turn.stop_details))
    if self._operator_pause_requested():
      logger.info("[%s] Operator pause requested after turn; stopping before tool dispatch", self._sid)
      mark_terminal_interruption("operator_pause")
      await self._emit_operator_pause_event("after_turn_before_tools")
      return finish("break")
    no_tool_outcome = no_tool_use_turn_outcome(
      content_blocks=turn.content_blocks,
      provider=self._provider.name,
      model=upstream_model,
      stop_reason=turn.stop_reason,
      pending_notification_count=0,
      max_tokens_continuations=max_tokens_continuations,
      max_tokens_nudge=max_tokens_nudge,
    )
    max_tokens_continuations = no_tool_outcome.max_tokens_continuations
    if turn.stop_reason == "pause_turn":
      logger.info("[%s] Pause turn — continuing", self._sid)
    elif turn.stop_reason == "compaction":
      logger.info("[%s] Compaction pause — continuing", self._sid)
    elif no_tool_outcome.reason == "max_tokens_continue":
      if next_turn_text_transform is None:
        # The segment is part of the answer the client holds; a held repair
        # reply is carried by its transform instead.
        continued_answer_text += turn.full_text
      if is_child_logical_response:
        logger.warning(
          "[%s] Turn %d logical response segment %d hit "
          "max_tokens; continuing provider transport",
          self._sid,
          turn_count,
          logical_response_segment_ordinal,
        )
        max_tokens_continuation_pending = True
      else:
        logger.warning(
          "[%s] Turn %d hit max_tokens with no usable tool call; continuing with truncation nudge (continuation %d)",
          self._sid,
          turn_count,
          max_tokens_continuations,
        )
    # The answer the client holds: this reply after the segments max_tokens
    # cut it into. The final answer check, and a hold repair's base, read it
    # whole (audit 1b7646d5b287); any other reply starts a new answer.
    answer_text = continued_answer_text + turn.full_text
    if no_tool_outcome.reason != "max_tokens_continue":
      continued_answer_text = ""
    if no_tool_outcome.runtime_guard is not None:
      guard, message = no_tool_outcome.runtime_guard
      self._append(build_runtime_guard_event(guard=guard, message=message))
    if no_tool_outcome.action == "continue":
      current_messages.extend(no_tool_outcome.messages)
      # The pause/compaction/max_tokens arm cannot ack (D-A7-1): it
      # re-invokes the provider on a turn the model never completed, so
      # nothing discharges an outstanding delivery. These are the turns
      # the bounded credits exist to count.
      delivery_turn_compelled = True
      return finish("continue")
    if terminal_failure is not None:
      return finish("break")
    # A refusal is a completed model turn like `end_turn`: background work
    # still running or awaiting delivery holds it open the same way, so it
    # never reaches the terminal gate with work unsettled.
    delivery_follow_up_allowed = turn.stop_reason in {
      "end_turn",
      "refusal",
      "tool_use",
    }
    # Ack follows delivery: this response consumed the reminder that
    # rendered `delivered_notifications`, so the model has seen them
    # (A-M7, T3-I01). A partial stream did not finish answering those
    # notifications, so they remain unacknowledged. The error arm broke
    # earlier at terminal_failure, and pause/compaction/max_tokens
    # continuation continued above (D-A7-1).
    if delivered_notifications and turn.stop_reason != "partial_stream_failure":
      self._ack_delivered_notifications(delivered_notifications)
      delivered_notifications = []
    if (
      turn.stop_reason in {"end_turn", "refusal"}
      and self._background_notifications_enabled
      and self._notification_queue.pending_count == 0
      and (
        self._task_registry.list_tasks(
          state=task_state_cls.RUNNING
        )
        # An unsettled workflow obligation holds the session open
        # (§5.3, T2-I04): a parked or authoring run has no RUNNING
        # registry task.
        or self._workflow_settlement_obstructed()
      )
      # A forced-final answer waits too: the work the run started is the
      # report's; a task that never settles is bounded by its own timeout,
      # the containment layer's, not by this turn.
    ):
      await self._wait_for_background_notification()
      if self._operator_pause_requested():
        logger.info(
          "[%s] Operator pause requested while awaiting background completion",
          self._sid,
        )
        mark_terminal_interruption("operator_pause")
        await self._emit_operator_pause_event(
          "awaiting_background_completion"
        )
        return finish("break")
    if (
      delivery_follow_up_allowed
      and self._notification_queue.pending_count > 0
    ):
      current_messages.append(
        assistant_turn_message(
          turn.content_blocks,
          provider=self._provider.name,
          model=upstream_model,
          stop_reason=turn.stop_reason,
        )
      )
      current_messages.append(
        background_tasks_completed_user_message()
      )
      # Metering the delivery turns is all this arm does. It must NOT
      # latch `_background_delivery_grace_active`: that flag closes
      # admission of new background tasks and says so in words the run
      # would be lying about here ("past its normal turn limit" — this
      # arm runs precisely when no forced-final turn is pending). Latching
      # it on the first arriving notification made staged fan-out
      # impossible: a parent that dispatches its next track once a slot
      # frees had that dispatch rejected, and did the work inline instead
      # until the delivery credits ran out. Only the forced-final epoch and
      # the end of the loop close admission.
      if last_ordinary_turn is None:
        delivery_epoch_active = True
        delivery_turn_compelled = True
      return finish("continue")
    pending_omitted_task_ids = (
      _pending_omitted_background_task_ids(self)
    )
    if (
      delivery_follow_up_allowed
      and pending_omitted_task_ids
    ):
      current_messages.append(
        assistant_turn_message(
          turn.content_blocks,
          provider=self._provider.name,
          model=upstream_model,
          stop_reason=turn.stop_reason,
        )
      )
      omitted_nudge_text = _omitted_background_result_nudge(
        pending_omitted_task_ids
      )
      current_messages.append(
        user_turn_message(omitted_nudge_text)
      )
      try:
        await self._append_durable_event(
          build_runtime_guard_event(
            guard="omitted_background_result_nudge",
            message=omitted_nudge_text,
          )
        )
      except Exception as exc:
        logger.warning(
          "[%s] delivery nudge record suppressed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )
      if last_ordinary_turn is None:
        delivery_epoch_active = True
        delivery_turn_compelled = True
      return finish("continue")
    unread_handle_entries = [
      entry
      for entry in _unread_settled_handle_entries(self)
      if entry.task_id not in unread_handle_reminded_task_ids
    ][:_UNREAD_HANDLE_NUDGE_MAX_TASKS]
    if (
      delivery_follow_up_allowed
      and unread_handle_entries
      and not delivery_epoch_forced_final
      # The reminder must never consume the run's last ordinary turn:
      # crossing it here would latch the forced-final epoch and
      # `_background_delivery_grace_active` and spend the synthesis credit
      # on an obeying model's read. When the finish lands on that turn,
      # the reminder yields (fail-open).
      and (last_ordinary_turn is None or turn_count < last_ordinary_turn)
    ):
      # CUR-E2E-08: the delivery contract ended at "rendered once and
      # acked", and a handle-shaped result whose notification landed
      # while the model was firefighting another child was never read
      # — the run then closed claiming the settled task was still
      # outstanding. One reminder turn per task, keyed by the
      # unexercised read grant (typed ground truth, not claim
      # parsing). Deliberately UNMETERED and epoch-free: this is not a
      # delivery obligation, so it must not spend delivery grace
      # credits (a5fe21207) and must not latch
      # `_background_delivery_grace_active` (e6b071335). The
      # reminded-once set is the liveness bound: a model that ignores
      # the reminder finishes on its next stop.
      unread_handle_reminded_task_ids.update(
        entry.task_id for entry in unread_handle_entries
      )
      # Every delivery obligation is discharged here (no queued
      # notifications, no omitted payloads), so the live delivery
      # epoch is over — close it. Left latched, the model's answer to
      # this reminder could stop at max_tokens/pause, and that
      # compelled continuation would hit a metered turn with zero
      # obligations and commit `background_delivery_settled` success
      # mid-sentence, truncating the very integration the reminder
      # asked for. A later arriving notification re-latches the epoch
      # exactly as the first one did.
      if (
        delivery_epoch_active
        and not delivery_epoch_forced_final
        and not self._background_delivery_grace_obligations()
      ):
        delivery_epoch_active = False
      current_messages.append(
        assistant_turn_message(
          turn.content_blocks,
          provider=self._provider.name,
          model=upstream_model,
          stop_reason=turn.stop_reason,
        )
      )
      unread_handle_nudge_text = _unread_result_handle_nudge(
        unread_handle_entries
      )
      current_messages.append(
        user_turn_message(unread_handle_nudge_text)
      )
      try:
        await self._append_durable_event(
          build_runtime_guard_event(
            guard="unread_result_handle_nudge",
            message=unread_handle_nudge_text,
          )
        )
      except Exception as exc:
        logger.warning(
          "[%s] reminder record suppressed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )
      return finish("continue")
    if (
      no_tool_outcome.reason == "no_tool_use_terminal"
      and turn.stop_reason == "end_turn"
      and not terminal_door_reminder_performed
      and not delivery_epoch_forced_final
      and (last_ordinary_turn is None or turn_count < last_ordinary_turn)
    ):
      # A skill run ends on its declared result tool. A text-only end that
      # never called one gets one corrective message naming it; the declaration
      # decides, never the text. A second text-only end breaks as before, and
      # a forced-final or last ordinary turn has to end.
      declared_doors = self._declared_turn_end_doors()
      uncalled_doors = (
        _declared_doors_when_none_called(
          declared_doors, self._log.entries, current_messages
        )
        if declared_doors
        else ()
      )
      if uncalled_doors:
        terminal_door_reminder_performed = True
        current_messages.append(
          assistant_turn_message(
            turn.content_blocks,
            provider=self._provider.name,
            model=upstream_model,
            stop_reason=turn.stop_reason,
          )
        )
        terminal_door_text = (
          f"This run has not called `{', '.join(uncalled_doors)}`, "
          "the result its skill declares."
        )
        current_messages.append(user_turn_message(terminal_door_text))
        try:
          await self._append_durable_event(
            build_runtime_guard_event(
              guard="terminal_door_not_called",
              message=terminal_door_text,
            )
          )
        except Exception as exc:
          logger.warning(
            "[%s] terminal door reminder record suppressed | exception_type=%s",
            self._sid,
            type(exc).__name__,
          )
        return finish("continue")
    # The checklist reminder (§6). A stop that wrote no answer is reminded
    # here; a stop whose reply carries the answer is reminded only after the
    # final answer check below has judged that answer, and asks for a
    # checklist update alone (`_finish_tool_turn` settles on it).
    answered = bool(answer_text.strip())
    reminder_state = (
      todo_state
      if (
        todo_state is not None
        and turn.stop_reason in {"end_turn", "refusal"}
        and todo_state.reminder_due()
        and not delivery_epoch_forced_final
        and (last_ordinary_turn is None or turn_count < last_ordinary_turn)
      )
      else None
    )
    if reminder_state is not None and not answered:
      current_messages.append(
        assistant_turn_message(
          turn.content_blocks,
          provider=self._provider.name,
          model=upstream_model,
          stop_reason=turn.stop_reason,
        )
      )
      await _send_todo_reminder(
        self,
        reminder_state,
        answer_turn=None,
        current_messages=current_messages,
        logger=logger,
        user_turn_message=user_turn_message,
      )
      return finish("continue")
    if (
      turn.stop_reason == "end_turn"
      and self._message_inbox is not None
      and not self._message_inbox.empty()
    ):
      # A send accepted while this turn was in flight has not been read yet.
      # Finishing here would drop it; keep this answer in context and let the
      # next loop pass deliver the message after it.
      current_messages.append(
        assistant_turn_message(
          turn.content_blocks,
          provider=self._provider.name,
          model=upstream_model,
          stop_reason=turn.stop_reason,
        )
      )
      return finish("continue")
    if (
      no_tool_outcome.reason == "no_tool_use_terminal"
      and turn.stop_reason in {"end_turn", "refusal"}
      and self._final_answer_check is not None
    ):
      # Every terminal answer is checked (that is where the judge runs and the
      # answer's record is made); a verdict revises at most once per run, so a
      # repair's own answer — however many turns it took — is checked but not
      # revised again.
      self._append({
        "type": "citation_check_started",
        "turn": turn_count,
        "mode": self._final_answer_check_mode,
      })
      verdict: FinalAnswerVerdict | None = None
      try:
        verdict = await self._final_answer_check(answer_text)
      except Exception as exc:
        logger.warning(
          "[%s] Final answer check failed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )
      # The check may take a cancel to write what its validation had finished
      # and return. A cancel of this run's own task is the run being stopped,
      # and it ends the run here: no revision is announced and the turn does
      # not go on to complete. A cancel of the check's own work, which this
      # task did not receive, leaves the run to finish on the answer.
      run_task = asyncio.current_task()
      if getattr(self, "_disconnected", False) or (
        run_task is not None and run_task.cancelling() > 0
      ):
        raise asyncio.CancelledError("caller_aborted")
      if (
        verdict is not None
        and verdict.violation_count > 0
        and not final_answer_check_performed
        and self._final_answer_check_mode != "off"
      ):
        final_answer_check_performed = True
        current_messages.extend([
          assistant_turn_message(
            turn.content_blocks,
            provider=self._provider.name,
            model=upstream_model,
            stop_reason=turn.stop_reason,
          ),
          user_turn_message(verdict.revise_message),
        ])
        self._append({
          "type": "answer_revision_started",
          "turn": turn_count,
          "mode": verdict.mode,
          "violation_count": verdict.violation_count,
        })
        return replace(finish("continue"), next_turn_text_transform=verdict.text_transform)
    if reminder_state is not None and answered:
      current_messages.append(
        assistant_turn_message(
          turn.content_blocks,
          provider=self._provider.name,
          model=upstream_model,
          stop_reason=turn.stop_reason,
        )
      )
      await _send_todo_reminder(
        self,
        reminder_state,
        answer_turn=turn_count,
        current_messages=current_messages,
        logger=logger,
        user_turn_message=user_turn_message,
      )
      return finish("continue")
    if turn.stop_reason in {"end_turn", "refusal"}:
      terminal_success_reason = turn.stop_reason
    elif turn.stop_reason == "partial_stream_failure":
      terminal_failure = (
        "partial_stream_failure",
        f"partial_stream_failure: {(turn.stop_details or {}).get('error') or 'provider stream failed after partial output; partial output preserved.'}",
      )
    elif turn.stop_reason == "context_window_exceeded":
      terminal_failure = (
        "context_window_exceeded",
        "context_window_exceeded: provider stopped because the model context window was exceeded.",
      )
    elif turn.stop_reason == "error":
      raw_reason = (turn.stop_details or {}).get("raw_stop_reason")
      detail = (
        f"provider stopped with unrecognized stop_reason={raw_reason!r}."
        if raw_reason
        else "provider turn ended with stop_reason='error'."
      )
      terminal_failure = ("provider_stop_error", f"provider_stop_error: {detail}")
    else:
      terminal_failure = (
        "terminal_outcome_unproven",
        "terminal_outcome_unproven: provider turn ended without a "
        "recognized successful or interrupted terminal disposition.",
      )
    return finish("break")

  def _capture_mid_turn_fork_handoff(
    self,
    *,
    current_messages: list[dict[str, Any]],
    logger: logging.Logger,
    turn: StreamTurnResult,
  ) -> None:
    if any(
      tool_name == "run_agent"
      and isinstance(tool_input, dict)
      and tool_input.get("fork") is True
      for _, tool_name, tool_input in turn.tool_uses
    ):
      self._mid_turn_fork_handoff = None
      if not fork_credential_identity_available(self):
        logger.warning(
          "[%s] Mid-turn fork capture unavailable: no visible "
          "credential identity",
          self._sid,
        )
      else:
        try:
          self._mid_turn_fork_handoff = build_mid_turn_handoff(
            self,
            current_messages,
          )
        except Exception:
          logger.warning(
            "[%s] Mid-turn fork capture failed | failure=true",
            self._sid,
          )

  async def _finish_tool_turn(
    self,
    *,
    background_tasks_completed_user_message: Callable[[], Dict[str, Any]],
    build_runtime_guard_event: _BuildRuntimeGuardEvent,
    current_messages: list[dict[str, Any]],
    delivery_epoch_active: bool,
    delivery_epoch_forced_final: bool,
    delivery_turn_compelled: bool,
    logger: logging.Logger,
    mark_terminal_interruption: Callable[[str], None],
    last_ordinary_turn: int | None,
    model_visible_tool_result_ids: set[str],
    todo_state: TodoSessionState | None,
    pending_model_visible_tool_result_ids: set[str],
    task_state_cls: type[TaskState],
    terminal_failure: tuple[str, str] | None,
    tool_result_blocks: Sequence[Any],
    terminal_success_reason: str | None,
    turn: StreamTurnResult,
    turn_count: int,
    unread_handle_reminded_task_ids: set[str],
    user_turn_message: Callable[..., Dict[str, Any]],
  ) -> _ToolTurnOutcome:
    def finish(action: Literal["break", "continue"]) -> _ToolTurnOutcome:
      return _ToolTurnOutcome(
        action=action,
        delivery_epoch_active=delivery_epoch_active,
        delivery_turn_compelled=delivery_turn_compelled,
        terminal_failure=terminal_failure,
        terminal_success_reason=terminal_success_reason,
        approval_park=self._approval_park,
      )

    if self._approval_park is not None:
      return finish("break")

    stop_after_tool_results_reason = getattr(self, "_stop_after_tool_results_reason", None)
    if stop_after_tool_results_reason:
      stop_after_tool_results_tool_name = getattr(self, "_stop_after_tool_results_tool_name", None)
      logger.info(
        "[%s] Stop-after-tool-results requested after %s (%s); ending run without follow-up model turn",
        self._sid,
        stop_after_tool_results_tool_name or "tool result",
        stop_after_tool_results_reason,
      )
      if stop_after_tool_results_reason == "terminal_tool_failure":
        terminal_failure = (
          "terminal_tool_failure",
          "terminal_tool_failure: terminal tool returned an "
          "unrecoverable failure"
          + (
            " with status "
            f"{getattr(self, '_stop_after_tool_results_status', None)!r}"
            if getattr(
              self,
              "_stop_after_tool_results_status",
              None,
            )
            is not None
            else ""
          )
          + ".",
        )
      elif stop_after_tool_results_reason in {
        "terminal_tool_result",
        "child_report_accepted",
        "accepted_ui_blocks",
      }:
        pending_model_visible_tool_result_ids.difference_update(
          model_visible_tool_result_ids
        )
        terminal_success_reason = (
          f"tool:{stop_after_tool_results_reason}"
        )
      else:
        raise RuntimeError(
          "stop-after-tool-results reason is not a settlement: "
          f"{stop_after_tool_results_reason!r}"
        )
      skipped_call_ids = _tool_calls_skipped_after_stop(tool_result_blocks)
      dispatched_call_ids = [
        tool_id
        for tool_id, _, _ in turn.tool_uses
        if tool_id not in skipped_call_ids
      ]
      await _record_intervention(
        self,
        logger,
        guard="early_end_after_tool_result",
        message=(
          terminal_failure[1]
          if terminal_failure is not None
          else (
            f"{stop_after_tool_results_reason}: run settled after "
            f"{stop_after_tool_results_tool_name or 'tool result'} "
            "without a further model turn."
          )
        ),
        reason=stop_after_tool_results_reason,
        tool_name=stop_after_tool_results_tool_name,
        tool_call_id=dispatched_call_ids[-1] if dispatched_call_ids else None,
        skipped_calls=len(skipped_call_ids),
        turn=turn_count,
      )
      return finish("break")

    # The reply to a reminder sent after the answer only updated the checklist
    # and left nothing open: settle as a stop would, without a model turn to
    # read the `todo` results, so the answer stays the last text.
    closed_after_answer = todo_state is not None and todo_state.closes_after_answer(
      turn=turn_count,
      tool_names=[tool_name for _, tool_name, _ in turn.tool_uses],
    )
    if closed_after_answer:
      pending_model_visible_tool_result_ids.difference_update(
        model_visible_tool_result_ids
      )
    if turn.stop_reason == "end_turn" or closed_after_answer:
      if (
        self._background_notifications_enabled
        and self._notification_queue.pending_count == 0
        and (
          self._task_registry.list_tasks(
            state=task_state_cls.RUNNING
          )
          # An unsettled workflow obligation holds the session open
          # (§5.3, T2-I04).
          or self._workflow_settlement_obstructed()
        )
      ):
        await self._wait_for_background_notification()
        if self._operator_pause_requested():
          logger.info(
            "[%s] Operator pause requested while awaiting background completion",
            self._sid,
          )
          mark_terminal_interruption("operator_pause")
          await self._emit_operator_pause_event(
            "awaiting_background_completion"
          )
          return finish("break")
      if self._notification_queue.pending_count > 0:
        current_messages.append(
          background_tasks_completed_user_message()
        )
        if last_ordinary_turn is None:
          delivery_epoch_active = True
          delivery_turn_compelled = True
        return finish("continue")
      if (
        getattr(self, "_pending_background_result_acks", {})
        or _pending_omitted_background_task_ids(self)
      ):
        if last_ordinary_turn is None:
          delivery_epoch_active = True
          delivery_turn_compelled = True
        return finish("continue")
      if pending_model_visible_tool_result_ids:
        return finish("continue")
      unread_handle_entries = [
        entry
        for entry in _unread_settled_handle_entries(self)
        if entry.task_id not in unread_handle_reminded_task_ids
      ][:_UNREAD_HANDLE_NUDGE_MAX_TASKS]
      if (
        unread_handle_entries
        and not delivery_epoch_forced_final
        and (last_ordinary_turn is None or turn_count < last_ordinary_turn)
      ):
        # CUR-E2E-08, tools-then-end_turn stop boundary: same one
        # reminder per task, same unmetered/epoch-free contract, same
        # last-ordinary-turn guard and epoch close-out as the no-tool arm (the
        # assistant turn is already in current_messages here).
        unread_handle_reminded_task_ids.update(
          entry.task_id for entry in unread_handle_entries
        )
        if (
          delivery_epoch_active
          and not delivery_epoch_forced_final
          and not self._background_delivery_grace_obligations()
        ):
          delivery_epoch_active = False
        unread_handle_nudge_text = _unread_result_handle_nudge(
          unread_handle_entries
        )
        current_messages.append(
          user_turn_message(unread_handle_nudge_text)
        )
        try:
          await self._append_durable_event(
            build_runtime_guard_event(
              guard="unread_result_handle_nudge",
              message=unread_handle_nudge_text,
            )
          )
        except Exception as exc:
          logger.warning(
            "[%s] reminder record suppressed | exception_type=%s",
            self._sid,
            type(exc).__name__,
          )
        return finish("continue")
      if (
        todo_state is not None
        and turn.stop_reason in {"end_turn", "refusal"}
        and todo_state.reminder_due()
        and not delivery_epoch_forced_final
        and (last_ordinary_turn is None or turn_count < last_ordinary_turn)
      ):
        await _send_todo_reminder(
          self,
          todo_state,
          answer_turn=None,
          current_messages=current_messages,
          logger=logger,
          user_turn_message=user_turn_message,
        )
        return finish("continue")
      if closed_after_answer:
        await _record_intervention(
          self,
          logger,
          guard="early_end_after_tool_result",
          message=(
            "todo_closed_after_answer: run settled on a checklist-only "
            "reply after the answer without a further model turn."
          ),
          reason="todo_closed_after_answer",
          tool_name=turn.tool_uses[-1][1],
          tool_call_id=turn.tool_uses[-1][0],
          skipped_calls=0,
          turn=turn_count,
        )
      terminal_success_reason = "end_turn_after_tools"
      return finish("break")
    return finish("continue")

  async def _load_todo_run_state(self) -> TodoSessionState | None:
    """Read the session's live checklist, fold it from the journal, and reset
    its per-turn reminder count. Returns ``None`` when the session has no
    state (children, SDK sessions, or a run without a checklist)."""
    if getattr(self, "_role", None) != "writer" or self._gateway_session is None:
      return None
    from .todo_checklist import ensure_todo_session_state
    scope_to_run = getattr(self, "_soft_budget_kind", None) == "autonomous"
    state = ensure_todo_session_state(
      self._gateway_session,
      gateway_session_id=self._gateway_session_id,
      scope_to_run=scope_to_run,
    )
    await state.load(self._agent_session_log)
    state.reset_turn()
    return state

  async def run(
    self,
    messages: List[Dict[str, Any]],
    system_prompt: Optional[Union[str, List[Tuple[str, bool]]]] = None,
    *,
    resume_initial_messages: List[Dict[str, Any]] | None = None,
  ) -> None:
    """Execute the full chat loop and stream events into `EventLog`.

    Every run starts with no ambient skill admission and restores its caller's
    on exit, except the run of a runner built to continue a parked call, which
    starts under the admission that call was asked under. The ambient admission
    belongs to the run whose `invoke_skill` set it; a child run awaited in its
    parent's task, or in a task that copied the parent's contextvars, carries
    its own admission on its dispatcher's `RunContext` instead.
    """
    admission_token = set_current_skill(self._continued_skill_admission)
    run_owner = (
      str(self._gateway_session.risk_user_id)
      if self._gateway_session is not None and self._gateway_session.risk_user_id > 0
      else self._usage_user_id
    )
    with spend_context(run_owner=run_owner), ambient_spend_attrs(
      **run_attribution_spend_attrs(getattr(self._gateway_session, "run_attribution", None))
    ):
      try:
        await self._run_chat_loop(
          messages,
          system_prompt,
          resume_initial_messages=resume_initial_messages,
        )
      finally:
        reset_current_skill(admission_token)

  async def _run_chat_loop(
    self,
    messages: List[Dict[str, Any]],
    system_prompt: Optional[Union[str, List[Tuple[str, bool]]]] = None,
    *,
    resume_initial_messages: List[Dict[str, Any]] | None = None,
  ) -> None:
    _require_fresh_runner(self._summary_emitted)
    if self._final_answer_check is not None and self._final_answer_check_mode == "hold":
      self._append({"type": "citation_hold_active", "mode": "hold"})
    self._approval_park = None
    self._session_usage_summary = None
    self._stream_started_at = None
    self._first_text_at = None
    self._background_delivery_grace_active = False
    self._background_ack_recovery_pairs: set[
      tuple[str, int]
    ] = set()
    asyncio_module = _runner_attr(self, "asyncio", asyncio)
    time_module = _runner_attr(self, "time", time)
    uuid_module = _runner_attr(self, "uuid", uuid)
    logger = _runner_attr(self, "log", log)
    queue_empty = getattr(asyncio_module, "QueueEmpty", asyncio.QueueEmpty)
    cancelled_error = getattr(asyncio_module, "CancelledError", asyncio.CancelledError)
    gather_fn = getattr(asyncio_module, "gather", asyncio.gather)
    containment = self._containment
    context_warning_pct = containment.context_warning_pct
    coordinator_default_preamble = _runner_attr(
      self, "COORDINATOR_DEFAULT_PREAMBLE", COORDINATOR_DEFAULT_PREAMBLE
    )
    prepend_system_prompt_preamble = _runner_attr(
      self, "_prepend_system_prompt_preamble", _prepend_system_prompt_preamble
    )
    normalized_run_config = _runner_attr(self, "_normalized_run_config", _normalized_run_config)
    select_run_max_tokens = _runner_attr(self, "_select_run_max_tokens", _select_run_max_tokens)
    effective_compaction_trigger_fn = _runner_attr(
      self, "_effective_compaction_trigger", _effective_compaction_trigger
    )
    model_context_window = _runner_attr(self, "_model_context_window", _model_context_window)
    system_prompt_estimate_text = _runner_attr(
      self, "_system_prompt_estimate_text", _system_prompt_estimate_text
    )
    token_estimate_snapshot = _runner_attr(self, "_token_estimate_snapshot", _token_estimate_snapshot)
    build_context_warning_log_data = _runner_attr(
      self, "_build_context_warning_log_data", _build_context_warning_log_data
    )
    build_context_pressure_reminder = _runner_attr(
      self,
      "_build_context_pressure_reminder",
      _build_context_pressure_reminder,
    )
    context_pressure_reminder_decision = _runner_attr(
      self,
      "_context_pressure_reminder_decision",
      _context_pressure_reminder_decision,
    )
    build_token_estimate_log_data = _runner_attr(
      self, "_build_token_estimate_log_data", _build_token_estimate_log_data
    )
    empty_usage_totals = _runner_attr(self, "_empty_usage_totals", _empty_usage_totals)
    build_soft_budget_steer_event = _runner_attr(
      self, "_build_soft_budget_steer_event", _build_soft_budget_steer_event
    )
    build_soft_budget_final_event = _runner_attr(
      self, "_build_soft_budget_final_event", _build_soft_budget_final_event
    )
    turn_reminder_state = _runner_attr(self, "_turn_reminder_state", _turn_reminder_state)
    max_notifications_per_turn = _runner_attr(
      self, "_MAX_NOTIFICATIONS_PER_TURN", _MAX_NOTIFICATIONS_PER_TURN
    )
    user_turn_message: Callable[[Any], Dict[str, Any]] = _runner_attr(
      self,
      "_user_turn_message",
      _user_turn_message,
    )
    format_parent_messages = _runner_attr(
      self, "format_parent_messages_for_model", format_parent_messages_for_model
    )
    usage_delta_state = _runner_attr(self, "_usage_delta_state", _usage_delta_state)
    turn_usage_payload_fn = _runner_attr(self, "_turn_usage_payload", _turn_usage_payload)
    build_turn_complete_event = _runner_attr(
      self, "_build_turn_complete_event", _build_turn_complete_event
    )
    stream_turn_log_summary = _runner_attr(self, "_stream_turn_log_summary", _stream_turn_log_summary)
    build_turn_complete_log_data = _runner_attr(
      self, "_build_turn_complete_log_data", _build_turn_complete_log_data
    )
    budget_cost_progress = _runner_attr(self, "_budget_cost_progress", _budget_cost_progress)
    build_runtime_guard_event = _runner_attr(
      self, "_build_runtime_guard_event", _build_runtime_guard_event
    )
    assistant_turn_message = _runner_attr(self, "_assistant_turn_message", _assistant_turn_message)
    no_tool_use_turn_outcome = _runner_attr(
      self, "_no_tool_use_turn_outcome", _no_tool_use_turn_outcome
    )
    max_tokens_nudge = _runner_attr(self, "_MAX_TOKENS_NUDGE", _MAX_TOKENS_NUDGE)
    execute_tool_use_loop = _runner_attr(self, "_execute_tool_use_loop", _execute_tool_use_loop)
    sub_agent_batch_error = _runner_attr(self, "_sub_agent_batch_error", _sub_agent_batch_error)
    model_visible_extra_blocks = _runner_attr(
      self, "_model_visible_extra_blocks", _model_visible_extra_blocks
    )
    background_tasks_completed_user_message = _runner_attr(
      self, "_background_tasks_completed_user_message", _background_tasks_completed_user_message
    )
    usage_cache_status = _runner_attr(self, "_usage_cache_status", _usage_cache_status)
    build_chat_done_log_data = _runner_attr(
      self, "_build_chat_done_log_data", _build_chat_done_log_data
    )
    build_stream_complete_event = _runner_attr(
      self, "_build_stream_complete_event", _build_stream_complete_event
    )
    task_state_cls = _runner_attr(self, "TaskState", TaskState)
    session_drain_state = _runner_attr(self, "_session_drain_state", _session_drain_state)
    was_cancelled = False
    run_error: BaseException | None = None
    clean_detach_reason = "completed"
    terminal_success_reason: str | None = None
    self._terminal_closure_event = None
    self._terminal_closure_receipts = None
    self._terminal_closure_interruption = None
    learning_receipt_delivery = claim_learning_receipts(self)
    learning_tool_calling_iters = 0
    learning_real_final_response = False
    selected_content_committed = not bool(
      getattr(self, "_selected_content_bindings", ())
    )
    top_level_user_input = self._preflight_top_level_skill_run(
      messages,
      resume_initial_messages,
    )
    # The prompt object the runner was handed still carries its section
    # records (api ``PromptBlocks``); later transforms return plain lists.
    self._context_group_chars = context_chars_by_group(
      getattr(system_prompt, "prompt_sections", None)
    )
    self._context_tools_invoked = 0
    self._context_skills_invoked = 0
    self._run_closure_deferred = True
    try:
      if self._agent_session_log is None:
        self._runner_id = None
        self._last_assistant_message_seq = None
        self._durable_attach_emitted = False
      else:
        (
          messages,
          system_prompt,
          selected_content_committed,
        ) = await self._prepare_run_durable_context(
          messages,
          system_prompt,
          resume_initial_messages=resume_initial_messages,
          top_level_user_input=top_level_user_input,
          selected_content_committed=selected_content_committed,
          runner_id=f"runner_{uuid_module.uuid4().hex}",
        )

      if not selected_content_committed:
        raise RuntimeError(
          "Selected content was not durably committed before model work."
        )

      if self._coordinator is not None and self._coordinator.enabled:
        preamble = self._coordinator.preamble or coordinator_default_preamble
        system_prompt = prepend_system_prompt_preamble(system_prompt, preamble)

      self._capability_execution.validate()
      await self._restore_resume_approved_capability_execution()
      upstream_model = self._capability_execution.bind.upstream_model
      bound_effort = self._capability_execution.bind.effort
      config = normalized_run_config(
        self._auth_config,
        upstream_model=upstream_model,
        effort=bound_effort,
      )

      if not self._provider.has_active_credential(config):
        if getattr(self, "_allow_stub_response", False):
          await self._emit_stub_response(messages)
          return
        provider_name = str(getattr(self._provider, "name", "unknown") or "unknown")
        message = (
          "Provider startup failed: no active credential configured "
          f"for provider={provider_name}."
        )
        logger.error("[%s] %s", self._sid, message)
        clean_detach_reason = "error"
        await self._emit_error_event(message)
        return

      try:
        await self._prepare_credential(config)
        client = self._provider.create_client(config)
        self._set_client(client)
      except Exception as exc:
        if getattr(self, "_allow_stub_response", False):
          await self._emit_stub_response(messages)
          return
        message = _provider_startup_error_message(self._provider, exc)
        logger.error(
          "[%s] %s | exception_type=%s",
          self._sid,
          message,
          type(exc).__name__,
        )
        clean_detach_reason = "error"
        await self._emit_error_event(message)
        return

      try:
        model_info = self._provider.get_model_info(upstream_model)
      except Exception as exc:
        provider_name = str(getattr(self._provider, "name", "unknown") or "unknown")
        message = (
          "Provider startup failed: model metadata unavailable "
          f"for provider={provider_name}."
        )
        logger.error(
          "[%s] %s | exception_type=%s",
          self._sid,
          message,
          type(exc).__name__,
        )
        clean_detach_reason = "error"
        await self._emit_error_event(message)
        await self._close_client(client, timeout=5.0)
        return

      cached_tools = self._filter_excluded_tool_definitions(self._default_tool_definitions())

      max_tokens_selection = select_run_max_tokens(
        config,
        model_info=model_info,
      )
      max_tokens = max_tokens_selection.value

      base_kwargs: Dict[str, Any] = {
        "tools": cached_tools,
      }
      await self._execute_resume_approved_call(messages, base_kwargs)
      logger.info("[%s] Effort requested | effort=%s", self._sid, bound_effort)

      effective_compaction_trigger = effective_compaction_trigger_fn(
        self._compaction_trigger, model_info, containment,
      )
      native_compaction = model_info.supports_native_compaction
      if effective_compaction_trigger is not None:
        compaction_mode = (
          "anthropic_native"
          if native_compaction
          else ("portable" if portable_compaction_enabled() else "disabled")
        )
        logger.info(
          "[%s] Compaction enabled | mode=%s trigger=%d tokens",
          self._sid,
          compaction_mode,
          effective_compaction_trigger,
        )
      else:
        logger.info("[%s] Compaction enabled | mode=disabled", self._sid)
      context_limit = model_context_window(model_info, containment)

      logger.info("[%s] Chat start | model=%s max_tokens=%d messages=%d", self._sid, upstream_model, max_tokens, len(messages))

      chat_t0 = time_module.time()
      self._stream_started_at = chat_t0
      system_text = system_prompt_estimate_text(system_prompt)
      initial_estimate = token_estimate_snapshot(
        system_text=system_text,
        messages=messages,
        tools=cached_tools,
      )
      system_chars = initial_estimate.system_chars
      if initial_estimate.est_total_tokens > context_limit * context_warning_pct / 100:
        logger.warning(
          "[%s] Context usage high | est=%d tokens (%.0f%% of %dk limit)",
          self._sid,
          initial_estimate.est_total_tokens,
          initial_estimate.est_total_tokens / context_limit * 100,
          context_limit // 1000,
          extra={
            "data": build_context_warning_log_data(
              session_id=self._sid,
              est_tokens=initial_estimate.est_total_tokens,
              context_limit=context_limit,
            )
          },
        )
      logger.info(
        "[%s] Pre-request estimate | system=%d msgs=%d tools=%d total=%d (chars/4 proxy, not provider tokens)",
        self._sid,
        initial_estimate.est_system_tokens,
        initial_estimate.est_messages_tokens,
        initial_estimate.est_tools_tokens,
        initial_estimate.est_total_tokens,
        extra={
          "data": build_token_estimate_log_data(
            session_id=self._sid,
            est_system_tokens=initial_estimate.est_system_tokens,
            est_messages_tokens=initial_estimate.est_messages_tokens,
            est_tools_tokens=initial_estimate.est_tools_tokens,
            est_total_tokens=initial_estimate.est_total_tokens,
            message_count=initial_estimate.message_count,
            tool_count=initial_estimate.tool_count,
          )
        },
      )
      tools_chars = initial_estimate.tools_chars
      usage_totals = empty_usage_totals()
      estimated_cost = 0.0
      self._last_reported_cost = 0.0
      self._ensure_sub_agent_semaphore()
      turn_count = 0
      final_answer_check_performed = False
      terminal_door_reminder_performed = False
      # A hold repair's splice; it stays pending until a completed no-tool
      # reply consumes it (a tool turn or a cut-off reply in between keeps it).
      next_turn_text_transform: Callable[[str], str] | None = None
      # The text of this answer's earlier max_tokens segments: the final answer
      # check sees the whole answer the client holds, not the last segment.
      continued_answer_text = ""
      todo_state = await self._load_todo_run_state()
      delivery_grace_credits: dict[
        tuple[str, int, str],
        int,
      ] = {}
      delivery_grace_credit_limit: int | None = None
      delivery_grace_credits_granted = 0
      delivery_epoch_active = False
      delivery_epoch_forced_final = False
      # The turn after which the forced-final epoch opens: set by the
      # soft-budget ladder's final stage and by the final-answer clamp;
      # ``None`` while the run works freely.
      last_ordinary_turn: int | None = None
      forced_final_delivery_turns = 0
      soft_budget_kind = self._soft_budget_kind
      # The ladder is built per run, so its threshold, final factor and grace
      # are the run settings as read at run start; a change reaches the next
      # run. ``None`` (writer sessions by default) is no ladder.
      soft_budget_ladder = SoftBudgetLadder(
        turn_threshold=containment.soft_turn_threshold(soft_budget_kind),
        final_factor=containment.soft_budget_final_factor,
        grace_turns=containment.soft_budget_grace_turns,
      )
      delivery_turn_compelled = False
      unread_handle_reminded_task_ids: set[str] = set()
      tools_used: List[str] = []
      max_tokens_continuations = 0
      max_tokens_continuation_pending = False
      is_child_logical_response = self._role == "sub_agent"
      logical_response_id: str | None = None
      logical_response_segment_ordinal = 0
      logical_response_previous_event_seq: int | None = None
      terminal_failure: tuple[str, str] | None = None
      terminal_interruption_reason: str | None = None
      pending_model_visible_tool_result_ids: set[str] = set()
      pending_parent_message_acks: dict[
        tuple[str, int],
        ParentMessage,
      ] = {
        (message.task_id, message.sent_seq): message
        for message in getattr(
          self,
          "_resume_parent_messages_for_ack",
          (),
        )
        if (
          isinstance(message, ParentMessage)
          and message.task_id is not None
          and message.sent_seq is not None
        )
      }
      self._resume_parent_messages_for_ack = ()
      model_visible_tool_result_generation = 0
      model_visible_synthesis_credits_granted = 0
      current_messages = list(messages)
      last_real_stream_input_tokens: int | None = None
      # The local estimate of the request that produced that real count, so the
      # next turn's growth is measured in estimate units and added to it.
      last_real_stream_est_tokens: int | None = None

      def reset_logical_response_lineage() -> None:
        nonlocal logical_response_id
        nonlocal logical_response_segment_ordinal
        nonlocal logical_response_previous_event_seq
        logical_response_id = None
        logical_response_segment_ordinal = 0
        logical_response_previous_event_seq = None

      def ensure_logical_response_id() -> str:
        nonlocal logical_response_id
        if logical_response_id is None:
          logical_response_id = (
            f"logical_response_{uuid_module.uuid4().hex}"
          )
        return logical_response_id

      def mark_terminal_interruption(reason: str) -> None:
        nonlocal clean_detach_reason
        nonlocal terminal_interruption_reason
        clean_detach_reason = reason
        terminal_interruption_reason = reason

      async def emit_terminal_failure(
        reason: str,
        message: str,
      ) -> None:
        nonlocal clean_detach_reason
        clean_detach_reason = "error"
        if (
          self._top_level_skill_lifecycle is not None
          and not self._top_level_skill_result_committed
          and self._top_level_skill_result_failure is None
          and self._prepared_top_level_terminal_event is not None
        ):
          self._top_level_skill_result_failure = RuntimeError(
            message
          )
          self._top_level_skill_result_failure_code = reason
        logger.error("[%s] %s", self._sid, message)
        await self._emit_error_event(message)
        await self._emit_interrupted_event(reason)
        await self._close_client(client, timeout=5.0)

      def terminal_assistant_turn_message() -> Dict[str, Any]:
        return assistant_turn_message(
          turn.content_blocks,
          provider=self._provider.name,
          model=upstream_model,
          stop_reason=turn.stop_reason,
        )
      while True:
        if self._operator_pause_requested():
          logger.info("[%s] Operator pause requested before next turn; stopping at safe boundary", self._sid)
          mark_terminal_interruption("operator_pause")
          await self._emit_operator_pause_event("before_turn")
          break

        (
          max_tokens_continuation_pending,
          max_tokens_continuations,
          continued_answer_text,
        ) = await self._consume_parent_messages(
          current_messages=current_messages,
          format_parent_messages=format_parent_messages,
          is_child_logical_response=is_child_logical_response,
          max_tokens_continuation_pending=(
            max_tokens_continuation_pending
          ),
          max_tokens_continuations=max_tokens_continuations,
          pending_parent_message_acks=pending_parent_message_acks,
          queue_empty=queue_empty,
          reset_logical_response_lineage=reset_logical_response_lineage,
          user_turn_message=user_turn_message,
          continued_answer_text=continued_answer_text,
        )
        analyst_edit_note = _deliver_todo_analyst_note(
          todo_state, current_messages, user_turn_message
        )
        if analyst_edit_note is not None:
          await _record_intervention(
            self,
            logger,
            guard="todo_analyst_edit_note",
            message=analyst_edit_note,
          )

        continuing_provider_segment = (
          is_child_logical_response
          and max_tokens_continuation_pending
        )
        max_tokens_continuation_pending = False
        # Observed before every provider request, continuation segments
        # included: the ladder counts requests, so a max_tokens chain that
        # never completes a turn still steers, finalizes and meets the abort.
        soft_budget_action = await self._observe_provider_request_boundary(
          soft_budget_ladder,
          # Background-result delivery turns the forced-final epoch credits
          # are bounded by its own credits; they settle work the run already
          # started, so they do not spend the ladder's grace.
          turn_count=turn_count - forced_final_delivery_turns,
          continuing_segment=continuing_provider_segment,
          build_soft_budget_steer_event=build_soft_budget_steer_event,
          build_soft_budget_final_event=build_soft_budget_final_event,
          logger=logger,
        )
        soft_budget_stage = (
          None if soft_budget_action is None else soft_budget_action.stage
        )
        if soft_budget_stage == "abort":
          mark_terminal_interruption(self._request_boundary_stop_reason)
          break
        if soft_budget_stage == "final":
          # The turn now starting is the forced final. On an ordinary turn
          # that is turn_count + 1; on a continuation segment the logical
          # turn is already counted, so the segment itself carries the
          # synthesis reminder and opens the delivery epoch below.
          final_boundary = (
            turn_count - 1 if continuing_provider_segment else turn_count
          )
          last_ordinary_turn = (
            final_boundary
            if last_ordinary_turn is None
            else min(last_ordinary_turn, final_boundary)
          )
        soft_budget_steer_text = (
          soft_budget_steer_notice(soft_budget_action)
          if soft_budget_action is not None and soft_budget_stage == "steer"
          else None
        )
        if not continuing_provider_segment:
          turn_count += 1
        active_delivery_obligation: tuple[str, int, str] | None = None
        if (
          last_ordinary_turn is not None
          and turn_count > last_ordinary_turn
          and not delivery_epoch_forced_final
        ):
          delivery_epoch_active = True
          delivery_epoch_forced_final = True
          self._background_delivery_grace_active = True
        if delivery_epoch_active:
          (
            delivery_grace_credit_limit,
            delivery_grace_credits_granted,
            model_visible_synthesis_credits_granted,
            delivery_turn_compelled,
            metered_delivery_turn,
            obligations,
            active_delivery_obligation,
          ) = self._prepare_delivery_epoch_turn(
            active_delivery_obligation=active_delivery_obligation,
            delivery_epoch_forced_final=delivery_epoch_forced_final,
            delivery_grace_credit_limit=delivery_grace_credit_limit,
            delivery_grace_credits=delivery_grace_credits,
            delivery_grace_credits_granted=(
              delivery_grace_credits_granted
            ),
            delivery_turn_compelled=delivery_turn_compelled,
            model_visible_synthesis_credits_granted=(
              model_visible_synthesis_credits_granted
            ),
            model_visible_tool_result_generation=(
              model_visible_tool_result_generation
            ),
            pending_model_visible_tool_result_ids=(
              pending_model_visible_tool_result_ids
            ),
          )
          if not metered_delivery_turn:
            active_delivery_obligation = None
          elif active_delivery_obligation is not None:
            delivery_grace_credits[
              active_delivery_obligation
            ] -= 1
            if (
              delivery_epoch_forced_final
              and active_delivery_obligation[2] != "synthesis"
            ):
              forced_final_delivery_turns += 1
            logger.info(
              "[%s] Bounded background delivery turn "
              "(obligation=%s generation=%d phase=%s credits=%d/%d)",
              self._sid,
              active_delivery_obligation[0],
              active_delivery_obligation[1],
              active_delivery_obligation[2],
              delivery_grace_credits[
                active_delivery_obligation
              ],
              delivery_grace_credit_limit,
            )
          elif not delivery_epoch_forced_final:
            if not obligations:
              terminal_success_reason = "background_delivery_settled"
              break
            logger.warning(
              "[%s] Bounded background delivery credits exhausted",
              self._sid,
            )
            clean_detach_reason = "error"
            await self._emit_error_event(
              "background_delivery_exhausted: bounded background-result "
              "delivery credits were exhausted before all retained "
              "notifications were acknowledged."
            )
            await self._close_client(client, timeout=5.0)
            return
          # A forced-final turn with no credited obligation left is still a
          # turn: the run keeps working, and the soft-budget ladder owns
          # the abort.
        turn_t0 = time_module.time()
        turn_t0_mono = time_module.monotonic()

        estimate_snapshot = self._log_turn_context_estimate(
          base_kwargs=base_kwargs,
          build_context_warning_log_data=build_context_warning_log_data,
          build_token_estimate_log_data=build_token_estimate_log_data,
          context_limit=context_limit,
          context_warning_pct=context_warning_pct,
          current_messages=current_messages,
          initial_estimate=initial_estimate,
          logger=logger,
          system_text=system_text,
          token_estimate_snapshot=token_estimate_snapshot,
          turn_count=turn_count,
        )

        turn_reminder = turn_reminder_state(
          self._background_task_reminder_text(),
          trust_policy=self._child_trust_reminder(base_kwargs),
          notifications=self._build_notification_reminder(),
          pending_notification_count=self._notification_queue.pending_count,
          max_notifications_per_turn=max_notifications_per_turn,
          delivered=self._notification_delivery_set(),
        )
        # The delivered set for this provider request. Recorded once per
        # outer turn (the inner request-preparation loop re-sends the same
        # reminder unchanged) and acked at the response boundary that saw
        # it (A-M7, T3-I01).
        delivered_notifications: list[TaskNotification] = list(
          turn_reminder.delivered
        )
        delivered_notifications_recorded = False
        pending_notifications_at_render = (
          self._notification_queue.pending_count
        )
        est_for_compaction = _anchored_compaction_estimate(
          int(estimate_snapshot.est_total_tokens),
          last_real_stream_input_tokens,
          last_real_stream_est_tokens,
        )

        turn_usage_before = usage_snapshot(usage_totals)
        turn_cost = 0.0
        portable_compaction_applied = False
        request_scoped_nudge_message: dict[str, Any] | None = None
        delivery_request_nudge_message: dict[str, Any] | None = None
        delivery_request_nudge_recorded = False
        soft_budget_notice_recorded = False
        # A forced-final turn is the settlement turn; one that must
        # retrieve an omitted background result carries its own nudge. The
        # ladder's steer rides the one turn it fired on.
        wrap_up_reminder_text: str | None = (
          self._forced_final_reminder_text
          if delivery_epoch_forced_final
          and (
            active_delivery_obligation is None
            or active_delivery_obligation[2]
            not in {"exact_retrieval", "ack_recovery"}
          )
          else soft_budget_steer_text
        )

        def remove_current_message(target: dict[str, Any] | None) -> None:
          if target is None:
            return
          for index, message in enumerate(current_messages):
            if message is target:
              current_messages.pop(index)
              return
          for index, message in enumerate(current_messages):
            if message == target:
              current_messages.pop(index)
              return


        async def apply_portable_compaction(*, force: bool = False) -> bool:
          nonlocal current_messages
          nonlocal request_scoped_nudge_message
          nonlocal portable_compaction_applied
          nonlocal est_for_compaction
          nonlocal last_real_stream_input_tokens
          nonlocal last_real_stream_est_tokens
          nonlocal estimated_cost
          nonlocal turn_cost
          raw_system = base_kwargs.get("system")
          if isinstance(raw_system, str):
            session_system_prompt: str | None = raw_system
          elif isinstance(raw_system, list):
            parts = [
              str(block.get("text") or "")
              for block in raw_system
              if isinstance(block, dict) and block.get("text")
            ]
            session_system_prompt = "\n".join(parts) if parts else None
          else:
            session_system_prompt = None
          compact_result = await maybe_compact_current_messages(
            current_messages,
            self._compaction_instructions,
            capability_execution=self._capability_execution,
            trigger=effective_compaction_trigger,
            est_total_tokens=est_for_compaction,
            est_static_floor_tokens=int(
              getattr(
                estimate_snapshot,
                "est_static_floor_tokens",
                int(getattr(estimate_snapshot, "est_system_tokens", 0) or 0)
                + int(getattr(estimate_snapshot, "est_tools_tokens", 0) or 0),
              )
            ),
            kernel_locals={
              str(k): str(v)
              for kernel_state in (getattr(getattr(self, "_gateway_session", None), "code_execution_kernels", None) or {}).values()
              for k, v in (getattr(kernel_state, "user_ns_locals", None) or {}).items()
            } or None,
            turn_count=turn_count,
            last_compact_turn=getattr(self, "_portable_compaction_last_turn", None),
            last_compact_failed_turn=None if force else getattr(self, "_portable_compaction_last_failed_turn", None),
            failed_est_at=None if force else getattr(self, "_portable_compaction_failed_est_at", None),
            preserve_tool_result_ids=pending_model_visible_tool_result_ids,
            tools=base_kwargs.get("tools") or [],
            system_prompt=session_system_prompt,
            force=force,
            on_event=self._append,
            session_id=self._credential_session_id(),
          )
          # Each summarising request is its own provider call, priced and
          # published under its own bind, even when its tokens share the
          # following turn's accounting payload.
          for summarize_usage in compact_result.summarize_usages:
            _merge_usage_totals(usage_totals, summarize_usage)
            serving_bind = summarize_usage.get("capability_bind")
            compaction_model = (
              str(serving_bind.get("upstream_model") or upstream_model)
              if isinstance(serving_bind, dict)
              else upstream_model
            )
            compaction_usage_event = self._build_usage_event(
              model=compaction_model,
              usage_totals=summarize_usage,
            )
            estimated_cost += compaction_usage_event.cost_usd
            turn_cost += compaction_usage_event.cost_usd
            await self._call_on_usage(compaction_usage_event)
          if compact_result.applied:
            current_messages = compact_result.messages
            # The anchor's continuation nudge rides this request only.
            if (
              len(current_messages) >= 2
              and current_messages[1] == {"role": "user", "content": CONTINUATION_NUDGE}
            ):
              request_scoped_nudge_message = current_messages[1]
            _discard_unavailable_background_result_acks(
              self,
              available_tool_result_ids=_tool_result_ids(
                current_messages
              ),
            )
            portable_compaction_applied = True
            # Persist the prefix boundary now, not on a later response after
            # the retained results. The existing summary cutoff replays the
            # same suffix even if the next request pauses or fails.
            if self._agent_session_log is not None:
              log_end = await self._agent_session_log.latest_seq_current_strict()
              retained_call_ids = {
                str(block["id"])
                for message in current_messages[1:]
                for block in (
                  message["content"] if isinstance(message.get("content"), list) else []
                )
                if isinstance(block, dict)
                and block.get("type") in {"tool_use", "server_tool_use"}
                and block.get("id")
              }
              assistant_entries, _ = await self._agent_session_log.query_current_strict(
                event_types={"assistant_message"},
                runner_id=self._runner_id,
                before_seq=log_end,
                order="asc",
              )
              retained_seqs = [
                entry.seq
                for entry in assistant_entries
                if entry.event.get("role") == self._role
                and entry.event.get("sub_agent_id") == self._sub_agent_id
                and any(
                  isinstance(block, dict)
                  and block.get("type") in {"tool_use", "server_tool_use"}
                  and block.get("id") in retained_call_ids
                  for block in entry.event.get("content_blocks", [])
                )
              ]
              await self._append_durable_event({
                "type": "summary",
                "summary_kind": "portable_compaction",
                "covers": {"from_seq": 1, "to_seq": min(retained_seqs, default=log_end + 1) - 1},
                "text": (compact_result.anchor_block or {}).get("content", ""),
                "source_model": upstream_model,
                "source_provider": self._provider.name,
                # The call whose reply became the anchor; an earlier
                # attempt in the same compaction is listed beside it.
                "usage": dict(compact_result.summarize_usages[-1]) if compact_result.summarize_usages else {},
                **(
                  {"earlier_attempt_usages": [dict(usage) for usage in compact_result.summarize_usages[:-1]]}
                  if len(compact_result.summarize_usages) > 1 else {}
                ),
              })
            est_for_compaction = compact_result.est_after
            self._portable_compaction_last_turn = turn_count
            self._portable_compaction_last_failed_turn = None
            self._portable_compaction_failed_est_at = None
            self._append({
              "type": "compaction",
              "chars": compact_result.summary_chars,
            })
            logger.info(
              "[%s] Portable compaction applied | turn=%d force=%s est_before=%d est_after=%d summary_chars=%d real=%s",
              self._sid,
              turn_count,
              force,
              compact_result.est_before,
              compact_result.est_after,
              compact_result.summary_chars,
              last_real_stream_input_tokens if last_real_stream_input_tokens is not None else "n/a",
            )
            last_real_stream_input_tokens = None
            last_real_stream_est_tokens = None
            return True
          if compact_result.reason == "summary_too_short":
            self._portable_compaction_failed_est_at = compact_result.est_before
            self._portable_compaction_last_failed_turn = turn_count
          if (
            compact_result.reason == "insufficient_gain"
            and est_for_compaction >= int(effective_compaction_trigger or 0)
            and not getattr(self, "_portable_compaction_floor_warned", False)
          ):
            self._portable_compaction_floor_warned = True
            logger.warning(
              "[%s] portable_compaction_floor | est=%d trigger=%d compressible_below=%d",
              self._sid,
              est_for_compaction,
              int(effective_compaction_trigger or 0),
              MIN_COMPACT_GAIN_TOKENS,
            )
          if compact_result.reason not in {"below_trigger", "native_model", "disabled", "disabled_by_env"}:
            logger.info(
              "[%s] Portable compaction skipped | turn=%d force=%s reason=%s est=%d real=%s",
              self._sid,
              turn_count,
              force,
              compact_result.reason,
              compact_result.est_before,
              last_real_stream_input_tokens if last_real_stream_input_tokens is not None else "n/a",
            )
          return False

        if effective_compaction_trigger is not None and not native_compaction:
          await apply_portable_compaction()

        if (
          effective_compaction_trigger is not None
          and not native_compaction
          and current_messages
          and _is_anchor_only_compaction_message(current_messages[-1])
        ):
          request_scoped_nudge_message = user_turn_message(CONTINUATION_NUDGE)
          current_messages.append(request_scoped_nudge_message)

        reactive_retry_attempted = False
        request_tool_result_ids: set[str] = set()
        while True:
          usage_before_stream = usage_snapshot(usage_totals)
          request_preparation = await self._prepare_provider_request(
            active_delivery_obligation=active_delivery_obligation,
            base_kwargs=base_kwargs,
            build_context_pressure_reminder=build_context_pressure_reminder,
            build_runtime_guard_event=build_runtime_guard_event,
            context_limit=context_limit,
            context_pressure_reminder_decision=(
              context_pressure_reminder_decision
            ),
            current_messages=current_messages,
            delivered_notifications=delivered_notifications,
            delivered_notifications_recorded=(
              delivered_notifications_recorded
            ),
            delivery_request_nudge_message=delivery_request_nudge_message,
            delivery_request_nudge_recorded=(
              delivery_request_nudge_recorded
            ),
            wrap_up_reminder_text=wrap_up_reminder_text,
            logger=logger,
            max_tokens=max_tokens,
            last_ordinary_turn=last_ordinary_turn,
            pending_notifications_at_render=(
              pending_notifications_at_render
            ),
            system_prompt=system_prompt,
            system_prompt_estimate_text=system_prompt_estimate_text,
            token_estimate_snapshot=token_estimate_snapshot,
            turn_count=turn_count,
            turn_reminder=turn_reminder,
            user_turn_message=user_turn_message,
          )
          (
            last_ordinary_turn,
            wrap_up_reminder_text,
            delivery_request_nudge_message,
            turn_system_prompt,
            request_reminders,
            delivered_notifications_recorded,
            delivery_request_nudge_recorded,
            request_est_input_tokens,
          ) = request_preparation
          if soft_budget_action is not None and not soft_budget_notice_recorded:
            build_budget_event = (
              build_soft_budget_final_event
              if soft_budget_action.stage == "final"
              else build_soft_budget_steer_event
            )
            await self._append_durable_event({
              **build_budget_event(
                soft_budget_action.kind,
                soft_budget_action.observed,
                soft_budget_action.threshold,
              ),
              "notice": wrap_up_reminder_text,
            })
            soft_budget_notice_recorded = True
          request_tool_result_ids = _tool_result_ids(current_messages)
          turn_text_transform = next_turn_text_transform
          turn_result = await self._stream_turn(
            client=client,
            config=config,
            model_info=model_info,
            system_prompt=turn_system_prompt,
            # The tail reminders ride after the history for this request only
            # (``_stream_turn`` appends them after normalizing), so the system
            # prompt and the durable history stay byte-stable; aged results are
            # likewise swapped for their stubs in the request only
            # (``tool_result_aging``), and the prefix boundary is read from the
            # history the request sends.
            current_messages=_request_messages_aged(
              current_messages,
              self._containment,
              self._tool_result_aging_stubs,
            ),
            request_reminders=request_reminders,
            base_kwargs=base_kwargs,
            max_tokens=max_tokens,
            turn_count=turn_count,
            turn_t0=turn_t0,
            turn_t0_mono=turn_t0_mono,
            system_chars=system_chars,
            tools_chars=tools_chars,
            usage_totals=usage_totals,
            text_transform=turn_text_transform,
          )
          # A model_fallback hop inside the stream turn rebinds the runner:
          # the serving model's facts bill this request and shape the next.
          upstream_model = self._capability_execution.bind.upstream_model
          model_info = self._provider.get_model_info(upstream_model)
          max_tokens = select_run_max_tokens(
            config,
            model_info=model_info,
          ).value
          effective_compaction_trigger = effective_compaction_trigger_fn(
            self._compaction_trigger, model_info, containment,
          )
          native_compaction = model_info.supports_native_compaction
          context_limit = model_context_window(model_info, containment)
          remove_current_message(request_scoped_nudge_message)
          request_scoped_nudge_message = None
          remove_current_message(delivery_request_nudge_message)
          delivery_request_nudge_message = None
          if turn_result is None:
            # _stream_turn emitted its error event before returning None.
            clean_detach_reason = "error"
            return
          is_ctx_failure = (
            turn_result.is_context_length
            if isinstance(turn_result, StreamTurnFailure)
            else (
              turn_result[1].stop_reason == "context_window_exceeded"
              and not turn_result[1].tool_uses
            )
          )
          retried_compact, client, pre_retry_cost, next_usage_before = await _try_reactive_compaction_retry(
            self,
            client=client if isinstance(turn_result, StreamTurnFailure) else turn_result[0],
            config=config,
            apply_portable_compaction=apply_portable_compaction,
            is_context_window=is_ctx_failure,
            reactive_retry_attempted=reactive_retry_attempted,
            portable_compaction_applied=portable_compaction_applied,
            effective_compaction_trigger=effective_compaction_trigger,
            native_compaction=native_compaction,
            settle_stream_usage=not isinstance(turn_result, StreamTurnFailure),
            upstream_model=upstream_model,
            usage_before_stream=usage_before_stream,
            usage_totals=usage_totals,
            usage_delta_state_fn=usage_delta_state,
          )
          estimated_cost += pre_retry_cost
          turn_cost += pre_retry_cost
          if next_usage_before is not None:
            usage_before_stream = next_usage_before
          if is_ctx_failure:
            reactive_retry_attempted = True
          if retried_compact:
            continue
          if isinstance(turn_result, StreamTurnFailure):
            clean_detach_reason = "error"
            await self._emit_error_event(turn_result.formatted_error)
            await self._close_client(client, timeout=5.0)
            return
          break
        if getattr(self, "_request_boundary_stop_reason", None) == "commercial_budget_reached":
          mark_terminal_interruption("commercial_budget_reached")
          break

        client, turn = turn_result
        next_turn_text_transform = _settle_held_repair_turn(
          self, turn, turn_text_transform, logger=logger, turn_count=turn_count,
        )
        durable_assistant_projection = sanitize_tool_event(
          {
            "type": "assistant_message",
            "content_blocks": _assistant_content_blocks_for_persistence(
              self._dispatcher,
              turn.content_blocks,
            ),
          },
          sink="durable_event",
          boundary=getattr(self, "_secret_boundary", None),
        )
        durable_assistant_content_blocks = list(
          durable_assistant_projection.get("content_blocks") or []
        )
        assistant_projection = sanitize_tool_event(
          {
            "type": "assistant_message",
            "content_blocks": turn.content_blocks,
          },
          sink="model_history",
          boundary=getattr(self, "_secret_boundary", None),
        )
        turn.content_blocks = list(
          assistant_projection.get("content_blocks") or []
        )
        base_kwargs["_request_advertised_tool_names"] = (
          getattr(turn, "advertised_tool_names", None)
        )

        turn_usage_state = usage_delta_state(turn_usage_before, usage_totals)
        turn_usage = turn_usage_state.usage
        stream_usage_state = usage_delta_state(usage_before_stream, usage_totals)
        stream_usage = stream_usage_state.usage
        real_stream_input = turn.request_input_tokens
        last_real_stream_input_tokens = real_stream_input
        last_real_stream_est_tokens = int(request_est_input_tokens)
        if stream_usage_state.has_tokens:
          stream_usage_event = self._build_usage_event(
            model=upstream_model, usage_totals=stream_usage,
          )
          estimated_cost += stream_usage_event.cost_usd
          turn_cost += stream_usage_event.cost_usd
          await self._call_on_usage(stream_usage_event)
        turn_usage_payload = turn_usage_payload_fn(turn_usage)
        if turn_usage_state.has_tokens:
          turn_usage_payload = turn_usage_payload_fn(turn_usage, estimated_cost=turn_cost)
        assistant_message_persisted = False
        persisted_segment_ordinal = logical_response_segment_ordinal

        async def persist_assistant_message_once() -> int:
          nonlocal assistant_message_persisted
          nonlocal persisted_segment_ordinal
          nonlocal logical_response_segment_ordinal
          nonlocal logical_response_previous_event_seq
          if assistant_message_persisted:
            return persisted_segment_ordinal
          persisted_segment_ordinal = logical_response_segment_ordinal
          workflow_output_attachments = (
            list(self._pending_workflow_output_attachments.values())
            if (
              not turn.tool_uses
              and turn.stop_reason == "end_turn"
            )
            else None
          )
          entry = await self._append_assistant_message_event(
            content_blocks=durable_assistant_content_blocks,
            stop_reason=turn.stop_reason,
            stop_details=turn.stop_details,
            model=upstream_model,
            usage=turn_usage_payload,
            parent_messages=list(pending_parent_message_acks.values()),
            consumer_turn=turn_count,
            logical_response_id=ensure_logical_response_id(),
            logical_response_segment_ordinal=(
              logical_response_segment_ordinal
            ),
            continued_from_assistant_message_seq=(
              logical_response_previous_event_seq
            ),
            workflow_output_attachments=workflow_output_attachments,
          )
          assistant_message_persisted = True
          if (
            turn.stop_reason == "max_tokens"
            and not bool(turn.tool_uses)
            and entry is not None
          ):
            logical_response_previous_event_seq = entry.seq
            logical_response_segment_ordinal += 1
          else:
            reset_logical_response_lineage()
          if pending_parent_message_acks:
            await self._acknowledge_parent_messages_consumed(
              list(pending_parent_message_acks.values()),
              consumer_turn=turn_count,
            )
            pending_parent_message_acks.clear()
          if (
            turn.stop_reason in {"end_turn", "refusal"}
            or bool(turn.tool_uses)
          ):
            pending_model_visible_tool_result_ids.difference_update(
              request_tool_result_ids
            )
            _acknowledge_consumed_background_results(
              self,
              consumed_tool_result_ids=request_tool_result_ids,
            )
          return persisted_segment_ordinal

        # Point-in-time context measurements of the last submitted request,
        # beside, not inside, the usage counters (usage payloads are summed
        # across turns and include any compaction call).
        self._append({
          **build_turn_complete_event(
            turn=turn_count,
            usage=turn_usage_payload,
            upstream_model=upstream_model,
          ),
          "est_input_tokens": request_est_input_tokens,
          "request_input_tokens": real_stream_input,
          "context_window": context_limit,
        })
        # Measurement only (``session_recap.CONTEXT_COMPOSITION_FIELDS``):
        # what this request carried, per disclosure layer. Counters, not names;
        # the names are already in the log's tool events.
        self._record_context_composition(
          turn, turn_count, turn_system_prompt, request_reminders, base_kwargs,
          system_chars,
        )
        self._append_tool_calls_planned(turn, turn_count)

        turn_log_summary = stream_turn_log_summary(
          turn,
          turn_started_at=turn_t0,
          now=time_module.time(),
        )

        logger.info(
          "[%s] Turn %d complete | %.1fs | TTFT=%.2fs | text=%d chars | tools=%s | stop=%s | response=%s",
          self._sid,
          turn_count,
          turn_log_summary.elapsed_s,
          turn_log_summary.ttft_s if turn_log_summary.ttft_s is not None else -1,
          turn_log_summary.text_chars,
          turn_log_summary.tool_names or "none",
          turn.stop_reason,
          turn_log_summary.text_preview or "(none)",
          extra={
            "data": build_turn_complete_log_data(
              session_id=self._sid,
              turn=turn_count,
              elapsed_s=turn_log_summary.elapsed_s,
              ttft_s=turn_log_summary.ttft_s,
              text_chars=turn_log_summary.text_chars,
              tools=turn_log_summary.tool_names,
              stop_reason=turn.stop_reason,
            )
          },
        )

        cost_progress = budget_cost_progress(
          self._cost_accumulator,
          running_total=estimated_cost,
          last_reported_cost=self._last_reported_cost,
        )
        self._last_reported_cost = cost_progress.last_reported_cost

        if await self._emit_turn_terminal_error(
          turn, after_compaction=portable_compaction_applied,
        ):
          clean_detach_reason = "error"
          await self._close_client(client, timeout=5.0)
          return

        if turn.tool_uses and self._operator_pause_requested():
          await persist_assistant_message_once()
          logger.info("[%s] Operator pause requested after turn; stopping before tool dispatch", self._sid)
          mark_terminal_interruption("operator_pause")
          await self._emit_operator_pause_event("after_turn_before_tools")
          break

        if not turn.tool_uses:
          no_tool_turn = await self._handle_no_tool_turn(
            assistant_turn_message=assistant_turn_message,
            background_tasks_completed_user_message=(
              background_tasks_completed_user_message
            ),
            build_runtime_guard_event=build_runtime_guard_event,
            current_messages=current_messages,
            delivered_notifications=delivered_notifications,
            delivery_epoch_active=delivery_epoch_active,
            delivery_epoch_forced_final=delivery_epoch_forced_final,
            delivery_turn_compelled=delivery_turn_compelled,
            is_child_logical_response=is_child_logical_response,
            learning_real_final_response=learning_real_final_response,
            logger=logger,
            mark_terminal_interruption=mark_terminal_interruption,
            max_tokens_continuation_pending=max_tokens_continuation_pending,
            max_tokens_continuations=max_tokens_continuations,
            max_tokens_nudge=max_tokens_nudge,
            last_ordinary_turn=last_ordinary_turn,
            no_tool_use_turn_outcome=no_tool_use_turn_outcome,
            persist_assistant_message_once=persist_assistant_message_once,
            task_state_cls=task_state_cls,
            terminal_failure=terminal_failure,
            terminal_success_reason=terminal_success_reason,
            todo_state=todo_state,
            turn=turn,
            turn_count=turn_count,
            unread_handle_reminded_task_ids=unread_handle_reminded_task_ids,
            upstream_model=upstream_model,
            user_turn_message=user_turn_message,
            final_answer_check_performed=final_answer_check_performed,
            terminal_door_reminder_performed=terminal_door_reminder_performed,
            next_turn_text_transform=next_turn_text_transform,
            continued_answer_text=continued_answer_text,
          )
          delivery_epoch_active = no_tool_turn.delivery_epoch_active
          delivery_turn_compelled = no_tool_turn.delivery_turn_compelled
          delivered_notifications = no_tool_turn.delivered_notifications
          learning_real_final_response = (
            no_tool_turn.learning_real_final_response
          )
          max_tokens_continuation_pending = (
            no_tool_turn.max_tokens_continuation_pending
          )
          max_tokens_continuations = no_tool_turn.max_tokens_continuations
          terminal_failure = no_tool_turn.terminal_failure
          terminal_success_reason = no_tool_turn.terminal_success_reason
          final_answer_check_performed = (
            no_tool_turn.final_answer_check_performed
          )
          terminal_door_reminder_performed = (
            no_tool_turn.terminal_door_reminder_performed
          )
          next_turn_text_transform = no_tool_turn.next_turn_text_transform
          continued_answer_text = no_tool_turn.continued_answer_text
          if no_tool_turn.action == "continue":
            continue
          break

        await persist_assistant_message_once()
        # Same boundary that acknowledges consumed background results: the
        # model answered the request that rendered these notifications, so
        # ack before the tool batch runs. A batch ending in
        # `stop_after_tool_results_reason` can then no
        # longer strand what the model already saw (A-M7, CUR-E2E-04).
        if delivered_notifications:
          self._ack_delivered_notifications(delivered_notifications)
          delivered_notifications = []
        learning_tool_calling_iters += 1
        current_messages.append(
          assistant_turn_message(
            turn.content_blocks,
            provider=self._provider.name,
            model=upstream_model,
            stop_reason=turn.stop_reason,
          )
        )
        self._capture_mid_turn_fork_handoff(
          current_messages=current_messages,
          logger=logger,
          turn=turn,
        )

        tool_loop = await execute_tool_use_loop(
          turn.tool_uses,
          base_kwargs=base_kwargs,
          sub_agent_semaphore=self._sub_agent_semaphore,
          effective_excluded_tools=self._effective_excluded_tools,
          execute_single_tool=self._execute_single_tool,
          gather_fn=gather_fn,
          batch_error=sub_agent_batch_error,
          make_error_result=self._make_error_result,
          model_visible_extra_blocks=model_visible_extra_blocks,
          on_exception=lambda exc: logger.warning(
            "[%s] run_agent gather exception | exception_type=%s",
            self._sid,
            type(exc).__name__,
          ),
          should_stop_after_tool_result=lambda: bool(
            getattr(self, "_stop_after_tool_results_reason", None)
          ),
        )
        tools_used.extend(tool_loop.tools_used)
        if tool_loop.tool_results_content or tool_loop.approval_park is None:
          current_messages.append(user_turn_message(tool_loop.tool_results_content))
        completion_contract_error = _agent_completion_contract_error(
          tool_uses=turn.tool_uses,
          tool_result_blocks=tool_loop.tool_results_content,
        )
        if completion_contract_error is not None:
          terminal_failure = (
            "agent_completion_contract_invalid",
            completion_contract_error,
          )
          break
        if todo_state is not None:
          todo_state.note_tool_call()
        model_visible_tool_result_ids = {
          str(block["tool_use_id"])
          for block in tool_loop.tool_results_content
          if (
            isinstance(block, dict)
            and isinstance(block.get("tool_use_id"), str)
            and block["tool_use_id"]
          )
        }
        if model_visible_tool_result_ids:
          model_visible_tool_result_generation += 1
          pending_model_visible_tool_result_ids.update(
            model_visible_tool_result_ids
          )

        self._approval_park = tool_loop.approval_park
        tool_turn = await self._finish_tool_turn(
          background_tasks_completed_user_message=(
            background_tasks_completed_user_message
          ),
          build_runtime_guard_event=build_runtime_guard_event,
          current_messages=current_messages,
          delivery_epoch_active=delivery_epoch_active,
          delivery_epoch_forced_final=delivery_epoch_forced_final,
          delivery_turn_compelled=delivery_turn_compelled,
          logger=logger,
          mark_terminal_interruption=mark_terminal_interruption,
          last_ordinary_turn=last_ordinary_turn,
          model_visible_tool_result_ids=model_visible_tool_result_ids,
          pending_model_visible_tool_result_ids=(
            pending_model_visible_tool_result_ids
          ),
          task_state_cls=task_state_cls,
          terminal_failure=terminal_failure,
          tool_result_blocks=tool_loop.tool_results_content,
          terminal_success_reason=terminal_success_reason,
          todo_state=todo_state,
          turn=turn,
          turn_count=turn_count,
          unread_handle_reminded_task_ids=unread_handle_reminded_task_ids,
          user_turn_message=user_turn_message,
        )
        delivery_epoch_active = tool_turn.delivery_epoch_active
        delivery_turn_compelled = tool_turn.delivery_turn_compelled
        terminal_failure = tool_turn.terminal_failure
        terminal_success_reason = tool_turn.terminal_success_reason
        self._approval_park = tool_turn.approval_park
        if tool_turn.action == "continue":
          continue
        break
      if self._approval_park is None:
        self._approval_park = await self._open_descendant_approval_park(
          task_state_cls
        )
      if self._approval_park is not None:
        self._terminal_closure_event = build_stream_complete_event(
          usage_totals=usage_totals,
          estimated_cost=estimated_cost,
          est_system_tokens=initial_estimate.est_system_tokens,
          est_tools_tokens=initial_estimate.est_tools_tokens,
          terminal_disposition="awaiting_approval",
        )
        clean_detach_reason = "awaiting_approval"
        return
      self._background_delivery_grace_active = True
      if terminal_failure is not None:
        await emit_terminal_failure(*terminal_failure)
        return
      if (
        (terminal_success_reason is None)
        == (terminal_interruption_reason is None)
      ):
        await emit_terminal_failure(
          "terminal_outcome_unproven",
          "terminal_outcome_unproven: run loop reached terminal settlement "
          "without exactly one successful or interrupted disposition.",
        )
        return
      if (
        terminal_success_reason is not None
        and pending_model_visible_tool_result_ids
      ):
        await emit_terminal_failure(
          "model_visible_tool_results_uncommitted",
          "model_visible_tool_results_uncommitted: successful completion "
          "was refused before the provider committed the latest tool "
          "results.",
        )
        return

      await self._prepare_terminal_run(
        terminal_assistant_turn_message=terminal_assistant_turn_message,
        build_chat_done_log_data=build_chat_done_log_data,
        build_stream_complete_event=build_stream_complete_event,
        todo_measurements=(
          todo_state.measurements() if todo_state is not None else None
        ),
        chat_t0=chat_t0,
        client=client,
        current_messages=current_messages,
        emit_terminal_failure=emit_terminal_failure,
        initial_estimate=initial_estimate,
        logger=logger,
        terminal_interruption_reason=terminal_interruption_reason,
        terminal_success_reason=terminal_success_reason,
        time_module=time_module,
        tools_used=tools_used,
        turn_count=turn_count,
        estimated_cost=estimated_cost,
        usage_cache_status=usage_cache_status,
        usage_totals=usage_totals,
      )
    except cancelled_error as exc:
      was_cancelled = True
      run_error = exc
    except BaseException as exc:
      run_error = exc
    finally:
      await self._finalize_run(
        clean_detach_reason=clean_detach_reason,
        learning_real_final_response=learning_real_final_response,
        learning_receipt_delivery=learning_receipt_delivery,
        learning_tool_calling_iters=learning_tool_calling_iters,
        logger=logger,
        run_error=run_error,
        session_drain_state=session_drain_state,
        task_state_cls=task_state_cls,
        terminal_success_reason=terminal_success_reason,
        time_module=time_module,
        was_cancelled=was_cancelled,
      )

  async def _open_descendant_approval_park(
    self,
    task_state_cls: Any,
  ) -> Any | None:
    """Project an open parked descendant's ``ApprovalPark`` onto its owner run."""
    from .approval_route import (
      route_parks_owner_on_child_park,
      session_approval_route,
    )
    from .tool_dispatcher_approval_lifecycle import ApprovalPark

    if not route_parks_owner_on_child_park(
      session_approval_route(self._gateway_session)
    ):
      return None
    open_entries = [
      entry
      for entry in self._task_registry.list_tasks(
        state=task_state_cls.AWAITING_APPROVAL
      )
      if not self._resumed_task_ids_from_registry(entry.task_id)
    ]
    if not open_entries:
      return None
    for entry in open_entries:
      in_memory = getattr(entry, "_approval_park", None)
      if isinstance(in_memory, ApprovalPark):
        return in_memory
    durable_log = self._agent_session_log
    if durable_log is None:
      return None
    reg_events, _ = await durable_log.query(
      event_types={"task_registered"}, order="desc",
    )
    sub_sid_by_task: dict[str, str] = {}
    for reg_entry in reg_events:
      reg_ev = reg_entry.event
      tid = reg_ev.get("task_id")
      sid = reg_ev.get("sub_agent_id")
      if isinstance(tid, str) and tid and isinstance(sid, str) and sid:
        sub_sid_by_task.setdefault(tid, sid)
    park_events, _ = await durable_log.query(
      event_types={"stream_complete"}, order="desc",
    )
    for entry in open_entries:
      sub_agent_id = (
        entry.metadata.get("sub_agent_id")
        if isinstance(entry.metadata, dict)
        else None
      ) or sub_sid_by_task.get(entry.task_id)
      for log_entry in park_events:
        ev = log_entry.event
        if ev.get("terminal_disposition") != "awaiting_approval":
          continue
        if (
          (isinstance(sub_agent_id, str) and ev.get("sub_agent_id") == sub_agent_id)
          or ev.get("job_id") == entry.task_id
        ):
          job_id = ev.get("job_id")
          approval_id = ev.get("approval_id")
          original_call_id = ev.get("original_tool_call_id")
          if (
            isinstance(job_id, str) and job_id
            and isinstance(approval_id, str) and approval_id
            and isinstance(original_call_id, str) and original_call_id
          ):
            return ApprovalPark(
              job_id=job_id,
              original_tool_call_id=original_call_id,
              approval_id=approval_id,
              nonce="",
            )
    return None
