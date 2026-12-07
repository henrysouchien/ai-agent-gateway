from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Literal, Optional, Protocol, runtime_checkable
from uuid import UUID

from agent_workflow_contracts.models import SelectionPresetProvenance, SelectionProvenance
from fastapi import FastAPI, HTTPException


from .admission import root_preset_layer
from .agent_session_log import _atomic_write_sidecar
from .approval_subsystem import build_runtime_approval_subsystem
from model_authority.binding import (
  AuthContext,
  CapabilityId,
  CapabilityResolutionError,
  CredentialHandle,
  ModelSelectionIntent,
  catalogue_rates,
  eligible_model_choices,
  resolve_capability_model,
  role_catalogue,
  saved_preference_ineligibility,
)
from model_authority.capabilities import CAPABILITY_IDS, SESSION_DRIVER_CAPABILITY
from model_authority.current import RATE_TABLES
from hank_model_transport.capability_execution import CapabilityExecutionResolver, preset_role_map
from hank_model_transport.user_provider_keys import (
  ResolveContext, USER_KEY_PROVIDERS, UserKeyMissing, UserProviderKeyError, installed_user_key_pools,
  parse_user_key_handle_id, user_key_handle_id,
)
from .commercial_work_start import MeteredSeat
from .control_run_lifecycle import coerce_control_run_state
from model_authority.capabilities import GATEWAY_EXECUTED_CAPABILITY_IDS
from model_authority.registry import ProductModelRegistry
from model_authority.selection import ProductModelSelectionPolicy, TierDefault, capture_selection_snapshot
from .model_preferences import ModelPreferenceStore
from .event_adapter import adapt_event
from .event_log import EventLog, TERMINAL_EVENT_TYPES, UserEventBus, log_has_terminal
from .events import DEFAULT_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS
from .product_config import gateway_product_id
from .runner_introspection import exception_traceback_already_logged
from .runner_background_lifecycle import (
  RosterAmbiguous,
  RunnerBackgroundLifecycleMixin,
  SessionBackgroundRuntime,
  StrictBackgroundTaskDrainUnavailable,
  ensure_session_background_runtime,
  get_session_background_runtime,
)
from .task_registry import TaskEntry, TaskRegistry, TaskState
from .session import (
  GatewaySession,
  SessionStore,
  SessionStream,
  SlotAttached,
  SlotBusy,
  SlotLost,
  SlotRefused,
  SlotReservedOutcome,
  SlotReserveOutcome,
  StreamSubscriber,
  TurnKind,
  bind_session_capability_selections,
  session_owner_user_id,
)
from .single_user_policy import pin_approval_settings, tenant_approval_settings
from .session_recap import emit_recap_then_terminal
from .selected_content import SelectedContentAdmission
from . import server_chat_stream_core as _chat_stream_core
from . import server_chat_transcripts as _chat_transcripts
from .tool_dispatcher_approval_lifecycle import ApprovalPark
from .tool_redaction import get_audit_hmac_secret, redact_tool_input as default_redact_tool_input
from .ui_blocks_run import (
  UiBlocksRunContext,
  UiBlocksRunRegistry,
  activate_ui_blocks_run,
  reset_ui_blocks_run,
)
from .server_artifact_helpers import _json_dumps, _model_to_dict
from .server_models import (
  BuildChatRuntime,
  BuildRunner,
  CapabilityChoice,
  CapabilityChoiceNotice,
  CapabilityChoiceResponse,
  CapabilityChoiceSelection,
  CapabilityRoleChoice,
  CapabilitySelection,
  ChatRequest,
  ChatRuntime,
  ChatTurnInputs,
  ChatTurnResult,
  GatewayServerConfig,
  MaterializedCredential,
  PreparedChatTurn,
  ServiceAuthConfigResolver,
  _ACTIVE_TURN_GRACE_SECONDS,
  _ACTIVE_TURN_SETTLE_WAIT_SECONDS,
  _STREAM_SUBSCRIBER_DONE,
  _STREAM_SUBSCRIBER_KEEPALIVE_SECONDS,
  _STREAM_SUBSCRIBER_QUEUE_MAX,
  _build_runner_with_started_at,
  call_build_chat_runtime,
  _resolve_chat_profile_name,
  log,
)
from .channel_profile_policy import require_profile_permitted_on_channel
from .named_refusal import NamedRefusal

def _drain_result_queue(queue: Optional[asyncio.Queue]) -> None:
  if queue is None:
    return
  while True:
    try:
      queue.get_nowait()
    except asyncio.QueueEmpty:
      break


def _now_iso() -> str:
  return _chat_transcripts._now_iso()


def _sidecar_slug(value: str | None) -> str | None:
  return _chat_transcripts._sidecar_slug(value)


def _maybe_write_chat_log_meta(
  transcript_dir: Path,
  session_id: str,
  *,
  user_id: str | None,
  channel: str | None,
) -> None:
  return _chat_transcripts._maybe_write_chat_log_meta(
    transcript_dir,
    session_id,
    user_id=user_id,
    channel=channel,
    atomic_write_sidecar=_atomic_write_sidecar,
    now_iso=_now_iso,
    product_id_resolver=gateway_product_id,
    sidecar_slug=_sidecar_slug,
  )


def _write_transcript(
  transcript_dir: Optional[Path],
  session_id: str,
  entry: Dict[str, Any],
  *,
  user_id: str | None = None,
  channel: str | None = None,
) -> bool:
  return _chat_transcripts._write_transcript(
    transcript_dir,
    session_id,
    entry,
    user_id=user_id,
    channel=channel,
    write_chat_log_meta=_maybe_write_chat_log_meta,
    warn=log.warning,
  )


async def _write_transcript_async(
  transcript_dir: Optional[Path],
  session_id: str,
  entry: Dict[str, Any],
  *,
  user_id: str | None = None,
  channel: str | None = None,
  write_transcript: Callable[..., Any] | None = None,
) -> bool:
  return await _chat_transcripts._write_transcript_async(
    transcript_dir,
    session_id,
    entry,
    user_id=user_id,
    channel=channel,
    write_transcript=write_transcript,
    write_chat_log_meta=_maybe_write_chat_log_meta,
    warn=log.warning,
  )


def _write_turn_transcript_entry(
  active_turn: SessionStream,
  seq: int,
  event: Dict[str, Any],
  *,
  transcript_dir: Optional[Path],
  session_id: str,
  user_id: str | None,
  channel: str | None,
) -> bool:
  return _chat_transcripts._write_turn_transcript_entry(
    active_turn,
    seq,
    event,
    transcript_dir=transcript_dir,
    session_id=session_id,
    user_id=user_id,
    channel=channel,
    write_transcript=_write_transcript,
  )


async def _write_turn_transcript_entries_async(
  active_turn: SessionStream,
  seq_events: Sequence[tuple[int, Dict[str, Any]]],
  *,
  transcript_dir: Optional[Path],
  session_id: str,
  user_id: str | None,
  channel: str | None,
  write_transcript: Callable[..., Any] | None = None,
) -> bool:
  return await _chat_transcripts._write_turn_transcript_entries_async(
    active_turn,
    seq_events,
    transcript_dir=transcript_dir,
    session_id=session_id,
    user_id=user_id,
    channel=channel,
    write_transcript=write_transcript,
    write_chat_log_meta=_maybe_write_chat_log_meta,
    warn=log.warning,
  )


async def _catch_up_turn_transcript_async(
  active_turn: SessionStream,
  event_log: EventLog,
  *,
  transcript_dir: Optional[Path],
  session_id: str,
  user_id: str | None,
  channel: str | None,
  write_transcript: Callable[..., Any] | None = None,
) -> bool:
  return await _chat_transcripts._catch_up_turn_transcript_async(
    active_turn,
    event_log,
    transcript_dir=transcript_dir,
    session_id=session_id,
    user_id=user_id,
    channel=channel,
    event_for_wire_fn=_event_for_wire,
    write_transcript=write_transcript,
    write_chat_log_meta=_maybe_write_chat_log_meta,
    warn=log.warning,
  )


def _cleanup_old_transcripts(
  transcript_dir: Optional[Path],
  retention_days: int,
  *,
  now: float | None = None,
) -> int:
  return _chat_transcripts._cleanup_old_transcripts(transcript_dir, retention_days, now=now)


def _compute_session_recap_payload(
  session: GatewaySession,
  active_turn: SessionStream,
  *,
  trigger: str,
) -> Dict[str, Any]:
  return _chat_transcripts._compute_session_recap_payload(session, active_turn, trigger=trigger)


def _read_session_transcript_events(
  transcript_dir: Optional[Path],
  session_id: str,
) -> list[Dict[str, Any]]:
  return _chat_transcripts._read_session_transcript_events(transcript_dir, session_id)


def _compute_cumulative_session_recap_payload(
  session: GatewaySession,
  active_turn: SessionStream | None,
  transcript_dir: Optional[Path],
  *,
  trigger: str,
) -> Dict[str, Any]:
  return _chat_transcripts._compute_cumulative_session_recap_payload(
    session,
    active_turn,
    transcript_dir,
    trigger=trigger,
    event_for_wire=_event_for_wire,
  )


def _redact_tool_input_for_event(tool_name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
  try:
    return default_redact_tool_input(
      tool_name,
      tool_input,
      deployment_secret=get_audit_hmac_secret(),
    )
  except Exception:
    from .secret_boundary import sanitization_failure_tool_input

    return sanitization_failure_tool_input()


async def _cleanup_sessions_loop(
  session_store: SessionStore,
  *,
  transcript_dir: Optional[Path] = None,
  transcript_retention_days: int = 0,
) -> None:
  while True:
    await asyncio.sleep(300)
    try:
      _cleanup_old_transcripts(transcript_dir, transcript_retention_days)
    except Exception:
      log.warning("Transcript retention cleanup failed", exc_info=True)


async def _maybe_await(callback: Optional[Callable[..., Any]]) -> None:
  if callback is None:
    return
  result = callback()
  if inspect.isawaitable(result):
    await result


def _close_turn_stream(active_turn: SessionStream) -> None:
  """Close a turn's stream on slot finish: terminal if missing, close log, release lease."""

  _chat_stream_core.cancel_client_disconnect(active_turn)
  event_log = active_turn.event_log
  if not log_has_terminal(event_log):
    if not any(entry.event.get("type") == "interrupted" for entry in event_log.entries):
      event_log.append({"type": "interrupted", "reason": "turn_cancelled"})
    event_log.append({
      "type": "stream_complete",
      "terminal_disposition": "interrupted",
      "reason": "turn_cancelled",
    })
  if not event_log.closed:
    event_log.close()
  _release_turn_research_file_activity(active_turn, None)


def _bind_turn_research_file_activity(active_turn: SessionStream, runner: Any) -> None:
  """Transfer the turn's research file activity lease to the runner that runs it."""

  research_file_activity_lease = active_turn.research_file_activity_lease
  if research_file_activity_lease is None:
    return
  bind_research_file_activity = getattr(
    runner,
    "bind_research_file_activity_lease",
    None,
  )
  if not callable(bind_research_file_activity):
    raise RuntimeError(
      "chat runner cannot own research file activity"
    )
  bind_research_file_activity(research_file_activity_lease)
  active_turn.research_file_activity_lease = None


def _release_turn_research_file_activity(active_turn: SessionStream, runner: Any | None) -> None:
  """Release the turn's research file activity: the runner's bound lease, or one never bound."""

  release_bound_activity = getattr(
    runner,
    "release_research_file_activity_lease_if_owned",
    None,
  )
  if callable(release_bound_activity):
    release_bound_activity()
  activity_lease = active_turn.research_file_activity_lease
  active_turn.research_file_activity_lease = None
  if activity_lease is not None:
    activity_lease.release()


def finish_attached_turn(session: GatewaySession, active_turn: SessionStream) -> None:
  """Finish an attached turn through the session's slot if it is still attached."""

  slot = session.slot
  if isinstance(slot, SlotAttached) and slot.turn is active_turn:
    session.finish_turn(slot.claim, close_stream=_close_turn_stream)


async def reserve_turn_with_settle_wait(
  session: GatewaySession,
  *,
  kind: TurnKind = "chat",
  timeout: float | None = _ACTIVE_TURN_SETTLE_WAIT_SECONDS,
) -> SlotReserveOutcome:
  """Reserve the turn slot, awaiting ``vacated`` when settling (or any busy phase if unbounded)."""

  while True:
    outcome = session.reserve_turn(kind)
    if isinstance(outcome, (SlotReservedOutcome, SlotRefused)):
      return outcome
    if timeout is not None and outcome.phase != "settling":
      return outcome
    try:
      if timeout is None:
        await outcome.vacated.wait()
      else:
        await asyncio.wait_for(outcome.vacated.wait(), timeout=timeout)
    except asyncio.TimeoutError:
      return outcome
    if timeout is not None:
      return session.reserve_turn(kind)


def bind_commercial_work_start_to_request(
  request: ChatRequest,
  commercial_work_start: Any | None,
) -> None:
  """Bind a consumed commercial work-start context onto a prepared ChatRequest."""

  request._bind_commercial_work_start(commercial_work_start)
  if commercial_work_start is not None and request.capability_execution_resolver is not None:
    request._capability_execution_resolver = replace(
      request.capability_execution_resolver,
      commercial_work_authorization=commercial_work_start.authorization,
    )
    if request.capability_execution is not None:
      request._capability_execution = replace(
        request.capability_execution,
        resolver=request.capability_execution_resolver,
      )


# How long a stop waits for the turn's disconnect hook, which by default is the
# runner closing its provider client (itself bounded at 2 s by `force_close`).
# Past it the stop goes on to the runner's own end and the hook is cancelled.
_STOP_DISCONNECT_HOOK_SECONDS = 5.0


@runtime_checkable
class _StoppableRunner(Protocol):
  def request_stop(self) -> None: ...


def _request_runner_stop(runner: Any) -> None:
  """Mark a turn's runner stopped in this loop step; a runner without the mark is left to its cancel."""
  if isinstance(runner, _StoppableRunner):
    runner.request_stop()


async def _await_stop_teardown(task: asyncio.Future[Any], *, timeout: float | None = None) -> bool:
  """Wait for one part of a stop to end; False when ``timeout`` passed first.

  A cancel of the waiter while it waits is the same stop asked again (a second
  `/chat/cancel`, the cancel request's own connection dropping, the session
  expiring behind it). It must not abandon the stop half way, with the runner
  uncancelled or its records unwritten, so the wait resumes.
  """
  loop = asyncio.get_running_loop()
  deadline = None if timeout is None else loop.time() + timeout
  while not task.done():
    remaining = None if deadline is None else deadline - loop.time()
    if remaining is not None and remaining <= 0:
      return False
    try:
      await asyncio.wait({task}, timeout=remaining)
    except asyncio.CancelledError:
      continue
  return True


def chat_turn_end_state(active_turn: SessionStream) -> str:
  """How the turn's own log says it ended (`_chat_turn_state_from_events`)."""
  return _chat_turn_state_from_events([dict(entry.event) for entry in active_turn.event_log.entries])


async def _cancel_active_turn_runner(active_turn: SessionStream) -> None:
  _chat_stream_core.cancel_client_disconnect(active_turn)
  task = active_turn.runner_task
  if task is not None and not task.done():
    # The stop is marked here, in the step that learns of it: the dispatch task
    # only resumes a loop pass later, and a planned tool or the next model
    # request must not start in between.
    _request_runner_stop(active_turn.runtime_owner)
    task.cancel("caller_aborted")
    await asyncio.gather(task, return_exceptions=True)


async def shutdown_session_background_tasks(
  session: GatewaySession,
  *,
  app_state: Any = None,
  was_cancelled: bool = True,
) -> None:
  """Cancel and drain all session-owned background children and linked batches (HI-12 Rule 5)."""
  bg_runtime = get_session_background_runtime(session)
  seen_runners: set[int] = set()
  if bg_runtime is not None:
    if bg_runtime.current_runner is not None:
      seen_runners.add(id(bg_runtime.current_runner))
    await bg_runtime.shutdown(was_cancelled=was_cancelled)

  for turn in (session.active_turn, session.last_replayable_turn):
    owner = getattr(turn, "runtime_owner", None) if turn is not None else None
    if owner is None or id(owner) in seen_runners:
      continue
    seen_runners.add(id(owner))
    if isinstance(owner, RunnerBackgroundLifecycleMixin):
      await owner._shutdown_background_tasks(was_cancelled)
    else:
      shutdown_fn = getattr(owner, "_shutdown_background_tasks", None)
      if callable(shutdown_fn):
        maybe_awaitable = shutdown_fn(was_cancelled)
        if inspect.isawaitable(maybe_awaitable):
          await maybe_awaitable

  if session.admitted_batches:
    batch_reg = getattr(app_state, "batch_task_registry", None) if app_state is not None else None
    tasks_map = getattr(batch_reg, "_tasks", None)
    for key in list(session.admitted_batches):
      if isinstance(tasks_map, dict):
        batch_task = tasks_map.get(key)
        if batch_task is not None and not batch_task.done():
          batch_task.cancel()
      session.admitted_batches.discard(key)


def list_session_running_background_work(
  session: GatewaySession,
  *,
  app_state: Any = None,
) -> list[dict[str, Any]]:
  """Return this session's still-running background children and linked batches (HI-12 Rule 3)."""
  items: list[dict[str, Any]] = []
  seen_ids: set[str] = set()
  bg_runtime = get_session_background_runtime(session)
  if bg_runtime is not None:
    for item in bg_runtime.running_work_items():
      seen_ids.add(str(item["id"]))
      items.append(item)

  active_owner = getattr(session.active_turn, "runtime_owner", None) if session.active_turn is not None else None
  owner_reg = getattr(active_owner, "_task_registry", None)
  if isinstance(owner_reg, TaskRegistry) and (bg_runtime is None or owner_reg is not bg_runtime.task_registry):
    for entry in owner_reg.list_tasks():
      if entry.task_id in seen_ids or entry.task_type == "pipeline_stage":
        continue
      is_initializing = (
        entry.state == TaskState.PENDING
        and entry.initialization_task is not None
        and not entry.initialization_task.done()
      )
      is_running = (
        entry.state == TaskState.RUNNING
        and entry.termination_intent is None
        and entry.interruption_reason is None
      )
      if not (is_initializing or is_running):
        continue
      seen_ids.add(entry.task_id)
      label = str(
        entry.agent_name
        or entry.spawn_task
        or entry.metadata.get("description")
        or entry.task_id
      )
      started = float(entry.started_at)
      items.append({
        "id": entry.task_id,
        "kind": str(entry.task_type or "background_agent"),
        "label": label,
        "started": started,
        "started_at": started,
      })

  if session.admitted_batches:
    batch_reg = getattr(app_state, "batch_task_registry", None) if app_state is not None else None
    for owner_uid, batch_id in sorted(session.admitted_batches):
      if batch_reg is not None and not batch_reg.has_admitted_batch(
        owner_user_id=owner_uid,
        batch_id=batch_id,
      ):
        continue
      item_id = f"batch_{batch_id}"
      if item_id in seen_ids:
        continue
      seen_ids.add(item_id)
      started = float(session.created_at)
      items.append({
        "id": item_id,
        "kind": "batch",
        "label": f"batch {batch_id}",
        "started": started,
        "started_at": started,
      })
  return items


def _ensure_session_background_event_hook(
  session: GatewaySession,
  bg_runtime: SessionBackgroundRuntime,
  *,
  transcript_dir: Path | None,
  user_event_bus_getter: Callable[[], Any] | None = None,
) -> None:
  if getattr(bg_runtime, "_session_event_hook_installed", False):
    if user_event_bus_getter is not None:
      setattr(bg_runtime, "_user_event_bus_getter", user_event_bus_getter)
    if transcript_dir is not None:
      setattr(bg_runtime, "_transcript_dir", transcript_dir)
    return
  setattr(bg_runtime, "_session_event_hook_installed", True)
  setattr(bg_runtime, "_user_event_bus_getter", user_event_bus_getter)
  setattr(bg_runtime, "_transcript_dir", transcript_dir)

  def _on_background_transition(
    entry: TaskEntry,
    _old_state: TaskState,
    new_state: TaskState,
  ) -> None:
    if entry.task_type == "pipeline_stage":
      return
    if new_state not in {
      TaskState.COMPLETED,
      TaskState.FAILED,
      TaskState.KILLED,
      TaskState.INTERRUPTED,
      TaskState.PARKED,
    }:
      return
    event_payload: dict[str, Any] = {
      "type": "task_completed",
      "task_id": entry.task_id,
      "task_type": entry.task_type,
      "final_state": new_state.value,
      "completed_at": float(entry.completed_at or time.time()),
      "result": entry.result,
      "error": entry.error,
    }
    if entry.agent_name:
      event_payload["agent_name"] = entry.agent_name
    session.event_history.append(dict(event_payload))
    active = session.active_turn
    if active is not None and not active.event_log.closed:
      active.event_log.append(dict(event_payload))
      return

    # Idle session (no foreground turn running): publish to session event bus
    # and persist off-loop to the session transcript.
    try:
      loop = asyncio.get_running_loop()
    except RuntimeError:
      return
    bus_getter = getattr(bg_runtime, "_user_event_bus_getter", None)
    bus = bus_getter() if callable(bus_getter) else None
    owner_uid = session_owner_user_id(session, required=False)
    if isinstance(bus, UserEventBus) and owner_uid:
      bus_event = dict(event_payload)
      bus_event.setdefault("run_id", session.session_id)
      loop.create_task(
        bus.publish(
          user_id=owner_uid,
          control_run_id=session.session_id,
          event=bus_event,
        )
      )
    t_dir = getattr(bg_runtime, "_transcript_dir", None)
    if t_dir is not None:
      loop.create_task(
        _write_transcript_async(
          t_dir,
          session.session_id,
          dict(event_payload),
          user_id=session.user_id,
          channel=session.channel,
        )
      )

  bg_runtime.add_transition_callback(_on_background_transition)


async def _cleanup_active_turn_on_expiry(session: GatewaySession) -> None:
  active_turn = session.active_turn
  if active_turn is not None:
    await _cancel_active_turn_runner(active_turn)
    finish_attached_turn(session, active_turn)
  await shutdown_session_background_tasks(session, was_cancelled=True)


class ResearchFileSessionDrainUnavailable(RuntimeError):
  """A matching live turn could not prove all child writers stopped."""


@runtime_checkable
class _StrictBackgroundTaskDrainer(Protocol):
  def __call__(self) -> Awaitable[None]: ...


@runtime_checkable
class _DisconnectHandler(Protocol):
  def __call__(self) -> Awaitable[None] | None: ...


async def quiesce_research_file_sessions(
  sessions: tuple[GatewaySession, ...],
  *,
  owner_user_id: str,
  research_file_ids: tuple[int, ...],
) -> None:
  """Cancel and drain exact owner/file live turns through their runtime owner."""

  normalized_owner_user_id = str(owner_user_id or "").strip()
  if not normalized_owner_user_id:
    raise ValueError("owner_user_id is required")
  normalized_file_ids = frozenset(
    int(research_file_id)
    for research_file_id in research_file_ids
    if (
      isinstance(research_file_id, int)
      and not isinstance(research_file_id, bool)
      and 0 < research_file_id < (1 << 63)
    )
  )
  if len(normalized_file_ids) != len(research_file_ids):
    raise ValueError("research_file_ids must be unique positive signed 64-bit integers")

  targets: list[tuple[GatewaySession, SessionStream]] = []
  for session in sessions:
    if _session_storage_user_id(session) != normalized_owner_user_id:
      continue
    active_turn = session.active_turn
    if (
      active_turn is not None
      and active_turn.research_file_id in normalized_file_ids
    ):
      targets.append((session, active_turn))

  for session, active_turn in targets:
    await _cancel_active_turn_runner(active_turn)
    _chat_stream_core.cancel_client_disconnect(active_turn)
    strict_drain = getattr(
      active_turn.runtime_owner,
      "cancel_and_require_background_tasks_drained",
      None,
    )
    if isinstance(strict_drain, _StrictBackgroundTaskDrainer):
      try:
        await strict_drain()
      except StrictBackgroundTaskDrainUnavailable as exc:
        raise ResearchFileSessionDrainUnavailable(
          "document_erase_incomplete"
        ) from exc
    finish_attached_turn(session, active_turn)


def _session_storage_user_id(session: GatewaySession) -> str:
  risk_user_id = int(getattr(session, "risk_user_id", 0) or 0)
  if risk_user_id > 0:
    return str(risk_user_id)
  return str(getattr(session, "user_id", "") or "").strip()


def _event_for_wire(entry: Any, event_log: EventLog) -> Dict[str, Any]:
  return _chat_stream_core.event_for_wire(entry, event_log, product_id_resolver=gateway_product_id)


def _resolve_schema_version(schema_version: int | None) -> int:
  return _chat_stream_core.resolve_schema_version(
    schema_version,
    default_schema_version=DEFAULT_SCHEMA_VERSION,
    supported_schema_versions=SUPPORTED_SCHEMA_VERSIONS,
    http_exception_cls=HTTPException,
  )


def _stream_envelope(*, entry: Any, session_id: str, schema_version: int, event: Dict[str, Any]) -> Dict[str, Any]:
  return _chat_stream_core.stream_envelope(
    entry=entry,
    session_id=session_id,
    schema_version=schema_version,
    event=event,
  )


async def _pump_stream_subscriber(
  active_turn: SessionStream,
  subscriber: StreamSubscriber,
  after_seq: int,
  *,
  done_marker: object = _STREAM_SUBSCRIBER_DONE,
) -> None:
  await _chat_stream_core.pump_stream_subscriber(
    active_turn,
    subscriber,
    after_seq,
    done_marker=done_marker,
  )


def _register_stream_subscriber(
  active_turn: SessionStream,
  *,
  after_seq: int,
  client_label: str | None,
  queue_max: int = _STREAM_SUBSCRIBER_QUEUE_MAX,
  pump_stream_subscriber: Callable[[SessionStream, StreamSubscriber, int], asyncio.Task | Any] | None = None,
) -> StreamSubscriber:
  return _chat_stream_core.register_stream_subscriber(
    active_turn,
    after_seq=after_seq,
    client_label=client_label,
    queue_max=queue_max,
    queue_factory=asyncio.Queue,
    task_factory=asyncio.create_task,
    uuid_hex_factory=lambda: uuid.uuid4().hex,
    time_fn=time.time,
    default_pump_stream_subscriber=_pump_stream_subscriber,
    pump_stream_subscriber=pump_stream_subscriber,
  )


async def _cleanup_stream_subscriber(active_turn: SessionStream, subscriber_id: str) -> None:
  await _chat_stream_core.cleanup_stream_subscriber(
    active_turn,
    subscriber_id,
    gather_fn=asyncio.gather,
  )


async def _stream_subscriber_sse(
  *,
  session: GatewaySession,
  active_turn: SessionStream,
  subscriber: StreamSubscriber,
  transcript_dir: Path | None,
  channel: str | None,
  write_transcript: bool,
  log: logging.Logger,
  keepalive_seconds: float = _STREAM_SUBSCRIBER_KEEPALIVE_SECONDS,
  done_marker: object = _STREAM_SUBSCRIBER_DONE,
  cleanup_stream_subscriber: Callable[[SessionStream, str], Any] = _cleanup_stream_subscriber,
) -> AsyncIterator[bytes]:
  staged_entries: list[tuple[int, Dict[str, Any]]] = []

  def _stage_turn_transcript_entry(
    _turn: SessionStream,
    seq: int,
    event: Dict[str, Any],
    **_kwargs: Any,
  ) -> bool:
    if seq not in active_turn.transcript_written_seqs:
      staged_entries.append((int(seq), event))
    return True

  async def _flush_staged_transcript(*, force: bool = False) -> None:
    if not write_transcript or not staged_entries:
      return
    has_terminal = any(
      ev.get("type") in TERMINAL_EVENT_TYPES for _, ev in staged_entries
    )
    if not force and not has_terminal and len(staged_entries) < 64 and not subscriber.queue.empty():
      return
    batch = list(staged_entries)
    staged_entries.clear()
    flush_task = asyncio.create_task(
      _write_turn_transcript_entries_async(
        active_turn,
        batch,
        transcript_dir=transcript_dir,
        session_id=session.session_id,
        user_id=session.user_id,
        channel=channel,
      )
    )
    try:
      await asyncio.shield(flush_task)
    except asyncio.CancelledError:
      await asyncio.gather(flush_task, return_exceptions=True)
      raise

  inner_stream = _chat_stream_core.stream_subscriber_sse(
    session=session,
    active_turn=active_turn,
    subscriber=subscriber,
    transcript_dir=transcript_dir,
    channel=channel,
    write_transcript=write_transcript,
    log=log,
    keepalive_seconds=keepalive_seconds,
    done_marker=done_marker,
    cleanup_stream_subscriber=cleanup_stream_subscriber,
    wait_for_fn=asyncio.wait_for,
    timeout_error=asyncio.TimeoutError,
    event_for_wire_fn=_event_for_wire,
    write_turn_transcript_entry_fn=_stage_turn_transcript_entry,
    adapt_event_fn=adapt_event,
    stream_envelope_fn=_stream_envelope,
    json_dumps_fn=_json_dumps,
    default_schema_version=DEFAULT_SCHEMA_VERSION,
  )
  try:
    async for chunk in inner_stream:
      await _flush_staged_transcript(force=False)
      yield chunk
  finally:
    aclose = getattr(inner_stream, "aclose", None)
    if aclose is not None:
      await aclose()
    await _flush_staged_transcript(force=True)


from .events import CHAT_TURN_STATES, ChatTurnState


def _chat_turn_state_from_events(events: list[dict[str, Any]]) -> ChatTurnState:
  for event in events:
    event_type = event.get("type")
    if event_type == "error":
      return "failed"
    if event_type == "stream_complete":
      disposition = event.get("terminal_disposition")
      if disposition == "completed":
        return "completed"
      if disposition == "interrupted":
        return "interrupted"
      if disposition == "awaiting_approval":
        return "approval_pending"
      return "failed"
  return "completed" if events else "starting"


def _chat_run_state_event(session_id: str, state: str) -> dict[str, Any]:
  return {
    "type": "run_state_changed",
    "run_id": session_id,
    "control_run_id": session_id,
    "kind": "chat",
    "state": state,
    "ts": int(time.time()),
  }


def _latest_chat_run_state(session: GatewaySession, session_id: str) -> str | None:
  for event in reversed(session.event_history.snapshot()):
    if event.get("type") != "run_state_changed":
      continue
    event_run_id = event.get("run_id") or event.get("control_run_id")
    if event_run_id is not None and event_run_id != session_id:
      continue
    state = coerce_control_run_state(event.get("state"))
    if state is not None:
      return state
  return None


_SAVED_PREFERENCE_NOT_APPLIED_DETAILS: dict[str, str] = {
  "model_unknown": "its model key is no longer in the catalog",
  "model_deprecated": "its model is deprecated",
  "model_disabled": "its model is disabled",
  "model_revoked": "its model is revoked",
  "model_hidden": "its model is no longer offered for selection",
  "model_not_allowed": "its model is not allowed for this capability",
  "effort_unsupported": "its stored effort is not supported by its model",
  "credential_ineligible": (
    "no eligible credential or entitlement covers its model"
  ),
}


_SAVED_PRESET_NOT_APPLIED_DETAILS: dict[str, str] = {
  "preset_unpublished": "model-selection policy no longer publishes it",
  "capability_entitlement_required": (
    "no entitlement covers the model it selects for the session driver"
  ),
  "default_not_eligible": (
    "no eligible credential covers the model it selects for the session driver"
  ),
  "credential_unavailable": (
    "no eligible credential covers the model it selects for the session driver"
  ),
}


def _saved_preset_not_applied(name: str, reason: str) -> CapabilityChoiceNotice:
  detail = _SAVED_PRESET_NOT_APPLIED_DETAILS.get(
    reason,
    "it is currently ineligible",
  )
  return CapabilityChoiceNotice(
    code="saved_preset_not_applied",
    message=(
      f"The saved preset {name!r} was not applied because {detail}; base "
      "policy applies and it remains saved until replaced or cleared."
    ),
    reason=reason,
  )


@dataclass(frozen=True, slots=True)
class RootPresetMap:
  """The one whole winning role map a root turn captures.

  ``role_map`` None means base policy; roles a preset omits always come from
  policy, never from a lower-precedence preset.
  """

  role_map: Mapping[str, TierDefault] | None = None
  source: Literal["saved_preference", "internal_policy"] | None = None
  scope: Literal["run", "user", "firm"] | None = None
  name: str | None = None
  discarded: CapabilityChoiceNotice | None = None


def _root_preset_map(
  selection_policy: ProductModelSelectionPolicy,
  *,
  preference_store: ModelPreferenceStore | None,
  tenant_id: str,
  actor_id: str,
  commercial_account_id: UUID | None = None,
  run_preset: str | None = None,
) -> RootPresetMap:
  """Pick authenticated run > user saved > verified firm > policy (design R5).

  The run preset is the session's frozen `/chat/init` ``model_preset``; one
  the policy does not publish is refused, never replaced by a lower level.
  A saved user preset the current policy no longer publishes is discarded
  with a notice and base policy applies, never the firm's preset. A selected
  firm preset the policy no longer publishes has no silent replacement.
  """

  if run_preset is not None:
    return RootPresetMap(
      preset_role_map(selection_policy, run_preset),
      "internal_policy",
      "run",
      run_preset,
    )
  if preference_store is None:
    return RootPresetMap()
  user = preference_store.get_user_preset(
    tenant_id=tenant_id,
    actor_id=actor_id,
  )
  if user is not None:
    role_map = selection_policy.presets.get(user.name)
    if role_map is None:
      return RootPresetMap(
        discarded=_saved_preset_not_applied(user.name, "preset_unpublished"),
      )
    return RootPresetMap(role_map, "saved_preference", "user", user.name)
  if commercial_account_id is None:
    return RootPresetMap()
  firm = preference_store.get_firm_preset(
    commercial_account_id=commercial_account_id,
  )
  if firm is None:
    return RootPresetMap()
  role_map = selection_policy.presets.get(firm.name)
  if role_map is None:
    raise CapabilityResolutionError(
      "capability_selection_invalid",
      f"the firm's selected model preset {firm.name!r} is not published by "
      f"model-selection policy revision {selection_policy.revision!r}; select "
      "a published preset with PUT /model-presets/self, or have the firm "
      "owner reselect one",
      capability_id=SESSION_DRIVER_CAPABILITY,
    )
  return RootPresetMap(role_map, "internal_policy", "firm", firm.name)


def _root_preset_for_session(
  resolver: CapabilityExecutionResolver,
  preference_store: ModelPreferenceStore | None,
  *,
  saved_preference: ModelSelectionIntent | None,
  commercial_account_id: UUID | None = None,
  run_preset: str | None = None,
) -> RootPresetMap:
  """The winning root map with R5's saved-preset discard applied.

  The one owner both `/chat/init` and the turn read, so catalogue roles,
  `selected` and the bound driver agree. A saved user preset whose session
  driver cannot bind for this session is discarded with a notice when base
  policy can bind it; when base policy cannot either, the failure is not the
  preset's and the map stands, so the turn raises the real refusal. The
  explicit run preset is never discarded.
  """

  preset = _root_preset_map(
    resolver.selection_policy,
    preference_store=preference_store,
    tenant_id=resolver.auth_context.tenant_id,
    actor_id=resolver.auth_context.actor_id,
    commercial_account_id=commercial_account_id,
    run_preset=run_preset,
  )
  if preset.scope != "user" or preset.name is None:
    return preset

  def _bind_driver(winner: RootPresetMap) -> None:
    resolver.select_bind(
      SESSION_DRIVER_CAPABILITY,
      saved_preference=saved_preference,
      selection_snapshot=capture_selection_snapshot(
        resolver.selection_policy,
        role_map=winner.role_map,
        role_map_source=winner.source,
      ),
    )

  try:
    _bind_driver(preset)
  except CapabilityResolutionError as exc:
    try:
      _bind_driver(RootPresetMap())
    except CapabilityResolutionError:
      return preset
    return RootPresetMap(discarded=_saved_preset_not_applied(preset.name, exc.code))
  return preset


class KeyServiceUnavailable(CapabilityResolutionError):
  """An unavailable enrollment check, distinct from an absent user key."""

  reason: Literal["key_service_unavailable"] = "key_service_unavailable"

  def __init__(self, capability_id: str, notice: CapabilityChoiceNotice) -> None:
    super().__init__(
      "credential_unavailable", notice.message,
      capability_id=capability_id, model_key=notice.model_key,
    )

  def to_error(self) -> dict[str, Any]:
    return {**super().to_error(), "reason": self.reason}


class MeteredPendingTurnRefused(CapabilityResolutionError):
  """A metered-pending session's turn without a verified metered V4 seat."""

  reason: Literal["user_key_missing"] = "user_key_missing"

  def __init__(self, session: GatewaySession, provider: str) -> None:
    missing = UserKeyMissing(provider, session.risk_user_id)
    super().__init__(
      "credential_unavailable", missing.user_message,
      capability_id=SESSION_DRIVER_CAPABILITY, provider=provider,
    )

  def to_error(self) -> dict[str, Any]:
    return {**super().to_error(), "reason": self.reason}


def user_key_service_unavailable_notice(
  session: GatewaySession,
  resolver: CapabilityExecutionResolver,
  capability_id: str,
  model_key: str | None,
) -> CapabilityChoiceNotice | None:
  """Use the choice notice vocabulary for a model whose key enrollment is unknown."""
  entry = resolver.registry.models.get(model_key or "")
  policy = resolver.selection_policy.capabilities.get(capability_id)
  if (
    entry is None or policy is None
    or entry.provider not in session.unavailable_user_key_providers
    or entry.lifecycle != "active"
    or entry.key not in policy.allowed_model_keys
    or entry.key not in resolver.auth_context.entitled_model_keys
    or capability_id not in resolver.auth_context.entitled_capabilities
    or not (
      entry.capabilities.get(capability_id) == "user_selectable"
      or entry.capabilities.get(capability_id) == "internal" and policy.allow_authenticated_run_override
    )
  ):
    return None
  return CapabilityChoiceNotice(
    code="key_service_unavailable", reason="key_service_unavailable",
    model_key=entry.key,
    message=f"{entry.label} is unavailable because the API key service is unavailable; try again shortly.",
  )


def build_capability_choices(
  *,
  session: GatewaySession,
  build_chat_runtime: BuildChatRuntime,
) -> dict[str, CapabilityChoiceResponse]:
  """Return only authenticated, session-executable stable-key choices.

  Each choice carries its authority rates; ``roles`` is the capability's
  role catalogue from the resolver's own projection (``role_catalogue``), not
  a widening of the driver choices.
  """

  resolver = _capability_execution_resolver_for_session(
    session=session,
    build_chat_runtime=build_chat_runtime,
  )
  registry = resolver.registry
  policy_artifact = resolver.selection_policy
  responses: dict[str, CapabilityChoiceResponse] = {}
  preference_store = getattr(
    build_chat_runtime,
    "_gateway_model_preference_store",
    None,
  )
  driver_preference = (
    preference_store.get(
      tenant_id=resolver.auth_context.tenant_id,
      actor_id=resolver.auth_context.actor_id,
      capability_id=SESSION_DRIVER_CAPABILITY,
    )
    if preference_store is not None
    else None
  )
  # Init has no verified commercial claim (it arrives only with a work
  # start), so the catalogue shows the run, user and policy levels.
  preset = _root_preset_for_session(
    resolver,
    preference_store,
    saved_preference=driver_preference,
    run_preset=session.model_preset,
  )
  for capability_id, policy in sorted(policy_artifact.capabilities.items()):
    if capability_id != SESSION_DRIVER_CAPABILITY and not policy.allow_authenticated_run_override:
      continue
    eligible = eligible_model_choices(
      capability_id,
      registry=registry,
      selection_policy=policy_artifact,
      auth=resolver.auth_context,
    )
    choices = [
      CapabilityChoice.model_validate({
        "model_key": choice.key,
        "label": choice.label,
        "supported_efforts": list(choice.supported_efforts),
        "default_effort": choice.default_effort,
        "lifecycle": choice.lifecycle,
        "rates": catalogue_rates(registry.require(choice.key), RATE_TABLES),
      }, from_attributes=True)
      for choice in eligible
    ]
    roles = [
      CapabilityRoleChoice.model_validate(role, from_attributes=True)
      for role in role_catalogue(
        capability_id,
        registry=registry,
        selection_policy=policy_artifact,
        auth=resolver.auth_context,
        rate_tables=RATE_TABLES,
        trusted_channel=resolver.trusted_channel,
        role_map=preset.role_map,
        role_map_source=preset.source,
      )
    ]
    notices = [
      notice
      for key in sorted(policy.allowed_model_keys)
      if (notice := user_key_service_unavailable_notice(session, resolver, capability_id, key)) is not None
    ]
    roles = [
      CapabilityRoleChoice.model_validate({
        **role.model_dump(), "unavailable": notice.code, "detail": notice.message,
      })
      if role.unavailable is not None and (
        notice := user_key_service_unavailable_notice(session, resolver, capability_id, role.model_key)
      ) is not None else role
      for role in roles
    ]
    selected: CapabilityChoiceSelection | None = None
    if policy.default.kind == "inherit_parent":
      notices.append(CapabilityChoiceNotice(
        code="inherits_parent",
        message=f"{capability_id} inherits the exact parent binding by default.",
      ))
    else:
      saved_preference = (
        driver_preference
        if (
          capability_id == SESSION_DRIVER_CAPABILITY
          and session.model_preset is None
        )
        else None
      )
      try:
        bind = resolve_capability_model(
          capability_id,
          registry=registry,
          selection_policy=policy_artifact,
          auth=resolver.auth_context,
          saved_preference=saved_preference,
          trusted_channel=resolver.trusted_channel,
          role_map=preset.role_map,
          role_map_source=preset.source,
        )
      except CapabilityResolutionError as exc:
        notices.append(CapabilityChoiceNotice(
          code=exc.code,
          message=str(exc),
          model_key=exc.model_key,
        ))
      else:
        entry = registry.require(bind.model_key)
        selected = CapabilityChoiceSelection(
          model_key=bind.model_key,
          label=entry.label,
          effort=bind.effort,
          reason=bind.selection_source,
        )
        if (
          saved_preference is not None
          and bind.selection_source != "saved_preference"
        ):
          reason = saved_preference_ineligibility(
            saved_preference,
            capability_id=capability_id,
            registry=registry,
            policy=policy,
            auth=resolver.auth_context,
            trusted_channel=resolver.trusted_channel,
            run_route=policy_artifact.run_route,
          )
          detail = _SAVED_PREFERENCE_NOT_APPLIED_DETAILS.get(
            reason or "",
            "it is currently ineligible",
          )
          notices.append(CapabilityChoiceNotice(
            code="saved_preference_not_applied",
            message=(
              f"The saved preference was not applied because {detail}; "
              "it remains saved until replaced or cleared."
            ),
            model_key=saved_preference.model_key,
            reason=reason,
          ))
      if capability_id == SESSION_DRIVER_CAPABILITY and preset.discarded is not None:
        notices.append(preset.discarded)
    responses[capability_id] = CapabilityChoiceResponse(
      capability=capability_id,
      catalog_revision=registry.revision,
      policy_revision=policy_artifact.revision,
      selected=selected,
      notices=notices,
      choices=choices,
      roles=roles,
    )
  return responses


def _session_user_key_handles(
  session: GatewaySession, *, tenant_id: str,
) -> dict[str, CredentialHandle]:
  if not session.risk_user_id:
    return {}
  actor_id = str(session.owner_user_id or session.user_id or "").strip()
  return {
    provider: CredentialHandle(
      handle_id=user_key_handle_id(risk_user_id=session.risk_user_id, provider=provider),
      provider=provider, principal="user", tenant_id=tenant_id, actor_id=actor_id,
    )
    for provider in USER_KEY_PROVIDERS
  }


def _session_driver_auth_context(
  *,
  session: GatewaySession,
  tenant_id: str,
  service_provider_handles: dict[str, CredentialHandle],
  metered_seat: MeteredSeat | None = None,
) -> AuthContext:
  session_handle = session.session_credential_handle
  user_handles = {
    provider: handle
    for provider, handle in _session_user_key_handles(session, tenant_id=tenant_id).items()
    if provider in session.enrolled_user_key_providers
  }
  service_handles = dict(service_provider_handles)
  if session_handle is not None:
    # The session's selected seat precedes its same-provider user-key hop target.
    user_handles.pop(session_handle.provider, None)
    if session_handle.principal == "user":
      if (
        parse_user_key_handle_id(session_handle.handle_id) is None
        or session_handle.provider in session.enrolled_user_key_providers
        or session_handle.provider == session.metered_pending_provider
      ):
        user_handles[session_handle.provider] = session_handle
    else:
      service_handles[session_handle.provider] = session_handle
  allow_service_for_interactive = session.allow_service_for_interactive
  if metered_seat is not None:
    # Admitted by the verified metered V4 alone (credential_admission.admit_metered):
    # the turn's only handle for the authorized provider is its paid seat.
    user_handles.pop(metered_seat.provider, None)
    service_handles = {metered_seat.provider: metered_seat.handle}
    allow_service_for_interactive = True

  actor_id = str(session.owner_user_id or session.user_id or "").strip()
  return AuthContext(
    run_mode="interactive",
    actor_id=actor_id,
    tenant_id=tenant_id,
    user_provider_handles=user_handles,
    service_provider_handles=service_handles,
    entitled_capabilities=session.model_entitled_capabilities,
    entitled_model_keys=session.model_entitled_keys,
    allow_service_for_interactive=allow_service_for_interactive,
  )


def _materialize_credential(
  *,
  session: GatewaySession,
  handle: CredentialHandle,
  service_auth_config_resolver: ServiceAuthConfigResolver | None,
  metered_seat: MeteredSeat | None = None,
) -> MaterializedCredential:
  if metered_seat is not None and handle == metered_seat.handle:
    return metered_seat.materialize()
  user_key = parse_user_key_handle_id(handle.handle_id)
  if user_key is not None:
    risk_user_id, provider = user_key
    try:
      lease = installed_user_key_pools(provider).lease(
        risk_user_id=risk_user_id, provider=provider,
        context=ResolveContext(
          consumer_key_hash=session.api_key_hash[:16], channel=session.channel,
          session_id=session.session_id,
        ),
      )
    except UserProviderKeyError as exc:
      raise CapabilityResolutionError(
        "credential_unavailable", exc.user_message,
        capability_id=SESSION_DRIVER_CAPABILITY, provider=provider,
      ) from exc
    return MaterializedCredential(handle=handle, auth_config=lease.auth_config())
  if handle is session.session_credential_handle:
    if session.auth_config is None:
      raise RuntimeError(
        "selected session credential handle has no session credential material"
      )
    return MaterializedCredential(
      handle=handle,
      auth_config=session.auth_config,
    )

  if handle.principal != "service":
    raise RuntimeError("non-session user credential handles are not supported")
  if service_auth_config_resolver is None:
    raise RuntimeError(
      f"service credential materializer is missing for provider {handle.provider}"
    )
  materialized = service_auth_config_resolver(handle, user_scope=session.risk_user_id or None)
  if not isinstance(materialized, MaterializedCredential):
    raise RuntimeError(
      "service credential materializer must return MaterializedCredential"
    )
  if materialized.handle is not handle:
    raise RuntimeError(
      "service credential materializer returned a different credential handle"
    )
  return materialized


def _capability_execution_resolver_for_session(
  *,
  session: GatewaySession,
  build_chat_runtime: BuildChatRuntime,
  run_overrides: dict[CapabilityId, ModelSelectionIntent] | None = None,
  metered_seat: MeteredSeat | None = None,
) -> CapabilityExecutionResolver:
  registry: ProductModelRegistry | None = getattr(
    build_chat_runtime,
    "_gateway_model_registry",
    None,
  )
  selection_policy: ProductModelSelectionPolicy | None = getattr(
    build_chat_runtime,
    "_gateway_model_selection_policy",
    None,
  )
  if registry is None or selection_policy is None:
    raise CapabilityResolutionError(
      "capability_policy_missing",
      "deployment capability policy is not configured",
      capability_id=SESSION_DRIVER_CAPABILITY,
    )

  configured_tenant = str(
    getattr(build_chat_runtime, "_gateway_tenant_id", "") or ""
  ).strip()
  session_tenant = str(session.tenant_id or "").strip()
  tenant_id = session_tenant or configured_tenant
  if not tenant_id:
    raise RuntimeError("tenant_id is required for capability-bound chat")
  if (
    configured_tenant
    and session_tenant
    and configured_tenant != session_tenant
  ):
    raise RuntimeError("session tenant does not match gateway tenant")

  service_handles = dict(
    getattr(
      build_chat_runtime,
      "_gateway_service_provider_handles",
      {},
    )
    or {}
  )
  auth = _session_driver_auth_context(
    session=session,
    tenant_id=tenant_id,
    service_provider_handles=service_handles,
    metered_seat=metered_seat,
  )
  adapter_resolver = getattr(
    build_chat_runtime,
    "_gateway_capability_adapter_resolver",
    None,
  )
  if adapter_resolver is None:
    raise RuntimeError("capability adapter resolver is not configured")
  return CapabilityExecutionResolver(
    registry=registry,
    selection_policy=selection_policy,
    auth_context=auth,
    # Failover-only handles for every user-key provider of this user, not the session-start
    # enrollment snapshot: a key enrolled mid-session is eligible at the next authorized
    # failover, and the credential owner (UserKeyPools.enrolled / materialization) decides
    # enrollment and key status there (docs/design/user-key-failover-enrollment-2026-11-05.md).
    user_key_handles=_session_user_key_handles(session, tenant_id=tenant_id),
    risk_user_id=session.risk_user_id or None,
    credential_materializer=lambda handle: _materialize_credential(
      session=session,
      handle=handle,
      service_auth_config_resolver=getattr(
        build_chat_runtime,
        "_gateway_service_auth_config_resolver",
        None,
      ),
      metered_seat=metered_seat,
    ),
    adapter_resolver=adapter_resolver,
    trusted_channel=session.channel,
    authenticated_run_overrides=(
      dict(session.capability_run_overrides)
      if run_overrides is None
      else run_overrides
    ),
    executable_capability_ids=GATEWAY_EXECUTED_CAPABILITY_IDS,
  )


def bind_init_capability_selections(
  *,
  session: GatewaySession,
  selections: dict[str, CapabilitySelection],
  build_chat_runtime: BuildChatRuntime,
  model_preset: str | None = None,
) -> None:
  """Validate, materialize, and freeze init-time role selections and preset."""

  normalized: dict[CapabilityId, CapabilitySelection] = {}
  for raw_capability_id, selection in selections.items():
    capability_id = str(raw_capability_id or "").strip()
    if capability_id not in CAPABILITY_IDS:
      raise CapabilityResolutionError(
        "unknown_capability",
        f"unknown capability_id: {capability_id!r}",
        capability_id=capability_id,
      )
    # Which capabilities admit a run selection is
    # CapabilityExecutionResolver's rule (the policy's
    # allow_authenticated_run_override), applied when the resolver below is
    # built with these overrides.
    normalized[capability_id] = selection

  run_overrides: dict[CapabilityId, ModelSelectionIntent] = {}
  for capability_id, selection in normalized.items():
    run_overrides[capability_id] = ModelSelectionIntent(
      model_key=selection.model_key,
      effort=selection.effort,
      source="explicit_user",
    )

  resolver = _capability_execution_resolver_for_session(
    session=session,
    build_chat_runtime=build_chat_runtime,
    run_overrides=run_overrides,
  )
  for capability_id in sorted(normalized):
    notice = user_key_service_unavailable_notice(
      session, resolver, capability_id, normalized[capability_id].model_key,
    )
    if notice is not None:
      raise KeyServiceUnavailable(capability_id, notice)
    resolver.resolve(capability_id)
  if model_preset is not None:
    preset_role_map(resolver.selection_policy, model_preset)
  bind_session_capability_selections(
    session,
    run_overrides=run_overrides,
    model_preset=model_preset,
  )


def _is_agent_initiated_turn_inputs(inputs: ChatTurnInputs) -> bool:
  request_metadata = dict(inputs.metadata or {})
  raw_user_msgs = [
    msg
    for msg in inputs.messages
    if getattr(msg, "role", None) == "user" or (isinstance(msg, Mapping) and msg.get("role") == "user")
  ]
  return bool(
    request_metadata.get("agent_initiated") is True
    or request_metadata.get("origin") == "runner"
    or (
      raw_user_msgs
      and all(
        (getattr(msg, "origin", None) if not isinstance(msg, Mapping) else msg.get("origin")) == "runner"
        for msg in raw_user_msgs
      )
    )
  )


def _require_turn_not_suppressed_by_user_stop(
  session: GatewaySession,
  inputs: ChatTurnInputs,
) -> None:
  """HI-12 Rule 4: refuse agent-initiated turns after user stop until a user turn finishes naturally."""
  bg_runtime = get_session_background_runtime(session)
  if bg_runtime is None or not bg_runtime.agent_initiated_turns_suppressed:
    return
  if _is_agent_initiated_turn_inputs(inputs):
    raise HTTPException(
      status_code=409,
      detail={
        "code": "agent_initiated_turns_suppressed",
        "message": "Agent-initiated turns are suppressed after user stop until the next user message completes.",
      },
    )


def prepare_session_driver_turn(
  session: GatewaySession,
  inputs: ChatTurnInputs,
  *,
  build_chat_runtime: BuildChatRuntime,
  commercial_account_id: UUID | None = None,
  metered_seat: MeteredSeat | None = None,
) -> PreparedChatTurn:
  """Build and bind one trusted chat request before any billable side effect.

  ``commercial_account_id`` comes only from a verified commercial claim; it
  selects the firm preset layer. ``metered_seat`` comes only from the
  commercial gate's verified metered V4 for this request; a metered-pending
  session binds nothing else.
  """

  _require_turn_not_suppressed_by_user_stop(session, inputs)

  pending_provider = session.metered_pending_provider
  if pending_provider is not None and (
    metered_seat is None or metered_seat.provider != pending_provider
  ):
    raise MeteredPendingTurnRefused(session, pending_provider)

  request_id = (
    inputs.request_id.strip()
    if isinstance(inputs.request_id, str)
    else inputs.request_id
  )
  request_id = request_id or str(uuid.uuid4())
  context = dict(inputs.context or {})
  # The route is written by the gateway itself (POST /control/runs kind=chat
  # with a skill); an unreadable one is logged and the turn runs without it.
  stage_route = getattr(session, "stage_skill_route", None)
  if isinstance(stage_route, dict):
    skill_name = str(stage_route.get("skill_name") or "").strip()
    if skill_name:
      context["skill"] = skill_name
      context["stage_skill_route"] = {
        "route_kind": "stage",
        "skill_name": skill_name,
      }
    else:
      log.warning(
        "Stage skill route has no skill name; running without it | session=%s | route=%r",
        session.session_id,
        stage_route,
      )
  context["profile"] = _resolve_chat_profile_name(context)
  request = ChatRequest(
    messages=list(inputs.messages),
    user_id=session.user_id,
    request_id=request_id,
    context=context,
    metadata=dict(inputs.metadata or {}),
    model_key=inputs.model_key,
    effort=inputs.effort,
    catalog_revision=inputs.catalog_revision,
    ui_blocks_contract=inputs.ui_blocks_contract,
    attachments=tuple(inputs.attachments),
    investment_artifact_selection=inputs.investment_artifact_selection,
  )
  request._claims_turn = inputs.claims_turn
  request._tool_surface = inputs.tool_surface

  raw_channel = context.get("channel")
  claimed_channel = (
    raw_channel.strip().lower()
    if isinstance(raw_channel, str)
    else None
  )
  channel = session.channel or claimed_channel
  # The channel's profile allowlist (`channel_profile_policy`): the Discord
  # bot's community grant cannot select a profile with broader tool authority.
  try:
    require_profile_permitted_on_channel(
      getattr(build_chat_runtime, "_gateway_channel_profile_allowlist", None),
      channel=session.channel,
      profile=context["profile"],
    )
  except NamedRefusal as exc:
    raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc

  capability_execution_resolver = _capability_execution_resolver_for_session(
    session=session,
    build_chat_runtime=build_chat_runtime,
    metered_seat=metered_seat,
  )
  requested_entry = capability_execution_resolver.registry.models.get(request.model_key or "")
  notice = (
    None
    if metered_seat is not None
    and requested_entry is not None
    and requested_entry.provider == metered_seat.provider
    else user_key_service_unavailable_notice(
      session, capability_execution_resolver, SESSION_DRIVER_CAPABILITY, request.model_key,
    )
  )
  # An enrollment outage is not enrolled. A deployment handle the session may
  # use is the pre-unit path, not a refusal.
  deployment_serves = (
    requested_entry is not None
    and capability_execution_resolver.auth_context.allow_service_for_interactive
    and requested_entry.provider in capability_execution_resolver.auth_context.service_provider_handles
  )
  if notice is not None and not deployment_serves:
    raise KeyServiceUnavailable(SESSION_DRIVER_CAPABILITY, notice)
  preference_store = getattr(
    build_chat_runtime,
    "_gateway_model_preference_store",
    None,
  )
  stored_preference = (
    preference_store.get(
      tenant_id=capability_execution_resolver.auth_context.tenant_id,
      actor_id=capability_execution_resolver.auth_context.actor_id,
      capability_id=SESSION_DRIVER_CAPABILITY,
    )
    if preference_store is not None
    else None
  )
  preset = _root_preset_for_session(
    capability_execution_resolver,
    preference_store,
    saved_preference=stored_preference,
    commercial_account_id=commercial_account_id,
    run_preset=session.model_preset,
  )
  if preset.discarded is not None:
    # R5: base policy applies, never the firm's preset; init's notices carry
    # the user-visible `saved_preset_not_applied`.
    log.warning(
      "Saved model preset not applied | session=%s | reason=%s",
      session.session_id,
      preset.discarded.reason,
    )
  selection_snapshot = capture_selection_snapshot(
    capability_execution_resolver.selection_policy,
    role_map=preset.role_map,
    role_map_source=preset.source,
  )
  request._selection_snapshot = selection_snapshot
  request._selection_provenance = SelectionProvenance(
    role=None,
    role_source=None,
    effort_source="explicit" if request.effort is not None else None,
    preset=(
      SelectionPresetProvenance(
        name=preset.name,
        scope=preset.scope,
        policy_revision=selection_snapshot.policy_revision,
      )
      if preset.name is not None and preset.scope is not None
      else None
    ),
    preset_layer=root_preset_layer(
      capability_execution_resolver.selection_policy,
      chosen_by_session=preset.name is not None,
    ),
  )
  explicit_intent = (
    ModelSelectionIntent(
      model_key=request.model_key,
      effort=request.effort,
      source="explicit_user",
      catalog_revision=request.catalog_revision,
    )
    if request.model_key is not None
    else None
  )
  saved_preference = (
    stored_preference
    if explicit_intent is None and session.model_preset is None
    else None
  )
  capability_execution = capability_execution_resolver.resolve(
    SESSION_DRIVER_CAPABILITY,
    explicit_intent=explicit_intent,
    saved_preference=saved_preference,
    selection_snapshot=selection_snapshot,
  )
  request._bind_session_driver(
    capability_execution=capability_execution,
    capability_execution_resolver=capability_execution_resolver,
  )
  return PreparedChatTurn(
    session_id=session.session_id,
    request=request,
    channel=channel,
    selection_snapshot=selection_snapshot,
  )


_TURN_ALREADY_RUNNING_MESSAGE = "A turn is already running; subscribe via /chat/subscribe"


def turn_already_running_payload(session_id: str) -> dict[str, Any]:
  """The refusal of a second turn on a session: it names the session and the call that ends its turn."""
  return {
    "error": "turn_already_running",
    "message": _TURN_ALREADY_RUNNING_MESSAGE,
    "session_id": session_id,
    "next_call": {"method": "POST", "path": "/chat/cancel", "body": {"session_id": session_id}},
  }


class TurnAlreadyRunningError(HTTPException):
  """A session admits one active turn; the app answers this with `turn_already_running_payload`."""

  def __init__(self, session_id: str) -> None:
    super().__init__(status_code=409, detail=_TURN_ALREADY_RUNNING_MESSAGE)
    self.session_id = session_id


async def _dispatch_chat_turn(
  session: GatewaySession,
  inputs: ChatTurnInputs,
  *,
  turn: SessionStream,
  on_event: Callable[[dict[str, Any]], Awaitable[None]],
  build_chat_runtime: BuildChatRuntime,
  transcript_dir: Path | None,
  publish_lifecycle_events: bool = False,
  prepared_turn: PreparedChatTurn | None = None,
  required_event_delivery: bool = False,
  start_signal: asyncio.Event | None = None,
  on_started: Callable[[], Awaitable[None]] | None = None,
) -> ChatTurnResult:
  """Run one chat turn outside the ASGI response lifecycle.

  When ``start_signal`` is provided, the caller owns the turn slot reservation,
  synchronous attach, and done-callback ``finish_turn``; this task waits on
  ``start_signal`` before executing its first step. When omitted (direct helper
  callers), this coroutine reserves, attaches, and finishes the slot itself.
  """
  event_log = turn.event_log
  self_managed_claim = None
  try:
    if start_signal is not None:
      await start_signal.wait()
    else:
      reserve_outcome = await reserve_turn_with_settle_wait(session, kind="chat")
      if isinstance(reserve_outcome, SlotRefused):
        raise HTTPException(
          status_code=401,
          detail="Session expired before turn could attach",
        )
      if isinstance(reserve_outcome, SlotBusy):
        raise TurnAlreadyRunningError(session.session_id)
      self_managed_claim = reserve_outcome.claim
    approval_settings = await tenant_approval_settings(
      session.approval_store, session_owner_user_id(session), entry="chat turn",
    )
    with pin_approval_settings(approval_settings):
      return await _dispatch_chat_turn_body(
        session,
        inputs,
        turn=turn,
        on_event=on_event,
        build_chat_runtime=build_chat_runtime,
        transcript_dir=transcript_dir,
        publish_lifecycle_events=publish_lifecycle_events,
        prepared_turn=prepared_turn,
        required_event_delivery=required_event_delivery,
        self_managed_claim=self_managed_claim,
        on_started=on_started,
      )
  finally:
    if self_managed_claim is not None:
      session.finish_turn(self_managed_claim, close_stream=_close_turn_stream)
    if getattr(event_log, "defer_terminal_close", False):
      event_log.close()


async def _dispatch_chat_turn_body(
  session: GatewaySession,
  inputs: ChatTurnInputs,
  *,
  turn: SessionStream,
  on_event: Callable[[dict[str, Any]], Awaitable[None]],
  build_chat_runtime: BuildChatRuntime,
  transcript_dir: Path | None,
  publish_lifecycle_events: bool = False,
  prepared_turn: PreparedChatTurn | None = None,
  required_event_delivery: bool = False,
  self_managed_claim: Any | None = None,
  on_started: Callable[[], Awaitable[None]] | None = None,
) -> ChatTurnResult:
  event_log = turn.event_log
  prepared = prepared_turn or await asyncio.to_thread(
    prepare_session_driver_turn,
    session,
    inputs,
    build_chat_runtime=build_chat_runtime,
  )
  if prepared.session_id != session.session_id:
    raise RuntimeError("prepared chat turn belongs to a different session")
  request = prepared.request
  request_id = request.request_id or str(uuid.uuid4())
  context = dict(request.context or {})
  request_metadata = dict(request.metadata or {})
  if inputs.commercial_work_start is not None:
    bind_commercial_work_start_to_request(request, inputs.commercial_work_start)
  # HI-12 Rule 4: after a user stop, agent-initiated continuation turns are
  # suppressed until a subsequent user-initiated turn completes naturally.
  bg_runtime = ensure_session_background_runtime(session)
  is_agent_initiated_turn = _is_agent_initiated_turn_inputs(inputs)
  if prepared_turn is not None:
    _require_turn_not_suppressed_by_user_stop(session, inputs)
  ui_blocks_run = UiBlocksRunContext(
    capability=request.ui_blocks_contract,
    turn_key=uuid.uuid4().hex,
    session_id=session.session_id,
    registry=UiBlocksRunRegistry(),
  )
  request._bind_ui_blocks_run(ui_blocks_run)

  channel = prepared.channel
  log = getattr(build_chat_runtime, "_gateway_log", logging.getLogger("agent_gateway.server"))
  auth_manager = getattr(build_chat_runtime, "_gateway_auth_manager", None)

  sid = session.session_id
  active_turn = turn
  active_turn.session = session
  if active_turn.runner_task is None:
    active_turn.runner_task = asyncio.current_task()
  if self_managed_claim is not None:
    attached = session.attach_turn(self_managed_claim, active_turn)
    if isinstance(attached, SlotLost):
      if attached.reason == "session_retired":
        raise HTTPException(
          status_code=401,
          detail="Session expired before turn could attach",
        )
      raise TurnAlreadyRunningError(session.session_id)
  if on_started is not None:
    await on_started()

  previous_on_event = getattr(event_log, "_on_event", None)
  previous_session_id = getattr(event_log, "_session_id", "")
  fanout_stop = object()
  fanout_queue: asyncio.Queue[Any] = asyncio.Queue()
  fanout_failure: asyncio.Future[BaseException] = (
    asyncio.get_running_loop().create_future()
  )

  async def _fanout_worker() -> None:
    while True:
      event = await fanout_queue.get()
      if event is fanout_stop:
        return
      try:
        await on_event(dict(event))
      except asyncio.CancelledError as exc:
        if required_event_delivery:
          if not fanout_failure.done():
            fanout_failure.set_result(exc)
          return
        raise
      except Exception as exc:
        if required_event_delivery:
          if not fanout_failure.done():
            fanout_failure.set_result(exc)
          return
        log.warning("chat turn event fan-out failed for %s: %s", sid, exc)

  def _record_event(event: Dict[str, Any], event_session_id: str) -> None:
    event_copy = dict(event)
    session.event_history.append(event_copy)
    fanout_queue.put_nowait(event_copy)
    if previous_on_event is not None:
      try:
        previous_on_event(event, event_session_id)
      except Exception:
        pass

  async def _stop_fanout_worker() -> None:
    fanout_queue.put_nowait(fanout_stop)
    await asyncio.gather(fanout_task, return_exceptions=True)

  setattr(event_log, "_on_event", _record_event)
  setattr(event_log, "_session_id", sid)
  fanout_task = asyncio.create_task(_fanout_worker())
  if publish_lifecycle_events:
    _record_event(_chat_run_state_event(sid, "running"), sid)

  runtime: ChatRuntime | None = None
  runner: BuildRunner | None = None
  runner_task: asyncio.Task[Any] | None = None
  selected_content_admission = SelectedContentAdmission()
  selected_content_activity_lease = selected_content_admission.activity_lease
  selected_content_activity_transferred = False

  async def _stop_runner(cause: str) -> None:
    """Stop this turn's runner: mark, cancel, then tear down.

    The order is the invariant (docs/queue/pane-stop-dispatches-planned-tool-after-stopped.md,
    *Stop order*). Nothing awaited here stands between the stop and the
    runner's cancel except one loop pass, which lets a tool call in flight take
    the abort event itself. The disconnect hook (by default the runner's own
    provider-client close) is teardown and runs after the cancel: awaited
    first, it held the cancel for as long as the close took while the model
    call in flight ran on. The runner's own unwinding is awaited in full: it
    writes the usage row, the interrupted record and the outcome of a tool
    call in flight, and none of it waits on the model.
    """
    _request_runner_stop(runner)
    bg_runtime.cancel_foreground_child_subtrees()
    if runtime is None:
      return
    _chat_stream_core.settle_pending_client_tools(session, cause)
    if runner_task is not None and not runner_task.done():
      try:
        await asyncio.sleep(0)
      except asyncio.CancelledError:
        pass
      # The cause travels with the cancel, so the runner's interrupted record
      # names a caller's stop `caller_aborted` rather than a shutdown.
      runner_task.cancel(cause)
    hook = asyncio.ensure_future(runtime.on_disconnect())
    # Read the hook's ending wherever it ends, so a late failure is not left unretrieved.
    hook.add_done_callback(lambda ended: ended.cancelled() or ended.exception())
    if not await _await_stop_teardown(hook, timeout=_STOP_DISCONNECT_HOOK_SECONDS):
      hook.cancel()
      log.warning(
        "on_disconnect for %s still running after %gs; the stop does not wait for it",
        sid,
        _STOP_DISCONNECT_HOOK_SECONDS,
      )
    elif not hook.cancelled() and hook.exception() is not None:
      log.warning("on_disconnect failed for %s: %s", sid, hook.exception())
    if runner_task is not None:
      await _await_stop_teardown(runner_task)
      # Read the runner's ending (a park it re-raised), as the gather here did.
      if not runner_task.cancelled():
        runner_task.exception()

  started_at = float(session.created_at)

  def _emit_terminal(event: Dict[str, Any]) -> None:
    emit_recap_then_terminal(
      event_log,
      event,
      session_id=sid,
      started_at=started_at,
    )

  bearer_keeper_cm = (
    auth_manager.keep_session_bearer_bound(session)
    if auth_manager is not None and hasattr(auth_manager, "keep_session_bearer_bound")
    else None
  )
  if bearer_keeper_cm is not None:
    await bearer_keeper_cm.__aenter__()

  try:
    messages = [_model_to_dict(message) for message in inputs.messages]
    last_user = next((message["content"] for message in reversed(messages) if message.get("role") == "user"), "")
    if not session.initial_message and last_user:
      session.initial_message = str(last_user)
    # Session and count only: chat text never reaches logs at any level.
    log.info("Chat request | session=%s | msgs=%d", sid, len(messages))
    event = {"type": "chat_request", "messages": messages, "context": context}
    if request_metadata:
      event["metadata"] = request_metadata
    pid = gateway_product_id()
    if pid is not None:
      event["product_id"] = pid
    await _write_transcript_async(
      transcript_dir=transcript_dir,
      session_id=sid,
      entry=event,
      user_id=session.user_id,
      channel=channel,
    )

    ui_blocks_token = activate_ui_blocks_run(ui_blocks_run)
    try:
      capability_execution = request.capability_execution
      if capability_execution is None:
        raise RuntimeError(
          "prepared chat turn has no session.driver capability execution"
        )
      capability_bind = capability_execution.bind
      _record_event(
        {
          "type": "capability_bound",
          **capability_bind.to_json(),
        },
        sid,
      )
      runtime = await call_build_chat_runtime(
        build_chat_runtime,
        session=session,
        request=request,
        channel=channel,
        auth_manager=auth_manager,
      )
      if runtime.capability_execution is not capability_execution:
        raise RuntimeError(
          "chat runtime did not preserve the exact session.driver execution"
        )
      selected_content_admitter = getattr(
        build_chat_runtime,
        "_gateway_selected_content_admitter",
        None,
      )
      if selected_content_admitter is not None:
        selected_content_admission = selected_content_admitter(session, request)
        if inspect.isawaitable(selected_content_admission):
          selected_content_admission = await selected_content_admission
        if not isinstance(selected_content_admission, SelectedContentAdmission):
          raise TypeError(
            "selected_content_admitter must return SelectedContentAdmission"
          )
        selected_content_activity_lease = selected_content_admission.activity_lease
        if selected_content_admission.model_context:
          if isinstance(runtime.system_prompt, str):
            runtime.system_prompt = (
              f"{runtime.system_prompt}\n\n{selected_content_admission.model_context}"
            )
          else:
            runtime.system_prompt = [
              *runtime.system_prompt,
              (selected_content_admission.model_context, False),
            ]
      runner = _build_runner_with_started_at(runtime.build_runner, event_log, sid, started_at)
      active_turn.runtime_owner = runner
      if isinstance(getattr(runner, "_task_registry", None), TaskRegistry) and callable(
        getattr(runner, "interrupt_background_task", None)
      ):
        bg_runtime.attach_runner(runner)
        _ensure_session_background_event_hook(
          session,
          bg_runtime,
          transcript_dir=transcript_dir,
          user_event_bus_getter=getattr(build_chat_runtime, "_gateway_user_event_bus_getter", None),
        )
      bind_selected_content = getattr(runner, "bind_selected_content", None)
      if selected_content_admission.bindings and not callable(bind_selected_content):
        raise RuntimeError(
          "chat runner cannot commit selected content"
        )
      if callable(bind_selected_content):
        bind_selected_content(selected_content_admission.bindings)
      set_purpose = getattr(runner, "set_purpose", None)
      if callable(set_purpose):
        set_purpose(runtime.purpose)
      if getattr(runner, "capability_execution", None) is not capability_execution:
        raise RuntimeError(
          "chat runner did not preserve the exact session.driver execution"
        )
    finally:
      reset_ui_blocks_run(ui_blocks_token)
    setattr(event_log, "_gateway_execution_location", runtime.execution_location)
    if runtime.disconnect_handler is None:
      runner_on_disconnect = getattr(runner, "on_disconnect", None)
      if isinstance(runner_on_disconnect, _DisconnectHandler):
        runtime.disconnect_handler = runner_on_disconnect

    _bind_turn_research_file_activity(active_turn, runner)

    if selected_content_activity_lease is not None:
      bind_selected_content_activity = getattr(
        runner,
        "bind_selected_content_activity_lease",
        None,
      )
      if not callable(bind_selected_content_activity):
        raise RuntimeError(
          "chat runner cannot own selected content activity"
        )
      bind_selected_content_activity(selected_content_activity_lease)
      selected_content_activity_transferred = True

    choice_card_record = (
      inputs.metadata.get("choice_card_decision_record")
      if isinstance(inputs.metadata, Mapping)
      else None
    )
    if isinstance(choice_card_record, dict):
      choice_card_event = {
        "type": "choice_card_recorded",
        "session_id": sid,
        "request_id": inputs.request_id,
        "decision": choice_card_record,
      }
      session_log_handle = getattr(session, "agent_session_log", None)
      if session_log_handle is not None:
        await session_log_handle.append(choice_card_event)

    bind_analyst_content = getattr(runner, "bind_analyst_content", None)
    if callable(bind_analyst_content) and any(
      message.get("role") == "user" for message in messages
    ):
      bind_analyst_content(last_user)

    turn_context_msg = getattr(runtime, "turn_context_message", None)
    if turn_context_msg:
      last_context = getattr(session, "last_turn_context_message", None)
      if turn_context_msg != last_context:
        session.last_turn_context_message = turn_context_msg
        for msg in reversed(messages):
          if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
              msg["content"] = f"{content}\n\n{turn_context_msg}" if content else turn_context_msg
            elif isinstance(content, list):
              msg["content"] = [*content, {"type": "text", "text": turn_context_msg}]
            break

    async def run_agent() -> None:
      cancelled = False
      try:
        await runner.run(
          messages=messages,
          system_prompt=runtime.system_prompt,
        )
        if not log_has_terminal(event_log):
          log.warning(
            "chat runner completed without a terminal event for %s; emitting stream-closed error",
            sid,
          )
      except asyncio.CancelledError:
        cancelled = True
        raise
      except ApprovalPark as park:
        terminal = next(
          (
            entry.event for entry in event_log.entries
            if entry.event.get("type") == "stream_complete"
          ),
          None,
        )
        if (
          terminal is None
          or terminal.get("terminal_disposition") != "awaiting_approval"
          or terminal.get("job_id") != park.job_id
          or terminal.get("approval_id") != park.approval_id
          or terminal.get("original_tool_call_id") != park.original_tool_call_id
          or terminal.get("root_turn_id") != park.root_turn_id
        ):
          raise
      except Exception as exc:
        error_text = str(exc)
        log.error(
          "chat runner failed for %s: %s",
          sid,
          error_text,
          exc_info=None if exception_traceback_already_logged(exc) else exc,
        )
        _emit_terminal({"type": "error", "error": error_text})
      finally:
        if not cancelled and not log_has_terminal(event_log):
          _emit_terminal({"type": "error", "error": "stream closed"})

    runner_task = asyncio.create_task(run_agent())
    # shield: a client-disconnect cancel of the enclosing dispatch_task must NOT
    # auto-propagate into runner_task here. The `except asyncio.CancelledError` block
    # below stops the runner through `_stop_runner`, which sets the tool abort_event
    # and yields BEFORE cancelling runner_task, so an in-flight tool call gets the
    # cooperative abort handshake. Plain `await runner_task` cancels runner_task first,
    # pre-empting that handshake — the PR4 (47b91a31) regression this restores.
    if required_event_delivery:
      done, _pending = await asyncio.wait(
        (runner_task, fanout_failure),
        return_when=asyncio.FIRST_COMPLETED,
      )
      if fanout_failure in done:
        delivery_error = fanout_failure.result()
        await _stop_runner("event_delivery_failed")
        raise RuntimeError(
          "required chat turn event delivery failed"
        ) from delivery_error
      await runner_task
    else:
      await asyncio.shield(runner_task)
    if publish_lifecycle_events:
      events = [dict(entry.event) for entry in event_log.entries]
      if _latest_chat_run_state(session, sid) != "cancelled":
        _record_event(_chat_run_state_event(sid, _chat_turn_state_from_events(events)), sid)
  except asyncio.CancelledError as exc:
    cause = str(exc) or (
      "pane_disconnected" if not active_turn.subscribers else "turn_cancelled"
    )
    stop_started = time.monotonic()
    await _stop_runner(cause)
    # The record says what happened. A turn whose own log ends completed (it
    # finished before the stop took effect) is completed, with its answer; any
    # other turn the stop ended is cancelled, as before.
    has_terminal = log_has_terminal(event_log)
    turn_state = (
      _chat_turn_state_from_events([dict(entry.event) for entry in event_log.entries])
      if has_terminal
      else "interrupted"
    )
    if publish_lifecycle_events:
      run_state = "completed" if turn_state == "completed" else "cancelled"
      if _latest_chat_run_state(session, sid) != run_state:
        _record_event(_chat_run_state_event(sid, run_state), sid)
    if not has_terminal:
      if not any(entry.event.get("type") == "interrupted" for entry in event_log.entries):
        event_log.append({"type": "interrupted", "reason": cause})
      _emit_terminal({
        "type": "stream_complete",
        "terminal_disposition": "interrupted",
        "reason": cause,
      })
    log.info(
      "Chat turn stopped | session=%s | cause=%s | %.2fs from the stop to the runner's end | turn_state=%s",
      sid,
      cause,
      time.monotonic() - stop_started,
      turn_state,
    )
    raise
  except Exception as exc:
    if publish_lifecycle_events:
      _emit_terminal({"type": "error", "error": str(exc)})
      _record_event(_chat_run_state_event(sid, "failed"), sid)
    _emit_terminal({"type": "error", "error": "stream failed"})
    raise
  finally:
    if bearer_keeper_cm is not None:
      await bearer_keeper_cm.__aexit__(None, None, None)
    if runner_task is None or runner_task.done():
      _release_turn_research_file_activity(active_turn, runner)
      release_selected_content_activity = getattr(
        runner,
        "release_selected_content_activity_lease_if_owned",
        None,
      )
      if callable(release_selected_content_activity):
        release_selected_content_activity()
    if not selected_content_activity_transferred:
      if selected_content_activity_lease is not None:
        selected_content_activity_lease.release()
    if not log_has_terminal(event_log):
      _emit_terminal({"type": "error", "error": "stream closed"})
    event_log.close()
    # The log's close owns the transcript tail: a client that stopped reading at
    # the terminal never sent the entries after it (the turn's trailing
    # citation_validation record), and no subscriber may be attached at all.
    # Run the catch-up in a single worker-thread batch under the per-session
    # lock so a large turn (tens of thousands of delta entries) never blocks
    # the HTTP event loop.
    catch_up_task = asyncio.create_task(
      _catch_up_turn_transcript_async(
        active_turn,
        event_log,
        transcript_dir=transcript_dir,
        session_id=sid,
        user_id=session.user_id,
        channel=channel,
      )
    )
    try:
      await asyncio.shield(catch_up_task)
    except asyncio.CancelledError:
      await asyncio.gather(catch_up_task, return_exceptions=True)
      raise
    await _stop_fanout_worker()
    setattr(event_log, "_on_event", previous_on_event)
    setattr(event_log, "_session_id", previous_session_id)
    session.pending_tools.clear()
    session.approval_queues.clear()
    _drain_result_queue(session.result_queue)

  if required_event_delivery and fanout_failure.done():
    raise RuntimeError(
      "required chat turn event delivery failed"
    ) from fanout_failure.result()

  events = [dict(entry.event) for entry in event_log.entries]
  end_state = _chat_turn_state_from_events(events)
  if end_state == "completed" and not is_agent_initiated_turn:
    bg_runtime.agent_initiated_turns_suppressed = False
  return ChatTurnResult(
    session_id=sid,
    request_id=request_id,
    state=end_state,
    events=events,
  )


def _init_approval_subsystem(app: FastAPI, config: GatewayServerConfig) -> None:
  subsystem = build_runtime_approval_subsystem(
    audit_hmac_secret=config.audit_hmac_secret_resolver(),
    audit_hmac_key_id=config.audit_hmac_key_id_resolver(),
    tool_input_redactor=config.tool_input_redactor,
    take_custody=False,
  )
  app.state.gateway_approval_audit_writer = subsystem.audit_writer
  app.state.gateway_approval_audit_emitter = subsystem.audit_emitter
  app.state.gateway_approval_store = subsystem.store
  app.state.gateway_approval_policy = subsystem.policy
  app.state.gateway_approval_remote = subsystem.remote
