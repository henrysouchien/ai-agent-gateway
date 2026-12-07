from __future__ import annotations

import asyncio
import copy
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import AbstractSet, TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, TypeVar

from agent_workflow_contracts import AgentCompletionEnvelope, TaskResult

from model_authority.spend_ledger import spend_context
from hank_model_transport.spend_metering import ambient_spend_attrs

from .session import run_attribution_spend_attrs
from .artifact_readback import readback_artifact_ready_event
from .runner_background_tasks import (
  _BACKGROUND_RESULT_ACK_RESULT_KEY,
)
from .runner_session_events import (
  build_tool_call_complete_event as _build_tool_call_complete_event,
  build_tool_call_start_event as _build_tool_call_start_event,
)
from .runner_session_lifecycle import _runner_attr
from .call_row_lane import NO_CALL_REPORT, CURRENT_INPUT_CALL
from .code_execution._frame_reader import retain_session_tool_result
from .code_execution._tool_defs import CODE_EXECUTION_TOOL_NAMES
from .desk_save_wait import confirm_tool_save
from hank_model_transport.policy_imports import role_policy_denies_tool
from .runner_state import (
  ToolResultContext,
  append_deferred_tool_extras,
  model_visible_extra_blocks,
)
from .secret_boundary import (
  SecretBoundary,
  retained_tool_result_preview,
  sanitize_boundary_value,
  sanitize_tool_event,
  sanitization_failure_tool_block,
  sanitization_failure_tool_input,
)
from .skill_context import current_skill
from .tool_policy_registry import PreparedToolCall, ToolInputPreparationError
from .tool_dispatcher_helpers import LocalToolHandler, ToolResult
from .tool_dispatcher_approval_lifecycle import ApprovalPark
from .tool_dispatcher import _SpawningTurn
from .tool_dispatch_classification import (
  DispatchEntry,
  RETRYABLE_OUTCOMES as _RETRYABLE_DISPATCH_OUTCOMES,
  ToolResultSettlement,
  ToolErrorType,
  build_dispatch_record_from_sources,
  classify_semantic_tool_error,
  classify_tool_error_type,
  resolve_dispatch_entry,
  retry_backoff_seconds,
  retry_decision,
)
from .tool_result_aging import INSTRUCTION_RESULT_TOOLS, build_aging_stub
from .tool_display import enrich_display_from_result
from .tool_result_compaction import (
  is_error_tool_result_entry,
  model_tool_result_max_chars,
  project_tool_call_complete_for_stream,
  spill_truncated_tool_results_enabled,
)
from .tool_result_spill import SpillPublication, write_spill_set
from .workflow_evidence_provenance import (
  WORKFLOW_EVIDENCE_PROJECTION_RESULT_KEY as _WORKFLOW_EVIDENCE_PROJECTION_RESULT_KEY,
)
from .workflow_output_attachment import (
  WorkflowOutputAttachment,
  WorkflowOutputAttachmentError,
  accepted_workflow_continuation_run_id,
  completed_workflow_output_attachment,
  record_workflow_output_attachment,
)

if TYPE_CHECKING:
  from model_authority.bind import CapabilityBind
  from hank_model_transport.capability_execution import BoundCapabilityExecution

  from .call_row_lane import CallReport, CallRowReporter
  from .approval_policy import RunContext
  from .approval_route import ApprovalRoute
  from .containment_settings import ContainmentSettings
  from .execution_identity import DispatchIdentity
  from .session import GatewaySession
  from .event_log import EventLog
  from .mcp_client import McpClientManager
  from .task_registry import TaskRegistry
  from .sub_agent import ApprovedCallRef
  from .tool_dispatcher import AdmittedApprovedBinding
  from .tool_result_spill import SpillSink



log = logging.getLogger("agent_gateway.runner")
_SKILL_RUN_ID_RESULT_KEY = "_skill_run_id"
_READABLE_RESOURCE_SNAPSHOT_RESULT_KEY = "_readable_resource_snapshot"
_READABLE_RESOURCE_MAX_CONTENT_BYTES = 2_000_000
_CURRENT_PARENT_SKILL_RUN_ID: ContextVar[str | None] = ContextVar(
  "agent_gateway_parent_skill_run_id", default=None,
)
_T = TypeVar("_T")


async def _await_through_cancel(
  awaitable: Awaitable[_T],
  held: asyncio.CancelledError | None = None,
) -> tuple[_T, asyncio.CancelledError | None]:
  """Run ``awaitable`` to its end even when this task is cancelled meanwhile.

  A tool call whose dispatch returned is recorded whole: its completion on the
  session log and on the turn's event log, never one without the other. A
  cancel that arrives while that record is being written is held and returned
  here (with ``held``, one the caller already holds); the caller re-raises it
  once the record is written, so the stop still ends the run, one record later.

  A stop is never lost: when ``awaitable`` fails while a cancel is held, the
  held cancel is raised from that failure, so the run still ends as stopped
  and its `run_error` record names the failure as the cause.
  """
  task = asyncio.ensure_future(awaitable)
  while not task.done():
    try:
      await asyncio.wait({task})
    except asyncio.CancelledError as exc:
      held = held or exc
  if held is not None and (task.cancelled() or task.exception() is not None):
    failure = None if task.cancelled() else task.exception()
    log.warning(
      "Recording a returned tool call failed while a stop was held; the stop ends the run | exception_type=%s",
      type(failure).__name__ if failure is not None else "CancelledError",
    )
    raise held from failure
  return task.result(), held


def current_parent_skill_run_id() -> str | None:
  return _CURRENT_PARENT_SKILL_RUN_ID.get()


def set_current_parent_skill_run_id(value: str | None) -> Token[str | None]:
  return _CURRENT_PARENT_SKILL_RUN_ID.set(value)


def reset_current_parent_skill_run_id(token: Token[str | None]) -> None:
  _CURRENT_PARENT_SKILL_RUN_ID.reset(token)


@dataclass(frozen=True, slots=True)
class ToolCallOutcome:
  tool_call_id: str
  tool_name: str
  server: str | None
  result: Any
  error: dict[str, Any] | None
  semantic_error: dict[str, Any] | None
  error_type: ToolErrorType | None
  outcome: str
  dispatch_record: dict[str, Any] | None
  result_entry: dict[str, Any]
  extra_blocks: list[dict[str, Any]]
  load_servers: tuple[str, ...] = ()
  load_local_tools: tuple[str, ...] = ()


class ApprovedBindingExecutor(Protocol):
  async def admit_approved_binding(
    self, *, approval_id: str, job_id: str, tool_call_id: str, nonce: str,
  ) -> tuple[AdmittedApprovedBinding | None, dict[str, Any] | None]: ...

  async def execute_admitted_binding(
    self, admitted: AdmittedApprovedBinding, *,
    abort_event: asyncio.Event | None,
    on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
  ) -> ToolResult: ...


class AgentRunnerDispatcher(ApprovedBindingExecutor, Protocol):
  """Dispatcher surface consumed by the runner and tool-execution mixin."""


  def tool_input_schema(self, tool_name: str, server: str | None = None) -> Mapping[str, Any]: ...

  @property
  def mcp_client(self) -> Any: ...

  def bind_tool_definitions(
    self,
    definitions: Sequence[Mapping[str, Any]] | Callable[[], Sequence[Mapping[str, Any]]],
  ) -> None: ...
  def bind_secret_boundary(self, boundary: SecretBoundary) -> None: ...

  def bind_research_file_activity_owner(
    self, ensure_activity: Callable[[Path, int], bool]
  ) -> None: ...

  def replace_capability_bind(self, bind: CapabilityBind | BoundCapabilityExecution) -> None: ...

  def local_tool_handlers(self) -> Mapping[str, LocalToolHandler]: ...

  @property
  def run_context(self) -> RunContext: ...

  def capture_spawning_turn(self) -> _SpawningTurn: ...

  async def execute_approved_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    abort_event: asyncio.Event | None,
    on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
  ) -> ToolResult: ...

  def rebind_run_context(self, run_context: RunContext) -> None: ...

  def fork_child(
    self,
    *,
    event_log: EventLog,
    session_id: str,
    capability_bind: CapabilityBind,
    spawning_turn: _SpawningTurn,
    identity: DispatchIdentity | None,
    session: GatewaySession | None,
    approval_route: ApprovalRoute | None,
    local_handler_scopes: Mapping[
      str, Callable[[LocalToolHandler], LocalToolHandler]
    ] | None = None,
    extra_local_handlers: Mapping[str, LocalToolHandler] | None = None,
    excluded_tools: AbstractSet[str] | Sequence[str] | None = None,
    call_gate: Callable[[str], Mapping[str, Any] | None] | None = None,
  ) -> AgentRunnerDispatcher: ...

  async def dispatch(
    self,
    tool_call_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    *,
    call_index: int = 0,
    advertised_tool_names: AbstractSet[str] | None = None,
    abort_event: asyncio.Event | None = None,
    skill_run_id: str | None = None,
    workspace_dir: str | None = None,
    batch_id: int | str | None = None,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: (
      Callable[[PreparedToolCall], None] | None
    ) = None,
  ) -> ToolResult: ...

  def prepare_tool_call(
    self,
    tool_name: str,
    tool_input: Dict[str, Any],
  ) -> PreparedToolCall: ...

  async def prepare_tool_call_async(
    self,
    tool_name: str,
    tool_input: Dict[str, Any],
  ) -> PreparedToolCall: ...

  async def dispatch_prepared(
    self,
    tool_call_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    *,
    call_index: int = 0,
    advertised_tool_names: AbstractSet[str] | None = None,
    abort_event: asyncio.Event | None = None,
    skill_run_id: str | None = None,
    workspace_dir: str | None = None,
    batch_id: int | str | None = None,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: (
      Callable[[PreparedToolCall], None] | None
    ) = None,
  ) -> ToolResult: ...

  def redact_prepared_tool_input(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> dict[str, object]: ...

  def redact_raw_tool_input_for_history(
    self,
    tool_name: str,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]: ...

  def route_origin_for_tool(self, tool_name: str) -> str | None: ...

  def requires_approval(
    self,
    tool_name: str,
    tool_input: Dict[str, Any],
  ) -> bool: ...

  def requires_approval_prepared(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> bool: ...

  def settle_tool_result(
    self,
    tool_name: str,
    dispatch_entry: DispatchEntry | None,
    result: Any,
    error: Mapping[str, Any] | None,
    semantic_error: Mapping[str, Any] | None = None,
    *,
    prepared_call: PreparedToolCall,
  ) -> ToolResultSettlement: ...


def _canonical_agent_result_payload(result: Any) -> tuple[Any, dict[str, Any] | None]:
  """Serialize only the normalized agent-result wire models.

  Dispatcher handlers are allowed to keep the strongly typed value in-process,
  but the durable tool event and model-visible JSON boundary must never fall
  through ``json.dumps(default=str)``.  This is deliberately not a generic
  Pydantic adapter: only the two admitted parent-facing result contracts cross
  this seam.

  ``AgentCompletionEnvelope.child_evidence`` is stripped here rather than
  dumped: it is runtime provenance the parent runtime consumes, not text the
  model should pay tokens to read, and it rides the same private
  ``ToolResultContext.child_evidence`` channel as the workflow projection
  (D-B4-2).  Returns ``(payload, child_evidence)``.
  """

  if isinstance(result, AgentCompletionEnvelope):
    payload = result.model_dump(mode="json")
    child_evidence = payload.pop("child_evidence", None)
    return payload, (child_evidence if isinstance(child_evidence, dict) else None)
  if isinstance(result, TaskResult):
    return result.model_dump(mode="json"), None
  return result, None


def _is_accepted_ui_blocks_result(tool_name: str, result: Any, error: Any) -> bool:
  if tool_name != "emit_ui_blocks" or error is not None or not isinstance(result, dict):
    return False
  accepted = result.get("accepted")
  return isinstance(accepted, dict) and isinstance(accepted.get("ui_blocks_id"), str)


_TOOL_EXCLUSION_OWNER_TEXT = {
  "role": "the session role's denied tools (role policy)",
  "skill_or_operation_grant": (
    "this skill run's excluded tools (the profile's static excludes, the "
    "skill's declared excludes and, in a delegated run, the tools its "
    "operation grant omits; the run holds only their union, so it cannot "
    "say which one)"
  ),
  "profile": "the profile's static excluded tools",
}


def _tool_excluded_error(
  tool_name: str,
  *,
  run_context: Any,
  is_local: bool,
) -> Dict[str, Any]:
  """Name the set that excludes ``tool_name``; no set names an alternate."""

  role = getattr(run_context, "decider_role", None)
  profile = getattr(run_context, "profile", None)
  profile_name = getattr(run_context, "profile_name", None)
  skill = getattr(run_context, "skill", None)
  if role is not None and role_policy_denies_tool(
    role=role,
    tool_name=tool_name,
    is_local=is_local,
    profile_name=profile_name,
  ):
    owner = "role"
  elif skill:
    # sub_agent.py merges the skill's excludes and the tools operation
    # admission left out of the grant into one `excluded_tools` set before
    # this runner exists, and the run context carries no grant, so the
    # owner names both rather than asserting the skill.
    owner = "skill_or_operation_grant"
  else:
    owner = "profile"
  data: Dict[str, Any] = {"excluding_owner": owner}
  if profile:
    data["profile"] = profile
  if skill:
    data["skill"] = skill
  if owner == "role":
    data["role"] = role
  return {
    "code": "tool_excluded",
    "message": (
      f"Tool '{tool_name}' is excluded by {_TOOL_EXCLUSION_OWNER_TEXT[owner]} "
      "and is not available in this run, so it did not run; calling it again in "
      "this run returns this same result. The run's other tools are unaffected."
    ),
    "data": data,
    "next_call": None,
  }


def _readable_resource_created_at(timestamp: float) -> str:
  return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _readable_resource_event_from_snapshot(
  runner: Any,
  snapshot: Any,
  *,
  tool_call_id: str,
  tool_name: str,
  timestamp: float,
) -> dict[str, Any] | None:
  def _drop(reason: str) -> None:
    # One bounded warning per dropped snapshot: the producer is our own
    # memory_write handler (_memory_write_readable_resource_snapshot), so a
    # drop here is a producer/consumer contract break that must be visible.
    log.warning(
      "Dropping readable-resource snapshot from tool %s (%s): %s",
      tool_name,
      tool_call_id,
      reason,
    )
    return None

  if not isinstance(snapshot, dict):
    return _drop("snapshot is not a mapping")
  content = snapshot.get("content")
  if not isinstance(content, str) or not content.strip():
    return _drop("content is missing or empty")
  content_bytes_payload = content.encode("utf-8")
  content_sha256 = snapshot.get("content_sha256")
  if not isinstance(content_sha256, str) or not content_sha256.strip():
    return _drop("content_sha256 is missing")
  normalized_sha256 = content_sha256.lower()
  if hashlib.sha256(content_bytes_payload).hexdigest() != normalized_sha256:
    return _drop("content_sha256 does not match the content")
  content_bytes = snapshot.get("content_bytes")
  if not isinstance(content_bytes, int) or isinstance(content_bytes, bool):
    return _drop("content_bytes is not an int")
  if content_bytes != len(content_bytes_payload):
    return _drop("content_bytes does not match the encoded content length")
  source_path = snapshot.get("source_path")
  if not isinstance(source_path, str) or not source_path.strip():
    return _drop("source_path is missing")
  contract_name = snapshot.get("contract_name")
  if not isinstance(contract_name, str) or not contract_name.strip():
    return _drop("contract_name is missing")
  content_type = snapshot.get("content_type")
  content_class = snapshot.get("content_class")
  content_snapshot_id = snapshot.get("content_snapshot_id")
  if not isinstance(content_snapshot_id, str) or not content_snapshot_id.strip():
    return _drop("content_snapshot_id is missing")
  truncated = snapshot.get("truncated")
  if not isinstance(truncated, bool):
    return _drop("truncated is not a bool")

  served_content = content
  served_bytes = content_bytes
  served_sha256 = normalized_sha256
  served_truncated = truncated
  spill_ref: str | None = None
  spill_path: str | None = None
  oversized_compacted = False
  if len(content_bytes_payload) > _READABLE_RESOURCE_MAX_CONTENT_BYTES:
    oversized_compacted = True
    served_truncated = True
    sink = getattr(runner, "_spill_dir_provider", None)
    if sink is not None and spill_truncated_tool_results_enabled():
      try:
        publication = write_spill_set(
          sink=sink,
          tool_name=f"readable_resource_{tool_name}",
          tool_use_id=tool_call_id,
          content=content,
          model_max_chars=min(_READABLE_RESOURCE_MAX_CONTENT_BYTES, 48_000),
        )
        spill_ref = publication.spill_ref
        spill_path = publication.abspath
      except Exception as exc:
        log.warning(
          "Failed to spill oversized readable-resource snapshot from tool %s (%s): %s",
          tool_name,
          tool_call_id,
          exc,
        )
    notice = (
      f"\n\n[readable resource compacted: full {content_bytes} bytes exceeded "
      f"{_READABLE_RESOURCE_MAX_CONTENT_BYTES}-byte inline bound"
      + (f"; full payload spilled at {spill_ref}" if spill_ref else "")
      + "]"
    )
    notice_bytes = notice.encode("utf-8")
    head_budget = max(1, _READABLE_RESOURCE_MAX_CONTENT_BYTES - len(notice_bytes))
    head_text = content_bytes_payload[:head_budget].decode("utf-8", errors="ignore")
    served_content = head_text + notice
    served_payload = served_content.encode("utf-8")
    served_bytes = len(served_payload)
    served_sha256 = hashlib.sha256(served_payload).hexdigest()
    log.warning(
      "Compacted oversized readable-resource snapshot from tool %s (%s): full_bytes=%d served_bytes=%d spill_ref=%s",
      tool_name,
      tool_call_id,
      content_bytes,
      served_bytes,
      spill_ref or "none",
    )

  # An autonomous run's control id is the signed run context's request id, never an ambient
  # env name (the child env strips it). An interactive session's control run id is the
  # session id (readable_resources._chat_event_sources keys chat resources by it). An
  # unsigned autonomous context carries none; the session id still names the owner.
  run_context = runner._dispatcher.run_context
  session_id = str(runner._full_session_id).strip()
  control_run_id = (
    str(run_context.request_id if run_context.autonomous else session_id).strip() or None
  )
  seed = "\0".join([control_run_id or "", tool_call_id, source_path, normalized_sha256])
  resource_id = f"rr:{hashlib.sha256(seed.encode('utf-8')).hexdigest()}"
  skill_run_id = str(getattr(runner, "_skill_run_id", "") or "").strip() or f"tool:{tool_call_id}"
  event: dict[str, Any] = {
    "type": "readable_resource_ready",
    "resource_id": resource_id,
    "run_id": control_run_id,
    "control_run_id": control_run_id,
    "session_id": session_id,
    "skill_run_id": skill_run_id,
    "contract_name": contract_name.strip(),
    "content_type": content_type,
    "content_class": content_class,
    "content_snapshot_id": content_snapshot_id.strip(),
    "content_sha256": served_sha256,
    "content_bytes": served_bytes,
    "content": served_content,
    "truncated": served_truncated,
    "title": str(snapshot.get("title") or source_path),
    "source_path": source_path,
    "tool_name": str(snapshot.get("tool_name") or tool_name),
    "tool_call_id": tool_call_id,
    "created_at": _readable_resource_created_at(timestamp),
    "ts": timestamp,
  }
  if oversized_compacted:
    event["full_content_bytes"] = content_bytes
    event["full_content_sha256"] = normalized_sha256
    event["compacted_from_oversized"] = True
    if spill_ref is not None:
      event["spill_ref"] = spill_ref
    if spill_path is not None:
      event["spill_path"] = spill_path
  for key in ("byte_start", "byte_end"):
    value = snapshot.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
      event[key] = value
  return event


# A refusal's model-visible repair facts ride in ``error.data``, the one place
# the model reads them: FMS doors write them there, and every other producer
# sets them top-level on its error dict, carried over here. ``next_call`` keeps
# an explicit ``None`` — "no repair call" is the producer's answer too.
_MODEL_VISIBLE_ERROR_KEYS = ("tool_usage_hint", "next_call", "missing_keys", "fix", "details")


def _model_error_data(
  error: Dict[str, Any],
  *,
  result: Any = None,
  semantic_error: Mapping[str, Any] | None = None,
) -> Dict[str, Any] | None:
  raw_data = error.get("data")
  data: Dict[str, Any] = dict(raw_data) if isinstance(raw_data, dict) else {}
  for key in _MODEL_VISIBLE_ERROR_KEYS:
    if key in error and key not in data:
      data[key] = error[key]
  if "type" in error:
    owner_type = error["type"]
    data["type"] = (
      owner_type.strip()
      if isinstance(owner_type, str) and owner_type.strip()
      else "operational_failure"
    )
  elif "type" in data and not (isinstance(data["type"], str) and data["type"].strip()):
    data["type"] = "operational_failure"
  else:
    data["type"] = classify_tool_error_type(error, result, semantic_error)
  return data


def _error_with_model_error_data(error: Dict[str, Any]) -> Dict[str, Any]:
  data = _model_error_data(error)
  if data is None or error.get("data") == data:
    return error
  enriched = dict(error)
  enriched["data"] = data
  return enriched


def retained_tool_result_entry(
  result_entry: Dict[str, Any],
  *,
  boundary: SecretBoundary | None,
) -> Dict[str, Any]:
  """The boundary projection of one `tool_result` entry, for retained copies.

  `result_entry` stays the raw live model source; durable previews, final
  blocks, streamed copies and spill files are cut from this projection, which
  is taken before any model or stream limit. A failed projection yields a
  tombstone block whose `tool_use_id` is projected on its own, so the result
  still pairs with its call. `result_entry` is not mutated.
  """
  retained = sanitize_boundary_value(
    result_entry,
    sink="tool_result",
    boundary=boundary,
  )
  if isinstance(retained, dict):
    return retained
  tombstone = sanitization_failure_tool_block("tool_result")
  safe_identity = sanitize_boundary_value(
    {"tool_use_id": result_entry.get("tool_use_id")},
    sink="tool_result",
    boundary=boundary,
  )
  if isinstance(safe_identity, dict):
    tombstone.update(safe_identity)
  return tombstone


class RunnerToolExecutionMixin:
  if TYPE_CHECKING:
    _batch_id: str | None
    _containment: ContainmentSettings
    _spill_dir_provider: SpillSink | None
    _tool_result_aging_spill_failure_logged: bool
    _tool_result_aging_stubs: dict[str, str]
    _disconnected: bool
    _dispatcher: AgentRunnerDispatcher
    _excluded_tools: set[str]
    _dispatcher_accepts_abort_event: bool
    _dispatcher_accepts_skill_run_context: bool
    _full_session_id: str
    _gateway_session: GatewaySession | None
    _last_assistant_message_seq: int | None
    _mcp_client: McpClientManager | None
    _pending_background_result_acks: dict[
      str,
      tuple[str, int],
    ]
    _pending_workflow_output_attachments: dict[
      str,
      WorkflowOutputAttachment,
    ]
    _request_id: str
    _usage_user_id: str
    _secret_boundary: SecretBoundary
    _sid: str
    _skill_run_id: str | None
    _job_id: str | None
    _task_registry: TaskRegistry
    _tool_abort_event: asyncio.Event
    # Expected duration of a local tool call, a measurement logged when
    # exceeded; never a deadline.
    _tool_call_timeout: float | None
    _workspace_dir: str | None

    @staticmethod
    def _annotate_result(
      result: Any,
      tool_name: str = "",
    ) -> Any: ...

    def _append(self, event: Dict[str, Any]) -> Any | None: ...

    async def _append_durable_event(
      self,
      event: Dict[str, Any],
    ) -> Any | None: ...

    async def _call_on_tool_result(
      self,
      ctx: ToolResultContext,
    ) -> List[Dict[str, Any]]: ...

    def _call_on_tool_timing(
      self,
      *,
      tool_name: str,
      server: str | None,
      duration_ms: int,
      is_error: bool,
      result_bytes: int,
      tool_call_id: str | None = None,
      request_id: str | None = None,
    ) -> None: ...

    def _compact_model_tool_result_entry(
      self,
      result_entry: Dict[str, Any],
      *,
      tool_name: str,
      on_spill_publication: Callable[[SpillPublication], None] | None = None,
      max_chars: int | None = None,
      retained_entry: Dict[str, Any] | None = None,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]: ...

    def _display_for_tool(
      self,
      tool_name: str,
      redacted_input: Dict[str, Any] | None,
    ) -> Dict[str, str] | None: ...

    def _effective_excluded_tools(self) -> set[str]: ...

    @staticmethod
    def _make_error_result(
      tool_use_id: str,
      code: str,
      message: str,
      sub_code: str = "",
      data: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]: ...

    def _rebuild_filtered_tool_definitions(
      self,
      base_kwargs: Dict[str, Any],
    ) -> None: ...

    def _newly_exposed_tool_names(
      self,
      base_kwargs: Dict[str, Any],
      advertised_before: frozenset[str],
    ) -> List[str]: ...

    def _refresh_tools(
      self,
      base_kwargs: Dict[str, Any],
      _new_servers: List[str],
    ) -> None: ...

    async def _acknowledge_input_answer(
      self, call_seq: int | None, decision_id: str, answer_digest: str,
    ) -> None: ...

  # The run owner's child hands its reporter to every runner it builds; a runner
  # outside such a child has none.
  _call_row_reporter: CallRowReporter | None = None

  def bind_call_row_reporter(self, reporter: CallRowReporter) -> None:
    self._call_row_reporter = reporter

  async def _report_call_intent(self, tool_id: str, tool_name: str) -> CallReport:
    reporter = self._call_row_reporter
    if reporter is None:
      return NO_CALL_REPORT
    return await reporter.report_intent(tool_call_id=tool_id, tool_name=tool_name)

  def _report_call_parked(self, report: CallReport, park: ApprovalPark) -> None:
    # The approval's own id names the call's row to the run owner; the report
    # never waits and never fails or delays the park.
    reporter = self._call_row_reporter
    if reporter is not None and report.call_seq is not None:
      reporter.report_parked(report.call_seq, park.approval_id)

  def _report_call_closed(
    self,
    report: CallReport,
    *,
    in_flight: bool,
    began: bool,
    input_answered: bool = False,
  ) -> None:
    # The row closes with what this exit observed. A dispatch still awaiting
    # has an external outcome nobody saw, so the row stays open and the reaper
    # reads it undecided; a call that never dispatched ran nothing; a call
    # whose attempt returned has an outcome, tool errors included.
    reporter = self._call_row_reporter
    if reporter is None or report.call_seq is None or report.refusal is not None:
      return
    if in_flight or input_answered:
      return
    reporter.report_outcome(report.call_seq, "completed" if began else "not_dispatched")

  @staticmethod
  def _bind_input_call(
    tool_name: str, report: CallReport, tool_id: str,
  ) -> Token[tuple[int, str] | None] | None:
    if tool_name == "request_input" and report.call_seq is not None:
      return CURRENT_INPUT_CALL.set((report.call_seq, tool_id))
    return None

  @staticmethod
  def _restore_input_call(token: Token[tuple[int, str] | None] | None) -> None:
    if token is not None:
      CURRENT_INPUT_CALL.reset(token)

  @staticmethod
  def _input_call_answered(tool_name: str, error: object, semantic_error: object) -> bool:
    return tool_name == "request_input" and error is None and semantic_error is None

  async def _acknowledge_input_tool_result(
    self, tool_name: str, report: CallReport, result: object, error: object, semantic_error: object,
  ) -> None:
    if not self._input_call_answered(tool_name, error, semantic_error):
      return
    if not isinstance(result, dict):
      raise TypeError("request_input result must carry its decision and answer digest")
    decision_id, answer_digest = result["decision_id"], result["answer_digest"]
    if not isinstance(decision_id, str) or not isinstance(answer_digest, str):
      raise TypeError("request_input decision and answer digest must be strings")
    await self._acknowledge_input_answer(report.call_seq, decision_id, answer_digest)

  def bind_resume_approved_call(
    self,
    approved_call: ApprovedCallRef,
    executor: ApprovedBindingExecutor,
  ) -> None:
    """Install the host-selected call for replay inside this child's run."""
    self._resume_approved_call: ApprovedCallRef | None = approved_call
    self._resume_approved_executor = executor

  def _tool_result_aging_receipt(
    self,
    *,
    tool_id: str,
    tool_name: str,
    live_entry: Dict[str, Any],
    retained_entry: Dict[str, Any],
    spill_publication: SpillPublication | None,
    failed: bool,
  ) -> tuple[str | None, SpillPublication | None]:
    """Register the stub a large data result is replaced by once it ages.

    Returns ``(stub, publication)``; ``publication`` is the spill this call
    wrote for the stub (``None`` when truncation already spilled, or when no
    stub was registered). Kind and size are decided here and nowhere else:
    only a successful result of a tool outside ``INSTRUCTION_RESULT_TOOLS``
    whose model-visible content exceeds ``tool_result_aging_min_chars`` ages.
    The stub and its spill come from the retained (boundary-projected)
    content, never the raw live text. Without a readable spill sink, or when
    the spill write fails, nothing is registered and the result never ages.
    """
    stubs = getattr(self, "_tool_result_aging_stubs", None)
    containment = getattr(self, "_containment", None)
    if (
      stubs is None
      or containment is None
      or failed
      or containment.tool_result_aging_after_replies is None
      or tool_name in INSTRUCTION_RESULT_TOOLS
    ):
      return None, None
    live_content = live_entry.get("content")
    retained_content = retained_entry.get("content")
    if (
      not isinstance(live_content, str)
      or not isinstance(retained_content, str)
      or len(live_content) <= containment.tool_result_aging_min_chars
      or live_entry.get("is_error")
      or is_error_tool_result_entry(retained_entry, retained_content)
    ):
      return None, None
    sink = self._spill_dir_provider
    if sink is None or not sink.capabilities.spill_read or not spill_truncated_tool_results_enabled():
      return None, None
    publication: SpillPublication | None = None
    if spill_publication is not None:
      spill_ref = spill_publication.spill_ref
    else:
      try:
        publication = write_spill_set(
          sink=sink,
          tool_name=tool_name,
          tool_use_id=tool_id,
          content=retained_content,
          model_max_chars=model_tool_result_max_chars(),
        )
      except Exception as exc:
        if not getattr(self, "_tool_result_aging_spill_failure_logged", False):
          self._tool_result_aging_spill_failure_logged = True
          log.warning(
            "[%s] Tool %s result cannot age: spill failed: %s",
            self._sid,
            tool_name,
            exc,
            exc_info=True,
          )
        return None, None
      spill_ref = publication.spill_ref
    stub = build_aging_stub(retained_content, tool_name=tool_name, spill_ref=spill_ref)
    if len(stub) >= len(live_content):
      return None, publication
    stubs[tool_id] = stub
    return stub, publication

  async def _execute_resume_approved_call(
    self,
    messages: List[Dict[str, Any]],
    base_kwargs: Dict[str, Any],
  ) -> None:
    approved_call = getattr(self, "_resume_approved_call", None)
    if approved_call is None:
      return
    self._resume_approved_call = None
    tool_use = next(
      block
      for message in messages
      if isinstance(message.get("content"), list)
      for block in message["content"]
      if block.get("type") == "tool_use" and block.get("id") == approved_call.tool_call_id
    )
    result_block, _, extra_blocks = await self._execute_single_tool(
      approved_call.tool_call_id,
      tool_use["name"],
      tool_use["input"],
      base_kwargs,
      approved_call=approved_call,
    )
    for message in messages:
      content = message.get("content")
      if not isinstance(content, list) or not any(
        block.get("type") == "tool_result"
        and block.get("tool_use_id") == approved_call.tool_call_id
        for block in content
      ):
        continue
      replaced = [
        result_block
        if block.get("type") == "tool_result"
        and block.get("tool_use_id") == approved_call.tool_call_id
        else block
        for block in content
      ]
      append_deferred_tool_extras(replaced, model_visible_extra_blocks(extra_blocks))
      message["content"] = replaced

  async def _execute_single_tool(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    base_kwargs: Dict[str, Any],
    call_index: int = 0,
    *,
    approved_call: ApprovedCallRef | None = None,
  ) -> Tuple[Dict[str, Any], str, List[Dict[str, Any]]]:
    outcome = await self.execute_tool_call(
      tool_id, tool_name, tool_input, call_index=call_index,
      approved_call=approved_call,
      advertised_tool_names=base_kwargs.get("_request_advertised_tool_names"),
      _base_kwargs=base_kwargs,
    )
    return outcome.result_entry, outcome.tool_name, outcome.extra_blocks

  async def execute_tool_call(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    *,
    call_index: int = 0,
    approved_call: ApprovedCallRef | None = None,
    prepared_call: PreparedToolCall | None = None,
    advertised_tool_names: AbstractSet[str] | None = None,
    _base_kwargs: Dict[str, Any] | None = None,
  ) -> ToolCallOutcome:
    base_kwargs = _base_kwargs if _base_kwargs is not None else {}
    if advertised_tool_names is None:
      advertised_tool_names = base_kwargs.get("_request_advertised_tool_names")
    run_owner = (
      str(self._gateway_session.risk_user_id)
      if self._gateway_session is not None and self._gateway_session.risk_user_id > 0
      else self._usage_user_id
    )
    with spend_context(
      run_owner=run_owner,
      session_id=self._full_session_id,
      request_id=self._request_id,
      run_id=self._skill_run_id or None,
      skill=current_skill(),
    ), ambient_spend_attrs(
      **run_attribution_spend_attrs(getattr(self._gateway_session, "run_attribution", None))
    ):
      return await self._execute_tool_call_unattributed(
        tool_id, tool_name, tool_input, base_kwargs, call_index,
        approved_call=approved_call,
        prepared_call=prepared_call,
        advertised_tool_names=advertised_tool_names,
      )

  async def _execute_tool_call_unattributed(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    base_kwargs: Dict[str, Any],
    call_index: int = 0,
    *,
    approved_call: ApprovedCallRef | None = None,
    prepared_call: PreparedToolCall | None = None,
    advertised_tool_names: AbstractSet[str] | None = None,
  ) -> ToolCallOutcome:
    json_module = _runner_attr(self, "json", json)
    logger = _runner_attr(self, "log", log)
    time_module = _runner_attr(self, "time", time)
    asyncio_module = _runner_attr(self, "asyncio", asyncio)
    cancelled_error_type = getattr(asyncio_module, "CancelledError", asyncio.CancelledError)
    parent_skill_run_id = (
      getattr(self, "_parent_skill_run_id", None)
      or getattr(getattr(self._dispatcher, "run_context", None), "parent_skill_run_id", None)
    )
    parent_skill_run_id = (
      parent_skill_run_id.strip()
      if isinstance(parent_skill_run_id, str) and parent_skill_run_id.strip()
      else None
    )
    def _cancellation_requested() -> bool:
      current_task = asyncio_module.current_task()
      return self._disconnected or (
        current_task is not None and current_task.cancelling() > 0
      )
    if _cancellation_requested():
      raise cancelled_error_type("caller_aborted")

    incoming_prepared_call = prepared_call
    prepared_call = PreparedToolCall(tool_input)
    preparation_failed = False
    preparation_error: Dict[str, Any] | None = None
    if approved_call is None:
      if incoming_prepared_call is not None:
        if type(incoming_prepared_call) is not PreparedToolCall:
          raise TypeError("prepared_call must be an exact PreparedToolCall")
        prepared_call = incoming_prepared_call
        tool_input = prepared_call.materialize_input()
      else:
        parent_scope_token = (
          set_current_parent_skill_run_id(parent_skill_run_id)
          if parent_skill_run_id is not None else None
        )
        try:
          candidate = await self._dispatcher.prepare_tool_call_async(tool_name, tool_input)
          if type(candidate) is not PreparedToolCall:
            raise TypeError("prepare_tool_call must return exact PreparedToolCall")
          prepared_call = candidate
          tool_input = prepared_call.materialize_input()
        except ToolInputPreparationError as exc:
          preparation_error = exc.materialize_error()
          preparation_failed = True
        except Exception as exc:
          logger.error(
            "[%s] Tool input preparation failed for %s | exception_type=%s",
            self._sid,
            tool_name,
            type(exc).__name__,
          )
          preparation_failed = True
        finally:
          if parent_scope_token is not None:
            reset_current_parent_skill_run_id(parent_scope_token)
    executed_prepared_call = prepared_call
    if _cancellation_requested():
      raise cancelled_error_type("caller_aborted")

    def capture_executed_prepared_call(call: PreparedToolCall) -> None:
      nonlocal executed_prepared_call
      if type(call) is not PreparedToolCall:
        raise TypeError("executed call must be an exact PreparedToolCall")
      executed_prepared_call = call

    redacted = (
      self._dispatcher.redact_raw_tool_input_for_history(
        tool_name,
        tool_input,
      )
      if preparation_failed
      else self._dispatcher.redact_prepared_tool_input(
        tool_name,
        prepared_call,
      )
    )
    redacted = sanitize_boundary_value(
      redacted,
      sink="tool_input",
      boundary=getattr(self, "_secret_boundary", None),
    )
    redacted_tool_input = (
      redacted
      if isinstance(redacted, dict)
      else sanitization_failure_tool_input()
    )
    tool_input_preview = json_module.dumps(
      redacted_tool_input,
      default=str,
    )[:200]
    logger.info(
      "[%s] Tool call: %s | input=%s",
      self._sid,
      tool_name,
      tool_input_preview,
      extra={
        "data": {
          "event": "tool_call",
          "session_id": self._sid,
          "tool": tool_name,
          "input_preview": tool_input_preview,
        }
      },
    )

    tool_t0 = time_module.time()
    server = self._mcp_client.get_server_for_tool(tool_name) if self._mcp_client is not None else None
    get_provider_id = (
      getattr(self._mcp_client, "get_provider_id_for_tool", None)
      if self._mcp_client is not None
      else None
    )
    provider_id = (
      self._mcp_client.get_provider_id_for_tool(tool_name)
      if callable(get_provider_id) and self._mcp_client is not None
      else None
    )
    get_policy_tool_name = (
      getattr(self._mcp_client, "get_policy_tool_name", None)
      if self._mcp_client is not None
      else None
    )
    original_tool_name = (
      self._mcp_client.get_policy_tool_name(tool_name)
      if (
        callable(get_policy_tool_name)
        and self._mcp_client is not None
        and server is not None
      )
      else tool_name
    )
    route_origin = None
    route_origin_for_tool = getattr(self._dispatcher, "route_origin_for_tool", None)
    if callable(route_origin_for_tool):
      route_origin = self._dispatcher.route_origin_for_tool(tool_name)
    dispatch_entry = resolve_dispatch_entry(
      tool_name,
      origin=route_origin,
      server=server,
      original_tool_name=original_tool_name,
      provider_id=provider_id,
    )
    display = self._display_for_tool(tool_name, redacted_tool_input)
    tool_start_event = _runner_attr(
      self,
      "_build_tool_call_start_event",
      _build_tool_call_start_event,
    )(
      tool_call_id=tool_id,
      tool_name=tool_name,
      tool_input=redacted_tool_input,
      call_index=call_index,
      server=server,
      started_at=tool_t0,
      parent_assistant_message_seq=self._last_assistant_message_seq,
    )
    if display is not None:
      tool_start_event["display"] = display
    # The start reaches both logs or neither: a stop that lands on the durable
    # append ends the run after the turn's event log has the start too, and
    # the run's closure then records the undispatched call interrupted.
    _, start_cancel = await _await_through_cancel(
      self._append_durable_event(tool_start_event)
    )
    self._append(tool_start_event)
    if start_cancel is not None:
      raise start_cancel
    input_call_token = None
    call_report = NO_CALL_REPORT
    dispatch_in_flight = False
    dispatch_began = False
    result: Optional[Any] = None
    error: Optional[Dict[str, Any]] = None
    semantic_error: Optional[Dict[str, Any]] = None
    cancelled_exc: BaseException | None = None
    approval_park: ApprovalPark | None = None
    settled_exit: tuple[dict[str, Any], dict[str, Any]] | None = None
    dispatch_attempts = 1
    dispatch_retries_exhausted = False
    settled_result: ToolResultSettlement | None = None
    outcome_inputs_changed = False
    result_bytes = 0
    duration_ms = 0
    load_servers_signal: Optional[List[str]] = None
    load_local_tools_signal: Optional[List[str]] = None
    advertised_before: frozenset[str] = frozenset()
    readable_resource_snapshot: dict[str, Any] | None = None
    child_evidence: dict[str, Any] | None = None
    background_result_ack: tuple[str, int] | None = None
    workflow_output_attachment: WorkflowOutputAttachment | None = None
    superseded_continuation_run_id: str | None = None
    registry_scope = copy.copy(self._dispatcher.run_context.registry_scope)
    admission_failed = False

    try:
      if _cancellation_requested():
        raise cancelled_error_type("caller_aborted")
      if preparation_failed:
        error = preparation_error or {
          "code": "tool_input_preparation_failed",
          "message": (
            f"Tool '{tool_name}' input could not be prepared for dispatch."
          ),
        }
      elif tool_name in self._effective_excluded_tools():
        error = _tool_excluded_error(
          tool_name,
          run_context=getattr(self._dispatcher, "run_context", None),
          is_local=server is None,
        )
      elif (
        # A run owner's child reports a call that is about to dispatch, and
        # only that call; a refused one is settled like the refusals above: the
        # start, this error, and the matching complete event.
        call_report := await self._report_call_intent(tool_id, tool_name)
      ).refusal is not None:
        error = call_report.refusal
      else:
        input_call_token = self._bind_input_call(tool_name, call_report, tool_id)
        dispatch_kwargs: Dict[str, Any] = {"call_index": call_index}
        if getattr(self, "_dispatcher_accepts_advertised_tool_names", False):
          dispatch_kwargs["advertised_tool_names"] = advertised_tool_names
        dispatch_kwargs["allow_uncertain_mcp_replay"] = False
        if self._dispatcher_accepts_abort_event:
          dispatch_kwargs["abort_event"] = self._tool_abort_event
        if self._dispatcher_accepts_skill_run_context:
          dispatch_kwargs["skill_run_id"] = self._skill_run_id
          dispatch_kwargs["workspace_dir"] = self._workspace_dir
          if getattr(self, "_batch_id", None) is not None:
            dispatch_kwargs["batch_id"] = self._batch_id
        if getattr(self, "_dispatcher_accepts_readable_resource_snapshot", False) and tool_name == "memory_write":
          dispatch_kwargs["capture_readable_resource_snapshot"] = True
        dispatch_kwargs["on_executed_prepared_call"] = (
          capture_executed_prepared_call
        )
        needs_approval = approved_call is not None
        requires_approval_fn = getattr(
          self._dispatcher, "requires_approval_prepared", None
        )
        if approved_call is None and requires_approval_fn is not None:
          try:
            needs_approval = requires_approval_fn(
              tool_name,
              prepared_call,
            )
          except Exception:
            pass
        # A tool call runs to its result; only the abort ends it early
        # (GP19/GA-N2). `_tool_call_timeout` is the expected duration of a
        # local tool: past it one warning is logged and the call keeps
        # running. Tools whose duration is not the runner's to expect carry no
        # expectation: an MCP tool (McpClientManager measures it against its
        # registration), LLM work (run_agent, run_name_pipeline, workflow_run;
        # liveness is the event-gap stall watchdog and the child activity
        # guard, operator rulings 2026-08-01 and 2026-09-28),
        # get_background_result, and an approval-gated call (it waits on a
        # person).
        expected_seconds = (
          None
          if (
            server is not None
            or tool_name in {"run_agent", "run_name_pipeline", "workflow_run", "get_background_result"}
            or needs_approval
          )
          else self._tool_call_timeout
        )
        # B-2: one bounded retry loop owns transient dispatch
        # failure; its bound is the attempt count, never a clock. MCP tools are
        # exactly where 429 and transport failures actually appear. The
        # tool_call_start event was appended before this loop and is never
        # re-emitted; `attempts` carries the multiplicity. Approval-gated calls
        # never retry (no approval re-entry), and the abort event is checked
        # between attempts.
        while True:
          result = None
          error = None
          if approved_call is not None:
            admitted, error = await self._resume_approved_executor.admit_approved_binding(
              approval_id=approved_call.approval_id,
              job_id=approved_call.job_id,
              tool_call_id=approved_call.tool_call_id,
              nonce=approved_call.nonce,
            )
            admission_failed = error is not None
            if admission_failed:
              dispatch_coro = None
            else:
              assert admitted is not None
              registry_scope = copy.copy(admitted.registry_scope)
              dispatch_coro = self._resume_approved_executor.execute_admitted_binding(
                admitted,
                abort_event=self._tool_abort_event,
                on_executed_prepared_call=capture_executed_prepared_call,
              )
          else:
            dispatch_coro = self._dispatcher.dispatch_prepared(
              tool_id, tool_name, prepared_call, **dispatch_kwargs,
            )
          expectation_timer = (
            asyncio.get_running_loop().call_later(
              expected_seconds,
              logger.warning,
              "[%s] Tool %s exceeded its expected %gs; still waiting for its result",
              self._sid,
              tool_name,
              expected_seconds,
            )
            if expected_seconds is not None
            else None
          )
          parent_scope_token = (
            set_current_parent_skill_run_id(parent_skill_run_id)
            if parent_skill_run_id is not None else None
          )
          try:
            if dispatch_coro is not None:
              dispatch_began = True
              dispatch_in_flight = True
              result, error = await dispatch_coro
              dispatch_in_flight = False
          finally:
            if parent_scope_token is not None:
              reset_current_parent_skill_run_id(parent_scope_token)
            if expectation_timer is not None:
              expectation_timer.cancel()

          attempt_result = self._dispatcher.settle_tool_result(
            tool_name,
            dispatch_entry,
            result,
            error,
            prepared_call=executed_prepared_call,
          )
          attempt_outcome = attempt_result.outcome
          settled_result = attempt_result
          abort_event = getattr(self, "_tool_abort_event", None)
          aborted = bool(abort_event is not None and abort_event.is_set())
          if (
            retry_decision(
              dispatch_entry,
              attempt_outcome,
              dispatch_attempts,
              needs_approval=bool(needs_approval),
              aborted=aborted,
            )
            != "retry"
          ):
            dispatch_retries_exhausted = (
              dispatch_attempts > 1 and attempt_outcome in _RETRYABLE_DISPATCH_OUTCOMES
            )
            break
          logger.warning(
            "[%s] Tool %s dispatch %s on attempt %d; retrying",
            self._sid,
            tool_name,
            attempt_outcome,
            dispatch_attempts,
          )
          await asyncio_module.sleep(retry_backoff_seconds(dispatch_attempts))
          if _cancellation_requested():
            raise cancelled_error_type("caller_aborted")
          dispatch_attempts += 1

      if error is None:
        canonical_result, child_evidence = _canonical_agent_result_payload(
          result
        )
        if canonical_result is not result:
          outcome_inputs_changed = True
        result = canonical_result

      # Strip private control fields from result before logging, event capture, and
      # model-bound tool_result content. _load_servers is a control signal -- capture
      # it for _refresh_tools (called after finally), then remove from result.
      if error is None and isinstance(result, dict):
        result_keys_before_control_projection = set(result)
        # No await separates this snapshot from the rebuilds below, so the
        # diff is this call's alone even when sibling calls run concurrently.
        advertised_before = frozenset(
          str(tool["name"]) for tool in base_kwargs.get("tools") or []
        )
        popped_background_result_ack = result.pop(
          _BACKGROUND_RESULT_ACK_RESULT_KEY,
          None,
        )
        requested_background_task_id = tool_input.get("task_id")
        if (
          tool_name == "get_background_result"
          and isinstance(requested_background_task_id, str)
          and requested_background_task_id.strip() != "*"
          and isinstance(popped_background_result_ack, dict)
          and popped_background_result_ack.get("task_id")
          == requested_background_task_id.strip()
          and isinstance(
            popped_background_result_ack.get("notification_generation"),
            int,
          )
          and not isinstance(
            popped_background_result_ack.get("notification_generation"),
            bool,
          )
        ):
          background_result_ack = (
            requested_background_task_id.strip(),
            popped_background_result_ack["notification_generation"],
          )
        popped_snapshot = result.pop(_READABLE_RESOURCE_SNAPSHOT_RESULT_KEY, None)
        if isinstance(popped_snapshot, dict):
          readable_resource_snapshot = popped_snapshot
        popped_workflow_evidence = result.pop(
          _WORKFLOW_EVIDENCE_PROJECTION_RESULT_KEY,
          None,
        )
        if isinstance(popped_workflow_evidence, dict):
          # The private key is popped before the tool-result hooks run, so the
          # citation hook can never see the projection on the result itself.
          # Hand it forward on the context instead, so the parent registry can
          # be seeded from what the children actually read (D-B4-3).
          child_evidence = popped_workflow_evidence
        popped = result.pop("_load_servers", None)
        if isinstance(popped, list):
          load_servers_signal = [str(server_name) for server_name in popped if server_name]
        popped_local = result.pop("_load_local_tools", None)
        if isinstance(popped_local, list):
          load_local_tools_signal = [str(tool_name) for tool_name in popped_local if tool_name]
        skill_run_id_key = _runner_attr(
          self,
          "_SKILL_RUN_ID_RESULT_KEY",
          _SKILL_RUN_ID_RESULT_KEY,
        )
        popped_skill_run_id = result.pop(skill_run_id_key, None)
        if tool_name == "invoke_skill":
          activate_skill_run_id = getattr(self, "_activate_skill_run_id", None)
          if callable(activate_skill_run_id):
            activate_skill_run_id(popped_skill_run_id)
        if set(result) != result_keys_before_control_projection:
          outcome_inputs_changed = True

      tool_elapsed = time_module.time() - tool_t0
      if error is None:
        semantic_error = _runner_attr(
          self,
          "classify_semantic_tool_error",
          classify_semantic_tool_error,
        )(result)
        if semantic_error is not None:
          outcome_inputs_changed = True
      if error is None and semantic_error is None:
        superseded_continuation_run_id = accepted_workflow_continuation_run_id(
          tool_name,
          result,
        )
        try:
          workflow_output_attachment = completed_workflow_output_attachment(
            tool_name,
            result,
          )
        except WorkflowOutputAttachmentError as exc:
          result = None
          error = {
            "code": "workflow_output_attachment_invalid",
            "message": str(exc),
          }
          outcome_inputs_changed = True
        else:
          # A save the model or user is told succeeded waits for the desk replica
          # after the workflow attachment is extracted. WorkflowResult forbids extra
          # keys, so merging `durability` first turns a succeeded workflow_run into
          # `workflow_output_attachment_invalid`. The marker still lands before the
          # result is serialized for the model.
          result, save_unconfirmed = await confirm_tool_save(tool_name, result)
          outcome_inputs_changed |= save_unconfirmed
      if semantic_error is None and _is_accepted_ui_blocks_result(tool_name, result, error):
        setattr(self, "_stop_after_tool_results_reason", "accepted_ui_blocks")
        setattr(self, "_stop_after_tool_results_tool_name", tool_name)
      log_error = error if error is not None else semantic_error
      result_bytes = (
        len(json_module.dumps(result, default=str)) if result is not None else 0
      )
      if error or semantic_error:
        # Project the full error once, before the 200-char cut and before
        # warning formatting, so a credential is never split by truncation.
        safe_log_error = sanitize_boundary_value(
          log_error,
          sink="tool_log",
          boundary=self._secret_boundary,
        )
        logger.warning(
          "[%s] Tool %s error (%.1fs): %s",
          self._sid,
          tool_name,
          tool_elapsed,
          safe_log_error,
          extra={
            "data": {
              "event": "tool_done",
              "session_id": self._sid,
              "tool": tool_name,
              "elapsed_s": round(tool_elapsed, 1),
              "server": server,
              "error": True,
              "semantic_error": semantic_error is not None and error is None,
              "error_detail": str(safe_log_error)[:200],
              "error_sub_code": (
                safe_log_error.get("sub_code", "")
                if isinstance(safe_log_error, dict)
                else ""
              ),
            }
          },
        )
      else:
        logger.info(
          "[%s] Tool %s done (%.1fs) | result=%s",
          self._sid,
          tool_name,
          tool_elapsed,
          retained_tool_result_preview(result, boundary=self._secret_boundary),
          extra={
            "data": {
              "event": "tool_done",
              "session_id": self._sid,
              "tool": tool_name,
              "elapsed_s": round(tool_elapsed, 1),
              "server": server,
              "result_bytes": result_bytes,
              "error": False,
            }
          },
        )
    except cancelled_error_type as exc:
      cancelled_exc = exc
      error = {"code": "cancelled", "message": "Task was cancelled"}
      outcome_inputs_changed = True
    except ApprovalPark as exc:
      approval_park = exc
      self._report_call_parked(call_report, exc)
      raise
    except Exception as exc:
      # Dispatch runs on the privileged plane, so an exception raised there can
      # quote credential material this process does own. The hook still sees
      # the raw exception; every copy that leaves here is projected once, at
      # this one source, instead of by walking the result around it.
      safe_exc = str(
        sanitize_boundary_value(
          str(exc),
          sink="tool_log",
          boundary=getattr(self, "_secret_boundary", None),
        )
      )
      logger.error("[%s] Tool %s unhandled error: %s", self._sid, tool_name, safe_exc)
      error = {"code": "internal_error", "message": safe_exc}
      outcome_inputs_changed = True
    finally:
      if approval_park is None:
        duration_ms = int((time_module.time() - tool_t0) * 1000)
        if isinstance(error, dict):
          enriched_error = _error_with_model_error_data(error)
          if enriched_error is not error:
            outcome_inputs_changed = True
          error = enriched_error
        # A parked call has no result to settle. All resolved exits, including
        # genuine failure and cancellation, retain their dispatch completion.
        final_result = (
          self._dispatcher.settle_tool_result(
            tool_name,
            dispatch_entry,
            result,
            error,
            semantic_error,
            prepared_call=executed_prepared_call,
          )
          if settled_result is None or outcome_inputs_changed
          else settled_result
        )
        dispatch_record = build_dispatch_record_from_sources(
          entry=dispatch_entry,
          outcome=final_result.outcome,
          sources=final_result.sources,
          attempts=dispatch_attempts,
          retries_exhausted=dispatch_retries_exhausted,
        )
        tool_complete_event = _runner_attr(
          self,
          "_build_tool_call_complete_event",
          _build_tool_call_complete_event,
        )(
          tool_call_id=tool_id,
          tool_name=tool_name,
          result=result,
          error=error,
          duration_ms=duration_ms,
          server=server,
          dispatch=dispatch_record,
          semantic_error=semantic_error,
        )
        if error is None:
          completion_display = enrich_display_from_result(display, tool_name, result)
          if completion_display is not None:
            tool_complete_event["display"] = completion_display
        self._call_on_tool_timing(
          tool_name=tool_name,
          server=server,
          duration_ms=duration_ms,
          is_error=tool_complete_event["is_error"],
          result_bytes=result_bytes,
          tool_call_id=tool_id,
          request_id=self._request_id,
        )
        settled_exit = (dispatch_record, tool_complete_event)
        self._restore_input_call(input_call_token)
        self._report_call_closed(
          call_report,
          in_flight=dispatch_in_flight,
          began=dispatch_began,
          input_answered=self._input_call_answered(tool_name, error, semantic_error),
        )

    # Every exit but an approval park settled above; a park re-raised.
    assert settled_exit is not None
    dispatch_record, tool_complete_event = settled_exit

    if cancelled_exc is not None:
      result_entry = self._make_error_result(
        tool_id,
        str(error.get("code", "tool_error")) if isinstance(error, dict) else "tool_error",
        str(error.get("message", "Tool failed")) if isinstance(error, dict) else "Tool failed",
        sub_code=str(error.get("sub_code", "")) if isinstance(error, dict) else "",
      )
      tool_complete_event["final_tool_result_blocks"] = [dict(result_entry)]
      await _await_through_cancel(
        self._append_durable_event(tool_complete_event),
        cancelled_exc if isinstance(cancelled_exc, asyncio.CancelledError) else None,
      )
      self._append(tool_complete_event)
      raise cancelled_exc

    if load_servers_signal:
      self._refresh_tools(base_kwargs, load_servers_signal)
      logger.info(
        "[%s] Loaded MCP servers: %s | total tools now: %d",
        self._sid,
        load_servers_signal,
        len(base_kwargs.get("tools") or []),
      )
    if load_local_tools_signal:
      self._rebuild_filtered_tool_definitions(base_kwargs)
      logger.info(
        "[%s] Loaded local tools: %s | total tools now: %d",
        self._sid,
        load_local_tools_signal,
        len(base_kwargs.get("tools") or []),
      )

    exposed_tools = (
      self._newly_exposed_tool_names(base_kwargs, advertised_before)
      if load_servers_signal or load_local_tools_signal
      else []
    )

    model_result = result
    if error is None:
      model_result = self._annotate_result(result, tool_name=tool_name)
      if semantic_error is not None and isinstance(model_result, Mapping):
        model_result = dict(model_result)
        nested_error = model_result.get("error")
        owner_error = nested_error if isinstance(nested_error, Mapping) else model_result
        model_error = dict(owner_error)
        data = semantic_error.get("data")
        # An owner-stated `type` on the error object is authoritative and reaches the
        # model unchanged (trimmed), inside the vocabulary or not (FMS `INVALID_JUDGMENT`);
        # an empty/non-string `type` fails closed as `operational_failure`, and untyped
        # failures (including domain `data.type` like `{"type": "equity"}`) classify.
        if "type" in owner_error:
          owner_type = owner_error["type"]
          model_error["type"] = (
            owner_type.strip()
            if isinstance(owner_type, str) and owner_type.strip()
            else "operational_failure"
          )
        else:
          model_error["type"] = classify_tool_error_type(None, result, semantic_error)
        if "next_call" not in model_error:
          result_data = model_result.get("data")
          if isinstance(data, Mapping) and "next_call" in data:
            model_error["next_call"] = data["next_call"]
          elif "next_call" in model_result:
            model_error["next_call"] = model_result["next_call"]
          elif isinstance(result_data, Mapping) and "next_call" in result_data:
            model_error["next_call"] = result_data["next_call"]
          else:
            model_error["next_call"] = None
        if isinstance(nested_error, Mapping):
          model_result["error"] = model_error
        else:
          model_result = model_error

    if error is not None:
      error_code = str(error.get("code", "tool_error"))
      result_entry = self._make_error_result(
        tool_id,
        error_code,
        str(error.get("message", "Tool failed")),
        sub_code=str(error.get("sub_code", "")),
        data=_model_error_data(error, result=result, semantic_error=semantic_error),
      )
    else:
      result_entry = {
        "type": "tool_result",
        "tool_use_id": tool_id,
        "content": json_module.dumps(model_result, default=str),
      }
      if exposed_tools:
        result_entry["exposed_tools"] = exposed_tools
      if tool_complete_event["is_error"]:
        result_entry["is_error"] = True

    # From here the call has returned: its completion is recorded on both logs
    # before any stop ends the run (`_await_through_cancel`). A reader that
    # sees the turn's `interrupted` record and no completion for a call may
    # conclude the call never returned; one that sees neither yet may conclude
    # nothing, since the record of a returned call is still being written.
    held_cancel: asyncio.CancelledError | None = None

    async def _through_cancel(awaitable: Awaitable[_T]) -> _T:
      nonlocal held_cancel
      value, held_cancel = await _await_through_cancel(awaitable, held_cancel)
      return value

    if (
      not admission_failed
      and error is None
      and not tool_complete_event["is_error"]
      and result is not None
      and tool_name not in CODE_EXECUTION_TOOL_NAMES
    ):
      retain_session_tool_result(
        session_id=self._full_session_id,
        call_id=tool_id,
        operation=tool_name,
        tool_input={} if preparation_failed else dict(tool_input),
        result=result,
      )

    extra_blocks = [] if admission_failed else await _through_cancel(self._call_on_tool_result(
      _runner_attr(self, "ToolResultContext", ToolResultContext)(
        tool_name=tool_name,
        tool_input={} if preparation_failed else dict(tool_input),
        redacted_tool_input=(
          None
          if preparation_failed
          else copy.deepcopy(redacted_tool_input)
        ),
        result=result,
        error=error,
        duration_ms=duration_ms,
        tool_call_id=tool_id,
        session_id=self._full_session_id,
        server=server,
        result_entry=result_entry,
        provider_id=provider_id,
        skill_run_id=self._skill_run_id,
        registry_scope=registry_scope,
        job_id=getattr(self, "_job_id", None),
        workspace_dir=self._workspace_dir,
        batch_id=getattr(self, "_batch_id", None),
        child_evidence=child_evidence,
        dispatch=dispatch_record,
        boundary_sanitizer=lambda value, sink: sanitize_boundary_value(
          value,
          sink=sink,
          boundary=getattr(self, "_secret_boundary", None),
        ),
      )
    ))
    extra_blocks = (
      [dict(block) for block in extra_blocks if isinstance(block, dict)]
      if isinstance(extra_blocks, list)
      else []
    )

    def _project_record() -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
      """The model copy and the durable and streamed completion of this result.

      Pure CPU and spill-file work over the whole result (boundary projection,
      compaction, spill set, event sanitizing, stream projection): it runs on
      a worker thread, so a large result never holds the event loop, and a stop
      that arrives meanwhile is handled at once.
      """
      spill_publication: SpillPublication | None = None

      def _capture_spill_publication(publication: SpillPublication) -> None:
        nonlocal spill_publication
        spill_publication = publication

      # `result_entry` stays the raw live model source. Everything retained from
      # it (durable preview, final blocks, streamed copy, spill files) is cut from
      # its boundary projection, taken before any model or stream limit: a cut
      # over raw text can split a secret into a prefix no pattern recognizes.
      retained_entry = retained_tool_result_entry(
        result_entry,
        boundary=self._secret_boundary,
      )
      live_entry, durable_entry = self._compact_model_tool_result_entry(
        result_entry,
        tool_name=tool_name,
        on_spill_publication=_capture_spill_publication,
        retained_entry=retained_entry,
      )
      aging_stub, aging_publication = self._tool_result_aging_receipt(
        tool_id=tool_id,
        tool_name=tool_name,
        live_entry=live_entry,
        retained_entry=retained_entry,
        spill_publication=spill_publication,
        failed=error is not None or semantic_error is not None,
      )
      if spill_publication is None:
        spill_publication = aging_publication
      final_tool_result_blocks = [dict(durable_entry)]
      final_tool_result_blocks.extend(dict(block) for block in extra_blocks)
      tool_complete_event["final_tool_result_blocks"] = final_tool_result_blocks
      # Sanitize the full event first: the stream projection truncates strings,
      # and a cut must never split a secret before it is redacted.
      sanitized_event = sanitize_tool_event(
        tool_complete_event,
        sink="tool_complete",
        boundary=self._secret_boundary,
      )
      streamed_event = project_tool_call_complete_for_stream(
        sanitized_event,
        result_entry=result_entry,
        live_entry=live_entry,
      )
      durable_event = sanitized_event
      if spill_publication is not None:
        producer = self._task_registry.owner
        if producer is not None:
          # The committed publication and bound physical job identify custody.
          # Keep its private location off the model and live/SSE projections.
          durable_event = dict(sanitized_event)
          durable_event["spill_publication"] = {
            "spill_ref": spill_publication.spill_ref,
            "producer_job_id": producer.job_id,
            "producer_root": str(Path(spill_publication.abspath).parent),
          }
      if aging_stub is not None:
        # Durable only: the stub restores the map when a later turn rebuilds
        # this history from the log; it never rides the stream.
        durable_event = dict(durable_event)
        durable_event["aging_stub"] = aging_stub
      return live_entry, durable_event, streamed_event

    live_entry, durable_tool_complete_event, streamed_tool_complete_event = (
      await _through_cancel(asyncio.to_thread(_project_record))
    )
    await _through_cancel(self._append_durable_event(durable_tool_complete_event))
    await _through_cancel(
      self._acknowledge_input_tool_result(tool_name, call_report, result, error, semantic_error)
    )
    self._append(streamed_tool_complete_event)
    if superseded_continuation_run_id is not None:
      # The continuation is durably accepted (tool_call_complete appended
      # above), so any staged prior-revision attachment for this run is stale
      # and must never reach a later final assistant turn (PN-E2E-03).
      self._pending_workflow_output_attachments.pop(
        superseded_continuation_run_id,
        None,
      )
    if workflow_output_attachment is not None:
      record_workflow_output_attachment(
        self._pending_workflow_output_attachments,
        workflow_output_attachment,
      )
    if background_result_ack is not None:
      self._pending_background_result_acks[tool_id] = (
        background_result_ack
      )
    if error is None:
      # Stored-artifact readbacks surface to the pane as artifact_ready
      # (origin "readback") right behind their tool_call_complete.
      readback_event = readback_artifact_ready_event(tool_name, result, tool_id)
      if readback_event is not None:
        await _through_cancel(self._append_durable_event(readback_event))
        self._append(readback_event)
    if error is None and readable_resource_snapshot is not None:
      resource_event = _readable_resource_event_from_snapshot(
        self,
        readable_resource_snapshot,
        tool_call_id=tool_id,
        tool_name=tool_name,
        timestamp=time_module.time(),
      )
      if resource_event is not None:
        await _through_cancel(self._append_durable_event(resource_event))
        self._append(resource_event)
    if held_cancel is not None:
      # The stop ends the run now that this returned call is recorded.
      raise held_cancel
    return ToolCallOutcome(
      tool_call_id=tool_id,
      tool_name=tool_name,
      server=server,
      result=result,
      error=error,
      semantic_error=semantic_error,
      error_type=(
        None if error is None and semantic_error is None
        else classify_tool_error_type(error, result, semantic_error)
      ),
      outcome=dispatch_record["outcome"],
      dispatch_record=dispatch_record,
      result_entry=live_entry,
      extra_blocks=extra_blocks,
      load_servers=tuple(load_servers_signal or ()),
      load_local_tools=tuple(load_local_tools_signal or ()),
    )
