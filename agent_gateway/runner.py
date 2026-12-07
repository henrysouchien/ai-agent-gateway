from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
import fcntl  # noqa: F401 - compatibility alias for runner session lifecycle monkeypatches
import inspect
import json  # noqa: F401 - compatibility alias for runner tool execution monkeypatches
import logging
import socket  # noqa: F401 - compatibility alias for runner session lifecycle monkeypatches
import time
import uuid
from pathlib import Path
from typing import AbstractSet, Any, Awaitable, Callable, Dict, List, Literal, Optional, Set, Tuple

from agent_workflow_contracts import ResultRequirement

from .agent_session_log import AgentSessionLog
from hank_model_transport.capability_execution import BoundCapabilityExecution
from .context_builder import SessionContextBuilder
from .context_capture import ContextCapture
from .event_log import EventLog
from .mcp_activation import McpActivationFold
from .registry_scope import NoRegistryScope, RegistryScope
from .mcp_client import McpClientManager
from hank_model_transport.multi_user.billing import (
  DEFAULT_USAGE_DLQ_PATH,
  BillingMode,
  SessionUsageSummary,
  UsageEvent,
  _UsageAggregator,
  normalize_identity,
)
from .product_config import gateway_product_id  # noqa: F401 - compatibility alias
from .runner_introspection import (
  derive_sub_agent_id as _derive_sub_agent_id,  # noqa: F401 - compatibility alias
  detect_keyword_param as _detect_keyword_param,
  detect_user_id_param as _detect_user_id_param,
  is_sub_agent_session_id as _is_sub_agent_session_id,
)
from .containment_settings import ContainmentSettings
from .runner_limits import (
  effective_compaction_trigger as _effective_compaction_trigger,  # noqa: F401 - compatibility alias
  model_context_window as _model_context_window,  # noqa: F401 - compatibility alias
  token_estimate_snapshot as _token_estimate_snapshot,  # noqa: F401 - compatibility alias
)
from .runner_run_loop_defaults import (
  MAX_NOTIFICATIONS_PER_TURN as _MAX_NOTIFICATIONS_PER_TURN,  # noqa: F401 - compatibility alias
  MAX_TOKENS_NUDGE as _MAX_TOKENS_NUDGE,  # noqa: F401 - compatibility alias
)
from .runner_background_lifecycle import RunnerBackgroundLifecycleMixin
from .runner_hooks_lifecycle import RunnerHooksLifecycleMixin
from .runner_background_tasks import (
  background_asyncio_tasks as _background_asyncio_tasks,  # noqa: F401 - compatibility alias
  bounded_background_error as _bounded_background_error,
  background_task_started_result as _background_task_started_result,  # noqa: F401 - compatibility alias
  agent_completion_notification as _agent_completion_notification,
  drain_cancelled_background_tasks as _drain_cancelled_background_tasks,  # noqa: F401 - compatibility alias
  drain_still_pending_background_tasks as _drain_still_pending_background_tasks,  # noqa: F401 - compatibility alias
  entry_aware_background_handler as _entry_aware_background_handler,  # noqa: F401 - compatibility alias
  kill_background_tasks as _kill_background_tasks,
  kill_background_tasks_for_asyncio_tasks as _kill_background_tasks_for_asyncio_tasks,
  prepare_background_task_registration as _prepare_background_task_registration,  # noqa: F401 - compatibility alias
  task_registered_event_payload as _task_registered_event_payload,  # noqa: F401 - compatibility alias
  workflow_owns_terminal_notification as _workflow_owns_terminal_notification,
)
from .runner_callbacks import (
  call_metric_hook as _call_metric_hook,  # noqa: F401 - compatibility alias
)
from .runner_notifications import (
  build_notification_reminder as _build_notification_reminder,  # noqa: F401 - compatibility alias
  consume_notifications as _consume_notifications,  # noqa: F401 - compatibility alias
  notification_delivery_set as _notification_delivery_set,  # noqa: F401 - compatibility alias
)
from .runner_session_lifecycle import RunnerSessionLifecycleMixin
from .skill_lifecycle import (
  TopLevelSkillAdmission,
  TopLevelSkillLifecycleMetadata,
  TopLevelSkillResultPolicy,
  TopLevelServerTerminalCause,
)
from .runner_sub_agents import RunnerSubAgentMixin
from .code_execution._tool_defs import (
  CODE_EXECUTION_TOOL_NAMES,
  code_cell_nested_completions,
)
from .sub_agent_skill_state import (
  declared_terminal_tool_result_disposition,
  is_door_name,
  result_response_text,
)
from .runner_stream_turn import RunnerStreamTurnMixin
from .selected_content import SelectedContentBinding
from .runner_run_loop import RunnerRunLoopMixin
from .runner_tool_execution import (
  AgentRunnerDispatcher,
  RunnerToolExecutionMixin,
)
from .workflow_output_attachment import WorkflowOutputAttachment
from .runner_session_events import (
  ANALYST_CONTENT_UNSET,
  build_attach_event as _build_attach_event,  # noqa: F401 - compatibility alias
  build_context_warning_log_data as _build_context_warning_log_data,  # noqa: F401 - compatibility alias
  build_orphan_tool_call_interrupted_events as _build_orphan_tool_call_interrupted_events,  # noqa: F401 - compatibility alias
  build_stub_response_events as _build_stub_response_events,
  build_tool_call_complete_event as _build_tool_call_complete_event,  # noqa: F401 - compatibility alias
  build_tool_call_start_event as _build_tool_call_start_event,  # noqa: F401 - compatibility alias
  durable_event_payload as _durable_event_payload,  # noqa: F401 - compatibility alias
  release_write_lease as _release_write_lease,  # noqa: F401 - compatibility alias
)
from .runner_skill_gate import (
  default_tool_definitions as _default_tool_definitions,
  filter_excluded_tool_definitions as _filter_excluded_tool_definitions,
)
from .runner_state import (
  BackgroundTask,
  CostAccumulator,
  FinalAnswerVerdict as FinalAnswerVerdict,
  StreamTurnResult,  # noqa: F401 - compatibility alias
  SubAgentConfig,
  ToolResultContext,
  budget_cost_progress as _budget_cost_progress,  # noqa: F401 - compatibility alias
  execute_tool_use_loop as _execute_tool_use_loop,  # noqa: F401 - compatibility alias
  normalized_run_config as _normalized_run_config,  # noqa: F401 - compatibility alias
  turn_reminder_state as _turn_reminder_state,  # noqa: F401 - compatibility alias
)
from .runner_streaming import (
  STREAM_STALL_TIMEOUT as STREAM_STALL_TIMEOUT,
  STREAM_THINKING_STALL_TIMEOUT as STREAM_THINKING_STALL_TIMEOUT,
  classify_guard_outcome,  # noqa: F401 - compatibility alias
  effective_stream_stall_timeout,  # noqa: F401 - compatibility alias
  thinking_level,  # noqa: F401 - compatibility alias
)
from .runner_tool_audit import (
  get_tool_risk_value as _get_tool_risk_value,  # noqa: F401 - compatibility alias
)
from .secret_boundary import SecretBoundary, sanitize_tool_event
from .runner_usage import (
  build_usage_event as _build_usage_event,  # noqa: F401 - compatibility alias
  record_compaction as _record_compaction,
  usage_delta as _usage_delta,  # noqa: F401 - compatibility alias
  usage_has_tokens as _usage_has_tokens,  # noqa: F401 - compatibility alias
)
from .session_recap import emit_recap_then_terminal
from .session import GatewaySession, RequestToolPrefix, session_owner_user_id
from .sub_agent_result_evidence import SubAgentResultEvidence
from .task_registry import (
  CoordinatorConfig,
  NotificationQueue,
  ParentMessage,
  TaskEntry,
  TaskNotification,
  TaskRegistry,
  TaskState,
)
from model_authority.thinking import EffortResolution
from .tool_display import resolve_display
from .tool_result_compaction import (
  MODEL_TOOL_RESULT_MAX_CHARS_ENV as MODEL_TOOL_RESULT_MAX_CHARS_ENV,
  SPILL_TRUNCATED_TOOL_RESULTS_ENV as SPILL_TRUNCATED_TOOL_RESULTS_ENV,
  annotate_result,
  compact_model_tool_result_entry as _compact_model_tool_result_entry,
  is_error_tool_result_entry,
  write_tool_result_spill,
)
from hank_model_transport.tool_errors import make_error_result
from .tool_result_semantics import classify_semantic_tool_error  # noqa: F401 - compatibility alias
from .tool_result_spill import SpillPublication, SpillSink, normalize_spill_sink


kill_background_tasks = _kill_background_tasks
kill_background_tasks_for_asyncio_tasks = _kill_background_tasks_for_asyncio_tasks

log = logging.getLogger("agent_gateway.runner")
STREAM_GUARD_POLL_INTERVAL = 2.0
_SKILL_RUN_ID_RESULT_KEY = "_skill_run_id"




OnToolResult = Callable[
  [ToolResultContext],
  Awaitable[List[Dict[str, Any]] | None] | List[Dict[str, Any]] | None,
]
OnUsage = Callable[[UsageEvent], Awaitable[None] | None]
OnSessionSummary = Callable[[SessionUsageSummary], Awaitable[None] | None]
OnBeforeStreamComplete = Callable[..., Awaitable[None] | None]
OnToolTiming = Callable[..., None]
BackgroundTaskHandler = Callable[..., Awaitable[Tuple[Optional[Any], Optional[Dict[str, Any]]]]]
BackgroundTaskCallback = Callable[[BackgroundTask | TaskEntry], Awaitable[None] | None]
OnMetric = Callable[[str, int], None]
ShutdownSignalProvider = Callable[[], Dict[str, Any] | None]


class AgentRunner(
  RunnerSessionLifecycleMixin,
  RunnerBackgroundLifecycleMixin,
  RunnerHooksLifecycleMixin,
  RunnerSubAgentMixin,
  RunnerToolExecutionMixin,
  RunnerStreamTurnMixin,
  RunnerRunLoopMixin,
):
  """Run the model/tool loop for one gateway conversation.

  `AgentRunner` is responsible for streaming provider output, executing tool
  calls through `ToolDispatcher`, collecting usage, enforcing budgets and time
  limits, and appending client-visible events to `EventLog`.

  Constructor highlights:

  - `capability_execution` freezes the complete capability bind, adapter, and
    credential material before construction.
  - `dispatcher` executes local or MCP tools.
  - `get_tool_definitions` supplies the current tool schema visible to the
    model.
  - `on_tool_result`, `on_usage`, and `on_tool_timing` are observability hooks.
  - A run meets the soft-budget ladder (`runner_soft_budget`), keyed by
    `_soft_budget_kind`; a primary (`writer`) run has one only when
    `writer_soft_turn_budget` is set in the run settings.
  - Concurrent children queue on this runner's
    `ContainmentSettings.max_concurrent_children` slots (`containment`). A
    child runner inherits the slot count, not the semaphore: its own queue
    lets a parent await grandchildren without holding a shared tree-wide
    permit.
  """
  _billing_mode: BillingMode


  @property
  def _max_background_tasks(self) -> int:
    """The background in-flight count the registry sizes retention by.

    The value lives on ``TaskRegistry._max_inflight``, which no admission
    refuses on: it is one operand of the notification-retrieval retention
    limit (``max_retained + max_inflight``). Execution concurrency is the
    sub-agent semaphore. This runner-facing name is a *view* onto it, so
    writing either one writes both.
    """

    ceiling = getattr(
      getattr(self, "_task_registry", None),
      "_max_inflight",
      None,
    )
    if ceiling is None:
      return self._max_background_tasks_seed
    return ceiling

  @_max_background_tasks.setter
  def _max_background_tasks(self, value: int) -> None:
    self._max_background_tasks_seed = value
    registry = getattr(self, "_task_registry", None)
    if registry is not None:
      registry._max_inflight = value

  def __init__(
    self,
    event_log: EventLog,
    dispatcher: AgentRunnerDispatcher,
    session_id: str,
    *,
    capability_execution: BoundCapabilityExecution,
    allow_stub_response: bool = False,
    stream_stall_timeout: float | None = None,
    mcp_client: McpClientManager | None = None,
    mcp_activation_fold: McpActivationFold | None = None,
    excluded_tools: AbstractSet[str] | None = None,
    get_tool_definitions: Callable[[], List[Dict[str, Any]]] | None = None,
    on_tool_result: OnToolResult | None = None,
    on_usage: OnUsage | None = None,
    on_session_summary: OnSessionSummary | None = None,
    on_late_usage_event: OnUsage | None = None,
    on_before_stream_complete: OnBeforeStreamComplete | None = None,
    final_answer_check: Callable[
      [str], Awaitable[FinalAnswerVerdict | None]
    ] | None = None,
    final_answer_check_mode: Literal["hold", "append", "off"] = "hold",
    on_tool_timing: OnToolTiming | None = None,
    user_id: str | None = None,
    request_id: str | None = None,
    parent_turn_id: str | None = None,
    billing_mode: str | None = None,
    rate_table_version: str | None = None,
    channel: str | None = None,
    usage_ledger_dlq_path: Path | str | None = None,
    on_metric: OnMetric | None = None,
    sub_agent_config: SubAgentConfig | None = None,
    compaction_trigger: int | None = None,
    compaction_instructions: str | None = None,
    tool_call_timeout: float | None = 120.0,
    _cost_accumulator: CostAccumulator | None = None,
    _parent_aggregator: _UsageAggregator | None = None,
    _usage_parent: _UsageAggregator | None = None,
    containment: ContainmentSettings = ContainmentSettings(),
    soft_budget_kind: str | None = None,
    result_requirement: ResultRequirement | None = None,
    agent_session_log: AgentSessionLog | None = None,
    context_builder: SessionContextBuilder | None = None,
    task_registry: TaskRegistry | None = None,
    admitted_self_task: TaskEntry | None = None,
    admitted_self_prior_evidence: SubAgentResultEvidence | None = None,
    message_inbox: asyncio.Queue[ParentMessage] | None = None,
    coordinator: CoordinatorConfig | None = None,
    operator_pause_event: asyncio.Event | None = None,
    shutdown_signal_provider: ShutdownSignalProvider | None = None,
    started_at: float | None = None,
    emit_session_recap: bool = True,
    code_execution_spill_dir_provider: Callable[[], str] | SpillSink | None = None,
    skill_run_id: str | None = None,
    job_id: str | None = None,
    top_level_skill_admission: TopLevelSkillAdmission | None = None,
    top_level_skill_lifecycle: TopLevelSkillLifecycleMetadata | None = None,
    top_level_skill_result_policy: TopLevelSkillResultPolicy | None = None,
    workspace_dir: str | Path | None = None,
    batch_id: int | str | None = None,
    context_surfaces: list[dict[str, Any]] | Callable[[], list[dict[str, Any]]] | None = None,
    context_capture: ContextCapture | None = None,
    commercial_usage_producer: Any | None = None,
    on_runner_id_assigned: Callable[[str], None] | None = None,
    gateway_session: GatewaySession | None = None,
    context_research_file_id: int | None = None,
    terminal_tool_result_ids: Set[str] | None = None,
  ) -> None:
    if (
      gateway_session is not None
      and type(gateway_session) is not GatewaySession
    ):
      raise TypeError(
        "AgentRunner gateway_session must be exact GatewaySession"
      )
    if (
      gateway_session is not None
      and (
        session_id != gateway_session.session_id
        or (
          user_id is not None
          and user_id != session_owner_user_id(gateway_session)
        )
        or (
          channel is not None
          and gateway_session.channel is not None
          and channel != gateway_session.channel
        )
      )
    ):
      raise ValueError(
        "AgentRunner identity does not match GatewaySession"
      )
    if not isinstance(capability_execution, BoundCapabilityExecution):
      raise TypeError(
        "AgentRunner requires a BoundCapabilityExecution"
      )
    capability_execution.validate()
    if (
      context_research_file_id is not None
      and (
        type(context_research_file_id) is not int
        or not 1 <= context_research_file_id < (1 << 63)
      )
    ):
      raise ValueError(
        "context_research_file_id must be a positive signed 64-bit integer"
      )
    self._context_research_file_id = context_research_file_id
    self._terminal_tool_result_ids = frozenset(
      terminal_tool_result_ids or ()
    )
    if any(
      type(tool_id) is not str
      or not tool_id
      or tool_id != tool_id.strip()
      for tool_id in self._terminal_tool_result_ids
    ):
      raise ValueError(
        "terminal_tool_result_ids must contain canonical tool IDs"
      )
    if (
      result_requirement is not None
      and not isinstance(result_requirement, ResultRequirement)
    ):
      raise TypeError("result_requirement must be a ResultRequirement")
    if (
      top_level_skill_lifecycle is not None
      and not isinstance(
        top_level_skill_lifecycle,
        TopLevelSkillLifecycleMetadata,
      )
    ):
      raise TypeError(
        "top_level_skill_lifecycle must be "
        "TopLevelSkillLifecycleMetadata"
      )
    if (
      top_level_skill_result_policy is not None
      and not isinstance(
        top_level_skill_result_policy,
        TopLevelSkillResultPolicy,
      )
    ):
      raise TypeError(
        "top_level_skill_result_policy must be "
        "TopLevelSkillResultPolicy"
      )
    if (
      (top_level_skill_lifecycle is None)
      != (top_level_skill_result_policy is None)
    ):
      raise ValueError(
        "top_level_skill_lifecycle and "
        "top_level_skill_result_policy must be provided together"
      )
    if (
      top_level_skill_admission is not None
      and not isinstance(
        top_level_skill_admission,
        TopLevelSkillAdmission,
      )
    ):
      raise TypeError(
        "top_level_skill_admission must be TopLevelSkillAdmission"
      )
    if (
      top_level_skill_admission is not None
      and top_level_skill_lifecycle is None
    ):
      raise ValueError(
        "top_level_skill_admission requires a top-level lifecycle"
      )
    if (
      top_level_skill_lifecycle is not None
      and agent_session_log is not None
      and top_level_skill_admission is None
    ):
      raise ValueError(
        "Durable top-level skills require a pre-acquired admission"
      )
    if top_level_skill_admission is not None:
      if agent_session_log is None:
        raise ValueError(
          "top_level_skill_admission requires an agent session log"
        )
      self._top_level_skill_session_log = agent_session_log
    if (
      top_level_skill_admission is not None
      and top_level_skill_admission.state != "held"
    ):
      raise RuntimeError(
        "AgentRunner requires a held top-level skill admission"
      )
    if skill_run_id is not None and (
      type(skill_run_id) is not str
      or not skill_run_id
      or skill_run_id != skill_run_id.strip()
    ):
      raise ValueError(
        "skill_run_id must be a non-empty string without "
        "surrounding whitespace"
      )
    explicit_skill_run_id = skill_run_id
    if job_id is not None and (
      type(job_id) is not str
      or not job_id
      or job_id != job_id.strip()
    ):
      raise ValueError(
        "job_id must be a non-empty string without "
        "surrounding whitespace"
      )
    if (
      top_level_skill_lifecycle is not None
      and explicit_skill_run_id is not None
      and explicit_skill_run_id
      != top_level_skill_lifecycle.skill_run_id
    ):
      raise ValueError(
        "skill_run_id must match top_level_skill_lifecycle"
      )

    self._log = event_log
    self._dispatcher = dispatcher
    self._selected_content_bindings: tuple[SelectedContentBinding, ...] = ()
    self._selected_content_bindings_bound = False
    self._analyst_content: Any = ANALYST_CONTENT_UNSET
    self._gateway_session = gateway_session
    self._tool_prefix = (
      gateway_session.request_tool_prefix
      if gateway_session is not None
      else RequestToolPrefix()
    )
    # The advertised tool names of the last request built: what a learning
    # fork's route ceiling reads (the wire list also carries anchor tools the
    # session no longer advertises, and definitions kept for history references).
    self._last_request_advertised_tool_names: frozenset[str] = frozenset()
    self._spill_dir_provider = normalize_spill_sink(code_execution_spill_dir_provider)
    self._capability_execution = capability_execution
    self._secret_boundary = SecretBoundary.from_capability_execution(
      capability_execution
    )
    bind_dispatcher_boundary = getattr(
      self._dispatcher,
      "bind_secret_boundary",
      None,
    )
    if callable(bind_dispatcher_boundary):
      bind_dispatcher_boundary(self._secret_boundary)
    self._provider = capability_execution.provider
    self._full_session_id = session_id or "no-session"
    self._sid = self._full_session_id[:12]
    self._session_started_at = float(started_at if started_at is not None else time.time())
    self._emit_session_recap = bool(emit_session_recap)
    self._top_level_skill_lifecycle = top_level_skill_lifecycle
    self._top_level_skill_result_policy = top_level_skill_result_policy
    self._top_level_skill_admission = top_level_skill_admission
    self._skill_run_id = (
      top_level_skill_lifecycle.skill_run_id
      if top_level_skill_lifecycle is not None
      else explicit_skill_run_id
    )
    self._job_id = job_id
    if job_id is not None and getattr(self._dispatcher, "run_context", None) is not None:
      self._dispatcher.run_context.job_id = job_id
    self._workspace_dir = str(workspace_dir) if workspace_dir is not None else None
    self._batch_id = str(batch_id).strip() if batch_id is not None and str(batch_id).strip() else None
    self._auth_config = dict(capability_execution.auth_config)
    self._allow_stub_response = bool(allow_stub_response)
    self._effort_resolution: EffortResolution | None = None
    self._stream_stall_timeout = stream_stall_timeout
    self._mcp_client = mcp_client
    # Pass-through only: the runner neither reads nor writes this fold. It
    # exists so fork and sub-agent children inherit the parent's activations
    # (`runner_fork_agents`, `runner_sub_agents`); the surface the runner
    # advertises comes from the tool-definition getter, which reads the same
    # fold through the session. The retired `_loaded_mcp_servers` had the same
    # shape — this field is deliberately not a second copy of load state.
    self._mcp_activation_fold = (
      mcp_activation_fold if mcp_activation_fold is not None else McpActivationFold()
    )
    self._excluded_tools = set(excluded_tools or set())
    self._get_tool_definitions = get_tool_definitions
    self._on_tool_result = on_tool_result
    self._on_usage = on_usage
    self._commercial_usage_producer = commercial_usage_producer
    self._on_runner_id_assigned: Callable[[str], None] | None = on_runner_id_assigned
    self._on_session_summary = on_session_summary
    self._on_late_usage_event = on_late_usage_event
    self._on_before_stream_complete = on_before_stream_complete
    if final_answer_check is None:
      run_context = getattr(dispatcher, "run_context", None)
      if run_context is not None:
        final_answer_check = run_context.final_answer_check
        final_answer_check_mode = run_context.final_answer_check_mode
    self._final_answer_check = final_answer_check
    self._final_answer_check_mode = final_answer_check_mode
    self._on_tool_timing = on_tool_timing
    self._on_tool_timing_accepts_user_id = _detect_user_id_param(on_tool_timing)
    self._on_tool_timing_accepts_context_surfaces = _detect_keyword_param(on_tool_timing, "context_surfaces")
    self._on_tool_timing_accepts_tool_call_id = _detect_keyword_param(on_tool_timing, "tool_call_id")
    self._on_tool_timing_accepts_request_id = _detect_keyword_param(on_tool_timing, "request_id")
    self._context_surfaces_provider = context_surfaces if callable(context_surfaces) else None
    self._context_surfaces_static = self._normalize_context_surfaces(None if callable(context_surfaces) else context_surfaces)
    self._context_capture = context_capture
    self._last_context_manifest_digest: str | None = None
    self._request_id = str(request_id or uuid.uuid4())
    self._parent_turn_id = parent_turn_id
    self._usage_user_id, self._rate_table_version, self._billing_mode, self._channel = normalize_identity(
      user_id,
      rate_table_version,
      billing_mode,
      channel,
    )
    self._parent_aggregator = _parent_aggregator
    # A delegated child's own aggregator reports under the delegating run's:
    # the child writes its own session summary, the root owns the unit.
    self._usage_parent = _usage_parent
    self._aggregator = _parent_aggregator or _UsageAggregator(
      user_id=self._usage_user_id,
      session_id=self._full_session_id,
      request_id=self._request_id,
      channel=self._channel,
      rate_table_version=self._rate_table_version,
      billing_mode=self._billing_mode,
      parent=_usage_parent,
    )
    self._summary_emitted = False
    self._usage_ledger_dlq_path = (
      Path(usage_ledger_dlq_path).expanduser() if usage_ledger_dlq_path is not None else DEFAULT_USAGE_DLQ_PATH
    )
    self._on_metric = on_metric
    self._sub_agent_config = sub_agent_config
    self._compaction_trigger = compaction_trigger
    self._compaction_instructions = compaction_instructions
    self._containment = containment
    # tool_use_id -> the stub that replaces that result's content in requests
    # once it ages (``tool_result_aging``). The receipt registers it; a rebuilt
    # history repopulates it from the log (``_restore_tool_result_aging_stubs``).
    self._tool_result_aging_stubs: dict[str, str] = {}
    self._tool_result_aging_spill_failure_logged = False
    # The reminder cursor is seeded when the runner is built and reset to the
    # live setting at each compaction; the thresholds the decision compares
    # against (``runner_run_loop``) are read live each turn.
    self._context_pressure_next_reminder_pct = (
      containment.context_pressure_reminder_pct
    )
    self._portable_compaction_failed_est_at: int | None = None
    self._portable_compaction_last_turn: int | None = None
    self._portable_compaction_floor_warned = False
    self._tool_call_timeout = tool_call_timeout
    self._cost_accumulator = (
      _cost_accumulator if _cost_accumulator is not None else CostAccumulator()
    )
    self._last_reported_cost = 0.0
    self._coordinator = coordinator
    # A snapshot of the setting when this runner is built (the registry's
    # retention operand); the children semaphore is sized from the live
    # setting when it is first created.
    self._max_background_tasks = containment.max_concurrent_children
    self._result_requirement = result_requirement
    self._sub_agent_semaphore: asyncio.Semaphore | None = None
    self._active_client: Any | None = None
    self._disconnected = False
    self._tool_abort_event = asyncio.Event()
    try:
      dispatch_params = inspect.signature(self._dispatcher.dispatch).parameters
      self._dispatcher_accepts_abort_event = "abort_event" in dispatch_params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in dispatch_params.values()
      )
      self._dispatcher_accepts_skill_run_context = (
        "skill_run_id" in dispatch_params
        or "workspace_dir" in dispatch_params
        or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in dispatch_params.values())
      )
      self._dispatcher_accepts_readable_resource_snapshot = (
        "capture_readable_resource_snapshot" in dispatch_params
        or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in dispatch_params.values())
      )
      self._dispatcher_accepts_advertised_tool_names = (
        "advertised_tool_names" in dispatch_params
        or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in dispatch_params.values())
      )
    except (TypeError, ValueError):
      self._dispatcher_accepts_abort_event = False
      self._dispatcher_accepts_skill_run_context = False
      self._dispatcher_accepts_readable_resource_snapshot = False
      self._dispatcher_accepts_advertised_tool_names = False
    self._task_registry = task_registry or TaskRegistry(
      max_inflight=self._max_background_tasks,
      id_prefix="bg",
    )
    self._message_inbox = message_inbox
    self._operator_pause_event = operator_pause_event or asyncio.Event()
    self._shutdown_signal_provider = shutdown_signal_provider
    self._notification_queue = NotificationQueue()
    # One value, written unconditionally. The assignment goes through the
    # ``_max_background_tasks`` property, which is a view onto
    # ``TaskRegistry._max_inflight`` (the retention-limit operand). Injected
    # registries and the coordinator override take the same path.
    self._max_background_tasks = (
      self._coordinator.max_workers
      if (self._coordinator is not None and self._coordinator.enabled)
      else self._max_background_tasks_seed
    )
    notification_queue = self._notification_queue
    runner = self

    class _NotificationListener:
      def on_transition(self, entry: TaskEntry, old_state: TaskState, new_state: TaskState) -> None:
        _ = self, old_state
        if _workflow_owns_terminal_notification(entry):
          return
        # Pipeline stages settle on this registry; their delivery is the
        # pipeline's own stage record, not a background-task notification.
        if entry.task_type == "pipeline_stage":
          return
        if new_state in (
          TaskState.COMPLETED,
          TaskState.FAILED,
          TaskState.KILLED,
          TaskState.INTERRUPTED,
          TaskState.PARKED,
        ):
          if entry.completion_envelope is not None:
            notification = _agent_completion_notification(
              entry,
              entry.completion_envelope,
              timestamp=time.time(),
            )
            if notification_queue.push(notification):
              entry.notification_delivery_state = "queued"
            else:
              entry.notification_delivery_state = "queue_omitted"
            return
          event_name = new_state.value
          payload = entry.result or entry.error or {}
          if new_state == TaskState.FAILED and isinstance(
            entry.error,
            dict,
          ):
            payload = _bounded_background_error(entry.error)
          elif new_state in (TaskState.INTERRUPTED, TaskState.PARKED):
            payload = runner._background_task_payload(entry)
          summary = ""
          if entry.result and isinstance(entry.result, dict):
            summary = result_response_text(entry.result)
          elif entry.error and isinstance(entry.error, dict):
            summary = str(payload.get("message", ""))
          notification = TaskNotification(
            task_id=entry.task_id,
            agent_name=entry.agent_name,
            event=event_name,
            summary=summary,
            timestamp=time.time(),
            payload=payload,
            notification_generation=entry.notification_generation,
          )
          _, omission_reason = notification.inline_payload()
          if notification_queue.push(notification):
            entry.notification_delivery_state = (
              "queued"
              if omission_reason is None
              else "payload_omitted"
            )
          else:
            entry.notification_delivery_state = "queue_omitted"

    notifications_enabled = not (
      self._coordinator is not None
      and self._coordinator.enabled
      and not self._coordinator.auto_notify
    )
    self._background_notifications_enabled = notifications_enabled
    if notifications_enabled:
      self._task_registry.add_listener(_NotificationListener())
    self._agent_session_log: AgentSessionLog | None = agent_session_log
    self._context_builder = context_builder
    self._gateway_session_id = (
      gateway_session.session_id
      if gateway_session is not None
      else self._full_session_id
    )
    self._role = "sub_agent" if _is_sub_agent_session_id(self._full_session_id) else "writer"
    self._sub_agent_id = self._full_session_id if self._role == "sub_agent" else None
    self._admitted_self_task = admitted_self_task
    # The restored attempt's own durable evidence; usage settles cumulatively.
    self._admitted_self_prior_evidence = admitted_self_prior_evidence
    # The run kind keying ``soft_turn_threshold``. By default the session role:
    # a ``sub_agent`` child meets the child ladder, a ``writer`` (a watched
    # primary chat) meets one only when ``writer_soft_turn_budget`` is set. A
    # composition root names a kind explicitly when the
    # role would lie: an autonomous ``bg_*`` run is a top-level session nobody
    # watches, so ``runtime_session_objects`` passes ``"autonomous"``; a fork
    # runner is re-keyed ``fork`` where it is made one (``runner_fork_agents``).
    self._soft_budget_kind = (
      soft_budget_kind if soft_budget_kind is not None else self._role
    )
    self._client_kind = self._channel or ("cron" if self._agent_session_log is not None else "cli")
    self._runner_id: str | None = None
    self._write_lease_file: Any | None = None
    self._pending_background_completion_appends: set[
      asyncio.Task[Any]
    ] = set()
    self._pending_background_initializations: set[
      asyncio.Task[Any]
    ] = set()
    self._pending_background_result_acks: dict[
      str,
      tuple[str, int],
    ] = {}
    self._deferred_write_lease_release = False
    self._writer_lease_poisoned = False
    self._write_lease_settlement_waiters: set[
      asyncio.Future[Any]
    ] = set()
    self._durable_attach_emitted = False
    self._last_durable_seq = 0
    self._last_assistant_message_seq: int | None = None
    self._pending_workflow_output_attachments: dict[
      str,
      WorkflowOutputAttachment,
    ] = {}
    self._task_registry_rebuild_lock = asyncio.Lock()
    self._task_registry_rebuilt = False
    self._top_level_skill_started_event: dict[str, Any] | None = None
    self._top_level_skill_started_task: asyncio.Task[Any] | None = None
    self._top_level_skill_started_committed = False
    self._top_level_skill_result_event: dict[str, Any] | None = None
    self._top_level_skill_completion_effect_plan: Any | None = None
    self._top_level_skill_result_task: asyncio.Task[Any] | None = None
    self._top_level_skill_result_failure: BaseException | None = None
    self._top_level_skill_result_failure_code: str | None = None
    self._top_level_skill_result_committed = False
    self._top_level_skill_started_projected = False
    self._top_level_skill_result_projected = False
    self._prepared_top_level_terminal_event: (
      dict[str, Any] | None
    ) = None
    self._deferred_top_level_terminal_event: (
      dict[str, Any] | None
    ) = None
    self._deferred_top_level_terminal_flushed = False
    self._top_level_skill_terminal_committed = False
    self._deferred_top_level_interrupted_event: (
      dict[str, Any] | None
    ) = None
    self._deferred_top_level_interrupted_flushed = False
    self._top_level_skill_detach_committed = False
    self._top_level_skill_settlement_complete = asyncio.Event()
    self._top_level_skill_settlement_error: (
      BaseException | None
    ) = None
    if top_level_skill_admission is not None:
      self._write_lease_file = top_level_skill_admission.transfer(
        session_log=self._top_level_skill_session_log,
      )
      del self._top_level_skill_session_log
    dispatcher.bind_research_file_activity_owner(self.ensure_research_file_activity)

  @property
  def task_registry(self) -> TaskRegistry:
    """The registry of this runner's background tasks, for the code bridge's `hank.wait`/`hank.agent`."""
    return self._task_registry

  @property
  def _background_tasks(self) -> Dict[str, TaskEntry]:
    return self._task_registry._tasks

  @property
  def capability_execution(self) -> BoundCapabilityExecution:
    return self._capability_execution

  def bind_selected_content(
    self,
    bindings: tuple[SelectedContentBinding, ...],
  ) -> None:
    if self._selected_content_bindings_bound:
      raise RuntimeError("selected content is already bound for this runner")
    if not isinstance(bindings, tuple) or not all(
      isinstance(binding, SelectedContentBinding) for binding in bindings
    ):
      raise TypeError("selected content must be an immutable binding tuple")
    self._selected_content_bindings = bindings
    self._selected_content_bindings_bound = True

  def bind_analyst_content(self, content: str | list[dict[str, Any]]) -> None:
    if getattr(self, "_analyst_content", ANALYST_CONTENT_UNSET) is not ANALYST_CONTENT_UNSET:
      raise RuntimeError("analyst content is already bound for this runner")
    if not isinstance(content, (str, list)):
      raise TypeError("analyst content must be text or a content block list")
    self._analyst_content = content

  @property
  def committed_top_level_skill_result_event(
    self,
  ) -> dict[str, Any] | None:
    """Return a defensive copy of the committed top-level skill receipt."""

    if not self._top_level_skill_result_committed:
      return None
    event = self._top_level_skill_result_event
    if event is None:
      raise RuntimeError(
        "Committed top-level skill result is missing its event"
      )
    return deepcopy(event)

  @property
  def top_level_skill_enrolled(self) -> bool:
    return self._top_level_skill_lifecycle is not None

  def classify_server_cancellation_cause(
    self,
  ) -> TopLevelServerTerminalCause:
    """Classify an external cancellation without exception-text inference."""

    provider = self._shutdown_signal_provider
    if provider is not None:
      try:
        if provider():
          return "shutdown"
      except Exception:
        pass
    return "caller_cancellation"

  def set_server_terminal_cause(
    self,
    cause: TopLevelServerTerminalCause,
  ) -> bool:
    """Record a typed cause before the completion fence becomes irrevocable."""

    policy = self._top_level_skill_result_policy
    if policy is None or self._top_level_skill_result_committed:
      return False
    return policy.set_server_terminal_cause(cause)

  def _declared_turn_end_doors(self) -> frozenset[str]:
    """The result tools this run's skill declares: a sub-agent child's
    admitted doors and a top-level or stage skill's policy doors."""

    policy = self._top_level_skill_result_policy
    if policy is None:
      return self._terminal_tool_result_ids
    return self._terminal_tool_result_ids | policy.declared_terminal_doors

  async def wait_for_top_level_skill_settlement(self) -> bool:
    """Wait for durable physical-attempt closure, detach, and lease handoff.

    Awaiting approval leaves the logical named skill open without a final
    result receipt; normal final attempts also settle their result and effect.
    """

    if self._top_level_skill_lifecycle is None:
      return False
    await self._top_level_skill_settlement_complete.wait()
    error = self._top_level_skill_settlement_error
    if error is not None:
      raise error
    return True

  @property
  def effort_introspection(self) -> dict[str, Any] | None:
    """Requested/effective effort for the latest turn, without vendor fragments."""
    resolution = self._effort_resolution
    if resolution is None:
      return None
    return {
      "requested": resolution.requested.value,
      "effective": resolution.effective.value,
      "thinking_enabled_effective": resolution.thinking_enabled_effective,
    }

  async def _evaluate_stop_on_door(
    self,
    ctx: ToolResultContext,
  ) -> None:
    tool_name = str(getattr(ctx, "tool_name", "") or "")
    result = getattr(ctx, "result", None)
    error = getattr(ctx, "error", None)
    dispatch = getattr(ctx, "dispatch", None)
    result_entry = getattr(ctx, "result_entry", None)
    candidate_terminal_disposition = (
      declared_terminal_tool_result_disposition(
        declared_terminal_doors=self._terminal_tool_result_ids,
        tool_name=tool_name,
        result=result,
      )
      if error is None
      else None
    )
    terminal_disposition = None
    if (
      candidate_terminal_disposition == "success"
      and isinstance(dispatch, dict)
      and dispatch.get("outcome") == "ok"
      and isinstance(result_entry, dict)
      and result_entry.get("is_error") is not True
    ):
      terminal_disposition = "success"
    if terminal_disposition is not None:
      self._stop_after_tool_results_reason = "terminal_tool_result"
      self._stop_after_tool_results_tool_name = tool_name
      self._stop_after_tool_results_status = (
        result.get("status")
        if isinstance(result, dict)
        else None
      )
    elif is_door_name(tool_name) and (
      error is not None
      or (isinstance(result_entry, dict) and result_entry.get("is_error") is True)
      or candidate_terminal_disposition == "failure"
      or (
        isinstance(result, dict)
        and (
          result.get("gate_code") == "STOP"
          or result.get("status") in {"STOP", "error", "failed", "failure", "invalid", "rejected"}
        )
      )
    ):
      if getattr(self, "_stop_after_tool_results_reason", None) == "terminal_tool_result":
        self._stop_after_tool_results_reason = None
        self._stop_after_tool_results_tool_name = None
        self._stop_after_tool_results_status = None
    policy = self._top_level_skill_result_policy
    observer = (
      policy.terminal_tool_result_observer
      if policy is not None
      else None
    )
    if observer is None:
      return
    disposition = observer(ctx)
    if inspect.isawaitable(disposition):
      disposition = await disposition
    if disposition is not None:
      if disposition not in {"success", "failure"}:
        raise RuntimeError(
          "Top-level terminal tool observer must return exactly "
          "'success', 'failure', or None"
        )
      self._stop_after_tool_results_reason = (
        "terminal_tool_result"
        if disposition == "success"
        else "terminal_tool_failure"
      )
      self._stop_after_tool_results_tool_name = getattr(
        ctx,
        "tool_name",
        None,
      )
      result = getattr(ctx, "result", None)
      self._stop_after_tool_results_status = (
        result.get("status")
        if isinstance(result, dict)
        else None
      )
      self._stop_after_tool_results_skill_run_id = getattr(
        ctx,
        "skill_run_id",
        None,
      )

  async def _call_on_tool_result(
    self,
    ctx: ToolResultContext,
  ) -> List[Dict[str, Any]]:
    extra_blocks = await RunnerHooksLifecycleMixin._call_on_tool_result(
      self,
      ctx,
    )
    tool_name = str(getattr(ctx, "tool_name", "") or "")
    result = getattr(ctx, "result", None)
    if tool_name in CODE_EXECUTION_TOOL_NAMES and isinstance(result, dict):
      nested_completions = code_cell_nested_completions({
        "type": "tool_call_complete",
        "tool_name": tool_name,
        "result": result,
      })
      for completion in nested_completions:
        nested_tool_name = str(completion.get("tool_name") or "")
        nested_result = completion.get("result")
        nested_error = completion.get("error")
        nested_dispatch = completion.get("dispatch")
        nested_call_id = str(
          completion.get("tool_call_id") or getattr(ctx, "tool_call_id", "") or ""
        )
        nested_result_entry: Dict[str, Any] = {
          "type": "tool_result",
          "tool_use_id": nested_call_id,
          "content": json.dumps(
            nested_result if nested_result is not None else nested_error,
            default=str,
          ),
        }
        if completion.get("is_error") is True:
          nested_result_entry["is_error"] = True
        nested_ctx = replace(
          ctx,
          tool_name=nested_tool_name,
          result=nested_result,
          error=nested_error,
          dispatch=nested_dispatch,
          result_entry=nested_result_entry,
          tool_call_id=nested_call_id,
        )
        await self._evaluate_stop_on_door(nested_ctx)
      return extra_blocks
    await self._evaluate_stop_on_door(ctx)
    return extra_blocks

  @staticmethod
  def _normalize_context_surfaces(surfaces: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return [
      dict(surface)
      for surface in (surfaces or [])
      if isinstance(surface, dict)
    ]

  def _context_surface_records(self) -> list[dict[str, Any]]:
    if self._context_surfaces_provider is None:
      return self._normalize_context_surfaces(self._context_surfaces_static)
    try:
      return self._normalize_context_surfaces(self._context_surfaces_provider())
    except Exception as exc:
      log.warning(
        "[%s] context surface provider failed (non-fatal) | exception_type=%s",
        self._sid,
        type(exc).__name__,
      )
      return self._normalize_context_surfaces(self._context_surfaces_static)

  def _append(self, event: Dict[str, Any]) -> Any | None:
    event = sanitize_tool_event(
      event,
      sink="event_log",
      boundary=getattr(self, "_secret_boundary", None),
    )
    if event.get("type") == "compaction":
      _record_compaction(self._aggregator)
      self._context_pressure_next_reminder_pct = (
        self._containment.context_pressure_reminder_pct
      )
    if event.get("type") in {"stream_complete", "error"}:
      return emit_recap_then_terminal(
        self._log,
        event,
        session_id=self._full_session_id,
        started_at=self._session_started_at,
        emit_recap=self._emit_session_recap,
        usage=getattr(self, "_session_usage_summary", None),
        recap_payload=getattr(self, "_terminal_recap_payload", None),
      )
    return self._log.append(event)

  def request_operator_pause(self) -> None:
    if self._operator_pause_event is None:
      self._operator_pause_event = asyncio.Event()
    self._operator_pause_event.set()

  def _operator_pause_requested(self) -> bool:
    return bool(self._operator_pause_event is not None and self._operator_pause_event.is_set())

  @staticmethod
  def _annotate_result(result: Any, tool_name: str = "") -> Any:
    return annotate_result(result, tool_name=tool_name)

  @staticmethod
  def _make_error_result(
    tool_use_id: str,
    code: str,
    message: str,
    sub_code: str = "",
    data: Dict[str, Any] | None = None,
  ) -> Dict[str, Any]:
    return make_error_result(tool_use_id, code, message, sub_code, data)

  def _compact_model_tool_result_entry(
    self,
    result_entry: Dict[str, Any],
    *,
    tool_name: str,
    on_spill_publication: Callable[[SpillPublication], None] | None = None,
    max_chars: int | None = None,
    retained_entry: Dict[str, Any] | None = None,
  ) -> tuple[Dict[str, Any], Dict[str, Any]]:
    return _compact_model_tool_result_entry(
      result_entry,
      tool_name=tool_name,
      spill_sink=self._spill_dir_provider,
      log_session_id=self._sid,
      logger=log,
      uuid_factory=uuid.uuid4,
      on_spill_publication=on_spill_publication,
      max_chars=max_chars,
      retained_entry=retained_entry,
    )

  @staticmethod
  def _is_error_tool_result_entry(result_entry: Dict[str, Any], content: str) -> bool:
    return is_error_tool_result_entry(result_entry, content)

  @staticmethod
  def _write_tool_result_spill(
    *,
    work_dir: str,
    tool_name: str,
    tool_use_id: Any,
    content: str,
  ) -> tuple[str, str]:
    return write_tool_result_spill(
      work_dir=work_dir,
      tool_name=tool_name,
      tool_use_id=tool_use_id,
      content=content,
      uuid_factory=uuid.uuid4,
    )

  def tool_definitions(self) -> list[dict[str, Any]]:
    return list(self._get_tool_definitions()) if callable(self._get_tool_definitions) else []

  @property
  def dispatcher(self) -> AgentRunnerDispatcher:
    return self._dispatcher

  @property
  def workspace_dir(self) -> str | None:
    return self._workspace_dir

  def _default_tool_definitions(self) -> List[Dict[str, Any]]:
    return _default_tool_definitions(self._get_tool_definitions, self._mcp_client)

  def _display_for_tool(
    self,
    tool_name: str,
    redacted_input: Dict[str, Any] | None,
  ) -> Dict[str, str] | None:
    """A card's display from the title its tool's producer declared on the surface, and the
    section headings its MCP producer declared in the tool's metadata."""
    return resolve_display(
      tool_name,
      redacted_input,
      self._default_tool_definitions(),
      self._mcp_client.get_tool_section_headers() if self._mcp_client is not None else {},
    )

  def _effective_excluded_tools(self) -> set[str]:
    return set(self._excluded_tools)

  def _filter_excluded_tool_definitions(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return _filter_excluded_tool_definitions(tools, self._effective_excluded_tools())

  def _rebuild_filtered_tool_definitions(self, base_kwargs: Dict[str, Any]) -> None:
    base_kwargs["tools"] = self._filter_excluded_tool_definitions(self._default_tool_definitions())

  def _activate_skill_run_id(self, skill_run_id: Any) -> None:
    if self._top_level_skill_lifecycle is not None:
      return
    if type(skill_run_id) is not str:
      return
    normalized = skill_run_id.strip()
    if not normalized or normalized != skill_run_id:
      return
    from .run_identity import RunIdentityCarrierError, validate_run_identity

    try:
      self._skill_run_id = validate_run_identity(normalized)
    except RunIdentityCarrierError:
      return
    run_context = self._dispatcher.run_context
    match (run_context.registry_scope, self._workspace_dir):
      case (RegistryScope(scope_type="session"), _):
        pass
      case (RegistryScope(scope_type="run") | NoRegistryScope(), str() as workspace_dir):
        self._dispatcher.rebind_run_context(replace(
          run_context,
          run_id=self._skill_run_id,
          registry_scope=RegistryScope("run", self._skill_run_id, workspace_dir),
        ))

  def _newly_exposed_tool_names(
    self,
    base_kwargs: Dict[str, Any],
    advertised_before: frozenset[str],
  ) -> List[str]:
    """Name the tools one call newly made advertised, outside the anchor.

    Under an anchored (Anthropic) request a tool outside the anchor is sent
    deferred once a `tool_reference` in the visible history names it, and the
    call that made it callable is where that reference lives.  The exposure is
    the call's own after-minus-before diff of the advertised set, so a tool
    that was already advertised (and so already visible) is never flipped to
    deferred later.  The definitions are kept so a reference stays valid after
    the tool leaves the advertised set; dispatch still gates execution
    (`_effective_excluded_tools`), so a retained definition grants nothing.
    """

    anchor = self._tool_prefix.anchor
    if anchor is None:
      return []
    anchored = {tool["name"] for tool in anchor}
    exposed = {
      str(tool["name"]): tool
      for tool in base_kwargs.get("tools") or []
      if tool["name"] not in anchored and tool["name"] not in advertised_before
    }
    for name, definition in exposed.items():
      self._tool_prefix.exposed[name] = deepcopy(definition)
    return list(exposed)

  def _refresh_tools(self, base_kwargs: Dict[str, Any], _new_servers: List[str]) -> None:
    """Re-advertise after a load; the activation itself is already recorded.

    The handler that loaded the servers appended the activation to the fold,
    which is what the tool-definition getter reads.  The runner used to also
    update its own copy of the loaded-server set, and that second write is the
    desync WP8 removes (T3-I12): there is nothing left here to write.
    """

    self._rebuild_filtered_tool_definitions(base_kwargs)

  async def _emit_stub_response(self, messages: List[Dict[str, Any]]) -> None:
    for event in _build_stub_response_events(messages, provider_name=self._provider.name):
      self._append(event)
      if event.get("type") == "text_delta":
        await asyncio.sleep(0.05)

  def _set_client(self, client: Any) -> None:
    """Track the active httpx client for cleanup on cancellation."""
    self._active_client = client

  async def _close_client(self, client: Any, timeout: float = 2.0) -> None:
    """Close a client and clear tracking if it's the active one."""
    if self._active_client is client:
      self._active_client = None
    await self._provider.close_client(client, timeout=timeout)

  async def force_close(self, timeout: float = 2.0) -> None:
    """Force-close the active client, if any. Safe to call multiple times."""
    client = self._active_client
    if client is not None:
      self._active_client = None
      await self._provider.close_client(client, timeout=timeout)

  def request_stop(self) -> None:
    """Mark this run stopped, without awaiting anything.

    From here no model request and no tool call starts for this run: the
    stream turn and the tool dispatch boundaries both read `_disconnected`.
    The caller that stops a turn calls this in the same loop step as it
    learns of the stop, before any teardown it awaits.
    """
    self._disconnected = True
    self._tool_abort_event.set()

  async def on_disconnect(self) -> None:
    self.request_stop()
    await asyncio.sleep(0)
    try:
      await self.force_close()
    except Exception as exc:
      log.warning("[%s] force_close on disconnect failed (non-fatal): %s", self._sid, exc)
