from __future__ import annotations

import asyncio
import copy
from contextlib import aclosing
import logging
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

from hank_model_transport.auth import ProviderCredentialFailure
from hank_model_transport.message_prefix import message_prefix_boundary
from hank_model_transport.providers.anthropic import referenced_tool_names
from hank_model_transport.providers.anthropic_oauth import AnthropicSourceError
from hank_model_transport.providers.base import normalize_stop_reason
from hank_model_transport.providers.codex import CodexCredentialExpired
from hank_model_transport.providers.tool_input import ToolInputError
from hank_model_transport.capability_execution import CapabilityExecutionResolver, FallbackSkip, ModelFallbackHop
from hank_model_transport.user_provider_keys import UserKeysExhausted, user_key_marker
from model_authority.spend_ledger import spend_context
from model_authority.bind import FailoverCapabilityBind
from model_authority.binding import validate_reported_identity
from model_authority.selection import DEFAULT_THINKING_WITHOUT_PROGRESS_SECONDS
from model_authority.schema import PROTOCOL_FAMILY_BY_PROFILE
from hank_model_transport.providers import ModelInfo
from hank_model_transport.rate_limit import local_queue_left_at, locally_queued
from hank_model_transport.providers.anthropic_helpers import _format_anthropic_rejection_detail
from model_authority.thinking import EffortResolution, ThinkingLevel, parse_effort
from .runner_introspection import format_exc as _format_exc
from .runner_limits import (
  effective_compaction_trigger as _effective_compaction_trigger,
  model_context_window,
  system_prompt_estimate_text,
  token_breakdown_snapshot as _token_breakdown_snapshot,
  token_estimate_snapshot,
)
from .runner_session_events import (
  build_runtime_guard_event,
  build_stream_retry_event,
  error_with_provider_projection,
  provider_error_status,
  provider_failure_error,
)
from .runner_cleanup import attach_cleanup_failure
from .runner_session_lifecycle import _runner_attr
from .commercial_work_start import commercial_budget_stop_fields
from .context_capture import build_request_messages_event, request_hashes
from .skill_context import current_skill
from hank_model_transport.spend_metering import ProviderCallMeter, SpendBudgetBlocked
from .transport_runtime import GATEWAY_SEND_PROMPT_RUNTIME
from .runner_state import (
  StreamTurnFailure,
  StreamTurnResult,
  request_messages_with_reminders,
)
from hank_model_transport.runtime_helpers import (
  apply_message_start_usage as _apply_message_start_usage,
  apply_usage_update as _apply_usage_update,
  select_run_max_tokens,
)
from .tool_dispatch_classification import TRANSPORT_RETRY_POLICY, retry_backoff_seconds
from .runner_streaming import (
  STREAM_STALL_TIMEOUT,
  STREAM_THINKING_STALL_TIMEOUT,
  ThinkingOnlyProgress,
  ThinkingWithoutProgressError,
  classify_guard_outcome,
  effective_stream_stall_timeout,
  observed_thinking_in_messages,
  thinking_level,
)
from .runner_usage import (
  PROVIDER_DIAGNOSTIC_KEYS,
  apply_provider_diagnostics,
  apply_thinking_event,
  usage_snapshot,
  usage_delta_state as _usage_delta_state,
)

if TYPE_CHECKING:
  from hank_model_transport.capability_execution import BoundCapabilityExecution
  from .containment_settings import ContainmentSettings
  from hank_model_transport.multi_user.billing import UsageEvent, UsageState
  from hank_model_transport.providers import ModelProvider
  from .runner_hooks_lifecycle import _UsageTotals
  from .runner_tool_execution import AgentRunnerDispatcher
  from .session import RequestToolPrefix



log = logging.getLogger("agent_gateway.runner")
STREAM_GUARD_POLL_INTERVAL = 2.0
STREAM_PROGRESS_LOG_INTERVAL = 60.0


def _runner_module_attr(name: str, fallback: Any) -> Any:
  module = sys.modules.get("agent_gateway.runner")
  if module is None:
    return fallback
  return getattr(module, name, fallback)


def _format_error_with_rejection_detail(
  formatted_error: str,
  exc: Exception,
) -> str:
  if isinstance(exc, ToolInputError):
    preview = exc.arguments[:240]
    suffix = "..." if len(exc.arguments) > 240 else ""
    return f"{formatted_error} | raw_arguments={preview + suffix!r}"
  rejection_detail = _format_anthropic_rejection_detail(exc)
  if rejection_detail is None:
    return formatted_error
  return f"{formatted_error} | {rejection_detail}"


def credential_expired_terminal_error(
  exc: BaseException,
  *,
  model_key: str,
  label: str,
) -> str | None:
  """Caller-visible state when an expired Codex credential has no chain entry left."""

  if not isinstance(exc, CodexCredentialExpired):
    return None
  key = model_key.strip()
  shown = label.strip()
  named = f"{shown} ({key})" if shown and shown != key else key
  return (
    "CodexCredentialExpired: "
    f"{named} credential has expired: choose another model or re-authenticate"
  )



class RunnerStreamTurnMixin:
  _first_text_at: float | None = None
  # This runner's last fallback hop: the chain position the next hop walks
  # on from. Fresh runners start with none; the shared execution resolver
  # carries still-failed positions into their initial selection.
  _model_fallback_hop: ModelFallbackHop | None = None
  _model_fallback_reason: Literal["usage_limit", "credential_denied", "provider_outage"] | None = None

  if TYPE_CHECKING:
    _billing_mode: Literal["byok", "metered"]
    _capability_execution: BoundCapabilityExecution
    _compaction_instructions: str | None
    _compaction_trigger: int | None
    _containment: ContainmentSettings
    _disconnected: bool
    _dispatcher: AgentRunnerDispatcher
    _effort_resolution: EffortResolution | None
    _last_request_max_tokens: int
    _last_request_message_marker_position: (
      tuple[int, int] | None
    )
    _last_request_system_blocks: tuple[tuple[str, bool], ...]
    _last_request_wire_tools: list[dict[str, Any]]
    _last_request_advertised_tool_names: frozenset[str]
    _tool_prefix: RequestToolPrefix
    _provider: ModelProvider
    _sid: str
    _stream_stall_timeout: float | None

    def _append(self, event: Dict[str, Any]) -> Any | None: ...

    async def _append_durable_event(self, event: Dict[str, Any]) -> Any | None: ...

    def _apply_refreshed_auth_config(
      self,
      config: Dict[str, Any],
      refreshed: Dict[str, Any] | None,
      *,
      failure: ProviderCredentialFailure | None = None,
    ) -> bool: ...

    def _build_usage_event(
      self,
      *,
      model: str,
      usage_totals: _UsageTotals,
    ) -> UsageEvent: ...

    async def _prepare_credential(self, config: Dict[str, Any]) -> bool: ...

    def _call_metric(self, name: str, value: int = 1) -> None: ...

    def _install_capability_execution(
      self,
      config: Dict[str, Any],
      execution: BoundCapabilityExecution,
    ) -> None: ...

    async def _call_on_usage(
      self,
      usage_event: UsageEvent,
      *,
      usage_state: UsageState = "succeeded",
    ) -> None: ...

    async def _close_client(
      self,
      client: Any,
      timeout: float = 2.0,
    ) -> None: ...

    async def _emit_error_event(self, error: str) -> None: ...
    def _effective_excluded_tools(self) -> set[str]: ...


    async def _emit_stream_retry_event(
      self,
      *,
      attempt: int,
      error: str,
      attempt_elapsed_s: float,
      backoff_s: float | None,
    ) -> None: ...

    def _set_client(self, client: Any) -> None: ...

    async def force_close(self, timeout: float = 2.0) -> None: ...

  @staticmethod
  def _thinking_level(enabled: bool) -> ThinkingLevel:
    return _runner_module_attr("thinking_level", thinking_level)(enabled)

  def _effective_stream_stall_timeout(
    self,
    *,
    config: Dict[str, Any],
    model_info: ModelInfo,
    max_tokens: int,
    effort_resolution: EffortResolution | None = None,
    current_messages: List[Dict[str, Any]] | None = None,
  ) -> float:
    observed_thinking = _runner_module_attr(
      "observed_thinking_in_messages",
      observed_thinking_in_messages,
    )(
      current_messages or [],
      model_info=model_info,
    )
    return _runner_attr(self, "effective_stream_stall_timeout", effective_stream_stall_timeout)(
      self._stream_stall_timeout,
      config=config,
      model_info=model_info,
      max_tokens=max_tokens,
      effort_resolution=effort_resolution,
      observed_thinking=observed_thinking,
      stream_stall_timeout_default=_runner_attr(self, "STREAM_STALL_TIMEOUT", STREAM_STALL_TIMEOUT),
      stream_thinking_stall_timeout_default=_runner_attr(
        self,
        "STREAM_THINKING_STALL_TIMEOUT",
        STREAM_THINKING_STALL_TIMEOUT,
      ),
    )

  @staticmethod
  def _classify_guard_outcome(
    guard_reason: tuple[str, str] | None,
    attempt: int,
    max_attempts: int,
  ) -> tuple[str, str, str]:
    return _runner_module_attr("classify_guard_outcome", classify_guard_outcome)(guard_reason, attempt, max_attempts)

  async def _finish_failed_stream_turn(self, client: Any, error: str) -> None:
    cancellation: asyncio.CancelledError | None = None
    try:
      pending_fallback = getattr(self, "_model_fallback_terminal", None)
      self._model_fallback_terminal = None
      if (
        pending_fallback is not None
        and pending_fallback["from"]["model_key"] == self._capability_execution.bind.model_key
      ):
        # The terminal text can carry its provider projection as a `str`
        # subclass; the event holds the plain text, as the error event does.
        pending_fallback["primary_failure"]["detail"] = str(error)
        self._append(pending_fallback)
      await self._emit_error_event(error)
    except asyncio.CancelledError as exc:
      cancellation = exc
      raise
    finally:
      # Standalone settlement drains before re-raising cancellation; cleanup
      # must not replace that cancellation with a provider close failure.
      try:
        await self._close_client(client, timeout=5.0)
      except Exception as exc:
        if cancellation is None:
          raise
        _runner_attr(self, "log", log).warning(
          "[%s] client close after cancelled stream failed: %s",
          self._sid,
          attach_cleanup_failure(cancellation, exc),
        )

  async def _stream_turn(
    self,
    *,
    client: Any,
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
    usage_totals: _UsageTotals,
    text_transform: Callable[[str], str] | None = None,
    request_reminders: Sequence[str] = (),
  ) -> Tuple[Any, StreamTurnResult] | StreamTurnFailure | None:
    self._model_fallback_terminal: Dict[str, Any] | None = None
    asyncio_module = _runner_attr(self, "asyncio", asyncio)
    time_module = _runner_attr(self, "time", time)
    logger = _runner_attr(self, "log", log)
    cancelled_error_type = getattr(asyncio_module, "CancelledError", asyncio.CancelledError)
    first_completed = getattr(asyncio_module, "FIRST_COMPLETED", asyncio.FIRST_COMPLETED)
    stream_retry_max = TRANSPORT_RETRY_POLICY.max_retries
    stream_guard_poll_interval = _runner_attr(self, "STREAM_GUARD_POLL_INTERVAL", STREAM_GUARD_POLL_INTERVAL)
    last_progress_at = time_module.monotonic()
    progress_events = 0
    thinking_progress = ThinkingOnlyProgress()
    guard_reason: tuple[str, str] | None = None
    request_messages = request_messages_with_reminders(
      current_messages,
      request_reminders,
    )
    def _bound_request_facts() -> tuple[ThinkingLevel, EffortResolution, float, float]:
      requested = parse_effort(
        config.get("effort"),
        field_name="capability_execution.effort",
      )
      if requested is None:
        raise ValueError(
          "native execution requires an explicitly bound effort"
        )
      bound_effort = self._capability_execution.bind.effort
      if requested.value != bound_effort:
        raise ValueError(
          "runtime effort does not match the immutable capability bind"
        )
      resolution = self._provider.resolve_effort(
        requested=requested,
        model=config["model"],
        model_info=model_info,
        max_tokens=max_tokens,
        auth_mode=config.get("auth_mode"),
        base_url=config.get("base_url") or config.get("baseURL"),
        compat=config.get("compat"),
      )
      if (
        resolution.requested != requested
        or resolution.effective != requested
      ):
        raise ValueError(
          (
            f"native execution cannot preserve bound effort "
            f"{requested.value!r} for "
            f"{self._capability_execution.bind.provider}:"
            f"{self._capability_execution.bind.upstream_model} "
            f"with max_tokens={max_tokens}"
          )
        )
      self._effort_resolution = resolution
      stall_timeout = self._effective_stream_stall_timeout(
        config=config,
        model_info=model_info,
        max_tokens=max_tokens,
        current_messages=request_messages,
        effort_resolution=resolution,
      )
      bind = self._capability_execution.bind
      resolver = self._capability_execution.resolver
      if isinstance(bind, FailoverCapabilityBind):
        role = bind.requested_role
      else:
        dispatcher = getattr(self, "_dispatcher", None)
        turn_context = (
          dispatcher.capture_spawning_turn().context if dispatcher is not None else None
        )
        provenance = turn_context.selection_provenance if turn_context is not None else None
        role = provenance.role if provenance is not None else None
      thinking_timeout = (
        DEFAULT_THINKING_WITHOUT_PROGRESS_SECONDS
        if resolver is None
        else resolver.selection_policy.thinking_without_progress_seconds(
          bind.capability_id, role=role,
        )
      )
      return requested, resolution, stall_timeout, float(thinking_timeout)

    requested_effort, effort_resolution, _effective_stall_timeout, _thinking_without_progress_timeout = _bound_request_facts()

    def _history_fits(execution: BoundCapabilityExecution) -> bool:
      estimate = token_estimate_snapshot(
        system_text=system_prompt_estimate_text(system_prompt),
        messages=request_messages,
        tools=base_kwargs.get("tools") or [],
      )
      return estimate.est_total_tokens <= model_context_window(
        execution.provider.get_model_info(execution.bind.upstream_model),
        self._containment,
      )

    def _model_ref(execution: BoundCapabilityExecution) -> Dict[str, Any]:
      bind = execution.bind
      entry = execution.registry.models.get(bind.model_key)
      return {
        "model_key": bind.model_key,
        "label": entry.label if entry is not None else bind.model_key,
        "provider": bind.provider,
        "upstream_model": bind.upstream_model,
        "effort": bind.effort,
      }

    async def _hop_model_fallback(
      reason: Literal["usage_limit", "credential_denied", "provider_outage"],
      reset_at: float | None,
    ) -> bool:
      """Move the remaining attempts to the next chain entry (design §6.5).

      The hop happens before this attempt has produced text or reasoning;
      completed tool effects stay in the transcript, never replayed. The
      resolver remembers credential failures for fresh runners in this
      authenticated selection scope.
      """

      nonlocal client, model_info, max_tokens, requested_effort, effort_resolution, _effective_stall_timeout, _thinking_without_progress_timeout
      nonlocal prepare_credential
      if isinstance(self._capability_execution.bind, FailoverCapabilityBind):
        return False
      # A reached reservation ends the job before the next provider request.
      # This is not a hop reason. rulings-index WA-ACCOUNT-BUDGET.
      stop = commercial_budget_stop_fields(
        getattr(self, "_commercial_usage_producer", None)
      )
      if stop is not None:
        setattr(self, "_request_boundary_stop_reason", "commercial_budget_reached")
        emit_interrupted = _runner_attr(self, "_emit_interrupted_event", None)
        if emit_interrupted is not None:
          await emit_interrupted(
            "commercial_budget_reached",
            extra_fields=stop,
          )
        return False
      context = self._dispatcher.capture_spawning_turn().context
      snapshot = context.selection_snapshot if context is not None else None
      if snapshot is None or context is None:
        return False
      primary = self._capability_execution
      if primary.resolver is not None:
        primary.resolver._record_model_fallback_failure(
          primary, snapshot,
          selection_provenance=context.selection_provenance,
          previous=self._model_fallback_hop,
          reason=reason,
          reset_at=reset_at,
        )
      skipped_reasons: list[FallbackSkip] = []
      hop = CapabilityExecutionResolver.rebind_model_fallback(
        primary, snapshot,
        selection_provenance=context.selection_provenance,
        history_fits=_history_fits,
        previous=self._model_fallback_hop,
        skipped_out=skipped_reasons,
      )
      if hop is None:
        reasons_summary = "; ".join(f"{s.model_key}: {s.code}" for s in skipped_reasons) if skipped_reasons else "none evaluated"
        logger.warning(
          "[%s] %s on %s with no eligible fallback chain entry (evaluated candidates: %s)",
          self._sid,
          reason,
          primary.bind.model_key,
          reasons_summary,
        )
        self._model_fallback_terminal = {
          "type": "model_fallback",
          "outcome": "exhausted",
          "from": _model_ref(primary),
          "to": None,
          "reason": reason,
          "reset_at": reset_at,
          "primary_failure": {
            "model_key": primary.bind.model_key,
            "code": "provider_exhausted" if reason == "usage_limit" else reason,
            "reset_at": reset_at,
          },
          "skipped": [
            {
              "model_key": skip.model_key,
              "code": skip.code,
              "detail": skip.detail,
              "reset_at": skip.reset_at,
            }
            for skip in skipped_reasons
          ],
        }
        return False
      # The failed attempt's client belongs to the provider that created it;
      # the retry below builds the next one from the fallback's provider.
      await self._close_client(client, timeout=2.0)
      client = None
      self._install_capability_execution(config, hop.execution)
      prepare_credential = True
      self._model_fallback_hop = hop
      self._model_fallback_reason = reason
      model_info = self._provider.get_model_info(hop.execution.bind.upstream_model)
      max_tokens = select_run_max_tokens(
        config,
        model_info=model_info,
      ).value
      requested_effort, effort_resolution, _effective_stall_timeout, _thinking_without_progress_timeout = _bound_request_facts()
      tried_credential_refs.add(hop.execution.bind.credential_ref)
      logger.warning(
        "[%s] Model fallback on turn %d: %s -> %s (%s, role %s, chain index %d)",
        self._sid,
        turn_count,
        primary.bind.model_key,
        hop.execution.bind.model_key,
        reason,
        hop.role,
        hop.chain_index,
      )
      self._call_metric("gateway.model_fallback", 1)
      self._append({
        "type": "model_fallback",
        "from": _model_ref(primary),
        "to": _model_ref(hop.execution),
        "reason": reason,
        "reset_at": reset_at,
        "role": hop.role,
        "chain_index": hop.chain_index,
        "skipped": [
          {
            "model_key": skip.model_key,
            "code": skip.code,
            "detail": skip.detail,
            "reset_at": skip.reset_at,
          }
          for skip in hop.skipped
        ],
      })
      return True

    def _make_params() -> tuple[
      Dict[str, Any], frozenset[str], List[Dict[str, Any]], Dict[str, Any] | None,
    ]:
      # The request's reminders go after the history is normalized: the
      # provider reads them as the request's tail, and the cache and fork
      # prefix is the history before them.
      normalized_history = self._provider.normalize_messages(current_messages, model_info)
      prefix_boundary = message_prefix_boundary(normalized_history)
      normalized_messages = request_messages_with_reminders(
        normalized_history,
        request_reminders,
      )
      request_tools = copy.deepcopy(base_kwargs.get("tools") or [])
      advertised_tool_names = frozenset(
        str(definition.get("name") or "").strip()
        for definition in request_tools
        if isinstance(definition, dict)
        and str(definition.get("name") or "").strip()
      )
      is_messages = (
        PROTOCOL_FAMILY_BY_PROFILE[self._capability_execution.bind.protocol_profile]
        == "anthropic.messages"
      )
      fork_kwargs: Dict[str, Any] = {}
      if is_messages:
        prefix = self._tool_prefix
        if not any(
          message.get("role") == "assistant" for message in normalized_messages
        ):
          # A conversation with no assistant turn yet is a new one (a pack
          # runs several skills, each from fresh history, on one session): it
          # anchors on its own first request, not on a predecessor's.
          prefix.anchor = None
          prefix.exposed.clear()
          prefix.framing_tool = None
        if prefix.anchor is None:
          prefix.framing_tool = None
          candidates: list[dict[str, Any]] = []
          mcp_client = getattr(self, "_mcp_client", None)
          if mcp_client is not None and hasattr(mcp_client, "get_tool_definitions"):
            try:
              raw_mcp_defs = mcp_client.get_tool_definitions()
              if isinstance(raw_mcp_defs, list):
                candidates.extend(raw_mcp_defs)
            except Exception:
              pass
          default_defs_fn = getattr(self, "_default_tool_definitions", None)
          if callable(default_defs_fn):
            try:
              raw_default_defs = default_defs_fn()
              if isinstance(raw_default_defs, list):
                candidates.extend(raw_default_defs)
            except Exception:
              pass
          # The filter removes names from this request's advertised surface.
          # Those are not deferral frames: an excluded tool is not loadable.
          # A session catalog still carries the excluded skill set (a tool the
          # filter removed that a later skill allow puts back). That definition
          # is the request-1 frame when nothing unadvertised remains on the
          # surface — the prefix must already be in deferred form before the
          # allow lands. A runner with no session has no such set.
          excluded_names = self._effective_excluded_tools()
          session_catalog = getattr(self, "_gateway_session", None) is not None
          skill_frame: dict[str, Any] | None = None
          for tool in candidates:
            if not isinstance(tool, dict):
              continue
            name = str(tool.get("name") or "").strip()
            if not name or name in advertised_tool_names:
              continue
            if name not in excluded_names:
              prefix.framing_tool = {
                key: value for key, value in tool.items() if key != "cache_control"
              }
              skill_frame = None
              break
            if session_catalog and skill_frame is None:
              skill_frame = {
                key: value for key, value in tool.items() if key != "cache_control"
              }
          else:
            if skill_frame is not None:
              prefix.framing_tool = skill_frame
        fork_kwargs = {
          "fork_mode": bool(getattr(self, "_fork_mode", False)),
          "fork_marker_position": getattr(
            self,
            "_fork_marker_position",
            None,
          ),
          "tool_anchor": copy.deepcopy(prefix.anchor),
          "framing_tool": copy.deepcopy(prefix.framing_tool),
          "message_prefix_boundary": prefix_boundary,
        }
        if prefix.anchor is not None:
          # A tool the visible history references keeps its definition even
          # after it leaves the advertised set, or the reference is a 400.  It
          # is on the wire for that reference only and confers no authority.
          referenced = referenced_tool_names(normalized_messages)
          request_tools.extend(
            copy.deepcopy(definition)
            for name, definition in prefix.exposed.items()
            if name in referenced and name not in advertised_tool_names
          )
      params = self._provider.build_request_params(
        model=config["model"],
        messages=normalized_messages,
        system_prompt=system_prompt,
        tools=request_tools,
        max_tokens=max_tokens,
        thinking_level=requested_effort,
        effort_resolution=effort_resolution,
        auth_mode=config["auth_mode"],
        base_url=config.get("base_url") or config.get("baseURL"),
        compat=config.get("compat"),
        compaction_trigger=_runner_attr(self, "_effective_compaction_trigger", _effective_compaction_trigger)(
          self._compaction_trigger,
          model_info,
          self._containment,
        ),
        compaction_instructions=self._compaction_instructions,
        **fork_kwargs,
      )
      if is_messages and self._tool_prefix.anchor is None:
        anchor = [
          tool for tool in params.get("tools") or []
          if not tool.get("defer_loading")
        ]
        self._tool_prefix.anchor = copy.deepcopy(anchor) if anchor else None
      rendered_system_blocks: list[tuple[str, bool]] = []
      for block in params.get("system") or []:
        if not isinstance(block, dict):
          continue
        text = str(block.get("text") or "")
        if text:
          rendered_system_blocks.append(
            (text, "cache_control" in block)
          )
      marker_locations: list[tuple[int, int]] = []
      for message_index, message in enumerate(
        params.get("messages") or []
      ):
        if not isinstance(message, dict):
          continue
        content = message.get("content")
        if not isinstance(content, list):
          continue
        marker_locations.extend(
          (message_index, block_index)
          for block_index, block in enumerate(content)
          if isinstance(block, dict)
          and "cache_control" in block
        )
      self._last_request_system_blocks = tuple(
        rendered_system_blocks
      )
      self._last_request_wire_tools = copy.deepcopy(
        params.get("tools") or []
      )
      self._last_request_advertised_tool_names = advertised_tool_names
      if marker_locations:
        # A provider that renders message cache markers (Anthropic) placed
        # exactly one at message_prefix_boundary, or none could be pinned.
        self._last_request_message_marker_position = (
          marker_locations[0] if len(marker_locations) == 1 else None
        )
      elif is_messages:
        # Anthropic declined to place its marker (four breakpoints already,
        # or a non-user final message): its fork child could not pin it.
        self._last_request_message_marker_position = None
      else:
        # Markerless protocols: the same boundary, read from the history.
        self._last_request_message_marker_position = prefix_boundary
      self._last_request_max_tokens = max_tokens
      # The history message the reminders were appended to; None when the
      # request carries none or they are a message of their own.
      tail_base = (
        normalized_history[-1]
        if normalized_messages is not normalized_history
        and len(normalized_messages) == len(normalized_history)
        else None
      )
      return params, advertised_tool_names, normalized_messages, tail_base

    async def _record_request_messages(
      params: Dict[str, Any],
      sent: List[Dict[str, Any]],
      tail_base: Dict[str, Any] | None,
      attempt: int,
    ) -> None:
      # Observability (``build_request_messages_event``): hashes only, and a
      # failure to build or write the record never touches the request.
      try:
        await self._append_durable_event(build_request_messages_event(
          hashes=request_hashes(
            params,
            system=system_prompt,
            tools=base_kwargs.get("tools") or [],
            messages=sent,
          ),
          session_id=str(getattr(self, "_full_session_id", None) or ""),
          request_id=getattr(self, "_request_id", None),
          turn=turn_count,
          attempt=attempt,
          built_messages=sent,
          carries_tail_reminders=any(request_reminders),
          tail_base=tail_base,
        ))
      except Exception as exc:
        logger.warning(
          "[%s] request messages record suppressed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )

    # A repair turn whose text the caller transforms before the client sees it
    # (the citation hold repair splices the returned clauses into the draft):
    # its text is held back and emitted once at the end.
    tool_turn_text_rule: str | None = "text_transform" if text_transform else None
    suppress_tool_turn_text = tool_turn_text_rule is not None

    def _attempt_meter() -> ProviderCallMeter:
      """The ledger meter for the provider call this attempt is about to make.

      Built per attempt from the live provider, bind and credential material:
      rotation and model fallback replace them between attempts.
      """
      bind = self._capability_execution.bind
      resolver = self._capability_execution.resolver
      marker = user_key_marker(config)
      owner = resolver.risk_user_id if resolver is not None else None
      if owner is None and marker is not None:
        owner = marker.risk_user_id
      with spend_context(**({"run_owner": str(owner)} if owner is not None else {})):
        return ProviderCallMeter(
          runtime=GATEWAY_SEND_PROMPT_RUNTIME,
          provider=self._provider,
          provider_name=bind.provider,
          model=config["model"],
          model_key=bind.model_key,
          config=config,
          call_site="chat_turn",
          session_id=getattr(self, "_full_session_id", None),
          request_id=getattr(self, "_request_id", None),
          run_id=getattr(self, "_skill_run_id", None),
          skill=current_skill(),
          attrs={
            "capability_id": bind.capability_id, "turn": turn_count,
            **self._capability_execution.answer_attribution,
          },
        )

    async def _consume_metered(
      params: Dict[str, Any], result: StreamTurnResult, meter: ProviderCallMeter,
    ) -> None:
      # aclosing: the ledger row is written when the metered stream finishes,
      # so a consumer error closes it here instead of at garbage collection.
      async with aclosing(meter.stream(client, params)) as events:
        await _consume_stream(events, result)

    async def _consume_stream(events: Any, result: StreamTurnResult) -> None:
      nonlocal last_progress_at, progress_events
      first_turn = turn_count == 1
      logger.debug("[%s] Turn %d stream open", self._sid, turn_count)
      thinking_block_chars = 0

      async for event in events:
        thinking_progress.observe(event, now=time_module.monotonic())
        event_type = event.type
        if event_type != "heartbeat":
          progress_events += 1
        if event_type != "heartbeat":
          last_progress_at = time_module.monotonic()

        if event_type == "message_start":
          bind = self._capability_execution.bind
          usage_totals.update({
            "capability_bind": bind.to_json(),
          })
          usage_totals.update(self._capability_execution.answer_attribution)
          apply_provider_diagnostics(usage_totals, event)
          if event.provider_reported_model is not None:
            usage_totals["provider_reported_model"] = validate_reported_identity(
              bind,
              event.provider_reported_model,
              registry=self._capability_execution.registry,
            )
          _runner_attr(self, "_apply_message_start_usage", _apply_message_start_usage)(
            usage_totals,
            input_tokens=event.input_tokens,
            cache_creation_tokens=event.cache_creation_tokens,
            cache_read_tokens=event.cache_read_tokens,
            provider_units=event.provider_units,
            provider_unit_deltas=event.provider_unit_deltas,
            provider_wait_ms=event.provider_wait_ms,
          )
          if first_turn:
            uncached_input_tokens = int(
              getattr(event, "input_tokens", 0) or 0
            )
            cache_creation_input_tokens = int(
              getattr(event, "cache_creation_tokens", 0) or 0
            )
            cache_read_input_tokens = int(
              getattr(event, "cache_read_tokens", 0) or 0
            )
            gross_input_tokens = (
              uncached_input_tokens
              + cache_creation_input_tokens
              + cache_read_input_tokens
            )
            logger.info(
              "[%s] Cache | read=%d create=%d uncached=%d",
              self._sid,
              cache_read_input_tokens,
              cache_creation_input_tokens,
              uncached_input_tokens,
            )
            breakdown = _runner_attr(self, "_token_breakdown_snapshot", _token_breakdown_snapshot)(
              input_tokens=gross_input_tokens,
              system_chars=system_chars,
              tools_chars=tools_chars,
              messages=request_messages,
            )
            if breakdown is not None:
              logger.info(
                "[%s] Token breakdown | system=%d (%d%%) tools=%d (%d%%) messages=%d (%d%%) | total=%d",
                self._sid,
                breakdown.est_system_tokens,
                breakdown.pct_system,
                breakdown.est_tools_tokens,
                breakdown.pct_tools,
                breakdown.est_messages_tokens,
                breakdown.pct_messages,
                breakdown.input_tokens,
                extra={
                  "data": {
                    "event": "token_breakdown",
                    "session_id": self._sid,
                    "turn": turn_count,
                    "input_tokens": breakdown.input_tokens,
                    "est_system_tokens": breakdown.est_system_tokens,
                    "est_tools_tokens": breakdown.est_tools_tokens,
                    "est_messages_tokens": breakdown.est_messages_tokens,
                    "pct_system": breakdown.pct_system,
                    "pct_tools": breakdown.pct_tools,
                    "pct_messages": breakdown.pct_messages,
                  }
                },
              )
          continue

        if event_type == "text_delta":
          text = str(event.text or "")
          if text and result.first_token_t is None:
            result.first_token_t = time_module.time()
            if self._first_text_at is None:
              self._first_text_at = result.first_token_t
          if not suppress_tool_turn_text:
            if text:
              self._append({"type": "text_delta", "text": text})
          result.full_text += text
          continue

        if event_type == "text_end":
          if isinstance(event.raw_block, dict):
            result.content_blocks.append(event.raw_block)
          continue

        if event_type in {"thinking_delta", "thinking_end"}:
          thinking_block_chars = apply_thinking_event(usage_totals, event, thinking_block_chars)

        if event_type == "thinking_delta":
          self._append({"type": "thinking_delta", "text": str(event.thinking_text or "")})
          continue

        if event_type == "thinking_end":
          if isinstance(event.raw_block, dict):
            result.content_blocks.append(event.raw_block)
          logger.info("[%s] Thinking block complete | %d chars", self._sid, len(str(event.thinking_text or "")))
          continue

        if event_type == "heartbeat":
          continue

        if event_type == "stream_progress":
          continue

        if event_type == "tool_use_start":
          continue

        if event_type == "tool_use_end":
          if isinstance(event.raw_block, dict):
            history_block = copy.deepcopy(event.raw_block)
            history_block["input"] = copy.deepcopy(
              event.tool_input or {}
            )
            result.content_blocks.append(history_block)
          result.tool_uses.append((event.tool_id, event.tool_name or "tool", dict(event.tool_input or {})))
          continue

        if event_type == "tool_use_truncated":
          # Incomplete tool call cut off by max_tokens: omit from tool_uses and
          # content_blocks so the runner's max_tokens recovery path nudges the
          # model to re-issue the complete call cleanly.
          logger.info(
            "[%s] Tool use block truncated at max_tokens: %s (id=%s, %d raw chars)",
            self._sid,
            event.tool_name or "tool",
            event.tool_id,
            len(str(event.tool_input_json or "")),
          )
          continue

        if event_type == "compaction":
          if isinstance(event.raw_block, dict):
            result.content_blocks.append(event.raw_block)
          content = event.raw_block.get("content") if isinstance(event.raw_block, dict) else event.text
          chars = len(content) if isinstance(content, str) else 0
          self._append({"type": "compaction", "chars": chars})
          logger.info("[%s] Compaction block | %d chars", self._sid, chars)
          continue

        if event_type == "usage_update":
          _runner_attr(self, "_apply_usage_update", _apply_usage_update)(
            usage_totals,
            input_tokens=event.input_tokens,
            output_tokens=event.output_tokens,
            reasoning_tokens=event.reasoning_tokens,
            cache_creation_tokens=event.cache_creation_tokens,
            cache_read_tokens=event.cache_read_tokens,
            provider_units=event.provider_units,
            provider_unit_deltas=event.provider_unit_deltas,
          )
          continue

        if event_type == "message_end":
          raw_stop = str(event.stop_reason or "").strip()
          if raw_stop:
            normalized_stop, unmapped_raw = normalize_stop_reason(
              raw_stop,
              saw_tool_use=bool(result.tool_uses),
            )
            result.stop_reason = normalized_stop
            if unmapped_raw is not None:
              result.stop_details = {
                **(event.stop_details or {}),
                "raw_stop_reason": unmapped_raw,
              }
            else:
              result.stop_details = event.stop_details
          else:
            result.stop_reason = None
            result.stop_details = event.stop_details
          result.request_input_tokens = event.request_input_tokens
          apply_provider_diagnostics(usage_totals, event)

      logger.debug("[%s] Turn %d stream end", self._sid, turn_count)

    async def _stream_guard(task: asyncio.Task, turn_start_mono: float) -> None:
      nonlocal guard_reason, last_progress_at
      next_progress_log_at = turn_start_mono + STREAM_PROGRESS_LOG_INTERVAL
      while not task.done():
        await asyncio_module.sleep(stream_guard_poll_interval)
        if task.done():
          return
        now = time_module.monotonic()
        if locally_queued(task):
          # Local capacity waiting is not silence from the provider peer.
          # Keep emitting liveness without fabricating peer progress.
          stall = 0.0
        else:
          left_queue_at = local_queue_left_at(task)
          if left_queue_at is not None and left_queue_at > last_progress_at:
            # A queue wait can start and finish entirely between guard polls.
            last_progress_at = left_queue_at
          stall = now - last_progress_at
        thinking_elapsed = thinking_progress.elapsed(now=now)
        if (
          thinking_elapsed is not None
          and _thinking_without_progress_timeout > 0
          and thinking_elapsed >= _thinking_without_progress_timeout
        ):
          error = ThinkingWithoutProgressError(thinking_elapsed, session_id=self._sid)
          guard_reason = (error.code, str(error))
          logger.error("[%s] Turn %d watchdog (%s): %s", self._sid, turn_count, error.code, error)
          task.cancel()
          return
        if stall > _effective_stall_timeout:
          guard_reason = ("stall", f"no stream progress for {stall:.0f}s")
          logger.error("[%s] Turn %d watchdog (%s): %s", self._sid, turn_count, guard_reason[0], guard_reason[1])
          task.cancel()
          return
        if now >= next_progress_log_at:
          logger.info(
            "[%s] Turn %d streaming: elapsed=%.0fs last_progress=%.0fs ago events=%d",
            self._sid,
            turn_count,
            now - turn_start_mono,
            stall,
            progress_events,
          )
          # Liveness signal: a parent's activity guard stamps a child from it
          # while the child streams output (a large tool input appends nothing
          # else). Clients drop it. Not in the session log; the chat transcript
          # and autonomous events files record it like every streamed event.
          self._append({
            "type": "heartbeat",
            "elapsed_s": int(now - turn_start_mono),
            "last_progress_s": int(stall),
            "events": progress_events,
          })
          next_progress_log_at = now + STREAM_PROGRESS_LOG_INTERVAL

    stream_error: Exception | None = None
    # The provider's classification of ``stream_error``, kept with the error it
    # names so the terminal after the loop reads the same decision.
    classified_failure: tuple[Exception, ProviderCredentialFailure | None] | None = None
    tried_credential_refs = {self._capability_execution.bind.credential_ref}
    transient_retries = 0
    next_retry_delay: float = 0.0
    attempt = -1
    attempt_start_mono = time_module.monotonic()
    # The incoming client was prepared by the run loop. Only a model hop
    # starts another ranking episode; rotation already selected fresh material.
    prepare_credential = False

    def _raise_if_disconnected(exc: Exception | None = None) -> None:
      if not self._disconnected:
        return
      if exc is not None:
        raise exc
      if stream_error is not None:
        raise stream_error
      raise asyncio_module.CancelledError()

    def _raise_if_stopped() -> None:
      # The model-request boundary, the first attempt included: a run that was
      # stopped (`request_stop`) or whose task holds a cancel request (one that
      # a hook awaited by the loop took and returned from) sends no request.
      current_task = asyncio.current_task()
      if self._disconnected or (
        current_task is not None and current_task.cancelling() > 0
      ):
        raise cancelled_error_type("caller_aborted")

    async def _emit_stream_retry(
      attempt: int, attempt_start_mono: float, error: str, *, new_credential: bool = False,
    ) -> None:
      nonlocal next_retry_delay
      if new_credential:
        backoff_s: float | None = 0.0
        next_retry_delay = 0.0
      elif transient_retries < stream_retry_max:
        backoff_s = retry_backoff_seconds(transient_retries + 1, TRANSPORT_RETRY_POLICY)
        next_retry_delay = backoff_s
      else:
        backoff_s = None
        next_retry_delay = 0.0
      if not result.full_text and not attempt_reasoning_chars:
        await self._emit_stream_retry_event(
          attempt=attempt,
          error=error,
          attempt_elapsed_s=time_module.monotonic() - attempt_start_mono,
          backoff_s=backoff_s,
        )
        return
      event = build_stream_retry_event(
        attempt=attempt,
        error=error,
        attempt_elapsed_s=time_module.monotonic() - attempt_start_mono,
        backoff_s=backoff_s,
        retained_text_chars=0,
        discarded_text_chars=len(result.full_text),
        retained_reasoning_chars=0,
        discarded_reasoning_chars=attempt_reasoning_chars,
      )
      await self._append_durable_event(event)
      self._append(event)

    def _finalize_stream_result(result: StreamTurnResult, *, complete: bool = True) -> str:
      """Settle the turn's visible text; returns the text removed from a
      tool-use turn, ``""`` when none was."""
      removed_text = ""
      if suppress_tool_turn_text:
        if result.tool_uses:
          if result.full_text:
            logger.info(
              "[%s] Suppressed %d chars of assistant text from tool-use turn %d",
              self._sid,
              len(result.full_text),
              turn_count,
            )
          removed_text = result.full_text
          result.full_text = ""
          result.content_blocks = [
            block
            for block in result.content_blocks
            if not (isinstance(block, dict) and block.get("type") == "text")
          ]
        elif result.full_text:
          if text_transform is not None:
            # The transform reads a whole reply. A reply the provider cut off
            # (a stream failure, a max_tokens stop) stays raw and unemitted;
            # the run loop settles it or continues it (audit 1b7646d5b287).
            if not complete or result.stop_reason != "end_turn":
              return removed_text
            result.full_text = text_transform(result.full_text)
            result.content_blocks = [
              block
              for block in result.content_blocks
              if not (isinstance(block, dict) and block.get("type") == "text")
            ] + [{"type": "text", "text": result.full_text}]
          self._append({"type": "text_delta", "text": result.full_text})
      return removed_text

    async def _record_removed_tool_turn_text(removed_text: str) -> None:
      if not removed_text:
        return
      try:
        await self._append_durable_event({
          **build_runtime_guard_event(
            guard="tool_turn_text_removed",
            message=removed_text,
          ),
          "rule": tool_turn_text_rule,
          "turn": turn_count,
        })
      except Exception as exc:
        logger.warning(
          "[%s] removed tool-turn text record suppressed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )

    async def _preserve_partial(error: str) -> Tuple[Any, StreamTurnResult]:
      # This is settlement, not continuation: replaying the original request
      # cannot resume either the delivered text or the provider's reasoning.
      if partial_usage_state.has_tokens:
        await self._call_on_usage(
          self._build_usage_event(model=config["model"], usage_totals=partial_usage),
          usage_state="failed_billable",
        )
      completed_text_chars = sum(
        len(block["text"])
        for block in result.content_blocks
        if block.get("type") == "text"
      )
      if completed_text_chars < len(result.full_text):
        result.content_blocks.append({
          "type": "text",
          "text": result.full_text[completed_text_chars:],
        })
      streamed_text_chars = len(result.full_text)
      await _record_removed_tool_turn_text(
        _finalize_stream_result(result, complete=False)
      )
      retained_text = sum(
        len(str(block.get("text") or ""))
        for block in result.content_blocks
        if isinstance(block, dict) and block.get("type") == "text"
      )
      retained_reasoning = sum(
        len(str(block.get("thinking") or ""))
        for block in result.content_blocks
        if isinstance(block, dict) and block.get("type") == "thinking"
      )
      result.stop_reason = "partial_stream_failure"
      result.stop_details = {
        "error": str(error),
        "retained_text_chars": retained_text,
        "retained_reasoning_chars": retained_reasoning,
      }
      event = build_stream_retry_event(
        attempt=attempt,
        error=error,
        attempt_elapsed_s=time_module.monotonic() - attempt_start_mono,
        backoff_s=None,
        settlement="preserve_partial",
        retained_text_chars=retained_text,
        discarded_text_chars=max(0, streamed_text_chars - retained_text),
        retained_reasoning_chars=retained_reasoning,
        discarded_reasoning_chars=max(0, attempt_reasoning_chars - retained_reasoning),
      )
      await self._append_durable_event(event)
      self._append(event)
      return client, result

    def _credential_failure_for(exc: Exception) -> ProviderCredentialFailure | None:
      """The credential failure `exc` names, including a typed source error.

      A typed `AnthropicSourceError` (a retired/removed/superseded bound
      generation) is a credential failure exactly like a 401: it goes through
      the same rotation path. Everything else is the provider's own
      classification.
      """
      if isinstance(exc, AnthropicSourceError):
        return ProviderCredentialFailure(
          provider=str(getattr(self._provider, "name", "unknown") or "unknown"),
          kind="auth",
          error_code=getattr(exc, "code", None),
          message=str(exc),
        )
      try:
        return self._provider.classify_credential_failure(exc)
      except Exception as classify_exc:
        logger.warning(
          "[%s] credential failure classification failed (non-fatal): %s",
          self._sid,
          classify_exc,
        )
        return None

    def _provider_failure_terminal(
      exc: Exception,
      credential_failure: ProviderCredentialFailure | None,
      *,
      retryable: bool,
    ) -> str | None:
      """The terminal a person reads when a provider failure ends the turn.

      None for an error that is not the provider's, which keeps its own text,
      and for a usage limit or a denied credential, which end through the
      ``model_fallback`` notice in that notice's words. The provider's text
      stays in the log line beside this.
      """
      if credential_failure is not None and credential_failure.kind != "transport":
        return None
      declared = getattr(exc, "transient", None)
      if not (
        retryable
        or credential_failure is not None
        or isinstance(declared, bool)
        or provider_error_status(exc) is not None
      ):
        return None
      return provider_failure_error(
        exc,
        model_label=str(_model_ref(self._capability_execution)["label"]),
        transient=retryable or declared is True or credential_failure is not None,
        attempts=attempt + 1,
        # The session's context builder replays its durable log into the next
        # request; without one a later message starts from what its caller sends.
        work_retained=(
          getattr(self, "_role", None) == "writer"
          and getattr(self, "_context_builder", None) is not None
        ),
      )

    async def _rotate_credential(
      credential_failure: ProviderCredentialFailure,
      attempt: int,
      attempt_start_mono: float,
    ) -> bool:
      """Swap in the provider's next eligible generation; True when it rotated.

      The provider parks the rejected member and the resolver names the
      sibling in a new bind (CRED-ROTATION-REBIND); a generation's first
      attempt does not spend the transient-retry budget, revisiting one does.
      A frozen generation bind never reaches here: it fails typed at
      materialization, before the turn.
      """
      nonlocal transient_retries, client, model_info, max_tokens
      nonlocal requested_effort, effort_resolution, _effective_stall_timeout, prepare_credential, _thinking_without_progress_timeout
      primary = self._capability_execution
      try:
        rotated_config = await asyncio.to_thread(self._provider.next_credential, config, credential_failure)
        refreshed = await asyncio.to_thread(
          self._apply_refreshed_auth_config, config, rotated_config, failure=credential_failure,
        )
      except UserKeysExhausted as exhausted:
        if primary.resolver is None:
          raise
        execution = await asyncio.to_thread(primary.resolver.rebind_user_key_failover, primary.bind, exhausted)
        await self._close_client(client, timeout=2.0)
        client = None
        self._install_capability_execution(config, execution)
        refreshed = True
      if not refreshed:
        return False
      if self._capability_execution.bind.model_key != primary.bind.model_key:
        if client is not None:
          await primary.provider.close_client(client, timeout=2.0)
          client = None
        model_info = self._provider.get_model_info(self._capability_execution.bind.upstream_model)
        max_tokens = select_run_max_tokens(config, model_info=model_info).value
        requested_effort, effort_resolution, _effective_stall_timeout, _thinking_without_progress_timeout = _bound_request_facts()
        prepare_credential = True
      if self._capability_execution.answer_attribution:
        self._append({
          "type": "model_failover",
          "from": _model_ref(primary),
          "to": _model_ref(self._capability_execution),
          **self._capability_execution.answer_attribution,
        })
      credential_ref = self._capability_execution.bind.credential_ref
      new_credential = credential_ref not in tried_credential_refs
      tried_credential_refs.add(credential_ref)
      self._call_metric("gateway.credential_rotated", 1)
      self._append(
        {
          "type": "credential_refreshed",
          "provider": credential_failure.provider,
          "kind": credential_failure.kind,
          "status_code": credential_failure.status_code,
        }
      )
      await _emit_stream_retry(
        attempt,
        attempt_start_mono,
        f"credential rotated after provider {credential_failure.kind} failure",
        new_credential=new_credential,
      )
      if not new_credential:
        transient_retries += 1
      return True

    async def _rotate_after_source_error(
      source_exc: AnthropicSourceError, attempt: int, attempt_start_mono: float,
    ) -> bool:
      failure = _credential_failure_for(source_exc)
      if failure is None:
        return False
      return await _rotate_credential(failure, attempt, attempt_start_mono)

    while transient_retries <= stream_retry_max:
      attempt += 1
      if attempt > 0:
        _raise_if_disconnected()
        await self._close_client(client, timeout=2.0)
        try:
          if prepare_credential:
            prepare_credential = False
            await self._prepare_credential(config)
          client = self._provider.create_client(config)
        except AnthropicSourceError as source_exc:
          # The bind's exact generation was retired at its owner between
          # attempts: rotate through the same credential path a 401/429 takes,
          # rather than letting the typed error escape the retry loop.
          if await _rotate_after_source_error(source_exc, attempt, attempt_start_mono):
            continue
          raise
        self._set_client(client)
        logger.warning(
          "[%s] Stream retry %d on turn %d after %s",
          self._sid,
          attempt,
          turn_count,
          _runner_attr(self, "_format_exc", _format_exc)(stream_error) if stream_error is not None else "unknown error",
        )
        _raise_if_disconnected()
        delay = next_retry_delay
        await asyncio_module.sleep(delay)

      last_progress_at = attempt_start_mono = time_module.monotonic()
      progress_events = 0
      thinking_progress = ThinkingOnlyProgress()
      commercial_producer = getattr(self, "_commercial_usage_producer", None)
      commercial_guard = getattr(commercial_producer, "assert_work_allowed", None)
      if callable(commercial_guard):
        commercial_guard(self._billing_mode)
      meter = _attempt_meter()
      try:
        meter.enforce()
      except SpendBudgetBlocked as blocked:
        # Not a provider failure: no retry, credential rotation or fallback
        # sees it. The turn ends with the breached ceiling named.
        logger.error("[%s] Turn %d refused before the provider call: %s", self._sid, turn_count, blocked)
        return await self._finish_failed_stream_turn(client, str(blocked))
      _raise_if_stopped()
      params, advertised_tool_names, sent_messages, tail_base = _make_params()
      await _record_request_messages(params, sent_messages, tail_base, attempt)
      _raise_if_stopped()
      result = _runner_attr(self, "StreamTurnResult", StreamTurnResult)()
      result.advertised_tool_names = advertised_tool_names
      for diagnostic_key in PROVIDER_DIAGNOSTIC_KEYS:
        usage_totals.pop(diagnostic_key, None)
      usage_before_attempt = usage_snapshot(usage_totals)
      guard_reason = None
      stream_task = asyncio_module.create_task(_consume_metered(params, result, meter))
      guard_task = asyncio_module.create_task(_stream_guard(stream_task, turn_t0_mono))
      try:
        done, pending = await asyncio_module.wait({stream_task, guard_task}, return_when=first_completed)
        for task in pending:
          task.cancel()
        if pending:
          _, stuck = await asyncio_module.wait(pending, timeout=5.0)
          if stuck:
            logger.warning("[%s] Turn %d: cancelled task stuck, force-closing client", self._sid, turn_count)
            await self._close_client(client, timeout=2.0)
            await asyncio_module.wait(stuck, timeout=2.0)
        if stream_task in done and not stream_task.cancelled():
          exc = stream_task.exception()
          if exc is not None:
            raise exc
      except cancelled_error_type as primary_cancel:
        guard_task.cancel()
        stream_task.cancel()
        primary_error = primary_cancel

        def _record_cancellation_cleanup_failure(
          phase: str,
          cleanup_exc: BaseException,
        ) -> None:
          cleanup_detail = attach_cleanup_failure(
            primary_error,
            cleanup_exc,
          )
          try:
            self._append({
              "type": "run_error",
              "phase": phase,
              "error_type": type(cleanup_exc).__name__,
              "error": cleanup_detail,
              "message": cleanup_detail,
            })
          except Exception:
            pass

        partial_usage_state = _runner_attr(self, "_usage_delta_state", _usage_delta_state)(usage_before_attempt, usage_totals)
        partial_usage = partial_usage_state.usage
        usage_totals.clear()
        usage_totals.update(usage_before_attempt)
        if partial_usage_state.has_tokens:
          try:
            await self._call_on_usage(
              self._build_usage_event(model=config["model"], usage_totals=partial_usage),
              usage_state="canceled",
            )
          except BaseException as cleanup_exc:
            _record_cancellation_cleanup_failure(
              "stream_cancellation_usage",
              cleanup_exc,
            )
        try:
          await self.force_close()
        except BaseException as cleanup_exc:
          _record_cancellation_cleanup_failure(
            "stream_cancellation_cleanup",
            cleanup_exc,
          )
        raise
      except Exception as exc:
        stream_error = exc
        partial_usage_state = _runner_attr(self, "_usage_delta_state", _usage_delta_state)(usage_before_attempt, usage_totals)
        partial_usage = partial_usage_state.usage
        # apply_thinking_event reconciles streamed deltas and final blocks;
        # the usage delta isolates this attempt from earlier turns.
        attempt_reasoning_chars = int(partial_usage.get("thinking_chars", 0))
        usage_totals.clear()
        usage_totals.update(usage_before_attempt)

        action, guard_error, guard_kind = self._classify_guard_outcome(
          guard_reason,
          transient_retries,
          stream_retry_max,
        )
        if action != "not_guard":
          if not self._disconnected and result.full_text:
            return await _preserve_partial(guard_error)
          guard_message = guard_reason[1] if guard_reason else ""
          if action == "retry":
            stream_error = RuntimeError(guard_error)
            if partial_usage_state.has_tokens:
              await self._call_on_usage(
                self._build_usage_event(model=config["model"], usage_totals=partial_usage),
                usage_state="canceled" if self._disconnected else "failed_billable",
              )
            _raise_if_disconnected(stream_error)
            logger.warning(
              "[%s] Stream watchdog stall on turn %d after %.1fs (attempt %d, transient retries %d/%d), retrying: %s",
              self._sid,
              turn_count,
              time_module.time() - turn_t0,
              attempt + 1,
              transient_retries,
              stream_retry_max,
              guard_message,
            )
            await _emit_stream_retry(attempt, attempt_start_mono, guard_error)
            transient_retries += 1
            continue
          logger.error(
            "[%s] Stream watchdog on turn %d after %.1fs (%s): %s | %s",
            self._sid,
            turn_count,
            time_module.time() - turn_t0,
            guard_kind,
            guard_message,
            _runner_attr(self, "_format_exc", _format_exc)(exc),
          )
          if partial_usage_state.has_tokens:
            await self._call_on_usage(
              self._build_usage_event(model=config["model"], usage_totals=partial_usage),
              usage_state="failed_billable",
            )
          return await self._finish_failed_stream_turn(client, guard_error)

        credential_failure = _credential_failure_for(exc)
        classified_failure = (exc, credential_failure)
        if credential_failure is not None and (
          credential_failure.kind != "transport"
          or (not self._disconnected and transient_retries < stream_retry_max)
        ):
          if not self._disconnected and result.full_text:
            formatted_exc = _runner_attr(self, "_format_exc", _format_exc)(exc)
            return await _preserve_partial(error_with_provider_projection(formatted_exc, exc))
          # The provider owns interchangeable credentials. A generation's first
          # attempt does not spend the transient-error retry budget; revisiting
          # a generation (including an unchanged bind) does. A typed
          # AnthropicSourceError (a retired bound generation) rotates here too,
          # via the resolver, exactly like a 401.
          usage_totals.clear()
          usage_totals.update(usage_before_attempt)
          rotation_usage = (
            self._build_usage_event(model=config["model"], usage_totals=partial_usage)
            if partial_usage_state.has_tokens else None
          )
          if await _rotate_credential(credential_failure, attempt, attempt_start_mono):
            if rotation_usage is not None:
              await self._call_on_usage(
                rotation_usage,
                usage_state="failed_billable",
              )
            continue
          # No sibling account serves this model: a spent limit, or a denied
          # or uncredited pool. The remaining attempts move to the next chain
          # entry. The failed attempt's partial usage bills the model that
          # served it.
          _exhausted_pool_reason: dict[str, Literal["usage_limit", "credential_denied", "provider_outage"]] = {
            "rate_limit": "usage_limit",
            "auth": "credential_denied",
            "billing": "credential_denied",
          }
          hop_reason = _exhausted_pool_reason.get(credential_failure.kind)
          if hop_reason is not None:
            primary_usage = (
              self._build_usage_event(model=config["model"], usage_totals=partial_usage)
              if partial_usage_state.has_tokens
              else None
            )
            if await _hop_model_fallback(hop_reason, credential_failure.reset_at):
              stream_error = RuntimeError(f"model fallback after provider {credential_failure.kind} failure")
              await _emit_stream_retry(
                attempt,
                attempt_start_mono,
                f"model fallback after provider {credential_failure.kind} failure",
                new_credential=True,
              )
              if primary_usage is not None:
                await self._call_on_usage(primary_usage, usage_state="failed_billable")
              # A hop consumes one attempt of the budget but always gets its own.
              transient_retries = min(transient_retries + 1, stream_retry_max)
              continue
            if getattr(self, "_request_boundary_stop_reason", None) == "commercial_budget_reached":
              if primary_usage is not None:
                await self._call_on_usage(primary_usage, usage_state="failed_billable")
              return client, result

        formatted_exc = _runner_attr(self, "_format_exc", _format_exc)(exc)
        logged_exc = _format_error_with_rejection_detail(formatted_exc, exc)
        event_error = error_with_provider_projection(formatted_exc, exc)
        if self._provider.is_context_length_error(exc):
          logger.error(
            "[%s] Stream error on turn %d after %.1fs (context length): %s",
            self._sid,
            turn_count,
            time_module.time() - turn_t0,
            formatted_exc,
          )
          if partial_usage_state.has_tokens:
            await self._call_on_usage(
              self._build_usage_event(model=config["model"], usage_totals=partial_usage),
              usage_state="failed_billable",
            )
          return StreamTurnFailure(
            error=exc,
            formatted_error=formatted_exc,
            is_context_length=True,
          )
        if not (self._provider.is_retryable_error(exc) or isinstance(exc, ToolInputError)):
          ref = _model_ref(self._capability_execution)
          expired_error = credential_expired_terminal_error(
            exc,
            model_key=str(ref["model_key"]),
            label=str(ref["label"]),
          )
          if expired_error is not None:
            logged_exc = expired_error
            event_error = expired_error
          else:
            event_error = _provider_failure_terminal(
              exc, credential_failure, retryable=False,
            ) or event_error
          logger.error(
            "[%s] Stream error on turn %d after %.1fs (non-retryable): %s",
            self._sid,
            turn_count,
            time_module.time() - turn_t0,
            logged_exc,
          )
          if partial_usage_state.has_tokens:
            await self._call_on_usage(
              self._build_usage_event(model=config["model"], usage_totals=partial_usage),
              usage_state="failed_billable",
            )
          return await self._finish_failed_stream_turn(client, event_error)

        if not self._disconnected and result.full_text:
          return await _preserve_partial(event_error)

        logger.warning(
          "[%s] Transient stream error on turn %d after %.1fs (attempt %d, transient retries %d/%d): %s",
          self._sid,
          turn_count,
          time_module.time() - turn_t0,
          attempt + 1,
          transient_retries,
          stream_retry_max,
          logged_exc,
        )
        if transient_retries < stream_retry_max:
          if partial_usage_state.has_tokens:
            await self._call_on_usage(
              self._build_usage_event(model=config["model"], usage_totals=partial_usage),
              usage_state="canceled" if self._disconnected else "failed_billable",
            )
          _raise_if_disconnected(exc)
          await _emit_stream_retry(attempt, attempt_start_mono, event_error)
          transient_retries += 1
          continue
        if (
          not self._disconnected
          and not isinstance(exc, ToolInputError)
          and (credential_failure is None or credential_failure.kind == "transport")
        ):
          # The provider is still failing after this request's retry budget:
          # the next chain entry gets the remaining attempt. A disconnected
          # client takes today's path below, which bills the partial usage.
          primary_usage = (
            self._build_usage_event(model=config["model"], usage_totals=partial_usage)
            if partial_usage_state.has_tokens
            else None
          )
          if await _hop_model_fallback("provider_outage", None):
            stream_error = exc
            await _emit_stream_retry(attempt, attempt_start_mono, event_error, new_credential=True)
            if primary_usage is not None:
              await self._call_on_usage(primary_usage, usage_state="failed_billable")
            continue
          if getattr(self, "_request_boundary_stop_reason", None) == "commercial_budget_reached":
            if primary_usage is not None:
              await self._call_on_usage(primary_usage, usage_state="failed_billable")
            return client, result
        if partial_usage_state.has_tokens:
          await self._call_on_usage(
            self._build_usage_event(model=config["model"], usage_totals=partial_usage),
            usage_state="failed_billable",
          )
        transient_retries += 1
      else:
        action, guard_error, guard_kind = self._classify_guard_outcome(
          guard_reason,
          transient_retries,
          stream_retry_max,
        )
        if action != "not_guard":
          guard_message = guard_reason[1] if guard_reason else ""
          partial_usage_state = _runner_attr(self, "_usage_delta_state", _usage_delta_state)(usage_before_attempt, usage_totals)
          partial_usage = partial_usage_state.usage
          attempt_reasoning_chars = int(partial_usage.get("thinking_chars", 0))
          usage_totals.clear()
          usage_totals.update(usage_before_attempt)
          if (
            guard_kind != ThinkingWithoutProgressError.code
            and not self._disconnected
            and (result.full_text or attempt_reasoning_chars)
          ):
            return await _preserve_partial(guard_error)
          if action == "retry":
            stream_error = RuntimeError(guard_error)
            if partial_usage_state.has_tokens:
              await self._call_on_usage(
                self._build_usage_event(model=config["model"], usage_totals=partial_usage),
                usage_state="canceled" if self._disconnected else "failed_billable",
              )
            _raise_if_disconnected(stream_error)
            logger.warning(
              "[%s] Stream watchdog stall on turn %d after %.1fs (attempt %d, transient retries %d/%d), retrying: %s",
              self._sid,
              turn_count,
              time_module.time() - turn_t0,
              attempt + 1,
              transient_retries,
              stream_retry_max,
              guard_message,
            )
            await _emit_stream_retry(attempt, attempt_start_mono, guard_error)
            transient_retries += 1
            continue
          if guard_kind == "stall" and not self._disconnected:
            # A provider that stays silent through the retry budget is failing
            # exactly like one that errors through it (design §R9 outage
            # trigger), so the last stall takes the exception branch's hop.
            primary_usage = (
              self._build_usage_event(model=config["model"], usage_totals=partial_usage)
              if partial_usage_state.has_tokens
              else None
            )
            if await _hop_model_fallback("provider_outage", None):
              stream_error = RuntimeError(guard_error)
              await _emit_stream_retry(attempt, attempt_start_mono, guard_error, new_credential=True)
              if primary_usage is not None:
                await self._call_on_usage(primary_usage, usage_state="failed_billable")
              continue
            if getattr(self, "_request_boundary_stop_reason", None) == "commercial_budget_reached":
              if primary_usage is not None:
                await self._call_on_usage(primary_usage, usage_state="failed_billable")
              return client, result
          if partial_usage_state.has_tokens:
            await self._call_on_usage(
              self._build_usage_event(model=config["model"], usage_totals=partial_usage),
              usage_state="failed_billable",
            )
          return await self._finish_failed_stream_turn(client, guard_error)
        usage_totals["capability_bind"] = self._capability_execution.bind.to_json()
        await _record_removed_tool_turn_text(_finalize_stream_result(result))
        return client, result

    if stream_error is not None:
      formatted_exc = _runner_attr(self, "_format_exc", _format_exc)(stream_error)
      logged_exc = _format_error_with_rejection_detail(formatted_exc, stream_error)
      event_error = error_with_provider_projection(formatted_exc, stream_error)
      if self._provider.is_context_length_error(stream_error):
        logger.error(
          "[%s] Stream failed on turn %d after %d retries (context length): %s",
          self._sid,
          turn_count,
          stream_retry_max,
          formatted_exc,
        )
        return StreamTurnFailure(
          error=stream_error,
          formatted_error=formatted_exc,
          is_context_length=True,
        )
      logger.error(
        "[%s] Stream failed on turn %d after %d retries: %s",
        self._sid,
        turn_count,
        stream_retry_max,
        logged_exc,
      )
      return await self._finish_failed_stream_turn(
        client,
        _provider_failure_terminal(
          stream_error,
          classified_failure[1]
          if classified_failure is not None and classified_failure[0] is stream_error
          else None,
          retryable=(
            self._provider.is_retryable_error(stream_error)
            or isinstance(stream_error, ToolInputError)
          ),
        ) or event_error,
      )
    return None
