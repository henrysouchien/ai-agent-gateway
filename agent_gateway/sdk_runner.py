from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Mapping, Sequence

from .approval_policy import (
  ApprovalDecision as PolicyApprovalDecision,
  ApprovalRequest as PolicyApprovalRequest,
  RunContext,
)
from . import admission as _admission
from .agent_session_log import AgentSessionLog
from .approval_enrichment import enrich_trade_approval_args
from .approval_route import (
  NO_APPROVAL_ROUTE,
  ApprovalRoute,
  route_policy,
  route_store,
)
from model_authority.capabilities import SESSION_DRIVER_CAPABILITY
from model_authority.spend_ledger import spend_context
from hank_model_transport.capability_execution import BoundCapabilityExecution
from .event_log import EventLog
from .context_capture import ContextCapture, build_context_manifest_event, canonical_manifest_digest
from hank_model_transport.multi_user.billing import BillingMode, SessionUsageSummary, UsageEvent, _UsageAggregator, normalize_identity
from .product_config import gateway_product_id
from hank_model_transport.providers.agent_sdk import (
  AgentSDKConfig,
  SDK_KNOWN_BUILTINS,
  admitted_sdk_builtin_tools,
  estimate_cost,
  _validate_sdk_version,
)
from hank_model_transport.providers.anthropic import _server_tool_unit_deltas
from .usage_resilience import CommercialUsageCircuitOpen
from hank_model_transport.spend_metering import ProviderCallMeter, ambient_spend_attrs
from .session import run_attribution_spend_attrs
from .transport_runtime import GATEWAY_SEND_PROMPT_RUNTIME
from .commercial_work_start import commercial_budget_stop_fields
from .runner import (
  ToolResultContext,
  _SKILL_RUN_ID_RESULT_KEY,
  _detect_user_id_param,
)
from .runner_introspection import detect_keyword_param as _detect_keyword_param
from .runner_background_lifecycle import _RunResearchFileActivityLease
from hank_model_transport.runtime_helpers import select_run_max_tokens
from .run_identity import RunIdentityCarrier
from .registry_scope import DeclaredRegistryScope, NoRegistryScope, RegistryScope
from .runner_session_events import ANALYST_CONTENT_UNSET, build_user_message_event
from .model_bound_wire import serialize_model_bound_result
from .selected_content import (
  SelectedContentBinding,
  serialize_selected_content_bindings,
)
from .session_recap import emit_recap_then_terminal
from .secret_boundary import (
  SecretBoundary,
  sanitization_failure_tool_input,
  sanitize_boundary_value,
  sanitize_tool_event,
)
from .skill_context import (
  clear_current_skill,
  current_skill,
  current_skill_admission,
)
from .workflow_evidence_provenance import (
  WORKFLOW_EVIDENCE_PROJECTION_RESULT_KEY as _WORKFLOW_EVIDENCE_PROJECTION_RESULT_KEY,
)
from .tool_dispatch_classification import (
  DispatchEntry,
  ToolResultSettlement,
  classify_semantic_tool_error,
  settle_catalogless_tool_result,
)
from .desk_save_wait import confirm_tool_save
from .tool_dispatch_declarations import canonical_dispatch_tool_name
from . import sdk_runner_approval as _sdk_runner_approval
from . import sdk_runner_context as _sdk_runner_context
from . import sdk_runner_helpers as _sdk_runner_helpers
from . import sdk_runner_stream as _sdk_runner_stream
from . import tool_dispatcher_approval_lifecycle as _approval_lifecycle_helpers


log = logging.getLogger("agent_gateway.sdk_runner")

OnToolResult = Callable[[ToolResultContext], Awaitable[List[Dict[str, Any]] | None]]
OnUsage = Callable[[UsageEvent], Awaitable[None] | None]
OnSessionSummary = Callable[[SessionUsageSummary], Awaitable[None] | None]
OnToolTiming = Callable[..., None]
RegisteredMcpToolResultSettlement = Callable[
  [
    str,
    Mapping[str, object],
    object,
    Mapping[str, object] | None,
    Mapping[str, object] | None,
  ],
  ToolResultSettlement,
]
RegisteredMcpToolInputRedactor = Callable[
  [str, Mapping[str, object]],
  dict[str, object],
]
RegisteredMcpSdkToolCallPreparer = Callable[
  [str, Mapping[str, object], object | None],
  Any,
]


_PATCH_OP_RAW_INPUT_TOOLS = _sdk_runner_helpers.PATCH_OP_RAW_INPUT_TOOLS
_TRUSTED_SDK_LOAD_TOOLS_ID = "mcp__gateway-tools__load_tools"
_TRUSTED_SDK_INVOKE_SKILL_ID = "invoke_skill"
_as_dict = _sdk_runner_helpers.as_dict
_as_plain_dict = _sdk_runner_helpers.as_plain_dict
_catalogless_tool_name = _sdk_runner_helpers.catalogless_tool_name
_extract_text = _sdk_runner_helpers.extract_text
_get_attr = _sdk_runner_helpers.get_attr
_join_system_prompt = _sdk_runner_helpers.join_system_prompt
_parse_result_payload = _sdk_runner_helpers.parse_result_payload
_server_for_tool = _sdk_runner_helpers.server_for_tool
_should_escrow_raw_tool_input = _sdk_runner_helpers.should_escrow_raw_tool_input
_summarize_error_payload = _sdk_runner_helpers.summarize_error_payload


def _agent_sdk_credential_env(
  capability_execution: BoundCapabilityExecution,
) -> dict[str, str]:
  auth_config = capability_execution.auth_config
  auth_mode = str(auth_config.get("auth_mode") or "").strip().lower()
  if auth_mode not in {"api", "oauth"}:
    raise RuntimeError(
      "AgentSDKRunner capability execution requires explicit api or oauth auth_mode"
    )
  api_key = str(auth_config.get("api_key") or "").strip()
  auth_token = str(auth_config.get("auth_token") or "").strip()
  if auth_mode == "api" and not api_key:
    raise RuntimeError(
      "AgentSDKRunner API capability execution requires api_key"
    )
  if auth_mode == "oauth" and not auth_token:
    raise RuntimeError(
      "AgentSDKRunner OAuth capability execution requires auth_token"
    )
  # The credential and its address travel together: in a placed runtime the bound credential is
  # an edge handle valid only at the edge's egress URL (`api/runtime_egress.py` custody), so the
  # child must send it there and nowhere else. Absent, the SDK's own default (the provider) applies.
  base_url = str(auth_config.get("base_url") or auth_config.get("baseURL") or "").strip()
  return {
    "ANTHROPIC_API_KEY": "" if auth_mode == "oauth" else api_key,
    "ANTHROPIC_AUTH_TOKEN": auth_token if auth_mode == "oauth" else "",
    # ClaudeAgentOptions.env is merged with the parent process environment.
    # Explicitly clear alternate credential and routing selectors so the
    # child cannot escape the immutable session.driver credential/route.
    "CLAUDE_CODE_OAUTH_TOKEN": "",
    "CLAUDE_CODE_USE_BEDROCK": "",
    "CLAUDE_CODE_USE_VERTEX": "",
    "CLAUDE_CODE_USE_FOUNDRY": "",
    "ANTHROPIC_BASE_URL": base_url,
  }


class _PromptMessages:
  def __init__(self, text: str) -> None:
    self.text = text

  def __contains__(self, needle: object) -> bool:
    return isinstance(needle, str) and needle in self.text

  def __str__(self) -> str:
    return self.text

  async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
    yield {
      "type": "user",
      "message": {
        "role": "user",
        "content": [{"type": "text", "text": self.text}],
      },
    }


class _SDKResultProxy:
  def __init__(
    self,
    message: Any,
    *,
    usage: dict[str, Any],
    num_turns: int,
    total_cost_usd: float | None,
  ) -> None:
    self._message = message
    self.usage = usage
    self.num_turns = num_turns
    self.total_cost_usd = total_cost_usd

  def __getattr__(self, name: str) -> Any:
    return getattr(self._message, name)


class _SDKSegmentQueryIterator:
  """One run-scoped iterator over one or more SDK query segments."""

  def __init__(
    self,
    *,
    runner: "AgentSDKRunner",
    sdk_module: Any,
    initial_prompt: str,
    options_kwargs: dict[str, Any],
  ) -> None:
    self._runner = runner
    self._sdk = sdk_module
    self._initial_prompt = initial_prompt
    self._options_kwargs = options_kwargs
    self._iterator: AsyncIterator[Any] | None = None
    self._client: Any | None = None
    self._start_task: asyncio.Task[AsyncIterator[Any]] | None = None
    self._transport_error: Exception | None = None
    self._closed = False
    self._prior_usage = {
      "input_tokens": 0,
      "output_tokens": 0,
      "cache_read_input_tokens": 0,
      "cache_creation_input_tokens": 0,
      "provider_unit_deltas": {},
    }
    self._prior_turns = 0
    self._prior_cost_usd = 0.0
    self._segment_usage = {
      "input_tokens": 0,
      "output_tokens": 0,
      "cache_read_input_tokens": 0,
      "cache_creation_input_tokens": 0,
      "provider_unit_deltas": {},
    }
    self._segment_turns = 0
    self._current_call_usage: dict[str, Any] | None = None
    self._resume_session_id: str | None = None
    self._accounting_projected = False
    self._last_rebuild_context: str | None = None
    self._rebuild_transcript_cursor = len(runner._sdk_rebuild_transcript)

  def __aiter__(self) -> "_SDKSegmentQueryIterator":
    return self

  @staticmethod
  def _merge_usage(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key in (
      "input_tokens",
      "output_tokens",
      "cache_read_input_tokens",
      "cache_creation_input_tokens",
    ):
      target[key] = int(target.get(key) or 0) + int(source.get(key) or 0)
    target_units = dict(target.get("provider_unit_deltas") or {})
    source_units = dict(source.get("provider_unit_deltas") or {})
    if not source_units:
      source_units = _server_tool_unit_deltas(source)
    for unit_name, count in source_units.items():
      target_units[str(unit_name)] = int(target_units.get(str(unit_name)) or 0) + int(count or 0)
    target["provider_unit_deltas"] = target_units

  def observed_usage(self) -> dict[str, Any]:
    """Usage observed so far: closed segments, this segment's calls and the call in flight."""
    observed = dict(self._prior_usage)
    self._merge_usage(observed, self._segment_usage)
    if self._current_call_usage is not None:
      self._merge_usage(observed, self._current_call_usage)
    return observed

  @staticmethod
  def _with_raw_provider_units(usage: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(usage)
    units = dict(normalized.get("provider_unit_deltas") or {})
    raw_units: dict[str, int] = {}
    for unit_name, count in units.items():
      if unit_name == "web_search":
        raw_units["web_search_requests"] = int(count or 0)
      elif unit_name == "web_fetch":
        raw_units["web_fetch_requests"] = int(count or 0)
    if raw_units:
      normalized["server_tool_use"] = raw_units
    return normalized

  async def _project_interrupted_accounting(self) -> None:
    if self._accounting_projected:
      return
    self._accounting_projected = True
    self._runner._update_usage(
      self._with_raw_provider_units(self._prior_usage),
      total_cost_usd=self._prior_cost_usd,
      num_turns=self._prior_turns,
    )
    await self._runner._emit_usage_hook(
      usage_state="failed_billable",
      emit_commercial=not self._runner._commercial_usage_emitted,
    )

  def _observe_message(self, message: Any) -> None:
    session_id = str(_get_attr(message, "session_id") or "").strip()
    if not session_id and hasattr(message, "data"):
      session_id = str(
        _as_dict(_get_attr(message, "data")).get("session_id") or ""
      ).strip()
    if session_id:
      self._resume_session_id = session_id
      self._runner._sdk_resume_session_id = session_id
    if hasattr(message, "event"):
      raw_event = _as_dict(getattr(message, "event"))
      event_type = str(raw_event.get("type") or "")
      if event_type == "message_start":
        self._runner._capability_execution.revalidate()
        message_payload = _as_dict(raw_event.get("message"))
        usage = _as_dict(message_payload.get("usage"))
        self._segment_turns += 1
        self._current_call_usage = {
          "input_tokens": int(usage.get("input_tokens") or 0),
          "output_tokens": 0,
          "cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or 0),
          "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens") or 0),
          "provider_unit_deltas": _server_tool_unit_deltas(usage),
        }
      elif event_type == "message_delta":
        usage = _as_dict(raw_event.get("usage"))
        current = dict(self._current_call_usage or {})
        current["output_tokens"] = int(usage.get("output_tokens") or 0)
        current["provider_unit_deltas"] = (
          _server_tool_unit_deltas(usage)
          or dict(current.get("provider_unit_deltas") or {})
        )
        self._merge_usage(self._segment_usage, current)
        self._current_call_usage = None
      return
    if hasattr(message, "model") and hasattr(message, "content"):
      if self._segment_turns == 0:
        self._segment_turns = 1

  def _finalize_interrupted_segment(self, result_message: Any | None = None) -> None:
    if self._current_call_usage is not None:
      self._merge_usage(self._segment_usage, self._current_call_usage)
      self._current_call_usage = None
    segment_usage = self._segment_usage
    observed_turns = self._segment_turns or 1
    exact_cost: float | None = None
    if result_message is not None:
      result_usage = _as_dict(_get_attr(result_message, "usage"))
      if result_usage:
        result_provider_units = dict(
          result_usage.get("provider_unit_deltas") or {}
        ) or _server_tool_unit_deltas(result_usage)
        segment_usage = {
          "input_tokens": int(result_usage.get("input_tokens") or 0),
          "output_tokens": int(result_usage.get("output_tokens") or 0),
          "cache_read_input_tokens": int(
            result_usage.get("cache_read_input_tokens") or 0
          ),
          "cache_creation_input_tokens": int(
            result_usage.get("cache_creation_input_tokens") or 0
          ),
          "provider_unit_deltas": result_provider_units,
        }
      observed_turns = int(_get_attr(result_message, "num_turns") or 0) or observed_turns
      raw_cost = _get_attr(result_message, "total_cost_usd")
      if isinstance(raw_cost, (int, float)):
        exact_cost = float(raw_cost)
    self._merge_usage(self._prior_usage, segment_usage)
    self._prior_turns += observed_turns
    if exact_cost is None:
      segment_cost = estimate_cost(
        self._runner._effective_model,
        int(segment_usage.get("input_tokens") or 0),
        int(segment_usage.get("output_tokens") or 0),
        cache_read_tokens=int(segment_usage.get("cache_read_input_tokens") or 0),
        cache_creation_tokens=int(
          segment_usage.get("cache_creation_input_tokens") or 0
        ),
      )
      exact_cost = float(segment_cost.total or 0.0)
    self._prior_cost_usd += exact_cost
    self._segment_usage = {
      "input_tokens": 0,
      "output_tokens": 0,
      "cache_read_input_tokens": 0,
      "cache_creation_input_tokens": 0,
      "provider_unit_deltas": {},
    }
    self._segment_turns = 0

  async def _close_current(self) -> None:
    client = self._client
    start_task = self._start_task
    self._client = None
    self._start_task = None
    self._iterator = None
    await self._runner._close_sdk_client(client, start_task=start_task)

  def _provider_tool_surface_changed(self) -> bool:
    advertised = set(self._options_kwargs.get("disallowed_tools") or [])
    return advertised != set(self._runner._effective_disallowed_tools())

  def _rebuild_required(self) -> bool:
    return (
      bool(self._runner._pending_sdk_load)
      or self._provider_tool_surface_changed()
    )

  async def _rebuild(self, result_message: Any | None = None) -> None:
    self._finalize_interrupted_segment(result_message)
    pending_load = bool(self._runner._pending_sdk_load)
    surface_changed = self._provider_tool_surface_changed()
    try:
      self._runner._capability_execution.revalidate()
      if not self._resume_session_id:
        self._resume_session_id = self._runner._sdk_resume_session_id
      if not self._resume_session_id:
        raise RuntimeError(
          "sdk_tool_rebuild_transcript_unavailable: SDK session identity was not observed"
        )
      if pending_load:
        pending_error = self._runner._pending_sdk_load_error(
          self._runner._pending_sdk_load
        )
        if pending_error is not None:
          raise RuntimeError(
            f"{pending_error['code']}: {pending_error['message']}"
          )
        changed, error = self._runner._apply_pending_sdk_load()
        if error is not None or not changed:
          raise RuntimeError(error or "sdk_tool_rebuild_failed")
      elif not surface_changed:
        raise RuntimeError(
          "sdk_tool_rebuild_failed: provider options did not change"
        )
    except Exception:
      self._runner._discard_pending_sdk_load()
      await self._project_interrupted_accounting()
      raise
    await self._close_current()
    self._options_kwargs["mcp_servers"] = dict(self._runner._mcp_server_configs)
    self._options_kwargs["disallowed_tools"] = sorted(
      self._runner._effective_disallowed_tools()
    )
    self._options_kwargs["resume"] = self._resume_session_id
    self._options_kwargs["continue_conversation"] = False
    new_context = self._runner._sdk_rebuild_transcript[
      self._rebuild_transcript_cursor:
    ]
    self._last_rebuild_context = "\n".join(new_context) or None
    self._rebuild_transcript_cursor = len(self._runner._sdk_rebuild_transcript)

  def _continuation_prompt(self) -> str:
    prompt = (
      "The SDK query was rebuilt after the available tool set changed. "
      "Continue the resumed run without repeating completed work."
    )
    if self._last_rebuild_context:
      prompt += f" The triggering tool result was:\n\n{self._last_rebuild_context}"
    return prompt

  async def _start_segment(self) -> AsyncIterator[Any]:
    if self._closed:
      raise asyncio.CancelledError
    prompt_text = (
      self._initial_prompt
      if self._iterator is None and self._prior_turns == 0
      else self._continuation_prompt()
    )
    options = getattr(self._sdk, "ClaudeAgentOptions")(**self._options_kwargs)
    client = getattr(self._sdk, "ClaudeSDKClient")(options=options)
    self._client = client
    await client.connect()
    if self._closed:
      raise asyncio.CancelledError
    await client.query(prompt=_PromptMessages(prompt_text))
    if self._closed:
      raise asyncio.CancelledError
    iterator = client.receive_response()
    self._iterator = iterator
    return iterator

  def _aggregate_result(self, message: Any) -> Any:
    result_usage = _as_dict(_get_attr(message, "usage"))
    aggregate = dict(self._prior_usage)
    self._merge_usage(aggregate, result_usage)
    aggregate = self._with_raw_provider_units(aggregate)
    result_turns = int(_get_attr(message, "num_turns") or 0)
    result_cost = _get_attr(message, "total_cost_usd")
    total_cost = self._prior_cost_usd + float(result_cost or 0.0)
    return _SDKResultProxy(
      message,
      usage=aggregate,
      num_turns=self._prior_turns + result_turns,
      total_cost_usd=total_cost if result_cost is not None or self._prior_cost_usd else None,
    )

  async def __anext__(self) -> Any:
    while True:
      if self._closed:
        raise StopAsyncIteration
      if self._rebuild_required() and self._iterator is None:
        await self._rebuild()
      if self._closed:
        raise StopAsyncIteration
      iterator = self._iterator
      self._runner._capability_execution.revalidate()
      if iterator is None and commercial_budget_stop_fields(
        self._runner._commercial_usage_producer
      ) is not None:
        self._closed = True
        self._runner._commercial_budget_halted = True
        raise StopAsyncIteration
      if iterator is None:
        start_task = asyncio.create_task(self._start_segment())
        self._start_task = start_task
        try:
          iterator = await start_task
        finally:
          if self._start_task is start_task:
            self._start_task = None
      if self._closed:
        raise StopAsyncIteration
      try:
        message = await iterator.__anext__()
      except StopAsyncIteration:
        if self._rebuild_required():
          await self._rebuild()
          continue
        raise
      except Exception as exc:
        self._transport_error = exc
        raise
      self._observe_message(message)
      if self._rebuild_required():
        if hasattr(message, "duration_ms") and hasattr(message, "num_turns"):
          await self._rebuild(message)
          continue
        return message
      if hasattr(message, "duration_ms") and hasattr(message, "num_turns"):
        return self._aggregate_result(message)
      return message

  async def aclose(self) -> None:
    self._closed = True
    try:
      self._runner._discard_pending_sdk_load()
    finally:
      await self._close_current()


class AgentSDKRunner(_sdk_runner_stream._SDKRunnerStreamMixin):
  """Run a conversation through the Anthropic agent SDK.

  This is an alternative to `AgentRunner` when you want to delegate tool-loop
  execution to the pinned SDK while keeping the same gateway HTTP surface.
  """

  def __init__(
    self,
    event_log: EventLog,
    session_id: str,
    *,
    sdk_config: AgentSDKConfig,
    capability_execution: BoundCapabilityExecution,
    system_prompt: str,
    disallowed_tools: list[str] | None = None,
    mcp_server_configs: dict | None = None,
    allowed_tools: list[str] | None = None,
    on_usage: Callable[..., Any] | None = None,
    on_session_summary: Callable[..., Any] | None = None,
    on_late_usage_event: Callable[..., Any] | None = None,
    on_tool_result: Callable[..., Any] | None = None,
    on_tool_timing: Callable[..., Any] | None = None,
    provider_id_for_tool: Callable[[str], str | None] | None = None,
    get_tool_definitions: Callable[[], list[dict[str, Any]]] | None = None,
    get_tool_section_headers: Callable[[], dict[str, dict[str, str]]] | None = None,
    registered_mcp_descriptor_for_sdk_tool: Callable[[str], Any] | None = None,
    prepare_registered_mcp_tool_call_for_sdk_tool: (
      RegisteredMcpSdkToolCallPreparer | None
    ) = None,
    redact_registered_mcp_tool_input_for_sdk_tool: (
      RegisteredMcpToolInputRedactor | None
    ) = None,
    settle_registered_mcp_tool_result_for_sdk_tool: (
      RegisteredMcpToolResultSettlement | None
    ) = None,
    _parent_aggregator: _UsageAggregator | None = None,
    session: Any | None = None,
    approval_route: ApprovalRoute = NO_APPROVAL_ROUTE,
    run_context: RunContext | None = None,
    skill_run_id: str | None = None,
    workspace_dir: str | None = None,
    batch_id: int | str | None = None,
    started_at: float | None = None,
    emit_session_recap: bool = True,
    context_surfaces: list[dict[str, Any]] | Callable[[], list[dict[str, Any]]] | None = None,
    context_capture: ContextCapture | None = None,
    commercial_usage_producer: Any | None = None,
    agent_session_log: AgentSessionLog | None = None,
  ) -> None:
    if not isinstance(capability_execution, BoundCapabilityExecution):
      raise TypeError(
        "AgentSDKRunner requires a validated BoundCapabilityExecution"
      )
    capability_execution.validate()
    capability_bind = capability_execution.bind
    if capability_bind.capability_id != SESSION_DRIVER_CAPABILITY:
      raise RuntimeError(
        "AgentSDKRunner requires a session.driver capability execution"
      )
    if capability_bind.adapter != "anthropic.agent_sdk":
      raise RuntimeError(
        "AgentSDKRunner requires the anthropic.agent_sdk adapter"
      )
    if capability_bind.provider != "anthropic":
      raise RuntimeError(
        "AgentSDKRunner requires an Anthropic capability execution"
      )

    self._log = event_log
    self._session_id = session_id or "no-session"
    self._sid = self._session_id[:12]
    self._session_started_at = float(started_at if started_at is not None else time.time())
    self._emit_session_recap = bool(emit_session_recap)
    self._sdk_config = sdk_config
    self._capability_execution = capability_execution
    self._secret_boundary = SecretBoundary.from_capability_execution(
      capability_execution
    )
    self._credential_env = _agent_sdk_credential_env(
      capability_execution
    )
    # Always set: ClaudeAgentOptions.env merges with the parent environment, so
    # an unset value would inherit the gateway's CLAUDE_CODE_MAX_OUTPUT_TOKENS.
    self._credential_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(
      select_run_max_tokens(
        dict(capability_execution.auth_config),
        model_info=capability_execution.provider.get_model_info(
          capability_bind.upstream_model
        ),
      ).value
    )
    self._system_prompt = system_prompt
    self._disallowed_tools = list(disallowed_tools or sdk_config.disallowed_tools)
    mcp_config_metadata = mcp_server_configs
    self._run_identity_carrier = RunIdentityCarrier.from_optional(skill_run_id)
    self._mcp_server_configs = dict(mcp_server_configs or {})
    self._deferred_mcp_server_configs = dict(
      getattr(
        mcp_config_metadata,
        "deferred_mcp_server_configs",
        getattr(sdk_config, "_deferred_mcp_server_configs", {}),
      ) or {}
    )
    self._deferred_mcp_tool_ids = set(
      getattr(
        mcp_config_metadata,
        "deferred_mcp_tool_ids",
        getattr(sdk_config, "_deferred_mcp_tool_ids", set()),
      ) or set()
    )
    self._deferred_mcp_server_patterns = set(
      getattr(
        mcp_config_metadata,
        "deferred_mcp_server_patterns",
        getattr(sdk_config, "_deferred_mcp_server_patterns", set()),
      ) or set()
    )
    self._sdk_load_transaction_manager = getattr(
      mcp_config_metadata,
      "load_transaction_manager",
      getattr(sdk_config, "_load_transaction_manager", None),
    )
    self._pending_sdk_load: dict[str, set[str]] | None = None
    self._pending_sdk_load_transaction_ids: list[str] = []
    self._pending_sdk_load_transcript: list[str] = []
    self._sdk_rebuild_transcript: list[str] = []
    self._sdk_resume_session_id: str | None = None
    self._allowed_tools = list(allowed_tools or [])
    self._on_usage = on_usage
    self._commercial_usage_producer = commercial_usage_producer
    self._commercial_budget_halted = False
    self._commercial_usage_emitted = False
    self._sdk_provider_call_usage: dict[str, Any] | None = None
    self._pending_sdk_usage_deltas: list[dict[str, Any]] = []
    self._sdk_provider_usage_emitted_totals: dict[str, Any] = {
      "input_tokens": 0,
      "output_tokens": 0,
      "cache_read_input_tokens": 0,
      "cache_creation_input_tokens": 0,
      "provider_unit_deltas": {},
    }
    self._on_session_summary = on_session_summary
    self._on_late_usage_event = on_late_usage_event
    self._on_tool_result = on_tool_result
    self._on_tool_timing = on_tool_timing
    self._provider_id_for_tool = provider_id_for_tool
    self._get_tool_definitions = get_tool_definitions
    self._get_tool_section_headers = get_tool_section_headers
    registered_sdk_mcp_owners = (
      registered_mcp_descriptor_for_sdk_tool,
      prepare_registered_mcp_tool_call_for_sdk_tool,
      redact_registered_mcp_tool_input_for_sdk_tool,
      settle_registered_mcp_tool_result_for_sdk_tool,
    )
    if any(owner is not None for owner in registered_sdk_mcp_owners) and not all(
      owner is not None for owner in registered_sdk_mcp_owners
    ):
      raise ValueError(
        "registered SDK MCP descriptor, preparation, redaction, and settlement "
        "owners must be provided together"
      )
    self._registered_mcp_descriptor_for_sdk_tool = (
      registered_mcp_descriptor_for_sdk_tool
    )
    self._prepare_registered_mcp_tool_call_for_sdk_tool = (
      prepare_registered_mcp_tool_call_for_sdk_tool
    )
    self._redact_registered_mcp_tool_input_for_sdk_tool = (
      redact_registered_mcp_tool_input_for_sdk_tool
    )
    self._settle_registered_mcp_tool_result_for_sdk_tool = (
      settle_registered_mcp_tool_result_for_sdk_tool
    )
    self._catalogless_mcp_tool_ids = frozenset(
      getattr(mcp_config_metadata, "catalogless_mcp_tool_ids", ())
    )
    self._resolve_sdk_approval_identity = (
      _sdk_runner_approval.resolve_catalogless_approval_identity
    )
    if registered_mcp_descriptor_for_sdk_tool is None:
      self._sdk_policy_owner_mismatch = (
        _sdk_runner_helpers.catalogless_policy_owner_mismatch
      )
      self._redact_sdk_tool_input_for_event = (
        _sdk_runner_helpers.redact_tool_input_for_event
      )
      self._redact_for_approval_request = (
        _sdk_runner_approval.redact_for_approval_request
      )
    else:
      self._sdk_policy_owner_mismatch = (
        lambda tool_name: _sdk_runner_approval.registered_policy_owner_mismatch(
          self,
          tool_name,
        )
      )
    self._on_tool_timing_accepts_user_id = _detect_user_id_param(on_tool_timing)
    self._on_tool_timing_accepts_context_surfaces = _detect_keyword_param(on_tool_timing, "context_surfaces")
    self._on_tool_timing_accepts_tool_call_id = _detect_keyword_param(on_tool_timing, "tool_call_id")
    self._on_tool_timing_accepts_request_id = _detect_keyword_param(on_tool_timing, "request_id")
    self._context_surfaces_provider = context_surfaces if callable(context_surfaces) else None
    self._context_surfaces_static = self._normalize_context_surfaces(None if callable(context_surfaces) else context_surfaces)
    self._context_capture = context_capture
    self._last_context_manifest_digest: str | None = None
    self._context_manifest_invocation = 0
    self._pending_tool_calls: Dict[str, _sdk_runner_stream.ToolCallInfo] = {}
    self._active_tool_use: _sdk_runner_stream._ActiveToolUse | None = None
    self._suppress_text_after_accepted_ui_blocks = False
    self._query_iter: Any = None
    self._permission_tasks: set[asyncio.Task[Any]] = set()
    self._query_close_task: asyncio.Task[None] | None = None
    self._usage: Dict[str, Any] = {
      "capability_bind": capability_bind.to_json(),
      "provider_reported_model": None,
      "input_tokens": 0,
      "output_tokens": 0,
      "reasoning_tokens_observed": 0,
      "cache_creation_input_tokens": 0,
      "cache_read_input_tokens": 0,
      "provider_reported_cost_usd": None,
      "provider_unit_deltas": {},
    }
    self._num_turns = 0
    self._stream_terminal_emitted = False
    self._effective_model = capability_bind.upstream_model
    self._request_id = str(sdk_config.request_id or uuid.uuid4())
    self._billing_mode: BillingMode
    (
      self._usage_user_id,
      self._rate_table_version,
      self._billing_mode,
      self._channel,
    ) = normalize_identity(
      sdk_config.user_id,
      sdk_config.rate_table_version,
      sdk_config.billing_mode,
      sdk_config.channel,
    )
    self._admitted_sdk_builtins: frozenset[str] = admitted_sdk_builtin_tools(self._channel)
    self._parent_aggregator = _parent_aggregator
    self._aggregator = _parent_aggregator or _UsageAggregator(
      user_id=self._usage_user_id,
      session_id=self._session_id,
      request_id=self._request_id,
      channel=self._channel,
      rate_table_version=self._rate_table_version,
      billing_mode=self._billing_mode,
    )
    self._summary_emitted = False
    self._session = session
    producer_context = getattr(session, "admitted_job_context", None)
    self._root_turn_admission: _admission.RootTurnAdmission | None = (
      _admission.current_root_turn(session)
      if getattr(producer_context, "children", None) is None
      else None
    )
    self._agent_session_log = agent_session_log
    self._selected_content_bindings: tuple[SelectedContentBinding, ...] = ()
    self._selected_content_bindings_bound = False
    self._analyst_content: Any = ANALYST_CONTENT_UNSET
    self._research_file_activity_lease: _RunResearchFileActivityLease | None = None
    self._selected_content_activity_lease: Any | None = None
    # One admitted route, read as a value; the handles below are its
    # projection and nothing infers authority from them.
    self._approval_route = approval_route
    self._approval_store = route_store(approval_route)
    self._approval_policy = route_policy(approval_route)
    self._run_context = run_context
    self._skill_run_id = skill_run_id
    self._workspace_dir = workspace_dir
    self._batch_id = str(batch_id).strip() if batch_id is not None and str(batch_id).strip() else None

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
    if self._analyst_content is not ANALYST_CONTENT_UNSET:
      raise RuntimeError("analyst content is already bound for this runner")
    if not isinstance(content, (str, list)):
      raise TypeError("analyst content must be text or a content block list")
    self._analyst_content = content

  def bind_research_file_activity_lease(self, lease: Any) -> None:
    if lease is None or not callable(getattr(lease, "release", None)):
      raise TypeError("runner activity lease is invalid")
    if self._research_file_activity_lease is not None:
      raise RuntimeError("runner activity lease is already bound")
    activity = _RunResearchFileActivityLease()
    activity.bind(
      lease,
      getattr(getattr(self._session, "active_turn", None), "research_file_id", None),
    )
    self._research_file_activity_lease = activity

  def ensure_research_file_activity(
    self, workspace_dir: Path, research_file_id: int
  ) -> bool:
    activity = self._research_file_activity_lease
    if activity is None:
      activity = _RunResearchFileActivityLease()
      self._research_file_activity_lease = activity
    return activity.ensure(workspace_dir, research_file_id)

  def bind_selected_content_activity_lease(self, lease: Any) -> None:
    self._bind_activity_lease("_selected_content_activity_lease", lease)

  def _bind_activity_lease(self, attribute: str, lease: Any) -> None:
    if lease is None or not callable(getattr(lease, "release", None)):
      raise TypeError("runner activity lease is invalid")
    if getattr(self, attribute, None) is not None:
      raise RuntimeError("runner activity lease is already bound")
    setattr(self, attribute, lease)

  def release_research_file_activity_lease_if_owned(self) -> None:
    self._release_activity_lease("_research_file_activity_lease")

  def release_selected_content_activity_lease_if_owned(self) -> None:
    self._release_activity_lease("_selected_content_activity_lease")

  def _release_activity_lease(self, attribute: str) -> None:
    lease = getattr(self, attribute, None)
    if lease is None:
      return
    setattr(self, attribute, None)
    lease.release()

  @staticmethod
  def _normalize_context_surfaces(surfaces: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return _sdk_runner_context.normalize_context_surfaces(surfaces)

  def _context_surface_records(self) -> list[dict[str, Any]]:
    return _sdk_runner_context.context_surface_records(self, logger=log)

  def _append(self, event: Dict[str, Any]) -> None:
    payload = sanitize_tool_event(
      event,
      sink="event_log",
      boundary=self._secret_boundary,
    )
    pid = gateway_product_id()
    if pid is not None:
      payload["product_id"] = pid
    if payload.get("type") in {"stream_complete", "error"}:
      emit_recap_then_terminal(
        self._log,
        payload,
        session_id=self._session_id,
        started_at=self._session_started_at,
        emit_recap=self._emit_session_recap,
      )
      return
    self._log.append(payload)

  async def _call_on_usage(
    self,
    usage_event: UsageEvent,
    *,
    usage_state: str = "succeeded",
    emit_commercial: bool = True,
  ) -> None:
    await _sdk_runner_context.call_on_usage(
      self,
      usage_event,
      logger=log,
      usage_state=usage_state,
      emit_commercial=emit_commercial,
    )

  async def _call_on_late_usage_event(self, usage_event: UsageEvent) -> None:
    await _sdk_runner_context.call_on_late_usage_event(self, usage_event, logger=log)

  async def _call_on_session_summary(self, summary: SessionUsageSummary) -> None:
    await _sdk_runner_context.call_on_session_summary(self, summary, logger=log)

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
  ) -> None:
    _sdk_runner_context.call_on_tool_timing(
      self,
      tool_name=tool_name,
      server=server,
      duration_ms=duration_ms,
      is_error=is_error,
      result_bytes=result_bytes,
      tool_call_id=tool_call_id,
      request_id=request_id,
      logger=log,
    )

  async def _call_on_tool_result(self, ctx: ToolResultContext) -> List[Dict[str, Any]]:
    return await _sdk_runner_context.call_on_tool_result(self, ctx, logger=log)

  def _build_prompt(self, messages: List[Dict[str, Any]]) -> str:
    return _sdk_runner_context.build_prompt(messages)

  def _make_result_entry(
    self,
    tool_call_id: str,
    result: Any | None,
    error: Dict[str, Any] | None,
    *,
    is_error: bool | None = None,
  ) -> Dict[str, Any]:
    return _sdk_runner_context.make_result_entry(
      tool_call_id,
      result,
      error,
      is_error=is_error,
    )

  def _format_additional_context(
    self,
    *,
    tool_name: str,
    result_entry: Dict[str, Any],
    extra_blocks: Sequence[Dict[str, Any]],
  ) -> str | None:
    return _sdk_runner_context.format_additional_context(
      tool_name=tool_name,
      result_entry=result_entry,
      extra_blocks=extra_blocks,
    )

  async def _run_tool_result_hooks(
    self,
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    redacted_tool_input: Dict[str, Any],
    result: Any | None,
    error: Dict[str, Any] | None,
    completion_event: Mapping[str, Any],
    registry_scope: DeclaredRegistryScope,
  ) -> tuple[str | None, Dict[str, Any]]:
    return await _sdk_runner_context.run_tool_result_hooks(
      self,
      tool_call_id=tool_call_id,
      tool_name=tool_name,
      tool_input=tool_input,
      redacted_tool_input=redacted_tool_input,
      result=result,
      error=error,
      completion_event=completion_event,
      registry_scope=registry_scope,
      logger=log,
    )

  def _settle_sdk_tool_result(
    self,
    tool_name: str,
    tool_input: Mapping[str, object],
    dispatch_entry: DispatchEntry,
    result: object,
    error: Mapping[str, object] | None,
    semantic_error: Mapping[str, object] | None,
  ) -> ToolResultSettlement:
    if (
      self._settle_registered_mcp_tool_result_for_sdk_tool is None
      or _sdk_runner_approval.is_catalogless_approval_route(self, tool_name)
    ):
      return settle_catalogless_tool_result(
        entry=dispatch_entry,
        result=result,
        error=error,
        semantic_error=semantic_error,
      )
    return self._settle_registered_mcp_tool_result_for_sdk_tool(
      tool_name,
      tool_input,
      result,
      error,
      semantic_error,
    )

  def _redact_sdk_tool_input_for_event(
    self,
    tool_name: str,
    tool_input: Dict[str, Any],
  ) -> Dict[str, Any]:
    if _sdk_runner_approval.is_catalogless_approval_route(self, tool_name):
      return _sdk_runner_helpers.redact_tool_input_for_event(
        tool_name,
        tool_input,
      )
    redactor = self._redact_registered_mcp_tool_input_for_sdk_tool
    assert redactor is not None
    try:
      return dict(redactor(tool_name, tool_input))
    except Exception as exc:
      log.error(
        "Registered SDK MCP event redaction failed | exception_type=%s",
        type(exc).__name__,
      )
      return sanitization_failure_tool_input()

  def _effective_disallowed_tools(self) -> set[str]:
    # The one owner of the run's excluded set: the `disallowed_tools` the SDK
    # is given (profile exclusions, the stage ceiling's deferred MCP tool ids,
    # and wildcard patterns, all enforced by the SDK itself). The callback
    # holds no second copy of the membership.
    return set(self._disallowed_tools)

  @staticmethod
  def _sdk_tool_entry_names(entries: Any) -> set[str]:
    if not isinstance(entries, (list, tuple, set, frozenset)):
      return set()
    names: set[str] = set()
    for entry in entries:
      if isinstance(entry, str):
        name = entry.strip()
      elif isinstance(entry, dict):
        name = str(entry.get("name") or "").strip()
      else:
        name = ""
      if name:
        names.add(name)
    return names

  def _capture_sdk_load_signal(self, result: dict[str, Any]) -> None:
    raw_servers = result.pop("_load_servers", None)
    raw_transaction_id = result.pop("_load_transaction_id", None)
    transaction_id = str(raw_transaction_id or "").strip()
    if not isinstance(raw_servers, list):
      if transaction_id and self._sdk_load_transaction_manager is not None:
        self._sdk_load_transaction_manager.discard(transaction_id)
      return
    servers = {
      str(server_name).strip()
      for server_name in raw_servers
      if str(server_name or "").strip()
    }
    if not servers:
      if transaction_id and self._sdk_load_transaction_manager is not None:
        self._sdk_load_transaction_manager.discard(transaction_id)
      return
    tools_by_server: dict[str, set[str]] = {server_name: set() for server_name in servers}
    raw_new_tools = result.get("new_tools")
    if isinstance(raw_new_tools, dict):
      for server_name, entries in raw_new_tools.items():
        normalized_server = str(server_name or "").strip()
        if normalized_server in tools_by_server:
          tools_by_server[normalized_server].update(
            self._sdk_tool_entry_names(entries)
          )
    loaded_tools = self._sdk_tool_entry_names(result.get("loaded_tools"))
    if loaded_tools:
      for server_name in servers:
        tools_by_server[server_name].update(loaded_tools)
    public_result = {
      key: value
      for key, value in result.items()
      if not str(key).startswith("_")
    }
    self._pending_sdk_load_transcript.append(
      "TOOL load_tools RESULT: "
      + json.dumps(public_result, sort_keys=True, default=str)
    )
    if transaction_id:
      self._pending_sdk_load_transaction_ids.append(transaction_id)
    if self._pending_sdk_load is None:
      self._pending_sdk_load = tools_by_server
      return
    for server_name, tool_names in tools_by_server.items():
      self._pending_sdk_load.setdefault(server_name, set()).update(tool_names)

  def _discard_pending_sdk_load(self) -> None:
    manager = self._sdk_load_transaction_manager
    if manager is not None:
      for transaction_id in self._pending_sdk_load_transaction_ids:
        manager.discard(transaction_id)
    self._pending_sdk_load = None
    self._pending_sdk_load_transaction_ids.clear()
    self._pending_sdk_load_transcript.clear()

  def _pending_sdk_load_error(
    self,
    pending: dict[str, set[str]] | None,
  ) -> dict[str, Any] | None:
    if not pending:
      return {
        "code": "sdk_tool_rebuild_exhausted",
        "message": "load_tools did not admit any deferred SDK tool.",
      }
    changes_admission = False
    for server_name, tool_names in pending.items():
      if server_name not in self._mcp_server_configs:
        if server_name not in self._deferred_mcp_server_configs:
          return {
            "code": "sdk_tool_rebuild_unavailable",
            "message": (
              "No deferred SDK configuration is available for MCP server "
              f"'{server_name}'."
            ),
          }
        if not tool_names:
          return {
            "code": "sdk_tool_rebuild_unavailable",
            "message": (
              "No advertised tool schema inventory is available for deferred "
              f"MCP server '{server_name}'."
            ),
          }
        changes_admission = True
      candidate_ids = {
        (
          tool_name
          if tool_name.startswith(f"mcp__{server_name}__")
          else f"mcp__{server_name}__{tool_name}"
        )
        for tool_name in tool_names
      }
      if candidate_ids & self._deferred_mcp_tool_ids:
        changes_admission = True
    if not changes_admission:
      return {
        "code": "sdk_tool_rebuild_exhausted",
        "message": "load_tools did not admit any deferred SDK tool.",
      }
    return None

  def _apply_pending_sdk_load(self) -> tuple[bool, str | None]:
    pending = self._pending_sdk_load
    pending_error = self._pending_sdk_load_error(pending)
    if pending_error is not None:
      self._discard_pending_sdk_load()
      return False, (
        f"{pending_error['code']}: {pending_error['message']}"
      )
    assert pending is not None

    manager = self._sdk_load_transaction_manager
    if self._pending_sdk_load_transaction_ids and manager is None:
      self._discard_pending_sdk_load()
      return False, (
        "sdk_load_transaction_unavailable: staged load state cannot be committed"
      )
    if manager is not None:
      unavailable = [
        transaction_id
        for transaction_id in self._pending_sdk_load_transaction_ids
        if not manager.contains(transaction_id)
      ]
      if unavailable:
        self._discard_pending_sdk_load()
        return False, (
          "sdk_load_transaction_unavailable: staged load state is no longer available"
        )

    new_configs: dict[str, Any] = {}
    admitted_ids: set[str] = set()
    admitted_by_server: dict[str, set[str]] = {}
    for server_name, tool_names in pending.items():
      if server_name not in self._mcp_server_configs:
        config = self._deferred_mcp_server_configs.get(server_name)
        assert config is not None
        new_configs[server_name] = config
      server_admitted_ids = {
        (
          tool_name
          if tool_name.startswith(f"mcp__{server_name}__")
          else f"mcp__{server_name}__{tool_name}"
        )
        for tool_name in tool_names
      }
      admitted_ids.update(server_admitted_ids)
      admitted_by_server[server_name] = server_admitted_ids

    removable_ids = admitted_ids & self._deferred_mcp_tool_ids
    server_patterns = {
      f"mcp__{server_name}__*"
      for server_name in new_configs
    } & self._deferred_mcp_server_patterns
    if manager is not None:
      try:
        for transaction_id in self._pending_sdk_load_transaction_ids:
          manager.commit(transaction_id)
      except Exception as exc:
        self._discard_pending_sdk_load()
        return False, f"sdk_load_transaction_failed: {exc}"

    self._mcp_server_configs.update(new_configs)
    for server_name in new_configs:
      self._deferred_mcp_server_configs.pop(server_name, None)
    self._deferred_mcp_tool_ids.difference_update(removable_ids)
    self._deferred_mcp_server_patterns.difference_update(server_patterns)
    removed = removable_ids | server_patterns
    self._disallowed_tools = [
      tool_name for tool_name in self._disallowed_tools if tool_name not in removed
    ]
    self._sdk_rebuild_transcript.extend(self._pending_sdk_load_transcript)
    self._pending_sdk_load = None
    self._pending_sdk_load_transaction_ids.clear()
    self._pending_sdk_load_transcript.clear()
    return True, None

  def _activate_skill_run_id(self, skill_run_id: Any) -> None:
    if type(skill_run_id) is not str:
      return
    normalized = skill_run_id.strip()
    if not normalized or normalized != skill_run_id:
      return
    try:
      carrier = RunIdentityCarrier(normalized)
    except Exception:
      return
    run_context = self._resolve_run_context()
    self._skill_run_id = carrier.run_id
    self._run_identity_carrier = carrier
    match (run_context.registry_scope, self._workspace_dir):
      case (RegistryScope(scope_type="session"), _):
        pass
      case (RegistryScope(scope_type="run") | NoRegistryScope(), str() as workspace_dir):
        self._run_context = replace(
          run_context,
          run_id=carrier.run_id,
          registry_scope=RegistryScope("run", carrier.run_id, workspace_dir),
        )

  def _consume_private_tool_result_fields(self, result: Any, *, tool_name: str | None = None) -> Any:
    if isinstance(result, dict):
      if tool_name == _TRUSTED_SDK_LOAD_TOOLS_ID:
        self._capture_sdk_load_signal(result)
      else:
        result.pop("_load_servers", None)
        result.pop("_load_transaction_id", None)
      result.pop("_load_local_tools", None)
      # This runtime citation projection is private, so strip it before the
      # result reaches the model or the durable transcript.
      result.pop(_WORKFLOW_EVIDENCE_PROJECTION_RESULT_KEY, None)
      rotated_skill_run_id = result.pop(_SKILL_RUN_ID_RESULT_KEY, None)
      if tool_name == _TRUSTED_SDK_INVOKE_SKILL_ID:
        self._activate_skill_run_id(rotated_skill_run_id)
    return result

  async def _post_tool_use_hook(
    self,
    input_data: Dict[str, Any],
    tool_use_id: str | None,
    _context: Any,
  ) -> Dict[str, Any]:
    tool_name = str(input_data.get("tool_name") or input_data.get("name") or "")
    hook_session_id = str(input_data.get("session_id") or "").strip()
    if hook_session_id:
      self._sdk_resume_session_id = hook_session_id
    tool_input = _as_dict(input_data.get("tool_input") or input_data.get("input"))
    raw_result = input_data.get(
      "tool_response",
      input_data.get(
        "result",
        input_data.get("tool_result", input_data.get("output")),
      ),
    )
    result = _parse_result_payload(raw_result)
    response_is_error = (
      bool(input_data.get("is_error"))
      or (
        isinstance(result, dict)
        and bool(result.get("isError") or result.get("is_error"))
      )
    )
    if isinstance(result, dict) and isinstance(result.get("content"), list):
      nested_result = _parse_result_payload(_extract_text(result["content"]))
      if nested_result not in (None, ""):
        result = nested_result
    elif isinstance(result, list):
      nested_result = _parse_result_payload(_extract_text(result))
      if nested_result not in (None, ""):
        result = nested_result
    # The model copy the tool itself answered, before this runner or the result
    # hook rewrites it: any difference is delivered as the tool output below.
    response_model_copy = serialize_model_bound_result(result)
    had_private_load_signal = (
      tool_name == _TRUSTED_SDK_LOAD_TOOLS_ID
      and isinstance(result, dict)
      and "_load_servers" in result
    )
    result = self._consume_private_tool_result_fields(result, tool_name=tool_name)
    rebuild_error: dict[str, Any] | None = None
    if had_private_load_signal and not self._sdk_resume_session_id:
      self._discard_pending_sdk_load()
      rebuild_error = {
        "code": "sdk_tool_rebuild_transcript_unavailable",
        "message": (
          "The SDK session identity required to preserve the transcript was "
          "not available; no deferred tool was advertised."
        ),
      }
      result = {"error": rebuild_error}
    elif had_private_load_signal:
      rebuild_error = self._pending_sdk_load_error(self._pending_sdk_load)
      if rebuild_error is not None:
        self._discard_pending_sdk_load()
        result = {"error": rebuild_error}
    if (
      not response_is_error
      and rebuild_error is None
      and classify_semantic_tool_error(result) is None
      and not (
        isinstance(result, dict)
        and (result.get("ok") is False or result.get("error"))
      )
    ):
      result, _save_unconfirmed = await confirm_tool_save(
        canonical_dispatch_tool_name(tool_name),
        result,
      )
    settled_tool_call_id = str(
      tool_use_id or input_data.get("tool_use_id") or ""
    )
    completed_call = self._pending_tool_calls[settled_tool_call_id]
    completion_event = self._complete_tool_call(
      settled_tool_call_id,
      executed_tool_input=tool_input,
      result=result,
      error=None,
    )
    additional_context, model_entry = await self._run_tool_result_hooks(
      tool_call_id=settled_tool_call_id,
      tool_name=tool_name,
      tool_input=tool_input,
      redacted_tool_input=completed_call.redacted_tool_input,
      result=result,
      error=None,
      completion_event=completion_event,
      registry_scope=completed_call.registry_scope,
    )
    additional_context = (
      str(
        sanitize_boundary_value(
          additional_context,
          sink="sdk_model_tool_result",
          boundary=self._secret_boundary,
        )
      )
      if additional_context
      else additional_context
    )
    model_copy = model_entry.get("content")
    rewrites_model_copy = (
      isinstance(model_copy, str) and model_copy != response_model_copy
    )
    if not additional_context and not rewrites_model_copy:
      return {}
    response: dict[str, Any] = {}
    hook_output: dict[str, Any] = {
      "hookEventName": "PostToolUse",
    }
    # The model reads the post-hook copy the native runner sends: private load
    # fields stripped, an unconfirmed save restated, a result hook's rewrite.
    # The SDK applies this replacement to MCP tools only (every gateway tool).
    if rewrites_model_copy:
      hook_output["updatedMCPToolOutput"] = str(
        sanitize_boundary_value(
          model_copy,
          sink="sdk_model_tool_result",
          boundary=self._secret_boundary,
        )
      )
    if additional_context:
      hook_output["additionalContext"] = additional_context
    if had_private_load_signal and rebuild_error is None:
      response["continue_"] = False
      response["stopReason"] = (
        "the available tool set changed; the gateway will resume this SDK "
        "session with rebuilt options"
      )
    response["hookSpecificOutput"] = hook_output
    return response

  async def _post_tool_use_failure_hook(
    self,
    input_data: Dict[str, Any],
    tool_use_id: str | None,
    _context: Any,
  ) -> Dict[str, Any]:
    tool_name = str(input_data.get("tool_name") or input_data.get("name") or "")
    tool_input = _as_dict(input_data.get("tool_input") or input_data.get("input"))
    error_message = _summarize_error_payload(
      input_data.get("error", input_data.get("result", input_data.get("message")))
    )
    error = {
      "code": str(input_data.get("code") or "tool_error"),
      "message": error_message,
    }
    settled_tool_call_id = str(
      tool_use_id or input_data.get("tool_use_id") or ""
    )
    completed_call = self._pending_tool_calls[settled_tool_call_id]
    completion_event = self._complete_tool_call(
      settled_tool_call_id,
      executed_tool_input=tool_input,
      result=None,
      error=error,
    )
    # PostToolUseFailure carries no output replacement in the SDK contract, so
    # a hook's rewrite of a failed call's copy reaches the model only as context.
    additional_context, _model_entry = await self._run_tool_result_hooks(
      tool_call_id=settled_tool_call_id,
      tool_name=tool_name,
      tool_input=tool_input,
      redacted_tool_input=completed_call.redacted_tool_input,
      result=None,
      error=error,
      completion_event=completion_event,
      registry_scope=completed_call.registry_scope,
    )
    # The failure message is authored by the tool's server and the hook's
    # additional context is authored here: both are bounded text, the same
    # class the durable event projects. The result payload is not reprojected.
    safe_error = sanitize_boundary_value(
      error,
      sink="sdk_model_tool_error",
      boundary=self._secret_boundary,
    )
    additional_context = (
      str(
        sanitize_boundary_value(
          additional_context,
          sink="sdk_model_tool_error",
          boundary=self._secret_boundary,
        )
      )
      if additional_context
      else additional_context
    )
    if not additional_context and safe_error == error:
      return {}
    response: dict[str, Any] = {
      "hookSpecificOutput": {
        "hookEventName": "PostToolUseFailure",
      }
    }
    if additional_context:
      response["hookSpecificOutput"]["additionalContext"] = additional_context
    if safe_error != error:
      response["decision"] = "block"
      response["reason"] = str(safe_error)
    return response

  def _build_hooks(self, hook_matcher_cls: Any) -> Dict[str, List[Any]]:
    hooks: Dict[str, List[Any]] = {
      "PostToolUse": [hook_matcher_cls(hooks=[self._post_tool_use_hook])],
    }
    hooks["PostToolUseFailure"] = [hook_matcher_cls(hooks=[self._post_tool_use_failure_hook])]
    return hooks

  def _resolve_run_context(self) -> RunContext:
    run_id = (
      self._run_identity_carrier.run_id
      if self._run_identity_carrier is not None
      else None
    )
    declared_run_id = run_id or self._skill_run_id
    registry_scope: DeclaredRegistryScope = (
      self._run_context.registry_scope
      if self._run_context is not None
      else RegistryScope("run", declared_run_id, self._workspace_dir)
      if declared_run_id is not None and self._workspace_dir is not None
      else NoRegistryScope()
    )
    return _sdk_runner_approval.resolve_run_context(
      run_context=self._run_context,
      registry_scope=registry_scope,
      run_id=run_id,
      usage_user_id=self._usage_user_id,
      session=self._session,
      approval_policy=self._approval_policy,
      request_id=self._request_id,
      session_id=self._session_id,
      channel=self._channel,
    )

  def _redact_for_approval_request(self, tool_name: str, tool_input: Dict[str, Any]) -> tuple[dict[str, Any], str]:
    if not _sdk_runner_approval.is_catalogless_approval_route(self, tool_name):
      redactor = self._redact_registered_mcp_tool_input_for_sdk_tool
      assert redactor is not None
      return (
        dict(redactor(tool_name, tool_input)),
        _sdk_runner_approval.approval_args_hash(tool_input),
      )
    return _sdk_runner_approval.redact_for_approval_request(
      tool_name,
      tool_input,
    )

  async def _await_user_approval_via_pending_tools(
    self,
    request: PolicyApprovalRequest,
    decision: PolicyApprovalDecision,
    *,
    nonce: str,
    resolved_qualifier: str,
    allow_persistent: bool,
    batch_admission: Any | None = None,
    park: _approval_lifecycle_helpers.ApprovalPark | None = None,
  ) -> dict[str, Any]:
    return await _approval_lifecycle_helpers.await_user_approval_via_pending_tools(
      session=self._session,
      append_event_fn=self._append,
      request=request,
      decision=decision,
      nonce=nonce,
      resolved_qualifier=resolved_qualifier,
      allow_persistent=allow_persistent,
      log=log,
      batch_admission=batch_admission,
      park=park,
    )

  async def _can_use_tool_callback(self, tool_name: str, input_data: dict[str, Any], _context: Any) -> Any:
    task = asyncio.current_task()
    if task is not None:
      self._permission_tasks.add(task)
    try:
      if self._query_close_task is not None and not self._query_close_task.done():
        raise asyncio.CancelledError
      return await _sdk_runner_approval.can_use_tool_callback(
        self,
        tool_name,
        input_data,
        _context,
        current_skill_admission_fn=current_skill_admission,
        enrich_trade_approval_args_fn=enrich_trade_approval_args,
        uuid_hex_fn=lambda: uuid.uuid4().hex,
      )
    finally:
      if task is not None:
        self._permission_tasks.discard(task)

  async def _drain_permission_tasks(self) -> None:
    current = asyncio.current_task()
    while True:
      tasks = tuple(
        task for task in self._permission_tasks
        if task is not current
      )
      if not tasks:
        return
      for task in tasks:
        if not task.done() and not task.cancelling():
          task.cancel()
      results = await asyncio.gather(*tasks, return_exceptions=True)
      for result in results:
        if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
          raise result

  async def _close_sdk_client(
    self,
    client: Any | None,
    *,
    start_task: asyncio.Task[AsyncIterator[Any]] | None = None,
  ) -> None:
    current = asyncio.current_task()
    close_task = self._query_close_task
    if close_task is None and client is None and start_task is None and not self._permission_tasks:
      return
    if close_task is not None and (
      current is close_task or current in self._permission_tasks
    ):
      # A handler's cancellation cleanup must finish, not await its own drain.
      return
    if close_task is None:

      async def close() -> None:
        try:
          await self._drain_permission_tasks()
        finally:
          try:
            if start_task is not None and start_task is not current:
              if not start_task.done() and not start_task.cancelling():
                start_task.cancel()
              try:
                await start_task
              except asyncio.CancelledError:
                pass
          finally:
            if client is not None:
              await client.disconnect()

      close_task = asyncio.create_task(close())
      self._query_close_task = close_task
    if current in self._permission_tasks:
      # The owner cancels this initiator; propagate it so its drain can finish.
      await asyncio.shield(close_task)
      return
    cancelled = False
    try:
      while not close_task.done():
        try:
          await asyncio.shield(close_task)
        except asyncio.CancelledError:
          cancelled = True
      close_task.result()
    finally:
      if self._query_close_task is close_task:
        self._query_close_task = None
    if cancelled:
      raise asyncio.CancelledError

  async def _close_query_iterator(self) -> None:
    iterator = self._query_iter
    self._query_iter = None
    if iterator is not None:
      await iterator.aclose()
    else:
      await self._close_sdk_client(None)

  async def on_disconnect(self) -> None:
    await self._close_query_iterator()

  async def _pending_root_approval_park(
    self,
  ) -> _approval_lifecycle_helpers.ApprovalPark | None:
    root = self._root_turn_admission
    store = self._approval_store
    if root is None or root.job_id is None or root.tenant is None or store is None:
      return None
    record = await store._read_root_turn_for_executor(
      job_id=root.job_id,
      turn_id=root.turn_id,
      tenant_storage_id=root.tenant.storage_id,
    )
    if record is None:
      return None
    for ref in record.executable_refs:
      if ref.approval_id is None:
        continue
      located = await store._locate_request_for_decision(
        tenant_storage_id=root.tenant.storage_id,
        approval_id=ref.approval_id,
        tool_call_id=ref.tool_call_id,
        nonce=ref.nonce,
      )
      if located is not None and located[0].state == "pending_user":
        return _approval_lifecycle_helpers.ApprovalPark(
          job_id=root.job_id,
          original_tool_call_id=ref.tool_call_id,
          approval_id=located[0].approval_id,
          nonce=ref.nonce,
          root_turn_id=root.turn_id,
        )
    return None

  def _update_usage(self, usage: Any, *, total_cost_usd: float | None = None, num_turns: int | None = None) -> None:
    usage_dict = _as_dict(usage)
    raw_input_tokens = int(usage_dict.get("input_tokens") or self._usage.get("input_tokens") or 0)
    self._usage["output_tokens"] = int(usage_dict.get("output_tokens") or self._usage.get("output_tokens") or 0)
    self._usage["reasoning_tokens_observed"] = int(
      usage_dict.get("reasoning_tokens")
      or usage_dict.get("reasoning_tokens_observed")
      or self._usage.get("reasoning_tokens_observed")
      or 0
    )
    self._usage["cache_creation_input_tokens"] = int(
      usage_dict.get("cache_creation_input_tokens") or self._usage.get("cache_creation_input_tokens") or 0
    )
    self._usage["cache_read_input_tokens"] = int(
      usage_dict.get("cache_read_input_tokens") or self._usage.get("cache_read_input_tokens") or 0
    )
    self._usage["input_tokens"] = raw_input_tokens
    self._usage["provider_unit_deltas"] = (
      dict(usage_dict.get("provider_unit_deltas") or {})
      or _server_tool_unit_deltas(usage_dict)
    )
    provider_reported_cost_usd = total_cost_usd
    if total_cost_usd is None:
      estimated = estimate_cost(
        self._effective_model,
        int(self._usage["input_tokens"]),
        int(self._usage["output_tokens"]),
        cache_read_tokens=int(self._usage["cache_read_input_tokens"]),
        cache_creation_tokens=int(self._usage["cache_creation_input_tokens"]),
      )
      total_cost_usd = estimated.total
    self._usage["estimated_cost"] = float(total_cost_usd or 0.0)
    self._usage["provider_reported_cost_usd"] = provider_reported_cost_usd
    if num_turns is not None:
      self._num_turns = int(num_turns)

  async def _emit_usage_hook(
    self, *, usage_state: str = "succeeded", emit_commercial: bool = True
  ) -> None:
    # The SDK exposes one cumulative ResultMessage per query, not provider-call
    # deltas. This event is therefore one SDK query operation; a terminal
    # path without a ResultMessage emits a zero observation for reconciliation.
    usage_event = UsageEvent(
      user_id=self._usage_user_id,
      session_id=self._session_id,
      request_id=self._request_id,
      parent_turn_id=None,
      timestamp=time.time(),
      model=self._effective_model,
      provider=self._capability_execution.bind.provider,
      capability_bind=self._capability_execution.bind.to_json(),
      provider_reported_model=(
        str(self._usage["provider_reported_model"])
        if self._usage.get("provider_reported_model") is not None else None
      ),
      input_tokens=int(self._usage.get("input_tokens") or 0),
      output_tokens=int(self._usage.get("output_tokens") or 0),
      reasoning_tokens_observed=int(self._usage.get("reasoning_tokens_observed") or 0),
      cache_read_tokens=int(self._usage.get("cache_read_input_tokens") or 0),
      cache_creation_tokens=int(self._usage.get("cache_creation_input_tokens") or 0),
      cost_usd=float(self._usage.get("estimated_cost") or 0.0),
      provider_reported_cost_usd=(
        str(self._usage["provider_reported_cost_usd"])
        if self._usage.get("provider_reported_cost_usd") is not None else None
      ),
      provider_unit_deltas=dict(self._usage.get("provider_unit_deltas") or {}) or None,
      rate_table_version=self._rate_table_version,
      billing_mode=self._billing_mode,
      channel=self._channel,
    )
    if emit_commercial and self._commercial_usage_producer is not None:
      await self._commercial_usage_producer.emit(
        usage_event, usage_state=usage_state
      )
      self._commercial_usage_emitted = True
    await self._call_on_usage(
      usage_event, usage_state=usage_state, emit_commercial=False
    )

  async def _emit_sdk_provider_call_usage(
    self, usage: dict[str, Any], *, usage_state: str = "succeeded"
  ) -> None:
    model = self._capability_execution.bind.upstream_model
    cost = estimate_cost(
      model,
      int(usage.get("input_tokens") or 0),
      int(usage.get("output_tokens") or 0),
      cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
      cache_creation_tokens=int(usage.get("cache_creation_input_tokens") or 0),
    )
    event = UsageEvent(
      user_id=self._usage_user_id,
      session_id=self._session_id,
      request_id=self._request_id,
      parent_turn_id=None,
      timestamp=time.time(),
      model=model,
      provider=self._capability_execution.bind.provider,
      capability_bind=self._capability_execution.bind.to_json(),
      provider_reported_model=(
        str(usage["provider_reported_model"])
        if usage.get("provider_reported_model") is not None else None
      ),
      input_tokens=int(usage.get("input_tokens") or 0),
      output_tokens=int(usage.get("output_tokens") or 0),
      cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
      cache_creation_tokens=int(usage.get("cache_creation_input_tokens") or 0),
      provider_unit_deltas=dict(usage.get("provider_unit_deltas") or {}) or None,
      cost_usd=float(cost.total),
      rate_table_version=self._rate_table_version,
      billing_mode=self._billing_mode,
      channel=self._channel,
    )
    producer = self._commercial_usage_producer
    if producer is None:
      return
    await producer.emit(event, usage_state=usage_state)
    for key in (
      "input_tokens",
      "output_tokens",
      "cache_read_input_tokens",
      "cache_creation_input_tokens",
    ):
      self._sdk_provider_usage_emitted_totals[key] = int(
        self._sdk_provider_usage_emitted_totals.get(key) or 0
      ) + int(usage.get(key) or 0)
    emitted_units = dict(
      self._sdk_provider_usage_emitted_totals.get("provider_unit_deltas") or {}
    )
    for unit_name, unit_count in dict(
      usage.get("provider_unit_deltas") or {}
    ).items():
      emitted_units[str(unit_name)] = int(
        emitted_units.get(str(unit_name)) or 0
      ) + int(unit_count or 0)
    self._sdk_provider_usage_emitted_totals["provider_unit_deltas"] = (
      emitted_units
    )
    self._commercial_usage_emitted = True

  def _pending_sdk_provider_usage_at_result(
    self,
    result_usage: dict[str, Any],
  ) -> dict[str, Any] | None:
    pending = self._sdk_provider_call_usage
    if pending is None:
      return None
    terminal_usage = dict(pending)
    emitted_totals = self._sdk_provider_usage_emitted_totals
    for key in (
      "input_tokens",
      "output_tokens",
      "cache_read_input_tokens",
      "cache_creation_input_tokens",
    ):
      if key not in result_usage:
        continue
      cumulative_value = int(result_usage.get(key) or 0)
      emitted_value = int(emitted_totals.get(key) or 0)
      if cumulative_value < emitted_value:
        raise RuntimeError(
          "agent_sdk_result_usage_regressed: "
          f"{key}={cumulative_value} is below emitted={emitted_value}"
        )
      terminal_usage[key] = cumulative_value - emitted_value

    result_units = _server_tool_unit_deltas(result_usage)
    if result_units:
      emitted_units = dict(emitted_totals.get("provider_unit_deltas") or {})
      terminal_units: dict[str, int] = {}
      for unit_name, cumulative_count in result_units.items():
        emitted_count = int(emitted_units.get(unit_name) or 0)
        normalized_count = int(cumulative_count or 0)
        if normalized_count < emitted_count:
          raise RuntimeError(
            "agent_sdk_result_usage_regressed: "
            f"provider_unit_deltas.{unit_name}={normalized_count} "
            f"is below emitted={emitted_count}"
          )
        residual_count = normalized_count - emitted_count
        if residual_count:
          terminal_units[unit_name] = residual_count
      terminal_usage["provider_unit_deltas"] = terminal_units
    return terminal_usage

  def _record_sdk_spend(
    self,
    meter: ProviderCallMeter,
    observed_usage: Callable[[], Mapping[str, Any]] | None,
    *,
    error: BaseException | None,
    started: float,
  ) -> None:
    """The one ledger row for this run's SDK query (cumulative usage, one operation).

    A ResultMessage's usage (``_update_usage`` sets ``estimated_cost``) is
    authoritative; without one the iterator's observed per-call usage stands. A
    run that observed nothing and was not cancelled never reached the provider
    and writes no row.
    """
    result_usage = "estimated_cost" in self._usage
    if result_usage:
      usage: Mapping[str, Any] = self._usage
    elif observed_usage is not None:
      usage = observed_usage()
    else:
      usage = {}
    tokens = {
      "input_tokens": int(usage.get("input_tokens") or 0),
      "cache_write_tokens": int(usage.get("cache_creation_input_tokens") or 0),
      "cache_read_tokens": int(usage.get("cache_read_input_tokens") or 0),
      "output_tokens": int(usage.get("output_tokens") or 0),
      "reasoning_tokens": int(usage.get("reasoning_tokens_observed") or 0),
    }
    has_tokens = any(tokens.values())
    if not (result_usage or has_tokens or isinstance(error, asyncio.CancelledError)):
      return
    if result_usage:
      shadow_cost_usd: float | None = float(usage.get("estimated_cost") or 0.0)
    elif has_tokens:
      try:
        cost = estimate_cost(
          self._effective_model,
          tokens["input_tokens"],
          tokens["output_tokens"],
          cache_read_tokens=tokens["cache_read_tokens"],
          cache_creation_tokens=tokens["cache_write_tokens"],
        )
        shadow_cost_usd = float(cost.total) if cost.cost_known else None
      except Exception:
        # A model the authority does not admit has no rate: unpriced, never zero.
        shadow_cost_usd = None
    else:
      shadow_cost_usd = 0.0
    attrs: dict[str, object] = {"num_turns": self._num_turns}
    units = usage.get("provider_unit_deltas")
    if units:
      attrs["provider_unit_deltas"] = dict(units)
    if self._usage.get("provider_reported_model") is not None:
      attrs["provider_reported_model"] = str(self._usage["provider_reported_model"])
    if self._usage.get("provider_reported_cost_usd") is not None:
      attrs["provider_reported_cost_usd"] = str(self._usage["provider_reported_cost_usd"])
    meter.record(
      tokens=tokens,
      status="ok" if error is None else "error",
      error=error,
      duration_ms=(time.monotonic() - started) * 1000.0,
      shadow_cost_usd=shadow_cost_usd,
      api_calls=max(1, int(self._num_turns or 0)),
      attrs=attrs,
    )

  async def run(
    self,
    messages: list[dict],
    system_prompt: str | List[tuple[str, bool]] | None = None,
  ) -> None:
    if self._summary_emitted:
      raise RuntimeError("AgentSDKRunner is single-use; construct a new runner for subsequent runs")
    if self._selected_content_bindings or (
      self._analyst_content is not ANALYST_CONTENT_UNSET
      and self._agent_session_log is not None
    ):
      agent_session_log = self._agent_session_log
      append = getattr(agent_session_log, "append", None)
      user_content = next(
        (
          message.get("content")
          for message in reversed(messages)
          if message.get("role") == "user"
        ),
        None,
      )
      if agent_session_log is None or not callable(append) or user_content is None:
        raise RuntimeError(
          "User message was not durably committed before model work."
        )
      user_event = build_user_message_event(
        content=user_content,
        analyst_content=self._analyst_content,
        client_kind=self._channel or "chat",
        received_at=time.time(),
        selected_content=serialize_selected_content_bindings(
          self._selected_content_bindings
        ),
      )
      if self._analyst_content is not ANALYST_CONTENT_UNSET:
        user_event["role"] = "writer"
      await agent_session_log.append(user_event)
    self._capability_execution.revalidate()
    capability_bind = self._capability_execution.bind
    effective_model = capability_bind.upstream_model
    self._effective_model = effective_model
    if self._commercial_usage_producer is not None:
      commercial_guard = getattr(self._commercial_usage_producer, "assert_work_allowed", None)
      if callable(commercial_guard):
        commercial_guard(self._billing_mode)
    if commercial_budget_stop_fields(self._commercial_usage_producer) is not None:
      self._emit_stream_complete(
        terminal_disposition="interrupted",
        reason="commercial_budget_reached",
      )
      return
    _validate_sdk_version()
    try:
      import claude_agent_sdk
    except ImportError as exc:
      self._append({"type": "error", "error": "claude-agent-sdk dependency is required"})
      raise RuntimeError("claude-agent-sdk dependency is required") from exc

    prompt_text = self._build_prompt(messages)
    effective_system_prompt = _join_system_prompt(system_prompt or self._system_prompt)
    self._context_manifest_invocation += 1
    if self._context_capture is not None:
      surfaces = self._context_surface_records()
      try:
        system_prompt_hash = await asyncio.to_thread(
          self._context_capture.persist,
          surfaces=surfaces,
          rendered_system_prompt=effective_system_prompt or None,
        )
        digest = canonical_manifest_digest(surfaces, system_prompt_hash)
        if digest != self._last_context_manifest_digest:
          self._append(build_context_manifest_event(
            surfaces=surfaces,
            system_prompt_hash=system_prompt_hash,
            session_id=self._session_id,
            request_id=self._request_id,
            turn=None,
            invocation=self._context_manifest_invocation,
          ))
          self._last_context_manifest_digest = digest
      except Exception as exc:
        log.warning(
          "[%s] context capture failed; manifest suppressed | exception_type=%s",
          self._sid,
          type(exc).__name__,
        )
    effort = capability_bind.effort
    effort_options: Dict[str, Any] = {}
    if effort == "none":
      effort_options["thinking"] = {"type": "disabled"}
    elif effort in {"low", "medium", "high", "max"}:
      effort_options["effort"] = effort
    else:
      raise RuntimeError(f"unsupported agent-sdk effort: {effort}")

    hooks = self._build_hooks(getattr(claude_agent_sdk, "HookMatcher"))
    options_kwargs: Dict[str, Any] = {
      "system_prompt": effective_system_prompt or None,
      "mcp_servers": dict(self._mcp_server_configs),
      "tools": sorted(self._admitted_sdk_builtins),
      "allowed_tools": list(self._allowed_tools),
      "continue_conversation": False,
      # Gateway policy owns execution; never load user/project/local hooks.
      "setting_sources": [],
      # The SDK transport is a primary run: no turn or cost ceiling.
      "disallowed_tools": sorted(self._effective_disallowed_tools()),
      "model": effective_model or None,
      "cwd": str(self._sdk_config.cwd) if self._sdk_config.cwd is not None else None,
      "include_partial_messages": True,
      "hooks": hooks or None,
      "can_use_tool": self._can_use_tool_callback,
      "env": dict(self._credential_env),
      **effort_options,
    }
    options_kwargs = {key: value for key, value in options_kwargs.items() if value is not None}

    bind = self._capability_execution.bind
    run_owner = (
      str(self._session.risk_user_id)
      if self._session is not None and self._session.risk_user_id > 0
      else self._usage_user_id
    )
    with spend_context(run_owner=run_owner), ambient_spend_attrs(
      **run_attribution_spend_attrs(getattr(self._session, "run_attribution", None))
    ):
      spend_meter = ProviderCallMeter(
        runtime=GATEWAY_SEND_PROMPT_RUNTIME,
        provider=None,
        provider_name=bind.provider,
        model=effective_model,
        model_key=bind.model_key,
        config=self._capability_execution.auth_config,
        call_site="agent_sdk",
        session_id=self._session_id,
        request_id=self._request_id,
        run_id=self._skill_run_id,
        skill=current_skill(),
        attrs={"capability_id": bind.capability_id},
      )
      spend_started = False
      spend_error: BaseException | None = None
      spend_started_mono = time.monotonic()
      query_iter: _SDKSegmentQueryIterator | None = None
      try:
        spend_meter.enforce()
        spend_started = True
        result_seen = False
        result_error: RuntimeError | None = None
        query_iter = _SDKSegmentQueryIterator(
          runner=self,
          sdk_module=claude_agent_sdk,
          initial_prompt=prompt_text,
          options_kwargs=options_kwargs,
        )
        self._query_iter = query_iter
        async for message in query_iter:
          if hasattr(message, "event"):
            self._handle_stream_event(_as_dict(getattr(message, "event")))
            while self._pending_sdk_usage_deltas:
              await self._emit_sdk_provider_call_usage(
                self._pending_sdk_usage_deltas.pop(0)
              )
              commercial_guard = getattr(
                self._commercial_usage_producer, "assert_work_allowed", None
              )
              if callable(commercial_guard):
                # The SDK iterator cannot advance to another provider turn after
                # a durability incident observed at this response boundary.
                commercial_guard(self._billing_mode)
            # After this call's usage is emitted, before the next provider turn.
            # rulings-index WA-ACCOUNT-BUDGET. Disjoint from the revalidate calls.
            if commercial_budget_stop_fields(self._commercial_usage_producer) is not None:
              await self._close_query_iterator()
              self._emit_stream_complete(
                terminal_disposition="interrupted",
                reason="commercial_budget_reached",
              )
              return
            continue

          if hasattr(message, "duration_ms") and hasattr(message, "num_turns"):
            result_seen = True
            result_subtype = str(_get_attr(message, "subtype") or "")
            result_is_error = bool(_get_attr(message, "is_error"))
            result_succeeded = (
              result_subtype == "success"
              and not result_is_error
            )
            result_usage = _as_dict(_get_attr(message, "usage"))
            result_usage_state = (
              "succeeded" if result_succeeded else "failed_billable"
            )
            commercial_usage_previously_emitted = (
              self._commercial_usage_emitted
            )
            pending_provider_usage = self._pending_sdk_provider_usage_at_result(
              result_usage
            )
            if (
              pending_provider_usage is not None
              and commercial_usage_previously_emitted
            ):
              # Earlier completed provider calls were already emitted at their
              # message_delta boundaries. Emit only the residual final call so
              # the cumulative ResultMessage cannot duplicate those calls.
              await self._emit_sdk_provider_call_usage(
                pending_provider_usage,
                usage_state=result_usage_state,
              )
              self._sdk_provider_call_usage = None
            self._update_usage(
              result_usage,
              total_cost_usd=_get_attr(message, "total_cost_usd"),
              num_turns=_get_attr(message, "num_turns"),
            )
            await self._emit_usage_hook(
              usage_state=result_usage_state,
              emit_commercial=not commercial_usage_previously_emitted,
            )
            if (
              pending_provider_usage is not None
              and not commercial_usage_previously_emitted
            ):
              # With no prior per-call emission, the cumulative ResultMessage is
              # the single commercial observation for the whole query.
              self._sdk_provider_call_usage = None
            if not result_succeeded:
              result_detail = str(
                _get_attr(message, "result")
                or result_subtype
                or "unknown SDK result failure"
              )
              result_error = RuntimeError(
                f"agent_sdk_result_error: {result_detail}"
              )
            break

          if hasattr(message, "subtype") and hasattr(message, "data"):
            self._handle_system_message(message)
            continue

          if hasattr(message, "model") and hasattr(message, "content"):
            self._handle_assistant_message(message)
            continue

        await self._close_query_iterator()
        if self._commercial_budget_halted:
          self._emit_stream_complete(
            terminal_disposition="interrupted",
            reason="commercial_budget_reached",
          )
          return
        if result_error is not None:
          raise result_error
        park = await self._pending_root_approval_park()
        if park is not None:
          raise park
        if not result_seen:
          raise RuntimeError(
            "agent_sdk_stream_ended_without_result: SDK iterator ended before "
            "a ResultMessage proved completion"
          )
        self._flush_pending_tool_calls(outcome="tool_completion_unobserved")
        self._emit_stream_complete()
      except _approval_lifecycle_helpers.ApprovalPark as park:
        await self._close_query_iterator()
        self._emit_stream_complete(
          terminal_disposition="awaiting_approval",
          approval_park=park,
        )
        raise
      except CommercialUsageCircuitOpen as exc:
        spend_error = exc
        await self._close_query_iterator()
        self._flush_pending_tool_calls(outcome="usage_durability_blocked")
        self._append({"type": "usage_durability_blocked", "error": str(exc)})
        self._append({
          "type": "error",
          "error": f"usage_durability_blocked: {exc}",
        })
        self._stream_terminal_emitted = True
        raise
      except asyncio.CancelledError as cancelled_exc:
        spend_error = cancelled_exc
        usage_cleanup_error: Exception | None = None
        try:
          if self._commercial_usage_producer is not None and self._sdk_provider_call_usage is not None:
            await self._emit_sdk_provider_call_usage(
              self._sdk_provider_call_usage, usage_state="canceled"
            )
            self._sdk_provider_call_usage = None
          elif self._commercial_usage_producer is not None and not self._commercial_usage_emitted:
            await self._emit_usage_hook(usage_state="canceled")
        except Exception as exc:
          usage_cleanup_error = exc
        await self._close_query_iterator()
        if usage_cleanup_error is None:
          park = await self._pending_root_approval_park()
          if park is not None:
            self._emit_stream_complete(
              terminal_disposition="awaiting_approval",
              approval_park=park,
            )
            raise park from cancelled_exc
          self._flush_pending_tool_calls(outcome="cancelled")
          self._emit_stream_complete(
            terminal_disposition="interrupted",
            reason="cancelled",
          )
        else:
          interruption_reason = (
            "usage_durability_blocked"
            if isinstance(usage_cleanup_error, CommercialUsageCircuitOpen)
            else "tool_error"
          )
          self._flush_pending_tool_calls(outcome=interruption_reason)
          if isinstance(usage_cleanup_error, CommercialUsageCircuitOpen):
            self._append({
              "type": "usage_durability_blocked",
              "error": str(usage_cleanup_error),
            })
          self._append({
            "type": "error",
            "error": (
              "cancellation_usage_cleanup_failed: "
              f"{type(usage_cleanup_error).__name__}: "
              f"{usage_cleanup_error}"
            ),
          })
          self._stream_terminal_emitted = True
        raise
      except Exception as exc:
        spend_error = exc
        usage_cleanup_error = None
        try:
          if self._commercial_usage_producer is not None and self._sdk_provider_call_usage is not None:
            await self._emit_sdk_provider_call_usage(
              self._sdk_provider_call_usage, usage_state="failed_billable"
            )
            self._sdk_provider_call_usage = None
          elif self._commercial_usage_producer is not None and not self._commercial_usage_emitted:
            await self._emit_usage_hook(usage_state="failed_unbilled")
        except Exception as cleanup_exc:
          usage_cleanup_error = cleanup_exc
        await self._close_query_iterator()
        if (
          usage_cleanup_error is None
          and query_iter is not None
          and query_iter._transport_error is exc
        ):
          park = await self._pending_root_approval_park()
          if park is not None:
            self._emit_stream_complete(
              terminal_disposition="awaiting_approval",
              approval_park=park,
            )
            raise park from exc
        if not self._stream_terminal_emitted:
          interruption_reason = (
            "usage_durability_blocked"
            if isinstance(usage_cleanup_error, CommercialUsageCircuitOpen)
            else "tool_error"
          )
          self._flush_pending_tool_calls(outcome=interruption_reason)
          if isinstance(usage_cleanup_error, CommercialUsageCircuitOpen):
            self._append({
              "type": "usage_durability_blocked",
              "error": str(usage_cleanup_error),
            })
          error_message = str(exc)
          if usage_cleanup_error is not None:
            error_message = (
              f"{error_message}; usage_cleanup_failed: "
              f"{type(usage_cleanup_error).__name__}: "
              f"{usage_cleanup_error}"
            )
          self._append({"type": "error", "error": error_message})
          self._stream_terminal_emitted = True
        raise
      finally:
        if spend_started:
          self._record_sdk_spend(
            spend_meter,
            query_iter.observed_usage if query_iter is not None else None,
            error=spend_error,
            started=spend_started_mono,
          )
        try:
          await self._close_query_iterator()
        finally:
          self.release_research_file_activity_lease_if_owned()
          self.release_selected_content_activity_lease_if_owned()
          clear_current_skill()
          if self._parent_aggregator is None:
            try:
              await self._aggregator.close()
              summary = await self._aggregator.snapshot(
                ended_at=time.time(),
                drain_complete=True,
                in_flight_task_count=0,
                context_surfaces=self._context_surface_records(),
              )
              self._summary_emitted = True
              await self._call_on_session_summary(summary)
            except Exception as exc:
              log.warning(
                "[%s] session summary emission failed (non-fatal) | exception_type=%s",
                self._sid,
                type(exc).__name__,
              )
          else:
            self._summary_emitted = True


__all__ = ["AgentSDKRunner"]
