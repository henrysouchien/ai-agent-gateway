from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import (
  TYPE_CHECKING,
  Any,
  Awaitable,
  Callable,
  Dict,
  List,
)

from hank_model_transport.auth import ProviderCredentialFailure
from hank_model_transport.capability_execution import (
  BoundCapabilityExecution,
  CapabilityExecutionResolver,
  materialize_frozen_bind,
)
from hank_model_transport.providers import installed_adapter_providers
from hank_model_transport.providers.anthropic_oauth import is_anthropic_generation_ref
from model_authority.bind import CapabilityBind
from model_authority.binding import CapabilityResolutionError
from model_authority.selection import project_fallback_chain
from hank_model_transport.multi_user.billing import (
  BillingMode,
  SessionUsageSummary,
  UsageEvent,
  UsageState,
  UsageTotals as _UsageTotals,
)
from hank_model_transport.runtime_helpers import (
  estimate_usage_cost as _estimate_usage_cost,
  merge_refreshed_auth_config as _merge_refreshed_auth_config,
)
from .secret_boundary import SecretBoundary
from .runner_callbacks import (
  call_before_stream_complete_hook as _call_before_stream_complete_hook,
  call_metric_hook as _call_metric_hook,
  call_tool_timing_hook as _call_tool_timing_hook,
  call_tool_result_hook as _call_tool_result_hook,
)
from .runner_background_lifecycle import _runner_module_attr
from .runner_session_lifecycle import _runner_attr
from .tool_dispatcher import _ParentDecidedExecutor
from .runner_state import ToolResultContext, normalized_run_config
from .runner_usage import (
  build_usage_event as _build_usage_event,
  call_late_usage_event_hook as _call_late_usage_event_hook,
  call_session_summary_hook as _call_session_summary_hook,
  call_usage_event_hook as _call_usage_event_hook,
  usage_delta as _usage_delta,
  usage_has_tokens as _usage_has_tokens,
)
from .undo_token_lifetime import conversation_id

from .agent_session_log import AgentSessionLog
if TYPE_CHECKING:
  from .session import GatewaySession
  from hank_model_transport.capability_execution import ModelFallbackHop
  from .event_log import EventLog
  from hank_model_transport.multi_user.billing import _UsageAggregator
  from hank_model_transport.providers.base import ModelProvider
  from .runner_tool_execution import AgentRunnerDispatcher

log = logging.getLogger("agent_gateway.runner")

# `AgentRunner` binds a stateless request to this sentinel id.
_NO_SESSION_ID = "no-session"


def prepare_session_id(full_session_id: str | None) -> str | None:
  """Normalize an affinity identity; stateless requests have none."""
  session_id = str(full_session_id or "").strip()
  return None if not session_id or session_id == _NO_SESSION_ID else session_id


def rebind_refreshed_credential(
  execution: BoundCapabilityExecution,
  active_config: Dict[str, Any],
  refreshed: Dict[str, Any] | None,
  *,
  failure: ProviderCredentialFailure | None = None,
  merge: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]] = _merge_refreshed_auth_config,
) -> BoundCapabilityExecution | None:
  """Merge refreshed credential material into `execution`; None when it cannot bind.

  The one owner of rotation, preparation and compaction rebinds.
  """
  if refreshed is None:
    if failure is None:
      return None
    return CapabilityExecutionResolver.rebind_after_exhausted_pool(execution, failure)
  merged = merge(active_config, refreshed)
  return CapabilityExecutionResolver.rebind_rotated_credential(
    execution,
    refreshed,
    merged_auth_config=merged,
  )


class _UnmaterializableParkedBindExecutor:
  """Refuse an approved call when its parked capability bind cannot be materialized."""

  def __init__(
    self,
    dispatcher: Any,
    *,
    executor: Any,
    parked_bind: CapabilityBind,
  ) -> None:
    self._dispatcher = dispatcher
    self._executor = executor
    self._parked_bind = parked_bind

  async def admit_approved_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
  ) -> tuple[Any | None, dict[str, Any] | None]:
    admitted, error = await self._executor.admit_approved_binding(
      approval_id=approval_id,
      job_id=job_id,
      tool_call_id=tool_call_id,
      nonce=nonce,
    )
    if error is not None:
      return None, error
    request = getattr(admitted, "decision", None)
    return None, self._dispatcher._approved_binding_error(
      "approval_credential_generation_mismatch",
      "Continue with the original bound credential generation before execution.",
      request=request,
    )

  async def execute_admitted_binding(
    self,
    admitted: Any,
    *,
    abort_event: Any,
    on_executed_prepared_call: Any,
  ) -> Any:
    _ = admitted, abort_event, on_executed_prepared_call
    raise RuntimeError(
      f"unmaterializable parked capability bind {self._parked_bind.model_key!r} cannot execute admitted binding"
    )

class _MissingParkedBindExecutor:
  """Refuse replay when the exact approval park cannot be restored."""

  def __init__(self, dispatcher: Any) -> None:
    self._dispatcher = dispatcher

  async def admit_approved_binding(self, **_kwargs: Any) -> Any:
    return None, self._dispatcher._approved_binding_error(
      "not_restorable",
      "The exact approval park and its capability bind cannot be restored.",
    )

  async def execute_admitted_binding(self, *_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("a missing approval park cannot execute")

class RunnerHooksLifecycleMixin:
  if TYPE_CHECKING:
    _aggregator: _UsageAggregator
    _agent_session_log: AgentSessionLog | None
    _auth_config: Dict[str, Any]
    _billing_mode: BillingMode
    _dispatcher: AgentRunnerDispatcher
    _channel: str | None
    _context_surface_records: Callable[[], List[Dict[str, Any]]]
    _full_session_id: str
    _gateway_session: GatewaySession | None
    _role: str
    _log: EventLog
    _on_before_stream_complete: (
      Callable[..., Awaitable[None] | None] | None
    )
    _on_late_usage_event: (
      Callable[[UsageEvent], Awaitable[None] | None] | None
    )
    _on_metric: Callable[[str, int], None] | None
    _on_session_summary: (
      Callable[[SessionUsageSummary], Awaitable[None] | None] | None
    )
    _on_tool_result: (
      Callable[
        [ToolResultContext],
        Awaitable[List[Dict[str, Any]] | None] | List[Dict[str, Any]] | None,
      ]
      | None
    )
    _on_tool_timing: Callable[..., None] | None
    _on_tool_timing_accepts_context_surfaces: bool
    _on_tool_timing_accepts_user_id: bool
    _on_usage: Callable[[UsageEvent], Awaitable[None] | None] | None
    _capability_execution: BoundCapabilityExecution
    _provider: ModelProvider
    _parent_turn_id: str | None
    _rate_table_version: str
    _request_id: str
    _sid: str
    _summary_emitted: bool
    _model_fallback_hop: ModelFallbackHop | None
    _usage_ledger_dlq_path: Path
    _usage_user_id: str

  async def _call_on_tool_result(self, ctx: ToolResultContext) -> List[Dict[str, Any]]:
    return await _runner_attr(self, "_call_tool_result_hook", _call_tool_result_hook)(
      self._on_tool_result,
      ctx,
      log_session_id=getattr(self, "_sid", getattr(self, "_full_session_id", "")),
      logger=log,
    )

  async def _call_on_before_stream_complete(self, terminal_event: Dict[str, Any] | None = None) -> None:
    if self._on_before_stream_complete is None:
      return
    await _runner_attr(self, "_call_before_stream_complete_hook", _call_before_stream_complete_hook)(
      self._on_before_stream_complete,
      self._log,
      terminal_event,
      log_session_id=getattr(self, "_sid", getattr(self, "_full_session_id", "")),
      logger=log,
    )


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
    _runner_attr(self, "_call_tool_timing_hook", _call_tool_timing_hook)(
      self._on_tool_timing,
      accepts_user_id=self._on_tool_timing_accepts_user_id,
      accepts_context_surfaces=self._on_tool_timing_accepts_context_surfaces,
      accepts_tool_call_id=getattr(self, "_on_tool_timing_accepts_tool_call_id", False),
      accepts_request_id=getattr(self, "_on_tool_timing_accepts_request_id", False),
      session_id=self._full_session_id,
      log_session_id=self._sid,
      user_id=self._usage_user_id,
      context_surfaces=self._context_surface_records(),
      tool_call_id=tool_call_id,
      request_id=request_id,
      tool_name=tool_name,
      server=server,
      duration_ms=duration_ms,
      is_error=is_error,
      result_bytes=result_bytes,
      logger=log,
    )

  def _call_metric(self, name: str, value: int = 1) -> None:
    _runner_attr(self, "_call_metric_hook", _call_metric_hook)(
      self._on_metric,
      name=name,
      value=value,
      log_session_id=self._sid,
      logger=log,
    )

  def _apply_refreshed_auth_config(
    self,
    config: Dict[str, Any],
    refreshed: Dict[str, Any] | None,
    *,
    failure: ProviderCredentialFailure | None = None,
  ) -> bool:
    execution = getattr(self, "_capability_execution", None)
    if not isinstance(execution, BoundCapabilityExecution):
      raise RuntimeError(
        "credential refresh requires an immutable capability execution"
      )
    execution.validate()
    active_config = dict(self._auth_config)
    if getattr(self, "_billing_mode", None):
      active_config["billing_mode"] = self._billing_mode
    if getattr(self, "_rate_table_version", None):
      active_config["rate_table_version"] = self._rate_table_version
    refreshed_execution = rebind_refreshed_credential(
      execution,
      active_config,
      refreshed,
      merge=_merge_refreshed_auth_config,
      failure=failure,
    )
    if refreshed_execution is None:
      return False
    self._install_capability_execution(config, refreshed_execution)
    return True

  def _credential_session_id(self) -> str | None:
    """Share affinity across resume and compaction, but not across child runs."""
    session_id = prepare_session_id(self._full_session_id)
    if session_id is None or self._role == "sub_agent":
      return session_id
    return conversation_id(
      self._gateway_session,
      log_path=self._agent_session_log.path if self._agent_session_log is not None else None,
      session_id=session_id,
    )

  async def _prepare_credential(self, config: Dict[str, Any]) -> bool:
    """Let the bound provider choose the credential at an episode boundary.

    Runs before the first request, a model-fallback rebuild and compaction.
    Same-model transient retries keep their binding; rotation already selected
    fresh material and does not prepare again. Returned material rebinds through
    the rotation owner (`_apply_refreshed_auth_config`); None leaves the config
    and client as they are. A disconnected runner prepares nothing. The session
    identity is the durable conversation's for roots, the child's full id for
    sub-agents, and None for the stateless sentinel.
    """
    if getattr(self, "_disconnected", False):
      return False
    refreshed = await self._provider.prepare_credential(
      self._auth_config,
      model=self._capability_execution.bind.upstream_model,
      session_id=self._credential_session_id(),
    )
    if not refreshed:
      return False
    return self._apply_refreshed_auth_config(config, refreshed)

  def _install_capability_execution(
    self,
    config: Dict[str, Any],
    execution: BoundCapabilityExecution,
  ) -> None:
    """Make a rebound execution the runner's and its dispatcher's.

    Credential rotation and a model-fallback hop both land here: the request
    config, provider adapter, secret boundary and tool-capture bind all follow
    the one execution for the remaining attempts.
    """
    run_config = normalized_run_config(
      execution.auth_config,
      upstream_model=execution.bind.upstream_model,
      effort=execution.bind.effort,
    )
    self._dispatcher.replace_capability_bind(
      execution
      if execution.bind.credential_principal != self._capability_execution.bind.credential_principal
      else execution.bind
    )
    config.clear()
    config.update(run_config)
    self._auth_config.clear()
    self._auth_config.update(execution.auth_config)
    self._provider = execution.provider
    self._capability_execution = execution
    current_boundary = getattr(self, "_secret_boundary", None)
    self._secret_boundary = (
      current_boundary.extended_for_capability_execution(
        execution
      )
      if isinstance(current_boundary, SecretBoundary)
      else SecretBoundary.from_capability_execution(execution)
    )
    bind_dispatcher_boundary = getattr(
      getattr(self, "_dispatcher", None),
      "bind_secret_boundary",
      None,
    )
    if callable(bind_dispatcher_boundary):
      bind_dispatcher_boundary(self._secret_boundary)


  async def _parked_capability_bind_from_log(
    self,
    approval_id: str,
    tool_call_id: str,
  ) -> tuple[bool, CapabilityBind | None]:
    """Recover a delegated ask's parked bind from its park in the source log.

    The park is the one awaiting-approval terminal naming ``approval_id``: none,
    or more than one, is not restorable, as is a bind it records that does not
    parse. A park written before parks recorded their bind carries none; it
    resumes as it did, on the bind of the assistant message that made the call,
    else on the runner's own bind (None). Returns ``(restorable, bind)``.
    """
    from .approval_continuation import ApprovalContinuationOwner

    executor = getattr(self, "_resume_approved_executor", None)
    continuation = executor.continuation if isinstance(executor, _ParentDecidedExecutor) else None
    raw_path = continuation.get("session_log_path") if isinstance(continuation, Mapping) else None
    # The predecessor's journal is read, never opened as a writer.
    source_log: AgentSessionLog | None = (
      AgentSessionLog(
        path=Path(raw_path.strip()),
        _create_active_on_open=False,
        _repair_manifest_on_open=False,
      )
      if isinstance(raw_path, str) and raw_path.strip()
      else getattr(self, "_agent_session_log", None)
    )
    if source_log is None:
      return False, None
    matches = []
    async for entry in source_log.iter_from():
      event = entry.event
      if (
        event.get("type") == "stream_complete"
        and event.get("terminal_disposition") == "awaiting_approval"
        and event.get("approval_id") == approval_id
      ):
        matches.append(event)
    if len(matches) != 1:
      return False, None
    if "capability_bind" not in matches[0]:
      return True, await ApprovalContinuationOwner.extract_pre_revision_parked_capability_bind(
        source_log, tool_call_id,
      )
    raw_bind = matches[0]["capability_bind"]
    if not isinstance(raw_bind, dict):
      return False, None
    try:
      return True, CapabilityBind.from_json(raw_bind)
    except (TypeError, ValueError):
      return False, None

  async def _restore_resume_approved_capability_execution(self) -> None:
    """Restore the parked capability execution before replaying an approved call."""
    from .approval_continuation import ApprovalContinuationOwner

    await ApprovalContinuationOwner.restore_runner_parked_capability_execution(
      self,
      unmaterializable_executor_cls=_UnmaterializableParkedBindExecutor,
    )
  @staticmethod
  def _usage_has_tokens(usage_totals: Dict[str, int]) -> bool:
    return _runner_module_attr("_usage_has_tokens", _usage_has_tokens)(usage_totals)

  @staticmethod
  def _usage_delta(before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
    return _runner_module_attr("_usage_delta", _usage_delta)(before, after)

  def _build_usage_event(self, *, model: str, usage_totals: _UsageTotals) -> UsageEvent:
    bind_receipt = usage_totals.get("capability_bind")
    serving_provider = self._provider
    if (
      isinstance(bind_receipt, dict)
      and bind_receipt.get("provider")
      and str(bind_receipt["provider"]) != getattr(self._provider, "name", None)
    ):
      adapter_id = str(bind_receipt.get("adapter") or "")
      provider_cls = installed_adapter_providers().get(adapter_id)
      if provider_cls is not None:
        serving_provider = provider_cls()
    if serving_provider is self._provider:
      cost = self._estimate_usage_cost(model, usage_totals)
    else:
      cost = _runner_attr(self, "_estimate_usage_cost", _estimate_usage_cost)(
        serving_provider, model, usage_totals,
      )
    # Fallback or failover can replace the provider mid-session; its pricing
    # table owns this event's version, not the identity captured at creation.
    rate_table = getattr(serving_provider, "_rate_table", None)
    provider_name = (
      str(bind_receipt["provider"])
      if isinstance(bind_receipt, dict) and bind_receipt.get("provider")
      else getattr(serving_provider, "name", None)
    )
    return _runner_attr(self, "_build_usage_event", _build_usage_event)(
      user_id=self._usage_user_id,
      session_id=self._full_session_id,
      request_id=self._request_id,
      parent_turn_id=self._parent_turn_id,
      timestamp=_runner_attr(self, "time", time).time(),
      model=model,
      provider_name=provider_name,
      usage_totals=usage_totals,
      cost_total=float(cost.total),
      rate_table_version=getattr(rate_table, "version", self._rate_table_version),
      billing_mode=self._billing_mode,
      channel=self._channel,
      selection_provenance=self._usage_selection_provenance(),
    )

  def _usage_selection_provenance(self) -> dict[str, Any] | None:
    """V3 provenance for this call, or None when the runner captured none."""
    context = self._dispatcher.capture_spawning_turn().context
    if context is None:
      return None
    provenance = context.selection_provenance
    if provenance is None:
      return None
    recorded = provenance.model_dump(mode="json")
    hop = self._model_fallback_hop
    reason = getattr(self, "_model_fallback_reason", None)
    if hop is not None and reason in ("usage_limit", "provider_outage", "credential_denied"):
      recorded["fallback"] = {
        "primary_model_key": hop.primary_model_key,
        "role": hop.role,
        "chain_index": hop.chain_index,
        "reason": reason,
      }
    else:
      recorded["fallback"] = None
    return recorded

  def set_spend_ceiling_usd(self, max_usd: float | None) -> None:
    """Configure a supported per-run dollar ceiling (allows a final closing answer before abort)."""
    if max_usd is not None and (isinstance(max_usd, bool) or float(max_usd) <= 0.0):
      raise ValueError("max_usd must be a positive number or None")
    self._spend_ceiling_usd: float | None = float(max_usd) if max_usd is not None else None
    self._spend_ceiling_spent_usd: float = 0.0
    self._spend_ceiling_final_issued: bool = False

  async def _call_on_usage(
    self, usage_event: UsageEvent, *, usage_state: UsageState = "succeeded"
  ) -> None:
    cost_delta = float(getattr(usage_event, "cost_usd", 0.0) or 0.0)
    if cost_delta > 0.0:
      self._spend_ceiling_spent_usd = float(getattr(self, "_spend_ceiling_spent_usd", 0.0)) + cost_delta
    await _runner_attr(self, "_call_usage_event_hook", _call_usage_event_hook)(
      self._aggregator,
      usage_event,
      is_summary_emitted=lambda: self._summary_emitted,
      on_usage=self._on_usage,
      on_late_usage_event=self._on_late_usage_event,
      emit_metric=self._call_metric,
      dlq_path=self._usage_ledger_dlq_path,
      log_session_id=self._sid,
      logger=log,
      commercial_usage_producer=getattr(self, "_commercial_usage_producer", None),
      usage_state=usage_state,
    )

  async def _call_on_late_usage_event(self, usage_event: UsageEvent) -> None:
    await _runner_attr(self, "_call_late_usage_event_hook", _call_late_usage_event_hook)(
      self._on_late_usage_event,
      usage_event,
      log_session_id=self._sid,
      logger=log,
    )

  async def _call_on_session_summary(
    self,
    summary: SessionUsageSummary,
    *,
    reconciled: SessionUsageSummary | None = None,
  ) -> None:
    # Only the root run reconciles commercial usage, against the whole tree.
    await _runner_attr(self, "_call_session_summary_hook", _call_session_summary_hook)(
      self._on_session_summary,
      summary,
      log_session_id=self._sid,
      logger=log,
      commercial_usage_producer=(
        None
        if getattr(self, "_usage_parent", None) is not None
        else getattr(self, "_commercial_usage_producer", None)
      ),
      reconciled=reconciled,
      emit_metric=self._call_metric,
    )

  def _estimate_usage_cost(self, model: str, usage_totals: _UsageTotals):
    return _runner_attr(self, "_estimate_usage_cost", _estimate_usage_cost)(self._provider, model, usage_totals)
