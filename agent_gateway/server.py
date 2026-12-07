"""Generic FastAPI and SSE composition root for the agent gateway.

``create_gateway_app`` turns application-supplied auth, model policy, runtime
factories, and lifecycle hooks into the package's HTTP surface. Route modules
and ``control_plane/`` own endpoint implementations; ``AgentRunner`` and
``ToolDispatcher`` own model/tool execution. The embedding product remains the
authority for domain policy and resolved capabilities. See
``packages/agent-gateway/README.md``.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import functools
import logging
import os
import sys
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TYPE_CHECKING

from fastapi import APIRouter, Body, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from agent_workflow_contracts import OperationUnavailable

if TYPE_CHECKING:
  from .mcp_client import McpClientManager

from .auth import (
  ChannelMismatchError,
  CrossUserReuseError,
  MissingUserIdError,
  SessionDriverUserKeyMissing,
)
from .user_identity_mapping import StorageIdentityFinding
from .autonomous_runner import AutonomousRegistry
from .autonomous_capability_handoff import AutonomousLaunchAdmissionRefused
from .skills import SkillLoader
from .directory_control_skill_catalog import DirectoryControlSkillCatalog
from .skill_limits import (
  AutonomousSkillAdmissionPolicy,
  AutonomousSkillAdmissionPolicyResolver,
  SkillExecutionLimits,
)
from .control_plane import create_control_plane_router
from .control_plane.middleware import add_control_plane_version_header_middleware
from .control_plane.tool_settings import (
  tool_settings_store_unavailable_response,
  tool_settings_unreadable_response,
)
from .tool_settings_store import (
  ToolSettingsStoreUnavailable,
  ToolSettingsUnreadable,
)
from .control_plane.session import _resolve_control_identity
from hank_contracts.commercial_work import COMMERCIAL_CLAIM_HEADER, CommercialWorkStartError
from model_authority.binding import CapabilityResolutionError, eligible_model_choices
from model_authority.capabilities import GATEWAY_EXECUTED_CAPABILITY_IDS
from .event_log import EventLog, UserEventBus
from .approval_route import bind_session_approval_route
from .dispatcher_factory import GatewayDispatcherDeps
from .approvals import (
  ApprovalActionError,
  _record_vote_and_unblock,  # noqa: F401
  approval_ledger_unavailable_response,
  caller_kind_from_presence,
)
from .approvals import PendingApprovalBlocksSendError, pending_approvals_blocking_send
from .approval_store import (
  APPROVAL_STORE_UNAVAILABLE_ERRORS,
  ApprovalLedgerUnavailable,
  maintain_pending_loop,
)
from .gateway_info import (
  CONTRACT_CHAT_ATTACHMENTS_V1,
  CONTRACT_INVESTMENT_SELECTED_CONTENT_V1,
  package_health,
)
from .investment_capability_claim import (
  investment_capability_signing_available,
)
from hank_model_transport.user_runtime_credentials import (
  USER_RUNTIME_CREDENTIALS_FILE_ENV, load_user_runtime_credentials,
)
from .completion_reads import HandedEpochFacts, handed_epoch_from_bundle, read_edge_clock
from .runtime_placement import runtime_credential_files
from hank_model_transport.providers import (
  ModelProvider,
  installed_adapter_providers,
)
from .runner_introspection import exception_traceback_already_logged
from .session import (
  AuthManager,
  GatewaySession,
  SessionStore,
  SessionStream,
  SlotAttachedOutcome,
  SlotBusy,
  SlotLost,
  SlotRefused,
  SlotSpendRefused,
  bind_session_credentials,
  session_owner_user_id,
  init_context_run_attribution,
  PresentRunMustBeMapping,
)
from .undo_token_lifetime import (
  UndoTokenLifetimeRegistry,
  cancel_parked_approvals,
  conversation_id as undo_conversation_id,
  guard_root_continue,
  owner_id as undo_owner_id,
  observe_runner_results,
  create_undo_token_router,
)
from .ui_blocks_metrics import snapshot as ui_blocks_metrics_snapshot
from .launch_nonce_store import (
  launch_nonce_store_path,
  launch_nonce_store_row_count,
)

from . import server_chat_helpers as _server_chat_helpers  # noqa: F401 - dynamic streaming deps alias
from . import server_chat_control_routes as _server_chat_control_routes
from . import server_streaming as _server_streaming
from . import server_tool_routes as _server_tool_routes
from . import connection_ceremony as _connection_ceremony
from . import passkey_ceremony as _passkey_ceremony
from . import trade_decisions as _trade_decisions
from . import server_workflow_output_routes as _server_workflow_output_routes
from .decision_record import build_choice_card_decision_record
from .server_models import (  # noqa: F401
  SystemPrompt,
  BuildChatRuntime,
  BuildRunner,
  _AGENT_API_CLAIM_AUDIENCE,
  _STREAM_SUBSCRIBER_QUEUE_MAX,
  _STREAM_SUBSCRIBER_KEEPALIVE_SECONDS,
  _STREAM_SUBSCRIBER_DONE,
  ChatInitRequest,
  ChatInitResponse,
  ChatMessage,
  ChatRequest,
  ChatRecapRequest,
  ChatCancelRequest,
  ChatTodoPatchRequest,
  ChatTurnInputs,
  ChatTurnResult,
  PreparedChatTurn,
  CapabilityChoiceResponse,
  ToolResultRequest,
  ToolApprovalRequest,
  ChatRuntime,
  ModelPreferenceResponse,
  ModelPreferenceUpdate,
  ModelPresetResponse,
  ModelPresetUpdate,
  call_build_chat_runtime,
  RequestContext,
  GatewayServerConfig,
  MaterializedCredential,
  SessionResumeRefusalReason,
)
from .artifact_paths import autonomous_log_dir
from .server_artifact_helpers import (  # noqa: F401
  _normalize_prefix,
  _route_path,
  _default_control_skills_dir,
  _default_autonomous_api_dir,
  _resolve_compaction_trigger,
  _json_dumps,
  _artifact_auth_dependency,
  _normalize_request_user_id,
  _resolver_contract_payload,
  _error_payload,
)
from .server_chat_helpers import (  # noqa: F401
  _now_iso,
  _write_transcript,
  _write_transcript_async,
  _cleanup_old_transcripts,
  _compute_session_recap_payload,
  _compute_cumulative_session_recap_payload,
  _redact_tool_input_for_event,
  _cleanup_sessions_loop,
  _maybe_await,
  _close_turn_stream,
  finish_attached_turn,
  reserve_turn_with_settle_wait,
  bind_commercial_work_start_to_request,
  TurnAlreadyRunningError,
  turn_already_running_payload,
  chat_turn_end_state,
  _cancel_active_turn_runner,
  _cleanup_active_turn_on_expiry,
  shutdown_session_background_tasks,
  _event_for_wire,
  _resolve_schema_version,
  bind_init_capability_selections,
  build_capability_choices,
  user_key_service_unavailable_notice,
  _capability_execution_resolver_for_session,
  prepare_session_driver_turn,
  _dispatch_chat_turn,
  _init_approval_subsystem,
)


def _generic_skill_admission_policy_resolver(
  skills_dir: Path,
) -> AutonomousSkillAdmissionPolicyResolver:
  loader = SkillLoader(skills_dir)

  def resolve(skill_name: str) -> AutonomousSkillAdmissionPolicy:
    try:
      profile = loader.load(skill_name)
    except FileNotFoundError as exc:
      raise AutonomousLaunchAdmissionRefused.from_unavailable(
        OperationUnavailable(
          operation_name=skill_name,
          code="invalid_metadata",
          detail=str(exc),
        )
      ) from exc
    return AutonomousSkillAdmissionPolicy(
      skill_resume_allowed=(
        bool(profile.resumable)
        and profile.mutation_mode != "model_writer"
      ),
      execution_limits=SkillExecutionLimits(),
    )

  return resolve


(
  _pump_stream_subscriber,
  _register_stream_subscriber,
  _cleanup_stream_subscriber,
  _stream_subscriber_sse,
) = _server_streaming.bind_streaming_helpers(lambda: globals())


def _find_route_endpoint_by_name(routes: list[Any], route_name: str) -> Any:
  """Resolve an endpoint across eager and FastAPI 0.139 lazy router trees."""
  pending = list(routes)
  visited: set[int] = set()
  while pending:
    route = pending.pop()
    route_id = id(route)
    if route_id in visited:
      continue
    visited.add(route_id)
    if getattr(route, "name", None) == route_name:
      endpoint = getattr(route, "endpoint", None)
      if endpoint is not None:
        return endpoint
    original_router = getattr(route, "original_router", None)
    nested_routes = getattr(original_router, "routes", None)
    if nested_routes is not None:
      pending.extend(nested_routes)
  raise LookupError(f"Gateway route endpoint not found: {route_name}")


def _public_request_validation_errors(
  exc: RequestValidationError,
) -> list[dict[str, Any]]:
  """Return useful validation diagnostics without reflecting request values."""

  public_fields = ("type", "loc", "msg", "url")
  return [
    {
      field: error[field]
      for field in public_fields
      if field in error
    }
    for error in exc.errors()
  ]


async def _drain_shielded_lifecycle_task(
  task: asyncio.Task[Any],
) -> None:
  """Wait for lifecycle work despite repeated cancellation of its owner."""

  while True:
    try:
      await asyncio.shield(task)
      return
    except asyncio.CancelledError:
      if task.done():
        task.result()
        return


def _has_investment_selected_content_reader(
  mcp_client: McpClientManager | None,
) -> bool:
  """Project the optional Investment reader from the loaded MCP catalog."""

  if not investment_capability_signing_available():
    return False

  is_mcp_tool = getattr(mcp_client, "is_mcp_tool", None)
  get_server_for_tool = getattr(mcp_client, "get_server_for_tool", None)
  if not callable(is_mcp_tool) or not callable(get_server_for_tool):
    return False
  try:
    return bool(is_mcp_tool("get_investment_artifact")) and (
      get_server_for_tool("get_investment_artifact") == "idea-workbench-mcp"
    )
  except Exception:
    return False


class _CapabilityAdapterFamilyMismatch(ValueError):
  """Installed resolver returned a provider family the registry does not name.

  Wiring, not artifact data: startup still fails.  Distinct so the closure's
  observe-and-allow catch does not swallow it.
  """


def handed_epoch_from_environment(environ: Mapping[str, str]) -> HandedEpochFacts | None:
  """The epoch facts the placed runtime's bundle hands; None for an unplaced process."""
  bundle = load_user_runtime_credentials(environ)
  if bundle is None:
    return None
  # The edge clock file lies beside the bundle, in the placement root the bundle's path names.
  root = Path(environ[USER_RUNTIME_CREDENTIALS_FILE_ENV]).parent
  return handed_epoch_from_bundle(bundle, read_edge_clock(runtime_credential_files(root).edge_clock))


def create_gateway_app(config: GatewayServerConfig) -> FastAPI:
  """Create a FastAPI gateway application from explicit runtime configuration.

  The returned app exposes:

  - `POST {prefix}/chat/init`
  - `POST {prefix}/chat`
  - `POST {prefix}/chat/tool-result`
  - `POST {prefix}/chat/tool-approval`
  - `GET  {prefix}/approval-policy`
  - `PUT  {prefix}/approval-policy`
  - `POST {prefix}/control/session`
  - `GET  {prefix}/control/health`
  - `GET  {prefix}/control/runs`
  - `GET  {prefix}/control/runs/{run_id}`
  - `GET  {prefix}/control/runs/{run_id}/logs`
  - `POST {prefix}/control/runs/{run_id}/resume`
  - `GET  {prefix}/control/schedules`
  - `GET  {prefix}/control/schedules/{name}`
  - `GET  {prefix}/control/schedules/{name}/logs`
  - `POST {prefix}/control/schedules`
  - `PUT  {prefix}/control/schedules/{name}/enabled`
  - `DELETE {prefix}/control/schedules/{name}`
  - `GET  {prefix}/control/profiles`
  - `GET  {prefix}/control/skills`
  - `GET  {prefix}/control/skills/{name}`
  - `GET  {prefix}/health`

  `create_gateway_app()` is the extensibility point for production deployments.
  Unlike `create_agent()`, it does not assume Anthropic, a particular tool
  policy, or a particular runtime builder. You provide the `build_chat_runtime`
  callback and the server handles the HTTP, session, SSE, and approval loop.

  Args:
    config: `GatewayServerConfig` describing auth, routing, callbacks, and the
      runtime factory.

  Returns:
    A FastAPI application ready to serve the gateway HTTP API.
  """
  from hank_model_transport.policy_imports import configure_server_policy

  configure_server_policy(config.server_policy)
  build_chat_runtime = config.build_chat_runtime
  if build_chat_runtime is None:
    raise ValueError("GatewayServerConfig.build_chat_runtime is required")
  if (
    config.selected_content_admitter is not None
    and not callable(config.selected_content_admitter)
  ):
    raise TypeError("selected_content_admitter must be callable")
  if not isinstance(config.allow_service_credentials_for_interactive, bool):
    raise ValueError(
      "allow_service_credentials_for_interactive must be a bool"
    )
  model_registry = config.model_registry
  model_selection_policy = config.model_selection_policy
  if model_registry is None or model_selection_policy is None:
    raise ValueError("model_registry and model_selection_policy are required")
  if not str(config.tenant_id or "").strip():
    raise ValueError("tenant_id is required with model-selection authority")
  model_selection_policy.admit_registry(model_registry)

  # Adapter support comes from the installed adapters' own declarations, never
  # a hand-maintained table.  `installed_adapter_providers()` maps each
  # declared adapter id to the class implementing it.
  installed_providers = installed_adapter_providers()

  capability_adapter_cache: dict[str, ModelProvider] = {}
  configured_default_provider = config.default_provider
  if configured_default_provider is not None:
    configured_family = str(
      getattr(configured_default_provider, "name", "") or ""
    ).strip().lower()
    if configured_family == "agent-sdk":
      configured_family = "anthropic"
    default_adapter = next(
      (
        adapter_id
        for adapter_id, provider_class in installed_providers.items()
        if (
          (support := provider_class.adapter_route_support()) is not None
          and support.provider == configured_family
        )
      ),
      None,
    )
    if default_adapter is not None:
      capability_adapter_cache[default_adapter] = configured_default_provider
  log = logging.getLogger(config.log_name)

  def _resolve_capability_adapter(adapter_id: str) -> ModelProvider:
    normalized_adapter = str(adapter_id or "").strip()
    provider = capability_adapter_cache.get(normalized_adapter)
    # Explicitly injected implementations — a configured `default_provider`
    # (already cached) or anything a deployment-supplied
    # `capability_adapter_resolver` returns — are vouched for by that trusted
    # configuration.  Only implementations the built-in factory constructs
    # from installed declarations are closure-checked against them below.
    deployment_vouched = provider is not None
    if provider is None:
      if config.capability_adapter_resolver is not None:
        provider = config.capability_adapter_resolver(normalized_adapter)
        deployment_vouched = True
      else:
        factory = installed_providers.get(normalized_adapter)
        if factory is None:
          raise ValueError(
            f"no installed capability adapter for {normalized_adapter!r}"
          )
        provider = factory()
    expected_providers = {
      entry.provider
      for entry in model_registry.models.values()
      if entry.adapter == normalized_adapter
    }
    resolved_family = str(getattr(provider, "name", "") or "").strip().lower()
    if resolved_family == "agent-sdk":
      resolved_family = "anthropic"
    if expected_providers != {resolved_family}:
      raise _CapabilityAdapterFamilyMismatch(
        f"capability adapter {normalized_adapter!r} returned provider "
        f"{resolved_family!r}; expected {sorted(expected_providers)}"
      )

    # On the built-in path the installed class must declare this adapter id.
    # A gateway-executed entry whose profile or route that declaration does
    # not cover is logged and left for selection to skip
    # (``provider_unavailable``); the adapter still resolves for the entries
    # it does declare.  Deployment-vouched implementations skip this check.
    if not deployment_vouched:
      declaration = provider.adapter_route_support()
      if declaration is None:
        raise ValueError(
          f"capability adapter {normalized_adapter!r} declares no protocol support"
        )
      if declaration.adapter != normalized_adapter:
        raise ValueError(
          f"capability adapter {normalized_adapter!r} resolved an "
          f"implementation declaring {declaration.adapter!r}"
        )
      for entry in model_registry.models.values():
        if entry.adapter != normalized_adapter:
          continue
        if not (set(entry.capabilities) & GATEWAY_EXECUTED_CAPABILITY_IDS):
          continue
        if not declaration.supports(entry):
          log.warning(
            "registry entry %r requires protocol profile %r on route %r, which "
            "installed adapter %r does not declare; selection skips it",
            entry.key,
            entry.protocol_profile,
            entry.route,
            normalized_adapter,
          )
    capability_adapter_cache[normalized_adapter] = provider
    return provider

  # Observe installed adapters against the configured registry.  An entry
  # whose adapter is not installed, or whose installed adapter does not
  # declare its profile and route, is logged and skipped at selection
  # (``provider_unavailable``) — the artifact deploys ahead of this process's
  # code, so that fact is not a startup failure.  A resolver that returns the
  # wrong provider family is wiring and still fails startup.  Entries serving
  # only externally-executed capabilities are excluded by designation; they
  # are facts for their own processes.
  for adapter_id in sorted({
    entry.adapter
    for entry in model_registry.models.values()
    if set(entry.capabilities) & GATEWAY_EXECUTED_CAPABILITY_IDS
  }):
    try:
      _resolve_capability_adapter(adapter_id)
    except _CapabilityAdapterFamilyMismatch:
      raise
    except (LookupError, ValueError) as exc:
      log.warning(
        "capability adapter %r is unavailable in this process (%s); "
        "its entries are skipped at selection",
        adapter_id,
        exc,
      )

  auth = config.auth_manager or AuthManager(
    secret=config.jwt_secret,
    valid_keys=config.valid_api_keys,
    session_store=SessionStore(ttl=config.session_ttl),
  )
  from .callback_bearer_registration import build_callback_bearer_registrar

  auth.bind_tool_callback_registrar(build_callback_bearer_registrar(os.environ))
  from .control_plane.runs import cleanup_control_chat_tasks
  from .control_plane.batches import BatchTaskRegistry

  transcript_dir = Path(config.transcript_dir) if config.transcript_dir is not None else None
  if transcript_dir is not None:
    transcript_dir.mkdir(parents=True, exist_ok=True)

  async def _write_session_gc_recap_on_expiry(session: GatewaySession) -> None:
    attached = session.active_turn
    if attached is not None:
      try:
        await _cancel_active_turn_runner(attached)
      except Exception:
        log.warning("session_recap GC cancel failed for %s", session.session_id, exc_info=True)
    replayable = session.replayable_turn()
    if replayable is None:
      return
    try:
      if not replayable.event_log.entries:
        return
      recap_payload = _compute_session_recap_payload(session, replayable, trigger="session_gc")
      await _write_transcript_async(
        transcript_dir,
        session.session_id,
        recap_payload,
        user_id=session.user_id,
        channel=session.channel,
      )
    except Exception:
      log.warning("session_recap GC write failed for %s", session.session_id, exc_info=True)

  def _finalize_event_run_on_expiry(session: GatewaySession) -> None:
    bus = getattr(app.state, "user_event_bus", None)
    finalize = getattr(bus, "finalize", None)
    if callable(finalize):
      owner = session_owner_user_id(session, required=False)
      if owner:
        finalize(owner, session.session_id, incarnation=session.incarnation)

  from .code_execution import cleanup_code_execution

  auth.session_store.add_on_expiry(_write_session_gc_recap_on_expiry)
  auth.session_store.add_on_expiry(_cleanup_active_turn_on_expiry)
  auth.session_store.add_on_expiry(cleanup_control_chat_tasks)
  auth.session_store.add_on_expiry(_finalize_event_run_on_expiry)
  auth.session_store.add_on_final_expiry(cleanup_code_execution)
  route_prefix = _normalize_prefix(config.prefix)

  @asynccontextmanager
  async def lifespan(app: FastAPI):
    # The product host installs its root hook on app.state after this app is built;
    # guard whatever it installed so a closed conversation cannot be cold-restored.
    continuation_owner = getattr(app.state, "approval_continuation_owner", None)
    raw_root_hook = app.state.root_continue_hook
    if raw_root_hook is None and continuation_owner is not None:
      raw_root_hook = continuation_owner.root_driver
    app.state.root_continue_hook = guard_root_continue(
      raw_root_hook, app, config.tenant_id,
    )
    if continuation_owner is not None:
      continuation_owner.root_driver = app.state.root_continue_hook
    cleanup_task = asyncio.create_task(
      _cleanup_sessions_loop(
        auth.session_store,
        transcript_dir=transcript_dir,
        transcript_retention_days=config.transcript_retention_days,
      )
    )
    approval_maintenance_task: asyncio.Task[Any] | None = None
    retention_task: asyncio.Task[Any] | None = None

    async def _retention_loop() -> None:
      sweeper = config.retention_sweeper
      if sweeper is None:
        return
      interval = max(60.0, float(getattr(sweeper, "interval_seconds", 6 * 3600)))
      while True:
        try:
          await asyncio.to_thread(sweeper.sweep)
        except asyncio.CancelledError:
          raise
        except Exception:
          log.warning("durable-artifact retention sweep refused or failed", exc_info=True)
        await asyncio.sleep(interval)

    if config.retention_sweeper is not None:
      retention_task = asyncio.create_task(_retention_loop())
    config_started = False
    schedule_start_attempted = False
    approval_delivery_start_attempted = False
    primary_failure: BaseException | None = None

    def record_failure(
      phase: str,
      failure: BaseException,
    ) -> None:
      nonlocal primary_failure
      if primary_failure is None:
        primary_failure = failure
        return
      try:
        primary_failure.add_note(
          f"Additional gateway teardown failure in {phase}: "
          f"{type(failure).__name__}: {failure}"
        )
      except AttributeError:
        pass
      log.error(
        "Additional gateway teardown failure in %s",
        phase,
        exc_info=(
          type(failure),
          failure,
          failure.__traceback__,
        ),
      )

    async def cleanup_phase(
      phase: str,
      cleanup: Any,
    ) -> None:
      try:
        await cleanup()
      except BaseException as exc:
        record_failure(phase, exc)

    async def _drain_active_turns_on_shutdown() -> None:
      # Cancel and await every live turn's runner and every session-owned
      # background child while the MCP client is still up, so each reaches
      # `_finalize_run` / `_shutdown_background_tasks` and writes its summary row.
      for session in list(auth.session_store.sessions.values()):
        active_turn = session.active_turn
        if active_turn is not None and active_turn.is_running:
          try:
            await _cancel_active_turn_runner(active_turn)
            finish_attached_turn(session, active_turn)
          except Exception:
            log.warning(
              "active turn shutdown drain failed for %s",
              session.session_id,
              exc_info=True,
            )
        try:
          await shutdown_session_background_tasks(
            session,
            app_state=app.state,
            was_cancelled=True,
          )
        except Exception:
          log.warning(
            "session background task shutdown drain failed for %s",
            session.session_id,
            exc_info=True,
          )

    async def _drain_code_execution_on_shutdown() -> None:
      for session in list(auth.session_store.sessions.values()):
        try:
          await cleanup_code_execution(session)
        except Exception:
          log.warning(
            "code execution shutdown cleanup failed for %s",
            session.session_id,
            exc_info=True,
          )

    async def teardown() -> None:
      await cleanup_phase(
        "active session turns",
        _drain_active_turns_on_shutdown,
      )
      await cleanup_phase(
        "session code execution",
        _drain_code_execution_on_shutdown,
      )
      if config_started:
        await cleanup_phase(
          "configured shutdown",
          lambda: _maybe_await(config.on_shutdown),
        )

      maintenance_tasks = [
        cleanup_task,
        *([approval_maintenance_task] if approval_maintenance_task is not None else []),
        *([retention_task] if retention_task is not None else []),
      ]
      for maintenance_task in maintenance_tasks:
        maintenance_task.cancel()

      agent_schedule_runner = getattr(
        app.state,
        "agent_run_schedule_runner",
        None,
      )
      if (
        schedule_start_attempted
        and agent_schedule_runner is not None
      ):
        await cleanup_phase(
          "agent schedule runner",
          agent_schedule_runner.shutdown,
        )
      approval_delivery_coordinator = getattr(
        app.state,
        "autonomous_approval_delivery_coordinator",
        None,
      )
      if (
        approval_delivery_start_attempted
        and approval_delivery_coordinator is not None
      ):
        await cleanup_phase(
          "autonomous approval delivery coordinator",
          approval_delivery_coordinator.shutdown,
        )
      subprocess_registry = getattr(
        app.state,
        "subprocess_registry",
        None,
      )
      if subprocess_registry is not None:
        await cleanup_phase(
          "autonomous subprocess registry",
          subprocess_registry.shutdown,
        )
      batch_task_registry = getattr(
        app.state,
        "batch_task_registry",
        None,
      )
      if batch_task_registry is not None:
        await cleanup_phase(
          "batch task registry",
          lambda: batch_task_registry.shutdown(
            app_state=app.state
          ),
        )
      maintenance_results = await asyncio.gather(
        *maintenance_tasks,
        return_exceptions=True,
      )
      for index, result in enumerate(maintenance_results):
        if (
          isinstance(result, BaseException)
          and not isinstance(result, asyncio.CancelledError)
        ):
          record_failure(
            f"maintenance task {index}",
            result,
          )
      user_event_bus = getattr(
        app.state,
        "user_event_bus",
        None,
      )
      if user_event_bus is not None:
        await cleanup_phase(
          "user event bus",
          user_event_bus.shutdown,
        )
      seen_custody_stores: set[int] = set()
      for candidate_store in (
        custodial_approval_store,
        getattr(app.state, "gateway_approval_store", None),
      ):
        if candidate_store is None or id(candidate_store) in seen_custody_stores:
          continue
        seen_custody_stores.add(id(candidate_store))
        close_custody = getattr(candidate_store, "close_custody", None)
        if callable(close_custody):
          close_custody()

    custodial_approval_store: Any = None
    try:
      custodial_approval_store = getattr(app.state, "gateway_approval_store", None)
      acquire_custody = getattr(custodial_approval_store, "acquire_custody", None)
      if callable(acquire_custody):
        acquire_custody()
      if not app.state.gateway_approval_remote:
        approval_maintenance_task = asyncio.create_task(
          maintain_pending_loop(app.state.gateway_approval_store)
        )
      await _maybe_await(config.on_startup)
      config_started = True
      # Before any vote is served: an ask whose run ended has no process to
      # answer, so the approval owner closes it with the run's terminal reason.
      await app.state.subprocess_registry.close_pending_approvals_of_terminal_runs()
      approval_delivery_coordinator = getattr(
        app.state,
        "autonomous_approval_delivery_coordinator",
        None,
      )
      if approval_delivery_coordinator is not None:
        approval_delivery_start_attempted = True
        approval_delivery_coordinator.start()
      agent_schedule_runner = getattr(app.state, "agent_run_schedule_runner", None)
      if agent_schedule_runner is not None:
        schedule_start_attempted = True
        agent_schedule_runner.start()
      yield
    except BaseException as exc:
      primary_failure = exc
    finally:
      teardown_task = asyncio.create_task(teardown())
      try:
        await asyncio.shield(teardown_task)
      except asyncio.CancelledError as exc:
        record_failure("lifespan teardown cancellation", exc)
        try:
          await _drain_shielded_lifecycle_task(
            teardown_task
          )
        except BaseException as teardown_exc:
          record_failure(
            "lifespan teardown task",
            teardown_exc,
          )
      except BaseException as exc:
        record_failure("lifespan teardown task", exc)
    if primary_failure is not None:
      raise primary_failure.with_traceback(
        primary_failure.__traceback__
      )

  app = FastAPI(lifespan=lifespan)

  @app.exception_handler(RequestValidationError)
  async def _sanitize_request_validation_error(
    _request: Request,
    exc: RequestValidationError,
  ):
    if any(
      "capability_selections" in error.get("loc", ())
      for error in exc.errors()
    ):
      return JSONResponse(
        {
          "error_code": "capability_selection_invalid",
          "message": (
            "capability_selections must map capability IDs to strict "
            "model/effort selections"
          ),
        },
        status_code=422,
      )
    sensitive_error_types = {
      "commercial_bearer_material_forbidden",
    }
    if any(error.get("type") in sensitive_error_types for error in exc.errors()):
      return JSONResponse(
        {
          "error": "commercial_bearer_material_in_body",
          "message": "Commercial bearer material is accepted only in dedicated headers.",
        },
        status_code=422,
      )
    return JSONResponse(
      status_code=422,
      content={
        "detail": jsonable_encoder(_public_request_validation_errors(exc)),
      },
    )

  app.state.auth = auth
  app.state.gateway_config = config
  dispatcher_deps: GatewayDispatcherDeps | None = None
  async def _build_chat_runtime_for_dispatch(
    session: GatewaySession,
    request: ChatRequest,
    channel: str | None,
    auth_manager: AuthManager | None,
    *,
    # The app-owned autonomous root below is authoritative.
    storage_root: Path | None = None,
  ) -> ChatRuntime:
    _ = auth_manager, storage_root
    if dispatcher_deps is not None:
      session._gateway_dispatcher_deps = dispatcher_deps
    runtime = await call_build_chat_runtime(
      build_chat_runtime,
      session=session,
      request=request,
      channel=channel,
      auth_manager=auth,
      storage_root=app.state.autonomous_storage_root,
    )
    runtime.purpose = session.purpose
    observe_runner_results(runtime, session, app.state.undo_token_lifetimes)
    return runtime

  setattr(_build_chat_runtime_for_dispatch, "_gateway_auth_manager", auth)
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_user_event_bus_getter",
    lambda: getattr(app.state, "user_event_bus", None),
  )
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_model_registry",
    model_registry,
  )
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_model_selection_policy",
    model_selection_policy,
  )
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_service_provider_handles",
    dict(config.service_provider_handles),
  )
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_service_auth_config_resolver",
    config.service_auth_config_resolver,
  )
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_capability_adapter_resolver",
    _resolve_capability_adapter,
  )
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_model_preference_store",
    config.model_preference_store,
  )
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_tenant_id",
    config.tenant_id,
  )
  setattr(_build_chat_runtime_for_dispatch, "_gateway_channel_profile_allowlist", config.channel_profile_allowlist)
  setattr(_build_chat_runtime_for_dispatch, "_gateway_log", log)
  setattr(
    _build_chat_runtime_for_dispatch,
    "_gateway_selected_content_admitter",
    config.selected_content_admitter,
  )
  app.state.gateway_build_chat_runtime = _build_chat_runtime_for_dispatch
  app.state.user_event_bus = UserEventBus()
  app.state.channel_profile_allowlist = config.channel_profile_allowlist
  app.state.control_profile_names_provider = config.control_profile_names_provider
  app.state.approval_continuation_owner = config.approval_continuation_owner
  app.state.root_continue_hook = config.root_continue_hook
  app.state.workflow_continue_hook = config.workflow_continue_hook
  app.state.child_continue_hook = config.child_continue_hook
  _init_approval_subsystem(app, config)
  dispatcher_deps = GatewayDispatcherDeps(
    mcp_client=config.mcp_client,
    approval_store=app.state.gateway_approval_store,
    approval_policy=app.state.gateway_approval_policy,
    mcp_meta_inject_servers=(
      config.mcp_meta_inject_servers or frozenset()
    ),
    tool_registration_catalog=config.tool_registration_catalog,
    tool_policy_implementations=config.tool_policy_implementations,
    redaction_context_factory=config.redaction_context_factory,
    tool_settings_store_for=config.tool_settings_store_for,
  )
  app.state.gateway_dispatcher_deps = dispatcher_deps
  app.state.gateway_claim_signing_authority = (
    config.claim_signing_authority
  )
  app.state.gateway_skill_application = config.skill_application
  autonomous_storage_root = autonomous_log_dir()
  if (
    config.control_skill_catalog is not None
    and config.control_skills_dir is not None
  ):
    raise ValueError(
      "control_skill_catalog and control_skills_dir are mutually exclusive"
    )
  control_skills_root: Path | None = None
  if config.control_skill_catalog is not None:
    control_skill_catalog = config.control_skill_catalog
  else:
    control_skills_root = (
      config.control_skills_dir or _default_control_skills_dir()
    )
    control_skill_catalog = DirectoryControlSkillCatalog(
      control_skills_root
    )
  autonomous_skill_admission_policy_resolver = (
    config.autonomous_skill_admission_policy_resolver
  )
  if autonomous_skill_admission_policy_resolver is None:
    if control_skills_root is None:
      control_skills_root = _default_control_skills_dir()
    autonomous_skill_admission_policy_resolver = (
      _generic_skill_admission_policy_resolver(control_skills_root)
    )

  app.state.autonomous_storage_root = autonomous_storage_root
  app.state.commercial_gateway_runtime = None
  app.state.commercial_resume_verifier = None
  app.state.subprocess_registry = AutonomousRegistry(
    api_dir=(
      config.autonomous_api_dir
      if config.autonomous_api_dir is not None
      else _default_autonomous_api_dir()
    ),
    tenant_id=config.tenant_id,
    identity_resolver=config.identity_resolver,
    mcp_user_key_lookup=config.mcp_user_key_lookup,
    python_executable=os.getenv("AGENT_GATEWAY_AUTONOMOUS_PYTHON", "").strip() or sys.executable,
    log_dir=autonomous_storage_root,
    max_running=int(os.getenv("AGENT_GATEWAY_AUTONOMOUS_MAX_RUNNING", "2") or "2"),
    approval_store=app.state.gateway_approval_store,
    approval_policy=app.state.gateway_approval_policy,
    service_provider_handles=config.service_provider_handles,
    autonomous_capability_binding_resolver=(
      config.autonomous_capability_binding_resolver
    ),
    autonomous_selection_policy=config.autonomous_selection_policy,
    autonomous_skill_admission_policy_resolver=(
      autonomous_skill_admission_policy_resolver
    ),
    autonomous_launch_prewarm=config.autonomous_launch_prewarm,
    jobs_store_path=config.jobs_store_path,
    claim_signing_authority=config.claim_signing_authority,
    handed_epoch=handed_epoch_from_environment(os.environ),
    autonomous_session_token_issuer=auth.issue_autonomous_session_token,
    autonomous_session_expirer=auth.expire_autonomous_session,
    app_state=app.state,
  )
  app.state.undo_token_lifetimes = UndoTokenLifetimeRegistry(
    app.state.subprocess_registry._log_dir / "workbook-undo.sqlite3"
  )
  from .control_plane.autonomous_approval_drainer import (
    AutonomousApprovalDeliveryCoordinator,
  )

  app.state.autonomous_approval_delivery_coordinator = (
    AutonomousApprovalDeliveryCoordinator(
      store=app.state.gateway_approval_store,
      registry=app.state.subprocess_registry,
      app_state=app.state,
    )
  )
  from .control_plane.schedules import (
    AgentRunScheduleRunner,
    ScheduleStoreUnreadableError,
    agent_run_schedule_users_root,
    schedule_store_for,
  )
  from .model_preferences import StoredPreferenceError

  app.state.agent_run_schedule_store_for = functools.cache(schedule_store_for)
  app.state.agent_run_schedule_runner = AgentRunScheduleRunner(
    store_for=app.state.agent_run_schedule_store_for,
    users_root=agent_run_schedule_users_root(),
    autonomous_registry=app.state.subprocess_registry,
    approval_store=app.state.gateway_approval_store,
    user_event_bus_factory=lambda: getattr(app.state, "user_event_bus", None),
  )

  @app.exception_handler(ScheduleStoreUnreadableError)
  async def _schedule_store_unreadable_handler(
    _request: Request,
    exc: ScheduleStoreUnreadableError,
  ) -> JSONResponse:
    return JSONResponse(
      status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
      content={
        "error": "schedule_store_unreadable",
        "message": str(exc),
      },
    )

  @app.exception_handler(ApprovalLedgerUnavailable)
  async def _approval_ledger_unavailable_handler(
    _request: Request,
    exc: ApprovalLedgerUnavailable,
  ) -> JSONResponse:
    # A door that does not catch the store's refusal still answers it by name.
    return approval_ledger_unavailable_response(exc)

  @app.exception_handler(ToolSettingsUnreadable)
  async def _tool_settings_unreadable_handler(
    _request: Request,
    exc: ToolSettingsUnreadable,
  ) -> JSONResponse:
    return tool_settings_unreadable_response(exc)

  @app.exception_handler(ToolSettingsStoreUnavailable)
  async def _tool_settings_store_unavailable_handler(
    _request: Request,
    exc: ToolSettingsStoreUnavailable,
  ) -> JSONResponse:
    return tool_settings_store_unavailable_response(exc)

  @app.exception_handler(TurnAlreadyRunningError)
  async def _turn_already_running_handler(
    _request: Request,
    exc: TurnAlreadyRunningError,
  ) -> JSONResponse:
    return JSONResponse(turn_already_running_payload(exc.session_id), status_code=exc.status_code)

  def _stored_preference_refusal(
    exc: StoredPreferenceError,
    *,
    session_token: str | None = None,
    expires_at: int | None = None,
  ) -> JSONResponse:
    # A mistyped stored row is data corruption in the caller's own saved
    # selection (or the firm's): name the column and the call that removes it.
    # `chat/init` has already created the session the repair call needs, so it
    # hands back that session's token with the refusal, and the session's
    # expiry as a 200 states it, so an edge that routes the token bounds it the
    # same way; every other caller already holds one.
    retry = f"retry POST {_route_path(route_prefix, '/chat/init')}"
    bearer = (
      " with the session_token in this response as the Bearer token"
      if session_token is not None
      else ""
    )
    if exc.scope == "preference":
      next_call = (
        f"DELETE {_route_path(route_prefix, f'/model-preferences/{exc.capability_id}')}"
        f"{bearer} (or PUT a new selection there), then {retry}"
      )
    elif exc.scope == "user_preset":
      next_call = (
        f"DELETE {_route_path(route_prefix, '/model-presets/self')}"
        f"{bearer} (or PUT a published preset there), then {retry}"
      )
    else:
      next_call = (
        "no caller route edits a firm preset: the deployment operator must "
        f"correct or delete that firm_model_presets row, then {retry}"
      )
    content: dict[str, Any] = {
      "error_code": "stored_model_preference_invalid",
      "scope": exc.scope,
      "column": exc.column,
      "message": str(exc),
      "next_call": next_call,
    }
    headers: dict[str, str] = {}
    if session_token is not None:
      content["session_token"] = session_token
      content["expires_at"] = expires_at
      headers["Cache-Control"] = "private, no-store"
    return JSONResponse(
      status_code=status.HTTP_409_CONFLICT,
      content=content,
      headers=headers,
    )

  @app.exception_handler(StoredPreferenceError)
  async def _stored_preference_handler(
    _request: Request,
    exc: StoredPreferenceError,
  ) -> JSONResponse:
    return _stored_preference_refusal(exc)

  app.state.batch_task_registry = BatchTaskRegistry()
  app.state.batch_backend = config.batch_backend
  control_prefix = _route_path(route_prefix, "/control")
  add_control_plane_version_header_middleware(
    app,
    path_prefixes={control_prefix, "/control"},
  )

  app.add_middleware(
    CORSMiddleware,
    allow_origins=list(config.cors_origins),
    allow_credentials=False,
    allow_methods=list(config.cors_allow_methods),
    allow_headers=list(config.cors_allow_headers),
  )
  router = APIRouter(prefix=route_prefix)

  def _relay_chat_init(
    payload: ChatInitRequest,
    response: Response,
    relay_identity: Mapping[str, Any],
  ) -> ChatInitResponse | JSONResponse:
    """Sign in the IBKR relay's own key: a `relay` session and nothing a chat session carries.

    The key is in the relay set only (`AuthManager.relay_identity`), so it is no `valid_keys` member
    and no resolver key. The session is the row's identity at role `invite` with no capabilities, no
    model entitlements, no credential binding, no approval route and no resumed or forked log; its
    only reader is `AuthManager.verify_relay_token`.
    """
    claimed = payload.context.get("channel") if isinstance(payload.context, dict) else None
    claimed_channel = claimed.strip().lower() if isinstance(claimed, str) else None
    if claimed_channel != "relay":
      return JSONResponse(
        {
          "error": "channel_mismatch",
          "message": (
            f"context.channel={claimed_channel!r} does not match key channel='relay'. "
            "A relay key must claim context.channel='relay'."
          ),
        },
        status_code=401,
      )
    if payload.resume_session_id is not None or payload.fork_from_session_id is not None:
      return JSONResponse(
        {"error": "session_resume_refused", "reason": "relay_key"}, status_code=409,
      )
    try:
      schema_version = _resolve_schema_version(payload.schema_version)
    except HTTPException as exc:
      return JSONResponse({"error": "unsupported_schema_version", "message": str(exc.detail)}, status_code=exc.status_code)
    user_id = str(relay_identity["slug"])
    try:
      identity = _resolve_control_identity(
        user_id=user_id,
        risk_user_id=int(relay_identity["risk_user_id"]),
        user_email=str(relay_identity["email"]),
        role="invite",
        channel="relay",
        identity_resolver=config.identity_resolver,
      )
    except (ValueError, SystemExit) as exc:
      status, error_payload = _resolver_contract_payload(str(exc), user_id=user_id)
      return JSONResponse(error_payload, status_code=status)
    try:
      session = auth.session_store.create_session(
        api_key_hash=AuthManager.hash_api_key(payload.api_key),
        user_id=user_id,
        user_email=identity.user_email,
        risk_user_id=identity.risk_user_id,
        role="invite",
        kind="relay",
        schema_version=schema_version,
        owner_user_id=identity.owner_user_id,
        raw_user_id=identity.raw_user_id,
        user_slug=identity.user_slug,
        user_aliases=tuple(str(alias) for alias in identity.aliases),
        identity_status=str(identity.identity_status),
      )
    except StorageIdentityFinding as exc:
      status, error_payload = _resolver_contract_payload(str(exc), user_id=user_id)
      return JSONResponse(error_payload, status_code=status)
    session.channel = "relay"
    session.caller_kind = caller_kind_from_presence(signed_in_person=False)
    token = auth.issue_token(session)
    log.info("Relay session created: %s", session.session_id)
    response.headers["Cache-Control"] = "private, no-store"
    return ChatInitResponse(
      user_id=user_id,
      session_token=token,
      session_id=session.session_id,
      expires_at=session.expires_at,
      schema_version=session.schema_version,
      capability_choices={},
    )

  @router.post("/chat/init", response_model=ChatInitResponse)
  async def chat_init(
    payload: ChatInitRequest,
    response: Response,
    request: Request,
  ) -> ChatInitResponse | JSONResponse:
    # The relay set is asked before `validate_api_key`: a relay key is in no `valid_keys` set.
    relay_identity = auth.relay_identity(payload.api_key)
    if relay_identity is not None:
      return _relay_chat_init(payload, response, relay_identity)
    auth.validate_api_key(payload.api_key)
    # A present malformed run is refused before any session is expired or
    # created, so a 422 leaves an idle prior session active and creates none.
    try:
      run_attribution = init_context_run_attribution(payload.context)
    except PresentRunMustBeMapping as exc:
      raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
      return JSONResponse(
        {"error": "invalid_run_attribution", "message": str(exc)},
        status_code=422,
      )
    try:
      schema_version = _resolve_schema_version(payload.schema_version)
    except HTTPException as exc:
      return JSONResponse({"error": "unsupported_schema_version", "message": str(exc.detail)}, status_code=exc.status_code)
    resolver = config.credentials_resolver
    try:
      resolved_user_id = (
        payload.user_id
        if resolver is None and config.identity_resolver is None
        else _normalize_request_user_id(payload.user_id)
      )
    except MissingUserIdError as exc:
      status, error_payload = _error_payload(exc)
      return JSONResponse(error_payload, status_code=status)
    resolved_user_email = (
      payload.user_email.strip() if isinstance(payload.user_email, str) else payload.user_email
    )
    if resolved_user_email == "":
      resolved_user_email = None

    resolved_auth_config: dict[str, Any] | None = None
    resolved_channel: str | None = None
    resolved_risk_user_id: int = 0
    resolved_role: str = "invite"
    resolved_capabilities: frozenset[str] = frozenset()
    resolved_model_entitled_capabilities: frozenset[str] = frozenset()
    resolved_unknown_model_entitled_capabilities: frozenset[str] = frozenset()
    resolved_model_entitled_keys: frozenset[str] = frozenset()
    resolved_enrolled_user_key_providers: frozenset[str] = frozenset()
    resolved_unavailable_user_key_providers: frozenset[str] = frozenset()
    resolved_credential_principal = None
    resolved_allow_service_for_interactive = (
      config.allow_service_credentials_for_interactive
    )
    metered_pending: SessionDriverUserKeyMissing | None = None
    commercial_gate = config.commercial_work_start_gate
    claimed_init_channel: str | None = None
    if isinstance(payload.context, dict):
      raw_claim = payload.context.get("channel")
      if isinstance(raw_claim, str) and raw_claim.strip():
        claimed_init_channel = raw_claim.strip().lower()
    resolved_signed_in_person = False
    resolved_sign_in_method = None
    resolved_signed_in_at = None
    if resolver is not None:
      try:
        result = await resolver(payload.api_key, payload)
      except SessionDriverUserKeyMissing as exc:
        # Keyless session driver: only a commercial claim the turn gate's own
        # verifier accepts below opens the session, and it opens with no
        # credential. Without a claim this is the ordinary start refusal.
        if (
          commercial_gate is None
          or not commercial_gate.enabled
          or COMMERCIAL_CLAIM_HEADER not in request.headers
        ):
          status, error_payload = _error_payload(exc, user_id=resolved_user_id)
          return JSONResponse(error_payload, status_code=status)
        metered_pending = exc
        result = exc.pending
      except Exception as exc:
        status, error_payload = _error_payload(exc, user_id=resolved_user_id)
        return JSONResponse(error_payload, status_code=status)
      try:
        resolved_user_id = _normalize_request_user_id(result.user_id)
      except MissingUserIdError as exc:
        status, error_payload = _error_payload(exc)
        return JSONResponse(error_payload, status_code=status)
      if resolved_user_id is None:
        status, error_payload = _error_payload(
          MissingUserIdError("credential resolver must return user_id.")
        )
        return JSONResponse(error_payload, status_code=status)
      resolved_channel = result.channel
      resolved_signed_in_person = result.signed_in_person
      resolved_sign_in_method = result.sign_in_method
      resolved_signed_in_at = result.signed_in_at
      resolved_user_email = result.user_email or resolved_user_email
      try:
        resolved_risk_user_id = int(result.risk_user_id) if result.risk_user_id is not None else 0
      except (TypeError, ValueError):
        resolved_risk_user_id = 0
      if resolved_risk_user_id <= 0:
        status, error_payload = _resolver_contract_payload(
          "credential resolver must return a positive risk_user_id.",
          user_id=resolved_user_id,
        )
        return JSONResponse(error_payload, status_code=status)
      if result.role not in {"owner", "invite"}:
        status, error_payload = _resolver_contract_payload(
          "credential resolver must return role='owner' or role='invite'.",
          user_id=resolved_user_id,
        )
        return JSONResponse(error_payload, status_code=status)
      resolved_role = result.role
      resolved_capabilities = result.capabilities
      resolved_model_entitled_capabilities = result.model_entitled_capabilities
      resolved_unknown_model_entitled_capabilities = (
        result.unknown_model_entitled_capabilities
      )
      resolved_model_entitled_keys = result.model_entitled_keys
      resolved_enrolled_user_key_providers = result.enrolled_user_key_providers
      resolved_unavailable_user_key_providers = result.unavailable_user_key_providers
      resolved_auth_config = result.auth_config.to_dict()
      resolved_credential_principal = result.credential_principal
      resolved_allow_service_for_interactive = (
        result.allow_service_for_interactive
      )
      if (
        claimed_init_channel is not None
        and resolved_channel is not None
        and claimed_init_channel != resolved_channel
      ):
        status, error_payload = _error_payload(
          ChannelMismatchError(
            f"context.channel={claimed_init_channel!r} does not match key channel={resolved_channel!r}. "
            "The API key is bound to a specific channel; the request must claim the same channel."
          ),
          user_id=resolved_user_id,
        )
        return JSONResponse(error_payload, status_code=status)
    elif resolved_user_id is None:
      status, error_payload = _error_payload(
        MissingUserIdError("user_id is required in /chat/init when no credentials resolver is configured.")
      )
      return JSONResponse(error_payload, status_code=status)

    try:
      identity = _resolve_control_identity(
        user_id=resolved_user_id,
        risk_user_id=resolved_risk_user_id,
        user_email=resolved_user_email,
        role=resolved_role,
        channel=resolved_channel,
        identity_resolver=config.identity_resolver,
      )
    except (ValueError, SystemExit) as exc:
      status, error_payload = _resolver_contract_payload(str(exc), user_id=resolved_user_id)
      return JSONResponse(error_payload, status_code=status)
    if metered_pending is not None and commercial_gate is not None:
      try:
        metered_claim = commercial_gate.verify_session_claim(
          request.headers, owner_user_id=str(identity.owner_user_id or ""),
        )
      except CommercialWorkStartError as exc:
        log.warning("Metered-pending session start refused | code=%s", exc.code)
        return JSONResponse({"error": exc.code, "message": str(exc)}, status_code=exc.status_code)
      if metered_claim is None:
        status, error_payload = _error_payload(metered_pending, user_id=resolved_user_id)
        return JSONResponse(error_payload, status_code=status)

    api_key_hash = AuthManager.hash_api_key(payload.api_key)
    resume_log_path: Path | None = None
    fork_source_log_path: Path | None = None
    presented_log_session_id = (
      payload.resume_session_id
      if payload.resume_session_id is not None
      else payload.fork_from_session_id
    )
    reattach_session: GatewaySession | None = None
    session: GatewaySession | None = None
    async with AsyncExitStack() as resume_stack:
      if presented_log_session_id is not None:
        # Resolve the log, then hold the per-log resume lock across the
        # live-session check, prior-session expiry hook wait, and new-session
        # binding so two concurrent resumes of one log cannot both bind.
        resume_resolver = config.session_resume_resolver
        resume_outcome: Path | SessionResumeRefusalReason = (
          resume_resolver(
            resume_session_id=presented_log_session_id,
            user_id=resolved_user_id,
            channel=resolved_channel,
            api_key_hash=api_key_hash,
          )
          if resume_resolver is not None
          else "not_found"
        )
        if not isinstance(resume_outcome, Path):
          return JSONResponse(
            {"error": "session_resume_refused", "reason": resume_outcome},
            status_code=409,
          )
        if payload.resume_session_id is not None:
          await resume_stack.enter_async_context(
            auth.session_store.hold_log_resume(resume_outcome)
          )
          prior_session = auth.session_store.live_session_bound_to_log(
            resume_outcome
          )
          if prior_session is not None:
            # The resolver proved this log is the caller's (same user and api
            # key), so the session holding it is the caller's own: a turn still
            # answering keeps it; an idle one is retired as the new one binds,
            # so two live sessions never hold one log.
            if prior_session.turn_phase() != "idle":
              if payload.attach_if_in_use:
                reattach_session = prior_session
              else:
                # Strict single-writer callers (`attach_if_in_use=False`) cannot
                # resume onto an answering turn; the turn ends through /chat/cancel.
                return JSONResponse(
                  {
                    "error": "session_resume_refused",
                    "reason": "in_use",
                    "in_use_session_id": prior_session.session_id,
                    "next_call": {
                      "method": "POST",
                      "path": "/chat/cancel",
                      "body": {"session_id": prior_session.session_id},
                    },
                  },
                  status_code=409,
                )
            else:
              auth.session_store.expire_session(prior_session.session_id)
              await prior_session.await_expiry_hooks_done()
          if reattach_session is None:
            resume_log_path = resume_outcome
        else:
          # A fork only reads the caller's log as its starting history, so the
          # session holding that log keeps it, idle or answering.
          fork_source_log_path = resume_outcome

      if reattach_session is None:
        try:
          session = auth.session_store.create_session(
            api_key_hash=api_key_hash,
            user_id=resolved_user_id,
            user_email=identity.user_email,
            risk_user_id=identity.risk_user_id,
            role=resolved_role,
            capabilities=resolved_capabilities,
            model_entitled_capabilities=resolved_model_entitled_capabilities,
            model_entitled_keys=resolved_model_entitled_keys,
            enrolled_user_key_providers=resolved_enrolled_user_key_providers,
            unavailable_user_key_providers=resolved_unavailable_user_key_providers,
            kind="chat",
            auth_config=resolved_auth_config,
            schema_version=schema_version,
            owner_user_id=identity.owner_user_id,
            raw_user_id=identity.raw_user_id,
            user_slug=identity.user_slug,
            user_aliases=tuple(str(alias) for alias in identity.aliases),
            identity_status=str(identity.identity_status),
            tenant_id=config.tenant_id,
            allow_service_for_interactive=resolved_allow_service_for_interactive,
          )
        except StorageIdentityFinding as exc:
          status, error_payload = _resolver_contract_payload(str(exc), user_id=resolved_user_id)
          return JSONResponse(error_payload, status_code=status)
        session.resume_log_path = resume_log_path
        session.resumed_from_session_id = (
          payload.resume_session_id if resume_log_path is not None else None
        )
        session.fork_source_log_path = fork_source_log_path

    if reattach_session is not None:
      # Interactive panes re-attach to their own running turn instead of
      # polling on 409 in_use: mint a fresh bearer bound to reattach_session
      # without expiring it or interrupting the active turn.
      await _connection_ceremony.bind_terminal_connection(
        request,
        reattach_session,
        app_state=app.state,
        claimed_channel=claimed_init_channel,
        context=payload.context if isinstance(payload.context, Mapping) else None,
      )
      token = auth.issue_token(reattach_session)
      try:
        capability_choices = build_capability_choices(
          session=reattach_session,
          build_chat_runtime=app.state.gateway_build_chat_runtime,
        )
      except StoredPreferenceError as exc:
        return _stored_preference_refusal(
          exc, session_token=token, expires_at=reattach_session.expires_at,
        )
      raw_rf_id = (
        payload.context.get("research_file_id")
        if isinstance(payload.context, dict)
        else None
      )
      try:
        attach_snapshot = await _server_chat_control_routes.build_conversation_snapshot(
          reattach_session,
          app_state=app.state,
          research_file_id=raw_rf_id if isinstance(raw_rf_id, int) else None,
          turn_end_state=chat_turn_end_state,
        )
      except APPROVAL_STORE_UNAVAILABLE_ERRORS:
        attach_snapshot = None
      log.info(
        "Session re-attached mid-turn: %s (resumed from %s)",
        reattach_session.session_id,
        payload.resume_session_id,
      )
      response.headers["Cache-Control"] = "private, no-store"
      return ChatInitResponse(
        user_id=resolved_user_id,
        session_token=token,
        unknown_model_entitled_capabilities=sorted(
          resolved_unknown_model_entitled_capabilities
        ),
        session_id=reattach_session.session_id,
        expires_at=reattach_session.expires_at,
        schema_version=reattach_session.schema_version,
        capability_choices=capability_choices,
        resumed_from_session_id=(
          reattach_session.resumed_from_session_id or payload.resume_session_id
        ),
        forked_from_session_id=None,
        snapshot=attach_snapshot,
      )
    assert session is not None
    session.channel = resolved_channel
    # Parsed above, before this session or a prior one was touched. Recorded
    # beside `channel` on the attach event, never part of resume ownership.
    session.run_attribution = run_attribution
    # Who this session is for is minted here, positively: a human client channel
    # or an agent program; a product door that needs the caller's kind reads it
    # and refuses a session no door classified. (`purpose` is the turn's context
    # purpose, rewritten per /api/chat turn; this is a different fact.) The person's
    # presence decides (`signed_in_person`; a key is access only). With no credentials
    # resolver there is one shared key and no presence to read: `resolved_signed_in_person`
    # stays False and the session is an agent's, as at the control session door.
    session.caller_kind = caller_kind_from_presence(signed_in_person=resolved_signed_in_person)
    session.signed_in_person = resolved_signed_in_person
    session.sign_in_method = resolved_sign_in_method
    session.signed_in_at = resolved_signed_in_at
    if metered_pending is not None:
      session.metered_pending_provider = metered_pending.provider
    if app.state.undo_token_lifetimes.is_closed(
      owner=undo_owner_id(session), conversation=undo_conversation_id(session),
    ):
      auth.session_store.expire_session(session.session_id)
      return JSONResponse(
        {"error": "session_resume_refused", "reason": "not_found"},
        status_code=409,
      )
    session.is_public = resolved_channel == "public"
    bind_session_approval_route(
      session,
      app.state.gateway_approval_store,
      app.state.gateway_approval_policy,
    )
    await _connection_ceremony.bind_terminal_connection(
      request,
      session,
      app_state=app.state,
      claimed_channel=claimed_init_channel,
      context=payload.context if isinstance(payload.context, Mapping) else None,
    )
    try:
      if config.on_session_created is not None:
        await asyncio.to_thread(config.on_session_created, session, payload.api_key, payload)
      if (
        session.session_credential_handle is None
        and resolved_credential_principal is not None
        and config.tenant_id is not None
      ):
        bind_session_credentials(
          session,
          tenant_id=config.tenant_id,
          credential_principal=resolved_credential_principal,
          allow_service_for_interactive=(
            resolved_allow_service_for_interactive
          ),
        )
      await asyncio.to_thread(
        bind_init_capability_selections,
        session=session,
        selections=payload.capability_selections,
        model_preset=payload.model_preset,
        build_chat_runtime=app.state.gateway_build_chat_runtime,
      )
    except CapabilityResolutionError as exc:
      auth.session_store.expire_session(session.session_id)
      return JSONResponse(
        {
          **exc.to_error(),
          "message": str(exc),
        },
        status_code=422,
      )
    except Exception:
      auth.session_store.expire_session(session.session_id)
      raise
    token = auth.issue_token(session)
    try:
      capability_choices = build_capability_choices(
        session=session,
        build_chat_runtime=app.state.gateway_build_chat_runtime,
      )
    except StoredPreferenceError as exc:
      return _stored_preference_refusal(
        exc, session_token=token, expires_at=session.expires_at,
      )
    log.info(
      "Session created: %s%s",
      session.session_id,
      (
        f" (resumed from {payload.resume_session_id})"
        if resume_log_path is not None
        else f" (forked from {payload.fork_from_session_id})"
        if fork_source_log_path is not None
        else ""
      ),
    )
    response.headers["Cache-Control"] = "private, no-store"
    app.state.undo_token_lifetimes.attach_session(
      owner=undo_owner_id(session), session_id=session.session_id,
      conversation=undo_conversation_id(session),
    )
    raw_rf_id = (
      payload.context.get("research_file_id")
      if isinstance(payload.context, dict)
      else None
    )
    try:
      init_snapshot = await _server_chat_control_routes.build_conversation_snapshot(
        session,
        app_state=app.state,
        research_file_id=raw_rf_id if isinstance(raw_rf_id, int) else None,
        turn_end_state=chat_turn_end_state,
      )
    except APPROVAL_STORE_UNAVAILABLE_ERRORS:
      init_snapshot = None
    return ChatInitResponse(
      user_id=resolved_user_id,
      session_token=token,
      unknown_model_entitled_capabilities=sorted(
        resolved_unknown_model_entitled_capabilities
      ),
      session_id=session.session_id,
      expires_at=session.expires_at,
      schema_version=session.schema_version,
      capability_choices=capability_choices,
      resumed_from_session_id=session.resumed_from_session_id,
      forked_from_session_id=(
        payload.fork_from_session_id if fork_source_log_path is not None else None
      ),
      snapshot=init_snapshot,
    )

  def _model_preference_session(request: Request) -> GatewaySession:
    token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
    session, _claims = auth.verify_token_with_payload(token)
    return session

  @router.get("/capability-choices/session.driver", response_model=None)
  async def get_session_driver_choices(request: Request, response: Response) -> CapabilityChoiceResponse | JSONResponse:
    """Read current choices without replacing the session that owns a parked turn."""
    session = _model_preference_session(request)
    try:
      choices = build_capability_choices(
        session=session, build_chat_runtime=app.state.gateway_build_chat_runtime,
      )
    except StoredPreferenceError as exc:
      return _stored_preference_refusal(exc)
    response.headers["Cache-Control"] = "private, no-store"
    return choices["session.driver"]

  def _require_model_selection_capability(capability_id: str) -> str:
    normalized_capability = str(capability_id or "").strip()
    if model_selection_policy.capabilities.get(normalized_capability) is None:
      raise HTTPException(
        status_code=422,
        detail=f"no model-selection policy exists for {normalized_capability!r}",
      )
    return normalized_capability

  @router.put(
    "/model-preferences/{capability_id}",
    response_model=ModelPreferenceResponse,
  )
  async def put_model_preference(
    capability_id: str,
    request: Request,
    body: ModelPreferenceUpdate,
  ) -> ModelPreferenceResponse | JSONResponse:
    session = _model_preference_session(request)
    store = config.model_preference_store
    if store is None:
      raise HTTPException(status_code=503, detail="model preference store is unavailable")
    normalized_capability = _require_model_selection_capability(capability_id)
    resolver = _capability_execution_resolver_for_session(
      session=session,
      build_chat_runtime=app.state.gateway_build_chat_runtime,
    )
    unavailable = user_key_service_unavailable_notice(
      session, resolver, normalized_capability, body.model_key,
    )
    if unavailable is not None:
      return JSONResponse(
        {
          "error_code": "credential_unavailable",
          "reason": unavailable.reason,
          "capability_id": normalized_capability,
          "model_key": body.model_key,
          "message": unavailable.message,
        },
        status_code=422,
      )
    choices = {
      choice.key: choice
      for choice in eligible_model_choices(
        normalized_capability,
        registry=resolver.registry,
        selection_policy=resolver.selection_policy,
        auth=resolver.auth_context,
      )
    }
    # The observed catalog revision is concurrency context, not authority: a
    # still-eligible key is accepted after a harmless refresh, while a key or
    # effort that no longer resolves under the current catalog names the
    # stale revision so the client refreshes choices (plan §6.C/§8).
    stale_catalog = (
      body.catalog_revision is not None
      and body.catalog_revision != resolver.registry.revision
    )

    def _stale_catalog_response() -> JSONResponse:
      return JSONResponse(
        {
          "error_code": "capability_catalog_stale",
          "capability_id": normalized_capability,
          "model_key": body.model_key,
          "catalog_revision": resolver.registry.revision,
          "eligible_model_keys": sorted(choices),
          "message": (
            "The preference was made against a stale catalog revision and no "
            "longer resolves; refresh eligible choices and select again."
          ),
        },
        status_code=422,
      )

    choice = choices.get(body.model_key)
    if choice is None:
      if stale_catalog:
        return _stale_catalog_response()
      return JSONResponse(
        {
          "error_code": "capability_model_unavailable",
          "capability_id": normalized_capability,
          "model_key": body.model_key,
          "eligible_model_keys": sorted(choices),
          "message": "The requested saved preference is not session-eligible.",
        },
        status_code=422,
      )
    effort = body.effort or choice.default_effort
    if effort not in choice.supported_efforts:
      if stale_catalog:
        return _stale_catalog_response()
      return JSONResponse(
        {
          "error_code": "capability_effort_unsupported",
          "capability_id": normalized_capability,
          "model_key": body.model_key,
          "supported_efforts": list(choice.supported_efforts),
          "message": "The requested saved effort is not supported.",
        },
        status_code=422,
      )
    stored = store.put(
      tenant_id=resolver.auth_context.tenant_id,
      actor_id=resolver.auth_context.actor_id,
      capability_id=normalized_capability,
      model_key=body.model_key,
      effort=effort,
    )
    return ModelPreferenceResponse(
      capability=normalized_capability,
      model_key=stored.model_key,
      effort=stored.effort,
    )

  @router.delete(
    "/model-preferences/{capability_id}",
    response_model=ModelPreferenceResponse,
  )
  async def delete_model_preference(
    capability_id: str,
    request: Request,
  ) -> ModelPreferenceResponse:
    session = _model_preference_session(request)
    store = config.model_preference_store
    if store is None:
      raise HTTPException(status_code=503, detail="model preference store is unavailable")
    normalized_capability = _require_model_selection_capability(capability_id)
    resolver = _capability_execution_resolver_for_session(
      session=session,
      build_chat_runtime=app.state.gateway_build_chat_runtime,
    )
    store.delete(
      tenant_id=resolver.auth_context.tenant_id,
      actor_id=resolver.auth_context.actor_id,
      capability_id=normalized_capability,
    )
    return ModelPreferenceResponse(
      capability=normalized_capability,
      model_key=None,
      effort=None,
    )

  @router.put("/model-presets/self", response_model=ModelPresetResponse)
  async def put_model_preset(
    request: Request,
    body: ModelPresetUpdate,
  ) -> ModelPresetResponse | JSONResponse:
    session = _model_preference_session(request)
    store = config.model_preference_store
    if store is None:
      raise HTTPException(status_code=503, detail="model preference store is unavailable")
    known_preset_names = store.known_preset_names
    if body.name not in known_preset_names:
      return JSONResponse(
        {
          "error_code": "model_preset_unknown",
          "name": body.name,
          "policy_revision": model_selection_policy.revision,
          "known_preset_names": sorted(known_preset_names),
          "message": "The requested preset is not published by model-selection policy.",
        },
        status_code=422,
      )
    resolver = _capability_execution_resolver_for_session(
      session=session,
      build_chat_runtime=app.state.gateway_build_chat_runtime,
    )
    stored = store.put_user_preset(
      tenant_id=resolver.auth_context.tenant_id,
      actor_id=resolver.auth_context.actor_id,
      name=body.name,
      policy_revision=model_selection_policy.revision,
    )
    return ModelPresetResponse(
      name=stored.name,
      policy_revision=stored.policy_revision,
      updated_at=stored.updated_at,
      known_preset_names=sorted(known_preset_names),
    )

  @router.get("/model-presets/self", response_model=ModelPresetResponse)
  async def get_model_preset(request: Request) -> ModelPresetResponse:
    session = _model_preference_session(request)
    store = config.model_preference_store
    if store is None:
      raise HTTPException(status_code=503, detail="model preference store is unavailable")
    resolver = _capability_execution_resolver_for_session(
      session=session,
      build_chat_runtime=app.state.gateway_build_chat_runtime,
    )
    stored = store.get_user_preset(
      tenant_id=resolver.auth_context.tenant_id,
      actor_id=resolver.auth_context.actor_id,
    )
    return ModelPresetResponse(
      name=stored.name if stored is not None else None,
      policy_revision=stored.policy_revision if stored is not None else None,
      updated_at=stored.updated_at if stored is not None else None,
      known_preset_names=sorted(store.known_preset_names),
    )

  @router.delete("/model-presets/self", response_model=ModelPresetResponse)
  async def delete_model_preset(request: Request) -> ModelPresetResponse:
    session = _model_preference_session(request)
    store = config.model_preference_store
    if store is None:
      raise HTTPException(status_code=503, detail="model preference store is unavailable")
    resolver = _capability_execution_resolver_for_session(
      session=session,
      build_chat_runtime=app.state.gateway_build_chat_runtime,
    )
    store.delete_user_preset(
      tenant_id=resolver.auth_context.tenant_id,
      actor_id=resolver.auth_context.actor_id,
    )
    return ModelPresetResponse(
      name=None, policy_revision=None, updated_at=None,
      known_preset_names=sorted(store.known_preset_names),
    )

  @router.post("/chat", response_model=None)
  async def chat_stream(
    request: Request,
    body: ChatRequest = Body(...),
  ) -> StreamingResponse | JSONResponse:
    token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
    if isinstance(body.user_id, str):
      try:
        body.user_id = _normalize_request_user_id(body.user_id)
      except MissingUserIdError as exc:
        status, error_payload = _error_payload(exc)
        return JSONResponse(error_payload, status_code=status)
    if isinstance(body.request_id, str):
      body.request_id = body.request_id.strip() or None
    session, claims = auth.verify_token_with_payload(token)
    if app.state.undo_token_lifetimes.is_closed(
      owner=undo_owner_id(session), conversation=undo_conversation_id(session),
    ):
      return JSONResponse({"error": "conversation_closed"}, status_code=409)
    jwt_user_id = str(claims.get("user_id") or session.user_id).strip()
    if not jwt_user_id:
      status, error_payload = _error_payload(MissingUserIdError(), session_id=session.session_id)
      return JSONResponse(error_payload, status_code=status)
    strict_mode = config.credentials_resolver is not None
    if body.user_id is not None and body.user_id != jwt_user_id:
      status, error_payload = _error_payload(
        CrossUserReuseError(
          f"Session for user '{jwt_user_id}' cannot be reused for user '{body.user_id}'. "
          "Create a separate gateway session per end user."
        ),
        session_id=session.session_id,
        session_user=jwt_user_id,
        request_user=body.user_id,
      )
      return JSONResponse(error_payload, status_code=status)
    if strict_mode:
      if body.user_id is None:
        status, error_payload = _error_payload(MissingUserIdError(), session_id=session.session_id)
        return JSONResponse(error_payload, status_code=status)
    body.user_id = body.user_id or jwt_user_id
    body.request_id = body.request_id or str(uuid.uuid4())
    if body.attachments and config.selected_content_admitter is None:
      return JSONResponse(
        {
          "error": "chat_attachments_unsupported",
          "message": "This gateway does not accept chat attachments.",
        },
        status_code=400,
      )
    if (
      body.investment_artifact_selection is not None
      and config.selected_content_admitter is None
    ):
      return JSONResponse(
        {
          "error": "investment_selected_content_unsupported",
          "message": "This gateway does not accept Investment selections.",
        },
        status_code=400,
      )
    # A control bearer is the owner's control-plane credential and owns no chat
    # transcript or runner; a chat run is started by POST /control/runs
    # kind=chat, which mints the chat session. This is the only path on which a
    # control session can reach turn dispatch (the control-run paths dispatch
    # chat-kind sessions only), checked before any commercial authorization is
    # consumed.
    if session.kind != "chat":
      return JSONResponse(
        {
          "error": "invalid_session_kind",
          "message": (
            "control sessions own no chat transcript; start a chat run with "
            "POST /control/runs kind=chat, which mints the chat session"
          ),
        },
        status_code=400,
      )
    raw_channel = (body.context or {}).get("channel")
    claimed_channel = raw_channel.strip().lower() if isinstance(raw_channel, str) else None
    channel = session.channel
    if channel is None:
      channel = claimed_channel
    elif claimed_channel and claimed_channel != channel:
      log.warning("Client claimed channel=%s; session bound to %s; using session", claimed_channel, channel)
    sid = session.session_id
    prepared_turn: PreparedChatTurn | None = None
    inputs = ChatTurnInputs(
      messages=list(body.messages),
      request_id=body.request_id,
      context=dict(body.context or {}),
      metadata=dict(body.metadata or {}),
      model_key=body.model_key,
      effort=body.effort,
      catalog_revision=body.catalog_revision,
      ui_blocks_contract=body.ui_blocks_contract,
      attachments=tuple(body.attachments),
      investment_artifact_selection=body.investment_artifact_selection,
    )
    if body.choice_card_selection is not None:
      selection = body.choice_card_selection
      choice_card_record = build_choice_card_decision_record(
        actor="human",
        decision_kind=selection.decision_kind,
        options=selection.options,
        hank_recommended_option_id=selection.hank_recommended_option_id,
        human_chosen_option_id=selection.human_chosen_option_id,
        chosen_note=selection.chosen_note,
        context=selection.context,
        ui_blocks_id=selection.ui_blocks_id,
        block_id=selection.block_id,
        run={"session_id": sid, "request_id": body.request_id},
      )
      if inputs.metadata is None:
        inputs.metadata = {}
      inputs.metadata["choice_card_decision_record"] = choice_card_record
    # Step 1: Reserve the single turn slot BEFORE slow preparation (and before
    # consuming any one-time commercial work authorization), waiting out a
    # settling prior turn up to the settle timeout.
    reserve_outcome = await reserve_turn_with_settle_wait(session, kind="chat")
    if isinstance(reserve_outcome, SlotRefused):
      return JSONResponse({"detail": "Session expired"}, status_code=401)
    if isinstance(reserve_outcome, SlotBusy):
      return JSONResponse(turn_already_running_payload(session.session_id), status_code=409)
    claim = reserve_outcome.claim
    handoff_to_runner = False
    commercial_gate = config.commercial_work_start_gate
    pending_work_start = None
    try:
      # Step 2: Under the held claim, make every refusal that spends nothing.
      pending_approvals = await pending_approvals_blocking_send(
        session=session, app_state=app.state,
      )
      if pending_approvals:
        return JSONResponse(
          PendingApprovalBlocksSendError(pending_approvals).to_payload(), status_code=409,
        )
      raw_purpose = (body.context or {}).get("purpose")
      session.purpose = (
        raw_purpose.strip().lower()
        if isinstance(raw_purpose, str) and raw_purpose.strip()
        else None
      )
      verified_commercial_claim = None
      if commercial_gate is not None:
        verified_commercial_claim = commercial_gate.verify_claim(
          request.headers,
          session=session,
        )
      metered_seat = (
        commercial_gate.metered_seat(
          verified_commercial_claim,
          session=session,
          request_id=(
            inputs.request_id.strip() if isinstance(inputs.request_id, str) else ""
          ),
        )
        if commercial_gate is not None
        else None
      )
      prepared_turn = await asyncio.to_thread(
        prepare_session_driver_turn,
        session,
        inputs,
        build_chat_runtime=app.state.gateway_build_chat_runtime,
        commercial_account_id=(
          verified_commercial_claim.claim.commercial_account_id
          if verified_commercial_claim is not None
          else None
        ),
        metered_seat=metered_seat,
      )
      if commercial_gate is not None:
        pending_work_start = commercial_gate.authorize_request(
          verified_commercial_claim,
          session=session,
          request=prepared_turn.request,
          channel=prepared_turn.channel,
          metered_seat=metered_seat,
        )

      headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
      }
      user_event_bus: UserEventBus = app.state.user_event_bus
      event_owner_user_id = session_owner_user_id(session)
      if TYPE_CHECKING:
        publish_event = user_event_bus.publish
      else:
        publish_event = getattr(user_event_bus, "publish", None)
      if not callable(publish_event):
        raise RuntimeError(
          "session event delivery bus does not implement its bound domain"
        )
      scoped_bus = isinstance(user_event_bus, UserEventBus)

      async def _on_chat_event(event: dict[str, Any]) -> None:
        event_dict = dict(event)
        event_dict.setdefault("run_id", sid)
        try:
          if scoped_bus:
            await user_event_bus.publish_scoped(
              user_id=event_owner_user_id,
              control_run_id=sid,
              event=event_dict,
              scope=claim.ref,
            )
          else:
            await publish_event(
              user_id=event_owner_user_id,
              control_run_id=sid,
              event=event_dict,
            )
        except Exception as exc:
          log.warning("UserEventBus publish failed for %s: %s", sid, exc)
        if config.on_event is not None:
          try:
            config.on_event(event_dict, sid)
          except Exception:
            pass

      # Step 3: Create the runner task gated on start_signal with a done
      # callback that owns finish_turn(claim) and close_turn(claim.ref).
      event_log = EventLog(session_id=sid, defer_terminal_close=True)
      active_turn = SessionStream(event_log=event_log, runner_task=None)
      start_signal = asyncio.Event()
      dispatch_task = asyncio.create_task(
        _dispatch_chat_turn(
          session,
          inputs,
          turn=active_turn,
          on_event=_on_chat_event,
          build_chat_runtime=app.state.gateway_build_chat_runtime,
          transcript_dir=transcript_dir,
          publish_lifecycle_events=True,
          prepared_turn=prepared_turn,
          required_event_delivery=False,
          start_signal=start_signal,
        )
      )
      active_turn.runner_task = dispatch_task

      def _on_runner_done(_task: asyncio.Task[Any]) -> None:
        try:
          session.finish_turn(claim, close_stream=_close_turn_stream)
        finally:
          close_turn = getattr(user_event_bus, "close_turn", None)
          if callable(close_turn):
            close_turn(event_owner_user_id, sid, claim.ref)

      dispatch_task.add_done_callback(_on_runner_done)
      handoff_to_runner = True

      # Step 4: In one event-loop step, attach (spending if commercial).
      # Any unexpected exception before start_signal.set() must synchronously
      # finish the claim and cancel the gated task so the slot never wedges.
      try:
        if commercial_gate is not None and pending_work_start is not None:
          attach_outcome = session.attach_turn_spending(
            claim,
            active_turn,
            lambda: commercial_gate.consume_outcome(pending_work_start),
          )
        else:
          attach_outcome = session.attach_turn(claim, active_turn)

        if not isinstance(attach_outcome, SlotAttachedOutcome):
          # Synchronous finish(claim) before cancel() so the slot is VACANT
          # before the HTTP response returns (done_callback is an idempotent no-op).
          session.finish_turn(claim, close_stream=_close_turn_stream)
          dispatch_task.cancel()
          if isinstance(attach_outcome, SlotLost):
            if attach_outcome.reason == "session_retired":
              return JSONResponse({"detail": "Session expired"}, status_code=401)
            return JSONResponse(turn_already_running_payload(session.session_id), status_code=409)
          assert isinstance(attach_outcome, SlotSpendRefused)
          log.warning(
            "Commercial work start rejected | session=%s | code=%s | outcome=%s",
            sid,
            attach_outcome.code,
            attach_outcome.kind,
          )
          return JSONResponse(
            {
              "error": attach_outcome.code,
              "message": attach_outcome.message,
              "spend_outcome": attach_outcome.kind,
            },
            status_code=attach_outcome.status_code,
          )

        open_turn = getattr(user_event_bus, "open_turn", None)
        if callable(open_turn):
          open_turn(event_owner_user_id, sid, claim.ref)
        if attach_outcome.context is not None:
          inputs.commercial_work_start = attach_outcome.context
          bind_commercial_work_start_to_request(prepared_turn.request, attach_outcome.context)
        start_signal.set()
      except BaseException:
        session.finish_turn(claim, close_stream=_close_turn_stream)
        dispatch_task.cancel()
        raise
    except CapabilityResolutionError as exc:
      return JSONResponse(
        {
          **exc.to_error(),
          "message": str(exc),
        },
        status_code=400,
      )
    except CommercialWorkStartError as exc:
      log.warning(
        "Commercial work start rejected | session=%s | code=%s",
        sid,
        exc.code,
      )
      return JSONResponse(
        {"error": exc.code, "message": str(exc)},
        status_code=exc.status_code,
      )
    except HTTPException as exc:
      return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    finally:
      if not handoff_to_runner:
        session.finish_turn(claim)

    subscriber = _register_stream_subscriber(
      active_turn,
      after_seq=0,
      client_label="post",
    )

    async def finalize_dispatch_task() -> None:
      try:
        await dispatch_task
      except asyncio.CancelledError:
        pass
      except Exception as exc:
        log.warning(
          "chat turn dispatch failed for %s: %s",
          sid,
          exc,
          exc_info=None if exception_traceback_already_logged(exc) else exc,
        )

    asyncio.create_task(finalize_dispatch_task())

    cleanup_complete = False
    cleanup_lock = asyncio.Lock()

    async def response_cleanup() -> None:
      nonlocal cleanup_complete
      async with cleanup_lock:
        if cleanup_complete:
          return
        await _cleanup_stream_subscriber(active_turn, subscriber.subscriber_id)
        cleanup_complete = True

    async def event_generator():
      try:
        async for chunk in _stream_subscriber_sse(
          session=session,
          active_turn=active_turn,
          subscriber=subscriber,
          transcript_dir=transcript_dir,
          channel=channel,
          write_transcript=True,
          log=log,
        ):
          yield chunk
      finally:
        await response_cleanup()

    return StreamingResponse(event_generator(), headers=headers, background=BackgroundTask(response_cleanup))

  async def _append_todo_snapshot_event(session: Any, event: dict) -> None:
    """Persist the accepted checklist change to the session's durable log."""
    log = getattr(session, "agent_session_log", None)
    if log is not None:
      await log.append(event)

  def _emit_todo_snapshot_event(session: Any, event: dict) -> None:
    """Push the same event onto the session's live event log so clients see it."""
    active = getattr(session, "active_turn", None)
    if active is not None and getattr(active, "event_log", None) is not None:
      active.event_log.append(event)

  @router.get("/chat/snapshot")
  async def chat_snapshot(request: Request) -> JSONResponse:
    return await _server_chat_control_routes.chat_snapshot_response(
      request,
      auth=auth,
      get_bearer_token=AuthManager.get_bearer_token,
      turn_end_state=chat_turn_end_state,
    )

  @router.get("/chat/pending-approvals")
  async def chat_pending_approvals(request: Request) -> JSONResponse:
    return await _server_chat_control_routes.chat_pending_approvals_response(
      request, auth=auth, get_bearer_token=AuthManager.get_bearer_token,
    )

  def _shutdown_session_team(expired_session: GatewaySession) -> None:
    coord = getattr(expired_session, "_adaptive_team_coordinator", None)
    if coord is not None and hasattr(coord, "shutdown"):
      try:
        loop = asyncio.get_running_loop()
        loop.create_task(coord.shutdown())
      except RuntimeError:
        pass

  auth.session_store.add_on_expiry(_shutdown_session_team)

  @router.get("/sessions/{session_id}/teams/{team_run_id}/board")
  async def get_session_team_board(
    session_id: str,
    team_run_id: str,
    request: Request,
    since_seq: int = 0,
    limit: int = 50,
  ) -> JSONResponse:
    token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
    caller_session, _claims = auth.verify_token_with_payload(token)
    target = (
      caller_session
      if session_id == "current" or session_id == caller_session.session_id
      else auth.session_store.get_session(session_id)
    )
    if target is None or target.user_id != caller_session.user_id:
      return JSONResponse({"error": "team_session_not_found"}, status_code=404)
    coord = getattr(target, "_adaptive_team_coordinator", None)
    if coord is not None and getattr(coord, "team_run_id", None) == team_run_id:
      return JSONResponse({
        "team_run_id": team_run_id,
        "posts": coord.read_team_board(since_seq=since_seq, limit=limit),
      })
    # Replay from durable AgentSessionLog / team_<id>.jsonl when coordinator is retired.
    import json as _json
    from .team_board import TeamBoard

    events: list[dict[str, Any]] = []
    session_log = getattr(target, "agent_session_log", None)
    log_path = getattr(session_log, "path", None)
    if isinstance(log_path, (str, Path)):
      team_file = Path(log_path).parent / f"team_{team_run_id}.jsonl"
      for candidate in (team_file, Path(log_path)):
        if candidate.is_file():
          for ln in candidate.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
              continue
            try:
              row = _json.loads(ln)
            except _json.JSONDecodeError:
              continue
            ev = row.get("event") if isinstance(row, dict) and isinstance(row.get("event"), dict) else row
            if isinstance(ev, dict):
              events.append(ev)
    rebuilt = TeamBoard.from_session_events(team_run_id, events)
    posts = [p.model_dump(mode="json") for p in rebuilt.read(since_seq=since_seq, limit=limit)]
    return JSONResponse({"team_run_id": team_run_id, "posts": posts})

  @router.get("/chat/history")
  async def chat_history(request: Request) -> JSONResponse:
    return await _server_chat_control_routes.chat_history_response(
      request,
      auth=auth,
      get_bearer_token=AuthManager.get_bearer_token,
    )

  @router.get("/chat/subscribe")
  async def chat_subscribe(request: Request) -> StreamingResponse:
    return await _server_chat_control_routes.chat_subscribe_response(
      request,
      auth=auth,
      get_bearer_token=AuthManager.get_bearer_token,
      register_stream_subscriber=_register_stream_subscriber,
      cleanup_stream_subscriber=_cleanup_stream_subscriber,
      stream_subscriber_sse=_stream_subscriber_sse,
      transcript_dir=transcript_dir,
      log=log,
      get_session=auth.session_store.get_session,
    )

  @router.post("/chat/cancel")
  async def chat_cancel(request: Request, body: ChatCancelRequest = Body(...)) -> JSONResponse:
    return await _server_chat_control_routes.chat_cancel_response(
      request,
      body,
      auth=auth,
      get_bearer_token=AuthManager.get_bearer_token,
      cancel_active_turn_runner=_cancel_active_turn_runner,
      clear_active_turn=finish_attached_turn,
      get_session=auth.session_store.get_session,
      turn_end_state=chat_turn_end_state,
    )

  @router.post("/chat/background/{task_id}/interrupt")
  async def chat_interrupt_background_child(request: Request, task_id: str) -> JSONResponse:
    return await _server_chat_control_routes.chat_interrupt_background_child_response(
      request,
      task_id,
      auth=auth,
      get_bearer_token=AuthManager.get_bearer_token,
    )

  @router.post("/chat/recap")
  async def chat_recap(request: Request, body: ChatRecapRequest = Body(...)) -> JSONResponse:
    return await _server_chat_control_routes.chat_recap_response(
      request,
      body,
      auth=auth,
      get_bearer_token=AuthManager.get_bearer_token,
      transcript_dir=transcript_dir,
      compute_session_recap_payload=_compute_session_recap_payload,
      compute_cumulative_session_recap_payload=_compute_cumulative_session_recap_payload,
      event_for_wire=_event_for_wire,
      write_transcript=_write_transcript,
    )

  @router.get("/chat/todo")
  async def chat_todo_get(request: Request) -> JSONResponse:
    return await _server_chat_control_routes.chat_todo_get_response(
      request,
      auth=auth,
      get_bearer_token=AuthManager.get_bearer_token,
    )

  @router.patch("/chat/todo")
  async def chat_todo_patch(
    request: Request,
    body: ChatTodoPatchRequest = Body(...),
  ) -> JSONResponse:
    return await _server_chat_control_routes.chat_todo_patch_response(
      request,
      body,
      auth=auth,
      get_bearer_token=AuthManager.get_bearer_token,
      append_todo_snapshot=_append_todo_snapshot_event,
      emit_to_session=_emit_todo_snapshot_event,
    )

  @router.get("/workflow-outputs/{workflow_run_id}/{output_id}")
  async def workflow_output(
    request: Request,
    workflow_run_id: str,
    output_id: str,
    download: bool = False,
  ) -> Response:
    return await _server_workflow_output_routes.workflow_output_response(
      request,
      workflow_run_id,
      output_id,
      auth=auth,
      download=download,
    )


  @router.post("/chat/tool-result")
  async def tool_result(request: Request, payload: ToolResultRequest) -> JSONResponse:
    return await _server_tool_routes.tool_result_response(
      request,
      payload,
      auth=auth,
      log=log,
      on_client_tool_result=config.on_client_tool_result,
    )

  @router.post("/chat/tool-approval")
  async def tool_approval(request: Request, payload: ToolApprovalRequest) -> JSONResponse:
    return await _server_tool_routes.tool_approval_response(
      request,
      payload,
      auth=auth,
      record_vote_and_unblock=_record_vote_and_unblock,
    )

  @router.post("/approvals/connections/codes", status_code=201)
  async def mint_connection_code(request: Request) -> JSONResponse:
    return await _connection_ceremony.mint_code_response(request, auth=auth)

  @router.post("/approvals/connections/redeem", status_code=201)
  async def redeem_connection_code(request: Request) -> JSONResponse:
    return await _connection_ceremony.redeem_cli_response(request, auth=auth)

  @router.get("/approvals/connections")
  async def list_connections(request: Request) -> JSONResponse:
    return await _connection_ceremony.list_response(request, auth=auth)

  @router.patch("/approvals/connections/{connection_id}")
  async def set_connection_level(request: Request, connection_id: str) -> JSONResponse:
    return await _connection_ceremony.set_level_response(
      request, connection_id, auth=auth,
    )

  @router.delete("/approvals/connections/{connection_id}")
  async def revoke_connection(request: Request, connection_id: str) -> JSONResponse:
    return await _connection_ceremony.revoke_response(request, connection_id, auth=auth)

  @router.post("/approvals/trade-decisions")
  async def record_trade_decision(request: Request) -> JSONResponse:
    return await _trade_decisions.trade_decision_response(request, auth=auth)

  @router.get("/approvals/passkeys")
  async def list_passkeys(request: Request) -> JSONResponse:
    return await _passkey_ceremony.list_passkeys_response(request, auth=auth)

  @router.post("/approvals/passkeys/register/begin")
  async def passkey_register_begin(request: Request) -> JSONResponse:
    return await _passkey_ceremony.register_begin_response(request, auth=auth)

  @router.post("/approvals/passkeys/register/finish", status_code=201)
  async def passkey_register_finish(request: Request) -> JSONResponse:
    return await _passkey_ceremony.register_finish_response(request, auth=auth)

  @router.post("/approvals/passkeys/ceremony/begin")
  async def passkey_ceremony_begin(request: Request) -> JSONResponse:
    return await _passkey_ceremony.ceremony_begin_response(request, auth=auth)

  @router.post("/approvals/passkeys/vouch/finish")
  async def passkey_vouch_finish(request: Request) -> JSONResponse:
    return await _passkey_ceremony.vouch_finish_response(request, auth=auth)

  @router.post("/approvals/passkeys/{credential_id}/revoke")
  async def passkey_revoke(request: Request, credential_id: str) -> JSONResponse:
    return await _passkey_ceremony.revoke_passkey_response(request, credential_id, auth=auth)

  @router.post("/approvals/{approval_id}/passkey-challenge")
  async def approval_passkey_challenge(request: Request, approval_id: str) -> JSONResponse:
    return await _passkey_ceremony.approval_passkey_challenge_response(
      request, approval_id, auth=auth,
    )

  @router.get("/approval-policy")
  async def get_approval_policy(request: Request) -> JSONResponse:
    return await _server_tool_routes.approval_policy_response(request, None, auth=auth)

  @router.put("/approval-policy")
  async def put_approval_policy(
    request: Request, payload: _server_tool_routes.ApprovalPolicyRequest,
  ) -> JSONResponse:
    return await _server_tool_routes.approval_policy_response(request, payload, auth=auth)

  @router.get("/health")
  async def health() -> JSONResponse:
    approval_delivery_fatal_error = getattr(
      app.state.autonomous_approval_delivery_coordinator,
      "fatal_error",
      None,
    )
    additional_contracts: set[str] = set()
    if config.selected_content_admitter is not None:
      additional_contracts.add(CONTRACT_CHAT_ATTACHMENTS_V1)
      if _has_investment_selected_content_reader(config.mcp_client):
        additional_contracts.add(CONTRACT_INVESTMENT_SELECTED_CONTENT_V1)
    return JSONResponse(
      {
        "status": "ok",
        "package": package_health(
          additional_contracts=frozenset(additional_contracts)
        ),
        "counters": ui_blocks_metrics_snapshot(),
        # Informational: the launch-nonce ledger's admission row count is a
        # measurement and never changes ``status`` or the HTTP code.
        "autonomous_admission_ledger": {
          "rows": launch_nonce_store_row_count(
            launch_nonce_store_path(
              app.state.subprocess_registry._log_dir.resolve()
            )
          ),
        },
        # Informational: a failing approval-delivery coordinator is product
        # state reported for its readers; it never changes ``status`` or the
        # HTTP code, which assert only that this process is serving.
        "approval_delivery": {
          "fatal_error": approval_delivery_fatal_error,
        },
      },
    )

  async def _end_undo_conversation(session: GatewaySession, conversation: str) -> None:
    owner = undo_owner_id(session)
    registry = app.state.undo_token_lifetimes
    registry.begin_close(owner=owner, conversation=conversation)
    session_ids = registry.session_ids(owner=owner, conversation=conversation)
    # Auth expiry is deliberately absent: only this explicit end retires holders.
    for candidate in auth.session_store.visible_sessions_snapshot():
      if undo_owner_id(candidate) == owner and undo_conversation_id(candidate) == conversation:
        session_ids.add(candidate.session_id)
        if candidate.active_turn is not None:
          await _cancel_active_turn_runner(candidate.active_turn)
        await shutdown_session_background_tasks(
          candidate,
          app_state=app.state,
          was_cancelled=True,
        )
        await auth.session_store.expire_session_async(candidate.session_id)
    # After turns are cancelled nothing can park a new approval; deny the parked ones.
    await cancel_parked_approvals(
      app.state.gateway_approval_store, app.state.gateway_approval_policy,
      tenant_storage_id=session_owner_user_id(session), session_ids=session_ids,
    )
    registry.close_conversation(owner=owner, conversation=conversation)

  router.include_router(create_undo_token_router(
    auth=auth, registry=app.state.undo_token_lifetimes,
    end_conversation=_end_undo_conversation,
  ))

  app.include_router(router)
  from .autonomous_user_keys import build_autonomous_user_keys_router
  from .server_accounts_routes import build_accounts_router

  app.include_router(build_autonomous_user_keys_router(auth=auth))
  app.include_router(build_accounts_router(auth=auth))
  app.include_router(
    create_control_plane_router(
      auth=auth,
      credentials_resolver=config.credentials_resolver,
      tenant_id=config.tenant_id,
      allow_service_credentials_for_interactive=(
        config.allow_service_credentials_for_interactive
      ),
      route_prefix=route_prefix,
      control_skill_catalog=control_skill_catalog,
      control_profile_names_provider=config.control_profile_names_provider,
      control_profile_loader=config.control_profile_loader,
      identity_resolver=config.identity_resolver,
      autonomous_registry=app.state.subprocess_registry,
      agent_schedule_store_for=app.state.agent_run_schedule_store_for,
      agent_schedule_runner=app.state.agent_run_schedule_runner,
      operator_schedule_backend=config.operator_schedule_backend,
      approval_store=app.state.gateway_approval_store,
      approval_policy=app.state.gateway_approval_policy,
      dispatch_scope_validator=config.dispatch_scope_validator,
      tool_settings_store_for=config.tool_settings_store_for,
    ),
    prefix=control_prefix,
  )
  app.state.gateway_chat_init = chat_init
  app.state.gateway_chat_stream = chat_stream
  app.state.gateway_control_session = _find_route_endpoint_by_name(
    app.routes,
    "control_session",
  )
  app.state.gateway_control_health = _find_route_endpoint_by_name(
    app.routes,
    "control_health",
  )
  app.state.gateway_tool_result = tool_result
  app.state.gateway_tool_approval = tool_approval
  app.state.gateway_health = health
  return app


__all__ = [
  "ChatInitRequest",
  "ChatInitResponse",
  "ChatMessage",
  "ChatRequest",
  "ChatTurnInputs",
  "ChatTurnResult",
  "ChatRuntime",
  "GatewayServerConfig",
  "MaterializedCredential",
  "PreparedChatTurn",
  "RequestContext",
  "ToolApprovalRequest",
  "ToolResultRequest",
  "create_gateway_app",
]
