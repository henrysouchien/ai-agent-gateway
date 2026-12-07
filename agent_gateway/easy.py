"""Convenience composition root for a single generic gateway application.

``create_agent`` accepts prompt, provider, tool, skill, and server settings and
returns the FastAPI application assembled by ``create_gateway_app``. HTTP and
session lifecycle stay in ``server.py``; the run loop and tool dispatch stay in
``runner.py`` and ``dispatcher_factory.py``. This module may choose only an
eligible stable model key from the supplied gateway policy, never a raw
upstream model identifier. See ``packages/agent-gateway/README.md``.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import inspect
import logging
import os
import secrets
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Sequence

from agent_workflow_contracts.tool_registration import McpInputPreparationRoute
from fastapi import FastAPI

from hank_model_transport._provider_utils import _resolve_provider
from .agent_session_log import AgentSessionLog, slugify
from .approval_policy import RunContext
from .auth import CredentialsResolver
from model_authority.binding import CredentialHandle
from model_authority.capabilities import SESSION_DRIVER_CAPABILITY
from hank_model_transport.capability_execution import MaterializedCredential
from .code_execution import CodeExecutionConfig, build_code_execution
from .commercial_work_start import CommercialWorkStartGate
from .dispatcher_factory import (
  GatewayDispatcherDeps,
  InvocationPrincipal,
  build_tool_dispatcher,
)
from .mcp_client import McpClientManager
from .operation_catalog import AgentOperationCatalog
from hank_model_transport.multi_user.billing import DEFAULT_USAGE_DLQ_PATH, SessionUsageSummary, UsageEvent, UsageLedger
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY
from model_authority.registry import ModelRegistryEntry
from model_authority.selection import CapabilityDefault, ProductModelSelectionPolicy, project_tier
from hank_model_transport.providers import AnthropicProvider, ModelProvider
from model_authority.rates import load_rate_table
from .admission import AgentTypeRequired, ToolAnswerer, ToolAnswererRequired, current_parent_context, root_context
from .containment_settings import ContainmentSettings
from .runner import AgentRunner, ToolResultContext
from .runtime_spill import build_spill_sink
from .tool_result_spill import (
  TOOL_RESULT_READ_TOOL_DEF,
  make_tool_result_read_handler,
)
from .server import (
  ChatRequest,
  ChatRuntime,
  GatewayServerConfig,
  create_gateway_app,
)
from .session import AuthManager, GatewaySession, session_owner_user_id
from .skills import SkillLoader, SkillStateStore
from .registry_scope import NoRegistryScope
from .task_registry import CoordinatorConfig, ParentMessage, RegistryOwner
from .tool_dispatcher import LocalToolHandler
from model_authority.thinking import resolve_effort_pair

log = logging.getLogger("agent_gateway.easy")

_SESSION_LOG_BASE_DIR_ENV = "AGENT_SESSION_LOG_BASE_DIR"
_INITIAL_DRIVER_DEFAULT = INITIAL_MODEL_SELECTION_POLICY.capabilities[
  SESSION_DRIVER_CAPABILITY
].default
_DEFAULT_EASY_MODEL_KEY = (
  project_tier(
    INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY,
    SESSION_DRIVER_CAPABILITY, _INITIAL_DRIVER_DEFAULT.tier,
  ).model_key
  if _INITIAL_DRIVER_DEFAULT.kind == "tier" and _INITIAL_DRIVER_DEFAULT.tier is not None
  else _INITIAL_DRIVER_DEFAULT.model_key
)
if _DEFAULT_EASY_MODEL_KEY is None:
  raise RuntimeError("initial session.driver policy must select a stable model key")


def _resolve_session_log_base_dir(
  configured: str | Path | None,
) -> Path:
  """Resolve durable storage for the convenience runtime without cwd drift."""

  raw = str(configured or "").strip()
  if not raw:
    raw = os.getenv(_SESSION_LOG_BASE_DIR_ENV, "").strip()
    if raw:
      env_path = Path(raw).expanduser()
      if not env_path.is_absolute():
        raise ValueError(
          f"{_SESSION_LOG_BASE_DIR_ENV} must be an absolute path"
        )
      return env_path.resolve(strict=False)
  if raw:
    return Path(raw).expanduser().resolve(strict=False)
  return Path("~/.cache/agent-gateway/agent-sessions").expanduser()


def _easy_session_log(
  session: GatewaySession,
  *,
  base_dir: Path,
) -> AgentSessionLog:
  existing = getattr(session, "agent_session_log", None)
  if existing is not None:
    if not isinstance(existing, AgentSessionLog):
      raise TypeError(
        "GatewaySession.agent_session_log must be AgentSessionLog"
      )
    return existing

  path = (
    base_dir
    / "easy"
    / (
      f"agentsess_{slugify(session.session_id)}_"
      f"{slugify(session.user_id)}.jsonl"
    )
  )
  session_log = AgentSessionLog(
    path=path,
    gateway_session=session,
  )
  setattr(session, "agent_session_log", session_log)
  return session_log


class _NullMcpClient:
  def is_mcp_tool(self, _name: str) -> bool:
    return False

  async def call_tool(self, name: str, _tool_input: dict[str, Any]):
    return None, {"code": "unknown_tool", "message": f"Unknown tool: {name}"}

  def get_tool_definitions(self) -> list[dict[str, Any]]:
    return []


def _mcp_config_path_from_env() -> Path | None:
  env_path = os.getenv("MCP_CONFIG_PATH", "").strip()
  return Path(env_path).expanduser() if env_path else None


def _call_commercial_usage_producer_factory(
  factory: Callable[..., Awaitable[Any] | Any],
  *,
  session: GatewaySession,
  request: ChatRequest,
  channel: str | None,
) -> Awaitable[Any] | Any:
  commercial_work_start = request.commercial_work_start
  try:
    signature = inspect.signature(factory)
  except (TypeError, ValueError):
    return factory(session, request, channel)
  params = signature.parameters
  advertised = params.get("commercial_work_start")
  legacy_args = (session, request, channel)
  if advertised is not None and advertised.kind == advertised.POSITIONAL_ONLY:
    args = (*legacy_args, commercial_work_start)
    signature.bind(*args)
    return factory(*args)
  if advertised is not None or any(
    param.kind == param.VAR_KEYWORD for param in params.values()
  ):
    call_kwargs = {"commercial_work_start": commercial_work_start}
    signature.bind(*legacy_args, **call_kwargs)
    return factory(*legacy_args, **call_kwargs)
  signature.bind(*legacy_args)
  return factory(*legacy_args)


def _easy_model_selection_policy(
  *,
  model_key: str,
  effort: str | None,
) -> tuple[ModelRegistryEntry, ProductModelSelectionPolicy]:
  entry = INITIAL_MODEL_REGISTRY.require(model_key)
  driver_policy = INITIAL_MODEL_SELECTION_POLICY.capabilities[
    SESSION_DRIVER_CAPABILITY
  ]
  if entry.key not in driver_policy.allowed_model_keys:
    raise ValueError(
      f"model key {entry.key!r} is not selectable for session.driver"
    )
  configured_effort = resolve_effort_pair(
    effort=effort,
    thinking=None,
    field_prefix="effort.",
    blank_is_unset=True,
  )
  effort = (
    configured_effort.value
    if configured_effort is not None
    else entry.default_effort
  )
  if effort not in entry.supported_efforts:
    raise ValueError(
      f"effort {effort!r} is not supported by model key {entry.key!r}"
    )
  # Revisions are configuration provenance, never a carrier for the caller's
  # model/effort choice (which is also unbounded and can exceed the 64-char
  # Version cap on durable bindings). The derived policy keeps the base
  # revision, tiers and presets; the caller's choice is expressed as the
  # session.driver default below and surfaces in every binding as
  # model_key/effort with selection_source="capability_default".
  policy = replace(
    INITIAL_MODEL_SELECTION_POLICY,
    capabilities={
      **INITIAL_MODEL_SELECTION_POLICY.capabilities,
      SESSION_DRIVER_CAPABILITY: replace(
        driver_policy,
        default=CapabilityDefault(
          kind="model",
          model_key=entry.key,
          effort=effort,
        ),
        allowed_model_keys=frozenset({entry.key}),
      ),
    },
  )
  policy.admit_registry(INITIAL_MODEL_REGISTRY)
  return entry, policy


def create_agent(
  system_prompt: str | list[tuple[str, bool]],
  *,
  provider: str | ModelProvider | None = None,
  model_key: str = _DEFAULT_EASY_MODEL_KEY,
  effort: str | None = None,
  provider_config: dict[str, Any] | None = None,
  api_key: str | None = None,
  auth_token: str | None = None,
  user_scope: Any = None,
  rates_file: Path | None = None,
  mcp_servers: dict[str, dict[str, Any]] | None = None,
  mcp_config_path: str | Path | None = None,
  mcp_timeout_overrides: dict[str, int] | None = None,
  mcp_default_tool_timeout: int = 30,
  mcp_input_preparation_routes: Sequence[McpInputPreparationRoute] = (),
  mcp_session_inject_servers: set[str] | None = None,
  mcp_strip_input_fields: set[str] | None = None,
  tool_handlers: dict[str, LocalToolHandler] | None = None,
  tool_definitions: list[dict[str, Any]] | None = None,
  skills_dir: str | Path | None = None,
  operation_catalog: AgentOperationCatalog | None = None,
  tool_answerer: ToolAnswerer | None = None,
  agent_type: str | None = None,
  skills_excluded_tools: set[str] | None = None,
  skill_state_file: str | Path | None = None,
  outputs_dir: str | Path | None = None,
  session_log_base_dir: str | Path | None = None,
  code_execution: bool = False,
  code_execution_config: CodeExecutionConfig | None = None,
  needs_approval: Callable[..., bool] | None = None,
  valid_api_keys: set[str] | None = None,
  jwt_secret: str | None = None,
  session_ttl: int = 3600,
  cors_origins: list[str] | None = None,
  prefix: str = "/api",
  on_usage: Callable[[UsageEvent], Awaitable[Any] | Any] | None = None,
  on_session_summary: Callable[[SessionUsageSummary], Awaitable[Any] | Any] | None = None,
  on_tool_result: Callable[[ToolResultContext], Awaitable[Any] | Any] | None = None,
  on_tool_timing: Callable[..., None] | None = None,
  on_startup: Callable[..., Any] | None = None,
  on_shutdown: Callable[..., Any] | None = None,
  credentials_resolver: CredentialsResolver | None = None,
  usage_ledger: UsageLedger | None = None,
  usage_ledger_dlq_path: Path | None = None,
  coordinator: CoordinatorConfig | None = None,
  commercial_usage_producer_factory: Callable[..., Awaitable[Any] | Any] | None = None,
  commercial_usage_shipper: Any | None = None,
  commercial_usage_reconciliation_shipper: Any | None = None,
  commercial_work_start_gate: CommercialWorkStartGate | None = None,
  commercial_mcp_servers: frozenset[str] | None = None,
  commercial_authority_subscriber: Any | None = None,
) -> FastAPI:
  """Create a ready-to-run FastAPI gateway backed by a `ModelProvider`.

  This is the shortest path from "I have a system prompt" to a streaming agent
  server. The helper wires together:

  - `GatewayServerConfig`
  - `ChatRuntime`
  - `AgentRunner`
  - optional MCP tool discovery
  - optional local Python tools
  - optional code execution
  - optional skills and `run_agent`

  By default it uses the registry's Anthropic model. To switch to the built-in
  OpenAI, ChatGPT Codex, or xAI adapter, pass both the provider name and a
  matching eligible stable `model_key`; alternatively, pass a `ModelProvider`
  instance that agrees with the selected registry entry.

  An agent made here has no one to ask: a tool `needs_approval` flags is
  refused with `approval_required` and never run. Use `create_gateway_app()`
  when a person should approve tools, or when you need channel-specific
  runtimes or direct control over runner construction.

  Args:
    system_prompt: Prompt string, or a list of `(text, should_cache)` blocks for
      providers that support prompt caching.
    provider: Provider name (`"anthropic"`, `"codex"`, `"openai"`, or `"xai"`) or a
      `ModelProvider` instance. When supplied, it must agree with `model_key`;
      when omitted, the registry entry determines it.
    model_key: Stable product-registry key used by the deployment's
      `session.driver` default. Raw upstream model IDs are not accepted.
    effort: Explicit effort for the stable model key. When omitted, the
      registry entry's default effort is used.
    provider_config: Provider-specific config merged into the auth config last.
      Use this for fields like `base_url` or `compat`.
    api_key: Provider API key. Anthropic falls back to `ANTHROPIC_API_KEY`;
      other providers read their own env vars internally when supported.
    auth_token: OAuth bearer token. Anthropic falls back to
      `ANTHROPIC_AUTH_TOKEN`; `provider="openai"`, `provider="codex"`, and `provider="xai"` use
      it as bearer auth.
    user_scope: Run owner's `risk_user_id`, forwarded to provider resolution.
      Omitted, the bind is unscoped and admits no operator seat.
    rates_file: Optional JSON rate-table override used for Anthropic provider
      construction. When omitted, the helper uses env/default resolution.
    mcp_servers: Inline MCP server definitions. When provided, the helper uses
      `McpClientManager(config_path=None, inline_servers=...)`.
    mcp_config_path: Alternate Claude desktop config file to read MCP servers
      from. When omitted without inline `mcp_servers`, `MCP_CONFIG_PATH` is
      used if set. Inline `mcp_servers` stay file-config-free unless
      `mcp_config_path` is passed explicitly.
    mcp_timeout_overrides: Optional per-server MCP tool timeout overrides in
      seconds.
    mcp_default_tool_timeout: Default MCP tool timeout in seconds.
    mcp_input_preparation_routes: Exact logical MCP routes whose inputs the
      application asks the generic client to prepare before dispatch.
    mcp_session_inject_servers: MCP servers that should receive `_session_id`
      injected into tool inputs at dispatch time.
    mcp_strip_input_fields: Input schema fields removed from advertised MCP
      tool schemas after discovery.
    tool_handlers: Local async Python tool handlers keyed by tool name.
    tool_definitions: Tool schemas exposed to the model for local handlers.
    skills_dir: Directory of markdown skill files. When set, `run_agent` is
      registered automatically unless you override it yourself.
    operation_catalog: Application-supplied immutable operation catalog for
      new admissions. Mutually exclusive with `skills_dir`.
    tool_answerer: Application's tool-availability authority, required when
      this helper constructs `run_agent` for skills or an operation catalog.
    agent_type: Explicit name in the application's tool defaults, required
      when this helper constructs `run_agent`; no agent type is inferred.
    skills_excluded_tools: Tool names hidden from spawned sub-agents.
    skill_state_file: Optional JSON file used by callable skills with
      `persist_state: true`. Previous state is injected into the sub-agent
      prompt and `## STATE_UPDATE_JSON` updates from the final response are
      merged back into this file.
    outputs_dir: Directory for named-skill output files. Stale same-day outputs are cleaned before background sub-agent launch.
    session_log_base_dir: Durable parent/child session-log root. Defaults to
      `AGENT_SESSION_LOG_BASE_DIR`, then `~/.cache/agent-gateway/agent-sessions`.
    code_execution: Enable built-in `code_execute`; a `background=true` cell
      runs as a `code` job on the turn runner's task registry.
      Docker is preferred; subprocess is the fallback when registered.
    code_execution_config: Optional `CodeExecutionConfig` override.
    valid_api_keys: API keys accepted by `/chat/init`. If empty, any non-empty
      key is accepted.
    jwt_secret: JWT signing secret for session tokens. A random secret is
      generated when omitted.
    session_ttl: Informational `expires_at` hint (seconds) carried on the session
      and returned by `/chat/init`. Sessions do not expire on the wall clock; a
      token authenticates until the session is explicitly expired (session
      delete, `expire_session*`, or run teardown).
    cors_origins: Allowed CORS origins. Defaults to `["*"]`.
    prefix: Route prefix. Defaults to `/api`.
    on_usage: Optional usage hook invoked after each completed stream turn.
    on_session_summary: Optional hook invoked once per session run with that run's own usage: the root's, and each delegated sub-agent's (`session_id` `sub<N>:<root session id>`), under the root's `unit_kind` / `unit_id`.
    on_tool_result: Optional hook invoked after each tool result is prepared.
    on_tool_timing: Optional hook invoked after each tool finishes.
    on_startup: Optional async or sync startup callback.
    on_shutdown: Optional async or sync shutdown callback.
    credentials_resolver: Optional init-time resolver for per-user credentials.
    commercial_work_start_gate: Default-off verifier and durable one-time
      consumption gate run before request-scoped runtime construction.

  Returns:
    A configured FastAPI application exposing session init, chat SSE streaming
    and health-check routes. Its approval routes have nothing to answer: this
    agent raises no ask.

  Example:
    Minimal server:

    ```python
    from agent_gateway import create_agent

    app = create_agent("You are a concise assistant.")
    ```

    Switch providers:

    ```python
    from agent_gateway import create_agent

    app = create_agent(
      "You are a concise assistant.",
      provider="openai",
      model_key="openai.gpt-6-1-sol",
    )
    ```

    Add a local tool:

    ```python
    from agent_gateway import create_agent


    async def read_status(_tool_input, **_kwargs):
      return {"status": "green"}, None


    app = create_agent(
      "Use read_status when the user asks for deployment state.",
      tool_handlers={"read_status": read_status},
      tool_definitions=[
        {
          "name": "read_status",
          "description": "Read the current deployment status.",
          "input_schema": {"type": "object", "properties": {}},
        }
      ],
    )
    ```
  """
  # This application's composition root: its containment bounds are the live
  # run settings, read at each use.
  containment = ContainmentSettings()
  if skills_dir is not None and operation_catalog is not None:
    raise ValueError(
      "create_agent accepts either skills_dir or operation_catalog, not both"
    )
  if (
    commercial_work_start_gate is not None
    and commercial_work_start_gate.enabled
    and not commercial_mcp_servers
  ):
    raise ValueError(
      "enabled commercial work start requires trusted commercial MCP servers"
    )
  if (
    commercial_work_start_gate is not None
    and commercial_work_start_gate.enabled
    and commercial_authority_subscriber is None
  ):
    raise ValueError(
      "enabled commercial work start requires authority invalidation subscriber"
    )
  if (
    commercial_work_start_gate is not None
    and commercial_work_start_gate.enabled
    and commercial_authority_subscriber is not None
    and not commercial_work_start_gate.uses_context_resolver(
      commercial_authority_subscriber.cache.resolve_context_state
    )
  ):
    raise ValueError(
      "commercial authority subscriber must protect the work-start gate cache"
    )
  skill_state_store = SkillStateStore(skill_state_file) if skill_state_file is not None else None
  if provider_config is not None and set(provider_config) & {
    "model",
    "effort",
    "thinking",
  }:
    raise ValueError(
      "provider_config is not model/effort selection authority; use "
      "model_key and effort"
    )
  capability_entry = INITIAL_MODEL_REGISTRY.require(model_key)
  resolved_provider = provider or capability_entry.provider
  requested_provider_name = str(
    getattr(resolved_provider, "name", resolved_provider) or ""
  ).strip().lower()
  if requested_provider_name == "agent-sdk":
    raise ValueError(
      "agent-sdk is an adapter, not credential provider selection; use a "
      "stable model key with an SDK adapter"
    )
  if requested_provider_name != capability_entry.provider:
    raise ValueError(
      f"provider {requested_provider_name!r} does not match model key "
      f"{capability_entry.key!r}"
    )
  if credentials_resolver is None:
    provider_instance, _provider_name, auth_config = _resolve_provider(
      resolved_provider,
      capability_entry.upstream_model,
      api_key,
      auth_token,
      provider_config,
      user_scope=user_scope,
    )
  else:
    provider_instance, _provider_name, auth_config = _resolve_provider(
      resolved_provider,
      capability_entry.upstream_model,
      None,
      None,
      provider_config,
      auth_config={},
      user_scope=user_scope,
    )
  if (
    isinstance(resolved_provider, str)
    and resolved_provider.strip().lower() == "anthropic"
  ):
    provider_instance = AnthropicProvider(
      rate_table=load_rate_table(rates_file) if rates_file is not None else None,
    )
  if _provider_name != capability_entry.provider:
    raise ValueError("resolved provider does not match the selected model key")
  capability_entry, model_selection_policy = _easy_model_selection_policy(
    model_key=capability_entry.key,
    effort=effort,
  )
  tenant_id = "agent-gateway.easy"
  service_credential_handle = CredentialHandle(
    handle_id=f"easy-service-{_provider_name}",
    provider=capability_entry.provider,
    principal="service",
    tenant_id=tenant_id,
    actor_id=None,
  )
  rate_table = getattr(provider_instance, "_rate_table", None)
  service_auth_config = {
    **auth_config,
    "provider": capability_entry.provider,
    "billing_mode": str(auth_config.get("billing_mode") or "byok"),
    "rate_table_version": str(
      auth_config.get("rate_table_version")
      or getattr(rate_table, "version", "unknown")
      or "unknown"
    ),
  }

  def _materialize_service_credential(
    handle: CredentialHandle, *, user_scope: Any = None,
  ) -> MaterializedCredential:
    del user_scope  # The caller-supplied static service config is already resolved.
    if handle is not service_credential_handle:
      raise RuntimeError("unknown easy-agent service credential handle")
    return MaterializedCredential(
      handle=handle,
      auth_config=service_auth_config,
    )

  skill_loader = SkillLoader(skills_dir) if skills_dir else None
  operation_source = (
    operation_catalog if operation_catalog is not None else skill_loader
  )
  if operation_source is not None and "run_agent" not in (tool_handlers or {}) and tool_answerer is None:
    raise ToolAnswererRequired()
  if (
    operation_source is not None and "run_agent" not in (tool_handlers or {})
    and (agent_type is None or not agent_type.strip())
  ):
    raise AgentTypeRequired()
  resolved_session_log_base_dir = (
    _resolve_session_log_base_dir(session_log_base_dir)
    if operation_source is not None
    else None
  )
  spill_workspace = _resolve_session_log_base_dir(session_log_base_dir)
  spill_workspace.mkdir(parents=True, exist_ok=True)
  mcp_client: McpClientManager | None = None
  resolved_mcp_config_path = (
    mcp_config_path
    if mcp_config_path is not None
    else None if mcp_servers else _mcp_config_path_from_env()
  )
  if mcp_servers or resolved_mcp_config_path:
    builtin_names = set((tool_handlers or {}).keys()) | {"tool_result_read"}
    if code_execution:
      builtin_names |= {"code_execute"}
    if operation_source is not None and "run_agent" not in builtin_names:
      builtin_names |= {
        "run_agent",
        "get_agent_result_content",
        "get_background_result",
        "send_message",
      }
    mcp_client = McpClientManager(
      inline_servers=mcp_servers,
      config_path=resolved_mcp_config_path,
      builtin_tool_names=builtin_names,
      timeout_overrides=mcp_timeout_overrides,
      default_tool_timeout=mcp_default_tool_timeout,
      input_preparation_routes=mcp_input_preparation_routes,
      strip_input_fields=mcp_strip_input_fields,
    )

  app_ref: list[FastAPI | None] = [None]
  shipper_stop = asyncio.Event()
  shipper_task: list[asyncio.Task | None] = [None]
  reconciliation_shipper_task: list[asyncio.Task | None] = [None]
  authority_stop = asyncio.Event()
  authority_task: list[asyncio.Task | None] = [None]

  def _report_shipper_exit(task: asyncio.Task) -> None:
    if task.cancelled():
      return
    error = task.exception()
    if error is not None:
      log.critical(
        "commercial usage shipper exited unexpectedly | exception_type=%s",
        type(error).__name__,
      )
    elif not shipper_stop.is_set():
      log.critical("commercial usage shipper exited before shutdown")

  def _report_reconciliation_shipper_exit(task: asyncio.Task) -> None:
    if task.cancelled():
      return
    error = task.exception()
    if error is not None:
      log.critical(
        "commercial reconciliation shipper exited unexpectedly | exception_type=%s",
        type(error).__name__,
      )
    elif not shipper_stop.is_set():
      log.critical("commercial reconciliation shipper exited before shutdown")

  async def _build_chat_runtime(
    session: GatewaySession,
    request: ChatRequest,
    channel: str | None,
    auth_manager: AuthManager | None,
    /,
    *,
    storage_root: Path | None = None,
  ) -> ChatRuntime:
    _ = auth_manager, storage_root
    capability_execution = request.capability_execution
    capability_execution_resolver = request.capability_execution_resolver
    if (
      capability_execution is None
      or capability_execution_resolver is None
    ):
      raise RuntimeError(
        "create_agent runtime requires a prepared session.driver turn"
      )
    capability_execution.validate()
    bound_auth_config = capability_execution.auth_config
    if capability_execution.provider is not provider_instance:
      raise RuntimeError(
        "create_agent provider must be the capability execution provider"
      )
    commercial_usage_producer = None
    if commercial_usage_producer_factory is not None:
      commercial_usage_producer = _call_commercial_usage_producer_factory(
        commercial_usage_producer_factory,
        session=session,
        request=request,
        channel=channel,
      )
      if inspect.isawaitable(commercial_usage_producer):
        commercial_usage_producer = await commercial_usage_producer
    local_handlers = dict(tool_handlers or {})
    extra_tool_defs = list(tool_definitions or [])
    runner_ref: list[Any] = [None]
    local_handlers["tool_result_read"] = make_tool_result_read_handler(
      lambda: getattr(session, "tool_result_spill_sink", None),
      caller=lambda: current_parent_context(session),
      journal=lambda: runner_ref[0]._agent_session_log,
    )
    user_needs_approval = needs_approval

    ce_bundle = None
    if code_execution:
      ce_bundle = build_code_execution(
        session,
        config=code_execution_config,
        job_runner=lambda: runner_ref[0],
      )
      local_handlers.update(ce_bundle.handlers)
      extra_tool_defs.extend(ce_bundle.tool_definitions)

    if operation_source is not None and "run_agent" not in local_handlers:
      assert tool_answerer is not None
      from .sub_agent import (
        make_get_background_result_handler,
        make_get_background_result_tool_def,
        make_send_message_handler,
        make_send_message_tool_def,
        make_run_agent_handler,
        make_run_agent_tool_def,
      )
      from .agent_result_content import make_get_agent_result_content_tool_def

      local_handlers["run_agent"] = make_run_agent_handler(
        runner_ref,
        tool_answerer=tool_answerer,
        parent_session=session,
        skill_loader=skill_loader,
        operation_catalog=operation_catalog,
        mcp_client=mcp_client or _NullMcpClient(),
        needs_approval=user_needs_approval,
        mcp_session_inject_servers=mcp_session_inject_servers,
        local_tool_handlers=local_handlers,
        excluded_tools=skills_excluded_tools,
        skill_state_store=skill_state_store,
        outputs_dir=Path(outputs_dir) if outputs_dir is not None else None,
        capability_execution_resolver=capability_execution_resolver,
        approval_key_qualifier=ce_bundle.approval_qualifier if ce_bundle else None,
        code_execution_factory=(
          (lambda child_session, *, job_runner: build_code_execution(
            child_session, config=code_execution_config, job_runner=job_runner,
          ))
          if code_execution
          else None
        ),
      )
      if "get_background_result" not in local_handlers:
        local_handlers["get_background_result"] = make_get_background_result_handler(runner_ref)
      if "send_message" not in local_handlers:
        local_handlers["send_message"] = make_send_message_handler(
          runner_ref,
          caller=lambda: current_parent_context(session),
        )
      if not any(definition.get("name") == "run_agent" for definition in extra_tool_defs):
        extra_tool_defs.append(make_run_agent_tool_def(operation_source))
      if not any(definition.get("name") == "get_background_result" for definition in extra_tool_defs):
        extra_tool_defs.append(make_get_background_result_tool_def())
      if not any(definition.get("name") == "get_agent_result_content" for definition in extra_tool_defs):
        extra_tool_defs.append(make_get_agent_result_content_tool_def())
      if not any(definition.get("name") == "send_message" for definition in extra_tool_defs):
        extra_tool_defs.append(make_send_message_tool_def())

    def _get_tool_defs() -> list[dict[str, Any]]:
      defs: list[dict[str, Any]] = []
      if mcp_client is not None:
        defs.extend(mcp_client.get_tool_definitions())
      defs.extend(extra_tool_defs)
      if defs and not any(
        definition.get("name") == "tool_result_read"
        for definition in defs
      ):
        defs.append(TOOL_RESULT_READ_TOOL_DEF)
      return defs

    approval_qualifier = ce_bundle.approval_qualifier if ce_bundle is not None else None

    def _needs_approval(
      name: str,
      tool_input: dict[str, Any] | None = None,
      qualifier: str = "",
    ) -> bool:
      if user_needs_approval is not None:
        return bool(user_needs_approval(name, tool_input, qualifier))
      return False

    async def _combined_on_tool_result(ctx: ToolResultContext):
      if ce_bundle is not None:
        ce_bundle.sanitize_hook(ctx)
      if on_tool_result is None:
        return None
      result = on_tool_result(ctx)
      if inspect.isawaitable(result):
        return await result
      return result

    resolved_billing_mode = str(bound_auth_config.get("billing_mode", "byok"))
    resolved_rate_table_version = str(
      bound_auth_config.get("rate_table_version")
      or getattr(rate_table, "version", "unknown")
      or "unknown"
    )
    resolved_usage_dlq_path = (
      Path(usage_ledger_dlq_path).expanduser() if usage_ledger_dlq_path is not None else DEFAULT_USAGE_DLQ_PATH
    )

    async def _combined_on_usage(event: UsageEvent) -> None:
      if usage_ledger is not None:
        await usage_ledger.record(event)
      if on_usage is not None:
        try:
          result = on_usage(event)
          if inspect.isawaitable(result):
            await result
        except Exception as exc:
          if usage_ledger is None:
            raise
          log.warning(
            "on_usage observer failed after ledger record (non-fatal) | exception_type=%s",
            type(exc).__name__,
          )

    async def _combined_on_session_summary(summary: SessionUsageSummary) -> None:
      # Each delegated child delivers its own summary through this hook; the
      # session's cached usage is the whole dispatch tree's total.
      if summary.session_id == session.session_id:
        root_runner = runner_ref[0]
        fleet = (
          getattr(root_runner, "_session_usage_summary", None)
          if root_runner is not None
          else None
        )
        session.cached_usage = fleet or summary
      if on_session_summary is not None:
        result = on_session_summary(summary)
        if inspect.isawaitable(result):
          await result

    def _build_runner(event_log, session_id: str, started_at: float | None = None) -> AgentRunner:
      resolved_started_at = float(started_at if started_at is not None else session.created_at)
      agent_session_log = (
        _easy_session_log(
          session,
          base_dir=resolved_session_log_base_dir,
        )
        if resolved_session_log_base_dir is not None
        else None
      )
      dispatcher_deps = GatewayDispatcherDeps(
        mcp_client=mcp_client or _NullMcpClient(),
        approval_store=None,
        approval_policy=None,
        mcp_meta_inject_servers=frozenset(),
      )
      principal = InvocationPrincipal.from_session(
        session,
        approval_key_qualifier=approval_qualifier,
      )
      dispatcher = build_tool_dispatcher(
        capability_bind=capability_execution.bind,
        deps=dispatcher_deps,
        principal=principal,
        profile="chat_embedded",
        local_tool_handlers=local_handlers,
        needs_approval=_needs_approval,
        event_log=event_log,
        session_id=session_id,
        mcp_session_inject_servers=mcp_session_inject_servers,
        # The embedding SDK runner has no research workspace or source store,
        # so it declares no citation registry (UNC-FMS 2ac8f992). An easy
        # runner given FMS tools with a real workspace declares RUN instead.
        run_context=RunContext(
          user_id=session_owner_user_id(session),
          request_id=session_id,
          session_id=session_id,
          run_id=session_id,
          profile="chat_embedded",
          profile_name=agent_type,
          registry_scope=NoRegistryScope(),
        ),
        get_tool_definitions=_get_tool_defs,
        commercial_work_start=request.commercial_work_start,
        commercial_irreversible_recheck=(
          commercial_work_start_gate.recheck_irreversible
          if commercial_work_start_gate is not None
          else None
        ),
        commercial_mcp_servers=commercial_mcp_servers,
      )
      configured_spill_sink = build_spill_sink(
        SimpleNamespace(workspace=spill_workspace),
        run_id=session_id,
        available_tool_names={
          name
          for tool_def in _get_tool_defs()
          if isinstance(tool_def, dict)
          and isinstance((name := tool_def.get("name")), str)
        },
      )
      session.tool_result_spill_sink = configured_spill_sink
      from model_authority.selection import capture_selection_snapshot

      context = root_context(
        session,
        withheld_tools=frozenset(),
        research_file_id=None,
        selection_snapshot=capture_selection_snapshot(
          capability_execution_resolver.selection_policy,
        ),
        selection_provenance=request.selection_provenance,
      )
      root_inbox: asyncio.Queue[ParentMessage] = asyncio.Queue(maxsize=64)
      runner = AgentRunner(
        event_log=event_log,
        dispatcher=dispatcher,
        gateway_session=session,
        session_id=session_id,
        started_at=resolved_started_at,
        capability_execution=capability_execution,
        allow_stub_response=False,
        mcp_client=mcp_client,
        get_tool_definitions=_get_tool_defs,
        on_tool_result=_combined_on_tool_result,
        on_usage=_combined_on_usage if usage_ledger is not None or on_usage is not None else None,
        on_session_summary=_combined_on_session_summary,
        on_tool_timing=on_tool_timing,
        user_id=session_owner_user_id(session),
        request_id=request.request_id,
        billing_mode=resolved_billing_mode,
        rate_table_version=resolved_rate_table_version,
        channel=channel,
        usage_ledger_dlq_path=resolved_usage_dlq_path,
        coordinator=coordinator,
        agent_session_log=agent_session_log,
        code_execution_spill_dir_provider=configured_spill_sink,
        message_inbox=root_inbox,
        commercial_usage_producer=commercial_usage_producer,
        containment=containment,
      )
      job_id = context.job_id
      assert job_id is not None, "the executing job must have an admitted identity"
      runner._task_registry.bind_owner(RegistryOwner(
        job_id=job_id,
        tenant=lambda: current_parent_context(session).tenant,
        inbox=root_inbox,
        spill_sink=configured_spill_sink,
      ))
      runner_ref[0] = runner
      return runner

    return ChatRuntime(
      system_prompt=system_prompt,
      build_runner=_build_runner,
      capability_execution=capability_execution,
      get_tool_definitions=_get_tool_defs,
    )

  async def _combined_startup() -> None:
    if commercial_authority_subscriber is not None and authority_task[0] is None:
      authority_stop.clear()
      await commercial_authority_subscriber.catch_up()
      authority_task[0] = asyncio.create_task(
        commercial_authority_subscriber.run_forever(authority_stop),
        name="commercial-authority-subscriber",
      )
    if mcp_client is not None:
      await mcp_client.startup()
    if on_startup is not None:
      result = on_startup()
      if inspect.isawaitable(result):
        await result
    if commercial_usage_shipper is not None and shipper_task[0] is None:
      shipper_stop.clear()
      shipper_task[0] = asyncio.create_task(
        commercial_usage_shipper.run_forever(shipper_stop),
        name="commercial-usage-shipper",
      )
      shipper_task[0].add_done_callback(_report_shipper_exit)
    if (
      commercial_usage_reconciliation_shipper is not None
      and reconciliation_shipper_task[0] is None
    ):
      shipper_stop.clear()
      reconciliation_shipper_task[0] = asyncio.create_task(
        commercial_usage_reconciliation_shipper.run_forever(shipper_stop),
        name="commercial-usage-reconciliation-shipper",
      )
      reconciliation_shipper_task[0].add_done_callback(
        _report_reconciliation_shipper_exit
      )

  async def _combined_shutdown() -> None:
    if authority_task[0] is not None:
      authority_stop.set()
      await authority_task[0]
      authority_task[0] = None
    if shipper_task[0] is not None:
      shipper_stop.set()
      try:
        await shipper_task[0]
      except Exception as exc:
        log.error(
          "commercial usage shipper stopped with an error | exception_type=%s",
          type(exc).__name__,
        )
      shipper_task[0] = None
    if reconciliation_shipper_task[0] is not None:
      shipper_stop.set()
      try:
        await reconciliation_shipper_task[0]
      except Exception as exc:
        log.error(
          "commercial reconciliation shipper stopped with an error | exception_type=%s",
          type(exc).__name__,
        )
      reconciliation_shipper_task[0] = None
    if code_execution and app_ref[0] is not None:
      from .code_execution import cleanup_code_execution

      session_store = app_ref[0].state.auth.session_store
      for session in list(session_store.sessions.values()):
        await cleanup_code_execution(session)
    if on_shutdown is not None:
      result = on_shutdown()
      if inspect.isawaitable(result):
        await result
    if mcp_client is not None:
      await mcp_client.shutdown()

  app = create_gateway_app(
    GatewayServerConfig(
      jwt_secret=jwt_secret or secrets.token_hex(32),
      valid_api_keys=valid_api_keys or set(),
      session_ttl=session_ttl,
      cors_origins=["*"] if cors_origins is None else cors_origins,
      build_chat_runtime=_build_chat_runtime,
      default_provider=provider_instance,
      tenant_id=tenant_id,
      allow_service_credentials_for_interactive=True,
      credentials_resolver=credentials_resolver,
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=model_selection_policy,
      service_provider_handles={
        capability_entry.provider: service_credential_handle
      },
      service_auth_config_resolver=_materialize_service_credential,
      commercial_work_start_gate=commercial_work_start_gate,
      mcp_client=mcp_client,
      on_startup=_combined_startup,
      on_shutdown=_combined_shutdown,
      prefix=prefix,
    )
  )
  app_ref[0] = app

  if code_execution:
    from .code_execution import cleanup_code_execution

    session_store = app.state.auth.session_store
    session_store.add_on_expiry(cleanup_code_execution)

  if mcp_session_inject_servers and mcp_client is not None:
    session_store = app.state.auth.session_store

    async def _on_expiry_with_mcp_session_cleanup(session: GatewaySession) -> None:
      for server_name in mcp_session_inject_servers:
        close_tool = mcp_client.resolve_tool_name(server_name, f"{server_name}_close_session")
        if close_tool:
          _result, err = await mcp_client.call_tool(close_tool, {"_session_id": session.session_id})
          if err:
            log.warning(
              "MCP session cleanup failed for %s/%s | error=true",
              server_name,
              session.session_id,
            )
        else:
          log.debug("No close_session tool for %s; session cleanup skipped", server_name)

    session_store.add_on_expiry(_on_expiry_with_mcp_session_cleanup)

  return app


__all__ = ["create_agent"]
