"""Gateway-side MCP client for stdio and streamable HTTP.

Owns per-user sessions and catalog publication; mcp_client_config owns reconnect
classification. Reconnecting must never authorize unsafe tool-call replay.
Every connection's transport contexts are entered and exited by one host task
that mcp_client_connections owns, never by a caller's: exiting them from
anywhere else cancels the task that entered them.
See packages/agent-gateway/docs/architecture.md.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import hmac
import json
import logging
import os
import random
import stat
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import AbstractSet, Any, Callable, cast, Coroutine, Dict, List, Literal, Mapping, Sequence, Set, Tuple, TypedDict

import httpx
import httpx2
from fastmcp.client.auth.oauth import OAuth as FastMCPOAuth
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED
from typing_extensions import TypeIs

from agent_workflow_contracts.tool_registration import (
  McpInputPreparationRoute,
  ToolRegistrationCatalog,
  ToolRegistrationDeclaration,
  index_mcp_input_preparation_routes,
  validate_tool_registration_catalog,
)

from . import mcp_client_catalog as _catalog_helpers
from . import mcp_client_connections as _connection_helpers
from . import mcp_client_config as _config_helpers
from . import mcp_client_errors as _error_helpers
from . import mcp_client_oauth_storage as _oauth_storage
from . import mcp_client_runtime as _runtime_helpers
from . import mcp_client_startup as _startup_helpers
from .approval_policy import bounded_approval_display, sha256_args
from .single_user_policy import approval_constraint_for_mode, needs_human_approval
from .autonomous_claim_broker import AutonomousClaimSigner
from .autonomous_runner_claims import get_agent_api_claim_ttl_seconds
from .claim_signing_authority import (
  MCP_CATALOG_PRINCIPAL,
  GatewayUserClaimSigner,
  UserClaimHttpAuth,
  configured_gateway_claim_signing_authority,
  sign_gateway_user_claim,
)
from hank_model_transport.policy_imports import load_server_policy_helpers, update_mcp_tool_metadata
from hank_model_transport.providers.anthropic_oauth import (
  ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES,
  ANTHROPIC_STORE_BASE_ENV,
)
from hank_model_transport.providers.credential_pool import scope_admits_operator_seats
from hank_model_transport.user_runtime_credentials import load_user_runtime_credentials
from .tool_definition import LiveToolRouteBinding, OriginatedToolDefinition
from .tool_dispatch_classification import (
  OUTCOME_OK,
  ToolResultSettlement,
)
from .tool_registration import (
  RefusedMcpRoute,
  RegisteredMcpToolDescriptor,
  UnknownRegisteredMcpToolDescriptorError,
  compile_registered_mcp_tool_descriptors,
)
from .tool_policy_registry import (
  ApprovalCacheKeyCall,
  InputPreparationCall,
  OutcomeCall,
  PlanDecision,
  PlanningCall,
  PreparedToolCall,
  RedactionCall,
  SourceIdentityCall,
  ToolInputPreparationError,
  ToolPolicyImplementationRegistry,
  ToolPolicyResultError,
)
from .ttl_policy import (
  GSHEETS_BROKER_SESSION_TTL,
  TtlResolver,
  default_ttl_resolver,
  resolve_ttl_seconds,
)

log = logging.getLogger("agent_gateway.mcp_client")
_UNSET: _config_helpers.McpConfigPathUnset = _config_helpers.UNSET
_STREAMABLE_HTTP_TYPES = _config_helpers.STREAMABLE_HTTP_TYPES
_SUPPORTED_SERVER_TYPES = _config_helpers.SUPPORTED_SERVER_TYPES
_DEFAULT_ENV_ALLOWLIST = _config_helpers.DEFAULT_ENV_ALLOWLIST
_MCP_CLOSE_TIMEOUT_SECONDS = 5.0
_MCP_TOOL_CANCEL_GRACE_SECONDS = 1.0
GSHEETS_BROKER_SCOPE = "https://www.googleapis.com/auth/spreadsheets"
_GSHEETS_SERVER_NAME = "gsheets-mcp"
_GSHEETS_BROKER_READ_TOOLS = frozenset({
  "gsheets_list_tabs",
  "gsheets_read_range",
})
_GSHEETS_BROKER_WRITE_TOOLS = frozenset({
  "gsheets_append_rows",
  "gsheets_clear_range",
  "gsheets_copy_spreadsheet",
  "gsheets_create_spreadsheet",
  "gsheets_recalculate_range",
  "gsheets_write_range",
})
_GSHEETS_BROKER_TOOLS = _GSHEETS_BROKER_READ_TOOLS | _GSHEETS_BROKER_WRITE_TOOLS
_READ_ONLY_POLICY_CLASSES = frozenset({"read", "pure_transform"})
_AUTOMATIC_REPLAY_EFFECTS = frozenset({"read", "pure_transform", "support"})
# The state a stdio server's diagnostic carries from the moment its child is lost
# (or its startup connect failed) until a replacement publishes.
_STDIO_RECONNECTING = "reconnecting"
PER_USER_SESSION_TTL_SECONDS = 60 * 60
PER_USER_EXPIRY_MARGIN_SECONDS = 5 * 60
PER_USER_IDLE_REAP_SECONDS = 30 * 60
PER_USER_REAPER_INTERVAL_SECONDS = 60.0
# One connection per (server, user), a stdio child process or a streamable-HTTP
# connection: this bounds the host's process and socket count, a resource fact,
# not a policy verdict. A full pool first evicts its
# least-recently-used idle instance; only when every instance is running a call
# does a new user wait, and the error then carries the pool's count.
PER_USER_INSTANCE_CAP = 32
PER_USER_DRAIN_POLL_SECONDS = 0.05
_MCP_CONFIG_SNAPSHOTS: dict[Path, bytes] = {}
_MCP_CONFIG_SNAPSHOT_LOCK = threading.Lock()


class McpConfigNotRegularFileError(OSError):
  """The selected MCP configuration exists but is not a regular file."""


def mcp_config_snapshot(config_path: Path) -> bytes:
  """The first successful physical read of a resolved path in this process.

  Placement, startup, product digest logging and parent-side child environment
  projection share these immutable bytes. A failed read never claims a path.
  """
  resolved = config_path.resolve()
  with _MCP_CONFIG_SNAPSHOT_LOCK:
    if resolved in _MCP_CONFIG_SNAPSHOTS:
      return _MCP_CONFIG_SNAPSHOTS[resolved]
    if not stat.S_ISREG(resolved.stat().st_mode):
      raise McpConfigNotRegularFileError(str(resolved))
    content = resolved.read_bytes()
    _MCP_CONFIG_SNAPSHOTS[resolved] = content
    return content


def reset_mcp_config_snapshots() -> None:
  """Tests replacing configuration at an already-read path must reset explicitly.

  Production configuration changes require a new process, not a file rewrite.
  """
  with _MCP_CONFIG_SNAPSHOT_LOCK:
    _MCP_CONFIG_SNAPSHOTS.clear()


class _RunScopedExpansion(dict):
  """Startup/connect mapping. Not the gateway's full ambient environ."""

def _oauth_credential_env_names() -> frozenset[str]:
  """Pool credential names. ``USER_DATA_DIR`` is a state root, not a seat."""
  return ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES - {ANTHROPIC_STORE_BASE_ENV}



def _is_streamable_http_config(config: Mapping[str, Any]) -> bool:
  return str(config.get("type", "stdio")).strip().lower() in _STREAMABLE_HTTP_TYPES


@dataclass
class McpInvocationReport:
  """Invocation-local output from the MCP call owner, not replay authority.

  Start with ``certainty="settled"`` because nothing has been sent. Creating
  the SDK call task makes the outcome unknown; receiving its validated result
  settles it, including error responses. SDK validation failures stay unknown.
  An attempt whose request the HTTP transport saw fail before any byte of it
  was written (``ToolCallSendObservation.never_sent``) sent nothing and returns
  the certainty it started with. A retry without a result must not erase an
  earlier unknown outcome.
  ``replays_dropped_stream`` records the owner's own decision for this call:
  whether a dropped response stream is answered by one replay on a fresh
  session (a declared idempotent read). A call it does not replay and that
  ends ``unknown`` may have run.
  """

  certainty: Literal["settled", "unknown"]
  replays_dropped_stream: bool = False


class _McpCallKwargs(TypedDict, total=False):
  read_timeout_seconds: None
  meta: dict[str, object]


def _is_exact_prepared_tool_call(value: object) -> TypeIs[PreparedToolCall]:
  return type(value) is PreparedToolCall
def _resolve_mcp_config_path(
  config_path: _config_helpers.McpConfigPathInput = _UNSET,
) -> Path | None:
  return _config_helpers.resolve_mcp_config_path(
    config_path,
    unset=_UNSET,
    environ=os.environ,
  )


_McpStdioTerminationFallbackFilter = _runtime_helpers.McpStdioTerminationFallbackFilter


def _suppress_mcp_stdio_termination_fallback_warnings():
  return _runtime_helpers.suppress_mcp_stdio_termination_fallback_warnings(logging.getLogger, _McpStdioTerminationFallbackFilter)


def _build_mcp_env(
  server_env: Dict[str, Any] | None,
  *,
  environ: Mapping[str, str],
  base_environ: Mapping[str, str] | None = None,
  absent: frozenset[str] = frozenset(),
) -> Dict[str, str]:
  return _config_helpers.build_mcp_env(
    server_env if isinstance(server_env, dict) else None,
    environ=environ,
    base_environ=os.environ if base_environ is None else base_environ,
    absent=absent,
  )


def _build_http_headers(
  headers: Dict[str, Any] | None,
  *,
  environ: Mapping[str, str],
) -> Dict[str, str]:
  return _config_helpers.build_http_headers(
    headers if isinstance(headers, dict) else None,
    environ=environ,
  )


def _is_dropped_response_stream(exc: BaseException) -> bool:
  """A streamable-HTTP response stream that closed with no response (the SDK's synthesized error)."""
  return any(
    isinstance(candidate, MCPError)
    and candidate.code == CONNECTION_CLOSED
    and "stream ended without a response" in str(candidate).lower()
    for candidate in _config_helpers.iter_exception_tree(exc)
  )


# The SDK logs the exception that ended a POST's SSE response at debug, then
# answers the request with the synthesized "stream ended without a response";
# that record is the only place the cause (an oversized event's ``SSEError``,
# a peer reset) exists.
_SDK_STREAMABLE_HTTP_LOGGER = "mcp.client.streamable_http"
_SDK_SSE_STREAM_ENDED = "SSE stream ended"


class _DroppedResponseStreamCause(logging.Filter):
  """Raise the SDK's "SSE stream ended" record to one WARNING line; hold its other records at the logger's prior floor."""

  def __init__(self, logger: logging.Logger, prior_level: int) -> None:
    super().__init__()
    self._logger = logger
    self._prior_level = prior_level

  def _floor(self) -> int:
    if self._prior_level != logging.NOTSET:
      return self._prior_level
    parent = self._logger.parent
    return parent.getEffectiveLevel() if parent is not None else logging.WARNING

  def filter(self, record: logging.LogRecord) -> bool:
    exc = record.exc_info[1] if record.exc_info else None
    if record.msg != _SDK_SSE_STREAM_ENDED or exc is None:
      return record.levelno >= self._floor()
    where = ""
    if isinstance(exc, httpx2.RequestError):
      try:
        url = exc.request.url
      except RuntimeError:
        pass
      else:
        # Host and path only: a query or userinfo can carry a credential.
        where = f" from {url.scheme}://{url.netloc.decode('ascii')}{url.path}"
    record.msg = "MCP response stream ended without a response%s: %s: %s"
    record.args = (where, type(exc).__name__, exc)
    record.exc_info = None
    record.exc_text = None
    record.levelno = logging.WARNING
    record.levelname = logging.getLevelName(logging.WARNING)
    return True


def _surface_dropped_response_stream_causes() -> None:
  """Let the SDK's debug record of a dropped response stream reach the gateway log at WARNING, once per process."""
  logger = logging.getLogger(_SDK_STREAMABLE_HTTP_LOGGER)
  if any(isinstance(existing, _DroppedResponseStreamCause) for existing in logger.filters):
    return
  logger.addFilter(_DroppedResponseStreamCause(logger, logger.level))
  logger.setLevel(logging.DEBUG)


def _stdio_recovery_delay(attempt: int) -> float:
  """Pause between recovery rounds for a down stdio server: bounded, never a verdict."""
  base = _config_helpers.env_nonnegative_float(
    "MCP_STDIO_RECOVERY_BACKOFF_S", 5.0, environ=os.environ, logger=log,
  )
  cap = _config_helpers.env_nonnegative_float(
    "MCP_STDIO_RECOVERY_BACKOFF_MAX_S", 60.0, environ=os.environ, logger=log,
  )
  return min(cap, base * (2 ** min(attempt, 16)))


def _stdio_connect_retries() -> int:
  return _config_helpers.stdio_connect_retries(environ=os.environ, logger=log)


def _stdio_connect_retry_delay(attempt: int) -> float:
  return _config_helpers.stdio_connect_retry_delay(
    attempt,
    environ=os.environ,
    logger=log,
    jitter_fn=random.uniform,
  )


def _stdio_connect_stabilize_delay() -> float:
  return _config_helpers.stdio_connect_stabilize_delay(environ=os.environ, logger=log)


def _startup_concurrency_limit() -> int:
  return _config_helpers.startup_concurrency_limit(environ=os.environ, logger=log)


def _is_retryable_stdio_connect_error(exc: BaseException) -> bool:
  return _config_helpers.is_retryable_stdio_connect_error(exc)


def _is_retryable_stdio_startup_error(exc: BaseException) -> bool:
  return _config_helpers.is_retryable_stdio_startup_error(exc)


def _consume_mcp_tool_call_result(task: asyncio.Task[Any]) -> None:
  _runtime_helpers.consume_mcp_tool_call_result(task, logger=log)


def _safe_cache_name(name: str) -> str:
  return _config_helpers.safe_cache_name(name)


class _JsonFileKeyValue(_oauth_storage.JsonFileKeyValue):
  def _replace_file(self, tmp_path: Path, path: Path) -> None:
    os.replace(tmp_path, path)

  def _time(self) -> float:
    return time.time()



def _classify_exception(exc: Exception, msg: str) -> str:
  return _error_helpers.classify_exception(exc, msg)


def _classify_mcp_error(message: str) -> str:
  return _error_helpers.classify_mcp_error(message)


def _tool_error_from_exception(exc: Exception) -> dict[str, str]:
  """Project a failed MCP call's exception; the message always names its class.

  Transport exceptions such as anyio's ClosedResourceError stringify empty, so
  ``str(exc)`` alone leaves the caller no why-not.
  """
  detail = str(exc)
  return {
    "code": "tool_error",
    "sub_code": _classify_exception(exc, detail),
    "message": ": ".join(filter(None, (type(exc).__name__, detail))),
  }



def _is_sheets_transport_failure(exc: BaseException) -> bool:
  return _is_retryable_stdio_startup_error(exc)


def _sheets_structured_error(
  result: _connection_helpers.McpToolCallResult,
  *,
  expected_operation: str,
) -> dict[str, Any] | None:
  payload = result.structured_content
  if not isinstance(payload, dict) or payload.get("status") != "error":
    return None
  operation = payload.get("operation")
  error = payload.get("error")
  if operation != expected_operation or not isinstance(error, dict):
    return None
  code = error.get("code")
  message = error.get("message")
  outcome = error.get("outcome")
  retry = error.get("retry")
  if not isinstance(code, str) or not code or not isinstance(message, str) or not message:
    return None
  if not isinstance(outcome, dict) or not isinstance(retry, dict):
    return None
  if outcome.get("state") not in {"not_started", "unchanged", "uncertain", "partial", "restored"}:
    return None
  if not isinstance(outcome.get("phase"), str) or not isinstance(outcome.get("mutation_may_have_occurred"), bool):
    return None
  if not isinstance(retry.get("safe"), bool) or not isinstance(retry.get("automatic"), bool):
    return None
  if not isinstance(retry.get("action"), str) or "retry_after_seconds" not in retry:
    return None
  if "validation" not in error or "recovery" not in error:
    return None
  return copy.deepcopy(payload)


def _sheets_gateway_error(payload: dict[str, Any]) -> dict[str, Any]:
  error = payload["error"]
  return {
    "code": "mcp_tool_error",
    "sub_code": error["code"],
    "message": error["message"],
    "data": copy.deepcopy(payload),
  }


def _gateway_sheets_error_payload(
  operation: str,
  *,
  code: str,
  message: str,
  outcome_state: str,
  phase: str,
  mutation_may_have_occurred: bool,
  retry_safe: bool,
  retry_automatic: bool,
  retry_action: str,
) -> dict[str, Any]:
  return {
    "status": "error",
    "operation": operation,
    "error": {
      "code": code,
      "message": message,
      "outcome": {
        "state": outcome_state,
        "phase": phase,
        "mutation_may_have_occurred": mutation_may_have_occurred,
      },
      "retry": {
        "safe": retry_safe,
        "automatic": retry_automatic,
        "action": retry_action,
        "retry_after_seconds": None,
      },
      "validation": None,
      "recovery": None,
    },
  }


def _sheets_error_allows_automatic_read_retry(
  payload: dict[str, Any],
  policy_class: str | None,
) -> bool:
  error = payload.get("error")
  if not isinstance(error, dict) or policy_class not in _READ_ONLY_POLICY_CLASSES:
    return False
  outcome = error.get("outcome")
  retry = error.get("retry")
  return bool(
    isinstance(outcome, dict)
    and outcome.get("state") == "not_started"
    and isinstance(retry, dict)
    and retry.get("safe") is True
    and retry.get("automatic") is True
  )


def _startup_failure_from_exception(exc: BaseException) -> Dict[str, Any]:
  return _error_helpers.startup_failure_from_exception(
    exc,
    is_retryable_stdio_connect_error=_is_retryable_stdio_connect_error,
  )


def _preflight_stdio_executable(
  command: str,
  args: Sequence[str],
  env: Mapping[str, str],
) -> None:
  missing = _config_helpers.resolve_missing_stdio_executable(command, args, env)
  if missing is not None:
    raise _error_helpers.McpExecutableMissingError(missing)


@dataclass
class _ServerState:
  name: str
  session: _connection_helpers.McpClientSession
  exit_contexts: List[Any]
  tool_definitions: List[Dict[str, Any]]
  tool_names: Set[str]
  tool_prefix: str = ""
  config: Dict[str, Any] | None = None
  exported_tool_names: frozenset[str] | None = None
  tool_metadata: Mapping[str, Mapping[str, Any] | None] = field(default_factory=dict)
  code_dispositions: Mapping[str, str | None] = field(default_factory=dict)
  stdio_eof: asyncio.Event | None = None
  stdio_receive_done: asyncio.Event | None = None
  stdio_watch_task: asyncio.Task[Any] | None = None
  reconnect_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
  published_tool_definitions: List[Dict[str, Any]] = field(init=False)

  def __post_init__(self) -> None:
    names = (
      self.tool_names
      if self.exported_tool_names is None
      else self.exported_tool_names
    )
    self.exported_tool_names = frozenset(names)
    self.published_tool_definitions = self.tool_definitions


@dataclass
class _ConnectedServerState(_ServerState):
  session: _connection_helpers.McpClientSession


def _consume_future_exception(future: "asyncio.Future[Any]") -> None:
  """Mark a spawn result retrieved so an abandoned spawn logs no stray warning."""
  if not future.cancelled():
    future.exception()


class _PerUserChildHost:
  """One task owns a per-user child's lifecycle, from its startup to its close.

  The transport contexts themselves are entered and exited by the connection
  layer's own host task (`mcp_client_connections._TransportHost`). This host
  carries what is per-user: the caller's hand-off (`ready`), the retirement
  request, and a task that outlives an abandoned startup, which holds the
  child's instance-cap slot until the child is let go.
  """

  def __init__(self, server_name: str, user_id: str) -> None:
    self.server_name = server_name
    self.user_id = user_id
    self.task: asyncio.Task[None] | None = None
    self.ready: asyncio.Future[_ConnectedServerState] = (
      asyncio.get_running_loop().create_future()
    )
    self.ready.add_done_callback(_consume_future_exception)
    self.close_requested = asyncio.Event()
    self.closed = asyncio.Event()

  def start(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
    task = asyncio.ensure_future(coro)
    task.add_done_callback(self._settle)
    self.task = task
    return task

  def _settle(self, _task: asyncio.Task[None]) -> None:
    """However the host task ends, everyone waiting on this child ends with it."""
    if not self.ready.done():
      self.ready.cancel()
    self.closed.set()

  def request_close(self) -> None:
    """Ask for this child to be retired.

    Never a cancellation of the host task, and never a deadline over it:
    cancelling a host mid-teardown interrupts the very cleanup that reaps the
    child, and one cancelled before its coroutine runs leaves its waiters
    unsettled. A startup still in flight runs to its own end and the close is
    waiting for it there. The connection layer's startup timeouts are per
    request, so they do not bound a server that pages its tool catalog without
    end; that loop carries its own page ceiling in
    `mcp_client_connections.initialize_session_state`, which is where the bound
    belongs — not here, where a deadline would surround the startup's own
    teardown.
    """
    self.close_requested.set()

  async def close(self) -> None:
    self.request_close()
    await self.closed.wait()


@dataclass
class _PerUserServerState:
  server: _ServerState
  expires_at: float
  last_used_at: float
  active_calls: int = 0
  draining: bool = False
  binding_fingerprint: bytes | None = None
  host: _PerUserChildHost | None = None


@dataclass(frozen=True, slots=True)
class _PerUserGatewaySubject:
  """Identity from an authenticated session or a bound one-user HTTP signer.

  `user_id`/`user_email` key and project a per-user stdio child. The claim
  pair carries the session's signed identity or the HTTP signer's bound
  identity, matching the subject of a placed runtime's derived claim key.
  """

  user_id: str
  user_email: str | None = None
  claim_user_id: str | None = None
  claim_user_email: str | None = None

  @classmethod
  def from_gateway_session(cls, session: Any) -> "_PerUserGatewaySubject":
    from .session import GatewaySession

    if not isinstance(session, GatewaySession):
      raise ValueError("per-user MCP requires a gateway session")
    risk_user_id = session.risk_user_id
    owner_user_id = str(session.owner_user_id or "").strip()
    if (
      isinstance(risk_user_id, bool)
      or not isinstance(risk_user_id, int)
      or risk_user_id <= 0
      or owner_user_id != str(risk_user_id)
    ):
      raise ValueError("gateway session has no canonical per-user subject")
    user_email = str(session.user_email or "").strip().lower() or None
    # The claim names the person by Risk's users.id, the id it is checked equal to above, never
    # the gateway's own name for the session's user (a roster slug at the relay door): Risk keys a
    # person's state by that id (Risk's isolation design, D1).
    return cls(
      user_id=owner_user_id,
      user_email=user_email,
      claim_user_id=owner_user_id,
      claim_user_email=session.user_email or None,
    )


class _PerUserMcpError(RuntimeError):
  def __init__(self, code: str, message: str | None = None) -> None:
    super().__init__(message or code)
    self.code = code


def registered_mcp_dispatch_scope(
  *,
  user_id: str,
  dispatch_scope: Mapping[str, object] | None,
) -> Mapping[str, object]:
  """Bind trusted runtime identity to the existing session dispatch scope."""

  normalized_user_id = str(user_id or "").strip()
  if not normalized_user_id:
    raise ValueError("registered MCP dispatch scope requires a trusted user")
  if dispatch_scope is not None and not isinstance(dispatch_scope, Mapping):
    raise TypeError("registered MCP session dispatch scope must be a mapping")
  return MappingProxyType({
    **dict(dispatch_scope or {}),
    "user_id": normalized_user_id,
  })


@dataclass(frozen=True, slots=True)
class RegisteredMcpRawPatchAuthorization:
  """Exact durable authorization material emitted by raw-patch planning."""

  approval_identity: Mapping[str, object]
  approval_arguments: Mapping[str, object]
  approval_arguments_hash: str
  prepared_payload: bytes

  def materialize_approval_arguments(self) -> dict[str, object]:
    return PreparedToolCall(self.approval_arguments).materialize_input()

  def materialize_approval_display(self) -> dict[str, object]:
    """The bounded copy a person reads and the audit log persists.

    ``approval_arguments_hash`` binds the exact arguments; this projection only
    abbreviates long strings (each keeps its length and SHA-256) so a plan that
    carries a whole filing cannot exceed the approval audit record limit.
    """

    display = bounded_approval_display(self.materialize_approval_arguments())
    assert isinstance(display, dict)
    return display

  @classmethod
  def from_plan_decision(
    cls,
    decision: PlanDecision,
  ) -> "RegisteredMcpRawPatchAuthorization":
    if decision.kind != "prepared_plan" or decision.prepared_plan is None:
      raise ValueError(
        "prepared MCP authorization requires an exact prepared-plan decision"
      )
    plan = decision.prepared_plan
    if (
      plan.get("schema_version")
      != "registered-mcp-raw-patch-authorization.v1"
    ):
      raise ValueError("prepared raw-patch authorization schema is unsupported")
    approval_identity = plan.get("approval_identity")
    approval_arguments = plan.get("approval_arguments")
    encoded_payload = plan.get("prepared_payload_base64")
    if not isinstance(approval_identity, Mapping):
      raise TypeError("prepared MCP approval identity must be a mapping")
    if not isinstance(approval_arguments, Mapping):
      raise TypeError("prepared MCP approval arguments must be a mapping")
    if type(encoded_payload) is not str or not encoded_payload:
      raise TypeError("prepared MCP authorization payload must be base64 text")
    try:
      prepared_payload = base64.b64decode(encoded_payload, validate=True)
    except (ValueError, TypeError) as exc:
      raise ValueError(
        "prepared MCP authorization payload is not canonical base64"
      ) from exc
    if not prepared_payload:
      raise ValueError("prepared MCP authorization payload must not be empty")
    frozen_approval_arguments = PreparedToolCall(approval_arguments)
    return cls(
      approval_identity=approval_identity,
      approval_arguments=frozen_approval_arguments.prepared_input,
      approval_arguments_hash=sha256_args(
        frozen_approval_arguments.materialize_input()
      ),
      prepared_payload=prepared_payload,
    )


@dataclass(frozen=True, slots=True)
class RegisteredMcpDirectToolCall:
  """One immutable registered MCP call without an executable plan."""

  descriptor: RegisteredMcpToolDescriptor
  prepared_call: PreparedToolCall
  planning: PlanDecision
  approval_required: bool
  approval_reuse_key: str | None

  @property
  def prepared_authorization(self) -> None:
    return None


@dataclass(frozen=True, slots=True)
class RegisteredMcpPlannedToolCall:
  """One immutable registered MCP plan that always uses durable approval."""

  descriptor: RegisteredMcpToolDescriptor
  prepared_call: PreparedToolCall
  planning: PlanDecision
  prepared_authorization: RegisteredMcpRawPatchAuthorization
  approval_reuse_key: str | None

  @property
  def approval_required(self) -> bool:
    return True

  def materialize_authorized_input(
    self,
    approval_id: str,
  ) -> dict[str, object]:
    """Mint the registered post-approval credential into provider input.

    The credential names the approval the call was authorized under, never the
    provider's tool call id, which repeats across runs.
    """

    prepared = self.prepared_call.materialize_input()
    from .raw_patch_authorization_store import encode_reference

    return {
      **prepared,
      "authorization_ref": encode_reference(approval_id),
    }


RegisteredMcpToolCall = (
  RegisteredMcpDirectToolCall | RegisteredMcpPlannedToolCall
)
RegisteredSdkMcpToolCall = RegisteredMcpToolCall


@dataclass(frozen=True)
class _DeclaredDownTool:
  """A registration-declared tool of a stdio server whose startup connect failed."""

  server_name: str
  logical_server_id: str
  declaration: ToolRegistrationDeclaration


@dataclass(frozen=True)
class _AttestedPolicyNames:
  """Each server's exposed name -> logical policy name, as one published topology attests it."""

  definitions: tuple[object, ...]
  routing: tuple[Dict[str, str], ...]
  by_server: Dict[str, Mapping[str, str]]


class McpClientManager:
  """Manage MCP server lifecycles and tool routing.

  The manager can load servers from inline config, from `MCP_CONFIG_PATH`, or
  from an explicit alternate config path. With none of those inputs, it loads
  zero file-backed servers. On startup it connects to each allowed server,
  lists its tools, filters name collisions, and exposes a merged tool catalog
  to the runner.

  `inline_servers` is the easiest way to ship self-contained examples because it
  avoids any dependency on a separate config file.

  `provider_symbol_resolver` is an optional application-owned port. Without it,
  input-preparation routes leave symbols unchanged; the package never imports
  a product resolver or reads a product symbol cache.

  `default_tool_timeout`, `timeout_overrides`, `tool_timeout_overrides` and a
  registration's `*_timeout_seconds` are expected durations, not deadlines: a
  call past its expectation logs a warning and keeps waiting. Only the caller's
  `abort_event` cancels an MCP tool call.
  """

  def __init__(
    self,
    allowed_servers: AbstractSet[str] | None = None,
    builtin_tool_names: Set[str] | None = None,
    config_path: _config_helpers.McpConfigPathInput = _UNSET,
    inline_servers: Dict[str, Dict[str, Any]] | None = None,
    timeout_overrides: Mapping[str, float] | None = None,
    tool_timeout_overrides: Mapping[str, float] | None = None,
    server_aliases: Mapping[str, str] | None = None,
    logical_server_routes: Mapping[str, str] | None = None,
    logical_tool_aliases: Mapping[str, Mapping[str, str]] | None = None,
    input_preparation_routes: Sequence[McpInputPreparationRoute] = (),
    provider_ids_by_server: Dict[str, str] | None = None,
    server_env_passthrough: Mapping[str, AbstractSet[str]] | None = None,
    user_claim_signer: GatewayUserClaimSigner | AutonomousClaimSigner | None = None,
    ttl_resolver: TtlResolver | None = None,
    startup_timeout: int = 15,
    default_tool_timeout: int = 30,
    strip_input_fields: set[str] | None = None,
    tool_registration_catalog: ToolRegistrationCatalog | None = None,
    tool_policy_implementations: ToolPolicyImplementationRegistry | None = None,
    input_preparation_context_factory: Callable[
      [RegisteredMcpToolDescriptor, Mapping[str, object] | None], object
    ] | None = None,
    planning_context_factory: Callable[
      [RegisteredMcpToolDescriptor, PreparedToolCall, object | None], object
    ] | None = None,
    redaction_context_factory: Callable[
      [RegisteredMcpToolDescriptor], object
    ] | None = None,
    provider_symbol_resolver: Callable[[Any], Any] | None = None,
  ) -> None:
    _surface_dropped_response_stream_causes()
    self._lock = asyncio.Lock()
    self._started = False
    self._configured_transport_server_names: Set[str] | None = None
    self._servers: Dict[str, _ServerState] = {}
    self._per_user_servers: Dict[tuple[str, str], _PerUserServerState] = {}
    self._per_user_spawn_locks: Dict[tuple[str, str], asyncio.Lock] = {}
    self._per_user_spawn_reservations: Dict[str, int] = {}
    self._per_user_reaper_task: asyncio.Task[Any] | None = None
    self._per_user_hosts: Set[_PerUserChildHost] = set()
    self._drain_tasks: Set[asyncio.Task[Any]] = set()
    self._tool_definitions: List[Dict[str, Any]] = []
    self._tool_to_server: Dict[str, str] = {}
    self._prefixed_to_original: Dict[str, str] = {}
    self._mcp_tool_names: Set[str] = set()
    self._startup_diagnostics: Dict[str, Dict[str, Any]] = {}
    # Stdio servers whose startup connect failed, with the config that failed.
    # Its recovery task reconnects them off every call's path, through the same
    # owner that restores a child lost after startup.
    self._stdio_startup_failures: Dict[str, Dict[str, Any]] = {}
    # One task per startup-failed stdio server retries its connect off every
    # caller's path, in the same bounded rounds the EOF watch uses.
    self._stdio_startup_recovery_tasks: Dict[str, asyncio.Task[None]] = {}
    # Counts changes to which stdio servers are down after startup; readiness
    # rebuilds its MCP block from the live manager once this moves.
    self._recovery_generation = 0
    self._server_aliases = dict(server_aliases or {})
    self._logical_server_routes = dict(logical_server_routes or {})
    self._logical_tool_aliases = {
      server_name: dict(aliases)
      for server_name, aliases in dict(logical_tool_aliases or {}).items()
    }
    self._input_preparation_routes = index_mcp_input_preparation_routes(
      input_preparation_routes
    )
    self._provider_ids_by_server = {
      self._canonical_server_name(server_name): str(provider_id).strip()
      for server_name, provider_id in dict(provider_ids_by_server or {}).items()
      if str(provider_id).strip()
    }
    self._server_env_passthrough = {
      self._canonical_server_name(server_name): {str(env_name) for env_name in env_names}
      for server_name, env_names in dict(server_env_passthrough or {}).items()
    }
    # A manager built for one user (a run, or a single-user runtime) signs every
    # per-user streamable-HTTP request as that user. Without it the user is the
    # session's, bound to the process's configured claim-signing authority.
    self._user_claim_signer = user_claim_signer
    self._ttl_resolver = (
      ttl_resolver if ttl_resolver is not None else default_ttl_resolver
    )
    self._per_user_binding_hmac_key = os.urandom(32)
    self._logical_tool_definitions: Dict[str, List[Dict[str, Any]]] = {}
    self._logical_alias_generation: tuple[
      _catalog_helpers.LogicalToolAliasProvenance,
      ...,
    ] = ()
    self._tool_registration_catalog = (
      validate_tool_registration_catalog(tool_registration_catalog)
      if tool_registration_catalog is not None
      else None
    )
    if (tool_policy_implementations is None) != (
      input_preparation_context_factory is None
    ):
      raise ValueError(
        "tool policy implementations and input-preparation context factory "
        "must be provided together"
      )
    if (
      tool_policy_implementations is not None
      and type(tool_policy_implementations)
      is not ToolPolicyImplementationRegistry
    ):
      raise TypeError(
        "tool_policy_implementations must be an exact "
        "ToolPolicyImplementationRegistry"
      )
    if (
      input_preparation_context_factory is not None
      and not callable(input_preparation_context_factory)
    ):
      raise TypeError("input_preparation_context_factory must be callable")
    if planning_context_factory is not None and not callable(
      planning_context_factory
    ):
      raise TypeError("planning_context_factory must be callable")
    if (
      planning_context_factory is not None
      and tool_policy_implementations is None
    ):
      raise ValueError(
        "registered planning context requires tool policy implementations"
      )
    if redaction_context_factory is not None and not callable(
      redaction_context_factory
    ):
      raise TypeError("redaction_context_factory must be callable")
    if (
      redaction_context_factory is not None
      and tool_policy_implementations is None
    ):
      raise ValueError(
        "registered redaction context requires tool policy implementations"
      )
    if (
      tool_policy_implementations is not None
      and redaction_context_factory is None
    ):
      raise ValueError(
        "registered MCP policy runtime requires a redaction context factory"
      )
    if (
      tool_policy_implementations is not None
      and self._tool_registration_catalog is None
    ):
      raise ValueError(
        "registered input preparation requires a tool registration catalog"
      )
    if self._tool_registration_catalog is not None and self._input_preparation_routes:
      raise ValueError(
        "registered MCP input preparation cannot use legacy preparation routes"
      )
    if tool_policy_implementations is not None:
      assert self._tool_registration_catalog is not None
      tool_policy_implementations.validate_catalog(
        self._tool_registration_catalog
      )
    self._tool_policy_implementations = tool_policy_implementations
    self._input_preparation_context_factory = (
      input_preparation_context_factory
    )
    self._planning_context_factory = planning_context_factory
    self._redaction_context_factory = redaction_context_factory
    self._provider_symbol_resolver = provider_symbol_resolver
    if self._tool_registration_catalog is not None and (
      timeout_overrides or tool_timeout_overrides
    ):
      raise ValueError(
        "registered MCP timeouts must come only from the tool registration catalog"
      )
    self._registered_mcp_descriptors_by_exposed_name: Mapping[
      str,
      RegisteredMcpToolDescriptor,
    ] = MappingProxyType({})
    # Live routes with no exact static registration: out of the model-visible
    # surface, reported by readiness, answered with a typed call error.
    self._refused_mcp_routes: tuple[RefusedMcpRoute, ...] = ()
    # Tool names offered by two or more servers: withheld, reported by readiness.
    self._duplicate_tool_names: Dict[str, tuple[str, ...]] = {}
    self._dispatch_to_original: Dict[str, str] = {}
    self._allowed_servers = self._canonical_server_names(allowed_servers) if allowed_servers is not None else None
    self._builtin_tool_names = set(builtin_tool_names or set())
    self._inline_servers = dict(inline_servers or {})
    self._config_path = _resolve_mcp_config_path(config_path)
    self._timeout_overrides = {
      self._canonical_server_name(server_name): timeout
      for server_name, timeout in dict(timeout_overrides or {}).items()
    }
    self._tool_timeout_overrides = {
      self._canonical_tool_timeout_key(tool_name): timeout
      for tool_name, timeout in dict(tool_timeout_overrides or {}).items()
    }
    self._startup_timeout = startup_timeout
    self._default_tool_timeout = default_tool_timeout
    self._strip_input_fields = strip_input_fields or set()
    self._attested_policy_names: _AttestedPolicyNames | None = None

  def _canonical_server_name(self, server_name: str) -> str:
    return self._server_aliases.get(server_name, server_name)

  def _canonical_server_names(self, server_names: AbstractSet[str]) -> Set[str]:
    return {self._canonical_server_name(server_name) for server_name in server_names}

  def _transport_server_name(self, server_name: str) -> str:
    canonical_name = self._canonical_server_name(server_name)
    return self._logical_server_routes.get(canonical_name, canonical_name)

  def _transport_server_names(self, server_names: Set[str]) -> Set[str]:
    return {self._transport_server_name(server_name) for server_name in server_names}

  def _transport_only_server_names(self) -> Set[str]:
    if self._allowed_servers is None:
      return set()
    return {
      self._transport_server_name(logical_server)
      for logical_server in self._logical_server_routes
      if logical_server in self._allowed_servers
      and self._transport_server_name(logical_server) not in self._allowed_servers
    }

  def _is_transport_only_server(self, server_name: str) -> bool:
    return self._canonical_server_name(server_name) in self._transport_only_server_names()

  def _canonical_tool_timeout_key(self, tool_name: str) -> str:
    if "." not in tool_name:
      return tool_name
    server_name, original_name = tool_name.split(".", 1)
    return f"{self._canonical_server_name(server_name)}.{original_name}"

  def _set_startup_diagnostic(
    self,
    server_name: str,
    *,
    category: str,
    message: str,
    retryable: bool,
    error_type: str | None = None,
    state: str | None = None,
  ) -> None:
    canonical_name = self._canonical_server_name(server_name)
    payload: Dict[str, Any] = {
      "server": canonical_name,
      "category": category,
      "retryable": bool(retryable),
      "message": message,
    }
    if error_type:
      payload["error_type"] = error_type
    if state:
      payload["state"] = state
    self._startup_diagnostics[canonical_name] = payload

  def _expected_seconds_for_tool(self, server_name: str, exposed_name: str, original_name: str) -> float:
    """Resolve the registered expected duration of one MCP tool call.

    A measurement, never a deadline: ``_call_tool_once`` logs when a call runs
    past it and keeps waiting.
    """
    if self._tool_registration_catalog is not None:
      descriptor = self.get_registered_mcp_tool_descriptor(exposed_name)
      if descriptor.server.transport_server_id != server_name:
        raise ValueError(
          "registered MCP expectation server does not match the live transport"
        )
      return descriptor.server.per_tool_timeout_seconds.get(
        descriptor.identity.logical_name,
        descriptor.server.default_timeout_seconds,
      )
    for key in (
      f"{server_name}.{original_name}",
      f"{server_name}.{exposed_name}",
      original_name,
      exposed_name,
    ):
      timeout = self._tool_timeout_overrides.get(key)
      if timeout is not None:
        return timeout
    return self._timeout_overrides.get(server_name, self._default_tool_timeout)

  def _canonicalize_server_configs(
    self,
    mcp_servers: Dict[str, Dict[str, Any]],
  ) -> Dict[str, Dict[str, Any]]:
    return _startup_helpers.canonicalize_server_configs(
      mcp_servers,
      canonical_server_name=self._canonical_server_name,
      logger=log,
    )

  def _configured_server_configs(self) -> Dict[str, Dict[str, Any]]:
    config = self._read_claude_config()
    configured = dict(config.get("mcpServers", {}))
    configured.update(self._inline_servers)
    return self._canonicalize_server_configs(configured)

  def get_configured_transport_server_names(self) -> Set[str]:
    """Return the transports captured from this manager's startup config."""

    configured = self._configured_transport_server_names
    if configured is None:
      raise RuntimeError(
        "configured MCP transports are unavailable before manager startup"
      )
    return set(configured)

  def get_configured_server_configs(
    self,
    server_names: AbstractSet[str],
  ) -> Dict[str, Dict[str, Any]]:
    """The configuration entry this manager connects for each named logical server.

    Read as startup reads it: the configured file plus the inline servers, an
    alias resolved to its canonical server, and a logical route's transport
    entry under the logical name. A name with no entry is absent. Another
    transport that starts the same servers (the Agent SDK's) reads this, not
    the file.
    """

    configured = self._configured_server_configs()
    found: Dict[str, Dict[str, Any]] = {}
    for server_name in sorted(server_names):
      entry = configured.get(self._transport_server_name(server_name))
      if isinstance(entry, dict):
        found[server_name] = copy.deepcopy(entry)
    return found

  async def startup(self, allowed_servers: Set[str] | None = None) -> None:
    async with self._lock:
      if self._started:
        return
      await _startup_helpers.startup_manager(
        self,
        allowed_servers,
        supported_server_types=set(_SUPPORTED_SERVER_TYPES),
        logger=log,
      )
      for failed_server in list(self._stdio_startup_failures):
        self._arm_startup_stdio_recovery(failed_server)

  def _connection_runtime(self) -> _connection_helpers.McpConnectionRuntime:
    return _connection_helpers.McpConnectionRuntime(
      startup_concurrency_limit=_startup_concurrency_limit,
      startup_failure_from_exception=_startup_failure_from_exception,
      streamable_http_types=set(_STREAMABLE_HTTP_TYPES),
      stdio_connect_retries=_stdio_connect_retries,
      stdio_connect_retry_delay=_stdio_connect_retry_delay,
      stdio_connect_stabilize_delay=_stdio_connect_stabilize_delay,
      is_retryable_stdio_startup_error=_is_retryable_stdio_startup_error,
      build_mcp_env=_build_mcp_env,
      preflight_stdio_executable=_preflight_stdio_executable,
      build_http_headers=_build_http_headers,
      parse_allowed_tools=_config_helpers.parse_allowed_tools,
      safe_cache_name=_safe_cache_name,
      close_contexts=self._close_contexts,
      server_state_factory=_ConnectedServerState,
      stdio_server_parameters_factory=StdioServerParameters,
      stdio_client_factory=stdio_client,
      client_session_factory=ClientSession,
      httpx_module=httpx2,
      streamable_http_client_factory=streamable_http_client,
      json_file_key_value_factory=_JsonFileKeyValue,
      fastmcp_oauth_factory=FastMCPOAuth,
      path_factory=Path,
      environ=self._child_expansion_environ(),
      logger=log,
    )

  async def _connect_startup_servers(
    self,
    connect_jobs: Sequence[tuple[str, Dict[str, Any]]],
  ) -> list[_ConnectedServerState | None]:
    return await _connection_helpers.connect_startup_servers(
      self,
      connect_jobs,
      self._connection_runtime(),
    )

  async def _publish_server_states(
    self,
    states: Sequence[_ServerState],
    *,
    replacing: _ServerState | None = None,
  ) -> bool:
    """Compile and publish under the caller-held lifecycle lock."""
    if replacing is not None and self._servers.get(replacing.name) is not replacing:
      for state in states:
        await self._close_contexts(state.exit_contexts)
      return False

    # Compile only projections; live connection identities and their advertised
    # catalogs survive unrelated publications and rejected replacements.
    servers = dict(self._servers)
    servers.update((state.name, state) for state in states)
    candidate = copy.copy(self)
    candidate._servers = {
      name: replace(state, tool_names=set(state.tool_names))
      for name, state in servers.items()
    }
    candidate._startup_diagnostics = dict(self._startup_diagnostics)
    candidate._apply_collision_filtering()

    for state in states:
      displaced = self._servers.get(state.name)
      if displaced is not None and displaced is not state:
        await self._close_server(displaced)
    for name, state in servers.items():
      state.published_tool_definitions = candidate._servers[name].published_tool_definitions
      state.tool_names = candidate._servers[name].tool_names
    for state in states:
      update_mcp_tool_metadata(state.name, state.tool_metadata)
    self._servers = servers
    self._startup_diagnostics = candidate._startup_diagnostics
    self._tool_definitions = candidate._tool_definitions
    self._tool_to_server = candidate._tool_to_server
    self._prefixed_to_original = candidate._prefixed_to_original
    self._dispatch_to_original = candidate._dispatch_to_original
    self._mcp_tool_names = candidate._mcp_tool_names
    self._logical_tool_definitions = candidate._logical_tool_definitions
    self._logical_alias_generation = candidate._logical_alias_generation
    self._registered_mcp_descriptors_by_exposed_name = (
      candidate._registered_mcp_descriptors_by_exposed_name
    )
    self._refused_mcp_routes = candidate._refused_mcp_routes
    self._duplicate_tool_names = candidate._duplicate_tool_names
    for state in states:
      if state.stdio_eof is not None and state.stdio_watch_task is None:
        state.stdio_watch_task = asyncio.create_task(self._reconnect_stdio_on_eof(state))
    return True

  async def _connect_or_warn(self, name: str, config: Dict[str, Any]) -> _ConnectedServerState | None:
    return await _connection_helpers.connect_or_warn(
      self,
      name,
      config,
      self._connection_runtime(),
    )

  async def _connect(self, name: str, config: Dict[str, Any]) -> _ConnectedServerState:
    return await _connection_helpers.connect(
      self,
      name,
      config,
      self._connection_runtime(),
    )

  async def _connect_stdio_with_retries(self, name: str, config: Dict[str, Any]) -> _ConnectedServerState:
    return await _connection_helpers.connect_stdio_with_retries(
      self,
      name,
      config,
      self._connection_runtime(),
    )

  async def _connect_stdio(self, name: str, config: Dict[str, Any]) -> _ConnectedServerState:
    return await _connection_helpers.connect_stdio(
      self,
      name,
      config,
      self._connection_runtime(),
    )

  async def _connect_streamable_http(
    self,
    name: str,
    config: Dict[str, Any],
    *,
    user_claim_auth: UserClaimHttpAuth | None = None,
  ) -> _ConnectedServerState:
    return await _connection_helpers.connect_streamable_http(
      self,
      name,
      config,
      self._connection_runtime(),
      user_claim_auth=user_claim_auth,
    )

  def _user_claim_http_auth(
    self,
    claim_user_id: str | None,
    claim_user_email: str | None,
  ) -> UserClaimHttpAuth:
    """Per-request claim auth for one user's streamable-HTTP connection."""
    signer = self._user_claim_signer
    if signer is None:
      authority = configured_gateway_claim_signing_authority(required=True)
      signer = authority.bind_user(
        user_id=cast(str, claim_user_id),
        user_email=claim_user_email,
      )
    if isinstance(signer, GatewayUserClaimSigner):
      gateway_signer: GatewayUserClaimSigner = signer
      return UserClaimHttpAuth(lambda: sign_gateway_user_claim(gateway_signer))
    autonomous_signer: AutonomousClaimSigner = signer
    return UserClaimHttpAuth(
      lambda: AutonomousClaimSigner.sign_claim(
        autonomous_signer,
        ttl_seconds=get_agent_api_claim_ttl_seconds(),
      )
    )

  def _catalog_claim_auth(self) -> UserClaimHttpAuth:
    return self._user_claim_http_auth(*MCP_CATALOG_PRINCIPAL)

  def _build_http_auth(self, name: str, url: str, config: Dict[str, Any]) -> Any | None:
    return _connection_helpers.build_http_auth(
      name,
      url,
      config,
      self._connection_runtime(),
    )

  async def _initialize_session_state(
    self,
    *,
    name: str,
    session: _connection_helpers.McpConnectionSession,
    exit_contexts: List[Any],
    tool_prefix: str,
    allowed_tools: tuple[str, ...] | None = None,
    stdio_child: _connection_helpers.StdioChildProgress | None = None,
  ) -> _ConnectedServerState:
    return await _connection_helpers.initialize_session_state(
      self,
      name=name,
      session=session,
      exit_contexts=exit_contexts,
      tool_prefix=tool_prefix,
      allowed_tools=allowed_tools,
      runtime=self._connection_runtime(),
      stdio_child=stdio_child,
    )

  async def _verify_stdio_session_stable(
    self,
    session: _connection_helpers.McpConnectionSession,
    *,
    name: str,
    stdio_child: _connection_helpers.StdioChildProgress | None = None,
  ) -> None:
    await _connection_helpers.verify_stdio_session_stable(
      self,
      session,
      self._connection_runtime(),
      name=name,
      stdio_child=stdio_child,
    )

  def get_tool_definitions(self) -> List[Dict[str, Any]]:
    if self._tool_registration_catalog is not None:
      refused_names = self._refused_mcp_exposed_names()
      return [
        self.get_registered_mcp_tool_descriptor(
          str(definition.get("name"))
        ).materialize_provider_definition()
        for definition in self._tool_definitions
        if definition.get("name") not in refused_names
      ]
    return copy.deepcopy(self._tool_definitions)

  def get_tool_section_headers(self) -> Dict[str, Dict[str, str]]:
    """Each exposed tool's declared section headings, for its card's detail line.

    Read from the accepted catalog's tool metadata for each accepted route owner
    (`_tool_to_server`), where the listing parsed the producer's `hank/section-headers`
    declaration; it is never on a tool definition, so no provider or surface hash sees it.
    """
    headers: Dict[str, Dict[str, str]] = {}
    if self._tool_to_server:
      for exposed_name, server_name in self._tool_to_server.items():
        state = self._servers.get(server_name)
        if state is None:
          continue
        tool_name = (
          exposed_name[len(state.tool_prefix):]
          if state.tool_prefix and exposed_name.startswith(state.tool_prefix)
          else exposed_name
        )
        meta = state.tool_metadata.get(tool_name)
        declared = meta.get(_connection_helpers.SECTION_HEADERS_META_KEY) if meta else None
        if isinstance(declared, Mapping):
          headers[exposed_name] = dict(declared)
      return headers
    for state in self._servers.values():
      for tool_name, meta in state.tool_metadata.items():
        declared = meta.get(_connection_helpers.SECTION_HEADERS_META_KEY) if meta else None
        if isinstance(declared, Mapping):
          exposed_name = f"{state.tool_prefix}{tool_name}" if state.tool_prefix else tool_name
          headers[exposed_name] = dict(declared)
    return headers

  def get_refused_mcp_routes(self) -> tuple[RefusedMcpRoute, ...]:
    """Return the live routes refused for lack of an exact static registration."""

    return self._refused_mcp_routes

  def get_duplicate_tool_names(self) -> list[dict[str, Any]]:
    """Return each withheld tool name with every server that offers it."""

    return [
      {"name": name, "servers": list(servers)}
      for name, servers in sorted(self._duplicate_tool_names.items())
    ]

  def get_refused_mcp_route(self, exposed_name: str) -> RefusedMcpRoute | None:
    """Return the refusal record for one exposed name, if it was refused."""

    for route in self._refused_mcp_routes:
      if route.exposed_name == exposed_name:
        return route
    return None

  def _refused_mcp_exposed_names(self) -> frozenset[str]:
    return frozenset(route.exposed_name for route in self._refused_mcp_routes)

  def get_registered_mcp_tool_descriptor(
    self,
    exposed_name: str,
  ) -> RegisteredMcpToolDescriptor:
    """Return the exact live descriptor or fail closed for unknown routes."""

    if type(exposed_name) is not str or not exposed_name:
      raise UnknownRegisteredMcpToolDescriptorError(
        "registered MCP exposed name must be a non-empty exact str"
      )
    if self._tool_registration_catalog is None:
      raise UnknownRegisteredMcpToolDescriptorError(
        "MCP registration catalog is not configured"
      )
    descriptor = self._registered_mcp_descriptors_by_exposed_name.get(
      exposed_name
    )
    if descriptor is None:
      raise UnknownRegisteredMcpToolDescriptorError(
        f"unknown registered live MCP tool: {exposed_name}"
      )
    return descriptor

  def get_registered_mcp_tool_descriptor_for_sdk_tool(
    self,
    sdk_tool_name: str,
  ) -> RegisteredMcpToolDescriptor:
    """Resolve one exact SDK MCP identity through the live manager topology."""

    _mcp_marker, configured_server, provider_name = sdk_tool_name.split("__", 2)
    exposed_name = cast(
      str,
      self.resolve_tool_name(configured_server, provider_name),
    )
    return self.get_registered_mcp_tool_descriptor(exposed_name)

  def prepare_registered_mcp_tool_call_for_sdk_tool(
    self,
    sdk_tool_name: str,
    raw_input: Mapping[str, object],
    trusted_dispatch_scope: Mapping[str, object] | None,
  ) -> RegisteredMcpToolCall:
    """Prepare and classify one SDK call through its live registration."""

    descriptor = self.get_registered_mcp_tool_descriptor_for_sdk_tool(
      sdk_tool_name
    )
    prepared_call = self.prepare_registered_tool_input(
      descriptor.exposed_name,
      raw_input,
      trusted_dispatch_scope,
    )
    return self.classify_registered_mcp_prepared_tool_call(
      descriptor.exposed_name,
      prepared_call,
      trusted_dispatch_scope,
    )

  def classify_registered_mcp_prepared_tool_call(
    self,
    exposed_name: str,
    prepared_call: PreparedToolCall,
    trusted_dispatch_scope: object | None,
  ) -> RegisteredMcpToolCall:
    """Plan and classify one already-prepared exact registered MCP call."""

    if type(prepared_call) is not PreparedToolCall:
      raise TypeError("prepared_call must be an exact PreparedToolCall")
    descriptor = self.get_registered_mcp_tool_descriptor(exposed_name)
    registry = cast(
      ToolPolicyImplementationRegistry,
      self._tool_policy_implementations,
    )
    planning_policy = descriptor.declaration.semantics.planning_policy
    planning_context = None
    if planning_policy.policy_id != "none":
      context_factory = self._planning_context_factory
      if context_factory is None:
        raise RuntimeError(
          "registered MCP planning context is not configured"
        )
      planning_context = context_factory(
        descriptor,
        prepared_call,
        trusted_dispatch_scope,
      )
    planning = registry.execute_planning(
      planning_policy,
      PlanningCall(
        descriptor.identity,
        prepared_call.prepared_input,
        planning_context,
      ),
    )
    if planning.kind == "authorized_intent":
      raise ToolPolicyResultError(
        "registered MCP planning must return none or an exact prepared plan"
      )
    if planning.kind == "prepared_plan":
      if planning_policy.policy_id != "raw-patch-ops":
        raise ToolPolicyResultError(
          "registered MCP prepared planning is not executable"
        )
      prepared_authorization = (
        RegisteredMcpRawPatchAuthorization.from_plan_decision(planning)
      )
    else:
      prepared_authorization = None
    policy = descriptor.declaration.semantics.approval
    approval_required = needs_human_approval(
      descriptor.declaration.semantics.effect,
      approval_constraint_for_mode(policy.mode),
    )
    approval_reuse_key = None
    if approval_required and policy.cache_key is not None:
      approval_reuse_key = registry.execute_approval_cache_key(
        policy.cache_key,
        ApprovalCacheKeyCall(
          descriptor.identity,
          prepared_call.prepared_input,
          prepared_call.exact_backend,
          (
            planning.prepared_plan
            if planning.kind == "prepared_plan"
            else planning.authorized_intent
          ),
        ),
      )
    if prepared_authorization is not None:
      return RegisteredMcpPlannedToolCall(
        descriptor,
        prepared_call,
        planning,
        prepared_authorization,
        approval_reuse_key,
      )
    return RegisteredMcpDirectToolCall(
      descriptor,
      prepared_call,
      planning,
      approval_required,
      approval_reuse_key,
    )

  def settle_registered_mcp_tool_result_for_sdk_tool(
    self,
    sdk_tool_name: str,
    tool_input: Mapping[str, object],
    result: object,
    error: Mapping[str, object] | None,
    semantic_error: Mapping[str, object] | None = None,
  ) -> ToolResultSettlement:
    """Settle one SDK MCP result through its exact live registration."""

    descriptor = self.get_registered_mcp_tool_descriptor_for_sdk_tool(
      sdk_tool_name
    )
    registry = self._tool_policy_implementations
    if registry is None:
      raise RuntimeError(
        "registered MCP outcome implementations are not configured"
      )
    outcome = registry.execute_outcome(
      descriptor.declaration.semantics.outcome_policy,
      OutcomeCall(result, error, semantic_error),
    )
    if outcome != OUTCOME_OK:
      return ToolResultSettlement(outcome=outcome)
    sources = registry.execute_source_identity(
      descriptor.declaration.semantics.source_identity_policy,
      SourceIdentityCall(
        descriptor.identity,
        result,
        tool_input,
        sdk_tool_name,
      ),
    )
    return ToolResultSettlement(
      outcome=outcome,
      sources=sources.identities,
    )

  def redact_registered_mcp_tool_input_for_sdk_tool(
    self,
    sdk_tool_name: str,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]:
    """Redact one SDK MCP input through its exact live registration."""

    return self._redact_registered_mcp_descriptor_input(
      self.get_registered_mcp_tool_descriptor_for_sdk_tool(sdk_tool_name),
      tool_input,
    )

  def redact_registered_tool_input(
    self,
    exposed_name: str,
    prepared_call: PreparedToolCall,
  ) -> dict[str, object]:
    """Redact one native MCP call through its exact live registration."""

    if type(prepared_call) is not PreparedToolCall:
      raise TypeError("prepared_call must be an exact PreparedToolCall")
    return self._redact_registered_mcp_descriptor_input(
      self.get_registered_mcp_tool_descriptor(exposed_name),
      prepared_call.materialize_input(),
    )

  def redact_registered_raw_tool_input(
    self,
    exposed_name: str,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]:
    """Redact raw native input through its exact live registration."""

    return self._redact_registered_mcp_descriptor_input(
      self.get_registered_mcp_tool_descriptor(exposed_name),
      tool_input,
    )

  def _redact_registered_mcp_descriptor_input(
    self,
    descriptor: RegisteredMcpToolDescriptor,
    tool_input: Mapping[str, object],
  ) -> dict[str, object]:
    registry = cast(
      ToolPolicyImplementationRegistry,
      self._tool_policy_implementations,
    )
    context_factory = cast(
      Callable[[RegisteredMcpToolDescriptor], object],
      self._redaction_context_factory,
    )
    result = registry.execute_redaction(
      descriptor.declaration.semantics.redaction_policy,
      RedactionCall(
        descriptor.identity,
        tool_input,
        context_factory(descriptor),
      ),
    )
    return result.materialize_input()

  def prepare_registered_tool_input(
    self,
    exposed_name: str,
    raw_input: Mapping[str, object],
    trusted_dispatch_scope: Mapping[str, object] | None,
  ) -> PreparedToolCall:
    """Prepare one exact registered MCP call before policy and retry handling."""

    down_tool = self._declared_down_tool(exposed_name)
    if down_tool is not None:
      # A declared tool of a startup-failed server has no live route to prepare
      # against. Preparation is the one boundary every route (door, chat turn,
      # dispatch) passes before it reads a descriptor, so the call settles here
      # with the manager's typed refusal; nothing unprepared proceeds. The failed
      # server's own name keys its startup diagnostic, so the reason is carried.
      raise ToolInputPreparationError(self._server_unavailable_error([down_tool.server_name]))
    descriptor = self.get_registered_mcp_tool_descriptor(exposed_name)
    registry = self._tool_policy_implementations
    context_factory = self._input_preparation_context_factory
    if registry is None or context_factory is None:
      raise RuntimeError(
        "registered MCP input-preparation runtime is not configured"
      )
    trusted_context = context_factory(
      descriptor,
      trusted_dispatch_scope,
    )
    return registry.execute_input_preparation(
      descriptor.declaration.semantics.input_preparation_policy,
      InputPreparationCall(
        descriptor.identity,
        raw_input,
        trusted_context,
      ),
    )

  def _refresh_registered_mcp_tool_descriptors(self) -> None:
    """Rebuild the exact live join after the exposed topology is finalized."""

    self._registered_mcp_descriptors_by_exposed_name = MappingProxyType({})
    self._refused_mcp_routes = ()
    catalog = self._tool_registration_catalog
    if catalog is None:
      return
    compilation = compile_registered_mcp_tool_descriptors(
      catalog,
      self.get_server_tool_route_bindings(self.get_server_names()),
    )
    by_exposed_name = {
      descriptor.exposed_name: descriptor
      for descriptor in compilation.descriptors
    }
    refused_names = {route.exposed_name for route in compilation.refused}
    if set(by_exposed_name) | refused_names != self._mcp_tool_names:
      raise ValueError(
        "registered MCP descriptors do not match the live tool surface"
      )
    for route in compilation.refused:
      log.warning(
        "MCP route refused, no exact static registration: "
        "server=%s tool=%s exposed_name=%s transport_server_id=%s",
        route.logical_server_id,
        route.logical_name,
        route.exposed_name,
        route.transport_server_id,
      )
    self._refused_mcp_routes = compilation.refused
    self._registered_mcp_descriptors_by_exposed_name = MappingProxyType(
      by_exposed_name
    )

  def get_server_tool_definitions(self, server_names: Set[str]) -> List[Dict[str, Any]]:
    return [
      record.materialize()
      for record in self.get_server_tool_definition_records(server_names)
    ]

  def get_server_tool_definition_records(
    self,
    server_names: Set[str],
  ) -> tuple[OriginatedToolDefinition, ...]:
    return self._server_tool_definition_records(server_names, include_collisions=False)

  def get_collision_preserving_server_tool_definition_records(
    self,
    server_names: Set[str],
  ) -> tuple[OriginatedToolDefinition, ...]:
    return self._server_tool_definition_records(server_names, include_collisions=True)

  def _server_tool_definition_records(
    self,
    server_names: Set[str],
    *,
    include_collisions: bool,
  ) -> tuple[OriginatedToolDefinition, ...]:
    canonical_server_names = self._canonical_server_names(set(server_names))
    records: list[OriginatedToolDefinition] = []
    for server_name, state in self._servers.items():
      if server_name in canonical_server_names and not self._is_transport_only_server(server_name):
        # Collision copies are projected exactly as publication projects them
        # (prefix, guidance, stripped input fields); the raw advertised
        # definition is never what the registered surface describes.
        definitions = (
          [
            _catalog_helpers.materialize_published_tool_definition(
              definition,
              prefix=state.tool_prefix,
              strip_input_fields=self._strip_input_fields,
            )
            for definition in state.tool_definitions
          ]
          if include_collisions else state.published_tool_definitions
        )
        for definition in definitions:
          record = OriginatedToolDefinition(
            definition=definition,
            origin="mcp",
            server_id=server_name,
          )
          if not include_collisions and self._tool_to_server.get(record.name) != server_name:
            raise ValueError("MCP tool definition owner mapping is incoherent")
          records.append(record)
    for server_name in canonical_server_names:
      for definition in self._logical_tool_definitions.get(server_name, []):
        record = OriginatedToolDefinition(
          definition=definition,
          origin="mcp",
          server_id=server_name,
        )
        if self._tool_to_server.get(record.name) != server_name:
          raise ValueError("MCP tool definition owner mapping is incoherent")
        records.append(record)
    if self._tool_registration_catalog is not None:
      refused_names = self._refused_mcp_exposed_names()
      registered_records: list[OriginatedToolDefinition] = []
      for record in records:
        if record.name in refused_names:
          continue
        if self._tool_to_server.get(record.name) != record.server_id:
          # A collision copy that lost its exposed name has no registration.
          registered_records.append(record)
          continue
        descriptor = self.get_registered_mcp_tool_descriptor(record.name)
        registered_record = descriptor.live_binding.originated_definition
        if registered_record != record:
          raise ValueError(
            "registered MCP definition diverges from the live surface"
          )
        registered_records.append(registered_record)
      return tuple(registered_records)
    return tuple(records)

  def get_server_tool_route_bindings(
    self,
    server_names: Set[str],
  ) -> tuple[LiveToolRouteBinding, ...]:
    """Return exact live MCP route identities with their provider definitions."""

    canonical_server_names = self._canonical_server_names(set(server_names))
    selected_logical_definitions = tuple(
      (server_name, definitions)
      for server_name, definitions in self._logical_tool_definitions.items()
      if server_name in canonical_server_names
    )
    generation_by_alias: dict[
      tuple[str, str],
      list[_catalog_helpers.LogicalToolAliasProvenance],
    ] = {}
    for raw_provenance in self._logical_alias_generation:
      if type(raw_provenance) is not _catalog_helpers.LogicalToolAliasProvenance:
        raise ValueError("MCP logical alias generation is incoherent")
      provenance = _catalog_helpers.LogicalToolAliasProvenance(
        logical_server_id=raw_provenance.logical_server_id,
        exposed_name=raw_provenance.exposed_name,
        transport_server_id=raw_provenance.transport_server_id,
        provider_original_name=raw_provenance.provider_original_name,
        physical_definition=raw_provenance.physical_definition,
        logical_definition=raw_provenance.logical_definition,
      )
      generation_by_alias.setdefault((
        provenance.logical_server_id,
        provenance.exposed_name,
      ), []).append(provenance)
    required_physical_servers = {
      server_name
      for server_name in canonical_server_names
      if server_name in self._servers
    }
    for server_name, _definitions in selected_logical_definitions:
      if server_name not in self._logical_server_routes:
        raise ValueError("MCP logical transport mapping is missing")
      transport_server_id = self._logical_server_routes[server_name]
      if (
        type(transport_server_id) is not str
        or transport_server_id not in self._servers
      ):
        raise ValueError("MCP logical transport mapping is incoherent")
      required_physical_servers.add(transport_server_id)

    physical_records: list[
      tuple[str, OriginatedToolDefinition, str]
    ] = []
    physical_by_route: dict[
      tuple[str, str],
      list[OriginatedToolDefinition],
    ] = {}
    for server_name, state in self._servers.items():
      if server_name not in required_physical_servers:
        continue
      tool_prefix = state.tool_prefix
      if type(tool_prefix) is not str:
        raise ValueError("MCP physical tool prefix is incoherent")
      for definition in state.published_tool_definitions:
        originated_definition = OriginatedToolDefinition(
          definition=definition,
          origin="mcp",
          server_id=server_name,
        )
        exposed_name = originated_definition.name
        if tool_prefix:
          if exposed_name not in self._prefixed_to_original:
            raise ValueError("MCP prefixed tool original mapping is missing")
          provider_original_name = self._prefixed_to_original[exposed_name]
          if exposed_name != f"{tool_prefix}{provider_original_name}":
            raise ValueError("MCP prefixed tool original mapping is incoherent")
        else:
          if exposed_name in self._prefixed_to_original:
            raise ValueError("MCP unprefixed tool original mapping is incoherent")
          provider_original_name = exposed_name
        route = (server_name, provider_original_name)
        physical_by_route.setdefault(route, []).append(originated_definition)
        physical_records.append((
          server_name,
          originated_definition,
          provider_original_name,
        ))

    bindings: list[LiveToolRouteBinding] = []
    seen_exposed_names: set[str] = set()
    seen_binding_ids: set[tuple[str, str, str]] = set()

    def append_binding(binding: LiveToolRouteBinding) -> None:
      binding_id = (
        binding.route_kind,
        binding.logical_server_id,
        binding.logical_name,
      )
      if binding.exposed_name in seen_exposed_names:
        raise ValueError("duplicate MCP live exposed route")
      if binding_id in seen_binding_ids:
        raise ValueError("duplicate MCP live route binding")
      seen_exposed_names.add(binding.exposed_name)
      seen_binding_ids.add(binding_id)
      bindings.append(binding)

    for (
      server_name,
      originated_definition,
      provider_original_name,
    ) in physical_records:
      if (
        server_name not in canonical_server_names
        or self._is_transport_only_server(server_name)
      ):
        continue
      exposed_name = originated_definition.name
      if self._tool_to_server.get(exposed_name) != server_name:
        raise ValueError("MCP tool route owner mapping is incoherent")
      dispatch_original = self._dispatch_to_original.get(exposed_name)
      if (
        dispatch_original is not None
        and dispatch_original != provider_original_name
      ):
        raise ValueError("MCP physical tool original mapping is incoherent")
      surface_matches = [
        surface_definition
        for surface_definition in self._tool_definitions
        if isinstance(surface_definition, Mapping)
        and surface_definition.get("name") == exposed_name
      ]
      if len(surface_matches) != 1:
        raise ValueError(
          "MCP physical tool requires unique surface provenance"
        )
      surface_definition = OriginatedToolDefinition(
        definition=surface_matches[0],
        origin="mcp",
        server_id=server_name,
      )
      if surface_definition != originated_definition:
        raise ValueError("MCP physical tool definition diverges from surface")
      append_binding(LiveToolRouteBinding(
        originated_definition=originated_definition,
        route_kind="physical",
        logical_name=provider_original_name,
        transport_server_id=server_name,
        provider_original_name=provider_original_name,
        provider_id=self._provider_ids_by_server.get(server_name),
        code_disposition=self._servers[server_name].code_dispositions.get(provider_original_name),
      ))

    for server_name, definitions in selected_logical_definitions:
      for definition in definitions:
        originated_definition = OriginatedToolDefinition(
          definition=definition,
          origin="mcp",
          server_id=server_name,
        )
        exposed_name = originated_definition.name
        if self._tool_to_server.get(exposed_name) != server_name:
          raise ValueError("MCP tool route owner mapping is incoherent")
        transport_server_id = self._logical_server_routes[server_name]
        if exposed_name not in self._dispatch_to_original:
          raise ValueError("MCP logical tool original mapping is missing")
        provider_original_name = self._dispatch_to_original[exposed_name]
        declared_aliases = self._logical_tool_aliases.get(server_name, {})
        declared_original = declared_aliases.get(exposed_name, exposed_name)
        if provider_original_name != declared_original:
          raise ValueError("MCP logical tool original mapping is incoherent")

        generation_matches = generation_by_alias.get(
          (server_name, exposed_name),
          [],
        )
        if len(generation_matches) != 1:
          raise ValueError(
            "MCP logical tool requires unique alias generation"
          )
        generation = generation_matches[0]
        if (
          generation.transport_server_id != transport_server_id
          or generation.provider_original_name != provider_original_name
        ):
          raise ValueError("MCP logical route diverges from alias generation")
        if generation.logical_definition != originated_definition:
          raise ValueError(
            "MCP logical definition diverges from alias generation"
          )

        physical_provenance = physical_by_route.get(
          (transport_server_id, provider_original_name),
          [],
        )
        transport_state = self._servers[transport_server_id]
        advertised_definitions = [
          advertised
          for advertised in transport_state.tool_definitions
          if advertised.get("name") == provider_original_name
        ]
        if len(physical_provenance) != 1 or len(advertised_definitions) != 1:
          raise ValueError(
            "MCP logical tool requires unique physical provenance"
          )
        advertised_projection = OriginatedToolDefinition(
          definition=_catalog_helpers.materialize_published_tool_definition(
            advertised_definitions[0],
            prefix=transport_state.tool_prefix,
            strip_input_fields=self._strip_input_fields,
          ),
          origin="mcp",
          server_id=transport_server_id,
        )
        if (
          physical_provenance[0] != generation.physical_definition
          or advertised_projection != generation.physical_definition
        ):
          raise ValueError(
            "MCP physical definition diverges from alias generation"
          )
        physical_definition = physical_provenance[0].materialize()
        logical_definition = originated_definition.materialize()
        for route_field in ("name", "description"):
          physical_definition.pop(route_field, None)
          logical_definition.pop(route_field, None)
        if logical_definition != physical_definition:
          raise ValueError("MCP logical tool schema diverges from its transport")

        surface_matches = [
          surface_definition
          for surface_definition in self._tool_definitions
          if isinstance(surface_definition, Mapping)
          and surface_definition.get("name") == exposed_name
        ]
        if len(surface_matches) != 1:
          raise ValueError(
            "MCP logical tool requires unique surface provenance"
          )
        surface_definition = OriginatedToolDefinition(
          definition=surface_matches[0],
          origin="mcp",
          server_id=server_name,
        )
        if surface_definition != generation.logical_definition:
          raise ValueError("MCP logical tool definition diverges from surface")

        append_binding(LiveToolRouteBinding(
          originated_definition=originated_definition,
          route_kind="logical",
          logical_name=exposed_name,
          transport_server_id=transport_server_id,
          provider_original_name=provider_original_name,
          provider_id=self._provider_ids_by_server.get(transport_server_id),
          code_disposition=transport_state.code_dispositions.get(provider_original_name),
        ))
    return tuple(bindings)

  def get_server_names(self) -> Set[str]:
    logical_servers = {
      logical_server
      for logical_server, physical_server in self._logical_server_routes.items()
      if physical_server in self._servers and self._logical_tool_definitions.get(logical_server)
    }
    physical_servers = {
      server_name
      for server_name in self._servers
      if not self._is_transport_only_server(server_name)
    }
    return physical_servers | logical_servers

  def get_exported_server_tool_names(self) -> Dict[str, Set[str]]:
    """Return per-server ListTools exports before registration or catalog merge."""
    exported: Dict[str, Set[str]] = {}
    transport_only_servers = self._transport_only_server_names()
    for server_name, state in self._servers.items():
      if server_name in transport_only_servers:
        continue
      exported[server_name] = {
        f"{state.tool_prefix}{tool_name}" if state.tool_prefix else tool_name
        for tool_name in state.exported_tool_names or ()
      }

    for logical_server, physical_server in self._logical_server_routes.items():
      state = self._servers.get(physical_server)
      if state is None:
        continue
      original_names = set(state.exported_tool_names or ())
      aliases = self._logical_tool_aliases.get(logical_server, {})
      if physical_server in transport_only_servers:
        aliases_by_original = {
          original_name: alias_name
          for alias_name, original_name in aliases.items()
        }
        logical_names = {
          aliases_by_original.get(original_name, original_name)
          for original_name in original_names
        }
      elif aliases:
        logical_names = {
          alias_name
          for alias_name, original_name in aliases.items()
          if original_name in original_names
        }
      else:
        continue
      exported[logical_server] = logical_names
    return exported

  def get_server_catalog(self) -> Dict[str, Dict[str, Any]]:
    # A refused route is not an available tool: the catalog the required-tool
    # check reads must not count it.
    refused_names = self._refused_mcp_exposed_names()
    catalog: Dict[str, Dict[str, Any]] = {}
    for server_name, state in self._servers.items():
      if self._is_transport_only_server(server_name):
        continue
      tool_names = sorted(
        tool["name"]
        for tool in state.published_tool_definitions
        if isinstance(tool.get("name"), str) and tool["name"] not in refused_names
      )
      catalog[server_name] = {
        "tool_count": len(tool_names),
        "tools": tool_names,
      }
    for server_name, definitions in self._logical_tool_definitions.items():
      if self._logical_server_routes.get(server_name) not in self._servers:
        continue
      tool_names = sorted(
        tool["name"]
        for tool in definitions
        if isinstance(tool.get("name"), str) and tool["name"] not in refused_names
      )
      catalog[server_name] = {
        "tool_count": len(tool_names),
        "tools": tool_names,
      }
    # A stdio server that failed its startup connect is still a server of this
    # gateway (its config is kept and its recovery task reconnects it): the
    # catalog the surface authorizes against lists the tools the registration
    # catalog declares for it, so a session can reach them and the call fails
    # typed while the server is down.
    declared_down: Dict[str, List[str]] = {}
    for tool_name, server_name in self.get_declared_tools_of_startup_failed_servers().items():
      declared_down.setdefault(server_name, []).append(tool_name)
    for server_name, tool_names in declared_down.items():
      if server_name in catalog:
        continue
      catalog[server_name] = {
        "tool_count": len(tool_names),
        "tools": sorted(tool_names),
        "startup_failed": True,
      }
    return catalog

  def get_startup_diagnostics(self) -> Dict[str, Dict[str, Any]]:
    return copy.deepcopy(self._startup_diagnostics)

  def is_mcp_tool(self, name: str) -> bool:
    if self._tool_registration_catalog is not None:
      # A startup-failed server published no descriptors; the tools its
      # registration declares are still this manager's, so a dispatch reaches
      # `call_tool`, which answers typed while the server is down.
      return (
        name in self._registered_mcp_descriptors_by_exposed_name
        or name in self.get_declared_tools_of_startup_failed_servers()
      )
    return name in self._mcp_tool_names

  def uses_registered_tool_catalog(self) -> bool:
    """Return whether live MCP routes require exact registered semantics."""

    return self._tool_registration_catalog is not None

  def get_server_for_tool(self, name: str) -> str | None:
    if self._tool_registration_catalog is not None:
      descriptor = self._registered_mcp_descriptors_by_exposed_name.get(name)
      if descriptor is not None:
        return descriptor.live_binding.logical_server_id
      return self.get_declared_tools_of_startup_failed_servers().get(name)
    return self._tool_to_server.get(name)

  def get_policy_tool_name(self, name: str) -> str | None:
    """Return the exact logical policy name attested by the live route binding."""

    server_name = self._tool_to_server.get(name)
    if server_name is None:
      return None
    return self._policy_names_of_server(server_name).get(name)

  def _policy_names_of_server(self, server_name: str) -> Mapping[str, str]:
    """One server's exposed name -> logical policy name; nothing where its routes do not attest.

    Attesting rebuilds every route binding of the server, and callers ask one name at a
    time, so a server is attested once per published topology. Publication and shutdown
    replace the definition containers, and a kept answer read from other containers, or
    under name-routing maps that no longer say what they said, is discarded here.
    """
    definitions = (
      self._servers,
      self._tool_definitions,
      self._logical_tool_definitions,
      self._logical_alias_generation,
    )
    routing = (
      self._tool_to_server,
      self._prefixed_to_original,
      self._dispatch_to_original,
      self._logical_server_routes,
    )
    attested = self._attested_policy_names
    if (
      attested is None
      or any(held is not live for held, live in zip(attested.definitions, definitions))
      or attested.routing != routing
    ):
      attested = _AttestedPolicyNames(
        definitions=definitions,
        routing=tuple(dict(names) for names in routing),
        by_server={},
      )
      self._attested_policy_names = attested
    names = attested.by_server.get(server_name)
    if names is None:
      attesting: Dict[str, str] = {}
      ambiguous: set[str] = set()
      try:
        for binding in self.get_server_tool_route_bindings({server_name}):
          if binding.exposed_name in attesting:
            ambiguous.add(binding.exposed_name)
          attesting[binding.exposed_name] = binding.logical_name
      except (TypeError, ValueError):
        attesting = {}
      # Two routes under one exposed name attest no single policy name.
      for exposed_name in ambiguous:
        attesting.pop(exposed_name, None)
      names = attesting
      attested.by_server[server_name] = names
    return names

  def get_provider_id_for_tool(self, name: str) -> str | None:
    """Return the trusted provider selected by this tool's transport route."""
    if name.startswith("mcp__"):
      parts = name.split("__", 2)
      if len(parts) != 3 or not parts[1] or not parts[2]:
        return None
      logical_server = self._canonical_server_name(parts[1])
      if self._is_transport_only_server(logical_server):
        return None
      exposed_name = parts[2]
      catalog_owner = self._tool_to_server.get(exposed_name)
      if catalog_owner is not None and catalog_owner != logical_server:
        return None
      logical_aliases = self._logical_tool_aliases.get(logical_server)
      if (
        catalog_owner is None
        and logical_aliases is not None
        and exposed_name not in logical_aliases
      ):
        return None
      transport_server = self._transport_server_name(logical_server)
      return self._provider_ids_by_server.get(transport_server)

    logical_server = self._tool_to_server.get(name)
    if logical_server is None:
      return None
    transport_server = self._transport_server_name(logical_server)
    return self._provider_ids_by_server.get(transport_server)

  def is_per_user_server(self, server_name: str) -> bool:
    state = self._servers.get(self._transport_server_name(server_name))
    config = getattr(state, "config", None)
    return bool(config and config.get("per_user") is True)

  def _declared_server_env_names(
    self,
    server_name: str,
    config: Mapping[str, Any],
  ) -> frozenset[str]:
    base_name = server_name.removesuffix("[user]")
    canonical_name = self._canonical_server_name(base_name)
    return (
      frozenset(self._server_env_passthrough.get(canonical_name, ()))
      | frozenset(_config_helpers.declared_run_scoped_env(config))
    )

  def _scoped_server_env(
    self,
    server_name: str,
    config: Mapping[str, Any],
    *,
    deployment_environ: Mapping[str, str] | None = None,
    projected_env: Mapping[str, str] | None = None,
  ) -> tuple[Dict[str, str], frozenset[str]]:
    # Declared run-scoped deployment values may be copied from an explicit
    # mapping. The connect path's mapping is the run projection, not a scan of
    # ambient credentials: this config's non-pool run-scoped names are read
    # from the deployment, and pool entries come only from projected_env.
    connect_projection = (
      deployment_environ is None
      or deployment_environ is os.environ
      or isinstance(deployment_environ, _RunScopedExpansion)
    )
    if connect_projection or deployment_environ is None:
      source: Mapping[str, str] = os.environ
    else:
      source = deployment_environ
    run_scoped = tuple(self._declared_config_env_names(server_name, config))
    scoped, _absent = _config_helpers.scope_run_env(run_scoped, source)
    projection: Dict[str, str] = {}
    if projected_env is not None:
      for name, value in projected_env.items():
        if isinstance(name, str) and isinstance(value, str):
          projection[name] = value
    elif connect_projection:
      declared = self._declared_server_env_names(server_name, config)
      for name, value in self._jobs_oauth_projection(os.environ).items():
        if name in declared:
          projection[name] = value
    for name, value in projection.items():
      scoped[name] = value
    declared_names = self._declared_server_env_names(server_name, config)
    return scoped, declared_names - scoped.keys()

  def _declared_config_env_names(
    self,
    server_name: str,
    config: Mapping[str, Any],
  ) -> frozenset[str]:
    """Declared jobs and deployment config, excluding OAuth seat material."""
    return self._declared_server_env_names(server_name, config) - _oauth_credential_env_names()

  def _jobs_oauth_projection(
    self,
    environ: Mapping[str, str],
    *,
    run_owner: str | None = None,
  ) -> Dict[str, str]:
    """OAuth pool entries only when this run's owner is the seat owner.

    ``run_owner`` is the authenticated run. Without it, a placed bundle or a
    bound claim signer is the run identity. An unbound shared process does not
    infer an owner from the deployment roster. ``USER_DATA_DIR`` is not seat
    material and is not returned here.
    """
    if run_owner is not None:
      owner = str(run_owner).strip()
    else:
      bundle = load_user_runtime_credentials(environ)
      if bundle is not None:
        owner = (
          str(bundle.user.risk_user_id)
          if bundle.user.role.lower() == "owner"
          else ""
        )
      elif self._user_claim_signer is not None:
        owner = self._user_claim_signer.user_id
      else:
        owner = ""
    if not owner or not scope_admits_operator_seats(owner, environ=environ):
      return {}
    return {
      name: str(environ[name])
      for name in _oauth_credential_env_names()
      if name in environ
    }

  def _server_declares_jobs_oauth(self, server_name: str) -> bool:
    names = self._server_env_passthrough.get(self._canonical_server_name(server_name), ())
    return bool(set(names) & _oauth_credential_env_names())

  def _jobs_run_config(
    self,
    config: Mapping[str, Any],
    run_owner: str,
  ) -> Dict[str, Any]:
    """Stdio config for one authenticated jobs run, with that run's seat only."""
    prepared = copy.deepcopy(dict(config))
    projection = self._jobs_oauth_projection(os.environ, run_owner=run_owner)
    env = dict(prepared.get("env") or {})
    for name in projection:
      env[name] = f"${{{name}}}"
    prepared["env"] = env
    if projection:
      prepared["_projected_env"] = dict(projection)
    return prepared

  def _authenticated_jobs_subject(
    self,
    gateway_session: Any,
  ) -> _PerUserGatewaySubject | None:
    try:
      subject = _PerUserGatewaySubject.from_gateway_session(gateway_session)
    except ValueError:
      return None
    if not self._jobs_oauth_projection(os.environ, run_owner=subject.user_id):
      return None
    return subject

  def _child_expansion_environ(self) -> Dict[str, str]:
    """Allowlist plus declared non-pool run-scoped values, plus owner-matched pool entries.

    This is the mapping startup and connect pass instead of os.environ. It is
    not a credential scan of the gateway process.
    """
    source = os.environ
    names = set(_config_helpers.DEFAULT_ENV_ALLOWLIST)
    for config in self._configured_server_configs().values():
      if not isinstance(config, Mapping):
        continue
      try:
        declared = _config_helpers.declared_run_scoped_env(config)
      except ValueError:
        continue
      names.update(name for name in declared if name not in _oauth_credential_env_names())
    for env_names in self._server_env_passthrough.values():
      names.update(name for name in env_names if name not in _oauth_credential_env_names())
    scoped = _RunScopedExpansion(
      {name: str(source[name]) for name in names if name in source}
    )
    scoped.update(self._jobs_oauth_projection(source))
    return scoped

  def _prepare_server_config_for_startup(
    self,
    config: Mapping[str, Any],
  ) -> Dict[str, Any]:
    prepared = copy.deepcopy(dict(config))
    allowed_tools = _config_helpers.parse_allowed_tools(
      prepared.get("allowed_tools")
    )
    if allowed_tools is not None:
      prepared["allowed_tools"] = list(allowed_tools)
    if (
      prepared.get("per_user") is True
      and _is_streamable_http_config(prepared)
      and prepared.get("oauth")
    ):
      raise ValueError(
        "a per_user streamable-http server authenticates with its user's claim; "
        "oauth is not supported"
      )
    _config_helpers.declared_run_scoped_env(prepared)
    projection = self._jobs_oauth_projection(os.environ)
    if projection:
      refs = set(_config_helpers.declared_run_scoped_env(prepared))
      env_block = prepared.get("env")
      if isinstance(env_block, dict):
        for value in env_block.values():
          if isinstance(value, str):
            refs.update(_config_helpers.ENV_REF_RE.findall(value))
      pool_refs = refs & _oauth_credential_env_names()
      if pool_refs:
        prepared["_projected_env"] = {
          name: projection[name] for name in pool_refs if name in projection
        }
    return prepared

  def _per_user_binding_fingerprint(
    self,
    subject: _PerUserGatewaySubject,
  ) -> bytes:
    """Opaque binding of a per-user HTTP connection to its claim identity."""
    canonical = json.dumps(
      [subject.claim_user_id, subject.claim_user_email],
      separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(
      self._per_user_binding_hmac_key,
      canonical,
      hashlib.sha256,
    ).digest()

  @staticmethod
  def _canonical_broker_body(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

  async def _mint_gsheets_broker_session(
    self,
    subject: _PerUserGatewaySubject,
  ) -> tuple[str, float, str]:
    hmac_key = os.environ.get("GATEWAY_GOOGLE_SHEETS_BROKER_HMAC_KEY", "").strip()
    base_url = os.environ.get("GOOGLE_SHEETS_BROKER_URL", "").strip().rstrip("/")
    if not hmac_key or not base_url:
      raise _PerUserMcpError("sheets_unavailable", "Google Sheets broker is not configured")
    timestamp = int(time.time())
    payload = {
      "user_id": subject.user_id,
      "scopes": [GSHEETS_BROKER_SCOPE],
      "request_id": uuid.uuid4().hex,
      "ttl_s": resolve_ttl_seconds(
        self._ttl_resolver,
        subject.user_id,
        GSHEETS_BROKER_SESSION_TTL,
        PER_USER_SESSION_TTL_SECONDS,
      ),
    }
    message = str(timestamp).encode("ascii") + b"\n" + self._canonical_broker_body(payload)
    signature = hmac.new(hmac_key.encode("utf-8"), message, hashlib.sha256).hexdigest()
    try:
      # Bounds a hung broker only: the mint happens before any child spawns, and
      # without a bound a broker that accepts the connection and never answers
      # would hold this user's spawn lock (and every call behind it) for good.
      async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(
          f"{base_url}/api/internal/google/sheets-broker-session",
          json=payload,
          headers={
            "X-Resolver-Timestamp": str(timestamp),
            "X-Resolver-Signature": signature,
          },
        )
    except Exception as exc:
      raise _PerUserMcpError("sheets_unavailable", "Google Sheets broker is unavailable") from exc
    try:
      body = response.json()
    except Exception:
      body = {}
    error_code = str(body.get("error") or "") if isinstance(body, dict) else ""
    if response.status_code == 404 and error_code == "sheets_not_connected":
      raise _PerUserMcpError("sheets_not_connected", "Connect Google Sheets before using this tool")
    if response.status_code != 200:
      unavailable_code = error_code if error_code in {"broker_rate_limited", "replay_rejected"} else "sheets_unavailable"
      raise _PerUserMcpError(unavailable_code, "Google Sheets is temporarily unavailable")
    token = body.get("session_token") if isinstance(body, dict) else None
    expires_at = body.get("expires_at") if isinstance(body, dict) else None
    if not isinstance(token, str) or not token or not isinstance(expires_at, (int, float)):
      raise _PerUserMcpError("sheets_unavailable", "Google Sheets broker returned an invalid response")
    return token, float(expires_at), base_url

  async def _spawn_per_user_server(
    self,
    server_name: str,
    subject: _PerUserGatewaySubject,
    broker_session: tuple[str, float, str] | None = None,
  ) -> _PerUserServerState:
    definition = self._servers.get(server_name)
    if definition is None or not definition.config:
      raise _PerUserMcpError(
        "mcp_user_authority_unavailable",
        f"MCP server unavailable: {server_name}",
      )
    config = copy.deepcopy(definition.config)
    binding_fingerprint: bytes | None = None
    claim_auth: UserClaimHttpAuth | None = None
    if _is_streamable_http_config(config):
      # Every request of this connection carries its own fresh claim for the
      # session's user; no credential is projected into the config. The
      # fingerprint rotates the connection when that identity changes.
      scoped_env, _ = self._scoped_server_env(server_name, config)
      claim_auth = _connection_helpers._remote_user_claim_http_auth(scoped_env)
      if claim_auth is None:
        claim_auth = self._user_claim_http_auth(
          subject.claim_user_id,
          subject.claim_user_email,
        )
      binding_fingerprint = self._per_user_binding_fingerprint(subject)
      expires_at = float("inf")
    else:
      env = dict(config.get("env") or {})
      if self._server_declares_jobs_oauth(server_name):
        prepared = self._jobs_run_config(config, subject.user_id)
        config = prepared
        expires_at = float("inf")
      else:
        if broker_session is None:
          broker_session = await self._mint_gsheets_broker_session(subject)
        token, expires_at, broker_url = broker_session
        projection = {
          "GSHEETS_TOKEN_MODE": "broker",
          "GSHEETS_HEADLESS": "1",
          "GSHEETS_BROKER_URL": broker_url,
          "GSHEETS_BROKER_SESSION_TOKEN": token,
        }
        for env_name in projection:
          env.setdefault(env_name, f"${{{env_name}}}")
        config["env"] = env
        config["_projected_env"] = dict(projection)
    # The tier-1 credential is read only by this gateway process and is never
    # copied into the child config/environment.
    host = _PerUserChildHost(server_name, subject.user_id)
    task = host.start(
      self._host_per_user_child(host, config, user_claim_auth=claim_auth)
    )
    self._per_user_hosts.add(host)
    task.add_done_callback(lambda _task: self._per_user_hosts.discard(host))
    try:
      state = await asyncio.shield(host.ready)
    except BaseException:
      # The child belongs to its host from the moment the host task starts,
      # so an abandoned spawn is closed by the host and not by this caller.
      host.request_close()
      self._hold_spawn_slot_until_closed(host)
      raise
    return _PerUserServerState(
      state,
      expires_at,
      time.time(),
      binding_fingerprint=binding_fingerprint,
      host=host,
    )

  def _hold_spawn_slot_until_closed(self, host: _PerUserChildHost) -> None:
    """Keep an abandoned child's instance-cap slot until its host lets it go.

    The caller that asked for the child releases its own reservation as it
    unwinds, but the child outlives it by however long its startup takes to
    notice. A slot that is free while the process is still running is a slot
    the cap can hand out twice.
    """
    task = host.task
    assert task is not None
    if task.done():
      # The startup failed rather than being abandoned; there is no child.
      return
    server_name = host.server_name
    self._per_user_spawn_reservations[server_name] = (
      self._per_user_spawn_reservations.get(server_name, 0) + 1
    )

    def _release(_task: "asyncio.Task[None]") -> None:
      remaining = self._per_user_spawn_reservations.get(server_name, 0) - 1
      if remaining > 0:
        self._per_user_spawn_reservations[server_name] = remaining
      else:
        self._per_user_spawn_reservations.pop(server_name, None)

    task.add_done_callback(_release)

  async def _host_per_user_child(
    self,
    host: _PerUserChildHost,
    config: Dict[str, Any],
    *,
    user_claim_auth: UserClaimHttpAuth | None = None,
  ) -> None:
    name = f"{host.server_name}[user]"
    try:
      if user_claim_auth is not None:
        state = await self._connect_streamable_http(
          name, config, user_claim_auth=user_claim_auth,
        )
      else:
        state = await self._connect_stdio_with_retries(name, config)
    except BaseException as exc:
      if not host.ready.done():
        host.ready.set_exception(exc)
      return
    if host.close_requested.is_set() or host.ready.done():
      # Retired, or abandoned, before it was ever published. A child whose
      # close has been asked for is never handed to a caller.
      host.close_requested.set()
      if not host.ready.done():
        host.ready.cancel()
    else:
      host.ready.set_result(state)
    try:
      await host.close_requested.wait()
    finally:
      await self._close_contexts(state.exit_contexts)

  async def _close_per_user_when_drained(
    self,
    state: _PerUserServerState,
    reason: str,
  ) -> None:
    # The state is already out of `_per_user_servers`, so no further caller can
    # obtain it and `active_calls` falls to zero on its own. There is no deadline:
    # a tool call ends at its result or its caller's abort, and closing under one
    # strands it.
    started = time.monotonic()
    while state.active_calls:
      await asyncio.sleep(PER_USER_DRAIN_POLL_SECONDS)
    host = state.host
    assert host is not None
    log.info(
      "per-user MCP child %s closed | user=%s site=%s drained_in=%.2fs",
      host.server_name,
      host.user_id,
      reason,
      time.monotonic() - started,
    )
    await host.close()

  def _schedule_drain(self, state: _PerUserServerState, reason: str) -> asyncio.Task[None] | None:
    if state.draining:
      return None
    state.draining = True
    task = asyncio.create_task(self._close_per_user_when_drained(state, reason))
    self._drain_tasks.add(task)
    task.add_done_callback(self._drain_tasks.discard)
    return task

  def _retire_per_user_spawn_lock(self, key: tuple[str, str]) -> None:
    lock = self._per_user_spawn_locks.get(key)
    waiters = getattr(lock, "_waiters", None) if lock is not None else None
    if (
      key not in self._per_user_servers
      and lock is not None
      and not lock.locked()
      and not waiters
    ):
      self._per_user_spawn_locks.pop(key, None)

  def _reap_idle_per_user_servers(self, now: float) -> None:
    for key, state in list(self._per_user_servers.items()):
      if state.active_calls == 0 and now - state.last_used_at > PER_USER_IDLE_REAP_SECONDS:
        if self._per_user_servers.pop(key, None) is state:
          self._schedule_drain(state, "idle_reap")
          self._retire_per_user_spawn_lock(key)

  async def _run_per_user_reaper(self) -> None:
    while True:
      await asyncio.sleep(PER_USER_REAPER_INTERVAL_SECONDS)
      self._reap_idle_per_user_servers(time.time())

  def _ensure_per_user_reaper(self) -> None:
    if self._per_user_reaper_task is None or self._per_user_reaper_task.done():
      self._per_user_reaper_task = asyncio.create_task(self._run_per_user_reaper())

  def _live_per_user_count(
    self,
    server_name: str,
    *,
    excluding_host: _PerUserChildHost | None = None,
  ) -> int:
    """Count every live or starting per-user child permit for ``server_name``.

    Each live host in ``_per_user_hosts`` holds one permit across
    ``serving -> draining -> closed``; ``_per_user_spawn_reservations`` holds
    permits for starting/abandoned hosts before ``ready`` settles. Cache
    membership alone never releases a permit while a host is still draining.
    """
    live_hosts = sum(
      1
      for host in self._per_user_hosts
      if host.server_name == server_name
      and host.ready.done()
      and host is not excluding_host
    )
    hostless_cached = sum(
      1
      for (candidate_server, _candidate_user), state in self._per_user_servers.items()
      if candidate_server == server_name and state.host is None
    )
    return live_hosts + hostless_cached + self._per_user_spawn_reservations.get(server_name, 0)

  async def _get_per_user_server(
    self,
    server_name: str,
    subject: _PerUserGatewaySubject,
    *,
    force: bool = False,
    discard_current_on_failure: bool = False,
  ) -> _PerUserServerState:
    key = (server_name, subject.user_id)
    lock = self._per_user_spawn_locks.setdefault(key, asyncio.Lock())
    try:
      async with lock:
        now = time.time()
        definition = self._servers.get(server_name)
        if definition is None or not definition.config:
          raise _PerUserMcpError(
            "mcp_user_authority_unavailable",
            f"MCP server unavailable: {server_name}",
          )
        http = _is_streamable_http_config(definition.config)
        binding_fingerprint = (
          self._per_user_binding_fingerprint(subject) if http else None
        )
        current = self._per_user_servers.get(key)
        replacement_reason = "first_spawn"
        if current is not None:
          if current.draining:
            replacement_reason = "already_draining"
          elif not current.server.exit_contexts:
            replacement_reason = "dead_transport"
          elif force:
            replacement_reason = "forced_refresh"
          elif current.expires_at - now <= PER_USER_EXPIRY_MARGIN_SECONDS:
            replacement_reason = "near_expiry"
          elif current.binding_fingerprint != binding_fingerprint:
            replacement_reason = "binding_changed"
          else:
            current.last_used_at = now
            return current

        # Mint before changing capacity accounting or evicting a healthy child.
        # A forced broker-expiry replacement is the exception: the current
        # child is known invalid and must not remain cached when minting fails.
        broker_session = None
        jobs_oauth = self._server_declares_jobs_oauth(server_name)
        if not http and not jobs_oauth:
          try:
            broker_session = await self._mint_gsheets_broker_session(subject)
          except BaseException:
            if force and discard_current_on_failure:
              expired = self._per_user_servers.pop(key, None)
              if expired is not None:
                self._schedule_drain(expired, "broker_mint_failed")
            raise
        current = self._per_user_servers.get(key)
        # An idle, non-draining current child hands its permit over to its replacement
        # (and is restored if spawn fails). For eviction of another user's idle child,
        # await the scheduled drain task so its permit is released only on actual host
        # transport exit before spawning the replacement (w-82a8dc, Dispatch F4).
        replaceable_idle = (
          current is not None
          and current.active_calls == 0
          and not current.draining
        )
        server_count = self._live_per_user_count(
          server_name,
          excluding_host=current.host if (current is not None and replaceable_idle) else None,
        )
        if replaceable_idle and current is not None and current.host is None:
          server_count = max(0, server_count - 1)
        if server_count >= PER_USER_INSTANCE_CAP:
          idle = [
            (candidate.last_used_at, candidate_key, candidate)
            for candidate_key, candidate in self._per_user_servers.items()
            if candidate_key[0] == server_name
            and candidate_key != key
            and candidate.active_calls == 0
            and not candidate.draining
          ]
          if not idle:
            if force and discard_current_on_failure and current is not None:
              expired = self._per_user_servers.pop(key, None)
              if expired is not None:
                self._schedule_drain(expired, "capacity_refused_expired")
            pool = (
              f"({server_count} of {PER_USER_INSTANCE_CAP} instances in use); "
              "retry when a running call finishes"
            )
            raise _PerUserMcpError(
              "mcp_user_authority_unavailable" if http else "sheets_unavailable",
              (
                f"Per-user MCP instance capacity reached {pool}"
                if http
                else f"Google Sheets per-user instance capacity reached {pool}"
              ),
            )
          _, evict_key, evicted = min(idle)
          self._per_user_servers.pop(evict_key, None)
          drain_task = self._schedule_drain(evicted, "instance_cap_eviction")
          if isinstance(drain_task, asyncio.Task):
            await drain_task
          self._retire_per_user_spawn_lock(evict_key)
        old_state = self._per_user_servers.pop(key, None) if current is not None else None
        self._per_user_spawn_reservations[server_name] = (
          self._per_user_spawn_reservations.get(server_name, 0) + 1
        )
        try:
          replacement = await self._spawn_per_user_server(
            server_name,
            subject,
            broker_session=broker_session,
          )
        except BaseException:
          if (
            not discard_current_on_failure
            and old_state is not None
            and not old_state.draining
            and bool(old_state.server.exit_contexts)
          ):
            self._per_user_servers[key] = old_state
          elif old_state is not None:
            self._schedule_drain(old_state, "replacement_spawn_failed")
          raise
        else:
          self._per_user_servers[key] = replacement
        finally:
          remaining = self._per_user_spawn_reservations.get(server_name, 0) - 1
          if remaining > 0:
            self._per_user_spawn_reservations[server_name] = remaining
          else:
            self._per_user_spawn_reservations.pop(server_name, None)
        self._ensure_per_user_reaper()
        if old_state is not None and old_state is not replacement:
          self._schedule_drain(old_state, replacement_reason)
        return replacement
    finally:
      self._retire_per_user_spawn_lock(key)

  def get_original_tool_name(self, name: str) -> str:
    return self._dispatch_to_original.get(
      name,
      self._prefixed_to_original.get(name, name),
    )

  def resolve_tool_name(self, server_name: str, original_name: str) -> str | None:
    """Return the exposed tool name for a server-owned tool; a refused route resolves to ``None``."""
    server_name = self._canonical_server_name(server_name)
    refused_names = self._refused_mcp_exposed_names()
    if server_name in self._logical_server_routes:
      for exposed_name, owner in self._tool_to_server.items():
        if (
          owner == server_name
          and exposed_name not in refused_names
          and self.get_original_tool_name(exposed_name) == original_name
        ):
          return exposed_name
      return None
    state = self._servers.get(server_name)
    if state is None:
      return None
    exposed_name = f"{state.tool_prefix}{original_name}" if state.tool_prefix else original_name
    if exposed_name in refused_names:
      return None
    return exposed_name if self._tool_to_server.get(exposed_name) == server_name else None

  def _translate_provider_symbol(
    self,
    logical_server_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
  ) -> Dict[str, Any]:
    try:
      route = self._input_preparation_routes.get(
        (logical_server_id, tool_name)
      )
      if route is None:
        return tool_input

      resolver = self._provider_symbol_resolver
      if resolver is None:
        return tool_input

      def translate(value: Any) -> Any:
        return resolver(value) or value

      if route.mode == "consistent-present-keys":
        translated = dict(tool_input)
        present_keys = [key for key in route.keys if key in translated]
        translated_values = {key: translate(translated[key]) for key in present_keys}
        if (
          len(present_keys) == len(route.keys)
          and translated_values[route.keys[0]] != translated_values[route.keys[1]]
        ):
          return translated
        for key, value in translated_values.items():
          translated[key] = value
        return translated

      if route.mode == "scalar":
        translated = dict(tool_input)
        for key in route.keys:
          if key in translated:
            translated[key] = translate(translated[key])
        return translated

      if route.mode == "comma-separated" and len(route.keys) == 1:
        translated = dict(tool_input)
        comma_key = route.keys[0]
        value = translated.get(comma_key)
        if isinstance(value, str):
          translated[comma_key] = ",".join(str(translate(token)) for token in value.split(","))
        return translated

      return tool_input
    except Exception:
      return tool_input

  @staticmethod
  def _policy_tool_class(server_name: str, tool_name: str) -> str | None:
    fallback_class = None
    if server_name == _GSHEETS_SERVER_NAME:
      if tool_name in _GSHEETS_BROKER_READ_TOOLS:
        fallback_class = "read"
      elif tool_name in _GSHEETS_BROKER_WRITE_TOOLS:
        fallback_class = "external_write"
    try:
      _forbidden, _owner, get_tool_class = load_server_policy_helpers()
      if get_tool_class is None:
        return fallback_class
      value = get_tool_class(server_name, tool_name)
      return str(value) if value is not None else fallback_class
    except Exception as exc:
      log.error(
        "Unable to resolve MCP policy class for %s.%s: %s",
        server_name,
        tool_name,
        type(exc).__name__,
      )
      return fallback_class

  def _has_call_tool_only_override(self) -> bool:
    has_call_tool_override = (
      "call_tool" in self.__dict__
      or type(self).call_tool is not McpClientManager.call_tool
    )
    if not has_call_tool_override:
      return False
    has_call_tool_reporting_override = (
      "call_tool_reporting" in self.__dict__
      or type(self).call_tool_reporting is not McpClientManager.call_tool_reporting
    )
    return not has_call_tool_reporting_override

  async def call_tool(
    self,
    name: str,
    tool_input: Dict[str, Any] | PreparedToolCall,
    meta: Dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: Any | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
  ) -> Tuple[Any | None, Dict[str, Any] | None]:
    target = (
      self._call_tool_reporting_impl
      if self._has_call_tool_only_override()
      else self.call_tool_reporting
    )
    return await target(
      name,
      tool_input,
      meta,
      abort_event,
      gateway_session,
      allow_uncertain_replay,
      trusted_dispatch_scope,
      invocation_report=McpInvocationReport(certainty="settled"),
    )

  async def call_tool_reporting(
    self,
    name: str,
    tool_input: Dict[str, Any] | PreparedToolCall,
    meta: Dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: Any | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
    *,
    invocation_report: McpInvocationReport,
  ) -> Tuple[Any | None, Dict[str, Any] | None]:
    # A subclass or test double that overrides only `call_tool` (on the class or
    # instance) must not be silently bypassed when the dispatcher calls
    # `call_tool_reporting`. Subclasses that call `super().call_tool(...)` enter
    # `_call_tool_reporting_impl` directly, avoiding recursion. Dual wrappers
    # that wrap both `call_tool` and `call_tool_reporting` (e.g. `api/mcp_client.py`)
    # and observers that wrap only `call_tool_reporting` (e.g. provider readiness)
    # go straight through `_call_tool_reporting_impl`.
    if self._has_call_tool_only_override():
      invocation_report.certainty = "settled"
      return await self.call_tool(
        name,
        tool_input,
        meta=meta,
        abort_event=abort_event,
        gateway_session=gateway_session,
        allow_uncertain_replay=allow_uncertain_replay,
        trusted_dispatch_scope=trusted_dispatch_scope,
      )
    return await self._call_tool_reporting_impl(
      name,
      tool_input,
      meta,
      abort_event,
      gateway_session,
      allow_uncertain_replay,
      trusted_dispatch_scope,
      invocation_report=invocation_report,
    )

  async def _call_tool_reporting_impl(
    self,
    name: str,
    tool_input: Dict[str, Any] | PreparedToolCall,
    meta: Dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: Any | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
    *,
    invocation_report: McpInvocationReport,
  ) -> Tuple[Any | None, Dict[str, Any] | None]:
    invocation_report.certainty = "settled"
    if type(allow_uncertain_replay) is not bool:
      raise TypeError("allow_uncertain_replay must be an exact bool")
    still_down = [
      server
      for server in self._stdio_startup_failures
      if self._failed_stdio_server_may_serve(server, name)
    ] if name not in self._tool_to_server else []
    registered_descriptor = (
      self._registered_mcp_descriptors_by_exposed_name.get(name)
      if self._tool_registration_catalog is not None
      else None
    )
    effective_allow_uncertain_replay = (
      allow_uncertain_replay
      and (
        registered_descriptor is None
        or (
          registered_descriptor.declaration.semantics.idempotent
          and registered_descriptor.declaration.semantics.effect
          in _AUTOMATIC_REPLAY_EFFECTS
        )
      )
    )
    refused_route = self.get_refused_mcp_route(name)
    if refused_route is not None:
      return None, refused_route.call_error()
    # The registration catalog's side-effect classification is the read-only
    # criterion for replaying a call whose response stream was dropped: only a
    # declared idempotent read or pure transform. No MCP tool annotation is kept.
    dropped_stream_replay_allowed = (
      allow_uncertain_replay
      and registered_descriptor is not None
      and registered_descriptor.declaration.semantics.idempotent
      and registered_descriptor.declaration.semantics.effect in _READ_ONLY_POLICY_CLASSES
    )
    invocation_report.replays_dropped_stream = dropped_stream_replay_allowed
    server_name = self._tool_to_server.get(name)
    if not server_name:
      if still_down and self._tool_registration_catalog is not None:
        return None, self._server_unavailable_error(still_down)
      return None, {"code": "unknown_tool", "message": f"Unknown tool: {name}"}

    if _is_exact_prepared_tool_call(tool_input):
      if registered_descriptor is None:
        return None, {
          "code": "tool_input_preparation_failed",
          "message": "Prepared MCP input requires an exact registered route.",
        }
      effective_input = tool_input.materialize_input()
    elif registered_descriptor is not None:
      try:
        effective_input = self.prepare_registered_tool_input(
          name,
          tool_input,
          trusted_dispatch_scope,
        ).materialize_input()
      except Exception as exc:
        log.error(
          "Registered MCP input preparation failed for %s | exception_type=%s",
          name,
          type(exc).__name__,
        )
        return None, {
          "code": "tool_input_preparation_failed",
          "message": f"Tool '{name}' input could not be prepared for dispatch.",
        }
    else:
      try:
        policy_name = self.get_policy_tool_name(name)
      except Exception:
        policy_name = None
      effective_input = self._translate_provider_symbol(
        server_name,
        policy_name or "",
        tool_input,
      )

    original_name = self.get_original_tool_name(name)
    is_sheets = server_name == _GSHEETS_SERVER_NAME
    policy_class = (
      registered_descriptor.declaration.semantics.effect
      if is_sheets and registered_descriptor is not None
      else self._policy_tool_class(server_name, original_name)
      if is_sheets
      else None
    )
    sheets_is_read_only = (
      registered_descriptor.declaration.semantics.effect
      in _AUTOMATIC_REPLAY_EFFECTS
      if registered_descriptor is not None
      else policy_class in _READ_ONLY_POLICY_CLASSES
    )
    sheets_is_mutation = is_sheets and not sheets_is_read_only

    transport_server_name = self._transport_server_name(server_name)
    server = self._servers.get(transport_server_name)
    if not server:
      if is_sheets:
        payload = _gateway_sheets_error_payload(
          original_name,
          code="sheets_unavailable",
          message="Google Sheets is unavailable before the request was dispatched.",
          outcome_state="not_started",
          phase="gateway_startup",
          mutation_may_have_occurred=False,
          retry_safe=True,
          retry_automatic=False,
          retry_action="retry",
        )
        return None, _sheets_gateway_error(payload)
      return None, {
        "code": "mcp_tool_error",
        "sub_code": "mcp_server_unavailable",
        "pre_dispatch": True,
        "message": f"MCP server unavailable: {server_name}",
      }
    down_error = (
      None
      if is_sheets or self.is_per_user_server(transport_server_name)
      else self._down_stdio_server_error(transport_server_name)
    )
    if down_error is not None:
      return None, down_error
    per_user_state: _PerUserServerState | None = None
    per_user_subject: _PerUserGatewaySubject | None = None
    if self.is_per_user_server(transport_server_name):
      try:
        server_config = cast(Mapping[str, Any], server.config)
        if self._user_claim_signer is not None and _is_streamable_http_config(
          server_config
        ):
          signer = self._user_claim_signer
          per_user_subject = _PerUserGatewaySubject(
            user_id=signer.user_id,
            user_email=signer.user_email,
            claim_user_id=signer.user_id,
            claim_user_email=signer.user_email,
          )
        elif gateway_session is None and _is_streamable_http_config(server_config):
          scoped_env, _ = self._scoped_server_env(
            transport_server_name, dict(server_config)
          )
          if _connection_helpers._remote_user_claim_http_auth(scoped_env) is None:
            raise ValueError("per-user MCP requires a gateway session")
          stated_user_id = meta.get("user_id") if isinstance(meta, Mapping) else None
          if (
            isinstance(stated_user_id, bool)
            or not isinstance(stated_user_id, int)
            or stated_user_id <= 0
          ):
            raise ValueError("remote claim mint requires a positive integer meta.user_id")
          per_user_subject = _PerUserGatewaySubject(
            user_id=str(stated_user_id),
            claim_user_id=str(stated_user_id),
          )
        else:
          per_user_subject = _PerUserGatewaySubject.from_gateway_session(
            gateway_session
          )
      except ValueError:
        if not is_sheets:
          return None, {
            "code": "mcp_tool_error",
            "sub_code": "missing_user_identity",
            "pre_dispatch": True,
            "message": "User-scoped MCP requires an authenticated user identity.",
          }
        payload = _gateway_sheets_error_payload(
          original_name,
          code="missing_user_identity",
          message="Google Sheets requires an authenticated user identity.",
          outcome_state="not_started",
          phase="gateway_identity",
          mutation_may_have_occurred=False,
          retry_safe=True,
          retry_automatic=False,
          retry_action="authenticate_user",
        )
        return None, _sheets_gateway_error(payload)
      try:
        per_user_state = await self._get_per_user_server(
          transport_server_name,
          per_user_subject,
        )
      except _PerUserMcpError as exc:
        if not is_sheets:
          return None, {
            "code": "mcp_tool_error",
            "sub_code": exc.code,
            "pre_dispatch": True,
            "message": str(exc),
          }
        action = "connect_sheets" if exc.code == "sheets_not_connected" else "retry"
        payload = _gateway_sheets_error_payload(
          original_name,
          code=exc.code,
          message=str(exc),
          outcome_state="not_started",
          phase="gateway_startup",
          mutation_may_have_occurred=False,
          retry_safe=True,
          retry_automatic=False,
          retry_action=action,
        )
        return None, _sheets_gateway_error(payload)
      except Exception:
        if not is_sheets:
          return None, {
            "code": "mcp_tool_error",
            "sub_code": "mcp_user_authority_unavailable",
            "message": "User-scoped MCP could not be started before dispatch.",
          }
        payload = _gateway_sheets_error_payload(
          original_name,
          code="sheets_unavailable",
          message="Google Sheets could not be started before the request was dispatched.",
          outcome_state="not_started",
          phase="gateway_startup",
          mutation_may_have_occurred=False,
          retry_safe=True,
          retry_automatic=False,
          retry_action="retry",
        )
        return None, _sheets_gateway_error(payload)
      server = per_user_state.server
    elif self._server_declares_jobs_oauth(transport_server_name):
      jobs_subject = self._authenticated_jobs_subject(gateway_session)
      if jobs_subject is not None:
        per_user_subject = jobs_subject
        try:
          per_user_state = await self._get_per_user_server(
            transport_server_name, per_user_subject,
          )
        except _PerUserMcpError as exc:
          return None, {
            "code": "mcp_tool_error",
            "sub_code": exc.code,
            "message": str(exc),
          }
        except Exception:
          return None, {
            "code": "mcp_tool_error",
            "sub_code": "mcp_user_authority_unavailable",
            "message": "Jobs MCP could not be started for this run.",
          }
        server = per_user_state.server
    expected_seconds = self._expected_seconds_for_tool(transport_server_name, name, original_name)
    try:
      if per_user_state is not None:
        per_user_state.active_calls += 1
        per_user_state.last_used_at = time.time()
      result = await self._call_tool_once_on_fresh_session_after_dropped_stream(
        server=server,
        per_user_state=per_user_state,
        per_user_subject=per_user_subject,
        server_name=transport_server_name,
        replay_allowed=dropped_stream_replay_allowed,
        original_name=original_name,
        tool_input=effective_input,
        meta=meta,
        abort_event=abort_event,
        expected_seconds=expected_seconds,
        invocation_report=invocation_report,
        retry_refusals=effective_allow_uncertain_replay,
      )
    except Exception as exc:
      if per_user_state is not None:
        assert per_user_subject is not None
        key = (transport_server_name, per_user_subject.user_id)
        if self._per_user_servers.get(key) is per_user_state:
          self._per_user_servers.pop(key, None)
          self._retire_per_user_spawn_lock(key)
        self._schedule_drain(per_user_state, "dispatch_transport_failure")
        if is_sheets:
          transport_failure = _is_sheets_transport_failure(exc)
          payload = _gateway_sheets_error_payload(
            original_name,
            code=(
              "mutation_outcome_uncertain"
              if sheets_is_mutation
              else ("sheets_transport_error" if transport_failure else "sheets_internal_error")
            ),
            message=(
              "Google Sheets did not confirm the dispatched mutation; its outcome is uncertain."
              if sheets_is_mutation
              else (
                "The Google Sheets connection was lost before a read result was received."
                if transport_failure
                else "Google Sheets could not complete the read."
              )
            ),
            outcome_state=("uncertain" if sheets_is_mutation else "unchanged"),
            phase="dispatch",
            mutation_may_have_occurred=sheets_is_mutation,
            retry_safe=bool(not sheets_is_mutation and transport_failure),
            retry_automatic=False,
            retry_action=(
              "inspect_spreadsheet"
              if sheets_is_mutation
              else ("retry" if transport_failure else "report_incident")
            ),
          )
          return None, _sheets_gateway_error(payload)
        return None, _tool_error_from_exception(exc)
      if is_sheets:
        transport_failure = _is_sheets_transport_failure(exc)
        if transport_failure:
          await self._reconnect_stdio_server_for_future(
            server_name=server_name,
            server=server,
            original_name=original_name,
            cause=exc,
          )
        payload = _gateway_sheets_error_payload(
          original_name,
          code=(
            "mutation_outcome_uncertain"
            if sheets_is_mutation
            else ("sheets_transport_error" if transport_failure else "sheets_internal_error")
          ),
          message=(
            "Google Sheets did not confirm the dispatched mutation; its outcome is uncertain."
            if sheets_is_mutation
            else (
              "The Google Sheets connection was lost before a read result was received."
              if transport_failure
              else "Google Sheets could not complete the read."
            )
          ),
          outcome_state=("uncertain" if sheets_is_mutation else "unchanged"),
          phase="dispatch",
          mutation_may_have_occurred=sheets_is_mutation,
          retry_safe=bool(not sheets_is_mutation and transport_failure),
          retry_automatic=False,
          retry_action=(
            "inspect_spreadsheet"
            if sheets_is_mutation
            else ("retry" if transport_failure else "report_incident")
          ),
        )
        return None, _sheets_gateway_error(payload)
      if not effective_allow_uncertain_replay:
        await self._reconnect_stdio_server_for_future(
          server_name=transport_server_name,
          server=server,
          original_name=original_name,
          cause=exc,
        )
        return None, _tool_error_from_exception(exc)
      try:
        retry_result = await self._retry_stdio_tool_call_after_reconnect(
          server_name=transport_server_name,
          server=server,
          original_name=original_name,
          tool_input=effective_input,
          meta=meta,
          abort_event=abort_event,
          expected_seconds=expected_seconds,
          cause=exc,
          invocation_report=invocation_report,
        )
      except Exception as retry_exc:
        return None, _tool_error_from_exception(retry_exc)
      if retry_result is not None:
        result = retry_result
      else:
        return None, _tool_error_from_exception(exc)
    except asyncio.CancelledError:
      raise
    finally:
      if per_user_state is not None:
        per_user_state.active_calls = max(0, per_user_state.active_calls - 1)
        per_user_state.last_used_at = time.time()

    sheets_error = (
      _sheets_structured_error(result, expected_operation=original_name)
      if is_sheets
      else None
    )
    if (
      per_user_state is not None
      and sheets_error is not None
      and sheets_error["error"]["code"] == "broker_session_expired"
    ):
      replay_safe = _sheets_error_allows_automatic_read_retry(sheets_error, policy_class)
      assert per_user_subject is not None
      try:
        replacement = await self._get_per_user_server(
          transport_server_name,
          per_user_subject,
          force=True,
          discard_current_on_failure=True,
        )
      except _PerUserMcpError:
        return None, _sheets_gateway_error(sheets_error)
      except Exception:
        return None, _sheets_gateway_error(sheets_error)

      if replay_safe and effective_allow_uncertain_replay:
        replacement.active_calls += 1
        try:
          result = await self._call_tool_once(
            server=replacement.server,
            original_name=original_name,
            tool_input=effective_input,
            meta=meta,
            abort_event=abort_event,
            expected_seconds=expected_seconds,
            invocation_report=invocation_report,
          )
        except Exception as exc:
          key = (server_name, per_user_subject.user_id)
          if self._per_user_servers.get(key) is replacement:
            self._per_user_servers.pop(key, None)
            self._retire_per_user_spawn_lock(key)
          self._schedule_drain(replacement, "sheets_replay_transport_failure")
          payload = _gateway_sheets_error_payload(
            original_name,
            code="sheets_transport_error",
            message="The Google Sheets connection was lost before a read result was received.",
            outcome_state="unchanged",
            phase="dispatch",
            mutation_may_have_occurred=False,
            retry_safe=True,
            retry_automatic=False,
            retry_action="retry",
          )
          if not _is_sheets_transport_failure(exc):
            payload["error"]["code"] = "sheets_unavailable"
            payload["error"]["message"] = "Google Sheets could not complete the retried read."
          return None, _sheets_gateway_error(payload)
        finally:
          replacement.active_calls = max(0, replacement.active_calls - 1)
          replacement.last_used_at = time.time()
        sheets_error = _sheets_structured_error(
          result,
          expected_operation=original_name,
        )
        if (
          sheets_error is not None
          and sheets_error["error"]["code"] == "broker_session_expired"
        ):
          key = (server_name, per_user_subject.user_id)
          if self._per_user_servers.get(key) is replacement:
            self._per_user_servers.pop(key, None)
            self._retire_per_user_spawn_lock(key)
          self._schedule_drain(replacement, "broker_session_expired")

    if is_sheets and sheets_error is not None:
      return None, _sheets_gateway_error(sheets_error)

    if result.is_error:
      if is_sheets:
        payload = _gateway_sheets_error_payload(
          original_name,
          code="invalid_sheets_error_contract",
          message="Google Sheets returned an invalid structured error.",
          outcome_state=("uncertain" if sheets_is_mutation else "unchanged"),
          phase="dispatch",
          mutation_may_have_occurred=sheets_is_mutation,
          retry_safe=False,
          retry_automatic=False,
          retry_action=("inspect_spreadsheet" if sheets_is_mutation else "retry"),
        )
        return None, _sheets_gateway_error(payload)
      message = self._result_message(result)
      return None, {
        "code": "mcp_tool_error",
        "sub_code": _classify_mcp_error(message or ""),
        "message": message or f"MCP tool failed: {name}",
      }

    if is_sheets:
      if (
        isinstance(result.structured_content, dict)
        and result.structured_content.get("status") == "ok"
        and result.structured_content.get("operation") == original_name
      ):
        return result.structured_content, None
      error_contract = bool(
        isinstance(result.structured_content, dict)
        and result.structured_content.get("status") == "error"
      )
      payload = _gateway_sheets_error_payload(
        original_name,
        code=("invalid_sheets_error_contract" if error_contract else "invalid_sheets_result_contract"),
        message=(
          "Google Sheets returned an invalid structured error."
          if error_contract
          else "Google Sheets returned no valid structured result."
        ),
        outcome_state=("uncertain" if sheets_is_mutation else "unchanged"),
        phase="dispatch",
        mutation_may_have_occurred=sheets_is_mutation,
        retry_safe=False,
        retry_automatic=False,
        retry_action=("inspect_spreadsheet" if sheets_is_mutation else "retry"),
      )
      return None, _sheets_gateway_error(payload)

    if result.structured_content is not None:
      return result.structured_content, None

    text_payload = self._extract_text(result.content)
    if text_payload:
      try:
        return json.loads(text_payload), None
      except json.JSONDecodeError:
        return {"text": text_payload}, None

    return {}, None

  async def _call_tool_once(
    self,
    *,
    server: _connection_helpers._McpCallableServerState,
    original_name: str,
    tool_input: Dict[str, Any],
    meta: Dict[str, Any] | None,
    abort_event: asyncio.Event | None,
    expected_seconds: float,
    invocation_report: McpInvocationReport | None = None,
  ) -> _connection_helpers.McpToolCallResult:
    """Run one MCP tool call to its result; only the caller's abort ends it early.

    No clock cancels the call (GP19/GA-N2): a deadline discarded a healthy
    server's work and returned nothing resumable. ``expected_seconds`` is the
    registered expectation, a measurement: past it, one warning is logged with
    the elapsed time and the call keeps waiting. Liveness against a hung server
    is the caller's ``abort_event``.
    """
    if abort_event is not None and abort_event.is_set():
      raise asyncio.CancelledError()
    session = server.session
    # None is the SDK's "no read timeout"; the session factory sets no default.
    call_kwargs: _McpCallKwargs = {
      "read_timeout_seconds": None,
    }
    if meta is not None:
      call_kwargs["meta"] = meta
    started = time.monotonic()
    observation = _connection_helpers.ToolCallSendObservation()
    call_task = asyncio.create_task(
      session.call_tool(original_name, tool_input, **call_kwargs),
      context=_connection_helpers.tool_call_context(observation),
    )
    certainty_before_send = (
      invocation_report.certainty if invocation_report is not None else None
    )
    if invocation_report is not None:
      invocation_report.certainty = "unknown"
    abort_task: asyncio.Task[Any] | None = None
    try:
      wait_tasks: set[asyncio.Task[Any]] = {call_task}
      if abort_event is not None:
        abort_task = asyncio.create_task(abort_event.wait())
        wait_tasks.add(abort_task)
      done, _pending = await asyncio.wait(
        wait_tasks,
        timeout=max(0.0, float(expected_seconds)),
        return_when=asyncio.FIRST_COMPLETED,
      )
      if not done:
        log.warning(
          "MCP tool %s exceeded its expected %gs (elapsed %.1fs); still waiting for its result",
          original_name,
          expected_seconds,
          time.monotonic() - started,
        )
        done, _pending = await asyncio.wait(
          wait_tasks,
          return_when=asyncio.FIRST_COMPLETED,
        )
      if abort_task in done and abort_event is not None and abort_event.is_set():
        await self._cancel_mcp_tool_call(
          call_task,
          tool_name=original_name,
          reason="abort",
        )
        # A response that completed alongside the abort was still received.
        if (
          invocation_report is not None
          and call_task.done()
          and not call_task.cancelled()
          and call_task.exception() is None
        ):
          invocation_report.certainty = "settled"
        raise asyncio.CancelledError()
      try:
        result = await call_task
      except Exception:
        # The transport saw this attempt's request fail before any byte of it
        # was written: the attempt sent nothing, so it adds no unknown outcome.
        if invocation_report is not None and certainty_before_send is not None and observation.never_sent:
          invocation_report.certainty = certainty_before_send
        raise
      if invocation_report is not None:
        invocation_report.certainty = "settled"
      return result
    except asyncio.CancelledError:
      await self._cancel_mcp_tool_call(
        call_task,
        tool_name=original_name,
        reason="caller_cancelled",
      )
      raise
    finally:
      if abort_task is not None:
        abort_task.cancel()

  async def _call_tool_once_on_fresh_session_after_dropped_stream(
    self,
    *,
    server: _connection_helpers._McpCallableServerState,
    per_user_state: _PerUserServerState | None,
    per_user_subject: _PerUserGatewaySubject | None,
    server_name: str,
    replay_allowed: bool,
    original_name: str,
    tool_input: Dict[str, Any],
    meta: Dict[str, Any] | None,
    abort_event: asyncio.Event | None,
    expected_seconds: float,
    invocation_report: McpInvocationReport | None,
    retry_refusals: bool,
  ) -> _connection_helpers.McpToolCallResult:
    """One MCP call; a read whose streamable-HTTP response stream closed with no response gets one fresh session.

    The SDK resolves a stream that ends without a result as a synthesized
    ``CONNECTION_CLOSED`` error. ``replay_allowed`` is the caller's
    declared-read authority, so a write never replays here; any other failure,
    and a failed second attempt, surfaces as the caller's typed transport error.
    """

    def call_on(target: _connection_helpers._McpCallableServerState):
      return self._call_tool_once_with_loopback_retry(
        server=target,
        original_name=original_name,
        tool_input=tool_input,
        meta=meta,
        abort_event=abort_event,
        expected_seconds=expected_seconds,
        invocation_report=invocation_report,
        retry_refusals=retry_refusals,
      )

    try:
      return await call_on(server)
    except Exception as dropped:
      if (
        not replay_allowed
        or not _is_dropped_response_stream(dropped)
        or not _is_streamable_http_config(cast(Mapping[str, Any], getattr(server, "config", None) or {}))
      ):
        raise
      log.warning(
        "MCP server %s response stream for %s ended without a response; "
        "retrying the read once on a fresh session",
        server_name,
        original_name,
      )
      if per_user_state is None:
        try:
          fresh = await self._replace_shared_http_server(server_name, cast(_ServerState, server))
        except Exception:
          raise dropped
        if fresh is None:
          raise dropped
        return await call_on(fresh)
      assert per_user_subject is not None
      key = (server_name, per_user_subject.user_id)
      if self._per_user_servers.get(key) is per_user_state:
        self._per_user_servers.pop(key, None)
        self._retire_per_user_spawn_lock(key)
      self._schedule_drain(per_user_state, "response_stream_dropped")
      try:
        fresh_state = await self._get_per_user_server(server_name, per_user_subject)
      except Exception:
        raise dropped
      fresh_state.active_calls += 1
      try:
        return await call_on(fresh_state.server)
      except Exception:
        if self._per_user_servers.get(key) is fresh_state:
          self._per_user_servers.pop(key, None)
          self._retire_per_user_spawn_lock(key)
        self._schedule_drain(fresh_state, "dispatch_transport_failure")
        raise
      finally:
        fresh_state.active_calls = max(0, fresh_state.active_calls - 1)
        fresh_state.last_used_at = time.time()

  async def _replace_shared_http_server(
    self, server_name: str, server: _ServerState,
  ) -> _ServerState | None:
    """Swap a shared streamable-HTTP server for a fresh session; None when it is no longer published."""
    async with server.reconnect_lock:
      async with self._lock:
        current = self._servers.get(server_name)
        if current is not server:
          return current
        config = server.config
        assert config is not None
      replacement = await self._connect(server_name, config)
      try:
        async with self._lock:
          await self._publish_server_states([replacement], replacing=server)
          return self._servers.get(server_name)
      except BaseException:
        await self._close_contexts(replacement.exit_contexts)
        raise

  async def _call_tool_once_with_loopback_retry(
    self,
    *,
    server: _connection_helpers._McpCallableServerState,
    original_name: str,
    tool_input: Dict[str, Any],
    meta: Dict[str, Any] | None,
    abort_event: asyncio.Event | None,
    expected_seconds: float,
    invocation_report: McpInvocationReport | None = None,
    retry_refusals: bool,
  ) -> _connection_helpers.McpToolCallResult:
    """One MCP call, retrying only pre-dispatch loopback refusals.

    ``retry_refusals`` is the caller's idempotent-replay authority (the
    registered semantics / ``allow_uncertain_replay`` gate in
    ``call_tool_reporting``): a refusal means no request reached the
    server, and only an idempotent call may be sent again. A write door
    whose replay is forbidden gets exactly one attempt.
    """

    delays = (
      _connection_helpers.LOOPBACK_REFUSAL_RETRY_DELAYS_SECONDS
      if retry_refusals
      else ()
    )
    attempt = 0
    while True:
      try:
        return await self._call_tool_once(
          server=server,
          original_name=original_name,
          tool_input=tool_input,
          meta=meta,
          abort_event=abort_event,
          expected_seconds=expected_seconds,
          invocation_report=invocation_report,
        )
      except Exception as exc:
        if (
          attempt >= len(delays)
          or not _connection_helpers.is_loopback_connection_refused(exc)
        ):
          raise
        delay = delays[attempt]
        attempt += 1
        log.warning(
          "MCP tool %s loopback connection refused (Errno 61); "
          "retrying idempotent call in %.2fs (attempt %d)",
          original_name,
          delay,
          attempt + 1,
        )
        await asyncio.sleep(delay)

  @staticmethod
  async def _cancel_mcp_tool_call(
    task: asyncio.Task[Any],
    *,
    tool_name: str,
    reason: str,
  ) -> None:
    await _runtime_helpers.cancel_mcp_tool_call(
      task,
      tool_name=tool_name,
      reason=reason,
      grace_seconds=_MCP_TOOL_CANCEL_GRACE_SECONDS,
      consume_result=_consume_mcp_tool_call_result,
      current_task=asyncio.current_task,
      logger=log,
      shield=asyncio.shield,
      wait_for=asyncio.wait_for,
    )

  async def _retry_stdio_tool_call_after_reconnect(
    self,
    *,
    server_name: str,
    server: _ServerState,
    original_name: str,
    tool_input: Dict[str, Any],
    meta: Dict[str, Any] | None,
    abort_event: asyncio.Event | None,
    expected_seconds: float,
    cause: Exception,
    invocation_report: McpInvocationReport | None = None,
  ) -> _connection_helpers.McpToolCallResult | None:
    config = server.config
    if not config:
      return None
    server_type = str(config.get("type", "stdio")).strip().lower()
    if server_type != "stdio" or not _is_retryable_stdio_connect_error(cause):
      return None
    message = str(cause).strip() or type(cause).__name__
    log.warning(
      "MCP stdio server %s tool call %s failed with transient transport error; "
      "reconnecting once: %s",
      server_name,
      original_name,
      message,
    )
    try:
      retry_server = await self._replace_stdio_server(server_name, server, from_call=True)
    except Exception as reconnect_exc:
      reconnect_message = str(reconnect_exc).strip() or type(reconnect_exc).__name__
      log.warning(
        "MCP stdio server %s failed to reconnect after tool transport error: %s",
        server_name,
        reconnect_message,
      )
      async with self._lock:
        current = self._servers.get(server_name)
        retry_server = current if current is not server else None

    if retry_server is None:
      return None
    return await self._call_tool_once(
      server=retry_server,
      original_name=original_name,
      tool_input=tool_input,
      meta=meta,
      abort_event=abort_event,
      expected_seconds=expected_seconds,
      invocation_report=invocation_report,
    )

  async def _reconnect_stdio_server_for_future(
    self,
    *,
    server_name: str,
    server: _ServerState,
    original_name: str,
    cause: BaseException,
  ) -> bool:
    config = server.config
    if not config:
      return False
    server_type = str(config.get("type", "stdio")).strip().lower()
    if server_type != "stdio" or not _is_sheets_transport_failure(cause):
      return False
    log.warning(
      "MCP stdio server %s tool call %s lost transport; reconnecting for future calls only (%s)",
      server_name,
      original_name,
      type(cause).__name__,
    )
    try:
      return await self._replace_stdio_server(server_name, server, from_call=True) is not None
    except Exception as reconnect_exc:
      log.warning(
        "MCP stdio server %s could not reconnect for future calls (%s): %s",
        server_name,
        type(reconnect_exc).__name__,
        str(reconnect_exc).strip() or type(reconnect_exc).__name__,
      )
      return False

  def _record_stdio_unavailable(
    self,
    server_name: str,
    exc: BaseException,
    *,
    category: str,
  ) -> None:
    """Name the failure that keeps a stdio server down; readiness reports it."""
    message = ": ".join(
      str(cause).strip() or type(cause).__name__
      for cause in _config_helpers.iter_exception_tree(exc)
    )
    failure = _startup_failure_from_exception(exc)
    self._set_startup_diagnostic(
      server_name,
      category=category,
      message=f"MCP server {server_name} could not be reconnected: {message}",
      retryable=bool(failure["retryable"]),
      error_type=str(failure["error_type"]) if failure.get("error_type") else None,
      state=_STDIO_RECONNECTING,
    )
    self._recovery_generation += 1

  def _record_stdio_reconnecting(self, server: _ServerState) -> None:
    """From the moment EOF fires the server is down: readiness and calls say so before any round ends."""
    if not self._started or self._servers.get(server.name) is not server:
      return
    self._set_startup_diagnostic(
      server.name,
      category="reconnecting",
      message=f"MCP server {server.name} lost its connection; reconnecting",
      retryable=True,
      state=_STDIO_RECONNECTING,
    )
    self._recovery_generation += 1

  def _clear_stdio_unavailable(self, server_name: str) -> None:
    if self._startup_diagnostics.pop(self._canonical_server_name(server_name), None) is not None:
      self._recovery_generation += 1

  def get_recovery_generation(self) -> int:
    return self._recovery_generation

  def _declared_down_tools(self) -> Dict[str, "_DeclaredDownTool"]:
    """Exposed tool name -> (failed server name, logical server id, declaration), for every
    tool the registration catalog declares on a stdio server whose startup connect
    failed and whose config is kept. The one derivation every declared-down reader uses.
    Without a registration catalog nothing says which tools a server declares: empty."""
    catalog = self._tool_registration_catalog
    if catalog is None or not self._stdio_startup_failures:
      return {}
    declared: Dict[str, _DeclaredDownTool] = {}
    for server_name, config in self._stdio_startup_failures.items():
      canonical = self._canonical_server_name(server_name)
      prefix = str(config.get("tool_prefix", "") or "").strip()
      for server in catalog.servers:
        if canonical not in {
          self._canonical_server_name(server.transport_server_id),
          self._canonical_server_name(server.logical_server_id),
          self._transport_server_name(server.logical_server_id),
        }:
          continue
        for declaration in catalog.declarations:
          identity = declaration.identity
          if identity.route_kind != "mcp" or identity.logical_server_id != server.logical_server_id:
            continue
          declared[f"{prefix}{identity.logical_name}"] = _DeclaredDownTool(
            server_name, server.logical_server_id, declaration,
          )
    return declared

  def get_declared_tools_of_startup_failed_servers(self) -> Dict[str, str]:
    """Exposed tool name -> logical server id, for every tool the registration catalog
    declares on a stdio server whose startup connect failed and whose config is kept.

    Such a server published no definitions, so nothing else names its tools. A caller
    that admits one of these names reaches preparation, which refuses typed
    (`mcp_server_unavailable`) while the server is down.
    """
    return {name: tool.logical_server_id for name, tool in self._declared_down_tools().items()}

  def _declared_down_tool(self, exposed_name: str) -> "_DeclaredDownTool | None":
    """A declared tool with no live descriptor whose server failed its startup connect;
    None for every other name."""
    if exposed_name in self._registered_mcp_descriptors_by_exposed_name:
      return None
    return self._declared_down_tools().get(exposed_name)

  def get_declared_down_tool_declaration(
    self, exposed_name: str,
  ) -> ToolRegistrationDeclaration | None:
    """The catalog declaration of a declared tool whose server failed its startup
    connect: what a reader may know about the tool while no live route exists."""
    tool = self._declared_down_tool(exposed_name)
    return tool.declaration if tool is not None else None

  def _failed_stdio_server_may_serve(self, server_name: str, tool_name: str) -> bool:
    """Whether a tool name can belong to a server that has no live catalog.

    Without a registration catalog nothing says which server owns a tool, so
    every failed server is a candidate; with one, the server's declared tools do.
    """
    catalog = self._tool_registration_catalog
    if catalog is None:
      return True
    canonical = self._canonical_server_name(server_name)
    logical_ids = {
      server.logical_server_id
      for server in catalog.servers
      if canonical in {
        self._canonical_server_name(server.transport_server_id),
        self._canonical_server_name(server.logical_server_id),
        self._transport_server_name(server.logical_server_id),
      }
    }
    return any(
      declaration.identity.route_kind == "mcp"
      and declaration.identity.logical_server_id in logical_ids
      and (
        tool_name == declaration.identity.logical_name
        or tool_name.endswith(f"__{declaration.identity.logical_name}")
      )
      for declaration in catalog.declarations
    )

  def _server_unavailable_error(self, server_names: Sequence[str]) -> Dict[str, Any]:
    diagnostics = self._startup_diagnostics
    reasons = "; ".join(
      str(diagnostics.get(self._canonical_server_name(name), {}).get("message", ""))
      for name in server_names
    )
    return {
      "code": "mcp_tool_error",
      "sub_code": "mcp_server_unavailable",
      "message": f"MCP server unavailable: {', '.join(server_names)}; {reasons}",
    }

  def _down_stdio_server_error(self, server_name: str) -> Dict[str, Any] | None:
    """The typed error for a stdio server recorded down; its recovery runs off the call path."""
    diagnostic = self._startup_diagnostics.get(self._canonical_server_name(server_name))
    if diagnostic is None or diagnostic.get("state") != _STDIO_RECONNECTING:
      return None
    return self._server_unavailable_error([server_name])

  async def _recover_stdio_server(
    self,
    attempt: Callable[[], Coroutine[Any, Any, bool]],
    *,
    pause_first: bool = False,
  ) -> None:
    """Retry one down stdio server until it is back, pausing a bounded time between rounds.

    Runs as the EOF watch task (a child lost after startup) or the
    startup-recovery task (a failed startup connect), never on a caller's path.
    ``attempt`` records its own diagnostic and returns whether the server is
    back; shutdown ends the loop by cancelling its task.
    """
    failures = 0
    if pause_first:
      await asyncio.sleep(_stdio_recovery_delay(failures))
      failures += 1
    while not await attempt():
      await asyncio.sleep(_stdio_recovery_delay(failures))
      failures += 1

  def _arm_startup_stdio_recovery(self, server_name: str) -> None:
    task = self._stdio_startup_recovery_tasks.get(server_name)
    if task is not None and not task.done():
      return
    diagnostic = self._startup_diagnostics.get(self._canonical_server_name(server_name))
    if diagnostic is not None:
      diagnostic["state"] = _STDIO_RECONNECTING
    self._stdio_startup_recovery_tasks[server_name] = asyncio.create_task(
      self._recover_stdio_server(
        lambda: self._connect_startup_failed_stdio_server(server_name),
        pause_first=True,
      )
    )

  async def _connect_startup_failed_stdio_server(self, server_name: str) -> bool:
    """One recovery round for a server whose startup connect failed; True when it is published."""
    config = self._stdio_startup_failures.get(server_name)
    if config is None:
      return True
    try:
      replacement = await self._connect_stdio_with_retries(server_name, config)
    except Exception as exc:
      log.warning(
        "MCP stdio server %s still down after its startup failure (%s): %s",
        server_name,
        type(exc).__name__,
        str(exc).strip() or type(exc).__name__,
      )
      self._record_stdio_unavailable(
        server_name, exc,
        category=str(_startup_failure_from_exception(exc)["category"]),
      )
      return False
    try:
      async with self._lock:
        if not self._started:
          await self._close_contexts(replacement.exit_contexts)
          return True
        await self._publish_server_states([replacement])
    except BaseException as exc:
      await self._close_contexts(replacement.exit_contexts)
      if not isinstance(exc, Exception):
        raise
      log.warning(
        "MCP stdio server %s reconnected but was not published (%s): %s",
        server_name,
        type(exc).__name__,
        str(exc).strip() or type(exc).__name__,
      )
      self._record_stdio_unavailable(server_name, exc, category="reconnect_failed")
      return False
    del self._stdio_startup_failures[server_name]
    self._clear_stdio_unavailable(server_name)
    log.warning("MCP stdio server %s connected after its startup failure", server_name)
    return True

  def _ensure_stdio_recovery(self, server: _ServerState) -> None:
    """After a failed round, keep one recovery task for a generation that is still the published one.

    A round run by a call may have cancelled the EOF watch task (closing the
    generation cancels it); without a task nothing would ever reconnect the server.
    """
    watch = server.stdio_watch_task
    if (
      (watch is not None and not watch.done())
      or not self._started
      or self._servers.get(server.name) is not server
    ):
      return
    server.stdio_watch_task = asyncio.create_task(
      self._recover_stdio_server(lambda: self._replace_after_eof(server), pause_first=True)
    )

  async def _replace_stdio_server(
    self, server_name: str, server: _ServerState, *, from_call: bool = False,
  ) -> _ServerState | None:
    # EOF and an in-flight call can observe the same disconnect. One owner
    # closes/spawns/publishes; the other uses the already published generation.
    async with server.reconnect_lock:
      async with self._lock:
        current = self._servers.get(server_name)
        if current is not server:
          return current
        config = server.config
        assert config is not None
        receive_done = server.stdio_receive_done
        wait_for_receive = (
          server.stdio_eof is not None
          and server.stdio_eof.is_set()
          and receive_done is not None
          and not receive_done.is_set()
        )
      if wait_for_receive:
        # EOF wakes this owner before ClientSession has delivered connection
        # errors. Closing its task group now would strand the pending calls.
        # The manager lock stays free across this wait: shutdown retires the
        # watch task, and a wait that kept the lock would deadlock that retire.
        assert receive_done is not None
        await receive_done.wait()
      async with self._lock:
        current = self._servers.get(server_name)
        if current is not server:
          return current
        if from_call and self._down_stdio_server_error(server_name) is not None:
          # The recovery owner's rounds are the reconnect; a call never runs one beside
          # it (a call that closed the generation would cancel the owner's task).
          return None
        await self._close_server(server)
      try:
        replacement = await self._connect_stdio_with_retries(server_name, config)
      except Exception as exc:
        self._record_stdio_unavailable(server_name, exc, category="reconnect_failed")
        self._ensure_stdio_recovery(server)
        raise
      try:
        async with self._lock:
          await self._publish_server_states([replacement], replacing=server)
          published = self._servers.get(server_name)
          if published is replacement:
            self._clear_stdio_unavailable(server_name)
          return published
      except BaseException as exc:
        await self._close_contexts(replacement.exit_contexts)
        if isinstance(exc, Exception):
          self._record_stdio_unavailable(server_name, exc, category="reconnect_failed")
          self._ensure_stdio_recovery(server)
        raise

  async def _reconnect_stdio_on_eof(self, server: _ServerState) -> None:
    assert server.stdio_eof is not None
    await server.stdio_eof.wait()
    log.warning("MCP stdio server %s closed stdout; reconnecting", server.name)
    self._record_stdio_reconnecting(server)
    await self._recover_stdio_server(lambda: self._replace_after_eof(server))

  async def _replace_after_eof(self, server: _ServerState) -> bool:
    """One recovery round for a child lost after startup; True when a generation is published."""
    try:
      await self._replace_stdio_server(server.name, server)
    except Exception as exc:
      log.warning(
        "MCP stdio server %s could not reconnect after EOF (%s): %s",
        server.name, type(exc).__name__, str(exc).strip() or type(exc).__name__,
      )
      return False
    return True

  async def _close_server(self, server: _ServerState) -> None:
    watch = server.stdio_watch_task
    if watch is not None and watch is not asyncio.current_task():
      watch.cancel()
      await asyncio.gather(watch, return_exceptions=True)
    await self._close_contexts(server.exit_contexts)

  async def _retire_stdio_watch_tasks(self) -> None:
    # Taken before self._lock. A watch in _replace_stdio_server awaits
    # stdio_receive_done; cancelling it while this method waits on the lock
    # the watch used to hold never runs.
    watches = [
      server.stdio_watch_task
      for server in list(self._servers.values())
      if (
        server.stdio_watch_task is not None
        and server.stdio_watch_task is not asyncio.current_task()
        and not server.stdio_watch_task.done()
      )
    ]
    watches.extend(
      task
      for task in self._stdio_startup_recovery_tasks.values()
      if task is not asyncio.current_task() and not task.done()
    )
    for watch in watches:
      watch.cancel()
    if watches:
      await asyncio.gather(*watches, return_exceptions=True)
    self._stdio_startup_recovery_tasks = {}

  async def shutdown(self) -> None:
    await self._retire_stdio_watch_tasks()
    async with self._lock:
      self._registered_mcp_descriptors_by_exposed_name = MappingProxyType({})
      self._refused_mcp_routes = ()
      self._duplicate_tool_names = {}
      if not self._started and not self._servers:
        return

      reaper_task = self._per_user_reaper_task
      self._per_user_reaper_task = None
      if reaper_task is not None:
        reaper_task.cancel()
        await asyncio.gather(reaper_task, return_exceptions=True)

      for server in reversed(list(self._servers.values())):
        await self._close_server(server)

      for task in list(self._drain_tasks):
        task.cancel()
      if self._drain_tasks:
        await asyncio.gather(*list(self._drain_tasks), return_exceptions=True)
      for host in list(self._per_user_hosts):
        log.info(
          "per-user MCP child %s closed | user=%s site=manager_shutdown",
          host.server_name,
          host.user_id,
        )
        await host.close()

      self._servers.clear()
      self._per_user_servers.clear()
      self._per_user_hosts.clear()
      self._per_user_spawn_locks.clear()
      self._per_user_spawn_reservations.clear()
      self._tool_definitions = []
      self._tool_to_server = {}
      self._prefixed_to_original = {}
      self._dispatch_to_original = {}
      self._mcp_tool_names = set()
      self._logical_tool_definitions = {}
      self._logical_alias_generation = ()
      self._startup_diagnostics = {}
      self._stdio_startup_failures = {}
      self._configured_transport_server_names = None
      self._started = False

  def _apply_collision_filtering(
    self,
    *,
    policy_server_for_tool: Callable[[str], str | None] | None = None,
  ) -> None:
    for state in self._servers.values():
      state.published_tool_definitions = state.tool_definitions
    self._registered_mcp_descriptors_by_exposed_name = MappingProxyType({})
    self._refused_mcp_routes = ()
    self._logical_alias_generation = ()
    if policy_server_for_tool is None:
      _get_forbidden_tools_for_session, get_server_for_policy_tool, _get_tool_class = load_server_policy_helpers()
      if get_server_for_policy_tool is None:
        log.warning(
          "Shared MCP policy module unavailable; enforcing the built-in Google Sheets broker surface and owner mapping"
        )
        self._prefilter_gsheets_without_shared_policy()
      else:
        policy_server_for_tool = get_server_for_policy_tool

    # Preserve the Google Sheets broker's built-in owner mapping when the
    # optional shared policy module cannot be imported during gateway startup.
    if policy_server_for_tool is None:
      def sheets_fallback_policy_server(tool_name: str) -> str | None:
        if tool_name in _GSHEETS_BROKER_TOOLS:
          return _GSHEETS_SERVER_NAME
        for logical_server, aliases in self._logical_tool_aliases.items():
          if tool_name in aliases:
            return logical_server
        return None

      policy_server_for_tool = sheets_fallback_policy_server

    # A tool whose runtime server is not its policy owner is not hidden here:
    # registration of its route (`mcp_client_catalog.add_logical_tool_aliases`,
    # `tool_registration`) decides what it may do.

    result = _catalog_helpers.apply_collision_filtering(
      servers=self._servers,
      builtin_tool_names=self._builtin_tool_names,
      strip_input_fields=self._strip_input_fields,
      logger=log,
    )
    self._tool_definitions = result.tool_definitions
    self._tool_to_server = result.tool_to_server
    self._prefixed_to_original = result.prefixed_to_original
    self._mcp_tool_names = result.mcp_tool_names
    alias_result = _catalog_helpers.add_logical_tool_aliases(
      tool_definitions=self._tool_definitions,
      tool_to_server=self._tool_to_server,
      prefixed_to_original=self._prefixed_to_original,
      mcp_tool_names=self._mcp_tool_names,
      logical_server_routes=self._logical_server_routes,
      logical_tool_aliases=self._logical_tool_aliases,
      policy_server_for_tool=policy_server_for_tool,
      withheld_sources=result.withheld_sources,
      transport_only_servers=self._transport_only_server_names(),
    )
    self._duplicate_tool_names = result.duplicate_tool_names | alias_result.withheld_aliases
    self._tool_definitions = alias_result.tool_definitions
    self._tool_to_server = alias_result.tool_to_server
    self._dispatch_to_original = alias_result.dispatch_to_original
    self._mcp_tool_names = alias_result.mcp_tool_names
    self._logical_tool_definitions = alias_result.logical_tool_definitions
    self._logical_alias_generation = alias_result.alias_generation
    self._refresh_registered_mcp_tool_descriptors()

  def _prefilter_gsheets_without_shared_policy(self) -> None:
    state = self._servers.get(_GSHEETS_SERVER_NAME)
    if state is None:
      return

    kept_tool_definitions = [
      tool_def
      for tool_def in state.published_tool_definitions
      if not str(tool_def.get("name") or "").strip()
      or str(tool_def.get("name") or "").strip() in _GSHEETS_BROKER_TOOLS
    ]
    if len(kept_tool_definitions) == len(state.published_tool_definitions):
      return

    state.published_tool_definitions = kept_tool_definitions
    state.tool_names = {
      f"{state.tool_prefix}{tool_def['name']}" if state.tool_prefix else tool_def["name"]
      for tool_def in kept_tool_definitions
      if isinstance(tool_def.get("name"), str)
    }

  @staticmethod
  def _extract_text(content: Any) -> str:
    return _runtime_helpers.extract_text(content)

  def _result_message(self, result: _connection_helpers.McpToolCallResult) -> str:
    message = self._extract_text(result.content)
    structured_content = result.structured_content
    if not message and structured_content is not None:
      message = json.dumps(structured_content, default=str)
    return message

  @staticmethod
  async def _close_contexts(
    contexts: List[Any],
    *,
    close_timeout_seconds: float = _MCP_CLOSE_TIMEOUT_SECONDS,
  ) -> Exception | None:
    return await _runtime_helpers.close_contexts(
      contexts,
      close_timeout_seconds=close_timeout_seconds,
      logger=log,
      suppress_warnings=_suppress_mcp_stdio_termination_fallback_warnings,
    )

  def _read_claude_config(self) -> Dict[str, Any]:
    return _runtime_helpers.read_claude_config(
      self._config_path, json_load=json.load, read_bytes=mcp_config_snapshot,
    )
