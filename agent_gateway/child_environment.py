from __future__ import annotations

from typing import Dict, Mapping

from .agent_session_log_layout import SESSION_LOG_LAYOUT_ENV
from .desk_durability import DESK_DURABILITY_SOCKET_ENV
from .gateway_address import GATEWAY_BASE_URL_ENV
from .run_settings import SETTINGS_PATH_ENV
from hank_model_transport.user_runtime_credentials import USER_STORAGE_ID_ENV


RUN_BASH_ENVIRONMENT = "run_bash"
CODE_EXECUTE_ENVIRONMENT = "code_execute"
AUTONOMOUS_CHILD_ENVIRONMENT = "autonomous_child"

# The local placement's per-epoch token, exported into the placed gateway's environment
# (`LocalProcessRuntimeBackend.start`). A run's sentinel, a `run_bash` command and a local
# code-execute kernel each start a session of their own, so the placement's process-group
# proof does not reach them or what they leave behind with `setsid`; the token, which every
# projection below keeps (it is a hash, never a secret), is what the confirmed stop looks for
# in every live process. A command that scrubs its environment (`env -i`) carries none.
PLACEMENT_EPOCH_TOKEN_ENV = "HANK_PLACEMENT_EPOCH_TOKEN"
# Set to "1" by the placement launcher (`LocalProcessRuntimeBackend._environment`): the process's
# environment is complete as given, so its start loads no configuration source of its own (no
# dotenv, no parameter store, no egress file). `bootstrap_env.bootstrap` refuses every source
# under it; a source it loaded would refill the names the router keeps from a person's runtime.
ENVIRONMENT_SEALED_ENV = "HANK_ENVIRONMENT_SEALED"


class EnvironmentSealInvalid(ValueError):
  """The seal flag holds a value the launcher never writes. Names the variable, never the value."""


def environment_sealed(environ: Mapping[str, str]) -> bool:
  """The seal flag's one reader: absent is unsealed, exactly "1" (what the launcher writes) is
  sealed, and any other present value, the empty string included, refuses rather than reading as
  unsealed, which would load every source the seal withholds."""
  if ENVIRONMENT_SEALED_ENV not in environ:
    return False
  if environ[ENVIRONMENT_SEALED_ENV] == "1":
    return True
  raise EnvironmentSealInvalid(
    f"{ENVIRONMENT_SEALED_ENV} must be absent or exactly \"1\"; it holds another value"
  )


# The names a person's runtime never holds: the router keeps each from it. One list with three
# uses, so a name added here is stripped everywhere with no second edit: the launcher pops them
# (`LocalProcessRuntimeBackend._environment`), every dotenv file the runtime is handed is a copy
# without them (the same function), and a sibling server's dotenv never delivers one
# (`server_dotenv_payload`).
ROUTER_KEPT_ENV_NAMES = frozenset(
  {
    "AGENT_API_USER_CLAIM_HMAC_KEY",
    "GATEWAY_USER_KEYS",
    "GATEWAY_RELAY_KEYS",
    "GATEWAY_API_KEY_WEB",
    # The IBKR execute route's service token stops at the router (P17 point 5).
    "IBKR_RELAY_INTERNAL_TOKENS",
    "IBKR_RELAY_INTERNAL_TOKEN",
    # The host's own dotenvs: the router already resolved them into the environment it hands on.
    "AI_EXCEL_ADDIN_DOTENV",
    "AI_EXCEL_ADDIN_API_DOTENV",
  }
)

_PROCESS_RUNTIME_ENV_NAMES = frozenset(
  {
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "PATH",
    "PYTHONIOENCODING",
    "PYTHONPATH",
    "SSL_CERT_DIR",
    "SSL_CERT_FILE",
    "TEMP",
    "TMP",
    "TMPDIR",
    "TZ",
    PLACEMENT_EPOCH_TOKEN_ENV,
    # A sealed placed runtime's children are sealed too: none loads a source of its own.
    ENVIRONMENT_SEALED_ENV,
  }
)



_AGENT_CORRELATION_ENV_NAMES = frozenset(
  {
    "AGENT_CONTROL_RUN_ID",
    "AGENT_TELEMETRY_REQUEST_ID",
    "AGENT_TELEMETRY_RUN_ID",
    "AGENT_TELEMETRY_TOOL_CALL_ID",
  }
)

_AGENT_API_ENV_NAMES = frozenset({"RISK_API_URL"})

# The runtime vocabulary an autonomous child process needs to boot the agent
# runtime against this gateway's paired generation and its writable state. It
# carries every containment setting name, so the child resolves the parent's
# ``ContainmentSettings`` at its own start.
_AUTONOMOUS_CHILD_PROCESS_ENV_NAMES = frozenset({
  "PATH",
  "PYTHONPATH",
  "PYTHONHOME",
  "VIRTUAL_ENV",
  "HOME",
  "USER",
  "LOGNAME",
  "SHELL",
  "LANG",
  "LC_ALL",
  "LC_CTYPE",
  "TZ",
  "TMPDIR",
  "SSL_CERT_FILE",
  "SSL_CERT_DIR",
  "REQUESTS_CA_BUNDLE",
  # The full proxy set the gateway itself inherits (credential-configuration
  # remediation plan Step 2a, Host/process). A child that must not follow the
  # parent's proxy opts out at its call site with ``trust_env=False``; the
  # allowlist is not where that containment lives.
  "HTTP_PROXY",
  "HTTPS_PROXY",
  "ALL_PROXY",
  "NO_PROXY",
  "http_proxy",
  "https_proxy",
  "all_proxy",
  "no_proxy",
  "PRODUCT_ID",
  "ENVIRONMENT",
  "APP_ENV",
  "AGENT_GATEWAY_ENV",
  # The commit the deployment states it runs (health metadata). A child that
  # lacks it asks git, which a built image does not carry.
  "AGENT_GATEWAY_SOURCE_COMMIT",
  "HANK_MODEL_AUTHORITY_DIR",
  "HANK_LOCAL_FALLBACK_ENABLED",
  # HANK_RUN_ROUTE_FILE is not filtered: a gateway hands it to every child, "" when it has no
  # route (`model_authority.run_route.handed_run_route_env`).
  # Spend-ledger paths and attribution: the child's provider calls write the
  # machine-wide ledger under the parent's repo/service/instance labels.
  "HANK_SPEND_LEDGER_PATH",
  "HANK_SPEND_SETTINGS_PATH",
  "HANK_SPEND_REPO",
  "HANK_SPEND_SERVICE",
  "HANK_SPEND_INSTANCE_ID",
  "HANK_SPEND_GIT_SHA",
  "USER_DATA_DIR",
  "HANK_CREDENTIAL_POOL",
  USER_STORAGE_ID_ENV,
  PLACEMENT_EPOCH_TOKEN_ENV,
  ENVIRONMENT_SEALED_ENV,
  # The placed runtime's durability channel: a model build runs in an autonomous child and
  # must reach the barrier, or it answers success with nothing confirmed.
  DESK_DURABILITY_SOCKET_ENV,
  "CORPUS_LOG_DIR",
  "CORPUS_STATE_DIR",
  "LOG_DIR",
  "GATEWAY_LOG_DIR",
  "MCP_CONFIG_TMP_DIR",
  "MCP_CONFIG_TEMPLATE",
  "JUPYTER_ROOT",
  "AI_EXCEL_ADDIN_DOTENV",
  "INVESTMENT_TOOLS_DOTENV",
  "RISK_MODULE_DOTENV",
  "MCP_STARTUP_CONCURRENCY",
  "MCP_STDIO_CONNECT_BACKOFF_S",
  "MCP_STDIO_CONNECT_RETRIES",
  "MCP_STDIO_CONNECT_STABILIZE_S",
  "LOCAL_GATEWAY_PYTHON",
  "LOCAL_GATEWAY_CONTROL_GENERATION_ID",
  "LOCAL_GATEWAY_CONTROL_STATE_ROOT",
  "LOCAL_GATEWAY_RUNTIME_ROOT",
  "LOCAL_GATEWAY_RUNTIME_MANIFEST",
  "LOCAL_GATEWAY_RUNTIME_VERSION_ROOT",
  GATEWAY_BASE_URL_ENV,
  "AGENT_API_CLAIM_TTL_SECONDS",
  "AGENT_GATEWAY_SKILLS_DIR",
  "AGENT_SESSION_LOG_BASE_DIR",
  SESSION_LOG_LAYOUT_ENV,
  "AGENT_SESSION_LOG_MAX_ACTIVE_BYTES",
  "AGENT_SDK_CWD",
  "MEMORY_ENABLED",
  "MEMORY_KEYWORD_WEIGHT",
  "MEMORY_VECTOR_WEIGHT",
  "MEMORY_MAX_PROMPT_TOKENS",
  "CITATION_SESSION_REGISTRY_RETENTION_DAYS",
  "EDGAR_USE_UPSTREAM_EQUIVALENCE",
  "RISK_API_URL",
  "RISK_CLIENT_PATH",
  "RISK_MODULE_RESOLVER_URL",
  "CODE_EXECUTION_DOCKER_IMAGE",
  "CANVAS_BUILD_DIR",
  "CANVAS_NODE_BINARY",
  # LibreOffice executable override read by model_build.document.soffice_path.
  "BENCH_SOFFICE",
  "EDGAR_API_URL",
  "EDGAR_UPDATER_ROOT",
  # Launch references the gateway's own MCP topology names for sibling servers
  # (deploy/mcp.local.template.json). Each is a path or a public key — never a
  # credential: interpreter and executable paths, a state directory, and the
  # Ed25519 *verify* key the Investment server checks capability claims with
  # (its private key is a different name and is never admitted).
  "EDGAR_UPDATER_PYTHON",
  "INVESTMENT_TOOLS_PYTHON",
  "INVESTMENT_TOOLS_STATE_DIR",
  "GSHEETS_MCP_EXECUTABLE",
  "INVESTMENT_CAPABILITY_CLAIM_ED25519_PUBLIC_KEY",
  "EXCEL_MCP_BACKEND_URL",
  "MODEL_ENGINE_OVERRIDES_DIR",
  "GATEWAY_SURFACE_CONTENT_CAPTURE_ENABLED",
  "GATEWAY_SURFACE_CONTENT_PATH",
  "AUTONOMOUS_GATEWAY_READY_TIMEOUT_SECONDS",
  # The child signs its own tool-call audit records
  # (`agent.shared.tool_redaction.get_audit_hmac_secret`); without the
  # deployment's secret it keys them on the public dev constant.
  "GATEWAY_AUDIT_HMAC_SECRET",
  # The operator file the child's live ``ContainmentSettings`` reads.
  SETTINGS_PATH_ENV,
  # A pinned cost store (production keeps it off the log root) must reach the
  # child unchanged; unpinned, the child's default follows GATEWAY_LOG_DIR.
  "TOOL_TIMING_DB_PATH",
})

# Profiles whose runtime limits and delivery destination are configured per
# profile. Every autonomous child receives every profile's limit names alike.
AUTONOMOUS_CHILD_PROFILES = frozenset({"analyst", "advisor", "research_producer"})

_AUTONOMOUS_CHILD_PROFILE_LIMIT_ENV_NAMES = frozenset(
  f"{profile.upper()}_AGENT_{suffix}"
  for profile in AUTONOMOUS_CHILD_PROFILES
  for suffix in (
    "MAX_TOKENS",
  )
)

AUTONOMOUS_CHILD_MODEL_ENDPOINT_ENV_NAMES = frozenset({
  "OLLAMA_CLOUD_BASE_URL",
  "OLLAMA_BASE_URL",
})

# What the launcher computes or forwards as the child's own runtime contract;
# a sibling server's dotenv never supplies one of these names.
AUTONOMOUS_CHILD_RUNTIME_ENV_NAMES = (
  _AUTONOMOUS_CHILD_PROCESS_ENV_NAMES
  | _AUTONOMOUS_CHILD_PROFILE_LIMIT_ENV_NAMES
  | AUTONOMOUS_CHILD_MODEL_ENDPOINT_ENV_NAMES
)

# Tool configuration the child's MCP servers read. One set for every
# autonomous child: containment is the OS boundary around the child, not which
# profile it runs as. A name the gateway does not carry may still reach the
# declaring server from its own dotenv.
_AUTONOMOUS_CHILD_TOOL_ENV_NAMES = frozenset({
  # Transport configuration, not gateway authority: a sibling's declared
  # setting supplies it only when the gateway does not already carry a value.
  "GATEWAY_SSL_VERIFY",
  "BRAVE_API_KEY",
  "FMP_API_KEY",
  "FMP_CACHE_DIR",
  "ESTIMATE_API_URL",
  "FRED_API_KEY",
  "ORATS_API_KEY",
  "EDGAR_API_KEY",
  "EDGAR_API_STATE_DIR",
  "EDGAR_API_EXPORT_DIR",
  "EDGAR_TABLE_READER_CACHE_DIR",
  "DOCUMENT_SERVICE_FILINGS_DIR",
  "EDGAR_RAW_STORE_DIR",
  "EDGAR_API_LOG_DIR",
  "EDGAR_API_RUNTIME_DIR",
  "SEC_BUDGET_SITE",
  "SEC_USER_AGENT",
  "SEC_EXPECTED_MACHINE_IDENTITY",
  "DATABENTO_API_KEY",
  "ALERTS_GATEWAY_API_KEY",
  "IBKR_ENABLED",
  "IBKR_FLEX_ENABLED",
  "IBKR_FLEX_TOKEN",
  "IBKR_FLEX_QUERY_ID",
  "SCHWAB_CLIENT_ID",
  "SCHWAB_CLIENT_SECRET",
  "SNAPTRADE_CLIENT_ID",
  "SNAPTRADE_CONSUMER_KEY",
  "PLAID_CLIENT_ID",
  "PLAID_SECRET",
  "PLAID_ENV",
})

CHILD_ENVIRONMENT_ALLOWLISTS = {
  RUN_BASH_ENVIRONMENT: (
    _PROCESS_RUNTIME_ENV_NAMES
    | _AGENT_CORRELATION_ENV_NAMES
    | _AGENT_API_ENV_NAMES
  ),
  CODE_EXECUTE_ENVIRONMENT: (
    _PROCESS_RUNTIME_ENV_NAMES
    | _AGENT_CORRELATION_ENV_NAMES
    | _AGENT_API_ENV_NAMES
    | frozenset(
      {
        "AGENT_CODE_EXECUTE_WORK_DIR",
        "HANK_WORKSPACE_DIR",
        "HOME",
        "MPLBACKEND",
        "MPLCONFIGDIR",
        "PYTHONUNBUFFERED",
        "XDG_CACHE_HOME",
      }
    )
  ),
  AUTONOMOUS_CHILD_ENVIRONMENT: (
    AUTONOMOUS_CHILD_RUNTIME_ENV_NAMES
    | _AUTONOMOUS_CHILD_TOOL_ENV_NAMES
  ),
}


def filter_child_environment(
  env: Mapping[str, str],
  *,
  purpose: str,
) -> Dict[str, str]:
  """Return only the variables explicitly authorized for one child purpose.

  Callers must apply this as the final environment-building step. Adding a new
  gateway secret is safe by default because unknown names are never inherited.
  """
  try:
    allowed_names = CHILD_ENVIRONMENT_ALLOWLISTS[purpose]
  except KeyError as exc:
    raise ValueError(f"Unknown child environment purpose: {purpose}") from exc
  return {
    key: str(value)
    for key, value in env.items()
    if key in allowed_names
  }


__all__ = [
  "AUTONOMOUS_CHILD_ENVIRONMENT",
  "AUTONOMOUS_CHILD_MODEL_ENDPOINT_ENV_NAMES",
  "AUTONOMOUS_CHILD_PROFILES",
  "AUTONOMOUS_CHILD_RUNTIME_ENV_NAMES",
  "CHILD_ENVIRONMENT_ALLOWLISTS",
  "CODE_EXECUTE_ENVIRONMENT",
  "ENVIRONMENT_SEALED_ENV",
  "EnvironmentSealInvalid",
  "PLACEMENT_EPOCH_TOKEN_ENV",
  "ROUTER_KEPT_ENV_NAMES",
  "RUN_BASH_ENVIRONMENT",
  "environment_sealed",
  "filter_child_environment",
]
