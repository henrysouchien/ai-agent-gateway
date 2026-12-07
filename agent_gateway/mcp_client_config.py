from __future__ import annotations

from enum import Enum
import os
import re
import random
import shutil
from pathlib import Path
from typing import Any, Callable, Final, Iterable, Literal, Mapping, Sequence

from mcp import MCPError
from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT

from hank_model_transport.user_runtime_credentials import USER_STORAGE_ID_ENV
from model_authority.run_route import handed_run_route_env

from .child_environment import (
  ENVIRONMENT_SEALED_ENV,
  PLACEMENT_EPOCH_TOKEN_ENV,
  ROUTER_KEPT_ENV_NAMES,
  environment_sealed,
)


class _McpConfigPathUnset(Enum):
  TOKEN = "unset"


McpConfigPathUnset = Literal[_McpConfigPathUnset.TOKEN]
McpConfigPathInput = Path | str | None | McpConfigPathUnset
UNSET: Final[McpConfigPathUnset] = _McpConfigPathUnset.TOKEN
ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
STREAMABLE_HTTP_TYPES = {"streamable-http", "streamable_http", "http", "streamable"}
SUPPORTED_SERVER_TYPES = {"stdio"} | STREAMABLE_HTTP_TYPES
# HANK_MODEL_AUTHORITY_DIR: a stdio child that imports the model authority
# (Risk and Investment servers through hank_model_transport.providers) must load the
# directory its parent loaded, not its own packaged copy.
# USER_STORAGE_ID_ENV and INVESTMENT_TOOLS_STATE_DIR: a placed runtime's gateway
# carries its desk's storage id and Investment state root
# (runtime_placement.runtime_state_environment); every child it starts belongs
# to the same desk and inherits both. The shared gateway has neither, so its
# children get neither: an allowlisted name is copied only when present.
# PLACEMENT_EPOCH_TOKEN_ENV: the SDK starts a stdio server in a session of its own, outside
# the placement's process group, and the server writes the desk; the confirmed stop of a
# local placement finds it by this token.
DEFAULT_ENV_ALLOWLIST = {
  "PATH", "HOME", "LANG", "LC_ALL", "TZ", "TMPDIR", "USER",
  "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE", "NODE_PATH",
  "HANK_MODEL_AUTHORITY_DIR",
  # The instance's org store and key-pool switch, never provider secret values.
  "USER_DATA_DIR", "HANK_CREDENTIAL_POOL",
  USER_STORAGE_ID_ENV, "INVESTMENT_TOOLS_STATE_DIR", PLACEMENT_EPOCH_TOKEN_ENV,
  # A sealed placed runtime's servers load no configuration source of their own either.
  ENVIRONMENT_SEALED_ENV,
}
# Set in every stdio child the gateway starts, whatever its repo or interpreter.
# FastMCP's server banner makes a blocking PyPI version check on every `run()`:
# an outbound call per spawn that stalls the spawn for seconds wherever the
# resolver does not answer. Both are FastMCP's own settings (`FASTMCP_` prefix;
# read by fastmcp 4.0.4 and 4.1.0, the versions the gateway, Risk and Edgar
# children pin). A server entry's own `env` still overrides either.
MCP_CHILD_FIXED_ENV: Final[Mapping[str, str]] = {
  "FASTMCP_SHOW_SERVER_BANNER": "false",
  "FASTMCP_CHECK_FOR_UPDATES": "off",
}
MCP_STDIO_CONNECT_RETRIES_ENV = "MCP_STDIO_CONNECT_RETRIES"
MCP_STDIO_CONNECT_BACKOFF_ENV = "MCP_STDIO_CONNECT_BACKOFF_S"
MCP_STDIO_CONNECT_STABILIZE_ENV = "MCP_STDIO_CONNECT_STABILIZE_S"
MCP_STARTUP_CONCURRENCY_ENV = "MCP_STARTUP_CONCURRENCY"
MCP_STDIO_CONNECT_RETRIES_DEFAULT = 3
MCP_STDIO_CONNECT_BACKOFF_DEFAULT = 0.4
MCP_STDIO_CONNECT_STABILIZE_DEFAULT = 0.5
MCP_STARTUP_CONCURRENCY_DEFAULT = 4
MCP_STDIO_RETRYABLE_EXCEPTION_NAMES = {
  "BrokenPipeError",
  "BrokenResourceError",
  "ClosedResourceError",
  "ConnectionAbortedError",
  "ConnectionResetError",
  "EOFError",
  "EndOfStream",
}
MCP_STDIO_RETRYABLE_MESSAGE_MARKERS = (
  "connection closed",
  "connection is closed",
  "transport closed",
  "stream closed",
  "closed stream",
  "broken pipe",
  "connection reset",
)
STDIO_SHELL_COMMAND_NAMES = {"bash", "sh", "zsh"}
STDIO_SHELL_EXEC_ENV_RE = re.compile(
  r'^\s*exec\s+"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?"(?:\s|$)'
)


class McpEnvExpansionError(ValueError):
  """Raised when an MCP template references an undeclared or ambient environment variable."""


def resolve_mcp_config_path(
  config_path: McpConfigPathInput = UNSET,
  *,
  unset: McpConfigPathUnset = UNSET,
  environ: Mapping[str, str] | None = None,
) -> Path | None:
  env = os.environ if environ is None else environ
  if config_path is unset:
    env_path = env.get("MCP_CONFIG_PATH", "").strip()
    if env_path:
      return Path(env_path).expanduser()
    return None
  if config_path is None:
    return None
  return Path(config_path).expanduser()


def declared_run_scoped_env(config: Mapping[str, Any]) -> tuple[str, ...]:
  """The environment names a server entry's `run_scoped_env` declares; absent declares none.

  The one parse of the field: the gateway reads each entry with it, and the isolated start's
  boot probe refuses the entries it refuses.
  """
  raw = config.get("run_scoped_env")
  if raw is None:
    return ()
  if (
    not isinstance(raw, list)
    or not raw
    or any(not isinstance(name, str) or not name.strip() for name in raw)
  ):
    raise ValueError("run_scoped_env must be a non-empty list of environment names")
  names = tuple(name.strip() for name in raw)
  if len(set(names)) != len(names):
    raise ValueError("run_scoped_env must not contain duplicate environment names")
  return names


def scope_run_env(
  declared: Iterable[str],
  environ: Mapping[str, str],
  *,
  projected: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], frozenset[str]]:
  """The one derivation of a child's run-scoped env.

  ``scoped`` holds each declared name SET in ``environ`` (an empty string is a
  set value, carried as-is) overlaid with the projected string entries;
  ``absent`` is every declared name ``scoped`` does not hold, which
  ``build_mcp_env`` renders as an absent child variable.
  """
  declared_names = frozenset(declared)
  scoped = {name: str(environ[name]) for name in declared_names if name in environ}
  if projected is not None:
    for name, value in projected.items():
      if isinstance(name, str) and isinstance(value, str):
        scoped[name] = value
  return scoped, declared_names - scoped.keys()


DOTENV_READS_FIELD = "dotenv_reads"
# A server env name ending in this is a dotenv file's path the server loads with its own code.
# AUTONOMOUS_MCP_SERVER_DOTENV ends in it too, but holds a payload the launcher builds, never a path.
_DOTENV_PATH_SUFFIX = "_DOTENV"
_SERVER_DOTENV_PAYLOAD_ENV = "AUTONOMOUS_MCP_SERVER_DOTENV"
# A server's own bootstrap hydrates a parameter store when this says true (Risk's does).
_PARAMETER_STORE_SWITCH_ENV = "USE_SSM_SECRETS"
_dotenv_copy_dir: Path | None = None


class McpDotenvRefused(ValueError):
  """A server is handed a dotenv it cannot be given safely (no declared reads, or a copy that does not verify)."""


SEALED_ENV_FIELD = "sealed_env"


def declared_sealed_env(config: Mapping[str, Any]) -> dict[str, str]:
  """The literal settings a server entry's `sealed_env` declares; absent declares none.

  The one parse of the field. Under the seal (a person's placed runtime) these are set in the
  server's environment, which beats its own dotenv, so a server that needs a shared service whose
  secret it is never handed runs without that service. Only plain settings: a `${NAME}` reference
  would carry a launcher value, and a router-kept name, a dotenv path, the parameter-store switch,
  the seal flag itself or a name the entry's `env` already sets is refused.
  """
  raw = config.get(SEALED_ENV_FIELD)
  if raw is None:
    return {}
  if (
    not isinstance(raw, dict)
    or not raw
    or any(not isinstance(name, str) or not name.strip() for name in raw)
    or any(not isinstance(value, str) for value in raw.values())
  ):
    raise ValueError(f"{SEALED_ENV_FIELD} must be a non-empty object of environment names to string values")
  server_env = config.get("env")
  env_names = set(server_env) if isinstance(server_env, dict) else set()
  for name, value in raw.items():
    if "${" in value:
      raise ValueError(f"{SEALED_ENV_FIELD} {name} must be a literal, not an environment reference")
    if (
      name in ROUTER_KEPT_ENV_NAMES
      or name.endswith(_DOTENV_PATH_SUFFIX)
      or name in {_PARAMETER_STORE_SWITCH_ENV, ENVIRONMENT_SEALED_ENV}
    ):
      raise ValueError(f"{SEALED_ENV_FIELD} must not set {name}")
    if name in env_names:
      raise ValueError(f"{SEALED_ENV_FIELD} {name} is also set by the entry's env")
  return dict(raw)


def narrow_handed_dotenvs(
  env: dict[str, str], config: Mapping[str, Any], *, server: str,
  launcher_environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
  """Replace every dotenv path in a stdio server's `env` with a private copy holding only the names
  its template entry declares under `dotenv_reads`, and never a router-kept name.

  The server loads that file with its own code, which knows nothing of this gateway's seal: a file
  handed whole gives it every signing key and secret the file holds. A server handed a dotenv
  without declaring what it reads is refused rather than handed the file whole.
  Under the seal (a person's placed runtime) the server also hydrates no parameter store of its
  own: its environment says `USE_SSM_SECRETS=false`, which Risk's bootstrap reads before its file
  (the file loads with override off), and no copy carries that switch. The entry's `sealed_env`
  settings are set in its environment too (parsed in both shapes, so a bad entry refuses
  everywhere). A declared read the file lacks comes from `launcher_environ`, what the router
  already hydrated, so a value only the store held still reaches the server, and only if it is
  declared. A seal flag other than absent or exactly "1" raises `EnvironmentSealInvalid`.
  """
  sealed_settings = declared_sealed_env(config)
  sealed = environment_sealed(env)
  if sealed:
    env[_PARAMETER_STORE_SWITCH_ENV] = "false"
    env.update(sealed_settings)
  handed = sorted(
    name for name in env
    if name.endswith(_DOTENV_PATH_SUFFIX) and name != _SERVER_DOTENV_PAYLOAD_ENV and env[name]
  )
  if not handed:
    return env
  reads = config.get(DOTENV_READS_FIELD)
  if not isinstance(reads, list) or not all(isinstance(name, str) and name for name in reads):
    raise McpDotenvRefused(
      f"MCP server {server} is handed {', '.join(handed)} but its template entry declares no "
      f"{DOTENV_READS_FIELD} list of the names it reads"
    )
  keep = frozenset(reads) - ({_PARAMETER_STORE_SWITCH_ENV} if sealed else frozenset())
  supplied = {
    name: str(launcher_environ[name]) for name in keep if name in (launcher_environ or {})
  } if sealed and launcher_environ is not None else {}
  for name in handed:
    env[name] = str(_dotenv_copy_keeping(Path(env[name]), keep, server=server, supplied=supplied))
  return env


def _dotenv_copy_keeping(
  source: Path, keep: frozenset[str], *, server: str, supplied: Mapping[str, str],
) -> Path:
  import hashlib
  import json
  import tempfile

  from dotenv import dotenv_values

  global _dotenv_copy_dir
  try:
    values = dotenv_values(source)
  except (OSError, UnicodeDecodeError) as exc:
    raise McpDotenvRefused(f"MCP server {server}: its dotenv cannot be read") from exc
  kept = {
    name: value for name, value in {**supplied, **values}.items()
    if name in keep and name not in ROUTER_KEPT_ENV_NAMES and value is not None
  }
  text = "".join(f"{name}={json.dumps(value, ensure_ascii=False)}\n" for name, value in sorted(kept.items()))
  if _dotenv_copy_dir is None or not _dotenv_copy_dir.is_dir():
    _dotenv_copy_dir = Path(tempfile.mkdtemp(prefix="hank-mcp-dotenv-"))  # 0700
  target = _dotenv_copy_dir / f"{hashlib.sha256(text.encode()).hexdigest()[:24]}.env"
  descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
  with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
    stream.write(text)
  if dotenv_values(target) != kept:
    target.unlink(missing_ok=True)
    raise McpDotenvRefused(f"MCP server {server}: its dotenv copy does not read back as written")
  return target


def build_mcp_env(
  server_env: Mapping[str, Any] | None,
  *,
  environ: Mapping[str, str],
  base_environ: Mapping[str, str] | None = None,
  absent: frozenset[str] = frozenset(),
) -> dict[str, str]:
  allowlist_source = base_environ if base_environ is not None else (
    environ
    if any(k in DEFAULT_ENV_ALLOWLIST for k in environ)
    else os.environ
  )
  env = {k: str(v) for k, v in allowlist_source.items() if k in DEFAULT_ENV_ALLOWLIST}
  env.update(handed_run_route_env(allowlist_source))
  env.update(MCP_CHILD_FIXED_ENV)
  if not isinstance(server_env, dict):
    return env

  for key, value in server_env.items():
    if value is None:
      continue
    if any(ref in absent for ref in ENV_REF_RE.findall(str(value))):
      continue
    env[str(key)] = expand_env_refs(value, environ=environ)
  return env


def expand_env_refs(value: Any, *, environ: Mapping[str, str]) -> str:

  def expand(match: re.Match[str]) -> str:
    name = match.group(1)
    if name not in environ:
      raise McpEnvExpansionError(
        f"MCP template references undeclared environment variable: {name}"
      )
    return str(environ[name])

  return ENV_REF_RE.sub(expand, str(value))


def expand_http_template(value: Any, *, environ: Mapping[str, str]) -> str:
  """Expand ${NAME} in an HTTP url or header.

  An unset or empty name is the same refusal as an undeclared variable.
  Substituting "" would turn ${RISK_API_URL}/api/mcp/... into a relative URL.
  Stdio env blocks keep expand_env_refs, which substitutes a declared empty value.
  """

  def expand(match: re.Match[str]) -> str:
    name = match.group(1)
    resolved = environ.get(name)
    if resolved is None or resolved == "":
      raise McpEnvExpansionError(
        f"MCP template references undeclared environment variable: {name}"
      )
    return str(resolved)

  return ENV_REF_RE.sub(expand, str(value))


def build_http_headers(
  headers: Mapping[str, Any] | None,
  *,
  environ: Mapping[str, str],
) -> dict[str, str]:
  if not isinstance(headers, dict):
    return {}
  return {
    str(key): expand_http_template(value, environ=environ)
    for key, value in headers.items()
    if value is not None
  }


def env_nonnegative_int(
  name: str,
  default: int,
  *,
  environ: Mapping[str, str] | None = None,
  logger: Any | None = None,
) -> int:
  env = os.environ if environ is None else environ
  raw = env.get(name)
  if raw is None or not raw.strip():
    return default
  try:
    return max(0, int(raw))
  except ValueError:
    if logger is not None:
      logger.warning("Ignoring invalid %s=%r; using %d", name, raw, default)
    return default


def env_nonnegative_float(
  name: str,
  default: float,
  *,
  environ: Mapping[str, str] | None = None,
  logger: Any | None = None,
) -> float:
  env = os.environ if environ is None else environ
  raw = env.get(name)
  if raw is None or not raw.strip():
    return default
  try:
    return max(0.0, float(raw))
  except ValueError:
    if logger is not None:
      logger.warning("Ignoring invalid %s=%r; using %.3f", name, raw, default)
    return default


def stdio_connect_retries(
  *,
  environ: Mapping[str, str] | None = None,
  logger: Any | None = None,
) -> int:
  return env_nonnegative_int(
    MCP_STDIO_CONNECT_RETRIES_ENV,
    MCP_STDIO_CONNECT_RETRIES_DEFAULT,
    environ=environ,
    logger=logger,
  )


def stdio_connect_retry_delay(
  attempt: int,
  *,
  environ: Mapping[str, str] | None = None,
  logger: Any | None = None,
  jitter_fn: Callable[[float, float], float] | None = None,
) -> float:
  base = env_nonnegative_float(
    MCP_STDIO_CONNECT_BACKOFF_ENV,
    MCP_STDIO_CONNECT_BACKOFF_DEFAULT,
    environ=environ,
    logger=logger,
  )
  if base <= 0:
    return 0.0
  capped_attempt = max(0, attempt - 1)
  jitter = random.uniform if jitter_fn is None else jitter_fn
  return (base * (2 ** capped_attempt)) + jitter(0.0, base)


def stdio_connect_stabilize_delay(
  *,
  environ: Mapping[str, str] | None = None,
  logger: Any | None = None,
) -> float:
  return env_nonnegative_float(
    MCP_STDIO_CONNECT_STABILIZE_ENV,
    MCP_STDIO_CONNECT_STABILIZE_DEFAULT,
    environ=environ,
    logger=logger,
  )


def startup_concurrency_limit(
  *,
  environ: Mapping[str, str] | None = None,
  logger: Any | None = None,
) -> int:
  env = os.environ if environ is None else environ
  raw = env.get(MCP_STARTUP_CONCURRENCY_ENV)
  if raw is None or not raw.strip():
    return MCP_STARTUP_CONCURRENCY_DEFAULT
  try:
    value = int(raw)
  except ValueError:
    value = -1
  if value < 0:
    if logger is not None:
      logger.warning(
        "Ignoring invalid %s=%r; using %d",
        MCP_STARTUP_CONCURRENCY_ENV,
        raw,
        MCP_STARTUP_CONCURRENCY_DEFAULT,
      )
    return MCP_STARTUP_CONCURRENCY_DEFAULT
  return value


def iter_exception_tree(exc: BaseException):
  yield exc
  children = getattr(exc, "exceptions", None)
  if not isinstance(children, (list, tuple)):
    return
  for child in children:
    if isinstance(child, BaseException):
      yield from iter_exception_tree(child)


def is_retryable_stdio_connect_error(exc: BaseException) -> bool:
  for candidate in iter_exception_tree(exc):
    if isinstance(candidate, MCPError):
      if candidate.code == CONNECTION_CLOSED:
        return True
      continue
    if type(candidate).__name__ in MCP_STDIO_RETRYABLE_EXCEPTION_NAMES:
      return True
    if isinstance(candidate, OSError) and any(
      marker in str(candidate).lower() for marker in MCP_STDIO_RETRYABLE_MESSAGE_MARKERS
    ):
      return True
  return False


def is_retryable_stdio_startup_error(exc: BaseException) -> bool:
  """Include timeouts for startup/future calls, never for in-flight replay.

  A timed-out tool may already have applied side effects; the reconnect-and-replay
  path must keep using ``is_retryable_stdio_connect_error`` instead.
  """
  if is_retryable_stdio_connect_error(exc):
    return True
  return any(
    isinstance(candidate, TimeoutError)
    or (isinstance(candidate, MCPError) and candidate.code == REQUEST_TIMEOUT)
    for candidate in iter_exception_tree(exc)
  )


def resolve_missing_stdio_executable(
  command: str,
  args: Sequence[str],
  env: Mapping[str, str],
) -> str | None:
  """Pre-spawn check: return a message naming a decisively missing stdio
  executable, or ``None`` when the target exists or cannot be decisively
  resolved.

  Two decisively resolvable shapes are covered:

  - direct argv: the configured command itself, either as an absolute path or
    via PATH lookup against the spawn env (mirroring ``os.get_exec_path``);
  - ``bash -c 'exec "$VAR" ...'``: ``$VAR`` is resolved from the spawn env and
    its target is checked the same way.

  Anything else (relative paths, unrecognized shell scripts, further
  indirection) returns ``None`` so spawn behavior is unchanged.  This keeps a
  deleted server executable (e.g. an out-of-band-removed venv) from being
  misclassified as a retryable transient transport failure.
  """
  target = str(command).strip()
  if not target:
    return None
  source = f"command {target!r}"

  if (
    os.path.basename(target) in STDIO_SHELL_COMMAND_NAMES
    and len(args) >= 2
    and str(args[0]) == "-c"
  ):
    match = STDIO_SHELL_EXEC_ENV_RE.match(str(args[1]))
    if match is None:
      return None
    var_name = match.group(1)
    resolved = str(env.get(var_name, "")).strip()
    if not resolved:
      return (
        f"stdio executable reference ${{{var_name}}} is unset or empty in the "
        "spawn environment"
      )
    target = resolved
    source = f"${{{var_name}}}"

  if os.sep in target:
    if not os.path.isabs(target):
      return None
    path = Path(target)
    if not path.exists():
      return f"stdio executable does not exist: {target} (from {source})"
    if not path.is_file() or not os.access(target, os.X_OK):
      return (
        f"stdio executable is not an executable file: {target} (from {source})"
      )
    return None

  if shutil.which(target, path=env.get("PATH") or os.defpath) is None:
    return f"stdio executable {target!r} not found on spawn PATH (from {source})"
  return None


def safe_cache_name(name: str) -> str:
  return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._") or "server"


def parse_allowed_tools(value: Any) -> tuple[str, ...] | None:
  """Return one configured server's exact tool allowlist, when present."""

  if value is None:
    return None
  if not isinstance(value, list) or not value:
    raise ValueError("allowed_tools must be a non-empty list of tool names")
  if any(
    not isinstance(name, str)
    or not name
    or name != name.strip()
    or any(ord(character) < 32 or ord(character) == 127 for character in name)
    for name in value
  ):
    raise ValueError("allowed_tools must contain canonical non-empty tool names")
  names = tuple(value)
  if len(set(names)) != len(names):
    raise ValueError("allowed_tools must not contain duplicate tool names")
  return names


__all__ = [
  "DEFAULT_ENV_ALLOWLIST",
  "ENV_REF_RE",
  "MCP_CHILD_FIXED_ENV",
  "MCP_STARTUP_CONCURRENCY_ENV",
  "MCP_STARTUP_CONCURRENCY_DEFAULT",
  "MCP_STDIO_CONNECT_BACKOFF_DEFAULT",
  "MCP_STDIO_CONNECT_BACKOFF_ENV",
  "MCP_STDIO_CONNECT_RETRIES_DEFAULT",
  "MCP_STDIO_CONNECT_RETRIES_ENV",
  "MCP_STDIO_CONNECT_STABILIZE_DEFAULT",
  "MCP_STDIO_CONNECT_STABILIZE_ENV",
  "McpConfigPathInput",
  "McpConfigPathUnset",
  "McpEnvExpansionError",
  "MCP_STDIO_RETRYABLE_EXCEPTION_NAMES",
  "MCP_STDIO_RETRYABLE_MESSAGE_MARKERS",
  "STDIO_SHELL_COMMAND_NAMES",
  "STDIO_SHELL_EXEC_ENV_RE",
  "STREAMABLE_HTTP_TYPES",
  "SUPPORTED_SERVER_TYPES",
  "UNSET",
  "build_http_headers",
  "build_mcp_env",
  "declared_run_scoped_env",
  "declared_sealed_env",
  "env_nonnegative_float",
  "env_nonnegative_int",
  "expand_env_refs",
  "expand_http_template",
  "is_retryable_stdio_connect_error",
  "is_retryable_stdio_startup_error",
  "iter_exception_tree",
  "parse_allowed_tools",
  "resolve_mcp_config_path",
  "resolve_missing_stdio_executable",
  "safe_cache_name",
  "scope_run_env",
  "startup_concurrency_limit",
  "stdio_connect_retries",
  "stdio_connect_retry_delay",
  "stdio_connect_stabilize_delay",
]
