"""Trusted placement state and the local single-writer user-runtime backend."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import signal
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Final, Iterator, Literal, Mapping, Protocol, Sequence, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_serializer

from hank_contracts.user_claims import derive_user_claim_key

from .artifact_paths import user_data_dir as resolve_user_data_dir, user_desk_gateway_root, user_desk_root
from .desk_durability import DeskNotDurable, desk_durability_socket_path, desk_tree_bytes, flush_desk_durable
from .startup_failures import PlacementOwnerRefused
from .tool_redaction import derive_placement_audit_hmac_secret, placement_audit_hmac_key_id
from .user_identity_mapping import parse_storage_identity
from hank_model_transport.user_runtime_credentials import (
  DeskReplica,
  PredecessorInstance,
  USER_RUNTIME_CREDENTIALS_FILE_ENV,
  USER_STORAGE_ID_ENV,
  PlacementKind,
  TookOver,
  UserRuntimeBundleSchemaError,
  UserRuntimeCredentials,
  UserRuntimeIdentity,
  claim_user_id,
  load_user_runtime_credentials,
  mint_user_runtime_credentials,
  placement_approval_claim_key,
  write_user_runtime_credentials,
)

log = logging.getLogger(__name__)

RuntimeState = Literal["starting", "ready", "stopped", "replaced"]

DESK_LEASE_SECONDS = 90.0
LEASE_REFUSED_EXIT = 3
# `desk_sync replicate`'s exits beside LEASE_REFUSED_EXIT (3) and desk_sync's NAMER_OWNER_EXIT (4): the
# final pass did not settle or left files unmirrored, so the writer lease was not released; and
# Litestream failed (it exited at start, could not be proven terminated, or its final flush failed).
# Any non-zero exit still means the desk is not durable; these only name the cause.
FINAL_PASS_UNSETTLED_EXIT = 5
LITESTREAM_FAILED_EXIT = 6
# From the runtime's spawn (restore and migration are already done) to its health answering: the
# gateway app's own boot under its desk's first mirror pass and Litestream's catch-up. User 1's
# 5.3 GB desk took about 60 s in the A63 rehearsal (2026-11-12) and missed the old 60 s bound in
# five runs of six. A runtime that exits is caught at once by `poll`, so this bound costs time only for a hung
# boot. Revert site: case `user-runtime-router-standing-production-deploy`, 2026-11-13 entry.
LOCAL_RUNTIME_READY_TIMEOUT_SECONDS = 180.0
# How long one health request may take before it counts as unanswered. A runtime that exited or
# refuses connections still answers at once; only a hung or busy one costs this bound.
RUNTIME_HEALTH_PROBE_TIMEOUT_SECONDS = 10.0
# When a sign-in may replace a ready placement whose runtime is not provably gone but whose health
# goes unanswered: only after the unanswered probes span this window, with at least this many of them
# and no answer in between. Until then the sign-in is refused `RuntimeBusy` and nothing is stopped. A
# turn stalls a runtime's event loop past one probe (on :8010, 2026-11-17, with the host at load 45 on
# 18 cores, two sign-ins replaced a live runtime twice and ended two turns), so one slow answer
# proves nothing; minutes of silence across spaced probes do. One rule for both backends
# (`RuntimePlacementAuthority._reuse_ready_placement`); a runtime provably gone, or a bundle that does
# not serve the caller, is still re-minted at once. Revert site: these two constants,
# `_reuse_ready_placement` and the "Busy is not dead" paragraph of deploy/user-runtime/README.md.
RUNTIME_UNRESPONSIVE_WINDOW_SECONDS = 300.0
RUNTIME_UNRESPONSIVE_PROBES = 3
# How long one sign-in keeps probing a ready runtime that is not provably gone before it answers
# `runtime_busy`, and how often; the whole wait is ONE unanswered check of the window above. No client
# bounds an init below it: the pane's init is the gateway-chat-client's plain `fetch` with no timeout
# (packages/gateway-chat-client/src/client.ts `#init`, built by src/taskpane/services/gatewayChat.ts),
# the CLI transport sends with `timeout=None` (agent_gateway_cli/transport.py), the edge forwards init
# with `httpx` `timeout=None`, and only `hank tool` bounds its whole call, init included, by
# `--timeout-seconds` (default 600, tool_commands.py). So the bound is the person's wait, not a client
# timeout: 60 s covers the 10-24 s stalls one long turn caused on :8010 (2026-11-17) several times over,
# and since the wait holds the storage's placement lock, a longer one would park every other sign-in of
# the person behind it. One local probe can itself take up to 2 x RUNTIME_HEALTH_PROBE_TIMEOUT_SECONDS,
# so a refusal comes at most that much after the bound. Revert site: these two constants.
RUNTIME_SIGN_IN_WAIT_SECONDS = 60.0
RUNTIME_SIGN_IN_PROBE_INTERVAL_SECONDS = 2.0
RUNTIME_PLACEMENT_DB_FILENAME: Final[str] = "runtime_host.sqlite3"
LOCAL_PLACEMENT_ROW_BACKEND: Final[str] = "local-process"
PLACEMENT_OWNER_MARKER_RELATIVE_PATH: Final[Path] = Path("gateway") / "placement-owner.json"


def runtime_placement_db_path(placement_root: str | os.PathLike[str]) -> Path:
  """Locate the placement registry without creating or opening it."""
  return Path(placement_root).expanduser().resolve() / RUNTIME_PLACEMENT_DB_FILENAME


def replica_root(placement_root: str | os.PathLike[str]) -> Path:
  """Locate the local backend's desk replica, beside the registry, without creating it."""
  return Path(placement_root).expanduser().resolve() / "replicas"


def placement_owner_marker_path(data_dir: str | os.PathLike[str]) -> Path:
  """Locate the shared-tier owner marker without following symlinked state paths."""
  root = Path(data_dir).expanduser().absolute()
  gateway_dir = root / "gateway"
  marker = root / PLACEMENT_OWNER_MARKER_RELATIVE_PATH
  if root.is_symlink() or gateway_dir.is_symlink() or marker.is_symlink():
    raise ValueError("shared-tier placement-owner marker path must not traverse a symlink")
  return marker


def record_shared_tier_data_dir_marker(data_dir: str | os.PathLike[str]) -> Path:
  """Atomically mark an existing data directory as belonging to the edge health unit.

  Returns without creating directories when ``data_dir`` does not exist yet; pre-boot
  stopped windows rely on ``runtime_host.sqlite3`` and the pre-marker host backstop.
  """
  marker = placement_owner_marker_path(data_dir)
  root = marker.parent.parent
  if not root.exists():
    return marker
  if not root.is_dir():
    raise ValueError("shared-tier data directory must be a directory")
  marker.parent.mkdir(mode=0o700, exist_ok=True)
  fd, temporary_name = tempfile.mkstemp(prefix=".placement-owner-", dir=marker.parent)
  temporary = Path(temporary_name)
  try:
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
      stream.write(json.dumps({"placement_owner": "edge"}, sort_keys=True) + "\n")
    os.replace(temporary, marker)
  finally:
    temporary.unlink(missing_ok=True)
  return marker


def clear_shared_tier_data_dir_marker(data_dir: str | os.PathLike[str]) -> None:
  """Remove an obsolete owner marker without creating state paths."""
  marker = placement_owner_marker_path(data_dir)
  if not os.path.lexists(marker):
    return
  if marker.is_dir():
    raise ValueError("shared-tier placement-owner marker must be a regular file")
  marker.unlink()


def read_shared_tier_data_dir_marker(data_dir: str | os.PathLike[str]) -> str | None:
  """Read the closed-set shared-tier owner fact without creating state."""
  marker = placement_owner_marker_path(data_dir)
  if not os.path.lexists(marker):
    return None
  if not marker.is_file():
    raise ValueError("shared-tier placement-owner marker must be a regular file")
  try:
    payload = json.loads(marker.read_text(encoding="utf-8"))
  except (UnicodeError, json.JSONDecodeError) as exc:
    raise ValueError("invalid shared-tier placement-owner marker") from exc
  if not isinstance(payload, dict) or set(payload) != {"placement_owner"} or payload["placement_owner"] != "edge":
    raise ValueError("invalid shared-tier placement-owner marker")
  return "edge"


RuntimeReadinessReason = Literal["ready", "unreachable", "http_status"]
RuntimeStartupReason = Literal[
  "process_exited", "readiness_timeout",
  "missing_approvals_egress_url", "invalid_approvals_egress_url", "research_schema_migration_failed",
  "risk_dotenv_unusable",
]


@dataclass(frozen=True)
class RuntimeReadiness:
  """Secret-free health evidence retained when a local runtime cannot start."""

  ready: bool
  reason: RuntimeReadinessReason
  endpoint: str
  status: int | None = None

  @property
  def diagnostic_code(self) -> str:
    if self.reason == "http_status":
      return f"health_http_{self.status}"
    return "ready" if self.ready else "health_unreachable"

  def as_dict(self) -> dict[str, Any]:
    body: dict[str, Any] = {
      "reason": self.reason,
      "diagnostic_code": self.diagnostic_code,
      "endpoint": self.endpoint,
    }
    if self.status is not None:
      body["status"] = self.status
    return body


class RuntimeStartupError(RuntimeError):
  """A safe, typed startup failure; private process output stays in runtime_log."""

  def __init__(
    self, reason: RuntimeStartupReason, *,
    runtime_log: Path | None = None,
    timeout_seconds: float | None = None,
    readiness: RuntimeReadiness | None = None,
    variable: str | None = None,
    exit_code: int | None = None,
  ) -> None:
    self.reason = reason
    self.runtime_log = runtime_log
    self.timeout_seconds = timeout_seconds
    self.readiness = readiness
    self.variable = variable
    self.exit_code = exit_code
    if reason == "process_exited":
      message = f"user runtime process exited before readiness (exit_code={exit_code})"
    elif reason == "readiness_timeout":
      diagnostic = "no health response" if readiness is None else readiness.diagnostic_code
      message = f"user runtime did not become ready within {timeout_seconds:g} seconds ({diagnostic})"
    elif reason == "risk_dotenv_unusable":
      message = (
        "a dotenv the router hands a placed runtime cannot be read, or copied without the names "
        "the router keeps from it"
      )
    elif reason == "research_schema_migration_failed":
      message = f"research schema migration of the restored desk failed (exit_code={exit_code})"
    elif reason == "missing_approvals_egress_url":
      message = f"{variable} is required for local placement"
    else:
      message = f"{variable} must be an explicit absolute http(s) URL without query or fragment"
    super().__init__(message)

  @property
  def next_call(self) -> str:
    if self.variable is not None:
      return (
        f"set {self.variable} to the edge's absolute http(s) /egress/approvals URL, "
        "then retry placement initialization"
      )
    if self.reason == "risk_dotenv_unusable":
      return (
        "make each *_DOTENV file the router hands on readable UTF-8 with one assignment per line, "
        "then retry POST /api/chat/init"
      )
    if self.reason == "research_schema_migration_failed":
      return (
        "inspect the private runtime_log for the failed research store, repair or migrate it with "
        "scripts/touch_research_schema.py, then retry POST /api/chat/init"
      )
    if self.reason == "process_exited":
      return "inspect the private runtime_log, correct the runtime startup failure, then retry POST /api/chat/init"
    return (
      "inspect the private runtime_log and readiness endpoint, correct the health/startup failure, "
      "then retry POST /api/chat/init"
    )

  def as_dict(self) -> dict[str, Any]:
    body: dict[str, Any] = {"reason": self.reason, "next_call": self.next_call}
    if self.runtime_log is not None:
      body["runtime_log"] = str(self.runtime_log)
    if self.timeout_seconds is not None:
      body["timeout_seconds"] = self.timeout_seconds
    if self.readiness is not None:
      body["readiness"] = self.readiness.as_dict()
    if self.variable is not None:
      body["variable"] = self.variable
    if self.exit_code is not None:
      body["exit_code"] = self.exit_code
    return body


class TornCorpusVersion(BaseModel):
  """A sealed runtime-corpus version the restored desk's ledger names but whose tree is not whole.

  Names only. `corpus_version` is None for a ledger that does not decode."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
  corpus_id: str
  corpus_version: int | None
  reason: str


class RestoreEpoch(BaseModel):
  """The writer epoch acquired by desk_sync before runtime placement."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
  epoch: int = Field(ge=1)
  # How desk_sync won the epoch; None from a desk_sync that did not record it.
  took_over: TookOver | None = None
  predecessor_released: bool | None = None
  # Torn sealed corpus versions restore found and left as written (it completed regardless); desk_sync
  # writes the key only when there are some.
  torn_corpus_versions: list[TornCorpusVersion] = []


# Whole `desk_sync.UPLOAD_INTERVAL`s (a minute each) a namer may stay held before the placement reads it as
# degraded: about three minutes of holding, never a count of mirror passes (they run every second).
HELD_NAMER_DEGRADED_PASSES: Final = 3


class HeldNamer(BaseModel):
  """A file that names other files (a corpus ledger, a model-document binding) `desk_sync` is holding back.

  While one is held the file mirror deletes nothing from the replica, so a permanent fault leaves
  deleted files on it (safe, but stale) until someone fixes the fault. Names and a fixed reason only."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
  path: str
  reason: str
  since: float  # Unix seconds of the first pass that held it.
  passes: int = Field(ge=1)  # The whole `desk_sync.UPLOAD_INTERVAL`s it has been held (at least 1), at the last write.


class WriterRecord(BaseModel):
  """The replica writer record carried from desk_sync to the placement edge.

  `state="released"` at a generation means a confirmed final sync only when `desk_sync` ran with
  `--litestream`: without it `_supervise` makes no final file pass and releases regardless.
  """

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
  epoch: int = Field(ge=1)
  holder: str
  expires_at: float
  state: Literal["held", "released"]
  took_over: TookOver | None = None
  predecessor_released: bool | None = None
  # Paths (never bytes) the final file pass could not mirror: set only on a record kept held.
  unmirrored: list[str] = Field(default_factory=list)
  # The namers the mirror is holding (and so deferring every deletion for), rewritten each pass that
  # changes them; written only when there are some.
  held_namers: list[HeldNamer] = Field(default_factory=list)

  @model_serializer(mode="wrap")
  def _omit_empty_held_namers(self, handler: Any) -> dict[str, Any]:
    data = handler(self)
    if not data.get("held_namers"):
      data.pop("held_namers", None)
    return data

  def degraded(self) -> bool:
    """Typed severity: a namer held past `HELD_NAMER_DEGRADED_PASSES` passes."""
    return any(held.passes >= HELD_NAMER_DEGRADED_PASSES for held in self.held_namers)


class RestoreRefused(BaseModel):
  """A refused restore's current holder, absent only when no holder was read."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
  refused: WriterRecord | None


RestoreResult = TypeAdapter(RestoreEpoch | RestoreRefused)


class EpochFreezeRefused(RuntimeError):
  """A member of a placement's epoch did not stop within the bound after SIGSTOP.

  The epoch is not frozen, so no stop that follows can be confirmed.
  """

  def __init__(self, pids: Sequence[int]) -> None:
    super().__init__(f"placement epoch members still running after SIGSTOP: {list(pids)}")
    self.pids = tuple(pids)


class DeskLeaseRefused(RuntimeError):
  """The replica refused a runtime's writer lease before it could start."""

  def __init__(self, message: str, record: WriterRecord | None) -> None:
    super().__init__(message)
    self.record = record


class RuntimeBusy(RuntimeError):
  """A ready placement's runtime is not provably gone but its health went unanswered: not stopped, not reused.

  The caller is refused for now and retries; the placement is replaced only once it stays
  unanswered across `RUNTIME_UNRESPONSIVE_PROBES` probes spanning `RUNTIME_UNRESPONSIVE_WINDOW_SECONDS`.
  """

  def __init__(self, storage_id: str, generation: int, unanswered_seconds: float) -> None:
    super().__init__(
      f"runtime of storage {storage_id} generation {generation} is not provably gone but has not answered "
      f"its health check for {unanswered_seconds:.0f}s; it was not stopped"
    )
    self.storage_id = storage_id
    self.generation = generation
    self.unanswered_seconds = unanswered_seconds


# How long a caller waits after SIGTERM to a placement's desk_sync process group
# before SIGKILL. A stop is graceful only if this covers everything desk_sync does
# after the signal: the gateway drains up to its uvicorn graceful-shutdown bound
# (30 s: the `timeout_graceful_shutdown` default in gateway_server.py, which
# user_runtime_boot.py leaves unset), then desk_sync runs its final file pass
# (allowance below) and stops Litestream with SIGTERM, waiting up to
# LITESTREAM_STOP_TIMEOUT (10 s, deploy/user-runtime/desk_sync.py). 30 + 20 + 10.
# The AgentCore adapter's stop_product imports this one constant.
PLACEMENT_STOP_GRACE_SECONDS = 30 + 20 + 10

# How long a confirmed stop keeps looking for, and killing, live processes that carry the
# epoch's token (a run's sentinel starts its own session, so the group proof cannot see it).
EPOCH_PROCESS_SWEEP_SECONDS = 5.0
# SIGSTOP is delivered asynchronously: how long `_snapshot_epoch` waits, per freeze, for every
# member it signalled to be stopped (or gone) before the census runs again.
EPOCH_FREEZE_CONFIRM_SECONDS = 2.0

# `psutil.Process.create_time` is the boot time plus the process's tick count; the boot time
# is read in whole seconds and can move when the clock is set, so a process is taken to
# predate a placement only when it started this much before it.
EPOCH_CLOCK_SLACK_SECONDS = 5.0

# A local placement cannot outlive the edge that started it. Its stdin is the
# read end of a pipe whose only write end the edge holds. This preamble saves
# the original process group (also when desk_sync starts a gateway in its own
# group), forks a signal-immune watcher into a separate session, and waits for
# that detach before execing the boot command (same pid, same birth token).
# When the edge's write end closes, the watcher stops the saved group the way
# `_terminate` does: SIGTERM, the stop grace, then SIGKILL if its parent still
# runs. It polls parent identity while idle too, so a normal leader exit leaves
# no watcher behind. `stop()` closes the write end after its own stop.
_EDGE_LIFELINE = """\
import os, select, signal, sys, time
grace = float(sys.argv[1])
leader = os.getpid()
group = os.getpgrp()
ready_read, ready_write = os.pipe()
if os.fork() == 0:
  try:
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
      signal.signal(signum, signal.SIG_IGN)
    os.setsid()
    os.close(ready_read)
    os.write(ready_write, b"1")
    os.close(ready_write)
    while os.getppid() == leader:
      readable, _, _ = select.select([0], [], [], 0.5)
      if readable:
        try:
          data = os.read(0, 4096)
        except OSError:
          break
        if not data:
          break
    if os.getppid() != leader:
      os._exit(0)
    try:
      os.killpg(group, signal.SIGTERM)
    except ProcessLookupError:
      os._exit(0)
    deadline = time.monotonic() + grace
    while os.getppid() == leader and time.monotonic() < deadline:
      time.sleep(0.1)
    if os.getppid() == leader:
      try:
        os.killpg(group, signal.SIGKILL)
      except ProcessLookupError:
        pass
  except BaseException:
    os._exit(1)
  os._exit(0)
os.close(ready_write)
try:
  if os.read(ready_read, 1) != b"1":
    os._exit(1)
finally:
  os.close(ready_read)
null = os.open(os.devnull, os.O_RDONLY)
os.dup2(null, 0)
os.close(null)
os.execvp(sys.argv[2], sys.argv[2:])
"""

# An environment name ending in this holds a dotenv file's path. AUTONOMOUS_MCP_SERVER_DOTENV
# ends in it too but carries a JSON payload the launcher builds for a child, never a path.
_DOTENV_PATH_SUFFIX = "_DOTENV"


def _dotenv_copy_without(source: Path, target: Path, also_stripped: frozenset[str]) -> Path:
  """Write `source` to `target` (0600) without any assignment of a router-kept name
  (`ROUTER_KEPT_ENV_NAMES`) or of `also_stripped`; return `target`.

  Lines are kept byte for byte except the dropped assignments, so the copy parses as the source
  does. The copy is then parsed: if a stripped name is still there (a value spanning lines) or any
  kept name's value changed, the placement refuses rather than hand over a file it cannot vouch for.
  """
  from dotenv import dotenv_values

  from .child_environment import ROUTER_KEPT_ENV_NAMES

  stripped = ROUTER_KEPT_ENV_NAMES | also_stripped

  try:
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
  except (OSError, UnicodeDecodeError) as exc:
    raise RuntimeStartupError("risk_dotenv_unusable") from exc

  def assigned(line: str) -> str | None:
    head = line.lstrip()
    if head.startswith("export "):
      head = head[len("export "):].lstrip()
    name, separator, _ = head.partition("=")
    return name.strip() if separator else None

  kept = "".join(line for line in lines if assigned(line) not in stripped)
  target.parent.mkdir(parents=True, exist_ok=True)
  descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
  with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
    stream.write(kept)
  os.chmod(target, 0o600)
  original, copied = dotenv_values(source), dotenv_values(target)
  if stripped & copied.keys() or copied != {k: v for k, v in original.items() if k not in stripped}:
    target.unlink(missing_ok=True)
    raise RuntimeStartupError("risk_dotenv_unusable")
  return target


def _personal_credential_env_names() -> frozenset[str]:
  from hank_model_transport.providers.anthropic_oauth import ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES, ANTHROPIC_STORE_BASE_ENV
  from hank_model_transport.providers.codex import CODEX_PERSONAL_OAUTH_ENV_NAMES
  from hank_model_transport.providers.copilot_oauth import COPILOT_PERSONAL_OAUTH_ENV_NAMES
  from hank_model_transport.providers.openai import OPENAI_PERSONAL_OAUTH_ENV_NAMES
  from hank_model_transport.providers.google_antigravity_oauth import GOOGLE_ANTIGRAVITY_PERSONAL_OAUTH_ENV_NAMES
  from hank_model_transport.providers.google_oauth import GOOGLE_PERSONAL_OAUTH_ENV_NAMES
  from hank_model_transport.providers.kimi_code_oauth import KIMI_CODE_PERSONAL_OAUTH_ENV_NAMES
  from hank_model_transport.providers.muse_oauth import MUSE_PERSONAL_OAUTH_ENV_NAMES
  from hank_model_transport.providers.xai_oauth import XAI_PERSONAL_OAUTH_ENV_NAMES

  # Environment names that carry one person's OAuth identity or store path,
  # exported beside each provider adapter; `api/credentials.py` reads OpenAI/Codex.
  # A placement that does not admit the operator's seats
  # (`scope_admits_operator_seats`) must not inherit them; org API keys are not in
  # this set. `ANTHROPIC_STORE_BASE_ENV` (`USER_DATA_DIR`) is dropped from the pool
  # names because `_environment` rebinds it per placement.
  return frozenset().union(
    ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES - {ANTHROPIC_STORE_BASE_ENV},
    XAI_PERSONAL_OAUTH_ENV_NAMES,
    KIMI_CODE_PERSONAL_OAUTH_ENV_NAMES,
    GOOGLE_ANTIGRAVITY_PERSONAL_OAUTH_ENV_NAMES,
    GOOGLE_PERSONAL_OAUTH_ENV_NAMES,
    COPILOT_PERSONAL_OAUTH_ENV_NAMES,
    MUSE_PERSONAL_OAUTH_ENV_NAMES,
    OPENAI_PERSONAL_OAUTH_ENV_NAMES,
    CODEX_PERSONAL_OAUTH_ENV_NAMES,
  )

# Approval state stays at the edge; placed processes must not inherit local pins.
APPROVAL_LOCAL_PATH_ENV_NAMES = (
  "GATEWAY_APPROVAL_DB_PATH",
  "AGENT_AUTONOMOUS_APPROVALS_DB_PATH",
  "AGENT_AUTONOMOUS_APPROVAL_DECISIONS_PATH",
  "GATEWAY_APPROVAL_AUDIT_DIR",
)

# The runtime's writable state layout, relative to its placement root (the
# parent of USER_DATA_DIR). Approval stores, their audit and commercial state
# stay on the shared services tier.
_RUNTIME_STATE_PATHS: Mapping[str, str] = {
  "GATEWAY_LOG_DIR": "logs/gateway",
  "TOOL_TIMING_DB_PATH": "logs/gateway/cost.db",
  "GATEWAY_CHAT_LOG_DIR": "logs/chat",
  "LOG_DIR": "logs/service",
  "MCP_CONFIG_TMP_DIR": "tmp/mcp",
  "MODEL_ENGINE_OVERRIDES_DIR": "model-engine-overrides",
  "GATEWAY_SURFACE_CONTENT_PATH": "telemetry/surface_content.jsonl",
}

# The child's own data, relative to the desk root (``users/<sid>``): what a contained
# autonomous child's read-write grant covers and what deploy/user-runtime/desk_sync.py
# mirrors and restores. The session journals are the desk's ``agent-sessions``. The Excel
# relay store is the parent's, not the child's: it sits in the gateway root
# (``_DESK_GATEWAY_STATE_PATHS``). Investment private state is the desk's
# ``investment-tools`` directory: the placement sets INVESTMENT_TOOLS_STATE_DIR to
# it as a locator (investment_state_dir) but never creates it, since a fresh state
# root must be absent for investment_tools state_paths to initialise it.
_DESK_STATE_PATHS: Mapping[str, str] = {
  "AGENT_SESSION_LOG_BASE_DIR": "agent-sessions",
}

# The parent's own data, relative to the per-desk gateway root
# (``artifact_paths.user_desk_gateway_root``, ``<USER_DATA_DIR>/gateway/desks/<sid>``): a
# sibling of the desk, so no child grant on the desk covers it. The jobs database
# (HANK_JOBS_DB_PATH, the locator api/jobs/store.py mounts) and the run owner's database
# (HANK_AUTONOMOUS_RUNS_DB_PATH, created by its store; design unit U2 of
# run-owner-records-across-a-runtime-replacement) are Litestream databases desk_sync
# holds from this registry, replicates as ``users/<sid>/gateway/<name>`` and restores
# with the desk; the placement creates the root, never the files. The Excel relay store's
# state directory (EXCEL_MCP_RELAY_STATE_DIR) is the root itself: the store
# ``relay_requests.sqlite3`` is a WAL database held and replicated like the other two
# (``desk_gateway_databases``), so a replacement runtime finds the issued requests and their
# results (router-first-production-deploy-order §6).
_DESK_GATEWAY_STATE_PATHS: Mapping[str, str] = {
  "HANK_JOBS_DB_PATH": "jobs.sqlite3",
  "HANK_AUTONOMOUS_RUNS_DB_PATH": "autonomous-runs.sqlite3",
  "EXCEL_MCP_RELAY_STATE_DIR": ".",
}

# Default stores inside the desk, also configured by desk_sync before SQLite writes a header.
DESK_DATABASES = ("research.db", "analyst_memory.db")

# The tables Litestream writes into every database it replicates (`_litestream_seq` holds the
# row it rewrites to keep a WAL header; `_litestream_lock` is its write lock). desk_sync configures
# the stores above and the gateway databases before their files exist, so Litestream can write
# these before a store's owner creates its schema: an owner's fresh-or-not test reads a database
# holding only these tables as fresh, and every other table as content.
LITESTREAM_TABLES = frozenset({"_litestream_seq", "_litestream_lock"})

# Registered names that locate a directory, with the database file the store keeps inside it.
_DESK_GATEWAY_DATABASE_IN_DIR: Mapping[str, str] = {
  "EXCEL_MCP_RELAY_STATE_DIR": "relay_requests.sqlite3",
}


def investment_state_dir(user_data_dir: Path, storage_id: str) -> Path:
  """The desk's Investment private-state root, ``<desk root>/investment-tools``.

  The placement owns this layout and hands it to the runtime and its children as an
  explicit ``INVESTMENT_TOOLS_STATE_DIR``. It is a locator only: nothing here creates it.
  """
  return user_desk_root(user_data_dir, storage_id) / "investment-tools"


def shared_commercial_state_dir(services_root: str | os.PathLike[str], storage_id: str) -> Path:
  """The placed runtime's commercial-state locator on the shared services tier."""
  canonical_id = parse_storage_identity(storage_id).storage_id
  return Path(services_root).expanduser().absolute() / "commercial" / canonical_id


def placed_storage_user_data_dir(services_root: str | os.PathLike[str], storage_id: str) -> Path:
  """Locate the approval keeper's per-storage root without creating it."""
  canonical_id = parse_storage_identity(storage_id).storage_id
  return (Path(services_root).expanduser() / canonical_id).resolve()


def placed_approval_ledger_path(services_root: str | os.PathLike[str], storage_id: str) -> Path:
  """Locate the shared-tier approval keeper's ledger without creating it."""
  return placed_storage_user_data_dir(services_root, storage_id) / "gateway" / "approvals.sqlite3"


def desk_gateway_state(user_data_dir: Path, storage_id: str) -> tuple[Path, dict[str, Path]]:
  """The desk's parent-only gateway root and each registered path in it, keyed by env name.

  The one answer both ``desk_sync`` (what to replicate and restore) and the child containment
  (what to keep out of every grant, through ``placed_parent_only_roots``) read, from
  ``(user_data_dir, storage_id)``.
  Pure: it creates nothing (``create_desk_gateway_root``). A malformed storage id raises
  ``StorageIdentityFinding``.
  """
  storage_id = parse_storage_identity(storage_id).storage_id
  root = user_desk_gateway_root(user_data_dir, storage_id)
  return root, {name: root / relative for name, relative in _DESK_GATEWAY_STATE_PATHS.items()}


def desk_gateway_databases(user_data_dir: Path, storage_id: str) -> tuple[Path, ...]:
  """The database files of the desk's gateway root: what ``desk_sync`` configures and replicates.

  ``desk_gateway_state``'s paths, with each registered directory replaced by the database
  file inside it (the relay store's ``relay_requests.sqlite3``).
  """
  _, state = desk_gateway_state(user_data_dir, storage_id)
  return tuple(
    path / _DESK_GATEWAY_DATABASE_IN_DIR[name] if name in _DESK_GATEWAY_DATABASE_IN_DIR else path
    for name, path in state.items()
  )


def create_desk_gateway_root(user_data_dir: Path, storage_id: str) -> Path:
  """Create ``gateway``, ``gateway/desks`` and ``gateway/desks/<sid>``, each 0700, and return the last.

  Each level is made with ``mkdir(mode=0o700)`` and ``chmod(0o700)``: ``mkdir(parents=True,
  mode=0o700)`` gives only the leaf that mode and leaves the intermediates to the umask, and
  a directory an earlier process left looser is tightened. The root must exist before a
  child's policy is built, because the policy pins it by identity. Never creates a file.
  """
  root, _ = desk_gateway_state(user_data_dir, storage_id)
  for directory in (root.parent.parent, root.parent, root):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
  return root


def desk_replicated_bytes(user_data_dir: Path, storage_id: str) -> int:
  """Bytes of the regular files in the desk and in its gateway root: the most a whole-desk barrier can have to upload."""
  root, _ = desk_gateway_state(user_data_dir, storage_id)
  return desk_tree_bytes(user_desk_root(user_data_dir, storage_id)) + desk_tree_bytes(root)


def _placed_location(environ: Mapping[str, str] | None) -> tuple[Path, str] | None:
  env = os.environ if environ is None else environ
  if USER_STORAGE_ID_ENV not in env:
    return None
  storage_id = parse_storage_identity(env[USER_STORAGE_ID_ENV]).storage_id
  return resolve_user_data_dir(environ=env), storage_id


def placed_desk_root(environ: Mapping[str, str] | None = None) -> Path | None:
  """The desk root of this process when it is a placed runtime, else None.

  The one owner of what "placed" means: ``HANK_USER_STORAGE_ID`` is present, which
  ``runtime_state_environment`` exports and children inherit, and the shared
  gateway never sets. A present value that does not parse is a placement fault
  and raises ``StorageIdentityFinding``; it never reads as unplaced. The data dir
  is the gateway's own ``artifact_paths.user_data_dir`` resolution of ``environ``
  (the process environment when omitted).
  """
  placed = _placed_location(environ)
  return None if placed is None else user_desk_root(*placed)


def placed_desk_gateway_databases(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
  """The placed desk's parent-only databases, from the replication registry; none unplaced."""
  placed = _placed_location(environ)
  return () if placed is None else desk_gateway_databases(*placed)


def placed_parent_only_roots(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
  """The directories a placed process holds as parent-only authority: its gateway root; none unplaced.

  Answers with ``placed_desk_root``'s own test of "placed", so there is one owner of that
  question. The child containment registers each root and refuses any grant that reaches it.
  """
  placed = _placed_location(environ)
  return () if placed is None else (desk_gateway_state(*placed)[0],)


PLACEMENT_OWNER_ENV = "HANK_PLACEMENT_OWNER"
_PLACEMENT_OWNERS: tuple[str, ...] = ("edge",)


def placement_owner_from_environ(environ: Mapping[str, str] | None = None) -> Literal["edge"] | None:
  """Who places this process's users: ``"edge"`` when the router does, else ``None``.

  ``HANK_PLACEMENT_OWNER`` is a closed set, parsed once by ``api/main.py`` as it
  composes the app: unset or empty is ``None`` (the gateway serves agents itself);
  ``edge`` is the shared tier behind the user-runtime router, which composes no
  agent entry. Any other value raises ``PlacementOwnerRefused`` and the process
  never serves. The environment is ``os.environ`` when omitted.
  """
  env = os.environ if environ is None else environ
  value = env.get(PLACEMENT_OWNER_ENV, "")
  if value == "":
    return None
  if value == "edge":
    return "edge"
  raise PlacementOwnerRefused(value, _PLACEMENT_OWNERS)


# The AgentCore runtime session id the edge minted for this session, named in the adapter's
# `edge-clock.json` (`session_id`) and handed to the product process under this variable: the
# instance identity (a snapshot-restored guest can share boot_id, RNG and process state with another).
RUNTIME_SESSION_ID_ENV = "HANK_RUNTIME_SESSION_ID"


@dataclass(frozen=True, slots=True)
class RuntimeCredentialFiles:
  """The runtime's credential files and replicator config, named once (``runtime_credential_files``)."""

  bundle: Path
  # The edge's send stamp of the first bootstrap with this runtime's monotonic receipt and
  # boot id (not secret; written once, beside the bundle, never inside the signed bundle).
  edge_clock: Path
  desk_credentials: Path
  aws_config: Path
  # The replicator's configuration (A47/A50: rendered here, never under the desk).
  litestream_config: Path


def runtime_credential_files(runtime_root: str | os.PathLike[str]) -> RuntimeCredentialFiles:
  """The credential files and the replicator's config of the runtime whose placement root is ``runtime_root``.

  The placement root is the parent of ``USER_DATA_DIR``. The one owner of these names: the
  adapter writes through it, ``desk_sync`` renders the replicator's config at ``litestream_config``
  and a placed child's containment policy derives its protected paths from it. ``bundle`` is
  written once per session and in place, as is ``edge_clock``; ``desk_credentials`` and ``aws_config`` are replaced
  by rename on every lease event; ``litestream_config`` is rewritten on every reconcile, and
  names the replica key of every database, so it lies beneath no child grant (A50).
  """
  root = Path(runtime_root)
  return RuntimeCredentialFiles(
    bundle=root / "bundle.json",
    edge_clock=root / "edge-clock.json",
    desk_credentials=root / "desk-credentials.json",
    aws_config=root / "aws-config",
    litestream_config=root / "litestream.yml",
  )


class UnregisteredDeskStatePath(ValueError):
  """A name that is in neither registry (``_DESK_STATE_PATHS``, ``_DESK_GATEWAY_STATE_PATHS``)."""

  def __init__(self, name: str) -> None:
    self.name = name
    super().__init__(
      f"{name!r} is not a registered state path; registered desk paths: "
      f"{sorted(_DESK_STATE_PATHS)}, registered gateway paths: {sorted(_DESK_GATEWAY_STATE_PATHS)}"
    )


def _registered_state_paths(user_data_dir: Path, storage_id: str) -> dict[str, Path]:
  """Every registered path of one placed desk by env name: the child's desk paths, then the parent's gateway paths."""
  desk = user_desk_root(user_data_dir, storage_id)
  return {
    **{name: desk / relative for name, relative in _DESK_STATE_PATHS.items()},
    **desk_gateway_state(user_data_dir, storage_id)[1],
  }


def placed_state_path(name: str, environ: Mapping[str, str] | None = None) -> Path | None:
  """The exact registered path ``name`` names for this placed process, else None.

  The value ``runtime_state_environment`` exports under ``name``: ``<desk>/<path>`` for a
  name of ``_DESK_STATE_PATHS`` and ``<gateway root>/<path>`` for a name of
  ``_DESK_GATEWAY_STATE_PATHS`` (``desk_gateway_state``). None when the process is unplaced;
  a malformed storage id raises ``StorageIdentityFinding`` as ``placed_desk_root`` does. Only
  registered keys qualify: any other name, runtime-state roots included, raises
  ``UnregisteredDeskStatePath`` whether or not the process is placed.
  """
  if name not in _DESK_STATE_PATHS and name not in _DESK_GATEWAY_STATE_PATHS:
    raise UnregisteredDeskStatePath(name)
  placed = _placed_location(environ)
  return None if placed is None else _registered_state_paths(*placed)[name]


def runtime_state_environment(user_data_dir: Path, storage_id: str) -> dict[str, str]:
  """Every writable state root of one placed runtime, created and as env values.

  Everything is the runtime's own: an inherited shared-tier path would put two
  users' logs or telemetry in one place. The child's own data (session journals) sits
  under the replicated desk root. The parent's databases (the jobs database
  ``HANK_JOBS_DB_PATH``, the run owner's database ``HANK_AUTONOMOUS_RUNS_DB_PATH`` and the
  Excel relay store in ``EXCEL_MCP_RELAY_STATE_DIR``) sit in the per-desk gateway root
  (``desk_gateway_state``), replicated with the desk but beneath no child grant; the
  rest sits under the placement root, the parent of ``user_data_dir``.
  The storage id is exported too, and the
  Investment private-state root as ``INVESTMENT_TOOLS_STATE_DIR`` (the desk's
  ``investment-tools``, see ``investment_state_dir``): that locator is the only
  way investment_tools places its state, in this runtime and in every child
  that inherits it. Investment state is the one root not created here;
  investment_tools initialises it on first use. The gateway root is created here, each
  level 0700 (``create_desk_gateway_root``), because a child's policy pins it by identity.
  """
  storage_id = parse_storage_identity(storage_id).storage_id
  runtime_root = user_data_dir.parent
  paths = {name: runtime_root / relative for name, relative in _RUNTIME_STATE_PATHS.items()}
  paths.update(_registered_state_paths(user_data_dir, storage_id))
  create_desk_gateway_root(user_data_dir, storage_id)
  environ: dict[str, str] = {
    USER_STORAGE_ID_ENV: storage_id,
    "INVESTMENT_TOOLS_STATE_DIR": str(investment_state_dir(user_data_dir, storage_id)),
    # The research store and its scan payloads live in the desk. The product reads this name
    # before USER_DATA_DIR, so a value inherited from the edge put them outside the desk, where
    # they were not replicated and every durability barrier naming them was refused.
    "RESEARCH_WORKSPACE_DATA_DIR": str(user_data_dir),
  }
  for name, path in paths.items():
    (path if name.endswith("_DIR") else path.parent).mkdir(parents=True, exist_ok=True, mode=0o700)
    environ[name] = str(path)
  return environ


def _now() -> float:
  return time.time()


def parse_positive_pid(raw: object) -> int:
  """The one pid shape the system signals or records: a positive int32."""
  if type(raw) is int and 0 < raw <= 0x7FFFFFFF:
    return raw
  raise ValueError(f"pid must be a positive 32-bit integer, got {raw!r}")


def _linux_proc_stat_birth_token(raw: str) -> str:
  """Return Linux ``/proc/<pid>/stat`` field 22, or an empty token."""

  if not isinstance(raw, str):
    return ""
  comm_end = raw.rfind(")")
  if comm_end < 0:
    return ""
  fields_from_state = raw[comm_end + 1 :].split()
  if len(fields_from_state) <= 19:
    return ""
  token = fields_from_state[19]
  return token if token.isdecimal() else ""


def pid_birth_token(
  pid: int, *, platform: str | None = None, run_ps: Any = None, path_cls: Any = Path,
) -> str:
  """Process-birth identity; empty string when unavailable or pid is not a positive int32."""

  if type(pid) is not int or not (0 < pid <= 0x7FFFFFFF):
    return ""
  if (sys.platform if platform is None else platform) == "linux":
    try:
      raw = path_cls(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
      return ""
    return _linux_proc_stat_birth_token(raw)
  try:
    out = (subprocess.run if run_ps is None else run_ps)(
      ["ps", "-p", str(pid), "-o", "lstart="],
      capture_output=True, text=True, timeout=5,
    )
  except (OSError, subprocess.SubprocessError):
    return ""
  return out.stdout.strip()


@dataclass(frozen=True)
class RuntimePlacement:
  storage_id: str
  url: str
  state: RuntimeState
  backend: str
  handle: str | None
  bundle_path: str
  generation: int
  started_at: float
  updated_at: float
  handle_birth: str | None = None


@dataclass(frozen=True)
class ApprovalLedgerMigration:
  source: Path
  destination: Path
  pending_count: int
  placement: RuntimePlacement


class PlacementKindConflictError(ValueError):
  stored_kind: PlacementKind
  requested_kind: PlacementKind

  def __init__(self, stored_kind: PlacementKind, requested_kind: PlacementKind) -> None:
    self.stored_kind = stored_kind
    self.requested_kind = requested_kind
    super().__init__(f"placement root is stamped for backend {stored_kind!r}, refusing {requested_kind!r}")


class RuntimePlacementStore:
  """Persist routing facts only; credentials stay in private bundle files."""

  def __init__(
    self, path: str | os.PathLike[str], *, placement_kind: PlacementKind | None = None,
  ) -> None:
    self.path = Path(path).expanduser().resolve()
    self.path.parent.mkdir(parents=True, exist_ok=True)
    with self._connection() as connection:
      connection.execute("PRAGMA journal_mode=WAL")
      connection.execute("""
        CREATE TABLE IF NOT EXISTS runtime_host_meta (
          singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
          placement_kind TEXT NOT NULL CHECK (placement_kind IN ('local', 'agentcore')),
          updated_at REAL NOT NULL
        )
      """)
      connection.execute("""
        CREATE TABLE IF NOT EXISTS runtime_placements (
          storage_id TEXT PRIMARY KEY, url TEXT NOT NULL, state TEXT NOT NULL,
          backend TEXT NOT NULL, handle TEXT, bundle_path TEXT NOT NULL,
          generation INTEGER NOT NULL, started_at REAL NOT NULL, updated_at REAL NOT NULL,
          handle_birth TEXT
        )
      """)
      columns = {row[1] for row in connection.execute("PRAGMA table_info(runtime_placements)").fetchall()}
      if "handle_birth" not in columns:
        # One-time migration: pre-existing rows have no recorded spawn birth
        # token (and under rule 7 a deploy drains live work before restart),
        # so their handle_birth stays NULL (unverified) and stop never signals them.
        connection.execute("ALTER TABLE runtime_placements ADD COLUMN handle_birth TEXT")
      connection.execute("""
        CREATE TABLE IF NOT EXISTS runtime_shutdown_sessions (
          handle TEXT PRIMARY KEY, storage_id TEXT NOT NULL, generation INTEGER
        )
      """)
      shutdown_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(runtime_shutdown_sessions)").fetchall()
      }
      if "generation" not in shutdown_columns:
        connection.execute("ALTER TABLE runtime_shutdown_sessions ADD COLUMN generation INTEGER")
      connection.execute("""
        CREATE TABLE IF NOT EXISTS runtime_instances (
          storage_id TEXT NOT NULL, generation INTEGER NOT NULL,
          instance_seen_at REAL NOT NULL, max_lifetime_s INTEGER,
          PRIMARY KEY (storage_id, generation)
        )
      """)
      instance_columns = {row[1] for row in connection.execute("PRAGMA table_info(runtime_instances)").fetchall()}
      if "instance_seen_maxerror_s" not in instance_columns:
        # Rows recorded before the stamp carried its clock error stay NULL: they never clear a bound.
        connection.execute("ALTER TABLE runtime_instances ADD COLUMN instance_seen_maxerror_s REAL")
      connection.execute("""
        CREATE TABLE IF NOT EXISTS confirmed_stops (
          storage_id TEXT NOT NULL, generation INTEGER NOT NULL, confirmed_at REAL NOT NULL,
          PRIMARY KEY (storage_id, generation)
        )
      """)
    if placement_kind is not None:
      self.record_placement_kind(placement_kind)

  @contextmanager
  def _connection(self) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(self.path, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
      with connection:
        yield connection
    finally:
      connection.close()

  def record_placement_kind(self, placement_kind: PlacementKind) -> None:
    if placement_kind not in ("local", "agentcore"):
      raise ValueError(f"invalid placement_kind: {placement_kind!r}")
    with self._connection() as connection:
      connection.execute("""
        INSERT INTO runtime_host_meta (singleton, placement_kind, updated_at)
        VALUES (1, ?, ?)
        ON CONFLICT(singleton) DO NOTHING
      """, (placement_kind, _now()))
      row = connection.execute(
        "SELECT placement_kind FROM runtime_host_meta WHERE singleton = 1",
      ).fetchone()
      assert row is not None
      stored = row[0]
      if stored not in ("local", "agentcore"):
        raise ValueError(f"invalid placement_kind: {stored!r}")
      if stored != placement_kind:
        raise PlacementKindConflictError(stored, placement_kind)

  def placement_kind(self) -> PlacementKind | None:
    with self._connection() as connection:
      row = connection.execute(
        "SELECT placement_kind FROM runtime_host_meta WHERE singleton = 1",
      ).fetchone()
    if row is None:
      return None
    placement_kind = row[0]
    if placement_kind not in ("local", "agentcore"):
      raise ValueError(f"invalid placement_kind: {placement_kind!r}")
    return placement_kind

  def get(self, storage_id: str) -> RuntimePlacement | None:
    with self._connection() as connection:
      row = connection.execute(
        "SELECT * FROM runtime_placements WHERE storage_id = ?", (storage_id,),
      ).fetchone()
    return RuntimePlacement(**dict(row)) if row is not None else None

  def upsert(self, placement: RuntimePlacement) -> RuntimePlacement:
    with self._connection() as connection:
      connection.execute("""
        INSERT INTO runtime_placements (
          storage_id, url, state, backend, handle, bundle_path, generation,
          started_at, updated_at, handle_birth
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(storage_id) DO UPDATE SET
          url=excluded.url, state=excluded.state, backend=excluded.backend,
          handle=excluded.handle, bundle_path=excluded.bundle_path,
          generation=excluded.generation, started_at=excluded.started_at,
          updated_at=excluded.updated_at, handle_birth=excluded.handle_birth
      """, (
        placement.storage_id, placement.url, placement.state, placement.backend,
        placement.handle, placement.bundle_path, placement.generation,
        placement.started_at, placement.updated_at, placement.handle_birth,
      ))
    return placement

  def mark(self, storage_id: str, state: RuntimeState) -> RuntimePlacement | None:
    with self._connection() as connection:
      connection.execute(
        "UPDATE runtime_placements SET state = ?, updated_at = ? WHERE storage_id = ?",
        (state, _now(), storage_id),
      )
      row = connection.execute(
        "SELECT * FROM runtime_placements WHERE storage_id = ?", (storage_id,),
      ).fetchone()
    return RuntimePlacement(**dict(row)) if row is not None else None

  def list(self) -> list[RuntimePlacement]:
    with self._connection() as connection:
      rows = connection.execute("SELECT * FROM runtime_placements ORDER BY storage_id").fetchall()
    return [RuntimePlacement(**dict(row)) for row in rows]

  def record_confirmed_stop(self, storage_id: str, generation: int) -> None:
    """Record that a stop proved this generation's processes gone; one row per placement."""
    with self._connection() as connection:
      connection.execute("DELETE FROM confirmed_stops WHERE storage_id = ?", (storage_id,))
      connection.execute(
        "INSERT INTO confirmed_stops (storage_id, generation, confirmed_at) VALUES (?, ?, ?)",
        (storage_id, generation, _now()),
      )

  def clear_confirmed_stops(self, storage_id: str) -> None:
    with self._connection() as connection:
      connection.execute("DELETE FROM confirmed_stops WHERE storage_id = ?", (storage_id,))

  def take_confirmed_stop(self, storage_id: str) -> int | None:
    """Read and delete the placement's confirmed stop in one transaction."""
    connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
    try:
      connection.execute("BEGIN IMMEDIATE")
      row = connection.execute(
        "SELECT generation FROM confirmed_stops WHERE storage_id = ?", (storage_id,),
      ).fetchone()
      connection.execute("DELETE FROM confirmed_stops WHERE storage_id = ?", (storage_id,))
      connection.execute("COMMIT")
    finally:
      connection.close()
    return int(row[0]) if row is not None else None

  def record_instance(
    self, storage_id: str, generation: int, instance_seen_at: float, max_lifetime_s: int | None,
    instance_seen_maxerror_s: float | None = None,
  ) -> None:
    """Record when the edge saw a generation's instance acknowledge bootstrap, and the cap in force.

    One instance per generation: the first record stands, a later ready for the same
    generation changes nothing.
    """
    with self._connection() as connection:
      connection.execute(
        "INSERT OR IGNORE INTO runtime_instances "
        "(storage_id, generation, instance_seen_at, max_lifetime_s, instance_seen_maxerror_s) "
        "VALUES (?, ?, ?, ?, ?)",
        (storage_id, generation, instance_seen_at, max_lifetime_s, instance_seen_maxerror_s),
      )

  def instance(self, storage_id: str, generation: int) -> PredecessorInstance | None:
    with self._connection() as connection:
      row = connection.execute(
        "SELECT generation, instance_seen_at, max_lifetime_s, instance_seen_maxerror_s FROM runtime_instances "
        "WHERE storage_id = ? AND generation = ?", (storage_id, generation),
      ).fetchone()
    return None if row is None else PredecessorInstance(**dict(row))

  def latest_instance_before(self, storage_id: str, generation: int) -> PredecessorInstance | None:
    """The newest recorded instance of an earlier generation: the one a successor is handed."""
    with self._connection() as connection:
      row = connection.execute(
        "SELECT generation, instance_seen_at, max_lifetime_s, instance_seen_maxerror_s FROM runtime_instances "
        "WHERE storage_id = ? AND generation < ? ORDER BY generation DESC LIMIT 1",
        (storage_id, generation),
      ).fetchone()
    return None if row is None else PredecessorInstance(**dict(row))

  def retain_shutdown_sessions(self, targets: list[tuple[str, str, int | None]]) -> None:
    """Atomically retain handles and epochs until compute stop and writer proof complete."""
    with self._connection() as connection:
      connection.executemany(
        "INSERT OR REPLACE INTO runtime_shutdown_sessions (storage_id, handle, generation) VALUES (?, ?, ?)",
        targets,
      )

  def retain_shutdown_session(
    self, storage_id: str, handle: str, generation: int | None = None,
  ) -> None:
    self.retain_shutdown_sessions([(storage_id, handle, generation)])

  def list_shutdown_sessions(self) -> list[tuple[str, str, int | None]]:
    with self._connection() as connection:
      rows = connection.execute(
        "SELECT handle, storage_id, generation FROM runtime_shutdown_sessions ORDER BY handle",
      ).fetchall()
    return [(row["handle"], row["storage_id"], row["generation"]) for row in rows]

  def complete_shutdown_session(self, handle: str) -> None:
    with self._connection() as connection:
      connection.execute("DELETE FROM runtime_shutdown_sessions WHERE handle = ?", (handle,))


@runtime_checkable
class DegradedDeskReader(Protocol):
  """A backend that keeps the latest writer record of each placed desk and can name the degraded ones."""

  def degraded_desks(self) -> list[str]: ...


class RuntimeBackend(Protocol):
  """Blocking placement operations; ASGI callers offload these to a worker thread."""

  store: RuntimePlacementStore

  def start(
    self, storage_id: str, identity: UserRuntimeIdentity, desk: DeskReplica,
  ) -> RuntimePlacement: ...

  # The concrete backends' `stop` also takes `require_durable`: a stop of a live runtime that is
  # replaced or idle first puts its whole desk on the replica, else raises `DeskNotDurable` with
  # the runtime untouched (`replace` and a re-minting `start` stop that way).
  def stop(self, placement: RuntimePlacement) -> RuntimePlacement: ...

  def replace(self, placement: RuntimePlacement) -> RuntimePlacement: ...

  def health(self, placement: RuntimePlacement) -> bool: ...

  def shutdown(self) -> None: ...

  def transport(self, placement: RuntimePlacement, *, launch: bool = True) -> httpx.AsyncBaseTransport: ...

  # A placed runtime starts work by itself (schedule ticks, approval resumes)
  # under its product's restart lock. While the deploy holds the host lock the
  # edge closes it: the storage ids returned have acknowledged, so their counts
  # hold everything they admitted. Open reverses it once the host lock is free.
  def close_self_admission(self, placements: Sequence[RuntimePlacement]) -> frozenset[str]: ...

  def open_self_admission(self) -> None: ...


def _storage_id(storage_id: str) -> str:
  identity = parse_storage_identity(storage_id)
  if identity.form != "numeric":
    raise ValueError("storage_id must be a canonical positive numeric identity")
  return identity.storage_id


def _fsync_directory(path: Path) -> None:
  fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
  try:
    os.fsync(fd)
  finally:
    os.close(fd)


if TYPE_CHECKING:
  import psutil

_EpochState = Literal["carries", "foreign", "clear", "untokened", "unreadable"]


class _EpochCensus:
  """Which live processes of this user belong to one placement epoch.

  A process belongs when it carries ``token`` in its environment, is in ``group`` (the
  placement's process group, when given), is an adopted member, or descends from either: a descendant inherits its
  parent's environment unless the parent scrubbed it (a run tool's subprocess started with a
  curated ``env={...}``). Every same-user process that predates neither the placement
  (``started_at``, less a clock slack) nor itself is judged by its parent chain:
    - an ancestor carrying the token, in the group, or adopted (a member recorded earlier, still
      alive by pid and create time): the epoch's;
    - an ancestor of another uid, this edge, the lifeline reaper, a zombie, or one created
      before the placement: not the epoch's;
    - an ancestor that carries no token, or whose environment cannot be read (Linux:
      ``/proc/<pid>/environ`` needs ptrace access, which a non-dumpable process denies: a
      contained autonomous child, ``systemd --user``, ``sshd: user@notty``): it may itself be a
      scrubbed descendant, so the walk continues above it;
    - the chain ends at init or leaves the census: for a process whose environment is readable
      and lacks the token, not the epoch's. This is the accepted blind spot: a token scrubbed
      and reparented before the census cannot be told from any unrelated same-user process
      started since (on a Mac, every app the operator opens). For a process whose environment
      cannot be read, unproven, which leaves the stop unconfirmed.
  A zombie holds nothing and counts as gone.
  """

  def __init__(
    self, token: str, started_at: float, group: int | None,
    adopted: Sequence[psutil.Process] = (),
  ) -> None:
    import psutil

    self._psutil = psutil
    self._token = token
    self._group = group
    # Members recorded earlier, matched by pid and create time: members while they live, whatever
    # their parent became.
    self._adopted = frozenset(adopted)
    self._own, self._uid, self._euid = os.getpid(), os.getuid(), os.geteuid()
    # psutil derives a start time from the boot time, which is only second-resolved.
    self._predates_before = started_at - EPOCH_CLOCK_SLACK_SECONDS
    self._presumed: set[psutil.Process] = set()
    # One census pass reads each process's state once.
    self._states: dict[int, _EpochState] = {}
    self._grouped: set[int] = set()

  def _defunct_or_gone(self, pid: int) -> bool:
    psutil = self._psutil
    try:
      return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.ZombieProcess:
      return False
    except psutil.NoSuchProcess:
      return True
    except psutil.Error:
      return False

  def state_of(self, process: psutil.Process) -> _EpochState:
    """What the census can say of one process.

    ``clear`` is gone, a zombie, this edge itself or its lifeline reaper: no part of the epoch.
    ``untokened`` is a same-user process whose readable environment lacks the token: not a
    holder by itself, but it may descend from one that scrubbed it, so ancestry decides.
    """
    state = self._states.get(process.pid)
    if state is None:
      state = self._states[process.pid] = self._read_state(process)
    return state

  def _read_state(self, process: psutil.Process) -> _EpochState:
    from .child_environment import PLACEMENT_EPOCH_TOKEN_ENV

    psutil = self._psutil
    try:
      if process.pid == self._own:
        return "clear"
      uids = process.uids()
      # The placement runs as this user; a process of another uid cannot descend from it.
      if uids.real != self._uid or uids.effective != self._euid:
        return "foreign"
      if process.status() == psutil.STATUS_ZOMBIE:
        return "clear"
      if process.pid in self._grouped or process in self._adopted:
        return "carries"
      if process.environ().get(PLACEMENT_EPOCH_TOKEN_ENV) != self._token:
        return "untokened"
      # The edge's own reaper (_EDGE_LIFELINE) lives in a session of its own and ends itself
      # within a poll of its leader's death; it writes no file and signals only the group
      # already proven empty, so it is not a run process.
      return "clear" if process.cmdline()[1:4] == ["-I", "-c", _EDGE_LIFELINE] else "carries"
    except psutil.NoSuchProcess:
      return "clear"
    except (psutil.ZombieProcess, psutil.AccessDenied, OSError, SystemError):
      # Believed gone only when a fresh read finds the pid defunct or absent. `SystemError` is
      # psutil's macOS `proc_environ` on a process that exits mid-read.
      return "clear" if self._defunct_or_gone(process.pid) else "unreadable"

  def _predates(self, process: psutil.Process) -> bool:
    try:
      return process.create_time() < self._predates_before
    except self._psutil.Error:
      return False

  def belongs(
    self, process: psutil.Process, census: dict[int, psutil.Process],
    start: Literal["untokened", "unreadable"],
  ) -> bool | None:
    """True: the epoch's by its ancestry. False: not. None: cannot be decided.

    The chains differ only where they end (init, out of the census, a loop): an untokened
    start is then not the epoch's, an unreadable start is unproven.
    """
    undecided = False if start == "untokened" else None
    if process in self._presumed:
      return True
    if self._predates(process):
      return False
    seen = {process.pid}
    current = process
    while True:
      try:
        parent_pid = current.ppid()
      except self._psutil.Error:
        return undecided
      parent = census.get(parent_pid)
      if parent_pid <= 1 or parent is None or parent_pid in seen:
        return undecided
      seen.add(parent_pid)
      state = self.state_of(parent)
      if state == "carries":
        return True
      if state in ("foreign", "clear"):
        return False
      if self._predates(parent):
        return False
      current = parent

  def scan(self) -> tuple[list[psutil.Process], list[int]]:
    """One census: the epoch's live processes, and the pids that cannot be decided."""
    psutil = self._psutil
    # A reused pid must get a fresh create-time identity in each census.
    psutil.process_iter.cache_clear()
    self._states.clear()
    census = {process.pid: process for process in psutil.process_iter()}
    if self._group is not None:
      self._grouped = set()
      for pid in census:
        try:
          if os.getpgid(pid) == self._group:
            self._grouped.add(pid)
        except OSError:
          continue
    holders: list[psutil.Process] = []
    unproven: list[int] = []
    for process in census.values():
      state = self.state_of(process)
      if state == "carries":
        holders.append(process)
      elif state in ("untokened", "unreadable"):
        found = self.belongs(process, census, state)
        if found:
          self._presumed.add(process)
          holders.append(process)
        elif found is None:
          unproven.append(process.pid)
    return holders, unproven


def _placement_epoch_token(placement_root: Path, storage_id: str, generation: int) -> str:
  """The token every process of one placement epoch carries in its environment.

  A pure function of the (resolved) placement root, the storage id and the generation, so a
  reloaded backend, or the launcher's census, recomputes it for a placement it did not start.
  """
  root = Path(placement_root).expanduser().resolve()
  return hashlib.sha256(f"{root}\0{storage_id}\0{generation}".encode()).hexdigest()


@dataclass(frozen=True)
class PlacementEpochMember:
  """One live process of a placement's epoch; names and ids only.

  ``decided`` is False for a process the census could not read: it may belong to the epoch
  and cannot be proven not to.
  """

  storage_id: str
  generation: int
  pid: int
  decided: bool


def live_placement_epoch_members(placement_root: str | os.PathLike[str]) -> tuple[PlacementEpochMember, ...]:
  """Every live process of every placement epoch the registry under ``placement_root`` records.

  The census a stop's confirmation uses (`_EpochCensus`: the epoch token, the process group of a
  proven leader excluded here, and descent from a member), run for each registered placement's
  current generation, stopped or not: a stopped placement with a member still alive is the
  survivor to report. Nothing is signalled or created: an absent registry has no members.
  """
  database = runtime_placement_db_path(placement_root)
  if not database.exists():
    return ()
  root = database.parent
  members: list[PlacementEpochMember] = []
  for placement in RuntimePlacementStore(database).list():
    token = _placement_epoch_token(root, placement.storage_id, placement.generation)
    holders, unproven = _EpochCensus(token, placement.started_at, None).scan()
    members.extend(
      PlacementEpochMember(placement.storage_id, placement.generation, holder.pid, True) for holder in holders
    )
    members.extend(
      PlacementEpochMember(placement.storage_id, placement.generation, pid, False) for pid in unproven
    )
  return tuple(members)


def stored_placement_bundle(
  placement: RuntimePlacement, *, announce: bool = True,
) -> UserRuntimeCredentials | None:
  """The bundle a stored placement carries, or None when it was written under another schema version.

  The one rule for a bundle of another version: the placement is unusable, never fatal. Its process
  (if any) is stopped by its row, not by its bundle, and the next start re-mints it at the next
  generation. Nothing reads such a bundle. Any other unreadable bundle still raises. `announce` logs
  the named line, once per re-mint; a caller that only asks whether the placement is usable passes
  False so the backend's start is the one place that logs.
  """
  try:
    bundle = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path})
  except UserRuntimeBundleSchemaError as exc:
    if announce:
      log.warning("bundle schema %s -> %s: re-minting storage %s", exc.found, exc.expected, placement.storage_id)
    return None
  assert bundle is not None
  return bundle


class RuntimePlacementAuthority:
  """Shared placement locks, edge-owned credential bundle minting and the reuse rule for a ready placement."""

  # Which backend this is; every bundle it mints names it.
  placement_kind: ClassVar[PlacementKind]

  def __init__(
    self, *, placement_root: str | os.PathLike[str], org_claim_key: str,
    clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
  ) -> None:
    self.placement_root = Path(placement_root).expanduser().resolve()
    self.placement_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    self.store = RuntimePlacementStore(
      runtime_placement_db_path(self.placement_root),
      placement_kind=getattr(self, "placement_kind", None),
    )
    self._org_claim_key = org_claim_key
    self._locks_guard = threading.Lock()
    self._locks: dict[str, threading.RLock] = {}
    self._clock = clock
    self._sleep = sleep
    # storage_id -> (generation, first unanswered probe at, unanswered probes since): a live runtime's
    # unanswered health, cleared by any answer (`_reuse_ready_placement`).
    self._unanswered: dict[str, tuple[int, float, int]] = {}

  def health(self, placement: RuntimePlacement) -> bool:
    """Whether the placement's runtime answered its health check now (each backend's own probe)."""
    raise NotImplementedError

  def _runtime_gone(self, placement: RuntimePlacement) -> bool:
    """Whether the placement's runtime is provably gone, from facts the backend holds with certainty.

    False means alive or unknown: silence alone is never proof (`_reuse_ready_placement`).
    """
    raise NotImplementedError

  def _reuse_ready_placement(self, existing: RuntimePlacement, serves: bool) -> bool:
    """The one reuse rule both backends' `start` apply to a ready placement: True reuses it.

    `serves` is the caller's check that the stored bundle serves this identity. A serving placement
    whose health answers is reused. False (replace it) when it does not serve, or its runtime is
    provably gone (`_runtime_gone`). Busy is not dead: a runtime that is not provably gone and does
    not answer is probed again every `RUNTIME_SIGN_IN_PROBE_INTERVAL_SECONDS` for up to
    `RUNTIME_SIGN_IN_WAIT_SECONDS` (reused at the first answer), and that whole wait is one unanswered
    check: `RuntimeBusy` (nothing stopped) until `RUNTIME_UNRESPONSIVE_PROBES` such checks, with no
    answer between them, span `RUNTIME_UNRESPONSIVE_WINDOW_SECONDS`.
    """
    storage_id = existing.storage_id
    healthy = self.health(existing) if serves else None
    gone = None if healthy or not serves else self._runtime_gone(existing)
    if gone is False:
      deadline = self._clock() + RUNTIME_SIGN_IN_WAIT_SECONDS
      while not healthy and not gone and self._clock() < deadline:
        self._sleep(RUNTIME_SIGN_IN_PROBE_INTERVAL_SECONDS)
        healthy = self.health(existing)
        gone = False if healthy else self._runtime_gone(existing)
    if healthy:
      self._unanswered.pop(storage_id, None)
      return True
    unanswered = self._note_unanswered(existing) if gone is False else None
    self._unanswered.pop(storage_id, None)
    # Names only: which reuse condition replaced a ready runtime, so a re-mint is never silent.
    log.warning(
      "re-minting ready placement storage_id=%s generation=%s: serves_identity=%s healthy=%s "
      "runtime_gone=%s unanswered_seconds=%s",
      storage_id, existing.generation, serves, healthy, gone,
      None if unanswered is None else round(unanswered),
    )
    return False

  def _note_unanswered(self, placement: RuntimePlacement) -> float:
    """Record one unanswered health probe of a runtime not provably gone; its unanswered seconds once replaceable.

    Raises `RuntimeBusy` until `RUNTIME_UNRESPONSIVE_PROBES` unanswered probes, with no answer between
    them (an answer clears the record), span `RUNTIME_UNRESPONSIVE_WINDOW_SECONDS`.
    """
    storage_id = placement.storage_id
    now = self._clock()
    generation, since, probes = self._unanswered.get(storage_id, (placement.generation, now, 0))
    if generation != placement.generation:
      since, probes = now, 0
    probes += 1
    self._unanswered[storage_id] = (placement.generation, since, probes)
    unanswered = now - since
    if probes >= RUNTIME_UNRESPONSIVE_PROBES and unanswered >= RUNTIME_UNRESPONSIVE_WINDOW_SECONDS:
      return unanswered
    log.warning(
      "ready placement storage_id=%s generation=%s is not provably gone but unanswered (%s probe(s) over "
      "%ss): refused busy, not stopped", storage_id, placement.generation, probes, round(unanswered),
    )
    raise RuntimeBusy(storage_id, placement.generation, unanswered)

  def _lock(self, storage_id: str) -> threading.RLock:
    _storage_id(storage_id)
    with self._locks_guard:
      return self._locks.setdefault(storage_id, threading.RLock())

  def _stored_bundle(
    self, existing: RuntimePlacement | None,
  ) -> tuple[UserRuntimeCredentials | None, bool]:
    """(the stored bundle, whether the row is unusable for carrying another schema version).

    The one rule both backends' `start` apply (`stored_placement_bundle`): such a row is stopped by
    its own pid and handle and re-minted at the next generation. A row with no bundle file reads as
    (None, False), as before: nothing is read from it.
    """
    if existing is None or not Path(existing.bundle_path).is_file():
      return None, False
    bundle = stored_placement_bundle(existing)
    return bundle, bundle is None

  def _mint_bundle(
    self, storage_id: str, identity: UserRuntimeIdentity, desk: DeskReplica, generation: int,
    *, took_over: TookOver | None = None, predecessor_released: bool | None = None,
    fence: bool = False, predecessor_stopped_generation: int | None = None,
  ) -> Path:
    if type(identity.risk_user_id) is not int or storage_id != str(identity.risk_user_id):
      raise ValueError("storage_id must match identity.risk_user_id")
    _storage_id(storage_id)
    user_root = self.placement_root / storage_id
    user_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    bundle_path = runtime_credential_files(user_root).bundle
    bundle = mint_user_runtime_credentials(
      org_claim_key=self._org_claim_key, identity=identity, storage_id=storage_id, desk=desk,
      generation=generation, took_over=took_over, predecessor_released=predecessor_released,
      fence=fence, predecessor_stopped_generation=predecessor_stopped_generation,
      placement=self.placement_kind, predecessor_instance=self.store.latest_instance_before(storage_id, generation),
    )
    write_user_runtime_credentials(bundle, bundle_path)
    return bundle_path

  def _bundle_serves(
    self, running: UserRuntimeCredentials | None, identity: UserRuntimeIdentity,
    placement: RuntimePlacement,
  ) -> bool:
    """Reuse only the current generation, the identity-bound claim key and a self-consistent approval key.

    `running` is the stored bundle itself. Its approval claim key must be the HMAC of its own sealed
    placement secret (nothing org-wide derives it), so a bundle whose key does not come from its own
    secret is re-minted; org-key rotation rotates the claim key only.
    """
    return (
      running is not None and running.user == identity
      and running.generation == placement.generation
      and running.claim_signing.key == derive_user_claim_key(
        self._org_claim_key, claim_user_id(identity), identity.email,
      )
      # Bytes on both sides: `compare_digest` over `str` raises on a non-ASCII stored key, and a corrupted
      # bundle must be re-minted, not crash the start.
      and hmac.compare_digest(
        running.approval_claim_signing.key.encode("utf-8"),
        placement_approval_claim_key(running.placement_secret).encode("ascii"),
      )
    )


_QUANT_CAPABILITY_ID = "investment.quant_worker"
_QUANT_CAPABILITY_BIND_ENV = "INVESTMENT_CAPABILITY_BIND_JSON"
_QUANT_WORKER_AWS_ENV_NAMES: tuple[str, ...] = (
  "AWS_PROFILE",
  "AWS_ACCESS_KEY_ID",
  "AWS_SECRET_ACCESS_KEY",
  "AWS_SESSION_TOKEN",
  "AWS_SHARED_CREDENTIALS_FILE",
  "AWS_CONFIG_FILE",
  "AWS_REGION",
  "AWS_DEFAULT_REGION",
)


def resolve_quant_capability_bind_json(environ: Mapping[str, str]) -> str | None:
  """Resolve canonical `INVESTMENT_CAPABILITY_BIND_JSON` for `investment.quant_worker`."""
  existing = str(environ.get(_QUANT_CAPABILITY_BIND_ENV) or "").strip()
  if existing:
    return existing
  try:
    from model_authority.binding import (
      AuthContext,
      CredentialHandle,
      resolve_capability_model,
    )
    from model_authority.current import (
      INITIAL_MODEL_REGISTRY,
      INITIAL_MODEL_SELECTION_POLICY,
    )
  except Exception:
    return None
  policy = INITIAL_MODEL_SELECTION_POLICY.capabilities.get(_QUANT_CAPABILITY_ID)
  if policy is None:
    return None
  providers = frozenset(
    INITIAL_MODEL_REGISTRY.require(model_key).provider
    for model_key in policy.allowed_model_keys
  )
  handles = {
    provider: CredentialHandle(
      handle_id=f"{_QUANT_CAPABILITY_ID}.{provider}-service",
      provider=provider,
      principal="service",
      tenant_id="investment-tools",
      actor_id=None,
    )
    for provider in providers
  }
  auth = AuthContext(
    run_mode="batch",
    actor_id="investment-tools-service",
    tenant_id="investment-tools",
    user_provider_handles={},
    service_provider_handles=handles,
    entitled_capabilities=frozenset({_QUANT_CAPABILITY_ID}),
    entitled_model_keys=policy.allowed_model_keys,
  )
  preset_name = str(environ.get("HANK_MODEL_PRESET") or "").strip()
  preset_role_map = (
    INITIAL_MODEL_SELECTION_POLICY.presets.get(preset_name)
    if preset_name
    else None
  )
  try:
    bind = resolve_capability_model(
      _QUANT_CAPABILITY_ID,
      registry=INITIAL_MODEL_REGISTRY,
      selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      auth=auth,
      role_map=preset_role_map,
      role_map_source="internal_policy" if preset_role_map is not None else None,
    )
  except Exception:
    return None
  return json.dumps(
    bind.to_json(),
    ensure_ascii=False,
    allow_nan=False,
    sort_keys=True,
    separators=(",", ":"),
  )


class LocalProcessRuntimeBackend(RuntimePlacementAuthority):
  """Local process placement, not an OS isolation boundary for arbitrary code."""

  placement_kind: ClassVar[PlacementKind] = "local"

  def __init__(
    self, *, placement_root: str | os.PathLike[str], org_claim_key: str,
    checkout: str | os.PathLike[str],
    app: str = "api.main:app", python: str | os.PathLike[str] = sys.executable,
    extra_env: Mapping[str, str] | None = None, litestream_bin: str | None = None,
    services_root: str | os.PathLike[str] | None = None,
    stop_grace: float = PLACEMENT_STOP_GRACE_SECONDS, clock: Callable[[], float] = time.monotonic,
  ) -> None:
    super().__init__(placement_root=placement_root, org_claim_key=org_claim_key, clock=clock)
    self._app = app
    self._python = str(python)
    self._extra_env = dict(extra_env or {})
    self._services_root = None if services_root is None else Path(services_root).expanduser().absolute()
    self._litestream_bin = litestream_bin
    # This implementation deliberately boots its caller's checkout's existing custody owner.
    self._checkout = Path(checkout).expanduser().resolve()
    self._scripts = self._checkout / "deploy" / "user-runtime"
    self._processes: dict[str, subprocess.Popen[bytes]] = {}
    # storage_id -> the write end of that placement's lifeline (_EDGE_LIFELINE).
    self._lifelines: dict[str, int] = {}
    self._worker_processes: dict[str, list[subprocess.Popen[bytes]]] = {}
    self._worker_lifelines: dict[str, list[int]] = {}
    self._stop_grace = stop_grace

  @property
  def services_root(self) -> Path | None:
    return self._services_root

  def __repr__(self) -> str:
    return "LocalProcessRuntimeBackend(credentials=<redacted>)"

  def _environment(self, user_data_dir: Path, storage_id: str) -> dict[str, str]:
    from .approval_remote import APPROVALS_EGRESS_URL_ENV

    environ = dict(self._extra_env)
    from .child_environment import ENVIRONMENT_SEALED_ENV, ROUTER_KEPT_ENV_NAMES

    stripped = {*APPROVAL_LOCAL_PATH_ENV_NAMES, *ROUTER_KEPT_ENV_NAMES}
    # The environment is complete as given: the child's start loads no source of its own (dotenv,
    # parameter store or any later one), so nothing refills a name stripped here.
    environ[ENVIRONMENT_SEALED_ENV] = "1"
    from hank_model_transport.providers.credential_pool import scope_admits_operator_seats

    if not scope_admits_operator_seats(storage_id, environ=self._extra_env):
      stripped.update(_personal_credential_env_names())
    for name in stripped:
      environ.pop(name, None)
    # Never inherit the host's org-wide audit HMAC secret into a person's placed
    # runtime; each placement receives a secret derived from its own bundle.
    environ.pop("GATEWAY_AUDIT_HMAC_SECRET", None)
    environ.pop("GATEWAY_AUDIT_HMAC_KEY_ID", None)
    # A dotenv the runtime is handed by path (RISK_MODULE_DOTENV for Risk's MCP servers, whose own
    # bootstrap does not know the seal) is loaded by another application's code: the runtime gets
    # a copy that never held a stripped name, whatever that code does with it.
    from .autonomous_child_server_dotenv import AUTONOMOUS_CHILD_SERVER_DOTENV_ENV

    for name in sorted(
      name for name in environ
      if name.endswith(_DOTENV_PATH_SUFFIX) and name != AUTONOMOUS_CHILD_SERVER_DOTENV_ENV
    ):
      if environ[name]:
        environ[name] = str(_dotenv_copy_without(
          Path(environ[name]), user_data_dir.parent / f"{name.lower()}.env", frozenset(stripped),
        ))
    environ["USER_DATA_DIR"] = str(user_data_dir)
    environ["MEMORY_STARTUP_USER_ID"] = storage_id
    approval_url = environ.get(APPROVALS_EGRESS_URL_ENV)
    if not approval_url:
      raise RuntimeStartupError("missing_approvals_egress_url", variable=APPROVALS_EGRESS_URL_ENV)
    try:
      parsed = urlsplit(approval_url)
      if (
        parsed.scheme not in ("http", "https") or not parsed.hostname
        or parsed.port == 0 or "?" in approval_url or "#" in approval_url
        or any(character.isspace() for character in approval_url)
      ):
        raise ValueError("invalid approval egress URL")
    except ValueError as exc:
      raise RuntimeStartupError("invalid_approvals_egress_url", variable=APPROVALS_EGRESS_URL_ENV) from exc
    environ[APPROVALS_EGRESS_URL_ENV] = approval_url
    environ["HANK_APPROVAL_TRANSPORT"] = "local"

    environ.update(runtime_state_environment(user_data_dir, storage_id))
    if self._services_root is not None:
      environ["COMMERCIAL_STATE_DIR"] = str(shared_commercial_state_dir(self._services_root, storage_id))
    elif configured_commercial := str(self._extra_env.get("COMMERCIAL_STATE_DIR") or "").strip():
      environ["COMMERCIAL_STATE_DIR"] = str(
        Path(configured_commercial).expanduser().absolute()
        / "placements" / parse_storage_identity(storage_id).storage_id
      )
    else:
      environ.pop("COMMERCIAL_STATE_DIR", None)
    return environ

  def _seed_org_credentials(
    self, user_data_dir: Path, environ: dict[str, str], storage_id: str,
  ) -> None:
    """Seed the placement's private org root from the edge's own stores.

    Sources are the edge's `USER_DATA_DIR` store, then the operator's
    `~/.agent_gateway`; an existing target is never overwritten and nothing
    lands under `users/<sid>/`. Anthropic copies only non-rotating entries.
    Kimi and xAI OAuth hold rotating grants, so they are pointed at in place
    unless the child's environment already names a store. Operator personal
    seats belong to deployment owners: for any other `storage_id` they are
    neither copied nor bound, and org/API-key stores still seed.
    """
    from hank_model_transport.providers.anthropic_oauth import seed_non_rotating_org_store
    from hank_model_transport.providers.credential_pool import (
      first_org_credential_source,
      scope_admits_operator_seats,
      seed_org_credential_stores,
      store_base_dir,
    )

    bases: list[Path] = []
    for base in (store_base_dir(self._extra_env), Path.home() / ".agent_gateway"):
      if base not in bases:
        bases.append(base)
    sources = tuple(bases)
    seed_org_credential_stores(
      sources, user_data_dir, user_scope=storage_id, environ=self._extra_env,
    )
    # Piece 8 (w-a04733): Anthropic seat tokens have one home under USER_DATA_DIR
    # (never falling back to ~/.agent_gateway/anthropic/oauth.json).
    seed_non_rotating_org_store(
      first_org_credential_source((store_base_dir(self._extra_env),), "anthropic", "oauth.json"),
      user_data_dir / "anthropic" / "oauth.json",
      user_scope=storage_id, environ=self._extra_env,
    )
    kimi_xai = (
      ("kimi_code", ("KIMI_CODE_AUTH_STORE_PATH", "KIMI_AUTH_STORE_PATH")),
      ("xai", ("XAI_AUTH_STORE_PATH",)),
    )
    if not scope_admits_operator_seats(storage_id, environ=self._extra_env):
      # An inherited path would still be a live binding of the operator's seat.
      for _, names in kimi_xai:
        for name in names:
          environ.pop(name, None)
      return
    for family, names in kimi_xai:
      if any(str(environ.get(name) or "").strip() for name in names):
        continue
      source = first_org_credential_source(sources, family, "oauth.json")
      if source is not None:
        environ[names[0]] = str(source)

  @staticmethod
  def _runtime_log_path(environ: Mapping[str, str]) -> Path:
    return Path(environ["GATEWAY_LOG_DIR"]).parent / "runtime.log"

  @staticmethod
  def _probe(url: str) -> RuntimeReadiness:
    failure: RuntimeReadiness | None = None
    for path in ("/api/health", "/health"):
      endpoint = url + path
      try:
        with urlopen(endpoint, timeout=RUNTIME_HEALTH_PROBE_TIMEOUT_SECONDS) as response:
          if response.status == 200:
            return RuntimeReadiness(True, "ready", endpoint, response.status)
          outcome = RuntimeReadiness(False, "http_status", endpoint, response.status)
      except HTTPError as exc:
        # Status and endpoint are safe diagnostics; the response body is private.
        outcome = RuntimeReadiness(False, "http_status", endpoint, exc.code)
      except (OSError, URLError, TimeoutError):
        outcome = RuntimeReadiness(False, "unreachable", endpoint)
      if failure is None or (failure.reason == "unreachable" and outcome.reason == "http_status"):
        failure = outcome
    assert failure is not None
    return failure

  def health(self, placement: RuntimePlacement) -> bool:
    _storage_id(placement.storage_id)
    process = self._processes.get(placement.storage_id)
    if process is not None and placement.handle == str(process.pid) and process.poll() is not None:
      return False
    return placement.state == "ready" and self._probe(placement.url).ready

  def transport(self, placement: RuntimePlacement, *, launch: bool = True) -> httpx.AsyncBaseTransport:
    # A local runtime never launches lazily (only `start` does), so `launch` has nothing to stop.
    return httpx.AsyncHTTPTransport()

  def close_self_admission(self, placements: Sequence[RuntimePlacement]) -> frozenset[str]:
    # A local runtime's environment is this edge's (`_environment`), so its
    # product leases the same host restart lock the deploy already holds.
    return frozenset(placement.storage_id for placement in placements)

  def open_self_admission(self) -> None:
    # The host lock's release reopens local runtimes; nothing is held here.
    return None

  def start(
    self, storage_id: str, identity: UserRuntimeIdentity, desk: DeskReplica,
  ) -> RuntimePlacement:
    with self._lock(storage_id):
      if type(identity.risk_user_id) is not int or storage_id != str(identity.risk_user_id):
        raise ValueError("storage_id must match identity.risk_user_id")
      existing = self.store.get(storage_id)
      # A bundle of another schema version is an unusable placement: stopped below by its row and
      # re-minted at the next generation (running is None, `stale_bundle` set).
      running, stale_bundle = self._stored_bundle(existing)
      if existing and existing.state == "ready" and running is not None:
        # The caller's current authenticated identity and the current org key
        # are the authority: a rotated key, a revoked role, a changed email or
        # a rotated org signing key re-mints the runtime.
        serves = self._bundle_serves(running, identity, existing) and running.desk == desk
        if self._reuse_ready_placement(existing, serves):
          return existing
      if existing:
        self.stop(existing, require_durable=True)
      user_root = self.placement_root / storage_id
      user_root.mkdir(parents=True, exist_ok=True, mode=0o700)
      user_data_dir = user_root / "user-data"
      user_desk_root(user_data_dir, storage_id).mkdir(parents=True, exist_ok=True, mode=0o700)
      environ = self._environment(user_data_dir, storage_id)
      self._seed_org_credentials(user_data_dir, environ, storage_id)
      if desk.aws_access_key_id is not None:
        # The user's own session credentials for its desk prefix (ruling 2);
        # restore and the replicator read them.
        environ["AWS_ACCESS_KEY_ID"] = desk.aws_access_key_id
        environ["AWS_SECRET_ACCESS_KEY"] = desk.aws_secret_access_key or ""
        if desk.aws_session_token is not None:
          environ["AWS_SESSION_TOKEN"] = desk.aws_session_token
      desk_command = [
        self._python, str(self._scripts / "desk_sync.py"),
        "restore", "--storage-id", storage_id, "--user-data-dir", str(user_data_dir),
        "--replica", desk.url, "--lease-seconds", str(DESK_LEASE_SECONDS),
      ]
      # A stop proves only its generation (group empty, no live process carrying its epoch
      # token); the durable row is consumed once, here, before the restore. A failed restore
      # loses it, so the retried start hands None: deliberate and safe (no claim without proof).
      takeover_epoch = self.store.take_confirmed_stop(storage_id)
      takeover_passed = False
      if existing is not None and takeover_epoch == existing.generation:
        # A bundle of another schema cannot name its desk. The confirmed stop is this backend's own
        # record for this storage id, and the restore refuses an epoch the replica does not hold.
        if stale_bundle or (running is not None and running.desk.url == desk.url):
          desk_command.extend(("--takeover-epoch", str(takeover_epoch)))
          takeover_passed = True
      if self._litestream_bin is not None:
        desk_command.extend(("--litestream", self._litestream_bin))
      restored = self._run_restore(desk_command, environ)
      if restored.returncode == LEASE_REFUSED_EXIT:
        refused = RestoreResult.validate_json(restored.stdout)
        assert isinstance(refused, RestoreRefused)
        raise DeskLeaseRefused(restored.stderr, record=refused.refused)
      # Any other failure is the restore's own error, raised with its output, never a parse error.
      restored.check_returncode()
      won = RestoreResult.validate_json(restored.stdout)
      assert isinstance(won, RestoreEpoch)
      generation = won.epoch
      # A carried replica is at the schema of the revision that wrote it; the gateway never
      # migrates a research store, so it is migrated here, by the one owner, before the runtime starts.
      self._migrate_research_schema(storage_id, user_data_dir, environ)
      # The local backend hands no fence: an expired takeover on a shared disk fences nothing.
      bundle_path = self._mint_bundle(
        storage_id, identity, desk, generation,
        took_over=won.took_over, predecessor_released=won.predecessor_released,
        predecessor_stopped_generation=(
          takeover_epoch
          if takeover_passed and won.took_over == "termination_proven" else None
        ),
      )
      environ[USER_RUNTIME_CREDENTIALS_FILE_ENV] = str(bundle_path)
      minted_bundle = load_user_runtime_credentials(
        {USER_RUNTIME_CREDENTIALS_FILE_ENV: str(bundle_path)},
      )
      if minted_bundle is None:
        raise RuntimeError(f"minted user runtime bundle could not be loaded: {bundle_path}")
      environ["GATEWAY_AUDIT_HMAC_SECRET"] = derive_placement_audit_hmac_secret(
        minted_bundle.placement_secret, storage_id=storage_id,
      )
      environ["GATEWAY_AUDIT_HMAC_KEY_ID"] = placement_audit_hmac_key_id(storage_id, generation)
      previous_port = int(existing.url.rsplit(":", 1)[1]) if existing else None
      while True:
        with socket.socket() as listener:
          listener.bind(("127.0.0.1", 0))
          port = listener.getsockname()[1]
        if port != previous_port:
          break
      timestamp = _now()
      placement = RuntimePlacement(
        storage_id=storage_id, url=f"http://127.0.0.1:{port}", state="starting",
        backend=LOCAL_PLACEMENT_ROW_BACKEND, handle=None, bundle_path=str(bundle_path),
        generation=generation,
        started_at=timestamp, updated_at=timestamp,
      )
      self.store.upsert(placement)
      # The placement's own origin: everything in this runtime that asks "where is
      # my gateway" (gateway_address) reaches this placement, never the edge's
      # inherited value. Imported here, as the seed's provider imports are, so the
      # sparse launch fixture needs no extra module.
      from .gateway_address import GATEWAY_BASE_URL_ENV
      from .child_environment import PLACEMENT_EPOCH_TOKEN_ENV

      environ[GATEWAY_BASE_URL_ENV] = placement.url
      # Inherited by every descendant, a run's sentinel (its own session) included; the
      # confirmed stop requires that no live process still carries it.
      environ[PLACEMENT_EPOCH_TOKEN_ENV] = self._epoch_token(storage_id, generation)
      runtime_log = self._runtime_log_path(environ)
      try:
        boot_command = [
          self._python, str(self._scripts / "user_runtime_boot.py"),
          "--bundle", str(bundle_path), "--port", str(port), "--host", "127.0.0.1",
          "--app", self._app,
        ]
        # desk_sync owns the writer lease even without Litestream: a runtime
        # must never run outside the replica's epoch supervisor.
        boot_command = [
          self._python, str(self._scripts / "desk_sync.py"),
          "replicate", "--storage-id", storage_id, "--user-data-dir", str(user_data_dir),
          "--replica", desk.url, "--epoch", str(generation),
          "--lease-seconds", str(DESK_LEASE_SECONDS),
          *(
            ["--litestream", self._litestream_bin]
            if self._litestream_bin is not None else []
          ),
          *(
            ["--durability-socket", str(desk_durability_socket_path(user_root))]
            if self._litestream_bin is not None else []
          ),
          "--exec", *boot_command,
        ]
        process = self._spawn(storage_id, boot_command, environ)
        self._processes[storage_id] = process
        birth = pid_birth_token(process.pid) or None
        placement = replace(placement, handle=str(process.pid), handle_birth=birth, updated_at=_now())
        self.store.upsert(placement)
        deadline = time.monotonic() + LOCAL_RUNTIME_READY_TIMEOUT_SECONDS
        readiness: RuntimeReadiness | None = None
        while time.monotonic() < deadline:
          exit_code = process.poll()
          if exit_code is not None:
            raise RuntimeStartupError(
              "process_exited", runtime_log=runtime_log, readiness=readiness, exit_code=exit_code,
            )
          readiness = self._probe(placement.url)
          if readiness.ready:
            self._start_investment_workers(storage_id, environ)
            return self.store.upsert(replace(placement, state="ready", updated_at=_now()))
          time.sleep(0.1)
        raise RuntimeStartupError(
          "readiness_timeout", runtime_log=runtime_log,
          timeout_seconds=LOCAL_RUNTIME_READY_TIMEOUT_SECONDS, readiness=readiness,
        )
      except BaseException:
        self.stop(placement)
        self.store.upsert(
          replace(placement, state="stopped", handle=None, handle_birth=None, updated_at=_now()),
        )
        raise

  def _migrate_research_schema(self, storage_id: str, user_data_dir: Path, environ: Mapping[str, str]) -> None:
    """Run the research-store migration owner (`scripts/touch_research_schema.py`) on the restored desk.

    The same script the host's deploy runs before it seeds a desk, so a carried desk and a seeded
    one meet the same function. Its output (store paths and versions) goes to the runtime's private
    log; a failure fails the placement with the script's exit code.
    """
    desk = user_desk_root(user_data_dir, storage_id)
    if not (desk / "research.db").exists() and not (desk / "workspace").is_dir():
      return  # a fresh desk: nothing carried, the runtime creates its stores at the current schema
    script = self._checkout / "scripts" / "touch_research_schema.py"
    migrated = subprocess.run(
      [self._python, str(script), "--data-dir", str(user_data_dir)],
      cwd=self._checkout, env=environ, capture_output=True, text=True,
    )
    runtime_log = self._runtime_log_path(environ)
    runtime_log.parent.mkdir(parents=True, exist_ok=True)
    with runtime_log.open("a", encoding="utf-8") as stream:
      stream.write(migrated.stdout + migrated.stderr)
    if migrated.returncode != 0:
      raise RuntimeStartupError(
        "research_schema_migration_failed", runtime_log=runtime_log, exit_code=migrated.returncode,
      )

  def _run_restore(
    self, command: list[str], environ: Mapping[str, str],
  ) -> subprocess.CompletedProcess[str]:
    # desk_sync restore: wins (or is refused) the desk's writer lease, then restores.
    return subprocess.run(command, cwd=self._checkout, env=environ, capture_output=True, text=True)

  def _spawn(
    self, storage_id: str, command: list[str], environ: Mapping[str, str],
  ) -> subprocess.Popen[bytes]:
    # User apps may print credentials: their output goes to the runtime's own
    # log beside its desk, never into the edge's logs.
    log_path = self._runtime_log_path(environ)
    lifeline_read, lifeline_write = os.pipe()
    try:
      descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
      try:
        process = subprocess.Popen(
          [self._python, "-I", "-c", _EDGE_LIFELINE, str(self._stop_grace), *command],
          cwd=self._checkout, env=environ, start_new_session=True,
          stdin=lifeline_read, stdout=descriptor, stderr=subprocess.STDOUT,
        )
      finally:
        os.close(descriptor)
    except BaseException:
      os.close(lifeline_write)
      raise
    finally:
      os.close(lifeline_read)
    self._lifelines[storage_id] = lifeline_write
    return process

  def _start_investment_workers(
    self, storage_id: str, environ: Mapping[str, str],
  ) -> None:
    """Start per-placement deterministic and quant_research workers for this desk.

    Each placed runtime isolates `INVESTMENT_TOOLS_STATE_DIR` under its own desk
    (`<desk>/investment-tools`), so its workers must run against that same desk
    state and share the placement's epoch token for automatic stop/reap.
    """
    child_script = self._checkout / "scripts" / "local_gateway_python_child.py"
    if (
      not child_script.is_file()
      or not environ.get("LOCAL_GATEWAY_RUNTIME_ROOT")
      or not environ.get("LOCAL_GATEWAY_RUNTIME_VERSION_ROOT")
      or not environ.get("INVESTMENT_TOOLS_STATE_DIR")
    ):
      return
    worker_env = dict(environ)
    worker_env.pop("LOCAL_GATEWAY_RUNTIME_VALIDATION_MODE", None)
    worker_env.setdefault("LOCAL_GATEWAY_PYTHON", self._python)
    log_path = self._runtime_log_path(environ)
    procs: list[subprocess.Popen[bytes]] = []
    lifelines: list[int] = []
    quant_bind_json = resolve_quant_capability_bind_json(worker_env)
    try:
      for target in ("investment-capability-worker", "investment-capability-worker-quant"):
        target_env = dict(worker_env)
        if target == "investment-capability-worker-quant":
          if quant_bind_json:
            target_env[_QUANT_CAPABILITY_BIND_ENV] = quant_bind_json
          for name in _QUANT_WORKER_AWS_ENV_NAMES:
            val = os.environ.get(name)
            if val and name not in target_env:
              target_env[name] = val
        else:
          target_env.pop(_QUANT_CAPABILITY_BIND_ENV, None)
        lifeline_read, lifeline_write = os.pipe()
        try:
          descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
          try:
            proc = subprocess.Popen(
              [
                self._python, "-I", "-c", _EDGE_LIFELINE, str(self._stop_grace),
                self._python, "-B", "-I", "-S", str(child_script), target,
              ],
              cwd=self._checkout, env=target_env, start_new_session=True,
              stdin=lifeline_read, stdout=descriptor, stderr=subprocess.STDOUT,
            )
          finally:
            os.close(descriptor)
        except BaseException:
          os.close(lifeline_write)
          raise
        finally:
          os.close(lifeline_read)
        procs.append(proc)
        lifelines.append(lifeline_write)
    except BaseException:
      for proc in procs:
        self._terminate(proc.pid, proc)
      for fd in lifelines:
        os.close(fd)
      raise
    self._worker_processes[storage_id] = procs
    self._worker_lifelines[storage_id] = lifelines

  def _stop_investment_workers(self, storage_id: str) -> None:
    procs = self._worker_processes.pop(storage_id, ())
    lifelines = self._worker_lifelines.pop(storage_id, ())
    for proc in procs:
      self._terminate(proc.pid, proc)
    for fd in lifelines:
      try:
        os.close(fd)
      except OSError:
        pass

  def _terminate(
    self, pid: int, process: subprocess.Popen[bytes] | None = None, *,
    expected_birth: str | None = None,
  ) -> bool:
    if process is None or process.poll() is None:
      if expected_birth is not None:
        current_birth = pid_birth_token(pid)
        if current_birth and current_birth != expected_birth:
          return False
        if not current_birth:
          # An unavailable birth token cannot authorize a signal. Wait only for
          # the recorded group to disappear, including descendants still draining.
          return self._wait_for_group_exit(pid, process)
      try:
        os.killpg(pid, signal.SIGTERM)
      except ProcessLookupError:
        if process is not None:
          process.wait()
        return True
      except PermissionError:
        return False
      if process is not None:
        try:
          process.wait(timeout=self._stop_grace)
        except subprocess.TimeoutExpired:
          pass
      else:
        # Reap a persisted leader if it is still our child. Its exit is not
        # enough to release the desk: a gateway member can outlive the leader.
        deadline = time.monotonic() + self._stop_grace
        while time.monotonic() < deadline:
          try:
            waited, _ = os.waitpid(pid, os.WNOHANG)
            if waited == pid:
              break
          except ChildProcessError:
            pass
          try:
            os.kill(pid, 0)
          except ProcessLookupError:
            break
          time.sleep(0.05)
    # Even a reaped or gracefully exited leader may leave a live gateway or
    # lifeline watcher. Only an empty process group proves writer termination.
    try:
      os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
      return True
    except PermissionError:
      # macOS may deny a signal for a group whose leader has exited. Only the
      # group lookup below, never leader disappearance, can confirm the stop.
      pass
    return self._wait_for_group_exit(pid, process)

  def _wait_for_group_exit(
    self, pid: int, process: subprocess.Popen[bytes] | None = None,
  ) -> bool:
    deadline = time.monotonic() + 5
    while True:
      if process is not None:
        process.poll()
      else:
        try:
          os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
          pass
      try:
        os.killpg(pid, 0)
      except ProcessLookupError:
        return True
      except PermissionError:
        # macOS answers EPERM for a group whose remaining members are zombies
        # awaiting reap. EPERM proves nothing either way; only ESRCH proves the
        # group empty, so keep polling within the same bound.
        pass
      if time.monotonic() >= deadline:
        return False
      time.sleep(0.05)

  def _runtime_alive(self, placement: RuntimePlacement) -> bool:
    process = self._processes.get(placement.storage_id)
    if process is not None and placement.handle == str(process.pid):
      return process.poll() is None
    handle, birth = placement.handle, placement.handle_birth
    return bool(
      handle and handle.isascii() and handle.isdigit() and birth and pid_birth_token(int(handle)) == birth
    )

  def _runtime_gone(self, placement: RuntimePlacement) -> bool:
    """Provably gone: its own child has exited, or the row's pid no longer carries its recorded birth."""
    return not self._runtime_alive(placement)

  def _await_desk_durable(self, placement: RuntimePlacement) -> None:
    """The whole-desk barrier before a replacement or idle stop; `DeskNotDurable` defers the stop.

    Only a live runtime serving a replica can be asked: with no Litestream there is no channel,
    and a runtime that already exited has nothing left to flush (its supervisor's final pass ran
    or died with it), so neither defers a stop.
    """
    if self._litestream_bin is None or not self._runtime_alive(placement):
      return
    root = self.placement_root / placement.storage_id
    durable = flush_desk_durable(
      desk_durability_socket_path(root),
      desk_bytes=desk_replicated_bytes(root / "user-data", placement.storage_id),
    )
    log.info(
      "Desk durable before stop storage_id=%s generation=%s epoch=%s",
      placement.storage_id, placement.generation, durable.epoch,
    )

  def _epoch_token(self, storage_id: str, generation: int) -> str:
    """The token every process of one placement epoch carries in its environment.

    A pure function of this backend's root, the storage id and the generation, so a
    reloaded backend recomputes it for a placement it did not start.
    """
    return _placement_epoch_token(self.placement_root, storage_id, generation)

  @staticmethod
  def _await_stopped(signalled: Sequence[psutil.Process]) -> list[int]:
    """Pids of ``signalled`` still not stopped, gone or a zombie once the confirm bound ends."""
    import psutil

    deadline = time.monotonic() + EPOCH_FREEZE_CONFIRM_SECONDS
    pending = list(signalled)
    while True:
      still: list[psutil.Process] = []
      for member in pending:
        try:
          if member.status() not in (psutil.STATUS_STOPPED, psutil.STATUS_ZOMBIE):
            still.append(member)
        except psutil.NoSuchProcess:
          # Gone, or a zombie (`ZombieProcess` is a `NoSuchProcess`): nothing left to stop.
          continue
        except psutil.AccessDenied:
          still.append(member)
      pending = still
      if not pending or time.monotonic() >= deadline:
        return [member.pid for member in pending]
      time.sleep(0.005)

  def _snapshot_epoch(
    self, token: str, started_at: float, group: int | None,
  ) -> list[psutil.Process]:
    """The epoch's members, recorded while its ancestry is intact; the epoch is left running.

    Members are the processes of ``group`` (the placement leader's process group, passed only
    when its identity is proven), every process carrying ``token``, and every untokened or
    unreadable descendant of either (`_EpochCensus.belongs`). They are SIGSTOPped and the census
    repeated until a pass finds no member it has not stopped, so no member forks while the set
    is taken and none dies and reparents a child to init: a descendant that called ``setsid``
    under a curated ``env={...}`` is found through its still-living parent. Then every member
    is resumed, so the gateway shuts down gracefully as an unfrozen one would. A member is a
    `psutil.Process`, which compares and signals by pid and create time: a reused pid never
    matches it. A member that refuses SIGSTOP is left to the final sweep, which records it
    unproven. SIGSTOP lands asynchronously, so each freeze waits (``EPOCH_FREEZE_CONFIRM_SECONDS``)
    for its members to be stopped, gone or zombies before the census repeats; a member still
    running at the bound raises `EpochFreezeRefused`, after the ``finally`` has resumed every
    member that was stopped.
    """
    import psutil

    census = _EpochCensus(token, started_at, group)
    deadline = time.monotonic() + EPOCH_PROCESS_SWEEP_SECONDS
    members: list[psutil.Process] = []
    stopped: list[psutil.Process] = []
    attempted: set[psutil.Process] = set()
    refused: list[int] = []
    settled = False
    try:
      while time.monotonic() < deadline:
        holders, _ = census.scan()
        fresh = [holder for holder in holders if holder not in attempted]
        if not fresh:
          settled = True
          break
        landed: list[psutil.Process] = []
        for holder in fresh:
          attempted.add(holder)
          members.append(holder)
          try:
            holder.suspend()
          except psutil.NoSuchProcess:
            continue
          except psutil.AccessDenied:
            refused.append(holder.pid)
            continue
          stopped.append(holder)
          landed.append(holder)
        # A member still executing could fork while the census runs: wait for the stop to land.
        running = self._await_stopped(landed)
        if running:
          raise EpochFreezeRefused(running)
    finally:
      # Whatever interrupted the freeze (a census error included), no member is left stopped.
      for member in stopped:
        try:
          member.resume()
        except psutil.NoSuchProcess:
          pass
        except psutil.AccessDenied:
          # A member that took SIGSTOP and cannot be resumed would stall the stop's SIGTERM.
          refused.append(member.pid)
    if refused or not settled:
      # The outcome is unchanged: the final sweep decides, marking a refusing holder unproven.
      log.warning(
        "placement epoch snapshot incomplete: members %s, refused SIGSTOP or SIGCONT %s, deadline reached %s",
        [member.pid for member in members], refused, not settled,
      )
    return members

  def _kill_epoch_processes(
    self, token: str, started_at: float, snapshot: Sequence[psutil.Process] = (),
  ) -> bool:
    """True once no live process of this user belongs to the epoch; freeze, then SIGKILL, those found.

    Membership is `_EpochCensus`'s (see there for the ancestry rules and the accepted blind
    spot), plus every member of ``snapshot`` still alive (same pid and create time): the epoch
    as `_snapshot_epoch` recorded it before the gateway's graceful drain, whose members the
    drain may have reparented to init. Holders are first SIGSTOPped and the census repeated
    until a pass adds none, so no holder forks a scrubbed child that is reparented before the
    kill; only then are all SIGKILLed. A holder that refuses SIGSTOP or SIGKILL is unproven.
    A holder whose SIGSTOP does not land within ``EPOCH_FREEZE_CONFIRM_SECONDS`` is still killed,
    but the sweep then returns False. The kill is re-checked within a bound. A zombie holds
    nothing and counts as gone.

    The residual is the accepted one: a child forked during the gateway's graceful drain (its
    whole SIGTERM grace, with the epoch running) escapes only if it scrubbed the token, is outside
    the group (a sentinel's child already is; no setsid is needed) and was reparented before this
    census.
    """
    import psutil

    census = _EpochCensus(token, started_at, None, snapshot)
    deadline = time.monotonic() + EPOCH_PROCESS_SWEEP_SECONDS
    # Holders already sent SIGSTOP (or refused it) since the last kill.
    frozen: set[psutil.Process] = set()
    # A holder whose SIGSTOP never landed within the bound: it may have forked unseen, so the
    # sweep still kills what it finds, but the stop is not confirmed.
    unlanded: list[int] = []
    while True:
      holders, unproven = census.scan()
      if not holders and not unproven:
        if unlanded:
          log.warning("placement epoch sweep cannot confirm: SIGSTOP did not land on %s", unlanded)
        return not unlanded
      fresh = [holder for holder in holders if holder not in frozen]
      if fresh and time.monotonic() < deadline:
        landed: list[psutil.Process] = []
        for holder in fresh:
          frozen.add(holder)
          try:
            holder.suspend()
          except psutil.NoSuchProcess:
            pass
          except psutil.AccessDenied:
            unproven.append(holder.pid)
          else:
            landed.append(holder)
        # The next pass must see these frozen, or a holder forking meanwhile escapes the kill.
        unlanded += self._await_stopped(landed)
        continue
      frozen.clear()
      for holder in holders:
        try:
          holder.kill()
        except psutil.NoSuchProcess:
          pass
        except psutil.AccessDenied:
          unproven.append(holder.pid)
      if time.monotonic() >= deadline:
        log.warning(
          "placement epoch processes still live after the stop: of the epoch %s, undecided %s",
          [holder.pid for holder in holders], unproven,
        )
        return False
      time.sleep(0.05)

  def stop(self, placement: RuntimePlacement, *, require_durable: bool = False) -> RuntimePlacement:
    storage_id = placement.storage_id
    with self._lock(storage_id):
      stored = self.store.get(storage_id)
      if stored and (stored.generation != placement.generation or stored.handle != placement.handle):
        # A stale caller does not own the replacement's process or routing row.
        return replace(placement, state="stopped", handle=None, handle_birth=None, updated_at=_now())
      if require_durable:
        self._await_desk_durable(placement)
      process = self._processes.pop(storage_id, None)
      lifeline = self._lifelines.pop(storage_id, None)
      token = self._epoch_token(storage_id, placement.generation)
      snapshot: list[psutil.Process] = []
      freeze_refused = False
      group_gone = False
      if process is not None:
        self.store.clear_confirmed_stops(storage_id)
        # Record the epoch before anything is terminated: a descendant that left the group
        # (setsid) with a scrubbed environment is found only through a parent still alive, and
        # the graceful drain below reparents it. The epoch runs again for that drain.
        try:
          snapshot += self._snapshot_epoch(
            token, placement.started_at, process.pid if process.poll() is None else None,
          )
        except EpochFreezeRefused as refusal:
          # The group is still stopped below; only the confirmation is refused.
          log.warning("placement stop cannot be confirmed: %s", refusal)
          freeze_refused = True
        group_gone = self._terminate(process.pid, process) and placement.handle == str(process.pid)
      if process is None or placement.handle != str(process.pid):
        # A reloaded backend holds only a persisted pid; the OS may have reused
        # it, so the group is signalled only while the pid is still the
        # process whose birth token was recorded at spawn.
        target = stored if stored is not None else placement
        expected_birth = target.handle_birth
        if (
          target.state in ("ready", "starting") and target.handle
          and target.handle.isascii() and target.handle.isdigit()
          and expected_birth
        ):
          pid = int(target.handle)
          self.store.clear_confirmed_stops(storage_id)
          # Nothing is signalled unless the pid is still the process recorded at spawn
          # (`_terminate` makes the same check): else it is a stranger's, and so may be
          # the processes that carry the token.
          if pid_birth_token(pid) == expected_birth:
            try:
              snapshot += self._snapshot_epoch(token, placement.started_at, pid)
            except EpochFreezeRefused as refusal:
              log.warning("placement stop cannot be confirmed: %s", refusal)
              freeze_refused = True
          group_gone = self._terminate(pid, expected_birth=expected_birth)
      self._stop_investment_workers(storage_id)
      if lifeline is not None:
        os.close(lifeline)
      confirmed = False
      if group_gone:
        # The group proof does not reach a process in another session: the sweep ends the rest
        # of the epoch, and an unconfirmed sweep (or a refused freeze) leaves the stop
        # unconfirmed, so no takeover follows.
        confirmed = self._kill_epoch_processes(token, placement.started_at, snapshot) and not freeze_refused
      if confirmed:
        self.store.record_confirmed_stop(storage_id, placement.generation)
      return self.store.upsert(
        replace(placement, state="stopped", handle=None, handle_birth=None, updated_at=_now()),
      )

  def shutdown(self) -> None:
    """Stop retained local handles after the edge has drained its requests.

    Each stop asks the runtime's whole desk to be durable first (`require_durable`), so the
    desk's final sync is the confirmed one. A desk that is not durable does not leave its runtime
    or its siblings running: that placement is stopped without the barrier (its supervisor's
    final pass then decides whether the writer is released), the rest are stopped, and the
    first refusal is raised after every placement has stopped.
    """
    refused: DeskNotDurable | None = None
    for placement in self.store.list():
      if placement.handle is None:
        continue
      try:
        self.stop(placement, require_durable=True)
      except DeskNotDurable as exc:
        refused = refused or exc
        self.stop(placement)
    if refused is not None:
      raise refused

  def replace(self, placement: RuntimePlacement) -> RuntimePlacement:
    storage_id = placement.storage_id
    with self._lock(storage_id):
      stored = self.store.get(storage_id)
      if stored is None:
        raise KeyError(storage_id)
      placement = stored
      bundle = load_user_runtime_credentials({
        USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path,
      })
      assert bundle is not None
      if bundle.storage_id != storage_id or storage_id != str(bundle.user.risk_user_id):
        raise ValueError("placement bundle must match its storage identity")
      # Load before stopping; failed bundle reads must leave the original runtime intact.
      self.stop(placement, require_durable=True)
      self.store.mark(storage_id, "replaced")
      return self.start(storage_id, bundle.user, bundle.desk)

  def migrate_approvals(
    self, storage_id: str, *, destination: Path,
    begin_migration: Callable[[str], None],
    note_placement_stopped: Callable[[str, int], None],
    complete_migration: Callable[[str], None],
  ) -> ApprovalLedgerMigration:
    """Move one explicitly selected legacy ledger to the edge and restart its runtime.

    The caller supplies the edge service's canonical destination and migration
    callbacks. This is never called by start, and never selects storage ids.
    A relocation failure leaves the edge fenced and the generation stopped.
    """
    from .approval_store import SQLiteApprovalStore

    with self._lock(storage_id):
      placement = self.store.get(storage_id)
      if placement is None:
        raise KeyError(storage_id)
      bundle = load_user_runtime_credentials({
        USER_RUNTIME_CREDENTIALS_FILE_ENV: placement.bundle_path,
      })
      assert bundle is not None
      source = self.placement_root / storage_id / "user-data" / "gateway" / "approvals.sqlite3"
      # Opening first prevents the store owner from creating an absent legacy DB.
      with source.open("rb"):
        pass
      begin_migration(storage_id)
      self.stop(placement)
      note_placement_stopped(storage_id, placement.generation)
      store = SQLiteApprovalStore(source)
      pending_count = store.pending_approval_count()
      log.info(
        "Approval ledger migration storage_id=%s generation=%s pending_count=%s",
        storage_id, placement.generation, pending_count,
      )
      store.checkpoint_for_migration()
      destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
      # Exclusive creation preserves an existing edge ledger. Copying before
      # unlink supports distinct filesystems and retains every SQLite table/id.
      with source.open("rb") as old:
        relocated = destination.open("xb")
        try:
          with relocated:
            os.fchmod(relocated.fileno(), 0o600)
            shutil.copyfileobj(old, relocated)
            relocated.flush()
            os.fsync(relocated.fileno())
          # Persist new parent directories as well as the database's entry.
          for directory in (destination.parent, *destination.parent.parents):
            _fsync_directory(directory)
        except BaseException:
          # Only this attempt's exclusively created, incomplete destination.
          destination.unlink()
          raise
      source.unlink()
      _fsync_directory(source.parent)
      complete_migration(storage_id)
      replacement = self.start(storage_id, bundle.user, bundle.desk)
      return ApprovalLedgerMigration(source, destination, pending_count, replacement)
