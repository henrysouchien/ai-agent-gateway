from __future__ import annotations

import asyncio
import fcntl
import functools
import inspect
import json
import logging
import os
import threading
from collections import ChainMap
from datetime import datetime, timezone
from pathlib import Path
import signal
import sys
import time
import subprocess
from collections.abc import Collection, Iterable
from typing import Any, ContextManager, Literal, Mapping, TYPE_CHECKING

from agent_workflow_contracts.ids import JobId
from .admission import ParentContext
from .call_row_lane import loads_for_replay
from .autonomous_run_store import (
  AlreadyLaunched,
  Applied,
  AutonomousRunStore,
  LaunchCause,
  LegacyLaunches,
  Lost,
  Reserved,
  StoredLaunch,
)
from .session_capabilities import normalize_session_capabilities
from .autonomous_child_server_dotenv import (
  AUTONOMOUS_CHILD_SERVER_DOTENV_ENV,
  server_dotenv_payload,
)
from .admission import default_root_provenance
from .autonomous_capability_handoff import (
  AutonomousCapabilityBindingRequest,
  ResumedToolState,
  resolve_autonomous_capability_binding,
)
from .launch_nonce_store import (
  launch_nonce_store_path,
  prepare_launch_nonce_store,
)
from .autonomous_control_files import (
  fsync_owned_file_directory,
  secure_create_owned_file,
  unlink_created_owned_file,
)
from .autonomous_approval_channel import (
  AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV,
  AutonomousApprovalChannelAuthority,
  AutonomousApprovalChannelChild,
  create_autonomous_approval_channel,
)
from .autonomous_credential_handoff import (
  AUTONOMOUS_CREDENTIAL_HANDOFF_ENV,
  AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN,
  encode_autonomous_credential_handoff,
)
from .autonomous_launch_envelope import (
  AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
  AUTONOMOUS_RUNTIME_SESSION_PURPOSE,
  AutonomousControlAuthority,
  AutonomousDispatchScope,
  AutonomousLaunchWorkload,
  AutonomousSessionAuthority,
  OrdinaryAutonomousSessionAuthority,
)
from .autonomous_claim_broker import (
  AUTONOMOUS_CLAIM_BROKER_FD_ENV,
  AutonomousClaimBroker,
)
from .autonomous_event_channel import (
  AUTONOMOUS_EVENT_CHANNEL_FD_ENV,
  AutonomousEventChannelChild,
  create_autonomous_event_channel,
)
from .agent_session_log_layout import (
  AutonomousSessionLogAuthority,
  PreparedAutonomousSessionLog,
  SESSION_LOG_ACTIVE_FD_ENV,
  SESSION_LOG_LAYOUT_ENV,
  SESSION_LOG_LAYOUT_V2,
  SESSION_LOG_META_FD_ENV,
  SESSION_LOG_ROOT_FD_ENV,
  prepare_autonomous_session_log,
  rebase_v2_session_log_path,
  resolve_agent_session_log_layout,
)
from .claim_signing_authority import (
  GatewayClaimSigningAuthority,
  LEGACY_CLAIM_HMAC_KEY_ENV,
)
from .autonomous_runner_commands import normalize_autonomous_profile
from .artifact_paths import canonicalize_ticker
from model_authority.binding import CredentialHandle
from model_authority.run_route import handed_run_route_env
from .events import DEFAULT_SCHEMA_VERSION
from .child_environment import (
  AUTONOMOUS_CHILD_ENVIRONMENT,
  AUTONOMOUS_CHILD_MODEL_ENDPOINT_ENV_NAMES,
  AUTONOMOUS_CHILD_PROFILES,
  AUTONOMOUS_CHILD_RUNTIME_ENV_NAMES,
  ENVIRONMENT_SEALED_ENV,
  PLACEMENT_EPOCH_TOKEN_ENV,
  filter_child_environment,
)
from .completion_reads import GroupObservation, HandedEpochFacts
from .role_validation import require_exact_role
from .session import normalize_run_attribution
from .named_refusal import NamedRefusal
from .run_settings import RunSettingsError
from .single_user_policy import (
  ApprovalSettings,
  ApprovalSettingsPinError,
  current_approval_settings,
)
from hank_model_transport.providers.anthropic_oauth import ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES
from hank_model_transport.user_runtime_credentials import load_user_runtime_credentials
from .ttl_policy import (
  AUTONOMOUS_SESSION_AUTHORITY_TTL,
  default_ttl_resolver,
  resolve_ttl_seconds,
)

from .launch_facts import LaunchFacts
from .tool_availability import ToolAnswer, ToolAnswerPinError, ToolRulesDocument, tool_answer_record
from .autonomous_runner_state import (
  autonomous_child_channel,
  AutonomousTask,
  release_claim_broker,
  _fallback_identity_payload,
  _normalize_dispatch_scope,
  _normalize_identity_aliases,
  _positive_int,
  _runtime_attr,
  autonomous_owner_lease_is_released,
)
if TYPE_CHECKING:
  from collections.abc import Awaitable, Callable
  from model_authority.selection import ProductModelSelectionPolicy

  from .autonomous_runner import _AutonomousRegistryApprovalStore
  from .autonomous_capability_handoff import (
    AutonomousCapabilityBindingResolver,
  )
  from .autonomous_event_channel import ReceivedAutonomousEventStream
  from .session import GatewaySession
  from .skill_limits import AutonomousSkillAdmissionPolicy



_SPAWN_CLEANUP_GRACE_SEC = 1.0
_LOGGER = logging.getLogger("agent_gateway.autonomous_runner")
# The sentinel redacts child output a line at a time; a longer line cannot be
# sanitized whole, so it is replaced rather than split across the boundary.
_CHILD_OUTPUT_LINE_MAX_BYTES = 128 * 1024
_AUTONOMOUS_SESSION_AUTHORITY_TTL_SECONDS = 24 * 60 * 60
_AUTONOMOUS_CHILD_PROVIDER_ENV_NAMES = {
  # A child binds a capability, not a token: the credential the parent selected
  # rides the handoff, and the pool that credential belongs to is configuration
  # the child's own rotation owner resolves. Anthropic subscription limits are
  # per credential, so a child that saw only its bound token died on the first
  # 429 of whichever account was bound while a chat turn in the same gateway
  # process rotated and completed
  # (docs/qa/autonomous-child-credential-pool-of-one-2026-09-17.md). The names
  # come from the resolver that owns what the pool is made of, never from a
  # list kept here.
  "anthropic": ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES,
  "openai": frozenset({
    "OPENAI_SESSION_EPOCH",
  }),
  "codex": frozenset(),
  "xai": frozenset(),
}
# Which provider's slice a child receives is the gateway's decision, so no
# sibling file speaks for any of them -- the session epoch fences a child's
# provider history, and a credential pool stays this gateway's own projection,
# whether or not this child runs on that provider.
_AUTONOMOUS_CHILD_ANY_PROVIDER_ENV_NAMES = frozenset().union(
  *_AUTONOMOUS_CHILD_PROVIDER_ENV_NAMES.values()
)
_RETIRED_AUTONOMOUS_CHILD_ENV_NAMES = (
  "AUTONOMOUS_USER_ID",
  "AUTONOMOUS_RAW_USER_ID",
  "AUTONOMOUS_USER_SLUG",
  "AUTONOMOUS_USER_EMAIL",
  "AGENT_AUTONOMOUS_EVENTS_PATH",
  "AGENT_AUTONOMOUS_TASK_ID",
  "AGENT_AUTONOMOUS_CONTROL_RUN_ID",
  "AGENT_AUTONOMOUS_CONTROL_CHANNEL",
  "AGENT_AUTONOMOUS_GATEWAY_SESSION_ID",
  "AGENT_AUTONOMOUS_DISPATCH_SCOPE_JSON",
  "AGENT_AUTONOMOUS_OPERATOR_INBOX_PATH",
  "AGENT_AUTONOMOUS_APPROVAL_DECISIONS_PATH",
  "AGENT_AUTONOMOUS_APPROVALS_DB_PATH",
  LEGACY_CLAIM_HMAC_KEY_ENV,
  "AGENT_API_CLAIM_AUDIENCE",
  "AGENT_API_CLAIM_ISSUED_AT",
  "AGENT_API_CLAIM_EXPIRY",
  "AGENT_API_CLAIM_USER_ID",
  "AGENT_API_CLAIM_USER_EMAIL",
  "AGENT_API_CLAIM_NONCE",
  "AGENT_API_CLAIM_SIGNATURE",
  AUTONOMOUS_CLAIM_BROKER_FD_ENV,
  AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV,
  SESSION_LOG_ROOT_FD_ENV,
  SESSION_LOG_ACTIVE_FD_ENV,
  SESSION_LOG_META_FD_ENV,
  AUTONOMOUS_CREDENTIAL_HANDOFF_ENV,
  "AGENT_AUTONOMOUS_USER_CREDENTIAL_HANDOFF",
  "ANALYST_DEV_MODE",
  "ADVISOR_DEV_MODE",
  "RESEARCH_PRODUCER_DEV_MODE",
)
# The launcher computes this one for the child itself -- the MCP user-key table
# narrowed to the child's own identity -- so neither the projection above nor a
# sibling application's dotenv may supply it.
_AUTONOMOUS_CHILD_NARROWED_GATEWAY_USER_KEYS_ENV = "GATEWAY_USER_KEYS"
_AUTONOMOUS_CHILD_LAUNCHER_OWNED_ENV_NAMES = frozenset({
  _AUTONOMOUS_CHILD_NARROWED_GATEWAY_USER_KEYS_ENV,
})
# Authority is never hand-listed here: the sibling delivery recognizes it from
# its owners -- the gateway's own environment (every name this application is
# configured with, claim and assertion signing keys included) and the shape of
# the name itself (credential and identity material). A gateway secret added
# tomorrow is withheld without editing this module; see
# `autonomous_child_server_dotenv.server_dotenv_payload`.


def _pinned_autonomous_child_pythonpath(
  environ: Mapping[str, str],
) -> str | None:
  """Return the verified paired-runtime import roots for a spawned child."""

  raw_version_root = str(
    environ.get("LOCAL_GATEWAY_RUNTIME_VERSION_ROOT") or ""
  ).strip()
  if not raw_version_root:
    return None
  version_root = Path(raw_version_root)
  if not version_root.is_absolute():
    raise ValueError(
      "LOCAL_GATEWAY_RUNTIME_VERSION_ROOT must be absolute"
    )
  ai_root = version_root / "ai-excel-addin"
  return os.pathsep.join(str(path) for path in (
    ai_root,
    ai_root / "api",
    ai_root / "packages" / "agent-gateway",
    ai_root / "packages" / "agent-workflow-contracts",
    ai_root / "packages" / "model-authority",
    ai_root / "packages" / "model-transport",
    ai_root / "packages" / "excel-mcp" / "python",
    ai_root / "packages" / "ibkr-relay-client" / "python",
    ai_root / "packages" / "sheets-finance-mcp",
    ai_root / "packages" / "value-semantics-core",
    ai_root / "packages" / "industry-slice-core",
    ai_root / "risk-dists",
  ))


def _positive_autonomous_child_env(
  environ: Mapping[str, str],
  *,
  provider: str,
  profile: str,
  deliver: bool,
  env_projection: tuple[str, ...] | None = None,
) -> dict[str, str]:
  """Project gateway state onto the child's explicit runtime contract."""

  normalized_provider = str(provider or "").strip().lower()
  normalized_profile = str(profile or "").strip().lower()
  if type(deliver) is not bool:
    raise TypeError(
      "autonomous child environment deliver flag must be exact bool"
    )
  # The runtime vocabulary is what the launcher computes for the child: no file
  # speaks for it. Tool configuration is ordinary configuration whose value the
  # declaring application owns when this gateway carries none of it.
  provider_env_names = _AUTONOMOUS_CHILD_PROVIDER_ENV_NAMES.get(
    normalized_provider,
    frozenset(),
  )
  runtime_contract_names = (
    AUTONOMOUS_CHILD_RUNTIME_ENV_NAMES | provider_env_names
  )
  projected = (
    filter_child_environment(environ, purpose=AUTONOMOUS_CHILD_ENVIRONMENT)
    if env_projection is None
    else {
      name: value
      for name in env_projection
      if type((value := environ.get(name))) is str
    }
  )
  projected.update(handed_run_route_env(environ))
  # Runtime endpoints, like the handed route, survive a persisted admission
  # projection created before these names were registered. So do this
  # placement's epoch token (a resumed run's sentinel must be found by the stop)
  # and its seal (a resumed child loads no configuration source either).
  projected.update({
    name: value
    for name in (
      provider_env_names | AUTONOMOUS_CHILD_MODEL_ENDPOINT_ENV_NAMES
      | {PLACEMENT_EPOCH_TOKEN_ENV, ENVIRONMENT_SEALED_ENV}
    )
    if type((value := environ.get(name))) is str
  })
  pinned_pythonpath = _pinned_autonomous_child_pythonpath(environ)
  if pinned_pythonpath is not None:
    # Selected-generation imports take precedence over inherited child packages.
    paths = pinned_pythonpath.split(os.pathsep)
    inherited_pythonpath = projected.get("PYTHONPATH")
    if inherited_pythonpath:
      seen_paths = {os.path.realpath(path) for path in paths}
      for path in inherited_pythonpath.split(os.pathsep):
        real_path = os.path.realpath(path)
        if real_path not in seen_paths:
          paths.append(path)
          seen_paths.add(real_path)
    projected["PYTHONPATH"] = os.pathsep.join(paths)
  if deliver and normalized_profile in AUTONOMOUS_CHILD_PROFILES:
    profile_prefix = normalized_profile.upper().replace("-", "_")
    for suffix in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
      destination = f"{profile_prefix}_{suffix}"
      value = (
        environ.get(destination)
        or environ.get(suffix)
      )
      if type(value) is str and value:
        projected[destination] = value
  # A contained child cannot read a sibling application's dotenv, so the
  # uncontained parent reads each declared sibling server's own file and
  # delivers the values the child's MCP renderer puts back on that server's
  # env block -- the whole file that server would have loaded for itself,
  # minus what this contract governs: the child's runtime vocabulary, the
  # names stripped at launch, the ones the launcher computes for the child
  # itself, and whatever the delivery itself recognizes as this gateway's
  # configuration or as authority material. A tool setting is withheld by its
  # value, not by its name: `IBKR_ENABLED` reaches the Risk servers from the
  # file that declares it precisely when this gateway carries none.
  server_dotenv = server_dotenv_payload(
    projected,
    gateway_environ=environ,
    withheld=(
      runtime_contract_names
      | frozenset(_RETIRED_AUTONOMOUS_CHILD_ENV_NAMES)
      | _AUTONOMOUS_CHILD_LAUNCHER_OWNED_ENV_NAMES
      | _AUTONOMOUS_CHILD_ANY_PROVIDER_ENV_NAMES
    ),
  )
  if server_dotenv is not None:
    projected[AUTONOMOUS_CHILD_SERVER_DOTENV_ENV] = server_dotenv
  return projected


_OWNED_PROCESS_SENTINEL_SOURCE = r"""
import os
import json
import fcntl
import select
import signal
import subprocess
import sys
import threading
import socket
import time

def canonical_fd(raw, name):
    try:
        descriptor = int(raw, 10)
    except (TypeError, ValueError) as exc:
        raise SystemExit(name + " is not a descriptor") from exc
    if descriptor < 0 or str(descriptor) != raw:
        raise SystemExit(name + " is not a canonical descriptor")
    return descriptor


event_fd = canonical_fd(
    os.environ["AGENT_AUTONOMOUS_EVENT_CHANNEL_FD"],
    "event descriptor",
)
claim_broker_fd = canonical_fd(
    os.environ["AGENT_AUTONOMOUS_CLAIM_BROKER_FD"],
    "claim broker descriptor",
)
approval_fd_raw = os.environ.get(
    "AGENT_AUTONOMOUS_APPROVAL_CHANNEL_FD"
)
approval_fd = (
    canonical_fd(approval_fd_raw, "approval descriptor")
    if approval_fd_raw is not None
    else None
)
session_log_layout = os.environ.get("AGENT_SESSION_LOG_LAYOUT", "v1")
session_log_fd_names = (
    "AGENT_SESSION_LOG_ROOT_FD",
    "AGENT_SESSION_LOG_ACTIVE_FD",
    "AGENT_SESSION_LOG_META_FD",
)
session_log_fd_raw = tuple(
    os.environ.get(name) for name in session_log_fd_names
)
if session_log_layout == "v2":
    if any(value is None for value in session_log_fd_raw):
        raise SystemExit("v2 session-log descriptors are incomplete")
    session_log_fds = tuple(
        canonical_fd(value, name)
        for name, value in zip(session_log_fd_names, session_log_fd_raw)
    )
elif session_log_layout == "v1":
    if any(value is not None for value in session_log_fd_raw):
        raise SystemExit("v1 launch inherited v2 session-log descriptors")
    session_log_fds = ()
else:
    raise SystemExit("session-log layout is unsupported")
child_descriptors = tuple(
    descriptor
    for descriptor in (
        event_fd,
        claim_broker_fd,
        approval_fd,
        *session_log_fds,
    )
    if descriptor is not None
)
output_line_max_bytes = int(sys.argv[1])
owner_lifeline_fd = canonical_fd(sys.argv[2], "owner lifeline descriptor")
owner_lease_fd = canonical_fd(sys.argv[3], "owner lease descriptor")
owner_cleanup_grace_seconds = float(sys.argv[4])
status_fd = canonical_fd(sys.argv[5], "status descriptor")
target_cmd = sys.argv[6:]
all_inherited_descriptors = (
    *child_descriptors,
    owner_lifeline_fd,
    owner_lease_fd,
    status_fd,
)
if len(all_inherited_descriptors) != len(set(all_inherited_descriptors)):
    raise SystemExit("autonomous inherited descriptors collide")


def emit_status(payload):
    os.write(
        status_fd,
        (
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8"),
    )


def park():
    while True:
        signal.pause()


def close_child_descriptors():
    for fd in child_descriptors:
        try:
            os.close(fd)
        except OSError:
            pass


def ignore_shutdown_signal(_signal_number, _frame):
    return None


signal.signal(signal.SIGTERM, ignore_shutdown_signal)
signal.signal(signal.SIGINT, ignore_shutdown_signal)


try:
    fcntl.flock(owner_lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BaseException as exc:
    close_child_descriptors()
    os.close(owner_lease_fd)
    emit_status({
        "error": "owner_lease_failed:" + type(exc).__name__,
        "kind": "error",
        "version": 1,
    })
    try:
        while os.read(owner_lifeline_fd, 1):
            pass
    finally:
        raise SystemExit(125)


def monitor_owner():
    try:
        while os.read(owner_lifeline_fd, 1):
            pass
    except BaseException:
        pass
    finally:
        try:
            os.close(owner_lifeline_fd)
        except OSError:
            pass
    terminate_owned_group()


def terminate_owned_group():
    process_group_id = os.getpgrp()
    try:
        os.killpg(process_group_id, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + owner_cleanup_grace_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.05, remaining))
    try:
        os.killpg(process_group_id, signal.SIGKILL)
    except ProcessLookupError:
        pass


def owner_lifeline_closed():
    ready, _, _ = select.select([owner_lifeline_fd], [], [], 0)
    if not ready:
        return False
    try:
        return os.read(owner_lifeline_fd, 1) == b""
    except OSError:
        return True

if sys.platform.startswith("linux"):
    try:
        import ctypes
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_DUMPABLE")
    except BaseException as exc:
        close_child_descriptors()
        emit_status({
            "error": "sentinel_hardening_failed:" + type(exc).__name__,
            "kind": "error",
            "version": 1,
        })
        try:
            while os.read(owner_lifeline_fd, 1):
                pass
        finally:
            raise SystemExit(125)
if (
    os.environ.get("AGENT_AUTONOMOUS_CREDENTIAL_HANDOFF")
    != "stdin-json-v1"
):
    close_child_descriptors()
    emit_status({
        "error": "credential_handoff_missing",
        "kind": "error",
        "version": 1,
    })
    try:
        while os.read(owner_lifeline_fd, 1):
            pass
    finally:
        raise SystemExit(125)
credential_payload = sys.stdin.buffer.read()
if not credential_payload:
    close_child_descriptors()
    emit_status({
        "error": "credential_handoff_missing",
        "kind": "error",
        "version": 1,
    })
    try:
        while os.read(owner_lifeline_fd, 1):
            pass
    finally:
        raise SystemExit(125)

try:
    from agent_gateway.secret_boundary import (
        SANITIZATION_FAILED,
        SecretBoundary,
    )

    handoff_payload = json.loads(credential_payload.decode("utf-8"))
    auth_config = handoff_payload.get("auth_config")
    output_boundary = SecretBoundary.from_auth_config(auth_config)
except BaseException as exc:
    close_child_descriptors()
    emit_status({
        "error": "credential_boundary_registration_failed:" + type(exc).__name__,
        "kind": "error",
        "version": 1,
    })
    try:
        while os.read(owner_lifeline_fd, 1):
            pass
    finally:
        raise SystemExit(125)

if owner_lifeline_closed():
    close_child_descriptors()
    terminate_owned_group()
    park()

signal_supervisor_socket = None
child_signal_end = None
try:
    spawn_descriptors = child_descriptors
    spawn_env = None
    if sys.platform.startswith("linux"):
        from agent_gateway.child_signal_supervisor import (
            ChildSignalSupervisor,
        )

        signal_supervisor_socket, child_signal_end = socket.socketpair(
            socket.AF_UNIX,
            socket.SOCK_SEQPACKET,
        )
        spawn_descriptors = (*child_descriptors, child_signal_end.fileno())
        spawn_env = dict(os.environ)
        spawn_env["HANK_CHILD_SIGNAL_SUPERVISOR_FD"] = str(
            child_signal_end.fileno()
        )
    child = subprocess.Popen(
        target_cmd,
        close_fds=True,
        pass_fds=spawn_descriptors,
        env=spawn_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if child_signal_end is not None:
        child_signal_end.close()
except BaseException as exc:
    threading.Thread(
        target=monitor_owner,
        name="autonomous-owner-lifeline",
        daemon=True,
    ).start()
    close_child_descriptors()
    emit_status({
        "error": "child_spawn_failed:" + type(exc).__name__,
        "kind": "error",
        "version": 1,
    })
    park()

threading.Thread(
    target=monitor_owner,
    name="autonomous-owner-lifeline",
    daemon=True,
).start()
close_child_descriptors()
signal_supervisor = None
if signal_supervisor_socket is not None:
    try:
        signal_supervisor = ChildSignalSupervisor(
            signal_supervisor_socket,
            child.pid,
            os.pidfd_open(child.pid),
        )
        signal_supervisor.start()
    except BaseException as exc:
        emit_status({
            "error": "child_signal_supervisor_failed:" + type(exc).__name__,
            "kind": "error",
            "version": 1,
        })
        park()
projection_failed = threading.Event()


def project_child_output():
    source = child.stdout
    if source is None:
        projection_failed.set()
        return
    try:
        while True:
            raw_line = source.readline(output_line_max_bytes + 1)
            if not raw_line:
                break
            if (
                len(raw_line) > output_line_max_bytes
                and not raw_line.endswith(b"\n")
            ):
                # Drain ONLY the remainder of this overlong line without emitting
                # raw bytes (preventing cross-chunk secret splits) and emit a
                # value-free truncation marker without failing the run.
                while True:
                    remainder = source.readline(output_line_max_bytes)
                    if not remainder or remainder.endswith(b"\n"):
                        break
                sys.stdout.buffer.write(b"<child-output-line-truncated>\n")
                sys.stdout.buffer.flush()
                continue
            try:
                projected = output_boundary.sanitize(
                    raw_line.decode("utf-8", errors="replace"),
                    sink="autonomous_child_output_log",
                )
                if type(projected) is not str:
                    raise TypeError("child output projection must be text")
            except BaseException:
                projected = SANITIZATION_FAILED
                projection_failed.set()
            sys.stdout.buffer.write(projected.encode("utf-8"))
            sys.stdout.buffer.flush()
    except BaseException:
        projection_failed.set()
        try:
            sys.stdout.buffer.write((SANITIZATION_FAILED + "\n").encode("utf-8"))
            sys.stdout.buffer.flush()
        except BaseException:
            pass
    finally:
        try:
            source.close()
        except BaseException:
            pass


output_thread = threading.Thread(
    target=project_child_output,
    name="autonomous-child-output-projection",
    daemon=True,
)
output_thread.start()
try:
    child.stdin.write(credential_payload)
    child.stdin.close()
except BaseException as exc:
    emit_status({
        "error": "credential_handoff_failed:" + type(exc).__name__,
        "kind": "error",
        "version": 1,
    })
    park()

returncode = child.wait()
if signal_supervisor is not None:
    signal_supervisor.child_reaped()
    # The supervisor thread records why it died; the run log, which is this
    # process's stderr, is where the failure becomes visible.
    if signal_supervisor.error is not None:
        sys.stderr.write(
            "child_signal_supervisor_failed:"
            + type(signal_supervisor.error).__name__
            + ":"
            + str(signal_supervisor.error)
            + "\n"
        )
        sys.stderr.flush()
output_thread.join()
if projection_failed.is_set():
    emit_status({
        "error": "child_output_projection_failed",
        "kind": "error",
        "version": 1,
    })
    park()
emit_status({
    "kind": "exited",
    "returncode": returncode,
    "version": 1,
})
park()
"""


def _with_supplied_control_run_reservation(func):
  """Validate caller-supplied dispatch/control ids and serialize under the mutation lock.

  Uniqueness of ``control_run_id`` and launch cause is enforced durably by
  ``AutonomousRunStore.reserve_launch`` while ``run_mutation_lock`` is held.
  """
  @functools.wraps(func)
  async def guarded(self, *args, **kwargs):
    dispatch_start_decision_id = kwargs.get("dispatch_start_decision_id")
    if dispatch_start_decision_id is not None and (
      type(dispatch_start_decision_id) is not int
      or dispatch_start_decision_id < 0
    ):
      raise ValueError(
        "dispatch_start_decision_id must be a non-negative integer"
      )
    supplied = _supplied_control_run_id(kwargs.get("control_run_id"))
    if supplied is not None:
      kwargs["control_run_id"] = supplied
      in_flight: set[str] | None = getattr(self, "_in_flight_control_run_ids", None)
      if in_flight is None:
        in_flight = set()
        self._in_flight_control_run_ids = in_flight
      if supplied in in_flight:
        raise DuplicateControlRunId(supplied)
      in_flight.add(supplied)
    try:
      async with self.run_mutation_lock:
        if supplied is not None:
          existing_launch = self._run_store.launch_of(None, supplied)
          if isinstance(existing_launch, LegacyLaunches) or (
            isinstance(existing_launch, StoredLaunch)
            and existing_launch.phase != "aborted"
          ):
            raise DuplicateControlRunId(supplied)
        return await func(self, *args, **kwargs)
    finally:
      if supplied is not None:
        in_flight_set = getattr(self, "_in_flight_control_run_ids", None)
        if in_flight_set is not None:
          in_flight_set.discard(supplied)

  return guarded


def _asyncio_module() -> Any:
  return _runtime_attr("asyncio", asyncio)


async def _attach_sentinel_status_reader(proc: Any, read_fd: int) -> None:
  """Own the sentinel status pipe's read end and expose it as ``proc.stderr``.

  The sentinel's stderr is the run log from process start; its JSON status
  travels on this dedicated pipe, so interpreter-startup output can never
  reach the parent's strict status parser. The read end is closed here on
  every path, including a failed attach. Test doubles model the target
  process directly and carry their own ``stderr`` status seam.
  """
  asyncio_module = _asyncio_module()
  status_pipe = os.fdopen(read_fd, "rb", buffering=0)
  if not isinstance(proc, asyncio_module.subprocess.Process):
    status_pipe.close()
    return
  reader = asyncio_module.StreamReader()
  try:
    await asyncio_module.get_running_loop().connect_read_pipe(
      lambda: asyncio_module.StreamReaderProtocol(reader),
      status_pipe,
    )
  except BaseException:
    status_pipe.close()
    raise
  proc.stderr = reader


def _get_process_group_id(pid: int) -> int:
  return os.getpgid(pid)


def _signal_process_group(process_group_id: int, signal_number: int) -> None:
  os.killpg(process_group_id, signal_number)


def host_boot_id() -> str | None:
  """This host's boot identity, or None when it cannot be read; never raises.

  Linux: ``/proc/sys/kernel/random/boot_id``. Darwin: ``kern.bootsessionuuid``
  (minted per boot) through a bounded ``/usr/sbin/sysctl -n`` call. The registry
  reads it once at construction and records it beside each run's process group,
  so a later owner can tell a different boot from this one.
  """
  try:
    if sys.platform == "linux":
      value = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
      return value or None
    if sys.platform == "darwin":
      completed = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"],
        capture_output=True, text=True, timeout=3, check=False,
      )
      value = completed.stdout.strip() if completed.returncode == 0 else ""
      return value or None
  except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
    _LOGGER.warning("Host boot identity could not be read", exc_info=True)
  return None


def _create_owner_lifeline() -> tuple[int, int]:
  if TYPE_CHECKING:
    def pipe2(flags: int) -> tuple[int, int]: ...
  else:
    pipe2 = getattr(os, "pipe2", None)
  if callable(pipe2):
    read_fd, write_fd = pipe2(getattr(os, "O_CLOEXEC", 0))
  else:
    read_fd, write_fd = os.pipe()
    os.set_inheritable(read_fd, False)
    os.set_inheritable(write_fd, False)
  if os.get_inheritable(read_fd) or os.get_inheritable(write_fd):
    os.close(read_fd)
    os.close(write_fd)
    raise RuntimeError(
      "autonomous owner lifeline must be close-on-exec"
    )
  return read_fd, write_fd


def _narrowed_mcp_gateway_user_keys(
  *,
  mcp_user_key_lookup: Callable[..., dict[str, Any] | None] | None,
  user_id: str,
  user_email: str | None,
  run_role: str | None = None,
  run_capabilities: Collection[str] | None = None,
) -> str:
  if mcp_user_key_lookup is None:
    raise RuntimeError(
      "autonomous spawn refused: MCP user key lookup is not configured"
    )
  # A placed runtime holds one children row per (role, capabilities): the child's key carries those of
  # the session that started the run, never more (a web session of a roster person is `invite` with no
  # capabilities, whatever its bundle says). Neither ever defaults to the bundle's.
  placed = load_user_runtime_credentials(os.environ) is not None
  if placed and run_role is None:
    raise ValueError("role must be exactly 'owner' or 'invite'")
  try:
    entry = (
      mcp_user_key_lookup(user_id, user_email, run_role=run_role, run_capabilities=run_capabilities)
      if placed else mcp_user_key_lookup(user_id, user_email)
    )
  except SystemExit as exc:
    raise RuntimeError(
      "autonomous spawn refused: GATEWAY_USER_KEYS is malformed"
    ) from exc
  if entry is None:
    raise RuntimeError(
      "autonomous spawn refused: no GATEWAY_USER_KEYS "
      f"channel='mcp' entry for user {user_id!r}"
    )
  if type(entry) is not dict:
    raise RuntimeError(
      "autonomous spawn refused: GATEWAY_USER_KEYS entry is malformed"
    )
  key = entry.get("key")
  channel = entry.get("channel")
  # The child is never a person: it has no presence and cannot be connected, so its row is
  # the `mcp` channel's, whatever a roster says elsewhere. Only a web sign-in is presence.
  if type(channel) is not str or channel != "mcp":
    raise RuntimeError(
      "autonomous spawn refused: GATEWAY_USER_KEYS entry channel is invalid "
      "(a child is never a person: its key is the channel='mcp' row)"
    )
  if type(key) is not str or not key.strip():
    raise RuntimeError(
      "autonomous spawn refused: GATEWAY_USER_KEYS entry key is empty"
    )
  narrowed_entry = {
    field: entry.get(field)
    for field in ("key", "slug", "email", "risk_user_id", "channel", "role")
  }
  try:
    return json.dumps([narrowed_entry])
  except (TypeError, ValueError) as exc:
    raise RuntimeError(
      "autonomous spawn refused: GATEWAY_USER_KEYS entry is malformed"
    ) from exc


def _launch_identity_payload(
  *,
  raw_user_id: str,
  user_email: str | None,
  owner_user_id: str | None,
  user_slug: str | None,
  risk_user_id: int | None,
  user_aliases: list[str] | tuple[str, ...] | None,
  identity_status: str | None,
) -> dict[str, Any]:
  """Normalize the identity facts a launch edge supplied; no resolver I/O."""

  explicit_owner = str(owner_user_id or "").strip() or None
  normalized_slug = str(user_slug or "").strip() or None
  normalized_risk = _positive_int(risk_user_id)
  fallback_owner = explicit_owner or (str(normalized_risk) if normalized_risk is not None else raw_user_id)
  fallback_slug = normalized_slug
  if fallback_slug is None and raw_user_id != fallback_owner and not raw_user_id.isdecimal():
    fallback_slug = raw_user_id
  return _fallback_identity_payload(
    user_id=fallback_owner,
    user_email=user_email,
    identity_status=identity_status
    or ("risk_user_id_authoritative" if normalized_risk is not None else "legacy_user_id_fallback"),
    risk_user_id=normalized_risk,
    raw_user_id=raw_user_id,
    user_slug=fallback_slug,
    user_aliases=list(user_aliases or ()),
  )


def _start_identity_payload(
  *,
  raw_user_id: str,
  user_email: str | None,
  user_slug: str | None,
  risk_user_id: int | None,
  user_aliases: list[str] | tuple[str, ...] | None,
  identity_status: str | None,
  identity_resolver: Callable[..., Any] | None = None,
) -> dict[str, Any]:
  """Resolve the canonical owner for a launch edge that supplied none."""

  normalized_slug = str(user_slug or "").strip() or None

  if identity_resolver is not None:
    try:
      identity = identity_resolver(
        raw_user_id,
        risk_user_id=risk_user_id,
        user_email=user_email,
        mapped_slug=normalized_slug,
        allow_legacy_fallback=True,
      )
      return {
        "owner_user_id": str(identity.owner_user_id),
        "raw_user_id": raw_user_id,
        "user_slug": identity.user_slug,
        "risk_user_id": int(identity.risk_user_id),
        "user_aliases": _normalize_identity_aliases(
          identity.owner_user_id,
          identity.raw_user_id,
          identity.user_slug,
          identity.user_email,
          identity.aliases,
          user_aliases,
        ),
        "identity_status": identity_status or str(identity.identity_status),
      }
    except SystemExit as exc:
      raise RuntimeError(
        "autonomous spawn refused: GATEWAY_USER_KEYS is malformed"
      ) from exc
    except ValueError as exc:
      raise ValueError(f"Unable to resolve canonical autonomous user identity for {raw_user_id!r}") from exc
  return _launch_identity_payload(
    raw_user_id=raw_user_id,
    user_email=user_email,
    owner_user_id=None,
    user_slug=user_slug,
    risk_user_id=risk_user_id,
    user_aliases=user_aliases,
    identity_status=identity_status,
  )


def _launch_facts_for_start(
  launch_facts: LaunchFacts | None,
  *,
  resumed_record: AutonomousTask | None,
  ticker: str | None,
  research_file_id: int | None,
  dispatch_scope: dict[str, Any] | None,
) -> LaunchFacts:
  """The carrier admission reads. A resume reads the predecessor record."""
  if launch_facts is not None and type(launch_facts) is not LaunchFacts:
    raise TypeError("launch_facts must be LaunchFacts")
  if resumed_record is not None:
    facts = LaunchFacts.from_record(resumed_record)
  else:
    facts = launch_facts or LaunchFacts()
  return facts.with_binding(
    ticker=ticker if isinstance(ticker, str) and ticker.strip() else facts.ticker,
    research_file_id=(
      research_file_id
      if type(research_file_id) is int and research_file_id > 0
      else facts.research_file_id
    ),
    dispatch_scope=dispatch_scope if dispatch_scope is not None else facts.dispatch_scope,
  )


class DuplicateControlRunId(NamedRefusal):
  """A caller-supplied control_run_id is reserved or already names a run."""

  def __init__(self, control_run_id: str) -> None:
    self.control_run_id = control_run_id
    super().__init__(
      "duplicate_control_run_id",
      f"control_run_id already names a run: {control_run_id}",
      transport="conflict",
    )


class LaunchCauseAlreadyReserved(NamedRefusal):
  """A non-aborted launch already holds this owner and cause."""

  def __init__(self, launch: StoredLaunch, cause: LaunchCause) -> None:
    self.launch = launch
    self.cause = cause
    super().__init__(
      "launch_cause_already_reserved",
      f"launch cause {cause.kind}:{cause.key} already has launch {launch.control_run_id} ({launch.phase})",
      transport="conflict",
    )


def run_chain_of(
  control_run_id: str,
  *,
  resumed_from_of: Callable[[str], str | None],
) -> tuple[str, ...]:
  """The runs a resume chain holds ending at ``control_run_id``, oldest first.

  ``resumed_from_of`` names a run's predecessor (None for the first run) and
  raises when it cannot; a chain that repeats a run refuses.
  """

  newest_first: list[str] = []
  walked: str | None = control_run_id
  while walked is not None:
    if walked in newest_first:
      raise ValueError(f"Replay predecessor chain repeats a run: {walked}")
    newest_first.append(walked)
    walked = resumed_from_of(walked)
  return tuple(reversed(newest_first))


def _supplied_control_run_id(control_run_id: str | None) -> str | None:
  """Canonical caller-supplied id, or None when start mints ``bg_N``."""
  if control_run_id is None:
    return None
  if (
    type(control_run_id) is not str
    or not control_run_id.strip()
    or len(control_run_id.strip()) > 512
    or any(ord(character) < 0x20 for character in control_run_id.strip())
  ):
    raise ValueError("control_run_id must be a canonical non-empty string")
  return control_run_id.strip()



class ResumeEpochIntegrityFault(NamedRefusal):
  """A resumed run's writer epoch and the handed epoch fact cannot both be true."""

  def __init__(self, control_run_id: str, *, run_epoch: int | None, handed_epoch: int | None) -> None:
    self.control_run_id = control_run_id
    self.next_call = {"method": "GET", "path": f"/control/runs/{control_run_id}"}
    super().__init__(
      "resume_epoch_integrity_fault",
      f"run {control_run_id} was written under epoch {run_epoch}, which the handed epoch "
      f"{handed_epoch} cannot have followed; read the run at {self.next_call['path']}",
      transport="internal",
    )


class AutonomousRegistryStartMixin:
  if TYPE_CHECKING:
    app_state: Any
    _python: str
    _slot_lock: asyncio.Lock
    _admission_lease: Callable[[], ContextManager[None]]
    _tasks: dict[str, AutonomousTask]
    _run_store: AutonomousRunStore
    async def stop_run(
      self,
      record: AutonomousTask,
      reason: str,
      *,
      error: str | None = None,
    ) -> bool: ...
    def _manifest_payload(self, record: AutonomousTask) -> dict[str, Any]: ...
    _autonomous_capability_binding_resolver: (
      AutonomousCapabilityBindingResolver | None
    )
    _log_dir: Path
    _parent_only_store_paths: tuple[str, ...]
    _host_boot_id: str | None
    _handed_epoch: HandedEpochFacts | None

    def _observe_recorded_group(self, record: AutonomousTask) -> GroupObservation | None: ...
    _api_dir: Path
    _autonomous_session_token_issuer: (
      Callable[[GatewaySession], Awaitable[str]] | None
    )
    _identity_resolver: Callable[..., Any] | None
    _owner_run_limit_resolver: Callable[[str, int], int | None]
    _ttl_resolver: Callable[[str, str], int | None] | None
    _autonomous_launch_prewarm: Callable[[str | None], None] | None

    @property
    def selection_policy(self) -> ProductModelSelectionPolicy | None: ...

    def live_process_count_for_owner(self, owner_user_id: str) -> int: ...
    _approval_store: _AutonomousRegistryApprovalStore | None
    _mcp_user_key_lookup: Callable[..., dict[str, Any] | None] | None

    async def _expire_autonomous_gateway_session(
      self,
      record: AutonomousTask,
    ) -> None: ...

    def _remove_registered_tool_result_spill_dir(
      self,
      task_id: str,
      raw_path: object,
      *,
      require_starting_manifest: bool = False,
    ) -> bool: ...

    def _delete_task_manifest(self, task_id: str) -> bool: ...

    def _next_task_id(self) -> str: ...

    def _find_by_control_run_id(
      self,
      control_run_id: str,
    ) -> AutonomousTask | None: ...

    def _build_cmd(
      self,
      *,
      profile: str,
      mode: str,
      task: str | None,
      skill: str | None,
      pack: str | None = None,
      deliver: bool = True,
      context: str | None = None,
      objective: str | None = None,
      ticker: str | None = None,
      research_file_id: int | None = None,
    ) -> list[str]: ...

    def _resolve_initial_skill_admission_policy(
      self,
      *,
      mode: str,
      skill: str | None,
    ) -> AutonomousSkillAdmissionPolicy | None: ...

    def _expected_tool_result_spill_dir(self, task_id: str) -> Path: ...

    def _attach_manifest_tracking(self, record: AutonomousTask) -> None: ...

    def _insert_task_manifest(self, record: AutonomousTask) -> bool: ...

    def _write_task_manifest(
      self,
      record: AutonomousTask,
      *,
      checked: bool = False,
    ) -> bool: ...

    async def _drain_event_channel(
      self,
      task_id: str,
    ) -> ReceivedAutonomousEventStream: ...

    async def _reap(self, task_id: str) -> None: ...

    async def _publish_run_state(
      self,
      record: AutonomousTask,
      state: str,
    ) -> None: ...

    def _start_payload(self, record: AutonomousTask) -> dict[str, Any]: ...

  def _start_launch_prewarm(self, ticker: str | None) -> None:
    """Hand the product's launch prewarm to a daemon thread; never awaited, so
    a slow or failing prewarm neither delays nor fails the launch."""
    prewarm = self._autonomous_launch_prewarm
    if prewarm is None:
      return

    def _run() -> None:
      try:
        prewarm(ticker)
      except Exception:
        _LOGGER.warning("autonomous launch prewarm failed", exc_info=True)

    threading.Thread(target=_run, name="autonomous-launch-prewarm", daemon=True).start()

  def live_user_role(self, user_id: str, user_email: str | None) -> str | None:
    """Return the user's live GATEWAY_USER_KEYS role, the ceiling spawn narrows to.

    None when no lookup is configured, the roster is malformed, or the user has no
    entry with an exact role. In a placed runtime the question is the person's ceiling,
    so it asks for the owner row, which the runtime caps at the bundle's role.
    """
    if self._mcp_user_key_lookup is None:
      return None
    placed = load_user_runtime_credentials(os.environ) is not None
    try:
      # Only the row's role is read here, so the row asked for carries no capabilities.
      entry = (
        self._mcp_user_key_lookup(user_id, user_email, run_role="owner", run_capabilities=()) if placed
        else self._mcp_user_key_lookup(user_id, user_email)
      )
    except SystemExit:
      return None
    if type(entry) is not dict:
      return None
    try:
      return require_exact_role(entry.get("role"))
    except ValueError:
      return None

  def _owned_process_sentinel_cmd(
    self,
    target_cmd: list[str],
    *,
    owner_lifeline_fd: int,
    owner_lease_fd: int,
    status_fd: int,
  ) -> list[str]:
    return [
      self._python,
      "-c",
      _OWNED_PROCESS_SENTINEL_SOURCE,
      str(_CHILD_OUTPUT_LINE_MAX_BYTES),
      str(owner_lifeline_fd),
      str(owner_lease_fd),
      str(_SPAWN_CLEANUP_GRACE_SEC),
      str(status_fd),
      *target_cmd,
    ]

  def _close_owner_lifeline(
    self,
    record: AutonomousTask | None,
  ) -> None:
    if record is None:
      return
    owner_lifeline_fd = record.owner_lifeline_fd
    if owner_lifeline_fd is None:
      return
    record.owner_lifeline_fd = None
    os.close(owner_lifeline_fd)

  def _require_resume_admission(
    self,
    record: AutonomousTask,
  ) -> None:
    """Admit a resume by the run's writer epoch against the handed epoch fact.

    Current epoch, or an earlier epoch with no fence handed (same host, same
    disk): the owner lease is released and the recorded process group is
    observed gone (`_observe_recorded_group`). An earlier epoch with the
    fence handed: the lease file lived on a disk that no longer exists and is
    not consulted; the handed fact admits. A run stamped later than the
    handed epoch, or one of the two absent, is an integrity fault.
    """
    run_epoch = record.writer_epoch
    handed = self._handed_epoch
    if handed is None and run_epoch is None:
      earlier_epoch_fenced = False
    elif handed is not None and run_epoch is not None and run_epoch <= handed.writer_epoch:
      earlier_epoch_fenced = run_epoch < handed.writer_epoch and handed.fence
    else:
      raise ResumeEpochIntegrityFault(
        record.control_run_id,
        run_epoch=run_epoch,
        handed_epoch=None if handed is None else handed.writer_epoch,
      )
    if earlier_epoch_fenced:
      return
    if not autonomous_owner_lease_is_released(
      record.owner_lease_path,
      expected_device=record.owner_lease_device,
      expected_inode=record.owner_lease_inode,
    ):
      raise RuntimeError(
        "prior autonomous run owner cleanup is still active"
      )
    if record.process_group_id is None and record.process_group_pid is None:
      # a run with no recorded process: today's rule (design §5, the holder's
      # decision 2026-11-11; revert site: that bullet). Rows written before the
      # group was persisted, and runs that never spawned, have nothing to observe.
      return
    if record.process_group_id is None or record.process_group_pid is None:
      raise RuntimeError(
        "prior autonomous run recorded a process group id and leader pid that disagree"
      )
    if self._observe_recorded_group(record) is None:
      raise RuntimeError(
        "prior autonomous run's recorded process group is not observed gone"
      )

  async def _reserve_slot(self) -> int:
    """Count this launch in flight and return the in-flight total it joins."""
    async with self._slot_lock:
      self._reserved_slots += 1
      return self._reserved_slots

  async def _release_slot(self, record: AutonomousTask | None = None) -> None:
    async with self._slot_lock:
      if record is None:
        self._reserved_slots = max(0, self._reserved_slots - 1)
        return
      if not record.slot_reserved:
        return
      record.slot_reserved = False
      self._reserved_slots = max(0, self._reserved_slots - 1)

  async def _await_cleanup(self, cleanup_coro) -> None:
    asyncio_module = _asyncio_module()
    cleanup_task = asyncio_module.create_task(cleanup_coro)
    try:
      await asyncio_module.shield(cleanup_task)
    except asyncio_module.CancelledError:
      await cleanup_task
      raise

  def _claim_owned_process_group(self, record: AutonomousTask) -> None:
    proc = record.proc
    pid = getattr(proc, "pid", None)
    if type(pid) is not int or pid <= 0:
      raise RuntimeError(
        "autonomous child did not expose a valid process identity"
      )
    try:
      process_group_id = _runtime_attr(
        "_get_process_group_id",
        _get_process_group_id,
      )(pid)
    except ProcessLookupError as exc:
      raise RuntimeError(
        "autonomous child exited before process-group ownership was established"
      ) from exc
    if type(process_group_id) is not int or process_group_id != pid:
      raise RuntimeError(
        "autonomous child is not the leader of its requested private process group"
      )
    record.process_group_pid = pid
    record.process_group_id = process_group_id
    record.host_boot_id = self._host_boot_id

  def _signal_owned_process_group(
    self,
    record: AutonomousTask,
    signal_number: int,
  ) -> bool:
    proc = record.proc
    pid = record.process_group_pid
    process_group_id = record.process_group_id
    if (
      proc is None
      or type(pid) is not int
      or type(process_group_id) is not int
      or pid <= 0
      or process_group_id != pid
      or getattr(proc, "pid", None) != pid
    ):
      return False
    if proc.returncode is None:
      try:
        live_process_group_id = _runtime_attr(
          "_get_process_group_id",
          _get_process_group_id,
        )(pid)
      except ProcessLookupError:
        return False
      except OSError as exc:
        raise RuntimeError(
          f"autonomous process-group lookup failed: {exc}"
        ) from exc
      if live_process_group_id != process_group_id:
        raise RuntimeError(
          "autonomous process-group identity changed before signalling"
        )
    else:
      return False
    try:
      _runtime_attr(
        "_signal_process_group",
        _signal_process_group,
      )(process_group_id, signal_number)
    except ProcessLookupError:
      return False
    except PermissionError as exc:
      # Darwin (XNU) filters zombies out of the group walk, so killpg on a
      # same-uid private group returns EPERM exactly when no live member
      # remains (leader exited but unreaped, no other member). A lagging
      # asyncio returncode is how that window is reached; getpgid on the
      # zombie leader is then ESRCH. EPERM with a live leader stays a real
      # signal failure. Cause: docs/qa/autonomous-reaper-killpg-eperm-root-cause-2026-10-16.md
      try:
        _runtime_attr(
          "_get_process_group_id",
          _get_process_group_id,
        )(pid)
      except ProcessLookupError:
        return False
      except OSError:
        pass
      raise RuntimeError(
        f"autonomous process-group signal failed: {exc}"
      ) from exc
    except OSError as exc:
      # Surface other OS-level signal failures through the RuntimeError
      # contract that every reaper/cancel call site already treats as a
      # recorded cleanup failure, instead of letting an OSError escape and
      # kill the reaper task with the run stuck in "running".
      raise RuntimeError(
        f"autonomous process-group signal failed: {exc}"
      ) from exc
    if signal_number == signal.SIGKILL:
      record.process_group_kill_delivered = True
    return True

  async def _terminate_owned_process(self, record: AutonomousTask | None) -> None:
    self._close_owner_lifeline(record)
    proc = None if record is None else record.proc
    if proc is None:
      return
    if proc.returncode is None:
      if record is not None and record.process_group_id is not None:
        self._signal_owned_process_group(record, signal.SIGTERM)
      else:
        try:
          proc.terminate()
        except ProcessLookupError:
          return
      asyncio_module = _asyncio_module()
      try:
        await asyncio_module.wait_for(
          proc.wait(),
          timeout=_runtime_attr("_SPAWN_CLEANUP_GRACE_SEC", _SPAWN_CLEANUP_GRACE_SEC),
        )
      except asyncio_module.TimeoutError:
        if record is not None and record.process_group_id is not None:
          self._signal_owned_process_group(record, signal.SIGKILL)
        else:
          try:
            proc.kill()
          except ProcessLookupError:
            pass
        try:
          await asyncio_module.wait_for(
            proc.wait(),
            timeout=_runtime_attr(
              "_SPAWN_CLEANUP_GRACE_SEC",
              _SPAWN_CLEANUP_GRACE_SEC,
            ),
          )
        except asyncio_module.TimeoutError as exc:
          raise RuntimeError(
            "autonomous process did not exit after final cleanup signal"
          ) from exc

  async def _spawn_owned_process(
    self,
    record: AutonomousTask,
    spawn_coro,
  ) -> None:
    asyncio_module = _asyncio_module()
    spawn_task = asyncio_module.create_task(spawn_coro)
    try:
      record.proc = await asyncio_module.shield(spawn_task)
    except asyncio_module.CancelledError:
      record.proc = await spawn_task
      self._claim_owned_process_group(record)
      raise
    self._claim_owned_process_group(record)

  async def _cleanup_uncommitted_start(
    self,
    *,
    task_id: str,
    record: AutonomousTask | None,
    log_handle: Any | None,
    event_channel_child: AutonomousEventChannelChild | None,
    approval_channel_child: AutonomousApprovalChannelChild | None,
  ) -> None:
    self._tasks.pop(task_id, None)
    if event_channel_child is not None:
      event_channel_child.close()
    if approval_channel_child is not None:
      approval_channel_child.close()
    try:
      await self._terminate_owned_process(record)
    finally:
      if record is not None:
        release_claim_broker(record)
      if record is not None and record.event_channel is not None:
        record.event_channel.close()
      if record is not None and record.approval_channel is not None:
        record.approval_channel.close()
        record.approval_channel = None
      if record is not None and record.event_channel_task is not None:
        await _asyncio_module().gather(
          record.event_channel_task,
          return_exceptions=True,
        )
      if log_handle is not None:
        log_handle.close()
      if record is not None:
        record.log_handle = None
        await self._release_slot(record)
        await self._expire_autonomous_gateway_session(record)
      else:
        await self._release_slot()
      if record is not None and record.tool_result_spill_dir is not None:
        self._remove_registered_tool_result_spill_dir(
          task_id,
          record.tool_result_spill_dir,
        )
      # Only a row this start inserted is its own: a refused INSERT means the
      # task id already names another run's row, which stays.
      if record is not None and record.run_row_inserted:
        self._delete_task_manifest(task_id)
      events_path = self._log_dir / f"{task_id}.events.jsonl"
      if events_path.exists():
        try:
          events_path.unlink()
          fsync_owned_file_directory(events_path)
        except OSError:
          _LOGGER.warning(
            "Failed to remove orphan autonomous events file for %s",
            task_id,
            exc_info=True,
          )

  def _signed_launch_envelope(
    self,
    record: AutonomousTask,
    *,
    credential_handle: CredentialHandle,
    session_log_authority: AutonomousSessionLogAuthority,
    activation_load_records: tuple[dict[str, Any], ...] = (),
    activation_run_chain: tuple[str, ...] = (),
  ) -> str:
    if record.event_channel is None:
      raise RuntimeError(
        "autonomous launch envelope requires an owned event channel"
      )
    authority = getattr(
      self,
      "_claim_signing_authority",
      None,
    )
    if type(authority) is not GatewayClaimSigningAuthority:
      raise RuntimeError(
        "autonomous dispatch requires installed claim-signing authority"
      )
    tenant_id = str(getattr(self, "_tenant_id", "") or "").strip()
    if not tenant_id:
      raise RuntimeError(
        "tenant_id is required for autonomous session authority"
      )
    capability_bind = record.capability_bind
    if capability_bind is None:
      raise RuntimeError(
        "autonomous launch envelope requires a capability binding"
      )
    if type(session_log_authority) is not AutonomousSessionLogAuthority:
      raise TypeError(
        "autonomous launch envelope requires exact session-log authority"
      )
    if (
      type(credential_handle) is not CredentialHandle
      or credential_handle.handle_id
      != capability_bind.credential_ref
      or credential_handle.principal
      != capability_bind.credential_principal
      or credential_handle.tenant_id != tenant_id
      or credential_handle.provider != capability_bind.provider
      or (
        credential_handle.principal == "user"
        and credential_handle.actor_id
        != (record.owner_user_id or record.user_id)
      )
      or (
        credential_handle.principal == "service"
        and credential_handle.actor_id is not None
      )
    ):
      raise RuntimeError(
        "autonomous session authority requires the exact selected "
        "credential handle"
      )
    created_at = int(record.started_at)
    session_authority = AutonomousSessionAuthority.ordinary(
      OrdinaryAutonomousSessionAuthority(
        session_id=record.task_id,
        tenant_id=tenant_id,
        user_id=record.owner_user_id or record.user_id,
        owner_user_id=record.owner_user_id or record.user_id,
        created_at=created_at,
        expires_at=(
          created_at + resolve_ttl_seconds(
            self._ttl_resolver or default_ttl_resolver,
            record.owner_user_id or record.user_id,
            AUTONOMOUS_SESSION_AUTHORITY_TTL,
            _AUTONOMOUS_SESSION_AUTHORITY_TTL_SECONDS,
          )
        ),
        user_email=record.user_email,
        risk_user_id=record.risk_user_id,
        role=record.role,
        capabilities=tuple(sorted(record.capabilities)),
        kind="chat",
        channel=autonomous_child_channel(record),
        purpose=AUTONOMOUS_RUNTIME_SESSION_PURPOSE,
        raw_user_id=record.raw_user_id,
        user_slug=record.user_slug,
        user_aliases=tuple(record.user_aliases),
        identity_status=record.identity_status,
        schema_version=DEFAULT_SCHEMA_VERSION,
        is_public=False,
        allow_service_for_interactive=False,
        auth_provider=capability_bind.provider,
        credential_handle=credential_handle,
      ),
      dispatch_scope=(
        AutonomousDispatchScope.from_mapping(record.dispatch_scope)
        if record.dispatch_scope is not None
        else None
      ),
    )
    record.session_log_authority = session_log_authority
    workload = AutonomousLaunchWorkload(
      profile=record.profile,
      mode="run_once" if record.mode == "once" else record.mode,
      task=record.task,
      skill=record.skill,
      pack=record.pack,
      context=record.context,
      objective=record.objective,
      ticker=record.ticker,
      research_file_id=record.research_file_id,
      dev_mode=False,
      deliver=record.deliver,
      admitted_skill_execution_limits=(
        record.admitted_skill_execution_limits
      ),
      session_log_authority=session_log_authority,
      approval_continuation=record.launch_approval_continuation,
      input_continuation=record.launch_input_continuation,
      approval_settings=record.launch_approval_settings,
      # An unadmitted root carries its start's answer; an admitted one carries
      # its grant in the admitted context.
      tool_answer=(
        tool_answer_record(record.launch_tool_answer)
        if record.admitted_context is None and record.launch_tool_answer is not None
        else None
      ),
    )
    control_authority = record.control_authority
    if type(control_authority) is not AutonomousControlAuthority:
      raise RuntimeError(
        "autonomous launch envelope requires exact control authority"
      )
    return authority.sign_autonomous_launch_envelope(
      task_id=record.task_id,
      control_run_id=record.control_run_id,
      owner_user_id=record.owner_user_id or record.user_id,
      channel_id=record.event_channel.channel_id,
      bind=capability_bind,
      workload=workload,
      control_authority=control_authority,
      session_authority=session_authority,
      admitted_context=record.admitted_context,
      tool_authority=record.tool_authority,
      selection_provenance=record.selection_provenance,
      run_attribution=(
        dict(record.run_attribution) if record.run_attribution else None
      ),
      job_id=record.job_id,
      activation_load_records=activation_load_records,
      activation_run_chain=activation_run_chain,
    )

  def _prepare_session_log_and_continuations(
    self,
    *,
    record: AutonomousTask,
    provider: str,
    approval_continuation: dict[str, Any] | None,
    input_continuation: dict[str, Any] | None,
  ) -> tuple[
    PreparedAutonomousSessionLog,
    dict[str, Any] | None,
    dict[str, Any] | None,
  ]:
    """Prepare session-log authority and rebase continuation paths onto the current root."""
    os_module = _runtime_attr("os", os)
    session_log_base_dir = str(
      os_module.environ.get("AGENT_SESSION_LOG_BASE_DIR", "") or ""
    ).strip()
    if not session_log_base_dir:
      raise RuntimeError(
        "AGENT_SESSION_LOG_BASE_DIR is required for autonomous launch"
      )
    tenant_id = str(getattr(self, "_tenant_id", "") or "").strip()
    if not tenant_id:
      raise RuntimeError(
        "tenant_id is required for autonomous session-log authority"
      )
    prepared_session_log = prepare_autonomous_session_log(
      base_dir=session_log_base_dir,
      layout=resolve_agent_session_log_layout(os_module.environ),
      tenant=tenant_id,
      owner=record.owner_user_id or record.user_id,
      workload_profile=record.profile,
      provider=provider,
      provider_session_epoch=(
        os_module.environ.get("OPENAI_SESSION_EPOCH")
        if provider == "openai"
        else None
      ),
      now_iso=lambda: datetime.now(timezone.utc).isoformat(),
    )
    continuation_log_path = (
      approval_continuation.get("session_log_path")
      if approval_continuation is not None else None
    )
    if (
      type(continuation_log_path) is str
      and prepared_session_log.authority.layout == SESSION_LOG_LAYOUT_V2
    ):
      rebased_log_path = rebase_v2_session_log_path(
        continuation_log_path,
        base_path=prepared_session_log.authority.base_path,
      )
      if rebased_log_path != continuation_log_path:
        if Path(rebased_log_path).parent != Path(
          str(prepared_session_log.authority.root_path)
        ):
          from .approval_store import ApprovalExecutableBindingError

          raise ApprovalExecutableBindingError("call_identity_mismatch")
        assert approval_continuation is not None
        approval_continuation = {
          **approval_continuation,
          "session_log_path": rebased_log_path,
        }
        record.launch_approval_continuation = approval_continuation
    if input_continuation is not None:
      rebased_input_log = rebase_v2_session_log_path(
        input_continuation["session_log_path"],
        base_path=prepared_session_log.authority.base_path,
      )
      if Path(rebased_input_log).parent != Path(str(prepared_session_log.authority.root_path)):
        raise ValueError("not_restorable: input continuation outside session-log root")
      input_continuation = {**input_continuation, "session_log_path": rebased_input_log}
      record.launch_input_continuation = input_continuation
    return prepared_session_log, approval_continuation, input_continuation

  def _reserve_launch_row(
    self,
    *,
    owner_user_id: str,
    record: AutonomousTask,
    control_run_id: str,
    launch_cause: LaunchCause | None,
    approval_continuation: dict[str, Any] | None,
    launch_job_id: JobId | None,
  ) -> int:
    """Resolve the launch cause and atomically reserve the launch + starting run row."""
    resolved_cause = launch_cause
    if resolved_cause is None:
      if approval_continuation is not None:
        resolved_cause = LaunchCause.approval(str(approval_continuation["approval_id"]))
      elif launch_job_id is not None:
        resolved_cause = LaunchCause.job_attempt(control_run_id)
      else:
        resolved_cause = LaunchCause.direct()
    reservation = self._run_store.reserve_launch(
      owner_user_id,
      self._manifest_payload(record),
      resolved_cause,
      writer_epoch=record.writer_epoch,
      took_over=record.took_over,
    )
    if isinstance(reservation, AlreadyLaunched):
      record.tool_result_spill_dir = None
      if reservation.conflict == "run_id":
        raise DuplicateControlRunId(control_run_id)
      raise LaunchCauseAlreadyReserved(reservation.launch, resolved_cause)
    record.run_row_inserted = True
    self._tasks[record.task_id] = record
    return reservation.launch_id

  async def _handoff_credentials_and_finish(
    self,
    *,
    task_id: str,
    launch_id: int,
    record: AutonomousTask,
    credential_stdin: Any,
    credential_handoff_payload: bytes,
    approval_continuation: dict[str, Any] | None,
    approval_claim_token: str | None,
  ) -> dict[str, Any]:
    """Execute launch steps 3b-7: optional approval claim, begin_handoff, write/drain/close, finish/fail."""
    asyncio_module = _asyncio_module()
    time_module = _runtime_attr("time", time)

    async def _close_credential_stdin() -> None:
      try:
        credential_stdin.close()
      except Exception:
        pass
      wait_closed = getattr(credential_stdin, "wait_closed", None)
      if callable(wait_closed):
        try:
          res = wait_closed()
          if inspect.isawaitable(res):
            await res
        except Exception:
          pass

    async def _fail_handoff_and_reap(error_text: str) -> None:
      try:
        self._run_store.fail_handoff(launch_id)
      finally:
        await _close_credential_stdin()
        await self.stop_run(record, "handoff_failed", error=error_text)
        if record.reaper_task is None:
          record.reaper_task = asyncio_module.create_task(self._reap(task_id))
        record.launch_ready.set()
        try:
          await asyncio_module.wait_for(
            asyncio_module.shield(record.reaper_task),
            timeout=_SPAWN_CLEANUP_GRACE_SEC,
          )
        except (asyncio.TimeoutError, Exception):
          pass
        if (
          record.tool_result_spill_dir is not None
          and (record.proc is None or record.proc.returncode is not None)
        ):
          self._remove_registered_tool_result_spill_dir(
            task_id,
            record.tool_result_spill_dir,
          )
          record.tool_result_spill_dir = None

    if approval_continuation is not None:
      # The child is spawned but holds no credential, so it cannot run its
      # approved call before this claim commits; a failure up to here
      # leaves the call unclaimed and its decision redeliverable.
      from .control_plane.autonomous_approval_delivery import (
        claim_continued_executable_attempt,
      )

      try:
        await claim_continued_executable_attempt(
          store=self._approval_store,
          continuation=approval_continuation,
          claim_token=approval_claim_token,
        )
      except BaseException:
        await _close_credential_stdin()
        raise

    try:
      handoff_res = self._run_store.begin_handoff(launch_id)
    except BaseException as exc:
      current_after_begin = self._run_store.launch_by_id(launch_id)
      if current_after_begin is not None and current_after_begin.phase == "handing":
        await _fail_handoff_and_reap(
          f"Autonomous launch begin_handoff commit status unknown: {exc}"
        )
      else:
        await _close_credential_stdin()
      raise

    if isinstance(handoff_res, Lost):
      await _close_credential_stdin()
      current_lost = handoff_res.current
      if current_lost is not None and current_lost.phase == "aborted":
        if current_lost.abort_reason == "cancelled":
          record.state = "killed"
          record.error = record.error or "Process terminated by user"
          record.completed_at = time_module.time()
          raise NamedRefusal(
            "run_cancelled",
            "Autonomous run was cancelled during launch.",
            transport="internal",
          )
        if current_lost.abort_reason == "shutdown":
          record.state = "killed"
          record.error = record.error or "Process terminated during gateway shutdown"
          record.completed_at = time_module.time()
          raise NamedRefusal(
            "run_cancelled",
            "Autonomous run was cancelled during gateway shutdown.",
            transport="internal",
          )
      raise RuntimeError(f"autonomous launch handoff lost race: {current_lost}")

    try:
      credential_stdin.write(credential_handoff_payload)
      await credential_stdin.drain()
      credential_stdin.close()
      wait_closed = getattr(credential_stdin, "wait_closed", None)
      if callable(wait_closed):
        res = wait_closed()
        if inspect.isawaitable(res):
          await res
    except BaseException as exc:
      await _fail_handoff_and_reap(f"Autonomous credential handoff failed: {exc}")
      raise

    if getattr(record.proc, "returncode", None) is not None:
      await _fail_handoff_and_reap("Autonomous child exited during credential handoff")
      raise RuntimeError("autonomous child exited during credential handoff")

    record.state = "running"
    try:
      finish_res = self._run_store.finish_handoff(
        launch_id,
        self._manifest_payload(record),
      )
    except BaseException as exc:
      record.state = "starting"
      await _fail_handoff_and_reap(f"Autonomous launch finish_handoff failed: {exc}")
      raise
    if isinstance(finish_res, Lost):
      record.state = "starting"
      await _fail_handoff_and_reap("Autonomous launch finish_handoff lost race")
      raise RuntimeError("failed to commit running autonomous task manifest")
    record.reaper_task = asyncio_module.create_task(self._reap(task_id))
    record.launch_ready.set()
    await self._publish_run_state(record, "running")
    return self._start_payload(record)

  async def _finalize_start_attempt(
    self,
    *,
    task_id: str,
    launch_id: int | None,
    abort_reason: str,
    record: AutonomousTask | None,
    log_handle: Any | None,
    event_channel_parent: Any | None,
    event_channel_child: AutonomousEventChannelChild | None,
    approval_channel_child: AutonomousApprovalChannelChild | None,
    owned_fds: tuple[int, ...],
    prepared_session_log: PreparedAutonomousSessionLog | None,
    created_run_files: list[tuple[Path, int, int]],
  ) -> None:
    """Abort/cleanup on pre-handoff failure; preserve everything once delivered or unknown."""
    current_launch: StoredLaunch | None = None
    should_cleanup = False
    launch_read_failed = False
    try:
      if launch_id is None:
        should_cleanup = True
      else:
        try:
          current_launch = self._run_store.launch_by_id(launch_id)
          if current_launch is not None and current_launch.phase == "reserved":
            self._run_store.abort_launch(launch_id, reason=abort_reason)
            current_launch = self._run_store.launch_by_id(launch_id)
        except Exception:
          launch_read_failed = True
          raise
        should_cleanup = (
          current_launch is not None and current_launch.phase == "aborted"
        )
      if should_cleanup:
        if record is not None and record.state == "starting":
          if current_launch is not None and current_launch.abort_reason == "cancelled":
            record.state = "killed"
            record.error = record.error or "Process terminated by user"
          elif current_launch is not None and current_launch.abort_reason == "shutdown":
            record.state = "killed"
            record.error = record.error or "Process terminated during gateway shutdown"
          else:
            record.state = "failed"
          if record.completed_at is None:
            record.completed_at = _runtime_attr("time", time).time()
        await self._await_cleanup(
          self._cleanup_uncommitted_start(
            task_id=task_id,
            record=record,
            log_handle=log_handle,
            event_channel_child=event_channel_child,
            approval_channel_child=approval_channel_child,
          )
        )
        if record is None and event_channel_parent is not None:
          event_channel_parent.close()
    finally:
      if not should_cleanup and launch_read_failed:
        if record is not None and record.proc is None:
          await self._await_cleanup(
            self._cleanup_uncommitted_start(
              task_id=task_id,
              record=record,
              log_handle=log_handle,
              event_channel_child=event_channel_child,
              approval_channel_child=approval_channel_child,
            )
          )
        else:
          if log_handle is not None:
            try:
              log_handle.close()
            except Exception:
              pass
          if event_channel_child is not None:
            event_channel_child.close()
          if approval_channel_child is not None:
            approval_channel_child.close()
      if record is not None:
        record.launch_ready.set()
      for owned_fd in owned_fds:
        if owned_fd >= 0:
          try:
            os.close(owned_fd)
          except OSError:
            pass
      if prepared_session_log is not None:
        try:
          prepared_session_log.close()
        except OSError:
          pass
      if not should_cleanup and not launch_read_failed:
        if event_channel_child is not None:
          event_channel_child.close()
        if approval_channel_child is not None:
          approval_channel_child.close()
    if should_cleanup:
      all_unlinked = True
      for created_path, created_device, created_inode in reversed(
        created_run_files
      ):
        try:
          unlink_created_owned_file(
            created_path,
            device=created_device,
            inode=created_inode,
          )
        except OSError:
          all_unlinked = False
          _LOGGER.warning(
            "Failed to remove created run file %s",
            created_path,
            exc_info=True,
          )
      events_path = self._log_dir / f"{task_id}.events.jsonl"
      spill_dir = (
        record.tool_result_spill_dir
        if record is not None and record.tool_result_spill_dir is not None
        else None
      )
      if events_path.exists() or (spill_dir is not None and Path(spill_dir).exists()):
        all_unlinked = False
      if (
        all_unlinked
        and launch_id is not None
        and current_launch is not None
        and current_launch.phase == "aborted"
      ):
        self._run_store.mark_launch_cleaned(launch_id)

  @_with_supplied_control_run_reservation
  async def start(
    self,
    *,
    profile: str,
    mode: str,
    user_id: str,
    user_email: str | None,
    role: str,
    owner_user_id: str | None = None,
    user_slug: str | None = None,
    risk_user_id: int | None = None,
    user_aliases: list[str] | tuple[str, ...] | None = None,
    identity_status: str | None = None,
    capabilities: Iterable[str] | None = None,
    control_run_id: str | None = None,
    task: str | None = None,
    skill: str | None = None,
    pack: str | None = None,
    deliver: bool = True,
    context: str | None = None,
    objective: str | None = None,
    run_attribution: dict[str, str] | None = None,
    ticker: str | None = None,
    research_file_id: int | None = None,
    dispatch_start_decision_id: int | None = None,
    channel: str | None = None,
    dispatch_scope: dict[str, Any] | None = None,
    resumed_from: str | None = None,
    schedule_id: str | None = None,
    schedule_name: str | None = None,
    parent: ParentContext | None = None,
    model_preset: str | None = None,
    approval_continuation: dict[str, Any] | None = None,
    inherited_approval_continuations: Mapping[str, dict[str, Any]] | None = None,
    input_continuation: dict[str, Any] | None = None,
    approval_claim_token: str | None = None,
    job_id: JobId | None = None,
    launch_facts: LaunchFacts | None = None,
    tool_rules: ToolRulesDocument | None = None,
    commercial_work_start: Any = None,
    inherited_commercial_billing_mode: Literal["unmetered", "byok", "metered"] | None = None,
    launch_cause: LaunchCause | None = None,
  ) -> dict[str, Any]:
    with self._admission_lease():
      in_flight_at_start = await self._reserve_slot()
    task_id = self._next_task_id()
    in_flight_task_ids: set[str] | None = getattr(self, "_in_flight_launch_task_ids", None)
    if in_flight_task_ids is None:
      in_flight_task_ids = set()
      self._in_flight_launch_task_ids = in_flight_task_ids
    in_flight_task_ids.add(task_id)
    log_handle = None
    record: AutonomousTask | None = None
    event_channel_parent = None
    event_channel_child: AutonomousEventChannelChild | None = None
    approval_channel_child: AutonomousApprovalChannelChild | None = None
    claim_broker_child_fd = -1
    approval_channel_child_fd = -1
    prepared_session_log: PreparedAutonomousSessionLog | None = None
    owner_lifeline_read_fd = -1
    owner_lifeline_write_fd = -1
    owner_lease_fd = -1
    created_run_files: list[tuple[Path, int, int]] = []
    launch_id: int | None = None
    abort_reason: str = "start_failed"
    try:
      authority = getattr(
        self,
        "_claim_signing_authority",
        None,
      )
      if type(authority) is not GatewayClaimSigningAuthority:
        raise RuntimeError(
          "autonomous dispatch requires installed claim-signing authority"
        )
      # The reservation decorator parsed a supplied id to its canonical form.
      if control_run_id is None:
        control_run_id = task_id
      raw_user_id = str(user_id or "").strip()
      if not raw_user_id:
        raise ValueError("user_id is required")
      self._start_launch_prewarm(
        launch_facts.ticker if launch_facts is not None and launch_facts.ticker else ticker,
      )
      # The launch edge's identity facts, carried to the binding resolver; only
      # an edge that supplied no owner resolves one here.
      launch_identity = (
        _launch_identity_payload(
          raw_user_id=raw_user_id,
          user_email=user_email,
          owner_user_id=owner_user_id,
          user_slug=user_slug,
          risk_user_id=risk_user_id,
          user_aliases=user_aliases,
          identity_status=identity_status,
        )
        if str(owner_user_id or "").strip()
        else _start_identity_payload(
          identity_resolver=self._identity_resolver,
          raw_user_id=raw_user_id,
          user_email=user_email,
          user_slug=user_slug,
          risk_user_id=risk_user_id,
          user_aliases=user_aliases,
          identity_status=identity_status,
        )
      )
      launch_owner_user_id = str(launch_identity["owner_user_id"])
      normalized_dispatch_scope = _normalize_dispatch_scope(dispatch_scope)
      if dispatch_scope is not None and normalized_dispatch_scope is None:
        raise ValueError("dispatch_scope must be a redacted portfolio dispatch scope")
      normalized_research_file_id = research_file_id
      normalize_profile = _runtime_attr(
        "normalize_autonomous_profile",
        normalize_autonomous_profile,
      )
      normalized_profile = normalize_profile(profile)
      raw_mode = mode.strip().lower()
      if raw_mode == "once":
        normalized_mode = "once"
      elif raw_mode == "task":
        normalized_mode = "task"
      elif raw_mode == "skill":
        normalized_mode = "skill"
      elif raw_mode == "pack":
        normalized_mode = "pack"
      else:
        raise ValueError("mode must be once, task, skill, or pack")
      normalized_skill = (
        skill.strip() if isinstance(skill, str) and skill.strip() else None
      )
      if pack is not None and not isinstance(pack, str):
        raise ValueError("pack must be a string")
      normalized_pack = (
        pack.strip() if isinstance(pack, str) and pack.strip() else None
      )
      if not isinstance(deliver, bool):
        raise ValueError("deliver must be a bool")
      normalized_deliver = deliver
      normalized_channel = (
        channel.strip().lower()
        if isinstance(channel, str) and channel.strip()
        else None
      )
      normalized_resumed_from = (
        resumed_from.strip()
        if isinstance(resumed_from, str) and resumed_from.strip()
        else None
      )
      normalized_schedule_id = (
        schedule_id.strip()
        if isinstance(schedule_id, str) and schedule_id.strip()
        else None
      )
      if normalized_resumed_from is not None and normalized_schedule_id is not None:
        raise ValueError("autonomous launch cannot be both a resume and a schedule fire")
      if normalized_resumed_from is not None and tool_rules is not None:
        raise ValueError("a resumed autonomous launch carries its source's tool rules, not its own")
      resumed_record = None
      activation_load_records: tuple[dict[str, Any], ...] = ()
      activation_run_chain: tuple[str, ...] = ()
      # A successor is the same job's execution: it inherits the job identity
      # and the instruction its predecessor was launched with, as it inherits
      # pack and delivery.
      launch_job_id = job_id
      launch_objective = objective
      if normalized_resumed_from is not None:
        resumed_record = self._find_by_control_run_id(normalized_resumed_from)
        if resumed_record is None:
          raise ValueError(
            f"Unknown resumed_from control_run_id: {normalized_resumed_from}"
          )
        if (
          resumed_record.owner_user_id or resumed_record.user_id
        ) != launch_owner_user_id:
          raise PermissionError("resumed autonomous run owner does not match launch owner")
        self._require_resume_admission(resumed_record)
        # Replay before allocating the successor: unreadable history refuses
        # the resume instead of launching a child with fewer grants.
        def resumed_from_of(control_run_id: str) -> str | None:
          predecessor = self._find_by_control_run_id(control_run_id)
          if predecessor is None:
            raise ValueError(f"Unknown replay predecessor: {control_run_id}")
          return predecessor.resumed_from

        # Each row keeps the party that loaded it and its place in the run chain
        # (A38 D7), so the resumed child's folds split the envelope by party and a
        # cold-rebuilt fork applies its launch cut point to it.
        activation_load_records = tuple(
          {
            "party": load.party,
            "control_run_id": load.control_run_id,
            "load_seq": load.load_seq,
            "record": load.record.to_json(),
          }
          for load in loads_for_replay(
            self._run_store,
            resumed_record.control_run_id,
            resumed_from_of=resumed_from_of,
          )
        )
        # The chain itself, oldest run first, so a fork's cut places a run that
        # loaded nothing; it is walked as the rows were, never read off them.
        activation_run_chain = run_chain_of(
          resumed_record.control_run_id, resumed_from_of=resumed_from_of,
        )
        normalized_pack = resumed_record.pack
        normalized_deliver = resumed_record.deliver
        launch_job_id = resumed_record.job_id
        launch_objective = resumed_record.objective
      # A launch's tool rules are the document an entry (the control door, a
      # schedule, a job brief) parsed with the tool-availability owner; a
      # successor carries its source's. Launch admission hands them to the
      # tool-availability owner as the launch layer.
      launch_tool_rules = (
        resumed_record.launch_tool_rules if resumed_record is not None else tool_rules
      )

      # The parent owns the approval settings snapshot: a first launch takes the
      # live operator values, a successor copies its source's persisted record,
      # and nothing the child reported is read. A successor of a run that
      # predates the pin cannot continue an approved call under an unrecorded
      # policy, so an approval resume is refused by name rather than pinned afresh.
      # A plain resume of such a run is a new launch at the operator's request:
      # the source never had a pin and read the settings live, so a fresh
      # snapshot keeps its behaviour, and refusing would break resume for every
      # historical run. The widening risk is the approval resume's alone.
      if resumed_record is None:
        launch_approval_settings = current_approval_settings().record()
      elif resumed_record.launch_approval_settings is not None:
        try:
          launch_approval_settings = ApprovalSettings.from_record(
            resumed_record.launch_approval_settings
          ).record()
        except RunSettingsError as exc:
          raise ApprovalSettingsPinError(
            f"Run {normalized_resumed_from} carries invalid approval settings "
            f"({exc}); re-run it from the start."
          ) from exc
      elif approval_continuation is None and input_continuation is None:
        launch_approval_settings = current_approval_settings().record()
      else:
        raise ApprovalSettingsPinError(
          f"Run {normalized_resumed_from} cannot continue its approved call: "
          "its park predates the approval-settings pin, so no launch policy "
          "was recorded. Re-run it from the start."
        )
      # A continuation re-executes a call captured under its source's answer;
      # an unadmitted source that recorded none cannot continue. (An admitted
      # run started before answers were recorded carries its grant instead.)
      if (
        resumed_record is not None
        and (approval_continuation is not None or input_continuation is not None)
        and resumed_record.admitted_context is None
        and resumed_record.launch_tool_answer is None
      ):
        raise ToolAnswerPinError(
          "tool_answer_unpinned",
          f"Run {normalized_resumed_from} parked before its tool answer was "
          "recorded; start the run again.",
        )

      normalized_context = context.strip() if isinstance(context, str) and context.strip() else None
      # Only the short direct-skill convenience path repeats signed text on
      # argv. External, scheduled and resumed launches use the file alone.
      argv_repeats_signed_text = (
        normalized_mode == "skill"
        and parent is None
        and channel is None
        and normalized_schedule_id is None
        and resumed_record is None
      )
      cmd = self._build_cmd(
        profile=normalized_profile,
        mode=normalized_mode,
        task=task,
        skill=normalized_skill,
        pack=normalized_pack,
        deliver=normalized_deliver,
        context=normalized_context if argv_repeats_signed_text else None,
        objective=launch_objective if argv_repeats_signed_text else None,
        ticker=ticker,
        research_file_id=normalized_research_file_id,
      )
      skill_admission_policy = (
        None
        if resumed_record is not None
        else self._resolve_initial_skill_admission_policy(
          mode=normalized_mode,
          skill=normalized_skill,
        )
      )
      skill_resume_allowed = (
        resumed_record.skill_resume_allowed
        if resumed_record is not None
        else (
          skill_admission_policy.skill_resume_allowed
          if skill_admission_policy is not None
          else False
        )
      )
      admitted_skill_execution_limits = (
        resumed_record.admitted_skill_execution_limits
        if resumed_record is not None
        else (
          skill_admission_policy.execution_limits
          if skill_admission_policy is not None
          else None
        )
      )
      os_module = _runtime_attr("os", os)

      normalized_capabilities = normalize_session_capabilities(capabilities)
      binding_source = "start"
      binding_run_mode = "autonomous"
      required_bind = None
      if normalized_resumed_from is not None:
        binding_source = "resume"
        assert resumed_record is not None
        required_bind = resumed_record.capability_bind
        if required_bind is None:
          raise RuntimeError(
            "resumed autonomous run has no persisted capability binding"
          )
        binding_run_mode = required_bind.run_mode
      elif normalized_schedule_id is not None:
        binding_source = "schedule"
        binding_run_mode = "cron"

      admitted_launch_facts = _launch_facts_for_start(
        launch_facts,
        resumed_record=resumed_record,
        ticker=canonicalize_ticker(ticker) if isinstance(ticker, str) and ticker.strip() else None,
        research_file_id=normalized_research_file_id,
        dispatch_scope=normalized_dispatch_scope,
      )
      capability_binding = await resolve_autonomous_capability_binding(
        self._autonomous_capability_binding_resolver,
        AutonomousCapabilityBindingRequest(
          job_id=job_id,
          task_id=task_id,
          control_run_id=control_run_id,
          owner_user_id=launch_owner_user_id,
          raw_user_id=raw_user_id,
          user_email=user_email,
          profile=normalized_profile,
          mode=normalized_mode,
          skill=normalized_skill,
          channel=normalized_channel,
          source=binding_source,
          run_mode=binding_run_mode,
          required_bind=required_bind,
          parent=parent if resumed_record is None else None,
          # A frozen resume bind never reselects (design §6.4).
          model_preset=model_preset if required_bind is None else None,
          task=(
            context.strip()
            if normalized_mode == "skill" and isinstance(context, str) and context.strip()
            else task.strip() if isinstance(task, str) and task.strip() else None
          ),
          ticker=canonicalize_ticker(ticker) if isinstance(ticker, str) and ticker.strip() else None,
          research_file_id=normalized_research_file_id,
          env_names=frozenset(filter_child_environment(
            os_module.environ, purpose=AUTONOMOUS_CHILD_ENVIRONMENT,
          )),
          role=role,
          user_slug=launch_identity["user_slug"],
          risk_user_id=int(launch_identity["risk_user_id"]),
          user_aliases=tuple(launch_identity["user_aliases"]),
          identity_status=str(launch_identity["identity_status"]),
          capabilities=normalized_capabilities,
          launch_facts=admitted_launch_facts,
          tool_rules=launch_tool_rules,
          resumed_tool_state=(
            ResumedToolState(
              admitted=resumed_record.admitted_context is not None,
              tool_answer=resumed_record.launch_tool_answer,
              continuation=approval_continuation is not None or input_continuation is not None,
            )
            if resumed_record is not None else None
          ),
          pack=normalized_pack,
        ),
      )
      child_identity = None
      # The tool-availability answer this run was started on: an admission's, or
      # for an unadmitted root the one asked at the start; a successor carries its
      # source's unless the resume asked afresh.
      launch_tool_answer: ToolAnswer | None
      if resumed_record is not None:
        admitted_context = resumed_record.admitted_context
        tool_authority = resumed_record.tool_authority
        selection_provenance = resumed_record.selection_provenance
        launch_tool_answer = (
          capability_binding.tool_answer
          if capability_binding.tool_answer is not None
          else resumed_record.launch_tool_answer
        )
      else:
        admitted = capability_binding.admitted
        admitted_context = admitted.wire if admitted is not None else None
        tool_authority = admitted.tool_authority if admitted is not None else None
        child_identity = admitted.identity if admitted is not None else None
        launch_tool_answer = (
          admitted.tool_answer if admitted is not None else capability_binding.tool_answer
        )
        # Root launches have no admitted wire, but still persist their own
        # captured provenance. A parentless root reads the registry's policy.
        selection_provenance = (
          admitted.wire.selection_provenance
          if admitted is not None
          else parent.selection_provenance if parent is not None
          else default_root_provenance(self.selection_policy)
        )
      if child_identity is not None:
        # ``admit`` bound the child's identity to its tenant; the record and the
        # session authority it seals carry that identity.
        normalized_role = child_identity.role
        normalized_owner_user_id = child_identity.user_id
        normalized_raw_user_id = child_identity.raw_user_id
        normalized_user_email = child_identity.user_email
        normalized_user_slug = child_identity.user_slug
        normalized_risk_user_id = child_identity.risk_user_id
        normalized_identity_status = child_identity.identity_status
        aliases = list(child_identity.user_aliases)
      else:
        normalized_role = require_exact_role(role)
        normalized_owner_user_id = launch_owner_user_id
        normalized_raw_user_id = raw_user_id
        normalized_user_email = user_email
        normalized_user_slug = launch_identity["user_slug"]
        normalized_risk_user_id = int(launch_identity["risk_user_id"])
        normalized_identity_status = str(launch_identity["identity_status"])
        aliases = list(launch_identity["user_aliases"])
      self._log_dir.mkdir(parents=True, exist_ok=True)
      canonical_log_dir = self._log_dir.resolve()
      log_path = canonical_log_dir / f"{task_id}.log"
      operator_inbox_path = (
        canonical_log_dir / f"{task_id}.operator-messages.jsonl"
      )
      events_path = canonical_log_dir / f"{task_id}.events.jsonl"
      approval_decisions_path = None
      owner_lease_path = (
        canonical_log_dir / f"{task_id}.owner-lease"
      )
      admission_identity = prepare_launch_nonce_store(
        launch_nonce_store_path(canonical_log_dir)
      )

      operator_fd, operator_stat = secure_create_owned_file(
        operator_inbox_path
      )
      created_run_files.append((
        operator_inbox_path,
        operator_stat.st_dev,
        operator_stat.st_ino,
      ))
      os_module.close(operator_fd)

      owner_lease_fd, owner_lease_stat = secure_create_owned_file(
        owner_lease_path
      )
      created_run_files.append((
        owner_lease_path,
        owner_lease_stat.st_dev,
        owner_lease_stat.st_ino,
      ))
      fcntl.flock(
        owner_lease_fd,
        fcntl.LOCK_EX | fcntl.LOCK_NB,
      )

      commercial_rt = self.app_state.commercial_gateway_runtime if self.app_state is not None else None
      parent_only_store_paths = self._parent_only_store_paths
      if commercial_rt is not None:
        commercial_store_path = (
          commercial_rt.consumption_store.path
          if commercial_rt.consumption_store is not None
          else commercial_rt.durability.outbox.path
        )
        parent_only_store_paths = tuple(dict.fromkeys((
          *parent_only_store_paths,
          str(Path(commercial_store_path).expanduser().resolve(strict=False)),
        )))
      control_authority = AutonomousControlAuthority(
        # A root without a file inbox must carry control_mode in LaunchFacts before admission.
        control_mode="file",
        admission_ledger_path=admission_identity.path,
        admission_ledger_device=admission_identity.device,
        admission_ledger_inode=admission_identity.inode,
        operator_inbox_path=str(operator_inbox_path),
        operator_inbox_device=operator_stat.st_dev,
        operator_inbox_inode=operator_stat.st_ino,
        parent_only_store_paths=parent_only_store_paths,
      )

      log_fd, log_stat = secure_create_owned_file(log_path)
      created_run_files.append((
        log_path,
        log_stat.st_dev,
        log_stat.st_ino,
      ))
      log_handle = os_module.fdopen(log_fd, "wb")
      event_channel_pair = create_autonomous_event_channel()
      event_channel_parent = event_channel_pair.parent
      event_channel_child = event_channel_pair.child
      (
        owner_lifeline_read_fd,
        owner_lifeline_write_fd,
      ) = _create_owner_lifeline()
      time_module = _runtime_attr("time", time)
      tool_result_spill_dir = self._expected_tool_result_spill_dir(task_id)
      owner_run_limit_at_start = self._owner_run_limit_resolver(
        normalized_owner_user_id,
        self.live_process_count_for_owner(normalized_owner_user_id),
      )
      record = AutonomousTask(
        task_id=task_id,
        control_run_id=control_run_id,
        session_id=task_id,
        channel_id=event_channel_parent.channel_id,
        user_id=normalized_owner_user_id,
        user_email=normalized_user_email,
        role=normalized_role,
        profile=normalized_profile,
        mode=normalized_mode,
        task=task.strip() if isinstance(task, str) and task.strip() else None,
        skill=normalized_skill,
        pack=normalized_pack,
        deliver=normalized_deliver,
        context=normalized_context,
        objective=launch_objective,
        ticker=canonicalize_ticker(ticker) if isinstance(ticker, str) and ticker.strip() else None,
        channel=normalized_channel,
        dev_mode=False,
        dispatch_scope=normalized_dispatch_scope,
        cmd=cmd,
        log_path=log_path,
        events_path=events_path,
        events_evidence_status="complete",
        operator_inbox_path=operator_inbox_path,
        approval_decisions_path=approval_decisions_path,
        control_authority=control_authority,
        owner_lease_path=owner_lease_path,
        owner_run_limit=owner_run_limit_at_start,
        owner_lease_device=owner_lease_stat.st_dev,
        owner_lease_inode=owner_lease_stat.st_ino,
        started_at=time_module.time(),
        skill_resume_allowed=skill_resume_allowed,
        admitted_skill_execution_limits=admitted_skill_execution_limits,
        research_file_id=normalized_research_file_id,
        dispatch_start_decision_id=dispatch_start_decision_id,
        autonomous_in_flight_at_start=in_flight_at_start,
        state="starting",
        log_handle=log_handle,
        slot_reserved=True,
        event_lines=[],
        event_channel=event_channel_parent,
        owner_lifeline_fd=owner_lifeline_write_fd,
        owner_user_id=normalized_owner_user_id,
        raw_user_id=normalized_raw_user_id,
        user_slug=normalized_user_slug,
        risk_user_id=normalized_risk_user_id,
        user_aliases=aliases,
        identity_status=normalized_identity_status,
        capabilities=normalized_capabilities,
        run_attribution=(
          normalize_run_attribution(run_attribution) if run_attribution is not None else None
        ),
        resumed_from=normalized_resumed_from,
        job_id=launch_job_id,
        schedule_id=normalized_schedule_id,
        schedule_name=schedule_name.strip() if isinstance(schedule_name, str) and schedule_name.strip() else None,
        tool_result_spill_dir=tool_result_spill_dir,
        capability_bind=capability_binding.bind,
        admitted_context=admitted_context,
        selection_provenance=selection_provenance,
        tool_authority=tool_authority,
        launch_approval_continuation=approval_continuation,
        launch_input_continuation=input_continuation,
        resumed_input_decision_id=(
          input_continuation["decision_id"] if input_continuation is not None else None
        ),
        launch_approval_claim_token=approval_claim_token,
        launch_approval_settings=launch_approval_settings,
        launch_tool_rules=launch_tool_rules,
        launch_tool_answer=launch_tool_answer,
        resumed_approval_id=(
          approval_continuation["approval_id"]
          if approval_continuation is not None else None
        ),
        launch_facts=admitted_launch_facts.ref_receipt(),
        writer_epoch=(
          None if self._handed_epoch is None else self._handed_epoch.writer_epoch
        ),
        took_over=None if self._handed_epoch is None else self._handed_epoch.took_over,
      )
      owner_lifeline_write_fd = -1
      if commercial_rt is not None:
        record.commercial_billing_mode = commercial_rt.record_autonomous_launch_start(
          control_run_id=record.control_run_id,
          task_id=record.task_id,
          session_id=record.session_id,
          work_start=commercial_work_start,
          inherited_billing_mode=inherited_commercial_billing_mode,
        )
      elif commercial_work_start is not None:
        record.commercial_billing_mode = commercial_work_start.authorization.billing_mode
      elif inherited_commercial_billing_mode is not None:
        record.commercial_billing_mode = inherited_commercial_billing_mode
      if inherited_approval_continuations:
        record.set_approval_continuations(inherited_approval_continuations)
      self._attach_manifest_tracking(record)
      asyncio_module = _asyncio_module()
      launch_id = self._reserve_launch_row(
        owner_user_id=normalized_owner_user_id,
        record=record,
        control_run_id=control_run_id,
        launch_cause=launch_cause,
        approval_continuation=approval_continuation,
        launch_job_id=launch_job_id,
      )
      # The events file is created only after the starting manifest is durable:
      # no live run may ever leave an events file with no sibling manifest.
      events_fd, events_stat = secure_create_owned_file(events_path)
      created_run_files.append((
        events_path,
        events_stat.st_dev,
        events_stat.st_ino,
      ))
      os_module.close(events_fd)
      fsync_owned_file_directory(events_path)
      record.events_device = events_stat.st_dev
      record.events_inode = events_stat.st_ino
      try:
        tool_result_spill_dir.mkdir(mode=0o700)
      except Exception as exc:
        raise RuntimeError(f"autonomous spill directory setup failed: {exc}") from exc

      (
        prepared_session_log,
        approval_continuation,
        input_continuation,
      ) = self._prepare_session_log_and_continuations(
        record=record,
        provider=capability_binding.bind.provider,
        approval_continuation=approval_continuation,
        input_continuation=input_continuation,
      )
      # Session-log authority is a launch input, registered by child_environment,
      # not an exception applied after the admitted environment projection.
      session_log_inputs = filter_child_environment(
        {
          "AGENT_SESSION_LOG_BASE_DIR": prepared_session_log.authority.base_path,
          SESSION_LOG_LAYOUT_ENV: prepared_session_log.authority.layout,
        },
        purpose=AUTONOMOUS_CHILD_ENVIRONMENT,
      )
      env = _positive_autonomous_child_env(
        ChainMap(session_log_inputs, os_module.environ),
        provider=capability_binding.bind.provider,
        profile=record.profile,
        deliver=record.deliver,
        env_projection=(
          admitted_context.env_projection + tuple(session_log_inputs)
          if admitted_context is not None else None
        ),
      )
      for retired_name in _RETIRED_AUTONOMOUS_CHILD_ENV_NAMES:
        env.pop(retired_name, None)
      env["PYTHONUNBUFFERED"] = "1"
      if prepared_session_log.authority.layout == SESSION_LOG_LAYOUT_V2:
        env[SESSION_LOG_ROOT_FD_ENV] = str(
          prepared_session_log.root_fd
        )
        env[SESSION_LOG_ACTIVE_FD_ENV] = str(
          prepared_session_log.active_fd
        )
        env[SESSION_LOG_META_FD_ENV] = str(
          prepared_session_log.meta_fd
        )
      envelope_json = self._signed_launch_envelope(
        record,
        credential_handle=(
          capability_binding.materialized_credential.handle
        ),
        session_log_authority=prepared_session_log.authority,
        activation_load_records=activation_load_records,
        activation_run_chain=activation_run_chain,
      )
      verified_envelope = authority.verify_autonomous_launch_envelope(
        envelope_json
      )
      child_session = verified_envelope.session_authority.to_gateway_session(
        run_attribution=record.run_attribution,
      )
      child_session.autonomous_session_log_authority = (
        verified_envelope.workload.session_log_authority
      )
      child_session.autonomous_session_log_location = None
      if (
        verified_envelope.task_id != record.task_id
        or verified_envelope.control_run_id
        != record.control_run_id
        or verified_envelope.channel_id != record.channel_id
        or child_session.session_id != record.session_id
      ):
        raise RuntimeError(
          "signed autonomous launch envelope changed task authority"
        )
      session_token: str | None = None
      session_token_issuer = self._autonomous_session_token_issuer
      if session_token_issuer is not None:
        session_token = await session_token_issuer(child_session)
        if (
          type(session_token) is not str
          or not session_token
          or session_token != session_token.strip()
          or child_session.session_token != session_token
        ):
          raise RuntimeError(
            "autonomous session token issuer returned invalid authority"
          )
      credential_handoff_payload = encode_autonomous_credential_handoff(
        capability_binding.materialized_credential,
        session_token=session_token,
        approval_claim_token=approval_claim_token,
      )
      record.credential_handoff_bytes = len(credential_handoff_payload)
      env[_AUTONOMOUS_CHILD_NARROWED_GATEWAY_USER_KEYS_ENV] = _narrowed_mcp_gateway_user_keys(
        mcp_user_key_lookup=self._mcp_user_key_lookup,
        user_id=child_session.user_id,
        user_email=child_session.user_email,
        run_role=child_session.role,
        run_capabilities=child_session.capabilities,
      )
      record.launch_nonce = verified_envelope.nonce
      if self._approval_store is not None:
        approval_channel_pair = create_autonomous_approval_channel(
          authority=AutonomousApprovalChannelAuthority(
            launch_nonce=verified_envelope.nonce,
            task_id=record.task_id,
            control_run_id=record.control_run_id,
            session_id=record.session_id,
            channel_id=record.channel_id,
          ),
        )
        record.approval_channel = approval_channel_pair.parent
        approval_channel_child = approval_channel_pair.child
        approval_channel_child_fd = (
          approval_channel_child.take_inherited_fd()
        )
        approval_channel_child = None
        if approval_channel_child_fd < 0:
          raise RuntimeError(
            "autonomous approval channel child endpoint "
            "closed before spawn"
          )
        env[AUTONOMOUS_APPROVAL_CHANNEL_FD_ENV] = str(
          approval_channel_child_fd
        )
      envelope_path = canonical_log_dir / f"{task_id}.launch-envelope.json"
      envelope_fd, envelope_stat = secure_create_owned_file(envelope_path)
      created_run_files.append((
        envelope_path,
        envelope_stat.st_dev,
        envelope_stat.st_ino,
      ))
      with os_module.fdopen(envelope_fd, "w", encoding="utf-8") as envelope_handle:
        envelope_handle.write(envelope_json)
      env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV] = str(envelope_path)
      record.claim_broker = AutonomousClaimBroker(
        authority,
        envelope_json,
      )
      claim_broker_child_fd = (
        record.claim_broker.take_child_fd()
      )
      env[AUTONOMOUS_CLAIM_BROKER_FD_ENV] = str(
        claim_broker_child_fd
      )
      child_event_channel_fd = event_channel_child.fileno()
      if child_event_channel_fd < 0:
        raise RuntimeError(
          "autonomous event channel child endpoint closed before spawn"
        )
      env[AUTONOMOUS_EVENT_CHANNEL_FD_ENV] = str(child_event_channel_fd)
      if record.tool_result_spill_dir is not None:
        env["AGENT_AUTONOMOUS_TOOL_RESULT_SPILL_DIR"] = str(record.tool_result_spill_dir)
      env[AUTONOMOUS_CREDENTIAL_HANDOFF_ENV] = (
        AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN
      )
      status_read_fd, status_write_fd = os_module.pipe()
      status_read_handed_off = False
      try:
        await self._spawn_owned_process(
          record,
          asyncio_module.create_subprocess_exec(
            *self._owned_process_sentinel_cmd(
              cmd,
              owner_lifeline_fd=owner_lifeline_read_fd,
              owner_lease_fd=owner_lease_fd,
              status_fd=status_write_fd,
            ),
            cwd=str(self._api_dir),
            stdin=asyncio_module.subprocess.PIPE,
            stdout=log_handle,
            stderr=log_handle,
            env=env,
            pass_fds=(
              child_event_channel_fd,
              claim_broker_child_fd,
              *(
                (approval_channel_child_fd,)
                if approval_channel_child_fd >= 0
                else ()
              ),
              *prepared_session_log.pass_fds,
              owner_lifeline_read_fd,
              owner_lease_fd,
              status_write_fd,
            ),
            start_new_session=True,
          ),
        )
        status_read_handed_off = True
        await _attach_sentinel_status_reader(record.proc, status_read_fd)
      finally:
        event_channel_child.close()
        event_channel_child = None
        if claim_broker_child_fd >= 0:
          os_module.close(claim_broker_child_fd)
          claim_broker_child_fd = -1
        os_module.close(status_write_fd)
        if not status_read_handed_off:
          os_module.close(status_read_fd)
      record.event_channel_task = asyncio_module.create_task(
        self._drain_event_channel(task_id)
      )
      if TYPE_CHECKING:
        def _typed_credential_stdin() -> asyncio.StreamWriter | None: ...
        credential_stdin = _typed_credential_stdin()
      else:
        credential_stdin = getattr(record.proc, "stdin", None)
      if credential_stdin is None:
        raise RuntimeError(
          "autonomous credential handoff pipe is unavailable"
        )
      return await self._handoff_credentials_and_finish(
        task_id=task_id,
        launch_id=launch_id,
        record=record,
        credential_stdin=credential_stdin,
        credential_handoff_payload=credential_handoff_payload,
        approval_continuation=approval_continuation,
        approval_claim_token=approval_claim_token,
      )
    except BaseException as exc:
      if isinstance(exc, OSError):
        current_on_oserror = (
          self._run_store.launch_by_id(launch_id)
          if launch_id is not None
          else None
        )
        if current_on_oserror is None or current_on_oserror.phase == "reserved":
          abort_reason = "spawn_failed"
          raise NamedRefusal(
            "spawn_failed",
            f"spawn failed: {exc}",
            transport="internal",
          ) from exc
      if isinstance(exc, NamedRefusal):
        abort_reason = exc.code or "refused"
      elif isinstance(exc, asyncio.CancelledError):
        abort_reason = "cancelled"
      raise
    finally:
      in_flight_set = getattr(self, "_in_flight_launch_task_ids", None)
      if in_flight_set is not None:
        in_flight_set.discard(task_id)
      await self._finalize_start_attempt(
        task_id=task_id,
        launch_id=launch_id,
        abort_reason=abort_reason,
        record=record,
        log_handle=log_handle,
        event_channel_parent=event_channel_parent,
        event_channel_child=event_channel_child,
        approval_channel_child=approval_channel_child,
        owned_fds=(
          owner_lifeline_read_fd,
          owner_lifeline_write_fd,
          owner_lease_fd,
          claim_broker_child_fd,
          approval_channel_child_fd,
        ),
        prepared_session_log=prepared_session_log,
        created_run_files=created_run_files,
      )


__all__ = [
  "AutonomousRegistryStartMixin",
  "DuplicateControlRunId",
  "LaunchCauseAlreadyReserved",
  "_SPAWN_CLEANUP_GRACE_SEC",
  "_get_process_group_id",
  "_signal_process_group",
]
