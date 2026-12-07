from __future__ import annotations

import asyncio
import fcntl
import functools
from contextlib import nullcontext
import json
import logging
import os
import secrets
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, ContextManager, Literal, Mapping, Protocol, cast, runtime_checkable

from .autonomous_capability_handoff import AutonomousCapabilityBindingResolver
from .autonomous_approval_channel import (
  AutonomousApprovalChannelAuthority,
  AutonomousApprovalChannelParent,
  AutonomousApprovalChannelProtocolError,
  AutonomousApprovalDecision,
  AutonomousCallAcknowledgement,
)
from .autonomous_approval_ack import (
  _AutonomousApprovalAckStore,
  require_durable_autonomous_approval_acknowledgement,
)
from .call_row_lane import (
  CALL_ACKNOWLEDGEMENT_SEND_SECONDS,
  CALL_ROW_PAYLOAD_KEY,
  handle_call_row_frame,
)
from .autonomous_control_files import (
  AutonomousControlAppendError,
  adopt_open_json_record_file,
  append_closed_json_record,
  append_open_json_record,
  fsync_owned_file_directory,
  iter_closed_json_records,
)
from .autonomous_control_contract import (
  AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT,
  AUTONOMOUS_OPERATOR_INBOX_RECORD_KINDS,
  encode_closed_control_record,
)
from .autonomous_launch_envelope import AutonomousControlAuthority
from .claim_signing_authority import GatewayClaimSigningAuthority
from .artifact_paths import autonomous_registry_dir
from model_authority.binding import CredentialHandle
from model_authority.selection import ProductModelSelectionPolicy
from .session import GatewaySession
from .user_identity_mapping import parse_storage_identity
from .autonomous_event_channel import (
  AutonomousEventRecord,
  AutonomousPrivateExecutableCapture,
  ReceivedAutonomousEventStream,
)
from .completion_reads import (
  CallApproval,
  ChildCompletion,
  GroupObservation,
  HandedEpochFacts,
  ProcessReap,
  ShutdownWindowExpiry,
  read_unresolved_calls,
  take_child_completion,
)
from .event_log import TERMINAL_EVENT_TYPES
from .autonomous_runner_claims import (
  _AGENT_API_CLAIM_AUDIENCE as _AGENT_API_CLAIM_AUDIENCE,
  _AGENT_API_CLAIM_ENV_VARS as _AGENT_API_CLAIM_ENV_VARS,
  _AGENT_API_CLAIM_TTL_SECONDS_DEFAULT as _AGENT_API_CLAIM_TTL_SECONDS_DEFAULT,
  get_agent_api_claim_ttl_seconds as get_agent_api_claim_ttl_seconds,
  sign_user_claim as sign_user_claim,
)
from .autonomous_runner_state import (
  autonomous_child_channel,
  bound_diagnostic_reason_text,
  AUTONOMOUS_TERMINAL_STATES,
  _ACTIVE_AUTONOMOUS_PROCESS_STATES,
  _AUTONOMOUS_RUN_FILE_RE as _AUTONOMOUS_RUN_FILE_RE,
  _AUTONOMOUS_TASK_ID_RE as _AUTONOMOUS_TASK_ID_RE,
  _ManifestTrackedList as _ManifestTrackedList,
  _REHYDRATED_ACTIVE_STATES,
  _REHYDRATION_INTERRUPTED_ERROR as _REHYDRATION_INTERRUPTED_ERROR,
  _RUN_SEQUENCE_CURSOR_FILE as _RUN_SEQUENCE_CURSOR_FILE,
  _SKIP_WARNED as _SKIP_WARNED,
  _SKIP_WARNED_FILE as _SKIP_WARNED_FILE,
  _SKIP_WARNED_LOADED_DIRS as _SKIP_WARNED_LOADED_DIRS,
  _TASK_MANIFEST_VERSION as _TASK_MANIFEST_VERSION,
  AutonomousRegistryStateMixin,
  AutonomousOwnerLeaseAbsent,
  AutonomousOwnerLeaseReplaced,
  AutonomousOwnerLeaseUnreadable,
  AutonomousTask,
  DeclinedRun,
  autonomous_owner_lease_is_released,
  release_claim_broker,
  is_root_run_event,
  is_root_terminal_event,
  task_approval_continuations,
)
from . import autonomous_runner_events as _runner_events
from . import autonomous_runner_status as _runner_status
from . import autonomous_runner_commands as _runner_commands
from .autonomous_runner_start import (
  _SPAWN_CLEANUP_GRACE_SEC as _SPAWN_CLEANUP_GRACE_SEC,
  _get_process_group_id as _get_process_group_id,
  _signal_process_group as _signal_process_group,
  AutonomousRegistryStartMixin,
  DuplicateControlRunId,
  LaunchCauseAlreadyReserved,
  host_boot_id,
)
from .autonomous_run_lock import AutonomousRunMutationLock
from .autonomous_run_store import (
  Applied,
  AutonomousRunStore,
  LaunchCause,
  LaunchLookupResult,
  LegacyLaunches,
  Lost,
  NoLaunch,
  StoredCall,
  StoredLaunch,
)
from .artifact_paths import autonomous_run_store_path
from .skill_limits import AutonomousSkillAdmissionPolicyResolver
from .ui_blocks_metrics import record as record_package_counter
from .session_recap import fold_run_measurements
from .named_refusal import NamedRefusal
from .approval_continuation import ChildContinueOutcome, ContinuationRefusal, ContinueStatus
from .tool_availability import ToolAnswerPinError
from .events import CommercialReauthorizationRefusedEvent, event_to_dict
from .control_run_lifecycle import canonical_control_run_state
from .approval_policy import ApprovalRequest, utc_now
from .money_confirmation import INSTRUCTION_LAPSED, cancel_instruction_lapsed
from .approval_store import (
  RUN_CANCELLED_REASON,
  RUN_ENDED_REASON,
  ApprovalExecutableBindingError,
  SQLiteApprovalStore,
)
from .approval_remote import ApprovalRemoteReservationActive
from .single_user_policy import ApprovalSettingsPinError
from .desk_durability import (
  DeskFile,
  DeskNotDurable,
  desk_replica_expected,
  require_desk_durable,
  sha256_file,
)

_STATUS_TAIL_LINES = 40
_POST_EXIT_SETTLE_SECONDS = 5.0
# The bounded re-probe of a recorded process group (`_observe_recorded_group`):
# a probe that sends nothing answers "no such process" by 0.05 s after the
# last member is gone on Darwin and Linux, and "not permitted" or "alive"
# before that claim nothing (jobs-substrate-recut-2026-11-09.md, EDGE's
# answer 2), so the owner tries a fixed few times over a short window and
# claims nothing if none answers "no such process".
_GROUP_REPROBE_TRIES = 5
_GROUP_REPROBE_INTERVAL_SEC = 0.05
# How long a cancel waits, after it requests the child's shutdown, for the
# child's acknowledged root terminal before it interrupts the event channel
# and ends the process group. An unanswered window is recorded on the run.
_CANCEL_SHUTDOWN_WINDOW_SECONDS = 5.0
_AUTONOMOUS_PROFILE_NAME_RE = _runner_commands._AUTONOMOUS_PROFILE_NAME_RE
_LOGGER = logging.getLogger(__name__)
_APPROVAL_DECISION_AUTONOMOUS_STATES = {"running", "approval_pending", "remediating"}


def _bound_reason_text(text: str) -> str:
  return bound_diagnostic_reason_text(text)


def _err_detail(exc: BaseException) -> str:
  msg = str(exc).replace("\x00", "\\x00").strip()
  return msg if msg else type(exc).__name__


def _exc_reason(exc: BaseException) -> str:
  msg = str(exc).replace("\x00", "\\x00").strip()
  return _bound_reason_text(f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__)


def _hold_journal_on_replica(journal: Path) -> None:
  """Confirm a parked run's journal (active file, metadata sidecar and rotated segments) on the desk replica.

  A restored non-empty active file without its sidecar is refused when the successor's
  storage is prepared, so the sidecar goes up with it.
  """
  if not desk_replica_expected():
    return
  sidecar = journal.with_suffix(".meta.json")
  members = [journal, *([sidecar] if sidecar.is_file() else []), *sorted(
    member for member in journal.with_name(f"{journal.stem}.segments").glob("*")
    if member.is_file()
  )]
  require_desk_durable(files=[DeskFile(member, sha256_file(member)) for member in members])


async def _hold_parked_journal_on_replica(
  control_run_id: str, continuation: Mapping[str, Any] | None,
) -> None:
  """Put a parked run's journal on the desk replica before its park commits.

  The park names the journal its successor resumes the conversation from
  (`continuation["session_log_path"]`). The desk's file mirror uploads a changed
  file once a minute, so a replacement runtime after a crash would restore the
  journal as it stood at its last upload, without the park, and the approval could
  not continue. Files before the record that names them (I2 of
  docs/design/hosted-desk-row-and-files-durability-2026-11-11.md): an unplaced
  process has no replica and is not asked. A replica that does not confirm leaves
  the park standing, as every unconfirmed save does, and is logged.
  """
  raw_path = continuation.get("session_log_path") if continuation is not None else None
  if type(raw_path) is not str or not raw_path:
    return
  try:
    await asyncio.to_thread(_hold_journal_on_replica, Path(raw_path))
  except (DeskNotDurable, OSError):
    _LOGGER.error(
      "Parked run %s's journal is not confirmed on the desk replica; a replacement "
      "runtime cannot continue its approval until the file mirror uploads it",
      control_run_id,
      exc_info=True,
    )


class AutonomousAdmissionClosed(NamedRefusal):
  """A host restart holds the admission lease: retry once the restart finishes."""

  def __init__(self) -> None:
    super().__init__(
      "gateway_restart_in_progress",
      "A gateway restart is in progress and autonomous admission is closed "
      "until it finishes. Retry after the restart.",
      transport="unavailable",
    )



class AutonomousCancelUnsettledError(NamedRefusal):
  """An autonomous cancel could not confirm process or reaper settlement within its grace window."""

  def __init__(
    self,
    code: str,
    message: str,
    *,
    run_id: str,
    pid: int | None = None,
    process_group_id: int | None = None,
    settlement_pending: bool = False,
  ) -> None:
    self.run_id = run_id
    self.pid = pid
    self.process_group_id = process_group_id
    self.settlement_pending = settlement_pending
    self.pending_approvals_close_error: str | None = None
    self.next_call = {"method": "GET", "path": f"/control/runs/{run_id}"}
    super().__init__(code, message, transport="conflict")

  def to_detail(self) -> dict[str, Any]:
    detail: dict[str, Any] = {
      "error": self.code,
      "code": self.code,
      "message": str(self),
      "run_id": self.run_id,
      "pid": self.pid,
      "process_group_id": self.process_group_id,
      "settlement_pending": self.settlement_pending,
      "next_call": self.next_call,
    }
    if self.pending_approvals_close_error is not None:
      detail["pending_approvals_close"] = {
        "status": "not_yet_closed",
        "reason": self.pending_approvals_close_error,
      }
    return detail

def _required_control_text(
  value: Any,
  *,
  field_name: str,
  max_length: int = 512,
) -> str:
  if (
    type(value) is not str
    or not value
    or value != value.strip()
    or len(value) > max_length
    or "\x00" in value
  ):
    raise ValueError(f"{field_name} must be a canonical non-empty string")
  return value


def _control_endpoint_identity(
  record: AutonomousTask,
  *,
  endpoint: str,
) -> tuple[Path, int, int]:
  authority = record.control_authority
  if type(authority) is not AutonomousControlAuthority:
    raise RuntimeError(
      "autonomous control append requires exact signed authority"
    )
  path = getattr(record, f"{endpoint}_path")
  signed_path = getattr(authority, f"{endpoint}_path")
  expected_device = getattr(authority, f"{endpoint}_device")
  expected_inode = getattr(authority, f"{endpoint}_inode")
  if (
    not isinstance(path, Path)
    or signed_path != str(path)
    or isinstance(expected_device, bool)
    or not isinstance(expected_device, int)
    or expected_device < 0
    or isinstance(expected_inode, bool)
    or not isinstance(expected_inode, int)
    or expected_inode <= 0
  ):
    raise RuntimeError(
      "autonomous control append endpoint does not match signed authority"
    )
  return path, expected_device, expected_inode


async def _recap_with_parent_measurements(
  record: AutonomousTask,
  recap: dict[str, Any],
) -> dict[str, Any]:
  """The child's ``session_recap`` plus the counts only this parent holds.

  The child folds its own log; the approval decisions this parent sent (with
  their frame bytes), the in-flight count at start and the credential handoff
  bytes live on the run record, so they join the recap's measurements here.
  """

  # Exact by ordering, not by the live channel counters (the channel is closed
  # and dropped at reap): `send_approval_decision` publishes and records each
  # decision under this lock, so a recap drained right after a publish waits
  # for that decision's `approval_decision_sent` event before folding.
  async with record.approval_decision_lock:
    parent_measurements = fold_run_measurements(record.event_lines or [])
  for name, value in (
    ("autonomous_in_flight_at_start", record.autonomous_in_flight_at_start),
    ("credential_handoff_bytes", record.credential_handoff_bytes),
  ):
    if value is not None:
      parent_measurements[name] = value
  summary = dict(recap["tool_calls_summary"])
  measurements = dict(summary.get("measurements") or {})
  for name, value in parent_measurements.items():
    measurements[name] = max(value, int(measurements.get(name, 0)))
  summary["measurements"] = measurements
  return {**recap, "tool_calls_summary": summary}


def _control_record_snapshot(
  record: AutonomousTask,
  *,
  endpoint: str,
  kinds: Mapping[str, frozenset[str]],
) -> tuple[list[dict[str, Any]], int]:
  path, expected_device, expected_inode = _control_endpoint_identity(
    record,
    endpoint=endpoint,
  )
  records = list(iter_closed_json_records(
    path,
    expected_device=expected_device,
    expected_inode=expected_inode,
    kinds=kinds,
  ))
  expected_authority = {
    "task_id": record.task_id,
    "control_run_id": record.control_run_id,
    "session_id": record.session_id,
    "channel_id": record.channel_id,
  }
  for payload in records:
    if any(
      payload.get(field_name) != expected
      for field_name, expected in expected_authority.items()
    ):
      raise RuntimeError(
        "autonomous control record does not match signed run authority"
      )
  visible_stat = os.lstat(path)
  if (
    visible_stat.st_dev != expected_device
    or visible_stat.st_ino != expected_inode
  ):
    raise RuntimeError(
      "autonomous control file identity changed during inspection"
    )
  return records, visible_stat.st_size


def _append_control_record(
  record: AutonomousTask,
  *,
  endpoint: str,
  payload: dict[str, Any],
) -> None:
  path, expected_device, expected_inode = _control_endpoint_identity(
    record,
    endpoint=endpoint,
  )
  append_closed_json_record(
    path,
    expected_device=expected_device,
    expected_inode=expected_inode,
    payload=payload,
  )


def normalize_autonomous_profile(profile: str) -> str:
  return _runner_commands.normalize_autonomous_profile(
    profile,
    profile_name_re=_AUTONOMOUS_PROFILE_NAME_RE,
  )


def resolve_autonomous_owner_run_limit(
  owner_user_id: str,
  in_flight_count: int,
) -> int | None:
  """Billing attachment seam; U-D1 leaves every owner unlimited for now."""
  _ = owner_user_id, in_flight_count
  return None


def _record_owner_user_id(record: AutonomousTask) -> str:
  owner_user_id = str(record.owner_user_id or "").strip()
  if not owner_user_id:
    raise ValueError("autonomous run owner_user_id is required")
  return owner_user_id


def _sentinel_child_status(status_task: asyncio.Task[int]) -> int | None:
  """The child exit status the settled sentinel status read returned, else None."""
  if status_task.cancelled() or status_task.exception() is not None:
    return None
  return status_task.result()


@runtime_checkable
class _ReplaySeedUserEventBus(Protocol):
  async def seed_replay_buffer(
    self,
    user_id: str,
    control_run_id: str,
    events: list[dict],
    *,
    terminated: bool = False,
  ) -> int: ...


class _AutonomousUserEventBus(Protocol):
  async def publish(
    self,
    user_id: str,
    control_run_id: str,
    event: dict,
  ) -> None: ...

  def finalize(
    self,
    user_id: str,
    control_run_id: str,
    *,
    incarnation: int | None = None,
  ) -> Any: ...


class _AutonomousRegistryApprovalStore(_AutonomousApprovalAckStore, Protocol):
  async def list_pending_requests_for_run(
    self, *, user_id: str, request_id: str, run_id: str, session_id: str,
  ) -> list[ApprovalRequest]: ...

  async def list_unacknowledged_approved_requests_for_run(
    self, *, user_id: str, request_id: str, run_id: str, session_id: str,
  ) -> list[ApprovalRequest]: ...

  async def terminalize_pending_for_cancellation(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str,
    autonomous_delivery: Mapping[str, Any] | None = None,
  ) -> tuple[ApprovalRequest, bool, bool]: ...

  async def fence_persistent_grants_for_cancellation(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str,
    expected_session_id: str,
    expected_channel: str | None,
  ) -> tuple[ApprovalRequest, bool]: ...


class AutonomousRegistry(AutonomousRegistryStartMixin, AutonomousRegistryStateMixin):
  app_state: Any = None

  def __init__(
    self,
    *,
    api_dir: Path,
    tenant_id: str | None = None,
    identity_resolver: Callable[..., Any] | None = None,
    mcp_user_key_lookup: Callable[..., dict[str, Any] | None] | None = None,
    python_executable: str | None = None,
    log_dir: Path | None = None,
    max_running: int = 2,
    user_event_bus: _AutonomousUserEventBus | None = None,
    approval_store: _AutonomousRegistryApprovalStore | None = None,
    approval_policy: Any | None = None,
    service_provider_handles: Mapping[str, CredentialHandle] | None = None,
    autonomous_capability_binding_resolver: (
      AutonomousCapabilityBindingResolver | None
    ) = None,
    autonomous_selection_policy: ProductModelSelectionPolicy | None = None,
    autonomous_skill_admission_policy_resolver: (
      AutonomousSkillAdmissionPolicyResolver | None
    ) = None,
    claim_signing_authority: (
      GatewayClaimSigningAuthority | None
    ) = None,
    handed_epoch: HandedEpochFacts | None = None,
    autonomous_session_token_issuer: (
      Callable[[GatewaySession], Awaitable[str]] | None
    ) = None,
    autonomous_session_expirer: (
      Callable[[str], Awaitable[None]] | None
    ) = None,
    owner_run_limit_resolver: Callable[[str, int], int | None] = (
      resolve_autonomous_owner_run_limit
    ),
    ttl_resolver: Callable[[str, str], int | None] | None = None,
    autonomous_launch_prewarm: Callable[[str | None], None] | None = None,
    jobs_store_path: Path | None = None,
    app_state: Any = None,
  ) -> None:
    self._api_dir = Path(api_dir)
    self.app_state = app_state
    self._tenant_id = str(tenant_id or "").strip() or None
    self._identity_resolver = identity_resolver
    self._mcp_user_key_lookup = mcp_user_key_lookup
    self._python = python_executable or sys.executable
    self._log_dir = (log_dir or autonomous_registry_dir()).expanduser()
    self._max_running = max_running
    self._owner_run_limit_resolver = owner_run_limit_resolver
    self._ttl_resolver = ttl_resolver
    # Product work the parent does for a launch before its child reads shared
    # state read-only, given the launch's typed ticker. It runs on a daemon
    # thread, never awaited, so it can neither block nor fail a launch.
    self._autonomous_launch_prewarm = autonomous_launch_prewarm
    self._user_event_bus: _AutonomousUserEventBus | None = user_event_bus
    self._pending_approval_close_errors: dict[str, str] = {}
    self._pending_approval_close_retry_tasks: dict[str, asyncio.Task[None]] = {}
    self._pending_approval_close_cancel_requested: set[str] = set()
    self._approval_close_retry_base_sec: float = 0.5
    self._approval_close_retry_max_sec: float = 30.0
    if approval_store is not None:
      required_store_methods = (
        "get",
        "get_autonomous_approval_delivery",
        "acknowledge_autonomous_approval_delivery",
      )
      if any(
        not callable(getattr(approval_store, method_name, None))
        for method_name in required_store_methods
      ):
        raise TypeError(
          "approval_store does not implement autonomous delivery authority"
        )
    self._approval_store: _AutonomousRegistryApprovalStore | None = approval_store
    self._approval_policy = approval_policy
    self._service_provider_handles = dict(service_provider_handles or {})
    self._autonomous_capability_binding_resolver = (
      autonomous_capability_binding_resolver
    )
    self._selection_policy = autonomous_selection_policy
    if (
      autonomous_skill_admission_policy_resolver is not None
      and not callable(autonomous_skill_admission_policy_resolver)
    ):
      raise TypeError(
        "autonomous_skill_admission_policy_resolver must be callable or None"
      )
    self._autonomous_skill_admission_policy_resolver = (
      autonomous_skill_admission_policy_resolver
    )
    if (
      claim_signing_authority is not None
      and type(claim_signing_authority)
      is not GatewayClaimSigningAuthority
    ):
      raise TypeError(
        "claim_signing_authority must be exact"
      )
    self._claim_signing_authority = claim_signing_authority
    # The epoch facts the placement handed this process, held once; each new run's
    # first row is stamped with them.
    self._handed_epoch = handed_epoch
    if (autonomous_session_token_issuer is None) != (
      autonomous_session_expirer is None
    ):
      raise ValueError(
        "autonomous session token issuer and expirer must be configured together"
      )
    if autonomous_session_token_issuer is not None and not callable(
      autonomous_session_token_issuer
    ):
      raise TypeError("autonomous session token issuer must be callable")
    if autonomous_session_expirer is not None and not callable(
      autonomous_session_expirer
    ):
      raise TypeError("autonomous session expirer must be callable")
    self._autonomous_session_token_issuer = autonomous_session_token_issuer
    self._autonomous_session_expirer = autonomous_session_expirer
    self._tasks: dict[str, AutonomousTask] = {}
    # Stored rows rehydrate declined, by control run id: held, not registered.
    self._declined_runs: dict[str, DeclinedRun] = {}
    self.run_mutation_lock = AutonomousRunMutationLock(self._log_dir)
    # The run records: one row per run (autonomous_run_store). Manifest files an
    # earlier revision left in this log dir become rows and are renamed. A file the
    # import could not decide (it could not be read, or another run holds its key)
    # leaves the store's marker unwritten: every construction imports again, this
    # one starts without that run, and readers outside the gateway refuse the
    # store until the file is decided or taken out of the directory.
    run_store_path = autonomous_run_store_path(self._log_dir)
    self._run_store = AutonomousRunStore(run_store_path)
    # Resolved once, here, by the stores' owners: what each child's containment holds as
    # parent-only authority (the child reads no environment for it).
    self._parent_only_store_paths: tuple[str, ...] = tuple(dict.fromkeys(
      str(path.expanduser().resolve(strict=False))
      for path in (jobs_store_path, run_store_path)
      if path is not None
    ))
    self.manifest_file_import = self._run_store.import_manifest_files(
      self._log_dir,
      manifest_version=_TASK_MANIFEST_VERSION,
    )
    for undecided_file in self.manifest_file_import.undecided:
      _LOGGER.warning(
        "Autonomous manifest file left undecided by the run store import (unreadable, or its task or control run id is held by another run); the import runs again at each start, and outside readers refuse the store until a start finds the file decided or gone: %s",
        self._log_dir / undecided_file,
      )
    # Read once per registry process: a bounded call that never delays a start.
    self._host_boot_id = host_boot_id()
    self._seq = self._initial_task_seq()
    self._slot_lock = asyncio.Lock()
    self._reserved_slots = 0
    self._admission_lease: Callable[[], ContextManager[None]] = nullcontext
    self.close_abandoned_launches(non_blocking=True)
    self._cleanup_uncommitted_spill_starts()
    self.rehydrate()
    self._reconcile_continued_parked_parents()
    self._reconcile_cancelled_parked_approvals()

  def mutation_lock_root(self) -> tuple[int, int]:
    """The (st_dev, st_ino) of this registry's run-mutation lock file on this disk."""
    lock_path = self.run_mutation_lock.path
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
      flags |= os.O_NOFOLLOW
    fd = os.open(lock_path, flags, 0o600)
    try:
      st = os.fstat(fd)
      return (int(st.st_dev), int(st.st_ino))
    finally:
      os.close(fd)

  def launch_of(self, owner_user_id: str | None, control_run_id: str) -> LaunchLookupResult:
    """Read the durable launch record for ``control_run_id`` scoped to ``owner_user_id``."""
    return self._run_store.launch_of(owner_user_id, control_run_id)

  def launch_for(self, owner_user_id: str, cause: LaunchCause) -> LaunchLookupResult:
    """Read the durable launch record for ``(owner_user_id, cause)``."""
    return self._run_store.launch_for(owner_user_id, cause)

  def _cleanup_aborted_launch_files(self, task_id: str) -> bool:
    """Remove local scratch files and spill directory for an aborted launch attempt.

    Returns ``True`` only when every target artifact was removed (or already absent).
    """
    all_removed = True
    spill_dir = self._expected_tool_result_spill_dir(task_id)
    if spill_dir.exists():
      if not self._remove_registered_tool_result_spill_dir(task_id, spill_dir):
        all_removed = False
    for suffix in (
      ".events.jsonl",
      ".log",
      ".operator-messages.jsonl",
      ".owner-lease",
      ".launch-envelope.json",
    ):
      candidate = self._log_dir / f"{task_id}{suffix}"
      if candidate.exists():
        try:
          candidate.unlink()
          fsync_owned_file_directory(candidate)
        except OSError:
          all_removed = False
          _LOGGER.warning(
            "Failed to remove aborted launch file %s",
            candidate,
            exc_info=True,
          )
    return all_removed

  def close_abandoned_launches(self, *, non_blocking: bool = True) -> None:
    """Close abandoned ``reserved``/``handing`` launches and finish uncleaned ``aborted`` cleanups.

    Holds the cross-process ``run_mutation_lock`` flock so no launch is in flight
    on this log directory. When ``non_blocking`` is True (startup), skips if
    another process currently holds the flock.
    """
    lock_path = self.run_mutation_lock.path
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
      flags |= os.O_NOFOLLOW
    fd = os.open(lock_path, flags, 0o600)
    locked = False
    try:
      flock_flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
      try:
        fcntl.flock(fd, flock_flags)
        locked = True
      except BlockingIOError:
        return
      in_flight_task_ids = getattr(self, "_in_flight_launch_task_ids", ())
      for launch in self._run_store.non_final_launches():
        if launch.task_id in in_flight_task_ids:
          continue
        run_row = self._run_store.run_by_control_run_id(
          launch.control_run_id,
          include_quarantined=True,
        )
        event: Literal["restart_lease_released", "restart_lease_unprovable"]
        if run_row is None:
          event = "restart_lease_unprovable"
        else:
          raw_lease_path = run_row.payload.get("owner_lease_path")
          raw_lease_dev = run_row.payload.get("owner_lease_device")
          raw_lease_ino = run_row.payload.get("owner_lease_inode")
          if (
            not isinstance(raw_lease_path, str)
            or not raw_lease_path.strip()
            or type(raw_lease_dev) is not int
            or type(raw_lease_ino) is not int
          ):
            event = "restart_lease_unprovable"
          else:
            try:
              released = autonomous_owner_lease_is_released(
                Path(raw_lease_path),
                expected_device=raw_lease_dev,
                expected_inode=raw_lease_ino,
              )
            except (
              AutonomousOwnerLeaseAbsent,
              AutonomousOwnerLeaseReplaced,
              AutonomousOwnerLeaseUnreadable,
            ):
              event = "restart_lease_unprovable"
            else:
              if not released:
                # Lease is still held: no transition yet; a later read closes it.
                continue
              event = "restart_lease_released"
        transition = self._run_store.close_launch_on_restart(
          launch.launch_id,
          event=event,
          reason="launcher_gone",
        )
        if event == "restart_lease_released":
          rehydrated_task = self._tasks.get(launch.task_id)
          if rehydrated_task is not None and rehydrated_task.proc is None:
            rehydrated_task.launch_ready.set()
            if (
              isinstance(transition, Applied)
              and transition.launch.phase == "aborted"
              and not rehydrated_task.launch_committed
            ):
              self._tasks.pop(launch.task_id, None)
      for launch in self._run_store.uncleaned_aborted_launches():
        if launch.task_id in in_flight_task_ids:
          continue
        if self._cleanup_aborted_launch_files(launch.task_id):
          self._run_store.mark_launch_cleaned(launch.launch_id)
    finally:
      if locked:
        try:
          fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
          pass
      os.close(fd)

  def _reconcile_continued_parked_parent(
    self,
    parent: AutonomousTask,
    successor_control_run_id: str,
    *,
    started_at: float | None = None,
  ) -> bool:
    needs_forward = successor_control_run_id not in parent.resumed_as
    needs_state = parent.state == "awaiting_approval"
    if not needs_forward and not needs_state:
      return False
    prior_state = parent.state
    prior_completed_at = parent.completed_at
    prior_terminal_writer = parent.terminal_writer
    prior_terminal_committed = parent.terminal_manifest_committed
    if needs_forward:
      list.append(parent.resumed_as, successor_control_run_id)
    if needs_state:
      parent.state = "continued"
      parent.completed_at = parent.completed_at or started_at or time.time()
      parent.terminal_writer = parent.terminal_writer or "owner_rehydrate"
      parent.terminal_manifest_committed = True
    if not self._write_task_manifest(parent):
      parent.state = prior_state
      parent.completed_at = prior_completed_at
      parent.terminal_writer = prior_terminal_writer
      parent.terminal_manifest_committed = prior_terminal_committed
      _LOGGER.warning(
        "Autonomous run %s already has launched approval successor %s, but its continued manifest could not be written",
        parent.task_id,
        successor_control_run_id,
      )
      return False
    return True

  def _reconcile_continued_parked_parents(self) -> None:
    for record in self._tasks.values():
      if record.state != "awaiting_approval":
        continue
      continuations = task_approval_continuations(record)
      if not continuations:
        continue
      owner_id = _record_owner_user_id(record)
      for approval_id in continuations:
        launch_res = self._run_store.launch_for(owner_id, LaunchCause.approval(approval_id))
        if isinstance(launch_res, StoredLaunch) and launch_res.phase == "delivered":
          successor_task = self._find_by_control_run_id(launch_res.control_run_id)
          self._reconcile_continued_parked_parent(
            record,
            launch_res.control_run_id,
            started_at=(
              successor_task.started_at
              if successor_task is not None and successor_task.started_at
              else (launch_res.settled_at or launch_res.reserved_at)
            ),
          )
          break

  def _reconcile_cancelled_parked_approvals(self) -> None:
    store = self._approval_store
    reconcile_fn = getattr(store, "reconcile_cancelled_parked_approval_sync", None)
    if not callable(reconcile_fn):
      return
    for record in self._tasks.values():
      continuations = task_approval_continuations(record)
      if not continuations:
        continue
      run_cancelled = canonical_control_run_state(record.state) == "cancelled"
      if not run_cancelled and record.state != "awaiting_approval":
        continue
      for continuation in list(continuations.values()):
        approval_id = str(continuation.get("approval_id") or "").strip()
        if not approval_id:
          continue
        try:
          request = reconcile_fn(
            approval_id,
            expected_tool_call_id=str(continuation.get("tool_call_id") or "").strip() or None,
            expected_user_id=_record_owner_user_id(record),
            expected_request_id=record.control_run_id,
            expected_run_id=record.control_run_id,
            expected_session_id=record.session_id,
            expected_channel=autonomous_child_channel(record),
            run_cancelled=run_cancelled,
          )
        except (ApprovalRemoteReservationActive, KeyError):
          continue
        if (
          record.state == "awaiting_approval"
          and request is not None
          and getattr(request, "state", None) == "denied"
        ):
          ask_ended_by_sync = getattr(store, "ask_ended_by_sync", None)
          if callable(ask_ended_by_sync):
            try:
              ended_by = ask_ended_by_sync(approval_id)
            except (ApprovalRemoteReservationActive, KeyError):
              continue
            ended_by_cancellation = getattr(ended_by, "kind", None) == "cancellation"
          else:
            ended_by_cancellation = getattr(request, "decision_reason", None) == RUN_CANCELLED_REASON
          if ended_by_cancellation:
            self._mark_parked_cancelled_sync(record)

  def _observe_recorded_group(self, record: AutonomousTask) -> GroupObservation | None:
    """What this owner observes of a run's recorded process group; None when it observes nothing.

    ``observed_reboot``: the boot identity recorded with the group is not this
    host's, so every process of that boot is gone and the recorded id can name
    a stranger's group; no probe is made. Otherwise a probe that sends nothing
    (signal 0) of the recorded group: ``observed_empty`` when it answers "no
    such process" within the bounded re-probe. A group that is alive, one the
    probe may not signal ("not permitted" proves nothing either way), a failed
    probe and a run with no recorded group observe nothing: the owner claims
    nothing and writes no terminal record.
    """
    recorded_boot = record.host_boot_id
    if recorded_boot is not None and self._host_boot_id is not None and recorded_boot != self._host_boot_id:
      return "observed_reboot"
    group = record.process_group_id
    if group is None:
      return None
    for attempt in range(_GROUP_REPROBE_TRIES):
      if attempt:
        time.sleep(_GROUP_REPROBE_INTERVAL_SEC)
      try:
        _signal_process_group(group, 0)
      except ProcessLookupError:
        return "observed_empty"
      except PermissionError:
        continue
      except OSError:
        _LOGGER.warning(
          "Probe of autonomous run %s's recorded process group %s failed", record.task_id, group,
          exc_info=True,
        )
        return None
    return None

  @property
  def selection_policy(self) -> ProductModelSelectionPolicy | None:
    """Selection policy declared by the autonomous binding owner."""
    return self._selection_policy

  async def _expire_autonomous_gateway_session(
    self,
    record: AutonomousTask,
  ) -> None:
    expirer = self._autonomous_session_expirer
    if expirer is None:
      return
    try:
      await expirer(record.session_id)
    except Exception:
      _LOGGER.exception(
        "Autonomous gateway session expiry failed for %s",
        record.task_id,
      )

  def set_user_event_bus(
    self,
    user_event_bus: _AutonomousUserEventBus | None,
  ) -> None:
    self._user_event_bus = user_event_bus

  def set_admission_lease(
    self,
    factory: Callable[[], ContextManager[None]],
  ) -> None:
    """Install the host's lease for atomic autonomous admission.

    The factory's context manager raises `AutonomousAdmissionClosed` while a
    restart holds admission closed.
    """
    self._admission_lease = factory

  def _next_task_id(self) -> str:
    task_id = f"bg_{self._seq}"
    self._seq += 1
    self._write_sequence_cursor()
    return task_id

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
  ) -> list[str]:
    return _runner_commands.build_autonomous_cmd(
      python_executable=self._python,
      profile=profile,
      mode=mode,
      task=task,
      skill=skill,
      pack=pack,
      deliver=deliver,
      context=context,
      objective=objective,
      ticker=ticker,
      research_file_id=research_file_id,
      normalize_autonomous_profile_func=normalize_autonomous_profile,
    )

  def _start_payload(self, record: AutonomousTask) -> dict[str, Any]:
    return {
      "task_id": record.task_id,
      "run_id": record.control_run_id,
      "mode": record.mode,
      "pack": record.pack,
      "deliver": record.deliver,
      "owner_run_limit": record.owner_run_limit,
      "log_path": str(record.log_path),
      "started_at": int(record.started_at),
      "cmd": list(record.cmd),
    }

  def _event_for_record(self, record: AutonomousTask, event: dict[str, Any]) -> dict[str, Any]:
    return _runner_events.event_for_record(record, event)

  def _replay_seed_events_for_record(self, record: AutonomousTask) -> list[dict[str, Any]]:
    return _runner_events.replay_seed_events_for_record(
      record,
      event_for_record_func=self._event_for_record,
    )

  def _record_replay_buffer_terminated(self, record: AutonomousTask) -> bool:
    return _runner_events.record_replay_buffer_terminated(
      record,
      terminal_states=AUTONOMOUS_TERMINAL_STATES,
      rehydrated_active_states=_REHYDRATED_ACTIVE_STATES,
    )

  async def _seed_replay_buffer_for_record(
    self,
    record: AutonomousTask,
    *,
    strict: bool = False,
  ) -> None:
    if self._user_event_bus is None:
      return
    if not isinstance(self._user_event_bus, _ReplaySeedUserEventBus):
      return
    seed = self._user_event_bus.seed_replay_buffer
    if strict:
      await seed(
        _record_owner_user_id(record),
        record.control_run_id,
        self._replay_seed_events_for_record(record),
        terminated=self._record_replay_buffer_terminated(record),
      )
      return
    try:
      await seed(
        _record_owner_user_id(record),
        record.control_run_id,
        self._replay_seed_events_for_record(record),
        terminated=self._record_replay_buffer_terminated(record),
      )
    except Exception:
      pass

  def _event_duplicate_key(self, event: dict[str, Any]) -> tuple[str, str] | None:
    return _runner_events.event_duplicate_key(event)

  def _event_already_recorded(self, record: AutonomousTask, event: dict[str, Any]) -> bool:
    return _runner_events.event_already_recorded(
      record,
      event,
      event_duplicate_key_func=self._event_duplicate_key,
    )

  def _operator_inbox_record_for_message_id(
    self,
    record: AutonomousTask,
    message_id: str,
  ) -> dict[str, Any] | None:
    return _runner_events.operator_inbox_record_for_message_id(record, message_id)

  def _parent_message_event(
    self,
    record: AutonomousTask,
    *,
    message_id: str,
    text: str,
    user_id: str,
    sent_at: float,
  ) -> dict[str, Any]:
    return _runner_events.parent_message_event(
      record,
      message_id=message_id,
      text=text,
      user_id=user_id,
      sent_at=sent_at,
      operator_inbox_record_for_message_id_func=self._operator_inbox_record_for_message_id,
      event_for_record_func=self._event_for_record,
    )

  async def _persist_and_publish_parent_message_event(
    self,
    record: AutonomousTask,
    *,
    message_id: str,
    text: str,
    user_id: str,
    sent_at: float,
  ) -> None:
    event = self._parent_message_event(
      record,
      message_id=message_id,
      text=text,
      user_id=user_id,
      sent_at=sent_at,
    )
    await self._record_and_publish_event(record, event)

  async def _record_and_publish_event(
    self,
    record: AutonomousTask,
    event: dict[str, Any],
    *,
    strict: bool = False,
  ) -> dict[str, Any] | None:
    async with record.event_record_lock:
      event_copy = self._event_for_record(record, event)
      if self._event_already_recorded(record, event_copy):
        return None
      try:
        await self._append_event_evidence(record, event_copy)
      except asyncio.CancelledError:
        raise
      except BaseException as exc:
        if not self._handle_event_append_failure(
          record,
          exc,
          strict=strict,
        ):
          return None
        raise
      if record.event_lines is None:
        record.event_lines = []
      if self._user_event_bus is None:
        record.event_lines.append(event_copy)
        return event_copy
      await self._seed_replay_buffer_for_record(record, strict=strict)
      if strict:
        await self._user_event_bus.publish(
          user_id=_record_owner_user_id(record),
          control_run_id=record.control_run_id,
          event=event_copy,
        )
        record.event_lines.append(event_copy)
        return event_copy
      record.event_lines.append(event_copy)
      try:
        await self._user_event_bus.publish(
          user_id=_record_owner_user_id(record),
          control_run_id=record.control_run_id,
          event=event_copy,
        )
      except Exception:
        pass
      return event_copy

  @staticmethod
  def _append_event_evidence_sync(
    record: AutonomousTask,
    event: dict[str, Any],
  ) -> None:
    if record.events_path is None:
      raise RuntimeError("autonomous events path is unavailable")
    if record.events_device is None or record.events_inode is None:
      file_stat, created = adopt_open_json_record_file(record.events_path)
      record.events_device = file_stat.st_dev
      record.events_inode = file_stat.st_ino
      if created:
        fsync_owned_file_directory(record.events_path)
    append_open_json_record(
      record.events_path,
      expected_device=record.events_device,
      expected_inode=record.events_inode,
      payload=event,
    )

  async def _append_event_evidence(
    self,
    record: AutonomousTask,
    event: dict[str, Any],
  ) -> None:
    worker = asyncio.create_task(
      asyncio.to_thread(self._append_event_evidence_sync, record, event)
    )
    cancelled = False
    while True:
      try:
        await asyncio.shield(worker)
        break
      except asyncio.CancelledError:
        if worker.cancelled():
          raise
        if worker.done():
          break
        cancelled = True
    if cancelled:
      raise asyncio.CancelledError

  def _handle_event_append_failure(
    self,
    record: AutonomousTask,
    error: BaseException,
    *,
    strict: bool,
  ) -> bool:
    live = record.proc is not None and record.proc.returncode is None
    if not live:
      record.events_evidence_status = "unreadable"
      _LOGGER.critical(
        "Autonomous event evidence append degraded for process-less run %s",
        record.task_id,
        exc_info=(type(error), error, error.__traceback__),
      )
      return False
    already_fenced = record.cancellation_requested and (
      isinstance(record.error, str)
      and record.error.startswith("Autonomous event evidence append failure")
    )
    error_text = _bound_reason_text(
      f"Autonomous event evidence append failure: {_err_detail(error)}"
    )
    self._stop_run_immediate(
      record,
      reason="event_append_failure",
      error=error_text,
      signal_group=not already_fenced,
    )
    return strict or not already_fenced

  async def _publish_run_state(self, record: AutonomousTask, state: str) -> None:
    await self._record_and_publish_event(
      record,
      {
        "type": "run_state_changed",
        "run_id": record.control_run_id,
        "control_run_id": record.control_run_id,
        "state": state,
        "ts": int(time.time()),
      },
    )

  async def _cleanup_run_buffer(self, record: AutonomousTask) -> None:
    if self._user_event_bus is None:
      return
    try:
      self._user_event_bus.finalize(record.user_id, record.control_run_id)
    except Exception:
      pass

  def _terminal_state_for_record(self, record: AutonomousTask) -> str:
    if record.state == "killed":
      return "cancelled"
    if record.state == "interrupted":
      return "interrupted"
    if record.state == "paused":
      return "paused"
    if record.state == "blocked":
      return "blocked"
    if record.state == "awaiting_approval":
      return "awaiting_approval"
    if record.state == "continued":
      return "continued"
    if record.state in {"completed", "finished"}:
      return "completed"
    if record.state == "failed":
      return "failed"
    return "running"

  def _is_active_process_state(self, record: AutonomousTask) -> bool:
    return record.state in _ACTIVE_AUTONOMOUS_PROCESS_STATES

  def _has_terminal_run_state(self, record: AutonomousTask, state: str) -> bool:
    for event in record.event_lines or ():
      if (
        is_root_run_event(event)
        and event.get("type") == "run_state_changed"
        and event.get("state") == state
      ):
        return True
    return False

  def _status_payload(self, record: AutonomousTask) -> dict[str, Any]:
    return _runner_status.status_payload(
      record,
      tail_lines_func=_runner_status.tail_lines,
      status_tail_lines=_STATUS_TAIL_LINES,
    )

  def _get(self, task_id: str) -> AutonomousTask:
    record = self._tasks.get(task_id)
    if record is None:
      raise ValueError(f"Unknown task_id: {task_id}")
    return record

  @staticmethod
  def _close_approval_channel(record: AutonomousTask) -> None:
    endpoint = record.approval_channel
    record.approval_channel = None
    if endpoint is not None:
      endpoint.close()

  @staticmethod
  def _child_terminal_held(record: AutonomousTask) -> bool:
    """Whether the drain holds the child's final stream.

    The channel receives the terminal EVENT together with the END that closes
    the stream, so a received terminal is the whole stream; from then until
    its acknowledgement settles, the run's outcome is the child's own and no
    cancel discards it.
    """
    if record.event_channel_ack_started:
      return True
    received = record.event_channel_records
    return bool(received) and (
      received[-1].event.get("type") in TERMINAL_EVENT_TYPES
    )

  def _find_by_control_run_id(self, control_run_id: str) -> AutonomousTask | None:
    record = self._tasks.get(control_run_id)
    if record is not None:
      return record
    return next(
      (task for task in self._tasks.values() if task.control_run_id == control_run_id),
      None,
    )

  def run_for_owner(
    self,
    control_run_id: str,
    owner_user_id: str,
  ) -> AutonomousTask | None:
    """The run with this control id when ``owner_user_id`` owns it.

    Another owner's run answers exactly as a missing one does.
    """
    record = self._find_by_control_run_id(control_run_id)
    if record is None or not record.is_owned_by(owner_user_id):
      return None
    return record

  def declined_run_for_owner(
    self,
    control_run_id: str,
    owner_user_id: str,
  ) -> DeclinedRun | None:
    """The stored row of this run that rehydrate declined, when ``owner_user_id`` owns it.

    A row the registry holds no run for: the answer names why it cannot be read.
    Another owner's row, a row naming no owner and an id no row carries all answer
    None, as ``run_for_owner`` answers a missing run.
    """
    declined = self._declined_runs.get(control_run_id) or next(
      (row for row in self._declined_runs.values() if row.task_id == control_run_id),
      None,
    )
    if declined is None or not declined.is_owned_by(owner_user_id):
      return None
    return declined

  def runs_for_owner(self, owner_user_id: str) -> list[AutonomousTask]:
    """Every run ``owner_user_id`` owns, in registration order."""
    return [
      record
      for record in self._tasks.values()
      if record.is_owned_by(owner_user_id)
    ]

  def runs_for_job(self, job_id: str, owner_user_id: str) -> list[AutonomousTask]:
    """Every run ``owner_user_id`` owns that was launched for ``job_id``,
    newest first: a job's first launch and each successor that inherited it.

    Another owner's run carrying the same id answers as no run does.
    """
    return sorted(
      (
        record
        for record in self._tasks.values()
        if record.job_id == job_id and record.is_owned_by(owner_user_id)
      ),
      key=lambda record: record.started_at,
      reverse=True,
    )

  def run_for_task(self, task_id: str) -> AutonomousTask | None:
    """The run registered under ``task_id``, whoever owns it.

    Not tenant-scoped: its one caller is the gateway's own approval-delivery
    drain, which holds a durable outbox row naming the task and binds that row
    to the run's recorded owner before it delivers. A request path reads
    ``run_for_owner``.
    """
    return self._tasks.get(task_id)

  def admitted_count(self) -> int:
    """Runs admitted for launch, including those without a process yet."""
    return self._reserved_slots

  def live_task_ids(self) -> list[str]:
    """Sorted ids of runs whose owned process is still running."""
    return sorted(
      record.task_id
      for record in self._tasks.values()
      if record.proc is not None and record.proc.returncode is None
    )

  def live_process_count_for_owner(self, owner_user_id: str) -> int:
    owner = str(owner_user_id or "").strip()
    if not owner:
      raise ValueError("owner_user_id is required for capacity accounting")
    return sum(
      1
      for record in self._tasks.values()
      if record.owner_user_id == owner
      and record.proc is not None
      and record.proc.returncode is None
    )

  def owner_capacity(self, owner_user_id: str) -> dict[str, int | str | None]:
    owner = str(owner_user_id or "").strip()
    in_flight_count = self.live_process_count_for_owner(owner)
    return {
      "owner_user_id": owner,
      "in_flight_count": in_flight_count,
      "limit": self._owner_run_limit_resolver(
        owner,
        in_flight_count,
      ),
    }

  def _append_control_record_or_fence(
    self,
    record: AutonomousTask,
    *,
    endpoint: str,
    payload: dict[str, Any],
  ) -> None:
    try:
      _append_control_record(
        record,
        endpoint=endpoint,
        payload=payload,
      )
    except AutonomousControlAppendError as exc:
      if exc.stream_recovered:
        raise
      self._stop_run_immediate(
        record,
        reason="control_append_failure",
        error=f"Unrecoverable autonomous {endpoint} append failure",
        signal_group=record.proc is not None and record.proc.returncode is None,
      )
      raise

  async def _drain_event_channel(
    self,
    task_id: str,
  ) -> ReceivedAutonomousEventStream:
    record = self._tasks.get(task_id)
    if record is None or record.event_channel is None:
      raise RuntimeError("autonomous event channel owner is unavailable")
    endpoint = record.event_channel
    from .approval_store import ApprovalExecutableBindingError
    from .control_plane.autonomous_approval_delivery import (
      admit_delegated_executable_capture,
      create_delegated_autonomous_approval,
      record_continued_executable_result,
      settle_owner_prepared_authorization,
    )

    pending_captures: dict[tuple[str, str, str], Any] = {}
    child_completion: ChildCompletion | None = None
    first_receive = True
    try:
      while True:
        # A fenced run discards the child's output; an open cancel window
        # still receives and acknowledges its terminal.
        if record.cancellation_requested and not record.cancel_window_open:
          raise asyncio.CancelledError(
            "autonomous event channel drain cancelled by run owner"
          )
        if first_receive:
          result = await asyncio.to_thread(
            endpoint.receive_next,
            unbounded_stream=True,
          )
          first_receive = False
        else:
          result = await asyncio.to_thread(endpoint.receive_next)
        if isinstance(result, AutonomousPrivateExecutableCapture):
          call_row = result.payload.get(CALL_ROW_PAYLOAD_KEY)
          if call_row is not None:
            # The child's report of one call: the lane writes the row in
            # arrival order and answers on the approval channel when asked.
            try:
              from .call_row_lane import InputContinuationFacts
              continuation = None
              if record.resumed_input_decision_id is not None:
                chain: list[str] = []
                current_id: str | None = record.control_run_id
                while current_id is not None and current_id not in chain:
                  chain.append(current_id)
                  current_id = self.input_request_parent(current_id)
                if current_id is None:
                  continuation = InputContinuationFacts(
                    decision_id=record.resumed_input_decision_id, chain=tuple(chain),
                  )
              await handle_call_row_frame(
                call_row,
                store=self._run_store,
                control_run_id=record.control_run_id,
                continuation=continuation,
                acknowledge=functools.partial(
                  self._acknowledge_call_intent, record,
                ),
              )
            finally:
              call_row = None
              result.payload.clear()
            continue
          completed_result = result.payload.get("completed_executable_result")
          if completed_result is not None:
            # The successor ran its parent-claimed call; the parent alone
            # records the exact result in its ledger.
            try:
              await record_continued_executable_result(
                store=self._approval_store,
                record=record,
                completed=completed_result,
              )
            finally:
              result.payload.clear()
            continue
          owner_settled_custody = result.payload.get("owner_settled_custody")
          if owner_settled_custody is not None:
            # A settled request the child cannot record: this parent alone
            # writes its row and prepared bytes, then delivers the decision
            # the child waits on before it applies.
            try:
              settled = await settle_owner_prepared_authorization(
                registry=self,
                store=self._approval_store,
                policy=self._approval_policy,
                record=record,
                custody=owner_settled_custody,
                app_state=self.app_state,
              )
              if (
                isinstance(settled, ChildContinueOutcome)
                and settled.status == "commercial_reauthorization_refused"
                and settled.refusal is not None
              ):
                refusal = settled.refusal
                await self._record_and_publish_event(record, event_to_dict(
                  CommercialReauthorizationRefusedEvent(
                    approval_id=owner_settled_custody["approval_id"],
                    reason_code=refusal.reason_code,
                    message=refusal.message,
                    workflow_state=refusal.workflow_state,
                    next_call=refusal.next_call,
                  )
                ))
            finally:
              owner_settled_custody = None
              result.payload.clear()
            continue
          try:
            capture = admit_delegated_executable_capture(record, result.payload)
          finally:
            result.payload.clear()
          identity = (capture.approval_id, capture.tool_call_id, capture.nonce)
          if any(
            existing[0] == identity[0]
            for existing in pending_captures
          ):
            raise ApprovalExecutableBindingError("call_identity_mismatch")
          pending_captures[identity] = capture
          del capture
          continue
        if isinstance(result, AutonomousEventRecord):
          record.event_channel_records.append(result)
          if result.event.get("type") == (
            "approval_delivery_acknowledged"
          ):
            store = self._approval_store
            if store is None:
              raise RuntimeError(
                "approval_delivery_acknowledged violated the spawn invariant: "
                "the approval channel requires an approval store"
              )
            async with record.approval_decision_lock:
              await (
                require_durable_autonomous_approval_acknowledgement(
                  store=store,
                  record=record,
                  event=result.event,
                )
              )
          elif (
            result.event.get("type") == "tool_approval_request"
            and record.approval_channel is not None
          ):
            # The delegated route's ledger writer, keyed on the run's route:
            # the channel exists exactly when this parent owns the ledger. The
            # durable row must exist before the frame is published, because
            # that is when an operator can list and vote on it. A failure here
            # fails the run loudly rather than dropping a request the child is
            # waiting on.
            if result.event.get("durable_request") is None:
              raise RuntimeError(
                "delegated autonomous approval request is missing its "
                "durable projection"
              )

            request_event = result.event
            capture_identity = (
              request_event["approval_id"],
              request_event["tool_call_id"],
              request_event["nonce"],
            )
            private_capture = pending_captures.pop(capture_identity, None)
            if private_capture is None and any(
              identity[0] == capture_identity[0]
              for identity in pending_captures
            ):
              raise ApprovalExecutableBindingError("call_identity_mismatch")
            try:
              async with record.approval_decision_lock:
                await create_delegated_autonomous_approval(
                  store=self._approval_store,
                  policy=self._approval_policy,
                  record=record,
                  event=request_event,
                  private_executable_capture=private_capture,
                )
                if task_approval_continuations(record):
                  if not self._write_task_manifest(record, checked=True):
                    raise RuntimeError("failed to persist autonomous approval continuation")
            finally:
              del private_capture
          # The child's recap carries its own log's counts; the parent's join
          # it before the run record keeps it.
          event = result.event
          if event.get("type") == "session_recap":
            event = await _recap_with_parent_measurements(record, event)
          if is_root_terminal_event(event):
            # The child's runner facts ride its sole root terminal, under the
            # ACK below. They are kept on the record only once that ACK
            # lands, and never in the event this run projects.
            child_completion = take_child_completion(event)
          projected_event = await self._record_and_publish_event(
            record,
            event,
            strict=True,
          )
          if projected_event is None:
            raise RuntimeError(
              "autonomous event channel record was suppressed as a duplicate"
            )
          record.event_channel_projected_events.append(projected_event)
          if event.get("type") == "tool_surface_declared":
            self._record_tool_surface(record, event)
          continue
        if not isinstance(result, ReceivedAutonomousEventStream):
          raise RuntimeError(
            "autonomous event channel returned an unknown receive result"
          )
        if (
          len(result.records) != len(record.event_channel_records)
          or any(
            received is not delivered
            for received, delivered in zip(
              result.records,
              record.event_channel_records,
              strict=True,
            )
          )
        ):
          raise RuntimeError(
            "autonomous event channel stream identity differs from delivered records"
          )
        record.event_channel_stream = result
        if pending_captures:
          raise ApprovalExecutableBindingError("call_identity_mismatch")
        if record.cancellation_requested and not record.cancel_window_open:
          raise asyncio.CancelledError(
            "autonomous event channel acknowledgement cancelled by run owner"
          )
        record.event_channel_ack_started = True
        acknowledgement = await asyncio.to_thread(
          endpoint.acknowledge,
          result,
        )
        record.event_channel_acknowledgement = acknowledgement
        record.child_completion = child_completion
        return result
    except BaseException:
      pending_captures.clear()
      try:
        endpoint.close()
      except Exception:
        _LOGGER.exception(
          "Autonomous event channel close failed after receive failure"
        )
      try:
        self._close_approval_channel(record)
      except Exception:
        _LOGGER.exception(
          "Autonomous approval channel close failed after event failure"
        )
      if record.proc is not None:
        self._stop_run_immediate(
          record,
          reason="event_channel_failed",
          error=None,
          signal_group=True,
          mark_cancelled=False,
          close_lifeline=False,
          abort_reserved=False,
          signal_error_prefix=(
            "autonomous event channel failed and process-group ownership "
            "could not be confirmed"
          ),
        )
      raise

  async def _read_owned_process_sentinel_status(
    self,
    record: AutonomousTask,
  ) -> int:
    if record.proc is None:
      raise RuntimeError("autonomous process sentinel is unavailable")
    stderr = getattr(record.proc, "stderr", None)
    if stderr is None:
      # Test doubles model the target process directly. Production sentinels
      # always own a private stderr status pipe.
      return await record.proc.wait()
    line = await stderr.readline()
    if not line:
      raise RuntimeError(
        "autonomous process sentinel closed before reporting child status"
      )
    if len(line) > 4096:
      raise RuntimeError("autonomous process sentinel status exceeds 4096 bytes")
    try:
      payload = json.loads(line)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
      raise RuntimeError("autonomous process sentinel status is malformed") from exc
    if not isinstance(payload, dict) or payload.get("version") != 1:
      raise RuntimeError("autonomous process sentinel status version is invalid")
    kind = payload.get("kind")
    if kind == "error":
      if set(payload) != {"error", "kind", "version"}:
        raise RuntimeError("autonomous process sentinel error status is malformed")
      error = payload.get("error")
      if not isinstance(error, str) or not error:
        raise RuntimeError("autonomous process sentinel error is invalid")
      if error == "child_output_projection_failed" or error.startswith(
        "credential_boundary_registration_failed:"
      ):
        record_package_counter("secret_boundary_sanitization_failed")
      raise RuntimeError(f"autonomous process sentinel failed: {error}")
    if kind != "exited" or set(payload) != {
      "kind",
      "returncode",
      "version",
    }:
      raise RuntimeError("autonomous process sentinel exit status is malformed")
    returncode = payload.get("returncode")
    if (
      isinstance(returncode, bool)
      or not isinstance(returncode, int)
      or returncode < -255
      or returncode > 255
    ):
      raise RuntimeError(
        "autonomous process sentinel child returncode is invalid"
      )
    return returncode

  def _checked_manifest_write(
    self,
    record: AutonomousTask,
    *,
    phase: str,
  ) -> bool:
    try:
      return bool(
        self._write_task_manifest(
          record,
          checked=True,
        )
      )
    except Exception:
      _LOGGER.exception(
        "Autonomous task manifest writer raised during %s for %s",
        phase,
        record.task_id,
      )
      return False

  def _durably_remove_or_quarantine_terminal_manifest(
    self,
    record: AutonomousTask,
  ) -> bool:
    try:
      if self._delete_task_manifest(record.task_id):
        return True
    except Exception:
      _LOGGER.exception(
        "Autonomous task manifest deletion raised for fenced run %s",
        record.task_id,
      )
    try:
      return bool(self._quarantine_task_manifest(record.task_id))
    except Exception:
      _LOGGER.exception(
        "Autonomous task manifest quarantine raised for fenced run %s",
        record.task_id,
      )
      return False

  def _commit_terminal_manifest_or_fence(
    self,
    record: AutonomousTask,
  ) -> bool:
    record.terminal_writer = "owner_reap"
    record.terminal_manifest_committed = False
    intended_state = record.state
    if self._checked_manifest_write(
      record,
      phase="terminal outcome commit",
    ):
      record.terminal_manifest_committed = True
      return True

    record.state = "failed"
    record.terminal_reason = None
    record.error = (
      "autonomous terminal manifest commit failed; "
      f"run fenced from {intended_state} outcome"
    )
    record.completed_at = record.completed_at or time.time()
    if self._checked_manifest_write(
      record,
      phase="terminal persistence-failure commit",
    ):
      record.terminal_manifest_committed = True
      return True

    record.error = (
      "autonomous terminal manifest commit failed and the fenced failure "
      "outcome could not be durably persisted"
    )
    if self._durably_remove_or_quarantine_terminal_manifest(record):
      _LOGGER.critical(
        "Removed or quarantined stale active manifest for unhealthy "
        "autonomous run %s after terminal persistence failure",
        record.task_id,
      )
    else:
      record.error = (
        f"{record.error}; stale active manifest removal/quarantine also failed"
      )
      _LOGGER.critical(
        "Autonomous run %s is unhealthy: terminal outcome could not be "
        "persisted and its stale active manifest could not be fenced",
        record.task_id,
      )
    return False

  @staticmethod
  def _child_failure_disposition(
    record: AutonomousTask,
    exit_code: int | None,
  ) -> str | None:
    """The child's own failure, always led by its exit code when one exists.

    Teardown paths may have stashed gateway-side context in ``record.error``
    before the terminal disposition runs; that context is kept, but it must
    never displace the child's observed exit code.
    """
    child_failure = record.error
    if exit_code in (None, 0):
      return child_failure
    exit_text = f"Process exited with code {exit_code}"
    if child_failure is None:
      return exit_text
    if exit_text in child_failure:
      return child_failure
    return f"{exit_text}; {child_failure}"

  async def _reap(self, task_id: str) -> None:
    """Supervised reap: a child process exit must always settle the record.

    ``_reap_owned_process`` observes the owned process and commits the
    terminal outcome. If it raises anything unexpected (e.g. an OS-level
    signalling failure during cleanup), nothing else will ever flip the run
    record out of its active state, so the crash is converted into a forced
    terminal failure instead of a permanently "running" zombie.
    """
    try:
      await self._reap_owned_process(task_id)
    except asyncio.CancelledError:
      raise
    except BaseException as reaper_crash:
      _LOGGER.exception(
        "Autonomous reaper crashed for %s; forcing terminal disposition",
        task_id,
      )
      await self._force_terminal_disposition_after_reaper_crash(
        task_id,
        reaper_crash,
      )

  async def _force_terminal_disposition_after_reaper_crash(
    self,
    task_id: str,
    reaper_crash: BaseException,
  ) -> None:
    record = self._tasks.get(task_id)
    if record is None:
      return
    # Best-effort teardown of whatever the crashed reaper left open. The
    # terminal manifest commit below is the one step that must happen.
    self._close_owner_lifeline(record)
    try:
      self._close_approval_channel(record)
    except Exception:
      _LOGGER.exception(
        "Autonomous approval channel close failed after reaper crash"
      )
    if record.event_channel is not None:
      try:
        record.event_channel.close()
      except Exception:
        _LOGGER.exception(
          "Autonomous event channel close failed after reaper crash"
        )
    if record.proc is not None and record.proc.returncode is None:
      try:
        self._signal_owned_process_group(record, signal.SIGKILL)
      except Exception:
        _LOGGER.exception(
          "Autonomous process-group kill failed after reaper crash"
        )
    observer_tasks = [
      task
      for task in (record.sentinel_status_task, record.event_channel_task)
      if task is not None
    ]
    for task in observer_tasks:
      if not task.done():
        task.cancel()
    if observer_tasks:
      await asyncio.gather(*observer_tasks, return_exceptions=True)
    try:
      release_claim_broker(record)
    except Exception:
      _LOGGER.exception(
        "Autonomous claim broker close failed after reaper crash"
      )
    await self._expire_autonomous_gateway_session(record)
    if record.exit_code is None and record.proc is not None:
      observed_returncode = record.proc.returncode
      if isinstance(observed_returncode, int):
        record.exit_code = observed_returncode
    if self._is_active_process_state(record):
      record.state = "failed"
      # The child's disposition must not be masked by the reaper's own crash.
      child_failure = self._child_failure_disposition(
        record,
        record.exit_code,
      )
      crash_failure = _bound_reason_text(
        f"reaper crashed: {_exc_reason(reaper_crash)}"
      )
      if child_failure is None:
        record.error = crash_failure
      else:
        record.error = _bound_reason_text(
          f"{child_failure}; {crash_failure}"
        )
      record.completed_at = time.time()
    else:
      record.completed_at = record.completed_at or time.time()
    terminal_manifest_committed = self._commit_terminal_manifest_or_fence(
      record
    )
    if record.log_handle is not None:
      record.log_handle.close()
      record.log_handle = None
    await self._release_slot(record)
    if record.state in AUTONOMOUS_TERMINAL_STATES:
      await self._close_pending_approvals(record)
    if terminal_manifest_committed:
      try:
        terminal_state = self._terminal_state_for_record(record)
        if (
          terminal_state != "running"
          and not self._has_terminal_run_state(record, terminal_state)
        ):
          await self._publish_run_state(record, terminal_state)
        if terminal_state != "running":
          await self._cleanup_run_buffer(record)
      except Exception:
        _LOGGER.exception(
          "Autonomous terminal run-state publish failed after reaper crash"
        )

  async def _reap_owned_process(self, task_id: str) -> None:
    record = self._tasks.get(task_id)
    if record is None or record.proc is None:
      return
    process_error: BaseException | None = None
    channel_error: BaseException | None = None
    cleanup_error: Exception | None = None
    exit_code: int | None = None

    def close_approval_channel() -> None:
      nonlocal cleanup_error
      try:
        self._close_approval_channel(record)
      except Exception as exc:
        if cleanup_error is None:
          cleanup_error = exc

    def close_event_channel() -> None:
      nonlocal cleanup_error
      if record.event_channel is None:
        return
      try:
        record.event_channel.close()
      except Exception as exc:
        if cleanup_error is None:
          cleanup_error = exc

    def interrupt_event_channel(*, collateral: bool = False) -> None:
      nonlocal cleanup_error
      if record.event_channel is None:
        return
      try:
        # Aborting the endpoint makes its blocked reader raise a transport or
        # protocol error, not a cancellation. When the abort is cleanup for an
        # already-failed or cancelled run, mark the pending reader before it
        # so that error is collateral and cannot replace the run's cause. A
        # reader that outlived a clean process exit is still a channel failure.
        if (
          collateral
          and channel_task is not None
          and not channel_task.done()
        ):
          interrupted_channel_tasks.add(channel_task)
        record.event_channel.interrupt()
      except Exception as exc:
        if cleanup_error is None:
          cleanup_error = exc

    process_status_task = asyncio.create_task(
      self._read_owned_process_sentinel_status(record)
    )
    record.sentinel_status_task = process_status_task
    channel_task = record.event_channel_task
    wait_tasks: set[asyncio.Task[Any]] = {process_status_task}
    cleanup_cancelled_tasks: set[asyncio.Task[Any]] = set()
    interrupted_channel_tasks: set[asyncio.Task[Any]] = set()
    if channel_task is None:
      channel_error = RuntimeError(
        "autonomous event channel drain task is unavailable"
      )
    else:
      wait_tasks.add(channel_task)

    process_settled = False
    channel_settled = channel_task is None
    group_fence_attempted = False

    def harvest(tasks: set[asyncio.Task[Any]]) -> None:
      nonlocal channel_error, channel_settled, exit_code
      nonlocal process_error, process_settled
      for task in tasks:
        if task is process_status_task:
          process_settled = True
          try:
            exit_code = process_status_task.result()
          except BaseException as exc:
            if process_error is None:
              process_error = exc
        elif task is channel_task:
          channel_settled = True
          try:
            task.result()
          except BaseException as exc:
            # Only an error the aborted reader raises because cleanup
            # interrupted it, or the cancellation cleanup itself delivers, is
            # collateral; an error raised before cleanup began is a genuine
            # channel failure.
            collateral = (
              task in interrupted_channel_tasks and isinstance(exc, Exception)
            ) or (
              isinstance(exc, asyncio.CancelledError)
              and task in cleanup_cancelled_tasks
            )
            if channel_error is None and not collateral:
              channel_error = exc

    # A cancel whose shutdown window is open is not yet accepted for teardown:
    # the child may still deliver its terminal. The cancel closes the window.
    accepted_cancellation = (
      record.cancellation_requested
      and not record.cancel_window_open
      and not record.event_channel_ack_started
    )
    while not accepted_cancellation:
      pending = {
        task
        for task in wait_tasks
        if not (
          (task is process_status_task and process_settled)
          or (task is channel_task and channel_settled)
        )
      }
      if not pending:
        break
      done, _ = await asyncio.wait(
        pending,
        return_when=asyncio.FIRST_COMPLETED,
      )
      # Harvest every completion in this wake before applying precedence.
      harvest(done)
      accepted_cancellation = (
        record.cancellation_requested
        and not record.cancel_window_open
        and not record.event_channel_ack_started
      )
      if accepted_cancellation:
        break
      if process_settled and process_error is None:
        group_fence_attempted = True
        try:
          self._signal_owned_process_group(record, signal.SIGKILL)
        except RuntimeError as exc:
          if cleanup_error is None:
            cleanup_error = exc
      if channel_error is not None:
        break
      if process_settled:
        if process_error is None:
          if not channel_settled and channel_task is not None:
            try:
              await asyncio.wait_for(
                asyncio.shield(channel_task),
                timeout=_POST_EXIT_SETTLE_SECONDS,
              )
            except asyncio.TimeoutError:
              interrupt_event_channel()
              await asyncio.gather(channel_task, return_exceptions=True)
            except BaseException:
              # The result is harvested below so channel errors retain their
              # prescribed precedence over a valid process settlement.
              pass
            if channel_task.done():
              harvest({channel_task})
        break

    if (
      accepted_cancellation
      or process_error is not None
      or channel_error is not None
    ):
      close_approval_channel()
      interrupt_event_channel(collateral=True)
      if record.proc.returncode is None:
        try:
          self._signal_owned_process_group(record, signal.SIGTERM)
        except RuntimeError as exc:
          if cleanup_error is None:
            cleanup_error = exc
      pending = {task for task in wait_tasks if not task.done()}
      if pending:
        done, _ = await asyncio.wait(
          pending,
          timeout=_SPAWN_CLEANUP_GRACE_SEC,
        )
        harvest(done)

    sentinel_stderr = getattr(record.proc, "stderr", None)
    self._close_owner_lifeline(record)
    sentinel_was_live_for_cleanup = record.proc.returncode is None
    if not group_fence_attempted and record.proc.returncode is None:
      try:
        self._signal_owned_process_group(record, signal.SIGKILL)
      except RuntimeError as exc:
        if cleanup_error is None:
          cleanup_error = exc
    elif (
      not group_fence_attempted
      and sentinel_stderr is not None
      and process_error is None
      and not accepted_cancellation
    ):
      process_error = RuntimeError(
        "autonomous process sentinel exited before final group cleanup"
      )

    try:
      await asyncio.wait_for(
        record.proc.wait(),
        timeout=_SPAWN_CLEANUP_GRACE_SEC,
      )
    except asyncio.TimeoutError:
      if cleanup_error is None:
        cleanup_error = RuntimeError(
          "autonomous process sentinel did not exit after final group cleanup"
        )
    except Exception as exc:
      if cleanup_error is None:
        cleanup_error = exc

    if (
      accepted_cancellation
      and exit_code is None
      and record.proc.returncode is not None
    ):
      # The cancellation kill takes the sentinel with its child, so its status
      # line never arrives (EOF), or the read is still pending when the cleanup
      # window closes under load: no child status is harvested. The observed
      # process-group exit is then the run's exit, so "killed" always reports
      # how the process ended.
      exit_code = record.proc.returncode

    if (
      sentinel_was_live_for_cleanup
      and not record.process_group_kill_delivered
      and record.proc.returncode != -signal.SIGKILL
      and cleanup_error is None
    ):
      cleanup_error = RuntimeError(
        "autonomous process sentinel was not live for final group cleanup"
      )

    close_event_channel()
    close_approval_channel()
    for task in wait_tasks:
      if not task.done():
        cleanup_cancelled_tasks.add(task)
        task.cancel()
    await asyncio.gather(*wait_tasks, return_exceptions=True)
    harvest({task for task in wait_tasks if task.done()})

    try:
      release_claim_broker(record)
    except Exception as exc:
      if cleanup_error is None:
        cleanup_error = exc

    # The process group is ended: the rows its child reported are final. Read
    # before the terminal state is set, so no read sees a terminal run whose
    # manifest is not yet committed.
    unresolved_calls = await read_unresolved_calls(
      self._run_store,
      record.control_run_id,
      approval_of=lambda call: self._call_approval(record, call),
    )

    await self._expire_autonomous_gateway_session(record)

    # What this reaper itself established about the process it ended, kept
    # with the terminal manifest whether or not the child reported. A leader
    # reaped with no group kill delivered (the child exited by itself, or the
    # kill found the group already gone) may have left descendants: the bounded
    # probe of the recorded group says whether any remain. Only "no such
    # process" is recorded. The probe also answers ``observed_reboot`` when the
    # recorded boot is not this host's, which a live reap of a child this
    # process spawned cannot meet; it is not this reap's observation, so None.
    # It is awaited here, with the other awaited work, before the terminal state
    # is set below: no read sees a terminal run whose manifest is not committed.
    process_reaped = record.proc.returncode is not None
    group_kill_confirmed = record.process_group_kill_delivered
    group_observation: Literal["observed_empty"] | None = None
    if process_reaped and not group_kill_confirmed:
      if await asyncio.to_thread(self._observe_recorded_group, record) == "observed_empty":
        group_observation = "observed_empty"

    record.exit_code = exit_code
    if self._is_active_process_state(record):
      if (
        record.cancellation_requested
        and cleanup_error is None
      ):
        # Cancellation owns the terminal disposition once accepted while the
        # run is active. Tearing down the owned process group intentionally
        # aborts both the sentinel status pipe and unacknowledged event stream;
        # those protocol errors are expected. Cleanup failures remain fatal so
        # "killed" is never reported while an owned process may still be live.
        record.state = "killed"
        record.error = record.error or "Process terminated by user"
      elif cleanup_error is not None:
        record.state = "failed"
        # A cleanup failure must not mask why the child itself failed; the
        # child's disposition is the diagnostic that matters to the caller.
        child_failure = self._child_failure_disposition(record, exit_code)
        if child_failure is None:
          record.error = _bound_reason_text(f"reaper failed: {_err_detail(cleanup_error)}")
        else:
          record.error = _bound_reason_text(
            f"{child_failure}; reaper also failed: {_err_detail(cleanup_error)}"
          )
      elif channel_error is not None:
        record.state = "failed"
        # The event channel tearing down is expected collateral when the
        # child process dies before sending any events; the child's own
        # disposition is the diagnostic that matters and must not be masked.
        child_failure = self._child_failure_disposition(record, exit_code)
        channel_failure = _bound_reason_text(
          f"autonomous event channel failed: {_exc_reason(channel_error)}"
        )
        if child_failure is None:
          record.error = channel_failure
        else:
          record.error = _bound_reason_text(
            f"{child_failure}; {channel_failure}"
          )
      elif process_error is not None:
        record.state = "failed"
        child_failure = self._child_failure_disposition(record, exit_code)
        if child_failure is None:
          record.error = _bound_reason_text(f"reaper failed: {_err_detail(process_error)}")
        else:
          record.error = _bound_reason_text(
            f"{child_failure}; reaper also failed: {_err_detail(process_error)}"
          )
      elif exit_code == 0:
        record.state = "completed"
      else:
        record.state = "failed"
        record.error = record.error or f"Process exited with code {exit_code}"
      record.completed_at = time.time()
    else:
      record.completed_at = record.completed_at or time.time()

    approval_delivery_quarantined = (
      record.approval_delivery_quarantined
      or (
        record.state == "failed"
        and isinstance(record.error, str)
        and record.error.startswith(
          "approval_delivery_quarantined:"
        )
      )
    )
    if (
      process_error is None
      and channel_error is None
      and cleanup_error is None
      and not approval_delivery_quarantined
    ):
      self._apply_terminal_event_state(record)
    record.process_reap = ProcessReap(
      schema_version=3,
      child_exit_status=_sentinel_child_status(process_status_task),
      process_reaped=process_reaped,
      group_kill_confirmed=group_kill_confirmed,
      group_observation=group_observation,
      unresolved_calls=unresolved_calls,
    )
    if record.state == "awaiting_approval":
      await _hold_parked_journal_on_replica(record.control_run_id, record.approval_continuation)
    terminal_manifest_committed = self._commit_terminal_manifest_or_fence(
      record
    )

    if record.log_handle is not None:
      record.log_handle.close()
      record.log_handle = None

    await self._release_slot(record)
    close_event_channel()
    close_approval_channel()
    if record.state in AUTONOMOUS_TERMINAL_STATES:
      await self._close_pending_approvals(record)
    if terminal_manifest_committed:
      terminal_state = self._terminal_state_for_record(record)
      if (
        terminal_state != "running"
        and not self._has_terminal_run_state(record, terminal_state)
      ):
        await self._publish_run_state(record, terminal_state)
      if record.state in AUTONOMOUS_TERMINAL_STATES:
        await self._cleanup_run_buffer(record)
      if record.state == "awaiting_approval" and self.app_state is not None:
        from .control_plane.autonomous_approval_drainer import (
          wake_autonomous_approval_delivery,
        )

        wake_autonomous_approval_delivery(self.app_state)

  async def _call_approval(self, record: AutonomousTask, call: StoredCall) -> CallApproval:
    """What this run's approval row says about one of its calls, read from the store by the row's approval id.

    A call row names its approval when its child reported the park; a provider's
    tool call id can repeat within a run and is never the match. The store answers
    only this run's row under that id: another run's or user's is no row. A row
    naming none is not gated: no approval-store read, and a call whose park
    report was lost reads as undecided, never wrongly decided.
    """
    if call.approval_id is None:
      return "not_gated"
    store = self._approval_store
    if store is None:
      return "unavailable"
    try:
      row = await store.get_for_run(
        call.approval_id,
        owner_user_id=_record_owner_user_id(record),
        request_id=record.control_run_id,
      )
    except Exception:
      _LOGGER.exception(
        "Approval row %s of call %s of reaped run %s could not be read",
        call.approval_id,
        call.tool_call_id,
        record.control_run_id,
      )
      return "unavailable"
    if row is None:
      return "not_gated"
    return "let_run" if row.state in ("approved", "auto_approved") else "not_run"

  async def _close_pending_approvals(
    self,
    record: AutonomousTask,
    *,
    approval_store: Any | None = None,
    schedule_retry: bool = True,
    cancel_requested: bool = False,
  ) -> str | None:
    """Close a run's pending asks and retain failures for in-process retry."""
    store = self._approval_store if approval_store is None else approval_store
    if store is None:
      self._pending_approval_close_cancel_requested.discard(record.task_id)
      err = "approval store unavailable"
      self._pending_approval_close_errors[record.task_id] = err
      return err
    canonical_state = canonical_control_run_state(record.state)
    is_cancelled_run = (
      canonical_state == "cancelled"
      or (record.cancellation_requested and canonical_state != "completed")
    )
    cancel_close_requested = (
      cancel_requested or record.task_id in self._pending_approval_close_cancel_requested
    )
    if cancel_requested:
      existing_retry = self._pending_approval_close_retry_tasks.get(record.task_id)
      if existing_retry is not None and not existing_retry.done():
        self._pending_approval_close_cancel_requested.add(record.task_id)
    reason = (
      RUN_CANCELLED_REASON
      if is_cancelled_run or (cancel_close_requested and canonical_state != "completed")
      else RUN_ENDED_REASON
    )
    try:
      owner_user_id = _record_owner_user_id(record)
      pending = await store.list_pending_requests_for_run(
        user_id=owner_user_id,
        request_id=record.control_run_id,
        run_id=record.control_run_id,
        session_id=record.session_id,
      )
    except Exception as exc:
      _LOGGER.error(
        "Pending approvals of ended autonomous run %s were not closed: "
        "could not read pending rows: %s",
        record.control_run_id,
        exc,
        exc_info=True,
      )
      err = _exc_reason(exc)
      self._pending_approval_close_errors[record.task_id] = err
      if schedule_retry:
        if cancel_close_requested:
          self._pending_approval_close_cancel_requested.add(record.task_id)
        self._ensure_pending_approval_close_retry(record, approval_store=store)
      return err
    errors: list[str] = []
    for request in pending:
      try:
        # The read pinned the run by user, request, run and session. The
        # row's own tool call and channel only satisfy the transition's
        # compare; its state check is what still guards the write.
        cancel_fn: Callable[..., Awaitable[Any]] | None = getattr(store, "cancel_undecided", None)
        if callable(cancel_fn):
          outcome = await cancel_fn(
            request.approval_id,
            cancellation_id=f"cancel:run-end:{record.control_run_id}:{request.approval_id}",
            expected_tool_call_id=request.tool_call_id,
            expected_user_id=owner_user_id,
            expected_request_id=record.control_run_id,
            expected_run_id=record.control_run_id,
            expected_session_id=record.session_id,
            expected_channel=request.channel,
            decider_id=owner_user_id,
            decision_reason=reason,
            requested_by=owner_user_id,
          )
          updated = getattr(outcome, "request", None) or request
          matched = getattr(outcome, "outcome", None) != "refused"
        else:
          updated, _transitioned, matched = await store.terminalize_pending_for_cancellation(
            request.approval_id,
            expected_tool_call_id=request.tool_call_id,
            expected_user_id=owner_user_id,
            expected_request_id=record.control_run_id,
            expected_run_id=record.control_run_id,
            expected_session_id=record.session_id,
            expected_channel=request.channel,
            decider_id=owner_user_id,
            decision_reason=reason,
          )
        if not matched or updated.state == "pending_user":
          err = f"Pending approval {request.approval_id} remained {updated.state}"
          errors.append(err)
          _LOGGER.error("%s of ended autonomous run %s", err, record.control_run_id)
      except Exception as exc:
        _LOGGER.exception(
          "Pending approval %s of ended autonomous run %s was not closed",
          request.approval_id,
          record.control_run_id,
        )
        errors.append(_exc_reason(exc))
    if is_cancelled_run and not record.shutdown_requested:
      try:
        unacknowledged = await store.list_unacknowledged_approved_requests_for_run(
          user_id=owner_user_id,
          request_id=record.control_run_id,
          run_id=record.control_run_id,
          session_id=record.session_id,
        )
      except Exception as exc:
        _LOGGER.exception(
          "Undelivered approvals of cancelled autonomous run %s could not be read",
          record.control_run_id,
        )
        errors.append(_exc_reason(exc))
      else:
        for existing_req in unacknowledged:
          try:
            quarantine_fn: Callable[..., Awaitable[Any]] | None = getattr(store, "quarantine_ask", None)
            if callable(quarantine_fn):
              q_outcome = await quarantine_fn(
                existing_req.approval_id,
                cancellation_id=f"quarantine:run-end:{record.control_run_id}:{existing_req.approval_id}",
                expected_tool_call_id=existing_req.tool_call_id,
                expected_user_id=owner_user_id,
                expected_request_id=record.control_run_id,
                expected_run_id=record.control_run_id,
                expected_session_id=record.session_id,
                expected_channel=existing_req.channel,
                decider_id=owner_user_id,
                decision_reason=reason,
                requested_by=owner_user_id,
              )
              if getattr(q_outcome, "outcome", None) == "refused":
                refusal_code = getattr(q_outcome, "refusal_code", None) or "refused"
                _LOGGER.warning(
                  "Quarantine of approval %s for cancelled autonomous run %s was refused (%s)",
                  existing_req.approval_id,
                  record.control_run_id,
                  refusal_code,
                )
                errors.append(f"quarantine_refused:{existing_req.approval_id}:{refusal_code}")
            else:
              await store.fence_persistent_grants_for_cancellation(
                existing_req.approval_id,
                expected_tool_call_id=existing_req.tool_call_id,
                expected_user_id=owner_user_id,
                expected_request_id=record.control_run_id,
                expected_run_id=record.control_run_id,
                expected_session_id=record.session_id,
                expected_channel=existing_req.channel,
              )
          except Exception as exc:
            _LOGGER.exception(
              "Persistent grant fence for approval %s of cancelled autonomous run %s failed",
              existing_req.approval_id,
              record.control_run_id,
            )
            errors.append(_exc_reason(exc))
    if errors:
      err = _bound_reason_text("; ".join(errors))
      self._pending_approval_close_errors[record.task_id] = err
      if schedule_retry:
        if cancel_close_requested:
          self._pending_approval_close_cancel_requested.add(record.task_id)
        self._ensure_pending_approval_close_retry(record, approval_store=store)
      return err
    self._pending_approval_close_errors.pop(record.task_id, None)
    self._pending_approval_close_cancel_requested.discard(record.task_id)
    return None

  def _ensure_pending_approval_close_retry(
    self,
    record: AutonomousTask,
    *,
    approval_store: Any | None = None,
  ) -> None:
    existing = self._pending_approval_close_retry_tasks.get(record.task_id)
    if existing is not None and not existing.done():
      return

    async def retry() -> None:
      attempt = 0
      try:
        while True:
          delay = (
            self._approval_close_retry_max_sec
            if attempt >= 10
            else min(
              self._approval_close_retry_max_sec,
              self._approval_close_retry_base_sec * (2 ** attempt),
            )
          )
          await asyncio.sleep(delay)
          err = await self._close_pending_approvals(
            record,
            approval_store=approval_store,
            schedule_retry=False,
          )
          if err is None:
            break
          attempt = min(attempt + 1, 10)
      finally:
        if self._pending_approval_close_retry_tasks.get(record.task_id) is asyncio.current_task():
          self._pending_approval_close_retry_tasks.pop(record.task_id, None)
          self._pending_approval_close_cancel_requested.discard(record.task_id)

    self._pending_approval_close_retry_tasks[record.task_id] = asyncio.create_task(retry())

  async def close_pending_approvals_for_cancel(
    self,
    record: AutonomousTask,
    *,
    approval_store: Any | None = None,
  ) -> str | None:
    return await self._close_pending_approvals(
      record,
      approval_store=approval_store,
      schedule_retry=True,
      cancel_requested=True,
    )

  async def close_pending_approvals_of_terminal_runs(self) -> None:
    """Startup pass: no run that ended before this process started keeps a pending ask.

    Reconciles against the owner's open-ask set once per owner when the store
    supports ``list_pending_run_identities_for_owner``, avoiding one store read
    per historical ended run without weakening owner isolation.
    """
    terminal_records = [
      record for record in list(self._tasks.values())
      if record.state in AUTONOMOUS_TERMINAL_STATES
    ]
    if not terminal_records:
      return
    store = self._approval_store
    list_owner_runs = (
      getattr(store, "list_pending_run_identities_for_owner", None)
      if store is not None else None
    )
    if list_owner_runs is None:
      for record in terminal_records:
        await self._close_pending_approvals(record)
      return
    by_owner: dict[str, list[AutonomousTask]] = {}
    for record in terminal_records:
      owner_user_id = str(record.owner_user_id or "").strip()
      by_owner.setdefault(owner_user_id, []).append(record)
    for owner_user_id, records in by_owner.items():
      if not owner_user_id:
        for record in records:
          await self._close_pending_approvals(record)
        continue
      try:
        pending_identities = await list_owner_runs(user_id=owner_user_id)
      except Exception:
        _LOGGER.exception(
          "Startup pending-approval reconciliation query failed for owner %s; falling back per run",
          owner_user_id,
        )
        for record in records:
          await self._close_pending_approvals(record)
        continue
      for record in records:
        identity = (record.control_run_id, record.control_run_id, record.session_id)
        if identity in pending_identities:
          await self._close_pending_approvals(record)

  async def close_pending_approvals_of_ended_run(
    self,
    control_run_id: str,
    owner_user_id: str,
    *,
    approval_store: Any | None = None,
  ) -> bool:
    """Close the pending asks of an ended run a vote just met; the doors' entry.

    True when the run is this owner's and terminal, and its close ran; False
    for an unknown run, another owner's run, or a run that has not ended. The
    close is the one writer of an ended run's ask: a door asks for it here
    instead of recording a vote on a row no process is left to receive.
    """
    ended, _ = await self.close_pending_approvals_of_ended_run_for_read(
      control_run_id,
      owner_user_id,
      approval_store=approval_store,
    )
    return ended

  async def close_pending_approvals_of_ended_run_for_read(
    self,
    control_run_id: str,
    owner_user_id: str,
    *,
    approval_store: Any | None = None,
  ) -> tuple[bool, str | None]:
    """Close the pending asks of an ended run met by a job read, returning `(ended, close_error)`."""
    record = self.run_for_owner(control_run_id, owner_user_id)
    if record is None or record.state not in AUTONOMOUS_TERMINAL_STATES:
      return False, None
    return True, await self._close_pending_approvals(record, approval_store=approval_store)

  def status(self, task_id: str) -> dict[str, Any]:
    return self._status_payload(self._get(task_id))

  async def wait(self, task_id: str, *, timeout_sec: float) -> dict[str, Any]:
    record = self._get(task_id)
    if self._is_active_process_state(record) and record.reaper_task is not None:
      try:
        await asyncio.wait_for(asyncio.shield(record.reaper_task), timeout=float(timeout_sec))
      except asyncio.TimeoutError:
        pass
    return self._status_payload(record)

  def logs(self, task_id: str, *, tail: int = 200) -> dict[str, Any]:
    record = self._get(task_id)
    lines, total_lines = _runner_status.tail_lines(record.log_path, int(tail))
    return {
      "task_id": record.task_id,
      "log_path": str(record.log_path),
      "lines": lines,
      "total_lines": total_lines,
    }

  async def send_operator_answer(self, control_run_id: str, *, user_id: str,
                                 channel: str | None = None, answer: Any) -> dict[str, Any]:
    from agent_workflow_contracts.input_requests import RequestedInputAdapter, AnswerValueAdapter, answer_fits
    from agent_workflow_contracts.models import sha256_digest
    record = self._find_by_control_run_id(control_run_id)
    if record is None or _record_owner_user_id(record) != user_id:
      raise PermissionError("Run not found")
    normalized_channel = channel.strip().lower() if isinstance(channel, str) and channel.strip() else None
    if record.channel is not None and normalized_channel != record.channel:
      raise PermissionError("Run not found")
    if record.state not in {"running", "waiting", "approval_pending"} or (
      record.proc is not None and record.proc.returncode is not None
    ) or (record.event_lines is not None and any(
      is_root_terminal_event(event) and event.get("type") == "stream_complete" for event in record.event_lines
    )):
      raise RuntimeError("Autonomous run is not accepting answers")
    if record.operator_inbox_path is None:
      raise RuntimeError("Autonomous operator inbox unavailable")
    async with record.operator_message_lock:
      rows = self._run_store.input_requests(control_run_id)
      row = next((row for row in rows if row["decision_id"] == answer.decision_id), None)
      if row is None or row["tool_call_id"] != answer.tool_call_id or (
        row["outcome"] is not None and row["acknowledged_at"] is None
      ):
        raise ValueError("autonomous_input_request_not_answerable")
      value = AnswerValueAdapter.validate_json(json.dumps(answer.answer))
      answer_fits(RequestedInputAdapter.validate_json(row["request_json"]), value)
      payload = value.model_dump(mode="json")
      digest = sha256_digest(payload)
      if row["answer_digest"] is not None and row["answer_digest"] != digest:
        raise ValueError("input_answer_digest_mismatch")
      inbox_records, inbox_bytes = _control_record_snapshot(
        record, endpoint="operator_inbox", kinds=AUTONOMOUS_OPERATOR_INBOX_RECORD_KINDS,
      )
      existing = next((item for item in inbox_records if item["kind"] == "operator_answer"
                       and item["decision_id"] == answer.decision_id), None)
      if existing is not None:
        if existing["answer"] != payload or existing["tool_call_id"] != answer.tool_call_id:
          raise ValueError("input_answer_digest_mismatch")
        status = "duplicate"
      else:
        inbox_record = {
          "version": 1, "kind": "operator_answer", "task_id": record.task_id,
          "control_run_id": record.control_run_id, "session_id": record.session_id,
          "channel_id": record.channel_id, "decision_id": answer.decision_id,
          "tool_call_id": answer.tool_call_id, "answer": payload, "sent_at_ns": time.time_ns(),
        }
        if inbox_bytes + len(encode_closed_control_record(inbox_record)) > AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT:
          raise RuntimeError("autonomous operator inbox exceeds its aggregate byte quota")
        self._append_control_record_or_fence(record, endpoint="operator_inbox", payload=inbox_record)
        status = "delivered"
      # No `await` between the inbox append and `deliver_input_answer`: the parent loop must not run
      # `handle_call_row_frame` for the child's `input_answer_received` before `delivered_at` is set.
      # A crash between them leaves the record in the inbox; a resend takes the `existing` branch above
      # and commits `deliver_input_answer`.
      if not self._run_store.deliver_input_answer(answer.decision_id, digest, time.time()):
        raise ValueError("input_answer_digest_mismatch")
      return {"task_id": record.task_id, "run_id": record.control_run_id,
              "decision_id": answer.decision_id, "delivery_status": status}

  async def send_operator_message(
    self,
    control_run_id: str,
    *,
    user_id: str,
    channel: str | None = None,
    message: str,
    message_id: str | None = None,
  ) -> dict[str, Any]:
    from .control_plane.runs_models import validate_operator_message_id

    record = self._find_by_control_run_id(control_run_id)
    if record is None:
      raise ValueError(f"Unknown control_run_id: {control_run_id}")
    if _record_owner_user_id(record) != user_id:
      raise PermissionError("Run not found")

    normalized_channel = channel.strip().lower() if isinstance(channel, str) and channel.strip() else None
    if record.channel is not None and normalized_channel != record.channel:
      raise PermissionError("Run not found")

    if record.state not in {"running", "waiting", "approval_pending"} or (
      record.proc is not None and record.proc.returncode is not None
    ):
      raise RuntimeError("Autonomous run is not accepting messages")
    if record.event_lines is not None and any(
      is_root_terminal_event(event)
      and event.get("type") == "stream_complete"
      for event in record.event_lines
    ):
      raise RuntimeError("Autonomous run is no longer accepting messages")

    text = message.strip() if isinstance(message, str) else ""
    if not text:
      raise ValueError("message is required")
    if message_id is not None:
      validate_operator_message_id(message_id)

    if record.operator_inbox_path is None:
      raise RuntimeError("Autonomous operator inbox unavailable")

    async with record.operator_message_lock:
      resolved_message_id = message_id if message_id is not None else f"op_{secrets.token_hex(8)}"
      inbox_records, inbox_bytes = _control_record_snapshot(
        record,
        endpoint="operator_inbox",
        kinds=AUTONOMOUS_OPERATOR_INBOX_RECORD_KINDS,
      )
      records_by_message_id: dict[str, dict[str, Any]] = {}
      for inbox_record in inbox_records:
        if inbox_record["kind"] != "operator_message":
          # A pause request shares the inbox and names no message.
          continue
        existing_message_id = validate_operator_message_id(inbox_record.get("message_id"))
        _required_control_text(
          inbox_record.get("text"),
          field_name="text",
          max_length=64 * 1024,
        )
        existing_sent_at_ns = inbox_record.get("sent_at_ns")
        if (
          isinstance(existing_sent_at_ns, bool)
          or not isinstance(existing_sent_at_ns, int)
          or existing_sent_at_ns <= 0
        ):
          raise RuntimeError(
            "autonomous operator record sent_at_ns is invalid"
          )
        prior = records_by_message_id.get(existing_message_id)
        if prior is not None and prior != inbox_record:
          raise RuntimeError(
            "autonomous operator message id was reused with different content"
          )
        records_by_message_id[existing_message_id] = inbox_record

      existing_inbox_record = records_by_message_id.get(
        resolved_message_id
      )
      if existing_inbox_record is not None:
        if existing_inbox_record["text"] != text:
          raise RuntimeError(
            "autonomous operator message id was reused with different content"
          )
        existing_sent_at_ns = int(existing_inbox_record["sent_at_ns"])
        await self._persist_and_publish_parent_message_event(
          record,
          message_id=resolved_message_id,
          text=text,
          user_id=user_id,
          sent_at=existing_sent_at_ns / 1_000_000_000,
        )
        record.delivered_messages.add(resolved_message_id)
        return {
          "task_id": record.task_id,
          "run_id": record.control_run_id,
          "message_id": resolved_message_id,
          "delivery_status": "duplicate",
        }
      if resolved_message_id in record.delivered_messages:
        raise RuntimeError(
          "autonomous operator inbox lost a delivered message"
        )
      sent_at_ns = time.time_ns()
      inbox_record = {
        "version": 1,
        "kind": "operator_message",
        "task_id": record.task_id,
        "control_run_id": record.control_run_id,
        "session_id": record.session_id,
        "channel_id": record.channel_id,
        "message_id": resolved_message_id,
        "text": text,
        "sent_at_ns": sent_at_ns,
      }
      encoded_inbox_record = encode_closed_control_record(inbox_record)
      if (
        inbox_bytes + len(encoded_inbox_record)
        > AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT
      ):
        raise RuntimeError(
          "autonomous operator inbox exceeds its aggregate byte quota"
        )
      self._append_control_record_or_fence(
        record,
        endpoint="operator_inbox",
        payload=inbox_record,
      )

      await self._persist_and_publish_parent_message_event(
        record,
        message_id=resolved_message_id,
        text=text,
        user_id=user_id,
        sent_at=sent_at_ns / 1_000_000_000,
      )
      record.delivered_messages.add(resolved_message_id)
      return {
        "task_id": record.task_id,
        "run_id": record.control_run_id,
        "message_id": resolved_message_id,
        "delivery_status": "delivered",
      }

  async def pause(self, task_id: str) -> Literal["requested", "duplicate", "not_accepting"]:
    """Ask the run's live child to stop at its next safe boundary.

    ``pause`` owns the pause intent. It is recorded on the task once its one
    ``operator_pause`` record is on the operator inbox, with no await between
    the two, so the intent always names a request the child can read: an
    append that fails leaves no intent and a retry appends. The manifest then
    persists it; a failed write there is logged, and the run's next manifest
    write (at the latest its terminal commit) carries it. The
    child's tailer sets its pause event (``Runner.request_operator_pause``);
    the runner stops and emits its paused root terminal. The reaper settles
    ``paused`` only from that acknowledged terminal when this intent is
    recorded; an OS signal alone does not. A repeat finds the recorded intent
    and appends nothing, including after the child has already emitted its
    terminal. A child that no longer tails the inbox cannot be reached, and
    nothing is appended.
    """
    record = self._get(task_id)
    if record.operator_inbox_path is None:
      raise RuntimeError("Autonomous operator inbox unavailable")
    async with record.operator_message_lock:
      if record.pause_requested_at_ns is not None:
        return "duplicate"
      if (
        record.state not in {"running", "waiting", "approval_pending"}
        or (record.proc is not None and record.proc.returncode is not None)
        or any(
          is_root_terminal_event(event)
          and event.get("type") == "stream_complete"
          for event in record.event_lines or ()
        )
      ):
        return "not_accepting"
      _inbox_records, inbox_bytes = _control_record_snapshot(
        record,
        endpoint="operator_inbox",
        kinds=AUTONOMOUS_OPERATOR_INBOX_RECORD_KINDS,
      )
      requested_at_ns = time.time_ns()
      pause_record = {
        "version": 1,
        "kind": "operator_pause",
        "task_id": record.task_id,
        "control_run_id": record.control_run_id,
        "session_id": record.session_id,
        "channel_id": record.channel_id,
        "requested_at_ns": requested_at_ns,
      }
      if (
        inbox_bytes + len(encode_closed_control_record(pause_record))
        > AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT
      ):
        raise RuntimeError(
          "autonomous operator inbox exceeds its aggregate byte quota"
        )
      self._append_control_record_or_fence(
        record,
        endpoint="operator_inbox",
        payload=pause_record,
      )
      record.pause_requested_at_ns = requested_at_ns
      self._checked_manifest_write(record, phase="pause intent")
      return "requested"

  def _chain_tip(
    self,
    source: AutonomousTask,
  ) -> AutonomousTask:
    tip = source
    seen: set[str] = {source.control_run_id}
    while tip.resumed_as:
      next_run_id = tip.resumed_as[-1]
      if next_run_id in seen:
        break
      seen.add(next_run_id)
      successor = self._find_by_control_run_id(next_run_id)
      if successor is None:
        break
      tip = successor
    return tip

  async def continue_approval(
    self,
    *,
    approval_id: str,
    tenant_storage_id: str,
  ) -> ChildContinueOutcome | None:
    """Relaunch a parked process from its captured call, never its old prompt."""
    store = cast(SQLiteApprovalStore | None, self._approval_store)
    if store is None:
      return None
    located = await store._locate_request_for_decision(
      approval_id=approval_id, tenant_storage_id=tenant_storage_id,
    )
    if located is None:
      return None
    request, locator, nonce = located
    source = self._tasks.get(request.session_id) if request.session_id is not None else None
    if source is None or approval_id not in task_approval_continuations(source):
      return None
    job_id, tool_call_id = locator.job_id, locator.tool_call_id
    def outcome(
      status: ContinueStatus, *, refusal: ContinuationRefusal | None = None,
    ) -> ChildContinueOutcome:
      return ChildContinueOutcome(status, job_id, tool_call_id, refusal=refusal)
    if tenant_storage_id != _record_owner_user_id(source):
      return outcome("tenant_mismatch")
    assert job_id is not None and nonce is not None
    if source.state == "starting":
      await source.launch_ready.wait()
    approval_cause = LaunchCause.approval(approval_id)
    async with source.resume_lock:
      tip = self._chain_tip(source)
      launch_res = self._run_store.launch_for(tenant_storage_id, approval_cause)
      if isinstance(launch_res, StoredLaunch) and launch_res.phase in ("reserved", "handing"):
        in_flight_ids = getattr(self, "_in_flight_launch_task_ids", ())
        in_flight = self._tasks.get(launch_res.task_id) if launch_res.task_id in in_flight_ids else None
        if in_flight is not None:
          await in_flight.launch_ready.wait()
        else:
          self.close_abandoned_launches(non_blocking=True)
        launch_res = self._run_store.launch_for(tenant_storage_id, approval_cause)
      # One decision launches one successor, whatever state that successor has
      # since reached (it may itself have parked on a later ask or been cancelled).
      if isinstance(launch_res, StoredLaunch) and launch_res.phase == "delivered":
        if tip.state == "awaiting_approval":
          successor_task = self._find_by_control_run_id(launch_res.control_run_id)
          self._reconcile_continued_parked_parent(
            tip,
            launch_res.control_run_id,
            started_at=(
              successor_task.started_at
              if successor_task is not None and successor_task.started_at
              else (launch_res.settled_at or launch_res.reserved_at)
            ),
          )
        return outcome("already_delivered")
      if isinstance(launch_res, LegacyLaunches) or (
        isinstance(launch_res, StoredLaunch) and launch_res.phase == "unknown"
      ):
        return outcome("outcome_unknown")
      if isinstance(launch_res, StoredLaunch) and launch_res.phase in ("reserved", "handing"):
        return outcome("successor_running")
      try:
        binding, decision = await store._read_executable_binding_for_executor(
          approval_id=approval_id,
          job_id=job_id, tool_call_id=tool_call_id, nonce=nonce,
          tenant_storage_id=tenant_storage_id,
        )
        completed = await store._read_completed_executable_result_for_executor(
          binding=binding,
        )
      except ApprovalExecutableBindingError as exc:
        return outcome(
          "outcome_unknown"
          if exc.code == "execution_outcome_unknown" else "not_restorable"
        )
      if completed is not None:
        return outcome("already_delivered")
      if decision.decision == "denied" and decision.decision_reason == RUN_CANCELLED_REASON:
        return outcome("not_restorable")
      # A card can be answered immediately after publication, while the child
      # is still flushing its terminal stream. Its reaper owns process release.
      if tip is source:
        if tip.reaper_task is not None and not tip.reaper_task.done():
          await asyncio.shield(tip.reaper_task)
      elif tip.state != "awaiting_approval" and (
        self._is_active_process_state(tip)
        or (tip.reaper_task is not None and not tip.reaper_task.done())
      ):
        return outcome("successor_running")
      if tip.state != "awaiting_approval":
        return outcome("not_restorable")
      tip_continuations = task_approval_continuations(tip)
      continuation = tip_continuations.get(approval_id)
      if continuation is None:
        return outcome("not_restorable")
      from .control_plane.autonomous_approval_delivery import (
        decided_approval_continuation,
      )

      decided = decided_approval_continuation(
        parked=continuation, binding=binding, decision=decision,
      )
      if isinstance(decided, str):
        return outcome(decided)
      if decided.claim_token is not None and cancel_instruction_lapsed(
        decision, utc_now(),
      ):
        # An approved cancel whose recorded instruction expired before this
        # approval is refused here, before start() spawns a successor: nothing is
        # spawned or claimed, and the binding stays unclaimed. No retry can run
        # it, so the refusal is recorded and the parked source ends as a failed run.
        lapsed = ContinuationRefusal(
          reason_code=INSTRUCTION_LAPSED,
          message=(
            "The cancel instruction lapsed before this approval. Nothing was "
            "cancelled; ask to cancel the order again for a new instruction."
          ),
        )
        await store.record_continuation_refusal(
          approval_id=approval_id,
          reason_code=lapsed.reason_code,
          message=lapsed.message,
          resolvable_by_retry=False,
        )
        tip.state = "failed"
        tip.error = f"{INSTRUCTION_LAPSED}: {lapsed.message}"
        tip.completed_at = time.time()
        if not self._commit_terminal_manifest_or_fence(tip):
          raise RuntimeError("failed to persist autonomous approval refusal")
        await self._publish_run_state(tip, "failed")
        await self._cleanup_run_buffer(tip)
        return outcome("not_restorable", refusal=lapsed)
      verifier = getattr(self.app_state, "commercial_resume_verifier", None)
      verified_work_start = None
      if verifier is not None:
        verified_work_start, refusal = await verifier(
          autonomous_run_id=tip.control_run_id,
          owner_runner_id=tip.task_id,
          expected_billing_mode=tip.commercial_billing_mode,
          job_id=job_id,
          approval_id=approval_id,
        )
        if refusal is not None:
          await store.record_continuation_refusal(
            approval_id=approval_id,
            reason_code=refusal.reason_code,
            message=refusal.message,
            resolvable_by_retry=(refusal.next_call or {}).get("action") == "retry_approve",
          )
          return outcome("commercial_reauthorization_refused", refusal=refusal)
      inherited = {
        key: value
        for key, value in tip_continuations.items()
        if key != approval_id
      }
      try:
        started = await self.start(
          profile=tip.profile, mode=tip.mode,
          user_id=tip.raw_user_id or tip.user_id,
          user_email=tip.user_email, role=tip.role,
          owner_user_id=tenant_storage_id, user_slug=tip.user_slug,
          risk_user_id=tip.risk_user_id, user_aliases=tip.user_aliases,
          identity_status=tip.identity_status,
          capabilities=tip.capabilities,
          task=tip.task, skill=tip.skill, pack=tip.pack,
          deliver=tip.deliver, context=tip.context, ticker=tip.ticker,
          research_file_id=tip.research_file_id, channel=tip.channel,
          dispatch_start_decision_id=tip.dispatch_start_decision_id,
          dispatch_scope=tip.dispatch_scope,
          resumed_from=tip.control_run_id,
          run_attribution=tip.run_attribution,
          approval_continuation=decided.signed,
          inherited_approval_continuations=inherited,
          approval_claim_token=decided.claim_token,
          commercial_work_start=verified_work_start,
          inherited_commercial_billing_mode=tip.commercial_billing_mode,
          launch_cause=approval_cause,
        )
      except LaunchCauseAlreadyReserved as exc:
        if exc.launch.phase == "delivered":
          if tip.state == "awaiting_approval":
            self._reconcile_continued_parked_parent(
              tip,
              exc.launch.control_run_id,
              started_at=exc.launch.settled_at or exc.launch.reserved_at,
            )
          return outcome("already_delivered")
        return outcome("outcome_unknown")
      except ApprovalExecutableBindingError as exc:
        # start() refuses when its claim finds the call already attempted or
        # its decision moved; no successor was left running.
        return outcome(
          "outcome_unknown"
          if exc.code == "execution_outcome_unknown" else "not_restorable"
        )
      except ToolAnswerPinError as exc:
        # The source's answer cannot carry this continuation (none recorded, or
        # the product defaults changed). No retry can run it: the refusal is
        # recorded and the parked source ends, as a lapsed instruction does.
        pinned = ContinuationRefusal(reason_code=exc.code, message=str(exc))
        await store.record_continuation_refusal(
          approval_id=approval_id,
          reason_code=pinned.reason_code,
          message=pinned.message,
          resolvable_by_retry=False,
        )
        tip.state = "failed"
        tip.error = f"{exc.code}: {pinned.message}"
        tip.completed_at = time.time()
        if not self._commit_terminal_manifest_or_fence(tip):
          raise RuntimeError("failed to persist autonomous approval refusal")
        await self._publish_run_state(tip, "failed")
        await self._cleanup_run_buffer(tip)
        return outcome("not_restorable", refusal=pinned)
      except ApprovalSettingsPinError as exc:
        # start() refused before spawning anything: the park carries no launch
        # approval settings. The source stays parked; the operator re-runs it.
        _LOGGER.error("Autonomous approval continuation refused | %s", exc)
        return ChildContinueOutcome(
          "not_restorable", job_id, tool_call_id, detail=str(exc),
        )
      except Exception:
        after_err = self._run_store.launch_for(tenant_storage_id, approval_cause)
        if isinstance(after_err, StoredLaunch) and after_err.phase == "unknown":
          return outcome("outcome_unknown")
        raise
      # Update forward link and terminal state together in one manifest commit
      # so a crash cannot persist resumed_as while leaving state=awaiting_approval.
      if started["run_id"] not in tip.resumed_as:
        list.append(tip.resumed_as, started["run_id"])
      tip.state = "continued"
      tip.completed_at = time.time()
      if not self._commit_terminal_manifest_or_fence(tip):
        raise RuntimeError("failed to persist autonomous approval successor")
      if (
        tip.pause_requested_at_ns is not None
        and started["task_id"] in self._tasks
        and self._tasks[started["task_id"]].operator_inbox_path is not None
      ):
        # Carry an unacknowledged pause requested while the source was parking
        # onto the successor's inbox so it settles paused after the decided call.
        await self.pause(started["task_id"])
      await self._publish_run_state(tip, "continued")
      await self._cleanup_run_buffer(tip)
      return outcome("delivered")

  async def _acknowledge_call_intent(
    self,
    record: AutonomousTask,
    call_seq: int,
    refusal: str | None,
  ) -> None:
    """Answer a child's reported call intent on its approval channel; never raises.

    The send is bounded and runs under the run's decision lock: the endpoint
    aborts on a concurrent owner, so an acknowledgement and a decision take
    turns. A child with no approval channel waits for nothing. A send that fails
    is logged, and the child's own wait bound refuses the call.
    """
    endpoint = record.approval_channel
    launch_nonce = record.launch_nonce
    if (
      type(endpoint) is not AutonomousApprovalChannelParent
      or type(launch_nonce) is not str
    ):
      return
    try:
      acknowledgement = AutonomousCallAcknowledgement(
        authority=AutonomousApprovalChannelAuthority(
          launch_nonce=launch_nonce,
          task_id=record.task_id,
          control_run_id=record.control_run_id,
          session_id=record.session_id,
          channel_id=record.channel_id,
        ),
        call_seq=call_seq,
        recorded=refusal is None,
        refusal=refusal,
      )
      # A decision waits behind one acknowledgement for at most the send bound,
      # CALL_ACKNOWLEDGEMENT_SEND_SECONDS.
      async with record.approval_decision_lock:
        await asyncio.to_thread(
          endpoint.send_call_acknowledgement,
          acknowledgement,
          timeout_seconds=CALL_ACKNOWLEDGEMENT_SEND_SECONDS,
        )
    except Exception:
      _LOGGER.warning(
        "Call intent acknowledgement was not delivered | run_id=%s call_seq=%s",
        record.control_run_id,
        call_seq,
        exc_info=True,
      )

  async def send_approval_decision(
    self,
    control_run_id: str,
    *,
    user_id: str,
    channel: str | None = None,
    approval_id: str,
    tool_call_id: str,
    nonce: str,
    approved: bool,
    decided_at_ns: int,
    delivery_sequence: int,
    publication_transaction: Callable[[], ContextManager[None]],
    sent_reconciliation: Callable[[], ContextManager[None]],
  ) -> dict[str, Any]:
    record = self._find_by_control_run_id(control_run_id)
    if record is None:
      raise ValueError(f"Unknown control_run_id: {control_run_id}")
    if _record_owner_user_id(record) != user_id:
      raise PermissionError("Run not found")

    normalized_channel = channel.strip().lower() if isinstance(channel, str) and channel.strip() else None
    if record.channel is not None and normalized_channel != record.channel:
      raise PermissionError("Run not found")

    if record.state not in _APPROVAL_DECISION_AUTONOMOUS_STATES or (
      record.proc is not None and record.proc.returncode is not None
    ):
      raise RuntimeError("Autonomous run is not running")
    endpoint = getattr(record, "approval_channel", None)
    launch_nonce = getattr(record, "launch_nonce", None)
    if (
      type(endpoint) is not AutonomousApprovalChannelParent
      or type(launch_nonce) is not str
    ):
      raise RuntimeError(
        "Autonomous approval channel unavailable"
      )

    normalized_approval_id = _required_control_text(
      approval_id,
      field_name="approval_id",
    )
    normalized_tool_call_id = _required_control_text(
      tool_call_id,
      field_name="tool_call_id",
    )
    normalized_nonce = _required_control_text(
      nonce,
      field_name="nonce",
    )
    if not isinstance(approved, bool):
      raise ValueError("approved must be a bool")
    if (
      isinstance(decided_at_ns, bool)
      or not isinstance(decided_at_ns, int)
      or decided_at_ns <= 0
    ):
      raise ValueError("decided_at_ns must be a positive integer")
    if type(delivery_sequence) is not int or delivery_sequence < 1:
      raise ValueError(
        "delivery_sequence must be a positive integer"
      )
    if not callable(publication_transaction):
      raise TypeError("publication_transaction is required")
    if not callable(sent_reconciliation):
      raise TypeError("sent_reconciliation is required")
    decision = AutonomousApprovalDecision(
      authority=AutonomousApprovalChannelAuthority(
        launch_nonce=launch_nonce,
        task_id=record.task_id,
        control_run_id=record.control_run_id,
        session_id=record.session_id,
        channel_id=record.channel_id,
      ),
      delivery_sequence=delivery_sequence,
      approval_id=normalized_approval_id,
      tool_call_id=normalized_tool_call_id,
      nonce=normalized_nonce,
      approved=approved,
      decided_at_ns=decided_at_ns,
    )
    async with record.approval_decision_lock:
      try:
        endpoint.require_sent(decision)
      except AutonomousApprovalChannelProtocolError:
        already_sent = False
      else:
        already_sent = True

      def publish() -> str:
        try:
          with publication_transaction():
            if record.state not in (
              _APPROVAL_DECISION_AUTONOMOUS_STATES
            ) or (
              record.proc is not None
              and record.proc.returncode is not None
            ):
              raise RuntimeError(
                "Autonomous run is not running"
              )
            endpoint.send(decision)
        except BaseException as publication_error:
          try:
            endpoint.require_sent(decision)
          except AutonomousApprovalChannelProtocolError:
            raise publication_error
          with sent_reconciliation():
            pass
          return "reconciled"
        return "duplicate" if already_sent else "delivered"

      publication_task = asyncio.create_task(
        asyncio.to_thread(publish),
        name=(
          "autonomous-approval-publication:"
          f"{record.task_id}:{delivery_sequence}"
        ),
      )
      try:
        delivery_status = await asyncio.shield(publication_task)
      except asyncio.CancelledError:
        await publication_task
        raise
      # Recorded before the lock is released: the recap fold waits on this
      # lock, so it never sees a published decision without its event.
      await self._record_and_publish_event(
        record,
        {
          "type": "approval_decision_sent",
          "task_id": record.task_id,
          "run_id": record.control_run_id,
          "control_run_id": record.control_run_id,
          "approval_id": normalized_approval_id,
          "tool_call_id": normalized_tool_call_id,
          "approved": approved,
          "allow_tool_type": False,
          "decider": {
            "user_id": user_id,
          },
          "sent_at": decided_at_ns / 1_000_000_000,
          "decisions_sent": endpoint.decisions_sent,
          "frame_bytes": endpoint.sent_frame_bytes(delivery_sequence),
        },
      )
    return {
      "task_id": record.task_id,
      "run_id": record.control_run_id,
      "approval_id": normalized_approval_id,
      "tool_call_id": normalized_tool_call_id,
      "delivery_status": delivery_status,
    }

  def _mark_parked_cancelled_sync(self, record: AutonomousTask) -> None:
    record.cancellation_requested = True
    record.state = "killed"
    record.error = "Process terminated by user"
    record.completed_at = time.time()
    record.terminal_writer = "owner_rehydrate"
    record.terminal_manifest_committed = True
    if not self._write_task_manifest(record):
      record.terminal_writer = None
      record.terminal_manifest_committed = False
      _LOGGER.warning(
        "Autonomous run %s cancelled by its denied approval, but its terminal record was not written, so its receipt reads missing",
        record.task_id,
      )

  def _stop_run_immediate(
    self,
    record: AutonomousTask,
    *,
    reason: str,
    error: str | None,
    signal_group: bool = True,
    preserve_existing_error: bool = False,
    mark_cancelled: bool = True,
    close_lifeline: bool = True,
    abort_reserved: bool = True,
    signal_error_prefix: str | None = None,
  ) -> None:
    """Single canonical immediate-stop core shared by ``stop_run`` and synchronous fences."""
    if abort_reserved:
      launch = self._run_store.launch_of(
        _record_owner_user_id(record),
        record.control_run_id,
      )
      if isinstance(launch, StoredLaunch) and launch.phase == "reserved":
        res = self._run_store.abort_launch(launch.launch_id, reason=reason)
        if isinstance(res, Applied):
          if error is not None:
            record.error = record.error or error if preserve_existing_error else error
          return
    if mark_cancelled:
      record.cancellation_requested = True
    if error is not None:
      record.error = record.error or error if preserve_existing_error else error
    if close_lifeline:
      self._close_owner_lifeline(record)
    if signal_group:
      try:
        self._signal_owned_process_group(record, signal.SIGTERM)
      except RuntimeError as signal_error:
        if signal_error_prefix is not None:
          record.error = _bound_reason_text(
            f"{signal_error_prefix}: {_err_detail(signal_error)}"
          )
        else:
          suffix = (
            "process-group terminate failed"
            if reason == "handoff_failed"
            else "process-group fence failed"
          )
          record.error = _bound_reason_text(
            f"{record.error}; {suffix}: {_err_detail(signal_error)}"
          )

  async def stop_run(
    self,
    record: AutonomousTask,
    reason: str,
    *,
    error: str | None = None,
  ) -> bool:
    """The one registry operation to stop a run: cancel, shutdown, quarantine, or handoff failure.

    Reads the launch lifecycle from ``launch_of`` to decide who takes the stop:
    - ``reserved``: aborts the launch before handoff and waits for start cleanup.
    - ``aborted``: waits for start cleanup; never enters the reaper path.
    - ``handing``: waits for ``launch_ready`` (never aborts or erases), then acts
      as a delivered/unknown launch.
    - ``delivered``, ``unknown``, ``legacy`` (or unrecorded): takes the parked
      cancel or reaper path.
    """
    if reason == "handoff_failed":
      # Called by the launcher itself during handoff failure cleanup: never wait
      # on `launch_ready` even if `fail_handoff` failed and left phase='handing'.
      self._stop_run_immediate(
        record,
        reason=reason,
        error=error or "autonomous credential handoff failed",
        signal_group=record.proc is not None and record.proc.returncode is None,
        preserve_existing_error=True,
        abort_reserved=False,
      )
      return True

    if reason == "cancelled" and await self._cancel_parked_record(record):
      return True

    launch = self._run_store.launch_of(
      _record_owner_user_id(record),
      record.control_run_id,
    )
    if isinstance(launch, StoredLaunch) and launch.phase == "reserved":
      res = self._run_store.abort_launch(launch.launch_id, reason=reason)
      if isinstance(res, Applied):
        await record.launch_ready.wait()
        return True
      launch = res.current if res.current is not None else NoLaunch()

    if isinstance(launch, StoredLaunch) and launch.phase == "aborted":
      await record.launch_ready.wait()
      return True

    if isinstance(launch, StoredLaunch) and launch.phase == "handing":
      await record.launch_ready.wait()

    if reason == "approval_delivery_quarantined":
      if not self._is_active_process_state(record):
        return False
      normalized_error = _required_control_text(
        error or "approval delivery quarantined",
        field_name="approval delivery error",
      )
      record.cancellation_requested = True
      record.approval_delivery_quarantined = True
      record.state = "failed"
      record.terminal_reason = None
      record.error = (
        "approval_delivery_quarantined: "
        f"{normalized_error}"
      )
      record.completed_at = record.completed_at or time.time()
      committed = self._commit_terminal_manifest_or_fence(record)
      self._close_owner_lifeline(record)
      try:
        self._close_approval_channel(record)
      except Exception as exc:
        record.error = _bound_reason_text(
          f"{record.error}; approval channel close failed: {_err_detail(exc)}"
        )
        committed = (
          self._commit_terminal_manifest_or_fence(record)
          and committed
        )
      if record.proc is not None and record.proc.returncode is None:
        try:
          self._signal_owned_process_group(record, signal.SIGTERM)
        except RuntimeError as exc:
          record.error = _bound_reason_text(
            "approval_delivery_quarantined: "
            f"{normalized_error}; process termination failed: {_err_detail(exc)}"
          )
          committed = (
            self._commit_terminal_manifest_or_fence(record)
            and committed
          )
      if committed:
        await self._publish_run_state(record, "failed")
      return True

    if reason == "shutdown":
      if self._is_active_process_state(record):
        if record.event_channel_ack_started:
          return True
        if not record.cancellation_requested:
          record.shutdown_requested = True
        record.cancellation_requested = True
        record.error = record.error or "Process terminated during gateway shutdown"
        self._checked_manifest_write(
          record,
          phase="gateway shutdown request",
        )
      self._close_owner_lifeline(record)
      try:
        self._close_approval_channel(record)
      except Exception:
        _LOGGER.exception(
          "Autonomous approval channel close failed during shutdown"
        )
      if record.proc is not None and record.proc.returncode is None:
        try:
          self._signal_owned_process_group(record, signal.SIGTERM)
        except RuntimeError as exc:
          record.state = "failed"
          record.error = _bound_reason_text(
            f"process-group ownership failure during shutdown: {_err_detail(exc)}"
          )
          self._checked_manifest_write(
            record,
            phase="gateway shutdown ownership failure",
          )
      return True

    # Default: user/operator cancel of an active or parked run.
    if await self._cancel_parked_record(record):
      return True
    if self._is_active_process_state(record):
      await self._cancel_active_process(record)
    await self._cancel_parked_record(record)
    return True

  async def _cancel_active_process(self, record: AutonomousTask) -> None:
    post_exit_settle_sec = max(_POST_EXIT_SETTLE_SECONDS, _SPAWN_CLEANUP_GRACE_SEC)
    if (
      not self._child_terminal_held(record)
      and record.shutdown_window_expiry is None
    ):
      # The window opens once. A cancel that finds it already recorded
      # does not reopen it or signal; it waits with the held-terminal
      # path. Request shutdown once, then give the child one bounded
      # window to deliver its acknowledged root terminal.
      if not record.cancel_window_open:
        record.cancellation_requested = True
        record.cancel_window_open = True
        record.error = record.error or "Process terminated by user"
        self._checked_manifest_write(
          record,
          phase="cancellation request",
        )
        # A parked child's turn is already over: its one remaining act is
        # the parked terminal, which a shutdown signal would only race.
        if (
          record.approval_continuation is None
          and record.proc is not None
          and record.proc.returncode is None
        ):
          try:
            self._signal_owned_process_group(record, signal.SIGTERM)
          except RuntimeError as exc:
            # A signalling failure (e.g. Darwin EPERM against a mid-exit
            # group, or the child already gone) must not fail the cancel
            # request; the reaper settles the terminal disposition below.
            record.error = _bound_reason_text(
              f"{record.error}; process-group terminate failed: {_err_detail(exc)}"
            )
      if record.reaper_task is None:
        raise RuntimeError("active autonomous run has no direct-process reaper")
      try:
        await asyncio.wait_for(
          asyncio.shield(record.reaper_task),
          timeout=_CANCEL_SHUTDOWN_WINDOW_SECONDS,
        )
      except asyncio.TimeoutError:
        pass
      else:
        return
      if (
        self._is_active_process_state(record)
        and not self._child_terminal_held(record)
        and record.cancel_window_open
      ):
        # Only the cancel that still finds the window open records the
        # expiry and ends the group. A concurrent cancel must not
        # re-record it or signal again.
        record.cancel_window_open = False
        record.shutdown_window_expiry = ShutdownWindowExpiry(
          schema_version=2,
          window_seconds=_CANCEL_SHUTDOWN_WINDOW_SECONDS,
        )
        self._checked_manifest_write(
          record,
          phase="cancel shutdown window expiry",
        )
        self._close_owner_lifeline(record)
        try:
          self._close_approval_channel(record)
        except Exception as exc:
          record.error = _bound_reason_text(
            f"{record.error}; approval channel close failed: {_err_detail(exc)}"
          )
        if record.event_channel is not None:
          record.event_channel.interrupt()
        if record.proc is not None and record.proc.returncode is None:
          try:
            self._signal_owned_process_group(record, signal.SIGTERM)
          except RuntimeError as exc:
            record.error = _bound_reason_text(
              f"{record.error}; process-group terminate failed: {_err_detail(exc)}"
            )
        try:
          await asyncio.wait_for(
            asyncio.shield(record.reaper_task),
            timeout=_SPAWN_CLEANUP_GRACE_SEC,
          )
        except asyncio.TimeoutError:
          try:
            self._signal_owned_process_group(record, signal.SIGKILL)
          except RuntimeError as exc:
            record.error = _bound_reason_text(
              f"{record.error}; process-group kill failed: {_err_detail(exc)}"
            )
          if record.proc is not None and record.proc.returncode is None:
            try:
              await asyncio.wait_for(
                record.proc.wait(),
                timeout=_SPAWN_CLEANUP_GRACE_SEC,
              )
            except asyncio.TimeoutError as exc:
              pid = getattr(record.proc, "pid", None)
              raise AutonomousCancelUnsettledError(
                "cancel_process_unsettled",
                "cancelled autonomous run did not settle after final process-group kill "
                f"(run_id={record.control_run_id}, pid={pid}, pgid={record.process_group_id}); "
                f"poll GET /control/runs/{record.control_run_id}",
                run_id=record.control_run_id,
                pid=pid,
                process_group_id=record.process_group_id,
                settlement_pending=False,
              ) from exc
          try:
            await asyncio.wait_for(
              asyncio.shield(record.reaper_task),
              timeout=post_exit_settle_sec,
            )
          except asyncio.TimeoutError as exc:
            raise AutonomousCancelUnsettledError(
              "cancel_settlement_pending",
              f"cancelled autonomous run {record.control_run_id} exited but post-exit reaper settlement is still pending; poll GET /control/runs/{record.control_run_id}",
              run_id=record.control_run_id,
              pid=getattr(record.proc, "pid", None),
              process_group_id=record.process_group_id,
              settlement_pending=True,
            ) from exc
        return
    # The drain holds the child's terminal, the window was already used,
    # or another cancel owns the expiry: this call sends no signal and
    # waits for the reaper.
    if record.reaper_task is None:
      raise RuntimeError(
        "acknowledged autonomous run has no direct-process reaper"
      )
    try:
      await asyncio.wait_for(
        asyncio.shield(record.reaper_task),
        timeout=post_exit_settle_sec,
      )
    except asyncio.TimeoutError as exc:
      pid = getattr(record.proc, "pid", None)
      if record.proc is not None and record.proc.returncode is None:
        # A kill was sent only by the cancel that closed an unanswered
        # window. A held terminal was not killed.
        unsettled = (
          "after final process-group kill"
          if record.shutdown_window_expiry is not None
          else "after its terminal was received"
        )
        raise AutonomousCancelUnsettledError(
          "cancel_process_unsettled",
          "cancelled autonomous run did not settle "
          f"{unsettled} "
          f"(run_id={record.control_run_id}, pid={pid}, pgid={record.process_group_id}); "
          f"poll GET /control/runs/{record.control_run_id}",
          run_id=record.control_run_id,
          pid=pid,
          process_group_id=record.process_group_id,
          settlement_pending=False,
        ) from exc
      raise AutonomousCancelUnsettledError(
        "cancel_settlement_pending",
        f"cancelled autonomous run {record.control_run_id} exited but post-exit reaper settlement is still pending; poll GET /control/runs/{record.control_run_id}",
        run_id=record.control_run_id,
        pid=pid,
        process_group_id=record.process_group_id,
        settlement_pending=True,
      ) from exc

  async def fail_autonomous_approval_delivery(
    self,
    task_id: str,
    *,
    error: str,
  ) -> bool:
    """Irrevocably fail one active run after approval delivery quarantine."""

    if (
      type(task_id) is not str
      or _AUTONOMOUS_TASK_ID_RE.fullmatch(task_id) is None
    ):
      return False
    record = self._tasks.get(task_id)
    if record is None or not self._is_active_process_state(record):
      return False
    return await self.stop_run(
      record,
      "approval_delivery_quarantined",
      error=error,
    )

  async def _cancel_parked_record(self, record: AutonomousTask) -> bool:
    async with record.resume_lock:
      if record.state != "awaiting_approval":
        return False
      record.cancellation_requested = True
      record.state = "killed"
      record.error = "Process terminated by user"
      record.completed_at = time.time()
      if self._commit_terminal_manifest_or_fence(record):
        await self._publish_run_state(record, "cancelled")
        await self._cleanup_run_buffer(record)
      return True

  def input_request_parent(self, control_run_id: str) -> str | None:
    current = self._find_by_control_run_id(control_run_id)
    if current is not None:
      return current.resumed_from
    stored = self._run_store.run_by_control_run_id(control_run_id, include_quarantined=True)
    if stored is None:
      raise KeyError(control_run_id)
    value = stored.payload.get("resumed_from")
    if value is not None and not isinstance(value, str):
      raise ValueError("stored resumed_from must be a string or null")
    return self._coerce_manifest_str(stored.payload, "resumed_from")

  def withdraw_input_requests(self, control_run_id: str) -> list[str]:
    return self._run_store.withdraw_input_requests(control_run_id, time.time())

  async def cancel(self, task_id: str) -> dict[str, Any]:
    record = self._get(task_id)
    await self.stop_run(record, "cancelled")
    return self._status_payload(record)

  async def revoke_user(
    self,
    user_id: str,
    *,
    schedule_store: Any | None = None,
  ) -> dict[str, Any]:
    """Revoke a user: terminate in-flight runs, stop deliveries, disable owned schedules.

    Per U12 invariant:
    Removing a user from the roster or revoking their entitlement terminates
    their in-flight runs, stops their pending approval deliveries, and disables
    their owned schedules. A second user's runs, deliveries, and schedules are untouched.
    """
    owner = parse_storage_identity(user_id).storage_id

    cancelled_tasks: list[str] = []
    live_records = [
      record
      for record in self._tasks.values()
      if record.owner_user_id == owner and self._is_active_process_state(record)
    ]
    for record in live_records:
      record.error = record.error or "Process terminated due to user revocation"
      await self.cancel(record.task_id)
      cancelled_tasks.append(record.task_id)

    disabled_schedules: list[str] = []
    store = schedule_store
    if store is None:
      try:
        from agent_gateway.control_plane.schedules import schedule_store_for
        store = schedule_store_for(owner)
      except Exception:
        store = None

    if store is not None:
      list_for_owner = getattr(store, "list_for_owner", None)
      set_enabled = getattr(store, "set_enabled", None)
      if callable(list_for_owner) and callable(set_enabled):
        try:
          schedules = list_for_owner(owner)
          if isinstance(schedules, list):
            for sched in schedules:
              if isinstance(sched, dict):
                sched_id = str(sched.get("schedule_id") or sched.get("name") or "").strip()
                if sched_id and sched.get("enabled", True):
                  set_enabled(
                    owner,
                    sched_id,
                    enabled=False,
                    updated_by=owner,
                    live_role=str(sched.get("dispatch_role") or "owner"),
                  )
                  disabled_schedules.append(sched_id)
        except Exception as exc:
          _LOGGER.warning("Could not disable schedules for revoked user %s: %s", owner, exc)

    return {
      "user_id": owner,
      "cancelled_tasks": cancelled_tasks,
      "disabled_schedules": disabled_schedules,
    }

  async def check_active_runs_roster(
    self,
    *,
    schedule_store_for: Any | None = None,
  ) -> list[str]:
    """Check active runs against the live roster and revoke any whose user was removed."""
    terminated: list[str] = []
    if self._mcp_user_key_lookup is None:
      return terminated
    active = [
      record
      for record in self._tasks.values()
      if self._is_active_process_state(record) and record.owner_user_id
    ]
    seen_revoked_users: set[str] = set()
    for record in active:
      owner_id = parse_storage_identity(record.owner_user_id).storage_id
      if owner_id in seen_revoked_users:
        continue
      role = self.live_user_role(owner_id, record.user_email)
      if role is None:
        seen_revoked_users.add(owner_id)
        store = schedule_store_for(owner_id) if callable(schedule_store_for) else None
        res = await self.revoke_user(owner_id, schedule_store=store)
        terminated.extend(res.get("cancelled_tasks", []))
    return terminated

  async def shutdown(self, *, grace_sec: float = 10.0) -> None:
    live_records = [
      record
      for record in list(self._tasks.values())
      if (
        (record.proc is not None and record.proc.returncode is None)
        or self._is_active_process_state(record)
      )
    ]

    for record in live_records:
      await self.stop_run(record, "shutdown")

    waiters = [record.reaper_task for record in live_records if record.reaper_task is not None]
    if waiters:
      done, pending = await asyncio.wait(waiters, timeout=grace_sec)
      if pending:
        for record in live_records:
          if record.proc is not None and record.proc.returncode is None:
            try:
              self._signal_owned_process_group(record, signal.SIGKILL)
            except RuntimeError:
              pass
        await asyncio.gather(*pending, return_exceptions=True)
      else:
        await asyncio.gather(*done, return_exceptions=True)

    for record in self._tasks.values():
      if record.log_handle is not None:
        record.log_handle.close()
        record.log_handle = None
      if record.event_channel is not None:
        try:
          record.event_channel.close()
        except Exception:
          _LOGGER.exception(
            "Autonomous event channel final close failed"
          )
      try:
        self._close_approval_channel(record)
      except Exception:
        _LOGGER.exception(
          "Autonomous approval channel final close failed"
        )
      self._close_owner_lifeline(record)
    retry_tasks = list(self._pending_approval_close_retry_tasks.values())
    for retry_task in retry_tasks:
      retry_task.cancel()
    await asyncio.gather(*retry_tasks, return_exceptions=True)


__all__ = [
  "AutonomousAdmissionClosed",
  "AutonomousRegistry",
  "AutonomousTask",
  "normalize_autonomous_profile",
]
