from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
import fcntl
import hashlib
import logging
import os
import secrets
import sqlite3
import stat
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterator, Literal, Mapping, Protocol, TYPE_CHECKING, get_args
from uuid import uuid4

from agent_workflow_contracts import AgentCompletionEnvelope, TaskResult

from . import approval_store_rows as _rows
from . import person_connections as _connections
from . import prepared_business_model_store as _prepared_bm
from . import raw_patch_authorization_store as _raw_patch_auth
from .approval_notifications import (
  ApprovalNotificationDestinationResolver,
  ApprovalNotificationSender,
  NotificationNotSent,
  NotificationRefused,
  approval_notification_policy_for_request,
  maybe_await,
  normalize_approval_notification_destinations,
  render_approval_notification_message,
)
from .approval_policy import (
  MONEY_BOUNDARY_TOOL_CLASSES,
  ApprovalPolicyMode,
  ApprovalPolicySetting,
  DecisionHandleKind,
  TRADE_CONFIRMATION_ID_RE,
  TradeDecisionError,
  TradeRecord,
  ApprovalRequest,
  ApprovalReuseMode,
  ApprovalState,
  ApprovalCallerKindError,
  ApprovalVote,
  DelegationGrant,
  PersistentGrant,
  TerminalDecision,
  approval_constraint_permits_grant_or_reuse,
  approval_is_executable,
  canonical_json_strict,
  derive_approval_grade,
  new_approval_id,
  normalize_decider_surface,
  order_decision_digest,
  parse_approval_grade,
  parse_approval_policy_mode,
  parse_decider_sign_in_method,
  parse_decider_surface,
  parse_vote_caller_kind,
  parse_decider_connection_id,
  passkey_add_digest,
  passkey_revoke_digest,
  stored_decider_signed_in,
  revalidate_approval_request,
)
from .single_user_policy import (
  DECISION_KINDS,
  PASSKEY_ALGORITHMS,
  PASSKEY_CEREMONY_PURPOSES,
  PASSKEY_CEREMONY_TTL_SECONDS,
  PASSKEY_R2_HOLD_SECONDS,
  PASSKEY_REGISTER_CEREMONY_TTL_SECONDS,
  PASSKEY_VOUCH_TICKET_TTL_SECONDS,
  DecisionKind,
  PasskeyAlgorithm,
  PasskeyAssertionInput,
  PasskeyCeremonyPurpose,
  PasskeyError,
  PasskeyRegistrationInput,
  PasskeyRegistrationMode,
  PasskeyRpConfig,
  PasskeyTransport,
  VerifiedPasskeyAssertion,
  VerifiedPasskeyEvidence,
  advance_passkey_sign_count,
  encode_b64url_unpadded,
  parse_decision_kind,
  reauth_is_fresh,
  verify_passkey_assertion,
  verify_passkey_registration,
)
from .user_identity_mapping import parse_storage_identity
from .witness_instance import WitnessInstance
from .person_connections import (
  ConnectionChannel,
  ConnectionLevel,
  ConnectionList,
  MintedConnectionCode,
  PersonConnection,
)
from .approval_remote import (
  APPROVAL_REMOTE_UNAVAILABLE_ERRORS,
  ApprovalRemoteReservationActive,
  ApprovalStoreAuditEmitter,
)
from .tool_policy_registry import PreparedToolCall as CanonicalPreparedToolCall

if TYPE_CHECKING:
  from .approval_audit import AuditEventType
  from .tool_dispatcher_helpers import ToolResult


class _ApprovalAuditEmitter(Protocol):
  async def emit_audit_for_lifecycle_event(
    self,
    *,
    event_type: AuditEventType,
    request: ApprovalRequest,
    raw_tool_args: dict[str, Any],
    vote: ApprovalVote | None = None,
    grant: PersistentGrant | None = None,
    outcome: Literal["success", "tool_error", "cancelled"] | None = None,
    error_summary: str | None = None,
    pending_tools_nonce: str | None = None,
    skill: str | None = None,
    entry_id: str | None = None,
    event_ts: datetime | None = None,
    boundary_sanitizer: Callable[[Any, str], Any] | None = None,
  ) -> None: ...


TERMINAL_STATES = frozenset(get_args(TerminalDecision))
# `decision_reason` stored by `terminalize_pending_for_cancellation`; a cancelled
# approval reads `denied` plus one of these, so no reader matches the literal.
RUN_CANCELLED_REASON = "run_cancelled"
TURN_CANCELLED_REASON = "turn_cancelled"
# The run ended any other way (failed, completed, interrupted) with the ask undecided.
RUN_ENDED_REASON = "run_ended"
BATCH_CANCELLED_REASON = "batch_cancelled"
GATEWAY_SHUTDOWN_REASON = "gateway_shutdown"
CONVERSATION_CLOSED_REASON = "conversation_closed"
APPROVAL_DB_PATH_ENV = "GATEWAY_APPROVAL_DB_PATH"
_AUTONOMOUS_APPROVAL_DELIVERY_OUTBOX_COLUMNS = frozenset({
  "delivery_sequence",
  "approval_id",
  "tool_call_id",
  "nonce",
  "task_id",
  "control_run_id",
  "session_id",
  "channel_id",
  "approved",
  "allow_tool_type",
  "decided_at_ns",
  "last_attempt_ns",
  "state",
  "audit_state",
  "triggering_vote_id",
  "vote_audit_entry_id",
  "terminal_audit_entry_id",
  "attempt_count",
  "last_error",
  "created_at",
  "updated_at",
  "audit_ready_at",
  "published_at",
  "acknowledged_at",
  "quarantined_at",
})
USER_DATA_DIR_ENV = "USER_DATA_DIR"
log = logging.getLogger("agent_gateway.approval_store")

_NOTIFICATION_OUTBOX_DDL = """
CREATE TABLE approval_notification_outbox (
  approval_id TEXT NOT NULL REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
  channel TEXT NOT NULL,
  destination TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN (
    'owed', 'pending', 'dispatching', 'sent', 'failed_retryable',
    'delivery_unknown', 'closed', 'skipped_policy', 'skipped_no_destination'
  )),
  message TEXT NOT NULL,
  dedupe_key TEXT NOT NULL,
  attempt_count INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  sent_at TEXT,
  attempt_id TEXT,
  custody_epoch TEXT,
  unknown_cause TEXT CHECK (unknown_cause IS NULL OR unknown_cause IN (
    'send_unconfirmed', 'attempt_abandoned', 'legacy_processing', 'legacy_unconfirmed'
  )),
  closed_from TEXT,
  CHECK ((state = 'delivery_unknown') = (unknown_cause IS NOT NULL)),
  PRIMARY KEY (approval_id, channel, destination)
);
"""
_APPROVAL_CANCELLATIONS_DDL = """
CREATE TABLE IF NOT EXISTS approval_cancellations (
  cancellation_id TEXT PRIMARY KEY,
  approval_id TEXT NOT NULL REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
  operation TEXT NOT NULL CHECK (operation IN ('cancel_undecided', 'quarantine_ask')),
  outcome TEXT NOT NULL CHECK (outcome IN ('applied', 'lost', 'refused', 'not_recorded')),
  request_digest TEXT NOT NULL,
  found_state TEXT NOT NULL,
  ended_ask INTEGER NOT NULL CHECK (ended_ask IN (0, 1)),
  execution TEXT CHECK (execution IS NULL OR execution IN ('prevented', 'already_claimed', 'completed', 'live')),
  revoked_grant_ids_json TEXT NOT NULL DEFAULT '[]',
  effects_done_at TEXT,
  reason TEXT NOT NULL,
  requested_by TEXT,
  created_at TEXT NOT NULL
);
"""
_APPROVAL_CANCELLATIONS_ENDED_INDEX_DDL = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_approval_cancellations_ended_ask
  ON approval_cancellations(approval_id) WHERE ended_ask = 1;
"""
_APPROVAL_SUPERSESSIONS_DDL = """
CREATE TABLE IF NOT EXISTS approval_supersessions (
  predecessor_approval_id TEXT PRIMARY KEY REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
  successor_approval_id TEXT UNIQUE REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
  cause TEXT NOT NULL CHECK (cause IN ('policy_generation', 'prepared_plan', 'not_recorded')),
  published_at TEXT,
  CHECK ((cause = 'not_recorded') = (successor_approval_id IS NULL))
);
"""
_LEDGER_CUSTODY_DDL = """
CREATE TABLE IF NOT EXISTS ledger_custody (
  custody_id INTEGER PRIMARY KEY CHECK (custody_id = 1),
  epoch TEXT NOT NULL,
  taken_at TEXT NOT NULL
);
"""
_LIFECYCLE_GUARD_TRIGGERS: tuple[str, ...] = (
  """
  CREATE TRIGGER IF NOT EXISTS trg_approval_requests_expired_requires_supersession_ins
  BEFORE INSERT ON approval_requests
  WHEN NEW.state = 'expired'
    AND NOT EXISTS (
      SELECT 1 FROM approval_supersessions WHERE predecessor_approval_id = NEW.approval_id
    )
  BEGIN
    SELECT RAISE(ABORT, 'expired approval requires approval_supersessions row');
  END;
  """,
  """
  CREATE TRIGGER IF NOT EXISTS trg_approval_requests_expired_requires_supersession_upd
  BEFORE UPDATE OF state ON approval_requests
  WHEN OLD.state IS NOT NEW.state
    AND NEW.state = 'expired'
    AND NOT EXISTS (
      SELECT 1 FROM approval_supersessions WHERE predecessor_approval_id = NEW.approval_id
    )
  BEGIN
    SELECT RAISE(ABORT, 'expired approval requires approval_supersessions row');
  END;
  """,
  """
  CREATE TRIGGER IF NOT EXISTS trg_approval_requests_denied_requires_vote_or_cancel_ins
  BEFORE INSERT ON approval_requests
  WHEN NEW.state = 'denied'
    AND NOT EXISTS (
      SELECT 1 FROM approval_votes WHERE approval_id = NEW.approval_id
    )
    AND NOT EXISTS (
      SELECT 1 FROM approval_cancellations
      WHERE approval_id = NEW.approval_id AND outcome IN ('applied', 'not_recorded')
    )
  BEGIN
    SELECT RAISE(ABORT, 'denied approval requires vote or applied cancellation');
  END;
  """,
  """
  CREATE TRIGGER IF NOT EXISTS trg_approval_requests_denied_requires_vote_or_cancel_upd
  BEFORE UPDATE OF state ON approval_requests
  WHEN OLD.state IS NOT NEW.state
    AND NEW.state = 'denied'
    AND NOT EXISTS (
      SELECT 1 FROM approval_votes WHERE approval_id = NEW.approval_id
    )
    AND NOT EXISTS (
      SELECT 1 FROM approval_cancellations
      WHERE approval_id = NEW.approval_id AND outcome IN ('applied', 'not_recorded')
    )
  BEGIN
    SELECT RAISE(ABORT, 'denied approval requires vote or applied cancellation');
  END;
  """,
  """
  CREATE TRIGGER IF NOT EXISTS trg_grant_fence_requires_cancellation_record
  BEFORE INSERT ON persistent_grant_cancellation_fences
  WHEN NOT EXISTS (
    SELECT 1 FROM approval_cancellations
    WHERE approval_id = NEW.approval_id AND outcome IN ('applied', 'not_recorded')
  )
  BEGIN
    SELECT RAISE(ABORT, 'grant cancellation fence requires approval_cancellations row');
  END;
  """,
  """
  CREATE TRIGGER IF NOT EXISTS trg_approval_requests_no_not_recorded_custody_ins
  BEFORE INSERT ON approval_requests
  WHEN NEW.custody = 'not_recorded'
  BEGIN
    SELECT RAISE(ABORT, 'new approval ask cannot insert custody=not_recorded');
  END;
  """,
)


@dataclass(frozen=True, kw_only=True)
class VoteOutcome:
  """Typed outcome of recording a vote on an approval ask (§3.1 / F4)."""

  status: Literal["decided", "replayed", "lost", "refused"]
  request: ApprovalRequest


@dataclass(frozen=True, kw_only=True)
class ApprovalSupersession:
  predecessor_approval_id: str
  successor_approval_id: str | None
  cause: Literal["policy_generation", "prepared_plan", "not_recorded"]
  published_at: str | None = None


@dataclass(frozen=True, kw_only=True)
class AskEndedBy:
  kind: Literal["vote", "policy", "cancellation", "superseded", "not_recorded", "undecided"]
  vote_id: str | None = None
  cancellation_id: str | None = None
  operation: str | None = None
  reason: str | None = None
  successor_approval_id: str | None = None
  quarantined: bool = False

CancellationOperation = Literal["cancel_undecided", "quarantine_ask"]
CancellationOutcomeKind = Literal["applied", "lost", "refused"]
CancellationExecution = Literal["prevented", "already_claimed", "completed", "live"]


@dataclass(frozen=True, kw_only=True)
class CancellationOutcome:
  """Typed result of `cancel_undecided` or `quarantine_ask` (design 2026-11-30 §3.3)."""

  cancellation_id: str
  approval_id: str
  operation: CancellationOperation
  outcome: CancellationOutcomeKind
  found_state: str
  ended_ask: bool
  request: ApprovalRequest | None = None
  execution: CancellationExecution | None = None
  revoked_grant_ids: tuple[str, ...] = ()
  effects_owed: bool = False
  refusal_code: str | None = None


def cancellation_outcome(
  operation: CancellationOperation,
  ask_state: str,
  *,
  identity_matches: bool,
) -> tuple[CancellationOutcomeKind, bool]:
  """Pure transition table for §3.3 cancellation and quarantine."""
  if operation not in ("cancel_undecided", "quarantine_ask"):
    raise ValueError(f"unsupported cancellation operation: {operation!r}")
  if ask_state not in ("created", "pending_user", "approved", "denied", "auto_approved", "auto_denied", "expired"):
    raise ValueError(f"unsupported ask state: {ask_state!r}")
  if not identity_matches:
    return ("refused", False)
  undecided = ask_state in ("created", "pending_user")
  if operation == "cancel_undecided":
    return ("applied", True) if undecided else ("lost", False)
  return ("applied", undecided)


@dataclass(frozen=True, kw_only=True)
class AdmitAskOutcome:
  """Typed result of single-transaction `admit_ask` (design 2026-11-30 §3.1 & §4.2)."""

  status: Literal["admitted", "already_admitted", "refused"]
  request: ApprovalRequest | None = None
  nonce: str | None = None
  refusal_code: str | None = None


@dataclass(frozen=True, kw_only=True)
class ResumeParkedAskOutcome:
  """Typed result of `resume_parked_ask` (design 2026-11-30 §3.1 & §4.2)."""

  status: Literal["resumed", "lost"]
  found_state: str
  request: ApprovalRequest | None = None
  nonce: str | None = None


_AUTONOMOUS_APPROVAL_DELIVERY_CONTEXT_FIELDS = frozenset({
  "task_id",
  "control_run_id",
  "session_id",
  "channel_id",
  "tool_call_id",
  "nonce",
})
_SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm")
_SQLITE_MAX_INTEGER = (1 << 63) - 1


class ApprovalLedgerUnavailable(RuntimeError):
  """The store cannot answer: its ledger file is not the one it can open and own.

  The file or its directory is missing, is not a regular file, was replaced, or
  has unsafe ownership, mode or identity. A `RuntimeError`, so every existing
  catcher of the store's file checks still catches it; a reader of the store
  maps this type, never a bare `RuntimeError`.

  `retryable` is True when the ledger is only busy (SQLITE_BUSY or SQLITE_LOCKED,
  another connection holds it): the same call can succeed later. Every other
  refusal is a ledger the store cannot own, which a retry does not change.
  """

  def __init__(self, message: str = "", *, retryable: bool = False) -> None:
    super().__init__(message)
    self.retryable = retryable


# _connection wraps parent/file open OSError into ApprovalLedgerUnavailable, and a busy
# ledger on any statement inside `with conn:` into its retryable form. Other sqlite3.Error
# and OSError from queries, fcntl.flock and conn.close() stay unwrapped.
class ApprovalLedgerCustodyUnavailable(ApprovalLedgerUnavailable):
  """Another process already holds exclusive custody of this approval ledger."""


APPROVAL_STORE_UNAVAILABLE_ERRORS: tuple[type[BaseException], ...] = (
  ApprovalLedgerUnavailable,
  *APPROVAL_REMOTE_UNAVAILABLE_ERRORS,
  OSError,
  sqlite3.Error,
)


def _require_secure_sqlite_parent(path: Path) -> os.stat_result:
  try:
    parent_stat = os.lstat(path.parent)
  except OSError as exc:
    raise ApprovalLedgerUnavailable(
      f"approval store parent is unavailable: {path.parent}"
    ) from exc
  if (
    not stat.S_ISDIR(parent_stat.st_mode)
    or parent_stat.st_uid != os.geteuid()
    or stat.S_IMODE(parent_stat.st_mode) & 0o022
  ):
    raise ApprovalLedgerUnavailable(
      f"approval store parent has unsafe file identity: {path.parent}"
    )
  return parent_stat


_CUSTODY_WAIT_SECONDS = 10.0
# SQLite's own wait for another connection's lock (Python's default, named).
_SQLITE_BUSY_TIMEOUT_SECONDS = 5.0


def _ledger_busy(exc: sqlite3.OperationalError) -> bool:
  """SQLITE_BUSY or SQLITE_LOCKED (any extended code): another connection holds the ledger."""
  code = getattr(exc, "sqlite_errorcode", None)
  if isinstance(code, int):
    return code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
  text = str(exc).lower()
  return "locked" in text or "busy" in text


def classify_approval_store_operational_error(
  exc: sqlite3.OperationalError,
  *,
  busy_message: str | None = None,
) -> ApprovalLedgerUnavailable:
  """Translate a SQLite operational error into an owner-classified `ApprovalLedgerUnavailable`."""
  if _ledger_busy(exc):
    return ApprovalLedgerUnavailable(
      busy_message if busy_message is not None else f"approval ledger busy: {exc}",
      retryable=True,
    )
  return ApprovalLedgerUnavailable(
    f"approval ledger operational failure: {exc}",
    retryable=False,
  )


def _acquire_custody(parent_fd: int) -> None:
  """Take the ledger's open/close custody lock, waiting a bounded time.

  A ledger busy past the bound (another opener's schema init that does not
  finish) is ApprovalLedgerUnavailable, never an unbounded wait.
  """
  deadline = time.monotonic() + _CUSTODY_WAIT_SECONDS
  while True:
    try:
      fcntl.flock(parent_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
      return
    except BlockingIOError:
      if time.monotonic() >= deadline:
        raise ApprovalLedgerUnavailable(
          "approval ledger busy: custody lock not acquired within "
          f"{_CUSTODY_WAIT_SECONDS:g} s",
          retryable=True,
        ) from None
      time.sleep(0.01)


def _open_secure_sqlite_parent(
  path: Path,
) -> tuple[int, os.stat_result]:
  parent_stat = _require_secure_sqlite_parent(path)
  parent_flags = (
    os.O_RDONLY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
  )
  try:
    parent_fd = os.open(path.parent, parent_flags)
  except OSError as exc:
    raise ApprovalLedgerUnavailable(
      f"approval store parent is unavailable: {path.parent}"
    ) from exc
  try:
    bound_parent_stat = os.fstat(parent_fd)
    visible_parent_stat = os.lstat(path.parent)
    if (
      not stat.S_ISDIR(bound_parent_stat.st_mode)
      or bound_parent_stat.st_dev != parent_stat.st_dev
      or bound_parent_stat.st_ino != parent_stat.st_ino
      or bound_parent_stat.st_uid != os.geteuid()
      or stat.S_IMODE(bound_parent_stat.st_mode) & 0o022
      or visible_parent_stat.st_dev != bound_parent_stat.st_dev
      or visible_parent_stat.st_ino != bound_parent_stat.st_ino
      or visible_parent_stat.st_uid != os.geteuid()
      or stat.S_IMODE(visible_parent_stat.st_mode) & 0o022
    ):
      raise ApprovalLedgerUnavailable(
        f"approval store parent identity changed: {path.parent}"
      )
    return parent_fd, bound_parent_stat
  except BaseException:
    os.close(parent_fd)
    raise


def _require_matching_sqlite_identity(
  path: Path,
  *,
  parent_fd: int,
  bound_parent_stat: os.stat_result,
  file_stat: os.stat_result,
) -> None:
  try:
    relative_stat = os.stat(
      path.name,
      dir_fd=parent_fd,
      follow_symlinks=False,
    )
    visible_stat = os.lstat(path)
    visible_parent_stat = os.lstat(path.parent)
  except OSError as exc:
    raise ApprovalLedgerUnavailable(
      f"approval store file identity unavailable: {path}"
    ) from exc
  if (
    visible_parent_stat.st_dev != bound_parent_stat.st_dev
    or visible_parent_stat.st_ino != bound_parent_stat.st_ino
    or visible_parent_stat.st_uid != os.geteuid()
    or stat.S_IMODE(visible_parent_stat.st_mode) & 0o022
    or any(
      (
        candidate.st_dev != file_stat.st_dev
        or candidate.st_ino != file_stat.st_ino
        or not stat.S_ISREG(candidate.st_mode)
        or stat.S_IMODE(candidate.st_mode) != 0o600
        or candidate.st_nlink != 1
        or candidate.st_uid != os.geteuid()
      )
      for candidate in (file_stat, relative_stat, visible_stat)
    )
  ):
    raise ApprovalLedgerUnavailable(
      f"approval store file identity changed: {path}"
    )


def _secure_create_sqlite_file(path: Path) -> os.stat_result:
  parent_fd, bound_parent_stat = _open_secure_sqlite_parent(path)
  fd = -1
  created = False
  try:
    flags = (
      os.O_RDWR
      | os.O_CREAT
      | os.O_EXCL
      | getattr(os, "O_CLOEXEC", 0)
      | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(
      path.name,
      flags,
      0o600,
      dir_fd=parent_fd,
    )
    created = True
    os.fchmod(fd, 0o600)
    os.fsync(fd)
    file_stat = os.fstat(fd)
    _require_matching_sqlite_identity(
      path,
      parent_fd=parent_fd,
      bound_parent_stat=bound_parent_stat,
      file_stat=file_stat,
    )
    os.fsync(parent_fd)
    _require_matching_sqlite_identity(
      path,
      parent_fd=parent_fd,
      bound_parent_stat=bound_parent_stat,
      file_stat=os.fstat(fd),
    )
    return file_stat
  except BaseException as exc:
    if created:
      rollback_errors: list[BaseException] = []
      try:
        opened_stat = os.fstat(fd)
        relative_stat = os.stat(
          path.name,
          dir_fd=parent_fd,
          follow_symlinks=False,
        )
        if (
          relative_stat.st_dev != opened_stat.st_dev
          or relative_stat.st_ino != opened_stat.st_ino
        ):
          raise ApprovalLedgerUnavailable(
            "approval store create rollback identity changed"
          )
        os.unlink(path.name, dir_fd=parent_fd)
      except BaseException as rollback_exc:
        rollback_errors.append(rollback_exc)
      try:
        os.fsync(parent_fd)
      except BaseException as rollback_exc:
        rollback_errors.append(rollback_exc)
      if rollback_errors:
        exc.add_note(
          "approval store create rollback failed: "
          + "; ".join(
            f"{type(error).__name__}: {error}"
            for error in rollback_errors
          )
        )
    raise
  finally:
    if fd >= 0:
      os.close(fd)
    os.close(parent_fd)


def _require_secure_sqlite_file(
  path: Path,
  *,
  expected_device: int | None = None,
  expected_inode: int | None = None,
  repair_permissions: bool = False,
) -> os.stat_result:
  parent_fd, bound_parent_stat = _open_secure_sqlite_parent(path)
  flags = (
    os.O_RDWR
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOFOLLOW", 0)
  )
  try:
    fd = os.open(path.name, flags, dir_fd=parent_fd)
  except OSError as exc:
    os.close(parent_fd)
    raise ApprovalLedgerUnavailable(
      f"approval store file is unavailable: {path}"
    ) from exc
  try:
    file_stat = os.fstat(fd)
    if (
      not stat.S_ISREG(file_stat.st_mode)
      or file_stat.st_nlink != 1
      or file_stat.st_uid != os.geteuid()
      or (
        expected_device is not None
        and file_stat.st_dev != expected_device
      )
      or (
        expected_inode is not None
        and file_stat.st_ino != expected_inode
      )
    ):
      raise ApprovalLedgerUnavailable(
        f"approval store file has unsafe identity: {path}"
      )
    if stat.S_IMODE(file_stat.st_mode) != 0o600:
      if not repair_permissions:
        raise ApprovalLedgerUnavailable(
          f"approval store file has unsafe permissions: {path}"
        )
      os.fchmod(fd, 0o600)
      os.fsync(fd)
      file_stat = os.fstat(fd)
    _require_matching_sqlite_identity(
      path,
      parent_fd=parent_fd,
      bound_parent_stat=bound_parent_stat,
      file_stat=file_stat,
    )
    os.fsync(parent_fd)
    file_stat = os.fstat(fd)
    _require_matching_sqlite_identity(
      path,
      parent_fd=parent_fd,
      bound_parent_stat=bound_parent_stat,
      file_stat=file_stat,
    )
    return file_stat
  finally:
    os.close(fd)
    os.close(parent_fd)


def _prepare_secure_sqlite_sidecar(path: Path) -> None:
  try:
    _secure_create_sqlite_file(path)
  except FileExistsError:
    _require_secure_sqlite_file(path)


def _canonical_delivery_text(
  value: Any,
  *,
  field_name: str,
  max_length: int = 512,
) -> str:
  if (
    type(value) is not str
    or (not value and field_name != "tool_call_id")
    or value != value.strip()
    or len(value) > max_length
    or "\x00" in value
  ):
    raise ValueError(
      f"autonomous approval delivery {field_name} is invalid"
    )
  return value


def _normalize_autonomous_approval_delivery_context(
  value: Mapping[str, Any],
) -> dict[str, str]:
  if not isinstance(value, Mapping) or set(value) != (
    _AUTONOMOUS_APPROVAL_DELIVERY_CONTEXT_FIELDS
  ):
    raise ValueError(
      "autonomous approval delivery context fields are invalid"
    )
  normalized = {
    field_name: _canonical_delivery_text(
      value[field_name],
      field_name=field_name,
    )
    for field_name in _AUTONOMOUS_APPROVAL_DELIVERY_CONTEXT_FIELDS
  }
  channel_id = normalized["channel_id"]
  if (
    len(channel_id) != 64
    or any(character not in "0123456789abcdef" for character in channel_id)
  ):
    raise ValueError(
      "autonomous approval delivery channel_id is invalid"
    )
  return normalized


def _datetime_to_epoch_ns(value: datetime) -> int:
  normalized = value.astimezone(UTC)
  epoch = datetime(1970, 1, 1, tzinfo=UTC)
  delta = normalized - epoch
  return (
    ((delta.days * 86_400) + delta.seconds) * 1_000_000_000
    + delta.microseconds * 1_000
  )


def _datetime_from_epoch_ns(value: int) -> datetime:
  seconds, nanoseconds = divmod(value, 1_000_000_000)
  return datetime.fromtimestamp(seconds, tz=UTC).replace(
    microsecond=nanoseconds // 1_000
  )


def _trusted_utc_now(
  conn: sqlite3.Connection,
  clock_ns: Callable[[], int],
) -> tuple[int, datetime]:
  """Advance the durable server-clock high-water or refuse rollback."""
  now_ns = clock_ns()
  prior_row = conn.execute(
    """
    SELECT observed_at_ns FROM approval_clock_high_water
    WHERE clock_id = 1
    """
  ).fetchone()
  if (
    prior_row is not None
    and now_ns < int(prior_row["observed_at_ns"])
  ):
    raise RuntimeError(
      "approval clock rollback detected"
    )
  conn.execute(
    """
    INSERT INTO approval_clock_high_water (clock_id, observed_at_ns)
    VALUES (1, ?)
    ON CONFLICT(clock_id) DO UPDATE SET
      observed_at_ns = excluded.observed_at_ns
    """,
    (now_ns,),
  )
  return now_ns, _datetime_from_epoch_ns(now_ns)


def _autonomous_approval_delivery_projection(
  row: sqlite3.Row,
) -> dict[str, Any]:
  approved = int(row["approved"])
  allow_tool_type = int(row["allow_tool_type"])
  delivery_sequence = int(row["delivery_sequence"])
  if (
    approved not in {0, 1}
    or allow_tool_type != 0
    or delivery_sequence < 1
  ):
    raise RuntimeError(
      "autonomous approval delivery outbox contains invalid values"
    )
  return {
    "delivery_sequence": delivery_sequence,
    "approval_id": str(row["approval_id"]),
    "tool_call_id": str(row["tool_call_id"]),
    "nonce": str(row["nonce"]),
    "task_id": str(row["task_id"]),
    "control_run_id": str(row["control_run_id"]),
    "session_id": str(row["session_id"]),
    "channel_id": str(row["channel_id"]),
    "approved": bool(approved),
    "allow_tool_type": False,
    "decided_at_ns": int(row["decided_at_ns"]),
    "last_attempt_ns": (
      int(row["last_attempt_ns"])
      if row["last_attempt_ns"] is not None
      else None
    ),
    "state": str(row["state"]),
    "audit_state": str(row["audit_state"]),
    "triggering_vote_id": (
      str(row["triggering_vote_id"])
      if row["triggering_vote_id"] is not None
      else None
    ),
    "vote_audit_entry_id": (
      str(row["vote_audit_entry_id"])
      if row["vote_audit_entry_id"] is not None
      else None
    ),
    "terminal_audit_entry_id": str(
      row["terminal_audit_entry_id"]
    ),
    "attempt_count": int(row["attempt_count"]),
    "last_error": (
      str(row["last_error"])
      if row["last_error"] is not None
      else None
    ),
    "created_at": str(row["created_at"]),
    "updated_at": str(row["updated_at"]),
    "audit_ready_at": (
      str(row["audit_ready_at"])
      if row["audit_ready_at"] is not None
      else None
    ),
    "published_at": (
      str(row["published_at"])
      if row["published_at"] is not None
      else None
    ),
    "acknowledged_at": (
      str(row["acknowledged_at"])
      if row["acknowledged_at"] is not None
      else None
    ),
    "quarantined_at": (
      str(row["quarantined_at"])
      if row["quarantined_at"] is not None
      else None
    ),
  }


def _autonomous_approval_audit_entry_id(
  *,
  event_type: str,
  approval_id: str,
  tool_call_id: str,
  nonce: str,
  source_id: str,
  event_at_ns: int,
) -> str:
  identity = "\0".join((
    "autonomous-approval-delivery-audit-v1",
    event_type,
    approval_id,
    tool_call_id,
    nonce,
    source_id,
    str(event_at_ns),
  )).encode("utf-8")
  return (
    "autonomous-approval-delivery-v1:"
    f"{hashlib.sha256(identity).hexdigest()}"
  )


def _approval_policy_setting_from_row(row: sqlite3.Row) -> ApprovalPolicySetting:
  return ApprovalPolicySetting(
    approval_policy=parse_approval_policy_mode(row["approval_policy"]),
    version=int(row["version"]),
    set_at=_rows.dt_from_text(row["set_at"]),
    set_by=str(row["set_by"]),
    set_by_caller_kind=str(row["set_by_caller_kind"]),
    set_from_channel=(
      str(row["set_from_channel"]) if row["set_from_channel"] is not None else None
    ),
  )


# The two columns that record who cast a vote, each a closed set (human, agent, or
# NULL). SQLite cannot add a CHECK to a column that already exists, so the store
# holds the same rule as a BEFORE INSERT and a BEFORE UPDATE trigger per column,
# created with the schema; a stored value outside the set refuses the open by name.
_VOTE_CALLER_KIND_COLUMNS: tuple[tuple[str, str], ...] = (
  ("approval_votes", "caller_kind"),
  ("approval_requests", "decider_caller_kind"),
)


def _enforce_vote_caller_kind_columns(conn: sqlite3.Connection) -> None:
  conn.execute("BEGIN IMMEDIATE")
  try:
    for table, column in _VOTE_CALLER_KIND_COLUMNS:
      stored = conn.execute(
        f"SELECT DISTINCT {column} FROM {table} "
        f"WHERE {column} IS NOT NULL AND {column} NOT IN ('human', 'agent') LIMIT 5"
      ).fetchall()
      if stored:
        raise ApprovalCallerKindError(
          f"{table}.{column} holds values outside human, agent or none: "
          f"{[row[0] for row in stored]!r}"
        )
      for name, event in (("insert", "INSERT"), ("update", f"UPDATE OF {column}")):
        conn.execute(
          f"CREATE TRIGGER IF NOT EXISTS {table}_{column}_closed_set_{name} "
          f"BEFORE {event} ON {table} "
          f"WHEN NEW.{column} IS NOT NULL AND NEW.{column} NOT IN ('human', 'agent') "
          f"BEGIN SELECT RAISE(ABORT, '{table}.{column} is not human, agent or none'); END"
        )
    conn.commit()
  except BaseException:
    conn.rollback()
    raise


_PASSKEY_EVIDENCE_TABLES: tuple[str, ...] = (
  "approval_requests",
  "approval_votes",
  "trade_decisions",
)


def _enforce_passkey_evidence_columns(conn: sqlite3.Connection) -> None:
  """Enforce atomic all-or-none passkey evidence and closed server-set `decision_kind`."""
  conn.execute("BEGIN IMMEDIATE")
  try:
    for table in _PASSKEY_EVIDENCE_TABLES:
      bad = conn.execute(
        f"""
        SELECT 1 FROM {table}
        WHERE (
          (decider_passkey_credential_id IS NULL) != (passkey_authenticator_data IS NULL)
          OR (decider_passkey_credential_id IS NULL) != (passkey_client_data_json IS NULL)
          OR (decider_passkey_credential_id IS NULL) != (passkey_signature IS NULL)
        )
        OR (
          decider_passkey_credential_id IS NOT NULL
          AND (
            typeof(decider_passkey_credential_id) != 'text'
            OR length(decider_passkey_credential_id) = 0
            OR typeof(passkey_authenticator_data) != 'blob'
            OR length(passkey_authenticator_data) = 0
            OR typeof(passkey_client_data_json) != 'blob'
            OR length(passkey_client_data_json) = 0
            OR typeof(passkey_signature) != 'blob'
            OR length(passkey_signature) = 0
            OR decision_kind != 'person_on_the_spot'
          )
        )
        OR (
          decision_kind IS NOT NULL
          AND decision_kind NOT IN ('person_on_the_spot', 'standing_instruction')
        )
        LIMIT 1
        """
      ).fetchall()
      if bad:
        raise ValueError(f"{table} holds malformed passkey evidence or decision_kind")
      for name, event in (("insert", "INSERT"), ("update", "UPDATE")):
        conn.execute(
          f"""
          CREATE TRIGGER IF NOT EXISTS {table}_passkey_evidence_integrity_{name}
          BEFORE {event} ON {table}
          WHEN (
            (NEW.decider_passkey_credential_id IS NULL) != (NEW.passkey_authenticator_data IS NULL)
            OR (NEW.decider_passkey_credential_id IS NULL) != (NEW.passkey_client_data_json IS NULL)
            OR (NEW.decider_passkey_credential_id IS NULL) != (NEW.passkey_signature IS NULL)
          )
          OR (
            NEW.decider_passkey_credential_id IS NOT NULL
            AND (
              typeof(NEW.decider_passkey_credential_id) != 'text'
              OR length(NEW.decider_passkey_credential_id) = 0
              OR typeof(NEW.passkey_authenticator_data) != 'blob'
              OR length(NEW.passkey_authenticator_data) = 0
              OR typeof(NEW.passkey_client_data_json) != 'blob'
              OR length(NEW.passkey_client_data_json) = 0
              OR typeof(NEW.passkey_signature) != 'blob'
              OR length(NEW.passkey_signature) = 0
              OR NEW.decision_kind != 'person_on_the_spot'
            )
          )
          OR (
            NEW.decision_kind IS NOT NULL
            AND NEW.decision_kind NOT IN ('person_on_the_spot', 'standing_instruction')
          )
          BEGIN
            SELECT RAISE(ABORT, '{table} passkey evidence or decision_kind invariant violated');
          END
          """
        )
    conn.commit()
  except BaseException:
    conn.rollback()
    raise


def _approval_vote_from_row(row: sqlite3.Row) -> ApprovalVote:
  decision = str(row["decision"])
  decided_at = _dt_from_text(str(row["decided_at"]))
  if (
    decision != "approved"
    and decision != "denied"
  ) or decided_at is None:
    raise RuntimeError(
      "autonomous approval delivery vote row is invalid"
    )
  return ApprovalVote(
    vote_id=str(row["vote_id"]),
    approval_id=str(row["approval_id"]),
    decider_id=str(row["decider_id"]),
    decider_role=(
      str(row["decider_role"])
      if row["decider_role"] is not None
      else None
    ),
    caller_kind=parse_vote_caller_kind(row["caller_kind"], field="approval_votes.caller_kind"),
    decider_signed_in=(
      stored_decider_signed_in(row["decider_signed_in"], field="approval_votes.decider_signed_in")
      if "decider_signed_in" in row.keys() else None
    ),
    decider_connection_id=(
      parse_decider_connection_id(
        row["decider_connection_id"], field="approval_votes.decider_connection_id",
      )
      if "decider_connection_id" in row.keys() else None
    ),
    approval_grade=(
      parse_approval_grade(row["approval_grade"], field="approval_votes.approval_grade")
      if "approval_grade" in row.keys() else None
    ),
    decider_sign_in_method=(
      parse_decider_sign_in_method(
        row["decider_sign_in_method"], field="approval_votes.decider_sign_in_method",
      )
      if "decider_sign_in_method" in row.keys() else None
    ),
    decider_signed_in_at=(
      str(row["decider_signed_in_at"])
      if "decider_signed_in_at" in row.keys() and row["decider_signed_in_at"] is not None
      else None
    ),
    decider_surface=(
      parse_decider_surface(row["decider_surface"], field="approval_votes.decider_surface")
      if "decider_surface" in row.keys() else None
    ),
    decision=decision,
    decision_reason=(
      str(row["decision_reason"])
      if row["decision_reason"] is not None
      else None
    ),
    decided_at=decided_at,
  )


def _insert_autonomous_approval_delivery_in_transaction(
  conn: sqlite3.Connection,
  *,
  clock_ns: Callable[[], int],
  request: ApprovalRequest,
  delivery: Mapping[str, str],
  approved: bool,
  vote: ApprovalVote | None,
) -> dict[str, Any]:
  expected_state = "approved" if approved else "denied"
  if request.state != expected_state:
    raise ValueError(
      "autonomous approval delivery disagrees with durable state"
    )
  if request.tool_call_id != delivery["tool_call_id"]:
    raise ValueError(
      "autonomous approval delivery tool-call identity changed"
    )
  if (
    request.request_id != delivery["control_run_id"]
    or request.run_id != delivery["control_run_id"]
    or request.session_id != delivery["session_id"]
  ):
    raise ValueError(
      "autonomous approval delivery run identity changed"
    )
  if request.decided_at is None:
    raise RuntimeError(
      "terminal autonomous approval is missing decided_at"
    )
  if vote is not None and (
    vote.approval_id != request.approval_id
    or vote.decision != expected_state
    or _datetime_to_epoch_ns(vote.decided_at)
    != _datetime_to_epoch_ns(request.decided_at)
  ):
    raise ValueError(
      "autonomous approval delivery vote identity changed"
    )
  decided_at_ns = _datetime_to_epoch_ns(request.decided_at)
  vote_audit_entry_id = (
    _autonomous_approval_audit_entry_id(
      event_type="vote_recorded",
      approval_id=request.approval_id,
      tool_call_id=request.tool_call_id,
      nonce=delivery["nonce"],
      source_id=vote.vote_id,
      event_at_ns=_datetime_to_epoch_ns(vote.decided_at),
    )
    if vote is not None
    else None
  )
  terminal_audit_entry_id = _autonomous_approval_audit_entry_id(
    event_type=expected_state,
    approval_id=request.approval_id,
    tool_call_id=request.tool_call_id,
    nonce=delivery["nonce"],
    source_id=vote.vote_id if vote is not None else "cancellation",
    event_at_ns=decided_at_ns,
  )
  delivery_now = _dt_to_text(_trusted_utc_now(conn, clock_ns)[1])
  sequence_row = conn.execute(
    """
    SELECT next_value
    FROM autonomous_approval_delivery_sequence
    WHERE sequence_id = 1
    """
  ).fetchone()
  if sequence_row is None:
    delivery_sequence = 1
    conn.execute(
      """
      INSERT INTO autonomous_approval_delivery_sequence (
        sequence_id, next_value
      ) VALUES (1, 2)
      """
    )
  else:
    delivery_sequence = int(sequence_row["next_value"])
    if not 1 <= delivery_sequence < _SQLITE_MAX_INTEGER:
      raise RuntimeError(
        "autonomous approval delivery sequence is invalid"
      )
    cursor = conn.execute(
      """
      UPDATE autonomous_approval_delivery_sequence
      SET next_value = ?
      WHERE sequence_id = 1 AND next_value = ?
      """,
      (delivery_sequence + 1, delivery_sequence),
    )
    if cursor.rowcount != 1:
      raise RuntimeError(
        "autonomous approval delivery sequence changed"
      )
  conn.execute(
    """
    INSERT INTO autonomous_approval_delivery_outbox (
      delivery_sequence, approval_id, tool_call_id, nonce,
      task_id, control_run_id,
      session_id, channel_id, approved, allow_tool_type,
      decided_at_ns,
      last_attempt_ns, state, audit_state,
      triggering_vote_id,
      vote_audit_entry_id, terminal_audit_entry_id,
      attempt_count, last_error, created_at, updated_at,
      audit_ready_at, published_at, acknowledged_at, quarantined_at
    ) VALUES (
      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
    )
    """,
    (
      delivery_sequence,
      request.approval_id,
      request.tool_call_id,
      delivery["nonce"],
      delivery["task_id"],
      delivery["control_run_id"],
      delivery["session_id"],
      delivery["channel_id"],
      1 if approved else 0,
      0,
      decided_at_ns,
      None,
      "pending",
      "pending",
      vote.vote_id if vote is not None else None,
      vote_audit_entry_id,
      terminal_audit_entry_id,
      0,
      None,
      delivery_now,
      delivery_now,
      None,
      None,
      None,
      None,
    ),
  )
  delivery_row = conn.execute(
    """
    SELECT * FROM autonomous_approval_delivery_outbox
    WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
    """,
    (
      request.approval_id,
      request.tool_call_id,
      delivery["nonce"],
    ),
  ).fetchone()
  if delivery_row is None:
    raise RuntimeError(
      "autonomous approval delivery outbox insert failed"
    )
  stored_delivery = _autonomous_approval_delivery_projection(
    delivery_row
  )
  expected_delivery = {
    "approval_id": request.approval_id,
    "tool_call_id": request.tool_call_id,
    "nonce": delivery["nonce"],
    "task_id": delivery["task_id"],
    "control_run_id": delivery["control_run_id"],
    "session_id": delivery["session_id"],
    "channel_id": delivery["channel_id"],
    "approved": approved,
    "allow_tool_type": False,
    "decided_at_ns": decided_at_ns,
    "triggering_vote_id": (
      vote.vote_id if vote is not None else None
    ),
    "vote_audit_entry_id": vote_audit_entry_id,
    "terminal_audit_entry_id": terminal_audit_entry_id,
  }
  if any(
    stored_delivery[field_name] != expected_value
    for field_name, expected_value in expected_delivery.items()
  ):
    raise ValueError(
      "autonomous approval delivery id was reused with different content"
    )
  return stored_delivery


class PersistentGrantCancellationFenced(RuntimeError):
  """A grant cannot become visible after its approval entered cancellation."""


ApprovalExecutableBindingErrorCode = Literal[
  "missing_binding",
  "nonce_mismatch",
  "tenant_mismatch",
  "call_identity_mismatch",
  "operand_mismatch",
  "decision_mismatch",
  "execution_outcome_unknown",
  "claim_token_mismatch",
  "result_mismatch",
  "unknown_nonce",
  "ambiguous_nonce",
]


class ApprovalExecutableBindingError(ValueError):
  """Private approval identity or operand integrity failed without exposing input."""

  def __init__(self, code: ApprovalExecutableBindingErrorCode) -> None:
    self.code = code
    super().__init__(f"approval executable binding: {code}")


@dataclass(frozen=True, slots=True)
class ApprovalRequestLocator:
  """Safe durable call references, without executor operands or approval nonce."""

  approval_id: str
  tool_call_id: str
  job_id: str | None
  root_turn_id: str | None
  executable_binding_state: Literal["captured", "not_restorable"]
  continuation_refusal: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True, repr=False)
class ExecutableApprovalBinding:
  """Executor-only operands; never a public approval projection or audit payload."""

  approval_id: str
  job_id: str
  tool_call_id: str
  nonce: str
  tenant_storage_id: str
  tool_name: str
  prepared_input: Mapping[str, object] = field(repr=False)
  dispatch_context: Mapping[str, object] = field(repr=False)
  exact_backend: str | None
  credential_generation_ref: str | None
  operand_digest: str

  def __post_init__(self) -> None:
    try:
      prepared = CanonicalPreparedToolCall(
        prepared_input=self.prepared_input,
        exact_backend=self.exact_backend,
      )
      context = CanonicalPreparedToolCall(prepared_input=self.dispatch_context)
    except (TypeError, ValueError):
      raise ApprovalExecutableBindingError("operand_mismatch") from None
    object.__setattr__(self, "prepared_input", prepared.prepared_input)
    object.__setattr__(self, "dispatch_context", context.prepared_input)


def _executable_operand_digest(
  metadata: Mapping[str, Any] | sqlite3.Row,
  prepared_input: dict[str, object],
  dispatch_context: dict[str, object],
) -> str:
  # Identity is included so corrupted metadata cannot rebind valid operand bytes.
  envelope = {
    key: metadata[key]
    for key in (
      "approval_id",
      "job_id",
      "tool_call_id",
      "nonce",
      "tenant_storage_id",
      "tool_name",
      "exact_backend",
      "credential_generation_ref",
      "request_args_hash",
    )
  }
  envelope["prepared_input"] = prepared_input
  envelope["dispatch_context"] = dispatch_context
  return "sha256:" + hashlib.sha256(
    _rows.identity_json_dumps(envelope).encode("utf-8")
  ).hexdigest()


def _executable_result_digest(
  binding: ExecutableApprovalBinding,
  claim_token: str,
  decision_state_version: int,
  result_json: str,
) -> str:
  envelope = {
    "operand_digest": binding.operand_digest,
    "claim_token": claim_token,
    "decision_state_version": decision_state_version,
    "result_json": result_json,
  }
  return "sha256:" + hashlib.sha256(
    _rows.identity_json_dumps(envelope).encode("utf-8")
  ).hexdigest()


def _executable_result_json(tool_result: ToolResult) -> str:
  value, error = tool_result
  kind = "json"
  if isinstance(value, AgentCompletionEnvelope):
    kind = "AgentCompletionEnvelope"
    value = value.model_dump(mode="json")
  elif isinstance(value, TaskResult):
    kind = "TaskResult"
    value = value.model_dump(mode="json")
  # Keep the owner's typed result and private child evidence, rather than the
  # runner's later public/model-bound projection or a lossy default=str encoding.
  return canonical_json_strict([{"kind": kind, "value": value}, error])


def _restore_executable_result(value: dict[str, Any]) -> Any:
  if set(value) != {"kind", "value"}:
    raise ApprovalExecutableBindingError("result_mismatch")
  if value["kind"] == "json":
    return value["value"]
  if value["kind"] == "AgentCompletionEnvelope":
    return AgentCompletionEnvelope.model_validate(value["value"])
  if value["kind"] == "TaskResult":
    return TaskResult.model_validate(value["value"])
  raise ApprovalExecutableBindingError("result_mismatch")


def _verify_executable_request_identity(
  metadata: Mapping[str, Any] | sqlite3.Row,
  request: ApprovalRequest,
) -> None:
  if request.user_id != metadata["tenant_storage_id"]:
    raise ApprovalExecutableBindingError("tenant_mismatch")
  if (
    request.approval_id != metadata["approval_id"]
    or request.tool_call_id != metadata["tool_call_id"]
    or request.tool_name != metadata["tool_name"]
  ):
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  if request.args_hash != metadata["request_args_hash"]:
    raise ApprovalExecutableBindingError("operand_mismatch")


def _executable_binding_payload(
  *,
  approval_id: str,
  job_id: str,
  tool_call_id: str,
  nonce: str,
  tenant_storage_id: str,
  tool_name: str,
  prepared_call: CanonicalPreparedToolCall,
  dispatch_context: Mapping[str, object],
  credential_generation_ref: str | None,
) -> tuple[dict[str, Any], Any, str, Any, str]:
  """Validate binding identity and canonicalize its private operands."""

  metadata: dict[str, Any] = {
    "approval_id": approval_id,
    "job_id": job_id,
    "tool_call_id": tool_call_id,
    "nonce": nonce,
    "tenant_storage_id": tenant_storage_id,
    "tool_name": tool_name,
    "exact_backend": prepared_call.exact_backend,
    "credential_generation_ref": credential_generation_ref,
  }
  if any(
    type(metadata[key]) is not str or (not metadata[key] and key != "tool_call_id")
    for key in (
      "approval_id", "job_id", "tool_call_id", "nonce",
      "tenant_storage_id", "tool_name",
    )
  ):
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  if credential_generation_ref is not None and (
    type(credential_generation_ref) is not str or not credential_generation_ref
  ):
    raise ApprovalExecutableBindingError("call_identity_mismatch")
  try:
    prepared_input = prepared_call.materialize_input()
    prepared_input_json = _rows.identity_json_dumps(prepared_input)
    context = CanonicalPreparedToolCall(
      prepared_input=dispatch_context,
    ).materialize_input()
    dispatch_context_json = _rows.identity_json_dumps(context)
  except (TypeError, ValueError):
    raise ApprovalExecutableBindingError("operand_mismatch") from None
  return metadata, prepared_input, prepared_input_json, context, dispatch_context_json


def _without_call_index(dispatch_context: object) -> object:
  if not isinstance(dispatch_context, dict):
    return dispatch_context
  return {key: value for key, value in dispatch_context.items() if key != "call_index"}


def _insert_executable_binding(
  conn: sqlite3.Connection,
  metadata: Mapping[str, Any],
  prepared_input_json: str,
  dispatch_context_json: str,
  operand_digest: str,
) -> None:
  conn.execute(
    """
    INSERT INTO approval_executable_bindings (
      approval_id, job_id, tool_call_id, nonce, tenant_storage_id,
      tool_name, prepared_input_json, dispatch_context_json, exact_backend,
      credential_generation_ref, request_args_hash, operand_digest
    ) VALUES (
      :approval_id, :job_id, :tool_call_id, :nonce, :tenant_storage_id,
      :tool_name, :prepared_input_json, :dispatch_context_json, :exact_backend,
      :credential_generation_ref, :request_args_hash, :operand_digest
    )
    """,
    {
      **metadata,
      "prepared_input_json": prepared_input_json,
      "dispatch_context_json": dispatch_context_json,
      "operand_digest": operand_digest,
    },
  )


RootTurnRecordErrorCode = Literal[
  "missing_root_turn", "tenant_mismatch", "snapshot_mismatch", "turn_link_mismatch",
]


class RootTurnRecordError(ValueError):
  """Private root custody failed without exposing the retained authority."""

  def __init__(self, code: RootTurnRecordErrorCode) -> None:
    self.code = code
    super().__init__(f"approval root turn: {code}")


class ApprovalNotDecidable(ValueError):
  """A vote reached an ask that is neither waiting for a decision nor decided.

  Refused before any vote row, evidence or delivery row is written."""

  def __init__(self, approval_id: str, state: str) -> None:
    self.approval_id = approval_id
    self.state = state
    super().__init__(f"approval {approval_id} is {state}: not decidable")


class ApprovalLedgerMigrationRefused(ValueError):
  """A durable row cannot be carried without guessing its identity."""

  def __init__(self, table: str, key: str | None = None) -> None:
    self.table = table if key is not None else None
    self.key = key
    super().__init__(f"approval ledger migration refused: {table} {key}" if key is not None else table)


@dataclass(frozen=True, slots=True)
class RootTurnExecutableRef:
  approval_id: str | None
  tool_call_id: str
  nonce: str


@dataclass(frozen=True, slots=True, repr=False)
class RootTurnRecord:
  """Executor-only authority; JSON contains references, never credential material."""

  job_id: str
  turn_id: str
  tenant_storage_id: str
  capability_bind_json: str
  credential_generation_ref: str | None
  effective_grant_json: str
  grant_digest: str
  research_binding_json: str
  selection_snapshot_json: str
  selection_provenance_json: str
  approval_route_kind: str
  policy_generation_ref: str
  created_at: datetime
  executable_refs: tuple[RootTurnExecutableRef, ...]


@dataclass(frozen=True, slots=True)
class PolicyGeneration:
  generation_ref: str
  policy_id: str
  policy_version: str
  policy_bundle_hash: str


@dataclass(frozen=True, slots=True)
class PolicyGenerationMismatch:
  recorded: str
  current: str
  code: Literal["approval_policy_generation_mismatch"] = (
    "approval_policy_generation_mismatch"
  )


def verify_policy_generation(
  recorded: str,
  current: str,
) -> PolicyGenerationMismatch | None:
  """Compare canonical generation references; the caller owns restore behavior."""
  if recorded == current:
    return None
  return PolicyGenerationMismatch(recorded=recorded, current=current)


# A predecessor expired by a policy-generation re-issue names its successor.
_REISSUED_AS = "approval policy generation changed; re-issued as "

_UNVERIFIED_ROOT_TURN_DIGEST_PREFIX = "migration-unverified:"

# One row per user. ``set_from_channel`` is a fact of the write: NULL when the
# setter's session had no channel (an unpinned login, the CLI's included).
_APPROVAL_POLICY_SETTINGS_COLUMNS = """
  tenant_storage_id TEXT PRIMARY KEY,
  approval_policy TEXT NOT NULL
    CHECK (approval_policy IN ('approve_all', 'ask_all')),
  set_at TEXT NOT NULL,
  set_by TEXT NOT NULL,
  set_by_caller_kind TEXT NOT NULL,
  set_from_channel TEXT CHECK (set_from_channel IS NULL OR length(trim(set_from_channel)) > 0),
  version INTEGER NOT NULL CHECK (version > 0),
  set_by_connection_id TEXT
"""


# The owed-audit sweep of `record_trade_decision`: rows taken per sweep, and the failed
# attempts after which the sweep abandons a row (a resend of its own id still completes it).
_TRADE_AUDIT_SWEEP_LIMIT = 10
_TRADE_AUDIT_MAX_ATTEMPTS = 5

# A person's confirmed trade decisions. `superseded_by` is the later decision that
# covers any of this one's instruction ids. `audit_attempts` counts the sweep's failed
# tries at an owed audit entry (added to a Part 2 ledger at open). `trade_decision_legs`
# is the index the supersession lookup uses: one row per instruction a decision covers.
_TRADE_DECISIONS_SCHEMA = (
  """
  CREATE TABLE IF NOT EXISTS trade_decisions (
    reference TEXT PRIMARY KEY CHECK (length(reference) = 32),
    tenant_storage_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    act TEXT NOT NULL CHECK (act IN ('place_order', 'cancel_order')),
    instructions_json TEXT NOT NULL,
    decider_id TEXT NOT NULL,
    decider_caller_kind TEXT NOT NULL CHECK (decider_caller_kind = 'human'),
    decider_signed_in INTEGER CHECK (decider_signed_in IS NULL OR decider_signed_in IN (0, 1)),
    decider_passkey_credential_id TEXT,
    passkey_authenticator_data BLOB,
    passkey_client_data_json BLOB,
    passkey_signature BLOB,
    decision_kind TEXT,
    approval_grade TEXT,
    decider_sign_in_method TEXT,
    decider_signed_in_at TEXT,
    decider_surface TEXT,
    channel TEXT CHECK (channel IS NULL OR length(trim(channel)) > 0),
    decided_at TEXT NOT NULL,
    confirmation_id TEXT NOT NULL CHECK (length(confirmation_id) = 32),
    content_sha256 TEXT NOT NULL,
    superseded_by TEXT CHECK (superseded_by IS NULL OR length(superseded_by) = 32),
    audited_at TEXT,
    audit_attempts INTEGER NOT NULL DEFAULT 0,
    UNIQUE (tenant_storage_id, confirmation_id)
  )
  """,
  """
  CREATE TABLE IF NOT EXISTS trade_decision_legs (
    reference TEXT NOT NULL,
    tenant_storage_id TEXT NOT NULL,
    instruction_id TEXT NOT NULL,
    PRIMARY KEY (reference, instruction_id)
  )
  """,
  "CREATE INDEX IF NOT EXISTS idx_trade_decision_legs_instruction "
  "ON trade_decision_legs(tenant_storage_id, instruction_id)",
)


PERSON_PASSKEYS_SCHEMA = (
  """
  CREATE TABLE IF NOT EXISTS person_passkeys (
    credential_id TEXT PRIMARY KEY CHECK (length(credential_id) > 0),
    risk_user_id TEXT NOT NULL CHECK (length(risk_user_id) > 0),
    public_key_cose BLOB NOT NULL CHECK (typeof(public_key_cose) = 'blob' AND length(public_key_cose) > 0),
    alg INTEGER NOT NULL CHECK (alg IN (-7, -8, -257)),
    sign_count INTEGER NOT NULL CHECK (sign_count >= 0),
    transports_json TEXT NOT NULL DEFAULT '[]',
    aaguid TEXT NOT NULL CHECK (length(aaguid) = 32),
    label TEXT NOT NULL CHECK (length(trim(label)) > 0),
    created_at TEXT NOT NULL,
    created_under TEXT NOT NULL CHECK (length(created_under) > 0),
    usable_from TEXT NOT NULL,
    revoked_at TEXT
  )
  """,
  "CREATE INDEX IF NOT EXISTS idx_person_passkeys_user "
  "ON person_passkeys(risk_user_id, created_at, credential_id)",
  """
  CREATE TABLE IF NOT EXISTS passkey_ceremonies (
    ceremony_id TEXT PRIMARY KEY CHECK (length(ceremony_id) = 32),
    risk_user_id TEXT NOT NULL CHECK (length(risk_user_id) > 0),
    purpose TEXT NOT NULL CHECK (purpose IN ('add_vouch', 'revoke', 'register_r1', 'register_r2')),
    target_credential_id TEXT,
    challenge BLOB NOT NULL CHECK (typeof(challenge) = 'blob' AND length(challenge) = 32),
    vouching_credential_id TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    consumed_at TEXT
  )
  """,
  "CREATE INDEX IF NOT EXISTS idx_passkey_ceremonies_user "
  "ON passkey_ceremonies(risk_user_id, expires_at)",
  """
  CREATE TABLE IF NOT EXISTS passkey_vouch_tickets (
    ticket_id TEXT PRIMARY KEY CHECK (length(ticket_id) = 32),
    risk_user_id TEXT NOT NULL CHECK (length(risk_user_id) > 0),
    vouching_credential_id TEXT NOT NULL REFERENCES person_passkeys(credential_id),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    consumed_at TEXT,
    voided_at TEXT
  )
  """,
  "CREATE INDEX IF NOT EXISTS idx_passkey_vouch_tickets_key "
  "ON passkey_vouch_tickets(vouching_credential_id, consumed_at, voided_at)",
)


def _parse_decision_handle_kind(value: object) -> DecisionHandleKind:
  """Runtime handle-kind parser at store entry (U1 binding condition)."""
  if value == "approval" and type(value) is str:
    return "approval"
  if value == "confirmation" and type(value) is str:
    return "confirmation"
  raise PasskeyError("passkey_assertion_refused")


def _require_fresh_trade_record_for_passkey(record: TradeRecord, *, now: datetime) -> None:
  moment = now.astimezone(UTC)
  if record.act == "cancel_order":
    for item in record.instructions:
      if type(item.expires_at) is not str:
        raise PasskeyError("passkey_assertion_refused")
      try:
        parsed = datetime.fromisoformat(item.expires_at)
      except ValueError:
        raise PasskeyError("passkey_assertion_refused") from None
      if parsed.tzinfo is None or parsed.astimezone(UTC) <= moment:
        raise PasskeyError("passkey_assertion_refused")


def _matches_stored_passkey_row(
  row: sqlite3.Row,
  parsed_assertion: PasskeyAssertionInput | None,
) -> bool:
  if parsed_assertion is None:
    return row["decider_passkey_credential_id"] is None
  raw_auth = row["passkey_authenticator_data"]
  raw_client = row["passkey_client_data_json"]
  raw_sig = row["passkey_signature"]
  return parsed_assertion.matches_stored_bytes(
    credential_id=row["decider_passkey_credential_id"],
    authenticator_data=bytes(raw_auth) if isinstance(raw_auth, (bytes, memoryview)) else None,
    client_data_json=bytes(raw_client) if isinstance(raw_client, (bytes, memoryview)) else None,
    signature=bytes(raw_sig) if isinstance(raw_sig, (bytes, memoryview)) else None,
  )


def _require_numeric_risk_user(user_id: object, *, error_code: Literal[
  "passkey_assertion_refused", "passkey_registration_refused",
] = "passkey_assertion_refused") -> str:
  if type(user_id) is not str:
    raise PasskeyError(error_code)
  try:
    parsed = parse_storage_identity(user_id)
  except ValueError:
    raise PasskeyError(error_code) from None
  if parsed.form != "numeric":
    raise PasskeyError(error_code)
  return parsed.storage_id


@dataclass(frozen=True, kw_only=True)
class RegisteredPasskey:
  credential_id: str
  risk_user_id: str
  alg: PasskeyAlgorithm
  sign_count: int
  transports: tuple[PasskeyTransport, ...]
  aaguid: str
  label: str
  created_at: datetime
  created_under: str
  usable_from: datetime
  revoked_at: datetime | None = None

  def is_usable_at(self, moment: datetime) -> bool:
    return self.revoked_at is None and self.usable_from <= moment


@dataclass(frozen=True, kw_only=True)
class PasskeyCeremonyChallenge:
  ceremony_id: str
  purpose: PasskeyCeremonyPurpose
  rp_id: str
  challenge_base64url: str
  allow_credential_ids: tuple[str, ...]
  expires_at: datetime


@dataclass(frozen=True, kw_only=True)
class PasskeyVouchTicket:
  ticket_id: str
  vouching_credential_id: str
  expires_at: datetime


@dataclass(frozen=True, kw_only=True)
class PasskeyRegisterOptions:
  ceremony_id: str
  mode: PasskeyRegistrationMode
  rp_id: str
  user_handle_base64url: str
  challenge_base64url: str
  pub_key_cred_params: tuple[int, ...]
  user_verification: Literal["required"]
  exclude_credential_ids: tuple[str, ...]
  expires_at: datetime


def _ensure_passkey_schema(conn: sqlite3.Connection) -> None:
  for statement in PERSON_PASSKEYS_SCHEMA:
    conn.execute(statement)


def _passkey_from_row(row: sqlite3.Row) -> RegisteredPasskey:
  raw_transports = _rows.identity_json_loads(str(row["transports_json"]))
  if not isinstance(raw_transports, list):
    raise ValueError("stored passkey transports_json must be a list")
  checked_transports: list[PasskeyTransport] = []
  for item in raw_transports:
    if item == "ble":
      checked_transports.append("ble")
    elif item == "hybrid":
      checked_transports.append("hybrid")
    elif item == "internal":
      checked_transports.append("internal")
    elif item == "nfc":
      checked_transports.append("nfc")
    elif item == "smart-card":
      checked_transports.append("smart-card")
    elif item == "usb":
      checked_transports.append("usb")
    else:
      raise ValueError("stored passkey transport is outside supported set")
  alg = int(row["alg"])
  if alg == -7:
    checked_alg: PasskeyAlgorithm = -7
  elif alg == -8:
    checked_alg = -8
  elif alg == -257:
    checked_alg = -257
  else:
    raise ValueError("stored passkey alg is outside supported set")
  created_at = _rows.dt_from_text(str(row["created_at"]))
  usable_from = _rows.dt_from_text(str(row["usable_from"]))
  revoked_at = (
    _rows.dt_from_text(str(row["revoked_at"]))
    if row["revoked_at"] is not None
    else None
  )
  if created_at is None or usable_from is None:
    raise ValueError("stored passkey timestamps are missing")
  return RegisteredPasskey(
    credential_id=str(row["credential_id"]),
    risk_user_id=str(row["risk_user_id"]),
    alg=checked_alg,
    sign_count=int(row["sign_count"]),
    transports=tuple(checked_transports),
    aaguid=str(row["aaguid"]),
    label=str(row["label"]),
    created_at=created_at,
    created_under=str(row["created_under"]),
    usable_from=usable_from,
    revoked_at=revoked_at,
  )


def _usable_passkey_rows(
  conn: sqlite3.Connection,
  *,
  risk_user_id: str,
  now_text: str,
) -> list[sqlite3.Row]:
  return conn.execute(
    """
    SELECT * FROM person_passkeys
    WHERE risk_user_id = ? AND revoked_at IS NULL AND usable_from <= ?
    ORDER BY created_at ASC, credential_id ASC
    """,
    (risk_user_id, now_text),
  ).fetchall()


def _verify_and_advance_usable_passkey_in_tx(
  conn: sqlite3.Connection,
  *,
  risk_user_id: str,
  expected_challenge: bytes,
  rp_config: PasskeyRpConfig,
  assertion: PasskeyAssertionInput,
  now_text: str,
) -> VerifiedPasskeyAssertion:
  """Run §3.4 checks 1 to 6 inside an active `BEGIN IMMEDIATE` transaction."""
  key_row = conn.execute(
    """
    SELECT * FROM person_passkeys
    WHERE credential_id = ?
    """,
    (assertion.credential_id,),
  ).fetchone()
  if (
    key_row is None
    or str(key_row["risk_user_id"]) != risk_user_id
    or key_row["revoked_at"] is not None
    or str(key_row["usable_from"]) > now_text
  ):
    raise PasskeyError("passkey_assertion_refused")
  verified = verify_passkey_assertion(
    assertion,
    expected_challenge=expected_challenge,
    rp_config=rp_config,
    public_key_cose=bytes(key_row["public_key_cose"]),
    expected_alg=int(key_row["alg"]),
  )
  stored_count = int(key_row["sign_count"])
  next_count = advance_passkey_sign_count(
    stored_count=stored_count,
    presented_count=verified.sign_count,
  )
  if next_count is not None:
    cursor = conn.execute(
      """
      UPDATE person_passkeys
      SET sign_count = ?
      WHERE credential_id = ?
        AND risk_user_id = ?
        AND revoked_at IS NULL
        AND usable_from <= ?
        AND sign_count = ?
      """,
      (next_count, assertion.credential_id, risk_user_id, now_text, stored_count),
    )
    if cursor.rowcount != 1:
      raise PasskeyError("passkey_assertion_refused")
  return verified


class PasskeyRegistryStore:
  """Keeper-owned registry of person WebAuthn passkeys, ceremonies, and R1 vouch tickets.

  Uses the keeper's deployment-wide SQLite file (`person-connections.sqlite3`) in the
  placed shape, or the gateway's approval database in the unplaced shape. Translates
  post-open SQLite busy/operational failures into `ApprovalLedgerUnavailable`.
  """

  def __init__(
    self,
    path: str | os.PathLike[str],
    *,
    rp_config: PasskeyRpConfig,
    clock: Callable[[], datetime] | None = None,
    connect_fn: Callable[[], ContextManager[sqlite3.Connection]] | None = None,
  ) -> None:
    if type(rp_config) is not PasskeyRpConfig:
      raise TypeError("rp_config must be a PasskeyRpConfig")
    self.path = Path(os.path.abspath(os.fspath(path)))
    self.rp_config = rp_config
    self._clock = clock if clock is not None else lambda: datetime.now(UTC)
    self._connect_override = connect_fn
    self._lock = threading.Lock()
    if self._connect_override is None:
      self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
      os.chmod(self.path.parent, 0o700)
      fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
      try:
        os.fchmod(fd, 0o600)
      finally:
        os.close(fd)
    with self._lock, self._connect() as conn:
      conn.execute("BEGIN IMMEDIATE")
      try:
        _ensure_passkey_schema(conn)
        conn.commit()
      except BaseException:
        conn.rollback()
        raise

  @contextmanager
  def _connect(self) -> Iterator[sqlite3.Connection]:
    if self._connect_override is not None:
      with self._connect_override() as conn:
        yield conn
      return
    conn: sqlite3.Connection | None = None
    try:
      conn = sqlite3.connect(
        self.path,
        timeout=_SQLITE_BUSY_TIMEOUT_SECONDS,
        isolation_level=None,
      )
      conn.row_factory = sqlite3.Row
      conn.execute("PRAGMA foreign_keys = ON")
      conn.execute("PRAGMA journal_mode = WAL")
      yield conn
    except sqlite3.OperationalError as exc:
      raise classify_approval_store_operational_error(exc) from exc
    finally:
      if conn is not None:
        conn.close()

  def _now(self) -> tuple[datetime, str, int]:
    moment = self._clock().astimezone(UTC)
    return (
      moment,
      moment.isoformat(timespec="microseconds"),
      int(moment.timestamp()),
    )

  def ceremony_begin(
    self,
    *,
    risk_user_id: str,
    purpose: PasskeyCeremonyPurpose,
    target_credential_id: str | None = None,
  ) -> PasskeyCeremonyChallenge:
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_assertion_refused")
    if type(purpose) is not str or purpose not in PASSKEY_CEREMONY_PURPOSES:
      raise PasskeyError("passkey_assertion_refused")
    if purpose == "add_vouch":
      if target_credential_id is not None:
        raise PasskeyError("passkey_assertion_refused")
    else:
      if (
        type(target_credential_id) is not str
        or not target_credential_id
        or target_credential_id != target_credential_id.strip()
      ):
        raise PasskeyError("passkey_assertion_refused")
    ceremony_id = secrets.token_hex(16)
    if purpose == "add_vouch":
      challenge = passkey_add_digest(
        rp_id=self.rp_config.rp_id,
        user=user,
        ceremony_id=ceremony_id,
      )
    else:
      assert target_credential_id is not None
      challenge = passkey_revoke_digest(
        rp_id=self.rp_config.rp_id,
        user=user,
        ceremony_id=ceremony_id,
        revoke_credential_id=target_credential_id,
      )
    now_dt, now_text, _ = self._now()
    expires_dt = now_dt + timedelta(seconds=PASSKEY_CEREMONY_TTL_SECONDS)
    expires_text = expires_dt.isoformat(timespec="microseconds")
    with self._lock, self._connect() as conn:
      conn.execute("BEGIN IMMEDIATE")
      try:
        usable_rows = _usable_passkey_rows(conn, risk_user_id=user, now_text=now_text)
        if not usable_rows:
          raise PasskeyError("order_decision_requires_passkey")
        if purpose == "revoke":
          target_row = conn.execute(
            "SELECT revoked_at FROM person_passkeys WHERE credential_id = ? AND risk_user_id = ?",
            (target_credential_id, user),
          ).fetchone()
          if target_row is None or target_row["revoked_at"] is not None:
            raise PasskeyError("passkey_unknown_credential")
        conn.execute(
          """
          INSERT INTO passkey_ceremonies (
            ceremony_id, risk_user_id, purpose, target_credential_id, challenge,
            vouching_credential_id, created_at, expires_at, consumed_at
          ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, NULL)
          """,
          (ceremony_id, user, purpose, target_credential_id, challenge, now_text, expires_text),
        )
        conn.commit()
      except BaseException:
        conn.rollback()
        raise
    return PasskeyCeremonyChallenge(
      ceremony_id=ceremony_id,
      purpose=purpose,
      rp_id=self.rp_config.rp_id,
      challenge_base64url=encode_b64url_unpadded(challenge),
      allow_credential_ids=tuple(str(row["credential_id"]) for row in usable_rows),
      expires_at=expires_dt,
    )

  def vouch_finish(
    self,
    *,
    risk_user_id: str,
    ceremony_id: str,
    assertion: PasskeyAssertionInput | Mapping[str, object],
  ) -> PasskeyVouchTicket:
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_assertion_refused")
    if type(ceremony_id) is not str or len(ceremony_id) != 32:
      raise PasskeyError("passkey_assertion_refused")
    parsed_assertion = PasskeyAssertionInput.parse(assertion)
    now_dt, now_text, _ = self._now()
    ticket_id = secrets.token_hex(16)
    expires_dt = now_dt + timedelta(seconds=PASSKEY_VOUCH_TICKET_TTL_SECONDS)
    expires_text = expires_dt.isoformat(timespec="microseconds")
    expected_digest = passkey_add_digest(
      rp_id=self.rp_config.rp_id,
      user=user,
      ceremony_id=ceremony_id,
    )
    with self._lock, self._connect() as conn:
      conn.execute("BEGIN IMMEDIATE")
      try:
        ceremony = conn.execute(
          """
          SELECT * FROM passkey_ceremonies
          WHERE ceremony_id = ? AND risk_user_id = ? AND purpose = 'add_vouch'
          """,
          (ceremony_id, user),
        ).fetchone()
        if (
          ceremony is None
          or ceremony["consumed_at"] is not None
          or str(ceremony["expires_at"]) <= now_text
          or bytes(ceremony["challenge"]) != expected_digest
        ):
          raise PasskeyError("passkey_assertion_refused")
        spent = conn.execute(
          """
          UPDATE passkey_ceremonies
          SET consumed_at = ?
          WHERE ceremony_id = ? AND consumed_at IS NULL
          """,
          (now_text, ceremony_id),
        ).rowcount
        if spent != 1:
          raise PasskeyError("passkey_assertion_refused")
        verified = _verify_and_advance_usable_passkey_in_tx(
          conn,
          risk_user_id=user,
          expected_challenge=expected_digest,
          rp_config=self.rp_config,
          assertion=parsed_assertion,
          now_text=now_text,
        )
        conn.execute(
          """
          INSERT INTO passkey_vouch_tickets (
            ticket_id, risk_user_id, vouching_credential_id,
            created_at, expires_at, consumed_at, voided_at
          ) VALUES (?, ?, ?, ?, ?, NULL, NULL)
          """,
          (ticket_id, user, verified.credential_id, now_text, expires_text),
        )
        conn.commit()
      except BaseException:
        conn.rollback()
        raise
    return PasskeyVouchTicket(
      ticket_id=ticket_id,
      vouching_credential_id=verified.credential_id,
      expires_at=expires_dt,
    )

  def register_begin(
    self,
    *,
    risk_user_id: str,
    vouch_ticket_id: str | None = None,
    reauth_at: int | None = None,
  ) -> PasskeyRegisterOptions:
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_registration_refused")
    now_dt, now_text, now_epoch = self._now()
    if vouch_ticket_id is not None and reauth_at is not None:
      raise PasskeyError("passkey_registration_refused")
    ceremony_id = secrets.token_hex(16)
    challenge = secrets.token_bytes(32)
    expires_dt = now_dt + timedelta(seconds=PASSKEY_REGISTER_CEREMONY_TTL_SECONDS)
    expires_text = expires_dt.isoformat(timespec="microseconds")
    with self._lock, self._connect() as conn:
      conn.execute("BEGIN IMMEDIATE")
      try:
        vouching_credential_id: str | None = None
        if vouch_ticket_id is not None:
          if type(vouch_ticket_id) is not str or len(vouch_ticket_id) != 32:
            raise PasskeyError("passkey_registration_refused")
          ticket_row = conn.execute(
            """
            SELECT * FROM passkey_vouch_tickets
            WHERE ticket_id = ? AND risk_user_id = ?
            """,
            (vouch_ticket_id, user),
          ).fetchone()
          if (
            ticket_row is None
            or ticket_row["consumed_at"] is not None
            or ticket_row["voided_at"] is not None
            or str(ticket_row["expires_at"]) <= now_text
          ):
            raise PasskeyError("passkey_registration_refused")
          vouching_credential_id = str(ticket_row["vouching_credential_id"])
          key_row = conn.execute(
            """
            SELECT * FROM person_passkeys
            WHERE credential_id = ? AND risk_user_id = ?
              AND revoked_at IS NULL AND usable_from <= ?
            """,
            (vouching_credential_id, user, now_text),
          ).fetchone()
          if key_row is None:
            raise PasskeyError("passkey_registration_refused")
          spent = conn.execute(
            """
            UPDATE passkey_vouch_tickets
            SET consumed_at = ?
            WHERE ticket_id = ? AND consumed_at IS NULL AND voided_at IS NULL
            """,
            (now_text, vouch_ticket_id),
          ).rowcount
          if spent != 1:
            raise PasskeyError("passkey_registration_refused")
          mode: PasskeyRegistrationMode = "R1"
          purpose = "register_r1"
        else:
          if not reauth_is_fresh(reauth_at, now_epoch_seconds=now_epoch):
            raise PasskeyError("passkey_step_up_required")
          mode = "R2"
          purpose = "register_r2"
        exclude_rows = conn.execute(
          """
          SELECT credential_id FROM person_passkeys
          WHERE risk_user_id = ? AND revoked_at IS NULL
          ORDER BY created_at ASC, credential_id ASC
          """,
          (user,),
        ).fetchall()
        conn.execute(
          """
          INSERT INTO passkey_ceremonies (
            ceremony_id, risk_user_id, purpose, target_credential_id, challenge,
            vouching_credential_id, created_at, expires_at, consumed_at
          ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, NULL)
          """,
          (ceremony_id, user, purpose, challenge, vouching_credential_id, now_text, expires_text),
        )
        conn.commit()
      except BaseException:
        conn.rollback()
        raise
    return PasskeyRegisterOptions(
      ceremony_id=ceremony_id,
      mode=mode,
      rp_id=self.rp_config.rp_id,
      user_handle_base64url=encode_b64url_unpadded(self.rp_config.opaque_user_handle(user)),
      challenge_base64url=encode_b64url_unpadded(challenge),
      pub_key_cred_params=(-7, -8, -257),
      user_verification="required",
      exclude_credential_ids=tuple(str(row["credential_id"]) for row in exclude_rows),
      expires_at=expires_dt,
    )

  def register_finish(
    self,
    *,
    risk_user_id: str,
    registration: PasskeyRegistrationInput | Mapping[str, object],
    reauth_at: int | None = None,
    require_r2_reauth: bool = False,
  ) -> RegisteredPasskey:
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_registration_refused")
    parsed = PasskeyRegistrationInput.parse(registration)
    now_dt, now_text, now_epoch = self._now()
    with self._lock, self._connect() as conn:
      conn.execute("BEGIN IMMEDIATE")
      try:
        ceremony = conn.execute(
          """
          SELECT * FROM passkey_ceremonies
          WHERE ceremony_id = ? AND risk_user_id = ?
            AND purpose IN ('register_r1', 'register_r2')
          """,
          (parsed.ceremony_id, user),
        ).fetchone()
        if (
          ceremony is None
          or ceremony["consumed_at"] is not None
          or str(ceremony["expires_at"]) <= now_text
        ):
          raise PasskeyError("passkey_registration_refused")
        spent = conn.execute(
          """
          UPDATE passkey_ceremonies
          SET consumed_at = ?
          WHERE ceremony_id = ? AND consumed_at IS NULL
          """,
          (now_text, parsed.ceremony_id),
        ).rowcount
        if spent != 1:
          raise PasskeyError("passkey_registration_refused")
        purpose = str(ceremony["purpose"])
        if purpose == "register_r1":
          vouching_id = ceremony["vouching_credential_id"]
          if type(vouching_id) is not str or not vouching_id:
            raise PasskeyError("passkey_registration_refused")
          voucher = conn.execute(
            """
            SELECT 1 FROM person_passkeys
            WHERE credential_id = ? AND risk_user_id = ?
              AND revoked_at IS NULL AND usable_from <= ?
            """,
            (vouching_id, user, now_text),
          ).fetchone()
          if voucher is None:
            raise PasskeyError("passkey_registration_refused")
          created_under = vouching_id
          usable_from_dt = now_dt
        else:
          if require_r2_reauth and not reauth_is_fresh(reauth_at, now_epoch_seconds=now_epoch):
            raise PasskeyError("passkey_step_up_required")
          created_under = "step_up"
          usable_from_dt = now_dt + timedelta(seconds=PASSKEY_R2_HOLD_SECONDS)

        verified = verify_passkey_registration(
          parsed,
          expected_challenge=bytes(ceremony["challenge"]),
          rp_config=self.rp_config,
        )
        # Never overwrite or reactivate any credential_id, revoked rows included (§3.3a & §9).
        existing = conn.execute(
          "SELECT 1 FROM person_passkeys WHERE credential_id = ?",
          (verified.credential_id,),
        ).fetchone()
        if existing is not None:
          raise PasskeyError("passkey_registration_refused")
        usable_from_text = usable_from_dt.isoformat(timespec="microseconds")
        conn.execute(
          """
          INSERT INTO person_passkeys (
            credential_id, risk_user_id, public_key_cose, alg, sign_count,
            transports_json, aaguid, label, created_at, created_under,
            usable_from, revoked_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
          """,
          (
            verified.credential_id,
            user,
            verified.public_key_cose,
            verified.alg,
            verified.sign_count,
            _rows.identity_json_dumps(list(verified.transports)),
            verified.aaguid,
            verified.label,
            now_text,
            created_under,
            usable_from_text,
          ),
        )
        stored_row = conn.execute(
          "SELECT * FROM person_passkeys WHERE credential_id = ?",
          (verified.credential_id,),
        ).fetchone()
        conn.commit()
      except BaseException:
        conn.rollback()
        raise
    assert stored_row is not None
    return _passkey_from_row(stored_row)

  def list_passkeys(self, *, risk_user_id: str) -> tuple[RegisteredPasskey, ...]:
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_assertion_refused")
    with self._lock, self._connect() as conn:
      rows = conn.execute(
        """
        SELECT * FROM person_passkeys
        WHERE risk_user_id = ?
        ORDER BY created_at ASC, credential_id ASC
        """,
        (user,),
      ).fetchall()
    return tuple(_passkey_from_row(row) for row in rows)

  def usable_credential_ids(self, *, risk_user_id: str) -> tuple[str, ...]:
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_assertion_refused")
    _, now_text, _ = self._now()
    with self._lock, self._connect() as conn:
      rows = _usable_passkey_rows(conn, risk_user_id=user, now_text=now_text)
    return tuple(str(row["credential_id"]) for row in rows)

  def revoke_pending(self, *, risk_user_id: str, credential_id: str) -> RegisteredPasskey:
    """Revoke a passkey still in its R2 hold; refuses if already usable (§3.3)."""
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_assertion_refused")
    if type(credential_id) is not str or not credential_id:
      raise PasskeyError("passkey_unknown_credential")
    _, now_text, _ = self._now()
    with self._lock, self._connect() as conn:
      conn.execute("BEGIN IMMEDIATE")
      try:
        row = conn.execute(
          "SELECT * FROM person_passkeys WHERE credential_id = ? AND risk_user_id = ?",
          (credential_id, user),
        ).fetchone()
        if row is None:
          raise PasskeyError("passkey_unknown_credential")
        if row["revoked_at"] is not None:
          conn.commit()
          return _passkey_from_row(row)
        if str(row["usable_from"]) <= now_text:
          raise PasskeyError("passkey_step_up_required")
        conn.execute(
          "UPDATE person_passkeys SET revoked_at = ? WHERE credential_id = ?",
          (now_text, credential_id),
        )
        conn.execute(
          """
          UPDATE passkey_vouch_tickets
          SET voided_at = ?
          WHERE vouching_credential_id = ? AND consumed_at IS NULL AND voided_at IS NULL
          """,
          (now_text, credential_id),
        )
        updated = conn.execute(
          "SELECT * FROM person_passkeys WHERE credential_id = ?",
          (credential_id,),
        ).fetchone()
        conn.commit()
      except BaseException:
        conn.rollback()
        raise
    assert updated is not None
    return _passkey_from_row(updated)

  def revoke_usable(
    self,
    *,
    risk_user_id: str,
    credential_id: str,
    ceremony_id: str | None = None,
    assertion: PasskeyAssertionInput | Mapping[str, object] | None = None,
    reauth_at: int | None = None,
  ) -> RegisteredPasskey:
    """Revoke a key in one `BEGIN IMMEDIATE` tx under a usable key's assertion or R2 reauth."""
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_assertion_refused")
    if type(credential_id) is not str or not credential_id:
      raise PasskeyError("passkey_unknown_credential")
    _, now_text, now_epoch = self._now()
    has_assertion = ceremony_id is not None or assertion is not None
    if has_assertion and reauth_at is not None:
      raise PasskeyError("passkey_assertion_refused")
    parsed_assertion: PasskeyAssertionInput | None = None
    expected_digest: bytes | None = None
    if has_assertion:
      if (
        type(ceremony_id) is not str
        or len(ceremony_id) != 32
        or assertion is None
      ):
        raise PasskeyError("passkey_assertion_refused")
      parsed_assertion = PasskeyAssertionInput.parse(assertion)
      expected_digest = passkey_revoke_digest(
        rp_id=self.rp_config.rp_id,
        user=user,
        ceremony_id=ceremony_id,
        revoke_credential_id=credential_id,
      )
    elif not reauth_is_fresh(reauth_at, now_epoch_seconds=now_epoch):
      raise PasskeyError("passkey_step_up_required")

    with self._lock, self._connect() as conn:
      conn.execute("BEGIN IMMEDIATE")
      try:
        target = conn.execute(
          "SELECT * FROM person_passkeys WHERE credential_id = ? AND risk_user_id = ?",
          (credential_id, user),
        ).fetchone()
        if target is None:
          raise PasskeyError("passkey_unknown_credential")
        if parsed_assertion is not None:
          assert ceremony_id is not None and expected_digest is not None
          ceremony = conn.execute(
            """
            SELECT * FROM passkey_ceremonies
            WHERE ceremony_id = ? AND risk_user_id = ?
              AND purpose = 'revoke' AND target_credential_id = ?
            """,
            (ceremony_id, user, credential_id),
          ).fetchone()
          if (
            ceremony is None
            or ceremony["consumed_at"] is not None
            or str(ceremony["expires_at"]) <= now_text
            or bytes(ceremony["challenge"]) != expected_digest
          ):
            raise PasskeyError("passkey_assertion_refused")
          spent = conn.execute(
            """
            UPDATE passkey_ceremonies
            SET consumed_at = ?
            WHERE ceremony_id = ? AND consumed_at IS NULL
            """,
            (now_text, ceremony_id),
          ).rowcount
          if spent != 1:
            raise PasskeyError("passkey_assertion_refused")
          _verify_and_advance_usable_passkey_in_tx(
            conn,
            risk_user_id=user,
            expected_challenge=expected_digest,
            rp_config=self.rp_config,
            assertion=parsed_assertion,
            now_text=now_text,
          )
        if target["revoked_at"] is None:
          conn.execute(
            "UPDATE person_passkeys SET revoked_at = ? WHERE credential_id = ?",
            (now_text, credential_id),
          )
        conn.execute(
          """
          UPDATE passkey_vouch_tickets
          SET voided_at = ?
          WHERE vouching_credential_id = ? AND consumed_at IS NULL AND voided_at IS NULL
          """,
          (now_text, credential_id),
        )
        updated = conn.execute(
          "SELECT * FROM person_passkeys WHERE credential_id = ?",
          (credential_id,),
        ).fetchone()
        conn.commit()
      except BaseException:
        conn.rollback()
        raise
    assert updated is not None
    return _passkey_from_row(updated)

  def verify_and_consume_order_assertion(
    self,
    *,
    risk_user_id: str,
    handle_kind: object,
    handle_id: str,
    record: TradeRecord,
    assertion: PasskeyAssertionInput | Mapping[str, object],
    now: datetime | None = None,
  ) -> VerifiedPasskeyAssertion:
    """Verify an order assertion over the keeper's own computed digest & CAS sign_count (§3.4)."""
    checked_kind = _parse_decision_handle_kind(handle_kind)
    user = _require_numeric_risk_user(risk_user_id, error_code="passkey_assertion_refused")
    if not isinstance(record, TradeRecord) or type(handle_id) is not str or not handle_id:
      raise PasskeyError("passkey_assertion_refused")
    parsed_assertion = PasskeyAssertionInput.parse(assertion)
    try:
      expected_digest = order_decision_digest(
        rp_id=self.rp_config.rp_id,
        user=user,
        handle_kind=checked_kind,
        handle_id=handle_id,
        record=record,
      )
    except ValueError:
      raise PasskeyError("passkey_assertion_refused") from None
    moment = (now if now is not None else self._clock()).astimezone(UTC)
    now_text = moment.isoformat(timespec="microseconds")
    with self._lock, self._connect() as conn:
      conn.execute("BEGIN IMMEDIATE")
      try:
        verified = _verify_and_advance_usable_passkey_in_tx(
          conn,
          risk_user_id=user,
          expected_challenge=expected_digest,
          rp_config=self.rp_config,
          assertion=parsed_assertion,
          now_text=now_text,
        )
        conn.commit()
        return verified
      except BaseException:
        conn.rollback()
        raise


def _root_turn_snapshot_digest(snapshot: Mapping[str, Any]) -> str:
  return "sha256:" + hashlib.sha256(
    _rows.identity_json_dumps(dict(snapshot)).encode("utf-8")
  ).hexdigest()


class PreparedReconciliationConflict(StrEnum):
  MISSING_APPROVAL = "missing_approval"
  UNKNOWN_APPROVAL_STATE = "unknown_approval_state"
  LINEAGE_CONFLICT = "lineage_conflict"
  CAS_CONFLICT = "cas_conflict"


@dataclass(frozen=True)
class PreparedReconciliationCursor:
  caller_kind: str
  user_scope: str
  idempotency_locator: str

  @property
  def log_token(self) -> str:
    identity = "\0".join(
      (self.caller_kind, self.user_scope, self.idempotency_locator)
    ).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()[:16]


@dataclass(frozen=True)
class PreparedReconciliationResult:
  scanned: int = 0
  authorized: int = 0
  denied: int = 0
  expired: int = 0
  missing_approval: int = 0
  unknown_approval_state: int = 0
  lineage_conflict: int = 0
  cas_conflict: int = 0
  cursor: PreparedReconciliationCursor | None = None
  wrapped: bool = False

  @property
  def conflict_count(self) -> int:
    return (
      self.missing_approval
      + self.unknown_approval_state
      + self.lineage_conflict
      + self.cas_conflict
    )


@dataclass(frozen=True)
class TargetedPreparedReconciliationResult:
  record: _prepared_bm.PreparedBusinessModelChange | None
  transitioned: bool = False
  conflict: PreparedReconciliationConflict | None = None


@dataclass(frozen=True)
class ApprovalMaintenanceResult:
  prepared: PreparedReconciliationResult


def resolve_approval_db_path(
  *,
  env_get: Any = os.getenv,
) -> Path:
  user_data_dir = str(
    env_get(USER_DATA_DIR_ENV, "") or ""
  ).strip()
  if not user_data_dir:
    raise RuntimeError(
      "approval database requires USER_DATA_DIR"
    )
  user_data_path = Path(user_data_dir).expanduser()
  if not user_data_path.is_absolute():
    raise ValueError(
      f"{USER_DATA_DIR_ENV} must be an absolute path"
    )
  canonical_path = (
    user_data_path / "gateway" / "approvals.sqlite3"
  ).resolve(strict=False)

  configured = str(env_get(APPROVAL_DB_PATH_ENV, "") or "").strip()
  if configured:
    path = Path(configured).expanduser()
    if not path.is_absolute():
      raise ValueError(f"{APPROVAL_DB_PATH_ENV} must be an absolute path")
    configured_path = path.resolve(strict=False)
    if configured_path != canonical_path:
      raise ValueError(
        f"{APPROVAL_DB_PATH_ENV} must equal "
        f"{USER_DATA_DIR_ENV}/gateway/approvals.sqlite3"
      )
  return canonical_path


OPEN_APPROVAL_STATES: tuple[str, ...] = ("created", "pending_user")


def read_open_approval_owners(path: str | os.PathLike[str]) -> tuple[str, ...]:
  """The owner (`user_id`, the tenant storage id) of each ask a ledger holds that nobody has decided: state `created` or `pending_user`.

  For a process that does not own the ledger (the first router deploy's census of
  what the host leaves behind). It opens the file read-only: it never creates it,
  repairs a mode, runs `_init_schema` or writes. Raises `ApprovalLedgerUnavailable`
  for a file that is missing, is not a regular file or cannot be read, and for one
  whose `approval_requests` table is not this store's or holds a state this
  revision does not define, so no unreadable or unrecognized ledger reads as zero.
  """
  ledger = Path(os.path.abspath(os.fspath(path)))
  try:
    mode = ledger.stat().st_mode
  except OSError as exc:
    raise ApprovalLedgerUnavailable(f"approval ledger cannot be examined: {ledger}: {exc}") from exc
  if not stat.S_ISREG(mode):
    raise ApprovalLedgerUnavailable(f"approval ledger is not a regular file: {ledger}")
  try:
    conn = sqlite3.connect(f"{ledger.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
      columns = {row[1] for row in conn.execute("PRAGMA table_info(approval_requests)")}
      if "state" not in columns:
        raise ApprovalLedgerUnavailable(f"approval ledger {ledger} has no approval_requests.state")
      stored = {row[0] for row in conn.execute("SELECT DISTINCT state FROM approval_requests")}
      unknown = stored - set(get_args(ApprovalState))
      if unknown:
        raise ApprovalLedgerUnavailable(
          f"approval ledger {ledger} holds states this revision does not define: {sorted(map(str, unknown))}"
        )
      marks = ", ".join("?" for _ in OPEN_APPROVAL_STATES)
      return tuple(str(row[0]) for row in conn.execute(
        f"SELECT user_id FROM approval_requests WHERE state IN ({marks}) ORDER BY approval_id", OPEN_APPROVAL_STATES,
      ))
    finally:
      conn.close()
  except sqlite3.Error as exc:
    raise ApprovalLedgerUnavailable(f"approval ledger cannot be read: {ledger}: {exc}") from exc


_dt_to_text = _rows.dt_to_text
_dt_from_text = _rows.dt_from_text
_json_dumps = _rows.json_dumps
_json_loads = _rows.json_loads

# What makes a redelivered ask the same ask as the row stored under its
# approval id: whose it is, which run and session and call asked it, and the
# operands and constraint it was asked with.
_DELIVERED_ASK_IDENTITY_FIELDS: tuple[str, ...] = (
  "user_id",
  "request_id",
  "run_id",
  "session_id",
  "tool_call_id",
  "tool_name",
  "args_hash",
  "approval_constraint",
  "required_owner_user_id",
  "approval_reuse_mode",
  "approval_reuse_key",
)


class ApprovalRequestStore(Protocol):
  @property
  def audit_emitter(self) -> ApprovalStoreAuditEmitter | None: ...
  async def create(self, request: ApprovalRequest) -> ApprovalRequest: ...
  async def admit_ask(
    self,
    request: ApprovalRequest,
    *,
    target_state: Literal["pending_user", "auto_approved", "auto_denied"],
    nonce: str | None = None,
    expires_at: datetime | None = None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str | None = None,
    binding: Mapping[str, Any] | None = None,
    root_turn: Mapping[str, Any] | None = None,
    producer: str | None = None,
    prepared_business_model_change: _prepared_bm.PreparedBusinessModelChange | None = None,
    raw_patch_payload: bytes | None = None,
  ) -> AdmitAskOutcome: ...
  async def resume_parked_ask(
    self,
    approval_id: str,
    *,
    expected_state_version: int,
    binding: Mapping[str, Any] | None = None,
  ) -> ResumeParkedAskOutcome: ...
  async def cancel_undecided(
    self,
    approval_id: str,
    *,
    cancellation_id: str,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str,
    requested_by: str | None = None,
    autonomous_delivery: Mapping[str, Any] | None = None,
  ) -> CancellationOutcome: ...
  async def quarantine_ask(
    self,
    approval_id: str,
    *,
    cancellation_id: str,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str,
    requested_by: str | None = None,
    autonomous_delivery: Mapping[str, Any] | None = None,
  ) -> CancellationOutcome: ...
  async def mark_cancellation_effects_done(self, cancellation_id: str) -> bool: ...
  async def record_vote_typed(
    self,
    approval_id: str,
    vote: ApprovalVote,
    *,
    autonomous_delivery: Mapping[str, Any] | None = None,
    passkey_assertion: Mapping[str, Any] | None = None,
  ) -> VoteOutcome: ...
  async def create_or_get_by_approval_id(
    self,
    request: ApprovalRequest,
  ) -> tuple[ApprovalRequest, bool]: ...
  async def locate_request(
    self,
    *,
    approval_id: str,
    tenant_storage_id: str,
  ) -> ApprovalRequestLocator | None: ...
  async def _locate_request_for_decision(
    self,
    *,
    tenant_storage_id: str,
    approval_id: str | None = None,
    tool_call_id: str | None = None,
    nonce: str | None = None,
  ) -> tuple[ApprovalRequest, ApprovalRequestLocator, str | None] | None: ...
  async def record_executable_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
    tool_name: str,
    prepared_call: CanonicalPreparedToolCall,
    dispatch_context: Mapping[str, object],
    credential_generation_ref: str | None,
  ) -> None: ...
  async def park_executable_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
    tool_name: str,
    prepared_call: CanonicalPreparedToolCall,
    dispatch_context: Mapping[str, object],
    credential_generation_ref: str | None,
    policy_generation_ref: str | None = None,
    supersedes_approval_id: str | None = None,
  ) -> str: ...
  async def _read_executable_binding_for_executor(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
  ) -> tuple[ExecutableApprovalBinding, ApprovalRequest]: ...
  async def _read_completed_executable_result_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
  ) -> ToolResult | None: ...
  async def _claim_executable_binding_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
    decision_state_version: int,
    claim_token: str,
  ) -> ToolResult | None: ...
  async def _complete_executable_binding_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
    decision_state_version: int,
    claim_token: str,
    tool_result: ToolResult,
  ) -> None: ...
  async def get(
    self, approval_id: str, *,
    owner_user_id: str | tuple[str, ...] | list[str] | set[str] | None = None,
  ) -> ApprovalRequest | None: ...
  async def get_for_run(
    self, approval_id: str, *, owner_user_id: str, request_id: str,
  ) -> ApprovalRequest | None: ...
  async def update_request(self, request: ApprovalRequest) -> ApprovalRequest: ...
  async def transition_state(
    self,
    approval_id: str,
    state: ApprovalState,
    *,
    expected_state_version: int | None = None,
    expires_at: datetime | None = None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision: str | None = None,
    decision_reason: str | None = None,
  ) -> ApprovalRequest: ...
  async def terminalize_pending_for_cancellation(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str,
    autonomous_delivery: Mapping[str, Any] | None = None,
  ) -> tuple[ApprovalRequest, bool, bool]: ...
  def reconcile_cancelled_parked_approval_sync(
    self, approval_id: str, *, expected_tool_call_id: str | None = None,
    expected_user_id: str, expected_request_id: str, expected_run_id: str,
    expected_session_id: str, expected_channel: str | None, run_cancelled: bool,
  ) -> ApprovalRequest | None: ...
  async def abort_unpublished_approval(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str,
    expected_session_id: str,
    expected_channel: str | None,
    decision_reason: str,
  ) -> tuple[ApprovalRequest, bool, bool]: ...
  async def record_vote(self, approval_id: str, vote: ApprovalVote) -> ApprovalRequest: ...
  async def record_continuation_refusal(
    self, *, approval_id: str, reason_code: str, message: str,
    resolvable_by_retry: bool,
  ) -> None: ...
  async def clear_continuation_refusal(self, approval_id: str) -> None: ...
  async def create_persistent_grant(self, grant: PersistentGrant) -> PersistentGrant: ...
  async def find_persistent_grant(
    self,
    *,
    user_id: str,
    tool_name: str,
    scope_hint: str,
    now: datetime | None = None,
    approval_constraint: str = "standard",
    approval_reuse_mode: ApprovalReuseMode = "legacy",
    approval_reuse_key: str | None = None,
  ) -> PersistentGrant | None: ...
  async def revoke_persistent_grant(self, grant_id: str, *, revoked_at: datetime | None = None) -> None: ...
  async def revoke_persistent_grants_for_approval(
    self,
    approval_id: str,
    *,
    revoked_at: datetime | None = None,
  ) -> int: ...
  async def fence_persistent_grants_for_cancellation(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
  ) -> tuple[ApprovalRequest, bool]: ...
  async def create_delegation_grant(self, grant: DelegationGrant) -> DelegationGrant: ...
  async def get_delegation_grant(self, delegation_id: str) -> DelegationGrant | None: ...
  async def claim_delegation_grant(
    self,
    *,
    delegation_id: str,
    bound_relay_request_id: str,
    bound_excel_session_id: str,
    now: datetime | None = None,
  ) -> DelegationGrant | None: ...
  async def revoke_delegation_grant(self, delegation_id: str, *, revoked_at: datetime | None = None) -> None: ...
  async def reconcile_prepared_business_model_change(
    self,
    *,
    caller_kind: str,
    user_scope: str,
    idempotency_locator: str,
  ) -> TargetedPreparedReconciliationResult: ...
  async def create_raw_patch_authorization(
    self, request: ApprovalRequest, *, prepared_payload: bytes,
  ) -> ApprovalRequest: ...
  async def create_or_get_with_prepared_business_model_change(
    self, request: ApprovalRequest, record: _prepared_bm.PreparedBusinessModelChange,
  ) -> tuple[ApprovalRequest, _prepared_bm.PreparedBusinessModelChange, bool]: ...
  async def record_vote_with_autonomous_delivery(
    self, approval_id: str, vote: ApprovalVote, *, delivery: Mapping[str, Any],
  ) -> ApprovalRequest: ...
  async def list_parked_requests(self, tenant_storage_id: str) -> list[ApprovalRequest]: ...
  async def list_pending_requests_for_run(
    self, *, user_id: str, request_id: str, run_id: str, session_id: str,
  ) -> list[ApprovalRequest]: ...
  async def list_unacknowledged_approved_requests_for_run(
    self, *, user_id: str, request_id: str, run_id: str, session_id: str,
  ) -> list[ApprovalRequest]: ...
  async def list_job_approvals(
    self, *, tenant_storage_id: str, job_ids: frozenset[str],
  ) -> list[tuple[ApprovalRequest, ApprovalRequestLocator]]: ...
  async def list_pending_session_approvals(
    self, *, tenant_storage_id: str, session_ids: frozenset[str],
  ) -> list[tuple[ApprovalRequest, str]]: ...
  async def record_policy_generation(
    self, *, policy_id: str, policy_version: str, policy_bundle_hash: str,
    make_current: bool = True,
  ) -> PolicyGeneration: ...
  async def record_root_turn(
    self, *, job_id: str, turn_id: str, tenant_storage_id: str,
    capability_bind: Mapping[str, object], credential_generation_ref: str | None,
    effective_grant: Mapping[str, object], research_binding: Mapping[str, object] | None,
    selection_snapshot: Mapping[str, object], approval_route_kind: str,
    selection_provenance: Mapping[str, object] | None = None,
    policy_generation_ref: str, created_at: datetime | None = None,
  ) -> None: ...
  async def _read_root_turn_for_executor(
    self, *, job_id: str, turn_id: str, tenant_storage_id: str,
  ) -> RootTurnRecord | None: ...
  async def _locate_root_turn_for_approval(
    self, *, approval_id: str, tenant_storage_id: str,
  ) -> tuple[str, str, str, str] | None: ...
  async def link_root_turn_executable_binding(
    self, *, approval_id: str, job_id: str, turn_id: str, tool_call_id: str, nonce: str,
    tenant_storage_id: str,
  ) -> None: ...
  async def reissue_parked_approval(
    self, *, approval_id: str, job_id: str, tool_call_id: str, nonce: str,
    turn_id: str, tenant_storage_id: str, generation: PolicyGeneration,
  ) -> tuple[ApprovalRequest, str, str, bool]: ...
  async def get_prepared_business_model_change(
    self, *, caller_kind: str, user_scope: str, idempotency_locator: str,
  ) -> _prepared_bm.PreparedBusinessModelChange | None: ...
  async def transition_prepared_business_model_change(
    self, *, caller_kind: str, user_scope: str, idempotency_locator: str,
    expected: _prepared_bm.PreparedBusinessModelLifecycle,
    target: _prepared_bm.PreparedBusinessModelLifecycle,
    approval_id: str | None = None, approval_chain_id: str | None = None,
    execution_receipt: bytes | None = None, restoration_digest: str | None = None,
    checkpoint_id: str | None = None, consumed_at: str | None = None,
  ) -> _prepared_bm.PreparedBusinessModelChange: ...
  async def enqueue_pending_approval_notification(
    self, request: ApprovalRequest,
  ) -> dict[str, Any] | None: ...
  async def get_autonomous_approval_delivery(
    self, approval_id: str, *, tool_call_id: str, nonce: str,
  ) -> dict[str, Any] | None: ...
  async def ensure_autonomous_approval_delivery_audited(
    self, approval_id: str, *, tool_call_id: str, nonce: str,
  ) -> dict[str, Any]: ...
  async def acknowledge_autonomous_approval_delivery(
    self, approval_id: str, *, task_id: str, control_run_id: str, session_id: str,
    channel_id: str, tool_call_id: str, nonce: str, approved: bool, decided_at_ns: int,
  ) -> dict[str, Any]: ...
  async def record_autonomous_approval_delivery_failure(
    self, approval_id: str, *, tool_call_id: str, nonce: str, error: str,
  ) -> dict[str, Any]: ...
  async def quarantine_autonomous_approval_delivery(
    self, approval_id: str, *, tool_call_id: str, nonce: str, error: str,
  ) -> dict[str, Any]: ...
  async def list_pending_autonomous_approval_deliveries(
    self, *, after_sequence: int = 0, through_sequence: int | None = None,
  ) -> list[dict[str, Any]]: ...
  async def autonomous_approval_delivery_recovery_window(self) -> dict[str, int]: ...
  def autonomous_approval_delivery_append_transaction(
    self, approval_id: str, *, tool_call_id: str, nonce: str, approved: bool,
  ) -> ContextManager[None]: ...
  def autonomous_approval_delivery_duplicate_transaction(
    self, approval_id: str, *, tool_call_id: str, nonce: str, approved: bool,
  ) -> ContextManager[None]: ...
  async def retry_failed_approval_notifications(self, approval_id: str) -> dict[str, Any]: ...
  async def resend_unknown_approval_notification(
    self, approval_id: str, channel: str, destination: str, *, attempt_id: str | None = None, accept_duplicate: bool,
  ) -> dict[str, Any]: ...
  async def resolve_raw_patch_authorization_reference(
    self, reference: str, *, owner_user_id: str,
  ) -> ApprovalRequest | None: ...
  async def get_raw_patch_prepared_authorization(
    self, *, approval_id: str,
  ) -> _raw_patch_auth.RawPatchPreparedAuthorization | None: ...
  async def consume_raw_patch_authorization(
    self, *, approval_id: str, approval_chain_id: str, authorization_mode: str,
    grant_reference: str | None, cache_reference: str | None, user_id: str,
    tool_name: str, args_hash: str, change_set_id: str, change_hash: str,
    base_vector_hash: str, reviewed_change_binding_digest: str,
    execution_semantics_digest: str, prepared_payload_digest: str,
    claim_token: str, receipt: bytes,
  ) -> tuple[_raw_patch_auth.RawPatchAuthorizationConsumption, bool]: ...
  async def claim_raw_patch_authorization(
    self, *, approval_id: str, approval_chain_id: str, authorization_mode: str,
    grant_reference: str | None, cache_reference: str | None, user_id: str,
    tool_name: str, args_hash: str, change_set_id: str, change_hash: str,
    base_vector_hash: str, reviewed_change_binding_digest: str,
    execution_semantics_digest: str, prepared_payload_digest: str,
  ) -> _raw_patch_auth.RawPatchAuthorizationClaim: ...
  async def release_raw_patch_authorization_claim(
    self, *, approval_id: str, approval_chain_id: str, authorization_mode: str,
    grant_reference: str | None, cache_reference: str | None, user_id: str,
    tool_name: str, args_hash: str, change_set_id: str, change_hash: str,
    base_vector_hash: str, reviewed_change_binding_digest: str,
    execution_semantics_digest: str, prepared_payload_digest: str, claim_token: str,
  ) -> None: ...
  async def heartbeat_raw_patch_authorization_claim(
    self, *, approval_id: str, claim_token: str, lease_seconds: float = 120.0,
  ) -> _raw_patch_auth.RawPatchAuthorizationClaim: ...
  async def get_raw_patch_authorization_consumption(
    self, *, approval_id: str,
  ) -> _raw_patch_auth.RawPatchAuthorizationConsumption | None: ...
  async def get_approval_policy(self, *, tenant_storage_id: str) -> ApprovalPolicySetting: ...
  async def set_approval_policy(
    self, *, tenant_storage_id: str, approval_policy: ApprovalPolicyMode,
    decider_id: str, caller_kind: str, channel: str | None,
    decider_connection_id: str | None = None,
  ) -> ApprovalPolicySetting: ...
  async def connection_code_mint(
    self, *, tenant_storage_id: str, channel: ConnectionChannel, level: ConnectionLevel,
    created_by_session: str, presence_grant: str | None = None,
  ) -> MintedConnectionCode: ...
  async def connection_list(self, *, tenant_storage_id: str) -> ConnectionList: ...
  async def connection_set_level(
    self, *, tenant_storage_id: str, connection_id: str, level: ConnectionLevel,
    presence_grant: str | None = None,
  ) -> PersonConnection: ...
  async def connection_revoke(
    self, *, tenant_storage_id: str, connection_id: str, presence_grant: str | None = None,
  ) -> PersonConnection: ...
  async def connection_redeem(
    self, *, code: str, channel: ConnectionChannel, subject: str, subject_display: str,
  ) -> PersonConnection: ...
  async def connection_redeem_for_person(
    self, *, tenant_storage_id: str, code: str, channel: ConnectionChannel, subject: str,
    subject_display: str,
  ) -> PersonConnection: ...
  async def connection_verify(
    self, *, tenant_storage_id: str, channel: ConnectionChannel, subject: str,
  ) -> PersonConnection | None: ...
  async def passkey_list(self, *, tenant_storage_id: str) -> dict[str, Any]: ...
  async def passkey_register_begin(
    self,
    *,
    tenant_storage_id: str,
    vouch_ticket_id: str | None = None,
    reauth_at: int | None = None,
    presence_grant: str | None = None,
  ) -> dict[str, Any]: ...
  async def passkey_register_finish(
    self,
    *,
    tenant_storage_id: str,
    registration: dict[str, Any],
    reauth_at: int | None = None,
    presence_grant: str | None = None,
  ) -> dict[str, Any]: ...
  async def passkey_ceremony_begin(
    self,
    *,
    tenant_storage_id: str,
    purpose: Literal["add_vouch", "revoke"],
    target_credential_id: str | None = None,
    presence_grant: str | None = None,
  ) -> dict[str, Any]: ...
  async def passkey_vouch_finish(
    self,
    *,
    tenant_storage_id: str,
    ceremony_id: str,
    assertion: dict[str, Any],
    presence_grant: str | None = None,
  ) -> dict[str, Any]: ...
  async def passkey_revoke(
    self,
    *,
    tenant_storage_id: str,
    credential_id: str,
    ceremony_id: str | None = None,
    assertion: dict[str, Any] | None = None,
    reauth_at: int | None = None,
    presence_grant: str | None = None,
  ) -> dict[str, Any]: ...
  async def record_trade_decision(
    self, *, tenant_storage_id: str, user_id: str, decider_id: str, channel: str | None,
    confirmation_id: str, record: TradeRecord, decider_signed_in: bool,
    decider_sign_in_method: str | None = None,
    decider_signed_in_at: str | None = None,
    decider_surface: str | None = None,
  ) -> str: ...
  async def witness_instance(self) -> WitnessInstance | None:
    """What this store's keeper was started as for a development witness, or None.

    Its kind (`practice` for the router's `--risk-practice-broker`, `paper` for its
    `--risk-paper-broker`) and, for a paper instance, the one masked account it was started
    for. Read-only: only the placed keeper's own start argument answers one
    (`RuntimeApprovalService(witness_instance=...)`); every other store answers None. A
    placed store whose keeper cannot be read raises, as its writes do.
    """
    ...


# One request with its binding and the root turn that links it, by the
# request's own call: the safe locator's columns and the binding's checked
# identity. A caller appends its WHERE over `request`.
_REQUEST_LOCATOR_SELECT = """
  SELECT request.*, binding.approval_id AS binding_approval_id,
    binding.job_id, binding.tool_call_id AS binding_tool_call_id,
    binding.tenant_storage_id AS binding_tenant_storage_id,
    binding.tool_name AS binding_tool_name, binding.request_args_hash,
    root.job_id AS root_job_id, root.turn_id,
    cont_refusal.reason_code AS refusal_reason_code,
    cont_refusal.message AS refusal_message,
    cont_refusal.resolvable_by_retry AS refusal_resolvable_by_retry,
    COALESCE(binding.nonce, json_extract(ref.value, '$.nonce')) AS original_nonce
  FROM approval_requests AS request
  LEFT JOIN approval_executable_bindings AS binding
    ON binding.approval_id = request.approval_id
  LEFT JOIN approval_continuation_refusals AS cont_refusal
    ON cont_refusal.approval_id = request.approval_id
  LEFT JOIN approval_root_turns AS root
    ON root.job_id = CASE WHEN binding.approval_id IS NOT NULL
      THEN binding.job_id ELSE request.session_id END
    AND root.tenant_storage_id = request.user_id
    AND EXISTS (
      SELECT 1 FROM json_each(root.executable_refs_json) AS root_ref
      WHERE json_extract(root_ref.value, '$.approval_id') = request.approval_id
    )
  LEFT JOIN json_each(root.executable_refs_json) AS ref
    ON json_extract(ref.value, '$.approval_id') = request.approval_id
"""


class SQLiteApprovalStore:
  """SQLite-backed approval store with atomic vote recording."""

  def __init__(
    self,
    path: str | os.PathLike[str],
    *,
    audit_emitter: _ApprovalAuditEmitter | None = None,
    notification_destination_resolver: ApprovalNotificationDestinationResolver | None = None,
    notification_sender: ApprovalNotificationSender | None = None,
    clock_ns: Callable[[], int] | None = None,
    expected_device: int | None = None,
    expected_inode: int | None = None,
    connection_record: _connections.ConnectionRecordStore | None = None,
    passkey_rp_config: PasskeyRpConfig | None = None,
    passkey_registry: PasskeyRegistryStore | None = None,
    take_custody: bool = False,
  ) -> None:
    if passkey_rp_config is not None and type(passkey_rp_config) is not PasskeyRpConfig:
      raise TypeError("passkey_rp_config must be a PasskeyRpConfig or None")
    if passkey_registry is not None and type(passkey_registry) is not PasskeyRegistryStore:
      raise TypeError("passkey_registry must be a PasskeyRegistryStore or None")
    if (expected_device is None) != (expected_inode is None):
      raise ValueError(
        "approval store expected device and inode must be provided together"
      )
    if expected_device is not None and (
      type(expected_device) is not int
      or expected_device < 0
      or type(expected_inode) is not int
      or expected_inode < 1
    ):
      raise ValueError("approval store expected identity is invalid")
    self.path = Path(os.path.abspath(os.fspath(path)))
    _require_secure_sqlite_parent(self.path)
    try:
      initial_stat = _secure_create_sqlite_file(self.path)
    except FileExistsError:
      initial_stat = _require_secure_sqlite_file(
        self.path,
        expected_device=expected_device,
        expected_inode=expected_inode,
        repair_permissions=expected_device is None,
      )
    if (
      expected_device is not None
      and (
        initial_stat.st_dev != expected_device
        or initial_stat.st_ino != expected_inode
      )
    ):
      raise ApprovalLedgerUnavailable("approval store file identity changed")
    self._device = initial_stat.st_dev
    self._inode = initial_stat.st_ino
    self._audit_emitter: _ApprovalAuditEmitter | None = audit_emitter
    self._notification_destination_resolver = notification_destination_resolver
    self._notification_sender = notification_sender
    # The keeper's deployment-wide connection record, when this is one of its placed ledgers;
    # None is the unplaced shape, whose own tables hold the record.
    self._connection_record = connection_record
    self._passkey_rp_config = (
      passkey_registry.rp_config
      if passkey_rp_config is None and passkey_registry is not None
      else passkey_rp_config
    )
    self._passkey_registry = passkey_registry
    self._local_passkey_registry_cache: PasskeyRegistryStore | None = None
    self._after_passkey_sign_count_committed: Callable[[], None] | None = None
    self._clock_ns = clock_ns if clock_ns is not None else lambda: time.time_ns()
    self._notification_delivery_task: asyncio.Task | None = None
    # Names this store instance as the sender of every attempt it claims. A `dispatching`
    # row stamped with another epoch belongs to a worker that no longer exists.
    self._custody_epoch = uuid4().hex
    self._cancellation_audit_tasks: set[asyncio.Task[None]] = set()
    # The owed-audit sweeps of `record_trade_decision`: one at a time per tenant, held
    # strongly until done (the loop keeps only weak references to its tasks).
    self._trade_audit_sweeps: set[asyncio.Task[None]] = set()
    self._trade_audit_sweep_tenants: set[str] = set()
    self._lock = asyncio.Lock()
    self._custody_fd: int | None = None
    if take_custody:
      self._acquire_ledger_custody(mode="custody")
      try:
        self._init_schema()
        self._record_custody_epoch_and_cutover_created()
      except BaseException:
        self.close_custody()
        raise
    else:
      try:
        self._acquire_ledger_custody(mode="schema", wait_for_schema=True)
      except ApprovalLedgerCustodyUnavailable:
        # Another process already holds permanent custody of this ledger: never
        # run schema migration without custody. Allow non-custodial handles only
        # if the ledger schema is already initialized.
        if not self._has_initialized_schema():
          raise
      else:
        try:
          self._init_schema()
        finally:
          self.close_custody()
    if (
      self._connection_record is None
      and self._passkey_registry is None
      and self._passkey_rp_config is not None
    ):
      self._local_passkey_registry_cache = PasskeyRegistryStore(
        self.path,
        rp_config=self._passkey_rp_config,
        clock=self._utc_now,
        connect_fn=self._connection,
      )

  def _acquire_ledger_custody(
    self,
    *,
    mode: Literal["custody", "schema"] = "custody",
    wait_for_schema: bool = False,
  ) -> None:
    """Take exclusive flock on `<ledger>.custody` (0600) synchronously (§4.5)."""
    custody_path = Path(f"{self.path}.custody")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
      fd = os.open(custody_path, flags, 0o600)
    except OSError as exc:
      raise ApprovalLedgerCustodyUnavailable(f"cannot open custody lock {custody_path}: {exc}") from exc
    try:
      st = os.fstat(fd)
      if not stat.S_ISREG(st.st_mode):
        raise ApprovalLedgerCustodyUnavailable("custody lock is not a regular file")
      if stat.S_IMODE(st.st_mode) != 0o600:
        os.fchmod(fd, 0o600)
      deadline = time.monotonic() + _CUSTODY_WAIT_SECONDS if wait_for_schema else 0.0
      while True:
        try:
          fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
          break
        except BlockingIOError as exc:
          if wait_for_schema and time.monotonic() < deadline:
            try:
              holder = os.pread(fd, 16, 0)
            except OSError:
              holder = b""
            if not holder.startswith(b"custody"):
              time.sleep(0.01)
              continue
          os.close(fd)
          raise ApprovalLedgerCustodyUnavailable(
            f"approval ledger custody is held by another process: {custody_path}",
            retryable=False,
          ) from exc
      os.ftruncate(fd, 0)
      os.pwrite(fd, f"{mode}\n".encode("ascii"), 0)
    except ApprovalLedgerCustodyUnavailable:
      raise
    except BaseException:
      os.close(fd)
      raise
    self._custody_fd = fd

  def _has_initialized_schema(self) -> bool:
    try:
      with self._connection() as conn:
        row = conn.execute(
          "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'approval_requests'"
        ).fetchone()
        return row is not None
    except sqlite3.Error:
      return False

  def acquire_custody(self) -> None:
    """Acquire exclusive custody lock, ensure schema, and run cutover (idempotent on already-held lock)."""
    if self._custody_fd is not None:
      return
    self._acquire_ledger_custody()
    try:
      self._init_schema()
      self._record_custody_epoch_and_cutover_created()
    except BaseException:
      self.close_custody()
      raise

  def close_custody(self) -> None:
    """Release `<ledger>.custody` flock when this store is dropped or closed."""
    fd = self._custody_fd
    self._custody_fd = None
    if fd is not None:
      try:
        fcntl.flock(fd, fcntl.LOCK_UN)
      except OSError:
        pass
      try:
        os.close(fd)
      except OSError:
        pass

  def __del__(self) -> None:
    try:
      self.close_custody()
    except Exception:
      pass

  def close_live_asks_for_producer_locked(
    self,
    conn: sqlite3.Connection,
    *,
    producer: str,
  ) -> int:
    """Cancel pending `custody='live'` asks owned by a stopped producer (§4.7)."""
    now_text = _dt_to_text(self._utc_now())
    rows = conn.execute(
      """
      SELECT approval_id FROM approval_requests
      WHERE state = 'pending_user' AND custody = 'live' AND producer = ?
      """,
      (producer,),
    ).fetchall()
    return self._close_live_ask_rows_locked(conn, rows, now_text=now_text, scope=producer)

  def close_live_asks_except_producer_locked(
    self,
    conn: sqlite3.Connection,
    *,
    current_producer: str,
  ) -> int:
    """Cancel pending `custody='live'` asks owned by any producer other than `current_producer` (§4.7)."""
    now_text = _dt_to_text(self._utc_now())
    rows = conn.execute(
      """
      SELECT approval_id FROM approval_requests
      WHERE state = 'pending_user' AND custody = 'live'
        AND producer IS NOT NULL AND producer != ?
      """,
      (current_producer,),
    ).fetchall()
    return self._close_live_ask_rows_locked(conn, rows, now_text=now_text, scope=f"not:{current_producer}")

  def _close_live_ask_rows_locked(
    self,
    conn: sqlite3.Connection,
    rows: list[sqlite3.Row],
    *,
    now_text: str | None,
    scope: str,
  ) -> int:
    closed = 0
    for row in rows:
      aid = str(row["approval_id"])
      cid = f"producer_gone:{scope}:{aid}"
      conn.execute(
        """
        INSERT OR IGNORE INTO approval_cancellations (
          cancellation_id, approval_id, operation, outcome, request_digest,
          found_state, ended_ask, execution, revoked_grant_ids_json,
          effects_done_at, reason, requested_by, created_at
        ) VALUES (?, ?, 'cancel_undecided', 'applied', '', 'pending_user', 1, 'prevented', '[]', ?, 'producer_gone', 'keeper', ?)
        """,
        (cid, aid, now_text, now_text),
      )
      cursor = conn.execute(
        """
        UPDATE approval_requests
        SET state = 'denied',
            state_version = state_version + 1,
            decided_at = ?,
            decision = 'denied',
            decision_reason = 'producer_gone'
        WHERE approval_id = ? AND state = 'pending_user' AND custody = 'live'
        """,
        (now_text, aid),
      )
      if cursor.rowcount == 1:
        self._close_notification_outbox_locked(conn, aid, now_text)
        closed += 1
    return closed

  def _record_custody_epoch_and_cutover_created(self) -> None:
    """Stamp fresh custody epoch and cancel any legacy `created` asks at cutover (§4.5/§4.7)."""
    now = self._utc_now()
    now_text = _dt_to_text(now)
    with self._connection() as conn:
      conn.execute("BEGIN IMMEDIATE")
      conn.execute(
        """
        INSERT INTO ledger_custody (custody_id, epoch, taken_at)
        VALUES (1, ?, ?)
        ON CONFLICT(custody_id) DO UPDATE SET epoch = excluded.epoch, taken_at = excluded.taken_at
        """,
        (self._custody_epoch, now_text),
      )
      legacy_created = conn.execute(
        "SELECT approval_id FROM approval_requests WHERE state = 'created'"
      ).fetchall()
      for row in legacy_created:
        aid = str(row["approval_id"])
        cid = f"cutover:created:{aid}"
        conn.execute(
          """
          INSERT OR IGNORE INTO approval_cancellations (
            cancellation_id, approval_id, operation, outcome, request_digest,
            found_state, ended_ask, execution, revoked_grant_ids_json,
            effects_done_at, reason, requested_by, created_at
          ) VALUES (?, ?, 'cancel_undecided', 'applied', '', 'created', 1, 'prevented', '[]', ?, 'unparked_at_cutover', 'custodian', ?)
          """,
          (cid, aid, now_text, now_text),
        )
        conn.execute(
          """
          UPDATE approval_requests
          SET state = 'denied',
              state_version = state_version + 1,
              decided_at = ?,
              decision = 'denied',
              decision_reason = 'unparked_at_cutover'
          WHERE approval_id = ? AND state = 'created'
          """,
          (now_text, aid),
        )
        conn.execute(
          "UPDATE approval_executable_bindings SET execution_state = 'cancelled' WHERE approval_id = ? AND execution_state = 'unclaimed'",
          (aid,),
        )
        self._close_notification_outbox_locked(conn, aid, now_text)
      conn.commit()

  @property
  def passkey_registry(self) -> PasskeyRegistryStore | None:
    return (
      self._passkey_registry
      if self._passkey_registry is not None
      else self._local_passkey_registry_cache
    )

  def _resolve_passkey_registry(
    self,
    *,
    keeper_registry: PasskeyRegistryStore | None,
    keeper_rp_config: PasskeyRpConfig | None,
  ) -> PasskeyRegistryStore:
    if keeper_registry is not None:
      if type(keeper_registry) is not PasskeyRegistryStore:
        raise PasskeyError("passkey_assertion_refused")
      return keeper_registry
    if self._passkey_registry is not None:
      return self._passkey_registry
    if keeper_rp_config is not None and type(keeper_rp_config) is not PasskeyRpConfig:
      raise PasskeyError("passkey_assertion_refused")
    if self._connection_record is None:
      rp_cfg = keeper_rp_config if keeper_rp_config is not None else self._passkey_rp_config
      if rp_cfg is not None:
        if (
          self._local_passkey_registry_cache is None
          or self._local_passkey_registry_cache.rp_config != rp_cfg
        ):
          self._local_passkey_registry_cache = PasskeyRegistryStore(
            self.path,
            rp_config=rp_cfg,
            clock=self._utc_now,
            connect_fn=self._connection,
          )
        return self._local_passkey_registry_cache
    raise PasskeyError("passkey_assertion_refused")

  def _utc_now(self) -> datetime:
    return _datetime_from_epoch_ns(self._clock_ns())

  @property
  def audit_emitter(self) -> _ApprovalAuditEmitter | None:
    return self._audit_emitter

  def pending_approval_count(self) -> int:
    """Count undecided user approvals for an explicit placement migration."""
    with self._connection() as conn:
      return int(conn.execute(
        "SELECT COUNT(*) FROM approval_requests WHERE state = 'pending_user'"
      ).fetchone()[0])

  def checkpoint_for_migration(self) -> None:
    """Checkpoint the unchanged ledger after its placement generation stops.

    The connection is closed on return, before the placement owner moves the
    database. A busy reader means the ledger is not ready to move.
    """
    with self._connection() as conn:
      busy, _log_frames, _checkpointed_frames = conn.execute(
        "PRAGMA wal_checkpoint(TRUNCATE)"
      ).fetchone()
      if busy:
        raise ApprovalLedgerUnavailable(
          "approval store checkpoint is busy",
          retryable=True,
        )

  def _require_bound_file(self) -> os.stat_result:
    _require_secure_sqlite_parent(self.path)
    return _require_secure_sqlite_file(
      self.path,
      expected_device=self._device,
      expected_inode=self._inode,
    )

  def _prepare_sidecars(self) -> None:
    for suffix in _SQLITE_SIDECAR_SUFFIXES:
      _prepare_secure_sqlite_sidecar(
        Path(f"{self.path}{suffix}")
      )

  def _require_sidecars(self) -> None:
    for suffix in _SQLITE_SIDECAR_SUFFIXES:
      _require_secure_sqlite_file(
        Path(f"{self.path}{suffix}")
      )

  def _connect_locked(self, *, enter_wal: bool = True) -> sqlite3.Connection:
    self._prepare_sidecars()
    database_uri = f"{self.path.as_uri()}?mode=rw"
    conn: sqlite3.Connection | None = None
    try:
      conn = sqlite3.connect(
        database_uri,
        isolation_level=None,
        uri=True,
        timeout=_SQLITE_BUSY_TIMEOUT_SECONDS,
      )
      self._require_bound_file()
      conn.row_factory = sqlite3.Row
      conn.execute("PRAGMA foreign_keys=ON")
      if enter_wal:
        journal_mode = str(
          conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        ).lower()
        if journal_mode != "wal":
          raise ApprovalLedgerUnavailable(
            "approval store failed to enter canonical WAL mode"
          )
      conn.execute("PRAGMA synchronous=FULL")
      self._require_bound_file()
      self._require_sidecars()
      return conn
    except sqlite3.OperationalError as exc:
      if conn is not None:
        conn.close()
      raise classify_approval_store_operational_error(
        exc,
        busy_message="approval ledger busy: the open could not read or switch its journal mode",
      ) from exc
    except BaseException:
      if conn is not None:
        conn.close()
      raise

  @contextmanager
  def _connection(self) -> Iterator[sqlite3.Connection]:
    parent_fd, bound_parent_stat = _open_secure_sqlite_parent(self.path)
    try:
      # SQLite's last close unlinks WAL/SHM. Share custody of open/close across
      # stores and processes, but leave transactions to SQLite's own locks.
      # Lock the directory: closing an extra database fd can drop POSIX locks
      # held by another SQLite connection in this process.
      _acquire_custody(parent_fd)
      try:
        _require_matching_sqlite_identity(
          self.path,
          parent_fd=parent_fd,
          bound_parent_stat=bound_parent_stat,
          file_stat=self._require_bound_file(),
        )
        conn = self._connect_locked()
      finally:
        fcntl.flock(parent_fd, fcntl.LOCK_UN)
      active_error = False
      try:
        try:
          with conn:
            yield conn
        except sqlite3.OperationalError as exc:
          active_error = True
          raise classify_approval_store_operational_error(exc) from exc
        except BaseException:
          active_error = True
          raise
      finally:
        fcntl.flock(parent_fd, fcntl.LOCK_EX)
        try:
          try:
            conn.close()
          except sqlite3.OperationalError as close_exc:
            if not active_error:
              raise classify_approval_store_operational_error(close_exc) from close_exc
        finally:
          fcntl.flock(parent_fd, fcntl.LOCK_UN)
    finally:
      os.close(parent_fd)

  @contextmanager
  def _schema_custody(self) -> Iterator[sqlite3.Connection]:
    """One connection holding the custody lock for its whole life: schema init.

    A store opened in rollback mode switches to WAL only after its schema
    transaction commits, so a refused migration leaves the file's bytes as they
    were. Holding custody across that transaction and the switch keeps every
    other opener (thread or process) out until the ledger is in WAL: otherwise
    an opener's switch needs the file exclusively while this one writes, and
    SQLite answers "database is locked" without waiting.
    """
    parent_fd, bound_parent_stat = _open_secure_sqlite_parent(self.path)
    try:
      _acquire_custody(parent_fd)
      try:
        _require_matching_sqlite_identity(
          self.path,
          parent_fd=parent_fd,
          bound_parent_stat=bound_parent_stat,
          file_stat=self._require_bound_file(),
        )
        conn = self._connect_locked(enter_wal=False)
        try:
          try:
            with conn:
              yield conn
            journal_mode = str(
              conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            ).lower()
            if journal_mode != "wal":
              raise ApprovalLedgerUnavailable(
                "approval store failed to enter canonical WAL mode"
              )
            # One read in WAL, so this last close checkpoints and removes the
            # sidecars instead of leaving empty ones behind.
            conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
          except sqlite3.OperationalError as exc:
            # A writer outside custody held the ledger past SQLite's busy wait.
            raise classify_approval_store_operational_error(
              exc,
              busy_message="approval ledger busy: schema init could not take the write lock",
            ) from exc
        finally:
          conn.close()
      finally:
        fcntl.flock(parent_fd, fcntl.LOCK_UN)
    finally:
      os.close(parent_fd)

  @staticmethod
  def _autonomous_publication_reserved(
    conn: sqlite3.Connection,
    approval_id: str,
    *,
    tool_call_id: str | None = None,
    nonce: str | None = None,
  ) -> bool:
    # The edge owns reservation lifecycle and generation cleanup. Every active
    # generation conflicts; committed receipts never block later writers.
    return conn.execute(
      """
      SELECT 1 FROM autonomous_publication_reservations
      WHERE decision_id = ? AND state = 'active'
        AND (? IS NULL OR tool_call_id = ?)
        AND (? IS NULL OR nonce = ?)
      LIMIT 1
      """,
      (approval_id, tool_call_id, tool_call_id, nonce, nonce),
    ).fetchone() is not None

  @classmethod
  def _require_unreserved_autonomous_publication(
    cls,
    conn: sqlite3.Connection,
    approval_id: str,
    *,
    tool_call_id: str | None = None,
    nonce: str | None = None,
  ) -> None:
    if cls._autonomous_publication_reserved(
      conn, approval_id, tool_call_id=tool_call_id, nonce=nonce,
    ):
      raise ApprovalRemoteReservationActive()

  @staticmethod
  def _migrate_ask_bindings_locked(conn: sqlite3.Connection) -> None:
    bindings = conn.execute("SELECT * FROM approval_executable_bindings").fetchall()
    nonces: set[str] = set()
    for binding in bindings:
      request = conn.execute(
        "SELECT tool_call_id FROM approval_requests WHERE approval_id = ?",
        (binding["approval_id"],),
      ).fetchone()
      if request is None or request["tool_call_id"] != binding["tool_call_id"] or binding["nonce"] in nonces:
        raise ApprovalLedgerMigrationRefused("approval_executable_bindings", binding["approval_id"])
      nonces.add(binding["nonce"])
    for root in conn.execute("SELECT * FROM approval_root_turns").fetchall():
      key = f'{root["job_id"]}/{root["turn_id"]}'
      try:
        refs = _rows.identity_json_loads(root["executable_refs_json"])
        if not isinstance(refs, list):
          raise ValueError("invalid refs")
        carried = []
        for ref in refs:
          if not isinstance(ref, dict) or not isinstance(ref.get("tool_call_id"), str) or not isinstance(ref.get("nonce"), str):
            raise ValueError("invalid ref")
          if set(ref) not in ({"tool_call_id", "nonce"}, {"approval_id", "tool_call_id", "nonce"}) or not ref["nonce"]:
            raise ValueError("invalid ref shape")
          if "approval_id" in ref:
            if ref["approval_id"] is not None and (not isinstance(ref["approval_id"], str) or not ref["approval_id"]):
              raise ValueError("invalid ask")
            if ref["approval_id"] is not None:
              request = conn.execute(
                "SELECT tool_call_id, user_id FROM approval_requests WHERE approval_id = ?",
                (ref["approval_id"],),
              ).fetchone()
              if request is None or request["tool_call_id"] != ref["tool_call_id"] or request["user_id"] != root["tenant_storage_id"]:
                raise ValueError("invalid ask reference")
            carried.append(ref)
            continue
          matches = [
            binding for binding in bindings
            if binding["job_id"] == root["job_id"]
            and binding["tenant_storage_id"] == root["tenant_storage_id"]
            and binding["tool_call_id"] == ref["tool_call_id"]
            and binding["nonce"] == ref["nonce"]
          ]
          if len(matches) > 1:
            raise ValueError("ambiguous ref")
          carried.append({**ref, "approval_id": matches[0]["approval_id"] if matches else None})
      except (TypeError, ValueError):
        raise ApprovalLedgerMigrationRefused("approval_root_turns", key) from None
      if carried != refs:
        conn.execute(
          "UPDATE approval_root_turns SET executable_refs_json = ? WHERE job_id = ? AND turn_id = ?",
          (_rows.identity_json_dumps(carried), root["job_id"], root["turn_id"]),
        )
    schema = conn.execute(
      "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'approval_executable_bindings'"
    ).fetchone()["sql"]
    old_exec_check = "CHECK (execution_state IN ('unclaimed', 'claimed', 'completed'))"
    new_exec_check = "CHECK (execution_state IN ('unclaimed', 'claimed', 'completed', 'cancelled'))"
    if "UNIQUE(job_id, tool_call_id)" in schema or old_exec_check in schema:
      replacement = "CREATE TABLE approval_executable_bindings_new (" + (
        schema.split("(", 1)[1]
        .replace("UNIQUE(job_id, tool_call_id)", "UNIQUE(nonce)")
        .replace(old_exec_check, new_exec_check)
      )
      conn.execute(replacement)
      conn.execute("INSERT INTO approval_executable_bindings_new SELECT * FROM approval_executable_bindings")
      conn.execute("DROP TABLE approval_executable_bindings")
      conn.execute("ALTER TABLE approval_executable_bindings_new RENAME TO approval_executable_bindings")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_approval_binding_nonce ON approval_executable_bindings(nonce)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_approval_binding_job_call ON approval_executable_bindings(job_id, tool_call_id)")

  @staticmethod
  def _migrate_notification_outbox_locked(conn: sqlite3.Connection) -> None:
    """Rebuild a legacy outbox. A send that may have left is unknown, never requeued."""
    columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(approval_notification_outbox)")}
    if "attempt_id" not in columns:
      SQLiteApprovalStore._rebuild_notification_outbox_locked(conn)
    conn.execute(
      "CREATE INDEX IF NOT EXISTS idx_approval_notification_outbox_state "
      "ON approval_notification_outbox(state, updated_at)"
    )

  @staticmethod
  def _rebuild_notification_outbox_locked(conn: sqlite3.Connection) -> None:
    legacy = conn.execute("SELECT * FROM approval_notification_outbox").fetchall()
    known = {"pending", "processing", "sent", "failed_retryable", "skipped_policy", "skipped_no_destination"}
    for row in legacy:
      if row["state"] not in known:
        raise ApprovalLedgerMigrationRefused("approval_notification_outbox", row["approval_id"])
    conn.execute("ALTER TABLE approval_notification_outbox RENAME TO approval_notification_outbox_legacy")
    conn.execute("DROP INDEX IF EXISTS idx_approval_notification_outbox_state")
    conn.execute(_NOTIFICATION_OUTBOX_DDL)
    conn.execute(
      """
      INSERT INTO approval_notification_outbox (
        approval_id, channel, destination, state, message, dedupe_key, attempt_count,
        last_error, created_at, updated_at, sent_at, unknown_cause
      )
      SELECT approval_id, channel, destination,
        CASE
          WHEN state = 'processing' THEN 'delivery_unknown'
          WHEN state = 'failed_retryable' OR (state = 'pending' AND attempt_count > 0)
            THEN 'delivery_unknown'
          ELSE state
        END,
        message, dedupe_key, attempt_count, last_error, created_at, updated_at, sent_at,
        CASE
          WHEN state = 'processing' THEN 'legacy_processing'
          WHEN state = 'failed_retryable' OR (state = 'pending' AND attempt_count > 0)
            THEN 'legacy_unconfirmed'
          ELSE NULL
        END
      FROM approval_notification_outbox_legacy
      """
    )
    conn.execute("DROP TABLE approval_notification_outbox_legacy")

  @staticmethod
  def _backfill_and_install_lifecycle_guards_locked(conn: sqlite3.Connection) -> None:
    """Backfill legacy expired/denied/fenced rows as `not_recorded` and install §4.1 triggers."""
    conn.execute(
      """
      INSERT OR IGNORE INTO approval_supersessions (
        predecessor_approval_id, successor_approval_id, cause, published_at
      )
      SELECT approval_id, NULL, 'not_recorded', NULL
      FROM approval_requests
      WHERE state = 'expired'
        AND NOT EXISTS (
          SELECT 1 FROM approval_supersessions s WHERE s.predecessor_approval_id = approval_requests.approval_id
        )
      """
    )
    conn.execute(
      """
      INSERT OR IGNORE INTO approval_cancellations (
        cancellation_id, approval_id, operation, outcome, request_digest,
        found_state, ended_ask, execution, revoked_grant_ids_json,
        effects_done_at, reason, requested_by, created_at
      )
      SELECT 'legacy:' || approval_id, approval_id, 'cancel_undecided', 'not_recorded', '',
             'denied', 1, NULL, '[]', COALESCE(decided_at, requested_at),
             COALESCE(decision_reason, 'not_recorded'), decider_id, COALESCE(decided_at, requested_at)
      FROM approval_requests
      WHERE state = 'denied'
        AND NOT EXISTS (SELECT 1 FROM approval_votes v WHERE v.approval_id = approval_requests.approval_id)
        AND NOT EXISTS (
          SELECT 1 FROM approval_cancellations c
          WHERE c.approval_id = approval_requests.approval_id AND c.ended_ask = 1
        )
      """
    )
    conn.execute(
      """
      INSERT OR IGNORE INTO approval_cancellations (
        cancellation_id, approval_id, operation, outcome, request_digest,
        found_state, ended_ask, execution, revoked_grant_ids_json,
        effects_done_at, reason, requested_by, created_at
      )
      SELECT 'legacy-fence:' || approval_id, approval_id, 'quarantine_ask', 'not_recorded', '',
             'not_recorded', 0, NULL, '[]', fenced_at, 'not_recorded', NULL, fenced_at
      FROM persistent_grant_cancellation_fences
      WHERE NOT EXISTS (
        SELECT 1 FROM approval_cancellations c WHERE c.approval_id = persistent_grant_cancellation_fences.approval_id
      )
      """
    )
    for trigger_ddl in _LIFECYCLE_GUARD_TRIGGERS:
      conn.execute(trigger_ddl)

  def _init_schema(self) -> None:
    """Serialize root-schema upgrades and retain each row's integrity status."""
    with self._schema_custody() as conn:
      conn.execute("BEGIN IMMEDIATE")
      existing_outbox_columns = {
        str(row["name"])
        for row in conn.execute(
          "PRAGMA table_info(autonomous_approval_delivery_outbox)"
        ).fetchall()
      }
      retired_outbox_columns = ("retry_deadline_ns", "next_attempt_ns")
      if existing_outbox_columns == (
        _AUTONOMOUS_APPROVAL_DELIVERY_OUTBOX_COLUMNS
        | set(retired_outbox_columns)
      ):
        # Delivery retry scheduling is gone; rows keep every other column.
        for retired_column in retired_outbox_columns:
          conn.execute(
            "ALTER TABLE autonomous_approval_delivery_outbox "
            f"DROP COLUMN {retired_column}"
          )
        existing_outbox_columns = set(
          _AUTONOMOUS_APPROVAL_DELIVERY_OUTBOX_COLUMNS
        )
      if (
        existing_outbox_columns
        and existing_outbox_columns
        != _AUTONOMOUS_APPROVAL_DELIVERY_OUTBOX_COLUMNS
      ):
        if conn.execute(
          "SELECT 1 FROM autonomous_approval_delivery_outbox LIMIT 1"
        ).fetchone() is not None:
          raise RuntimeError(
            "noncanonical autonomous approval delivery outbox contains rows"
          )
        conn.execute("DROP TABLE autonomous_approval_delivery_outbox")
      for statement in (
        """
        CREATE TABLE IF NOT EXISTS approval_requests (
          approval_id TEXT PRIMARY KEY,
          tool_call_id TEXT NOT NULL,
          parent_approval_id TEXT,
          approval_chain_id TEXT NOT NULL,
          delegation_id TEXT,
          request_id TEXT NOT NULL,
          session_id TEXT,
          run_id TEXT,
          user_id TEXT NOT NULL,
          profile TEXT NOT NULL,
          channel TEXT NOT NULL,
          tool_name TEXT NOT NULL,
          tool_class TEXT NOT NULL,
          tool_args_redacted TEXT NOT NULL,
          args_hash TEXT NOT NULL,
          reason TEXT,
          blast_radius_summary TEXT NOT NULL,
          state TEXT NOT NULL,
          state_version INTEGER NOT NULL DEFAULT 0,
          requested_at TEXT NOT NULL,
          decided_at TEXT,
          expires_at TEXT,
          decider_id TEXT,
          decider_role TEXT,
          decider_caller_kind TEXT,
          decider_signed_in INTEGER,
          decider_connection_id TEXT,
          approval_grade TEXT
            CHECK (approval_grade IS NULL OR approval_grade IN ('session', 'action')),
          decider_sign_in_method TEXT
            CHECK (decider_sign_in_method IS NULL OR decider_sign_in_method IN ('google', 'development', 'passkey', 'unknown')),
          decider_signed_in_at TEXT,
          decider_surface TEXT
            CHECK (decider_surface IS NULL OR decider_surface IN ('excel', 'web', 'cli', 'slack', 'telegram', 'other')),
          decider_passkey_credential_id TEXT,
          passkey_authenticator_data BLOB,
          passkey_client_data_json BLOB,
          passkey_signature BLOB,
          decision_kind TEXT,
          decision TEXT,
          decision_reason TEXT,
          args_predicate TEXT,
          policy_id TEXT NOT NULL,
          policy_version TEXT NOT NULL,
          policy_bundle_hash TEXT NOT NULL,
          persistent_grant_scope TEXT,
          tenant_id TEXT,
          skill TEXT,
          notification_policy TEXT NOT NULL DEFAULT 'auto',
          approval_constraint TEXT NOT NULL DEFAULT 'legacy_unknown'
            CHECK (approval_constraint IN ('standard', 'fresh_human_owner', 'legacy_unknown')),
          required_owner_user_id TEXT,
          identity_source TEXT,
          change_set_id TEXT,
          change_hash TEXT,
          base_vector_hash TEXT,
          reviewed_change_binding_digest TEXT,
          review_reference_json TEXT,
          trade_record_json TEXT,
          execution_semantics_digest TEXT,
          authorization_mode TEXT NOT NULL DEFAULT 'HUMAN',
          grant_reference TEXT,
          cache_reference TEXT,
          approval_reuse_mode TEXT NOT NULL DEFAULT 'legacy'
            CHECK (approval_reuse_mode IN ('legacy', 'disabled', 'exact')),
          approval_reuse_key TEXT,
          CHECK (
            (approval_reuse_mode = 'exact'
              AND approval_reuse_key IS NOT NULL
              AND length(trim(approval_reuse_key)) > 0)
            OR
            (approval_reuse_mode IN ('legacy', 'disabled')
              AND approval_reuse_key IS NULL)
          ),
          CHECK (
            (approval_constraint = 'fresh_human_owner'
              AND required_owner_user_id IS NOT NULL
              AND length(trim(required_owner_user_id)) > 0)
            OR
            (approval_constraint IN ('standard', 'legacy_unknown')
              AND required_owner_user_id IS NULL)
          ),
          CHECK (NOT (decider_sign_in_method = 'development' AND approval_grade = 'action')),
          CHECK (approval_grade != 'action' OR (decider_passkey_credential_id IS NOT NULL AND passkey_signature IS NOT NULL))
        );
        CREATE INDEX IF NOT EXISTS idx_approval_requests_tool_call_id
          ON approval_requests(tool_call_id);
        CREATE INDEX IF NOT EXISTS idx_approval_requests_state_expires
          ON approval_requests(state, expires_at);

        CREATE TABLE IF NOT EXISTS approval_executable_bindings (
          approval_id TEXT PRIMARY KEY
            REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
          job_id TEXT NOT NULL,
          tool_call_id TEXT NOT NULL,
          nonce TEXT NOT NULL,
          tenant_storage_id TEXT NOT NULL,
          tool_name TEXT NOT NULL,
          prepared_input_json TEXT NOT NULL,
          dispatch_context_json TEXT NOT NULL,
          exact_backend TEXT,
          credential_generation_ref TEXT,
          request_args_hash TEXT NOT NULL,
          operand_digest TEXT NOT NULL,
          execution_state TEXT NOT NULL DEFAULT 'unclaimed'
            CHECK (execution_state IN ('unclaimed', 'claimed', 'completed', 'cancelled')),
          execution_claim_token TEXT,
          execution_decision_state_version INTEGER,
          execution_result_json TEXT,
          execution_result_digest TEXT,
          UNIQUE(nonce)
        );

        CREATE TABLE IF NOT EXISTS approval_continuation_refusals (
          approval_id TEXT PRIMARY KEY
            REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
          reason_code TEXT NOT NULL,
          message TEXT NOT NULL,
          resolvable_by_retry INTEGER NOT NULL CHECK (resolvable_by_retry IN (0, 1)),
          updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS approval_policy_generations (
          generation_ref TEXT PRIMARY KEY,
          policy_id TEXT NOT NULL,
          policy_version TEXT NOT NULL,
          policy_bundle_hash TEXT NOT NULL,
          is_current INTEGER NOT NULL DEFAULT 0 CHECK (is_current IN (0, 1)),
          UNIQUE (policy_id, policy_version, policy_bundle_hash)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_approval_policy_current_generation
          ON approval_policy_generations(is_current) WHERE is_current = 1;

        CREATE TABLE IF NOT EXISTS approval_root_turns (
          job_id TEXT NOT NULL,
          turn_id TEXT NOT NULL,
          tenant_storage_id TEXT NOT NULL,
          capability_bind_json TEXT NOT NULL,
          credential_generation_ref TEXT,
          effective_grant_json TEXT NOT NULL,
          grant_digest TEXT NOT NULL,
          research_binding_json TEXT NOT NULL,
          selection_snapshot_json TEXT NOT NULL,
          selection_provenance_json TEXT NOT NULL DEFAULT 'null',
          approval_route_kind TEXT NOT NULL,
          policy_generation_ref TEXT NOT NULL
            REFERENCES approval_policy_generations(generation_ref),
          created_at TEXT NOT NULL,
          snapshot_digest TEXT NOT NULL,
          executable_refs_json TEXT NOT NULL DEFAULT '[]',
          PRIMARY KEY (job_id, turn_id)
        );

        CREATE TABLE IF NOT EXISTS approval_votes (
          vote_id TEXT PRIMARY KEY,
          approval_id TEXT NOT NULL REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
          decider_id TEXT NOT NULL,
          decider_role TEXT,
          caller_kind TEXT,
          decider_signed_in INTEGER,
          decider_connection_id TEXT,
          approval_grade TEXT
            CHECK (approval_grade IS NULL OR approval_grade IN ('session', 'action')),
          decider_sign_in_method TEXT
            CHECK (decider_sign_in_method IS NULL OR decider_sign_in_method IN ('google', 'development', 'passkey', 'unknown')),
          decider_signed_in_at TEXT,
          decider_surface TEXT
            CHECK (decider_surface IS NULL OR decider_surface IN ('excel', 'web', 'cli', 'slack', 'telegram', 'other')),
          decider_passkey_credential_id TEXT,
          passkey_authenticator_data BLOB,
          passkey_client_data_json BLOB,
          passkey_signature BLOB,
          decision_kind TEXT,
          decision TEXT NOT NULL,
          decision_reason TEXT,
          decided_at TEXT NOT NULL,
          UNIQUE(approval_id, decider_id),
          CHECK (NOT (decider_sign_in_method = 'development' AND approval_grade = 'action')),
          CHECK (approval_grade != 'action' OR (decider_passkey_credential_id IS NOT NULL AND passkey_signature IS NOT NULL))
        );

        CREATE TABLE IF NOT EXISTS persistent_grants (
          grant_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL,
          tool_name TEXT NOT NULL,
          scope_hint TEXT NOT NULL,
          args_predicate TEXT,
          granted_at TEXT NOT NULL,
          expires_at TEXT,
          revoked_at TEXT,
          granted_via_approval_id TEXT NOT NULL,
          policy_id TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_persistent_grants_lookup
          ON persistent_grants(user_id, tool_name, scope_hint, revoked_at, expires_at);

        CREATE TABLE IF NOT EXISTS persistent_grant_cancellation_fences (
          approval_id TEXT PRIMARY KEY
            REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
          fenced_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS delegation_grants (
          delegation_id TEXT PRIMARY KEY,
          delegator_user_id TEXT NOT NULL,
          delegator_run_id TEXT,
          delegator_session_id TEXT,
          delegator_profile TEXT NOT NULL,
          delegator_channel TEXT NOT NULL,
          bound_excel_session_id TEXT NOT NULL,
          bound_relay_request_id TEXT NOT NULL,
          bound_workbook TEXT,
          tool_class_ceiling TEXT NOT NULL,
          args_predicate TEXT,
          window_seconds INTEGER NOT NULL,
          created_at TEXT NOT NULL,
          expires_at TEXT,
          revoked_at TEXT,
          consumed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_delegation_grants_lookup
          ON delegation_grants(delegator_user_id, bound_excel_session_id, bound_relay_request_id);

        CREATE TABLE IF NOT EXISTS approval_clock_high_water (
          clock_id INTEGER PRIMARY KEY CHECK (clock_id = 1),
          observed_at_ns INTEGER NOT NULL CHECK (observed_at_ns > 0)
        );

        CREATE TABLE IF NOT EXISTS autonomous_approval_delivery_sequence (
          sequence_id INTEGER PRIMARY KEY CHECK (sequence_id = 1),
          next_value INTEGER NOT NULL CHECK (next_value > 0)
        );

        CREATE TABLE IF NOT EXISTS autonomous_approval_delivery_outbox (
          delivery_sequence INTEGER NOT NULL UNIQUE
            CHECK (delivery_sequence > 0),
          approval_id TEXT NOT NULL
            REFERENCES approval_requests(approval_id) ON DELETE CASCADE,
          tool_call_id TEXT NOT NULL,
          nonce TEXT NOT NULL,
          task_id TEXT NOT NULL,
          control_run_id TEXT NOT NULL,
          session_id TEXT NOT NULL,
          channel_id TEXT NOT NULL,
          approved INTEGER NOT NULL CHECK (approved IN (0, 1)),
          allow_tool_type INTEGER NOT NULL DEFAULT 0
            CHECK (allow_tool_type = 0),
          decided_at_ns INTEGER NOT NULL CHECK (decided_at_ns > 0),
          last_attempt_ns INTEGER
            CHECK (last_attempt_ns IS NULL OR last_attempt_ns > 0),
          state TEXT NOT NULL DEFAULT 'pending'
            CHECK (state IN (
              'pending', 'published', 'acknowledged', 'quarantined'
            )),
          audit_state TEXT NOT NULL DEFAULT 'pending'
            CHECK (audit_state IN ('pending', 'ready')),
          triggering_vote_id TEXT
            REFERENCES approval_votes(vote_id),
          vote_audit_entry_id TEXT,
          terminal_audit_entry_id TEXT NOT NULL,
          attempt_count INTEGER NOT NULL DEFAULT 0
            CHECK (attempt_count >= 0),
          last_error TEXT,
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL,
          audit_ready_at TEXT,
          published_at TEXT,
          acknowledged_at TEXT,
          quarantined_at TEXT,
          PRIMARY KEY (approval_id, tool_call_id, nonce),
          UNIQUE (approval_id),
          CHECK (
            (triggering_vote_id IS NULL
              AND vote_audit_entry_id IS NULL)
            OR
            (triggering_vote_id IS NOT NULL
              AND vote_audit_entry_id IS NOT NULL)
          ),
          CHECK (
            (audit_state = 'pending' AND audit_ready_at IS NULL)
            OR
            (audit_state = 'ready' AND audit_ready_at IS NOT NULL)
          ),
          CHECK (
            state NOT IN ('published', 'acknowledged')
            OR audit_state = 'ready'
          ),
          CHECK (
            (state = 'pending'
              AND published_at IS NULL
              AND acknowledged_at IS NULL
              AND quarantined_at IS NULL)
            OR
            (state = 'published'
              AND published_at IS NOT NULL
              AND acknowledged_at IS NULL
              AND quarantined_at IS NULL)
            OR
            (state = 'acknowledged'
              AND published_at IS NOT NULL
              AND acknowledged_at IS NOT NULL
              AND quarantined_at IS NULL)
            OR
            (state = 'quarantined'
              AND published_at IS NULL
              AND acknowledged_at IS NULL
              AND quarantined_at IS NOT NULL)
          )
        );
        CREATE INDEX IF NOT EXISTS idx_autonomous_approval_delivery_state
          ON autonomous_approval_delivery_outbox(
            state, audit_state, updated_at
          );

        CREATE TABLE IF NOT EXISTS autonomous_publication_reservations (
          decision_id TEXT NOT NULL,
          tool_call_id TEXT NOT NULL,
          nonce TEXT NOT NULL,
          approved INTEGER NOT NULL CHECK (approved IN (0, 1)),
          placement_generation INTEGER NOT NULL,
          state TEXT NOT NULL CHECK (state IN ('active', 'committed')),
          PRIMARY KEY (decision_id, tool_call_id, nonce, placement_generation)
        );
        """
      ).split(";"):
        if statement.strip():
          conn.execute(statement)
      conn.execute(
        f"CREATE TABLE IF NOT EXISTS approval_policy_settings ({_APPROVAL_POLICY_SETTINGS_COLUMNS})"
      )
      for statement in _TRADE_DECISIONS_SCHEMA:
        conn.execute(statement)
      conn.execute(_NOTIFICATION_OUTBOX_DDL.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
      conn.execute(_APPROVAL_CANCELLATIONS_DDL)
      conn.execute(_APPROVAL_CANCELLATIONS_ENDED_INDEX_DDL)
      conn.execute(_APPROVAL_SUPERSESSIONS_DDL)
      conn.execute(_LEDGER_CUSTODY_DDL)
      # The person's connections and codes, for a gateway with no keeper (Form C 3.2); a
      # keeper's placed ledgers carry the tables unused, the record being the keeper's own.
      if self._connection_record is None:
        _connections.ensure_schema(conn)
        _ensure_passkey_schema(conn)
      trade_columns = {
        str(row["name"]) for row in conn.execute("PRAGMA table_info(trade_decisions)")
      }
      # A ledger created at Part 2 has no sweep counter: add it before anything reads it.
      if "audit_attempts" not in trade_columns:
        conn.execute(
          "ALTER TABLE trade_decisions ADD COLUMN audit_attempts INTEGER NOT NULL DEFAULT 0"
        )
      # A ledger from before §3d has no signed-in fact: its rows read as NULL, which the decision read refuses.
      if "decider_signed_in" not in trade_columns:
        conn.execute("ALTER TABLE trade_decisions ADD COLUMN decider_signed_in INTEGER")
      for column_name, column_type in (
        ("decider_passkey_credential_id", "TEXT"),
        ("passkey_authenticator_data", "BLOB"),
        ("passkey_client_data_json", "BLOB"),
        ("passkey_signature", "BLOB"),
        ("decision_kind", "TEXT"),
        ("approval_grade", "TEXT"),
        ("decider_sign_in_method", "TEXT"),
        ("decider_signed_in_at", "TEXT"),
        ("decider_surface", "TEXT"),
      ):
        if column_name not in trade_columns:
          conn.execute(
            f"ALTER TABLE trade_decisions ADD COLUMN {column_name} {column_type}"
          )
      # Inspect the root schema only after acquiring SQLite's writer lock:
      # another opener may have completed both migrations while this waited.
      self._migrate_ask_bindings_locked(conn)
      self._migrate_notification_outbox_locked(conn)
      self._backfill_and_install_lifecycle_guards_locked(conn)
      root_columns = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(approval_root_turns)")
      }
      if "routes_json" in root_columns:
        index_definitions = [
          row["sql"] for row in conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'index' AND tbl_name = 'approval_root_turns' AND sql IS NOT NULL"
          )
        ]
        conn.execute("""
          CREATE TABLE approval_root_turns_new (
            job_id TEXT NOT NULL,
            turn_id TEXT NOT NULL,
            tenant_storage_id TEXT NOT NULL,
            capability_bind_json TEXT NOT NULL,
            credential_generation_ref TEXT,
            effective_grant_json TEXT NOT NULL,
            grant_digest TEXT NOT NULL,
            research_binding_json TEXT NOT NULL,
            selection_snapshot_json TEXT NOT NULL,
            approval_route_kind TEXT NOT NULL,
            policy_generation_ref TEXT NOT NULL
              REFERENCES approval_policy_generations(generation_ref),
            created_at TEXT NOT NULL,
            snapshot_digest TEXT NOT NULL,
            executable_refs_json TEXT NOT NULL DEFAULT '[]',
            PRIMARY KEY (job_id, turn_id)
          )
        """)
        for row in conn.execute("SELECT * FROM approval_root_turns"):
          old_snapshot = {
            key: row[key] for key in row.keys()
            if key not in {"snapshot_digest", "executable_refs_json"}
          }
          verified = row["snapshot_digest"] == _root_turn_snapshot_digest(old_snapshot)
          snapshot = {
            key: value for key, value in old_snapshot.items()
            if key not in {"routes_json", "grant_routes_digest"}
          }
          snapshot["grant_digest"] = _root_turn_snapshot_digest({
            "effective_grant_json": snapshot["effective_grant_json"],
          })
          # An unverified row keeps its stored digest behind a prefix no
          # computed digest carries, so the executor reader still refuses it
          # even if the stored value happens to equal the new shape's digest.
          copied = {
            **snapshot,
            "snapshot_digest": (
              _root_turn_snapshot_digest(snapshot)
              if verified
              else _UNVERIFIED_ROOT_TURN_DIGEST_PREFIX + str(row["snapshot_digest"]).removeprefix(
                _UNVERIFIED_ROOT_TURN_DIGEST_PREFIX,
              )
            ),
            "executable_refs_json": row["executable_refs_json"],
          }
          columns_sql = ", ".join(copied)
          values_sql = ", ".join(f":{key}" for key in copied)
          conn.execute(
            f"INSERT INTO approval_root_turns_new ({columns_sql}) "
            f"VALUES ({values_sql})",
            copied,
          )
        conn.execute("DROP TABLE approval_root_turns")
        conn.execute("ALTER TABLE approval_root_turns_new RENAME TO approval_root_turns")
        for definition in index_definitions:
          conn.execute(definition)
      if "selection_provenance_json" not in root_columns:
        conn.execute(
          "ALTER TABLE approval_root_turns ADD COLUMN "
          "selection_provenance_json TEXT NOT NULL DEFAULT 'null'"
        )
        for row in conn.execute("SELECT * FROM approval_root_turns"):
          old_snapshot = {
            key: row[key] for key in row.keys()
            if key not in {
              "snapshot_digest", "executable_refs_json", "selection_provenance_json",
            }
          }
          verified = row["snapshot_digest"] == _root_turn_snapshot_digest(old_snapshot)
          snapshot = {**old_snapshot, "selection_provenance_json": "null"}
          # Successive migrations retain one marker over the original digest.
          conn.execute(
            "UPDATE approval_root_turns SET snapshot_digest = ? "
            "WHERE job_id = ? AND turn_id = ?",
            (
              _root_turn_snapshot_digest(snapshot)
              if verified
              else _UNVERIFIED_ROOT_TURN_DIGEST_PREFIX + str(row["snapshot_digest"]).removeprefix(
                _UNVERIFIED_ROOT_TURN_DIGEST_PREFIX,
              ),
              row["job_id"], row["turn_id"],
            ),
          )
      # The setting is the user's; the channel it was set from is a fact of
      # that write, absent when the session had none. A table made while the
      # column was NOT NULL is rebuilt once, in this transaction, rows as stored.
      setting_channel = [
        row for row in conn.execute("PRAGMA table_info(approval_policy_settings)")
        if row["name"] == "set_from_channel"
      ]
      if setting_channel and setting_channel[0]["notnull"]:
        conn.execute(f"CREATE TABLE approval_policy_settings_new ({_APPROVAL_POLICY_SETTINGS_COLUMNS})")
        conn.execute(
          "INSERT INTO approval_policy_settings_new (tenant_storage_id, approval_policy, "
          "set_at, set_by, set_by_caller_kind, set_from_channel, version) "
          "SELECT tenant_storage_id, approval_policy, "
          "set_at, set_by, set_by_caller_kind, set_from_channel, version "
          "FROM approval_policy_settings"
        )
        conn.execute("DROP TABLE approval_policy_settings")
        conn.execute("ALTER TABLE approval_policy_settings_new RENAME TO approval_policy_settings")
      # A ledger from before connections has no column for the connection a write came by.
      if "set_by_connection_id" not in {
        str(row["name"]) for row in conn.execute("PRAGMA table_info(approval_policy_settings)")
      }:
        conn.execute("ALTER TABLE approval_policy_settings ADD COLUMN set_by_connection_id TEXT")
      conn.commit()
      outbox_columns = {
        str(row["name"])
        for row in conn.execute(
          "PRAGMA table_info(autonomous_approval_delivery_outbox)"
        ).fetchall()
      }
      if (
        outbox_columns
        != _AUTONOMOUS_APPROVAL_DELIVERY_OUTBOX_COLUMNS
      ):
        raise RuntimeError(
          "autonomous approval delivery outbox schema is not canonical"
        )
      sequence_row = conn.execute(
        """
        SELECT next_value
        FROM autonomous_approval_delivery_sequence
        WHERE sequence_id = 1
        """
      ).fetchone()
      high_water_row = conn.execute(
        """
        SELECT COALESCE(MAX(delivery_sequence), 0) AS high_water
        FROM autonomous_approval_delivery_outbox
        """
      ).fetchone()
      if high_water_row is None:
        raise RuntimeError(
          "autonomous approval delivery sequence query failed"
        )
      high_water = int(high_water_row["high_water"])
      if (
        (high_water > 0 and sequence_row is None)
        or (
          sequence_row is not None
          and int(sequence_row["next_value"]) <= high_water
        )
      ):
        raise RuntimeError(
          "autonomous approval delivery sequence is inconsistent"
        )
      _trusted_utc_now(conn, self._clock_ns)
      columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(approval_requests)").fetchall()}
      vote_columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(approval_votes)").fetchall()}
      if "caller_kind" not in vote_columns:
        conn.execute("ALTER TABLE approval_votes ADD COLUMN caller_kind TEXT")
      if "decider_signed_in" not in vote_columns:
        conn.execute("ALTER TABLE approval_votes ADD COLUMN decider_signed_in INTEGER")
      if "decider_connection_id" not in vote_columns:
        conn.execute("ALTER TABLE approval_votes ADD COLUMN decider_connection_id TEXT")
      for column_name, column_type in (
        ("decider_passkey_credential_id", "TEXT"),
        ("passkey_authenticator_data", "BLOB"),
        ("passkey_client_data_json", "BLOB"),
        ("passkey_signature", "BLOB"),
        ("decision_kind", "TEXT"),
        ("approval_grade", "TEXT"),
        ("decider_sign_in_method", "TEXT"),
        ("decider_signed_in_at", "TEXT"),
        ("decider_surface", "TEXT"),
      ):
        if column_name not in vote_columns:
          conn.execute(
            f"ALTER TABLE approval_votes ADD COLUMN {column_name} {column_type}"
          )
      if "skill" not in columns:
        conn.execute("ALTER TABLE approval_requests ADD COLUMN skill TEXT")
      if "delegation_id" not in columns:
        conn.execute("ALTER TABLE approval_requests ADD COLUMN delegation_id TEXT")
      if "notification_policy" not in columns:
        conn.execute("ALTER TABLE approval_requests ADD COLUMN notification_policy TEXT NOT NULL DEFAULT 'auto'")
      identity_columns = {
        "decider_caller_kind": "TEXT",
        "decider_signed_in": "INTEGER",
        "decider_connection_id": "TEXT",
        "approval_grade": "TEXT",
        "decider_sign_in_method": "TEXT",
        "decider_signed_in_at": "TEXT",
        "decider_surface": "TEXT",
        "decider_passkey_credential_id": "TEXT",
        "passkey_authenticator_data": "BLOB",
        "passkey_client_data_json": "BLOB",
        "passkey_signature": "BLOB",
        "decision_kind": "TEXT",
        "approval_constraint": (
          "TEXT NOT NULL DEFAULT 'legacy_unknown' "
          "CHECK (approval_constraint IN "
          "('standard', 'fresh_human_owner', 'legacy_unknown'))"
        ),
        "required_owner_user_id": "TEXT",
        "identity_source": "TEXT",
        "change_set_id": "TEXT",
        "change_hash": "TEXT",
        "base_vector_hash": "TEXT",
        "reviewed_change_binding_digest": "TEXT",
        "review_reference_json": "TEXT",
        "trade_record_json": "TEXT",
        "execution_semantics_digest": "TEXT",
        "authorization_mode": "TEXT NOT NULL DEFAULT 'HUMAN'",
        "grant_reference": "TEXT",
        "cache_reference": "TEXT",
        "approval_reuse_mode": "TEXT NOT NULL DEFAULT 'legacy'",
        "approval_reuse_key": "TEXT",
        "custody": (
          "TEXT NOT NULL DEFAULT 'not_recorded' "
          "CHECK (custody IN ('binding', 'live', 'delegated', 'settled', 'not_recorded'))"
        ),
        "nonce": "TEXT",
        "producer": "TEXT",
      }
      for column_name, column_type in identity_columns.items():
        if column_name not in columns:
          conn.execute(
            f"ALTER TABLE approval_requests ADD COLUMN {column_name} {column_type}"
          )
      _enforce_vote_caller_kind_columns(conn)
      _enforce_passkey_evidence_columns(conn)
      _prepared_bm.ensure_schema(conn)
      _raw_patch_auth.ensure_schema(conn)
      executable_columns = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(approval_executable_bindings)")
      }
      execution_columns = {
        "execution_state": (
          "TEXT NOT NULL DEFAULT 'unclaimed' "
          "CHECK (execution_state IN ('unclaimed', 'claimed', 'completed', 'cancelled'))"
        ),
        "execution_claim_token": "TEXT",
        "execution_decision_state_version": "INTEGER",
        "execution_result_json": "TEXT",
        "execution_result_digest": "TEXT",
      }
      for column_name, column_type in execution_columns.items():
        if column_name not in executable_columns:
          conn.execute(
            f"ALTER TABLE approval_executable_bindings "
            f"ADD COLUMN {column_name} {column_type}"
          )

  def _insert_request(
    self,
    conn: sqlite3.Connection,
    request: ApprovalRequest,
  ) -> None:
    conn.execute(
      """
          INSERT INTO approval_requests (
            approval_id, tool_call_id, parent_approval_id, approval_chain_id,
            delegation_id, request_id, session_id, run_id, user_id, profile, channel,
            tool_name, tool_class, tool_args_redacted, args_hash, reason,
            blast_radius_summary, state, state_version, requested_at, decided_at,
            expires_at, decider_id, decider_role, decision, decision_reason,
            decider_caller_kind, decider_signed_in, decider_connection_id,
            args_predicate, policy_id, policy_version, policy_bundle_hash,
            persistent_grant_scope, tenant_id, skill,
            notification_policy, approval_constraint, required_owner_user_id,
            identity_source, change_set_id, change_hash,
            base_vector_hash, reviewed_change_binding_digest,
            review_reference_json, trade_record_json, execution_semantics_digest,
            authorization_mode, grant_reference, cache_reference,
            approval_reuse_mode, approval_reuse_key, custody
          ) VALUES (
            :approval_id, :tool_call_id, :parent_approval_id, :approval_chain_id,
            :delegation_id, :request_id, :session_id, :run_id, :user_id, :profile, :channel,
            :tool_name, :tool_class, :tool_args_redacted, :args_hash, :reason,
            :blast_radius_summary, :state, :state_version, :requested_at, :decided_at,
            :expires_at, :decider_id, :decider_role, :decision, :decision_reason,
            :decider_caller_kind, :decider_signed_in, :decider_connection_id,
            :args_predicate, :policy_id, :policy_version, :policy_bundle_hash,
            :persistent_grant_scope, :tenant_id, :skill,
            :notification_policy, :approval_constraint, :required_owner_user_id,
            :identity_source, :change_set_id, :change_hash,
            :base_vector_hash, :reviewed_change_binding_digest,
            :review_reference_json, :trade_record_json, :execution_semantics_digest,
            :authorization_mode, :grant_reference, :cache_reference,
            :approval_reuse_mode, :approval_reuse_key, 'live'
          )
      """,
      self._request_to_row(request),
    )

  async def create(self, request: ApprovalRequest) -> ApprovalRequest:
    request = revalidate_approval_request(request)
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        now_iso = (request.decided_at or request.requested_at).isoformat()
        if request.state in ("expired", "denied"):
          self._insert_request(conn, replace(request, state="pending_user"))
          if request.state == "expired":
            conn.execute(
              """
              INSERT OR IGNORE INTO approval_supersessions (
                predecessor_approval_id, successor_approval_id, cause, published_at
              ) VALUES (?, NULL, 'not_recorded', ?)
              """,
              (request.approval_id, now_iso),
            )
          else:
            conn.execute(
              """
              INSERT OR IGNORE INTO approval_cancellations (
                cancellation_id, approval_id, operation, outcome, request_digest,
                found_state, ended_ask, execution, revoked_grant_ids_json,
                effects_done_at, reason, requested_by, created_at
              ) VALUES (?, ?, 'cancel_undecided', 'applied', ?,
                        'pending_user', 1, NULL, '[]', ?, ?, ?, ?)
              """,
              (
                f"create_denied:{request.approval_id}",
                request.approval_id,
                f"sha256:{hashlib.sha256(request.approval_id.encode('utf-8')).hexdigest()}",
                now_iso,
                request.decision_reason or "denied",
                request.decider_id,
                now_iso,
              ),
            )
          conn.execute(
            "UPDATE approval_requests SET state = ? WHERE approval_id = ?",
            (request.state, request.approval_id),
          )
        else:
          self._insert_request(conn, request)
        conn.commit()
    await self._emit("request_created", request)
    return request

  async def admit_ask(
    self,
    request: ApprovalRequest,
    *,
    target_state: Literal["pending_user", "auto_approved", "auto_denied"],
    nonce: str | None = None,
    expires_at: datetime | None = None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str | None = None,
    binding: Mapping[str, Any] | None = None,
    root_turn: Mapping[str, Any] | None = None,
    producer: str | None = None,
    prepared_business_model_change: _prepared_bm.PreparedBusinessModelChange | None = None,
    raw_patch_payload: bytes | None = None,
  ) -> AdmitAskOutcome:
    """Admit an ask directly into its post-policy state in one SQLite transaction (§3.1/§4.2).

    No `created` draft is ever committed. Re-calling with the same `approval_id` and
    matching identity returns `AlreadyAdmitted` with the first stored nonce; conflicting
    operands return `Refused(approval_id_conflict)`.
    """
    if target_state not in ("pending_user", "auto_approved", "auto_denied"):
      raise ValueError(f"admit_ask target_state cannot be {target_state!r}")
    now = self._utc_now()
    now_text = _dt_to_text(now)
    admitted = replace(
      request,
      state=target_state,
      state_version=0,
      expires_at=expires_at if target_state == "pending_user" else request.expires_at,
      decided_at=now if target_state in ("auto_approved", "auto_denied") else None,
      decider_id=decider_id if target_state in ("auto_approved", "auto_denied") else request.decider_id,
      decider_role=decider_role if target_state in ("auto_approved", "auto_denied") else request.decider_role,
      decision=target_state if target_state in ("auto_approved", "auto_denied") else None,
      decision_reason=decision_reason if decision_reason is not None else request.decision_reason,
    )
    admitted = revalidate_approval_request(admitted)
    custody = "binding" if binding is not None else "live"
    effective_producer = None if custody == "binding" else (producer or self._custody_epoch)
    published_nonce = nonce

    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (admitted.approval_id,),
        ).fetchone()
        if existing_row is not None:
          existing = self._row_to_request(existing_row)
          matches = all((
            existing.tool_call_id == admitted.tool_call_id,
            existing.user_id == admitted.user_id,
            existing.request_id == admitted.request_id,
            existing.args_hash == admitted.args_hash,
            existing.tool_name == admitted.tool_name,
            existing.state == admitted.state,
            existing.decision == admitted.decision,
          ))
          if matches and prepared_business_model_change is not None:
            existing_bm = _prepared_bm.get(
              conn,
              caller_kind=prepared_business_model_change.caller_kind,
              user_scope=prepared_business_model_change.user_scope,
              idempotency_locator=prepared_business_model_change.idempotency_locator,
            )
            matches = (
              existing_bm is not None
              and existing_bm.approval_id == admitted.approval_id
              and existing_bm.prepared_payload_digest == prepared_business_model_change.prepared_payload_digest
              and existing_bm.intent_digest == prepared_business_model_change.intent_digest
              and existing_bm.change_set_id == prepared_business_model_change.change_set_id
              and existing_bm.change_hash == prepared_business_model_change.change_hash
              and existing_bm.base_vector_hash == prepared_business_model_change.base_vector_hash
            )
          if matches and raw_patch_payload is not None:
            existing_raw = _raw_patch_auth.get_prepared(
              conn,
              approval_id=admitted.approval_id,
            )
            expected_raw_digest = f"sha256:{hashlib.sha256(raw_patch_payload).hexdigest()}"
            matches = (
              existing_raw is not None
              and existing_raw.prepared_payload_digest == expected_raw_digest
            )
          if matches and binding is not None:
            b_row = conn.execute(
              """
              SELECT job_id, tenant_storage_id, tool_call_id, tool_name
              FROM approval_executable_bindings
              WHERE approval_id = ?
              """,
              (admitted.approval_id,),
            ).fetchone()
            matches = (
              b_row is not None
              and str(b_row["job_id"]) == str(binding["job_id"])
              and str(b_row["tenant_storage_id"]) == str(binding["tenant_storage_id"])
              and str(b_row["tool_call_id"]) == str(binding["tool_call_id"])
              and str(b_row["tool_name"]) == str(binding["tool_name"])
            )
          stored_nonce = existing_row["nonce"]
          conn.commit()
          if not matches:
            return AdmitAskOutcome(status="refused", refusal_code="approval_id_conflict")
          return AdmitAskOutcome(status="already_admitted", request=existing, nonce=stored_nonce)

        expired_predecessor: ApprovalRequest | None = None
        self._insert_request(conn, admitted)
        if raw_patch_payload is not None:
          _raw_patch_auth.bind_prepared(
            conn,
            approval_id=admitted.approval_id,
            prepared_payload=raw_patch_payload,
          )
        if prepared_business_model_change is not None:
          existing_prepared = _prepared_bm.get(
            conn,
            caller_kind=prepared_business_model_change.caller_kind,
            user_scope=prepared_business_model_change.user_scope,
            idempotency_locator=prepared_business_model_change.idempotency_locator,
          )
          normalized_record = replace(
            prepared_business_model_change,
            created_at=admitted.requested_at.astimezone(UTC).isoformat(),
            expires_at=(
              admitted.expires_at.astimezone(UTC).isoformat()
              if admitted.expires_at is not None
              else None
            ),
            approval_id=admitted.approval_id,
            approval_chain_id=admitted.approval_chain_id,
          )
          if (
            existing_prepared is not None
            and existing_prepared.lifecycle
            is _prepared_bm.PreparedBusinessModelLifecycle.PENDING
            and existing_prepared.approval_id != admitted.approval_id
          ):
            claimed_or_completed = conn.execute(
              """
              SELECT 1 FROM approval_executable_bindings
              WHERE approval_id = ? AND execution_state IN ('claimed', 'completed')
              """,
              (existing_prepared.approval_id,),
            ).fetchone()
            if claimed_or_completed is not None:
              raise _prepared_bm.PreparedBusinessModelError(
                "idempotency locator is already bound to contradictory intent"
              )
          _stored_record, replaced_or_created = _prepared_bm.insert_or_verify(
            conn,
            normalized_record,
          )
          if (
            replaced_or_created
            and existing_prepared is not None
            and existing_prepared.approval_id != admitted.approval_id
          ):
            conn.execute(
              """
              DELETE FROM approval_executable_bindings
              WHERE approval_id = ? AND execution_state IN ('unclaimed', 'cancelled')
              """,
              (existing_prepared.approval_id,),
            )
            predecessor_row = conn.execute(
              "SELECT * FROM approval_requests WHERE approval_id = ?",
              (existing_prepared.approval_id,),
            ).fetchone()
            if predecessor_row is not None:
              predecessor = self._row_to_request(predecessor_row)
              if predecessor.state in {"approved", "auto_approved"}:
                raise _prepared_bm.PreparedBusinessModelError(
                  "idempotency locator is already bound to contradictory intent"
                )
              if predecessor.state in {"created", "pending_user"}:
                expired_predecessor = replace(
                  predecessor,
                  state="expired",
                  state_version=predecessor.state_version + 1,
                  decided_at=admitted.requested_at.astimezone(UTC),
                  decision="expired",
                  decision_reason=f"superseded by {admitted.approval_id}",
                )
                conn.execute(
                  """
                  INSERT OR IGNORE INTO approval_supersessions (
                    predecessor_approval_id, successor_approval_id, cause, published_at
                  ) VALUES (?, ?, 'prepared_plan', ?)
                  """,
                  (
                    predecessor.approval_id,
                    admitted.approval_id,
                    _dt_to_text(admitted.requested_at.astimezone(UTC)),
                  ),
                )
                self._write_request_transition_locked(conn, expired_predecessor)
        if target_state == "pending_user" and binding is not None:
          if not published_nonce:
            raise ValueError("pending_user ask with binding requires a nonce")
          payload = _executable_binding_payload(
            approval_id=admitted.approval_id,
            job_id=str(binding["job_id"]),
            tool_call_id=str(binding["tool_call_id"]),
            nonce=published_nonce,
            tenant_storage_id=str(binding["tenant_storage_id"]),
            tool_name=str(binding["tool_name"]),
            prepared_call=binding["prepared_call"],
            dispatch_context=binding["dispatch_context"],
            credential_generation_ref=binding.get("credential_generation_ref"),
          )
          published_nonce, _expired = self._park_executable_binding_locked(
            conn, payload, policy_generation_ref=None,
          )
        if target_state == "pending_user" and root_turn is not None and published_nonce:
          self._link_root_turn_executable_binding_locked(
            conn,
            approval_id=admitted.approval_id,
            job_id=str(root_turn["job_id"]),
            turn_id=str(root_turn["turn_id"]),
            tool_call_id=admitted.tool_call_id,
            nonce=published_nonce,
            tenant_storage_id=str(root_turn["tenant_storage_id"]),
          )
        conn.execute(
          "UPDATE approval_requests SET custody = ?, nonce = ?, producer = ? WHERE approval_id = ?",
          (custody, published_nonce if target_state == "pending_user" else None, effective_producer, admitted.approval_id),
        )
        if target_state == "pending_user":
          self._insert_notification_row(
            conn,
            approval_id=admitted.approval_id,
            channel="",
            destination="",
            state="owed",
            message="",
            now_text=now_text,
          )
        conn.commit()
    await self._emit(self._event_type_for_state(target_state), admitted)
    if expired_predecessor is not None:
      await self._emit(
        self._event_type_for_state(expired_predecessor.state),
        expired_predecessor,
      )
    return AdmitAskOutcome(
      status="admitted",
      request=admitted,
      nonce=published_nonce if target_state == "pending_user" else None,
    )

  async def admit_delegated_ask(
    self,
    request: ApprovalRequest,
    *,
    binding: Mapping[str, Any] | None = None,
  ) -> AdmitAskOutcome:
    """Admit a child run's delegated ask as `pending_user` + binding in one transaction (§3.1).

    Sets `custody = 'delegated'` and writes NO `owed` notification outbox row.
    """
    admitted = revalidate_approval_request(replace(request, state="pending_user", state_version=0))
    published_nonce = str(binding["nonce"]) if binding is not None and binding.get("nonce") else None
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (admitted.approval_id,),
        ).fetchone()
        if existing_row is not None:
          existing = self._row_to_request(existing_row)
          matches = all((
            existing.tool_call_id == admitted.tool_call_id,
            existing.user_id == admitted.user_id,
            existing.request_id == admitted.request_id,
            existing.args_hash == admitted.args_hash,
            existing.tool_name == admitted.tool_name,
            existing.state == admitted.state,
            existing.decision == admitted.decision,
          ))
          if matches and binding is not None:
            b_row = conn.execute(
              """
              SELECT job_id, tenant_storage_id, tool_call_id, tool_name
              FROM approval_executable_bindings
              WHERE approval_id = ?
              """,
              (admitted.approval_id,),
            ).fetchone()
            matches = (
              b_row is not None
              and str(b_row["job_id"]) == str(binding["job_id"])
              and str(b_row["tenant_storage_id"]) == str(binding["tenant_storage_id"])
              and str(b_row["tool_call_id"]) == str(binding["tool_call_id"])
              and str(b_row["tool_name"]) == str(binding["tool_name"])
            )
          stored_nonce = existing_row["nonce"]
          conn.commit()
          if not matches:
            return AdmitAskOutcome(status="refused", refusal_code="approval_id_conflict")
          return AdmitAskOutcome(status="already_admitted", request=existing, nonce=stored_nonce)

        self._insert_request(conn, admitted)
        if binding is not None:
          if not published_nonce:
            raise ValueError("delegated ask binding requires a nonce")
          payload = _executable_binding_payload(
            approval_id=admitted.approval_id,
            job_id=str(binding["job_id"]),
            tool_call_id=str(binding["tool_call_id"]),
            nonce=published_nonce,
            tenant_storage_id=str(binding["tenant_storage_id"]),
            tool_name=str(binding["tool_name"]),
            prepared_call=binding["prepared_call"],
            dispatch_context=binding["dispatch_context"],
            credential_generation_ref=binding.get("credential_generation_ref"),
          )
          published_nonce, _expired = self._park_executable_binding_locked(
            conn, payload, policy_generation_ref=None,
          )
        conn.execute(
          "UPDATE approval_requests SET custody = 'delegated', nonce = ?, producer = NULL WHERE approval_id = ?",
          (published_nonce, admitted.approval_id),
        )
        conn.commit()
    await self._emit("user_hold_started", admitted)
    return AdmitAskOutcome(status="admitted", request=admitted, nonce=published_nonce)

  async def admit_owner_settled(
    self,
    request: ApprovalRequest,
    *,
    vote: ApprovalVote,
    delivery: Mapping[str, Any],
    prepared_payload: bytes | None = None,
  ) -> AdmitAskOutcome:
    """Admit an owner-settled ask directly as `approved` with its vote, raw-patch bytes, and delivery row in one transaction (§3.1).

    Sets `custody = 'settled'`, never passes through `pending_user`, and writes NO `owed` notification row.
    """
    if vote.approval_id != request.approval_id or vote.decision != "approved":
      raise ValueError("admit_owner_settled requires an approved vote for the same approval_id")
    normalized_delivery = _normalize_autonomous_approval_delivery_context(delivery)
    effective_grade = derive_approval_grade(
      approved=True,
      decider_signed_in=bool(vote.decider_signed_in),
      decider_sign_in_method=vote.decider_sign_in_method,
      passkey_verified=False,
      decider_connection_id=vote.decider_connection_id,
    )
    admitted = revalidate_approval_request(
      replace(
        request,
        state="approved",
        state_version=0,
        decided_at=vote.decided_at,
        decider_id=vote.decider_id,
        decider_role=vote.decider_role,
        decider_caller_kind=vote.caller_kind,
        decider_signed_in=vote.decider_signed_in,
        decider_connection_id=vote.decider_connection_id,
        approval_grade=effective_grade,
        decider_sign_in_method=vote.decider_sign_in_method,
        decider_signed_in_at=vote.decider_signed_in_at,
        decider_surface=vote.decider_surface,
        decision="approved",
        decision_reason=vote.decision_reason,
      )
    )
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (admitted.approval_id,),
        ).fetchone()
        if existing_row is not None:
          existing = self._row_to_request(existing_row)
          matches = (
            existing.tool_call_id == admitted.tool_call_id
            and existing.user_id == admitted.user_id
            and existing.state == "approved"
          )
          if matches and prepared_payload is not None:
            existing_raw = _raw_patch_auth.get_prepared(
              conn,
              approval_id=admitted.approval_id,
            )
            expected_raw_digest = f"sha256:{hashlib.sha256(prepared_payload).hexdigest()}"
            matches = (
              existing_raw is not None
              and existing_raw.prepared_payload_digest == expected_raw_digest
            )
          conn.commit()
          if not matches:
            return AdmitAskOutcome(status="refused", refusal_code="approval_id_conflict")
          return AdmitAskOutcome(status="already_admitted", request=existing)

        self._insert_request(conn, admitted)
        conn.execute(
          "UPDATE approval_requests SET custody = 'settled', nonce = NULL, producer = NULL WHERE approval_id = ?",
          (admitted.approval_id,),
        )
        if prepared_payload is not None:
          _raw_patch_auth.bind_prepared(
            conn,
            approval_id=admitted.approval_id,
            prepared_payload=prepared_payload,
          )
        conn.execute(
          """
          INSERT INTO approval_votes (
            vote_id, approval_id, decider_id, decider_role, decision,
            decision_reason, decided_at, caller_kind, decider_signed_in,
            decider_connection_id, approval_grade, decider_sign_in_method,
            decider_signed_in_at, decider_surface, decider_passkey_credential_id,
            passkey_authenticator_data, passkey_client_data_json,
            passkey_signature, decision_kind
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL)
          """,
          (
            vote.vote_id, vote.approval_id, vote.decider_id, vote.decider_role,
            vote.decision, vote.decision_reason, _dt_to_text(vote.decided_at),
            vote.caller_kind,
            None if vote.decider_signed_in is None else int(vote.decider_signed_in),
            vote.decider_connection_id, effective_grade, vote.decider_sign_in_method,
            vote.decider_signed_in_at, vote.decider_surface,
          ),
        )
        _insert_autonomous_approval_delivery_in_transaction(
          conn,
          clock_ns=self._clock_ns,
          request=admitted,
          delivery=normalized_delivery,
          approved=True,
          vote=vote,
        )
        conn.commit()
    if callable(getattr(self._audit_emitter, "emit_audit_for_lifecycle_event", None)):
      await self.ensure_autonomous_approval_delivery_audited(
        admitted.approval_id,
        tool_call_id=normalized_delivery["tool_call_id"],
        nonce=normalized_delivery["nonce"],
      )
    return AdmitAskOutcome(status="admitted", request=admitted)

  async def resume_parked_ask(
    self,
    approval_id: str,
    *,
    expected_state_version: int,
    binding: Mapping[str, Any] | None = None,
  ) -> ResumeParkedAskOutcome:
    """Present a parked ask again without re-running policy (§3.1/§4.2 Open Point 2).

    When ``binding`` is supplied, captures/updates the executable binding inside the same
    version-guarded SQLite transaction so resume and binding capture never split across two
    transactions.
    """
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if row is None:
          conn.rollback()
          raise KeyError(f"approval request not found: {approval_id}")
        current = self._row_to_request(row)
        if current.state != "pending_user" or current.state_version != expected_state_version:
          conn.commit()
          return ResumeParkedAskOutcome(
            status="lost", found_state=current.state, request=current, nonce=row["nonce"],
          )
        stored_nonce = row["nonce"]
        if stored_nonce is None:
          b_row = conn.execute(
            "SELECT nonce FROM approval_executable_bindings WHERE approval_id = ?",
            (approval_id,),
          ).fetchone()
          stored_nonce = b_row["nonce"] if b_row is not None else None
        if binding is not None:
          binding_nonce = str(stored_nonce or binding.get("nonce") or "").strip()
          if not binding_nonce:
            conn.rollback()
            raise ValueError("resumed parked ask binding requires a nonce")
          payload = _executable_binding_payload(
            approval_id=approval_id,
            job_id=str(binding["job_id"]),
            tool_call_id=str(binding["tool_call_id"]),
            nonce=binding_nonce,
            tenant_storage_id=str(binding["tenant_storage_id"]),
            tool_name=str(binding["tool_name"]),
            prepared_call=binding["prepared_call"],
            dispatch_context=binding["dispatch_context"],
            credential_generation_ref=binding.get("credential_generation_ref"),
          )
          published_nonce, _expired = self._park_executable_binding_locked(
            conn,
            payload,
            policy_generation_ref=None,
            expected_state_version=expected_state_version,
          )
          stored_nonce = published_nonce
        conn.commit()
    return ResumeParkedAskOutcome(
      status="resumed", found_state=current.state, request=current, nonce=stored_nonce,
    )

  async def create_raw_patch_authorization(
    self,
    request: ApprovalRequest,
    *,
    prepared_payload: bytes,
  ) -> ApprovalRequest:
    """Atomically create an approval and bind its exact reviewed patch bytes."""

    request = revalidate_approval_request(request)
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._insert_request(conn, request)
        _raw_patch_auth.bind_prepared(
          conn,
          approval_id=request.approval_id,
          prepared_payload=prepared_payload,
        )
        conn.commit()
    await self._emit("request_created", request)
    return request

  async def create_or_get_by_approval_id(
    self,
    request: ApprovalRequest,
  ) -> tuple[ApprovalRequest, bool]:
    """Write a delivered ask once; a redelivery of the same ask returns its row.

    An ask is found by its own approval id, never by the provider's tool call
    id, which repeats across turns, runs and users (a provider that sends no id
    gets one made from the call's place in its turn). A stored row with that
    approval id whose identity or operands differ from the request is refused,
    never handed to it.
    """

    request = revalidate_approval_request(request)
    created = False
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (request.approval_id,),
        ).fetchone()
        if row is None:
          self._insert_request(conn, request)
          stored = request
          created = True
        else:
          stored = self._row_to_request_with_projection(row)
          differing = [
            name for name in _DELIVERED_ASK_IDENTITY_FIELDS
            if getattr(stored, name) != getattr(request, name)
          ]
          if differing:
            raise ValueError(
              "approval request conflicts with the stored ask of its approval id: "
              + ", ".join(differing)
            )
        conn.commit()
    if created:
      await self._emit("request_created", stored)
    return stored, created

  async def create_or_get_with_prepared_business_model_change(
    self,
    request: ApprovalRequest,
    record: _prepared_bm.PreparedBusinessModelChange,
  ) -> tuple[
    ApprovalRequest,
    _prepared_bm.PreparedBusinessModelChange,
    bool,
  ]:
    """Atomically bind one approval request to its immutable prepared plan."""

    request = revalidate_approval_request(request)
    created = False
    expired_predecessor: ApprovalRequest | None = None
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
          row = conn.execute(
            "SELECT * FROM approval_requests WHERE approval_id = ?",
            (request.approval_id,),
          ).fetchone()
          if row is None:
            self._insert_request(conn, request)
            stored_request = request
            created = True
          else:
            stored_request = self._row_to_request_with_projection(row)
            if any(
              getattr(stored_request, name) != getattr(request, name)
              for name in _DELIVERED_ASK_IDENTITY_FIELDS
            ):
              raise _prepared_bm.PreparedBusinessModelError(
                "approval id conflicts with prepared BusinessModel intent"
              )
          existing_prepared = _prepared_bm.get(
            conn,
            caller_kind=record.caller_kind,
            user_scope=record.user_scope,
            idempotency_locator=record.idempotency_locator,
          )
          normalized_record = replace(
            record,
            created_at=stored_request.requested_at.astimezone(UTC).isoformat(),
            expires_at=(
              stored_request.expires_at.astimezone(UTC).isoformat()
              if stored_request.expires_at is not None
              else None
            ),
            approval_id=stored_request.approval_id,
            approval_chain_id=stored_request.approval_chain_id,
          )
          if (
            existing_prepared is not None
            and existing_prepared.lifecycle
            is _prepared_bm.PreparedBusinessModelLifecycle.PENDING
            and existing_prepared.approval_id != stored_request.approval_id
          ):
            claimed_or_completed = conn.execute(
              """
              SELECT 1 FROM approval_executable_bindings
              WHERE approval_id = ? AND execution_state IN ('claimed', 'completed')
              """,
              (existing_prepared.approval_id,),
            ).fetchone()
            if claimed_or_completed is not None:
              raise _prepared_bm.PreparedBusinessModelError(
                "idempotency locator is already bound to contradictory intent"
              )
          stored_record, replaced_or_created = _prepared_bm.insert_or_verify(
            conn,
            normalized_record,
          )
          if (
            replaced_or_created
            and existing_prepared is not None
            and existing_prepared.approval_id != stored_request.approval_id
          ):
            conn.execute(
              """
              DELETE FROM approval_executable_bindings
              WHERE approval_id = ? AND execution_state IN ('unclaimed', 'cancelled')
              """,
              (existing_prepared.approval_id,),
            )
            predecessor_row = conn.execute(
              "SELECT * FROM approval_requests WHERE approval_id = ?",
              (existing_prepared.approval_id,),
            ).fetchone()
            if predecessor_row is not None:
              predecessor = self._row_to_request(predecessor_row)
              if predecessor.state in {"approved", "auto_approved"}:
                raise _prepared_bm.PreparedBusinessModelError(
                  "idempotency locator is already bound to contradictory intent"
                )
              if predecessor.state in {"created", "pending_user"}:
                expired_predecessor = replace(
                  predecessor,
                  state="expired",
                  state_version=predecessor.state_version + 1,
                  decided_at=stored_request.requested_at.astimezone(UTC),
                  decision="expired",
                  decision_reason=f"superseded by {stored_request.approval_id}",
                )
                conn.execute(
                  """
                  INSERT OR IGNORE INTO approval_supersessions (
                    predecessor_approval_id, successor_approval_id, cause, published_at
                  ) VALUES (?, ?, 'prepared_plan', ?)
                  """,
                  (predecessor.approval_id, stored_request.approval_id, _dt_to_text(stored_request.requested_at.astimezone(UTC))),
                )
                self._write_request_transition_locked(conn, expired_predecessor)
          conn.commit()
        except BaseException:
          conn.rollback()
          raise
    if created:
      await self._emit("request_created", stored_request)
    if expired_predecessor is not None:
      await self._emit(
        self._event_type_for_state(expired_predecessor.state),
        expired_predecessor,
      )
    return stored_request, stored_record, created

  async def record_policy_generation(
    self,
    *,
    policy_id: str,
    policy_version: str,
    policy_bundle_hash: str,
    make_current: bool = True,
  ) -> PolicyGeneration:
    """Record the existing policy tuple; assembly, not an approver, advances it."""
    identity = {
      "policy_id": policy_id,
      "policy_version": policy_version,
      "policy_bundle_hash": policy_bundle_hash,
    }
    generation = PolicyGeneration(
      generation_ref="approval-policy:" + _root_turn_snapshot_digest(identity),
      **identity,
    )
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
          """
          INSERT INTO approval_policy_generations (
            generation_ref, policy_id, policy_version, policy_bundle_hash
          ) VALUES (:generation_ref, :policy_id, :policy_version, :policy_bundle_hash)
          ON CONFLICT(generation_ref) DO NOTHING
          """,
          {**identity, "generation_ref": generation.generation_ref},
        )
        row = conn.execute(
          "SELECT * FROM approval_policy_generations WHERE generation_ref = ?",
          (generation.generation_ref,),
        ).fetchone()
        if row is None or any(row[key] != value for key, value in identity.items()):
          raise RootTurnRecordError("snapshot_mismatch")
        if make_current:
          conn.execute(
            "UPDATE approval_policy_generations SET is_current = 0 WHERE is_current = 1"
          )
          conn.execute(
            "UPDATE approval_policy_generations SET is_current = 1 WHERE generation_ref = ?",
            (generation.generation_ref,),
          )
        conn.commit()
    return generation

  async def read_policy_generation(
    self,
    *,
    generation_ref: str,
  ) -> PolicyGeneration | None:
    """Resolve an exact retained generation independently of the current pointer."""
    async with self._lock:
      with self._connection() as conn:
        row = conn.execute(
          """
          SELECT generation_ref, policy_id, policy_version, policy_bundle_hash
          FROM approval_policy_generations WHERE generation_ref = ?
          """,
          (generation_ref,),
        ).fetchone()
    return PolicyGeneration(**dict(row)) if row is not None else None

  async def current_policy_generation(self) -> PolicyGeneration | None:
    async with self._lock:
      with self._connection() as conn:
        row = conn.execute(
          """
          SELECT generation_ref, policy_id, policy_version, policy_bundle_hash
          FROM approval_policy_generations WHERE is_current = 1
          """
        ).fetchone()
    return PolicyGeneration(**dict(row)) if row is not None else None

  async def record_root_turn(
    self,
    *,
    job_id: str,
    turn_id: str,
    tenant_storage_id: str,
    capability_bind: Mapping[str, object],
    credential_generation_ref: str | None,
    effective_grant: Mapping[str, object],
    research_binding: Mapping[str, object] | None,
    selection_snapshot: Mapping[str, object],
    approval_route_kind: str,
    selection_provenance: Mapping[str, object] | None = None,
    policy_generation_ref: str,
    created_at: datetime | None = None,
  ) -> None:
    """Retain original root authority; an identical replay leaves it unchanged.

    The launch producer supplies the secret-free CapabilityBind and the existing
    canonical policy generation reference. Parked call refs attach separately,
    since their identities do not exist when the root launches.
    """
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._record_root_turn_locked(
          conn,
          job_id=job_id,
          turn_id=turn_id,
          tenant_storage_id=tenant_storage_id,
          capability_bind=capability_bind,
          credential_generation_ref=credential_generation_ref,
          effective_grant=effective_grant,
          research_binding=research_binding,
          selection_snapshot=selection_snapshot,
          selection_provenance=selection_provenance,
          approval_route_kind=approval_route_kind,
          policy_generation_ref=policy_generation_ref,
          created_at=created_at,
        )
        conn.commit()

  def _record_root_turn_locked(
    self,
    conn: sqlite3.Connection,
    *,
    job_id: str,
    turn_id: str,
    tenant_storage_id: str,
    capability_bind: Mapping[str, object],
    credential_generation_ref: str | None,
    effective_grant: Mapping[str, object],
    research_binding: Mapping[str, object] | None,
    selection_snapshot: Mapping[str, object],
    selection_provenance: Mapping[str, object] | None,
    approval_route_kind: str,
    policy_generation_ref: str,
    created_at: datetime | None,
  ) -> None:
    snapshot: dict[str, Any] = {
      "job_id": job_id,
      "turn_id": turn_id,
      "tenant_storage_id": tenant_storage_id,
      "credential_generation_ref": credential_generation_ref,
      "approval_route_kind": approval_route_kind,
      "policy_generation_ref": policy_generation_ref,
    }
    try:
      snapshot.update(
        capability_bind_json=_rows.identity_json_dumps(dict(capability_bind)),
        effective_grant_json=_rows.identity_json_dumps(dict(effective_grant)),
        research_binding_json=_rows.identity_json_dumps(
          dict(research_binding) if research_binding is not None else None
        ),
        selection_snapshot_json=_rows.identity_json_dumps(dict(selection_snapshot)),
        selection_provenance_json=_rows.identity_json_dumps(
          dict(selection_provenance) if selection_provenance is not None else None
        ),
      )
    except (TypeError, ValueError):
      raise RootTurnRecordError("snapshot_mismatch") from None
    snapshot["grant_digest"] = _root_turn_snapshot_digest({
      "effective_grant_json": snapshot["effective_grant_json"],
    })
    existing = conn.execute(
      "SELECT * FROM approval_root_turns WHERE job_id = ? AND turn_id = ?",
      (job_id, turn_id),
    ).fetchone()
    if existing is not None:
      if existing["tenant_storage_id"] != tenant_storage_id:
        raise RootTurnRecordError("tenant_mismatch")
      snapshot["created_at"] = (
        _dt_to_text(created_at) if created_at is not None
        else existing["created_at"]
      )
      if (
        any(existing[key] != value for key, value in snapshot.items())
        or existing["snapshot_digest"] != _root_turn_snapshot_digest(snapshot)
      ):
        raise RootTurnRecordError("snapshot_mismatch")
      return
    snapshot["created_at"] = _dt_to_text(created_at or self._utc_now())
    conn.execute(
      """
      INSERT INTO approval_root_turns (
        job_id, turn_id, tenant_storage_id, capability_bind_json,
        credential_generation_ref, effective_grant_json,
        grant_digest, research_binding_json, selection_snapshot_json, selection_provenance_json,
        approval_route_kind, policy_generation_ref, created_at, snapshot_digest
      ) VALUES (
        :job_id, :turn_id, :tenant_storage_id, :capability_bind_json,
        :credential_generation_ref, :effective_grant_json,
        :grant_digest, :research_binding_json, :selection_snapshot_json, :selection_provenance_json,
        :approval_route_kind, :policy_generation_ref, :created_at, :snapshot_digest
      )
      """,
      {**snapshot, "snapshot_digest": _root_turn_snapshot_digest(snapshot)},
    )

  async def _read_root_turn_for_executor(
    self,
    *,
    job_id: str,
    turn_id: str,
    tenant_storage_id: str,
  ) -> RootTurnRecord | None:
    """Select private authority only within the executor's original tenant."""
    async with self._lock:
      with self._connection() as conn:
        row = self._read_root_turn_row_locked(
          conn, job_id=job_id, turn_id=turn_id, tenant_storage_id=tenant_storage_id,
        )
    return self._root_turn_record_from_row(row) if row is not None else None

  @staticmethod
  def _read_root_turn_row_locked(
    conn: sqlite3.Connection,
    *,
    job_id: str,
    turn_id: str,
    tenant_storage_id: str,
  ) -> sqlite3.Row | None:
    return conn.execute(
      """
      SELECT * FROM approval_root_turns
      WHERE job_id = ? AND turn_id = ? AND tenant_storage_id = ?
      """,
      (job_id, turn_id, tenant_storage_id),
    ).fetchone()

  @staticmethod
  def _root_turn_record_from_row(row: sqlite3.Row) -> RootTurnRecord:
    snapshot = {
      key: row[key] for key in row.keys()
      if key not in {"snapshot_digest", "executable_refs_json"}
    }
    if row["snapshot_digest"] != _root_turn_snapshot_digest(snapshot):
      raise RootTurnRecordError("snapshot_mismatch")
    try:
      for key in (
        "capability_bind_json", "effective_grant_json",
        "research_binding_json", "selection_snapshot_json", "selection_provenance_json",
      ):
        _rows.identity_json_loads(row[key])
      refs = _rows.identity_json_loads(row["executable_refs_json"])
      created_at = _dt_from_text(row["created_at"])
      if created_at is None:
        raise ValueError("missing creation time")
      executable_refs = tuple(RootTurnExecutableRef(**ref) for ref in refs)
    except (TypeError, ValueError):
      raise RootTurnRecordError("snapshot_mismatch") from None
    return RootTurnRecord(
      **{key: value for key, value in snapshot.items() if key != "created_at"},
      created_at=created_at,
      executable_refs=executable_refs,
    )

  async def link_root_turn_executable_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    turn_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
  ) -> None:
    """Attach call refs before park publication, including SDK calls without capture."""
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._link_root_turn_executable_binding_locked(
          conn, job_id=job_id, turn_id=turn_id, tool_call_id=tool_call_id,
          approval_id=approval_id,
          nonce=nonce, tenant_storage_id=tenant_storage_id,
        )
        conn.commit()

  @staticmethod
  def _link_root_turn_executable_binding_locked(
    conn: sqlite3.Connection,
    *,
    approval_id: str,
    job_id: str,
    turn_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
  ) -> None:
    root = conn.execute(
      """
      SELECT tenant_storage_id, executable_refs_json FROM approval_root_turns
      WHERE job_id = ? AND turn_id = ?
      """,
      (job_id, turn_id),
    ).fetchone()
    if root is None:
      raise RootTurnRecordError("missing_root_turn")
    if root["tenant_storage_id"] != tenant_storage_id:
      raise RootTurnRecordError("tenant_mismatch")
    binding = conn.execute(
      """
      SELECT * FROM approval_executable_bindings WHERE approval_id = ?
      """,
      (approval_id,),
    ).fetchone()
    request = conn.execute(
      "SELECT * FROM approval_requests WHERE approval_id = ?", (approval_id,),
    ).fetchone()
    if request is None:
      raise ApprovalExecutableBindingError("missing_binding")
    if request["user_id"] != tenant_storage_id:
      raise ApprovalExecutableBindingError("tenant_mismatch")
    if request["tool_call_id"] != tool_call_id:
      raise ApprovalExecutableBindingError("call_identity_mismatch")
    if binding is None:
      if request["session_id"] != job_id:
        raise ApprovalExecutableBindingError("call_identity_mismatch")
    else:
      if binding["tenant_storage_id"] != tenant_storage_id:
        raise ApprovalExecutableBindingError("tenant_mismatch")
      if binding["job_id"] != job_id or binding["tool_call_id"] != tool_call_id:
        raise ApprovalExecutableBindingError("call_identity_mismatch")
      if binding["nonce"] != nonce:
        raise ApprovalExecutableBindingError("nonce_mismatch")
    collision = conn.execute(
      """
      SELECT 1 FROM approval_executable_bindings
        WHERE nonce = ? AND approval_id != ?
      UNION ALL
      SELECT 1 FROM approval_root_turns AS root, json_each(root.executable_refs_json) AS ref
        WHERE json_extract(ref.value, '$.nonce') = ?
          AND json_extract(ref.value, '$.approval_id') IS NOT ?
      LIMIT 1
      """,
      (nonce, approval_id, nonce, approval_id),
    ).fetchone()
    if collision is not None:
      raise ApprovalExecutableBindingError("ambiguous_nonce")
    # An ask belongs to exactly one root turn.
    linked = conn.execute(
      """
      SELECT root.turn_id FROM approval_root_turns AS root,
        json_each(root.executable_refs_json) AS ref
      WHERE json_extract(ref.value, '$.approval_id') = ?
      """,
      (approval_id,),
    ).fetchall()
    if any(row["turn_id"] != turn_id for row in linked):
      raise RootTurnRecordError("turn_link_mismatch")
    ref = {"approval_id": approval_id, "tool_call_id": tool_call_id, "nonce": nonce}
    refs = _rows.identity_json_loads(root["executable_refs_json"])
    held = [item for item in refs if item.get("approval_id") == approval_id]
    if held and held != [ref]:
      raise RootTurnRecordError("turn_link_mismatch")
    if not held:
      refs.append(ref)
      conn.execute(
        """
        UPDATE approval_root_turns SET executable_refs_json = ?
        WHERE job_id = ? AND turn_id = ?
        """,
        (_rows.identity_json_dumps(refs), job_id, turn_id),
      )

  async def locate_request(
    self,
    *,
    approval_id: str,
    tenant_storage_id: str,
  ) -> ApprovalRequestLocator | None:
    """Locate an original request within its authenticated storage tenant.

    A binding identifies a child job independently of its owning session. Without
    capture, only a linked root turn can identify a job; an unlinked request stays
    not_restorable with no invented job. Voting and private restoration retain
    their existing nonce and authority checks.
    """
    async with self._lock:
      with self._connection() as conn:
        row = self._locate_request_locked(
          conn, approval_id=approval_id, tenant_storage_id=tenant_storage_id,
        )
    return self._request_locator_from_row(row) if row is not None else None

  async def list_parked_requests(self, tenant_storage_id: str) -> list[ApprovalRequest]:
    """List a tenant's parked requests: `pending_user` with an unclaimed binding.

    A parked request outlives its live session, so the owner finds it here and
    decides it by approval_id. Pure read; the projection never carries the
    binding's nonce or prepared operands.
    """
    with self._connection() as conn:
      rows = conn.execute(
        """
        SELECT request.* FROM approval_requests AS request
        JOIN approval_executable_bindings AS binding
          ON binding.approval_id = request.approval_id
        WHERE binding.tenant_storage_id = ?
          AND binding.execution_state = 'unclaimed'
          AND request.state = 'pending_user'
        ORDER BY request.requested_at, request.approval_id
        """,
        (tenant_storage_id,),
      ).fetchall()
    return [self._row_to_request_with_projection(row) for row in rows]

  async def list_pending_requests_for_run(
    self, *, user_id: str, request_id: str, run_id: str, session_id: str,
  ) -> list[ApprovalRequest]:
    """One run's still-pending requests, by the rows' own identity columns.

    The rows are the fact; a run's event log is a projection of them and can
    miss one. Pure read: closing a row is `terminalize_pending_for_cancellation`.
    """
    with self._connection() as conn:
      rows = conn.execute(
        """
        SELECT * FROM approval_requests
        WHERE state = 'pending_user'
          AND user_id = ? AND request_id = ? AND run_id = ? AND session_id = ?
        ORDER BY requested_at, approval_id
        """,
        (user_id, request_id, run_id, session_id),
      ).fetchall()
    return [self._row_to_request(row) for row in rows]

  async def list_unacknowledged_approved_requests_for_run(
    self, *, user_id: str, request_id: str, run_id: str, session_id: str,
  ) -> list[ApprovalRequest]:
    """Approved, unacknowledged and unclaimed requests owned by one run."""
    with self._connection() as conn:
      rows = conn.execute(
        """
        SELECT request.* FROM approval_requests AS request
        LEFT JOIN autonomous_approval_delivery_outbox AS outbox
          ON outbox.approval_id = request.approval_id
        LEFT JOIN approval_executable_bindings AS binding
          ON binding.approval_id = request.approval_id
        WHERE request.state = 'approved'
          AND request.user_id = ? AND request.request_id = ?
          AND request.run_id = ? AND request.session_id = ?
          AND COALESCE(outbox.state, '') != 'acknowledged'
          AND COALESCE(binding.execution_state, 'unclaimed') = 'unclaimed'
        ORDER BY request.requested_at, request.approval_id
        """,
        (user_id, request_id, run_id, session_id),
      ).fetchall()
    return [self._row_to_request(row) for row in rows]

  async def list_pending_run_identities_for_owner(
    self, *, user_id: str,
  ) -> set[tuple[str, str, str]]:
    """Distinct `(request_id, run_id, session_id)` for one owner's open or unacknowledged-approved asks.

    Used by startup reconciliation so ended-run close queries once per owner
    rather than once per historical ended run, without weakening owner isolation.
    """
    with self._connection() as conn:
      rows = conn.execute(
        """
        SELECT DISTINCT request.request_id, request.run_id, request.session_id
        FROM approval_requests AS request
        LEFT JOIN autonomous_approval_delivery_outbox AS outbox
          ON outbox.approval_id = request.approval_id
        LEFT JOIN approval_executable_bindings AS binding
          ON binding.approval_id = request.approval_id
        WHERE request.user_id = ?
          AND request.run_id IS NOT NULL
          AND request.session_id IS NOT NULL
          AND (
            request.state = 'pending_user'
            OR (
              request.state = 'approved'
              AND COALESCE(outbox.state, '') != 'acknowledged'
              AND COALESCE(binding.execution_state, 'unclaimed') = 'unclaimed'
            )
          )
        """,
        (user_id,),
      ).fetchall()
    return {
      (str(row["request_id"]), str(row["run_id"]), str(row["session_id"]))
      for row in rows
    }

  async def list_pending_session_approvals(
    self, *, tenant_storage_id: str, session_ids: frozenset[str],
  ) -> list[tuple[ApprovalRequest, str]]:
    if not session_ids:
      return []
    async with self._lock:
      with self._connection() as conn:
        rows = conn.execute(
          _REQUEST_LOCATOR_SELECT + """
          WHERE request.user_id = ?
            AND request.state = 'pending_user'
            AND request.delegation_id IS NULL
            AND request.session_id IN (SELECT value FROM json_each(?))
            AND (binding.approval_id IS NULL OR binding.execution_state = 'unclaimed')
          ORDER BY request.requested_at, request.approval_id
          """,
          (tenant_storage_id, _rows.identity_json_dumps(sorted(session_ids))),
        ).fetchall()
      result: list[tuple[ApprovalRequest, str]] = []
      seen: set[str] = set()
      for row in rows:
        self._checked_locator_row(row)
        nonce = row["original_nonce"]
        if isinstance(nonce, str) and nonce and row["approval_id"] not in seen:
          result.append((self._row_to_request(row), nonce))
          seen.add(row["approval_id"])
      return result

  async def get_approval_policy(self, *, tenant_storage_id: str) -> ApprovalPolicySetting:
    """The tenant's own ``approval_policy``; the packaged default when it has no row."""
    async with self._lock:
      with self._connection() as conn:
        row = conn.execute(
          "SELECT * FROM approval_policy_settings WHERE tenant_storage_id = ?",
          (tenant_storage_id,),
        ).fetchone()
    return (
      _approval_policy_setting_from_row(row)
      if row is not None else ApprovalPolicySetting.packaged_default()
    )

  async def set_approval_policy(
    self,
    *,
    tenant_storage_id: str,
    approval_policy: ApprovalPolicyMode,
    decider_id: str,
    caller_kind: str,
    channel: str | None,
    decider_connection_id: str | None = None,
  ) -> ApprovalPolicySetting:
    """Write the tenant's row for a human caller and audit the change.

    Any caller kind but ``human`` is refused here, whatever door it came
    through; nothing is written. Each write advances ``version``. The row is
    the user's whatever channel they set it from: ``channel`` is recorded as
    a fact of this write and is ``None`` (stored NULL) when the setter's
    session has none; a blank one is refused, never stored.
    """
    mode = parse_approval_policy_mode(approval_policy)
    if caller_kind != "human":
      raise ValueError(
        f"approval_policy is set by a human caller only, got caller kind {caller_kind!r}"
      )
    for name, value in (("tenant_storage_id", tenant_storage_id), ("decider_id", decider_id)):
      if type(value) is not str or not value.strip():
        raise ValueError(f"approval_policy {name} must be a non-empty string")
    if channel is not None and (type(channel) is not str or not channel.strip()):
      raise ValueError("approval_policy channel is a non-empty string or absent")
    parse_decider_connection_id(decider_connection_id, field="decider_connection_id")
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if decider_connection_id is not None:
          # A write is a person's act: the connection it came by is re-checked here, and
          # only a `decides` connection writes the setting.
          self._require_connection_admits(
            conn, risk_user_id=tenant_storage_id, connection_id=decider_connection_id,
            approving=True,
          )
        conn.execute(
          """
          INSERT INTO approval_policy_settings (
            tenant_storage_id, approval_policy, set_at, set_by,
            set_by_caller_kind, set_from_channel, version, set_by_connection_id
          ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
          ON CONFLICT(tenant_storage_id) DO UPDATE SET
            approval_policy = excluded.approval_policy,
            set_at = excluded.set_at,
            set_by = excluded.set_by,
            set_by_caller_kind = excluded.set_by_caller_kind,
            set_from_channel = excluded.set_from_channel,
            set_by_connection_id = excluded.set_by_connection_id,
            version = approval_policy_settings.version + 1
          """,
          (
            tenant_storage_id, mode, _dt_to_text(self._utc_now()), decider_id,
            caller_kind, channel, decider_connection_id,
          ),
        )
        row = conn.execute(
          "SELECT * FROM approval_policy_settings WHERE tenant_storage_id = ?",
          (tenant_storage_id,),
        ).fetchone()
        conn.commit()
    setting = _approval_policy_setting_from_row(row)
    # As a vote: the row commits, then its audit record (`_record_vote`, `_emit`).
    # Once committed, the setting stands even if the external audit sink fails.
    emit = getattr(self._audit_emitter, "emit_approval_policy_set", None)
    if emit is not None:
      try:
        await emit(tenant_storage_id=tenant_storage_id, setting=setting)
      except Exception:
        log.exception(
          "approval_policy post-commit audit emit failed for tenant=%s version=%s",
          tenant_storage_id,
          setting.version,
        )
    return setting

  def _require_connection_admits(
    self, conn: sqlite3.Connection, *, risk_user_id: str, connection_id: str, approving: bool,
  ) -> None:
    """The decision-time check, against the keeper's record when this ledger is one of its own,
    else against this database's."""
    if self._connection_record is not None:
      try:
        self._connection_record.require_connection_admits(
          risk_user_id=risk_user_id, connection_id=connection_id, approving=approving,
        )
      except sqlite3.OperationalError as exc:
        raise classify_approval_store_operational_error(exc) from exc
    else:
      _connections.require_connection_admits(
        conn, risk_user_id=risk_user_id, connection_id=connection_id, approving=approving,
      )

  def _require_local_connection_record(self) -> None:
    if self._connection_record is not None:
      raise RuntimeError("a placed ledger keeps no connections: they are the keeper's own record")

  async def connection_code_mint(
    self, *, tenant_storage_id: str, channel: ConnectionChannel, level: ConnectionLevel,
    created_by_session: str, presence_grant: str | None = None,
  ) -> MintedConnectionCode:
    """Mint the person's one-time connection code; the plaintext leaves only in this answer."""
    self._require_local_connection_record()
    async with self._lock:
      with self._connection() as conn:
        return _connections.code_mint(
          conn, risk_user_id=tenant_storage_id, channel=channel, level=level,
          created_by_session=created_by_session, now=self._utc_now(),
        )

  async def connection_list(self, *, tenant_storage_id: str) -> ConnectionList:
    self._require_local_connection_record()
    async with self._lock:
      with self._connection() as conn:
        return _connections.connection_list(
          conn, risk_user_id=tenant_storage_id, now=self._utc_now(),
        )

  async def connection_set_level(
    self, *, tenant_storage_id: str, connection_id: str, level: ConnectionLevel,
    presence_grant: str | None = None,
  ) -> PersonConnection:
    self._require_local_connection_record()
    async with self._lock:
      with self._connection() as conn:
        return _connections.connection_set_level(
          conn, risk_user_id=tenant_storage_id, connection_id=connection_id, level=level,
        )

  async def connection_revoke(
    self, *, tenant_storage_id: str, connection_id: str, presence_grant: str | None = None,
  ) -> PersonConnection:
    self._require_local_connection_record()
    async with self._lock:
      with self._connection() as conn:
        return _connections.connection_revoke(
          conn, risk_user_id=tenant_storage_id, connection_id=connection_id,
          now=self._utc_now(),
        )

  async def connection_redeem(
    self, *, code: str, channel: ConnectionChannel, subject: str, subject_display: str,
  ) -> PersonConnection:
    """Spend a code from its channel: the connection is made for the code's person only."""
    self._require_local_connection_record()
    async with self._lock:
      with self._connection() as conn:
        return _connections.connection_redeem(
          conn, code=code, channel=channel, subject=subject,
          subject_display=subject_display, now=self._utc_now(),
        )

  async def connection_redeem_for_person(
    self, *, tenant_storage_id: str, code: str, channel: ConnectionChannel, subject: str,
    subject_display: str,
  ) -> PersonConnection:
    """Spend a code on an authenticated channel (`cli`), requiring the code's person to match."""
    self._require_local_connection_record()
    async with self._lock:
      with self._connection() as conn:
        return _connections.connection_redeem_for_person(
          conn, risk_user_id=tenant_storage_id, code=code, channel=channel,
          subject=subject, subject_display=subject_display, now=self._utc_now(),
        )

  async def connection_verify(
    self, *, tenant_storage_id: str, channel: ConnectionChannel, subject: str,
  ) -> PersonConnection | None:
    """Return the person's live connection for `(channel, subject)`, or None if absent or revoked."""
    self._require_local_connection_record()
    async with self._lock:
      with self._connection() as conn:
        return _connections.connection_verify(
          conn, risk_user_id=tenant_storage_id, channel=channel, subject=subject,
        )

  def _require_local_passkey_registry(self) -> PasskeyRegistryStore:
    registry = self.passkey_registry
    if registry is None:
      registry = self._resolve_passkey_registry(keeper_registry=None, keeper_rp_config=None)
    if registry is None:
      raise ApprovalLedgerUnavailable("passkey_subsystem_unavailable")
    return registry

  @staticmethod
  def serialize_registered_passkey(key: RegisteredPasskey, *, now: datetime) -> dict[str, Any]:
    now_utc = now.astimezone(UTC)
    return {
      "credential_id": key.credential_id,
      "label": key.label,
      "alg": key.alg,
      "transports": list(key.transports),
      "aaguid": key.aaguid,
      "created_at": key.created_at.astimezone(UTC).isoformat(),
      "created_under": key.created_under,
      "usable_from": key.usable_from.astimezone(UTC).isoformat(),
      "revoked_at": None if key.revoked_at is None else key.revoked_at.astimezone(UTC).isoformat(),
      "usable": key.revoked_at is None and key.usable_from <= now_utc,
      "pending_hold": key.revoked_at is None and key.usable_from > now_utc,
    }

  async def passkey_list(self, *, tenant_storage_id: str) -> dict[str, Any]:
    registry = self._require_local_passkey_registry()
    keys = registry.list_passkeys(risk_user_id=tenant_storage_id)
    now = registry._clock().astimezone(UTC)
    serialized = [self.serialize_registered_passkey(key, now=now) for key in keys]
    return {
      "passkeys": serialized,
      "usable_credential_ids": [item["credential_id"] for item in serialized if item["usable"]],
      "rp_id": registry.rp_config.rp_id,
    }

  async def passkey_register_begin(
    self,
    *,
    tenant_storage_id: str,
    vouch_ticket_id: str | None = None,
    reauth_at: int | None = None,
    presence_grant: str | None = None,
  ) -> dict[str, Any]:
    del presence_grant
    registry = self._require_local_passkey_registry()
    opts = registry.register_begin(
      risk_user_id=tenant_storage_id,
      vouch_ticket_id=vouch_ticket_id,
      reauth_at=reauth_at,
    )
    return {
      "ceremony_id": opts.ceremony_id,
      "mode": opts.mode,
      "challenge": opts.challenge_base64url,
      "rp_id": opts.rp_id,
      "user_handle": opts.user_handle_base64url,
      "pub_key_cred_params": list(opts.pub_key_cred_params),
      "user_verification": opts.user_verification,
      "exclude_credential_ids": list(opts.exclude_credential_ids),
      "expires_at": opts.expires_at.astimezone(UTC).isoformat(),
    }

  async def passkey_register_finish(
    self,
    *,
    tenant_storage_id: str,
    registration: dict[str, Any],
    reauth_at: int | None = None,
    presence_grant: str | None = None,
  ) -> dict[str, Any]:
    del presence_grant
    registry = self._require_local_passkey_registry()
    registered = registry.register_finish(
      risk_user_id=tenant_storage_id,
      registration=registration,
      reauth_at=reauth_at,
      require_r2_reauth=True,
    )
    now = registry._clock().astimezone(UTC)
    return {"passkey": self.serialize_registered_passkey(registered, now=now)}

  async def passkey_ceremony_begin(
    self,
    *,
    tenant_storage_id: str,
    purpose: Literal["add_vouch", "revoke"],
    target_credential_id: str | None = None,
    presence_grant: str | None = None,
  ) -> dict[str, Any]:
    del presence_grant
    registry = self._require_local_passkey_registry()
    ceremony = registry.ceremony_begin(
      risk_user_id=tenant_storage_id,
      purpose=purpose,
      target_credential_id=target_credential_id,
    )
    allow_ids = registry.usable_credential_ids(risk_user_id=tenant_storage_id)
    return {
      "ceremony_id": ceremony.ceremony_id,
      "purpose": ceremony.purpose,
      "challenge": ceremony.challenge_base64url,
      "rp_id": ceremony.rp_id,
      "allow_credentials": [{"type": "public-key", "id": cid} for cid in allow_ids],
      "user_verification": "required",
      "expires_at": ceremony.expires_at.astimezone(UTC).isoformat(),
    }

  async def passkey_vouch_finish(
    self,
    *,
    tenant_storage_id: str,
    ceremony_id: str,
    assertion: dict[str, Any],
    presence_grant: str | None = None,
  ) -> dict[str, Any]:
    del presence_grant
    registry = self._require_local_passkey_registry()
    ticket = registry.vouch_finish(
      risk_user_id=tenant_storage_id,
      ceremony_id=ceremony_id,
      assertion=assertion,
    )
    return {
      "ticket_id": ticket.ticket_id,
      "vouching_credential_id": ticket.vouching_credential_id,
      "expires_at": ticket.expires_at.astimezone(UTC).isoformat(),
    }

  async def passkey_revoke(
    self,
    *,
    tenant_storage_id: str,
    credential_id: str,
    ceremony_id: str | None = None,
    assertion: dict[str, Any] | None = None,
    reauth_at: int | None = None,
    presence_grant: str | None = None,
  ) -> dict[str, Any]:
    del presence_grant
    registry = self._require_local_passkey_registry()
    now = registry._clock().astimezone(UTC)
    existing = next(
      (k for k in registry.list_passkeys(risk_user_id=tenant_storage_id) if k.credential_id == credential_id),
      None,
    )
    if existing is None:
      raise PasskeyError("passkey_unknown_credential")
    if existing.revoked_at is None and existing.usable_from > now and assertion is None:
      revoked = registry.revoke_pending(
        risk_user_id=tenant_storage_id,
        credential_id=credential_id,
      )
    else:
      revoked = registry.revoke_usable(
        risk_user_id=tenant_storage_id,
        credential_id=credential_id,
        ceremony_id=ceremony_id,
        assertion=assertion,
        reauth_at=None if assertion is not None else reauth_at,
      )
    return {"passkey": self.serialize_registered_passkey(revoked, now=now)}

  async def witness_instance(self) -> WitnessInstance | None:
    """None, always: a store with no keeper above it holds no witness-instance start fact.

    The unplaced gateway's ledger and the keeper's per-storage ledgers alike answer None
    from no argument, setting or environment; only the keeper itself, which the router
    starts, answers the remote operation from its own start argument.
    """
    return None

  async def record_trade_decision(
    self,
    *,
    tenant_storage_id: str,
    user_id: str,
    decider_id: str,
    channel: str | None,
    confirmation_id: str,
    record: TradeRecord,
    decider_signed_in: bool,
    decider_sign_in_method: str | None = None,
    decider_signed_in_at: str | None = None,
    decider_surface: str | None = None,
    passkey_assertion: PasskeyAssertionInput | Mapping[str, object] | None = None,
    _keeper_passkey_registry: PasskeyRegistryStore | None = None,
    _keeper_passkey_rp_config: PasskeyRpConfig | None = None,
  ) -> str:
    """Record one person's confirmed trade decision; return its reference.

    The confirmation is the key, not the content: a ``confirmation_id`` already
    recorded for this tenant returns its original reference and writes nothing
    (even when a later decision has superseded it), and the same id with another
    act, instructions or ``decider_signed_in`` is refused as ``confirmation_id_reused``
    (or ``passkey_assertion_refused`` when a passkey assertion is involved, before
    any sign count is touched). When ``passkey_assertion`` is supplied, the keeper
    verifies it over its own computed ``hank-order-decision-1`` digest and raises
    ``sign_count`` via compare-and-swap before recording the decision row.
    """
    for name, value in (
      ("tenant_storage_id", tenant_storage_id), ("user_id", user_id), ("decider_id", decider_id),
    ):
      if type(value) is not str or not value.strip():
        raise ValueError(f"trade decision {name} must be a non-empty string")
    if channel is not None and (type(channel) is not str or not channel.strip()):
      raise ValueError("trade decision channel is a non-empty string or absent")
    parsed_assertion = (
      PasskeyAssertionInput.parse(passkey_assertion)
      if passkey_assertion is not None
      else None
    )
    if type(confirmation_id) is not str or TRADE_CONFIRMATION_ID_RE.fullmatch(confirmation_id) is None:
      if parsed_assertion is not None:
        raise PasskeyError("passkey_assertion_refused")
      raise ValueError("trade decision confirmation_id must be 32 lowercase hex characters")
    if not isinstance(record, TradeRecord):
      raise ValueError("trade decision record must be a TradeRecord")
    if type(decider_signed_in) is not bool:
      raise ValueError("trade decision decider_signed_in must be a bool")
    if parsed_assertion is not None and (
      not decider_signed_in
      or tenant_storage_id != user_id
      or decider_id != user_id
    ):
      raise PasskeyError("passkey_assertion_refused")
    instructions_json = record.to_canonical_instructions_json()
    ordered = sorted(record.instructions, key=lambda item: item.instruction_id)
    instruction_ids = [item.instruction_id for item in ordered]
    content_sha256 = hashlib.sha256(
      canonical_json_strict({
        "user_id": user_id,
        "act": record.act,
        "instructions": [item.to_json() for item in ordered],
      }).encode("utf-8")
    ).hexdigest()
    reference = os.urandom(16).hex()
    decided_at = self._utc_now()
    # (reference, decided_at, user_id, decider_id, channel) of a row whose audit entry is owed.
    owed: tuple[str, datetime, str, str, str | None] | None = None
    async with self._lock:
      # Step 0 (§3.4): answer an exact resend or refuse a conflicting reuse BEFORE
      # touching any passkey sign count.
      with self._connection() as conn:
        existing = conn.execute(
          "SELECT reference, act, instructions_json, user_id, decider_id, channel, "
          "decider_signed_in, decider_passkey_credential_id, passkey_authenticator_data, "
          "passkey_client_data_json, passkey_signature, decided_at, audited_at "
          "FROM trade_decisions "
          "WHERE tenant_storage_id = ? AND confirmation_id = ?",
          (tenant_storage_id, confirmation_id),
        ).fetchone()
      if existing is not None:
        body_matches = (
          existing["user_id"] == user_id
          and existing["act"] == record.act
          and existing["instructions_json"] == instructions_json
          and existing["decider_signed_in"] == int(decider_signed_in)
        )
        passkey_matches = _matches_stored_passkey_row(existing, parsed_assertion)
        if not body_matches or not passkey_matches:
          if parsed_assertion is not None or existing["decider_passkey_credential_id"] is not None:
            raise PasskeyError("passkey_assertion_refused")
          raise TradeDecisionError("confirmation_id_reused")
        reference = str(existing["reference"])
        if existing["audited_at"] is None:
          owed = (
            reference, datetime.fromisoformat(existing["decided_at"]),
            str(existing["user_id"]), str(existing["decider_id"]), existing["channel"],
          )
      else:
        verified_passkey: VerifiedPasskeyAssertion | None = None
        if parsed_assertion is not None:
          registry = self._resolve_passkey_registry(
            keeper_registry=_keeper_passkey_registry,
            keeper_rp_config=_keeper_passkey_rp_config,
          )
          check_moment = (
            registry._clock().astimezone(UTC)
            if _keeper_passkey_registry is not None
            else decided_at
          )
          _require_fresh_trade_record_for_passkey(record, now=check_moment)
          # Step 1 (§3.4): verify over the keeper's computed digest and CAS sign_count first.
          verified_passkey = registry.verify_and_consume_order_assertion(
            risk_user_id=user_id,
            handle_kind="confirmation",
            handle_id=confirmation_id,
            record=record,
            assertion=parsed_assertion,
            now=check_moment,
          )
          if self._after_passkey_sign_count_committed is not None:
            self._after_passkey_sign_count_committed()

        # Step 2 (§3.4): record the decision and verified passkey evidence atomically.
        with self._connection() as conn:
          conn.execute("BEGIN IMMEDIATE")
          recheck = conn.execute(
            "SELECT reference, act, instructions_json, user_id, decider_id, channel, "
            "decider_signed_in, decider_passkey_credential_id, passkey_authenticator_data, "
            "passkey_client_data_json, passkey_signature, decided_at, audited_at "
            "FROM trade_decisions "
            "WHERE tenant_storage_id = ? AND confirmation_id = ?",
            (tenant_storage_id, confirmation_id),
          ).fetchone()
          if recheck is not None:
            body_matches = (
              recheck["user_id"] == user_id
              and recheck["act"] == record.act
              and recheck["instructions_json"] == instructions_json
              and recheck["decider_signed_in"] == int(decider_signed_in)
            )
            passkey_matches = _matches_stored_passkey_row(recheck, parsed_assertion)
            if not body_matches or not passkey_matches:
              if parsed_assertion is not None or recheck["decider_passkey_credential_id"] is not None:
                raise PasskeyError("passkey_assertion_refused")
              raise TradeDecisionError("confirmation_id_reused")
            reference = str(recheck["reference"])
            if recheck["audited_at"] is None:
              owed = (
                reference, datetime.fromisoformat(recheck["decided_at"]),
                str(recheck["user_id"]), str(recheck["decider_id"]), recheck["channel"],
              )
          else:
            effective_sign_in_method = (
              "passkey"
              if verified_passkey is not None and decider_sign_in_method is None
              else (
                parse_decider_sign_in_method(decider_sign_in_method)
                if decider_sign_in_method is not None
                else None
              )
            )
            effective_approval_grade = derive_approval_grade(
              approved=True,
              decider_signed_in=decider_signed_in,
              decider_sign_in_method=effective_sign_in_method,
              passkey_verified=verified_passkey is not None,
              decider_connection_id=None,
            )
            effective_surface = normalize_decider_surface(
              decider_surface if decider_surface is not None else channel,
            )
            conn.execute(
              """
              INSERT INTO trade_decisions (
                reference, tenant_storage_id, user_id, act, instructions_json, decider_id,
                decider_caller_kind, decider_signed_in, decider_passkey_credential_id,
                passkey_authenticator_data, passkey_client_data_json, passkey_signature,
                decision_kind, approval_grade, decider_sign_in_method, decider_signed_in_at,
                decider_surface, channel, decided_at, confirmation_id, content_sha256,
                superseded_by, audited_at
              ) VALUES (?, ?, ?, ?, ?, ?, 'human', ?, ?, ?, ?, ?, 'person_on_the_spot', ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
              """,
              (
                reference, tenant_storage_id, user_id, record.act, instructions_json, decider_id,
                int(decider_signed_in),
                verified_passkey.credential_id if verified_passkey is not None else None,
                verified_passkey.authenticator_data if verified_passkey is not None else None,
                verified_passkey.client_data_json if verified_passkey is not None else None,
                verified_passkey.signature if verified_passkey is not None else None,
                effective_approval_grade,
                effective_sign_in_method,
                decider_signed_in_at,
                effective_surface,
                channel, _dt_to_text(decided_at), confirmation_id, content_sha256,
              ),
            )
            marks = ", ".join("?" for _ in instruction_ids)
            conn.execute(
              f"""
              UPDATE trade_decisions SET superseded_by = ?
              WHERE tenant_storage_id = ? AND user_id = ? AND superseded_by IS NULL AND reference != ?
                AND reference IN (
                  SELECT reference FROM trade_decision_legs
                  WHERE tenant_storage_id = ? AND instruction_id IN ({marks})
                )
              """,
              (reference, tenant_storage_id, user_id, reference, tenant_storage_id, *instruction_ids),
            )
            conn.executemany(
              "INSERT INTO trade_decision_legs (reference, tenant_storage_id, instruction_id) "
              "VALUES (?, ?, ?)",
              [(reference, tenant_storage_id, instruction_id) for instruction_id in instruction_ids],
            )
            owed = (reference, decided_at, user_id, decider_id, channel)
          conn.commit()
    emit = getattr(self._audit_emitter, "emit_trade_decision_recorded", None)
    if owed is not None and emit is not None:
      # The row has committed; its audit entry follows, then the mark that it was written.
      # A failed emit leaves `audited_at` NULL, so the retry with this confirmation_id, or
      # the next record call for this tenant (the sweep below), writes the entry then. That
      # is at least once, not exactly once: two overlapping retries or sweeps, or a crash
      # between the emit and the mark, may each emit. Every entry names the same
      # reference, so a reader dedupes by it.
      owed_reference, owed_at, owed_user, owed_decider, owed_channel = owed
      await emit(
        reference=owed_reference, tenant_storage_id=tenant_storage_id, user_id=owed_user,
        decider_id=owed_decider, channel=owed_channel, decided_at=owed_at,
        confirmation_id=confirmation_id, record=record,
      )
      async with self._lock:
        with self._connection() as conn:
          conn.execute("BEGIN IMMEDIATE")
          conn.execute(
            "UPDATE trade_decisions SET audited_at = ? WHERE reference = ? AND audited_at IS NULL",
            (_dt_to_text(self._utc_now()), owed_reference),
          )
          conn.commit()
    if emit is not None:
      self._start_trade_decision_audit_sweep(
        emit, tenant_storage_id=tenant_storage_id, handled=reference,
      )
    return reference

  async def get_verified_passkey_evidence(
    self,
    *,
    handle_kind: Literal["approval", "confirmation", "reference"],
    handle_id: str,
    user_id: str,
  ) -> VerifiedPasskeyEvidence | None:
    """Read keeper-verified passkey evidence for one order decision without re-verifying WebAuthn."""
    user = _require_numeric_risk_user(user_id, error_code="passkey_assertion_refused")
    if type(handle_id) is not str or not handle_id or handle_id != handle_id.strip():
      raise PasskeyError("passkey_assertion_refused")
    if handle_kind not in ("approval", "confirmation", "reference") or type(handle_kind) is not str:
      raise PasskeyError("passkey_assertion_refused")
    async with self._lock:
      with self._connection() as conn:
        if handle_kind == "approval":
          row = conn.execute(
            """
            SELECT user_id, state, decided_at, decider_caller_kind, decider_signed_in,
              decider_passkey_credential_id, passkey_authenticator_data,
              passkey_client_data_json, passkey_signature, decision_kind
            FROM approval_requests
            WHERE approval_id = ?
            """,
            (handle_id,),
          ).fetchone()
          if (
            row is None
            or str(row["user_id"]) != user
            or str(row["state"]) != "approved"
            or row["decider_caller_kind"] != "human"
            or stored_decider_signed_in(
              row["decider_signed_in"], field="approval_requests.decider_signed_in",
            ) is not True
          ):
            return None
          table_label = "approval_requests"
        else:
          where_sql = (
            "tenant_storage_id = ? AND confirmation_id = ?"
            if handle_kind == "confirmation"
            else "reference = ? AND superseded_by IS NULL"
          )
          params: tuple[object, ...] = (
            (user, handle_id) if handle_kind == "confirmation" else (handle_id,)
          )
          row = conn.execute(
            f"""
            SELECT user_id, decided_at, decider_caller_kind, decider_signed_in,
              superseded_by, decider_passkey_credential_id, passkey_authenticator_data,
              passkey_client_data_json, passkey_signature, decision_kind
            FROM trade_decisions
            WHERE {where_sql}
            """,
            params,
          ).fetchone()
          if (
            row is None
            or str(row["user_id"]) != user
            or row["superseded_by"] is not None
            or row["decider_caller_kind"] != "human"
            or stored_decider_signed_in(
              row["decider_signed_in"], field="trade_decisions.decider_signed_in",
            ) is not True
          ):
            return None
          table_label = "trade_decisions"
    cred_id = row["decider_passkey_credential_id"]
    if cred_id is None:
      return None
    auth_data = row["passkey_authenticator_data"]
    client_data = row["passkey_client_data_json"]
    sig = row["passkey_signature"]
    decision_kind = parse_decision_kind(row["decision_kind"], field=f"{table_label}.decision_kind")
    decided_at = _dt_from_text(str(row["decided_at"])) if row["decided_at"] is not None else None
    if (
      type(cred_id) is not str
      or not cred_id
      or not isinstance(auth_data, (bytes, memoryview))
      or not isinstance(client_data, (bytes, memoryview))
      or not isinstance(sig, (bytes, memoryview))
      or decision_kind != "person_on_the_spot"
      or decided_at is None
    ):
      raise ValueError(f"{table_label} passkey evidence row is corrupt")
    return VerifiedPasskeyEvidence(
      credential_id=cred_id,
      decision_kind=decision_kind,
      authenticator_data=bytes(auth_data),
      client_data_json=bytes(client_data),
      signature=bytes(sig),
      decided_at=decided_at,
    )

  async def wait_for_audit_sweeps(self) -> None:
    """Wait for the owed-audit sweeps this store has started (a test's, or a quiescing owner's)."""
    while self._trade_audit_sweeps:
      await asyncio.gather(*tuple(self._trade_audit_sweeps), return_exceptions=True)

  def _start_trade_decision_audit_sweep(
    self,
    emit: Callable[..., Any],
    *,
    tenant_storage_id: str,
    handled: str,
  ) -> None:
    """Start the tenant's sweep unless one is already running: one at a time per tenant."""
    if tenant_storage_id in self._trade_audit_sweep_tenants:
      return
    self._trade_audit_sweep_tenants.add(tenant_storage_id)
    sweep = asyncio.get_running_loop().create_task(
      self._sweep_owed_trade_decision_audits(
        emit, tenant_storage_id=tenant_storage_id, handled=handled,
      )
    )
    self._trade_audit_sweeps.add(sweep)

    def finished(done: asyncio.Task[None]) -> None:
      self._trade_audit_sweeps.discard(done)
      self._trade_audit_sweep_tenants.discard(tenant_storage_id)
      if not done.cancelled() and done.exception() is not None:
        # The sweep swallows its own failures; this retrieves what escaped it, by class only.
        log.warning(
          "trade decision audit sweep ended with %s | failure=true",
          type(done.exception()).__name__,
        )

    sweep.add_done_callback(finished)

  async def _sweep_owed_trade_decision_audits(
    self,
    emit: Callable[..., Any],
    *,
    tenant_storage_id: str,
    handled: str,
  ) -> None:
    """Write the audit entries other decisions of this tenant still owe: 10 at most.

    A decision whose emit failed keeps `audited_at` NULL, and a resend of its own
    confirmation_id would be the only thing to complete it. Each record call for the
    tenant starts a sweep (one at a time per tenant) that completes some too, so a
    decision nobody resends is not left unaudited. Rows are taken fewest failures
    first, then oldest, so a row that always fails never starves the ones behind it;
    each failure to build or emit an entry counts against its row, and a row at
    ``_TRADE_AUDIT_MAX_ATTEMPTS`` is abandoned by the sweep (a resend of its own id
    still completes it). Each entry is built as the original would have been, then
    marked. This is the same at-least-once as the original: two overlapping emitters
    may each write an entry, and every entry names its reference. A failure here is
    logged by class name and swallowed: the caller's own decision is recorded and
    audited, and nothing about it depends on another row's entry.
    """
    try:
      async with self._lock:
        with self._connection() as conn:
          owed_rows = conn.execute(
            "SELECT reference, user_id, decider_id, channel, decided_at, confirmation_id, "
            "act, instructions_json FROM trade_decisions "
            "WHERE tenant_storage_id = ? AND audited_at IS NULL AND audit_attempts < ? "
            "AND reference != ? "
            "ORDER BY audit_attempts ASC, decided_at ASC, rowid ASC LIMIT ?",
            (
              tenant_storage_id, _TRADE_AUDIT_MAX_ATTEMPTS, handled, _TRADE_AUDIT_SWEEP_LIMIT,
            ),
          ).fetchall()
    except Exception as exc:
      log.warning(
        "trade decision audit sweep could not read the owed rows | failure=true error=%s",
        type(exc).__name__,
      )
      return
    for owed in owed_rows:
      try:
        await emit(
          reference=str(owed["reference"]), tenant_storage_id=tenant_storage_id,
          user_id=str(owed["user_id"]), decider_id=str(owed["decider_id"]),
          channel=owed["channel"], decided_at=datetime.fromisoformat(owed["decided_at"]),
          confirmation_id=str(owed["confirmation_id"]),
          record=TradeRecord.from_json({
            "act": owed["act"], "instructions": _rows.json_loads(owed["instructions_json"]),
          }),
        )
        async with self._lock:
          with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
              "UPDATE trade_decisions SET audited_at = ? WHERE reference = ? AND audited_at IS NULL",
              (_dt_to_text(self._utc_now()), owed["reference"]),
            )
            conn.commit()
      except Exception as exc:
        log.warning(
          "trade decision audit sweep could not complete an owed entry | failure=true error=%s",
          type(exc).__name__,
        )
        await self._count_trade_decision_audit_failure(str(owed["reference"]))

  async def _count_trade_decision_audit_failure(self, reference: str) -> None:
    """One more failed attempt against an owed row; the attempt that reaches the cap is logged once."""
    try:
      async with self._lock:
        with self._connection() as conn:
          conn.execute("BEGIN IMMEDIATE")
          conn.execute(
            "UPDATE trade_decisions SET audit_attempts = audit_attempts + 1 "
            "WHERE reference = ? AND audited_at IS NULL",
            (reference,),
          )
          row = conn.execute(
            "SELECT audit_attempts FROM trade_decisions WHERE reference = ?", (reference,),
          ).fetchone()
          conn.commit()
      if row is not None and row["audit_attempts"] == _TRADE_AUDIT_MAX_ATTEMPTS:
        log.warning(
          "owed audit abandoned after %d attempts | reference=%s failure=true",
          _TRADE_AUDIT_MAX_ATTEMPTS, reference,
        )
    except Exception as exc:
      log.warning(
        "trade decision audit sweep could not count a failed attempt | failure=true error=%s",
        type(exc).__name__,
      )

  async def record_continuation_refusal(
    self, *, approval_id: str, reason_code: str, message: str,
    resolvable_by_retry: bool,
  ) -> None:
    if any(type(value) is not str or not value.strip() for value in (approval_id, reason_code, message)):
      raise ValueError("continuation refusal fields must be non-empty strings")
    if type(resolvable_by_retry) is not bool:
      raise ValueError("continuation refusal retry flag must be a bool")
    async with self._lock:
      with self._connection() as conn:
        conn.execute(
          """
          INSERT INTO approval_continuation_refusals
            (approval_id, reason_code, message, resolvable_by_retry, updated_at)
          VALUES (?, ?, ?, ?, ?)
          ON CONFLICT(approval_id) DO UPDATE SET
            reason_code = excluded.reason_code, message = excluded.message,
            resolvable_by_retry = excluded.resolvable_by_retry,
            updated_at = excluded.updated_at
          """,
          (approval_id, reason_code, message, int(resolvable_by_retry), self._utc_now().isoformat()),
        )
        conn.commit()

  async def clear_continuation_refusal(self, approval_id: str) -> None:
    async with self._lock:
      with self._connection() as conn:
        conn.execute(
          "DELETE FROM approval_continuation_refusals WHERE approval_id = ?",
          (approval_id,),
        )
        conn.commit()

  async def list_job_approvals(
    self, *, tenant_storage_id: str, job_ids: frozenset[str],
  ) -> list[tuple[ApprovalRequest, ApprovalRequestLocator]]:
    """A tenant's open, expired bound and commercially refused approved requests.

    Open is `created` or `pending_user`; an expired request is listed only while
    it holds an executable binding, since a request asked again gives its binding
    to the new one. An approved request is listed only while its binding is
    unclaimed and holds a continuation refusal. ``job_ids`` are the jobs the
    reader asks about and select no row. A binding that names one of them and is
    not this tenant's on both sides
    (its own tenant, and its request's) refuses as the binding's tenant; no
    foreign row is returned. So the port tells "bound under another tenant"
    (refusal) from "unknown" (no rows): a caller passes only job ids its tenant
    holds, and every caller owes that filter. Pure read.

    One listed request whose binding is not its own (tenant, call, operands) or
    that joins more than one root ref refuses the whole read: the tenant's rows
    are one answer, and a list without that request would read as "no gate".
    """
    with self._connection() as conn:
      foreign = conn.execute(
        """
        SELECT 1 FROM approval_executable_bindings AS binding
        JOIN approval_requests AS request ON request.approval_id = binding.approval_id
        WHERE binding.job_id IN (SELECT value FROM json_each(?))
          AND (binding.tenant_storage_id != ? OR request.user_id != ?)
        LIMIT 1
        """,
        (_rows.identity_json_dumps(sorted(job_ids)), tenant_storage_id, tenant_storage_id),
      ).fetchone()
      if foreign is not None:
        raise ApprovalExecutableBindingError("tenant_mismatch")
      rows = conn.execute(
        _REQUEST_LOCATOR_SELECT + """
        WHERE request.user_id = ?
          AND (
            request.state IN ('created', 'pending_user')
            OR (request.state = 'expired' AND binding.approval_id IS NOT NULL)
            OR (request.state = 'approved' AND binding.approval_id IS NOT NULL
              AND binding.execution_state = 'unclaimed'
              AND cont_refusal.approval_id IS NOT NULL)
          )
        ORDER BY request.requested_at, request.approval_id
        """,
        (tenant_storage_id,),
      ).fetchall()
    if len({row["approval_id"] for row in rows}) != len(rows):
      raise RootTurnRecordError("turn_link_mismatch")
    return [
      (self._row_to_request(row), self._request_locator_from_row(self._checked_locator_row(row)))
      for row in rows
    ]

  async def _locate_request_for_decision(
    self,
    *,
    tenant_storage_id: str,
    approval_id: str | None = None,
    tool_call_id: str | None = None,
    nonce: str | None = None,
  ) -> tuple[ApprovalRequest, ApprovalRequestLocator, str | None] | None:
    """Read canonical decision identity privately, matching every supplied ref.

    The chat edge supplies the original call and nonce; the control edge supplies
    approval_id. An uncaptured, unlinked request has no recoverable nonce. Neither
    this private read nor its safe locator selects prepared operands or credentials.
    """
    async with self._lock:
      with self._connection() as conn:
        row = self._locate_request_locked(
          conn, tenant_storage_id=tenant_storage_id, approval_id=approval_id,
          tool_call_id=tool_call_id, nonce=nonce,
        )
    if row is None:
      return None
    return (
      self._row_to_request(row),
      self._request_locator_from_row(row),
      row["original_nonce"],
    )

  def _locate_request_locked(
    self,
    conn: sqlite3.Connection,
    *,
    tenant_storage_id: str,
    approval_id: str | None = None,
    tool_call_id: str | None = None,
    nonce: str | None = None,
  ) -> sqlite3.Row | None:
    if approval_id is None and nonce is None:
      raise ApprovalExecutableBindingError("unknown_nonce")
    rows = conn.execute(
      _REQUEST_LOCATOR_SELECT + """
      WHERE request.user_id = ?
        AND (? IS NULL OR request.approval_id = ?)
        -- The provider id is checked only after locating the ask.
        AND (? IS NULL OR COALESCE(binding.nonce, json_extract(ref.value, '$.nonce')) = ?)
      """,
      (
        tenant_storage_id, approval_id, approval_id, nonce, nonce,
      ),
    ).fetchall()
    if not rows:
      if approval_id is None:
        raise ApprovalExecutableBindingError("unknown_nonce")
      return None
    if len({row["approval_id"] for row in rows}) > 1:
      raise ApprovalExecutableBindingError("ambiguous_nonce")
    if len(rows) != 1:
      raise RootTurnRecordError("turn_link_mismatch")
    if tool_call_id is not None and rows[0]["tool_call_id"] != tool_call_id:
      raise ApprovalExecutableBindingError("call_identity_mismatch")
    return self._checked_locator_row(rows[0])

  @staticmethod
  def _checked_locator_row(row: sqlite3.Row) -> sqlite3.Row:
    """A captured request's binding names the request's own tenant, call and operands."""
    if row["binding_approval_id"] is not None:
      if row["binding_tenant_storage_id"] != row["user_id"]:
        raise ApprovalExecutableBindingError("tenant_mismatch")
      if (
        row["binding_tool_call_id"] != row["tool_call_id"]
        or row["binding_tool_name"] != row["tool_name"]
      ):
        raise ApprovalExecutableBindingError("call_identity_mismatch")
      if row["request_args_hash"] != row["args_hash"]:
        raise ApprovalExecutableBindingError("operand_mismatch")
    return row

  @staticmethod
  def _request_locator_from_row(row: sqlite3.Row) -> ApprovalRequestLocator:
    captured = row["binding_approval_id"] is not None
    return ApprovalRequestLocator(
      approval_id=row["approval_id"],
      tool_call_id=row["tool_call_id"],
      job_id=row["job_id"] if captured else row["root_job_id"],
      root_turn_id=row["turn_id"],
      executable_binding_state="captured" if captured else "not_restorable",
      continuation_refusal=(
        {
          "reason_code": row["refusal_reason_code"],
          "message": row["refusal_message"],
          "resolvable_by_retry": bool(row["refusal_resolvable_by_retry"]),
        }
        if row["refusal_reason_code"] is not None else None
      ),
    )

  async def _locate_root_turn_for_approval(
    self,
    *,
    approval_id: str,
    tenant_storage_id: str,
  ) -> tuple[str, str, str, str] | None:
    """Locate a captured or SDK call from durable request identity and root refs."""
    async with self._lock:
      with self._connection() as conn:
        rows = conn.execute(
          """
          SELECT binding.job_id, binding.tool_call_id, binding.nonce, root.turn_id
          FROM approval_executable_bindings AS binding
          JOIN approval_root_turns AS root
            ON root.job_id = binding.job_id
            AND root.tenant_storage_id = binding.tenant_storage_id
          JOIN json_each(root.executable_refs_json) AS ref
            ON json_extract(ref.value, '$.approval_id') = binding.approval_id
          WHERE binding.approval_id = ? AND binding.tenant_storage_id = ?
          UNION ALL
          SELECT root.job_id, request.tool_call_id,
            json_extract(ref.value, '$.nonce') AS nonce, root.turn_id
          FROM approval_requests AS request
          JOIN approval_root_turns AS root
            ON root.job_id = request.session_id
            AND root.tenant_storage_id = request.user_id
          JOIN json_each(root.executable_refs_json) AS ref
            ON json_extract(ref.value, '$.approval_id') = request.approval_id
          WHERE request.approval_id = ? AND request.user_id = ?
            AND NOT EXISTS (
              SELECT 1 FROM approval_executable_bindings AS binding
              WHERE binding.approval_id = request.approval_id
            )
          """,
          (approval_id, tenant_storage_id, approval_id, tenant_storage_id),
        ).fetchall()
        if not rows:
          mismatched = conn.execute(
            """
            SELECT 1 FROM approval_requests AS request
            JOIN approval_root_turns AS root
              ON root.job_id = COALESCE(
                (SELECT binding.job_id FROM approval_executable_bindings AS binding
                 WHERE binding.approval_id = request.approval_id),
                request.session_id
              )
            JOIN json_each(root.executable_refs_json) AS ref
              ON json_extract(ref.value, '$.approval_id') = request.approval_id
            WHERE request.approval_id = ? AND root.tenant_storage_id != ?
            """,
            (approval_id, tenant_storage_id),
          ).fetchone()
          if mismatched is not None:
            raise RootTurnRecordError("tenant_mismatch")
    if not rows:
      return None
    if len(rows) != 1:
      raise RootTurnRecordError("turn_link_mismatch")
    row = rows[0]
    return row["job_id"], row["tool_call_id"], row["nonce"], row["turn_id"]

  async def record_executable_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
    tool_name: str,
    prepared_call: CanonicalPreparedToolCall,
    dispatch_context: Mapping[str, object],
    credential_generation_ref: str | None,
  ) -> None:
    """Bind original executable bytes before publishing a parked approval.

    Repeated writes must retain the same identity, nonce, operands and credential
    generation. Credentials themselves never enter this private table.
    """

    metadata, prepared_input, prepared_input_json, context, dispatch_context_json = (
      _executable_binding_payload(
        approval_id=approval_id,
        job_id=job_id,
        tool_call_id=tool_call_id,
        nonce=nonce,
        tenant_storage_id=tenant_storage_id,
        tool_name=tool_name,
        prepared_call=prepared_call,
        dispatch_context=dispatch_context,
        credential_generation_ref=credential_generation_ref,
      )
    )
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        request_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if request_row is None:
          raise ApprovalExecutableBindingError("missing_binding")
        request = self._row_to_request(request_row)
        metadata["request_args_hash"] = request.args_hash
        _verify_executable_request_identity(metadata, request)
        operand_digest = _executable_operand_digest(
          metadata, prepared_input, context,
        )
        existing = conn.execute(
          """
          SELECT approval_id, job_id, tool_call_id, nonce, tenant_storage_id,
            tool_name, exact_backend, credential_generation_ref, request_args_hash,
            operand_digest
          FROM approval_executable_bindings
          WHERE approval_id = ?
          """,
          (approval_id,),
        ).fetchone()
        if existing is not None:
          if existing["tenant_storage_id"] != tenant_storage_id:
            raise ApprovalExecutableBindingError("tenant_mismatch")
          if existing["nonce"] != nonce:
            raise ApprovalExecutableBindingError("nonce_mismatch")
          if any(
            existing[key] != metadata[key]
            for key in ("approval_id", "job_id", "tool_call_id", "tool_name")
          ):
            raise ApprovalExecutableBindingError("call_identity_mismatch")
          if existing["operand_digest"] != operand_digest or any(
            existing[key] != metadata[key]
            for key in (
              "exact_backend", "credential_generation_ref", "request_args_hash",
            )
          ):
            raise ApprovalExecutableBindingError("operand_mismatch")
          operand_row = conn.execute(
            """
            SELECT prepared_input_json, dispatch_context_json
            FROM approval_executable_bindings WHERE approval_id = ?
            """,
            (approval_id,),
          ).fetchone()
          if operand_row is None or (
            operand_row["prepared_input_json"] != prepared_input_json
            or operand_row["dispatch_context_json"] != dispatch_context_json
          ):
            raise ApprovalExecutableBindingError("operand_mismatch")
        else:
          _insert_executable_binding(
            conn, metadata, prepared_input_json, dispatch_context_json, operand_digest,
          )
        conn.commit()

  async def park_executable_binding(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
    tool_name: str,
    prepared_call: CanonicalPreparedToolCall,
    dispatch_context: Mapping[str, object],
    credential_generation_ref: str | None,
    policy_generation_ref: str | None = None,
    supersedes_approval_id: str | None = None,
    expected_state_version: int | None = None,
  ) -> str:
    """Bind this ask's immutable call without replacing any other ask."""

    payload = _executable_binding_payload(
      approval_id=approval_id,
      job_id=job_id,
      tool_call_id=tool_call_id,
      nonce=nonce,
      tenant_storage_id=tenant_storage_id,
      tool_name=tool_name,
      prepared_call=prepared_call,
      dispatch_context=dispatch_context,
      credential_generation_ref=credential_generation_ref,
    )
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        published, expired = self._park_executable_binding_locked(
          conn, payload, policy_generation_ref=policy_generation_ref,
          supersedes_approval_id=supersedes_approval_id,
          expected_state_version=expected_state_version,
        )
        conn.commit()
    for predecessor_request in expired:
      await self._emit(self._event_type_for_state(predecessor_request.state), predecessor_request)
    return published

  def _park_executable_binding_locked(
    self,
    conn: sqlite3.Connection,
    payload: tuple[dict[str, Any], Any, str, Any, str],
    *,
    policy_generation_ref: str | None,
    supersedes_approval_id: str | None = None,
    expected_state_version: int | None = None,
  ) -> tuple[str, list[ApprovalRequest]]:
    """``park_executable_binding``'s transaction body: the published nonce and expired predecessors."""
    metadata, prepared_input, prepared_input_json, context, dispatch_context_json = payload
    approval_id, job_id, tool_call_id = metadata["approval_id"], metadata["job_id"], metadata["tool_call_id"]
    tenant_storage_id, tool_name = metadata["tenant_storage_id"], metadata["tool_name"]
    request_row = conn.execute(
      "SELECT * FROM approval_requests WHERE approval_id = ?",
      (approval_id,),
    ).fetchone()
    if request_row is None:
      raise ApprovalExecutableBindingError("missing_binding")
    request = self._row_to_request(request_row)
    if expected_state_version is not None and request.state_version != expected_state_version:
      raise ApprovalExecutableBindingError("call_identity_mismatch")
    metadata["request_args_hash"] = request.args_hash
    _verify_executable_request_identity(metadata, request)
    existing = conn.execute(
      "SELECT * FROM approval_executable_bindings WHERE approval_id = ?", (approval_id,),
    ).fetchone()
    if existing is not None:
      # Presenting a still-undecided ask again keeps the nonce already
      # published for it; the caller's fresh nonce is not applied.
      if existing["execution_state"] != "unclaimed" or request.state not in {"created", "pending_user"}:
        raise ApprovalExecutableBindingError("call_identity_mismatch")
      if existing["tenant_storage_id"] != tenant_storage_id:
        raise ApprovalExecutableBindingError("tenant_mismatch")
      if any(existing[key] != metadata[key] for key in ("job_id", "tool_call_id", "tool_name")):
        raise ApprovalExecutableBindingError("call_identity_mismatch")
      metadata["nonce"] = existing["nonce"]
      # The bytes the ask was decided on never change. Only the call's
      # position in the resumed turn (``call_index``) is the redelivery's.
      if (
        existing["prepared_input_json"] != prepared_input_json
        or any(existing[key] != metadata[key] for key in (
          "exact_backend", "credential_generation_ref", "request_args_hash",
        ))
        or _without_call_index(_rows.identity_json_loads(existing["dispatch_context_json"]))
        != _without_call_index(context)
      ):
        raise ApprovalExecutableBindingError("operand_mismatch")
      operand_digest = _executable_operand_digest(metadata, prepared_input, context)
      if existing["dispatch_context_json"] != dispatch_context_json:
        conn.execute(
          """
          UPDATE approval_executable_bindings
          SET dispatch_context_json = ?, operand_digest = ?
          WHERE approval_id = ?
          """,
          (dispatch_context_json, operand_digest, approval_id),
        )
    else:
      operand_digest = _executable_operand_digest(metadata, prepared_input, context)
      _insert_executable_binding(
        conn, metadata, prepared_input_json, dispatch_context_json, operand_digest,
      )
    superseded: list[str] = []
    if supersedes_approval_id is not None:
      predecessor = conn.execute(
        "SELECT * FROM approval_executable_bindings WHERE approval_id = ?", (supersedes_approval_id,),
      ).fetchone()
      if (
        predecessor is None or supersedes_approval_id == approval_id
        or predecessor["execution_state"] != "unclaimed"
        or policy_generation_ref is None
        or self._linked_root_generation_locked(conn, predecessor) in {None, policy_generation_ref}
        or any(predecessor[key] != metadata[key] for key in ("job_id", "tool_call_id", "tool_name", "tenant_storage_id"))
      ):
        raise ApprovalExecutableBindingError("call_identity_mismatch")
      if (
        predecessor["prepared_input_json"] != prepared_input_json
        or predecessor["dispatch_context_json"] != dispatch_context_json
        or predecessor["exact_backend"] != metadata["exact_backend"]
        or predecessor["credential_generation_ref"] != metadata["credential_generation_ref"]
      ):
        raise ApprovalExecutableBindingError("operand_mismatch")
      superseded.append(supersedes_approval_id)
      conn.execute(
        "DELETE FROM approval_executable_bindings WHERE approval_id = ?",
        (supersedes_approval_id,),
      )
    expired: list[ApprovalRequest] = []
    for predecessor_id in superseded:
      predecessor = self._row_to_request(conn.execute(
        "SELECT * FROM approval_requests WHERE approval_id = ?", (predecessor_id,),
      ).fetchone())
      if predecessor.state not in {"created", "pending_user", "approved"}:
        raise ApprovalExecutableBindingError("call_identity_mismatch")
      expired.append(replace(
        predecessor,
        state="expired",
        state_version=predecessor.state_version + 1,
        decided_at=self._utc_now(),
        decision="expired",
        decision_reason=_REISSUED_AS + approval_id,
      ))
      conn.execute(
        """
        INSERT OR IGNORE INTO approval_supersessions (
          predecessor_approval_id, successor_approval_id, cause, published_at
        ) VALUES (?, ?, 'policy_generation', ?)
        """,
        (predecessor.approval_id, approval_id, _dt_to_text(expired[-1].decided_at)),
      )
      self._write_request_transition_locked(conn, expired[-1])
    return str(metadata["nonce"]), expired

  @staticmethod
  def _linked_root_generation_locked(conn: sqlite3.Connection, binding: sqlite3.Row) -> str | None:
    """The policy generation of the one root turn linking this binding's nonce."""
    rows = conn.execute(
      """
      SELECT root.policy_generation_ref FROM approval_root_turns AS root
      JOIN json_each(root.executable_refs_json) AS ref
        ON json_extract(ref.value, '$.approval_id') = ?
      WHERE root.job_id = ? AND root.tenant_storage_id = ?
      """,
      (binding["approval_id"], binding["job_id"], binding["tenant_storage_id"]),
    ).fetchall()
    return rows[0]["policy_generation_ref"] if len(rows) == 1 else None

  async def reissue_parked_approval(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    turn_id: str,
    tenant_storage_id: str,
    generation: PolicyGeneration,
  ) -> tuple[ApprovalRequest, str, str, bool]:
    """Re-issue an unexecuted parked root call under the current policy generation.

    The successor is a new approval and nonce for the same captured call and
    operands, linked from a new root-turn row admitted under ``generation``
    with the original turn's authority; the original turn row is never
    rewritten. One transaction creates the successor and its turn, moves the
    binding, expires the original request and makes the successor pending, so
    the call always has exactly one decidable approval. A decision that finds
    the original already re-issued gets that successor back. Returns the
    successor, the nonce it publishes, its root-turn ID and whether this call
    created it.
    """
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        predecessor_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?", (approval_id,),
        ).fetchone()
        if predecessor_row is None:
          raise RootTurnRecordError("missing_root_turn")
        request = self._row_to_request(predecessor_row)
        if request.state == "expired":
          issued = self._reissued_successor_locked(
            conn, request, job_id=job_id, tool_call_id=tool_call_id,
            tenant_storage_id=tenant_storage_id,
          )
          if issued is not None:
            conn.commit()
            return (*issued, False)
        record_row = self._read_root_turn_row_locked(
          conn, job_id=job_id, turn_id=turn_id, tenant_storage_id=tenant_storage_id,
        )
        if record_row is None:
          raise RootTurnRecordError("missing_root_turn")
        record = self._root_turn_record_from_row(record_row)
        binding, _decision = self._read_executable_binding_locked(
          conn, job_id=job_id, tool_call_id=tool_call_id, nonce=nonce,
          approval_id=approval_id,
          tenant_storage_id=tenant_storage_id,
        )
        now = self._utc_now()
        created = revalidate_approval_request(replace(
          request,
          approval_id=new_approval_id(),
          parent_approval_id=request.approval_id,
          state="created",
          state_version=0,
          requested_at=now,
          decided_at=None,
          expires_at=None,
          decider_id=None,
          decider_role=None,
          decider_caller_kind=None,
          decider_signed_in=None,
          decider_connection_id=None,
          approval_grade=None,
          decider_sign_in_method=None,
          decider_signed_in_at=None,
          decider_surface=None,
          decision=None,
          decision_reason=None,
          notification=None,
          policy_id=generation.policy_id,
          policy_version=generation.policy_version,
          policy_bundle_hash=generation.policy_bundle_hash,
        ))
        self._insert_request(conn, created)
        successor_turn_id = "turn:" + uuid4().hex
        self._record_root_turn_locked(
          conn,
          job_id=job_id,
          turn_id=successor_turn_id,
          tenant_storage_id=tenant_storage_id,
          capability_bind=_rows.identity_json_loads(record.capability_bind_json),
          credential_generation_ref=record.credential_generation_ref,
          effective_grant=_rows.identity_json_loads(record.effective_grant_json),
          research_binding=_rows.identity_json_loads(record.research_binding_json),
          selection_snapshot=_rows.identity_json_loads(record.selection_snapshot_json),
          selection_provenance=_rows.identity_json_loads(record.selection_provenance_json),
          approval_route_kind=record.approval_route_kind,
          policy_generation_ref=generation.generation_ref,
          created_at=None,
        )
        published, expired = self._park_executable_binding_locked(
          conn,
          _executable_binding_payload(
            approval_id=created.approval_id,
            job_id=job_id,
            tool_call_id=tool_call_id,
            nonce=secrets.token_hex(8),
            tenant_storage_id=tenant_storage_id,
            tool_name=binding.tool_name,
            prepared_call=CanonicalPreparedToolCall(
              prepared_input=binding.prepared_input, exact_backend=binding.exact_backend,
            ),
            dispatch_context=binding.dispatch_context,
            credential_generation_ref=binding.credential_generation_ref,
          ),
          policy_generation_ref=generation.generation_ref,
          supersedes_approval_id=approval_id,
        )
        self._link_root_turn_executable_binding_locked(
          conn, job_id=job_id, turn_id=successor_turn_id, tool_call_id=tool_call_id,
          approval_id=created.approval_id,
          nonce=published, tenant_storage_id=tenant_storage_id,
        )
        parked = self._row_to_request(conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?", (created.approval_id,),
        ).fetchone())
        successor = replace(
          parked,
          state="pending_user",
          state_version=parked.state_version + 1,
          expires_at=(
            now + (request.expires_at - request.requested_at)
            if request.expires_at is not None else None
          ),
        )
        self._write_request_transition_locked(conn, successor)
        conn.commit()
    await self._emit("request_created", created)
    for predecessor_request in expired:
      await self._emit(self._event_type_for_state(predecessor_request.state), predecessor_request)
    await self._emit(self._event_type_for_state(successor.state), successor)
    return successor, published, successor_turn_id, True

  def _reissued_successor_locked(
    self,
    conn: sqlite3.Connection,
    predecessor: ApprovalRequest,
    *,
    job_id: str,
    tool_call_id: str,
    tenant_storage_id: str,
  ) -> tuple[ApprovalRequest, str, str] | None:
    """The successor a re-issue expired ``predecessor`` for: request, nonce, root turn."""
    sup = conn.execute(
      """
      SELECT successor_approval_id FROM approval_supersessions
      WHERE predecessor_approval_id = ? AND cause = 'policy_generation'
      """,
      (predecessor.approval_id,),
    ).fetchone()
    if sup is None or sup["successor_approval_id"] is None:
      return None
    successor_id = str(sup["successor_approval_id"])
    bound = conn.execute(
      """
      SELECT approval_id, nonce FROM approval_executable_bindings
      WHERE approval_id = ? AND job_id = ? AND tool_call_id = ? AND tenant_storage_id = ?
      """,
      (successor_id, job_id, tool_call_id, tenant_storage_id),
    ).fetchone()
    if bound is None:
      return None
    turns = conn.execute(
      """
      SELECT root.turn_id FROM approval_root_turns AS root
      JOIN json_each(root.executable_refs_json) AS ref
        ON json_extract(ref.value, '$.approval_id') = ?
      WHERE root.job_id = ? AND root.tenant_storage_id = ?
      """,
      (successor_id, job_id, tenant_storage_id),
    ).fetchall()
    if len(turns) != 1:
      return None
    successor = self._row_to_request(conn.execute(
      "SELECT * FROM approval_requests WHERE approval_id = ?", (bound["approval_id"],),
    ).fetchone())
    return successor, str(bound["nonce"]), str(turns[0]["turn_id"])

  async def _read_executable_binding_for_executor(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
  ) -> tuple[ExecutableApprovalBinding, ApprovalRequest]:
    """Read exact operands and the canonical decision from one private snapshot."""

    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN")
        binding, request = self._read_executable_binding_locked(
          conn,
          approval_id=approval_id,
          job_id=job_id,
          tool_call_id=tool_call_id,
          nonce=nonce,
          tenant_storage_id=tenant_storage_id,
        )
        conn.commit()
    return binding, request

  def _read_executable_binding_locked(
    self,
    conn: sqlite3.Connection,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
  ) -> tuple[ExecutableApprovalBinding, ApprovalRequest]:
    metadata = conn.execute(
      """
      SELECT approval_id, job_id, tool_call_id, nonce, tenant_storage_id,
        tool_name, exact_backend, credential_generation_ref, request_args_hash,
        operand_digest
      FROM approval_executable_bindings
      WHERE approval_id = ?
      """,
      (approval_id,),
    ).fetchone()
    if metadata is None:
      raise ApprovalExecutableBindingError("missing_binding")
    if metadata["tenant_storage_id"] != tenant_storage_id:
      raise ApprovalExecutableBindingError("tenant_mismatch")
    if metadata["job_id"] != job_id or metadata["tool_call_id"] != tool_call_id:
      raise ApprovalExecutableBindingError("call_identity_mismatch")
    if metadata["nonce"] != nonce:
      raise ApprovalExecutableBindingError("nonce_mismatch")
    request_row = conn.execute(
      "SELECT * FROM approval_requests WHERE approval_id = ?",
      (metadata["approval_id"],),
    ).fetchone()
    if request_row is None:
      raise ApprovalExecutableBindingError("missing_binding")
    request = self._row_to_request(request_row)
    _verify_executable_request_identity(metadata, request)
    # Select raw operands only after caller scope and request identity match.
    operand_row = conn.execute(
      """
      SELECT prepared_input_json, dispatch_context_json
      FROM approval_executable_bindings
      WHERE approval_id = ? AND job_id = ? AND tool_call_id = ?
        AND nonce = ? AND tenant_storage_id = ?
      """,
      (metadata["approval_id"], job_id, tool_call_id, nonce, tenant_storage_id),
    ).fetchone()
    if operand_row is None:
      raise ApprovalExecutableBindingError("call_identity_mismatch")
    try:
      prepared_input = _rows.identity_json_loads(operand_row["prepared_input_json"])
      context = _rows.identity_json_loads(operand_row["dispatch_context_json"])
      if not isinstance(prepared_input, dict) or not isinstance(context, dict):
        raise ApprovalExecutableBindingError("operand_mismatch")
      digest = _executable_operand_digest(metadata, prepared_input, context)
    except (TypeError, ValueError):
      raise ApprovalExecutableBindingError("operand_mismatch") from None
    if digest != metadata["operand_digest"]:
      raise ApprovalExecutableBindingError("operand_mismatch")
    binding = ExecutableApprovalBinding(
      approval_id=metadata["approval_id"],
      job_id=job_id,
      tool_call_id=tool_call_id,
      nonce=nonce,
      tenant_storage_id=tenant_storage_id,
      tool_name=metadata["tool_name"],
      prepared_input=prepared_input,
      dispatch_context=context,
      exact_backend=metadata["exact_backend"],
      credential_generation_ref=metadata["credential_generation_ref"],
      operand_digest=digest,
    )
    return binding, request

  def _verify_executable_attempt_locked(
    self,
    conn: sqlite3.Connection,
    *,
    binding: ExecutableApprovalBinding,
  ) -> tuple[ApprovalRequest, sqlite3.Row]:
    current, request = self._read_executable_binding_locked(
      conn,
      approval_id=binding.approval_id,
      job_id=binding.job_id,
      tool_call_id=binding.tool_call_id,
      nonce=binding.nonce,
      tenant_storage_id=binding.tenant_storage_id,
    )
    if current != binding:
      raise ApprovalExecutableBindingError("operand_mismatch")
    row = conn.execute(
      """
      SELECT execution_state, execution_claim_token,
        execution_decision_state_version, execution_result_digest
      FROM approval_executable_bindings WHERE approval_id = ?
      """,
      (binding.approval_id,),
    ).fetchone()
    if row is None:
      raise ApprovalExecutableBindingError("missing_binding")
    return request, row

  async def _read_completed_executable_result_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
  ) -> ToolResult | None:
    """Read a known original outcome without authorizing or reserving execution."""

    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN")
        _request, row = self._verify_executable_attempt_locked(
          conn, binding=binding,
        )
        if row["execution_state"] == "claimed":
          raise ApprovalExecutableBindingError("execution_outcome_unknown")
        result = (
          self._read_executable_result_locked(conn, binding=binding, execution=row)
          if row["execution_state"] == "completed" else None
        )
        conn.commit()
    return result

  async def _claim_executable_binding_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
    decision_state_version: int,
    claim_token: str,
  ) -> ToolResult | None:
    """Reserve one original call attempt, or read its exact completed result.

    The executor calls only at its final consumer frontier. A committed claim
    with no returned result is outcome-unknown, never a retryable timed lease.
    """

    if type(claim_token) is not str or not claim_token:
      raise ApprovalExecutableBindingError("claim_token_mismatch")
    if type(decision_state_version) is not int:
      raise ApprovalExecutableBindingError("decision_mismatch")
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        request, row = self._verify_executable_attempt_locked(
          conn, binding=binding,
        )
        if row["execution_state"] == "completed":
          result = self._read_executable_result_locked(
            conn, binding=binding, execution=row,
          )
          conn.commit()
          return result
        if row["execution_state"] == "cancelled":
          raise ApprovalExecutableBindingError("decision_mismatch")
        if row["execution_state"] != "unclaimed":
          raise ApprovalExecutableBindingError("execution_outcome_unknown")
        if (
          request.state_version != decision_state_version
          or not approval_is_executable(request)
        ):
          raise ApprovalExecutableBindingError("decision_mismatch")
        cursor = conn.execute(
          """
          UPDATE approval_executable_bindings
          SET execution_state = 'claimed', execution_claim_token = ?,
            execution_decision_state_version = ?
          WHERE approval_id = ? AND job_id = ? AND tool_call_id = ?
            AND nonce = ? AND tenant_storage_id = ? AND operand_digest = ?
            AND execution_state = 'unclaimed'
            AND execution_claim_token IS NULL
            AND execution_decision_state_version IS NULL
            AND execution_result_json IS NULL AND execution_result_digest IS NULL
          """,
          (
            claim_token, decision_state_version, binding.approval_id,
            binding.job_id, binding.tool_call_id, binding.nonce,
            binding.tenant_storage_id, binding.operand_digest,
          ),
        )
        if cursor.rowcount != 1:
          raise ApprovalExecutableBindingError("execution_outcome_unknown")
        conn.execute(
          "DELETE FROM approval_continuation_refusals WHERE approval_id = ?",
          (binding.approval_id,),
        )
        conn.commit()
    return None

  async def _complete_executable_binding_for_executor(
    self,
    *,
    binding: ExecutableApprovalBinding,
    decision_state_version: int,
    claim_token: str,
    tool_result: ToolResult,
  ) -> None:
    """Persist a returned call result, not an assertion of successful effects."""
    # Settlement records the outcome of the already-authorized original attempt;
    # later approval eligibility cannot change what the consumer actually returned.

    if type(claim_token) is not str or not claim_token:
      raise ApprovalExecutableBindingError("claim_token_mismatch")
    if type(decision_state_version) is not int:
      raise ApprovalExecutableBindingError("decision_mismatch")
    if (
      type(tool_result) is not tuple
      or len(tool_result) != 2
      or (tool_result[1] is not None and not isinstance(tool_result[1], dict))
    ):
      raise ApprovalExecutableBindingError("result_mismatch")
    try:
      result_json = _executable_result_json(tool_result)
      result_digest = _executable_result_digest(
        binding, claim_token, decision_state_version, result_json,
      )
    except (TypeError, ValueError):
      raise ApprovalExecutableBindingError("result_mismatch") from None
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _request, row = self._verify_executable_attempt_locked(
          conn, binding=binding,
        )
        if row["execution_claim_token"] != claim_token:
          raise ApprovalExecutableBindingError("claim_token_mismatch")
        if row["execution_decision_state_version"] != decision_state_version:
          raise ApprovalExecutableBindingError("decision_mismatch")
        if row["execution_state"] == "completed":
          existing = self._read_executable_result_locked(
            conn, binding=binding, execution=row,
          )
          if _executable_result_json(existing) != result_json:
            raise ApprovalExecutableBindingError("result_mismatch")
        else:
          cursor = conn.execute(
            """
            UPDATE approval_executable_bindings
            SET execution_state = 'completed', execution_result_json = ?,
              execution_result_digest = ?
            WHERE approval_id = ? AND job_id = ? AND tool_call_id = ?
              AND nonce = ? AND tenant_storage_id = ? AND operand_digest = ?
              AND execution_state = 'claimed' AND execution_claim_token = ?
              AND execution_decision_state_version = ?
              AND execution_result_json IS NULL AND execution_result_digest IS NULL
            """,
            (
              result_json, result_digest, binding.approval_id, binding.job_id,
              binding.tool_call_id, binding.nonce, binding.tenant_storage_id,
              binding.operand_digest, claim_token, decision_state_version,
            ),
          )
          if cursor.rowcount != 1:
            raise ApprovalExecutableBindingError("execution_outcome_unknown")
        conn.commit()

  def _read_executable_result_locked(
    self,
    conn: sqlite3.Connection,
    *,
    binding: ExecutableApprovalBinding,
    execution: sqlite3.Row,
  ) -> ToolResult:
    result_row = conn.execute(
      """
      SELECT execution_result_json FROM approval_executable_bindings
      WHERE approval_id = ? AND job_id = ? AND tool_call_id = ?
        AND nonce = ? AND tenant_storage_id = ? AND operand_digest = ?
        AND execution_state = 'completed'
      """,
      (
        binding.approval_id, binding.job_id, binding.tool_call_id,
        binding.nonce, binding.tenant_storage_id, binding.operand_digest,
      ),
    ).fetchone()
    if result_row is None:
      raise ApprovalExecutableBindingError("result_mismatch")
    try:
      result_json = result_row["execution_result_json"]
      result = _rows.identity_json_loads(result_json)
      if (
        not isinstance(result, list) or len(result) != 2
        or not isinstance(result[0], dict)
        or (result[1] is not None and not isinstance(result[1], dict))
        or type(execution["execution_claim_token"]) is not str
        or not execution["execution_claim_token"]
        or type(execution["execution_decision_state_version"]) is not int
      ):
        raise ApprovalExecutableBindingError("result_mismatch")
      result_digest = _executable_result_digest(
        binding, execution["execution_claim_token"],
        execution["execution_decision_state_version"], result_json,
      )
      if result_digest != execution["execution_result_digest"]:
        raise ApprovalExecutableBindingError("result_mismatch")
      restored = _restore_executable_result(result[0])
    except (TypeError, ValueError):
      raise ApprovalExecutableBindingError("result_mismatch") from None
    return restored, result[1]

  async def get(
    self,
    approval_id: str,
    *,
    owner_user_id: str | tuple[str, ...] | list[str] | set[str] | None = None,
  ) -> ApprovalRequest | None:
    with self._connection() as conn:
      if owner_user_id is not None:
        if isinstance(owner_user_id, str):
          owners = (owner_user_id.strip(),)
        else:
          owners = tuple(str(o).strip() for o in owner_user_id if str(o).strip())
        if not owners:
          return None
        placeholders = ",".join("?" for _ in owners)
        row = conn.execute(
          f"SELECT * FROM approval_requests WHERE approval_id = ? AND user_id IN ({placeholders})",
          (approval_id, *owners),
        ).fetchone()
      else:
        row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
    return self._row_to_request_with_projection(row) if row is not None else None

  async def get_for_run(
    self,
    approval_id: str,
    *,
    owner_user_id: str,
    request_id: str,
  ) -> ApprovalRequest | None:
    """A run's own ask: the row of the approval id the run recorded, only if it is that owner's and that run's.

    A provider's tool call id repeats across runs and within one, so a run never
    finds its ask by it; any other user's or run's row under this id reads as None.
    """
    with self._connection() as conn:
      row = conn.execute(
        "SELECT * FROM approval_requests WHERE approval_id = ? AND user_id = ? AND request_id = ?",
        (approval_id, owner_user_id, request_id),
      ).fetchone()
    return self._row_to_request_with_projection(row) if row is not None else None

  async def update_request(self, request: ApprovalRequest) -> ApprovalRequest:
    request = revalidate_approval_request(request)
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (request.approval_id,),
        ).fetchone()
        if current_row is None:
          raise KeyError(f"approval request not found: {request.approval_id}")
        if _raw_patch_auth.get_claim(
          conn,
          approval_id=request.approval_id,
        ) is not None:
          raise _raw_patch_auth.RawPatchAuthorizationError(
            "claimed raw patch approval cannot be modified"
          )
        current = self._row_to_request(current_row)
        binding_row = conn.execute(
          """
          SELECT approval_id, tool_call_id, tool_name, tenant_storage_id,
            request_args_hash
          FROM approval_executable_bindings WHERE approval_id = ?
          """,
          (request.approval_id,),
        ).fetchone()
        if binding_row is not None:
          _verify_executable_request_identity(binding_row, request)
        identity_fields = (
          "approval_constraint",
          "required_owner_user_id",
          "identity_source",
          "change_set_id",
          "change_hash",
          "base_vector_hash",
          "reviewed_change_binding_digest",
          "review_reference",
          "execution_semantics_digest",
          "approval_reuse_mode",
          "approval_reuse_key",
          "trade_act",
          "trade_instructions",
        )
        if any(
          getattr(current, field_name) != getattr(request, field_name)
          for field_name in identity_fields
        ):
          raise ValueError("approval request identity is immutable")
        conn.execute(
          """
          UPDATE approval_requests SET
            tool_args_redacted = :tool_args_redacted,
            args_hash = :args_hash,
            reason = :reason,
            blast_radius_summary = :blast_radius_summary,
            args_predicate = :args_predicate,
            policy_id = :policy_id,
            policy_version = :policy_version,
            policy_bundle_hash = :policy_bundle_hash,
            persistent_grant_scope = :persistent_grant_scope,
            notification_policy = :notification_policy,
            authorization_mode = :authorization_mode,
            grant_reference = :grant_reference,
            cache_reference = :cache_reference
          WHERE approval_id = :approval_id
          """,
          self._request_to_row(request),
        )
        conn.commit()
    return request

  async def transition_state(
    self,
    approval_id: str,
    state: ApprovalState,
    *,
    expected_state_version: int | None = None,
    expires_at: datetime | None = None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision: str | None = None,
    decision_reason: str | None = None,
  ) -> ApprovalRequest:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if current_row is None:
          raise KeyError(f"approval request not found: {approval_id}")
        if _raw_patch_auth.get_claim(conn, approval_id=approval_id) is not None:
          raise _raw_patch_auth.RawPatchAuthorizationError(
            "claimed raw patch approval cannot transition"
          )
        current = self._row_to_request(current_row)
        if expected_state_version is not None and current.state_version != expected_state_version:
          raise RuntimeError("approval request state_version changed")
        decided_at = self._utc_now() if state in TERMINAL_STATES else current.decided_at
        terminal_decision = decision
        if terminal_decision is None and state in TERMINAL_STATES:
          terminal_decision = state
        updated = replace(
          current,
          state=state,
          state_version=current.state_version + 1,
          expires_at=expires_at if expires_at is not None else current.expires_at,
          decided_at=decided_at,
          decider_id=decider_id if decider_id is not None else current.decider_id,
          decider_role=decider_role if decider_role is not None else current.decider_role,
          decider_caller_kind=None if state == "auto_approved" else current.decider_caller_kind,
          decider_signed_in=None if state == "auto_approved" else current.decider_signed_in,
          decider_connection_id=(
            None if state == "auto_approved" else current.decider_connection_id
          ),
          decision=terminal_decision,
          decision_reason=decision_reason if decision_reason is not None else current.decision_reason,
        )
        if updated.state == "expired":
          conn.execute(
            """
            INSERT OR IGNORE INTO approval_supersessions (
              predecessor_approval_id, successor_approval_id, cause, published_at
            ) VALUES (?, NULL, 'not_recorded', NULL)
            """,
            (approval_id,),
          )
        elif updated.state == "denied":
          now_t = _dt_to_text(self._utc_now())
          conn.execute(
            """
            INSERT OR IGNORE INTO approval_cancellations (
              cancellation_id, approval_id, operation, outcome, request_digest,
              found_state, ended_ask, execution, revoked_grant_ids_json,
              effects_done_at, reason, requested_by, created_at
            ) VALUES (?, ?, 'cancel_undecided', 'applied', ?, ?, 1, NULL, '[]', ?, ?, ?, ?)
            """,
            (
              f"transition:{uuid4().hex}",
              approval_id,
              f"sha256:{hashlib.sha256(approval_id.encode('utf-8')).hexdigest()}",
              current.state,
              now_t,
              decision_reason or "denied",
              decider_id,
              now_t,
            ),
          )
        self._write_request_transition_locked(conn, updated)
        conn.commit()
    await self._emit(self._event_type_for_state(updated.state), updated)
    return updated

  async def park_root_call_pending(
    self,
    *,
    approval_id: str,
    job_id: str,
    tool_call_id: str,
    nonce: str,
    tenant_storage_id: str,
    tool_name: str,
    prepared_call: CanonicalPreparedToolCall,
    dispatch_context: Mapping[str, Any],
    credential_generation_ref: str | None = None,
    turn_id: str | None = None,
    expected_state_version: int | None = None,
    expires_at: datetime | None = None,
  ) -> tuple[ApprovalRequest, str]:
    """Atomically park an executable binding, optionally link its root turn, and publish pending_user.

    Commits all three state transitions in a single SQLite transaction so a crash mid-park
    cannot strand a captured approval request in ``created``.
    """
    payload = _executable_binding_payload(
      approval_id=approval_id,
      job_id=job_id,
      tool_call_id=tool_call_id,
      nonce=nonce,
      tenant_storage_id=tenant_storage_id,
      tool_name=tool_name,
      prepared_call=prepared_call,
      dispatch_context=dispatch_context,
      credential_generation_ref=credential_generation_ref,
    )
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if current_row is None:
          raise KeyError(f"approval request not found: {approval_id}")
        if _raw_patch_auth.get_claim(conn, approval_id=approval_id) is not None:
          raise _raw_patch_auth.RawPatchAuthorizationError(
            "claimed raw patch approval cannot transition"
          )
        current = self._row_to_request(current_row)
        if expected_state_version is not None and current.state_version != expected_state_version:
          raise RuntimeError("approval request state_version changed")
        published_nonce, _expired = self._park_executable_binding_locked(
          conn, payload, policy_generation_ref=None,
        )
        if turn_id is not None:
          self._link_root_turn_executable_binding_locked(
            conn,
            approval_id=approval_id,
            job_id=job_id,
            turn_id=turn_id,
            tool_call_id=tool_call_id,
            nonce=published_nonce,
            tenant_storage_id=tenant_storage_id,
          )
        updated = replace(
          current,
          state="pending_user",
          state_version=current.state_version + 1,
          expires_at=expires_at if expires_at is not None else current.expires_at,
        )
        self._write_request_transition_locked(conn, updated)
        conn.commit()
    await self._emit(self._event_type_for_state(updated.state), updated)
    return updated, published_nonce

  def _write_request_transition_locked(
    self,
    conn: sqlite3.Connection,
    updated: ApprovalRequest,
    *,
    cancellation_compare: Mapping[str, Any] | None = None,
    write_decision_evidence: bool = False,
    verified_passkey: VerifiedPasskeyAssertion | None = None,
    decision_kind: DecisionKind | None = None,
  ) -> sqlite3.Cursor:
    """The only write of approval_requests.state, decision, and the decider columns.

    A vote (`write_decision_evidence`) matches a pending ask at its version. Other terminal
    target writes match approval_id only. Non-terminal target writes
    fence out TERMINAL_STATES in WHERE; cancellation passes cancellation_compare
    so the identity compare-and-set is this statement's WHERE, not a second write.
    """
    predicate = ""
    evidence_sql = ""
    params = self._request_to_row(updated)
    if write_decision_evidence:
      evidence_sql = """,
        decider_passkey_credential_id = :decider_passkey_credential_id,
        passkey_authenticator_data = :passkey_authenticator_data,
        passkey_client_data_json = :passkey_client_data_json,
        passkey_signature = :passkey_signature,
        decision_kind = :decision_kind"""
      params = {
        **params,
        "decider_passkey_credential_id": (
          verified_passkey.credential_id if verified_passkey is not None else None
        ),
        "passkey_authenticator_data": (
          verified_passkey.authenticator_data if verified_passkey is not None else None
        ),
        "passkey_client_data_json": (
          verified_passkey.client_data_json if verified_passkey is not None else None
        ),
        "passkey_signature": (
          verified_passkey.signature if verified_passkey is not None else None
        ),
        "decision_kind": decision_kind,
      }
    if cancellation_compare is not None:
      predicate = """
        AND state IN ('created', 'pending_user')
        AND state_version = :expected_state_version
        AND tool_call_id = :expected_tool_call_id
        AND user_id = :expected_user_id
        AND request_id = :expected_request_id
        AND run_id IS :expected_run_id
        AND session_id = :expected_session_id
        AND LOWER(TRIM(channel)) = :expected_channel"""
      params = {**params, **cancellation_compare}
    elif write_decision_evidence:
      # A vote decides a pending ask at the version it read, or it decides nothing.
      predicate = """
        AND state = 'pending_user'
        AND state_version = :vote_expected_state_version"""
      params = {**params, "vote_expected_state_version": updated.state_version - 1}
    elif updated.state not in TERMINAL_STATES:
      terminal_params = {
        f"terminal_state_{idx}": terminal_state
        for idx, terminal_state in enumerate(sorted(TERMINAL_STATES))
      }
      placeholders = ", ".join(f":{key}" for key in terminal_params)
      predicate = f"\n        AND state NOT IN ({placeholders})"
      params = {**params, **terminal_params}
    cursor = conn.execute(
      f"""
      UPDATE approval_requests SET
        state = :state,
        state_version = :state_version,
        expires_at = :expires_at,
        decided_at = :decided_at,
        decider_id = :decider_id,
        decider_role = :decider_role,
        decider_caller_kind = :decider_caller_kind,
        decider_signed_in = :decider_signed_in,
        decider_connection_id = :decider_connection_id,
        approval_grade = :approval_grade,
        decider_sign_in_method = :decider_sign_in_method,
        decider_signed_in_at = :decider_signed_in_at,
        decider_surface = :decider_surface,
        decision = :decision,
        decision_reason = :decision_reason{evidence_sql}
      WHERE approval_id = :approval_id{predicate}
      """,
      params,
    )
    if write_decision_evidence and cursor.rowcount != 1:
      raise ApprovalNotDecidable(updated.approval_id, "changed")
    if cancellation_compare is None and updated.state not in TERMINAL_STATES and cursor.rowcount != 1:
      raise ValueError(
        f"cannot transition terminal approval request {updated.approval_id} to {updated.state}"
      )
    return cursor

  @staticmethod
  def _close_notification_outbox_locked(
    conn: sqlite3.Connection, approval_id: str, now_text: str | None,
  ) -> None:
    conn.execute(
      """
      UPDATE approval_notification_outbox
      SET closed_from = state,
          state = 'closed',
          unknown_cause = NULL,
          updated_at = ?
      WHERE approval_id = ?
        AND state IN ('owed', 'pending', 'failed_retryable', 'delivery_unknown')
      """,
      (now_text, approval_id),
    )

  @staticmethod
  def _cancellation_request_digest(
    *,
    operation: CancellationOperation,
    approval_id: str,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None,
    decider_role: str | None,
    decision_reason: str,
    requested_by: str | None,
    autonomous_delivery: Mapping[str, Any] | None,
  ) -> str:
    payload = {
      "operation": operation,
      "approval_id": approval_id,
      "expected_tool_call_id": expected_tool_call_id,
      "expected_user_id": expected_user_id,
      "expected_request_id": expected_request_id,
      "expected_run_id": expected_run_id,
      "expected_session_id": expected_session_id,
      "expected_channel": str(expected_channel or "").strip().lower(),
      "decider_id": decider_id,
      "decider_role": decider_role,
      "decision_reason": decision_reason,
      "requested_by": requested_by,
      "autonomous_delivery": dict(autonomous_delivery) if autonomous_delivery is not None else None,
    }
    return hashlib.sha256(_rows.identity_json_dumps(payload).encode("utf-8")).hexdigest()

  async def _execute_cancellation(
    self,
    operation: CancellationOperation,
    approval_id: str,
    *,
    cancellation_id: str,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str,
    requested_by: str | None = None,
    autonomous_delivery: Mapping[str, Any] | None = None,
  ) -> CancellationOutcome:
    if not str(cancellation_id or "").strip():
      raise ValueError("cancellation_id is required")
    normalized_delivery = (
      _normalize_autonomous_approval_delivery_context(autonomous_delivery)
      if autonomous_delivery is not None
      else None
    )
    digest = self._cancellation_request_digest(
      operation=operation,
      approval_id=approval_id,
      expected_tool_call_id=expected_tool_call_id,
      expected_user_id=expected_user_id,
      expected_request_id=expected_request_id,
      expected_run_id=expected_run_id,
      expected_session_id=expected_session_id,
      expected_channel=expected_channel,
      decider_id=decider_id,
      decider_role=decider_role,
      decision_reason=decision_reason,
      requested_by=requested_by,
      autonomous_delivery=normalized_delivery,
    )
    revoked_grant_rows: list[sqlite3.Row] = []
    emitted_denied = False
    now = self._utc_now()
    now_text = _dt_to_text(now)
    updated: ApprovalRequest | None = None
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        # 1. Replay lookup comes FIRST, before any reservation check (§3.3 / §4.6).
        existing = conn.execute(
          "SELECT * FROM approval_cancellations WHERE cancellation_id = ?",
          (cancellation_id,),
        ).fetchone()
        if existing is not None:
          if existing["request_digest"] != digest or existing["approval_id"] != approval_id or existing["operation"] != operation:
            conn.commit()
            return CancellationOutcome(
              cancellation_id=cancellation_id,
              approval_id=approval_id,
              operation=operation,
              outcome="refused",
              found_state=str(existing["found_state"]),
              ended_ask=False,
              refusal_code="cancellation_id_reused",
            )
          req_row = conn.execute(
            "SELECT * FROM approval_requests WHERE approval_id = ?",
            (approval_id,),
          ).fetchone()
          req_obj = self._row_to_request(req_row) if req_row is not None else None
          revoked_ids = tuple(_rows.identity_json_loads(existing["revoked_grant_ids_json"]))
          conn.commit()
          stored_outcome: CancellationOutcomeKind = existing["outcome"]
          return CancellationOutcome(
            cancellation_id=cancellation_id,
            approval_id=approval_id,
            operation=operation,
            outcome=stored_outcome,
            found_state=str(existing["found_state"]),
            ended_ask=bool(existing["ended_ask"]),
            request=req_obj,
            execution=existing["execution"],
            revoked_grant_ids=revoked_ids,
            effects_owed=(stored_outcome == "applied" and existing["effects_done_at"] is None),
            refusal_code="identity_mismatch" if stored_outcome == "refused" else None,
          )

        # 2. Reservation check (transient refusal: raised, not recorded).
        self._require_unreserved_autonomous_publication(conn, approval_id)
        current_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if current_row is None:
          conn.rollback()
          raise KeyError(f"approval request not found: {approval_id}")
        current = self._row_to_request(current_row)
        normalized_expected_channel = str(expected_channel or "").strip().lower()
        identity_matches = all((
          current.tool_call_id == expected_tool_call_id,
          current.user_id == expected_user_id,
          current.request_id == expected_request_id,
          current.run_id == expected_run_id,
          current.session_id == expected_session_id,
          str(current.channel or "").strip().lower() == normalized_expected_channel,
        ))
        outcome_kind, will_end_ask = cancellation_outcome(
          operation, current.state, identity_matches=identity_matches,
        )
        if outcome_kind == "refused":
          conn.execute(
            """
            INSERT INTO approval_cancellations (
              cancellation_id, approval_id, operation, outcome, request_digest,
              found_state, ended_ask, execution, revoked_grant_ids_json,
              effects_done_at, reason, requested_by, created_at
            ) VALUES (?, ?, ?, 'refused', ?, ?, 0, NULL, '[]', NULL, ?, ?, ?)
            """,
            (cancellation_id, approval_id, operation, digest, current.state, decision_reason, requested_by, now_text),
          )
          conn.commit()
          return CancellationOutcome(
            cancellation_id=cancellation_id,
            approval_id=approval_id,
            operation=operation,
            outcome="refused",
            found_state=current.state,
            ended_ask=False,
            request=current,
            refusal_code="identity_mismatch",
          )

        if outcome_kind == "lost":
          # Lost cancel_undecided: record only. No state, fence, grant or binding write.
          conn.execute(
            """
            INSERT INTO approval_cancellations (
              cancellation_id, approval_id, operation, outcome, request_digest,
              found_state, ended_ask, execution, revoked_grant_ids_json,
              effects_done_at, reason, requested_by, created_at
            ) VALUES (?, ?, ?, 'lost', ?, ?, 0, NULL, '[]', NULL, ?, ?, ?)
            """,
            (cancellation_id, approval_id, operation, digest, current.state, decision_reason, requested_by, now_text),
          )
          conn.commit()
          return CancellationOutcome(
            cancellation_id=cancellation_id,
            approval_id=approval_id,
            operation=operation,
            outcome="lost",
            found_state=current.state,
            ended_ask=False,
            request=current,
          )

        # Applied (either ending an undecided ask, or quarantining a terminal ask).
        if will_end_ask and _raw_patch_auth.get_claim(conn, approval_id=approval_id) is not None:
          conn.rollback()
          raise _raw_patch_auth.RawPatchAuthorizationError(
            "claimed raw patch approval cannot be cancelled"
          )

        # Insert the cancellation record first so §4.1 triggers see it before fence/state writes.
        conn.execute(
          """
          INSERT INTO approval_cancellations (
            cancellation_id, approval_id, operation, outcome, request_digest,
            found_state, ended_ask, execution, revoked_grant_ids_json,
            effects_done_at, reason, requested_by, created_at
          ) VALUES (?, ?, ?, 'applied', ?, ?, ?, NULL, '[]', NULL, ?, ?, ?)
          """,
          (
            cancellation_id, approval_id, operation, digest, current.state,
            1 if will_end_ask else 0, decision_reason, requested_by, now_text,
          ),
        )
        revoked_grant_rows = self._fence_and_revoke_cancellation_grants_locked(
          conn, approval_id, now,
        )
        revoked_ids = tuple(str(r["grant_id"]) for r in revoked_grant_rows)
        updated = current
        if will_end_ask:
          updated = replace(
            current,
            state="denied",
            state_version=current.state_version + 1,
            decided_at=now,
            decider_id=decider_id if decider_id is not None else current.decider_id,
            decider_role=decider_role if decider_role is not None else current.decider_role,
            decider_caller_kind=None,
            decider_signed_in=None,
            decider_connection_id=None,
            decision="denied",
            decision_reason=decision_reason,
          )
          cursor = self._write_request_transition_locked(
            conn,
            updated,
            cancellation_compare={
              "expected_state_version": current.state_version,
              "expected_tool_call_id": expected_tool_call_id,
              "expected_user_id": expected_user_id,
              "expected_request_id": expected_request_id,
              "expected_run_id": expected_run_id,
              "expected_session_id": expected_session_id,
              "expected_channel": normalized_expected_channel,
            },
          )
          if cursor.rowcount != 1:
            conn.rollback()
            raise RuntimeError("approval cancellation compare-and-set failed")
          emitted_denied = True

        # Cancel any unclaimed binding and determine execution status.
        binding_row = conn.execute(
          "SELECT execution_state FROM approval_executable_bindings WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        execution: CancellationExecution
        if will_end_ask:
          if binding_row is not None and binding_row["execution_state"] == "unclaimed":
            conn.execute(
              "UPDATE approval_executable_bindings SET execution_state = 'cancelled' WHERE approval_id = ? AND execution_state = 'unclaimed'",
              (approval_id,),
            )
          execution = "prevented"
        elif binding_row is None:
          execution = "live"
        elif binding_row["execution_state"] in ("unclaimed", "cancelled"):
          conn.execute(
            "UPDATE approval_executable_bindings SET execution_state = 'cancelled' WHERE approval_id = ? AND execution_state = 'unclaimed'",
            (approval_id,),
          )
          execution = "prevented"
        elif binding_row["execution_state"] == "claimed":
          execution = "already_claimed"
        else:
          execution = "completed"

        self._close_notification_outbox_locked(conn, approval_id, now_text)
        if will_end_ask and normalized_delivery is not None:
          _insert_autonomous_approval_delivery_in_transaction(
            conn,
            clock_ns=self._clock_ns,
            request=updated,
            delivery=normalized_delivery,
            approved=False,
            vote=None,
          )
        conn.execute(
          """
          UPDATE approval_cancellations
          SET execution = ?, revoked_grant_ids_json = ?
          WHERE cancellation_id = ?
          """,
          (execution, _rows.identity_json_dumps(list(revoked_ids)), cancellation_id),
        )
        conn.commit()

    # Best-effort audit emissions outside the SQLite write transaction.
    for row in revoked_grant_rows:
      grant = replace(self._row_to_grant(row), revoked_at=now)
      try:
        await self._emit_grant("persistent_grant_revoked", grant, request=updated)
      except asyncio.CancelledError:
        await self._emit_grant("persistent_grant_revoked", grant, request=updated)
    if emitted_denied and updated is not None:
      if normalized_delivery is None:
        await self._emit("denied", updated)
      elif callable(getattr(self._audit_emitter, "emit_audit_for_lifecycle_event", None)):
        await self.ensure_autonomous_approval_delivery_audited(
          updated.approval_id,
          tool_call_id=normalized_delivery["tool_call_id"],
          nonce=normalized_delivery["nonce"],
        )
    return CancellationOutcome(
      cancellation_id=cancellation_id,
      approval_id=approval_id,
      operation=operation,
      outcome="applied",
      found_state=current.state,
      ended_ask=will_end_ask,
      request=updated,
      execution=execution,
      revoked_grant_ids=revoked_ids,
      effects_owed=True,
    )

  async def cancel_undecided(
    self,
    approval_id: str,
    *,
    cancellation_id: str,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str,
    requested_by: str | None = None,
    autonomous_delivery: Mapping[str, Any] | None = None,
  ) -> CancellationOutcome:
    """Cancel an undecided ask by id; a decided ask is left untouched and returns Lost."""
    return await self._execute_cancellation(
      "cancel_undecided",
      approval_id,
      cancellation_id=cancellation_id,
      expected_tool_call_id=expected_tool_call_id,
      expected_user_id=expected_user_id,
      expected_request_id=expected_request_id,
      expected_run_id=expected_run_id,
      expected_session_id=expected_session_id,
      expected_channel=expected_channel,
      decider_id=decider_id,
      decider_role=decider_role,
      decision_reason=decision_reason,
      requested_by=requested_by,
      autonomous_delivery=autonomous_delivery,
    )

  async def quarantine_ask(
    self,
    approval_id: str,
    *,
    cancellation_id: str,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str,
    requested_by: str | None = None,
    autonomous_delivery: Mapping[str, Any] | None = None,
  ) -> CancellationOutcome:
    """Cancel an undecided ask, or fence/revoke/stop an unclaimed call on a decided ask."""
    return await self._execute_cancellation(
      "quarantine_ask",
      approval_id,
      cancellation_id=cancellation_id,
      expected_tool_call_id=expected_tool_call_id,
      expected_user_id=expected_user_id,
      expected_request_id=expected_request_id,
      expected_run_id=expected_run_id,
      expected_session_id=expected_session_id,
      expected_channel=expected_channel,
      decider_id=decider_id,
      decider_role=decider_role,
      decision_reason=decision_reason,
      requested_by=requested_by,
      autonomous_delivery=autonomous_delivery,
    )

  async def successor_of(self, approval_id: str) -> ApprovalSupersession | None:
    """Return the supersession row naming what replaced `approval_id`, if any (§3.1/§5)."""
    with self._connection() as conn:
      row = conn.execute(
        """
        SELECT predecessor_approval_id, successor_approval_id, cause, published_at
        FROM approval_supersessions
        WHERE predecessor_approval_id = ?
        """,
        (approval_id,),
      ).fetchone()
    if row is None:
      return None
    return ApprovalSupersession(
      predecessor_approval_id=str(row["predecessor_approval_id"]),
      successor_approval_id=str(row["successor_approval_id"]) if row["successor_approval_id"] is not None else None,
      cause=row["cause"],
      published_at=str(row["published_at"]) if row["published_at"] is not None else None,
    )

  def ask_ended_by_sync(self, approval_id: str) -> AskEndedBy:
    """Synchronous authoritative read of what ended `approval_id` (§3.3/§5)."""
    with self._connection() as conn:
      req = conn.execute(
        "SELECT state, decision_reason FROM approval_requests WHERE approval_id = ?",
        (approval_id,),
      ).fetchone()
      if req is None:
        raise KeyError(f"approval request not found: {approval_id}")
      quarantined = (
        conn.execute(
          """
          SELECT 1
          FROM approval_cancellations
          WHERE approval_id = ? AND operation = 'quarantine_ask' AND outcome = 'applied'
          LIMIT 1
          """,
          (approval_id,),
        ).fetchone()
        is not None
      )
      state = str(req["state"])
      if state in ("created", "pending_user"):
        return AskEndedBy(kind="undecided", quarantined=quarantined)
      if state in ("auto_approved", "auto_denied"):
        return AskEndedBy(kind="policy", reason=req["decision_reason"], quarantined=quarantined)
      if state == "expired":
        sup = conn.execute(
          "SELECT successor_approval_id, cause FROM approval_supersessions WHERE predecessor_approval_id = ?",
          (approval_id,),
        ).fetchone()
        if sup is None or sup["cause"] == "not_recorded":
          return AskEndedBy(kind="not_recorded", quarantined=quarantined)
        return AskEndedBy(
          kind="superseded",
          successor_approval_id=str(sup["successor_approval_id"]),
          reason=str(sup["cause"]),
          quarantined=quarantined,
        )
      vote = conn.execute(
        "SELECT vote_id, decision_reason FROM approval_votes WHERE approval_id = ? LIMIT 1",
        (approval_id,),
      ).fetchone()
      if vote is not None:
        return AskEndedBy(
          kind="vote",
          vote_id=str(vote["vote_id"]),
          reason=vote["decision_reason"],
          quarantined=quarantined,
        )
      cancel = conn.execute(
        """
        SELECT cancellation_id, operation, outcome, reason
        FROM approval_cancellations
        WHERE approval_id = ? AND ended_ask = 1
        LIMIT 1
        """,
        (approval_id,),
      ).fetchone()
      if cancel is not None:
        if cancel["outcome"] == "not_recorded":
          return AskEndedBy(kind="not_recorded", reason=cancel["reason"], quarantined=quarantined)
        return AskEndedBy(
          kind="cancellation",
          cancellation_id=str(cancel["cancellation_id"]),
          operation=str(cancel["operation"]),
          reason=str(cancel["reason"]),
          quarantined=quarantined,
        )
      return AskEndedBy(kind="not_recorded", quarantined=quarantined)

  async def ask_ended_by(self, approval_id: str) -> AskEndedBy:
    """Authoritative read of what ended `approval_id` (§3.3/§5)."""
    return self.ask_ended_by_sync(approval_id)

  async def mark_cancellation_effects_done(self, cancellation_id: str) -> bool:
    """Mark caller-side cancellation effects done so subsequent replays return effects_owed=False."""
    now_text = _dt_to_text(self._utc_now())
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
          """
          UPDATE approval_cancellations
          SET effects_done_at = COALESCE(effects_done_at, ?)
          WHERE cancellation_id = ? AND outcome = 'applied'
          """,
          (now_text, cancellation_id),
        )
        conn.commit()
    return cursor.rowcount == 1

  @staticmethod
  def _fence_and_revoke_cancellation_grants_locked(
    conn: sqlite3.Connection, approval_id: str, now: datetime,
  ) -> list[sqlite3.Row]:
    if conn.execute(
      "SELECT 1 FROM approval_cancellations WHERE approval_id = ? AND outcome IN ('applied', 'not_recorded') LIMIT 1",
      (approval_id,),
    ).fetchone() is None:
      now_t = _dt_to_text(now)
      state_row = conn.execute(
        "SELECT state FROM approval_requests WHERE approval_id = ?",
        (approval_id,),
      ).fetchone()
      actual_found_state = str(state_row["state"]) if state_row is not None else "unknown"
      conn.execute(
        """
        INSERT INTO approval_cancellations (
          cancellation_id, approval_id, operation, outcome, request_digest,
          found_state, ended_ask, execution, revoked_grant_ids_json,
          effects_done_at, reason, requested_by, created_at
        ) VALUES (?, ?, 'quarantine_ask', 'applied', '', ?, 0, NULL, '[]', ?, 'cancellation_fence', NULL, ?)
        """,
        (f"fence:{uuid4().hex}", approval_id, actual_found_state, now_t, now_t),
      )
    conn.execute(
      """
      INSERT OR IGNORE INTO persistent_grant_cancellation_fences (
        approval_id, fenced_at
      ) VALUES (?, ?)
      """,
      (approval_id, _dt_to_text(now)),
    )
    rows = conn.execute(
      """
      SELECT * FROM persistent_grants
      WHERE granted_via_approval_id = ? AND revoked_at IS NULL
      """,
      (approval_id,),
    ).fetchall()
    conn.execute(
      """
      UPDATE persistent_grants SET revoked_at = ?
      WHERE granted_via_approval_id = ? AND revoked_at IS NULL
      """,
      (_dt_to_text(now), approval_id),
    )
    return rows

  async def terminalize_pending_for_cancellation(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
    decider_id: str | None = None,
    decider_role: str | None = None,
    decision_reason: str,
    autonomous_delivery: Mapping[str, Any] | None = None,
  ) -> tuple[ApprovalRequest, bool, bool]:
    """Atomically deny a still-pending approval without quorum semantics.

    Cancellation is a lifecycle boundary, not an approval vote. Serializing
    the full durable-identity join, pending-state check, and terminal transition
    in one SQLite write transaction prevents cross-run mutation and release
    after the owning run has begun teardown.
    """

    normalized_delivery = (
      _normalize_autonomous_approval_delivery_context(
        autonomous_delivery
      )
      if autonomous_delivery is not None
      else None
    )
    transitioned = False
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._require_unreserved_autonomous_publication(conn, approval_id)
        current_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if current_row is None:
          conn.rollback()
          raise KeyError(f"approval request not found: {approval_id}")
        current = self._row_to_request(current_row)
        normalized_expected_channel = str(expected_channel or "").strip().lower()
        identity_matches = all((
          current.tool_call_id == expected_tool_call_id,
          current.user_id == expected_user_id,
          current.request_id == expected_request_id,
          current.run_id == expected_run_id,
          current.session_id == expected_session_id,
          str(current.channel or "").strip().lower() == normalized_expected_channel,
        ))
        if not identity_matches:
          conn.commit()
          return current, False, False
        if current.state != "pending_user":
          conn.commit()
          return current, False, True
        if _raw_patch_auth.get_claim(conn, approval_id=approval_id) is not None:
          conn.rollback()
          raise _raw_patch_auth.RawPatchAuthorizationError(
            "claimed raw patch approval cannot be cancelled"
          )
        now = self._utc_now()
        now_t = _dt_to_text(now)
        conn.execute(
          """
          INSERT OR IGNORE INTO approval_cancellations (
            cancellation_id, approval_id, operation, outcome, request_digest,
            found_state, ended_ask, execution, revoked_grant_ids_json,
            effects_done_at, reason, requested_by, created_at
          ) VALUES (?, ?, 'cancel_undecided', 'applied', ?, ?, 1, 'prevented', '[]', ?, ?, ?, ?)
          """,
          (
            f"terminalize_cancel:{uuid4().hex}",
            approval_id,
            f"sha256:{hashlib.sha256(approval_id.encode('utf-8')).hexdigest()}",
            current.state,
            now_t,
            decision_reason,
            decider_id,
            now_t,
          ),
        )
        revoked_grant_rows = self._fence_and_revoke_cancellation_grants_locked(
          conn, approval_id, now,
        )
        updated = replace(
          current,
          state="denied",
          state_version=current.state_version + 1,
          decided_at=now,
          decider_id=decider_id if decider_id is not None else current.decider_id,
          decider_role=decider_role if decider_role is not None else current.decider_role,
          decider_caller_kind=None,
          decider_signed_in=None,
          decider_connection_id=None,
          decision="denied",
          decision_reason=decision_reason,
        )
        cursor = self._write_request_transition_locked(
          conn,
          updated,
          cancellation_compare={
            "expected_state_version": current.state_version,
            "expected_tool_call_id": expected_tool_call_id,
            "expected_user_id": expected_user_id,
            "expected_request_id": expected_request_id,
            "expected_run_id": expected_run_id,
            "expected_session_id": expected_session_id,
            "expected_channel": normalized_expected_channel,
          },
        )
        if cursor.rowcount != 1:
          conn.rollback()
          raise RuntimeError("approval cancellation compare-and-set failed")
        conn.execute(
          """
          UPDATE approval_executable_bindings
          SET execution_state = 'cancelled'
          WHERE approval_id = ? AND execution_state = 'unclaimed'
          """,
          (approval_id,),
        )
        if normalized_delivery is not None:
          _insert_autonomous_approval_delivery_in_transaction(
            conn,
            clock_ns=self._clock_ns,
            request=updated,
            delivery=normalized_delivery,
            approved=False,
            vote=None,
          )
        conn.commit()
        transitioned = True
    if transitioned:
      for row in revoked_grant_rows:
        grant = replace(self._row_to_grant(row), revoked_at=now)
        try:
          await self._emit_grant(
            "persistent_grant_revoked",
            grant,
            request=updated,
          )
        except asyncio.CancelledError:
          await self._emit_grant(
            "persistent_grant_revoked",
            grant,
            request=updated,
          )
      if normalized_delivery is None:
        await self._emit("denied", updated)
      elif callable(getattr(
        self._audit_emitter,
        "emit_audit_for_lifecycle_event",
        None,
      )):
        await self.ensure_autonomous_approval_delivery_audited(
          updated.approval_id,
          tool_call_id=normalized_delivery["tool_call_id"],
          nonce=normalized_delivery["nonce"],
        )
    return updated, transitioned, True

  def reconcile_cancelled_parked_approval_sync(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str | None = None,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str,
    expected_session_id: str,
    expected_channel: str | None,
    run_cancelled: bool,
  ) -> ApprovalRequest | None:
    """Startup reconciliation for a parked autonomous run and its approval row."""
    with self._connection() as conn:
      conn.execute("BEGIN IMMEDIATE")
      current_row = conn.execute(
        "SELECT * FROM approval_requests WHERE approval_id = ?",
        (approval_id,),
      ).fetchone()
      if current_row is None:
        conn.commit()
        return None
      current = self._row_to_request(current_row)
      normalized_expected_channel = str(expected_channel or "").strip().lower()
      identity_matches = all((
        expected_tool_call_id is None or current.tool_call_id == expected_tool_call_id,
        current.user_id == expected_user_id,
        current.request_id == expected_request_id,
        current.run_id == expected_run_id,
        current.session_id == expected_session_id,
        str(current.channel or "").strip().lower() == normalized_expected_channel,
      ))
      if not identity_matches:
        conn.commit()
        return None
      self._require_unreserved_autonomous_publication(
        conn, approval_id=approval_id,
      )
      if (
        run_cancelled
        and current.state == "pending_user"
        and _raw_patch_auth.get_claim(conn, approval_id=approval_id) is None
      ):
        now = self._utc_now()
        now_t = _dt_to_text(now)
        conn.execute(
          """
          INSERT OR IGNORE INTO approval_cancellations (
            cancellation_id, approval_id, operation, outcome, request_digest,
            found_state, ended_ask, execution, revoked_grant_ids_json,
            effects_done_at, reason, requested_by, created_at
          ) VALUES (?, ?, 'cancel_undecided', 'applied', ?, ?, 1, 'prevented', '[]', ?, ?, ?, ?)
          """,
          (
            f"reconcile_cancel:{uuid4().hex}",
            approval_id,
            f"sha256:{hashlib.sha256(approval_id.encode('utf-8')).hexdigest()}",
            current.state,
            now_t,
            RUN_CANCELLED_REASON,
            expected_user_id,
            now_t,
          ),
        )
        revoked_grant_rows = self._fence_and_revoke_cancellation_grants_locked(
          conn, approval_id, now,
        )
        updated = replace(
          current,
          state="denied",
          state_version=current.state_version + 1,
          decided_at=now,
          decider_id=expected_user_id,
          decision="denied",
          decision_reason=RUN_CANCELLED_REASON,
        )
        cursor = self._write_request_transition_locked(
          conn,
          updated,
          cancellation_compare={
            "expected_state_version": current.state_version,
            "expected_tool_call_id": current.tool_call_id,
            "expected_user_id": expected_user_id,
            "expected_request_id": expected_request_id,
            "expected_run_id": expected_run_id,
            "expected_session_id": expected_session_id,
            "expected_channel": normalized_expected_channel,
          },
        )
        if cursor.rowcount != 1:
          conn.rollback()
          latest = conn.execute(
            "SELECT * FROM approval_requests WHERE approval_id = ?",
            (approval_id,),
          ).fetchone()
          return self._row_to_request(latest) if latest is not None else None
        conn.execute(
          """
          UPDATE approval_executable_bindings
          SET execution_state = 'cancelled'
          WHERE approval_id = ? AND execution_state = 'unclaimed'
          """,
          (approval_id,),
        )
        conn.commit()
      else:
        conn.commit()
        return current
    if self._audit_emitter is not None:
      async def emit_cancellation() -> None:
        for row in revoked_grant_rows:
          await self._emit_grant(
            "persistent_grant_revoked",
            replace(self._row_to_grant(row), revoked_at=now),
            request=updated,
          )
        await self._emit("denied", updated)

      try:
        loop = asyncio.get_running_loop()
      except RuntimeError:
        asyncio.run(emit_cancellation())
      else:
        task = loop.create_task(emit_cancellation())
        self._cancellation_audit_tasks.add(task)
        task.add_done_callback(self._cancellation_audit_tasks.discard)
    return updated

  async def abort_unpublished_approval(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str,
    expected_session_id: str,
    expected_channel: str | None,
    decision_reason: str,
  ) -> tuple[ApprovalRequest, bool, bool]:
    """Deny an admitted request that unwound before live publication."""
    transitioned = False
    revoked_grant_rows: list[sqlite3.Row] = []
    now = self._utc_now()
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if current_row is None:
          conn.commit()
          raise KeyError(f"approval request not found: {approval_id}")
        current = self._row_to_request(current_row)
        normalized_expected_channel = str(expected_channel or "").strip().lower()
        identity_matches = all((
          current.tool_call_id == expected_tool_call_id,
          current.user_id == expected_user_id,
          current.request_id == expected_request_id,
          current.run_id == expected_run_id,
          current.session_id == expected_session_id,
          str(current.channel or "").strip().lower() == normalized_expected_channel,
        ))
        if not identity_matches:
          conn.commit()
          return current, False, False
        if _raw_patch_auth.get_claim(conn, approval_id=approval_id) is not None:
          conn.rollback()
          raise _raw_patch_auth.RawPatchAuthorizationError(
            "claimed raw patch approval cannot be aborted"
          )
        updated = current
        will_end = current.state not in TERMINAL_STATES
        conn.execute(
          """
          INSERT INTO approval_cancellations (
            cancellation_id, approval_id, operation, outcome, request_digest,
            found_state, ended_ask, execution, revoked_grant_ids_json,
            effects_done_at, reason, requested_by, created_at
          ) VALUES (?, ?, 'quarantine_ask', 'applied', '', ?, ?, 'prevented', '[]', ?, ?, NULL, ?)
          """,
          (f"abort:{uuid4().hex}", approval_id, current.state, 1 if will_end else 0, _dt_to_text(now), decision_reason, _dt_to_text(now)),
        )
        if will_end:
          updated = replace(
            current,
            state="denied",
            state_version=current.state_version + 1,
            decided_at=now,
            decision="denied",
            decision_reason=decision_reason,
          )
          self._write_request_transition_locked(conn, updated)
          transitioned = True
        revoked_grant_rows = self._fence_and_revoke_cancellation_grants_locked(
          conn, approval_id, now,
        )
        conn.execute(
          """
          UPDATE approval_executable_bindings
          SET execution_state = 'cancelled'
          WHERE approval_id = ? AND execution_state = 'unclaimed'
          """,
          (approval_id,),
        )
        self._close_notification_outbox_locked(conn, approval_id, _dt_to_text(now))
        conn.commit()
    if transitioned:
      await self._emit("denied", updated)
    for row in revoked_grant_rows:
      await self._emit_grant(
        "persistent_grant_revoked",
        replace(self._row_to_grant(row), revoked_at=now),
        request=updated,
      )
    return updated, transitioned, True

  async def record_vote(self, approval_id: str, vote: ApprovalVote) -> ApprovalRequest:
    outcome = await self._record_vote(
      approval_id,
      vote,
      autonomous_delivery=None,
    )
    return outcome.request

  async def record_vote_typed(
    self,
    approval_id: str,
    vote: ApprovalVote,
    *,
    autonomous_delivery: Mapping[str, Any] | None = None,
    passkey_assertion: PasskeyAssertionInput | Mapping[str, object] | None = None,
    _keeper_passkey_registry: PasskeyRegistryStore | None = None,
    _keeper_passkey_rp_config: PasskeyRpConfig | None = None,
  ) -> VoteOutcome:
    """Record a vote and return its typed outcome directly from the SQLite write."""
    return await self._record_vote(
      approval_id,
      vote,
      autonomous_delivery=autonomous_delivery,
      passkey_assertion=passkey_assertion,
      keeper_passkey_registry=_keeper_passkey_registry,
      keeper_passkey_rp_config=_keeper_passkey_rp_config,
    )

  async def record_vote_with_passkey(
    self,
    approval_id: str,
    vote: ApprovalVote,
    *,
    passkey_assertion: PasskeyAssertionInput | Mapping[str, object] | None = None,
    _keeper_passkey_registry: PasskeyRegistryStore | None = None,
    _keeper_passkey_rp_config: PasskeyRpConfig | None = None,
  ) -> ApprovalRequest:
    outcome = await self._record_vote(
      approval_id,
      vote,
      autonomous_delivery=None,
      passkey_assertion=passkey_assertion,
      keeper_passkey_registry=_keeper_passkey_registry,
      keeper_passkey_rp_config=_keeper_passkey_rp_config,
    )
    return outcome.request

  async def record_vote_with_autonomous_delivery(
    self,
    approval_id: str,
    vote: ApprovalVote,
    *,
    delivery: Mapping[str, Any],
    passkey_assertion: PasskeyAssertionInput | Mapping[str, object] | None = None,
    _keeper_passkey_registry: PasskeyRegistryStore | None = None,
    _keeper_passkey_rp_config: PasskeyRpConfig | None = None,
  ) -> ApprovalRequest:
    outcome = await self._record_vote(
      approval_id,
      vote,
      autonomous_delivery=delivery,
      passkey_assertion=passkey_assertion,
      keeper_passkey_registry=_keeper_passkey_registry,
      keeper_passkey_rp_config=_keeper_passkey_rp_config,
    )
    return outcome.request

  async def _record_vote(
    self,
    approval_id: str,
    vote: ApprovalVote,
    *,
    autonomous_delivery: Mapping[str, Any] | None,
    passkey_assertion: PasskeyAssertionInput | Mapping[str, object] | None = None,
    keeper_passkey_registry: PasskeyRegistryStore | None = None,
    keeper_passkey_rp_config: PasskeyRpConfig | None = None,
  ) -> VoteOutcome:
    parsed_assertion = (
      PasskeyAssertionInput.parse(passkey_assertion)
      if passkey_assertion is not None
      else None
    )
    if vote.approval_id != approval_id:
      if parsed_assertion is not None:
        raise PasskeyError("passkey_assertion_refused")
      raise ValueError("approval vote identity does not match request")
    if parsed_assertion is not None and (
      vote.decision != "approved"
      or vote.caller_kind != "human"
      or vote.decider_signed_in is not True
    ):
      raise PasskeyError("passkey_assertion_refused")
    normalized_delivery = (
      _normalize_autonomous_approval_delivery_context(
        autonomous_delivery
      )
      if autonomous_delivery is not None
      else None
    )
    if normalized_delivery is not None:
      existing_delivery = (
        await self.get_autonomous_approval_delivery(
          approval_id,
          tool_call_id=normalized_delivery["tool_call_id"],
          nonce=normalized_delivery["nonce"],
        )
      )
      if existing_delivery is not None:
        expected_decision = vote.decision == "approved"
        expected_delivery = {
          **normalized_delivery,
          "approval_id": approval_id,
          "approved": expected_decision,
          "allow_tool_type": False,
        }
        async with self._lock:
          with self._connection() as conn:
            retry_row = conn.execute(
              "SELECT * FROM approval_requests WHERE approval_id = ?",
              (approval_id,),
            ).fetchone()
        current = self._row_to_request(retry_row) if retry_row is not None else None
        has_passkey_context = (
          parsed_assertion is not None
          or (retry_row is not None and retry_row["decider_passkey_credential_id"] is not None)
        )
        if any(
          existing_delivery[field_name] != expected_value
          for field_name, expected_value
          in expected_delivery.items()
        ):
          if has_passkey_context:
            raise PasskeyError("passkey_assertion_refused")
          raise ValueError(
            "autonomous approval delivery retry identity changed"
          )
        expected_state = (
          "approved" if expected_decision else "denied"
        )
        if (
          current is None
          or retry_row is None
          or current.state != expected_state
          or current.decision != expected_state
          or current.decider_id != vote.decider_id
          or not _matches_stored_passkey_row(retry_row, parsed_assertion)
        ):
          if has_passkey_context:
            raise PasskeyError("passkey_assertion_refused")
          raise ValueError(
            "autonomous approval delivery retry decision changed"
          )
        await self.ensure_autonomous_approval_delivery_audited(
          approval_id,
          tool_call_id=normalized_delivery["tool_call_id"],
          nonce=normalized_delivery["nonce"],
        )
        return VoteOutcome(status="replayed", request=current)
    emitted_vote = False
    terminal_event: str | None = None
    updated: ApprovalRequest
    async with self._lock:
      # Step 0 (§3.4): answer an exact resend or refuse a terminal conflict BEFORE
      # touching any passkey sign count.
      with self._connection() as conn:
        pre_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if pre_row is None:
          raise KeyError(f"approval request not found: {approval_id}")
        pre_current = self._row_to_request(pre_row)
        if vote.decider_connection_id is not None:
          self._require_connection_admits(
            conn, risk_user_id=pre_current.user_id,
            connection_id=vote.decider_connection_id,
            approving=vote.decision == "approved",
          )
        if (
          normalized_delivery is not None
          and pre_current.tool_call_id != normalized_delivery["tool_call_id"]
        ):
          if parsed_assertion is not None:
            raise PasskeyError("passkey_assertion_refused")
          raise ValueError(
            "autonomous approval delivery tool-call identity changed"
          )
        if pre_current.state in TERMINAL_STATES:
          if parsed_assertion is None and pre_row["decider_passkey_credential_id"] is None:
            status: Literal["replayed", "lost"] = (
              "replayed"
              if (
                pre_current.state == vote.decision
                and pre_current.decider_id == vote.decider_id
                and pre_current.decision == vote.decision
              )
              else "lost"
            )
            return VoteOutcome(status=status, request=pre_current)
          if (
            pre_current.state == "approved"
            and vote.decision == "approved"
            and pre_current.decider_id == vote.decider_id
            and _matches_stored_passkey_row(pre_row, parsed_assertion)
          ):
            return VoteOutcome(status="replayed", request=pre_current)
          raise PasskeyError("passkey_assertion_refused")

      verified_passkey: VerifiedPasskeyAssertion | None = None
      if parsed_assertion is not None:
        if (
          pre_current.state != "pending_user"
          or pre_current.tool_class not in MONEY_BOUNDARY_TOOL_CLASSES
          or pre_current.trade_record is None
          or vote.decider_id != pre_current.user_id
        ):
          raise PasskeyError("passkey_assertion_refused")
        registry = self._resolve_passkey_registry(
          keeper_registry=keeper_passkey_registry,
          keeper_rp_config=keeper_passkey_rp_config,
        )
        now = (
          registry._clock().astimezone(UTC)
          if keeper_passkey_registry is not None
          else self._utc_now()
        )
        if pre_current.expires_at is not None and now >= pre_current.expires_at:
          raise PasskeyError("passkey_assertion_refused")
        _require_fresh_trade_record_for_passkey(pre_current.trade_record, now=now)
        # Step 1 (§3.4): verify over the keeper's computed digest and CAS sign_count first.
        verified_passkey = registry.verify_and_consume_order_assertion(
          risk_user_id=pre_current.user_id,
          handle_kind="approval",
          handle_id=approval_id,
          record=pre_current.trade_record,
          assertion=parsed_assertion,
          now=now,
        )
        if self._after_passkey_sign_count_committed is not None:
          self._after_passkey_sign_count_committed()

      # Step 2 (§3.4): record the vote, request transition, and verified passkey evidence atomically.
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if current_row is None:
          raise KeyError(f"approval request not found: {approval_id}")
        current = self._row_to_request(current_row)
        if vote.decider_connection_id is not None:
          # The decision-time check (Form C 3.2): a connection revoked while its session is
          # open decides nothing more, and a `deny_only` connection never approves.
          self._require_connection_admits(
            conn, risk_user_id=current.user_id,
            connection_id=vote.decider_connection_id,
            approving=vote.decision == "approved",
          )
        if (
          normalized_delivery is not None
          and current.tool_call_id != normalized_delivery["tool_call_id"]
        ):
          if parsed_assertion is not None:
            raise PasskeyError("passkey_assertion_refused")
          raise ValueError(
            "autonomous approval delivery tool-call identity changed"
          )
        if current.state in TERMINAL_STATES:
          if parsed_assertion is None and current_row["decider_passkey_credential_id"] is None:
            conn.commit()
            terminal_status: Literal["replayed", "lost"] = (
              "replayed"
              if (
                current.state == vote.decision
                and current.decider_id == vote.decider_id
                and current.decision == vote.decision
              )
              else "lost"
            )
            return VoteOutcome(status=terminal_status, request=current)
          if (
            current.state == "approved"
            and vote.decision == "approved"
            and current.decider_id == vote.decider_id
            and _matches_stored_passkey_row(current_row, parsed_assertion)
          ):
            conn.commit()
            return VoteOutcome(status="replayed", request=current)
          raise PasskeyError("passkey_assertion_refused")
        if current.state != "pending_user":
          raise ApprovalNotDecidable(approval_id, current.state)

        decision_kind_val: DecisionKind | None = (
          "person_on_the_spot"
          if (
            verified_passkey is not None
            or (
              vote.decision == "approved"
              and vote.caller_kind == "human"
              and current.tool_class in MONEY_BOUNDARY_TOOL_CLASSES
            )
          )
          else None
        )
        effective_sign_in_method = (
          "passkey"
          if verified_passkey is not None and vote.decider_sign_in_method is None
          else vote.decider_sign_in_method
        )
        effective_approval_grade = derive_approval_grade(
          approved=vote.decision == "approved",
          decider_signed_in=bool(vote.decider_signed_in),
          decider_sign_in_method=effective_sign_in_method,
          passkey_verified=verified_passkey is not None,
          decider_connection_id=vote.decider_connection_id,
        )
        existing = conn.execute(
          "SELECT * FROM approval_votes WHERE approval_id = ? AND decider_id = ?",
          (approval_id, vote.decider_id),
        ).fetchone()
        if existing is None:
          conn.execute(
            """
            INSERT INTO approval_votes (
              vote_id, approval_id, decider_id, decider_role, decision,
              decision_reason, decided_at, caller_kind, decider_signed_in,
              decider_connection_id, approval_grade, decider_sign_in_method,
              decider_signed_in_at, decider_surface, decider_passkey_credential_id,
              passkey_authenticator_data, passkey_client_data_json,
              passkey_signature, decision_kind
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
              vote.vote_id,
              vote.approval_id,
              vote.decider_id,
              vote.decider_role,
              vote.decision,
              vote.decision_reason,
              _dt_to_text(vote.decided_at),
              vote.caller_kind,
              None if vote.decider_signed_in is None else int(vote.decider_signed_in),
              vote.decider_connection_id,
              effective_approval_grade,
              effective_sign_in_method,
              vote.decider_signed_in_at,
              vote.decider_surface,
              verified_passkey.credential_id if verified_passkey is not None else None,
              verified_passkey.authenticator_data if verified_passkey is not None else None,
              verified_passkey.client_data_json if verified_passkey is not None else None,
              verified_passkey.signature if verified_passkey is not None else None,
              decision_kind_val,
            ),
          )
          emitted_vote = True
        elif (
          str(existing["vote_id"]) != vote.vote_id
          or str(existing["decision"]) != vote.decision
          or not _matches_stored_passkey_row(existing, parsed_assertion)
        ):
          if parsed_assertion is not None or existing["decider_passkey_credential_id"] is not None:
            raise PasskeyError("passkey_assertion_refused")
          raise ValueError("approval already has a different owner decision")

        terminal_state: ApprovalState = vote.decision
        updated = replace(
          current,
          state=terminal_state,
          state_version=current.state_version + 1,
          decided_at=vote.decided_at,
          decider_id=vote.decider_id,
          decider_role=vote.decider_role,
          decider_caller_kind=vote.caller_kind,
          decider_signed_in=vote.decider_signed_in,
          decider_connection_id=vote.decider_connection_id,
          approval_grade=effective_approval_grade,
          decider_sign_in_method=effective_sign_in_method,
          decider_signed_in_at=vote.decider_signed_in_at,
          decider_surface=vote.decider_surface,
          decision=terminal_state,
          decision_reason=vote.decision_reason,
        )
        terminal_event = terminal_state

        self._write_request_transition_locked(
          conn,
          updated,
          write_decision_evidence=True,
          verified_passkey=verified_passkey,
          decision_kind=decision_kind_val,
        )
        if (
          normalized_delivery is not None
          and updated.state in {"approved", "denied"}
        ):
          _insert_autonomous_approval_delivery_in_transaction(
            conn,
            clock_ns=self._clock_ns,
            request=updated,
            delivery=normalized_delivery,
            approved=updated.state == "approved",
            vote=vote,
          )
        conn.commit()
    if (
      normalized_delivery is not None
      and updated.state in {"approved", "denied"}
    ):
      if callable(getattr(
        self._audit_emitter,
        "emit_audit_for_lifecycle_event",
        None,
      )):
        await self.ensure_autonomous_approval_delivery_audited(
          updated.approval_id,
          tool_call_id=normalized_delivery["tool_call_id"],
          nonce=normalized_delivery["nonce"],
        )
      return VoteOutcome(status="decided", request=updated)
    if emitted_vote:
      await self._emit("vote_recorded", updated, vote=vote)
    if terminal_event is not None:
      await self._emit(terminal_event, updated, vote=vote)
    return VoteOutcome(status="decided", request=updated)

  async def ensure_autonomous_approval_delivery_audited(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
  ) -> dict[str, Any]:
    """Durably audit an outbox decision before it may be published."""
    normalized_approval_id = _canonical_delivery_text(
      approval_id,
      field_name="approval_id",
    )
    normalized_tool_call_id = _canonical_delivery_text(
      tool_call_id,
      field_name="tool_call_id",
    )
    normalized_nonce = _canonical_delivery_text(
      nonce,
      field_name="nonce",
    )
    async with self._lock:
      with self._connection() as conn:
        delivery_row = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        ).fetchone()
        if delivery_row is None:
          raise KeyError(
            "autonomous approval delivery outbox record not found"
          )
        delivery = _autonomous_approval_delivery_projection(
          delivery_row
        )
        if delivery["audit_state"] == "ready":
          return delivery
        if delivery["state"] != "pending":
          raise RuntimeError(
            "unaudited autonomous approval delivery is not pending"
          )
        request_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (normalized_approval_id,),
        ).fetchone()
        if request_row is None:
          raise RuntimeError(
            "autonomous approval delivery request is missing"
          )
        request = self._row_to_request(request_row)
        expected_state = (
          "approved" if delivery["approved"] else "denied"
        )
        if (
          request.state != expected_state
          or request.decision != expected_state
          or request.approval_id != delivery["approval_id"]
          or request.tool_call_id != delivery["tool_call_id"]
          or request.request_id != delivery["control_run_id"]
          or request.run_id != delivery["control_run_id"]
          or request.session_id != delivery["session_id"]
          or request.decided_at is None
          or _datetime_to_epoch_ns(request.decided_at)
          != delivery["decided_at_ns"]
        ):
          raise RuntimeError(
            "autonomous approval delivery durable identity mismatch"
          )

        vote: ApprovalVote | None = None
        triggering_vote_id = delivery["triggering_vote_id"]
        if triggering_vote_id is not None:
          vote_row = conn.execute(
            "SELECT * FROM approval_votes WHERE vote_id = ?",
            (triggering_vote_id,),
          ).fetchone()
          if vote_row is None:
            raise RuntimeError(
              "autonomous approval delivery triggering vote is missing"
            )
          vote = _approval_vote_from_row(vote_row)
          if (
            vote.approval_id != normalized_approval_id
            or vote.decision != expected_state
            or _datetime_to_epoch_ns(vote.decided_at)
            != delivery["decided_at_ns"]
          ):
            raise RuntimeError(
              "autonomous approval delivery vote identity mismatch"
            )

        expected_vote_entry_id = (
          _autonomous_approval_audit_entry_id(
            event_type="vote_recorded",
            approval_id=normalized_approval_id,
            tool_call_id=normalized_tool_call_id,
            nonce=normalized_nonce,
            source_id=vote.vote_id,
            event_at_ns=_datetime_to_epoch_ns(vote.decided_at),
          )
          if vote is not None
          else None
        )
        expected_terminal_entry_id = (
          _autonomous_approval_audit_entry_id(
            event_type=expected_state,
            approval_id=normalized_approval_id,
            tool_call_id=normalized_tool_call_id,
            nonce=normalized_nonce,
            source_id=(
              vote.vote_id if vote is not None else "cancellation"
            ),
            event_at_ns=delivery["decided_at_ns"],
          )
        )
        if (
          delivery["vote_audit_entry_id"]
          != expected_vote_entry_id
          or delivery["terminal_audit_entry_id"]
          != expected_terminal_entry_id
        ):
          raise RuntimeError(
            "autonomous approval delivery audit receipt mismatch"
          )

    emitter = self._audit_emitter
    if emitter is None:
      raise RuntimeError(
        "autonomous approval delivery durable audit is unavailable"
      )
    if vote is not None:
      await emitter.emit_audit_for_lifecycle_event(
        event_type="vote_recorded",
        request=request,
        raw_tool_args={},
        vote=vote,
        pending_tools_nonce=normalized_nonce,
        skill=request.skill,
        entry_id=expected_vote_entry_id,
        event_ts=vote.decided_at,
      )
    await emitter.emit_audit_for_lifecycle_event(
      event_type=expected_state,
      request=request,
      raw_tool_args={},
      vote=vote,
      pending_tools_nonce=normalized_nonce,
      skill=request.skill,
      entry_id=expected_terminal_entry_id,
      event_ts=request.decided_at,
    )

    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _ready_at_ns, ready_at_value = _trusted_utc_now(conn, self._clock_ns)
        ready_at = _dt_to_text(ready_at_value)
        current_row = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        ).fetchone()
        if current_row is None:
          conn.rollback()
          raise RuntimeError(
            "autonomous approval delivery outbox disappeared"
          )
        current = _autonomous_approval_delivery_projection(
          current_row
        )
        if current["audit_state"] == "ready":
          conn.commit()
          return current
        cursor = conn.execute(
          """
          UPDATE autonomous_approval_delivery_outbox SET
            audit_state = 'ready',
            audit_ready_at = ?,
            updated_at = ?
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
            AND state = 'pending'
            AND audit_state = 'pending'
            AND terminal_audit_entry_id = ?
            AND (
              (vote_audit_entry_id IS NULL AND ? IS NULL)
              OR vote_audit_entry_id = ?
            )
          """,
          (
            ready_at,
            ready_at,
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
            expected_terminal_entry_id,
            expected_vote_entry_id,
            expected_vote_entry_id,
          ),
        )
        if cursor.rowcount != 1:
          conn.rollback()
          raise RuntimeError(
            "autonomous approval delivery audit receipt compare-and-set failed"
          )
        stored = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        ).fetchone()
        conn.commit()
    if stored is None:
      raise RuntimeError(
        "autonomous approval delivery outbox disappeared"
      )
    return _autonomous_approval_delivery_projection(stored)

  async def get_autonomous_approval_delivery(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
  ) -> dict[str, Any] | None:
    normalized_approval_id = _canonical_delivery_text(
      approval_id,
      field_name="approval_id",
    )
    normalized_tool_call_id = _canonical_delivery_text(
      tool_call_id,
      field_name="tool_call_id",
    )
    normalized_nonce = _canonical_delivery_text(
      nonce,
      field_name="nonce",
    )
    async with self._lock:
      with self._connection() as conn:
        row = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        ).fetchone()
    return (
      _autonomous_approval_delivery_projection(row)
      if row is not None
      else None
    )

  @contextmanager
  def autonomous_approval_delivery_append_transaction(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
    approved: bool,
  ) -> Iterator[None]:
    """Serialize one bounded child-inbox append against cancellation."""
    normalized_approval_id = _canonical_delivery_text(
      approval_id,
      field_name="approval_id",
    )
    normalized_tool_call_id = _canonical_delivery_text(
      tool_call_id,
      field_name="tool_call_id",
    )
    normalized_nonce = _canonical_delivery_text(
      nonce,
      field_name="nonce",
    )
    if type(approved) is not bool:
      raise ValueError(
        "autonomous approval delivery approved is invalid"
      )
    with self._connection() as conn:
      conn.execute("BEGIN IMMEDIATE")
      row = conn.execute(
        """
        SELECT * FROM autonomous_approval_delivery_outbox
        WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
        """,
        (
          normalized_approval_id,
          normalized_tool_call_id,
          normalized_nonce,
        ),
      ).fetchone()
      if row is None:
        conn.rollback()
        raise KeyError(
          "autonomous approval delivery outbox record not found"
        )
      delivery = _autonomous_approval_delivery_projection(row)
      if delivery["approved"] is not approved:
        conn.rollback()
        raise ValueError(
          "autonomous approval delivery decision changed"
        )
      if delivery["audit_state"] != "ready":
        conn.rollback()
        raise RuntimeError(
          "autonomous approval delivery audit receipt is not ready"
        )
      if delivery["state"] != "pending":
        conn.rollback()
        raise RuntimeError(
          "autonomous approval delivery is not pending"
        )
      if approved:
        cancellation_fence = conn.execute(
          """
          SELECT 1 FROM persistent_grant_cancellation_fences
          WHERE approval_id = ?
          """,
          (normalized_approval_id,),
        ).fetchone()
        if cancellation_fence is not None:
          conn.rollback()
          raise PersistentGrantCancellationFenced(
            "approved autonomous delivery is fenced for cancellation"
          )
      try:
        yield
      except BaseException:
        conn.rollback()
        raise
      else:
        _published_at_ns, published_at_value = _trusted_utc_now(
          conn, self._clock_ns
        )
        published_at = _dt_to_text(published_at_value)
        cursor = conn.execute(
          """
          UPDATE autonomous_approval_delivery_outbox SET
            state = 'published',
            attempt_count = attempt_count + 1,
            last_error = NULL,
            updated_at = ?,
            published_at = ?
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
            AND state = 'pending'
            AND audit_state = 'ready'
          """,
          (
            published_at,
            published_at,
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        )
        if cursor.rowcount != 1:
          conn.rollback()
          raise RuntimeError(
            "autonomous approval publication compare-and-set failed"
          )
        conn.commit()

  def reconcile_autonomous_approval_delivery_duplicate(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
    approved: bool,
  ) -> dict[str, Any]:
    """Reconcile an exact fsynced child record after a parent crash."""
    normalized_approval_id = _canonical_delivery_text(
      approval_id,
      field_name="approval_id",
    )
    normalized_tool_call_id = _canonical_delivery_text(
      tool_call_id,
      field_name="tool_call_id",
    )
    normalized_nonce = _canonical_delivery_text(
      nonce,
      field_name="nonce",
    )
    if type(approved) is not bool:
      raise ValueError(
        "autonomous approval delivery approved is invalid"
      )
    with self._connection() as conn:
      conn.execute("BEGIN IMMEDIATE")
      row = conn.execute(
        """
        SELECT * FROM autonomous_approval_delivery_outbox
        WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
        """,
        (
          normalized_approval_id,
          normalized_tool_call_id,
          normalized_nonce,
        ),
      ).fetchone()
      if row is None:
        conn.rollback()
        raise KeyError(
          "autonomous approval delivery outbox record not found"
        )
      delivery = _autonomous_approval_delivery_projection(row)
      if delivery["approved"] is not approved:
        conn.rollback()
        raise ValueError(
          "autonomous approval delivery decision changed"
        )
      if delivery["audit_state"] != "ready":
        conn.rollback()
        raise RuntimeError(
          "autonomous approval delivery audit receipt is not ready"
        )
      if delivery["state"] in {"published", "acknowledged"}:
        conn.commit()
        return delivery
      if delivery["state"] != "pending":
        conn.rollback()
        raise RuntimeError(
          "autonomous approval delivery cannot be reconciled"
        )
      if approved:
        cancellation_fence = conn.execute(
          """
          SELECT 1 FROM persistent_grant_cancellation_fences
          WHERE approval_id = ?
          """,
          (normalized_approval_id,),
        ).fetchone()
        if cancellation_fence is not None:
          conn.rollback()
          raise PersistentGrantCancellationFenced(
            "approved autonomous delivery is fenced for cancellation"
          )
      _published_at_ns, published_at_value = _trusted_utc_now(
        conn, self._clock_ns
      )
      published_at = _dt_to_text(published_at_value)
      cursor = conn.execute(
        """
        UPDATE autonomous_approval_delivery_outbox SET
          state = 'published',
          attempt_count = attempt_count + 1,
          last_error = NULL,
          updated_at = ?,
          published_at = ?
        WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          AND state = 'pending'
          AND audit_state = 'ready'
        """,
        (
          published_at,
          published_at,
          normalized_approval_id,
          normalized_tool_call_id,
          normalized_nonce,
        ),
      )
      if cursor.rowcount != 1:
        conn.rollback()
        raise RuntimeError(
          "autonomous approval duplicate reconciliation failed"
        )
      stored = conn.execute(
        """
        SELECT * FROM autonomous_approval_delivery_outbox
        WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
        """,
        (
          normalized_approval_id,
          normalized_tool_call_id,
          normalized_nonce,
        ),
      ).fetchone()
      conn.commit()
    if stored is None:
      raise RuntimeError(
        "autonomous approval delivery outbox disappeared"
      )
    return _autonomous_approval_delivery_projection(stored)

  @contextmanager
  def autonomous_approval_delivery_duplicate_transaction(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
    approved: bool,
  ) -> Iterator[None]:
    self.reconcile_autonomous_approval_delivery_duplicate(
      approval_id,
      tool_call_id=tool_call_id,
      nonce=nonce,
      approved=approved,
    )
    yield

  async def acknowledge_autonomous_approval_delivery(
    self,
    approval_id: str,
    *,
    task_id: str,
    control_run_id: str,
    session_id: str,
    channel_id: str,
    tool_call_id: str,
    nonce: str,
    approved: bool,
    decided_at_ns: int,
  ) -> dict[str, Any]:
    normalized_approval_id = _canonical_delivery_text(
      approval_id,
      field_name="approval_id",
    )
    authority = _normalize_autonomous_approval_delivery_context(
      {
        "task_id": task_id,
        "control_run_id": control_run_id,
        "session_id": session_id,
        "channel_id": channel_id,
        "tool_call_id": tool_call_id,
        "nonce": nonce,
      }
    )
    if type(approved) is not bool:
      raise ValueError(
        "autonomous approval acknowledgment decision is invalid"
      )
    if (
      type(decided_at_ns) is not int
      or decided_at_ns < 1
    ):
      raise ValueError(
        "autonomous approval acknowledgment decided_at_ns is invalid"
      )
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._require_unreserved_autonomous_publication(
          conn, normalized_approval_id,
          tool_call_id=authority["tool_call_id"], nonce=authority["nonce"],
        )
        _acknowledged_at_ns, acknowledged_at = (
          _trusted_utc_now(conn, self._clock_ns)
        )
        now_text = _dt_to_text(acknowledged_at)
        row = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            authority["tool_call_id"],
            authority["nonce"],
          ),
        ).fetchone()
        if row is None:
          raise KeyError(
            "autonomous approval delivery outbox record not found"
          )
        current = _autonomous_approval_delivery_projection(row)
        expected_authority: dict[str, Any] = {
          "approval_id": normalized_approval_id,
          **authority,
          "approved": approved,
          "decided_at_ns": decided_at_ns,
        }
        if any(
          current[field_name] != expected_value
          for field_name, expected_value
          in expected_authority.items()
        ):
          conn.rollback()
          raise ValueError(
            "autonomous approval acknowledgment authority mismatch"
          )
        if current["audit_state"] != "ready":
          conn.rollback()
          raise RuntimeError(
            "autonomous approval acknowledgment audit is not ready"
          )
        if current["state"] == "acknowledged":
          conn.commit()
          return current
        if current["state"] != "published":
          conn.rollback()
          raise RuntimeError(
            "autonomous approval delivery was not published"
          )
        cursor = conn.execute(
          """
          UPDATE autonomous_approval_delivery_outbox SET
            state = 'acknowledged',
            last_error = NULL,
            updated_at = ?,
            acknowledged_at = ?
          WHERE approval_id = ?
            AND task_id = ?
            AND control_run_id = ?
            AND session_id = ?
            AND channel_id = ?
            AND tool_call_id = ?
            AND nonce = ?
            AND approved = ?
            AND allow_tool_type = 0
            AND decided_at_ns = ?
            AND state = 'published'
            AND audit_state = 'ready'
          """,
          (
            now_text,
            now_text,
            normalized_approval_id,
            authority["task_id"],
            authority["control_run_id"],
            authority["session_id"],
            authority["channel_id"],
            authority["tool_call_id"],
            authority["nonce"],
            1 if approved else 0,
            decided_at_ns,
          ),
        )
        if cursor.rowcount != 1:
          conn.rollback()
          raise RuntimeError(
            "autonomous approval acknowledgment compare-and-set failed"
          )
        stored = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            authority["tool_call_id"],
            authority["nonce"],
          ),
        ).fetchone()
        conn.commit()
    if stored is None:
      raise RuntimeError(
        "autonomous approval delivery outbox disappeared"
      )
    projection = _autonomous_approval_delivery_projection(stored)
    if projection["state"] != "acknowledged":
      raise RuntimeError(
        "autonomous approval delivery was not acknowledged"
      )
    return projection

  async def list_pending_autonomous_approval_deliveries(
    self,
    *,
    after_sequence: int = 0,
    through_sequence: int | None = None,
  ) -> list[dict[str, Any]]:
    if type(after_sequence) is not int:
      raise ValueError(
        "autonomous approval delivery after_sequence is invalid"
      )
    if (
      through_sequence is not None
      and type(through_sequence) is not int
    ):
      raise ValueError(
        "autonomous approval delivery through_sequence is invalid"
      )
    async with self._lock:
      with self._connection() as conn:
        rows = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE state = 'pending'
            AND delivery_sequence > ?
            AND (? IS NULL OR delivery_sequence <= ?)
          ORDER BY delivery_sequence ASC
          """,
          (
            after_sequence,
            through_sequence,
            through_sequence,
          ),
        ).fetchall()
    return [
      _autonomous_approval_delivery_projection(row)
      for row in rows
    ]

  async def autonomous_approval_delivery_high_water(self) -> int:
    window = await self.autonomous_approval_delivery_recovery_window()
    return int(window["high_water"])

  async def autonomous_approval_delivery_recovery_window(
    self,
  ) -> dict[str, int]:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        observed_at_ns, _now = _trusted_utc_now(conn, self._clock_ns)
        row = conn.execute(
          """
          SELECT COALESCE(MAX(delivery_sequence), 0) AS high_water
          FROM autonomous_approval_delivery_outbox
          """
        ).fetchone()
        conn.commit()
    if row is None:
      raise RuntimeError(
        "autonomous approval delivery high-water query failed"
      )
    high_water = int(row["high_water"])
    if high_water < 0:
      raise RuntimeError(
        "autonomous approval delivery high-water is invalid"
      )
    return {
      "high_water": high_water,
      "observed_at_ns": observed_at_ns,
    }

  async def record_autonomous_approval_delivery_failure(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
    error: str,
  ) -> dict[str, Any]:
    normalized_approval_id = _canonical_delivery_text(
      approval_id,
      field_name="approval_id",
    )
    normalized_tool_call_id = _canonical_delivery_text(
      tool_call_id,
      field_name="tool_call_id",
    )
    normalized_nonce = _canonical_delivery_text(
      nonce,
      field_name="nonce",
    )
    normalized_error = _canonical_delivery_text(
      error,
      field_name="last_error",
      max_length=512,
    )
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._require_unreserved_autonomous_publication(
          conn, normalized_approval_id,
          tool_call_id=normalized_tool_call_id, nonce=normalized_nonce,
        )
        row = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        ).fetchone()
        if row is None:
          conn.rollback()
          raise KeyError(
            "autonomous approval delivery outbox record not found"
          )
        current = _autonomous_approval_delivery_projection(row)
        if current["state"] in {"acknowledged", "quarantined"}:
          conn.commit()
          return current
        now_ns, now = _trusted_utc_now(conn, self._clock_ns)
        now_text = _dt_to_text(now)
        # A failed publish is recorded and leaves the row in its state: a
        # pending row stays pending for a later drain and a published row
        # stays published. Quarantine is only for a row that can never be
        # delivered (quarantine_autonomous_approval_delivery).
        cursor = conn.execute(
          """
          UPDATE autonomous_approval_delivery_outbox SET
            attempt_count = ?,
            last_error = ?,
            updated_at = ?,
            last_attempt_ns = ?
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
            AND state = ?
            AND attempt_count = ?
          """,
          (
            int(current["attempt_count"]) + 1,
            normalized_error,
            now_text,
            now_ns,
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
            current["state"],
            current["attempt_count"],
          ),
        )
        stored = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        ).fetchone()
        if stored is None:
          conn.rollback()
          raise KeyError(
            "autonomous approval delivery outbox record not found"
          )
        if cursor.rowcount != 1:
          conn.rollback()
          raise RuntimeError(
            "autonomous approval delivery failure compare-and-set failed"
          )
        conn.commit()
    if stored is None:
      raise RuntimeError(
        "autonomous approval delivery outbox disappeared"
      )
    return _autonomous_approval_delivery_projection(stored)

  async def quarantine_autonomous_approval_delivery(
    self,
    approval_id: str,
    *,
    tool_call_id: str,
    nonce: str,
    error: str,
  ) -> dict[str, Any]:
    normalized_approval_id = _canonical_delivery_text(
      approval_id,
      field_name="approval_id",
    )
    normalized_tool_call_id = _canonical_delivery_text(
      tool_call_id,
      field_name="tool_call_id",
    )
    normalized_nonce = _canonical_delivery_text(
      nonce,
      field_name="nonce",
    )
    normalized_error = _canonical_delivery_text(
      error,
      field_name="last_error",
      max_length=512,
    )
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._require_unreserved_autonomous_publication(
          conn, normalized_approval_id,
          tool_call_id=normalized_tool_call_id, nonce=normalized_nonce,
        )
        row = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        ).fetchone()
        if row is None:
          conn.rollback()
          raise KeyError(
            "autonomous approval delivery outbox record not found"
          )
        current = _autonomous_approval_delivery_projection(row)
        if current["state"] == "quarantined":
          conn.commit()
          return current
        if current["state"] != "pending":
          conn.rollback()
          raise RuntimeError(
            "only pending autonomous approval delivery can be quarantined"
          )
        _now_ns, now = _trusted_utc_now(conn, self._clock_ns)
        now_text = _dt_to_text(now)
        cursor = conn.execute(
          """
          UPDATE autonomous_approval_delivery_outbox SET
            state = 'quarantined',
            attempt_count = attempt_count + 1,
            last_error = ?,
            updated_at = ?,
            last_attempt_ns = ?,
            quarantined_at = ?
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
            AND state = 'pending'
            AND attempt_count = ?
          """,
          (
            normalized_error,
            now_text,
            _now_ns,
            now_text,
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
            current["attempt_count"],
          ),
        )
        if cursor.rowcount != 1:
          conn.rollback()
          raise RuntimeError(
            "autonomous approval quarantine compare-and-set failed"
          )
        stored = conn.execute(
          """
          SELECT * FROM autonomous_approval_delivery_outbox
          WHERE approval_id = ? AND tool_call_id = ? AND nonce = ?
          """,
          (
            normalized_approval_id,
            normalized_tool_call_id,
            normalized_nonce,
          ),
        ).fetchone()
        conn.commit()
    if stored is None:
      raise RuntimeError(
        "autonomous approval delivery outbox disappeared"
      )
    return _autonomous_approval_delivery_projection(stored)

  async def create_persistent_grant(self, grant: PersistentGrant) -> PersistentGrant:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cancellation_fence = conn.execute(
          """
          SELECT 1 FROM persistent_grant_cancellation_fences
          WHERE approval_id = ?
          """,
          (grant.granted_via_approval_id,),
        ).fetchone()
        if cancellation_fence is not None:
          conn.rollback()
          raise PersistentGrantCancellationFenced(
            "persistent grant approval is fenced for cancellation"
          )
        source_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (grant.granted_via_approval_id,),
        ).fetchone()
        if source_row is None:
          raise ValueError("approval constraint source for persistent grant is missing")
        source = self._row_to_request(source_row)
        if (
          not approval_constraint_permits_grant_or_reuse(source.approval_constraint)
          or source.state != "approved"
          or source.decision != "approved"
          or source.user_id != grant.user_id
          or source.tool_name != grant.tool_name
          or source.persistent_grant_scope != grant.scope_hint
          or source.approval_reuse_mode == "disabled"
          or (
            source.approval_reuse_mode == "exact"
            and source.approval_reuse_key != grant.scope_hint
          )
        ):
          raise ValueError(
            "approval constraint does not permit persistent grant minting"
          )
        conn.execute(
          """
          INSERT INTO persistent_grants (
            grant_id, user_id, tool_name, scope_hint, args_predicate,
            granted_at, expires_at, revoked_at, granted_via_approval_id, policy_id
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          """,
          (
            grant.grant_id,
            grant.user_id,
            grant.tool_name,
            grant.scope_hint,
            _json_dumps(grant.args_predicate) if grant.args_predicate is not None else None,
            _dt_to_text(grant.granted_at),
            _dt_to_text(grant.expires_at),
            _dt_to_text(grant.revoked_at),
            grant.granted_via_approval_id,
            grant.policy_id,
          ),
        )
        conn.commit()
    await self._emit_grant(
      "persistent_grant_created",
      grant,
      request=await self.get(grant.granted_via_approval_id),
    )
    return grant

  async def find_persistent_grant(
    self,
    *,
    user_id: str,
    tool_name: str,
    scope_hint: str,
    now: datetime | None = None,
    approval_constraint: str = "standard",
    approval_reuse_mode: ApprovalReuseMode = "legacy",
    approval_reuse_key: str | None = None,
  ) -> PersistentGrant | None:
    if not approval_constraint_permits_grant_or_reuse(approval_constraint):
      return None
    if approval_reuse_mode == "disabled":
      return None
    if approval_reuse_mode == "exact":
      if (
        not isinstance(approval_reuse_key, str)
        or not approval_reuse_key
        or approval_reuse_key != approval_reuse_key.strip()
      ):
        raise ValueError("exact approval reuse requires a non-empty key")
      source_clause = (
        "AND source.approval_reuse_mode = 'exact' "
        "AND source.approval_reuse_key = ?"
      )
      source_parameters: tuple[str, ...] = (approval_reuse_key,)
    elif approval_reuse_mode == "legacy":
      if approval_reuse_key is not None:
        raise ValueError("legacy approval reuse cannot carry a key")
      source_clause = "AND source.approval_reuse_mode = 'legacy'"
      source_parameters = ()
    else:
      raise ValueError("unsupported approval_reuse_mode")
    now_text = _dt_to_text(now or self._utc_now())
    async with self._lock:
      with self._connection() as conn:
        row = conn.execute(
          f"""
          SELECT grants.* FROM persistent_grants AS grants
          JOIN approval_requests AS source
            ON source.approval_id = grants.granted_via_approval_id
          WHERE grants.user_id = ?
            AND grants.tool_name = ?
            AND grants.scope_hint = ?
            AND grants.revoked_at IS NULL
            AND (grants.expires_at IS NULL OR grants.expires_at > ?)
            {source_clause}
            AND NOT EXISTS (
              SELECT 1 FROM persistent_grant_cancellation_fences AS fences
              WHERE fences.approval_id = grants.granted_via_approval_id
            )
          ORDER BY grants.granted_at DESC
          LIMIT 1
          """,
          (user_id, tool_name, scope_hint, now_text, *source_parameters),
        ).fetchone()
    return self._row_to_grant(row) if row is not None else None

  async def revoke_persistent_grant(self, grant_id: str, *, revoked_at: datetime | None = None) -> None:
    when = revoked_at or self._utc_now()
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
          "SELECT * FROM persistent_grants WHERE grant_id = ?",
          (grant_id,),
        ).fetchone()
        conn.execute(
          "UPDATE persistent_grants SET revoked_at = ? WHERE grant_id = ?",
          (_dt_to_text(when), grant_id),
        )
        conn.commit()
    if row is not None:
      grant = self._row_to_grant(row)
      await self._emit_grant(
        "persistent_grant_revoked",
        grant,
        request=await self.get(grant.granted_via_approval_id),
      )

  async def revoke_persistent_grants_for_approval(
    self,
    approval_id: str,
    *,
    revoked_at: datetime | None = None,
  ) -> int:
    """Atomically revoke every active grant produced by one approval."""
    when = revoked_at or self._utc_now()
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
          """
          SELECT * FROM persistent_grants
          WHERE granted_via_approval_id = ? AND revoked_at IS NULL
          """,
          (approval_id,),
        ).fetchall()
        conn.execute(
          """
          UPDATE persistent_grants SET revoked_at = ?
          WHERE granted_via_approval_id = ? AND revoked_at IS NULL
          """,
          (_dt_to_text(when), approval_id),
        )
        conn.commit()
    request = await self.get(approval_id)
    for row in rows:
      grant = replace(self._row_to_grant(row), revoked_at=when)
      await self._emit_grant(
        "persistent_grant_revoked",
        grant,
        request=request,
      )
    return len(rows)

  async def fence_persistent_grants_for_cancellation(
    self,
    approval_id: str,
    *,
    expected_tool_call_id: str,
    expected_user_id: str,
    expected_request_id: str,
    expected_run_id: str | None,
    expected_session_id: str,
    expected_channel: str | None,
  ) -> tuple[ApprovalRequest, bool]:
    """Hide and revoke grants at the durable cancellation boundary."""
    now = self._utc_now()
    revoked_grant_rows: list[sqlite3.Row] = []
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._require_unreserved_autonomous_publication(conn, approval_id)
        current_row = conn.execute(
          "SELECT * FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if current_row is None:
          conn.rollback()
          raise KeyError(f"approval request not found: {approval_id}")
        current = self._row_to_request(current_row)
        normalized_expected_channel = str(expected_channel or "").strip().lower()
        identity_matches = all((
          current.tool_call_id == expected_tool_call_id,
          current.user_id == expected_user_id,
          current.request_id == expected_request_id,
          current.run_id == expected_run_id,
          current.session_id == expected_session_id,
          str(current.channel or "").strip().lower() == normalized_expected_channel,
        ))
        if not identity_matches:
          conn.commit()
          return current, False
        revoked_grant_rows = self._fence_and_revoke_cancellation_grants_locked(
          conn, approval_id, now,
        )
        conn.commit()
    for row in revoked_grant_rows:
      grant = replace(self._row_to_grant(row), revoked_at=now)
      try:
        await self._emit_grant(
          "persistent_grant_revoked",
          grant,
          request=current,
        )
      except asyncio.CancelledError:
        await self._emit_grant(
          "persistent_grant_revoked",
          grant,
          request=current,
        )
    return current, True

  async def create_delegation_grant(self, grant: DelegationGrant) -> DelegationGrant:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
          """
          INSERT INTO delegation_grants (
            delegation_id, delegator_user_id, delegator_run_id, delegator_session_id,
            delegator_profile, delegator_channel, bound_excel_session_id,
            bound_relay_request_id, bound_workbook, tool_class_ceiling,
            args_predicate, window_seconds,
            created_at, expires_at, revoked_at, consumed_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
          """,
          (
            grant.delegation_id,
            grant.delegator_user_id,
            grant.delegator_run_id,
            grant.delegator_session_id,
            grant.delegator_profile,
            grant.delegator_channel,
            grant.bound_excel_session_id,
            grant.bound_relay_request_id,
            grant.bound_workbook,
            _json_dumps(sorted(grant.tool_class_ceiling)),
            _json_dumps(grant.args_predicate) if grant.args_predicate is not None else None,
            grant.window_seconds,
            _dt_to_text(grant.created_at),
            _dt_to_text(grant.expires_at),
            _dt_to_text(grant.revoked_at),
            _dt_to_text(grant.consumed_at),
          ),
        )
        conn.commit()
    return grant

  async def get_delegation_grant(self, delegation_id: str) -> DelegationGrant | None:
    with self._connection() as conn:
      row = conn.execute(
        "SELECT * FROM delegation_grants WHERE delegation_id = ?",
        (delegation_id,),
      ).fetchone()
    return self._row_to_delegation_grant(row) if row is not None else None

  async def claim_delegation_grant(
    self,
    *,
    delegation_id: str,
    bound_relay_request_id: str,
    bound_excel_session_id: str,
    now: datetime | None = None,
  ) -> DelegationGrant | None:
    now_value = now or self._utc_now()
    now_text = _dt_to_text(now_value)
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
          """
          UPDATE delegation_grants
          SET consumed_at = :now
          WHERE delegation_id = :delegation_id
            AND bound_relay_request_id = :rid
            AND bound_excel_session_id = :sid
            AND consumed_at IS NULL
            AND revoked_at IS NULL
            AND (expires_at IS NULL OR expires_at > :now)
          """,
          {
            "now": now_text,
            "delegation_id": delegation_id,
            "rid": bound_relay_request_id,
            "sid": bound_excel_session_id,
          },
        )
        if cursor.rowcount == 1:
          row = conn.execute(
            "SELECT * FROM delegation_grants WHERE delegation_id = ?",
            (delegation_id,),
          ).fetchone()
          conn.commit()
          return self._row_to_delegation_grant(row) if row is not None else None
        conn.commit()
    return None

  async def revoke_delegation_grant(self, delegation_id: str, *, revoked_at: datetime | None = None) -> None:
    when = revoked_at or self._utc_now()
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
          "UPDATE delegation_grants SET revoked_at = ? WHERE delegation_id = ?",
          (_dt_to_text(when), delegation_id),
        )
        conn.commit()

  @staticmethod
  def _prepared_cursor_for_record(
    record: _prepared_bm.PreparedBusinessModelChange,
  ) -> PreparedReconciliationCursor:
    return PreparedReconciliationCursor(
      caller_kind=record.caller_kind,
      user_scope=record.user_scope,
      idempotency_locator=record.idempotency_locator,
    )

  @staticmethod
  def _pending_prepared_page(
    conn: sqlite3.Connection,
    *,
    cursor: PreparedReconciliationCursor | None,
    page_size: int,
  ) -> list[sqlite3.Row]:
    if cursor is None:
      return conn.execute(
        """
        SELECT * FROM prepared_business_model_change
        WHERE lifecycle = 'PENDING'
        ORDER BY caller_kind, user_scope, idempotency_locator
        LIMIT ?
        """,
        (page_size,),
      ).fetchall()
    return conn.execute(
      """
      SELECT * FROM prepared_business_model_change
      WHERE lifecycle = 'PENDING'
        AND (
          caller_kind > ?
          OR (caller_kind = ? AND user_scope > ?)
          OR (
            caller_kind = ? AND user_scope = ?
            AND idempotency_locator > ?
          )
        )
      ORDER BY caller_kind, user_scope, idempotency_locator
      LIMIT ?
      """,
      (
        cursor.caller_kind,
        cursor.caller_kind,
        cursor.user_scope,
        cursor.caller_kind,
        cursor.user_scope,
        cursor.idempotency_locator,
        page_size,
      ),
    ).fetchall()

  @staticmethod
  def _reconcile_prepared_record_in_transaction(
    conn: sqlite3.Connection,
    *,
    record: _prepared_bm.PreparedBusinessModelChange,
  ) -> TargetedPreparedReconciliationResult:
    if record.lifecycle is not _prepared_bm.PreparedBusinessModelLifecycle.PENDING:
      return TargetedPreparedReconciliationResult(record=record)

    approval_row = conn.execute(
      "SELECT approval_id, approval_chain_id, state FROM approval_requests WHERE approval_id = ?",
      (record.approval_id,),
    ).fetchone()
    if approval_row is None:
      return TargetedPreparedReconciliationResult(
        record=record,
        conflict=PreparedReconciliationConflict.MISSING_APPROVAL,
      )
    if str(approval_row["approval_chain_id"]) != record.approval_chain_id:
      return TargetedPreparedReconciliationResult(
        record=record,
        conflict=PreparedReconciliationConflict.LINEAGE_CONFLICT,
      )

    approval_state = str(approval_row["state"])
    target = {
      "approved": _prepared_bm.PreparedBusinessModelLifecycle.AUTHORIZED,
      "auto_approved": _prepared_bm.PreparedBusinessModelLifecycle.AUTHORIZED,
      "denied": _prepared_bm.PreparedBusinessModelLifecycle.DENIED,
      "auto_denied": _prepared_bm.PreparedBusinessModelLifecycle.DENIED,
      "expired": _prepared_bm.PreparedBusinessModelLifecycle.EXPIRED,
    }.get(approval_state)
    if target is None:
      if approval_state in {"created", "pending_user"}:
        return TargetedPreparedReconciliationResult(record=record)
      return TargetedPreparedReconciliationResult(
        record=record,
        conflict=PreparedReconciliationConflict.UNKNOWN_APPROVAL_STATE,
      )
    try:
      reconciled = _prepared_bm.transition(
        conn,
        caller_kind=record.caller_kind,
        user_scope=record.user_scope,
        idempotency_locator=record.idempotency_locator,
        expected=_prepared_bm.PreparedBusinessModelLifecycle.PENDING,
        target=target,
        approval_id=record.approval_id,
        approval_chain_id=record.approval_chain_id,
      )
    except _prepared_bm.PreparedBusinessModelError:
      current = _prepared_bm.get(
        conn,
        caller_kind=record.caller_kind,
        user_scope=record.user_scope,
        idempotency_locator=record.idempotency_locator,
      )
      return TargetedPreparedReconciliationResult(
        record=current,
        conflict=PreparedReconciliationConflict.CAS_CONFLICT,
      )
    return TargetedPreparedReconciliationResult(
      record=reconciled,
      transitioned=True,
    )

  def _reconcile_prepared_page_in_transaction(
    self,
    conn: sqlite3.Connection,
    *,
    cursor: PreparedReconciliationCursor | None,
    page_size: int,
  ) -> PreparedReconciliationResult:
    if type(page_size) is not int or not 1 <= page_size <= 1000:
      raise ValueError("prepared reconciliation page_size must be between 1 and 1000")
    if cursor is not None and type(cursor) is not PreparedReconciliationCursor:
      raise TypeError("prepared reconciliation cursor must be typed")

    wrapped = False
    rows = self._pending_prepared_page(
      conn,
      cursor=cursor,
      page_size=page_size,
    )
    if not rows and cursor is not None:
      wrapped = True
      rows = self._pending_prepared_page(
        conn,
        cursor=None,
        page_size=page_size,
      )

    counts = {
      "authorized": 0,
      "denied": 0,
      "expired": 0,
      "missing_approval": 0,
      "unknown_approval_state": 0,
      "lineage_conflict": 0,
      "cas_conflict": 0,
    }
    next_cursor: PreparedReconciliationCursor | None = None
    for row in rows:
      record = _prepared_bm._from_row(row)
      next_cursor = self._prepared_cursor_for_record(record)
      item = self._reconcile_prepared_record_in_transaction(
        conn,
        record=record,
      )
      if item.conflict is not None:
        counts[item.conflict.value] += 1
      elif item.transitioned and item.record is not None:
        if item.record.lifecycle is _prepared_bm.PreparedBusinessModelLifecycle.AUTHORIZED:
          counts["authorized"] += 1
        elif item.record.lifecycle is _prepared_bm.PreparedBusinessModelLifecycle.DENIED:
          counts["denied"] += 1
        elif item.record.lifecycle is _prepared_bm.PreparedBusinessModelLifecycle.EXPIRED:
          counts["expired"] += 1
    return PreparedReconciliationResult(
      scanned=len(rows),
      cursor=next_cursor,
      wrapped=wrapped,
      **counts,
    )

  async def maintain_pending(
    self,
    *,
    prepared_cursor: PreparedReconciliationCursor | None = None,
    prepared_page_size: int = 100,
  ) -> ApprovalMaintenanceResult:
    now_text = _dt_to_text(self._utc_now())
    async with self._lock:
      acquired_temporary_custody = False
      if self._custody_fd is None:
        self._acquire_ledger_custody()
        acquired_temporary_custody = True
      try:
        with self._connection() as conn:
          conn.execute("BEGIN IMMEDIATE")
          # A POST of an attempt whose worker is gone may have been delivered: unknown.
          conn.execute(
            """
            UPDATE approval_notification_outbox
            SET state = 'delivery_unknown',
                unknown_cause = 'attempt_abandoned',
                updated_at = ?
            WHERE state = 'dispatching'
              AND custody_epoch IS NOT ?
            """,
            (now_text, self._custody_epoch),
          )
          # An ask that ended is told no more. An attempt in flight settles first.
          conn.execute(
            """
            UPDATE approval_notification_outbox
            SET closed_from = state,
                state = 'closed',
                unknown_cause = NULL,
                updated_at = ?
            WHERE state IN ('owed', 'pending', 'failed_retryable', 'delivery_unknown')
              AND NOT EXISTS (
                SELECT 1 FROM approval_requests
                WHERE approval_requests.approval_id = approval_notification_outbox.approval_id
                  AND approval_requests.state = 'pending_user'
              )
            """,
            (now_text,),
          )
          owed_rows = conn.execute(
            """
            SELECT r.*
            FROM approval_requests r
            WHERE r.state = 'pending_user'
              AND EXISTS (
                SELECT 1 FROM approval_notification_outbox o
                WHERE o.approval_id = r.approval_id
                  AND o.state = 'owed'
              )
            LIMIT 50
            """
          ).fetchall()
          owed_requests = [self._row_to_request(row) for row in owed_rows]
          prepared = self._reconcile_prepared_page_in_transaction(
            conn,
            cursor=prepared_cursor,
            page_size=prepared_page_size,
          )
          conn.commit()
      finally:
        if acquired_temporary_custody:
          self.close_custody()
    for owed_request in owed_requests:
      try:
        await self.enqueue_pending_approval_notification(owed_request)
      except Exception:
        log.warning(
          "approval maintenance failed to redrive owed notification for %s",
          owed_request.approval_id,
          exc_info=True,
        )
    return ApprovalMaintenanceResult(
      prepared=prepared,
    )

  async def reconcile_prepared_business_model_change(
    self,
    *,
    caller_kind: str,
    user_scope: str,
    idempotency_locator: str,
  ) -> TargetedPreparedReconciliationResult:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        record = _prepared_bm.get(
          conn,
          caller_kind=caller_kind,
          user_scope=user_scope,
          idempotency_locator=idempotency_locator,
        )
        if record is None:
          conn.commit()
          return TargetedPreparedReconciliationResult(record=None)
        result = self._reconcile_prepared_record_in_transaction(
          conn,
          record=record,
        )
        conn.commit()
        return result

  async def enqueue_pending_approval_notification(self, request: ApprovalRequest) -> dict[str, Any] | None:
    if request.state != "pending_user":
      return None
    now_text = _dt_to_text(self._utc_now())
    if approval_notification_policy_for_request(request) == "skip":
      async with self._lock:
        with self._connection() as conn:
          conn.execute("BEGIN IMMEDIATE")
          conn.execute(
            "DELETE FROM approval_notification_outbox WHERE approval_id = ? AND state = 'owed'",
            (request.approval_id,),
          )
          self._insert_notification_row(
            conn,
            approval_id=request.approval_id,
            channel="",
            destination="",
            state="skipped_policy",
            message="",
            now_text=now_text,
          )
          projection = self._notification_projection_for_conn(conn, request.approval_id)
          conn.commit()
      return projection

    destinations = await self._resolve_notification_destinations(request)
    if not destinations:
      async with self._lock:
        with self._connection() as conn:
          conn.execute("BEGIN IMMEDIATE")
          conn.execute(
            "DELETE FROM approval_notification_outbox WHERE approval_id = ? AND state = 'owed'",
            (request.approval_id,),
          )
          self._insert_notification_row(
            conn,
            approval_id=request.approval_id,
            channel="",
            destination="",
            state="skipped_no_destination",
            message="",
            now_text=now_text,
          )
          projection = self._notification_projection_for_conn(conn, request.approval_id)
          conn.commit()
      return projection

    message = render_approval_notification_message(request)
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
          "DELETE FROM approval_notification_outbox WHERE approval_id = ? AND state = 'owed'",
          (request.approval_id,),
        )
        for destination in destinations:
          self._insert_notification_row(
            conn,
            approval_id=request.approval_id,
            channel=destination.channel,
            destination=destination.destination,
            state="pending",
            message=message,
            now_text=now_text,
          )
        projection = self._notification_projection_for_conn(conn, request.approval_id)
        conn.commit()
    return projection

  async def deliver_pending_approval_notifications(self, *, limit: int = 50) -> int:
    if self._notification_sender is None:
      return 0
    max_rows = max(1, int(limit))
    delivered_or_failed = 0
    for _ in range(max_rows):
      rows = await self._claim_pending_notification_rows(limit=1)
      if not rows:
        break
      row = rows[0]
      try:
        await maybe_await(self._notification_sender(row))
      except (NotificationRefused, NotificationNotSent) as exc:
        await self._settle_notification(row, "failed_retryable", error=type(exc).__name__)
      except Exception as exc:
        if type(exc).__name__ == "ProductionSendHeld":
          await self._settle_notification(row, "failed_retryable", error=type(exc).__name__)
        else:
          await self._settle_notification(
            row, "delivery_unknown", error=type(exc).__name__, cause="send_unconfirmed"
          )
      except BaseException as exc:
        # A cancelled worker's thread may still complete its POST: settle, then re-raise.
        await asyncio.shield(
          self._settle_notification(
            row, "delivery_unknown", error=type(exc).__name__, cause="send_unconfirmed"
          )
        )
        raise
      else:
        await self._settle_notification(row, "sent")
      delivered_or_failed += 1
    return delivered_or_failed

  def schedule_approval_notification_delivery(self, *, limit: int = 50) -> bool:
    if self._notification_sender is None:
      return False
    try:
      loop = asyncio.get_running_loop()
    except RuntimeError:
      return False
    if self._notification_delivery_task is not None and not self._notification_delivery_task.done():
      return False
    self._notification_delivery_task = loop.create_task(
      self.deliver_pending_approval_notifications(limit=limit)
    )
    return True

  async def get_approval_notification_projection(self, approval_id: str) -> dict[str, Any] | None:
    with self._connection() as conn:
      return self._notification_projection_for_conn(conn, approval_id)

  async def retry_failed_approval_notifications(self, approval_id: str) -> dict[str, Any]:
    now_text = _dt_to_text(self._utc_now())
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
          """
          UPDATE approval_notification_outbox
          SET state = 'pending',
              updated_at = ?,
              last_error = NULL
          WHERE approval_id = ?
            AND state = 'failed_retryable'
            AND EXISTS (
              SELECT 1
              FROM approval_requests
              WHERE approval_requests.approval_id = approval_notification_outbox.approval_id
                AND approval_requests.state = 'pending_user'
            )
          """,
          (now_text, approval_id),
        )
        projection = self._notification_projection_for_conn(conn, approval_id)
        conn.commit()
    return {
      "approval_id": approval_id,
      "requeued": int(cursor.rowcount or 0),
      "notification": projection,
    }

  async def resend_unknown_approval_notification(
    self,
    approval_id: str,
    channel: str,
    destination: str,
    *,
    attempt_id: str | None = None,
    accept_duplicate: bool,
  ) -> dict[str, Any]:
    """The person's resend of one destination whose send may have been delivered.

    When ``attempt_id`` is provided, matches that exact attempt token; when omitted (``None``),
    only matches migrated legacy rows whose stored ``attempt_id`` is NULL (never arbitrarily
    requeuing a different unknown attempt with a real ``attempt_id``). Requires
    ``accept_duplicate=True``.
    """
    now_text = _dt_to_text(self._utc_now())
    normalized_attempt = (attempt_id or "").strip() or None
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        requeued = 0
        if accept_duplicate:
          requeued = int(conn.execute(
            """
            UPDATE approval_notification_outbox
            SET state = 'pending',
                updated_at = ?,
                unknown_cause = NULL,
                last_error = NULL
            WHERE approval_id = ?
              AND channel = ?
              AND destination = ?
              AND state = 'delivery_unknown'
              AND attempt_id IS ?
              AND EXISTS (
                SELECT 1
                FROM approval_requests
                WHERE approval_requests.approval_id = approval_notification_outbox.approval_id
                  AND approval_requests.state = 'pending_user'
              )
            """,
            (now_text, approval_id, channel, destination, normalized_attempt),
          ).rowcount or 0)
        projection = self._notification_projection_for_conn(conn, approval_id)
        conn.commit()
    return {"approval_id": approval_id, "requeued": requeued, "notification": projection}

  async def list_approval_notification_outbox(self, approval_id: str | None = None) -> list[dict[str, Any]]:
    with self._connection() as conn:
      if approval_id is None:
        rows = conn.execute(
          "SELECT * FROM approval_notification_outbox ORDER BY created_at ASC"
        ).fetchall()
      else:
        rows = conn.execute(
          "SELECT * FROM approval_notification_outbox WHERE approval_id = ? ORDER BY created_at ASC",
          (approval_id,),
        ).fetchall()
    return [dict(row) for row in rows]

  async def _emit(self, event_type: str, request: ApprovalRequest, **kwargs: Any) -> None:
    if self._audit_emitter is None:
      return
    emit = getattr(self._audit_emitter, "emit_audit_for_lifecycle_event", None)
    if emit is None:
      return
    kwargs.setdefault("skill", request.skill)
    await emit(event_type=event_type, request=request, raw_tool_args={}, **kwargs)

  async def _emit_grant(
    self,
    event_type: str,
    grant: PersistentGrant,
    *,
    request: ApprovalRequest | None = None,
  ) -> None:
    if self._audit_emitter is None:
      return
    emit = getattr(self._audit_emitter, "emit_grant_event", None)
    if emit is None:
      return
    await emit(event_type=event_type, grant=grant, request=request)

  @staticmethod
  def _event_type_for_state(state: str) -> str:
    return {
      "auto_approved": "auto_approved",
      "auto_denied": "auto_denied",
      "pending_user": "user_hold_started",
      "approved": "approved",
      "denied": "denied",
      "expired": "expired",
    }.get(state, state)

  async def _resolve_notification_destinations(self, request: ApprovalRequest):
    if self._notification_destination_resolver is None:
      return []
    raw_destinations = await maybe_await(self._notification_destination_resolver(request))
    return normalize_approval_notification_destinations(raw_destinations or [])

  async def _claim_pending_notification_rows(self, *, limit: int) -> list[dict[str, Any]]:
    now_text = _dt_to_text(self._utc_now())
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = [
          dict(row)
          for row in conn.execute(
            """
            SELECT outbox.*
            FROM approval_notification_outbox AS outbox
            JOIN approval_requests AS approvals
              ON approvals.approval_id = outbox.approval_id
            WHERE outbox.state = 'pending'
              AND approvals.state = 'pending_user'
            ORDER BY outbox.created_at ASC
            LIMIT ?
            """,
            (limit,),
          ).fetchall()
        ]
        claimed: list[dict[str, Any]] = []
        for row in rows:
          attempt_id = uuid4().hex
          cursor = conn.execute(
            """
            UPDATE approval_notification_outbox
            SET state = 'dispatching',
                updated_at = ?,
                attempt_count = attempt_count + 1,
                attempt_id = ?,
                custody_epoch = ?
            WHERE approval_id = ?
              AND channel = ?
              AND destination = ?
              AND state = 'pending'
            """,
            (
              now_text, attempt_id, self._custody_epoch,
              row["approval_id"], row["channel"], row["destination"],
            ),
          )
          if cursor.rowcount == 1:
            claimed.append({**row, "state": "dispatching", "attempt_id": attempt_id})
        conn.commit()
    return claimed

  @staticmethod
  def _insert_notification_row(
    conn: sqlite3.Connection,
    *,
    approval_id: str,
    channel: str,
    destination: str,
    state: str,
    message: str,
    now_text: str | None,
  ) -> None:
    conn.execute(
      """
      INSERT OR IGNORE INTO approval_notification_outbox (
        approval_id, channel, destination, state, message, dedupe_key,
        attempt_count, last_error, created_at, updated_at, sent_at
      ) VALUES (?, ?, ?, ?, ?, ?, 0, NULL, ?, ?, NULL)
      """,
      (
        approval_id,
        channel,
        destination,
        state,
        message,
        f"approval:{approval_id}:{channel}:{destination}",
        now_text,
        now_text,
      ),
    )

  async def _settle_notification(
    self,
    row: dict[str, Any],
    to_state: Literal["sent", "failed_retryable", "delivery_unknown"],
    *,
    error: str | None = None,
    cause: str | None = None,
  ) -> bool:
    """Settle the attempt that claimed `row`; False when another attempt holds it now."""
    now_text = _dt_to_text(self._utc_now())
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
          """
          UPDATE approval_notification_outbox
          SET state = ?,
              updated_at = ?,
              sent_at = CASE WHEN ? = 'sent' THEN ? ELSE sent_at END,
              last_error = ?,
              unknown_cause = ?
          WHERE approval_id = ?
            AND channel = ?
            AND destination = ?
            AND state = 'dispatching'
            AND attempt_id = ?
          """,
          (
            to_state, now_text, to_state, now_text,
            error[:500] if error else None, cause,
            row["approval_id"], row["channel"], row["destination"], row["attempt_id"],
          ),
        )
        conn.commit()
    if cursor.rowcount != 1:
      log.warning(
        "approval notification settle lost: approval=%s channel=%s attempt=%s",
        row["approval_id"], row["channel"], row["attempt_id"],
      )
      return False
    return True

  def _row_to_request_with_projection(self, row: sqlite3.Row) -> ApprovalRequest:
    request = self._row_to_request(row)
    with self._connection() as conn:
      notification = self._notification_projection_for_conn(conn, request.approval_id)
    if notification is None:
      return request
    return replace(request, notification=notification)

  @staticmethod
  def _notification_projection_for_conn(conn: sqlite3.Connection, approval_id: str) -> dict[str, Any] | None:
    rows = conn.execute(
      """
      SELECT state, channel, destination, attempt_id, unknown_cause, sent_at
      FROM approval_notification_outbox
      WHERE approval_id = ?
      ORDER BY created_at ASC, channel ASC, destination ASC
      """,
      (approval_id,),
    ).fetchall()
    if not rows:
      return None
    states = {str(row["state"]) for row in rows}
    state_order = [
      "delivery_unknown",
      "failed_retryable",
      "dispatching",
      "owed",
      "pending",
      "sent",
      "closed",
      "skipped_no_destination",
      "skipped_policy",
    ]
    state = next((candidate for candidate in state_order if candidate in states), None)
    if state is None:
      return None
    channels: list[str] = []
    for row in rows:
      channel = str(row["channel"] or "")
      if not channel or channel not in {"telegram", "email", "push"}:
        continue
      if row["state"] != state:
        continue
      if channel not in channels:
        channels.append(channel)
    projection: dict[str, Any] = {"state": state, "channels": channels}
    sent_values = sorted(str(row["sent_at"]) for row in rows if row["sent_at"])
    if sent_values:
      projection["last_sent_at"] = sent_values[-1]
    if state == "delivery_unknown":
      projection["unknown_deliveries"] = [
        {
          "channel": str(row["channel"] or ""),
          "destination": str(row["destination"] or ""),
          "attempt_id": (str(row["attempt_id"]).strip() or None)
          if row["attempt_id"] is not None
          else None,
          "unknown_cause": (str(row["unknown_cause"]).strip() or None)
          if row["unknown_cause"] is not None
          else None,
        }
        for row in rows
        if row["state"] == "delivery_unknown"
      ]
    return projection

  async def insert_or_verify_prepared_business_model_change(
    self,
    record: _prepared_bm.PreparedBusinessModelChange,
  ) -> tuple[_prepared_bm.PreparedBusinessModelChange, bool]:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        result = _prepared_bm.insert_or_verify(conn, record)
        conn.commit()
        return result

  async def get_prepared_business_model_change(
    self,
    *,
    caller_kind: str,
    user_scope: str,
    idempotency_locator: str,
  ) -> _prepared_bm.PreparedBusinessModelChange | None:
    async with self._lock:
      with self._connection() as conn:
        return _prepared_bm.get(
          conn,
          caller_kind=caller_kind,
          user_scope=user_scope,
          idempotency_locator=idempotency_locator,
        )

  async def transition_prepared_business_model_change(
    self,
    *,
    caller_kind: str,
    user_scope: str,
    idempotency_locator: str,
    expected: _prepared_bm.PreparedBusinessModelLifecycle,
    target: _prepared_bm.PreparedBusinessModelLifecycle,
    approval_id: str | None = None,
    approval_chain_id: str | None = None,
    execution_receipt: bytes | None = None,
    restoration_digest: str | None = None,
    checkpoint_id: str | None = None,
    consumed_at: str | None = None,
  ) -> _prepared_bm.PreparedBusinessModelChange:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        record = _prepared_bm.transition(
          conn,
          caller_kind=caller_kind,
          user_scope=user_scope,
          idempotency_locator=idempotency_locator,
          expected=expected,
          target=target,
          approval_id=approval_id,
          approval_chain_id=approval_chain_id,
          execution_receipt=execution_receipt,
          restoration_digest=restoration_digest,
          checkpoint_id=checkpoint_id,
          consumed_at=consumed_at,
        )
        conn.commit()
        return record

  async def resolve_raw_patch_authorization_reference(
    self,
    reference: str,
    *,
    owner_user_id: str,
  ) -> ApprovalRequest | None:
    """The ask an opaque route reference was minted for, only if it is ``owner_user_id``'s.

    The reference names the approval id; a raw approval id is not a reference.
    """

    approval_id = _raw_patch_auth.decode_reference(reference)
    return await self.get(approval_id, owner_user_id=owner_user_id)

  async def consume_raw_patch_authorization(
    self,
    *,
    approval_id: str,
    approval_chain_id: str,
    authorization_mode: str,
    grant_reference: str | None,
    cache_reference: str | None,
    user_id: str,
    tool_name: str,
    args_hash: str,
    change_set_id: str,
    change_hash: str,
    base_vector_hash: str,
    reviewed_change_binding_digest: str,
    execution_semantics_digest: str,
    prepared_payload_digest: str,
    claim_token: str,
    receipt: bytes,
  ) -> tuple[_raw_patch_auth.RawPatchAuthorizationConsumption, bool]:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._validate_raw_patch_authorization_locked(
          conn,
          approval_id=approval_id,
          approval_chain_id=approval_chain_id,
          authorization_mode=authorization_mode,
          grant_reference=grant_reference,
          cache_reference=cache_reference,
          user_id=user_id,
          tool_name=tool_name,
          args_hash=args_hash,
          change_set_id=change_set_id,
          change_hash=change_hash,
          base_vector_hash=base_vector_hash,
          reviewed_change_binding_digest=reviewed_change_binding_digest,
          execution_semantics_digest=execution_semantics_digest,
          prepared_payload_digest=prepared_payload_digest,
        )
        claim = _raw_patch_auth.get_claim(conn, approval_id=approval_id)
        if (
          claim is None
          or claim.claim_token != claim_token
          or claim.change_set_id != change_set_id
          or claim.change_hash != change_hash
          or claim.prepared_payload_digest != prepared_payload_digest
        ):
          raise _raw_patch_auth.RawPatchAuthorizationError(
            "raw patch authorization claim changed before consumption"
          )
        result = _raw_patch_auth.consume(
          conn,
          approval_id=approval_id,
          change_set_id=change_set_id,
          change_hash=change_hash,
          receipt=receipt,
        )
        _raw_patch_auth.finalize_claim(
          conn,
          approval_id=approval_id,
          claim_token=claim_token,
        )
        conn.commit()
        return result

  async def claim_raw_patch_authorization(
    self,
    *,
    approval_id: str,
    approval_chain_id: str,
    authorization_mode: str,
    grant_reference: str | None,
    cache_reference: str | None,
    user_id: str,
    tool_name: str,
    args_hash: str,
    change_set_id: str,
    change_hash: str,
    base_vector_hash: str,
    reviewed_change_binding_digest: str,
    execution_semantics_digest: str,
    prepared_payload_digest: str,
  ) -> _raw_patch_auth.RawPatchAuthorizationClaim:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._validate_raw_patch_authorization_locked(
          conn,
          approval_id=approval_id,
          approval_chain_id=approval_chain_id,
          authorization_mode=authorization_mode,
          grant_reference=grant_reference,
          cache_reference=cache_reference,
          user_id=user_id,
          tool_name=tool_name,
          args_hash=args_hash,
          change_set_id=change_set_id,
          change_hash=change_hash,
          base_vector_hash=base_vector_hash,
          reviewed_change_binding_digest=reviewed_change_binding_digest,
          execution_semantics_digest=execution_semantics_digest,
          prepared_payload_digest=prepared_payload_digest,
        )
        claim, _created = _raw_patch_auth.claim(
          conn,
          approval_id=approval_id,
          claim_token=secrets.token_urlsafe(32),
          change_set_id=change_set_id,
          change_hash=change_hash,
          prepared_payload_digest=prepared_payload_digest,
        )
        conn.commit()
        return claim

  async def release_raw_patch_authorization_claim(
    self,
    *,
    approval_id: str,
    approval_chain_id: str,
    authorization_mode: str,
    grant_reference: str | None,
    cache_reference: str | None,
    user_id: str,
    tool_name: str,
    args_hash: str,
    change_set_id: str,
    change_hash: str,
    base_vector_hash: str,
    reviewed_change_binding_digest: str,
    execution_semantics_digest: str,
    prepared_payload_digest: str,
    claim_token: str,
  ) -> None:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        self._validate_raw_patch_authorization_locked(
          conn,
          approval_id=approval_id,
          approval_chain_id=approval_chain_id,
          authorization_mode=authorization_mode,
          grant_reference=grant_reference,
          cache_reference=cache_reference,
          user_id=user_id,
          tool_name=tool_name,
          args_hash=args_hash,
          change_set_id=change_set_id,
          change_hash=change_hash,
          base_vector_hash=base_vector_hash,
          reviewed_change_binding_digest=reviewed_change_binding_digest,
          execution_semantics_digest=execution_semantics_digest,
          prepared_payload_digest=prepared_payload_digest,
        )
        _raw_patch_auth.release_claim(
          conn,
          approval_id=approval_id,
          claim_token=claim_token,
        )
        conn.commit()

  async def heartbeat_raw_patch_authorization_claim(
    self,
    *,
    approval_id: str,
    claim_token: str,
    lease_seconds: float = 120.0,
  ) -> _raw_patch_auth.RawPatchAuthorizationClaim:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        claim = _raw_patch_auth.heartbeat_claim(
          conn,
          approval_id=approval_id,
          claim_token=claim_token,
          lease_seconds=lease_seconds,
        )
        conn.commit()
        return claim

  def _validate_raw_patch_authorization_locked(
    self,
    conn: sqlite3.Connection,
    *,
    approval_id: str,
    approval_chain_id: str,
    authorization_mode: str,
    grant_reference: str | None,
    cache_reference: str | None,
    user_id: str,
    tool_name: str,
    args_hash: str,
    change_set_id: str,
    change_hash: str,
    base_vector_hash: str,
    reviewed_change_binding_digest: str,
    execution_semantics_digest: str,
    prepared_payload_digest: str,
  ) -> None:
    row = conn.execute(
      "SELECT * FROM approval_requests WHERE approval_id = ?",
      (approval_id,),
    ).fetchone()
    if row is None:
      raise KeyError(f"approval request not found: {approval_id}")
    request = self._row_to_request(row)
    expected = {
      "approval_chain_id": approval_chain_id,
      "authorization_mode": authorization_mode,
      "grant_reference": grant_reference,
      "cache_reference": cache_reference,
      "user_id": user_id,
      "tool_name": tool_name,
      "tool_class": "state_write",
      "args_hash": args_hash,
      "identity_source": "reviewed_change_binding",
      "change_set_id": change_set_id,
      "change_hash": change_hash,
      "base_vector_hash": base_vector_hash,
      "reviewed_change_binding_digest": reviewed_change_binding_digest,
      "execution_semantics_digest": execution_semantics_digest,
    }
    if any(
      getattr(request, field_name) != expected_value
      for field_name, expected_value in expected.items()
    ):
      raise _raw_patch_auth.RawPatchAuthorizationError(
        "approval identity changed before raw patch execution"
      )
    if (
      request.state not in {"approved", "auto_approved"}
      or request.decision != request.state
    ):
      raise _raw_patch_auth.RawPatchAuthorizationError(
        "approval outcome is not executable for raw patch execution"
      )
    prepared = _raw_patch_auth.get_prepared(conn, approval_id=approval_id)
    if (
      prepared is None
      or prepared.prepared_payload_digest != prepared_payload_digest
    ):
      raise _raw_patch_auth.RawPatchAuthorizationError(
        "prepared patch identity changed before raw patch execution"
      )

  async def bind_raw_patch_prepared_authorization(
    self,
    *,
    approval_id: str,
    prepared_payload: bytes,
  ) -> tuple[_raw_patch_auth.RawPatchPreparedAuthorization, bool]:
    async with self._lock:
      with self._connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
          "SELECT approval_id FROM approval_requests WHERE approval_id = ?",
          (approval_id,),
        ).fetchone()
        if row is None:
          raise KeyError(f"approval request not found: {approval_id}")
        result = _raw_patch_auth.bind_prepared(
          conn,
          approval_id=approval_id,
          prepared_payload=prepared_payload,
        )
        conn.commit()
        return result

  async def get_raw_patch_prepared_authorization(
    self,
    *,
    approval_id: str,
  ) -> _raw_patch_auth.RawPatchPreparedAuthorization | None:
    async with self._lock:
      with self._connection() as conn:
        return _raw_patch_auth.get_prepared(conn, approval_id=approval_id)

  async def get_raw_patch_authorization_consumption(
    self,
    *,
    approval_id: str,
  ) -> _raw_patch_auth.RawPatchAuthorizationConsumption | None:
    async with self._lock:
      with self._connection() as conn:
        return _raw_patch_auth.get(conn, approval_id=approval_id)

  @staticmethod
  def _request_to_row(request: ApprovalRequest) -> dict[str, Any]:
    return _rows.request_to_row(request)

  @staticmethod
  def _row_to_request(row: sqlite3.Row) -> ApprovalRequest:
    return _rows.row_to_request(row)

  @staticmethod
  def _row_to_grant(row: sqlite3.Row) -> PersistentGrant:
    return _rows.row_to_grant(row)

  @staticmethod
  def _row_to_delegation_grant(row: sqlite3.Row) -> DelegationGrant:
    return _rows.row_to_delegation_grant(row)


async def maintain_pending_loop(store: SQLiteApprovalStore, *, interval_seconds: float = 30.0) -> None:
  prepared_cursor: PreparedReconciliationCursor | None = None
  while True:
    await asyncio.sleep(interval_seconds)
    result = await store.maintain_pending(
      prepared_cursor=prepared_cursor
    )
    schedule_delivery = getattr(store, "schedule_approval_notification_delivery", None)
    if callable(schedule_delivery):
      schedule_delivery()
    prepared_cursor = result.prepared.cursor
    fields = {
      "prepared_scanned": result.prepared.scanned,
      "prepared_authorized": result.prepared.authorized,
      "prepared_denied": result.prepared.denied,
      "prepared_expired": result.prepared.expired,
      "prepared_cursor": (
        result.prepared.cursor.log_token
        if result.prepared.cursor is not None
        else None
      ),
      "prepared_cursor_wrapped": result.prepared.wrapped,
      "prepared_missing_approval": result.prepared.missing_approval,
      "prepared_unknown_approval_state": result.prepared.unknown_approval_state,
      "prepared_lineage_conflict": result.prepared.lineage_conflict,
      "prepared_cas_conflict": result.prepared.cas_conflict,
    }
    log.info("approval maintenance completed", extra=fields)
    if result.prepared.conflict_count:
      log.warning("prepared BusinessModel reconciliation conflicts", extra=fields)
