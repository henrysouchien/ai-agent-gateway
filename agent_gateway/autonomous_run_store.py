"""The run owner's records: one row per autonomous run in a SQLite database.

``AutonomousRegistry`` keeps each run's manifest (``_manifest_payload``, unchanged
in shape) as the ``payload`` of one row, written at every state change, and
rehydrates from these rows. Events, logs, spill directories and owner leases stay
in the registry's local log directory as the live owner's scratch.

Where the database is: ``artifact_paths.autonomous_run_store_path``. A placed
runtime names it in its desk's parent-only gateway root
(``runtime_placement.desk_gateway_state``), outside every child write grant, where
``desk_sync`` holds it from its registry and Litestream replicates it as
``users/<storage_id>/gateway/<name>``; unplaced, it sits in the registry's own log
directory, the scope of its run-mutation lock.

The store follows ``api/jobs/store.py``: a connection per call, autocommit with
``BEGIN IMMEDIATE`` for writes, ``synchronous = FULL``, ``busy_timeout``, WAL mode
set on a fresh file and verified on every open (Litestream replicates the WAL;
``desk_sync`` does not check the journal mode, so this store is the only guard),
and ``PRAGMA user_version`` as the schema version. Checkpoints stay SQLite's
default PASSIVE autocheckpoint: this store never runs a TRUNCATE or RESTART
checkpoint, because the one thing Litestream needs is that nothing else
truncates the WAL behind it.

One writer process: the gateway that owns the runs. A run's first write is an
INSERT that refuses an existing ``task_seq`` or ``control_run_id``; every later
write is an UPDATE of that live row. ``writer_epoch`` and ``took_over`` are written
NULL ("not stated") until the run owner is handed its writer epoch.

Manifest files written by earlier revisions (``bg_N.task.json``) are imported
when a log directory's store is opened by the registry, and renamed
``bg_N.task.json.imported``; the import's marker commits only once every file is
decided, and nothing reads a manifest file after that. Other processes read the
rows with ``read_stored_runs`` (a copy of the main file when the store holds no
WAL frame, SQLite's own read otherwise); the caller holds no connection to the store.

Payload migrations: a change to the payload's shape ships an in-store
migration (``_PAYLOAD_MIGRATIONS``) that rewrites the stored payloads, never a
skip of the rows a new reader would refuse. A migration is named and idempotent.
It is applied at every store open, after the schema is verified (a database
restored from a replica an older revision wrote is rewritten before any row is
read), and inside ``import_manifest_files``, in the transaction that inserts the
rows (a manifest file an older revision wrote can be imported at a later open
than the first). It rewrites every row, quarantined rows included, and changes
no column but ``payload``. ``store_meta`` records, once per migration name, when
it first changed a row; an open that finds nothing to change writes nothing.

Call rows (``autonomous_calls``): one row per tool call a run's child reports
before it dispatches, keyed ``(control_run_id, call_seq)``: ``call_seq`` is the
child's own counter, because a provider's tool call id repeats across turns. The
table is added to a schema version 1 store at open (``CREATE TABLE IF NOT EXISTS``). No method
deletes call rows; ``delete`` and ``quarantine`` of a run leave its call rows.

Load rows (``autonomous_loads``): one row per tool load a run's child reports,
keyed ``(control_run_id, load_seq)``: ``load_seq`` is the child's own counter, so
one run's rows are 1..n. It is added at open the way ``autonomous_calls`` is, a
write lands only while the run has a live row, a key clash is a refusal and
never an overwrite, and no method deletes a load row.
Each row names its party; rows predating the additive party column retain NULL.

Input request rows (``autonomous_input_requests``) hold a run's typed question,
delivery digest and durable answer acknowledgement. The table is additive;
chain reads use the caller's predecessor resolver and refuse an unreadable
link rather than returning only part of the blocking facts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import time
from typing import Any, Literal

from .mcp_activation import require_load_party
from .control_run_lifecycle import CONTROL_RUN_STATE_CLASSIFICATION, canonical_control_run_state
from .runtime_placement import LITESTREAM_TABLES

__all__ = [
  "AlreadyLaunched",
  "Applied",
  "FINAL_LAUNCH_PHASES",
  "InputRequestReadRefused",
  "InvalidLaunchTransitionError",
  "LAUNCH_CAUSE_KINDS",
  "LAUNCH_EVENTS",
  "LAUNCH_PHASES",
  "LaunchCause",
  "LaunchCauseKind",
  "LaunchEvent",
  "LaunchLookupResult",
  "LaunchPhase",
  "LegacyLaunches",
  "Lost",
  "NoLaunch",
  "Reserved",
  "StoredLaunch",
  "next_launch_phase",
  "AutonomousRunStore",
  "AutonomousRunStoreAbsentError",
  "AutonomousRunStoreError",
  "AutonomousRunStoreImportPendingError",
  "AutonomousRunStoreSchemaError",
  "AutonomousRunStoreUnavailableError",
  "MANIFEST_FILE_IMPORTED_SUFFIX",
  "ManifestFileImport",
  "PlacedRunStoreLocationError",
  "SCHEMA_VERSION",
  "StoredCall",
  "StoredLoad",
  "StoredRun",
  "StoredRunsRead",
  "HostRuns",
  "read_host_runs",
  "parse_run_identity",
  "StoredRunOwnerError",
  "stored_run_owner",
  "read_stored_runs",
]

SCHEMA_VERSION = 1
_WAL_HEADER_BYTES = 32
_COPY_ATTEMPTS = 3
_BUSY_TIMEOUT_MS = 5000
_TASK_ID_RE = re.compile(r"^bg_(\d+)$")
_MAX_TASK_SEQ = 2**63 - 1
_MANIFEST_FILE_RE = re.compile(r"^bg_(\d+)\.task\.json$")
MANIFEST_FILE_IMPORTED_SUFFIX = ".imported"
_IMPORT_MARKER = "manifest_files_imported_at"
_MIGRATION_META_PREFIX = "payload_migration:"
_LOGGER = logging.getLogger("agent_gateway.autonomous_run_store")

_DDL = (
  """
  CREATE TABLE autonomous_runs (
    task_seq INTEGER PRIMARY KEY CHECK (task_seq >= 0),
    task_id TEXT NOT NULL UNIQUE CHECK (task_id = 'bg_' || task_seq),
    control_run_id TEXT NOT NULL UNIQUE CHECK (length(control_run_id) > 0),
    state TEXT NOT NULL,
    payload TEXT NOT NULL CHECK (json_valid(payload) AND json_type(payload) = 'object'),
    writer_epoch INTEGER CHECK (writer_epoch >= 1),
    took_over TEXT CHECK (took_over IN ('first', 'termination_proven', 'expired')),
    quarantined_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    CHECK ((writer_epoch IS NULL) = (took_over IS NULL))
  )
  """,
  """
  CREATE TABLE store_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
  ) WITHOUT ROWID
  """,
)
_TABLES = frozenset({"autonomous_runs", "store_meta"})
_INPUT_REQUESTS_DDL = """
  CREATE TABLE IF NOT EXISTS autonomous_input_requests (
    decision_id TEXT PRIMARY KEY, control_run_id TEXT NOT NULL, call_seq INTEGER NOT NULL,
    request_json TEXT NOT NULL, requested_at REAL NOT NULL,
    answer_digest TEXT, delivered_at REAL, acknowledged_at REAL, acknowledged_by TEXT, withdrawn_at REAL,
    UNIQUE (control_run_id, call_seq),
    CHECK (call_seq > 0),
    CHECK ((answer_digest IS NULL) = (delivered_at IS NULL)),
    CHECK ((acknowledged_at IS NULL) = (acknowledged_by IS NULL)),
    CHECK (acknowledged_at IS NULL OR delivered_at IS NOT NULL))
"""

# Additive to schema version 1: created at open when absent, so a store an earlier
# revision made gains it, and an earlier revision opening one that has it ignores
# it (``_verify`` checks only that its own tables exist). Foreign keys are never
# enabled on this store's connections, so ``REFERENCES`` documents the key and no
# delete or quarantine of a run touches its call rows.
_CALLS_DDL = """
  CREATE TABLE IF NOT EXISTS autonomous_calls (
    control_run_id TEXT NOT NULL REFERENCES autonomous_runs(control_run_id),
    call_seq INTEGER NOT NULL CHECK (call_seq > 0),
    tool_call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    tool_risk TEXT NOT NULL CHECK (tool_risk IN ('read_only', 'idempotent_write', 'side_effecting')),
    intent_at REAL NOT NULL,
    outcome TEXT CHECK (outcome IN ('completed', 'not_dispatched')),
    outcome_at REAL,
    approval_id TEXT CHECK (approval_id IS NULL OR length(approval_id) > 0),
    CHECK ((outcome IS NULL) = (outcome_at IS NULL)),
    PRIMARY KEY (control_run_id, call_seq)
  ) WITHOUT ROWID
"""
# Same rules as ``_CALLS_DDL``: additive at open, no foreign keys enforced.
_LOADS_DDL = """
  CREATE TABLE IF NOT EXISTS autonomous_loads (
    control_run_id TEXT NOT NULL REFERENCES autonomous_runs(control_run_id),
    load_seq INTEGER NOT NULL CHECK (load_seq > 0),
    party TEXT CHECK (party IS NULL OR length(party) BETWEEN 1 AND 256),
    record TEXT NOT NULL,
    recorded_at REAL NOT NULL,
    PRIMARY KEY (control_run_id, load_seq)
  ) WITHOUT ROWID
"""
_CALL_RISKS = frozenset({"read_only", "idempotent_write", "side_effecting"})
_CALL_OUTCOMES = frozenset({"completed", "not_dispatched"})

# Additive at open, no foreign keys enforced: a launch row survives the delete,
# quarantine and rewrite of its run row.
_LAUNCHES_DDL = """
  CREATE TABLE IF NOT EXISTS autonomous_launches (
    launch_id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_user_id TEXT CHECK (owner_user_id IS NULL OR length(owner_user_id) > 0),
    control_run_id TEXT NOT NULL CHECK (length(control_run_id) > 0),
    task_id TEXT NOT NULL CHECK (length(task_id) > 0),
    cause_kind TEXT NOT NULL CHECK (cause_kind IN ('schedule_occurrence', 'approval', 'job_attempt', 'direct', 'unrecorded')),
    cause_key TEXT,
    phase TEXT NOT NULL CHECK (phase IN ('reserved', 'handing', 'delivered', 'aborted', 'unknown', 'legacy')),
    abort_reason TEXT,
    cleaned_at REAL,
    reserved_at REAL NOT NULL,
    settled_at REAL,
    CHECK ((owner_user_id IS NOT NULL) OR (phase = 'legacy')),
    CHECK ((cause_kind IN ('direct', 'unrecorded')) = (cause_key IS NULL)),
    CHECK (cause_key IS NULL OR length(cause_key) > 0),
    CHECK ((phase = 'aborted') = (abort_reason IS NOT NULL)),
    CHECK (abort_reason IS NULL OR length(abort_reason) > 0),
    CHECK ((phase IN ('reserved', 'handing')) = (settled_at IS NULL))
  )
"""
_LAUNCHES_INDEXES_DDL = (
  """
  CREATE UNIQUE INDEX IF NOT EXISTS idx_autonomous_launches_active_run_id
    ON autonomous_launches (control_run_id)
    WHERE phase NOT IN ('aborted', 'legacy')
  """,
  """
  CREATE UNIQUE INDEX IF NOT EXISTS idx_autonomous_launches_active_cause
    ON autonomous_launches (owner_user_id, cause_kind, cause_key)
    WHERE phase NOT IN ('aborted', 'legacy') AND cause_key IS NOT NULL
  """,
)
_LAUNCH_COLUMNS = (
  "launch_id, owner_user_id, control_run_id, task_id, cause_kind, cause_key, "
  "phase, abort_reason, cleaned_at, reserved_at, settled_at"
)

LaunchPhase = Literal["reserved", "handing", "delivered", "aborted", "unknown", "legacy"]
LaunchCauseKind = Literal["schedule_occurrence", "approval", "job_attempt", "direct", "unrecorded"]
LaunchEvent = Literal[
  "reserve",
  "begin_handoff",
  "finish_handoff",
  "fail_handoff",
  "abort",
  "restart_lease_released",
  "restart_lease_unprovable",
]

LAUNCH_PHASES: frozenset[str] = frozenset({
  "reserved", "handing", "delivered", "aborted", "unknown", "legacy",
})
FINAL_LAUNCH_PHASES: frozenset[str] = frozenset({
  "delivered", "aborted", "unknown", "legacy",
})
LAUNCH_CAUSE_KINDS: frozenset[str] = frozenset({
  "schedule_occurrence", "approval", "job_attempt", "direct", "unrecorded",
})
LAUNCH_EVENTS: frozenset[str] = frozenset({
  "reserve",
  "begin_handoff",
  "finish_handoff",
  "fail_handoff",
  "abort",
  "restart_lease_released",
  "restart_lease_unprovable",
})

_LAUNCH_TRANSITIONS: dict[tuple[LaunchPhase | None, LaunchEvent], LaunchPhase] = {
  (None, "reserve"): "reserved",
  ("reserved", "begin_handoff"): "handing",
  ("reserved", "abort"): "aborted",
  ("reserved", "restart_lease_released"): "aborted",
  ("reserved", "restart_lease_unprovable"): "unknown",
  ("handing", "finish_handoff"): "delivered",
  ("handing", "fail_handoff"): "unknown",
  ("handing", "restart_lease_released"): "unknown",
  ("handing", "restart_lease_unprovable"): "unknown",
}


class InvalidLaunchTransitionError(ValueError):
  """A launch lifecycle transition refused by the transition table."""

  def __init__(self, phase: str | None, event: str) -> None:
    self.phase = phase
    self.event = event
    super().__init__(f"invalid launch transition: phase={phase!r}, event={event!r}")


def next_launch_phase(phase: LaunchPhase | None, event: LaunchEvent) -> LaunchPhase:
  """Pure transition table for autonomous run launches; refuses every unlisted pair."""
  target = _LAUNCH_TRANSITIONS.get((phase, event))
  if target is None:
    raise InvalidLaunchTransitionError(phase, event)
  return target


@dataclass(frozen=True, slots=True)
class LaunchCause:
  """Why a launch was requested: schedule occurrence, approval, job attempt, direct, or unrecorded."""

  kind: LaunchCauseKind
  key: str | None = None

  def __post_init__(self) -> None:
    if self.kind not in LAUNCH_CAUSE_KINDS:
      raise ValueError(f"unknown launch cause_kind: {self.kind!r}")
    if self.kind in ("direct", "unrecorded"):
      if self.key is not None:
        raise ValueError(f"launch cause_kind {self.kind!r} must have cause_key=None")
    else:
      if not isinstance(self.key, str) or not self.key or "\x00" in self.key:
        raise ValueError(f"launch cause_kind {self.kind!r} requires a non-empty cause_key")

  @classmethod
  def schedule_occurrence(cls, schedule_id: str, due_at: str) -> LaunchCause:
    sid = str(schedule_id or "").strip()
    due = str(due_at or "").strip()
    if not sid or not due:
      raise ValueError("schedule_occurrence cause requires schedule_id and due_at")
    return cls(kind="schedule_occurrence", key=f"{sid}|{due}")

  @classmethod
  def approval(cls, approval_id: str) -> LaunchCause:
    aid = str(approval_id or "").strip()
    if not aid:
      raise ValueError("approval cause requires approval_id")
    return cls(kind="approval", key=aid)

  @classmethod
  def job_attempt(cls, run_id: str) -> LaunchCause:
    rid = str(run_id or "").strip()
    if not rid:
      raise ValueError("job_attempt cause requires run_id")
    return cls(kind="job_attempt", key=rid)

  @classmethod
  def direct(cls) -> LaunchCause:
    return cls(kind="direct", key=None)


@dataclass(frozen=True, slots=True)
class StoredLaunch:
  """One recorded launch attempt in ``autonomous_launches``."""

  launch_id: int
  owner_user_id: str | None
  control_run_id: str
  task_id: str
  cause_kind: LaunchCauseKind
  cause_key: str | None
  phase: LaunchPhase
  abort_reason: str | None
  cleaned_at: float | None
  reserved_at: float
  settled_at: float | None


@dataclass(frozen=True, slots=True)
class Reserved:
  """A launch reservation committed together with its starting run row."""

  launch_id: int
  launch: StoredLaunch


@dataclass(frozen=True, slots=True)
class AlreadyLaunched:
  """A reservation refused because an active or delivered launch already holds the run id or cause."""

  launch: StoredLaunch
  conflict: Literal["run_id", "cause"]


@dataclass(frozen=True, slots=True)
class Applied:
  """A conditional launch phase transition applied."""

  launch: StoredLaunch


@dataclass(frozen=True, slots=True)
class Lost:
  """A conditional launch phase transition lost the race against another state."""

  current: StoredLaunch | None


@dataclass(frozen=True, slots=True)
class LegacyLaunches:
  """One or more backfilled ``legacy`` launch rows."""

  launches: tuple[StoredLaunch, ...]

  @property
  def runs(self) -> tuple[str, ...]:
    return tuple(item.control_run_id for item in self.launches)


@dataclass(frozen=True, slots=True)
class NoLaunch:
  """No launch row recorded for the queried run or cause."""


LaunchLookupResult = StoredLaunch | LegacyLaunches | NoLaunch


def _stored_launch(row: sqlite3.Row | tuple[Any, ...]) -> StoredLaunch:
  (
    launch_id, owner_user_id, control_run_id, task_id,
    cause_kind, cause_key, phase, abort_reason, cleaned_at, reserved_at, settled_at,
  ) = row
  return StoredLaunch(
    launch_id=int(launch_id),
    owner_user_id=None if owner_user_id is None else str(owner_user_id),
    control_run_id=str(control_run_id),
    task_id=str(task_id),
    cause_kind=cause_kind,
    cause_key=None if cause_key is None else str(cause_key),
    phase=phase,
    abort_reason=None if abort_reason is None else str(abort_reason),
    cleaned_at=None if cleaned_at is None else float(cleaned_at),
    reserved_at=float(reserved_at),
    settled_at=None if settled_at is None else float(settled_at),
  )


def _backfill_legacy_launches(conn: sqlite3.Connection, now: float) -> None:
  """Write one ``legacy`` launch row for every run row (quarantined included) that has none.

  Derives no phase from the run's state. Cause is ``approval`` only where the
  payload records ``resumed_approval_id``, else ``unrecorded``. Legacy rows sit
  outside both unique indexes, so multiple old successors of one approval all
  backfill cleanly.
  """
  missing = conn.execute(
    "SELECT r.task_id, r.control_run_id, r.payload, r.created_at, r.updated_at "
    "FROM autonomous_runs r "
    "WHERE NOT EXISTS (SELECT 1 FROM autonomous_launches l WHERE l.control_run_id = r.control_run_id) "
    "ORDER BY r.task_seq"
  ).fetchall()
  for task_id, control_run_id, encoded_payload, created_at, updated_at in missing:
    owner_user_id: str | None = None
    cause_kind: LaunchCauseKind = "unrecorded"
    cause_key: str | None = None
    try:
      payload = json.loads(encoded_payload)
    except (TypeError, ValueError):
      payload = None
    if isinstance(payload, dict):
      try:
        owner_user_id = stored_run_owner(str(control_run_id), payload)
      except StoredRunOwnerError:
        owner_user_id = None
      raw_approval_id = payload.get("resumed_approval_id")
      if isinstance(raw_approval_id, str) and raw_approval_id.strip():
        cause_kind = "approval"
        cause_key = raw_approval_id.strip()
    reserved_at = float(created_at) if created_at is not None else now
    settled_at = float(updated_at) if updated_at is not None else reserved_at
    conn.execute(
      "INSERT INTO autonomous_launches "
      "(owner_user_id, control_run_id, task_id, cause_kind, cause_key, phase, abort_reason, cleaned_at, reserved_at, settled_at) "
      "VALUES (?, ?, ?, ?, ?, 'legacy', NULL, NULL, ?, ?)",
      (owner_user_id, str(control_run_id), str(task_id), cause_kind, cause_key, reserved_at, settled_at),
    )


def _require_call_seq(call_seq: int) -> None:
  if type(call_seq) is not int or call_seq <= 0:
    raise ValueError(f"call_seq must be a positive integer: {call_seq!r}")


class AutonomousRunStoreError(Exception):
  """Base of every refusal this store raises."""


class InputRequestReadRefused(AutonomousRunStoreError):
  """The registry could not read the complete input-request chain."""

  reason = "unreadable"

  def __init__(self, control_run_id: str) -> None:
    self.control_run_id = control_run_id
    super().__init__(f"unreadable: input request chain at {control_run_id}")


class AutonomousRunStoreUnavailableError(AutonomousRunStoreError):
  """The store file cannot be examined, opened or read."""


class AutonomousRunStoreAbsentError(AutonomousRunStoreUnavailableError):
  """No file is at the store's path."""


class AutonomousRunStoreSchemaError(AutonomousRunStoreError):
  """The file is not this store, is another schema version, is not in WAL mode, or holds a row whose payload is not a JSON object."""


class AutonomousRunStoreImportPendingError(AutonomousRunStoreError):
  """The store's one-time import of manifest files has not committed: its rows are not yet every run."""


class PlacedRunStoreLocationError(AutonomousRunStoreError):
  """A placed runtime's run database path is unset or is not the registered path the placement answers."""


@dataclass(frozen=True)
class StoredRun:
  """One stored row (live unless read with include_quarantined): the run's manifest and the columns beside it."""

  task_seq: int
  task_id: str
  control_run_id: str
  state: str
  payload: dict[str, Any]
  writer_epoch: int | None
  took_over: str | None
  updated_at: float


@dataclass(frozen=True, slots=True)
class StoredRunsRead:
  """What ``read_stored_runs`` returns: the live rows and whether they came from a copy of the main file or SQLite's own read."""

  rows: list[StoredRun]
  read: Literal["copy", "in_place"]


@dataclass(frozen=True)
class StoredCall:
  """One call row with no outcome: dispatched with no result known, or parked on an approval."""

  call_seq: int
  tool_call_id: str
  tool_name: str
  tool_risk: str
  intent_at: float
  approval_id: str | None = None


@dataclass(frozen=True)
class StoredLoad:
  """One load row: the child's sequence number, the record's JSON text and when the child sent it."""

  load_seq: int
  party: str | None
  record_json: str
  recorded_at: float


@dataclass(frozen=True)
class ManifestFileImport:
  """What one import of a log directory's manifest files did; every field is a file name.

  ``imported``: files whose run is a row after the call, each renamed.
  ``refused``: files that were read and are not a current-version run record.
  ``undecided``: files whose bytes could not be read, or whose key is held by a
  different run. ``marker_committed`` is True when the store's import marker is
  present afterwards (no ``undecided`` file, or the import had already finished).
  """

  imported: tuple[str, ...]
  refused: tuple[str, ...]
  undecided: tuple[str, ...]
  marker_committed: bool


@dataclass(frozen=True)
class _RowKey:
  task_seq: int
  task_id: str
  control_run_id: str
  state: str
  encoded: str


def _encode_payload(payload: Mapping[str, Any]) -> str:
  """The one encoding of a row's payload, for a first write, an update and a migration."""
  return json.dumps(dict(payload), sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class _PayloadMigration:
  """A named, idempotent rewrite of stored payloads.

  ``json_path`` selects the rows to rewrite: those whose payload holds a value
  (a JSON null included) at that path. ``rewrite`` edits a selected row's
  decoded payload in place and must leave it unselected.
  """

  name: str
  json_path: str
  rewrite: Callable[[dict[str, Any]], None]


def _drop_approve_live_orders(payload: dict[str, Any]) -> None:
  settings = payload.get("launch_approval_settings")
  if isinstance(settings, dict):
    settings.pop("approve_live_orders", None)


_PAYLOAD_MIGRATIONS = (
  _PayloadMigration(
    name="drop_approve_live_orders",
    json_path="$.launch_approval_settings.approve_live_orders",
    rewrite=_drop_approve_live_orders,
  ),
)


def _apply_payload_migrations(conn: sqlite3.Connection, now: float) -> None:
  """Apply every payload migration to every row, inside the caller's open write transaction.

  Only ``payload`` changes: ``state``, ``updated_at``, ``created_at`` and
  ``quarantined_at`` state nothing a migration knows. The migration's
  ``store_meta`` row is written the first time it changes a row and never
  rewritten; with no row to change nothing at all is written.
  """

  for migration in _PAYLOAD_MIGRATIONS:
    stale = conn.execute(
      "SELECT task_seq, payload FROM autonomous_runs WHERE json_type(payload, ?) IS NOT NULL",
      (migration.json_path,),
    ).fetchall()
    if not stale:
      continue
    for task_seq, encoded in stale:
      payload = json.loads(encoded)
      migration.rewrite(payload)
      conn.execute(
        "UPDATE autonomous_runs SET payload = ? WHERE task_seq = ?",
        (_encode_payload(payload), task_seq),
      )
    conn.execute(
      "INSERT OR IGNORE INTO store_meta (key, value) VALUES (?, ?)",
      (f"{_MIGRATION_META_PREFIX}{migration.name}", repr(now)),
    )


def _row_key(payload: Mapping[str, Any]) -> _RowKey:
  """The one parser of a row's key: ValueError unless the payload satisfies every CHECK of the table.

  ``task_seq >= 0`` and ``task_id = 'bg_' || task_seq``: the task id is the
  canonical ``bg_<n>`` of its own number, and that number fits SQLite's INTEGER.
  ``length(control_run_id) > 0``: a non-empty string with no NUL (SQLite's
  ``length`` stops at the first NUL). ``state`` is non-empty text. ``payload``
  is valid JSON and an object: ``json.dumps`` of a mapping, without NaN or
  infinity. The epoch columns are not part of the key and stay NULL.
  """
  task_id = payload.get("task_id")
  control_run_id = payload.get("control_run_id")
  state = payload.get("state")
  if not isinstance(task_id, str) or (match := _TASK_ID_RE.fullmatch(task_id)) is None:
    raise ValueError("autonomous run payload has no bg_N task_id")
  task_seq = int(match.group(1))
  if task_id != f"bg_{task_seq}" or task_seq > _MAX_TASK_SEQ:
    raise ValueError("autonomous run payload task_id is not the canonical bg_N of its number")
  if not isinstance(control_run_id, str) or not control_run_id or "\x00" in control_run_id:
    raise ValueError("autonomous run payload has no control_run_id")
  if not isinstance(state, str) or not state:
    raise ValueError("autonomous run payload has no state")
  return _RowKey(
    task_seq=task_seq,
    task_id=task_id,
    control_run_id=control_run_id,
    state=state,
    encoded=_encode_payload(payload),
  )


def _manifest_file_key(raw: bytes, file_name: str, manifest_version: int) -> _RowKey:
  """The row key of a manifest file's bytes; ValueError when they are not a current-version run record of that file."""
  payload = json.loads(raw.decode("utf-8"))
  if not isinstance(payload, dict) or payload.get("manifest_version") != manifest_version:
    raise ValueError("not a current manifest")
  key = _row_key(payload)
  if f"{key.task_id}.task.json" != file_name:
    raise ValueError("task_id does not name its file")
  return key


def _user_tables(conn: sqlite3.Connection) -> set[str]:
  """The store's tables: all but SQLite's own and Litestream's, so a file Litestream reached first is fresh."""
  rows = conn.execute(
    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
  ).fetchall()
  return {row[0] for row in rows} - LITESTREAM_TABLES


def _verify(conn: sqlite3.Connection, path: Path) -> None:
  version = conn.execute("PRAGMA user_version").fetchone()[0]
  if version != SCHEMA_VERSION:
    raise AutonomousRunStoreSchemaError(
      f"autonomous run store {path} has schema version {version}, expected {SCHEMA_VERSION}"
    )
  missing = _TABLES - _user_tables(conn)
  if missing:
    raise AutonomousRunStoreSchemaError(
      f"autonomous run store {path} is missing tables: {sorted(missing)}"
    )
  mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
  if str(mode).lower() != "wal":
    raise AutonomousRunStoreSchemaError(
      f"autonomous run store {path} is not in WAL mode (journal_mode={mode})"
    )


def _create_private_file(path: Path) -> None:
  """Create the database file 0600 before SQLite opens it; its WAL sidecars take its mode."""

  path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
  flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
  try:
    fd = os.open(path, flags, 0o600)
  except FileExistsError:
    return
  os.close(fd)


def _stored_run(row: sqlite3.Row | tuple[Any, ...]) -> StoredRun:
  task_seq, task_id, control_run_id, state, payload, writer_epoch, took_over, updated_at = row
  try:
    decoded = json.loads(payload)
  except (TypeError, ValueError) as exc:
    raise AutonomousRunStoreSchemaError(f"autonomous run row {task_id} payload is not JSON") from exc
  if not isinstance(decoded, dict):
    raise AutonomousRunStoreSchemaError(f"autonomous run row {task_id} payload is not an object")
  return StoredRun(
    task_seq=int(task_seq),
    task_id=str(task_id),
    control_run_id=str(control_run_id),
    state=str(state),
    payload=decoded,
    writer_epoch=writer_epoch,
    took_over=took_over,
    updated_at=float(updated_at),
  )


_ROW_COLUMNS = (
  "task_seq, task_id, control_run_id, state, payload, writer_epoch, took_over, updated_at"
)


def _connect_rw(path: Path) -> sqlite3.Connection:
  """A read-write connection to the store at ``path`` (created when absent): the owner's, or a private copy's."""
  mode = "rw" if path.exists() else "rwc"
  try:
    conn = sqlite3.connect(
      f"{path.resolve(strict=False).as_uri()}?mode={mode}",
      uri=True, timeout=_BUSY_TIMEOUT_MS / 1000, isolation_level=None,
    )
  except sqlite3.OperationalError as exc:
    raise AutonomousRunStoreUnavailableError(f"autonomous run store is unavailable: {path}") from exc
  try:
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA synchronous = FULL")
  except BaseException:
    conn.close()
    raise
  return conn


def _rows_of_private_copy(copy: Path, source: Path) -> list[StoredRun]:
  """The live rows of a private copy of ``source``'s store, verified as this store with its import committed."""
  try:
    conn = _connect_rw(copy)
    try:
      _verify(conn, source)
      if conn.execute("SELECT 1 FROM store_meta WHERE key = ?", (_IMPORT_MARKER,)).fetchone() is None:
        raise AutonomousRunStoreImportPendingError(
          f"autonomous run store {source} has not committed its import of manifest files"
        )
      found = conn.execute(
        f"SELECT {_ROW_COLUMNS} FROM autonomous_runs WHERE quarantined_at IS NULL ORDER BY task_seq"
      ).fetchall()
    finally:
      conn.close()
  except sqlite3.DatabaseError as exc:
    raise AutonomousRunStoreSchemaError(f"autonomous run store is not readable as one: {source}") from exc
  return [_stored_run(row) for row in found]


class AutonomousRunStore:
  """The run owner's database at ``path``, created and verified on open; the registry's own connection.

  Every method opens its own read-write connection. Readers in another process
  use ``read_stored_runs``, never this class.
  """

  def __init__(self, path: Path | str) -> None:
    self._path = Path(path)
    self._initialize()

  @property
  def path(self) -> Path:
    return self._path

  def _connect(self) -> sqlite3.Connection:
    return _connect_rw(self._path)

  def _initialize(self) -> None:
    _create_private_file(self._path)
    conn = self._connect()
    try:
      if conn.execute("PRAGMA user_version").fetchone()[0] == 0 and not _user_tables(conn):
        conn.execute("PRAGMA journal_mode = WAL")
      conn.execute("BEGIN IMMEDIATE")
      try:
        # A concurrent opener may have created the schema first.
        if conn.execute("PRAGMA user_version").fetchone()[0] == 0 and not _user_tables(conn):
          for statement in _DDL:
            conn.execute(statement)
          conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        _verify(conn, self._path)
        conn.execute(_INPUT_REQUESTS_DDL)
        if not any(row[1] == "withdrawn_at" for row in conn.execute("PRAGMA table_info(autonomous_input_requests)")):
          conn.execute("ALTER TABLE autonomous_input_requests ADD COLUMN withdrawn_at REAL")
        conn.execute(_CALLS_DDL)
        conn.execute(_LOADS_DDL)
        if not any(row[1] == "party" for row in conn.execute("PRAGMA table_info(autonomous_loads)")):
          conn.execute(
            "ALTER TABLE autonomous_loads ADD COLUMN "
            "party TEXT CHECK (party IS NULL OR length(party) BETWEEN 1 AND 256)"
          )
        conn.execute(_LAUNCHES_DDL)
        for index_stmt in _LAUNCHES_INDEXES_DDL:
          conn.execute(index_stmt)
        now = time.time()
        _apply_payload_migrations(conn, now)
        _backfill_legacy_launches(conn, now)
        conn.execute("COMMIT")
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
    finally:
      conn.close()

  def _write(self, statement: str, parameters: tuple[Any, ...]) -> int:
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      try:
        cursor = conn.execute(statement, parameters)
        conn.execute("COMMIT")
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
      return cursor.rowcount
    finally:
      conn.close()

  def insert(
    self,
    payload: Mapping[str, Any],
    *,
    writer_epoch: int | None = None,
    took_over: str | None = None,
  ) -> bool:
    """Insert a new run's first row; False when its task id or control run id already has one.

    ``writer_epoch`` and ``took_over`` are written here and nowhere else: both or neither.

    ``_row_key`` has established every other constraint of the table, so an
    ``IntegrityError`` here is a key conflict and nothing else.
    """

    key = _row_key(payload)
    now = time.time()
    try:
      self._write(
        "INSERT INTO autonomous_runs "
        "(task_seq, task_id, control_run_id, state, payload, writer_epoch, took_over, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
          key.task_seq, key.task_id, key.control_run_id, key.state, key.encoded,
          writer_epoch, took_over, now, now,
        ),
      )
    except sqlite3.IntegrityError:
      return False
    return True

  def update(self, payload: Mapping[str, Any]) -> bool:
    """Rewrite a live row's manifest and state; False when no live row has this task and run id."""

    key = _row_key(payload)
    return self._write(
      "UPDATE autonomous_runs SET state = ?, payload = ?, updated_at = ? "
      "WHERE task_id = ? AND control_run_id = ? AND quarantined_at IS NULL",
      (key.state, key.encoded, time.time(), key.task_id, key.control_run_id),
    ) == 1

  def delete(self, task_id: str) -> None:
    """Delete a run's row; deleting an absent row is not an error."""

    self._write("DELETE FROM autonomous_runs WHERE task_id = ?", (task_id,))

  def quarantine(self, task_id: str) -> bool:
    """Take a run's row out of every read, keeping it as evidence; False when there is none."""

    return self._write(
      "UPDATE autonomous_runs SET quarantined_at = ? WHERE task_id = ? AND quarantined_at IS NULL",
      (time.time(), task_id),
    ) == 1

  def _read_all(self, query: str, parameters: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    conn = self._connect()
    try:
      return conn.execute(query, parameters).fetchall()
    finally:
      conn.close()

  def rows(self) -> list[StoredRun]:
    """Every live row, in task-sequence order."""

    return [
      _stored_run(row)
      for row in self._read_all(
        f"SELECT {_ROW_COLUMNS} FROM autonomous_runs WHERE quarantined_at IS NULL ORDER BY task_seq"
      )
    ]

  def row(self, task_id: str) -> StoredRun | None:
    found = self._read_all(
      f"SELECT {_ROW_COLUMNS} FROM autonomous_runs WHERE task_id = ? AND quarantined_at IS NULL",
      (task_id,),
    )
    return _stored_run(found[0]) if found else None

  def run_by_control_run_id(
    self, control_run_id: str, *, include_quarantined: bool = False,
  ) -> StoredRun | None:
    quarantine_filter = "" if include_quarantined else " AND quarantined_at IS NULL"
    found = self._read_all(
      f"SELECT {_ROW_COLUMNS} FROM autonomous_runs WHERE control_run_id = ?{quarantine_filter}",
      (control_run_id,),
    )
    return _stored_run(found[0]) if found else None

  def holds_control_run_id(self, control_run_id: str) -> bool:
    """Whether any row, quarantined rows included, carries this control run id."""

    return bool(
      self._read_all("SELECT 1 FROM autonomous_runs WHERE control_run_id = ?", (control_run_id,))
    )

  def max_seq(self) -> int | None:
    """The largest task sequence any run or launch row holds, quarantined and aborted rows included."""

    run_value = self._read_all("SELECT max(task_seq) FROM autonomous_runs")[0][0]
    launch_value = self._read_all(
      "SELECT max(CAST(substr(task_id, 4) AS INTEGER)) FROM autonomous_launches "
      "WHERE task_id GLOB 'bg_[0-9]*'"
    )[0][0]
    candidates = [int(v) for v in (run_value, launch_value) if v is not None]
    return max(candidates) if candidates else None

  @staticmethod
  def _select_launch_result(rows: list[tuple[Any, ...]]) -> LaunchLookupResult:
    if not rows:
      return NoLaunch()
    launches = [_stored_launch(row) for row in rows]
    for item in launches:
      if item.phase not in ("aborted", "legacy"):
        return item
    legacy = tuple(item for item in launches if item.phase == "legacy")
    if legacy:
      return LegacyLaunches(launches=legacy)
    # All rows are aborted; return the most recent aborted attempt.
    return launches[0]

  def launch_by_id(self, launch_id: int) -> StoredLaunch | None:
    found = self._read_all(
      f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
      (launch_id,),
    )
    return _stored_launch(found[0]) if found else None

  def launch_of(self, owner_user_id: str | None, control_run_id: str) -> LaunchLookupResult:
    """Read the launch lifecycle state for ``control_run_id``, scoped to ``owner_user_id``."""
    if owner_user_id is None:
      rows = self._read_all(
        f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches "
        "WHERE control_run_id = ? ORDER BY launch_id DESC",
        (control_run_id,),
      )
    else:
      rows = self._read_all(
        f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches "
        "WHERE control_run_id = ? AND owner_user_id = ? "
        "ORDER BY launch_id DESC",
        (control_run_id, owner_user_id),
      )
    return self._select_launch_result(rows)

  def launch_for(self, owner_user_id: str, cause: LaunchCause) -> LaunchLookupResult:
    """Read the launch lifecycle state for ``(owner_user_id, cause)``."""
    if cause.key is None:
      return NoLaunch()
    rows = self._read_all(
      f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches "
      "WHERE owner_user_id = ? AND cause_kind = ? AND cause_key = ? "
      "ORDER BY launch_id DESC",
      (owner_user_id, cause.kind, cause.key),
    )
    return self._select_launch_result(rows)

  def non_final_launches(self) -> list[StoredLaunch]:
    """Every ``reserved`` or ``handing`` launch row, oldest first."""
    return [
      _stored_launch(row)
      for row in self._read_all(
        f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches "
        "WHERE phase IN ('reserved', 'handing') ORDER BY launch_id"
      )
    ]

  def uncleaned_aborted_launches(self) -> list[StoredLaunch]:
    """Every ``aborted`` launch whose file cleanup has not yet been recorded."""
    return [
      _stored_launch(row)
      for row in self._read_all(
        f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches "
        "WHERE phase = 'aborted' AND cleaned_at IS NULL ORDER BY launch_id"
      )
    ]

  def reserve_launch(
    self,
    owner_user_id: str,
    payload: Mapping[str, Any],
    cause: LaunchCause,
    *,
    writer_epoch: int | None = None,
    took_over: str | None = None,
    reserved_at: float | None = None,
  ) -> Reserved | AlreadyLaunched:
    """Atomically insert the ``reserved`` launch row and the ``starting`` run row."""
    if not isinstance(owner_user_id, str) or not owner_user_id.strip():
      raise ValueError("owner_user_id must be a non-empty string")
    if cause.kind == "unrecorded":
      raise ValueError("unrecorded cause is for backfill only")
    target_phase = next_launch_phase(None, "reserve")
    key = _row_key(payload)
    now = time.time() if reserved_at is None else float(reserved_at)
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      try:
        existing_run = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches "
          "WHERE control_run_id = ? AND phase NOT IN ('aborted', 'legacy') "
          "ORDER BY launch_id DESC LIMIT 1",
          (key.control_run_id,),
        ).fetchone()
        if existing_run is not None:
          conn.execute("ROLLBACK")
          return AlreadyLaunched(launch=_stored_launch(existing_run), conflict="run_id")
        if cause.key is not None:
          existing_cause = conn.execute(
            f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches "
            "WHERE owner_user_id = ? AND cause_kind = ? AND cause_key = ? "
            "AND phase NOT IN ('aborted', 'legacy') "
            "ORDER BY launch_id DESC LIMIT 1",
            (owner_user_id, cause.kind, cause.key),
          ).fetchone()
          if existing_cause is not None:
            conn.execute("ROLLBACK")
            return AlreadyLaunched(launch=_stored_launch(existing_cause), conflict="cause")
        existing_run_row = conn.execute(
          "SELECT task_id, created_at, updated_at FROM autonomous_runs WHERE control_run_id = ?",
          (key.control_run_id,),
        ).fetchone()
        if existing_run_row is not None:
          existing_any = conn.execute(
            f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches "
            "WHERE control_run_id = ? ORDER BY launch_id DESC LIMIT 1",
            (key.control_run_id,),
          ).fetchone()
          conn.execute("ROLLBACK")
          if existing_any is not None:
            return AlreadyLaunched(launch=_stored_launch(existing_any), conflict="run_id")
          legacy_stub = StoredLaunch(
            launch_id=0,
            owner_user_id=owner_user_id,
            control_run_id=key.control_run_id,
            task_id=str(existing_run_row[0]),
            cause_kind="unrecorded",
            cause_key=None,
            phase="legacy",
            abort_reason=None,
            cleaned_at=None,
            reserved_at=float(existing_run_row[1]),
            settled_at=float(existing_run_row[2]),
          )
          return AlreadyLaunched(launch=legacy_stub, conflict="run_id")
        cursor = conn.execute(
          "INSERT INTO autonomous_launches "
          "(owner_user_id, control_run_id, task_id, cause_kind, cause_key, phase, abort_reason, cleaned_at, reserved_at, settled_at) "
          "VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, NULL)",
          (owner_user_id, key.control_run_id, key.task_id, cause.kind, cause.key, target_phase, now),
        )
        launch_id = int(cursor.lastrowid or 0)
        conn.execute(
          "INSERT INTO autonomous_runs "
          "(task_seq, task_id, control_run_id, state, payload, writer_epoch, took_over, created_at, updated_at) "
          "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
          (
            key.task_seq, key.task_id, key.control_run_id, key.state, key.encoded,
            writer_epoch, took_over, now, now,
          ),
        )
        row = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
          (launch_id,),
        ).fetchone()
        conn.execute("COMMIT")
        assert row is not None
        return Reserved(launch_id=launch_id, launch=_stored_launch(row))
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
    finally:
      conn.close()

  def begin_handoff(self, launch_id: int) -> Applied | Lost:
    """Transition a launch from ``reserved`` to ``handing`` before writing credentials."""
    target_phase = next_launch_phase("reserved", "begin_handoff")
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      try:
        changed = conn.execute(
          "UPDATE autonomous_launches SET phase = ? WHERE launch_id = ? AND phase = 'reserved'",
          (target_phase, launch_id),
        ).rowcount
        row = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
          (launch_id,),
        ).fetchone()
        if changed == 1 and row is not None:
          conn.execute("COMMIT")
          return Applied(launch=_stored_launch(row))
        conn.execute("ROLLBACK")
        return Lost(current=None if row is None else _stored_launch(row))
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
    finally:
      conn.close()

  def finish_handoff(
    self,
    launch_id: int,
    running_payload: Mapping[str, Any],
    *,
    settled_at: float | None = None,
  ) -> Applied | Lost:
    """Atomically set launch ``delivered`` (from ``handing``) and run row ``running`` (from ``starting``)."""
    target_phase = next_launch_phase("handing", "finish_handoff")
    key = _row_key(running_payload)
    now = time.time() if settled_at is None else float(settled_at)
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      try:
        launch_changed = conn.execute(
          "UPDATE autonomous_launches SET phase = ?, settled_at = ? "
          "WHERE launch_id = ? AND phase = 'handing' AND task_id = ? AND control_run_id = ?",
          (target_phase, now, launch_id, key.task_id, key.control_run_id),
        ).rowcount
        if launch_changed != 1:
          row = conn.execute(
            f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
            (launch_id,),
          ).fetchone()
          conn.execute("ROLLBACK")
          return Lost(current=None if row is None else _stored_launch(row))
        run_changed = conn.execute(
          "UPDATE autonomous_runs SET state = ?, payload = ?, updated_at = ? "
          "WHERE task_id = ? AND control_run_id = ? AND state = 'starting' AND quarantined_at IS NULL",
          (key.state, key.encoded, now, key.task_id, key.control_run_id),
        ).rowcount
        if run_changed != 1:
          conn.execute("ROLLBACK")
          row = conn.execute(
            f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
            (launch_id,),
          ).fetchone()
          return Lost(current=None if row is None else _stored_launch(row))
        row = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
          (launch_id,),
        ).fetchone()
        conn.execute("COMMIT")
        assert row is not None
        return Applied(launch=_stored_launch(row))
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
    finally:
      conn.close()

  def fail_handoff(self, launch_id: int, *, settled_at: float | None = None) -> Applied | Lost:
    """Transition a launch from ``handing`` to ``unknown``, leaving its ``starting`` run row intact."""
    target_phase = next_launch_phase("handing", "fail_handoff")
    now = time.time() if settled_at is None else float(settled_at)
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      try:
        changed = conn.execute(
          "UPDATE autonomous_launches SET phase = ?, settled_at = ? "
          "WHERE launch_id = ? AND phase = 'handing'",
          (target_phase, now, launch_id),
        ).rowcount
        row = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
          (launch_id,),
        ).fetchone()
        if changed == 1 and row is not None:
          conn.execute("COMMIT")
          return Applied(launch=_stored_launch(row))
        conn.execute("ROLLBACK")
        return Lost(current=None if row is None else _stored_launch(row))
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
    finally:
      conn.close()

  def abort_launch(
    self,
    launch_id: int,
    *,
    reason: str,
    settled_at: float | None = None,
  ) -> Applied | Lost:
    """Atomically transition ``reserved`` -> ``aborted`` and delete its ``starting`` run row."""
    normalized_reason = str(reason or "").strip()
    if not normalized_reason:
      raise ValueError("abort_launch requires a non-empty reason")
    target_phase = next_launch_phase("reserved", "abort")
    now = time.time() if settled_at is None else float(settled_at)
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      try:
        current_row = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
          (launch_id,),
        ).fetchone()
        if current_row is None:
          conn.execute("ROLLBACK")
          return Lost(current=None)
        current = _stored_launch(current_row)
        if current.phase != "reserved":
          conn.execute("ROLLBACK")
          return Lost(current=current)
        changed = conn.execute(
          "UPDATE autonomous_launches SET phase = ?, abort_reason = ?, settled_at = ? "
          "WHERE launch_id = ? AND phase = 'reserved'",
          (target_phase, normalized_reason, now, launch_id),
        ).rowcount
        if changed != 1:
          conn.execute("ROLLBACK")
          return Lost(current=current)
        conn.execute(
          "DELETE FROM autonomous_runs WHERE task_id = ? AND control_run_id = ? AND state = 'starting'",
          (current.task_id, current.control_run_id),
        )
        updated_row = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
          (launch_id,),
        ).fetchone()
        conn.execute("COMMIT")
        assert updated_row is not None
        return Applied(launch=_stored_launch(updated_row))
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
    finally:
      conn.close()

  def close_launch_on_restart(
    self,
    launch_id: int,
    *,
    event: Literal["restart_lease_released", "restart_lease_unprovable"],
    reason: str = "launcher_gone",
    settled_at: float | None = None,
  ) -> Applied | Lost:
    """Close a non-final launch on restart using the pure transition table."""
    now = time.time() if settled_at is None else float(settled_at)
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      try:
        current_row = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
          (launch_id,),
        ).fetchone()
        if current_row is None:
          conn.execute("ROLLBACK")
          return Lost(current=None)
        current = _stored_launch(current_row)
        if current.phase not in ("reserved", "handing"):
          conn.execute("ROLLBACK")
          return Lost(current=current)
        target_phase = next_launch_phase(current.phase, event)
        if target_phase == "aborted":
          normalized_reason = str(reason or "").strip() or "launcher_gone"
          conn.execute(
            "UPDATE autonomous_launches SET phase = 'aborted', abort_reason = ?, settled_at = ? "
            "WHERE launch_id = ? AND phase = ?",
            (normalized_reason, now, launch_id, current.phase),
          )
          conn.execute(
            "DELETE FROM autonomous_runs WHERE task_id = ? AND control_run_id = ? AND state = 'starting'",
            (current.task_id, current.control_run_id),
          )
        else:
          conn.execute(
            "UPDATE autonomous_launches SET phase = 'unknown', settled_at = ? "
            "WHERE launch_id = ? AND phase = ?",
            (now, launch_id, current.phase),
          )
        updated_row = conn.execute(
          f"SELECT {_LAUNCH_COLUMNS} FROM autonomous_launches WHERE launch_id = ?",
          (launch_id,),
        ).fetchone()
        conn.execute("COMMIT")
        assert updated_row is not None
        return Applied(launch=_stored_launch(updated_row))
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
    finally:
      conn.close()

  def mark_launch_cleaned(self, launch_id: int, *, cleaned_at: float | None = None) -> bool:
    """Record that an ``aborted`` launch's files have been removed."""
    now = time.time() if cleaned_at is None else float(cleaned_at)
    return self._write(
      "UPDATE autonomous_launches SET cleaned_at = ? "
      "WHERE launch_id = ? AND phase = 'aborted' AND cleaned_at IS NULL",
      (now, launch_id),
    ) == 1

  def record_input_request(self, *, control_run_id: str, call_seq: int,
                           decision_id: str, request_json: str, requested_at: float) -> str | None:
    _require_call_seq(call_seq)
    try:
      changed = self._write(
        "INSERT INTO autonomous_input_requests "
        "(decision_id, control_run_id, call_seq, request_json, requested_at) "
        "SELECT ?, ?, ?, ?, ? WHERE EXISTS "
        "(SELECT 1 FROM autonomous_runs r JOIN autonomous_calls c USING (control_run_id) "
        "WHERE r.control_run_id=? AND r.quarantined_at IS NULL AND c.call_seq=? "
        "AND c.tool_name='request_input' AND c.outcome IS NULL AND c.approval_id IS NULL)",
        (decision_id, control_run_id, call_seq, request_json, requested_at, control_run_id, call_seq),
      )
      return None if changed == 1 else "input_request_not_this_call"
    except sqlite3.IntegrityError:
      return "input_request_conflict"

  def input_requests(self, control_run_id: str) -> list[dict[str, Any]]:
    columns = ("decision_id", "control_run_id", "call_seq", "request_json", "requested_at",
               "answer_digest", "delivered_at", "acknowledged_at", "acknowledged_by", "tool_call_id", "outcome", "withdrawn_at")
    return [dict(zip(columns, row)) for row in self._read_all(
      "SELECT i.decision_id, i.control_run_id, i.call_seq, i.request_json, i.requested_at, "
      "i.answer_digest, i.delivered_at, i.acknowledged_at, i.acknowledged_by, c.tool_call_id, c.outcome, i.withdrawn_at "
      "FROM autonomous_input_requests i JOIN autonomous_calls c USING(control_run_id, call_seq) "
      "WHERE i.control_run_id=? ORDER BY i.call_seq", (control_run_id,),
    )]

  def input_requests_for_chain(
    self, control_run_id: str, resumed_from_of: Callable[[str], str | None],
  ) -> list[dict[str, Any]]:
    """Resolve the caller's complete chain, then read its questions on one connection."""
    from contextlib import closing

    try:
      with closing(self._connect()) as conn:
        if conn.execute(
          "SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomous_input_requests'",
        ).fetchone() is None:
          return []
        chain: list[str] = []
        seen: set[str] = set()
        current: str | None = control_run_id
        while current is not None:
          if current in seen:
            raise InputRequestReadRefused(current)
          seen.add(current)
          chain.append(current)
          try:
            current = resumed_from_of(current)
          except Exception as exc:
            raise InputRequestReadRefused(current) from exc
        conn.row_factory = sqlite3.Row
        placeholders = ",".join("?" for _ in chain)
        rows = [dict(row) for row in conn.execute(
          "SELECT i.*, c.tool_call_id, c.outcome FROM autonomous_input_requests i "
          "JOIN autonomous_calls c USING(control_run_id, call_seq) "
          f"WHERE i.control_run_id IN ({placeholders})", tuple(chain),
        )]
    except InputRequestReadRefused:
      raise
    except Exception as exc:
      raise InputRequestReadRefused(control_run_id) from exc
    order = {run_id: index for index, run_id in enumerate(reversed(chain))}
    return sorted(rows, key=lambda row: (order[row["control_run_id"]], row["call_seq"]))

  def withdraw_input_requests(self, control_run_id: str, at: float) -> list[str]:
    """The first acknowledgement or withdrawal wins under the store write lock."""
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      rows = conn.execute(
        "UPDATE autonomous_input_requests SET withdrawn_at=? "
        "WHERE control_run_id=? AND acknowledged_at IS NULL AND withdrawn_at IS NULL "
        "RETURNING decision_id", (at, control_run_id),
      ).fetchall()
      decisions = [row[0] for row in rows]
      conn.execute("COMMIT")
      return decisions
    finally:
      if conn.in_transaction:
        conn.execute("ROLLBACK")
      conn.close()

  def clear_undelivered_continuation_answer(self, decision_id: str) -> None:
    self._write(
      "UPDATE autonomous_input_requests SET answer_digest=NULL, delivered_at=NULL "
      "WHERE decision_id=? AND acknowledged_at IS NULL", (decision_id,),
    )

  def deliver_input_answer(self, decision_id: str, answer_digest: str, at: float) -> bool:
    return self._write(
      "UPDATE autonomous_input_requests SET answer_digest=?, delivered_at=COALESCE(delivered_at, ?) "
      "WHERE decision_id=? AND withdrawn_at IS NULL AND (answer_digest IS NULL OR answer_digest=?)",
      (answer_digest, at, decision_id, answer_digest),
    ) == 1

  def acknowledge_input_request(self, control_run_id: str, call_seq: int, decision_id: str,
                                answer_digest: str, at: float) -> str | None:
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      row = conn.execute(
        "SELECT answer_digest, delivered_at, acknowledged_at, withdrawn_at FROM autonomous_input_requests "
        "WHERE decision_id=? AND control_run_id=? AND call_seq=?",
        (decision_id, control_run_id, call_seq),
      ).fetchone()
      if row is None:
        return "input_request_not_this_call"
      digest, delivered, acknowledged, withdrawn = row
      if withdrawn is not None:
        return "input_request_withdrawn"
      if delivered is None:
        return "input_answer_not_delivered"
      if digest != answer_digest:
        return "input_answer_digest_mismatch"
      if acknowledged is not None:
        return None
      request_count = conn.execute(
        "UPDATE autonomous_input_requests SET acknowledged_at=?, acknowledged_by=? "
        "WHERE decision_id=? AND answer_digest=? AND acknowledged_at IS NULL AND withdrawn_at IS NULL",
        (at, control_run_id, decision_id, answer_digest),
      ).rowcount
      call_count = conn.execute(
        "UPDATE autonomous_calls SET outcome='completed', outcome_at=? "
        "WHERE control_run_id=? AND call_seq=? AND outcome IS NULL",
        (at, control_run_id, call_seq),
      ).rowcount
      if request_count != 1 or call_count != 1:
        return "input_request_not_this_call"
      conn.execute("COMMIT")
      return None
    finally:
      if conn.in_transaction:
        conn.execute("ROLLBACK")
      conn.close()

  def acknowledge_input_continuation(
    self, control_run_id: str, decision_id: str, answer_digest: str,
    chain: tuple[str, ...], at: float,
  ) -> str | None:
    """A successor acknowledges its predecessor's answer, not its call row."""
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      row = conn.execute(
        "SELECT control_run_id, answer_digest, delivered_at, withdrawn_at FROM autonomous_input_requests "
        "WHERE decision_id=?", (decision_id,),
      ).fetchone()
      if row is None or row[0] not in chain:
        return "input_continuation_mismatch"
      if row[3] is not None:
        return "input_request_withdrawn"
      if row[2] is None:
        return "input_answer_not_delivered"
      if row[1] != answer_digest:
        return "input_answer_digest_mismatch"
      conn.execute(
        "UPDATE autonomous_input_requests SET acknowledged_at=COALESCE(acknowledged_at, ?), "
        "acknowledged_by=COALESCE(acknowledged_by, ?) WHERE decision_id=? AND answer_digest=? AND withdrawn_at IS NULL",
        (at, control_run_id, decision_id, answer_digest),
      )
      conn.execute("COMMIT")
      return None
    finally:
      if conn.in_transaction:
        conn.execute("ROLLBACK")
      conn.close()

  def record_call_intent(
    self,
    *,
    control_run_id: str,
    call_seq: int,
    tool_call_id: str,
    tool_name: str,
    tool_risk: str,
    intent_at: float,
  ) -> bool:
    """Insert a call's open row; False when the run has no live row or the key already has a row.

    The arguments are checked here against the table's CHECKs, so an
    ``IntegrityError`` is a primary-key conflict and nothing else.
    """

    _require_call_seq(call_seq)
    if tool_risk not in _CALL_RISKS:
      raise ValueError(f"unknown tool risk: {tool_risk!r}")
    if not control_run_id or not tool_call_id or not tool_name:
      raise ValueError("a call row names its run, call and tool")
    try:
      return self._write(
        "INSERT INTO autonomous_calls "
        "(control_run_id, call_seq, tool_call_id, tool_name, tool_risk, intent_at) "
        "SELECT ?, ?, ?, ?, ?, ? WHERE EXISTS "
        "(SELECT 1 FROM autonomous_runs WHERE control_run_id = ? AND quarantined_at IS NULL)",
        (control_run_id, call_seq, tool_call_id, tool_name, tool_risk, intent_at, control_run_id),
      ) == 1
    except sqlite3.IntegrityError:
      return False

  def record_call_outcome(
    self,
    *,
    control_run_id: str,
    call_seq: int,
    outcome: str,
    outcome_at: float,
  ) -> bool:
    """Close an unresolved call's row; False when no unresolved row has this key.

    A row that already has an outcome keeps it.
    """

    _require_call_seq(call_seq)
    if outcome not in _CALL_OUTCOMES:
      raise ValueError(f"unknown call outcome: {outcome!r}")
    return self._write(
      "UPDATE autonomous_calls SET outcome = ?, outcome_at = ? "
      "WHERE control_run_id = ? AND call_seq = ? AND outcome IS NULL",
      (outcome, outcome_at, control_run_id, call_seq),
    ) == 1

  def record_call_parked(
    self,
    *,
    control_run_id: str,
    call_seq: int,
    approval_id: str,
  ) -> bool:
    """Name the approval a parked call waits on; False when no unresolved row of the run is unnamed at this key.

    The approval id is the approval row's own identity: it, never a provider's
    tool call id, matches a call row to its approval row.
    """

    _require_call_seq(call_seq)
    if not approval_id:
      raise ValueError("a parked call names its approval")
    return self._write(
      "UPDATE autonomous_calls SET approval_id = ? "
      "WHERE control_run_id = ? AND call_seq = ? AND outcome IS NULL AND approval_id IS NULL",
      (approval_id, control_run_id, call_seq),
    ) == 1

  def unresolved_calls(self, control_run_id: str) -> list[StoredCall]:
    """One run's calls with no outcome, in the order the child assigned them."""

    return [
      StoredCall(
        call_seq=int(call_seq),
        tool_call_id=str(tool_call_id),
        tool_name=str(tool_name),
        tool_risk=str(tool_risk),
        intent_at=float(intent_at),
        approval_id=None if approval_id is None else str(approval_id),
      )
      for call_seq, tool_call_id, tool_name, tool_risk, intent_at, approval_id in self._read_all(
        "SELECT call_seq, tool_call_id, tool_name, tool_risk, intent_at, approval_id FROM autonomous_calls "
        "WHERE control_run_id = ? AND outcome IS NULL ORDER BY call_seq",
        (control_run_id,),
      )
    ]

  def record_load(
    self,
    *,
    control_run_id: str,
    load_seq: int,
    party: str,
    record_json: str,
    recorded_at: float,
  ) -> bool:
    """Insert a load's row; False when the run has no live row or the key already has a row.

    A key clash is a refusal, never an overwrite. The arguments are checked here
    against the table's CHECKs, so an ``IntegrityError`` is a primary-key
    conflict and nothing else.
    """

    require_load_party(party)
    if type(load_seq) is not int or load_seq <= 0:
      raise ValueError(f"load_seq must be a positive integer: {load_seq!r}")
    if type(control_run_id) is not str or not control_run_id or type(record_json) is not str or not record_json:
      raise ValueError("a load row names its run and holds its record")
    if type(recorded_at) is not float or not math.isfinite(recorded_at):
      raise ValueError(f"recorded_at must be a finite float: {recorded_at!r}")
    try:
      return self._write(
        "INSERT INTO autonomous_loads (control_run_id, load_seq, party, record, recorded_at) "
        "SELECT ?, ?, ?, ?, ? WHERE EXISTS "
        "(SELECT 1 FROM autonomous_runs WHERE control_run_id = ? AND quarantined_at IS NULL)",
        (control_run_id, load_seq, party, record_json, recorded_at, control_run_id),
      ) == 1
    except sqlite3.IntegrityError:
      return False

  def loads(self, control_run_id: str) -> list[StoredLoad]:
    """One run's load rows, in load_seq order."""

    return [
      StoredLoad(load_seq=int(load_seq), party=party, record_json=str(record), recorded_at=float(recorded_at))
      for load_seq, party, record, recorded_at in self._read_all(
        "SELECT load_seq, party, record, recorded_at FROM autonomous_loads "
        "WHERE control_run_id = ? ORDER BY load_seq",
        (control_run_id,),
      )
    ]

  def import_manifest_files(self, directory: Path, *, manifest_version: int) -> ManifestFileImport:
    """Import ``directory``'s ``bg_N.task.json`` files and rename each imported one.

    An imported file becomes ``bg_N.task.json.imported``. Only the live
    registry calls this, at its construction, for its own log dir.

    Runs only while the store has no import marker. The marker means "the rows are
    every run", so it commits, together with the rows, only when every manifest
    file has been decided from bytes that were read. A file is decided when it
    became a row, when a row already holds the same run (a crash between an
    earlier commit and the rename), or when it was read and is not a run record: a
    JSON object of ``manifest_version`` whose ``task_id`` names its file and which
    carries a control run id and a state (the rest of its validation is
    rehydrate's, as for every row); such a file is left untouched and named in
    ``refused``. A file that cannot be read, or whose task or control run id is
    held by a different run, is left untouched and named in ``undecided``: the
    importable rows still commit, the marker does not, and the next call runs the
    import again. Payload migrations run over the imported rows in the same
    transaction: a manifest file an older revision wrote may carry a shape the
    current reader refuses.
    """

    imported: list[Path] = []
    refused: list[Path] = []
    undecided: list[Path] = []
    conn = self._connect()
    try:
      conn.execute("BEGIN IMMEDIATE")
      try:
        marker = conn.execute(
          "SELECT value FROM store_meta WHERE key = ?", (_IMPORT_MARKER,)
        ).fetchone()
        if marker is not None:
          conn.execute("COMMIT")
          return ManifestFileImport(imported=(), refused=(), undecided=(), marker_committed=True)
        candidates = sorted(
          (
            (int(match.group(1)), path)
            for path in (directory.iterdir() if directory.is_dir() else ())
            if path.is_file() and (match := _MANIFEST_FILE_RE.fullmatch(path.name)) is not None
          ),
          key=lambda item: item[0],
        )
        now = time.time()
        for _seq, path in candidates:
          try:
            raw = path.read_bytes()
          except OSError:
            undecided.append(path)
            continue
          try:
            key = _manifest_file_key(raw, path.name, manifest_version)
          except ValueError:
            refused.append(path)
            continue
          cursor = conn.execute(
            "INSERT INTO autonomous_runs "
            "(task_seq, task_id, control_run_id, state, payload, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (key.task_seq, key.task_id, key.control_run_id, key.state, key.encoded, now, now),
          )
          same_run = cursor.rowcount == 1 or conn.execute(
            "SELECT 1 FROM autonomous_runs WHERE task_id = ? AND control_run_id = ?",
            (key.task_id, key.control_run_id),
          ).fetchone() is not None
          (imported if same_run else undecided).append(path)
        _apply_payload_migrations(conn, now)
        _backfill_legacy_launches(conn, now)
        marker_committed = not undecided
        if marker_committed:
          conn.execute(
            "INSERT INTO store_meta (key, value) VALUES (?, ?)", (_IMPORT_MARKER, repr(now))
          )
        conn.execute("COMMIT")
      except BaseException:
        if conn.in_transaction:
          conn.execute("ROLLBACK")
        raise
    finally:
      conn.close()
    for path in imported:
      os.replace(path, path.with_name(f"{path.name}{MANIFEST_FILE_IMPORTED_SUFFIX}"))
    if imported:
      directory_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0))
      try:
        os.fsync(directory_fd)
      finally:
        os.close(directory_fd)
    for path in refused:
      _LOGGER.warning("Autonomous manifest file not imported into the run store: %s", path)
    return ManifestFileImport(
      imported=tuple(path.name for path in imported),
      refused=tuple(path.name for path in refused),
      undecided=tuple(path.name for path in undecided),
      marker_committed=marker_committed,
    )


def _require_store_file(path: Path) -> None:
  """Return when ``path`` is a regular file; else raise the reader's refusal.

  ``Path.is_file`` raises a bare ``PermissionError`` for a path inside a
  directory the process cannot enter, so the path is examined with ``stat``.
  """
  try:
    mode = path.stat().st_mode
  except (FileNotFoundError, NotADirectoryError) as exc:
    raise AutonomousRunStoreAbsentError(f"autonomous run store is absent: {path}") from exc
  except OSError as exc:
    raise AutonomousRunStoreUnavailableError(f"autonomous run store cannot be examined: {path}: {exc}") from exc
  if not stat.S_ISREG(mode):
    raise AutonomousRunStoreUnavailableError(f"autonomous run store is not a regular file: {path}")


def _read_main_file(path: Path) -> bytes:
  """The whole main file's bytes; the one file-read boundary of the copy step."""
  return path.read_bytes()


def _wal_holds_no_frame_and_no_journal(path: Path) -> bool:
  """Whether no rollback journal is beside the store and its ``-wal`` is absent or shorter than its header."""
  if os.path.lexists(path.with_name(f"{path.name}-journal")):
    return False
  try:
    return os.stat(path.with_name(f"{path.name}-wal")).st_size < _WAL_HEADER_BYTES
  except FileNotFoundError:
    return True


def _clean_copy_bytes(path: Path) -> bytes | None:
  """The main file's bytes when three observations see no frame and no journal and two reads match; else ``None``."""
  for attempt in range(_COPY_ATTEMPTS):
    if _wal_holds_no_frame_and_no_journal(path):
      first = _read_main_file(path)
      if _wal_holds_no_frame_and_no_journal(path):
        second = _read_main_file(path)
        if _wal_holds_no_frame_and_no_journal(path) and first == second:
          return first
    if attempt + 1 < _COPY_ATTEMPTS:
      time.sleep(min(0.001 * (attempt + 1), 0.01))
  return None


def read_stored_runs(path: Path) -> StoredRunsRead:
  """Every live row of a store, read from another process; the rows and how they were read.

  Precondition: the caller holds no connection to this store (closing any
  descriptor of a file drops every lock the process holds on it).

  No file at ``path`` raises ``AutonomousRunStoreAbsentError`` (never an empty
  list); a path that cannot be examined or is not a regular file raises
  ``AutonomousRunStoreUnavailableError``.

  A store that holds no WAL frame and no rollback journal is answered from a copy
  of its main file (``read="copy"``): up to three attempts, each observing the
  sidecars, reading the main file, observing, reading it again and observing; the
  attempt is accepted only when all three observations are clear (no ``-journal``;
  ``-wal`` absent or shorter than its 32-byte header) and the two reads are
  byte-identical. The bytes alone go into a private directory of the reader's own
  and nothing in the store's directory is created, opened for writing or changed.
  Otherwise SQLite reads it (``read="in_place"``): the source is opened read-only
  (``mode=ro``, never ``immutable``) and one ``backup()`` runs into a private
  directory; that may create ``-shm`` or an empty ``-wal`` beside the store, and
  raises ``AutonomousRunStoreUnavailableError`` when SQLite cannot open it so. A
  ``-wal`` or a journal is never interpreted or copied. A foreign or
  other-version store, and one whose import has not committed, raise their
  ``AutonomousRunStoreError``.
  """
  _require_store_file(path)
  try:
    clean = _clean_copy_bytes(path)
  except FileNotFoundError as exc:
    raise AutonomousRunStoreAbsentError(f"autonomous run store is absent: {path}") from exc
  except OSError as exc:
    raise AutonomousRunStoreUnavailableError(f"autonomous run store is unreadable: {path}: {exc}") from exc
  with tempfile.TemporaryDirectory(prefix="autonomous-run-store-") as scratch:
    copy = Path(scratch) / path.name
    if clean is not None:
      copy.write_bytes(clean)
      return StoredRunsRead(rows=_rows_of_private_copy(copy, path), read="copy")
    try:
      source = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=_BUSY_TIMEOUT_MS / 1000)
      try:
        target = sqlite3.connect(copy)
        try:
          source.backup(target)
        finally:
          target.close()
      finally:
        source.close()
    except sqlite3.OperationalError as exc:
      raise AutonomousRunStoreUnavailableError(f"autonomous run store is unreadable: {path}: {exc}") from exc
    except sqlite3.DatabaseError as exc:
      raise AutonomousRunStoreSchemaError(f"autonomous run store is not readable as one: {path}") from exc
    return StoredRunsRead(rows=_rows_of_private_copy(copy, path), read="in_place")


@dataclass(frozen=True)
class HostRuns:
  """The runs a store and its unimported manifest files hold that a user can still act on, one owner storage id per run.

  ``active``: the control state the run owner classifies active (starting, queued,
  waiting, running, and the approval wait: they read interrupted once the gateway
  stops). ``resumable``: the control state it classifies resumable (interrupted,
  failed, cancelled, paused). Both sets are ``CONTROL_RUN_STATE_CLASSIFICATION``'s.
  """

  active: tuple[str, ...]
  resumable: tuple[str, ...]


def parse_run_identity(value: object, *, field: str) -> str | None:
  """One stored identity fact, parsed by type: text trimmed, an int as its decimal text.

  ``None`` and text empty after trimming name no one (``None``). Any other type
  (a bool, a float, a list, a dict) raises ``AutonomousRunStoreSchemaError`` naming
  ``field`` and the type, never the value: a value that is not an identity is never
  made into one.
  """
  if value is None:
    return None
  if isinstance(value, str):
    return value.strip() or None
  if isinstance(value, int) and not isinstance(value, bool):
    return str(value)
  raise AutonomousRunStoreSchemaError(
    f"autonomous run field {field} is a {type(value).__name__}, not text or an integer"
  )


class StoredRunOwnerError(AutonomousRunStoreSchemaError):
  """A stored run record whose ``owner_user_id`` is absent or malformed.

  Names the run and the field, never the value. Such a record is owned by nobody:
  no reader, not even the ``user_id`` the record names, may read, resume, continue
  or count it as theirs.
  """

  def __init__(self, run_id: str, defect: str) -> None:
    self.run_id = run_id
    self.field = "owner_user_id"
    self.defect = defect
    super().__init__(f"autonomous run {run_id}: owner_user_id {defect}")


def stored_run_owner(run_id: str, record: Mapping[str, Any]) -> str:
  """The storage id that owns a stored run record: its ``owner_user_id``, exactly as written.

  The one parse of a stored run's owner; every reader that decides who holds a run
  (rehydrate, a declined row's owner, the host census) takes it here. ``owner_user_id``
  must be present, text, non-empty and untrimmed; anything else raises
  ``StoredRunOwnerError`` and nothing falls back to ``user_id``. An absent key is
  refused too: the gateway has written ``owner_user_id`` on every run since 32ad8fa4d4
  (2026-07-03), before every manifest version a registry still loads, and no store or
  manifest on the host lacks it (counted 2026-11-18).
  """
  if "owner_user_id" not in record:
    raise StoredRunOwnerError(run_id, "is absent")
  value = record["owner_user_id"]
  if value is None:
    raise StoredRunOwnerError(run_id, "is null")
  if not isinstance(value, str):
    raise StoredRunOwnerError(run_id, f"is a {type(value).__name__}, not text")
  if not value.strip():
    raise StoredRunOwnerError(run_id, "is blank")
  if value != value.strip():
    raise StoredRunOwnerError(run_id, "has surrounding whitespace")
  return value


def read_host_runs(path: Path, directory: Path, *, allow_absent_store: bool = False) -> HostRuns:
  """The runs of a store, from another process, that are active or resumable by the run owner's classification.

  For a process that does not own the store (the first router deploy's census of what
  the host leaves behind). The rows come from ``read_stored_runs``, so a store that is
  unreadable, foreign, of another version, or whose import has not committed raises its
  own refusal, never an empty answer. When ``allow_absent_store`` is True and ``path``
  does not exist on a pre-SQLite host, SQLite rows are empty while ``bg_N.task.json``
  manifests in ``directory`` are still read and classified strictly.

  A ``bg_N.task.json`` still in ``directory`` is a run record the store does not hold
  (refused by its content, or undecided): it is read here and classified the same way.
  One that is not a JSON object with a text ``state`` raises
  ``AutonomousRunStoreSchemaError`` naming the file. A directory that is absent holds none.
  A state the run owner does not classify raises the same error, so a state this
  revision does not know is never counted as neither.
  """
  if allow_absent_store and not path.exists():
    found: list[tuple[str, str, Mapping[str, Any]]] = []
  else:
    found = [
      (run.task_id, run.state, run.payload) for run in read_stored_runs(path).rows
    ]
  try:
    manifests = sorted(entry for entry in directory.iterdir() if _MANIFEST_FILE_RE.match(entry.name))
  except FileNotFoundError:
    manifests = []
  except OSError as exc:
    raise AutonomousRunStoreUnavailableError(f"autonomous run directory cannot be listed: {directory}: {exc}") from exc
  for manifest in manifests:
    try:
      payload = json.loads(manifest.read_bytes())
    except OSError as exc:
      raise AutonomousRunStoreUnavailableError(f"autonomous manifest cannot be read: {manifest}: {exc}") from exc
    except ValueError as exc:
      raise AutonomousRunStoreSchemaError(f"autonomous manifest {manifest.name} is not a run record object") from exc
    if not isinstance(payload, dict):
      raise AutonomousRunStoreSchemaError(f"autonomous manifest {manifest.name} is not a run record object")
    if not isinstance(payload.get("state"), str):
      raise AutonomousRunStoreSchemaError(f"autonomous manifest {manifest.name} states no run state")
    found.append((manifest.name, payload["state"], payload))
  active: list[str] = []
  resumable: list[str] = []
  for name, state, payload in found:
    try:
      control = canonical_control_run_state(state)
    except ValueError as exc:
      raise AutonomousRunStoreSchemaError(
        f"autonomous run {name} is in state {state!r}, which the run owner does not classify"
      ) from exc
    classification = CONTROL_RUN_STATE_CLASSIFICATION[control]
    if classification["active"]:
      active.append(stored_run_owner(name, payload))
    if classification["resumable"]:
      resumable.append(stored_run_owner(name, payload))
  return HostRuns(active=tuple(active), resumable=tuple(resumable))
