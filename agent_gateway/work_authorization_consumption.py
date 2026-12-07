"""Durable one-time attachment of verified commercial work authority."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import sys
from typing import Any, Callable, Literal
from uuid import UUID

from hank_model_transport.user_runtime_credentials import bundle_from_json

from .agent_session_log import (
  enumerate_agent_session_log_paths, AgentSessionLogEnumerationError,
  AgentSessionLogLayoutError,
  AgentSessionLogStorageSecurityError,
)
from .agent_session_log_records import _SEGMENT_FILE_RE
from .agent_session_log_sidecars import (
  AgentSessionLogSidecarError, validate_v2_active_sidecar,
)
from .runtime_placement import (
  LOCAL_PLACEMENT_ROW_BACKEND,
  RUNTIME_PLACEMENT_DB_FILENAME, desk_gateway_state, placed_approval_ledger_path,
  read_shared_tier_data_dir_marker, runtime_credential_files, runtime_placement_db_path,
  runtime_state_environment, shared_commercial_state_dir,
)
from .session import parse_storage_identity

from hank_contracts.commercial_claims import VerifiedCommercialClaim
from hank_contracts.commercial_work import (
  CommercialTurnAuthorityRef, CommercialWorkStartContext, VerifiedWorkAuthorization,
  WorkStartSpendLedger,
)


_TABLE_SQL = """
  CREATE TABLE IF NOT EXISTS commercial_work_authorization_consumptions (
    authorization_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL CHECK (schema_version IN (1, 2, 3, 4)),
    token_sha256 TEXT NOT NULL UNIQUE CHECK (
      length(token_sha256) = 71
      AND substr(token_sha256, 1, 7) = 'sha256:'
      AND substr(token_sha256, 8) NOT GLOB '*[^0-9a-f]*'
    ),
    content_sha256 TEXT NOT NULL CHECK (
      length(content_sha256) = 71
      AND substr(content_sha256, 1, 7) = 'sha256:'
      AND substr(content_sha256, 8) NOT GLOB '*[^0-9a-f]*'
    ),
    key_id TEXT NOT NULL,
    environment TEXT NOT NULL CHECK (environment IN ('dev', 'staging', 'prod')),
    execution_context_id TEXT NOT NULL,
    workflow_run_id TEXT NOT NULL UNIQUE,
    workflow_attempt_group_id TEXT NOT NULL,
    workflow_attempt_number INTEGER NOT NULL CHECK (workflow_attempt_number > 0),
    retry_of_workflow_run_id TEXT,
    workflow_attempt_kind TEXT NOT NULL CHECK (
      workflow_attempt_kind IN ('initial', 'user_retry', 'automatic_retry')
    ),
    primary_inference_observability TEXT NOT NULL CHECK (
      primary_inference_observability IN (
        'hank_metered', 'hank_byok_observed', 'external_unobserved', 'none'
      )
    ),
    funding_route_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    billing_mode TEXT NOT NULL CHECK (billing_mode IN ('byok', 'metered')),
    reservation_id TEXT,
    operation TEXT NOT NULL,
    capability_id TEXT,
    request_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    issued_at INTEGER NOT NULL CHECK (issued_at > 0),
    expires_at INTEGER NOT NULL CHECK (expires_at > issued_at),
    attached_at TEXT NOT NULL,
    model_key TEXT,
    credential_principal TEXT,
    reserved_spend_microusd INTEGER,
    CHECK ((billing_mode = 'metered') = (reservation_id IS NOT NULL)),
    CHECK (
      (
        schema_version = 1
        AND model_key IS NULL
        AND credential_principal IS NULL
        AND reserved_spend_microusd IS NULL
      )
      OR (
        schema_version = 2
        AND model_key IS NOT NULL
        AND credential_principal IN ('user', 'service')
        AND reserved_spend_microusd IS NULL
      )
      OR (
        schema_version IN (3, 4)
        AND model_key IS NULL
        AND credential_principal IN ('user', 'service')
        AND (
          (billing_mode = 'byok' AND reserved_spend_microusd IS NULL)
          OR (
            billing_mode = 'metered'
            AND reserved_spend_microusd IS NOT NULL
            AND reserved_spend_microusd >= 0
          )
        )
      )
    )
  )
"""
_V3_TABLE_SQL = _TABLE_SQL.replace(
  "schema_version IN (1, 2, 3, 4)", "schema_version IN (1, 2, 3)",
).replace("schema_version IN (3, 4)", "schema_version = 3")
_V3_METERED_OBSERVABILITY_TABLE_SQL = _V3_TABLE_SQL.replace(
  "primary_inference_observability IN (\n"
  "        'hank_metered', 'hank_byok_observed', 'external_unobserved', 'none'\n"
  "      )",
  "primary_inference_observability IN ('hank_metered', 'hank_byok_observed')",
)
# The V2 table shape, kept solely to recognize a store that predates the
# reserved-spend column and rebuild it on open. Rows read back unchanged.
_V2_TABLE_SQL = """
  CREATE TABLE IF NOT EXISTS commercial_work_authorization_consumptions (
    authorization_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL CHECK (schema_version IN (1, 2)),
    token_sha256 TEXT NOT NULL UNIQUE CHECK (
      length(token_sha256) = 71
      AND substr(token_sha256, 1, 7) = 'sha256:'
      AND substr(token_sha256, 8) NOT GLOB '*[^0-9a-f]*'
    ),
    content_sha256 TEXT NOT NULL CHECK (
      length(content_sha256) = 71
      AND substr(content_sha256, 1, 7) = 'sha256:'
      AND substr(content_sha256, 8) NOT GLOB '*[^0-9a-f]*'
    ),
    key_id TEXT NOT NULL,
    environment TEXT NOT NULL CHECK (environment IN ('dev', 'staging', 'prod')),
    execution_context_id TEXT NOT NULL,
    workflow_run_id TEXT NOT NULL UNIQUE,
    workflow_attempt_group_id TEXT NOT NULL,
    workflow_attempt_number INTEGER NOT NULL CHECK (workflow_attempt_number > 0),
    retry_of_workflow_run_id TEXT,
    workflow_attempt_kind TEXT NOT NULL CHECK (
      workflow_attempt_kind IN ('initial', 'user_retry', 'automatic_retry')
    ),
    primary_inference_observability TEXT NOT NULL CHECK (
      primary_inference_observability IN ('hank_metered', 'hank_byok_observed')
    ),
    funding_route_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    billing_mode TEXT NOT NULL CHECK (billing_mode IN ('byok', 'metered')),
    reservation_id TEXT,
    operation TEXT NOT NULL,
    capability_id TEXT,
    request_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    issued_at INTEGER NOT NULL CHECK (issued_at > 0),
    expires_at INTEGER NOT NULL CHECK (expires_at > issued_at),
    attached_at TEXT NOT NULL,
    model_key TEXT,
    credential_principal TEXT,
    CHECK ((billing_mode = 'metered') = (reservation_id IS NOT NULL)),
    CHECK (
      (
        schema_version = 1
        AND model_key IS NULL
        AND credential_principal IS NULL
      )
      OR (
        schema_version = 2
        AND model_key IS NOT NULL
        AND credential_principal IN ('user', 'service')
      )
    )
  )
"""
# The V1-only table shape, kept solely to recognize a store that predates the
# V2 model and credential-principal columns and rebuild it on open.
_PREVIOUS_TABLE_SQL = """
  CREATE TABLE IF NOT EXISTS commercial_work_authorization_consumptions (
    authorization_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL CHECK (schema_version = 1),
    token_sha256 TEXT NOT NULL UNIQUE CHECK (
      length(token_sha256) = 71
      AND substr(token_sha256, 1, 7) = 'sha256:'
      AND substr(token_sha256, 8) NOT GLOB '*[^0-9a-f]*'
    ),
    content_sha256 TEXT NOT NULL CHECK (
      length(content_sha256) = 71
      AND substr(content_sha256, 1, 7) = 'sha256:'
      AND substr(content_sha256, 8) NOT GLOB '*[^0-9a-f]*'
    ),
    key_id TEXT NOT NULL,
    environment TEXT NOT NULL CHECK (environment IN ('dev', 'staging', 'prod')),
    execution_context_id TEXT NOT NULL,
    workflow_run_id TEXT NOT NULL UNIQUE,
    workflow_attempt_group_id TEXT NOT NULL,
    workflow_attempt_number INTEGER NOT NULL CHECK (workflow_attempt_number > 0),
    retry_of_workflow_run_id TEXT,
    workflow_attempt_kind TEXT NOT NULL CHECK (
      workflow_attempt_kind IN ('initial', 'user_retry', 'automatic_retry')
    ),
    primary_inference_observability TEXT NOT NULL CHECK (
      primary_inference_observability IN ('hank_metered', 'hank_byok_observed')
    ),
    funding_route_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    billing_mode TEXT NOT NULL CHECK (billing_mode IN ('byok', 'metered')),
    reservation_id TEXT,
    operation TEXT NOT NULL,
    capability_id TEXT,
    request_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    issued_at INTEGER NOT NULL CHECK (issued_at > 0),
    expires_at INTEGER NOT NULL CHECK (expires_at > issued_at),
    attached_at TEXT NOT NULL,
    CHECK ((billing_mode = 'metered') = (reservation_id IS NOT NULL))
  )
"""
_TRIGGERS = (
  """
  CREATE TRIGGER IF NOT EXISTS trg_work_authorization_consumption_no_update
  BEFORE UPDATE ON commercial_work_authorization_consumptions
  BEGIN SELECT RAISE(ABORT, 'work authorization consumption is immutable'); END
  """,
  """
  CREATE TRIGGER IF NOT EXISTS trg_work_authorization_consumption_no_delete
  BEFORE DELETE ON commercial_work_authorization_consumptions
  BEGIN SELECT RAISE(ABORT, 'work authorization consumption is append-only'); END
  """,
)
_COLUMNS = (
  "authorization_id", "schema_version", "token_sha256", "content_sha256",
  "key_id", "environment",
  "execution_context_id", "workflow_run_id", "workflow_attempt_group_id",
  "workflow_attempt_number", "retry_of_workflow_run_id", "workflow_attempt_kind",
  "primary_inference_observability", "funding_route_id", "provider",
  "billing_mode", "reservation_id", "operation", "capability_id", "request_id",
  "session_id", "issued_at", "expires_at", "attached_at", "model_key",
  "credential_principal", "reserved_spend_microusd",
)
_V1_COLUMNS = _COLUMNS[: _COLUMNS.index("attached_at") + 1]
_V2_COLUMNS = _COLUMNS[: _COLUMNS.index("reserved_spend_microusd")]


def _normalized_ddl(sql: str | None) -> str:
  return " ".join((sql or "").replace("IF NOT EXISTS ", "").split())


class WorkAuthorizationConsumptionError(RuntimeError):
  """Verified work authority cannot be safely attached."""


class WorkAuthorizationConsumptionConflict(WorkAuthorizationConsumptionError):
  """An immutable authorization, workflow, or token identity was reused."""


class WorkAuthorizationAlreadyAttached(WorkAuthorizationConsumptionError):
  def __init__(self, record: "WorkAuthorizationConsumptionRecord") -> None:
    self.record = record
    super().__init__("work authorization is already attached")


class WorkAuthorizationConsumedNotRunnable(WorkAuthorizationConsumptionError):
  """The consumption row committed (or commit outcome is uncertain after INSERT), so it cannot be retried as unpaid."""

  def __init__(
    self,
    record: "WorkAuthorizationConsumptionRecord | None",
    message: str = "work authorization expired during durable attachment; authority is consumed",
  ) -> None:
    self.record = record
    super().__init__(message)


@dataclass(frozen=True)
class PreStartFactBackfillRecord:
  basis: Literal["pre_start_fact_backfill"]
  risk_no_issuer_record_sha: str
  cutoff_at: str
  cutoff_epoch: float
  recorded_at: str
  backfilled_turns: int
  backfilled_runners: int
  backfilled_autonomous_runs: int
  risk_metered_authorizations: int


@dataclass(frozen=True)
class WorkAuthorizationConsumptionRecord:
  authorization_id: UUID
  schema_version: int
  token_sha256: str
  content_sha256: str
  key_id: str
  environment: Literal["dev", "staging", "prod"]
  execution_context_id: UUID
  workflow_run_id: UUID
  workflow_attempt_group_id: UUID
  workflow_attempt_number: int
  retry_of_workflow_run_id: UUID | None
  workflow_attempt_kind: str
  primary_inference_observability: str
  funding_route_id: UUID
  provider: str
  billing_mode: str
  reservation_id: UUID | None
  operation: str
  capability_id: str | None
  request_id: str
  session_id: str
  issued_at: int
  expires_at: int
  attached_at: str
  # None exactly for schema_version 1. model_key is set only on old V2 rows.
  model_key: str | None = None
  credential_principal: Literal["user", "service"] | None = None
  reserved_spend_microusd: int | None = None


def _serialize_verified(value: VerifiedWorkAuthorization | VerifiedCommercialClaim) -> str:
  return json.dumps({
    item.name: str(field_value) if isinstance(field_value := getattr(value, item.name), UUID) else field_value
    for item in fields(value)
  }, sort_keys=True)


def _verified_fields(
  raw: str, cls: type[VerifiedWorkAuthorization] | type[VerifiedCommercialClaim],
  *, uuid_fields: set[str], int_fields: set[str], optional_fields: set[str],
) -> dict[str, Any]:
  data = json.loads(raw)
  if type(data) is not dict or set(data) != {item.name for item in fields(cls)}:
    raise ValueError("stored authority fields are incomplete")
  for name, value in data.items():
    if value is None and name in optional_fields:
      continue
    if name in uuid_fields:
      if type(value) is not str:
        raise ValueError(f"stored authority {name} is not a UUID string")
      data[name] = UUID(value)
    elif name in int_fields:
      if type(value) is not int:
        raise ValueError(f"stored authority {name} is not an integer")
    elif name == "effective_scopes":
      if type(value) is not list or any(type(scope) is not str or not scope for scope in value):
        raise ValueError("stored authority scopes are invalid")
      data[name] = tuple(value)
    elif type(value) is not str or not value:
      raise ValueError(f"stored authority {name} is not a non-empty string")
  return data


def _deserialize_authorization(raw: str) -> VerifiedWorkAuthorization:
  data = _verified_fields(
    raw, VerifiedWorkAuthorization,
    uuid_fields={"authorization_id", "execution_context_id", "workflow_run_id",
      "workflow_attempt_group_id", "retry_of_workflow_run_id", "funding_route_id", "reservation_id"},
    int_fields={"schema_version", "workflow_attempt_number", "issued_at", "expires_at", "reserved_spend_microusd"},
    optional_fields={"retry_of_workflow_run_id", "reservation_id", "capability_id",
      "reserved_spend_microusd", "credential_principal", "credential_route", "credential_owner_kind"},
  )
  for name, allowed in (
    ("billing_mode", {"byok", "metered"}),
    ("environment", {"dev", "staging", "prod"}),
    ("credential_principal", {None, "user", "service"}),
    ("credential_owner_kind", {None, "customer", "hank", "flat_subscription"}),
  ):
    if data[name] not in allowed:
      raise ValueError(f"stored authority {name} is invalid")
  if data["schema_version"] not in {3, 4}:
    raise ValueError("stored authority schema version is invalid")
  if data["schema_version"] == 4 and (data["credential_route"] is None or data["credential_owner_kind"] is None):
    raise ValueError("stored V4 credential authority is incomplete")
  if data["schema_version"] >= 3 and data["billing_mode"] == "metered" and (
    data["reserved_spend_microusd"] is None or data["reserved_spend_microusd"] < 0
    or data["credential_principal"] is None
  ):
    raise ValueError("stored metered budget authority is incomplete")
  return VerifiedWorkAuthorization(**data)


def _deserialize_claim(raw: str) -> VerifiedCommercialClaim:
  return VerifiedCommercialClaim(**_verified_fields(
    raw, VerifiedCommercialClaim,
    uuid_fields={"commercial_account_id", "agreement_id", "context_id"},
    int_fields={"schema_version", "agreement_terms_revision", "entitlement_revision",
      "authorized_work_start_deadline", "usage_accept_until", "issued_at", "expires_at"},
    optional_fields=set(),
  ))


class WorkAuthorizationConsumptionStore:
  """Persist a token-free, immutable attachment before provider work starts."""

  def __init__(
    self,
    path: str | Path,
    *,
    busy_timeout_ms: int = 5_000,
    synchronous: Literal["FULL", "EXTRA"] = "FULL",
    clock: Callable[[], datetime] | None = None,
  ) -> None:
    if busy_timeout_ms <= 0:
      raise ValueError("work authorization busy timeout must be positive")
    if synchronous not in {"FULL", "EXTRA"}:
      raise ValueError("work authorization synchronous mode must be FULL or EXTRA")
    self.path = Path(path).expanduser()
    self._busy_timeout_ms = busy_timeout_ms
    self._synchronous = synchronous
    self._clock = clock or (lambda: datetime.now(timezone.utc))
    self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    self._migrate()
    self._secure_database_files()

  def _connect(self) -> sqlite3.Connection:
    connection = sqlite3.connect(
      self.path,
      timeout=self._busy_timeout_ms / 1_000,
      isolation_level=None,
    )
    connection.row_factory = sqlite3.Row
    try:
      connection.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
      connection.execute("PRAGMA foreign_keys=ON")
      journal_mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
      connection.execute(f"PRAGMA synchronous={self._synchronous}")
      synchronous = connection.execute("PRAGMA synchronous").fetchone()[0]
      if journal_mode.lower() != "wal" or synchronous < 2:
        raise WorkAuthorizationConsumptionError(
          "work authorization storage durability mode is unavailable"
        )
      self._secure_database_files()
      return connection
    except BaseException:
      connection.close()
      raise

  def _secure_database_files(self) -> None:
    if os.name != "posix":
      return
    for path in (
      self.path,
      Path(str(self.path) + "-wal"),
      Path(str(self.path) + "-shm"),
    ):
      if not path.exists():
        continue
      try:
        os.chmod(path, 0o600)
        mode = stat.S_IMODE(path.stat().st_mode)
      except OSError as exc:
        raise WorkAuthorizationConsumptionError(
          "work authorization storage permissions cannot be secured"
        ) from exc
      if mode != 0o600:
        raise WorkAuthorizationConsumptionError(
          "work authorization storage permissions are insecure"
        )

  def _migrate(self) -> None:
    with self._connect() as connection:
      connection.execute("BEGIN IMMEDIATE")
      self._secure_database_files()
      existing = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        ("commercial_work_authorization_consumptions",),
      ).fetchone()
      if existing is not None:
        normalized = _normalized_ddl(existing[0])
        if normalized == _normalized_ddl(_PREVIOUS_TABLE_SQL):
          _rebuild_previous_table(connection, _V1_COLUMNS)
        elif normalized == _normalized_ddl(_V2_TABLE_SQL):
          _rebuild_previous_table(connection, _V2_COLUMNS)
        elif normalized in {
          _normalized_ddl(_V3_TABLE_SQL),
          _normalized_ddl(_V3_METERED_OBSERVABILITY_TABLE_SQL),
        }:
          _rebuild_previous_table(connection, _COLUMNS)
      connection.execute(_TABLE_SQL)
      for trigger in _TRIGGERS:
        connection.execute(trigger)
      columns = tuple(
        row[1]
        for row in connection.execute(
          "PRAGMA table_info(commercial_work_authorization_consumptions)"
        )
      )
      if columns != _COLUMNS:
        raise WorkAuthorizationConsumptionError(
          "work authorization consumption schema is incompatible"
        )
      table_sql = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        ("commercial_work_authorization_consumptions",),
      ).fetchone()[0]
      if _normalized_ddl(table_sql) != _normalized_ddl(_TABLE_SQL):
        raise WorkAuthorizationConsumptionError(
          "work authorization consumption table constraints are incompatible"
        )
      for expected in _TRIGGERS:
        trigger_name = expected.split("TRIGGER IF NOT EXISTS ", 1)[1].split()[0]
        row = connection.execute(
          "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?",
          (trigger_name,),
        ).fetchone()
        if row is None or _normalized_ddl(row[0]) != _normalized_ddl(expected):
          raise WorkAuthorizationConsumptionError(
            "work authorization consumption trigger is incompatible"
          )
      connection.execute("""
        CREATE TABLE IF NOT EXISTS commercial_turn_authority_bindings (
          turn_id TEXT PRIMARY KEY,
          owner_runner_id TEXT UNIQUE,
          job_id TEXT,
          session_id TEXT NOT NULL,
          authorization_id TEXT NOT NULL,
          claim_json TEXT NOT NULL,
          authorization_json TEXT NOT NULL,
          spent_microusd INTEGER NOT NULL DEFAULT 0 CHECK (spent_microusd >= 0),
          usable_until INTEGER NOT NULL,
          updated_at TEXT NOT NULL
        )
      """)
      binding_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(commercial_turn_authority_bindings)")
      }
      if "owner_runner_id" not in binding_columns:
        connection.execute("ALTER TABLE commercial_turn_authority_bindings ADD COLUMN owner_runner_id TEXT")
      if "authorization_json" not in binding_columns:
        # Old bindings lack signed V4 facts; NULL is intentionally unrestorable.
        connection.execute("ALTER TABLE commercial_turn_authority_bindings ADD COLUMN authorization_json TEXT")
      if "spent_microusd" not in binding_columns:
        connection.execute("ALTER TABLE commercial_turn_authority_bindings ADD COLUMN spent_microusd INTEGER NOT NULL DEFAULT 0 CHECK (spent_microusd >= 0)")
      connection.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS ix_commercial_turn_authority_runner
          ON commercial_turn_authority_bindings(owner_runner_id)
      """)
      start_table_sql = """
        CREATE TABLE IF NOT EXISTS commercial_run_start_facts (
          scope_kind TEXT NOT NULL CHECK (scope_kind IN ('turn', 'runner', 'autonomous_run')),
          scope_id TEXT NOT NULL,
          billing_mode TEXT NOT NULL CHECK (billing_mode IN ('unmetered', 'byok', 'metered')),
          basis TEXT NOT NULL DEFAULT 'runtime_start' CHECK (basis IN ('runtime_start', 'pre_start_fact_backfill')),
          cutoff_at TEXT,
          session_id TEXT,
          recorded_at TEXT NOT NULL,
          CHECK ((basis = 'pre_start_fact_backfill') = (cutoff_at IS NOT NULL)),
          PRIMARY KEY (scope_kind, scope_id)
        )
      """
      connection.execute(start_table_sql)
      start_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(commercial_run_start_facts)")
      }
      if "basis" not in start_columns or "cutoff_at" not in start_columns:
        raise WorkAuthorizationConsumptionError(
          "commercial_run_start_facts schema lacks basis or cutoff_at"
        )
      backfill_table_sql = """
        CREATE TABLE IF NOT EXISTS commercial_pre_start_fact_backfills (
          id INTEGER PRIMARY KEY CHECK (id = 1),
          basis TEXT NOT NULL CHECK (basis = 'pre_start_fact_backfill'),
          risk_no_issuer_record_sha TEXT NOT NULL,
          cutoff_at TEXT NOT NULL,
          cutoff_epoch REAL NOT NULL,
          recorded_at TEXT NOT NULL,
          backfilled_turns INTEGER NOT NULL CHECK (backfilled_turns >= 0),
          backfilled_runners INTEGER NOT NULL CHECK (backfilled_runners >= 0),
          backfilled_autonomous_runs INTEGER NOT NULL CHECK (backfilled_autonomous_runs >= 0),
          risk_metered_authorizations INTEGER NOT NULL CHECK (risk_metered_authorizations = 0)
        )
      """
      connection.execute(backfill_table_sql)
      backfill_columns = {
        row["name"] for row in connection.execute("PRAGMA table_info(commercial_pre_start_fact_backfills)")
      }
      if "risk_metered_authorizations" not in backfill_columns:
        row_count = connection.execute(
          "SELECT COUNT(*) FROM commercial_pre_start_fact_backfills",
        ).fetchone()[0]
        if row_count:
          raise WorkAuthorizationConsumptionError(
            "commercial_pre_start_fact_backfills holds a row without risk_metered_authorizations"
          )
        connection.execute("DROP TABLE commercial_pre_start_fact_backfills")
        connection.execute(backfill_table_sql)
      connection.commit()

  def attach_once(
    self,
    authorization: VerifiedWorkAuthorization,
  ) -> WorkAuthorizationConsumptionRecord:
    if not isinstance(authorization, VerifiedWorkAuthorization):
      raise TypeError("attach_once requires verified work authority")
    content_sha256 = _content_sha256(authorization)
    with self._connect() as connection:
      connection.execute("BEGIN IMMEDIATE")
      epoch, attached_text = self._trusted_now()
      if epoch < authorization.issued_at or epoch >= authorization.expires_at:
        connection.rollback()
        raise WorkAuthorizationConsumptionError(
          "work authorization expired before durable attachment"
        )
      values = _values(authorization, content_sha256, attached_text)
      existing = connection.execute(
        """
        SELECT * FROM commercial_work_authorization_consumptions
         WHERE authorization_id = ? OR workflow_run_id = ? OR token_sha256 = ?
        """,
        (
          str(authorization.authorization_id),
          str(authorization.workflow_run_id),
          authorization.token_sha256,
        ),
      ).fetchall()
      if existing:
        exact = next(
          (
            row for row in existing
            if row["authorization_id"] == str(authorization.authorization_id)
            and row["workflow_run_id"] == str(authorization.workflow_run_id)
            and row["token_sha256"] == authorization.token_sha256
            and row["content_sha256"] == content_sha256
          ),
          None,
        )
        connection.rollback()
        if exact is not None and len(existing) == 1:
          raise WorkAuthorizationAlreadyAttached(_record(exact))
        raise WorkAuthorizationConsumptionConflict(
          "work authorization immutable identity conflict"
        )
      insert_issued = False
      try:
        connection.execute(
          f"""
          INSERT INTO commercial_work_authorization_consumptions ({', '.join(_COLUMNS)})
          VALUES ({', '.join('?' for _ in _COLUMNS)})
          """,
          values,
        )
        insert_issued = True
        connection.commit()
        self._secure_database_files()
      except sqlite3.IntegrityError as exc:
        connection.rollback()
        raise WorkAuthorizationConsumptionError(
          f"work authorization storage constraint violated: {exc}"
        ) from exc
      except BaseException as exc:
        try:
          connection.rollback()
        except Exception:
          pass
        if insert_issued and not isinstance(exc, (KeyboardInterrupt, SystemExit)):
          raise WorkAuthorizationConsumedNotRunnable(
            None,
            f"work authorization commit outcome is uncertain after INSERT: {exc}",
          ) from exc
        raise
    try:
      record = self.get(authorization.authorization_id)
    except BaseException as exc:
      if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        raise
      raise WorkAuthorizationConsumedNotRunnable(
        None,
        f"work authorization read-back failed after commit; authority is consumed: {exc}",
      ) from exc
    if record is None:
      raise WorkAuthorizationConsumedNotRunnable(
        None,
        "work authorization attachment commit is not visible; authority may be consumed",
      )
    try:
      post_commit_epoch, _ = self._trusted_now()
    except BaseException as exc:
      if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        raise
      raise WorkAuthorizationConsumedNotRunnable(
        record,
        f"work authorization post-commit clock check failed; authority is consumed: {exc}",
      ) from exc
    if (
      post_commit_epoch < authorization.issued_at
      or post_commit_epoch >= authorization.expires_at
    ):
      raise WorkAuthorizationConsumedNotRunnable(
        record,
        "work authorization expired during durable attachment; authority is consumed",
      )
    return record

  def _trusted_now(self) -> tuple[int, str]:
    now = self._clock()
    if now.tzinfo is None or now.utcoffset() is None:
      raise ValueError("work authorization attachment clock must be timezone-aware")
    now = now.astimezone(timezone.utc)
    return int(now.timestamp()), now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

  def get(self, authorization_id: UUID) -> WorkAuthorizationConsumptionRecord | None:
    with self._connect() as connection:
      row = connection.execute(
        """
        SELECT * FROM commercial_work_authorization_consumptions
         WHERE authorization_id = ?
        """,
        (str(authorization_id),),
      ).fetchone()
    return None if row is None else _record(row)

  def _record_start_billing_mode(
    self, connection: sqlite3.Connection, *,
    scope_kind: Literal["turn", "runner", "autonomous_run"], scope_id: str,
    billing_mode: Literal["unmetered", "byok", "metered"],
    session_id: str | None = None,
  ) -> None:
    if not isinstance(scope_kind, str) or scope_kind not in {"turn", "runner", "autonomous_run"}:
      raise ValueError("start scope_kind is invalid")
    if not isinstance(scope_id, str) or not scope_id.strip():
      raise ValueError("start scope_id is invalid")
    if not isinstance(billing_mode, str) or billing_mode not in {"unmetered", "byok", "metered"}:
      raise ValueError("start billing_mode is invalid")
    existing = connection.execute("""
      SELECT billing_mode FROM commercial_run_start_facts
      WHERE scope_kind = ? AND scope_id = ?
    """, (scope_kind, scope_id)).fetchone()
    if existing is not None:
      if existing["billing_mode"] != billing_mode:
        raise WorkAuthorizationConsumptionConflict(
          f"start billing_mode conflict for {scope_kind}:{scope_id}"
        )
      return
    connection.execute("""
      INSERT INTO commercial_run_start_facts
        (scope_kind, scope_id, billing_mode, session_id, recorded_at)
      VALUES (?, ?, ?, ?, ?)
    """, (scope_kind, scope_id, billing_mode, session_id, self._trusted_now()[1]))

  def record_start_billing_mode(
    self, *, scope_kind: Literal["turn", "runner", "autonomous_run"],
    scope_id: str, billing_mode: Literal["unmetered", "byok", "metered"],
    session_id: str | None = None,
  ) -> None:
    with self._connect() as connection:
      connection.execute("BEGIN IMMEDIATE")
      self._record_start_billing_mode(
        connection, scope_kind=scope_kind, scope_id=scope_id,
        billing_mode=billing_mode, session_id=session_id,
      )
      connection.commit()

  def get_start_billing_mode(
    self, *, scope_kind: Literal["turn", "runner", "autonomous_run"], scope_id: str,
  ) -> Literal["unmetered", "byok", "metered"] | None:
    if not isinstance(scope_kind, str) or scope_kind not in {"turn", "runner", "autonomous_run"}:
      raise ValueError("start scope_kind is invalid")
    if not isinstance(scope_id, str) or not scope_id.strip():
      raise ValueError("start scope_id is invalid")
    with self._connect() as connection:
      row = connection.execute("""
        SELECT billing_mode FROM commercial_run_start_facts
        WHERE scope_kind = ? AND scope_id = ?
      """, (scope_kind, scope_id)).fetchone()
    if row is None:
      return None
    if row["billing_mode"] not in {"unmetered", "byok", "metered"}:
      raise WorkAuthorizationConsumptionError("stored start billing_mode is invalid")
    return row["billing_mode"]

  def get_start_fact_record(
    self, *, scope_kind: Literal["turn", "runner", "autonomous_run"], scope_id: str,
  ) -> tuple[
    Literal["unmetered", "byok", "metered"],
    Literal["runtime_start", "pre_start_fact_backfill"], str | None,
  ] | None:
    # Validate the mode and identity through the same pure read as resume.
    mode = self.get_start_billing_mode(scope_kind=scope_kind, scope_id=scope_id)
    if mode is None:
      return None
    with self._connect() as connection:
      row = connection.execute("""
        SELECT basis, cutoff_at FROM commercial_run_start_facts
        WHERE scope_kind = ? AND scope_id = ?
      """, (scope_kind, scope_id)).fetchone()
    if row is None:
      return None
    basis, cutoff = row["basis"], row["cutoff_at"]
    if basis not in {"runtime_start", "pre_start_fact_backfill"} or (
      (basis == "pre_start_fact_backfill") != (cutoff is not None)
    ):
      raise WorkAuthorizationConsumptionError("stored start fact basis is invalid")
    if cutoff is not None:
      _backfill_datetime(cutoff)
    return mode, basis, cutoff

  def get_pre_start_fact_backfill(self) -> PreStartFactBackfillRecord | None:
    with self._connect() as connection:
      row = connection.execute(
        "SELECT * FROM commercial_pre_start_fact_backfills WHERE id = 1",
      ).fetchone()
    return self._decode_pre_start_fact_backfill(row)

  @staticmethod
  def _decode_pre_start_fact_backfill(row: sqlite3.Row | None) -> PreStartFactBackfillRecord | None:
    if row is None:
      return None
    try:
      if row["id"] != 1 or row["basis"] != "pre_start_fact_backfill":
        raise ValueError("invalid backfill identity")
      if not isinstance(row["risk_no_issuer_record_sha"], str) or not row["risk_no_issuer_record_sha"].strip():
        raise ValueError("invalid Risk record")
      cutoff = _backfill_datetime(row["cutoff_at"])
      _backfill_datetime(row["recorded_at"])
      epoch = row["cutoff_epoch"]
      if type(epoch) not in (int, float) or not math.isfinite(epoch) or epoch != cutoff.timestamp():
        raise ValueError("invalid cutoff epoch")
      counts = [row[name] for name in (
        "backfilled_turns", "backfilled_runners", "backfilled_autonomous_runs",
      )]
      if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("invalid backfill counts")
      if type(row["risk_metered_authorizations"]) is not int or row["risk_metered_authorizations"] != 0:
        raise ValueError("invalid Risk metered authorization count")
      return PreStartFactBackfillRecord(
        basis="pre_start_fact_backfill",
        risk_no_issuer_record_sha=row["risk_no_issuer_record_sha"],
        cutoff_at=row["cutoff_at"], cutoff_epoch=float(epoch),
        recorded_at=row["recorded_at"], backfilled_turns=counts[0],
        backfilled_runners=counts[1], backfilled_autonomous_runs=counts[2],
        risk_metered_authorizations=row["risk_metered_authorizations"],
      )
    except (TypeError, ValueError, KeyError) as exc:
      raise WorkAuthorizationConsumptionError("stored pre-start fact backfill is invalid") from exc

  @classmethod
  def read_pre_start_fact_backfill(cls, path: Path) -> PreStartFactBackfillRecord | None:
    """Read an existing cutoff without migrations, chmods, or write pragmas."""
    try:
      connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
      try:
        connection.row_factory = sqlite3.Row
        if connection.execute(
          "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'commercial_pre_start_fact_backfills'",
        ).fetchone() is None:
          return None
        row = connection.execute(
          "SELECT * FROM commercial_pre_start_fact_backfills WHERE id = 1",
        ).fetchone()
      finally:
        connection.close()
    except sqlite3.Error as exc:
      raise WorkAuthorizationConsumptionError(f"{path}: cannot read pre-start fact backfill ({exc})") from exc
    return cls._decode_pre_start_fact_backfill(row)

  @staticmethod
  def collect_pre_start_fact_candidates(
    *, cutoff_utc: datetime, approval_db_paths: Iterable[str | Path] = (),
    autonomous_run_db_paths: Iterable[str | Path] = (),
    session_log_roots: Iterable[str | Path] = (),
  ) -> dict[tuple[str, str], str | None]:
    candidates: dict[tuple[str, str], str | None] = {}

    def identity(value: object, source: object, field: str) -> str:
      if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: invalid {field}")
      return value.strip()

    def collect(kind: str, scope_id: str, session_id: str | None) -> None:
      candidates.setdefault((kind, scope_id), session_id)

    for table, paths in (
      ("approval_root_turns", approval_db_paths),
      ("autonomous_runs", autonomous_run_db_paths),
    ):
      for raw_path in paths:
        path = Path(raw_path)
        # Missing optional legacy databases were accepted by the original API.
        if not path.exists() and not path.is_symlink():
          continue
        source_name = f"{path} table {table}"
        try:
          if path.is_symlink() or not path.is_file():
            raise ValueError("database is not a regular file")
          with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as source:
            if table == "approval_root_turns":
              for turn_id, job_id, created_at in source.execute(
                "SELECT turn_id, job_id, created_at FROM approval_root_turns",
              ):
                turn_id = identity(turn_id, source_name, "turn_id")
                job_id = identity(job_id, source_name, "job_id")
                if _backfill_datetime(created_at) < cutoff_utc:
                  collect("turn", turn_id, job_id)
            else:
              for control_run_id, task_id, payload, created_at in source.execute(
                "SELECT control_run_id, task_id, payload, created_at FROM autonomous_runs",
              ):
                control_run_id = identity(control_run_id, source_name, "control_run_id")
                task_id = identity(task_id, source_name, "task_id")
                created = _backfill_epoch(created_at)
                if not isinstance(payload, str):
                  raise ValueError("payload must be JSON text")
                data = json.loads(payload)
                if not isinstance(data, dict):
                  raise ValueError("payload must be an object")
                raw_session_id = data.get("session_id")
                session_id = control_run_id if raw_session_id is None else identity(
                  raw_session_id, source_name, "session_id",
                )
                if created < cutoff_utc:
                  collect("autonomous_run", control_run_id, session_id)
                  collect("runner", task_id, session_id)
        except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError) as exc:
          raise WorkAuthorizationConsumptionError(f"{source_name}: invalid database input ({exc})") from exc

    for raw_root in session_log_roots:
      root = Path(raw_root)
      try:
        locations = enumerate_agent_session_log_paths(root)
        nested_root = root / ".session-log-v2"
        if nested_root.exists() or nested_root.is_symlink():
          nested_locations = enumerate_agent_session_log_paths(nested_root)
          for location in nested_locations:
            meta = location.path.with_suffix(".meta.json")
            info = meta.lstat()
            validate_v2_active_sidecar(
              active_path=location.path, meta_path=meta,
              parent_identity=location.parent_identity,
              meta_device=info.st_dev, meta_inode=info.st_ino,
            )
          locations = (*locations, *nested_locations)
        for location in locations:
          active = location.path
          segments = active.with_name(f"{active.stem}.segments")
          paths = []
          if segments.exists() or segments.is_symlink():
            if segments.is_symlink() or not segments.is_dir():
              raise ValueError(f"{segments}: unsafe segments directory")
            for segment in sorted(segments.iterdir()):
              if segment.is_symlink():
                raise ValueError(f"{segment}: unsafe segment symlink")
              if segment.suffix == ".jsonl":
                if not segment.is_file() or _SEGMENT_FILE_RE.fullmatch(segment.name) is None:
                  raise ValueError(f"{segment}: invalid segment")
                paths.append(segment)
          if active.exists() or active.is_symlink():
            paths.append(active)
          elif not paths:
            raise ValueError(f"{active}: missing session log")
          gateway_session_id = None
          for path in paths:
            line_no = 1
            try:
              if path.is_symlink() or not path.is_file():
                raise ValueError("session log is not a regular file")
              with path.open(encoding="utf-8") as log:
                for line_no, line in enumerate(log, 1):
                  envelope = json.loads(line)
                  if not isinstance(envelope, dict):
                    raise ValueError("LogEntry must be an object")
                  seq = envelope.get("seq")
                  if type(seq) is not int or seq < 1:
                    raise ValueError("LogEntry seq must be a positive integer")
                  event_dt = _backfill_epoch(envelope.get("timestamp"))
                  event = envelope.get("event")
                  if not isinstance(event, dict):
                    raise ValueError("LogEntry event must be an object")
                  event_type = identity(event.get("type"), path, "event type")
                  if event.get("started_at") is not None:
                    event_dt = _backfill_datetime_or_epoch(event["started_at"])
                  if event_type == "attach":
                    gateway_session_id = identity(event.get("gateway_session_id"), path, "gateway_session_id")
                    runner = event.get("runner_id")
                    if runner is not None:
                      runner = identity(runner, path, "runner_id")
                      if event_dt < cutoff_utc:
                        collect("runner", runner, gateway_session_id)
                  elif event_type == "task_registered":
                    session_id = gateway_session_id
                    for field in ("session_id", "parent_session_id"):
                      if event.get(field) is not None:
                        session_id = identity(event[field], path, field)
                    owner = event.get("owner_runner_id")
                    if owner is not None:
                      owner = identity(owner, path, "owner_runner_id")
                    elif event.get("task_type") != "controller":
                      metadata = event.get("metadata")
                      if metadata is not None and not isinstance(metadata, dict):
                        raise ValueError("metadata must be an object")
                      owner = identity(
                        (metadata or {}).get("owner_runner_id"), path, "owner_runner_id",
                      )
                    runner = event.get("runner_id")
                    if runner is not None:
                      runner = identity(runner, path, "runner_id")
                    if event_dt < cutoff_utc:
                      for scope_id in (owner, runner):
                        if scope_id is not None:
                          collect("runner", scope_id, session_id)
            except (OSError, UnicodeDecodeError, TypeError, ValueError, OverflowError) as exc:
              raise WorkAuthorizationConsumptionError(
                f"{path} line {line_no}: invalid session log ({exc})"
              ) from exc
      except (
        AgentSessionLogEnumerationError, AgentSessionLogLayoutError,
        AgentSessionLogSidecarError, AgentSessionLogStorageSecurityError,
        OSError, ValueError,
      ) as exc:
        raise WorkAuthorizationConsumptionError(f"{root}: invalid session-log storage ({exc})") from exc
    return candidates

  def backfill_pre_deploy_unmetered_start_facts(
    self, *, cutoff_at: datetime, risk_metered_authorizations: int,
    approval_db_paths: Iterable[str | Path] = (),
    autonomous_run_db_paths: Iterable[str | Path] = (),
    session_log_roots: Iterable[str | Path] = (),
    risk_no_issuer_record_sha: str = "eaeb74158",
  ) -> PreStartFactBackfillRecord:
    """One deploy transaction; neither a reader nor a resume calls this writer."""
    _validate_risk_metered_authorizations(risk_metered_authorizations)
    if cutoff_at.tzinfo is None or cutoff_at.utcoffset() is None:
      raise ValueError("backfill cutoff_at must be timezone-aware")
    if not isinstance(risk_no_issuer_record_sha, str) or not risk_no_issuer_record_sha.strip():
      raise ValueError("backfill Risk record SHA must be non-blank")
    cutoff_utc = cutoff_at.astimezone(timezone.utc)
    cutoff_iso, cutoff_epoch = cutoff_utc.isoformat(), cutoff_utc.timestamp()
    candidates = self.collect_pre_start_fact_candidates(
      cutoff_utc=cutoff_utc, approval_db_paths=approval_db_paths,
      autonomous_run_db_paths=autonomous_run_db_paths, session_log_roots=session_log_roots,
    )

    with self._connect() as connection:
      connection.execute("BEGIN IMMEDIATE")
      try:
        if connection.execute("SELECT 1 FROM commercial_pre_start_fact_backfills WHERE id = 1").fetchone():
          raise WorkAuthorizationConsumptionConflict(
            "pre_start_fact_backfill has already been recorded"
          )
        for row in connection.execute("SELECT authorization_json, updated_at FROM commercial_turn_authority_bindings"):
          if (
            _backfill_datetime(row["updated_at"]) <= cutoff_utc
            or int(json.loads(row["authorization_json"])["issued_at"]) <= cutoff_epoch
          ):
            raise WorkAuthorizationConsumptionConflict(
              "cannot backfill pre-start facts: store holds bound turn authority dated before cutoff; "
              "the backfill does not apply here; do not deploy this revision on this host until that is resolved",
            )
        for row in connection.execute("""
          SELECT issued_at, attached_at FROM commercial_work_authorization_consumptions
          WHERE billing_mode = 'metered'
        """):
          if int(row["issued_at"]) <= cutoff_epoch or _backfill_datetime(row["attached_at"]) <= cutoff_utc:
            raise WorkAuthorizationConsumptionConflict(
              "cannot backfill pre-start facts: store holds metered work authorization dated before cutoff; "
              "the backfill does not apply here; do not deploy this revision on this host until that is resolved",
            )
        for row in connection.execute("SELECT recorded_at FROM commercial_run_start_facts WHERE billing_mode = 'metered'"):
          if _backfill_datetime(row["recorded_at"]) <= cutoff_utc:
            raise WorkAuthorizationConsumptionConflict(
              "cannot backfill pre-start facts: store holds metered start fact dated before cutoff; "
              "the backfill does not apply here; do not deploy this revision on this host until that is resolved",
            )
        now_iso = self._trusted_now()[1]
        counts = {"turn": 0, "runner": 0, "autonomous_run": 0}
        for (kind, scope_id), session_id in candidates.items():
          existing = connection.execute("""
            SELECT billing_mode FROM commercial_run_start_facts WHERE scope_kind = ? AND scope_id = ?
          """, (kind, scope_id)).fetchone()
          if existing is not None:
            if existing["billing_mode"] != "unmetered":
              raise WorkAuthorizationConsumptionConflict(
                f"start billing_mode conflict for {kind}:{scope_id}"
              )
            continue
          connection.execute("""
            INSERT INTO commercial_run_start_facts
              (scope_kind, scope_id, billing_mode, basis, cutoff_at, session_id, recorded_at)
            VALUES (?, ?, 'unmetered', 'pre_start_fact_backfill', ?, ?, ?)
          """, (kind, scope_id, cutoff_iso, session_id, now_iso))
          counts[kind] += 1
        record = PreStartFactBackfillRecord(
          basis="pre_start_fact_backfill", risk_no_issuer_record_sha=risk_no_issuer_record_sha,
          cutoff_at=cutoff_iso, cutoff_epoch=cutoff_epoch, recorded_at=now_iso,
          backfilled_turns=counts["turn"], backfilled_runners=counts["runner"],
          backfilled_autonomous_runs=counts["autonomous_run"],
          risk_metered_authorizations=risk_metered_authorizations,
        )
        connection.execute("""
          INSERT INTO commercial_pre_start_fact_backfills
            (id, basis, risk_no_issuer_record_sha, cutoff_at, cutoff_epoch, recorded_at,
             backfilled_turns, backfilled_runners, backfilled_autonomous_runs, risk_metered_authorizations)
          VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, tuple(asdict(record).values()))
        connection.commit()
      except BaseException:
        connection.rollback()
        raise
    self._secure_database_files()
    return record

  def bind_turn_authority(
    self, *, turn_id: str, job_id: str | None, session_id: str,
    work_start: CommercialWorkStartContext, owner_runner_id: str | None = None,
  ) -> CommercialTurnAuthorityRef | None:
    authorization = work_start.authorization
    if authorization.billing_mode != "metered" or authorization.reservation_id is None:
      return None
    ledger = work_start.spend_ledger
    if ledger is None:
      raise WorkAuthorizationConsumptionError("turn authority spend ledger is missing")
    usable_until = work_start.usable_until
    if usable_until is None:
      raise WorkAuthorizationConsumptionError("turn authority deadline is missing")
    claim_json = _serialize_verified(work_start.claim)
    authorization_json = _serialize_verified(authorization)
    with self._connect() as connection:
      connection.execute("BEGIN IMMEDIATE")
      existing = connection.execute(
        "SELECT * FROM commercial_turn_authority_bindings WHERE turn_id = ?", (turn_id,),
      ).fetchone()
      if existing is not None and existing["authorization_id"] != str(authorization.authorization_id):
        raise WorkAuthorizationConsumptionConflict("turn_id is already bound to a different work authorization")
      spent = max(existing["spent_microusd"] if existing is not None else 0, ledger.spent_microusd)
      owner_runner_id = owner_runner_id or (existing["owner_runner_id"] if existing is not None else None)
      self._record_start_billing_mode(
        connection, scope_kind="turn", scope_id=turn_id,
        billing_mode="metered", session_id=session_id,
      )
      if owner_runner_id:
        self._record_start_billing_mode(
          connection, scope_kind="runner", scope_id=owner_runner_id,
          billing_mode="metered", session_id=session_id,
        )
      connection.execute("""
        INSERT INTO commercial_turn_authority_bindings
          (turn_id, owner_runner_id, job_id, session_id, authorization_id,
           claim_json, authorization_json, spent_microusd, usable_until, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(turn_id) DO UPDATE SET
          owner_runner_id=excluded.owner_runner_id, job_id=excluded.job_id,
          authorization_json=excluded.authorization_json, claim_json=excluded.claim_json,
          spent_microusd=MAX(spent_microusd, excluded.spent_microusd),
          usable_until=excluded.usable_until, updated_at=excluded.updated_at
      """, (
        turn_id, owner_runner_id, job_id, session_id, str(authorization.authorization_id),
        claim_json, authorization_json, spent, usable_until, self._trusted_now()[1],
      ))
      connection.commit()
    ledger.attach_spend_persister(
      lambda spent: self.update_turn_spent_microusd(turn_id=turn_id, spent_microusd=spent)
    )
    self.update_turn_spent_microusd(turn_id=turn_id, spent_microusd=ledger.spent_microusd)
    stored = self.get_turn_authority(turn_id)
    if stored is None:
      raise WorkAuthorizationConsumptionError("turn authority binding is unavailable")
    return stored[0]

  def bind_turn_runner(self, *, turn_id: str, owner_runner_id: str) -> None:
    with self._connect() as connection:
      connection.execute("BEGIN IMMEDIATE")
      self._record_start_billing_mode(
        connection, scope_kind="runner", scope_id=owner_runner_id,
        billing_mode="metered",
      )
      connection.execute("""
        UPDATE commercial_turn_authority_bindings SET owner_runner_id = ?, updated_at = ?
        WHERE turn_id = ?
      """, (owner_runner_id, self._trusted_now()[1], turn_id))
      connection.commit()

  def update_turn_spent_microusd(self, *, turn_id: str, spent_microusd: int) -> None:
    if type(spent_microusd) is not int or spent_microusd < 0:
      raise WorkAuthorizationConsumptionError("turn authority spend is invalid")
    with self._connect() as connection:
      connection.execute("""
        UPDATE commercial_turn_authority_bindings
        SET spent_microusd = MAX(spent_microusd, ?), updated_at = ? WHERE turn_id = ?
      """, (spent_microusd, self._trusted_now()[1], turn_id))

  def update_turn_usable_until(self, *, turn_id: str, usable_until: int) -> None:
    with self._connect() as connection:
      connection.execute("""
        UPDATE commercial_turn_authority_bindings SET usable_until = ?, updated_at = ?
        WHERE turn_id = ?
      """, (int(usable_until), self._trusted_now()[1], turn_id))

  def get_turn_authority(
    self, turn_id: str,
  ) -> tuple[CommercialTurnAuthorityRef, CommercialWorkStartContext] | None:
    with self._connect() as connection:
      row = connection.execute(
        "SELECT * FROM commercial_turn_authority_bindings WHERE turn_id = ?",
        (turn_id,),
      ).fetchone()
    if row is None:
      return None
    try:
      authorization = _deserialize_authorization(row["authorization_json"])
      claim = _deserialize_claim(row["claim_json"])
      record = self.get(UUID(row["authorization_id"]))
      if record is None or authorization.authorization_id != record.authorization_id:
        raise ValueError("turn authority consumption is missing or mismatched")
      if type(row["spent_microusd"]) is not int or row["spent_microusd"] < 0:
        raise ValueError("turn authority spend is invalid")
      if type(row["usable_until"]) is not int:
        raise ValueError("turn authority deadline is invalid")
    except (TypeError, ValueError, KeyError) as exc:
      raise WorkAuthorizationConsumptionError("stored turn authority is invalid") from exc
    if authorization.billing_mode != "metered" or authorization.reservation_id is None:
      raise WorkAuthorizationConsumptionError("turn authority is not metered")
    usable_until = int(row["usable_until"])
    context = CommercialWorkStartContext(
      claim=claim, authorization=authorization, consumption=record,
      usable_until=usable_until,
      spend_ledger=WorkStartSpendLedger(
        authorization_id=authorization.authorization_id,
        reserved_spend_microusd=authorization.reserved_spend_microusd,
        _spent_microusd=row["spent_microusd"],
      ),
    )
    ref = CommercialTurnAuthorityRef(
      turn_id=row["turn_id"], job_id=row["job_id"], session_id=row["session_id"],
      authorization_id=authorization.authorization_id,
      execution_context_id=authorization.execution_context_id,
      workflow_run_id=authorization.workflow_run_id,
      reservation_id=authorization.reservation_id,
      request_id=authorization.request_id, billing_mode="metered",
      usable_until=usable_until,
    )
    assert context.spend_ledger is not None
    context.spend_ledger.attach_spend_persister(
      lambda spent: self.update_turn_spent_microusd(turn_id=ref.turn_id, spent_microusd=spent)
    )
    return ref, context

  def get_turn_authority_by_runner(
    self, owner_runner_id: str,
  ) -> tuple[CommercialTurnAuthorityRef, CommercialWorkStartContext] | None:
    """owner_runner_id is UNIQUE (ix_commercial_turn_authority_runner), minted once per AgentRunner.run() as runner_<uuid>."""
    with self._connect() as connection:
      row = connection.execute("""
        SELECT turn_id FROM commercial_turn_authority_bindings
        WHERE owner_runner_id = ?
      """, (owner_runner_id,)).fetchone()
    return None if row is None else self.get_turn_authority(row["turn_id"])

  def health(self) -> dict[str, object]:
    with self._connect() as connection:
      integrity = connection.execute("PRAGMA quick_check").fetchone()[0]
      count = connection.execute(
        "SELECT COUNT(*) FROM commercial_work_authorization_consumptions"
      ).fetchone()[0]
      journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
      synchronous = connection.execute("PRAGMA synchronous").fetchone()[0]
      self._secure_database_files()
      secure_permissions = all(
        not path.exists() or stat.S_IMODE(path.stat().st_mode) == 0o600
        for path in (
          self.path,
          Path(str(self.path) + "-wal"),
          Path(str(self.path) + "-shm"),
        )
      ) if os.name == "posix" else True
    return {
      "ok": (
        integrity == "ok"
        and journal_mode.lower() == "wal"
        and synchronous >= 2
        and secure_permissions
      ),
      "integrity": integrity,
      "journal_mode": journal_mode.lower(),
      "synchronous": synchronous,
      "secure_permissions": secure_permissions,
      "consumption_count": count,
    }


def _rebuild_previous_table(
  connection: sqlite3.Connection,
  copied_columns: tuple[str, ...],
) -> None:
  """Rebuild a previous table in the caller's transaction, rows unchanged.

  The old table is renamed aside rather than the new one renamed in, because
  SQLite rewrites a renamed table's stored DDL with a quoted name, which the
  exact-DDL check in ``_migrate`` would then refuse.
  """
  previous_columns = ", ".join(copied_columns)
  for trigger in _TRIGGERS:
    trigger_name = trigger.split("TRIGGER IF NOT EXISTS ", 1)[1].split()[0]
    connection.execute(f"DROP TRIGGER IF EXISTS {trigger_name}")
  connection.execute(
    "ALTER TABLE commercial_work_authorization_consumptions "
    "RENAME TO commercial_work_authorization_consumptions_previous"
  )
  connection.execute(_TABLE_SQL)
  connection.execute(
    f"""
    INSERT INTO commercial_work_authorization_consumptions ({previous_columns})
    SELECT {previous_columns}
    FROM commercial_work_authorization_consumptions_previous
    """
  )
  connection.execute(
    "DROP TABLE commercial_work_authorization_consumptions_previous"
  )


def _content_sha256(authorization: VerifiedWorkAuthorization) -> str:
  payload = asdict(authorization)
  payload.pop("token_sha256")
  if authorization.schema_version < 4:
    # Pre-V4 content identities did not include the signed funding-route facts.
    payload.pop("credential_route")
    payload.pop("credential_owner_kind")
  if authorization.schema_version == 1:
    # V1 content identity predates later fields; keep existing rows' hashes.
    payload.pop("credential_principal", None)
    payload.pop("reserved_spend_microusd", None)
    payload.pop("model_key", None)
  encoded = json.dumps(
    payload,
    sort_keys=True,
    separators=(",", ":"),
    default=str,
  ).encode("utf-8")
  return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _values(
  authorization: VerifiedWorkAuthorization,
  content_sha256: str,
  attached_at: str,
) -> tuple[object, ...]:
  return (
    str(authorization.authorization_id), authorization.schema_version,
    authorization.token_sha256, content_sha256,
    authorization.key_id, authorization.environment,
    str(authorization.execution_context_id), str(authorization.workflow_run_id),
    str(authorization.workflow_attempt_group_id),
    authorization.workflow_attempt_number,
    str(authorization.retry_of_workflow_run_id)
    if authorization.retry_of_workflow_run_id else None,
    authorization.workflow_attempt_kind,
    authorization.primary_inference_observability,
    str(authorization.funding_route_id), authorization.provider,
    authorization.billing_mode,
    str(authorization.reservation_id) if authorization.reservation_id else None,
    authorization.operation, authorization.capability_id,
    authorization.request_id, authorization.session_id,
    authorization.issued_at, authorization.expires_at, attached_at,
    None,
    authorization.credential_principal,
    authorization.reserved_spend_microusd,
  )


def _record(row: sqlite3.Row) -> WorkAuthorizationConsumptionRecord:
  return WorkAuthorizationConsumptionRecord(
    authorization_id=UUID(row["authorization_id"]),
    schema_version=row["schema_version"],
    token_sha256=row["token_sha256"],
    content_sha256=row["content_sha256"],
    key_id=row["key_id"],
    environment=row["environment"],
    execution_context_id=UUID(row["execution_context_id"]),
    workflow_run_id=UUID(row["workflow_run_id"]),
    workflow_attempt_group_id=UUID(row["workflow_attempt_group_id"]),
    workflow_attempt_number=row["workflow_attempt_number"],
    retry_of_workflow_run_id=UUID(row["retry_of_workflow_run_id"])
    if row["retry_of_workflow_run_id"] else None,
    workflow_attempt_kind=row["workflow_attempt_kind"],
    primary_inference_observability=row["primary_inference_observability"],
    funding_route_id=UUID(row["funding_route_id"]),
    provider=row["provider"],
    billing_mode=row["billing_mode"],
    reservation_id=UUID(row["reservation_id"]) if row["reservation_id"] else None,
    operation=row["operation"],
    capability_id=row["capability_id"],
    request_id=row["request_id"],
    session_id=row["session_id"],
    issued_at=row["issued_at"],
    expires_at=row["expires_at"],
    attached_at=row["attached_at"],
    model_key=row["model_key"],
    credential_principal=row["credential_principal"],
    reserved_spend_microusd=row["reserved_spend_microusd"],
  )


def _backfill_datetime(value: object) -> datetime:
  if not isinstance(value, str):
    raise ValueError("backfill timestamp must be an ISO-8601 string")
  parsed = datetime.fromisoformat(value)
  if parsed.tzinfo is None or parsed.utcoffset() is None:
    raise ValueError("backfill timestamp must be timezone-aware")
  return parsed.astimezone(timezone.utc)


def _backfill_epoch(value: object) -> datetime:
  if type(value) not in (int, float) or not isinstance(value, (int, float)) or not math.isfinite(value):
    raise ValueError("timestamp must be a finite numeric epoch")
  return datetime.fromtimestamp(float(value), tz=timezone.utc)


def _backfill_datetime_or_epoch(value: object) -> datetime:
  if isinstance(value, str):
    return _backfill_datetime(value)
  return _backfill_epoch(value)


def _pre_start_fact_db_path(data_dir: str | Path) -> Path:
  configured = os.environ.get("COMMERCIAL_STATE_DIR", "").strip()
  state_root = (
    Path(configured).expanduser().absolute()
    if configured else Path(data_dir).expanduser().resolve() / "commercial"
  )
  return state_root / "commercial-work-authorizations.sqlite3"


def _validate_risk_metered_authorizations(value: int) -> None:
  if type(value) is not int:
    raise WorkAuthorizationConsumptionError(
      "--risk-metered-authorizations requires an exact integer count from Risk (deploy/README.md)"
    )
  if value != 0:
    raise WorkAuthorizationConsumptionConflict(
      f"cannot backfill pre-start facts: Risk production metered work-start authorizations count is nonzero ({value}); "
      "the backfill does not apply here; do not deploy this revision on this host until that is resolved"
    )


def _strict_integer(value: str) -> int:
  digits = value[1:] if value.startswith(("-", "+")) else value
  if not digits or not digits.isascii() or not digits.isdigit():
    raise argparse.ArgumentTypeError(
      "--risk-metered-authorizations requires an exact integer count from Risk (deploy/README.md)"
    )
  return int(value)


def is_commercial_gateway_enabled(raw: str | None) -> bool:
  """Interpret the commercial work-authorization switch consistently at every entry."""
  return str(raw or "").strip().lower() in {"1", "true", "yes", "on"}


def _require_commercial_gateway_enabled(environ: Mapping[str, str] | None = None) -> None:
  env = os.environ if environ is None else environ
  if not is_commercial_gateway_enabled(env.get("COMMERCIAL_GATEWAY_ENABLED")):
    raise WorkAuthorizationConsumptionError(
      "commercial pre-start-fact backfill requires COMMERCIAL_GATEWAY_ENABLED=true in the target runtime "
      "environment; do not freeze a cutoff while work authorization is off"
    )


def _require_unplaced_start_fact_reader(data_dir: str | os.PathLike[str] | None = None) -> None:
  if str(os.environ.get("HANK_PLACEMENT_OWNER") or "").strip() == "edge":
    raise WorkAuthorizationConsumptionError(
      "edge health unit (HANK_PLACEMENT_OWNER=edge) runs no agents and reads no start-fact store"
    )
  if data_dir is not None:
    raw_root = Path(data_dir).expanduser()
    try:
      placement_owner = read_shared_tier_data_dir_marker(raw_root)
    except (ValueError, OSError) as exc:
      raise WorkAuthorizationConsumptionError(f"invalid placement-owner marker under {raw_root}: {exc}") from exc
    if placement_owner == "edge":
      raise WorkAuthorizationConsumptionError(
        f"target data-dir {raw_root} belongs to the edge health unit "
        "(gateway/placement-owner.json='edge'), which runs no agents and reads no start-fact store"
      )
    resolved_root = raw_root.resolve(strict=False)
    if os.path.lexists(runtime_placement_db_path(raw_root)) or os.path.lexists(runtime_placement_db_path(resolved_root)):
      raise WorkAuthorizationConsumptionError(
        f"target data-dir {raw_root} is a placement host root ({RUNTIME_PLACEMENT_DB_FILENAME} present); "
        "use --topology placed-local --placement-root"
      )
    if resolved_root.name == "user-data" and os.path.lexists(runtime_placement_db_path(resolved_root.parent.parent)):
      raise WorkAuthorizationConsumptionError(
        f"target data-dir {raw_root} is a placed runtime user-data directory under placement root "
        f"{resolved_root.parent.parent}; use --topology placed-local --placement-root"
      )
    if (
      resolved_root.name == "data" and resolved_root.parent.name == "agent_gateway"
      and os.path.lexists(runtime_placement_db_path(resolved_root.parent.parent / "user-runtimes"))
    ):
      raise WorkAuthorizationConsumptionError(
        f"target data-dir {raw_root} is the shared-tier edge data directory alongside placement root "
        f"{resolved_root.parent.parent / 'user-runtimes'} "
        "(pre-marker stopped-window backstop before gateway/placement-owner.json is written; "
        "edge runs no agents and reads no start-fact store)"
      )


def discover_and_backfill_pre_start_facts(
  *, data_dir: str | Path, db: str | Path | None = None,
  cutoff_at: datetime | None = None, risk_no_issuer_record_sha: str = "eaeb74158",
  risk_metered_authorizations: int | None = None,
  if_absent: bool = False,
) -> PreStartFactBackfillRecord:
  _require_commercial_gateway_enabled()
  _require_unplaced_start_fact_reader(data_dir)
  if risk_metered_authorizations is not None:
    _validate_risk_metered_authorizations(risk_metered_authorizations)
  root = Path(data_dir).expanduser()
  store = WorkAuthorizationConsumptionStore(db or _pre_start_fact_db_path(root))
  if if_absent:
    existing = store.get_pre_start_fact_backfill()
    if existing is not None:
      return existing
  if risk_metered_authorizations is None:
    raise WorkAuthorizationConsumptionError(
      "risk_metered_authorizations count is required: take the count on Risk (deploy/README.md) "
      "and pass it (--risk-metered-authorizations)"
    )
  approvals = [
    root / "gateway/approvals.sqlite3", root / "approvals.sqlite3",
    *root.glob("gateway/desks/*/approvals.sqlite3"),
    *root.glob("users/*/gateway/approvals.sqlite3"),
  ]
  configured_approvals = os.environ.get("GATEWAY_APPROVAL_DB_PATH", "").strip()
  if configured_approvals:
    approvals.append(Path(configured_approvals).expanduser())
  autonomous = [
    root / "gateway/autonomous-runs.sqlite3", root / "autonomous/autonomous-runs.sqlite3",
    root / "logs/autonomous/autonomous-runs.sqlite3",
    *root.glob("gateway/desks/*/autonomous-runs.sqlite3"),
    *root.glob("users/*/gateway/autonomous-runs.sqlite3"),
  ]
  from .artifact_paths import autonomous_log_dir
  configured_autonomous = autonomous_log_dir()
  if configured_autonomous is not None:
    autonomous.append(configured_autonomous / "autonomous-runs.sqlite3")
  sessions = [
    root / "sessions", root / "gateway/sessions", root / "agent-sessions",
    *root.glob("users/*/sessions"), *root.glob("users/*/gateway/sessions"),
  ]
  for name in ("AGENT_SESSION_LOG_BASE_DIR", "AGENT_SESSION_LOG_DIR"):
    configured_sessions = os.environ.get(name, "").strip()
    if configured_sessions:
      sessions.append(Path(configured_sessions).expanduser())
  return store.backfill_pre_deploy_unmetered_start_facts(
    cutoff_at=cutoff_at or datetime.now(timezone.utc),
    approval_db_paths=[path for path in approvals if path.exists() or path.is_symlink()],
    autonomous_run_db_paths=[path for path in autonomous if path.exists() or path.is_symlink()],
    session_log_roots=[path for path in sessions if path.exists() or path.is_symlink()],
    risk_no_issuer_record_sha=risk_no_issuer_record_sha,
    risk_metered_authorizations=risk_metered_authorizations,
  )


def backfill_placed_local_pre_start_facts(
  *, placement_root: str | Path, cutoff_at: datetime | None = None,
  risk_no_issuer_record_sha: str = "eaeb74158",
  risk_metered_authorizations: int | None = None, if_absent: bool = False,
) -> list[dict[str, Any]]:
  """Backfill each stopped local placement independently from its owned inputs."""
  _require_commercial_gateway_enabled()
  if risk_metered_authorizations is not None:
    _validate_risk_metered_authorizations(risk_metered_authorizations)
  supplied_root = Path(placement_root).expanduser()
  root = supplied_root.resolve()
  if supplied_root.is_symlink() or not root.is_dir():
    raise WorkAuthorizationConsumptionError(f"{supplied_root}: placement root must be an existing non-symlink directory")
  cutoff = cutoff_at or datetime.now(timezone.utc)
  if cutoff.tzinfo is None or cutoff.utcoffset() is None:
    raise WorkAuthorizationConsumptionError("backfill cutoff_at must be timezone-aware")
  cutoff_utc = cutoff.astimezone(timezone.utc)
  if not isinstance(risk_no_issuer_record_sha, str) or not risk_no_issuer_record_sha.strip():
    raise WorkAuthorizationConsumptionError("backfill Risk record SHA must be non-blank")
  storage_ids: set[str] = set()
  placements_db = runtime_placement_db_path(root)
  try:
    if placements_db.is_symlink():
      raise WorkAuthorizationConsumptionError(f"{placements_db}: placement registry must not be a symlink")
    if placements_db.is_file():
      # RuntimePlacementStore.__init__ migrates; the stopped-window census is read-only.
      connection = sqlite3.connect(placements_db.as_uri() + "?mode=ro", uri=True)
      try:
        has_meta = connection.execute(
          "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'runtime_host_meta'",
        ).fetchone()
        row = (
          connection.execute("SELECT placement_kind FROM runtime_host_meta WHERE singleton = 1").fetchone()
          if has_meta is not None else None
        )
        if row is None:
          raise WorkAuthorizationConsumptionError(
            f"{root}: placement registry {placements_db} has no recorded placement_kind; "
            "start user_runtime_router on this revision with its --backend once to stamp it before backfilling"
          )
        if row[0] != "local":
          raise WorkAuthorizationConsumptionError(
            f"{root}: placement root belongs to backend {row[0]!r}, not 'local'; "
            "placed-agentcore commercial state reader is not yet wired"
          )
        for storage_id, backend in connection.execute("SELECT storage_id, backend FROM runtime_placements"):
          if backend != LOCAL_PLACEMENT_ROW_BACKEND:
            raise WorkAuthorizationConsumptionError(
              f"{root}: placement registry records backend={backend!r} for storage_id {storage_id}, "
              f"not {LOCAL_PLACEMENT_ROW_BACKEND!r}; "
              "placed-agentcore commercial state reader is not yet wired"
            )
          identity = parse_storage_identity(storage_id)
          if identity.form != "numeric":
            raise WorkAuthorizationConsumptionError(f"storage_id {storage_id}: placed storage identity must be numeric")
          storage_ids.add(identity.storage_id)
      finally:
        connection.close()
    for entry in sorted(root.iterdir(), key=lambda path: path.name):
      try:
        identity = parse_storage_identity(entry.name)
      except ValueError:
        # Non-storage control entries do not identify a placed runtime.
        continue
      if identity.form != "numeric":
        continue
      storage_id = identity.storage_id
      if entry.is_symlink() or not entry.is_dir():
        raise WorkAuthorizationConsumptionError(f"storage_id {storage_id}: {entry} must be a non-symlink directory")
      bundle_path = runtime_credential_files(entry).bundle
      if bundle_path.is_symlink():
        raise WorkAuthorizationConsumptionError(f"storage_id {storage_id}: {bundle_path} must not be a symlink")
      if bundle_path.is_file():
        try:
          raw_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
          if not isinstance(raw_bundle, dict):
            raise ValueError("bundle must be a JSON object")
          parsed_bundle = bundle_from_json(raw_bundle)
        except (UnicodeError, ValueError) as exc:
          raise WorkAuthorizationConsumptionError(
            f"storage_id {storage_id}: invalid bundle {bundle_path} ({exc})",
          ) from exc
        if parsed_bundle.placement != "local":
          raise WorkAuthorizationConsumptionError(
            f"storage_id {storage_id}: bundle {bundle_path} records placement={parsed_bundle.placement!r}, not 'local'; "
            "placed-agentcore commercial state reader is not yet wired"
          )
      storage_ids.add(storage_id)
  except WorkAuthorizationConsumptionError:
    raise
  except (OSError, sqlite3.Error, ValueError) as exc:
    raise WorkAuthorizationConsumptionError(f"{root}: invalid placement census ({exc})") from exc

  results: list[dict[str, Any]] = []
  for storage_id in sorted(storage_ids):
    try:
      legacy_commercial = root / storage_id / "commercial"
      if legacy_commercial.exists() or legacy_commercial.is_symlink():
        raise WorkAuthorizationConsumptionError(
          f"storage_id {storage_id}: legacy un-openable commercial path {legacy_commercial} exists; nothing is migrated"
        )
      target_db = shared_commercial_state_dir(root, storage_id) / "commercial-work-authorizations.sqlite3"
      if if_absent and target_db.is_file():
        existing = WorkAuthorizationConsumptionStore.read_pre_start_fact_backfill(target_db)
        if existing is not None:
          results.append({"storage_id": storage_id, "status": "already_recorded", "cutoff_at": existing.cutoff_at})
          continue
      if risk_metered_authorizations is None:
        raise WorkAuthorizationConsumptionError(
          "risk_metered_authorizations count is required: take the count on Risk (deploy/README.md) "
          "and pass it (--risk-metered-authorizations)"
        )
      user_data_dir = root / storage_id / "user-data"
      approval_db = placed_approval_ledger_path(root, storage_id)
      _, desk_gw = desk_gateway_state(user_data_dir, storage_id)
      autonomous_db = desk_gw["HANK_AUTONOMOUS_RUNS_DB_PATH"]
      if user_data_dir.is_dir():
        session_log_roots = [
          Path(runtime_state_environment(user_data_dir, storage_id)["AGENT_SESSION_LOG_BASE_DIR"])
        ]
      else:
        session_log_roots = []
      if not target_db.exists():
        # Validate before store construction, which creates directories and migrates SQLite.
        WorkAuthorizationConsumptionStore.collect_pre_start_fact_candidates(
          cutoff_utc=cutoff_utc, approval_db_paths=[approval_db],
          autonomous_run_db_paths=[autonomous_db], session_log_roots=session_log_roots,
        )
      record = WorkAuthorizationConsumptionStore(target_db).backfill_pre_deploy_unmetered_start_facts(
        cutoff_at=cutoff_utc, risk_metered_authorizations=risk_metered_authorizations,
        risk_no_issuer_record_sha=risk_no_issuer_record_sha,
        approval_db_paths=[approval_db], autonomous_run_db_paths=[autonomous_db],
        session_log_roots=session_log_roots,
      )
      results.append({"storage_id": storage_id, "status": "recorded", **asdict(record)})
    except (WorkAuthorizationConsumptionError, WorkAuthorizationConsumptionConflict) as exc:
      results.append({"storage_id": storage_id, "status": "refused", "error": str(exc)})
  return results


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Record a stopped-window commercial start-fact backfill.")
  commands = parser.add_subparsers(dest="command", required=True)
  backfill = commands.add_parser("backfill-pre-start-facts")
  backfill.add_argument("--topology", choices=("unplaced", "placed-local", "placed-agentcore"))
  roots = backfill.add_mutually_exclusive_group()
  roots.add_argument("--data-dir")
  roots.add_argument("--placement-root")
  backfill.add_argument("--db")
  backfill.add_argument("--cutoff", type=_backfill_datetime)
  backfill.add_argument("--risk-record-sha", default="eaeb74158")
  backfill.add_argument("--risk-metered-authorizations", type=_strict_integer)
  backfill.add_argument("--if-absent", action="store_true")
  args = parser.parse_args(argv)
  topology = args.topology or ("unplaced" if args.data_dir else "placed-local" if args.placement_root else None)
  if topology is None:
    backfill.error("--topology or a matching --data-dir / --placement-root is required")
  if topology == "unplaced" and not args.data_dir:
    backfill.error("--topology unplaced requires --data-dir")
  if topology == "placed-local" and not args.placement_root:
    backfill.error("--topology placed-local requires --placement-root")
  if topology != "unplaced" and (args.data_dir or args.db):
    backfill.error("--data-dir and --db apply only to --topology unplaced")
  if topology == "unplaced" and args.placement_root:
    backfill.error("--placement-root applies only to placed topologies")
  try:
    _require_commercial_gateway_enabled()
    if topology == "placed-agentcore":
      raise WorkAuthorizationConsumptionError(
        "placed-agentcore commercial state reader is not yet wired; do not backfill until shared-tier commercial egress exists"
      )
    if topology == "placed-local":
      results = backfill_placed_local_pre_start_facts(
        placement_root=args.placement_root, cutoff_at=args.cutoff,
        risk_no_issuer_record_sha=args.risk_record_sha,
        risk_metered_authorizations=args.risk_metered_authorizations, if_absent=args.if_absent,
      )
      refused = [result for result in results if result["status"] == "refused"]
      for result in refused:
        print(f"storage_id {result['storage_id']}: {result['error']}", file=sys.stderr)
      print(json.dumps({
        "topology": "placed-local", "status": "partial_refusal" if refused else "ok", "results": results,
      }))
      return 1 if refused else 0
    _require_unplaced_start_fact_reader(args.data_dir)
    if args.risk_metered_authorizations is not None:
      _validate_risk_metered_authorizations(args.risk_metered_authorizations)
    db = Path(args.db) if args.db else _pre_start_fact_db_path(args.data_dir)
    if args.if_absent and db.is_file():
      existing = WorkAuthorizationConsumptionStore.read_pre_start_fact_backfill(db)
      if existing is not None:
        print(json.dumps({"status": "already_recorded", "cutoff_at": existing.cutoff_at}))
        return 0
    record = discover_and_backfill_pre_start_facts(
      data_dir=args.data_dir, db=db, cutoff_at=args.cutoff,
      risk_no_issuer_record_sha=args.risk_record_sha,
      risk_metered_authorizations=args.risk_metered_authorizations,
      if_absent=args.if_absent,
    )
  except WorkAuthorizationConsumptionError as exc:
    print(exc, file=sys.stderr)
    return 1
  print(json.dumps({"status": "recorded", **asdict(record)}))
  return 0


__all__ = [
  "PreStartFactBackfillRecord",
  "discover_and_backfill_pre_start_facts",
  "backfill_placed_local_pre_start_facts",
  "is_commercial_gateway_enabled",
  "WorkAuthorizationAlreadyAttached",
  "WorkAuthorizationConsumptionConflict",
  "WorkAuthorizationConsumptionError",
  "WorkAuthorizationConsumptionRecord",
  "WorkAuthorizationConsumptionStore",
]


if __name__ == "__main__":
  raise SystemExit(main())
