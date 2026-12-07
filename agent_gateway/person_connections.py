"""A person's connections, the approval owner's own record of who may decide from where.

Form C (docs/design/a-person-connects-a-channel-and-keys-carry-no-holder-word-2026-11-12.md
sections 3.2-3.3): a person signed in to the web app asks to connect a channel; the keeper
mints a one-time code bound to that person and channel; the person sends the code from the
channel itself, and the redemption makes a ``person_connections`` row. The record is
deployment-wide at the keeper, keyed by the person's Risk user id, not per placement
storage (docs/queue/connection-ceremony-routes-at-the-approval-owner.md, "Decisions taken
at filing"). One body of rules serves both shapes:

* the keeper (``ConnectionRecordStore``), its own SQLite file beside the per-storage
  ledgers, opened by ``api/runtime_approval_service.RuntimeApprovalService``;
* a gateway with no keeper (``SQLiteApprovalStore``), the same tables in its own database.

This module imports nothing from the approval store or the remote contract: both import it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, get_args

ConnectionChannel = Literal["telegram", "discord", "excel", "cli"]
ConnectionLevel = Literal["decides", "deny_only"]
CONNECTION_CHANNELS: frozenset[str] = frozenset(get_args(ConnectionChannel))
CONNECTION_LEVELS: frozenset[str] = frozenset(get_args(ConnectionLevel))
DEFAULT_CONNECTION_LEVEL: ConnectionLevel = "decides"

CONNECTION_CODE_TTL_SECONDS = 600
MAX_OPEN_CONNECTION_CODES = 5
# 128 bits of base32 is 26 characters (the last carries 3 bits of padding).
CONNECTION_CODE_LENGTH = 26
# 128 bits from the system CSPRNG as 32 lowercase hex characters.
TERMINAL_CREDENTIAL_LENGTH = 32

PersonConnectionErrorCode = Literal[
  "too_many_open_codes",
  "unknown_connection",
  "unknown_code",
  "code_expired",
  "code_consumed",
  "code_wrong_channel",
  "code_wrong_person",
  "already_connected",
  "connection_not_live",
  "connection_level_refused",
  "connection_requires_signed_in_person",
]


class PersonConnectionError(ValueError):
  """A refusal of the connection record, by code. Crosses the approval remote as its own body.

  The message is the code alone: no request value (a code, a subject, an id) is ever echoed.
  """

  def __init__(self, code: PersonConnectionErrorCode) -> None:
    self.code = code
    super().__init__(f"person connection: {code}")


@dataclass(frozen=True, kw_only=True)
class PersonConnection:
  """One connection as the person sees it. The platform subject is never part of it."""

  connection_id: str
  channel: ConnectionChannel
  subject_display: str
  level: ConnectionLevel
  created_at: datetime
  revoked_at: datetime | None = None


@dataclass(frozen=True, kw_only=True)
class OpenConnectionCode:
  """An unexpired, unconsumed code as a list shows it: never the code."""

  channel: ConnectionChannel
  level: ConnectionLevel
  expires_at: datetime


@dataclass(frozen=True, kw_only=True)
class ConnectionList:
  connections: tuple[PersonConnection, ...]
  open_codes: tuple[OpenConnectionCode, ...]


@dataclass(frozen=True, kw_only=True)
class MintedConnectionCode:
  """The only time the plaintext code exists at the keeper."""

  code: str
  channel: ConnectionChannel
  level: ConnectionLevel
  expires_at: datetime


PERSON_CONNECTIONS_SCHEMA = (
  """
  CREATE TABLE IF NOT EXISTS person_connections (
    connection_id TEXT PRIMARY KEY CHECK (length(connection_id) = 32),
    risk_user_id TEXT NOT NULL CHECK (length(risk_user_id) > 0),
    channel TEXT NOT NULL CHECK (channel IN ('telegram', 'discord', 'excel', 'cli')),
    subject TEXT NOT NULL CHECK (length(subject) > 0),
    subject_display TEXT NOT NULL CHECK (length(subject_display) > 0),
    level TEXT NOT NULL CHECK (level IN ('decides', 'deny_only')),
    created_at TEXT NOT NULL,
    created_by_session TEXT NOT NULL,
    revoked_at TEXT
  )
  """,
  # One platform account connects one Hank user while the connection is live.
  "CREATE UNIQUE INDEX IF NOT EXISTS idx_person_connections_live_subject "
  "ON person_connections(channel, subject) WHERE revoked_at IS NULL",
  "CREATE INDEX IF NOT EXISTS idx_person_connections_person "
  "ON person_connections(risk_user_id, created_at)",
  """
  CREATE TABLE IF NOT EXISTS connection_codes (
    code_sha256 TEXT PRIMARY KEY CHECK (length(code_sha256) = 64),
    risk_user_id TEXT NOT NULL CHECK (length(risk_user_id) > 0),
    channel TEXT NOT NULL CHECK (channel IN ('telegram', 'discord', 'excel', 'cli')),
    level TEXT NOT NULL CHECK (level IN ('decides', 'deny_only')),
    created_at TEXT NOT NULL,
    created_by_session TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    consumed_at TEXT
  )
  """,
  "CREATE INDEX IF NOT EXISTS idx_connection_codes_person "
  "ON connection_codes(risk_user_id, expires_at)",
)


def utc_now() -> datetime:
  return datetime.now(UTC)


def normalise_code(code: str) -> str:
  """A code as a person pastes it: case-insensitive, spaces and dashes ignored."""
  return code.upper().replace(" ", "").replace("-", "")


def hash_code(code: str) -> str:
  """The one stored form of a code: sha256 hex of its normal form."""
  return hashlib.sha256(normalise_code(code).encode("utf-8")).hexdigest()


def hash_session_id(session_id: str) -> str:
  """What a connection records of the web session that minted its code."""
  return hashlib.sha256(session_id.encode("utf-8")).hexdigest()


def new_connection_code() -> str:
  """128 bits from the system CSPRNG as 26 base32 characters."""
  return base64.b32encode(secrets.token_bytes(16)).decode("ascii").rstrip("=")


def new_terminal_credential() -> str:
  """128 bits from the system CSPRNG for a connected terminal, shown once and never stored raw."""
  return secrets.token_hex(16)


def hash_terminal_credential(credential: str) -> str:
  """The one stored form of a terminal's device credential (`person_connections.subject`)."""
  return hashlib.sha256(credential.strip().encode("utf-8")).hexdigest()


def _text(moment: datetime) -> str:
  # Fixed width, so the stored texts compare as the moments do.
  return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _moment(text: str) -> datetime:
  return datetime.fromisoformat(text)


def _require_text(name: str, value: object) -> str:
  if type(value) is not str or not value.strip():
    raise ValueError(f"person connection {name} must be a non-empty string")
  return value


def _require_channel(channel: object) -> ConnectionChannel:
  if channel not in CONNECTION_CHANNELS:
    raise ValueError("person connection channel is not telegram, discord, excel or cli")
  return channel  # type: ignore[return-value]


def _require_level(level: object) -> ConnectionLevel:
  if level not in CONNECTION_LEVELS:
    raise ValueError("person connection level is not decides or deny_only")
  return level  # type: ignore[return-value]


def _connection_from_row(row: sqlite3.Row) -> PersonConnection:
  return PersonConnection(
    connection_id=str(row["connection_id"]),
    channel=row["channel"],
    subject_display=str(row["subject_display"]),
    level=row["level"],
    created_at=_moment(row["created_at"]),
    revoked_at=None if row["revoked_at"] is None else _moment(row["revoked_at"]),
  )


@contextmanager
def _immediate(conn: sqlite3.Connection) -> Iterator[None]:
  """One write transaction on a connection in autocommit mode."""
  conn.execute("BEGIN IMMEDIATE")
  try:
    yield
  except BaseException:
    conn.rollback()
    raise
  conn.commit()


def ensure_schema(conn: sqlite3.Connection) -> None:
  for statement in PERSON_CONNECTIONS_SCHEMA:
    conn.execute(statement)


def code_mint(
  conn: sqlite3.Connection, *, risk_user_id: str, channel: str, level: str,
  created_by_session: str, now: datetime,
) -> MintedConnectionCode:
  """Mint a one-time code for the person and channel; refuse a sixth open one."""
  risk_user_id = _require_text("risk_user_id", risk_user_id)
  channel = _require_channel(channel)
  level = _require_level(level)
  created_by_session = _require_text("created_by_session", created_by_session)
  with _immediate(conn):
    open_codes = conn.execute(
      "SELECT COUNT(*) FROM connection_codes "
      "WHERE risk_user_id = ? AND consumed_at IS NULL AND expires_at > ?",
      (risk_user_id, _text(now)),
    ).fetchone()[0]
    if open_codes >= MAX_OPEN_CONNECTION_CODES:
      raise PersonConnectionError("too_many_open_codes")
    code = new_connection_code()
    # Whole seconds, stored as such: the mint's answer and every later list read one instant.
    expires_at = now.replace(microsecond=0) + timedelta(seconds=CONNECTION_CODE_TTL_SECONDS)
    conn.execute(
      "INSERT INTO connection_codes (code_sha256, risk_user_id, channel, level, created_at, "
      "created_by_session, expires_at, consumed_at) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
      (
        hash_code(code), risk_user_id, channel, level, _text(now), created_by_session,
        _text(expires_at),
      ),
    )
  return MintedConnectionCode(code=code, channel=channel, level=level, expires_at=expires_at)


def connection_list(
  conn: sqlite3.Connection, *, risk_user_id: str, now: datetime,
) -> ConnectionList:
  risk_user_id = _require_text("risk_user_id", risk_user_id)
  connections = tuple(
    _connection_from_row(row) for row in conn.execute(
      "SELECT * FROM person_connections WHERE risk_user_id = ? "
      "ORDER BY created_at, connection_id",
      (risk_user_id,),
    ).fetchall()
  )
  open_codes = tuple(
    OpenConnectionCode(
      channel=row["channel"], level=row["level"], expires_at=_moment(row["expires_at"]),
    )
    for row in conn.execute(
      "SELECT channel, level, expires_at FROM connection_codes "
      "WHERE risk_user_id = ? AND consumed_at IS NULL AND expires_at > ? "
      "ORDER BY expires_at, code_sha256",
      (risk_user_id, _text(now)),
    ).fetchall()
  )
  return ConnectionList(connections=connections, open_codes=open_codes)


def _live_row(
  conn: sqlite3.Connection, risk_user_id: str, connection_id: str,
) -> sqlite3.Row:
  """The person's own unrevoked connection, else ``unknown_connection``."""
  row = conn.execute(
    "SELECT * FROM person_connections "
    "WHERE connection_id = ? AND risk_user_id = ? AND revoked_at IS NULL",
    (connection_id, risk_user_id),
  ).fetchone()
  if row is None:
    raise PersonConnectionError("unknown_connection")
  return row


def connection_set_level(
  conn: sqlite3.Connection, *, risk_user_id: str, connection_id: str, level: str,
) -> PersonConnection:
  risk_user_id = _require_text("risk_user_id", risk_user_id)
  level = _require_level(level)
  with _immediate(conn):
    _live_row(conn, risk_user_id, connection_id)
    conn.execute(
      "UPDATE person_connections SET level = ? WHERE connection_id = ?",
      (level, connection_id),
    )
    row = conn.execute(
      "SELECT * FROM person_connections WHERE connection_id = ?", (connection_id,),
    ).fetchone()
  return _connection_from_row(row)


def connection_revoke(
  conn: sqlite3.Connection, *, risk_user_id: str, connection_id: str, now: datetime,
) -> PersonConnection:
  """Revoke the person's connection. A second revoke answers the first one's row."""
  risk_user_id = _require_text("risk_user_id", risk_user_id)
  with _immediate(conn):
    row = conn.execute(
      "SELECT * FROM person_connections WHERE connection_id = ? AND risk_user_id = ?",
      (connection_id, risk_user_id),
    ).fetchone()
    if row is None:
      raise PersonConnectionError("unknown_connection")
    if row["revoked_at"] is None:
      conn.execute(
        "UPDATE person_connections SET revoked_at = ? WHERE connection_id = ?",
        (_text(now), connection_id),
      )
      row = conn.execute(
        "SELECT * FROM person_connections WHERE connection_id = ?", (connection_id,),
      ).fetchone()
  return _connection_from_row(row)


def _redeem_code(
  conn: sqlite3.Connection, *, code: str, channel: str, subject: str, subject_display: str,
  now: datetime, expected_risk_user_id: str | None = None,
) -> PersonConnection:
  code = _require_text("code", code)
  channel = _require_channel(channel)
  subject = _require_text("subject", subject)
  subject_display = _require_text("subject_display", subject_display)
  if expected_risk_user_id is not None:
    expected_risk_user_id = _require_text("risk_user_id", expected_risk_user_id)
  refusal: PersonConnectionErrorCode | None = None
  connection: PersonConnection | None = None
  with _immediate(conn):
    row = conn.execute(
      "SELECT * FROM connection_codes WHERE code_sha256 = ?", (hash_code(code),),
    ).fetchone()
    if row is None:
      raise PersonConnectionError("unknown_code")
    spent = conn.execute(
      "UPDATE connection_codes SET consumed_at = ? "
      "WHERE code_sha256 = ? AND consumed_at IS NULL",
      (_text(now), row["code_sha256"]),
    ).rowcount == 1
    if not spent:
      refusal = "code_consumed"
    elif _moment(row["expires_at"]) <= now:
      refusal = "code_expired"
    elif row["channel"] != channel:
      refusal = "code_wrong_channel"
    elif expected_risk_user_id is not None and str(row["risk_user_id"]) != expected_risk_user_id:
      refusal = "code_wrong_person"
    elif conn.execute(
      "SELECT 1 FROM person_connections "
      "WHERE channel = ? AND subject = ? AND revoked_at IS NULL",
      (channel, subject),
    ).fetchone() is not None:
      refusal = "already_connected"
    else:
      connection_id = os.urandom(16).hex()
      conn.execute(
        "INSERT INTO person_connections (connection_id, risk_user_id, channel, subject, "
        "subject_display, level, created_at, created_by_session, revoked_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        (
          connection_id, row["risk_user_id"], channel, subject, subject_display,
          row["level"], _text(now), row["created_by_session"],
        ),
      )
      connection = _connection_from_row(conn.execute(
        "SELECT * FROM person_connections WHERE connection_id = ?", (connection_id,),
      ).fetchone())
  if refusal is not None:
    # The spend above is committed; the refusal carries no value of the request.
    raise PersonConnectionError(refusal)
  assert connection is not None
  return connection


def connection_redeem(
  conn: sqlite3.Connection, *, code: str, channel: str, subject: str, subject_display: str,
  now: datetime,
) -> PersonConnection:
  """Spend a code from its channel and make the connection for the code's person.

  A code that is found is spent in every refusal, so a wrong channel or a taken subject
  burns it: the person mints another. An unknown code spends nothing.
  """
  return _redeem_code(
    conn, code=code, channel=channel, subject=subject, subject_display=subject_display, now=now,
  )


def connection_redeem_for_person(
  conn: sqlite3.Connection, *, risk_user_id: str, code: str, channel: str, subject: str,
  subject_display: str, now: datetime,
) -> PersonConnection:
  """Spend a code on an already-authenticated channel (`cli`), requiring the code's person to match.

  A code minted by another person is spent and refused (`code_wrong_person`) so one user's
  authenticated channel session can never bind a code minted by someone else.
  """
  return _redeem_code(
    conn, code=code, channel=channel, subject=subject, subject_display=subject_display,
    now=now, expected_risk_user_id=risk_user_id,
  )


def connection_verify(
  conn: sqlite3.Connection, *, risk_user_id: str, channel: str, subject: str,
) -> PersonConnection | None:
  """Return the person's live connection for `(channel, subject)`, or None if absent or revoked."""
  risk_user_id = _require_text("risk_user_id", risk_user_id)
  channel = _require_channel(channel)
  subject = _require_text("subject", subject)
  row = conn.execute(
    "SELECT * FROM person_connections "
    "WHERE risk_user_id = ? AND channel = ? AND subject = ? AND revoked_at IS NULL",
    (risk_user_id, channel, subject),
  ).fetchone()
  return None if row is None else _connection_from_row(row)


def require_connection_admits(
  conn: sqlite3.Connection, *, risk_user_id: str, connection_id: str, approving: bool,
) -> None:
  """The decision-time check: the person's connection is live and its level admits the act.

  ``connection_not_live``: absent, another person's, or revoked, so an open session whose
  connection was revoked decides nothing more. ``connection_level_refused``: a
  ``deny_only`` connection may deny but never approve.
  """
  row = conn.execute(
    "SELECT level FROM person_connections "
    "WHERE connection_id = ? AND risk_user_id = ? AND revoked_at IS NULL",
    (connection_id, risk_user_id),
  ).fetchone()
  if row is None:
    raise PersonConnectionError("connection_not_live")
  if approving and row["level"] != "decides":
    raise PersonConnectionError("connection_level_refused")


PresenceOp = Literal["connection_code_mint", "connection_set_level", "connection_revoke"]
PRESENCE_OPS: frozenset[str] = frozenset(get_args(PresenceOp))
PRESENCE_GRANT_TTL_SECONDS = 30.0


PRESENCE_FIELD_KEYS: dict[str, tuple[str, ...]] = {
  "connection_code_mint": ("channel", "level"),
  "connection_set_level": ("connection_id", "level"),
  "connection_revoke": ("connection_id",),
}


def presence_fields(op: str, **given: object) -> dict[str, str] | None:
  """The fields of a request that a presence grant for `op` is bound to, or None if they are no request.

  The one builder for both sides: the router digests what the person's request says, and the keeper
  digests the target and arguments it is about to act on, so the two cannot drift. An absent
  `level` of a code mint is `decides`.
  """
  keys = PRESENCE_FIELD_KEYS.get(op)
  if keys is None or not set(given) <= set(keys):
    return None
  if op == "connection_code_mint":
    given = {"level": DEFAULT_CONNECTION_LEVEL, **given}
  fields: dict[str, str] = {}
  for key in keys:
    value = given.get(key)
    if type(value) is not str or not value:
      return None
    fields[key] = value
  if fields.get("channel", "telegram") not in CONNECTION_CHANNELS:
    return None
  if fields.get("level", "decides") not in CONNECTION_LEVELS:
    return None
  return fields


def presence_request_digest(op: str, **given: object) -> str | None:
  """The hex sha256 of the canonical JSON of the op's own fields; None for no valid request."""
  fields = presence_fields(op, **given)
  if fields is None:
    return None
  canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
  return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PresenceGrantStore:
  """The keeper's single-use proofs that a person is signed in at the web, in memory.

  A placed runtime holds its own credential, which proves nothing about the person: so the
  keeper takes no runtime's word for presence. The router, having verified a fresh web sign-in,
  mints a grant for one storage, one person and one operation; the keeper consumes it, atomically
  and once, before it mints a code, changes a level or revokes. A grant lasts 30 seconds and is
  lost with the process, which only asks the person to try again.
  """

  def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
    self._clock = clock
    self._lock = threading.Lock()
    # grant_id -> (storage_id, risk_user_id, op, expires, reauth_at). `reauth_at` is kept for the
    # later passkey operations; nothing reads it yet.
    self._grants: dict[str, tuple[str, str, str, str, float, int | None]] = {}

  def mint(
    self, storage_id: str, risk_user_id: str, operation: str, request_digest: str,
    reauth_at: int | None = None,
  ) -> str:
    if operation not in PRESENCE_OPS:
      raise ValueError("presence grant op is not connection_code_mint, connection_set_level or connection_revoke")
    storage_id = _require_text("storage_id", storage_id)
    risk_user_id = _require_text("risk_user_id", risk_user_id)
    request_digest = _require_text("request_digest", request_digest)
    grant_id = secrets.token_hex(16)
    now = self._clock()
    with self._lock:
      self._grants = {k: v for k, v in self._grants.items() if v[4] > now}
      self._grants[grant_id] = (storage_id, risk_user_id, operation, request_digest, now + PRESENCE_GRANT_TTL_SECONDS, reauth_at)
    return grant_id

  def consume(
    self, grant_id: object, *, storage_id: str, risk_user_id: str, operation: str,
    request_digest: str | None,
  ) -> None:
    """Spend the grant, or refuse. A grant presented for the wrong storage, person, operation or
    request (the digest of the exact target and arguments) is spent too, so a grant cannot be probed."""
    held = None
    if type(grant_id) is str:
      with self._lock:
        held = self._grants.pop(grant_id, None)
    if (
      held is None or held[4] <= self._clock() or request_digest is None
      or held[:4] != (storage_id, risk_user_id, operation, request_digest)
    ):
      raise PersonConnectionError("connection_requires_signed_in_person")


class ConnectionRecordStore:
  """The keeper's own file of connections, beside the per-storage ledgers.

  One lock serializes every call; each call opens its own connection, so the object is safe
  to use from the keeper's service loop and from a test thread alike.
  """

  def __init__(
    self, path: str | os.PathLike[str], *, clock: Callable[[], datetime] = utc_now,
  ) -> None:
    self.path = Path(os.path.abspath(os.fspath(path)))
    self._clock = clock
    self._lock = threading.Lock()
    self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
    with self._connect() as conn:
      ensure_schema(conn)

  @contextmanager
  def _connect(self) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
      conn.execute("PRAGMA journal_mode = WAL")
      yield conn
    finally:
      conn.close()

  def connection_code_mint(
    self, *, risk_user_id: str, channel: str, level: str, created_by_session: str,
  ) -> MintedConnectionCode:
    with self._lock, self._connect() as conn:
      return code_mint(
        conn, risk_user_id=risk_user_id, channel=channel, level=level,
        created_by_session=created_by_session, now=self._clock(),
      )

  def connection_list(self, *, risk_user_id: str) -> ConnectionList:
    with self._lock, self._connect() as conn:
      return connection_list(conn, risk_user_id=risk_user_id, now=self._clock())

  def connection_set_level(
    self, *, risk_user_id: str, connection_id: str, level: str,
  ) -> PersonConnection:
    with self._lock, self._connect() as conn:
      return connection_set_level(
        conn, risk_user_id=risk_user_id, connection_id=connection_id, level=level,
      )

  def connection_revoke(self, *, risk_user_id: str, connection_id: str) -> PersonConnection:
    with self._lock, self._connect() as conn:
      return connection_revoke(
        conn, risk_user_id=risk_user_id, connection_id=connection_id, now=self._clock(),
      )

  def connection_redeem(
    self, *, code: str, channel: str, subject: str, subject_display: str,
  ) -> PersonConnection:
    with self._lock, self._connect() as conn:
      return connection_redeem(
        conn, code=code, channel=channel, subject=subject,
        subject_display=subject_display, now=self._clock(),
      )

  def connection_redeem_for_person(
    self, *, risk_user_id: str, code: str, channel: str, subject: str, subject_display: str,
  ) -> PersonConnection:
    with self._lock, self._connect() as conn:
      return connection_redeem_for_person(
        conn, risk_user_id=risk_user_id, code=code, channel=channel, subject=subject,
        subject_display=subject_display, now=self._clock(),
      )

  def connection_verify(
    self, *, risk_user_id: str, channel: str, subject: str,
  ) -> PersonConnection | None:
    with self._lock, self._connect() as conn:
      return connection_verify(
        conn, risk_user_id=risk_user_id, channel=channel, subject=subject,
      )

  def require_connection_admits(
    self, *, risk_user_id: str, connection_id: str, approving: bool,
  ) -> None:
    with self._lock, self._connect() as conn:
      require_connection_admits(
        conn, risk_user_id=risk_user_id, connection_id=connection_id, approving=approving,
      )


__all__ = [
  "PRESENCE_FIELD_KEYS",
  "PRESENCE_OPS",
  "presence_fields",
  "presence_request_digest",
  "PRESENCE_GRANT_TTL_SECONDS",
  "PresenceOp",
  "PresenceGrantStore",
  "CONNECTION_CHANNELS",
  "CONNECTION_CODE_LENGTH",
  "CONNECTION_CODE_TTL_SECONDS",
  "CONNECTION_LEVELS",
  "DEFAULT_CONNECTION_LEVEL",
  "MAX_OPEN_CONNECTION_CODES",
  "PERSON_CONNECTIONS_SCHEMA",
  "TERMINAL_CREDENTIAL_LENGTH",
  "ConnectionChannel",
  "ConnectionLevel",
  "ConnectionList",
  "ConnectionRecordStore",
  "MintedConnectionCode",
  "OpenConnectionCode",
  "PersonConnection",
  "PersonConnectionError",
  "PersonConnectionErrorCode",
  "code_mint",
  "connection_list",
  "connection_redeem",
  "connection_redeem_for_person",
  "connection_revoke",
  "connection_set_level",
  "connection_verify",
  "ensure_schema",
  "hash_code",
  "hash_session_id",
  "hash_terminal_credential",
  "new_connection_code",
  "new_terminal_credential",
  "normalise_code",
  "require_connection_admits",
  "utc_now",
]
