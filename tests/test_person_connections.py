"""A person's connections at the approval owner: the record, the ceremony doors and the presence source.

Form C sections 3.2-3.3 and 8
(docs/design/a-person-connects-a-channel-and-keys-carry-no-holder-word-2026-11-12.md;
docs/queue/connection-ceremony-routes-at-the-approval-owner.md). The unplaced shape runs here:
the same tables in the gateway's own ledger. The keeper's own file is proven in
`tests/test_connection_record_keeper.py`.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Literal

import pytest
from fastapi.testclient import TestClient

from agent_gateway import approval_remote as approval_remote_module
from agent_gateway.approval_policy import ApprovalRequest, ApprovalVote
from agent_gateway.approval_remote import (
  OPERATION_METHODS,
  BoundApprovalRemoteClient,
  encode_operation_result,
  encode_remote_error,
  parse_remote_request,
)
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.approvals import (
  ApprovalActionError,
  approval_view_caller_kind,
  caller_kind_from_presence,
  require_decider_caller,
)
from agent_gateway.connection_ceremony import (
  CONNECTION_CREDENTIAL_HEADER,
  LOCAL_CREDENTIAL_CAVEAT,
)
from agent_gateway.person_connections import (
  ConnectionLevel,
  CONNECTION_CODE_TTL_SECONDS,
  MAX_OPEN_CONNECTION_CODES,
  PersonConnectionError,
  hash_code,
  hash_terminal_credential,
)
from agent_gateway.session import GatewaySession, SessionStore
from agent_gateway.server import GatewayServerConfig, create_gateway_app
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

from gateway_test_support.control_plane_identity import fake_identity_resolver
from gateway_test_support.signed_in_session import sign_in_session

API_KEY = "connection-ceremony-key"
CODES = "/api/approvals/connections/codes"
CONNECTIONS = "/api/approvals/connections"
_CODE_RE = re.compile(r"[A-Z2-7]{26}")
_START = datetime(2026, 11, 13, 12, 0, tzinfo=UTC)


class _Clock:
  def __init__(self) -> None:
    self.now = _START

  def __call__(self) -> int:
    return int(self.now.timestamp() * 1_000_000_000)

  def advance(self, seconds: float) -> None:
    self.now += timedelta(seconds=seconds)


def _store(tmp_path: Path, clock: _Clock | None = None) -> SQLiteApprovalStore:
  root = tmp_path / "ledger"
  root.mkdir(mode=0o700, exist_ok=True)
  os.chmod(root, 0o700)
  return SQLiteApprovalStore(root / "approvals.db", clock_ns=clock)


def _run(coro: Any) -> Any:
  return asyncio.run(coro)


def _mint(store: Any, person: str = "7", channel: str = "telegram", level: str = "decides") -> Any:
  return _run(store.connection_code_mint(
    tenant_storage_id=person, channel=channel, level=level,
    created_by_session=hashlib.sha256(b"web-session").hexdigest(),
  ))


def _redeem(
  store: Any, code: str, *, channel: str = "telegram", subject: str = "tg-1001",
  display: str = "@analyst",
) -> Any:
  return _run(store.connection_redeem(
    code=code, channel=channel, subject=subject, subject_display=display,
  ))


def _refused(call: Any) -> str:
  with pytest.raises(PersonConnectionError) as refusal:
    call()
  return refusal.value.code


def _rows(store: SQLiteApprovalStore, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
  conn = sqlite3.connect(store.path)
  conn.row_factory = sqlite3.Row
  try:
    return conn.execute(sql, params).fetchall()
  finally:
    conn.close()


# --- the codes ---------------------------------------------------------------------


def test_a_code_is_128_bits_of_base32_single_use_and_stored_only_hashed(tmp_path: Path) -> None:
  store = _store(tmp_path)
  minted = _mint(store)
  assert _CODE_RE.fullmatch(minted.code)
  assert (minted.channel, minted.level) == ("telegram", "decides")
  stored = _rows(store, "SELECT * FROM connection_codes")
  assert [row["code_sha256"] for row in stored] == [hashlib.sha256(minted.code.encode()).hexdigest()]
  assert stored[0]["consumed_at"] is None
  # The plaintext is nowhere in the ledger, its journal or its WAL.
  for suffix in ("", "-wal", "-journal"):
    path = Path(f"{store.path}{suffix}")
    if path.exists():
      assert minted.code.encode() not in path.read_bytes()
  connection = _redeem(store, minted.code)
  assert (connection.channel, connection.level, connection.subject_display) == (
    "telegram", "decides", "@analyst",
  )
  assert _refused(lambda: _redeem(store, minted.code, subject="tg-2002")) == "code_consumed"
  assert len(_run(store.connection_list(tenant_storage_id="7")).connections) == 1


def test_a_code_is_read_as_a_person_types_it(tmp_path: Path) -> None:
  store = _store(tmp_path)
  minted = _mint(store)
  spaced = " ".join(minted.code[i:i + 5] for i in range(0, 26, 5)).lower()
  dashed = spaced.replace(" ", "-")
  assert hash_code(spaced) == hash_code(dashed) == hash_code(minted.code)
  assert _redeem(store, dashed).subject_display == "@analyst"


def test_a_code_expires_ten_minutes_after_it_was_minted_and_is_spent_by_the_refusal(
  tmp_path: Path,
) -> None:
  clock = _Clock()
  store = _store(tmp_path, clock)
  minted = _mint(store)
  assert minted.expires_at == _START + timedelta(seconds=CONNECTION_CODE_TTL_SECONDS) == _START + timedelta(minutes=10)
  clock.advance(CONNECTION_CODE_TTL_SECONDS - 1)
  assert len(_run(store.connection_list(tenant_storage_id="7")).open_codes) == 1
  clock.advance(1)
  assert _run(store.connection_list(tenant_storage_id="7")).open_codes == ()
  assert _refused(lambda: _redeem(store, minted.code)) == "code_expired"
  assert _refused(lambda: _redeem(store, minted.code)) == "code_consumed"
  assert _run(store.connection_list(tenant_storage_id="7")).connections == ()


def test_a_sixth_open_code_is_refused_and_an_expired_or_spent_one_is_not_open(tmp_path: Path) -> None:
  clock = _Clock()
  store = _store(tmp_path, clock)
  codes = [_mint(store) for _ in range(MAX_OPEN_CONNECTION_CODES)]
  assert _refused(lambda: _mint(store)) == "too_many_open_codes"
  assert len(_rows(store, "SELECT 1 FROM connection_codes")) == MAX_OPEN_CONNECTION_CODES
  # Another person's codes are not this person's.
  _mint(store, person="8")
  # Spending one opens the room.
  _redeem(store, codes[0].code, subject="tg-1")
  _mint(store)
  assert _refused(lambda: _mint(store)) == "too_many_open_codes"
  # So does time.
  clock.advance(CONNECTION_CODE_TTL_SECONDS)
  _mint(store)


def test_a_code_for_one_channel_cannot_connect_another_and_is_spent_by_the_attempt(
  tmp_path: Path,
) -> None:
  store = _store(tmp_path)
  minted = _mint(store, channel="telegram")
  assert _refused(lambda: _redeem(store, minted.code, channel="discord")) == "code_wrong_channel"
  assert _refused(lambda: _redeem(store, minted.code, channel="telegram")) == "code_consumed"
  assert _run(store.connection_list(tenant_storage_id="7")).connections == ()


def test_an_unknown_code_is_refused_and_spends_nothing(tmp_path: Path) -> None:
  store = _store(tmp_path)
  minted = _mint(store)
  assert _refused(lambda: _redeem(store, "A" * 26)) == "unknown_code"
  assert _rows(store, "SELECT consumed_at FROM connection_codes")[0]["consumed_at"] is None
  assert _redeem(store, minted.code).channel == "telegram"


def test_a_redeemed_code_connects_the_codes_person_only(tmp_path: Path) -> None:
  store = _store(tmp_path)
  connection = _redeem(store, _mint(store, person="7").code)
  assert len(connection.connection_id) == 32
  assert [c.connection_id for c in _run(store.connection_list(tenant_storage_id="7")).connections] == [
    connection.connection_id,
  ]
  assert _run(store.connection_list(tenant_storage_id="8")).connections == ()
  # Another person can neither re-level nor revoke it, and it is unknown to them.
  assert _refused(lambda: _run(store.connection_set_level(
    tenant_storage_id="8", connection_id=connection.connection_id, level="deny_only",
  ))) == "unknown_connection"
  assert _refused(lambda: _run(store.connection_revoke(
    tenant_storage_id="8", connection_id=connection.connection_id,
  ))) == "unknown_connection"
  row = _rows(store, "SELECT * FROM person_connections")[0]
  assert (row["risk_user_id"], row["level"], row["revoked_at"]) == ("7", "decides", None)
  assert row["created_by_session"] == hashlib.sha256(b"web-session").hexdigest()


def test_a_second_live_connection_of_the_same_channel_and_subject_is_refused(tmp_path: Path) -> None:
  store = _store(tmp_path)
  first = _redeem(store, _mint(store, person="7").code, subject="tg-9")
  second_code = _mint(store, person="8")
  assert _refused(lambda: _redeem(store, second_code.code, subject="tg-9")) == "already_connected"
  assert _refused(lambda: _redeem(store, second_code.code, subject="tg-10")) == "code_consumed"
  assert _run(store.connection_list(tenant_storage_id="8")).connections == ()
  # The same subject on another channel is another connection.
  _redeem(store, _mint(store, person="8", channel="discord").code, channel="discord", subject="tg-9")
  # Once revoked, the subject connects again, to anyone.
  _run(store.connection_revoke(tenant_storage_id="7", connection_id=first.connection_id))
  again = _redeem(store, _mint(store, person="8").code, subject="tg-9")
  assert again.connection_id != first.connection_id


def test_a_list_names_connections_and_open_codes_and_never_a_code_or_a_subject(tmp_path: Path) -> None:
  store = _store(tmp_path)
  connection = _redeem(store, _mint(store).code, subject="tg-secret-subject")
  open_code = _mint(store, channel="cli", level="deny_only")
  listing = _run(store.connection_list(tenant_storage_id="7"))
  assert [c.connection_id for c in listing.connections] == [connection.connection_id]
  assert [(c.channel, c.level) for c in listing.open_codes] == [("cli", "deny_only")]
  rendered = repr(listing)
  assert open_code.code not in rendered
  assert "tg-secret-subject" not in rendered
  assert not hasattr(listing.connections[0], "subject")
  assert not hasattr(listing.open_codes[0], "code")


def test_a_level_changes_and_a_revoke_is_idempotent(tmp_path: Path) -> None:
  clock = _Clock()
  store = _store(tmp_path, clock)
  connection = _redeem(store, _mint(store).code)
  lowered = _run(store.connection_set_level(
    tenant_storage_id="7", connection_id=connection.connection_id, level="deny_only",
  ))
  assert lowered.level == "deny_only" and lowered.revoked_at is None
  revoked = _run(store.connection_revoke(tenant_storage_id="7", connection_id=connection.connection_id))
  assert revoked.revoked_at == _START
  clock.advance(60)
  again = _run(store.connection_revoke(tenant_storage_id="7", connection_id=connection.connection_id))
  assert again == revoked
  assert _refused(lambda: _run(store.connection_set_level(
    tenant_storage_id="7", connection_id=connection.connection_id, level="decides",
  ))) == "unknown_connection"
  assert _refused(lambda: _run(store.connection_revoke(
    tenant_storage_id="7", connection_id="0" * 32,
  ))) == "unknown_connection"


# --- the presence source ---------------------------------------------------------------


@pytest.mark.parametrize(
  ("signed_in_person", "level", "kind"),
  [
    (True, None, "human"),
    (True, "deny_only", "human"),
    (False, "decides", "human"),
    (False, "deny_only", "agent"),
    (False, None, "agent"),
  ],
)
def test_the_caller_kind_is_a_persons_exactly_when_presence_is_recorded(
  signed_in_person: bool, level: Any, kind: str,
) -> None:
  assert caller_kind_from_presence(signed_in_person=signed_in_person, connection_level=level) == kind


def _Session(connection_id: str | None, level: ConnectionLevel | None) -> GatewaySession:
  session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="u", owner_user_id="7")
  session.connection_id = connection_id
  session.connection_level = level
  return session


def test_a_deny_only_connection_is_admitted_by_name_for_a_denial_and_for_listing_only() -> None:
  deny_only = _Session("c" * 32, "deny_only")
  require_decider_caller("agent", deny_only, approved=False)
  with pytest.raises(ApprovalActionError) as approving:
    require_decider_caller("agent", deny_only, approved=True)
  assert approving.value.payload["code"] == "approval_requires_human_caller"
  # Its kind is still an agent's, and listing reads it as the person's for visibility alone.
  assert approval_view_caller_kind("agent", deny_only) == "human"
  # No connection, no admission; a kind the doors never classified stays unresolved.
  plain = _Session(None, None)
  with pytest.raises(ApprovalActionError):
    require_decider_caller("agent", plain, approved=False)
  assert approval_view_caller_kind("agent", plain) == "agent"
  # A level a session states without a proven connection admits nothing.
  with pytest.raises(ApprovalActionError):
    require_decider_caller("agent", _Session(None, "deny_only"), approved=False)
  with pytest.raises(ApprovalActionError) as unresolved:
    require_decider_caller(None, plain, approved=False)
  assert unresolved.value.payload["code"] == "caller_kind_unresolved"
  require_decider_caller("human", plain, approved=True)


# --- the decision-time check, at the vote and the setting write ------------------------------


def _ask(approval_id: str, *, user: str = "7") -> ApprovalRequest:
  return ApprovalRequest(
    approval_id=approval_id, tool_call_id=f"tool-{approval_id}", parent_approval_id=None,
    approval_chain_id=approval_id, request_id=f"run-{approval_id}",
    session_id=f"session-{approval_id}", run_id=f"run-{approval_id}", user_id=user,
    profile="analyst", channel="telegram", tool_name="memory_write", tool_class="state_write",
    tool_args_redacted={"ticker": "SGOV"}, args_hash=f"args-{approval_id}", reason="ask",
    blast_radius_summary="state_write:memory_write", state="pending_user",
    requested_at=_START, approval_constraint="standard",
  )


def _vote(
  approval_id: str, *, approved: bool, connection_id: str | None,
  kind: Literal["human", "agent"] = "human",
) -> ApprovalVote:
  return ApprovalVote(
    vote_id=f"vote-{approval_id}-{approved}", approval_id=approval_id, decider_id="7",
    decider_role=None, decision="approved" if approved else "denied", decision_reason=None,
    decided_at=_START, caller_kind=kind,
    decider_signed_in=False, decider_connection_id=connection_id,
  )


def _connect(store: SQLiteApprovalStore, level: str = "decides", subject: str = "tg-1") -> str:
  connection = _redeem(store, _mint(store, level=level).code, subject=subject)
  assert connection.level == level
  return connection.connection_id


def test_a_vote_by_a_live_connection_stores_the_connection_it_came_by(tmp_path: Path) -> None:
  store = _store(tmp_path)
  connection_id = _connect(store)
  _run(store.create(_ask("a-1")))
  decided = _run(store.record_vote("a-1", _vote("a-1", approved=True, connection_id=connection_id)))
  assert (decided.state, decided.decider_connection_id) == ("approved", connection_id)
  assert [r["decider_connection_id"] for r in _rows(store, "SELECT * FROM approval_votes")] == [connection_id]
  assert _run(store.get("a-1")).decider_connection_id == connection_id
  # A vote with no connection records NULL.
  _run(store.create(_ask("a-2")))
  _run(store.record_vote("a-2", _vote("a-2", approved=True, connection_id=None)))
  assert _rows(
    store, "SELECT decider_connection_id FROM approval_votes WHERE approval_id = 'a-2'",
  )[0][0] is None


def test_a_revoked_connections_open_session_decides_nothing_more(tmp_path: Path) -> None:
  store = _store(tmp_path)
  connection_id = _connect(store)
  _run(store.create(_ask("a-1")))
  _run(store.connection_revoke(tenant_storage_id="7", connection_id=connection_id))
  for approved in (True, False):
    assert _refused(lambda: _run(store.record_vote(
      "a-1", _vote("a-1", approved=approved, connection_id=connection_id),
    ))) == "connection_not_live"
  assert _rows(store, "SELECT 1 FROM approval_votes") == []
  assert _run(store.get("a-1")).state == "pending_user"
  # A connection id that is no one's, or another person's, is the same refusal.
  assert _refused(lambda: _run(store.record_vote(
    "a-1", _vote("a-1", approved=False, connection_id="f" * 32),
  ))) == "connection_not_live"
  other = _redeem(store, _mint(store, person="8").code, subject="tg-8").connection_id
  assert _refused(lambda: _run(store.record_vote(
    "a-1", _vote("a-1", approved=False, connection_id=other),
  ))) == "connection_not_live"


def test_a_deny_only_connection_denies_but_cannot_approve(tmp_path: Path) -> None:
  store = _store(tmp_path)
  connection_id = _connect(store, level="deny_only")
  _run(store.create(_ask("a-1")))
  assert _refused(lambda: _run(store.record_vote(
    "a-1", _vote("a-1", approved=True, connection_id=connection_id, kind="agent"),
  ))) == "connection_level_refused"
  assert _run(store.get("a-1")).state == "pending_user"
  denied = _run(store.record_vote(
    "a-1", _vote("a-1", approved=False, connection_id=connection_id, kind="agent"),
  ))
  # Its caller kind stays an agent's: the denial is not recorded as a person's.
  assert (denied.state, denied.decider_caller_kind, denied.decider_connection_id) == (
    "denied", "agent", connection_id,
  )
  # Raising the level at the web admits the approval of the next ask.
  _run(store.connection_set_level(
    tenant_storage_id="7", connection_id=connection_id, level="decides",
  ))
  _run(store.create(_ask("a-2")))
  assert _run(store.record_vote(
    "a-2", _vote("a-2", approved=True, connection_id=connection_id),
  )).state == "approved"


def test_a_setting_write_by_a_connection_is_rechecked_and_records_it(tmp_path: Path) -> None:
  store = _store(tmp_path)
  live = _connect(store, subject="tg-live")
  deny_only = _connect(store, level="deny_only", subject="tg-deny")

  def write(connection_id: str | None) -> Any:
    return _run(store.set_approval_policy(
      tenant_storage_id="7", approval_policy="ask_all", decider_id="7", caller_kind="human",
      channel="telegram", decider_connection_id=connection_id,
    ))

  def stored() -> list[Any]:
    return [r[0] for r in _rows(store, "SELECT set_by_connection_id FROM approval_policy_settings")]

  assert _refused(lambda: write(deny_only)) == "connection_level_refused"
  assert _refused(lambda: write("e" * 32)) == "connection_not_live"
  assert stored() == []
  assert write(live).approval_policy == "ask_all"
  assert stored() == [live]
  _run(store.connection_revoke(tenant_storage_id="7", connection_id=live))
  assert _refused(lambda: write(live)) == "connection_not_live"
  assert stored() == [live]
  write(None)
  assert stored() == [None]


def test_a_ledger_from_before_connections_gains_the_columns_and_tables(tmp_path: Path) -> None:
  store = _store(tmp_path)
  conn = sqlite3.connect(store.path)
  try:
    for table, column in (
      ("approval_votes", "decider_connection_id"),
      ("approval_requests", "decider_connection_id"),
      ("approval_policy_settings", "set_by_connection_id"),
    ):
      conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    conn.execute("DROP TABLE person_connections")
    conn.execute("DROP TABLE connection_codes")
    conn.commit()
  finally:
    conn.close()
  reopened = SQLiteApprovalStore(store.path)
  connection_id = _connect(reopened)
  _run(reopened.create(_ask("a-1")))
  assert _run(reopened.record_vote(
    "a-1", _vote("a-1", approved=True, connection_id=connection_id),
  )).decider_connection_id == connection_id


# --- the remote round trip --------------------------------------------------------------------


class _LoopThread:
  def __init__(self) -> None:
    self.loop = asyncio.new_event_loop()
    self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
    self._thread.start()

  def run(self, coro: Any) -> Any:
    return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout=10)

  def stop(self) -> None:
    self.loop.call_soon_threadsafe(self.loop.stop)
    self._thread.join(timeout=5)
    self.loop.close()


class _KeeperTransport:
  """The keeper's side: parse the envelope, run the store method, answer as the router does."""

  def __init__(self, store: SQLiteApprovalStore, loop: _LoopThread) -> None:
    self._store = store
    self._loop = loop
    self.operations: list[str] = []

  def post(self, operation: str, body: bytes) -> tuple[int, bytes]:
    self.operations.append(operation)
    try:
      parsed, arguments = parse_remote_request(body, url_operation=operation)
      method = getattr(self._store, OPERATION_METHODS[parsed])
      return 200, encode_operation_result(parsed, self._loop.run(method(**arguments)))
    except Exception as exc:
      return encode_remote_error(exc)


class _OlderKeeperTransport:
  """A keeper that predates the ops: the router's real parse refuses a name its table lacks."""

  def post(self, operation: str, body: bytes) -> tuple[int, bytes]:
    older = {name: method for name, method in OPERATION_METHODS.items() if name != operation}
    try:
      with pytest.MonkeyPatch.context() as patch:
        patch.setattr(approval_remote_module, "OPERATION_METHODS", older)
        parse_remote_request(body, url_operation=operation)
    except Exception as exc:
      return encode_remote_error(exc)
    raise AssertionError("the older keeper's table must refuse the operation")


def test_every_connection_op_round_trips_through_the_remote_client_with_its_typed_refusals(
  tmp_path: Path,
) -> None:
  store = _store(tmp_path)
  loop = _LoopThread()
  try:
    transport = _KeeperTransport(store, loop)
    client = BoundApprovalRemoteClient(sync_transport=transport)

    def call(coro: Any) -> Any:
      return asyncio.run(coro)

    minted = call(client.connection_code_mint(
      tenant_storage_id="7", channel="discord", level="deny_only", created_by_session="s" * 64,
    ))
    assert _CODE_RE.fullmatch(minted.code) and minted.level == "deny_only"
    listing = call(client.connection_list(tenant_storage_id="7"))
    assert [(c.channel, c.level) for c in listing.open_codes] == [("discord", "deny_only")]
    connection = call(client.connection_redeem(
      code=minted.code, channel="discord", subject="dc-1", subject_display="analyst#1",
    ))
    assert connection.level == "deny_only" and connection.revoked_at is None
    raised = call(client.connection_set_level(
      tenant_storage_id="7", connection_id=connection.connection_id, level="decides",
    ))
    assert raised.level == "decides" and raised.created_at == connection.created_at
    revoked = call(client.connection_revoke(
      tenant_storage_id="7", connection_id=connection.connection_id,
    ))
    assert revoked.revoked_at is not None
    assert call(client.connection_revoke(
      tenant_storage_id="7", connection_id=connection.connection_id,
    )) == revoked
    # Every refusal crosses as its own code, rebuilt on the client's side.
    with pytest.raises(PersonConnectionError) as unknown:
      call(client.connection_revoke(tenant_storage_id="8", connection_id=connection.connection_id))
    assert unknown.value.code == "unknown_connection"
    with pytest.raises(PersonConnectionError) as spent:
      call(client.connection_redeem(
        code=minted.code, channel="discord", subject="dc-2", subject_display="x",
      ))
    assert spent.value.code == "code_consumed"
    for _ in range(MAX_OPEN_CONNECTION_CODES):
      call(client.connection_code_mint(
        tenant_storage_id="5", channel="cli", level="decides", created_by_session="s" * 64,
      ))
    with pytest.raises(PersonConnectionError) as many:
      call(client.connection_code_mint(
        tenant_storage_id="5", channel="cli", level="decides", created_by_session="s" * 64,
      ))
    assert many.value.code == "too_many_open_codes"
    assert set(transport.operations) == {
      "connection.code_mint", "connection.list", "connection.set_level", "connection.revoke",
      "connection.redeem",
    }
    # The vote and the setting write carry the connection across too, re-checked at the far end.
    live = call(client.connection_redeem(
      code=call(client.connection_code_mint(
        tenant_storage_id="7", channel="telegram", level="decides", created_by_session="s" * 64,
      )).code,
      channel="telegram", subject="tg-r", subject_display="@r",
    ))
    call(client.create(_ask("r-1")))
    voted = call(client.record_vote(
      "r-1", _vote("r-1", approved=True, connection_id=live.connection_id),
    ))
    assert voted.decider_connection_id == live.connection_id
    call(client.connection_revoke(tenant_storage_id="7", connection_id=live.connection_id))
    call(client.create(_ask("r-2")))
    with pytest.raises(PersonConnectionError) as dead:
      call(client.record_vote("r-2", _vote("r-2", approved=True, connection_id=live.connection_id)))
    assert dead.value.code == "connection_not_live"
    assert transport.operations[-1] == "request.vote"
    setting = call(client.set_approval_policy(
      tenant_storage_id="7", approval_policy="ask_all", decider_id="7", caller_kind="human",
      channel="web", decider_connection_id=None,
    ))
    assert setting.approval_policy == "ask_all"
    assert transport.operations[-1] == "setting.approval_policy_set_with_connection"
  finally:
    loop.stop()


# --- the doors -------------------------------------------------------------------------------


def _app() -> Any:
  async def _unused_runtime(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a control session builds no chat runtime")

  return create_gateway_app(
    GatewayServerConfig(
      jwt_secret="connection-ceremony-test-secret-0123456789",
      valid_api_keys={API_KEY},
      tenant_id="test-product",
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      identity_resolver=fake_identity_resolver,
      build_chat_runtime=_unused_runtime,
    )
  )


@contextlib.contextmanager
def _client(store: Any) -> Iterator[TestClient]:
  """The real app, serving; the gateway composes its own store at startup, so ours replaces it after."""
  app = _app()
  with TestClient(app) as client:
    app.state.gateway_approval_store = store
    yield client


def _token(
  client: TestClient, *, user_id: str = "7", signed_in: bool = True,
  email: str | None = "person@example.com",
) -> str:
  response = client.post(
    "/api/control/session",
    json={
      "api_key": API_KEY, "user_id": user_id, "user_email": email, "context": {"channel": "web"},
    },
  )
  assert response.status_code == 200, response.text
  payload = response.json()
  session = client.app.state.auth.session_store.get_session(payload["session_id"])  # type: ignore[attr-defined]
  # A session carries the store its gateway composed when it was minted; ours replaces it.
  session.approval_store = client.app.state.gateway_approval_store  # type: ignore[attr-defined]
  if signed_in:
    sign_in_session(client.app, payload)
  return str(payload["session_token"])


def _h(token: str) -> dict[str, str]:
  return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def door(tmp_path: Path) -> Iterator[tuple[TestClient, SQLiteApprovalStore]]:
  store = _store(tmp_path)
  with _client(store) as client:
    yield client, store


def _doors(client: TestClient, headers: dict[str, str], connection_id: str = "0" * 32) -> list[Any]:
  return [
    client.post(CODES, headers=headers, json={"channel": "telegram"}),
    client.get(CONNECTIONS, headers=headers),
    client.patch(f"{CONNECTIONS}/{connection_id}", headers=headers, json={"level": "deny_only"}),
    client.delete(f"{CONNECTIONS}/{connection_id}", headers=headers),
  ]


def test_the_mint_door_answers_the_contract(door: Any) -> None:
  client, store = door
  token = _token(client)
  answer = client.post(CODES, headers=_h(token), json={"channel": "telegram"})
  assert answer.status_code == 201, answer.text
  body = answer.json()
  assert _CODE_RE.fullmatch(body["code"])
  assert (body["channel"], body["level"], body["caveat"]) == ("telegram", "decides", None)
  assert body["target"] == {"email": "person@example.com"}
  assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", body["expires_at"])
  expires = datetime.fromisoformat(body["expires_at"])
  assert abs((expires - datetime.now(UTC)).total_seconds() - 600) < 30
  # The page matches the code it shows to its list row by this one instant.
  listed = client.get(CONNECTIONS, headers=_h(token)).json()["open_codes"]
  assert [(c["channel"], c["expires_at"]) for c in listed] == [("telegram", body["expires_at"])]
  assert answer.headers["cache-control"] == "private, no-store"
  # The code is the one the record holds, hashed, for the session's person.
  row = _rows(store, "SELECT * FROM connection_codes")[0]
  assert (row["code_sha256"], row["risk_user_id"]) == (hash_code(body["code"]), "7")
  # The caveat is Henry's wording for the terminal and the pane, and for them only.
  for channel in ("cli", "excel"):
    caveated = client.post(CODES, headers=_h(token), json={"channel": channel, "level": "deny_only"})
    assert caveated.status_code == 201
    assert caveated.json()["caveat"] == LOCAL_CREDENTIAL_CAVEAT
    assert caveated.json()["level"] == "deny_only"
  assert client.post(
    CODES, headers=_h(token), json={"channel": "discord"},
  ).json()["caveat"] is None


def test_the_caveat_is_the_exact_wording_henry_decided() -> None:
  assert LOCAL_CREDENTIAL_CAVEAT == (
    "Programs that run on this computer under your login, including AI agents, can use this "
    "connection to approve or deny requests as you. Orders always need you to confirm on the "
    "web. You can revoke this connection, or set it to deny-only, at any time in your Hank "
    "settings."
  )


def test_every_door_refuses_a_session_that_is_not_a_fresh_sign_in_and_writes_nothing(door: Any) -> None:
  client, store = door
  # A real connection and an open code exist: refusing must not touch them.
  connection = _redeem(store, _mint(store).code)
  _mint(store, channel="cli")
  before = (
    _rows(store, "SELECT * FROM person_connections"), _rows(store, "SELECT * FROM connection_codes"),
  )
  key_session = _token(client, signed_in=False)
  for answer in _doors(client, _h(key_session), connection.connection_id):
    assert answer.status_code == 403, answer.text
    assert answer.json() == {"code": "connection_requires_signed_in_person"}
  after = (
    _rows(store, "SELECT * FROM person_connections"), _rows(store, "SELECT * FROM connection_codes"),
  )
  assert [list(map(tuple, rows)) for rows in after] == [list(map(tuple, rows)) for rows in before]


def test_every_door_refuses_the_signed_in_sessions_tool_callback_bearer_and_writes_nothing(
  door: Any,
) -> None:
  client, store = door
  connection = _redeem(store, _mint(store).code)
  before = (
    _rows(store, "SELECT * FROM person_connections"), _rows(store, "SELECT * FROM connection_codes"),
  )
  auth = client.app.state.auth
  person_token = _token(client)
  callback = asyncio.run(auth.issue_tool_callback_token(auth.verify_token(person_token), turn_id="turn-1"))
  for answer in _doors(client, _h(callback), connection.connection_id):
    assert answer.status_code == 403, answer.text
    assert answer.json() == {"code": "connection_requires_signed_in_person"}
  after = (
    _rows(store, "SELECT * FROM person_connections"), _rows(store, "SELECT * FROM connection_codes"),
  )
  assert [list(map(tuple, rows)) for rows in after] == [list(map(tuple, rows)) for rows in before]
  assert client.get(CONNECTIONS, headers=_h(person_token)).status_code == 200


def test_a_request_without_a_bearer_is_refused_401_at_every_door(door: Any) -> None:
  client, store = door
  for answer in _doors(client, {"X-Agent-User-Id": "7", "X-Agent-User-Email": "p@example.com"}):
    assert answer.status_code == 401, answer.text
  assert _rows(store, "SELECT 1 FROM connection_codes") == []


def test_the_list_door_shows_the_persons_own_and_never_a_code_or_a_subject(door: Any) -> None:
  client, store = door
  token = _token(client)
  minted = client.post(CODES, headers=_h(token), json={"channel": "cli"}).json()
  connection = _redeem(
    store, _mint(store).code, subject="tg-secret-subject", display="@analyst",
  )
  _redeem(store, _mint(store, person="8").code, subject="tg-other", display="@other")
  answer = client.get(CONNECTIONS, headers=_h(token))
  assert answer.status_code == 200, answer.text
  body = answer.json()
  assert body["connections"] == [{
    "connection_id": connection.connection_id, "channel": "telegram",
    "subject_display": "@analyst", "level": "decides",
    "created_at": connection.created_at.isoformat(), "revoked_at": None,
  }]
  assert [(c["channel"], c["level"]) for c in body["open_codes"]] == [("cli", "decides")]
  assert set(body["open_codes"][0]) == {"channel", "level", "expires_at"}
  assert minted["code"] not in answer.text
  assert "tg-secret-subject" not in answer.text and "@other" not in answer.text


def test_patch_and_delete_answer_the_connection_and_are_404_for_anothers_or_an_unknown_one(door: Any) -> None:
  client, store = door
  mine = _redeem(store, _mint(store, person="7").code, subject="tg-7")
  theirs = _redeem(store, _mint(store, person="8").code, subject="tg-8")
  token = _token(client, user_id="7")
  lowered = client.patch(
    f"{CONNECTIONS}/{mine.connection_id}", headers=_h(token), json={"level": "deny_only"},
  )
  assert lowered.status_code == 200 and lowered.json()["level"] == "deny_only", lowered.text
  assert lowered.json()["connection_id"] == mine.connection_id
  for connection_id in (theirs.connection_id, "0" * 32, "not-an-id"):
    patched = client.patch(
      f"{CONNECTIONS}/{connection_id}", headers=_h(token), json={"level": "decides"},
    )
    deleted = client.delete(f"{CONNECTIONS}/{connection_id}", headers=_h(token))
    for answer in (patched, deleted):
      assert answer.status_code == 404, answer.text
      assert answer.json() == {"code": "unknown_connection"}
  assert _rows(store, "SELECT revoked_at, level FROM person_connections WHERE risk_user_id = '8'")[0][:] == (
    None, "decides",
  )
  first = client.delete(f"{CONNECTIONS}/{mine.connection_id}", headers=_h(token))
  again = client.delete(f"{CONNECTIONS}/{mine.connection_id}", headers=_h(token))
  assert first.status_code == again.status_code == 200
  assert first.json()["revoked_at"] is not None and again.json() == first.json()
  # A revoked connection is unknown to PATCH.
  gone = client.patch(f"{CONNECTIONS}/{mine.connection_id}", headers=_h(token), json={"level": "decides"})
  assert gone.status_code == 404


def test_a_sixth_open_code_is_429_and_a_malformed_body_is_422_without_echo(door: Any) -> None:
  client, store = door
  token = _token(client)
  for _ in range(MAX_OPEN_CONNECTION_CODES):
    assert client.post(CODES, headers=_h(token), json={"channel": "telegram"}).status_code == 201
  sixth = client.post(CODES, headers=_h(token), json={"channel": "telegram"})
  assert (sixth.status_code, sixth.json()) == (429, {"code": "too_many_open_codes"})
  assert len(_rows(store, "SELECT 1 FROM connection_codes")) == MAX_OPEN_CONNECTION_CODES
  # An existing connection of the person, to show a refused level change leaves it as it was.
  mine = _redeem(store, _mint(store, person="9").code)
  token = _token(client, user_id="9")
  for bad in (
    {"channel": "sms-secret-value"}, {"channel": "telegram", "level": "root-secret-value"},
    {"channel": "telegram", "extra": "secret-extra"}, {}, ["telegram"],
  ):
    answer = client.post(CODES, headers=_h(token), json=bad)
    assert (answer.status_code, answer.json()) == (422, {"code": "malformed_connection_request"})
    assert "secret" not in answer.text
  for bad in ({"level": "root-secret-value"}, {}, {"level": "decides", "x": 1}):
    answer = client.patch(f"{CONNECTIONS}/{mine.connection_id}", headers=_h(token), json=bad)
    assert (answer.status_code, answer.json()) == (422, {"code": "malformed_connection_request"})
    assert "secret" not in answer.text
  not_json = client.post(
    CODES, headers={**_h(token), "Content-Type": "application/json"}, content=b"{nope",
  )
  assert not_json.status_code == 422
  assert _rows(store, "SELECT level FROM person_connections")[0][0] == "decides"


def test_the_ceremony_end_to_end_through_the_doors_and_the_redeem_op(door: Any) -> None:
  client, store = door
  token = _token(client)
  minted = client.post(CODES, headers=_h(token), json={"channel": "telegram"}).json()
  connection = _redeem(store, minted["code"], subject="tg-77", display="@me")
  listing = client.get(CONNECTIONS, headers=_h(token)).json()
  assert [c["subject_display"] for c in listing["connections"]] == ["@me"]
  assert listing["open_codes"] == []
  revoked = client.delete(f"{CONNECTIONS}/{connection.connection_id}", headers=_h(token))
  assert revoked.json()["revoked_at"] is not None
  # A revoke takes effect at the next decision.
  _run(store.create(_ask("e-1")))
  assert _refused(lambda: _run(store.record_vote(
    "e-1", _vote("e-1", approved=False, connection_id=connection.connection_id),
  ))) == "connection_not_live"


def test_the_doors_go_through_the_remote_port_to_a_real_store(tmp_path: Path) -> None:
  store = _store(tmp_path)
  loop = _LoopThread()
  try:
    remote = BoundApprovalRemoteClient(sync_transport=_KeeperTransport(store, loop))
    with _client(remote) as client:
      token = _token(client)
      minted = client.post(CODES, headers=_h(token), json={"channel": "excel"})
      assert minted.status_code == 201 and minted.json()["caveat"] == LOCAL_CREDENTIAL_CAVEAT
      connection = _redeem(store, minted.json()["code"], channel="excel", subject="g-1", display="a@b.c")
      assert client.get(CONNECTIONS, headers=_h(token)).json()["connections"][0]["subject_display"] == "a@b.c"
      assert client.patch(
        f"{CONNECTIONS}/{connection.connection_id}", headers=_h(token), json={"level": "deny_only"},
      ).json()["level"] == "deny_only"
      assert client.delete(f"{CONNECTIONS}/{connection.connection_id}", headers=_h(token)).status_code == 200
      assert client.delete(f"{CONNECTIONS}/{'1' * 32}", headers=_h(token)).json() == {
        "code": "unknown_connection",
      }
  finally:
    loop.stop()


def test_an_older_keeper_is_the_doors_503_keeper_not_ready() -> None:
  remote = BoundApprovalRemoteClient(sync_transport=_OlderKeeperTransport())
  with _client(remote) as client:
    token = _token(client)
    for answer in _doors(client, _h(token), "2" * 32):
      assert answer.status_code == 503, answer.text
      assert answer.json() == {"code": "keeper_not_ready"}


def test_another_protocol_failure_is_the_ledger_unavailable_refusal_not_keeper_not_ready() -> None:
  class _Unavailable:
    def post(self, operation: str, body: bytes) -> tuple[int, bytes]:
      raise OSError("connection refused")

  with _client(BoundApprovalRemoteClient(sync_transport=_Unavailable())) as client:
    answer = client.get(CONNECTIONS, headers=_h(_token(client)))
  assert answer.status_code == 503
  assert answer.json()["code"] == "approval_ledger_unavailable"
  assert "connection refused" not in answer.text


def test_the_session_names_the_person_never_the_body(door: Any) -> None:
  client, store = door
  seven = _token(client, user_id="7")
  eight = _token(client, user_id="8", email="eight@example.com")
  client.post(CODES, headers=_h(seven), json={"channel": "telegram", "tenant_storage_id": "8"})
  assert _rows(store, "SELECT 1 FROM connection_codes") == []
  mine = client.post(CODES, headers=_h(seven), json={"channel": "telegram"})
  theirs = client.post(CODES, headers=_h(eight), json={"channel": "telegram"})
  assert theirs.json()["target"] == {"email": "eight@example.com"}
  assert mine.status_code == theirs.status_code == 201
  assert sorted(r["risk_user_id"] for r in _rows(store, "SELECT risk_user_id FROM connection_codes")) == ["7", "8"]
  assert json.loads(client.get(CONNECTIONS, headers=_h(eight)).text)["open_codes"][0]["channel"] == "telegram"


def test_every_refusal_of_every_door_is_a_json_object_with_a_string_code(tmp_path: Path) -> None:
  """Risk's page reads `code`; no door answers `{"error": ...}` alone or FastAPI's `{"detail": [...]}`."""
  store = _store(tmp_path)
  mine = _redeem(store, _mint(store, person="9").code, subject="tg-c")

  def codes(answers: list[Any], status: int) -> list[str]:
    for answer in answers:
      assert answer.status_code == status, answer.text
      assert isinstance(answer.json()["code"], str)
    return [answer.json()["code"] for answer in answers]

  with _client(store) as client:
    key_session = _h(_token(client, signed_in=False))
    assert set(codes(_doors(client, key_session), 403)) == {"connection_requires_signed_in_person"}
    person = _h(_token(client, user_id="9"))
    malformed = [
      client.post(CODES, headers=person, json={"channel": "sms"}),
      client.post(CODES, headers=person, json={"channel": "cli", "level": 3}),
      client.post(CODES, headers=person, content=b"[1"),
      client.patch(f"{CONNECTIONS}/{mine.connection_id}", headers=person, json={"level": "x"}),
      client.patch(f"{CONNECTIONS}/{mine.connection_id}", headers=person, content=b"nope"),
    ]
    assert set(codes(malformed, 422)) == {"malformed_connection_request"}
    unknown = [
      client.patch(f"{CONNECTIONS}/{'3' * 32}", headers=person, json={"level": "decides"}),
      client.delete(f"{CONNECTIONS}/{'3' * 32}", headers=person),
    ]
    assert set(codes(unknown, 404)) == {"unknown_connection"}
    for _ in range(MAX_OPEN_CONNECTION_CODES):
      client.post(CODES, headers=person, json={"channel": "cli"})
    assert codes([client.post(CODES, headers=person, json={"channel": "cli"})], 429) == [
      "too_many_open_codes",
    ]
  # No approval store configured at the gateway.
  with _client(None) as client:
    token = _token(client)
    client.app.state.auth.verify_token(token).approval_store = None  # type: ignore[attr-defined]
    assert set(codes(_doors(client, _h(token)), 503)) == {"approval_subsystem_unavailable"}
  # A keeper that predates the operations.
  remote = BoundApprovalRemoteClient(sync_transport=_OlderKeeperTransport())
  with _client(remote) as client:
    assert set(codes(_doors(client, _h(_token(client)), "4" * 32), 503)) == {"keeper_not_ready"}


def _cli_chat_session(
  client: TestClient,
  *,
  user_id: str = "7",
  email: str = "person@example.com",
  credential: str | None = None,
) -> dict[str, Any]:
  headers = (
    {CONNECTION_CREDENTIAL_HEADER: credential}
    if credential is not None
    else {}
  )
  response = client.post(
    "/api/chat/init",
    headers=headers,
    json={
      "api_key": API_KEY,
      "user_id": user_id,
      "user_email": email,
      "context": {"channel": "cli"},
    },
  )
  assert response.status_code == 200, response.text
  payload = response.json()
  session = client.app.state.auth.session_store.get_session(payload["session_id"])  # type: ignore[attr-defined]
  session.approval_store = client.app.state.gateway_approval_store  # type: ignore[attr-defined]
  return payload


def test_cli_connection_redeem_and_chat_init_presence_allow_vote_while_plain_key_fails_closed(
  tmp_path: Path,
) -> None:
  clock = _Clock()
  store = _store(tmp_path, clock)
  with _client(store) as client:
    web_token = _token(client, user_id="7", signed_in=True, email="analyst@example.com")
    minted = client.post(CODES, headers=_h(web_token), json={"channel": "cli"}).json()

    # Plain key session on `cli` without Form C connection is `agent` and cannot approve or deny.
    unconnected = _cli_chat_session(client, user_id="7", email="analyst@example.com")
    unconnected_session = client.app.state.auth.session_store.get_session(unconnected["session_id"])  # type: ignore[attr-defined]
    assert unconnected_session.caller_kind == "agent"
    assert unconnected_session.connection_id is None
    for approved in (True, False):
      refused_vote = client.post(
        "/api/chat/tool-approval",
        headers=_h(unconnected["session_token"]),
        json={"tool_call_id": "call-plain", "nonce": "nonce-plain", "approved": approved, "allow_tool_type": False},
      )
      assert refused_vote.status_code == 403
      assert refused_vote.json()["code"] == "approval_requires_human_caller"

    # Another person's CLI session cannot redeem Person 7's code; the attempt spends it.
    other_cli = _cli_chat_session(client, user_id="8", email="other@example.com")
    wrong_person = client.post(
      f"{CONNECTIONS}/redeem",
      headers=_h(other_cli["session_token"]),
      json={"code": minted["code"], "subject_display": "intruder"},
    )
    assert wrong_person.status_code == 403
    assert wrong_person.json() == {"code": "code_wrong_person"}
    replay_after_wrong_person = client.post(
      f"{CONNECTIONS}/redeem",
      headers=_h(unconnected["session_token"]),
      json={"code": minted["code"], "subject_display": "work-mac"},
    )
    assert replay_after_wrong_person.status_code == 409
    assert replay_after_wrong_person.json() == {"code": "code_consumed"}

    # Expired code is refused 410 and spent.
    expiring = client.post(CODES, headers=_h(web_token), json={"channel": "cli"}).json()
    clock.advance(CONNECTION_CODE_TTL_SECONDS)
    expired = client.post(
      f"{CONNECTIONS}/redeem",
      headers=_h(unconnected["session_token"]),
      json={"code": expiring["code"]},
    )
    assert (expired.status_code, expired.json()) == (410, {"code": "code_expired"})

    # Fresh `cli` code redeemed by the code's own person mints a 128-bit credential stored only hashed.
    fresh = client.post(CODES, headers=_h(web_token), json={"channel": "cli"}).json()
    spaced_lower = " ".join(fresh["code"][i:i + 5] for i in range(0, 26, 5)).lower()
    redeemed = client.post(
      f"{CONNECTIONS}/redeem",
      headers=_h(unconnected["session_token"]),
      json={"code": spaced_lower, "subject_display": "work-mac"},
    )
    assert redeemed.status_code == 201, redeemed.text
    body = redeemed.json()
    credential = body["credential"]
    assert re.fullmatch(r"[0-9a-f]{32}", credential)
    assert body["channel"] == "cli"
    assert body["level"] == "decides"
    assert body["subject_display"] == "work-mac"
    assert body["target"] == {"email": "analyst@example.com"}
    assert body["caveat"] == LOCAL_CREDENTIAL_CAVEAT
    # Single use: replay fails closed 409.
    replay = client.post(
      f"{CONNECTIONS}/redeem",
      headers=_h(unconnected["session_token"]),
      json={"code": fresh["code"], "subject_display": "work-mac"},
    )
    assert (replay.status_code, replay.json()) == (409, {"code": "code_consumed"})
    # Plaintext credential never touches SQLite.
    stored_row = _rows(store, "SELECT * FROM person_connections WHERE connection_id = ?", (body["connection_id"],))[0]
    assert stored_row["subject"] == hash_terminal_credential(credential)
    for suffix in ("", "-wal", "-journal"):
      db_file = Path(f"{store.path}{suffix}")
      if db_file.exists():
        assert credential.encode("utf-8") not in db_file.read_bytes()

    # Connected `cli` chat init binds `decides` presence -> `caller_kind == "human"`, enabling in-place votes.
    connected = _cli_chat_session(
      client, user_id="7", email="analyst@example.com", credential=credential,
    )
    connected_session = client.app.state.auth.session_store.get_session(connected["session_id"])  # type: ignore[attr-defined]
    assert connected_session.caller_kind == "human"
    assert connected_session.connection_id == body["connection_id"]
    assert connected_session.connection_level == "decides"

    # Park a standard state_write ask on the connected session and approve it in-place (200 OK).
    ask = ApprovalRequest(
      approval_id="ask-cli-1",
      tool_call_id="call-cli-1",
      parent_approval_id=None,
      approval_chain_id="ask-cli-1",
      request_id="run-cli-1",
      session_id=connected["session_id"],
      run_id="run-cli-1",
      user_id="7",
      profile="analyst",
      channel="cli",
      tool_name="memory_write",
      tool_class="state_write",
      tool_args_redacted={},
      args_hash="hash-cli-1",
      reason="save note",
      blast_radius_summary="state_write:memory_write",
      state="pending_user",
      requested_at=clock.now,
      approval_constraint="standard",
    )
    _run(store.create(ask))
    connected_session.approval_queues["ask-cli-1"] = asyncio.Queue()
    connected_session.pending_tools["call-cli-1"] = {
      "status": "approval_pending",
      "approval_id": "ask-cli-1",
      "nonce": "nonce-cli-1",
      "tool_name": "memory_write",
      "tool_class": "state_write",
      "tool_input": {},
    }
    voted = client.post(
      "/api/chat/tool-approval",
      headers=_h(connected["session_token"]),
      json={"tool_call_id": "call-cli-1", "nonce": "nonce-cli-1", "approved": True, "allow_tool_type": False},
    )
    assert voted.status_code == 200, voted.text
    decided = _run(store.get("ask-cli-1"))
    assert decided is not None
    assert decided.state == "approved"
    assert decided.decider_connection_id == body["connection_id"]
    assert decided.decider_signed_in is False

    # Revoking the connection on the web immediately blocks open sessions (`connection_not_live`)
    # and downgrades subsequent `chat/init` calls back to `agent`.
    assert client.delete(f"{CONNECTIONS}/{body['connection_id']}", headers=_h(web_token)).status_code == 200
    after_revoke = _cli_chat_session(
      client, user_id="7", email="analyst@example.com", credential=credential,
    )
    after_session = client.app.state.auth.session_store.get_session(after_revoke["session_id"])  # type: ignore[attr-defined]
    assert after_session.caller_kind == "agent"
    assert after_session.connection_id is None
