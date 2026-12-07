"""The web-started trade decision: the store op and its door, ``POST /api/approvals/trade-decisions``.

Each case that the design page says runs "through the real door" runs through the
real gateway app and a real control-plane session.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from agent_gateway import approval_remote as approval_remote_module
from agent_gateway import trade_decisions as door_module
from agent_gateway.approval_audit import ApprovalAuditEmitter
from agent_gateway.approval_policy import (
  TradeInstruction,
  TradeRecord,
  TradeDecisionError,
)
from agent_gateway.approval_remote import (
  OPERATION_METHODS,
  BoundApprovalRemoteClient,
  ApprovalRemoteProtocolError,
  encode_operation_result,
  encode_remote_error,
  parse_remote_request,
)
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.approvals import caller_kind_from_presence
from agent_gateway.witness_instance import WitnessInstance
from agent_gateway.claim_signing_authority import (
  GatewayClaimSigningAuthority,
  agent_api_claim_http_headers,
)
from agent_gateway.server import GatewayServerConfig, create_gateway_app
from hank_contracts.agent_api import AGENT_API_CLAIM_HEADERS
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

from gateway_test_support.control_plane_identity import fake_identity_resolver
from gateway_test_support.signed_in_session import sign_in_session

API_KEY = "trade-decision-key"
DOOR = "/api/approvals/trade-decisions"
_DIGEST = "a" * 64


class _RecordingWriter:
  def __init__(self) -> None:
    self.entries: list[Any] = []

  async def write(self, entry: Any) -> None:
    self.entries.append(entry)


def _cid() -> str:
  return os.urandom(16).hex()


def _place(instruction_id: str, *, digest: str = _DIGEST) -> dict[str, str]:
  return {
    "instruction_id": instruction_id,
    "instruction_sha256": digest,
    "disclosure_version": "v1",
    "disclosure_sha256": "b" * 64,
  }


def _cancel(instruction_id: str) -> dict[str, str]:
  return {
    "instruction_id": instruction_id,
    "instruction_sha256": _DIGEST,
    "expires_at": "2026-11-13T00:00:00Z",
  }


def _body(
  ids: list[str], *, confirmation_id: str | None = None, act: str = "place_order",
) -> dict[str, Any]:
  build = _place if act == "place_order" else _cancel
  return {
    "confirmation_id": confirmation_id or _cid(),
    "act": act,
    "instructions": [build(instruction_id) for instruction_id in ids],
  }


def _store(tmp_path: Path, writer: _RecordingWriter | None = None) -> SQLiteApprovalStore:
  root = tmp_path / "ledger"
  root.mkdir(mode=0o700)
  os.chmod(root, 0o700)
  emitter = (
    ApprovalAuditEmitter(writer=writer, deployment_secret=b"s" * 32, key_id="k1")
    if writer is not None else None
  )
  return SQLiteApprovalStore(root / "approvals.db", audit_emitter=emitter)


def _app() -> Any:
  async def _unused_runtime(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a control session builds no chat runtime")

  app = create_gateway_app(
    GatewayServerConfig(
      jwt_secret="trade-decision-test-secret-0123456789",
      valid_api_keys={API_KEY},
      tenant_id="test-product",
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      identity_resolver=fake_identity_resolver,
      build_chat_runtime=_unused_runtime,
    )
  )
  return app


@contextlib.contextmanager
def _client(store: Any, *, raise_server_exceptions: bool = True) -> Iterator[TestClient]:
  """The real app, serving; the gateway composes its own store at startup, so ours replaces it after."""
  app = _app()
  with TestClient(app, raise_server_exceptions=raise_server_exceptions) as client:
    app.state.gateway_approval_store = store
    yield client


def _token(
  client: TestClient, *, channel: str | None, user_id: str = "101", signed_in: bool = True,
) -> str:
  context = {} if channel is None else {"channel": channel}
  response = client.post(
    "/api/control/session",
    json={"api_key": API_KEY, "user_id": user_id, "context": context},
  )
  assert response.status_code == 200, response.text
  token = str(response.json()["session_token"])
  # A session carries the store its gateway composed when it was minted; ours replaces it.
  session = client.app.state.auth.verify_token(token)  # type: ignore[attr-defined]
  session.approval_store = client.app.state.gateway_approval_store  # type: ignore[attr-defined]
  # These cases are about the door's other rules. A roster-less init is an agent's, so a session
  # that decides is signed in through `sign_in_session` (an `mcp` session stays the program's own);
  # one that is a person's but not a fresh sign-in stands in for a live `decides` connection.
  if channel == "mcp":
    return token
  if signed_in:
    sign_in_session(client.app, response.json())
  else:
    session.connection_id = "c" * 32
    session.connection_level = "decides"
    session.caller_kind = caller_kind_from_presence(signed_in_person=False, connection_level="decides")
  return token


def _post(client: TestClient, token: str, body: Any) -> Any:
  return client.post(DOOR, headers={"Authorization": f"Bearer {token}"}, json=body)


def _rows(store: SQLiteApprovalStore, where: str = "1 = 1") -> list[sqlite3.Row]:
  conn = sqlite3.connect(store.path)
  conn.row_factory = sqlite3.Row
  try:
    return conn.execute(
      f"SELECT * FROM trade_decisions WHERE {where} ORDER BY decided_at, rowid"
    ).fetchall()
  finally:
    conn.close()


@pytest.fixture
def door(tmp_path: Path) -> Iterator[tuple[TestClient, SQLiteApprovalStore, _RecordingWriter]]:
  writer = _RecordingWriter()
  store = _store(tmp_path, writer)
  with _client(store) as client:
    yield client, store, writer


def test_a_web_control_session_records_and_gets_a_reference(door: Any) -> None:
  client, store, writer = door
  token = _token(client, channel="web")
  body = _body(["leg-1", "leg-2"])
  response = _post(client, token, body)
  assert response.status_code == 200, response.text
  reference = response.json()["decision_reference"]
  assert len(reference) == 32 and reference == reference.lower()
  [row] = _rows(store)
  assert row["reference"] == reference
  assert (
    row["tenant_storage_id"], row["user_id"], row["decider_id"], row["decider_caller_kind"],
    row["channel"], row["act"], row["confirmation_id"], row["superseded_by"],
  ) == ("101", "101", "101", "human", "web", "place_order", body["confirmation_id"], None)
  assert row["decider_signed_in"] == 1
  stored = json.loads(row["instructions_json"])
  assert [item["instruction_id"] for item in stored] == ["leg-1", "leg-2"]
  assert len(row["content_sha256"]) == 64
  # The audit entry: reference, act, ids and digests, confirmation_id.
  [entry] = writer.entries
  assert entry.event_type == "trade_decision_recorded"
  assert (entry.approval_id, entry.trade_act, entry.decider_caller_kind) == (
    reference, "place_order", "human",
  )
  assert entry.trade_instructions == [
    {"instruction_id": "leg-1", "instruction_sha256": _DIGEST},
    {"instruction_id": "leg-2", "instruction_sha256": _DIGEST},
  ]
  assert entry.tool_args_redacted == {"confirmation_id": body["confirmation_id"]}


def test_a_cancel_records_with_its_expiry_and_no_clock_is_read(door: Any) -> None:
  client, store, _writer = door
  token = _token(client, channel="web")
  response = _post(client, token, _body(["order-9"], act="cancel_order"))
  assert response.status_code == 200
  [row] = _rows(store)
  assert row["act"] == "cancel_order"
  [stored] = json.loads(row["instructions_json"])
  assert stored["expires_at"] == _cancel("order-9")["expires_at"]


@pytest.mark.parametrize("channel", ["cli", "tui", "telegram", "excel", "web"])
def test_a_session_that_is_not_a_fresh_sign_in_is_refused_and_nothing_is_written(
  door: Any, channel: str,
) -> None:
  client, store, writer = door
  # A human session by its channel or its roster key's holder, but not a fresh web sign-in.
  token = _token(client, channel=channel, signed_in=False)
  response = _post(client, token, _body(["leg-1"]))
  assert response.status_code == 403
  assert response.json()["code"] == "order_decision_requires_signed_in_person"
  assert _rows(store) == [] and writer.entries == []
  # The same session once it is a fresh sign-in records.
  client.app.state.auth.verify_token(token).signed_in_person = True
  assert _post(client, token, _body(["leg-1"])).status_code == 200
  assert len(_rows(store)) == 1


def test_an_agent_caller_is_refused_and_nothing_is_written(door: Any) -> None:
  client, store, writer = door
  token = _token(client, channel="mcp")
  response = _post(client, token, _body(["leg-1"]))
  assert response.status_code == 403
  assert response.json()["code"] == "approval_requires_human_caller"
  assert _rows(store) == [] and writer.entries == []


def test_the_delegated_tool_callback_bearer_is_refused_as_an_agent_and_nothing_is_written(
  door: Any,
) -> None:
  client, store, writer = door
  # A web session: a human at its own door, so only the callback purpose can make it an agent.
  token = _token(client, channel="web")
  assert _post(client, token, _body(["leg-1"])).status_code == 200
  session = client.app.state.auth.verify_token(token)
  assert session.tool_callback_token_issuer is not None
  callback = asyncio.run(session.tool_callback_token_issuer("turn-1"))
  assert callback != token
  recorded = len(_rows(store))
  response = _post(client, callback, _body(["leg-2"]))
  assert response.status_code == 403
  assert response.json()["code"] == "approval_requires_human_caller"
  assert len(_rows(store)) == recorded and len(writer.entries) == 1


def test_an_unresolved_caller_is_refused_and_nothing_is_written(door: Any) -> None:
  client, store, writer = door
  for channel in ("scheduler", None):
    token = _token(client, channel=channel)
    # A session no door classified: one restored from an attach that recorded no kind.
    client.app.state.auth.verify_token(token).caller_kind = None
    response = _post(client, token, _body(["leg-1"]))
    assert response.status_code == 403
    assert response.json()["code"] == "caller_kind_unresolved"
  assert _rows(store) == [] and writer.entries == []


def test_signed_claim_headers_are_no_identity_at_the_door(door: Any) -> None:
  client, store, writer = door
  # A verifier is installed and the claim is validly signed for the session's own user:
  # were the door to accept one, this request would record.
  authority = GatewayClaimSigningAuthority("claim-signing-secret-0123456789abcdef")
  client.app.state.gateway_claim_signing_authority = authority
  claims = agent_api_claim_http_headers(
    authority.sign_user_claim(user_id="101", user_email="u101@example.com"),
  )
  assert authority.verify_user_claim(
    {field: claims[header] for field, header in AGENT_API_CLAIM_HEADERS.items()},
  ) is not None
  response = client.post(DOOR, headers=claims, json=_body(["leg-1"]))
  assert response.status_code == 401
  # A garbage bearer is no identity either.
  response = client.post(
    DOOR, headers={"Authorization": "Bearer not-a-session", **claims}, json=_body(["leg-1"]),
  )
  assert response.status_code == 401
  assert _rows(store) == [] and writer.entries == []


@pytest.mark.parametrize("sign_in_method", ["google", "development", "unknown", None])
@pytest.mark.parametrize("act", ["place_order", "cancel_order"])
def test_trade_decision_requires_google_only_when_method_is_stated(
  door: Any, sign_in_method, act,
) -> None:
  client, store, writer = door
  token = _token(client, channel="web")
  client.app.state.auth.verify_token(token).sign_in_method = sign_in_method
  response = _post(client, token, _body(["leg-1"], act=act))
  if sign_in_method in {"development", "unknown"}:
    assert response.status_code == 403, response.text
    assert response.json() == {
      "code": "order_decision_requires_signed_in_person",
      "error": (
        "An order can be approved only from a fresh web sign-in. "
        "Open the order in the web app, signed in as this user, and decide it there."
      ),
    }
    assert _rows(store) == [] and writer.entries == []
  else:
    assert response.status_code == 200, response.text
    assert len(_rows(store)) == 1 and len(writer.entries) == 1


@pytest.mark.parametrize(("start_fact", "recorded"), [
  (None, True),
  (WitnessInstance(kind="practice"), True),
  (WitnessInstance(kind="paper", paper_account="****4567"), False),
])
def test_a_session_stating_no_sign_in_method_records_no_order_decision_at_a_paper_instance(
  door: Any, monkeypatch: pytest.MonkeyPatch, start_fact: WitnessInstance | None, recorded: bool,
) -> None:
  # A real broker is reachable at a paper instance, so an unstated method decides nothing there;
  # anywhere else it keeps the existing signed-in-person verdict.
  client, store, writer = door

  async def witness_instance() -> WitnessInstance | None:
    return start_fact

  monkeypatch.setattr(store, "witness_instance", witness_instance)
  token = _token(client, channel="web")
  assert client.app.state.auth.verify_token(token).sign_in_method is None
  response = _post(client, token, _body(["leg-1"]))
  if recorded:
    assert response.status_code == 200, response.text
    assert len(_rows(store)) == 1
  else:
    assert response.status_code == 403, response.text
    assert response.json()["code"] == "order_decision_requires_signed_in_person"
    assert _rows(store) == [] and writer.entries == []


def test_a_google_sign_in_records_at_a_paper_instance_without_reading_the_start_fact(
  door: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
  client, store, _writer = door

  async def witness_instance() -> WitnessInstance | None:
    raise AssertionError("a Google sign-in read the start fact")

  monkeypatch.setattr(store, "witness_instance", witness_instance)
  token = _token(client, channel="web")
  client.app.state.auth.verify_token(token).sign_in_method = "google"
  assert _post(client, token, _body(["leg-1"])).status_code == 200
  assert len(_rows(store)) == 1


def test_a_start_fact_that_cannot_be_read_records_nothing_for_an_unstated_method(
  door: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
  client, store, writer = door

  async def witness_instance() -> str | None:
    raise ApprovalRemoteProtocolError("tunnel timed out", code="unavailable")

  monkeypatch.setattr(store, "witness_instance", witness_instance)
  response = _post(client, _token(client, channel="web"), _body(["leg-1"]))
  assert response.status_code == 503, response.text
  assert response.json()["error"] == "approval_ledger_unavailable"
  assert _rows(store) == [] and writer.entries == []


def test_the_same_confirmation_twice_is_one_reference_and_one_row(door: Any) -> None:
  client, store, writer = door
  token = _token(client, channel="web")
  body = _body(["leg-1", "leg-2"])
  first = _post(client, token, body)
  # The same legs in another order are the same body.
  again = _post(client, token, {**body, "instructions": list(reversed(body["instructions"]))})
  assert first.status_code == again.status_code == 200
  assert first.json() == again.json()
  assert len(_rows(store)) == 1
  assert len(writer.entries) == 1


def test_the_same_confirmation_with_another_body_is_refused_and_writes_nothing(door: Any) -> None:
  client, store, writer = door
  token = _token(client, channel="web")
  body = _body(["leg-1", "leg-2"])
  assert _post(client, token, body).status_code == 200
  for changed in (
    {**body, "instructions": [_place("leg-1"), _place("leg-3")]},
    {**body, "instructions": [_place("leg-1"), _place("leg-2", digest="c" * 64)]},
    {**body, "act": "cancel_order", "instructions": [_cancel("leg-1")]},
  ):
    refused = _post(client, token, changed)
    assert refused.status_code == 422
    assert refused.json() == {"error": "confirmation_id_reused"}
  assert len(_rows(store)) == 1 and len(writer.entries) == 1


def test_a_retry_of_a_superseded_confirmation_returns_its_reference_and_writes_nothing(
  door: Any,
) -> None:
  client, store, _writer = door
  token = _token(client, channel="web")
  a = _body(["leg-1", "leg-2"])
  b = _body(["leg-2", "leg-3"])
  ref_a = _post(client, token, a).json()["decision_reference"]
  ref_b = _post(client, token, b).json()["decision_reference"]
  assert ref_a != ref_b
  rows = {row["reference"]: row for row in _rows(store)}
  assert rows[ref_a]["superseded_by"] == ref_b
  assert rows[ref_b]["superseded_by"] is None
  # A's answer was lost; Risk retries A with A's confirmation_id.
  retry = _post(client, token, a)
  assert retry.status_code == 200
  assert retry.json()["decision_reference"] == ref_a
  rows = {row["reference"]: row for row in _rows(store)}
  assert len(rows) == 2
  assert rows[ref_b]["superseded_by"] is None
  assert rows[ref_a]["superseded_by"] == ref_b


def test_a_later_decision_on_any_one_leg_supersedes_the_earlier_for_all_its_legs(
  door: Any,
) -> None:
  client, store, _writer = door
  token = _token(client, channel="web")
  basket = _post(client, token, _body(["a", "b", "c"])).json()["decision_reference"]
  other = _post(client, token, _body(["x", "y"])).json()["decision_reference"]
  one_leg = _post(client, token, _body(["c", "z"])).json()["decision_reference"]
  rows = {row["reference"]: row for row in _rows(store)}
  assert rows[basket]["superseded_by"] == one_leg
  assert rows[other]["superseded_by"] is None
  assert rows[one_leg]["superseded_by"] is None
  # The superseded basket's other legs now read as covered by the later decision only:
  # a decision on leg "a" supersedes the live row covering it, not the dead one.
  latest = _post(client, token, _body(["a"])).json()["decision_reference"]
  rows = {row["reference"]: row for row in _rows(store)}
  assert rows[basket]["superseded_by"] == one_leg
  assert rows[latest]["superseded_by"] is None


def test_a_new_click_on_the_same_content_is_a_new_decision(door: Any) -> None:
  client, store, _writer = door
  token = _token(client, channel="web")
  five = ["i1", "i2", "i3", "i4", "i5"]
  first = _post(client, token, _body(five)).json()["decision_reference"]
  second = _post(client, token, _body(["i3", "i4", "i5"])).json()["decision_reference"]
  third = _post(client, token, _body(five)).json()["decision_reference"]
  assert len({first, second, third}) == 3
  rows = {row["reference"]: row for row in _rows(store)}
  assert len(rows) == 3
  assert rows[first]["superseded_by"] == second
  assert rows[second]["superseded_by"] == third
  assert rows[third]["superseded_by"] is None


def test_supersession_stays_inside_one_tenant(door: Any) -> None:
  client, store, _writer = door
  alice = _post(client, _token(client, channel="web", user_id="101"), _body(["shared"]))
  bob = _post(client, _token(client, channel="web", user_id="102"), _body(["shared"]))
  assert alice.status_code == bob.status_code == 200
  assert {row["tenant_storage_id"]: row["superseded_by"] for row in _rows(store)} == {
    "101": None, "102": None,
  }


@pytest.mark.parametrize(
  "mutate",
  [
    lambda body: {**body, "confirmation_id": "A" * 32},
    lambda body: {**body, "confirmation_id": "a" * 31},
    lambda body: {**body, "confirmation_id": "a" * 32 + "\n"},
    lambda body: {**body, "instructions": []},
    lambda body: {**body, "act": "sell_everything"},
    lambda body: {**body, "act": "cancel_order", "instructions": [{**_place("leg-1")}]},
    lambda body: {**body, "act": "cancel_order", "instructions": [_cancel("a"), _cancel("b")]},
    lambda body: {**body, "instructions": [_place("leg-1"), _place("leg-1")]},
    lambda body: {**body, "instructions": [{**_place("leg-1"), "extra": "x"}]},
    lambda body: {**body, "instructions": [{**_place("leg-1"), "instruction_sha256": "short"}]},
    lambda body: {**body, "user_id": "someone-else"},
    lambda body: {key: value for key, value in body.items() if key != "act"},
    lambda body: ["not", "an", "object"],
  ],
)
def test_a_malformed_body_is_422_and_writes_nothing(door: Any, mutate: Any) -> None:
  client, store, writer = door
  token = _token(client, channel="web")
  response = _post(client, token, mutate(_body(["leg-1"])))
  assert response.status_code == 422
  assert _rows(store) == [] and writer.entries == []


def test_the_boundary_sizes_one_seventy_five_and_two_hundred_fifty_instructions_record(door: Any) -> None:
  client, store, _writer = door
  token = _token(client, channel="web")
  assert _post(client, token, _body(["only"])).status_code == 200
  assert _post(client, token, _body([f"leg-{i}" for i in range(75)])).status_code == 200
  assert _post(client, token, _body([f"leg-{i}" for i in range(250)])).status_code == 200
  assert len(_rows(store)) == 3

def test_the_tenant_and_user_come_from_the_session_never_the_body(door: Any) -> None:
  client, store, _writer = door
  response = _post(client, _token(client, channel="web", user_id="102"), _body(["leg-1"]))
  assert response.status_code == 200
  [row] = _rows(store)
  assert (row["tenant_storage_id"], row["user_id"], row["decider_id"]) == ("102", "102", "102")


class _SlowStore:
  """The real store behind a delay, as a keeper that answers late."""

  def __init__(self, store: SQLiteApprovalStore, delay: float) -> None:
    self._store = store
    self._delay = delay

  async def record_trade_decision(self, **kwargs: Any) -> str:
    await asyncio.sleep(self._delay)
    return await self._store.record_trade_decision(**kwargs)

  async def witness_instance(self) -> Any:
    return await self._store.witness_instance()


def test_a_store_that_misses_the_deadline_is_503_and_the_retry_finds_the_write(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  store = _store(tmp_path)
  monkeypatch.setattr(door_module, "TRADE_DECISION_RECORD_DEADLINE_SECONDS", 0.01)
  with _client(_SlowStore(store, 0.3)) as client:
    token = _token(client, channel="web")
    body = _body(["leg-1"])
    late = _post(client, token, body)
    assert late.status_code == 503
    assert late.json() == {"error": "record_not_answered"}
    # The write completes after the deadline; it is idempotent on the confirmation_id.
    for _ in range(100):
      if _rows(store):
        break
      time.sleep(0.05)
    [row] = _rows(store)
    monkeypatch.setattr(door_module, "TRADE_DECISION_RECORD_DEADLINE_SECONDS", 5.0)
    retry = _post(client, token, body)
    assert retry.status_code == 200
    assert retry.json()["decision_reference"] == row["reference"]
    assert len(_rows(store)) == 1


def test_no_bearer_or_token_reaches_the_audit_entry_or_a_log_record(
  door: Any, caplog: pytest.LogCaptureFixture,
) -> None:
  client, _store_, writer = door
  caplog.set_level(logging.DEBUG)
  token = _token(client, channel="web")
  assert _post(client, token, _body(["leg-1"])).status_code == 200
  assert _post(client, token, _body(["leg-1"])).status_code == 200
  assert token not in json.dumps(writer.entries[0].to_json_dict(), default=str)
  assert token not in caplog.text
  for record in caplog.records:
    assert token not in record.getMessage()


# --- the store port over the remote wire, against a store in another loop -------------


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
  """A keeper that predates the op: the router's real parse refuses a name its table lacks."""

  def post(self, operation: str, body: bytes) -> tuple[int, bytes]:
    older = {
      name: method for name, method in OPERATION_METHODS.items() if name != operation
    }
    try:
      with pytest.MonkeyPatch.context() as patch:
        patch.setattr(approval_remote_module, "OPERATION_METHODS", older)
        parse_remote_request(body, url_operation=operation)
    except Exception as exc:
      return encode_remote_error(exc)
    raise AssertionError("the older keeper's table must refuse the operation")


def _record(legs: list[str]) -> TradeRecord:
  return TradeRecord(
    act="place_order",
    instructions=tuple(TradeInstruction.from_json(_place(leg)) for leg in legs),
  )


def test_the_op_round_trips_through_the_remote_client_with_its_typed_refusal(
  tmp_path: Path,
) -> None:
  store = _store(tmp_path)
  loop = _LoopThread()
  try:
    transport = _KeeperTransport(store, loop)
    client = BoundApprovalRemoteClient(sync_transport=transport)
    identity = {
      "tenant_storage_id": "101", "user_id": "101", "decider_id": "101", "channel": "web",
    }
    confirmation_id = _cid()
    reference = asyncio.run(client.record_trade_decision(
      decider_signed_in=True,
      **identity, confirmation_id=confirmation_id, record=_record(["leg-1", "leg-2"]),
    ))
    assert transport.operations == ["trade_decision.record"]
    assert len(reference) == 32
    again = asyncio.run(client.record_trade_decision(
      decider_signed_in=True,
      **identity, confirmation_id=confirmation_id, record=_record(["leg-2", "leg-1"]),
    ))
    assert again == reference
    with pytest.raises(TradeDecisionError) as refused:
      asyncio.run(client.record_trade_decision(
        decider_signed_in=True,
        **identity, confirmation_id=confirmation_id, record=_record(["leg-1", "leg-9"]),
      ))
    assert isinstance(refused.value, TradeDecisionError)
    assert refused.value.code == "confirmation_id_reused"
    assert len(_rows(store)) == 1
  finally:
    loop.stop()


def test_an_older_keeper_is_the_doors_503_keeper_not_ready() -> None:
  client_store = BoundApprovalRemoteClient(sync_transport=_OlderKeeperTransport())
  with _client(client_store) as client:
    token = _token(client, channel="web")
    response = _post(client, token, _body(["leg-1"]))
  assert response.status_code == 503
  assert response.json() == {"error": "keeper_not_ready"}


def test_another_protocol_failure_is_not_keeper_not_ready(tmp_path: Path) -> None:
  class _Unavailable:
    def post(self, operation: str, body: bytes) -> tuple[int, bytes]:
      raise OSError("connection refused")

  client_store = BoundApprovalRemoteClient(sync_transport=_Unavailable())
  with _client(client_store) as client:
    response = _post(client, _token(client, channel="web"), _body(["leg-1"]))
  assert response.status_code == 503
  assert response.json()["error"] == "approval_ledger_unavailable"


def test_the_door_goes_through_the_remote_port_to_a_real_store(tmp_path: Path) -> None:
  store = _store(tmp_path)
  loop = _LoopThread()
  try:
    client_store = BoundApprovalRemoteClient(
      sync_transport=_KeeperTransport(store, loop),
    )
    with _client(client_store) as client:
      token = _token(client, channel="web")
      body = _body(["leg-1"])
      first = _post(client, token, body)
      again = _post(client, token, body)
      reused = _post(client, token, {**body, "instructions": [_place("leg-2")]})
    assert first.status_code == again.status_code == 200
    assert first.json() == again.json()
    assert reused.status_code == 422
    assert reused.json() == {"error": "confirmation_id_reused"}
    assert len(_rows(store)) == 1
  finally:
    loop.stop()


class _FlakyEmitter:
  """An audit emitter whose first write fails, as a full audit volume does."""

  def __init__(self) -> None:
    self.entries: list[Any] = []
    self.failures_left = 1

  async def emit_trade_decision_recorded(self, **kwargs: Any) -> None:
    if self.failures_left:
      self.failures_left -= 1
      raise RuntimeError("audit writer failed")
    self.entries.append(kwargs)


def test_an_audit_failure_after_the_commit_is_completed_by_the_retry_exactly_once(
  tmp_path: Path,
) -> None:
  store = _store(tmp_path)
  emitter = _FlakyEmitter()
  store._audit_emitter = emitter  # type: ignore[assignment]
  with _client(store, raise_server_exceptions=False) as client:
    token = _token(client, channel="web")
    body = _body(["leg-1"])
    failed = _post(client, token, body)
    assert failed.status_code == 500
    [row] = _rows(store)
    assert row["audited_at"] is None
    retry = _post(client, token, body)
    assert retry.status_code == 200
    assert retry.json()["decision_reference"] == row["reference"]
    assert len(emitter.entries) == 1
    assert emitter.entries[0]["reference"] == row["reference"]
    assert _rows(store)[0]["audited_at"] is not None
    third = _post(client, token, body)
    assert third.json()["decision_reference"] == row["reference"]
    assert len(emitter.entries) == 1 and len(_rows(store)) == 1


class _ScriptedEmitter:
  """An audit emitter that succeeds or fails call by call, in the order given; later calls succeed."""

  def __init__(self, *, outcomes: list[bool]) -> None:
    self.entries: list[Any] = []
    self.outcomes = list(outcomes)

  async def emit_trade_decision_recorded(self, **kwargs: Any) -> None:
    if self.outcomes and not self.outcomes.pop(0):
      raise RuntimeError("audit writer failed")
    self.entries.append(kwargs)


def _settle(client: TestClient, store: SQLiteApprovalStore) -> None:
  """Wait, on the app's own loop, for the owed-audit sweeps the door's last record call started."""
  assert client.portal is not None
  client.portal.call(store.wait_for_audit_sweeps)


def test_a_later_record_call_completes_an_audit_an_earlier_decision_still_owes(
  tmp_path: Path,
) -> None:
  store = _store(tmp_path)
  emitter = _ScriptedEmitter(outcomes=[False])
  store._audit_emitter = emitter  # type: ignore[assignment]
  with _client(store, raise_server_exceptions=False) as client:
    token = _token(client, channel="web")
    a_body = _body(["leg-a"])
    assert _post(client, token, a_body).status_code == 500
    [a_failed] = _rows(store)
    assert a_failed["audited_at"] is None and emitter.entries == []
    # A different confirmation: its own entry, then the one A still owes.
    b_body = _body(["leg-b"])
    b = _post(client, token, b_body)
    assert b.status_code == 200
    _settle(client, store)
    rows = {row["confirmation_id"]: row for row in _rows(store)}
    a_row, b_row = rows[a_body["confirmation_id"]], rows[b_body["confirmation_id"]]
    assert b.json()["decision_reference"] == b_row["reference"]
    assert a_row["audited_at"] is not None and b_row["audited_at"] is not None
    assert sorted(entry["reference"] for entry in emitter.entries) == sorted(
      [a_row["reference"], b_row["reference"]]
    )
    # A's entry is built as the original would have been.
    [owed_entry] = [entry for entry in emitter.entries if entry["reference"] == a_row["reference"]]
    assert owed_entry["confirmation_id"] == a_body["confirmation_id"]
    assert (
      owed_entry["tenant_storage_id"], owed_entry["user_id"], owed_entry["decider_id"],
      owed_entry["channel"],
    ) == ("101", "101", "101", "web")
    assert owed_entry["decided_at"] == datetime.fromisoformat(a_row["decided_at"])
    assert owed_entry["record"].act == "place_order"
    assert [item.instruction_id for item in owed_entry["record"].instructions] == ["leg-a"]
    # Nothing is owed now: a third decision emits only its own entry.
    assert _post(client, token, _body(["leg-c"])).status_code == 200
    _settle(client, store)
    assert len(emitter.entries) == 3


def test_a_sweep_emit_that_fails_leaves_the_calls_answer_and_logs_no_request_value(
  tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
  store = _store(tmp_path)
  # A's own emit fails; B's own succeeds, then the sweep of A fails; C's own and the sweep succeed.
  emitter = _ScriptedEmitter(outcomes=[False, True, False])
  store._audit_emitter = emitter  # type: ignore[assignment]
  caplog.set_level(logging.WARNING, logger="agent_gateway.approval_store")
  with _client(store, raise_server_exceptions=False) as client:
    token = _token(client, channel="web")
    a_body, b_body, c_body = _body(["leg-a"]), _body(["leg-b"]), _body(["leg-c"])
    assert _post(client, token, a_body).status_code == 500
    b = _post(client, token, b_body)
    assert b.status_code == 200
    _settle(client, store)
    rows = {row["confirmation_id"]: row for row in _rows(store)}
    a_row, b_row = rows[a_body["confirmation_id"]], rows[b_body["confirmation_id"]]
    assert b.json()["decision_reference"] == b_row["reference"]
    assert b_row["audited_at"] is not None and a_row["audited_at"] is None
    assert a_row["audit_attempts"] == 1 and b_row["audit_attempts"] == 0
    assert [entry["reference"] for entry in emitter.entries] == [b_row["reference"]]
    sweep_logs = [record for record in caplog.records if "audit sweep" in record.getMessage()]
    assert len(sweep_logs) == 1
    logged = " ".join(
      f"{record.getMessage()} {record.exc_info!r} {record.args!r}" for record in caplog.records
    )
    for secret in (
      token, a_body["confirmation_id"], b_body["confirmation_id"],
      a_row["reference"], b_row["reference"], "leg-a", "leg-b",
    ):
      assert secret not in logged
    # The next record call completes A.
    c = _post(client, token, c_body)
    assert c.status_code == 200
    _settle(client, store)
    rows = {row["confirmation_id"]: row for row in _rows(store)}
    assert rows[a_body["confirmation_id"]]["audited_at"] is not None
    assert rows[c_body["confirmation_id"]]["audited_at"] is not None
    assert sorted(entry["reference"] for entry in emitter.entries) == sorted(
      row["reference"] for row in rows.values()
    )


def test_the_sweep_completes_ten_owed_entries_oldest_first(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = _store(tmp_path)
    emitter = _ScriptedEmitter(outcomes=[False] * 12)
    store._audit_emitter = emitter  # type: ignore[assignment]
    for index in range(12):
      with pytest.raises(RuntimeError):
        await store.record_trade_decision(
          decider_signed_in=True,
          tenant_storage_id="101", user_id="101", decider_id="101", channel="web",
          confirmation_id=_cid(), record=_record([f"leg-{index:02d}"]),
        )
    owed = _rows(store)
    assert len(owed) == 12 and all(row["audited_at"] is None for row in owed)
    own = await store.record_trade_decision(
      decider_signed_in=True,
      tenant_storage_id="101", user_id="101", decider_id="101", channel="web",
      confirmation_id=_cid(), record=_record(["leg-own"]),
    )
    await store.wait_for_audit_sweeps()
    # The call's own entry first, then the ten oldest owed ones; the two newest wait.
    assert [entry["reference"] for entry in emitter.entries[1:]] == [
      row["reference"] for row in owed[:10]
    ]
    assert emitter.entries[0]["reference"] == own
    audited = {row["reference"]: row["audited_at"] is not None for row in _rows(store)}
    assert [audited[row["reference"]] for row in owed] == [True] * 10 + [False] * 2

  asyncio.run(scenario())


class _SweepEmitter:
  """Records each emit call by confirmation id; fails some, and holds some until released."""

  def __init__(self) -> None:
    self.calls: list[str] = []
    self.emitted: list[str] = []
    self.always_fail: set[str] = set()
    self.fail_once: set[str] = set()
    self.hold: set[str] = set()
    self.entered = asyncio.Event()
    self.release = asyncio.Event()

  async def emit_trade_decision_recorded(self, **kwargs: Any) -> None:
    confirmation_id = kwargs["confirmation_id"]
    self.calls.append(confirmation_id)
    if confirmation_id in self.fail_once:
      self.fail_once.discard(confirmation_id)
      raise RuntimeError("audit writer failed")
    if confirmation_id in self.hold:
      self.entered.set()
      await self.release.wait()
    if confirmation_id in self.always_fail:
      raise RuntimeError("audit writer failed")
    self.emitted.append(kwargs["reference"])


async def _record_call(
  store: SQLiteApprovalStore, legs: list[str], *, confirmation_id: str | None = None,
) -> str:
  return await store.record_trade_decision(
    decider_signed_in=True,
    tenant_storage_id="101", user_id="101", decider_id="101", channel="web",
    confirmation_id=_cid() if confirmation_id is None else confirmation_id,
    record=_record(legs),
  )


def test_a_slow_sweep_does_not_delay_the_record_calls_answer(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = _store(tmp_path)
    emitter = _SweepEmitter()
    store._audit_emitter = emitter  # type: ignore[assignment]
    a_cid = _cid()
    emitter.fail_once.add(a_cid)
    emitter.hold.add(a_cid)
    with pytest.raises(RuntimeError):
      await _record_call(store, ["leg-a"], confirmation_id=a_cid)
    b_ref = await _record_call(store, ["leg-b"])
    # B has answered. The sweep reaches A's entry and waits there, so it is still pending.
    await emitter.entered.wait()
    rows = {row["reference"]: row for row in _rows(store)}
    assert rows[b_ref]["audited_at"] is not None
    [a_row] = [row for row in rows.values() if row["confirmation_id"] == a_cid]
    assert a_row["audited_at"] is None
    emitter.release.set()
    await store.wait_for_audit_sweeps()
    [a_row] = [row for row in _rows(store) if row["confirmation_id"] == a_cid]
    assert a_row["audited_at"] is not None

  asyncio.run(scenario())


def test_a_row_that_always_fails_is_tried_five_times_and_never_starves_the_rows_behind_it(
  tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
  async def scenario() -> None:
    store = _store(tmp_path)
    emitter = _SweepEmitter()
    store._audit_emitter = emitter  # type: ignore[assignment]
    poison = [_cid() for _ in range(10)]
    late = _cid()
    emitter.always_fail.update(poison)
    emitter.fail_once.add(late)
    # Ten rows that never audit, then an eleventh that fails once: eleven owed rows.
    for index, confirmation_id in enumerate(poison):
      with pytest.raises(RuntimeError):
        await _record_call(store, [f"poison-{index}"], confirmation_id=confirmation_id)
    with pytest.raises(RuntimeError):
      await _record_call(store, ["late"], confirmation_id=late)
    caplog.set_level(logging.WARNING, logger="agent_gateway.approval_store")
    for index in range(8):
      await _record_call(store, [f"fresh-{index}"])
      await store.wait_for_audit_sweeps()
    rows = {row["confirmation_id"]: row for row in _rows(store)}
    for confirmation_id in poison:
      # Its own call, then five sweep attempts, and no more.
      assert emitter.calls.count(confirmation_id) == 1 + 5
      assert rows[confirmation_id]["audit_attempts"] == 5
      assert rows[confirmation_id]["audited_at"] is None
    # The eleventh, behind ten that fail, was completed.
    assert rows[late]["audited_at"] is not None
    abandoned = [
      record.getMessage() for record in caplog.records
      if "owed audit abandoned after 5 attempts" in record.getMessage()
    ]
    assert len(abandoned) == 10
    for confirmation_id in poison:
      assert sum(rows[confirmation_id]["reference"] in message for message in abandoned) == 1
    # A resend of an abandoned row's own id still completes it.
    emitter.always_fail.clear()
    resent = await _record_call(store, ["poison-0"], confirmation_id=poison[0])
    await store.wait_for_audit_sweeps()
    [first] = [row for row in _rows(store) if row["confirmation_id"] == poison[0]]
    assert resent == first["reference"] and first["audited_at"] is not None

  asyncio.run(scenario())


def test_one_sweep_runs_per_tenant_at_a_time(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = _store(tmp_path)
    emitter = _SweepEmitter()
    store._audit_emitter = emitter  # type: ignore[assignment]
    a_cid = _cid()
    emitter.fail_once.add(a_cid)
    emitter.hold.add(a_cid)
    with pytest.raises(RuntimeError):
      await _record_call(store, ["leg-a"], confirmation_id=a_cid)
    await _record_call(store, ["leg-b"])
    await emitter.entered.wait()
    # The first sweep is held at A's entry. Another record call for the tenant starts no second one:
    # a second sweep would find A still owed and write its entry too.
    await _record_call(store, ["leg-c"])
    for _ in range(10):
      await asyncio.sleep(0)
    emitter.release.set()
    await store.wait_for_audit_sweeps()
    assert emitter.calls.count(a_cid) == 2

  asyncio.run(scenario())


def test_a_part_two_ledger_gains_the_attempt_counter_when_the_store_opens_it(tmp_path: Path) -> None:
  store = _store(tmp_path)
  asyncio.run(_record_call(store, ["leg-1"]))
  with contextlib.closing(sqlite3.connect(store.path)) as conn:
    conn.execute("ALTER TABLE trade_decisions DROP COLUMN audit_attempts")
    conn.commit()
  SQLiteApprovalStore(store.path)
  with contextlib.closing(sqlite3.connect(store.path)) as conn:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(trade_decisions)")}
    attempts = conn.execute("SELECT audit_attempts FROM trade_decisions").fetchall()
  assert "audit_attempts" in columns
  assert attempts == [(0,)]


def test_an_op_name_extending_the_record_op_is_not_its_refusal() -> None:
  from agent_gateway.approval_remote import is_unknown_operation_refusal

  exc = ApprovalRemoteProtocolError(
    "trade_decision.record_v2: unknown approval operation: trade_decision.record_v2",
    code="malformed_envelope",
  )
  assert is_unknown_operation_refusal(exc, "trade_decision.record_v2")
  assert not is_unknown_operation_refusal(exc, "trade_decision.record")


@pytest.mark.parametrize("bad", [None, 1, 0, "true"])
def test_a_decider_signed_in_that_is_not_a_bool_is_refused_and_writes_nothing(
  tmp_path: Path, bad: Any,
) -> None:
  async def scenario() -> None:
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="decider_signed_in must be a bool"):
      await store.record_trade_decision(
        tenant_storage_id="101", user_id="101", decider_id="101", channel="web",
        confirmation_id=_cid(), record=_record(["leg-1"]), decider_signed_in=bad,
      )
    assert _rows(store) == []

  asyncio.run(scenario())


def test_the_same_confirmation_with_another_signed_in_fact_is_reused(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = _store(tmp_path)
    cid = _cid()
    first = await store.record_trade_decision(
      tenant_storage_id="101", user_id="101", decider_id="101", channel="web",
      confirmation_id=cid, record=_record(["leg-1"]), decider_signed_in=True,
    )
    again = await store.record_trade_decision(
      tenant_storage_id="101", user_id="101", decider_id="101", channel="web",
      confirmation_id=cid, record=_record(["leg-1"]), decider_signed_in=True,
    )
    assert again == first
    with pytest.raises(TradeDecisionError) as refused:
      await store.record_trade_decision(
        tenant_storage_id="101", user_id="101", decider_id="101", channel="web",
        confirmation_id=cid, record=_record(["leg-1"]), decider_signed_in=False,
      )
    assert refused.value.code == "confirmation_id_reused"
    assert [row["decider_signed_in"] for row in _rows(store)] == [1]

  asyncio.run(scenario())


def test_two_users_in_one_tenant_ledger_neither_reuse_nor_supersede(tmp_path: Path) -> None:
  # The unplaced shape: one ledger holds two users under one tenant storage id.
  async def scenario() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    record = TradeRecord(
      act="place_order", instructions=(TradeInstruction.from_json(_place("leg-1")),),
    )
    cid = _cid()
    a_ref = await store.record_trade_decision(
      decider_signed_in=True,
      user_id="user-a", decider_id="user-a", confirmation_id=cid,
      tenant_storage_id="tenant-1", channel="web", record=record,
    )
    # User B resending A's confirmation id never receives A's reference.
    with pytest.raises(TradeDecisionError):
      await store.record_trade_decision(
        decider_signed_in=True,
        user_id="user-b", decider_id="user-b", confirmation_id=cid,
      tenant_storage_id="tenant-1", channel="web", record=record,
      )
    b_ref = await store.record_trade_decision(
      decider_signed_in=True,
      user_id="user-b", decider_id="user-b", confirmation_id=_cid(),
      tenant_storage_id="tenant-1", channel="web", record=record,
    )
    assert b_ref != a_ref
    with sqlite3.connect(store.path) as conn:
      rows = dict(conn.execute("SELECT reference, superseded_by FROM trade_decisions").fetchall())
    # B's decision on the same leg does not supersede A's.
    assert rows == {a_ref: None, b_ref: None}

  asyncio.run(scenario())
