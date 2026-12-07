"""A money call's ask records the act and Risk's instructions, and nothing else decides them.

Part 1 of the keeper-records-trade-decisions design: the request fields, their
storage, the remote wire, the create audit entry and the per-tool act declaration.
It maps nothing from Risk's served confirmation; that is the caller's (S3) and
passes a ``TradeRecord`` into request creation.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent.shared import server_policies  # noqa: E402
from agent.shared.server_policy_catalog import (  # noqa: E402
  PORTFOLIO_IRREVERSIBLE_TOOLS,
  PORTFOLIO_TRADE_ACTS,
)
from agent_gateway.approval_audit import ApprovalAuditEmitter, build_audit_entry  # noqa: E402
from agent_gateway.approval_policy import (  # noqa: E402
  ApprovalDecision,
  ApprovalRequest,
  RunContext,
  TradeInstruction,
  TradeRecord,
  approval_request_from_projection,
  approval_request_projection,
  build_approval_request,
  revalidate_approval_request,
  trade_act_for_tool,
)
from agent_gateway.approval_remote import (  # noqa: E402
  decode_operation_result,
  encode_operation_result,
)
from agent_gateway.approval_route import DurableLocalApprovalRoute  # noqa: E402
from agent_gateway.approval_store import SQLiteApprovalStore  # noqa: E402
from agent_gateway.registry_scope import RegistryScope  # noqa: E402
from agent_gateway.session import SessionStore  # noqa: E402
from agent_gateway.tool_dispatcher_approval_lifecycle import run_approval_lifecycle  # noqa: E402
from hank_model_transport import policy_imports  # noqa: E402

_PLACEMENT_TOOLS = (
  "execute_trade",
  "execute_basket_trade",
  "execute_option_trade",
  "execute_futures_roll",
)


def _hex(seed: str) -> str:
  return (seed * 64)[:64]


def _placement(index: int = 0) -> TradeInstruction:
  return TradeInstruction(
    instruction_id=f"instr-{index}",
    instruction_sha256=_hex("a"),
    disclosure_version="disclosure-v1",
    disclosure_sha256=_hex("b"),
  )


def _cancel() -> TradeInstruction:
  return TradeInstruction(
    instruction_id="cancel-1",
    instruction_sha256=_hex("c"),
    expires_at="2026-11-12T20:00:00Z",
  )


def _placement_record(count: int = 2) -> TradeRecord:
  return TradeRecord(
    act="place_order",
    instructions=tuple(_placement(index) for index in range(count)),
  )


def _request(record: TradeRecord | None = None, **overrides: Any) -> ApprovalRequest:
  fields: dict[str, Any] = {
    "approval_id": "approval-trade-1",
    "tool_call_id": "tool-trade-1",
    "parent_approval_id": None,
    "approval_chain_id": "approval-trade-1",
    "request_id": "run-1",
    "session_id": "session-1",
    "run_id": "run-1",
    "user_id": "alice",
    "profile": "analyst",
    "channel": "web",
    "tool_name": "execute_trade",
    "tool_class": "irreversible",
    "tool_args_redacted": {"preview_id": "p1"},
    "args_hash": "hash-1",
    "reason": "live order",
    "blast_radius_summary": "irreversible:execute_trade",
    "state": "pending_user",
    "requested_at": datetime(2034, 12, 31, tzinfo=UTC),
    "approval_constraint": "standard",
  }
  if record is not None:
    fields["trade_act"] = record.act
    fields["trade_instructions"] = record.instructions
  fields.update(overrides)
  return ApprovalRequest(**fields)


# --- the record's shape ------------------------------------------------------


@pytest.mark.parametrize(
  "build",
  [
    pytest.param(
      lambda: TradeRecord(act="cancel_order", instructions=(replace(_cancel(), disclosure_version="v", disclosure_sha256=_hex("d")),)),
      id="cancel-with-disclosure",
    ),
    pytest.param(
      lambda: TradeRecord(act="place_order", instructions=(replace(_placement(), disclosure_version=None, disclosure_sha256=None),)),
      id="placement-without-disclosure",
    ),
    pytest.param(
      lambda: TradeRecord(act="place_order", instructions=(replace(_placement(), disclosure_sha256=None),)),
      id="placement-with-half-a-disclosure",
    ),
    pytest.param(
      lambda: TradeRecord(act="place_order", instructions=(replace(_placement(), expires_at="2026-11-12T20:00:00Z"),)),
      id="placement-with-expiry",
    ),
    pytest.param(
      lambda: TradeRecord(act="cancel_order", instructions=(replace(_cancel(), expires_at=None),)),
      id="cancel-without-expiry",
    ),
    pytest.param(lambda: TradeRecord(act="place_order", instructions=()), id="zero-instructions"),
    pytest.param(
      lambda: TradeRecord(act="cancel_order", instructions=(_cancel(), replace(_cancel(), instruction_id="cancel-2"))),
      id="two-cancel-instructions",
    ),
    pytest.param(lambda: TradeRecord(act="sell_everything", instructions=(_placement(),)), id="unknown-act"),  # type: ignore[arg-type]
    pytest.param(lambda: replace(_placement(), instruction_sha256="A" * 64), id="uppercase-hex"),
    pytest.param(lambda: replace(_placement(), instruction_sha256="ab"), id="short-hex"),
    pytest.param(lambda: replace(_placement(), disclosure_sha256="g" * 64), id="non-hex-disclosure"),
    pytest.param(lambda: replace(_placement(), instruction_id=""), id="empty-id"),
    pytest.param(
      lambda: TradeRecord(act="place_order", instructions=(_placement(0), replace(_placement(1), instruction_id=_placement(0).instruction_id))),
      id="duplicate-instruction-id",
    ),
  ],
)
def test_invalid_shapes_are_refused(build: Any) -> None:
  with pytest.raises(ValueError):
    build()


def test_two_hundred_fifty_instructions_are_the_bound() -> None:
  rebalance = TradeRecord(act="place_order", instructions=tuple(_placement(i) for i in range(75)))
  assert len(rebalance.instructions) == 75
  record = TradeRecord(act="place_order", instructions=tuple(_placement(i) for i in range(250)))
  assert len(record.instructions) == 250

def test_request_holds_both_trade_fields_or_neither() -> None:
  record = _placement_record()
  with pytest.raises(ValueError):
    _request(trade_act="place_order")
  with pytest.raises(ValueError):
    _request(trade_instructions=record.instructions)
  with pytest.raises(ValueError):
    _request(trade_act="cancel_order", trade_instructions=record.instructions)
  assert _request().trade_record is None
  assert _request(record).trade_record == record
  # An invalid combination built by `replace` is refused when the request is re-validated.
  with pytest.raises(ValueError):
    revalidate_approval_request(replace(_request(), trade_act="place_order"))


def test_canonical_json_round_trips_and_parse_refuses_what_is_not_the_form() -> None:
  for record in (_placement_record(), TradeRecord(act="cancel_order", instructions=(_cancel(),))):
    assert TradeRecord.from_json(json.loads(json.dumps(record.to_json()))) == record
  good = _placement_record(1).to_json()
  for bad in (
    None,
    [],
    {**good, "extra": 1},
    {"act": "place_order"},
    {**good, "act": 3},
    {**good, "instructions": "x"},
    {**good, "instructions": [None]},
    {**good, "instructions": [{**good["instructions"][0], "unknown": "x"}]},
    {**good, "instructions": [{**good["instructions"][0], "disclosure_version": 3}]},
    {**good, "instructions": [{"instruction_id": "i"}]},
  ):
    with pytest.raises((ValueError, TypeError)):
      TradeRecord.from_json(bad)


# --- the lifecycle and the ledger -------------------------------------------


class _Stop(Exception):
  pass


def test_ask_created_through_the_lifecycle_records_the_act_and_instructions(tmp_path: Path) -> None:
  record = _placement_record(3)

  async def scenario() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    seen: list[ApprovalRequest] = []

    class _Policy:
      async def decide(self, *, payload: Any, request: ApprovalRequest, run_context: RunContext) -> ApprovalDecision:
        _ = payload, request, run_context
        return ApprovalDecision(outcome="request_user_approval", reason="live order", expiry_seconds=600)

    async def wait(request: ApprovalRequest, *_args: Any, **_kwargs: Any) -> Any:
      seen.append(request)
      raise _Stop

    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    with pytest.raises(_Stop):
      await run_approval_lifecycle(
        route=DurableLocalApprovalRoute(store, _Policy(), session),
        session=session,
        producer_session=session,
        executable_capture=None,
        tool_call_id="tool-1",
        tool_name="execute_basket_trade",
        tool_input={"preview_ids": ["p1"]},
        qualifier="execute_basket_trade",
        reason="live order",
        allow_persistent=False,
        trade_record=record,
        resolve_run_context_fn=lambda: RunContext(
          user_id="alice",
          request_id="request-1",
          registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
        ),
        current_skill_admission_fn=lambda: None,
        redact_for_approval_request_fn=lambda _name, _input: ({}, "hash"),
        resolve_tool_class_fn=lambda _name: "irreversible",
        await_user_approval_via_pending_tools_fn=wait,
      )

    [asked] = seen
    assert asked.trade_record == record
    stored = await store.get(asked.approval_id)
    assert stored is not None
    assert stored.trade_act == "place_order"
    assert stored.trade_instructions == record.instructions
    assert stored.trade_record == record
    with sqlite3.connect(store.path) as conn:
      [(text,)] = conn.execute("SELECT trade_record_json FROM approval_requests").fetchall()
    assert json.loads(text) == record.to_json()
    # The record rides every later state change of the same request.
    decided = await store.transition_state(
      asked.approval_id, "denied", expected_state_version=stored.state_version,
    )
    assert decided.trade_record == record

  asyncio.run(scenario())


def test_the_lifecycle_without_a_record_stores_none(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request = build_approval_request(
      tool_call_id="tool-1",
      tool_name="memory_write",
      tool_class="state_write",
      tool_args_redacted={},
      args_hash="h",
      run_context=RunContext(
        user_id="alice",
        request_id="request-1",
        registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
      ),
    )
    assert request.trade_record is None
    await store.create(request)
    stored = await store.get(request.approval_id)
    assert stored is not None and stored.trade_record is None
    with sqlite3.connect(store.path) as conn:
      assert conn.execute("SELECT trade_record_json FROM approval_requests").fetchone() == (None,)

  asyncio.run(scenario())


def test_create_or_get_by_approval_id_keeps_the_first_record(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    first = _request(_placement_record(2))
    stored, created = await store.create_or_get_by_approval_id(first)
    assert created and stored.trade_record == first.trade_record
    other = TradeRecord(
      act="place_order",
      instructions=(replace(_placement(9), instruction_sha256=_hex("e")),),
    )
    again, created_again = await store.create_or_get_by_approval_id(_request(other))
    assert not created_again
    assert again.trade_record == first.trade_record
    reread = await store.get(first.approval_id)
    assert reread is not None and reread.trade_record == first.trade_record
    bare, created_bare = await store.create_or_get_by_approval_id(_request())
    assert not created_bare and bare.trade_record == first.trade_record

  asyncio.run(scenario())


def test_a_ledger_from_before_the_column_opens_and_reads_none(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    await store.create(_request())
    with sqlite3.connect(store.path) as conn:
      conn.execute("ALTER TABLE approval_requests DROP COLUMN trade_record_json")
    reopened = SQLiteApprovalStore(store.path)
    loaded = await reopened.get("approval-trade-1")
    assert loaded is not None and loaded.trade_record is None
    with sqlite3.connect(store.path) as conn:
      columns = {row[1] for row in conn.execute("PRAGMA table_info(approval_requests)")}
    assert "trade_record_json" in columns
    # A request created on the migrated ledger records its record.
    created = await reopened.create(_request(_placement_record(1), approval_id="approval-trade-2"))
    loaded_new = await reopened.get(created.approval_id)
    assert loaded_new is not None and loaded_new.trade_record == created.trade_record

  asyncio.run(scenario())


def test_a_stored_record_that_is_not_canonical_refuses_the_row(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    await store.create(_request(_placement_record(1)))
    with sqlite3.connect(store.path) as conn:
      conn.execute("UPDATE approval_requests SET trade_record_json = ?", ('{"act": "place_order"}',))
    with pytest.raises(ValueError):
      await store.get("approval-trade-1")

  asyncio.run(scenario())


def test_projection_round_trips_the_record() -> None:
  record = _placement_record(2)
  projected = approval_request_projection(_request(record))
  assert projected["trade_act"] == "place_order"
  assert approval_request_from_projection(projected) == _request(record)
  assert approval_request_from_projection(approval_request_projection(_request())) == _request()


# --- the remote wire ---------------------------------------------------------


def test_the_remote_wire_round_trips_the_fields() -> None:
  for record in (_placement_record(3), TradeRecord(act="cancel_order", instructions=(_cancel(),))):
    request = _request(record)
    body = encode_operation_result("request.create", request)
    wire = json.loads(body)["result"]
    assert wire["trade_act"] == record.act
    assert [item["instruction_id"] for item in wire["trade_instructions"]] == [
      item.instruction_id for item in record.instructions
    ]
    decoded = decode_operation_result("request.create", body)
    assert decoded == request
    assert decoded.trade_record == record


def test_the_encoder_omits_the_fields_when_none_and_a_decoder_without_them_still_decodes() -> None:
  body = encode_operation_result("request.create", _request())
  wire = json.loads(body)["result"]
  assert "trade_act" not in wire and "trade_instructions" not in wire
  decoded = decode_operation_result("request.create", body)
  assert decoded == _request()
  assert decoded.trade_record is None


def test_the_decoder_refuses_a_half_a_record_and_a_bad_instruction() -> None:
  wire = json.loads(encode_operation_result("request.create", _request(_placement_record(1))))
  half = json.loads(json.dumps(wire))
  half["result"].pop("trade_instructions")
  with pytest.raises(Exception):
    decode_operation_result("request.create", json.dumps(half).encode())
  bad = json.loads(json.dumps(wire))
  bad["result"]["trade_instructions"][0]["instruction_sha256"] = "not-hex"
  with pytest.raises(Exception):
    decode_operation_result("request.create", json.dumps(bad).encode())
  unknown = json.loads(json.dumps(wire))
  unknown["result"]["trade_instructions"][0]["bearer"] = "x"
  with pytest.raises(Exception):
    decode_operation_result("request.create", json.dumps(unknown).encode())


# --- the create audit entry --------------------------------------------------


class _Writer:
  def __init__(self) -> None:
    self.entries: list[Any] = []

  async def write(self, entry: Any) -> None:
    self.entries.append(entry)


def test_the_create_audit_entry_carries_the_act_and_each_id_and_digest_only(tmp_path: Path) -> None:
  record = _placement_record(2)

  async def scenario() -> None:
    writer = _Writer()
    emitter = ApprovalAuditEmitter(writer=writer, deployment_secret=b"secret", key_id="k1")
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3", audit_emitter=emitter)
    await store.create(_request(record))
    [created] = [entry for entry in writer.entries if entry.event_type == "request_created"]
    assert created.trade_act == "place_order"
    assert created.trade_instructions == [
      {"instruction_id": item.instruction_id, "instruction_sha256": item.instruction_sha256}
      for item in record.instructions
    ]
    dumped = json.dumps(created.to_json_dict())
    for item in record.instructions:
      assert item.disclosure_sha256 is not None and item.disclosure_sha256 not in dumped
      assert item.disclosure_version is not None and item.disclosure_version not in dumped
    # Later events of the request do not repeat the record.
    await store.transition_state("approval-trade-1", "denied", expected_state_version=0)
    later = [entry for entry in writer.entries if entry.event_type != "request_created"]
    assert later and all(entry.trade_act is None and entry.trade_instructions is None for entry in later)

  asyncio.run(scenario())


def test_an_entry_for_a_request_with_no_record_has_no_trade_keys() -> None:
  entry = build_audit_entry(
    raw_tool_args={},
    deployment_secret=b"secret",
    key_id="k1",
    event_type="request_created",
    request=_request(),
  )
  payload = entry.to_json_dict()
  assert "trade_act" not in payload and "trade_instructions" not in payload


# --- the act, declared per tool ---------------------------------------------


@pytest.fixture
def money_policy() -> Any:
  previous = policy_imports.load_server_policy_module()
  policy_imports.configure_server_policy(server_policies)
  yield server_policies
  policy_imports.configure_server_policy(previous)


def test_every_money_tool_declares_its_act_and_a_non_money_tool_has_none(money_policy: Any) -> None:
  for tool in _PLACEMENT_TOOLS:
    assert trade_act_for_tool(tool) == "place_order"
    assert trade_act_for_tool(tool, "portfolio-trades-mcp") == "place_order"
  assert trade_act_for_tool("cancel_order") == "cancel_order"
  for tool in ("get_positions", "preview_trade", "memory_write", "place_order", ""):
    assert trade_act_for_tool(tool) is None
  assert trade_act_for_tool("execute_trade", "portfolio-reads-mcp") is None


def test_the_act_has_no_default_without_a_policy() -> None:
  previous = policy_imports.load_server_policy_module()
  policy_imports.configure_server_policy(None)
  try:
    assert trade_act_for_tool("execute_trade") is None
  finally:
    policy_imports.configure_server_policy(previous)


def test_declared_acts_are_exactly_the_irreversible_money_tools() -> None:
  assert set(PORTFOLIO_TRADE_ACTS) == set(PORTFOLIO_IRREVERSIBLE_TOOLS)
  assert PORTFOLIO_TRADE_ACTS["cancel_order"] == "cancel_order"
  assert {PORTFOLIO_TRADE_ACTS[tool] for tool in _PLACEMENT_TOOLS} == {"place_order"}
  declared = {
    tool: policy.trade_act_by_tool[tool]
    for policy in server_policies.MCP_SERVER_POLICIES.values()
    for tool in policy.trade_act_by_tool
  }
  assert declared == dict(PORTFOLIO_TRADE_ACTS)
  for policy in server_policies.MCP_SERVER_POLICIES.values():
    assert set(policy.trade_act_by_tool) <= policy.irreversible_tools


def test_a_policy_refuses_an_act_on_a_tool_that_is_not_irreversible_or_not_an_act() -> None:
  with pytest.raises(ValueError):
    server_policies.ServerPolicy(trade_act_by_tool={"get_positions": "place_order"})
  with pytest.raises(ValueError):
    server_policies.ServerPolicy(
      irreversible_tools=frozenset({"execute_trade"}),
      trade_act_by_tool={"execute_trade": "sell_everything"},
    )


def test_the_approvals_api_shows_each_instruction_in_its_own_form() -> None:
  from agent_gateway.approvals import _approval_request_to_dict

  cancel = _approval_request_to_dict(
    _request(TradeRecord(act="cancel_order", instructions=(_cancel(),)))
  )
  assert cancel["trade_act"] == "cancel_order"
  assert cancel["trade_instructions"] == [_cancel().to_json()]
  assert "disclosure_sha256" not in cancel["trade_instructions"][0]
  placement = _approval_request_to_dict(_request(_placement_record(1)))
  assert "expires_at" not in placement["trade_instructions"][0]
  plain = _approval_request_to_dict(_request())
  assert "trade_act" not in plain and "trade_instructions" not in plain


def test_update_request_keeps_the_record_and_refuses_a_changed_one(tmp_path: Path) -> None:
  async def scenario() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    stored = await store.create(_request(_placement_record(2)))
    kept = await store.update_request(replace(stored, reason="reworded"))
    assert kept.trade_record == stored.trade_record
    changed = replace(stored, trade_instructions=(_placement(7),))
    with pytest.raises(ValueError, match="immutable"):
      await store.update_request(changed)
    with pytest.raises(ValueError, match="immutable"):
      await store.update_request(replace(stored, trade_act=None, trade_instructions=None))
    reread = await store.get(stored.approval_id)
    assert reread is not None and reread.trade_record == stored.trade_record

  asyncio.run(scenario())
