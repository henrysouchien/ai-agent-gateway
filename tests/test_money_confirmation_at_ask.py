"""A money call's ask carries what Risk served, or there is no ask.

The dispatcher reads Risk's confirmation for a money call at the ask, through the
same MCP client the call itself uses, and puts it on the ask as ``confirmation``.
With none, the call is refused as ``confirmation_unavailable`` with a reason: no
ask is raised and nothing is parked. A stub MCP client records every call.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from agent_gateway import EventLog, ToolDispatcher
from agent_gateway.admission import capture_job_context, root_context
from agent_gateway.approval_policy import RunContext, TradeInstruction
from agent_gateway.agent_session_log import AgentSessionLog
from agent_gateway.approval_route import (
  NoApprovalRoute,
  ParentDelegatedApprovalRoute,
  child_approval_route,
)
from agent_gateway.autonomous_approval_channel import AutonomousApprovalChannelChild
from agent_gateway.execution_identity import DispatchIdentity
from agent_gateway.registry_scope import RegistryScope
from agent_gateway.mcp_client import McpInvocationReport
from agent_gateway.money_confirmation import PAPER_ORDER_KEYS
from agent_gateway.tool_dispatcher import _ExecutionClaim
from agent_gateway.tool_dispatcher_approval_lifecycle import (
  ApprovalPark,
  hash_approval_arguments,
)
from agent_gateway.tool_policy_registry import PreparedToolCall
from agent_gateway.tool_redaction import (
  CONFIRMATION_KEY,
  DISPATCHER_ONLY_APPROVAL_KEYS,
  dispatcher_only_keys_in,
)
from gateway_test_support.approval_policy_test_support import launching_under
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
from gateway_test_support.host_policy import owner_session_host_policy
from gateway_test_support.money_call_claim_support import (
  CANCEL_CONFIRMATION_TOOL,
  CANCEL_TOOL,
  MONEY_SERVER,
  MONEY_TOOL,
  READS_SERVER,
  TRADE_CONFIRMATION_TOOL,
  MoneyCallHarness,
  RecordingRiskMcp,
  cancel_reply,
  money_call_harness,
  money_gateway_session,
  declare_money_policy,
  placement_reply,
)

_ERROR_NOT_FOUND = {
  "status": "error",
  "error_code": "trade_preview_not_found",
  "message": "One or more previews were not found",
}
_ERROR_INVALID = {
  "status": "error",
  "error_code": "trade_preview_invalid",
  "message": "Preview cannot be approved; create a new preview",
}
_CANCEL_ARGS = {"account_id": "acct-1", "order_id": "ord-1"}


def _reads(replies: dict[str, Any]) -> Any:
  """A Risk stub answering each preview id from ``replies`` (a reply, or an exception)."""

  def answer(name: str, arguments: dict[str, Any]) -> tuple[Any, Any]:
    key = arguments["preview_id"] if name == TRADE_CONFIRMATION_TOOL else name
    reply = replies[key]
    if isinstance(reply, BaseException):
      raise reply
    if isinstance(reply, tuple):
      return reply
    return reply, None

  return answer


def _harness(tmp_path: Path, mcp: RecordingRiskMcp, **kwargs: Any) -> MoneyCallHarness:
  return money_call_harness(tmp_path, mcp, **kwargs)


def _asks(harness: MoneyCallHarness) -> list[dict[str, Any]]:
  return [
    entry.event
    for entry in harness.event_log.entries
    if entry.event.get("type") == "tool_approval_request"
  ]


async def _approval_rows(harness: MoneyCallHarness) -> int:
  with harness.store._connection() as conn:
    return int(conn.execute("SELECT COUNT(*) AS n FROM approval_requests").fetchone()["n"])


async def _refusal(harness: MoneyCallHarness, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
  """Dispatch a money call that must be refused at the ask: no ask, nothing parked, nothing sent."""

  result, error = await harness.dispatcher.dispatch_prepared(
    "call-1", tool, PreparedToolCall(arguments),
  )
  assert result is None
  assert error is not None
  assert error["code"] == "confirmation_unavailable"
  assert harness.mcp.sent == []
  assert harness.session.pending_tools == {}
  assert _asks(harness) == []
  assert await _approval_rows(harness) == 0
  return error


@pytest.fixture(autouse=True)
def _money_classes(owner_session_host_policy: Any) -> None:
  declare_money_policy(owner_session_host_policy)


def test_placement_confirmation_is_read_once_under_the_calls_identity_and_rides_the_ask(
  tmp_path: Path,
) -> None:
  async def scenario() -> None:
    harness = _harness(
      tmp_path,
      RecordingRiskMcp(),
      mcp_meta_inject_servers=frozenset({MONEY_SERVER, READS_SERVER}),
      risk_user_id=42,
      channel="web",
    )
    park = await harness.park("call-1", {"preview_id": "p1"})
    [read] = harness.mcp.reads
    assert read["name"] == TRADE_CONFIRMATION_TOOL
    assert read["arguments"] == {"preview_id": "p1"}
    assert read["allow_uncertain_replay"] is False

    request = await harness.store.get(park.approval_id)
    assert request is not None
    confirmation = request.tool_args_redacted[CONFIRMATION_KEY]
    assert confirmation == {
      "act": "placement",
      "tool": MONEY_TOOL,
      "disclosure": {
        "disclosure_body": "Estimates are not guaranteed.",
        "consent_line": "I consent to proceed without exact figures.",
        "version": "2026-08-01",
        "disclosure_text_sha256": "d" * 64,
      },
      "previews": [{
        "preview_id": "p1",
        "instruction_sha256": "a" * 64,
        "is_executable": True,
        "category": "equity",
        "ticker": "SGOV",
        "side": "BUY",
        "quantity": 10,
        "order_type": "Market",
        "limit_price": None,
        "stop_price": None,
        "time_in_force": "Day",
        "estimated_price": 100.25,
        "estimated_total": 1002.5,
        "estimated_commission": 0.0,
        "price_currency": "USD",
        "commission_currency": "USD",
        "fee_unknown": False,
        "execution_price_uncertain": False,
        "status": "pending",
      }],
    }
    # The published document's hash is never what a request records.
    assert "content_sha256" not in json.dumps(confirmation)
    # The ask event the person is shown carries the same confirmation.
    [ask] = _asks(harness)
    assert ask["tool_input"][CONFIRMATION_KEY] == confirmation
    # The hash binds the model's input: the confirmation is set after hashing.
    assert request.args_hash == hash_approval_arguments({"preview_id": "p1"})

    await harness.decide(park)
    await harness.execute(park)
    [sent] = harness.mcp.sent
    # The read carried the identity and meta the money call itself is sent under.
    approval_keys = {"hank/approval-id", "hank/approval-claim"}
    assert read["meta"] == {k: v for k, v in sent["meta"].items() if k not in approval_keys}
    assert read["meta"]["user_id"] == "42"
    assert sent["arguments"] == {"preview_id": "p1"}
    # The decided call is not asked again, so Risk is not read again.
    assert len(harness.mcp.reads) == 1

  asyncio.run(scenario())


@pytest.mark.parametrize(
  ("tool", "arguments"),
  [
    ("execute_option_trade", {"preview_id": "p1"}),
    ("execute_futures_roll", {"preview_id": "p1"}),
  ],
)
def test_option_and_roll_confirm_one_preview_each(
  tmp_path: Path, tool: str, arguments: dict[str, Any],
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park("call-1", arguments, tool_name=tool)
    assert [r["arguments"] for r in harness.mcp.reads] == [{"preview_id": "p1"}]
    request = await harness.store.get(park.approval_id)
    assert request is not None
    assert request.tool_args_redacted[CONFIRMATION_KEY]["tool"] == tool

  asyncio.run(scenario())


def test_figures_carry_risks_marks_and_an_unknown_fee_is_never_a_zero(tmp_path: Path) -> None:
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({"p1": placement_reply(
      "p1", fee_unknown=True, execution_price_uncertain=True, estimated_commission=None,
    )}))
    harness = _harness(tmp_path, mcp)
    park = await harness.park("call-1", {"preview_id": "p1"})
    request = await harness.store.get(park.approval_id)
    assert request is not None
    [preview] = request.tool_args_redacted[CONFIRMATION_KEY]["previews"]
    assert preview["fee_unknown"] is True
    assert preview["execution_price_uncertain"] is True
    assert preview["estimated_commission"] is None
    assert preview["estimated_price"] == 100.25

  asyncio.run(scenario())


@pytest.mark.parametrize(
  ("reply", "reason", "extra"),
  [
    (
      (None, {"code": "server_unavailable", "message": "boom"}),
      "risk_unreachable", {},
    ),
    (TimeoutError(), "risk_unreachable", {}),
    (_ERROR_NOT_FOUND, "preview_not_found", {"risk_message": "One or more previews were not found"}),
    (
      _ERROR_INVALID,
      "preview_invalid",
      {"risk_message": "Preview cannot be approved; create a new preview"},
    ),
    (
      {"status": "error", "error_code": "something_else", "message": "odd"},
      "preview_invalid", {"risk_message": "odd"},
    ),
    (placement_reply("p1", is_executable=False, status="expired"), "preview_not_executable",
     {"risk_status": "expired"}),
    (placement_reply("p1", is_executable=False, status="executed"), "preview_not_executable",
     {"risk_status": "executed"}),
    ({"unexpected": True}, "confirmation_incomplete", {}),
    ("not a mapping", "confirmation_incomplete", {}),
    (placement_reply("p1", instruction_sha256=""), "confirmation_incomplete", {}),
    (placement_reply("p1", is_executable="yes"), "confirmation_incomplete", {}),
    (placement_reply("another-preview"), "confirmation_incomplete", {}),
    (placement_reply("p1", disclosure=None), "confirmation_incomplete", {}),
    (
      placement_reply("p1", disclosure={"disclosure_body": "text", "version": "v"}),
      "confirmation_incomplete", {},
    ),
    (
      placement_reply("p1", disclosure={
        "disclosure_body": "", "version": "v", "disclosure_text_sha256": "d" * 64,
      }),
      "confirmation_incomplete", {},
    ),
  ],
)
def test_each_reason_gives_no_ask_and_nothing_parked(
  tmp_path: Path, reply: Any, reason: str, extra: dict[str, Any],
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp(read_reply=_reads({"p1": reply})))
    error = await _refusal(harness, MONEY_TOOL, {"preview_id": "p1"})
    assert error["data"]["reason"] == reason
    assert error["data"]["tool"] == MONEY_TOOL
    assert error["data"]["preview_id"] == "p1"
    for key, value in extra.items():
      assert error["data"][key] == value
    assert reason in error["message"]
    # Only the preview id is named: no other argument rides the refusal.
    assert set(error["data"]) <= {
      "reason", "tool", "preview_id", "risk_message", "risk_status",
    }
    assert len(harness.mcp.reads) == 1

  asyncio.run(scenario())


def test_a_reply_with_the_digest_but_not_executable_gets_no_ask(tmp_path: Path) -> None:
  async def scenario() -> None:
    reply = placement_reply("p1", is_executable=False, status="expired")
    assert reply["instruction_sha256"] and reply["disclosure"]["disclosure_text_sha256"]
    harness = _harness(tmp_path, RecordingRiskMcp(read_reply=_reads({"p1": reply})))
    error = await _refusal(harness, MONEY_TOOL, {"preview_id": "p1"})
    assert error["data"]["reason"] == "preview_not_executable"
    assert error["data"]["risk_status"] == "expired"

  asyncio.run(scenario())


def test_the_confirmation_server_not_serving_the_read_is_risk_unreachable(tmp_path: Path) -> None:
  class _NoReadsServer(RecordingRiskMcp):
    def resolve_tool_name(self, server_name: str, original_name: str) -> str | None:
      return None

  async def scenario() -> None:
    harness = _harness(tmp_path, _NoReadsServer())
    error = await _refusal(harness, MONEY_TOOL, {"preview_id": "p1"})
    assert error["data"]["reason"] == "risk_unreachable"
    assert harness.mcp.reads == []

  asyncio.run(scenario())


@pytest.mark.parametrize("arguments", [{}, {"preview_id": ""}, {"preview_id": 7}])
def test_a_placement_that_names_no_preview_is_incomplete_and_reads_nothing(
  tmp_path: Path, arguments: dict[str, Any],
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    error = await _refusal(harness, MONEY_TOOL, arguments)
    assert error["data"]["reason"] == "confirmation_incomplete"
    assert harness.mcp.reads == []

  asyncio.run(scenario())


def test_cancel_with_instruction_fields_and_no_disclosure_is_asked_once(tmp_path: Path) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park("call-1", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    [read] = harness.mcp.reads
    assert read["name"] == CANCEL_CONFIRMATION_TOOL
    assert read["arguments"] == _CANCEL_ARGS
    assert read["allow_uncertain_replay"] is False

    request = await harness.store.get(park.approval_id)
    assert request is not None
    confirmation = request.tool_args_redacted[CONFIRMATION_KEY]
    assert confirmation == {
      "act": "cancel",
      "tool": CANCEL_TOOL,
      "instruction_id": "11111111-1111-4111-8111-111111111111",
      "instruction_sha256": "b" * 64,
      "expires_at": "2099-01-01T00:00:00Z",
      "provider": "ibkr",
      "brokerage_order_id": "brk-77",
      "order": {"ticker": "SGOV", "side": "BUY", "quantity": 10, "status": "OPEN"},
      "order_statement": None,
    }
    assert "account_id" not in confirmation
    assert "disclosure" not in confirmation
    [ask] = _asks(harness)
    assert ask["tool_input"][CONFIRMATION_KEY]["instruction_id"] == confirmation["instruction_id"]
    assert ask["tool_input"][CONFIRMATION_KEY]["expires_at"] == confirmation["expires_at"]

    # One compose per ask: deciding and running the call composes no more.
    await harness.decide(park)
    await harness.execute(park)
    assert len(harness.mcp.reads) == 1
    [sent] = harness.mcp.sent
    assert sent["arguments"] == _CANCEL_ARGS

  asyncio.run(scenario())


def test_cancel_of_an_order_risk_holds_no_record_of_shows_risks_statement(tmp_path: Path) -> None:
  async def scenario() -> None:
    statement = "Risk holds no record of this order."
    mcp = RecordingRiskMcp(read_reply=_reads({
      CANCEL_CONFIRMATION_TOOL: cancel_reply(order=None, order_statement=statement),
    }))
    harness = _harness(tmp_path, mcp)
    park = await harness.park("call-1", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    request = await harness.store.get(park.approval_id)
    assert request is not None
    confirmation = request.tool_args_redacted[CONFIRMATION_KEY]
    assert confirmation["order"] is None
    assert confirmation["order_statement"] == statement

  asyncio.run(scenario())


@pytest.mark.parametrize(
  ("reply", "reason"),
  [
    (
      {"status": "error", "message": "Trading is disabled"},
      "cancel_not_confirmable",
    ),
    ((None, {"code": "server_unavailable", "message": "down"}), "risk_unreachable"),
    (RuntimeError("transport"), "risk_unreachable"),
    (cancel_reply(instruction_id=""), "confirmation_incomplete"),
    (cancel_reply(instruction_sha256=None), "confirmation_incomplete"),
    (cancel_reply(expires_at=""), "confirmation_incomplete"),
    ([], "confirmation_incomplete"),
  ],
)
def test_cancel_without_a_confirmation_gets_no_ask(
  tmp_path: Path, reply: Any, reason: str,
) -> None:
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({CANCEL_CONFIRMATION_TOOL: reply}))
    harness = _harness(tmp_path, mcp)
    error = await _refusal(harness, CANCEL_TOOL, dict(_CANCEL_ARGS))
    assert error["data"]["reason"] == reason
    assert error["data"]["order_id"] == "ord-1"
    if reason == "cancel_not_confirmable":
      assert error["data"]["risk_message"] == "Trading is disabled"
    assert len(harness.mcp.reads) == 1

  asyncio.run(scenario())


@pytest.mark.parametrize("arguments", [{"account_id": "acct-1"}, {}])
def test_a_cancel_naming_no_order_is_incomplete_and_composes_nothing(
  tmp_path: Path, arguments: dict[str, Any],
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    error = await _refusal(harness, CANCEL_TOOL, arguments)
    assert error["data"]["reason"] == "confirmation_incomplete"
    assert harness.mcp.reads == []

  asyncio.run(scenario())


@pytest.mark.parametrize(
  "arguments",
  [{"order_id": "ord-1"}, {"account_id": "acct-1", "order_id": "ord-1"}],
)
def test_a_cancel_naming_an_order_composes_with_exactly_what_it_names(
  tmp_path: Path, arguments: dict[str, Any],
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park("call-1", dict(arguments), tool_name=CANCEL_TOOL)
    [read] = harness.mcp.reads
    assert read["name"] == CANCEL_CONFIRMATION_TOOL
    assert read["arguments"] == arguments
    request = await harness.store.get(park.approval_id)
    assert request is not None
    assert request.tool_args_redacted[CONFIRMATION_KEY]["act"] == "cancel"
    assert len(_asks(harness)) == 1

  asyncio.run(scenario())


_ACCOUNT_HANDLE = {
  "logical_account_id": "acc_7f3a",
  "account_name": "Joint brokerage",
  "account_name_source": "stated",
}


@pytest.mark.parametrize("handle", [_ACCOUNT_HANDLE, {}])
def test_a_cancel_confirmation_carries_the_account_handle_only_when_risk_names_it(
  tmp_path: Path, handle: dict[str, Any],
) -> None:
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({CANCEL_CONFIRMATION_TOOL: cancel_reply(**handle)}))
    harness = _harness(tmp_path, mcp)
    park = await harness.park("call-1", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    request = await harness.store.get(park.approval_id)
    assert request is not None
    confirmation = request.tool_args_redacted[CONFIRMATION_KEY]
    assert {key: confirmation[key] for key in _ACCOUNT_HANDLE if key in confirmation} == handle
    assert "account_id" not in confirmation

  asyncio.run(scenario())


def test_a_placement_preview_carries_the_account_handle_risk_names(tmp_path: Path) -> None:
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({"p1": placement_reply("p1", **_ACCOUNT_HANDLE)}))
    harness = _harness(tmp_path, mcp)
    park = await harness.park("call-1", {"preview_id": "p1"})
    request = await harness.store.get(park.approval_id)
    assert request is not None
    [preview] = request.tool_args_redacted[CONFIRMATION_KEY]["previews"]
    assert {key: preview.get(key) for key in _ACCOUNT_HANDLE} == _ACCOUNT_HANDLE

  asyncio.run(scenario())


@pytest.mark.parametrize(
  "preview_ids",
  ['["p1","p2"]', "p1, p2", ["p1", "p2"], '["p1", "", "p2", "p1"]'],
)
def test_basket_reads_once_per_preview_id_in_order(tmp_path: Path, preview_ids: Any) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park(
      "call-1", {"preview_ids": preview_ids}, tool_name="execute_basket_trade",
    )
    assert [r["arguments"] for r in harness.mcp.reads] == [
      {"preview_id": "p1"}, {"preview_id": "p2"},
    ]
    request = await harness.store.get(park.approval_id)
    assert request is not None
    confirmation = request.tool_args_redacted[CONFIRMATION_KEY]
    assert [p["preview_id"] for p in confirmation["previews"]] == ["p1", "p2"]
    # One disclosure for the whole call.
    assert confirmation["disclosure"]["version"] == "2026-08-01"

  asyncio.run(scenario())


def test_a_basket_with_one_failing_preview_is_refused_whole(tmp_path: Path) -> None:
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({
      "p1": placement_reply("p1"),
      "p2": placement_reply("p2", is_executable=False, status="expired"),
      "p3": placement_reply("p3"),
    }))
    harness = _harness(tmp_path, mcp)
    error = await _refusal(harness, "execute_basket_trade", {"preview_ids": '["p1","p2","p3"]'})
    assert error["data"]["reason"] == "preview_not_executable"
    assert error["data"]["preview_id"] == "p2"
    # The first failure ends the read: no card is built for part of a basket.
    assert [r["arguments"]["preview_id"] for r in harness.mcp.reads] == ["p1", "p2"]

  asyncio.run(scenario())


@pytest.mark.parametrize("preview_ids", ["", "123", '{"p1": 1}', None, 5, "[]", " , "])
def test_a_basket_whose_preview_ids_cannot_be_read_as_risk_reads_them_is_incomplete(
  tmp_path: Path, preview_ids: Any,
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    error = await _refusal(harness, "execute_basket_trade", {"preview_ids": preview_ids})
    assert error["data"]["reason"] == "confirmation_incomplete"
    assert harness.mcp.reads == []

  asyncio.run(scenario())


def test_a_basket_served_under_two_disclosures_is_refused(tmp_path: Path) -> None:
  async def scenario() -> None:
    other = placement_reply("p2")
    other["disclosure"] = {**other["disclosure"], "version": "2026-09-01"}
    mcp = RecordingRiskMcp(read_reply=_reads({"p1": placement_reply("p1"), "p2": other}))
    harness = _harness(tmp_path, mcp)
    error = await _refusal(harness, "execute_basket_trade", {"preview_ids": "p1,p2"})
    assert error["data"]["reason"] == "confirmation_incomplete"

  asyncio.run(scenario())


def test_a_model_supplied_confirmation_is_refused_at_entry_and_nothing_is_asked(tmp_path: Path) -> None:
  forged = {"act": "placement", "previews": [{"preview_id": "p1", "estimated_total": 0}]}

  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    result, error = await harness.dispatcher.dispatch(
      "call-1", MONEY_TOOL, {"preview_id": "p1", CONFIRMATION_KEY: forged},
    )
    assert result is None
    assert error is not None
    assert error["code"] == "dispatcher_only_key"
    assert CONFIRMATION_KEY in error["message"]
    assert _asks(harness) == []
    assert harness.mcp.sent == []

  asyncio.run(scenario())


def test_the_dispatcher_only_key_predicate_names_each_key_sorted() -> None:
  assert CONFIRMATION_KEY in DISPATCHER_ONLY_APPROVAL_KEYS
  assert dispatcher_only_keys_in({"preview_id": "p1", "confirmation": {"x": 1}}) == ["confirmation"]
  assert dispatcher_only_keys_in(
    {"planned_change_trusted": True, "confirmation": 1, "planned_change": {}, "x": 1}
  ) == ["confirmation", "planned_change", "planned_change_trusted"]
  assert dispatcher_only_keys_in({"preview_id": "p1"}) == []


def test_a_route_that_cannot_ask_reads_nothing(tmp_path: Path) -> None:
  mcp = RecordingRiskMcp()
  session = money_gateway_session()
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    role="owner",
    mcp_client=mcp,
    needs_approval=lambda *_args, **_kwargs: True,
    session=session,
    session_id=session.session_id,
    approval_route=NoApprovalRoute(),
    run_context=RunContext(
      user_id="alice", request_id="money-request",
      registry_scope=RegistryScope("run", "money-run", str(tmp_path / "registry")),
    ),
  )

  result, error = asyncio.run(dispatcher.dispatch_prepared(
    "call-1", MONEY_TOOL, PreparedToolCall({"preview_id": "p1"}),
  ))

  assert result is None
  assert error is not None
  assert error["code"] != "confirmation_unavailable"
  assert mcp.reads == []
  assert mcp.sent == []


def test_an_in_process_childs_ask_carries_the_confirmation_it_read(tmp_path: Path) -> None:
  """The child authors its own ask on its own dispatcher, so the same read covers it."""

  async def scenario() -> None:
    parent = _harness(tmp_path, RecordingRiskMcp())
    route = child_approval_route(parent.session.approval_route)
    admitted = parent.session.admitted_job_context
    assert admitted is not None
    context = replace(
      admitted, job_id="child-job", children=(), approval_route=route,
    )
    child = parent.dispatcher.fork_child(
      event_log=EventLog(), session_id="child-session",
      capability_bind=TEST_CAPABILITY_BIND,
      spawning_turn=parent.dispatcher.capture_spawning_turn(),
      identity=DispatchIdentity(context=context, session=parent.session, user_id="alice"),
      session=parent.session, approval_route=route,
    )
    with pytest.raises(ApprovalPark) as parked:
      await child.dispatch_prepared("call-child", MONEY_TOOL, PreparedToolCall({"preview_id": "p1"}))
    request = await parent.store.get(parked.value.approval_id)
    assert request is not None
    confirmation = request.tool_args_redacted[CONFIRMATION_KEY]
    assert confirmation["previews"][0]["instruction_sha256"] == "a" * 64
    assert [r["arguments"] for r in parent.mcp.reads] == [{"preview_id": "p1"}]

    # A child whose read fails raises no ask in the parent's ledger either.
    parent.mcp.read_reply = _reads({"p9": _ERROR_NOT_FOUND})
    result, error = await child.dispatch_prepared(
      "call-child-2", MONEY_TOOL, PreparedToolCall({"preview_id": "p9"}),
    )
    assert result is None
    assert error is not None
    assert error["data"]["reason"] == "preview_not_found"
    with parent.store._connection() as conn:
      assert conn.execute("SELECT COUNT(*) AS n FROM approval_requests").fetchone()["n"] == 1

  asyncio.run(scenario())


def test_a_detached_childs_ask_carries_the_confirmation_in_the_request_the_parent_records(
  tmp_path: Path,
) -> None:
  async def scenario() -> None:
    mcp = RecordingRiskMcp()
    session = money_gateway_session()
    capture_job_context(session, replace(
      root_context(session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None),
      job_id="bg_7",
    ))
    # A restorable child parks on its ask: it holds a durable journal to park into.
    session.agent_session_log = AgentSessionLog(path=tmp_path / "child-events.jsonl")
    captures: list[dict[str, Any]] = []

    async def write_private_capture(payload: dict[str, Any]) -> None:
      captures.append(payload)

    route = ParentDelegatedApprovalRoute(
      object.__new__(AutonomousApprovalChannelChild),
      session,
      private_capture_writer=write_private_capture,
    )
    session.approval_route = route
    events = EventLog()
    dispatcher = ToolDispatcher(
      capability_bind=TEST_CAPABILITY_BIND,
      mcp_client=mcp,
      needs_approval=lambda *_args: True,
      session=session,
      role="owner",
      approval_route=route,
      event_log=events,
      run_context=RunContext(
        user_id="alice", request_id="child-request",
        registry_scope=RegistryScope("run", "child-run", str(tmp_path / "registry")),
      ),
    )
    with pytest.raises(ApprovalPark):
      await dispatcher.dispatch_prepared(
        "call-child", MONEY_TOOL, PreparedToolCall({"preview_id": "p1"}),
      )
    [ask] = [e.event for e in events.entries if e.event.get("type") == "tool_approval_request"]
    confirmation = ask["tool_input"][CONFIRMATION_KEY]
    assert confirmation["act"] == "placement"
    # What the parent records is the request the child authored, confirmation included.
    assert ask["durable_request"]["tool_args_redacted"][CONFIRMATION_KEY] == confirmation
    # ...and the record the parent re-derives the act from: Risk's served instruction.
    assert ask["durable_request"]["trade_act"] == "place_order"
    assert ask["durable_request"]["trade_instructions"] == [{
      "instruction_id": "p1", "instruction_sha256": "a" * 64,
      "disclosure_version": "2026-08-01", "disclosure_sha256": "d" * 64,
    }]
    assert [r["arguments"] for r in mcp.reads] == [{"preview_id": "p1"}]
    assert mcp.sent == []

    mcp.read_reply = _reads({"p1": _ERROR_INVALID})
    assert len(mcp.reads) == 1
    result, error = await dispatcher.dispatch_prepared(
      "call-child-2", MONEY_TOOL, PreparedToolCall({"preview_id": "p1"}),
    )
    assert result is None
    assert error is not None
    assert error["data"]["reason"] == "preview_invalid"
    # No second ask was raised for the refused call.
    assert len([e for e in events.entries if e.event.get("type") == "tool_approval_request"]) == 1

  with launching_under("ask_all"):
    asyncio.run(scenario())


# --- the request records what Risk served, and the act is the tool's own ------


def _stored_trade_record(request: Any) -> tuple[Any, tuple[TradeInstruction, ...] | None]:
  return request.trade_act, request.trade_instructions


def test_a_placement_request_records_each_preview_risk_served_with_the_one_disclosure(
  tmp_path: Path,
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park("call-1", {"preview_id": "p1"})
    request = await harness.store.get(park.approval_id)
    assert request is not None
    # The disclosure hash is the text's (``d``), never the published document's (``c``).
    assert _stored_trade_record(request) == ("place_order", (
      TradeInstruction(
        instruction_id="p1", instruction_sha256="a" * 64,
        disclosure_version="2026-08-01", disclosure_sha256="d" * 64,
      ),
    ))

    mcp = RecordingRiskMcp(read_reply=_reads({
      "p1": placement_reply("p1", instruction_sha256="1" * 64),
      "p2": placement_reply("p2", instruction_sha256="2" * 64),
    }))
    basket = _harness(tmp_path / "basket", mcp)
    park = await basket.park(
      "call-2", {"preview_ids": '["p1","p2"]'}, tool_name="execute_basket_trade",
    )
    request = await basket.store.get(park.approval_id)
    assert request is not None
    # One instruction per preview, in the call's order, from what Risk served for each.
    assert _stored_trade_record(request) == ("place_order", tuple(
      TradeInstruction(
        instruction_id=preview_id, instruction_sha256=digest,
        disclosure_version="2026-08-01", disclosure_sha256="d" * 64,
      )
      for preview_id, digest in (("p1", "1" * 64), ("p2", "2" * 64))
    ))
    [ask] = _asks(basket)
    assert [p["preview_id"] for p in ask["tool_input"][CONFIRMATION_KEY]["previews"]] == ["p1", "p2"]

  asyncio.run(scenario())


def test_a_cancel_request_records_the_instruction_risk_composed_and_its_expiry(
  tmp_path: Path,
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park("call-1", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    request = await harness.store.get(park.approval_id)
    assert request is not None
    assert _stored_trade_record(request) == ("cancel_order", (
      TradeInstruction(
        instruction_id="11111111-1111-4111-8111-111111111111",
        instruction_sha256="b" * 64, expires_at="2099-01-01T00:00:00Z",
      ),
    ))
    assert len(harness.mcp.reads) == 1

  asyncio.run(scenario())


_MONEY_ARGUMENTS = {
  "execute_trade": {"preview_id": "p1"},
  "execute_option_trade": {"preview_id": "p1"},
  "execute_futures_roll": {"preview_id": "p1"},
  "execute_basket_trade": {"preview_ids": '["p1","p2"]'},
  CANCEL_TOOL: _CANCEL_ARGS,
}


async def _record_refusal(
  harness: MoneyCallHarness, tool: str, arguments: dict[str, Any], code: str,
) -> dict[str, Any]:
  """A money call the gateway refuses around its record: no ask, nothing parked, nothing sent."""

  result, error = await harness.dispatcher.dispatch_prepared(
    "call-1", tool, PreparedToolCall(arguments),
  )
  assert result is None
  assert error is not None
  assert error["code"] == code
  assert error["data"]["tool"] == tool
  assert harness.mcp.sent == []
  assert harness.session.pending_tools == {}
  assert _asks(harness) == []
  assert await _approval_rows(harness) == 0
  return error


@pytest.mark.parametrize("tool", sorted(_MONEY_ARGUMENTS))
def test_an_irreversible_money_tool_with_no_declared_act_is_refused_before_risk_is_read(
  tmp_path: Path, owner_session_host_policy: Any, tool: str,
) -> None:
  owner_session_host_policy.get_trade_act = lambda _name, _server=None: None

  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    await _record_refusal(harness, tool, dict(_MONEY_ARGUMENTS[tool]), "money_call_without_declared_act")
    # Undeclared, so nothing was composed or read: a cancel's read stores an instruction.
    assert harness.mcp.reads == []

  asyncio.run(scenario())


def test_a_declared_act_that_is_not_the_acts_of_what_risk_served_is_no_record(
  tmp_path: Path, owner_session_host_policy: Any,
) -> None:
  # The registration says this placement tool cancels; Risk served a placement.
  owner_session_host_policy.get_trade_act = lambda _name, _server=None: "cancel_order"

  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    await _record_refusal(harness, MONEY_TOOL, {"preview_id": "p1"}, "money_call_without_record")

  asyncio.run(scenario())


@pytest.mark.parametrize(
  ("tool", "replies"),
  [
    (MONEY_TOOL, {"p1": placement_reply("p1", instruction_sha256="not-a-digest")}),
    (CANCEL_TOOL, {CANCEL_CONFIRMATION_TOOL: cancel_reply(expires_at="2026-11-12T12:00:00")}),
    (CANCEL_TOOL, {CANCEL_CONFIRMATION_TOOL: cancel_reply(instruction_sha256="B" * 64)}),
  ],
  ids=["bad-digest", "expiry-with-no-timezone", "uppercase-digest"],
)
def test_a_confirmation_that_cannot_be_recorded_gets_no_ask(
  tmp_path: Path, tool: str, replies: dict[str, Any],
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp(read_reply=_reads(replies)))
    await _record_refusal(harness, tool, dict(_MONEY_ARGUMENTS[tool]), "money_call_without_record")
    assert harness.mcp.reads

  asyncio.run(scenario())


# --- the cancel's instruction id is the one the request recorded -------------

_RECORDED_INSTRUCTION = "11111111-1111-4111-8111-111111111111"
_FORGED_CANCEL_META = {
  "hank/approval-id": "forged-approval",
  "hank/approval-claim": "forged-claim",
  "hank/cancel-instruction-id": "forged-instruction",
}


def _binding_row(harness: MoneyCallHarness, approval_id: str) -> dict[str, Any]:
  with harness.store._connection() as conn:
    row = conn.execute(
      "SELECT * FROM approval_executable_bindings WHERE approval_id = ?", (approval_id,),
    ).fetchone()
  assert row is not None
  return dict(row)


def test_each_ask_reads_risk_anew_and_binds_nothing_to_the_paper_statement(tmp_path: Path) -> None:
  # Risk's `paper_order` states when Risk read the broker (`read_at`), so it is a different
  # object at every read. An ask records what its own read stated; the argument hash, the trade
  # record and the executable binding are of the call and of Risk's instruction digest, which
  # the statement is outside. Nothing is kept from an earlier read: a later ask that Risk does
  # not serve as paper is not paper, and whether it still is at the send is Risk's to refuse.
  stated = {
    "sentence": "This order is for account ****4567, at Interactive Brokers through this installation's paper connection.",
    "account": "****4567", "port_class": "paper", "route": "direct",
  }
  assert {*stated, "read_at"} == set(PAPER_ORDER_KEYS)
  read_times = ["2026-11-18T15:00:00+00:00", "2026-11-18T15:00:09.500000+00:00"]
  answers = iter([
    *(placement_reply("p1", paper_order={**stated, "read_at": read_at}) for read_at in read_times),
    placement_reply("p1"),
  ])
  mcp = RecordingRiskMcp(read_reply=lambda _name, _arguments: (next(answers), None))

  async def scenario() -> None:
    requests = []
    bindings = []
    for ask in ("first", "second", "third"):
      harness = _harness(tmp_path / ask, mcp)
      park = await harness.park("call-1", {"preview_id": "p1"})
      request = await harness.store.get(park.approval_id)
      assert request is not None
      requests.append(request)
      bindings.append(_binding_row(harness, park.approval_id))
    # One read of Risk per ask: no answer of an earlier read is served again.
    assert [read["arguments"] for read in mcp.reads] == [{"preview_id": "p1"}] * 3
    recorded = [request.tool_args_redacted[CONFIRMATION_KEY] for request in requests]
    assert [confirmation.get("paper") for confirmation in recorded] == [True, True, None]
    assert [
      confirmation["previews"][0].get("paper_order", {}).get("read_at") for confirmation in recorded
    ] == [*read_times, None]
    # What an approval is bound to is the same for all three: the statement is in none of it.
    for request, binding in zip(requests, bindings, strict=True):
      assert request.args_hash == hash_approval_arguments({"preview_id": "p1"})
      assert _stored_trade_record(request) == _stored_trade_record(requests[0])
      assert binding["request_args_hash"] == request.args_hash
      held = json.dumps(binding, default=str)
      assert all(read_at not in held for read_at in read_times) and "****4567" not in held

  asyncio.run(scenario())


def test_a_cancel_carries_the_instruction_id_its_request_recorded_not_its_arguments(
  tmp_path: Path,
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    arguments = {**_CANCEL_ARGS, "instruction_id": "from-arguments"}
    park = await harness.park("call-1", arguments, tool_name=CANCEL_TOOL)
    await harness.decide(park)
    await harness.execute(park)
    [sent] = harness.mcp.sent
    assert sent["meta"]["hank/cancel-instruction-id"] == _RECORDED_INSTRUCTION
    assert sent["meta"]["hank/approval-id"] == park.approval_id
    assert sent["meta"]["hank/approval-claim"] == harness.ledger_claim_token(park.approval_id)
    # The arguments ride as the model wrote them; the key is not one of them.
    assert sent["arguments"] == arguments

  asyncio.run(scenario())


def test_a_cancel_whose_request_recorded_no_instruction_carries_no_key(tmp_path: Path) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park("call-1", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    # A request raised before the record existed: Risk refuses a cancel naming no instruction.
    with harness.store._connection() as conn:
      conn.execute(
        "UPDATE approval_requests SET trade_record_json = NULL WHERE approval_id = ?",
        (park.approval_id,),
      )
      conn.commit()
    await harness.decide(park)
    await harness.execute(park)
    [sent] = harness.mcp.sent
    assert "hank/cancel-instruction-id" not in sent["meta"]
    assert sent["meta"]["hank/approval-id"] == park.approval_id

  asyncio.run(scenario())


def test_forged_cancel_meta_never_reaches_the_wire_and_only_a_cancel_names_an_instruction(
  tmp_path: Path,
) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    dispatcher = harness.dispatcher
    claim = _ExecutionClaim("approval-1", "token-1", _RECORDED_INSTRUCTION)
    await dispatcher._call_mcp_tool(
      CANCEL_TOOL, dict(_CANCEL_ARGS), meta=dict(_FORGED_CANCEL_META), claim=claim,
      invocation_report=McpInvocationReport(certainty="settled"),
    )
    # A claim that holds no instruction, under a forged key: the key is dropped, not kept.
    await dispatcher._call_mcp_tool(
      CANCEL_TOOL, dict(_CANCEL_ARGS), meta=dict(_FORGED_CANCEL_META),
      claim=_ExecutionClaim("approval-1", "token-1"),
      invocation_report=McpInvocationReport(certainty="settled"),
    )
    # A placement never names a cancel instruction, even from a claim that held one.
    await dispatcher._call_mcp_tool(
      MONEY_TOOL, {"preview_id": "p1"}, meta=dict(_FORGED_CANCEL_META), claim=claim,
      invocation_report=McpInvocationReport(certainty="settled"),
    )
    cancel, no_instruction, placement = harness.mcp.sent
    assert cancel["meta"]["hank/cancel-instruction-id"] == _RECORDED_INSTRUCTION
    assert cancel["meta"]["hank/approval-id"] == "approval-1"
    assert cancel["meta"]["hank/approval-claim"] == "token-1"
    assert "hank/cancel-instruction-id" not in no_instruction["meta"]
    assert no_instruction["meta"]["hank/approval-claim"] == "token-1"
    assert "hank/cancel-instruction-id" not in placement["meta"]
    assert "forged-instruction" not in json.dumps(harness.mcp.sent)

  asyncio.run(scenario())


# --- a cancel approved after its recorded expiry is refused before send ------


def test_a_cancel_approved_after_its_recorded_expiry_is_refused_with_nothing_claimed(
  tmp_path: Path,
) -> None:
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({
      CANCEL_CONFIRMATION_TOOL: cancel_reply(expires_at="2020-01-01T00:00:00Z"),
    }))
    harness = _harness(tmp_path, mcp)
    park = await harness.park("call-1", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    await harness.decide(park)
    result, error = await harness.execute(park)
    assert result is None
    assert error is not None and error["code"] == "instruction_lapsed"
    assert error["data"]["approval_id"] == park.approval_id
    assert error["data"]["next_call"]
    assert mcp.sent == []
    # Nothing was claimed: the binding is as the park left it, and no token exists.
    assert harness.ledger_claim_token(park.approval_id) is None
    assert _binding_row(harness, park.approval_id)["execution_state"] == "unclaimed"
    # Nothing was composed again: the person asks again for a new instruction.
    assert len(mcp.reads) == 1

  asyncio.run(scenario())


def test_a_cancel_approved_before_its_recorded_expiry_is_sent(tmp_path: Path) -> None:
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park("call-1", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    await harness.decide(park)
    await harness.execute(park)
    assert [sent["name"] for sent in harness.mcp.sent] == [CANCEL_TOOL]

  asyncio.run(scenario())


# --- the account a card prints: Risk's `masked_reference`, never `account_id` ------------


def _recorded(request: Any) -> dict[str, Any]:
  return request.tool_args_redacted[CONFIRMATION_KEY]


@pytest.mark.parametrize("masked", ["****1111", "****AB12", "****"])
def test_masked_reference_is_recorded_on_a_placement_and_a_cancel_as_risk_states_it(
  tmp_path: Path, masked: str,
) -> None:
  # Risk's `masked_reference_display(account_id)`: the whole mask, or bare stars for a reference
  # of four characters or fewer. It is the account text a card prints.
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({
      "p1": placement_reply("p1", masked_reference=masked),
      CANCEL_CONFIRMATION_TOOL: cancel_reply(masked_reference=masked),
    }))
    placement = _harness(tmp_path / "placement", mcp)
    park = await placement.park("call-1", {"preview_id": "p1"})
    request = await placement.store.get(park.approval_id)
    assert _recorded(request)["previews"][0]["masked_reference"] == masked
    cancel = _harness(tmp_path / "cancel", mcp)
    park = await cancel.park("call-2", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    request = await cancel.store.get(park.approval_id)
    recorded = _recorded(request)
    assert recorded["masked_reference"] == masked
    # Raw `account_id` is never copied onto the cancel confirmation (U-A2).
    assert "account_id" not in recorded
    [ask] = _asks(cancel)
    assert ask["tool_input"][CONFIRMATION_KEY]["masked_reference"] == masked

  asyncio.run(scenario())


def test_masked_reference_absent_is_accepted_for_the_pairing_window(tmp_path: Path) -> None:
  # A Risk revision before the key: the ask is raised and the record carries none. Removed, with
  # the parser's absent arm, when the pair's Risk floor is the revision that serves the key.
  async def scenario() -> None:
    placement = _harness(tmp_path / "placement", RecordingRiskMcp())
    park = await placement.park("call-1", {"preview_id": "p1"})
    assert "masked_reference" not in _recorded(await placement.store.get(park.approval_id))["previews"][0]
    cancel = _harness(tmp_path / "cancel", RecordingRiskMcp())
    park = await cancel.park("call-2", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    assert "masked_reference" not in _recorded(await cancel.store.get(park.approval_id))

  asyncio.run(scenario())


@pytest.mark.parametrize("served", [
  None, 7, True, "", "   ", ["****1111"], {"masked": "****1111"},
  # An account number, or anything Risk's mask does not answer, never reaches a card as masked.
  "U1111111", "DU1234567", "acct-1", "1111", "****11", "***1111", "****11111", "****abcd",
  " ****1111", "XXXX1111",
])
@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_a_masked_reference_in_any_other_form_refuses_the_read(
  tmp_path: Path, tool: str, served: Any,
) -> None:
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({
      "p1": placement_reply("p1", masked_reference=served),
      CANCEL_CONFIRMATION_TOOL: cancel_reply(masked_reference=served),
    }))
    harness = _harness(tmp_path, mcp)
    arguments = {"preview_id": "p1"} if tool == MONEY_TOOL else dict(_CANCEL_ARGS)
    error = await _refusal(harness, tool, arguments)
    nothing = "placed" if tool == MONEY_TOOL else "cancelled"
    assert error["message"] == (
      f"Tool '{tool}' could not be confirmed (confirmation_incomplete): the portfolio service's "
      f"masked account could not be read. Nothing was {nothing}."
    )
    assert error["data"]["reason"] == "confirmation_incomplete"
    assert error["data"]["statement"] == "masked_reference"

  asyncio.run(scenario())


# --- where an order goes: Risk's `route_sentence`, carried to the card as served ----------

_IBKR_ROUTE = "When you approve, Risk sends this order to Interactive Brokers for execution."


@pytest.mark.parametrize("route", [_IBKR_ROUTE, None])
def test_route_sentence_reaches_the_ask_as_risk_served_it(tmp_path: Path, route: str | None) -> None:
  # Risk's sentence for an order that does not go through SnapTrade; null for a SnapTrade order.
  async def scenario() -> None:
    mcp = RecordingRiskMcp(read_reply=_reads({"p1": placement_reply("p1", route_sentence=route)}))
    harness = _harness(tmp_path, mcp)
    park = await harness.park("call-1", {"preview_id": "p1"})
    assert _recorded(await harness.store.get(park.approval_id))["previews"][0]["route_sentence"] == route
    [ask] = _asks(harness)
    assert ask["tool_input"][CONFIRMATION_KEY]["previews"][0]["route_sentence"] == route

  asyncio.run(scenario())


def test_route_sentence_absent_raises_the_ask(tmp_path: Path) -> None:
  # A Risk revision before the key: the card draws no route line and nothing is refused.
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp())
    park = await harness.park("call-1", {"preview_id": "p1"})
    assert "route_sentence" not in _recorded(await harness.store.get(park.approval_id))["previews"][0]
    assert len(_asks(harness)) == 1

  asyncio.run(scenario())


# --- a cancel Risk refuses at the send reaches the person as Risk stated it --------------

_CANCEL_ACCOUNT_CHANGED = {
  "status": "error",
  "code": "trade.cancel_account_changed",
  "message": (
    "Nothing was cancelled. The account this installation would cancel this order under is not "
    "the one its confirmation named. List your orders again and cancel it from the new listing."
  ),
}


def test_a_cancel_risk_refuses_because_the_account_changed_shows_risks_code_and_sentence(
  tmp_path: Path,
) -> None:
  # Risk holds a cancel to the account its confirmation named, by the instruction id the gateway
  # sends. Its refusal is the call's own answer: the code and the sentence reach the person
  # whole, never folded into a failure of the gateway's.
  async def scenario() -> None:
    harness = _harness(tmp_path, RecordingRiskMcp(reply=(dict(_CANCEL_ACCOUNT_CHANGED), None)))
    park = await harness.park("call-1", dict(_CANCEL_ARGS), tool_name=CANCEL_TOOL)
    await harness.decide(park)
    result, error = await harness.execute(park)
    assert error is None
    assert result == _CANCEL_ACCOUNT_CHANGED
    [sent] = harness.mcp.sent
    # What Risk compares: the instruction the approved request recorded.
    assert sent["meta"]["hank/cancel-instruction-id"] == _RECORDED_INSTRUCTION

  asyncio.run(scenario())
