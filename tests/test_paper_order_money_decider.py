"""A development sign-in approves an order for a proven paper account on a paper instance, and no live order.

Henry's ruling ``PAPER-ACCOUNT-TESTS-RUN-UNATTENDED-2026-11-18``; the case
``docs/queue/a-development-witness-approves-an-order-to-a-proven-paper-account-at-the-gateway.md``.
The money decider's one keyword is computed by ``money_confirmation.witness_order_on_its_instance``
from the confirmation the ask recorded from Risk and the keeper's start fact, one value for both
kinds of witness order. Risk is a stub answering the read's own call shape; the keeper is a stub
transport answering the remote operation's shape.

Risk's ``paper_order`` is built here from ``money_confirmation.PAPER_ORDER_KEYS``, the one place
its key set is declared (PORTFOLIO's statement of 2026-11-18; Risk's half is not on a committed
tree). When Risk dumps its real answers they replace the hand-made ones below.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent_gateway.approval_policy import ApprovalRequest, TradeInstruction
from agent_gateway.approval_remote import (
  APPROVAL_REMOTE_PROTOCOL_VERSION,
  ApprovalRemoteMigrationIncomplete,
  ApprovalRemoteProtocolError,
  BoundApprovalRemoteClient,
  encode_remote_error,
)
from agent_gateway.approval_remote_store import (
  RemoteApprovalRequestStore,
  RuntimeExecutionAuditEmitter,
)
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.money_confirmation import (
  BASKET_TOOL,
  CANCEL_TOOL,
  PAPER_ORDER_KEYS,
  PAPER_WITNESS_DECISION,
  PRACTICE_WITNESS_DECISION,
  WITNESS_DECISIONS,
  MoneyConfirmationRefused,
  decided_by_witness,
  read_money_confirmation,
  recorded_witness_order,
  witness_order_on_its_instance,
)
from agent_gateway.witness_instance import WITNESS_KINDS, WitnessInstance, masked_account, witness_kind
from agent_gateway.single_user_policy import signed_in_person_may_decide
from agent_gateway.tool_redaction import CONFIRMATION_KEY
from gateway_test_support.money_call_claim_support import (
  CANCEL_CONFIRMATION_TOOL,
  MONEY_TOOL,
  TRADE_CONFIRMATION_TOOL,
  cancel_reply,
  placement_reply,
)

_PLACEMENT_SENTENCE = (
  "This order is for account ****4567, at Interactive Brokers through this installation's paper "
  "connection. The account has the kind of number Interactive Brokers gives paper accounts, and "
  "Interactive Brokers listed it just now. Approving sends the order to that account."
)
_CANCEL_SENTENCE = (
  "This order is for account ****4567, at Interactive Brokers through this installation's paper "
  "connection. The account has the kind of number Interactive Brokers gives paper accounts, and "
  "Interactive Brokers listed it just now. Approving cancels this order in that account."
)
_PRACTICE_SENTENCE = (
  "This is a practice order on this test installation. Approving it sends nothing to a broker "
  "and does not change your holdings."
)
_ACCOUNT = "****4567"
# What Risk states for each key the gateway gives a rule of its own; any other key of
# ``PAPER_ORDER_KEYS`` (one Risk adds later) is a non-blank string and gets one here unasked.
_STATED = {
  "sentence": _PLACEMENT_SENTENCE,
  "account": _ACCOUNT,
  "port_class": "paper",
  "route": "direct",
  "read_at": "2026-11-18T15:00:00+00:00",
}


def _paper_order(**changes: Any) -> dict[str, Any]:
  """Risk's ``paper_order`` with exactly the declared keys, and ``changes`` laid over."""

  stated: dict[str, Any] = {key: _STATED.get(key, f"what Risk states for {key}") for key in PAPER_ORDER_KEYS}
  stated.update(changes)
  return stated


def _without(key: str) -> dict[str, Any]:
  return {name: value for name, value in _paper_order().items() if name != key}


_PAPER = {"paper_order": _paper_order()}
_PRACTICE = {"practice_order": {"sentence": _PRACTICE_SENTENCE}}
# The keeper's start fact: the router's `--risk-paper-broker --risk-paper-account ****4567`, or
# its `--risk-practice-broker`.
_PAPER_INSTANCE = WitnessInstance(kind="paper", paper_account=_ACCOUNT)
_PRACTICE_INSTANCE = WitnessInstance(kind="practice")


def _risk(replies: dict[str, dict[str, Any]]) -> Any:
  """Risk's two confirmation reads, answering each preview id (or the cancel) from ``replies``."""

  async def read(name: str, arguments: dict[str, Any]) -> tuple[Any, Any]:
    if name == TRADE_CONFIRMATION_TOOL:
      return replies[arguments["preview_id"]], None
    assert name == CANCEL_CONFIRMATION_TOOL
    return replies["cancel"], None

  return read


def _confirmation(tool: str, tool_input: dict[str, Any], replies: dict[str, dict[str, Any]]) -> dict[str, Any]:
  return asyncio.run(read_money_confirmation(tool, tool_input, _risk(replies)))


def _request(*, confirmation: Any = None, args: dict[str, Any] | None = None, trade: bool = True) -> ApprovalRequest:
  tool_args: dict[str, Any] = dict(args or {"preview_id": "p1"})
  if confirmation is not None:
    tool_args[CONFIRMATION_KEY] = confirmation
  return ApprovalRequest(
    approval_id="approval-1", tool_call_id="call-1", parent_approval_id=None,
    approval_chain_id="approval-1", request_id="run-1", session_id="session-1", run_id="run-1",
    user_id="13", profile="analyst", channel="web", tool_name=MONEY_TOOL, tool_class="irreversible",
    tool_args_redacted=tool_args, args_hash="args-1", reason="money call",
    blast_radius_summary="irreversible:execute_trade", state="pending_user",
    requested_at=datetime(2026, 11, 18, tzinfo=UTC), approval_constraint="standard",
    trade_act="place_order" if trade else None,
    trade_instructions=(TradeInstruction(
      instruction_id="p1", instruction_sha256="a" * 64,
      disclosure_version="2026-08-01", disclosure_sha256="d" * 64,
    ),) if trade else None,
  )


def _refused(tool: str, tool_input: dict[str, Any], replies: dict[str, dict[str, Any]]) -> dict[str, Any]:
  """The read is refused whole, with the typed reason, and its error is returned."""

  with pytest.raises(MoneyConfirmationRefused) as refused:
    _confirmation(tool, tool_input, replies)
  error = refused.value.error
  assert error["code"] == "confirmation_unavailable"
  assert error["data"]["reason"] == "confirmation_incomplete"
  return error


# --- the declared shape, in one place -------------------------------------------------


def test_the_paper_order_key_set_is_declared_once_and_is_what_portfolio_stated() -> None:
  # PORTFOLIO's statement of 2026-11-18. A key Risk adds is one name added to PAPER_ORDER_KEYS:
  # every case below is built from it.
  assert PAPER_ORDER_KEYS == ("sentence", "account", "port_class", "route", "read_at")
  assert set(_paper_order()) == set(PAPER_ORDER_KEYS)


# --- the decider's rule --------------------------------------------------------------


@pytest.mark.parametrize(("method", "witness_order", "witness_instance", "signed_in", "admitted"), [
  # A development sign-in: only what the one owner named a witness order.
  ("development", "paper", "paper", True, True),
  ("development", "practice", "practice", True, True),
  ("development", None, "paper", True, False),
  ("development", None, "practice", True, False),
  ("development", None, None, True, False),
  ("development", "paper", "paper", False, False),
  # Only the two kinds count: no other truthy value is a witness order.
  ("development", True, "paper", True, False),
  ("development", "live", "paper", True, False),
  ("development", "Paper", "paper", True, False),
  ("development", 1, "paper", True, False),
  # An unrecognised method, whatever the order and the instance.
  ("unknown", "paper", "paper", True, False),
  ("unknown", None, None, True, False),
  # Google is a person's approval everywhere.
  ("google", None, None, True, True),
  ("google", None, "paper", True, True),
  ("google", "paper", "paper", True, True),
  # No stated method keeps the signed-in-person verdict, except at a paper instance.
  (None, None, None, True, True),
  (None, None, "practice", True, True),
  (None, None, "paper", True, False),
  (None, "paper", "paper", True, False),
  (None, None, None, False, False),
])
def test_the_money_decider_admits_a_development_approval_only_of_a_witness_order(
  method: str | None, witness_order: Any, witness_instance: Any, signed_in: bool, admitted: bool,
) -> None:
  assert signed_in_person_may_decide(
    tool_class="irreversible", approving=True, signed_in_person=signed_in, sign_in_method=method,
    witness_order=witness_order, witness_instance=witness_instance,
  ) is admitted


@pytest.mark.parametrize("method", ["development", "unknown", "google", None])
@pytest.mark.parametrize("witness_instance", ["paper", "practice", None])
def test_a_denial_and_a_non_money_approval_are_unchanged_at_any_instance(
  method: str | None, witness_instance: Any,
) -> None:
  witness_order: Any
  for witness_order in ("paper", None):
    assert signed_in_person_may_decide(
      tool_class="irreversible", approving=False, signed_in_person=False, sign_in_method=method,
      witness_order=witness_order, witness_instance=witness_instance,
    ) is True
    assert signed_in_person_may_decide(
      tool_class="external_write", approving=True, signed_in_person=False, sign_in_method=method,
      witness_order=witness_order, witness_instance=witness_instance,
    ) is True


@pytest.mark.parametrize(("value", "kind"), [
  ("practice", "practice"), ("paper", "paper"),
  (None, None), (True, None), (False, None), ("", None), ("Paper", None), ("paper ", None),
  ("live", None), (1, None), (["paper"], None), ({"paper": True}, None),
])
def test_a_witness_kind_is_exactly_one_of_the_two_words(value: Any, kind: str | None) -> None:
  assert witness_kind(value) == kind
  assert WITNESS_KINDS == ("practice", "paper")


# --- the keeper's start fact is one value ---------------------------------------------


def test_a_witness_instance_is_practice_or_paper_with_its_one_masked_account() -> None:
  assert WitnessInstance(kind="practice").paper_account is None
  assert WitnessInstance(kind="paper", paper_account="****4567").paper_account == "****4567"


@pytest.mark.parametrize("fields", [
  # A paper instance names its one account, masked whole: four stars and its last four characters.
  {"kind": "paper"},
  {"kind": "paper", "paper_account": None},
  {"kind": "paper", "paper_account": ""},
  {"kind": "paper", "paper_account": "****"},
  {"kind": "paper", "paper_account": "****456"},
  {"kind": "paper", "paper_account": "***4567"},
  {"kind": "paper", "paper_account": "****45678"},
  {"kind": "paper", "paper_account": "****4567 "},
  {"kind": "paper", "paper_account": "****abcd"},
  # Never a whole account number.
  {"kind": "paper", "paper_account": "DU1234567"},
  {"kind": "paper", "paper_account": "U1234567"},
  {"kind": "paper", "paper_account": 4567},
  # Only a paper instance names an account.
  {"kind": "practice", "paper_account": "****4567"},
  # One kind, exactly.
  {"kind": "live"},
  {"kind": "Paper", "paper_account": "****4567"},
  {"kind": True},
  {"kind": None},
  {},
  {"kind": "paper", "paper_account": "****4567", "practice": True},
  {"kind": ["practice", "paper"]},
])
def test_a_start_fact_of_any_other_form_is_no_witness_instance(fields: dict[str, Any]) -> None:
  with pytest.raises(ValidationError):
    WitnessInstance.model_validate(fields)


def test_a_witness_instance_does_not_change_after_it_is_stated() -> None:
  instance = WitnessInstance(kind="paper", paper_account="****4567")
  with pytest.raises(ValidationError):
    instance.kind = "practice"
  with pytest.raises(ValidationError):
    instance.paper_account = "****9999"


# --- the paper fact at the ask: every instruction, from Risk's read ---------------------


def test_a_placement_served_as_a_paper_order_records_it_and_carries_what_risk_stated() -> None:
  confirmation = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PAPER)})
  assert confirmation["paper"] is True and "practice" not in confirmation
  [preview] = confirmation["previews"]
  # Recorded as stated: the masked account and the time Risk read the broker, compared with nothing.
  assert preview["paper_order"] == _paper_order()
  assert "practice_order" not in preview


def test_a_cancel_served_as_a_paper_order_records_it_and_carries_what_risk_stated() -> None:
  stated = _paper_order(sentence=_CANCEL_SENTENCE)
  paper = _confirmation(CANCEL_TOOL, {"order_id": "brk-77"}, {"cancel": cancel_reply(paper_order=stated)})
  assert paper["paper"] is True and "practice" not in paper
  assert paper["paper_order"] == stated
  live = _confirmation(CANCEL_TOOL, {"order_id": "brk-77"}, {"cancel": cancel_reply()})
  assert "paper" not in live and "paper_order" not in live


def test_risks_sentence_is_recorded_verbatim() -> None:
  sentence = f"  {_PLACEMENT_SENTENCE}\n"
  confirmation = _confirmation(
    MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", paper_order=_paper_order(sentence=sentence))},
  )
  assert confirmation["previews"][0]["paper_order"]["sentence"] == sentence


@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_a_paper_order_key_absent_is_not_paper_and_the_ask_is_still_raised(tool: str) -> None:
  # A live-account instruction: Risk omits the key. The confirmation is read whole, so the ask is
  # raised for a Google sign-in to decide, and nothing on it says paper.
  if tool == MONEY_TOOL:
    confirmation = _confirmation(tool, {"preview_id": "p1"}, {"p1": placement_reply("p1")})
    assert "paper_order" not in confirmation["previews"][0]
  else:
    confirmation = _confirmation(tool, {"order_id": "brk-77"}, {"cancel": cancel_reply()})
    assert "paper_order" not in confirmation
  assert "paper" not in confirmation
  assert witness_order_on_its_instance(_request(confirmation=confirmation), _PAPER_INSTANCE) is None


def test_a_basket_with_one_preview_not_served_as_paper_is_not_paper() -> None:
  # Two accounts on one sign-in, one paper and one live: Risk serves the field for one leg only.
  mixed = _confirmation(
    BASKET_TOOL, {"preview_ids": ["p1", "p2"]},
    {"p1": placement_reply("p1", **_PAPER), "p2": placement_reply("p2")},
  )
  assert "paper" not in mixed
  assert "paper_order" in mixed["previews"][0] and "paper_order" not in mixed["previews"][1]
  assert witness_order_on_its_instance(_request(confirmation=mixed), _PAPER_INSTANCE) is None
  every = _confirmation(
    BASKET_TOOL, {"preview_ids": ["p1", "p2"]},
    {"p1": placement_reply("p1", **_PAPER), "p2": placement_reply("p2", **_PAPER)},
  )
  assert every["paper"] is True
  assert witness_order_on_its_instance(_request(confirmation=every), _PAPER_INSTANCE) == "paper"


_MALFORMED: list[Any] = [
  # Not an object.
  None, False, True, "paper", 0, [_PLACEMENT_SENTENCE], [_paper_order()],
  {},
  # A key missing, each in turn.
  *(_without(key) for key in PAPER_ORDER_KEYS),
  # A key the gateway does not know, Risk's own design name for the account among them.
  _paper_order(paper=True),
  _paper_order(account_id=_ACCOUNT),
  _paper_order(note="extra"),
  # Each key in turn: null, a value that is not a string, a blank one.
  *(_paper_order(**{key: None}) for key in PAPER_ORDER_KEYS),
  *(_paper_order(**{key: 7}) for key in PAPER_ORDER_KEYS),
  *(_paper_order(**{key: True}) for key in PAPER_ORDER_KEYS),
  *(_paper_order(**{key: [_STATED.get(key, "x")]}) for key in PAPER_ORDER_KEYS),
  *(_paper_order(**{key: ""}) for key in PAPER_ORDER_KEYS),
  *(_paper_order(**{key: "   "}) for key in PAPER_ORDER_KEYS),
  # The account: only as Risk masks it whole (four stars and four upper-case letters or
  # digits), never a whole account number, and never the bare stars Risk's mask gives a
  # reference of four characters or fewer, which name no account.
  _paper_order(account="DU1234567"),
  _paper_order(account="U1234567"),
  _paper_order(account="****"),
  _paper_order(account="****7"),
  _paper_order(account="****A9"),
  _paper_order(account="****567"),
  _paper_order(account="***4567"),
  _paper_order(account="*****4567"),
  _paper_order(account="****45678"),
  _paper_order(account="****4567 "),
  _paper_order(account=" ****4567"),
  _paper_order(account="****abcd"),
  _paper_order(account="****45-7"),
  _paper_order(account="XXXX4567"),
  _paper_order(account="\u2022\u2022\u2022\u20224567"),
  # The port class and the route: the one word each.
  _paper_order(port_class="live"),
  _paper_order(port_class="Paper"),
  _paper_order(port_class="paper "),
  _paper_order(route="relay"),
  _paper_order(route="oauth"),
  _paper_order(route="Direct"),
  # The read time: an instant that names UTC.
  _paper_order(read_at="just now"),
  _paper_order(read_at="2026-11-18"),
  _paper_order(read_at="2026-11-18T15:00:00"),
  _paper_order(read_at="2026-11-18T10:00:00-05:00"),
  _paper_order(read_at="1763478000"),
]


@pytest.mark.parametrize("served", _MALFORMED)
@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_a_paper_order_present_in_any_other_form_refuses_the_read(tool: str, served: Any) -> None:
  # Present but not exactly what Risk's owner states: the statement could not be read, so no ask
  # is raised. It is never read as absent, and never recorded as an order that is merely not
  # paper (the audit's P1 on the practice fact, cured in `f2fc677f59`).
  if tool == MONEY_TOOL:
    error = _refused(tool, {"preview_id": "p1"}, {"p1": placement_reply("p1", paper_order=served)})
    nothing = "placed"
  else:
    error = _refused(tool, {"order_id": "brk-77"}, {"cancel": cancel_reply(paper_order=served)})
    nothing = "cancelled"
  # What the person is told, and which statement it was.
  assert error["message"] == (
    f"Tool '{tool}' could not be confirmed (confirmation_incomplete): the portfolio service's "
    f"paper-account statement could not be read. Nothing was {nothing}."
  )
  assert error["data"]["statement"] == "paper_order"


@pytest.mark.parametrize("read_at", [
  "2026-11-18T15:00:00+00:00", "2026-11-18T15:00:00Z", "2026-11-18T15:00:00.123456+00:00",
  # An old read is still a read: the time is shown, never compared with a clock here.
  "2020-01-01T00:00:00+00:00",
])
def test_the_read_time_is_recorded_as_stated_and_never_checked_for_age(read_at: str) -> None:
  confirmation = _confirmation(
    MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", paper_order=_paper_order(read_at=read_at))},
  )
  assert confirmation["paper"] is True
  assert confirmation["previews"][0]["paper_order"]["read_at"] == read_at
  assert witness_order_on_its_instance(_request(confirmation=confirmation), _PAPER_INSTANCE) == "paper"


@pytest.mark.parametrize("account", ["****4567", "****ABCD", "****A9B2", "****0000"])
def test_the_account_is_read_only_as_risk_masks_it_whole(account: str) -> None:
  confirmation = _confirmation(
    MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", paper_order=_paper_order(account=account))},
  )
  assert confirmation["previews"][0]["paper_order"]["account"] == account


@pytest.mark.parametrize(("reference", "masked"), [
  # Risk's `masked_reference_display` for a reference that is not already masked: four stars
  # and the last four characters, upper-cased, everything but letters and digits removed.
  ("DU1234567", "****4567"),
  ("DF7654321", "****4321"),
  ("du1234567", "****4567"),
  (" DU1234567\n", "****4567"),
  ("DU-123 45ab", "****45AB"),
  ("U1234", "****1234"),
])
def test_an_account_number_is_masked_as_risk_masks_it(reference: str, masked: str) -> None:
  assert masked_account(reference) == masked
  # What it answers is what a paper keeper holds and what Risk's statement is read as.
  assert WitnessInstance(kind="paper", paper_account=masked).paper_account == masked


@pytest.mark.parametrize("reference", ["", "    ", "1234", "DU1", "D-U-1-2", "----", None, 1234567])
def test_a_reference_too_short_to_name_an_account_has_no_mask_and_is_never_repeated(reference: Any) -> None:
  # Risk masks these to bare stars, which name no account: no keeper is started for one.
  with pytest.raises(ValueError) as refused:
    masked_account(reference)
  if isinstance(reference, str) and reference.strip():
    assert reference not in str(refused.value)


@pytest.mark.parametrize("stated", ["****", "****7", "****567"])
def test_bare_stars_never_equal_a_keepers_account_at_the_decision(stated: str) -> None:
  # A record no read writes (the read refuses these): it still names no account a keeper holds,
  # because no keeper is started with one.
  request = _request(confirmation={
    "act": "placement", "paper": True,
    "previews": [{"preview_id": "p1", "paper_order": _paper_order(account=stated)}],
  })
  assert recorded_witness_order(request) == "paper"
  assert witness_order_on_its_instance(request, _PAPER_INSTANCE) is None
  with pytest.raises(ValidationError):
    WitnessInstance(kind="paper", paper_account=stated)


def test_the_decision_reads_the_statements_account_and_presence_and_nothing_else_of_it() -> None:
  # `read_at` differs at every read and Risk words the sentence, so the statement is never
  # compared whole: two legs that differ in everything but the account are one paper call.
  confirmation = _confirmation(
    BASKET_TOOL, {"preview_ids": ["p1", "p2"]},
    {
      "p1": placement_reply("p1", paper_order=_paper_order(read_at="2026-11-18T15:00:00+00:00")),
      "p2": placement_reply("p2", paper_order=_paper_order(
        read_at="2026-11-18T15:00:07.250000+00:00", sentence="Risk's words for the second leg.",
      )),
    },
  )
  assert confirmation["paper"] is True
  assert witness_order_on_its_instance(_request(confirmation=confirmation), _PAPER_INSTANCE) == "paper"


@pytest.mark.parametrize("masked_reference", ["****9999", "****", "****456A"])
@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_a_paper_statement_and_a_masked_reference_naming_different_accounts_refuse_the_read(
  tool: str, masked_reference: str,
) -> None:
  # Risk masks one account twice on one answer: the account a card prints (`masked_reference`)
  # and the account the paper order will be sent for (`paper_order.account`). Two that differ
  # are an answer the gateway could not read, so no ask is raised.
  stated = {**_PAPER, "masked_reference": masked_reference}
  if tool == MONEY_TOOL:
    error = _refused(tool, {"preview_id": "p1"}, {"p1": placement_reply("p1", **stated)})
    nothing = "placed"
  else:
    error = _refused(tool, {"order_id": "brk-77"}, {"cancel": cancel_reply(**stated)})
    nothing = "cancelled"
  assert error["message"] == (
    f"Tool '{tool}' could not be confirmed (confirmation_incomplete): the portfolio service "
    f"named two different accounts for one instruction. Nothing was {nothing}."
  )
  assert error["data"]["statement"] == "paper_order"


@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_a_paper_statement_and_a_masked_reference_naming_one_account_are_a_paper_order(tool: str) -> None:
  stated = {**_PAPER, "masked_reference": _ACCOUNT}
  if tool == MONEY_TOOL:
    confirmation = _confirmation(tool, {"preview_id": "p1"}, {"p1": placement_reply("p1", **stated)})
    instruction = confirmation["previews"][0]
  else:
    confirmation = _confirmation(tool, {"order_id": "brk-77"}, {"cancel": cancel_reply(**stated)})
    instruction = confirmation
  assert confirmation["paper"] is True
  assert (instruction["masked_reference"], instruction["paper_order"]["account"]) == (_ACCOUNT, _ACCOUNT)
  assert witness_order_on_its_instance(_request(confirmation=confirmation), _PAPER_INSTANCE) == "paper"


def test_a_practice_order_takes_any_masked_reference() -> None:
  # The practice statement names no account, so there is nothing to disagree with.
  confirmation = _confirmation(
    MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PRACTICE, masked_reference="****9999")},
  )
  assert confirmation["practice"] is True and confirmation["previews"][0]["masked_reference"] == "****9999"


@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_one_answer_stating_both_a_practice_and_a_paper_order_refuses_the_read(tool: str) -> None:
  # No one installation serves both: an answer the gateway could not have been given honestly.
  if tool == MONEY_TOOL:
    error = _refused(tool, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PAPER, **_PRACTICE)})
    nothing = "placed"
  else:
    error = _refused(tool, {"order_id": "brk-77"}, {"cancel": cancel_reply(**_PAPER, **_PRACTICE)})
    nothing = "cancelled"
  assert error["message"] == (
    f"Tool '{tool}' could not be confirmed (confirmation_incomplete): the portfolio service stated "
    f"one instruction as both a practice order and a paper-account order. Nothing was {nothing}."
  )


@pytest.mark.parametrize("order", [("paper", "practice"), ("practice", "paper"), ("paper", None, "practice")])
def test_a_basket_served_part_as_practice_and_part_as_paper_refuses_the_read(order: tuple[Any, ...]) -> None:
  served = {"paper": _PAPER, "practice": _PRACTICE, None: {}}
  ids = [f"p{index}" for index in range(len(order))]
  error = _refused(
    BASKET_TOOL, {"preview_ids": ids},
    {preview_id: placement_reply(preview_id, **served[kind]) for preview_id, kind in zip(ids, order)},
  )
  assert error["message"] == (
    f"Tool '{BASKET_TOOL}' could not be confirmed (confirmation_incomplete): the previews were "
    "served as practice orders and as paper-account orders together. Nothing was placed."
  )


def test_a_paper_fact_in_the_calls_arguments_is_never_read() -> None:
  # The model's arguments name a paper order; Risk's read does not: the record is not paper.
  args = {"preview_id": "p1", "paper": True, "paper_order": _paper_order()}
  confirmation = _confirmation(MONEY_TOOL, args, {"p1": placement_reply("p1")})
  assert "paper" not in confirmation and "paper_order" not in confirmation["previews"][0]
  request = _request(confirmation=confirmation, args=args)
  assert recorded_witness_order(request) is None
  assert witness_order_on_its_instance(request, _PAPER_INSTANCE) is None
  # With no confirmation recorded at all the arguments still say nothing.
  assert witness_order_on_its_instance(_request(args=args), _PAPER_INSTANCE) is None


# --- the one owner of the keyword ----------------------------------------------------


def test_the_keyword_needs_the_recorded_fact_and_a_start_fact_of_the_same_kind() -> None:
  paper = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PAPER)})
  practice = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PRACTICE)})
  live = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1")})
  assert recorded_witness_order(_request(confirmation=paper)) == "paper"
  assert witness_order_on_its_instance(_request(confirmation=paper), _PAPER_INSTANCE) == "paper"
  # Risk says paper; the keeper has no start fact, or was started as a practice instance.
  assert witness_order_on_its_instance(_request(confirmation=paper), None) is None
  assert witness_order_on_its_instance(_request(confirmation=paper), _PRACTICE_INSTANCE) is None
  # A practice record at a paper instance.
  assert witness_order_on_its_instance(_request(confirmation=practice), _PAPER_INSTANCE) is None
  # A live-account record at a paper instance.
  assert witness_order_on_its_instance(_request(confirmation=live), _PAPER_INSTANCE) is None
  # A start fact that is not the keeper's own value: a word, a boolean, a mapping.
  stated: Any
  for stated in ("paper", True, "true", 1, {"kind": "paper", "paper_account": _ACCOUNT}):
    assert witness_order_on_its_instance(_request(confirmation=paper), stated) is None
  # A request that recorded no trade, or no confirmation.
  assert witness_order_on_its_instance(_request(confirmation=paper, trade=False), _PAPER_INSTANCE) is None
  assert witness_order_on_its_instance(_request(), _PAPER_INSTANCE) is None
  # Only the boolean true counts.
  assert witness_order_on_its_instance(
    _request(confirmation={**paper, "paper": "true"}), _PAPER_INSTANCE,
  ) is None


@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_a_paper_order_for_any_account_but_the_keepers_own_is_not_admitted(tool: str) -> None:
  # Risk states which account the order will be sent for; the keeper holds the one account Henry
  # named. An order Risk served as paper for another account is recorded as Risk stated it, and
  # is not this instance's to approve.
  other = _paper_order(account="****9999")
  if tool == MONEY_TOOL:
    confirmation = _confirmation(tool, {"preview_id": "p1"}, {"p1": placement_reply("p1", paper_order=other)})
  else:
    confirmation = _confirmation(tool, {"order_id": "brk-77"}, {"cancel": cancel_reply(paper_order=other)})
  request = _request(confirmation=confirmation)
  assert recorded_witness_order(request) == "paper"
  assert witness_order_on_its_instance(request, _PAPER_INSTANCE) is None
  assert witness_order_on_its_instance(
    request, WitnessInstance(kind="paper", paper_account="****9999"),
  ) == "paper"


def test_a_basket_with_one_leg_for_another_account_is_not_admitted() -> None:
  confirmation = _confirmation(
    BASKET_TOOL, {"preview_ids": ["p1", "p2"]},
    {
      "p1": placement_reply("p1", **_PAPER),
      "p2": placement_reply("p2", paper_order=_paper_order(account="****9999")),
    },
  )
  assert confirmation["paper"] is True
  assert witness_order_on_its_instance(_request(confirmation=confirmation), _PAPER_INSTANCE) is None


@pytest.mark.parametrize("confirmation", [
  # A record that says paper and carries no statement, or one without its account: no read
  # writes it, and it names no account to compare.
  {"act": "placement", "paper": True},
  {"act": "placement", "paper": True, "previews": []},
  {"act": "placement", "paper": True, "previews": [{"preview_id": "p1"}]},
  {"act": "placement", "paper": True, "previews": [{"preview_id": "p1", "paper_order": {}}]},
  {"act": "placement", "paper": True, "previews": [{"preview_id": "p1", "paper_order": {"account": None}}]},
  {"act": "placement", "paper": True, "previews": "p1"},
  {"act": "cancel", "paper": True},
  {"act": "cancel", "paper": True, "paper_order": "****4567"},
])
def test_a_paper_record_that_names_no_account_is_not_admitted(confirmation: dict[str, Any]) -> None:
  request = _request(confirmation=confirmation)
  assert recorded_witness_order(request) == "paper"
  assert witness_order_on_its_instance(request, _PAPER_INSTANCE) is None


def test_a_record_that_says_both_kinds_is_neither() -> None:
  # No read writes it; a record that does say both admits nothing at either instance.
  both = {"act": "placement", "practice": True, "paper": True}
  request = _request(confirmation=both)
  assert recorded_witness_order(request) is None
  for instance in (_PRACTICE_INSTANCE, _PAPER_INSTANCE, None):
    assert witness_order_on_its_instance(request, instance) is None
  for sentence in WITNESS_DECISIONS.values():
    assert decided_by_witness(replace(request, decision_reason=f"{sentence} looks right")) is None


def test_a_test_person_risk_did_not_serve_as_paper_is_not_admitted_at_the_same_keeper() -> None:
  # The start fact is the instance's, for every person placed on it. Whose order is for the paper
  # account is Risk's: it serves the field to the operator only, and a person it did not serve
  # has a record that is not paper.
  served = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PAPER)})
  unserved = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1")})
  operator = replace(_request(confirmation=served), user_id="1")
  test_person = replace(_request(confirmation=unserved), user_id="2")
  assert witness_order_on_its_instance(operator, _PAPER_INSTANCE) == "paper"
  assert witness_order_on_its_instance(test_person, _PAPER_INSTANCE) is None


def test_a_witness_decision_needs_the_recorded_paper_order_and_the_paper_words() -> None:
  paper = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PAPER)})
  practice = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PRACTICE)})
  live = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1")})
  paper_words = f"{PAPER_WITNESS_DECISION} looks right"
  assert decided_by_witness(replace(_request(confirmation=paper), decision_reason=paper_words)) == "paper"
  # A live order whose decider's own reason begins with the sentence is not a witness's decision.
  assert decided_by_witness(replace(_request(confirmation=live), decision_reason=paper_words)) is None
  # A paper order approved in a person's own words, or in the practice words, is not one either.
  assert decided_by_witness(replace(_request(confirmation=paper), decision_reason="looks right")) is None
  assert decided_by_witness(
    replace(_request(confirmation=paper), decision_reason=f"{PRACTICE_WITNESS_DECISION} looks right"),
  ) is None
  # Nor is a practice order approved in the paper words.
  assert decided_by_witness(replace(_request(confirmation=practice), decision_reason=paper_words)) is None
  assert decided_by_witness(replace(_request(confirmation=paper), decision_reason=None)) is None


def test_the_two_witness_sentences_say_what_they_are_and_never_read_as_each_other() -> None:
  assert WITNESS_DECISIONS == {"practice": PRACTICE_WITNESS_DECISION, "paper": PAPER_WITNESS_DECISION}
  assert "development witness" in PAPER_WITNESS_DECISION
  assert "paper account" in PAPER_WITNESS_DECISION
  # The gateway says what Risk stated, and claims nothing of the account or of what was sent.
  assert "the portfolio service stated" in PAPER_WITNESS_DECISION
  assert "nothing was sent" not in PAPER_WITNESS_DECISION
  assert not PAPER_WITNESS_DECISION.startswith(PRACTICE_WITNESS_DECISION)
  assert not PRACTICE_WITNESS_DECISION.startswith(PAPER_WITNESS_DECISION)


# --- the start fact at every store: an instance only when the keeper states exactly one ----


def test_a_local_ledger_is_never_a_witness_instance(tmp_path: Path) -> None:
  assert asyncio.run(SQLiteApprovalStore(tmp_path / "approvals.sqlite3").witness_instance()) is None


class _Keeper:
  """The keeper's side of `instance.witness_broker`: one answer, recorded calls."""

  def __init__(self, answer: Any) -> None:
    self.answer = answer
    self.bodies: list[bytes] = []

  async def post(self, operation: str, body: bytes) -> tuple[int, bytes]:
    assert operation == "instance.witness_broker"
    self.bodies.append(body)
    if isinstance(self.answer, BaseException):
      raise self.answer
    return self.answer


def _reply(result: Any) -> tuple[int, bytes]:
  return 200, json.dumps({"version": APPROVAL_REMOTE_PROTOCOL_VERSION, "result": result}).encode()


def _remote_store(keeper: _Keeper) -> RemoteApprovalRequestStore:
  client = BoundApprovalRemoteClient(sync_transport=None, async_transport=keeper)  # type: ignore[arg-type]
  return RemoteApprovalRequestStore(client, audit_emitter=RuntimeExecutionAuditEmitter(client))


@pytest.mark.parametrize(("result", "stated"), [
  # The wire form: the instance as an object, or null.
  ({"kind": "practice", "paper_account": None}, _PRACTICE_INSTANCE),
  ({"kind": "practice"}, _PRACTICE_INSTANCE),
  ({"kind": "paper", "paper_account": _ACCOUNT}, _PAPER_INSTANCE),
  (None, None),
])
def test_a_placed_store_reads_the_keepers_start_fact_and_sends_no_argument(
  result: Any, stated: WitnessInstance | None,
) -> None:
  keeper = _Keeper(_reply(result))
  assert asyncio.run(_remote_store(keeper).witness_instance()) == stated
  [body] = keeper.bodies
  assert json.loads(body)["payload"] == {}


@pytest.mark.parametrize("refusal", [
  # The keeper's dispatch and the router's parse each refuse an operation they predate by name.
  ApprovalRemoteProtocolError("unknown approval operation: instance.witness_broker", code="operation_mismatch"),
  ApprovalRemoteProtocolError("unknown approval operation: instance.witness_broker", code="malformed_envelope"),
])
def test_a_keeper_that_predates_the_read_is_no_witness_instance(refusal: ApprovalRemoteProtocolError) -> None:
  assert asyncio.run(_remote_store(_Keeper(encode_remote_error(refusal))).witness_instance()) is None


@pytest.mark.parametrize("answer", [
  # A result that is no start fact: the retired boolean and a bare kind among them.
  _reply(True),
  _reply(False),
  _reply("paper"),
  _reply("practice"),
  _reply(1),
  _reply(["paper"]),
  _reply({}),
  _reply({"paper": True}),
  # An instance the keeper could not have been started as.
  _reply({"kind": "paper"}),
  _reply({"kind": "paper", "paper_account": "DU1234567"}),
  _reply({"kind": "paper", "paper_account": "****"}),
  _reply({"kind": "practice", "paper_account": _ACCOUNT}),
  _reply({"kind": "live", "paper_account": None}),
  _reply({"kind": "paper", "paper_account": _ACCOUNT, "practice": True}),
  # A body that is not this protocol's.
  (200, b"not json"),
  (200, json.dumps({"version": "another", "result": {"kind": "paper", "paper_account": _ACCOUNT}}).encode()),
  (200, json.dumps({"version": APPROVAL_REMOTE_PROTOCOL_VERSION}).encode()),
  (500, b""),
  # Any refusal but the one that names this operation as unknown.
  encode_remote_error(ApprovalRemoteProtocolError("unknown approval operation: another.read", code="operation_mismatch")),
  encode_remote_error(ApprovalRemoteProtocolError("operation mismatch", code="operation_mismatch")),
  encode_remote_error(ApprovalRemoteProtocolError("keeper stopping", code="unavailable")),
  encode_remote_error(ApprovalRemoteMigrationIncomplete("migrating")),
  # A keeper that did not answer.
  TimeoutError("keeper did not answer"),
  OSError("keeper unreachable"),
])
def test_a_placed_store_raises_for_anything_that_is_not_the_keepers_answer(answer: Any) -> None:
  # "Could not read" is not "no start fact": the read raises as the store's writes do, and the
  # decision that turns on it is answered as an unavailable store (`keeper_witness_instance`).
  with pytest.raises((ApprovalRemoteProtocolError, ApprovalRemoteMigrationIncomplete)):
    asyncio.run(_remote_store(_Keeper(answer)).witness_instance())
