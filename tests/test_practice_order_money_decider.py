"""A development sign-in approves a practice order on a practice instance, and nothing else.

Risk's design ``an-isolated-instance-trades-through-a-stand-in-broker-2026-11-17.md`` section 9.3,
with the platform lead's amendments: the money decider's one keyword is computed by
``money_confirmation.witness_order_on_its_instance`` from the confirmation the ask recorded
from Risk and the keeper's start fact. Risk is a stub answering the read's own call shape. The
keeper's start fact at every store, for both kinds, is in ``test_paper_order_money_decider.py``.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent_gateway.approval_policy import ApprovalRequest, TradeInstruction
from agent_gateway.money_confirmation import (
  BASKET_TOOL,
  CANCEL_TOOL,
  PRACTICE_WITNESS_DECISION,
  MoneyConfirmationRefused,
  decided_by_witness,
  read_money_confirmation,
  recorded_witness_order,
  witness_order_on_its_instance,
)
from agent_gateway.witness_instance import WitnessInstance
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
  "This is a practice order on this test installation. Approving it sends nothing to a broker "
  "and does not change your holdings."
)
_CANCEL_SENTENCE = (
  "This is a practice order on this test installation. Cancelling it sends nothing to a broker "
  "and does not change your holdings."
)
_PRACTICE = {"practice_order": {"sentence": _PLACEMENT_SENTENCE}}
# The keeper's start fact on a practice instance (the router's `--risk-practice-broker`).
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
    requested_at=datetime(2026, 11, 17, tzinfo=UTC), approval_constraint="standard",
    trade_act="place_order" if trade else None,
    trade_instructions=(TradeInstruction(
      instruction_id="p1", instruction_sha256="a" * 64,
      disclosure_version="2026-08-01", disclosure_sha256="d" * 64,
    ),) if trade else None,
  )


# --- the decider's rule --------------------------------------------------------------


@pytest.mark.parametrize(("method", "practice", "signed_in", "admitted"), [
  ("development", True, True, True),
  ("development", False, True, False),
  ("development", True, False, False),
  ("unknown", True, True, False),
  ("unknown", False, True, False),
  ("google", False, True, True),
  ("google", True, True, True),
  (None, False, True, True),
  (None, False, False, False),
])
def test_the_money_decider_admits_a_development_approval_only_of_a_practice_order(
  method: str | None, practice: bool, signed_in: bool, admitted: bool,
) -> None:
  assert signed_in_person_may_decide(
    tool_class="irreversible", approving=True, signed_in_person=signed_in, sign_in_method=method,
    witness_order="practice" if practice else None,
  ) is admitted


@pytest.mark.parametrize("method", ["development", "unknown", "google", None])
def test_a_denial_and_a_non_money_approval_are_unchanged(method: str | None) -> None:
  for witness_order in ("practice", None):
    assert signed_in_person_may_decide(
      tool_class="irreversible", approving=False, signed_in_person=False, sign_in_method=method,
      witness_order=witness_order,
    ) is True
    assert signed_in_person_may_decide(
      tool_class="external_write", approving=True, signed_in_person=False, sign_in_method=method,
      witness_order=witness_order,
    ) is True


# --- the practice fact at the ask: every instruction, from Risk's read -----------------


def test_a_placement_served_as_a_practice_order_records_it_and_carries_the_sentence() -> None:
  confirmation = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PRACTICE)})
  assert confirmation["practice"] is True
  [preview] = confirmation["previews"]
  assert preview["practice_order"] == {"sentence": _PLACEMENT_SENTENCE}


def test_a_placement_not_served_as_a_practice_order_records_no_practice() -> None:
  confirmation = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1")})
  assert "practice" not in confirmation
  assert "practice_order" not in confirmation["previews"][0]


def test_a_basket_with_one_preview_not_served_as_practice_is_not_practice() -> None:
  confirmation = _confirmation(
    BASKET_TOOL, {"preview_ids": ["p1", "p2"]},
    {"p1": placement_reply("p1", **_PRACTICE), "p2": placement_reply("p2")},
  )
  assert "practice" not in confirmation
  every = _confirmation(
    BASKET_TOOL, {"preview_ids": ["p1", "p2"]},
    {"p1": placement_reply("p1", **_PRACTICE), "p2": placement_reply("p2", **_PRACTICE)},
  )
  assert every["practice"] is True


@pytest.mark.parametrize("served", [
  None,
  True,
  "practice",
  [_PLACEMENT_SENTENCE],
  {},
  {"sentence": ""},
  {"sentence": "   "},
  {"sentence": 7},
  {"sentence": None},
  {"sentence": _PLACEMENT_SENTENCE, "practice": True},
  {"words": _PLACEMENT_SENTENCE},
])
@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_a_practice_order_present_in_any_other_form_refuses_the_read(tool: str, served: Any) -> None:
  # Present but not exactly one non-empty sentence: Risk's statement could not be read, so no
  # ask is raised, rather than presenting it as a real order.
  if tool == MONEY_TOOL:
    tool_input, replies = {"preview_id": "p1"}, {"p1": placement_reply("p1", practice_order=served)}
  else:
    tool_input, replies = {"order_id": "brk-77"}, {"cancel": cancel_reply(practice_order=served)}
  with pytest.raises(MoneyConfirmationRefused) as refused:
    _confirmation(tool, tool_input, replies)
  assert refused.value.error["code"] == "confirmation_unavailable"
  assert refused.value.error["data"]["reason"] == "confirmation_incomplete"


@pytest.mark.parametrize("tool", [MONEY_TOOL, CANCEL_TOOL])
def test_a_practice_order_key_absent_is_not_practice(tool: str) -> None:
  if tool == MONEY_TOOL:
    confirmation = _confirmation(tool, {"preview_id": "p1"}, {"p1": placement_reply("p1")})
    assert "practice_order" not in confirmation["previews"][0]
  else:
    confirmation = _confirmation(tool, {"order_id": "brk-77"}, {"cancel": cancel_reply()})
    assert "practice_order" not in confirmation
  assert "practice" not in confirmation


def test_a_practice_fact_in_the_calls_arguments_is_never_read() -> None:
  # The model's arguments name a practice order; Risk's read does not: the record is not practice.
  confirmation = _confirmation(
    MONEY_TOOL,
    {"preview_id": "p1", "practice": True, "practice_order": {"sentence": _PLACEMENT_SENTENCE}},
    {"p1": placement_reply("p1")},
  )
  assert "practice" not in confirmation
  request = _request(
    confirmation=confirmation,
    args={"preview_id": "p1", "practice": True, "practice_order": {"sentence": _PLACEMENT_SENTENCE}},
  )
  assert witness_order_on_its_instance(request, _PRACTICE_INSTANCE) is None


def test_a_cancel_served_as_a_practice_order_records_it_and_carries_the_sentence() -> None:
  practice = _confirmation(
    CANCEL_TOOL, {"order_id": "brk-77"},
    {"cancel": cancel_reply(provider="practice", practice_order={"sentence": _CANCEL_SENTENCE})},
  )
  assert practice["practice"] is True
  assert practice["practice_order"] == {"sentence": _CANCEL_SENTENCE}
  real = _confirmation(CANCEL_TOOL, {"order_id": "brk-77"}, {"cancel": cancel_reply()})
  assert "practice" not in real and "practice_order" not in real


# --- Risk's own answers (PORTFOLIO's dump of the real doors, verbatim) -------------------

# `/tmp/pf6572-area/practice-shape-dump/`, copied unchanged: each file is one real answer of
# `get_trade_confirmation` or `compose_cancel_confirmation` (file 2 holds two answers, one per
# preview, in a list that is only the dump's container).
_RISK_ANSWERS = Path(__file__).parent / "fixtures" / "risk_practice_order"


def _risk_answer(name: str) -> Any:
  return json.loads((_RISK_ANSWERS / f"{name}.json").read_text(encoding="utf-8"))


def test_risks_single_practice_preview_is_recorded_as_practice_with_its_sentence() -> None:
  answer = _risk_answer("1-single-practice-get_trade_confirmation")
  confirmation = _confirmation(MONEY_TOOL, {"preview_id": answer["preview_id"]}, {answer["preview_id"]: answer})
  assert confirmation["practice"] is True
  [preview] = confirmation["previews"]
  assert preview["practice_order"] == answer["practice_order"] == {"sentence": _PLACEMENT_SENTENCE}
  assert preview["instruction_sha256"] == answer["instruction_sha256"]


def test_risks_several_practice_previews_are_practice_only_when_every_answer_says_so() -> None:
  first, second = _risk_answer("2-several-practice-get_trade_confirmation-one-answer-per-preview")
  ids = [first["preview_id"], second["preview_id"]]
  every = _confirmation(BASKET_TOOL, {"preview_ids": ids}, {first["preview_id"]: first, second["preview_id"]: second})
  assert every["practice"] is True
  assert [p["practice_order"]["sentence"] for p in every["previews"]] == [_PLACEMENT_SENTENCE] * 2
  real = _risk_answer("4a-non-practice-get_trade_confirmation")
  mixed = _confirmation(
    BASKET_TOOL, {"preview_ids": [first["preview_id"], real["preview_id"]]},
    {first["preview_id"]: first, real["preview_id"]: real},
  )
  assert "practice" not in mixed
  assert "practice_order" not in mixed["previews"][1]


def test_risks_practice_cancel_is_recorded_as_practice_with_its_sentence() -> None:
  answer = _risk_answer("3-practice-cancel-compose_cancel_confirmation")
  confirmation = _confirmation(
    CANCEL_TOOL, {"account_id": answer["account_id"], "order_id": answer["brokerage_order_id"]},
    {"cancel": answer},
  )
  assert confirmation["practice"] is True
  assert confirmation["practice_order"] == {"sentence": _CANCEL_SENTENCE}


@pytest.mark.parametrize(("tool", "name"), [
  (MONEY_TOOL, "4a-non-practice-get_trade_confirmation"),
  (CANCEL_TOOL, "4b-non-practice-compose_cancel_confirmation"),
])
def test_risks_real_orders_are_never_recorded_as_practice(tool: str, name: str) -> None:
  answer = _risk_answer(name)
  tool_input = (
    {"preview_id": answer["preview_id"]} if tool == MONEY_TOOL else {"order_id": answer["brokerage_order_id"]}
  )
  confirmation = _confirmation(tool, tool_input, {answer.get("preview_id", "cancel"): answer})
  assert "practice" not in confirmation and "practice_order" not in confirmation
  assert all("practice_order" not in preview for preview in confirmation.get("previews", []))


@pytest.mark.parametrize("name", [
  "5-refusal-practice-row-stand-in-off-compose_cancel_confirmation-by-account-and-practice-id",
  "5-refusal-practice-row-stand-in-off-compose_cancel_confirmation-by-risk-id",
  "6-refusal-real-row-stand-in-on-compose_cancel_confirmation-by-account-and-broker-id",
  "6-refusal-real-row-stand-in-on-compose_cancel_confirmation-by-risk-id",
  "7-no-stored-row-stand-in-on-compose_cancel_confirmation",
])
def test_risks_cancel_refusals_raise_no_ask(name: str) -> None:
  with pytest.raises(MoneyConfirmationRefused) as refused:
    _confirmation(CANCEL_TOOL, {"order_id": "PRACTICE-kept"}, {"cancel": _risk_answer(name)})
  assert refused.value.error["data"]["reason"] == "cancel_not_confirmable"


def test_a_practice_preview_risk_states_where_the_stand_in_is_off_needs_the_start_fact() -> None:
  # Risk states the field from the stored row even where the stand-in is off: the record is
  # practice, and only the keeper's start fact admits a development approval of it.
  answer = _risk_answer("8-practice-preview-stand-in-off-get_trade_confirmation")
  confirmation = _confirmation(MONEY_TOOL, {"preview_id": answer["preview_id"]}, {answer["preview_id"]: answer})
  request = _request(confirmation=confirmation)
  assert recorded_witness_order(request) == "practice"
  assert witness_order_on_its_instance(request, None) is None
  assert witness_order_on_its_instance(request, _PRACTICE_INSTANCE) == "practice"


# --- the one owner of the keyword ----------------------------------------------------


def test_the_keyword_needs_the_recorded_practice_fact_and_the_start_fact() -> None:
  practice = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PRACTICE)})
  real = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1")})
  assert witness_order_on_its_instance(_request(confirmation=practice), _PRACTICE_INSTANCE) == "practice"
  # No start fact, whatever the record says.
  assert witness_order_on_its_instance(_request(confirmation=practice), None) is None
  # A record that is not practice, at a practice instance.
  assert witness_order_on_its_instance(_request(confirmation=real), _PRACTICE_INSTANCE) is None
  # A request that recorded no trade, or no confirmation.
  assert witness_order_on_its_instance(_request(confirmation=practice, trade=False), _PRACTICE_INSTANCE) is None
  assert witness_order_on_its_instance(_request(), _PRACTICE_INSTANCE) is None
  # Only the boolean true counts.
  assert witness_order_on_its_instance(
    _request(confirmation={**practice, "practice": "true"}), _PRACTICE_INSTANCE,
  ) is None


def test_a_witness_decision_needs_the_recorded_practice_order_and_the_witness_words() -> None:
  practice = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1", **_PRACTICE)})
  real = _confirmation(MONEY_TOOL, {"preview_id": "p1"}, {"p1": placement_reply("p1")})
  witness_words = f"{PRACTICE_WITNESS_DECISION} looks right"
  assert decided_by_witness(
    replace(_request(confirmation=practice), decision_reason=witness_words),
  ) == "practice"
  # A real order whose decider's own reason begins with the sentence is not a witness's decision.
  assert decided_by_witness(
    replace(_request(confirmation=real), decision_reason=witness_words),
  ) is None
  # A practice order approved in a person's own words is not a witness's decision either.
  assert decided_by_witness(
    replace(_request(confirmation=practice), decision_reason="looks right"),
  ) is None
  assert "development witness" in PRACTICE_WITNESS_DECISION
  assert "practice order" in PRACTICE_WITNESS_DECISION


@pytest.mark.parametrize(("tool", "tool_input"), [
  (BASKET_TOOL, {"preview_ids": []}),
  (MONEY_TOOL, {"preview_id": ""}),
])
def test_a_placement_with_no_preview_is_refused_before_any_practice_is_recorded(
  tool: str, tool_input: dict[str, Any],
) -> None:
  # A placement read with no previews cannot be built through the public read: it is refused
  # before Risk is asked, so no confirmation (and no `practice`) exists for it.
  with pytest.raises(MoneyConfirmationRefused) as refused:
    _confirmation(tool, tool_input, {})
  assert refused.value.error["code"] == "confirmation_unavailable"
  assert refused.value.error["data"]["reason"] == "confirmation_incomplete"
