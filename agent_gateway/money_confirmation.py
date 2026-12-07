"""What the owner is shown at a money call's ask, read from Risk.

Risk composes the confirmation: the stored instruction's figures with their marks,
the disclosure in force with its hash, the instruction's digest. The gateway reads
it once at the ask and puts what Risk served on the ask, never a figure of its own.
A call whose confirmation cannot be had is refused with ``confirmation_unavailable``
and its reason; no ask is raised and nothing is parked (design
``trade-order-compliance-authority-2026-11-11.md`` section 3.3; plan D5).

The reads are on a server the model is not offered. ``read`` is the dispatcher's
call to it, under the same identity and meta the money call would carry.

What the ask records is the same read. The act is the tool's own declaration
(``trade_act_for_tool``), never defaulted; ``trade_record_for_confirmation`` turns what
Risk served into the instructions the request records, and the late-cancel and
cancel-key helpers read them back from that request alone.

A practice order (Risk's stand-in broker; design
``risk_module/docs/design/an-isolated-instance-trades-through-a-stand-in-broker-2026-11-17.md``
section 9.3) is a fact of the same read: Risk serves ``practice_order`` (an object with one
key, ``sentence``) on each instruction whose stored row is a practice one, and the
confirmation records ``practice`` true only when every instruction carried it. The fact is
never read from the call's arguments, its meta or model text: the confirmation is a
dispatcher-only key (``tool_redaction.CONFIRMATION_KEY``).

A paper-account order (Risk dials an Interactive Brokers paper session directly; ruling
``PAPER-ACCOUNT-TESTS-RUN-UNATTENDED-2026-11-18``) is a fact of the same read, recorded the
same way: Risk serves ``paper_order`` on each instruction whose account it proved paper at
that read, and the confirmation records ``paper`` true only when every instruction carried
it. The gateway does not know the account: ``read_at`` is Risk's and is shown, never checked
here, and whether the account is still paper when the order is sent is Risk's alone.

The two are one value, ``WitnessKind``: an instruction, a call, an instance and a decision are
a practice one, a paper one or neither, never both. Risk stating both refuses the read.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Awaitable, Callable, Mapping

from .approval_policy import (
  ApprovalRequest,
  TradeAct,
  TradeInstruction,
  TradeRecord,
  trade_act_for_tool,
)
from .tool_redaction import CONFIRMATION_KEY
from .witness_instance import MASKED_ACCOUNT, WITNESS_KINDS, WitnessInstance, WitnessKind

PRACTICE_ORDER_FIELD = "practice_order"
PRACTICE_FIELD = "practice"
PAPER_ORDER_FIELD = "paper_order"
PAPER_FIELD = "paper"

# What a development sign-in may approve at the money boundary, and nothing else: a practice
# order on a practice instance, or an order for a proven paper account on a paper instance
# (``witness_instance.WitnessKind``).
# Risk's statement on one instruction, and the fact the confirmation records for the call.
_STATEMENT_FIELD: Mapping[WitnessKind, str] = {
  "practice": PRACTICE_ORDER_FIELD, "paper": PAPER_ORDER_FIELD,
}
_RECORD_FIELD: Mapping[WitnessKind, str] = {"practice": PRACTICE_FIELD, "paper": PAPER_FIELD}

# The words the vote's record and the keeper's order read carry for an approval admitted by
# a witness exception: never a signed-in person's approval of an order for a live account.
PRACTICE_WITNESS_DECISION = (
  "A development witness approved a practice order on this practice instance; "
  "no signed-in person approved a real order, and nothing was sent to a broker."
)
# The gateway says what Risk stated, not what the account is: it does not know the account.
PAPER_WITNESS_DECISION = (
  "A development witness approved an order the portfolio service stated was for an "
  "Interactive Brokers paper account, on this paper instance; it is not a signed-in "
  "person's approval of an order for a live account."
)
WITNESS_DECISIONS: Mapping[WitnessKind, str] = {
  "practice": PRACTICE_WITNESS_DECISION, "paper": PAPER_WITNESS_DECISION,
}

# Risk's ``paper_order`` on one instruction: exactly these keys, each a non-blank string, and
# nowhere else is the set declared (the tests read it from here). A key Risk adds is one name
# added here: it is then required, a non-blank string, and recorded as stated.
PAPER_ORDER_KEYS: tuple[str, ...] = ("sentence", "account", "port_class", "route", "read_at")
# The two keys whose value is one word, always.
_PAPER_ORDER_FIXED: Mapping[str, str] = {"port_class": "paper", "route": "direct"}
# ``account`` is read only as an account's whole mask (``witness_instance.MASKED_ACCOUNT``).
# Risk's person-facing form of the account an instruction is for, on both confirmation reads
# (``masked_reference_display(account_id)``): the one account text a card prints. Raw
# ``account_id`` is never copied onto confirmation projections (U-A2: only ``_ACCOUNT_FIELDS``
# and ``masked_reference`` ride outward). Everything that function answers is read: the whole
# mask, or bare stars for a reference of four characters or fewer.
MASKED_REFERENCE_FIELD = "masked_reference"
_MASKED_REFERENCE = re.compile(r"\*{4}(?:[A-Z0-9]{4})?")

READS_SERVER = "portfolio-reads-mcp"
TRADE_CONFIRMATION_TOOL = "get_trade_confirmation"
CANCEL_CONFIRMATION_TOOL = "compose_cancel_confirmation"

CANCEL_TOOL = "cancel_order"
BASKET_TOOL = "execute_basket_trade"
PLACEMENT_TOOLS = frozenset({
  "execute_trade",
  "execute_option_trade",
  "execute_futures_roll",
  BASKET_TOOL,
})
MONEY_CONFIRMED_TOOLS = PLACEMENT_TOOLS | {CANCEL_TOOL}

CONFIRMATION_UNAVAILABLE = "confirmation_unavailable"
RISK_UNREACHABLE = "risk_unreachable"
PREVIEW_NOT_FOUND = "preview_not_found"
PREVIEW_INVALID = "preview_invalid"
PREVIEW_NOT_EXECUTABLE = "preview_not_executable"
CANCEL_NOT_CONFIRMABLE = "cancel_not_confirmable"
CONFIRMATION_INCOMPLETE = "confirmation_incomplete"

# The gateway's own refusals around the record. None is a wire reason: each is
# decided here, before anything is asked or sent.
MONEY_CALL_WITHOUT_DECLARED_ACT = "money_call_without_declared_act"
MONEY_CALL_WITHOUT_RECORD = "money_call_without_record"
MONEY_CALL_ACT_DIFFERS = "money_call_act_differs"
INSTRUCTION_LAPSED = "instruction_lapsed"

# The act each read's confirmation is for, as ``read_money_confirmation`` labels it.
_ACT_OF_CONFIRMATION: Mapping[str, TradeAct] = {
  "placement": "place_order",
  "cancel": "cancel_order",
}

_PREVIEW_NOT_FOUND_CODE = "trade_preview_not_found"

# One read of Risk: the exposed-name resolution, identity and meta live with the
# dispatcher. It answers the MCP client's pair: (result, transport error).
ReadRisk = Callable[[str, dict[str, Any]], Awaitable[tuple[Any, Any]]]

# Risk's own handle, the name a person recognises and where that name came
# from: carried through when Risk's reply names them, never invented.
_ACCOUNT_FIELDS = ("logical_account_id", "account_name", "account_name_source")

# The figures and the instruction a placement's card shows, as Risk names them.
# Nothing is renamed: ``fee_unknown`` marks the commission and
# ``execution_price_uncertain`` marks the price and the total. ``route_sentence`` is Risk's
# sentence saying where an order that does not go through SnapTrade is sent (null for a
# SnapTrade order, absent from a Risk before the key): carried as served, never refused.
_PLACEMENT_FIELDS = (
  "category",
  "ticker",
  "side",
  "quantity",
  "order_type",
  "limit_price",
  "stop_price",
  "time_in_force",
  "estimated_price",
  "estimated_total",
  "estimated_commission",
  "price_currency",
  "commission_currency",
  "fee_unknown",
  "execution_price_uncertain",
  "status",
  "direction",
  "front_contract",
  "back_contract",
  "route_sentence",
  "legs",
) + _ACCOUNT_FIELDS
_DISCLOSURE_FIELDS = ("disclosure_body", "consent_line", "version", "disclosure_text_sha256")
_DISCLOSURE_REQUIRED = ("disclosure_body", "version", "disclosure_text_sha256")


class MoneyConfirmationRefused(Exception):
  """No confirmation: the call is refused with ``error`` and no ask is raised."""

  def __init__(self, error: dict[str, Any]) -> None:
    super().__init__(error.get("message"))
    self.error = error


def needs_confirmation(original_tool_name: str) -> bool:
  return original_tool_name in MONEY_CONFIRMED_TOOLS


def _refuse(
  tool: str,
  reason: str,
  message: str,
  *,
  risk_message: str | None = None,
  risk_status: str | None = None,
  ids: Mapping[str, Any] | None = None,
) -> MoneyConfirmationRefused:
  data: dict[str, Any] = {"reason": reason, "tool": tool}
  if risk_message:
    data["risk_message"] = risk_message
  if risk_status:
    data["risk_status"] = risk_status
  if ids:
    data.update(ids)
  return MoneyConfirmationRefused({
    "code": CONFIRMATION_UNAVAILABLE,
    "message": f"Tool '{tool}' could not be confirmed ({reason}): {message}",
    "data": data,
  })


def _text(value: Any) -> str:
  return value.strip() if isinstance(value, str) else ""


def _refuse_record(tool: str, code: str, message: str) -> MoneyConfirmationRefused:
  return MoneyConfirmationRefused({
    "code": code,
    "message": f"Tool '{tool}' {message}",
    "data": {"tool": tool},
  })


def declared_trade_act(original_tool_name: str) -> TradeAct:
  """The act this money tool's own registration declares, or the ask is refused.

  Nothing is inferred from the tool's name or class (keeper design, accepted
  condition 1). It is read before Risk is, so an undeclared tool composes nothing.
  """

  act = trade_act_for_tool(original_tool_name)
  if act is None:
    raise _refuse_record(
      original_tool_name,
      MONEY_CALL_WITHOUT_DECLARED_ACT,
      "is a money call whose registration declares no trade act; nothing was asked or sent.",
    )
  return act


def _parse_expiry(value: Any) -> datetime:
  text = _text(value)
  if not text:
    raise ValueError("expires_at is empty")
  expiry = datetime.fromisoformat(text)
  if expiry.tzinfo is None:
    raise ValueError("expires_at names no timezone")
  return expiry.astimezone(UTC)


def trade_record_for_confirmation(
  original_tool_name: str,
  act: TradeAct,
  confirmation: Mapping[str, Any],
) -> TradeRecord:
  """The record the request carries: exactly what Risk served, one instruction per preview.

  A placement records each preview's id and digest with the one disclosure's version
  and text hash; a cancel records its instruction's id, digest and ``expires_at``.
  A confirmation that cannot be recorded (a shape the act does not take, a value the
  record refuses, an expiry that is not an instant) is no record, and the ask is refused.
  """

  def unrecordable(detail: str) -> MoneyConfirmationRefused:
    return _refuse_record(
      original_tool_name,
      MONEY_CALL_WITHOUT_RECORD,
      f"could not be recorded for its approval ({detail}); nothing was asked or sent.",
    )

  if _ACT_OF_CONFIRMATION.get(str(confirmation.get("act"))) != act:
    raise unrecordable("the confirmation is not for this tool's declared act")
  try:
    if act == "cancel_order":
      _parse_expiry(confirmation.get("expires_at"))
      instructions = (
        TradeInstruction(
          instruction_id=confirmation["instruction_id"],
          instruction_sha256=confirmation["instruction_sha256"],
          expires_at=confirmation["expires_at"],
        ),
      )
    else:
      disclosure = confirmation["disclosure"]
      instructions = tuple(
        TradeInstruction(
          instruction_id=preview["preview_id"],
          instruction_sha256=preview["instruction_sha256"],
          disclosure_version=disclosure["version"],
          disclosure_sha256=disclosure["disclosure_text_sha256"],
        )
        for preview in confirmation["previews"]
      )
    return TradeRecord(act=act, instructions=instructions)
  except (KeyError, TypeError, ValueError) as exc:
    raise unrecordable(type(exc).__name__) from exc


def require_recorded_trade(
  original_tool_name: str,
  trade_act: TradeAct | None,
  trade_instructions: tuple[TradeInstruction, ...] | None,
) -> None:
  """Refuse a request whose record is not the tool's own declaration's.

  The act is re-derived from the canonical tool's registration. A money tool with
  no declaration, or a request carrying no record, or one whose act differs from
  the declaration, is refused; so is a record on a tool that declares no act.
  """

  declared = trade_act_for_tool(original_tool_name)
  if declared is None:
    if needs_confirmation(original_tool_name):
      raise _refuse_record(
        original_tool_name,
        MONEY_CALL_WITHOUT_DECLARED_ACT,
        "is a money call whose registration declares no trade act; its request is refused.",
      )
    if trade_act is None and trade_instructions is None:
      return
    raise _refuse_record(
      original_tool_name,
      MONEY_CALL_ACT_DIFFERS,
      "declares no trade act, but its request carries one; its request is refused.",
    )
  if trade_act is None or trade_instructions is None:
    raise _refuse_record(
      original_tool_name,
      MONEY_CALL_WITHOUT_RECORD,
      "is a money call whose request records no act or instructions; its request is refused.",
    )
  if trade_act != declared:
    raise _refuse_record(
      original_tool_name,
      MONEY_CALL_ACT_DIFFERS,
      f"declares act {declared!r}, but its request records {trade_act!r}; its request is refused.",
    )


def recorded_cancel_instruction(request: ApprovalRequest) -> TradeInstruction | None:
  """The one instruction a cancel's request recorded, or None.

  The only source of the cancel's instruction id on the wire: never the call's
  arguments, never the caller's ``meta``.
  """

  if request.trade_act != "cancel_order" or not request.trade_instructions:
    return None
  return request.trade_instructions[0]


def cancel_instruction_lapsed(request: ApprovalRequest, now: datetime) -> bool:
  """Whether a cancel's recorded ``expires_at`` has passed at ``now``.

  A recorded expiry that is not an instant counts as passed. A request that is not
  a cancel, or recorded no instruction, never lapses here (Risk refuses a cancel
  that names no instruction).
  """

  instruction = recorded_cancel_instruction(request)
  if instruction is None:
    return False
  try:
    return now > _parse_expiry(instruction.expires_at)
  except ValueError:
    return True


def recorded_witness_order(request: ApprovalRequest) -> WitnessKind | None:
  """The kind of witness order the request recorded at its ask, or None for any other trade.

  The one read of the recorded fact: the request carries a trade record, and the confirmation
  it recorded from the gateway's own read of Risk says ``practice`` or ``paper`` (every
  instruction was served with ``practice_order``, or every one with ``paper_order``). An older
  record, a read that was neither, and a record that says both are None.
  """

  if request.trade_record is None:
    return None
  confirmation = request.tool_args_redacted.get(CONFIRMATION_KEY)
  if not isinstance(confirmation, Mapping):
    return None
  recorded: list[WitnessKind] = [
    kind for kind in WITNESS_KINDS if confirmation.get(_RECORD_FIELD[kind]) is True
  ]
  return recorded[0] if len(recorded) == 1 else None


def _recorded_paper_accounts(confirmation: Mapping[str, Any]) -> list[Any]:
  """The ``account`` of each instruction's recorded ``paper_order``; None where one has none."""

  if confirmation.get("act") == "cancel":
    instructions: list[Any] = [confirmation]
  else:
    previews = confirmation.get("previews")
    instructions = list(previews) if isinstance(previews, list) else []
  accounts: list[Any] = []
  for instruction in instructions:
    stated = instruction.get(PAPER_ORDER_FIELD) if isinstance(instruction, Mapping) else None
    accounts.append(stated.get("account") if isinstance(stated, Mapping) else None)
  return accounts


def witness_order_on_its_instance(
  request: ApprovalRequest, witness_instance: WitnessInstance | None,
) -> WitnessKind | None:
  """The decider's witness keyword: this request is a witness order on an instance of its kind.

  The one owner of ``signed_in_person_may_decide``'s ``witness_order``. Two facts and nothing
  else: the request's recorded witness order (``recorded_witness_order``) and
  ``witness_instance``, the approval store's answer for what its keeper was started as (the
  router's ``--risk-practice-broker``, or ``--risk-paper-broker`` with ``--risk-paper-account``).
  They must be the same kind: a practice record at a paper instance, a paper record at a
  practice one and either record at an instance with no start fact are None. A paper record
  must also name the keeper's own account on every instruction: Risk states which account the
  order will be sent for, the keeper holds the one account Henry named, and an order Risk
  served as paper for any other account is not this instance's to approve.
  """

  recorded = recorded_witness_order(request)
  if recorded is None or not isinstance(witness_instance, WitnessInstance):
    return None
  if recorded != witness_instance.kind:
    return None
  if recorded == "paper":
    confirmation = request.tool_args_redacted.get(CONFIRMATION_KEY)
    accounts = _recorded_paper_accounts(confirmation) if isinstance(confirmation, Mapping) else []
    if not accounts or any(
      type(account) is not str or account != witness_instance.paper_account for account in accounts
    ):
      return None
  return recorded


def decided_by_witness(request: ApprovalRequest) -> WitnessKind | None:
  """The kind of witness decision the request's decision is, or None for any other decision.

  Both: the request recorded a witness order at its ask (``recorded_witness_order``), and its
  decision's words begin with that kind's sentence in ``WITNESS_DECISIONS``, which the vote
  records for such an approval (``approvals._record_vote_and_unblock_locked``). Words alone
  never make a live order's decision read as one: a decider's own reason can begin with any
  sentence.
  """

  recorded = recorded_witness_order(request)
  reason = request.decision_reason
  if recorded is None or not isinstance(reason, str):
    return None
  return recorded if reason.startswith(WITNESS_DECISIONS[recorded]) else None


def _practice_order(
  tool: str, reply: Mapping[str, Any], ids: Mapping[str, Any], *, nothing: str,
) -> dict[str, str] | None:
  """Risk's ``practice_order`` on one instruction, parsed once here, or None when absent.

  Risk omits the key on every answer that is not a practice order. Present, it is exactly an
  object with one key, ``sentence``, a non-empty string; present in any other form (null, a
  non-object, another key, a missing, empty or non-string sentence) the read is refused, so
  no ask is raised on a confirmation the gateway could not read.
  """

  if PRACTICE_ORDER_FIELD not in reply:
    return None
  value = reply[PRACTICE_ORDER_FIELD]
  # `_text` is empty for a non-string, so a sentence of any other type is refused below.
  sentence = _text(value["sentence"]) if isinstance(value, Mapping) and set(value) == {"sentence"} else ""
  if not sentence:
    raise _refuse(
      tool,
      CONFIRMATION_INCOMPLETE,
      f"the portfolio service's practice-order statement could not be read. Nothing was {nothing}.",
      ids=ids,
    )
  return {"sentence": sentence}


def _stated_utc_instant(value: Any) -> bool:
  """Whether ``value`` is an ISO-8601 instant that names UTC: the form Risk states ``read_at`` in."""

  if type(value) is not str or not value:
    return False
  try:
    instant = datetime.fromisoformat(value)
  except ValueError:
    return False
  return instant.tzinfo is not None and instant.utcoffset() == timedelta(0)


def _paper_order(
  tool: str, reply: Mapping[str, Any], ids: Mapping[str, Any], *, nothing: str,
) -> dict[str, str] | None:
  """Risk's ``paper_order`` on one instruction, parsed once here, or None when absent.

  Risk omits the key on every answer whose account it did not prove paper at that read (an
  unreadable broker and every error answer among them). Present, it is exactly an object with
  the keys of ``PAPER_ORDER_KEYS``, each a non-blank string: ``sentence``, Risk's words for
  the ask; ``account``, the account the order will be sent for, masked whole
  (``witness_instance.MASKED_ACCOUNT``); ``port_class``, ``paper``; ``route``, ``direct``;
  ``read_at``, a UTC
  instant. Present in any other form (null, false, a non-object, a missing or unknown key, a
  value that is not a string or is blank, another port class or route, an account that is
  unmasked or masked to nothing, a time that is not a UTC instant) the read is refused, so no
  ask is raised on a confirmation the gateway could not read: it is never read as absent, and
  never recorded as an order that is merely not paper. What Risk stated is recorded verbatim.
  ``read_at`` differs at every read and is compared with nothing; no reader compares or hashes
  the statement whole (the decision reads its presence and ``account``).
  """

  if PAPER_ORDER_FIELD not in reply:
    return None
  value = reply[PAPER_ORDER_FIELD]
  if (
    isinstance(value, Mapping)
    and set(value) == set(PAPER_ORDER_KEYS)
    and all(type(value[key]) is str and value[key].strip() for key in PAPER_ORDER_KEYS)
    and all(value[key] == fixed for key, fixed in _PAPER_ORDER_FIXED.items())
    and MASKED_ACCOUNT.fullmatch(value["account"]) is not None
    and _stated_utc_instant(value["read_at"])
  ):
    return {key: value[key] for key in PAPER_ORDER_KEYS}
  raise _refuse(
    tool,
    CONFIRMATION_INCOMPLETE,
    f"the portfolio service's paper-account statement could not be read. Nothing was {nothing}.",
    ids={**ids, "statement": PAPER_ORDER_FIELD},
  )


def _witness_statement(
  tool: str, reply: Mapping[str, Any], ids: Mapping[str, Any], *, nothing: str,
) -> tuple[WitnessKind, dict[str, str]] | None:
  """Risk's witness statement on one instruction: its kind and what Risk served, or None.

  Each statement is parsed by its one parser. Risk never serves both on one answer (a
  practice installation refuses Interactive Brokers at its start), so both is an answer the
  gateway could not read and the read is refused.
  """

  practice = _practice_order(tool, reply, ids, nothing=nothing)
  paper = _paper_order(tool, reply, ids, nothing=nothing)
  if practice is not None and paper is not None:
    raise _refuse(
      tool,
      CONFIRMATION_INCOMPLETE,
      "the portfolio service stated one instruction as both a practice order and a "
      f"paper-account order. Nothing was {nothing}.",
      ids=ids,
    )
  if practice is not None:
    return "practice", practice
  if paper is not None:
    return "paper", paper
  return None


def _masked_reference(
  tool: str, reply: Mapping[str, Any], ids: Mapping[str, Any], *, nothing: str,
) -> str | None:
  """Risk's ``masked_reference`` on one confirmation, or None when Risk did not state it.

  Present, it is a string in Risk's mask (``_MASKED_REFERENCE``); in any other form (not a
  string, an account number) the read is refused, so no card is ever handed an unmasked
  account under this name.

  Absent is accepted for the pairing window only: Risk revisions before the one that serves
  the key on both reads do not state it, and a card then prints the account's name alone.
  Removal condition: when ``config/sibling_floors.json`` holds ``risk_module`` at the revision
  that serves ``masked_reference`` (PORTFOLIO posts it), absent refuses the read as
  ``confirmation_incomplete`` and this arm goes with
  ``test_masked_reference_absent_is_accepted_for_the_pairing_window``.
  """

  if MASKED_REFERENCE_FIELD not in reply:
    return None
  value = reply[MASKED_REFERENCE_FIELD]
  if type(value) is str and _MASKED_REFERENCE.fullmatch(value) is not None:
    return value
  raise _refuse(
    tool,
    CONFIRMATION_INCOMPLETE,
    f"the portfolio service's masked account could not be read. Nothing was {nothing}.",
    ids={**ids, "statement": MASKED_REFERENCE_FIELD},
  )


def _account_statements(
  tool: str, reply: Mapping[str, Any], ids: Mapping[str, Any], *, nothing: str,
) -> dict[str, Any]:
  """What one instruction's record carries of its account and its witness statement.

  ``masked_reference`` when Risk states it, and the witness statement when Risk served one.
  A paper statement names the account the order will be sent for, in the same mask: the two
  are one fact stated twice on one answer, so when both are present and differ the gateway
  could not read the answer and the read is refused.
  """

  masked = _masked_reference(tool, reply, ids, nothing=nothing)
  statement = _witness_statement(tool, reply, ids, nothing=nothing)
  if (
    masked is not None and statement is not None
    and statement[0] == "paper" and statement[1]["account"] != masked
  ):
    raise _refuse(
      tool,
      CONFIRMATION_INCOMPLETE,
      "the portfolio service named two different accounts for one instruction. "
      f"Nothing was {nothing}.",
      ids={**ids, "statement": PAPER_ORDER_FIELD},
    )
  recorded: dict[str, Any] = {}
  if masked is not None:
    recorded[MASKED_REFERENCE_FIELD] = masked
  if statement is not None:
    recorded[_STATEMENT_FIELD[statement[0]]] = statement[1]
  return recorded


def _risk_message(reply: Mapping[str, Any]) -> str | None:
  return _text(reply.get("message")) or _text(reply.get("error")) or None


async def read_money_confirmation(
  original_tool_name: str,
  tool_input: Mapping[str, Any],
  read: ReadRisk,
) -> dict[str, Any]:
  """Return what Risk served for this call, or raise ``MoneyConfirmationRefused``."""

  if original_tool_name == CANCEL_TOOL:
    return await _read_cancel(tool_input, read)
  if original_tool_name in PLACEMENT_TOOLS:
    return await _read_placement(original_tool_name, tool_input, read)
  raise ValueError(f"{original_tool_name!r} has no confirmation read")


async def _call(
  read: ReadRisk,
  tool: str,
  read_tool: str,
  read_input: dict[str, Any],
  ids: Mapping[str, Any],
) -> Mapping[str, Any]:
  try:
    result, error = await read(read_tool, read_input)
  except Exception:
    result, error = None, True
  if error:
    raise _refuse(
      tool,
      RISK_UNREACHABLE,
      "the portfolio service could not be reached to confirm it. Nothing was "
      "placed; try again.",
      ids=ids,
    )
  if not isinstance(result, Mapping):
    raise _refuse(
      tool,
      CONFIRMATION_INCOMPLETE,
      "the portfolio service's confirmation was incomplete. Nothing was placed.",
      ids=ids,
    )
  return result


def _parse_preview_ids(raw: Any) -> list[str]:
  """The preview ids of a basket, as Risk's ``parse_list`` reads them.

  A JSON array, or a comma-separated string; an element that is empty after
  trimming is skipped; a JSON value that is not an array is refused. Anything
  Risk would not read the same way is refused here too, never guessed at.
  """

  if isinstance(raw, list):
    items = [str(item) for item in raw]
  elif isinstance(raw, str):
    text = raw.strip()
    if not text:
      return []
    try:
      parsed = json.loads(text)
    except json.JSONDecodeError:
      items = text.split(",")
    else:
      if not isinstance(parsed, list):
        return []
      items = [str(item) for item in parsed]
  else:
    return []
  ids: list[str] = []
  for item in items:
    preview_id = item.strip()
    if preview_id and preview_id not in ids:
      ids.append(preview_id)
  return ids


def _same_preview(requested: str, served: Any) -> bool:
  served_text = _text(served)
  try:
    return uuid.UUID(requested) == uuid.UUID(served_text)
  except ValueError:
    return requested == served_text


async def _read_placement(
  tool: str,
  tool_input: Mapping[str, Any],
  read: ReadRisk,
) -> dict[str, Any]:
  if tool == BASKET_TOOL:
    preview_ids = _parse_preview_ids(tool_input.get("preview_ids"))
    if not preview_ids:
      raise _refuse(
        tool,
        CONFIRMATION_INCOMPLETE,
        "the call names no preview ids that can be read. Nothing was placed.",
      )
  else:
    preview_id = _text(tool_input.get("preview_id"))
    if not preview_id:
      raise _refuse(
        tool,
        CONFIRMATION_INCOMPLETE,
        "the call names no preview id. Nothing was placed.",
      )
    preview_ids = [preview_id]

  previews: list[dict[str, Any]] = []
  disclosure: dict[str, Any] | None = None
  # A basket is refused whole: the first preview that fails ends the read.
  for preview_id in preview_ids:
    ids = {"preview_id": preview_id}
    reply = await _call(
      read, tool, TRADE_CONFIRMATION_TOOL, {"preview_id": preview_id}, ids
    )
    preview, preview_disclosure = _placement_preview(tool, preview_id, reply, ids)
    if disclosure is None:
      disclosure = preview_disclosure
    elif disclosure != preview_disclosure:
      raise _refuse(
        tool,
        CONFIRMATION_INCOMPLETE,
        "the previews were served under different disclosures. Nothing was placed.",
        ids=ids,
      )
    previews.append(preview)
  assert disclosure is not None
  # Recorded only when true, so an answer without it reads exactly as before. A basket with
  # one preview Risk did not serve as a witness order of that kind is not one. A basket Risk
  # served part as practice orders and part as paper-account orders is refused whole: no one
  # installation serves both.
  served: list[WitnessKind] = [
    kind for kind in WITNESS_KINDS
    if any(_STATEMENT_FIELD[kind] in preview for preview in previews)
  ]
  if len(served) > 1:
    raise _refuse(
      tool,
      CONFIRMATION_INCOMPLETE,
      "the previews were served as practice orders and as paper-account orders together. "
      "Nothing was placed.",
    )
  return {
    "act": "placement",
    "tool": tool,
    "disclosure": disclosure,
    "previews": previews,
    **{
      _RECORD_FIELD[kind]: True
      for kind in served
      if all(_STATEMENT_FIELD[kind] in preview for preview in previews)
    },
  }


def _placement_preview(
  tool: str,
  preview_id: str,
  reply: Mapping[str, Any],
  ids: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
  if reply.get("status") == "error":
    not_found = _text(reply.get("error_code")) == _PREVIEW_NOT_FOUND_CODE
    raise _refuse(
      tool,
      PREVIEW_NOT_FOUND if not_found else PREVIEW_INVALID,
      _risk_message(reply) or "Preview cannot be approved; create a new preview",
      risk_message=_risk_message(reply),
      ids=ids,
    )
  if reply.get("is_executable") is False:
    status = _text(reply.get("status")) or None
    raise _refuse(
      tool,
      PREVIEW_NOT_EXECUTABLE,
      f"the preview is {status or 'not executable'}. Nothing was placed; "
      "preview again for a new approval.",
      risk_status=status,
      ids=ids,
    )
  raw_disclosure = reply.get("disclosure")
  disclosure_ok = isinstance(raw_disclosure, Mapping) and all(
    _text(raw_disclosure.get(field)) for field in _DISCLOSURE_REQUIRED
  )
  if (
    reply.get("is_executable") is not True
    or not disclosure_ok
    or not _text(reply.get("instruction_sha256"))
    or not _same_preview(preview_id, reply.get("preview_id"))
  ):
    raise _refuse(
      tool,
      CONFIRMATION_INCOMPLETE,
      "the portfolio service's confirmation was incomplete. Nothing was placed.",
      ids=ids,
    )
  assert isinstance(raw_disclosure, Mapping)
  # The recorded hash is the disclosure text's, never the published document's
  # ``content_sha256``.
  disclosure = {
    field: raw_disclosure[field]
    for field in _DISCLOSURE_FIELDS
    if _text(raw_disclosure.get(field))
  }
  preview: dict[str, Any] = {
    "preview_id": _text(reply.get("preview_id")),
    "instruction_sha256": _text(reply.get("instruction_sha256")),
    "is_executable": True,
  }
  preview.update({field: reply[field] for field in _PLACEMENT_FIELDS if field in reply})
  preview.update(_account_statements(tool, reply, ids, nothing="placed"))
  return preview, disclosure


async def _read_cancel(tool_input: Mapping[str, Any], read: ReadRisk) -> dict[str, Any]:
  tool = CANCEL_TOOL
  account_id = _identifier(tool_input.get("account_id"))
  order_id = _identifier(tool_input.get("order_id"))
  if not order_id:
    raise _refuse(
      tool,
      CONFIRMATION_INCOMPLETE,
      "the call names no order to confirm. Nothing was cancelled.",
    )
  ids = {"order_id": order_id}
  compose_input = {"account_id": account_id, "order_id": order_id} if account_id else {"order_id": order_id}
  # One compose per ask: it stores a new instruction each time it is called.
  reply = await _call(read, tool, CANCEL_CONFIRMATION_TOOL, compose_input, ids)
  if reply.get("status") == "error":
    raise _refuse(
      tool,
      CANCEL_NOT_CONFIRMABLE,
      _risk_message(reply) or "the cancel could not be confirmed. Nothing was cancelled.",
      risk_message=_risk_message(reply),
      ids=ids,
    )
  instruction_id = _text(reply.get("instruction_id"))
  instruction_sha256 = _text(reply.get("instruction_sha256"))
  expires_at = _text(reply.get("expires_at"))
  if not (instruction_id and instruction_sha256 and expires_at):
    raise _refuse(
      tool,
      CONFIRMATION_INCOMPLETE,
      "the portfolio service's confirmation was incomplete. Nothing was cancelled.",
      ids=ids,
    )
  order = reply.get("order")
  stated = _account_statements(tool, reply, ids, nothing="cancelled")
  return {
    "act": "cancel",
    "tool": tool,
    "instruction_id": instruction_id,
    "instruction_sha256": instruction_sha256,
    "expires_at": expires_at,
    "provider": reply.get("provider"),
    "brokerage_order_id": reply.get("brokerage_order_id"),
    **{field: reply[field] for field in _ACCOUNT_FIELDS if field in reply},
    # What the order is when Risk holds it; otherwise Risk's own statement that it holds none.
    "order": dict(order) if isinstance(order, Mapping) and order else None,
    "order_statement": _text(reply.get("order_statement")) or None,
    **stated,
    # A cancel is one instruction, so its witness statement is the whole call's fact.
    **{_RECORD_FIELD[kind]: True for kind in WITNESS_KINDS if _STATEMENT_FIELD[kind] in stated},
  }


def _identifier(value: Any) -> str:
  if isinstance(value, bool):
    return ""
  if isinstance(value, int):
    return str(value)
  return _text(value)
