"""A run owner's call rows: the child reports each tool call, the gateway records it.

Child side. The reporter belongs to the child process of one run owner and is
handed to every runner that child builds, sub-agents and forks included. A
runner outside a run owner's child has none and reports nothing. It does not
ride on the approval route: a sub-agent's route drops the private lane, and
``run_agent`` is itself classed read-only.

``report_intent`` is the one question the runner asks when a call is about to
dispatch: may it? It gives the call a ``call_seq`` from the reporter's one
counter (a provider's tool call id repeats across turns, so it cannot key a
row) and sends the intent up the event channel's private lane. A read-only call
(the risk owner's ``get_tool_risk_value``) never waits and is never refused. Any
other call is dispatched only on the run owner's acknowledgement that its row
is recorded; without an approval channel no acknowledgement can reach the
child, so it is refused at once. The acknowledgement comes back on the approval
channel as a second frame kind, already decoded by that channel's one reader;
``deliver_acknowledgement`` hands it to the call that waits, by ``call_seq``,
and drops a late or unknown one. ``report_outcome`` reports a dispatched call's
result where the runner records it, and ``report_parked`` names the approval a
call parks on (the approval's own id, never a provider's tool call id, matches
the call's row to its approval row); neither waits or fails the call.

Load rows. ``report_load`` sends one party's tool-load record (``LoadRecord``) up
the same lane as a ``load`` frame, numbered from the reporter's run-wide
``load_seq`` counter, and never waits: the fold that calls it is synchronous.
Invalid parties or unserialisable records raise before drawing a number. The
owner drops frames with an invalid party or record. ``ensure_loads_recorded`` waits for
loads: before an approval park it sends a ``load_barrier`` frame naming the last
``load_seq`` it assigned and waits for the owner's acknowledgement, which comes
only when the run's rows hold every number from 1 to it. The acknowledgement is
the call acknowledgement the approval channel already carries, matched by a
``call_seq`` the barrier draws from the reporter's one call counter, so no call's
waiter can be resolved by it and the channel's wire format is unchanged.
``loads_for_replay`` reads a run's chain of load rows and refuses what is not
whole.

Parent side. ``handle_call_row_frame`` takes the frames in arrival order,
classes the call itself, writes the row, and when the child asked to wait calls
back with the answer.
"""

from __future__ import annotations

from contextvars import ContextVar


import asyncio
from dataclasses import dataclass
import itertools
import json
import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping

from agent_workflow_contracts.ids import parse_decision_id

from .mcp_activation import LoadRecord, require_load_party
from .runner_tool_audit import get_tool_risk_value

if TYPE_CHECKING:
  from .autonomous_approval_channel import AutonomousCallAcknowledgement
  from .autonomous_run_store import AutonomousRunStore

CURRENT_INPUT_CALL: ContextVar[tuple[int, str] | None] = ContextVar("current_input_call", default=None)

_LOGGER = logging.getLogger("agent_gateway.call_row_lane")

CALL_INTENT_NOT_RECORDED = "call_intent_not_recorded"
# Key of a call-row frame inside the event channel's private capture payload.
CALL_ROW_PAYLOAD_KEY = "call_row"
# How long a call that can have an effect waits for its acknowledgement: above
# the run store's 5 second busy timeout, which bounds the owner's insert.
CALL_ACKNOWLEDGEMENT_WAIT_SECONDS = 10.0
# The owner's bound on sending one acknowledgement on the approval channel.
CALL_ACKNOWLEDGEMENT_SEND_SECONDS = 2.0

_INTENT_NOT_RECORDED_REASON = "intent_not_recorded"
_OUTCOME_NOT_DISPATCHED = "not_dispatched"
_INPUT_REQUEST_FIELDS = frozenset({"kind", "call_seq", "ack_seq", "decision_id", "request", "requested_at"})
_INPUT_ANSWER_FIELDS = frozenset({"kind", "call_seq", "ack_seq", "decision_id", "answer_digest", "received_at"})
_INPUT_CONTINUATION_FIELDS = _INPUT_ANSWER_FIELDS - {"call_seq"}


@dataclass(frozen=True)
class InputContinuationFacts:
  decision_id: str
  chain: tuple[str, ...]

_INTENT_FIELDS = frozenset({"kind", "call_seq", "tool_call_id", "tool_name", "intent_at", "wait"})
_OUTCOME_FIELDS = frozenset({"kind", "call_seq", "outcome", "outcome_at"})
_PARKED_FIELDS = frozenset({"kind", "call_seq", "approval_id"})
_LOAD_FIELDS = frozenset({"kind", "load_seq", "party", "record", "recorded_at"})
_LOAD_BARRIER_FIELDS = frozenset({"kind", "through_seq", "call_seq"})
LOADS_NOT_RECORDED = "loads_not_recorded"
LOAD_REPLAY_INCOMPLETE = "incomplete"
LOAD_REPLAY_UNREADABLE = "unreadable"
LOAD_REPLAY_UNATTRIBUTED = "unattributed"


@dataclass(frozen=True)
class PartyLoad:
  control_run_id: str
  load_seq: int
  party: str
  record: LoadRecord


@dataclass(frozen=True, slots=True)
class CallReport:
  """What the runner keeps of one reported call.

  ``refusal`` is the error the call's result carries when it must not dispatch.
  ``call_seq`` is the row's key: ``None`` only when the call was refused before
  any row was asked for.
  """

  call_seq: int | None
  refusal: dict[str, str] | None


# What a runner without a reporter keeps: nothing was reported, nothing refused.
NO_CALL_REPORT = CallReport(None, None)


def _refusal(tool_name: str) -> dict[str, str]:
  return {
    "code": CALL_INTENT_NOT_RECORDED,
    "message": (
      f"Tool '{tool_name}' was not dispatched: this run could not record "
      "the call before it ran, so it had no effect. The same call may be "
      "made again."
    ),
  }


def _resolve_waiter(waiter: asyncio.Future[AutonomousCallAcknowledgement], acknowledgement: AutonomousCallAcknowledgement) -> None:
  if not waiter.done():
    waiter.set_result(acknowledgement)


class CallRowReporter:
  """The child's side of a run owner's call rows.

  ``send_frame`` sends one call-row frame on the event channel's private lane;
  it runs on the child's event loop like every other send on that channel.
  """

  def __init__(
    self,
    *,
    has_approval_channel: bool,
    send_frame: Callable[[dict[str, Any]], None],
    clock: Callable[[], float] = time.time,
    acknowledgement_wait_seconds: float = CALL_ACKNOWLEDGEMENT_WAIT_SECONDS,
  ) -> None:
    self._has_approval_channel = has_approval_channel
    self._send_frame = send_frame
    self._clock = clock
    self._acknowledgement_wait_seconds = acknowledgement_wait_seconds
    # ``next`` on a ``count`` is one C call: atomic under the GIL, so runners on
    # the loop and any thread that reaches the hook draw distinct numbers.
    self._call_seq = itertools.count(1)
    self._waiters: dict[int, asyncio.Future[AutonomousCallAcknowledgement]] = {}
    # A load's number and the highest number drawn move together under one lock, so
    # the barrier never checks fewer loads than were drawn (threads reach the hook too).
    self._load_lock = threading.Lock()
    self._load_seq = itertools.count(1)
    self._last_load_seq = 0

  def _send(self, frame: dict[str, Any]) -> bool:
    try:
      self._send_frame(frame)
    except Exception:
      _LOGGER.warning("Call-row frame could not be sent | kind=%s call_seq=%s", frame["kind"], frame.get("call_seq"), exc_info=True)
      return False
    return True

  async def report_intent(
    self,
    *,
    tool_call_id: str,
    tool_name: str,
  ) -> CallReport:
    """Report a call about to dispatch; its ``refusal`` is None when it may."""

    read_only = get_tool_risk_value(tool_name) == "read_only"
    if not read_only and not self._has_approval_channel:
      return CallReport(None, _refusal(tool_name))
    call_seq = next(self._call_seq)
    frame = {
      "kind": "call_intent",
      "call_seq": call_seq,
      "tool_call_id": tool_call_id,
      "tool_name": tool_name,
      "intent_at": self._clock(),
      "wait": not read_only,
    }
    if read_only:
      self._send(frame)
      return CallReport(call_seq, None)
    waiter: asyncio.Future[AutonomousCallAcknowledgement] = asyncio.get_running_loop().create_future()
    self._waiters[call_seq] = waiter
    try:
      if not self._send(frame):
        return self._refused(call_seq, tool_name)
      try:
        acknowledgement = await asyncio.wait_for(waiter, self._acknowledgement_wait_seconds)
      except TimeoutError:
        return self._refused(call_seq, tool_name)
    except asyncio.CancelledError:
      # Cancelled before dispatch: the call never ran, whatever the owner recorded.
      self.report_outcome(call_seq, _OUTCOME_NOT_DISPATCHED)
      raise
    finally:
      self._waiters.pop(call_seq, None)
    if not acknowledgement.recorded:
      return self._refused(call_seq, tool_name)
    return CallReport(call_seq, None)

  def _refused(self, call_seq: int, tool_name: str) -> CallReport:
    self.report_outcome(call_seq, _OUTCOME_NOT_DISPATCHED)
    return CallReport(call_seq, _refusal(tool_name))

  async def report_input_frame(self, frame: dict[str, Any]) -> str | None:
    """Record a request or durable answer through the lane's unnumbered acknowledgement."""
    if not self._has_approval_channel:
      return "input_request_not_recorded" if frame["kind"] == "input_request" else "input_answer_not_recorded"
    ack_seq = next(self._call_seq)
    frame = {**frame, "ack_seq": ack_seq}
    waiter: asyncio.Future[AutonomousCallAcknowledgement] = asyncio.get_running_loop().create_future()
    self._waiters[ack_seq] = waiter
    try:
      if not self._send(frame):
        return "input_frame_not_recorded"
      try:
        acknowledgement = await asyncio.wait_for(waiter, self._acknowledgement_wait_seconds)
      except TimeoutError:
        return "input_frame_not_recorded"
      return None if acknowledgement.recorded else acknowledgement.refusal or "input_frame_not_recorded"
    finally:
      self._waiters.pop(ack_seq, None)

  def report_load(self, record: LoadRecord, *, party: str) -> int | None:
    """Send one load record to the run owner; never waits. Returns the ``load_seq`` it sent.

    A record that cannot be serialised as the channel encodes it is refused: this
    raises before any number is drawn, so the fold does not append the load (D1).
    Every failure after the number is drawn (the clock, the send) returns None and
    leaves a gap in the owner's rows that the approval-park barrier and the replay
    both refuse. The returned number is this call's own, so a caller never reads it
    back under a second lock while another load may have drawn the next one.
    """

    require_load_party(party)
    payload = record.to_json()
    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    with self._load_lock:
      load_seq = next(self._load_seq)
      self._last_load_seq = load_seq
    try:
      recorded_at = self._clock()
    except Exception:
      _LOGGER.warning("Load %s was not sent: the clock failed", load_seq, exc_info=True)
      return None
    if not self._send({"kind": "load", "load_seq": load_seq, "party": party, "record": payload, "recorded_at": recorded_at}):
      return None
    return load_seq

  def last_load_seq(self) -> int:
    """The last ``load_seq`` this reporter assigned, or 0 before its first load.

    A fork records it at launch, with the run's ``control_run_id``, as the point
    up to which it inherits its parent's rows (A38 D7). A load refused before its
    number was drawn does not move it.
    """

    with self._load_lock:
      return self._last_load_seq

  async def ensure_loads_recorded(self) -> str | None:
    """Wait until the owner holds every load this run sent; the refusal when it does not, else None.

    A run that sent no load returns None at once and sends no frame. The wait has
    the intent's bound. A send that fails, a refusal and a timeout all refuse.
    """

    through_seq = self.last_load_seq()
    if through_seq == 0:
      return None
    if not self._has_approval_channel:
      return LOADS_NOT_RECORDED
    call_seq = next(self._call_seq)
    waiter: asyncio.Future[AutonomousCallAcknowledgement] = asyncio.get_running_loop().create_future()
    self._waiters[call_seq] = waiter
    try:
      if not self._send({"kind": "load_barrier", "through_seq": through_seq, "call_seq": call_seq}):
        return LOADS_NOT_RECORDED
      try:
        acknowledgement = await asyncio.wait_for(waiter, self._acknowledgement_wait_seconds)
      except TimeoutError:
        return LOADS_NOT_RECORDED
    finally:
      self._waiters.pop(call_seq, None)
    if acknowledgement.recorded:
      return None
    return acknowledgement.refusal or LOADS_NOT_RECORDED

  def report_outcome(self, call_seq: int, outcome: str) -> None:
    """Report a reported call's outcome (``completed`` or ``not_dispatched``); never waits, never fails the call."""

    self._send({
      "kind": "call_outcome",
      "call_seq": call_seq,
      "outcome": outcome,
      "outcome_at": self._clock(),
    })

  def report_parked(self, call_seq: int, approval_id: str) -> None:
    """Report that a dispatched call parked on the approval whose own id this is.

    The approval id, never a provider's tool call id, is what matches the call's
    row to its approval row. Never waits, never fails or delays the park.
    """

    self._send({
      "kind": "call_parked",
      "call_seq": call_seq,
      "approval_id": approval_id,
    })

  def deliver_acknowledgement(self, acknowledgement: AutonomousCallAcknowledgement) -> None:
    """Hand a decoded acknowledgement to the call that waits for it; a late or unknown one is dropped.

    Runs on whichever thread the channel's receiver delivers on, and never
    raises into the loop that delivers approval decisions.
    """

    waiter = self._waiters.get(acknowledgement.call_seq)
    if waiter is None:
      return
    try:
      waiter.get_loop().call_soon_threadsafe(_resolve_waiter, waiter, acknowledgement)
    except RuntimeError:
      # The waiter's loop is closed: nothing waits any more.
      return


def _require_text(value: object, *, field_name: str) -> str:
  if type(value) is not str or not value:
    raise ValueError(f"call-row frame {field_name} is invalid")
  return value


def _require_call_seq(value: object) -> int:
  if type(value) is not int or value < 1:
    raise ValueError("call-row frame call_seq is invalid")
  return value


def _require_time(value: object, *, field_name: str) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
    raise ValueError(f"call-row frame {field_name} is invalid")
  return float(value)


AcknowledgeCall = Callable[[int, str | None], Awaitable[None]]


async def _handle_intent(
  frame: Mapping[str, Any],
  *,
  store: AutonomousRunStore,
  control_run_id: str,
  acknowledge: AcknowledgeCall,
) -> None:
  refusal: str | None = None
  try:
    if set(frame) != _INTENT_FIELDS:
      raise ValueError("call-row intent frame fields are invalid")
    call_seq = _require_call_seq(frame["call_seq"])
    tool_name = _require_text(frame["tool_name"], field_name="tool_name")
    recorded = store.record_call_intent(
      control_run_id=control_run_id,
      call_seq=call_seq,
      tool_call_id=_require_text(frame["tool_call_id"], field_name="tool_call_id"),
      tool_name=tool_name,
      # The call is classed here, by the risk owner, never by the child's word.
      tool_risk=get_tool_risk_value(tool_name),
      intent_at=_require_time(frame["intent_at"], field_name="intent_at"),
    )
    if not recorded:
      refusal = _INTENT_NOT_RECORDED_REASON
  except Exception:
    _LOGGER.exception("Call intent could not be recorded | control_run_id=%s", control_run_id)
    refusal = _INTENT_NOT_RECORDED_REASON
  wait = frame.get("wait") is True
  seq = frame.get("call_seq")
  if wait and type(seq) is int and seq >= 1:
    await acknowledge(seq, refusal)


async def _handle_outcome(
  frame: Mapping[str, Any],
  *,
  store: AutonomousRunStore,
  control_run_id: str,
  acknowledge: AcknowledgeCall,
) -> None:
  del acknowledge
  try:
    if set(frame) != _OUTCOME_FIELDS:
      raise ValueError("call-row outcome frame fields are invalid")
    store.record_call_outcome(
      control_run_id=control_run_id,
      call_seq=_require_call_seq(frame["call_seq"]),
      outcome=_require_text(frame["outcome"], field_name="outcome"),
      outcome_at=_require_time(frame["outcome_at"], field_name="outcome_at"),
    )
  except Exception:
    _LOGGER.exception("Call outcome could not be recorded | control_run_id=%s", control_run_id)


async def _handle_parked(
  frame: Mapping[str, Any],
  *,
  store: AutonomousRunStore,
  control_run_id: str,
  acknowledge: AcknowledgeCall,
) -> None:
  del acknowledge
  try:
    if set(frame) != _PARKED_FIELDS:
      raise ValueError("call-row parked frame fields are invalid")
    store.record_call_parked(
      control_run_id=control_run_id,
      call_seq=_require_call_seq(frame["call_seq"]),
      approval_id=_require_text(frame["approval_id"], field_name="approval_id"),
    )
  except Exception:
    _LOGGER.exception("Call park could not be recorded | control_run_id=%s", control_run_id)


def _require_seq(value: object, *, field_name: str) -> int:
  if type(value) is not int or value < 1:
    raise ValueError(f"call-row frame {field_name} is invalid")
  return value


async def _handle_load(
  frame: Mapping[str, Any],
  *,
  store: AutonomousRunStore,
  control_run_id: str,
  acknowledge: AcknowledgeCall,
) -> None:
  del acknowledge
  try:
    if set(frame) != _LOAD_FIELDS:
      raise ValueError("call-row load frame fields are invalid")
    load_seq = _require_seq(frame["load_seq"], field_name="load_seq")
    party = frame["party"]
    require_load_party(party)
    # Parsed before it is written: a record the replay could not read is never stored.
    record = LoadRecord.from_json(frame["record"])
    recorded_at = _require_time(frame["recorded_at"], field_name="recorded_at")
    if not store.record_load(
      control_run_id=control_run_id,
      load_seq=load_seq,
      party=party,
      record_json=json.dumps(record.to_json(), sort_keys=True, separators=(",", ":")),
      recorded_at=recorded_at,
    ):
      _LOGGER.warning("Load row refused | control_run_id=%s load_seq=%s", control_run_id, load_seq)
  except Exception:
    _LOGGER.exception("Load could not be recorded | control_run_id=%s", control_run_id)


async def _handle_load_barrier(
  frame: Mapping[str, Any],
  *,
  store: AutonomousRunStore,
  control_run_id: str,
  acknowledge: AcknowledgeCall,
) -> None:
  refusal: str | None = None
  try:
    if set(frame) != _LOAD_BARRIER_FIELDS:
      raise ValueError("call-row load barrier frame fields are invalid")
    through_seq = _require_seq(frame["through_seq"], field_name="through_seq")
    held = {row.load_seq for row in store.loads(control_run_id)}
    if not held.issuperset(range(1, through_seq + 1)):
      refusal = LOADS_NOT_RECORDED
  except Exception:
    _LOGGER.exception("Load barrier could not be checked | control_run_id=%s", control_run_id)
    refusal = LOADS_NOT_RECORDED
  seq = frame.get("call_seq")
  if type(seq) is int and seq >= 1:
    await acknowledge(seq, refusal)


async def _handle_input_request(frame: Mapping[str, Any], *, store: AutonomousRunStore,
                                control_run_id: str, acknowledge: AcknowledgeCall) -> None:
  from agent_workflow_contracts.input_requests import parse_tool_input_request
  refusal: str | None = None
  try:
    if set(frame) != _INPUT_REQUEST_FIELDS:
      raise ValueError("invalid input request frame")
    request = parse_tool_input_request(frame["request"])
    call_seq = _require_call_seq(frame["call_seq"])
    decision_id = parse_decision_id(frame["decision_id"])
    requested_at = _require_time(frame["requested_at"], field_name="requested_at")
  except Exception:
    refusal = "input_request_unparseable"
  else:
    try:
      refusal = store.record_input_request(
        control_run_id=control_run_id, call_seq=call_seq,
        decision_id=decision_id, request_json=request.model_dump_json(),
        requested_at=requested_at,
      )
    except Exception:
      refusal = "input_request_not_recorded"
  seq = frame.get("ack_seq")
  if type(seq) is int and seq > 0:
    await acknowledge(seq, refusal)


async def _handle_input_answer(frame: Mapping[str, Any], *, store: AutonomousRunStore,
                               control_run_id: str, acknowledge: AcknowledgeCall) -> None:
  refusal: str | None = None
  try:
    if set(frame) != _INPUT_ANSWER_FIELDS:
      raise ValueError("invalid input answer frame")
    refusal = store.acknowledge_input_request(
      control_run_id, _require_call_seq(frame["call_seq"]),
      parse_decision_id(frame["decision_id"]),
      _require_text(frame["answer_digest"], field_name="answer_digest"),
      _require_time(frame["received_at"], field_name="received_at"),
    )
  except Exception:
    refusal = "input_answer_not_recorded"
  seq = frame.get("ack_seq")
  if type(seq) is int and seq > 0:
    await acknowledge(seq, refusal)


_FRAME_HANDLERS = {
  "input_request": _handle_input_request,
  "input_answer_received": _handle_input_answer,
  "call_intent": _handle_intent,
  "call_outcome": _handle_outcome,
  "load": _handle_load,
  "load_barrier": _handle_load_barrier,
  "call_parked": _handle_parked,
}


async def handle_call_row_frame(
  frame: object,
  *,
  store: AutonomousRunStore,
  control_run_id: str,
  acknowledge: AcknowledgeCall,
  continuation: InputContinuationFacts | None,
) -> None:
  """Handle one child call-row frame, in the order frames arrive; never raises.

  The kind is read here and nowhere else. A frame of a kind this revision does
  not know is dropped: a store error on an intent is the child's refusal, never
  an exception into the drain that delivers the run's events.
  """

  kind = frame.get("kind") if isinstance(frame, Mapping) else None
  handler = _FRAME_HANDLERS.get(kind) if type(kind) is str else None
  if handler is None or not isinstance(frame, Mapping):
    _LOGGER.warning("Call-row frame of unknown kind dropped | control_run_id=%s kind=%r", control_run_id, kind)
    return
  if kind == "input_answer_received" and set(frame) == _INPUT_CONTINUATION_FIELDS:
    refusal = "input_continuation_mismatch"
    try:
      decision_id = parse_decision_id(frame["decision_id"])
      if continuation is not None and decision_id == continuation.decision_id:
        refusal = store.acknowledge_input_continuation(
          control_run_id, decision_id,
          _require_text(frame["answer_digest"], field_name="answer_digest"),
          continuation.chain,
          _require_time(frame["received_at"], field_name="received_at"),
        )
    except Exception:
      refusal = "input_answer_not_recorded"
    seq = frame.get("ack_seq")
    if type(seq) is int and seq > 0:
      await acknowledge(seq, refusal)
    return
  await handler(frame, store=store, control_run_id=control_run_id, acknowledge=acknowledge)


class LoadReplayRefused(Exception):
  """A run's load rows cannot be read as the whole record of its loads.

  ``code`` is ``incomplete`` (``control_run_id``'s rows skip the numbers in
  ``missing``), ``unattributed`` (those numbers have no party), or ``unreadable``
  (that run's rows, or its link to its predecessor, cannot be read).
  """

  def __init__(self, code: str, control_run_id: str, missing: tuple[int, ...] = ()) -> None:
    super().__init__(f"load replay {code}: run {control_run_id} missing {list(missing)}")
    self.code = code
    self.control_run_id = control_run_id
    self.missing = missing


def loads_for_replay(
  store: AutonomousRunStore,
  control_run_id: str,
  *,
  resumed_from_of: Callable[[str], str | None],
) -> list[PartyLoad]:
  """The load records of a run and its predecessors, oldest run first, each run in load_seq order.

  ``resumed_from_of`` names a run's predecessor (None for the first run) and
  raises when it cannot. Every run's rows must be exactly 1..n: a gap refuses as
  ``incomplete`` naming the run and the numbers, and a run whose rows or link
  cannot be read refuses as ``unreadable``. Never a shorter list. A lost tail
  leaves no gap and cannot be seen here.
  Rows without a party refuse as ``unattributed``, naming their run and numbers.
  A party's view is the rows whose party is in its lineage set; the caller filters.
  """

  chain: list[str] = []
  current: str | None = control_run_id
  while current is not None:
    if current in chain:
      raise LoadReplayRefused(LOAD_REPLAY_UNREADABLE, current)
    chain.append(current)
    try:
      current_predecessor = resumed_from_of(current)
    except Exception as exc:
      raise LoadReplayRefused(LOAD_REPLAY_UNREADABLE, current) from exc
    current = current_predecessor
  records: list[PartyLoad] = []
  for run_id in reversed(chain):
    try:
      parsed = [
        (row.load_seq, row.party, LoadRecord.from_json(json.loads(row.record_json)))
        for row in store.loads(run_id)
      ]
    except Exception as exc:
      raise LoadReplayRefused(LOAD_REPLAY_UNREADABLE, run_id) from exc
    held = {load_seq for load_seq, _, _ in parsed}
    missing = tuple(seq for seq in range(1, max(held, default=0) + 1) if seq not in held)
    if missing:
      raise LoadReplayRefused(LOAD_REPLAY_INCOMPLETE, run_id, missing)
    unattributed = tuple(load_seq for load_seq, party, _ in parsed if party is None)
    if unattributed:
      raise LoadReplayRefused(LOAD_REPLAY_UNATTRIBUTED, run_id, unattributed)
    records.extend(
      PartyLoad(run_id, load_seq, party, record)
      for load_seq, party, record in parsed
      if party is not None
    )
  return records


__all__ = [
  "CALL_ACKNOWLEDGEMENT_SEND_SECONDS",
  "CALL_ACKNOWLEDGEMENT_WAIT_SECONDS",
  "CALL_INTENT_NOT_RECORDED",
  "CALL_ROW_PAYLOAD_KEY",
  "LOADS_NOT_RECORDED",
  "LOAD_REPLAY_INCOMPLETE",
  "LOAD_REPLAY_UNREADABLE",
  "LOAD_REPLAY_UNATTRIBUTED",
  "PartyLoad",
  "InputContinuationFacts",
  "AcknowledgeCall",
  "NO_CALL_REPORT",
  "CallReport",
  "CallRowReporter",
  "LoadReplayRefused",
  "handle_call_row_frame",
  "loads_for_replay",
]
