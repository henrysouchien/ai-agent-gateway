from __future__ import annotations

import asyncio
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import (
  Any,
  AsyncIterator,
  Callable,
  Deque,
  Dict,
  List,
  Mapping,
  Literal,
  Optional,
  Sequence,
  Set,
  Tuple,
)


# stream_error is advisory: the gateway substitutes it and keeps streaming.
# It is not a member, so it does not end a turn.
TERMINAL_EVENT_TYPES = frozenset({"stream_complete", "error"})
OnEvent = Callable[[Dict[str, Any], str], None]
PrepareEvent = Callable[[Dict[str, Any]], Dict[str, Any]]
OnEventErrorPolicy = Literal["ignore", "raise"]


@dataclass
class LogEntry:
  """Single event log entry with sequence number and timestamp."""

  seq: int
  timestamp: float
  event: Dict[str, Any]


def _copy_log_entry(entry: LogEntry) -> LogEntry:
  return LogEntry(
    seq=entry.seq,
    timestamp=entry.timestamp,
    event=deepcopy(entry.event),
  )


class EventLog:
  """Append-only event buffer for gateway streams.

  Runners write structured events here and the HTTP layer consumes them through
  `iter_from()`, whose cursor is an absolute sequence number. ``first_seq``
  defaults to 1; a continuation supplies its predecessor's ``next_seq``.
  The log closes automatically when a terminal event such as `stream_complete`
  or `error` is appended.
  """

  def __init__(
    self,
    *,
    on_event: OnEvent | None = None,
    session_id: str = "",
    defer_terminal_close: bool = False,
    on_event_error: OnEventErrorPolicy = "ignore",
    prepare_event: PrepareEvent | None = None,
    first_seq: int = 1,
  ) -> None:
    if on_event_error not in {"ignore", "raise"}:
      raise ValueError(
        "on_event_error must be either 'ignore' or 'raise'"
      )
    self._entries: List[LogEntry] = []
    self._closed = False
    self._has_terminal = False
    self._defer_terminal_close = bool(defer_terminal_close)
    self._first_seq = first_seq
    self._next_seq = first_seq
    self._version = 0
    self._updated = asyncio.Event()
    self._on_event = on_event
    self._on_event_error = on_event_error
    self._prepare_event = prepare_event
    self._session_id = session_id
    self._raw_tool_inputs: Dict[str, Dict[str, Any]] = {}

  @property
  def first_seq(self) -> int:
    return self._first_seq

  def append(self, event: Dict[str, Any]) -> Optional[LogEntry]:
    if self._closed:
      return None

    prepared_event = event
    if self._prepare_event is not None:
      try:
        prepared_event = self._prepare_event(event)
        if type(prepared_event) is not dict:
          raise TypeError(
            "prepare_event must return an exact event dictionary"
          )
      except BaseException:
        self._closed = True
        self._version += 1
        self._updated.set()
        raise

    owned_event = deepcopy(prepared_event)
    entry = LogEntry(
      seq=self._next_seq,
      timestamp=time.time(),
      event=owned_event,
    )
    self._next_seq += 1
    self._entries.append(entry)

    if self._on_event is not None:
      try:
        self._on_event(deepcopy(owned_event), self._session_id)
      except Exception:
        if self._on_event_error == "raise":
          self._closed = True
          self._version += 1
          self._updated.set()
          raise

    if entry.event.get("type") in TERMINAL_EVENT_TYPES:
      self._has_terminal = True
      if not self._defer_terminal_close:
        self._closed = True

    self._version += 1
    self._updated.set()
    return _copy_log_entry(entry)

  def close(self, error: Optional[str] = None) -> None:
    if self._closed:
      return

    if self._has_terminal:
      self.close_without_terminal()
      return

    reason = error or "stream closed"
    self.append({"type": "error", "error": reason})
    if self._defer_terminal_close:
      self.close_without_terminal()

  def close_without_terminal(self) -> None:
    """Close the buffer without manufacturing another terminal event."""
    self._closed = True
    self._version += 1
    self._updated.set()

  async def iter_from(self, after_seq: int = 0) -> AsyncIterator[LogEntry]:
    index = max(after_seq - self._first_seq + 1, 0)

    while True:
      while index < len(self._entries):
        entry = self._entries[index]
        index += 1
        yield _copy_log_entry(entry)
        if entry.event.get("type") in TERMINAL_EVENT_TYPES and not self._defer_terminal_close:
          return

      if self._closed:
        return

      version = self._version
      self._updated.clear()
      if self._version != version:
        continue
      await self._updated.wait()

  @property
  def session_id(self) -> str:
    return self._session_id

  @property
  def entries(self) -> List[LogEntry]:
    return [_copy_log_entry(entry) for entry in self._entries]

  def record_raw_tool_input(
    self,
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: Mapping[str, Any],
  ) -> None:
    if not tool_call_id:
      return
    self._raw_tool_inputs[str(tool_call_id)] = {
      "tool_name": str(tool_name),
      "tool_input": deepcopy(dict(tool_input)),
    }

  @property
  def raw_tool_inputs(self) -> Dict[str, Dict[str, Any]]:
    return deepcopy(self._raw_tool_inputs)

  @property
  def closed(self) -> bool:
    return self._closed

  @property
  def has_terminal(self) -> bool:
    return self._has_terminal

  @property
  def defer_terminal_close(self) -> bool:
    return self._defer_terminal_close

  @property
  def next_seq(self) -> int:
    return self._next_seq

  def completion_read(self) -> dict[str, Any]:
    """Copy journal facts without treating a closed buffer as a receipt."""
    terminal = next(
      (
        {"seq": entry.seq, "event": deepcopy(entry.event)}
        for entry in reversed(self._entries)
        if entry.event.get("type") in TERMINAL_EVENT_TYPES
      ),
      None,
    )
    return {
      "closed": self._closed,
      "cursor": self._next_seq - 1,
      "next_seq": self._next_seq,
      "terminal": terminal,
      "revision": self._version,
    }


def log_has_terminal(log: Any) -> bool:
  has_terminal = getattr(log, "has_terminal", None)
  if has_terminal is not None:
    return bool(has_terminal)
  return bool(log.closed)


@dataclass(frozen=True)
class _BusEvent:
  event: Dict[str, Any]
  timestamp: float
  seq: int | None
  control_run_id: str | None
  terminal: bool = False


def _copy_bus_event(entry: _BusEvent) -> _BusEvent:
  return _BusEvent(
    event=deepcopy(entry.event),
    timestamp=entry.timestamp,
    seq=entry.seq,
    control_run_id=entry.control_run_id,
    terminal=entry.terminal,
  )


@dataclass(frozen=True)
class TurnRef:
  """Identity linking session life, turn slot, and event run."""

  session_id: str
  incarnation: int
  turn_no: int


class RunPhase(str, Enum):
  """Recorded lifecycle phase of one event run on UserEventBus."""

  OPEN = "OPEN"
  IDLE = "IDLE"
  FINAL = "FINAL"


class CursorAheadOfRunError(ValueError):
  """Raised when a projected subscription asks for after_seq past the run's last issued seq."""

  def __init__(self, control_run_id: str, after_seq: int, last_seq: int) -> None:
    self.control_run_id = control_run_id
    self.after_seq = after_seq
    self.last_seq = last_seq
    super().__init__(
      f"cursor_ahead_of_run: after_seq={after_seq} exceeds last_seq={last_seq} for {control_run_id}"
    )


@dataclass
class RunRecord:
  """Single recorded state for one `(user_id, control_run_id)` run on UserEventBus."""

  phase: RunPhase
  ref: TurnRef | None
  incarnation: int | None
  next_seq: int
  buffer: Deque[_BusEvent]
  buffer_evicted: bool = False
  version: int = 0
  eviction_handle: asyncio.TimerHandle | None = None


RunEvent = Literal["open_turn", "close_turn", "finalize", "publish", "evict"]


def _ref_order(ref: TurnRef) -> tuple[int, int]:
  return (ref.incarnation, ref.turn_no)


def step_event_run(
  phase: RunPhase | None,
  current_ref: TurnRef | None,
  current_incarnation: int | None,
  event: RunEvent,
  *,
  ref: TurnRef | None = None,
  incarnation: int | None = None,
  scope: TurnRef | int | None = None,
  version_matches: bool = True,
  has_reader: bool = False,
) -> tuple[RunPhase | None, TurnRef | None, int | None, str]:
  """Pure transition table for a run's lifecycle (absent -> OPEN <-> IDLE -> FINAL -> absent)."""

  if phase is None:
    if event == "open_turn":
      if ref is None:
        return None, None, None, "refused"
      return RunPhase.OPEN, ref, ref.incarnation, "opened"
    if event == "close_turn":
      return None, None, None, "lost"
    if event == "finalize":
      return None, None, None, "absent"
    if event == "publish":
      if scope is None:
        return RunPhase.OPEN, None, None, "append"
      return None, None, None, "stale"
    return None, None, None, "lost"

  if phase is RunPhase.OPEN:
    if event == "open_turn":
      if ref is not None and (current_ref is None or _ref_order(ref) > _ref_order(current_ref)):
        return RunPhase.OPEN, ref, ref.incarnation, "opened"
      return phase, current_ref, current_incarnation, "stale"
    if event == "close_turn":
      if ref is not None and current_ref is not None and ref == current_ref:
        return RunPhase.IDLE, current_ref, current_incarnation, "closed"
      return phase, current_ref, current_incarnation, "lost"
    if event == "finalize":
      if incarnation is None or current_incarnation is None or incarnation >= current_incarnation:
        next_inc = incarnation if incarnation is not None else current_incarnation
        return RunPhase.FINAL, current_ref, next_inc, "finalized"
      return phase, current_ref, current_incarnation, "lost"
    if event == "publish":
      if scope is None:
        return phase, current_ref, current_incarnation, "append"
      if isinstance(scope, TurnRef):
        if current_ref is not None and scope == current_ref:
          return phase, current_ref, current_incarnation, "append"
        return phase, current_ref, current_incarnation, "stale"
      # scope is int (incarnation)
      if current_incarnation is not None and scope == current_incarnation:
        return phase, current_ref, current_incarnation, "append"
      return phase, current_ref, current_incarnation, "stale"
    if event == "evict":
      return phase, current_ref, current_incarnation, "lost"
    return phase, current_ref, current_incarnation, "refused"

  if phase is RunPhase.IDLE:
    if event == "open_turn":
      if ref is not None and (current_ref is None or _ref_order(ref) > _ref_order(current_ref)):
        return RunPhase.OPEN, ref, ref.incarnation, "opened"
      return phase, current_ref, current_incarnation, "stale"
    if event == "close_turn":
      return phase, current_ref, current_incarnation, "lost"
    if event == "finalize":
      if incarnation is None or current_incarnation is None or incarnation >= current_incarnation:
        next_inc = incarnation if incarnation is not None else current_incarnation
        return RunPhase.FINAL, current_ref, next_inc, "finalized"
      return phase, current_ref, current_incarnation, "lost"
    if event == "publish":
      if scope is None:
        return phase, current_ref, current_incarnation, "append"
      if isinstance(scope, TurnRef):
        return phase, current_ref, current_incarnation, "stale"
      if current_incarnation is not None and scope == current_incarnation:
        return phase, current_ref, current_incarnation, "append"
      return phase, current_ref, current_incarnation, "stale"
    if event == "evict":
      if version_matches and not has_reader:
        return RunPhase.IDLE, current_ref, current_incarnation, "buffer_dropped"
      return phase, current_ref, current_incarnation, "lost"
    return phase, current_ref, current_incarnation, "refused"

  # RunPhase.FINAL
  if event == "open_turn":
    if ref is not None and (current_incarnation is None or ref.incarnation > current_incarnation):
      return RunPhase.OPEN, ref, ref.incarnation, "opened"
    return phase, current_ref, current_incarnation, "refused:final"
  if event == "close_turn":
    return phase, current_ref, current_incarnation, "lost"
  if event == "finalize":
    return phase, current_ref, current_incarnation, "lost"
  if event == "publish":
    if scope is None:
      return phase, current_ref, current_incarnation, "append"
    return phase, current_ref, current_incarnation, "refused:final"
  if event == "evict":
    if version_matches and not has_reader:
      return None, None, None, "evicted"
    return phase, current_ref, current_incarnation, "lost"
  return phase, current_ref, current_incarnation, "refused"


@dataclass(eq=False)
class _Subscriber:
  user_id: str
  control_run_id: str | None
  max_queue_size: int
  queue: Deque[_BusEvent]
  updated: asyncio.Event
  after_seq_floor: int = 0
  stop_at_terminal: bool = False
  dropped_count: int = 0
  oldest_dropped_ts: float | None = None
  dropped_through_seq: int | None = None
  closed: bool = False
  #: Set while the queue is below the backpressure mark; a producer that found
  #: it above waits on this until the consumer drains it (bounded).
  drained: asyncio.Event = field(default_factory=asyncio.Event)
  #: The current backlog episode already spent its bounded wait: producers
  #: stop waiting on this subscriber until it drains below the mark or shows it
  #: is reading again (`reads_since_spent`), so a stalled watcher costs a run
  #: one deadline, not one per event.
  backpressure_spent: bool = False
  #: Reads since the episode was spent; half a bound of them re-arms
  #: backpressure for a watcher that resumed at its normal rate.
  reads_since_spent: int = 0
  #: High-water bound: a global subscriber's allotment never shrinks while it
  #: lives, so runs ending cannot evict events already queued for it.
  bound_high: int = 0

  def matches(self, user_id: str, control_run_id: str) -> bool:
    if self.user_id != user_id:
      return False
    if self.control_run_id is None:
      return True
    return self.control_run_id == control_run_id


class _SubscriberClosed(Exception):
  pass


class _SubscriberTerminated(Exception):
  pass


class EventSubscription(AsyncIterator[_BusEvent]):
  """Explicit event subscription whose close works before first iteration."""

  def __init__(
    self,
    *,
    bus: "UserEventBus",
    subscriber: _Subscriber,
    replay_events: Sequence[_BusEvent],
    truncation_event: _BusEvent | None = None,
    registered: bool,
    stop_at_terminal: bool = False,
  ) -> None:
    self._bus = bus
    self._subscriber = subscriber
    self._replay_events: Deque[_BusEvent] = deque(
      _copy_bus_event(entry) for entry in replay_events
    )
    self._truncation_event = (
      _copy_bus_event(truncation_event)
      if truncation_event is not None
      else None
    )
    self._registered = registered
    self._closed = not registered
    self._stop_at_terminal = stop_at_terminal
    self._terminal_delivered = False

  def __aiter__(self) -> "EventSubscription":
    return self

  async def __anext__(self) -> _BusEvent:
    if self._closed:
      raise StopAsyncIteration
    if self._truncation_event is not None:
      entry = self._truncation_event
      self._truncation_event = None
      return _copy_bus_event(entry)
    if self._replay_events:
      entry = self._replay_events.popleft()
      if self._stop_at_terminal and entry.terminal:
        self._terminal_delivered = True
      return _copy_bus_event(entry)
    if self._stop_at_terminal and self._terminal_delivered:
      await self.aclose()
      raise StopAsyncIteration
    try:
      entry = await self._bus._next_entry(self._subscriber)
    except _SubscriberTerminated:
      await asyncio.shield(self.aclose())
      raise StopAsyncIteration from None
    except _SubscriberClosed:
      self._closed = True
      self._registered = False
      raise StopAsyncIteration from None
    except asyncio.CancelledError:
      await asyncio.shield(self.aclose())
      raise
    if self._stop_at_terminal and entry.terminal:
      self._terminal_delivered = True
    return entry

  async def aclose(self) -> None:
    if self._closed:
      return
    self._closed = True
    if not self._registered:
      return
    self._registered = False
    await asyncio.shield(self._bus._unsubscribe(self._subscriber))


class UserEventBus:
  """Per-user in-process event bus with bounded per-run replay."""

  def __init__(
    self,
    *,
    subscriber_queue_max: int = 1000,
    backpressure_wait_seconds: float = 2.0,
    replay_buffer_max: int = 5000,
  ):
    if subscriber_queue_max < 1:
      raise ValueError("subscriber_queue_max must be positive")
    if replay_buffer_max < 1:
      raise ValueError("replay_buffer_max must be positive")

    self._subscriber_queue_max = subscriber_queue_max
    self._backpressure_wait_seconds = backpressure_wait_seconds
    self._replay_buffer_max = replay_buffer_max
    self._cleanup_delay_seconds = 60.0
    self._subscribers: Dict[str, Set[_Subscriber]] = {}
    self._runs: Dict[Tuple[str, str], RunRecord] = {}
    self._shutdown = False

  def open_turn(self, user_id: str, control_run_id: str, ref: TurnRef) -> str:
    """Synchronously open a chat turn on this run (absent/IDLE/OPEN -> OPEN)."""

    if self._shutdown:
      return "shutdown"
    key = (str(user_id), str(control_run_id))
    record = self._runs.get(key)
    next_phase, next_ref, next_inc, outcome = step_event_run(
      record.phase if record is not None else None,
      record.ref if record is not None else None,
      record.incarnation if record is not None else None,
      "open_turn",
      ref=ref,
    )
    if outcome != "opened" or next_phase is None:
      return outcome
    if record is None:
      self._runs[key] = RunRecord(
        phase=next_phase,
        ref=next_ref,
        incarnation=next_inc,
        next_seq=1,
        buffer=deque(maxlen=self._replay_buffer_max),
      )
    else:
      self._cancel_eviction(record)
      record.phase = next_phase
      record.ref = next_ref
      record.incarnation = next_inc
      record.version += 1
    return outcome

  def close_turn(self, user_id: str, control_run_id: str, ref: TurnRef) -> str:
    """Synchronously close the active chat turn (OPEN -> IDLE) and schedule buffer eviction."""

    if self._shutdown:
      return "shutdown"
    key = (str(user_id), str(control_run_id))
    record = self._runs.get(key)
    if record is None:
      return "lost"
    next_phase, next_ref, next_inc, outcome = step_event_run(
      record.phase,
      record.ref,
      record.incarnation,
      "close_turn",
      ref=ref,
    )
    if outcome != "closed" or next_phase is None:
      return outcome
    record.phase = next_phase
    record.ref = next_ref
    record.incarnation = next_inc
    record.version += 1
    self._schedule_eviction(key, record)
    return outcome

  def finalize(
    self,
    user_id: str,
    control_run_id: str,
    *,
    incarnation: int | None = None,
  ) -> str:
    """Synchronously transition a run to FINAL, wake stop_at_terminal followers, and schedule eviction."""

    if self._shutdown:
      return "shutdown"
    normalized_user_id = str(user_id)
    normalized_run_id = str(control_run_id)
    key = (normalized_user_id, normalized_run_id)
    record = self._runs.get(key)
    if record is None:
      return "absent"
    next_phase, next_ref, next_inc, outcome = step_event_run(
      record.phase,
      record.ref,
      record.incarnation,
      "finalize",
      incarnation=incarnation,
    )
    if outcome != "finalized" or next_phase is None:
      return outcome
    record.phase = next_phase
    record.ref = next_ref
    record.incarnation = next_inc
    record.version += 1
    self._schedule_eviction(key, record)
    for subscriber in list(self._subscribers.get(normalized_user_id, ())):
      if subscriber.matches(normalized_user_id, normalized_run_id):
        subscriber.updated.set()
    return outcome

  def run_phase(self, user_id: str, control_run_id: str) -> RunPhase | None:
    record = self._runs.get((str(user_id), str(control_run_id)))
    return record.phase if record is not None else None

  async def publish(
    self,
    user_id: str,
    control_run_id: str,
    event: dict,
  ) -> None:
    """Publish an unscoped event tagged with user_id + control_run_id."""

    await self._publish(
      user_id,
      control_run_id,
      event,
      scope=None,
    )

  async def publish_scoped(
    self,
    user_id: str,
    control_run_id: str,
    event: dict,
    *,
    scope: TurnRef | int,
  ) -> str:
    """Publish a chat event scoped to a TurnRef or session incarnation."""

    return await self._publish(
      user_id,
      control_run_id,
      event,
      scope=scope,
    )

  async def publish_terminal_if_absent(
    self,
    user_id: str,
    control_run_id: str,
    event: dict,
  ) -> bool:
    """Publish and terminalize one unscoped run atomically, or report it already FINAL."""

    if self._shutdown:
      raise RuntimeError("required event bus is closed")
    normalized_user_id = str(user_id)
    normalized_run_id = str(control_run_id)
    key = (normalized_user_id, normalized_run_id)
    event_copy = deepcopy(dict(event))

    record = self._runs.get(key)
    if record is not None and record.phase is RunPhase.FINAL:
      return False
    if record is None:
      record = RunRecord(
        phase=RunPhase.OPEN,
        ref=None,
        incarnation=None,
        next_seq=1,
        buffer=deque(maxlen=self._replay_buffer_max),
      )
      self._runs[key] = record
    seq = record.next_seq
    record.next_seq = seq + 1
    entry = _BusEvent(
      event=event_copy,
      timestamp=time.time(),
      seq=seq,
      control_run_id=normalized_run_id,
      terminal=True,
    )
    record.buffer.append(entry)
    record.phase = RunPhase.FINAL
    record.version += 1
    self._schedule_eviction(key, record)

    for subscriber in list(self._subscribers.get(normalized_user_id, ())):
      if subscriber.matches(normalized_user_id, normalized_run_id):
        self._enqueue_for_subscriber(subscriber, entry)
    return True

  async def _publish(
    self,
    user_id: str,
    control_run_id: str,
    event: dict,
    *,
    scope: TurnRef | int | None = None,
  ) -> str:
    if self._shutdown:
      return "shutdown"
    normalized_user_id = str(user_id)
    normalized_run_id = str(control_run_id)
    key = (normalized_user_id, normalized_run_id)

    record = self._runs.get(key)
    next_phase, next_ref, next_inc, outcome = step_event_run(
      record.phase if record is not None else None,
      record.ref if record is not None else None,
      record.incarnation if record is not None else None,
      "publish",
      scope=scope,
    )
    if outcome != "append" or next_phase is None:
      return outcome
    if record is None:
      record = RunRecord(
        phase=next_phase,
        ref=next_ref,
        incarnation=next_inc,
        next_seq=1,
        buffer=deque(maxlen=self._replay_buffer_max),
      )
      self._runs[key] = record
    else:
      if scope is None and record.phase is RunPhase.OPEN:
        self._cancel_eviction(record)
      record.phase = next_phase
      record.ref = next_ref
      record.incarnation = next_inc
    seq = record.next_seq
    record.next_seq = seq + 1
    entry = _BusEvent(
      event=deepcopy(dict(event)),
      timestamp=time.time(),
      seq=seq,
      control_run_id=normalized_run_id,
    )
    record.buffer.append(entry)

    backlogged: list[_Subscriber] = []
    for subscriber in list(self._subscribers.get(normalized_user_id, ())):
      if not subscriber.matches(normalized_user_id, normalized_run_id):
        continue
      self._enqueue_for_subscriber(subscriber, entry)
      if (
        not subscriber.backpressure_spent
        and len(subscriber.queue) * 2 >= self._subscriber_queue_bound(subscriber)
      ):
        subscriber.drained.clear()
        backlogged.append(subscriber)
    for subscriber in backlogged:
      try:
        await asyncio.wait_for(subscriber.drained.wait(), self._backpressure_wait_seconds)
      except asyncio.TimeoutError:
        subscriber.backpressure_spent = True
        subscriber.reads_since_spent = 0
    return "append"

  async def seed_replay_buffer(
    self,
    user_id: str,
    control_run_id: str,
    events: list[dict],
    *,
    terminated: bool = False,
  ) -> int:
    """Backfill one unscoped run's replay buffer from a durable event source."""

    if self._shutdown:
      return 0
    normalized_user_id = str(user_id)
    normalized_run_id = str(control_run_id)
    key = (normalized_user_id, normalized_run_id)

    existing = self._runs.get(key)
    if existing is not None:
      if terminated:
        if existing.buffer:
          last = existing.buffer.pop()
          existing.buffer.append(
            _BusEvent(
              event=last.event,
              timestamp=last.timestamp,
              seq=last.seq,
              control_run_id=last.control_run_id,
              terminal=True,
            )
          )
        existing.phase = RunPhase.FINAL
        existing.version += 1
        self._schedule_eviction(key, existing)
        for subscriber in list(self._subscribers.get(normalized_user_id, ())):
          if subscriber.matches(normalized_user_id, normalized_run_id):
            subscriber.updated.set()
      return 0

    seed_events = [event for event in events if isinstance(event, dict)]
    replay_buffer: Deque[_BusEvent] = deque(maxlen=self._replay_buffer_max)
    total_events = len(seed_events)
    tail = [
      deepcopy(event) for event in seed_events[-self._replay_buffer_max :]
    ]
    first_seq = total_events - len(tail) + 1
    now = time.time()
    for index, event in enumerate(tail, start=first_seq):
      replay_buffer.append(
        _BusEvent(
          event=event,
          timestamp=now,
          seq=index,
          control_run_id=normalized_run_id,
          terminal=terminated and index == total_events,
        )
      )

    record = RunRecord(
      phase=RunPhase.FINAL if terminated else RunPhase.OPEN,
      ref=None,
      incarnation=None,
      next_seq=total_events + 1,
      buffer=replay_buffer,
    )
    self._runs[key] = record
    if terminated:
      self._schedule_eviction(key, record)
    return len(replay_buffer)

  def holds_replay_buffer(self, user_id: str, control_run_id: str) -> bool:
    """Whether this run is already held by the bus, so a seed would add no events."""

    key = (str(user_id), str(control_run_id))
    return key in self._runs

  def subscribe(
    self,
    user_id: str,
    *,
    control_run_id: str | None = None,
  ) -> AsyncIterator[dict]:
    """Subscribe to this user's events, optionally scoped to one run."""

    async def _iterator() -> AsyncIterator[dict]:
      subscriber = _Subscriber(
        user_id=str(user_id),
        control_run_id=str(control_run_id) if control_run_id is not None else None,
        max_queue_size=self._subscriber_queue_max,
        queue=deque(),
        updated=asyncio.Event(),
      )
      replay_events: List[_BusEvent] = []
      if self._shutdown:
        return
      self._register_subscriber(subscriber)
      if subscriber.control_run_id is None:
        self._cancel_user_evictions(subscriber.user_id)
      else:
        record = self._runs.get((subscriber.user_id, subscriber.control_run_id))
        if record is not None:
          self._cancel_eviction(record)
          replay_events = [_copy_bus_event(entry) for entry in record.buffer]

      try:
        for entry in replay_events:
          yield dict(entry.event)

        while True:
          try:
            event = await self._next_event(subscriber)
          except _SubscriberClosed:
            return
          yield event
      finally:
        await asyncio.shield(self._unsubscribe(subscriber))

    return _iterator()

  async def subscribe_entries(
    self,
    user_id: str,
    *,
    control_run_id: str | None = None,
    after_seq: int = 0,
  ) -> EventSubscription:
    """Atomically register and return an explicitly closeable subscription."""

    normalized_user_id = str(user_id)
    normalized_run_id = str(control_run_id) if control_run_id is not None else None
    normalized_after_seq = max(int(after_seq), 0)

    if not self._shutdown and normalized_run_id is not None and normalized_after_seq > 0:
      record = self._runs.get((normalized_user_id, normalized_run_id))
      last_seq = (record.next_seq - 1) if record is not None else 0
      if normalized_after_seq > last_seq:
        raise CursorAheadOfRunError(normalized_run_id, normalized_after_seq, last_seq)

    subscriber = _Subscriber(
      user_id=normalized_user_id,
      control_run_id=normalized_run_id,
      max_queue_size=self._subscriber_queue_max,
      queue=deque(),
      updated=asyncio.Event(),
      stop_at_terminal=normalized_run_id is not None,
    )
    if subscriber.control_run_id is not None:
      subscriber.after_seq_floor = normalized_after_seq
    replay_events: List[_BusEvent] = []
    truncation_event: _BusEvent | None = None
    registered = False
    if not self._shutdown:
      self._register_subscriber(subscriber)
      registered = True
      if subscriber.control_run_id is None:
        self._cancel_user_evictions(subscriber.user_id)
      else:
        key = (subscriber.user_id, subscriber.control_run_id)
        record = self._runs.get(key)
        if record is not None:
          self._cancel_eviction(record)
          replay_buffer = [_copy_bus_event(entry) for entry in record.buffer]
          if replay_buffer:
            head_seq = replay_buffer[0].seq
            if head_seq is not None and normalized_after_seq < head_seq - 1:
              truncation_event = _BusEvent(
                event={
                  "type": "replay_truncated",
                  "run_id": subscriber.control_run_id,
                  "control_run_id": subscriber.control_run_id,
                  "dropped_before_seq": head_seq,
                },
                timestamp=time.time(),
                seq=None,
                control_run_id=subscriber.control_run_id,
              )
            replay_events = [
              entry
              for entry in replay_buffer
              if entry.seq is not None and entry.seq > normalized_after_seq
            ]
          elif record.buffer_evicted and normalized_after_seq < record.next_seq - 1:
            truncation_event = _BusEvent(
              event={
                "type": "replay_truncated",
                "run_id": subscriber.control_run_id,
                "control_run_id": subscriber.control_run_id,
                "dropped_before_seq": record.next_seq,
              },
              timestamp=time.time(),
              seq=None,
              control_run_id=subscriber.control_run_id,
            )
    return EventSubscription(
      bus=self,
      subscriber=subscriber,
      replay_events=replay_events,
      truncation_event=truncation_event,
      registered=registered,
      stop_at_terminal=subscriber.stop_at_terminal,
    )

  async def shutdown(self) -> None:
    """Close subscribers and cancel deferred eviction handles."""

    if self._shutdown:
      return
    self._shutdown = True
    for record in list(self._runs.values()):
      self._cancel_eviction(record)
    for subscribers in self._subscribers.values():
      for subscriber in subscribers:
        subscriber.closed = True
        subscriber.drained.set()
        subscriber.updated.set()
    self._subscribers.clear()
    self._runs.clear()

  def _register_subscriber(self, subscriber: _Subscriber) -> None:
    subscribers = self._subscribers.setdefault(subscriber.user_id, set())
    subscribers.add(subscriber)

  def _unregister_subscriber(self, subscriber: _Subscriber) -> None:
    subscriber.closed = True
    subscriber.updated.set()
    subscriber.drained.set()  # a producer waiting on this subscriber is released
    subscribers = self._subscribers.get(subscriber.user_id)
    if subscribers is None:
      return
    subscribers.discard(subscriber)
    if not subscribers:
      self._subscribers.pop(subscriber.user_id, None)

  async def _unsubscribe(self, subscriber: _Subscriber) -> None:
    self._unregister_subscriber(subscriber)
    if self._shutdown:
      return

    for key, record in list(self._runs.items()):
      if key[0] != subscriber.user_id:
        continue
      if subscriber.control_run_id is not None and key[1] != subscriber.control_run_id:
        continue
      if record.phase in (RunPhase.IDLE, RunPhase.FINAL):
        self._schedule_eviction(key, record)

  async def _next_event(self, subscriber: _Subscriber) -> dict:
    while True:
      if subscriber.dropped_count:
        sentinel = {
          "type": "events_dropped",
          "count": subscriber.dropped_count,
          "oldest_ts": subscriber.oldest_dropped_ts,
        }
        subscriber.dropped_count = 0
        subscriber.oldest_dropped_ts = None
        subscriber.dropped_through_seq = None
        self._note_drained(subscriber)
        return sentinel
      if subscriber.queue:
        popped = subscriber.queue.popleft()
        self._note_drained(subscriber)
        return deepcopy(popped.event)
      if subscriber.closed or self._shutdown:
        raise _SubscriberClosed()
      subscriber.updated.clear()
      await subscriber.updated.wait()

  def _note_drained(self, subscriber: _Subscriber) -> None:
    bound = self._subscriber_queue_bound(subscriber)
    if subscriber.backpressure_spent:
      subscriber.reads_since_spent += 1
      if subscriber.reads_since_spent * 2 >= bound:
        subscriber.backpressure_spent = False
        subscriber.reads_since_spent = 0
    if len(subscriber.queue) * 2 < bound:
      subscriber.backpressure_spent = False
      subscriber.reads_since_spent = 0
      subscriber.drained.set()

  async def _next_entry(self, subscriber: _Subscriber) -> _BusEvent:
    while True:
      if subscriber.dropped_count:
        event = {
          "type": "events_dropped",
          "count": subscriber.dropped_count,
          "oldest_ts": subscriber.oldest_dropped_ts,
          "dropped_through_seq": subscriber.dropped_through_seq,
        }
        if subscriber.control_run_id is not None:
          event["run_id"] = subscriber.control_run_id
          event["control_run_id"] = subscriber.control_run_id
        subscriber.dropped_count = 0
        subscriber.oldest_dropped_ts = None
        subscriber.dropped_through_seq = None
        self._note_drained(subscriber)
        return _BusEvent(
          event=event,
          timestamp=time.time(),
          seq=None,
          control_run_id=subscriber.control_run_id,
        )
      if subscriber.queue:
        popped = subscriber.queue.popleft()
        self._note_drained(subscriber)
        return _copy_bus_event(popped)
      if subscriber.closed or self._shutdown:
        raise _SubscriberClosed()
      if subscriber.stop_at_terminal and subscriber.control_run_id is not None:
        record = self._runs.get((subscriber.user_id, subscriber.control_run_id))
        if record is not None and record.phase is RunPhase.FINAL:
          raise _SubscriberTerminated()
      subscriber.updated.clear()
      await subscriber.updated.wait()

  def _subscriber_queue_bound(self, subscriber: _Subscriber) -> int:
    """A subscriber's queue holds `subscriber_queue_max` events per OPEN run it spans."""

    if subscriber.control_run_id is not None:
      return subscriber.max_queue_size
    live_runs = sum(
      1
      for key, record in self._runs.items()
      if key[0] == subscriber.user_id and record.phase is RunPhase.OPEN
    )
    subscriber.bound_high = max(
      subscriber.bound_high,
      subscriber.max_queue_size * max(1, live_runs),
    )
    return subscriber.bound_high

  def _enqueue_for_subscriber(self, subscriber: _Subscriber, entry: _BusEvent) -> None:
    if (
      entry.seq is not None
      and entry.seq <= subscriber.after_seq_floor
    ):
      if subscriber.stop_at_terminal and entry.terminal:
        subscriber.updated.set()
      return
    if len(subscriber.queue) >= self._subscriber_queue_bound(subscriber):
      dropped = subscriber.queue.popleft()
      subscriber.dropped_count += 1
      if subscriber.oldest_dropped_ts is None:
        subscriber.oldest_dropped_ts = dropped.timestamp
      if dropped.seq is not None:
        subscriber.dropped_through_seq = dropped.seq
    subscriber.queue.append(_copy_bus_event(entry))
    subscriber.updated.set()

  def _schedule_eviction(self, key: Tuple[str, str], record: RunRecord) -> None:
    if self._has_matching_subscriber(key):
      return
    self._cancel_eviction(record)
    try:
      loop = asyncio.get_running_loop()
    except RuntimeError:
      return
    version = record.version
    record.eviction_handle = loop.call_later(
      self._cleanup_delay_seconds,
      self._evict_run,
      key,
      version,
    )

  def _evict_run(self, key: Tuple[str, str], version: int) -> None:
    record = self._runs.get(key)
    if record is None:
      return
    record.eviction_handle = None
    next_phase, _next_ref, _next_inc, outcome = step_event_run(
      record.phase,
      record.ref,
      record.incarnation,
      "evict",
      version_matches=(record.version == version),
      has_reader=self._has_matching_subscriber(key),
    )
    if outcome == "buffer_dropped":
      record.buffer.clear()
      record.buffer_evicted = True
    elif outcome == "evicted" and next_phase is None:
      self._runs.pop(key, None)

  def _has_matching_subscriber(self, key: Tuple[str, str]) -> bool:
    user_id, control_run_id = key
    return any(
      subscriber.matches(user_id, control_run_id)
      for subscriber in self._subscribers.get(user_id, ())
    )

  def _cancel_user_evictions(self, user_id: str) -> None:
    for key, record in list(self._runs.items()):
      if key[0] == user_id:
        self._cancel_eviction(record)

  @staticmethod
  def _cancel_eviction(record: RunRecord) -> None:
    handle = record.eviction_handle
    if handle is not None:
      handle.cancel()
      record.eviction_handle = None
