"""A run owner's call rows: the child's reporter and the owner's handler of its frames.

The reporter and the lane's handler run here over a real run store; the owner's
side is in-process (frames go to the handler in arrival order, its answers back
to the reporter). The acknowledgement's own frame is tested with the approval
channel, and the real child with ``tests/gateway_integration``.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agent.shared import server_policies
from hank_model_transport.policy_imports import configure_server_policy

from agent_gateway.autonomous_approval_channel import (
  AutonomousApprovalChannelAuthority,
  AutonomousApprovalDecision,
  AutonomousCallAcknowledgement,
  create_autonomous_approval_channel,
)
from agent_gateway.autonomous_run_store import AutonomousRunStore
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_state import AutonomousTask
from agent_gateway.call_row_lane import (
  CALL_INTENT_NOT_RECORDED,
  NO_CALL_REPORT,
  LOAD_REPLAY_INCOMPLETE,
  LOAD_REPLAY_UNREADABLE,
  CallReport,
  CallRowReporter,
  LoadReplayRefused,
  handle_call_row_frame,
  loads_for_replay,
)
from agent_gateway.mcp_activation import LoadRecord
from agent_gateway import runner_tool_execution
from agent_gateway.runner_sub_agents import _bind_child_call_row_reporter
from agent_gateway.sub_agent import ApprovedCallRef
from agent_gateway.tool_dispatcher import AdmittedApprovedBinding
from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark
from agent_gateway.tool_dispatcher_helpers import ToolResult
from agent_gateway.tool_policy_registry import PreparedToolCall

from .test_autonomous_completion_evidence import _log_dir, _record
from .test_runner_tool_execution import (  # noqa: F401  (declared_read_effects and its owner_session_host_policy are fixtures)
  _RecordedDispatcher,
  _complete_event,
  _dispatch_runner,
  _run,
  declared_read_effects,
  owner_session_host_policy,
)

_RUN = "run-1"
_AUTHORITY = AutonomousApprovalChannelAuthority(
  launch_nonce="a" * 32, task_id="bg_1", control_run_id=_RUN, session_id="bg_1", channel_id="b" * 64,
)
_WRITE = "memory_write"  # the risk owner classes it an idempotent write: a call that can have an effect
_READ = "file_read"


@pytest.fixture(autouse=True)
def _product_risk_classes() -> None:
  configure_server_policy(server_policies)


def _store(tmp_path: Path) -> AutonomousRunStore:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  assert store.insert({"task_id": "bg_1", "control_run_id": _RUN, "state": "running"})
  return store


class _Owner:
  """The run owner as the child sees it: frames reach the lane's handler in arrival order, and its
  acknowledgement goes back to the reporter, once ``hold`` (when given) is set."""

  def __init__(self, store: AutonomousRunStore, *, control_run_id: str = _RUN, hold: asyncio.Event | None = None) -> None:
    self.store = store
    self.control_run_id = control_run_id
    self.hold = hold
    self.frames: list[dict[str, Any]] = []
    self.tasks: list[asyncio.Task[None]] = []
    self.acknowledged: list[tuple[int, str | None]] = []
    self.reporter: CallRowReporter | None = None

  def send_frame(self, frame: dict[str, Any]) -> None:
    self.frames.append(frame)
    self.tasks.append(asyncio.get_running_loop().create_task(handle_call_row_frame(
      frame, store=self.store, control_run_id=self.control_run_id, acknowledge=self._acknowledge,
     continuation=None)))

  async def _acknowledge(self, call_seq: int, refusal: str | None) -> None:
    if self.hold is not None:
      await self.hold.wait()
    self.acknowledged.append((call_seq, refusal))
    assert self.reporter is not None
    self.reporter.deliver_acknowledgement(AutonomousCallAcknowledgement(
      authority=_AUTHORITY, call_seq=call_seq, recorded=refusal is None, refusal=refusal,
    ))

  def reporter_for_child(self, **kwargs: Any) -> CallRowReporter:
    self.reporter = CallRowReporter(**{"has_approval_channel": True, "send_frame": self.send_frame, **kwargs})
    return self.reporter

  async def settled(self) -> None:
    await asyncio.gather(*self.tasks)


def _kinds(owner: _Owner) -> list[str]:
  return [frame["kind"] for frame in owner.frames]


# --- the reporter and the owner's handler ------------------------------------------


def test_a_read_only_call_is_never_held_and_is_recorded_with_the_owners_own_risk_class(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    owner = _Owner(store)
    reporter = owner.reporter_for_child()

    report = await reporter.report_intent(tool_call_id="call-1", tool_name=_READ)

    assert report == CallReport(1, None)
    assert owner.frames[0]["wait"] is False
    await asyncio.sleep(0)
    assert [(call.call_seq, call.tool_risk) for call in store.unresolved_calls(_RUN)] == [(1, "read_only")]
    assert owner.acknowledged == []
    await owner.settled()

  asyncio.run(case())


def test_a_call_that_can_have_an_effect_is_dispatched_only_after_its_row_is_acknowledged(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    hold = asyncio.Event()
    owner = _Owner(store, hold=hold)
    reporter = owner.reporter_for_child()

    waiting = asyncio.create_task(reporter.report_intent(tool_call_id="call-1", tool_name=_WRITE))
    while not store.unresolved_calls(_RUN):
      await asyncio.sleep(0)
    # The row exists before the call may run, and the call still waits for the owner's answer.
    assert not waiting.done()
    assert owner.frames[0]["wait"] is True

    hold.set()
    report = await asyncio.wait_for(waiting, timeout=5)

    assert report == CallReport(1, None)
    assert owner.acknowledged == [(1, None)]
    assert [(call.call_seq, call.tool_risk) for call in store.unresolved_calls(_RUN)] == [(1, "idempotent_write")]
    await owner.settled()

  asyncio.run(case())


def test_an_intent_the_owner_could_not_record_is_refused_and_its_row_outcome_is_not_dispatched(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    owner = _Owner(store, control_run_id="run-without-a-live-row")
    reporter = owner.reporter_for_child()

    report = await asyncio.wait_for(reporter.report_intent(tool_call_id="call-1", tool_name=_WRITE), timeout=5)

    assert report.call_seq == 1
    assert report.refusal is not None and report.refusal["code"] == CALL_INTENT_NOT_RECORDED
    assert _kinds(owner) == ["call_intent", "call_outcome"]
    assert owner.frames[1]["outcome"] == "not_dispatched"
    await owner.settled()
    assert store.unresolved_calls("run-without-a-live-row") == []

  asyncio.run(case())


def test_a_store_that_cannot_be_written_refuses_the_call_instead_of_raising_into_the_drain(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    connection = sqlite3.connect(store.path, isolation_level=None)
    try:
      connection.execute("DROP TABLE autonomous_calls")
    finally:
      connection.close()
    owner = _Owner(store)
    reporter = owner.reporter_for_child()

    report = await asyncio.wait_for(reporter.report_intent(tool_call_id="call-1", tool_name=_WRITE), timeout=5)
    await owner.settled()

    assert report.refusal is not None and report.refusal["code"] == CALL_INTENT_NOT_RECORDED
    assert owner.acknowledged == [(1, "intent_not_recorded")]

  asyncio.run(case())


def test_no_acknowledgement_inside_the_bound_refuses_the_call_and_a_late_one_is_dropped(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    hold = asyncio.Event()
    owner = _Owner(store, hold=hold)
    reporter = owner.reporter_for_child(acknowledgement_wait_seconds=0.05)

    report = await reporter.report_intent(tool_call_id="call-1", tool_name=_WRITE)

    assert report.refusal is not None and report.refusal["code"] == CALL_INTENT_NOT_RECORDED
    assert _kinds(owner) == ["call_intent", "call_outcome"]
    # The owner's answer arrives late: dropped by its id, nothing raised, and the row stays closed.
    hold.set()
    await owner.settled()
    reporter.deliver_acknowledgement(AutonomousCallAcknowledgement(
      authority=_AUTHORITY, call_seq=77, recorded=True, refusal=None,
    ))
    assert store.unresolved_calls(_RUN) == []

  asyncio.run(case())


def test_a_child_with_no_approval_channel_does_not_dispatch_a_call_that_can_have_an_effect(tmp_path: Path) -> None:
  async def case() -> None:
    owner = _Owner(_store(tmp_path))
    reporter = owner.reporter_for_child(has_approval_channel=False)

    refused = await reporter.report_intent(tool_call_id="call-1", tool_name=_WRITE)
    allowed = await reporter.report_intent(tool_call_id="call-2", tool_name=_READ)

    assert refused.call_seq is None
    assert refused.refusal is not None and refused.refusal["code"] == CALL_INTENT_NOT_RECORDED
    assert allowed == CallReport(1, None)
    # The refused call asked for no row; the read reported its intent without waiting.
    assert _kinds(owner) == ["call_intent"]

  asyncio.run(case())


def test_a_frame_that_cannot_be_sent_refuses_a_call_that_can_have_an_effect_and_never_fails_a_read() -> None:
  async def case() -> None:
    def broken(frame: dict[str, Any]) -> None:
      raise OSError("event channel closed")

    reporter = CallRowReporter(has_approval_channel=True, send_frame=broken)

    refused = await reporter.report_intent(tool_call_id="call-1", tool_name=_WRITE)
    read = await reporter.report_intent(tool_call_id="call-2", tool_name=_READ)
    reporter.report_outcome(2, "completed")
    reporter.report_parked(1, "appr-1")

    assert refused.refusal is not None and refused.refusal["code"] == CALL_INTENT_NOT_RECORDED
    assert read == CallReport(2, None)

  asyncio.run(case())


def test_an_acknowledgement_for_no_waiting_call_is_dropped_without_raising() -> None:
  reporter = CallRowReporter(has_approval_channel=True, send_frame=lambda frame: None)

  reporter.deliver_acknowledgement(AutonomousCallAcknowledgement(
    authority=_AUTHORITY, call_seq=5, recorded=True, refusal=None,
  ))


def test_two_calls_sharing_a_provider_tool_call_id_are_both_recorded_both_dispatched_and_both_unresolved_until_their_outcomes(
  tmp_path: Path,
) -> None:
  """Two turns' `call_0`: the reporter's sequence, not the provider's id, is the row's key."""

  async def case() -> None:
    store = _store(tmp_path)
    owner = _Owner(store)
    reporter = owner.reporter_for_child()

    first = await asyncio.wait_for(reporter.report_intent(tool_call_id="call_0", tool_name=_WRITE), timeout=5)
    second = await asyncio.wait_for(reporter.report_intent(tool_call_id="call_0", tool_name=_WRITE), timeout=5)

    assert (first, second) == (CallReport(1, None), CallReport(2, None))
    assert [call.call_seq for call in store.unresolved_calls(_RUN)] == [1, 2]
    reporter.report_outcome(1, "completed")
    await owner.settled()
    await asyncio.gather(*owner.tasks)
    assert [call.call_seq for call in store.unresolved_calls(_RUN)] == [2]
    reporter.report_outcome(2, "completed")
    await asyncio.gather(*owner.tasks)
    assert store.unresolved_calls(_RUN) == []

  asyncio.run(case())


def test_a_park_names_its_approval_on_that_calls_row_only(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    owner = _Owner(store)
    reporter = owner.reporter_for_child()
    await reporter.report_intent(tool_call_id="call_0", tool_name=_WRITE)
    await reporter.report_intent(tool_call_id="call_0", tool_name=_WRITE)

    reporter.report_parked(1, "appr-1")
    await asyncio.gather(*owner.tasks)

    assert [(call.call_seq, call.approval_id) for call in store.unresolved_calls(_RUN)] == [(1, "appr-1"), (2, None)]

  asyncio.run(case())


def test_the_owner_classes_a_call_itself_and_refuses_a_frame_that_carries_the_childs_word(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    answers: list[tuple[int, str | None]] = []

    async def acknowledge(call_seq: int, refusal: str | None) -> None:
      answers.append((call_seq, refusal))

    honest = {"kind": "call_intent", "call_seq": 1, "tool_call_id": "c1", "tool_name": _WRITE, "intent_at": 1.0, "wait": True}
    claiming = {**honest, "call_seq": 2, "tool_risk": "read_only"}
    await handle_call_row_frame(honest, store=store, control_run_id=_RUN, acknowledge=acknowledge, continuation=None)
    await handle_call_row_frame(claiming, store=store, control_run_id=_RUN, acknowledge=acknowledge, continuation=None)

    assert [(call.call_seq, call.tool_risk) for call in store.unresolved_calls(_RUN)] == [(1, "idempotent_write")]
    assert answers == [(1, None), (2, "intent_not_recorded")]

  asyncio.run(case())


@pytest.mark.parametrize("frame", [
  {"kind": "call_not_yet_invented", "call_seq": 1},
  {"kind": 7},
  {"no_kind": True},
  "not a mapping",
  None,
])
def test_a_frame_of_a_kind_this_revision_does_not_know_is_dropped_without_raising(tmp_path: Path, frame: object) -> None:
  async def case() -> None:
    store = _store(tmp_path)

    async def acknowledge(call_seq: int, refusal: str | None) -> None:
      raise AssertionError("an unknown frame is answered by no one")

    await handle_call_row_frame(frame, store=store, control_run_id=_RUN, acknowledge=acknowledge, continuation=None)

    assert store.unresolved_calls(_RUN) == []

  asyncio.run(case())


def test_the_owner_answers_a_malformed_intent_that_asked_to_wait_with_a_refusal(tmp_path: Path) -> None:
  async def case() -> None:
    answers: list[tuple[int, str | None]] = []

    async def acknowledge(call_seq: int, refusal: str | None) -> None:
      answers.append((call_seq, refusal))

    malformed = {"kind": "call_intent", "call_seq": 4, "wait": True}
    await handle_call_row_frame(malformed, store=_store(tmp_path), control_run_id=_RUN, acknowledge=acknowledge, continuation=None)

    assert answers == [(4, "intent_not_recorded")]

  asyncio.run(case())


def _owner_and_record(tmp_path: Path) -> tuple[AutonomousRegistry, AutonomousTask, AutonomousApprovalChannelAuthority]:
  """A registry built with no approval store, and one run record whose launch names its channel authority."""
  log_dir = _log_dir(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  record.launch_nonce = "c" * 32
  authority = AutonomousApprovalChannelAuthority(
    launch_nonce=record.launch_nonce, task_id=record.task_id, control_run_id=record.control_run_id,
    session_id=record.session_id, channel_id=record.channel_id,
  )
  return registry, record, authority


def test_the_owners_acknowledgements_reach_the_child_between_decisions_with_no_approval_store(tmp_path: Path) -> None:
  # The registry holds no approval store: an acknowledgement that needed one would not be sent.
  registry, record, authority = _owner_and_record(tmp_path)
  pair = create_autonomous_approval_channel(authority=authority, receive_timeout_seconds=2)
  record.approval_channel = pair.parent
  handed: list[AutonomousCallAcknowledgement] = []
  pair.child.bind_acknowledgement_handler(handed.append)
  try:
    asyncio.run(registry._acknowledge_call_intent(record, 3, None))
    asyncio.run(registry._acknowledge_call_intent(record, 4, "intent_not_recorded"))
    pair.parent.send(AutonomousApprovalDecision(
      authority=authority, delivery_sequence=1, approval_id="approval-1", tool_call_id="tool-1",
      nonce="nonce-1", approved=True, decided_at_ns=1_900_000_000_000_000_000,
    ))

    assert pair.child.receive().decision.approval_id == "approval-1"

    assert [(ack.call_seq, ack.recorded, ack.refusal) for ack in handed] == [
      (3, True, None), (4, False, "intent_not_recorded"),
    ]
  finally:
    pair.close()


def test_an_acknowledgement_that_cannot_be_delivered_is_logged_not_raised(tmp_path: Path) -> None:
  registry, record, authority = _owner_and_record(tmp_path)
  pair = create_autonomous_approval_channel(authority=authority)
  record.approval_channel = pair.parent
  pair.close()

  asyncio.run(registry._acknowledge_call_intent(record, 1, None))


# --- the runner's hook -------------------------------------------------------------


def _tool_events(runner: Any) -> list[str]:
  return [
    entry.event["type"] for entry in runner._log.entries
    if entry.event.get("type") in {"tool_call_start", "tool_call_complete"}
  ]


def test_a_runner_with_no_reporter_dispatches_as_ever() -> None:
  dispatcher = _RecordedDispatcher([({"status": "success"}, None)])
  runner = _dispatch_runner(dispatcher)

  _run(runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []}))

  assert dispatcher.calls == 1
  assert _tool_events(runner) == ["tool_call_start", "tool_call_complete"]
  assert asyncio.run(runner._report_call_intent("tool-1", _WRITE)) is NO_CALL_REPORT


def test_a_call_that_can_have_an_effect_is_dispatched_after_its_acknowledgement_and_its_outcome_is_reported(tmp_path: Path) -> None:
  async def case() -> tuple[_RecordedDispatcher, _Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store)
    dispatcher = _RecordedDispatcher([({"status": "success"}, None)])
    runner = _dispatch_runner(dispatcher)
    runner.bind_call_row_reporter(owner.reporter_for_child())

    await runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []})
    await owner.settled()
    return dispatcher, owner, store

  dispatcher, owner, store = asyncio.run(case())

  assert dispatcher.calls == 1
  assert _kinds(owner) == ["call_intent", "call_outcome"]
  assert owner.frames[1]["outcome"] == "completed"
  assert store.unresolved_calls(_RUN) == []


def test_a_call_whose_attempt_returned_a_tool_error_is_reported_completed(tmp_path: Path) -> None:
  async def case() -> tuple[_RecordedDispatcher, _Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store)
    dispatcher = _RecordedDispatcher([(None, {"code": "tool_failed", "message": "x"})])
    runner = _dispatch_runner(dispatcher)
    runner.bind_call_row_reporter(owner.reporter_for_child())

    await runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []})
    await owner.settled()
    return dispatcher, owner, store

  dispatcher, owner, store = asyncio.run(case())

  assert dispatcher.calls == 1
  assert _kinds(owner) == ["call_intent", "call_outcome"]
  assert owner.frames[1]["outcome"] == "completed"
  assert store.unresolved_calls(_RUN) == []


# Each keeps the base `dispatch` signature: the runner reads that signature to choose the
# keywords it passes, and a `**kwargs` here makes it pass one `dispatch_prepared` refuses
# before any dispatch begins.
class _RaisingDispatcher(_RecordedDispatcher):
  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    raise RuntimeError("dispatch crashed")


class _BlockingDispatcher(_RecordedDispatcher):
  """A dispatch that has begun and never returns until cancelled."""

  def __init__(self) -> None:
    super().__init__([({"status": "success"}, None)])
    self.started = asyncio.Event()

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ) -> tuple[Any, dict[str, Any] | None]:
    self.started.set()
    await asyncio.Event().wait()
    return self.script[0]


def test_a_call_whose_dispatch_crashed_has_no_outcome_and_stays_unresolved(tmp_path: Path) -> None:
  async def case() -> tuple[_Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store)
    runner = _dispatch_runner(_RaisingDispatcher([({"status": "success"}, None)]))
    runner.bind_call_row_reporter(owner.reporter_for_child())

    await runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []})
    await owner.settled()
    return owner, store

  owner, store = asyncio.run(case())

  assert _kinds(owner) == ["call_intent"]
  assert [call.call_seq for call in store.unresolved_calls(_RUN)] == [1]


def test_a_call_cancelled_while_its_dispatch_is_awaiting_has_no_outcome_and_stays_unresolved(tmp_path: Path) -> None:
  async def case() -> tuple[_Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store)
    dispatcher = _BlockingDispatcher()
    runner = _dispatch_runner(dispatcher)
    runner.bind_call_row_reporter(owner.reporter_for_child())

    task = asyncio.get_running_loop().create_task(
      runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []})
    )
    await asyncio.wait_for(dispatcher.started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task
    await owner.settled()
    return owner, store

  owner, store = asyncio.run(case())

  assert _kinds(owner) == ["call_intent"]
  assert [call.call_seq for call in store.unresolved_calls(_RUN)] == [1]


# A held call whose dispatch may retry (a read-effect route: `retry_decision` never retries a write),
# cancelled while it sleeps between attempts: its first attempt returned, so the row closes `completed`.
@pytest.mark.usefixtures("declared_read_effects")
def test_a_call_cancelled_during_its_retry_backoff_after_an_attempt_returned_is_reported_completed(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  monkeypatch.setattr(runner_tool_execution, "retry_backoff_seconds", lambda _attempt: 3600.0)

  async def case() -> tuple[_RecordedDispatcher, _Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store)
    dispatcher = _RecordedDispatcher([
      (None, {"code": "internal_error", "message": "connection reset"}),
      ({"status": "success"}, None),
    ])
    runner = _dispatch_runner(dispatcher)
    runner.bind_call_row_reporter(owner.reporter_for_child())

    task = asyncio.get_running_loop().create_task(
      runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []})
    )
    for _ in range(200):  # the first attempt returned and the call is asleep before its second
      if dispatcher.calls == 1:
        break
      await asyncio.sleep(0)
    assert dispatcher.calls == 1
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task
    await owner.settled()
    return dispatcher, owner, store

  dispatcher, owner, store = asyncio.run(case())

  assert dispatcher.calls == 1
  assert owner.acknowledged == [(1, None)]  # held: the owner did not class it read-only
  assert _kinds(owner) == ["call_intent", "call_outcome"]
  assert owner.frames[1]["outcome"] == "completed"
  assert store.unresolved_calls(_RUN) == []


def test_an_approved_call_whose_admission_fails_is_never_dispatched_and_its_row_is_not_dispatched(tmp_path: Path) -> None:
  class _RefusingExecutor:
    async def admit_approved_binding(
      self, *, approval_id: str, job_id: str, tool_call_id: str, nonce: str,
    ) -> tuple[AdmittedApprovedBinding | None, dict[str, Any] | None]:
      return None, {"code": "approval_not_admitted", "message": "not admitted"}

    async def execute_admitted_binding(
      self, admitted: AdmittedApprovedBinding, *,
      abort_event: asyncio.Event | None,
      on_executed_prepared_call: Callable[[PreparedToolCall], None] | None,
    ) -> ToolResult:
      raise AssertionError("a binding that was not admitted is never executed")

  async def case() -> tuple[_RecordedDispatcher, _Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store)
    dispatcher = _RecordedDispatcher([({"status": "success"}, None)])
    runner = _dispatch_runner(dispatcher)
    runner.bind_call_row_reporter(owner.reporter_for_child())
    approved = ApprovedCallRef("approval-1", "bg_1", "tool-1", "nonce-1")
    runner.bind_resume_approved_call(approved, _RefusingExecutor())

    await runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []}, approved_call=approved)
    await owner.settled()
    return dispatcher, owner, store

  dispatcher, owner, store = asyncio.run(case())

  assert dispatcher.calls == 0
  assert _kinds(owner) == ["call_intent", "call_outcome"]
  assert owner.frames[1]["outcome"] == "not_dispatched"
  assert store.unresolved_calls(_RUN) == []


def test_a_call_whose_intent_is_not_recorded_is_not_dispatched_and_reads_like_the_other_refusals(tmp_path: Path) -> None:
  async def case() -> tuple[_RecordedDispatcher, Any, Any, _Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store, control_run_id="run-without-a-live-row")
    dispatcher = _RecordedDispatcher([({"status": "success"}, None)])
    runner = _dispatch_runner(dispatcher)
    runner.bind_call_row_reporter(owner.reporter_for_child())

    entry, _name, _extra = await runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []})
    await owner.settled()
    return dispatcher, runner, entry, owner, store

  dispatcher, runner, entry, owner, store = asyncio.run(case())

  assert dispatcher.calls == 0
  assert entry["is_error"] is True
  assert json.loads(entry["content"])["error"]["code"] == CALL_INTENT_NOT_RECORDED
  assert _tool_events(runner) == ["tool_call_start", "tool_call_complete"]
  assert _complete_event(runner)["is_error"] is True
  assert _kinds(owner) == ["call_intent", "call_outcome"]
  assert owner.frames[1]["outcome"] == "not_dispatched"
  assert store.unresolved_calls("run-without-a-live-row") == []


def test_a_child_with_no_approval_channel_does_not_dispatch_a_runners_call_that_can_have_an_effect(tmp_path: Path) -> None:
  async def case() -> tuple[_RecordedDispatcher, Any, _Owner]:
    owner = _Owner(_store(tmp_path))
    dispatcher = _RecordedDispatcher([({"status": "success"}, None)])
    runner = _dispatch_runner(dispatcher)
    runner.bind_call_row_reporter(owner.reporter_for_child(has_approval_channel=False))

    entry, _name, _extra = await runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []})
    return dispatcher, entry, owner

  dispatcher, entry, owner = asyncio.run(case())

  assert dispatcher.calls == 0
  assert json.loads(entry["content"])["error"]["code"] == CALL_INTENT_NOT_RECORDED
  assert owner.frames == []


def test_a_read_only_call_dispatches_without_waiting_and_reports_its_outcome(tmp_path: Path) -> None:
  async def case() -> tuple[_RecordedDispatcher, _Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store, hold=asyncio.Event())  # the owner never answers
    dispatcher = _RecordedDispatcher([({"status": "success"}, None)])
    runner = _dispatch_runner(dispatcher)
    runner.bind_call_row_reporter(owner.reporter_for_child())

    await runner._execute_single_tool("tool-1", _READ, {}, {"tools": []})
    await asyncio.sleep(0)
    return dispatcher, owner, store

  dispatcher, owner, store = asyncio.run(case())

  assert dispatcher.calls == 1
  assert _kinds(owner) == ["call_intent", "call_outcome"]
  assert store.unresolved_calls(_RUN) == []


def test_a_call_the_runner_refuses_before_dispatch_keeps_its_own_error_and_is_not_reported(tmp_path: Path) -> None:
  async def case() -> tuple[Any, _Owner]:
    owner = _Owner(_store(tmp_path))
    runner = _dispatch_runner(_RecordedDispatcher([({"status": "success"}, None)]))
    runner._excluded_tools = {_WRITE}
    runner.bind_call_row_reporter(owner.reporter_for_child(has_approval_channel=False))

    entry, _name, _extra = await runner._execute_single_tool("tool-1", _WRITE, {}, {"tools": []})
    return entry, owner

  entry, owner = asyncio.run(case())

  assert json.loads(entry["content"])["error"]["code"] == "tool_excluded"
  assert owner.frames == []


def test_a_call_that_parks_on_an_approval_reports_the_approvals_own_id_and_no_outcome(tmp_path: Path) -> None:
  class _ParkingDispatcher(_RecordedDispatcher):
    # Parks on whichever entry the runner dispatches through.
    async def dispatch(self, *args: Any, **kwargs: Any):
      raise ApprovalPark(job_id="bg_1", original_tool_call_id="call_0", approval_id="appr-9", nonce="nonce-9")

    async def dispatch_prepared(self, *args: Any, **kwargs: Any):
      raise ApprovalPark(job_id="bg_1", original_tool_call_id="call_0", approval_id="appr-9", nonce="nonce-9")

  async def case() -> tuple[_Owner, AutonomousRunStore]:
    store = _store(tmp_path)
    owner = _Owner(store)
    runner = _dispatch_runner(_ParkingDispatcher([({"status": "success"}, None)]))
    runner.bind_call_row_reporter(owner.reporter_for_child())

    with pytest.raises(ApprovalPark):
      await runner._execute_single_tool("call_0", _WRITE, {}, {"tools": []})
    await owner.settled()
    return owner, store

  owner, store = asyncio.run(case())

  assert _kinds(owner) == ["call_intent", "call_parked"]
  assert owner.frames[1]["approval_id"] == "appr-9"
  assert [(call.call_seq, call.approval_id) for call in store.unresolved_calls(_RUN)] == [(1, "appr-9")]


def test_a_sub_agents_call_draws_its_sequence_from_the_parents_one_counter(tmp_path: Path) -> None:
  async def case() -> _Owner:
    owner = _Owner(_store(tmp_path))
    parent = _dispatch_runner(_RecordedDispatcher([({"status": "success"}, None)]))
    child = _dispatch_runner(_RecordedDispatcher([({"status": "success"}, None)]))
    parent.bind_call_row_reporter(owner.reporter_for_child())
    _bind_child_call_row_reporter(child, parent)

    await parent._execute_single_tool("tool-1", _READ, {}, {"tools": []})
    await child._execute_single_tool("tool-1", _READ, {}, {"tools": []})
    await owner.settled()
    return owner

  owner = asyncio.run(case())

  # Both runners drew from the one counter; the sub-agent's call is not unreported.
  assert [frame["call_seq"] for frame in owner.frames if frame["kind"] == "call_intent"] == [1, 2]


# --- load rows, the barrier and the replay read --------------------------------------


def _load(group: str = "pack", tool: str = "native_write") -> LoadRecord:
  return LoadRecord(
    action="load",
    group=group,
    group_kind="local_pack",
    tools=frozenset({tool}),
    whole_server=False,
    source="load_tools",
    definitions={},
  )


def _stored(store: AutonomousRunStore, run: str, load_seq: int, record: LoadRecord, *, party: str = "root") -> None:
  assert store.record_load(
    control_run_id=run, load_seq=load_seq, party=party, record_json=json.dumps(record.to_json()), recorded_at=float(load_seq),
  )


def test_a_load_frame_becomes_a_row_whose_record_round_trips(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    owner = _Owner(store)
    reporter = owner.reporter_for_child()
    first, second = _load("one"), _load("two")

    reporter.report_load(first, party="root")
    reporter.report_load(second, party="root")
    await owner.settled()

    assert [set(frame) for frame in owner.frames] == [{"kind", "load_seq", "party", "record", "recorded_at"}] * 2
    assert [row.load_seq for row in store.loads(_RUN)] == [1, 2]
    assert [LoadRecord.from_json(json.loads(row.record_json)) for row in store.loads(_RUN)] == [first, second]

  asyncio.run(case())


@pytest.mark.parametrize("record", [{"action": "load"}, "not a record", None])
def test_a_load_frame_whose_record_does_not_parse_writes_nothing(tmp_path: Path, record: object) -> None:
  async def case() -> None:
    store = _store(tmp_path)

    async def unused(call_seq: int, refusal: str | None) -> None:
      raise AssertionError("a load is never acknowledged")

    await handle_call_row_frame(
      {"kind": "load", "load_seq": 1, "party": "root", "record": record, "recorded_at": 1.0},
      store=store, control_run_id=_RUN, acknowledge=unused,
     continuation=None)

    assert store.loads(_RUN) == []

  asyncio.run(case())


def test_a_load_whose_send_fails_leaves_a_gap_the_barrier_refuses(tmp_path: Path) -> None:
  async def case() -> None:
    owner = _Owner(_store(tmp_path))

    def first_load_send_fails(frame: dict[str, Any]) -> None:
      if frame["kind"] == "load" and frame["load_seq"] == 1:
        raise OSError("event channel closed")
      owner.send_frame(frame)

    reporter = owner.reporter_for_child(send_frame=first_load_send_fails)
    reporter.report_load(_load("one"), party="root")
    reporter.report_load(_load("two"), party="root")

    assert await reporter.ensure_loads_recorded() is not None
    await owner.settled()

  asyncio.run(case())


@pytest.mark.parametrize("unserialisable", ["raises", "not_json"])
def test_a_load_that_cannot_be_serialised_is_refused_and_draws_no_number(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path, unserialisable: str,
) -> None:
  def to_json(self: LoadRecord) -> dict[str, Any]:
    if unserialisable == "raises":
      raise ValueError("a definition that cannot be materialised")
    return {"definitions": {"tool": float("nan")}}

  async def case() -> None:
    owner = _Owner(_store(tmp_path))
    reporter = owner.reporter_for_child()
    with monkeypatch.context() as patched:
      patched.setattr(LoadRecord, "to_json", to_json)
      with pytest.raises(ValueError):
        reporter.report_load(_load("refused"), party="root")
    reporter.report_load(_load("next"), party="root")

    # The refused load drew no number, so nothing is missing and the barrier holds.
    assert [frame["load_seq"] for frame in owner.frames if frame["kind"] == "load"] == [1]
    assert await reporter.ensure_loads_recorded() is None
    await owner.settled()

  asyncio.run(case())


def test_a_load_whose_clock_fails_after_its_number_is_drawn_leaves_a_gap_both_guards_refuse(tmp_path: Path) -> None:
  times = iter([None, 2.0])

  def clock() -> float:
    value = next(times)
    if value is None:
      raise OSError("clock unavailable")
    return value

  async def case() -> AutonomousRunStore:
    store = _store(tmp_path)
    owner = _Owner(store)
    reporter = owner.reporter_for_child(clock=clock)
    assert reporter.report_load(_load("lost"), party="root") is None
    assert reporter.report_load(_load("kept"), party="root") == 2

    assert [frame["load_seq"] for frame in owner.frames if frame["kind"] == "load"] == [2]
    assert await reporter.ensure_loads_recorded() is not None
    await owner.settled()
    return store

  store = asyncio.run(case())

  with pytest.raises(LoadReplayRefused) as refused:
    loads_for_replay(store, _RUN, resumed_from_of=lambda _run: None)
  assert refused.value.code == LOAD_REPLAY_INCOMPLETE and refused.value.missing == (1,)


def test_load_seq_counts_independently_of_call_seq(tmp_path: Path) -> None:
  async def case() -> None:
    owner = _Owner(_store(tmp_path))
    reporter = owner.reporter_for_child()

    first_call = await reporter.report_intent(tool_call_id="call-1", tool_name=_READ)
    reporter.report_load(_load("one"), party="root")
    reporter.report_load(_load("two"), party="root")
    second_call = await reporter.report_intent(tool_call_id="call-2", tool_name=_READ)
    await owner.settled()

    assert (first_call.call_seq, second_call.call_seq) == (1, 2)
    assert [frame["load_seq"] for frame in owner.frames if frame["kind"] == "load"] == [1, 2]

  asyncio.run(case())


def test_the_barrier_is_acknowledged_when_the_run_holds_every_load_it_sent(tmp_path: Path) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    owner = _Owner(store)
    reporter = owner.reporter_for_child()
    reporter.report_load(_load("one"), party="root")
    reporter.report_load(_load("two"), party="root")

    assert await reporter.ensure_loads_recorded() is None

    barrier = owner.frames[-1]
    assert barrier["kind"] == "load_barrier" and barrier["through_seq"] == 2
    await owner.settled()

  asyncio.run(case())


def test_the_barrier_is_refused_when_a_load_never_reached_the_owner(tmp_path: Path) -> None:
  async def case() -> None:
    owner = _Owner(_store(tmp_path))
    lost: list[int] = []

    def lose_the_first_load(frame: dict[str, Any]) -> None:
      if frame["kind"] == "load" and frame["load_seq"] == 1:
        lost.append(1)
        return
      owner.send_frame(frame)

    reporter = owner.reporter_for_child(send_frame=lose_the_first_load)
    reporter.report_load(_load("one"), party="root")
    reporter.report_load(_load("two"), party="root")

    refusal = await reporter.ensure_loads_recorded()

    assert lost == [1]
    assert refusal is not None
    await owner.settled()

  asyncio.run(case())


def test_a_run_that_sent_no_load_sends_no_barrier_and_waits_for_nothing() -> None:
  async def case() -> None:
    frames: list[dict[str, Any]] = []
    reporter = CallRowReporter(has_approval_channel=True, send_frame=frames.append)

    assert await reporter.ensure_loads_recorded() is None
    assert frames == []

  asyncio.run(case())


def test_no_answer_to_the_barrier_inside_the_bound_refuses() -> None:
  async def case() -> None:
    reporter = CallRowReporter(
      has_approval_channel=True, send_frame=lambda frame: None, acknowledgement_wait_seconds=0.05,
    )
    reporter.report_load(_load(), party="root")

    assert await reporter.ensure_loads_recorded() is not None

  asyncio.run(case())


def test_a_barriers_acknowledgement_never_resolves_a_call_intents_waiter() -> None:
  async def case() -> None:
    frames: list[dict[str, Any]] = []
    reporter = CallRowReporter(has_approval_channel=True, send_frame=frames.append)
    intent = asyncio.create_task(reporter.report_intent(tool_call_id="call-1", tool_name=_WRITE))
    await asyncio.sleep(0)
    reporter.report_load(_load(), party="root")
    barrier = asyncio.create_task(reporter.ensure_loads_recorded())
    await asyncio.sleep(0)
    intent_seq = frames[0]["call_seq"]
    barrier_seq = frames[-1]["call_seq"]
    assert frames[-1]["kind"] == "load_barrier" and barrier_seq != intent_seq

    reporter.deliver_acknowledgement(AutonomousCallAcknowledgement(
      authority=_AUTHORITY, call_seq=barrier_seq, recorded=True, refusal=None,
    ))
    assert await barrier is None
    await asyncio.sleep(0)
    assert not intent.done()

    reporter.deliver_acknowledgement(AutonomousCallAcknowledgement(
      authority=_AUTHORITY, call_seq=intent_seq, recorded=True, refusal=None,
    ))
    assert (await intent).refusal is None

  asyncio.run(case())


def _chain(tmp_path: Path) -> AutonomousRunStore:
  store = _store(tmp_path)
  assert store.insert({"task_id": "bg_2", "control_run_id": "run-2", "state": "running"})
  return store


_PREDECESSOR = {"run-2": "run-1", "run-1": None}


def test_a_two_run_chain_replays_the_predecessors_loads_then_the_successors_in_order(tmp_path: Path) -> None:
  store = _chain(tmp_path)
  records = [_load("a"), _load("b"), _load("c")]
  _stored(store, "run-2", 1, records[2])
  _stored(store, "run-1", 2, records[1])
  _stored(store, "run-1", 1, records[0])

  assert [load.record for load in loads_for_replay(store, "run-2", resumed_from_of=_PREDECESSOR.__getitem__)] == records


def test_a_gap_in_any_runs_loads_refuses_as_incomplete_naming_the_run_and_the_numbers(tmp_path: Path) -> None:
  store = _chain(tmp_path)
  _stored(store, "run-1", 1, _load("a"))
  _stored(store, "run-1", 4, _load("b"))
  _stored(store, "run-2", 1, _load("c"))

  with pytest.raises(LoadReplayRefused) as refused:
    loads_for_replay(store, "run-2", resumed_from_of=_PREDECESSOR.__getitem__)

  assert (refused.value.code, refused.value.control_run_id, refused.value.missing) == (
    LOAD_REPLAY_INCOMPLETE, "run-1", (2, 3),
  )


def test_a_predecessor_whose_rows_cannot_be_read_refuses_as_unreadable(tmp_path: Path) -> None:
  store = _chain(tmp_path)
  assert store.record_load(control_run_id="run-1", load_seq=1, party="root", record_json="not json", recorded_at=1.0)
  _stored(store, "run-2", 1, _load("c"))

  with pytest.raises(LoadReplayRefused) as refused:
    loads_for_replay(store, "run-2", resumed_from_of=_PREDECESSOR.__getitem__)

  assert (refused.value.code, refused.value.control_run_id) == (LOAD_REPLAY_UNREADABLE, "run-1")


def test_a_link_to_a_predecessor_that_cannot_be_read_refuses_as_unreadable(tmp_path: Path) -> None:
  store = _chain(tmp_path)
  _stored(store, "run-2", 1, _load("c"))

  with pytest.raises(LoadReplayRefused) as refused:
    loads_for_replay(store, "run-2", resumed_from_of={"run-2": "run-1"}.__getitem__)

  assert (refused.value.code, refused.value.control_run_id) == (LOAD_REPLAY_UNREADABLE, "run-1")


def test_a_run_with_no_loads_replays_nothing(tmp_path: Path) -> None:
  assert loads_for_replay(_store(tmp_path), _RUN, resumed_from_of=lambda run: None) == []


def test_two_parties_replay_in_run_and_sequence_order_across_a_resume_chain(tmp_path: Path) -> None:
  store = _chain(tmp_path)
  records = [_load("a"), _load("b"), _load("c"), _load("d")]
  _stored(store, "run-2", 2, records[3], party="root")
  _stored(store, "run-1", 2, records[1], party="task-a")
  _stored(store, "run-2", 1, records[2], party="task-a")
  _stored(store, "run-1", 1, records[0], party="root")

  replay = loads_for_replay(store, "run-2", resumed_from_of=_PREDECESSOR.__getitem__)
  assert [(load.control_run_id, load.load_seq, load.party, load.record) for load in replay] == [
    ("run-1", 1, "root", records[0]),
    ("run-1", 2, "task-a", records[1]),
    ("run-2", 1, "task-a", records[2]),
    ("run-2", 2, "root", records[3]),
  ]


@pytest.mark.parametrize("missing_party", [True, False])
def test_a_load_frame_without_a_valid_party_leaves_a_gap_the_barrier_refuses(
  tmp_path: Path, missing_party: bool,
) -> None:
  async def case() -> None:
    store = _store(tmp_path)
    owner = _Owner(store)

    def corrupt_first_party(frame: dict[str, Any]) -> None:
      if frame["kind"] == "load" and frame["load_seq"] == 1:
        if missing_party:
          del frame["party"]
        else:
          frame["party"] = ""
      owner.send_frame(frame)

    reporter = owner.reporter_for_child(send_frame=corrupt_first_party)
    reporter.report_load(_load("lost"), party="root")
    await owner.settled()
    assert store.loads(_RUN) == []
    reporter.report_load(_load("kept"), party="task-a")
    assert await reporter.ensure_loads_recorded() is not None
    await owner.settled()
    assert [(row.load_seq, row.party) for row in store.loads(_RUN)] == [(2, "task-a")]

  asyncio.run(case())


@pytest.mark.parametrize("party", ["", "\x00a"])
def test_report_load_refuses_an_invalid_party_without_drawing_a_number(tmp_path: Path, party: str) -> None:
  async def case() -> None:
    owner = _Owner(_store(tmp_path))
    reporter = owner.reporter_for_child()
    with pytest.raises(ValueError):
      reporter.report_load(_load("refused"), party=party)
    assert reporter.last_load_seq() == 0
    reporter.report_load(_load("next"), party="root")
    assert reporter.last_load_seq() == 1
    assert [frame["load_seq"] for frame in owner.frames if frame["kind"] == "load"] == [1]
    assert await reporter.ensure_loads_recorded() is None
    await owner.settled()

  asyncio.run(case())


def test_a_chain_with_a_legacy_null_party_refuses_as_unattributed(tmp_path: Path) -> None:
  import sqlite3
  from agent_gateway.call_row_lane import LOAD_REPLAY_UNATTRIBUTED

  store = _chain(tmp_path)
  connection = sqlite3.connect(store.path, isolation_level=None)
  try:
    connection.execute(
      "INSERT INTO autonomous_loads (control_run_id, load_seq, record, recorded_at) VALUES (?, ?, ?, ?)",
      ("run-1", 1, json.dumps(_load("legacy").to_json()), 1.0),
    )
  finally:
    connection.close()
  _stored(store, "run-2", 1, _load("new"))

  with pytest.raises(LoadReplayRefused) as refused:
    loads_for_replay(store, "run-2", resumed_from_of=_PREDECESSOR.__getitem__)
  assert (refused.value.code, refused.value.control_run_id, refused.value.missing) == (
    LOAD_REPLAY_UNATTRIBUTED, "run-1", (1,),
  )
