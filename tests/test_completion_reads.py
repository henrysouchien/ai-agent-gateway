"""Raw completion contract: no terminal, count or receipt is a liveness verdict."""
from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent_gateway.agent_session_log import AgentSessionLog
from agent_gateway.completion_reads import (
  CHILD_COMPLETION_FIELD,
  OBLIGATIONS_ENDED_WITH_REAPED_RUNNER,
  ChildCompletion,
  CompletionRead,
  ProcessReap,
  ShutdownWindowExpiry,
  UnresolvedCall,
  child_completion_exceeds_frame,
  child_completion_report,
  parse_stored_process_reap,
  parse_stored_shutdown_window_expiry,
  read_chat_completion,
  read_runner_completion,
  read_unresolved_calls,
  read_workflow_completion,
  take_child_completion,
)
from agent_gateway.session import GatewaySession, SessionStream
from agent_gateway.session import SlotReservedOutcome
from agent_gateway.task_registry import TaskState
from agent_gateway.runner_run_loop import _background_success_snapshot
from .test_runner_run_loop import _make_no_credential_runner, _NoCredentialProvider
from agent_gateway.autonomous_run_store import AutonomousRunStore, StoredCall


def _runner() -> Any:
  runner = _make_no_credential_runner(_NoCredentialProvider())
  runner._runner_id = "runner-completion-test"
  return runner


def test_minimal_runner_keeps_missing_owners_unknown_and_preserves_journal() -> None:
  runner = _runner()
  runner._log.append({"type": "stream_complete", "text": "done"})
  snapshot = read_runner_completion(
    SimpleNamespace(), journal=runner._log,
    pending_approval={"count": 0, "refs": []},
  )

  assert snapshot.consistency == "unknown"
  assert snapshot.terminal is not None
  assert snapshot.terminal["event"]["text"] == "done"
  assert snapshot.children is None
  assert snapshot.durable is None
  assert snapshot.receipt is None
  assert snapshot.obligations == {"background": None, "session": None}
  assert set(snapshot.unknown) == {
    "background:AttributeError", "children:AttributeError",
    "session:AttributeError", "durable_owner:AttributeError",
    "durable:unavailable",
  }


@pytest.mark.parametrize("terminal", [
  {"type": "stream_complete", "text": "done"},
  {"type": "error", "error": "failed"},
  {"type": "stream_complete", "terminal_disposition": "interrupted"},
])
def test_terminal_does_not_erase_surviving_raw_children(terminal: dict[str, Any]) -> None:
  runner = _runner()
  states = [TaskState.RUNNING, TaskState.PARKED, TaskState.IDLE, TaskState.PENDING]
  for index, state in enumerate(states):
    entry = runner._task_registry.register("background_agent", task_id=f"child-{index}")
    entry.state = state
  runner._log.append(terminal)

  snapshot = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})

  assert snapshot.schema_version == 1
  assert snapshot.terminal is not None
  assert snapshot.journal is not None
  assert snapshot.children is not None
  assert snapshot.obligations is not None
  assert snapshot.terminal["event"] == terminal
  assert snapshot.journal["closed"] is True
  assert snapshot.children["count"] == 4
  assert [row["state"] for row in snapshot.children["children"]] == [state.value for state in states]
  native_blockers, _ = _background_success_snapshot(runner)
  assert snapshot.obligations["background"]["blockers"] == list(native_blockers)
  assert "quiescent" not in snapshot.model_dump()
  assert "settled" not in snapshot.model_dump()


def test_incomplete_restart_keeps_observed_zero_distinct_from_known_zero() -> None:
  runner = _runner()
  before = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})
  assert before.children is not None
  assert before.children["count"] == 0
  runner._task_registry.load_from_events([], complete=False)

  after = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})

  assert after.children is not None
  assert after.children["count"] is None
  assert after.children["observed_count"] == 0
  assert after.children["coverage"] == "unknown"
  assert "children:unknown_epoch" in after.unknown
  assert after.consistency == "unknown"


def test_complete_restart_reads_known_zero_children() -> None:
  runner = _runner()
  runner._task_registry.load_from_events([], complete=True)

  after = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})

  assert after.children is not None
  assert after.children["count"] == after.children["observed_count"] == 0
  assert after.children["coverage"] == "current"
  assert not any(name.startswith("children:") for name in after.unknown)


def test_pending_finalization_skill_result_and_delivery_are_native_facts() -> None:
  runner = _runner()
  entry = runner._task_registry.register(
    "background_agent", task_id="unsettled-child",
    required_skill_lifecycle={
      "schema_version": 2, "skill_run_id": "skill-1", "skill": "earnings-review",
      "scope": "ticker", "ticker": "PCTY", "portfolio_id": None,
    },
  )
  entry.state = TaskState.COMPLETED
  entry.completion_persistence_state = "committed"
  entry.completion_finalizer_detached = True
  entry.notification_delivery_state = "payload_omitted"
  runner._pending_background_result_acks["retrieve-1"] = (entry.task_id, entry.notification_generation)

  snapshot = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})

  assert snapshot.children is not None
  assert snapshot.obligations is not None
  child = snapshot.children["children"][0]
  assert child["completion_finalizer_detached"] is True
  assert child["required_skill_result_settled"] is False
  assert child["notification_delivery_state"] == "payload_omitted"
  background = snapshot.obligations["background"]
  assert background["pending_acknowledgements"]["count"] == 1
  assert set(background["blockers"]) >= {
    "background_required_skill_result_settlement", "background_finalization",
    "background_result_delivery", "background_result_acknowledgement",
  }
  entry.completion_persistence_state = "uncertain"
  uncertain = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})
  assert uncertain.children is not None
  assert uncertain.children["children"][0]["completion_persistence_state"] == "uncertain"


def test_durable_receipts_and_detach_are_not_live_log_close(tmp_path: Path) -> None:
  runner = _runner()
  durable = AgentSessionLog(path=tmp_path / "completion.jsonl")
  runner._agent_session_log = durable
  runner._log.append({"type": "stream_complete", "text": "done"})
  missing = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})
  assert missing.journal is not None
  assert missing.durable is not None
  assert missing.receipt is not None
  assert missing.journal["closed"] is True
  assert missing.durable["detach"] is None
  assert missing.receipt["refs"] == []
  durable.append_sync({"type": "stream_complete", "runner_id": runner._runner_id, "role": "writer"})
  durable.append_sync({"type": "detach", "runner_id": runner._runner_id, "role": "writer", "reason": "completed"})

  observed = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})

  assert observed.durable is not None
  assert observed.receipt is not None
  assert observed.durable == durable.completion_read(runner_id=runner._runner_id)
  assert observed.durable["detach"]["event"]["reason"] == "completed"
  assert observed.receipt["refs"] == observed.durable["receipts"]


def test_changed_source_is_reported_without_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
  runner = _runner()
  original = runner._log.completion_read
  reads = 0

  def changing_read() -> dict[str, Any]:
    nonlocal reads
    result = original()
    reads += 1
    if reads == 1:
      runner._task_registry.register("background_agent", task_id="arriving-child")
    return result

  monkeypatch.setattr(runner._log, "completion_read", changing_read)
  snapshot = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})

  assert snapshot.consistency == "changed"
  assert snapshot.children is not None
  assert snapshot.children["observed_count"] == 0
  assert reads == 2


def test_unknown_reader_is_not_empty_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  runner = _runner()
  runner._agent_session_log = AgentSessionLog(path=tmp_path / "broken.jsonl")

  def unavailable(**_kwargs: Any) -> Any:
    raise OSError("unavailable")

  monkeypatch.setattr(runner._agent_session_log, "completion_read", unavailable)
  snapshot = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})

  assert snapshot.durable is None
  assert snapshot.receipt is None
  assert "durable:OSError" in snapshot.unknown


def test_chat_approval_park_and_missing_runner_are_explicit() -> None:
  runner = _runner()
  runner._log.append({"type": "stream_complete", "terminal_disposition": "awaiting_approval"})
  turn = SessionStream(event_log=runner._log, runner_task=None, runtime_owner=runner)
  session = SimpleNamespace(
    pending_tools={"approval-1": {
      "status": "approval_pending", "approval_id": "approval-1", "tool_call_id": "tool-1",
    }},
    active_turn=turn, last_completed_turn=None,
    replayable_turn=lambda: turn,
  )
  observed = read_chat_completion(session)
  assert observed.pending_approval == {
    "count": 1, "refs": [{"tool_call_id": "tool-1", "approval_id": "approval-1"}],
  }
  assert observed.terminal is not None
  assert observed.terminal["event"]["terminal_disposition"] == "awaiting_approval"
  turn.runtime_owner = None
  unknown = read_chat_completion(session)
  assert unknown.children is None
  assert unknown.obligations is None
  assert unknown.pending_approval is not None
  assert unknown.pending_approval["count"] == 1
  assert "children:unknown_epoch" in unknown.unknown


def test_workflow_manifest_and_ack_are_not_child_or_detach_completion() -> None:
  record = SimpleNamespace(
    event_channel_acknowledgement=SimpleNamespace(channel_id="channel", event_count=7, event_digest="digest"),
    terminal_manifest_committed=False, events_evidence_status="current",
    child_completion=None, shutdown_window_expiry=None, process_reap=None,
  )
  receipt = {"run_id": "run-1", "disposition": "completed", "exit_code": 0}
  snapshot = read_workflow_completion(record, terminal_receipt=receipt, pending_approval_refs=[])
  assert snapshot.receipt is not None
  assert snapshot.durable is not None
  assert snapshot.terminal is not None
  assert snapshot.receipt["committed"] is False
  assert snapshot.durable["event_channel_acknowledgement"]["event_count"] == 7
  assert snapshot.durable["detach"] is None
  assert snapshot.children is None
  assert snapshot.obligations is None
  assert snapshot.consistency == "unknown"
  assert snapshot.unknown == [
    "runner:remote", "journal:unavailable", "children:unknown_epoch",
    "obligations:unavailable", "durable_detach:unavailable",
  ]
  assert snapshot.durable["shutdown_window_expiry"] is None
  receipt["exit_code"] = 1
  assert snapshot.terminal["exit_code"] == 0


_TERMINAL_RECEIPT = {"run_id": "run-1", "disposition": "completed", "exit_code": 0}
_BACKGROUND_COUNTS = (
  "pending_initializations", "pending_completion_appends", "notifications",
  "pending_acknowledgements", "delivery_obligations",
)


def _finished_runner(tmp_path: Path, name: str = "finished") -> Any:
  """A runner whose loop ended: journal closed, durable terminal and detach."""
  runner = _runner()
  durable = AgentSessionLog(path=tmp_path / f"{name}.jsonl")
  runner._agent_session_log = durable
  runner._log.append({"type": "stream_complete", "terminal_disposition": "completed"})
  durable.append_sync({"type": "stream_complete", "runner_id": runner._runner_id, "role": "writer"})
  durable.append_sync({
    "type": "detach", "runner_id": runner._runner_id, "role": "writer", "reason": "completed",
  })
  return runner


def _received(*runners: Any) -> ChildCompletion:
  """The child's report as the run owner takes it off a received root terminal."""
  return take_child_completion({
    "type": "stream_complete",
    CHILD_COMPLETION_FIELD: child_completion_report(runners),
  })


def _workflow_record(
  completion: ChildCompletion | None,
  *,
  committed: bool,
  expiry: ShutdownWindowExpiry | None = None,
  reap: ProcessReap | None = None,
) -> Any:
  return SimpleNamespace(
    child_completion=completion,
    terminal_manifest_committed=committed,
    event_channel_acknowledgement=SimpleNamespace(
      channel_id="channel", event_count=3, event_digest="digest",
    ),
    events_evidence_status="complete",
    shutdown_window_expiry=expiry,
    process_reap=reap,
    terminal_writer=None,
    group_observation=None,
  )


def _assert_jobs_quiescence_fields(read: CompletionRead) -> None:
  """Every raw field api/jobs `_completion_fields` feeds `_run_quiescent`."""
  assert read.consistency == "current"
  assert read.unknown == []
  assert read.terminal is not None
  assert read.receipt is not None
  assert read.receipt["committed"] is True
  assert read.journal is not None
  assert read.journal["closed"] is True
  assert read.children is not None
  assert read.children["coverage"] == "current"
  assert set(read.children["state_counts"].values()) == {0}
  assert read.obligations is not None
  background = read.obligations["background"]
  assert background["blockers"] == []
  assert [background[name]["count"] for name in _BACKGROUND_COUNTS] == [0] * len(_BACKGROUND_COUNTS)
  session = read.obligations["session"]
  assert session["required_skill"]["enrolled"] is False
  assert session["closure"]["deferred"] is False
  assert session["receipt_persistence_uncertain"] is False
  assert read.durable is not None
  assert read.durable["pending_appends"] == 0
  assert read.durable["detach"] is not None
  assert read.pending_approval == {"count": 0, "refs": []}


def test_committed_child_facts_read_current_with_what_jobs_quiescence_reads(
  tmp_path: Path,
) -> None:
  runner = _finished_runner(tmp_path)
  completion = _received(runner)
  assert completion.status == "complete"
  assert completion.runners is not None
  [facts] = completion.runners

  snapshot = read_workflow_completion(
    _workflow_record(completion, committed=True),
    terminal_receipt=_TERMINAL_RECEIPT, pending_approval_refs=[],
  )

  _assert_jobs_quiescence_fields(snapshot)
  assert snapshot.source == "workflow"
  assert snapshot.journal == runner._log.completion_read()
  assert snapshot.durable == runner._agent_session_log.completion_read(runner_id=runner._runner_id)
  assert snapshot.children == facts.children
  assert snapshot.obligations == facts.obligations
  assert snapshot.terminal == _TERMINAL_RECEIPT
  assert snapshot.receipt == {
    "source": "autonomous_task_manifest", "value": _TERMINAL_RECEIPT, "committed": True,
  }
  assert "quiescent" not in snapshot.model_dump()


def test_gateway_approvals_and_child_unknowns_stay_in_the_committed_read() -> None:
  runner = _runner()
  runner._log.append({"type": "stream_complete", "terminal_disposition": "awaiting_approval"})
  refs = [{"tool_call_id": "tool-1", "approval_id": "approval-1"}]

  snapshot = read_workflow_completion(
    _workflow_record(_received(runner), committed=True),
    terminal_receipt=None, pending_approval_refs=refs,
  )

  assert snapshot.pending_approval == {"count": 1, "refs": refs}
  assert snapshot.journal is not None
  assert snapshot.journal["terminal"]["event"]["terminal_disposition"] == "awaiting_approval"
  assert snapshot.unknown == ["durable:not_configured"]
  assert snapshot.consistency == "unknown"
  assert snapshot.receipt is None


def test_pending_approvals_with_no_approval_store_read_unknown(
  tmp_path: Path,
) -> None:
  completion = _received(_finished_runner(tmp_path))

  committed = read_workflow_completion(
    _workflow_record(completion, committed=True),
    terminal_receipt=_TERMINAL_RECEIPT, pending_approval_refs=None,
  )
  withheld = read_workflow_completion(
    _workflow_record(completion, committed=False),
    terminal_receipt=_TERMINAL_RECEIPT, pending_approval_refs=None,
  )

  for snapshot in (committed, withheld):
    assert snapshot.pending_approval is None
    assert "pending_approval:unavailable" in snapshot.unknown
    assert snapshot.consistency == "unknown"


def test_child_facts_wait_for_the_committed_terminal_manifest(tmp_path: Path) -> None:
  snapshot = read_workflow_completion(
    _workflow_record(_received(_finished_runner(tmp_path)), committed=False),
    terminal_receipt=_TERMINAL_RECEIPT, pending_approval_refs=[],
  )

  assert snapshot.consistency == "unknown"
  assert snapshot.journal is None
  assert snapshot.children is None
  assert snapshot.obligations is None
  assert "terminal_manifest:uncommitted" in snapshot.unknown
  assert snapshot.receipt is not None
  assert snapshot.receipt["committed"] is False


def test_several_reported_runners_are_named_not_merged(tmp_path: Path) -> None:
  completion = _received(
    _finished_runner(tmp_path, "first"), _finished_runner(tmp_path, "second"),
  )
  assert completion.runners is not None
  assert len(completion.runners) == 2

  snapshot = read_workflow_completion(
    _workflow_record(completion, committed=True),
    terminal_receipt=_TERMINAL_RECEIPT, pending_approval_refs=[],
  )

  assert snapshot.consistency == "unknown"
  assert snapshot.journal is None
  assert "child_completion:runners:2" in snapshot.unknown


_WELL_FORMED_RUNNER = {
  "changed": False, "journal": None, "durable": None, "children": None,
  "obligations": {"background": None, "session": None}, "unknown": [],
}


@pytest.mark.parametrize(("terminal", "named"), [
  ({"type": "stream_complete"}, "child_completion:missing"),
  ({"type": "error", CHILD_COMPLETION_FIELD: None}, "child_completion:malformed"),
  (
    {"type": "stream_complete", CHILD_COMPLETION_FIELD: {
      "schema_version": 1, "status": "complete", "runners": None,
    }},
    "child_completion:malformed",
  ),
  (
    {"type": "stream_complete", CHILD_COMPLETION_FIELD: {
      "schema_version": 1, "status": "complete",
      "runners": [{**_WELL_FORMED_RUNNER, "changed": "false"}],
    }},
    "child_completion:malformed",
  ),
  (
    {"type": "stream_complete", CHILD_COMPLETION_FIELD: {
      "schema_version": 1, "status": "complete",
      "runners": [{**_WELL_FORMED_RUNNER, "quiescent": True}],
    }},
    "child_completion:malformed",
  ),
  (
    {"type": "stream_complete", CHILD_COMPLETION_FIELD: {
      "status": "complete", "runners": [_WELL_FORMED_RUNNER],
    }},
    "child_completion:malformed",
  ),
  (
    {"type": "stream_complete", CHILD_COMPLETION_FIELD: child_completion_exceeds_frame()},
    "child_completion:exceeds_frame",
  ),
])
def test_unusable_child_report_is_a_named_unknown_never_facts(
  terminal: dict[str, Any],
  named: str,
) -> None:
  received = dict(terminal)
  completion = take_child_completion(received)

  assert CHILD_COMPLETION_FIELD not in received
  assert completion.runners is None
  snapshot = read_workflow_completion(
    _workflow_record(completion, committed=True),
    terminal_receipt=_TERMINAL_RECEIPT, pending_approval_refs=[],
  )
  assert snapshot.consistency == "unknown"
  assert snapshot.journal is None
  assert snapshot.children is None
  assert snapshot.obligations is None
  assert snapshot.unknown[-1] == named


def test_an_expired_shutdown_window_reads_as_the_owners_evidence_never_child_facts() -> None:
  expiry = ShutdownWindowExpiry(schema_version=2, window_seconds=5.0)
  reap = ProcessReap(
    schema_version=3, child_exit_status=None, process_reaped=True, group_kill_confirmed=False,
    group_observation=None, unresolved_calls=[],
  )
  record = _workflow_record(None, committed=True, expiry=expiry, reap=reap)
  record.event_channel_acknowledgement = None
  snapshot = read_workflow_completion(
    record,
    terminal_receipt={"run_id": "run-1", "disposition": "cancelled", "exit_code": -9},
    pending_approval_refs=[],
  )

  assert snapshot.consistency == "unknown"
  assert snapshot.journal is None
  assert snapshot.children is None
  assert snapshot.obligations is None
  assert snapshot.durable is not None
  assert snapshot.durable["shutdown_window_expiry"] == {
    "source": "autonomous_registry", "schema_version": 2, "window_seconds": 5.0,
  }
  assert snapshot.durable["process_reap"] == {"source": "autonomous_registry", **reap.model_dump(mode="json")}
  assert snapshot.durable["event_channel_acknowledgement"] is None
  assert snapshot.unknown == [
    "runner:remote", "journal:unavailable", "children:unknown_epoch",
    "obligations:unavailable", "durable_detach:unavailable",
    "child_completion:shutdown_window_expired",
  ]


_KILLED_TERMINAL = {"run_id": "run-1", "disposition": "failed", "exit_code": -9}


def _reap(*, fenced: bool = True, reaped: bool = True, calls: list[UnresolvedCall] | None = None) -> ProcessReap:
  return ProcessReap(
    schema_version=3, child_exit_status=-9 if reaped else None, process_reaped=reaped,
    group_kill_confirmed=fenced, group_observation=None, unresolved_calls=[] if calls is None else calls,
  )


def _call(tool_name: str, *, risk: str = "side_effecting", approval: str = "not_gated") -> UnresolvedCall:
  return UnresolvedCall.model_validate({
    "tool_call_id": f"call_{tool_name}", "tool_name": tool_name, "tool_risk": risk,
    "approval": approval,
  })


def _read(reap: ProcessReap | None, *, committed: bool = True) -> CompletionRead:
  return read_workflow_completion(
    _workflow_record(None, committed=committed, reap=reap),
    terminal_receipt=_KILLED_TERMINAL, pending_approval_refs=[],
  )


def test_a_reaped_child_with_no_report_reads_what_the_reaper_proved() -> None:
  """The child died before reporting; the reaper saw it exit and its group kill land."""
  reap = _reap()
  snapshot = _read(reap)

  assert (snapshot.consistency, snapshot.unknown, snapshot.unknown_calls) == ("current", [], [])
  assert snapshot.journal == {
    "source": "autonomous_registry", "closed": True, "terminal": _KILLED_TERMINAL,
  }
  assert snapshot.children is not None
  assert (snapshot.children["coverage"], snapshot.children["live_count"]) == ("current", 0)
  assert snapshot.obligations == OBLIGATIONS_ENDED_WITH_REAPED_RUNNER
  assert snapshot.durable is not None
  assert snapshot.durable["detach"] == {"source": "autonomous_registry", "ended_by": "reaped_runner"}
  assert snapshot.durable["process_reap"] == {"source": "autonomous_registry", **reap.model_dump(mode="json")}


@pytest.mark.parametrize(("reap", "committed"), [
  # A run settled before the reaper recorded its observation: no backfill guess.
  (None, True),
  # The group kill was not confirmed: a process the child started may survive.
  (_reap(fenced=False), True),
  # The owned process was not seen to exit.
  (_reap(reaped=False), True),
  # The terminal manifest that would end the journal is not committed.
  (_reap(), False),
])
def test_a_reap_that_proves_less_leaves_the_childs_facts_unknown(
  reap: ProcessReap | None, committed: bool,
) -> None:
  snapshot = _read(reap, committed=committed)

  assert snapshot.consistency == "unknown"
  assert (snapshot.journal, snapshot.children, snapshot.obligations) == (None, None, None)
  assert snapshot.durable is not None and snapshot.durable["detach"] is None
  assert snapshot.unknown == [
    "runner:remote", "journal:unavailable", "children:unknown_epoch",
    "obligations:unavailable", "durable_detach:unavailable",
  ]


@pytest.mark.parametrize("call", [
  # A read has no outcome to be unknown about.
  _call("file_read", risk="read_only"),
  # Its approval row never let it run.
  _call("write_cells", approval="not_run"),
])
def test_an_interrupted_call_an_owners_record_decides_is_not_an_unknown_outcome(
  call: UnresolvedCall,
) -> None:
  snapshot = _read(_reap(calls=[call]))

  assert (snapshot.consistency, snapshot.unknown, snapshot.unknown_calls) == ("current", [], [])
  assert snapshot.children is not None
  assert (snapshot.children["coverage"], snapshot.children["live_count"]) == ("current", 0)


@pytest.mark.parametrize(("call", "fenced"), [
  # A local write, the group fence confirmed: nothing records what it did.
  (_call("fms_persist_business_model"), True),
  # The same with the fence not confirmed.
  (_call("fms_persist_business_model"), False),
  # Its approval row let it run: what it did is not recorded.
  (_call("write_cells", approval="let_run"), True),
  # The approval store could not be read.
  (_call("write_cells", approval="unavailable"), True),
])
def test_an_interrupted_call_no_owner_decides_is_an_unknown_outcome_naming_it(
  call: UnresolvedCall, fenced: bool,
) -> None:
  snapshot = _read(_reap(fenced=fenced, calls=[call]))

  assert snapshot.consistency == "unknown"
  assert snapshot.unknown_calls == [call]
  assert snapshot.children is None or snapshot.children["coverage"] != "current"


def test_an_unreadable_session_log_leaves_the_calls_and_children_unknown() -> None:
  reap = _reap().model_copy(update={"unresolved_calls": "unreadable"})
  snapshot = _read(reap)

  assert snapshot.consistency == "unknown"
  assert (snapshot.unknown, snapshot.unknown_calls) == (
    ["children:outside_owned_group", "session_log:unreadable"], [],
  )


def test_calls_classified_as_unknown_read_as_that_reason_not_an_unreadable_log() -> None:
  snapshot = _read(_reap().model_copy(update={"unresolved_calls": "calls_unclassified"}))

  assert snapshot.consistency == "unknown"
  assert (snapshot.unknown, snapshot.unknown_calls) == (
    ["children:outside_owned_group", "session_log:calls_unclassified"], [],
  )


def test_a_schema_1_reap_loads_with_its_unread_calls_as_an_unreadable_log() -> None:
  stored = {
    "schema_version": 1, "child_exit_status": -9, "process_reaped": True,
    "group_kill_confirmed": True, "unresolved_calls": None,
  }
  assert parse_stored_process_reap(stored) == ProcessReap(
    schema_version=3, child_exit_status=-9, process_reaped=True, group_kill_confirmed=True,
    group_observation=None, unresolved_calls="unreadable",
  )
  assert parse_stored_process_reap({**stored, "unresolved_calls": []}).unresolved_calls == []
  with pytest.raises(ValidationError):
    parse_stored_process_reap({**stored, "schema_version": 2, "unresolved_calls": None})


def test_a_schema_2_reap_loads_with_no_group_observation_and_a_schema_3_reap_as_stored() -> None:
  stored = {
    "schema_version": 2, "child_exit_status": 0, "process_reaped": True,
    "group_kill_confirmed": False, "unresolved_calls": [],
  }
  loaded = parse_stored_process_reap(stored)
  assert loaded == ProcessReap(
    schema_version=3, child_exit_status=0, process_reaped=True, group_kill_confirmed=False,
    group_observation=None, unresolved_calls=[],
  )
  assert parse_stored_process_reap({**stored, "unresolved_calls": "unreadable"}).unresolved_calls == "unreadable"
  observed = {**stored, "schema_version": 3, "group_observation": "observed_empty"}
  assert parse_stored_process_reap(observed).group_observation == "observed_empty"
  assert parse_stored_process_reap({**observed, "group_observation": None}).group_observation is None


@pytest.mark.parametrize("stored", [
  {"schema_version": 4, "child_exit_status": 0, "process_reaped": True, "group_kill_confirmed": False,
   "group_observation": None, "unresolved_calls": []},
  {"schema_version": 3, "child_exit_status": 0, "process_reaped": True, "group_kill_confirmed": False,
   "group_observation": "observed_reboot", "unresolved_calls": []},
  {"schema_version": 3, "child_exit_status": 0, "process_reaped": True, "group_kill_confirmed": False,
   "unresolved_calls": []},
  {"schema_version": 2, "child_exit_status": 0, "process_reaped": True, "group_kill_confirmed": False,
   "group_observation": None, "unresolved_calls": []},
  {"child_exit_status": 0, "process_reaped": True, "group_kill_confirmed": False, "unresolved_calls": []},
  None,
], ids=[
  "unknown-schema", "reboot-is-not-a-reap-observation", "schema-3-without-observation",
  "schema-2-with-observation", "no-schema", "null",
])
def test_a_stored_reap_off_the_known_schemas_is_refused(stored: object) -> None:
  with pytest.raises(ValidationError):
    parse_stored_process_reap(stored)


def test_a_schema_1_expiry_loads_as_the_expiry_and_the_reap_it_carried() -> None:
  """The shape stored before the reap observation was lifted out (22cb58aae7)."""
  stored = {
    "schema_version": 1, "window_seconds": 5.0, "process_reaped": True, "group_kill_confirmed": False,
  }
  expiry, reap = parse_stored_shutdown_window_expiry(stored)

  assert expiry == ShutdownWindowExpiry(schema_version=2, window_seconds=5.0)
  assert reap == ProcessReap(
    schema_version=3, child_exit_status=None, process_reaped=True, group_kill_confirmed=False,
    group_observation=None, unresolved_calls="unreadable",
  )
  unsettled = {**stored, "process_reaped": None, "group_kill_confirmed": None}
  assert parse_stored_shutdown_window_expiry(unsettled) == (expiry, None)
  with pytest.raises(ValidationError):
    parse_stored_shutdown_window_expiry({**stored, "extra": 1})


def test_control_chat_response_exposes_native_snapshot() -> None:
  from agent_gateway.control_plane.runs_helpers import _chat_run_from_session

  runner = _runner()
  entry = runner._task_registry.register("background_agent", task_id="idle-child")
  entry.state = TaskState.IDLE
  session = GatewaySession(
    session_id="chat-1", api_key_hash="test", created_at=1, expires_at=2,
    user_id="owner-1", owner_user_id="owner-1",
  )
  res = session.reserve_turn("chat")
  assert isinstance(res, SlotReservedOutcome)
  session.attach_turn(
    res.claim,
    SessionStream(
      event_log=runner._log, runner_task=None, runtime_owner=runner,
    ),
  )

  response = _chat_run_from_session(session)

  assert response.completion is not None
  assert response.completion.source == "chat"
  assert response.completion.children == runner._task_registry.completion_read()
  assert response.completion.journal == runner._log.completion_read()
  assert response.completion.obligations is not None
  native, _ = runner.background_completion_read()
  assert response.completion.obligations["background"] == native


def test_chat_pending_approval_change_marks_composition_changed(monkeypatch: pytest.MonkeyPatch) -> None:
  runner = _runner()
  turn = SessionStream(
    event_log=runner._log, runner_task=None, runtime_owner=runner,
  )
  session = SimpleNamespace(
    pending_tools={}, active_turn=turn, last_completed_turn=None,
    replayable_turn=lambda: turn,
  )
  original = runner.session_completion_read

  def changing_read() -> dict[str, Any]:
    session.pending_tools["approval-1"] = {
      "status": "approval_pending", "approval_id": "approval-1",
      "tool_call_id": "tool-1",
    }
    return original()

  monkeypatch.setattr(runner, "session_completion_read", changing_read)
  snapshot = read_chat_completion(session)
  assert snapshot.consistency == "changed"
  assert snapshot.pending_approval == {"count": 0, "refs": []}


# --- the unresolved calls come from the run owner's call rows -----------------------


def _store_with_run(tmp_path: Path) -> AutonomousRunStore:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  assert store.insert({"task_id": "bg_1", "control_run_id": "run-1", "state": "running"})
  return store


def _report(
  store: AutonomousRunStore, call_seq: int, tool_call_id: str, tool_name: str, tool_risk: str,
  *, approval_id: str | None = None,
) -> None:
  assert store.record_call_intent(
    control_run_id="run-1", call_seq=call_seq, tool_call_id=tool_call_id,
    tool_name=tool_name, tool_risk=tool_risk, intent_at=100.0 + call_seq,
  )
  if approval_id is not None:
    assert store.record_call_parked(control_run_id="run-1", call_seq=call_seq, approval_id=approval_id)


def _read_calls(store: AutonomousRunStore, answers: dict[str, str] | None = None) -> Any:
  """The reap's read, its approval answered by the approval id the call's row names."""

  async def approval_of(call: StoredCall) -> Any:
    return "not_gated" if call.approval_id is None else (answers or {})[call.approval_id]

  return asyncio.run(read_unresolved_calls(store, "run-1", approval_of))


def test_rows_with_no_outcome_are_the_unresolved_calls_each_with_its_stored_risk_and_approval(tmp_path: Path) -> None:
  store = _store_with_run(tmp_path)
  _report(store, 1, "call-read", "file_read", "read_only")
  _report(store, 2, "call-write", "run_bash", "side_effecting", approval_id="appr-1")
  _report(store, 3, "call-done", "file_write", "side_effecting")
  assert store.record_call_outcome(control_run_id="run-1", call_seq=3, outcome="completed", outcome_at=200.0)

  calls = _read_calls(store, {"appr-1": "let_run"})

  assert calls == [
    UnresolvedCall(tool_call_id="call-read", tool_name="file_read", tool_risk="read_only", approval="not_gated"),
    UnresolvedCall(tool_call_id="call-write", tool_name="run_bash", tool_risk="side_effecting", approval="let_run"),
  ]


def test_two_unresolved_calls_with_one_provider_id_are_both_named_and_answered_from_their_own_rows(tmp_path: Path) -> None:
  store = _store_with_run(tmp_path)
  _report(store, 1, "call_0", "run_bash", "side_effecting", approval_id="appr-1")
  _report(store, 2, "call_0", "run_bash", "side_effecting")

  calls = _read_calls(store, {"appr-1": "not_run"})

  assert [(call.tool_call_id, call.approval) for call in calls] == [("call_0", "not_run"), ("call_0", "not_gated")]


def test_a_run_that_reported_no_call_has_no_unresolved_calls(tmp_path: Path) -> None:
  assert _read_calls(_store_with_run(tmp_path)) == []


def test_a_store_that_cannot_be_read_gives_unreadable_not_an_exception(tmp_path: Path) -> None:
  store = _store_with_run(tmp_path)
  _report(store, 1, "call-write", "run_bash", "side_effecting")
  connection = sqlite3.connect(store.path, isolation_level=None)
  try:
    connection.execute("DROP TABLE autonomous_calls")
  finally:
    connection.close()

  assert _read_calls(store) == "unreadable"
