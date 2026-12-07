"""A run's terminal record is written by the rehydrating owner only on an observation, and names its writer.

Every test drives the real ``AutonomousRegistry`` over one store, restarting it by building another
over the same log directory; the probe of a recorded process group and the host's boot identity are
the two things replaced.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import pytest

from agent_gateway import autonomous_runner
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.approval_store import RUN_CANCELLED_REASON
from agent_gateway.autonomous_run_store import AutonomousRunStore
from agent_gateway.autonomous_runner_start import ResumeEpochIntegrityFault
from agent_gateway.autonomous_runner_state import _REHYDRATION_INTERRUPTED_ERROR
from agent_gateway.completion_reads import CompletionRead, HandedEpochFacts, read_workflow_completion

from .control_plane.manifest_helpers import read_run_manifest, remove_run_manifest, run_store, write_v6_manifest

_TASK_ID = "bg_0"
_RECEIPT = {"run_id": _TASK_ID, "disposition": "interrupted", "exit_code": None}
_BOOT = "boot-now"
_GROUP = 4242


class _Group:
  """The probe of a recorded process group: records each call, answers as told."""

  def __init__(self) -> None:
    self.calls: list[tuple[int, int]] = []
    self.answers: list[Callable[[], None]] = []

  def answer(self, *answers: Callable[[], None]) -> None:
    """The next calls answer in order; the last answer repeats."""
    self.answers = list(answers)

  def __call__(self, group: int, signal_number: int) -> None:
    self.calls.append((group, signal_number))
    if not self.answers:
      raise AssertionError("no probe was expected")
    index = min(len(self.calls), len(self.answers)) - 1
    self.answers[index]()


def _gone() -> None:
  raise ProcessLookupError(errno.ESRCH, "no such process")


def _alive() -> None:
  return None


def _not_permitted() -> None:
  raise PermissionError(errno.EPERM, "not permitted")


def _probe_failed() -> None:
  raise OSError(errno.EIO, "i/o error")


@pytest.fixture
def group(monkeypatch: pytest.MonkeyPatch) -> _Group:
  probe = _Group()
  monkeypatch.setattr(autonomous_runner, "_signal_process_group", probe)
  monkeypatch.setattr(autonomous_runner, "host_boot_id", lambda: _BOOT)
  monkeypatch.setattr(autonomous_runner, "_GROUP_REPROBE_INTERVAL_SEC", 0.0)
  return probe


def _running(tmp_path: Path, **overrides: Any) -> None:
  fields: dict[str, Any] = {"state": "running", "exit_code": None, "completed_at": None, "error": None}
  write_v6_manifest(tmp_path, _TASK_ID, **{**fields, **overrides})


def _recorded_group(tmp_path: Path, *, boot: str = _BOOT) -> None:
  _running(tmp_path, process_group_id=_GROUP, process_group_pid=_GROUP, host_boot_id=boot)


def _restart(tmp_path: Path) -> AutonomousRegistry:
  return AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path)


def _completion(registry: AutonomousRegistry) -> CompletionRead:
  read = read_workflow_completion(
    registry._tasks[_TASK_ID], terminal_receipt=_RECEIPT, pending_approval_refs=[],
  )
  assert read.facts is not None
  return read


def _states(read: CompletionRead) -> tuple[str, ...]:
  facts = read.facts
  assert facts is not None
  return (
    facts.receipt.state, facts.journal.state, facts.journal.basis, facts.children.state, facts.children.basis,
    facts.children.outside_group, facts.obligations.state, facts.obligations.basis,
    facts.detach.state, facts.detach.basis,
  )


_NOTHING_OBSERVED = (
  "missing", "unknown", "none", "unknown", "none", "unknown", "unknown", "none", "not_seen", "none",
)


def _observed(basis: str, *, children: str, outside: str) -> tuple[str, ...]:
  return (
    "recorded", "closed", basis, children, basis, outside, "ended_with_runner", basis, "ended_by_reap", basis,
  )


# --- the second restart ---------------------------------------------------------------------


def test_a_run_no_owner_observed_gone_reads_no_receipt_after_a_second_restart(tmp_path: Path) -> None:
  # No group was recorded, so nothing can be observed: the first restart writes no record, and the
  # second must not read the first's rewrite of the run's state as one.
  _running(tmp_path)

  first = _completion(_restart(tmp_path))
  second = _completion(_restart(tmp_path))

  for read in (first, second):
    assert read.receipt is not None and read.receipt["committed"] is False
    assert _states(read) == _NOTHING_OBSERVED
    assert read.facts is not None and read.facts.receipt.written_by is None
  assert read_run_manifest(tmp_path, _TASK_ID)["state"] == "running"


def _rewritten(tmp_path: Path, **overrides: Any) -> None:
  """The row an earlier rehydrate rewrote: interrupted, the rehydration error, no reap, no writer."""
  write_v6_manifest(
    tmp_path, _TASK_ID, state="interrupted", error=_REHYDRATION_INTERRUPTED_ERROR, exit_code=None, **overrides,
  )


def test_a_rewritten_row_with_nothing_observed_reads_no_receipt(tmp_path: Path) -> None:
  _rewritten(tmp_path)

  first = _completion(_restart(tmp_path))
  second = _completion(_restart(tmp_path))

  for read in (first, second):
    assert read.receipt is not None and read.receipt["committed"] is False
    assert _states(read) == _NOTHING_OBSERVED
  assert read_run_manifest(tmp_path, _TASK_ID).get("terminal_writer") is None


def test_a_rewritten_row_on_another_boot_is_committed_by_the_rehydrating_owner(
  tmp_path: Path, group: _Group,
) -> None:
  _rewritten(tmp_path, process_group_id=_GROUP, process_group_pid=_GROUP, host_boot_id="boot-before")

  first = _completion(_restart(tmp_path))
  second = _completion(_restart(tmp_path))

  for read in (first, second):
    assert _states(read) == _observed("observed_reboot", children="none_live", outside="none")
    assert read.facts is not None and read.facts.receipt.written_by == "owner_rehydrate"
  assert group.calls == []
  row = read_run_manifest(tmp_path, _TASK_ID)
  assert (row["terminal_writer"], row["group_observation"]) == ("owner_rehydrate", "observed_reboot")


def test_a_rewritten_row_whose_group_is_alive_is_committed_by_the_restart_that_finds_it_gone(
  tmp_path: Path, group: _Group,
) -> None:
  _rewritten(tmp_path, process_group_id=_GROUP, process_group_pid=_GROUP, host_boot_id=_BOOT)
  group.answer(_alive)

  assert _states(_completion(_restart(tmp_path))) == _NOTHING_OBSERVED
  assert group.calls == [(_GROUP, 0)] * autonomous_runner._GROUP_REPROBE_TRIES

  group.calls.clear()
  group.answer(_gone)
  later = _completion(_restart(tmp_path))
  assert _states(later) == _observed("observed_empty", children="unknown", outside="unknown")
  assert later.facts is not None and later.facts.receipt.written_by == "owner_rehydrate"
  assert group.calls == [(_GROUP, 0)]


def test_an_interrupted_run_another_path_wrote_still_reads_its_unnamed_record(tmp_path: Path) -> None:
  write_v6_manifest(tmp_path, _TASK_ID, state="interrupted", error="child stopped itself", exit_code=0)

  read = _completion(_restart(tmp_path))

  assert read.facts is not None
  assert (read.facts.receipt.state, read.facts.receipt.written_by) == ("recorded", "not_named")


# --- the observation -------------------------------------------------------------------------


def test_a_recorded_group_that_is_gone_gives_a_record_the_rehydrating_owner_names(
  tmp_path: Path, group: _Group,
) -> None:
  _recorded_group(tmp_path)
  group.answer(_gone)

  first = _completion(_restart(tmp_path))

  assert _states(first) == _observed("observed_empty", children="unknown", outside="unknown")
  assert first.facts is not None and first.facts.receipt.written_by == "owner_rehydrate"
  assert group.calls == [(_GROUP, 0)]
  row = read_run_manifest(tmp_path, _TASK_ID)
  assert (row["state"], row["terminal_writer"], row["group_observation"]) == (
    "interrupted", "owner_rehydrate", "observed_empty",
  )

  # The second restart reads the same record, by who wrote it and on what basis, and probes nothing.
  group.answer()
  second = _completion(_restart(tmp_path))
  assert _states(second) == _states(first)
  assert second.facts is not None and second.facts.receipt.written_by == "owner_rehydrate"
  assert group.calls == [(_GROUP, 0)]


def test_a_boot_that_is_not_the_recorded_one_gives_the_record_without_a_probe(
  tmp_path: Path, group: _Group,
) -> None:
  _recorded_group(tmp_path, boot="boot-before")

  first = _completion(_restart(tmp_path))
  second = _completion(_restart(tmp_path))

  # A reboot ends every process of the old boot: the child outside the group is answered too.
  for read in (first, second):
    assert _states(read) == _observed("observed_reboot", children="none_live", outside="none")
    assert read.facts is not None and read.facts.receipt.written_by == "owner_rehydrate"
  assert group.calls == []
  assert read_run_manifest(tmp_path, _TASK_ID)["group_observation"] == "observed_reboot"


@pytest.mark.parametrize("answer", [_alive, _not_permitted])
def test_a_group_that_may_be_alive_gives_no_record_until_a_later_restart_finds_it_gone(
  tmp_path: Path, group: _Group, answer: Callable[[], None],
) -> None:
  _recorded_group(tmp_path)
  group.answer(answer)

  first = _completion(_restart(tmp_path))

  assert _states(first) == _NOTHING_OBSERVED
  assert first.receipt is not None and first.receipt["committed"] is False
  # Bounded, and signal 0 only: nothing is sent to the group.
  assert group.calls == [(_GROUP, 0)] * autonomous_runner._GROUP_REPROBE_TRIES
  assert read_run_manifest(tmp_path, _TASK_ID)["state"] == "running"

  # A second restart that again finds it alive still writes nothing.
  assert _states(_completion(_restart(tmp_path))) == _NOTHING_OBSERVED
  assert read_run_manifest(tmp_path, _TASK_ID)["state"] == "running"

  group.calls.clear()
  group.answer(_gone)
  later = _completion(_restart(tmp_path))
  assert _states(later) == _observed("observed_empty", children="unknown", outside="unknown")
  assert later.facts is not None and later.facts.receipt.written_by == "owner_rehydrate"
  assert group.calls == [(_GROUP, 0)]


def test_a_group_that_answers_gone_on_a_later_try_is_observed_gone(tmp_path: Path, group: _Group) -> None:
  _recorded_group(tmp_path)
  group.answer(_not_permitted, _alive, _gone)

  read = _completion(_restart(tmp_path))

  assert _states(read) == _observed("observed_empty", children="unknown", outside="unknown")
  assert group.calls == [(_GROUP, 0)] * 3


def test_a_probe_that_fails_observes_nothing(tmp_path: Path, group: _Group) -> None:
  _recorded_group(tmp_path)
  group.answer(_probe_failed)

  read = _completion(_restart(tmp_path))

  assert _states(read) == _NOTHING_OBSERVED
  assert group.calls == [(_GROUP, 0)]
  assert read_run_manifest(tmp_path, _TASK_ID)["state"] == "running"


def test_a_boot_identity_this_host_cannot_read_leaves_the_probe_to_decide(
  tmp_path: Path, group: _Group, monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setattr(autonomous_runner, "host_boot_id", lambda: None)
  _recorded_group(tmp_path, boot="boot-before")
  group.answer(_alive)

  read = _completion(_restart(tmp_path))

  assert _states(read) == _NOTHING_OBSERVED
  assert group.calls == [(_GROUP, 0)] * autonomous_runner._GROUP_REPROBE_TRIES


# --- who wrote a terminal record ----------------------------------------------------------------


def test_the_live_owners_terminal_commit_names_its_writer_without_a_reap(tmp_path: Path) -> None:
  write_v6_manifest(tmp_path, _TASK_ID, state="completed", exit_code=0)
  registry = _restart(tmp_path)
  record = registry._tasks[_TASK_ID]
  record.state = "failed"
  record.error = "reaper failed"

  assert registry._commit_terminal_manifest_or_fence(record)

  assert record.process_reap is None
  assert read_run_manifest(tmp_path, _TASK_ID)["terminal_writer"] == "owner_reap"
  restarted = _completion(_restart(tmp_path))
  assert restarted.facts is not None
  assert (restarted.facts.receipt.state, restarted.facts.receipt.written_by) == ("recorded", "owner_reap")


def test_a_run_the_childs_terminal_events_settle_is_written_by_the_rehydrating_owner(
  tmp_path: Path, group: _Group,
) -> None:
  _running(tmp_path, exit_code=0)
  (tmp_path / f"{_TASK_ID}.events.jsonl").write_text(
    json.dumps({"type": "stream_complete", "terminal_disposition": "completed", "ts": 7}) + "\n",
    encoding="utf-8",
  )

  read = _completion(_restart(tmp_path))

  assert read.facts is not None
  assert (read.facts.receipt.state, read.facts.receipt.written_by) == ("recorded", "owner_rehydrate")
  assert read_run_manifest(tmp_path, _TASK_ID)["state"] == "completed"
  assert group.calls == []


def _settled_by_events(tmp_path: Path) -> None:
  _running(tmp_path, exit_code=0)
  (tmp_path / f"{_TASK_ID}.events.jsonl").write_text(
    json.dumps({"type": "stream_complete", "terminal_disposition": "completed", "ts": 7}) + "\n",
    encoding="utf-8",
  )


def _write_fails(monkeypatch: pytest.MonkeyPatch) -> None:
  def update(self: AutonomousRunStore, payload: Mapping[str, Any]) -> bool:
    return False

  monkeypatch.setattr(AutonomousRunStore, "update", update)


def test_a_settled_run_whose_terminal_record_was_not_written_reads_no_receipt(
  tmp_path: Path, group: _Group, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
  _settled_by_events(tmp_path)
  _write_fails(monkeypatch)

  with caplog.at_level(logging.WARNING):
    read = _completion(_restart(tmp_path))

  assert read.facts is not None
  assert (read.facts.receipt.state, read.facts.receipt.written_by) == ("missing", None)
  assert read_run_manifest(tmp_path, _TASK_ID)["state"] == "running"
  # The reason is stated, not only the missing receipt.
  assert any("terminal record was not written" in message for message in caplog.messages)


@pytest.mark.parametrize("write_succeeds", [False, True], ids=["write-fails", "write-succeeds"])
def test_a_parked_run_denied_as_cancelled_reads_a_receipt_only_if_its_terminal_record_was_written(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, write_succeeds: bool,
) -> None:
  write_v6_manifest(
    tmp_path, _TASK_ID, state="awaiting_approval",
    approval_continuation={"approval_id": "approval-1"},
  )
  registry = _restart(tmp_path)
  record = registry._tasks[_TASK_ID]
  assert record.state == "awaiting_approval"
  assert record.terminal_manifest_committed is True
  stored = read_run_manifest(tmp_path, _TASK_ID)
  denied = SimpleNamespace(state="denied", decision_reason=RUN_CANCELLED_REASON)

  def reconcile(
    approval_id: str, *, expected_tool_call_id: str | None = None,
    expected_user_id: str, expected_request_id: str, expected_run_id: str,
    expected_session_id: str, expected_channel: str | None, run_cancelled: bool,
  ) -> SimpleNamespace:
    return denied

  monkeypatch.setattr(
    registry, "_approval_store", SimpleNamespace(reconcile_cancelled_parked_approval_sync=reconcile),
  )
  if not write_succeeds:
    _write_fails(monkeypatch)

  with caplog.at_level(logging.WARNING):
    registry._reconcile_cancelled_parked_approvals()

  read = _completion(registry)
  assert read.facts is not None
  expected_receipt = ("recorded", "owner_rehydrate") if write_succeeds else ("missing", None)
  assert (read.facts.receipt.state, read.facts.receipt.written_by) == expected_receipt
  assert record.state == "killed"
  if write_succeeds:
    written = read_run_manifest(tmp_path, _TASK_ID)
    assert written["state"] == "killed"
    assert written["terminal_writer"] == "owner_rehydrate"
  else:
    assert read_run_manifest(tmp_path, _TASK_ID) == stored
  # A failed write states its reason; a written record states none.
  assert any("terminal record was not written" in message for message in caplog.messages) is not write_succeeds


@pytest.mark.parametrize("field", ["terminal_writer", "group_observation"])
def test_a_row_naming_an_unknown_writer_or_observation_is_declined(tmp_path: Path, field: str) -> None:
  write_v6_manifest(tmp_path, _TASK_ID, **{field: "not_a_writer_or_observation"})

  assert _TASK_ID not in _restart(tmp_path)._tasks


# --- resume admission by epoch -------------------------------------------------------------------


def _handed(epoch: int, *, fence: bool) -> HandedEpochFacts:
  return HandedEpochFacts(
    writer_epoch=epoch, took_over="termination_proven", predecessor_released=True, fence=fence,
    predecessor_bound=None,
  )


def _resumable(
  tmp_path: Path, group: _Group, *, run_epoch: int | None, handed: HandedEpochFacts | None,
  boot: str = _BOOT, answer: Callable[[], None] = _alive,
) -> AutonomousRegistry:
  """A restarted registry holding the run, stamped with ``run_epoch``; the probe has seen nothing yet."""
  _recorded_group(tmp_path, boot=boot)
  group.answer(answer)
  registry = AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path, handed_epoch=handed)
  registry._tasks[_TASK_ID].writer_epoch = run_epoch
  group.calls.clear()
  return registry


def test_a_current_epoch_resume_is_admitted_when_the_recorded_group_is_gone(tmp_path: Path, group: _Group) -> None:
  registry = _resumable(tmp_path, group, run_epoch=None, handed=None, answer=_gone)

  registry._require_resume_admission(registry._tasks[_TASK_ID])

  assert group.calls == [(_GROUP, 0)]


def test_a_current_epoch_resume_with_a_handed_epoch_is_admitted_when_the_group_is_gone(
  tmp_path: Path, group: _Group,
) -> None:
  registry = _resumable(tmp_path, group, run_epoch=3, handed=_handed(3, fence=True), answer=_gone)

  registry._require_resume_admission(registry._tasks[_TASK_ID])

  assert group.calls == [(_GROUP, 0)]


def test_a_current_epoch_resume_is_refused_while_the_recorded_group_answers_alive(
  tmp_path: Path, group: _Group,
) -> None:
  registry = _resumable(tmp_path, group, run_epoch=None, handed=None, answer=_alive)

  with pytest.raises(RuntimeError, match="not observed gone"):
    registry._require_resume_admission(registry._tasks[_TASK_ID])

  assert group.calls == [(_GROUP, 0)] * autonomous_runner._GROUP_REPROBE_TRIES


def test_a_current_epoch_resume_is_admitted_on_another_boot_without_a_probe(tmp_path: Path, group: _Group) -> None:
  registry = _resumable(tmp_path, group, run_epoch=None, handed=None, boot="boot-before")

  registry._require_resume_admission(registry._tasks[_TASK_ID])

  assert group.calls == []


def test_a_resume_of_a_run_that_recorded_no_process_is_admitted_on_the_released_lease_alone(
  tmp_path: Path, group: _Group,
) -> None:
  _running(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path)

  registry._require_resume_admission(registry._tasks[_TASK_ID])

  assert group.calls == []


@pytest.mark.parametrize(("group_id", "group_pid"), [(_GROUP, None), (None, _GROUP)], ids=["group_only", "pid_only"])
def test_a_resume_of_a_run_that_recorded_a_group_without_its_pid_or_the_reverse_is_refused(
  tmp_path: Path, group: _Group, group_id: int | None, group_pid: int | None,
) -> None:
  _running(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path)
  record = registry._tasks[_TASK_ID]
  record.process_group_id, record.process_group_pid = group_id, group_pid

  with pytest.raises(RuntimeError, match="disagree"):
    registry._require_resume_admission(record)

  assert group.calls == []


def test_a_held_lease_refuses_a_resume_before_any_probe(tmp_path: Path, group: _Group) -> None:
  registry = _resumable(tmp_path, group, run_epoch=None, handed=None, answer=_gone)
  record = registry._tasks[_TASK_ID]
  fd = os.open(record.owner_lease_path, os.O_RDWR)
  try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with pytest.raises(RuntimeError, match="owner cleanup is still active"):
      registry._require_resume_admission(record)
  finally:
    os.close(fd)

  assert group.calls == []


def test_an_earlier_epoch_resume_with_the_fence_handed_is_admitted_with_no_lease_file_and_no_probe(
  tmp_path: Path, group: _Group,
) -> None:
  registry = _resumable(tmp_path, group, run_epoch=2, handed=_handed(3, fence=True))
  record = registry._tasks[_TASK_ID]
  Path(record.owner_lease_path).unlink()

  registry._require_resume_admission(record)

  assert group.calls == []


def test_an_earlier_epoch_resume_with_no_fence_is_refused_while_the_group_answers_alive(
  tmp_path: Path, group: _Group,
) -> None:
  registry = _resumable(tmp_path, group, run_epoch=2, handed=_handed(3, fence=False), answer=_alive)

  with pytest.raises(RuntimeError, match="not observed gone"):
    registry._require_resume_admission(registry._tasks[_TASK_ID])

  assert group.calls == [(_GROUP, 0)] * autonomous_runner._GROUP_REPROBE_TRIES


def test_an_earlier_epoch_resume_with_no_fence_is_admitted_when_the_group_is_gone(
  tmp_path: Path, group: _Group,
) -> None:
  registry = _resumable(tmp_path, group, run_epoch=2, handed=_handed(3, fence=False), answer=_gone)

  registry._require_resume_admission(registry._tasks[_TASK_ID])

  assert group.calls == [(_GROUP, 0)]


@pytest.mark.parametrize(
  ("run_epoch", "handed"),
  [(4, _handed(3, fence=True)), (None, _handed(3, fence=False)), (2, None)],
  ids=["run_after_handed", "run_unstamped_handed_present", "run_stamped_nothing_handed"],
)
def test_a_run_epoch_the_handed_epoch_cannot_have_followed_is_an_integrity_fault(
  tmp_path: Path, group: _Group, run_epoch: int | None, handed: HandedEpochFacts | None,
) -> None:
  registry = _resumable(tmp_path, group, run_epoch=run_epoch, handed=handed, answer=_gone)

  with pytest.raises(ResumeEpochIntegrityFault) as raised:
    registry._require_resume_admission(registry._tasks[_TASK_ID])

  assert raised.value.next_call == {"method": "GET", "path": f"/control/runs/{_TASK_ID}"}
  assert group.calls == []


def _running_at_epoch(tmp_path: Path, epoch: int) -> None:
  """The run's row as its launching owner inserted it on this disk: stamped ``epoch``, won ``first``."""
  _recorded_group(tmp_path)
  manifest = read_run_manifest(tmp_path, _TASK_ID)
  remove_run_manifest(tmp_path, _TASK_ID)
  assert run_store(tmp_path).insert(manifest, writer_epoch=epoch, took_over="first")


def test_local_stop_clears_first_epoch_children_and_survives_restart(tmp_path: Path, group: _Group) -> None:
  _running_at_epoch(tmp_path, 3)
  group.answer(_gone)
  handed = HandedEpochFacts(
    writer_epoch=4, took_over="termination_proven", predecessor_released=True, fence=False,
    predecessor_bound=None, placement="local", predecessor_stopped_generation=3,
  )
  registry = AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path, handed_epoch=handed)
  first = _completion(registry)
  assert first.facts is not None
  assert first.facts.children.model_dump() == {
    "state": "none_live", "basis": "observed_local_stop", "outside_group": "none", "bound": None,
  }
  assert first.children is not None and first.children["coverage"] == "current"
  assert registry._tasks[_TASK_ID].took_over == "first"
  row = read_run_manifest(tmp_path, _TASK_ID)
  assert (row["successor_placement"], row["successor_took_over"], row["predecessor_stopped_generation"]) == (
    "local", "termination_proven", 3,
  )
  group.answer()
  assert _completion(_restart(tmp_path)).facts == first.facts


@pytest.mark.parametrize("changes", [
  {"predecessor_stopped_generation": None},
  {"predecessor_stopped_generation": 2},
  {"placement": "agentcore"},
  {"took_over": "expired"},
  {"took_over": "first"},
])
def test_local_stop_requires_every_handed_condition(
  tmp_path: Path, group: _Group, changes: dict[str, Any],
) -> None:
  _running_at_epoch(tmp_path, 3)
  group.answer(_gone)
  handed = HandedEpochFacts.model_validate({
    "writer_epoch": 4, "took_over": "termination_proven", "predecessor_released": True,
    "fence": False, "predecessor_bound": None, "placement": "local",
    "predecessor_stopped_generation": 3, **changes,
  })
  read = _completion(AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path, handed_epoch=handed))
  assert read.facts is not None
  assert read.facts.children.state == "unknown"
  assert read.facts.children.outside_group == "unknown"


def test_local_stop_without_empty_group_observation_stays_unknown(tmp_path: Path, group: _Group) -> None:
  _running_at_epoch(tmp_path, 3)
  group.answer(_alive)
  handed = HandedEpochFacts(
    writer_epoch=4, took_over="termination_proven", predecessor_released=True, fence=False,
    predecessor_bound=None, placement="local", predecessor_stopped_generation=3,
  )
  read = _completion(AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path, handed_epoch=handed))
  assert read.facts is not None
  assert read.facts.children.state == "unknown"
  assert read.facts.children.outside_group == "unknown"


@pytest.mark.parametrize(("field", "value"), [
  ("successor_placement", True), ("successor_placement", "hosted"),
  ("successor_took_over", 3), ("successor_took_over", "stopped"),
  ("predecessor_stopped_generation", "3"), ("predecessor_stopped_generation", True),
  ("predecessor_stopped_generation", 0),
])
def test_malformed_local_stop_manifest_field_is_declined_by_name(
  tmp_path: Path, field: str, value: Any, caplog: pytest.LogCaptureFixture,
) -> None:
  write_v6_manifest(tmp_path, _TASK_ID, **{field: value})
  registry = _restart(tmp_path)
  assert _TASK_ID not in registry._tasks
  assert any(f"invalid {field}" in message for message in caplog.messages)


def test_manifest_without_local_stop_fields_loads_none(tmp_path: Path) -> None:
  write_v6_manifest(tmp_path, _TASK_ID)
  record = _restart(tmp_path)._tasks[_TASK_ID]
  assert record.successor_placement is None
  assert record.successor_took_over is None
  assert record.predecessor_stopped_generation is None
