"""A successor states only the handed fence; the stored bound clears only on the edge's own clock."""
from __future__ import annotations

import errno
import time
from pathlib import Path
from typing import Any, Mapping

import pytest

from hank_model_transport.user_runtime_credentials import PredecessorInstance

from agent_gateway import autonomous_runner
from agent_gateway.autonomous_run_store import AutonomousRunStore
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_state import AutonomousTask, _REHYDRATION_INTERRUPTED_ERROR
from agent_gateway import completion_reads
from agent_gateway.completion_reads import (
  CompletionRead, EdgeClock, HandedEpochFacts, LifetimeBound, handed_epoch_from_bundle, read_workflow_completion,
)
from agent_gateway.runtime_placement import RUNTIME_SESSION_ID_ENV

from .control_plane.manifest_helpers import read_run_manifest, run_store, store_run_manifest, write_v6_manifest
from .test_handed_epoch import _bundle

_TASK_ID = "bg_0"
_GROUP = 4242
_BOUND = LifetimeBound(instance_seen_at=100.0, lifetime_cap_seconds=60, passes_at=175.0)
_RECEIPT = {"run_id": _TASK_ID, "disposition": "interrupted", "exit_code": None}
# The predecessor ends, on the edge's clock, by at most 100.0 + 0.5 + 60 + 15 = 175.5. The edge's
# clock is at least 150.0 + (monotonic - 5000.0) - 0.25 on boot-a, so the bound has passed at 5025.75.
_EVIDENCED = LifetimeBound(instance_seen_at=100.0, lifetime_cap_seconds=60, passes_at=175.0, instance_seen_maxerror_s=0.5)
_CLOCK = EdgeClock(
  edge_sent_at=150.0, edge_sent_maxerror_s=0.25, received_monotonic=5000.0, boot_id="boot-a",
  session_id="session-a",
)
_PASSED_AT = 5025.75


def _handed(
  *, fence: bool = True, bound: LifetimeBound | None = _BOUND, edge_clock: EdgeClock | None = None,
) -> HandedEpochFacts:
  return HandedEpochFacts(
    writer_epoch=2, took_over="expired", predecessor_released=False, fence=fence, predecessor_bound=bound,
    edge_clock=edge_clock,
  )


def _seed(tmp_path: Path, *, epoch: int | None = 1, **overrides: Any) -> dict[str, Any]:
  # The helper builds valid launch authority and the predecessor's lease; the
  # target store receives that row with its original, immutable epoch stamp.
  fields = {
    "state": "running", "completed_at": None, "exit_code": None, "error": None,
    "process_group_id": _GROUP, "process_group_pid": _GROUP, "host_boot_id": "boot-now",
  }
  manifest = write_v6_manifest(tmp_path / "predecessor", _TASK_ID, **{**fields, **overrides})
  assert run_store(tmp_path).insert(manifest, writer_epoch=epoch, took_over="first" if epoch is not None else None)
  return manifest


def _restart(tmp_path: Path, handed: HandedEpochFacts | None) -> AutonomousRegistry:
  return AutonomousRegistry(api_dir=tmp_path, log_dir=tmp_path, handed_epoch=handed)


def _read(registry: AutonomousRegistry) -> CompletionRead:
  return read_workflow_completion(
    registry._tasks[_TASK_ID], terminal_receipt=_RECEIPT, pending_approval_refs=[],
  )


@pytest.fixture
def no_observation(monkeypatch: pytest.MonkeyPatch) -> None:
  def observe(self: AutonomousRegistry, record: AutonomousTask) -> None:
    raise AssertionError("a handed fence must not observe the predecessor's process group")

  monkeypatch.setattr(AutonomousRegistry, "_observe_recorded_group", observe)


def _assert_successor(read: CompletionRead) -> None:
  facts = read.facts
  assert facts is not None
  assert facts.receipt.model_dump() == {
    "state": "recorded", "written_by": "successor", "writer_epoch": 2,
    "results": "not_seen", "acknowledgement": "not_seen",
  }
  assert facts.journal.model_dump() == {"state": "closed", "basis": "fenced_by_epoch"}
  assert facts.children.model_dump() == {
    "state": "unknown", "basis": "fenced_by_epoch", "outside_group": "unknown", "bound": None,
  }
  assert facts.obligations.model_dump() == {"state": "unknown", "basis": "none"}
  assert facts.detach.model_dump() == {"state": "not_seen", "basis": "none"}
  assert read.receipt is not None and read.receipt["committed"] is True


@pytest.mark.parametrize("rewritten", [False, True], ids=["active", "unobserved-rewrite"])
def test_fenced_earlier_epoch_commits_without_a_lease_and_without_evidence_the_bound_clears_nothing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None, rewritten: bool,
) -> None:
  overrides = (
    {"state": "interrupted", "error": _REHYDRATION_INTERRUPTED_ERROR, "completed_at": 125.0}
    if rewritten else {}
  )
  manifest = _seed(tmp_path, **overrides)
  Path(manifest["owner_lease_path"]).unlink()

  registry = _restart(tmp_path, _handed())

  assert registry._tasks[_TASK_ID].state == "interrupted"
  _assert_successor(_read(registry))
  stored = read_run_manifest(tmp_path)
  assert (stored["state"], stored["terminal_writer"], stored["terminal_writer_epoch"]) == (
    "interrupted", "successor", 2,
  )
  assert stored["terminal_basis"] == "fenced_by_epoch"
  assert stored["predecessor_bound"] == _BOUND.model_dump(mode="json")
  assert stored["edge_clock"] is None
  assert stored["group_observation"] is None
  original = run_store(tmp_path).row(_TASK_ID)
  assert original is not None and original.writer_epoch == 1

  # A read far past the stored bound's moment still clears nothing.
  monkeypatch.setattr(time, "time", lambda: _BOUND.passes_at + 1_000_000.0)
  after = _read(registry)
  _assert_successor(after)
  assert after.children is None
  assert after.obligations is None
  assert "children:unknown_epoch" in after.unknown
  assert "obligations:unavailable" in after.unknown
  assert read_run_manifest(tmp_path) == stored


@pytest.mark.parametrize("bound", [_BOUND, None], ids=["bounded", "unbounded"])
def test_second_restart_keeps_the_successors_record_without_writing_again(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None, bound: LifetimeBound | None,
) -> None:
  manifest = _seed(tmp_path)
  Path(manifest["owner_lease_path"]).unlink()
  first = _restart(tmp_path, _handed(bound=bound))
  before = _read(first)
  _assert_successor(before)

  def update(self: AutonomousRunStore, payload: Mapping[str, Any]) -> bool:
    raise AssertionError("the successor's terminal record must not be committed again")

  monkeypatch.setattr(AutonomousRunStore, "update", update)
  # No current handed fact is needed to read the stored writer and bound.
  second = _restart(tmp_path, None)
  assert _read(second).facts == before.facts
  _assert_successor(_read(second))
  stored = read_run_manifest(tmp_path)
  assert stored["predecessor_bound"] == (bound.model_dump(mode="json") if bound is not None else None)


@pytest.mark.parametrize(("epoch", "fence"), [(1, False), (2, True)], ids=["earlier-no-fence", "current-epoch"])
@pytest.mark.parametrize("gone", [False, True], ids=["alive", "gone"])
def test_same_disk_and_current_epoch_still_require_the_observation(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, epoch: int, fence: bool, gone: bool,
) -> None:
  _seed(tmp_path, epoch=epoch)
  probes: list[tuple[int, int]] = []

  def signal_group(group: int, signal_number: int) -> None:
    probes.append((group, signal_number))
    if gone:
      raise ProcessLookupError(errno.ESRCH, "no such process")

  monkeypatch.setattr(autonomous_runner, "_signal_process_group", signal_group)
  monkeypatch.setattr(autonomous_runner, "host_boot_id", lambda: "boot-now")
  monkeypatch.setattr(autonomous_runner, "_GROUP_REPROBE_INTERVAL_SEC", 0.0)

  read = _read(_restart(tmp_path, _handed(fence=fence)))

  assert probes == [(_GROUP, 0)] * (1 if gone else autonomous_runner._GROUP_REPROBE_TRIES)
  facts = read.facts
  assert facts is not None
  assert (facts.receipt.state, facts.receipt.written_by, facts.receipt.writer_epoch) == (
    ("recorded", "owner_rehydrate", None) if gone else ("missing", None, None)
  )
  assert facts.journal.basis == ("observed_empty" if gone else "none")
  assert facts.children.state == "unknown"
  assert facts.children.bound is None
  assert facts.obligations.basis == ("observed_empty" if gone else "none")
  assert facts.detach.state == ("ended_by_reap" if gone else "not_seen")


@pytest.mark.parametrize(("epoch", "fence"), [(1, False), (2, True), (None, True)])
def test_without_an_earlier_epoch_and_fence_an_absent_lease_still_prevents_a_commit(
  tmp_path: Path, no_observation: None, epoch: int | None, fence: bool,
) -> None:
  manifest = _seed(tmp_path, epoch=epoch)
  Path(manifest["owner_lease_path"]).unlink()

  read = _read(_restart(tmp_path, _handed(fence=fence)))

  assert read.facts is not None and read.facts.receipt.state == "missing"
  assert read.facts.journal.state == "unknown"
  assert read_run_manifest(tmp_path) == manifest


@pytest.mark.parametrize("raises", [False, True], ids=["not-written", "write-error"])
def test_failed_successor_write_reads_no_receipt_and_remains_owed_on_restart(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None,
  caplog: pytest.LogCaptureFixture, raises: bool,
) -> None:
  manifest = _seed(tmp_path)
  Path(manifest["owner_lease_path"]).unlink()

  def update(self: AutonomousRunStore, payload: Mapping[str, Any]) -> bool:
    if raises:
      raise OSError(errno.EIO, "write failed")
    return False

  with monkeypatch.context() as failure:
    failure.setattr(AutonomousRunStore, "update", update)
    registry = _restart(tmp_path, _handed())
    assert registry._tasks[_TASK_ID].state == "interrupted"
    facts = _read(registry).facts
    assert facts is not None
    assert facts.receipt.model_dump() == {
      "state": "missing", "written_by": None, "writer_epoch": None,
      "results": "not_seen", "acknowledgement": "not_seen",
    }
    assert facts.journal.state == "unknown" and facts.children.state == "unknown"
    assert facts.obligations.state == "unknown" and facts.detach.state == "not_seen"
    assert read_run_manifest(tmp_path) == manifest
  assert any("terminal record was not written" in message for message in caplog.messages)
  _assert_successor(_read(_restart(tmp_path, _handed())))


def test_successor_does_not_claim_the_predecessors_report_or_detach(
  tmp_path: Path, no_observation: None,
) -> None:
  manifest = _seed(tmp_path, child_completion={
    "schema_version": 1, "status": "complete", "runners": [{
      "changed": False, "journal": {"closed": True},
      "durable": {"detach": {"seq": 1}},
      "children": {"coverage": "current", "state_counts": {}},
      "obligations": {}, "unknown": [],
    }],
  })
  Path(manifest["owner_lease_path"]).unlink()

  registry = _restart(tmp_path, _handed())

  _assert_successor(_read(registry))
  _assert_successor(_read(_restart(tmp_path, None)))


@pytest.mark.parametrize("overrides", [
  {"terminal_writer": "unknown"},
  {"terminal_writer": None},
  {"terminal_writer": "owner_rehydrate"},
  {"terminal_writer_epoch": None},
  {"terminal_writer_epoch": 0},
  {"terminal_writer_epoch": True},
  {"terminal_writer_epoch": "2"},
  {"terminal_writer_epoch": 2.0},
  {"terminal_writer_epoch": 1},
  {"terminal_basis": None},
  {"terminal_basis": "observed_empty"},
  {"terminal_basis": True},
  {"group_observation": "fenced_by_epoch"},
  {"group_observation": "observed_reboot"},
  {"predecessor_bound": "160"},
  {"predecessor_bound": {"passes_at": 160.0}},
  {"predecessor_bound": {**_BOUND.model_dump(), "extra": True}},
  {"predecessor_bound": {**_BOUND.model_dump(), "lifetime_cap_seconds": "60"}},
  {"edge_clock": "150"},
  {"edge_clock": {**_CLOCK.model_dump(), "boot_id": ""}},
  {"edge_clock": {**_CLOCK.model_dump(), "edge_sent_maxerror_s": -1.0}},
  {"edge_clock": {**_CLOCK.model_dump(), "extra": True}},
])
def test_off_grammar_successor_rows_are_declined(tmp_path: Path, overrides: dict[str, Any]) -> None:
  fields = {
    "state": "interrupted", "completed_at": 125.0, "error": _REHYDRATION_INTERRUPTED_ERROR,
    "terminal_writer": "successor", "terminal_writer_epoch": 2,
    "terminal_basis": "fenced_by_epoch", "predecessor_bound": _BOUND.model_dump(),
  }
  manifest = _seed(tmp_path, **{**fields, **overrides})

  registry = _restart(tmp_path, _handed())

  assert _TASK_ID not in registry._tasks
  assert read_run_manifest(tmp_path) == manifest


def test_old_terminal_row_without_successor_keys_loads_unchanged(tmp_path: Path, no_observation: None) -> None:
  manifest = _seed(tmp_path, state="interrupted", completed_at=125.0, error="child stopped itself")
  first = _read(_restart(tmp_path, None))
  second = _read(_restart(tmp_path, _handed()))

  assert first == second
  facts = second.facts
  assert facts is not None
  assert (facts.receipt.state, facts.receipt.written_by, facts.receipt.writer_epoch) == ("recorded", "not_named", None)
  assert facts.journal.state == "unknown" and facts.children.state == "unknown"
  assert facts.children.bound is None
  assert facts.obligations.state == "unknown" and facts.detach.state == "not_seen"
  assert read_run_manifest(tmp_path) == manifest


def _successor_read(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
  bound: LifetimeBound | None, edge_clock: EdgeClock | None, boot_id: str | None, monotonic: float,
  session_id: str | None = "session-a",
) -> CompletionRead:
  """A fenced successor's read, with this instance's session, boot id and monotonic clock as given.

  The wall clock is set far past every bound's moment, so a read that used it would clear.
  """
  manifest = _seed(tmp_path)
  Path(manifest["owner_lease_path"]).unlink()
  registry = _restart(tmp_path, _handed(bound=bound, edge_clock=edge_clock))
  if session_id is None:
    monkeypatch.delenv(RUNTIME_SESSION_ID_ENV, raising=False)
  else:
    monkeypatch.setenv(RUNTIME_SESSION_ID_ENV, session_id)
  monkeypatch.setattr(completion_reads, "_current_boot_id", lambda: boot_id)
  monkeypatch.setattr(completion_reads, "_monotonic", lambda: monotonic)
  monkeypatch.setattr(time, "time", lambda: 1_000_000_000.0)
  return _read(registry)


def test_every_condition_met_clears_children_and_obligations_and_survives_a_restart(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None,
) -> None:
  read = _successor_read(
    tmp_path, monkeypatch, bound=_EVIDENCED, edge_clock=_CLOCK, boot_id="boot-a", monotonic=_PASSED_AT,
  )

  facts = read.facts
  assert facts is not None
  assert facts.journal.model_dump() == {"state": "closed", "basis": "fenced_by_epoch"}
  assert facts.children.model_dump() == {
    "state": "past_lifetime_bound", "basis": "instance_lifetime_bound", "outside_group": "none",
    "bound": _EVIDENCED.model_dump(),
  }
  assert facts.obligations.model_dump() == {"state": "ended_with_runner", "basis": "instance_lifetime_bound"}
  assert facts.detach.model_dump() == {"state": "not_seen", "basis": "none"}
  stored = read_run_manifest(tmp_path)
  assert stored["predecessor_bound"] == _EVIDENCED.model_dump(mode="json")
  assert stored["edge_clock"] == _CLOCK.model_dump(mode="json")

  # The record carries both facts: a later owner handed nothing reads the same.
  assert _read(_restart(tmp_path, None)).facts == facts


def test_one_second_short_of_the_bound_stays_unknown(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None,
) -> None:
  _assert_successor(_successor_read(
    tmp_path, monkeypatch, bound=_EVIDENCED, edge_clock=_CLOCK, boot_id="boot-a", monotonic=_PASSED_AT - 1.0,
  ))


def test_a_stored_bound_without_maxerror_never_clears_even_far_past(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None,
) -> None:
  Path(_seed(tmp_path)["owner_lease_path"]).unlink()
  _restart(tmp_path, _handed(bound=_EVIDENCED, edge_clock=_CLOCK))
  legacy = {"instance_seen_at": 100.0, "lifetime_cap_seconds": 60, "passes_at": 175.0}
  store_run_manifest(tmp_path, {**read_run_manifest(tmp_path), "predecessor_bound": legacy})
  monkeypatch.setattr(completion_reads, "_current_boot_id", lambda: "boot-a")
  monkeypatch.setattr(completion_reads, "_monotonic", lambda: _PASSED_AT + 1_000_000.0)

  registry = _restart(tmp_path, None)

  loaded = registry._tasks[_TASK_ID].predecessor_bound
  assert loaded is not None and loaded.instance_seen_maxerror_s is None
  _assert_successor(_read(registry))


def test_a_predecessor_stamped_without_evidence_then_a_synchronised_bootstrap_stays_unknown(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None,
) -> None:
  # instance_seen_at was stamped while the edge's clock was unsynchronised (no maxerror
  # recorded); the bootstrap that followed was synchronised and stamped with evidence.
  handed = handed_epoch_from_bundle(
    _bundle(
      took_over="expired", predecessor_released=False, fence=True,
      predecessor_instance=PredecessorInstance(
        generation=3, instance_seen_at=100.0, max_lifetime_s=60, instance_seen_maxerror_s=None,
      ),
    ),
    _CLOCK,
  )
  assert handed is not None and handed.predecessor_bound is not None
  assert handed.predecessor_bound.instance_seen_maxerror_s is None and handed.edge_clock == _CLOCK

  Path(_seed(tmp_path)["owner_lease_path"]).unlink()
  registry = _restart(tmp_path, handed.model_copy(update={"writer_epoch": 2}))
  monkeypatch.setattr(completion_reads, "_current_boot_id", lambda: "boot-a")
  monkeypatch.setattr(completion_reads, "_monotonic", lambda: _PASSED_AT + 1_000_000.0)

  _assert_successor(_read(registry))


@pytest.mark.parametrize("boot_id", ["boot-b", None], ids=["different-boot", "unreadable-boot"])
def test_a_different_or_unreadable_current_boot_stays_unknown(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None, boot_id: str | None,
) -> None:
  _assert_successor(_successor_read(
    tmp_path, monkeypatch, bound=_EVIDENCED, edge_clock=_CLOCK, boot_id=boot_id, monotonic=_PASSED_AT + 1_000_000.0,
  ))


@pytest.mark.parametrize("session_id", ["session-b", None], ids=["different-session", "no-session"])
def test_another_or_no_current_session_stays_unknown_on_the_same_boot(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None, session_id: str | None,
) -> None:
  # A snapshot-restored instance can show the recorder's boot id; only the edge's session id names it.
  _assert_successor(_successor_read(
    tmp_path, monkeypatch, bound=_EVIDENCED, edge_clock=_CLOCK, boot_id="boot-a",
    monotonic=_PASSED_AT + 1_000_000.0, session_id=session_id,
  ))


def test_a_stamp_recorded_without_a_session_id_never_clears(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None,
) -> None:
  unnamed = _CLOCK.model_copy(update={"session_id": None})
  _assert_successor(_successor_read(
    tmp_path, monkeypatch, bound=_EVIDENCED, edge_clock=unnamed, boot_id="boot-a",
    monotonic=_PASSED_AT + 1_000_000.0,
  ))


def test_no_stored_edge_clock_stays_unknown_even_far_past(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None,
) -> None:
  _assert_successor(_successor_read(
    tmp_path, monkeypatch, bound=_EVIDENCED, edge_clock=None, boot_id="boot-a", monotonic=_PASSED_AT + 1_000_000.0,
  ))
  # An older row has no edge_clock key at all and loads with None.
  stored = read_run_manifest(tmp_path)
  assert stored["edge_clock"] is None
  store_run_manifest(tmp_path, {key: value for key, value in stored.items() if key != "edge_clock"})
  registry = _restart(tmp_path, None)
  assert registry._tasks[_TASK_ID].edge_clock is None
  _assert_successor(_read(registry))


@pytest.mark.parametrize(
  ("instance_seen_maxerror_s", "edge_sent_maxerror_s", "clears"),
  [(0.0, 0.0, True), (0.5, 0.0, False), (0.0, 0.25, False), (0.5, 0.25, False)],
  ids=["no-error-terms", "instance-stamp-error", "edge-send-error", "both"],
)
def test_each_maxerror_term_counts_against_clearing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_observation: None,
  instance_seen_maxerror_s: float, edge_sent_maxerror_s: float, clears: bool,
) -> None:
  # At monotonic 5025.0 the edge's clock is 175.0 before error terms: exactly the bound's
  # moment (100.0 + 60 + 15). Either error term pushes the clearing past it.
  read = _successor_read(
    tmp_path, monkeypatch,
    bound=_EVIDENCED.model_copy(update={"instance_seen_maxerror_s": instance_seen_maxerror_s}),
    edge_clock=_CLOCK.model_copy(update={"edge_sent_maxerror_s": edge_sent_maxerror_s}),
    boot_id="boot-a", monotonic=5025.0,
  )
  assert read.facts is not None
  if clears:
    assert read.facts.children.state == "past_lifetime_bound"
    assert read.facts.obligations.state == "ended_with_runner"
  else:
    _assert_successor(read)
