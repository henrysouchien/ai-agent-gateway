"""The run owner's completion facts: each fact's allowed bases, and the read rendered from them.

The legacy fields of every ending ``read_workflow_completion`` distinguishes
are pinned to literals taken from the read before it rendered from facts
(``_HEAD_LEGACY``), so a rendering that drifts from that read fails here.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from agent_gateway.agent_session_log import AgentSessionLog
from agent_gateway.completion_reads import (
  CallsNotKnown,
  ChildCompletion,
  ChildrenFact,
  CompletionFacts,
  CompletionRead,
  DetachFact,
  JournalFact,
  LifetimeBound,
  ObligationsFact,
  ProcessReap,
  ReceiptFact,
  ShutdownWindowExpiry,
  UnresolvedCall,
  read_runner_completion,
  read_workflow_completion,
)
from .test_runner_run_loop import _make_no_credential_runner, _NoCredentialProvider


_BOUND = LifetimeBound(instance_seen_at=100.0, lifetime_cap_seconds=3600, passes_at=3700.0)

# Every allowed (state, basis) pair per fact.
_JOURNAL_ALLOWED = [
  ("closed", "child_report"), ("closed", "observed_kill"), ("closed", "observed_empty"),
  ("closed", "observed_reboot"), ("closed", "fenced_by_epoch"),
  ("open", "child_report"),
  ("unknown", "child_report"), ("unknown", "none"),
]
_CHILDREN_ALLOWED = [
  ("none_live", "child_report"), ("none_live", "observed_kill"), ("none_live", "observed_empty"),
  ("none_live", "observed_reboot"),
  ("live", "child_report"),
  ("past_lifetime_bound", "instance_lifetime_bound"),
  ("unknown", "child_report"), ("unknown", "observed_kill"), ("unknown", "observed_empty"),
  ("unknown", "fenced_by_epoch"), ("unknown", "none"),
]
_OBLIGATIONS_ALLOWED = [
  ("reported", "child_report"),
  ("ended_with_runner", "observed_kill"), ("ended_with_runner", "observed_empty"),
  ("ended_with_runner", "observed_reboot"), ("ended_with_runner", "instance_lifetime_bound"),
  ("unknown", "none"),
]
_DETACH_ALLOWED = [
  ("detached", "child_report"),
  ("ended_by_reap", "observed_kill"), ("ended_by_reap", "observed_empty"), ("ended_by_reap", "observed_reboot"),
  ("not_seen", "child_report"), ("not_seen", "none"),
]


def _children(state: str, basis: str, **overrides: Any) -> ChildrenFact:
  fields: dict[str, Any] = {
    "state": state, "basis": basis,
    "outside_group": "none" if state in {"none_live", "past_lifetime_bound"} else "unknown",
    "bound": _BOUND if state == "past_lifetime_bound" else None,
  }
  return ChildrenFact.model_validate({**fields, **overrides})


@pytest.mark.parametrize(("state", "basis"), _JOURNAL_ALLOWED)
def test_every_allowed_journal_pair_constructs(state: str, basis: str) -> None:
  assert JournalFact.model_validate({"state": state, "basis": basis}).basis == basis


@pytest.mark.parametrize(("state", "basis"), [
  ("closed", "none"), ("open", "observed_kill"), ("open", "fenced_by_epoch"),
  ("unknown", "observed_kill"), ("unknown", "fenced_by_epoch"),
])
def test_a_journal_state_its_basis_cannot_support_is_refused(state: str, basis: str) -> None:
  with pytest.raises(ValidationError):
    JournalFact.model_validate({"state": state, "basis": basis})


@pytest.mark.parametrize(("state", "basis"), _CHILDREN_ALLOWED)
def test_every_allowed_children_pair_constructs(state: str, basis: str) -> None:
  assert _children(state, basis).basis == basis


@pytest.mark.parametrize(("state", "basis", "overrides"), [
  ("none_live", "fenced_by_epoch", {}),
  ("none_live", "none", {}),
  ("none_live", "instance_lifetime_bound", {}),
  ("live", "observed_kill", {}),
  ("past_lifetime_bound", "fenced_by_epoch", {}),
  ("unknown", "observed_reboot", {}),
  ("unknown", "instance_lifetime_bound", {}),
  # The passed bound is what clears the children: none without it, none elsewhere.
  ("past_lifetime_bound", "instance_lifetime_bound", {"bound": None}),
  ("unknown", "fenced_by_epoch", {"bound": _BOUND}),
  # No process outside the group is stated only where no child is live or the bound passed.
  ("none_live", "observed_kill", {"outside_group": "unknown"}),
  ("unknown", "observed_kill", {"outside_group": "none"}),
])
def test_a_children_state_its_basis_cannot_support_is_refused(
  state: str, basis: str, overrides: dict[str, Any],
) -> None:
  with pytest.raises(ValidationError):
    _children(state, basis, **overrides)


@pytest.mark.parametrize(("state", "basis"), _OBLIGATIONS_ALLOWED)
def test_every_allowed_obligations_pair_constructs(state: str, basis: str) -> None:
  assert ObligationsFact.model_validate({"state": state, "basis": basis}).basis == basis


@pytest.mark.parametrize(("state", "basis"), [
  ("reported", "observed_kill"), ("ended_with_runner", "child_report"), ("ended_with_runner", "none"),
  ("unknown", "child_report"), ("unknown", "observed_kill"),
])
def test_an_obligations_state_its_basis_cannot_support_is_refused(state: str, basis: str) -> None:
  with pytest.raises(ValidationError):
    ObligationsFact.model_validate({"state": state, "basis": basis})


@pytest.mark.parametrize(("state", "basis"), _DETACH_ALLOWED)
def test_every_allowed_detach_pair_constructs(state: str, basis: str) -> None:
  assert DetachFact.model_validate({"state": state, "basis": basis}).basis == basis


@pytest.mark.parametrize(("state", "basis"), [
  ("detached", "observed_kill"), ("detached", "none"), ("ended_by_reap", "child_report"),
  ("ended_by_reap", "none"), ("not_seen", "observed_kill"),
])
def test_a_detach_state_its_basis_cannot_support_is_refused(state: str, basis: str) -> None:
  with pytest.raises(ValidationError):
    DetachFact.model_validate({"state": state, "basis": basis})


def _receipt(state: str, written_by: str | None, **overrides: Any) -> ReceiptFact:
  return ReceiptFact.model_validate({
    "state": state, "written_by": written_by, "writer_epoch": None,
    "results": "not_seen", "acknowledgement": "not_seen", **overrides,
  })


@pytest.mark.parametrize(("state", "written_by", "overrides"), [
  ("recorded", "owner_reap", {}),
  ("recorded", "owner_reap", {"results": "reported", "acknowledgement": "acknowledged", "writer_epoch": 2}),
  ("recorded", "owner_rehydrate", {}),
  ("recorded", "successor", {"writer_epoch": 3}),
  ("recorded", "not_named", {}),
  ("recorded", "not_named", {"results": "reported", "acknowledgement": "acknowledged"}),
  ("missing", None, {}),
])
def test_every_allowed_receipt_writer_constructs(
  state: str, written_by: str | None, overrides: dict[str, Any],
) -> None:
  assert _receipt(state, written_by, **overrides).written_by == written_by


@pytest.mark.parametrize(("state", "written_by", "overrides"), [
  ("recorded", None, {}),
  ("missing", "owner_reap", {}),
  ("missing", None, {"results": "reported"}),
  ("missing", None, {"acknowledgement": "acknowledged"}),
  ("missing", None, {"writer_epoch": 1}),
  ("recorded", "successor", {}),
  ("missing", "not_named", {}),
  ("recorded", "not_named", {"writer_epoch": 1}),
])
def test_a_receipt_its_writer_cannot_support_is_refused(
  state: str, written_by: str | None, overrides: dict[str, Any],
) -> None:
  with pytest.raises(ValidationError):
    _receipt(state, written_by, **overrides)


@pytest.mark.parametrize("model", [JournalFact, ObligationsFact, DetachFact])
def test_a_fact_takes_no_other_field(model: type[JournalFact | ObligationsFact | DetachFact]) -> None:
  with pytest.raises(ValidationError):
    model.model_validate({"state": "unknown", "basis": "none", "quiescent": True})


# --- The workflow read: facts first, legacy fields rendered from them ------

_TERMINAL = {"run_id": "run-1", "disposition": "completed", "exit_code": 0}
_KILLED = {"run_id": "run-1", "disposition": "failed", "exit_code": -9}
_ACK = SimpleNamespace(channel_id="channel", event_count=3, event_digest="digest")
_WRITE = UnresolvedCall(
  tool_call_id="call-1", tool_name="fms_persist_business_model", tool_risk="side_effecting",
  approval="not_gated",
)
_READ = UnresolvedCall(
  tool_call_id="call-2", tool_name="file_read", tool_risk="read_only", approval="not_gated",
)


def _report(
  *, closed: bool, detach: dict[str, Any] | None, counts: dict[str, int], coverage: str = "current",
) -> ChildCompletion:
  return ChildCompletion.model_validate({
    "schema_version": 1, "status": "complete", "runners": [{
      "changed": False,
      "journal": {"closed": closed, "terminal": {"seq": 4, "event": {"type": "stream_complete"}}},
      "durable": {"status": "observed", "receipts": [{"seq": 2}], "detach": detach, "pending_appends": 0},
      "children": {"coverage": coverage, "state_counts": counts},
      "obligations": {"background": None, "session": None},
      "unknown": [],
    }],
  })


def _reap(
  *, confirmed: bool = True, reaped: bool = True, calls: list[UnresolvedCall] | CallsNotKnown | None = None,
  observed_empty: bool = False,
) -> ProcessReap:
  return ProcessReap(
    schema_version=3, child_exit_status=-9 if reaped else None, process_reaped=reaped,
    group_kill_confirmed=confirmed, group_observation="observed_empty" if observed_empty else None,
    unresolved_calls=[] if calls is None else calls,
  )


def _record(
  *, committed: bool, completion: ChildCompletion | None = None, reap: ProcessReap | None = None,
  expiry: ShutdownWindowExpiry | None = None, ack: Any = _ACK,
  writer: Any = None, observation: Any = None,
) -> Any:
  return SimpleNamespace(
    child_completion=completion, terminal_manifest_committed=committed,
    event_channel_acknowledgement=ack, events_evidence_status="complete",
    shutdown_window_expiry=expiry, process_reap=reap,
    terminal_writer=writer, group_observation=observation,
  )


_MISSING = ReceiptFact(
  state="missing", written_by=None, writer_epoch=None, results="not_seen", acknowledgement="not_seen",
)
_REAPED_UNREPORTED = ReceiptFact(
  state="recorded", written_by="owner_reap", writer_epoch=None, results="not_seen", acknowledgement="not_seen",
)
# A committed record with no reap names no writer.
_UNNAMED_REPORTED = ReceiptFact(
  state="recorded", written_by="not_named", writer_epoch=None, results="reported",
  acknowledgement="acknowledged",
)
_REAPED_REPORTED = _UNNAMED_REPORTED.model_copy(update={"written_by": "owner_reap"})


def _unknown_facts(receipt: ReceiptFact) -> CompletionFacts:
  return CompletionFacts(
    journal=JournalFact(state="unknown", basis="none"), receipt=receipt,
    children=ChildrenFact(state="unknown", basis="none", outside_group="unknown", bound=None),
    obligations=ObligationsFact(state="unknown", basis="none"),
    detach=DetachFact(state="not_seen", basis="none"),
  )


def _killed_facts(*, children_known: bool) -> CompletionFacts:
  return CompletionFacts(
    journal=JournalFact(state="closed", basis="observed_kill"), receipt=_REAPED_UNREPORTED,
    children=ChildrenFact(
      state="none_live" if children_known else "unknown", basis="observed_kill",
      outside_group="none" if children_known else "unknown", bound=None,
    ),
    obligations=ObligationsFact(state="ended_with_runner", basis="observed_kill"),
    detach=DetachFact(state="ended_by_reap", basis="observed_kill"),
  )


def _reported_facts(
  *, journal: str, children: str, detach: str, receipt: ReceiptFact = _UNNAMED_REPORTED,
) -> CompletionFacts:
  return CompletionFacts(
    journal=JournalFact.model_validate({"state": journal, "basis": "child_report"}),
    receipt=receipt, children=_children(children, "child_report"),
    obligations=ObligationsFact(state="reported", basis="child_report"),
    detach=DetachFact.model_validate({"state": detach, "basis": "child_report"}),
  )


# Each ending: (record, terminal receipt, approval refs, the facts it reads as).
_ENDINGS: dict[str, tuple[Any, dict[str, Any] | None, list[dict[str, Any]] | None, CompletionFacts]] = {
  "reported_committed": (
    _record(committed=True, completion=_report(closed=True, detach={"seq": 3}, counts={"completed": 1, "running": 0})),
    _TERMINAL, [], _reported_facts(journal="closed", children="none_live", detach="detached"),
  ),
  "reported_committed_reaped": (
    _record(
      committed=True, completion=_report(closed=True, detach={"seq": 3}, counts={"completed": 1, "running": 0}),
      reap=_reap(),
    ),
    _TERMINAL, [], _reported_facts(journal="closed", children="none_live", detach="detached", receipt=_REAPED_REPORTED),
  ),
  "reported_live_open": (
    _record(committed=True, completion=_report(closed=False, detach=None, counts={"running": 1})),
    _TERMINAL, [], _reported_facts(journal="open", children="live", detach="not_seen"),
  ),
  "reported_coverage_unknown": (
    _record(committed=True, completion=_report(closed=True, detach={"seq": 3}, counts={}, coverage="unknown")),
    _TERMINAL, [], _reported_facts(journal="closed", children="unknown", detach="detached"),
  ),
  "reported_uncommitted": (
    _record(committed=False, completion=_report(closed=True, detach={"seq": 3}, counts={})),
    _TERMINAL, [], _unknown_facts(_MISSING),
  ),
  "reaped_kill_confirmed": (
    _record(committed=True, reap=_reap(calls=[_READ])), _KILLED, [], _killed_facts(children_known=True),
  ),
  "reaped_kill_confirmed_call_unresolved": (
    _record(committed=True, reap=_reap(calls=[_WRITE])), _KILLED, [], _killed_facts(children_known=False),
  ),
  "reaped_kill_confirmed_log_unreadable": (
    _record(committed=True, reap=_reap(calls="unreadable")), _KILLED, [], _killed_facts(children_known=False),
  ),
  "reaped_not_confirmed": (
    _record(committed=True, reap=_reap(confirmed=False, calls=[_WRITE])), _KILLED, [],
    _unknown_facts(_REAPED_UNREPORTED),
  ),
  "not_reaped": (
    _record(committed=True, reap=_reap(reaped=False)), _KILLED, [], _unknown_facts(_REAPED_UNREPORTED),
  ),
  "not_committed": (
    _record(committed=False, reap=_reap()), _KILLED, [], _unknown_facts(_MISSING),
  ),
  "rehydrated_interrupted": (
    _record(committed=False, ack=None), {"run_id": "run-1", "disposition": "interrupted", "exit_code": None},
    [], _unknown_facts(_MISSING),
  ),
  "cancelled_window_expired": (
    _record(
      committed=True, ack=None, expiry=ShutdownWindowExpiry(schema_version=2, window_seconds=5.0),
      reap=_reap(confirmed=False),
    ),
    {"run_id": "run-1", "disposition": "cancelled", "exit_code": -9}, [], _unknown_facts(_REAPED_UNREPORTED),
  ),
  "running": (_record(committed=False, ack=None), None, None, _unknown_facts(_MISSING)),
}
# An ending whose legacy fields are another's: the read of a reported runner
# never read the reap.
_SAME_LEGACY_AS = {"reported_committed_reaped": "reported_committed"}


@pytest.mark.parametrize("ending", sorted(_ENDINGS))
def test_each_ending_reads_its_facts_and_renders_the_legacy_fields_unchanged(ending: str) -> None:
  record, terminal, refs, facts = _ENDINGS[ending]

  read = read_workflow_completion(record, terminal_receipt=terminal, pending_approval_refs=refs)

  assert read.facts == facts
  legacy = read.model_dump(mode="json")
  del legacy["facts"]
  assert legacy == _HEAD_LEGACY[_SAME_LEGACY_AS.get(ending, ending)]


def test_the_runner_read_with_receipt_refs_carries_no_run_owner_facts(tmp_path: Path) -> None:
  runner = _make_no_credential_runner(_NoCredentialProvider())
  runner._runner_id = "runner-x"
  durable = AgentSessionLog(path=tmp_path / "x.jsonl")
  runner._agent_session_log = durable
  runner._log.append({"type": "stream_complete", "terminal_disposition": "completed"})
  durable.append_sync({"type": "stream_complete", "runner_id": "runner-x", "role": "writer"})

  read = read_runner_completion(runner, pending_approval={"count": 0, "refs": []})

  assert read.facts is None
  legacy = read.model_dump(mode="json")
  del legacy["facts"]
  # The task registry's epoch is a fresh id per registry.
  del legacy["children"]["epoch"]
  assert legacy == _HEAD_RUNNER_LEGACY


@pytest.mark.parametrize(("source", "facts"), [
  ("workflow", None),
  ("chat", _unknown_facts(_MISSING)),
  ("runner", _unknown_facts(_MISSING)),
])
def test_only_the_workflow_read_carries_the_run_owners_facts(source: str, facts: CompletionFacts | None) -> None:
  with pytest.raises(ValidationError):
    CompletionRead.model_validate({
      "source": source, "consistency": "unknown", "terminal": None, "receipt": None, "journal": None,
      "durable": None, "children": None, "obligations": None, "pending_approval": None, "unknown": [],
      "facts": facts,
    })


def _observed_empty_facts(*, children_known: bool) -> CompletionFacts:
  return CompletionFacts(
    journal=JournalFact(state="closed", basis="observed_empty"), receipt=_REAPED_UNREPORTED,
    children=ChildrenFact(
      state="none_live" if children_known else "unknown", basis="observed_empty",
      outside_group="none" if children_known else "unknown", bound=None,
    ),
    obligations=ObligationsFact(state="ended_with_runner", basis="observed_empty"),
    detach=DetachFact(state="ended_by_reap", basis="observed_empty"),
  )


@pytest.mark.parametrize(("calls", "children_known"), [
  ([_READ], True),
  # The probe decides no call: a write in flight, or unread rows, still leave a child outside the group unknown.
  ([_WRITE], False),
  ("unreadable", False),
], ids=["read-in-flight", "write-in-flight", "rows-unreadable"])
def test_a_reaped_run_with_its_group_observed_empty_reads_that_basis_when_no_kill_was_confirmed(
  calls: list[UnresolvedCall] | CallsNotKnown, children_known: bool,
) -> None:
  record = _record(committed=True, reap=_reap(confirmed=False, observed_empty=True, calls=calls))

  read = read_workflow_completion(record, terminal_receipt=_KILLED, pending_approval_refs=[])

  assert read.facts == _observed_empty_facts(children_known=children_known)


def test_an_unreadable_call_list_is_stated_when_the_group_is_not_known_gone() -> None:
  # A crash with no kill delivered and a descendant still in the group: the reaper
  # could not read the call rows, so the tail stays undecided for the job to refuse on.
  record = _record(committed=True, reap=_reap(confirmed=False, observed_empty=False, calls="unreadable"))

  read = read_workflow_completion(record, terminal_receipt=_KILLED, pending_approval_refs=[])

  assert read.facts is not None and read.facts.children.basis not in ("observed_kill", "observed_empty")
  assert "session_log:unreadable" in read.unknown
  assert read.consistency == "unknown"


def test_a_confirmed_kill_reads_observed_kill_whatever_the_reap_observed() -> None:
  record = _record(committed=True, reap=_reap(confirmed=True, observed_empty=True, calls=[_READ]))

  read = read_workflow_completion(record, terminal_receipt=_KILLED, pending_approval_refs=[])

  assert read.facts == _killed_facts(children_known=True)


@pytest.mark.parametrize(("record", "facts"), [
  (_record(committed=True, reap=_reap(confirmed=False, reaped=False, observed_empty=True)), _unknown_facts(_REAPED_UNREPORTED)),
  (_record(committed=False, reap=_reap(confirmed=False, observed_empty=True)), _unknown_facts(_MISSING)),
  (_record(committed=True, reap=_reap(confirmed=False, observed_empty=False)), _unknown_facts(_REAPED_UNREPORTED)),
], ids=["process-not-reaped", "manifest-not-committed", "group-not-observed-empty"])
def test_a_reap_without_a_reaped_process_a_committed_manifest_or_an_observation_leaves_the_facts_unknown(
  record: Any, facts: CompletionFacts,
) -> None:
  read = read_workflow_completion(record, terminal_receipt=_KILLED, pending_approval_refs=[])

  assert read.facts == facts


# The read of each ending above, and of the runner read, by `read_workflow_completion` and
# `read_runner_completion` at 418bd9cbce4f, before either rendered from facts.
_HEAD_LEGACY: dict[str, dict[str, Any]] = {
  "cancelled_window_expired": {
    "children": None,
    "consistency": "unknown",
    "durable": {
      "detach": None,
      "event_channel_acknowledgement": None,
      "event_evidence_status": "complete",
      "process_reap": {
        "child_exit_status": -9,
        "group_kill_confirmed": False,
        "group_observation": None,
        "process_reaped": True,
        "schema_version": 3,
        "source": "autonomous_registry",
        "unresolved_calls": [],
      },
      "shutdown_window_expiry": {
        "schema_version": 2,
        "source": "autonomous_registry",
        "window_seconds": 5.0,
      },
      "terminal_manifest_committed": True,
    },
    "journal": None,
    "obligations": None,
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "cancelled", "exit_code": -9, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "cancelled", "exit_code": -9, "run_id": "run-1"},
    "unknown": [
      "runner:remote",
      "journal:unavailable",
      "children:unknown_epoch",
      "obligations:unavailable",
      "durable_detach:unavailable",
      "child_completion:shutdown_window_expired",
    ],
    "unknown_calls": [],
  },
  "not_committed": {
    "children": None,
    "consistency": "unknown",
    "durable": {
      "detach": None,
      "event_channel_acknowledgement": {
        "channel_id": "channel",
        "event_count": 3,
        "event_digest": "digest",
      },
      "event_evidence_status": "complete",
      "process_reap": {
        "child_exit_status": -9,
        "group_kill_confirmed": True,
        "group_observation": None,
        "process_reaped": True,
        "schema_version": 3,
        "source": "autonomous_registry",
        "unresolved_calls": [],
      },
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": False,
    },
    "journal": None,
    "obligations": None,
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": False,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    "unknown": [
      "runner:remote",
      "journal:unavailable",
      "children:unknown_epoch",
      "obligations:unavailable",
      "durable_detach:unavailable",
    ],
    "unknown_calls": [],
  },
  "not_reaped": {
    "children": None,
    "consistency": "unknown",
    "durable": {
      "detach": None,
      "event_channel_acknowledgement": {
        "channel_id": "channel",
        "event_count": 3,
        "event_digest": "digest",
      },
      "event_evidence_status": "complete",
      "process_reap": {
        "child_exit_status": None,
        "group_kill_confirmed": True,
        "group_observation": None,
        "process_reaped": False,
        "schema_version": 3,
        "source": "autonomous_registry",
        "unresolved_calls": [],
      },
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": True,
    },
    "journal": None,
    "obligations": None,
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    "unknown": [
      "runner:remote",
      "journal:unavailable",
      "children:unknown_epoch",
      "obligations:unavailable",
      "durable_detach:unavailable",
    ],
    "unknown_calls": [],
  },
  "reaped_kill_confirmed": {
    "children": {
      "coverage": "current",
      "live_count": 0,
      "source": "autonomous_registry",
      "state_counts": {},
    },
    "consistency": "current",
    "durable": {
      "detach": {"ended_by": "reaped_runner", "source": "autonomous_registry"},
      "event_channel_acknowledgement": {
        "channel_id": "channel",
        "event_count": 3,
        "event_digest": "digest",
      },
      "event_evidence_status": "complete",
      "process_reap": {
        "child_exit_status": -9,
        "group_kill_confirmed": True,
        "group_observation": None,
        "process_reaped": True,
        "schema_version": 3,
        "source": "autonomous_registry",
        "unresolved_calls": [
          {
            "approval": "not_gated",
            "tool_call_id": "call-2",
            "tool_name": "file_read",
            "tool_risk": "read_only",
          },
        ],
      },
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": True,
    },
    "journal": {
      "closed": True,
      "source": "autonomous_registry",
      "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "obligations": {"source": "autonomous_registry", "status": "ended_unfulfilled_with_reaped_runner"},
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    "unknown": [],
    "unknown_calls": [],
  },
  "reaped_kill_confirmed_call_unresolved": {
    "children": {"coverage": "owned_group_gone", "source": "autonomous_registry", "state_counts": {}},
    "consistency": "unknown",
    "durable": {
      "detach": {"ended_by": "reaped_runner", "source": "autonomous_registry"},
      "event_channel_acknowledgement": {
        "channel_id": "channel",
        "event_count": 3,
        "event_digest": "digest",
      },
      "event_evidence_status": "complete",
      "process_reap": {
        "child_exit_status": -9,
        "group_kill_confirmed": True,
        "group_observation": None,
        "process_reaped": True,
        "schema_version": 3,
        "source": "autonomous_registry",
        "unresolved_calls": [
          {
            "approval": "not_gated",
            "tool_call_id": "call-1",
            "tool_name": "fms_persist_business_model",
            "tool_risk": "side_effecting",
          },
        ],
      },
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": True,
    },
    "journal": {
      "closed": True,
      "source": "autonomous_registry",
      "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "obligations": {"source": "autonomous_registry", "status": "ended_unfulfilled_with_reaped_runner"},
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    "unknown": ["children:outside_owned_group"],
    "unknown_calls": [
      {
        "approval": "not_gated",
        "tool_call_id": "call-1",
        "tool_name": "fms_persist_business_model",
        "tool_risk": "side_effecting",
      },
    ],
  },
  "reaped_kill_confirmed_log_unreadable": {
    "children": {"coverage": "owned_group_gone", "source": "autonomous_registry", "state_counts": {}},
    "consistency": "unknown",
    "durable": {
      "detach": {"ended_by": "reaped_runner", "source": "autonomous_registry"},
      "event_channel_acknowledgement": {
        "channel_id": "channel",
        "event_count": 3,
        "event_digest": "digest",
      },
      "event_evidence_status": "complete",
      "process_reap": {
        "child_exit_status": -9,
        "group_kill_confirmed": True,
        "group_observation": None,
        "process_reaped": True,
        "schema_version": 3,
        "source": "autonomous_registry",
        "unresolved_calls": "unreadable",
      },
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": True,
    },
    "journal": {
      "closed": True,
      "source": "autonomous_registry",
      "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "obligations": {"source": "autonomous_registry", "status": "ended_unfulfilled_with_reaped_runner"},
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    "unknown": ["children:outside_owned_group", "session_log:unreadable"],
    "unknown_calls": [],
  },
  "reaped_not_confirmed": {
    "children": None,
    "consistency": "unknown",
    "durable": {
      "detach": None,
      "event_channel_acknowledgement": {
        "channel_id": "channel",
        "event_count": 3,
        "event_digest": "digest",
      },
      "event_evidence_status": "complete",
      "process_reap": {
        "child_exit_status": -9,
        "group_kill_confirmed": False,
        "group_observation": None,
        "process_reaped": True,
        "schema_version": 3,
        "source": "autonomous_registry",
        "unresolved_calls": [
          {
            "approval": "not_gated",
            "tool_call_id": "call-1",
            "tool_name": "fms_persist_business_model",
            "tool_risk": "side_effecting",
          },
        ],
      },
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": True,
    },
    "journal": None,
    "obligations": None,
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "failed", "exit_code": -9, "run_id": "run-1"},
    "unknown": [
      "runner:remote",
      "journal:unavailable",
      "children:unknown_epoch",
      "obligations:unavailable",
      "durable_detach:unavailable",
    ],
    "unknown_calls": [
      {
        "approval": "not_gated",
        "tool_call_id": "call-1",
        "tool_name": "fms_persist_business_model",
        "tool_risk": "side_effecting",
      },
    ],
  },
  "rehydrated_interrupted": {
    "children": None,
    "consistency": "unknown",
    "durable": {
      "detach": None,
      "event_channel_acknowledgement": None,
      "event_evidence_status": "complete",
      "process_reap": None,
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": False,
    },
    "journal": None,
    "obligations": None,
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": False,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "interrupted", "exit_code": None, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "interrupted", "exit_code": None, "run_id": "run-1"},
    "unknown": [
      "runner:remote",
      "journal:unavailable",
      "children:unknown_epoch",
      "obligations:unavailable",
      "durable_detach:unavailable",
    ],
    "unknown_calls": [],
  },
  "reported_committed": {
    "children": {"coverage": "current", "state_counts": {"completed": 1, "running": 0}},
    "consistency": "current",
    "durable": {
      "detach": {"seq": 3},
      "pending_appends": 0,
      "receipts": [{"seq": 2}],
      "status": "observed",
    },
    "journal": {"closed": True, "terminal": {"event": {"type": "stream_complete"}, "seq": 4}},
    "obligations": {"background": None, "session": None},
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "completed", "exit_code": 0, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "completed", "exit_code": 0, "run_id": "run-1"},
    "unknown": [],
    "unknown_calls": [],
  },
  "reported_coverage_unknown": {
    "children": {"coverage": "unknown", "state_counts": {}},
    "consistency": "current",
    "durable": {
      "detach": {"seq": 3},
      "pending_appends": 0,
      "receipts": [{"seq": 2}],
      "status": "observed",
    },
    "journal": {"closed": True, "terminal": {"event": {"type": "stream_complete"}, "seq": 4}},
    "obligations": {"background": None, "session": None},
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "completed", "exit_code": 0, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "completed", "exit_code": 0, "run_id": "run-1"},
    "unknown": [],
    "unknown_calls": [],
  },
  "reported_live_open": {
    "children": {"coverage": "current", "state_counts": {"running": 1}},
    "consistency": "current",
    "durable": {"detach": None, "pending_appends": 0, "receipts": [{"seq": 2}], "status": "observed"},
    "journal": {"closed": False, "terminal": {"event": {"type": "stream_complete"}, "seq": 4}},
    "obligations": {"background": None, "session": None},
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": True,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "completed", "exit_code": 0, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "completed", "exit_code": 0, "run_id": "run-1"},
    "unknown": [],
    "unknown_calls": [],
  },
  "reported_uncommitted": {
    "children": None,
    "consistency": "unknown",
    "durable": {
      "detach": None,
      "event_channel_acknowledgement": {
        "channel_id": "channel",
        "event_count": 3,
        "event_digest": "digest",
      },
      "event_evidence_status": "complete",
      "process_reap": None,
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": False,
    },
    "journal": None,
    "obligations": None,
    "pending_approval": {"count": 0, "refs": []},
    "receipt": {
      "committed": False,
      "source": "autonomous_task_manifest",
      "value": {"disposition": "completed", "exit_code": 0, "run_id": "run-1"},
    },
    "schema_version": 1,
    "source": "workflow",
    "terminal": {"disposition": "completed", "exit_code": 0, "run_id": "run-1"},
    "unknown": [
      "runner:remote",
      "journal:unavailable",
      "children:unknown_epoch",
      "obligations:unavailable",
      "durable_detach:unavailable",
      "terminal_manifest:uncommitted",
    ],
    "unknown_calls": [],
  },
  "running": {
    "children": None,
    "consistency": "unknown",
    "durable": {
      "detach": None,
      "event_channel_acknowledgement": None,
      "event_evidence_status": "complete",
      "process_reap": None,
      "shutdown_window_expiry": None,
      "terminal_manifest_committed": False,
    },
    "journal": None,
    "obligations": None,
    "pending_approval": None,
    "receipt": None,
    "schema_version": 1,
    "source": "workflow",
    "terminal": None,
    "unknown": [
      "runner:remote",
      "journal:unavailable",
      "children:unknown_epoch",
      "obligations:unavailable",
      "durable_detach:unavailable",
      "pending_approval:unavailable",
    ],
    "unknown_calls": [],
  },
}
_HEAD_RUNNER_LEGACY: dict[str, Any] = {
  "children": {
    "children": [],
    "count": 0,
    "coverage": "current",
    "observed_count": 0,
    "state_counts": {
      "awaiting_approval": 0,
      "completed": 0,
      "failed": 0,
      "idle": 0,
      "interrupted": 0,
      "killed": 0,
      "parked": 0,
      "pending": 0,
      "running": 0,
    },
  },
  "consistency": "current",
  "durable": {
    "attach": None,
    "cursor": 1,
    "detach": None,
    "error": None,
    "pending_appends": 0,
    "receipts": [
      {
        "event": {
          "event_schema_version": 2,
          "role": "writer",
          "runner_id": "runner-x",
          "type": "stream_complete",
        },
        "seq": 1,
      },
    ],
    "revision": 1,
    "runner_id": "runner-x",
    "status": "observed",
    "terminal": {
      "event": {
        "event_schema_version": 2,
        "role": "writer",
        "runner_id": "runner-x",
        "type": "stream_complete",
      },
      "seq": 1,
    },
  },
  "journal": {
    "closed": True,
    "cursor": 1,
    "next_seq": 2,
    "revision": 1,
    "terminal": {"event": {"terminal_disposition": "completed", "type": "stream_complete"}, "seq": 1},
  },
  "obligations": {
    "background": {
      "blockers": [],
      "delivery_obligations": {"count": 0, "refs": []},
      "notifications": {"count": 0, "refs": []},
      "pending_acknowledgements": {"count": 0, "refs": []},
      "pending_completion_appends": {"count": 0, "refs": []},
      "pending_initializations": {"count": 0, "refs": []},
    },
    "session": {
      "attach_committed": False,
      "closure": {
        "deferred": False,
        "hook_receipts_staged": None,
        "receipts_staged": None,
        "terminal": None,
      },
      "cursor": 0,
      "detach": None,
      "detach_committed": False,
      "detach_persistence_error": None,
      "detach_persistence_uncertain": False,
      "detach_status": "missing",
      "durable_target": True,
      "receipt_persistence_error": None,
      "receipt_persistence_uncertain": False,
      "required_skill": {
        "enrolled": False,
        "result": None,
        "result_committed": False,
        "result_error": None,
        "result_failure_code": None,
        "result_projected": False,
        "settlement_complete": False,
        "settlement_error": None,
        "skill_run_id": None,
        "started_committed": False,
        "terminal_committed": False,
        "terminal_projected": False,
      },
      "runner_id": "runner-x",
      "status": "observed",
    },
  },
  "pending_approval": {"count": 0, "refs": []},
  "receipt": {
    "refs": [
      {
        "event": {
          "event_schema_version": 2,
          "role": "writer",
          "runner_id": "runner-x",
          "type": "stream_complete",
        },
        "seq": 1,
      },
    ],
    "source": "agent_session_log",
    "status": "observed",
  },
  "schema_version": 1,
  "source": "runner",
  "terminal": {"event": {"terminal_disposition": "completed", "type": "stream_complete"}, "seq": 1},
  "unknown": [],
  "unknown_calls": [],
}
