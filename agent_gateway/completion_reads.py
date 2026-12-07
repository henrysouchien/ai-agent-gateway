"""Versioned raw completion reads composed from the execution owners.

These reads deliberately have no settled/success/quiescent predicate. Missing
process-local owners remain unknown, including after a gateway restart.

An autonomous child is the one process that owns its runners. At exit it
observes them once and reports those raw facts on its root terminal; the run
owner keeps the report on the run record and in its terminal manifest, and the
workflow read presents it once that manifest is committed.
"""
from __future__ import annotations

import json
import logging
import os
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Sequence, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from hank_model_transport.user_runtime_credentials import TookOver, UserRuntimeCredentials

from .autonomous_run_store import AutonomousRunStore, StoredCall
from .runtime_placement import RUNTIME_SESSION_ID_ENV
from .task_registry import TERMINAL_TASK_STATES

_LOGGER = logging.getLogger(__name__)


class CompletionRead(BaseModel):
  model_config = ConfigDict(extra="forbid", strict=True)

  schema_version: Literal[1] = 1
  source: Literal["chat", "workflow", "runner"]
  consistency: Literal["current", "changed", "unknown"]
  terminal: dict[str, Any] | None
  receipt: dict[str, Any] | None
  journal: dict[str, Any] | None
  durable: dict[str, Any] | None
  children: dict[str, Any] | None
  obligations: dict[str, Any] | None
  pending_approval: dict[str, Any] | None
  unknown: list[str]
  # Calls the owner's records show dispatched with no recorded result and whose
  # outcome no owner's record decides. Only the workflow read of a reaped run
  # without the child's report carries any; a live runner's own facts and a
  # child's report cover their in-flight work.
  unknown_calls: list[UnresolvedCall] = Field(default_factory=list)
  # The run owner's facts, each with its basis; the dict fields above are
  # rendered from them. A workflow read is the only read a run owner writes,
  # so it alone carries them. A chat or runner read carries None: no run owner
  # states facts for it, and its receipt is the runner's own session-log
  # receipts (the foundation's "receipt-equivalent for chat"), which no
  # ``ReceiptFact`` writer covers.
  facts: CompletionFacts | None

  @model_validator(mode="after")
  def _facts_exactly_on_the_run_owners_read(self) -> CompletionRead:
    if (self.facts is not None) != (self.source == "workflow"):
      raise ValueError("a completion read carries the run owner's facts exactly when it is the workflow read")
    return self


# The root-terminal field an autonomous child reports its runner facts in.
CHILD_COMPLETION_FIELD = "child_completion"
# The unknown a run's completion read names when the owner recorded that its
# child never answered the cancel's shutdown window: final by the owner's record.
SHUTDOWN_WINDOW_EXPIRED = "child_completion:shutdown_window_expired"
# A reaped run's obligations: what its runner still owed in process (background
# work, session settlement) ended, unfulfilled, with its fenced process group.
# The owner saw no counts; it records only that the runner holding them is gone.
OBLIGATIONS_ENDED_WITH_REAPED_RUNNER: dict[str, str] = {
  "source": "autonomous_registry", "status": "ended_unfulfilled_with_reaped_runner",
}


# The bases a completion fact can rest on. ``child_report`` is the child's
# report of its own runners on its root terminal; ``observed_kill`` the
# reaper's observation that the owned process exited after a confirmed group
# kill, with the terminal manifest committed; ``observed_empty`` a probe of the
# recorded group answered "no such process" (the rehydrating owner's probe, or
# the reaper's, when its group kill was not confirmed). ``observed_empty``
# speaks for the child's recorded process group only: processes the child
# starts in their own groups (``run_bash``'s shell, the read-only file tools'
# worker) are ended by their lifeline watcher when the child dies, promptly
# but not synchronously with the reap or the probe, not by this observation.
# ``observed_reboot`` the recorded boot identity differs from this host's.
# The others are handed or absent:
# ``fenced_by_epoch`` a later writer epoch fences the run's writes,
# ``instance_lifetime_bound`` the placement's lifetime bound has passed,
# ``none`` nothing supports more than unknown.
ObservedBasis = Literal["child_report", "observed_kill", "observed_empty", "observed_reboot", "observed_local_stop"]
# The observed bases on which the runner's process group is gone.
_GROUP_GONE: frozenset[str] = frozenset({"observed_kill", "observed_empty", "observed_reboot"})

# Who wrote a run's terminal record, as the record stores it. The reaper (and
# every other commit the live owner makes) is ``owner_reap``; the owner that
# rehydrated the run on the same host is ``owner_rehydrate``. A successor
# holding a handed fence for an earlier epoch is ``successor``.
TerminalWriter = Literal["owner_reap", "owner_rehydrate", "successor"]
# An observation the rehydrating owner made that the run's recorded process
# group is gone: a probe of it answered "no such process", or the host's boot
# identity is no longer the one the group was claimed in. Stored with the run;
# the facts' bases are these names.
GroupObservation = Literal["observed_empty", "observed_reboot"]
# A handed fence is not a process-group observation.
TerminalBasis = Literal["fenced_by_epoch"]


def parse_stored_terminal_writer(raw: object) -> TerminalWriter | None:
  """Parse a stored terminal writer once, at the manifest's entry; None when the record names none.

  Raises ``ValueError`` on any value that is not a writer.
  """
  if raw is None:
    return None
  for writer in get_args(TerminalWriter):
    if raw == writer:
      return writer
  raise ValueError(f"not a terminal writer: {raw!r}")


def parse_stored_group_observation(raw: object) -> GroupObservation | None:
  """Parse a stored group observation once, at the manifest's entry; None when none was made.

  Raises ``ValueError`` on any value that is not an observation.
  """
  if raw is None:
    return None
  for observation in get_args(GroupObservation):
    if raw == observation:
      return observation
  raise ValueError(f"not a group observation: {raw!r}")


def parse_stored_terminal_basis(raw: object) -> TerminalBasis | None:
  """Parse the handed basis of a terminal record; None on records written without one."""
  if raw is None:
    return None
  if raw == "fenced_by_epoch":
    return "fenced_by_epoch"
  raise ValueError(f"not a terminal basis: {raw!r}")


def _refuse_unsupported(
  fact: str, state: str, basis: str, allowed: dict[str, frozenset[str]],
) -> None:
  if basis not in allowed[state]:
    raise ValueError(f"{fact} {state!r} cannot rest on basis {basis!r}")


# The documented bound on how long an instance can still run (governing design
# docs/design/run-owner-records-across-a-runtime-replacement-2026-11-11.md §3,
# the `live_children_unknown` row): `instance_seen_at` + the lifetime cap in force
# + 15 s of termination. The placement hands the inputs; a clause clears only
# when the edge's own clock, read through the stored ``EdgeClock``, is past that
# moment with the stamps' error terms moved to their unfavourable edges
# (``_lifetime_bound_has_passed``), so it never clears while the old instance may
# still be running.
INSTANCE_TERMINATION_WINDOW_SECONDS = 15

BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")


class LifetimeBound(BaseModel):
  """The placement's bound on how long an instance it saw can still run.

  The instance was seen at ``instance_seen_at`` (the edge's clock) under a
  lifetime cap of ``lifetime_cap_seconds``. ``passes_at`` is the moment on the
  edge's clock, before error terms: ``instance_seen_at`` + the cap + the 15 s
  termination window. ``instance_seen_maxerror_s`` is the kernel's maximum
  error of ``instance_seen_at``'s clock read; None on a row recorded without
  one, which never clears.
  """

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  instance_seen_at: float
  lifetime_cap_seconds: int
  passes_at: float
  instance_seen_maxerror_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class EdgeClock(BaseModel):
  """The edge's send stamp of the bootstrap with the successor's receipt of it.

  ``edge_sent_at`` is the edge's clock when it sent the bootstrap and
  ``edge_sent_maxerror_s`` the kernel's maximum error of that read.
  ``received_monotonic`` is the runtime's ``time.monotonic()`` when it first
  accepted the bootstrap, on the boot named by ``boot_id``; a monotonic value
  is comparable only on that boot. ``session_id`` names the instance the stamp
  was received in: the edge mints ``<handle>:<uuid4>`` once per bootstrap body,
  and builds a body only for a new instance (a re-send reuses it). A session
  handle alone does not name one instance (AgentCore can give a session a new
  microVM), and snapshot-restored instances can share a ``boot_id``, so the
  instance is named by the edge's nonce, never by the guest. A stamp recorded
  without one reads as no instance and never clears.
  """

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  edge_sent_at: float = Field(allow_inf_nan=False)
  edge_sent_maxerror_s: float = Field(ge=0, allow_inf_nan=False)
  received_monotonic: float = Field(allow_inf_nan=False)
  boot_id: str = Field(min_length=1)
  session_id: str | None = Field(default=None, min_length=1)


def read_edge_clock(path: Path) -> EdgeClock | None:
  """The edge clock file the runtime adapter wrote, or None; never raises.

  None when the file is absent (no boot id was readable when the bootstrap
  was accepted, or the runtime is not placed), and, with one warning, when it
  cannot be read or is not a well-formed stamp.
  """
  try:
    raw = path.read_text(encoding="utf-8")
  except FileNotFoundError:
    return None
  except (OSError, UnicodeError) as exc:
    _LOGGER.warning("edge clock file unreadable, so no edge clock is held: error=%s", type(exc).__name__)
    return None
  try:
    return EdgeClock.model_validate(json.loads(raw))
  except ValueError:
    _LOGGER.warning("edge clock file malformed, so no edge clock is held")
    return None


class HandedEpochFacts(BaseModel):
  """What the placement handed the run owner about the epoch it writes under.

  Built once from the runtime bundle and the edge clock file beside it;
  ``predecessor_bound`` is None when the placement recorded no predecessor
  instance or no lifetime cap for it, ``edge_clock`` None when no edge clock
  was recorded or it is unreadable.
  """

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  writer_epoch: int = Field(ge=1)
  took_over: TookOver
  predecessor_released: bool
  fence: bool
  predecessor_bound: LifetimeBound | None
  edge_clock: EdgeClock | None = None
  placement: Literal["local", "agentcore"] | None = None
  predecessor_stopped_generation: int | None = None


def handed_epoch_from_bundle(
  bundle: UserRuntimeCredentials, edge_clock: EdgeClock | None = None,
) -> HandedEpochFacts | None:
  """The epoch facts a bundle hands, or None when it hands none.

  ``edge_clock`` is the edge clock the runtime recorded beside the bundle
  (``read_edge_clock``); it is carried, not judged, here.

  ``bundle_from_json`` refuses ``took_over`` and ``predecessor_released`` handed one without
  the other, so a bundle hands both or neither: neither is None, and no fact is defaulted.
  """
  if bundle.took_over is None or bundle.predecessor_released is None:
    return None
  predecessor = bundle.predecessor_instance
  bound = None
  if predecessor is not None and predecessor.max_lifetime_s is not None:
    bound = LifetimeBound(
      instance_seen_at=predecessor.instance_seen_at,
      lifetime_cap_seconds=predecessor.max_lifetime_s,
      passes_at=(
        predecessor.instance_seen_at + predecessor.max_lifetime_s + INSTANCE_TERMINATION_WINDOW_SECONDS
      ),
      instance_seen_maxerror_s=predecessor.instance_seen_maxerror_s,
    )
  return HandedEpochFacts(
    writer_epoch=bundle.generation,
    took_over=bundle.took_over,
    predecessor_released=bundle.predecessor_released,
    fence=bundle.fence,
    predecessor_bound=bound,
    edge_clock=edge_clock,
    placement=bundle.placement,
    predecessor_stopped_generation=bundle.predecessor_stopped_generation,
  )


# Each fact's allowed (state, basis) pairs; any other pair is refused.
_JOURNAL_BASES: dict[str, frozenset[str]] = {
  "closed": frozenset({"child_report", *_GROUP_GONE, "fenced_by_epoch"}),
  "open": frozenset({"child_report"}),
  "unknown": frozenset({"child_report", "none"}),
}
_CHILDREN_BASES: dict[str, frozenset[str]] = {
  "none_live": frozenset({"child_report", *_GROUP_GONE, "observed_local_stop"}),
  "live": frozenset({"child_report"}),
  "past_lifetime_bound": frozenset({"instance_lifetime_bound"}),
  # A gone group with a call that may have started a process outside it, or a
  # fence that stops the runner's writes but not the runner.
  "unknown": frozenset({"child_report", "observed_kill", "observed_empty", "fenced_by_epoch", "none"}),
}
_OBLIGATIONS_BASES: dict[str, frozenset[str]] = {
  "reported": frozenset({"child_report"}),
  "ended_with_runner": frozenset({*_GROUP_GONE, "instance_lifetime_bound"}),
  "unknown": frozenset({"none"}),
}
_DETACH_BASES: dict[str, frozenset[str]] = {
  "detached": frozenset({"child_report"}),
  "ended_by_reap": frozenset(_GROUP_GONE),
  "not_seen": frozenset({"child_report", "none"}),
}


class JournalFact(BaseModel):
  """Whether the run's journal ended, and what says so."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  state: Literal["closed", "open", "unknown"]
  basis: ObservedBasis | Literal["fenced_by_epoch", "none"]

  @model_validator(mode="after")
  def _basis_supports_state(self) -> JournalFact:
    _refuse_unsupported("journal", self.state, self.basis, _JOURNAL_BASES)
    return self


class ReceiptFact(BaseModel):
  """The run owner's committed terminal record: who wrote it and what it saw.

  ``results`` and ``acknowledgement`` say what the writer saw, for every
  writer: ``reported``/``acknowledged`` only where it took the child's report
  or the channel's acknowledgement, ``not_seen`` otherwise; never "no
  results". A missing receipt has no writer and saw nothing.

  ``not_named`` is a committed terminal record that does not name who
  committed it: the record exists and says nothing of its writer. Every
  record written before terminal commits named their writer is one, unless
  it holds the reaper's reap. Every new terminal commit names its writer
  (``TerminalWriter``), so none reads ``not_named``; a run the rehydrating
  owner rewrote ``interrupted`` before that, with no reap, loads as having
  no terminal record (``missing``): nothing shows an owner wrote it on an
  observation.
  """

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  state: Literal["recorded", "missing"]
  written_by: Literal["owner_reap", "owner_rehydrate", "successor", "not_named"] | None
  writer_epoch: int | None
  results: Literal["reported", "not_seen"]
  acknowledgement: Literal["acknowledged", "not_seen"]

  @model_validator(mode="after")
  def _writer_supports_state(self) -> ReceiptFact:
    if (self.state == "recorded") != (self.written_by is not None):
      raise ValueError("a receipt is recorded exactly when it names its writer")
    if self.state == "missing" and (
      self.writer_epoch is not None or self.results != "not_seen" or self.acknowledgement != "not_seen"
    ):
      raise ValueError("a missing receipt has no writer epoch and saw nothing")
    if self.written_by == "successor" and self.writer_epoch is None:
      raise ValueError("a successor writes only holding its handed writer epoch")
    if self.written_by == "not_named" and self.writer_epoch is not None:
      raise ValueError("a record that names no writer names no writer epoch")
    return self


class ChildrenFact(BaseModel):
  """Whether processes the run started may still live, and what says so.

  ``outside_group`` is whether a process outside the owned group may live: it
  is ``none`` exactly when no child is live or the lifetime bound has passed.
  ``bound`` is the handed bound, exactly on ``past_lifetime_bound``.
  """

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  state: Literal["none_live", "live", "past_lifetime_bound", "unknown"]
  basis: ObservedBasis | Literal["instance_lifetime_bound", "fenced_by_epoch", "none"]
  outside_group: Literal["none", "unknown"]
  bound: LifetimeBound | None

  @model_validator(mode="after")
  def _basis_supports_state(self) -> ChildrenFact:
    _refuse_unsupported("children", self.state, self.basis, _CHILDREN_BASES)
    if (self.outside_group == "none") != (self.state in {"none_live", "past_lifetime_bound"}):
      raise ValueError("no process outside the group is stated exactly when no child is live or the bound passed")
    if (self.bound is not None) != (self.state == "past_lifetime_bound"):
      raise ValueError("children carry a lifetime bound exactly when it has passed")
    return self


class ObligationsFact(BaseModel):
  """What the runner still owed in process, and what says so."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  state: Literal["reported", "ended_with_runner", "unknown"]
  basis: ObservedBasis | Literal["instance_lifetime_bound", "none"]

  @model_validator(mode="after")
  def _basis_supports_state(self) -> ObligationsFact:
    _refuse_unsupported("obligations", self.state, self.basis, _OBLIGATIONS_BASES)
    return self


class DetachFact(BaseModel):
  """Whether the runner's durable writer detached, and what says so."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  state: Literal["detached", "ended_by_reap", "not_seen"]
  basis: ObservedBasis | Literal["none"]

  @model_validator(mode="after")
  def _basis_supports_state(self) -> DetachFact:
    _refuse_unsupported("detach", self.state, self.basis, _DETACH_BASES)
    return self


class CompletionFacts(BaseModel):
  """A run's completion as separate facts, each stated with its own basis."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  journal: JournalFact
  receipt: ReceiptFact
  children: ChildrenFact
  obligations: ObligationsFact
  detach: DetachFact


class RunnerCompletionFacts(BaseModel):
  """One runner's raw owner reads, observed twice by the process that owns it."""

  model_config = ConfigDict(extra="forbid", strict=True)

  changed: bool
  journal: dict[str, Any] | None
  durable: dict[str, Any] | None
  children: dict[str, Any] | None
  obligations: dict[str, Any]
  unknown: list[str]


class ChildCompletion(BaseModel):
  """An autonomous child's report of its runners, parsed once at each entry.

  ``complete`` carries every runner the child built, in build order. The other
  statuses are named unknowns and carry none: ``missing`` (the root terminal
  had no report), ``malformed`` (the report failed this model) and
  ``exceeds_frame`` (the report did not fit the event channel's frame bound).
  """

  model_config = ConfigDict(extra="forbid", strict=True)

  schema_version: Literal[1]
  status: Literal["complete", "missing", "malformed", "exceeds_frame"]
  runners: list[RunnerCompletionFacts] | None

  @model_validator(mode="after")
  def _runners_exactly_when_complete(self) -> ChildCompletion:
    if (self.status == "complete") != (self.runners is not None):
      raise ValueError("child completion carries runners exactly when complete")
    return self


class ShutdownWindowExpiry(BaseModel):
  """The run owner's record that a cancel's shutdown window closed unanswered.

  The child delivered no acknowledged root terminal within ``window_seconds``
  of the cancel's shutdown request, so the owner interrupted its channel and
  ended its process group; the child's own facts cannot now arrive. What the
  reaper then established about the process it ended is the run's
  ``ProcessReap``.
  """

  model_config = ConfigDict(extra="forbid", strict=True)

  schema_version: Literal[2]
  window_seconds: float


# What the run's approval row says about a call: ``not_gated`` (this call's row
# names no approval, or the named approval is not this run's), ``not_run`` (its
# row never let it run: created, pending, denied or expired), ``let_run``
# (approved or auto-approved: it may have run), ``unavailable`` (the approval
# store could not be read).
CallApproval = Literal["not_gated", "not_run", "let_run", "unavailable"]


class UnresolvedCall(BaseModel):
  """A call the run owner's rows show reported with no outcome: dispatched with no result known, or parked.

  ``tool_risk`` is the product risk owner's classification the owner stamped
  on the row when it recorded the call; ``approval`` what the run's approval
  row says about it.
  """

  model_config = ConfigDict(extra="forbid", strict=True)

  tool_call_id: str
  tool_name: str | None
  tool_risk: Literal["read_only", "idempotent_write", "side_effecting"]
  approval: CallApproval

  def outcome_decided(self) -> bool:
    """Whether an owner's record, not this call's missing result, decides its outcome.

    A read has no outcome; a call its approval row never let run did not run.
    """
    return self.tool_name == "request_input" or self.tool_risk == "read_only" or self.approval == "not_run"


# Why a reaped child's interrupted calls are not known: the run owner's call
# rows could not be read (``unreadable``). ``calls_unclassified`` is no longer
# produced; it stays in the literal because stored reaps carry it. Either leaves
# the calls and children unknown.
CallsNotKnown = Literal["unreadable", "calls_unclassified"]


def _no_child_outside_the_group(calls: list[UnresolvedCall] | CallsNotKnown) -> bool:
  """Whether a fenced run can have started no process outside its owned group.

  Every call in flight at the kill is one an owner's record decides (the
  facts state the assumption: a read-only call starts nothing that outlives
  it, a call its approval row never let run started nothing).
  """
  return isinstance(calls, list) and all(call.outcome_decided() for call in calls)


class ProcessReap(BaseModel):
  """The reaper's own observation of the owned process, made as it settles the run.

  Recorded by the reaper for every run it settles and persisted with the
  terminal manifest: ``child_exit_status`` is the exit status the sentinel
  reported for the child (None when no status arrived, the sentinel ended
  with its child, or none was recorded: a schema-1 expiry); ``process_reaped``
  that the reaper observed the owned process exit; ``group_kill_confirmed``
  that the owner delivered SIGKILL to the owned process group while it was
  verified live, by whichever of its paths sent it (the reaper's final kill,
  a gateway shutdown at its grace expiry, a cancel at its window expiry);
  False when no kill found the group live (it had already exited, or the
  signal failed); ``group_observation`` ``observed_empty`` when the reaper
  reaped the leader without confirming a group kill and a bounded probe of the
  recorded group then answered "no such process" (a child that exited by
  itself, or a group the kill found already gone, may have left descendants;
  the probe says they are gone), None when no probe was made (the kill was
  confirmed), or it answered alive or "not permitted", or the group was not
  recorded; ``unresolved_calls`` the
  calls the run owner's call rows show reported with no outcome, read once the
  process was gone, or why they are not known
  (``CallsNotKnown``). A run settled before this record existed, or by a
  reaper that crashed, has none. Schemas 1 and 2 load at the manifest entry
  (``parse_stored_process_reap``): schema 1 stored ``None`` for calls not
  known, schema 2 had no ``group_observation``.
  """

  model_config = ConfigDict(extra="forbid", strict=True)

  schema_version: Literal[3]
  child_exit_status: int | None
  process_reaped: bool
  group_kill_confirmed: bool
  group_observation: Literal["observed_empty"] | None
  unresolved_calls: list[UnresolvedCall] | CallsNotKnown


class _ProcessReapV2(BaseModel):
  """A reap as stored before the reaper's probe of the group was recorded."""

  model_config = ConfigDict(extra="forbid", strict=True)

  schema_version: Literal[2]
  child_exit_status: int | None
  process_reaped: bool
  group_kill_confirmed: bool
  unresolved_calls: list[UnresolvedCall] | CallsNotKnown


class _ProcessReapV1(BaseModel):
  """A reap as stored before the reason calls are not known was recorded."""

  model_config = ConfigDict(extra="forbid", strict=True)

  schema_version: Literal[1]
  child_exit_status: int | None
  process_reaped: bool
  group_kill_confirmed: bool
  unresolved_calls: list[UnresolvedCall] | None


def parse_stored_process_reap(raw: object) -> ProcessReap:
  """Parse a stored reap once, at the manifest's entry.

  Schema 1 stored ``None`` when the reaper could not read the child's session
  log; it loads as ``unreadable``, the reason that record gave. Schema 2 had no
  probe of the group; it loads with ``group_observation`` None, so no stored
  run changes meaning. Any value off these three schemas raises
  ``ValidationError``.
  """
  if isinstance(raw, dict) and raw.get("schema_version") == 1:
    stored_v1 = _ProcessReapV1.model_validate(raw)
    return ProcessReap(
      schema_version=3, child_exit_status=stored_v1.child_exit_status,
      process_reaped=stored_v1.process_reaped, group_kill_confirmed=stored_v1.group_kill_confirmed,
      group_observation=None,
      unresolved_calls="unreadable" if stored_v1.unresolved_calls is None else stored_v1.unresolved_calls,
    )
  if isinstance(raw, dict) and raw.get("schema_version") == 2:
    stored_v2 = _ProcessReapV2.model_validate(raw)
    return ProcessReap(
      schema_version=3, child_exit_status=stored_v2.child_exit_status,
      process_reaped=stored_v2.process_reaped, group_kill_confirmed=stored_v2.group_kill_confirmed,
      group_observation=None, unresolved_calls=stored_v2.unresolved_calls,
    )
  return ProcessReap.model_validate(raw)


class _ShutdownWindowExpiryV1(BaseModel):
  """A cancel's expiry as stored before the reaper's observation became ``ProcessReap``."""

  model_config = ConfigDict(extra="forbid", strict=True)

  schema_version: Literal[1]
  window_seconds: float
  process_reaped: bool | None
  group_kill_confirmed: bool | None


def parse_stored_shutdown_window_expiry(raw: object) -> tuple[ShutdownWindowExpiry, ProcessReap | None]:
  """Parse a stored expiry once, at the manifest's entry.

  Schema 1 carried the reaper's two fields inside the expiry; they load as the
  ``ProcessReap`` they were, with nothing added (no exit status was recorded
  and no session log was read then: its calls are ``unreadable``), or none
  when the reaper never settled the run.
  Any value off both schemas raises ``ValidationError``.
  """
  if isinstance(raw, dict) and raw.get("schema_version") == 1:
    stored = _ShutdownWindowExpiryV1.model_validate(raw)
    reap = (
      None if stored.process_reaped is None or stored.group_kill_confirmed is None
      else ProcessReap(
        schema_version=3, child_exit_status=None, process_reaped=stored.process_reaped,
        group_kill_confirmed=stored.group_kill_confirmed, group_observation=None,
        unresolved_calls="unreadable",
      )
    )
    return ShutdownWindowExpiry(schema_version=2, window_seconds=stored.window_seconds), reap
  return ShutdownWindowExpiry.model_validate(raw), None


async def read_unresolved_calls(
  store: AutonomousRunStore,
  control_run_id: str,
  approval_of: Callable[[StoredCall], Awaitable[CallApproval]],
) -> list[UnresolvedCall] | CallsNotKnown:
  """The calls a reaped run's child reported and never recorded an outcome for.

  Read from the run owner's call rows (``autonomous_calls``): the child reports
  each call before it dispatches, and the owner wrote the row before the call
  could run. A row with no outcome is a call dispatched with no result known,
  or parked on an approval; ``approval_of`` answers for one stored call from
  the run's approval rows, by the approval id its row names. A run's rows are its own by ``control_run_id``: a
  continuation's approved call is a row of the successor's run. A reaped run
  with no rows made no calls. ``unreadable`` when the store could not be read.
  Never an exception, so the reaper always settles the run.
  """
  try:
    return [
      UnresolvedCall.model_validate({
        "tool_call_id": row.tool_call_id,
        "tool_name": row.tool_name,
        "tool_risk": row.tool_risk,
        "approval": await approval_of(row),
      })
      for row in store.unresolved_calls(control_run_id)
    ]
  except Exception:
    _LOGGER.exception("Reaped run's call rows could not be read for unresolved calls")
    return "unreadable"


def _observe(
  name: str,
  read: Callable[[], Any],
  unknown: list[str],
) -> Any:
  try:
    return read()
  except Exception as exc:
    # A degraded read is data, not evidence that the obligation disappeared.
    unknown.append(f"{name}:{type(exc).__name__}")
    return None


def _runner_sources(runner: Any, journal: Any) -> tuple[dict[str, Any], Any]:
  unknown: list[str] = []
  background = _observe("background", lambda: runner.background_completion_read(), unknown)
  children = _observe(
    "children",
    lambda: runner._task_registry.completion_read(
      exclude_task_id=(
        runner._admitted_self_task.task_id
        if runner._admitted_self_task is not None else None
      ),
    ),
    unknown,
  )
  session = _observe("session", lambda: runner.session_completion_read(), unknown)
  journal_read = _observe("journal", lambda: journal.completion_read(), unknown)
  durable_log = _observe("durable_owner", lambda: runner._agent_session_log, unknown)
  if durable_log is None:
    durable = None
    unknown.append(
      "durable:unavailable" if "durable_owner:AttributeError" in unknown
      else "durable:not_configured"
    )
  else:
    durable = _observe(
      "durable",
      lambda: durable_log.completion_read(runner_id=runner._runner_id),
      unknown,
    )
    if durable is not None and durable["status"] in {"unknown", "no_target"}:
      unknown.append(f"durable:{durable['status']}")
  if background is not None:
    for name, value in background[0].items():
      if isinstance(value, dict) and value.get("count") is None:
        unknown.append(f"background:{name}:unavailable")
  if children is not None and children["coverage"] == "unknown":
    unknown.append("children:unknown_epoch")
  facts = {
    "journal": journal_read,
    "durable": durable,
    "children": children,
    "obligations": {
      "background": background[0] if background is not None else None,
      "session": session,
    },
    "unknown": unknown,
  }
  return facts, background[1] if background is not None else None


def _consistency(
  changed: bool,
  unknown: list[str],
) -> Literal["current", "changed", "unknown"]:
  return "changed" if changed else ("unknown" if unknown else "current")


def observe_runner_completion(
  runner: Any,
  *,
  journal: Any | None = None,
) -> RunnerCompletionFacts:
  """Observe once, then detect a changing source without waiting or retrying.

  The native background fence supplies its own fingerprint. Comparing the
  remaining owner reads also covers journal writes, detach and raw task states.
  """
  selected_journal = getattr(runner, "_log", None) if journal is None else journal
  facts, fingerprint = _runner_sources(runner, selected_journal)
  after, after_fingerprint = _runner_sources(runner, selected_journal)
  return RunnerCompletionFacts(
    changed=facts != after or fingerprint != after_fingerprint,
    journal=facts["journal"],
    durable=facts["durable"],
    children=facts["children"],
    obligations=facts["obligations"],
    unknown=list(dict.fromkeys([*facts["unknown"], *after["unknown"]])),
  )


def read_runner_completion(
  runner: Any,
  *,
  journal: Any | None = None,
  pending_approval: dict[str, Any] | None = None,
  source: Literal["chat", "runner"] = "runner",
) -> CompletionRead:
  """Compose one in-process observation with the caller's approval refs.

  No snapshot is promoted to an execution/liveness verdict, and no run owner
  states facts for it (``CompletionRead.facts`` is None).
  """
  observed = observe_runner_completion(runner, journal=journal)
  unknown = list(observed.unknown)
  if pending_approval is None:
    unknown.append("pending_approval:unavailable")
  journal_read = observed.journal
  durable = observed.durable
  return CompletionRead(
    source=source,
    consistency=_consistency(observed.changed, unknown),
    terminal=journal_read["terminal"] if journal_read is not None else None,
    receipt=(
      {
        "source": "agent_session_log", "status": durable["status"],
        "refs": durable["receipts"],
      }
      if durable is not None else None
    ),
    journal=journal_read,
    durable=durable,
    children=observed.children,
    obligations=observed.obligations,
    pending_approval=deepcopy(pending_approval),
    unknown=unknown,
    facts=None,
  )


def _chat_sources(session: Any) -> tuple[Any, dict[str, Any]]:
  refs = [
    {"tool_call_id": entry.get("tool_call_id"), "approval_id": approval_id}
    for approval_id, entry in session.pending_tools.items()
    if entry.get("status") == "approval_pending"
  ]
  turn = session.replayable_turn()
  return turn, {"count": len(refs), "refs": refs}


def read_chat_completion(session: Any) -> CompletionRead:
  turn, pending = _chat_sources(session)
  if turn is not None and turn.runtime_owner is not None:
    runner = turn.runtime_owner
    result = read_runner_completion(
      runner, journal=turn.event_log, pending_approval=pending, source="chat",
    )
    after_turn, after_pending = _chat_sources(session)
    if after_turn is not turn or turn.runtime_owner is not runner or after_pending != pending:
      result = result.model_copy(update={"consistency": "changed"})
    return result
  journal = turn.event_log.completion_read() if turn is not None else None
  return CompletionRead(
    source="chat", consistency="unknown",
    terminal=journal["terminal"] if journal is not None else None,
    receipt=None, journal=journal, durable=None, children=None, obligations=None,
    pending_approval=pending,
    unknown=["runner:unavailable", "children:unknown_epoch", "durable:unavailable"],
    facts=None,
  )


def child_completion_report(runners: Sequence[Any]) -> dict[str, Any]:
  """The report an autonomous child puts on its root terminal at exit.

  Raw facts only: each runner's owners are observed here, once, and nothing
  is judged quiescent or settled.
  """
  return ChildCompletion(
    schema_version=1,
    status="complete",
    runners=[observe_runner_completion(runner) for runner in runners],
  ).model_dump(mode="json")


def child_completion_exceeds_frame() -> dict[str, Any]:
  """The named status a child reports when its facts do not fit one frame."""
  return ChildCompletion(
    schema_version=1, status="exceeds_frame", runners=None,
  ).model_dump(mode="json")


def parse_child_completion(raw: object) -> ChildCompletion:
  """Parse a reported or persisted child completion once, at its entry.

  A report that fails the model is recorded as ``malformed``, never as facts.
  """
  try:
    return ChildCompletion.model_validate(raw)
  except ValidationError:
    return ChildCompletion(schema_version=1, status="malformed", runners=None)


def take_child_completion(terminal: dict[str, Any]) -> ChildCompletion:
  """Remove the child's report from its received root terminal and parse it.

  This is the run owner's channel entry: the terminal it then projects to its
  events and subscribers carries no copy of the report.
  """
  if CHILD_COMPLETION_FIELD not in terminal:
    return ChildCompletion(schema_version=1, status="missing", runners=None)
  return parse_child_completion(terminal.pop(CHILD_COMPLETION_FIELD))


def _reported_runner(
  record: Any,
) -> tuple[RunnerCompletionFacts | None, list[str]]:
  """The child's one runner once its manifest is committed, else why not."""
  if record.terminal_manifest_committed and record.terminal_writer == "successor":
    # A successor did not receive the predecessor's child report or its ACK.
    return None, []
  completion: ChildCompletion | None = record.child_completion
  if completion is None:
    return None, []
  if completion.runners is None:
    return None, [f"child_completion:{completion.status}"]
  if not record.terminal_manifest_committed:
    return None, ["terminal_manifest:uncommitted"]
  if len(completion.runners) != 1:
    # A CompletionRead presents one runner. The manifest keeps every runner
    # the child reported; this read names that it cannot present them.
    return None, [f"child_completion:runners:{len(completion.runners)}"]
  return completion.runners[0], []


def read_workflow_completion(
  record: Any,
  *,
  terminal_receipt: dict[str, Any] | None,
  pending_approval_refs: list[dict[str, Any]] | None,
) -> CompletionRead:
  """Read the existing subprocess record, not an invented in-process runner.

  The terminal manifest and channel acknowledgement are distinct native facts.
  The subprocess's task registry, EventLog and initialization/settlement work
  are not owned by this process and cannot be inferred from its exit status.
  They are read only as the child reported them on its acknowledged root
  terminal, once the terminal manifest holding that report is committed;
  pending approvals are the refs this gateway's approval store holds for the
  run, or unknown (``None``) when no store was reachable. With no usable
  report, the read says what the owner itself recorded: a cancel whose
  shutdown window closed unanswered is its ``ShutdownWindowExpiry`` and is
  named in ``unknown``; the reaper's ``ProcessReap`` is the observation its
  facts rest on. The run owner's facts are worked out first
  (``_workflow_completion_facts``); the fields a read carried before it
  carried facts are rendered from them (``_render_pre_facts_fields``).
  """
  runner, withheld = _reported_runner(record)
  facts = _workflow_completion_facts(record, runner)
  pending_approval = (
    {"count": len(pending_approval_refs), "refs": deepcopy(pending_approval_refs)}
    if pending_approval_refs is not None else None
  )
  approvals_unknown = (
    ["pending_approval:unavailable"] if pending_approval_refs is None else []
  )
  if runner is not None:
    reported = _render_pre_facts_fields(facts, held=runner, terminal_receipt=terminal_receipt)
    unknown = [*runner.unknown, *approvals_unknown]
    return CompletionRead(
      source="workflow", consistency=_consistency(runner.changed, unknown),
      terminal=deepcopy(terminal_receipt), receipt=reported.receipt,
      journal=reported.journal, durable=reported.durable,
      children=reported.children, obligations=reported.obligations,
      pending_approval=pending_approval, unknown=unknown, facts=facts,
    )
  acknowledgement = record.event_channel_acknowledgement
  expiry: ShutdownWindowExpiry | None = record.shutdown_window_expiry
  reap: ProcessReap | None = record.process_reap
  owned = _render_pre_facts_fields(
    facts,
    held={
      "event_evidence_status": record.events_evidence_status,
      "event_channel_acknowledgement": (
        {
          "channel_id": acknowledgement.channel_id,
          "event_count": acknowledgement.event_count,
          "event_digest": acknowledgement.event_digest,
        }
        if acknowledgement is not None else None
      ),
      "shutdown_window_expiry": (
        {"source": "autonomous_registry", **expiry.model_dump(mode="json")}
        if expiry is not None else None
      ),
      "process_reap": (
        {"source": "autonomous_registry", **reap.model_dump(mode="json")}
        if reap is not None else None
      ),
    },
    terminal_receipt=terminal_receipt,
  )
  calls = reap.unresolved_calls if reap is not None else []
  unknown_calls = [call for call in calls if not call.outcome_decided()] if isinstance(calls, list) else []
  unknown = [
    *owned.unknown_named, *withheld, *owned.outside_group_named,
    *([SHUTDOWN_WINDOW_EXPIRED] if expiry is not None else []),
    # A call list the reaper could not read is an undecided tail whether or not the
    # group is known gone: a surviving descendant makes it more open, not less.
    *([f"session_log:{calls}"] if not isinstance(calls, list) else []),
    *approvals_unknown,
  ]
  return CompletionRead(
    source="workflow",
    consistency=_consistency(False, [*unknown, *(call.tool_call_id for call in unknown_calls)]),
    terminal=deepcopy(terminal_receipt), receipt=owned.receipt,
    journal=owned.journal, durable=owned.durable,
    children=owned.children, obligations=owned.obligations,
    pending_approval=pending_approval, unknown=unknown, unknown_calls=unknown_calls, facts=facts,
  )


def _receipt_fact(record: Any) -> ReceiptFact:
  """The run owner's terminal record as the run's record holds it.

  Every terminal commit names its writer with the record
  (``record.terminal_writer``: the live owner's commits, the reaper's among
  them, are ``owner_reap``; the same-host rehydrating owner's, ``owner_rehydrate``;
  a fenced earlier epoch's successor, ``successor``), and the receipt reads
  that name and the successor's stored epoch. A record written before commits named their
  writer carries none: it names the reaper only where it holds the reap (the
  reaper commits the two together, ``AutonomousRegistry._reap_owned_process``)
  and is ``not_named`` otherwise. A run the rehydrating owner rewrote
  ``interrupted`` before commits named their writer is not such a record at
  all: the load reads it as no terminal record (``_task_from_manifest``), as
  nothing shows that an owner wrote it on an observation. What the writer saw
  is what the manifest holds, so it reads the same after a restart: the owner
  keeps the child's report only once the channel's ACK lands and keeps it in
  the manifest, while the ACK itself is held in memory only; a held report is
  the manifest's record of both.
  """
  if not record.terminal_manifest_committed:
    return ReceiptFact(
      state="missing", written_by=None, writer_epoch=None,
      results="not_seen", acknowledgement="not_seen",
    )
  completion: ChildCompletion | None = record.child_completion
  written_by: TerminalWriter | Literal["not_named"] | None = record.terminal_writer
  if written_by is None:
    written_by = "owner_reap" if record.process_reap is not None else "not_named"
  if written_by == "successor":
    return ReceiptFact(
      state="recorded", written_by=written_by, writer_epoch=record.terminal_writer_epoch,
      results="not_seen", acknowledgement="not_seen",
    )
  return ReceiptFact(
    state="recorded", written_by=written_by, writer_epoch=None,
    results="reported" if completion is not None and completion.status == "complete" else "not_seen",
    acknowledgement="acknowledged" if completion is not None else "not_seen",
  )


def _reported_children(children: dict[str, Any] | None) -> ChildrenFact:
  """The child's own children read: none live, some live, or it could not tell."""
  counts = children.get("state_counts") if children is not None else None
  if children is None or children.get("coverage") != "current" or not isinstance(counts, dict):
    return ChildrenFact(state="unknown", basis="child_report", outside_group="unknown", bound=None)
  terminal = {state.value for state in TERMINAL_TASK_STATES}
  live = any(count for state, count in counts.items() if state not in terminal)
  return ChildrenFact(
    state="live" if live else "none_live", basis="child_report",
    outside_group="unknown" if live else "none", bound=None,
  )


def _current_boot_id() -> str | None:
  """This host's boot id, or None when it cannot be read."""
  try:
    boot_id = BOOT_ID_PATH.read_text(encoding="utf-8").strip()
  except (OSError, UnicodeError):
    return None
  return boot_id or None


def _current_session_id() -> str | None:
  """The edge-minted session this instance runs in (``RUNTIME_SESSION_ID_ENV``), or None."""
  return os.environ.get(RUNTIME_SESSION_ID_ENV, "").strip() or None


def _monotonic() -> float:
  return time.monotonic()


def _lifetime_bound_has_passed(bound: LifetimeBound | None, edge_clock: EdgeClock | None) -> bool:
  """Whether the edge's own clock is past the predecessor's lifetime bound, by evidence.

  The edge's clock now is at least ``edge_sent_at`` plus the monotonic time
  since the runtime received that stamp (same instance only), less the stamp's
  maximum error; the predecessor ends at the latest at ``instance_seen_at``
  plus its maximum error, the cap and the termination window. Clears only when
  the first is at least the second. The instance is the edge's session id
  (snapshot-restored instances can share a boot id), with the boot id as well.
  A bound without a recorded maximum error, no edge clock, a stamp without a
  session id, or a different or unreadable session or boot never clears. This
  host's wall clock is not read.
  """
  if bound is None or edge_clock is None or bound.instance_seen_maxerror_s is None:
    return False
  session_id = _current_session_id()
  if edge_clock.session_id is None or session_id is None or session_id != edge_clock.session_id:
    return False
  boot_id = _current_boot_id()
  if boot_id is None or boot_id != edge_clock.boot_id:
    return False
  edge_now_at_least = (
    edge_clock.edge_sent_at + (_monotonic() - edge_clock.received_monotonic) - edge_clock.edge_sent_maxerror_s
  )
  ended_by_at_most = (
    bound.instance_seen_at + bound.instance_seen_maxerror_s
    + bound.lifetime_cap_seconds + INSTANCE_TERMINATION_WINDOW_SECONDS
  )
  return edge_now_at_least >= ended_by_at_most


def _workflow_completion_facts(
  record: Any,
  runner: RunnerCompletionFacts | None,
) -> CompletionFacts:
  """The run owner's facts for one run, each with the basis it rests on.

  ``runner`` is the child's one reported runner once its terminal manifest
  is committed (``_reported_runner``): every fact then rests on that report.
  Without it, the reaper's ``ProcessReap`` is the one observation: the owned
  process seen to exit, SIGKILL delivered to the owned group while it was
  verified live (by whichever of the owner's paths: the reaper's final kill, a
  shutdown's or a cancel's), and the terminal manifest committed is
  ``observed_kill``. A reaped process whose group kill was not confirmed and
  whose reap recorded ``group_observation`` ``observed_empty`` (the reaper's
  bounded probe of the recorded group answered "no such process") ends the same
  facts with that basis; it speaks for the recorded group only, as below. The
  facts end the journal with that manifest, the runner's
  detach and its obligations, and every child in the owned group; a child
  outside the group is ruled out only when every interrupted call is one an
  owner's record decides (a call in flight may have started a process in a
  new session). The rehydrating owner's observation (``record.group_observation``:
  a probe of the recorded group answered "no such process", ``observed_empty``,
  or the host's boot is not the one the group was claimed in,
  ``observed_reboot``) ends the same facts with its own basis; it holds no
  call list, so only a reboot, which ends every process of the old boot,
  rules out a child outside the group. A successor's handed fence closes only the
  journal; children and obligations stay unknown until the stored lifetime bound
  has passed on the edge's own clock (``_lifetime_bound_has_passed``: the stored
  ``EdgeClock`` read on the same boot through ``_monotonic``, with both stamps'
  maximum errors counted against clearing), then they read ``past_lifetime_bound``
  and ``ended_with_runner`` on ``instance_lifetime_bound``. This host's wall
  clock is never used, since no fact bounds its offset from the edge's. A
  successor states no detach. Without any such basis each fact
  rests on nothing.
  """
  receipt = _receipt_fact(record)
  if receipt.written_by == "successor" and record.terminal_basis == "fenced_by_epoch":
    bound: LifetimeBound | None = record.predecessor_bound
    if bound is not None and _lifetime_bound_has_passed(bound, record.edge_clock):
      return CompletionFacts(
        journal=JournalFact(state="closed", basis="fenced_by_epoch"),
        receipt=receipt,
        children=ChildrenFact(
          state="past_lifetime_bound", basis="instance_lifetime_bound", outside_group="none", bound=bound,
        ),
        obligations=ObligationsFact(state="ended_with_runner", basis="instance_lifetime_bound"),
        detach=DetachFact(state="not_seen", basis="none"),
      )
    return CompletionFacts(
      journal=JournalFact(state="closed", basis="fenced_by_epoch"),
      receipt=receipt,
      children=ChildrenFact(
        state="unknown", basis="fenced_by_epoch", outside_group="unknown", bound=None,
      ),
      obligations=ObligationsFact(state="unknown", basis="none"),
      detach=DetachFact(state="not_seen", basis="none"),
    )
  if runner is not None:
    journal = runner.journal
    durable = runner.durable
    return CompletionFacts(
      journal=JournalFact(
        state=(
          "unknown" if journal is None else "closed" if journal.get("closed") is True
          else "open" if journal.get("closed") is False else "unknown"
        ),
        basis="child_report",
      ),
      receipt=receipt,
      children=_reported_children(runner.children),
      obligations=ObligationsFact(state="reported", basis="child_report"),
      detach=DetachFact(
        state="detached" if durable is not None and durable.get("detach") is not None else "not_seen",
        basis="child_report",
      ),
    )
  reap: ProcessReap | None = record.process_reap
  if (
    reap is not None and reap.process_reaped
    and (reap.group_kill_confirmed or reap.group_observation == "observed_empty")
    and record.terminal_manifest_committed
  ):
    basis: Literal["observed_kill", "observed_empty"] = (
      "observed_kill" if reap.group_kill_confirmed else "observed_empty"
    )
    children_known = _no_child_outside_the_group(reap.unresolved_calls)
    return CompletionFacts(
      journal=JournalFact(state="closed", basis=basis),
      receipt=receipt,
      children=ChildrenFact(
        state="none_live" if children_known else "unknown", basis=basis,
        outside_group="none" if children_known else "unknown", bound=None,
      ),
      obligations=ObligationsFact(state="ended_with_runner", basis=basis),
      detach=DetachFact(state="ended_by_reap", basis=basis),
    )
  observation: GroupObservation | None = (
    record.group_observation if record.terminal_manifest_committed else None
  )
  if observation is not None:
    outside_ruled_out = observation == "observed_reboot"
    local_stop = (
      observation == "observed_empty"
      and record.predecessor_stopped_generation is not None
      and record.successor_placement == "local"
      and record.successor_took_over == "termination_proven"
      and record.predecessor_stopped_generation == record.writer_epoch
    )
    outside_ruled_out = outside_ruled_out or local_stop
    return CompletionFacts(
      journal=JournalFact(state="closed", basis=observation),
      receipt=receipt,
      children=ChildrenFact(
        state="none_live" if outside_ruled_out else "unknown",
        basis="observed_local_stop" if local_stop else observation,
        outside_group="none" if outside_ruled_out else "unknown", bound=None,
      ),
      obligations=ObligationsFact(state="ended_with_runner", basis=observation),
      detach=DetachFact(state="ended_by_reap", basis=observation),
    )
  return CompletionFacts(
    journal=JournalFact(state="unknown", basis="none"),
    receipt=receipt,
    children=ChildrenFact(state="unknown", basis="none", outside_group="unknown", bound=None),
    obligations=ObligationsFact(state="unknown", basis="none"),
    detach=DetachFact(state="not_seen", basis="none"),
  )


@dataclass(frozen=True)
class _PreFactsFields:
  """The fields a workflow read carried before it carried facts.

  ``unknown_named`` and ``outside_group_named`` are the names in ``unknown``
  that restate a fact: the first lead the list, the second follow the
  withheld report's names.
  """

  receipt: dict[str, Any] | None
  journal: dict[str, Any] | None
  durable: dict[str, Any] | None
  children: dict[str, Any] | None
  obligations: dict[str, Any] | None
  unknown_named: list[str]
  outside_group_named: list[str]


def _render_pre_facts_fields(
  facts: CompletionFacts,
  *,
  held: RunnerCompletionFacts | dict[str, Any],
  terminal_receipt: dict[str, Any] | None,
) -> _PreFactsFields:
  """Render the receipt, journal, durable, children and obligations dicts, and the unknown names, from the facts.

  ``held`` is what the run owner holds: the child's one reported runner, whose
  facts rest on its report and so render as that report, or the owner's own
  durable entries, beside which each fact renders as the owner's record of it
  or as None and a named unknown. These fields exist so the facts could land
  without changing a reader. They are deleted with this function and its two
  call sites in ``read_workflow_completion`` by the landing that moves their
  last reader, the job's clauses, to the facts.
  """
  receipt = (
    {"source": "autonomous_task_manifest", "value": deepcopy(terminal_receipt),
     "committed": facts.receipt.state == "recorded"}
    if terminal_receipt is not None else None
  )
  if isinstance(held, RunnerCompletionFacts):
    return _PreFactsFields(
      receipt=receipt, journal=deepcopy(held.journal), durable=deepcopy(held.durable),
      children=deepcopy(held.children), obligations=deepcopy(held.obligations),
      unknown_named=[], outside_group_named=[],
    )
  journal_closed = facts.journal.state == "closed"
  children = facts.children
  group_gone = children.basis in _GROUP_GONE
  # Legacy readers cannot express a handed lifetime bound. Keep their children
  # and obligations unknown until they consume the typed facts.
  return _PreFactsFields(
    receipt=receipt,
    journal=(
      {"source": "autonomous_registry", "closed": True, "terminal": deepcopy(terminal_receipt)}
      if journal_closed else None
    ),
    durable={
      "terminal_manifest_committed": facts.receipt.state == "recorded",
      **held,
      "detach": (
        {"source": "autonomous_registry", "ended_by": "reaped_runner"}
        if facts.detach.state == "ended_by_reap" else None
      ),
    },
    children=(
      {"source": "autonomous_registry", "coverage": "current", "live_count": 0, "state_counts": {}}
      if children.state == "none_live"
      else {"source": "autonomous_registry", "coverage": "owned_group_gone", "state_counts": {}}
      if group_gone else None
    ),
    obligations=(
      deepcopy(OBLIGATIONS_ENDED_WITH_REAPED_RUNNER)
      if facts.obligations.state == "ended_with_runner" and facts.obligations.basis in _GROUP_GONE else None
    ),
    unknown_named=[
      *([] if journal_closed else ["runner:remote", "journal:unavailable"]),
      *([] if group_gone else ["children:unknown_epoch"]),
      *(
        ["obligations:unavailable"]
        if facts.obligations.state == "unknown" or facts.obligations.basis == "instance_lifetime_bound" else []
      ),
      *(["durable_detach:unavailable"] if facts.detach.state == "not_seen" else []),
    ],
    outside_group_named=(
      ["children:outside_owned_group"] if group_gone and children.outside_group == "unknown" else []
    ),
  )
