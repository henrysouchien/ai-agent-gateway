"""A child's own completion facts reach the run owner's manifest and read.

The child-side producer (``AutonomousChannelEventOwner``) and the registry's
receive path (``_drain_event_channel``) run here over one real in-process
event-channel pair; the subprocess launch and sentinel are not exercised. The
cancel tests also run the registry's real reaper over ``_OwnedProcess``, the
owned process as the reaper and the owner's signals reach it.
"""
from __future__ import annotations

import asyncio
import json
import signal
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, cast
from control_plane.manifest_helpers import read_run_manifest, store_run_manifest

import pytest

from agent_gateway import AgentRunner, AgentSessionLog, ToolDispatcher, autonomous_runner
from agent_gateway.autonomous_event_channel import (
  create_autonomous_event_channel,
  snapshot_autonomous_event,
)
import agent_gateway.autonomous_event_channel as event_channel
from agent_gateway.autonomous_launch_envelope import AutonomousControlAuthority
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_state import (
  _TASK_MANIFEST_VERSION,
  AutonomousTask,
)
from agent_gateway.completion_reads import (
  read_unresolved_calls,
  CHILD_COMPLETION_FIELD,
  OBLIGATIONS_ENDED_WITH_REAPED_RUNNER,
  CompletionRead,
  child_completion_exceeds_frame,
  child_completion_report,
  GroupObservation,
)
from agent_gateway.control_plane.runs_helpers import _autonomous_run_from_task
from agent_gateway.runner_tool_audit import get_tool_risk_value
from agent_gateway.registry_scope import RegistryScope
from api.agent.autonomous.child_event_delivery import AutonomousChannelEventOwner
from agent.shared import server_policies
from hank_model_transport.policy_imports import configure_server_policy
from gateway_test_support.capability_execution_test_support import (
  stub_bound_capability_execution,
)
from gateway_test_support.run_context_test_support import run_context_for_test
from model_authority.bind import CapabilityBind
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

from .test_completion_reads import _assert_jobs_quiescence_fields
from .test_runner_run_loop import _NoCredentialProvider, _NullMcpClient

_TASK_ID = "bg_7"
_CHANNEL_ID = "ab" * 32
_OWNER = "owner-a"


def _capability_bind() -> CapabilityBind:
  entry = INITIAL_MODEL_REGISTRY.require("anthropic.claude-opus-5")
  return CapabilityBind(
    schema_version="1.0",
    capability_id="session.driver",
    model_key=entry.key,
    provider=entry.provider,
    upstream_model=entry.upstream_model,
    adapter=entry.adapter,
    protocol_profile=entry.protocol_profile,
    route=entry.route,
    effort="high",
    credential_principal="service",
    credential_ref="service:completion-evidence:anthropic",
    run_mode="autonomous",
    registry_revision=INITIAL_MODEL_REGISTRY.revision,
    policy_revision=INITIAL_MODEL_SELECTION_POLICY.revision,
    selection_source="capability_default",
  )


def _log_dir(tmp_path: Path) -> Path:
  log_dir = (tmp_path / "autonomous").resolve()
  log_dir.mkdir(mode=0o700)
  return log_dir


def _record(
  log_dir: Path,
  *,
  task_id: str = _TASK_ID,
  control_run_id: str = "run-7",
  owner: str = _OWNER,
) -> AutonomousTask:
  inbox = log_dir / f"{task_id}.operator-messages.jsonl"
  return AutonomousTask(
    manifest_version=_TASK_MANIFEST_VERSION,
    task_id=task_id,
    control_run_id=control_run_id,
    session_id=task_id,
    channel_id=_CHANNEL_ID,
    owner_user_id=owner,
    user_id=owner,
    raw_user_id=owner,
    user_slug=owner,
    risk_user_id=0,
    user_email=None,
    user_aliases=[owner],
    identity_status="verified",
    role="owner",
    profile="analyst",
    mode="task",
    task="summarize the filing",
    skill=None,
    pack=None,
    deliver=False,
    skill_resume_allowed=False,
    admitted_skill_execution_limits=None,
    context=None,
    ticker=None,
    channel="web",
    dev_mode=False,
    dispatch_scope=None,
    cmd=["python3", "-m", "agent.autonomous", "--profile", "analyst"],
    log_path=log_dir / f"{task_id}.log",
    events_path=log_dir / f"{task_id}.events.jsonl",
    operator_inbox_path=inbox,
    approval_decisions_path=None,
    owner_lease_path=log_dir / f"{task_id}.owner-lease",
    owner_lease_device=1,
    owner_lease_inode=2,
    control_authority=AutonomousControlAuthority(
      control_mode="file",
      admission_ledger_path=str(log_dir / "admission-ledger.sqlite3"),
      admission_ledger_device=1,
      admission_ledger_inode=3,
      operator_inbox_path=str(inbox),
      operator_inbox_device=1,
      operator_inbox_inode=4,
    ),
    started_at=100.0,
    capability_bind=_capability_bind(),
  )


def _finished_runner(
  owner: AutonomousChannelEventOwner,
  session_dir: Path,
  terminal: dict[str, Any],
) -> Any:
  """A runner on the owner's own journal whose run loop has ended."""
  journal = owner.event_log(session_id=_TASK_ID)
  execution = stub_bound_capability_execution(
    provider=_NoCredentialProvider(),
    model="bound-model",
    effort="none",
    auth_config={"api_key": "k"},
  )
  runner = AgentRunner(
    event_log=journal,
    dispatcher=ToolDispatcher(
      capability_bind=execution.bind,
      mcp_client=_NullMcpClient(),
      local_tool_handlers={},
      event_log=journal,
      session_id=_TASK_ID,
      run_context=run_context_for_test(
        registry_scope=RegistryScope("run", "completion-evidence", str(session_dir)),
      ),
    ),
    session_id=_TASK_ID,
    capability_execution=execution,
    allow_stub_response=True,
    get_tool_definitions=lambda: [],
    user_id=_OWNER,
    billing_mode="byok",
    rate_table_version="unknown",
  )
  runner._runner_id = "runner-completion-evidence"
  durable = AgentSessionLog(path=session_dir / "session.jsonl")
  runner._agent_session_log = durable
  journal.append(terminal)
  durable.append_sync({"type": "stream_complete", "runner_id": runner._runner_id, "role": "writer"})
  durable.append_sync({
    "type": "detach", "runner_id": runner._runner_id, "role": "writer", "reason": "completed",
  })
  return runner


def _deliver(
  registry: AutonomousRegistry,
  record: AutonomousTask,
  owner: AutonomousChannelEventOwner,
) -> Any:
  """The child completes while the registry drains, ACKs and keeps its facts."""

  async def run() -> Any:
    drain = asyncio.create_task(registry._drain_event_channel(record.task_id))
    child_acknowledgement = await asyncio.to_thread(owner.complete, 0)
    stream = await drain
    return child_acknowledgement, stream

  return asyncio.run(run())


def _settle_completed(registry: AutonomousRegistry, record: AutonomousTask) -> None:
  """The reaper's own settlement after a clean exit, short of the commit."""
  record.state = "completed"
  record.exit_code = 0
  record.completed_at = 125.0
  registry._apply_terminal_event_state(record)


def _completion(record: AutonomousTask, registry: AutonomousRegistry) -> CompletionRead:
  completion = _autonomous_run_from_task(record, registry=registry, pending_approval_refs=[]).completion
  assert completion is not None
  return completion


def test_child_facts_reach_the_manifest_and_read_identically_after_restart(
  tmp_path: Path,
) -> None:
  log_dir = _log_dir(tmp_path)
  session_dir = tmp_path / "session"
  session_dir.mkdir()
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)
  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    owner = AutonomousChannelEventOwner(pair.child)
    runner = _finished_runner(
      owner, session_dir, {"type": "stream_complete", "terminal_disposition": "completed"},
    )
    owner.bind_runner(runner)
    child_acknowledgement, stream = _deliver(registry, record, owner)
  finally:
    pair.close()

  assert record.event_channel_acknowledgement == child_acknowledgement
  assert record.child_completion is not None
  assert record.child_completion.status == "complete"
  assert record.child_completion.runners is not None
  [reported] = record.child_completion.runners
  # The acknowledged stream carried the report on its root terminal; the
  # events this run projects (its events file and subscribers) carry none.
  assert CHILD_COMPLETION_FIELD in stream.events[-1]
  assert record.event_channel_projected_events[-1]["type"] == "stream_complete"
  assert not any(
    CHILD_COMPLETION_FIELD in event for event in record.event_channel_projected_events
  )

  _settle_completed(registry, record)
  uncommitted = _completion(record, registry)
  assert uncommitted.consistency == "unknown"
  assert uncommitted.journal is None
  assert "terminal_manifest:uncommitted" in uncommitted.unknown

  assert registry._commit_terminal_manifest_or_fence(record) is True
  before = _completion(record, registry)
  _assert_jobs_quiescence_fields(before)
  assert before.journal == reported.journal
  assert before.journal == runner._log.completion_read()
  assert before.children == runner._task_registry.completion_read()
  assert before.durable == runner._agent_session_log.completion_read(runner_id=runner._runner_id)

  manifest = read_run_manifest(log_dir, _TASK_ID)
  assert manifest["state"] == "completed"
  assert manifest["child_completion"] == record.child_completion.model_dump(mode="json")

  restarted = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  rehydrated = restarted._tasks[_TASK_ID]
  assert rehydrated is not record
  assert rehydrated.terminal_manifest_committed is True
  assert rehydrated.child_completion == record.child_completion
  assert _completion(rehydrated, restarted) == before


def test_child_facts_too_large_for_one_frame_arrive_as_a_named_status(
  tmp_path: Path,
) -> None:
  log_dir = _log_dir(tmp_path)
  session_dir = tmp_path / "session"
  session_dir.mkdir()
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  # The terminal alone fits one frame; with the journal's copy of it in the
  # report, the terminal and report together do not.
  terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
    "text": "x" * 1_200_000,
  }
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)
  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    owner = AutonomousChannelEventOwner(pair.child)
    owner.bind_runner(_finished_runner(owner, session_dir, terminal))
    _deliver(registry, record, owner)
  finally:
    pair.close()

  assert record.child_completion is not None
  assert record.child_completion.status == "exceeds_frame"
  assert record.child_completion.runners is None
  assert record.event_channel_projected_events[-1]["text"] == terminal["text"]

  _settle_completed(registry, record)
  assert record.state == "completed"
  assert registry._commit_terminal_manifest_or_fence(record) is True
  read = _completion(record, registry)
  assert read.consistency == "unknown"
  assert read.journal is None
  assert read.unknown[-1] == "child_completion:exceeds_frame"

def _event_frame_bytes(event: dict[str, Any]) -> int:
  snapshot = snapshot_autonomous_event(event)
  return (
    event_channel._EVENT_FRAME_MINIMUM_ENVELOPE_BYTES
    + len(snapshot.event_line_bytes)
    - 1
  )


def _nested_lists(depth: int) -> list[Any]:
  value: Any = 0
  for _ in range(depth):
    value = [value]
  return value


def test_child_facts_past_the_stream_total_arrive_as_a_named_status(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A report that fits one frame but not the remaining aggregate is degraded.

  Before the child stream owned the verdict, the module frame check said the
  report fit and complete() raised on the aggregate bound, so the parent never
  ACKed.
  """
  log_dir = _log_dir(tmp_path)
  session_dir = tmp_path / "session"
  session_dir.mkdir()
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  terminal = {"type": "stream_complete", "terminal_disposition": "completed"}
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)
  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    owner = AutonomousChannelEventOwner(pair.child)
    runner = _finished_runner(owner, session_dir, terminal)
    owner.bind_runner(runner)
    sent = {**terminal, "terminal_reason": None}
    reported = {
      **sent,
      CHILD_COMPLETION_FIELD: child_completion_report([runner]),
    }
    marker = {
      **sent,
      CHILD_COMPLETION_FIELD: child_completion_exceeds_frame(),
    }
    reported_bytes = _event_frame_bytes(reported)
    assert _event_frame_bytes(sent) < reported_bytes
    assert _event_frame_bytes(marker) < reported_bytes
    monkeypatch.setattr(
      event_channel,
      "AUTONOMOUS_EVENT_CHANNEL_MAX_EVENT_BYTES",
      reported_bytes - 1,
    )
    child_acknowledgement, _stream = _deliver(registry, record, owner)
  finally:
    pair.close()

  assert record.event_channel_acknowledgement == child_acknowledgement
  assert record.child_completion is not None
  assert record.child_completion.status == "exceeds_frame"
  assert record.child_completion.runners is None


def test_child_facts_past_the_nesting_bound_arrive_as_a_named_status(
  tmp_path: Path,
) -> None:
  """A report nested past the channel bound is degraded and still ACKed.

  Before nesting was a bounds error, the frame check reported the report as
  fitting and complete() raised, so the parent never ACKed.
  """
  log_dir = _log_dir(tmp_path)
  session_dir = tmp_path / "session"
  session_dir.mkdir()
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  terminal = {"type": "stream_complete", "terminal_disposition": "completed"}
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)
  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    owner = AutonomousChannelEventOwner(pair.child)
    runner = _finished_runner(owner, session_dir, terminal)
    runner._log._entries[-1].event["deep"] = _nested_lists(
      event_channel._MAX_JSON_NESTING,
    )
    owner.bind_runner(runner)
    child_acknowledgement, _stream = _deliver(registry, record, owner)
  finally:
    pair.close()

  assert record.event_channel_acknowledgement == child_acknowledgement
  assert record.child_completion is not None
  assert record.child_completion.status == "exceeds_frame"
  assert record.child_completion.runners is None


def test_run_for_owner_answers_another_owners_run_as_missing(tmp_path: Path) -> None:
  log_dir = _log_dir(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  mine = _record(log_dir)
  theirs = _record(log_dir, task_id="bg_8", control_run_id="run-8", owner="owner-b")
  registry._tasks[mine.task_id] = mine
  registry._tasks[theirs.task_id] = theirs

  assert registry.run_for_owner("run-7", _OWNER) is mine
  assert registry.run_for_owner("run-8", _OWNER) is None
  assert registry.run_for_owner("run-missing", _OWNER) is None
  assert registry.run_for_owner("run-8", "owner-b") is theirs
  assert registry.runs_for_owner(_OWNER) == [mine]
  assert registry.runs_for_owner("owner-b") == [theirs]
  assert registry.runs_for_owner("owner-c") == []


class _OwnedProcess:
  """The owned process as the reaper and the run owner's signals reach it.

  ``answer`` is the child's handling of a shutdown request, started on
  SIGTERM; it returns the exit code. SIGKILL ends the process. Every delivered
  signal is kept, in order. A probe (signal 0) is counted, not kept: once the
  leader has exited it answers as the group does, ``group_probe_error`` raised
  ("no such process" by default: the group is gone) or, when that is None, nothing
  (a descendant keeps the group alive).
  """

  pid = 7_007

  def __init__(
    self,
    answer: Callable[[], Awaitable[int]] | None = None,
    *,
    group_probe_error: type[OSError] | None = ProcessLookupError,
  ) -> None:
    self.returncode: int | None = None
    self.signals: list[int] = []
    self.probes = 0
    self.group_probe_error = group_probe_error
    self._answer = answer
    self._answering: asyncio.Task[None] | None = None
    self._exited = asyncio.Event()

  def deliver(self, signal_number: int) -> None:
    if signal_number == 0:
      self.probes += 1
      if self.returncode is not None and self.group_probe_error is not None:
        raise self.group_probe_error()
      return
    self.signals.append(signal_number)
    if signal_number == signal.SIGKILL:
      self.exit(-signal.SIGKILL)
    elif self._answer is not None and self._answering is None:
      self._answering = asyncio.get_running_loop().create_task(self._run_answer())

  async def _run_answer(self) -> None:
    assert self._answer is not None
    self.exit(await self._answer())

  def exit(self, returncode: int) -> None:
    if self.returncode is None:
      self.returncode = returncode
      self._exited.set()

  async def wait(self) -> int:
    await self._exited.wait()
    assert self.returncode is not None
    return self.returncode


def _own(
  monkeypatch: pytest.MonkeyPatch,
  record: AutonomousTask,
  process: _OwnedProcess,
) -> None:
  """The record owns ``process`` as its private process group."""
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(
    autonomous_runner,
    "_signal_process_group",
    lambda _group, signal_number: process.deliver(signal_number),
  )
  record.proc = process
  record.process_group_pid = process.pid
  record.process_group_id = process.pid


def _supervise(registry: AutonomousRegistry, record: AutonomousTask) -> None:
  """Start the run owner's drain and reaper over the record's channel and process."""
  record.event_channel_task = asyncio.create_task(
    registry._drain_event_channel(record.task_id),
  )
  record.reaper_task = asyncio.create_task(registry._reap(record.task_id))


def test_a_cancel_while_the_drain_holds_the_terminal_keeps_the_childs_facts(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The cancel lands between the child's root terminal and its ACK."""
  log_dir = _log_dir(tmp_path)
  session_dir = tmp_path / "session"
  session_dir.mkdir()
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)
  original_record_event = registry._record_and_publish_event

  async def scenario() -> tuple[Any, dict[str, Any]]:
    holding = asyncio.Event()
    release = asyncio.Event()

    async def pause_at_the_terminal(
      run: AutonomousTask, event: dict[str, Any], **kwargs: Any,
    ) -> dict[str, Any] | None:
      if event.get("type") == "stream_complete":
        holding.set()
        await release.wait()
      return await original_record_event(run, event, **kwargs)

    monkeypatch.setattr(registry, "_record_and_publish_event", pause_at_the_terminal)
    process = _OwnedProcess()
    _own(monkeypatch, record, process)
    owner = AutonomousChannelEventOwner(pair.child)
    owner.bind_runner(_finished_runner(
      owner, session_dir, {"type": "stream_complete", "terminal_disposition": "completed"},
    ))

    async def child_finishes() -> Any:
      acknowledgement = await asyncio.to_thread(owner.complete, 0)
      process.exit(0)
      return acknowledgement

    _supervise(registry, record)
    child = asyncio.create_task(child_finishes())
    await holding.wait()
    cancel = asyncio.create_task(registry.cancel(record.task_id))
    await asyncio.sleep(0)
    # The drain holds the child's terminal: the cancel requests nothing and
    # waits for the run the child is already settling.
    assert not cancel.done()
    assert record.cancellation_requested is False
    assert process.signals == []
    release.set()
    child_acknowledgement = await child
    status = await cancel
    return child_acknowledgement, status

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    child_acknowledgement, status = asyncio.run(scenario())
  finally:
    pair.close()

  assert status["state"] == "completed"
  assert record.event_channel_acknowledgement == child_acknowledgement
  assert record.child_completion is not None
  assert record.child_completion.status == "complete"
  assert record.cancellation_requested is False
  # The reaper's group fence after the clean exit found no live process.
  assert isinstance(record.proc, _OwnedProcess)
  assert record.proc.signals == []
  _assert_jobs_quiescence_fields(_completion(record, registry))


def test_a_cancelled_child_that_answers_its_shutdown_keeps_its_facts_and_ends_killed(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  log_dir = _log_dir(tmp_path)
  session_dir = tmp_path / "session"
  session_dir.mkdir()
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)
  acknowledgements: list[Any] = []

  async def scenario() -> dict[str, Any]:
    owner = AutonomousChannelEventOwner(pair.child)
    owner.bind_runner(_finished_runner(
      owner, session_dir, {"type": "stream_complete", "terminal_disposition": "completed"},
    ))

    async def handle_shutdown() -> int:
      # The child's SIGTERM handler: its terminal names the signal and
      # carries its runner facts, under the owner's ACK.
      acknowledgements.append(await asyncio.to_thread(
        owner.complete_error, SystemExit(143), shutdown_signal={"signal_name": "SIGTERM"},
      ))
      return 143

    _own(monkeypatch, record, _OwnedProcess(handle_shutdown))
    _supervise(registry, record)
    return await registry.cancel(record.task_id)

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    status = asyncio.run(scenario())
  finally:
    pair.close()

  assert status["state"] == "killed"
  assert isinstance(record.proc, _OwnedProcess)
  # Shutdown was requested once; the channel was never interrupted.
  assert record.proc.signals == [signal.SIGTERM]
  assert record.event_channel_acknowledgement == acknowledgements[0]
  assert record.event_channel_projected_events[-1]["terminal_disposition"] == "interrupted"
  assert record.child_completion is not None
  assert record.child_completion.status == "complete"
  assert record.shutdown_window_expiry is None
  _assert_jobs_quiescence_fields(_completion(record, registry))


def test_an_unanswered_shutdown_window_is_recorded_and_reads_non_current(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  log_dir = _log_dir(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)
  monkeypatch.setattr(autonomous_runner, "_CANCEL_SHUTDOWN_WINDOW_SECONDS", 0.05)
  monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.05)

  async def scenario() -> dict[str, Any]:
    # The child never answers its shutdown request; only SIGKILL ends it.
    _own(monkeypatch, record, _OwnedProcess())
    _supervise(registry, record)
    return await registry.cancel(record.task_id)

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    status = asyncio.run(scenario())
  finally:
    pair.close()

  assert status["state"] == "killed"
  assert isinstance(record.proc, _OwnedProcess)
  assert record.proc.signals[0] == signal.SIGTERM
  assert signal.SIGKILL in record.proc.signals
  assert record.child_completion is None
  assert record.event_channel_acknowledgement is None
  expiry = record.shutdown_window_expiry
  assert expiry is not None
  assert expiry.window_seconds == 0.05
  reap = record.process_reap
  assert reap is not None
  assert reap.process_reaped is True
  # Cancel's own SIGKILL reached the live group before the reaper's fence ran, so the
  # owner's record says its kill landed.
  assert reap.group_kill_confirmed is True

  manifest = read_run_manifest(log_dir, _TASK_ID)
  assert manifest["state"] == "killed"
  assert manifest["shutdown_window_expiry"] == expiry.model_dump(mode="json")
  assert manifest["process_reap"] == reap.model_dump(mode="json")

  read = _completion(record, registry)
  # The owner fenced the runner: it is gone, its journal ended by the manifest, no process
  # of the run is live. Only the expiry stays unknown, so the read is not current.
  assert read.consistency == "unknown"
  assert read.unknown == ["child_completion:shutdown_window_expired"]
  assert read.journal is not None and read.journal["closed"] is True
  assert read.children == _KNOWN_NONE
  assert read.obligations == OBLIGATIONS_ENDED_WITH_REAPED_RUNNER
  assert read.durable is not None
  assert read.durable["shutdown_window_expiry"] == {
    "source": "autonomous_registry", **expiry.model_dump(mode="json"),
  }

  restarted = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  rehydrated = restarted._tasks[_TASK_ID]
  assert rehydrated.shutdown_window_expiry == expiry
  assert rehydrated.process_reap == reap
  rehydrated_read = _completion(rehydrated, restarted)
  assert rehydrated_read.unknown == read.unknown
  assert rehydrated_read.durable is not None
  assert rehydrated_read.durable["shutdown_window_expiry"] == read.durable["shutdown_window_expiry"]


class _StatusPipe:
  """The sentinel's private status pipe: one JSON line, once the child has exited."""

  def __init__(self) -> None:
    self._lines: asyncio.Queue[bytes] = asyncio.Queue()

  def report(self, status: dict[str, Any]) -> None:
    self._lines.put_nowait(json.dumps(status).encode("utf-8") + b"\n")

  async def readline(self) -> bytes:
    return await self._lines.get()


class _Sentinel(_OwnedProcess):
  """The owned sentinel: it reports its child's exit status on its status pipe and
  stays alive (parked) until the owner's group SIGKILL ends it, as in production."""

  def __init__(self, *, group_probe_error: type[OSError] | None = ProcessLookupError) -> None:
    super().__init__(group_probe_error=group_probe_error)
    self.stderr = _StatusPipe()

  def child_exited(self, returncode: int) -> None:
    self.stderr.report({"kind": "exited", "returncode": returncode, "version": 1})


def test_a_child_killed_before_its_report_reads_what_the_reaper_recorded(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """SIGKILL ends the child mid-run: its channel closes before END and no report arrives.

  The reaper records what it saw itself (the child's exit status, the owned process exit,
  its group kill landing on a live group) with the terminal manifest, and the completion
  read is known from that record alone, before and after a restart.
  """
  log_dir = _log_dir(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)

  async def scenario() -> None:
    sentinel = _Sentinel()
    _own(monkeypatch, record, sentinel)
    _supervise(registry, record)
    pair.child.close()
    sentinel.child_exited(-signal.SIGKILL)
    assert record.reaper_task is not None
    await record.reaper_task

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    # After the manifest is stored: opening the store creates the call table again.
    _unreadable_call_rows(registry, record)
    pair.child.start(timeout_seconds=10)
    asyncio.run(scenario())
  finally:
    pair.close()

  assert (record.state, record.exit_code, record.child_completion) == ("failed", -9, None)
  assert record.process_reap is not None
  # Its call rows cannot be read, so the calls are unread.
  assert record.process_reap.model_dump(mode="json") == {
    "schema_version": 3, "child_exit_status": -9, "process_reaped": True,
    "group_kill_confirmed": True, "group_observation": None, "unresolved_calls": "unreadable",
  }
  manifest = read_run_manifest(log_dir, _TASK_ID)
  assert manifest["process_reap"] == record.process_reap.model_dump(mode="json")

  read = _completion(record, registry)
  assert read.consistency == "unknown"
  assert read.unknown == ["children:outside_owned_group", "session_log:unreadable"]
  assert read.journal is not None and read.journal["closed"] is True
  assert read.children is not None and read.children["coverage"] == "owned_group_gone"
  assert read.obligations == OBLIGATIONS_ENDED_WITH_REAPED_RUNNER
  assert read.durable is not None and read.durable["detach"] is not None

  restarted = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  rehydrated = _completion(restarted._tasks[_TASK_ID], restarted)
  assert rehydrated.durable is not None
  # The reaper's record is what the read stands on; it survives the restart whole.
  assert (
    rehydrated.consistency, rehydrated.unknown, rehydrated.journal, rehydrated.children,
    rehydrated.obligations, rehydrated.durable["detach"], rehydrated.durable["process_reap"],
  ) == (
    read.consistency, read.unknown, read.journal, read.children,
    read.obligations, read.durable["detach"], read.durable["process_reap"],
  )


def _call_rows(*steps: tuple[str, str]) -> Callable[[AutonomousRegistry, AutonomousTask], None]:
  """The rows the run owner holds for the calls its child reported before it was killed.

  A ``start`` is the child's reported intent (the owner stamps the risk class itself, as the
  lane does); a ``complete`` is its reported outcome. Written through the store's own methods.
  """

  def write(registry: AutonomousRegistry, record: AutonomousTask) -> None:
    store = registry._run_store
    sequence: dict[str, int] = {}
    for step, tool_name in steps:
      if step == "start":
        sequence[tool_name] = len(sequence) + 1
        assert store.record_call_intent(
          control_run_id=record.control_run_id, call_seq=sequence[tool_name],
          tool_call_id=f"call_{tool_name}", tool_name=tool_name,
          tool_risk=get_tool_risk_value(tool_name), intent_at=150.0 + sequence[tool_name],
        )
      else:
        assert store.record_call_outcome(
          control_run_id=record.control_run_id, call_seq=sequence[tool_name],
          outcome="completed", outcome_at=200.0,
        )

  return write


def _unreadable_call_rows(registry: AutonomousRegistry, record: AutonomousTask) -> None:
  """The store's call table is gone, so the reap's read of the rows fails."""
  del record
  connection = sqlite3.connect(registry._run_store.path, isolation_level=None)
  try:
    connection.execute("DROP TABLE autonomous_calls")
  finally:
    connection.close()


def _kill_and_reap(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  write: Callable[[AutonomousRegistry, AutonomousTask], None],
) -> tuple[AutonomousTask, AutonomousRegistry]:
  """The child's calls are rows in the run owner's store, then SIGKILL ends it before any
  report; the registry's real reaper settles the run. Returns the settled record and its registry."""
  log_dir = _log_dir(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)

  async def scenario() -> None:
    sentinel = _Sentinel()
    _own(monkeypatch, record, sentinel)
    _supervise(registry, record)
    pair.child.close()
    sentinel.child_exited(-signal.SIGKILL)
    assert record.reaper_task is not None
    await record.reaper_task

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    write(registry, record)
    pair.child.start(timeout_seconds=10)
    asyncio.run(scenario())
  finally:
    pair.close()
  manifest = read_run_manifest(log_dir, _TASK_ID)
  assert record.process_reap is not None
  assert manifest["process_reap"] == record.process_reap.model_dump(mode="json")
  return record, registry


_KNOWN_NONE = {"source": "autonomous_registry", "coverage": "current", "live_count": 0, "state_counts": {}}
_GROUP_GONE = {"source": "autonomous_registry", "coverage": "owned_group_gone", "state_counts": {}}


@pytest.mark.parametrize(("write", "recorded", "children", "unknown", "unknown_calls"), [
  # (i) Nothing in flight: no call is unresolved and no child can be outside the group.
  (_call_rows(), [], _KNOWN_NONE, [], []),
  # (ii) A read in flight: recorded with its risk class; a read has no outcome to be unknown.
  (_call_rows(("start", "file_read")), [("call_file_read", "file_read", "read_only")], _KNOWN_NONE, [], []),
  # (iii) A write in flight: its outcome is unknown and it may have started work outside the group.
  (
    _call_rows(("start", "run_bash")), [("call_run_bash", "run_bash", "side_effecting")],
    _GROUP_GONE, ["children:outside_owned_group"], ["call_run_bash"],
  ),
  # (iv) A call with its reported outcome is not in flight.
  (_call_rows(("start", "run_bash"), ("complete", "run_bash")), [], _KNOWN_NONE, [], []),
  # (v) The rows cannot be read: the calls are not known, recorded as unreadable, and the
  # children and the calls stay unknown.
  (_unreadable_call_rows, "unreadable", _GROUP_GONE, ["children:outside_owned_group", "session_log:unreadable"], []),
], ids=["none-in-flight", "read-in-flight", "write-in-flight", "outcome-reported", "rows-unreadable"])
def test_a_killed_childs_call_rows_decide_what_its_reap_records_and_the_read_says(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  write: Callable[[AutonomousRegistry, AutonomousTask], None],
  recorded: list[tuple[str, str, str]] | str,
  children: dict[str, Any],
  unknown: list[str],
  unknown_calls: list[str],
) -> None:
  """The reaper reads the run owner's real call rows (written through the store's own methods)
  with the product's risk classes bound."""
  configure_server_policy(server_policies)
  record, registry = _kill_and_reap(tmp_path, monkeypatch, write)

  reap = record.process_reap
  assert reap is not None and (reap.process_reaped, reap.group_kill_confirmed) == (True, True), reap
  calls = reap.unresolved_calls
  assert (
    [(call.tool_call_id, call.tool_name, call.tool_risk) for call in calls] if isinstance(calls, list) else calls
  ) == recorded, calls
  read = _completion(record, registry)
  assert (read.children, read.unknown, [call.tool_call_id for call in read.unknown_calls]) == (
    children, unknown, unknown_calls,
  ), read
  assert read.consistency == ("current" if not unknown and not unknown_calls else "unknown")


def test_a_killed_child_parked_on_a_pending_approval_is_recorded_with_the_reapers_own_approval_answer(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The registry's reaper itself looks the park's approval up: a call parked on a `pending_user`
  approval row is recorded `not_run`, which no answer of `not_gated` or `unavailable` would be."""
  configure_server_policy(server_policies)
  approvals = _ApprovalRows({})

  def write(registry: AutonomousRegistry, record: AutonomousTask) -> None:
    approvals.rows["appr-1"] = _approval_row(record, "pending_user")
    registry._approval_store = cast(Any, approvals)
    assert registry._run_store.record_call_intent(
      control_run_id=record.control_run_id, call_seq=1, tool_call_id="call_run_bash", tool_name="run_bash",
      tool_risk=get_tool_risk_value("run_bash"), intent_at=151.0,
    )
    assert registry._run_store.record_call_parked(
      control_run_id=record.control_run_id, call_seq=1, approval_id="appr-1",
    )

  record, registry = _kill_and_reap(tmp_path, monkeypatch, write)

  reap = record.process_reap
  assert reap is not None and isinstance(reap.unresolved_calls, list)
  assert [(call.tool_call_id, call.approval) for call in reap.unresolved_calls] == [("call_run_bash", "not_run")]
  assert approvals.reads == ["appr-1"]


def test_a_shutdown_sigkill_at_grace_expiry_on_a_live_owned_group_reads_as_a_reaped_runner(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The owner's own SIGKILL at the shutdown grace ends a child that ignores SIGTERM.

  The owned process has no sentinel to end its group (the owner's kill is the only one), and the
  reaper is already waiting on it when the shutdown comes, so no kill of the reaper's own follows
  the owner's. The owner delivered its kill to the live group, so the run reads as the fenced
  runner it is, before and after a restart: gone, its journal ended by the manifest, no process
  of the run live.
  """
  log_dir = _log_dir(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)

  async def scenario() -> None:
    _own(monkeypatch, record, _OwnedProcess())
    _supervise(registry, record)
    while record.sentinel_status_task is None:
      await asyncio.sleep(0)
    await registry.shutdown(grace_sec=0.05)

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    asyncio.run(scenario())
  finally:
    pair.close()

  assert record.state == "killed"
  assert isinstance(record.proc, _OwnedProcess)
  assert record.proc.signals == [signal.SIGTERM, signal.SIGKILL]
  assert record.shutdown_window_expiry is None
  read = _completion(record, registry)
  assert read.unknown == []
  assert read.journal is not None and read.journal["closed"] is True
  assert read.children == _KNOWN_NONE
  assert read.obligations == OBLIGATIONS_ENDED_WITH_REAPED_RUNNER
  assert read.consistency == "current"

  restarted = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  rehydrated = _completion(restarted._tasks[_TASK_ID], restarted)
  assert rehydrated.durable is not None and read.durable is not None
  assert (
    rehydrated.consistency, rehydrated.unknown, rehydrated.journal, rehydrated.children,
    rehydrated.obligations, rehydrated.durable["detach"], rehydrated.durable["process_reap"],
  ) == (
    read.consistency, read.unknown, read.journal, read.children,
    read.obligations, read.durable["detach"], read.durable["process_reap"],
  )


@pytest.mark.parametrize("write", [_unreadable_call_rows, _call_rows(("start", "run_bash"))], ids=[
  # The rows could not be read: schema 1 stored `null`.
  "calls-unread",
  # A write in flight: schema 1 stored the call list.
  "calls-recorded",
])
def test_a_manifest_with_a_schema_1_reap_loads_into_the_registry_and_reads_as_its_schema_3_reap(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  write: Callable[[AutonomousRegistry, AutonomousTask], None],
) -> None:
  """A run settled before the reap recorded why calls are not known (3d5e876d4c) stored its reap
  at schema 1, `unresolved_calls` null when the calls were unread. The registry's own manifest load
  keeps the run, and its read is the one the same run's schema-3 manifest gives after a load."""
  configure_server_policy(server_policies)
  record, registry = _kill_and_reap(tmp_path, monkeypatch, write)
  log_dir = tmp_path / "autonomous"
  baseline_registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  expected = _completion(baseline_registry._tasks[_TASK_ID], baseline_registry)
  manifest = read_run_manifest(log_dir, _TASK_ID)
  stored = manifest["process_reap"]
  assert stored["schema_version"] == 3
  manifest["process_reap"] = {
    **{key: value for key, value in stored.items() if key != "group_observation"},
    "schema_version": 1,
    "unresolved_calls": None if stored["unresolved_calls"] == "unreadable" else stored["unresolved_calls"],
  }
  store_run_manifest(log_dir, manifest)

  restarted = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  assert _TASK_ID in restarted._tasks
  loaded = restarted._tasks[_TASK_ID]
  assert loaded.process_reap == record.process_reap
  assert _completion(loaded, restarted) == expected


def test_a_manifest_with_a_schema_2_reap_loads_with_no_group_observation_and_reads_as_before(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  configure_server_policy(server_policies)
  record, registry = _kill_and_reap(tmp_path, monkeypatch, _call_rows(("start", "file_read")))
  log_dir = tmp_path / "autonomous"
  baseline_registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  expected = _completion(baseline_registry._tasks[_TASK_ID], baseline_registry)
  manifest = read_run_manifest(log_dir, _TASK_ID)
  stored = manifest["process_reap"]
  manifest["process_reap"] = {
    **{key: value for key, value in stored.items() if key != "group_observation"}, "schema_version": 2,
  }
  store_run_manifest(log_dir, manifest)

  restarted = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  loaded = restarted._tasks[_TASK_ID]
  assert loaded.process_reap == record.process_reap
  assert loaded.process_reap is not None and loaded.process_reap.group_observation is None
  assert _completion(loaded, restarted) == expected


def _settle_by_exit(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  write: Callable[[AutonomousRegistry, AutonomousTask], None],
  *,
  group_probe_error: type[OSError] | None,
) -> tuple[AutonomousTask, AutonomousRegistry]:
  """The child exits by itself, the owned process with it, before any kill of the reaper's lands;
  the registry's real reaper settles the run, and probes the recorded group as the group answers
  (``group_probe_error`` raised, or nothing when a descendant keeps it alive). Returns the settled record and its registry."""
  monkeypatch.setattr(autonomous_runner, "_GROUP_REPROBE_INTERVAL_SEC", 0.0)
  log_dir = _log_dir(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)

  async def scenario() -> None:
    sentinel = _Sentinel(group_probe_error=group_probe_error)
    _own(monkeypatch, record, sentinel)
    _supervise(registry, record)
    pair.child.close()
    sentinel.child_exited(0)
    sentinel.exit(0)
    assert record.reaper_task is not None
    await record.reaper_task

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    write(registry, record)
    pair.child.start(timeout_seconds=10)
    asyncio.run(scenario())
  finally:
    pair.close()
  manifest = read_run_manifest(log_dir, _TASK_ID)
  assert record.process_reap is not None
  assert manifest["process_reap"] == record.process_reap.model_dump(mode="json")
  return record, registry


@pytest.mark.parametrize(("write", "children_state", "outside_group"), [
  (_call_rows(), "none_live", "none"),
  # A write in flight may have started work outside the group; the probe decides no call.
  (_call_rows(("start", "run_bash")), "unknown", "unknown"),
], ids=["no-call-in-flight", "write-in-flight"])
def test_a_child_that_exited_by_itself_with_its_group_gone_is_recorded_and_read_observed_empty(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  write: Callable[[AutonomousRegistry, AutonomousTask], None],
  children_state: str,
  outside_group: str,
) -> None:
  configure_server_policy(server_policies)
  record, registry = _settle_by_exit(tmp_path, monkeypatch, write, group_probe_error=ProcessLookupError)

  reap = record.process_reap
  assert reap is not None
  assert (reap.process_reaped, reap.group_kill_confirmed, reap.group_observation) == (True, False, "observed_empty")
  assert isinstance(record.proc, _OwnedProcess)
  assert (record.proc.signals, record.proc.probes) == ([], 1)
  facts = _completion(record, registry).facts
  assert facts is not None
  assert (facts.journal.state, facts.journal.basis) == ("closed", "observed_empty")
  assert (facts.obligations.state, facts.obligations.basis) == ("ended_with_runner", "observed_empty")
  assert (facts.detach.state, facts.detach.basis) == ("ended_by_reap", "observed_empty")
  assert (facts.children.state, facts.children.basis, facts.children.outside_group) == (
    children_state, "observed_empty", outside_group,
  )

  restarted = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=tmp_path / "autonomous")
  loaded = restarted._tasks[_TASK_ID]
  assert loaded.process_reap == reap
  reloaded = _completion(loaded, restarted).facts
  assert reloaded is not None
  assert (reloaded.journal, reloaded.children, reloaded.obligations, reloaded.detach) == (
    facts.journal, facts.children, facts.obligations, facts.detach,
  )


def test_the_reapers_group_probe_runs_before_the_run_reads_terminal(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # The probe is awaited off the loop; while it runs, other tasks read the run. It must
  # run while the run still reads active and uncommitted, so no reader sees a terminal
  # run whose manifest is not yet written (the reaper's own ordering rule).
  configure_server_policy(server_policies)
  seen: list[tuple[str, bool, bool]] = []

  def observe(self: AutonomousRegistry, record: AutonomousTask) -> GroupObservation | None:
    seen.append((record.state, self._is_active_process_state(record), record.terminal_manifest_committed))
    return "observed_empty"

  monkeypatch.setattr(AutonomousRegistry, "_observe_recorded_group", observe)
  record, registry = _settle_by_exit(tmp_path, monkeypatch, _call_rows(), group_probe_error=ProcessLookupError)

  assert len(seen) == 1
  state_at_probe, active, committed = seen[0]
  assert active and not committed, seen
  # The terminal state the reaper settles comes only after the probe, with its commit.
  assert record.state != state_at_probe
  assert record.terminal_manifest_committed
  assert record.process_reap is not None and record.process_reap.group_observation == "observed_empty"


@pytest.mark.parametrize("group_probe_error", [None, PermissionError], ids=["group-alive", "not-permitted"])
def test_a_child_that_exited_by_itself_leaving_its_group_alive_or_unprobeable_records_no_observation(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  group_probe_error: type[OSError] | None,
) -> None:
  configure_server_policy(server_policies)
  record, registry = _settle_by_exit(tmp_path, monkeypatch, _call_rows(), group_probe_error=group_probe_error)

  reap = record.process_reap
  assert reap is not None
  assert (reap.process_reaped, reap.group_kill_confirmed, reap.group_observation) == (True, False, None)
  assert isinstance(record.proc, _OwnedProcess)
  assert record.proc.probes == autonomous_runner._GROUP_REPROBE_TRIES
  facts = _completion(record, registry).facts
  assert facts is not None
  assert (facts.journal.state, facts.journal.basis) == ("unknown", "none")
  assert (facts.children.state, facts.children.basis, facts.children.outside_group) == ("unknown", "none", "unknown")
  assert (facts.obligations.state, facts.detach.state) == ("unknown", "not_seen")


def test_a_confirmed_group_kill_makes_no_probe_and_reads_observed_kill(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  configure_server_policy(server_policies)
  record, registry = _kill_and_reap(tmp_path, monkeypatch, _call_rows())

  reap = record.process_reap
  assert reap is not None
  assert (reap.group_kill_confirmed, reap.group_observation) == (True, None)
  assert isinstance(record.proc, _OwnedProcess)
  assert record.proc.probes == 0
  facts = _completion(record, registry).facts
  assert facts is not None
  assert (facts.journal.state, facts.journal.basis) == ("closed", "observed_kill")


class _ApprovalRows:
  """The one approval-store read the reap makes: the run's own row by its approval id. Any other read raises."""

  def __init__(self, rows: dict[str, Any], *, fail: bool = False) -> None:
    self.rows = rows
    self.fail = fail
    self.reads: list[str] = []

  async def get_for_run(self, approval_id: str, *, owner_user_id: str, request_id: str) -> Any:
    del owner_user_id
    self.reads.append(approval_id)
    if self.fail:
      raise RuntimeError("approval store unavailable")
    row = self.rows.get(approval_id)
    return row if row is not None and row.request_id == request_id else None


def _approval_row(record: AutonomousTask, state: str, *, run: str | None = None) -> Any:
  return SimpleNamespace(request_id=record.control_run_id if run is None else run, state=state)


def _probe_record(tmp_path: Path) -> AutonomousTask:
  """A record only to name its control run id in approval rows; the run under test is built in `tmp_path` itself."""
  probe = tmp_path / "probe"
  probe.mkdir()
  return _record(_log_dir(probe))


def _reap_answers(
  tmp_path: Path,
  approvals: _ApprovalRows | None,
  rows: list[tuple[int, str, str | None]],
) -> list[tuple[int, str]]:
  """What the registry's reap answers for each unresolved row of a run: (call_seq order, approval)."""
  log_dir = _log_dir(tmp_path)
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = _record(log_dir)
  store_run_manifest(log_dir, registry._manifest_payload(record))
  for call_seq, tool_call_id, approval_id in rows:
    assert registry._run_store.record_call_intent(
      control_run_id=record.control_run_id, call_seq=call_seq, tool_call_id=tool_call_id,
      tool_name="run_bash", tool_risk="side_effecting", intent_at=100.0 + call_seq,
    )
    if approval_id is not None:
      assert registry._run_store.record_call_parked(
        control_run_id=record.control_run_id, call_seq=call_seq, approval_id=approval_id,
      )
  registry._approval_store = cast(Any, approvals)
  calls = asyncio.run(read_unresolved_calls(
    registry._run_store, record.control_run_id, lambda call: registry._call_approval(record, call),
  ))
  assert isinstance(calls, list)
  return [(index + 1, call.approval) for index, call in enumerate(calls)]


def test_calls_sharing_a_tool_call_id_are_answered_each_from_its_own_row_and_never_crossed(tmp_path: Path) -> None:
  """One parked on an approval and one dispatched, both `call_0`: the parked call is answered by its
  approval's own id, the other is not gated."""
  record = _probe_record(tmp_path)
  approvals = _ApprovalRows({"appr-1": _approval_row(record, "pending_user")})

  answers = _reap_answers(tmp_path, approvals, [(1, "call_0", "appr-1"), (2, "call_0", None)])

  assert answers == [(1, "not_run"), (2, "not_gated")]
  assert approvals.reads == ["appr-1"]


@pytest.mark.parametrize(("state", "answer"), [
  ("approved", "let_run"), ("auto_approved", "let_run"),
  ("pending_user", "not_run"), ("denied", "not_run"), ("expired", "not_run"), ("cancelled", "not_run"),
])
def test_a_parked_calls_approval_row_decides_whether_it_may_have_run(tmp_path: Path, state: str, answer: str) -> None:
  record = _probe_record(tmp_path)

  answers = _reap_answers(tmp_path, _ApprovalRows({"appr-1": _approval_row(record, state)}), [(1, "call_0", "appr-1")])

  assert answers == [(1, answer)]


def test_an_approval_id_naming_another_runs_approval_or_none_reads_as_not_gated(tmp_path: Path) -> None:
  record = _probe_record(tmp_path)
  approvals = _ApprovalRows({"appr-other": _approval_row(record, "approved", run="run-elsewhere")})

  answers = _reap_answers(tmp_path, approvals, [(1, "call_0", "appr-other"), (2, "call_1", "appr-absent")])

  assert answers == [(1, "not_gated"), (2, "not_gated")]


def test_a_parked_call_whose_park_report_was_lost_reads_as_not_gated_without_an_approval_read(tmp_path: Path) -> None:
  """Its row names no approval, so the approval store is not asked at all: the call stays undecided
  (`outcome_decided` is False), never wrongly decided."""
  record = _probe_record(tmp_path)
  approvals = _ApprovalRows({"appr-1": _approval_row(record, "pending_user")})

  answers = _reap_answers(tmp_path, approvals, [(1, "call_0", None)])

  assert answers == [(1, "not_gated")]
  assert approvals.reads == []


@pytest.mark.parametrize("approvals", [_ApprovalRows({}, fail=True), None], ids=["read-fails", "no-store"])
def test_a_parked_calls_approval_that_cannot_be_read_is_unavailable(
  tmp_path: Path, approvals: _ApprovalRows | None,
) -> None:
  assert _reap_answers(tmp_path, approvals, [(1, "call_0", "appr-1")]) == [(1, "unavailable")]


def test_a_reaped_runs_call_is_answered_from_its_own_approval_row_never_another_runs_with_its_call_id(
  tmp_path: Path,
) -> None:
  """Run A and a later run B of one user each ask under the provider id `call_0`; B's row is newer.

  Through the real approval store, A's parked call reads A's own row, and a call row naming B's
  approval is no row of A's run: the store's run read answers it None.
  """
  from agent_gateway.approval_policy import RunContext, build_approval_request
  from agent_gateway.approval_store import SQLiteApprovalStore

  record = _probe_record(tmp_path)
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")

  def _ask(run_id: str) -> Any:
    return build_approval_request(
      tool_call_id="call_0", tool_name="run_bash", tool_class="external_write",
      tool_args_redacted={"command": run_id}, args_hash=f"hash-{run_id}",
      run_context=RunContext(
        user_id=_OWNER, request_id=run_id, run_id=run_id, session_id=f"session-{run_id}",
        registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
      ),
      state="pending_user",
    )

  own = _ask(record.control_run_id)
  other = _ask("run-B")

  async def _write() -> None:
    await store.create(own)
    await store.create(other)
    await store.transition_state(
      other.approval_id, "approved", expected_state_version=0, decider_id=_OWNER, decider_role="owner",
    )

  asyncio.run(_write())

  answers = _reap_answers(
    tmp_path, cast(Any, store), [(1, "call_0", own.approval_id), (2, "call_0", other.approval_id)],
  )

  assert answers == [(1, "not_run"), (2, "not_gated")]
  assert asyncio.run(store.get_for_run(
    other.approval_id, owner_user_id=_OWNER, request_id=record.control_run_id,
  )) is None
