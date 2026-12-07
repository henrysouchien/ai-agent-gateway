"""An ended autonomous run leaves no ask pending in the approval store.

A run's ask that nobody decided has no process left to answer once the run
ends. The registry that settles the run denies the row with the run's terminal
reason, and a restarted gateway does the same for runs that ended before it.
The rows are read from the store by the run's identity: every ask here is a
row no request event names, the case a close that starts from events misses.
A parked run has not ended: its ask stays open for the vote that resumes it.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from pathlib import Path
from typing import Any
from control_plane.manifest_helpers import store_run_manifest

import pytest

from agent_gateway import autonomous_runner
from agent_gateway.approval_policy import ApprovalRequest, utc_now
from agent_gateway.approval_remote import (
  OPERATION_METHODS,
  ApprovalRemoteOperation,
  ApprovalRemoteProtocolError,
  BoundApprovalRemoteClient,
  encode_operation_result,
  encode_remote_error,
  parse_remote_request,
)
from agent_gateway.approval_remote_store import (
  RemoteApprovalRequestStore,
  RuntimeExecutionAuditEmitter,
)
from agent_gateway.approval_store import (
  RUN_CANCELLED_REASON,
  RUN_ENDED_REASON,
  SQLiteApprovalStore,
)
from agent_gateway.autonomous_event_channel import create_autonomous_event_channel
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_state import AutonomousTask

from .test_autonomous_completion_evidence import (
  _CHANNEL_ID,
  _OwnedProcess,
  _log_dir,
  _own,
  _record,
  _supervise,
)

_PENDING_READ: ApprovalRemoteOperation = "locator.list_pending_for_run"


async def _ask(store: SQLiteApprovalStore, record: AutonomousTask) -> str:
  """The run's own undecided ask as the store holds it; the run's events do not name it."""
  approval_id = f"appr-{record.task_id}"
  await store.create(ApprovalRequest(
    approval_id=approval_id,
    tool_call_id=f"call-{record.task_id}",
    parent_approval_id=None,
    approval_chain_id=approval_id,
    request_id=record.control_run_id,
    session_id=record.session_id,
    run_id=record.control_run_id,
    user_id=str(record.owner_user_id),
    profile="analyst",
    channel=str(record.channel),
    tool_name="memory_write",
    tool_class="state_write",
    tool_args_redacted={"file": "notes/a.md", "content": "<hash:test>"},
    args_hash=f"hash-{approval_id}",
    reason="Tool requires user approval",
    blast_radius_summary="state_write:memory_write",
    state="pending_user",
    requested_at=utc_now(),
    approval_constraint="standard",
    persistent_grant_scope="state_write:memory_write",
    policy_id="test-policy",
    policy_version="1",
    policy_bundle_hash="test-policy-bundle",
  ))
  return approval_id


async def _decision(store: SQLiteApprovalStore, approval_id: str) -> tuple[str, str | None]:
  row = await store.get(approval_id)
  assert row is not None
  return row.state, row.decision_reason


def _settled_by_its_reaper(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  end: Any,
) -> tuple[AutonomousTask, tuple[str, str | None]]:
  """A live run holds an ask, ``end`` ends the run, and its own reaper settles it."""
  log_dir = _log_dir(tmp_path)
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  registry = AutonomousRegistry(
    api_dir=tmp_path / "api", log_dir=log_dir, approval_store=store,
  )
  record = _record(log_dir)
  pair = create_autonomous_event_channel(channel_id=_CHANNEL_ID, io_timeout_seconds=10)
  monkeypatch.setattr(autonomous_runner, "_CANCEL_SHUTDOWN_WINDOW_SECONDS", 0.05)
  monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.05)

  async def scenario() -> tuple[str, str | None]:
    process = _OwnedProcess()
    _own(monkeypatch, record, process)
    _supervise(registry, record)
    approval_id = await _ask(store, record)
    await end(registry, record, process)
    assert record.reaper_task is not None
    await record.reaper_task
    return await _decision(store, approval_id)

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    store_run_manifest(log_dir, registry._manifest_payload(record))
    pair.child.start(timeout_seconds=10)
    return record, asyncio.run(scenario())
  finally:
    pair.close()


def test_a_run_whose_process_dies_holding_an_ask_has_it_denied_as_run_ended(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def process_dies(_registry: Any, _run: Any, process: _OwnedProcess) -> None:
    process.exit(1)

  record, decision = _settled_by_its_reaper(tmp_path, monkeypatch, process_dies)

  assert record.state == "failed"
  assert decision == ("denied", RUN_ENDED_REASON)


def test_an_ask_no_cancel_denial_reached_is_denied_run_cancelled_when_the_run_settles(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The registry's cancel alone: the route's denial passes never saw this ask."""

  async def cancelled(registry: AutonomousRegistry, record: AutonomousTask, _process: Any) -> None:
    await registry.cancel(record.task_id)

  record, decision = _settled_by_its_reaper(tmp_path, monkeypatch, cancelled)

  assert record.state == "killed"
  assert decision == ("denied", RUN_CANCELLED_REASON)


class _ApprovalService:
  """The approval service's end of the remote contract, over the real store.

  ``unknown`` names operations this service's revision does not have; it
  answers them as an older service does, at the envelope parse.
  """

  def __init__(self, store: SQLiteApprovalStore, unknown: frozenset[str] = frozenset()) -> None:
    self._store = store
    self._unknown = unknown

  async def post(self, operation: ApprovalRemoteOperation, body: bytes) -> tuple[int, bytes]:
    if operation in self._unknown:
      return encode_remote_error(
        ApprovalRemoteProtocolError("malformed envelope", code="malformed_envelope"),
      )
    decoded, payload = parse_remote_request(body, url_operation=operation)
    result = getattr(self._store, OPERATION_METHODS[decoded])(**payload)
    if inspect.isawaitable(result):
      result = await result
    return 200, encode_operation_result(operation, result)


class _NoSyncCalls:
  def post(self, operation: ApprovalRemoteOperation, body: bytes) -> tuple[int, bytes]:
    raise AssertionError(f"unexpected blocking approval call: {operation}")


def _remote(store: SQLiteApprovalStore, unknown: frozenset[str] = frozenset()) -> RemoteApprovalRequestStore:
  client = BoundApprovalRemoteClient(
    sync_transport=_NoSyncCalls(), async_transport=_ApprovalService(store, unknown),
  )
  return RemoteApprovalRequestStore(client, audit_emitter=RuntimeExecutionAuditEmitter(client))


def _ended_and_parked(tmp_path: Path) -> tuple[Path, SQLiteApprovalStore, AutonomousRegistry, AutonomousTask, AutonomousTask]:
  """Two runs on disk, each with a pending row: one ended, one parked on its ask."""
  log_dir = _log_dir(tmp_path)
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  registry = AutonomousRegistry(
    api_dir=tmp_path / "api", log_dir=log_dir, approval_store=store,
  )
  ended = _record(log_dir)
  ended.state = "failed"
  parked = _record(log_dir, task_id="bg_8", control_run_id="run-8")
  parked.state = "awaiting_approval"
  return log_dir, store, registry, ended, parked


@pytest.mark.parametrize("remote", [False, True])
def test_a_restarted_gateway_closes_the_ask_of_an_ended_run_and_keeps_a_parked_one(
  tmp_path: Path,
  remote: bool,
) -> None:
  log_dir, store, registry, ended, parked = _ended_and_parked(tmp_path)

  async def scenario() -> tuple[tuple[str, str | None], tuple[str, str | None]]:
    asks = []
    for record in (ended, parked):
      asks.append(await _ask(store, record))
      store_run_manifest(log_dir, registry._manifest_payload(record))
    restarted = AutonomousRegistry(
      api_dir=tmp_path / "api", log_dir=log_dir,
      approval_store=_remote(store) if remote else store,
    )
    await restarted.close_pending_approvals_of_terminal_runs()
    return await _decision(store, asks[0]), await _decision(store, asks[1])

  ended_decision, parked_decision = asyncio.run(scenario())

  assert ended_decision == ("denied", RUN_ENDED_REASON)
  assert parked_decision == ("pending_user", None)


def test_a_service_without_the_pending_read_leaves_the_row_for_the_next_start(
  tmp_path: Path,
  caplog: pytest.LogCaptureFixture,
) -> None:
  """A gateway newer than its approval service: the start goes on, the run is
  named in the log, the row is not taken as closed, and a start against a
  service that has the read closes it."""
  log_dir, store, registry, ended, _parked = _ended_and_parked(tmp_path)

  async def scenario() -> tuple[tuple[str, str | None], tuple[str, str | None]]:
    ask = await _ask(store, ended)
    store_run_manifest(log_dir, registry._manifest_payload(ended))
    older_service = AutonomousRegistry(
      api_dir=tmp_path / "api", log_dir=log_dir,
      approval_store=_remote(store, unknown=frozenset({_PENDING_READ})),
    )
    with caplog.at_level(logging.ERROR, logger=autonomous_runner.__name__):
      await older_service.close_pending_approvals_of_terminal_runs()
    after_older = await _decision(store, ask)
    current_service = AutonomousRegistry(
      api_dir=tmp_path / "api", log_dir=log_dir, approval_store=_remote(store),
    )
    await current_service.close_pending_approvals_of_terminal_runs()
    return after_older, await _decision(store, ask)

  after_older, after_current = asyncio.run(scenario())

  assert after_older == ("pending_user", None)
  assert [record.getMessage() for record in caplog.records if ended.control_run_id in record.getMessage()]
  assert after_current == ("denied", RUN_ENDED_REASON)
