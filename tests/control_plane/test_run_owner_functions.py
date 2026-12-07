"""In-process acts on the control-plane run owner.

The HTTP routes are thin callers of these functions. These tests call the
functions directly against a real ``AutonomousRegistry``, with the same fake
process launch the control-plane route tests use. A parked cancel uses the
detached-approval fixture the delete-route tests already build.
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_TESTS_DIR = Path(__file__).resolve().parents[1]
if str(_TESTS_DIR) not in sys.path:
  sys.path.insert(0, str(_TESTS_DIR))

import pytest

from agent_gateway.approval_store import RUN_CANCELLED_REASON
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_start import DuplicateControlRunId
from agent_gateway.control_plane.runs_helpers import (
  AutonomousDispatchRequest,
  AutonomousResumeRequest,
  AutonomousRunMessageRequest,
  AutonomousRunNotFound,
  AutonomousRunUnreadable,
  cancel_autonomous_run,
  dispatch_autonomous_run,
  list_autonomous_runs,
  read_autonomous_run,
  read_owned_autonomous_run,
  resume_autonomous_run,
  send_autonomous_operator_message,
)
from agent_gateway.session import GatewaySession
from gateway_test_support.control_plane_autonomous import (
  _install_fake_spawn,
  _make_app,
)

from .manifest_helpers import read_run_manifest, run_manifest_exists, store_run_manifest, write_v6_manifest
from test_autonomous_approval_channel import (  # noqa: F401
  owner_session_host_policy,
  parked_detached_approval,
)
from test_cancel_parked_autonomous_run import _AuditEmitter, _app_state, _owner, _prepare


def _session(user_id: str, *, channel: str = "tui") -> GatewaySession:
  return GatewaySession(
    session_id=f"control-{user_id}",
    api_key_hash="test",
    created_at=0,
    expires_at=2**31,
    user_id=user_id,
    user_email=f"{user_id}@example.com",
    role="owner",
    kind="control",
    channel=channel,
    owner_user_id=user_id,
    raw_user_id=user_id,
    user_aliases=(user_id,),
    identity_status="legacy_user_id_fallback",
    tenant_id="test-product",
  )


def _dispatch(task: str = "summarize the filing") -> AutonomousDispatchRequest:
  return AutonomousDispatchRequest(
    kind="autonomous",
    profile="analyst",
    mode="task",
    task=task,
    channel="tui",
  )


def _artifact_names(log_dir: Path) -> set[str]:
  if not log_dir.exists():
    return set()
  return {path.name for path in log_dir.iterdir() if path.is_file()}


def test_dispatch_with_caller_control_run_id_is_readable_by_that_id(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry
  alice = _session("alice")

  async def scenario() -> None:
    dispatched = await dispatch_autonomous_run(
      registry,
      alice,
      app.state,
      _dispatch(),
      channel="tui",
      control_run_id="job-run-1",
    )
    assert dispatched.run_id == "job-run-1"
    read = await read_autonomous_run(registry, alice, app.state, "job-run-1")
    assert read.run_id == "job-run-1"
    assert read.task_id == dispatched.task_id
    listed = await list_autonomous_runs(
      registry, alice, app.state, channel="tui",
    )
    assert [run.run_id for run in listed] == ["job-run-1"]

  asyncio.run(scenario())


def test_a_profile_outside_the_channels_allowlist_is_an_owner_minted_refusal(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """`dispatch_autonomous_run` is called by the jobs run owner as well as the
  control route; the owner records a `NamedRefusal` as the job's launch refusal
  and lets anything else surface as a storage failure. The allowlist refusal is
  therefore minted as a `NamedRefusal`, 403, before any run exists."""
  from agent_gateway.named_refusal import NamedRefusal

  _install_fake_spawn(monkeypatch)
  app = _make_app(
    monkeypatch, tmp_path,
    channel_profile_allowlist={"discord": frozenset({"community"})},
  )
  registry = app.state.subprocess_registry
  alice = _session("alice", channel="discord")

  async def scenario() -> None:
    with pytest.raises(NamedRefusal) as refused:
      await dispatch_autonomous_run(
        registry, alice, app.state, _dispatch(), channel="discord", control_run_id="job-run-1",
      )
    assert refused.value.code == "profile_not_permitted_on_channel"
    assert refused.value.http_status == 403
    assert str(refused.value) == "Profile 'analyst' is not permitted on channel 'discord'"
    assert registry._tasks == {}

  asyncio.run(scenario())


def test_duplicate_caller_control_run_id_is_refused_with_nothing_created(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry
  alice = _session("alice")
  log_dir = Path(registry._log_dir)

  async def scenario() -> None:
    first = await dispatch_autonomous_run(
      registry,
      alice,
      app.state,
      _dispatch(),
      channel="tui",
      control_run_id="job-run-1",
    )
    before = _artifact_names(log_dir)
    slots = registry.admitted_count()
    with pytest.raises(DuplicateControlRunId) as raised:
      await dispatch_autonomous_run(
        registry,
        alice,
        app.state,
        _dispatch("a second brief"),
        channel="tui",
        control_run_id="job-run-1",
      )
    assert raised.value.code == "duplicate_control_run_id"
    assert raised.value.http_status == 409
    assert raised.value.control_run_id == "job-run-1"
    assert _artifact_names(log_dir) == before
    assert registry.admitted_count() == slots
    still = await read_autonomous_run(registry, alice, app.state, "job-run-1")
    assert still.task_id == first.task_id
    assert still.task == "summarize the filing"

  asyncio.run(scenario())


def test_rehydrated_control_run_id_is_refused_before_a_slot_or_file(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  log_dir = tmp_path / "logs"
  write_v6_manifest(
    log_dir,
    "bg_0",
    control_run_id="run-rehydrated",
    user_id="alice",
    owner_user_id="alice",
  )
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  before = _artifact_names(log_dir)
  assert registry.admitted_count() == 0

  with pytest.raises(DuplicateControlRunId) as raised:
    asyncio.run(
      registry.start(
        profile="analyst",
        mode="task",
        task="summarize",
        user_id="alice",
        user_email="alice@example.com",
        role="owner",
        owner_user_id="alice",
        control_run_id="run-rehydrated",
      )
    )

  assert raised.value.control_run_id == "run-rehydrated"
  assert registry.admitted_count() == 0
  created = _artifact_names(log_dir) - before
  assert created <= {".run-mutations.lock"}
  assert not run_manifest_exists(log_dir, "bg_1")


def test_a_row_the_registry_declined_is_unreadable_with_its_reason_never_a_missing_run(
  tmp_path: Path,
) -> None:
  log_dir = tmp_path / "logs"
  write_v6_manifest(
    log_dir,
    "bg_0",
    control_run_id="run-declined",
    user_id="alice",
    owner_user_id="alice",
    manifest_version=999,
  )
  registry = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  app_state = SimpleNamespace()
  reason = "autonomous manifest with unsupported version"

  async def scenario() -> None:
    for read in (
      lambda: read_autonomous_run(registry, _session("alice"), app_state, "run-declined"),
      lambda: read_owned_autonomous_run(registry, app_state, "run-declined", "alice"),
    ):
      with pytest.raises(AutonomousRunUnreadable) as unreadable:
        await read()
      assert unreadable.value.control_run_id == "run-declined"
      assert unreadable.value.reason == reason
      assert reason in str(unreadable.value)
    # A run no row carries, and another owner's row, stay exactly what they were: not found.
    for read in (
      lambda: read_owned_autonomous_run(registry, app_state, "run-never-seen", "alice"),
      lambda: read_owned_autonomous_run(registry, app_state, "run-declined", "bob"),
    ):
      with pytest.raises(AutonomousRunNotFound) as missing:
        await read()
      assert type(missing.value) is AutonomousRunNotFound
      assert str(missing.value) == "Run not found"

  asyncio.run(scenario())



def test_another_owners_run_is_not_found_for_read_message_resume_or_cancel(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry
  alice = _session("alice")
  bob = _session("bob")

  async def missing(act: Any) -> None:
    with pytest.raises(AutonomousRunNotFound) as raised:
      await act
    assert raised.value.control_run_id == "job-run-1"
    assert str(raised.value) == "Run not found"

  async def scenario() -> None:
    await dispatch_autonomous_run(
      registry,
      alice,
      app.state,
      _dispatch(),
      channel="tui",
      control_run_id="job-run-1",
    )
    await missing(read_autonomous_run(registry, bob, app.state, "job-run-1"))
    await missing(
      send_autonomous_operator_message(
        registry,
        bob,
        app.state,
        "job-run-1",
        AutonomousRunMessageRequest(message="steer left", message_id="m-1"),
      )
    )
    await missing(
      resume_autonomous_run(
        registry,
        bob,
        app.state,
        "job-run-1",
        AutonomousResumeRequest(),
      )
    )
    await missing(cancel_autonomous_run(registry, bob, app.state, "job-run-1"))
    still = await read_autonomous_run(registry, alice, app.state, "job-run-1")
    assert still.run_id == "job-run-1"
    assert still.state != "cancelled"

  asyncio.run(scenario())


def test_the_owner_id_read_is_the_session_read_and_another_owner_id_is_not_found(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry
  alice = _session("alice")

  async def scenario() -> None:
    await dispatch_autonomous_run(
      registry, alice, app.state, _dispatch(), channel="tui", control_run_id="job-run-1",
    )
    by_session = await read_autonomous_run(registry, alice, app.state, "job-run-1")
    by_owner = await read_owned_autonomous_run(registry, app.state, "job-run-1", "alice")
    assert by_owner == by_session
    with pytest.raises(AutonomousRunNotFound) as raised:
      await read_owned_autonomous_run(registry, app.state, "job-run-1", "bob")
    assert raised.value.control_run_id == "job-run-1"

  asyncio.run(scenario())


def test_cancel_of_parked_run_denies_pending_approval_and_launches_no_successor(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del owner_session_host_policy
  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  app_state = _app_state(parked.registry, prepared.store)

  async def scenario() -> None:
    assert prepared.source.approval_continuation is not None
    run_id = prepared.source.control_run_id
    before = await read_autonomous_run(parked.registry, _owner(), app_state, run_id)
    assert before.completion is not None
    assert before.completion.pending_approval == {
      "count": 1,
      "refs": [{"tool_call_id": "call-original", "approval_id": prepared.approval_id}],
    }
    listed = await list_autonomous_runs(
      parked.registry, _owner(), app_state, channel=prepared.source.channel,
    )
    [listed_run] = [run for run in listed if run.run_id == run_id]
    assert listed_run.completion == before.completion
    response = await cancel_autonomous_run(
      parked.registry,
      _owner(),
      app_state,
      run_id,
    )
    decided = await prepared.store.get(prepared.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert prepared.launches == []
    assert prepared.source.resumed_as == []
    assert response.run_id == run_id
    assert response.state == "cancelled"
    # The cancel wrote no decision event; the denied row is what says nothing is pending.
    assert response.completion is not None
    assert response.completion.pending_approval == {"count": 0, "refs": []}
    after = await read_autonomous_run(parked.registry, _owner(), app_state, run_id)
    assert after.completion is not None
    assert after.completion.pending_approval == {"count": 0, "refs": []}

  asyncio.run(scenario())


def test_another_owners_run_never_counts_a_row_it_does_not_own(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del owner_session_host_policy
  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  app_state = _app_state(parked.registry, prepared.store)
  # Another owner's run whose own events name the first owner's approval id.
  other = replace(
    prepared.source,
    task_id="bg_other",
    session_id="bg_other",
    control_run_id="run-other",
    owner_user_id="other-owner",
    reaper_task=None,
    approval_continuation=None,
  )
  parked.registry._tasks[other.task_id] = other

  async def scenario() -> None:
    mine = await read_autonomous_run(
      parked.registry, _owner(), app_state, prepared.source.control_run_id,
    )
    theirs = await read_autonomous_run(
      parked.registry, _session("other-owner"), app_state, "run-other",
    )
    assert mine.completion is not None and theirs.completion is not None
    assert mine.completion.pending_approval is not None
    assert mine.completion.pending_approval["count"] == 1
    assert theirs.completion.pending_approval == {"count": 0, "refs": []}

  asyncio.run(scenario())


def test_pending_approvals_read_unknown_when_the_gateway_has_no_approval_store(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del owner_session_host_policy
  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)

  async def scenario() -> None:
    read = await read_autonomous_run(
      parked.registry, _owner(), SimpleNamespace(), prepared.source.control_run_id,
    )
    assert read.completion is not None
    assert read.completion.pending_approval is None
    assert "pending_approval:unavailable" in read.completion.unknown

  asyncio.run(scenario())


def test_run_for_task_reads_the_run_registered_under_a_task_id(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry

  async def scenario() -> None:
    dispatched = await dispatch_autonomous_run(
      registry,
      _session("alice"),
      app.state,
      _dispatch(),
      channel="tui",
      control_run_id="job-run-1",
    )
    record = registry.run_for_task(dispatched.task_id)
    assert record is registry.run_for_owner("job-run-1", "alice")
    assert registry.run_for_task("bg_unknown") is None

  asyncio.run(scenario())


def test_an_approval_store_that_does_not_answer_is_named_unknown_not_a_failed_read(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry
  alice = _session("alice")

  class _UnansweringStore:
    async def list_pending_requests_for_run(self, **kwargs: Any) -> list[Any]:
      raise OSError(f"approval store unavailable for {kwargs['run_id']}")

    async def fence_persistent_grants_for_cancellation(self, approval_id: str, **kwargs: Any) -> bool:
      return False
  async def scenario() -> None:
    dispatched = await dispatch_autonomous_run(
      registry, alice, app.state, _dispatch(), channel="tui",
      control_run_id="job-run-1",
    )
    record = registry.run_for_owner("job-run-1", "alice")
    assert record is not None
    record.event_lines = [*(record.event_lines or []), {
      "type": "tool_approval_request",
      "approval_id": "approval-1",
      "tool_call_id": "tool-1",
    }]
    app.state.gateway_approval_store = _UnansweringStore()

    read = await read_autonomous_run(registry, alice, app.state, "job-run-1")
    assert read.task_id == dispatched.task_id
    completion = read.completion
    assert completion is not None
    assert completion.pending_approval is None
    assert "pending_approval:unavailable" in completion.unknown
    listed = await list_autonomous_runs(registry, alice, app.state, channel="tui")
    assert [run.run_id for run in listed] == ["job-run-1"]
    listed_completion = listed[0].completion
    assert listed_completion is not None
    assert listed_completion.pending_approval is None

  asyncio.run(scenario())


def test_pending_approval_refs_read_from_approval_store_when_event_log_is_absent_after_rehydrate(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway.approval_policy import RunContext, build_approval_request
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.registry_scope import RegistryScope

  _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry
  alice = _session("alice")
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  app.state.gateway_approval_store = store

  async def scenario() -> None:
    await dispatch_autonomous_run(
      registry, alice, app.state, _dispatch(), channel="tui",
      control_run_id="job-run-rehydrated",
    )
    record = registry.run_for_owner("job-run-rehydrated", "alice")
    assert record is not None
    request = build_approval_request(
      tool_call_id="call-rehydrated-1",
      tool_name="memory_write",
      tool_class="state_write",
      tool_args_redacted={"file": "daily/note.md"},
      args_hash="hmac-sha256-v1:key-1:" + ("a" * 64),
      run_context=RunContext(
        request_id="job-run-rehydrated",
        session_id=record.session_id,
        run_id="job-run-rehydrated",
        user_id="alice",
        profile="analyst",
        channel="tui",
        registry_scope=RegistryScope("session", record.session_id, str(tmp_path)),
      ),
      state="pending_user",
    )
    await store.create(request)
    # On a replacement placement root, local event files are absent.
    record.event_lines = None

    read = await read_autonomous_run(registry, alice, app.state, "job-run-rehydrated")
    assert read.completion is not None
    assert read.completion.pending_approval == {
      "count": 1,
      "refs": [{"tool_call_id": "call-rehydrated-1", "approval_id": request.approval_id}],
    }

  asyncio.run(scenario())


def test_an_ask_raised_during_the_shutdown_window_is_denied_when_cancel_returns(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """The child asks while the window is open; cancel leaves that row denied."""

  import importlib
  import types

  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import RunContext, build_approval_request
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.autonomous_event_channel import create_autonomous_event_channel
  from agent_gateway.registry_scope import RegistryScope

  tests_dir = Path(__file__).resolve().parents[1]
  pkg_name = "_gw_cancel_window_tests"
  if pkg_name not in sys.modules:
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(tests_dir)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
  harness = importlib.import_module(f"{pkg_name}.test_autonomous_completion_evidence")
  _own = harness._own
  _record = harness._record
  _supervise = harness._supervise
  _OwnedProcess = harness._OwnedProcess

  log_dir = tmp_path / "autonomous"
  log_dir.mkdir(mode=0o700)
  registry = autonomous_runner.AutonomousRegistry(
    api_dir=tmp_path / "api", log_dir=log_dir,
  )
  record = _record(log_dir)
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  app_state = _app_state(registry, store)
  pair = create_autonomous_event_channel(
    channel_id=record.channel_id, io_timeout_seconds=10,
  )
  monkeypatch.setattr(autonomous_runner, "_CANCEL_SHUTDOWN_WINDOW_SECONDS", 1.0)
  monkeypatch.setattr(autonomous_runner, "_SPAWN_CLEANUP_GRACE_SEC", 0.05)
  monkeypatch.setattr(autonomous_runner, "_POST_EXIT_SETTLE_SECONDS", 0.05)

  async def scenario() -> None:
    request = build_approval_request(
      tool_call_id="call-window",
      tool_name="native_write",
      tool_class="external_write",
      tool_args_redacted={"path": "note.txt"},
      args_hash="hash-window",
      run_context=RunContext(
        user_id=record.owner_user_id or "",
        request_id=record.control_run_id,
        session_id=record.session_id,
        run_id=record.control_run_id,
        profile=record.profile,
        channel=record.channel or "web",
        registry_scope=RegistryScope("run", "window-ask", str(tmp_path)),
      ),
      state="pending_user",
    )
    event = {
      "type": "tool_approval_request",
      "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id,
      "nonce": "nonce-window",
      "tool_name": request.tool_name,
      "tool_input": {"path": "note.txt"},
      "ts": 1,
    }

    async def answer() -> int:
      await store.create(request)
      await asyncio.to_thread(pair.child.send_event, event, timeout_seconds=5)
      for _ in range(100):
        if any(
          item.get("type") == "tool_approval_request"
          and item.get("approval_id") == request.approval_id
          for item in record.event_lines or []
        ):
          break
        await asyncio.sleep(0.01)
      else:
        raise AssertionError("drain did not record the in-window ask")
      await asyncio.to_thread(
        pair.child.complete,
        {"type": "stream_complete", "terminal_disposition": "interrupted"},
        timeout_seconds=5,
      )
      return 0

    _own(monkeypatch, record, _OwnedProcess(answer))
    _supervise(registry, record)
    response = await cancel_autonomous_run(
      registry, _session("owner-a", channel="web"), app_state, record.control_run_id,
    )
    decided = await store.get(request.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert response.run_id == record.control_run_id
    from agent_gateway.control_plane import PendingApprovalsClose

    assert response.pending_approvals_close == PendingApprovalsClose(status="closed")
    assert response.completion is not None
    assert response.completion.pending_approval == {"count": 0, "refs": []}

  try:
    record.event_channel = pair.parent
    registry._tasks[record.task_id] = record
    pair.child.start(timeout_seconds=10)
    asyncio.run(scenario())
  finally:
    pair.close()


def test_an_unsettled_cancel_still_denies_an_ask_raised_during_the_window(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """A cancel that raises unsettled leaves no in-window ask pending."""

  import importlib
  import types

  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import RunContext, build_approval_request
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.registry_scope import RegistryScope

  tests_dir = Path(__file__).resolve().parents[1]
  pkg_name = "_gw_cancel_window_tests"
  if pkg_name not in sys.modules:
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(tests_dir)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
  harness = importlib.import_module(f"{pkg_name}.test_autonomous_completion_evidence")

  log_dir = tmp_path / "autonomous"
  log_dir.mkdir(mode=0o700)
  registry = autonomous_runner.AutonomousRegistry(
    api_dir=tmp_path / "api", log_dir=log_dir,
  )
  record = harness._record(log_dir)
  registry._tasks[record.task_id] = record
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  app_state = _app_state(registry, store)
  request = build_approval_request(
    tool_call_id="call-window",
    tool_name="native_write",
    tool_class="external_write",
    tool_args_redacted={"path": "note.txt"},
    args_hash="hash-window",
    run_context=RunContext(
      user_id=record.owner_user_id or "",
      request_id=record.control_run_id,
      session_id=record.session_id,
      run_id=record.control_run_id,
      profile=record.profile,
      channel=record.channel or "web",
      registry_scope=RegistryScope("run", "window-ask", str(tmp_path)),
    ),
    state="pending_user",
  )

  async def unsettled_cancel(task_id: str) -> dict[str, Any]:
    # The child asked inside the window, then the cancel could not confirm
    # its process settled.
    await store.create(request)
    record.event_lines = [*(record.event_lines or []), {
      "type": "tool_approval_request",
      "approval_id": request.approval_id,
      "tool_call_id": request.tool_call_id,
      "nonce": "nonce-window",
      "tool_name": request.tool_name,
      "tool_input": {"path": "note.txt"},
      "ts": 1,
    }]
    record.state = "killed"
    raise autonomous_runner.AutonomousCancelUnsettledError(
      "cancel_process_unsettled", "unsettled", run_id=task_id,
    )

  monkeypatch.setattr(registry, "cancel", unsettled_cancel)

  async def scenario() -> None:
    with pytest.raises(autonomous_runner.AutonomousCancelUnsettledError):
      await cancel_autonomous_run(
        registry, _session("owner-a", channel="web"), app_state, record.control_run_id,
      )
    decided = await store.get(request.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)

  asyncio.run(scenario())


def _cancel_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
  """A registered run, the real approval store, one ask, and a cancel that only records it ran."""

  import importlib
  import types

  from agent_gateway import autonomous_runner
  from agent_gateway.approval_policy import RunContext, build_approval_request
  from agent_gateway.approval_store import SQLiteApprovalStore
  from agent_gateway.registry_scope import RegistryScope

  tests_dir = Path(__file__).resolve().parents[1]
  pkg_name = "_gw_cancel_window_tests"
  if pkg_name not in sys.modules:
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(tests_dir)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
  harness = importlib.import_module(f"{pkg_name}.test_autonomous_completion_evidence")
  log_dir = tmp_path / "autonomous"
  log_dir.mkdir(mode=0o700)
  registry = autonomous_runner.AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
  record = harness._record(log_dir)
  registry._tasks[record.task_id] = record
  # Audited, as the gateway's store is: a denial delivered to a live run audits it.
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3", audit_emitter=_AuditEmitter())
  registry._approval_store = store
  request = build_approval_request(
    tool_call_id="call-cancel",
    tool_name="native_write",
    tool_class="external_write",
    tool_args_redacted={"path": "note.txt"},
    args_hash="hash-cancel",
    run_context=RunContext(
      user_id=record.owner_user_id or "",
      request_id=record.control_run_id,
      session_id=record.session_id,
      run_id=record.control_run_id,
      profile=record.profile,
      channel=record.channel or "web",
      registry_scope=RegistryScope("run", "cancel-ask", str(tmp_path)),
    ),
    state="pending_user",
  )
  ask = {
    "type": "tool_approval_request",
    "approval_id": request.approval_id,
    "tool_call_id": request.tool_call_id,
    "nonce": "nonce-cancel",
    "tool_name": request.tool_name,
    "tool_input": {"path": "note.txt"},
    "ts": 1,
  }
  cancels: list[str] = []
  return SimpleNamespace(
    registry=registry, record=record, store=store, request=request, ask=ask,
    cancels=cancels, app_state=_app_state(registry, store), runner=autonomous_runner,
  )


@pytest.mark.parametrize("in_window", [False, True])
def test_cancel_stops_first_and_replay_closes_asks_after_store_recovers(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  in_window: bool,
) -> None:
  from agent_gateway.control_plane import PendingApprovalsClose

  world = _cancel_world(monkeypatch, tmp_path)
  record = world.record
  cancel_undecided = world.store.cancel_undecided
  recovered = False

  async def cancel(task_id: str) -> dict[str, Any]:
    world.cancels.append(task_id)
    if in_window and len(world.cancels) == 1:
      await world.store.create(world.request)
      record.event_lines = [*(record.event_lines or []), world.ask]
    record.state = "killed"
    return {"task_id": task_id}

  async def close(*args: Any, **kwargs: Any) -> Any:
    assert record.state == "killed"
    assert world.cancels
    if not recovered:
      raise RuntimeError("the approval store is busy")
    return await cancel_undecided(*args, **kwargs)

  monkeypatch.setattr(world.registry, "cancel", cancel)
  monkeypatch.setattr(world.store, "cancel_undecided", close)

  async def scenario() -> None:
    nonlocal recovered
    if not in_window:
      await world.store.create(world.request)
      record.event_lines = [*(record.event_lines or []), world.ask]
    response = await cancel_autonomous_run(
      world.registry, _session("owner-a", channel="web"), world.app_state, record.control_run_id,
    )
    assert world.cancels == [record.task_id]
    assert record.state == "killed"
    assert response.state == "cancelled"
    assert response.pending_approvals_close == PendingApprovalsClose(
      status="not_yet_closed", reason="RuntimeError: the approval store is busy",
    )
    pending = await world.store.get(world.request.approval_id)
    assert pending is not None and pending.state == "pending_user"
    recovered = True
    replay = await cancel_autonomous_run(
      world.registry, _session("owner-a", channel="web"), world.app_state, record.control_run_id,
    )
    decided = await world.store.get(world.request.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert replay.pending_approvals_close == PendingApprovalsClose(status="closed")

  asyncio.run(scenario())


@pytest.mark.parametrize(
  "failing_method",
  ["list_pending_requests_for_run", "cancel_undecided"],
)
def test_pending_approval_close_retries_after_store_recovers(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  failing_method: str,
) -> None:
  world = _cancel_world(monkeypatch, tmp_path)
  registry = world.registry
  registry._approval_close_retry_base_sec = 0.01
  original = getattr(world.store, failing_method)
  recovered = asyncio.Event()

  async def unavailable(*args: Any, **kwargs: Any) -> Any:
    if not recovered.is_set():
      raise RuntimeError("approval store temporarily busy")
    return await original(*args, **kwargs)

  monkeypatch.setattr(world.store, failing_method, unavailable)

  async def scenario() -> None:
    await world.store.create(world.request)
    world.record.cancellation_requested = True
    err = await registry.close_pending_approvals_for_cancel(world.record)
    assert err and "approval store temporarily busy" in err
    retry = registry._pending_approval_close_retry_tasks[world.record.task_id]
    assert not retry.done()
    assert await registry.close_pending_approvals_for_cancel(world.record) == err
    assert registry._pending_approval_close_retry_tasks == {world.record.task_id: retry}
    recovered.set()
    try:
      await asyncio.wait_for(asyncio.shield(retry), timeout=2)
      decided = await world.store.get(world.request.approval_id)
      assert decided is not None
      assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
      assert await registry.close_pending_approvals_for_cancel(world.record) is None
      assert registry._pending_approval_close_retry_tasks == {}
    finally:
      await registry.shutdown()

  asyncio.run(scenario())


def test_pending_approval_close_cas_loser_is_already_closed(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  world = _cancel_world(monkeypatch, tmp_path)
  cancel_undecided = world.store.cancel_undecided

  async def another_closer_wins(*args: Any, **kwargs: Any) -> Any:
    await cancel_undecided(*args, **kwargs)
    outcome = await cancel_undecided(*args, **kwargs)
    assert outcome.outcome != "refused"
    assert outcome.request is not None and outcome.request.state == "denied"
    return outcome

  monkeypatch.setattr(world.store, "cancel_undecided", another_closer_wins)

  async def scenario() -> None:
    await world.store.create(world.request)
    assert await world.registry.close_pending_approvals_for_cancel(world.record) is None
    assert world.registry._pending_approval_close_retry_tasks == {}
    await world.registry.shutdown()

  asyncio.run(scenario())


def test_shutdown_cancels_pending_approval_close_retry(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  world = _cancel_world(monkeypatch, tmp_path)
  world.registry._approval_close_retry_base_sec = 30.0

  async def unavailable(**kwargs: Any) -> Any:
    raise RuntimeError("approval store unavailable")

  monkeypatch.setattr(world.store, "list_pending_requests_for_run", unavailable)

  async def scenario() -> None:
    await world.store.create(world.request)
    assert await world.registry.close_pending_approvals_for_cancel(world.record)
    retry = world.registry._pending_approval_close_retry_tasks[world.record.task_id]
    await asyncio.sleep(0)
    assert not retry.done()
    await world.registry.shutdown()
    assert retry.cancelled()
    assert world.registry._pending_approval_close_retry_tasks == {}

  asyncio.run(scenario())


def test_pending_approval_close_retry_remains_bounded_after_2000_failures(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  world = _cancel_world(monkeypatch, tmp_path)
  delays: list[float] = []
  attempts = 0

  async def sleep(delay: float) -> None:
    delays.append(delay)

  async def close(*_args: Any, **_kwargs: Any) -> str | None:
    nonlocal attempts
    attempts += 1
    return "approval store busy" if attempts <= 2000 else None

  monkeypatch.setattr(world.runner.asyncio, "sleep", sleep)
  monkeypatch.setattr(world.registry, "_close_pending_approvals", close)

  async def scenario() -> None:
    world.registry._ensure_pending_approval_close_retry(world.record)
    retry = world.registry._pending_approval_close_retry_tasks[world.record.task_id]
    await retry
    assert attempts == 2001
    assert len(delays) == attempts
    assert delays[0] == world.registry._approval_close_retry_base_sec
    assert all(0 < delay <= world.registry._approval_close_retry_max_sec for delay in delays)
    assert delays[10:] == [world.registry._approval_close_retry_max_sec] * (attempts - 10)
    assert world.registry._pending_approval_close_retry_tasks == {}

  asyncio.run(scenario())


@pytest.mark.parametrize(
  "failing_method",
  [
    "list_pending_requests_for_run",
    "cancel_undecided",
    "list_unacknowledged_approved_requests_for_run",
    "quarantine_ask",
  ],
)
def test_empty_exception_message_is_a_clean_pending_close_reason(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  failing_method: str,
) -> None:
  from agent_gateway.control_plane.runs_models import PendingApprovalsClose

  world = _cancel_world(monkeypatch, tmp_path)

  async def timeout(*args: Any, **kwargs: Any) -> Any:
    raise TimeoutError()

  monkeypatch.setattr(world.store, failing_method, timeout)

  async def scenario() -> None:
    await world.store.create(world.request)
    world.record.cancellation_requested = True
    world.record.event_lines = []
    if failing_method == "quarantine_ask":
      await world.store.transition_state(world.request.approval_id, "approved", decision="approved")
    reason = await world.registry._close_pending_approvals(world.record, schedule_retry=False)
    assert reason == "TimeoutError"
    assert PendingApprovalsClose(
      status="not_yet_closed", reason=reason,
    ).model_dump() == {"status": "not_yet_closed", "reason": "TimeoutError"}

  asyncio.run(scenario())


@pytest.mark.parametrize("decision_event", ["tool_approval_decided", "approval_decision_sent", None])
def test_cancel_of_completed_run_preserves_grant_and_closes_open_asks(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  decision_event: str | None,
) -> None:
  from agent_gateway.approval_policy import PersistentGrant, utc_now
  from agent_gateway.approval_store import RUN_ENDED_REASON
  world = _cancel_world(monkeypatch, tmp_path)
  request = replace(world.request, persistent_grant_scope="external_write:native_write")

  async def scenario() -> None:
    await world.store.create(request)
    await world.store.transition_state(request.approval_id, "approved", decision="approved")
    grant = await world.store.create_persistent_grant(PersistentGrant(
      grant_id="grant-completed", user_id=request.user_id, tool_name=request.tool_name,
      scope_hint=str(request.persistent_grant_scope), args_predicate=None,
      granted_at=utc_now(), expires_at=None, revoked_at=None,
      granted_via_approval_id=request.approval_id, policy_id=request.policy_id,
    ))
    later_ask = replace(
      request, approval_id="approval-later", tool_call_id="call-later",
      persistent_grant_scope=None,
    )
    await world.store.create(later_ask)
    world.record.event_lines = [world.ask]
    if decision_event is not None:
      world.record.event_lines.append({
        "type": decision_event, "approval_id": request.approval_id,
        "tool_call_id": request.tool_call_id,
      })
    world.record.state = "completed"
    response = await cancel_autonomous_run(
      world.registry, _session("owner-a", channel="web"), world.app_state,
      world.record.control_run_id,
    )
    assert response.state == "completed"
    assert response.pending_approvals_close is not None
    assert response.pending_approvals_close.status == "closed"
    assert world.record.cancellation_requested is False
    assert await world.store.find_persistent_grant(
      user_id=request.user_id, tool_name=request.tool_name, scope_hint=grant.scope_hint,
    ) == grant
    # A live lookup alone would not detect a cancellation fence left behind.
    assert (await world.store.create_persistent_grant(
      replace(grant, grant_id="grant-completed-after-cancel"),
    )).revoked_at is None
    closed = await world.store.get(later_ask.approval_id)
    assert closed is not None
    assert (closed.state, closed.decision_reason) == ("denied", RUN_ENDED_REASON)

  asyncio.run(scenario())

@pytest.mark.parametrize("restart_after_cancel_request", [False, True], ids=[
  "cancel-uncancelled-failed-run", "restart-cancel-requested-failed-run",
])
def test_failed_run_cancel_closes_asks_but_only_recorded_cancellation_fences_grants(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  restart_after_cancel_request: bool,
) -> None:
  from agent_gateway.approval_policy import ApprovalVote, PersistentGrant, utc_now
  from agent_gateway.approval_store import PersistentGrantCancellationFenced

  world = _cancel_world(monkeypatch, tmp_path)
  request = replace(world.request, persistent_grant_scope="external_write:native_write")

  async def scenario() -> None:
    await world.store.create(request)
    await world.store.record_vote(request.approval_id, ApprovalVote(
      vote_id="vote-failed", approval_id=request.approval_id,
      decider_id=request.user_id, decider_role="owner", decision="approved",
      decision_reason="allow_tool_type", decided_at=utc_now(),
    ))
    grant = await world.store.create_persistent_grant(PersistentGrant(
      grant_id="grant-failed", user_id=request.user_id, tool_name=request.tool_name,
      scope_hint=str(request.persistent_grant_scope), args_predicate=None,
      granted_at=utc_now(), expires_at=None, revoked_at=None,
      granted_via_approval_id=request.approval_id, policy_id=request.policy_id,
    ))
    pending = replace(
      request, approval_id="approval-failed-pending", tool_call_id="call-failed-pending",
      persistent_grant_scope=None,
    )
    await world.store.create(pending)
    world.record.state = "failed"
    world.record.error = "upstream model failure"
    world.record.approval_continuation = {
      "approval_id": pending.approval_id, "tool_call_id": pending.tool_call_id,
    }
    world.record.cancellation_requested = restart_after_cancel_request
    world.record.shutdown_requested = False
    world.record.event_lines = []
    registry = world.registry
    restarted = None
    try:
      assert registry._insert_task_manifest(world.record) is True
      if not restart_after_cancel_request:
        response = await cancel_autonomous_run(
          registry, _session("owner-a", channel="web"), world.app_state,
          world.record.control_run_id,
        )
        assert response.state == "failed"
        assert response.pending_approvals_close is not None
        assert response.pending_approvals_close.status == "closed"
        assert world.record.cancellation_requested is False
        closed = await world.store.get(pending.approval_id)
        assert closed is not None
        assert (closed.state, closed.decision_reason) == ("denied", RUN_CANCELLED_REASON)
      restarted = AutonomousRegistry(
        api_dir=tmp_path / "api", log_dir=world.record.log_path.parent,
        approval_store=world.store,
      )
      await restarted.close_pending_approvals_of_terminal_runs()
      restored = restarted.run_for_owner(
        world.record.control_run_id, world.record.owner_user_id,
      )
      assert restored is not None and restored is not world.record
      assert restored.state == "failed"
      assert restored.error == "upstream model failure"
      assert restored.cancellation_requested is restart_after_cancel_request
      assert restored.shutdown_requested is False
      closed = await world.store.get(pending.approval_id)
      assert closed is not None
      assert (closed.state, closed.decision_reason) == ("denied", RUN_CANCELLED_REASON)
      assert await world.store.find_persistent_grant(
        user_id=request.user_id, tool_name=request.tool_name, scope_hint=grant.scope_hint,
      ) == (None if restart_after_cancel_request else grant)
      late_grant = replace(grant, grant_id="grant-failed-after-close")
      if restart_after_cancel_request:
        with pytest.raises(PersistentGrantCancellationFenced):
          await world.store.create_persistent_grant(late_grant)
      else:
        assert (await world.store.create_persistent_grant(late_grant)).revoked_at is None
    finally:
      if restarted is not None:
        await restarted.shutdown()
      await registry.shutdown()

  asyncio.run(scenario())


def test_failed_run_settlement_outage_then_cancel_promotes_retry_without_rewriting_state_on_restart(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway.approval_policy import ApprovalVote, PersistentGrant, utc_now

  world = _cancel_world(monkeypatch, tmp_path)
  registry = world.registry
  registry._approval_close_retry_base_sec = 0.01
  request = replace(world.request, persistent_grant_scope="external_write:native_write")
  list_pending = world.store.list_pending_requests_for_run
  recovered = False
  attempts = 0

  async def unavailable(**kwargs: Any) -> Any:
    nonlocal attempts
    attempts += 1
    if not recovered:
      raise RuntimeError("store busy")
    return await list_pending(**kwargs)

  monkeypatch.setattr(world.store, "list_pending_requests_for_run", unavailable)

  async def scenario() -> None:
    nonlocal recovered
    restarted = None
    try:
      await world.store.create(request)
      await world.store.record_vote(request.approval_id, ApprovalVote(
        vote_id="vote-failed", approval_id=request.approval_id,
        decider_id=request.user_id, decider_role="owner", decision="approved",
        decision_reason="allow_tool_type", decided_at=utc_now(),
      ))
      grant = await world.store.create_persistent_grant(PersistentGrant(
        grant_id="grant-failed", user_id=request.user_id, tool_name=request.tool_name,
        scope_hint=str(request.persistent_grant_scope), args_predicate=None,
        granted_at=utc_now(), expires_at=None, revoked_at=None,
        granted_via_approval_id=request.approval_id, policy_id=request.policy_id,
      ))
      pending = replace(
        request, approval_id="approval-failed-pending", tool_call_id="call-failed-pending",
        persistent_grant_scope=None,
      )
      await world.store.create(pending)
      world.record.state = "failed"
      world.record.error = "upstream model failure"
      world.record.approval_continuation = {
        "approval_id": pending.approval_id, "tool_call_id": pending.tool_call_id,
      }
      world.record.event_lines = []
      assert world.record.cancellation_requested is False
      assert registry._insert_task_manifest(world.record) is True

      assert await registry.close_pending_approvals_of_ended_run(
        world.record.control_run_id, world.record.owner_user_id,
      ) is True
      retry = registry._pending_approval_close_retry_tasks[world.record.task_id]
      assert not retry.done()
      assert await registry.close_pending_approvals_for_cancel(world.record) == "RuntimeError: store busy"
      assert attempts == 2
      assert registry._pending_approval_close_retry_tasks[world.record.task_id] is retry
      still_pending = await world.store.get(pending.approval_id)
      assert still_pending is not None and still_pending.state == "pending_user"

      recovered = True
      await asyncio.wait_for(asyncio.shield(retry), timeout=2)
      closed = await world.store.get(pending.approval_id)
      assert closed is not None
      assert (closed.state, closed.decision_reason) == ("denied", RUN_CANCELLED_REASON)
      assert world.record.cancellation_requested is False

      restarted = AutonomousRegistry(
        api_dir=tmp_path / "api", log_dir=world.record.log_path.parent,
        approval_store=world.store,
      )
      await restarted.close_pending_approvals_of_terminal_runs()
      restored = restarted.run_for_owner(
        world.record.control_run_id, world.record.owner_user_id,
      )
      assert restored is not None and restored is not world.record
      assert restored.state == "failed"
      assert restored.error == "upstream model failure"
      assert restored.cancellation_requested is False
      assert await world.store.find_persistent_grant(
        user_id=request.user_id, tool_name=request.tool_name, scope_hint=grant.scope_hint,
      ) == grant
      late_grant = replace(grant, grant_id="grant-failed-after-restart")
      assert (await world.store.create_persistent_grant(late_grant)).revoked_at is None
    finally:
      if restarted is not None:
        await restarted.shutdown()
      await registry.shutdown()

  asyncio.run(scenario())



@pytest.mark.parametrize("message_id", ["x" * 2049, " leading", "trailing ", "\nleading", "trailing\t", ""])
def test_registry_rejects_invalid_explicit_operator_message_id(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  message_id: str,
) -> None:
  world = _cancel_world(monkeypatch, tmp_path)

  async def scenario() -> None:
    with pytest.raises(ValueError):
      await world.registry.send_operator_message(
        world.record.control_run_id, user_id="owner-a", channel="web",
        message="steer", message_id=message_id,
      )

  asyncio.run(scenario())


def test_unsettled_cancel_preserves_approval_close_failure_in_error_detail(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway.autonomous_runner import AutonomousCancelUnsettledError

  world = _cancel_world(monkeypatch, tmp_path)
  world.registry._approval_close_retry_base_sec = 30.0

  async def unsettled(task_id: str) -> dict[str, Any]:
    world.record.cancellation_requested = True
    raise AutonomousCancelUnsettledError("cancel_settlement_pending", "unsettled", run_id=task_id)

  async def timeout(**kwargs: Any) -> Any:
    raise TimeoutError()

  monkeypatch.setattr(world.registry, "cancel", unsettled)
  monkeypatch.setattr(world.store, "list_pending_requests_for_run", timeout)

  async def scenario() -> None:
    with pytest.raises(AutonomousCancelUnsettledError) as raised:
      await cancel_autonomous_run(
        world.registry, _session("owner-a", channel="web"), world.app_state,
        world.record.control_run_id,
      )
    assert raised.value.to_detail()["pending_approvals_close"] == {
      "status": "not_yet_closed", "reason": "TimeoutError",
    }
    assert await world.registry.close_pending_approvals_for_cancel(world.record) == "TimeoutError"
    await world.registry.shutdown()

  asyncio.run(scenario())


def test_cancel_without_approval_store_reports_not_yet_closed_even_with_empty_events(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway.control_plane.runs_models import PendingApprovalsClose

  world = _cancel_world(monkeypatch, tmp_path)
  world.registry._approval_store = None
  world.record.event_lines = []

  async def cancel(task_id: str) -> dict[str, Any]:
    world.cancels.append(task_id)
    world.record.state = "killed"
    world.record.cancellation_requested = True
    return {"task_id": task_id}

  monkeypatch.setattr(world.registry, "cancel", cancel)

  async def scenario() -> None:
    response = await cancel_autonomous_run(
      world.registry, _session("owner-a", channel="web"),
      SimpleNamespace(gateway_approval_store=None),
      world.record.control_run_id,
    )
    assert world.cancels == [world.record.task_id]
    assert response.state == "cancelled"
    assert response.pending_approvals_close == PendingApprovalsClose(
      status="not_yet_closed", reason="approval store unavailable",
    )
    assert response.completion is not None
    assert response.completion.pending_approval is None
    assert await world.registry.close_pending_approvals_of_ended_run_for_read(
      world.record.control_run_id, world.record.owner_user_id,
    ) == (True, "approval store unavailable")

  asyncio.run(scenario())


@pytest.mark.parametrize("delivery_state", ["absent", "pending", "published", "acknowledged"])
def test_cancel_fences_only_unacknowledged_approved_grants_without_local_events(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  delivery_state: str,
) -> None:
  from agent_gateway.approval_policy import ApprovalVote, PersistentGrant, utc_now
  from agent_gateway.control_plane.autonomous_approval_delivery import (
    autonomous_approval_delivery_context,
  )

  world = _cancel_world(monkeypatch, tmp_path)
  revoked_grants: list[PersistentGrant] = []

  async def record_grant_event(
    *, event_type: str, grant: PersistentGrant, **_kwargs: Any,
  ) -> None:
    if event_type == "persistent_grant_revoked":
      revoked_grants.append(grant)

  monkeypatch.setattr(
    world.store.audit_emitter, "emit_grant_event", record_grant_event, raising=False,
  )
  request = replace(world.request, persistent_grant_scope="external_write:native_write")
  world.record.event_lines = []
  identity = autonomous_approval_delivery_context(
    world.record, tool_call_id=request.tool_call_id, nonce="nonce-cancel",
  )

  async def cancel(task_id: str) -> dict[str, Any]:
    world.record.state = "killed"
    world.record.cancellation_requested = True
    return {"task_id": task_id}

  monkeypatch.setattr(world.registry, "cancel", cancel)

  async def scenario() -> None:
    await world.store.create(request)
    vote = ApprovalVote(
      vote_id="vote-cancel", approval_id=request.approval_id,
      decider_id=request.user_id, decider_role="owner", decision="approved",
      decision_reason="allow_tool_type", decided_at=utc_now(),
    )
    if delivery_state == "absent":
      await world.store.record_vote(request.approval_id, vote)
    else:
      await world.store.record_vote_with_autonomous_delivery(
        request.approval_id, vote, delivery=identity,
      )
    grant = await world.store.create_persistent_grant(PersistentGrant(
      grant_id="grant-cancel", user_id=request.user_id, tool_name=request.tool_name,
      scope_hint=str(request.persistent_grant_scope), args_predicate=None,
      granted_at=utc_now(), expires_at=None, revoked_at=None,
      granted_via_approval_id=request.approval_id, policy_id=request.policy_id,
    ))
    if delivery_state in {"published", "acknowledged"}:
      with world.store.autonomous_approval_delivery_append_transaction(
        request.approval_id, tool_call_id=request.tool_call_id,
        nonce=identity["nonce"], approved=True,
      ):
        pass
    if delivery_state == "acknowledged":
      delivery = await world.store.get_autonomous_approval_delivery(
        request.approval_id, tool_call_id=request.tool_call_id, nonce=identity["nonce"],
      )
      assert delivery is not None
      await world.store.acknowledge_autonomous_approval_delivery(
        request.approval_id, **identity, approved=True,
        decided_at_ns=delivery["decided_at_ns"],
      )
    response = await cancel_autonomous_run(
      world.registry, _session("owner-a", channel="web"), world.app_state,
      world.record.control_run_id,
    )
    assert response.state == "cancelled"
    assert response.pending_approvals_close is not None
    assert response.pending_approvals_close.status == "closed"
    stored_grant = await world.store.find_persistent_grant(
      user_id=request.user_id, tool_name=request.tool_name, scope_hint=grant.scope_hint,
    )
    assert stored_grant == (grant if delivery_state == "acknowledged" else None)
    assert len(revoked_grants) == (0 if delivery_state == "acknowledged" else 1)
    if revoked_grants:
      assert revoked_grants[0].grant_id == grant.grant_id
      assert revoked_grants[0].revoked_at is not None
    if delivery_state != "acknowledged":
      from agent_gateway.approval_store import PersistentGrantCancellationFenced

      with pytest.raises(PersistentGrantCancellationFenced):
        await world.store.create_persistent_grant(replace(grant, grant_id="late-grant"))

  asyncio.run(scenario())


@pytest.mark.parametrize("with_store", [False, True])
def test_ended_run_vote_uses_the_doors_store_or_reports_it_unavailable(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  with_store: bool,
) -> None:
  from agent_gateway.control_plane.autonomous_approval_delivery import answer_vote_on_ask_of_ended_run
  from agent_gateway.approval_store import RUN_ENDED_REASON

  world = _cancel_world(monkeypatch, tmp_path)
  world.registry._approval_store = None
  world.record.state = "failed"
  world.record.event_lines = []

  async def scenario() -> None:
    await world.store.create(world.request)
    answer = await answer_vote_on_ask_of_ended_run(
      registry=world.registry, store=world.store if with_store else None,
      request_record=world.request, approved=True,
    )
    assert answer is not None
    if with_store:
      assert answer.status_code == 200
      closed = await world.store.get(world.request.approval_id)
      assert closed is not None
      assert (closed.state, closed.decision_reason) == ("denied", RUN_ENDED_REASON)
    else:
      assert answer.status_code == 503
      assert answer.body == {
        "error": "approval store unavailable",
        "approval_id": world.request.approval_id,
        "run_id": world.record.control_run_id,
      }

  asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["TimeoutError", "detail", "x" * 20000])
def test_pending_close_preserves_the_full_valid_reason_domain(reason: str) -> None:
  from agent_gateway.control_plane.runs_models import PendingApprovalsClose

  assert PendingApprovalsClose(status="not_yet_closed", reason=reason).reason == reason


@pytest.mark.parametrize("reason", [None, "", " \n\t", "bad\x00reason", " leading", "trailing ", "x" * 20001])
def test_pending_close_rejects_invalid_reason(reason: str | None) -> None:
  from pydantic import ValidationError
  from agent_gateway.control_plane.runs_models import PendingApprovalsClose

  with pytest.raises(ValidationError):
    PendingApprovalsClose(status="not_yet_closed", reason=reason)


def test_closed_pending_approvals_cannot_carry_a_reason() -> None:
  from pydantic import ValidationError
  from agent_gateway.control_plane.runs_models import PendingApprovalsClose

  assert PendingApprovalsClose(status="closed").model_dump() == {"status": "closed", "reason": None}
  with pytest.raises(ValidationError):
    PendingApprovalsClose(status="closed", reason="already closed")


@pytest.mark.parametrize("shutdown", [False, True])
def test_cancel_requested_approval_park_settles_as_killed(monkeypatch, tmp_path, shutdown):
  world = _cancel_world(monkeypatch, tmp_path)
  record = world.record
  record.state = "completed"
  record.error = None
  record.cancellation_requested = True
  record.shutdown_requested = shutdown
  monkeypatch.setattr(
    world.registry, "_terminal_settlement",
    lambda *_args, **_kwargs: ("awaiting_approval", None, None),
  )
  assert world.registry._apply_terminal_event_state(record)
  assert record.state == "killed"
  assert record.error == (
    "Process terminated during gateway shutdown" if shutdown else "Process terminated by user"
  )


@pytest.mark.parametrize("error_kind", ["timeout", "reservation", "padded", "nul", "long"])
def test_cancel_close_exception_reasons_fit_jobs_long_text(monkeypatch, tmp_path, error_kind):
  from agent_gateway.approval_remote import ApprovalRemoteReservationActive
  from api.jobs.read_models import PendingApprovalsClose

  world = _cancel_world(monkeypatch, tmp_path)
  errors = {
    "timeout": TimeoutError(),
    "reservation": ApprovalRemoteReservationActive(),
    "padded": RuntimeError("  padded error\n"),
    "nul": RuntimeError("bad\x00error"),
    "long": RuntimeError("  " + "x" * 20_001 + "\n"),
  }

  async def unavailable(**_kwargs):
    raise errors[error_kind]

  async def cancel(task_id):
    world.record.state = "killed"
    world.record.cancellation_requested = True
    return {"task_id": task_id}

  monkeypatch.setattr(world.store, "list_pending_requests_for_run", unavailable)
  monkeypatch.setattr(world.registry, "cancel", cancel)

  async def scenario():
    response = await cancel_autonomous_run(
      world.registry, _session("owner-a", channel="web"), world.app_state,
      world.record.control_run_id,
    )
    close = response.pending_approvals_close
    assert close is not None and close.reason is not None
    assert close.reason == close.reason.strip()
    assert not close.reason.endswith(": ")
    assert "\x00" not in close.reason
    assert len(close.reason) <= 20_000
    if error_kind == "long":
      assert close.reason.endswith("...")
    assert PendingApprovalsClose.model_validate(close.model_dump()).reason == close.reason
    await world.registry.shutdown()

  asyncio.run(scenario())


def test_startup_closes_cancelled_manifest_asks_and_revokes_unacknowledged_grant(monkeypatch, tmp_path):
  from agent_gateway.approval_policy import PersistentGrant, utc_now

  world = _cancel_world(monkeypatch, tmp_path)
  request = replace(world.request, persistent_grant_scope="external_write:native_write")

  async def scenario():
    await world.store.create(request)
    await world.store.transition_state(request.approval_id, "approved", decision="approved")
    grant = await world.store.create_persistent_grant(PersistentGrant(
      grant_id="grant-crash", user_id=request.user_id, tool_name=request.tool_name,
      scope_hint=str(request.persistent_grant_scope), args_predicate=None,
      granted_at=utc_now(), expires_at=None, revoked_at=None,
      granted_via_approval_id=request.approval_id, policy_id=request.policy_id,
    ))
    pending = replace(request, approval_id="approval-crash-pending", tool_call_id="call-crash")
    await world.store.create(pending)
    log_dir = tmp_path / "recovered"
    write_v6_manifest(
      log_dir, world.record.task_id, state="killed",
      control_run_id=request.run_id, user_id=request.user_id,
      owner_user_id=request.user_id, session_id=request.session_id,
      cancellation_requested=True,
    )
    recovered = AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)
    recovered._approval_store = world.store
    await recovered.close_pending_approvals_of_terminal_runs()
    closed = await world.store.get(pending.approval_id)
    assert closed is not None
    assert (closed.state, closed.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert await world.store.find_persistent_grant(
      user_id=request.user_id, tool_name=request.tool_name, scope_hint=grant.scope_hint,
    ) is None
    from agent_gateway.approval_store import PersistentGrantCancellationFenced
    with pytest.raises(PersistentGrantCancellationFenced):
      await world.store.create_persistent_grant(replace(grant, grant_id="grant-after-crash"))
    await recovered.shutdown()

  asyncio.run(scenario())


@pytest.mark.parametrize("reason", [" leading", "trailing ", "bad\x00reason", "x" * 20001])
def test_close_reason_validator_rejects_non_long_text(reason):
  from agent_gateway.control_plane.runs_models import validate_pending_approvals_close_reason

  with pytest.raises(ValueError):
    validate_pending_approvals_close_reason("not_yet_closed", reason)


@pytest.mark.parametrize("door", ["resume", "message"])
def test_job_bound_run_refuses_direct_continuation(monkeypatch, tmp_path, door):
  from agent_gateway.named_refusal import NamedRefusal
  from .test_autonomous_pr5a import _write_resumable_skill

  processes, _ = _install_fake_spawn(monkeypatch)
  skills = tmp_path / "skills"
  _write_resumable_skill(skills)
  app = _make_app(monkeypatch, tmp_path, control_skills_dir=skills)
  registry = app.state.subprocess_registry
  session = _session("alice")
  job_id = "job_" + "1" * 32

  async def scenario():
    started = await dispatch_autonomous_run(
      registry, session, app.state,
      AutonomousDispatchRequest(kind="autonomous", profile="analyst", mode="skill",
        skill="resumable-skill", channel="tui"),
      channel="tui", control_run_id="job-run-1", job_id=job_id,
    )
    record = registry.run_for_owner(started.run_id, "alice")
    assert record is not None
    processes[0].returncode = 1
    await registry.wait(record.task_id, timeout_sec=2)
    record.state = "interrupted"
    try:
      with pytest.raises(NamedRefusal) as caught:
        if door == "resume":
          await resume_autonomous_run(registry, session, app.state, started.run_id,
            AutonomousResumeRequest())
        else:
          await send_autonomous_operator_message(registry, session, app.state, started.run_id,
            AutonomousRunMessageRequest(message="continue", message_id="direct-1"))
      assert caught.value.code == "autonomous_run_job_bound"
      assert caught.value.http_status == 409
      assert f"hank job resume {job_id}" in str(caught.value)
      assert len(processes) == 1
      assert record.resumed_as == []
      resumed = await resume_autonomous_run(registry, session, app.state, started.run_id,
        AutonomousResumeRequest(), successor_control_run_id="job-run-2")
      assert resumed.run_id == "job-run-2"
      successor = registry.run_for_owner(resumed.run_id, "alice")
      assert successor is not None and successor.job_id == job_id
    finally:
      await registry.shutdown(grace_sec=0)

  asyncio.run(scenario())


@pytest.mark.asyncio
async def test_job_bound_input_answer_still_resumes(monkeypatch, tmp_path):
  from agent_gateway.control_plane.runs_models import AutonomousInputAnswer
  from agent_gateway.tool_availability import parse_tool_answer_record
  # The same tool answer test_autonomous_runner.py pins (_TOOL_ANSWER), parsed as a run's manifest load parses it.
  tool_answer = parse_tool_answer_record({
    "available": ["docs_fetch", "late_tool"], "shown": ["docs_fetch"],
    "on_demand": {"late-pack": ["late_tool"]}, "not_here": [], "connect": [], "overrides": [],
    "defaults_version": 1, "defaults_hash": "h",
    "situation": {
      "agent_type": "analyst", "surface": "web", "run_kind": "chat_turn",
      "model_route": None, "tenant": None, "skills": [],
    },
  }, source="test launch_tool_answer")

  monkeypatch.setenv("AGENT_SESSION_LOG_LAYOUT", "v2")
  log_base = tmp_path / "session-logs"
  log_base.mkdir(mode=0o700)
  monkeypatch.setenv("AGENT_SESSION_LOG_BASE_DIR", str(log_base))
  processes, _ = _install_fake_spawn(monkeypatch)
  app = _make_app(monkeypatch, tmp_path)
  registry = app.state.subprocess_registry
  session = _session("alice")
  started = await dispatch_autonomous_run(registry, session, app.state, _dispatch(),
    channel="tui", job_id="job_" + "1" * 32)
  record = registry.run_for_owner(started.run_id, "alice")
  assert record is not None
  store = registry._run_store
  decision_id = "dec_" + "1" * 32
  assert store.record_call_intent(control_run_id=started.run_id, call_seq=1,
    tool_call_id="input-call", tool_name="request_input", tool_risk="idempotent_write", intent_at=1.0)
  assert store.record_input_request(control_run_id=started.run_id, call_seq=1,
    decision_id=decision_id, request_json='{"kind":"boolean","prompt":"Proceed?"}',
    requested_at=2.0) is None
  answer = AutonomousInputAnswer(decision_id=decision_id, tool_call_id="input-call",
    answer={"kind": "boolean", "value": True})
  processes[0].returncode = 1
  await registry.wait(record.task_id, timeout_sec=2)
  record.state = "interrupted"
  # The owner continues an answered question only for a run whose tool answer was pinned
  # at launch (runs_helpers.py input_continuation_missing_tool_answer).
  record.launch_tool_answer = tool_answer
  try:
    resumed = await resume_autonomous_run(
      registry, session, app.state, record.control_run_id,
      AutonomousResumeRequest(input_answer=answer),
    )
    successor = registry._find_by_control_run_id(resumed.run_id)
    assert successor is not None and successor.job_id == record.job_id
    assert successor.resumed_input_decision_id == answer.decision_id
  finally:
    await registry.shutdown(grace_sec=0)


def _rehydrate_beside_good_runs(tmp_path: Path, bad_owner_fields: dict[str, Any] | None) -> AutonomousRegistry:
  """A store holding run-bad (user_id "7", owner from ``bad_owner_fields``; None drops the key)
  beside two well-formed runs, rehydrated by a fresh registry."""
  log_dir = tmp_path / "logs"
  write_v6_manifest(log_dir, "bg_0", control_run_id="run-good", user_id="7", owner_user_id="7")
  write_v6_manifest(log_dir, "bg_1", control_run_id="run-bad", user_id="7", **(bad_owner_fields or {}))
  write_v6_manifest(log_dir, "bg_2", control_run_id="run-other", user_id="8", owner_user_id="8")
  if bad_owner_fields is None:
    manifest = dict(read_run_manifest(log_dir, "bg_1"))
    del manifest["owner_user_id"]
    store_run_manifest(log_dir, manifest)
  return AutonomousRegistry(api_dir=tmp_path / "api", log_dir=log_dir)


async def _every_door_is_not_found(registry: AutonomousRegistry, reader: str, control_run_id: str) -> None:
  app_state = SimpleNamespace()
  session = _session(reader)
  for door in (
    lambda: read_autonomous_run(registry, session, app_state, control_run_id),
    lambda: resume_autonomous_run(registry, session, app_state, control_run_id, AutonomousResumeRequest()),
    lambda: send_autonomous_operator_message(
      registry, session, app_state, control_run_id,
      AutonomousRunMessageRequest(message="steer left", message_id="m-1"),
    ),
    lambda: cancel_autonomous_run(registry, session, app_state, control_run_id),
  ):
    with pytest.raises(AutonomousRunNotFound) as missing:
      await door()
    assert type(missing.value) is AutonomousRunNotFound


@pytest.mark.parametrize(
  "owner",
  ["", "   ", None, 7, ["7"], " 7 "],
  ids=["blank", "whitespace", "null", "int", "list", "padded"],
)
def test_a_run_whose_owner_user_id_is_malformed_is_held_by_nobody_not_by_its_user_id(
  tmp_path: Path, caplog: pytest.LogCaptureFixture, owner: object,
) -> None:
  with caplog.at_level("WARNING"):
    registry = _rehydrate_beside_good_runs(tmp_path, {"owner_user_id": owner})

  async def scenario() -> None:
    # The record's user_id ("7"), another person and the good runs' owners: none reaches it.
    for reader in ("7", "8", "alice"):
      await _every_door_is_not_found(registry, reader, "run-bad")
    # The runs beside it load and stay their owners'.
    assert (await read_autonomous_run(registry, _session("7"), SimpleNamespace(), "run-good")).run_id == "run-good"
    assert (await read_autonomous_run(registry, _session("8"), SimpleNamespace(), "run-other")).run_id == "run-other"
    await _every_door_is_not_found(registry, "7", "run-other")

  asyncio.run(scenario())
  assert {task.control_run_id for task in registry._tasks.values()} == {"run-good", "run-other"}
  # Declined, named for the operator by run and field, never by value, and owned by nobody.
  declined = registry._declined_runs["run-bad"]
  assert declined.owner_user_id == ""
  assert "owner_user_id" in declined.reason and "run-bad" in declined.reason
  assert repr(owner) not in declined.reason
  assert "Skipping autonomous manifest with invalid identity" in caplog.text
  assert run_manifest_exists(tmp_path / "logs", "bg_1")


def test_a_run_whose_record_has_no_owner_user_id_is_held_by_nobody(
  tmp_path: Path,
) -> None:
  # The gateway has written owner_user_id on every run since 32ad8fa4d4; a record without
  # it is not the gateway's, and its user_id never stands in for the owner.
  registry = _rehydrate_beside_good_runs(tmp_path, None)

  async def scenario() -> None:
    for reader in ("7", "8"):
      await _every_door_is_not_found(registry, reader, "run-bad")
    assert (await read_autonomous_run(registry, _session("7"), SimpleNamespace(), "run-good")).run_id == "run-good"

  asyncio.run(scenario())
  declined = registry._declined_runs["run-bad"]
  assert declined.owner_user_id == "" and "owner_user_id is absent" in declined.reason


def test_a_well_formed_owner_differing_from_user_id_is_the_owner(
  tmp_path: Path,
) -> None:
  registry = _rehydrate_beside_good_runs(tmp_path, {"owner_user_id": "8"})

  async def scenario() -> None:
    assert (await read_autonomous_run(registry, _session("8"), SimpleNamespace(), "run-bad")).run_id == "run-bad"
    await _every_door_is_not_found(registry, "7", "run-bad")

  asyncio.run(scenario())
  assert "run-bad" not in registry._declined_runs


def test_declined_run_ask_refuses_approving_vote_and_allows_denial(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from agent_gateway.autonomous_runner import DeclinedRun
  from agent_gateway.control_plane.approvals import _parked_approval_records
  from agent_gateway.control_plane.autonomous_approval_delivery import answer_vote_on_ask_of_ended_run
  from agent_gateway.tool_policy_registry import PreparedToolCall

  world = _cancel_world(monkeypatch, tmp_path)
  world.registry._tasks.clear()
  world.registry._declined_runs[world.record.control_run_id] = DeclinedRun(
    control_run_id=world.record.control_run_id,
    task_id=world.record.task_id,
    owner_user_id=world.request.user_id,
    reason="corrupt manifest",
  )

  async def scenario() -> None:
    await world.store.create(world.request)
    await world.store.record_executable_binding(
      approval_id=world.request.approval_id,
      job_id="job-declined-1",
      tool_call_id=world.request.tool_call_id,
      nonce="nonce-declined-1",
      tenant_storage_id=world.request.user_id,
      tool_name=world.request.tool_name,
      prepared_call=PreparedToolCall({"ticker": "AAPL"}),
      dispatch_context={"call_index": 0},
      credential_generation_ref=None,
    )
    listed = await _parked_approval_records(
      world.store,
      owner_user_id=world.request.user_id,
      channel=world.request.channel,
      listed_approval_ids=set(),
      delegation_grant_cache={},
      autonomous_registry=world.registry,
    )
    assert len(listed) == 1
    assert listed[0]["run_unreadable"] is True
    assert listed[0]["run_unreadable_reason"] == "corrupt manifest"

    approve_answer = await answer_vote_on_ask_of_ended_run(
      registry=world.registry,
      store=world.store,
      request_record=world.request,
      approved=True,
    )
    assert approve_answer is not None
    assert approve_answer.status_code == 409
    assert approve_answer.body["code"] == "run_unreadable"
    still_pending = await world.store.get(world.request.approval_id)
    assert still_pending is not None and still_pending.state == "pending_user"

    deny_answer = await answer_vote_on_ask_of_ended_run(
      registry=world.registry,
      store=world.store,
      request_record=world.request,
      approved=False,
    )
    assert deny_answer is None

  asyncio.run(scenario())


def test_startup_terminal_run_close_queries_once_per_owner_not_per_ended_run(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  from dataclasses import replace as dc_replace

  world = _cancel_world(monkeypatch, tmp_path)
  world.record.state = "completed"
  for idx in range(25):
    extra = dc_replace(
      world.record,
      task_id=f"bg_hist_{idx}",
      control_run_id=f"bg_hist_{idx}",
      session_id=f"bg_hist_{idx}",
      state="completed",
    )
    world.registry._tasks[extra.task_id] = extra

  per_run_calls: list[str] = []
  orig_list_for_run = world.store.list_pending_requests_for_run

  async def _counting_list_for_run(*, user_id: str, request_id: str, run_id: str, session_id: str):
    per_run_calls.append(run_id)
    return await orig_list_for_run(
      user_id=user_id, request_id=request_id, run_id=run_id, session_id=session_id,
    )

  monkeypatch.setattr(world.store, "list_pending_requests_for_run", _counting_list_for_run)

  async def scenario() -> None:
    await world.store.create(world.request)
    await world.registry.close_pending_approvals_of_terminal_runs()
    closed = await world.store.get(world.request.approval_id)
    assert closed is not None and closed.state == "denied"

  asyncio.run(scenario())
  assert per_run_calls == [world.record.control_run_id]
