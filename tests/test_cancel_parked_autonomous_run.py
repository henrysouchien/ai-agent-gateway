"""Cancelling a detached autonomous run through ``DELETE /control/runs/{id}``.

A parked run (its ask recorded a durable continuation and its process exited)
has no process to deliver a denial to, so cancelling it ends it first, then
denies the request ``run_cancelled`` without a delivery row or a successor
launched from its captured call. A live run also stops before its asks close;
an operator's deny of a parked run still relaunches.
"""

from __future__ import annotations

import asyncio
import json
import signal
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from agent_gateway.approval_policy import ApprovalVote
from agent_gateway.approvals import _record_durable_vote_and_continue
from agent_gateway.approval_store import RUN_CANCELLED_REASON, SQLiteApprovalStore
from agent_gateway.approval_remote import (
  ApprovalRemoteOperation,
  ApprovalRemoteReservationActive,
  BoundApprovalRemoteClient,
  encode_operation_result,
  parse_remote_request,
)
from agent_gateway.approval_remote_store import (
  RemoteApprovalRequestStore,
  RuntimeExecutionAuditEmitter,
)
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.control_plane.autonomous_approval_delivery import (
  autonomous_approval_delivery_context,
  autonomous_decision_unavailable,
  deliver_autonomous_approval_outbox,
)
from agent_gateway.control_run_lifecycle import canonical_control_run_state
from agent_gateway.session import GatewaySession
from agent_gateway.single_user_policy import SingleUserApprovalPolicy

from test_autonomous_approval_channel import (  # noqa: F401
  owner_session_host_policy,
  parked_detached_approval,
)


def _owner() -> GatewaySession:
  """The run owner's authenticated control session (`hank control …`)."""

  return GatewaySession(
    session_id="control-owner", api_key_hash="control", created_at=0,
    expires_at=2**31, user_id="42", owner_user_id="42", role="owner",
    kind="control", channel="cli",
  )


class _AuditEmitter:
  async def emit_audit_for_lifecycle_event(self, **_kwargs: Any) -> None:
    return None


def _prepare(parked: Any, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
  """Audited store, the run's published ask on its event record, a launch recorder."""

  store = SQLiteApprovalStore(parked.store.path, audit_emitter=_AuditEmitter())
  parked.registry._approval_store = store
  source = parked.source
  source.event_lines = [{
    "type": "tool_approval_request",
    "approval_id": parked.parked["approval_id"],
    "tool_call_id": "call-original",
    "nonce": parked.parked["nonce"],
    "tool_name": "native_write",
  }]
  # The same ask on the run's durable events file, which a restart reads.
  Path(parked.root, f"{source.task_id}.events.jsonl").write_text(
    json.dumps(source.event_lines[0]) + "\n", encoding="utf-8",
  )
  parked.registry._write_task_manifest(source)
  launches: list[dict[str, Any]] = []

  async def launch_process(**kwargs: Any) -> dict[str, str]:
    launches.append(kwargs)
    successor = replace(
      source, task_id="bg_successor", session_id="bg_successor",
      control_run_id="run-successor", state="running",
      resumed_from=kwargs["resumed_from"], reaper_task=None,
      approval_continuation=None,
      launch_approval_continuation=kwargs["approval_continuation"],
      resumed_approval_id=kwargs["approval_continuation"]["approval_id"],
    )
    parked.registry._tasks[successor.task_id] = successor
    return {"run_id": successor.control_run_id, "task_id": successor.task_id}

  monkeypatch.setattr(parked.registry, "start", launch_process)
  return SimpleNamespace(
    store=store, source=source, launches=launches,
    approval_id=parked.parked["approval_id"], nonce=parked.parked["nonce"],
  )


def _app_state(registry: AutonomousRegistry, store: SQLiteApprovalStore) -> SimpleNamespace:
  async def root_continue(_request: Any) -> SimpleNamespace:
    # A detached run's approval has no root turn in this gateway's ledger.
    return SimpleNamespace(status="not_root", job_id=None, turn_id=None, tool_call_id=None)

  async def child_continue(request: Any) -> Any:
    # `api/agent/interactive/child_continue.py:86-92`: the subprocess registry
    # answers first; a detached run never reaches interactive restoration.
    outcome = await registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id=request.tenant_storage_id,
    )
    assert outcome is not None, "a detached approval fell through to interactive restore"
    return outcome

  return SimpleNamespace(
    gateway_approval_store=store,
    gateway_approval_policy=SingleUserApprovalPolicy(store=store),
    subprocess_registry=registry,
    root_continue_hook=root_continue, child_continue_hook=child_continue,
  )


def _delete_run_endpoint(registry: AutonomousRegistry, store: SQLiteApprovalStore) -> tuple[Any, Any]:
  """``DELETE /control/runs/{id}``: the route's own entry, mounted from ``build_runs_router``."""
  from fastapi import Request
  from fastapi.routing import APIRoute

  from agent_gateway.control_plane import runs

  auth: Any = SimpleNamespace(
    verify_token=lambda _token: _owner(),
    session_store=SimpleNamespace(get_session=lambda _id: None),
  )
  router = runs.build_runs_router(auth=auth, autonomous_registry=registry)
  endpoint = next(
    route.endpoint for route in router.routes
    if isinstance(route, APIRoute) and route.path == "/runs/{control_run_id}"
    and route.methods and "DELETE" in route.methods
  )
  request = Request({
    "type": "http", "headers": [(b"authorization", b"Bearer test")],
    "app": SimpleNamespace(state=_app_state(registry, store)),
  })
  return endpoint, request


async def _delete_run(
  parked: Any,
  store: SQLiteApprovalStore,
  *,
  registry: AutonomousRegistry | None = None,
  expected_state: str = "cancelled",
  payload: dict[str, Any] | None = None,
) -> Exception | None:
  """Cancel through the real delete route and return any approval refusal."""
  from fastapi import HTTPException

  run_registry: AutonomousRegistry = registry if registry is not None else parked.registry
  record = run_registry._tasks[parked.source.task_id]
  endpoint, request = _delete_run_endpoint(run_registry, store)
  try:
    response = await endpoint(request, record.task_id)
  except HTTPException as exc:
    return exc
  # The route answers with the record's projection at return: a parked run is already
  # `cancelled`; a live one carries `cancellation_requested` until its process exits.
  assert response.task_id == record.task_id
  if payload is not None:
    payload.update(response.model_dump(mode="json"))
  state = canonical_control_run_state(response.state)
  assert state == expected_state or (
    state in {"running", "approval_pending"} and record.cancellation_requested is True
  )
  return None


async def _durable_decision(
  registry: AutonomousRegistry,
  store: SQLiteApprovalStore,
  approval_id: str,
  *,
  approved: bool,
) -> dict[str, Any]:
  """The durable decision route ``hank control approve`` takes for a captured call.

  ``control_plane/approvals.py::_resolve_parked_approval_decision`` →
  ``approvals.py::_record_durable_vote_and_continue``.
  """

  located = await store._locate_request_for_decision(
    approval_id=approval_id, tenant_storage_id="42",
  )
  assert located is not None
  request_record, locator, nonce = located
  assert locator.job_id == "bg_7"
  return await _record_durable_vote_and_continue(
    authenticated=_owner(), tenant_storage_id="42", request_record=request_record,
    locator=locator, nonce=nonce, store=store, policy=SingleUserApprovalPolicy(store=store),
    decider_id="42", decider_role="owner", approved=approved,
    caller_kind="human", decider_signed_in=True,
    allow_tool_type=False, reason=None, app_state=_app_state(registry, store),
  )


async def _crash_after_cancel_before_deny(
  parked: Any,
  prepared: SimpleNamespace,
) -> None:
  """Rehearse a retained store-first crash record from before the cancel-first cutover."""
  registry = parked.registry
  prepared.source.cancellation_requested = True
  close_error = await registry.close_pending_approvals_for_cancel(
    prepared.source, approval_store=prepared.store,
  )
  assert close_error is None
  # A retained old record can have a closed ask before its parked run stops.
  # Startup reconciliation must still repair that compatibility frontier.
  assert prepared.source.state == "awaiting_approval"
  decided = await prepared.store.get(prepared.approval_id)
  assert decided is not None and (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
  assert await prepared.store.get_autonomous_approval_delivery(
    prepared.approval_id, tool_call_id="call-original", nonce=prepared.nonce,
  ) is None
  assert prepared.launches == []


async def _assert_call_not_executed(prepared: SimpleNamespace) -> None:
  binding, _ = await prepared.store._read_executable_binding_for_executor(
    approval_id=prepared.approval_id,
    job_id="bg_7", tool_call_id="call-original", nonce=prepared.nonce,
    tenant_storage_id="42",
  )
  assert await prepared.store._read_completed_executable_result_for_executor(
    binding=binding,
  ) is None


def test_cancel_of_parked_run_ends_cancelled_and_launches_no_successor(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """(a) Fails before: the cancel's denial relaunched the parked run (`5adac74007`)."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  prepared.source.event_lines = []

  async def scenario() -> None:
    assert prepared.source.state == "awaiting_approval"
    assert prepared.source.approval_continuation is not None
    assert await _delete_run(parked, prepared.store) is None
    decided = await prepared.store.get(prepared.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert prepared.launches == []
    assert prepared.source.resumed_as == []
    assert prepared.source.state == "killed"
    assert canonical_control_run_state(prepared.source.state) == "cancelled"
    await _assert_call_not_executed(prepared)

  asyncio.run(scenario())


@pytest.mark.parametrize("execution_state", ["claimed", "completed"])
def test_cancel_keeps_grant_of_an_approved_parked_call_already_consumed(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
  execution_state: str,
) -> None:
  from agent_gateway.approval_policy import PersistentGrant, utc_now

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  prepared.source.event_lines = []

  async def scenario() -> None:
    request = await prepared.store.get(prepared.approval_id)
    assert request is not None
    with prepared.store._connection() as conn:
      conn.execute(
        "UPDATE approval_requests SET tool_class = ? WHERE approval_id = ?",
        ("external_write", request.approval_id),
      )
      conn.commit()
    request = await prepared.store.get(prepared.approval_id)
    assert request is not None
    await prepared.store.update_request(replace(
      request,
      persistent_grant_scope="external_write:native_write",
    ))
    decision = await prepared.store.record_vote(
      request.approval_id,
      ApprovalVote(
        vote_id="consumed-approval", approval_id=request.approval_id,
        decider_id=request.user_id, decider_role="owner", decision="approved",
        decision_reason="allow_tool_type", decided_at=utc_now(),
        caller_kind="human", decider_signed_in=True,
      ),
    )
    grant = await prepared.store.create_persistent_grant(PersistentGrant(
      grant_id="grant-consumed", user_id=request.user_id, tool_name=request.tool_name,
      scope_hint="external_write:native_write", args_predicate=None,
      granted_at=utc_now(), expires_at=None, revoked_at=None,
      granted_via_approval_id=request.approval_id, policy_id=request.policy_id,
    ))
    binding, _ = await prepared.store._read_executable_binding_for_executor(
      approval_id=request.approval_id,
      job_id="bg_7", tool_call_id="call-original", nonce=prepared.nonce,
      tenant_storage_id=request.user_id,
    )
    assert await prepared.store._claim_executable_binding_for_executor(
      binding=binding, decision_state_version=decision.state_version, claim_token="consumed-call",
    ) is None
    if execution_state == "completed":
      await prepared.store._complete_executable_binding_for_executor(
        binding=binding, decision_state_version=decision.state_version,
        claim_token="consumed-call", tool_result=({"written": True}, None),
      )
    assert await _delete_run(parked, prepared.store) is None
    assert prepared.source.cancellation_requested is True
    assert await prepared.store.find_persistent_grant(
      user_id=request.user_id, tool_name=request.tool_name, scope_hint=grant.scope_hint,
    ) == grant
    assert prepared.launches == []

  asyncio.run(scenario())


def test_operator_deny_of_parked_run_still_relaunches_with_the_denial(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """(b) Contrast: a human deny reaches the successor, which returns it to the model."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)

  async def scenario() -> None:
    request = await prepared.store.record_vote_with_autonomous_delivery(
      prepared.approval_id,
      ApprovalVote(
        vote_id="owner-deny", approval_id=prepared.approval_id,
        decider_id="42", decider_role="owner", decision="denied",
        decision_reason="Not this account", decided_at=datetime.now(UTC),
      ),
      delivery=autonomous_approval_delivery_context(
        prepared.source, tool_call_id="call-original", nonce=prepared.nonce,
      ),
    )
    delivery = await prepared.store.get_autonomous_approval_delivery(
      prepared.approval_id, tool_call_id="call-original", nonce=prepared.nonce,
    )
    assert delivery is not None
    await deliver_autonomous_approval_outbox(
      registry=parked.registry, store=prepared.store, record=prepared.source,
      request_record=request, delivery=delivery, approval_id=prepared.approval_id,
      tool_call_id="call-original", nonce=prepared.nonce,
      approved=False, user_id="42", channel="cli",
    )
    assert len(prepared.launches) == 1
    signed = prepared.launches[0]["approval_continuation"]
    assert (signed["decision"], signed["decision_reason"]) == ("denied", "Not this account")
    assert signed["claim_token_sha256"] is None
    assert prepared.launches[0]["approval_claim_token"] is None
    assert prepared.source.state == "continued"
    await _assert_call_not_executed(prepared)

  asyncio.run(scenario())


def test_approve_after_cancel_neither_relaunches_nor_executes(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """(c) The cancelled request is terminal; every later continuation entry refuses."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)

  async def scenario() -> None:
    assert await _delete_run(parked, prepared.store) is None
    late = await prepared.store.record_vote(
      prepared.approval_id,
      ApprovalVote(
        vote_id="late-approve", approval_id=prepared.approval_id,
        decider_id="42", decider_role="owner", decision="approved",
        decision_reason=None, decided_at=datetime.now(UTC),
        caller_kind="human", decider_signed_in=True,
      ),
    )
    assert (late.state, late.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    # `hank control approve` on the cancelled run: the durable decision route answers
    # `conflict` with the request's state unchanged (R20 leg A), not a refusal.
    late_vote = await _durable_decision(
      parked.registry, prepared.store, prepared.approval_id, approved=True,
    )
    assert late_vote["outcome"] == "conflict"
    after = await prepared.store.get(prepared.approval_id)
    assert after is not None and (after.state, after.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    # The durable decision route's child hook reaches the registry directly.
    continued = await parked.registry.continue_approval(
      approval_id=prepared.approval_id, tenant_storage_id="42",
    )
    assert continued is not None and continued.status == "not_restorable"
    assert prepared.launches == []
    assert prepared.source.resumed_as == []
    assert canonical_control_run_state(prepared.source.state) == "cancelled"
    await _assert_call_not_executed(prepared)

  asyncio.run(scenario())


def test_cancel_of_live_run_stops_first_and_closes_ask_without_delivery(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A stopped run's pending ask closes in the store without live delivery."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  source = prepared.source
  source.state = "running"
  source.approval_continuation = None
  sent: list[dict[str, Any]] = []

  async def send_approval_decision(control_run_id: str, **kwargs: Any) -> dict[str, Any]:
    sent.append({"control_run_id": control_run_id, **kwargs})
    with kwargs["publication_transaction"]():
      pass
    return {"delivered": True}

  monkeypatch.setattr(parked.registry, "send_approval_decision", send_approval_decision)

  async def scenario() -> None:
    async def reaped() -> None:
      return None

    source.reaper_task = asyncio.create_task(reaped())
    await source.reaper_task
    payload: dict[str, Any] = {}
    assert await _delete_run(parked, prepared.store, payload=payload) is None
    assert payload["pending_approvals_close"] == {"status": "closed", "reason": None}
    assert sent == []
    decided = await prepared.store.get(prepared.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    delivery = await prepared.store.get_autonomous_approval_delivery(
      prepared.approval_id, tool_call_id="call-original", nonce=prepared.nonce,
    )
    assert delivery is None
    assert source.cancellation_requested is True
    assert prepared.launches == []

  asyncio.run(scenario())


class _LiveProcess:
  """An owned process still running, whatever it is sent."""

  pid = 7_017
  returncode = None


def _own_live_process(
  monkeypatch: pytest.MonkeyPatch,
  record: Any,
  observe: Callable[[int], None],
) -> None:
  """The record owns a live process group; ``observe`` sees each signal sent to it."""
  from agent_gateway import autonomous_runner

  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(
    autonomous_runner,
    "_signal_process_group",
    lambda _group, signal_number: observe(signal_number),
  )
  record.proc = _LiveProcess()
  record.process_group_pid = _LiveProcess.pid
  record.process_group_id = _LiveProcess.pid


def test_cancel_requests_the_childs_shutdown_before_closing_the_ask(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The run owner's shutdown request precedes terminalizing the ask."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  source = prepared.source
  source.state = "running"
  source.approval_continuation = None
  order: list[str] = []

  async def send_approval_decision(control_run_id: str, **kwargs: Any) -> dict[str, Any]:
    _ = control_run_id
    with kwargs["publication_transaction"]():
      pass
    return {"delivered": True}

  original_cancel = prepared.store.cancel_undecided

  async def cancel_ask(*args: Any, **kwargs: Any) -> Any:
    result = await original_cancel(*args, **kwargs)
    order.append("ask_terminalized")
    return result

  monkeypatch.setattr(parked.registry, "send_approval_decision", send_approval_decision)
  monkeypatch.setattr(prepared.store, "cancel_undecided", cancel_ask)
  _own_live_process(
    monkeypatch, source, lambda signal_number: order.append(signal.Signals(signal_number).name),
  )

  async def scenario() -> None:
    async def reaped() -> None:
      return None

    source.reaper_task = asyncio.create_task(reaped())
    await source.reaper_task
    assert await _delete_run(parked, prepared.store) is None
    assert order.index("SIGTERM") < order.index("ask_terminalized")
    decided = await prepared.store.get(prepared.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert source.cancellation_requested is True

  asyncio.run(scenario())


def test_cancel_of_a_parked_run_whose_process_is_still_ending_sends_it_no_signal(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A parked child's turn is over; its window waits for the parked terminal unsignalled."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  source = prepared.source
  source.state = "running"
  assert source.approval_continuation is not None
  signals: list[int] = []
  _own_live_process(monkeypatch, source, signals.append)

  async def scenario() -> None:
    async def reaped() -> None:
      return None

    source.reaper_task = asyncio.create_task(reaped())
    await source.reaper_task
    assert await _delete_run(parked, prepared.store) is None
    assert signals == []
    decided = await prepared.store.get(prepared.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert source.cancellation_requested is True
    assert prepared.launches == []

  asyncio.run(scenario())


def test_crash_between_cancel_and_deny_refuses_a_late_approve(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """(e1) Killed run, pending request: the approve reads the cancel's denial, launches nothing."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)

  async def scenario() -> None:
    await _crash_after_cancel_before_deny(parked, prepared)
    approved = await _durable_decision(
      parked.registry, prepared.store, prepared.approval_id, approved=True,
    )
    # The cancel's unwritten denial is written first, so the approve is a conflict
    # with that denial, as after a finished cancel (c): no vote, no continuation.
    assert approved["outcome"] == "conflict"
    assert "continuation" not in approved
    assert prepared.launches == []
    assert prepared.source.state == "awaiting_approval"
    await _assert_call_not_executed(prepared)

  asyncio.run(scenario())


def test_crash_between_cancel_and_deny_does_not_store_a_late_approve_as_approved(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Killed run, pending request: the call never executes, so no record may read as an approved action."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)

  async def scenario() -> None:
    await _crash_after_cancel_before_deny(parked, prepared)
    await _durable_decision(
      parked.registry, prepared.store, prepared.approval_id, approved=True,
    )
    after = await prepared.store.get(prepared.approval_id)
    assert after is not None
    assert (after.state, after.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert after.decision == "denied"
    await _assert_call_not_executed(prepared)

  asyncio.run(scenario())


def test_crash_between_cancel_and_deny_late_deny_reads_the_cancel_not_a_relaunch(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A deny in the crash window matches the cancel's denial: the run stays killed."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)

  async def scenario() -> None:
    await _crash_after_cancel_before_deny(parked, prepared)
    deny = await _durable_decision(
      parked.registry, prepared.store, prepared.approval_id, approved=False,
    )
    assert deny["outcome"] == "already_decided"
    assert deny["continuation"]["status"] == "not_restorable"
    after = await prepared.store.get(prepared.approval_id)
    assert after is not None
    assert (after.state, after.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert prepared.launches == []
    assert prepared.source.state == "awaiting_approval"
    await _assert_call_not_executed(prepared)

  asyncio.run(scenario())


def test_crash_between_cancel_and_deny_survives_restart_and_redelete(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """(e2) A restart keeps the run killed; re-sending DELETE denies the request."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)

  async def scenario() -> None:
    await _crash_after_cancel_before_deny(parked, prepared)
    restarted = AutonomousRegistry(
      api_dir=Path(__file__).resolve().parents[3] / "api",
      log_dir=parked.root, approval_store=prepared.store,
    )

    async def no_launch(**_kwargs: Any) -> dict[str, str]:
      raise AssertionError("a restarted gateway launched a successor")

    monkeypatch.setattr(restarted, "start", no_launch)
    rehydrated = restarted._tasks[prepared.source.task_id]
    assert rehydrated.state == "killed"
    assert canonical_control_run_state(rehydrated.state) == "cancelled"
    assert rehydrated.approval_continuation is not None
    assert await _delete_run(parked, prepared.store, registry=restarted) is None
    decided = await prepared.store.get(prepared.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert rehydrated.state == "killed"
    # Replays after the re-sent DELETE: a matching deny reaches the continuation
    # and is refused there; a conflicting approve stops before it.
    deny = await _durable_decision(
      restarted, prepared.store, prepared.approval_id, approved=False,
    )
    assert deny["outcome"] == "already_decided"
    assert deny["continuation"]["status"] == "not_restorable"
    approve = await _durable_decision(
      restarted, prepared.store, prepared.approval_id, approved=True,
    )
    assert approve["outcome"] == "conflict"
    assert "continuation" not in approve
    assert prepared.launches == []
    assert rehydrated.state == "killed"
    await _assert_call_not_executed(prepared)

  asyncio.run(scenario())


def test_cancel_of_a_dead_run_with_a_pending_ask_denies_it_without_an_error(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A failed run (its process died in a live wait, no durable continuation) still holding a
  pending ask: DELETE denies the ask ``run_cancelled`` and answers without an error."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  source = prepared.source
  source.state = "failed"
  source.approval_continuation = None

  async def scenario() -> None:
    error = await _delete_run(parked, prepared.store, expected_state="failed")
    assert error is None, (
      f"the cancel of a dead run answered an error: {error!r}, caused by {error.__cause__!r}"
    )
    decided = await prepared.store.get(prepared.approval_id)
    assert decided is not None
    assert (decided.state, decided.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    assert prepared.launches == []

  asyncio.run(scenario())


@pytest.mark.parametrize("remote", [False, True])
def test_startup_reconciliation_denies_pending_ask_of_killed_manifest_on_boot(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
  remote: bool,
) -> None:
  """If a manifest on disk is killed while its parked ask is still pending_user,
  AutonomousRegistry startup reconciliation transitions the ask to denied/run_cancelled
  before any vote route serves."""

  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  source = prepared.source
  source.cancellation_requested = True
  source.state = "killed"
  source.error = "Process terminated by user"
  parked.registry._write_task_manifest(source)

  async def scenario() -> None:
    before = await prepared.store.get(prepared.approval_id)
    assert before is not None and before.state == "pending_user"
    calls: list[str] = []

    class ReconciliationTransport:
      def post(self, operation: ApprovalRemoteOperation, body: bytes) -> tuple[int, bytes]:
        decoded, payload = parse_remote_request(body, url_operation=operation)
        assert decoded == "request.reconcile_cancelled_parked"
        calls.append(decoded)
        result = prepared.store.reconcile_cancelled_parked_approval_sync(**payload)
        return 200, encode_operation_result(operation, result)

    client = BoundApprovalRemoteClient(sync_transport=ReconciliationTransport())
    startup_store = (
      RemoteApprovalRequestStore(client, audit_emitter=RuntimeExecutionAuditEmitter(client))
      if remote else prepared.store
    )
    restarted = AutonomousRegistry(
      api_dir=Path(__file__).resolve().parents[3] / "api",
      log_dir=parked.root, approval_store=startup_store,
    )

    async def no_launch(**_kwargs: Any) -> dict[str, str]:
      raise AssertionError("startup-reconciled gateway launched a successor")

    monkeypatch.setattr(restarted, "start", no_launch)
    assert calls == (["request.reconcile_cancelled_parked"] if remote else [])
    after = await prepared.store.get(prepared.approval_id)
    assert after is not None
    assert (after.state, after.decision_reason) == ("denied", RUN_CANCELLED_REASON)
    approve = await _durable_decision(
      restarted, prepared.store, prepared.approval_id, approved=True,
    )
    assert approve["outcome"] == "conflict"
    assert "continuation" not in approve
    assert prepared.launches == []

  asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["identity", "exception", "still_pending"])
def test_cancel_stops_the_run_first_and_reports_not_yet_closed_when_pending_ask_cannot_terminalize(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
  failure: str,
) -> None:
  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  cancellations: list[str] = []

  async def cancel(task_id: str, **_kwargs: Any) -> None:
    cancellations.append(task_id)
    prepared.source.state = "killed"

  async def refuse(approval_id: str, **kwargs: Any) -> Any:
    from agent_gateway.approval_store import CancellationOutcome

    if failure == "exception":
      raise RuntimeError("terminalization failed")
    current = await prepared.store.get(approval_id)
    return CancellationOutcome(
      cancellation_id=str(kwargs.get("cancellation_id") or f"cancel:{approval_id}"),
      approval_id=approval_id,
      operation="cancel_undecided",
      outcome="refused" if failure == "identity" else "lost",
      found_state="pending_user",
      ended_ask=False,
      request=current,
    )

  monkeypatch.setattr(parked.registry, "cancel", cancel)
  monkeypatch.setattr(prepared.store, "cancel_undecided", refuse)

  async def scenario() -> None:
    payload: dict[str, Any] = {}
    assert await _delete_run(parked, prepared.store, payload=payload) is None
    assert cancellations == [prepared.source.task_id]
    assert prepared.source.state == "killed"
    assert payload["state"] == "cancelled"
    assert payload["pending_approvals_close"]["status"] == "not_yet_closed"
    assert payload["pending_approvals_close"]["reason"]
    pending = await prepared.store.get(prepared.approval_id)
    assert pending is not None and pending.state == "pending_user"

  asyncio.run(scenario())


@pytest.mark.parametrize("failure", [ApprovalRemoteReservationActive, KeyError])
def test_startup_reconciliation_tolerates_reserved_or_missing_approval(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
  failure: type[Exception],
) -> None:
  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)

  def refuse(*_args: Any, **_kwargs: Any) -> Any:
    raise failure()

  monkeypatch.setattr(prepared.store, "reconcile_cancelled_parked_approval_sync", refuse)
  restarted = AutonomousRegistry(
    api_dir=Path(__file__).resolve().parents[3] / "api",
    log_dir=parked.root, approval_store=prepared.store,
  )
  assert restarted._tasks[prepared.source.task_id].state == "awaiting_approval"
  pending = asyncio.run(prepared.store.get(prepared.approval_id))
  assert pending is not None and pending.state == "pending_user"


def test_startup_reconciliation_ignores_non_mapping_continuation() -> None:
  registry: Any = object.__new__(AutonomousRegistry)

  def unexpected(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("malformed continuation reached the approval store")

  registry._approval_store = SimpleNamespace(
    reconcile_cancelled_parked_approval_sync=unexpected,
  )
  registry._tasks = {"bg_bad": SimpleNamespace(approval_continuation=["not", "a", "mapping"])}
  registry._reconcile_cancelled_parked_approvals()


def test_cancel_with_held_terminal_cancels_parked_record_after_reaper(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Held-terminal cancel preserves child facts during reap, then cancels a parked ask."""
  del owner_session_host_policy
  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  record = prepared.source
  record.state = "running"
  record.event_channel_ack_started = True
  record.cancellation_requested = False
  record.exit_code = 0
  record.completed_at = 1.0

  async def scenario() -> None:
    async def reaped() -> None:
      assert record.cancellation_requested is False
      record.state = "awaiting_approval"

    record.reaper_task = asyncio.create_task(reaped())
    response = await parked.registry.cancel(record.task_id)
    assert response["state"] == "killed"
    assert record.state == "killed"
    assert record.cancellation_requested is True
    assert record.completed_at is not None
    assert prepared.launches == []

  asyncio.run(scenario())

@pytest.mark.parametrize("shutdown_requested", [False, True])
def test_parked_terminal_settlement_names_the_cancellation_owner(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
  shutdown_requested: bool,
) -> None:
  del owner_session_host_policy
  parked = parked_detached_approval
  prepared = _prepare(parked, monkeypatch)
  record = prepared.source
  record.state = "completed"
  record.exit_code = 0
  record.error = None
  record.cancellation_requested = True
  record.shutdown_requested = shutdown_requested
  record.event_channel_projected_events = [{
    "type": "stream_complete", "terminal_disposition": "awaiting_approval",
  }]
  assert parked.registry._apply_terminal_event_state(record) is True
  assert record.state == "killed"
  assert record.error == (
    "Process terminated during gateway shutdown" if shutdown_requested
    else "Process terminated by user"
  )
