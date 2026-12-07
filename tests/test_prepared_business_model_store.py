from __future__ import annotations
from agent_gateway.registry_scope import RegistryScope

import asyncio
import hashlib
import json
import logging
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from agent_gateway.approval_policy import ApprovalRequest, ApprovalVote, RunContext, build_approval_request
from agent_gateway import approval_store as approval_store_module
from agent_gateway.approval_store import (
  ApprovalMaintenanceResult,
  PreparedReconciliationCursor,
  PreparedReconciliationConflict,
  PreparedReconciliationResult,
  SQLiteApprovalStore,
)
from agent_gateway.prepared_business_model_store import (
  PreparedBusinessModelChange,
  PreparedBusinessModelError,
  PreparedBusinessModelLifecycle,
)


def _canonical(value: object) -> bytes:
  return json.dumps(
    value,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=True,
    allow_nan=False,
  ).encode()


def _record(
  *,
  locator: str = "request-1",
  intent_digest: str = "1" * 64,
  expires_at: str | None = None,
  approval_id: str = "approval-1",
  approval_chain_id: str = "chain-1",
) -> PreparedBusinessModelChange:
  payload = _canonical({"change_set_id": "2" * 64, "profile": "accept-only"})
  return PreparedBusinessModelChange(
    schema_version="prepared-business-model-change.v1",
    caller_kind="research_http",
    user_scope="tenant-1:user-7",
    idempotency_locator=locator,
    intent_digest=intent_digest,
    prepared_payload=payload,
    change_set_id="2" * 64,
    change_hash="3" * 64,
    base_vector_hash="4" * 64,
    prepared_payload_digest=hashlib.sha256(payload).hexdigest(),
    lifecycle=PreparedBusinessModelLifecycle.PENDING,
    created_at=datetime.now(UTC).isoformat(),
    expires_at=expires_at,
    approval_id=approval_id,
    approval_chain_id=approval_chain_id,
  )


def _request_and_record(
  *,
  locator: str,
  approval_expires_at: datetime | None = None,
) -> tuple[ApprovalRequest, PreparedBusinessModelChange]:
  request = build_approval_request(
    tool_call_id=f"business-model-http:user-7:{locator}",
    tool_name="accept_business_model_revision",
    tool_class="state_write",
    tool_args_redacted={"request_id": locator},
    args_hash="1" * 64,
    run_context=RunContext(
      user_id="tenant-1:user-7",
      request_id=locator,
      profile="research_http",
      channel="web",
      registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    ),
    state="pending_user",
  )
  request = replace(request, expires_at=approval_expires_at)
  return request, _record(
    locator=locator,
    approval_id=request.approval_id,
    approval_chain_id=request.approval_chain_id,
  )


@pytest.mark.asyncio
async def test_insert_or_verify_replaces_precommit_with_new_approval_and_rejects_same_approval_conflict(
  tmp_path,
) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  record = _record()

  first, created = await store.insert_or_verify_prepared_business_model_change(record)
  replay, replay_created = await store.insert_or_verify_prepared_business_model_change(record)

  assert created is True
  assert replay_created is False
  assert replay == first
  with pytest.raises(PreparedBusinessModelError, match="contradictory intent"):
    await store.insert_or_verify_prepared_business_model_change(
      _record(intent_digest="9" * 64)
    )
  with pytest.raises(PreparedBusinessModelError, match="contradictory intent"):
    await store.insert_or_verify_prepared_business_model_change(
      _record(approval_id="approval-other", approval_chain_id="chain-other")
    )
  replaced, replaced_created = await store.insert_or_verify_prepared_business_model_change(
    _record(
      intent_digest="9" * 64,
      approval_id="approval-other",
      approval_chain_id="chain-other",
    )
  )
  assert replaced_created is True
  assert replaced.intent_digest == "9" * 64
  assert replaced.approval_id == "approval-other"

@pytest.mark.asyncio
async def test_approval_and_prepared_change_are_created_atomically(
  tmp_path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  request = build_approval_request(
    tool_call_id="business-model-http:user-7:request-1",
    tool_name="accept_business_model_revision",
    tool_class="state_write",
    tool_args_redacted={"request_id": "request-1"},
    args_hash="1" * 64,
    run_context=RunContext(
      user_id="tenant-1:user-7",
      request_id="request-1",
      profile="research_http",
      channel="web",
      registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    ),
    state="pending_user",
  )
  record = _record(
    approval_id=request.approval_id,
    approval_chain_id=request.approval_chain_id,
  )
  store = SQLiteApprovalStore(tmp_path / "atomic.sqlite3")

  approval, stored, created = (
    await store.create_or_get_with_prepared_business_model_change(request, record)
  )
  replay_approval, replay_record, replay_created = (
    await store.create_or_get_with_prepared_business_model_change(request, record)
  )

  assert created is True
  assert replay_created is False
  assert replay_approval == approval
  assert replay_record == stored
  assert stored.approval_id == approval.approval_id
  assert await store.get(request.approval_id) == approval

  failing_store = SQLiteApprovalStore(tmp_path / "rollback.sqlite3")
  from agent_gateway import approval_store as approval_store_module

  def fail_prepared_insert(*_args, **_kwargs):
    raise RuntimeError("injected prepared insert failure")

  monkeypatch.setattr(
    approval_store_module._prepared_bm,
    "insert_or_verify",
    fail_prepared_insert,
  )
  with pytest.raises(RuntimeError, match="injected prepared insert failure"):
    await failing_store.create_or_get_with_prepared_business_model_change(
      request,
      record,
    )
  assert await failing_store.get(request.approval_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ("tool_call_id", "second_request_id"),
  [
    # A provider id repeated by another run of the same user.
    ("business-model-http:repeated", "request-2"),
    # No id at all, within the same run: an empty id names no call.
    ("", "request-1"),
  ],
)
async def test_an_ask_is_never_handed_another_runs_row_or_one_found_by_an_empty_call_id(
  tmp_path,
  tool_call_id: str,
  second_request_id: str,
) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  first_request, first_record = _request_and_record(locator="request-1")
  second_request, second_record = _request_and_record(locator="request-2")
  first_request = replace(first_request, tool_call_id=tool_call_id)
  second_request = replace(
    second_request, tool_call_id=tool_call_id, request_id=second_request_id,
  )

  first, _first_record, first_created = (
    await store.create_or_get_with_prepared_business_model_change(first_request, first_record)
  )
  second, _second_record, second_created = (
    await store.create_or_get_with_prepared_business_model_change(second_request, second_record)
  )

  assert (first.approval_id, first_created) == (first_request.approval_id, True)
  assert (second.approval_id, second_created) == (second_request.approval_id, True)
  assert second.request_id == second_request_id


@pytest.mark.asyncio
async def test_prepared_lifecycle_authorize_consume_and_precommit_supersede(tmp_path) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  await store.insert_or_verify_prepared_business_model_change(_record())
  authorized = await store.transition_prepared_business_model_change(
    caller_kind="research_http",
    user_scope="tenant-1:user-7",
    idempotency_locator="request-1",
    expected=PreparedBusinessModelLifecycle.PENDING,
    target=PreparedBusinessModelLifecycle.AUTHORIZED,
    approval_id="approval-1",
    approval_chain_id="chain-1",
  )
  assert authorized.lifecycle is PreparedBusinessModelLifecycle.AUTHORIZED

  receipt = _canonical({"status": "COMMITTED", "change_set_id": "2" * 64})
  consumed_at = datetime.now(UTC).isoformat()
  consumed = await store.transition_prepared_business_model_change(
    caller_kind="research_http",
    user_scope="tenant-1:user-7",
    idempotency_locator="request-1",
    expected=PreparedBusinessModelLifecycle.AUTHORIZED,
    target=PreparedBusinessModelLifecycle.CONSUMED,
    execution_receipt=receipt,
    checkpoint_id="5" * 64,
    consumed_at=consumed_at,
  )
  assert consumed.lifecycle is PreparedBusinessModelLifecycle.CONSUMED
  assert consumed.checkpoint_id == "5" * 64
  assert consumed.execution_receipt_digest == hashlib.sha256(receipt).hexdigest()
  replay = await store.transition_prepared_business_model_change(
    caller_kind="research_http",
    user_scope="tenant-1:user-7",
    idempotency_locator="request-1",
    expected=PreparedBusinessModelLifecycle.AUTHORIZED,
    target=PreparedBusinessModelLifecycle.CONSUMED,
    approval_id="approval-1",
    approval_chain_id="chain-1",
    execution_receipt=receipt,
    checkpoint_id="5" * 64,
    consumed_at=consumed_at,
  )
  assert replay == consumed
  with pytest.raises(PreparedBusinessModelError, match="evidence conflicts"):
    await store.transition_prepared_business_model_change(
      caller_kind="research_http",
      user_scope="tenant-1:user-7",
      idempotency_locator="request-1",
      expected=PreparedBusinessModelLifecycle.AUTHORIZED,
      target=PreparedBusinessModelLifecycle.CONSUMED,
      approval_id="approval-1",
      approval_chain_id="chain-1",
      execution_receipt=_canonical({"status": "contradictory"}),
      checkpoint_id="5" * 64,
      consumed_at=consumed_at,
    )

  await store.insert_or_verify_prepared_business_model_change(
    _record(
      locator="request-2",
      approval_id="approval-2",
      approval_chain_id="chain-2",
    )
  )
  await store.transition_prepared_business_model_change(
    caller_kind="research_http",
    user_scope="tenant-1:user-7",
    idempotency_locator="request-2",
    expected=PreparedBusinessModelLifecycle.PENDING,
    target=PreparedBusinessModelLifecycle.AUTHORIZED,
    approval_id="approval-2",
    approval_chain_id="chain-2",
  )
  superseded = await store.transition_prepared_business_model_change(
    caller_kind="research_http",
    user_scope="tenant-1:user-7",
    idempotency_locator="request-2",
    expected=PreparedBusinessModelLifecycle.AUTHORIZED,
    target=PreparedBusinessModelLifecycle.SUPERSEDED_PRECOMMIT,
    execution_receipt=_canonical({"status": "FAILED_PRECOMMIT"}),
    restoration_digest="6" * 64,
  )
  assert superseded.lifecycle is PreparedBusinessModelLifecycle.SUPERSEDED_PRECOMMIT
  assert superseded.restoration_digest == "6" * 64


@pytest.mark.asyncio
async def test_prepared_lifecycle_rejects_arbitrary_edges_and_invalid_terminal_rows(
  tmp_path,
) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  await store.insert_or_verify_prepared_business_model_change(_record())
  with pytest.raises(PreparedBusinessModelError, match="invalid prepared lifecycle"):
    await store.transition_prepared_business_model_change(
      caller_kind="research_http",
      user_scope="tenant-1:user-7",
      idempotency_locator="request-1",
      expected=PreparedBusinessModelLifecycle.PENDING,
      target=PreparedBusinessModelLifecycle.CONSUMED,
      approval_id="approval-1",
      approval_chain_id="chain-1",
      execution_receipt=_canonical({"status": "COMMITTED"}),
      checkpoint_id="5" * 64,
      consumed_at=datetime.now(UTC).isoformat(),
    )
  with pytest.raises(PreparedBusinessModelError, match="CONSUMED requires"):
    replace(_record(), lifecycle=PreparedBusinessModelLifecycle.CONSUMED)
  with pytest.raises(PreparedBusinessModelError, match="must start PENDING"):
    await store.insert_or_verify_prepared_business_model_change(
      replace(
        _record(locator="terminal-insert"),
        lifecycle=PreparedBusinessModelLifecycle.AUTHORIZED,
        approval_id="approval-2",
        approval_chain_id="chain-2",
      )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
  "approval_expiry",
  [None, datetime(2000, 1, 1, tzinfo=UTC)],
)
async def test_late_vote_authorizes_and_consumes_original_prepared_bytes(
  tmp_path,
  approval_expiry: datetime | None,
) -> None:
  path = tmp_path / "late-vote.sqlite3"
  store = SQLiteApprovalStore(path)
  request, record = _request_and_record(
    locator="late-vote",
    approval_expires_at=approval_expiry,
  )
  _, record, _ = await store.create_or_get_with_prepared_business_model_change(
    request,
    record,
  )

  await store.maintain_pending()
  pending = await store.get(request.approval_id)
  assert pending is not None and pending.state == "pending_user"
  pending_record = await store.reconcile_prepared_business_model_change(
    caller_kind=record.caller_kind,
    user_scope=record.user_scope,
    idempotency_locator=record.idempotency_locator,
  )
  assert pending_record.record == record
  assert pending_record.transitioned is False

  reopened = SQLiteApprovalStore(path)
  approved = await reopened.record_vote(
    request.approval_id,
    ApprovalVote(
      vote_id="late-owner-vote",
      approval_id=request.approval_id,
      decider_id="tenant-1:user-7",
      decider_role="owner",
      decision="approved",
      decision_reason=None,
      decided_at=datetime.now(UTC),
    ),
  )
  assert approved.state == approved.decision == "approved"
  authorized = await reopened.reconcile_prepared_business_model_change(
    caller_kind=record.caller_kind,
    user_scope=record.user_scope,
    idempotency_locator=record.idempotency_locator,
  )
  assert authorized.record is not None
  assert authorized.record.lifecycle is PreparedBusinessModelLifecycle.AUTHORIZED
  consumed = await reopened.transition_prepared_business_model_change(
    caller_kind=record.caller_kind,
    user_scope=record.user_scope,
    idempotency_locator=record.idempotency_locator,
    expected=PreparedBusinessModelLifecycle.AUTHORIZED,
    target=PreparedBusinessModelLifecycle.CONSUMED,
    approval_id=record.approval_id,
    approval_chain_id=record.approval_chain_id,
    execution_receipt=_canonical({"status": "COMMITTED"}),
    checkpoint_id="5" * 64,
    consumed_at=datetime.now(UTC).isoformat(),
  )
  assert consumed.prepared_payload == record.prepared_payload
  assert consumed.prepared_payload_digest == record.prepared_payload_digest


@pytest.mark.asyncio
async def test_prepared_reconciliation_cursor_pages_and_wraps_unresolved_rows(
  tmp_path,
) -> None:
  store = SQLiteApprovalStore(tmp_path / "cursor.sqlite3")
  requests: list[ApprovalRequest] = []
  for locator in ("a-approved", "b-approved", "z-pending"):
    request, record = _request_and_record(locator=locator)
    await store.create_or_get_with_prepared_business_model_change(request, record)
    requests.append(request)
  for request in requests[:2]:
    await store.transition_state(
      request.approval_id,
      "approved",
      expected_state_version=request.state_version,
    )

  first = await store.maintain_pending(prepared_page_size=2)
  assert first.prepared.scanned == 2
  assert first.prepared.authorized == 2
  assert first.prepared.cursor is not None
  assert first.prepared.wrapped is False

  second = await store.maintain_pending(
    prepared_cursor=first.prepared.cursor,
    prepared_page_size=2,
  )
  assert second.prepared.scanned == 1
  assert second.prepared.authorized == 0
  assert second.prepared.cursor is not None
  assert second.prepared.cursor.idempotency_locator == "z-pending"

  wrapped = await store.maintain_pending(
    prepared_cursor=second.prepared.cursor,
    prepared_page_size=2,
  )
  assert wrapped.prepared.wrapped is True
  assert wrapped.prepared.scanned == 1
  assert wrapped.prepared.cursor is not None
  assert wrapped.prepared.cursor.idempotency_locator == "z-pending"


@pytest.mark.asyncio
async def test_prepared_reconciliation_reports_typed_nonterminal_conflicts(
  tmp_path,
) -> None:
  store = SQLiteApprovalStore(tmp_path / "conflicts.sqlite3")
  missing = _record(
    locator="a-missing",
    approval_id="missing-approval",
    approval_chain_id="missing-chain",
  )
  await store.insert_or_verify_prepared_business_model_change(missing)
  lineage_request, lineage = _request_and_record(locator="b-lineage")
  await store.create_or_get_with_prepared_business_model_change(
    lineage_request,
    lineage,
  )
  unknown_request, unknown = _request_and_record(locator="c-unknown")
  await store.create_or_get_with_prepared_business_model_change(
    unknown_request,
    unknown,
  )
  with store._connection() as conn:
    conn.execute(
      "UPDATE approval_requests SET approval_chain_id = ? WHERE approval_id = ?",
      ("conflicting-chain", lineage_request.approval_id),
    )
    conn.execute(
      "UPDATE approval_requests SET state = ? WHERE approval_id = ?",
      ("future_state", unknown_request.approval_id),
    )

  result = await store.maintain_pending(prepared_page_size=10)

  assert result.prepared.scanned == 3
  assert result.prepared.missing_approval == 1
  assert result.prepared.lineage_conflict == 1
  assert result.prepared.unknown_approval_state == 1
  assert result.prepared.conflict_count == 3
  targeted = await store.reconcile_prepared_business_model_change(
    caller_kind=missing.caller_kind,
    user_scope=missing.user_scope,
    idempotency_locator=missing.idempotency_locator,
  )
  assert targeted.conflict is PreparedReconciliationConflict.MISSING_APPROVAL


@pytest.mark.asyncio
async def test_two_store_reconcilers_authorize_once_without_duplicate_transition(
  tmp_path,
) -> None:
  path = tmp_path / "two-store.sqlite3"
  first_store = SQLiteApprovalStore(path)
  second_store = SQLiteApprovalStore(path)
  request, record = _request_and_record(locator="two-store")
  await first_store.create_or_get_with_prepared_business_model_change(request, record)
  await first_store.transition_state(
    request.approval_id,
    "approved",
    expected_state_version=request.state_version,
  )

  async def reconcile(store: SQLiteApprovalStore):
    return await store.reconcile_prepared_business_model_change(
      caller_kind=record.caller_kind,
      user_scope=record.user_scope,
      idempotency_locator=record.idempotency_locator,
    )

  first, second = await asyncio.gather(
    reconcile(first_store),
    reconcile(second_store),
  )

  assert first.record is not None and second.record is not None
  assert first.record.lifecycle is PreparedBusinessModelLifecycle.AUTHORIZED
  assert second.record.lifecycle is PreparedBusinessModelLifecycle.AUTHORIZED
  assert int(first.transitioned) + int(second.transitioned) == 1


@pytest.mark.asyncio
async def test_maintenance_loop_logs_bounded_summary_and_typed_conflicts(
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  tmp_path,
) -> None:
  class StopLoop(RuntimeError):
    pass

  sleep_calls = 0

  async def stop_after_one_iteration(_seconds: float) -> None:
    nonlocal sleep_calls
    sleep_calls += 1
    if sleep_calls > 1:
      raise StopLoop

  cursor = PreparedReconciliationCursor(
    caller_kind="research_http",
    user_scope="sensitive-user-scope",
    idempotency_locator="sensitive-request-locator",
  )

  class Store(SQLiteApprovalStore):
    async def maintain_pending(self, **_kwargs) -> ApprovalMaintenanceResult:
      return ApprovalMaintenanceResult(
        prepared=PreparedReconciliationResult(
          scanned=4,
          authorized=1,
          expired=1,
          missing_approval=1,
          cursor=cursor,
          wrapped=True,
        ),
      )

  monkeypatch.setattr(
    approval_store_module.asyncio,
    "sleep",
    stop_after_one_iteration,
  )
  with caplog.at_level(logging.INFO, logger="agent_gateway.approval_store"):
    with pytest.raises(StopLoop):
      await approval_store_module.maintain_pending_loop(
        Store(tmp_path / "loop.sqlite3"),
        interval_seconds=0,
      )

  summary = next(
    record for record in caplog.records
    if record.message == "approval maintenance completed"
  )
  warning = next(
    record for record in caplog.records
    if record.message == "prepared BusinessModel reconciliation conflicts"
  )
  assert summary.__dict__["prepared_scanned"] == 4
  assert summary.__dict__["prepared_cursor"] == cursor.log_token
  assert summary.__dict__["prepared_cursor_wrapped"] is True
  assert warning.__dict__["prepared_missing_approval"] == 1
  assert "sensitive-user-scope" not in summary.message
  assert "sensitive-request-locator" not in warning.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ("mode", "grant_reference", "cache_reference"),
  [
    ("HUMAN", None, None),
    ("AUTO_ALLOW", None, None),
    ("CACHE_HIT", None, "session-cache:tool:scope"),
    ("PERSISTENT_GRANT", "grant-1", None),
    ("OWNER_CONTROL_PLANE", None, None),
  ],
)
async def test_approval_store_persists_typed_authorization_mode(
  tmp_path,
  mode,
  grant_reference,
  cache_reference,
) -> None:
  store = SQLiteApprovalStore(tmp_path / f"{mode}.sqlite3")
  request = build_approval_request(
    tool_call_id=f"call-{mode}",
    tool_name="fms_persist_business_model",
    tool_class="state_write",
    tool_args_redacted={"ticker": "PCTY"},
    args_hash="args-hash",
    run_context=RunContext(user_id="alice", request_id="request-1", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )
  request = replace(
    request,
    authorization_mode=mode,
    grant_reference=grant_reference,
    cache_reference=cache_reference,
  )
  await store.create(request)
  loaded = await store.get(request.approval_id)
  assert loaded is not None
  assert loaded.authorization_mode == mode
  assert loaded.grant_reference == grant_reference
  assert loaded.cache_reference == cache_reference
