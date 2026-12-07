from __future__ import annotations

import asyncio
from decimal import Decimal
from dataclasses import replace
import importlib
from uuid import uuid4

import pytest
from model_authority.bind import CapabilityBind

from hank_contracts.commercial_claims import VerifiedCommercialClaim
from hank_contracts.commercial_work import (
  CommercialWorkStartContext,
  VerifiedWorkAuthorization,
  WorkStartSpendLedger,
)
from agent_gateway.commercial_contract import canonical_usage_payload_sha256
from agent_gateway.commercial_contract import packaged_usage_v3_contract_directory
from hank_contracts.usage import (
  CommercialUsageLineage,
  CommercialUsageOutboxError,
  CommercialUsageCircuitOpen,
)
from agent_gateway.commercial_usage import (
  CommercialUsageObservation,
  CommercialUsageProducer,
)
from hank_model_transport.multi_user.billing import SessionUsageSummary, UsageEvent
from agent_gateway.usage_reconciliation import CommercialUsageReconciliationTracker
from agent_gateway.runner_usage import call_usage_event_hook
from hank_model_transport.providers import CostEstimate, ModelInfo, ModelProvider, StreamEvent
from agent_gateway.usage_resilience import (
  CommercialUsageDurability,
)
from agent_gateway.work_authorization_consumption import (
  WorkAuthorizationConsumptionRecord,
)
from gateway_test_support.capability_execution_test_support import stub_bound_capability_execution
from gateway_test_support.transport_runtime import TEST_SEND_PROMPT_RUNTIME


send_prompt_module = importlib.import_module("hank_model_transport.send_prompt")


NOW = 1_780_000_000


def _claim() -> VerifiedCommercialClaim:
  return VerifiedCommercialClaim(
    schema_version=1,
    key_id="commercial-signing-v1",
    subject="user:123",
    environment="prod",
    surface="hp1",
    commercial_account_id=uuid4(),
    agreement_id=uuid4(),
    agreement_terms_revision=2,
    offer_code="hp1_pro",
    effective_scopes=("read",),
    entitlement_revision=42,
    payer_policy_version="hp1_customer_host@v1",
    budget_policy_version="hp1_pro_budget@v1",
    shadow_rate_version="commercial_rates@2026-09-01",
    manifest_version="mcp_exposure@2026-09-01",
    authorized_work_start_deadline=NOW + 300,
    usage_accept_until=NOW + 3600,
    issued_at=NOW,
    expires_at=NOW + 300,
    context_id=uuid4(),
  )


def _lineage(**changes) -> CommercialUsageLineage:
  facts = {
    "source_product": "hank-agent-gateway",
    "workflow_run_id": "wf_001",
    "reservation_id": "res_001",
    "funding_route_id": "fund_001",
    "operation": "messages.create",
    "capability_id": "portfolio.review",
  }
  facts.update(changes)
  return CommercialUsageLineage(**facts)


def _event(**changes) -> UsageEvent:
  capability_bind = CapabilityBind(
    schema_version="1.0",
    capability_id="portfolio.review",
    model_key="anthropic.claude-sonnet-test",
    provider="anthropic",
    upstream_model="claude-sonnet-test",
    adapter="anthropic.sdk.messages",
    protocol_profile="anthropic.messages",
    route="direct",
    effort="none",
    credential_principal="user",
    credential_ref="test-credential",
    run_mode="interactive",
    registry_revision="test-v1",
    policy_revision="test-v1",
    selection_source="explicit_user",
  ).to_json()
  facts = {
    "user_id": "123",
    "session_id": "sess_001",
    "request_id": "req_001",
    "parent_turn_id": "turn_001",
    "timestamp": float(NOW),
    "model": "claude-sonnet-test",
    "provider": "anthropic",
    "capability_bind": capability_bind,
    "provider_reported_model": None,
    "input_tokens": 1000,
    "output_tokens": 200,
    "reasoning_tokens_observed": 50,
    "cache_read_tokens": 300,
    "cache_creation_tokens": 100,
    "cost_usd": 0.0125,
    "rate_table_version": "anthropic-test-v1",
    "billing_mode": "metered",
    "channel": "mcp",
    "event_id": "evt_001",
  }
  facts.update(changes)
  return UsageEvent(**facts)


def _work_start(*, attempt_number: int = 1) -> CommercialWorkStartContext:
  claim = _claim()
  workflow_run_id = uuid4()
  attempt_group_id = workflow_run_id if attempt_number == 1 else uuid4()
  retry_of = None if attempt_number == 1 else uuid4()
  authorization = VerifiedWorkAuthorization(
    schema_version=1,
    key_id="work-signing-v1",
    token_sha256="sha256:" + "a" * 64,
    authorization_id=uuid4(),
    environment="prod",
    execution_context_id=claim.context_id,
    workflow_run_id=workflow_run_id,
    workflow_attempt_group_id=attempt_group_id,
    workflow_attempt_number=attempt_number,
    retry_of_workflow_run_id=retry_of,
    workflow_attempt_kind="initial" if attempt_number == 1 else "automatic_retry",
    primary_inference_observability="hank_metered",
    funding_route_id=uuid4(),
    provider="anthropic",
    billing_mode="metered",
    reservation_id=uuid4(),
    operation="messages.create",
    capability_id="portfolio.review",
    request_id="req_001",
    session_id="sess_001",
    issued_at=NOW,
    expires_at=NOW + 120,
  )
  consumption = WorkAuthorizationConsumptionRecord(
    authorization_id=authorization.authorization_id,
    schema_version=authorization.schema_version,
    token_sha256=authorization.token_sha256,
    content_sha256="sha256:" + "b" * 64,
    key_id=authorization.key_id,
    environment="prod",
    execution_context_id=authorization.execution_context_id,
    workflow_run_id=authorization.workflow_run_id,
    workflow_attempt_group_id=authorization.workflow_attempt_group_id,
    workflow_attempt_number=authorization.workflow_attempt_number,
    retry_of_workflow_run_id=authorization.retry_of_workflow_run_id,
    workflow_attempt_kind=authorization.workflow_attempt_kind,
    primary_inference_observability=authorization.primary_inference_observability,
    funding_route_id=authorization.funding_route_id,
    provider=authorization.provider,
    billing_mode=authorization.billing_mode,
    reservation_id=authorization.reservation_id,
    operation=authorization.operation,
    capability_id=authorization.capability_id,
    request_id=authorization.request_id,
    session_id=authorization.session_id,
    issued_at=authorization.issued_at,
    expires_at=authorization.expires_at,
    attached_at="2026-07-11T12:00:00Z",
  )
  return CommercialWorkStartContext(
    claim=claim,
    authorization=authorization,
    consumption=consumption,
  )


@pytest.mark.asyncio
async def test_producer_emits_complete_canonical_delta_without_reasoning_double_count() -> None:
  emitted = []

  def sink(payloads):
    emitted.extend(payloads)
    return "outbox"

  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=sink
  )
  payload = await producer.emit(_event())

  assert payload is not None
  assert emitted == [payload]
  assert payload["schema_version"] == 3
  assert payload["capability_bind"] == _event().capability_bind
  assert payload["provider"] == payload["capability_bind"]["provider"]
  assert payload["model"] == payload["capability_bind"]["upstream_model"]
  assert payload["capability_id"] == payload["capability_bind"]["capability_id"]
  assert payload["provider_reported_model"] is None
  assert all(payload[field] is None for field in (
    "workflow_attempt_group_id",
    "workflow_attempt_number",
    "retry_of_workflow_run_id",
    "workflow_attempt_kind",
    "work_authorization_id",
  ))
  assert payload["uncached_input_tokens"] == 1000
  assert payload["billable_output_tokens"] == 200
  assert payload["reasoning_tokens_observed"] == 50
  assert payload["source_payload_sha256"] == canonical_usage_payload_sha256(payload)
  assert payload["producer_estimated_cost_usd"] == "0.0125"
  assert "commercial_account_id" not in payload
  assert "payer_class" not in payload


@pytest.mark.asyncio
async def test_producer_keeps_reported_model_distinct_from_exact_bind() -> None:
  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=lambda _events: "outbox"
  )
  payload = await producer.emit(
    _event(provider_reported_model="claude-sonnet-test-20260801")
  )

  assert payload is not None
  assert payload["provider_reported_model"] == "claude-sonnet-test-20260801"
  assert payload["model"] == "claude-sonnet-test"
  assert payload["capability_bind"]["upstream_model"] == "claude-sonnet-test"


@pytest.mark.asyncio
async def test_producer_emits_schema_valid_selection_provenance() -> None:
  provenance = {
    "role": "fast",
    "role_source": None,
    "effort_source": None,
    "preset": {
      "name": "desk-default",
      "scope": "user",
      "policy_revision": "test-v1",
    },
    "fallback": {
      "primary_model_key": "anthropic.claude-sonnet-test",
      "role": "fast",
      "chain_index": 0,
      "reason": "usage_limit",
    },
  }
  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=lambda _events: "outbox"
  )
  payload = await producer.emit(_event(selection_provenance=provenance))

  assert payload is not None
  assert payload["selection_provenance"] == provenance
  denied = {**provenance, "fallback": {**provenance["fallback"], "reason": "credential_denied"}}
  denied_payload = await producer.emit(_event(selection_provenance=denied, event_id="evt_002"))
  assert denied_payload is not None
  assert denied_payload["selection_provenance"]["fallback"]["reason"] == "credential_denied"

@pytest.mark.asyncio
async def test_producer_omits_absent_selection_provenance() -> None:
  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=lambda _events: "outbox"
  )
  payload = await producer.emit(_event())

  assert payload is not None
  assert "selection_provenance" not in payload

@pytest.mark.asyncio
async def test_producer_bills_the_bind_when_lineage_capability_differs() -> None:
  emitted = []
  producer = CommercialUsageProducer(
    enabled=True,
    claim=_claim(),
    lineage=_lineage(capability_id="different.capability"),
    sink=lambda payloads: emitted.extend(payloads) or "outbox",
  )
  payload = await producer.emit(_event())

  assert payload is not None
  assert payload["capability_id"] == "portfolio.review"
  assert [item["capability_id"] for item in emitted] == ["portfolio.review"]


@pytest.mark.asyncio
async def test_verified_work_start_emits_attempt_authoritative_usage_v3() -> None:
  emitted = []

  def sink(payloads):
    emitted.extend(payloads)
    return "outbox"

  work_start = _work_start(attempt_number=2)
  producer = CommercialUsageProducer(
    enabled=True,
    claim=None,
    lineage=None,
    sink=sink,
    work_start=work_start,
  )

  payload = await producer.emit(_event())

  assert payload is not None
  authorization = work_start.authorization
  assert payload["schema_version"] == 3
  assert payload["capability_bind"] == _event().capability_bind
  assert payload["provider_reported_model"] is None
  assert payload["workflow_run_id"] == str(authorization.workflow_run_id)
  assert payload["workflow_attempt_group_id"] == str(
    authorization.workflow_attempt_group_id
  )
  assert payload["workflow_attempt_number"] == 2
  assert payload["retry_of_workflow_run_id"] == str(
    authorization.retry_of_workflow_run_id
  )
  assert payload["workflow_attempt_kind"] == "automatic_retry"
  assert payload["work_authorization_id"] == str(authorization.authorization_id)
  assert payload["source_payload_sha256"] == canonical_usage_payload_sha256(payload)
  assert emitted == [payload]


def _observation(**changes) -> CommercialUsageObservation:
  facts = {
    "source_product": "hank-agent-gateway",
    "environment": "prod",
    "operation": "messages.create",
    "authenticated_subject": "user:123",
  }
  facts.update(changes)
  return CommercialUsageObservation(**facts)


_COMMERCIAL_NULL_FIELDS = (
  "execution_context_id",
  "workflow_run_id",
  "funding_route_id",
  "reservation_id",
  "shadow_rate_version",
  "workflow_attempt_group_id",
  "workflow_attempt_number",
  "retry_of_workflow_run_id",
  "workflow_attempt_kind",
  "work_authorization_id",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("billing_mode", ("metered", "byok"))
async def test_observation_emits_shared_contract_shape_without_commercial_lineage(
  billing_mode,
) -> None:
  emitted = []

  def sink(payloads):
    emitted.extend(payloads)
    return "outbox"

  producer = CommercialUsageProducer(
    enabled=True,
    claim=None,
    lineage=None,
    sink=sink,
    observation=_observation(),
  )
  event = _event(billing_mode=billing_mode, provider_reported_model="claude-reported")
  payload = await producer.emit(event)

  assert payload is not None
  assert emitted == [payload]
  assert payload["schema_version"] == 3
  assert payload["authenticated_subject"] == "user:123"
  assert payload["source_product"] == "hank-agent-gateway"
  assert payload["environment"] == "prod"
  assert payload["operation"] == "messages.create"
  assert payload["raw_billing_mode"] == billing_mode
  for field in _COMMERCIAL_NULL_FIELDS:
    assert field in payload and payload[field] is None, field
  # Exact bind identity and a separately observed reported identity.
  assert payload["capability_bind"] == event.capability_bind
  assert payload["provider"] == "anthropic"
  assert payload["model"] == "claude-sonnet-test"
  assert payload["capability_id"] == "portfolio.review"
  assert payload["provider_reported_model"] == "claude-reported"
  assert payload["source_payload_sha256"] == canonical_usage_payload_sha256(payload)
  # The packaged contract itself accepts the shape (no private validator).
  from jsonschema import Draft202012Validator
  import json

  schema = json.loads(
    (
      packaged_usage_v3_contract_directory()
      / "commercial-usage-event-v3.schema.json"
    ).read_text()
  )
  assert not list(Draft202012Validator(schema).iter_errors(payload))


@pytest.mark.asyncio
async def test_observation_keeps_unreported_model_null_and_digest_covers_subject() -> None:
  producer_a = CommercialUsageProducer(
    enabled=True, claim=None, lineage=None, sink=lambda _: "outbox",
    observation=_observation(),
  )
  producer_b = CommercialUsageProducer(
    enabled=True, claim=None, lineage=None, sink=lambda _: "outbox",
    observation=_observation(authenticated_subject="user:124"),
  )
  first = await producer_a.emit(_event())
  second = await producer_b.emit(_event())

  assert first is not None and second is not None
  assert first["provider_reported_model"] is None
  assert first["source_payload_sha256"] != second["source_payload_sha256"]


@pytest.mark.asyncio
async def test_observation_provider_unit_deltas_keep_subject_and_nulls() -> None:
  emitted = []

  def sink(payloads):
    emitted.extend(payloads)
    return "outbox"

  producer = CommercialUsageProducer(
    enabled=True, claim=None, lineage=None, sink=sink, observation=_observation()
  )
  await producer.emit(
    _event(provider_unit_deltas={"web.search": 2}, separately_billed_tool_cost_usd=0)
  )

  assert [item["operation"] for item in emitted] == ["messages.create", "web.search"]
  for item in emitted:
    assert item["authenticated_subject"] == "user:123"
    assert item["source_payload_sha256"] == canonical_usage_payload_sha256(item)
    for field in _COMMERCIAL_NULL_FIELDS:
      assert item[field] is None, field


@pytest.mark.asyncio
async def test_observation_has_no_reservation_stop_or_spend_ledger() -> None:
  def tripped_guard(_billing_mode):
    raise CommercialUsageCircuitOpen("circuit open")

  def sink(_payloads):
    return "outbox"

  sink.assert_work_allowed = tripped_guard  # type: ignore[attr-defined]

  observation = CommercialUsageProducer(
    enabled=True, claim=None, lineage=None, sink=sink, observation=_observation()
  )
  # An unavailable durable transport never refuses observed work ...
  observation.assert_work_allowed("metered")
  observation.assert_work_allowed("byok")
  # ... while commercial work keeps its fail-closed guard.
  commercial = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=sink
  )
  with pytest.raises(CommercialUsageCircuitOpen):
    commercial.assert_work_allowed("metered")
  from agent_gateway.commercial_work_start import commercial_budget_stop_fields

  assert commercial_budget_stop_fields(observation) is None
  assert await observation.reconcile(
    SessionUsageSummary(
      user_id="123", session_id="sess_001", request_id="req_001",
      input_tokens=1000, output_tokens=200, cache_read_tokens=300,
      cache_creation_tokens=100, cost=0.0125, turns=1, channel="mcp",
      started_at=NOW - 1, ended_at=NOW,
      usage_event_count=1, usage_event_ids=("evt_001",),
      capability_bind=_event().capability_bind,
    )
  ) is None


def test_observation_context_is_exclusive_and_validated() -> None:
  sink = lambda _: "outbox"  # noqa: E731
  with pytest.raises(ValueError, match="cannot carry a commercial claim"):
    CommercialUsageProducer(
      enabled=True, claim=_claim(), lineage=_lineage(), sink=sink,
      observation=_observation(),
    )
  with pytest.raises(ValueError, match="cannot carry a commercial claim"):
    CommercialUsageProducer(
      enabled=True, claim=None, lineage=None, sink=sink,
      work_start=_work_start(), observation=_observation(),
    )
  with pytest.raises(ValueError, match="durable sink"):
    CommercialUsageProducer(
      enabled=True, claim=None, lineage=None, sink=None,
      observation=_observation(),
    )
  for subject in ("123", "user:0", "user:012", "user:", "user:-1", "user:1.5", "USER:1"):
    with pytest.raises(ValueError, match="observation usage subject"):
      _observation(authenticated_subject=subject)
  with pytest.raises(ValueError, match="operation"):
    _observation(operation="")
  # Without observation, enabled commercial usage still demands full lineage.
  with pytest.raises(ValueError, match="requires claim, lineage"):
    CommercialUsageProducer(enabled=True, claim=None, lineage=None, sink=sink)


@pytest.mark.asyncio
async def test_observation_lands_in_the_real_durable_outbox(tmp_path) -> None:
  durability = CommercialUsageDurability.create(
    outbox_path=tmp_path / "usage.sqlite3",
    spool_path=tmp_path / "usage.spool",
    circuit_state_path=tmp_path / "circuit.json",
    max_backlog=10,
    max_storage_bytes=10_000_000,
  )
  producer = durability.producer(observation=_observation())
  payload = await producer.emit(_event())

  assert payload is not None
  assert durability.outbox.health()["backlog_count"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ("estimated", "reported", "expected_estimated", "expected_reported"),
  (
    (0.004634124, "0.004634125", "0.00463412", "0.00463413"),
    (0.004634125, "0.004634124", "0.00463413", "0.00463412"),
    (0.000000001, "0.000000005", "0.00000000", "0.00000001"),
    (0.004634124, None, "0.00463412", None),
  ),
)
async def test_observation_costs_round_half_up_to_eight_places_before_durability(
  tmp_path, estimated, reported, expected_estimated, expected_reported,
) -> None:
  durability = CommercialUsageDurability.create(
    outbox_path=tmp_path / "usage.sqlite3",
    spool_path=tmp_path / "usage.spool",
    circuit_state_path=tmp_path / "circuit.json",
    max_backlog=10,
    max_storage_bytes=10_000_000,
  )
  producer = durability.producer(observation=_observation())
  payload = await producer.emit(
    _event(cost_usd=estimated, provider_reported_cost_usd=reported)
  )

  assert payload is not None
  assert payload["producer_estimated_cost_usd"] == expected_estimated
  assert payload["provider_reported_cost_usd"] == expected_reported
  assert payload["source_payload_sha256"] == canonical_usage_payload_sha256(payload)
  stored = durability.outbox.get("evt_001")
  assert stored is not None
  assert stored.payload == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("identity", ("claim", "work_start", "observation"))
async def test_every_event_kind_carries_costs_at_the_contract_quantum(identity) -> None:
  # Risk's Usage V3 contract admits at most eight decimal places on each cost.
  quantum = Decimal("0.00000001")
  context = {
    "claim": {"claim": _claim(), "lineage": _lineage()},
    "work_start": {"claim": None, "lineage": None, "work_start": _work_start()},
    "observation": {"claim": None, "lineage": None, "observation": _observation()},
  }[identity]
  producer = CommercialUsageProducer(enabled=True, sink=lambda _: "outbox", **context)
  payload = await producer.emit(_event(
    cost_usd=0.011769312,
    provider_reported_cost_usd="0.004634125",
    separately_billed_tool_cost_usd="0.002500005",
  ))

  assert payload is not None
  costs = {
    field: Decimal(payload[field])
    for field in (
      "producer_estimated_cost_usd",
      "provider_reported_cost_usd",
      "separately_billed_tool_cost_usd",
    )
  }
  assert costs == {
    "producer_estimated_cost_usd": Decimal("0.01176931"),
    "provider_reported_cost_usd": Decimal("0.00463413"),
    "separately_billed_tool_cost_usd": Decimal("0.00250001"),
  }
  for field, cost in costs.items():
    assert cost == cost.quantize(quantum), field
    assert "." not in payload[field] or len(payload[field].split(".")[1]) <= 8, field
  assert payload["source_payload_sha256"] == canonical_usage_payload_sha256(payload)


@pytest.mark.asyncio
async def test_commercial_cost_the_contract_admits_keeps_its_text() -> None:
  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=lambda _: "outbox",
  )
  payload = await producer.emit(
    _event(cost_usd=0.0125, provider_reported_cost_usd="0.0046341")
  )

  assert payload is not None
  assert payload["producer_estimated_cost_usd"] == "0.0125"
  assert payload["provider_reported_cost_usd"] == "0.0046341"
  assert payload["separately_billed_tool_cost_usd"] == "0"


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ("event_changes", "payload_field"),
  (
    ({"request_id": "other-request"}, "request_id"),
    ({"session_id": "other-session"}, "session_id"),
    ({"billing_mode": "byok"}, "raw_billing_mode"),
  ),
)
async def test_usage_v3_records_drift_from_verified_work_start(
  event_changes, payload_field
) -> None:
  emitted = []

  def sink(payloads):
    emitted.extend(payloads)
    return "outbox"

  work_start = _work_start()
  producer = CommercialUsageProducer(
    enabled=True,
    claim=None,
    lineage=None,
    sink=sink,
    work_start=work_start,
  )
  payload = await producer.emit(_event(**event_changes))

  assert payload is not None
  assert emitted == [payload]
  assert payload[payload_field] == next(iter(event_changes.values()))
  assert payload["work_authorization_id"] == str(
    work_start.authorization.authorization_id
  )


@pytest.mark.asyncio
async def test_default_off_is_noop_and_hank_funded_lineage_fails_closed() -> None:
  disabled = CommercialUsageProducer(enabled=False, claim=None, lineage=None, sink=None)
  assert await disabled.emit(_event()) is None

  producer = CommercialUsageProducer(
    enabled=True,
    claim=_claim(),
    lineage=_lineage(reservation_id=None),
    sink=lambda _: "lost",
  )
  with pytest.raises(ValueError, match="requires reservation lineage"):
    await producer.emit(_event())


@pytest.mark.asyncio
async def test_reasoning_cache_and_sink_failures_are_not_silently_dropped() -> None:
  async def failed_sink(_):
    raise OSError("durable sink unavailable")

  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=failed_sink
  )
  with pytest.raises(ValueError, match="informational output subset"):
    await producer.emit(_event(reasoning_tokens_observed=201))
  with pytest.raises(ValueError, match="cannot be negative"):
    await producer.emit(_event(input_tokens=-1))
  with pytest.raises(OSError, match="durable sink unavailable"):
    await producer.emit(_event())


@pytest.mark.asyncio
async def test_source_identity_and_provider_reported_cost_semantics() -> None:
  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=lambda _: "outbox"
  )

  with pytest.raises(ValueError, match="source and request identity"):
    await producer.emit(_event(request_id=None))

  payload = await producer.emit(
    _event(
      provider_reported_cost_usd="0.0100",
      separately_billed_tool_cost_usd="0.0025",
      provider_units="2",
      is_batch=True,
    )
  )
  assert payload is not None
  assert payload["provider_reported_cost_usd"] == "0.0100"
  assert payload["cost_observation_kind"] == "provider_response"
  assert payload["separately_billed_tool_cost_usd"] == "0.0025"
  assert payload["provider_units"] == "2"
  assert payload["is_batch"] is True


@pytest.mark.asyncio
async def test_typed_provider_units_are_one_atomic_sink_batch() -> None:
  batches = []

  def sink(payloads):
    batches.append(payloads)
    return "outbox"

  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=sink
  )
  await producer.emit(_event(provider_unit_deltas={"web_search": 2, "web_fetch": 1}))

  assert len(batches) == 1
  assert [item["operation"] for item in batches[0]] == [
    "messages.create", "web_fetch", "web_search",
  ]
  with pytest.raises(ValueError, match="allocated, not aggregate"):
    await producer.emit(_event(
      provider_unit_deltas={"web_search": 1},
      separately_billed_tool_cost_usd="0.01",
    ))
  with pytest.raises(ValueError, match="cannot coexist"):
    await producer.emit(_event(
      provider_units="2", provider_unit_deltas={"web_search": 1},
    ))


@pytest.mark.asyncio
async def test_resilient_durability_constructs_request_scoped_producer(tmp_path) -> None:
  durability = CommercialUsageDurability.create(
    outbox_path=tmp_path / "commercial.sqlite3",
    spool_path=tmp_path / "commercial.spool",
    circuit_state_path=tmp_path / "commercial.circuit",
    max_backlog=100,
    max_storage_bytes=10_000_000,
  )
  producer = durability.producer(claim=_claim(), lineage=_lineage())

  payload = await producer.emit(_event())

  assert payload is not None
  stored = durability.outbox.get(payload["source_event_id"])
  assert stored is not None
  assert stored.state == "pending"
  assert stored.payload == payload

  with pytest.raises(CommercialUsageOutboxError, match="must use CommercialUsageDurability"):
    durability.outbox.producer(claim=_claim(), lineage=_lineage())


@pytest.mark.asyncio
async def test_resilient_durability_persists_verified_usage_v3(tmp_path) -> None:
  durability = CommercialUsageDurability.create(
    outbox_path=tmp_path / "commercial.sqlite3",
    spool_path=tmp_path / "commercial.spool",
    circuit_state_path=tmp_path / "commercial.circuit",
    max_backlog=100,
    max_storage_bytes=10_000_000,
  )
  work_start = _work_start(attempt_number=2)
  producer = durability.producer(work_start=work_start)

  payload = await producer.emit(_event())

  assert payload is not None
  stored = durability.outbox.get(payload["source_event_id"])
  assert stored is not None
  assert stored.payload["schema_version"] == 3
  assert stored.payload["workflow_attempt_number"] == 2
  assert stored.payload["workflow_attempt_group_id"] == str(
    work_start.authorization.workflow_attempt_group_id
  )
  assert stored.payload["work_authorization_id"] == str(
    work_start.authorization.authorization_id
  )


def test_commercial_producer_delegates_pre_spend_work_guard() -> None:
  class GuardedSink:
    def __call__(self, payloads):
      raise AssertionError("sink should not be called")

    def assert_work_allowed(self, billing_mode):
      raise CommercialUsageCircuitOpen(f"blocked:{billing_mode}")

  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=GuardedSink()
  )
  with pytest.raises(CommercialUsageCircuitOpen, match="blocked:metered"):
    producer.assert_work_allowed("metered")


@pytest.mark.asyncio
async def test_session_reconciliation_callback_never_emits_second_cost_event() -> None:
  batches = []
  reports = []

  def sink(payloads):
    batches.append(payloads)
    return "outbox"

  tracker = CommercialUsageReconciliationTracker(
    request_id="req_001", session_id="sess_001"
  )
  producer = CommercialUsageProducer(
    enabled=True, claim=_claim(), lineage=_lineage(), sink=sink,
    reconciliation_tracker=tracker, on_reconciliation=reports.append,
  )
  await producer.emit(_event())
  report = await producer.reconcile(SessionUsageSummary(
    user_id="123", session_id="sess_001", request_id="req_001",
    input_tokens=1000, output_tokens=200, cache_read_tokens=300,
    cache_creation_tokens=100, cost=0.0125, turns=1, channel="mcp",
    started_at=NOW - 1, ended_at=NOW,
    usage_event_count=1, usage_event_ids=("evt_001",),
    capability_bind=_event().capability_bind,
  ))

  assert report is not None
  assert report.status == "match"
  assert reports == [report]
  assert len(batches) == 1
  assert len(batches[0]) == 1
  late_report = await producer.mark_late("evt_001")
  assert late_report is not None
  assert late_report.status == "mismatch"
  assert late_report.late_source_event_ids == ("evt_001",)
  assert reports == [report, late_report]
  assert len(batches) == 1


@pytest.mark.asyncio
async def test_resilient_producer_persists_default_reconciliation_revisions(
  tmp_path,
) -> None:
  durability = CommercialUsageDurability.create(
    outbox_path=tmp_path / "commercial-usage.sqlite3",
    spool_path=tmp_path / "commercial-usage.spool",
    circuit_state_path=tmp_path / "commercial-usage-circuit.json",
    max_backlog=100,
    max_storage_bytes=10_000_000,
  )
  producer = durability.producer(claim=_claim(), lineage=_lineage())
  await producer.emit(_event())
  summary = SessionUsageSummary(
    user_id="123", session_id="sess_001", request_id="req_001",
    input_tokens=1000, output_tokens=200, cache_read_tokens=300,
    cache_creation_tokens=100, cost=0.0125, turns=1, channel="mcp",
    started_at=NOW - 1, ended_at=NOW,
    usage_event_count=1, usage_event_ids=("evt_001",),
    capability_bind=_event().capability_bind,
  )
  report = await producer.reconcile(summary)
  assert report.status == "match"
  first = durability.outbox.current_reconciliation_report(
    environment="prod", source_product="hank-agent-gateway",
    request_id="req_001", session_id="sess_001"
  )
  assert first is not None
  assert first.revision == 1
  assert first.payload["event_lines"][0]["source_event_id"] == "evt_001"

  late = await producer.mark_late("evt_001")
  assert late.status == "mismatch"
  reopened = CommercialUsageDurability.create(
    outbox_path=tmp_path / "commercial-usage.sqlite3",
    spool_path=tmp_path / "commercial-usage.spool",
    circuit_state_path=tmp_path / "commercial-usage-circuit.json",
    max_backlog=100,
    max_storage_bytes=10_000_000,
  ).outbox.current_reconciliation_report(
    environment="prod", source_product="hank-agent-gateway",
    request_id="req_001", session_id="sess_001"
  )
  assert reopened is not None
  assert reopened.revision == 2
  assert reopened.supersedes_report_sha256 == first.report_sha256
  assert reopened.payload["late_source_event_ids"] == ["evt_001"]


@pytest.mark.asyncio
async def test_resilient_producer_persists_reconciliation_with_custom_observer(
  tmp_path,
) -> None:
  observed = []
  durability = CommercialUsageDurability.create(
    outbox_path=tmp_path / "commercial-usage.sqlite3",
    spool_path=tmp_path / "commercial-usage.spool",
    circuit_state_path=tmp_path / "commercial-usage-circuit.json",
    max_backlog=100,
    max_storage_bytes=10_000_000,
  )
  producer = durability.producer(
    claim=_claim(), lineage=_lineage(), on_reconciliation=observed.append,
  )
  await producer.emit(_event())
  report = await producer.reconcile(SessionUsageSummary(
    user_id="123", session_id="sess_001", request_id="req_001",
    input_tokens=1000, output_tokens=200, cache_read_tokens=300,
    cache_creation_tokens=100, cost=0.0125, turns=1, channel="mcp",
    started_at=NOW - 1, ended_at=NOW,
    usage_event_count=1, usage_event_ids=("evt_001",),
    capability_bind=_event().capability_bind,
  ))

  assert observed == [report]
  assert durability.outbox.current_reconciliation_report(
    environment="prod", source_product="hank-agent-gateway",
    request_id="req_001", session_id="sess_001",
  ) is not None


@pytest.mark.asyncio
async def test_disabled_producer_reconciliation_is_a_noop() -> None:
  producer = CommercialUsageProducer(
    enabled=False, claim=None, lineage=None, sink=None,
  )
  summary = SessionUsageSummary(
    user_id="123", session_id="sess_001", request_id="req_001",
    input_tokens=0, output_tokens=0, cache_read_tokens=0,
    cache_creation_tokens=0, cost=0, turns=0, channel="mcp",
    started_at=NOW - 1, ended_at=NOW,
  )

  assert await producer.reconcile(summary) is None


@pytest.mark.asyncio
async def test_reconciliation_persistence_failure_trips_future_work_without_retrying_result(
  tmp_path, monkeypatch,
) -> None:
  alerts = []
  durability = CommercialUsageDurability.create(
    outbox_path=tmp_path / "commercial-usage.sqlite3",
    spool_path=tmp_path / "commercial-usage.spool",
    circuit_state_path=tmp_path / "commercial-usage-circuit.json",
    max_backlog=100,
    max_storage_bytes=10_000_000,
    alert=lambda code, payload: alerts.append((code, payload)),
  )
  producer = durability.producer(claim=_claim(), lineage=_lineage())
  await producer.emit(_event())
  monkeypatch.setattr(
    durability.outbox,
    "record_reconciliation_report",
    lambda _report: (_ for _ in ()).throw(OSError("disk full")),
  )
  report = await producer.reconcile(SessionUsageSummary(
    user_id="123", session_id="sess_001", request_id="req_001",
    input_tokens=1000, output_tokens=200, cache_read_tokens=300,
    cache_creation_tokens=100, cost=0.0125, turns=1, channel="mcp",
    started_at=NOW - 1, ended_at=NOW,
    usage_event_count=1, usage_event_ids=("evt_001",),
    capability_bind=_event().capability_bind,
  ))
  assert report.status == "match"
  assert durability.circuit_breaker.snapshot.tripped is True
  assert [code for code, _payload in alerts] == [
    "commercial_usage.reconciliation_evidence_failed"
  ]
  with pytest.raises(CommercialUsageCircuitOpen):
    producer.assert_work_allowed("metered")


@pytest.mark.asyncio
async def test_shared_runner_hook_produces_before_legacy_observer() -> None:
  order = []

  class Aggregator:
    async def record(self, _):
      order.append("aggregate")
      return True

  def sink(_):
    order.append("commercial")
    return "outbox"

  producer = CommercialUsageProducer(
    enabled=True,
    claim=_claim(),
    lineage=_lineage(),
    sink=sink,
  )
  await call_usage_event_hook(
    Aggregator(), _event(), is_summary_emitted=lambda: False,
    on_usage=lambda _: order.append("legacy"), on_late_usage_event=None,
    emit_metric=lambda *_: None, dlq_path=None, log_session_id="sess", logger=None,
    commercial_usage_producer=producer,
  )
  assert order == ["commercial", "aggregate", "legacy"]


@pytest.mark.asyncio
async def test_send_prompt_real_producer_emits_metered_canonical_identity() -> None:
  class Provider(ModelProvider):
    name = "anthropic"

    def has_active_credential(self, config):
      return True

    def get_model_info(self, model):
      return ModelInfo(
        id=model,
        provider=self.name,
        supports_thinking=True,
        max_output_tokens=16_384,
      )

    def create_client(self, config, *, timeout=None):
      return object()

    def build_request_params(self, **kwargs):
      return {}

    async def stream(self, client, params):
      yield StreamEvent(type="message_start", input_tokens=10, cache_read_tokens=2)
      yield StreamEvent(
        type="usage_update", output_tokens=4,
        provider_unit_deltas={"web_search": 2, "web_fetch": 1},
      )
      yield StreamEvent(type="message_end", stop_reason="end_turn")

    def estimate_cost(
      self,
      model: str,
      input_tokens: int,
      output_tokens: int,
      cache_read_tokens: int = 0,
      cache_creation_tokens: int = 0,
    ) -> CostEstimate:
      _ = model, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens
      return CostEstimate(
        input_cost=0.0,
        output_cost=0.0,
        cache_read_cost=0.0,
        cache_write_cost=0.0,
        total=0.0042,
      )

    async def close_client(self, client, timeout=2.0):
      return None

  emitted = []

  def sink(payloads):
    emitted.extend(payloads)
    return "outbox"

  provider = Provider()
  capability_execution = stub_bound_capability_execution(
    provider=provider,
    model="claude-sonnet-4-6",
    effort="none",
    credential_principal="user",
    auth_config={
      "max_tokens": 4096,
      "auth_mode": "api",
      "api_key": "k",
    },
  )
  producer = CommercialUsageProducer(
    enabled=True,
    claim=_claim(),
    lineage=_lineage(capability_id="session.driver"),
    sink=sink,
  )

  await send_prompt_module.send_prompt(
    "hello",
    runtime=TEST_SEND_PROMPT_RUNTIME,
    capability_execution=capability_execution,
    user_id="alice",
    session_id="sess-1",
    request_id="req-1",
    rate_table_version="rates-v1", billing_mode="metered", channel="mcp",
    commercial_usage_producer=producer,
    completion_record_root=None,
  )

  assert len(emitted) == 3
  assert emitted[0]["request_id"] == "req-1"
  assert emitted[0]["raw_billing_mode"] == "metered"
  assert emitted[0]["channel"] == "mcp"
  assert emitted[0]["producer_rate_version"] == "rates-v1"
  assert [(event["operation"], event["provider_units"]) for event in emitted[1:]] == [
    ("web_fetch", 1), ("web_search", 2),
  ]
  assert len({event["source_event_id"] for event in emitted}) == 3
  assert all(event["cost_observation_kind"] == "unknown" for event in emitted[1:])
  assert all(event["producer_estimated_cost_usd"] is None for event in emitted[1:])


def _metered_work_start(reserved_spend_microusd: int) -> CommercialWorkStartContext:
  base = _work_start()
  return replace(
    base,
    authorization=replace(
      base.authorization,
      schema_version=3,
      credential_principal="user",
      billing_mode="metered",
      reserved_spend_microusd=reserved_spend_microusd,
    ),
    spend_ledger=None,
  )


def _byok_work_start() -> CommercialWorkStartContext:
  base = _work_start()
  return replace(
    base,
    authorization=replace(
      base.authorization,
      schema_version=3,
      credential_principal="user",
      billing_mode="byok",
      reservation_id=None,
      primary_inference_observability="hank_byok_observed",
      reserved_spend_microusd=None,
    ),
    spend_ledger=None,
  )


def _runner_harness():
  import importlib.util
  from pathlib import Path

  path = Path(__file__).with_name("test_runner_run_loop.py")
  spec = importlib.util.spec_from_file_location("runner_run_loop_harness", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


@pytest.mark.asyncio
async def test_emit_ceils_cost_onto_the_shared_work_start_ledger() -> None:
  work_start = _metered_work_start(5_000_000)
  sink = lambda _events: "outbox"
  root = CommercialUsageProducer(
    enabled=True, claim=None, lineage=None, sink=sink, work_start=work_start,
  )
  child = CommercialUsageProducer(
    enabled=True, claim=None, lineage=None, sink=sink, work_start=work_start,
  )
  await root.emit(_event(cost_usd=0.0125, event_id="evt-root"))
  await child.emit(_event(
    cost_usd=0.0125,
    event_id="evt-child",
    provider="openai",
  ))
  ledger = work_start.spend_ledger
  assert ledger is not None
  assert ledger.authorization_id == work_start.authorization.authorization_id
  assert ledger.spent_microusd == 25_000
  assert ledger.reached() is False
  fractional = WorkStartSpendLedger(
    authorization_id=ledger.authorization_id,
    reserved_spend_microusd=2,
  )
  fractional.record_usd("0.0000004")
  fractional.record_usd("0.0000004")
  assert fractional.spent_microusd == 2
  assert fractional.reached() is True
  assert ledger.reached() is False


def test_runner_stops_when_emitted_spend_reaches_the_reserved_budget() -> None:
  async def case() -> None:
    harness = _runner_harness()
    work_start = _metered_work_start(1)
    producer = CommercialUsageProducer(
      enabled=True, claim=None, lineage=None, sink=lambda _events: "outbox",
      work_start=work_start,
    )
    runner = harness._make_credential_runner()
    runner._commercial_usage_producer = producer
    calls = 0

    async def stream_turn(**_kwargs):
      nonlocal calls
      calls += 1
      await producer.emit(_event(cost_usd=0.01, event_id=f"evt-{calls}"))
      runner._append({"type": "partial_result", "text": "partial answer"})
      return object(), harness.StreamTurnResult(
        full_text="partial answer",
        stop_reason="pause_turn",
        content_blocks=[{"type": "text", "text": "partial answer"}],
      )

    runner._stream_turn = stream_turn
    harness._soft_budget_threshold(runner, 20)
    await runner.run(messages=[{"role": "user", "content": "work"}])

    assert calls == 1
    events = [entry.event for entry in runner._log.entries]
    assert any(
      event.get("type") == "partial_result" and event.get("text") == "partial answer"
      for event in events
    )
    completion = events[-1]
    assert completion["type"] == "stream_complete"
    assert completion["terminal_disposition"] == "interrupted"
    assert completion["reason"] == "commercial_budget_reached"

  asyncio.run(case())


def test_byok_runner_is_not_stopped_when_emitted_spend_grows() -> None:
  async def case() -> None:
    harness = _runner_harness()
    work_start = _byok_work_start()
    producer = CommercialUsageProducer(
      enabled=True, claim=None, lineage=None, sink=lambda _events: "outbox",
      work_start=work_start,
    )
    runner = harness._make_credential_runner()
    runner._commercial_usage_producer = producer
    calls = 0

    async def stream_turn(**_kwargs):
      nonlocal calls
      calls += 1
      await producer.emit(_event(
        cost_usd=25, event_id=f"evt-byok-{calls}", billing_mode="byok",
      ))
      if calls == 1:
        return object(), harness.StreamTurnResult(
          full_text="still going",
          stop_reason="pause_turn",
          content_blocks=[{"type": "text", "text": "still going"}],
        )
      return object(), harness.StreamTurnResult(
        full_text="done",
        stop_reason="end_turn",
        content_blocks=[{"type": "text", "text": "done"}],
      )

    runner._stream_turn = stream_turn
    harness._soft_budget_threshold(runner, 20)
    await runner.run(messages=[{"role": "user", "content": "work"}])

    assert calls == 2
    assert work_start.spend_ledger is not None
    assert work_start.spend_ledger.reached() is False
    completion = runner._log.entries[-1].event
    assert completion.get("reason") != "commercial_budget_reached"

  asyncio.run(case())
