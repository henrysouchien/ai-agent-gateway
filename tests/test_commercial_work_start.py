from __future__ import annotations

import asyncio
import base64
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import shutil
import sys
import threading
from types import SimpleNamespace
from typing import Any, Literal
from uuid import UUID

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
import jwt
import pytest

from census_lock import desk_census_lock
from tree_child_env import tree_pythonpath
from agent_gateway.runtime_placement import (
  LOCAL_PLACEMENT_ROW_BACKEND,
  RuntimePlacementStore, record_shared_tier_data_dir_marker, runtime_placement_db_path,
)
from agent_gateway import AgentRunner, EventLog
from model_authority.binding import CredentialHandle
from agent_gateway.auth import AuthConfig, ResolverResult
from model_authority.capabilities import CAPABILITY_IDS
from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY
from hank_contracts.commercial_claims import (
  COMMERCIAL_CLAIM_AUDIENCE,
  COMMERCIAL_CLAIM_ISSUER,
  CommercialClaimError,
  CommercialClaimTrustSnapshot,
  CommercialContextState,
  VerifiedCommercialClaim,
)
from agent_gateway.commercial_claims import (
  CommercialClaimVerifier,
)
from hank_contracts.commercial_work import (
  VerifiedWorkAuthorization,
  WorkAuthorizationError,
)
from agent_gateway.commercial_work_authorization import (
  WorkAuthorizationVerifier,
)
from hank_contracts.commercial_work import (
  COMMERCIAL_CLAIM_HEADER,
  COMMERCIAL_WORK_AUTHORIZATION_HEADER,
  CommercialWorkStartError,
  CommercialWorkStartFacts,
  CommercialWorkStartContext,
)
from agent_gateway.commercial_work_start import (
  CommercialWorkStartGate,
  require_commercial_child_account,
)
from agent_gateway.server import (
  ChatRuntime,
  GatewayServerConfig,
  create_gateway_app,
)
from hank_model_transport.capability_execution import (
  MaterializedCredential,
)
from agent_gateway.work_authorization_consumption import (
  WorkAuthorizationAlreadyAttached,
  WorkAuthorizationConsumptionConflict,
  WorkAuthorizationConsumptionError,
  WorkAuthorizationConsumptionRecord,
  WorkAuthorizationConsumptionStore,
  backfill_placed_local_pre_start_facts,
  discover_and_backfill_pre_start_facts,
  main as backfill_main,
  is_commercial_gateway_enabled,
)

_CHECKOUT = Path(__file__).resolve().parents[3]


CLAIM_TOKEN = "claim-token-must-not-persist"
WORK_TOKEN = "work-token-must-not-persist"
WORK_TOKEN_2 = "second-work-token-must-not-persist"
_SERVICE_HANDLE = CredentialHandle(
  handle_id="service:commercial-work-start-tests:anthropic",
  provider="anthropic",
  principal="service",
  tenant_id="commercial-work-start-tests",
  actor_id=None,
)

def _verified_claim() -> VerifiedCommercialClaim:
  return VerifiedCommercialClaim(
    schema_version=1,
    key_id="test-key",
    subject="user:101",
    environment="dev",
    surface="mcp",
    commercial_account_id=UUID(int=1),
    agreement_id=UUID(int=2),
    agreement_terms_revision=1,
    offer_code="test-offer",
    effective_scopes=("portfolio.review",),
    entitlement_revision=1,
    payer_policy_version="payer-v1",
    budget_policy_version="budget-v1",
    shadow_rate_version="shadow-v1",
    manifest_version="manifest-v1",
    authorized_work_start_deadline=2_000_000_000,
    usage_accept_until=2_000_000_100,
    issued_at=1_900_000_000,
    expires_at=2_000_000_000,
    context_id=UUID(int=3),
  )


def _verified_authorization(
  *,
  request_id: str = "request-1",
) -> VerifiedWorkAuthorization:
  return VerifiedWorkAuthorization(
    schema_version=1,
    key_id="test-key",
    token_sha256=f"token-{request_id}",
    authorization_id=UUID(int=4),
    environment="dev",
    execution_context_id=UUID(int=5),
    workflow_run_id=UUID(int=6),
    workflow_attempt_group_id=UUID(int=7),
    workflow_attempt_number=1,
    retry_of_workflow_run_id=None,
    workflow_attempt_kind="initial",
    primary_inference_observability="standard",
    funding_route_id=UUID(int=8),
    provider="anthropic",
    billing_mode="metered",
    reservation_id=None,
    operation="messages.create",
    capability_id="portfolio.review",
    request_id=request_id,
    session_id="session-1",
    issued_at=1_900_000_000,
    expires_at=2_000_000_000,
  )


def _consumption_record() -> WorkAuthorizationConsumptionRecord:
  authorization = _verified_authorization()
  return WorkAuthorizationConsumptionRecord(
    authorization_id=authorization.authorization_id,
    schema_version=authorization.schema_version,
    token_sha256=authorization.token_sha256,
    content_sha256="content-sha256",
    key_id=authorization.key_id,
    environment="dev",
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
    attached_at="2026-01-01T00:00:00+00:00",
  )


def _materialize_service_credential(
  handle: CredentialHandle,
  *,
  user_scope: object = None,
) -> MaterializedCredential:
  assert handle is _SERVICE_HANDLE
  return MaterializedCredential(
    handle=handle,
    auth_config={
      "provider": "anthropic",
      "api_key": "test-key",
      "billing_mode": "metered",
      "rate_table_version": "test-v1",
    },
  )


async def _resolve_credentials(
  api_key: str,
  payload: Any,
) -> ResolverResult:
  assert api_key == "gateway-key"
  assert payload.user_id == "101"
  return ResolverResult(
    user_id="101",
    channel="mcp",
    auth_config=AuthConfig.from_dict({
      "provider": "anthropic",
      "billing_mode": "metered",
      "auth_mode": "api",
      "api_key": "test-key",
      "rate_table_version": "test-v1",
    }),
    credential_principal="service",
    allow_service_for_interactive=True,
    risk_user_id=101,
    role="owner",
    model_entitled_capabilities=CAPABILITY_IDS,
    model_entitled_keys=frozenset(INITIAL_MODEL_REGISTRY.models),
  )


def _gateway_config(
  *,
  build_chat_runtime,
  **overrides: Any,
) -> GatewayServerConfig:
  return GatewayServerConfig(
    tenant_id=_SERVICE_HANDLE.tenant_id,
    allow_service_credentials_for_interactive=True,
    credentials_resolver=_resolve_credentials,
    model_registry=INITIAL_MODEL_REGISTRY,
    model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
    service_provider_handles={"anthropic": _SERVICE_HANDLE},
    service_auth_config_resolver=_materialize_service_credential,
    build_chat_runtime=build_chat_runtime,
    **overrides,
  )


class _ClaimVerifier(CommercialClaimVerifier):
  def __init__(
    self,
    order: list[str],
    claim: VerifiedCommercialClaim,
  ) -> None:
    self.order = order
    self.claim = claim
    self.error: Exception | None = None

  def verify_for_work_start(
    self,
    token: str,
    *,
    now: int | None = None,
    require_live_context: bool = False,
  ) -> VerifiedCommercialClaim:
    _ = now, require_live_context
    self.order.append("verify_claim")
    assert token == CLAIM_TOKEN
    if self.error is not None:
      raise self.error
    return self.claim


class _AuthorizationVerifier(WorkAuthorizationVerifier):
  def __init__(
    self,
    order: list[str],
    authorization: VerifiedWorkAuthorization,
  ) -> None:
    self.order = order
    self.authorization = authorization
    self.calls: list[dict[str, object]] = []
    self.error: Exception | None = None

  def verify_for_attach(
    self,
    token: str,
    *,
    execution_claim: VerifiedCommercialClaim,
    request_id: str,
    session_id: str,
    operation: str,
    billing_mode: str,
    capability_id: str | None,
    credential_principal: str,
  ) -> VerifiedWorkAuthorization:
    self.order.append("verify_authorization")
    assert token in {WORK_TOKEN, WORK_TOKEN_2}
    if self.error is not None:
      raise self.error
    facts: dict[str, object] = {
      "execution_claim": execution_claim,
      "request_id": request_id,
      "session_id": session_id,
      "operation": operation,
      "billing_mode": billing_mode,
      "capability_id": capability_id,
      "credential_principal": credential_principal,
    }
    self.calls.append(facts)
    return replace(
      self.authorization,
      token_sha256=f"token-{len(self.calls)}",
      request_id=request_id,
    )


class _ConsumptionStore(WorkAuthorizationConsumptionStore):
  def __init__(
    self,
    order: list[str],
    record: WorkAuthorizationConsumptionRecord,
  ) -> None:
    self.order = order
    self.record = record
    self.error: Exception | None = None
    self.attached: list[VerifiedWorkAuthorization] = []

  def attach_once(
    self,
    authorization: VerifiedWorkAuthorization,
  ) -> WorkAuthorizationConsumptionRecord:
    self.order.append("consume")
    self.attached.append(authorization)
    if self.error is not None:
      raise self.error
    return self.record

def _gate(order: list[str], *, pre_consume=None):
  claim = _verified_claim()
  authorization = _verified_authorization()
  record = _consumption_record()
  claim_verifier = _ClaimVerifier(order, claim)
  authorization_verifier = _AuthorizationVerifier(order, authorization)
  store = _ConsumptionStore(order, record)

  def facts_resolver(session, request, channel):
    order.append("resolve_facts")
    assert session.session_id == "session-1"
    assert request.request_id == "request-1"
    assert channel == "mcp"
    return CommercialWorkStartFacts(
      operation="messages.create",
      billing_mode="metered",
      capability_id="portfolio.review",
      credential_principal="service",
    )

  gate = CommercialWorkStartGate(
    enabled=True,
    claim_verifier=claim_verifier,
    authorization_verifier=authorization_verifier,
    consumption_store=store,
    facts_resolver=facts_resolver,
    pre_consume=pre_consume,
  )
  return gate, claim_verifier, authorization_verifier, store


def _require_raw_child_account(work_start, credential_principal="service"):
  return require_commercial_child_account(work_start, credential_principal)




def _request_facts():
  session = SimpleNamespace(session_id="session-1", owner_user_id="101")
  request = SimpleNamespace(request_id="request-1")
  headers = {
    COMMERCIAL_CLAIM_HEADER: CLAIM_TOKEN,
    COMMERCIAL_WORK_AUTHORIZATION_HEADER: WORK_TOKEN,
  }
  return session, request, headers


def test_gate_is_default_off_and_ignores_commercial_headers() -> None:
  gate = CommercialWorkStartGate(enabled=False)
  session, request, headers = _request_facts()
  for commercial_headers in ({}, headers):
    verified_claim = gate.verify_claim(commercial_headers, session=session)
    assert verified_claim is None
    pending = gate.authorize_request(
      verified_claim, session=session, request=request, channel="mcp"
    )
    assert pending is None
    assert gate.consume(pending) is None


def test_enabled_gate_requires_complete_dependencies_and_both_headers() -> None:
  with pytest.raises(ValueError, match="requires both verifiers"):
    CommercialWorkStartGate(enabled=True)
  order: list[str] = []
  gate, *_ = _gate(order)
  session, request, _ = _request_facts()
  with pytest.raises(CommercialWorkStartError) as raised:
    gate.verify_claim(
      {COMMERCIAL_CLAIM_HEADER: CLAIM_TOKEN},
      session=session,
    )
  assert raised.value.status_code == 401
  assert raised.value.code == "commercial_work_authority_required"
  assert order == []
  for partial in (
    {COMMERCIAL_WORK_AUTHORIZATION_HEADER: WORK_TOKEN},
    {COMMERCIAL_CLAIM_HEADER: CLAIM_TOKEN, COMMERCIAL_WORK_AUTHORIZATION_HEADER: ""},
    {COMMERCIAL_CLAIM_HEADER: "", COMMERCIAL_WORK_AUTHORIZATION_HEADER: ""},
  ):
    with pytest.raises(CommercialWorkStartError) as raised:
      gate.verify_claim(partial, session=session)
    assert raised.value.status_code == 401
    assert raised.value.code == "commercial_work_authority_required"
  assert order == []


def test_enabled_gate_admits_a_request_with_neither_header_as_ordinary() -> None:
  order: list[str] = []
  gate, _, authorization_verifier, store = _gate(order)
  session, request, _ = _request_facts()

  verified_claim = gate.verify_claim({}, session=session)
  assert verified_claim is None
  pending = gate.authorize_request(
    verified_claim, session=session, request=request, channel="mcp"
  )
  assert pending is None
  assert gate.consume(pending) is None
  # No commercial verification, facts resolution, or consumption happened.
  assert order == []
  assert authorization_verifier.calls == []
  assert store.attached == []


def test_gate_refuses_owner_claim_with_untrusted_manifest_version_and_accepts_trusted() -> None:
  private_key = Ed25519PrivateKey.generate()
  public_pem = private_key.public_key().public_bytes(
    serialization.Encoding.PEM,
    serialization.PublicFormat.SubjectPublicKeyInfo,
  )
  now = int(datetime.now(timezone.utc).timestamp())
  payload = {
    "schema_version": 1,
    "kid": "test-key",
    "iss": COMMERCIAL_CLAIM_ISSUER,
    "aud": COMMERCIAL_CLAIM_AUDIENCE,
    "sub": "user:101",
    "environment": "dev",
    "surface": "mcp",
    "commercial_account_id": str(UUID(int=1)),
    "agreement_id": str(UUID(int=2)),
    "agreement_terms_revision": 1,
    "offer_code": "test-offer",
    "effective_scopes": ["portfolio.review"],
    "entitlement_revision": 1,
    "payer_policy_version": "payer-v1",
    "budget_policy_version": "budget-v1",
    "shadow_rate_version": "shadow-v1",
    "manifest_version": "manifest-untrusted",
    "authorized_work_start_deadline": now + 300,
    "usage_accept_until": now + 3600,
    "iat": now,
    "exp": now + 300,
    "jti": str(UUID(int=3)),
  }
  trust = CommercialClaimTrustSnapshot(
    public_keys_by_id={"test-key": public_pem},
    environment="dev",
    manifest_versions=frozenset({"manifest-v1"}),
    payer_policy_versions=frozenset({"payer-v1"}),
    budget_policy_versions=frozenset({"budget-v1"}),
    shadow_rate_versions=frozenset({"shadow-v1"}),
    current_agreement_terms_revision=lambda agreement_id: (
      1 if agreement_id == UUID(int=2) else None
    ),
    resolve_context_state=lambda _: CommercialContextState(
      active=True, entitlement_revision=1,
    ),
  )

  def gate_for(trust_snapshot: CommercialClaimTrustSnapshot) -> CommercialWorkStartGate:
    order: list[str] = []
    return CommercialWorkStartGate(
      enabled=True,
      claim_verifier=CommercialClaimVerifier(trust_snapshot),
      authorization_verifier=_AuthorizationVerifier(order, _verified_authorization()),
      consumption_store=_ConsumptionStore(order, _consumption_record()),
      facts_resolver=lambda session, request, channel: CommercialWorkStartFacts(
        operation="messages.create",
        billing_mode="metered",
        capability_id="portfolio.review",
        credential_principal="service",
      ),
    )

  session, _, headers = _request_facts()
  headers[COMMERCIAL_CLAIM_HEADER] = jwt.encode(
    payload, private_key, algorithm="EdDSA", headers={"kid": "test-key", "typ": "JWT"},
  )
  gate = gate_for(trust)
  with pytest.raises(CommercialWorkStartError) as err:
    gate.verify_claim(headers, session=session)
  assert err.value.code == "commercial_work_authority_invalid"
  assert err.value.status_code == 403
  assert "manifest_skew" in str(err.value)

  overlapping_gate = gate_for(replace(
    trust, manifest_versions=frozenset({"manifest-v1", "manifest-untrusted"}),
  ))
  accepted = overlapping_gate.verify_claim(headers, session=session)
  assert accepted is not None
  assert accepted.claim.manifest_version == "manifest-untrusted"
  assert accepted.claim.subject == "user:101"

  headers[COMMERCIAL_CLAIM_HEADER] = jwt.encode(
    {**payload, "manifest_version": "manifest-v1"},
    private_key, algorithm="EdDSA", headers={"kid": "test-key", "typ": "JWT"},
  )
  trusted = gate.verify_claim(headers, session=session)
  assert trusted is not None
  assert trusted.claim.manifest_version == "manifest-v1"
  context = CommercialWorkStartContext(
    claim=trusted.claim,
    authorization=_verified_authorization(),
    consumption=_consumption_record(),
  )
  gate.recheck_irreversible(context)
  rotated_gate = gate_for(replace(
    trust, manifest_versions=frozenset({"manifest-v2"}),
  ))
  with pytest.raises(CommercialWorkStartError) as err:
    rotated_gate.recheck_irreversible(context)
  assert err.value.code == "commercial_irreversible_authority_invalid"
  assert err.value.status_code == 403


def test_gate_claim_precedes_bound_facts_and_consumes_without_retaining_tokens() -> None:
  order: list[str] = []
  gate, _, authorization_verifier, store = _gate(order)
  session, request, headers = _request_facts()

  verified_claim = gate.verify_claim(headers, session=session)
  assert verified_claim is not None
  assert (
    verified_claim.claim.commercial_account_id
    == _verified_claim().commercial_account_id
  )
  assert authorization_verifier.calls == []
  assert store.attached == []
  assert "resolve_facts" not in order
  assert CLAIM_TOKEN not in repr(verified_claim)
  assert WORK_TOKEN not in repr(verified_claim)
  pending = gate.authorize_request(
    verified_claim, session=session, request=request, channel="mcp"
  )
  context = gate.consume(pending)

  assert context is not None
  assert context.authorization is store.attached[0]
  assert authorization_verifier.calls == [{
    "execution_claim": context.claim,
    "request_id": "request-1",
    "session_id": "session-1",
    "operation": "messages.create",
    "billing_mode": "metered",
    "capability_id": "portfolio.review",
    "credential_principal": "service",
  }]
  assert order.index("verify_claim") < order.index("resolve_facts")
  assert order.index("resolve_facts") < order.index("verify_authorization")
  assert order.index("verify_authorization") < order.index("consume")
  assert CLAIM_TOKEN not in repr(pending)
  assert WORK_TOKEN not in repr(pending)
  assert CLAIM_TOKEN not in repr(context)
  assert WORK_TOKEN not in repr(context)


def test_gate_rejects_claim_for_a_different_session_owner_before_authorization() -> None:
  order: list[str] = []
  gate, _, authorization_verifier, store = _gate(order)
  session, request, headers = _request_facts()
  session.owner_user_id = "202"

  with pytest.raises(CommercialWorkStartError) as raised:
    gate.verify_claim(headers, session=session)

  assert raised.value.code == "commercial_work_subject_mismatch"
  assert raised.value.status_code == 403
  assert authorization_verifier.calls == []
  assert "resolve_facts" not in order
  assert store.attached == []


@pytest.mark.parametrize("invalid_facts", (False, True))
def test_gate_facts_failure_does_not_authorize_or_consume(invalid_facts: bool) -> None:
  order: list[str] = []
  gate, _, authorization_verifier, store = _gate(order)
  session, request, headers = _request_facts()

  def unavailable(_session, _request, _channel) -> Any:
    if invalid_facts:
      return None
    raise RuntimeError("facts unavailable")

  gate._facts_resolver = unavailable
  verified_claim = gate.verify_claim(headers, session=session)
  with pytest.raises(CommercialWorkStartError) as raised:
    gate.authorize_request(
      verified_claim, session=session, request=request, channel="mcp"
    )

  assert raised.value.code == "commercial_work_start_unavailable"
  assert raised.value.status_code == 503
  assert authorization_verifier.calls == []
  assert store.attached == []
  assert CLAIM_TOKEN not in str(raised.value)
  assert WORK_TOKEN not in str(raised.value)


def test_gate_runs_durability_preflight_before_consuming_authority() -> None:
  order: list[str] = []

  def unavailable(_pending):
    order.append("preflight")
    raise RuntimeError("circuit open")

  gate, _, _, store = _gate(order, pre_consume=unavailable)
  session, request, headers = _request_facts()

  verified_claim = gate.verify_claim(headers, session=session)
  pending = gate.authorize_request(
    verified_claim, session=session, request=request, channel="mcp"
  )
  with pytest.raises(CommercialWorkStartError) as raised:
    gate.consume(pending)

  assert raised.value.code == "commercial_work_start_unavailable"
  assert raised.value.status_code == 503
  assert store.attached == []
  assert "preflight" in order
  assert "consume" not in order


def test_child_on_another_provider_same_principal_is_allowed() -> None:
  work_start = CommercialWorkStartContext(
    claim=_verified_claim(),
    authorization=replace(
      _verified_authorization(),
      schema_version=3,
      credential_principal="service",
      reserved_spend_microusd=1_000_000,
      provider="anthropic",
    ),
    consumption=_consumption_record(),
  )

  # Provider is not an input: a child on another provider, same principal, runs.
  require_commercial_child_account(work_start, "service")

  with pytest.raises(CommercialWorkStartError) as invalid:
    _require_raw_child_account(SimpleNamespace())
  assert invalid.value.code == "commercial_child_authority_invalid"
  assert invalid.value.status_code == 503


def test_child_under_another_principal_is_refused() -> None:
  work_start = CommercialWorkStartContext(
    claim=_verified_claim(),
    authorization=replace(
      _verified_authorization(),
      schema_version=3,
      credential_principal="service",
      reserved_spend_microusd=1_000_000,
    ),
    consumption=_consumption_record(),
  )

  with pytest.raises(CommercialWorkStartError) as mismatch:
    require_commercial_child_account(work_start, "user")
  assert mismatch.value.code == "commercial_child_credential_principal_mismatch"
  assert mismatch.value.status_code == 403


def test_gate_maps_invalid_replay_conflict_and_storage_failure_to_no_start() -> None:
  order: list[str] = []
  gate, claim_verifier, authorization_verifier, store = _gate(order)
  session, request, headers = _request_facts()
  claim_verifier.error = CommercialClaimError("unknown_key")
  with pytest.raises(CommercialWorkStartError) as invalid:
    gate.verify_claim(headers, session=session)
  assert invalid.value.code == "commercial_work_authority_invalid"
  assert invalid.value.status_code == 403
  assert "unknown_key" in str(invalid.value)
  assert store.attached == []
  assert "resolve_facts" not in order
  assert authorization_verifier.calls == []

  claim_verifier.error = None
  authorization_verifier.error = WorkAuthorizationError("key_retired")
  with pytest.raises(CommercialWorkStartError) as retired:
    gate.authorize_request(
      gate.verify_claim(headers, session=session),
      session=session,
      request=request,
      channel="mcp",
    )
  assert retired.value.code == "commercial_work_authority_invalid"
  assert retired.value.status_code == 403
  assert "key_retired" in str(retired.value)
  assert store.attached == []

  authorization_verifier.error = None
  pending = gate.authorize_request(
    gate.verify_claim(headers, session=session),
    session=session,
    request=request,
    channel="mcp",
  )
  cases = (
    (
      WorkAuthorizationAlreadyAttached(_consumption_record()),
      "commercial_work_authority_already_consumed",
      409,
    ),
    (
      WorkAuthorizationConsumptionConflict("conflict"),
      "commercial_work_authority_conflict",
      409,
    ),
    (
      WorkAuthorizationConsumptionError("disk unavailable"),
      "commercial_work_start_unavailable",
      503,
    ),
  )
  for error, code, status in cases:
    store.error = error
    with pytest.raises(CommercialWorkStartError) as raised:
      gate.consume(pending)
    assert raised.value.code == code
    assert raised.value.status_code == status


class _CompleteRunner(AgentRunner):
  def __init__(
    self,
    event_log: EventLog,
    order: list[str],
    delay: float,
    capability_execution,
  ) -> None:
    self._event_log = event_log
    self._order = order
    self._delay = delay
    self._capability_execution = capability_execution

  def bind_selected_content(self, bindings) -> None:
    _ = bindings

  async def run(
    self,
    messages,
    system_prompt=None,
    *,
    resume_initial_messages=None,
  ) -> None:
    _ = messages, system_prompt, resume_initial_messages
    self._order.append("provider_start")
    if self._delay:
      await asyncio.sleep(self._delay)
    self._event_log.append({"type": "stream_complete", "usage": {}})

def _server_app(tmp_path: Path, *, provider_delay: float = 0):
  order: list[str] = []
  gate, _, _, store = _gate(order)
  observed_contexts = []

  def facts_resolver(_session, request, channel):
    order.append("resolve_facts")
    assert request.request_id in {"request-1", "request-2"}
    assert channel == "mcp"
    return CommercialWorkStartFacts(
      operation="messages.create",
      billing_mode="metered",
      capability_id="portfolio.review",
      credential_principal="service",
    )

  gate._facts_resolver = facts_resolver

  async def build_runtime(_session, request, _channel, _auth_manager, *, storage_root: Path | None = None):
    order.append("runtime")
    observed_contexts.append(request.commercial_work_start)
    if request.commercial_work_start is not None:
      assert order.index("consume") < order.index("runtime")
    capability_execution = request.capability_execution
    assert capability_execution is not None
    return ChatRuntime(
      system_prompt="test",
      build_runner=lambda event_log, _sid, _started_at: _CompleteRunner(
        event_log,
        order,
        provider_delay,
        capability_execution,
      ),
      capability_execution=capability_execution,
    )

  app = create_gateway_app(
    _gateway_config(
      build_chat_runtime=build_runtime,
      commercial_work_start_gate=gate,
      transcript_dir=tmp_path,
    )
  )
  return app, gate, store, order, observed_contexts


def _session_token(client: TestClient) -> str:
  response = client.post(
    "/api/chat/init",
    json={
      "api_key": "gateway-key",
      "user_id": "101",
      "context": {"channel": "mcp"},
    },
  )
  assert response.status_code == 200, response.text
  return response.json()["session_token"]


def _chat_headers(token: str, work_token: str = WORK_TOKEN) -> dict[str, str]:
  return {
    "Authorization": f"Bearer {token}",
    COMMERCIAL_CLAIM_HEADER: CLAIM_TOKEN,
    COMMERCIAL_WORK_AUTHORIZATION_HEADER: work_token,
  }


def test_server_consumes_before_runtime_and_never_transcripts_raw_tokens(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import agent_gateway.server as server

  app, gate, store, order, observed = _server_app(tmp_path)
  resolve_facts = gate._facts_resolver
  assert resolve_facts is not None

  def bound_facts(session, request, channel):
    assert request.capability_bind is not None
    assert request.bound_auth_config is not None
    return resolve_facts(session, request, channel)

  gate._facts_resolver = bound_facts
  prepare_turn = server.prepare_session_driver_turn

  def prepare(*args, **kwargs):
    assert "verify_claim" in order
    assert "resolve_facts" not in order
    assert store.attached == []
    order.append("prepare")
    return prepare_turn(*args, **kwargs)

  monkeypatch.setattr(server, "prepare_session_driver_turn", prepare)
  with TestClient(app) as client:
    token = _session_token(client)
    with client.stream(
      "POST",
      "/api/chat",
      headers=_chat_headers(token),
      json={
        "request_id": "request-1",
        "user_id": "101",
        "context": {"channel": "mcp"},
        "messages": [{"role": "user", "content": "hello"}],
      },
    ) as response:
      assert response.status_code == 200
      list(response.iter_lines())

  assert order.index("verify_claim") < order.index("prepare")
  assert order.index("prepare") < order.index("resolve_facts")
  assert order.index("resolve_facts") < order.index("verify_authorization")
  assert order.index("verify_authorization") < order.index("consume")
  assert order.index("consume") < order.index("runtime")
  assert order.index("runtime") < order.index("provider_start")
  assert len(store.attached) == 1
  assert observed[0] is not None
  persisted = b"".join(path.read_bytes() for path in tmp_path.glob("*.jsonl"))
  assert CLAIM_TOKEN.encode() not in persisted
  assert WORK_TOKEN.encode() not in persisted


@pytest.mark.parametrize("refusal", ("claim", "subject"))
def test_server_claim_refusal_never_prepares_or_resolves_facts(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  refusal: str,
) -> None:
  import agent_gateway.server as server

  app, gate, store, order, _ = _server_app(tmp_path)
  claim_verifier = gate._claim_verifier
  assert isinstance(claim_verifier, _ClaimVerifier)
  if refusal == "claim":
    claim_verifier.error = CommercialClaimError("unknown_key")
    expected_code = "commercial_work_authority_invalid"
  else:
    claim_verifier.claim = replace(claim_verifier.claim, subject="user:202")
    expected_code = "commercial_work_subject_mismatch"

  def unexpected_prepare(*_args, **_kwargs):
    pytest.fail("a refused commercial claim must not resolve a driver model")

  monkeypatch.setattr(server, "prepare_session_driver_turn", unexpected_prepare)
  with TestClient(app) as client:
    token = _session_token(client)
    response = client.post(
      "/api/chat",
      headers=_chat_headers(token),
      json={
        "request_id": "request-1",
        "user_id": "101",
        "context": {"channel": "mcp"},
        "messages": [{"role": "user", "content": "hello"}],
      },
    )

  assert response.status_code == 403
  assert response.json()["error"] == expected_code
  if refusal == "claim":
    assert "unknown_key" in response.json()["message"]
  assert "resolve_facts" not in order
  assert "verify_authorization" not in order
  assert "runtime" not in order
  assert store.attached == []
  assert CLAIM_TOKEN not in response.text
  assert WORK_TOKEN not in response.text
  assert CLAIM_TOKEN not in caplog.text
  assert WORK_TOKEN not in caplog.text


def test_server_rejects_partial_or_replayed_authority_before_runtime(
  tmp_path: Path,
) -> None:
  app, _, store, order, _ = _server_app(tmp_path)
  with TestClient(app) as client:
    token = _session_token(client)
    partial = client.post(
      "/api/chat",
      headers={
        "Authorization": f"Bearer {token}",
        COMMERCIAL_CLAIM_HEADER: CLAIM_TOKEN,
      },
      json={
        "request_id": "request-1",
        "user_id": "101",
        "context": {"channel": "mcp"},
        "messages": [{"role": "user", "content": "hello"}],
      },
    )
    assert partial.status_code == 401
    assert partial.json()["error"] == "commercial_work_authority_required"
    assert "runtime" not in order

    store.error = WorkAuthorizationAlreadyAttached(_consumption_record())
    replay = client.post(
      "/api/chat",
      headers=_chat_headers(token),
      json={
        "request_id": "request-1",
        "user_id": "101",
        "context": {"channel": "mcp"},
        "messages": [{"role": "user", "content": "hello"}],
      },
    )
    assert replay.status_code == 409
    assert replay.json()["error"] == "commercial_work_authority_already_consumed"
    assert "runtime" not in order
    assert "provider_start" not in order


def test_server_admits_headerless_request_as_ordinary_turn_without_authority(
  tmp_path: Path,
) -> None:
  app, _, store, order, observed = _server_app(tmp_path)
  with TestClient(app) as client:
    token = _session_token(client)
    with client.stream(
      "POST",
      "/api/chat",
      headers={"Authorization": f"Bearer {token}"},
      json={
        "request_id": "request-1",
        "user_id": "101",
        "context": {"channel": "mcp"},
        "messages": [{"role": "user", "content": "hello"}],
      },
    ) as response:
      assert response.status_code == 200
      list(response.iter_lines())

  assert observed == [None]
  assert store.attached == []
  for stage in ("verify_claim", "resolve_facts", "verify_authorization", "consume"):
    assert stage not in order
  assert order.index("runtime") < order.index("provider_start")


def test_concurrent_requests_reserve_one_dispatch_before_consumption(
  tmp_path: Path,
) -> None:
  app, _, store, _, _ = _server_app(tmp_path, provider_delay=0.25)
  barrier = threading.Barrier(2)
  with TestClient(app) as client:
    token = _session_token(client)

    def dispatch(request_id: str, work_token: str) -> int:
      barrier.wait(timeout=2)
      response = client.post(
        "/api/chat",
        headers=_chat_headers(token, work_token),
        json={
          "request_id": request_id,
          "user_id": "101",
          "context": {"channel": "mcp"},
          "messages": [{"role": "user", "content": "hello"}],
        },
      )
      return response.status_code

    with ThreadPoolExecutor(max_workers=2) as executor:
      futures = (
        executor.submit(dispatch, "request-1", WORK_TOKEN),
        executor.submit(dispatch, "request-2", WORK_TOKEN_2),
      )
      statuses = sorted(future.result() for future in futures)

  assert statuses == [200, 409]
  assert len(store.attached) == 1


def _commercial_jwt(issuer: object) -> str:
  def segment(payload: dict[str, object]) -> str:
    return base64.urlsafe_b64encode(
      json.dumps(payload, separators=(",", ":")).encode()
    ).rstrip(b"=").decode()

  return f"{segment({'alg': 'EdDSA'})}.{segment({'iss': issuer})}.x"


@pytest.mark.parametrize(
  "body_changes",
  (
    {COMMERCIAL_CLAIM_HEADER: CLAIM_TOKEN},
    {"context": {"commercial_claim_token": CLAIM_TOKEN}},
    {
      "metadata": {
        "nested": {
          "opaque": _commercial_jwt("risk-module-commercial-work-control")
        }
      }
    },
  ),
)
def test_server_rejects_commercial_bearer_material_anywhere_in_body(
  tmp_path: Path,
  body_changes: dict[str, object],
) -> None:
  app, _, store, order, _ = _server_app(tmp_path)
  with TestClient(app) as client:
    token = _session_token(client)
    body: dict[str, object] = {
      "request_id": "request-1",
      "user_id": "101",
      "messages": [{"role": "user", "content": "hello"}],
    }
    body.update(body_changes)
    response = client.post(
      "/api/chat",
      headers=_chat_headers(token),
      json=body,
    )

  assert response.status_code == 422
  assert response.json()["error"] == "commercial_bearer_material_in_body"
  assert store.attached == []
  assert "runtime" not in order
  for value in _nested_string_values(body_changes):
    assert value not in response.text
  persisted = b"".join(path.read_bytes() for path in tmp_path.glob("*.jsonl"))
  assert CLAIM_TOKEN.encode() not in persisted
  assert WORK_TOKEN.encode() not in persisted


@pytest.mark.parametrize("issuer", ([], {"iss": 1}, None, 7, True))
def test_body_compact_string_with_non_string_issuer_is_ordinary_text(issuer: object) -> None:
  from agent_gateway.server_models import ChatRequest

  note = _commercial_jwt(issuer)

  request = ChatRequest.model_validate(
    {"messages": [{"role": "user", "content": "hello"}], "context": {"note": note}}
  )

  assert request.context == {"note": note}


@pytest.mark.parametrize(
  ("path", "payload", "secret_markers"),
  (
    (
      "/api/chat",
      {
        "api_key": "sk_fake_chat_secret",
        "session_token": "fake_session_secret",
        "nested": {"access_token": "fake_nested_secret"},
      },
      (
        "sk_fake_chat_secret",
        "fake_session_secret",
        "fake_nested_secret",
      ),
    ),
    (
      "/api/chat/init",
      [
        {
          "api_key": "sk_fake_init_secret",
          "anthropic_api_key": "sk_fake_provider_secret",
        }
      ],
      ("sk_fake_init_secret", "sk_fake_provider_secret"),
    ),
  ),
)
def test_request_validation_errors_never_echo_request_values(
  tmp_path: Path,
  path: str,
  payload: object,
  secret_markers: tuple[str, ...],
) -> None:
  app, _, _, order, _ = _server_app(tmp_path)

  with TestClient(app) as client:
    response = client.post(path, json=payload)

  assert response.status_code == 422
  detail = response.json()["detail"]
  assert detail
  assert all({"type", "loc", "msg"} <= set(error) for error in detail)
  assert all("input" not in error and "ctx" not in error for error in detail)
  assert all(marker not in response.text for marker in secret_markers)
  assert "runtime" not in order


def _nested_string_values(value: object) -> list[str]:
  if isinstance(value, str):
    return [value]
  if isinstance(value, dict):
    return [
      item
      for nested in value.values()
      for item in _nested_string_values(nested)
    ]
  if isinstance(value, list):
    return [item for nested in value for item in _nested_string_values(nested)]
  return []


def test_unconfigured_server_ignores_commercial_headers() -> None:
  runtime_calls: list[str] = []

  async def build_runtime(_session, request, _channel, _auth_manager, *, storage_root: Path | None = None):
    _ = storage_root
    runtime_calls.append("runtime")
    assert request.commercial_work_start is None
    return ChatRuntime(
      system_prompt="test",
      build_runner=lambda event_log, _sid, _started_at: _CompleteRunner(
        event_log,
        runtime_calls,
        0,
        request.capability_execution,
      ),
      capability_execution=request.capability_execution,
    )

  app = create_gateway_app(
    _gateway_config(build_chat_runtime=build_runtime)
  )
  with TestClient(app) as client:
    token = _session_token(client)
    response = client.post(
      "/api/chat",
      headers=_chat_headers(token),
      json={
        "request_id": "request-1",
        "user_id": "101",
        "context": {"channel": "mcp"},
        "messages": [{"role": "user", "content": "hello"}],
      },
    )
  assert response.status_code == 200, response.text
  assert runtime_calls == ["runtime", "provider_start"]


@pytest.mark.parametrize("live", [True, False])
def test_live_reservation_signed_request(live: bool) -> None:
  import hashlib
  import hmac
  import httpx
  from agent_gateway.commercial_authority_client import (
    HttpCommercialAuthorityClient, LIVE_RESERVATION_PATH,
  )
  secret = b"x" * 32
  reservation_id, workflow_run_id = UUID(int=9), UUID(int=6)

  def post(url, *, content, headers, timeout):
    assert url == "http://localhost" + LIVE_RESERVATION_PATH
    message = (
      f"POST\n{LIVE_RESERVATION_PATH}\n123\n"
      f"{headers['x-hank-request-nonce']}\n"
      f"{hashlib.sha256(content).hexdigest()}"
    ).encode()
    assert headers["x-hank-request-signature"] == (
      "v1=" + hmac.new(secret, message, hashlib.sha256).hexdigest()
    )
    assert json.loads(content) == {
      "environment": "dev", "authorization_id": str(UUID(int=4)),
      "workflow_run_id": str(workflow_run_id),
      "execution_context_id": str(UUID(int=5)),
      "reservation_id": str(reservation_id),
      "request_id": "request-1", "session_id": "session-1",
    }
    return httpx.Response(200, request=httpx.Request("POST", url), json={
      "environment": "dev", "reservation_id": str(reservation_id),
      "workflow_run_id": str(workflow_run_id), "live": live,
      "workflow_state": "started", "reservation_state": "reserved",
      "reason_code": None if live else "workflow_terminal",
      "usable_until": "2033-05-18T04:00:00+02:00" if live else None,
    })

  client = HttpCommercialAuthorityClient(
    base_url="http://localhost", environment="dev", key_id="test",
    secret=secret, clock=lambda: 123, post=post,
  )
  snapshot = client.load_live_reservation(
    authorization_id=UUID(int=4), workflow_run_id=workflow_run_id,
    execution_context_id=UUID(int=5), reservation_id=reservation_id,
    request_id="request-1", session_id="session-1",
  )
  assert snapshot.live is live
  if live:
    assert snapshot.usable_until is not None
    assert snapshot.usable_until.isoformat() == "2033-05-18T02:00:00+00:00"
  else:
    assert snapshot.reason_code == "workflow_terminal"


@pytest.mark.parametrize("patch", [
  {"extra": True}, {"environment": "prod"}, {"reservation_id": str(UUID(int=99))},
  {"workflow_run_id": str(UUID(int=99))}, {"live": 1},
  {"usable_until": None}, {"usable_until": "2033-05-18T02:00:00"},
  {"usable_until": "bad"}, {"reason_code": "workflow_terminal"},
  {"live": False, "reason_code": ""}, {"workflow_state": 1},
  {"workflow_state": "unknown"}, {"reservation_state": "unknown"},
  {"live": False, "reason_code": "reservation_overdrawn"},
])
def test_live_reservation_rejects_malformed_response(patch) -> None:
  import httpx
  from agent_gateway.commercial_authority_client import (
    HttpCommercialAuthorityClient, CommercialAuthorityProtocolError,
  )
  value = {
    "environment": "dev", "reservation_id": str(UUID(int=9)),
    "workflow_run_id": str(UUID(int=6)), "live": True,
    "workflow_state": "started", "reservation_state": "reserved",
    "reason_code": None, "usable_until": "2033-05-18T02:00:00Z",
  }
  value.update(patch)
  client = HttpCommercialAuthorityClient(
    base_url="http://localhost", environment="dev", key_id="test",
    secret=b"x" * 32,
    post=lambda url, **kwargs: httpx.Response(
      200, request=httpx.Request("POST", url), json=value,
    ),
  )
  with pytest.raises(CommercialAuthorityProtocolError):
    client.load_live_reservation(
      authorization_id=UUID(int=4), workflow_run_id=UUID(int=6),
      execution_context_id=UUID(int=5), reservation_id=UUID(int=9),
      request_id="request-1", session_id="session-1",
    )


def test_turn_authority_survives_cold_restart(tmp_path: Path) -> None:
  from datetime import datetime, timezone
  path = tmp_path / "authority.sqlite"
  now = datetime.fromtimestamp(1_950_000_000, timezone.utc)
  store = WorkAuthorizationConsumptionStore(path, clock=lambda: now)
  authorization = replace(
    _verified_authorization(), token_sha256="sha256:" + "a" * 64,
    reservation_id=UUID(int=9), primary_inference_observability="hank_metered",
    schema_version=4, credential_route="server_managed", credential_owner_kind="hank",
    credential_principal="service", reserved_spend_microusd=1_000_000,
  )
  record = store.attach_once(authorization)
  context = CommercialWorkStartContext(
    claim=_verified_claim(), authorization=authorization, consumption=record,
  )
  ref = store.bind_turn_authority(
    turn_id="turn-1", job_id="job-1", session_id="session-1", work_start=context,
  )
  assert ref is not None
  assert ref.usable_until == context.claim.usage_accept_until
  assert context.spend_ledger is not None
  context.spend_ledger.record_usd(0.75)
  context.spend_ledger.flush_persisted_spend()
  store = WorkAuthorizationConsumptionStore(path, clock=lambda: now)
  assert store.get_start_billing_mode(scope_kind="turn", scope_id="turn-1") == "metered"
  loaded = store.get_turn_authority("turn-1")
  assert loaded is not None
  assert loaded[0] == ref
  assert loaded[1].claim == context.claim
  assert loaded[1].authorization == authorization
  assert loaded[1].consumption == record
  assert loaded[1].spend_ledger is not None
  assert loaded[1].spend_ledger.spent_microusd == 750_000
  assert not loaded[1].spend_ledger.reached()
  loaded[1].spend_ledger.record_usd(0.25)
  loaded[1].spend_ledger.flush_persisted_spend()
  assert loaded[1].spend_ledger.reached()
  store.update_turn_usable_until(turn_id="turn-1", usable_until=2_000_000_200)
  store = WorkAuthorizationConsumptionStore(path, clock=lambda: now)
  latest = store.get_turn_authority("turn-1")
  assert latest is not None
  assert latest[0].usable_until == 2_000_000_200
  assert latest[1].usable_until == 2_000_000_200
  assert store.get_turn_authority("missing") is None
  assert store.get_turn_authority_by_runner("missing") is None
  assert store.bind_turn_authority(
    turn_id="byok", job_id=None, session_id="session-1",
    work_start=replace(context, authorization=replace(authorization, billing_mode="byok", reservation_id=None)),
  ) is None


@pytest.mark.parametrize("now, refused", [(99.9, False), (100, True), (101, True)])
def test_usage_producer_enforces_reservation_deadline(now, refused) -> None:
  from agent_gateway.commercial_usage import CommercialUsageProducer
  from hank_contracts.usage import CommercialUsageCircuitOpen
  context = CommercialWorkStartContext(
    claim=_verified_claim(), authorization=_verified_authorization(),
    consumption=_consumption_record(), usable_until=100,
  )
  producer = CommercialUsageProducer(
    enabled=True, claim=None, lineage=None, sink=lambda events: "outbox",
    work_start=context, clock=lambda: now,
  )
  if refused:
    with pytest.raises(CommercialUsageCircuitOpen, match="commercial_reservation_window_expired"):
      producer.assert_work_allowed("metered")
  else:
    producer.assert_work_allowed("metered")


def test_turn_authority_runner_lookup_and_binding_update(tmp_path: Path) -> None:
  from datetime import datetime, timezone
  times = iter(
    datetime.fromtimestamp(1_950_000_000 + offset, timezone.utc)
    for offset in range(20)
  )
  store = WorkAuthorizationConsumptionStore(
    tmp_path / "authority.sqlite", clock=lambda: next(times),
  )
  authorization = replace(
    _verified_authorization(), schema_version=3, billing_mode="metered",
    credential_principal="service", token_sha256="sha256:" + "b" * 64,
    reservation_id=UUID(int=9), reserved_spend_microusd=100_000,
    primary_inference_observability="hank_metered",
  )
  context = CommercialWorkStartContext(
    claim=_verified_claim(), authorization=authorization,
    consumption=store.attach_once(authorization),
  )
  store.bind_turn_authority(
    turn_id="first", job_id="job", session_id="session-1", work_start=context,
  )
  store.bind_turn_authority(
    turn_id="second", job_id="job", session_id="session-1", work_start=context,
    owner_runner_id="runner-second",
  )
  latest = store.get_turn_authority_by_runner("runner-second")
  assert latest is not None and latest[0].turn_id == "second"
  assert store.get_start_billing_mode(scope_kind="turn", scope_id="second") == "metered"
  assert store.get_start_billing_mode(scope_kind="runner", scope_id="runner-second") == "metered"
  context.update_usable_until(2_000_000_300)
  rebound = store.bind_turn_authority(
    turn_id="first", job_id="other-job", session_id="session-1", work_start=context,
    owner_runner_id="runner-first",
  )
  assert rebound is not None and rebound.job_id == "other-job"
  assert rebound.usable_until == 2_000_000_300
  latest = store.get_turn_authority_by_runner("runner-first")
  assert latest is not None and latest[0] == rebound
  store.bind_turn_runner(turn_id="first", owner_runner_id="runner-next")
  assert store.get_start_billing_mode(scope_kind="runner", scope_id="runner-next") == "metered"
  assert store.get_start_billing_mode(scope_kind="runner", scope_id="runner-first") == "metered"
  assert store.get_turn_authority_by_runner("runner-first") is None
  latest = store.get_turn_authority_by_runner("runner-next")
  assert latest is not None and latest[0].turn_id == "first"


def test_turn_authority_rebind_rejects_different_authorization(tmp_path):
  from datetime import datetime, timezone
  store = WorkAuthorizationConsumptionStore(
    tmp_path / "authority.sqlite",
    clock=lambda: datetime.fromtimestamp(1_950_000_000, timezone.utc),
  )
  authorization = replace(
    _verified_authorization(), schema_version=3, billing_mode="metered",
    credential_principal="service", token_sha256="sha256:" + "c" * 64,
    reservation_id=UUID(int=9), reserved_spend_microusd=100_000,
    primary_inference_observability="hank_metered",
  )
  context = CommercialWorkStartContext(
    claim=_verified_claim(), authorization=authorization,
    consumption=store.attach_once(authorization),
  )
  store.bind_turn_authority(turn_id="turn", job_id=None, session_id="session-1", work_start=context)
  with pytest.raises(WorkAuthorizationConsumptionConflict, match="different work authorization"):
    store.bind_turn_authority(
      turn_id="turn", job_id=None, session_id="session-1",
      work_start=replace(context, authorization=replace(authorization, authorization_id=UUID(int=99))),
    )


@pytest.mark.parametrize("scope_kind", ["turn", "runner", "autonomous_run"])
@pytest.mark.parametrize("billing_mode", ["unmetered", "byok", "metered"])
def test_start_billing_mode_is_durable_idempotent_and_immutable(tmp_path, scope_kind, billing_mode):
  path = tmp_path / "authority.sqlite"
  store = WorkAuthorizationConsumptionStore(path)
  assert store.get_start_billing_mode(scope_kind=scope_kind, scope_id="start-1") is None
  store.record_start_billing_mode(
    scope_kind=scope_kind, scope_id="start-1", billing_mode=billing_mode, session_id="session-1",
  )
  store.record_start_billing_mode(
    scope_kind=scope_kind, scope_id="start-1", billing_mode=billing_mode, session_id="other-session",
  )
  reopened = WorkAuthorizationConsumptionStore(path)
  assert reopened.get_start_billing_mode(scope_kind=scope_kind, scope_id="start-1") == billing_mode
  different_mode = "byok" if billing_mode != "byok" else "metered"
  with pytest.raises(WorkAuthorizationConsumptionConflict, match=f"start billing_mode conflict for {scope_kind}:start-1"):
    reopened.record_start_billing_mode(
      scope_kind=scope_kind, scope_id="start-1", billing_mode=different_mode,
    )
  assert reopened.get_start_billing_mode(scope_kind=scope_kind, scope_id="start-1") == billing_mode


@pytest.mark.parametrize("scope_kind, scope_id", [
  ("unknown", "start-1"), ("turn", ""), ("turn", " "), ("runner", 123),
])
def test_start_billing_mode_rejects_invalid_scope(tmp_path, scope_kind, scope_id):
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  with pytest.raises(ValueError):
    store.record_start_billing_mode(
      scope_kind=scope_kind, scope_id=scope_id, billing_mode="metered",
    )
  with pytest.raises(ValueError):
    store.get_start_billing_mode(scope_kind=scope_kind, scope_id=scope_id)


def test_start_billing_mode_rejects_invalid_and_corrupt_modes(tmp_path):
  path = tmp_path / "authority.sqlite"
  store = WorkAuthorizationConsumptionStore(path)
  invalid_mode: Any = "unknown"
  with pytest.raises(ValueError, match="start billing_mode is invalid"):
    store.record_start_billing_mode(
      scope_kind="turn", scope_id="turn-1", billing_mode=invalid_mode,
    )
  store.record_start_billing_mode(
    scope_kind="turn", scope_id="turn-1", billing_mode="metered",
  )
  with sqlite3.connect(path) as connection:
    connection.execute("PRAGMA ignore_check_constraints=ON")
    connection.execute(
      "UPDATE commercial_run_start_facts SET billing_mode = 'unknown' WHERE scope_id = ?",
      ("turn-1",),
    )
  with pytest.raises(WorkAuthorizationConsumptionError, match="stored start billing_mode is invalid"):
    store.get_start_billing_mode(scope_kind="turn", scope_id="turn-1")


@pytest.mark.parametrize("conflicting_scope", ["turn", "runner"])
def test_turn_authority_binding_rolls_back_conflicting_start_fact(tmp_path, conflicting_scope):
  from datetime import datetime, timezone
  store = WorkAuthorizationConsumptionStore(
    tmp_path / "authority.sqlite",
    clock=lambda: datetime.fromtimestamp(1_950_000_000, timezone.utc),
  )
  authorization = replace(
    _verified_authorization(), schema_version=3,
    credential_principal="service", token_sha256="sha256:" + "d" * 64,
    reservation_id=UUID(int=9), reserved_spend_microusd=100_000,
    primary_inference_observability="hank_metered",
  )
  context = CommercialWorkStartContext(
    claim=_verified_claim(), authorization=authorization,
    consumption=store.attach_once(authorization),
  )
  store.record_start_billing_mode(
    scope_kind=conflicting_scope, scope_id="start-1", billing_mode="unmetered",
  )
  with pytest.raises(WorkAuthorizationConsumptionConflict, match="start billing_mode conflict"):
    store.bind_turn_authority(
      turn_id="start-1", owner_runner_id="start-1", job_id=None,
      session_id="session-1", work_start=context,
    )
  assert store.get_turn_authority("start-1") is None
  other_scope = "runner" if conflicting_scope == "turn" else "turn"
  assert store.get_start_billing_mode(scope_kind=other_scope, scope_id="start-1") is None
  assert store.get_start_billing_mode(scope_kind=conflicting_scope, scope_id="start-1") == "unmetered"
  store.bind_turn_authority(
    turn_id="metered-turn", owner_runner_id="metered-runner", job_id=None,
    session_id="session-1", work_start=context,
  )
  store.record_start_billing_mode(
    scope_kind="runner", scope_id="observation-runner", billing_mode="unmetered",
  )
  with pytest.raises(WorkAuthorizationConsumptionConflict, match="start billing_mode conflict"):
    store.bind_turn_runner(turn_id="metered-turn", owner_runner_id="observation-runner")
  assert store.get_turn_authority_by_runner("metered-runner") is not None
  assert store.get_turn_authority_by_runner("observation-runner") is None


@pytest.mark.parametrize("patch", [
  {"approval_id": None}, {"approval_id": True}, {"reason_code": True},
  {"reason_code": "unknown"}, {"message": 12}, {"message": " "},
  {"workflow_state": "unknown"}, {"next_call": []},
])
def test_commercial_refusal_event_rejects_malformed_fields(patch):
  from agent_gateway.events import event_from_dict
  payload = {
    "type": "commercial_reauthorization_refused", "approval_id": "approval-1",
    "reason_code": "reservation_window_expired", "message": "Hold expired.",
    "workflow_state": "started", "next_call": None,
  }
  payload.update(patch)
  with pytest.raises(ValueError):
    event_from_dict(payload)


def test_spend_persistence_is_deferred_until_explicit_flush() -> None:
  from hank_contracts.commercial_work import WorkStartSpendLedger

  persisted: list[int] = []
  ledger = WorkStartSpendLedger(authorization_id=UUID(int=4), reserved_spend_microusd=1_000_000)
  ledger.attach_spend_persister(persisted.append)
  ledger.record_usd("0.25")
  ledger.record_usd("0.50")
  assert persisted == []
  assert ledger.spent_microusd == 750_000
  ledger.flush_persisted_spend()
  assert persisted == [750_000]


def _pre_start_sources(tmp_path: Path, cutoff: datetime) -> tuple[Path, Path, Path]:
  approvals = tmp_path / "approvals.sqlite3"
  autonomous = tmp_path / "autonomous-runs.sqlite3"
  sessions = tmp_path / "sessions"
  sessions.mkdir()
  with sqlite3.connect(approvals) as connection:
    connection.execute("CREATE TABLE approval_root_turns (turn_id TEXT, job_id TEXT, created_at TEXT)")
    connection.executemany("INSERT INTO approval_root_turns VALUES (?, ?, ?)", [
      ("old-turn", "old-session", (cutoff - timedelta(seconds=1)).isoformat()),
      ("at-turn", "new-session", cutoff.isoformat()),
      ("new-turn", "new-session", (cutoff + timedelta(seconds=1)).isoformat()),
    ])
  with sqlite3.connect(autonomous) as connection:
    connection.execute("CREATE TABLE autonomous_runs (control_run_id TEXT, task_id TEXT, payload TEXT, created_at REAL)")
    connection.executemany("INSERT INTO autonomous_runs VALUES (?, ?, ?, ?)", [
      ("old-run", "old-runner", '{"session_id": "old-session"}', cutoff.timestamp() - 1),
      ("at-run", "at-runner", "{}", cutoff.timestamp()),
      ("new-run", "new-runner", "{}", cutoff.timestamp() + 1),
    ])
  from agent_gateway.agent_session_log import AgentSessionLog
  from agent_gateway.runner_session_events import build_attach_event, durable_event_payload
  from agent_gateway.runner_background_tasks import task_correlation_payload, task_registered_event_payload
  from types import SimpleNamespace

  log = AgentSessionLog(sessions / "agent" / "session-1.jsonl")
  log.append_sync(build_attach_event(
    gateway_session_id="old-session", started_at=cutoff.timestamp() - 1,
    client_kind="test", hostname="test", user_id="user", channel="test",
    api_key_hash=None, caller_kind=None,
  ))
  for runner_id, started_at in [
    ("attached-runner", cutoff.timestamp() - 1),
    ("at-attached", cutoff.timestamp()),
    ("new-attached", cutoff.timestamp() + 1),
  ]:
    log.append_sync(durable_event_payload(build_attach_event(
      gateway_session_id="old-session", started_at=started_at,
      client_kind="test", hostname="test", user_id="user", channel="test",
      api_key_hash=None, caller_kind=None,
    ), runner_id=runner_id, role="root", sub_agent_id=None, product_id=None))
  entry = SimpleNamespace(
    task_id="child-task", metadata={}, capability_bind_receipt={"model": "test"},
    original_task_id=None, task_type="background", started_at=cutoff.timestamp() - 1,
  )
  log.append_sync(task_registered_event_payload(
    entry, correlation_payload=task_correlation_payload(entry, runner_id="child-runner", role="root"),
    agent_name=None, parent_session_id="old-session",
  ))
  return approvals, autonomous, sessions


def test_pre_start_backfill_stamps_only_pre_cutoff_admissions_once(tmp_path: Path) -> None:
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  approvals, autonomous, sessions = _pre_start_sources(tmp_path, cutoff)
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  store.record_start_billing_mode(scope_kind="runner", scope_id="attached-runner", billing_mode="unmetered")
  assert store.get_pre_start_fact_backfill() is None
  record = store.backfill_pre_deploy_unmetered_start_facts(
    risk_metered_authorizations=0,
    cutoff_at=cutoff, approval_db_paths=[approvals, approvals, tmp_path / "missing.sqlite"],
    autonomous_run_db_paths=[autonomous], session_log_roots=[sessions, tmp_path / "missing"],
  )
  assert record.basis == "pre_start_fact_backfill"
  assert record.risk_no_issuer_record_sha == "eaeb74158"
  assert record.cutoff_at == cutoff.isoformat()
  assert record.cutoff_epoch == cutoff.timestamp()
  assert record.risk_metered_authorizations == 0
  assert (record.backfilled_turns, record.backfilled_runners, record.backfilled_autonomous_runs) == (1, 2, 1)
  reopened = WorkAuthorizationConsumptionStore(store.path)
  assert reopened.get_pre_start_fact_backfill() == record
  backfilled_scopes: list[tuple[Literal["turn", "runner", "autonomous_run"], str]] = [
    ("turn", "old-turn"), ("runner", "old-runner"),
    ("runner", "child-runner"), ("autonomous_run", "old-run"),
  ]
  for kind, scope_id in backfilled_scopes:
    assert reopened.get_start_fact_record(scope_kind=kind, scope_id=scope_id) == (
      "unmetered", "pre_start_fact_backfill", cutoff.isoformat(),
    )
  assert reopened.get_start_fact_record(scope_kind="runner", scope_id="attached-runner") == (
    "unmetered", "runtime_start", None,
  )
  excluded_scopes: list[tuple[Literal["turn", "runner", "autonomous_run"], str]] = [
    ("turn", "at-turn"), ("turn", "new-turn"), ("runner", "at-runner"),
    ("runner", "new-runner"), ("runner", "at-attached"), ("runner", "new-attached"),
    ("runner", "invalid-time"), ("autonomous_run", "at-run"), ("autonomous_run", "new-run"),
  ]
  for kind, scope_id in excluded_scopes:
    assert reopened.get_start_billing_mode(scope_kind=kind, scope_id=scope_id) is None
  with pytest.raises(WorkAuthorizationConsumptionConflict, match="already been recorded"):
    reopened.backfill_pre_deploy_unmetered_start_facts(cutoff_at=cutoff, risk_metered_authorizations=0)
  assert reopened.get_pre_start_fact_backfill() == record


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("layout", ["v1", "v2"])
def test_pre_start_reads_real_controller_envelopes_and_segments(tmp_path, monkeypatch, rotated, layout):
  from agent_gateway.agent_session_log import AgentSessionLog
  monkeypatch.setenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", "1" if rotated else "67108864")
  sessions = tmp_path / "sessions"
  sessions.mkdir(mode=0o700)
  prepared = None
  if layout == "v2":
    from agent_gateway.agent_session_log_layout import prepare_autonomous_session_log
    prepared = prepare_autonomous_session_log(
      base_dir=sessions, layout="v2", tenant="hank", owner="test",
      workload_profile="analyst", provider="openai", provider_session_epoch="test",
      now_iso=lambda: datetime.now(timezone.utc).isoformat(),
    )
    assert prepared.authority.active_path is not None
    path = Path(prepared.authority.active_path)
  else:
    path = sessions / "agent" / "controller.jsonl"
  log = AgentSessionLog(path)
  cutoff = datetime.now(timezone.utc) + timedelta(days=1)
  log.append_sync({"type": "task_registered", "task_type": "controller", "runner_id": "controller"})
  log.append_sync({"type": "task_registered", "task_type": "controller", "runner_id": "second"})
  if prepared is not None:
    prepared.close()
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  record = store.backfill_pre_deploy_unmetered_start_facts(
    cutoff_at=cutoff, session_log_roots=[sessions], risk_metered_authorizations=0,
  )
  assert record.backfilled_runners == 2
  assert store.get_start_billing_mode(scope_kind="runner", scope_id="controller") == "unmetered"


@pytest.mark.parametrize("corruption", [
  "flat", "truncated", "timestamp", "owner_runner_id", "parent_session_id",
  "session_id", "metadata", "controller_runner", "envelope_timestamp",
])
def test_pre_start_rejects_malformed_sources_without_recording(tmp_path, corruption):
  from agent_gateway.agent_session_log import AgentSessionLog
  cutoff = datetime.now(timezone.utc) + timedelta(days=1)
  approvals, autonomous, sessions = _pre_start_sources(tmp_path, cutoff)
  path = sessions / "agent" / "bad.jsonl"
  if corruption == "session_id":
    with sqlite3.connect(autonomous) as connection:
      connection.execute("UPDATE autonomous_runs SET payload = ?", ('{"session_id": ""}',))
  elif corruption in {"flat", "truncated", "envelope_timestamp"}:
    path.write_text({
      "flat": '{"type": "task_registered", "owner_runner_id": "bad"}\n',
      "truncated": '{"seq":',
      "envelope_timestamp": '{"seq": 1, "timestamp": true, "event": {"type": "other"}}\n',
    }[corruption], encoding="utf-8")
  else:
    event = {
      "type": "task_registered", "owner_runner_id": "bad-runner",
      "parent_session_id": "session", "started_at": cutoff.timestamp() - 1,
    }
    if corruption == "timestamp":
      event["started_at"] = "malformed"
    elif corruption == "metadata":
      event.pop("owner_runner_id")
      event["metadata"] = []
    elif corruption == "controller_runner":
      event.update(task_type="controller", runner_id="")
    else:
      event[corruption] = ""
      event["metadata"] = {"owner_runner_id": "must-not-fallback"}
    AgentSessionLog(path).append_sync(event)
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  with pytest.raises(WorkAuthorizationConsumptionError):
    store.backfill_pre_deploy_unmetered_start_facts(
      cutoff_at=cutoff, risk_metered_authorizations=0,
      approval_db_paths=[approvals], autonomous_run_db_paths=[autonomous],
      session_log_roots=[sessions],
    )
  with sqlite3.connect(store.path) as connection:
    assert connection.execute("SELECT COUNT(*) FROM commercial_run_start_facts").fetchone()[0] == 0
    assert connection.execute("SELECT COUNT(*) FROM commercial_pre_start_fact_backfills").fetchone()[0] == 0

@pytest.mark.parametrize("table, column, value", [
  ("approval_root_turns", "turn_id", ""),
  ("approval_root_turns", "job_id", " "),
  ("approval_root_turns", "created_at", "bad"),
  ("autonomous_runs", "control_run_id", ""),
  ("autonomous_runs", "task_id", " "),
  ("autonomous_runs", "created_at", "bad"),
  ("autonomous_runs", "payload", "[]"),
  ("autonomous_runs", "payload", "{"),
  ("autonomous_runs", "payload", '{"session_id": false}'),
])
def test_pre_start_rejects_malformed_database_rows_atomically(tmp_path, table, column, value):
  cutoff = datetime.now(timezone.utc) + timedelta(days=1)
  approvals, autonomous, sessions = _pre_start_sources(tmp_path, cutoff)
  path = approvals if table == "approval_root_turns" else autonomous
  with sqlite3.connect(path) as connection:
    connection.execute(f"UPDATE {table} SET {column} = ?", (value,))
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  with pytest.raises(WorkAuthorizationConsumptionError, match=table):
    store.backfill_pre_deploy_unmetered_start_facts(
      cutoff_at=cutoff, risk_metered_authorizations=0, approval_db_paths=[approvals],
      autonomous_run_db_paths=[autonomous], session_log_roots=[sessions],
    )
  with sqlite3.connect(store.path) as connection:
    assert connection.execute("SELECT COUNT(*) FROM commercial_run_start_facts").fetchone()[0] == 0
    assert connection.execute("SELECT COUNT(*) FROM commercial_pre_start_fact_backfills").fetchone()[0] == 0



@pytest.mark.parametrize("source", ["binding", "consumption", "start_fact"])
@pytest.mark.parametrize("date_source", ["issued", "recorded"])
def test_pre_start_backfill_refuses_pre_cutoff_metered_evidence_atomically(tmp_path, source, date_source):
  cutoff = datetime.fromtimestamp(1_950_000_000, timezone.utc)
  now = cutoff if date_source == "recorded" else cutoff + timedelta(seconds=10)
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite", clock=lambda: now)
  if source == "start_fact":
    store.record_start_billing_mode(scope_kind="runner", scope_id="metered", billing_mode="metered")
    # Start facts have only their recorded date, not an issuance date.
    if date_source == "issued":
      with sqlite3.connect(store.path) as connection:
        connection.execute("UPDATE commercial_run_start_facts SET recorded_at = ?", (cutoff.isoformat(),))
  else:
    authorization = replace(
      _verified_authorization(), schema_version=3, credential_principal="service",
      token_sha256="sha256:" + "a" * 64, reservation_id=UUID(int=9),
      reserved_spend_microusd=100_000, primary_inference_observability="hank_metered",
      issued_at=int(cutoff.timestamp()) if date_source == "issued" else int(cutoff.timestamp()) - 1,
    )
    context = CommercialWorkStartContext(
      claim=_verified_claim(), authorization=authorization, consumption=store.attach_once(authorization),
    )
    if source == "binding":
      store.bind_turn_authority(turn_id="metered-turn", job_id=None, session_id="session-1", work_start=context)
  approvals, autonomous, sessions = _pre_start_sources(tmp_path, cutoff)
  with pytest.raises(WorkAuthorizationConsumptionConflict, match="dated before cutoff"):
    store.backfill_pre_deploy_unmetered_start_facts(
      risk_metered_authorizations=0,
      cutoff_at=cutoff, approval_db_paths=[approvals],
      autonomous_run_db_paths=[autonomous], session_log_roots=[sessions],
    )
  assert store.get_pre_start_fact_backfill() is None
  with sqlite3.connect(store.path) as connection:
    assert connection.execute("SELECT COUNT(*) FROM commercial_run_start_facts WHERE billing_mode='unmetered'").fetchone()[0] == 0


def test_pre_start_backfill_conflicting_candidate_rolls_back_all_rows(tmp_path: Path) -> None:
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  approvals, autonomous, sessions = _pre_start_sources(tmp_path, cutoff)
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  store.record_start_billing_mode(scope_kind="runner", scope_id="child-runner", billing_mode="byok")
  with pytest.raises(WorkAuthorizationConsumptionConflict, match="billing_mode conflict"):
    store.backfill_pre_deploy_unmetered_start_facts(
      risk_metered_authorizations=0,
      cutoff_at=cutoff, approval_db_paths=[approvals],
      autonomous_run_db_paths=[autonomous], session_log_roots=[sessions],
    )
  assert store.get_pre_start_fact_backfill() is None
  assert store.get_start_billing_mode(scope_kind="turn", scope_id="old-turn") is None
  assert store.get_start_billing_mode(scope_kind="runner", scope_id="child-runner") == "byok"




@pytest.mark.parametrize("field, value", [
  ("basis", "runtime_start"), ("risk_no_issuer_record_sha", " "),
  ("cutoff_at", "2026-11-11"), ("cutoff_epoch", 0),
  ("recorded_at", "invalid"), ("backfilled_turns", -1),
  ("backfilled_runners", 1.5), ("backfilled_autonomous_runs", -1),
])
def test_pre_start_backfill_reader_rejects_corrupt_records_without_writing(tmp_path, field, value):
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  store.backfill_pre_deploy_unmetered_start_facts(cutoff_at=datetime(2026, 11, 11, tzinfo=timezone.utc), risk_metered_authorizations=0)
  with sqlite3.connect(store.path) as connection:
    connection.execute("PRAGMA ignore_check_constraints=ON")
    connection.execute(f"UPDATE commercial_pre_start_fact_backfills SET {field} = ?", (value,))
    before = connection.execute("SELECT * FROM commercial_pre_start_fact_backfills").fetchall()
  with pytest.raises(WorkAuthorizationConsumptionError, match="stored pre-start fact backfill is invalid"):
    store.get_pre_start_fact_backfill()
  with sqlite3.connect(store.path) as connection:
    assert connection.execute("SELECT * FROM commercial_pre_start_fact_backfills").fetchall() == before


@pytest.mark.parametrize("cutoff, sha", [
  (datetime(2026, 11, 11), "eaeb74158"),
  (datetime(2026, 11, 11, tzinfo=timezone.utc), ""),
  (datetime(2026, 11, 11, tzinfo=timezone.utc), " "),
])
def test_pre_start_backfill_validates_deploy_inputs(tmp_path, cutoff, sha):
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  with pytest.raises(ValueError):
    store.backfill_pre_deploy_unmetered_start_facts(cutoff_at=cutoff, risk_no_issuer_record_sha=sha, risk_metered_authorizations=0)
  assert store.get_pre_start_fact_backfill() is None


@pytest.mark.parametrize("layout", ["gateway", "root", "desk", "user"])
def test_pre_start_discovery_covers_deployed_store_layouts(tmp_path, layout, monkeypatch):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  approvals, autonomous, sessions = _pre_start_sources(tmp_path, cutoff)
  target = {
    "gateway": tmp_path / "data/gateway", "root": tmp_path / "data",
    "desk": tmp_path / "data/gateway/desks/101",
    "user": tmp_path / "data/users/101/gateway",
  }[layout]
  target.mkdir(parents=True)
  approvals.rename(target / approvals.name)
  run_target = tmp_path / "data/autonomous" if layout == "root" else target
  run_target.mkdir(parents=True, exist_ok=True)
  autonomous.rename(run_target / autonomous.name)
  session_target = tmp_path / "data/sessions" if layout == "desk" else target / "sessions"
  sessions.rename(session_target)
  record = discover_and_backfill_pre_start_facts(data_dir=tmp_path / "data", cutoff_at=cutoff, risk_metered_authorizations=0)
  assert (record.backfilled_turns, record.backfilled_runners, record.backfilled_autonomous_runs) == (1, 3, 1)


def test_pre_start_cli_if_absent_preserves_first_record_and_ignores_new_candidates(tmp_path, capsys, monkeypatch):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  data = tmp_path / "data"
  data.mkdir()
  _pre_start_sources(data, cutoff)
  db = tmp_path / "configured.sqlite"
  args = ["backfill-pre-start-facts", "--data-dir", str(data), "--db", str(db), "--if-absent"]
  assert backfill_main([*args, "--cutoff", cutoff.isoformat(), "--risk-metered-authorizations", "0"]) == 0
  first = json.loads(capsys.readouterr().out)
  assert first["status"] == "recorded"
  store = WorkAuthorizationConsumptionStore(db)
  before = store.get_pre_start_fact_backfill()
  with sqlite3.connect(data / "approvals.sqlite3") as connection:
    connection.execute("INSERT INTO approval_root_turns VALUES ('later-discovered', 'session-1', ?)", ((cutoff - timedelta(seconds=1)).isoformat(),))
  assert backfill_main([*args, "--cutoff", (cutoff + timedelta(days=1)).isoformat()]) == 0
  assert json.loads(capsys.readouterr().out) == {"status": "already_recorded", "cutoff_at": cutoff.isoformat()}
  assert store.get_pre_start_fact_backfill() == before
  assert store.get_start_billing_mode(scope_kind="turn", scope_id="later-discovered") is None
  assert discover_and_backfill_pre_start_facts(data_dir=data, db=db, if_absent=True) == before


def test_pre_start_backfill_allows_only_post_cutoff_metered_evidence(tmp_path: Path) -> None:
  cutoff = datetime.fromtimestamp(1_950_000_000, timezone.utc)
  now = cutoff + timedelta(seconds=10)
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite", clock=lambda: now)
  authorization = replace(
    _verified_authorization(), schema_version=3, credential_principal="service",
    token_sha256="sha256:" + "b" * 64, reservation_id=UUID(int=9),
    reserved_spend_microusd=100_000, primary_inference_observability="hank_metered",
    issued_at=int(now.timestamp()) - 1,
  )
  context = CommercialWorkStartContext(
    claim=_verified_claim(), authorization=authorization, consumption=store.attach_once(authorization),
  )
  store.bind_turn_authority(
    turn_id="post-cutoff-metered", job_id=None, session_id="session-1", work_start=context,
  )
  approvals, autonomous, sessions = _pre_start_sources(tmp_path, cutoff)
  record = store.backfill_pre_deploy_unmetered_start_facts(
    risk_metered_authorizations=0,
    cutoff_at=cutoff, approval_db_paths=[approvals],
    autonomous_run_db_paths=[autonomous], session_log_roots=[sessions],
  )
  assert record.backfilled_turns == 1
  assert store.get_start_billing_mode(scope_kind="turn", scope_id="post-cutoff-metered") == "metered"


def _clear_backfill_environment(monkeypatch) -> None:
  monkeypatch.setenv("COMMERCIAL_GATEWAY_ENABLED", "true")
  monkeypatch.delenv("HANK_PLACEMENT_OWNER", raising=False)
  for name in (
    "COMMERCIAL_STATE_DIR", "COMMERCIAL_WORK_AUTHORIZATION_DB_PATH",
    "GATEWAY_APPROVAL_DB_PATH", "AGENT_GATEWAY_AUTONOMOUS_LOG_DIR",
    "GATEWAY_LOG_DIR", "AGENTS_MCP_LOG_DIR",
    "AGENT_SESSION_LOG_BASE_DIR", "AGENT_SESSION_LOG_DIR",
  ):
    monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("configured", [False, True])
def test_pre_start_cli_uses_runtime_owned_commercial_state_path(tmp_path, monkeypatch, capsys, configured):
  _clear_backfill_environment(monkeypatch)
  data = tmp_path / "data"
  state = tmp_path / "shared-commercial" if configured else data / "commercial"
  if configured:
    monkeypatch.setenv("COMMERCIAL_STATE_DIR", f"  {state}  ")
  # This obsolete override is not read by the runtime and must not divert deploy.
  obsolete = tmp_path / "wrong-ledger.sqlite3"
  monkeypatch.setenv("COMMERCIAL_WORK_AUTHORIZATION_DB_PATH", str(obsolete))
  assert backfill_main([
    "backfill-pre-start-facts", "--data-dir", str(data),
    "--cutoff", "2026-11-11T00:00:00+00:00", "--if-absent",
    "--risk-metered-authorizations", "0",
  ]) == 0
  assert json.loads(capsys.readouterr().out)["status"] == "recorded"
  assert (state / "commercial-work-authorizations.sqlite3").is_file()
  assert not obsolete.exists()
  assert not (data / "gateway/commercial-work-authorizations.sqlite3").exists()
  assert backfill_main(["backfill-pre-start-facts", "--data-dir", str(data), "--if-absent"]) == 0
  assert json.loads(capsys.readouterr().out)["status"] == "already_recorded"


def test_pre_start_discovery_includes_configured_production_admission_stores(tmp_path, monkeypatch):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  sources = tmp_path / "external"
  sources.mkdir()
  approvals, autonomous, sessions = _pre_start_sources(sources, cutoff)
  log_root = sources / "logs"
  autonomous_dir = log_root / "autonomous"
  autonomous_dir.mkdir(parents=True)
  autonomous.rename(autonomous_dir / autonomous.name)
  monkeypatch.setenv("COMMERCIAL_STATE_DIR", str(tmp_path / "shared-commercial"))
  monkeypatch.setenv("GATEWAY_APPROVAL_DB_PATH", str(approvals))
  monkeypatch.setenv("GATEWAY_LOG_DIR", str(log_root))
  monkeypatch.setenv("AGENT_SESSION_LOG_BASE_DIR", str(sessions))
  record = discover_and_backfill_pre_start_facts(data_dir=tmp_path / "data", cutoff_at=cutoff, risk_metered_authorizations=0)
  assert (record.backfilled_turns, record.backfilled_runners, record.backfilled_autonomous_runs) == (1, 3, 1)
  store = WorkAuthorizationConsumptionStore(tmp_path / "shared-commercial/commercial-work-authorizations.sqlite3")
  assert store.get_pre_start_fact_backfill() == record


@pytest.mark.parametrize("count", [None, True, False, "0", 0.0, 1, -1])
def test_pre_start_risk_count_refuses_before_writing(tmp_path, count):
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  error = WorkAuthorizationConsumptionConflict if type(count) is int else WorkAuthorizationConsumptionError
  with pytest.raises(error):
    store.backfill_pre_deploy_unmetered_start_facts(
      cutoff_at=datetime(2026, 11, 11, tzinfo=timezone.utc),
      risk_metered_authorizations=count,
    )
  assert store.get_pre_start_fact_backfill() is None
  with sqlite3.connect(store.path) as connection:
    assert connection.execute("SELECT COUNT(*) FROM commercial_run_start_facts").fetchone()[0] == 0


@pytest.mark.parametrize("if_absent", [False, True])
@pytest.mark.parametrize("count", [None, 1])
def test_pre_start_discovery_requires_zero_risk_count(tmp_path, monkeypatch, count, if_absent):
  _clear_backfill_environment(monkeypatch)
  db = tmp_path / "authority.sqlite"
  with pytest.raises(WorkAuthorizationConsumptionError):
    discover_and_backfill_pre_start_facts(
      data_dir=tmp_path, db=db, risk_metered_authorizations=count, if_absent=if_absent,
    )
  store = WorkAuthorizationConsumptionStore(db)
  assert store.get_pre_start_fact_backfill() is None
  with sqlite3.connect(db) as connection:
    assert connection.execute("SELECT COUNT(*) FROM commercial_run_start_facts").fetchone()[0] == 0


@pytest.mark.parametrize("if_absent", [False, True])
@pytest.mark.parametrize("count", [None, "2"])
def test_pre_start_cli_missing_or_nonzero_count_refuses(tmp_path, monkeypatch, capsys, count, if_absent):
  _clear_backfill_environment(monkeypatch)
  db = tmp_path / "authority.sqlite"
  args = ["backfill-pre-start-facts", "--data-dir", str(tmp_path), "--db", str(db)]
  if if_absent:
    args.append("--if-absent")
  if count is not None:
    args.extend(["--risk-metered-authorizations", count])
  assert backfill_main(args) == 1
  err = capsys.readouterr().err
  if count is None:
    assert "take the count on Risk (deploy/README.md) and pass it" in err
  else:
    assert "the backfill does not apply here; do not deploy this revision on this host until that is resolved" in err
  assert "0" not in err
  store = WorkAuthorizationConsumptionStore(db)
  assert store.get_pre_start_fact_backfill() is None
  with sqlite3.connect(db) as connection:
    assert connection.execute("SELECT COUNT(*) FROM commercial_run_start_facts").fetchone()[0] == 0


@pytest.mark.parametrize("value", ["", " ", "1.0", "True", "--+1", " 0", "0 "])
def test_pre_start_cli_rejects_non_integer_count(tmp_path, value, capsys):
  with pytest.raises(SystemExit) as exc:
    backfill_main([
      "backfill-pre-start-facts", "--data-dir", str(tmp_path),
      f"--risk-metered-authorizations={value}",
    ])
  assert exc.value.code == 2
  assert not (tmp_path / "commercial/commercial-work-authorizations.sqlite3").exists()
  err = capsys.readouterr().err
  assert "--risk-metered-authorizations" in err
  assert "deploy/README.md" in err
  assert "0" not in err


@pytest.mark.parametrize("if_absent", [False, True])
def test_pre_start_existing_record_never_bypasses_nonzero_count(tmp_path, monkeypatch, if_absent):
  _clear_backfill_environment(monkeypatch)
  db = tmp_path / "authority.sqlite"
  first = discover_and_backfill_pre_start_facts(
    data_dir=tmp_path, db=db, risk_metered_authorizations=0,
  )
  assert first.risk_metered_authorizations == 0
  before = _checkpointed_bytes(db)
  with pytest.raises(WorkAuthorizationConsumptionConflict):
    discover_and_backfill_pre_start_facts(
      data_dir=tmp_path, db=db, risk_metered_authorizations=1, if_absent=if_absent,
    )
  assert _checkpointed_bytes(db) == before
  assert discover_and_backfill_pre_start_facts(data_dir=tmp_path, db=db, if_absent=True) == first


@pytest.mark.parametrize("has_row", [False, True])
def test_pre_start_refuses_table_without_risk_count_column(tmp_path, has_row):
  db = tmp_path / "authority.sqlite"
  with sqlite3.connect(db) as connection:
    connection.execute("""
      CREATE TABLE commercial_pre_start_fact_backfills (
        id INTEGER PRIMARY KEY, basis TEXT NOT NULL,
        risk_no_issuer_record_sha TEXT NOT NULL, cutoff_at TEXT NOT NULL,
        cutoff_epoch REAL NOT NULL, recorded_at TEXT NOT NULL,
        backfilled_turns INTEGER NOT NULL, backfilled_runners INTEGER NOT NULL,
        backfilled_autonomous_runs INTEGER NOT NULL
      )
    """)
    cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
    if has_row:
      connection.execute(
        "INSERT INTO commercial_pre_start_fact_backfills VALUES (1, 'pre_start_fact_backfill', 'eaeb74158', ?, ?, ?, 1, 2, 3)",
        (cutoff.isoformat(), cutoff.timestamp(), cutoff.isoformat()),
      )
  if has_row:
    with pytest.raises(
      WorkAuthorizationConsumptionError,
      match="commercial_pre_start_fact_backfills holds a row without risk_metered_authorizations",
    ):
      WorkAuthorizationConsumptionStore(db)
  else:
    store = WorkAuthorizationConsumptionStore(db)
    assert store.get_pre_start_fact_backfill() is None
    assert store.backfill_pre_deploy_unmetered_start_facts(
      cutoff_at=cutoff, risk_metered_authorizations=0,
    ).risk_metered_authorizations == 0


@pytest.mark.parametrize("if_absent", [False, True])
def test_pre_start_cli_recorded_row_still_rejects_nonzero(tmp_path, monkeypatch, capsys, if_absent):
  _clear_backfill_environment(monkeypatch)
  db = tmp_path / "authority.sqlite"
  store = WorkAuthorizationConsumptionStore(db)
  record = store.backfill_pre_deploy_unmetered_start_facts(
    cutoff_at=datetime(2026, 11, 11, tzinfo=timezone.utc), risk_metered_authorizations=0,
  )
  args = [
    "backfill-pre-start-facts", "--data-dir", str(tmp_path), "--db", str(db),
    "--risk-metered-authorizations", "1",
  ]
  if if_absent:
    args.append("--if-absent")
  before = _checkpointed_bytes(db)
  assert backfill_main(args) == 1
  err = capsys.readouterr().err
  assert "the backfill does not apply here; do not deploy this revision on this host until that is resolved" in err
  assert "0" not in err
  assert _checkpointed_bytes(db) == before
  assert store.get_pre_start_fact_backfill() == record


@pytest.mark.parametrize("source", ["binding", "consumption", "start_fact"])
def test_pre_start_cli_store_conflict_says_not_to_deploy(tmp_path, monkeypatch, capsys, source):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, 12, 15, 15, tzinfo=timezone.utc)
  db = tmp_path / "authority.sqlite"
  store = WorkAuthorizationConsumptionStore(db, clock=lambda: cutoff)
  if source == "start_fact":
    store.record_start_billing_mode(scope_kind="runner", scope_id="metered", billing_mode="metered")
  else:
    authorization = replace(
      _verified_authorization(), schema_version=3, credential_principal="service",
      token_sha256="sha256:" + "a" * 64, reservation_id=UUID(int=9),
      reserved_spend_microusd=100_000, primary_inference_observability="hank_metered",
      issued_at=int(cutoff.timestamp()) - 1,
    )
    context = CommercialWorkStartContext(
      claim=_verified_claim(), authorization=authorization, consumption=store.attach_once(authorization),
    )
    if source == "binding":
      store.bind_turn_authority(turn_id="metered-turn", job_id=None, session_id="session-1", work_start=context)
  assert backfill_main([
    "backfill-pre-start-facts", "--data-dir", str(tmp_path), "--db", str(db),
    "--cutoff", cutoff.isoformat(), "--risk-metered-authorizations", "0",
  ]) == 1
  err = capsys.readouterr().err
  assert "the backfill does not apply here; do not deploy this revision on this host until that is resolved" in err
  assert "0" not in err
  assert store.get_pre_start_fact_backfill() is None


def test_pre_start_refuses_impossible_start_fact_schema(tmp_path):
  db = tmp_path / "authority.sqlite"
  with sqlite3.connect(db) as connection:
    connection.execute("""
      CREATE TABLE commercial_run_start_facts (
        scope_kind TEXT, scope_id TEXT, billing_mode TEXT,
        session_id TEXT, recorded_at TEXT
      )
    """)
  with pytest.raises(
    WorkAuthorizationConsumptionError,
    match="commercial_run_start_facts schema lacks basis or cutoff_at",
  ):
    WorkAuthorizationConsumptionStore(db)


def _checkpointed_bytes(path: Path) -> bytes | None:
  if not path.exists():
    return None
  import gc
  gc.collect()
  conn = sqlite3.connect(path)
  try:
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
  finally:
    conn.close()
  return path.read_bytes()


@pytest.mark.parametrize("enabled", [None, "false"])
@pytest.mark.parametrize("recorded", [False, True])
def test_backfill_requires_enabled_even_for_existing_cutoff(tmp_path, monkeypatch, capsys, enabled, recorded):
  _clear_backfill_environment(monkeypatch)
  data = tmp_path / "data"
  root = tmp_path / "placements"
  (root / "17").mkdir(parents=True)
  from agent_gateway.runtime_placement import shared_commercial_state_dir
  unplaced_db = data / "commercial/commercial-work-authorizations.sqlite3"
  placed_db = shared_commercial_state_dir(root, "17") / "commercial-work-authorizations.sqlite3"
  if recorded:
    for db in (unplaced_db, placed_db):
      WorkAuthorizationConsumptionStore(db).backfill_pre_deploy_unmetered_start_facts(
        cutoff_at=datetime(2026, 11, 11, tzinfo=timezone.utc), risk_metered_authorizations=0,
      )
  before = {db: _checkpointed_bytes(db) for db in (unplaced_db, placed_db)}
  if enabled is None:
    monkeypatch.delenv("COMMERCIAL_GATEWAY_ENABLED", raising=False)
  else:
    monkeypatch.setenv("COMMERCIAL_GATEWAY_ENABLED", enabled)
  with pytest.raises(WorkAuthorizationConsumptionError, match="COMMERCIAL_GATEWAY_ENABLED=true"):
    discover_and_backfill_pre_start_facts(data_dir=data, risk_metered_authorizations=0, if_absent=True)
  with pytest.raises(WorkAuthorizationConsumptionError, match="COMMERCIAL_GATEWAY_ENABLED=true"):
    backfill_placed_local_pre_start_facts(placement_root=root, risk_metered_authorizations=0, if_absent=True)
  for flags in (["--data-dir", str(data)], ["--placement-root", str(root)]):
    assert backfill_main([
      "backfill-pre-start-facts", *flags, "--if-absent", "--risk-metered-authorizations", "0",
    ]) == 1
    assert "do not freeze a cutoff while work authorization is off" in capsys.readouterr().err
  assert {db: _checkpointed_bytes(db) for db in before} == before


def test_unplaced_backfill_refuses_edge_health_unit_without_writes(tmp_path, monkeypatch, capsys):
  _clear_backfill_environment(monkeypatch)
  monkeypatch.setenv("HANK_PLACEMENT_OWNER", " edge ")
  with pytest.raises(WorkAuthorizationConsumptionError, match="runs no agents and reads no start-fact store"):
    discover_and_backfill_pre_start_facts(data_dir=tmp_path, risk_metered_authorizations=0, if_absent=True)
  assert backfill_main([
    "backfill-pre-start-facts", "--topology", "unplaced", "--data-dir", str(tmp_path),
    "--risk-metered-authorizations", "0", "--if-absent",
  ]) == 1
  assert "HANK_PLACEMENT_OWNER=edge" in capsys.readouterr().err
  assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("target_kind", "reason"), [
  ("edge_marker", "belongs to the edge health unit"),
  ("malformed_marker", "invalid placement-owner marker"),
  ("symlinked_marker", "must not traverse a symlink"),
  ("placement_host", "is a placement host root (runtime_host.sqlite3 present)"),
  ("placed_user_data", "is a placed runtime user-data directory under placement root"),
  ("edge_host_pair", "is the shared-tier edge data directory alongside placement root"),
])
def test_unplaced_backfill_refuses_target_facts_without_writes(
  tmp_path, monkeypatch, capsys, target_kind, reason,
):
  _clear_backfill_environment(monkeypatch)
  monkeypatch.setenv("COMMERCIAL_GATEWAY_ENABLED", "true")
  monkeypatch.delenv("HANK_PLACEMENT_OWNER", raising=False)
  target = tmp_path / "data"
  if target_kind == "placed_user_data":
    placement_root = tmp_path / "user-runtimes"
    target = placement_root / "17/user-data"
    target.mkdir(parents=True)
    runtime_placement_db_path(placement_root).touch()
  elif target_kind == "edge_host_pair":
    target = tmp_path / "agent_gateway/data"
    target.mkdir(parents=True)
    placement_root = tmp_path / "user-runtimes"
    placement_root.mkdir()
    runtime_placement_db_path(placement_root).touch()
  else:
    target.mkdir()
    if target_kind == "placement_host":
      runtime_placement_db_path(target).touch()
    elif target_kind == "edge_marker":
      record_shared_tier_data_dir_marker(target)
    else:
      marker = target / "gateway/placement-owner.json"
      marker.parent.mkdir()
      if target_kind == "malformed_marker":
        marker.write_text("{", encoding="utf-8")
      else:
        marker.symlink_to(tmp_path / "absent-marker")

  before_paths = set(tmp_path.rglob("*"))
  before_bytes = {
    path: path.read_bytes() for path in before_paths if path.is_file() and not path.is_symlink()
  }
  with pytest.raises(WorkAuthorizationConsumptionError) as exc:
    discover_and_backfill_pre_start_facts(
      data_dir=target, risk_metered_authorizations=0, if_absent=True,
    )
  assert reason in str(exc.value)
  assert set(tmp_path.rglob("*")) == before_paths
  assert backfill_main([
    "backfill-pre-start-facts", "--topology", "unplaced", "--data-dir", str(target),
    "--risk-metered-authorizations", "0", "--if-absent",
  ]) == 1
  captured = capsys.readouterr()
  assert reason in captured.err
  assert captured.out == ""
  assert set(tmp_path.rglob("*")) == before_paths
  assert {path: path.read_bytes() for path in before_bytes} == before_bytes
  assert not (target / "commercial").exists()
  assert not list(target.rglob("commercial-work-authorizations.sqlite3"))


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read mode-000 files")
def test_unplaced_backfill_refuses_unreadable_marker_without_writes(tmp_path, monkeypatch, capsys):
  _clear_backfill_environment(monkeypatch)
  target = tmp_path / "data"
  target.mkdir()
  marker = record_shared_tier_data_dir_marker(target)
  before_paths = set(tmp_path.rglob("*"))
  before_bytes = {path: path.read_bytes() for path in before_paths if path.is_file()}
  original_mode = marker.stat().st_mode
  try:
    marker.chmod(0o000)
    assert backfill_main([
      "backfill-pre-start-facts", "--topology", "unplaced", "--data-dir", str(target),
      "--risk-metered-authorizations", "0", "--if-absent",
    ]) == 1
    captured = capsys.readouterr()
    assert "invalid placement-owner marker" in captured.err
    assert str(marker) in captured.err
    assert captured.out == ""
    assert set(tmp_path.rglob("*")) == before_paths
    assert not list(target.rglob("commercial-work-authorizations.sqlite3"))
    assert not (target / "commercial").exists()
  finally:
    marker.chmod(original_mode)
  assert {path: path.read_bytes() for path in before_bytes} == before_bytes


def test_agentcore_backfill_refuses_without_creating_state(tmp_path, monkeypatch, capsys):
  _clear_backfill_environment(monkeypatch)
  assert backfill_main([
    "backfill-pre-start-facts", "--topology", "placed-agentcore",
    "--placement-root", str(tmp_path), "--risk-metered-authorizations", "0", "--if-absent",
  ]) == 1
  assert "placed-agentcore commercial state reader is not yet wired" in capsys.readouterr().err
  assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("flags", [
  [], ["--topology", "unplaced"], ["--topology", "placed-local"],
  ["--data-dir", "data", "--placement-root", "placements"],
  ["--topology", "placed-local", "--data-dir", "data"],
  ["--topology", "unplaced", "--placement-root", "placements"],
  ["--topology", "placed-local", "--placement-root", "placements", "--db", "override.sqlite"],
])
def test_backfill_cli_requires_matching_exclusive_topology_root(tmp_path, monkeypatch, flags):
  monkeypatch.chdir(tmp_path)
  with pytest.raises(SystemExit) as exc:
    backfill_main(["backfill-pre-start-facts", *flags])
  assert exc.value.code == 2
  assert list(tmp_path.iterdir()) == []


def _placed_pre_start_sources(root: Path, storage_id: str, cutoff: datetime) -> tuple[Path, Path, Path]:
  from agent_gateway.runtime_placement import (
    desk_gateway_state, placed_approval_ledger_path, runtime_state_environment,
  )
  user_root = root / storage_id
  user_root.mkdir(parents=True)
  staging = user_root / "source-fixture"
  staging.mkdir()
  approvals, autonomous, sessions = _pre_start_sources(staging, cutoff)
  data = user_root / "user-data"
  approval_db = placed_approval_ledger_path(root, storage_id)
  _, desk_gw = desk_gateway_state(data, storage_id)
  autonomous_db = desk_gw["HANK_AUTONOMOUS_RUNS_DB_PATH"]
  session_logs = Path(runtime_state_environment(data, storage_id)["AGENT_SESSION_LOG_BASE_DIR"])
  for target in (approval_db, autonomous_db, session_logs):
    target.parent.mkdir(parents=True, exist_ok=True)
  approvals.rename(approval_db)
  autonomous.rename(autonomous_db)
  sessions.rename(session_logs)
  staging.rmdir()
  return approval_db, autonomous_db, session_logs


def _placed_backfill_args(root: Path, cutoff: datetime) -> list[str]:
  return [
    "backfill-pre-start-facts", "--topology", "placed-local", "--placement-root", str(root),
    "--cutoff", cutoff.isoformat(), "--risk-metered-authorizations", "0",
  ]


def test_placed_local_refuses_agentcore_host_with_empty_registry_without_writes(tmp_path, monkeypatch, capsys):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  root = tmp_path / "placements"
  registry = RuntimePlacementStore(runtime_placement_db_path(root))
  registry.record_placement_kind("agentcore")
  assert registry.list() == []
  approvals = root / "17/gateway/approvals.sqlite3"
  approvals.parent.mkdir(parents=True)
  with sqlite3.connect(approvals) as connection:
    connection.execute("CREATE TABLE approval_root_turns (turn_id TEXT, job_id TEXT, created_at TEXT)")
    connection.execute(
      "INSERT INTO approval_root_turns VALUES (?, ?, ?)",
      ("old-turn", "old-session", (cutoff - timedelta(seconds=1)).isoformat()),
    )
  before_registry = _checkpointed_bytes(registry.path)
  before_approvals = _checkpointed_bytes(approvals)
  assert backfill_main([*_placed_backfill_args(root, cutoff), "--if-absent"]) == 1
  captured = capsys.readouterr()
  assert "placement root belongs to backend 'agentcore', not 'local'" in captured.err
  assert "placed-agentcore commercial state reader is not yet wired" in captured.err
  assert captured.out == ""
  assert _checkpointed_bytes(registry.path) == before_registry
  assert _checkpointed_bytes(approvals) == before_approvals
  assert not (root / "commercial").exists()
  assert not list(root.rglob("commercial-work-authorizations.sqlite3"))


@pytest.mark.parametrize("has_meta_table", [False, True])
def test_placed_local_refuses_unstamped_pre_meta_registry_without_writes(
  tmp_path, monkeypatch, capsys, has_meta_table,
):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  root = tmp_path / "placements"
  root.mkdir()
  registry_path = runtime_placement_db_path(root)
  with sqlite3.connect(registry_path) as connection:
    connection.execute("CREATE TABLE runtime_placements (storage_id TEXT PRIMARY KEY, backend TEXT NOT NULL)")
    connection.execute("INSERT INTO runtime_placements VALUES ('17', 'local-process')")
    if has_meta_table:
      connection.execute("""
        CREATE TABLE runtime_host_meta (
          singleton INTEGER PRIMARY KEY, placement_kind TEXT NOT NULL, updated_at REAL NOT NULL
        )
      """)
  before_paths = set(root.rglob("*"))
  before_registry = _checkpointed_bytes(registry_path)
  assert backfill_main([*_placed_backfill_args(root, cutoff), "--if-absent"]) == 1
  captured = capsys.readouterr()
  assert "has no recorded placement_kind" in captured.err
  assert (
    "start user_runtime_router on this revision with its --backend once to stamp it before backfilling"
  ) in captured.err
  assert captured.out == ""
  assert _checkpointed_bytes(registry_path) == before_registry
  assert set(root.rglob("*")) == before_paths
  assert not (root / "commercial").exists()
  assert not list(root.rglob("commercial-work-authorizations.sqlite3"))


def test_placed_local_refuses_agentcore_registry_row_on_local_host_without_writes(tmp_path, monkeypatch, capsys):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  root = tmp_path / "placements"
  root.mkdir()
  with sqlite3.connect(runtime_placement_db_path(root)) as connection:
    connection.execute("CREATE TABLE runtime_placements (storage_id TEXT PRIMARY KEY, backend TEXT NOT NULL)")
    connection.execute("INSERT INTO runtime_placements VALUES ('17', 'agentcore')")
    connection.execute("""
      CREATE TABLE runtime_host_meta (
        singleton INTEGER PRIMARY KEY, placement_kind TEXT NOT NULL, updated_at REAL NOT NULL
      )
    """)
    connection.execute("INSERT INTO runtime_host_meta VALUES (1, 'local', 1)")
  before_paths = set(root.rglob("*"))
  assert backfill_main([*_placed_backfill_args(root, cutoff), "--if-absent"]) == 1
  captured = capsys.readouterr()
  assert "placement registry records backend='agentcore' for storage_id 17, not 'local-process'" in captured.err
  assert captured.out == ""
  assert set(root.rglob("*")) == before_paths
  assert not list(root.rglob("commercial"))
  assert not list(root.rglob("commercial-work-authorizations.sqlite3"))


@pytest.mark.parametrize("bundle_kind", ["agentcore", "missing", "malformed"])
def test_placed_local_refuses_mixed_backend_bundles_before_any_store(tmp_path, monkeypatch, capsys, bundle_kind):
  from hank_model_transport.user_runtime_credentials import (
    DeskReplica, UserRuntimeIdentity, mint_user_runtime_credentials, write_user_runtime_credentials,
  )

  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  root = tmp_path / "placements"
  _placed_pre_start_sources(root, "17", cutoff)
  (root / "18").mkdir()
  for storage_id in ("17", "18"):
    placement: Literal["local", "agentcore"] | None = (
      "local" if storage_id == "17" else None if bundle_kind == "missing" else "agentcore"
    )
    credentials = mint_user_runtime_credentials(
      org_claim_key="placed-backfill-test-org-authority-at-least-32-bytes",
      identity=UserRuntimeIdentity(
        slug=f"user{storage_id}",
        email=f"user{storage_id}@example.test", risk_user_id=int(storage_id), role="invite",
        capabilities=("research",),
      ),
      storage_id=storage_id,
      desk=DeskReplica(
        url=str(tmp_path / "replicas"), aws_access_key_id=None, aws_secret_access_key=None,
        aws_session_token=None, expires_at=None,
      ),
      generation=1, placement=placement,
    )
    write_user_runtime_credentials(credentials, root / storage_id / "bundle.json")
  bundle = root / "18/bundle.json"
  if bundle_kind == "malformed":
    bundle.write_text("{}", encoding="utf-8")
  before_paths = set(root.rglob("*"))
  assert backfill_main([*_placed_backfill_args(root, cutoff), "--if-absent"]) == 1
  captured = capsys.readouterr()
  if bundle_kind == "malformed":
    assert f"storage_id 18: invalid bundle {bundle}" in captured.err
  else:
    expected_placement = None if bundle_kind == "missing" else "agentcore"
    assert f"storage_id 18: bundle {bundle} records placement={expected_placement!r}, not 'local'" in captured.err
  assert captured.out == ""
  assert set(root.rglob("*")) == before_paths
  assert not (root / "commercial/17").exists()
  assert not (root / "commercial/18").exists()
  assert not list(root.rglob("commercial"))
  assert not list(root.rglob("commercial-work-authorizations.sqlite3"))


def test_placed_local_backfill_uses_owner_paths_and_skips_commercial_control_directory(tmp_path, monkeypatch, capsys):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  root = tmp_path / "placements"
  (root / "commercial").mkdir(parents=True)
  (root / "017").mkdir()
  (root / "control-state").mkdir()
  (root / "control-file").touch()
  for storage_id in ("17", "18"):
    _placed_pre_start_sources(root, storage_id, cutoff)
  # Ignore ambient unplaced paths, even corrupt ones; each placed owner selects inputs.
  unrelated = tmp_path / "unrelated.sqlite"
  unrelated.write_text("not a database", encoding="utf-8")
  monkeypatch.setenv("GATEWAY_APPROVAL_DB_PATH", str(unrelated))
  monkeypatch.setenv("COMMERCIAL_STATE_DIR", str(tmp_path / "wrong-commercial"))
  assert backfill_main(_placed_backfill_args(root, cutoff)) == 0
  captured = capsys.readouterr()
  payload = json.loads(captured.out)
  assert captured.err == ""
  assert (payload["topology"], payload["status"]) == ("placed-local", "ok")
  assert [row["storage_id"] for row in payload["results"]] == ["17", "18"]
  assert not runtime_placement_db_path(root).exists()
  assert not (tmp_path / "wrong-commercial").exists()
  for row in payload["results"]:
    assert row["status"] == "recorded"
    assert row["cutoff_at"] == cutoff.isoformat()
    assert (row["backfilled_turns"], row["backfilled_runners"], row["backfilled_autonomous_runs"]) == (1, 3, 1)
    db = root / "commercial" / row["storage_id"] / "commercial-work-authorizations.sqlite3"
    assert db.is_file()
    store = WorkAuthorizationConsumptionStore(db)
    assert store.get_start_billing_mode(scope_kind="turn", scope_id="old-turn") == "unmetered"
    assert store.get_start_billing_mode(scope_kind="runner", scope_id="attached-runner") == "unmetered"
    assert store.get_start_billing_mode(scope_kind="autonomous_run", scope_id="old-run") == "unmetered"
    assert store.get_start_billing_mode(scope_kind="turn", scope_id="at-turn") is None
  assert sorted(path.name for path in (root / "commercial").iterdir()) == ["17", "18"]


@pytest.mark.usefixtures("desk_census_lock")
def test_placed_local_backfill_unions_registry_users_and_directory_users(tmp_path, monkeypatch):
  import importlib.util
  from textwrap import dedent
  from agent_gateway.runtime_placement import LocalProcessRuntimeBackend
  from hank_model_transport.user_runtime_credentials import DeskReplica, UserRuntimeIdentity

  _clear_backfill_environment(monkeypatch)
  checkout = Path(__file__).resolve().parents[3]
  root = tmp_path / "placements"
  (tmp_path / "placed_backfill_app.py").write_text(dedent("""\
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def health(request):
      return JSONResponse({"status": "ok"})

    app = Starlette(routes=[Route("/health", health)])
  """))
  fence_spec = importlib.util.spec_from_file_location(
    "_placed_backfill_signal_fence", checkout / "tests" / "scripts" / "signal_fence.py",
  )
  assert fence_spec is not None and fence_spec.loader is not None
  fence_module = importlib.util.module_from_spec(fence_spec)
  fence_spec.loader.exec_module(fence_module)
  fence_root = tmp_path / "signal-fence"
  fence_root.mkdir()
  with fence_module.SignalFence(fence_root):
    backend = LocalProcessRuntimeBackend(
      checkout=_CHECKOUT,
      placement_root=root, services_root=root,
      org_claim_key="placed-backfill-test-org-authority-at-least-32-bytes",
      app="placed_backfill_app:app", python=sys.executable,
      extra_env={
        **os.environ, "PYTHONPATH": tree_pythonpath(tmp_path, checkout),
        "HANK_APPROVALS_EGRESS_URL": "http://127.0.0.1:18350/egress/approvals",
      },
    )
    identity = UserRuntimeIdentity(
      slug="alice",
      email="alice@example.test", risk_user_id=17, role="invite",
      capabilities=("research",),
    )
    desk = DeskReplica(
      url=str(tmp_path / "replicas"), aws_access_key_id=None, aws_secret_access_key=None,
      aws_session_token=None, expires_at=None,
    )
    try:
      placement = backend.start("17", identity, desk)
      assert placement.state == "ready"
      backend.stop(placement)
    finally:
      backend.shutdown()
  registry = backend.store
  assert registry.path == runtime_placement_db_path(root)
  stopped = registry.get("17")
  assert stopped is not None and stopped.state == "stopped"
  shutil.rmtree(root / "17")
  if (root / "commercial" / "17").exists():
    shutil.rmtree(root / "commercial" / "17")
  _placed_pre_start_sources(root, "18", datetime(2026, 11, 11, tzinfo=timezone.utc))
  before = _checkpointed_bytes(registry.path)
  results = backfill_placed_local_pre_start_facts(placement_root=root, risk_metered_authorizations=0)
  assert [(row["storage_id"], row["status"]) for row in results] == [("17", "recorded"), ("18", "recorded")]
  assert len({row["cutoff_at"] for row in results}) == 1
  assert _checkpointed_bytes(registry.path) == before
  assert not (root / "17").exists()
  for storage_id in ("17", "18"):
    store = WorkAuthorizationConsumptionStore(
      root / "commercial" / storage_id / "commercial-work-authorizations.sqlite3"
    )
    assert store.get_pre_start_fact_backfill() is not None


@pytest.mark.parametrize("legacy_kind", ["file", "directory", "symlink"])
def test_placed_local_legacy_path_refuses_one_user_and_if_absent_retries_only_that_user(
  tmp_path, monkeypatch, capsys, legacy_kind,
):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  root = tmp_path / "placements"
  for storage_id in ("17", "18"):
    _placed_pre_start_sources(root, storage_id, cutoff)
  legacy = root / "17/commercial"
  if legacy_kind == "directory":
    legacy.mkdir()
    (legacy / "authority.sqlite").write_bytes(b"legacy bytes are never read")
  elif legacy_kind == "symlink":
    legacy.symlink_to(tmp_path / "missing-legacy")
  else:
    legacy.write_bytes(b"legacy bytes are never read")
  args = _placed_backfill_args(root, cutoff)
  assert backfill_main(args) == 1
  captured = capsys.readouterr()
  payload = json.loads(captured.out)
  assert payload["status"] == "partial_refusal"
  refused, recorded = payload["results"]
  assert (refused["storage_id"], refused["status"]) == ("17", "refused")
  assert "17" in refused["error"] and str(legacy) in refused["error"]
  assert "nothing is migrated" in captured.err
  assert (recorded["storage_id"], recorded["status"]) == ("18", "recorded")
  assert not (root / "commercial/17").exists()
  db18 = root / "commercial/18/commercial-work-authorizations.sqlite3"
  before = _checkpointed_bytes(db18)
  if legacy_kind == "directory":
    assert (legacy / "authority.sqlite").read_bytes() == b"legacy bytes are never read"
    (legacy / "authority.sqlite").unlink()
    legacy.rmdir()
  else:
    legacy.unlink()
  assert backfill_main([*args, "--if-absent"]) == 0
  retried = json.loads(capsys.readouterr().out)
  assert retried["status"] == "ok"
  assert [(row["storage_id"], row["status"]) for row in retried["results"]] == [
    ("17", "recorded"), ("18", "already_recorded"),
  ]
  assert _checkpointed_bytes(db18) == before
  assert retried["results"][1]["cutoff_at"] == recorded["cutoff_at"]
  assert (root / "commercial/17/commercial-work-authorizations.sqlite3").is_file()


@pytest.mark.parametrize("failure", ["corrupt_log", "metered_fact"])
def test_placed_local_partial_refusal_rolls_back_and_never_rewrites_completed_users(
  tmp_path, monkeypatch, capsys, failure,
):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, 12, 15, 15, tzinfo=timezone.utc)
  root = tmp_path / "placements"
  _, _, logs17 = _placed_pre_start_sources(root, "17", cutoff)
  approvals18, _, _ = _placed_pre_start_sources(root, "18", cutoff)
  db17 = root / "commercial/17/commercial-work-authorizations.sqlite3"
  store17: WorkAuthorizationConsumptionStore | None = None
  if failure == "corrupt_log":
    from agent_gateway.agent_session_log import enumerate_agent_session_log_paths
    active = enumerate_agent_session_log_paths(logs17)[0].path
    active.write_text("corrupt journal\n", encoding="utf-8")
  else:
    store17 = WorkAuthorizationConsumptionStore(db17, clock=lambda: cutoff)
    store17.record_start_billing_mode(scope_kind="runner", scope_id="metered", billing_mode="metered")
  args = _placed_backfill_args(root, cutoff)
  assert backfill_main(args) == 1
  captured = capsys.readouterr()
  payload = json.loads(captured.out)
  assert payload["status"] == "partial_refusal"
  assert [(row["storage_id"], row["status"]) for row in payload["results"]] == [
    ("17", "refused"), ("18", "recorded"),
  ]
  assert "--risk-metered-authorizations 0" not in captured.err
  assert "RISK_METERED_AUTHORIZATIONS=0" not in captured.err
  if failure == "corrupt_log":
    assert not db17.exists()
    assert not db17.parent.exists()
  else:
    assert store17 is not None
    assert "the backfill does not apply here; do not deploy this revision on this host until that is resolved" in captured.err
    assert store17.get_pre_start_fact_backfill() is None
    assert store17.get_start_billing_mode(scope_kind="turn", scope_id="old-turn") is None
    assert store17.get_start_billing_mode(scope_kind="runner", scope_id="metered") == "metered"
  db18 = root / "commercial/18/commercial-work-authorizations.sqlite3"
  before = _checkpointed_bytes(db18)
  # Successful users must not scan inputs, discover new rows or advance their cutoff.
  with sqlite3.connect(approvals18) as connection:
    connection.execute("INSERT INTO approval_root_turns VALUES ('late-discovery', 'session', ?)", (cutoff.isoformat(),))
  assert backfill_main([
    *_placed_backfill_args(root, cutoff + timedelta(days=1)), "--if-absent",
  ]) == 1
  retried = json.loads(capsys.readouterr().out)
  assert [(row["storage_id"], row["status"]) for row in retried["results"]] == [
    ("17", "refused"), ("18", "already_recorded"),
  ]
  assert retried["results"][1]["cutoff_at"] == cutoff.isoformat()
  assert _checkpointed_bytes(db18) == before
  assert WorkAuthorizationConsumptionStore(db18).get_start_billing_mode(
    scope_kind="turn", scope_id="late-discovery",
  ) is None


@pytest.mark.parametrize("count", [True, False, "0", 0.0, 1, -1])
def test_placed_local_risk_count_is_exact_and_cannot_bypass_if_absent(tmp_path, monkeypatch, capsys, count):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  root = tmp_path / "placements"
  _placed_pre_start_sources(root, "17", cutoff)
  assert backfill_main(_placed_backfill_args(root, cutoff)) == 0
  capsys.readouterr()
  db = root / "commercial/17/commercial-work-authorizations.sqlite3"
  before = _checkpointed_bytes(db)
  with pytest.raises(WorkAuthorizationConsumptionError):
    backfill_placed_local_pre_start_facts(
      placement_root=root, risk_metered_authorizations=count, if_absent=True,
    )
  assert _checkpointed_bytes(db) == before
  results = backfill_placed_local_pre_start_facts(placement_root=root, if_absent=True)
  assert results == [{"storage_id": "17", "status": "already_recorded", "cutoff_at": cutoff.isoformat()}]
  assert _checkpointed_bytes(db) == before


def test_placed_local_missing_risk_count_refuses_without_creating_store(tmp_path, monkeypatch, capsys):
  _clear_backfill_environment(monkeypatch)
  (tmp_path / "17").mkdir()
  assert backfill_main([
    "backfill-pre-start-facts", "--placement-root", str(tmp_path), "--if-absent",
  ]) == 1
  captured = capsys.readouterr()
  assert "take the count on Risk (deploy/README.md) and pass it" in captured.err
  assert "0" not in captured.err
  assert json.loads(captured.out)["results"][0]["status"] == "refused"
  assert not (tmp_path / "commercial").exists()
  assert not runtime_placement_db_path(tmp_path).exists()


@pytest.mark.parametrize("root_kind", ["absent", "file", "symlink"])
def test_placed_local_requires_existing_nonsymlink_root(tmp_path, monkeypatch, root_kind):
  _clear_backfill_environment(monkeypatch)
  root = tmp_path / "placements"
  if root_kind == "file":
    root.touch()
  elif root_kind == "symlink":
    target = tmp_path / "target"
    target.mkdir()
    root.symlink_to(target, target_is_directory=True)
  with pytest.raises(WorkAuthorizationConsumptionError, match="existing non-symlink directory"):
    backfill_placed_local_pre_start_facts(placement_root=root, risk_metered_authorizations=0)
  assert list(tmp_path.rglob("commercial-work-authorizations.sqlite3")) == []


def test_placed_local_refuses_numeric_user_symlink(tmp_path, monkeypatch):
  _clear_backfill_environment(monkeypatch)
  root = tmp_path / "placements"
  root.mkdir()
  (root / "17").symlink_to(tmp_path / "missing-user", target_is_directory=True)
  with pytest.raises(WorkAuthorizationConsumptionError, match="storage_id 17"):
    backfill_placed_local_pre_start_facts(placement_root=root, risk_metered_authorizations=0)
  assert not (root / "commercial").exists()


@pytest.mark.parametrize("storage_id", ["017", "commercial", "not/a/user"])
def test_placed_local_refuses_nonnumeric_registry_identity(tmp_path, monkeypatch, storage_id):
  from agent_gateway.runtime_placement import LocalProcessRuntimeBackend, RuntimePlacement
  _clear_backfill_environment(monkeypatch)
  backend = LocalProcessRuntimeBackend(
    checkout=_CHECKOUT,
    placement_root=tmp_path, org_claim_key="placed-backfill-test-org-authority-at-least-32-bytes",
  )
  backend.store.upsert(RuntimePlacement(
    storage_id=storage_id, url="http://localhost:8017", state="stopped", backend=LOCAL_PLACEMENT_ROW_BACKEND,
    handle=None, bundle_path="unused", generation=1, started_at=1, updated_at=1,
  ))
  with pytest.raises(WorkAuthorizationConsumptionError):
    backfill_placed_local_pre_start_facts(placement_root=tmp_path, risk_metered_authorizations=0)
  assert not (tmp_path / "commercial").exists()


@pytest.mark.parametrize(("raw", "expected"), [
  (None, False), ("", False), ("false", False), ("0", False), ("enabled-ish", False),
  ("1", True), ("true", True), (" YES ", True), ("On", True),
])
def test_commercial_gateway_enabled_uses_one_switch_contract(raw: str | None, expected: bool) -> None:
  assert is_commercial_gateway_enabled(raw) is expected


@pytest.mark.parametrize("nested_has_events", [False, True], ids=["empty-v2-root", "mixed-streams"])
def test_pre_start_backfill_unions_v1_and_nested_v2_streams(tmp_path, nested_has_events):
  from agent_gateway.agent_session_log import AgentSessionLog
  from agent_gateway.agent_session_log_layout import prepare_autonomous_session_log

  sessions = tmp_path / "sessions"
  sessions.mkdir(mode=0o700)
  AgentSessionLog(sessions / "agent" / "legacy.jsonl").append_sync({
    "type": "task_registered", "task_type": "controller", "runner_id": "legacy-runner",
  })
  if nested_has_events:
    prepared = prepare_autonomous_session_log(
      base_dir=sessions, layout="v2", tenant="hank", owner="test",
      workload_profile="analyst", provider="openai", provider_session_epoch="test",
      now_iso=lambda: datetime.now(timezone.utc).isoformat(),
    )
    try:
      assert prepared.authority.active_path is not None
      AgentSessionLog(Path(prepared.authority.active_path)).append_sync({
        "type": "task_registered", "task_type": "controller", "runner_id": "v2-runner",
      })
    finally:
      prepared.close()
  else:
    (sessions / ".session-log-v2").mkdir(mode=0o700)
  store = WorkAuthorizationConsumptionStore(tmp_path / "authority.sqlite")
  record = store.backfill_pre_deploy_unmetered_start_facts(
    cutoff_at=datetime.now(timezone.utc) + timedelta(days=1),
    session_log_roots=[sessions], risk_metered_authorizations=0,
  )
  assert record.backfilled_runners == (2 if nested_has_events else 1)
  assert store.get_start_billing_mode(scope_kind="runner", scope_id="legacy-runner") == "unmetered"
  assert store.get_start_billing_mode(scope_kind="runner", scope_id="v2-runner") == (
    "unmetered" if nested_has_events else None
  )


def test_pre_start_discovery_does_not_parse_gateway_process_event_logs(tmp_path, monkeypatch):
  _clear_backfill_environment(monkeypatch)
  cutoff = datetime(2026, 11, 11, tzinfo=timezone.utc)
  data = tmp_path / "data"
  data.mkdir()
  _, autonomous, _ = _pre_start_sources(data, cutoff)
  gateway_logs = tmp_path / "gateway-logs"
  autonomous_logs = gateway_logs / "autonomous"
  autonomous_logs.mkdir(parents=True)
  autonomous.rename(autonomous_logs / autonomous.name)
  (autonomous_logs / "bg_1.events.jsonl").write_text('{"type":"task_registered","task_id":"bg_1"}\n')
  (autonomous_logs / "bg_1.operator-messages.jsonl").write_text('{"message":"continue"}\n')
  monkeypatch.setenv("GATEWAY_LOG_DIR", str(gateway_logs))
  record = discover_and_backfill_pre_start_facts(
    data_dir=data, cutoff_at=cutoff, risk_metered_authorizations=0,
  )
  assert (record.backfilled_turns, record.backfilled_runners, record.backfilled_autonomous_runs) == (1, 3, 1)
