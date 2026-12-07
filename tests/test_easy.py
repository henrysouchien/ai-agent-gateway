# ruff: noqa: E402

import asyncio
import json
import sys
import threading
from pathlib import Path
from uuid import UUID
from types import SimpleNamespace

import pytest

from gateway_test_support.child_task_result import succeeded_child_task_result
from gateway_test_support.host_policy import owner_session_host_policy
from gateway_test_support.model_defaults import SESSION_DRIVER, capability_default
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

import agent_gateway.sub_agent as sub_agent_module
from functools import partial
from agent.autonomous.launch_admission import answer_tool_question
from api.product_tool_registration import product_tool_registration_composition
from agent_gateway import EventLog, McpClientManager, ToolResultContext, create_agent
from agent_gateway.registry_scope import NoRegistryScope
from agent_gateway.tool_result_spill import SpillSink, TOOL_RESULT_READ_TOOL_DEF
from agent_gateway.auth import AuthConfig, ResolverResult
from hank_model_transport._provider_utils import _resolve_provider
from model_authority.binding import CapabilityResolutionError
from hank_contracts.commercial_claims import VerifiedCommercialClaim
from hank_contracts.commercial_work import (
  CommercialWorkStartContext,
  VerifiedWorkAuthorization,
)
from agent_gateway.commercial_authority_cache import CommercialAuthorityStateCache
from agent_gateway.commercial_authority_subscriber import CommercialAuthoritySubscriber
from hank_model_transport.providers import AnthropicProvider, CodexProvider, OpenAIProvider, XAIProvider
from agent_gateway.skills import SkillStateStore
from agent_gateway.server import ChatRequest, ChatTurnInputs
from agent_gateway.server_chat_helpers import prepare_session_driver_turn
from hank_model_transport.policy_imports import configure_server_policy
from agent_gateway.work_authorization_consumption import (
  WorkAuthorizationConsumptionRecord,
)

DEFAULT_MODEL_KEY = SESSION_DRIVER.model_key
DEFAULT_UPSTREAM_MODEL = SESSION_DRIVER.upstream_model


class _EmptyOperationCatalog:
  def resolve_operation(self, selector):
    raise FileNotFoundError("no operations")

  def list_callable_operations_with_descriptions(self):
    return []


def _verified_commercial_work_start() -> CommercialWorkStartContext:
  now = 1_780_000_000
  context_id = UUID("00000000-0000-0000-0000-000000000001")
  authorization_id = UUID("00000000-0000-0000-0000-000000000002")
  workflow_run_id = UUID("00000000-0000-0000-0000-000000000003")
  funding_route_id = UUID("00000000-0000-0000-0000-000000000004")
  reservation_id = UUID("00000000-0000-0000-0000-000000000005")
  claim = VerifiedCommercialClaim(
    schema_version=1,
    key_id="commercial-signing-v1",
    subject="user:alice",
    environment="prod",
    surface="hp1",
    commercial_account_id=UUID("00000000-0000-0000-0000-000000000006"),
    agreement_id=UUID("00000000-0000-0000-0000-000000000007"),
    agreement_terms_revision=2,
    offer_code="hp1_pro",
    effective_scopes=("read",),
    entitlement_revision=42,
    payer_policy_version="hp1_customer_host@v1",
    budget_policy_version="hp1_pro_budget@v1",
    shadow_rate_version="commercial_rates@2026-09-01",
    manifest_version="mcp_exposure@2026-09-01",
    authorized_work_start_deadline=now + 300,
    usage_accept_until=now + 3600,
    issued_at=now,
    expires_at=now + 300,
    context_id=context_id,
  )
  authorization = VerifiedWorkAuthorization(
    schema_version=1,
    key_id="work-signing-v1",
    token_sha256="sha256:" + "a" * 64,
    authorization_id=authorization_id,
    environment="prod",
    execution_context_id=context_id,
    workflow_run_id=workflow_run_id,
    workflow_attempt_group_id=workflow_run_id,
    workflow_attempt_number=1,
    retry_of_workflow_run_id=None,
    workflow_attempt_kind="initial",
    primary_inference_observability="hank_metered",
    funding_route_id=funding_route_id,
    provider="anthropic",
    billing_mode="metered",
    reservation_id=reservation_id,
    operation="messages.create",
    capability_id="session.driver",
    request_id="request-1",
    session_id="session-1",
    issued_at=now,
    expires_at=now + 120,
  )
  consumption = WorkAuthorizationConsumptionRecord(
    authorization_id=authorization_id,
    schema_version=1,
    token_sha256=authorization.token_sha256,
    content_sha256="sha256:" + "b" * 64,
    key_id=authorization.key_id,
    environment="prod",
    execution_context_id=context_id,
    workflow_run_id=workflow_run_id,
    workflow_attempt_group_id=workflow_run_id,
    workflow_attempt_number=1,
    retry_of_workflow_run_id=None,
    workflow_attempt_kind="initial",
    primary_inference_observability="hank_metered",
    funding_route_id=funding_route_id,
    provider="anthropic",
    billing_mode="metered",
    reservation_id=reservation_id,
    operation="messages.create",
    capability_id="session.driver",
    request_id="request-1",
    session_id="session-1",
    issued_at=now,
    expires_at=now + 120,
    attached_at="2026-09-01T00:00:00+00:00",
  )
  return CommercialWorkStartContext(
    claim=claim,
    authorization=authorization,
    consumption=consumption,
  )


def _run(coro):
  return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _clear_credential_env(monkeypatch: pytest.MonkeyPatch):
  monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
  monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
  monkeypatch.delenv("ANTHROPIC_AUTH_MODE", raising=False)
  monkeypatch.delenv("OPENAI_API_KEY", raising=False)
  monkeypatch.delenv("XAI_API_KEY", raising=False)


def _entitled_keys(
  app,
  capabilities: frozenset[str],
) -> frozenset[str]:
  """The model keys this test grants a session for the capabilities it exercises.

  Stands in for the credential resolver's `model_entitled_keys`: an easy app
  wires no resolver, so the real `/api/chat/init` grant would be empty (or the
  caller's), never derived from the policy ceilings. The grant is the union of
  the ceilings of the exercised capabilities, so it covers the cheap model the
  remapped `node.explore`/`node.verify`/`node.choose` policy selects.
  """
  policy = app.state.gateway_config.model_selection_policy
  return frozenset(
    key
    for capability_id in capabilities
    for key in policy.capabilities[capability_id].allowed_model_keys
  )


def _create_session(
  app,
  *,
  api_key_hash: str = "hash",
  user_id: str = "alice",
  channel: str | None = None,
  model_entitled_capabilities: frozenset[str] = frozenset({"session.driver"}),
):
  config = app.state.gateway_config
  session = app.state.auth.session_store.create_session(
    api_key_hash=api_key_hash,
    user_id=user_id,
    tenant_id=config.tenant_id,
    allow_service_for_interactive=(
      config.allow_service_credentials_for_interactive
    ),
    model_entitled_capabilities=model_entitled_capabilities,
    model_entitled_keys=_entitled_keys(app, model_entitled_capabilities),
  )
  session.channel = channel
  return session


def _prepare_runtime_for_session(
  app,
  *,
  session,
  request: ChatRequest,
):
  prepared = prepare_session_driver_turn(
    session,
    ChatTurnInputs(
      messages=list(request.messages),
      request_id=request.request_id,
      context=dict(request.context),
      metadata=dict(request.metadata),
      model_key=request.model_key,
      effort=request.effort,
      catalog_revision=request.catalog_revision,
      ui_blocks_contract=request.ui_blocks_contract,
      commercial_work_start=request.commercial_work_start,
    ),
    build_chat_runtime=app.state.gateway_build_chat_runtime,
  )
  prepared.request._bind_commercial_work_start(request.commercial_work_start)
  runtime = _run(
    app.state.gateway_build_chat_runtime(
      session=session,
      request=prepared.request,
      channel=prepared.channel,
      auth_manager=app.state.auth,
    )
  )
  return runtime, prepared.request


def _build_runtime(
  app,
  *,
  request_model: str | None = None,
  model_entitled_capabilities: frozenset[str] = frozenset({"session.driver"}),
):
  session = _create_session(
    app,
    model_entitled_capabilities=model_entitled_capabilities,
  )
  runtime, _request = _prepare_runtime_for_session(
    app,
    session=session,
    request=ChatRequest.model_validate({
      "messages": [{"role": "user", "content": "hello"}],
      "context": {},
      "model_key": request_model,
    }),
  )
  return session, runtime


def _build_runtime_with_request(app, *, request: ChatRequest, channel: str | None):
  session = _create_session(app, channel=channel)
  runtime, prepared_request = _prepare_runtime_for_session(
    app,
    session=session,
    request=request,
  )
  return session, runtime, prepared_request


def _service_auth_config(app) -> dict[str, object]:
  config = app.state.gateway_config
  assert config.service_auth_config_resolver is not None
  [handle] = config.service_provider_handles.values()
  materialized = config.service_auth_config_resolver(handle)
  resolved = dict(materialized.auth_config)
  for field in ("provider", "billing_mode", "rate_table_version"):
    resolved.pop(field, None)
  return resolved


def _capability_models(app) -> set[str]:
  config = app.state.gateway_config
  assert config.model_registry is not None
  assert config.model_selection_policy is not None
  default = config.model_selection_policy.capabilities["session.driver"].default
  assert default.model_key is not None
  return {config.model_registry.require(default.model_key).upstream_model}


def test_commercial_usage_producer_factory_is_request_scoped() -> None:
  produced = []

  def factory(session, request, channel):
    producer = object()
    produced.append((session.user_id, request.request_id, channel, producer))
    return producer

  app = create_agent(
    "test",
    api_key="test-key",
    commercial_usage_producer_factory=factory,
  )
  first_session = _create_session(
    app,
    api_key_hash="a",
    user_id="alice",
    channel="mcp",
  )
  second_session = _create_session(
    app,
    api_key_hash="b",
    user_id="bob",
    channel="mcp",
  )
  runtimes = []
  for session, request_id in ((first_session, "req-a"), (second_session, "req-b")):
    request = ChatRequest.model_validate({
      "messages": [{"role": "user", "content": "hello"}],
      "context": {},
      "request_id": request_id,
    })
    runtime, _prepared_request = _prepare_runtime_for_session(
      app,
      session=session,
      request=request,
    )
    runtimes.append(runtime)

  runners = [
    runtime.build_runner(EventLog(), session.session_id)
    for runtime, session in zip(
      runtimes,
      (first_session, second_session),
    )
  ]
  assert [(item[0], item[1], item[2]) for item in produced] == [
    ("alice", "req-a", "mcp"),
    ("bob", "req-b", "mcp"),
  ]
  assert runners[0]._commercial_usage_producer is produced[0][3]
  assert runners[1]._commercial_usage_producer is produced[1][3]
  assert produced[0][3] is not produced[1][3]


def test_commercial_usage_factory_receives_verified_work_start_context() -> None:
  produced = []

  def factory(session, request, channel, commercial_work_start):
    produced.append((session, request, channel, commercial_work_start))
    return object()

  app = create_agent(
    "test",
    api_key="test-key",
    commercial_usage_producer_factory=factory,
  )
  request = ChatRequest.model_validate({
    "messages": [{"role": "user", "content": "hello"}],
    "request_id": "request-1",
  })
  verified_context = _verified_commercial_work_start()
  request._bind_commercial_work_start(verified_context)
  session, _, prepared_request = _build_runtime_with_request(
    app,
    request=request,
    channel="mcp",
  )

  assert len(produced) == 1
  produced_session, produced_request, produced_channel, produced_context = produced[0]
  assert (produced_session, produced_request, produced_channel) == (
    session,
    prepared_request,
    "mcp",
  )
  assert produced_context is verified_context


def test_commercial_usage_factory_preserves_legacy_positional_args_with_kwargs() -> None:
  produced = []

  def factory(a, b, c, **kwargs):
    produced.append((a, b, c, kwargs))
    return object()

  app = create_agent(
    "test",
    api_key="test-key",
    commercial_usage_producer_factory=factory,
  )
  request = ChatRequest.model_validate({
    "messages": [{"role": "user", "content": "hello"}],
  })
  session, _, prepared_request = _build_runtime_with_request(
    app,
    request=request,
    channel="mcp",
  )

  assert produced == [(
    session,
    prepared_request,
    "mcp",
    {"commercial_work_start": None},
  )]


def test_commercial_usage_factory_preserves_legacy_varargs_arity() -> None:
  produced = []

  def factory(*args):
    produced.append(args)
    return object()

  app = create_agent(
    "test",
    api_key="test-key",
    commercial_usage_producer_factory=factory,
  )
  request = ChatRequest.model_validate({
    "messages": [{"role": "user", "content": "hello"}],
  })
  session, _, prepared_request = _build_runtime_with_request(
    app,
    request=request,
    channel="mcp",
  )

  assert produced == [(session, prepared_request, "mcp")]


def test_default_off_chat_request_accepts_large_benign_context() -> None:
  request = ChatRequest.model_validate({
    "messages": [{"role": "user", "content": "hello"}],
    "context": {"cells": [{"value": index} for index in range(10_001)]},
  })

  assert len(request.context["cells"]) == 10_001


def test_commercial_usage_shipper_runs_for_app_lifecycle() -> None:
  started = threading.Event()
  stopped = threading.Event()

  class Shipper:
    async def run_forever(self, stop):
      started.set()
      await stop.wait()
      stopped.set()

  app = create_agent("test", commercial_usage_shipper=Shipper())
  with TestClient(app):
    assert started.wait(timeout=1)
    assert not stopped.is_set()
  assert stopped.wait(timeout=1)


def test_commercial_reconciliation_shipper_runs_for_app_lifecycle() -> None:
  started = threading.Event()
  stopped = threading.Event()

  class Shipper:
    async def run_forever(self, stop):
      started.set()
      await stop.wait()
      stopped.set()

  app = create_agent(
    "test", commercial_usage_reconciliation_shipper=Shipper()
  )
  with TestClient(app):
    assert started.wait(timeout=1)
    assert not stopped.is_set()
  assert stopped.wait(timeout=1)


def test_commercial_authority_additive_v1_catches_up_before_easy_startup(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  class Client:
    environment = "dev"

    def fetch(self, cursor):
      if cursor == 0:
        return {
          "schema_version": 1,
          "events": [{
            "sequence_id": 1,
            "environment": "dev",
            "kind": "entitlement",
            "commercial_account_id": 7,
            "entitlement_revision": 2,
            "context_id": None,
            "token_id": None,
            "occurred_at": "2026-08-19T12:00:00Z",
            "producer_extension": "compatible",
          }],
          "next_sequence": 1,
          "high_water_sequence": 1,
          "envelope_extension": "compatible",
        }
      return {
        "schema_version": 1,
        "events": [],
        "next_sequence": cursor,
        "high_water_sequence": cursor,
      }

  user_data_dir = tmp_path / "user-data"
  gateway_state_dir = user_data_dir / "gateway"
  user_data_dir.mkdir(mode=0o700)
  gateway_state_dir.mkdir(mode=0o700)
  monkeypatch.setenv("USER_DATA_DIR", str(user_data_dir))

  cursor_path = tmp_path / "authority.cursor.json"
  subscriber = CommercialAuthoritySubscriber(
    client=Client(),
    cache=CommercialAuthorityStateCache(
      lambda _: pytest.fail("loader must not run")
    ),
    cursor_path=cursor_path,
  )
  app = create_agent(
    "test",
    commercial_authority_subscriber=subscriber,
  )

  with TestClient(app):
    assert json.loads(cursor_path.read_text()) == {"sequence": 1}
    assert subscriber.health(max_staleness_seconds=30)["ok"] is True


def _collect_sse_events(response) -> list[dict]:
  events = []
  for line in response.iter_lines():
    if line.startswith("data: "):
      events.append(_unwrap_sse_payload(json.loads(line[6:])))
  return events


def _unwrap_sse_payload(payload: dict) -> dict:
  candidate = payload.get("event")
  if isinstance(payload.get("seq"), int) and isinstance(candidate, dict) and isinstance(candidate.get("type"), str):
    return candidate
  return payload


def _write_skill(skills_dir: Path, name: str, body: str) -> None:
  skills_dir.mkdir(parents=True, exist_ok=True)
  (skills_dir / f"{name}.md").write_text(body, encoding="utf-8")


def test_create_agent_exposes_default_routes_and_open_defaults() -> None:
  app = create_agent("test")

  route_paths = set(app.openapi()["paths"])
  assert "/api/chat/init" in route_paths
  assert "/api/chat" in route_paths
  assert "/api/health" in route_paths

  config = app.state.gateway_config
  auth_config = _service_auth_config(app)
  assert auth_config["auth_mode"] == "api"
  assert auth_config["api_key"] == ""
  assert auth_config["auth_token"] == ""
  assert "model" not in auth_config
  assert "effort" not in auth_config
  assert config.cors_origins == ["*"]
  assert _capability_models(app) == {DEFAULT_UPSTREAM_MODEL}
  assert config.tenant_id == "agent-gateway.easy"
  assert config.allow_service_credentials_for_interactive is True
  assert config.model_selection_policy is not None
  driver_policy = config.model_selection_policy.capabilities[
    "session.driver"
  ]
  assert driver_policy.default.model_key == DEFAULT_MODEL_KEY
  assert driver_policy.allowed_model_keys == frozenset({DEFAULT_MODEL_KEY})
  assert len(app.state.auth._secret) == 64


def test_create_agent_uses_explicit_api_key() -> None:
  app = create_agent("test", api_key="sk-123")
  assert _service_auth_config(app) == {
    "auth_mode": "api",
    "api_key": "sk-123",
    "auth_token": "",
  }


@pytest.mark.parametrize("value", ["", "   "])
def test_create_agent_blank_api_key_never_fills_from_ambient_env(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
  # u9 ruling (2026-10-12): Anthropic material comes from args, auth_config or the
  # gateway pool; a blank arg never falls through to ANTHROPIC_API_KEY.
  monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
  app = create_agent("test", api_key=value)
  assert _service_auth_config(app)["auth_mode"] == "api"
  assert _service_auth_config(app)["api_key"] == ""


def test_create_agent_uses_explicit_auth_token() -> None:
  app = create_agent("test", auth_token="tok-123")
  assert _service_auth_config(app) == {
    "auth_mode": "oauth",
    "api_key": "",
    "auth_token": "tok-123",
  }


def test_create_agent_with_credentials_resolver_skips_env_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
  async def _resolver(_api_key: str, _init_request):
    return ResolverResult(
      user_id="alice",
      channel="excel",
      signed_in_person=True,
      auth_config=AuthConfig.from_dict(
        {
          "provider": "anthropic",
          "billing_mode": "byok",
          "api_key": "resolver-key",
          "model": DEFAULT_UPSTREAM_MODEL,
        }
      ),
      credential_principal="service",
      allow_service_for_interactive=True,
      risk_user_id=101,
      role="owner",
    )

  monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
  app = create_agent("test", credentials_resolver=_resolver)

  assert app.state.gateway_config.credentials_resolver is _resolver
  assert _service_auth_config(app) == {
    "auth_mode": "api",
    "api_key": "",
    "auth_token": "",
  }


def test_create_agent_accepts_model_free_credential_material(monkeypatch: pytest.MonkeyPatch) -> None:
  def _fake_resolve_provider(*args, **kwargs):
    _ = args, kwargs
    return AnthropicProvider(), "anthropic", {
      "auth_mode": "api",
      "api_key": "resolver-key",
    }

  monkeypatch.setattr("agent_gateway.easy._resolve_provider", _fake_resolve_provider)

  app = create_agent("test")
  assert _service_auth_config(app) == {
    "auth_mode": "api",
    "api_key": "resolver-key",
  }
  _session, runtime = _build_runtime(app)
  assert runtime.capability_bind.model_key == DEFAULT_MODEL_KEY


def test_create_agent_budget_thinking_alias_binds_exact_high_effort() -> None:
  app = create_agent(
    "test",
    model_key="anthropic.claude-opus-5-5",
    effort="high",
    api_key="test-key",
  )

  _session, runtime = _build_runtime(app)
  policy = app.state.gateway_config.model_selection_policy.capabilities[
    "session.driver"
  ]
  entry = app.state.gateway_config.model_registry.require(
    policy.default.model_key
  )

  assert "high" in entry.supported_efforts
  assert policy.default.effort == "high"
  assert runtime.capability_bind is not None
  assert runtime.capability_bind.effort == "high"


def test_easy_policy_carries_base_revision_not_caller_choice() -> None:
  import re as _re

  from agent_gateway.easy import _easy_model_selection_policy
  from model_authority.current import INITIAL_MODEL_SELECTION_POLICY

  entry, policy = _easy_model_selection_policy(
    model_key="anthropic.claude-haiku-5-5",
    effort="none",
  )

  # Revisions are configuration provenance: the derived policy carries the
  # base revision verbatim and never encodes the caller's model/effort.
  assert policy.revision == INITIAL_MODEL_SELECTION_POLICY.revision
  assert entry.key not in policy.revision
  assert _re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}", policy.revision)

  # The caller's choice is expressed as the derived session.driver default,
  # which resolution surfaces as selection_source="capability_default".
  driver = policy.capabilities["session.driver"]
  assert driver.default.kind == "model"
  assert driver.default.model_key == entry.key
  assert driver.default.effort == "none"
  assert driver.allowed_model_keys == frozenset({entry.key})


def test_create_agent_refuses_unsupported_configured_effort() -> None:
  with pytest.raises(ValueError, match="effort 'none' is not supported"):
    create_agent(
      "test",
      model_key="anthropic.claude-opus-5-5",
      effort="none",
      api_key="test-key",
    )


def test_create_agent_threads_request_metadata_to_runner() -> None:
  app = create_agent("test")
  request = ChatRequest.model_validate({
    "messages": [{"role": "user", "content": "hello"}],
    "request_id": "req-123",
    "context": {"channel": "web"},
  })
  config = app.state.gateway_config
  session = app.state.auth.session_store.create_session(
    api_key_hash="hash",
    user_id="alice",
    auth_config={
      "provider": "anthropic",
      "api_key": "k",
      "billing_mode": "metered",
    },
    tenant_id=config.tenant_id,
    credential_principal="user",
    allow_service_for_interactive=(
      config.allow_service_credentials_for_interactive
    ),
    model_entitled_capabilities=frozenset({"session.driver"}),
    model_entitled_keys=_entitled_keys(app, frozenset({"session.driver"})),
  )
  session.channel = "web"
  runtime, _prepared_request = _prepare_runtime_for_session(
    app,
    session=session,
    request=request,
  )

  runner = runtime.build_runner(EventLog(), session.session_id)

  assert runner._request_id == "req-123"
  assert runner._usage_user_id == "alice"
  assert runner._billing_mode == "metered"
  assert runner._channel == "web"


def test_create_agent_runner_binds_session_whose_slug_differs_from_owner() -> None:
  """The embedded runner must key usage on the canonical owner, not the slug.

  A risk-keyed session carries owner_user_id="7" while its reusable slug stays
  "alice". Passing the slug tripped AgentRunner's identity guard, which compares
  the supplied user_id against the session's canonical owner.
  """

  app = create_agent("test")
  request = ChatRequest.model_validate({
    "messages": [{"role": "user", "content": "hello"}],
    "request_id": "req-owner",
    "context": {"channel": "web"},
  })
  config = app.state.gateway_config
  session = app.state.auth.session_store.create_session(
    api_key_hash="hash",
    user_id="alice",
    risk_user_id=7,
    auth_config={
      "provider": "anthropic",
      "api_key": "k",
      "billing_mode": "metered",
    },
    tenant_id=config.tenant_id,
    credential_principal="user",
    allow_service_for_interactive=(
      config.allow_service_credentials_for_interactive
    ),
    model_entitled_capabilities=frozenset({"session.driver"}),
    model_entitled_keys=_entitled_keys(app, frozenset({"session.driver"})),
  )
  session.channel = "web"
  assert session.user_id == "alice"
  assert session.owner_user_id == "7"

  runtime, _prepared_request = _prepare_runtime_for_session(
    app,
    session=session,
    request=request,
  )
  runner = runtime.build_runner(EventLog(), session.session_id)

  assert runner._usage_user_id == "7"
  assert runner._gateway_session is session


def test_create_agent_openai_provider_string_uses_openai_defaults() -> None:
  app = create_agent(
    "test",
    provider="openai",
    model_key="openai.gpt-6-1-sol",
  )

  config = app.state.gateway_config
  assert isinstance(config.default_provider, OpenAIProvider)
  assert _service_auth_config(app) == {}
  assert _capability_models(app) == {"gpt-6.1-sol"}


def test_create_agent_codex_provider_string_uses_codex_defaults() -> None:
  app = create_agent(
    "test",
    provider="codex",
    model_key="codex.gpt-6-1-sol",
  )

  config = app.state.gateway_config
  assert isinstance(config.default_provider, CodexProvider)
  assert _service_auth_config(app) == {}
  assert _capability_models(app) == {"gpt-6.1-sol"}


def test_create_agent_xai_provider_string_uses_xai_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
  app = create_agent(
    "test",
    provider="xai",
    model_key="xai.grok-4-7",
  )

  config = app.state.gateway_config
  assert isinstance(config.default_provider, XAIProvider)
  auth_config = _service_auth_config(app)
  assert config.default_provider.has_active_credential(auth_config)
  assert auth_config == {
    "auth_mode": "api",
    "api_key": "xai-test-key",
    "auth_token": "",
  }
  assert _capability_models(app) == {"grok-4.7"}


def test_create_agent_accepts_provider_instance_when_model_is_explicit() -> None:
  provider = OpenAIProvider()
  app = create_agent(
    "test",
    provider=provider,
    model_key="openai.gpt-6-1-sol",
  )

  config = app.state.gateway_config
  assert config.default_provider is provider
  assert _service_auth_config(app) == {}
  assert _capability_models(app) == {"gpt-6.1-sol"}


def test_create_agent_provider_instance_must_match_model_key() -> None:
  with pytest.raises(ValueError, match="does not match model key"):
    create_agent("test", provider=OpenAIProvider())


def test_create_agent_unknown_provider_raises_value_error() -> None:
  with pytest.raises(ValueError, match="does not match model key"):
    create_agent("test", provider="unknown")


def test_create_agent_invalid_provider_type_raises_type_error() -> None:
  with pytest.raises(ValueError, match="does not match model key"):
    create_agent("test", provider=123)  # type: ignore[arg-type]


def test_create_agent_openai_snapshots_env_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("OPENAI_API_KEY", "env-openai-key")
  app = create_agent(
    "test",
    provider="openai",
    model_key="openai.gpt-6-1-sol",
  )
  assert _service_auth_config(app) == {
    "auth_mode": "api",
    "api_key": "env-openai-key",
    "auth_token": "",
  }


def test_create_agent_openai_uses_explicit_api_key_and_provider_config() -> None:
  app = create_agent(
    "test",
    provider="openai",
    model_key="openai.gpt-6-1-sol",
    api_key="sk-openai",
    auth_token="ignored",
    provider_config={
      "base_url": "https://custom.example/v1",
      "compat": {"streaming": True},
    },
  )
  assert _service_auth_config(app) == {
    "auth_mode": "api",
    "api_key": "sk-openai",
    "auth_token": "",
    "base_url": "https://custom.example/v1",
    "compat": {"streaming": True},
  }


def test_create_agent_openai_uses_explicit_auth_token() -> None:
  app = create_agent(
    "test",
    provider="openai",
    model_key="openai.gpt-6-1-sol",
    auth_token="oat-xxx",
  )

  assert _service_auth_config(app) == {
    "auth_mode": "oauth",
    "api_key": "",
    "auth_token": "oat-xxx",
  }


def test_create_agent_codex_uses_explicit_auth_token() -> None:
  app = create_agent(
    "test",
    provider="codex",
    model_key="codex.gpt-6-1-sol",
    auth_token="oat-codex",
  )

  assert _service_auth_config(app) == {
    "auth_mode": "oauth",
    "api_key": "",
    "auth_token": "oat-codex",
  }


def test_resolve_provider_openai_auth_config_with_oauth() -> None:
  _provider, _provider_name, config = _resolve_provider(
    "openai",
    "gpt-5.6",
    None,
    None,
    None,
    auth_config={"auth_mode": "oauth", "auth_token": "tok"},
  )

  assert config == {
    "auth_mode": "oauth",
    "api_key": "",
    "auth_token": "tok",
  }


def test_resolve_provider_openai_auth_config_infers_mode() -> None:
  _provider, _provider_name, config = _resolve_provider(
    "openai",
    "gpt-5.6",
    None,
    None,
    None,
    auth_config={"auth_token": "tok"},
  )

  assert config == {
    "auth_mode": "oauth",
    "api_key": "",
    "auth_token": "tok",
  }


def test_resolve_provider_openai_auth_config_plain_passthrough() -> None:
  _provider, _provider_name, config = _resolve_provider(
    "openai",
    "gpt-5.6",
    None,
    None,
    None,
    auth_config={"api_key": "sk-x"},
  )

  assert config == {
    "auth_mode": "api",
    "api_key": "sk-x",
    "auth_token": "",
  }


def test_resolve_provider_codex_auth_config_with_oauth() -> None:
  _provider, _provider_name, config = _resolve_provider(
    "codex",
    "gpt-5.6-terra",
    None,
    None,
    None,
    auth_config={"auth_mode": "oauth", "auth_token": "tok"},
  )

  assert config == {
    "auth_mode": "oauth",
    "api_key": "",
    "auth_token": "tok",
  }


def test_create_agent_blank_auth_token_falls_back_to_env(monkeypatch: pytest.MonkeyPatch) -> None:
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: this standalone bind is the operator's own run.
  monkeypatch.setenv(
    "GATEWAY_USER_KEYS",
    json.dumps([{"slug": "operator", "risk_user_id": 1, "role": "owner"}]),
  )
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "env-token")
  app = create_agent("test", auth_token="   ", user_scope=1)
  assert _service_auth_config(app)["auth_mode"] == "oauth"
  assert _service_auth_config(app)["auth_token"] == "env-token"


def test_create_agent_no_credentials_refuses_before_stub_response() -> None:
  app = create_agent("test")

  with TestClient(app) as client:
    init_response = client.post("/api/chat/init", json={"api_key": "any-key", "user_id": "test-user"})
    assert init_response.status_code == 200
    token = init_response.json()["session_token"]

    with client.stream(
      "POST",
      "/api/chat",
      headers={"Authorization": f"Bearer {token}"},
      json={
        "messages": [{"role": "user", "content": "Hello gateway"}],
        "context": {},
      },
    ) as response:
      response.read()
      assert response.status_code == 400
      assert response.json()["error_code"] == "default_not_eligible"


def test_create_agent_valid_api_keys_and_jwt_secret() -> None:
  jwt_secret = "easy-test-secret-with-at-least-32-bytes"
  app = create_agent("test", valid_api_keys={"k1"}, jwt_secret=jwt_secret)
  assert app.state.auth._secret == jwt_secret

  with TestClient(app) as client:
    assert client.post("/api/chat/init", json={"api_key": "bad"}).status_code == 401
    assert client.post("/api/chat/init", json={"api_key": "k1", "user_id": "test-user"}).status_code == 200


def test_create_agent_inline_mcp_uses_inline_only_config_and_builtin_filtering(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("MCP_CONFIG_PATH", str(tmp_path / "mcp.production.json"))

  async def _tool(_tool_input, **_kwargs):
    return {"ok": True}, None

  app = create_agent(
    "test",
    mcp_servers={"filesystem": {"command": "npx", "args": ["-y", "server"]}},
    tool_handlers={"local_tool": _tool},
    code_execution=True,
  )

  mcp_client = app.state.gateway_config.mcp_client
  assert isinstance(mcp_client, McpClientManager)
  assert mcp_client._config_path is None
  assert mcp_client._inline_servers == {"filesystem": {"command": "npx", "args": ["-y", "server"]}}
  assert mcp_client._builtin_tool_names >= {"local_tool", "code_execute"}


def test_create_agent_skills_dir_registers_run_agent_handler_tool_def_and_builtin_name(tmp_path: Path) -> None:
  skills_dir = tmp_path / "skills"
  _write_skill(skills_dir, "deep-research", "---\nname: deep-research\nexecution_class: node.implement\n---\nResearch deeply.")

  app = create_agent(
    "test",
    api_key="test-key",
    skills_dir=skills_dir,
    agent_type="analyst",
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    mcp_servers={"filesystem": {"command": "npx", "args": ["-y", "server"]}},
  )

  session, runtime = _build_runtime(app)
  runner = runtime.build_runner(EventLog(), session.session_id)
  tool_defs = runtime.get_tool_definitions()

  assert runner._gateway_session is session
  assert "run_agent" in runner._dispatcher._local
  assert "get_background_result" in runner._dispatcher._local
  assert "send_message" in runner._dispatcher._local
  assert {tool["name"] for tool in tool_defs} >= {"run_agent", "get_background_result", "send_message"}
  assert app.state.gateway_config.mcp_client._builtin_tool_names >= {"run_agent", "get_background_result", "send_message"}


def test_create_agent_rejects_skills_dir_with_operation_catalog(
  tmp_path: Path,
) -> None:
  with pytest.raises(ValueError, match="either skills_dir or operation_catalog"):
    create_agent(
      "test",
      skills_dir=tmp_path / "skills",
      operation_catalog=_EmptyOperationCatalog(),
    )

@pytest.mark.parametrize("missing", ["tool_answerer", "agent_type"])
@pytest.mark.parametrize("source", ["skills_dir", "operation_catalog"])
def test_create_agent_requires_authority_for_automatic_run_agent(
  tmp_path: Path,
  source: str,
  missing: str,
) -> None:
  from typing import Any

  from agent_gateway.admission import AgentTypeRequired, ToolAnswererRequired

  skills_dir = tmp_path / "skills"
  skills_dir.mkdir()
  options: dict[str, Any] = (
    {"skills_dir": skills_dir}
    if source == "skills_dir"
    else {"operation_catalog": _EmptyOperationCatalog()}
  )
  expected_error: type[ValueError]
  if missing == "tool_answerer":
    options["agent_type"] = "analyst"
    expected_error = ToolAnswererRequired
  else:
    options["tool_answerer"] = partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None)
    expected_error = AgentTypeRequired
  with pytest.raises(expected_error):
    create_agent("test", api_key="test-key", **options)



def test_create_agent_registers_injected_operation_catalog(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  catalog = _EmptyOperationCatalog()
  tool_answerer = partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None)
  captured: dict[str, object] = {}

  async def _fake_run_agent(_tool_input, **_kwargs):
    return {"response": "ok"}, None

  def _fake_make_run_agent_handler(*args, **kwargs):
    _ = args
    captured.update(kwargs)
    return _fake_run_agent

  monkeypatch.setattr(
    sub_agent_module,
    "make_run_agent_handler",
    _fake_make_run_agent_handler,
  )
  app = create_agent(
    "test",
    api_key="test-key",
    operation_catalog=catalog,
    agent_type="analyst",
    tool_answerer=tool_answerer,
  )

  _session, runtime = _build_runtime(app)

  assert captured["operation_catalog"] is catalog
  assert captured["tool_answerer"] is tool_answerer
  assert captured["skill_loader"] is None
  assert {item["name"] for item in runtime.get_tool_definitions()} >= {
    "run_agent",
    "get_background_result",
    "send_message",
  }


def test_create_agent_forwards_outputs_dir(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  skills_dir = tmp_path / "skills"
  outputs_dir = tmp_path / "outputs"
  skills_dir.mkdir(parents=True, exist_ok=True)
  captured_outputs_dirs: list[Path | None] = []

  async def _fake_run_agent(_tool_input, **_kwargs):
    return {"response": "ok"}, None

  def _fake_make_run_agent_handler(
    *args: object,
    outputs_dir: Path | None = None,
    **kwargs: object,
  ):
    _ = args, kwargs
    captured_outputs_dirs.append(outputs_dir)
    return _fake_run_agent

  monkeypatch.setattr(sub_agent_module, "make_run_agent_handler", _fake_make_run_agent_handler)

  app = create_agent(
    "test",
    api_key="test-key",
    skills_dir=skills_dir,
    agent_type="analyst",
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    outputs_dir=outputs_dir,
  )

  _build_runtime(app)

  assert captured_outputs_dirs == [outputs_dir]


def test_create_agent_forwards_skill_state_file(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  skills_dir = tmp_path / "skills"
  state_file = tmp_path / "skill_state.json"
  skills_dir.mkdir(parents=True, exist_ok=True)
  captured_skill_state_stores: list[SkillStateStore | None] = []

  async def _fake_run_agent(_tool_input, **_kwargs):
    return {"response": "ok"}, None

  def _fake_make_run_agent_handler(
    *args: object,
    skill_state_store: SkillStateStore | None = None,
    **kwargs: object,
  ):
    _ = args, kwargs
    captured_skill_state_stores.append(skill_state_store)
    return _fake_run_agent

  monkeypatch.setattr(sub_agent_module, "make_run_agent_handler", _fake_make_run_agent_handler)

  app = create_agent(
    "test",
    api_key="test-key",
    skills_dir=skills_dir,
    agent_type="analyst",
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    skill_state_file=state_file,
  )

  _build_runtime(app)

  [store] = captured_skill_state_stores
  assert store is not None
  assert store.state_file == state_file


def test_create_agent_refuses_a_tool_its_needs_approval_flags_and_never_runs_it(
  owner_session_host_policy,
) -> None:
  executed: list[dict] = []

  async def _tool(tool_input, **_kwargs):
    executed.append(dict(tool_input))
    return {"ok": True}, None

  app = create_agent(
    "test",
    api_key="test-key",
    tool_handlers={"write_note": _tool},
    tool_definitions=[{
      "name": "write_note",
      "description": "test tool",
      "input_schema": {"type": "object", "properties": {}},
    }],
    needs_approval=lambda name, _tool_input=None, _qualifier="": name == "write_note",
  )

  session, runtime = _build_runtime(app)
  # create_agent configures the app's server_policy (none here), so the
  # deployment's host policy is installed after the app is built.
  runner = runtime.build_runner(EventLog(), session.session_id)
  configure_server_policy(owner_session_host_policy)

  result, error = _run(runner._dispatcher.dispatch("call-1", "write_note", {"text": "x"}))

  assert result is None
  assert error is not None
  assert error["code"] == "approval_required"
  assert executed == []


def test_create_agent_skills_dir_does_not_duplicate_user_run_agent_tool_definition(tmp_path: Path) -> None:
  skills_dir = tmp_path / "skills"
  _write_skill(skills_dir, "deep-research", "---\nname: deep-research\nexecution_class: node.implement\n---\nResearch deeply.")
  tool_def = {
    "name": "run_agent",
    "description": "custom",
    "input_schema": {"type": "object", "properties": {}},
  }

  app = create_agent(
    "test",
    api_key="test-key",
    skills_dir=skills_dir,
    agent_type="analyst",
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    tool_definitions=[tool_def],
  )

  _session, runtime = _build_runtime(app)

  tool_defs = runtime.get_tool_definitions()
  assert [tool for tool in tool_defs if tool["name"] == "run_agent"] == [tool_def]
  assert any(tool["name"] == "get_background_result" for tool in tool_defs)
  assert any(tool["name"] == "send_message" for tool in tool_defs)


def test_create_agent_skills_dir_respects_custom_run_agent_handler_override(tmp_path: Path) -> None:
  async def _custom_run_agent(_tool_input, **_kwargs):
    return {"override": True}, None

  skills_dir = tmp_path / "skills"
  _write_skill(skills_dir, "deep-research", "---\nname: deep-research\nexecution_class: node.implement\n---\nResearch deeply.")
  app = create_agent(
    "test",
    api_key="test-key",
    skills_dir=skills_dir,
    tool_handlers={"run_agent": _custom_run_agent},
  )

  session, runtime = _build_runtime(app)
  runner = runtime.build_runner(EventLog(), session.session_id)

  assert runner._dispatcher._local["run_agent"] is _custom_run_agent
  assert runtime.get_tool_definitions() == []


def test_create_agent_skills_dir_dispatches_bound_child_execution(
  tmp_path: Path,
  owner_session_host_policy,
) -> None:
  skills_dir = tmp_path / "skills"
  _write_skill(
    skills_dir,
    "deep-research",
    """---
name: deep-research
execution_class: node.implement
version: '1.0'
agent_callable: true
agent_description: Exercise exact child execution binding.
mutation_mode: read_only
allowed_tools: []
mcp_tools: {}
semantic_metadata:
  allowed_effects: []
  tool_refs: []
  capability_requirements: []
---
Research deeply.
""",
  )

  async def _file_read(_tool_input, **_kwargs):
    return {"content": "evidence"}, None

  app = create_agent(
    "test",
    model_key="anthropic.claude-opus-5-5",
    api_key="test-key",
    skills_dir=skills_dir,
    agent_type="analyst",
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    session_log_base_dir=tmp_path / "session-logs",
    # `explore` declares the open-web domain as a required capability (B-8),
    # so a parent offering only `file_read` could not authorize it.
    tool_handlers={"file_read": _file_read, "web_search": _file_read},
    tool_definitions=[
      {
        "name": "file_read",
        "description": "Read exact test evidence.",
        "input_schema": {
          "type": "object",
          "properties": {},
          "additionalProperties": False,
        },
      },
      {
        "name": "web_search",
        "description": "Search exact test evidence.",
        "input_schema": {
          "type": "object",
          "properties": {},
          "additionalProperties": False,
        },
      },
    ],
  )
  owner_session_host_policy.get_local_tool_effect = lambda name: (
    "read" if name in {"file_read", "web_search"} else None
  )
  configure_server_policy(owner_session_host_policy)

  session, runtime = _build_runtime(
    app,
      model_entitled_capabilities=frozenset({
        "session.driver",
        "node.explore",
    }),
  )
  runner = runtime.build_runner(EventLog(), session.session_id)
  captured: dict[str, object] = {}

  async def _fake_spawn_sub_agent(task: str, **kwargs):
    captured["task"] = task
    captured.update(kwargs)
    return succeeded_child_task_result(kwargs), None

  runner.spawn_sub_agent = _fake_spawn_sub_agent

  result, error = _run(
    runner._dispatcher._local["run_agent"]({
      "background": False,
      "objective": "Collect",
    })
  )

  assert error is None
  assert result == succeeded_child_task_result(captured)
  assert captured["task"] == "Collect"
  execution = captured["capability_execution"]
  assert execution.bind.upstream_model == capability_default("node.explore").upstream_model  # type: ignore[union-attr]


def test_create_agent_rejects_request_model_outside_driver_policy(
  tmp_path: Path,
) -> None:
  skills_dir = tmp_path / "skills"
  _write_skill(skills_dir, "deep-research", "---\nname: deep-research\nexecution_class: node.implement\n---\nResearch deeply.")
  app = create_agent(
    "test",
    model_key="anthropic.claude-haiku-5-5",
    skills_dir=skills_dir,
    agent_type="analyst",
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
  )

  with pytest.raises(CapabilityResolutionError) as exc_info:
    _build_runtime(app, request_model="anthropic.claude-opus-5-5")
  assert exc_info.value.to_error() == {
    "error_code": "capability_model_not_allowed",
    "capability_id": "session.driver",
    "model_key": "anthropic.claude-opus-5-5",
    "provider": "anthropic",
    "upstream_model": "claude-opus-5-5",
    # Typed refusals carry the current eligible stable keys so the caller can
    # recover explicitly (design § Failure and fallback behavior).
    "eligible_model_keys": ["anthropic.claude-haiku-5-5"],
  }


def test_create_agent_mcp_config_path_expands_and_merges_inline_servers(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("HOME", str(tmp_path))
  config_path = tmp_path / ".claude.json"
  config_path.write_text(
    json.dumps(
      {
        "mcpServers": {
          "from_config": {"command": "cfg"},
          "shared": {"command": "cfg-shared"},
        }
      }
    ),
    encoding="utf-8",
  )

  app = create_agent(
    "test",
    mcp_servers={
      "shared": {"command": "inline"},
      "from_inline": {"command": "inline-only"},
    },
    mcp_config_path="~/.claude.json",
  )
  mcp_client = app.state.gateway_config.mcp_client
  assert isinstance(mcp_client, McpClientManager)
  assert mcp_client._config_path == config_path

  seen: dict[str, dict] = {}

  async def _fake_connect_or_warn(self, name: str, config: dict):
    seen[name] = dict(config)
    return None

  monkeypatch.setattr(McpClientManager, "_connect_or_warn", _fake_connect_or_warn)

  _run(mcp_client.startup())

  assert set(seen) == {"from_config", "shared", "from_inline"}
  assert seen["shared"]["command"] == "inline"


def test_create_agent_registers_local_tool_handlers_and_definitions() -> None:
  async def _tool(_tool_input, **_kwargs):
    return {"ok": True}, None

  tool_def = {
    "name": "t",
    "description": "test tool",
    "input_schema": {"type": "object", "properties": {}},
  }
  app = create_agent(
    "test",
    api_key="test-key",
    tool_handlers={"t": _tool},
    tool_definitions=[tool_def],
  )

  session, runtime = _build_runtime(app)
  runner = runtime.build_runner(EventLog(), session.session_id)

  assert runner._dispatcher._local["t"] is _tool
  assert runtime.get_tool_definitions() == [tool_def, TOOL_RESULT_READ_TOOL_DEF]


def test_create_agent_runner_declares_no_registry_and_executes_a_tool_call(
  owner_session_host_policy,
) -> None:
  # 8afa7f7b851f made run_context required; the chat_embedded factory branch
  # dropped it, so building the easy runner raised TypeError (UNC-FMS 2ac8f992).
  # Tool authority comes from the deployment's host policy.
  from agent_gateway.registry_scope import NoRegistryScope

  calls: list[dict[str, object]] = []

  async def _tool(tool_input, **_kwargs):
    calls.append(dict(tool_input))
    return {"ok": True}, None

  app = create_agent(
    "test",
    api_key="test-key",
    tool_handlers={"t": _tool},
    tool_definitions=[{
      "name": "t",
      "description": "test tool",
      "input_schema": {"type": "object", "properties": {}},
    }],
  )
  session, runtime = _build_runtime(app)
  # create_agent configures the app's server_policy (none here), so the
  # deployment's host policy is installed after the app is built.
  runner = runtime.build_runner(EventLog(), session.session_id)
  from hank_model_transport.policy_imports import configure_server_policy
  configure_server_policy(owner_session_host_policy)

  run_context = runner._dispatcher.run_context
  assert isinstance(run_context.registry_scope, NoRegistryScope)
  assert run_context.session_id == session.session_id
  assert run_context.profile == "chat_embedded"
  result, error = _run(runner._dispatcher.dispatch("call-1", "t", {}))
  assert error is None
  assert result == {"ok": True}
  assert calls == [{}]


def test_create_agent_code_execution_wires_hooks_approval_and_expiry_cleanup(tmp_path: Path) -> None:
  async def _user_on_tool_result(_ctx):
    return [{"type": "text", "text": "extra"}]

  app = create_agent(
    "test",
    api_key="test-key",
    code_execution=True,
    on_tool_result=_user_on_tool_result,
  )
  session, runtime = _build_runtime(app)
  runner = runtime.build_runner(EventLog(), session.session_id)

  assert {"code_execute", "tool_result_read"} <= set(
    runner._dispatcher._local
  )
  assert {tool["name"] for tool in runtime.get_tool_definitions()} == {
    "code_execute",
    "tool_result_read",
  }
  assert session.tool_result_spill_sink is runner._spill_dir_provider
  assert session.tool_result_spill_sink.capabilities.spill_read

  ctx = ToolResultContext(
    registry_scope=NoRegistryScope(),
    tool_name="code_execute",
    tool_input={},
    redacted_tool_input={},
    result={"images": [{"filename": "plot.png", "data_base64": "abc"}]},
    error=None,
    duration_ms=5,
    tool_call_id="tool_1",
    session_id=session.session_id,
    server=None,
    result_entry={"content": json.dumps({"images": [{"filename": "plot.png", "data_base64": "abc"}]})},
  )
  extra_blocks = _run(runner._on_tool_result(ctx))
  assert ctx.result_entry is not None
  payload = json.loads(ctx.result_entry["content"])

  assert extra_blocks == [{"type": "text", "text": "extra"}]
  assert payload["images"][0]["data_base64"] == "[image: plot.png]"

  work_dir = tmp_path / "expiry-cleanup"
  work_dir.mkdir()
  session.code_execution_work_dir = str(work_dir)
  _run(app.state.auth.session_store.expire_session_async(session.session_id))
  assert not work_dir.exists()
  assert session.tool_result_spill_sink is None


def test_create_agent_code_execution_cleans_up_active_sessions_on_shutdown(tmp_path: Path) -> None:
  app = create_agent("test", code_execution=True)
  work_dir = tmp_path / "shutdown-cleanup"

  with TestClient(app):
    session = app.state.auth.session_store.create_session(api_key_hash="hash", user_id="alice")
    work_dir.mkdir()
    session.code_execution_work_dir = str(work_dir)

  assert not work_dir.exists()


def test_create_agent_model_and_cors_configuration() -> None:
  app = create_agent(
    "test",
    model_key="anthropic.claude-haiku-5-5",
    cors_origins=["https://x.com"],
  )
  assert _capability_models(app) == {"claude-haiku-5-5"}
  assert app.state.gateway_config.cors_origins == ["https://x.com"]

  empty_cors_app = create_agent("test", cors_origins=[])
  assert empty_cors_app.state.gateway_config.cors_origins == []


def test_create_agent_file_read_without_code_execution_receives_owner_spill_sink(
  tmp_path: Path,
) -> None:
  async def _file_read(_tool_input, **_kwargs):
    return {"content": "evidence"}, None

  app = create_agent(
    "test",
    api_key="test-key",
    session_log_base_dir=tmp_path,
    tool_handlers={"file_read": _file_read},
    tool_definitions=[
      {
        "name": "file_read",
        "description": "Read exact test evidence.",
        "input_schema": {"type": "object", "properties": {}},
      }
    ],
  )
  session, runtime = _build_runtime(app)
  runner = runtime.build_runner(EventLog(), session.session_id)
  sink = runner._spill_dir_provider

  assert isinstance(sink, SpillSink)
  assert sink.capabilities.file_read
  assert not sink.capabilities.code_execute
  assert not sink.capabilities.file_grep


def test_create_agent_code_execution_uses_owner_sink_not_ce_bundle_shortcut(
  tmp_path: Path,
) -> None:
  app = create_agent(
    "test",
    api_key="test-key",
    code_execution=True,
    session_log_base_dir=tmp_path,
  )
  session, runtime = _build_runtime(app)
  runner = runtime.build_runner(EventLog(), session.session_id)
  sink = runner._spill_dir_provider

  assert isinstance(sink, SpillSink)
  assert sink.capabilities.code_execute
  assert sink is not getattr(session, "code_execution_work_dir", None)


def test_create_agent_first_handle_read_and_root_message(
  tmp_path: Path,
) -> None:
  from agent_gateway.tool_result_spill import write_spill_set

  async def _resolver(_api_key, _init_request):
    return ResolverResult(
      user_id="alice",
      channel="web",
      signed_in_person=True,
      risk_user_id=101,
      role="owner",
      auth_config=AuthConfig.from_dict({
        "provider": "anthropic",
        "billing_mode": "byok",
        "api_key": "test-key",
      }),
      credential_principal="service",
      allow_service_for_interactive=True,
      model_entitled_capabilities=frozenset({"session.driver"}),
      model_entitled_keys=frozenset({DEFAULT_MODEL_KEY}),
    )

  app = create_agent(
    "test",
    api_key="test-key",
    credentials_resolver=_resolver,
    operation_catalog=_EmptyOperationCatalog(),
    agent_type="analyst",
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    session_log_base_dir=tmp_path,
    tool_definitions=[{
      "name": "file_read",
      "description": "Read evidence.",
      "input_schema": {"type": "object"},
    }],
  )
  with TestClient(app) as client:
    initialized = client.post("/api/chat/init", json={"api_key": "test-key"})
    assert initialized.status_code == 200
    session = app.state.auth.verify_token(initialized.json()["session_token"])
    runtime, _request = _prepare_runtime_for_session(
      app,
      session=session,
      request=ChatRequest.model_validate({
        "messages": [{"role": "user", "content": "read own evidence"}],
        "context": {},
      }),
    )
    runner = runtime.build_runner(EventLog(), session.session_id)
    publication = write_spill_set(
      sink=session.tool_result_spill_sink,
      tool_name="file_read",
      tool_use_id="first",
      content="first-turn evidence",
      model_max_chars=16000,
    )
    result, error = _run(runner._dispatcher._local["tool_result_read"]({
      "spill_ref": publication.spill_ref,
      "member_ref": "file_read_first.txt",
    }))
    assert error is None
    assert result["content"] == "first-turn evidence"
    result, error = _run(runner._dispatcher._local["send_message"]({
      "to": session.session_id,
      "message": "root evidence",
    }))
    assert error is None
    accepted = runner._message_inbox.get_nowait()
    assert accepted.text == "root evidence"
    assert accepted.sender_job_id == session.session_id
