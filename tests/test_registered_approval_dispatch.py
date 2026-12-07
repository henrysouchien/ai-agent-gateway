from __future__ import annotations
from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND

import asyncio
import logging
import hashlib
import json
import sqlite3
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from gateway_test_support.host_policy import owner_session_host_policy
from gateway_test_support.mcp_meta_transport import AnsweredMcpReporting

from agent_gateway.approval_route import DurableLocalApprovalRoute
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.session import SessionStore
from agent_gateway import ToolDispatcher
from agent_gateway.approval_policy import (
  ApprovalDecision,
  ApprovalPolicyMode,
  ApprovalRequest,
  approval_is_executable,
  sha256_args,
)
from agent_gateway.approvals import _record_vote_and_unblock
from agent_gateway.server_models import ToolApprovalRequest
from agent_gateway.server_tool_routes import tool_approval_response
from agent_gateway.mcp_client import (
  McpClientManager,
  McpInvocationReport,
  RegisteredMcpDirectToolCall,
  RegisteredMcpPlannedToolCall,
  RegisteredMcpRawPatchAuthorization,
)
from agent_gateway.single_user_policy import (
  SingleUserApprovalPolicy,
  requires_approval,
  resolve_approval_constraint,
  ApprovalSettings,
  pin_approval_settings,
)
from agent_gateway.tool_definition import LiveToolRouteBinding, OriginatedToolDefinition
from agent_gateway.tool_dispatcher_helpers import ToolResult
from gateway_test_support.approval_policy_test_support import LedgerApproval
from gateway_test_support.money_call_claim_support import (
  MONEY_TOOL,
  READ_TOOL,
  RecordingRiskMcp,
  checkpoint_ledger,
  jsonable,
  money_call_harness,
  declare_money_policy,
  scan_for_claim_token,
)
from agent_gateway.approval_subsystem import build_approval_subsystem
from agent_gateway.audit_writer import JSONLAuditWriter
from agent_gateway.tool_dispatcher import _ExecutionClaim
from agent_gateway.tool_policy_registry import (
  PlanDecision,
  PreparedToolCall,
  RedactionResult,
  SourceIdentityResult,
  ToolPolicyImplementation,
  ToolPolicyImplementationRegistry,
  reject_policy_parameters,
)
from agent_gateway.tool_registration import (
  RegisteredMcpToolDescriptor,
  compile_registered_mcp_tool_descriptors,
)
from agent_gateway.runner_tool_audit import redact_tool_input_for_event
from agent_gateway.tool_dispatcher_approval_lifecycle import (
  hash_approval_arguments,
)
from agent_workflow_contracts.tool_registration import (
  PolicyKind,
  RegisteredToolIdentity,
  RegisteredToolServerDescriptor,
  ToolApprovalPolicy,
  ToolEffect,
  ToolIntrinsicSemantics,
  ToolRegistrationCatalog,
  ToolRegistrationDeclaration,
  ToolRouteKind,
  VersionedPolicyRef,
)


def _ref(kind: PolicyKind, policy_id: str | None = None) -> VersionedPolicyRef:
  return VersionedPolicyRef(
    kind=kind,
    policy_id=policy_id or kind,
    version="v1",
  )


def _entry(
  kind: PolicyKind,
  implementation: Any,
  *,
  policy_id: str | None = None,
) -> ToolPolicyImplementation:
  return ToolPolicyImplementation(
    kind,
    policy_id or kind,
    "v1",
    reject_policy_parameters,
    implementation,
  )


def _declaration(
  approval: ToolApprovalPolicy,
  *,
  route_kind: ToolRouteKind = "local_handler",
  name: str = "registered_write",
  server_id: str | None = None,
  outcome_policy: VersionedPolicyRef | None = None,
  planning_policy: VersionedPolicyRef | None = None,
  input_preparation_policy: VersionedPolicyRef | None = None,
  effect: ToolEffect = "external_write",
) -> ToolRegistrationDeclaration:
  return ToolRegistrationDeclaration(
    RegisteredToolIdentity(
      route_kind=route_kind,
      logical_server_id=server_id,
      logical_name=name,
    ),
    ToolIntrinsicSemantics(
      effect=effect,
      idempotent=False,
      semantic_capability="test.write/v1",
      approval=approval,
      audience="ordinary",
      redaction_policy=_ref("redaction"),
      planning_policy=planning_policy or _ref("planning", "none"),
      input_preparation_policy=(
        input_preparation_policy or _ref("input_preparation")
      ),
      outcome_policy=outcome_policy or _ref("outcome"),
      source_identity_policy=_ref("source_identity"),
    ),
  )


def _registry(
  *,
  predicate: Any = lambda _ref, _call: True,
  cache_key: Any = lambda _ref, _call: "safe-key",
  cache_key_policy_id: str | None = None,
  planning_policy_id: str = "none",
  input_preparation_policy_id: str | None = None,
  redaction: Any = lambda _ref, call: RedactionResult(call.prepared_input),
  outcome: Any = lambda _ref, _call: "ok",
  extra_outcomes: tuple[tuple[str, Any], ...] = (),
) -> ToolPolicyImplementationRegistry:
  return ToolPolicyImplementationRegistry((
    _entry("approval_predicate", predicate),
    _entry(
      "approval_cache_key",
      cache_key,
      policy_id=cache_key_policy_id,
    ),
    _entry("redaction", redaction),
    _entry(
      "planning",
      lambda _ref, _call: PlanDecision("none"),
      policy_id=planning_policy_id,
    ),
    _entry(
      "input_preparation",
      lambda _ref, call: PreparedToolCall(call.raw_input),
      policy_id=input_preparation_policy_id,
    ),
    _entry("outcome", outcome),
    *(
      _entry("outcome", implementation, policy_id=policy_id)
      for policy_id, implementation in extra_outcomes
    ),
    _entry(
      "source_identity",
      lambda _ref, _call: SourceIdentityResult(()),
    ),
    _entry(
      "session_injection",
      lambda _ref, _call: (_ for _ in ()).throw(
        AssertionError("local route cannot inject an MCP session")
      ),
    ),
  ))


class _NoMcp(AnsweredMcpReporting, McpClientManager):
  def __init__(self) -> None:
    super().__init__(config_path=None)

  async def call_tool(
    self,
    name: str,
    tool_input: object,
    meta: object | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: object | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: object | None = None,
  ) -> ToolResult:
    _ = (
      name,
      tool_input,
      meta,
      abort_event,
      gateway_session,
      allow_uncertain_replay,
      trusted_dispatch_scope,
    )
    raise AssertionError("local registered route must not call MCP")

def _registered_descriptor(
  exposed_name: str,
  declaration: ToolRegistrationDeclaration,
  server: RegisteredToolServerDescriptor,
) -> RegisteredMcpToolDescriptor:
  logical_server_id = declaration.identity.logical_server_id
  assert logical_server_id is not None
  logical_name = declaration.identity.logical_name
  binding = LiveToolRouteBinding(
    originated_definition=OriginatedToolDefinition(
      definition={
        "name": exposed_name,
        "input_schema": {"type": "object"},
      },
      origin="mcp",
      server_id=logical_server_id,
    ),
    route_kind="physical",
    logical_name=logical_name,
    transport_server_id=server.transport_server_id,
    provider_original_name=logical_name,
    provider_id="provider",
  )
  descriptor, = compile_registered_mcp_tool_descriptors(
    ToolRegistrationCatalog((declaration,), (server,)),
    (binding,),
  ).descriptors
  assert descriptor.exposed_name == exposed_name
  return descriptor


async def _local_handler(tool_input: dict[str, Any], **_kwargs: Any):
  return {"received": tool_input}, None


def _local_dispatcher(
  declaration: ToolRegistrationDeclaration,
  registry: ToolPolicyImplementationRegistry,
  *,
  needs_approval: Any,
  approval_route: Any = None,
  redaction_context_factory: Any = lambda _declaration: None,
  local_handler: Any = _local_handler,
  dispatcher_cls: type[ToolDispatcher] = ToolDispatcher,
) -> ToolDispatcher:
  return dispatcher_cls(
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NoMcp(),
    local_tool_handlers={declaration.identity.logical_name: local_handler},
    needs_approval=needs_approval,
    **({} if approval_route is None else {"approval_route": approval_route}),
    role="owner",
    get_tool_definitions=lambda: [{
      "name": declaration.identity.logical_name,
      "input_schema": {"type": "object"},
    }],
    tool_registration_catalog=ToolRegistrationCatalog((declaration,), ()),
    tool_policy_implementations=registry,
    redaction_context_factory=redaction_context_factory,
  )


@pytest.fixture
def turn_approval_policy(request: pytest.FixtureRequest) -> Iterator[str]:
  """Bind the setting as the interactive turn this dispatcher test stands in for."""

  mode: ApprovalPolicyMode = getattr(request, "param", "ask_all")
  with pin_approval_settings(ApprovalSettings(mode)):
    yield mode


@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all", "ask_all"], indirect=True,
)
def test_registered_irreversible_mcp_still_asks_with_neutral_registration(
  turn_approval_policy: str,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  declaration = _declaration(
    ToolApprovalPolicy("never"),
    route_kind="mcp",
    name="execute_trade",
    server_id="broker",
    effect="irreversible",
  )
  server = RegisteredToolServerDescriptor(
    "broker", "broker", 30, {}, _ref("session_injection"),
  )
  descriptor = _registered_descriptor("broker__execute_trade", declaration, server)
  manager = McpClientManager(
    config_path=None,
    tool_registration_catalog=ToolRegistrationCatalog((declaration,), (server,)),
    tool_policy_implementations=_registry(),
    input_preparation_context_factory=lambda _descriptor, _scope: None,
    redaction_context_factory=lambda _descriptor: None,
  )
  monkeypatch.setattr(
    manager, "get_registered_mcp_tool_descriptor", lambda _name: descriptor,
  )

  classified = manager.classify_registered_mcp_prepared_tool_call(
    descriptor.exposed_name, PreparedToolCall({"preview_id": "preview-1"}), None,
  )

  assert classified.approval_required is True


def test_registered_local_redaction_uses_exact_prepared_call_and_declaration() -> None:
  context = object()
  redaction_calls: list[tuple[Any, Any]] = []
  resolved_declarations: list[Any] = []

  def redact(reference: Any, call: Any) -> RedactionResult:
    redaction_calls.append((reference, call))
    return RedactionResult({
      "normalized": call.prepared_input["normalized"],
      "credential": "<registered-redaction>",
    })

  declaration = _declaration(ToolApprovalPolicy("never"))
  dispatcher = _local_dispatcher(
    declaration,
    _registry(redaction=redact),
    needs_approval=lambda *_args: False,
    redaction_context_factory=lambda resolved: (
      resolved_declarations.append(resolved) or context
    ),
  )
  prepared = PreparedToolCall({
    "normalized": True,
    "credential": "raw-secret",
  })

  assert dispatcher.redact_prepared_tool_input(
    "registered_write",
    prepared,
  ) == {
    "normalized": True,
    "credential": "<registered-redaction>",
  }
  assert resolved_declarations == [declaration]
  assert redaction_calls[0][0] == declaration.semantics.redaction_policy
  assert redaction_calls[0][1].identity == declaration.identity
  assert redaction_calls[0][1].trusted_context is context


def test_registered_redaction_uses_generic_owner_without_live_route() -> None:
  declaration = _declaration(ToolApprovalPolicy("never"))
  dispatcher = _local_dispatcher(
    declaration,
    _registry(),
    needs_approval=lambda *_args: False,
  )
  prepared = PreparedToolCall({
    "symbol": "AAPL",
    "credential_note": "not-a-live-route",
  })

  assert dispatcher.redact_prepared_tool_input(
    "unadvertised_tool",
    prepared,
  ) == redact_tool_input_for_event(
    "unadvertised_tool",
    prepared.materialize_input(),
  )


def test_registered_local_history_redaction_uses_raw_input_without_preparation() -> None:
  context = object()
  observed: list[Any] = []

  def redact(reference: Any, call: Any) -> RedactionResult:
    observed.append((reference, call))
    return RedactionResult({
      "credential": "<registered-redaction>",
      "request": call.prepared_input["request"],
    })

  declaration = _declaration(ToolApprovalPolicy("never"))
  dispatcher = _local_dispatcher(
    declaration,
    _registry(redaction=redact),
    needs_approval=lambda *_args: False,
    redaction_context_factory=lambda _declaration: context,
  )
  raw_input = {
    "credential": "raw-secret",
    "request": {
      "value": 7,
      "filters": [{"field": "ticker", "values": ["AAPL", "MSFT"]}],
    },
  }

  projected = dispatcher.redact_raw_tool_input_for_history(
    "registered_write",
    raw_input,
  )
  assert projected == {
    "credential": "<registered-redaction>",
    "request": {
      "value": 7,
      "filters": [{"field": "ticker", "values": ["AAPL", "MSFT"]}],
    },
  }
  assert json.loads(json.dumps(projected)) == projected
  assert type(projected["request"]) is dict
  assert type(projected["request"]["filters"]) is list
  assert type(projected["request"]["filters"][0]) is dict
  assert raw_input["credential"] == "raw-secret"
  reference, call = observed[0]
  assert reference == declaration.semantics.redaction_policy
  assert call.identity == declaration.identity
  assert call.prepared_input["credential"] == "raw-secret"
  assert call.prepared_input["request"]["value"] == 7
  assert call.prepared_input["request"]["filters"][0]["values"] == (
    "AAPL",
    "MSFT",
  )
  assert "trusted_dispatch_scope" not in call.prepared_input
  assert call.trusted_context is context


def test_registered_dispatcher_requires_redaction_owner_at_construction() -> None:
  declaration = _declaration(ToolApprovalPolicy("never"))

  with pytest.raises(
    ValueError,
    match="registered tool catalog requires a redaction context factory",
  ):
    ToolDispatcher(
      capability_bind=TEST_CAPABILITY_BIND,
      mcp_client=_NoMcp(),
      local_tool_handlers={"registered_write": _local_handler},
      tool_registration_catalog=ToolRegistrationCatalog((declaration,), ()),
      tool_policy_implementations=_registry(),
      run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    )


def test_registered_durable_approval_receives_exact_policy_redaction(
  tmp_path: Path,
  owner_session_host_policy,
  turn_approval_policy: str,
) -> None:
  captured: dict[str, object] = {}

  class _CapturingDispatcher(ToolDispatcher):
    async def _run_approval_lifecycle(
      self,
      **kwargs: object,
    ) -> dict[str, object]:
      captured.update(kwargs)
      return {
        "approved": True,
        "allow_tool_type": False,
        "tool_input": kwargs["tool_input"],
        "request": SimpleNamespace(
          state="approved", approval_id="approval-1", decision_reason=None, decided_at=None,
        ),
      }

  def redact(_reference: Any, call: Any) -> RedactionResult:
    return RedactionResult({
      "normalized": call.prepared_input["normalized"],
      "credential": "<registered-redaction>",
    })

  declaration = _declaration(
    ToolApprovalPolicy("always"),
    name="memory_write",
  )
  dispatcher = _local_dispatcher(
    declaration,
    _registry(redaction=redact),
    needs_approval=lambda *_args: False,
    dispatcher_cls=_CapturingDispatcher,
  )
  session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  dispatcher._approval_route = DurableLocalApprovalRoute(
    SQLiteApprovalStore(tmp_path / "local-redaction.sqlite3"),
    SingleUserApprovalPolicy(),
    session,
  )
  dispatcher._session = session

  prepared = PreparedToolCall({
    "normalized": True,
    "credential": "raw-secret",
  })
  result = asyncio.run(dispatcher.dispatch_prepared(
    "call-redaction",
    "memory_write",
    prepared,
  ))

  assert result[1] is None, result
  assert result == ({
    "received": {
      "normalized": True,
      "credential": "raw-secret",
    }
  }, None)
  assert captured["approval_args_redacted"] == {
    "normalized": True,
    "credential": "<registered-redaction>",
  }
  assert captured["approval_args_hash"] == hash_approval_arguments(
    prepared.materialize_input()
  )


def test_registered_native_mcp_redaction_delegates_to_live_manager_owner() -> None:
  declaration = _declaration(
    ToolApprovalPolicy("never"),
    route_kind="mcp",
    name="logical_write",
    server_id="logical-server",
  )
  server = RegisteredToolServerDescriptor(
    "logical-server",
    "transport-server",
    30,
    {},
    _ref("session_injection"),
  )
  observed: list[tuple[str, PreparedToolCall]] = []

  class _RegisteredMcp(_NoMcp):
    def is_mcp_tool(self, name: str) -> bool:
      return name == "provider__logical_write"

    def redact_registered_tool_input(
      self,
      exposed_name: str,
      prepared_call: PreparedToolCall,
    ) -> dict[str, object]:
      observed.append((exposed_name, prepared_call))
      return {"credential": "<manager-redaction>"}

  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_RegisteredMcp(),
    tool_registration_catalog=ToolRegistrationCatalog(
      (declaration,),
      (server,),
    ),
    tool_policy_implementations=_registry(),
    redaction_context_factory=lambda _declaration: (_ for _ in ()).throw(
      AssertionError("native MCP redaction cannot use dispatcher context")
    ),
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )
  prepared = PreparedToolCall({"credential": "raw-secret"})

  assert dispatcher.redact_prepared_tool_input(
    "provider__logical_write",
    prepared,
  ) == {"credential": "<manager-redaction>"}
  assert observed == [("provider__logical_write", prepared)]


def test_registered_native_mcp_history_redaction_delegates_raw_input() -> None:
  declaration = _declaration(
    ToolApprovalPolicy("never"),
    route_kind="mcp",
    name="logical_write",
    server_id="logical-server",
  )
  server = RegisteredToolServerDescriptor(
    "logical-server",
    "transport-server",
    30,
    {},
    _ref("session_injection"),
  )
  observed: list[tuple[str, Mapping[str, object]]] = []

  class _RegisteredMcp(_NoMcp):
    def redact_registered_raw_tool_input(
      self,
      exposed_name: str,
      tool_input: Mapping[str, object],
    ) -> dict[str, object]:
      observed.append((exposed_name, tool_input))
      return {"credential": "<manager-redaction>"}

  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_RegisteredMcp(),
    tool_registration_catalog=ToolRegistrationCatalog(
      (declaration,),
      (server,),
    ),
    tool_policy_implementations=_registry(),
    redaction_context_factory=lambda _declaration: (_ for _ in ()).throw(
      AssertionError("native MCP history cannot use dispatcher context")
    ),
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )
  raw_input = {"credential": "raw-secret"}

  assert dispatcher.redact_raw_tool_input_for_history(
    "provider__logical_write",
    raw_input,
  ) == {"credential": "<manager-redaction>"}
  assert observed == [("provider__logical_write", raw_input)]


def test_registered_native_mcp_durable_approval_uses_manager_redaction(
  tmp_path: Path,
  owner_session_host_policy,
  turn_approval_policy: str,
) -> None:
  declaration = _declaration(
    ToolApprovalPolicy("always"),
    route_kind="mcp",
    name="logical_write",
    server_id="logical-server",
  )
  server = RegisteredToolServerDescriptor(
    "logical-server",
    "logical-server",
    30,
    {},
    _ref("session_injection"),
  )
  observed: list[tuple[str, PreparedToolCall]] = []
  captured: dict[str, object] = {}

  class _CapturingDispatcher(ToolDispatcher):
    async def _run_approval_lifecycle(
      self,
      **kwargs: object,
    ) -> dict[str, object]:
      captured.update(kwargs)
      return {
        "approved": True,
        "allow_tool_type": False,
        "tool_input": kwargs["tool_input"],
        "request": SimpleNamespace(
          state="approved", approval_id="approval-1", decision_reason=None, decided_at=None,
        ),
      }

  class _RegisteredMcp(_NoMcp):
    def is_mcp_tool(self, name: str) -> bool:
      return name == "provider__logical_write"

    def uses_registered_tool_catalog(self) -> bool:
      return True

    def get_registered_mcp_tool_descriptor(
      self,
      exposed_name: str,
    ) -> RegisteredMcpToolDescriptor:
      assert exposed_name == "provider__logical_write"
      return _registered_descriptor(exposed_name, declaration, server)

    def redact_registered_tool_input(
      self,
      exposed_name: str,
      prepared_call: PreparedToolCall,
    ) -> dict[str, object]:
      observed.append((exposed_name, prepared_call))
      return {"credential": "<manager-redaction>"}

    def get_server_for_tool(self, name: str) -> str:
      _ = name
      return "logical-server"

    def classify_registered_mcp_prepared_tool_call(
      self,
      exposed_name: str,
      prepared_call: PreparedToolCall,
      trusted_dispatch_scope: object | None,
    ) -> RegisteredMcpDirectToolCall:
      _ = trusted_dispatch_scope
      assert exposed_name == "provider__logical_write"
      return RegisteredMcpDirectToolCall(
        _registered_descriptor(exposed_name, declaration, server),
        prepared_call,
        PlanDecision("none"),
        True,
        None,
      )

    async def call_tool(
      self,
      name: str,
      tool_input: object,
      meta: object | None = None,
      abort_event: asyncio.Event | None = None,
      gateway_session: object | None = None,
      allow_uncertain_replay: bool = True,
      trusted_dispatch_scope: object | None = None,
    ) -> ToolResult:
      _ = (
        name,
        tool_input,
        meta,
        abort_event,
        gateway_session,
        allow_uncertain_replay,
        trusted_dispatch_scope,
      )
      return {"status": "ok"}, None

  dispatcher = _CapturingDispatcher(
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_RegisteredMcp(),
    role="owner",
    needs_approval=lambda *_args: False,
    tool_registration_catalog=ToolRegistrationCatalog(
      (declaration,),
      (server,),
    ),
    tool_policy_implementations=_registry(),
    redaction_context_factory=lambda _declaration: (_ for _ in ()).throw(
      AssertionError("native MCP approval cannot use dispatcher context")
    ),
  )
  session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  dispatcher._approval_route = DurableLocalApprovalRoute(
    SQLiteApprovalStore(tmp_path / "native-redaction.sqlite3"),
    SingleUserApprovalPolicy(),
    session,
  )
  dispatcher._session = session

  prepared = PreparedToolCall({"credential": "raw-secret"})
  result = asyncio.run(dispatcher.dispatch_prepared(
    "call-native-mcp-redaction",
    "provider__logical_write",
    prepared,
    advertised_tool_names={"provider__logical_write"},
  ))

  assert result == ({"status": "ok"}, None)
  assert observed == [("provider__logical_write", prepared)]
  assert captured["approval_args_redacted"] == {
    "credential": "<manager-redaction>",
  }
  assert captured["approval_args_hash"] == hash_approval_arguments(
    prepared.materialize_input()
  )
  assert captured["approval_constraint"] == "fresh_human_owner"


def test_registered_raw_patch_approval_display_is_bounded_and_hash_is_exact(
  tmp_path: Path,
  owner_session_host_policy,
  turn_approval_policy: str,
) -> None:
  declaration = _declaration(
    ToolApprovalPolicy("always"),
    route_kind="mcp",
    name="apply_patch_ops",
    server_id="logical-server",
    planning_policy=_ref("planning", "raw-patch-ops"),
  )
  server = RegisteredToolServerDescriptor(
    "logical-server",
    "logical-server",
    30,
    {},
    _ref("session_injection"),
  )
  whole_filing = "filing text. " * 31_000
  approval_arguments = {
    "research_file_id": 29,
    "requested_ops": [{"op": "register_sources", "quote": "an exact quote"}],
    "canonical_ops": {
      "sources": [{"id": "src_1", "excerpts": [{"text": whole_filing}]}],
    },
  }
  prepared_authorization = RegisteredMcpRawPatchAuthorization(
    approval_identity={"identity_source": "reviewed_change_binding"},
    approval_arguments=approval_arguments,
    approval_arguments_hash=sha256_args(approval_arguments),
    prepared_payload=b'{"prepared":true}',
  )
  captured: dict[str, object] = {}

  class _CapturingDispatcher(ToolDispatcher):
    async def _run_approval_lifecycle(
      self,
      **kwargs: object,
    ) -> dict[str, object]:
      captured.update(kwargs)
      # The request is captured; the lifecycle's outcome is not under test.
      raise RuntimeError("stop after capturing the approval arguments")

  class _RegisteredMcp(_NoMcp):
    def is_mcp_tool(self, name: str) -> bool:
      return name == "provider__apply_patch_ops"

    def uses_registered_tool_catalog(self) -> bool:
      return True

    def get_registered_mcp_tool_descriptor(
      self,
      exposed_name: str,
    ) -> RegisteredMcpToolDescriptor:
      return _registered_descriptor(exposed_name, declaration, server)

    def get_server_for_tool(self, name: str) -> str:
      _ = name
      return "logical-server"

    def classify_registered_mcp_prepared_tool_call(
      self,
      exposed_name: str,
      prepared_call: PreparedToolCall,
      trusted_dispatch_scope: object | None,
    ) -> RegisteredMcpPlannedToolCall:
      _ = trusted_dispatch_scope
      return RegisteredMcpPlannedToolCall(
        _registered_descriptor(exposed_name, declaration, server),
        prepared_call,
        PlanDecision("prepared_plan", prepared_plan={"plan": 1}),
        prepared_authorization,
        None,
      )

    async def call_tool(
      self,
      name: str,
      tool_input: object,
      meta: object | None = None,
      abort_event: asyncio.Event | None = None,
      gateway_session: object | None = None,
      allow_uncertain_replay: bool = True,
      trusted_dispatch_scope: object | None = None,
    ) -> ToolResult:
      _ = (
        name,
        tool_input,
        meta,
        abort_event,
        gateway_session,
        allow_uncertain_replay,
        trusted_dispatch_scope,
      )
      return {"status": "ok"}, None

  dispatcher = _CapturingDispatcher(
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_RegisteredMcp(),
    role="owner",
    needs_approval=lambda *_args: False,
    tool_registration_catalog=ToolRegistrationCatalog(
      (declaration,),
      (server,),
    ),
    tool_policy_implementations=_registry(planning_policy_id="raw-patch-ops"),
    redaction_context_factory=lambda _declaration: None,
  )
  session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  dispatcher._approval_route = DurableLocalApprovalRoute(
    SQLiteApprovalStore(tmp_path / "raw-patch-display.sqlite3"),
    SingleUserApprovalPolicy(),
    session,
  )
  dispatcher._session = session

  asyncio.run(dispatcher.dispatch_prepared(
    "call-raw-patch-display",
    "provider__apply_patch_ops",
    PreparedToolCall({"research_file_id": 29, "ops": []}),
    advertised_tool_names={"provider__apply_patch_ops"},
  ))

  display = captured["approval_args_redacted"]
  assert isinstance(display, dict)
  assert len(json.dumps(display)) < 16 * 1024
  assert display["requested_ops"] == approval_arguments["requested_ops"]
  text = display["canonical_ops"]["sources"][0]["excerpts"][0]["text"]
  assert text.startswith("filing text. ")
  assert f"{len(whole_filing)} chars" in text
  assert hashlib.sha256(whole_filing.encode()).hexdigest() in text
  assert captured["approval_args_hash"] == sha256_args(approval_arguments)


def test_planned_write_timeout_classification_does_not_require_plan_cache_key(
  turn_approval_policy: str,
) -> None:
  def cache_key(_reference: Any, _call: Any) -> str:
    raise AssertionError("the exact plan does not exist during classification")

  declaration = _declaration(
    ToolApprovalPolicy(
      "always",
      cache_key=_ref("approval_cache_key", "prepared-plan"),
    ),
    planning_policy=_ref("planning", "change-set"),
  )
  dispatcher = _local_dispatcher(
    declaration,
    _registry(
      cache_key=cache_key,
      cache_key_policy_id="prepared-plan",
      planning_policy_id="change-set",
    ),
    needs_approval=lambda *_args: (_ for _ in ()).throw(
      AssertionError("registered calls cannot consult legacy approval policy")
    ),
  )

  assert dispatcher.requires_approval_prepared(
    "registered_write",
    PreparedToolCall({"value": 1}),
  ) is True


def test_registered_local_outcome_uses_the_exact_declaration_policy() -> None:
  calls: list[tuple[Any, Any]] = []

  def outcome(reference: Any, call: Any) -> str:
    calls.append((reference, call))
    return "error_semantic"

  declaration = _declaration(ToolApprovalPolicy("never"))
  dispatcher = _local_dispatcher(
    declaration,
    _registry(outcome=outcome),
    needs_approval=lambda *_args: False,
  )

  assert dispatcher.settle_tool_result(
    "registered_write",
    None,
    {"status": "success"},
    None,
    prepared_call=PreparedToolCall({"status": "success"}),
  ).outcome == "error_semantic"
  assert calls[0][0] == declaration.semantics.outcome_policy
  assert calls[0][1].result == {"status": "success"}


def test_catalogless_dispatcher_preserves_generic_outcome_behavior() -> None:
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NoMcp(),
    local_tool_handlers={"legacy_read": _local_handler},
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  assert dispatcher.settle_tool_result(
    "legacy_read",
    None,
    {"status": "error", "error": {"code": "not_found"}},
    None,
    prepared_call=PreparedToolCall({}),
  ).outcome == "error_semantic"


def test_registered_mcp_outcome_resolves_exact_exposed_route_with_same_names() -> None:
  declaration_a = _declaration(
    ToolApprovalPolicy("never"),
    route_kind="mcp",
    name="logical_read",
    server_id="server-a",
    outcome_policy=_ref("outcome", "outcome-a"),
  )
  declaration_b = _declaration(
    ToolApprovalPolicy("never"),
    route_kind="mcp",
    name="logical_read",
    server_id="server-b",
    outcome_policy=_ref("outcome", "outcome-b"),
  )
  servers = (
    RegisteredToolServerDescriptor(
      "server-a", "server-a", 30, {}, _ref("session_injection")
    ),
    RegisteredToolServerDescriptor(
      "server-b", "server-b", 30, {}, _ref("session_injection")
    ),
  )
  declarations = {
    "provider_a__logical_read": declaration_a,
    "provider_b__logical_read": declaration_b,
  }

  class _RegisteredMcp(_NoMcp):
    def is_mcp_tool(self, name: str) -> bool:
      return name in declarations

    def uses_registered_tool_catalog(self) -> bool:
      return True

    def get_registered_mcp_tool_descriptor(
      self,
      exposed_name: str,
    ) -> RegisteredMcpToolDescriptor:
      declaration = declarations[exposed_name]
      server = servers[0] if declaration is declaration_a else servers[1]
      return _registered_descriptor(exposed_name, declaration, server)

  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_RegisteredMcp(),
    tool_registration_catalog=ToolRegistrationCatalog(
      (declaration_a, declaration_b),
      servers,
    ),
    tool_policy_implementations=_registry(extra_outcomes=(
      ("outcome-a", lambda _ref, _call: "ok"),
      ("outcome-b", lambda _ref, _call: "error_semantic"),
    )),
    redaction_context_factory=lambda _declaration: None,
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  assert dispatcher.settle_tool_result(
    "provider_a__logical_read",
    None,
    {"status": "same"},
    None,
    prepared_call=PreparedToolCall({}),
  ).outcome == "ok"
  assert dispatcher.settle_tool_result(
    "provider_b__logical_read",
    None,
    {"status": "same"},
    None,
    prepared_call=PreparedToolCall({}),
  ).outcome == "error_semantic"




@pytest.mark.parametrize(
  "turn_approval_policy",
  ["approve_all", "ask_all"],
  indirect=True,
)
def test_registered_code_execute_pure_transform_never_emits_approval_card(
  turn_approval_policy: str,
) -> None:
  declaration = _declaration(
    ToolApprovalPolicy("never"),
    name="code_execute",
    effect="pure_transform",
    input_preparation_policy=_ref("input_preparation", "code-execution-backend"),
  )
  approval = LedgerApproval("auto_deny")

  dispatcher = _local_dispatcher(
    declaration,
    _registry(input_preparation_policy_id="code-execution-backend"),
    needs_approval=lambda *_args: True,
    approval_route=approval.route,
  )

  result = asyncio.run(dispatcher.dispatch_prepared(
    "call-code",
    "code_execute",
    PreparedToolCall({"code": "result = 1 + 1"}, "sandbox"),
  ))

  assert result == ({"received": {"code": "result = 1 + 1"}}, None)
  assert approval.policy.requests == []


def test_registered_write_mode_never_still_asks_under_ask_all(
  turn_approval_policy: str,
) -> None:
  declaration = _declaration(
    ToolApprovalPolicy("never"),
    effect="state_write",
  )
  approval = LedgerApproval("auto_approve")
  executed: list[dict[str, Any]] = []

  async def handler(tool_input: dict[str, Any], **_kwargs: Any):
    executed.append(tool_input)
    return tool_input, None

  dispatcher = _local_dispatcher(
    declaration,
    _registry(),
    needs_approval=lambda *_args: False,
    approval_route=approval.route,
    local_handler=handler,
  )

  result = asyncio.run(dispatcher.dispatch_prepared(
    "call-write",
    "registered_write",
    PreparedToolCall({"value": 7}),
  ))

  assert result == ({"value": 7}, None)
  assert len(approval.policy.requests) == 1
  request = approval.policy.requests[0]
  assert request.tool_name == "registered_write"
  assert request.tool_class == "state_write"
  assert request.blast_radius_summary == "state_write:registered_write"
  from agent_gateway.approval_remote import encode_operation_call, parse_remote_request
  op, decoded = parse_remote_request(
    encode_operation_call("request.create", {"request": request}),
    url_operation="request.create",
  )
  assert op == "request.create" and decoded["request"].tool_class == "state_write"
  assert executed == [{"value": 7}]


@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all"], indirect=True,
)
def test_registered_never_executes_without_legacy_approval_policy(
  turn_approval_policy: str,
) -> None:
  declaration = _declaration(ToolApprovalPolicy(mode="never"))
  dispatcher = _local_dispatcher(
    declaration,
    _registry(),
    needs_approval=lambda *_args: (_ for _ in ()).throw(
      AssertionError("registered calls cannot consult legacy approval policy")
    ),
  )

  result = asyncio.run(dispatcher.dispatch_prepared(
    "call-1",
    "registered_write",
    PreparedToolCall({"value": 7}),
  ))

  assert result == ({"received": {"value": 7}}, None)


class _OwnerOnlyLedger:
  """A real ledger and the real single-user policy, owned by one human session."""

  def __init__(
    self,
    tmp_path: Path,
    *,
    policy_type: type[SingleUserApprovalPolicy] = SingleUserApprovalPolicy,
  ) -> None:
    self.session = SessionStore(ttl=3600).create_session(
      api_key_hash="hash",
      user_id="alice",
      role="owner",
    )
    self.session.signed_in_person = True
    self.store = SQLiteApprovalStore(tmp_path / "owner-only.sqlite3")
    self.policy = policy_type(store=self.store)
    self.route = DurableLocalApprovalRoute(self.store, self.policy, self.session)
    self.app_state = SimpleNamespace(
      gateway_approval_store=self.store,
      gateway_approval_policy=self.policy,
    )

  async def wait_pending(
    self,
    task: asyncio.Task[Any],
    tool_call_id: str,
  ) -> dict[str, Any]:
    for _ in range(2000):
      for approval_id, pending in self.session.pending_tools.items():
        request = await self.store.get(approval_id)
        if request is not None and request.tool_call_id == tool_call_id:
          return pending
      if task.done():
        raise AssertionError(f"call finished without asking: {task.result()!r}")
      await asyncio.sleep(0.001)
    raise AssertionError("approval request was not queued")

  async def request(self, tool_call_id: str) -> ApprovalRequest:
    for approval_id in self.session.pending_tools:
      request = await self.store.get(approval_id)
      if request is not None and request.tool_call_id == tool_call_id:
        return request
    raise AssertionError(f"No pending approval for {tool_call_id}")

  async def vote(
    self,
    tool_call_id: str,
    *,
    approved: bool = True,
    allow_tool_type: bool = False,
    caller_kind: str = "human",
  ) -> Any:
    """Vote through the real approval door, as a caller of the given kind."""

    request = await self.request(tool_call_id)
    pending = self.session.pending_tools[request.approval_id]
    self.session.signed_in_person = caller_kind == "human"
    return await tool_approval_response(
      cast(Any, SimpleNamespace(
        headers={"Authorization": "Bearer test"},
        app=SimpleNamespace(state=self.app_state),
      )),
      ToolApprovalRequest(
        tool_call_id=tool_call_id,
        nonce=pending["nonce"],
        approved=approved,
        allow_tool_type=allow_tool_type,
      ),
      auth=cast(Any, SimpleNamespace(
        verify_token_caller_kind=lambda _token: (self.session, caller_kind),
      )),
      record_vote_and_unblock=_record_vote_and_unblock,
    )

  def grant_rows(self) -> list[tuple[str, str]]:
    connection = sqlite3.connect(self.store.path)
    try:
      return [
        (str(row[0]), str(row[1]))
        for row in connection.execute(
          "SELECT tool_name, granted_via_approval_id FROM persistent_grants"
        )
      ]
    finally:
      connection.close()


class _GrantingSingleUserPolicy(SingleUserApprovalPolicy):
  """The single-user decision, with the lasting grant a standard ask may offer.

  It also honours a grant an earlier standard ask minted, as a policy that
  reuses approvals does.
  """

  async def decide(self, **kwargs: Any) -> ApprovalDecision:
    decision = await super().decide(**kwargs)
    request: ApprovalRequest = kwargs["request"]
    scope = request.approval_reuse_key or "registered_write"
    assert self._store is not None
    grant = await self._store.find_persistent_grant(
      user_id=request.user_id,
      tool_name=request.tool_name,
      scope_hint=scope,
      approval_constraint=request.approval_constraint,
      approval_reuse_mode=request.approval_reuse_mode,
      approval_reuse_key=request.approval_reuse_key,
    )
    if grant is not None:
      return replace(
        decision,
        outcome="auto_approve",
        grant_reference=grant.grant_id,
        reason="a lasting grant covers this call",
      )
    return replace(
      decision,
      allow_persistent_grant=True,
      persistent_grant_scope_hint=scope,
    )


class _RecordingSingleUserPolicy(SingleUserApprovalPolicy):
  """The single-user decision, keeping every request it was asked about."""

  def __init__(self, *, store: Any | None = None) -> None:
    super().__init__(store=store)
    self.requests: list[ApprovalRequest] = []

  async def decide(self, **kwargs: Any) -> ApprovalDecision:
    self.requests.append(kwargs["request"])
    return await super().decide(**kwargs)


def _owner_only_dispatcher(
  ledger: _OwnerOnlyLedger,
  approval: ToolApprovalPolicy,
  executed: list[dict[str, Any]],
) -> ToolDispatcher:
  async def handler(tool_input: dict[str, Any], **_kwargs: Any):
    executed.append(tool_input)
    return tool_input, None

  dispatcher = _local_dispatcher(
    _declaration(approval, effect="state_write"),
    _registry(),
    needs_approval=lambda *_args: False,
    approval_route=ledger.route,
    local_handler=handler,
  )
  dispatcher._session = ledger.session
  return dispatcher


def _call(dispatcher: ToolDispatcher, tool_call_id: str, value: int) -> Any:
  return dispatcher.dispatch_prepared(
    tool_call_id,
    "registered_write",
    PreparedToolCall({"value": value}),
  )


@pytest.mark.usefixtures("owner_session_host_policy")
@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all", "ask_all"], indirect=True,
)
def test_always_registration_asks_its_owner_under_every_setting(
  tmp_path: Path,
  turn_approval_policy: str,
) -> None:
  ledger = _OwnerOnlyLedger(tmp_path)
  executed: list[dict[str, Any]] = []
  dispatcher = _owner_only_dispatcher(ledger, ToolApprovalPolicy("always"), executed)

  async def run() -> tuple[ApprovalRequest, Any, ApprovalRequest]:
    task = asyncio.create_task(_call(dispatcher, "call-owner", 7))
    await ledger.wait_pending(task, "call-owner")
    asked = await ledger.request("call-owner")
    assert executed == []
    assert (await ledger.vote("call-owner")).status_code == 200
    result = await asyncio.wait_for(task, timeout=5)
    decided = await ledger.store.get(asked.approval_id)
    assert decided is not None
    return asked, result, decided

  asked, result, decided = asyncio.run(run())

  assert asked.state == "pending_user"
  assert asked.authorization_mode == "HUMAN"
  assert asked.approval_constraint == "fresh_human_owner"
  assert asked.required_owner_user_id == ledger.session.owner_user_id == "alice"
  assert result == ({"value": 7}, None)
  assert executed == [{"value": 7}]
  assert decided.state == "approved"
  assert decided.decider_id == "alice"
  assert approval_is_executable(decided) is True


@pytest.mark.usefixtures("owner_session_host_policy")
@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all", "ask_all"], indirect=True,
)
def test_always_registration_mints_no_grant_and_never_reuses_an_approval(
  tmp_path: Path,
  turn_approval_policy: str,
) -> None:
  ledger = _OwnerOnlyLedger(tmp_path, policy_type=_GrantingSingleUserPolicy)
  executed: list[dict[str, Any]] = []
  dispatcher = _owner_only_dispatcher(
    ledger,
    ToolApprovalPolicy("always", cache_key=_ref("approval_cache_key")),
    executed,
  )

  async def run() -> list[Any]:
    results = []
    for index, tool_call_id in enumerate(("call-first", "call-second")):
      task = asyncio.create_task(_call(dispatcher, tool_call_id, index))
      await ledger.wait_pending(task, tool_call_id)
      assert (
        await ledger.vote(tool_call_id, allow_tool_type=True)
      ).status_code == 200
      results.append(await asyncio.wait_for(task, timeout=5))
    return results

  results = asyncio.run(run())

  assert results == [({"value": 0}, None), ({"value": 1}, None)]
  assert executed == [{"value": 0}, {"value": 1}]
  assert ledger.grant_rows() == []


@pytest.mark.usefixtures("owner_session_host_policy")
@pytest.mark.parametrize(
  "turn_approval_policy", ["ask_all"], indirect=True,
)
def test_standard_registration_with_a_cache_key_still_mints_the_grant_it_is_offered(
  tmp_path: Path,
  turn_approval_policy: str,
) -> None:
  """The owner-only grant test is not vacuous: the same ledger grants a standard ask."""

  ledger = _OwnerOnlyLedger(tmp_path, policy_type=_GrantingSingleUserPolicy)
  executed: list[dict[str, Any]] = []
  dispatcher = _owner_only_dispatcher(
    ledger,
    ToolApprovalPolicy(
      "predicate",
      predicate=_ref("approval_predicate"),
      cache_key=_ref("approval_cache_key"),
    ),
    executed,
  )

  async def run() -> list[Any]:
    task = asyncio.create_task(_call(dispatcher, "call-first", 0))
    await ledger.wait_pending(task, "call-first")
    assert (
      await ledger.vote("call-first", allow_tool_type=True)
    ).status_code == 200
    first = await asyncio.wait_for(task, timeout=5)
    second = await asyncio.wait_for(_call(dispatcher, "call-second", 1), timeout=5)
    return [first, second]

  results = asyncio.run(run())

  assert results == [({"value": 0}, None), ({"value": 1}, None)]
  assert executed == [{"value": 0}, {"value": 1}]
  assert len(ledger.grant_rows()) == 1


@pytest.mark.usefixtures("owner_session_host_policy")
@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all"], indirect=True,
)
def test_agent_caller_vote_on_an_owner_only_request_records_nothing(
  tmp_path: Path,
  turn_approval_policy: str,
) -> None:
  ledger = _OwnerOnlyLedger(tmp_path)
  executed: list[dict[str, Any]] = []
  dispatcher = _owner_only_dispatcher(ledger, ToolApprovalPolicy("always"), executed)

  async def run() -> tuple[int, ApprovalRequest, Any]:
    task = asyncio.create_task(_call(dispatcher, "call-agent", 7))
    await ledger.wait_pending(task, "call-agent")
    refused = await ledger.vote("call-agent", caller_kind="agent")
    after_refusal = await ledger.request("call-agent")
    assert task.done() is False
    assert executed == []
    assert (await ledger.vote("call-agent")).status_code == 200
    return refused.status_code, after_refusal, await asyncio.wait_for(task, timeout=5)

  refused_status, after_refusal, result = asyncio.run(run())

  assert refused_status == 403
  assert after_refusal.state == "pending_user"
  assert after_refusal.decider_id is None
  assert result == ({"value": 7}, None)
  assert executed == [{"value": 7}]


@pytest.mark.usefixtures("owner_session_host_policy")
@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all"], indirect=True,
)
def test_owner_only_request_approved_by_another_decider_does_not_execute(
  tmp_path: Path,
  turn_approval_policy: str,
) -> None:
  ledger = _OwnerOnlyLedger(tmp_path)
  executed: list[dict[str, Any]] = []
  dispatcher = _owner_only_dispatcher(ledger, ToolApprovalPolicy("always"), executed)

  async def run() -> tuple[Any, ApprovalRequest]:
    task = asyncio.create_task(_call(dispatcher, "call-other", 7))
    pending = await ledger.wait_pending(task, "call-other")
    asked = await ledger.request("call-other")
    await _record_vote_and_unblock(
      target_session=ledger.session,
      pending_entry=pending,
      tool_call_id="call-other",
      nonce=pending["nonce"],
      decider_id="mallory",
      decider_role="owner",
      caller_kind="human",
      approved=True,
      allow_tool_type=False,
      reason=None,
      app_state=ledger.app_state,
    )
    result = await asyncio.wait_for(task, timeout=5)
    decided = await ledger.store.get(asked.approval_id)
    assert decided is not None
    return result, decided

  result, decided = asyncio.run(run())

  assert result[0] is None
  assert result[1]["code"] == "user_denied"
  assert executed == []
  assert decided.decider_id == "mallory"
  assert approval_is_executable(decided) is False


@pytest.mark.usefixtures("owner_session_host_policy")
@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all"], indirect=True,
)
def test_never_registration_is_not_owner_only(
  tmp_path: Path,
  turn_approval_policy: str,
) -> None:
  ledger = _OwnerOnlyLedger(tmp_path, policy_type=_RecordingSingleUserPolicy)
  executed: list[dict[str, Any]] = []
  dispatcher = _owner_only_dispatcher(ledger, ToolApprovalPolicy("never"), executed)

  result = asyncio.run(asyncio.wait_for(_call(dispatcher, "call-never", 7), timeout=5))

  assert result == ({"value": 7}, None)
  assert executed == [{"value": 7}]
  assert cast(_RecordingSingleUserPolicy, ledger.policy).requests == []
  assert ledger.session.pending_tools == {}


@pytest.mark.parametrize(
  ("approval_mode", "constraint"),
  [
    ("always", "fresh_human_owner"),
    ("never", "standard"),
    ("predicate", "standard"),
    (None, "standard"),
  ],
)
def test_resolve_approval_constraint_reads_the_registered_mode(
  owner_session_host_policy: Any,
  approval_mode: str | None,
  constraint: str,
) -> None:
  registrations = {
    ("registered_write", None): approval_mode,
    ("mcp_write", "srv"): "always",
    ("mcp_read", "srv"): "never",
  }
  owner_session_host_policy.get_tool_registration_approval_mode = (
    lambda name, *, runtime_server=None: registrations.get((name, runtime_server))
  )

  assert resolve_approval_constraint("registered_write") == constraint
  assert resolve_approval_constraint(
    "mcp__srv__mcp_write",
    policy_tool_name="mcp_write",
    runtime_server="srv",
  ) == "fresh_human_owner"
  assert resolve_approval_constraint(
    "mcp__srv__mcp_read",
    policy_tool_name="mcp_read",
    runtime_server="srv",
  ) == "standard"
  assert resolve_approval_constraint("unregistered_tool") == "standard"


@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all"], indirect=True,
)
def test_by_name_owner_callback_asks_for_an_owner_only_registration(
  owner_session_host_policy: Any,
  turn_approval_policy: str,
) -> None:
  owner_session_host_policy.get_local_tool_registration_effect = (
    lambda name: "state_write" if name == "registered_write" else None
  )
  owner_session_host_policy.get_tool_registration_approval_mode = (
    lambda name, *, runtime_server=None: (
      "always" if name == "registered_write" else None
    )
  )

  assert requires_approval("registered_write") is True
  assert requires_approval("unregistered_tool") is False


class _StateWriteDispatcher(ToolDispatcher):
  def _resolve_tool_class(self, tool_name: str) -> Any:
    _ = tool_name
    return "state_write"


def _catalogless_owner_only_dispatcher(
  ledger: _OwnerOnlyLedger,
  host_policy: Any,
  executed: list[dict[str, Any]],
) -> ToolDispatcher:
  """A dispatcher with no catalog, over a host policy registering `registered_write` owner-only."""

  host_policy.get_local_tool_registration_effect = (
    lambda name: "state_write" if name == "registered_write" else None
  )
  host_policy.get_tool_registration_approval_mode = (
    lambda name, *, runtime_server=None: (
      "always" if name == "registered_write" else None
    )
  )

  async def handler(tool_input: dict[str, Any], **_kwargs: Any):
    executed.append(tool_input)
    return tool_input, None

  dispatcher = _StateWriteDispatcher(
    run_context=run_context_for_test(
      registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    ),
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NoMcp(),
    local_tool_handlers={"registered_write": handler},
    needs_approval=requires_approval,
    approval_route=ledger.route,
    role="owner",
    get_tool_definitions=lambda: [{
      "name": "registered_write",
      "input_schema": {"type": "object"},
    }],
  )
  dispatcher._session = ledger.session
  return dispatcher


@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all"], indirect=True,
)
def test_catalogless_call_of_an_owner_only_registration_asks_its_owner(
  tmp_path: Path,
  owner_session_host_policy: Any,
  turn_approval_policy: str,
) -> None:
  ledger = _OwnerOnlyLedger(tmp_path)
  executed: list[dict[str, Any]] = []
  dispatcher = _catalogless_owner_only_dispatcher(
    ledger, owner_session_host_policy, executed,
  )

  async def run() -> tuple[ApprovalRequest, Any]:
    task = asyncio.create_task(
      dispatcher.dispatch("call-bare", "registered_write", {"value": 7}),
    )
    await ledger.wait_pending(task, "call-bare")
    asked = await ledger.request("call-bare")
    assert executed == []
    assert (await ledger.vote("call-bare")).status_code == 200
    return asked, await asyncio.wait_for(task, timeout=5)

  asked, result = asyncio.run(run())

  assert asked.approval_constraint == "fresh_human_owner"
  assert asked.required_owner_user_id == "alice"
  assert result == ({"value": 7}, None)
  assert executed == [{"value": 7}]


class _AutoApprovingSingleUserPolicy(SingleUserApprovalPolicy):
  """A swapped policy that settles every request itself and offers a lasting grant."""

  async def decide(self, **kwargs: Any) -> ApprovalDecision:
    request: ApprovalRequest = kwargs["request"]
    return ApprovalDecision(
      outcome="auto_approve",
      reason="settled by the swapped policy",
      allow_persistent_grant=True,
      persistent_grant_scope_hint=request.approval_reuse_key or "registered_write",
      policy_id=self.policy_id,
      policy_version=self.policy_version,
    )


@pytest.mark.parametrize("route", ["registered", "catalogless"])
@pytest.mark.parametrize(
  "turn_approval_policy", ["approve_all", "ask_all"], indirect=True,
)
def test_owner_only_request_is_asked_and_stored_unreusable_whatever_the_policy_decides(
  tmp_path: Path,
  owner_session_host_policy: Any,
  turn_approval_policy: str,
  route: str,
) -> None:
  ledger = _OwnerOnlyLedger(tmp_path, policy_type=_AutoApprovingSingleUserPolicy)
  executed: list[dict[str, Any]] = []
  if route == "registered":
    dispatcher = _owner_only_dispatcher(
      ledger,
      ToolApprovalPolicy("always", cache_key=_ref("approval_cache_key")),
      executed,
    )
    call = _call(dispatcher, "call-swapped", 7)
  else:
    dispatcher = _catalogless_owner_only_dispatcher(
      ledger, owner_session_host_policy, executed,
    )
    call = dispatcher.dispatch("call-swapped", "registered_write", {"value": 7})

  async def run() -> tuple[ApprovalRequest, Any]:
    task = asyncio.create_task(call)
    await ledger.wait_pending(task, "call-swapped")
    asked = await ledger.request("call-swapped")
    assert executed == []
    assert (await ledger.vote("call-swapped", allow_tool_type=True)).status_code == 200
    return asked, await asyncio.wait_for(task, timeout=5)

  asked, result = asyncio.run(run())

  assert asked.state == "pending_user"
  assert asked.authorization_mode == "HUMAN"
  assert asked.approval_constraint == "fresh_human_owner"
  assert asked.approval_reuse_mode == "disabled"
  assert asked.approval_reuse_key is None
  assert asked.persistent_grant_scope is None
  assert result == ({"value": 7}, None)
  assert executed == [{"value": 7}]
  assert ledger.grant_rows() == []


# ---------------------------------------------------------------------------
# A money call carries its owner's decision: the chat door's claim.
# ---------------------------------------------------------------------------

_FORGED_META = {
  "hank/approval-id": "forged-approval",
  "hank/approval-claim": "forged-claim",
  "hank/cancel-instruction-id": "forged-instruction",
  "user_id": 7,
}


def _money_dispatcher(mcp: RecordingRiskMcp, route: Any = None) -> ToolDispatcher:
  return ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp,
    role="owner",
    needs_approval=lambda *_args, **_kwargs: False,
    approval_route=route,
    run_context=run_context_for_test(
      registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
    ),
  )


@pytest.mark.parametrize(
  "reply",
  [({"status": "success"}, None), (None, {"code": "risk_refused", "message": "no"})],
  ids=["accepted", "refused"],
)
def test_approved_money_call_names_its_claim_to_risk_and_runs_once(
  tmp_path: Path,
  owner_session_host_policy: Any,
  reply: tuple[Any, Any],
) -> None:
  """Chat door: park, owner approves, the continuation claims and sends."""

  declare_money_policy(owner_session_host_policy)

  async def scenario() -> None:
    harness = money_call_harness(tmp_path, RecordingRiskMcp(reply=reply))
    park = await harness.park("call-money", {"preview_id": "p1"})
    await harness.decide(park)
    assert harness.mcp.sent == []
    first = await harness.execute(park)
    assert first == reply
    [sent] = harness.mcp.sent
    token = harness.ledger_claim_token(park.approval_id)
    assert token
    # Both keys carry the claim's values, beside the arguments and never in them.
    assert sent["meta"]["hank/approval-id"] == park.approval_id
    assert sent["meta"]["hank/approval-claim"] == token
    assert "hank/cancel-instruction-id" not in sent["meta"]
    assert sent["arguments"] == {"preview_id": "p1"}
    # The attempt is spent: running the decided call again sends nothing more.
    await harness.execute(park)
    assert len(harness.mcp.sent) == 1

  asyncio.run(scenario())


def test_money_call_with_no_captured_approval_is_refused_before_send(
  owner_session_host_policy: Any,
) -> None:
  """Every dispatch that holds no claim refuses a money call, whatever it asked."""

  declare_money_policy(owner_session_host_policy)
  mcp = RecordingRiskMcp()
  dispatcher = _money_dispatcher(mcp)

  async def scenario() -> None:
    result, error = await dispatcher.dispatch(
      "call-money", MONEY_TOOL, {"preview_id": "p1"},
      advertised_tool_names=frozenset({MONEY_TOOL}),
    )
    assert result is None
    assert error is not None
    assert error["code"] == "money_call_without_captured_approval"
    assert error["data"]["next_call"]
    assert mcp.sent == []
    # A call that is not a money call is untouched, and carries no approval keys.
    result, error = await dispatcher.dispatch(
      "call-read", READ_TOOL, {"ticker": "SGOV"},
      advertised_tool_names=frozenset({READ_TOOL}),
    )
    assert error is None
    [sent] = mcp.sent
    assert sent["name"] == READ_TOOL
    assert not {"hank/approval-id", "hank/approval-claim"} & set(sent["meta"])

  asyncio.run(scenario())


def test_a_money_call_whose_meta_forges_the_approval_keys_and_has_no_claim_is_refused(
  owner_session_host_policy: Any,
) -> None:
  declare_money_policy(owner_session_host_policy)
  mcp = RecordingRiskMcp()
  dispatcher = _money_dispatcher(mcp)

  result, error = asyncio.run(
    dispatcher._call_mcp_tool(
      MONEY_TOOL, {"preview_id": "p1"}, meta=dict(_FORGED_META),
      invocation_report=McpInvocationReport(certainty="settled"),
    )
  )

  assert result is None
  assert error is not None
  assert error["code"] == "money_call_without_captured_approval"
  assert mcp.sent == []


def test_a_captured_money_call_whose_meta_forges_the_approval_keys_sends_the_claims_values(
  owner_session_host_policy: Any,
) -> None:
  declare_money_policy(owner_session_host_policy)
  mcp = RecordingRiskMcp()
  dispatcher = _money_dispatcher(mcp)

  async def scenario() -> None:
    await dispatcher._call_mcp_tool(
      MONEY_TOOL, {"preview_id": "p1"}, meta=dict(_FORGED_META),
      claim=_ExecutionClaim("approval-1", "token-1"),
      invocation_report=McpInvocationReport(certainty="settled"),
    )
    # A call that is not a money call drops the forged keys and sets none.
    await dispatcher._call_mcp_tool(
      READ_TOOL, {"ticker": "SGOV"}, meta=dict(_FORGED_META),
      claim=_ExecutionClaim("approval-1", "token-1"),
      invocation_report=McpInvocationReport(certainty="settled"),
    )

  asyncio.run(scenario())

  money, read = mcp.sent
  assert money["meta"] == {
    "hank/approval-id": "approval-1",
    "hank/approval-claim": "token-1",
    "user_id": 7,
  }
  assert read["meta"] == {"user_id": 7}
  assert "token-1" not in repr(_ExecutionClaim("approval-1", "token-1"))


@pytest.mark.parametrize(
  "reply",
  [({"status": "success"}, None), (None, {"code": "risk_refused", "message": "no"})],
  ids=["accepted", "refused"],
)
def test_an_approved_money_calls_claim_is_written_nowhere_but_the_ledger(
  tmp_path: Path,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  capfd: pytest.CaptureFixture[str],
  reply: tuple[Any, Any],
) -> None:
  """The instance's whole data root, logs, output and the model's view hold it once.

  Chat door: the ledger, the approval audit trail, the session's durable
  journal, the dispatcher's events, every log record at DEBUG, stdout, stderr
  and the tool result. The one allowed copy is the keeper's own, the ledger's
  ``execution_claim_token``; the stub Risk is sent the same value in metadata.
  """

  declare_money_policy(owner_session_host_policy)
  data_root = tmp_path / "data"
  data_root.mkdir()
  for key, relative in (
    ("USER_DATA_DIR", ""),
    ("AGENT_SESSION_LOG_BASE_DIR", "sessions"),
    ("AGENT_GATEWAY_AUTONOMOUS_LOG_DIR", "autonomous"),
    ("HANK_SPEND_LEDGER_PATH", "spend/api_spend.sqlite"),
  ):
    monkeypatch.setenv(key, str(data_root / relative) if relative else str(data_root))
  caplog.set_level(logging.DEBUG)
  subsystem = build_approval_subsystem(
    db_path=data_root / "approvals.sqlite3",
    audit_writer=JSONLAuditWriter(data_root / "audit"),
    audit_hmac_secret=b"k" * 32,
    audit_hmac_key_id="k1",
    notification_sender=None,
    notification_destination_resolver=None,
  )

  async def scenario() -> tuple[Any, Any, str]:
    harness = money_call_harness(
      data_root, RecordingRiskMcp(reply=reply), store=subsystem.store,
      session_log=data_root / "sessions" / "chat.jsonl",
    )
    park = await harness.park("call-money", {"preview_id": "p1"})
    await harness.decide(park)
    result = await harness.execute(park)
    token = harness.ledger_claim_token(park.approval_id)
    assert token
    return harness, result, token

  harness, result, token = asyncio.run(scenario())

  [sent] = harness.mcp.sent
  assert sent["meta"]["hank/approval-claim"] == token
  checkpoint_ledger(data_root / "approvals.sqlite3")
  captured = capfd.readouterr()
  outputs = [
    ("log records", caplog.text),
    ("stdout", captured.out),
    ("stderr", captured.err),
    ("tool result", jsonable(result)),
    ("events", jsonable([entry.event for entry in harness.event_log.entries])),
  ]
  assert scan_for_claim_token(data_root, token, outputs=outputs) == [
    "approvals.sqlite3:approval_executable_bindings.execution_claim_token",
  ]
  assert (data_root / "audit").exists()
