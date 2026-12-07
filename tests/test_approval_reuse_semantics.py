from __future__ import annotations
from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.approval_policy_test_support import launching_under
from gateway_test_support.run_context_test_support import run_context_for_test
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from gateway_test_support.host_policy import owner_session_host_policy


from agent_gateway.session import SessionStore
from agent_gateway.mcp_client import McpClientManager
from agent_gateway.approval_route import DurableLocalApprovalRoute
from agent_gateway.approval_policy import (
  ApprovalDecision,
  ApprovalRequestPayload,
  RunContext,
  apply_decision_to_request,
  approval_reuse_fields,
  approval_reuse_scope_authorized,
  build_approval_request,
  constrain_approval_decision,
)
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.approvals import _record_vote_and_unblock
from agent_gateway.single_user_policy import SingleUserApprovalPolicy
from agent_gateway.tool_dispatcher import ToolDispatcher
from agent_gateway.tool_dispatcher_helpers import InterceptDecision
from agent_gateway.tool_policy_registry import (
  PlanDecision,
  PreparedToolCall,
  RedactionResult,
  SourceIdentityResult,
  ToolPolicyImplementation,
  ToolPolicyImplementationRegistry,
  reject_policy_parameters,
)
from agent_workflow_contracts.tool_registration import (
  RegisteredToolIdentity,
  ToolApprovalPolicy,
  ToolIntrinsicSemantics,
  ToolRegistrationCatalog,
  ToolRegistrationDeclaration,
  VersionedPolicyRef,
)

class _NoMcp(McpClientManager):
  def __init__(self) -> None:
    super().__init__(config_path=None)


def _run(awaitable: Any) -> Any:
  return asyncio.run(awaitable)


def _request(
  *,
  mode: str = "legacy",
  key: str | None = None,
  tool_call_id: str = "call-1",
):
  return build_approval_request(
    tool_call_id=tool_call_id,
    tool_name="registered_write",
    tool_class="state_write",
    tool_args_redacted={"ticker": "AAPL"},
    args_hash="args-hash",
    run_context=RunContext(user_id="alice", request_id="request-1", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    approval_reuse_mode=mode,  # type: ignore[arg-type]
    approval_reuse_key=key,
  )


@pytest.mark.parametrize(
  ("mode", "key"),
  [
    ("exact", None),
    ("exact", ""),
    ("exact", " padded "),
    ("legacy", "key"),
    ("disabled", "key"),
  ],
)
def test_request_rejects_invalid_reuse_pairs(mode: str, key: str | None) -> None:
  with pytest.raises(ValueError):
    _request(mode=mode, key=key)


def test_exact_reuse_round_trips_and_is_immutable(tmp_path: Any) -> None:
  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  request = _request(mode="exact", key="registered:safe-key")

  _run(store.create(request))
  loaded = _run(store.get(request.approval_id))

  assert loaded is not None
  assert loaded.approval_reuse_mode == "exact"
  assert loaded.approval_reuse_key == "registered:safe-key"
  with pytest.raises(ValueError, match="identity is immutable"):
    _run(store.update_request(replace(loaded, approval_reuse_key="other-key")))


@pytest.mark.parametrize(
  ("mode", "key", "scope"),
  [
    ("disabled", None, "legacy:scope"),
    ("exact", "registered:safe-key", "registered:other-key"),
  ],
)
def test_policy_mismatched_reuse_grant_is_stripped_from_the_approval(
  mode: str,
  key: str | None,
  scope: str,
) -> None:
  applied = apply_decision_to_request(
    _request(mode=mode, key=key),
    ApprovalDecision(
      outcome="auto_approve",
      reason="hostile policy grant",
      persistent_grant_scope_hint=scope,
      grant_reference="wrong-grant",
    ),
  )

  assert applied.authorization_mode == "AUTO_ALLOW"
  assert applied.grant_reference is None
  assert applied.persistent_grant_scope is None


@pytest.mark.parametrize(
  ("mode", "key", "scope"),
  [
    ("legacy", None, "legacy:scope"),
    ("exact", "registered:safe-key", "registered:safe-key"),
  ],
)
def test_policy_cannot_offer_persistence_without_authorizing_it(
  mode: str,
  key: str | None,
  scope: str,
) -> None:
  applied = apply_decision_to_request(
    _request(mode=mode, key=key),
    ApprovalDecision(
      outcome="request_user_approval",
      reason="approve once",
      allow_persistent_grant=False,
      persistent_grant_scope_hint=scope,
    ),
  )

  assert applied.persistent_grant_scope is None


def test_resume_cannot_change_approval_reuse_identity(tmp_path: Any) -> None:
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NoMcp(),
    approval_route=DurableLocalApprovalRoute(
      SQLiteApprovalStore(tmp_path / "approvals.sqlite3"),
      SingleUserApprovalPolicy(),
      SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice"),
    ),
    run_context=RunContext(user_id="alice", request_id="request-resume", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  with pytest.raises(RuntimeError, match="constraint changed"):
    _run(dispatcher._run_approval_lifecycle(
      tool_call_id="call-resume",
      tool_name="registered_write",
      tool_input={"ticker": "AAPL"},
      executable_capture=None,
      qualifier="",
      reason="",
      allow_persistent=False,
      approval_reuse_mode="disabled",
      resume_approval_request=_request(
        mode="exact",
        key="registered:safe-key",
        tool_call_id="call-resume",
      ),
      approval_args_redacted={"ticker": "AAPL"},
      approval_args_hash="args-hash",
    ))


def test_client_allow_tool_type_cannot_enable_disabled_reuse(tmp_path: Any) -> None:
  async def case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    request = replace(
      _request(mode="disabled", tool_call_id="call-disabled"),
      state="pending_user",
    )
    await store.create(request)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
    session = SessionStore(ttl=3600).create_session(
      api_key_hash="hash",
      user_id="alice",
    )
    session.approval_queues[request.approval_id] = queue
    pending = {
      "approval_id": request.approval_id,
      "nonce": "nonce-1",
      "status": "approval_pending",
      "tool_name": request.tool_name,
    }

    await _record_vote_and_unblock(
      target_session=session,
      pending_entry=pending,
      tool_call_id=request.tool_call_id,
      nonce="nonce-1",
      decider_id="alice",
      decider_role="owner",
      caller_kind="human",
      approved=True,
      allow_tool_type=True,
      reason="approved once",
      app_state=SimpleNamespace(),
      authoritative_store=store,
      authoritative_policy=SingleUserApprovalPolicy(store=store),
    )

    assert (await queue.get())["allow_tool_type"] is False
    assert pending["allow_tool_type"] is False
    assert await store.find_persistent_grant(
      user_id="alice",
      tool_name=request.tool_name,
      scope_hint="forged",
      approval_reuse_mode="disabled",
    ) is None

  _run(case())


def test_disabled_reuse_skips_lookup_and_disallows_persistence() -> None:
  class Store:
    async def find_persistent_grant(self, **_kwargs: Any) -> Any:
      raise AssertionError("disabled reuse cannot consult persistent grants")

  policy = SingleUserApprovalPolicy(store=Store())
  request = _request(mode="disabled")
  payload = ApprovalRequestPayload(
    request.approval_id,
    request.tool_name,
    request.tool_class,
    {"ticker": "AAPL"},
  )

  with launching_under("approve_all"):
    decision = _run(policy.decide(
      payload=payload,
      request=request,
      run_context=RunContext(user_id="alice", request_id="request-1", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    ))

  assert decision.outcome == "auto_approve"
  assert decision.allow_persistent_grant is False
  assert decision.persistent_grant_scope_hint is None
  assert approval_reuse_scope_authorized(
    replace(request, persistent_grant_scope="forged-client-scope")
  ) is False


def _ref(kind: str) -> VersionedPolicyRef:
  return VersionedPolicyRef(kind=kind, policy_id=kind, version="v1")  # type: ignore[arg-type]


def _implementation(kind: str, callback: Any) -> ToolPolicyImplementation:
  return ToolPolicyImplementation(
    kind,  # type: ignore[arg-type]
    kind,
    "v1",
    reject_policy_parameters,
    callback,
  )


@pytest.mark.usefixtures("owner_session_host_policy")
def test_dynamic_ask_disables_registered_exact_reuse() -> None:
  declaration = ToolRegistrationDeclaration(
    RegisteredToolIdentity(
      route_kind="local_handler",
      logical_server_id=None,
      logical_name="registered_write",
    ),
    ToolIntrinsicSemantics(
      effect="state_write",
      idempotent=False,
      semantic_capability="test.write/v1",
      approval=ToolApprovalPolicy("always", cache_key=_ref("approval_cache_key")),
      audience="ordinary",
      redaction_policy=_ref("redaction"),
      planning_policy=_ref("planning"),
      input_preparation_policy=_ref("input_preparation"),
      outcome_policy=_ref("outcome"),
      source_identity_policy=_ref("source_identity"),
    ),
  )
  registry = ToolPolicyImplementationRegistry((
    _implementation("approval_cache_key", lambda _ref, _call: "registered:safe-key"),
    _implementation("approval_predicate", lambda _ref, _call: True),
    _implementation("redaction", lambda _ref, call: RedactionResult(call.prepared_input)),
    _implementation("planning", lambda _ref, _call: PlanDecision("none")),
    _implementation("input_preparation", lambda _ref, call: PreparedToolCall(call.raw_input)),
    _implementation("outcome", lambda _ref, _call: "ok"),
    _implementation("source_identity", lambda _ref, _call: SourceIdentityResult(())),
    _implementation("session_injection", lambda _ref, _call: None),
  ))


  async def ask(_context: Any) -> InterceptDecision:
    return InterceptDecision("ask", message="inspect this write")

  async def handler(tool_input: dict[str, Any], **_kwargs: Any):
    return tool_input, None

  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NoMcp(),
    local_tool_handlers={"registered_write": handler},
    needs_approval=lambda *_args: True,
    interceptors=(ask,),
    approval_route=DurableLocalApprovalRoute(
      SimpleNamespace(),
      SimpleNamespace(),
      SessionStore(ttl=3600).create_session(
        api_key_hash="hash",
        user_id="alice",
        role="owner",
      ),
    ),
    role="owner",
    tool_registration_catalog=ToolRegistrationCatalog((declaration,), ()),
    tool_policy_implementations=registry,
    redaction_context_factory=lambda _declaration: None,
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )
  captured: dict[str, Any] = {}

  async def lifecycle(**kwargs: Any) -> dict[str, Any]:
    captured.update(kwargs)
    return {"approved": True, "allow_tool_type": True, "tool_input": kwargs["tool_input"]}

  dispatcher._run_approval_lifecycle = lifecycle
  with launching_under("approve_all"):
    result = _run(dispatcher.dispatch_prepared(
      "call-dynamic",
      "registered_write",
      PreparedToolCall({"value": 1}),
    ))

  assert result == ({"value": 1}, None)
  assert captured["approval_reuse_mode"] == "disabled"
  assert captured["approval_reuse_key"] is None
  assert captured["allow_persistent"] is False


def _owner_only_request(*, mode: str = "legacy", key: str | None = None, **fields: Any):
  """A `fresh_human_owner` row as a producer that existed before the owner of reuse wrote it."""

  return replace(
    _request(mode=mode, key=key),
    approval_constraint="fresh_human_owner",
    required_owner_user_id="alice",
    **fields,
  )


@pytest.mark.parametrize(
  ("mode", "key"),
  [("legacy", None), ("exact", "registered:safe-key"), ("disabled", None)],
)
def test_built_owner_only_request_carries_no_reuse(mode: str, key: str | None) -> None:
  request = build_approval_request(
    tool_call_id="call-owner",
    tool_name="registered_write",
    tool_class="state_write",
    tool_args_redacted={},
    args_hash="args-hash",
    run_context=RunContext(user_id="alice", request_id="request-1", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    approval_constraint="fresh_human_owner",
    required_owner_user_id="alice",
    approval_reuse_mode=mode,  # type: ignore[arg-type]
    approval_reuse_key=key,
  )

  assert (request.approval_reuse_mode, request.approval_reuse_key) == ("disabled", None)
  assert approval_reuse_fields("standard", "exact", "k") == ("exact", "k")
  assert approval_reuse_fields("legacy_unknown", "legacy", None) == ("legacy", None)


def test_owner_only_decision_takes_no_grant_and_no_policy_settlement() -> None:
  """Whatever reuse mode a stored owner-only row carries, a policy cannot settle or grant it."""

  offered = ApprovalDecision(
    outcome="auto_approve",
    reason="hostile policy",
    allow_persistent_grant=True,
    persistent_grant_scope_hint="legacy:scope",
    grant_reference="wrong-grant",
    args_predicate={"path": "x"},
    policy_id="swapped",
    policy_version="9",
  )
  stored = _owner_only_request(mode="legacy")

  constrained = constrain_approval_decision(stored, offered)
  applied = apply_decision_to_request(stored, offered)

  assert constrained.outcome == "request_user_approval"
  assert (constrained.policy_id, constrained.policy_version) == ("swapped", "9")
  assert constrained.allow_persistent_grant is False
  assert constrained.persistent_grant_scope_hint is None
  assert constrained.grant_reference is None
  assert constrained.args_predicate is None
  assert applied.authorization_mode == "HUMAN"
  assert applied.grant_reference is None
  assert applied.persistent_grant_scope is None
  assert approval_reuse_scope_authorized(
    replace(stored, persistent_grant_scope="legacy:scope"),
  ) is False
  assert constrain_approval_decision(
    stored, replace(offered, outcome="auto_deny"),
  ).outcome == "auto_deny"


def test_standard_decision_keeps_its_policy_outcome_and_grant() -> None:
  offered = ApprovalDecision(
    outcome="auto_approve",
    reason="ok",
    allow_persistent_grant=True,
    persistent_grant_scope_hint="legacy:scope",
  )

  constrained = constrain_approval_decision(_request(mode="legacy"), offered)

  assert constrained == offered


def test_resumed_owner_only_request_passes_the_lifecycle_comparison(tmp_path: Any) -> None:
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NoMcp(),
    approval_route=DurableLocalApprovalRoute(
      SQLiteApprovalStore(tmp_path / "approvals.sqlite3"),
      SingleUserApprovalPolicy(),
      SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice"),
    ),
    run_context=RunContext(user_id="alice", request_id="request-1", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )
  resumed = build_approval_request(
    tool_call_id="call-resume",
    tool_name="registered_write",
    tool_class="state_write",
    tool_args_redacted={"ticker": "AAPL"},
    args_hash="args-hash",
    run_context=RunContext(user_id="alice", request_id="request-1", registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    approval_constraint="fresh_human_owner",
    required_owner_user_id="alice",
  )

  # The comparison passes; the resume then asks for its BusinessModel identity.
  with pytest.raises(RuntimeError, match="requires its BusinessModel identity"):
    _run(dispatcher._run_approval_lifecycle(
      tool_call_id="call-resume",
      tool_name="registered_write",
      tool_input={"ticker": "AAPL"},
      executable_capture=None,
      qualifier="",
      reason="",
      allow_persistent=True,
      approval_constraint="fresh_human_owner",
      approval_reuse_mode="legacy",
      resume_approval_request=resumed,
      approval_args_redacted={"ticker": "AAPL"},
      approval_args_hash="args-hash",
    ))
