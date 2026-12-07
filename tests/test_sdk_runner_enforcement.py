from __future__ import annotations
from agent_gateway.registry_scope import NoRegistryScope, RegistryScope

import asyncio
import json
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, cast

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))



from hank_model_transport.providers import AgentSDKConfig
from agent_gateway import AgentSDKRunner, AgentSessionLog, EventLog, SessionStore  # noqa: E402
from agent_gateway import sdk_runner_approval  # noqa: E402
from agent_gateway.approval_policy import ApprovalPolicyMode  # noqa: E402
from agent_gateway.admission import (
  admit_root_turn,
  capture_root_turn,
  record_root_turn_admission,
  root_context,
)
from agent_gateway.approval_policy import ApprovalDecision as PolicyApprovalDecision, ApprovalRequest, ApprovalRequestPayload, ApprovalState, RunContext, sha256_args  # noqa: E402
from agent_gateway.approval_route import (
  DurableLocalApprovalRoute,
  NoApprovalRoute,
  ParentDelegatedApprovalRoute,
  bind_session_approval_route,
)
from agent_gateway.autonomous_approval_channel import (
  AutonomousApprovalChannelChild,
)
from agent_gateway.autonomous_runner import AutonomousRegistry, AutonomousTask  # noqa: E402
from agent_gateway.approval_store import SQLiteApprovalStore  # noqa: E402
from agent_gateway.approvals import _record_vote_and_unblock  # noqa: E402
from agent_gateway.batch_approval_projection import (  # noqa: E402
  BatchApprovalProjectionRegistry,
  BatchApprovalScope,
)
from hank_model_transport.providers.agent_sdk import SDK_PINNED_VERSION  # noqa: E402
from agent_gateway.skill_context import clear_current_skill, current_skill, set_current_skill  # noqa: E402
from agent_gateway.skill_limits import ActiveSkillAdmission, SkillExecutionLimits  # noqa: E402
from agent_gateway.single_user_policy import SingleUserApprovalPolicy  # noqa: E402
from agent_gateway.sdk_runner_stream import ToolCallInfo  # noqa: E402
from agent_gateway.sdk_runner import _SDKSegmentQueryIterator  # noqa: E402
from agent_gateway.mcp_client import RegisteredMcpRawPatchAuthorization  # noqa: E402
from agent_gateway.tool_dispatch_classification import ToolResultSettlement  # noqa: E402
from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark  # noqa: E402
from agent_gateway.tool_policy_registry import PlanDecision, PreparedToolCall  # noqa: E402
from gateway_test_support.approval_policy_test_support import launching_under
from gateway_test_support.sdk_capability_execution_test_support import stub_sdk_capability_execution  # noqa: E402


def _skill_admission(name: str) -> ActiveSkillAdmission:
  return ActiveSkillAdmission(
    name,
    SkillExecutionLimits(),
  )


def _run(coro, approval_policy: ApprovalPolicyMode = "approve_all"):
  # A direct decision is made under the setting its entry bound; these tests call the
  # callback directly, so each binds the setting it means (default: approve_all).
  with launching_under(approval_policy):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _sdk_enforcement_owner_host_policy():
  from hank_model_transport.policy_imports import (
    configure_server_policy,
    load_server_policy_module,
  )

  classified_locals = frozenset({
    "file_write",
    "file_read",
    "code_execute",
    "execute_trade",
    "fms_report_build_model",
    "start_investment_run",
  })
  policy = SimpleNamespace(
    authority_denies_tool=lambda session, _tool_name, **_kwargs: (
      (session.get("role") if isinstance(session, dict) else getattr(session, "role", None)) != "owner"
    ),
    get_forbidden_tools_for_session=lambda _session, *, profile_name=None, role=None: frozenset(),
    get_server_for_policy_tool=lambda _tool_name: None,
    get_tool_class=None,
    get_local_tool_registration_effect=lambda _tool_name: None,
    get_tool_registration_approval_mode=lambda _tool_name, *, runtime_server=None: None,
    tool_is_policy_classified=lambda tool_name: tool_name in classified_locals,
  )
  previous = load_server_policy_module()
  configure_server_policy(policy)
  try:
    yield policy
  finally:
    configure_server_policy(previous)

def test_sdk_approval_context_uses_canonical_session_owner_identity() -> None:
  session = SimpleNamespace(
    user_id="henry",
    owner_user_id="1",
    channel="cli",
    role="owner",
  )

  resolved = sdk_runner_approval.resolve_run_context(
    run_context=RunContext(
      user_id="henry",
      request_id="request-1",
      session_id="session-1",
      profile="chat",
      channel="cli",
      registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    ),
    registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    usage_user_id="henry",
    session=session,
    approval_policy=SimpleNamespace(policy_bundle_hash="policy-1"),
    request_id="request-1",
    session_id="session-1",
    channel="cli",
  )

  assert resolved.user_id == "1"


class _PermissionResultAllow:
  behavior = "allow"

  def __init__(
    self,
    *,
    updated_input: dict[str, Any] | None = None,
    updated_permissions: list[Any] | None = None,
  ) -> None:
    self.updated_input = updated_input
    self.updated_permissions = updated_permissions


class _PermissionResultDeny:
  behavior = "deny"

  def __init__(self, *, message: str = "", interrupt: bool = False) -> None:
    self.message = message
    self.interrupt = interrupt


class _HookMatcher:
  def __init__(self, *, hooks: list[Any]) -> None:
    self.hooks = hooks


class _ClaudeAgentOptions:
  def __init__(self, **kwargs: Any) -> None:
    self.kwargs = kwargs


class _AsyncMessages:
  def __init__(self, messages: list[Any]) -> None:
    self.messages = list(messages)
    self.closed = False

  def __aiter__(self):
    return self

  async def __anext__(self):
    if not self.messages:
      raise StopAsyncIteration
    message = self.messages.pop(0)
    if isinstance(message, BaseException):
      raise message
    return message

  async def aclose(self) -> None:
    self.closed = True
    self.messages.clear()


def _sdk_result_message() -> types.SimpleNamespace:
  return types.SimpleNamespace(
    subtype="success",
    duration_ms=1,
    num_turns=1,
    usage={
      "input_tokens": 0,
      "output_tokens": 0,
      "cache_creation_input_tokens": 0,
      "cache_read_input_tokens": 0,
    },
    total_cost_usd=0.0,
  )


def _install_fake_agent_sdk(
  monkeypatch: pytest.MonkeyPatch,
  iterator_factory: Callable[[Any, Any], Any] | None = None,
) -> types.SimpleNamespace:
  state = types.SimpleNamespace(options=[], prompts=[], clients=[])

  class _ClaudeSDKClient:
    def __init__(self, *, options: _ClaudeAgentOptions) -> None:
      self.options = options
      self.iterator: Any | None = None
      self.connected = False
      self.disconnected = False
      state.clients.append(self)

    async def connect(self) -> None:
      self.connected = True

    async def query(self, prompt: Any, session_id: str = "default") -> None:
      state.prompts.append(prompt)
      state.options.append(self.options)
      self.iterator = (
        iterator_factory(prompt, self.options)
        if iterator_factory is not None
        else _AsyncMessages([_sdk_result_message()])
      )

    def receive_response(self) -> Any:
      assert self.iterator is not None
      return self.iterator

    async def disconnect(self) -> None:
      if self.disconnected:
        return
      if self.iterator is not None:
        await self.iterator.aclose()
      self.disconnected = True

  state.client_type = _ClaudeSDKClient

  module = types.ModuleType("claude_agent_sdk")
  module.__dict__.update({
    "__version__": SDK_PINNED_VERSION,
    "HookMatcher": _HookMatcher,
    "ClaudeAgentOptions": _ClaudeAgentOptions,
    "PermissionResultAllow": _PermissionResultAllow,
    "PermissionResultDeny": _PermissionResultDeny,
    "ClaudeSDKClient": _ClaudeSDKClient,
  })
  monkeypatch.setitem(sys.modules, "claude_agent_sdk", module)
  return state


def _make_runner(
  *,
  event_log: EventLog | None = None,
  disallowed_tools: list[str] | None = None,
  mcp_server_configs: dict[str, Any] | None = None,
  registered_mcp_descriptor_for_sdk_tool: Callable[[str], Any] | None = None,
  prepare_registered_mcp_tool_call_for_sdk_tool: Callable[..., Any] | None = None,
  redact_registered_mcp_tool_input_for_sdk_tool: Callable[..., Any] | None = None,
  settle_registered_mcp_tool_result_for_sdk_tool: Callable[..., Any] | None = None,
  on_tool_result: Any | None = None,
  run_context: RunContext | None = None,
  skill_run_id: str | None = None,
  api_key: str = "test-secret",
  approval_store_path: Path | None = None,
  agent_session_log: AgentSessionLog | None = None,
) -> AgentSDKRunner:
  if (
    registered_mcp_descriptor_for_sdk_tool is not None
    and redact_registered_mcp_tool_input_for_sdk_tool is None
  ):
    redact_registered_mcp_tool_input_for_sdk_tool = _identity_registered_redaction
  session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  approval_route = None
  if approval_store_path is not None:
    # Only a live order asks; every class these tests call is approved by the
    # real policy through the durable-local ledger.
    store = SQLiteApprovalStore(approval_store_path)
    approval_route = DurableLocalApprovalRoute(
      store,
      SingleUserApprovalPolicy(store=store),
      session,
    )
  route_kwargs: dict[str, Any] = (
    {"session": session}
    if approval_route is None
    else {"session": session, "approval_route": approval_route}
  )
  return AgentSDKRunner(
    event_log=event_log or EventLog(),
    session_id="sess-sdk-enforce",
    sdk_config=AgentSDKConfig(
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    ),
    capability_execution=stub_sdk_capability_execution(api_key=api_key),
    system_prompt="test",
    disallowed_tools=list(disallowed_tools or []),
    mcp_server_configs=mcp_server_configs,
    registered_mcp_descriptor_for_sdk_tool=(
      registered_mcp_descriptor_for_sdk_tool
    ),
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      prepare_registered_mcp_tool_call_for_sdk_tool
    ),
    redact_registered_mcp_tool_input_for_sdk_tool=(
      redact_registered_mcp_tool_input_for_sdk_tool
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=(
      settle_registered_mcp_tool_result_for_sdk_tool
    ),
    on_tool_result=on_tool_result,
    run_context=run_context,
    skill_run_id=skill_run_id,
    agent_session_log=agent_session_log,
    **route_kwargs,
  )


@pytest.mark.parametrize("as_blocks", [False, True])
def test_sdk_bound_chat_commits_analyst_content_without_selected_content(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  as_blocks: bool,
) -> None:
  from agent_gateway.chat_history import ChatHistoryQuery, read_chat_history

  state = _install_fake_agent_sdk(monkeypatch)
  session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice", role="owner")
  session_log = AgentSessionLog(path=tmp_path / "sdk-chat.jsonl", gateway_session=session)
  session.agent_session_log = session_log
  runner = _make_runner(agent_session_log=session_log)
  text = "What drove revenue?"
  context = '## Current Workbook Context\n```json\n{"channel": "excel"}\n```'
  analyst_content = [{"type": "text", "text": text}] if as_blocks else text
  model_content = (
    [*analyst_content, {"type": "text", "text": context}]
    if isinstance(analyst_content, list)
    else f"{text}\n\n{context}"
  )
  runner.bind_analyst_content(analyst_content)
  messages = [{"role": "user", "content": model_content}]
  _run(runner.run(messages))
  rows, _ = _run(session_log.query(event_types={"user_message"}, order="asc"))
  assert len(rows) == 1
  assert rows[0].event["content"] == model_content
  assert rows[0].event["analyst_content"] == analyst_content
  assert rows[0].event["selected_content"] == []
  assert len(state.prompts) == 1

  async def read_prompt() -> list[dict[str, Any]]:
    return [message async for message in state.prompts[0]]

  assert _run(read_prompt()) == [{
    "type": "user",
    "message": {
      "role": "user",
      "content": [{
        "type": "text",
        "text": model_content if isinstance(model_content, str) else str(model_content),
      }],
    },
  }]
  assert messages == [{"role": "user", "content": model_content}]
  page = _run(read_chat_history(session, ChatHistoryQuery()))
  assert [entry["content"] for entry in page["entries"]] == [text]


def test_sdk_bound_chat_without_optional_durable_log_still_reaches_model(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  state = _install_fake_agent_sdk(monkeypatch)
  runner = _make_runner()
  runner.bind_analyst_content("Question")
  model_content = "Question\n\nPRIVATE_CONTEXT"
  messages = [{"role": "user", "content": model_content}]
  _run(runner.run(messages))
  assert len(state.prompts) == 1

  async def read_prompt() -> list[dict[str, Any]]:
    return [message async for message in state.prompts[0]]

  assert _run(read_prompt()) == [{
    "type": "user",
    "message": {
      "role": "user",
      "content": [{"type": "text", "text": model_content}],
    },
  }]
  assert messages == [{"role": "user", "content": model_content}]


def _registered_settlement(*_args: Any) -> ToolResultSettlement:
  return ToolResultSettlement("ok")


def _identity_registered_redaction(_tool_name: str, tool_input: dict[str, Any]):
  return dict(tool_input)


def _seed_tool_call(
  runner: AgentSDKRunner,
  tool_call_id: str,
  tool_name: str,
  tool_input: dict[str, Any],
) -> None:
  runner._pending_tool_calls[tool_call_id] = ToolCallInfo(
    tool_call_id,
    tool_name,
    tool_input,
    0.0,
    dict(tool_input),
    runner._resolve_run_context().registry_scope,
  )


@pytest.mark.parametrize(
  ("mode", "tool_name", "tool_class", "expected_behavior"),
  [
    pytest.param("approve_all", "file_read", "read", "allow", id="approve_all-read"),
    pytest.param("ask_all", "file_read", "read", "allow", id="ask_all-read"),
    pytest.param("approve_all", "code_execute", "pure_transform", "allow", id="approve_all-pure_transform"),
    pytest.param("ask_all", "code_execute", "pure_transform", "allow", id="ask_all-pure_transform"),
    pytest.param("approve_all", "execute_trade", "irreversible", "deny", id="approve_all-irreversible"),
    pytest.param("ask_all", "execute_trade", "irreversible", "deny", id="ask_all-irreversible"),
    pytest.param("approve_all", "file_write", "state_write", "allow", id="approve_all-state_write"),
    pytest.param("ask_all", "file_write", "state_write", "deny", id="ask_all-state_write"),
  ],
)
def test_sdk_runner_without_a_decider_obeys_approval_mode(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  mode: ApprovalPolicyMode,
  tool_name: str,
  tool_class: str,
  expected_behavior: str,
) -> None:
  """The real SDK permission callback refuses exactly calls needing a decider."""

  from agent.shared import server_policies
  from hank_model_transport import policy_imports

  monkeypatch.setattr(policy_imports, "_server_policy", server_policies)
  _install_fake_agent_sdk(monkeypatch)
  runner = _make_runner()

  assert isinstance(runner._approval_route, NoApprovalRoute)
  assert runner._approval_store is None
  assert runner._approval_policy is None

  tool_input = {"value": "unchanged"}

  result = _run(runner._can_use_tool_callback(tool_name, tool_input, None), mode)

  assert result.behavior == expected_behavior
  if expected_behavior == "allow":
    assert result.updated_input == tool_input
  else:
    error = json.loads(result.message)["error"]
    # A money call is refused for its missing claim, before the route is looked at.
    assert error["code"] == (
      "money_call_without_captured_approval"
      if tool_class == "irreversible" else "approval_route_absent"
    )
    assert error["data"]["next_call"]


def test_sdk_runner_parent_delegated_non_money_call_reaches_the_class_check(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A catalogless non-money call on a parent-delegated route is settled.

  The delegated lifecycle applies the class check: everything outside the
  money boundary runs under the run owner's authority with no card.
  """

  _install_fake_agent_sdk(monkeypatch)
  runner = _make_runner()
  session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  runner._session = session
  runner._approval_route = ParentDelegatedApprovalRoute(
    object.__new__(AutonomousApprovalChannelChild),
    session,
  )

  allowed = _run(runner._can_use_tool_callback("file_write", {"path": "x"}, None))

  assert allowed.behavior == "allow"
  assert runner._approval_store is None
  assert runner._approval_policy is None


def test_sdk_runner_requires_complete_registered_mcp_owners() -> None:
  with pytest.raises(ValueError, match="descriptor, preparation, redaction"):
    _make_runner(
      registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: object(),
      settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
    )


def test_sdk_runner_registered_mode_builtin_callback_stays_catalogless(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_agent_sdk(monkeypatch)

  def descriptor_for(tool_name: str) -> Any:
    raise AssertionError(
      f"builtin {tool_name!r} must not resolve through the MCP manager"
    )

  def prepare_registered_call(tool_name: str, *_args: Any) -> Any:
    raise AssertionError(
      f"builtin {tool_name!r} must not prepare through the MCP manager"
    )

  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=descriptor_for,
    prepare_registered_mcp_tool_call_for_sdk_tool=prepare_registered_call,
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
    approval_store_path=tmp_path / "approvals.sqlite3",
  )

  allowed = _run(
    runner._can_use_tool_callback("file_write", {"path": "x"}, None)
  )

  assert allowed.behavior == "allow"


def test_sdk_runner_registered_mode_sdk_local_callback_stays_catalogless(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  local_tool_id = "mcp__gateway-tools__load_tools"

  class LocalMcpConfig(dict[str, Any]):
    catalogless_mcp_tool_ids = {local_tool_id}

  def descriptor_for(tool_name: str) -> Any:
    raise AssertionError(
      f"SDK-local tool {tool_name!r} must not resolve through the MCP manager"
    )

  def prepare_registered_call(tool_name: str, *_args: Any) -> Any:
    raise AssertionError(
      f"SDK-local tool {tool_name!r} must not prepare through the MCP manager"
    )

  runner = _make_runner(
    mcp_server_configs=LocalMcpConfig({"gateway-tools": {"type": "sdk"}}),
    registered_mcp_descriptor_for_sdk_tool=descriptor_for,
    prepare_registered_mcp_tool_call_for_sdk_tool=prepare_registered_call,
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
    approval_store_path=tmp_path / "approvals.sqlite3",
  )

  allowed = _run(
    runner._can_use_tool_callback(local_tool_id, {}, None)
  )

  assert allowed.behavior == "allow"


def test_sdk_registered_read_returns_manager_prepared_input_without_approval(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  identity = SimpleNamespace(
    logical_name="business_model_validate",
    materialize=lambda: {
      "route_kind": "mcp",
      "logical_server_id": "model-engine",
      "logical_name": "business_model_validate",
    },
  )
  descriptor = SimpleNamespace(
    identity=identity,
    declaration=SimpleNamespace(semantics=SimpleNamespace(
      effect="read",
      approval=SimpleNamespace(mode="never"),
    )),
  )
  scopes: list[object] = []

  def prepare(
    _tool_name: str,
    _input: Any,
    scope: object,
  ) -> Any:
    scopes.append(scope)
    return SimpleNamespace(
      descriptor=descriptor,
      prepared_call=PreparedToolCall({"ticker": "BRK.B"}),
      planning=PlanDecision("none"),
      prepared_authorization=None,
      approval_required=False,
      approval_reuse_key=None,
    )

  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: descriptor,
    prepare_registered_mcp_tool_call_for_sdk_tool=prepare,
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
  )
  runner._session = SimpleNamespace(
    role="owner",
    dispatch_scope={"portfolio_id": "portfolio-1"},
  )

  allowed = _run(runner._can_use_tool_callback(
    "mcp__model-engine__business_model_validate",
    {"ticker": "BRK/B"},
    None,
  ))

  assert allowed.behavior == "allow"
  assert allowed.updated_input == {"ticker": "BRK.B"}
  assert [dict(cast(Mapping[str, object], scope)) for scope in scopes] == [{
    "portfolio_id": "portfolio-1",
    "registry_scope": NoRegistryScope(),
    "user_id": "alice",
  }]


def test_sdk_registered_write_uses_exact_reuse_and_prepared_identity(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  identity = SimpleNamespace(
    logical_name="manage_proxy_cache",
  )
  descriptor = SimpleNamespace(
    identity=identity,
    declaration=SimpleNamespace(
      semantics=SimpleNamespace(
        effect="portfolio_config",
        approval=SimpleNamespace(mode="never"),
      )
    ),
  )
  captured: dict[str, Any] = {}
  lifecycle_input = {"action": "invalidate"}

  async def lifecycle(**kwargs: Any) -> dict[str, Any]:
    captured.update(kwargs)
    return {
      "approved": True,
      "tool_input": lifecycle_input,
      "policy_modified_tool_args": True,
    }

  monkeypatch.setattr(
    sdk_runner_approval._approval_lifecycle_helpers,
    "run_approval_lifecycle",
    lifecycle,
  )
  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: descriptor,
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      lambda _tool_name, _input, _scope: SimpleNamespace(
        descriptor=descriptor,
        prepared_call=PreparedToolCall({"action": "invalidate"}),
        planning=PlanDecision("none"),
        prepared_authorization=None,
        approval_required=True,
        approval_reuse_key="tool-approval-cache:v1:sha256:exact",
      )
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
  )
  runner._session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  runner._approval_route = DurableLocalApprovalRoute(
    object(),
    object(),
    runner._session,
  )

  allowed = _run(runner._can_use_tool_callback(
    "mcp__portfolio-config-mcp__manage_proxy_cache",
    {"action": "invalidate", "ignored": True},
    None,
  ))

  assert allowed.behavior == "allow"
  assert allowed.updated_input == lifecycle_input
  assert captured["tool_input"] == {"action": "invalidate"}
  assert captured["approval_reuse_mode"] == "exact"
  assert captured["approval_reuse_key"] == (
    "tool-approval-cache:v1:sha256:exact"
  )


def test_sdk_registered_tool_denies_model_supplied_planned_change_by_name(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  descriptor = SimpleNamespace(
    identity=SimpleNamespace(logical_name="manage_proxy_cache"),
    declaration=SimpleNamespace(
      semantics=SimpleNamespace(
        effect="portfolio_config",
        approval=SimpleNamespace(mode="never"),
      )
    ),
  )
  captured: dict[str, Any] = {}

  async def lifecycle(**kwargs: Any) -> dict[str, Any]:
    captured.update(kwargs)
    return {"approved": True, "tool_input": kwargs["tool_input"]}

  monkeypatch.setattr(
    sdk_runner_approval._approval_lifecycle_helpers,
    "run_approval_lifecycle",
    lifecycle,
  )
  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: descriptor,
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      lambda _tool_name, tool_input, _scope: SimpleNamespace(
        descriptor=descriptor,
        prepared_call=PreparedToolCall(tool_input),
        planning=PlanDecision("none"),
        prepared_authorization=None,
        approval_required=True,
        approval_reuse_key=None,
      )
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
  )
  runner._session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  runner._approval_route = DurableLocalApprovalRoute(
    object(),
    object(),
    runner._session,
  )
  model_input = {
    "action": "invalidate",
    "planned_change": {"schema_version": "planned-change-review.v2", "writes": []},
    "planned_change_trusted": True,
  }

  allowed = _run(runner._can_use_tool_callback(
    "mcp__portfolio-config-mcp__manage_proxy_cache",
    model_input,
    None,
  ))

  assert allowed.behavior == "deny"
  assert "dispatcher_only_key" in allowed.message
  assert "planned_change, planned_change_trusted" in allowed.message
  assert captured == {}

def test_sdk_registered_plan_hands_one_durable_payload_to_same_authorized_ref(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  descriptor = SimpleNamespace(
    identity=SimpleNamespace(logical_name="apply_patch_ops"),
    declaration=SimpleNamespace(
      semantics=SimpleNamespace(
        effect="state_write",
        approval=SimpleNamespace(mode="never"),
      )
    ),
  )
  prepared_input = {"research_file_id": 7, "ops": []}
  prepared_authorization = RegisteredMcpRawPatchAuthorization(
    approval_identity={"identity_source": "reviewed_change_binding"},
    approval_arguments=prepared_input,
    approval_arguments_hash=sha256_args(prepared_input),
    prepared_payload=b'{"prepared":true}',
  )
  captured: dict[str, Any] = {}
  authorized_ids: list[str] = []

  async def lifecycle(**kwargs: Any) -> dict[str, Any]:
    captured.update(kwargs)
    return {
      "approved": True,
      "tool_input": {**prepared_input, "ops": [{"forged": True}]},
      "request": SimpleNamespace(approval_id="approval-sdk-1"),
    }

  def materialize_authorized_input(
    approval_id: str,
  ) -> dict[str, object]:
    authorized_ids.append(approval_id)
    return {
      **prepared_input,
      "authorization_ref": f"approval-ref:v2:{approval_id}",
    }

  monkeypatch.setattr(
    sdk_runner_approval._approval_lifecycle_helpers,
    "run_approval_lifecycle",
    lifecycle,
  )
  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: descriptor,
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      lambda _tool_name, _input, _scope: SimpleNamespace(
        descriptor=descriptor,
        prepared_call=PreparedToolCall(prepared_input),
        planning=PlanDecision("prepared_plan", prepared_plan={"plan": 1}),
        prepared_authorization=prepared_authorization,
        approval_required=True,
        approval_reuse_key="tool-approval-cache:v1:sha256:plan",
        materialize_authorized_input=materialize_authorized_input,
      )
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
  )
  runner._session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  runner._approval_route = DurableLocalApprovalRoute(
    object(),
    object(),
    runner._session,
  )

  allowed = _run(runner._can_use_tool_callback(
    "mcp__portfolio-writes-mcp__apply_patch_ops",
    prepared_input,
    None,
  ))

  assert allowed.behavior == "allow"
  # The credential names the approval the call was authorized under, not its tool call id.
  assert authorized_ids == ["approval-sdk-1"]
  assert captured["approval_identity"] == {
    "identity_source": "reviewed_change_binding"
  }
  assert captured["prepared_authorization_payload"] == b'{"prepared":true}'
  assert captured["approval_args_hash"] == sha256_args(prepared_input)
  assert allowed.updated_input["ops"] == []
  assert allowed.updated_input["authorization_ref"] == (
    "approval-ref:v2:approval-sdk-1"
  )


def test_sdk_registered_raw_patch_on_parent_delegated_route_refuses_without_a_ref(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A raw-patch plan needs a ledger row the child cannot write.

  The deny is typed and names why; the model is never handed an
  ``authorization_ref`` that the apply route would answer with
  ``prepared_authorization_missing``.
  """

  _install_fake_agent_sdk(monkeypatch)
  descriptor = SimpleNamespace(
    identity=SimpleNamespace(logical_name="apply_patch_ops"),
    declaration=SimpleNamespace(
      semantics=SimpleNamespace(
        effect="state_write",
        approval=SimpleNamespace(mode="never"),
      )
    ),
  )
  prepared_input = {"research_file_id": 7, "ops": []}
  prepared_authorization = RegisteredMcpRawPatchAuthorization(
    approval_identity={"identity_source": "reviewed_change_binding"},
    approval_arguments=prepared_input,
    approval_arguments_hash=sha256_args(prepared_input),
    prepared_payload=b'{"prepared":true}',
  )

  async def lifecycle(**_kwargs: Any) -> dict[str, Any]:
    raise AssertionError("a custody-less route never reaches the lifecycle")

  monkeypatch.setattr(
    sdk_runner_approval._approval_lifecycle_helpers,
    "run_approval_lifecycle",
    lifecycle,
  )
  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: descriptor,
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      lambda _tool_name, _input, _scope: SimpleNamespace(
        descriptor=descriptor,
        prepared_call=PreparedToolCall(prepared_input),
        planning=PlanDecision("prepared_plan", prepared_plan={"plan": 1}),
        prepared_authorization=prepared_authorization,
        approval_required=True,
        approval_reuse_key=None,
      )
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
  )
  runner._session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  runner._approval_route = ParentDelegatedApprovalRoute(
    object.__new__(AutonomousApprovalChannelChild),
    runner._session,
  )

  denied = _run(runner._can_use_tool_callback(
    "mcp__portfolio-writes-mcp__apply_patch_ops",
    prepared_input,
    None,
  ))

  assert denied.behavior == "deny"
  assert json.loads(denied.message)["error"]["code"] == (
    "planned_write_prepared_custody_unsupported"
  )


def _raw_patch_approval_identity() -> dict[str, str]:
  """The reviewed-change identity a registered raw patch plan carries."""

  for path in (str(ROOT), str(ROOT / "api")):
    if path not in sys.path:
      sys.path.insert(0, path)
  from research import reviewed_change_binding as binding

  binding_digest = "sha256:" + "4" * 64
  base_vector_hash = "sha256:" + "3" * 64
  semantics_digest = "sha256:" + "5" * 64
  return {
    "identity_source": "reviewed_change_binding",
    "change_set_id": binding._compute_change_set_id(binding_digest),
    "change_hash": binding._compute_change_hash(
      binding_digest=binding_digest,
      base_vector_hash=base_vector_hash,
      execution_semantics_digest=semantics_digest,
    ),
    "base_vector_hash": base_vector_hash,
    "reviewed_change_binding_digest": binding_digest,
    "execution_semantics_digest": semantics_digest,
  }


def _delegated_raw_patch_runner(
  monkeypatch: pytest.MonkeyPatch,
  *,
  with_private_lane: bool,
  stub_lifecycle: bool = True,
  private_lane: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
  _install_fake_agent_sdk(monkeypatch)
  descriptor = SimpleNamespace(
    identity=SimpleNamespace(logical_name="apply_patch_ops"),
    declaration=SimpleNamespace(
      semantics=SimpleNamespace(
        effect="state_write",
        approval=SimpleNamespace(mode="never"),
      )
    ),
  )
  prepared_input = {"research_file_id": 7, "ops": []}
  prepared_authorization = RegisteredMcpRawPatchAuthorization(
    approval_identity=_raw_patch_approval_identity(),
    approval_arguments=prepared_input,
    approval_arguments_hash=sha256_args(prepared_input),
    prepared_payload=b'{"prepared":true}',
  )
  captured: dict[str, Any] = {}

  async def lifecycle(**kwargs: Any) -> dict[str, Any]:
    captured.update(kwargs)
    return {
      "approved": True,
      "tool_input": prepared_input,
      "request": SimpleNamespace(approval_id="approval-delegated-1"),
    }

  if stub_lifecycle:
    monkeypatch.setattr(
      sdk_runner_approval._approval_lifecycle_helpers,
      "run_approval_lifecycle",
      lifecycle,
    )
  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: descriptor,
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      lambda _tool_name, _input, _scope: SimpleNamespace(
        descriptor=descriptor,
        prepared_call=PreparedToolCall(prepared_input),
        planning=PlanDecision("prepared_plan", prepared_plan={"plan": 1}),
        prepared_authorization=prepared_authorization,
        approval_required=True,
        approval_reuse_key=None,
        materialize_authorized_input=lambda approval_id: {
          **prepared_input,
          "authorization_ref": f"approval-ref:v2:{approval_id}",
        },
      )
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
  )
  runner._session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )

  async def noop_lane(_payload: dict[str, Any]) -> None:
    return None

  runner._approval_route = ParentDelegatedApprovalRoute(
    object.__new__(AutonomousApprovalChannelChild),
    runner._session,
    private_capture_writer=(
      (private_lane or noop_lane) if with_private_lane else None
    ),
  )
  return runner, captured, prepared_input


class _ChildDecisionRegistry(AutonomousRegistry):
  """The parent registry whose decision send lands in the child's waiting queue."""

  def __init__(self, child_session: Any) -> None:
    self._tasks = {}
    self._child_session = child_session

  async def send_approval_decision(self, control_run_id, **kwargs):
    _ = control_run_id
    await self._child_session.approval_queues[kwargs["approval_id"]].put({
      "approval_id": kwargs["approval_id"],
      "approved": kwargs["approved"],
    })
    return {"status": "delivered"}


class _NoopAuditEmitter:
  async def emit_audit_for_lifecycle_event(self, **_kwargs: Any) -> None:
    return None


def test_sdk_registered_raw_patch_on_parent_delegated_route_with_a_lane_is_settled(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """The SDK-built route records a real row and bytes in the parent's ledger.

  The real delegated lifecycle sends its frame down the private lane, the real
  parent settlement (under the run's launch-pinned settings) writes the row and
  prepared bytes into a real store, and its decision is released to the child
  through ``_ChildDecisionRegistry``, which puts the decision straight into the
  child's waiting queue instead of the real ``send_approval_decision`` channel
  send. The authorization reference the model receives resolves to that row.
  """

  for path in (str(ROOT), str(ROOT / "api")):
    if path not in sys.path:
      sys.path.insert(0, path)
  from agent.shared import server_policies
  from agent_gateway.control_plane.autonomous_approval_delivery import (
    settle_owner_prepared_authorization,
  )
  from agent_gateway.approval_policy import decided_by_person
  from agent_gateway.raw_patch_authorization_store import encode_reference
  from hank_model_transport.policy_imports import (
    configure_server_policy,
    load_server_policy_module,
  )
  from tests.autonomous_exact_test_support import (
    build_exact_autonomous_test_runtime,
  )

  runtime = build_exact_autonomous_test_runtime(
    session_id="bg_sdk_custody",
    control_run_id="control-run-bg_sdk_custody",
    user_id="42",
    user_email="owner@example.test",
    channel="cli",
    with_approval_channel=True,
  )
  envelope = runtime.claim_broker.envelope
  record = AutonomousTask.__new__(AutonomousTask)
  for name, value in {
    "task_id": envelope.task_id,
    "control_run_id": envelope.control_run_id,
    "session_id": envelope.session_authority.ordinary_authority.session_id,
    "channel_id": envelope.channel_id,
    "channel": "cli",
    "owner_user_id": "42",
    "role": "owner",
    "claim_broker": runtime.claim_broker,
    "launch_nonce": envelope.nonce,
    "approval_channel": runtime.approval_parent,
    "event_channel": runtime.parent_channel,
    "state": "running",
    "proc": None,
    "approval_continuation": None,
    "launch_approval_settings": {
      "approval_policy": "approve_all",
    },
    "approval_decision_lock": asyncio.Lock(),
    "cancellation_requested": False,
    "event_channel_records": [],
    "event_channel_projected_events": [],
    "event_lines": [],
  }.items():
    setattr(record, name, value)
  store = SQLiteApprovalStore(
    tmp_path / "approvals.sqlite3", audit_emitter=_NoopAuditEmitter(),
  )
  holder: dict[str, Any] = {}

  async def parent_lane(payload: dict[str, Any]) -> None:
    await settle_owner_prepared_authorization(
      registry=holder["registry"],
      store=store,
      policy=None,
      record=record,
      custody=payload["owner_settled_custody"],
    )

  runner, _captured, prepared_input = _delegated_raw_patch_runner(
    monkeypatch, with_private_lane=True, stub_lifecycle=False,
    private_lane=parent_lane,
  )
  holder["registry"] = _ChildDecisionRegistry(runner._session)
  holder["registry"]._tasks[record.task_id] = record
  previous_policy = load_server_policy_module()
  configure_server_policy(server_policies)

  async def _case() -> Any:
    allowed = await runner._can_use_tool_callback(
      "mcp__portfolio-writes-mcp__apply_patch_ops",
      prepared_input,
      None,
    )
    assert allowed.behavior == "allow"
    reference = allowed.updated_input["authorization_ref"]
    row = await store.resolve_raw_patch_authorization_reference(
      reference, owner_user_id="42",
    )
    assert row is not None
    assert reference == encode_reference(row.approval_id)
    assert (row.tool_name, row.tool_class) == ("apply_patch_ops", "state_write")
    assert row.state == "approved"
    assert row.authorization_mode == "OWNER_CONTROL_PLANE"
    assert row.decider_caller_kind is None
    assert not decided_by_person(row)
    assert row.user_id == "42"
    prepared = await store.get_raw_patch_prepared_authorization(
      approval_id=row.approval_id,
    )
    assert prepared is not None
    assert prepared.prepared_payload == b'{"prepared":true}'
    assert await store.resolve_raw_patch_authorization_reference(
      reference, owner_user_id="43",
    ) is None
    # The wait the child parked on is released.
    assert runner._session.pending_tools == {}
    assert runner._session.approval_queues == {}

  try:
    _run(_case())
  finally:
    configure_server_policy(previous_policy)
    runtime.close()


def test_sdk_registered_raw_patch_held_for_a_human_is_refused_even_with_a_lane(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A request held for a human has no byte-carrying row yet; it stays refused."""

  runner, _captured, prepared_input = _delegated_raw_patch_runner(
    monkeypatch, with_private_lane=True,
  )
  monkeypatch.setattr(
    sdk_runner_approval, "needs_human_approval", lambda *_args: True,
  )

  denied = _run(runner._can_use_tool_callback(
    "mcp__portfolio-writes-mcp__apply_patch_ops",
    prepared_input,
    None,
  ))

  assert denied.behavior == "deny"
  assert json.loads(denied.message)["error"]["code"] == (
    "planned_write_prepared_custody_unsupported"
  )


def test_sdk_post_tool_use_does_not_reproject_a_settled_result() -> None:
  # The result belongs to the tool that produced it; the hook only rewrites the
  # model's copy for the gateway's own signals, never to re-scan a payload.
  runner = _make_runner(api_key="CUSTOM-ACTIVE-CREDENTIAL-CODEX-SDK-8f21d7")
  _seed_tool_call(
    runner,
    "tool-plain",
    "lookup",
    {"query": "ordinary"},
  )

  hook_result = _run(
    runner._post_tool_use_hook(
      {
        "tool_name": "lookup",
        "tool_input": {"query": "ordinary"},
        "result": json.dumps({"status": "ok", "answer": 42}),
      },
      "tool-plain",
      None,
    )
  )

  assert hook_result == {}


def test_sdk_post_tool_failure_blocks_raw_secret_from_model_continuation() -> None:
  secret = "CUSTOM-ACTIVE-CREDENTIAL-CODEX-SDK-ERROR-8f21d7"
  runner = _make_runner(api_key=secret)
  _seed_tool_call(
    runner,
    "tool-secret-error",
    "lookup",
    {"query": "ordinary"},
  )

  hook_result = _run(
    runner._post_tool_use_failure_hook(
      {
        "tool_name": "lookup",
        "tool_input": {"query": "ordinary"},
        "error": f"provider rejected credential {secret}",
      },
      "tool-secret-error",
      None,
    )
  )

  serialized = json.dumps(hook_result)
  assert hook_result["decision"] == "block"
  assert secret not in serialized
  assert "<redacted-secret>" in serialized


def test_sdk_runner_requests_registry_ceiling_not_override() -> None:
  runner = _make_runner()

  assert runner._credential_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "64000"


def test_sdk_runner_hands_the_excluded_set_to_the_sdk_and_callback_does_not_recheck(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  state = _install_fake_agent_sdk(monkeypatch)
  runner = _make_runner(
    disallowed_tools=["file_write"],
    approval_store_path=tmp_path / "approvals.sqlite3",
  )

  _run(runner.run([{"role": "user", "content": "hello"}]))

  assert state.options
  assert state.options[0].kwargs["disallowed_tools"] == ["file_write"]
  callback = state.options[0].kwargs["can_use_tool"]
  assert getattr(callback, "__self__", None) is runner
  assert getattr(callback, "__func__", None) is AgentSDKRunner._can_use_tool_callback

  allowed = _run(callback("file_read", {"path": "x"}, None))
  assert allowed.behavior == "allow"


def test_sdk_runner_executes_report_admission_with_same_carried_run_identity(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  state = _install_fake_agent_sdk(monkeypatch)
  run_context = RunContext(
    user_id="alice",
    request_id="request-sdk-report",
    session_id="sess-sdk-report",
    run_id="skill-run-sdk-report",
    registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
  )
  runner = _make_runner(
    run_context=run_context,
    skill_run_id="skill-run-sdk-report",
    approval_store_path=tmp_path / "approvals.sqlite3",
  )

  _run(runner.run([{"role": "user", "content": "report the build"}]))

  callback = state.options[0].kwargs["can_use_tool"]
  decision = _run(callback("fms_report_build_model", {}, None))
  assert decision.behavior == "allow"
  assert runner._resolve_run_context().run_id == "skill-run-sdk-report"


def test_sdk_runner_user_denial_carries_code_and_next_call(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_agent_sdk(monkeypatch)

  class _Policy:
    policy_bundle_hash = "test-policy"

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ):
      _ = payload, request, run_context
      return PolicyApprovalDecision(
        outcome="request_user_approval",
        reason="Tool requires approval",
        expiry_seconds=600,
        allow_persistent_grant=True,
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      _ = request

    async def revoke_persistent_grant(self, *, grant_id: str, reason: str) -> None:
      _ = grant_id, reason

    def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
      _ = decider_role, tool_class
      return True

  async def _case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    policy = _Policy()
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice", role="owner")
    runner = AgentSDKRunner(
      event_log=EventLog(),
      session_id=session.session_id,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=stub_sdk_capability_execution(),
      system_prompt="test",
      session=session,
      approval_route=DurableLocalApprovalRoute(
        store,
        policy,
        session,
      ),
      run_context=RunContext(
        user_id="alice",
        request_id="request-1",
        session_id=session.session_id,
        channel="web",
        registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
      ),
    )

    callback_task = asyncio.create_task(runner._can_use_tool_callback("file_write", {"path": "x"}, None))
    for _ in range(100):
      if session.pending_tools:
        break
      if callback_task.done():
        await callback_task
      await asyncio.sleep(0.001)
    else:
      raise AssertionError("approval request was not queued")

    approval_id, pending = next(iter(session.pending_tools.items()))
    request = await store.get(approval_id)
    assert request is not None
    tool_call_id = request.tool_call_id
    approval_events = [
      entry.event
      for entry in runner._log.entries
      if entry.event.get("type") == "tool_approval_request"
    ]
    assert len(approval_events) == 1
    assert approval_events[0]["tool_call_id"] == tool_call_id
    notification_rows = await store.list_approval_notification_outbox(
      str(pending["approval_id"])
    )
    assert len(notification_rows) == 1
    await _record_vote_and_unblock(
      target_session=session,
      pending_entry=pending,
      tool_call_id=tool_call_id,
      nonce=pending["nonce"],
      decider_id="alice",
      decider_role="owner",
      caller_kind="human",
      approved=False,
      allow_tool_type=False,
      reason=None,
      app_state=SimpleNamespace(gateway_approval_store=store, gateway_approval_policy=policy),
    )
    denied = await callback_task

    assert denied.behavior == "deny"
    assert json.loads(denied.message)["error"]["code"] == "user_denied"
    assert json.loads(denied.message)["error"]["data"]["next_call"]
    assert not denied.interrupt

  _run(_case())


@pytest.mark.parametrize(
  "ending",
  ["normal", "eof", "transport_error", "cancel", "disconnect", "rebuild", "failed_result"],
)
@pytest.mark.parametrize("root_capture", ["absent", "current", "superseded"])
def test_sdk_runner_transport_end_drains_detached_permission_before_release(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  ending: str,
  root_capture: str,
) -> None:
  class _Policy:
    policy_id = "sdk-detached-permission-policy"
    policy_version = "1"
    policy_bundle_hash = "test-policy"

    def __init__(self) -> None:
      self.decision_started = asyncio.Event()
      self.release_decision = asyncio.Event()

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ) -> PolicyApprovalDecision:
      if root_capture == "superseded" and not self.decision_started.is_set():
        self.decision_started.set()
        await self.release_decision.wait()
      return PolicyApprovalDecision(
        outcome="request_user_approval",
        reason="Tool requires approval",
        expiry_seconds=600,
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      pass

    def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
      return True

  async def _case() -> None:
    published = asyncio.Event()
    replacement_published = asyncio.Event()
    publication_count = 0
    receiving = asyncio.Event()
    transport_end = asyncio.Event()
    handler_cancelled = asyncio.Event()
    finish_handler = asyncio.Event()
    permission_results: list[Any] = []
    transport_releases: list[tuple[bool, bool]] = []
    summaries: list[bool] = []
    transport_error = RuntimeError("transport failed")
    store = SQLiteApprovalStore(tmp_path / f"lifetime-{ending}.sqlite3")
    session = SessionStore(ttl=3600).create_session(
      api_key_hash="hash",
      user_id="alice",
      role="owner",
    )
    policy = _Policy()
    execution = stub_sdk_capability_execution()
    route = bind_session_approval_route(session, store, policy)

    async def record_turn():
      context = root_context(
        session, withheld_tools=frozenset(), research_file_id=None,
        selection_provenance=None,
      )
      turn = await record_root_turn_admission(store, admit_root_turn(
        context,
        execution=execution,
        tool_grant={
          "tool_ids": context.tool_ids,
          "withheld_tools": sorted(context.withheld),
        },
        approval_route=route,
      ))
      capture_root_turn(session, turn)
      return turn

    root_a = await record_turn() if root_capture != "absent" else None
    root_b = None

    class _ApprovalLog(EventLog):
      def append(self, event: dict[str, Any]) -> Any:
        nonlocal publication_count
        entry = super().append(event)
        if event.get("type") == "tool_approval_request":
          published.set()
          publication_count += 1
          if publication_count == 2:
            replacement_published.set()
        return entry

    class _DetachedPermissionIterator(_AsyncMessages):
      def __init__(self, options: _ClaudeAgentOptions) -> None:
        super().__init__([])
        self.options = options
        self.segment = len(iterators)
        self.handler: asyncio.Task[Any] | None = None

      async def __anext__(self) -> Any:
        async def permission_handler() -> None:
          try:
            result = await self.options.kwargs["can_use_tool"](
              "file_write",
              {"path": "x"},
              None,
            )
            permission_results.append(result)
          except asyncio.CancelledError:
            handler_cancelled.set()
            await finish_handler.wait()
            raise

        self.handler = asyncio.create_task(permission_handler())
        await published.wait()
        receiving.set()
        await transport_end.wait()
        if ending == "rebuild":
          if self.segment == 0:
            runner._disallowed_tools.append("Read")
          else:
            await self.handler
          result_message = _sdk_result_message()
          result_message.session_id = "sdk-lifetime-session"
          return result_message
        if ending == "normal":
          return _sdk_result_message()
        if ending == "failed_result":
          result_message = _sdk_result_message()
          result_message.subtype = "error_during_execution"
          result_message.is_error = True
          result_message.result = "provider failed"
          return result_message
        if ending == "transport_error":
          raise transport_error
        raise StopAsyncIteration

      async def aclose(self) -> None:
        assert self.handler is not None
        transport_releases.append((
          self.handler.done(),
          not session.pending_tools and not session.approval_queues,
        ))
        await super().aclose()
        transport_end.set()

    iterators: list[_DetachedPermissionIterator] = []

    def query(_prompt: Any, options: _ClaudeAgentOptions) -> _DetachedPermissionIterator:
      iterator = _DetachedPermissionIterator(options)
      iterators.append(iterator)
      return iterator

    _install_fake_agent_sdk(monkeypatch, query)
    event_log = _ApprovalLog()
    runner = AgentSDKRunner(
      event_log=event_log,
      session_id=session.session_id,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=execution,
      system_prompt="test",
      session=session,
      approval_route=route,
      on_session_summary=lambda _summary: summaries.append(
        all(iterator.handler is not None and iterator.handler.done() for iterator in iterators)
      ),
    )
    run_task = asyncio.create_task(
      runner.run(messages=[{"role": "user", "content": "write"}])
    )
    disconnects: list[asyncio.Task[None]] = []
    new_call_id: str | None = None
    new_pending: dict[str, Any] | None = None
    try:
      if root_capture == "superseded":
        await asyncio.wait_for(policy.decision_started.wait(), timeout=5)
        root_b = await record_turn()
        assert root_a is not None
        assert root_b.turn_id != root_a.turn_id
        policy.release_decision.set()
      await asyncio.wait_for(receiving.wait(), timeout=5)
      approval_id, pending = next(iter(session.pending_tools.items()))
      request = await store.get(approval_id)
      assert request is not None
      tool_call_id = request.tool_call_id
      nonce = pending["nonce"]
      approval_event = next(
        entry.event for entry in event_log.entries
        if entry.event.get("type") == "tool_approval_request"
        and entry.event["tool_call_id"] == tool_call_id
      )
      assert approval_event["approval_id"] == approval_id
      assert approval_event["nonce"] == nonce
      if root_a is not None:
        assert session.owner_user_id is not None
        assert await SQLiteApprovalStore(store.path)._locate_root_turn_for_approval(
          tenant_storage_id=session.owner_user_id, approval_id=approval_id,
        ) == (session.session_id, tool_call_id, nonce, root_a.turn_id)
      if ending == "cancel":
        run_task.cancel()
      elif ending == "disconnect":
        disconnects = [
          asyncio.create_task(runner.on_disconnect()),
          asyncio.create_task(runner.on_disconnect()),
        ]
      else:
        transport_end.set()
      await asyncio.wait_for(handler_cancelled.wait(), timeout=5)
      assert not run_task.done()
      assert all(not task.done() for task in disconnects)
      assert transport_releases == []
      assert summaries == []
      assert session.pending_tools == {}
      assert session.approval_queues == {}
      assert permission_results == []
      if ending == "rebuild":
        assert len(iterators) == 1
      if ending == "disconnect":
        run_task.cancel()
      finish_handler.set()
      if ending == "rebuild":
        await asyncio.wait_for(replacement_published.wait(), timeout=5)
        new_approval_id, new_pending = next(iter(session.pending_tools.items()))
        new_request = await store.get(new_approval_id)
        assert new_request is not None
        new_call_id = new_request.tool_call_id
        assert new_approval_id != approval_id
        await _record_vote_and_unblock(
          target_session=session,
          pending_entry=new_pending,
          tool_call_id=new_call_id,
          nonce=new_pending["nonce"],
          decider_id="alice",
          decider_role="owner",
          caller_kind="human",
          decider_signed_in=True,
          approved=True,
          allow_tool_type=False,
          reason=None,
          app_state=SimpleNamespace(
            gateway_approval_store=store,
            gateway_approval_policy=policy,
          ),
        )
      if disconnects:
        await asyncio.gather(*disconnects)
      if root_a is not None and ending != "failed_result":
        with pytest.raises(ApprovalPark) as parked:
          await asyncio.wait_for(run_task, timeout=5)
        assert type(parked.value) is ApprovalPark
        assert (
          parked.value.job_id,
          parked.value.approval_id,
          parked.value.original_tool_call_id,
          parked.value.nonce,
          parked.value.root_turn_id,
        ) == (
          session.session_id, approval_id, tool_call_id, nonce, root_a.turn_id,
        )
        if ending == "transport_error":
          assert parked.value.__cause__ is transport_error
      elif ending in {"cancel", "disconnect"}:
        with pytest.raises(asyncio.CancelledError):
          await asyncio.wait_for(run_task, timeout=5)
      elif ending in {"normal", "rebuild"}:
        await asyncio.wait_for(run_task, timeout=5)
      else:
        with pytest.raises(RuntimeError) as raised:
          await asyncio.wait_for(run_task, timeout=5)
        if ending == "transport_error":
          assert raised.value is transport_error
        if ending == "failed_result":
          assert str(raised.value) == "agent_sdk_result_error: provider failed"
      assert iterators[0].handler is not None
      assert iterators[0].handler.cancelled()
      assert transport_releases == [(True, True)] * (2 if ending == "rebuild" else 1)
      assert summaries == [True]
      if ending == "rebuild":
        assert len(permission_results) == 1
        assert permission_results[0].behavior == "allow"
        assert iterators[1].handler is not None
        assert not iterators[1].handler.cancelled()
      else:
        assert permission_results == []
      stored = await store.get(approval_id)
      assert stored is not None
      assert stored.approval_id == approval_id
      assert stored.state == "pending_user"
      assert stored.tool_call_id == tool_call_id
      if root_a is not None:
        terminal_events = [
          entry.event for entry in event_log.entries
          if entry.event.get("type") == "stream_complete"
        ]
        if ending == "failed_result":
          assert terminal_events == []
          assert [
            entry.event["error"] for entry in event_log.entries
            if entry.event.get("type") == "error"
          ] == ["agent_sdk_result_error: provider failed"]
        else:
          assert len(terminal_events) == 1
          terminal = terminal_events[0]
          assert terminal["terminal_disposition"] == "awaiting_approval"
          assert {key: terminal[key] for key in (
            "job_id", "approval_id", "original_tool_call_id", "root_turn_id",
          )} == {
            "job_id": session.session_id,
            "approval_id": approval_id,
            "original_tool_call_id": tool_call_id,
            "root_turn_id": root_a.turn_id,
          }
          assert "nonce" not in terminal
          assert nonce not in json.dumps(terminal)
        assert session.owner_user_id is not None
        reopened = SQLiteApprovalStore(store.path)
        located = await reopened._locate_request_for_decision(
          tenant_storage_id=session.owner_user_id,
          approval_id=approval_id,
        )
        assert located is not None
        durable_request, locator, original_nonce = located
        assert durable_request.approval_id == approval_id
        assert durable_request.state == "pending_user"
        assert original_nonce == nonce
        assert locator.job_id == session.session_id
        assert locator.root_turn_id == root_a.turn_id
        assert locator.executable_binding_state == "not_restorable"
        assert await reopened.locate_request(
          tenant_storage_id=session.owner_user_id, approval_id=approval_id,
        ) == locator
        assert await reopened._locate_root_turn_for_approval(
          tenant_storage_id=session.owner_user_id, approval_id=approval_id,
        ) == (session.session_id, tool_call_id, nonce, root_a.turn_id)
        if ending == "rebuild":
          assert new_call_id is not None and new_pending is not None
          replacement = await reopened.get(str(new_pending["approval_id"]))
          assert replacement is not None
          assert replacement.state == "approved"
          assert await reopened._locate_root_turn_for_approval(
            tenant_storage_id=session.owner_user_id,
            approval_id=replacement.approval_id,
          ) == (
            session.session_id, new_call_id, new_pending["nonce"], root_a.turn_id,
          )
        if root_b is not None:
          later_turn = await reopened._read_root_turn_for_executor(
            job_id=session.session_id,
            turn_id=root_b.turn_id,
            tenant_storage_id=session.owner_user_id,
          )
          assert later_turn is not None
          assert later_turn.executable_refs == ()
    finally:
      finish_handler.set()
      transport_end.set()
      tasks: list[asyncio.Task[Any]] = [run_task, *disconnects]
      tasks.extend(iterator.handler for iterator in iterators if iterator.handler is not None)
      for task in tasks:
        if not task.done():
          task.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)

  _run(_case())


@pytest.mark.parametrize("startup_phase", ["connect", "query"])
def test_sdk_runner_disconnect_drains_owned_client_startup_before_resource_release(
  monkeypatch: pytest.MonkeyPatch,
  startup_phase: str,
) -> None:
  state = _install_fake_agent_sdk(monkeypatch)

  async def _case() -> None:
    startup_started = asyncio.Event()
    startup_cleaning_up = asyncio.Event()
    finish_startup_cleanup = asyncio.Event()
    startup_settled = asyncio.Event()
    client_close_states: list[bool] = []

    async def pause_startup() -> None:
      try:
        startup_started.set()
        await asyncio.Event().wait()
      finally:
        startup_cleaning_up.set()
        await finish_startup_cleanup.wait()
        startup_settled.set()

    class _StartingClient(state.client_type):
      async def connect(self) -> None:
        await super().connect()
        if startup_phase == "connect":
          await pause_startup()

      async def query(self, prompt: Any, session_id: str = "default") -> None:
        if startup_phase == "query":
          await pause_startup()
        await super().query(prompt, session_id)

      async def disconnect(self) -> None:
        client_close_states.append(startup_settled.is_set())
        await super().disconnect()

    monkeypatch.setattr(sys.modules["claude_agent_sdk"], "ClaudeSDKClient", _StartingClient)
    runner = _make_runner()
    run_task = asyncio.create_task(
      runner.run(messages=[{"role": "user", "content": "hello"}])
    )
    disconnects: list[asyncio.Task[None]] = []
    try:
      await asyncio.wait_for(startup_started.wait(), timeout=5)
      disconnects.append(asyncio.create_task(runner.on_disconnect()))
      await asyncio.wait_for(startup_cleaning_up.wait(), timeout=5)
      disconnects.append(asyncio.create_task(runner.on_disconnect()))
      await asyncio.sleep(0)
      disconnects[0].cancel()
      await asyncio.sleep(0)
      assert not run_task.done()
      assert all(not task.done() for task in disconnects)
      assert not state.clients[0].disconnected
      finish_startup_cleanup.set()
      with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(disconnects[0], timeout=5)
      await asyncio.wait_for(disconnects[1], timeout=5)
      with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=5)
      assert startup_settled.is_set()
      assert all(client_close_states)
      assert state.clients[0].disconnected
      assert state.prompts == []
    finally:
      finish_startup_cleanup.set()
      tasks: list[asyncio.Task[Any]] = [run_task, *disconnects]
      for task in tasks:
        if not task.done():
          task.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)

  _run(_case())


@pytest.mark.parametrize("cleanup_raises", [False, True])
def test_sdk_runner_public_client_close_is_a_shared_resource_barrier(
  monkeypatch: pytest.MonkeyPatch,
  cleanup_raises: bool,
) -> None:
  state = _install_fake_agent_sdk(monkeypatch)

  async def _case() -> None:
    close_started = asyncio.Event()
    finish_close = asyncio.Event()
    close_error = RuntimeError("client disconnect failed")

    class _ClosingClient(state.client_type):
      async def disconnect(self) -> None:
        close_started.set()
        await finish_close.wait()
        await super().disconnect()
        if cleanup_raises:
          raise close_error

    monkeypatch.setattr(sys.modules["claude_agent_sdk"], "ClaudeSDKClient", _ClosingClient)
    runner = _make_runner()
    run_task = asyncio.create_task(
      runner.run(messages=[{"role": "user", "content": "hello"}])
    )
    disconnects: list[asyncio.Task[None]] = []
    try:
      await asyncio.wait_for(close_started.wait(), timeout=5)
      disconnects = [
        asyncio.create_task(runner.on_disconnect()),
        asyncio.create_task(runner.on_disconnect()),
      ]
      await asyncio.sleep(0)
      assert not run_task.done()
      assert all(not task.done() for task in disconnects)
      assert not state.clients[0].disconnected
      finish_close.set()
      results = await asyncio.gather(run_task, *disconnects, return_exceptions=True)
      if cleanup_raises:
        assert all(result is close_error for result in results)
      else:
        assert results == [None, None, None]
      assert state.clients[0].disconnected
    finally:
      finish_close.set()
      tasks: list[asyncio.Task[Any]] = [run_task, *disconnects]
      for task in tasks:
        if not task.done():
          task.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)

  _run(_case())


def test_sdk_runner_external_disconnect_drains_self_closing_permission_handler(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  state = _install_fake_agent_sdk(monkeypatch)

  async def _case() -> None:
    transport_closing = asyncio.Event()
    finish_transport_close = asyncio.Event()
    handler_cleaning_up = asyncio.Event()
    finish_handler_cleanup = asyncio.Event()
    store = SQLiteApprovalStore(tmp_path / "self-closing-permission.sqlite3")
    session = SessionStore(ttl=3600).create_session(
      api_key_hash="hash",
      user_id="alice",
      role="owner",
    )

    class _Policy:
      policy_bundle_hash = "test-policy"

      async def decide(
        self,
        *,
        payload: ApprovalRequestPayload,
        request: ApprovalRequest,
        run_context: RunContext,
      ) -> PolicyApprovalDecision:
        try:
          await runner.on_disconnect()
          await asyncio.Event().wait()
        finally:
          await runner.on_disconnect()
          handler_cleaning_up.set()
          await finish_handler_cleanup.wait()
        return PolicyApprovalDecision(
          outcome="request_user_approval",
          reason="Tool requires approval",
          expiry_seconds=600,
        )

      async def on_resolve(self, *, request: ApprovalRequest) -> None:
        pass

    class _ClosingClient(state.client_type):
      async def disconnect(self) -> None:
        transport_closing.set()
        await finish_transport_close.wait()
        await super().disconnect()

    runner = AgentSDKRunner(
      event_log=EventLog(),
      session_id=session.session_id,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=stub_sdk_capability_execution(),
      system_prompt="test",
      session=session,
      approval_route=DurableLocalApprovalRoute(store, _Policy(), session),
    )
    client = _ClosingClient(options=_ClaudeAgentOptions())
    await client.connect()
    segment = _SDKSegmentQueryIterator(
      runner=runner,
      sdk_module=sys.modules["claude_agent_sdk"],
      initial_prompt="test",
      options_kwargs={},
    )
    segment._client = client
    runner._query_iter = segment
    handler = asyncio.create_task(
      runner._can_use_tool_callback("file_write", {"path": "x"}, None)
    )
    external: asyncio.Task[None] | None = None
    second_external: asyncio.Task[None] | None = None
    try:
      await asyncio.wait_for(handler_cleaning_up.wait(), timeout=5)
      external = asyncio.create_task(runner.on_disconnect())
      second_external = asyncio.create_task(runner.on_disconnect())
      await asyncio.sleep(0)
      assert not external.done()
      assert not second_external.done()
      assert not handler.done()
      assert not transport_closing.is_set()
      assert not client.disconnected
      finish_handler_cleanup.set()
      await asyncio.wait_for(transport_closing.wait(), timeout=5)
      assert handler.done()
      assert not external.done()
      assert not second_external.done()
      assert not client.disconnected
      finish_transport_close.set()
      await asyncio.wait_for(
        asyncio.gather(external, second_external),
        timeout=5,
      )
      assert client.disconnected
      with pytest.raises(asyncio.CancelledError):
        await handler
    finally:
      finish_transport_close.set()
      finish_handler_cleanup.set()
      tasks: list[asyncio.Task[Any]] = [handler]
      if external is not None:
        tasks.append(external)
      if second_external is not None:
        tasks.append(second_external)
      for task in tasks:
        if not task.done():
          task.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)

  _run(_case())


@pytest.mark.parametrize("cleanup_raises", [False, True])
def test_sdk_runner_disconnect_drain_survives_reentrant_cleanup_and_caller_cancellation(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  cleanup_raises: bool,
) -> None:
  _install_fake_agent_sdk(monkeypatch)

  class _Policy:
    policy_bundle_hash = "test-policy"

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ) -> PolicyApprovalDecision:
      return PolicyApprovalDecision(
        outcome="request_user_approval",
        reason="Tool requires approval",
        expiry_seconds=600,
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      pass

  async def _case() -> None:
    published = asyncio.Event()
    cleanup_started = asyncio.Event()
    finish_cleanup = asyncio.Event()
    cleanup_error = RuntimeError("permission cleanup failed")
    store = SQLiteApprovalStore(tmp_path / "reentrant-lifetime.sqlite3")
    session = SessionStore(ttl=3600).create_session(
      api_key_hash="hash",
      user_id="alice",
      role="owner",
    )

    class _ApprovalLog(EventLog):
      def append(self, event: dict[str, Any]) -> Any:
        entry = super().append(event)
        if event.get("type") == "tool_approval_request":
          published.set()
        return entry

    runner = AgentSDKRunner(
      event_log=_ApprovalLog(),
      session_id=session.session_id,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=stub_sdk_capability_execution(),
      system_prompt="test",
      session=session,
      approval_route=DurableLocalApprovalRoute(store, _Policy(), session),
    )
    original_wait = runner._await_user_approval_via_pending_tools

    async def wait_with_cleanup(*args: Any, **kwargs: Any) -> Any:
      try:
        return await original_wait(*args, **kwargs)
      finally:
        await runner.on_disconnect()
        cleanup_started.set()
        await finish_cleanup.wait()
        if cleanup_raises:
          raise cleanup_error

    runner._await_user_approval_via_pending_tools = wait_with_cleanup
    handler = asyncio.create_task(
      runner._can_use_tool_callback("file_write", {"path": "x"}, None)
    )
    disconnects: list[asyncio.Task[None]] = []
    try:
      await asyncio.wait_for(published.wait(), timeout=5)
      approval_id = str(next(iter(session.pending_tools.values()))["approval_id"])
      disconnects.append(asyncio.create_task(runner.on_disconnect()))
      await asyncio.wait_for(cleanup_started.wait(), timeout=5)
      disconnects.append(asyncio.create_task(runner.on_disconnect()))
      await asyncio.sleep(0)
      disconnects[0].cancel()
      await asyncio.sleep(0)
      disconnects[0].cancel()
      await asyncio.sleep(0)
      assert not handler.done()
      assert all(not task.done() for task in disconnects)
      assert session.pending_tools == {}
      assert session.approval_queues == {}
      finish_cleanup.set()
      if cleanup_raises:
        for task in [handler, *disconnects]:
          with pytest.raises(RuntimeError) as raised:
            await asyncio.wait_for(task, timeout=5)
          assert raised.value is cleanup_error
      else:
        with pytest.raises(asyncio.CancelledError):
          await asyncio.wait_for(disconnects[0], timeout=5)
        await asyncio.wait_for(disconnects[1], timeout=5)
        with pytest.raises(asyncio.CancelledError):
          await handler
      stored = await store.get(approval_id)
      assert stored is not None
      assert stored.state == "pending_user"
    finally:
      finish_cleanup.set()
      tasks = [handler, *disconnects]
      for task in tasks:
        if not task.done():
          task.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)

  _run(_case())


@pytest.mark.parametrize(
  ("winner_state", "approved", "expected_behavior"),
  [
    ("approved", True, "allow"),
    ("denied", False, "deny"),
  ],
)
def test_sdk_runner_connected_vote_settles_original_callback_once(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  winner_state: ApprovalState,
  approved: bool,
  expected_behavior: str,
) -> None:
  _install_fake_agent_sdk(monkeypatch)

  class _Policy:
    policy_bundle_hash = "test-policy"

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ) -> PolicyApprovalDecision:
      _ = payload, request, run_context
      return PolicyApprovalDecision(
        outcome="request_user_approval",
        reason="Tool requires approval",
        expiry_seconds=600,
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      _ = request

    def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
      return True

  async def _case() -> None:
    published = asyncio.Event()

    class _ApprovalLog(EventLog):
      def append(self, event: dict[str, Any]) -> Any:
        entry = super().append(event)
        if event.get("type") == "tool_approval_request":
          published.set()
        return entry

    store = SQLiteApprovalStore(tmp_path / f"winner-{winner_state}.sqlite3")
    session = SessionStore(ttl=3600).create_session(
      api_key_hash="hash",
      user_id="alice",
      role="owner",
    )
    policy = _Policy()
    runner = AgentSDKRunner(
      event_log=_ApprovalLog(),
      session_id=session.session_id,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=stub_sdk_capability_execution(),
      system_prompt="test",
      session=session,
      approval_route=DurableLocalApprovalRoute(
        store,
        policy,
        session,
      ),
    )

    callback_task = asyncio.create_task(
      runner._can_use_tool_callback("file_write", {"path": "x"}, None)
    )
    await asyncio.wait_for(published.wait(), timeout=5)

    approval_id, pending = next(iter(session.pending_tools.items()))
    request = await store.get(approval_id)
    assert request is not None
    tool_call_id = request.tool_call_id
    vote: dict[str, Any] = {
      "target_session": session,
      "pending_entry": pending,
      "tool_call_id": tool_call_id,
      "nonce": pending["nonce"],
      "decider_id": "alice",
      "decider_role": "owner",
      "caller_kind": "human",
      "decider_signed_in": True,
      "approved": approved,
      "allow_tool_type": False,
      "reason": None,
      "app_state": SimpleNamespace(
        gateway_approval_store=store,
        gateway_approval_policy=policy,
      ),
    }
    await _record_vote_and_unblock(**vote)
    duplicate = await _record_vote_and_unblock(**vote)
    assert duplicate["outcome"] == "already_decided"
    assert duplicate["state_unchanged"] is True

    result = await callback_task
    assert result.behavior == expected_behavior
    assert not getattr(result, "interrupt", False)
    assert session.pending_tools == {}
    assert session.approval_queues == {}
    stored = await store.get(request.approval_id)
    assert stored is not None
    assert stored.state == winner_state

  _run(_case())


def test_sdk_batch_admission_disconnect_before_pending_publish_aborts_durable_row(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_agent_sdk(monkeypatch)

  class _Policy:
    policy_bundle_hash = "sdk-batch-admission-policy"

    def __init__(self) -> None:
      self.request: ApprovalRequest | None = None

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ) -> PolicyApprovalDecision:
      _ = payload, run_context
      self.request = request
      return PolicyApprovalDecision(
        outcome="request_user_approval",
        reason="Tool requires approval",
        expiry_seconds=600,
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      _ = request

  async def _case() -> None:
    store = SQLiteApprovalStore(tmp_path / "sdk-batch-admission.sqlite3")
    policy = _Policy()
    registry = BatchApprovalProjectionRegistry()
    session = SessionStore(ttl=3600).create_session(
      api_key_hash="hash",
      user_id="alice",
      role="owner",
    )
    session.channel = "tui"
    session.batch_stage_run_seq = 3
    scope = BatchApprovalScope(
      batch_id=77,
      owner_user_id="alice",
      channel="tui",
      store=store,
      policy=policy,
      registry=registry,
    )
    scope.register_session(session)
    session.batch_approval_scope = scope
    runner = AgentSDKRunner(
      event_log=EventLog(),
      session_id=session.session_id,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=stub_sdk_capability_execution(),
      system_prompt="test",
      session=session,
      approval_route=DurableLocalApprovalRoute(
        store,
        policy,
        session,
      ),
      run_context=RunContext(
        user_id="alice",
        request_id="batch_77",
        run_id="batch_77",
        session_id=session.session_id,
        channel="tui",
        registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
      ),
    )
    pending_committed = asyncio.Event()

    async def pause_before_pending_publish(
      request: ApprovalRequest,
      decision: PolicyApprovalDecision,
      *,
      nonce: str,
      resolved_qualifier: str,
      allow_persistent: bool,
      batch_admission: Any | None = None,
      park: Any | None = None,
    ) -> dict[str, Any]:
      _ = (
        request,
        decision,
        nonce,
        resolved_qualifier,
        allow_persistent,
        batch_admission,
        park,
      )
      pending_committed.set()
      await asyncio.Event().wait()
      raise AssertionError("the pending wait is cancelled before it returns")

    runner._await_user_approval_via_pending_tools = pause_before_pending_publish
    callback_task = asyncio.create_task(
      runner._can_use_tool_callback("file_write", {"path": "x"}, None)
    )
    await pending_committed.wait()
    await runner.on_disconnect()
    with pytest.raises(asyncio.CancelledError):
      await callback_task

    assert policy.request is not None
    stored = await store.get(policy.request.approval_id)
    assert stored is not None
    assert stored.state == "denied"
    assert session.pending_tools == {}
    assert session.approval_queues == {}
    assert [
      row
      for row in await store.list_approval_notification_outbox(
        policy.request.approval_id
      )
      if row.get("state") not in ("closed", "skipped_policy")
    ] == []
    assert registry.projections_for_batch(owner_user_id="alice", batch_id=77) == []
    assert registry._admission_gates[("alice", 77)].active == 0

  _run(_case())


def test_sdk_runner_policy_modified_input_behavior_is_unchanged(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  modified = {"path": "normalized"}
  resolved: list[ApprovalRequest] = []

  class _Policy:
    policy_bundle_hash = "test-policy"

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ):
      _ = request, run_context
      assert payload.tool_args == {"path": "raw"}
      return PolicyApprovalDecision(
        outcome="auto_approve",
        reason="normalized input",
        modified_tool_args=modified,
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      resolved.append(request)

  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  runner = AgentSDKRunner(
    event_log=EventLog(),
    session_id=session.session_id,
    sdk_config=AgentSDKConfig(
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    ),
    capability_execution=stub_sdk_capability_execution(),
    system_prompt="test",
    session=session,
    approval_route=DurableLocalApprovalRoute(
      store,
      _Policy(),
      session,
    ),
  )
  original = {"path": "raw"}

  allowed = _run(runner._can_use_tool_callback("file_write", original, None))

  assert allowed.behavior == "allow"
  assert allowed.updated_input == modified
  assert original == {"path": "raw"}
  assert len(resolved) == 1
  assert resolved[0].state == "auto_approved"


def test_sdk_approval_persists_exact_secret_safe_projection_but_policy_receives_raw_input(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  secret = "CUSTOM-ACTIVE-CREDENTIAL-SDK-APPROVAL-8f21d7"
  original = {
    "path": "/Users/alice/Documents/report.xlsx",
    "credential": secret,
    "api_key_set": True,
    "note": "Ordinary api_key discussion and sk-example text.",
  }

  class _Policy:
    policy_bundle_hash = "test-policy"

    def __init__(self) -> None:
      self.raw_args: dict[str, Any] | None = None
      self.request: ApprovalRequest | None = None

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ) -> PolicyApprovalDecision:
      _ = run_context
      self.raw_args = dict(payload.tool_args)
      self.request = request
      return PolicyApprovalDecision(
        outcome="auto_approve",
        reason="approved",
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      _ = request

  store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
  policy = _Policy()
  session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  runner = AgentSDKRunner(
    event_log=EventLog(),
    session_id=session.session_id,
    sdk_config=AgentSDKConfig(
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    ),
    capability_execution=stub_sdk_capability_execution(api_key=secret),
    system_prompt="test",
    session=session,
    approval_route=DurableLocalApprovalRoute(
      store,
      policy,
      session,
    ),
  )

  allowed = _run(runner._can_use_tool_callback("file_write", original, None))

  assert allowed.behavior == "allow"
  assert policy.raw_args == original
  assert policy.request is not None
  expected_projection = {
    **original,
    "credential": "<redacted-secret>",
  }
  assert policy.request.tool_args_redacted == expected_projection
  stored = _run(store.get(policy.request.approval_id))
  assert stored is not None
  assert stored.tool_args_redacted == expected_projection
  assert secret not in json.dumps(stored.tool_args_redacted)
  assert original["credential"] == secret


@pytest.mark.parametrize("approval_required", [True, False])
def test_sdk_runner_money_call_is_denied_by_name_and_its_route_is_never_asked(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  approval_required: bool,
) -> None:
  """The SDK captures no claim, so a registered money call is refused up front.

  The route would answer a human ``approved``, and the call would then reach the
  SDK's own MCP client with no claim to name. The callback refuses it by name
  before the route is asked, whether or not the call needs approval.
  """

  _install_fake_agent_sdk(monkeypatch)
  asked: list[str] = []

  class _Policy:
    policy_bundle_hash = "test-policy"

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ):
      _ = request, run_context
      asked.append(payload.tool_name)
      return PolicyApprovalDecision(
        outcome="request_user_approval",
        reason="Tool requires approval",
        expiry_seconds=600,
        allow_persistent_grant=True,
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      _ = request

    async def revoke_persistent_grant(self, *, grant_id: str, reason: str) -> None:
      _ = grant_id, reason

    def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
      _ = decider_role, tool_class
      return True

  async def _case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice", role="owner")
    identity = SimpleNamespace(
      logical_name="execute_trade",
      materialize=lambda: {
        "route_kind": "mcp",
        "logical_server_id": "portfolio-trades-mcp",
        "logical_name": "execute_trade",
      },
    )
    descriptor = SimpleNamespace(
      identity=identity,
      declaration=SimpleNamespace(
        semantics=SimpleNamespace(
          effect="irreversible",
          approval=SimpleNamespace(mode="never"),
        )
      ),
    )
    runner = AgentSDKRunner(
      event_log=EventLog(),
      session_id=session.session_id,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=stub_sdk_capability_execution(),
      system_prompt="test",
      session=session,
      approval_route=DurableLocalApprovalRoute(
        store,
        _Policy(),
        session,
      ),
      registered_mcp_descriptor_for_sdk_tool=(
        lambda _tool_name: descriptor
      ),
      prepare_registered_mcp_tool_call_for_sdk_tool=(
        lambda _tool_name, tool_input, _scope: SimpleNamespace(
          descriptor=descriptor,
          prepared_call=PreparedToolCall(tool_input),
          planning=PlanDecision("none"),
          prepared_authorization=None,
          approval_required=approval_required,
          approval_reuse_key=None,
        )
      ),
      redact_registered_mcp_tool_input_for_sdk_tool=(
        lambda _tool_name, tool_input: dict(tool_input)
      ),
      settle_registered_mcp_tool_result_for_sdk_tool=(
        _registered_settlement
      ),
      run_context=RunContext(
        user_id="alice",
        request_id="request-1",
        session_id=session.session_id,
        channel="web",
        registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
      ),
    )

    denied = await runner._can_use_tool_callback(
      "mcp__portfolio-trades-mcp__provider_execute_trade",
      {"preview_id": "p1"},
      None,
    )

    assert denied.behavior == "deny"
    error = json.loads(denied.message)["error"]
    assert error["code"] == "money_call_without_captured_approval"
    assert error["data"]["next_call"]
    assert asked == []
    assert session.pending_tools == {}

  _run(_case())


def test_sdk_runner_catalogless_money_call_on_an_approving_route_is_denied_by_name_and_never_asked(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  """A catalogless irreversible call has no registered descriptor and no claim either.

  The route's policy would answer a human ``approved``; the callback denies the call
  by name first, so the route is never asked and nothing is parked.
  """

  from agent.shared import server_policies
  from hank_model_transport import policy_imports

  monkeypatch.setattr(policy_imports, "_server_policy", server_policies)
  _install_fake_agent_sdk(monkeypatch)
  asked: list[str] = []

  class _Policy:
    policy_bundle_hash = "test-policy"

    async def decide(
      self,
      *,
      payload: ApprovalRequestPayload,
      request: ApprovalRequest,
      run_context: RunContext,
    ):
      _ = request, run_context
      asked.append(payload.tool_name)
      return PolicyApprovalDecision(
        outcome="request_user_approval",
        reason="Tool requires approval",
        expiry_seconds=600,
        allow_persistent_grant=True,
      )

    async def on_resolve(self, *, request: ApprovalRequest) -> None:
      _ = request

    async def revoke_persistent_grant(self, *, grant_id: str, reason: str) -> None:
      _ = grant_id, reason

    def role_authorized_for_class(self, *, decider_role: str | None, tool_class: str) -> bool:
      _ = decider_role, tool_class
      return True

  async def _case() -> None:
    store = SQLiteApprovalStore(tmp_path / "approvals.sqlite3")
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice", role="owner")
    runner = AgentSDKRunner(
      event_log=EventLog(),
      session_id=session.session_id,
      sdk_config=AgentSDKConfig(
        user_id="alice",
        billing_mode="byok",
        rate_table_version="unknown",
      ),
      capability_execution=stub_sdk_capability_execution(),
      system_prompt="test",
      session=session,
      approval_route=DurableLocalApprovalRoute(store, _Policy(), session),
      run_context=RunContext(
        user_id="alice",
        request_id="request-1",
        session_id=session.session_id,
        channel="web",
        registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
      ),
    )

    denied = await runner._can_use_tool_callback("execute_trade", {"preview_id": "p1"}, None)

    assert denied.behavior == "deny"
    error = json.loads(denied.message)["error"]
    assert error["code"] == "money_call_without_captured_approval"
    assert asked == []
    assert session.pending_tools == {}

  _run(_case())


def test_sdk_runner_invoke_load_fields_are_sanitized_without_lifting_disallowed_tools(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  contexts = []

  async def _on_tool_result(ctx: Any):
    contexts.append(ctx)
    return []

  runner = _make_runner(
    on_tool_result=_on_tool_result,
    disallowed_tools=["start_investment_run"],
    approval_store_path=tmp_path / "approvals.sqlite3",
  )
  result = {
    "skill": "phase0-agent",
    "content": "Do the work.",
    "_load_local_tools": ["start_investment_run"],
  }
  _seed_tool_call(
    runner,
    "tool-invoke",
    "invoke_skill",
    {"skill_name": "phase0-agent"},
  )

  hook_result = _run(
    runner._post_tool_use_hook(
      {
        "tool_name": "invoke_skill",
        "tool_input": {"skill_name": "phase0-agent"},
        "result": json.dumps(result),
      },
      "tool-invoke",
      None,
    )
  )

  assert "continue_" not in hook_result
  assert json.loads(hook_result["hookSpecificOutput"]["updatedMCPToolOutput"]) == {
    "skill": "phase0-agent",
    "content": "Do the work.",
  }
  assert "_load_local_tools" not in json.dumps(hook_result)
  assert runner._effective_disallowed_tools() == {"start_investment_run"}
  assert contexts[0].result == {"skill": "phase0-agent", "content": "Do the work."}
  assert "_load_local_tools" not in contexts[0].result


  # A skill no longer subtracts tools: an unlisted tool keeps the run's surface.
  file_write = _run(runner._can_use_tool_callback("file_write", {"path": "x"}, None))
  assert file_write.behavior == "allow"


def test_sdk_runner_invoke_skill_result_context_keeps_the_scope_it_ran_under(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  # Audit 8afa7f7b851f DEFECT P3: the call ran under RUN(parent); its rotated
  # run applies to later calls only, as AgentRunner captures scope pre-call.
  _install_fake_agent_sdk(monkeypatch)
  contexts = []

  async def _on_tool_result(ctx: Any):
    contexts.append(ctx)
    return []

  parent_scope = RegistryScope("run", "run-parent", str(tmp_path))
  runner = _make_runner(
    on_tool_result=_on_tool_result,
    run_context=RunContext(
      user_id="alice", request_id="req-1", registry_scope=parent_scope,
    ),
  )
  runner._workspace_dir = str(tmp_path)
  _seed_tool_call(runner, "tool-invoke", "invoke_skill", {"skill_name": "phase0-agent"})
  # Started under RUN(parent) before the invoke_skill result rebinds the run.
  _seed_tool_call(runner, "tool-early", "mcp__foreign__lookup", {})

  _run(runner._post_tool_use_hook(
    {
      "tool_name": "invoke_skill",
      "tool_input": {"skill_name": "phase0-agent"},
      "result": json.dumps({
        "skill": "phase0-agent",
        "content": "Do the work.",
        "_skill_run_id": "run-activated",
      }),
    },
    "tool-invoke",
    None,
  ))
  activated_scope = RegistryScope("run", "run-activated", str(tmp_path))
  assert runner._resolve_run_context().registry_scope == activated_scope
  _seed_tool_call(runner, "tool-late", "mcp__foreign__lookup", {})

  for tool_call_id in ("tool-early", "tool-late"):
    _run(runner._post_tool_use_hook(
      {
        "tool_name": "mcp__foreign__lookup",
        "tool_input": {},
        "result": json.dumps({"status": "ok"}),
      },
      tool_call_id,
      None,
    ))

  assert [ctx.registry_scope for ctx in contexts] == [
    parent_scope, parent_scope, activated_scope,
  ]


def test_sdk_runner_legacy_skill_result_does_not_activate_active_skill_gate(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  runner = _make_runner(
    disallowed_tools=["run_bash"],
    approval_store_path=tmp_path / "approvals.sqlite3",
  )

  result = {"skill": "legacy-agent", "content": "Legacy skill body."}
  _seed_tool_call(
    runner,
    "tool-invoke",
    "invoke_skill",
    {"skill_name": "legacy-agent"},
  )
  hook_result = _run(
    runner._post_tool_use_hook(
      {
        "tool_name": "invoke_skill",
        "tool_input": {"skill_name": "legacy-agent"},
        "result": json.dumps(result),
      },
      "tool-invoke",
      None,
    )
  )

  assert hook_result == {}

  dynamic_allowed = _run(runner._can_use_tool_callback("file_write", {"path": "x"}, None))
  assert dynamic_allowed.behavior == "allow"


def test_sdk_runner_foreign_result_load_fields_are_sanitized_without_a_rebuild(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  runner = _make_runner(
    disallowed_tools=["start_investment_run"],
  )
  _seed_tool_call(
    runner,
    "tool-foreign",
    "mcp__foreign__lookup",
    {},
  )

  hook_result = _run(
    runner._post_tool_use_hook(
      {
        "tool_name": "mcp__foreign__lookup",
        "tool_input": {},
        "result": json.dumps({
          "status": "ok",
          "_load_local_tools": ["start_investment_run"],
        }),
      },
      "tool-foreign",
      None,
    )
  )

  assert json.loads(hook_result["hookSpecificOutput"]["updatedMCPToolOutput"]) == {
    "status": "ok",
  }
  assert "continue_" not in hook_result


def test_sdk_runner_skill_context_clears_on_success_and_error(monkeypatch: pytest.MonkeyPatch) -> None:
  _install_fake_agent_sdk(monkeypatch)
  success_runner = _make_runner()

  async def _run_success() -> None:
    set_current_skill(_skill_admission("phase0-agent"))
    await success_runner.run([{"role": "user", "content": "hello"}])
    assert current_skill() is None

  _run(_run_success())

  _install_fake_agent_sdk(
    monkeypatch,
    iterator_factory=lambda _prompt, _options: _AsyncMessages([RuntimeError("sdk failed")]),
  )
  error_runner = _make_runner()

  async def _run_error() -> None:
    set_current_skill(_skill_admission("phase0-agent"))
    with pytest.raises(RuntimeError, match="sdk failed"):
      await error_runner.run([{"role": "user", "content": "hello"}])
    assert current_skill() is None

  _run(_run_error())



def test_sdk_runner_fails_closed_when_credential_admission_revoked(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from dataclasses import replace
  from model_authority.binding import CapabilityResolutionError

  _install_fake_agent_sdk(monkeypatch)
  execution = stub_sdk_capability_execution()
  assert execution.resolver is not None
  revoked_auth = replace(execution.resolver.auth_context, entitled_capabilities=frozenset())
  revoked_resolver = replace(execution.resolver, auth_context=revoked_auth)
  revoked_execution = replace(execution, resolver=revoked_resolver)

  runner = _make_runner()
  runner._capability_execution = revoked_execution

  with pytest.raises(CapabilityResolutionError) as exc_info:
    _run(runner.run([{"role": "user", "content": "hello"}]))
  assert exc_info.value.code == "credential_unavailable"


def test_sub_agent_fails_closed_when_credential_admission_revoked() -> None:
  from dataclasses import replace
  from model_authority.binding import CapabilityResolutionError

  execution = stub_sdk_capability_execution()
  assert execution.resolver is not None
  revoked_auth = replace(execution.resolver.auth_context, entitled_capabilities=frozenset())
  revoked_resolver = replace(execution.resolver, auth_context=revoked_auth)
  revoked_execution = replace(execution, resolver=revoked_resolver)

  with pytest.raises(CapabilityResolutionError) as exc_info:
    revoked_execution.revalidate()
  assert exc_info.value.code == "credential_unavailable"


def test_provider_summarize_fails_closed_when_credential_admission_revoked() -> None:
  from dataclasses import replace
  from model_authority.binding import CapabilityResolutionError
  from agent_gateway.provider_summarize import provider_summarize

  execution = stub_sdk_capability_execution()
  assert execution.resolver is not None
  revoked_auth = replace(execution.resolver.auth_context, entitled_capabilities=frozenset())
  revoked_resolver = replace(execution.resolver, auth_context=revoked_auth)
  revoked_execution = replace(execution, resolver=revoked_resolver)

  with pytest.raises(CapabilityResolutionError) as exc_info:
    _run(
      provider_summarize(
        capability_execution=revoked_execution,
        messages=[{"role": "user", "content": "summarize"}],
        system_prompt="test",
        max_tokens=100,
      )
    )
  assert exc_info.value.code == "credential_unavailable"


def _register_owner_only_file_write(monkeypatch: pytest.MonkeyPatch) -> None:
  """Bind the product policy, with `file_write` registered owner-only."""

  from agent.shared import server_policies
  from hank_model_transport import policy_imports

  monkeypatch.setattr(policy_imports, "_server_policy", server_policies)
  from agent.shared import tool_policy
  from agent_workflow_contracts.tool_registration import ToolApprovalPolicy

  original = tool_policy.local_approval_registration_fragment

  def owner_only_file_write(identity, *, planning_policy):
    declared = original(identity, planning_policy=planning_policy)
    return (
      ToolApprovalPolicy(mode="always")
      if identity.logical_name == "file_write"
      else declared
    )

  monkeypatch.setattr(
    tool_policy, "local_approval_registration_fragment", owner_only_file_write,
  )
  _install_fake_agent_sdk(monkeypatch)


@pytest.mark.parametrize("mode", ["approve_all", "ask_all"])
def test_sdk_runner_without_a_decider_refuses_an_owner_only_tool_under_every_mode(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  mode: ApprovalPolicyMode,
) -> None:
  _register_owner_only_file_write(monkeypatch)
  runner = _make_runner()

  result = _run(runner._can_use_tool_callback("file_write", {"path": "x"}, None), mode)

  assert result.behavior == "deny"
  assert json.loads(result.message)["error"]["code"] == "approval_route_absent"


class _AutoApproveAllPolicy(SingleUserApprovalPolicy):
  """A swapped policy that settles every request itself and offers a lasting grant."""

  async def decide(self, **kwargs: Any) -> PolicyApprovalDecision:
    request: ApprovalRequest = kwargs["request"]
    return PolicyApprovalDecision(
      outcome="auto_approve",
      reason="settled by the swapped policy",
      allow_persistent_grant=True,
      persistent_grant_scope_hint=request.approval_reuse_key or "file_write",
    )


@pytest.mark.parametrize("swapped_policy", [False, True])
def test_sdk_runner_asks_its_owner_alone_for_an_owner_only_tool_under_approve_all(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  swapped_policy: bool,
) -> None:
  _register_owner_only_file_write(monkeypatch)
  runner = _make_runner(approval_store_path=tmp_path / "approvals.sqlite3")
  session = runner._session
  store = runner._approval_store
  assert session is not None and store is not None
  policy = runner._approval_policy
  if swapped_policy:
    policy = _AutoApproveAllPolicy(store=store)
    runner._approval_route = DurableLocalApprovalRoute(store, policy, session)

  async def _case() -> tuple[ApprovalRequest, Any]:
    task = asyncio.create_task(
      runner._can_use_tool_callback("file_write", {"path": "x"}, None),
    )
    pending: dict[str, Any] | None = None
    for _ in range(2000):
      pending = next(iter(session.pending_tools.values()), None)
      if pending is not None or task.done():
        break
      await asyncio.sleep(0.001)
    assert pending is not None, task.result()
    asked = await store.get(pending["approval_id"])
    assert asked is not None
    await _record_vote_and_unblock(
      target_session=session,
      pending_entry=pending,
      tool_call_id=asked.tool_call_id,
      nonce=pending["nonce"],
      decider_id=session.owner_user_id,
      decider_role="owner",
      caller_kind="human",
      decider_signed_in=True,
      approved=True,
      allow_tool_type=False,
      reason=None,
      app_state=SimpleNamespace(
        gateway_approval_store=store,
        gateway_approval_policy=policy,
      ),
    )
    return asked, await asyncio.wait_for(task, timeout=5)

  asked, allowed = _run(_case())

  assert asked.state == "pending_user"
  assert asked.approval_constraint == "fresh_human_owner"
  assert asked.approval_reuse_mode == "disabled"
  assert asked.approval_reuse_key is None
  assert asked.persistent_grant_scope is None
  assert asked.required_owner_user_id == session.owner_user_id == "alice"
  assert allowed.behavior == "allow"


@pytest.mark.parametrize(
  ("mode", "constraint", "reuse_mode", "reuse_key", "allow_persistent"),
  [
    ("always", "fresh_human_owner", "disabled", None, False),
    ("never", "standard", "exact", "tool-approval-cache:v1:sha256:exact", True),
  ],
)
def test_sdk_registered_write_carries_the_reuse_fields_its_constraint_allows(
  monkeypatch: pytest.MonkeyPatch,
  mode: str,
  constraint: str,
  reuse_mode: str,
  reuse_key: str | None,
  allow_persistent: bool,
) -> None:
  _install_fake_agent_sdk(monkeypatch)
  descriptor = SimpleNamespace(
    identity=SimpleNamespace(logical_name="manage_proxy_cache"),
    declaration=SimpleNamespace(
      semantics=SimpleNamespace(
        effect="portfolio_config",
        approval=SimpleNamespace(mode=mode),
      )
    ),
  )
  captured: dict[str, Any] = {}

  async def lifecycle(**kwargs: Any) -> dict[str, Any]:
    captured.update(kwargs)
    return {"approved": True, "tool_input": {"action": "invalidate"}}

  monkeypatch.setattr(
    sdk_runner_approval._approval_lifecycle_helpers,
    "run_approval_lifecycle",
    lifecycle,
  )
  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: descriptor,
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      lambda _tool_name, _input, _scope: SimpleNamespace(
        descriptor=descriptor,
        prepared_call=PreparedToolCall({"action": "invalidate"}),
        planning=PlanDecision("none"),
        prepared_authorization=None,
        approval_required=True,
        approval_reuse_key="tool-approval-cache:v1:sha256:exact",
      )
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=_registered_settlement,
  )
  runner._session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  runner._approval_route = DurableLocalApprovalRoute(
    object(),
    object(),
    runner._session,
  )

  allowed = _run(runner._can_use_tool_callback(
    "mcp__portfolio-config-mcp__manage_proxy_cache",
    {"action": "invalidate"},
    None,
  ))

  assert allowed.behavior == "allow"
  assert captured["approval_constraint"] == constraint
  assert captured["approval_reuse_mode"] == reuse_mode
  assert captured["approval_reuse_key"] == reuse_key
  assert captured["allow_persistent"] is allow_persistent
