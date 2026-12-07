from __future__ import annotations
from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND

import asyncio
from collections.abc import Mapping
from types import SimpleNamespace
from uuid import uuid4

import pytest

from gateway_test_support.host_policy import owner_session_host_policy

from agent_gateway import ToolDispatcher
from gateway_test_support.money_call_claim_support import (
  CANCEL_CONFIRMATION_TOOL,
  TRADE_CONFIRMATION_TOOL,
  MONEY_TOOL,
  READ_TOOL,
  RecordingRiskMcp,
  declare_money_policy,
  money_call_harness,
)
from agent_gateway.mcp_client import McpClientManager


class _Mcp(McpClientManager):
  def __init__(self, sequence: list[str] | None = None) -> None:
    super().__init__(config_path=None)
    self.calls: list[tuple[str, object, dict[str, object]]] = []
    self.sequence = sequence

  def is_mcp_tool(self, name: str) -> bool:
    _ = name
    return True

  def get_server_for_tool(self, name: str) -> str:
    _ = name
    return "portfolio-trades-mcp"

  async def call_tool(
    self,
    name: str,
    tool_input: object,
    meta: dict[str, object] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: object | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
  ) -> tuple[object | None, dict[str, object] | None]:
    _ = abort_event, gateway_session, allow_uncertain_replay, trusted_dispatch_scope
    if self.sequence is not None:
      self.sequence.append("mcp")
    call_options: dict[str, object] = {}
    if meta is not None:
      call_options["meta"] = meta
    self.calls.append((name, tool_input, call_options))
    return {"ok": True}, None


def _commercial():
  context_id = uuid4()
  authorization_id = uuid4()
  workflow_id = uuid4()
  return SimpleNamespace(
    claim=SimpleNamespace(context_id=context_id, entitlement_revision=42),
    authorization=SimpleNamespace(
      authorization_id=authorization_id,
      workflow_run_id=workflow_id,
      request_id="request-commercial-1",
      session_id="session-commercial-1",
      operation="messages.create",
      capability_id="portfolio.review",
      provider="anthropic",
      billing_mode="metered",
    ),
  )


@pytest.fixture
def irreversible_tool_policy(owner_session_host_policy):
  owner_session_host_policy.get_tool_class = lambda _server, _name: "irreversible"


class _SequencedRiskMcp(RecordingRiskMcp):
  def __init__(self, sequence: list[str]) -> None:
    super().__init__()
    self.sequence = sequence

  async def call_tool(self, name, tool_input, *args, **kwargs):
    # Risk's confirmation reads happen at the ask; the sequence is the money call's.
    if name not in (TRADE_CONFIRMATION_TOOL, CANCEL_CONFIRMATION_TOOL):
      self.sequence.append("mcp")
    return await super().call_tool(name, tool_input, *args, **kwargs)


def test_irreversible_rechecks_after_approval_and_injects_token_free_lineage(
  tmp_path,
  owner_session_host_policy,
) -> None:
  declare_money_policy(owner_session_host_policy)
  sequence: list[str] = []
  commercial = _commercial()
  rechecks = []

  def recheck(context):
    sequence.append("recheck")
    rechecks.append(context)

  async def scenario():
    harness = money_call_harness(
      tmp_path,
      _SequencedRiskMcp(sequence),
      commercial_work_start=commercial,
      commercial_irreversible_recheck=recheck,
      commercial_mcp_servers=frozenset({"portfolio-trades-mcp"}),
    )
    park = await harness.park("call-1", {"preview_id": "preview-1"})
    await harness.decide(park)
    sequence.append("approval")
    result = await harness.execute(park)
    return harness, park, result

  harness, park, (result, error) = asyncio.run(scenario())

  assert error is None
  assert result == {"status": "success"}
  assert rechecks == [commercial]
  assert sequence == ["approval", "recheck", "mcp"]
  [sent] = harness.mcp.sent
  meta = sent["meta"]["hank_commercial"]
  assert isinstance(meta, dict)
  assert meta == {
    "tool_name": "execute_trade",
    "execution_context_id": str(commercial.claim.context_id),
    "work_authorization_id": str(commercial.authorization.authorization_id),
    "workflow_run_id": str(commercial.authorization.workflow_run_id),
    "entitlement_revision": 42,
    "request_id": "request-commercial-1",
    "session_id": "session-commercial-1",
    "operation": "messages.create",
    "capability_id": "portfolio.review",
    "provider": "anthropic",
    "billing_mode": "metered",
  }
  # The lineage rides beside the approval's claim, and holds none of it.
  token = harness.ledger_claim_token(park.approval_id)
  assert token and sent["meta"]["hank/approval-claim"] == token
  assert token not in repr(meta)


@pytest.mark.usefixtures("irreversible_tool_policy")
def test_irreversible_live_recheck_failure_never_calls_mcp() -> None:
  mcp = _Mcp()

  def deny(_context):
    raise RuntimeError("revoked")

  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp,
    role="owner",
    needs_approval=lambda *_args, **_kwargs: False,
    commercial_work_start=_commercial(),
    commercial_irreversible_recheck=deny,
    commercial_mcp_servers=frozenset({"portfolio-trades-mcp"}),
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  result, error = asyncio.run(
    dispatcher.dispatch(
      "call-1",
      "execute_trade",
      {"preview_id": "preview-1"},
      advertised_tool_names=frozenset({"execute_trade"}),
    )
  )

  assert result is None
  assert error == {
    "code": "commercial_irreversible_authority_invalid",
    "message": "Fresh commercial authority is invalid or expired.",
  }
  assert mcp.calls == []


@pytest.mark.usefixtures("irreversible_tool_policy")
def test_commercial_dispatch_denies_untrusted_mcp_without_metadata_leak() -> None:
  mcp = _Mcp()
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp,
    role="owner",
    needs_approval=lambda *_args, **_kwargs: False,
    commercial_work_start=_commercial(),
    commercial_irreversible_recheck=lambda _context: None,
    commercial_mcp_servers=frozenset({"different-server"}),
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  result, error = asyncio.run(
    dispatcher.dispatch(
      "call-1",
      "execute_trade",
      {"preview_id": "preview-1"},
      advertised_tool_names=frozenset({"execute_trade"}),
    )
  )

  assert result is None
  assert error is not None
  assert error["code"] == "commercial_mcp_destination_denied"
  assert mcp.calls == []


@pytest.mark.usefixtures("irreversible_tool_policy")
def test_missing_irreversible_recheck_fails_closed() -> None:
  mcp = _Mcp()
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp,
    role="owner",
    needs_approval=lambda *_args, **_kwargs: False,
    commercial_work_start=_commercial(),
    commercial_mcp_servers=frozenset({"portfolio-trades-mcp"}),
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  result, error = asyncio.run(
    dispatcher.dispatch(
      "call-1",
      "execute_trade",
      {"preview_id": "preview-1"},
      advertised_tool_names=frozenset({"execute_trade"}),
    )
  )

  assert result is None
  assert error is not None
  assert error["code"] == "commercial_irreversible_authority_unavailable"
  assert mcp.calls == []


def test_noncommercial_dispatch_remains_metadata_free(owner_session_host_policy) -> None:
  declare_money_policy(owner_session_host_policy)
  mcp = RecordingRiskMcp()
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp,
    role="owner",
    needs_approval=lambda *_args, **_kwargs: False,
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  result, error = asyncio.run(
    dispatcher.dispatch(
      "call-1",
      READ_TOOL,
      {"ticker": "SGOV"},
      advertised_tool_names=frozenset({READ_TOOL}),
    )
  )

  assert error is None
  assert result == {"status": "success"}
  assert mcp.sent[0]["meta"] == {}


def test_noncommercial_money_call_with_no_claim_is_refused_and_sends_nothing(
  owner_session_host_policy,
) -> None:
  declare_money_policy(owner_session_host_policy)
  mcp = RecordingRiskMcp()
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp,
    role="owner",
    needs_approval=lambda *_args, **_kwargs: False,
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  result, error = asyncio.run(
    dispatcher.dispatch(
      "call-1",
      MONEY_TOOL,
      {"preview_id": "preview-1"},
      advertised_tool_names=frozenset({MONEY_TOOL}),
    )
  )

  assert result is None
  assert error is not None
  assert error["code"] == "money_call_without_captured_approval"
  assert mcp.sent == []
