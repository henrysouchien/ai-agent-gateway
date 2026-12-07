# ruff: noqa: E402

"""The route contract itself: what can be spelled, and what cannot.

S11 a durable-local route cannot be spelled without the session its ledger row
binds to; S12 a dispatcher with a live route has exactly one session, and a
dispatcher with no route has no ledger; S13 one writer in the gateway
construction funnel.
"""

from __future__ import annotations
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
from agent_gateway.registry_scope import NoRegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test

import asyncio
import dataclasses
import sys
import time
from collections.abc import Callable
from dataclasses import fields
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Literal

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import McpClientManager, ToolDispatcher
from agent_gateway.approval_route import (
  DurableLocalApprovalRoute,
  NoApprovalRoute,
  ParentDelegatedApprovalRoute,
)
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.autonomous_approval_channel import (
  AutonomousApprovalChannelChild,
)
from agent_gateway.dispatcher_factory import (
  GatewayDispatcherDeps,
  InvocationPrincipal,
  build_tool_dispatcher,
)
from agent_gateway.tool_dispatcher import LocalToolHandler
from agent_gateway.tool_dispatcher_helpers import ToolResult
from agent_gateway.session import GatewaySession
from agent_gateway.single_user_policy import SingleUserApprovalPolicy


class _NullMcp(McpClientManager):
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
    raise AssertionError("no MCP call is expected")


def _session(session_id: str = "sess-route") -> GatewaySession:
  now = int(time.time())
  return GatewaySession(
    session_id=session_id,
    api_key_hash="hash",
    created_at=now,
    expires_at=now + 600,
    user_id="alice",
    role="owner",
    channel="web",
  )


def _store(tmp_path: Path) -> SQLiteApprovalStore:
  return SQLiteApprovalStore(tmp_path / "approvals.sqlite3")


def _policy() -> SingleUserApprovalPolicy:
  return SingleUserApprovalPolicy()

def _invoke_constructor(
  constructor: Callable[..., object],
  *args: object,
) -> object:
  """Call a constructor dynamically so invalid-runtime contract cases stay invalid."""

  return constructor(*args)


# --- S11 -------------------------------------------------------------------


def test_durable_route_cannot_be_spelled_without_a_session(
  tmp_path: Path,
) -> None:
  store = _store(tmp_path)
  policy = _policy()
  session = _session()

  with pytest.raises(TypeError):
    _invoke_constructor(DurableLocalApprovalRoute, store, policy)
  with pytest.raises(TypeError):
    _invoke_constructor(DurableLocalApprovalRoute, store, policy, None)
  with pytest.raises(TypeError):
    _invoke_constructor(DurableLocalApprovalRoute, store, policy, object())
  with pytest.raises(ValueError):
    _invoke_constructor(DurableLocalApprovalRoute, None, policy, session)
  with pytest.raises(ValueError):
    _invoke_constructor(DurableLocalApprovalRoute, store, None, session)

  route = DurableLocalApprovalRoute(store, policy, session)
  assert route.store is store
  assert route.policy is policy
  assert route.session is session


def test_delegated_route_requires_its_exact_channel_and_session() -> None:
  session = _session()
  channel = object.__new__(AutonomousApprovalChannelChild)

  with pytest.raises(TypeError):
    _invoke_constructor(ParentDelegatedApprovalRoute, channel, None)
  with pytest.raises(TypeError):
    _invoke_constructor(ParentDelegatedApprovalRoute, None, session)

  route = ParentDelegatedApprovalRoute(channel, session)
  assert route.channel is channel
  assert route.session is session


def test_no_approval_route_is_the_only_sessionless_variant() -> None:
  assert [f.name for f in dataclasses.fields(NoApprovalRoute)] == []
  for route in (DurableLocalApprovalRoute, ParentDelegatedApprovalRoute):
    assert "session" in {f.name for f in dataclasses.fields(route)}


# --- S12 -------------------------------------------------------------------








class _IrreversibleDispatcher(ToolDispatcher):
  def _resolve_tool_class(self, tool_name: str):
    _ = tool_name
    return "irreversible"


def test_no_approval_route_refuses_an_irreversible_tool_and_never_dispatches_it() -> None:
  executed: list[dict[str, Any]] = []

  async def _place_order(tool_input: dict[str, Any], **_kwargs: Any) -> ToolResult:
    executed.append(dict(tool_input))
    return {"ok": True}, None

  dispatcher = _IrreversibleDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_NullMcp(),
    local_tool_handlers={"place_order": _place_order},
    role="owner",
    needs_approval=lambda _name, _tool_input, _qualifier: True,
    run_context=run_context_for_test(registry_scope=NoRegistryScope()),
  )

  result, error = asyncio.run(dispatcher.dispatch("call-1", "place_order", {"ticker": "AAPL"}))

  assert result is None
  assert error is not None
  assert error["code"] == "approval_required"
  assert executed == []


def test_vote_on_a_pending_entry_with_no_ledger_id_is_refused_and_queues_nothing() -> None:
  from agent_gateway.approvals import ApprovalActionError, _record_vote_and_unblock

  session = _session()
  queue: asyncio.Queue = asyncio.Queue(maxsize=1)
  pending = {
    "nonce": "nonce-1",
    "status": "approval_pending",
    "tool_name": "place_order",
  }
  session.pending_tools["call-1"] = pending
  session.approval_queues["call-1"] = queue

  with pytest.raises(ApprovalActionError) as refused:
    asyncio.run(
      _record_vote_and_unblock(
        target_session=session,
        pending_entry=pending,
        tool_call_id="call-1",
        nonce="nonce-1",
        decider_id="alice",
        decider_role="owner",
        caller_kind="human",
        approved=True,
        allow_tool_type=False,
        reason=None,
        app_state=SimpleNamespace(),
      )
    )

  assert refused.value.status_code == 404
  assert refused.value.payload == {"error": "Approval request not found"}
  assert queue.empty()
  assert pending["status"] == "approval_pending"


def test_run_read_lists_a_pending_ask_only_by_its_own_ids() -> None:
  from agent_gateway.control_plane.runs_helpers import _pending_approval

  session = _session()
  session.pending_tools["approval-0"] = {
    "status": "approval_pending", "nonce": "n-0", "tool_name": "place_order",
  }
  session.pending_tools["approval-1"] = {
    "status": "approval_pending", "nonce": "n-1", "tool_name": "place_order",
    "approval_id": "approval-1",
  }
  assert _pending_approval(session) is None

  session.pending_tools["approval-2"] = {
    "status": "approval_pending", "nonce": "n-2", "tool_name": "place_order",
    "approval_id": "approval-2", "tool_call_id": "call_0",
  }
  listed = _pending_approval(session)
  assert listed is not None
  assert (listed.approval_id, listed.pending_id) == ("approval-2", "call_0")


# --- S13 -------------------------------------------------------------------


class _CapturingDispatcher:
  captured: dict[str, object] = {}

  def __init__(self, **kwargs: object) -> None:
    type(self).captured = dict(kwargs)


def test_gateway_construction_funnel_has_one_route_writer(
  tmp_path: Path,
) -> None:
  # Process resources, never a run's authority: deps carry handles, not a route.
  assert "approval_route" not in {
    dep_field.name for dep_field in fields(GatewayDispatcherDeps)
  }

  store = _store(tmp_path)
  policy = _policy()
  # Deliberately real, so a NoApprovalRoute for chat_embedded cannot be an
  # accident of this process happening to hold nothing.
  deps = GatewayDispatcherDeps(
    mcp_client=_NullMcp(),
    approval_store=store,
    approval_policy=policy,
    mcp_meta_inject_servers=frozenset(),
  )

  def _build(
    profile: Literal["chat_embedded", "interactive"],
  ) -> tuple[dict[str, object], GatewaySession]:
    session = _session(f"sess-{profile}")
    principal = InvocationPrincipal.from_session(session)
    build_tool_dispatcher(
      deps,
      capability_bind=TEST_CAPABILITY_BIND,
      principal=principal,
      profile=profile,
      run_context=run_context_for_test(registry_scope=NoRegistryScope()),
      event_log=None,
      session_id=session.session_id,
      needs_approval=lambda *_a: False,
      local_tool_handlers={},
      _tool_dispatcher_cls=_CapturingDispatcher,
      _excel_tool_dispatcher_cls=lambda **kwargs: kwargs["base"],
    )
    return dict(_CapturingDispatcher.captured), principal.session

  chat_kwargs, _chat_session = _build("chat_embedded")
  assert isinstance(chat_kwargs["approval_route"], NoApprovalRoute)
  assert not {"store", "policy", "session"} & chat_kwargs.keys()

  interactive_kwargs, interactive_session = _build("interactive")
  interactive_route = interactive_kwargs["approval_route"]
  assert isinstance(interactive_route, DurableLocalApprovalRoute)
  assert interactive_route == DurableLocalApprovalRoute(
    store,
    policy,
    interactive_session,
  )
  assert interactive_route.session is interactive_session
  assert "store" not in interactive_kwargs
  assert "policy" not in interactive_kwargs


def test_child_approval_route_retains_parent_delegated_writer_and_parks_owner_on_child_park(
  tmp_path: Path,
) -> None:
  from agent_gateway.approval_route import (
    InProcessDelegatedApprovalRoute,
    child_approval_route,
    route_parks_owner_on_child_park,
  )

  session = _session()
  channel = object.__new__(AutonomousApprovalChannelChild)

  async def _writer(_payload: dict[str, Any]) -> None:
    return None

  delegated = ParentDelegatedApprovalRoute(
    channel, session, private_capture_writer=_writer,
  )
  child_route = child_approval_route(delegated)
  grandchild_route = child_approval_route(child_route)
  assert child_route is delegated
  assert grandchild_route is delegated
  assert isinstance(grandchild_route, ParentDelegatedApprovalRoute)
  assert grandchild_route.private_capture_writer is _writer
  assert route_parks_owner_on_child_park(delegated) is True
  assert route_parks_owner_on_child_park(
    ParentDelegatedApprovalRoute(channel, session, private_capture_writer=None)
  ) is False

  durable = DurableLocalApprovalRoute(_store(tmp_path), _policy(), session)
  in_process_child = child_approval_route(durable)
  assert isinstance(in_process_child, InProcessDelegatedApprovalRoute)
  assert route_parks_owner_on_child_park(durable) is False
  assert route_parks_owner_on_child_park(in_process_child) is False
  assert route_parks_owner_on_child_park(NoApprovalRoute()) is False
