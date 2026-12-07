"""`McpClientManager.get_policy_tool_name` answers from one attestation per published topology.

Attesting a tool's logical policy name rebuilds every route binding of its server. Callers ask
one name at a time (the tools array asks every tool of every live server on each render), so
rebuilding per ask made one render quadratic in a server's tool count: on 2026-11-17 the placed
runtime's event loop spent whole seconds per tool call in it. The answer for every name is the
rebuilt one; a server is attested again whenever the published topology is replaced.
"""
from __future__ import annotations

import asyncio
from typing import Any, Mapping

import pytest
from mcp.types import CallToolResult, ListToolsResult, PaginatedRequestParams, Tool

import agent_gateway.mcp_client as mcp_client_module
from agent_gateway.mcp_client import McpClientManager, _ConnectedServerState, _ServerState
from agent_workflow_contracts.tool_registration import (
  McpInputPreparationRoute,
  index_mcp_input_preparation_routes,
)

_ALIASES = {"fetch_financials": "fmp_fetch", "fetch_profile": "fmp_profile"}


def _definition(name: str) -> dict[str, Any]:
  return {
    "name": name,
    "description": f"Tool {name}",
    "input_schema": {"type": "object", "properties": {"ticker": {"type": "string"}}},
  }


class _RecordingSession:
  def __init__(self, names: list[str] | None = None) -> None:
    self.names = names or []
    self.calls: list[dict[str, Any]] = []

  async def initialize(self) -> object:
    return None

  async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult:
    assert params is None or params.cursor is None
    return ListToolsResult(
      tools=[
        Tool(name=name, description=f"Tool {name}", input_schema={"type": "object", "properties": {}})
        for name in self.names
      ],
      next_cursor=None,
    )

  async def call_tool(
    self,
    name: str,
    arguments: Mapping[str, object],
    *,
    read_timeout_seconds: float | None,
    meta: Mapping[str, object] | None = None,
  ) -> CallToolResult:
    _ = read_timeout_seconds, meta
    self.calls.append({"name": name, "tool_input": dict(arguments)})
    return CallToolResult(is_error=False, structured_content={"ok": True}, content=[])


def _state(name: str, tools: list[str], *, prefix: str = "") -> _ServerState:
  return _ServerState(
    name=name,
    session=_RecordingSession(),
    exit_contexts=[],
    tool_definitions=[_definition(tool) for tool in tools],
    tool_names=set(tools),
    tool_prefix=prefix,
    config=None,
  )


def _catalogue() -> McpClientManager:
  """A plain server, a prefixed one, two that collide on a name, a builtin collision and a
  logical server whose tools are aliases of another server's."""
  manager = McpClientManager(
    config_path=None,
    builtin_tool_names={"builtin_tool"},
    allowed_servers={"fmp-mcp", "market-data-mcp", "plain-mcp", "edgar-mcp", "left-mcp", "right-mcp"},
    logical_server_routes={"market-data-mcp": "fmp-mcp"},
    logical_tool_aliases={"market-data-mcp": dict(_ALIASES)},
    provider_ids_by_server={"fmp-mcp": "fmp"},
  )
  manager._servers = {
    "fmp-mcp": _state("fmp-mcp", [*_ALIASES.values(), "fmp_search"]),
    "plain-mcp": _state("plain-mcp", ["get_quote", "builtin_tool"]),
    "edgar-mcp": _state("edgar-mcp", ["get_filings", "get_quote_history"], prefix="safe_"),
    "left-mcp": _state("left-mcp", ["shared_tool", "left_only"]),
    "right-mcp": _state("right-mcp", ["shared_tool", "right_only"]),
  }
  manager._apply_collision_filtering(
    policy_server_for_tool=lambda name: "market-data-mcp" if name in _ALIASES else None,
  )
  return manager


def _rebuilt_policy_tool_name(manager: McpClientManager, name: str) -> str | None:
  """The oracle: attest the owning server's routes again for this one ask."""
  server_name = manager._tool_to_server.get(name)
  if server_name is None:
    return None
  try:
    matches = tuple(
      binding.logical_name
      for binding in manager.get_server_tool_route_bindings({server_name})
      if binding.exposed_name == name
    )
  except (TypeError, ValueError):
    return None
  return matches[0] if len(matches) == 1 else None


def _every_name(manager: McpClientManager, *more: str) -> list[str]:
  names = set(manager._tool_to_server) | set(manager._prefixed_to_original.values()) | set(more)
  for state in manager._servers.values():
    names.update(str(definition["name"]) for definition in state.tool_definitions)
  return sorted(names | {"unknown", "", "builtin_tool", "shared_tool", *_ALIASES, *_ALIASES.values()})


def _answers(manager: McpClientManager, names: list[str]) -> dict[str, str | None]:
  return {name: manager.get_policy_tool_name(name) for name in names}


def _rebuilt(manager: McpClientManager, names: list[str]) -> dict[str, str | None]:
  return {name: _rebuilt_policy_tool_name(manager, name) for name in names}


def test_every_name_gets_the_answer_a_fresh_attestation_gives() -> None:
  manager = _catalogue()
  names = _every_name(manager)

  first = _answers(manager, names)
  assert first == _rebuilt(manager, names)
  assert _answers(manager, names) == first  # the second ask reads the kept attestation

  # The catalogue holds each case the rebuild decided, so the comparison is not vacuous.
  assert first["get_quote"] == "get_quote"
  assert first["safe_get_filings"] == "get_filings"  # a prefixed tool's policy name is the provider's
  assert first["get_filings"] is None  # the provider's own name is not an exposed route
  assert first["fetch_financials"] == "fetch_financials"  # a logical alias is its own policy name
  assert first["fmp_search"] == "fmp_search"
  assert first["builtin_tool"] is None and first["unknown"] is None and first[""] is None
  assert first["left_only"] == "left_only" and first["right_only"] == "right_only"
  assert sum(first[name] is not None for name in names) == len(manager._tool_to_server)


def test_a_forged_owner_names_nothing() -> None:
  manager = _catalogue()
  names = _every_name(manager)
  _answers(manager, names)

  manager._tool_to_server["fetch_financials"] = "wrong-mcp"

  assert manager.get_policy_tool_name("fetch_financials") is None
  assert _answers(manager, names) == _rebuilt(manager, names)


def test_a_server_whose_routes_do_not_attest_names_nothing_and_spares_the_others() -> None:
  manager = _catalogue()
  names = _every_name(manager)
  before = _answers(manager, names)

  # A live map loses an alias's provider name after the answers were kept: the logical
  # server's routes no longer attest, the physical servers' still do.
  manager._dispatch_to_original.pop("fetch_profile")

  after = _answers(manager, names)
  assert after == _rebuilt(manager, names)
  assert {name for name in names if before[name] != after[name]} == set(_ALIASES)
  assert all(after[name] is None for name in _ALIASES)


def test_a_server_that_relists_or_disconnects_is_attested_again() -> None:
  manager = McpClientManager(config_path=None)

  async def listed(name: str, tools: list[str], prefix: str = "") -> _ServerState:
    return await manager._initialize_session_state(
      name=name, session=_RecordingSession(tools), exit_contexts=[], tool_prefix=prefix,
    )

  async def scenario() -> None:
    first = await listed("first", ["lookup"], "first_")
    second = await listed("second", ["previous_read", "kept_read"])
    await manager._publish_server_states([first, second])
    published = _every_name(manager)
    assert _answers(manager, published) == _rebuilt(manager, published)
    assert manager.get_policy_tool_name("first_lookup") == "lookup"
    assert manager.get_policy_tool_name("previous_read") == "previous_read"

    # The server lists a different set: one tool gone, one kept, one new.
    await manager._publish_server_states([await listed("second", ["kept_read", "replacement_read"])])
    relisted = _every_name(manager, *published)
    assert _answers(manager, relisted) == _rebuilt(manager, relisted)
    assert manager.get_policy_tool_name("replacement_read") == "replacement_read"
    assert manager.get_policy_tool_name("previous_read") is None
    assert manager.get_policy_tool_name("first_lookup") == "lookup"

    # The servers disconnect: nothing is attested for a tool no server serves.
    await manager.shutdown()
    assert _answers(manager, relisted) == _rebuilt(manager, relisted)
    assert set(_answers(manager, relisted).values()) == {None}

  asyncio.run(scenario())


def test_two_routes_under_one_exposed_name_attest_no_policy_name(monkeypatch: pytest.MonkeyPatch) -> None:
  """A policy name feeds permission decisions, so a name two routes answer to is left unanswered.

  The manager's own `get_server_tool_route_bindings` refuses a duplicate exposed route
  (`duplicate MCP live exposed route`), so publication can never yield this; the bindings are
  stubbed on the instance to pin what the attestation does if a source of bindings ever does.
  """
  from types import SimpleNamespace

  manager = McpClientManager(config_path=None)
  manager._servers = {
    "plain-mcp": _state("plain-mcp", ["get_quote", "get_news"]),
    "other-mcp": _state("other-mcp", ["get_filing"]),
  }
  manager._apply_collision_filtering(policy_server_for_tool=lambda _name: None)
  attest = manager.get_server_tool_route_bindings

  def two_routes_for_one_name(server_names: set[str]) -> Any:
    if server_names != {"plain-mcp"}:
      return attest(server_names)
    return (
      SimpleNamespace(exposed_name="get_quote", logical_name="get_quote"),
      SimpleNamespace(exposed_name="get_news", logical_name="get_news"),
      SimpleNamespace(exposed_name="get_quote", logical_name="other_quote"),
    )

  monkeypatch.setattr(manager, "get_server_tool_route_bindings", two_routes_for_one_name)
  names = _every_name(manager)

  for _ in range(2):  # the kept attestation answers as the first one did
    answers = _answers(manager, names)
    assert answers == _rebuilt(manager, names)
    assert answers["get_quote"] is None
    assert answers["get_news"] == "get_news"  # the server's other names still answer
    assert answers["get_filing"] == "get_filing"


def test_asking_every_name_attests_each_server_once(monkeypatch: pytest.MonkeyPatch) -> None:
  manager = McpClientManager(config_path=None)
  sizes = {"wide-mcp": 40, "narrow-mcp": 5}
  manager._servers = {
    server: _state(server, [f"{server.split('-')[0]}_tool_{index}" for index in range(count)])
    for server, count in sizes.items()
  }
  manager._apply_collision_filtering(policy_server_for_tool=lambda _name: None)
  attested: list[frozenset[str]] = []
  rebuild = McpClientManager.get_server_tool_route_bindings

  def counted(self: McpClientManager, server_names: set[str]) -> Any:
    attested.append(frozenset(server_names))
    return rebuild(self, server_names)

  monkeypatch.setattr(McpClientManager, "get_server_tool_route_bindings", counted)

  names = sorted(manager._tool_to_server)
  assert len(names) == 45
  for _ in range(3):
    assert [manager.get_policy_tool_name(name) for name in names] == names

  # 135 asks over 45 tools: one attestation per server, not one per ask.
  assert sorted(attested, key=sorted) == [frozenset({"narrow-mcp"}), frozenset({"wide-mcp"})]


def test_a_real_tool_call_prepares_its_input_by_the_attested_policy_name() -> None:
  """`call_tool` translates a provider symbol by the tool's logical policy name; a prefixed
  tool's is the provider's name, which only the route attestation knows."""
  manager = McpClientManager(
    config_path=None,
    provider_symbol_resolver=lambda value: {"BRKB": "BRK-B"}.get(str(value)),
  )
  manager._input_preparation_routes = index_mcp_input_preparation_routes([
    McpInputPreparationRoute(
      logical_server_id="edgar-parser-mcp", logical_name="get_filings", mode="scalar", keys=("ticker",),
    ),
  ])
  session = _RecordingSession()
  manager._servers = {
    "edgar-parser-mcp": _ConnectedServerState(
      name="edgar-parser-mcp",
      session=session,
      exit_contexts=[object()],
      tool_definitions=[_definition("get_filings")],
      tool_names={"get_filings"},
      tool_prefix="safe_",
      config=None,
    ),
  }
  manager._apply_collision_filtering(policy_server_for_tool=lambda _name: None)
  assert manager.is_mcp_tool("safe_get_filings")

  for _ in range(2):
    result, error = asyncio.run(manager.call_tool("safe_get_filings", {"ticker": "BRKB"}))
    assert error is None, error
    assert result == {"ok": True}

  assert session.calls == [{"name": "get_filings", "tool_input": {"ticker": "BRK-B"}}] * 2
  assert mcp_client_module.McpClientManager.get_policy_tool_name(manager, "safe_get_filings") == "get_filings"
