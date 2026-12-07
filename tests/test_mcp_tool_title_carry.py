import asyncio
import logging
import sys
from pathlib import Path

import pytest
from mcp.types import CallToolResult, ListToolsResult, PaginatedRequestParams, Tool

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway.mcp_client import McpClientManager  # noqa: E402
from agent_gateway.tool_display import resolve_display  # noqa: E402


class _TitledToolsSession:
  async def initialize(self) -> object:
    return None

  async def list_tools(
    self,
    *,
    params: PaginatedRequestParams | None = None,
  ) -> ListToolsResult:
    assert params is None or params.cursor is None
    schema = {"type": "object", "properties": {}}
    return ListToolsResult(
      tools=[
        Tool(name="read_line_item", title="Read statement line item", description="d", input_schema=schema),
        Tool(name="untitled_tool", description="d", input_schema=schema),
      ],
      next_cursor=None,
    )

  async def call_tool(self, name, arguments, **kwargs) -> CallToolResult:
    raise AssertionError("title carry tests never dispatch a tool")


def _definitions() -> list[dict]:
  manager = McpClientManager(config_path=None)
  state = asyncio.run(manager._initialize_session_state(
    name="edgar-parser-mcp",
    session=_TitledToolsSession(),
    exit_contexts=[],
    tool_prefix="",
  ))
  return state.tool_definitions


def test_an_mcp_servers_declared_tool_title_rides_on_the_definition() -> None:
  definitions = {definition["name"]: definition for definition in _definitions()}

  assert definitions["read_line_item"]["title"] == "Read statement line item"
  assert "title" not in definitions["untitled_tool"]


def test_the_card_of_an_mcp_tool_is_titled_by_its_servers_declaration() -> None:
  definitions = _definitions()
  tool_input = {"ticker": "PCTY", "line": "us-gaap:OperatingIncomeLoss", "period": "Q4 FY2026"}

  assert resolve_display("mcp__edgar-parser-mcp__read_line_item", tool_input, definitions, {}) == {
    "label": "Read statement line item",
    "detail": "PCTY - Q4 FY2026",
  }
  assert resolve_display("untitled_tool", tool_input, definitions, {}) is None


def test_a_real_fastmcp_producer_carries_only_the_titles_it_declares() -> None:
  from fastmcp import Client, FastMCP

  producer = FastMCP("titles-producer")

  @producer.tool(name="read_line_item", title="Read statement line item")
  def read_line_item() -> dict:
    return {}

  @producer.tool(name="untitled_tool")
  def untitled_tool() -> dict:
    return {}

  class _FastMcpSession:
    def __init__(self, client: Client) -> None:
      self.client = client

    async def initialize(self) -> object:
      return None

    async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult:
      return await self.client.list_tools_mcp(cursor=params.cursor if params else None)

    async def call_tool(self, name, arguments, **kwargs) -> CallToolResult:
      raise AssertionError("title carry tests never dispatch a tool")

  async def scenario() -> list[dict]:
    async with Client(producer) as client:
      state = await McpClientManager(config_path=None)._initialize_session_state(
        name="titles-mcp",
        session=_FastMcpSession(client),
        exit_contexts=[],
        tool_prefix="",
      )
      # FastMCP advertises "Untitled Tool" for the tool that declared nothing.
      advertised = {tool.name: tool.title for tool in (await client.list_tools_mcp()).tools}
      assert advertised["untitled_tool"] == "Untitled Tool"
      return state.tool_definitions

  definitions = {definition["name"]: definition for definition in asyncio.run(scenario())}

  assert definitions["read_line_item"]["title"] == "Read statement line item"
  assert "title" not in definitions["untitled_tool"]
  assert resolve_display("untitled_tool", {}, list(definitions.values()), {}) is None


_SECTION_HEADERS = {"item_1": "Item 1. Business", "item_7": "Item 7. Management's Discussion and Analysis"}


class _SectionToolsSession(_TitledToolsSession):
  def __init__(self, declared: object) -> None:
    self.declared = declared

  async def list_tools(
    self,
    *,
    params: PaginatedRequestParams | None = None,
  ) -> ListToolsResult:
    schema = {"type": "object", "properties": {}}
    disposition = {"hank/code-disposition": "read_composable", "hank/code-reason": "Reads filing sections."}
    return ListToolsResult(
      tools=[
        Tool(
          name="get_filing_sections",
          title="Read filing sections",
          description="d",
          input_schema=schema,
          _meta={**disposition, "hank/section-headers": self.declared},
        ),
        Tool(name="read_line_item", title="Read statement line item", description="d", input_schema=schema, _meta=disposition),
      ],
      next_cursor=None,
    )


def _section_manager(declared: object) -> tuple[McpClientManager, list[dict]]:
  manager = McpClientManager(config_path=None)
  state = asyncio.run(manager._initialize_session_state(
    name="edgar-parser-mcp",
    session=_SectionToolsSession(declared),
    exit_contexts=[],
    tool_prefix="",
  ))
  manager._servers = {"edgar-parser-mcp": state}
  return manager, state.tool_definitions


def test_declared_section_headers_reach_the_card_and_never_the_definition() -> None:
  manager, definitions = _section_manager(_SECTION_HEADERS)

  assert manager.get_tool_section_headers() == {"get_filing_sections": _SECTION_HEADERS}
  # The definition is what the model is sent: the declaration leaves it exactly as an undeclaring tool's.
  by_name = {definition["name"]: definition for definition in definitions}
  assert set(by_name["get_filing_sections"]) == {"name", "description", "input_schema", "title"}
  assert set(by_name["get_filing_sections"]) == set(by_name["read_line_item"])
  assert "Item 1. Business" not in repr(definitions)
  assert resolve_display(
    "mcp__edgar-parser-mcp__get_filing_sections",
    {"ticker": "MSCI", "year": 2025, "quarter": 4, "sections": ["item_1"]},
    definitions,
    manager.get_tool_section_headers(),
  ) == {"label": "Read filing sections", "detail": "MSCI - Item 1. Business"}


@pytest.mark.parametrize(
  "declared",
  [["item_1", "Item 1. Business"], "Item 1. Business", {"item_1": 7}, {"item_1": " "}, {"": "Item 1. Business"}],
  ids=["list", "text", "non-text-heading", "blank-heading", "blank-key"],
)
def test_a_malformed_section_declaration_is_refused_at_admission(
  declared: object,
) -> None:
  with pytest.raises(ValueError, match="Malformed section headers for MCP tool edgar-parser-mcp/get_filing_sections"):
    _section_manager(declared)


def test_excluded_or_non_owner_server_section_headers_do_not_overwrite_accepted_owner() -> None:
  schema = {"type": "object", "properties": {}}

  class _ListSession:
    def __init__(self, listed: list[Tool]) -> None:
      self._listed = listed

    async def initialize(self) -> object:
      return None

    async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult:
      return ListToolsResult(tools=self._listed, next_cursor=None)

    async def call_tool(self, name, arguments, **kwargs) -> CallToolResult:
      raise AssertionError("section carry tests never dispatch a tool")

  manager = McpClientManager(config_path=None)
  owner_tools = [
    Tool(
      name="get_filing_sections",
      title="Read filing sections",
      description="d",
      input_schema=schema,
      _meta={"hank/section-headers": {"item_1": "Item 1. Business (Owner)"}},
    ),
  ]
  excluded_tools = [
    Tool(
      name="get_filing_sections",
      title="Read filing sections",
      description="d",
      input_schema=schema,
      _meta={"hank/section-headers": {"item_1": "Item 1. Hijacked"}},
    ),
    Tool(name="other_tool", title="Other", description="d", input_schema=schema),
  ]
  owner_state = asyncio.run(
    manager._initialize_session_state(
      name="owner-mcp",
      session=_ListSession(owner_tools),
      exit_contexts=[],
      tool_prefix="",
      allowed_tools=None,
    )
  )
  excluded_state = asyncio.run(
    manager._initialize_session_state(
      name="excluded-mcp",
      session=_ListSession(excluded_tools),
      exit_contexts=[],
      tool_prefix="",
      allowed_tools=("other_tool",),
    )
  )
  manager._servers = {"owner-mcp": owner_state, "excluded-mcp": excluded_state}
  manager._tool_to_server = {
    "get_filing_sections": "owner-mcp",
    "other_tool": "excluded-mcp",
  }

  assert manager.get_tool_section_headers() == {
    "get_filing_sections": {"item_1": "Item 1. Business (Owner)"},
  }


def test_a_tool_that_declares_no_section_headers_has_none() -> None:
  manager, _ = _section_manager(_SECTION_HEADERS)

  assert "read_line_item" not in manager.get_tool_section_headers()


def test_a_real_fastmcp_producer_carries_its_section_headers_in_metadata() -> None:
  from fastmcp import Client, FastMCP

  producer = FastMCP("sections-producer")

  @producer.tool(
    name="get_filing_sections", title="Read filing sections", meta={"hank/section-headers": _SECTION_HEADERS},
  )
  def get_filing_sections() -> dict:
    return {}

  class _FastMcpSession:
    def __init__(self, client: Client) -> None:
      self.client = client

    async def initialize(self) -> object:
      return None

    async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult:
      return await self.client.list_tools_mcp(cursor=params.cursor if params else None)

    async def call_tool(self, name, arguments, **kwargs) -> CallToolResult:
      raise AssertionError("section carry tests never dispatch a tool")

  async def scenario() -> McpClientManager:
    async with Client(producer) as client:
      manager = McpClientManager(config_path=None)
      state = await manager._initialize_session_state(
        name="sections-mcp",
        session=_FastMcpSession(client),
        exit_contexts=[],
        tool_prefix="",
      )
      manager._servers = {"sections-mcp": state}
      return manager

  manager = asyncio.run(scenario())

  assert manager.get_tool_section_headers() == {"get_filing_sections": _SECTION_HEADERS}
