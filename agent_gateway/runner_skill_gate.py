from __future__ import annotations

from typing import Any, Dict, List, Set


def default_tool_definitions(get_tool_definitions: Any, mcp_client: Any) -> List[Dict[str, Any]]:
  if get_tool_definitions is not None:
    return list(get_tool_definitions())
  if mcp_client is not None:
    return mcp_client.get_tool_definitions()
  return []


def filter_excluded_tool_definitions(tools: List[Dict[str, Any]], excluded_tools: Set[str]) -> List[Dict[str, Any]]:
  if not excluded_tools:
    return list(tools)
  return [tool for tool in tools if tool["name"] not in excluded_tools]


