from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from .sub_agent_helpers import _ARTIFACT_EMIT_TOOLS


@runtime_checkable
class _ToolDefinitionsGetter(Protocol):
  def __call__(self) -> Iterable[dict[str, Any]]: ...


def child_tool_definitions_getter(
  *,
  runner: Any,
  mcp_client: Any,
  excluded_tools: set[str],
  extra_tool_definitions: list[dict[str, Any]] | None = None,
  local_tool_handlers: Mapping[str, Any] | None = None,
  parent_tool_definitions: tuple[dict[str, Any], ...] | None = None,
) -> Callable[[], list[dict[str, Any]]] | None:
  child_excluded_tools = {str(name) for name in excluded_tools}
  extra_definitions = [copy.deepcopy(definition) for definition in (extra_tool_definitions or [])]
  routable_local_tools = (
    {
      str(name)
      for name, handler in local_tool_handlers.items()
      if callable(handler)
    }
    if local_tool_handlers is not None
    else None
  )
  parent_get_tool_definitions = getattr(runner, "_get_tool_definitions", None)
  mcp_get_tool_definitions = getattr(mcp_client, "get_tool_definitions", None)
  mcp_is_mcp_tool = getattr(mcp_client, "is_mcp_tool", None)
  if (
    not isinstance(parent_get_tool_definitions, _ToolDefinitionsGetter)
    and parent_tool_definitions is None
    and not isinstance(mcp_get_tool_definitions, _ToolDefinitionsGetter)
    and not extra_definitions
  ):
    return None

  def _child_tool_definitions() -> list[dict[str, Any]]:
    if parent_tool_definitions is not None:
      definitions = [copy.deepcopy(definition) for definition in parent_tool_definitions]
    elif isinstance(parent_get_tool_definitions, _ToolDefinitionsGetter):
      definitions = list(parent_get_tool_definitions())
    elif isinstance(mcp_get_tool_definitions, _ToolDefinitionsGetter):
      definitions = list(mcp_get_tool_definitions())
    else:
      definitions = []
    extra_by_name: dict[str, dict[str, Any]] = {}
    for definition in extra_definitions:
      tool_name = str(definition.get("name") or "")
      if not tool_name:
        raise ValueError("Child tool definitions must declare a non-empty name")
      if tool_name in extra_by_name:
        raise ValueError(
          f"Duplicate child tool definition: {tool_name}"
        )
      extra_by_name[tool_name] = definition
    merged_definitions: list[dict[str, Any]] = []
    emitted_extras: set[str] = set()
    for definition in definitions:
      tool_name = (
        str(definition.get("name") or "")
        if isinstance(definition, dict)
        else ""
      )
      replacement = extra_by_name.get(tool_name)
      if replacement is not None:
        if tool_name not in emitted_extras:
          merged_definitions.append(copy.deepcopy(replacement))
          emitted_extras.add(tool_name)
        continue
      merged_definitions.append(definition)
    for tool_name, definition in extra_by_name.items():
      if tool_name in emitted_extras:
        continue
      merged_definitions.append(copy.deepcopy(definition))
    if routable_local_tools is not None:
      routable_definitions: list[dict[str, Any]] = []
      for definition in merged_definitions:
        tool_name = str(definition.get("name") or "")
        if tool_name in routable_local_tools:
          routable_definitions.append(definition)
          continue
        try:
          is_mcp_tool = bool(
            callable(mcp_is_mcp_tool) and mcp_is_mcp_tool(tool_name)
          )
        except Exception:
          is_mcp_tool = False
        if is_mcp_tool:
          routable_definitions.append(definition)
      merged_definitions = routable_definitions
    if not child_excluded_tools:
      return merged_definitions
    return [
      definition
      for definition in merged_definitions
      if str(definition.get("name") or "") not in child_excluded_tools
    ]

  return _child_tool_definitions


