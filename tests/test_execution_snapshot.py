"""Tests for typed missing-grant tool definition omissions in execution_snapshot (w-6e23b5)."""

from __future__ import annotations

import pytest

from agent_gateway.execution_snapshot import (
  MissingGrantedToolDefinitionsError,
  provider_tool_definitions_for_grant,
)
from agent_workflow_contracts import ToolGrant, ToolGrantEntry


def test_missing_granted_tool_definitions_raises_typed_error() -> None:
  grant = ToolGrant(
    grant_id="grant-1",
    tools=(
      ToolGrantEntry(tool_id="get_quote", route_id="route-1", effect="read"),
      ToolGrantEntry(tool_id="web_fetch", route_id="route-1", effect="read"),
    ),
    digest="sha256:" + "0" * 64,
  )
  definitions = [{"name": "get_quote", "description": "quote", "input_schema": {"type": "object"}}]

  with pytest.raises(MissingGrantedToolDefinitionsError) as exc_info:
    provider_tool_definitions_for_grant(definitions, grant=grant)

  err = exc_info.value
  assert isinstance(err, ValueError)
  assert err.code == "missing_granted_tool_definitions"
  assert err.missing_tools == ("web_fetch",)
  assert "web_fetch" in str(err)
