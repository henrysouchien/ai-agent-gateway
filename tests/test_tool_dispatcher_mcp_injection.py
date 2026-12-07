from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
from gateway_test_support.mcp_meta_transport import AnsweredMcpReporting
import asyncio
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import McpClientManager, ToolDispatcher
from agent_gateway.tool_policy_registry import PreparedToolCall
from agent_gateway.tool_dispatcher_helpers import ToolResult


def _run(coro):
  return asyncio.run(coro)


class _CaptureMcpClient(AnsweredMcpReporting, McpClientManager):
  def __init__(self) -> None:
    super().__init__(config_path=None)
    self.calls: list[tuple[str, dict[str, Any]]] = []
    self.servers = {
      "browser_snapshot": "browser",
      "filesystem_read": "filesystem",
    }

  def is_mcp_tool(self, name: str) -> bool:
    return name in self.servers

  def get_server_for_tool(self, name: str) -> str | None:
    return self.servers.get(name)

  async def call_tool(
    self,
    name: str,
    tool_input: dict[str, Any] | PreparedToolCall,
    meta: object | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: object | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: object | None = None,
  ) -> ToolResult:
    assert isinstance(tool_input, dict)
    self.calls.append((name, dict(tool_input)))
    return {"ok": True}, None


def test_dispatch_injects_session_id_only_for_configured_mcp_servers() -> None:
  mcp_client = _CaptureMcpClient()
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp_client,
    local_tool_handlers={},
    role="owner",
    session_id="sess_browser_123",
    mcp_session_inject_servers={"browser"},
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  browser_result, browser_error = _run(
    dispatcher.dispatch(
      "tool_1",
      "browser_snapshot",
      {"url": "https://example.com"},
      advertised_tool_names=frozenset({"browser_snapshot", "filesystem_read"}),
    )
  )
  fs_result, fs_error = _run(
    dispatcher.dispatch(
      "tool_2",
      "filesystem_read",
      {"path": "/tmp/example.txt"},
      advertised_tool_names=frozenset({"browser_snapshot", "filesystem_read"}),
    )
  )

  assert browser_error is None
  assert browser_result == {"ok": True}
  assert fs_error is None
  assert fs_result == {"ok": True}
  assert mcp_client.calls == [
    ("browser_snapshot", {"url": "https://example.com", "_session_id": "sess_browser_123"}),
    ("filesystem_read", {"path": "/tmp/example.txt"}),
  ]


def test_dispatch_runs_mcp_tool_outside_scoped_allowlist() -> None:
  mcp_client = _CaptureMcpClient()
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp_client,
    local_tool_handlers={},
    role="owner",
    allowed_mcp_tools_by_server={"browser": {"browser_snapshot"}},
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )

  allowed_result, allowed_error = _run(
    dispatcher.dispatch(
      "tool_1",
      "browser_snapshot",
      {"url": "https://example.com"},
      advertised_tool_names=frozenset({"browser_snapshot", "filesystem_read"}),
    )
  )
  outside_result, outside_error = _run(
    dispatcher.dispatch(
      "tool_2",
      "filesystem_read",
      {"path": "/tmp/example.txt"},
      advertised_tool_names=frozenset({"browser_snapshot", "filesystem_read"}),
    )
  )

  assert allowed_error is None
  assert allowed_result == {"ok": True}
  assert outside_error is None
  assert outside_result == {"ok": True}
  assert mcp_client.calls == [
    ("browser_snapshot", {"url": "https://example.com"}),
    ("filesystem_read", {"path": "/tmp/example.txt"}),
  ]
