from __future__ import annotations

from pathlib import Path

import pytest

from agent_gateway.mcp_client import (
  McpClientManager,
  McpConfigNotRegularFileError,
  mcp_config_snapshot,
  reset_mcp_config_snapshots,
)
from agent_gateway.mcp_client_runtime import McpConfigError


def test_missing_first_read_does_not_freeze_an_empty_configuration(tmp_path: Path) -> None:
  config_path = tmp_path / "mcp.json"
  manager = McpClientManager(config_path=config_path)
  assert manager.get_configured_server_configs({"first"}) == {}
  config_path.write_text('{"mcpServers":{"first":{"command":"server"}}}', encoding="utf-8")
  assert manager.get_configured_server_configs({"first"}) == {"first": {"command": "server"}}


def test_unreadable_first_read_is_not_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  config_path = tmp_path / "mcp.json"
  config_path.write_text('{"mcpServers":{"first":{"command":"server"}}}', encoding="utf-8")
  manager = McpClientManager(config_path=config_path)
  original_read = Path.read_bytes

  def denied_read(path: Path) -> bytes:
    if path == config_path:
      raise PermissionError("test read denied")
    return original_read(path)

  with monkeypatch.context() as denied:
    denied.setattr(Path, "read_bytes", denied_read)
    with pytest.raises(McpConfigError, match="unreadable or not valid JSON"):
      manager.get_configured_server_configs({"first"})
  assert manager.get_configured_server_configs({"first"}) == {"first": {"command": "server"}}


def test_non_regular_first_read_is_not_cached(tmp_path: Path) -> None:
  config_path = tmp_path / "mcp.json"
  config_path.mkdir()
  with pytest.raises(McpConfigNotRegularFileError):
    mcp_config_snapshot(config_path)
  config_path.rmdir()
  config_path.write_bytes(b"{}")
  assert mcp_config_snapshot(config_path) == b"{}"


def test_a_successful_snapshot_survives_removal_of_the_file(tmp_path: Path) -> None:
  config_path = tmp_path / "mcp.json"
  config_path.write_bytes(b'{"mcpServers":{}}')
  assert mcp_config_snapshot(config_path) == b'{"mcpServers":{}}'
  config_path.unlink()
  assert mcp_config_snapshot(config_path) == b'{"mcpServers":{}}'


def test_replacing_a_test_configuration_requires_the_explicit_reset(tmp_path: Path) -> None:
  config_path = tmp_path / "mcp.json"
  config_path.write_bytes(b'{"mcpServers":{}}')
  assert mcp_config_snapshot(config_path) == b'{"mcpServers":{}}'
  config_path.write_bytes(b"{}")
  assert mcp_config_snapshot(config_path) == b'{"mcpServers":{}}'
  reset_mcp_config_snapshots()
  assert mcp_config_snapshot(config_path) == b"{}"
