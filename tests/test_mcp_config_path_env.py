# ruff: noqa: E402

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import McpClientManager, create_agent


def test_mcp_client_manager_uses_mcp_config_path_env(
  monkeypatch,
  tmp_path: Path,
) -> None:
  config_path = tmp_path / "env.json"
  monkeypatch.setenv("MCP_CONFIG_PATH", str(config_path))

  manager = McpClientManager()

  assert manager._config_path == config_path


def test_mcp_client_manager_unset_env_loads_no_file_backed_servers(
  monkeypatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("HOME", str(tmp_path))
  monkeypatch.delenv("MCP_CONFIG_PATH", raising=False)

  manager = McpClientManager()

  assert manager._config_path is None


def test_mcp_client_manager_explicit_config_path_wins_over_env(
  monkeypatch,
  tmp_path: Path,
) -> None:
  env_path = tmp_path / "env.json"
  explicit_path = tmp_path / "explicit.json"
  monkeypatch.setenv("MCP_CONFIG_PATH", str(env_path))

  manager = McpClientManager(config_path=explicit_path)

  assert manager._config_path == explicit_path


def test_mcp_client_manager_expands_tilde_from_env(
  monkeypatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("HOME", str(tmp_path))
  monkeypatch.setenv("MCP_CONFIG_PATH", "~/gateway.json")

  manager = McpClientManager()

  assert manager._config_path == tmp_path / "gateway.json"


def test_mcp_client_manager_blank_env_loads_no_file_backed_servers(
  monkeypatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("HOME", str(tmp_path))
  monkeypatch.setenv("MCP_CONFIG_PATH", " \t ")

  manager = McpClientManager()

  assert manager._config_path is None


def test_create_agent_uses_mcp_config_path_env(
  monkeypatch,
  tmp_path: Path,
) -> None:
  config_path = tmp_path / "easy-env.json"
  monkeypatch.setenv("MCP_CONFIG_PATH", str(config_path))

  app = create_agent("test")

  assert app.state.gateway_config.mcp_client._config_path == config_path


def test_create_agent_explicit_mcp_config_path_wins_over_env(
  monkeypatch,
  tmp_path: Path,
) -> None:
  env_path = tmp_path / "easy-env.json"
  explicit_path = tmp_path / "easy-explicit.json"
  monkeypatch.setenv("MCP_CONFIG_PATH", str(env_path))

  app = create_agent("test", mcp_config_path=explicit_path)

  assert app.state.gateway_config.mcp_client._config_path == explicit_path


def test_create_agent_expands_tilde_from_mcp_config_path_env(
  monkeypatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("HOME", str(tmp_path))
  monkeypatch.setenv("MCP_CONFIG_PATH", "~/easy.json")

  app = create_agent("test")

  assert app.state.gateway_config.mcp_client._config_path == tmp_path / "easy.json"


def test_create_agent_blank_mcp_config_path_env_is_unset_for_inline_servers(
  monkeypatch,
) -> None:
  monkeypatch.setenv("MCP_CONFIG_PATH", "  ")

  app = create_agent("test", mcp_servers={"inline": {"command": "inline-cmd"}})

  assert app.state.gateway_config.mcp_client._config_path is None


def test_configured_server_configs_read_aliases_routes_and_inline_servers(
  tmp_path: Path,
) -> None:
  # The Agent SDK transport starts the same servers the gateway does, so it
  # asks the gateway for each logical server's entry instead of re-reading
  # the file: an alias key, a logical route's transport key and an inline
  # server all answer under the logical name.
  config_path = tmp_path / "mcp.json"
  config_path.write_text(
    json.dumps({"mcpServers": {
      "edgar-financials": {"command": "edgar-cmd"},
      "fmp-mcp": {"command": "fmp-cmd", "args": ["--stdio"]},
      "fred-mcp": {"command": "fred-cmd"},
    }}),
    encoding="utf-8",
  )
  manager = McpClientManager(
    config_path=config_path,
    server_aliases={"edgar-financials": "edgar-parser-mcp"},
    logical_server_routes={"market-data-mcp": "fmp-mcp"},
    inline_servers={"finance-cli": {"type": "streamable-http", "url": "https://finance.example/mcp"}},
  )

  configs = manager.get_configured_server_configs(
    {"edgar-parser-mcp", "market-data-mcp", "finance-cli", "not-configured"}
  )

  assert configs == {
    "edgar-parser-mcp": {"command": "edgar-cmd"},
    "market-data-mcp": {"command": "fmp-cmd", "args": ["--stdio"]},
    "finance-cli": {"type": "streamable-http", "url": "https://finance.example/mcp"},
  }
