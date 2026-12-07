from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from agent_gateway import autonomous_child_server_dotenv as server_dotenv
from agent_gateway.autonomous_runner_start import _positive_autonomous_child_env
from api.agent.autonomous import mcp_config


_ROOT = Path(__file__).resolve().parents[3]
_RISK_SERVERS = frozenset({
  "fmp-mcp",
  "research-mcp",
  "portfolio-trades-mcp",
  "portfolio-config-mcp",
  "portfolio-producers-mcp",
  "portfolio-writes-mcp",
  "portfolio-reads-mcp",
})


@pytest.mark.parametrize("template_name", [
  "mcp.local.template.json",
  "mcp.local-cron.template.json",
  "mcp.production-cron.template.json",
  "mcp.production-gateway-children.template.json",
])
def test_child_templates_do_not_project_legacy_gateway_url(template_name: str) -> None:
  template = json.loads((_ROOT / "deploy" / template_name).read_text(encoding="utf-8"))
  for config in template["mcpServers"].values():
    assert "GATEWAY_URL" not in config.get("env", {})
    assert "GATEWAY_URL" not in config.get("run_scoped_env", [])


@pytest.mark.parametrize("template_name", [
  "mcp.production-cron.template.json",
  "mcp.local-cron.template.json",
])
@pytest.mark.parametrize(("gateway_verify", "sibling_verify"), [
  (None, "true"),
  (None, "false"),
  ("true", "false"),
  ("false", "true"),
])
def test_cron_templates_render_declared_tls_setting_without_missing_env(
  template_name: str,
  gateway_verify: str | None,
  sibling_verify: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  capsys: pytest.CaptureFixture[str],
) -> None:
  template = json.loads((_ROOT / "deploy" / template_name).read_text(encoding="utf-8"))
  # Keep the deployed server/env declarations; rebase only their application
  # cwd so the parent reads fixture dotfiles, never host credentials.
  for name, config in template["mcpServers"].items():
    if any(
      str(arg).endswith("/scripts/local_gateway_python_child.py")
      for arg in config.get("args", [])
    ):
      assert "cwd" not in config, f"{name}: snapshot launcher owns the child cwd"
      continue
    if config.get("type") in {"streamable-http", "http"}:
      continue
    config["cwd"] = str(tmp_path / Path(config["cwd"]).name)
  template_path = tmp_path / "template.json"
  template_path.write_text(json.dumps(template), encoding="utf-8")
  risk_root = tmp_path / "risk_module"
  risk_root.mkdir()
  authority_values = {
    "GATEWAY_USER_KEYS": "sibling-user-key-table",
    "AGENT_API_USER_CLAIM_HMAC_KEY": "sibling-claim-signing-key",
    "GATEWAY_SUBJECT_ASSERTION_ED25519_PRIVATE_KEY": "sibling-assertion-signing-key",
    "ANTHROPIC_API_KEY": "sibling-provider-key",
    "FUTURE_GATEWAY_SECRET": "sibling-future-secret",
  }
  (risk_root / ".env").write_text(
    f"GATEWAY_SSL_VERIFY={sibling_verify}\n"
    + "".join(f"{name}={value}\n" for name, value in authority_values.items()),
    encoding="utf-8",
  )
  monkeypatch.setattr(server_dotenv, "_OWN_APPLICATION_ROOT", tmp_path / "ai-excel-addin")
  parent_env = {
    "MCP_CONFIG_TEMPLATE": str(template_path),
    "MCP_CONFIG_TMP_DIR": str(tmp_path / "mcp"),
    "JUPYTER_ROOT": str(tmp_path),
    "USER_DATA_DIR": str(tmp_path / "data"),
    "ENVIRONMENT": "production",
    "GATEWAY_BASE_URL": "https://gateway.example.test",
    "LOCAL_GATEWAY_PYTHON": sys.executable,
    "LOCAL_GATEWAY_RUNTIME_ROOT": str(tmp_path / "runtime"),
    "LOCAL_GATEWAY_RUNTIME_VERSION_ROOT": str(tmp_path / "runtime" / "version"),
  }
  if gateway_verify is not None:
    parent_env["GATEWAY_SSL_VERIFY"] = gateway_verify
  child_env = _positive_autonomous_child_env(
    parent_env,
    provider="anthropic",
    profile="analyst",
    deliver=False,
  )
  # The parent-selected identity normally supplies these at materialization;
  # no authority value below may be recovered from a sibling's dotenv.
  monkeypatch.setattr(os, "environ", child_env)
  child_env["AUTONOMOUS_USER_ID"] = "1"
  monkeypatch.setattr(mcp_config.user_identity, "resolve_storage_user_id", lambda *_: "1")
  monkeypatch.setattr(mcp_config, "_resolve_gateway_api_key", lambda *_, **__: "selected-mcp-key")
  monkeypatch.setattr(mcp_config, "_PRIVATE_TMP", tmp_path / "rendered")

  render = mcp_config._materialize_mcp_config("1", "alice@example.com", "analyst")
  servers = json.loads(render.path.read_text(encoding="utf-8"))["mcpServers"]
  expected_verify = gateway_verify if gateway_verify is not None else sibling_verify
  assert {
    name: config["env"]["GATEWAY_SSL_VERIFY"]
    for name, config in servers.items()
    if name in _RISK_SERVERS and config.get("type") not in {"streamable-http", "http"}
  } == {
    name: expected_verify
    for name, config in servers.items()
    if name in _RISK_SERVERS and config.get("type") not in {"streamable-http", "http"}
  }
  assert all("GATEWAY_SSL_VERIFY" not in names for names in render.unresolved_env.values())
  delivered = server_dotenv.decode_server_dotenv(
    child_env.get(server_dotenv.AUTONOMOUS_CHILD_SERVER_DOTENV_ENV)
  )
  for config in servers.values():
    if config.get("type") in {"streamable-http", "http"}:
      continue
    if "GATEWAY_API_KEY" in config["env"]:
      assert config["env"]["GATEWAY_API_KEY"] == "selected-mcp-key"
    assert not authority_values.keys() & config["env"].keys()
  for values in delivered.values():
    assert not authority_values.keys() & values.keys()
  captured = capsys.readouterr()
  assert all(
    "GATEWAY_SSL_VERIFY" not in line
    for line in captured.err.splitlines()
    if "missing env:" in line
  )
  for secret in authority_values.values():
    assert secret not in "\n".join(child_env.values())
    assert secret not in captured.out + captured.err


@pytest.mark.parametrize("gateway_origin", [
  "https://localhost:8534",
  "https://localhost:8000",
])
def test_local_topology_keeps_authenticated_child_on_its_selected_gateway(
  gateway_origin: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  template = json.loads((_ROOT / "deploy" / "mcp.local.template.json").read_text(encoding="utf-8"))
  assert all(
    "GATEWAY_URL" not in config.get("env", {})
    for config in template["mcpServers"].values()
  )
  risk_root = tmp_path / "risk_module"
  risk_root.mkdir()
  sibling_origin = "https://wrong-gateway.example.test"
  (risk_root / ".env").write_text(f"GATEWAY_URL={sibling_origin}\n", encoding="utf-8")
  parent_env = {
    "MCP_CONFIG_TEMPLATE": str(_ROOT / "deploy" / "mcp.local.template.json"),
    "MCP_CONFIG_TMP_DIR": str(tmp_path / "mcp"),
    "JUPYTER_ROOT": str(tmp_path),
    "EDGAR_UPDATER_ROOT": str(tmp_path / "edgar_updater"),
    "RISK_MODULE_DOTENV": str(risk_root / ".env"),
    "LOCAL_GATEWAY_RUNTIME_ROOT": str(tmp_path / "runtime"),
    "LOCAL_GATEWAY_RUNTIME_VERSION_ROOT": str(tmp_path / "runtime" / "version"),
    "USER_DATA_DIR": str(tmp_path / "data"),
    "GATEWAY_BASE_URL": gateway_origin,
    "GATEWAY_URL": sibling_origin,
  }
  monkeypatch.setattr(server_dotenv, "_OWN_APPLICATION_ROOT", tmp_path / "ai-excel-addin")
  child_env = _positive_autonomous_child_env(
    parent_env, provider="anthropic", profile="analyst", deliver=False,
  )
  assert child_env["GATEWAY_BASE_URL"] == gateway_origin
  assert "GATEWAY_URL" not in child_env
  monkeypatch.setattr(os, "environ", child_env)
  monkeypatch.setattr(mcp_config.user_identity, "resolve_storage_user_id", lambda *_: "1")
  monkeypatch.setattr(mcp_config, "_resolve_gateway_api_key", lambda *_, **__: "selected-mcp-key")
  monkeypatch.setattr(mcp_config, "_PRIVATE_TMP", tmp_path / "rendered")
  render = mcp_config._materialize_mcp_config("1", "alice@example.com", "analyst")
  servers = json.loads(render.path.read_text(encoding="utf-8"))["mcpServers"]
  assert all("GATEWAY_URL" not in config.get("env", {}) for config in servers.values())


@pytest.mark.parametrize("server_name", ["jobs-mcp", "idea-workbench-mcp"])
def test_detached_local_model_servers_materialize_replay_routing(
  server_name: str,
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.mcp_client import McpClientManager
  from agent_gateway.mcp_client_config import build_mcp_env

  risk_root = tmp_path / "risk_module"
  risk_root.mkdir()
  (risk_root / ".env").write_text("", encoding="utf-8")
  routing = {
    "OLLAMA_CLOUD_BASE_URL": "http://127.0.0.1:18234",
    "OLLAMA_BASE_URL": "http://127.0.0.1:18234",
    "HANK_RUN_ROUTE_FILE": str(tmp_path / "control" / "run-route.json"),
  }
  parent_env = {
    "PATH": "/usr/bin:/bin",
    "MCP_CONFIG_TEMPLATE": str(_ROOT / "deploy" / "mcp.local.template.json"),
    "MCP_CONFIG_TMP_DIR": str(tmp_path / "mcp"),
    "JUPYTER_ROOT": str(tmp_path),
    "EDGAR_UPDATER_ROOT": str(tmp_path / "edgar_updater"),
    "EDGAR_UPDATER_PYTHON": sys.executable,
    "RISK_MODULE_DOTENV": str(risk_root / ".env"),
    "LOCAL_GATEWAY_PYTHON": sys.executable,
    "LOCAL_GATEWAY_RUNTIME_ROOT": str(tmp_path / "runtime"),
    "LOCAL_GATEWAY_RUNTIME_VERSION_ROOT": str(tmp_path / "runtime" / "version"),
    "USER_DATA_DIR": str(tmp_path / "data"),
    "OLLAMA_CLOUD_API_KEY": "operator-cloud-key-must-not-be-forwarded",
    **routing,
  }
  monkeypatch.setattr(server_dotenv, "_OWN_APPLICATION_ROOT", tmp_path / "ai-excel-addin")
  child_env = _positive_autonomous_child_env(
    parent_env, provider="ollama_cloud", profile="analyst", deliver=False,
  )
  monkeypatch.setattr(os, "environ", child_env)
  monkeypatch.setattr(mcp_config, "_PRIVATE_TMP", tmp_path / "rendered")
  render = mcp_config._materialize_mcp_config("1", "alice@example.com", "analyst")
  config = json.loads(render.path.read_text(encoding="utf-8"))["mcpServers"][server_name]
  scoped, absent = McpClientManager(config_path=None)._scoped_server_env(
    server_name, config, deployment_environ=child_env,
  )
  server_env = build_mcp_env(
    config["env"], environ=scoped, base_environ=child_env, absent=absent,
  )
  assert {name: server_env[name] for name in routing} == routing
  assert "OLLAMA_CLOUD_API_KEY" not in server_env
  assert parent_env["OLLAMA_CLOUD_API_KEY"] not in server_env.values()


@pytest.mark.parametrize("first_reader", ["manager", "dotenv"])
def test_child_dotenv_choice_uses_the_managers_config_snapshot(
  tmp_path: Path, first_reader: str,
) -> None:
  from agent_gateway.mcp_client import McpClientManager

  original_root = tmp_path / "original-sibling"
  replacement_root = tmp_path / "replacement-sibling"
  for root in (original_root, replacement_root):
    root.mkdir()
    (root / ".env").write_text(f"CONFIG_CHOICE={root.name}\n", encoding="utf-8")
  config_path = tmp_path / "mcp.json"
  original = {"sibling": {"command": "/external/bin/python", "cwd": str(original_root)}}
  config_path.write_text(json.dumps({"mcpServers": original}), encoding="utf-8")
  environ = {"MCP_CONFIG_PATH": str(config_path), "MCP_CONFIG_TEMPLATE": str(config_path)}
  manager = McpClientManager(config_path=config_path)
  if first_reader == "manager":
    assert manager.get_configured_server_configs({"sibling"}) == original
  else:
    payload = server_dotenv.server_dotenv_payload(environ, gateway_environ={})
    assert payload is not None
    assert json.loads(payload) == {"sibling": {"CONFIG_CHOICE": "original-sibling"}}
  replacement = tmp_path / "replacement.json"
  replacement.write_text(json.dumps({"mcpServers": {
    "sibling": {"command": "/external/bin/python", "cwd": str(replacement_root)},
  }}), encoding="utf-8")
  replacement.replace(config_path)
  assert manager.get_configured_server_configs({"sibling"}) == original
  payload = server_dotenv.server_dotenv_payload(environ, gateway_environ={})
  assert payload is not None
  assert json.loads(payload) == {"sibling": {"CONFIG_CHOICE": "original-sibling"}}
