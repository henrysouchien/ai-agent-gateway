from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))



from hank_model_transport.providers import AgentSDKConfig
from agent_gateway import AgentSDKRunner, EventLog  # noqa: E402
import agent_gateway.sdk_runner as sdk_runner  # noqa: E402
import agent_gateway.sdk_runner_approval as sdk_runner_approval  # noqa: E402
from hank_model_transport import policy_imports  # noqa: E402
from agent_gateway import sdk_runner_helpers  # noqa: E402
from agent_gateway.sdk_runner_stream import ToolCallInfo  # noqa: E402
from agent_gateway.tool_dispatch_classification import ToolResultSettlement  # noqa: E402
from gateway_test_support.sdk_capability_execution_test_support import stub_sdk_capability_execution  # noqa: E402


def _identity_registered_redaction(_tool_name, tool_input):
  return dict(tool_input)


def _unexpected_registered_preparation(tool_name, *_args):
  raise AssertionError(
    f"helper test did not expect registered preparation for {tool_name!r}"
  )


def _make_runner(
  *,
  registered_mcp_descriptor_for_sdk_tool: Callable[[str], Any] | None = None,
  prepare_registered_mcp_tool_call_for_sdk_tool: Callable[..., Any] | None = None,
  redact_registered_mcp_tool_input_for_sdk_tool: Callable[..., Any] | None = None,
  settle_registered_mcp_tool_result_for_sdk_tool: Callable[..., Any] | None = None,
) -> AgentSDKRunner:
  if (
    registered_mcp_descriptor_for_sdk_tool is not None
    and prepare_registered_mcp_tool_call_for_sdk_tool is None
  ):
    prepare_registered_mcp_tool_call_for_sdk_tool = (
      _unexpected_registered_preparation
    )
  if (
    registered_mcp_descriptor_for_sdk_tool is not None
    and redact_registered_mcp_tool_input_for_sdk_tool is None
  ):
    redact_registered_mcp_tool_input_for_sdk_tool = _identity_registered_redaction
  return AgentSDKRunner(
    event_log=EventLog(),
    session_id="sess-sdk-helpers",
    sdk_config=AgentSDKConfig(
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    ),
    capability_execution=stub_sdk_capability_execution(),
    system_prompt="test",
    registered_mcp_descriptor_for_sdk_tool=(
      registered_mcp_descriptor_for_sdk_tool
    ),
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      prepare_registered_mcp_tool_call_for_sdk_tool
    ),
    redact_registered_mcp_tool_input_for_sdk_tool=(
      redact_registered_mcp_tool_input_for_sdk_tool
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=(
      settle_registered_mcp_tool_result_for_sdk_tool
    ),
  )




def test_catalogless_approval_redacts_secrets_and_hashes_original_input() -> None:
  redacted, args_hash = sdk_runner_approval.redact_for_approval_request(
    "data_historical_prices",
    {"symbol": "AAPL", "credential": "sk-ant-api03-CODEX-WAVE0-CANARY-DO-NOT-USE-8f21d7"},
  )

  assert redacted.get("symbol") == "AAPL"
  assert redacted["credential"] == "<redacted-secret>"
  assert args_hash.startswith("hmac-sha256-v1:")


def test_registered_sdk_approval_uses_exact_manager_redaction(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  calls: list[tuple[str, dict[str, object]]] = []

  def _redact(tool_name: str, tool_input: dict[str, object]):
    calls.append((tool_name, dict(tool_input)))
    return {"oauth_token": "<redacted>"}

  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=lambda _tool_name: object(),
    redact_registered_mcp_tool_input_for_sdk_tool=_redact,
    settle_registered_mcp_tool_result_for_sdk_tool=lambda *_args: object(),
  )
  monkeypatch.setattr(
    sdk_runner_approval,
    "redact_for_approval_request",
    lambda *_args: pytest.fail("registered SDK route used bare-name redaction"),
  )
  tool_name = "mcp__portfolio-config-mcp__complete_brokerage_connection"

  redacted, args_hash = runner._redact_for_approval_request(
    tool_name,
    {"oauth_token": "raw-token"},
  )

  assert calls == [(tool_name, {"oauth_token": "raw-token"})]
  assert redacted == {"oauth_token": "<redacted>"}
  assert args_hash.startswith("hmac-sha256-v1:")


def test_sdk_runner_catalogless_approval_identity_uses_legacy_class_owner(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  runner = _make_runner()
  captured: dict[str, object] = {}

  def fake_resolve_tool_class(tool_name: str, **kwargs):
    captured["tool_name"] = tool_name
    captured.update(kwargs)
    return "patched-class"

  identity = sdk_runner_approval.resolve_catalogless_approval_identity(
    "runtime-tool",
    resolve_server_policy_tool_class_fn=fake_resolve_tool_class,
  )

  assert identity == ("runtime-tool", "patched-class")
  assert captured["tool_name"] == "runtime-tool"
  assert captured["policy_tool_name"] == "runtime-tool"
  assert captured["runtime_server"] is None
  assert runner._resolve_sdk_approval_identity("runtime-tool")[0] == "runtime-tool"


def test_sdk_runner_registered_mode_keeps_builtin_approval_catalogless() -> None:
  descriptor_calls: list[str] = []

  def descriptor_for(tool_name: str) -> Any:
    descriptor_calls.append(tool_name)
    raise AssertionError("builtins do not resolve through the MCP manager")

  runner = _make_runner(
    registered_mcp_descriptor_for_sdk_tool=descriptor_for,
    settle_registered_mcp_tool_result_for_sdk_tool=lambda *_args: object(),
  )

  policy_tool, _tool_class = runner._resolve_sdk_approval_identity("file_write")

  assert policy_tool == "file_write"
  assert descriptor_calls == []


def test_sdk_runner_registered_mode_keeps_sdk_local_mcp_catalogless() -> None:
  local_tool_id = "mcp__gateway-tools__load_tools"

  class LocalMcpConfig(dict[str, Any]):
    catalogless_mcp_tool_ids = {local_tool_id}

  descriptor_calls: list[str] = []

  def descriptor_for(tool_name: str) -> Any:
    descriptor_calls.append(tool_name)
    raise AssertionError("SDK-local MCP tools do not resolve through the manager")

  runner = AgentSDKRunner(
    event_log=EventLog(),
    session_id="sess-sdk-local",
    sdk_config=AgentSDKConfig(
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    ),
    capability_execution=stub_sdk_capability_execution(),
    system_prompt="test",
    mcp_server_configs=LocalMcpConfig({
      "gateway-tools": {"type": "sdk"},
    }),
    registered_mcp_descriptor_for_sdk_tool=descriptor_for,
    prepare_registered_mcp_tool_call_for_sdk_tool=(
      _unexpected_registered_preparation
    ),
    redact_registered_mcp_tool_input_for_sdk_tool=(
      lambda _tool_name, tool_input: dict(tool_input)
    ),
    settle_registered_mcp_tool_result_for_sdk_tool=lambda *_args: ToolResultSettlement("ok"),
  )

  policy_tool, _tool_class = runner._resolve_sdk_approval_identity(
    local_tool_id
  )

  assert policy_tool == "load_tools"
  assert descriptor_calls == []


def test_sdk_runner_context_sidecar_preserves_semantic_error() -> None:
  runner = _make_runner()

  entry = runner._make_result_entry("tool-1", {"success": False}, None)

  assert entry["is_error"] is True




def test_sdk_context_surface_failure_log_is_value_free(caplog) -> None:
  secret = "CUSTOM-ACTIVE-CREDENTIAL-sdk-context-8f21d7"

  def fail_context_surfaces():
    raise RuntimeError(secret)

  runner = AgentSDKRunner(
    event_log=EventLog(),
    session_id="sess-sdk-context-failure",
    sdk_config=AgentSDKConfig(
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
    ),
    capability_execution=stub_sdk_capability_execution(api_key=secret),
    system_prompt="test",
    context_surfaces=fail_context_surfaces,
  )

  with caplog.at_level("WARNING", logger="agent_gateway.sdk_runner"):
    assert runner._context_surface_records() == []

  assert secret not in caplog.text
  assert "exception_type=RuntimeError" in caplog.text




def test_sdk_runner_helpers_preserve_core_payload_behavior() -> None:
  assert sdk_runner_helpers.server_for_tool("mcp__portfolio-reads-mcp__preview_trade") == "portfolio-reads-mcp"
  assert sdk_runner_helpers.catalogless_tool_name("mcp__portfolio-reads-mcp__preview_trade") == "preview_trade"
  assert sdk_runner_helpers.catalogless_tool_name("file_write") == "file_write"
  assert sdk_runner_helpers.catalogless_policy_owner_mismatch("file_write") is None
  assert sdk_runner_helpers.should_escrow_raw_tool_input("mcp__portfolio-reads-mcp__apply_patch_ops") is True
  assert sdk_runner_helpers.should_escrow_raw_tool_input("mcp__portfolio-reads-mcp__preview_trade") is False
  assert sdk_runner_helpers.join_system_prompt([("a", True), ("", False), ("b", False)]) == "a\n\nb"
  assert sdk_runner_helpers.extract_text([{"type": "text", "text": "hello"}, "world"]) == "hello\nworld"
  assert sdk_runner_helpers.summarize_error_payload({"error": {"message": "bad"}}) == "bad"


def test_sdk_runner_helpers_detect_catalogless_policy_owner_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(
    policy_imports,
    "_server_policy",
    SimpleNamespace(
      get_forbidden_tools_for_session=lambda _session, *, profile_name=None, role=None: frozenset(),
      get_server_for_policy_tool=lambda name: (
        "portfolio-trades-mcp" if name == "execute_trade" else None
      ),
    ),
  )

  assert sdk_runner_helpers.catalogless_policy_owner_mismatch(
    "mcp__portfolio-reads-mcp__execute_trade"
  ) == ("portfolio-reads-mcp", "execute_trade", "portfolio-trades-mcp")
  assert sdk_runner_helpers.catalogless_policy_owner_mismatch("mcp__portfolio-trades-mcp__execute_trade") is None




def test_sdk_runner_helpers_catalogless_owner_is_unset_without_bound_policy() -> None:
  policy_imports.configure_server_policy(None)

  assert sdk_runner_helpers.catalogless_policy_owner_mismatch("mcp__portfolio-reads-mcp__execute_trade") is None






def test_absent_audit_hmac_secret_defaults_loudly(
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
) -> None:
  from agent_gateway.tool_redaction import get_audit_hmac_secret

  monkeypatch.delenv("GATEWAY_AUDIT_HMAC_SECRET", raising=False)
  with caplog.at_level("WARNING", logger="agent_gateway.tool_redaction"):
    assert get_audit_hmac_secret() == b"dev-secret"
  assert any(
    "GATEWAY_AUDIT_HMAC_SECRET" in record.message for record in caplog.records
  )


def test_configured_audit_hmac_secret_is_silent(
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
) -> None:
  from agent_gateway.tool_redaction import get_audit_hmac_secret

  monkeypatch.setenv("GATEWAY_AUDIT_HMAC_SECRET", "configured-secret")
  with caplog.at_level("WARNING", logger="agent_gateway.tool_redaction"):
    assert get_audit_hmac_secret() == b"configured-secret"
  assert not caplog.records


@pytest.mark.parametrize(
  "env_updates",
  [
    {"ENVIRONMENT": "production"},
    {"ENVIRONMENT": "prod"},
    {"ENVIRONMENT": "staging"},
    {"HANK_ENVIRONMENT_SEALED": "1"},
  ],
)
@pytest.mark.parametrize("secret_value", [None, "", "dev-secret"])
def test_strict_environments_refuse_missing_or_dev_audit_hmac_secret(
  monkeypatch: pytest.MonkeyPatch,
  env_updates: dict[str, str],
  secret_value: str | None,
) -> None:
  from agent_gateway.tool_redaction import AuditHmacSecretError, get_audit_hmac_secret

  monkeypatch.delenv("ENVIRONMENT", raising=False)
  monkeypatch.delenv("HANK_ENVIRONMENT_SEALED", raising=False)
  monkeypatch.delenv("GATEWAY_AUDIT_HMAC_SECRET", raising=False)
  for key, value in env_updates.items():
    monkeypatch.setenv(key, value)
  if secret_value is not None:
    monkeypatch.setenv("GATEWAY_AUDIT_HMAC_SECRET", secret_value)

  with pytest.raises(AuditHmacSecretError):
    get_audit_hmac_secret()


def test_derive_placement_audit_hmac_secret_is_per_placement_and_deterministic() -> None:
  from agent_gateway.tool_redaction import (
    AuditHmacSecretError,
    DEV_AUDIT_HMAC_SECRET,
    derive_placement_audit_hmac_secret,
    placement_audit_hmac_key_id,
  )

  k1 = derive_placement_audit_hmac_secret("placement-secret-a", storage_id="1")
  k1_again = derive_placement_audit_hmac_secret("placement-secret-a", storage_id="1")
  k2 = derive_placement_audit_hmac_secret("placement-secret-a", storage_id="2")
  k3 = derive_placement_audit_hmac_secret("placement-secret-b", storage_id="1")

  assert k1 == k1_again
  assert len(k1) == 64
  assert k1 != DEV_AUDIT_HMAC_SECRET
  assert k1 != k2
  assert k1 != k3
  assert placement_audit_hmac_key_id("1", 4) == "placement-1-g4"

  with pytest.raises(AuditHmacSecretError):
    derive_placement_audit_hmac_secret("", storage_id="1")
  with pytest.raises(AuditHmacSecretError):
    derive_placement_audit_hmac_secret("secret", storage_id="")


def test_api_shared_tool_redaction_delegates_to_single_audit_hmac_owner() -> None:
  import agent_gateway.tool_redaction as gw_redaction
  import api.agent.shared.tool_redaction as api_redaction

  assert api_redaction.get_audit_hmac_secret is gw_redaction.get_audit_hmac_secret
  assert api_redaction.get_audit_hmac_key_id is gw_redaction.get_audit_hmac_key_id
  assert api_redaction.hmac_value is gw_redaction.hmac_value
