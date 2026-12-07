from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from credentials import (
  SanitizingAnthropicProvider,
  get_anthropic_config,
  get_ollama_cloud_config,
)
from agent_gateway.runner_run_loop import _provider_startup_error_message
from hank_model_transport.providers.anthropic_oauth import (
  AnthropicSourceError,
  AnthropicStoreError,
  anthropic_generation_auth_config,
  enroll_anthropic_setup_token,
  remove_anthropic_oauth_record,
  resolve_anthropic_auth_store_path,
)
from hank_model_transport.providers import anthropic_quota as quota


_OWNER_USER_KEYS = json.dumps([
  {
    "user_id": "henry",
    "slug": "henry",
    "role": "owner",
    "risk_user_id": 1,
    "key_hash": "0" * 64,
  }
])
_TOKEN_A = "sk-ant-oat01-" + ("a" * 56)
_TOKEN_B = "sk-ant-oat01-" + ("b" * 56)


@pytest.fixture
def same_store_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
  """Reconstruct the p8360 store layout: cooled-down org seats + ollama_cloud store."""
  user_data_dir = tmp_path / "user-data"
  env = {
    "USER_DATA_DIR": str(user_data_dir),
    "GATEWAY_USER_KEYS": _OWNER_USER_KEYS,
  }
  for key, value in env.items():
    monkeypatch.setenv(key, value)
  monkeypatch.delenv("ANTHROPIC_AUTH_STORE_PATH", raising=False)
  monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
  monkeypatch.setattr(quota, "probe_usage_batch", lambda *args, **kwargs: {})
  monkeypatch.delenv("ANTHROPIC_AUTH_TOKENS", raising=False)
  monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

  org_store = resolve_anthropic_auth_store_path(environ=env, user_scope="")
  seat_a = enroll_anthropic_setup_token(_TOKEN_A, store_path=org_store)
  seat_b = enroll_anthropic_setup_token(_TOKEN_B, store_path=org_store)

  # Append one malformed entry lacking identity/access_token in anthropic/oauth.json
  # as well as the ollama_cloud/credentials.json entry from p8360.
  raw_org = json.loads(org_store.read_text(encoding="utf-8"))
  raw_org["accounts"].append({"identity": "", "access_token": ""})
  org_store.write_text(json.dumps(raw_org), encoding="utf-8")

  now = 1_793_668_657.0
  quota.record_cooldown(
    org_store,
    quota.locator_for_record(org_store, seat_a.identity),
    quota.Cooldown("shared", now + 3600.0, "quota"),
  )
  quota.record_cooldown(
    org_store,
    quota.locator_for_record(org_store, seat_b.identity),
    quota.Cooldown("shared", now + 1800.0, "quota"),
  )

  ollama_store = user_data_dir / "ollama_cloud" / "credentials.json"
  ollama_store.parent.mkdir(parents=True, exist_ok=True)
  ollama_store.write_text(
    json.dumps({
      "version": 1,
      "identity": "ollama-default",
      "api_key": "ollama-cloud-test-key",
      "source": "cli",
      "updated_at": now,
      "accounts": [
        {
          "identity": "ollama-default",
          "api_key": "ollama-cloud-test-key",
          "source": "cli",
          "updated_at": now,
        }
      ],
    }),
    encoding="utf-8",
  )
  return env


@pytest.mark.asyncio
async def test_same_store_turn_start_and_approval_resume_resolve_anthropic_client(
  same_store_env: dict[str, str],
  caplog: pytest.LogCaptureFixture,
) -> None:
  provider = SanitizingAnthropicProvider()

  # Session init under default_preset=dev materializes ollama_cloud on session.auth_config,
  # carrying auth_store_path=.../ollama_cloud/credentials.json and base_url=https://ollama.com/v1.
  session_auth_config = get_ollama_cloud_config(user_scope=1, environ=same_store_env)
  assert session_auth_config["provider"] == "ollama_cloud"
  assert session_auth_config["auth_store_path"].endswith("ollama_cloud/credentials.json")
  assert session_auth_config["base_url"] == "https://ollama.com/v1"

  # Turn 1 start resolves Anthropic from the org store and builds the client.
  with caplog.at_level(logging.INFO, logger="agent_gateway.providers.anthropic_oauth"):
    turn_start_config = get_anthropic_config(user_scope=1, environ=same_store_env)
    refreshed = await provider.prepare_credential(
      turn_start_config,
      model="claude-fable-5-1",
      session_id="sess_e59d9fb3c63a4a359047f8103f3e8bcb",
    )
    if refreshed:
      turn_start_config.update(refreshed)
    turn_client = provider.create_client(turn_start_config)

  assert turn_client is not None
  assert "Anthropic credential selected:" in caplog.text
  frozen_generation_ref = turn_start_config["credential_source"]["generation_ref"]
  await provider.close_client(turn_client)

  # Approval resume materializes the parked frozen generation with base_config=session.auth_config
  # and must build the Anthropic client against the same Anthropic store (never ollama_cloud's).
  caplog.clear()
  with caplog.at_level(logging.INFO, logger="agent_gateway.providers.anthropic_oauth"):
    resume_config = anthropic_generation_auth_config(
      frozen_generation_ref,
      user_scope=1,
      base_config=session_auth_config,
    )
    resume_client = provider.create_client(resume_config)

  assert resume_client is not None
  assert "Anthropic credential selected:" in caplog.text
  assert "auth_store_path" not in resume_config
  assert "base_url" not in resume_config
  assert str(resume_client.base_url).rstrip("/") == "https://api.anthropic.com"
  await provider.close_client(resume_client)


def test_sanitizing_anthropic_provider_preserves_typed_credential_startup_terminals(
  same_store_env: dict[str, str],
  tmp_path: Path,
) -> None:
  provider = SanitizingAnthropicProvider()
  turn_config = get_anthropic_config(user_scope=1, environ=same_store_env)
  generation_ref = turn_config["credential_source"]["generation_ref"]
  # Retire the bound generation after config materialization so create_client ->
  # ensure_fresh_anthropic_credential raises AnthropicSourceError("removed").
  org_store = resolve_anthropic_auth_store_path(environ=same_store_env, user_scope="")
  for entry in json.loads(org_store.read_text(encoding="utf-8")).get("accounts", []):
    identity = str(entry.get("identity") or "").strip()
    if identity:
      remove_anthropic_oauth_record(org_store, identity)
  stale_config = {
    **turn_config,
    "auth_mode": "oauth",
    "auth_token": _TOKEN_B,
    "credential_source": {"generation_ref": generation_ref},
  }
  with pytest.raises(AnthropicSourceError) as source_exc:
    provider.create_client(stale_config)
  msg = _provider_startup_error_message(provider, source_exc.value)
  assert msg.startswith("credential_unavailable:")
  assert "next:" in msg
  assert "Provider startup failed: could not create client" not in msg

  # Replace the store file with a directory so create_client raises AnthropicStoreError.
  unreadable_store = tmp_path / "unreadable-store-dir"
  unreadable_store.mkdir()
  unreadable_config = {
    **stale_config,
    "auth_store_path": str(unreadable_store),
  }
  with pytest.raises(AnthropicStoreError) as store_exc:
    provider.create_client(unreadable_config)
  store_msg = _provider_startup_error_message(provider, store_exc.value)
  assert store_msg.startswith("store_unreadable:")
  assert "next:" in store_msg
  assert "Provider startup failed: could not create client" not in store_msg
