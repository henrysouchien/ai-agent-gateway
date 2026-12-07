from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
import asyncio
import io
import json
import sys
import time
from datetime import datetime, timezone
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import httpx2
import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import (
  AgentRunner,
  EventLog,
  McpClientManager,
  ToolDispatcher,
)
from hank_model_transport.providers import (
  ModelInfo,
  ModelProvider,
)
import agent_gateway.runner as gateway_runner  # noqa: E402
import agent_gateway.runner_stream_turn as runner_stream_turn  # noqa: E402
from hank_model_transport.auth import ProviderCredentialFailure  # noqa: E402
from agent_gateway.autonomous_credential_handoff import (  # noqa: E402
  encode_autonomous_credential_handoff,
  read_autonomous_credential_handoff,
)
from agent_gateway.autonomous_runner_start import (  # noqa: E402
  _positive_autonomous_child_env,
)
from model_authority.binding import CredentialHandle
from model_authority.selection import CapabilityDefault
from hank_model_transport.capability_execution import MaterializedCredential  # noqa: E402
from hank_model_transport.providers import StreamEvent  # noqa: E402
from hank_model_transport.providers.anthropic import AnthropicProvider  # noqa: E402
from hank_model_transport.providers.anthropic_oauth import (  # noqa: E402
  ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES,
  ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD,
  ANTHROPIC_USER_SCOPE_FIELD,
  AnthropicOAuthRecord,
  anthropic_credential_blocked_until,
  resolve_anthropic_auth_store_path,
  resolve_anthropic_credentials,
  rotate_anthropic_credential_source,
  select_anthropic_credential_source,
  upsert_anthropic_oauth_record,
)
from hank_model_transport.runtime_helpers import merge_refreshed_auth_config  # noqa: E402
from gateway_test_support.capability_execution_test_support import (  # noqa: E402
  stub_bound_capability_execution,
)


def _set_retry_policy(monkeypatch: pytest.MonkeyPatch, **changes: Any) -> None:
  monkeypatch.setattr(
    runner_stream_turn,
    "TRANSPORT_RETRY_POLICY",
    replace(runner_stream_turn.TRANSPORT_RETRY_POLICY, **changes),
  )


_TOKEN_A = "sk-ant-oat01-pool-primary-credential-000000000000"
_TOKEN_B = "sk-ant-oat01-pool-sibling-credential-000000000000"


class _UsageLimitedError(RuntimeError):
  """The shape `api/credentials.py` hands the runner for a 429.

  Same message and same projected reset fields as the product sanitizer, so the
  classification and the block window under test are the real ones.
  """

  def __init__(self, *, reset_at: float) -> None:
    super().__init__("Anthropic rate limit exceeded")
    self.retryable = True
    self.status_code = 429
    self.rate_limit_5h_status = "rejected"
    self.rate_limit_5h_reset = (
      datetime.fromtimestamp(reset_at, timezone.utc).isoformat().replace("+00:00", "Z")
    )
    self.retry_after = str(max(0, int(reset_at - time.time())))


class _PooledAnthropicProvider(AnthropicProvider):
  """The real credential pool with the Anthropic network seam stubbed out."""

  def __init__(self, *, limited_tokens: tuple[str, ...], reset_at: float) -> None:
    super().__init__()
    self._limited_tokens = limited_tokens
    self._reset_at = reset_at
    self.streamed_tokens: list[str] = []
    self.prepared_tokens: list[str] = []

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
    _ = timeout
    return {"auth_token": str(config.get("auth_token") or "")}

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    _ = client, timeout

  async def prepare_credential(
    self, config: Mapping[str, Any], *, model: str, session_id: str | None,
  ) -> dict[str, Any] | None:
    # Ranking and probing are test_anthropic_provider's subject. Here the
    # runner's rotation and retry accounting are under test, so the bound
    # account stays until a failure rotates it.
    _ = model, session_id
    self.prepared_tokens.append(str(config["auth_token"]))
    return None

  def get_model_info(self, model: str) -> ModelInfo:
    from gateway_test_support.model_defaults import compat_for_profile

    return ModelInfo(
      id=model, provider=self.name, max_output_tokens=4096,
      compat=compat_for_profile("messages.standard"),
    )

  def build_request_params(
    self,
    *,
    model: str,
    messages: list[dict[str, Any]],
    system_prompt: str | list[tuple[str, bool]] | None,
    tools: list[dict[str, Any]],
    max_tokens: int,
    **kwargs: Any,
  ) -> dict[str, Any]:
    _ = model, messages, system_prompt, tools, max_tokens, kwargs
    return {}

  async def stream(self, client: Any, params: dict[str, Any]):
    _ = params
    token = str(client["auth_token"])
    self.streamed_tokens.append(token)
    if token in self._limited_tokens:
      raise _UsageLimitedError(reset_at=self._reset_at)
    yield StreamEvent(type="message_start", input_tokens=10)
    yield StreamEvent(type="text_delta", text="ok")
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "ok"})
    yield StreamEvent(type="usage_update", output_tokens=2)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


class _SanitizingPooledProvider(_PooledAnthropicProvider):
  """Adds the retryability seam `api/credentials.py` wraps this provider with.

  `SanitizingAnthropicProvider.is_retryable_error` reads the sanitized error's
  own `retryable` flag before falling back to SDK-shaped classification, so a
  sanitized 429 really does spend the gateway's stream-retry budget in product.
  """

  def is_retryable_error(self, exc: Exception) -> bool:
    retryable = getattr(exc, "retryable", None)
    if isinstance(retryable, bool):
      return retryable
    return super().is_retryable_error(exc)


class _NullMcpClient(McpClientManager):
  def __init__(self) -> None:
    super().__init__(config_path=None)


class _StubProvider(ModelProvider):
  name = "stub"

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return bool(config.get("api_key"))

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(
      id=model,
      provider=self.name,
      max_output_tokens=4096,
      supports_thinking=True,
    )


def _run(coro):
  return asyncio.run(coro)


def _blocked_until(
  token: str,
  *,
  environ: dict[str, str] | None = None,
  user_scope: int | None = None,
) -> float:
  """When the shared selection sidecar lets `token`'s account serve again."""
  credential = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ=environ, user_scope=user_scope,
  ).by_token(token)
  assert credential is not None
  return anthropic_credential_blocked_until(credential)


def _rotated_material(
  credential: Any,
  *,
  affinity_key: str | None = None,
  model_family: str | None = None,
) -> dict[str, Any]:
  """The material `next_credential` hands back for a rotated-to `credential`.

  The member is marked `automatic` (selection issued it) and `credential_prepared`
  (the client must not select or refresh it a second time); the affinity key and
  model family ride through from the bound config only when it carried them.
  """
  material: dict[str, Any] = {
    "auth_mode": "oauth",
    "auth_mechanism": credential.auth_mechanism,
    "entitlement_kind": credential.entitlement_kind,
    "api_key": "",
    "auth_token": credential.token,
    "credential_source": {**credential.source_metadata(), "automatic": True},
    "credential_prepared": True,
    ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
  }
  if affinity_key is not None:
    material["credential_affinity_key"] = affinity_key
  if model_family is not None:
    material["credential_model_family"] = model_family
  return material


def _make_dispatcher(event_log: EventLog | None = None, *, capability_bind = TEST_CAPABILITY_BIND) -> ToolDispatcher:
  return ToolDispatcher(
    capability_bind=capability_bind,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={},
    event_log=event_log or EventLog(),
    session_id="sess-auth",
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )


def _make_runner() -> AgentRunner:
  event_log = EventLog()
  provider = _StubProvider()
  capability_execution = stub_bound_capability_execution(
      provider=provider,
      model="stub-model",
      effort="none",
      auth_config={"api_key": "old", "max_tokens": 512},
    )
  return AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=capability_execution.bind),
    session_id="sess-auth",
    capability_execution=capability_execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )


def test_runner_credential_refresh_uses_host_merge_binding(monkeypatch: Any) -> None:
  runner = _make_runner()
  original_execution = runner.capability_execution
  config = dict(original_execution.auth_config)
  config["api_key"] = "request-old"

  monkeypatch.setattr(
    "agent_gateway.runner_hooks_lifecycle._merge_refreshed_auth_config",
    lambda original, refreshed: {
      **original,
      "api_key": f"{original['api_key']}->{refreshed['api_key']}",
    },
  )

  AgentRunner._apply_refreshed_auth_config(runner, config, {"api_key": "new"})

  assert config["api_key"] == "old->new"
  assert runner._auth_config["api_key"] == "old->new"
  assert runner.capability_execution is not original_execution
  assert runner.capability_execution.bind is original_execution.bind
  assert runner.capability_execution.provider is original_execution.provider
  assert runner._secret_boundary.sanitize(
    ["old", "old->new"],
    sink="test",
  ) == ["<redacted-secret>", "<redacted-secret>"]


@pytest.mark.parametrize("refreshed_mode", ["oauth", None])
def test_merge_refreshed_auth_config_preserves_runtime_controls(
  refreshed_mode: str | None,
) -> None:
  merged = merge_refreshed_auth_config(
    {
      "api_key": "old",
      "auth_mode": "api",
      "auth_token": "old-token",
      "provider": "stub",
      "max_tokens": 4096,
      "billing_mode": "metered",
      "rate_table_version": "2026-04-08",
    },
    {
      "api_key": "new",
      **({"auth_mode": refreshed_mode} if refreshed_mode is not None else {}),
      "auth_token": "new-token",
      "billing_mode": "byok",
      "rate_table_version": "unknown",
    },
  )

  assert merged == {
    "api_key": "new",
    "auth_mode": refreshed_mode if refreshed_mode is not None else "api",
    "auth_token": "new-token",
    "provider": "stub",
    "max_tokens": 4096,
    "billing_mode": "metered",
    "rate_table_version": "2026-04-08",
  }


@pytest.mark.parametrize("rotate_seat", [False, True])
def test_merge_refreshed_gemini_auth_keeps_seat_identity_and_project_together(rotate_seat: bool) -> None:
  original = {
    "provider": "google_antigravity", "auth_mode": "oauth", "api_key": "",
    "auth_token": "seat-one-token", "project_id": "seat-one-project",
    "account_identity": "seat-one@example.com", "auth_user_scope": "42",
    "max_tokens": 4096,
  }
  refreshed = (
    {
      "auth_token": "seat-two-token", "project_id": "seat-two-project",
      "account_identity": "seat-two@example.com",
    }
    if rotate_seat else {"auth_token": "seat-one-refreshed"}
  )
  merged = merge_refreshed_auth_config(original, refreshed)
  assert merged["auth_token"] == ("seat-two-token" if rotate_seat else "seat-one-refreshed")
  assert merged["project_id"] == ("seat-two-project" if rotate_seat else "seat-one-project")
  assert merged["account_identity"] == ("seat-two@example.com" if rotate_seat else "seat-one@example.com")
  assert merged["auth_user_scope"] == "42"
  assert merged["provider"] == "google_antigravity"
  assert merged["max_tokens"] == 4096
  assert original["auth_token"] == "seat-one-token"


def test_merge_refreshed_auth_config_pins_bound_values_and_trusted_scope() -> None:
  config = {
    "provider": "anthropic",
    "auth_mode": "oauth",
    "auth_token": "old-token",
    "max_tokens": 4096,
    "model": "bound-model",
    "effort": "high",
    "billing_mode": "metered",
    "rate_table_version": "2026-04-08",
    "auth_user_scope": "7",
  }
  refreshed = {
    "auth_token": "new-token",
    "model": "refreshed-model",
    "effort": "low",
    "billing_mode": "byok",
    "rate_table_version": "unknown",
    "auth_user_scope": "99",
    "credential_source": {"automatic": True},
    "credential_affinity_key": "affinity",
    "credential_prepared": True,
  }

  merged = merge_refreshed_auth_config(config, refreshed)

  # Neither the bound selection nor the refreshed copy of it survives: the
  # runner re-derives model and effort from the bind.
  assert "model" not in merged and "effort" not in merged
  assert merged["billing_mode"] == "metered"
  assert merged["rate_table_version"] == "2026-04-08"
  assert merged["auth_user_scope"] == "7"
  # Credential material and the pool fields ride through as ordinary fields.
  assert merged["auth_token"] == "new-token"
  assert merged["credential_source"] == {"automatic": True}
  assert merged["credential_affinity_key"] == "affinity"
  assert merged["credential_prepared"] is True


def test_merge_refreshed_auth_config_supplies_scope_only_when_none_is_bound() -> None:
  merged = merge_refreshed_auth_config(
    {"provider": "anthropic", "auth_mode": "oauth", "max_tokens": 512},
    {"auth_token": "new-token", "auth_user_scope": "5"},
  )

  assert merged["auth_user_scope"] == "5"


def test_prepared_material_cannot_change_bound_model_effort_billing_or_scope() -> None:
  provider = _StubProvider()
  execution = stub_bound_capability_execution(
    provider=provider,
    model="stub-model",
    effort="none",
    auth_config={"api_key": "old", "max_tokens": 512, "auth_user_scope": "7"},
  )
  event_log = EventLog()
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=execution.bind),
    session_id="sess-auth",
    capability_execution=execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  config = dict(execution.auth_config)
  config.update({"model": "stub-model", "effort": "none"})
  bound_rate_table = runner._rate_table_version

  assert runner._apply_refreshed_auth_config(config, {
    "api_key": "prepared",
    "model": "refreshed-model",
    "effort": "high",
    "billing_mode": "metered",
    "rate_table_version": "other",
    "auth_user_scope": "99",
  }) is True

  assert config["api_key"] == "prepared"
  assert config["model"] == "stub-model"
  assert config["effort"] == "none"
  assert config["billing_mode"] == "byok"
  assert config["rate_table_version"] == bound_rate_table
  assert config["auth_user_scope"] == "7"
  assert runner._auth_config["auth_user_scope"] == "7"
  assert runner.capability_execution.bind.upstream_model == "stub-model"


class _PreparingStubProvider(_StubProvider):
  """A provider whose preparation names an automatic account for the bearer it is given."""

  def __init__(self) -> None:
    self.prepared: list[tuple[dict[str, Any], str, str | None]] = []

  async def prepare_credential(
    self, config: Any, *, model: str, session_id: str | None,
  ) -> dict[str, Any] | None:
    self.prepared.append((dict(config), model, session_id))
    return {
      "api_key": "child-selected",
      "auth_user_scope": "someone-else",
      "credential_source": {"automatic": True, "locator": "acct_child"},
    }


def test_autonomous_child_prepares_its_first_bind_with_its_own_session_and_trusted_scope() -> None:
  handle = CredentialHandle(
    handle_id="handle-child-prepare",
    provider="stub",
    principal="service",
    tenant_id="hank-test",
    actor_id=None,
  )
  handoff = read_autonomous_credential_handoff(
    expected_handle_id=handle.handle_id,
    expected_provider=handle.provider,
    expected_principal=handle.principal,
    expected_tenant_id=handle.tenant_id,
    expected_actor_id=handle.actor_id,
    stream=io.BytesIO(encode_autonomous_credential_handoff(
      MaterializedCredential(
        handle=handle,
        auth_config={
          "provider": "stub",
          "auth_mode": "api",
          "api_key": "parent-bearer",
          "max_tokens": 512,
          ANTHROPIC_USER_SCOPE_FIELD: "3",
          "credential_source": {"automatic": True, "locator": "acct_parent"},
        },
      ),
    )),
  )
  provider = _PreparingStubProvider()
  execution = stub_bound_capability_execution(
    provider=provider, model="stub-model", effort="none",
    auth_config=dict(handoff.auth_config),
  )
  event_log = EventLog()
  child = AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=execution.bind),
    session_id="sess-autonomous-child",
    capability_execution=execution,
    user_id="3",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  config = dict(execution.auth_config)

  assert _run(child._prepare_credential(config)) is True

  [(seen, model, session_id)] = provider.prepared
  assert session_id == "sess-autonomous-child"
  assert model == "stub-model"
  assert seen["api_key"] == "parent-bearer"
  assert seen["credential_source"] == {"automatic": True, "locator": "acct_parent"}
  assert config["api_key"] == "child-selected"
  assert config["credential_source"] == {"automatic": True, "locator": "acct_child"}
  assert config[ANTHROPIC_USER_SCOPE_FIELD] == "3"
  assert child._auth_config[ANTHROPIC_USER_SCOPE_FIELD] == "3"


@pytest.mark.parametrize("has_generation_metadata", [True, False])
def test_usage_limited_credential_rotates_to_sibling_and_keeps_bound_model(
  monkeypatch: Any, tmp_path: Path, has_generation_metadata: bool,
) -> None:
  reset_at = time.time() + 4 * 3600
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", _TOKEN_A)
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKENS", json.dumps([_TOKEN_A, _TOKEN_B]))
  monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(tmp_path / "oauth.json"))
  _set_retry_policy(monkeypatch, base_delay_seconds=0.0)

  provider = _PooledAnthropicProvider(limited_tokens=(_TOKEN_A,), reset_at=reset_at)
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True})
  member_a = sources.by_token(_TOKEN_A)
  member_b = sources.by_token(_TOKEN_B)
  assert member_a is not None and member_b is not None
  if not has_generation_metadata:
    monkeypatch.setattr(
      provider, "next_credential",
      lambda config, failure: {"auth_token": _TOKEN_B},
    )
  event_log = EventLog()
  capability_execution = stub_bound_capability_execution(
      provider=provider,
      model="claude-pool-test",
      effort="none",
      credential_ref=member_a.source_metadata()["generation_ref"],
      auth_config={
        "auth_mode": "oauth",
        "auth_token": _TOKEN_A,
        "credential_source": member_a.source_metadata(),
        ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
        "max_tokens": 512,
      },
    )
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=capability_execution.bind),
    session_id="sess-pool",
    capability_execution=capability_execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  bound_model_key = runner.capability_execution.bind.model_key

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  event_types = [entry.event.get("type") for entry in event_log.entries]
  assert provider.prepared_tokens == [_TOKEN_A]
  if has_generation_metadata:
    assert provider.streamed_tokens == [_TOKEN_A, _TOKEN_B]
    assert "credential_refreshed" in event_types
    assert "error" not in event_types
    assert runner.capability_execution.bind.credential_ref == member_b.source_metadata()["generation_ref"]
    assert runner.capability_execution.auth_config["auth_token"] == _TOKEN_B
    assert runner._auth_config["auth_token"] == _TOKEN_B
    assert _blocked_until(_TOKEN_A) == pytest.approx(reset_at, abs=2.0)
    assert _blocked_until(_TOKEN_B) == 0.0
  else:
    assert provider.streamed_tokens == [_TOKEN_A]
    assert "credential_refreshed" not in event_types
    assert "error" in event_types
    assert runner.capability_execution is capability_execution
    assert runner._auth_config["auth_token"] == _TOKEN_A
  assert runner.capability_execution.bind.model_key == bound_model_key
  dispatcher = runner._dispatcher
  assert isinstance(dispatcher, ToolDispatcher)
  assert dispatcher._capability_bind is runner.capability_execution.bind
  # Child admission's parent-binding reader sees the current execution's bind.
  assert runner.capability_execution.bind.credential_ref == (
    member_b if has_generation_metadata else member_a
  ).source_metadata()["generation_ref"]


def _make_rotation_budget_runner(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  provider: _PooledAnthropicProvider,
  tokens: tuple[str, ...],
) -> tuple[AgentRunner, EventLog]:
  for name in ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES:
    monkeypatch.delenv(name, raising=False)
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", tokens[0])
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKENS", json.dumps(tokens))
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(tmp_path / "oauth.json"))
  _set_retry_policy(monkeypatch, max_retries=3, base_delay_seconds=0.0)
  member = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}).by_token(tokens[0])
  assert member is not None
  event_log = EventLog()
  capability_execution = stub_bound_capability_execution(
    provider=provider,
    model="claude-pool-test",
    effort="none",
    credential_ref=member.source_metadata()["generation_ref"],
    auth_config={
      "auth_mode": "oauth",
      "auth_token": tokens[0],
      "credential_source": member.source_metadata(),
      ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
      "max_tokens": 512,
    },
  )
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=capability_execution.bind),
    session_id="sess-rotation-budget",
    capability_execution=capability_execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  return runner, event_log


def test_five_credential_generations_reach_the_usable_member_beyond_retry_budget(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  tokens = (
    _TOKEN_A,
    _TOKEN_B,
    "sk-ant-oat01-pool-third-credential-000000000000",
    "sk-ant-oat01-pool-fourth-credential-000000000000",
    "sk-ant-oat01-pool-fifth-credential-000000000000",
  )
  provider = _PooledAnthropicProvider(
    limited_tokens=tokens[:-1], reset_at=time.time() + 4 * 3600,
  )
  runner, event_log = _make_rotation_budget_runner(monkeypatch, tmp_path, provider, tokens)
  member_five = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}).by_token(tokens[-1])
  assert member_five is not None
  retry_sleeps: list[float] = []
  retry_delay = 0.001
  _set_retry_policy(monkeypatch, base_delay_seconds=retry_delay, backoff_factor=2.0)

  async def record_sleep(delay: float, result: Any = None) -> Any:
    if delay != gateway_runner.STREAM_GUARD_POLL_INTERVAL:
      retry_sleeps.append(delay)
    return await asyncio.sleep(0, result)

  monkeypatch.setattr(
    gateway_runner, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": record_sleep}),
  )

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  assert provider.streamed_tokens == list(tokens)
  assert runner.capability_execution.bind.credential_ref == member_five.source_metadata()["generation_ref"]
  assert runner.capability_execution.auth_config["auth_token"] == tokens[-1]
  events = [entry.event for entry in event_log.entries]
  assert len([event for event in events if event["type"] == "credential_refreshed"]) == 4
  retry_events = [event for event in events if event["type"] == "stream_retry"]
  assert [event["attempt"] for event in retry_events] == [0, 1, 2, 3]
  assert retry_sleeps == [0.0, 0.0, 0.0, 0.0]
  assert [event["backoff_s"] for event in retry_events] == [0.0, 0.0, 0.0, 0.0]
  assert not any(event["type"] == "error" for event in events)
  [completion] = [event for event in events if event["type"] == "stream_complete"]
  assert completion["terminal_disposition"] == "completed"


def test_free_rotation_preserves_the_full_transient_retry_budget(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  class _TransientSiblingProvider(_PooledAnthropicProvider):
    async def stream(self, client: Any, params: dict[str, Any]):
      if client["auth_token"] == _TOKEN_B:
        self.streamed_tokens.append(_TOKEN_B)
        raise RuntimeError("transient transport error")
      async for event in super().stream(client, params):
        yield event

    def is_retryable_error(self, exc: Exception) -> bool:
      return str(exc) == "transient transport error" or super().is_retryable_error(exc)

  provider = _TransientSiblingProvider(
    limited_tokens=(_TOKEN_A,), reset_at=time.time() + 4 * 3600,
  )
  runner, event_log = _make_rotation_budget_runner(
    monkeypatch, tmp_path, provider, (_TOKEN_A, _TOKEN_B),
  )

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  assert provider.streamed_tokens == (
    [_TOKEN_A] + [_TOKEN_B] * (1 + runner_stream_turn.TRANSPORT_RETRY_POLICY.max_retries)
  )
  assert provider.prepared_tokens == [_TOKEN_A]
  events = [entry.event for entry in event_log.entries]
  assert len([event for event in events if event["type"] == "credential_refreshed"]) == 1
  retry_events = [event for event in events if event["type"] == "stream_retry"]
  assert [event["attempt"] for event in retry_events] == [0, 1, 2, 3]
  assert sum(
    "transient transport error" in event["error"] for event in retry_events
  ) == runner_stream_turn.TRANSPORT_RETRY_POLICY.max_retries
  [error] = [event for event in events if event["type"] == "error"]
  # The terminal names the transient failure by type and counts every request;
  # the provider's own text is in the retries above and the log, not here.
  assert (error["code"], error["transient"]) == ("provider_failure", True)
  assert error["attempts"] == len(provider.streamed_tokens)
  assert "transient transport error" not in error["error"]


@pytest.mark.parametrize("cycle_generations", [False, True])
def test_rotations_to_tried_generations_consume_transient_retry_budget(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cycle_generations: bool,
) -> None:
  provider = _PooledAnthropicProvider(
    limited_tokens=(_TOKEN_A, _TOKEN_B), reset_at=time.time() + 4 * 3600,
  )
  runner, event_log = _make_rotation_budget_runner(
    monkeypatch, tmp_path, provider, (_TOKEN_A, _TOKEN_B),
  )
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True})

  def next_credential(
    config: Any, failure: ProviderCredentialFailure,
  ) -> dict[str, Any]:
    _ = failure
    token = (
      (_TOKEN_B if config["auth_token"] == _TOKEN_A else _TOKEN_A)
      if cycle_generations else config["auth_token"]
    )
    member = sources.by_token(token)
    assert member is not None
    return {"auth_token": token, "credential_source": member.source_metadata()}

  monkeypatch.setattr(provider, "next_credential", next_credential)

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  expected_tokens = (
    [_TOKEN_A, _TOKEN_B, _TOKEN_A, _TOKEN_B, _TOKEN_A]
    if cycle_generations else [_TOKEN_A] * (1 + runner_stream_turn.TRANSPORT_RETRY_POLICY.max_retries)
  )
  assert provider.streamed_tokens == expected_tokens
  events = [entry.event for entry in event_log.entries]
  assert len([event for event in events if event["type"] == "credential_refreshed"]) == len(expected_tokens)
  retry_events = [event for event in events if event["type"] == "stream_retry"]
  assert [event["attempt"] for event in retry_events] == list(range(len(expected_tokens)))
  assert [event["backoff_s"] for event in retry_events] == [0.0] * (len(expected_tokens) - 1) + [None]
  assert len([event for event in events if event["type"] == "error"]) == 1


def test_cancellation_during_a_free_rotation_retry_cancels_the_turn(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  provider = _PooledAnthropicProvider(
    limited_tokens=(_TOKEN_A,), reset_at=time.time() + 4 * 3600,
  )
  runner, event_log = _make_rotation_budget_runner(
    monkeypatch, tmp_path, provider, (_TOKEN_A, _TOKEN_B),
  )
  retry_started = asyncio.Event()
  retry_delay = 45.0
  observed_delays: list[float] = []
  _set_retry_policy(monkeypatch, base_delay_seconds=retry_delay)

  async def record_sleep(delay: float, result: Any = None) -> Any:
    if delay != gateway_runner.STREAM_GUARD_POLL_INTERVAL:
      observed_delays.append(delay)
      retry_started.set()
      return await asyncio.sleep(retry_delay, result)
    return await asyncio.sleep(delay, result)

  monkeypatch.setattr(
    gateway_runner, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": record_sleep}),
  )

  async def cancel_retry() -> None:
    task = asyncio.create_task(runner.run(messages=[{"role": "user", "content": "hello"}]))
    await asyncio.wait_for(retry_started.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task
    assert task.cancelled()

  _run(cancel_retry())

  assert observed_delays == [0.0]
  assert provider.streamed_tokens == [_TOKEN_A]
  member_b = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}).by_token(_TOKEN_B)
  assert member_b is not None
  assert runner.capability_execution.bind.credential_ref == member_b.source_metadata()["generation_ref"]
  events = [entry.event for entry in event_log.entries]
  assert len([event for event in events if event["type"] == "credential_refreshed"]) == 1
  assert not any(event["type"] == "error" for event in events)


def test_learning_fork_rotates_runner_and_dispatcher_to_sibling(
  monkeypatch: Any, tmp_path: Path,
) -> None:
  reset_at = time.time() + 4 * 3600
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", _TOKEN_A)
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKENS", json.dumps([_TOKEN_A, _TOKEN_B]))
  monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(tmp_path / "oauth.json"))
  _set_retry_policy(monkeypatch, base_delay_seconds=0.0)
  provider = _PooledAnthropicProvider(limited_tokens=(_TOKEN_A,), reset_at=reset_at)
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True})
  member_a = sources.by_token(_TOKEN_A)
  member_b = sources.by_token(_TOKEN_B)
  assert member_a is not None and member_b is not None
  parent_execution = stub_bound_capability_execution(
    provider=provider,
    model="claude-pool-test",
    effort="none",
    credential_ref=member_a.source_metadata()["generation_ref"],
    auth_config={
      "auth_mode": "oauth",
      "auth_token": _TOKEN_A,
      "credential_source": member_a.source_metadata(),
      ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
      "max_tokens": 512,
    },
  )
  resolver = parent_execution.resolver
  assert resolver is not None
  entry = parent_execution.registry.models[parent_execution.bind.model_key]
  registry = replace(parent_execution.registry, models={
    **parent_execution.registry.models,
    entry.key: replace(entry, capabilities={
      **entry.capabilities, "node.fork": "internal",
    }),
  })
  fork_policy = resolver.selection_policy.capabilities["node.fork"]
  resolver = replace(
    resolver,
    registry=registry,
    selection_policy=replace(resolver.selection_policy, capabilities={
      **resolver.selection_policy.capabilities,
      "node.fork": replace(
        fork_policy,
        default=CapabilityDefault(kind="inherit_parent"),
        allowed_model_keys=frozenset({entry.key}),
      ),
    }),
    auth_context=replace(resolver.auth_context, entitled_capabilities=frozenset({
      *resolver.auth_context.entitled_capabilities, "node.fork",
    })),
  )
  parent_execution = replace(parent_execution, registry=registry, resolver=resolver)
  fork_execution = resolver.materialize_bind(resolver.select_bind(
    "node.fork", parent_bind=parent_execution.bind, selection_snapshot=None,
  ))
  parent_dispatcher = _make_dispatcher(capability_bind=parent_execution.bind)
  event_log = EventLog()
  fork_dispatcher = parent_dispatcher.fork_child(
    event_log=event_log,
    session_id="sess-learning-fork",
    capability_bind=fork_execution.bind,
    spawning_turn=parent_dispatcher.capture_spawning_turn(),
    identity=None,
    session=None,
    approval_route=None,
  )
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=fork_dispatcher,
    session_id="sess-learning-fork",
    capability_execution=fork_execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  _run(runner.run(messages=[{"role": "user", "content": "remember this"}]))

  assert provider.streamed_tokens == [_TOKEN_A, _TOKEN_B]
  event_types = [entry.event.get("type") for entry in event_log.entries]
  assert "credential_refreshed" in event_types
  assert "error" not in event_types
  assert runner.capability_execution.bind.capability_id == "node.fork"
  assert runner.capability_execution.bind.credential_ref == (
    member_b.source_metadata()["generation_ref"]
  )
  assert runner.capability_execution.auth_config["auth_token"] == _TOKEN_B
  assert fork_dispatcher._capability_bind is runner.capability_execution.bind
  assert parent_dispatcher._capability_bind is parent_execution.bind
  assert _blocked_until(_TOKEN_A) == pytest.approx(reset_at, abs=2.0)
  assert _blocked_until(_TOKEN_B) == 0.0


def test_single_credential_pool_is_never_withheld_from_a_run(
  monkeypatch: Any, tmp_path: Path,
) -> None:
  reset_at = time.time() + 3600
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", _TOKEN_A)
  monkeypatch.delenv("ANTHROPIC_AUTH_TOKENS", raising=False)
  monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(tmp_path / "oauth.json"))
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True})

  assert sources.tokens == (_TOKEN_A,)
  selected = select_anthropic_credential_source(sources)
  assert selected is not None and selected.token == _TOKEN_A

  # Nothing to swap in, and the only credential is still handed out: a pool of
  # one leaves the turn to the gateway's own bounded stream retry, which ends it
  # with the sanitized rate-limit error (see the pool-of-one turn test below).
  assert rotate_anthropic_credential_source(
    sources, current=_TOKEN_A, until=reset_at
  ) is None
  selected = select_anthropic_credential_source(sources)
  assert selected is not None and selected.token == _TOKEN_A


def test_usage_limited_enrolled_account_rotates_to_the_next_enrolled_account(
  monkeypatch: Any, tmp_path: Path
) -> None:
  """An account enrolled by this product's login rotates like any sibling.

  Both credentials come from the store rather than the environment, and the
  parked one is parked by account identity, so the rejected account stays out
  of rotation even after its access token is refreshed.
  """
  store = tmp_path / "oauth.json"
  for identity in ("primary@example.com", "sibling@example.com"):
    upsert_anthropic_oauth_record(
      store,
      AnthropicOAuthRecord(
        identity=identity,
        access_token=f"sk-ant-oat01-{identity}",
        refresh_token=f"sk-ant-ort01-{identity}",
        expires_at=time.time() + 3600,
      ),
    )
  monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
  monkeypatch.delenv("ANTHROPIC_AUTH_TOKENS", raising=False)
  monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(store))

  reset_at = time.time() + 4 * 3600
  failure = ProviderCredentialFailure(
    provider="anthropic",
    kind="rate_limit",
    status_code=429,
    reset_at=reset_at,
  )
  provider = AnthropicProvider()
  rotated = provider.next_credential(
    {
      "auth_mode": "oauth",
      "auth_token": "sk-ant-oat01-primary@example.com",
      "credential_affinity_key": "affinity-primary",
      "credential_model_family": "opus",
      ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
    },
    failure,
  )

  sibling = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}).by_token("sk-ant-oat01-sibling@example.com")
  assert sibling is not None
  assert rotated == _rotated_material(
    sibling, affinity_key="affinity-primary", model_family="opus",
  )
  assert rotated is not None
  assert rotated["credential_source"]["automatic"] is True
  assert rotated["credential_prepared"] is True
  assert rotated["credential_affinity_key"] == "affinity-primary"
  assert rotated["credential_model_family"] == "opus"
  assert _blocked_until("sk-ant-oat01-primary@example.com") == pytest.approx(reset_at, abs=2.0)
  assert _blocked_until("sk-ant-oat01-sibling@example.com") == 0.0
  # Every account limited: no sibling is handed back, so the run cannot circle.
  assert provider.next_credential(
    {"auth_mode": "oauth", "auth_token": "sk-ant-oat01-sibling@example.com", ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    failure,
  ) is None


def test_pool_of_one_ends_the_turn_with_the_reported_reset_window(
  monkeypatch: Any, tmp_path: Path,
) -> None:
  """A 20-hour reset is reported to the analyst, not waited out.

  With no sibling to rotate to, the turn spends the gateway's bounded stream
  retries and then fails with the sanitized rate-limit error and the window the
  limiter reported — never a stall the caller reads as a watchdog timeout.
  """
  reset_at = time.time() + 73443
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(tmp_path / "oauth.json"))
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", _TOKEN_A)
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKENS", json.dumps([_TOKEN_A]))
  monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
  _set_retry_policy(monkeypatch, base_delay_seconds=0.0)

  provider = _SanitizingPooledProvider(limited_tokens=(_TOKEN_A,), reset_at=reset_at)
  event_log = EventLog()
  capability_execution = stub_bound_capability_execution(
      provider=provider,
      model="claude-pool-test",
      effort="none",
      auth_config={
        "auth_mode": "oauth",
        "auth_token": _TOKEN_A,
        ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
        "max_tokens": 512,
      },
    )
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=capability_execution.bind),
    session_id="sess-pool-of-one",
    capability_execution=capability_execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  # Every attempt is the same credential and the count is the gateway's own
  # retry budget: nothing in this path is derived from the reported reset.
  assert provider.streamed_tokens == [_TOKEN_A] * (1 + runner_stream_turn.TRANSPORT_RETRY_POLICY.max_retries)
  errors = [
    entry.event for entry in event_log.entries if entry.event.get("type") == "error"
  ]
  assert errors and "rate limit" in errors[0].get("error", "")
  assert errors[0].get("status_code") == 429
  assert int(errors[0]["retry_after"]) == pytest.approx(73443, abs=5)
  assert errors[0].get("rate_limit_5h_status") == "rejected"


def test_every_credential_limited_stops_rotating_instead_of_circling(
  monkeypatch: Any, tmp_path: Path,
) -> None:
  reset_at = time.time() + 4 * 3600
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(tmp_path / "oauth.json"))
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", _TOKEN_A)
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKENS", json.dumps([_TOKEN_A, _TOKEN_B]))
  monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
  _set_retry_policy(monkeypatch, base_delay_seconds=0.0)

  provider = _PooledAnthropicProvider(
    limited_tokens=(_TOKEN_A, _TOKEN_B),
    reset_at=reset_at,
  )
  event_log = EventLog()
  capability_execution = stub_bound_capability_execution(
      provider=provider,
      model="claude-pool-test",
      effort="none",
      auth_config={
        "auth_mode": "oauth",
        "auth_token": _TOKEN_A,
        ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
        "max_tokens": 512,
      },
    )
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=capability_execution.bind),
    session_id="sess-pool-exhausted",
    capability_execution=capability_execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  # Each credential is tried once and the turn then fails as it does today; a
  # blocked sibling is never handed back, so the run cannot rotate in circles.
  assert provider.streamed_tokens == [_TOKEN_A, _TOKEN_B]
  errors = [
    entry.event for entry in event_log.entries if entry.event.get("type") == "error"
  ]
  assert errors and "rate limit" in errors[0].get("error", "")


def test_autonomous_child_rotates_on_the_pool_its_projection_carries(
  monkeypatch: Any,
  tmp_path: Path,
) -> None:
  """An autonomous child rotates off a 429 exactly like a chat turn.

  The parent binds one credential per run and hands it to the child over the
  stdin handoff; which pool that credential belongs to reaches the child only
  through the launch environment projection. A child projected with no pool saw
  one credential and every autonomous run died on the first 429 of whichever
  account the parent happened to bind, while the same gateway process rotated
  on chat (docs/qa/autonomous-child-credential-pool-of-one-2026-09-17.md).
  """

  reset_at = time.time() + 4 * 3600
  gateway_environ = {
    "PATH": "/usr/bin",
    "HOME": str(tmp_path),
    "ANTHROPIC_AUTH_TOKEN": _TOKEN_A,
    "ANTHROPIC_AUTH_TOKENS": json.dumps([_TOKEN_A, _TOKEN_B]),
    "ANTHROPIC_AUTH_STORE_PATH": str(tmp_path / "oauth.json"),
  }
  child_environ = _positive_autonomous_child_env(
    gateway_environ,
    provider="anthropic",
    profile="analyst",
    deliver=False,
  )

  # The parent selects out of the pool it resolves, as it does for every run.
  selected = select_anthropic_credential_source(
    resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=gateway_environ),
  )
  assert selected is not None and selected.token == _TOKEN_A
  bound_token = selected.token

  handle = CredentialHandle(
    handle_id="handle-autonomous-child",
    provider="anthropic",
    principal="service",
    tenant_id="hank-test",
    actor_id=None,
  )
  child_credential = read_autonomous_credential_handoff(
    expected_handle_id=handle.handle_id,
    expected_provider=handle.provider,
    expected_principal=handle.principal,
    expected_tenant_id=handle.tenant_id,
    expected_actor_id=handle.actor_id,
    stream=io.BytesIO(encode_autonomous_credential_handoff(
      MaterializedCredential(
        handle=handle,
        auth_config={
          "provider": "anthropic",
          "auth_mode": "oauth",
          "api_key": "",
          "auth_token": bound_token,
          ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
          "max_tokens": 512,
        },
      ),
    )),
  )

  # The child process resolves credentials out of exactly what was projected
  # onto it, and it starts with no parked credential of its own.
  for name in ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES:
    projected = child_environ.get(name)
    if projected is None:
      monkeypatch.delenv(name, raising=False)
    else:
      monkeypatch.setenv(name, projected)
  _set_retry_policy(monkeypatch, base_delay_seconds=0.0)

  provider = _SanitizingPooledProvider(limited_tokens=(_TOKEN_A,), reset_at=reset_at)
  event_log = EventLog()
  capability_execution = stub_bound_capability_execution(
      provider=provider,
      model="claude-pool-test",
      effort="none",
      auth_config=dict(child_credential.auth_config),
    )
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=capability_execution.bind),
    session_id="sess-autonomous-child",
    capability_execution=capability_execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  bound_model_key = runner.capability_execution.bind.model_key

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  assert provider.streamed_tokens == [_TOKEN_A, _TOKEN_B]
  event_types = [entry.event.get("type") for entry in event_log.entries]
  assert "error" not in event_types
  assert runner._auth_config["auth_token"] == _TOKEN_B
  assert runner.capability_execution.bind.model_key == bound_model_key
  assert _blocked_until(_TOKEN_A) == pytest.approx(reset_at, abs=2.0)


def _enroll(store_path: Path, identity: str) -> str:
  upsert_anthropic_oauth_record(
    store_path,
    AnthropicOAuthRecord(
      identity=identity,
      access_token=f"sk-ant-oat01-{identity}",
      refresh_token=f"sk-ant-ort01-{identity}",
      expires_at=time.time() + 3600,
    ),
  )
  return f"sk-ant-oat01-{identity}"


def test_a_users_turn_rotates_inside_that_users_pool_and_never_onto_another(
  monkeypatch: Any, tmp_path: Path
) -> None:
  """Rotation stays inside the pool bound to the turn's user identity.

  Henry's personal subscription accounts are enrolled under his own
  `risk_user_id`; a 429 on one of them must rotate to his sibling and then to
  the org credential, and a turn for any other user must never be handed one of
  them — that is the whole reason the pool is user-scoped.
  """
  environ = {
    "USER_DATA_DIR": str(tmp_path),
    "ANTHROPIC_AUTH_TOKEN": _TOKEN_A,
  }
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", _TOKEN_A)
  monkeypatch.delenv("ANTHROPIC_AUTH_TOKENS", raising=False)
  monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
  monkeypatch.delenv("ANTHROPIC_AUTH_STORE_PATH", raising=False)
  mine = resolve_anthropic_auth_store_path(environ=environ, user_scope=1)
  primary = _enroll(mine, "henry-primary@example.com")
  sibling = _enroll(mine, "henry-sibling@example.com")
  _enroll(resolve_anthropic_auth_store_path(environ=environ, user_scope=2), "other@example.com")

  reset_at = time.time() + 4 * 3600
  failure = ProviderCredentialFailure(
    provider="anthropic",
    kind="rate_limit",
    status_code=429,
    reset_at=reset_at,
  )
  provider = AnthropicProvider()
  mine_bound = {
    "auth_mode": "oauth",
    "auth_token": primary,
    ANTHROPIC_USER_SCOPE_FIELD: "1",
    ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
    "credential_affinity_key": "affinity-henry",
    "credential_model_family": "sonnet",
  }

  selected = select_anthropic_credential_source(
    resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=environ, user_scope=1)
  )
  assert selected is not None and selected.token == primary
  def credential_of(token: str, user_scope: int) -> Any:
    credential = resolve_anthropic_credentials(
      {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=environ, user_scope=user_scope,
    ).by_token(token)
    assert credential is not None
    return credential

  assert provider.next_credential(mine_bound, failure) == _rotated_material(
    credential_of(sibling, 1), affinity_key="affinity-henry", model_family="sonnet",
  )
  assert provider.next_credential(
    {**mine_bound, "auth_token": sibling}, failure
  ) == _rotated_material(
    credential_of(_TOKEN_A, 1), affinity_key="affinity-henry", model_family="sonnet",
  )
  assert _blocked_until(primary, environ=environ, user_scope=1) == pytest.approx(reset_at, abs=2.0)

  # Another user's turn is served only their own private account and nothing
  # of user 1's, even though user 1's accounts are the ones no limiter is
  # holding. SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: user 2 is a
  # non-owner, so their stamp admits no operator seat.
  theirs = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: False}, environ=environ, user_scope=2)
  assert theirs.tokens == ("sk-ant-oat01-other@example.com",)
  assert _TOKEN_A not in theirs.tokens
  assert primary not in theirs.tokens and sibling not in theirs.tokens
  assert provider.next_credential(
    {
      "auth_mode": "oauth",
      "auth_token": "sk-ant-oat01-other@example.com",
      ANTHROPIC_USER_SCOPE_FIELD: "2",
      ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: False,
    },
    failure,
  ) is None


def test_autonomous_child_of_a_user_scoped_run_inherits_that_users_pool(
  monkeypatch: Any, tmp_path: Path
) -> None:
  """A child rotates inside the pool of the user whose run launched it.

  The child learns the pool from two things and nothing else: the launch
  environment projection (which carries the per-user data root) and the
  credential material on the stdin handoff (which names the user whose pool the
  bound credential came from). A child that lost the scope would rotate onto
  the org credential while its parent's user still had unspent accounts.
  """

  reset_at = time.time() + 4 * 3600
  gateway_environ = {
    "PATH": "/usr/bin",
    "HOME": str(tmp_path),
    "USER_DATA_DIR": str(tmp_path / "state"),
    "ANTHROPIC_AUTH_TOKEN": _TOKEN_A,
  }
  mine = resolve_anthropic_auth_store_path(environ=gateway_environ, user_scope=3)
  primary = _enroll(mine, "child-primary@example.com")
  sibling = _enroll(mine, "child-sibling@example.com")
  child_environ = _positive_autonomous_child_env(
    gateway_environ,
    provider="anthropic",
    profile="analyst",
    deliver=False,
  )

  selected = select_anthropic_credential_source(
    resolve_anthropic_credentials(environ=gateway_environ, user_scope=3),
  )
  assert selected is not None and selected.token == primary
  bound_token = selected.token

  handle = CredentialHandle(
    handle_id="handle-user-scoped-child",
    provider="anthropic",
    principal="service",
    tenant_id="hank-test",
    actor_id=None,
  )
  child_credential = read_autonomous_credential_handoff(
    expected_handle_id=handle.handle_id,
    expected_provider=handle.provider,
    expected_principal=handle.principal,
    expected_tenant_id=handle.tenant_id,
    expected_actor_id=handle.actor_id,
    stream=io.BytesIO(encode_autonomous_credential_handoff(
      MaterializedCredential(
        handle=handle,
        auth_config={
          "provider": "anthropic",
          "auth_mode": "oauth",
          "api_key": "",
          "auth_token": bound_token,
          "max_tokens": 512,
          ANTHROPIC_USER_SCOPE_FIELD: "3",
        },
      ),
    )),
  )

  for name in ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES:
    projected = child_environ.get(name)
    if projected is None:
      monkeypatch.delenv(name, raising=False)
    else:
      monkeypatch.setenv(name, projected)
  _set_retry_policy(monkeypatch, base_delay_seconds=0.0)

  provider = _SanitizingPooledProvider(limited_tokens=(primary,), reset_at=reset_at)
  event_log = EventLog()
  capability_execution = stub_bound_capability_execution(
      provider=provider,
      model="claude-pool-test",
      effort="none",
      auth_config=dict(child_credential.auth_config),
    )
  runner = AgentRunner(
    event_log=event_log,
    dispatcher=_make_dispatcher(event_log, capability_bind=capability_execution.bind),
    session_id="sess-user-scoped-child",
    capability_execution=capability_execution,
    user_id="3",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  assert provider.streamed_tokens == [primary, sibling]
  assert "error" not in [entry.event.get("type") for entry in event_log.entries]
  assert runner._auth_config["auth_token"] == sibling
  assert _blocked_until(primary, user_scope=3) == pytest.approx(reset_at, abs=2.0)


def test_rotated_credential_source_matches_prepared_provider_authentication(
  monkeypatch: Any, tmp_path: Path,
) -> None:
  for name in ANTHROPIC_CREDENTIAL_POOL_ENV_NAMES:
    monkeypatch.delenv(name, raising=False)
  monkeypatch.setenv("HOME", str(tmp_path))
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "state"))
  store_path = tmp_path / "oauth.json"
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(store_path))
  token_a = _enroll(store_path, "rotation-primary@example.com")
  token_b = _enroll(store_path, "rotation-sibling@example.com")

  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True})
  selected = select_anthropic_credential_source(sources)
  assert selected is not None and selected.token == token_a
  replacement = next(source for source in sources.credentials if source.token == token_b)
  config = {
    "auth_mode": "oauth",
    "auth_token": selected.token,
    "credential_source": selected.source_metadata(),
    ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True,
    "credential_affinity_key": "affinity-rotation",
    "credential_model_family": "opus",
  }
  provider = AnthropicProvider()
  refreshed = provider.next_credential(
    config,
    ProviderCredentialFailure(
      provider="anthropic",
      kind="rate_limit",
      status_code=429,
      reset_at=time.time() + 3600,
    ),
  )
  assert refreshed is not None
  assert refreshed["auth_token"] == token_b
  expected_source = {**replacement.source_metadata(), "automatic": True}
  assert refreshed["credential_source"] == expected_source
  assert refreshed["credential_source"] != selected.source_metadata()
  assert refreshed["credential_prepared"] is True
  assert refreshed["credential_affinity_key"] == "affinity-rotation"
  assert refreshed["credential_model_family"] == "opus"
  merged = merge_refreshed_auth_config(config, refreshed)
  assert merged["credential_source"] == expected_source
  assert merged["credential_prepared"] is True
  assert merged["credential_affinity_key"] == "affinity-rotation"
  assert merged["credential_model_family"] == "opus"

  async def prepare_request() -> None:
    client = provider.create_client(merged)
    try:
      request = httpx2.Request(
        "POST",
        "https://api.anthropic.com/v1/messages",
        headers={"Authorization": f"Bearer {token_a}"},
      )
      await client._prepare_request(request)
      assert request.headers["Authorization"] == f"Bearer {token_b}"
      assert request.headers["Authorization"] != f"Bearer {token_a}"
    finally:
      await client.close()

  _run(prepare_request())


@pytest.mark.parametrize(
  ("field", "value"),
  [("capability_id", "node.fork"), ("run_mode", "batch"), ("credential_principal", "user")],
)
def test_dispatcher_credential_rebind_preserves_execution_authority(
  field: str, value: str,
) -> None:
  runner = _make_runner()
  original = runner.capability_execution.bind
  incompatible = type(original).model_validate({**original.to_json(), field: value})

  with pytest.raises(ValueError, match="changes execution authority"):
    runner._dispatcher.replace_capability_bind(incompatible)

  dispatcher = runner._dispatcher
  assert isinstance(dispatcher, ToolDispatcher)
  assert dispatcher._capability_bind is original


def test_stream_loop_rotates_on_superseded_source_error_like_a_401(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  """Regression d: a typed superseded source error rotates through the resolver.

  The bound generation was retired at its owner mid-run. The stream loop
  recognizes the typed error as a credential failure and takes the same
  rotation path as a 401: the resolver names the next eligible generation and
  the run continues on it. A frozen generation bind would instead fail typed at
  materialization (materialize_frozen_bind), before any turn.
  """
  from hank_model_transport.providers.anthropic_oauth import AnthropicSourceError

  class _SupersededSourceProvider(_PooledAnthropicProvider):
    """A is live at turn start, retired before the retry rebuilds its client.

    The first `create_client(A)` succeeds and its turn raises a transient
    (non-credential) error, so the retry loop rebuilds the same config. By then
    A is retired at its owner, so the rebuild raises the typed source error —
    exactly the trigger the retry-loop guard exists for. The guard rotates to
    the live sibling B through the resolver.
    """

    def __init__(self, **kwargs: Any) -> None:
      super().__init__(**kwargs)
      self._client_builds = 0

    def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> Any:
      _ = timeout
      self._client_builds += 1
      if self._client_builds > 1 and str(config.get("auth_token") or "") == _TOKEN_A:
        raise AnthropicSourceError("superseded")
      return {"auth_token": str(config.get("auth_token") or "")}

    async def stream(self, client: Any, params: dict[str, Any]):
      token = str(client["auth_token"])
      self.streamed_tokens.append(token)
      if token == _TOKEN_A:
        raise RuntimeError("transient transport error")
      yield StreamEvent(type="message_start", input_tokens=10)
      yield StreamEvent(type="text_delta", text="rotated")
      yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "rotated"})
      yield StreamEvent(type="usage_update", output_tokens=2)
      yield StreamEvent(type="message_end", stop_reason="end_turn")

    def is_retryable_error(self, exc: Exception) -> bool:
      return str(exc) == "transient transport error" or super().is_retryable_error(exc)

  provider = _SupersededSourceProvider(limited_tokens=(), reset_at=time.time() + 3600)
  runner, event_log = _make_rotation_budget_runner(
    monkeypatch, tmp_path, provider, (_TOKEN_A, _TOKEN_B),
  )

  _run(runner.run(messages=[{"role": "user", "content": "hello"}]))

  assert provider.streamed_tokens == [_TOKEN_A, _TOKEN_B]
  events = [entry.event for entry in event_log.entries]
  assert len([event for event in events if event["type"] == "credential_refreshed"]) == 1
  assert not any(event["type"] == "error" for event in events)
  member_b = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}).by_token(_TOKEN_B)
  assert member_b is not None
  assert runner.capability_execution.bind.credential_ref == (
    member_b.source_metadata()["generation_ref"]
  )
  assert runner.capability_execution.auth_config["auth_token"] == _TOKEN_B


def test_frozen_generation_bind_fails_typed_with_no_sibling_fallback(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Regression d (frozen): a frozen generation bind never rotates to a sibling."""
  from model_authority.binding import CapabilityResolutionError
  from hank_model_transport.capability_execution import materialize_frozen_bind
  from hank_model_transport.providers.anthropic_oauth import register_anthropic_static_credential

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  frozen = register_anthropic_static_credential(
    "fixture-frozen-material", credential_kind="auth_token",
    source="request:test:frozen", user_scope=7,
  )
  assert frozen is not None
  generation_ref = frozen.generation_ref
  # The generation is retired at its owner (a replacement consent).
  register_anthropic_static_credential(
    "fixture-replacement-material", credential_kind="auth_token",
    source="request:test:frozen", user_scope=7,
  )
  execution = stub_bound_capability_execution(
    provider=_PooledAnthropicProvider(limited_tokens=(), reset_at=0.0),
    model="claude-pool-test", effort="none",
    credential_ref=generation_ref,
    auth_config={"auth_mode": "oauth", "auth_token": frozen.token, "max_tokens": 512},
  )
  resolver = execution.resolver
  assert resolver is not None
  bind = execution.bind
  with pytest.raises(CapabilityResolutionError) as refused:
    materialize_frozen_bind(
      resolver, bind, selection_lane="authored_primary", user_scope=7,
      base_config={"max_tokens": 512},
    )
  assert refused.value.code == "credential_unavailable"
