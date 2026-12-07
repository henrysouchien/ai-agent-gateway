from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterator
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

import pytest

from hank_model_transport.auth import ProviderCredentialFailure
from hank_model_transport.capability_execution import (
  CapabilityExecutionResolver, FallbackSkip, MaterializedCredential, ModelFallbackHop,
  materialize_frozen_bind,
)
from hank_model_transport.providers import ModelProvider
from hank_model_transport.providers.anthropic_oauth import resolve_anthropic_auth_store_path
from hank_model_transport.providers.api_key_store import upsert_api_key_record
from hank_model_transport.providers.credential_pool import (
  CredentialStoreError,
  PoolAccountCandidate,
  ProviderCredentialPool,
  STATIC_ORG_STORE_SPECS,
  UserScopeError,
  first_org_credential_source,
  get_provider_credential_pool,
  load_pool_accounts,
  normalize_user_scope,
  resolve_provider_store_paths,
  rotate_pool_candidate,
  rotate_provider_credential,
  scope_admits_operator_seats,
  seed_org_credential_stores,
  select_pool_candidate,
  remove_pool_account,
  upsert_pool_account,
)
from hank_model_transport.providers.google_antigravity import GoogleAntigravityProvider
from hank_model_transport.providers.google_antigravity_oauth import (
  resolve_antigravity_pool_candidates,
  save_antigravity_token_record,
)
from hank_model_transport.providers.kimi_code import KimiCodeProvider
from hank_model_transport.providers.kimi_code_oauth import (
  load_kimi_code_accounts,
  save_kimi_code_token_record,
)
from hank_model_transport.providers.muse import MuseResponsesProvider
from hank_model_transport.providers.muse_oauth import (
  _materialize_muse_candidate,
  resolve_muse_pool_candidates,
  save_muse_token_record,
)
from agent_workflow_contracts.models import SelectionProvenance
from model_authority.binding import CapabilityResolutionError, CredentialHandle, ModelSelectionIntent
from model_authority.selection import (
  CapabilityDefault, FallbackEntry, TierModelsDefault, TierSelectionPolicy, capture_selection_snapshot,
)
from gateway_test_support.capability_execution_test_support import (
  stub_bound_capability_execution, stub_capability_execution_resolver,
)


@pytest.mark.parametrize(
  ("filename", "material"),
  [("oauth.json", {"access_token": "legacy-token", "refresh_token": "legacy-refresh"}),
   ("credentials.json", {"api_key": "legacy-key"})],
)
def test_legacy_record_reads_as_account_and_migrates_without_loss(
  tmp_path: Path, filename: str, material: dict[str, str],
) -> None:
  store = tmp_path / filename
  legacy = {"email": "first@example.com", "source": "subscription", **material}
  store.write_text(json.dumps(legacy), encoding="utf-8")

  accounts = load_pool_accounts(store)
  assert accounts == [{**legacy, "identity": "first@example.com"}]

  upsert_pool_account(store, {"email": "second@example.com", **material})
  envelope = json.loads(store.read_text(encoding="utf-8"))
  assert envelope["version"] == 1
  assert len(envelope["accounts"]) == 2
  assert envelope["accounts"][0] == accounts[0]
  assert stat.S_IMODE(store.stat().st_mode) == 0o600

  upsert_pool_account(store, {"email": "first@example.com", **material, "source": "renewed"})
  updated = load_pool_accounts(store)
  assert len(updated) == 2
  assert [seat["identity"] for seat in updated] == ["first@example.com", "second@example.com"]
  assert updated[0]["source"] == "renewed"


def test_gemini_enrollment_preserves_seats_and_updates_matching_identity(tmp_path: Path) -> None:
  store = tmp_path / "google_antigravity" / "oauth.json"
  first = {"email": "first@example.com", "access_token": "token-first", "project_id": "project-first"}
  second = {"email": "second@example.com", "access_token": "token-second", "project_id": "project-second"}
  save_antigravity_token_record(store, first)
  save_antigravity_token_record(store, second)
  accounts = load_pool_accounts(store)
  assert [(seat["email"], seat["project_id"]) for seat in accounts] == [
    ("first@example.com", "project-first"), ("second@example.com", "project-second"),
  ]
  save_antigravity_token_record(store, {**first, "access_token": "token-first-renewed"})
  accounts = load_pool_accounts(store)
  assert len(accounts) == 2
  assert accounts[0]["access_token"] == "token-first-renewed"
  assert accounts[1]["access_token"] == "token-second"
  assert accounts[1]["project_id"] == "project-second"


def test_pool_mutations_do_not_self_deadlock_in_subprocess(tmp_path: Path) -> None:
  store = tmp_path / "oauth.json"
  package_root = Path(__file__).resolve().parents[1]
  env = dict(os.environ)
  env["PYTHONPATH"] = os.pathsep.join([str(package_root), env.get("PYTHONPATH", "")])
  script = """
import json
from pathlib import Path
import sys
from hank_model_transport.providers.credential_pool import upsert_pool_account, load_pool_accounts, remove_pool_account
path = Path(sys.argv[1])
upsert_pool_account(path, {"identity": "first", "access_token": "one"})
upsert_pool_account(path, {"identity": "second", "access_token": "two"})
assert len(load_pool_accounts(path)) == 2
assert remove_pool_account(path, "first")
assert [seat["identity"] for seat in load_pool_accounts(path)] == ["second"]
assert remove_pool_account(path, "second")
assert load_pool_accounts(path) == []
print(json.dumps({"accounts": load_pool_accounts(path), "exists": path.exists()}))
"""
  result = subprocess.run(
    [sys.executable, "-c", script, str(store)], env=env,
    capture_output=True, text=True, timeout=5, check=True,
  )
  assert json.loads(result.stdout) == {"accounts": [], "exists": False}


def _candidates() -> list[PoolAccountCandidate]:
  return [
    PoolAccountCandidate(
      provider="google_antigravity", key=identity,
      record={"identity": identity, "access_token": token, "project_id": project},
    )
    for identity, token, project in [
      ("first@example.com", "token-first", "project-first"),
      ("second@example.com", "token-second", "project-second"),
    ]
  ]

_OWNER_SCOPE = "1"
_OWNER_ROSTER = json.dumps([
  {"slug": "operator", "risk_user_id": 1, "role": "owner"},
])
_OWNER_ENVIRON = {"GATEWAY_USER_KEYS": _OWNER_ROSTER}


def _owner_kwargs() -> dict[str, Any]:
  return {"user_scope": _OWNER_SCOPE, "environ": _OWNER_ENVIRON}


def _payg_candidate() -> PoolAccountCandidate:
  return PoolAccountCandidate(
    provider="google_antigravity", key="payg",
    record={"identity": "payg", "api_key": "payg-key"},
    auth_mode="api", entitlement_kind="org_commercial",
  )


def _admit_owner(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv("HANK_USER_RUNTIME_CREDENTIALS_FILE", raising=False)
  monkeypatch.setenv("GATEWAY_USER_KEYS", _OWNER_ROSTER)


def test_pool_parks_accounts_until_cooldown_and_never_shortens_block() -> None:
  pool = ProviderCredentialPool()
  pool.block("first", until=150)
  pool.block("first", until=120)
  assert pool.blocked_until("first") == 150
  assert pool.blocked_until("unknown") == 0
  assert pool.first_unblocked(["first", "second"], now=100) == "second"
  pool.block("second", until=160)
  assert pool.first_unblocked(["first", "second"], now=100) == ""
  assert pool.first_unblocked(["first", "second"], now=150) == "first"
  pool.clear()
  assert pool.first_unblocked(["first", "second"], now=100) == "first"



def test_pool_demote_order_re_demote_block_clears_demotion_and_thread_safety() -> None:
  import concurrent.futures

  first, second = _candidates()
  third = PoolAccountCandidate(
    provider="google_antigravity",
    key="third@example.com",
    record={"email": "third@example.com", "access_token": "token-third", "project_id": "project-third"},
  )
  pool = ProviderCredentialPool()
  pool.demote(first.key)
  pool.demote(second.key)
  assert [c.key for c in pool.order_candidates([first, second, third])] == [
    third.key, first.key, second.key,
  ]
  # Re-demoting moves `first` to the end of the demoted tail.
  pool.demote(first.key)
  assert [c.key for c in pool.order_candidates([first, second, third])] == [
    third.key, second.key, first.key,
  ]
  # A provider-declared reset block clears demotion so post-expiry order is restored.
  pool.block(second.key, until=200)
  assert pool.is_demoted(second.key) is False
  assert [c.key for c in pool.order_candidates([first, second, third])] == [
    second.key, third.key, first.key,
  ]
  # Concurrent demote() calls on the same key never raise ValueError or duplicate entries.
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(lambda _: pool.demote(first.key), range(64)))
  assert [c.key for c in pool.order_candidates([first, second, third])].count(first.key) == 1

def test_select_and_rotate_keep_token_and_project_of_unblocked_seat() -> None:
  first, second = _candidates()
  pool = ProviderCredentialPool()
  assert select_pool_candidate(
    [first, second], pool=pool, now=100, **_owner_kwargs(),
  ) is first
  selected = rotate_pool_candidate(
    [first, second], current_key=first.token, until=200, pool=pool, now=100,
    **_owner_kwargs(),
  )
  assert selected is not None
  assert selected is second
  assert selected.record["project_id"] == "project-second"
  assert pool.blocked_until(first.key) == 200
  assert select_pool_candidate(
    [first, second], pool=pool, now=100, **_owner_kwargs(),
  ) is second
  assert rotate_pool_candidate(
    [first, second], current_key=second.account_identity, until=200, pool=pool, now=100,
    **_owner_kwargs(),
  ) is None
  assert select_pool_candidate(
    [first, second], pool=pool, now=200, **_owner_kwargs(),
  ) is first


def test_selection_refresh_failure_skips_first_and_serves_second() -> None:
  first, second = _candidates()
  pool = ProviderCredentialPool()
  refreshed: list[str] = []

  def refresh(candidate: PoolAccountCandidate) -> PoolAccountCandidate:
    refreshed.append(candidate.key)
    if candidate is first:
      raise RuntimeError("refresh revoked")
    return candidate

  selected = select_pool_candidate(
    [first, second], pool=pool, refresh_fn=refresh, now=100, **_owner_kwargs(),
  )
  assert selected is not None
  assert selected is second
  assert refreshed == [first.key, second.key]
  assert selected.record["project_id"] == "project-second"


def test_rotation_refresh_failure_skips_sibling_and_serves_next() -> None:
  first, second = _candidates()
  third = PoolAccountCandidate(
    provider="google_antigravity", key="third@example.com",
    record={"identity": "third@example.com", "access_token": "token-third", "project_id": "project-third"},
  )
  pool = ProviderCredentialPool()

  def refresh(candidate: PoolAccountCandidate) -> PoolAccountCandidate:
    if candidate is second:
      raise RuntimeError("refresh revoked")
    return candidate

  selected = rotate_pool_candidate(
    [first, second, third], current_key=first.key, until=200,
    pool=pool, refresh_fn=refresh, now=100, **_owner_kwargs(),
  )
  assert selected is third
  assert pool.blocked_until(first.key) == 200


def test_owner_scope_selects_the_operator_seat() -> None:
  first, _second = _candidates()
  selected = select_pool_candidate(
    [first], pool=ProviderCredentialPool(), now=100, **_owner_kwargs(),
  )
  assert selected is not None
  assert selected.token == "token-first"


def test_non_owner_and_unscoped_select_skip_operator_seats() -> None:
  first, second = _candidates()
  payg = _payg_candidate()
  pool = ProviderCredentialPool()
  invite = {"GATEWAY_USER_KEYS": json.dumps([
    {"slug": "operator", "risk_user_id": 1, "role": "owner"},
    {"slug": "invite", "risk_user_id": 2, "role": "invite"},
  ])}
  for scope, environ in (("2", invite), (None, _OWNER_ENVIRON), ("", _OWNER_ENVIRON)):
    selected = select_pool_candidate(
      [first, second, payg], pool=pool, now=100, user_scope=scope, environ=environ,
    )
    assert selected is not None
    assert selected.token == "payg-key"
    assert select_pool_candidate(
      [first, second], pool=pool, now=100, user_scope=scope, environ=environ,
    ) is None


def test_non_owner_all_blocked_fallback_never_returns_a_seat() -> None:
  first, _second = _candidates()
  payg = _payg_candidate()
  pool = ProviderCredentialPool()
  pool.block(first.key, until=500)
  pool.block(payg.key, until=500)
  selected = select_pool_candidate(
    [first, payg], pool=pool, now=100, user_scope="2", environ=_OWNER_ENVIRON,
  )
  assert selected is not None
  assert selected.token == "payg-key"
  assert select_pool_candidate(
    [first], pool=pool, now=100, user_scope="2", environ=_OWNER_ENVIRON,
  ) is None


def test_rotate_cannot_land_on_a_seat_for_a_non_owner() -> None:
  first, second = _candidates()
  payg = _payg_candidate()
  pool = ProviderCredentialPool()
  assert rotate_pool_candidate(
    [payg, first, second], current_key=payg.token, until=200, pool=pool, now=100,
    user_scope="2", environ=_OWNER_ENVIRON,
  ) is None
  assert rotate_pool_candidate(
    [first, second], current_key=first.token, until=200,
    pool=ProviderCredentialPool(), now=100, user_scope="2", environ=_OWNER_ENVIRON,
  ) is None


def test_api_key_only_selection_ignores_a_malformed_roster() -> None:
  payg = _payg_candidate()
  selected = select_pool_candidate(
    [payg],
    pool=ProviderCredentialPool(),
    now=100,
    user_scope="13",
    environ={"GATEWAY_USER_KEYS": "{not-json"},
  )
  assert selected is not None
  assert selected is payg
  assert selected.token == "payg-key"


@pytest.fixture
def gemini_pool(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> Iterator[tuple[ProviderCredentialPool, Path]]:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  _admit_owner(monkeypatch)
  for name in (
    "GOOGLE_ANTIGRAVITY_AUTH_STORE_PATH", "GOOGLE_ANTIGRAVITY_AUTH_TOKEN",
    "GOOGLE_ANTIGRAVITY_PROJECT_ID", "GEMINI_AUTH_TOKEN", "GOOGLE_AUTH_TOKEN",
  ):
    monkeypatch.delenv(name, raising=False)
  pool = get_provider_credential_pool("google_antigravity")
  pool.clear()
  store = tmp_path / "google_antigravity" / "oauth.json"
  for candidate in _candidates():
    save_antigravity_token_record(store, candidate.record)
  try:
    yield pool, store
  finally:
    pool.clear()


@pytest.fixture
def muse_pool(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> Iterator[tuple[ProviderCredentialPool, Path]]:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  for name in (
    "MUSE_AUTH_STORE_PATH", "MUSE_API_KEY_STORE_PATH", "MUSE_API_KEY", "META_API_KEY",
  ):
    monkeypatch.delenv(name, raising=False)
  pool = get_provider_credential_pool("muse")
  pool.clear()
  store = tmp_path / "users" / "42" / "muse" / "credentials.json"
  save_muse_token_record(store, {
    "identity": "subscription@example.com",
    "api_key": "muse-subscription-key",
    "source": "subscription",
  })
  try:
    yield pool, store
  finally:
    pool.clear()


def _gemini_upstream_model() -> str:
  from model_authority.current import INITIAL_MODEL_REGISTRY

  entry = next(
    entry
    for entry in INITIAL_MODEL_REGISTRY.models.values()
    if entry.provider == "google_antigravity"
  )
  return entry.upstream_model


def _gemini_config(store: Path) -> dict[str, Any]:
  return {
    "provider": "google_antigravity", "auth_mode": "oauth", "auth_token": "token-first",
    "api_key": "", "project_id": "project-first", "account_identity": "first@example.com",
    "auth_store_path": str(store), "max_tokens": 4096,
    "auth_user_scope": _OWNER_SCOPE,
  }


@pytest.mark.parametrize("failure_kind", ["rate_limit", "quota"])
def test_gemini_usage_limit_rotates_with_second_seats_project(
  gemini_pool: tuple[ProviderCredentialPool, Path], failure_kind: str,
) -> None:
  pool, store = gemini_pool
  reset_at = time.time() + 600
  rotated = rotate_provider_credential(
    "google_antigravity", _gemini_config(store), failure_kind=failure_kind, reset_at=reset_at,
  )
  assert rotated is not None
  assert rotated["auth_token"] == "token-second"
  assert rotated["project_id"] == "project-second"
  assert rotated["account_identity"] == "second@example.com"
  assert pool.blocked_until("first@example.com") == reset_at


def test_rebind_unparked_account_moves_to_second_gemini_seat(gemini_pool) -> None:
  pool, store = gemini_pool
  execution = stub_bound_capability_execution(
    provider=GoogleAntigravityProvider(), model=_gemini_upstream_model(), effort="high",
    auth_config=_gemini_config(store),
  )
  pool.block("first@example.com", until=time.time() + 600)
  rebound = CapabilityExecutionResolver._rebind_unparked_account(execution)
  assert rebound is not None
  assert rebound.auth_config["auth_token"] == "token-second"
  assert rebound.auth_config["project_id"] == "project-second"
  assert rebound.auth_config["account_identity"] == "second@example.com"
  assert rebound.bind.model_key == execution.bind.model_key
  assert rebound.bind.credential_principal == execution.bind.credential_principal


def test_rebind_unparked_account_does_not_serve_fully_parked_gemini_pool(gemini_pool) -> None:
  pool, store = gemini_pool
  execution = stub_bound_capability_execution(
    provider=GoogleAntigravityProvider(), model=_gemini_upstream_model(), effort="high",
    auth_config=_gemini_config(store),
  )
  candidates, _ = resolve_antigravity_pool_candidates(execution.auth_config)
  assert len(candidates) == 2
  for candidate in candidates:
    pool.block(candidate.key, until=time.time() + 600)
  assert CapabilityExecutionResolver._rebind_unparked_account(execution) is None


def test_model_fallback_records_fully_parked_gemini_provider_and_serves_next(gemini_pool) -> None:
  pool, store = gemini_pool
  gemini_model = _gemini_upstream_model()
  resolver = stub_capability_execution_resolver(
    default_provider="openai", default_model="gpt-primary", default_effort="none",
    extra_models=(("google_antigravity", gemini_model), ("openai", "gpt-backup")),
  )
  models = resolver.registry.models
  primary_key = next(key for key, entry in models.items() if entry.upstream_model == "gpt-primary")
  gemini_key = next(key for key, entry in models.items() if entry.upstream_model == gemini_model)
  backup_key = next(key for key, entry in models.items() if entry.upstream_model == "gpt-backup")
  old_materializer = resolver.credential_materializer

  def materialize(handle: CredentialHandle) -> MaterializedCredential:
    if handle.provider == "google_antigravity":
      return MaterializedCredential(handle=handle, auth_config=_gemini_config(store))
    return old_materializer(handle)

  slot = resolver.selection_policy.capabilities["session.driver"]
  policy = replace(
    resolver.selection_policy,
    capabilities={
      **resolver.selection_policy.capabilities,
      "session.driver": replace(slot, default=CapabilityDefault(kind="tier", tier="deep")),
    },
    tiers={
      "deep": TierSelectionPolicy(
        default=TierModelsDefault((primary_key,), "none"),
        allowed_model_keys=frozenset({primary_key, gemini_key, backup_key}),
        fallback=(FallbackEntry(model=gemini_key), FallbackEntry(model=backup_key)),
      ),
    },
  )
  resolver = replace(resolver, selection_policy=policy, credential_materializer=materialize)
  primary = resolver.resolve("session.driver")
  for candidate in _candidates():
    pool.block(candidate.key, until=time.time() + 600)

  hop = CapabilityExecutionResolver.rebind_model_fallback(
    primary, capture_selection_snapshot(policy),
    selection_provenance=SelectionProvenance(role=None, role_source=None, effort_source=None, preset=None),
    history_fits=lambda _execution: True,
  )
  assert hop is not None
  assert hop.execution.bind.model_key == backup_key
  assert [(skip.model_key, skip.code) for skip in hop.skipped] == [(gemini_key, "credential_pool_parked")]


@pytest.mark.parametrize(
  ("channel", "expect_gemini"),
  [("web", False), ("excel", True), (None, True)],
)
def test_hosted_external_fallback_never_hops_onto_a_subscription_route(
  gemini_pool, channel: str | None, expect_gemini: bool,
) -> None:
  """A web (hosted_external) turn skips the Antigravity subscription route as
  `placement_ineligible` and serves the next commercial entry; a local
  channel still hops onto it."""
  _pool, store = gemini_pool
  gemini_model = _gemini_upstream_model()
  resolver = stub_capability_execution_resolver(
    default_provider="openai", default_model="gpt-primary", default_effort="none",
    extra_models=(("google_antigravity", gemini_model), ("openai", "gpt-backup")),
  )
  models = resolver.registry.models
  primary_key = next(key for key, entry in models.items() if entry.upstream_model == "gpt-primary")
  gemini_key = next(key for key, entry in models.items() if entry.upstream_model == gemini_model)
  backup_key = next(key for key, entry in models.items() if entry.upstream_model == "gpt-backup")
  registry = replace(resolver.registry, models={
    **models, gemini_key: replace(models[gemini_key], route="google.antigravity"),
  })
  old_materializer = resolver.credential_materializer

  def materialize(handle: CredentialHandle) -> MaterializedCredential:
    if handle.provider == "google_antigravity":
      return MaterializedCredential(handle=handle, auth_config=_gemini_config(store))
    return old_materializer(handle)

  slot = resolver.selection_policy.capabilities["session.driver"]
  policy = replace(
    resolver.selection_policy,
    capabilities={
      **resolver.selection_policy.capabilities,
      "session.driver": replace(slot, default=CapabilityDefault(kind="tier", tier="deep")),
    },
    tiers={
      "deep": TierSelectionPolicy(
        default=TierModelsDefault((primary_key,), "none"),
        allowed_model_keys=frozenset({primary_key, gemini_key, backup_key}),
        fallback=(FallbackEntry(model=gemini_key), FallbackEntry(model=backup_key)),
      ),
    },
  )
  resolver = replace(
    resolver, registry=registry, selection_policy=policy,
    credential_materializer=materialize, trusted_channel=channel,
  )
  primary = resolver.resolve("session.driver")

  hop = CapabilityExecutionResolver.rebind_model_fallback(
    primary, capture_selection_snapshot(policy),
    selection_provenance=SelectionProvenance(role=None, role_source=None, effort_source=None, preset=None),
    history_fits=lambda _execution: True,
  )
  assert hop is not None
  if expect_gemini:
    assert hop.execution.bind.model_key == gemini_key
    assert hop.skipped == ()
  else:
    assert hop.execution.bind.model_key == backup_key
    assert [(skip.model_key, skip.code) for skip in hop.skipped] == [
      (gemini_key, "placement_ineligible"),
    ]


@pytest.mark.parametrize(
  ("channel", "include_org_key", "park_org_key", "expected_skip"),
  [
    pytest.param("web", True, False, None, id="web-selects-org-after-user-subscription"),
    pytest.param("web", False, False, "placement_ineligible", id="web-subscription-only"),
    pytest.param("excel", False, False, None, id="excel-subscription-only"),
    pytest.param("web", True, True, "credential_pool_parked", id="web-eligible-org-key-parked"),
  ],
)
def test_fallback_hop_placement_follows_the_bound_credentials_entitlement(
  muse_pool: tuple[ProviderCredentialPool, Path],
  monkeypatch: pytest.MonkeyPatch,
  channel: str,
  include_org_key: bool,
  park_org_key: bool,
  expected_skip: str | None,
) -> None:
  """The real Muse pool selects a placement-eligible member before binding a hop."""
  pool, store = muse_pool
  if include_org_key:
    monkeypatch.setenv("MUSE_API_KEY", "muse-org-key")
  config = {"provider": "muse", "auth_user_scope": "42"}
  candidates, refresh_fn = resolve_muse_pool_candidates(config)
  assert refresh_fn is None
  assert all(isinstance(candidate, PoolAccountCandidate) for candidate in candidates)
  assert [
    (
      candidate.token, candidate.auth_mode, candidate.auth_mechanism,
      candidate.entitlement_kind, candidate.is_user_store, candidate.store_path,
    )
    for candidate in candidates
  ] == [
    ("muse-subscription-key", "oauth", "api_key", "consumer_subscription", True, store),
    *(
      [("muse-org-key", "api", "api_key", "org_commercial", False, None)]
      if include_org_key else []
    ),
  ]
  subscription = candidates[0]
  assert subscription.account_identity == "subscription@example.com"
  assert pool.blocked_until(subscription.key) == 0
  if include_org_key:
    org = candidates[1]
    assert org.account_identity.startswith("env:MUSE_API_KEY:")
    if park_org_key:
      pool.block(org.key, until=time.time() + 600)

  # Start with the user subscription even on web: the hop must reselect from
  # the real pool, rather than reject the initially materialized entitlement.
  initial_config = _materialize_muse_candidate(subscription, config)
  assert initial_config["api_key"] == "muse-subscription-key"
  assert initial_config["auth_user_scope"] == "42"
  from model_authority.current import INITIAL_MODEL_REGISTRY

  muse_model = next(
    entry.upstream_model for entry in INITIAL_MODEL_REGISTRY.models.values()
    if entry.provider == "muse"
  )
  resolver = stub_capability_execution_resolver(
    default_provider="openai", default_model="gpt-primary", default_effort="none",
    extra_models=(("muse", muse_model), ("openai", "gpt-backup")),
  )
  models = resolver.registry.models
  primary_key = next(key for key, entry in models.items() if entry.upstream_model == "gpt-primary")
  muse_key = next(key for key, entry in models.items() if entry.upstream_model == muse_model)
  backup_key = next(key for key, entry in models.items() if entry.upstream_model == "gpt-backup")
  registry = replace(resolver.registry, models={
    **models, muse_key: replace(models[muse_key], adapter="muse.responses", route="muse.api"),
  })
  old_materializer = resolver.credential_materializer
  old_adapter_resolver = resolver.adapter_resolver
  muse_provider = MuseResponsesProvider()

  def materialize(handle: CredentialHandle) -> MaterializedCredential:
    if handle.provider != "muse":
      return old_materializer(handle)
    return MaterializedCredential(handle=handle, auth_config=initial_config)

  def adapter_resolver(adapter: str) -> ModelProvider:
    if adapter == registry.models[muse_key].adapter:
      return muse_provider
    return old_adapter_resolver(adapter)

  slot = resolver.selection_policy.capabilities["session.driver"]
  policy = replace(
    resolver.selection_policy,
    capabilities={
      **resolver.selection_policy.capabilities,
      "session.driver": replace(slot, default=CapabilityDefault(kind="tier", tier="deep")),
    },
    tiers={
      "deep": TierSelectionPolicy(
        default=TierModelsDefault((primary_key,), "none"),
        allowed_model_keys=frozenset({primary_key, muse_key, backup_key}),
        fallback=(FallbackEntry(model=muse_key, effort="high"), FallbackEntry(model=backup_key)),
      ),
    },
  )
  resolver = replace(
    resolver, registry=registry, selection_policy=policy,
    credential_materializer=materialize, adapter_resolver=adapter_resolver,
    trusted_channel=channel,
  )
  primary = resolver.resolve("session.driver")

  hop = CapabilityExecutionResolver.rebind_model_fallback(
    primary, capture_selection_snapshot(policy),
    selection_provenance=SelectionProvenance(role=None, role_source=None, effort_source=None, preset=None),
    history_fits=lambda _execution: True,
  )
  assert hop is not None
  assert hop.primary_model_key == primary_key
  if expected_skip is None:
    selected = candidates[1] if channel == "web" else subscription
    assert hop.execution.bind.model_key == muse_key
    assert hop.execution.bind.route == "muse.api"
    assert hop.execution.auth_config["api_key"] == selected.token
    assert hop.execution.auth_config["account_identity"] == selected.account_identity
    assert hop.execution.auth_config["auth_mode"] == selected.auth_mode
    assert hop.execution.auth_config["auth_mechanism"] == selected.auth_mechanism
    assert hop.execution.auth_config["entitlement_kind"] == selected.entitlement_kind
    assert hop.execution.auth_config["auth_user_scope"] == "42"
    assert hop.skipped == ()
  else:
    assert hop.execution.bind.model_key == backup_key
    assert hop.execution.auth_config["api_key"] == "test-secret"
    assert [(skip.model_key, skip.code) for skip in hop.skipped] == [
      (muse_key, expected_skip),
    ]


@pytest.fixture
def kimi_metered_pool(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> Iterator[tuple[ProviderCredentialPool, Path]]:
  """User 42's Kimi pool holding one metered API key; tests add an OAuth seat."""
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  for name in (
    "KIMI_CODE_AUTH_TOKEN", "KIMI_CODE_API_KEY", "KIMI_API_KEY",
    "KIMI_CODE_AUTH_STORE_PATH", "KIMI_AUTH_STORE_PATH", "KIMI_CODE_API_KEY_STORE_PATH",
  ):
    monkeypatch.delenv(name, raising=False)
  pool = get_provider_credential_pool("kimi_code")
  pool.clear()
  user_store = tmp_path / "users" / "42" / "kimi_code"
  upsert_api_key_record(
    user_store / "credentials.json", {"identity": "metered", "api_key": "sk-kimi-metered"},
    family="kimi_code",
  )
  try:
    yield pool, user_store
  finally:
    pool.clear()


def _enroll_kimi_seat(user_store: Path) -> dict[str, Any]:
  save_kimi_code_token_record(user_store / "oauth.json", {
    "email": "seat@example.com",
    "access_token": "kimi-seat-token",
    "refresh_token": "kimi-seat-refresh",
    "expires_at": time.time() + 3600,
    "source": "subscription",
  })
  return load_kimi_code_accounts(user_store / "oauth.json")[0]


def _kimi_resolver(
  user_store: Path, *, with_backup: bool = True,
) -> tuple[CapabilityExecutionResolver, str, str]:
  """A `deep` chain from a primary onto `kimi_code` (then a backup).

  The Kimi credential every bind materializes is the metered key, as a named
  selection's materializer picks it when no OAuth seat serves.
  """
  resolver = stub_capability_execution_resolver(
    default_provider="openai", default_model="gpt-primary", default_effort="none",
    extra_models=(("kimi_code", "kimi-k3"), ("openai", "gpt-backup")),
  )
  models = resolver.registry.models
  primary_key = next(key for key, entry in models.items() if entry.upstream_model == "gpt-primary")
  kimi_key = next(key for key, entry in models.items() if entry.upstream_model == "kimi-k3")
  backup_key = next(key for key, entry in models.items() if entry.upstream_model == "gpt-backup")
  old_materializer = resolver.credential_materializer
  metered_config = {
    "provider": "kimi_code", "auth_mode": "api", "api_key": "sk-kimi-metered", "auth_token": "",
    "account_identity": "metered", "api_key_store_path": str(user_store / "credentials.json"),
    "auth_user_scope": "42",
  }

  def materialize(handle: CredentialHandle) -> MaterializedCredential:
    if handle.provider == "kimi_code":
      return MaterializedCredential(handle=handle, auth_config=metered_config)
    return old_materializer(handle)

  slot = resolver.selection_policy.capabilities["session.driver"]
  fallback = (FallbackEntry(model=kimi_key),) + ((FallbackEntry(model=backup_key),) if with_backup else ())
  policy = replace(
    resolver.selection_policy,
    capabilities={
      **resolver.selection_policy.capabilities,
      "session.driver": replace(slot, default=CapabilityDefault(kind="tier", tier="deep")),
      # Compaction inherits the turn's model, as the shipped policy declares.
      "session.compact": replace(
        resolver.selection_policy.capabilities["session.compact"],
        default=CapabilityDefault(kind="inherit_parent"),
      ),
    },
    tiers={
      "deep": TierSelectionPolicy(
        default=TierModelsDefault((primary_key,), "none"),
        allowed_model_keys=frozenset({primary_key, kimi_key, backup_key}),
        fallback=fallback,
      ),
    },
  )
  return (
    replace(resolver, selection_policy=policy, credential_materializer=materialize),
    kimi_key,
    backup_key,
  )


def _kimi_fallback_hop(
  user_store: Path, *, with_backup: bool = True, skipped_out: list[FallbackSkip] | None = None,
) -> tuple[ModelFallbackHop | None, str, str]:
  """Hop from the primary onto `kimi_code` in `_kimi_resolver`'s chain."""
  resolver, kimi_key, backup_key = _kimi_resolver(user_store, with_backup=with_backup)
  hop = CapabilityExecutionResolver.rebind_model_fallback(
    resolver.resolve("session.driver"), capture_selection_snapshot(resolver.selection_policy),
    selection_provenance=SelectionProvenance(role=None, role_source=None, effort_source=None, preset=None),
    history_fits=lambda _execution: True,
    skipped_out=skipped_out,
  )
  return hop, kimi_key, backup_key


def test_kimi_fallback_hop_binds_the_oauth_seat_and_its_rotations_stay_off_the_metered_key(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """C1 06a4b3ba: a hop admits Kimi OAuth/plan seats only, for its rotations too."""
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)

  hop, kimi_key, _backup_key = _kimi_fallback_hop(user_store)

  assert hop is not None
  assert hop.execution.bind.model_key == kimi_key
  config = dict(hop.execution.auth_config)
  assert (config["auth_mode"], config["auth_token"], config["api_key"]) == (
    "oauth", "kimi-seat-token", "",
  )
  failure = ProviderCredentialFailure(
    provider="kimi_code", kind="rate_limit", status_code=429, reset_at=time.time() + 600,
  )
  assert KimiCodeProvider().next_credential(config, failure) is None


def test_kimi_fallback_hop_skips_a_parked_seat_instead_of_reaching_the_metered_key(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  pool, user_store = kimi_metered_pool
  seat = _enroll_kimi_seat(user_store)
  pool.block(seat["identity"], until=time.time() + 600)

  hop, kimi_key, backup_key = _kimi_fallback_hop(user_store)

  assert hop is not None
  assert hop.execution.bind.model_key == backup_key
  assert [(skip.model_key, skip.code) for skip in hop.skipped] == [
    (kimi_key, "credential_pool_parked"),
  ]


@pytest.mark.parametrize("with_backup", [True, False], ids=["backup-serves", "chain-exhausted"])
def test_kimi_fallback_hop_with_only_a_metered_key_refuses_typed(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path], with_backup: bool,
) -> None:
  _pool, user_store = kimi_metered_pool
  skipped_out: list[FallbackSkip] = []

  hop, kimi_key, backup_key = _kimi_fallback_hop(
    user_store, with_backup=with_backup, skipped_out=skipped_out,
  )

  expected = [(kimi_key, "metered_credential_not_selected")]
  if with_backup:
    assert hop is not None
    assert hop.execution.bind.model_key == backup_key
    assert [(skip.model_key, skip.code) for skip in hop.skipped] == expected
  else:
    assert hop is None
    assert [(skip.model_key, skip.code) for skip in skipped_out] == expected


def test_a_child_inheriting_a_kimi_fallback_hop_stays_on_its_oauth_seat(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """The child inherits the hop's spending decision; rematerializing it regains no metered key."""
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)
  hop, kimi_key, _backup_key = _kimi_fallback_hop(user_store)
  assert hop is not None and hop.execution.resolver is not None

  child = hop.execution.resolver.resolve("session.compact", parent_bind=hop.execution.bind)

  assert (child.bind.model_key, child.bind.selection_source) == (kimi_key, "parent_binding")
  assert (child.auth_config["auth_mode"], child.auth_config["auth_token"], child.auth_config["api_key"]) == (
    "oauth", "kimi-seat-token", "",
  )


def test_a_child_inheriting_a_kimi_fallback_hop_refuses_typed_when_no_seat_serves(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  pool, user_store = kimi_metered_pool
  seat = _enroll_kimi_seat(user_store)
  hop, _kimi_key, _backup_key = _kimi_fallback_hop(user_store)
  assert hop is not None and hop.execution.resolver is not None
  pool.block(seat["identity"], until=time.time() + 600)

  with pytest.raises(CapabilityResolutionError) as refused:
    hop.execution.resolver.resolve("session.compact", parent_bind=hop.execution.bind)

  assert refused.value.code == "credential_unavailable"


def test_a_named_kimi_selection_beside_a_hop_keeps_its_metered_key(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """Only an inherited bind carries the hop's decision; an explicit pick is outside the ruling."""
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)
  hop, kimi_key, _backup_key = _kimi_fallback_hop(user_store)
  assert hop is not None and hop.execution.resolver is not None

  named = hop.execution.resolver.resolve(
    "session.driver",
    explicit_intent=ModelSelectionIntent(model_key=kimi_key, effort=None, source="explicit_user"),
  )

  assert (named.bind.model_key, named.bind.selection_source) == (kimi_key, "explicit_user")
  assert (named.auth_config["auth_mode"], named.auth_config["api_key"]) == ("api", "sk-kimi-metered")


def test_a_child_of_a_named_kimi_pick_beside_a_hop_keeps_the_metered_key(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """A named pick's descendants inherit its choice; the hop's siblings stay plan-only."""
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)
  hop, kimi_key, _backup_key = _kimi_fallback_hop(user_store)
  assert hop is not None and hop.execution.resolver is not None
  named = hop.execution.resolver.resolve(
    "session.driver",
    explicit_intent=ModelSelectionIntent(model_key=kimi_key, effort=None, source="explicit_user"),
  )
  assert named.resolver is not None

  named_child = named.resolver.resolve("session.compact", parent_bind=named.bind)
  hop_child = hop.execution.resolver.resolve("session.compact", parent_bind=hop.execution.bind)

  assert (named_child.bind.selection_source, named_child.auth_config["auth_mode"]) == (
    "parent_binding", "api",
  )
  assert named_child.auth_config["api_key"] == "sk-kimi-metered"
  assert (hop_child.auth_config["auth_mode"], hop_child.auth_config["auth_token"]) == (
    "oauth", "kimi-seat-token",
  )


def test_a_revived_child_inheriting_kimi_with_no_recorded_lane_stays_plan_only(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """C1 ee450375: a record from before the lane revives as unknown, plan seats only.

  The parent here even picked Kimi explicitly, and the restoring session holds
  that explicit lane, but nothing persisted with the child says so. The
  explicit parent's own durable bind keeps its metered key.
  """
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)
  resolver, kimi_key, _backup_key = _kimi_resolver(user_store)
  parent = resolver.resolve(
    "session.driver",
    explicit_intent=ModelSelectionIntent(model_key=kimi_key, effort=None, source="explicit_user"),
  )
  assert parent.resolver is not None
  child = parent.resolver.select_bind("session.compact", parent_bind=parent.bind)
  assert (child.model_key, child.selection_source) == (kimi_key, "parent_binding")

  revived_parent = materialize_frozen_bind(
    resolver, parent.bind, selection_lane=None, user_scope="42", base_config={},
  )
  revived_child = materialize_frozen_bind(
    parent.resolver, child, selection_lane=None, user_scope="42", base_config={},
  )

  assert (revived_parent.auth_config["auth_mode"], revived_parent.auth_config["api_key"]) == (
    "api", "sk-kimi-metered",
  )
  assert (
    revived_child.auth_config["auth_mode"],
    revived_child.auth_config["auth_token"],
    revived_child.auth_config["api_key"],
  ) == ("oauth", "kimi-seat-token", "")


def test_the_resolver_names_each_selected_binds_lane_and_a_child_carries_its_parents(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """Admission's lane: authored primary, explicit pick, hop, and the parent's for a child."""
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)
  hop, kimi_key, _backup_key = _kimi_fallback_hop(user_store)
  assert hop is not None and hop.execution.resolver is not None
  resolver = hop.execution.resolver
  authored = resolver.select_bind("session.driver")
  named = resolver.resolve(
    "session.driver",
    explicit_intent=ModelSelectionIntent(model_key=kimi_key, effort=None, source="explicit_user"),
  )
  assert named.resolver is not None
  hop_child = resolver.select_bind("session.compact", parent_bind=hop.execution.bind)
  named_child = named.resolver.select_bind("session.compact", parent_bind=named.bind)
  restarted, _kimi_key, _backup = _kimi_resolver(user_store)

  assert resolver.selection_lane(authored) == "authored_primary"
  assert resolver.selection_lane(named.bind) == "explicit_selection"
  assert resolver.selection_lane(hop_child) == "fallback_hop"
  assert named.resolver.selection_lane(named_child) == "explicit_selection"
  # A resolver that holds no parent execution cannot name an inherited lane.
  assert restarted.selection_lane(hop_child) is None


def test_a_persisted_fallback_hop_child_revives_plan_only_through_its_lane(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """The persisted lane, not the restoring session, decides a revived hop child's pool."""
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)
  hop, kimi_key, _backup_key = _kimi_fallback_hop(user_store)
  assert hop is not None and hop.execution.resolver is not None
  child = hop.execution.resolver.select_bind("session.compact", parent_bind=hop.execution.bind)
  lane = hop.execution.resolver.selection_lane(child)
  # The restarting session itself runs an explicit Kimi pick, metered key and all.
  restarted, _kimi_key, _backup = _kimi_resolver(user_store)
  restoring = restarted.resolve(
    "session.driver",
    explicit_intent=ModelSelectionIntent(model_key=kimi_key, effort=None, source="explicit_user"),
  )
  assert restoring.resolver is not None
  assert restoring.auth_config["api_key"] == "sk-kimi-metered"

  revived = materialize_frozen_bind(
    restoring.resolver, child, selection_lane=lane, user_scope="42", base_config={},
  )

  assert lane == "fallback_hop"
  assert (revived.auth_config["auth_mode"], revived.auth_config["auth_token"], revived.auth_config["api_key"]) == (
    "oauth", "kimi-seat-token", "",
  )


def test_a_persisted_explicit_selection_child_keeps_its_metered_key(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """A child inheriting a named Kimi pick revives with that pick's full pool."""
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)
  resolver, kimi_key, _backup_key = _kimi_resolver(user_store)
  named = resolver.resolve(
    "session.driver",
    explicit_intent=ModelSelectionIntent(model_key=kimi_key, effort=None, source="explicit_user"),
  )
  assert named.resolver is not None
  child = named.resolver.select_bind("session.compact", parent_bind=named.bind)
  lane = named.resolver.selection_lane(child)
  restarted, _kimi_key, _backup = _kimi_resolver(user_store)

  revived = materialize_frozen_bind(
    restarted, child, selection_lane=lane, user_scope="42", base_config={},
  )

  assert (lane, child.selection_source) == ("explicit_selection", "parent_binding")
  assert (revived.auth_config["auth_mode"], revived.auth_config["api_key"]) == (
    "api", "sk-kimi-metered",
  )


def test_a_child_selected_onto_a_kimi_hop_is_served_plan_only_and_revives_so(
  kimi_metered_pool: tuple[ProviderCredentialPool, Path],
) -> None:
  """After the primary fails, a fresh selection resumes on the hop: same rule as the hop.

  The bind keeps the primary's selection source, so only the recorded lane
  tells it from an authored Kimi primary.
  """
  _pool, user_store = kimi_metered_pool
  _enroll_kimi_seat(user_store)
  resolver, kimi_key, _backup_key = _kimi_resolver(user_store)
  snapshot = capture_selection_snapshot(resolver.selection_policy)
  primary = resolver.resolve("session.driver", selection_snapshot=snapshot)
  resolver._record_model_fallback_failure(
    primary, snapshot,
    selection_provenance=SelectionProvenance(role=None, role_source=None, effort_source=None, preset=None),
    previous=None, reason="usage_limit", reset_at=time.time() + 600,
  )

  selected = resolver.select_bind("session.driver", selection_snapshot=snapshot)
  lane = resolver.selection_lane(selected)
  in_process = resolver.materialize_bind(selected)
  restarted, _kimi_key, _backup = _kimi_resolver(user_store)
  revived = materialize_frozen_bind(
    restarted, selected, selection_lane=lane, user_scope="42", base_config={},
  )

  assert (selected.model_key, selected.selection_source) == (kimi_key, primary.bind.selection_source)
  assert lane == "fallback_hop"
  for execution in (in_process, revived):
    assert (execution.auth_config["auth_mode"], execution.auth_config["api_key"]) == ("oauth", "")



def test_two_xai_device_code_logins_preserve_both_seats(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import asyncio
  import httpx
  from hank_model_transport.providers.xai_oauth import (
    DEFAULT_XAI_OAUTH_CLIENT_ID,
    DEFAULT_XAI_OAUTH_ISSUER,
    DEFAULT_XAI_OAUTH_SCOPE,
    load_xai_accounts,
    load_xai_token_record,
    login_xai_device_code,
  )

  store = tmp_path / "xai" / "oauth.json"
  monkeypatch.setenv("XAI_AUTH_STORE_PATH", str(store))
  tokens = [
    ("xai-access-seat-1", "xai-refresh-seat-1"),
    ("xai-access-seat-2", "xai-refresh-seat-2"),
  ]

  for access_tok, refresh_tok in tokens:
    def handler(request: httpx.Request, a: str = access_tok, r: str = refresh_tok) -> httpx.Response:
      if request.url.path.endswith("/openid-configuration"):
        return httpx.Response(200, json={
          "device_authorization_endpoint": f"{DEFAULT_XAI_OAUTH_ISSUER}/oauth2/device",
          "token_endpoint": f"{DEFAULT_XAI_OAUTH_ISSUER}/oauth2/token",
        })
      if request.url.path.endswith("/oauth2/device"):
        return httpx.Response(200, json={
          "device_code": "dev-123",
          "user_code": "USER-123",
          "verification_uri": f"{DEFAULT_XAI_OAUTH_ISSUER}/activate",
          "expires_in": 600,
          "interval": 1,
        })
      if request.url.path.endswith("/oauth2/token"):
        return httpx.Response(200, json={
          "access_token": a,
          "refresh_token": r,
          "expires_in": 3600,
          "scope": DEFAULT_XAI_OAUTH_SCOPE,
        })
      return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
      asyncio.run(login_xai_device_code(client=client))
    finally:
      asyncio.run(client.aclose())

  accounts = load_xai_accounts(store)
  assert [acc["access_token"] for acc in accounts] == ["xai-access-seat-1", "xai-access-seat-2"]
  single_view = load_xai_token_record(store)
  assert single_view is not None
  assert "accounts" not in single_view
  assert "identity" not in single_view
  assert single_view["client_id"] == DEFAULT_XAI_OAUTH_CLIENT_ID


def test_xai_enrollment_keeps_quarantined_seat_unchanged(tmp_path: Path) -> None:
  from hank_model_transport.providers.xai_oauth import (
    load_xai_token_record,
    upsert_xai_token_record,
  )

  store = tmp_path / "xai" / "oauth.json"
  store.parent.mkdir(parents=True)
  quarantined_a = {
    "access_token": "xai-access-a",
    "refresh_token": "xai-refresh-a",
    "expires_at": 1790000000,
    "scope": "openid profile email",
    "issuer": "https://auth.x.ai",
    "client_id": "xai-client",
    "refresh_pending": True,
  }
  store.write_text(json.dumps(quarantined_a))
  seat_b = {
    "access_token": "xai-access-b",
    "refresh_token": "xai-refresh-b",
    "expires_at": 1790003600,
    "scope": "openid profile email",
    "issuer": "https://auth.x.ai",
    "client_id": "xai-client",
  }
  accounts = upsert_xai_token_record(store, seat_b)
  assert len(accounts) == 2
  retained_a = next(
    acc for acc in accounts if acc.get("refresh_token") == "xai-refresh-a"
  )
  assert retained_a["refresh_pending"] is True
  assert retained_a["access_token"] == "xai-access-a"
  single_view = load_xai_token_record(store)
  assert single_view is not None
  assert "refresh_pending" not in single_view
  assert single_view["access_token"] == "xai-access-b"


def test_selected_xai_account_never_inherits_sibling_quarantine(tmp_path: Path) -> None:
  from hank_model_transport.providers.xai_oauth import (
    oauth_record_from_config,
    upsert_xai_token_record,
  )

  store = tmp_path / "xai" / "oauth.json"
  monkeypatch_scope = {"XAI_AUTH_STORE_PATH": str(store)}
  base = {
    "expires_at": 1790003600,
    "scope": "openid profile email",
    "issuer": "https://auth.x.ai",
    "client_id": "xai-client",
  }
  upsert_xai_token_record(store, {
    "identity": "seat-a", "access_token": "xai-access-a",
    "refresh_token": "xai-refresh-a", "refresh_pending": True, **base,
  })
  upsert_xai_token_record(store, {
    "identity": "seat-b", "access_token": "xai-access-b",
    "refresh_token": "xai-refresh-b", **base,
  })
  record_b, _settings = oauth_record_from_config(
    {"account_identity": "seat-b"}, environ=monkeypatch_scope,
  )
  assert record_b is not None
  assert record_b["access_token"] == "xai-access-b"
  assert "refresh_pending" not in record_b
  record_default, _ = oauth_record_from_config({}, environ=monkeypatch_scope)
  assert record_default is not None
  assert record_default["access_token"] == "xai-access-a"
  assert record_default.get("refresh_pending") is True
  assert "accounts" not in record_default


def test_xai_refresh_lock_serializes_with_pool_removal(tmp_path: Path) -> None:
  import asyncio
  import threading
  from hank_model_transport.providers.xai_oauth import _store_lock

  store = tmp_path / "xai" / "oauth.json"
  upsert_pool_account(store, {"identity": "seat-a", "access_token": "tok-a"})
  acquired = threading.Event()
  release = threading.Event()
  removed = threading.Event()
  errors: list[BaseException] = []

  def hold_lock() -> None:
    async def _hold() -> None:
      async with _store_lock(store):
        acquired.set()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, release.wait, 2)
    try:
      asyncio.run(_hold())
    except BaseException as exc:
      errors.append(exc)

  def run_removal() -> None:
    try:
      remove_pool_account(store, "seat-a")
      removed.set()
    except BaseException as exc:
      errors.append(exc)

  holder = threading.Thread(target=hold_lock)
  holder.start()
  assert acquired.wait(timeout=2)
  remover = threading.Thread(target=run_removal)
  remover.start()
  remover.join(timeout=0.3)
  assert not removed.is_set()  # removal blocks while refresh holds the lock
  release.set()
  holder.join(timeout=2)
  remover.join(timeout=2)
  assert not errors
  assert removed.is_set()
  assert load_pool_accounts(store) == []


def test_bound_credential_without_pool_is_never_parked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  _admit_owner(monkeypatch)
  for name in ("GOOGLE_ANTIGRAVITY_AUTH_STORE_PATH", "GOOGLE_AUTH_STORE_PATH", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_AUTH_TOKEN", "GEMINI_AUTH_TOKEN"):
    monkeypatch.delenv(name, raising=False)
  execution = stub_bound_capability_execution(
    provider=GoogleAntigravityProvider(), model=_gemini_upstream_model(), effort="high",
    auth_config={
      "provider": "google_antigravity", "auth_mode": "oauth",
      "auth_token": "request-scoped-token", "api_key": "",
      "project_id": "request-project", "max_tokens": 4096,
      "auth_user_scope": _OWNER_SCOPE,
    },
  )
  assert CapabilityExecutionResolver._rebind_unparked_account(execution) is execution


def test_explicit_custom_store_rotation_stays_within_its_own_accounts(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  _admit_owner(monkeypatch)
  custom = tmp_path / "google_antigravity" / "custom.json"
  canonical = tmp_path / "google_antigravity" / "oauth.json"
  for seat, path in (("first@example.com", custom), ("second@example.com", custom)):
    upsert_pool_account(path, {
      "identity": seat, "access_token": f"token-{seat.split('@')[0]}",
      "project_id": f"project-{seat.split('@')[0]}",
    })
  upsert_pool_account(canonical, {
    "identity": "third@example.com", "access_token": "token-third", "project_id": "project-third",
  })
  rotated = rotate_provider_credential(
    "google_antigravity",
    {
      "provider": "google_antigravity", "auth_mode": "oauth",
      "auth_token": "token-first", "api_key": "",
      "project_id": "project-first", "account_identity": "first@example.com",
      "auth_store_path": str(custom), "max_tokens": 4096,
      "auth_user_scope": _OWNER_SCOPE,
    },
    failure_kind="rate_limit", reset_at=time.time() + 600,
  )
  assert rotated is not None
  assert rotated["account_identity"] == "second@example.com"
  assert rotated["project_id"] == "project-second"


def test_whole_store_removal_serializes_with_writers(tmp_path: Path) -> None:
  from hank_model_transport.providers.credential_pool import store_write_lock
  import threading

  store = tmp_path / "google" / "credentials.json"
  upsert_pool_account(store, {"identity": "seat", "api_key": "key"})
  locked = threading.Event()
  release = threading.Event()
  removed = threading.Event()
  errors: list[BaseException] = []

  def hold() -> None:
    with store_write_lock(store):
      locked.set()
      release.wait(timeout=2)

  def run_removal() -> None:
    try:
      if remove_pool_account(store):
        removed.set()
    except BaseException as exc:
      errors.append(exc)

  holder = threading.Thread(target=hold)
  holder.start()
  assert locked.wait(timeout=2)
  remover = threading.Thread(target=run_removal)
  remover.start()
  remover.join(timeout=0.2)
  assert not removed.is_set()
  assert store.exists()
  release.set()
  holder.join(timeout=2)
  remover.join(timeout=2)
  assert not errors
  assert removed.is_set()
  assert not store.exists()


def test_xai_concurrent_pool_resolution_does_not_deadlock_active_refresh(
  tmp_path: Path,
) -> None:
  import asyncio
  import httpx
  from hank_model_transport.providers.xai_oauth import (
    DEFAULT_XAI_OAUTH_CLIENT_ID,
    DEFAULT_XAI_OAUTH_ISSUER,
    DEFAULT_XAI_OAUTH_SCOPE,
     refresh_xai_oauth_token,
    resolve_xai_oauth_settings,
    resolve_xai_pool_candidates,
    upsert_xai_token_record,
  )

  store = tmp_path / "xai" / "oauth.json"
  env = {"XAI_AUTH_STORE_PATH": str(store)}
  expired_record = {
    "identity": "seat-a",
    "access_token": "xai-expired-access",
    "refresh_token": "xai-refresh-1",
    "expires_at": time.time() - 60,
    "scope": DEFAULT_XAI_OAUTH_SCOPE,
    "issuer": DEFAULT_XAI_OAUTH_ISSUER,
    "client_id": DEFAULT_XAI_OAUTH_CLIENT_ID,
    "token_endpoint": f"{DEFAULT_XAI_OAUTH_ISSUER}/oauth2/token",
  }
  upsert_xai_token_record(store, expired_record)
  settings = resolve_xai_oauth_settings(environ=env)
  in_flight = asyncio.Event()

  async def handler(_request: httpx.Request) -> httpx.Response:
    in_flight.set()
    await asyncio.sleep(0.15)
    return httpx.Response(200, json={
      "access_token": "xai-refreshed-access",
      "refresh_token": "xai-refresh-2",
      "expires_in": 3600,
      "scope": DEFAULT_XAI_OAUTH_SCOPE,
    })

  async def run_both() -> tuple[dict[str, Any], int]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
      refresh_task = asyncio.create_task(
        refresh_xai_oauth_token(expired_record, settings=settings, client=client, force=True)
      )
      await asyncio.wait_for(in_flight.wait(), timeout=1.0)
      candidates, _ = resolve_xai_pool_candidates(environ=env)
      refreshed = await asyncio.wait_for(refresh_task, timeout=1.0)
      return refreshed, len(candidates)

  refreshed, count = asyncio.run(run_both())
  assert refreshed["access_token"] == "xai-refreshed-access"
  assert count == 1


def _write_store(base: Path, family: str, filename: str, text: str) -> Path:
  path = base / family / filename
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text, encoding="utf-8")
  return path


def test_static_org_store_specs_are_the_eight_org_stores() -> None:
  assert STATIC_ORG_STORE_SPECS == (
    ("google_antigravity", "oauth.json"),
    ("google", "oauth.json"),
    ("google", "credentials.json"),
    ("copilot", "oauth.json"),
    ("kimi_code", "credentials.json"),
    ("muse", "credentials.json"),
    ("ollama_cloud", "credentials.json"),
    ("xai", "credentials.json"),
  )


def test_first_org_credential_source_is_first_existing_per_file(tmp_path: Path) -> None:
  shared, fallback = tmp_path / "shared", tmp_path / "fallback"
  shared_xai = _write_store(shared, "xai", "credentials.json", "shared-xai")
  _write_store(fallback, "xai", "credentials.json", "fallback-xai")
  fallback_muse = _write_store(fallback, "muse", "credentials.json", "fallback-muse")

  assert first_org_credential_source([shared, fallback], "xai", "credentials.json") == shared_xai
  assert first_org_credential_source([shared, fallback], "muse", "credentials.json") == fallback_muse
  assert first_org_credential_source([shared, fallback], "copilot", "oauth.json") is None
  assert first_org_credential_source([], "xai", "credentials.json") is None


def test_seed_org_credential_stores_prefers_first_base_per_file_without_overwrite(
  tmp_path: Path,
) -> None:
  shared, fallback, target = tmp_path / "shared", tmp_path / "fallback", tmp_path / "target"
  _write_store(shared, "xai", "credentials.json", "shared-xai")
  _write_store(fallback, "xai", "credentials.json", "fallback-xai")
  _write_store(fallback, "muse", "credentials.json", "fallback-muse")
  _write_store(shared, "copilot", "oauth.json", "shared-copilot")
  existing = _write_store(target, "copilot", "oauth.json", "target-copilot")

  seeded = seed_org_credential_stores([shared, fallback], target, **_owner_kwargs())

  assert seeded == ("muse/credentials.json", "xai/credentials.json")
  assert (target / "xai" / "credentials.json").read_text(encoding="utf-8") == "shared-xai"
  assert (target / "muse" / "credentials.json").read_text(encoding="utf-8") == "fallback-muse"
  assert existing.read_text(encoding="utf-8") == "target-copilot"
  assert seed_org_credential_stores([shared, fallback], target, **_owner_kwargs()) == ()
  assert (target / "xai" / "credentials.json").read_text(encoding="utf-8") == "shared-xai"


def test_seed_org_credential_stores_seeds_all_specs_with_private_modes(tmp_path: Path) -> None:
  source, target = tmp_path / "source", tmp_path / "target"
  for family, filename in STATIC_ORG_STORE_SPECS:
    path = _write_store(source, family, filename, f"{family}/{filename}")
    path.chmod(0o644)
    path.parent.chmod(0o755)

  seeded = seed_org_credential_stores([source], target, **_owner_kwargs())

  assert seeded == tuple(f"{family}/{filename}" for family, filename in STATIC_ORG_STORE_SPECS)
  for family, filename in STATIC_ORG_STORE_SPECS:
    copied = target / family / filename
    assert copied.read_text(encoding="utf-8") == f"{family}/{filename}"
    assert stat.S_IMODE(copied.stat().st_mode) == 0o600
    assert stat.S_IMODE(copied.parent.stat().st_mode) == 0o700


def test_seed_org_credential_stores_skips_specs_missing_from_every_base(tmp_path: Path) -> None:
  source, target = tmp_path / "source", tmp_path / "target"
  _write_store(source, "kimi_code", "credentials.json", "kimi")

  assert seed_org_credential_stores(
    [source], target, **_owner_kwargs(),
  ) == ("kimi_code/credentials.json",)
  assert not (target / "xai").exists()


def _write_json_store(base: Path, family: str, filename: str, payload: dict[str, Any]) -> Path:
  return _write_store(base, family, filename, json.dumps(payload))


def test_seed_org_credential_stores_non_owner_gets_no_personal_seat(tmp_path: Path) -> None:
  source, target = tmp_path / "source", tmp_path / "target"
  _write_json_store(source, "ollama_cloud", "credentials.json", {"api_key": "ollama-org-key"})
  _write_json_store(source, "xai", "credentials.json", {"api_key": "xai-org-key"})
  _write_json_store(source, "google", "oauth.json", {
    "accounts": [
      {"identity": "seat@example.com", "access_token": "personal-access", "refresh_token": "personal-refresh"},
    ],
    "access_token": "personal-access", "refresh_token": "personal-refresh",
  })
  _write_json_store(source, "copilot", "oauth.json", {"refresh_token": "personal-refresh-only"})
  _write_json_store(source, "kimi_code", "credentials.json", {
    "accounts": [
      {"identity": "seat", "access_token": "personal-kimi", "source": "subscription"},
      {"identity": "org", "api_key": "kimi-org-key"},
    ],
  })
  _write_json_store(source, "muse", "credentials.json", {
    "api_key": "muse-personal-key", "source": "subscription",
  })

  for scope_kwargs in (
    {"user_scope": "17", "environ": _OWNER_ENVIRON},
    {"environ": _OWNER_ENVIRON},
  ):
    non_owner = tmp_path / f"target-{len(scope_kwargs)}"
    seeded = seed_org_credential_stores([source], non_owner, **scope_kwargs)

    assert seeded == (
      "kimi_code/credentials.json", "ollama_cloud/credentials.json", "xai/credentials.json",
    )
    assert not (non_owner / "google").exists()
    assert not (non_owner / "copilot").exists()
    assert not (non_owner / "muse").exists()
    ollama = json.loads((non_owner / "ollama_cloud" / "credentials.json").read_text(encoding="utf-8"))
    assert ollama["api_key"] == "ollama-org-key"
    kimi = json.loads((non_owner / "kimi_code" / "credentials.json").read_text(encoding="utf-8"))
    assert [account["identity"] for account in kimi["accounts"]] == ["org"]
    assert "personal-kimi" not in (non_owner / "kimi_code" / "credentials.json").read_text(encoding="utf-8")
    for path in non_owner.rglob("*"):
      if path.is_file():
        assert "personal" not in path.read_text(encoding="utf-8")
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_seed_org_credential_stores_owner_copies_personal_seats_verbatim(tmp_path: Path) -> None:
  source, target = tmp_path / "source", tmp_path / "target"
  seat = _write_json_store(source, "google", "oauth.json", {"access_token": "personal-access"})

  assert seed_org_credential_stores(
    [source], target, **_owner_kwargs(),
  ) == ("google/oauth.json",)
  assert (target / "google" / "oauth.json").read_bytes() == seat.read_bytes()


def test_a_replay_store_record_is_a_model_replay_candidate_billed_as_replay() -> None:
  candidate = PoolAccountCandidate(
    provider="ollama_cloud",
    key="model-replay",
    record={"identity": "model-replay", "api_key": "replay-synthetic", "source": "model_replay"},
    auth_mode="api",
  )

  assert candidate.auth_mechanism == "api_key"
  assert candidate.entitlement_kind == "model_replay"
  ordinary = PoolAccountCandidate(
    provider="ollama_cloud", key="org", record={"identity": "org", "api_key": "k"}, auth_mode="api",
  )
  assert ordinary.entitlement_kind == "org_commercial"


_MALFORMED_SCOPES = pytest.mark.parametrize(
  "scope", [True, False, 1.0, 7.5, -3, 0, "-3", "0", "henry", "007", " 7", b"7"],
  ids=["bool-true", "bool-false", "float-int", "float", "negative", "zero", "negative-string",
       "zero-string", "slug", "leading-zero", "padded", "bytes"],
)


@pytest.mark.parametrize(("scope", "expected"), [(7, "7"), ("7", "7"), (None, ""), ("", "")],
  ids=["int", "canonical-string", "none-is-absent", "empty-is-absent"])
def test_user_scope_parser_reads_a_risk_user_id_or_absent(scope: Any, expected: str) -> None:
  assert normalize_user_scope(scope) == expected


@_MALFORMED_SCOPES
def test_user_scope_parser_refuses_a_present_malformed_scope_naming_the_field(scope: Any) -> None:
  with pytest.raises(UserScopeError, match="^owner_field ") as caught:
    normalize_user_scope(scope, field="owner_field")
  assert caught.value.field == "owner_field"


@_MALFORMED_SCOPES
def test_malformed_scope_never_resolves_the_org_store(tmp_path: Path, scope: Any) -> None:
  environ = {"USER_DATA_DIR": str(tmp_path)}
  with pytest.raises(UserScopeError):
    resolve_anthropic_auth_store_path(environ=environ, user_scope=scope)
  with pytest.raises(UserScopeError):
    resolve_anthropic_auth_store_path({"auth_user_scope": scope}, environ=environ)
  with pytest.raises(UserScopeError):
    resolve_provider_store_paths("muse", "credentials.json", environ=environ, user_scope=scope)
  with pytest.raises(UserScopeError):
    scope_admits_operator_seats(scope, environ=_OWNER_ENVIRON)


def test_named_and_absent_scopes_resolve_their_own_anthropic_store(tmp_path: Path) -> None:
  environ = {"USER_DATA_DIR": str(tmp_path)}
  assert resolve_anthropic_auth_store_path(environ=environ, user_scope=7) == (
    tmp_path / "users" / "7" / "anthropic" / "oauth.json"
  )
  assert resolve_anthropic_auth_store_path(environ=environ, user_scope=None) == (
    tmp_path / "anthropic" / "oauth.json"
  )


def _unreadable_store(path: Path) -> None:
  path.mkdir(parents=True)


@pytest.mark.parametrize(("write", "reason"), [
  (lambda path: path.write_text("{not json", encoding="utf-8"), "Invalid credential store JSON"),
  (lambda path: path.write_text("[]", encoding="utf-8"), "Invalid credential store payload"),
  (lambda path: path.write_bytes(b"\xff\xfe"), "Unable to read credential store"),
  (_unreadable_store, "Unable to read credential store"),
  (lambda path: path.write_text('{"accounts": {"api_key": "k"}}', encoding="utf-8"),
   "Invalid credential store accounts"),
  (lambda path: path.write_text('{"accounts": ["k"]}', encoding="utf-8"),
   "Invalid credential store accounts"),
], ids=["corrupt-json", "non-dict", "undecodable", "unreadable", "accounts-not-list",
        "account-not-object"])
def test_a_present_malformed_pool_file_is_refused_not_read_as_empty(
  tmp_path: Path, write: Any, reason: str,
) -> None:
  store = tmp_path / "muse" / "credentials.json"
  store.parent.mkdir(parents=True)
  write(store)
  with pytest.raises(CredentialStoreError, match=f"^{reason}: ") as caught:
    load_pool_accounts(store)
  assert caught.value.path == store


def test_an_absent_pool_file_is_an_empty_pool(tmp_path: Path) -> None:
  assert load_pool_accounts(tmp_path / "muse" / "credentials.json") == []


def test_a_corrupt_user_store_does_not_fall_to_the_org_credential(tmp_path: Path) -> None:
  environ = {"USER_DATA_DIR": str(tmp_path)}
  _write_json_store(tmp_path, "muse", "credentials.json", {"api_key": "muse-org-key"})
  _write_store(tmp_path / "users" / "7", "muse", "credentials.json", "{not json")
  with pytest.raises(CredentialStoreError):
    resolve_muse_pool_candidates(user_scope=7, environ=environ)


def test_a_corrupt_store_is_not_overwritten_by_an_upsert(tmp_path: Path) -> None:
  store = _write_store(tmp_path, "muse", "credentials.json", "{not json")
  with pytest.raises(CredentialStoreError):
    upsert_pool_account(store, {"identity": "new", "api_key": "new-key"})
  with pytest.raises(CredentialStoreError):
    remove_pool_account(store, "new")
  assert store.read_text(encoding="utf-8") == "{not json"


def test_a_corrupt_org_store_is_refused_when_seeding_a_non_owner(tmp_path: Path) -> None:
  source, target = tmp_path / "source", tmp_path / "target"
  _write_store(source, "ollama_cloud", "credentials.json", "{not json")
  with pytest.raises(CredentialStoreError):
    seed_org_credential_stores([source], target, user_scope="17", environ=_OWNER_ENVIRON)
  assert not (target / "ollama_cloud").exists()


def test_cli_auth_list_reports_a_corrupt_store_by_path_not_as_empty(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  import io
  from agent_gateway import cli as agent_cli

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  monkeypatch.delenv("MUSE_AUTH_STORE_PATH", raising=False)
  store = _write_store(tmp_path / "users" / "7", "muse", "credentials.json", "{not json")
  stdout, stderr = io.StringIO(), io.StringIO()

  assert agent_cli.main(["auth", "list", "muse", "--user", "7"], stdout=stdout, stderr=stderr) == 1

  assert stderr.getvalue() == f"agent: Invalid credential store JSON: {store}\n"
  assert "no enrolled accounts" not in stdout.getvalue()
