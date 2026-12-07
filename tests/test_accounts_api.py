"""Tests for unified signed-in Accounts read model, product routes, quota telemetry, and CLI (w-852676)."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_gateway.accounts import (
  SubscriptionAccountRecord,
  build_user_accounts_document,
)
from agent_gateway.cli import main as cli_main
from agent_gateway.server_accounts_routes import build_accounts_router
from agent_gateway.session import AuthManager, SessionStore


@dataclass
class _FakeKeyView:
  fingerprint: str
  label: str
  status: str = "active"
  last_validated_at: str | None = "2026-11-29T12:00:00Z"
  stop_kind: str | None = None
  resets_at: str | None = None
  utilization_pct: float | None = None
  quota_summary: str | None = None


@dataclass
class _FakeListResult:
  keys: tuple[_FakeKeyView, ...]


class _InMemoryUserKeyClient:
  """Two-user isolated fake Risk user-provider-keys store."""

  def __init__(self) -> None:
    self._store: dict[tuple[int, str], list[_FakeKeyView]] = {}
    self._secrets: dict[str, str] = {}

  def list_keys(self, *, risk_user_id: int, provider: str) -> _FakeListResult:
    return _FakeListResult(tuple(self._store.get((risk_user_id, provider), [])))

  def add_key(
    self,
    *,
    risk_user_id: int,
    provider: str,
    api_key: str,
    label: str,
    workspace_id: str | None = None,
  ) -> _FakeListResult:
    _ = workspace_id
    fp = f"fp-{risk_user_id}-{provider[:3]}-{len(self._store.get((risk_user_id, provider), [])) + 1}"
    self._secrets[fp] = api_key
    entry = _FakeKeyView(fingerprint=fp, label=label, status="active")
    self._store.setdefault((risk_user_id, provider), []).append(entry)
    return self.list_keys(risk_user_id=risk_user_id, provider=provider)

  def set_key_status(
    self,
    *,
    risk_user_id: int,
    provider: str,
    fingerprint: str,
    operation: str,
  ) -> _FakeListResult:
    entries = self._store.get((risk_user_id, provider), [])
    updated: list[_FakeKeyView] = []
    found = False
    for item in entries:
      if item.fingerprint == fingerprint:
        found = True
        if operation == "remove":
          continue
        item.status = "disabled" if operation == "disable" else "active"
      updated.append(item)
    if not found:
      from agent_gateway.accounts import AccountsOperationError
      raise AccountsOperationError("key_not_found", f"Key {fingerprint} not found", status_code=400)
    self._store[(risk_user_id, provider)] = updated
    return self.list_keys(risk_user_id=risk_user_id, provider=provider)


def _make_auth_and_app(
  *,
  client: _InMemoryUserKeyClient,
  environ: dict[str, str],
  subscription_loader: Any = None,
) -> tuple[AuthManager, TestClient]:
  auth = AuthManager(
    secret="accounts-test-secret-" + "x" * 48,
    valid_keys={"sk_u1", "sk_u2"},
    session_store=SessionStore(ttl=300),
  )
  app = FastAPI()
  app.include_router(
    build_accounts_router(
      auth=auth,
      environ_provider=lambda: environ,
      risk_client_provider=lambda: client,
      subscription_loader=subscription_loader,
    )
  )
  return auth, TestClient(app)


def _token_for(auth: AuthManager, *, user_id: str, risk_user_id: int, role: Literal["owner", "invite"] = "invite") -> str:
  session = auth.session_store.create_session(
    api_key_hash=AuthManager.hash_api_key("sk_u1"),
    user_id=user_id,
    owner_user_id=user_id,
    risk_user_id=risk_user_id,
    role=role,
  )
  return auth.issue_token(session)


def test_accounts_document_returns_subscription_and_api_keys_with_zero_secrets_and_quota() -> None:
  key_client = _InMemoryUserKeyClient()
  secret_a = "sk-ant-secret-value-never-leaked-111"
  secret_o = "sk-proj-secret-value-never-leaked-222"
  key_client.add_key(risk_user_id=1, provider="anthropic", api_key=secret_a, label="Work Claude")
  key_client.add_key(risk_user_id=1, provider="openai", api_key=secret_o, label="Work OpenAI")
  # Mark OpenAI key rate-limited with reset window to verify Piece 13 telemetry
  key_client._store[(1, "openai")][0].stop_kind = "rate_limited"
  key_client._store[(1, "openai")][0].resets_at = "2026-11-30T01:00:00Z"

  def _subs(_uid: str, ruid: int) -> list[SubscriptionAccountRecord]:
    if ruid != 1:
      return []
    return [
      SubscriptionAccountRecord(
        account_id="sub-anthropic-1",
        provider="anthropic",
        label="Henry Claude Max",
        fingerprint="seat-henry-1",
        health="working",
        owner_operator_seat=True,
        quota_reported=True,
        quota_summary="42% of 5h window",
        quota_utilization_pct=42.0,
        quota_resets_at="2026-11-30T05:00:00Z",
      )
    ]

  doc = build_user_accounts_document(
    user_id="henry",
    risk_user_id=1,
    is_owner=True,
    environ={
      "HANK_GATEWAY_PLACEMENT": "local",
      # Ambient env keys must never leak into the accounts document
      "ANTHROPIC_API_KEY": "sk-ant-ambient-env-never-shown",
      "OPENAI_API_KEY": "sk-ambient-env-never-shown",
    },
    risk_client=key_client,
    subscription_loader=_subs,
  )

  serialized = json.dumps(doc)
  assert secret_a not in serialized
  assert secret_o not in serialized
  assert "sk-ant-ambient-env-never-shown" not in serialized
  assert "sk-ambient-env-never-shown" not in serialized

  assert doc["placement"] == "local"
  assert doc["allow_subscription_signin"] is True

  by_prov = {p["provider"]: p for p in doc["providers"]}
  anthropic_accounts = by_prov["anthropic"]["accounts"]
  assert len(anthropic_accounts) == 2
  sub = next(a for a in anthropic_accounts if a["kind"] == "subscription")
  assert sub["label"] == "Henry Claude Max"
  assert sub["read_only"] is False
  assert sub["quota"]["reported"] is True
  assert sub["quota"]["utilization_pct"] == 42.0
  assert sub["quota"]["resets_at"] == "2026-11-30T05:00:00Z"

  api_k = next(a for a in anthropic_accounts if a["kind"] == "api_key")
  assert api_k["health"] == "working"
  assert api_k["quota"]["reported"] is False
  assert "does not report" in api_k["quota"]["note"]

  openai_accounts = by_prov["openai"]["accounts"]
  assert len(openai_accounts) == 1
  assert openai_accounts[0]["health"] == "rate_limited"
  assert openai_accounts[0]["quota"]["reported"] is True
  assert openai_accounts[0]["quota"]["resets_at"] == "2026-11-30T01:00:00Z"


def test_accounts_routes_enforce_two_user_isolation_and_strict_payloads() -> None:
  key_client = _InMemoryUserKeyClient()
  auth, http = _make_auth_and_app(client=key_client, environ={"HANK_GATEWAY_PLACEMENT": "local"})
  tok_a = _token_for(auth, user_id="alice", risk_user_id=2)
  tok_b = _token_for(auth, user_id="bob", risk_user_id=3)
  hdr_a = {"Authorization": f"Bearer {tok_a}"}
  hdr_b = {"Authorization": f"Bearer {tok_b}"}

  # Extra caller-supplied user_id / path fields are strictly refused (422)
  bad = http.post(
    "/api/accounts/anthropic/api-key",
    headers=hdr_a,
    json={"api_key": "sk-ant-alice", "label": "Alice Key", "user_id": "bob"},
  )
  assert bad.status_code == 422

  # User A adds an API key
  added = http.post(
    "/api/accounts/anthropic/api-key",
    headers=hdr_a,
    json={"api_key": "sk-ant-alice-secret", "label": "Alice Key"},
  )
  assert added.status_code == 201
  assert added.headers["cache-control"] == "no-store"
  assert "sk-ant-alice-secret" not in added.text
  alice_accounts = next(p for p in added.json()["providers"] if p["provider"] == "anthropic")["accounts"]
  assert len(alice_accounts) == 1
  alice_fp = alice_accounts[0]["id"]

  # User B cannot see User A's key
  bob_list = http.get("/api/accounts", headers=hdr_b)
  assert bob_list.status_code == 200
  bob_accounts = next(p for p in bob_list.json()["providers"] if p["provider"] == "anthropic")["accounts"]
  assert bob_accounts == []

  # User B cannot disable, enable, or remove User A's key
  assert http.post(f"/api/accounts/anthropic/{alice_fp}/disable", headers=hdr_b).status_code == 400
  assert http.post(f"/api/accounts/anthropic/{alice_fp}/enable", headers=hdr_b).status_code == 400
  assert http.delete(f"/api/accounts/anthropic/{alice_fp}", headers=hdr_b).status_code == 400

  # User A can disable, enable, and remove their own key
  dis = http.post(f"/api/accounts/anthropic/{alice_fp}/disable", headers=hdr_a)
  assert dis.status_code == 200
  assert next(p for p in dis.json()["providers"] if p["provider"] == "anthropic")["accounts"][0]["health"] == "disabled"

  en = http.post(f"/api/accounts/anthropic/{alice_fp}/enable", headers=hdr_a)
  assert en.status_code == 200
  assert next(p for p in en.json()["providers"] if p["provider"] == "anthropic")["accounts"][0]["health"] == "working"

  rem = http.delete(f"/api/accounts/anthropic/{alice_fp}", headers=hdr_a)
  assert rem.status_code == 200
  assert next(p for p in rem.json()["providers"] if p["provider"] == "anthropic")["accounts"] == []


def test_hosted_placement_hides_subscriptions_for_non_owners_and_marks_owner_seats_read_only() -> None:
  key_client = _InMemoryUserKeyClient()

  def _subs(_uid: str, ruid: int) -> list[SubscriptionAccountRecord]:
    if ruid == 1:
      return [
        SubscriptionAccountRecord(
          account_id="owner-seat-1",
          provider="anthropic",
          label="Owner Operator Seat",
          fingerprint="seat-owner-1",
          owner_operator_seat=True,
        )
      ]
    return [
      SubscriptionAccountRecord(
        account_id="consumer-seat-2",
        provider="anthropic",
        label="Consumer Seat",
        fingerprint="seat-consumer-2",
        owner_operator_seat=False,
      )
    ]

  auth, http = _make_auth_and_app(
    client=key_client,
    environ={"HANK_GATEWAY_PLACEMENT": "hosted_external"},
    subscription_loader=_subs,
  )
  owner_hdr = {"Authorization": f"Bearer {_token_for(auth, user_id='owner', risk_user_id=1, role='owner')}"}
  member_hdr = {"Authorization": f"Bearer {_token_for(auth, user_id='member', risk_user_id=2, role='invite')}"}

  # Non-owner sees zero subscription seats and allow_subscription_signin=False
  member_doc = http.get("/api/accounts", headers=member_hdr).json()
  assert member_doc["placement"] == "hosted"
  assert member_doc["allow_subscription_signin"] is False
  assert next(p for p in member_doc["providers"] if p["provider"] == "anthropic")["accounts"] == []

  # Owner sees operator seat marked read_only=True, and mutations on it are refused (403)
  owner_doc = http.get("/api/accounts", headers=owner_hdr).json()
  assert owner_doc["placement"] == "hosted"
  assert owner_doc["allow_subscription_signin"] is False
  owner_accounts = next(p for p in owner_doc["providers"] if p["provider"] == "anthropic")["accounts"]
  assert len(owner_accounts) == 1
  assert owner_accounts[0]["read_only"] is True
  assert http.post("/api/accounts/anthropic/owner-seat-1/disable", headers=owner_hdr).status_code == 403
  assert http.delete("/api/accounts/anthropic/owner-seat-1", headers=owner_hdr).status_code == 403


def test_agent_accounts_cli_outputs_json_document(monkeypatch: Any) -> None:
  monkeypatch.setenv("HANK_GATEWAY_PLACEMENT", "local")
  monkeypatch.delenv("RISK_MODULE_RESOLVER_URL", raising=False)
  monkeypatch.delenv("GATEWAY_RESOLVER_HMAC_KEY", raising=False)
  buf = io.StringIO()
  rc = cli_main(["accounts", "--json"], stdout=buf)
  assert rc == 0
  payload = json.loads(buf.getvalue())
  assert payload["placement"] == "local"
  assert payload["allow_subscription_signin"] is True
  assert any(p["provider"] == "anthropic" for p in payload["providers"])
