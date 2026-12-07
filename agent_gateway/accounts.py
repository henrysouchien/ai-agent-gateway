"""Unified signed-in Accounts read model and mutation owner (w-852676, Pieces 10, 11, 13).

Serves one normalized accounts document for the authenticated session's user across
all supported providers without exposing secret values, another user's entries,
shared service-pool keys, or ambient process environment keys.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, cast

import hank_model_transport.auth as _transport_auth
from hank_contracts.user_provider_keys import KeyView, Provider, StatusOperation

from .user_provider_keys_client import RiskUserKeyClient

AccountKind = Literal["subscription", "api_key"]
AccountHealth = Literal["working", "rate_limited", "out_of_credit", "rejected", "disabled"]
AccountPlacement = Literal["local", "hosted"]

RISK_BACKED_API_KEY_PROVIDERS: tuple[Provider, ...] = ("anthropic", "openai")

_PROVIDER_SPECS: tuple[tuple[str, str, bool, bool], ...] = (
  # (provider, display_name, supports_api_key, supports_subscription)
  ("anthropic", "Anthropic (Claude)", True, True),
  ("openai", "OpenAI", True, False),
  ("codex", "OpenAI Codex", False, True),
  ("google", "Google (Gemini)", True, True),
  ("grok", "xAI (Grok)", True, False),
  ("minimax", "MiniMax", True, False),
  ("deepseek", "DeepSeek", True, False),
  ("kimi", "Kimi Code", True, True),
  ("ollama_cloud", "Ollama Cloud", True, False),
)

SUPPORTED_ACCOUNT_PROVIDERS: frozenset[str] = frozenset(spec[0] for spec in _PROVIDER_SPECS)
_PROVIDER_SPEC_BY_NAME: dict[str, tuple[str, str, bool, bool]] = {
  spec[0]: spec for spec in _PROVIDER_SPECS
}

_DEFAULT_UNREPORTED_QUOTA_NOTE = "Provider does not report usage limits."


@dataclass(frozen=True)
class SubscriptionAccountRecord:
  """Normalized metadata for a user-owned or owner-operator subscription seat.

  Contains metadata only — never raw OAuth tokens or refresh tokens.
  """

  account_id: str
  provider: str
  label: str
  fingerprint: str
  health: AccountHealth = "working"
  owner_operator_seat: bool = False
  last_validated_at: str | None = None
  quota_reported: bool = False
  quota_summary: str | None = None
  quota_utilization_pct: float | None = None
  quota_resets_at: str | None = None
  quota_note: str | None = None


class UserKeyClientProtocol(Protocol):
  """Minimal client contract for user-owned API key storage."""

  def list_keys(self, *, risk_user_id: int, provider: Provider) -> Any: ...

  def add_key(
    self,
    *,
    risk_user_id: int,
    provider: Provider,
    api_key: str,
    label: str,
    workspace_id: str | None = None,
  ) -> Any: ...

  def set_key_status(
    self,
    *,
    risk_user_id: int,
    provider: Provider,
    fingerprint: str,
    operation: StatusOperation,
  ) -> Any: ...


SubscriptionLoader = Callable[[str, int], Sequence[SubscriptionAccountRecord]]


class AccountsOperationError(RuntimeError):
  """Typed error raised by account read/mutation operations."""

  def __init__(self, code: str, message: str, *, status_code: int = 400) -> None:
    super().__init__(message)
    self.code = code
    self.message = message
    self.status_code = status_code


def _normalize_key_health(key: KeyView) -> AccountHealth:
  status = str(getattr(key, "status", "") or "").strip().lower()
  stop_kind = str(getattr(key, "stop_kind", "") or "").strip().lower()
  if status == "disabled":
    return "disabled"
  if stop_kind in {"rate_limited", "rate_limit", "429", "cooldown"} or status == "rate_limited":
    return "rate_limited"
  if stop_kind in {"out_of_credit", "quota_exceeded", "insufficient_quota", "billing"} or status == "out_of_credit":
    return "out_of_credit"
  if stop_kind in {"rejected", "invalid_key", "unauthorized", "revoked", "auth_failed"} or status in {"rejected", "invalid"}:
    return "rejected"
  return "working"


def _quota_payload(
  *,
  reported: bool,
  summary: str | None = None,
  utilization_pct: float | None = None,
  resets_at: str | None = None,
  note: str | None = None,
) -> dict[str, Any]:
  if not reported:
    return {
      "reported": False,
      "summary": None,
      "utilization_pct": None,
      "resets_at": None,
      "note": note or _DEFAULT_UNREPORTED_QUOTA_NOTE,
    }
  return {
    "reported": True,
    "summary": summary,
    "utilization_pct": utilization_pct,
    "resets_at": resets_at,
    "note": note,
  }


def _short_fingerprint(value: str) -> str:
  cleaned = str(value or "").strip()
  if not cleaned:
    return "unknown"
  if len(cleaned) <= 16:
    return cleaned
  return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]


def default_risk_key_client(environ: Mapping[str, str] | None = None) -> RiskUserKeyClient | None:
  env = os.environ if environ is None else environ
  resolve_url = str(env.get("RISK_MODULE_RESOLVER_URL") or "").strip()
  hmac_key = str(env.get("GATEWAY_RESOLVER_HMAC_KEY") or "").strip()
  if not resolve_url or not hmac_key:
    return None
  return RiskUserKeyClient(resolve_url=resolve_url, hmac_key=hmac_key)


def _resolved_placement(environ: Mapping[str, str] | None = None) -> AccountPlacement:
  resolver = getattr(_transport_auth, "deployment_placement", None)
  if callable(resolver):
    return "hosted" if resolver(environ) == "hosted_external" else "local"
  env = os.environ if environ is None else environ
  explicit = str(env.get("HANK_GATEWAY_PLACEMENT") or "").strip().lower()
  if explicit in {"hosted", "hosted_external"}:
    return "hosted"
  if explicit == "local":
    return "local"
  if str(env.get("HANK_PLACEMENT_OWNER") or "").strip().lower() in {"edge", "agentcore"}:
    return "hosted"
  for key in ("AGENT_GATEWAY_ENV", "ENVIRONMENT"):
    if str(env.get(key) or "").strip().lower() in {"production", "prod"}:
      return "hosted"
  return "local"


def _quota_for_key_view(key: KeyView) -> dict[str, Any]:
  cooldown_until = getattr(key, "cooldown_until", None)
  reset_at = getattr(key, "resets_at", None) or cooldown_until
  utilization = getattr(key, "utilization_pct", None)
  summary = getattr(key, "quota_summary", None)
  if reset_at or utilization is not None or summary:
    return _quota_payload(
      reported=True,
      summary=str(summary) if summary else ("Cooldown active" if cooldown_until else None),
      utilization_pct=float(utilization) if isinstance(utilization, (int, float)) else None,
      resets_at=str(reset_at) if reset_at else None,
    )
  return _quota_payload(reported=False)


def build_user_accounts_document(
  *,
  user_id: str,
  risk_user_id: int,
  is_owner: bool = False,
  environ: Mapping[str, str] | None = None,
  risk_client: UserKeyClientProtocol | None = None,
  subscription_loader: SubscriptionLoader | None = None,
) -> dict[str, Any]:
  """Build the normalized Accounts document strictly for the authenticated user.

  - Subscription sign-in actions are allowed only on ``local`` placement.
  - On ``hosted`` placement, non-owner users see API keys only; the deployment
    owner (``is_owner=True`` / ``risk_user_id == 1``) sees configured operator
    seats marked ``read_only=True`` alongside their API keys.
  - Shared service-pool keys and ambient process env keys are never included.
  """
  placement = _resolved_placement(environ)
  allow_subscription_signin = placement == "local"
  effective_is_owner = bool(is_owner or risk_user_id == 1)
  client = risk_client if risk_client is not None else default_risk_key_client(environ)

  entries_by_provider: dict[str, list[dict[str, Any]]] = {
    provider: [] for provider, _, _, _ in _PROVIDER_SPECS
  }

  # 1. Subscription seats (local: user seats; hosted: owner operator seats read-only only).
  if subscription_loader is not None and (placement == "local" or effective_is_owner):
    for seat in subscription_loader(user_id, risk_user_id):
      provider = str(seat.provider or "").strip().lower()
      if provider not in entries_by_provider:
        continue
      if placement == "hosted" and not seat.owner_operator_seat:
        continue
      read_only = placement == "hosted"
      entries_by_provider[provider].append({
        "id": seat.account_id,
        "provider": provider,
        "kind": "subscription",
        "label": seat.label or f"{provider} subscription",
        "fingerprint": _short_fingerprint(seat.fingerprint),
        "health": seat.health,
        "read_only": read_only,
        "last_validated_at": seat.last_validated_at,
        "quota": _quota_payload(
          reported=seat.quota_reported,
          summary=seat.quota_summary,
          utilization_pct=seat.quota_utilization_pct,
          resets_at=seat.quota_resets_at,
          note=seat.quota_note,
        ),
      })

  # 2. User-owned API keys from Risk's user_provider_credentials store.
  if client is not None and risk_user_id > 0:
    for provider in RISK_BACKED_API_KEY_PROVIDERS:
      result = client.list_keys(risk_user_id=risk_user_id, provider=provider)
      keys: Sequence[KeyView] = getattr(result, "keys", ()) or ()
      for key in keys:
        fingerprint = _short_fingerprint(key.fingerprint)
        entries_by_provider[provider].append({
          "id": fingerprint,
          "provider": provider,
          "kind": "api_key",
          "label": key.label or f"{provider} API key",
          "fingerprint": fingerprint,
          "health": _normalize_key_health(key),
          "read_only": False,
          "last_validated_at": key.last_validated_at,
          "quota": _quota_for_key_view(key),
        })

  providers_out: list[dict[str, Any]] = []
  for provider, display_name, supports_api_key, supports_subscription in _PROVIDER_SPECS:
    providers_out.append({
      "provider": provider,
      "display_name": display_name,
      "supports_api_key": supports_api_key,
      "supports_subscription": supports_subscription and allow_subscription_signin,
      "accounts": entries_by_provider[provider],
    })

  return {
    "placement": placement,
    "allow_subscription_signin": allow_subscription_signin,
    "providers": providers_out,
  }


def _require_risk_backed_provider(provider: str) -> Provider:
  normalized = str(provider or "").strip().lower()
  if normalized not in SUPPORTED_ACCOUNT_PROVIDERS:
    raise AccountsOperationError(
      "unsupported_provider",
      f"Provider {provider!r} is not supported.",
      status_code=400,
    )
  if normalized not in RISK_BACKED_API_KEY_PROVIDERS:
    raise AccountsOperationError(
      "provider_api_key_store_unavailable",
      f"Provider {normalized!r} does not yet support web/gateway API key enrollment.",
      status_code=400,
    )
  return cast(Provider, normalized)


def add_user_api_key(
  *,
  user_id: str,
  risk_user_id: int,
  provider: str,
  api_key: str,
  label: str = "web",
  is_owner: bool = False,
  environ: Mapping[str, str] | None = None,
  risk_client: UserKeyClientProtocol | None = None,
  subscription_loader: SubscriptionLoader | None = None,
) -> dict[str, Any]:
  """Enroll a user-owned API key strictly for the authenticated session's user."""
  prov = _require_risk_backed_provider(provider)
  cleaned_key = str(api_key or "").strip()
  if not cleaned_key:
    raise AccountsOperationError("empty_api_key", "API key must not be empty.", status_code=422)
  if risk_user_id <= 0:
    raise AccountsOperationError(
      "identity_unresolved",
      "Signed-in session is not bound to a Risk user id.",
      status_code=400,
    )
  client = risk_client if risk_client is not None else default_risk_key_client(environ)
  if client is None:
    raise AccountsOperationError(
      "key_store_unavailable",
      "User provider key store is not configured on this gateway.",
      status_code=503,
    )
  client.add_key(
    risk_user_id=risk_user_id,
    provider=prov,
    api_key=cleaned_key,
    label=(str(label or "").strip() or "web")[:64],
  )
  return build_user_accounts_document(
    user_id=user_id,
    risk_user_id=risk_user_id,
    is_owner=is_owner,
    environ=environ,
    risk_client=client,
    subscription_loader=subscription_loader,
  )


def set_user_account_status(
  *,
  user_id: str,
  risk_user_id: int,
  provider: str,
  account_id: str,
  operation: StatusOperation,
  is_owner: bool = False,
  environ: Mapping[str, str] | None = None,
  risk_client: UserKeyClientProtocol | None = None,
  subscription_loader: SubscriptionLoader | None = None,
) -> dict[str, Any]:
  """Disable, enable, or remove a user-owned account strictly for the signed-in user."""
  normalized_provider = str(provider or "").strip().lower()
  if normalized_provider not in SUPPORTED_ACCOUNT_PROVIDERS:
    raise AccountsOperationError(
      "unsupported_provider",
      f"Provider {provider!r} is not supported.",
      status_code=400,
    )
  cleaned_id = str(account_id or "").strip()
  if not cleaned_id:
    raise AccountsOperationError("invalid_account_id", "Account id must not be empty.", status_code=422)

  # Refuse mutating read-only hosted operator seats.
  current = build_user_accounts_document(
    user_id=user_id,
    risk_user_id=risk_user_id,
    is_owner=is_owner,
    environ=environ,
    risk_client=risk_client,
    subscription_loader=subscription_loader,
  )
  for group in current["providers"]:
    if group["provider"] != normalized_provider:
      continue
    for entry in group["accounts"]:
      if entry["id"] == cleaned_id and entry["read_only"]:
        raise AccountsOperationError(
          "read_only_account",
          "Operator seats are read-only on hosted gateways.",
          status_code=403,
        )

  prov = _require_risk_backed_provider(normalized_provider)
  if risk_user_id <= 0:
    raise AccountsOperationError(
      "identity_unresolved",
      "Signed-in session is not bound to a Risk user id.",
      status_code=400,
    )
  client = risk_client if risk_client is not None else default_risk_key_client(environ)
  if client is None:
    raise AccountsOperationError(
      "key_store_unavailable",
      "User provider key store is not configured on this gateway.",
      status_code=503,
    )
  client.set_key_status(
    risk_user_id=risk_user_id,
    provider=prov,
    fingerprint=cleaned_id,
    operation=operation,
  )
  return build_user_accounts_document(
    user_id=user_id,
    risk_user_id=risk_user_id,
    is_owner=is_owner,
    environ=environ,
    risk_client=client,
    subscription_loader=subscription_loader,
  )
