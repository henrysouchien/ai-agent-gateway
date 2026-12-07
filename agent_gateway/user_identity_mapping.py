"""Map a storage id, slug, or email to a positive risk_user_id.

One owner. The runtime bundle is the only identity when it is present;
otherwise the GATEWAY_USER_KEYS roster. Not the deployment-owner roster,
and never a legacy risk_user_id of 0.
"""
from __future__ import annotations

import os
import re
import secrets
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from hank_model_transport.user_runtime_credentials import (
  ALLOWED_PER_USER_CHANNELS,
  MalformedGatewayUserKeys,
  UserRuntimeCredentials,
  bundle_to_json,
  derive_runtime_channel_key,
  derive_runtime_relay_key,
  gateway_user_key_entries as load_gateway_user_key_entries,
  load_user_runtime_credentials,
  normalized_str,
  positive_int,
)


@dataclass(frozen=True)
class StorageIdentity:
  """A parsed desk owner, separate from its login aliases."""

  storage_id: str
  form: Literal["numeric", "legacy"]


class StorageIdentityFinding(ValueError):
  """An external desk-owner input that the storage grammar cannot admit."""

  def __init__(self, input: object, reason: str) -> None:
    self.input = input
    self.reason = reason
    super().__init__(f"storage identity Finding: {reason}: {input!r}")


_NUMERIC_STORAGE_ID_RE = re.compile(r"[1-9][0-9]*")
_LEGACY_STORAGE_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def parse_storage_identity(value: object) -> StorageIdentity:
  """Parse one canonical numeric owner or a lowercase, single-segment legacy id."""
  if type(value) is not str:
    raise StorageIdentityFinding(value, "storage id must be a string")
  if _NUMERIC_STORAGE_ID_RE.fullmatch(value) is not None:
    return StorageIdentity(value, "numeric")
  if value.isdecimal():
    raise StorageIdentityFinding(value, "numeric storage id must be canonical and positive")
  if _LEGACY_STORAGE_ID_RE.fullmatch(value) is not None:
    return StorageIdentity(value, "legacy")
  raise StorageIdentityFinding(value, "storage id must be a lowercase safe single segment")


class RunOwnerUnresolved(ValueError):
  """The identifier names no user with a positive risk_user_id."""

  def __init__(self, identifier: object, *, reason: str = "unknown") -> None:
    self.identifier = identifier
    self.reason = reason
    super().__init__(
      f"the identifier names no user with a positive risk_user_id: {identifier!r}"
    )


def risk_user_id_for(
  identifier: str,
  *,
  environ: Mapping[str, str] | None = None,
) -> int:
  """storage_id (numeric) -> int; slug/email -> roster/bundle risk_user_id; else RunOwnerUnresolved.

  Every unresolvable case is RunOwnerUnresolved. Ambiguity is raised where it
  is detected. A malformed roster is MalformedGatewayUserKeys, translated here.
  """
  if not isinstance(identifier, str):
    raise RunOwnerUnresolved(identifier, reason="unknown")
  cleaned = identifier.strip()
  storage_id = _self_mapped_storage_id(cleaned)
  if storage_id is not None:
    return storage_id
  if not cleaned:
    raise RunOwnerUnresolved(identifier, reason="unknown")
  field = "email" if "@" in cleaned else "slug"
  try:
    return mapped_risk_user_id(cleaned, field=field, environ=environ)
  except RunOwnerUnresolved:
    raise
  except MalformedGatewayUserKeys as exc:
    raise RunOwnerUnresolved(identifier, reason="malformed_roster") from exc
  except ValueError as exc:
    raise RunOwnerUnresolved(identifier, reason="unknown") from exc


_PLACED_CHILDREN_KEYS: dict[tuple[object, ...], str] = {}


def _placed_identity_row(bundle: UserRuntimeCredentials) -> dict[str, Any]:
  """The bundle user's identity fields as a roster row without a key or channel."""
  user = bundle_to_json(bundle)["user"]
  if not isinstance(user, dict):
    raise TypeError("a user runtime bundle serialises its user as an object")
  row: dict[str, Any] = {name: value for name, value in user.items() if name != "kind"}
  capabilities = row.get("capabilities")
  if isinstance(capabilities, (list, tuple)):
    row["capabilities"] = list(capabilities)
  return row


def children_role(bundle_role: str, run_role: str) -> str:
  """The role a child's key carries: the starting session's, never more than the bundle's.

  The starting role is required: no role is never the bundle's, which on a roster owner is `owner`.
  """
  if run_role not in ("owner", "invite"):
    raise ValueError("role must be exactly 'owner' or 'invite'")
  both_owner = bundle_role == "owner" and run_role == "owner"
  return bundle_role if both_owner else "invite"


def placed_children_key_row(
  bundle: UserRuntimeCredentials, run_role: str, run_capabilities: Collection[str],
) -> dict[str, Any]:
  """The bundle user's row on channel `mcp`, under a key this process made for its own children.

  The key is made once per process per (bundle user, role, capabilities) and held only here; each call
  returns a fresh row. `run_role` and `run_capabilities` are those of the session that started the run: a
  child's key opens sessions of that role and those capabilities, never the bundle's when they are more (a
  web session of a roster person is `invite` with no capabilities).
  """
  role = children_role(bundle.user.role, run_role)
  capabilities = tuple(name for name in bundle.user.capabilities if name in run_capabilities)
  identity = (bundle.user.slug, bundle.user.email, bundle.user.risk_user_id, role, capabilities)
  key = _PLACED_CHILDREN_KEYS.get(identity)
  if key is None:
    key = _PLACED_CHILDREN_KEYS.setdefault(identity, secrets.token_urlsafe(32))
  return {
    **_placed_identity_row(bundle), "role": role, "capabilities": list(capabilities),
    "channel": "mcp", "key": key,
  }


def placed_children_key_rows(bundle: UserRuntimeCredentials) -> list[dict[str, Any]]:
  """Every children row the runtime admits: one per starting session's (role, capabilities) a placement
  holds. A key session has the bundle's role and capabilities; a web session is `invite` with none."""
  rows: list[dict[str, Any]] = []
  for role in ("owner", "invite"):
    for capabilities in (bundle.user.capabilities, ()):
      row = placed_children_key_row(bundle, role, capabilities)
      if all(row["key"] != held["key"] for held in rows):
        rows.append(row)
  return rows


def placed_own_key_rows(bundle: UserRuntimeCredentials) -> list[dict[str, Any]]:
  """The rows a user runtime admits for its person's own key callers, one per channel it serves.

  A `web_only` placement has none: its one door is the web, an operator key (`derive_runtime_web_key`) that
  is no roster row. A `roster` placement has one per key channel, each under the credential derived from the
  bundle's sealed placement secret for that channel (`derive_runtime_channel_key`), which the edge presents
  for a verified caller of that channel.
  """
  if bundle.user.kind == "web_only":
    return []
  identity = _placed_identity_row(bundle)
  return [
    {
      **identity, "channel": channel,
      "key": derive_runtime_channel_key(bundle.placement_secret, channel),
    }
    for channel in sorted(ALLOWED_PER_USER_CHANNELS)
  ]


def placed_relay_key_row(bundle: UserRuntimeCredentials) -> dict[str, Any] | None:
  """The one row a `roster` runtime's relay set holds, or None for a `web_only` placement.

  The bundle user's identity on channel `relay`, role `invite` and no capabilities,
  under the credential derived from the sealed placement secret (`derive_runtime_relay_key`). It is
  loaded only into the runtime's relay map: `placed_own_key_rows` and `gateway_user_key_entries`
  never return it, so no roster map holds it.
  """
  if bundle.user.kind == "web_only":
    return None
  return {
    **_placed_identity_row(bundle), "role": "invite", "capabilities": [],
    "channel": "relay",
    "key": derive_runtime_relay_key(bundle.placement_secret),
  }


def gateway_user_key_entries(
  channel: str | None = None,
  *,
  environ: Mapping[str, str] | None = None,
  run_role: str | None = None,
  run_capabilities: Collection[str] | None = None,
) -> list[dict[str, Any]]:
  """Bundle identity, else the GATEWAY_USER_KEYS roster.

  A user runtime admits one identity, the bundle's, and holds rows for it: its children's `mcp` row
  (`placed_children_key_row`, listed first, the bundle role's and capabilities') and its own rows
  (`placed_own_key_rows`). A lookup on channel `mcp` returns only the children row of `run_role` and
  `run_capabilities`, those of the session that starts the child, and refuses without both. The shared
  gateway reads the roster. A malformed roster raises MalformedGatewayUserKeys.
  """
  env = os.environ if environ is None else environ
  bundle = load_user_runtime_credentials(env)
  normalized_channel = str(channel or "").strip()
  if bundle is not None:
    own = placed_own_key_rows(bundle)
    if normalized_channel == "mcp":
      if run_role is None:
        raise ValueError("role must be exactly 'owner' or 'invite'")
      if run_capabilities is None:
        raise ValueError("the starting session's capabilities are required")
      return [placed_children_key_row(bundle, run_role, run_capabilities)]
    entries: list[dict[str, Any]] = [
      placed_children_key_row(bundle, "owner", bundle.user.capabilities), *own,
    ]
    if not normalized_channel:
      return entries
    return [e for e in own if str(e.get("channel", "")).strip() == normalized_channel]
  entries = list(load_gateway_user_key_entries(env))
  if not normalized_channel:
    return entries
  return [
    entry
    for entry in entries
    if str(entry.get("channel", "")).strip() == normalized_channel
  ]


def validated_identity_entries(
  *,
  environ: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
  """Roster/bundle rows, each already parsed to a slug and a positive risk_user_id by the roster owner."""
  validated: list[dict[str, Any]] = []
  for entry in gateway_user_key_entries(environ=environ):
    risk_user_id = positive_int(entry["risk_user_id"])
    slug = normalized_str(entry["slug"])
    email = _normalized_email(entry.get("email"))
    validated.append({
      "slug": slug,
      "email": email,
      "risk_user_id": risk_user_id,
      "channel": normalized_str(entry.get("channel")),
      "role": normalized_str(entry.get("role")),
    })
  return validated


def mapped_risk_user_id(
  identifier: str,
  *,
  field: str,
  environ: Mapping[str, str] | None = None,
) -> int:
  """Slug or email → risk_user_id. A numeric token is still a slug here.

  Unresolvable slug/email results are RunOwnerUnresolved, including an
  ambiguous mapping raised here. A malformed roster raises MalformedGatewayUserKeys.
  """
  if field not in {"slug", "email"}:
    raise RunOwnerUnresolved(identifier, reason="unknown")
  cleaned = identifier.strip()
  if field == "email":
    cleaned = cleaned.lower()
    if "@" not in cleaned:
      raise RunOwnerUnresolved(identifier, reason="unknown")
  if not cleaned:
    raise RunOwnerUnresolved(identifier, reason="unknown")
  entries = validated_identity_entries(environ=environ)
  matched = [entry for entry in entries if entry.get(field) == cleaned]
  if not matched:
    raise RunOwnerUnresolved(identifier, reason="unknown")
  owners = {int(entry["risk_user_id"]) for entry in matched}
  if len(owners) > 1:
    raise RunOwnerUnresolved(identifier, reason="ambiguous") from ValueError(
      f"ambiguous GATEWAY_USER_KEYS {field} mapping for {cleaned!r}: "
      f"{sorted(str(owner) for owner in owners)}"
    )
  return int(matched[0]["risk_user_id"])


def entry_risk_user_id(value: object) -> int:
  """Positive int() of a roster risk_user_id, else RunOwnerUnresolved.

  Matches the historical storage-path int() rules, including acceptance of
  values int() accepts. Callers that must SystemExit translate reason.
  """
  try:
    parsed = int(value)  # type: ignore[arg-type]
  except (TypeError, ValueError) as exc:
    raise RunOwnerUnresolved(value, reason="not_integer") from exc
  if parsed <= 0:
    raise RunOwnerUnresolved(value, reason="non_positive")
  return parsed


def _self_mapped_storage_id(identifier: str) -> int | None:
  """Positive decimal storage id, else None. Non-positive decimal raises."""
  if not identifier:
    return None
  negative = identifier[0] == "-"
  digits = identifier[1:] if negative else identifier
  if not digits.isdecimal():
    return None
  parsed = int(identifier)
  if parsed <= 0:
    raise RunOwnerUnresolved(identifier, reason="non_positive")
  return parsed


def _normalized_email(value: object) -> str | None:
  if not isinstance(value, str):
    return None
  cleaned = value.strip().lower()
  return cleaned if "@" in cleaned else None


__all__ = [
  "RunOwnerUnresolved",
  "StorageIdentity",
  "StorageIdentityFinding",
  "parse_storage_identity",
  "entry_risk_user_id",
  "children_role",
  "placed_children_key_row",
  "placed_children_key_rows",
  "placed_relay_key_row",
  "gateway_user_key_entries",
  "mapped_risk_user_id",
  "risk_user_id_for",
  "validated_identity_entries",
]
