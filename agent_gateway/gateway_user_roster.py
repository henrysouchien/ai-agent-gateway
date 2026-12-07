"""The GATEWAY_USER_KEYS row rules, as one pure function.

``api/auth.py`` calls `parse_roster_entries` at import to build the gateway's key maps, and
``scripts/provision_ai_excel_addin_ssm.py`` calls it (in a child process from a pinned tree) to
refuse a roster the gateway would refuse. Nothing here reads the environment, the filesystem or
the network, so a caller can parse a candidate roster without the gateway's other import-time reads.

Refusals are `SystemExit` with a message that names the entry index, slug or field, as the gateway
always has. A malformed email is echoed, as before; `key` is never echoed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection

from hank_model_transport.user_runtime_credentials import (
  ALLOWED_PER_USER_CHANNELS,
  USER_RUNTIME_ROLES,
  InvalidUserRuntimeRole,
  parse_user_runtime_role,
)

from .session_capabilities import SHARED_COMMUNITY_SUBJECT_CAPABILITY, normalize_session_capabilities
from .user_identity_mapping import StorageIdentityFinding, parse_storage_identity


GatewayUserKeyIdentity = dict[str, object]


def full_hash(key: str) -> str:
  """Full SHA-256 hex digest used by resolver dispatch maps."""
  return hashlib.sha256(key.encode("utf-8")).hexdigest()


def parse_user_slug(value: object) -> str:
  try:
    identity = parse_storage_identity(value)
    if identity.form != "legacy":
      raise StorageIdentityFinding(value, "gateway user slug must use legacy form")
  except StorageIdentityFinding as exc:
    raise SystemExit(f"GATEWAY_USER_KEYS slug format: {value}") from exc
  return identity.storage_id


def parse_roster_entries(
  entries: object,
  *,
  user_runtime: bool = False,
  web_bundle_slug: Callable[[], str] | None = None,
) -> tuple[set[str], dict[str, str], dict[str, GatewayUserKeyIdentity]]:
  """Parse a decoded GATEWAY_USER_KEYS array into (keys, hash -> channel, hash -> identity).

  `user_runtime` is true when the rows come from a placed runtime's credential bundle, which words
  two refusals differently. `web_bundle_slug` is set only for a web bundle: it yields the slug every
  row carries, in place of the roster's legacy-slug rule.
  """
  keys: set[str] = set()
  hash_to_channel: dict[str, str] = {}
  hash_to_user_id: dict[str, GatewayUserKeyIdentity] = {}
  # The first non-community row of each risk_user_id: (entry index, identity). Every later such row must agree.
  person_rows: dict[int, tuple[int, GatewayUserKeyIdentity]] = {}
  if not isinstance(entries, list):
    raise SystemExit("GATEWAY_USER_KEYS must be a JSON array")
  for index, entry in enumerate(entries):
    if not isinstance(entry, dict):
      raise SystemExit(f"GATEWAY_USER_KEYS entry {index} must be an object, not {type(entry).__name__}")
    key = entry.get("key", "")
    channel = entry.get("channel", "")
    if "user_id" in entry:
      raise SystemExit(
        "GATEWAY_USER_KEYS legacy slug-only schema is no longer supported; "
        "use v2 fields: key, channel, slug, email, risk_user_id, role"
      )
    slug = entry.get("slug", "")
    email = entry.get("email", "")
    risk_user_id = entry.get("risk_user_id")
    has_role = "role" in entry
    raw_capabilities = entry.get("capabilities", [])
    if not (key and channel and email and risk_user_id is not None and has_role):
      if user_runtime:
        raise SystemExit("GATEWAY_USER_KEYS user runtime row missing fields")
      missing = [
        name for name, present in (
          ("key", bool(key)), ("channel", bool(channel)), ("email", bool(email)),
          ("risk_user_id", risk_user_id is not None), ("role", has_role),
        ) if not present
      ]
      raise SystemExit(f"GATEWAY_USER_KEYS entry {index} (slug={slug or '?'}) missing fields: {', '.join(missing)}")
    # A row's `holder` (an older roster's word) is accepted with any value and read for nothing: a key is
    # access only, and a session is a person's only when presence is recorded (Form C section 3.1).
    if key in keys:
      raise SystemExit(f"GATEWAY_USER_KEYS duplicate key for slug={slug}")
    if channel not in ALLOWED_PER_USER_CHANNELS:
      raise SystemExit(
        f"GATEWAY_USER_KEYS channel not allowed: {channel}. "
        f"Per-user keys must use one of: {sorted(ALLOWED_PER_USER_CHANNELS)}. "
        "For web channel, set GATEWAY_API_KEY_WEB env var instead "
        "(see docs/design/gateway-web-channel-byok-refactor-task.md)."
      )
    # A web bundle's rows carry its storage-id slug; every other row keeps the roster's rule.
    slug = web_bundle_slug() if web_bundle_slug is not None else parse_user_slug(slug)
    email = str(email).strip()
    if "@" not in email:
      raise SystemExit(f"GATEWAY_USER_KEYS email format: {email}")
    if isinstance(risk_user_id, bool):
      raise SystemExit(f"GATEWAY_USER_KEYS risk_user_id must be an integer: {risk_user_id!r}")
    if isinstance(risk_user_id, int):
      risk_user_id_int = risk_user_id
    elif isinstance(risk_user_id, str):
      try:
        risk_user_id_int = int(risk_user_id.strip())
      except ValueError as exc:
        raise SystemExit(f"GATEWAY_USER_KEYS risk_user_id must be an integer: {risk_user_id!r}") from exc
    else:
      raise SystemExit(f"GATEWAY_USER_KEYS risk_user_id must be an integer: {risk_user_id!r}")
    if risk_user_id_int <= 0:
      raise SystemExit(f"GATEWAY_USER_KEYS risk_user_id must be positive: {risk_user_id_int}")
    # A stated role is exactly `owner` or `invite`: no case or whitespace folding, never read as absent.
    try:
      role = parse_user_runtime_role(entry["role"], field="role")
    except InvalidUserRuntimeRole:
      raise SystemExit(
        f"GATEWAY_USER_KEYS entry {index} (slug={slug}) role must be one of {', '.join(USER_RUNTIME_ROLES)}"
      ) from None
    raw_shared_community = entry.get("shared_community_identity", not user_runtime and channel == "discord")
    if not isinstance(raw_shared_community, bool):
      raise SystemExit(
        f"GATEWAY_USER_KEYS shared_community_identity must be a boolean for slug={slug}: {raw_shared_community!r}"
      )
    try:
      capabilities = normalize_session_capabilities(raw_capabilities)
    except ValueError as exc:
      raise SystemExit(f"GATEWAY_USER_KEYS capabilities invalid for slug={slug}: {exc}") from exc
    if raw_shared_community:
      capabilities = capabilities | frozenset({SHARED_COMMUNITY_SUBJECT_CAPABILITY})
    keys.add(key)
    key_hash = full_hash(key)
    hash_to_channel[key_hash] = channel
    identity: GatewayUserKeyIdentity = {
      "slug": slug,
      "email": email,
      "risk_user_id": risk_user_id_int,
      "role": role,
    }
    if capabilities:
      identity["capabilities"] = sorted(capabilities)
    hash_to_user_id[key_hash] = identity
    # A placed runtime's rows are built from its bundle (one person, children rows of narrower roles), not authored.
    if not user_runtime and SHARED_COMMUNITY_SUBJECT_CAPABILITY not in capabilities:
      first = person_rows.setdefault(risk_user_id_int, (index, identity))
      for field in ("slug", "email", "role", "capabilities"):
        if first[1].get(field) != identity.get(field):
          raise SystemExit(
            f"GATEWAY_USER_KEYS entries {first[0]} and {index} state one risk_user_id "
            f"but disagree on {field}"
          )
  return keys, hash_to_channel, hash_to_user_id


class MalformedRelayKeys(ValueError):
  """A `GATEWAY_RELAY_KEYS` fault, named by row and field only: never a key or a hash."""


_RELAY_KEY_HASH_DIGITS = frozenset("0123456789abcdef")
_RELAY_ROW_FIELDS = frozenset({"risk_user_id", "slug", "email", "key_sha256"})
# No key is empty: a row naming the empty string's hash would admit the empty key.
_EMPTY_KEY_SHA256 = hashlib.sha256(b"").hexdigest()


def parse_relay_key_rows(raw: str, roster_hashes: Collection[str]) -> dict[str, dict[str, object]]:
  """sha256(relay key) -> identity, from the `GATEWAY_RELAY_KEYS` rows; raises on the first fault.

  A row is exactly `{risk_user_id, slug, email, key_sha256}`: the key's hash, never the key. Any
  other field is refused, counted and not named, since a pasted key may sit in one (as name or value).
  """
  try:
    rows = json.loads(raw)
  except (ValueError, RecursionError):
    # JSONDecodeError is a ValueError; so is an integer past the interpreter's digit limit.
    # `from None`: the exception's `.doc` holds the whole value; no caller's traceback may carry it.
    raise MalformedRelayKeys("not valid JSON") from None
  if not isinstance(rows, list):
    raise MalformedRelayKeys("must be a JSON array")
  relay_map: dict[str, dict[str, object]] = {}
  for index, row in enumerate(rows):
    if not isinstance(row, dict):
      raise MalformedRelayKeys(f"row {index} must be an object")
    others = len(set(row) - _RELAY_ROW_FIELDS)
    if others:
      raise MalformedRelayKeys(
        f"row {index} has {others} field(s) besides risk_user_id, slug, email and key_sha256"
      )
    digest = row.get("key_sha256")
    if not isinstance(digest, str) or not digest.strip():
      raise MalformedRelayKeys(f"row {index} has no key_sha256")
    digest = digest.strip().lower()
    if len(digest) != 64 or not set(digest) <= _RELAY_KEY_HASH_DIGITS:
      raise MalformedRelayKeys(f"row {index} key_sha256 is not a sha256 hex digest")
    if digest == _EMPTY_KEY_SHA256:
      raise MalformedRelayKeys(f"row {index} key_sha256 is the hash of the empty key")
    if digest in roster_hashes:
      raise MalformedRelayKeys(f"row {index} key_sha256 is a roster key's hash")
    if digest in relay_map:
      raise MalformedRelayKeys(f"row {index} repeats an earlier row's key_sha256")
    try:
      slug = parse_user_slug(row.get("slug"))
    except SystemExit:
      raise MalformedRelayKeys(f"row {index} slug format") from None
    email = row.get("email")
    if not isinstance(email, str) or "@" not in email.strip():
      raise MalformedRelayKeys(f"row {index} email format")
    risk_user_id = row.get("risk_user_id")
    if type(risk_user_id) is not int or risk_user_id <= 0:
      raise MalformedRelayKeys(f"row {index} risk_user_id must be a positive integer")
    relay_map[digest] = {"slug": slug, "email": email.strip(), "risk_user_id": risk_user_id}
  return relay_map
