from __future__ import annotations

import sys
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any


def fake_identity_resolver(
  user_id,
  *,
  risk_user_id=None,
  user_email=None,
  role=None,
  channel=None,
  **_kwargs,
):
  numeric_id = int(risk_user_id or (user_id if str(user_id).isdecimal() else 0))
  owner = str(numeric_id) if numeric_id else str(user_id)
  slug = str(user_id) if str(user_id) != owner or not numeric_id else None
  aliases = (owner,)
  if risk_user_id:
    aliases = tuple(dict.fromkeys(value for value in (owner, slug, user_email) if value))
  return SimpleNamespace(
    owner_user_id=owner,
    raw_user_id=str(user_id),
    user_slug=slug,
    risk_user_id=numeric_id,
    user_email=user_email,
    aliases=aliases,
    role=role,
    channel=channel,
    identity_status=(
      "risk_user_id_authoritative" if risk_user_id
      else "numeric_user_id" if numeric_id
      else "legacy_user_id_fallback"
    ),
  )


def fake_mcp_user_key_lookup(
  user_id: str | None,
  user_email: str | None = None,
  *,
  run_role: str | None = None,
  run_capabilities: Collection[str] | None = None,
) -> dict[str, Any]:
  """The shared gateway roster's `mcp` row for an owner, in `user_identity.get_mcp_user_key_entry`'s shape.

  `run_role` and `run_capabilities` select only a placed runtime's children row; a roster row is the same
  whatever they are, so this one is too. A test of placed narrowing uses the real lookup over a bundle.
  """
  _ = run_role, run_capabilities
  slug = str(user_id)
  return {
    "key": "test-mcp-key",
    "slug": slug,
    "email": user_email,
    "risk_user_id": int(slug) if slug.isdecimal() else None,
    "channel": "mcp",
    "role": "owner",
  }


def _modules_holding(fakes: Mapping[str, object]) -> set[tuple[ModuleType, str]]:
  return {
    (module, name)
    for module in list(sys.modules.values())
    if isinstance(module, ModuleType)
    for name, fake in fakes.items()
    if vars(module).get(name) is fake
  }


@contextmanager
def fake_user_identity() -> Iterator[None]:
  """Make `user_identity`'s identity resolver and `mcp` key lookup these fakes inside the block only.

  The product reads both from `user_identity` when it builds an app (`api.app.factory.create_app`). A
  module first imported inside the block copies the fake with `from user_identity import ...`
  (`agent.autonomous.mcp_config`), which undoing a patch of `user_identity` never reaches; on exit every
  module-level binding of a fake made inside the block is the real function again.
  """
  import user_identity

  fakes = {
    "resolve_canonical_user_identity": fake_identity_resolver,
    "get_mcp_user_key_entry": fake_mcp_user_key_lookup,
  }
  reals = {name: getattr(user_identity, name) for name in fakes}
  held_before = _modules_holding(fakes)
  for name, fake in fakes.items():
    setattr(user_identity, name, fake)
  try:
    yield
  finally:
    for module, name in _modules_holding(fakes) - held_before:
      setattr(module, name, reals[name])
