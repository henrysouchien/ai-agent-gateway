from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

from gateway_test_support.control_plane_identity import (
  fake_identity_resolver, fake_mcp_user_key_lookup, fake_user_identity,
)


def test_fake_mcp_user_key_lookup_takes_the_owner_call_shape() -> None:
  import user_identity

  def shape(function):
    return [
      (parameter.name, parameter.kind, parameter.default)
      for parameter in inspect.signature(function).parameters.values()
    ]

  assert shape(fake_mcp_user_key_lookup) == shape(user_identity.get_mcp_user_key_entry)
  # A roster row is the same whatever the starting session's role and capabilities.
  assert fake_mcp_user_key_lookup(
    "7", "owner@example.test", run_role="invite", run_capabilities=("portfolio.read",),
  ) == fake_mcp_user_key_lookup("7", "owner@example.test")


def test_fake_user_identity_leaves_the_real_lookups_bound_after_it(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  import user_identity

  real_lookup = user_identity.get_mcp_user_key_entry
  real_resolver = user_identity.resolve_canonical_user_identity
  # A product module whose first import happens inside the block copies whatever `user_identity` holds.
  source = tmp_path / "first_imported_identity_consumer.py"
  source.write_text(
    "from user_identity import get_mcp_user_key_entry, resolve_canonical_user_identity\n",
    encoding="utf-8",
  )
  spec = importlib.util.spec_from_file_location("_first_imported_identity_consumer", source)
  assert spec is not None and spec.loader is not None
  consumer = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, spec.name, consumer)

  with fake_user_identity():
    from agent.autonomous import mcp_config

    spec.loader.exec_module(consumer)
    assert consumer.get_mcp_user_key_entry is fake_mcp_user_key_lookup
    assert consumer.resolve_canonical_user_identity is fake_identity_resolver

  assert user_identity.get_mcp_user_key_entry is real_lookup
  assert user_identity.resolve_canonical_user_identity is real_resolver
  assert consumer.get_mcp_user_key_entry is real_lookup
  assert consumer.resolve_canonical_user_identity is real_resolver
  assert mcp_config.get_mcp_user_key_entry is real_lookup
