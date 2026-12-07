"""The claim-signing authority a placed runtime installs, and its claims' verification.

The authority comes from the real launch boundary (`run_gateway_server`) over a
real minted bundle: the bundle's path in the environment and its delegated claim
key on the one-shot descriptor, as `deploy/user-runtime/user_runtime_boot.py`
hands them. All keys are disposable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import pytest
from hank_contracts.agent_api import AGENT_API_CLAIM_ENV_VARS
from hank_contracts.user_claims import derive_user_claim_key
from hank_model_transport.user_runtime_credentials import (
  USER_RUNTIME_CREDENTIALS_FILE_ENV,
  DeskReplica,
  UserRuntimeCredentials,
  UserRuntimeIdentity,
  mint_user_runtime_credentials,
  write_user_runtime_credentials,
)

from agent_gateway import gateway_server
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority

ORG_CLAIM_KEY = "disposable-org-claim-key-for-placed-authority-tests"
# The ids the placed witness recorded: the roster login id and the Risk user id.
PLACED_LOGIN_ID = "henry"
PLACED_RISK_USER_ID = 1
PLACED_EMAIL = "henry@example.test"


def placed_bundle(
  *, slug: str = PLACED_LOGIN_ID, risk_user_id: int = PLACED_RISK_USER_ID,
  email: str = PLACED_EMAIL,
) -> UserRuntimeCredentials:
  return mint_user_runtime_credentials(
    org_claim_key=ORG_CLAIM_KEY,
    identity=UserRuntimeIdentity(
      slug=slug, email=email, risk_user_id=risk_user_id, role="owner", capabilities=(),
    ),
    storage_id=str(risk_user_id), generation=1,
    desk=DeskReplica("file:///replica", None, None, None, None),
  )


def _served_authority(monkeypatch: pytest.MonkeyPatch, key: str) -> GatewayClaimSigningAuthority:
  """The authority `run_gateway_server` installs for `key`, with serving stubbed out.

  The process hardening (`harden_claim_signing_process_boundary`: no core dumps, and on Linux
  `PR_SET_DUMPABLE` 0) is skipped: it is permanent for the process, and this process is the
  pytest worker, whose children could no longer read its `/proc/<pid>/environ` in any later
  test. test_gateway_server proves the hardening in a child interpreter.
  """

  class _Config:
    def __init__(self, app: str, **kwargs: object) -> None:
      pass

    def load(self) -> None:
      pass

  class _Server:
    def __init__(self, config: _Config) -> None:
      self.started = True

    def run(self) -> None:
      pass

  installed: list[GatewayClaimSigningAuthority] = []
  monkeypatch.setattr(gateway_server.uvicorn, "Config", _Config)
  monkeypatch.setattr(gateway_server.uvicorn, "Server", _Server)
  monkeypatch.setattr(gateway_server, "install_gateway_claim_signing_authority", installed.append)
  monkeypatch.setattr(gateway_server, "harden_claim_signing_process_boundary", lambda: None)
  read_fd, write_fd = os.pipe()
  os.write(write_fd, key.encode("utf-8"))
  os.close(write_fd)
  gateway_server.run_gateway_server(claim_signing_key_fd=read_fd)
  [authority] = installed
  return authority


def placed_claim_authority(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle: UserRuntimeCredentials | None = None,
) -> GatewayClaimSigningAuthority:
  """The authority a placed runtime installs for `bundle`'s one person."""
  bundle = bundle or placed_bundle()
  path = tmp_path / "user-runtime-bundle.json"
  write_user_runtime_credentials(bundle, path)
  monkeypatch.setenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, str(path))
  return _served_authority(monkeypatch, bundle.claim_signing.key)


def shared_claim_authority(monkeypatch: pytest.MonkeyPatch) -> GatewayClaimSigningAuthority:
  """The authority a shared (trusted-local) gateway installs: the organization key, no bundle."""
  monkeypatch.delenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, raising=False)
  return _served_authority(monkeypatch, ORG_CLAIM_KEY)


def claim_fields(claim: Mapping[str, str]) -> dict[str, str]:
  return {field: claim[env_name] for field, env_name in AGENT_API_CLAIM_ENV_VARS.items()}


def verified_by_org_key_holder(claim: Mapping[str, str]) -> dict[str, Any] | None:
  """Verify as a holder of the organization key does, with the gateway's own helpers.

  The organization key itself first, then the key derived for the exact
  (user_id, user_email) the claim names: a claim under a delegated key verifies
  only when it names the person that key was derived for.
  """
  fields = claim_fields(claim)
  direct = GatewayClaimSigningAuthority(ORG_CLAIM_KEY).verify_user_claim(fields)
  if direct is not None:
    return direct
  derived = derive_user_claim_key(ORG_CLAIM_KEY, fields["user_id"], fields["user_email"])
  return GatewayClaimSigningAuthority(derived).verify_user_claim(fields)
