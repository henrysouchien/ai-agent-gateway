"""A placed runtime's claim authority signs only as the one person it was placed for.

The authority is the one the launch boundary installs over a real minted bundle;
verification is the gateway's own derive and verify helpers, as a holder of the
organization key applies them. The ids are the placed witness's: a key session
whose login id is `henry`, placed for Risk user `1`.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
from typing import Any

import pytest
from hank_contracts.agent_api import AGENT_API_CLAIM_ENV_VARS

from agent_gateway import autonomous_runner_claims as claims_module
from agent_gateway import claim_signing_authority as authority_module
from agent_gateway.claim_signing_authority import (
  ClaimSubjectNotDelegatedError,
  GatewayClaimSigningAuthority,
  gateway_user_claim_signer_identity,
  sign_gateway_user_claim,
)
from gateway_test_support.placed_claim_authority import (
  ORG_CLAIM_KEY, PLACED_EMAIL, PLACED_LOGIN_ID, PLACED_RISK_USER_ID,
  claim_fields, placed_claim_authority, shared_claim_authority, verified_by_org_key_holder,
)


def test_placed_authority_signs_as_its_one_person_under_the_risk_id_or_the_login_id(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  authority = placed_claim_authority(tmp_path, monkeypatch)
  for asked in (PLACED_LOGIN_ID, str(PLACED_RISK_USER_ID)):
    signer = authority.bind_user(user_id=asked, user_email=PLACED_EMAIL)
    # The signer stays bound to the identity its run carries.
    assert gateway_user_claim_signer_identity(signer) == (asked, PLACED_EMAIL)
    for claim in (
      sign_gateway_user_claim(signer),
      authority.sign_user_claim(user_id=asked, user_email=PLACED_EMAIL),
      authority.sign_user_claim(user_id=asked, user_email=None),
    ):
      verified = verified_by_org_key_holder(claim)
      assert verified is not None
      assert (verified["user_id"], verified["user_email"]) == (str(PLACED_RISK_USER_ID), PLACED_EMAIL)


@pytest.mark.parametrize(
  ("user_id", "user_email"),
  [
    ("2", PLACED_EMAIL),
    ("alice", "alice@example.test"),
    (PLACED_LOGIN_ID, "alice@example.test"),
    ("system:registry_fetcher", "system+registry@hank.local"),
  ],
  ids=["another Risk id", "another person", "another email", "a system principal"],
)
def test_placed_authority_refuses_anyone_else_and_signs_nothing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, user_id: str, user_email: str,
) -> None:
  authority = placed_claim_authority(tmp_path, monkeypatch)
  signed: list[dict[str, Any]] = []
  real_sign = authority_module.sign_user_claim

  def recording_sign(key: str, **kwargs: Any) -> dict[str, str]:
    signed.append(kwargs)
    return real_sign(key, **kwargs)

  monkeypatch.setattr(authority_module, "sign_user_claim", recording_sign)
  with pytest.raises(ClaimSubjectNotDelegatedError) as bound:
    authority.bind_user(user_id=user_id, user_email=user_email)
  assert bound.value.code == "claim_subject_not_delegated"
  with pytest.raises(ClaimSubjectNotDelegatedError):
    authority.sign_user_claim(user_id=user_id, user_email=user_email)
  assert signed == []


def test_shared_authority_signs_whoever_it_is_asked_to_name_exactly_as_the_key_alone_does(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The organization key: no delegated subject, and the claim is the raw signing function's."""
  authority = shared_claim_authority(monkeypatch)
  monkeypatch.setattr(claims_module, "_time_time", lambda: 1_800_000_000.0)
  monkeypatch.setattr(claims_module.secrets, "token_hex", lambda size: "ab" * size)
  for user_id, user_email in (
    (PLACED_LOGIN_ID, PLACED_EMAIL), ("2", "other@example.test"),
    ("system:registry_fetcher", "system+registry@hank.local"),
  ):
    expected = claims_module.sign_user_claim(
      ORG_CLAIM_KEY, user_id=user_id, user_email=user_email, ttl_seconds=300,
    )
    assert authority.sign_user_claim(user_id=user_id, user_email=user_email, ttl_seconds=300) == expected
    signer = authority.bind_user(user_id=user_id, user_email=user_email)
    assert sign_gateway_user_claim(signer, ttl_seconds=300) == expected
    assert expected[AGENT_API_CLAIM_ENV_VARS["user_id"]] == user_id
    assert GatewayClaimSigningAuthority(ORG_CLAIM_KEY).verify_user_claim(
      claim_fields(expected), now=1_800_000_000,
    ) is not None


_PR_GET_DUMPABLE = 3  # <linux/prctl.h>


def _dumpable() -> int:
  return ctypes.CDLL(None).prctl(_PR_GET_DUMPABLE, 0, 0, 0, 0)


@pytest.mark.skipif(
  sys.platform != "linux",
  reason="PR_SET_DUMPABLE and the /proc ptrace gate are Linux's: this runs only on the gate box",
)
def test_the_pytest_worker_stays_dumpable_after_the_placed_and_shared_authorities_are_built(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  # This process is the pytest worker that runs every later test on it. Once non-dumpable it
  # refuses its own children `/proc/<worker>/environ` for the rest of its life, which is what the
  # commit hooks under test read of the process that started them.
  before = _dumpable()
  placed_claim_authority(tmp_path, monkeypatch)
  shared_claim_authority(monkeypatch)
  assert (before, _dumpable()) == (1, 1)
