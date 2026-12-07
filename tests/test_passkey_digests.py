"""What a passkey touch signs: the keeper's digests against the tracked vectors."""

from __future__ import annotations

import base64
import hashlib
import json
from importlib import resources

import pytest

from agent_gateway.approval_policy import (
  TradeInstruction,
  TradeRecord,
  order_decision_digest,
  passkey_add_digest,
  passkey_revoke_digest,
)


def _vectors() -> dict:
  path = resources.files("agent_gateway") / "contracts" / "passkey-digests-v1" / "vectors.json"
  return json.loads(path.read_text(encoding="utf-8"))


def _order_digest(given: dict) -> bytes:
  handle = dict(given["handle"])
  kind = handle.pop("kind")
  (handle_id,) = handle.values()
  return order_decision_digest(
    rp_id=given["rp_id"],
    user=given["user"],
    handle_kind=kind,
    handle_id=handle_id,
    record=TradeRecord.from_json(given["record"]),
  )


_DIGEST_OF = {
  "order_decision": _order_digest,
  "passkey_add": lambda given: passkey_add_digest(**given),
  "passkey_revoke": lambda given: passkey_revoke_digest(**given),
}


def _cases() -> list:
  vectors = _vectors()
  return [
    pytest.param(group, vector, id=f"{group}: {vector['name']}")
    for group in _DIGEST_OF
    for vector in vectors[group]
  ]


@pytest.mark.parametrize("group, vector", _cases())
def test_the_keeper_signs_the_bytes_the_vector_states(group: str, vector: dict) -> None:
  stated = hashlib.sha256(vector["canonical_utf8"].encode("utf-8")).digest()
  digest = _DIGEST_OF[group](vector["input"])

  assert digest == stated
  assert digest.hex() == vector["sha256_hex"]
  # The browser's clientDataJSON carries the challenge as unpadded base64url.
  assert base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii") == vector["challenge_base64url"]


def _placement(**changes) -> bytes:
  leg = {
    "instruction_id": "preview-1",
    "instruction_sha256": "11" * 32,
    "disclosure_version": "v1",
    "disclosure_sha256": "22" * 32,
  }
  given = {
    "rp_id": "app.example.test",
    "user": "7",
    "handle_kind": "confirmation",
    "handle_id": "0123456789abcdef0123456789abcdef",
    "record": TradeRecord(act="place_order", instructions=(TradeInstruction(**leg),)),
  }
  if "leg" in changes:
    given["record"] = TradeRecord(
      act="place_order", instructions=(TradeInstruction(**{**leg, **changes.pop("leg")}),),
    )
  return order_decision_digest(**{**given, **changes})


def test_a_touch_over_one_decision_signs_no_other() -> None:
  signed = _placement()

  others = [
    _placement(user="8"),
    _placement(rp_id="other.example.test"),
    _placement(handle_id="fedcba9876543210fedcba9876543210"),
    # The same id as an approval's is another decision.
    _placement(handle_kind="approval"),
    _placement(leg={"instruction_id": "preview-2"}),
    _placement(leg={"instruction_sha256": "33" * 32}),
    _placement(leg={"disclosure_sha256": "44" * 32}),
  ]

  assert signed not in others
  assert len(set(others)) == len(others)
  # What is not signed: the disclosure's version rides with its digest.
  assert _placement(leg={"disclosure_version": "v2"}) == signed


@pytest.mark.parametrize("user", ["007", "0", "-7", "7 ", "henry", ""])
def test_a_user_that_is_not_risks_canonical_id_has_no_digest(user: str) -> None:
  with pytest.raises(ValueError):
    _placement(user=user)
  with pytest.raises(ValueError):
    passkey_add_digest(rp_id="app.example.test", user=user, ceremony_id="c1")
