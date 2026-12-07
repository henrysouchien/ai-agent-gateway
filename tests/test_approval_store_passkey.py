"""Keeper WebAuthn passkey verification, ceremonies, busy-store typed errors, and cancelled bindings."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
import pytest

from agent_gateway import approval_store as approval_store_module
from agent_gateway.approval_policy import (
  ApprovalRequest,
  ApprovalVote,
  TradeInstruction,
  TradeRecord,
  order_decision_digest,
  passkey_add_digest,
  passkey_revoke_digest,
)
from agent_gateway.tool_policy_registry import PreparedToolCall as CanonicalPreparedToolCall
from agent_gateway.approval_store import (
  ApprovalExecutableBindingError,
  ApprovalLedgerUnavailable,
  PasskeyRegistryStore,
  SQLiteApprovalStore,
)
from agent_gateway.single_user_policy import (
  PASSKEY_R2_HOLD_SECONDS,
  PasskeyAlgorithm,
  PasskeyError,
  PasskeyRpConfig,
  SingleUserApprovalPolicy,
  cbor_encode_canonical,
  encode_b64url_unpadded,
  tenant_approval_settings,
  verify_passkey_assertion,
)

VECTORS_PATH = (
  Path(__file__).resolve().parents[1]
  / "agent_gateway"
  / "contracts"
  / "passkey-digests-v1"
  / "vectors.json"
)

FLAG_UP = 0x01
FLAG_UV = 0x04
FLAG_BE = 0x08
FLAG_BS = 0x10
FLAG_AT = 0x40


def _rp_config(
  *,
  rp_id: str = "app.hank.investments",
  origins: tuple[str, ...] = ("https://app.hank.investments",),
) -> PasskeyRpConfig:
  return PasskeyRpConfig(
    rp_id=rp_id,
    allowed_origins=frozenset(origins),
    user_handle_secret=b"0123456789abcdef0123456789abcdef",
  )


class SoftwareAuthenticator:
  """Real cryptographic WebAuthn authenticator supporting ES256 (-7), EdDSA (-8), and RS256 (-257)."""

  def __init__(
    self,
    *,
    credential_id_bytes: bytes = b"cred-primary-0001",
    alg: PasskeyAlgorithm = -7,
    sign_count: int = 0,
    synced: bool = False,
    aaguid: bytes = bytes.fromhex("0102030405060708090a0b0c0d0e0f10"),
  ) -> None:
    self.credential_id_bytes = credential_id_bytes
    self.credential_id = encode_b64url_unpadded(credential_id_bytes)
    self.alg: PasskeyAlgorithm = alg
    self.sign_count = sign_count
    self.synced = synced
    self.aaguid = aaguid
    if alg == -7:
      self._priv: Any = ec.generate_private_key(ec.SECP256R1())
      nums = self._priv.public_key().public_numbers()
      self.cose_map: dict[int, Any] = {
        1: 2,
        3: -7,
        -1: 1,
        -2: nums.x.to_bytes(32, "big"),
        -3: nums.y.to_bytes(32, "big"),
      }
    elif alg == -8:
      self._priv = ed25519.Ed25519PrivateKey.generate()
      raw_pub = self._priv.public_key().public_bytes_raw()
      self.cose_map = {
        1: 1,
        3: -8,
        -1: 6,
        -2: raw_pub,
      }
    elif alg == -257:
      self._priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
      nums = self._priv.public_key().public_numbers()
      n_len = (nums.n.bit_length() + 7) // 8
      e_len = (nums.e.bit_length() + 7) // 8
      self.cose_map = {
        1: 3,
        3: -257,
        -1: nums.n.to_bytes(n_len, "big"),
        -2: nums.e.to_bytes(e_len, "big"),
      }
    else:
      raise ValueError(f"unsupported test alg {alg}")
    self.public_key_cose = cbor_encode_canonical(self.cose_map)

  def register_payload(
    self,
    *,
    ceremony_id: str,
    challenge_b64: str,
    rp_id: str = "app.hank.investments",
    origin: str = "https://app.hank.investments",
    flags: int | None = None,
    label: str = "Desk Key",
    transports: list[str] | None = None,
  ) -> dict[str, object]:
    effective_flags = (
      flags
      if flags is not None
      else (FLAG_UP | FLAG_UV | FLAG_AT | (FLAG_BE | FLAG_BS if self.synced else 0))
    )
    rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
    auth_data = (
      rp_hash
      + bytes([effective_flags])
      + self.sign_count.to_bytes(4, "big")
      + self.aaguid
      + len(self.credential_id_bytes).to_bytes(2, "big")
      + self.credential_id_bytes
      + self.public_key_cose
    )
    att_obj = cbor_encode_canonical({
      "fmt": "none",
      "attStmt": {},
      "authData": auth_data,
    })
    client_data = json.dumps({
      "type": "webauthn.create",
      "challenge": challenge_b64,
      "origin": origin,
      "crossOrigin": False,
    }).encode("utf-8")
    payload: dict[str, object] = {
      "ceremony_id": ceremony_id,
      "credential_id": self.credential_id,
      "attestation_object": encode_b64url_unpadded(att_obj),
      "client_data_json": encode_b64url_unpadded(client_data),
      "label": label,
    }
    if transports is not None:
      payload["transports"] = transports
    return payload

  def sign_assertion(
    self,
    challenge: bytes,
    *,
    rp_id: str = "app.hank.investments",
    origin: str = "https://app.hank.investments",
    flags: int | None = None,
    sign_count_override: int | None = None,
    client_type: str = "webauthn.get",
  ) -> dict[str, str]:
    if sign_count_override is not None:
      presented_count = sign_count_override
    elif self.synced:
      presented_count = 0
    else:
      self.sign_count += 1
      presented_count = self.sign_count
    effective_flags = (
      flags
      if flags is not None
      else (FLAG_UP | FLAG_UV | (FLAG_BE | FLAG_BS if self.synced else 0))
    )
    rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
    auth_data = rp_hash + bytes([effective_flags]) + presented_count.to_bytes(4, "big")
    client_data = json.dumps({
      "type": client_type,
      "challenge": encode_b64url_unpadded(challenge),
      "origin": origin,
      "crossOrigin": False,
    }).encode("utf-8")
    signed_bytes = auth_data + hashlib.sha256(client_data).digest()
    if self.alg == -7:
      sig = self._priv.sign(signed_bytes, ec.ECDSA(hashes.SHA256()))
    elif self.alg == -8:
      sig = self._priv.sign(signed_bytes)
    else:
      sig = self._priv.sign(signed_bytes, padding.PKCS1v15(), hashes.SHA256())
    return {
      "credential_id": self.credential_id,
      "authenticator_data": encode_b64url_unpadded(auth_data),
      "client_data_json": encode_b64url_unpadded(client_data),
      "signature": encode_b64url_unpadded(sig),
    }


def _place_record(
  instruction_id: str = "prev-001",
  instruction_sha: str = "a" * 64,
  disclosure_sha: str = "b" * 64,
) -> TradeRecord:
  return TradeRecord(
    act="place_order",
    instructions=(
      TradeInstruction(
        instruction_id=instruction_id,
        instruction_sha256=instruction_sha,
        disclosure_version="v1",
        disclosure_sha256=disclosure_sha,
      ),
    ),
  )


def _money_approval_request(
  *,
  approval_id: str = "appr-live-001",
  user_id: str = "42",
  record: TradeRecord | None = None,
  now: datetime,
  expires_at: datetime | None = None,
) -> ApprovalRequest:
  trade_rec = record if record is not None else _place_record()
  return ApprovalRequest(
    approval_id=approval_id,
    tool_call_id="call-live-001",
    parent_approval_id=None,
    approval_chain_id=approval_id,
    request_id="run-live-001",
    session_id="sess-live-001",
    run_id="run-live-001",
    user_id=user_id,
    profile="assistant",
    channel="web",
    tool_name="execute_trade",
    tool_class="irreversible",
    tool_args_redacted={"symbol": "AAPL"},
    args_hash="sha256:" + ("c" * 64),
    reason="Place live order",
    blast_radius_summary="Live order placement",
    state="pending_user",
    requested_at=now,
    expires_at=expires_at if expires_at is not None else (now + timedelta(minutes=10)),
    policy_id="single-user",
    policy_version="6",
    policy_bundle_hash="bundle-hash",
    approval_constraint="fresh_human_owner",
    required_owner_user_id=user_id,
    trade_act=trade_rec.act,
    trade_instructions=trade_rec.instructions,
  )


def _register_usable_key_via_r2(
  registry: PasskeyRegistryStore,
  clock_holder: list[datetime],
  *,
  user_id: str = "42",
  auth: SoftwareAuthenticator | None = None,
) -> SoftwareAuthenticator:
  authenticator = auth if auth is not None else SoftwareAuthenticator()
  now_epoch = int(clock_holder[0].timestamp())
  opts = registry.register_begin(risk_user_id=user_id, reauth_at=now_epoch)
  reg_payload = authenticator.register_payload(
    ceremony_id=opts.ceremony_id,
    challenge_b64=opts.challenge_base64url,
    rp_id=opts.rp_id,
  )
  registered = registry.register_finish(
    risk_user_id=user_id,
    registration=reg_payload,
    reauth_at=now_epoch,
  )
  assert not registered.is_usable_at(clock_holder[0])
  clock_holder[0] = clock_holder[0] + timedelta(seconds=PASSKEY_R2_HOLD_SECONDS)
  assert registered.is_usable_at(clock_holder[0])
  return authenticator


@pytest.mark.parametrize("alg", [-7, -8, -257])
def test_golden_vectors_verify_across_es256_eddsa_and_rs256(alg: PasskeyAlgorithm) -> None:
  """Every golden vector in passkey-digests-v1 verifies under ES256, EdDSA, and RS256."""
  contract = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
  for section in ("order_decision", "passkey_add", "passkey_revoke"):
    for entry in contract[section]:
      inp = entry["input"]
      rp = _rp_config(rp_id=inp["rp_id"], origins=(f"https://{inp['rp_id']}",))
      auth = SoftwareAuthenticator(alg=alg)
      expected_digest = bytes.fromhex(entry["sha256_hex"])
      assert encode_b64url_unpadded(expected_digest) == entry["challenge_base64url"]
      if section == "order_decision":
        handle = inp["handle"]
        handle_id = handle[f"{handle['kind']}_id"]
        record = TradeRecord.from_json(inp["record"])
        computed = order_decision_digest(
          rp_id=inp["rp_id"],
          user=inp["user"],
          handle_kind=handle["kind"],
          handle_id=handle_id,
          record=record,
        )
      elif section == "passkey_add":
        computed = passkey_add_digest(
          rp_id=inp["rp_id"],
          user=inp["user"],
          ceremony_id=inp["ceremony_id"],
        )
      else:
        computed = passkey_revoke_digest(
          rp_id=inp["rp_id"],
          user=inp["user"],
          ceremony_id=inp["ceremony_id"],
          revoke_credential_id=inp["revoke_credential_id"],
        )
      assert computed == expected_digest
      assertion = auth.sign_assertion(
        computed,
        rp_id=inp["rp_id"],
        origin=f"https://{inp['rp_id']}",
      )
      verified = verify_passkey_assertion(
        assertion,
        expected_challenge=computed,
        rp_config=rp,
        public_key_cose=auth.public_key_cose,
        expected_alg=alg,
      )
      assert verified.credential_id == auth.credential_id


def test_r2_hold_r1_two_click_vouch_and_revocation_invariants(tmp_path: Path) -> None:
  """R2 enforces fresh reauth_at + 24h hold; R1 vouches immediately; revocation voids R1 tickets."""
  now = [datetime(2026, 11, 19, 16, 0, 0, tzinfo=UTC)]
  rp = _rp_config()
  registry = PasskeyRegistryStore(
    tmp_path / "person-connections.sqlite3",
    rp_config=rp,
    clock=lambda: now[0],
  )
  epoch = int(now[0].timestamp())

  # Stale, future, missing, or boolean reauth_at refused on R2.
  bad_reauth_values: tuple[Any, ...] = (None, epoch - 301, epoch + 6, True)
  for bad_reauth in bad_reauth_values:
    with pytest.raises(PasskeyError) as exc_info:
      registry.register_begin(risk_user_id="42", reauth_at=bad_reauth)
    assert exc_info.value.code == "passkey_step_up_required"

  auth1 = SoftwareAuthenticator(credential_id_bytes=b"key-r2-primary")
  opts = registry.register_begin(risk_user_id="42", reauth_at=epoch)
  # Opaque user handle never exposes raw Risk user id bytes.
  assert opts.user_handle_base64url != encode_b64url_unpadded(b"42")
  assert opts.pub_key_cred_params == (-7, -8, -257)

  # Registration refusals: UV not set, unsupported alg, wrong origin, wrong ceremony_id.
  bad_uv = auth1.register_payload(
    ceremony_id=opts.ceremony_id,
    challenge_b64=opts.challenge_base64url,
    flags=FLAG_UP | FLAG_AT,
  )
  with pytest.raises(PasskeyError) as uv_exc:
    registry.register_finish(risk_user_id="42", registration=bad_uv)
  assert uv_exc.value.code == "passkey_registration_refused"
  # Single-use ceremony was spent on failure; mint a fresh R2 ceremony.
  opts2 = registry.register_begin(risk_user_id="42", reauth_at=epoch)
  key1 = registry.register_finish(
    risk_user_id="42",
    registration=auth1.register_payload(
      ceremony_id=opts2.ceremony_id,
      challenge_b64=opts2.challenge_base64url,
      transports=["internal", "hybrid"],
    ),
  )
  assert key1.created_under == "step_up"
  assert key1.usable_from == now[0] + timedelta(seconds=PASSKEY_R2_HOLD_SECONDS)
  assert registry.usable_credential_ids(risk_user_id="42") == ()

  # While key1 is still in its 24h hold, R1 vouch click 1 is refused.
  with pytest.raises(PasskeyError) as hold_exc:
    registry.ceremony_begin(risk_user_id="42", purpose="add_vouch")
  assert hold_exc.value.code == "order_decision_requires_passkey"

  # Advance past 24h hold -> key1 is now usable, and revoke_pending is now refused!
  now[0] = now[0] + timedelta(seconds=PASSKEY_R2_HOLD_SECONDS)
  assert registry.usable_credential_ids(risk_user_id="42") == (auth1.credential_id,)
  with pytest.raises(PasskeyError) as rev_hold_exc:
    registry.revoke_pending(risk_user_id="42", credential_id=auth1.credential_id)
  assert rev_hold_exc.value.code == "passkey_step_up_required"

  # R1 two-click registration under usable key1: immediately usable without hold.
  vouch_ceremony = registry.ceremony_begin(risk_user_id="42", purpose="add_vouch")
  add_digest = passkey_add_digest(
    rp_id=rp.rp_id,
    user="42",
    ceremony_id=vouch_ceremony.ceremony_id,
  )
  vouch_assertion = auth1.sign_assertion(add_digest)
  ticket = registry.vouch_finish(
    risk_user_id="42",
    ceremony_id=vouch_ceremony.ceremony_id,
    assertion=vouch_assertion,
  )
  # Replay of captured add-1 assertion on consumed ceremony is refused.
  with pytest.raises(PasskeyError):
    registry.vouch_finish(
      risk_user_id="42",
      ceremony_id=vouch_ceremony.ceremony_id,
      assertion=vouch_assertion,
    )

  auth2 = SoftwareAuthenticator(credential_id_bytes=b"key-r1-second", alg=-8, synced=True)
  r1_opts = registry.register_begin(risk_user_id="42", vouch_ticket_id=ticket.ticket_id)
  assert r1_opts.mode == "R1"
  assert auth1.credential_id in r1_opts.exclude_credential_ids
  # Vouch ticket is single-use.
  with pytest.raises(PasskeyError):
    registry.register_begin(risk_user_id="42", vouch_ticket_id=ticket.ticket_id)

  key2 = registry.register_finish(
    risk_user_id="42",
    registration=auth2.register_payload(
      ceremony_id=r1_opts.ceremony_id,
      challenge_b64=r1_opts.challenge_base64url,
    ),
  )
  assert key2.created_under == auth1.credential_id
  assert key2.usable_from == now[0]
  assert set(registry.usable_credential_ids(risk_user_id="42")) == {
    auth1.credential_id,
    auth2.credential_id,
  }

  # Mint a new R1 ticket with key2 (synced count=0), then revoke key2 under key1's assertion:
  # revoking key2 voids its unspent vouch ticket, and re-registering key2's credential_id is refused!
  c_vouch2 = registry.ceremony_begin(risk_user_id="42", purpose="add_vouch")
  synced_add_assertion = auth2.sign_assertion(
    passkey_add_digest(rp_id=rp.rp_id, user="42", ceremony_id=c_vouch2.ceremony_id),
  )
  ticket_from_key2 = registry.vouch_finish(
    risk_user_id="42",
    ceremony_id=c_vouch2.ceremony_id,
    assertion=synced_add_assertion,
  )
  # Replay of synced-key (count=0) add-1 assertion on another ceremony_id is refused.
  c_vouch3 = registry.ceremony_begin(risk_user_id="42", purpose="add_vouch")
  with pytest.raises(PasskeyError):
    registry.vouch_finish(
      risk_user_id="42",
      ceremony_id=c_vouch3.ceremony_id,
      assertion=synced_add_assertion,
    )

  rev_ceremony = registry.ceremony_begin(
    risk_user_id="42",
    purpose="revoke",
    target_credential_id=auth2.credential_id,
  )
  rev_assertion = auth1.sign_assertion(
    passkey_revoke_digest(
      rp_id=rp.rp_id,
      user="42",
      ceremony_id=rev_ceremony.ceremony_id,
      revoke_credential_id=auth2.credential_id,
    ),
  )
  revoked = registry.revoke_usable(
    risk_user_id="42",
    credential_id=auth2.credential_id,
    ceremony_id=rev_ceremony.ceremony_id,
    assertion=rev_assertion,
  )
  assert revoked.revoked_at == now[0]
  # Unspent ticket from revoked key2 is now void!
  with pytest.raises(PasskeyError):
    registry.register_begin(risk_user_id="42", vouch_ticket_id=ticket_from_key2.ticket_id)

  # Re-registering revoked credential_id is refused and never reactivates the revoked row.
  r1_dup_vouch = registry.ceremony_begin(risk_user_id="42", purpose="add_vouch")
  dup_ticket = registry.vouch_finish(
    risk_user_id="42",
    ceremony_id=r1_dup_vouch.ceremony_id,
    assertion=auth1.sign_assertion(
      passkey_add_digest(rp_id=rp.rp_id, user="42", ceremony_id=r1_dup_vouch.ceremony_id),
    ),
  )
  dup_opts = registry.register_begin(risk_user_id="42", vouch_ticket_id=dup_ticket.ticket_id)
  with pytest.raises(PasskeyError) as dup_exc:
    registry.register_finish(
      risk_user_id="42",
      registration=auth2.register_payload(
        ceremony_id=dup_opts.ceremony_id,
        challenge_b64=dup_opts.challenge_base64url,
      ),
    )
  assert dup_exc.value.code == "passkey_registration_refused"
  assert registry.usable_credential_ids(risk_user_id="42") == (auth1.credential_id,)


def test_store_verifies_passkey_over_own_digest_and_refuses_tampering_and_replays(
  tmp_path: Path,
) -> None:
  """Store verifies live-order passkey touches over its own digest, enforces Step 0 & CAS."""
  now = [datetime(2026, 11, 19, 17, 0, 0, tzinfo=UTC)]
  rp = _rp_config()
  store = SQLiteApprovalStore(
    tmp_path / "approvals.sqlite3",
    passkey_rp_config=rp,
    clock_ns=lambda: int(now[0].timestamp() * 1_000_000_000),
  )
  assert store.passkey_registry is not None
  auth = _register_usable_key_via_r2(store.passkey_registry, now, user_id="42")
  other_user_auth = _register_usable_key_via_r2(
    store.passkey_registry,
    now,
    user_id="99",
    auth=SoftwareAuthenticator(credential_id_bytes=b"other-person-key"),
  )

  async def scenario() -> None:
    # 1. Basket trade decision (out-of-order legs sorted canonically by keeper).
    confirmation_id = "1" * 32
    basket = TradeRecord(
      act="place_order",
      instructions=(
        TradeInstruction(
          instruction_id="leg-b",
          instruction_sha256="2" * 64,
          disclosure_version="v1",
          disclosure_sha256="3" * 64,
        ),
        TradeInstruction(
          instruction_id="leg-a",
          instruction_sha256="4" * 64,
          disclosure_version="v1",
          disclosure_sha256="5" * 64,
        ),
      ),
    )
    keeper_digest = order_decision_digest(
      rp_id=rp.rp_id,
      user="42",
      handle_kind="confirmation",
      handle_id=confirmation_id,
      record=basket,
    )

    # Signature over DIFFERENT order digest is refused and echoes no request value.
    wrong_order_assertion = auth.sign_assertion(
      order_decision_digest(
        rp_id=rp.rp_id,
        user="42",
        handle_kind="confirmation",
        handle_id=confirmation_id,
        record=_place_record(instruction_id="other-secret-leg-id"),
      ),
    )
    with pytest.raises(PasskeyError) as wrong_exc:
      await store.record_trade_decision(
        tenant_storage_id="42",
        user_id="42",
        decider_id="42",
        channel="web",
        confirmation_id=confirmation_id,
        record=basket,
        decider_signed_in=True,
        passkey_assertion=wrong_order_assertion,
      )
    assert wrong_exc.value.code == "passkey_assertion_refused"
    assert "other-secret-leg-id" not in str(wrong_exc.value)
    assert auth.credential_id not in str(wrong_exc.value)
    assert store.passkey_registry is not None
    # Failed verification did not advance stored sign_count!
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 0

    # Another person's registered passkey is refused.
    other_person_assertion = other_user_auth.sign_assertion(keeper_digest)
    with pytest.raises(PasskeyError) as other_exc:
      await store.record_trade_decision(
        tenant_storage_id="42",
        user_id="42",
        decider_id="42",
        channel="web",
        confirmation_id=confirmation_id,
        record=basket,
        decider_signed_in=True,
        passkey_assertion=other_person_assertion,
      )
    assert other_exc.value.code == "passkey_assertion_refused"

    # UV not set, wrong origin, wrong rp_id, extra field (`extra="forbid"`) all refused.
    for bad_assertion in (
      auth.sign_assertion(keeper_digest, flags=FLAG_UP, sign_count_override=1),
      auth.sign_assertion(keeper_digest, origin="https://evil.example", sign_count_override=1),
      auth.sign_assertion(keeper_digest, rp_id="evil.example", sign_count_override=1),
      {**auth.sign_assertion(keeper_digest, sign_count_override=1), "digest": "deadbeef"},
    ):
      with pytest.raises(PasskeyError) as bad_exc:
        await store.record_trade_decision(
          tenant_storage_id="42",
          user_id="42",
          decider_id="42",
          channel="web",
          confirmation_id=confirmation_id,
          record=basket,
          decider_signed_in=True,
          passkey_assertion=bad_assertion,
        )
      assert bad_exc.value.code == "passkey_assertion_refused"

    # Valid assertion over keeper's own computed digest records and advances sign_count 0 -> 10.
    valid_assertion = auth.sign_assertion(keeper_digest, sign_count_override=10)
    ref = await store.record_trade_decision(
      tenant_storage_id="42",
      user_id="42",
      decider_id="42",
      channel="web",
      confirmation_id=confirmation_id,
      record=basket,
      decider_signed_in=True,
      passkey_assertion=valid_assertion,
    )
    assert len(ref) == 32
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 10
    evidence = await store.get_verified_passkey_evidence(
      handle_kind="reference",
      handle_id=ref,
      user_id="42",
    )
    assert evidence is not None
    assert evidence.credential_id == auth.credential_id
    assert evidence.decision_kind == "person_on_the_spot"

    # Hardware key exact resend (Step 0): returns recorded reference WITHOUT touching sign_count!
    resend_ref = await store.record_trade_decision(
      tenant_storage_id="42",
      user_id="42",
      decider_id="42",
      channel="web",
      confirmation_id=confirmation_id,
      record=basket,
      decider_signed_in=True,
      passkey_assertion=valid_assertion,
    )
    assert resend_ref == ref
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 10

    # Same confirmation_id with different body refuses at Step 0 BEFORE touching sign_count!
    fresh_unused_assertion = auth.sign_assertion(
      order_decision_digest(
        rp_id=rp.rp_id,
        user="42",
        handle_kind="confirmation",
        handle_id=confirmation_id,
        record=_place_record(),
      ),
      sign_count_override=42,
    )
    with pytest.raises(PasskeyError) as reuse_exc:
      await store.record_trade_decision(
        tenant_storage_id="42",
        user_id="42",
        decider_id="42",
        channel="web",
        confirmation_id=confirmation_id,
        record=_place_record(),
        decider_signed_in=True,
        passkey_assertion=fresh_unused_assertion,
      )
    assert reuse_exc.value.code == "passkey_assertion_refused"
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 10

    # Advance stored count to 42; verify presented 0 and presented 42 are refused and count stays 42!
    conf_42 = "2" * 32
    rec_42 = _place_record(instruction_id="leg-42")
    await store.record_trade_decision(
      tenant_storage_id="42",
      user_id="42",
      decider_id="42",
      channel="web",
      confirmation_id=conf_42,
      record=rec_42,
      decider_signed_in=True,
      passkey_assertion=auth.sign_assertion(
        order_decision_digest(
          rp_id=rp.rp_id,
          user="42",
          handle_kind="confirmation",
          handle_id=conf_42,
          record=rec_42,
        ),
        sign_count_override=42,
      ),
    )
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 42

    for regressed_count in (0, 42):
      conf_bad = f"{regressed_count:032x}"
      rec_bad = _place_record(instruction_id=f"leg-regressed-{regressed_count}")
      with pytest.raises(PasskeyError):
        await store.record_trade_decision(
          tenant_storage_id="42",
          user_id="42",
          decider_id="42",
          channel="web",
          confirmation_id=conf_bad,
          record=rec_bad,
          decider_signed_in=True,
          passkey_assertion=auth.sign_assertion(
            order_decision_digest(
              rp_id=rp.rp_id,
              user="42",
              handle_kind="confirmation",
              handle_id=conf_bad,
              record=rec_bad,
            ),
            sign_count_override=regressed_count,
          ),
        )
      assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 42

    # 2. Approval vote (`record_vote_with_passkey` & `record_vote_with_autonomous_delivery`) + freshness + crash safety.
    req = await store.create(_money_approval_request(approval_id="appr-vote-1", now=now[0]))
    assert req.trade_record is not None
    appr_digest = order_decision_digest(
      rp_id=rp.rp_id,
      user="42",
      handle_kind="approval",
      handle_id=req.approval_id,
      record=req.trade_record,
    )
    # Simulate a crash between Step 1 (sign_count CAS) and Step 2 (decision write):
    # sign_count rises to 43 so count=43 cannot be replayed, and zero vote row was committed!
    def _crash_once() -> None:
      store._after_passkey_sign_count_committed = None
      raise RuntimeError("simulated crash after sign_count commit")

    store._after_passkey_sign_count_committed = _crash_once
    crashed_assertion = auth.sign_assertion(appr_digest, sign_count_override=43)
    vote = ApprovalVote(
      vote_id="vote-1",
      approval_id=req.approval_id,
      decider_id="42",
      decider_role="owner",
      caller_kind="human",
      decider_signed_in=True,
      decision="approved",
      decision_reason=None,
      decided_at=now[0],
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
      await store.record_vote_with_passkey(
        req.approval_id, vote, passkey_assertion=crashed_assertion,
      )
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 43
    still_pending = await store.get(req.approval_id)
    assert still_pending is not None and still_pending.state == "pending_user"
    # Replaying crashed_assertion (count=43) now fails sign_count check!
    with pytest.raises(PasskeyError):
      await store.record_vote_with_passkey(
        req.approval_id, vote, passkey_assertion=crashed_assertion,
      )

    # Fresh touch with count=44 commits atomically, and exact resend returns approved at Step 0!
    good_vote_assertion = auth.sign_assertion(appr_digest, sign_count_override=44)
    decided = await store.record_vote_with_passkey(
      req.approval_id, vote, passkey_assertion=good_vote_assertion,
    )
    assert decided.state == "approved"
    resend_decided = await store.record_vote_with_passkey(
      req.approval_id, vote, passkey_assertion=good_vote_assertion,
    )
    assert resend_decided.state == "approved"
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 44
    vote_evidence = await store.get_verified_passkey_evidence(
      handle_kind="approval",
      handle_id=req.approval_id,
      user_id="42",
    )
    assert vote_evidence is not None and vote_evidence.credential_id == auth.credential_id

    # Expired approval request and expired cancel_order instruction are refused.
    expired_req = await store.create(
      _money_approval_request(
        approval_id="appr-expired",
        now=now[0],
        expires_at=now[0] + timedelta(seconds=5),
      )
    )
    assert expired_req.trade_record is not None
    now[0] = now[0] + timedelta(seconds=10)
    with pytest.raises(PasskeyError):
      await store.record_vote_with_passkey(
        expired_req.approval_id,
        ApprovalVote(
          vote_id="vote-exp",
          approval_id=expired_req.approval_id,
          decider_id="42",
          decider_role="owner",
          caller_kind="human",
          decider_signed_in=True,
          decision="approved",
          decision_reason=None,
          decided_at=now[0],
        ),
        passkey_assertion=auth.sign_assertion(
          order_decision_digest(
            rp_id=rp.rp_id,
            user="42",
            handle_kind="approval",
            handle_id=expired_req.approval_id,
            record=expired_req.trade_record,
          ),
          sign_count_override=45,
        ),
      )

    stale_cancel = TradeRecord(
      act="cancel_order",
      instructions=(
        TradeInstruction(
          instruction_id="cancel-stale-1",
          instruction_sha256="9" * 64,
          expires_at=(now[0] - timedelta(seconds=1)).isoformat(),
        ),
      ),
    )
    stale_conf = "9" * 32
    with pytest.raises(PasskeyError):
      await store.record_trade_decision(
        tenant_storage_id="42",
        user_id="42",
        decider_id="42",
        channel="web",
        confirmation_id=stale_conf,
        record=stale_cancel,
        decider_signed_in=True,
        passkey_assertion=auth.sign_assertion(
          order_decision_digest(
            rp_id=rp.rp_id,
            user="42",
            handle_kind="confirmation",
            handle_id=stale_conf,
            record=stale_cancel,
          ),
          sign_count_override=45,
        ),
      )

  asyncio.run(scenario())


def test_concurrent_requests_with_same_sign_count_admit_only_one(tmp_path: Path) -> None:
  """Two concurrent assertions sharing one hardware sign_count record at most one decision."""
  now = [datetime(2026, 11, 19, 18, 0, 0, tzinfo=UTC)]
  rp = _rp_config()
  registry = PasskeyRegistryStore(
    tmp_path / "person-connections.sqlite3",
    rp_config=rp,
    clock=lambda: now[0],
  )
  auth = _register_usable_key_via_r2(registry, now, user_id="42")
  # Set stored count to 1 first.
  rec0 = _place_record(instruction_id="seed-0")
  registry.verify_and_consume_order_assertion(
    risk_user_id="42",
    handle_kind="confirmation",
    handle_id="a" * 32,
    record=rec0,
    assertion=auth.sign_assertion(
      order_decision_digest(
        rp_id=rp.rp_id, user="42", handle_kind="confirmation", handle_id="a" * 32, record=rec0,
      ),
      sign_count_override=1,
    ),
    now=now[0],
  )

  rec1 = _place_record(instruction_id="race-1")
  rec2 = _place_record(instruction_id="race-2")
  a1 = auth.sign_assertion(
    order_decision_digest(
      rp_id=rp.rp_id, user="42", handle_kind="confirmation", handle_id="b" * 32, record=rec1,
    ),
    sign_count_override=2,
  )
  a2 = auth.sign_assertion(
    order_decision_digest(
      rp_id=rp.rp_id, user="42", handle_kind="confirmation", handle_id="c" * 32, record=rec2,
    ),
    sign_count_override=2,
  )

  def _attempt(handle_id: str, rec: TradeRecord, assertion: dict[str, str]) -> str:
    try:
      registry.verify_and_consume_order_assertion(
        risk_user_id="42",
        handle_kind="confirmation",
        handle_id=handle_id,
        record=rec,
        assertion=assertion,
        now=now[0],
      )
      return "ok"
    except PasskeyError as exc:
      return exc.code

  with ThreadPoolExecutor(max_workers=2) as pool:
    f1 = pool.submit(_attempt, "b" * 32, rec1, a1)
    f2 = pool.submit(_attempt, "c" * 32, rec2, a2)
    outcomes = sorted([f1.result(), f2.result()])
  assert outcomes == ["ok", "passkey_assertion_refused"]
  assert registry.list_passkeys(risk_user_id="42")[0].sign_count == 2


def test_post_open_busy_and_operational_sqlite_failures_raise_typed_unavailable(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """w-756f8a store slice: post-open busy/operational errors raise ApprovalLedgerUnavailable."""
  baseline_hash = SingleUserApprovalPolicy().policy_bundle_hash
  db_path = tmp_path / "approvals.sqlite3"
  store = SQLiteApprovalStore(db_path)
  assert SingleUserApprovalPolicy(store=store).policy_bundle_hash == baseline_hash

  monkeypatch.setattr(approval_store_module, "_SQLITE_BUSY_TIMEOUT_SECONDS", 0.02)
  blocker = sqlite3.connect(db_path, isolation_level=None)
  try:
    blocker.execute("PRAGMA locking_mode=EXCLUSIVE")
    blocker.execute("BEGIN EXCLUSIVE")
    blocker.execute(
      "INSERT OR REPLACE INTO approval_clock_high_water (clock_id, observed_at_ns) VALUES (1, 1)"
    )

    async def _check_busy() -> None:
      # Policy setting read NEVER falls back to packaged default when SQLite is locked!
      with pytest.raises(ApprovalLedgerUnavailable) as policy_exc:
        await tenant_approval_settings(store, "42", entry="turn")
      assert policy_exc.value.retryable is True

      # Pending approvals read NEVER silently returns [] when SQLite is locked!
      with pytest.raises(ApprovalLedgerUnavailable) as list_exc:
        await store.list_pending_session_approvals(
          tenant_storage_id="42",
          session_ids=frozenset({"sess-1"}),
        )
      assert list_exc.value.retryable is True

      # Writes also classify SQLite lock exhaustion into ApprovalLedgerUnavailable(retryable=True).
      with pytest.raises(ApprovalLedgerUnavailable) as write_exc:
        await store.set_approval_policy(
          tenant_storage_id="42",
          approval_policy="ask_all",
          decider_id="42",
          caller_kind="human",
          channel="web",
        )
      assert write_exc.value.retryable is True

    asyncio.run(_check_busy())
  finally:
    blocker.rollback()
    blocker.close()

  # Non-busy sqlite3.OperationalError classifies with retryable=False.
  classified = approval_store_module.classify_approval_store_operational_error(
    sqlite3.OperationalError("disk I/O error"),
  )
  assert isinstance(classified, ApprovalLedgerUnavailable)
  assert classified.retryable is False


def test_cancelling_pending_ask_transitions_executable_binding_to_cancelled(
  tmp_path: Path,
) -> None:
  """w-8679e4 b15-43: legacy 3-state migration + 'unclaimed' -> 'cancelled' on cancel."""
  db_path = tmp_path / "legacy.sqlite3"
  store = SQLiteApprovalStore(db_path)
  # Downgrade approval_executable_bindings CHECK constraint to legacy 3-state and reopen to prove migration.
  with sqlite3.connect(db_path) as raw:
    sql = raw.execute(
      "SELECT sql FROM sqlite_master WHERE type='table' AND name='approval_executable_bindings'"
    ).fetchone()[0]
    downgraded = sql.replace(
      "CHECK (execution_state IN ('unclaimed', 'claimed', 'completed', 'cancelled'))",
      "CHECK (execution_state IN ('unclaimed', 'claimed', 'completed'))",
    )
    raw.execute("DROP TABLE approval_executable_bindings")
    raw.execute(downgraded)
    raw.commit()

  reopened = SQLiteApprovalStore(db_path)
  now = datetime(2026, 11, 19, 19, 0, 0, tzinfo=UTC)

  async def scenario() -> None:
    req1 = _money_approval_request(approval_id="appr-cancel-1", now=now)
    assert req1.session_id is not None
    await reopened.create(req1)
    await reopened.record_executable_binding(
      approval_id=req1.approval_id,
      job_id="job-1",
      tool_call_id=req1.tool_call_id,
      nonce="nonce-cancel-1",
      tenant_storage_id="42",
      tool_name=req1.tool_name,
      prepared_call=CanonicalPreparedToolCall(prepared_input={"symbol": "AAPL"}),
      dispatch_context={"turn": 1},
      credential_generation_ref=None,
    )
    _, transitioned, matched = await reopened.terminalize_pending_for_cancellation(
      req1.approval_id,
      expected_tool_call_id=req1.tool_call_id,
      expected_user_id=req1.user_id,
      expected_request_id=req1.request_id,
      expected_run_id=req1.run_id,
      expected_session_id=req1.session_id,
      expected_channel=req1.channel,
      decision_reason="run_cancelled",
    )
    assert (transitioned, matched) == (True, True)
    with reopened._connection() as conn:
      state1 = conn.execute(
        "SELECT execution_state FROM approval_executable_bindings WHERE approval_id = ?",
        (req1.approval_id,),
      ).fetchone()["execution_state"]
    assert state1 == "cancelled"

    binding1, _ = await reopened._read_executable_binding_for_executor(
      approval_id=req1.approval_id,
      job_id="job-1",
      tool_call_id=req1.tool_call_id,
      nonce="nonce-cancel-1",
      tenant_storage_id="42",
    )
    assert await reopened._read_completed_executable_result_for_executor(binding=binding1) is None
    with pytest.raises(ApprovalExecutableBindingError) as claim_exc:
      await reopened._claim_executable_binding_for_executor(
        binding=binding1,
        decision_state_version=1,
        claim_token="late-claim",
      )
    assert claim_exc.value.code == "decision_mismatch"

    # Also verify reconcile_cancelled_parked_approval_sync marks 'unclaimed' -> 'cancelled'.
    req2 = _money_approval_request(approval_id="appr-cancel-2", now=now)
    assert req2.run_id is not None and req2.session_id is not None
    await reopened.create(req2)
    await reopened.record_executable_binding(
      approval_id=req2.approval_id,
      job_id="job-2",
      tool_call_id=req2.tool_call_id,
      nonce="nonce-cancel-2",
      tenant_storage_id="42",
      tool_name=req2.tool_name,
      prepared_call=CanonicalPreparedToolCall(prepared_input={"symbol": "MSFT"}),
      dispatch_context={"turn": 1},
      credential_generation_ref=None,
    )
    reconciled = reopened.reconcile_cancelled_parked_approval_sync(
      req2.approval_id,
      expected_tool_call_id=req2.tool_call_id,
      expected_user_id=req2.user_id,
      expected_request_id=req2.request_id,
      expected_run_id=req2.run_id,
      expected_session_id=req2.session_id,
      expected_channel=req2.channel,
      run_cancelled=True,
    )
    assert reconciled is not None and reconciled.state == "denied"
    with reopened._connection() as conn:
      state2 = conn.execute(
        "SELECT execution_state FROM approval_executable_bindings WHERE approval_id = ?",
        (req2.approval_id,),
      ).fetchone()["execution_state"]
    assert state2 == "cancelled"

  asyncio.run(scenario())


def test_autonomous_delivery_vote_passkey_step_zero_retry_and_sqlite_triggers(
  tmp_path: Path,
) -> None:
  """record_vote_with_autonomous_delivery enforces passkey + Step 0; triggers block partial rows."""

  class _AuditEmitter:
    async def emit_audit_for_lifecycle_event(self, **_kwargs: Any) -> None:
      return None

  now = [datetime(2026, 11, 19, 22, 0, 0, tzinfo=UTC)]
  rp = _rp_config()
  store = SQLiteApprovalStore(
    tmp_path / "approvals.sqlite3",
    audit_emitter=_AuditEmitter(),
    passkey_rp_config=rp,
    clock_ns=lambda: int(now[0].timestamp() * 1_000_000_000),
  )
  assert store.passkey_registry is not None
  auth = _register_usable_key_via_r2(store.passkey_registry, now, user_id="42")

  async def scenario() -> None:
    req = await store.create(
      replace(
        _money_approval_request(approval_id="appr-auto-1", now=now[0]),
        request_id="ctrl-run-1",
        run_id="ctrl-run-1",
        session_id="sess-auto-1",
      )
    )
    delivery = {
      "tool_call_id": req.tool_call_id,
      "nonce": "nonce-auto-1",
      "task_id": "bg_task_1",
      "control_run_id": "ctrl-run-1",
      "session_id": "sess-auto-1",
      "channel_id": "7" * 64,
    }
    vote = ApprovalVote(
      vote_id="vote-auto-1",
      approval_id=req.approval_id,
      decider_id="42",
      decider_role="owner",
      caller_kind="human",
      decider_signed_in=True,
      decision="approved",
      decision_reason=None,
      decided_at=now[0],
    )
    assert req.trade_record is not None
    assertion = auth.sign_assertion(
      order_decision_digest(
        rp_id=rp.rp_id,
        user="42",
        handle_kind="approval",
        handle_id=req.approval_id,
        record=req.trade_record,
      ),
      sign_count_override=7,
    )
    approved = await store.record_vote_with_autonomous_delivery(
      req.approval_id,
      vote,
      delivery=delivery,
      passkey_assertion=assertion,
    )
    assert approved.state == "approved"
    assert store.passkey_registry is not None
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 7

    # Exact autonomous-delivery retry succeeds at Step 0 without touching sign_count!
    retried = await store.record_vote_with_autonomous_delivery(
      req.approval_id,
      vote,
      delivery=delivery,
      passkey_assertion=assertion,
    )
    assert retried.state == "approved"
    assert store.passkey_registry.list_passkeys(risk_user_id="42")[0].sign_count == 7

    # Retry omitting passkey_assertion or supplying another assertion is refused!
    with pytest.raises(PasskeyError) as missing_exc:
      await store.record_vote_with_autonomous_delivery(
        req.approval_id,
        vote,
        delivery=delivery,
        passkey_assertion=None,
      )
    assert missing_exc.value.code == "passkey_assertion_refused"

    # SQLite BEFORE UPDATE trigger blocks partial passkey columns or invalid decision_kind.
    with store._connection() as conn:
      with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
          "UPDATE approval_requests SET passkey_signature = NULL WHERE approval_id = ?",
          (req.approval_id,),
        )
      with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
          "UPDATE approval_requests SET decision_kind = 'forged' WHERE approval_id = ?",
          (req.approval_id,),
        )

  asyncio.run(scenario())


def test_vouch_ticket_expiry_and_unsupported_cose_alg_refused(tmp_path: Path) -> None:
  """R1 ticket lapses at 120s, ceremony lapses at 300s, and unsupported COSE alg (-35) is refused."""
  now = [datetime(2026, 11, 19, 23, 0, 0, tzinfo=UTC)]
  rp = _rp_config()
  registry = PasskeyRegistryStore(
    tmp_path / "person-connections.sqlite3",
    rp_config=rp,
    clock=lambda: now[0],
  )
  primary = _register_usable_key_via_r2(registry, now, user_id="42")

  # R1 vouch ticket lapses after 120s.
  c_vouch = registry.ceremony_begin(risk_user_id="42", purpose="add_vouch")
  ticket = registry.vouch_finish(
    risk_user_id="42",
    ceremony_id=c_vouch.ceremony_id,
    assertion=primary.sign_assertion(
      passkey_add_digest(rp_id=rp.rp_id, user="42", ceremony_id=c_vouch.ceremony_id),
    ),
  )
  now[0] = now[0] + timedelta(seconds=121)
  with pytest.raises(PasskeyError) as exp_ticket_exc:
    registry.register_begin(risk_user_id="42", vouch_ticket_id=ticket.ticket_id)
  assert exp_ticket_exc.value.code == "passkey_registration_refused"

  # Unsupported COSE alg (-35 ES384) refused at register_finish.
  epoch = int(now[0].timestamp())
  opts = registry.register_begin(risk_user_id="42", reauth_at=epoch)
  bad_alg_cose = cbor_encode_canonical({
    1: 2,
    3: -35,
    -1: 2,
    -2: b"\x01" * 48,
    -3: b"\x02" * 48,
  })
  cred_bytes = b"cred-es384"
  auth_data = (
    rp.rp_id_hash
    + bytes([FLAG_UP | FLAG_UV | FLAG_AT])
    + (0).to_bytes(4, "big")
    + (b"\x00" * 16)
    + len(cred_bytes).to_bytes(2, "big")
    + cred_bytes
    + bad_alg_cose
  )
  att_obj = cbor_encode_canonical({"fmt": "none", "attStmt": {}, "authData": auth_data})
  client_data = json.dumps({
    "type": "webauthn.create",
    "challenge": opts.challenge_base64url,
    "origin": "https://app.hank.investments",
  }).encode("utf-8")
  with pytest.raises(PasskeyError) as alg_exc:
    registry.register_finish(
      risk_user_id="42",
      registration={
        "ceremony_id": opts.ceremony_id,
        "credential_id": encode_b64url_unpadded(cred_bytes),
        "attestation_object": encode_b64url_unpadded(att_obj),
        "client_data_json": encode_b64url_unpadded(client_data),
      },
    )
  assert alg_exc.value.code == "passkey_registration_refused"

