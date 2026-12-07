from __future__ import annotations

import base64
import json
import time
from types import SimpleNamespace
from uuid import uuid4

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import jwt
import pytest

from hank_contracts.subject_assertion import (
  SUBJECT_ASSERTION_AUDIENCE,
  SUBJECT_ASSERTION_ISSUER,
  SubjectAssertionError,
)
from agent_gateway import subject_assertion as subject_assertion_module
from agent_gateway.subject_assertion import (
  GatewaySubjectAssertionVerifier,
  load_subject_assertion_public_keys,
)


def _authority(
  *, replay_cache_size: int = 10_000
) -> tuple[Ed25519PrivateKey, GatewaySubjectAssertionVerifier]:
  private_key = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
  public_raw = private_key.public_key().public_bytes(
    encoding=serialization.Encoding.Raw,
    format=serialization.PublicFormat.Raw,
  )
  public_value = base64.urlsafe_b64encode(public_raw).rstrip(b"=").decode("ascii")
  keys = load_subject_assertion_public_keys(
    json.dumps({"risk-web-v1": public_value})
  )
  return private_key, GatewaySubjectAssertionVerifier(
    keys,
    replay_cache_size=replay_cache_size,
  )


def _token(
  private_key: Ed25519PrivateKey,
  *,
  subject: str = "101",
  email: str | None = "user@example.com",
  request_id: str,
  issued_at: int,
  expires_at: int,
  audience: str = SUBJECT_ASSERTION_AUDIENCE,
  extra_claims: dict[str, object] | None = None,
) -> str:
  return jwt.encode(
    {
      "schema_version": 1,
      "iss": SUBJECT_ASSERTION_ISSUER,
      "aud": audience,
      "sub": subject,
      "email": email,
      "channel": "web",
      "request_id": request_id,
      "iat": issued_at,
      "exp": expires_at,
      "jti": str(uuid4()),
      **(extra_claims or {}),
    },
    private_key,
    algorithm="EdDSA",
    headers={"kid": "risk-web-v1", "typ": "JWT"},
  )


def test_verifier_derives_subject_and_consumes_assertion_once() -> None:
  private_key, verifier = _authority()
  current = int(time.time())
  request_id = str(uuid4())
  token = _token(
    private_key,
    request_id=request_id,
    issued_at=current,
    expires_at=current + 60,
  )

  subject = verifier.verify(
    token,
    payload_user_id="101",
    payload_email=" USER@example.com ",
    payload_request_id=request_id,
    claimed_channel="web",
  )

  assert subject.user_id == "101"
  assert subject.risk_user_id == 101
  assert subject.email == "user@example.com"
  assert subject.sign_in_method is None
  with pytest.raises(SubjectAssertionError, match="replayed"):
    verifier.verify(
      token,
      payload_user_id="101",
      payload_email="user@example.com",
      payload_request_id=request_id,
      claimed_channel="web",
    )


@pytest.mark.parametrize("sign_in_method", ["google", "development", "unknown"])
def test_verifier_accepts_and_carries_sign_in_method(sign_in_method: str) -> None:
  private_key, verifier = _authority()
  current = int(time.time())
  request_id = str(uuid4())
  token = _token(
    private_key,
    request_id=request_id,
    issued_at=current,
    expires_at=current + 60,
    extra_claims={"sign_in_method": sign_in_method},
  )
  subject = verifier.verify(
    token,
    payload_user_id="101",
    payload_email="user@example.com",
    payload_request_id=request_id,
    claimed_channel="web",
  )
  assert subject.sign_in_method == sign_in_method


@pytest.mark.parametrize("sign_in_method", ["password", "", "Google", None, True, 1, [], {}])
def test_verifier_refuses_malformed_sign_in_method(sign_in_method: object) -> None:
  private_key, verifier = _authority()
  current = int(time.time())
  request_id = str(uuid4())
  token = _token(
    private_key,
    request_id=request_id,
    issued_at=current,
    expires_at=current + 60,
    extra_claims={"sign_in_method": sign_in_method},
  )
  with pytest.raises(SubjectAssertionError, match="^invalid_claims$"):
    verifier.verify(
      token,
      payload_user_id="101",
      payload_email="user@example.com",
      payload_request_id=request_id,
      claimed_channel="web",
    )


def _frozen_now(monkeypatch: pytest.MonkeyPatch) -> int:
  """Pin the verifier's clock to this second; PyJWT keeps the real one, a second apart at most."""
  now = int(time.time())
  monkeypatch.setattr(subject_assertion_module, "time", SimpleNamespace(time=lambda: float(now)))
  return now


def _verify_with_claims(
  extra_claims: dict[str, object], *, now: int, issued_at: int | None = None,
):
  private_key, verifier = _authority()
  request_id = str(uuid4())
  token = _token(
    private_key,
    request_id=request_id,
    issued_at=now if issued_at is None else issued_at,
    expires_at=now + 60,
    extra_claims=extra_claims,
  )
  return verifier.verify(
    token,
    payload_user_id="101",
    payload_email="user@example.com",
    payload_request_id=request_id,
    claimed_channel="web",
  )


def test_verifier_carries_an_accepted_reauth_time_and_methods(monkeypatch: pytest.MonkeyPatch) -> None:
  now = _frozen_now(monkeypatch)
  subject = _verify_with_claims({"reauth_at": now - 10, "reauth_amr": ["pwd", "mfa"]}, now=now)
  assert subject.reauth_at == now - 10
  assert subject.reauth_amr == ("pwd", "mfa")


def test_verifier_carries_reauth_time_without_methods(monkeypatch: pytest.MonkeyPatch) -> None:
  now = _frozen_now(monkeypatch)
  subject = _verify_with_claims({"reauth_at": now - 10}, now=now)
  assert subject.reauth_at == now - 10
  assert subject.reauth_amr is None


@pytest.mark.parametrize(
  ("reauth_offset", "iat_offset", "accepted"),
  [
    (-300, 0, True),
    (-301, 0, False),
    (5, 0, True),
    (6, 0, False),
    # Inside the clock window, but six seconds after the assertion was issued.
    (-4, -10, False),
  ],
)
def test_verifier_sets_reauth_only_inside_both_bounds(
  monkeypatch: pytest.MonkeyPatch, reauth_offset: int, iat_offset: int, accepted: bool,
) -> None:
  now = _frozen_now(monkeypatch)
  subject = _verify_with_claims(
    {"reauth_at": now + reauth_offset, "reauth_amr": ["pwd"]}, now=now, issued_at=now + iat_offset,
  )
  assert subject.user_id == "101"
  assert subject.risk_user_id == 101
  assert subject.email == "user@example.com"
  assert subject.channel == "web"
  if accepted:
    assert (subject.reauth_at, subject.reauth_amr) == (now + reauth_offset, ("pwd",))
  else:
    assert (subject.reauth_at, subject.reauth_amr) == (None, None)


@pytest.mark.parametrize(
  "claims",
  [
    {"reauth_at": "1700000000"},
    {"reauth_at": 1700000000.0},
    {"reauth_at": True},
    {"reauth_at": None},
    {"reauth_amr": "pwd"},
    {"reauth_amr": ["pwd", 1]},
    {"reauth_amr": None},
  ],
)
def test_verifier_refuses_malformed_reauth_claims(
  monkeypatch: pytest.MonkeyPatch, claims: dict[str, object],
) -> None:
  now = _frozen_now(monkeypatch)
  with pytest.raises(SubjectAssertionError, match="^invalid_claims$"):
    _verify_with_claims(claims, now=now)


def test_verifier_ignores_reauth_methods_without_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
  now = _frozen_now(monkeypatch)
  subject = _verify_with_claims({"reauth_amr": ["pwd"]}, now=now)
  assert (subject.reauth_at, subject.reauth_amr) == (None, None)


def test_verifier_without_reauth_claims_sets_none(monkeypatch: pytest.MonkeyPatch) -> None:
  now = _frozen_now(monkeypatch)
  subject = _verify_with_claims({}, now=now)
  assert (subject.reauth_at, subject.reauth_amr) == (None, None)


@pytest.mark.parametrize(
  ("override", "code"),
  [
    ({"payload_user_id": "202"}, "subject_mismatch"),
    ({"payload_email": "other@example.com"}, "email_mismatch"),
    ({"payload_request_id": str(uuid4())}, "request_id_mismatch"),
    ({"claimed_channel": "mcp"}, "channel_mismatch"),
  ],
)
def test_verifier_rejects_payload_authority_mismatch(
  override: dict[str, str],
  code: str,
) -> None:
  private_key, verifier = _authority()
  current = int(time.time())
  request_id = str(uuid4())
  token = _token(
    private_key,
    request_id=request_id,
    issued_at=current,
    expires_at=current + 60,
  )
  arguments = {
    "payload_user_id": "101",
    "payload_email": "user@example.com",
    "payload_request_id": request_id,
    "claimed_channel": "web",
    **override,
  }

  with pytest.raises(SubjectAssertionError, match=code):
    verifier.verify(token, **arguments)


def test_verifier_rejects_wrong_audience_and_expired_assertion() -> None:
  private_key, verifier = _authority()
  current = int(time.time())
  request_id = str(uuid4())

  for token in (
    _token(
      private_key,
      request_id=request_id,
      issued_at=current,
      expires_at=current + 60,
      audience="wrong-service",
    ),
    _token(
      private_key,
      request_id=request_id,
      issued_at=current - 120,
      expires_at=current - 60,
    ),
  ):
    with pytest.raises(SubjectAssertionError, match="verification_failed"):
      verifier.verify(
        token,
        payload_user_id="101",
        payload_email="user@example.com",
        payload_request_id=request_id,
        claimed_channel="web",
      )

  future_token = _token(
    private_key,
    request_id=request_id,
    issued_at=current + 60,
    expires_at=current + 90,
  )
  nbf_token = jwt.encode(
    {
      "schema_version": 1,
      "iss": SUBJECT_ASSERTION_ISSUER,
      "aud": SUBJECT_ASSERTION_AUDIENCE,
      "sub": "101",
      "email": "user@example.com",
      "channel": "web",
      "request_id": request_id,
      "iat": current,
      "nbf": current + 60,
      "exp": current + 90,
      "jti": str(uuid4()),
    },
    private_key,
    algorithm="EdDSA",
    headers={"kid": "risk-web-v1", "typ": "JWT"},
  )
  non_scalar_iat_token = jwt.encode(
    {
      "schema_version": 1,
      "iss": SUBJECT_ASSERTION_ISSUER,
      "aud": SUBJECT_ASSERTION_AUDIENCE,
      "sub": "101",
      "email": "user@example.com",
      "channel": "web",
      "request_id": request_id,
      "iat": [],
      "exp": current + 60,
      "jti": str(uuid4()),
    },
    private_key,
    algorithm="EdDSA",
    headers={"kid": "risk-web-v1", "typ": "JWT"},
  )
  inf_iat_token = jwt.encode(
    {
      "schema_version": 1,
      "iss": SUBJECT_ASSERTION_ISSUER,
      "aud": SUBJECT_ASSERTION_AUDIENCE,
      "sub": "101",
      "email": "user@example.com",
      "channel": "web",
      "request_id": request_id,
      "iat": float("inf"),
      "exp": current + 60,
      "jti": str(uuid4()),
    },
    private_key,
    algorithm="EdDSA",
    headers={"kid": "risk-web-v1", "typ": "JWT"},
  )
  for rejected_token in (future_token, nbf_token, non_scalar_iat_token, inf_iat_token):
    with pytest.raises(SubjectAssertionError, match="verification_failed"):
      verifier.verify(
        rejected_token,
        payload_user_id="101",
        payload_email="user@example.com",
        payload_request_id=request_id,
        claimed_channel="web",
      )

def test_replay_cache_fails_closed_instead_of_evicting_live_jti() -> None:
  private_key, verifier = _authority(replay_cache_size=1)
  current = int(time.time())
  request_ids = [str(uuid4()), str(uuid4())]
  tokens = [
    _token(
      private_key,
      request_id=request_id,
      issued_at=current,
      expires_at=current + 60,
    )
    for request_id in request_ids
  ]
  verifier.verify(
    tokens[0],
    payload_user_id="101",
    payload_email="user@example.com",
    payload_request_id=request_ids[0],
    claimed_channel="web",
  )

  with pytest.raises(SubjectAssertionError, match="replay_cache_saturated"):
    verifier.verify(
      tokens[1],
      payload_user_id="101",
      payload_email="user@example.com",
      payload_request_id=request_ids[1],
      claimed_channel="web",
    )
  with pytest.raises(SubjectAssertionError, match="replayed"):
    verifier.verify(
      tokens[0],
      payload_user_id="101",
      payload_email="user@example.com",
      payload_request_id=request_ids[0],
      claimed_channel="web",
    )


def test_duplicate_stored_key_id_is_refused_not_a_rotation() -> None:
  first = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
  second = Ed25519PrivateKey.from_private_bytes(bytes(reversed(range(32))))

  def encoded(key: Ed25519PrivateKey) -> str:
    raw = key.public_key().public_bytes(
      encoding=serialization.Encoding.Raw,
      format=serialization.PublicFormat.Raw,
    )
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

  stored = (
    '{"risk-web-v1":' + json.dumps(encoded(first))
    + ',"risk-web-v1":' + json.dumps(encoded(second)) + "}"
  )
  with pytest.raises(SubjectAssertionError, match="invalid_public_keys_config"):
    load_subject_assertion_public_keys(stored)
  assert set(load_subject_assertion_public_keys(json.dumps({"risk-web-v1": encoded(first)}))) == {"risk-web-v1"}
