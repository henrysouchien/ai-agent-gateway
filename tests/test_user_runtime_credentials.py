import base64
import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException, Request
from hank_contracts.agent_api import AGENT_API_CLAIM_ENV_VARS, AGENT_API_CLAIM_HEADERS
import pytest

from agent_gateway import server_artifact_helpers
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway.session import AuthManager, SessionStore
from hank_model_transport.user_runtime_credentials import (
  ALLOWED_PER_USER_CHANNELS, APPROVAL_CLAIM_KEY_SCHEME, USER_RUNTIME_BUNDLE_SCHEMA, USER_RUNTIME_CREDENTIALS_FILE_ENV, DeskReplica,
  PredecessorInstance, UserRuntimeBundleSchemaError, UserRuntimeIdentity, bundle_from_json, bundle_storage_id, bundle_to_json, derive_runtime_channel_key,
  load_user_runtime_credentials, mint_user_runtime_credentials, placement_approval_claim_key, tunnel_attach_proof,
  derive_runtime_relay_key, derive_runtime_web_key, write_user_runtime_credentials,
)


def make_bundle(generation: int = 1):
  return mint_user_runtime_credentials(
    org_claim_key="org-secret", storage_id="alice-storage", generation=generation,
    identity=UserRuntimeIdentity("alice", "alice@example.com", 1, "owner", ()),
    desk=DeskReplica("file:///replica", None, None, None, None),
  )


@pytest.mark.parametrize("generation", [1, 2, 2**63])
def test_mint_write_load_round_trip(tmp_path: Path, generation: int) -> None:
  bundle = make_bundle(generation)
  assert bundle.generation == generation
  assert bundle_to_json(bundle)["generation"] == generation
  assert bundle.claim_signing.scheme == "user-claim-hmac-derived-v2"
  assert bundle.approval_claim_signing.scheme == "user-claim-approval.v2"
  assert bundle.approval_claim_signing.user_id == bundle.user.slug
  assert bundle.approval_claim_signing.user_email == bundle.user.email
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(bundle, path)
  assert path.stat().st_mode & 0o777 == 0o600
  assert load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)}) == bundle
  assert bundle_from_json(bundle_to_json(bundle)) == bundle


def test_a_v1_bundle_is_refused_by_name_not_as_a_parse_failure(tmp_path: Path) -> None:
  assert USER_RUNTIME_BUNDLE_SCHEMA == "user-runtime-credentials.v4"
  assert bundle_to_json(make_bundle())["schema_version"] == USER_RUNTIME_BUNDLE_SCHEMA
  # The v1 shape: a user object that named the placing caller's key and channel.
  v1 = bundle_to_json(make_bundle())
  v1["schema_version"] = "user-runtime-credentials.v1"
  v1["user"] = {
    "key": "alice-secret", "channel": "cli", "slug": "alice", "email": "alice@example.com",
    "risk_user_id": 1, "role": "owner", "capabilities": [],
  }
  with pytest.raises(UserRuntimeBundleSchemaError) as refused:
    bundle_from_json(v1)
  assert refused.value.found == "user-runtime-credentials.v1"
  assert refused.value.expected == USER_RUNTIME_BUNDLE_SCHEMA
  assert "user-runtime-credentials.v1" in str(refused.value)
  assert "user-runtime-credentials.v4" in str(refused.value)
  # The loader refuses the same file the same way; it is not a generic parse failure.
  path = tmp_path / "bundle.json"
  path.write_text(json.dumps(v1))
  path.chmod(0o600)
  with pytest.raises(UserRuntimeBundleSchemaError):
    load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)})
  # An absent version is refused the same way.
  del v1["schema_version"]
  with pytest.raises(UserRuntimeBundleSchemaError) as absent:
    bundle_from_json(v1)
  assert absent.value.found is None


def test_a_v2_bundle_is_refused_by_name_and_a_v4_bundle_names_its_own_version(tmp_path: Path) -> None:
  # v2 derived the approval key from the org claim key and carried no placement secret.
  v2 = bundle_to_json(make_bundle())
  del v2["placement_secret"]
  v2["schema_version"] = "user-runtime-credentials.v2"
  v2["approval_claim_signing"] = {
    **v2["approval_claim_signing"],  # type: ignore[dict-item]
    "scheme": "user-claim-approval.v1",
    "key": _org_derived("org-secret", "user-claim-approval.v1", "alice", "alice@example.com", 1),
  }
  with pytest.raises(UserRuntimeBundleSchemaError) as refused:
    bundle_from_json(v2)
  assert (refused.value.found, refused.value.expected) == ("user-runtime-credentials.v2", USER_RUNTIME_BUNDLE_SCHEMA)
  path = tmp_path / "bundle.json"
  path.write_text(json.dumps(v2))
  path.chmod(0o600)
  with pytest.raises(UserRuntimeBundleSchemaError):
    load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)})
  assert bundle_to_json(make_bundle())["schema_version"] == "user-runtime-credentials.v4"


def test_a_v3_bundle_that_named_a_random_web_key_is_refused_by_name_and_never_read(tmp_path: Path) -> None:
  # v3 told a web placement from a key placement by `user.web_key`: one family per placement.
  v3 = bundle_to_json(make_bundle())
  v3["schema_version"] = "user-runtime-credentials.v3"
  v3["user"] = {
    "slug": "11", "email": "alice@example.com", "risk_user_id": 11, "role": "invite", "capabilities": [],
    "web_key": "random-edge-key",
  }
  with pytest.raises(UserRuntimeBundleSchemaError) as refused:
    bundle_from_json(v3)
  assert (refused.value.found, refused.value.expected) == ("user-runtime-credentials.v3", USER_RUNTIME_BUNDLE_SCHEMA)
  path = tmp_path / "bundle.json"
  path.write_text(json.dumps(v3))
  path.chmod(0o600)
  with pytest.raises(UserRuntimeBundleSchemaError):
    load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)})


@pytest.mark.parametrize("kind", ["roster", "web_only"])
def test_a_v4_bundle_states_the_kind_of_person_it_serves(kind: str) -> None:
  bundle = mint_user_runtime_credentials(
    org_claim_key="org-secret", storage_id="11", generation=1,
    identity=UserRuntimeIdentity("11", "alice@example.com", 11, "invite", (), kind=kind),  # type: ignore[arg-type]
    desk=DeskReplica("file:///replica", None, None, None, None),
  )
  assert bundle_to_json(bundle)["user"] == {
    "slug": "11", "email": "alice@example.com", "risk_user_id": 11, "role": "invite", "capabilities": [],
    "kind": kind,
  }
  assert bundle_from_json(bundle_to_json(bundle)).user.kind == kind


@pytest.mark.parametrize("kind", [None, "", "web", "key", "ROSTER", 1, True])
def test_a_v4_bundle_with_no_valid_kind_is_refused(kind: object) -> None:
  payload = bundle_to_json(make_bundle())
  user = payload["user"]
  assert isinstance(user, dict)
  user["kind"] = kind
  with pytest.raises(ValueError, match="user.kind must be one of roster, web_only"):
    bundle_from_json(payload)
  del user["kind"]
  with pytest.raises(ValueError, match="user.kind must be one of roster, web_only"):
    bundle_from_json(payload)


def test_a_v4_bundle_refuses_a_web_key_in_its_user() -> None:
  payload = bundle_to_json(make_bundle())
  user = payload["user"]
  assert isinstance(user, dict)
  user["web_key"] = "random-edge-key"
  with pytest.raises(ValueError, match="user has unknown keys: web_key"):
    bundle_from_json(payload)


def test_the_web_door_key_derives_from_the_placement_secret_under_its_own_label() -> None:
  bundle = make_bundle()
  other = make_bundle()
  key = derive_runtime_web_key(bundle.placement_secret)
  assert key == derive_runtime_web_key(bundle.placement_secret)
  assert key == hmac.new(
    base64.b64decode(bundle.placement_secret), b"user-runtime-web-key.v1", hashlib.sha256,
  ).hexdigest()
  # It equals no channel key and not the relay key, and another placement's secret derives another key.
  assert key != derive_runtime_relay_key(bundle.placement_secret)
  assert key not in {derive_runtime_channel_key(bundle.placement_secret, c) for c in ALLOWED_PER_USER_CHANNELS}
  assert key != derive_runtime_web_key(other.placement_secret)



@pytest.mark.parametrize("generation", [None, True, False, 0, -1, 1.0, "1", "", [], {}])
def test_bundle_parser_rejects_invalid_generation(generation: object) -> None:
  payload = bundle_to_json(make_bundle())
  payload["generation"] = generation
  with pytest.raises(ValueError, match="generation must be a positive integer"):
    bundle_from_json(payload)


def test_bundle_parser_requires_generation() -> None:
  payload = bundle_to_json(make_bundle())
  del payload["generation"]
  with pytest.raises(ValueError, match="generation must be a positive integer"):
    bundle_from_json(payload)


_IDENTITY = UserRuntimeIdentity("alice", "alice@example.com", 1, "owner", ())
_DESK = DeskReplica("file:///replica", None, None, None, None)


def mint_with(**facts: object):
  return mint_user_runtime_credentials(
    org_claim_key="org-secret", storage_id="alice-storage", generation=5,
    identity=_IDENTITY, desk=_DESK, **facts,  # type: ignore[arg-type]
  )


@pytest.mark.parametrize("took_over", ["first", "termination_proven", "expired"])
@pytest.mark.parametrize("predecessor_released", [False, True])
def test_how_the_epoch_was_won_reaches_the_bundle_and_the_loaded_credentials(
  tmp_path: Path, took_over: str, predecessor_released: bool,
) -> None:
  bundle = mint_with(took_over=took_over, predecessor_released=predecessor_released)
  assert (bundle.took_over, bundle.predecessor_released) == (took_over, predecessor_released)
  assert bundle_to_json(bundle)["took_over"] == took_over
  assert bundle_to_json(bundle)["predecessor_released"] is predecessor_released
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(bundle, path)
  loaded = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)})
  assert loaded == bundle
  assert loaded is not None
  assert (loaded.took_over, loaded.predecessor_released) == (took_over, predecessor_released)


def test_a_bundle_minted_without_the_facts_states_none_of_them() -> None:
  bundle = make_bundle()
  assert bundle.took_over is None and bundle.predecessor_released is None
  assert bundle.fence is False and bundle.predecessor_instance is None
  payload = bundle_to_json(bundle)
  for name in ("took_over", "predecessor_released", "fence", "predecessor_instance"):
    del payload[name]
  assert bundle_from_json(payload) == bundle  # a bundle written before the facts existed


def test_the_fence_and_the_predecessor_instance_round_trip(tmp_path: Path) -> None:
  predecessor = PredecessorInstance(
    generation=4, instance_seen_at=1791849600.5, max_lifetime_s=28800, instance_seen_maxerror_s=0.003,
  )
  bundle = mint_with(
    took_over="expired", predecessor_released=False, fence=True, predecessor_instance=predecessor,
  )
  assert bundle.fence is True
  assert bundle_to_json(bundle)["predecessor_instance"] == {
    "generation": 4, "instance_seen_at": 1791849600.5, "max_lifetime_s": 28800,
    "instance_seen_maxerror_s": 0.003,
  }
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(bundle, path)
  loaded = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)})
  assert loaded is not None and loaded.fence is True and loaded.predecessor_instance == predecessor


def test_a_predecessor_instance_with_no_known_cap_keeps_the_bound_unknown(tmp_path: Path) -> None:
  bundle = mint_with(
    took_over="expired", predecessor_released=False,
    predecessor_instance=PredecessorInstance(generation=4, instance_seen_at=1791849600.5, max_lifetime_s=None),
  )
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(bundle, path)
  loaded = load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)})
  assert loaded is not None and loaded.predecessor_instance is not None
  assert loaded.predecessor_instance.max_lifetime_s is None
  assert loaded.predecessor_instance.instance_seen_maxerror_s is None


@pytest.mark.parametrize(("name", "value"), [
  ("took_over", "adopted"), ("took_over", True), ("took_over", ""),
  ("predecessor_released", "yes"), ("predecessor_released", 1),
  ("fence", 1), ("fence", None), ("fence", "true"),
  ("predecessor_instance", []), ("predecessor_instance", "4"),
  ("predecessor_instance", {"generation": 4, "instance_seen_at": 1.0}),
  ("predecessor_instance", {"generation": 4, "instance_seen_at": 1.0, "max_lifetime_s": 0}),
  ("predecessor_instance", {"generation": 4, "instance_seen_at": 1.0, "max_lifetime_s": True}),
  ("predecessor_instance", {"generation": 4, "instance_seen_at": 0, "max_lifetime_s": 60}),
  ("predecessor_instance", {"generation": 4, "instance_seen_at": "1", "max_lifetime_s": 60}),
  ("predecessor_instance", {"generation": 0, "instance_seen_at": 1.0, "max_lifetime_s": 60}),
  ("predecessor_instance", {"generation": 4, "instance_seen_at": 1.0, "max_lifetime_s": 60, "ended_at": 2.0}),
])
def test_bundle_parser_rejects_malformed_epoch_facts(name: str, value: object) -> None:
  payload = bundle_to_json(make_bundle())
  payload[name] = value
  with pytest.raises(ValueError, match=name):
    bundle_from_json(payload)


@pytest.mark.parametrize(("facts", "refused"), [
  ({"took_over": "first", "predecessor_released": None}, "together"),
  ({"took_over": None, "predecessor_released": False}, "together"),
  ({"took_over": "termination_proven", "predecessor_released": True, "fence": True}, "fence"),
  ({"took_over": "first", "predecessor_released": False, "fence": True}, "fence"),
  ({"took_over": None, "predecessor_released": None, "fence": True}, "fence"),
])
def test_bundle_parser_refuses_epoch_facts_no_placement_hands(facts: dict[str, object], refused: str) -> None:
  # How the epoch was won is handed as one fact (both fields, or neither from a desk_sync that
  # did not record it), and the fence only ever follows an expired takeover; a reader may rely on it.
  payload = bundle_to_json(make_bundle())
  payload.update(facts)
  with pytest.raises(ValueError, match=refused):
    bundle_from_json(payload)


@pytest.mark.parametrize("facts", [
  {"took_over": None, "predecessor_released": None, "fence": False},
  {"took_over": "first", "predecessor_released": False, "fence": False},
  {"took_over": "expired", "predecessor_released": False, "fence": True},
  {"took_over": "expired", "predecessor_released": False, "fence": False},
])
def test_bundle_parser_accepts_each_combination_a_placement_hands(facts: dict[str, object]) -> None:
  payload = bundle_to_json(make_bundle())
  payload.update(facts)
  parsed = bundle_from_json(payload)
  assert (parsed.took_over, parsed.predecessor_released, parsed.fence) == tuple(facts.values())


def test_public_file_mode_rejected(tmp_path: Path) -> None:
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(make_bundle(), path)
  path.chmod(0o644)
  with pytest.raises(ValueError, match="mode 0644"):
    load_user_runtime_credentials({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)})


@pytest.mark.parametrize("delegation", ["claim_signing", "approval_claim_signing"])
@pytest.mark.parametrize(
  "field,value",
  [("scheme", "wrong"), ("scheme", "user-claim-hmac-derived-v3"),
   ("user_id", "bob"), ("user_email", "bob@example.com"), ("key", "")],
)
def test_delegation_mismatch_rejected(delegation: str, field: str, value: str) -> None:
  payload = bundle_to_json(make_bundle())
  claim = payload[delegation]
  assert isinstance(claim, dict)
  claim[field] = value
  with pytest.raises(ValueError, match=f"{delegation}.{field}"):
    bundle_from_json(payload)


def test_bundle_parser_requires_approval_delegation() -> None:
  payload = bundle_to_json(make_bundle())
  del payload["approval_claim_signing"]
  with pytest.raises(ValueError, match="approval_claim_signing must be an object"):
    bundle_from_json(payload)


def test_approval_delegation_does_not_accept_generic_scheme() -> None:
  payload = bundle_to_json(make_bundle())
  payload["approval_claim_signing"] = payload["claim_signing"]
  with pytest.raises(ValueError, match="approval_claim_signing.scheme"):
    bundle_from_json(payload)


def test_key_material_redacted() -> None:
  bundle = make_bundle()
  for value in (bundle, bundle.user, bundle.claim_signing, bundle.approval_claim_signing):
    assert "alice-secret" not in repr(value)
    assert bundle.claim_signing.key not in repr(value)
    assert bundle.approval_claim_signing.key not in repr(value)
  desk = DeskReplica("s3://replica", "access-secret", "aws-secret", "session-secret", "2026-10-13")
  for secret in ("access-secret", "aws-secret", "session-secret"):
    assert secret not in repr(desk)


def test_no_bundle_environment() -> None:
  assert load_user_runtime_credentials({}) is None


def test_existing_file_permissions_are_private(tmp_path: Path) -> None:
  path = tmp_path / "bundle.json"
  path.write_text("old")
  path.chmod(0o644)
  write_user_runtime_credentials(make_bundle(), path)
  assert path.stat().st_mode & 0o777 == 0o600


def test_bundle_storage_id_accepts_only_the_bundle_slug_or_email() -> None:
  bundle = make_bundle()
  assert bundle_storage_id(bundle, "alice", None) == "alice-storage"
  assert bundle_storage_id(bundle, "", " Alice@Example.COM ") == "alice-storage"
  assert bundle_storage_id(bundle, "bob", "bob@example.com") is None
  assert bundle_storage_id(bundle, "alice-storage", None) is None
  assert bundle_storage_id(bundle, "", None) is None


def _signed_request(authority: GatewayClaimSigningAuthority, signer: GatewayClaimSigningAuthority,
                    user_id: str, user_email: str) -> Request:
  claim = signer.sign_user_claim(user_id=user_id, user_email=user_email, ttl_seconds=30)
  headers = [
    (AGENT_API_CLAIM_HEADERS[field].lower().encode("latin-1"), claim[env].encode("latin-1"))
    for field, env in AGENT_API_CLAIM_ENV_VARS.items()
  ]
  app = SimpleNamespace(state=SimpleNamespace(gateway_claim_signing_authority=authority))
  return Request({"type": "http", "method": "GET", "path": "/", "headers": headers, "app": app})


@pytest.mark.parametrize(
  "user_id,user_email,signed_by_configured_key,expected",
  [
    ("alice", "alice@example.com", True, "alice-storage"),
    ("alice-renamed", "Alice@Example.com", True, "alice-storage"),
    ("bob", "bob@example.com", True, None),
    ("alice", "alice@example.com", False, None),
  ],
)
def test_artifact_auth_verifies_real_signed_claim_then_maps_through_the_bundle(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
  user_id: str, user_email: str, signed_by_configured_key: bool, expected: str | None,
) -> None:
  bundle = make_bundle()
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(bundle, path)
  monkeypatch.setenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, str(path))
  configured = GatewayClaimSigningAuthority(bundle.claim_signing.key)
  signer = configured if signed_by_configured_key else GatewayClaimSigningAuthority("x" * 64)
  request = _signed_request(configured, signer, user_id, user_email)
  if expected is None:
    with pytest.raises(HTTPException) as excinfo:
      server_artifact_helpers._artifact_auth_dependency(request)
    assert excinfo.value.status_code == 401
  else:
    assert server_artifact_helpers._artifact_auth_dependency(request) == expected


def test_generic_claim_key_remains_stable_across_runtime_generations(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  old_bundle = make_bundle(1)
  replacement = make_bundle(2)
  assert old_bundle.claim_signing == replacement.claim_signing
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(old_bundle, path)
  monkeypatch.setenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, str(path))
  old_authority = GatewayClaimSigningAuthority(old_bundle.claim_signing.key)
  current_authority = GatewayClaimSigningAuthority(replacement.claim_signing.key)
  old_request = _signed_request(old_authority, old_authority, "alice", "alice@example.com")
  assert server_artifact_helpers._artifact_auth_dependency(old_request) == "alice-storage"
  write_user_runtime_credentials(replacement, path)
  old_request.app.state.gateway_claim_signing_authority = current_authority
  assert server_artifact_helpers._artifact_auth_dependency(old_request) == "alice-storage"
  current_request = _signed_request(current_authority, current_authority, "alice", "alice@example.com")
  assert server_artifact_helpers._artifact_auth_dependency(current_request) == "alice-storage"


def _org_derived(org: str, scheme: str, uid: str, email: str, generation: int) -> str:
  """What the retired derivation computed from the org claim key: anyone holding that key (Risk does) could."""
  u, e = uid.encode(), email.encode()
  message = scheme.encode() + b"\n" + str(len(u)).encode() + b":" + u + b"\n" + str(len(e)).encode() + b":" + e + b"\n" + str(generation).encode()
  return hmac.new(org.encode(), message, hashlib.sha256).hexdigest()


def test_the_approval_key_is_the_hmac_of_the_sealed_placement_secret_and_no_org_material_derives_it() -> None:
  bundle = make_bundle()
  assert APPROVAL_CLAIM_KEY_SCHEME == "user-claim-approval.v2"
  raw = base64.b64decode(bundle.placement_secret, validate=True)
  assert len(raw) == 32
  expected = hmac.new(raw, b"user-claim-approval.v2", hashlib.sha256).hexdigest()
  assert bundle.approval_claim_signing.key == expected == placement_approval_claim_key(bundle.placement_secret)
  assert bundle.claim_signing.key != expected
  # Org material alone (the org key, the slug, the email, the generation) builds neither scheme's old derivation.
  for scheme in ("user-claim-approval.v1", "user-claim-approval.v2"):
    assert _org_derived("org-secret", scheme, "alice", "alice@example.com", 1) != expected
  # The secret is sealed in the bundle and out of its repr.
  assert bundle.placement_secret not in repr(bundle)
  assert bundle_to_json(bundle)["placement_secret"] == bundle.placement_secret


def test_two_mints_of_the_same_identity_at_the_same_generation_share_no_edge_key() -> None:
  first, second = make_bundle(), make_bundle()
  assert first.placement_secret != second.placement_secret
  assert first.approval_claim_signing.key != second.approval_claim_signing.key
  for channel in sorted(ALLOWED_PER_USER_CHANNELS):
    assert derive_runtime_channel_key(first.placement_secret, channel) != derive_runtime_channel_key(
      second.placement_secret, channel,
    )
  assert tunnel_attach_proof(first, "ab" * 32) != tunnel_attach_proof(second, "ab" * 32)
  # `claim_signing` is unchanged: Risk verifies it, so it stays derived from the org key.
  assert first.claim_signing.key == second.claim_signing.key


@pytest.mark.parametrize("secret", [None, "", "not base64!", base64.b64encode(b"short").decode(), base64.b64encode(bytes(33)).decode()])
def test_a_bundle_requires_a_32_byte_base64_placement_secret(secret: object) -> None:
  payload = bundle_to_json(make_bundle())
  payload["placement_secret"] = secret
  with pytest.raises(ValueError):
    bundle_from_json(payload)


def test_runtime_channel_keys_come_from_the_placement_secret_under_the_v2_label() -> None:
  bundle = make_bundle()
  raw = base64.b64decode(bundle.placement_secret)
  expected = hmac.new(raw, b"user-runtime-channel-key.v2\ncli", hashlib.sha256).hexdigest()
  assert derive_runtime_channel_key(bundle.placement_secret, "cli") == expected
  # A key computed from the org claim key, or from the claim key it derives, is not the runtime's.
  for root in ("org-secret", bundle.claim_signing.key):
    assert hmac.new(root.encode(), b"user-runtime-channel-key.v2\ncli", hashlib.sha256).hexdigest() != expected
    assert hmac.new(root.encode(), b"user-runtime-channel-key.v1\ncli", hashlib.sha256).hexdigest() != expected
  with pytest.raises(ValueError):
    derive_runtime_channel_key(bundle.placement_secret, "web")


@pytest.mark.parametrize("invalid", [None, 123, b"secret", "", " ", " secret", "secret ", "sec\x00ret"])
@pytest.mark.parametrize("field", ["slug", "email"])
def test_bundle_parser_rejects_noncanonical_identity(field: str, invalid: object) -> None:
  payload = bundle_to_json(make_bundle())
  user = payload["user"]
  assert isinstance(user, dict)
  user[field] = invalid
  with pytest.raises(ValueError, match=f"user.{field}"):
    bundle_from_json(payload)


def test_replacement_approval_delegation_rejects_previous_generation_claim() -> None:
  old_bundle = make_bundle(1)
  replacement = make_bundle(2)
  assert old_bundle.approval_claim_signing.key != replacement.approval_claim_signing.key
  old_authority = GatewayClaimSigningAuthority(old_bundle.approval_claim_signing.key)
  current_authority = GatewayClaimSigningAuthority(replacement.approval_claim_signing.key)
  def mint_claim(authority: GatewayClaimSigningAuthority) -> dict[str, str]:
    signed = authority.sign_user_claim(
      user_id="alice", user_email="alice@example.com", ttl_seconds=30,
    )
    return {field: signed[env] for field, env in AGENT_API_CLAIM_ENV_VARS.items()}

  old_claim = mint_claim(old_authority)
  assert old_authority.verify_user_claim(old_claim) is not None
  assert current_authority.verify_user_claim(old_claim) is None
  current_claim = mint_claim(current_authority)
  assert current_authority.verify_user_claim(current_claim) is not None
  generic_authority = GatewayClaimSigningAuthority(replacement.claim_signing.key)
  assert generic_authority.verify_user_claim(current_claim) is None
  generic_claim = mint_claim(generic_authority)
  assert current_authority.verify_user_claim(generic_claim) is None


def test_artifact_auth_without_a_signed_claim_is_refused_under_a_bundle(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  bundle = make_bundle()
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(bundle, path)
  monkeypatch.setenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, str(path))
  app = SimpleNamespace(state=SimpleNamespace(
    gateway_claim_signing_authority=GatewayClaimSigningAuthority(bundle.claim_signing.key),
  ))
  request = Request({"type": "http", "method": "GET", "path": "/", "headers": [], "app": app})
  with pytest.raises(HTTPException) as excinfo:
    server_artifact_helpers._artifact_auth_dependency(request)
  assert excinfo.value.status_code == 401


def test_artifact_auth_without_a_bundle_returns_the_parsed_claimed_owner(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.delenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, raising=False)
  authority = GatewayClaimSigningAuthority("x" * 64)
  request = _signed_request(authority, authority, "42", "alice@example.com")
  assert server_artifact_helpers._artifact_auth_dependency(request) == "42"


def test_artifact_auth_without_a_bundle_reports_a_malformed_claimed_owner_as_invalid_claim(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.delenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, raising=False)
  authority = GatewayClaimSigningAuthority("x" * 64)
  request = _signed_request(authority, authority, "../Alice", "alice@example.com")
  with pytest.raises(HTTPException) as excinfo:
    server_artifact_helpers._artifact_auth_dependency(request)
  assert excinfo.value.status_code == 401
  assert excinfo.value.detail == "Invalid signed user claim"


def test_artifact_bearer_auth_uses_the_session_storage_owner() -> None:
  store = SessionStore()
  auth = AuthManager("artifact-auth-test-secret-0123456789", {"test-key"}, store)
  session = store.create_session(
    auth.hash_api_key("test-key"),
    user_id="Alice@Example.com",
    owner_user_id="42",
  )
  token = auth.issue_token(session)
  app = SimpleNamespace(state=SimpleNamespace(auth=auth))
  request = Request({
    "type": "http", "method": "GET", "path": "/",
    "headers": [(b"authorization", f"Bearer {token}".encode("ascii"))],
    "app": app,
  })

  assert server_artifact_helpers._artifact_auth_dependency(request) == "42"


def test_artifact_auth_parses_the_bundle_storage_owner(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  payload = bundle_to_json(make_bundle())
  payload["storage_id"] = "../alice"
  bundle = bundle_from_json(payload)
  path = tmp_path / "bundle.json"
  write_user_runtime_credentials(bundle, path)
  monkeypatch.setenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, str(path))
  authority = GatewayClaimSigningAuthority(bundle.claim_signing.key)
  request = _signed_request(authority, authority, "alice", "alice@example.com")

  with pytest.raises(HTTPException) as finding:
    server_artifact_helpers._artifact_auth_dependency(request)
  assert finding.value.status_code == 401
  assert finding.value.detail == "Invalid signed user claim"
