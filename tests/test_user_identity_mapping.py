from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_gateway.user_identity_mapping import (
  RunOwnerUnresolved,
  StorageIdentity,
  StorageIdentityFinding,
  gateway_user_key_entries,
  parse_storage_identity,
  placed_own_key_rows,
  placed_relay_key_row,
  risk_user_id_for,
)
from hank_model_transport.user_runtime_credentials import (
  ALLOWED_PER_USER_CHANNELS,
  USER_RUNTIME_CREDENTIALS_FILE_ENV,
  DeskReplica,
  UserRuntimeIdentity,
  bundle_to_json,
  derive_runtime_channel_key,
  load_user_runtime_credentials,
  mint_user_runtime_credentials,
  write_user_runtime_credentials,
)


def _roster(*entries: dict[str, object]) -> str:
  return json.dumps(list(entries))


def _henry(**overrides: object) -> dict[str, object]:
  entry: dict[str, object] = {
    "key": "mcp-key-for-henry",
    "channel": "mcp",
    "slug": "henry",
    "email": "henry@example.com",
    "risk_user_id": 1,
    "role": "owner",
  }
  entry.update(overrides)
  return entry


def _bundle_environ(
  tmp_path: Path,
  *,
  slug: str = "henry",
  email: str = "henry@example.com",
  risk_user_id: int = 1,
  storage_id: str = "desk-1",
  channel: str = "excel",
) -> dict[str, str]:
  path = tmp_path / "bundle.json"
  bundle = mint_user_runtime_credentials(
    org_claim_key="org-secret",
    storage_id=storage_id,
    generation=1,
    identity=UserRuntimeIdentity(slug, email, risk_user_id, "owner", (), kind="web_only" if channel == "web" else "roster"),
    desk=DeskReplica("file:///replica", None, None, None, None),
  )
  write_user_runtime_credentials(bundle, path)
  return {USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)}


def test_a_placed_runtime_has_one_mcp_row_for_its_children(tmp_path: Path) -> None:
  env = _bundle_environ(tmp_path, channel="cli")
  before_env = dict(env)
  bundle_path = Path(env[USER_RUNTIME_CREDENTIALS_FILE_ENV])
  before_bytes = bundle_path.read_bytes()
  (row,) = gateway_user_key_entries("mcp", environ=env, run_role="owner", run_capabilities=())
  assert (row["slug"], row["email"], row["risk_user_id"], row["role"]) == ("henry", "henry@example.com", 1, "owner")
  assert row["channel"] == "mcp"
  assert "holder" not in row
  assert row["key"] != "henry-key"
  assert gateway_user_key_entries("mcp", environ=env, run_role="owner", run_capabilities=())[0]["key"] == row["key"]
  bundle = load_user_runtime_credentials(env)
  assert bundle is not None
  # Every key channel is one own row, under the key derived for it from the placement secret: one
  # runtime serves all of a user's channels, and holds no raw user key.
  (own,) = gateway_user_key_entries("cli", environ=env)
  assert own["key"] == derive_runtime_channel_key(bundle.placement_secret, "cli")
  (excel,) = gateway_user_key_entries("excel", environ=env)
  assert excel["key"] == derive_runtime_channel_key(bundle.placement_secret, "excel") != own["key"]
  assert gateway_user_key_entries("web", environ=env) == []
  both = gateway_user_key_entries(environ=env)
  assert [entry["channel"] for entry in both] == ["mcp", *sorted(ALLOWED_PER_USER_CHANNELS)]
  assert len({entry["key"] for entry in both}) == len(both)
  assert all("kind" not in entry and "web_key" not in entry for entry in both)
  # The key lives in this process only.
  assert env == before_env
  assert bundle_path.read_bytes() == before_bytes
  assert row["key"] not in json.dumps(bundle_to_json(bundle))
  row["key"] = "mutated"
  assert gateway_user_key_entries("mcp", environ=env, run_role="owner", run_capabilities=())[0]["key"] != "mutated"


@pytest.mark.parametrize("channel", ["web", "mcp"])
def test_web_and_mcp_bundles_hold_one_mcp_row_that_is_not_the_bundle_key(
  tmp_path: Path, channel: str,
) -> None:
  env = _bundle_environ(tmp_path, channel=channel)
  (row,) = gateway_user_key_entries("mcp", environ=env, run_role="owner", run_capabilities=())
  assert row["channel"] == "mcp"
  assert row["key"] != "henry-key"
  assert "kind" not in row


def test_a_web_only_placement_holds_no_key_row_of_its_own_and_no_relay_row(tmp_path: Path) -> None:
  env = _bundle_environ(tmp_path, slug="1", channel="web")
  bundle = load_user_runtime_credentials(env)
  assert bundle is not None and bundle.user.kind == "web_only"
  assert placed_own_key_rows(bundle) == []
  assert placed_relay_key_row(bundle) is None
  assert [entry["channel"] for entry in gateway_user_key_entries(environ=env)] == ["mcp"]


def test_a_roster_placement_holds_a_relay_row_and_every_key_channel(tmp_path: Path) -> None:
  env = _bundle_environ(tmp_path, channel="cli")
  bundle = load_user_runtime_credentials(env)
  assert bundle is not None and bundle.user.kind == "roster"
  assert [row["channel"] for row in placed_own_key_rows(bundle)] == sorted(ALLOWED_PER_USER_CHANNELS)
  relay = placed_relay_key_row(bundle)
  assert relay is not None and relay["channel"] == "relay"


def test_the_children_row_does_not_change_what_an_identifier_resolves_to(tmp_path: Path) -> None:
  env = _bundle_environ(tmp_path, channel="cli", risk_user_id=9, storage_id="desk-9")
  assert risk_user_id_for("henry", environ=env) == 9
  assert risk_user_id_for("henry@example.com", environ=env) == 9


@pytest.mark.parametrize(
  ("value", "form"),
  [
    ("1", "numeric"), ("13", "numeric"), ("henry", "legacy"),
    ("testuser", "legacy"), ("owner-1", "legacy"), ("user_a", "legacy"),
    ("1-owner", "legacy"),
  ],
)
def test_storage_identity_parses_numeric_and_legacy_forms(value: str, form: str) -> None:
  identity = parse_storage_identity(value)
  assert isinstance(identity, StorageIdentity)
  assert identity.storage_id == value
  assert identity.form == form


@pytest.mark.parametrize(
  "value",
  [
    "../x", "../bob", "/absolute", "\\", "..", ".", "", " ", "a/b", "a\\b", "a\x00b", "\u2024", "\uff0e",
    "a\u2024b", "a\uff0eb", "042", "0", "１２", "CalmGlen", "hc@henrychien.com",
    "a%2fb", "a%2e%2e", " alice ", "a" * 65, 1, 42, True, False, None, 1.5, [], {},
  ],
)
def test_storage_identity_reports_original_malformed_input(value: object) -> None:
  with pytest.raises(StorageIdentityFinding) as caught:
    parse_storage_identity(value)
  assert caught.value.input == value
  assert caught.value.reason


def test_numeric_storage_id_maps_to_itself() -> None:
  assert risk_user_id_for("42", environ={}) == 42
  assert risk_user_id_for(" 7 ", environ={}) == 7
  assert risk_user_id_for("042", environ={}) == 42
  # A numeric storage id is itself even when the roster maps that token as a slug.
  disagreeing = {"GATEWAY_USER_KEYS": _roster(_henry(slug="42", risk_user_id=9))}
  assert risk_user_id_for("42", environ=disagreeing) == 42


def test_slug_and_email_via_bundle(tmp_path: Path) -> None:
  environ = _bundle_environ(tmp_path, risk_user_id=9, storage_id="desk-9")
  assert risk_user_id_for("henry", environ=environ) == 9
  assert risk_user_id_for("Henry@Example.com", environ=environ) == 9
  # storage_id is not a risk_user_id unless it is a positive decimal token.
  with pytest.raises(RunOwnerUnresolved):
    risk_user_id_for("desk-9", environ=environ)


def test_bundle_shadows_roster(tmp_path: Path) -> None:
  environ = _bundle_environ(tmp_path, slug="ada", email="ada@example.com", risk_user_id=9)
  environ["GATEWAY_USER_KEYS"] = _roster(_henry(slug="ada", email="ada@example.com", risk_user_id=2))
  assert risk_user_id_for("ada", environ=environ) == 9
  with pytest.raises(RunOwnerUnresolved):
    risk_user_id_for("henry", environ=environ)


def test_slug_and_email_via_roster() -> None:
  environ = {
    "GATEWAY_USER_KEYS": _roster(_henry(channel="web", role="invite")),
  }
  assert risk_user_id_for("henry", environ=environ) == 1
  assert risk_user_id_for(" henry ", environ=environ) == 1
  assert risk_user_id_for("HENRY@example.com", environ=environ) == 1


def test_environ_defaults_to_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.delenv(USER_RUNTIME_CREDENTIALS_FILE_ENV, raising=False)
  monkeypatch.setenv("GATEWAY_USER_KEYS", _roster(_henry()))
  assert risk_user_id_for("henry") == 1


def test_unknown_identifier_raises() -> None:
  for identifier, environ in (
    ("nobody", {}),
    ("", {"GATEWAY_USER_KEYS": _roster(_henry())}),
    ("local-user", {"GATEWAY_USER_KEYS": _roster(_henry())}),
  ):
    with pytest.raises(RunOwnerUnresolved) as excinfo:
      risk_user_id_for(identifier, environ=environ)
    assert excinfo.value.reason == "unknown"


def test_roster_entry_without_risk_user_id_raises() -> None:
  entry = _henry()
  del entry["risk_user_id"]
  with pytest.raises(RunOwnerUnresolved) as excinfo:
    risk_user_id_for("henry", environ={"GATEWAY_USER_KEYS": _roster(entry)})
  assert excinfo.value.reason == "malformed_roster"


@pytest.mark.parametrize("identifier", ["0", "00", "-1", "-0", "  -2 ", " 0 "])
def test_non_positive_identifier_raises(identifier: str) -> None:
  roster = {"GATEWAY_USER_KEYS": _roster(_henry(slug="0", email="0@example.com", risk_user_id=4))}
  with pytest.raises(RunOwnerUnresolved) as excinfo:
    risk_user_id_for(identifier, environ=roster)
  assert excinfo.value.reason == "non_positive"


def test_ambiguous_slug_refuses() -> None:
  environ = {
    "GATEWAY_USER_KEYS": _roster(
      _henry(),
      _henry(key="other", email="other@example.com", risk_user_id=2, channel="web"),
    ),
  }
  with pytest.raises(RunOwnerUnresolved) as excinfo:
    risk_user_id_for("henry", environ=environ)
  assert excinfo.value.reason == "ambiguous"
  assert isinstance(excinfo.value.__cause__, ValueError)


@pytest.mark.parametrize("raw", ["{not-json", '{"not": "array"}'])
def test_malformed_roster_refuses_visibly(raw: str) -> None:
  with pytest.raises(RunOwnerUnresolved) as excinfo:
    risk_user_id_for("henry", environ={"GATEWAY_USER_KEYS": raw})
  assert excinfo.value.reason == "malformed_roster"
  assert isinstance(excinfo.value.__cause__, ValueError)
