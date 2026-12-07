from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import textwrap
import time
from threading import Event

import pytest

from agent_gateway import create_agent
from agent_gateway import cli as agent_cli
from hank_model_transport.providers import anthropic_oauth
from hank_model_transport.providers import anthropic_quota as quota
from hank_model_transport.providers.anthropic_oauth import (
  ANTHROPIC_OAUTH_CLIENT_ID,
  ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD,
  ANTHROPIC_USER_SCOPE_FIELD,
  AnthropicOAuthError,
  AnthropicOAuthRecord,
  AnthropicSourceError,
  complete_anthropic_login,
  enroll_anthropic_setup_token,
  load_anthropic_oauth_store,
  parse_anthropic_callback,
  refresh_anthropic_oauth_record,
  register_anthropic_static_credential,
  remove_anthropic_oauth_record,
  resolve_anthropic_auth_store_path,
  resolve_anthropic_credentials,
  select_anthropic_credential_source,
  start_anthropic_login,
  upsert_anthropic_oauth_record,
)


def _record(identity: str, *, expires_at: float = 9_999_999_999.0) -> AnthropicOAuthRecord:
  return AnthropicOAuthRecord(
    identity=identity,
    access_token=f"sk-ant-oat01-{identity}-access",
    refresh_token=f"sk-ant-ort01-{identity}-refresh",
    expires_at=expires_at,
    created_at=1000.0,
    updated_at=1000.0,
  )


def test_store_round_trips_two_accounts_privately(tmp_path: Path) -> None:
  path = tmp_path / "anthropic" / "oauth.json"
  upsert_anthropic_oauth_record(path, _record("first@example.com"))
  upsert_anthropic_oauth_record(path, _record("second@example.com"))

  assert stat.S_IMODE(path.stat().st_mode) == 0o600
  records = load_anthropic_oauth_store(path)
  assert [record.identity for record in records] == ["first@example.com", "second@example.com"]
  assert records[1].refresh_token == "sk-ant-ort01-second@example.com-refresh"

  # Re-enrolling one account replaces that record in place and leaves the
  # sibling, and the enrollment order, untouched.
  upsert_anthropic_oauth_record(
    path,
    AnthropicOAuthRecord(
      identity="first@example.com",
      access_token="sk-ant-oat01-first-rotated",
      refresh_token="sk-ant-ort01-first-rotated",
      expires_at=123.0,
    ),
  )
  records = load_anthropic_oauth_store(path)
  assert [record.identity for record in records] == ["first@example.com", "second@example.com"]
  assert records[0].access_token == "sk-ant-oat01-first-rotated"
  assert records[1].access_token == "sk-ant-oat01-second@example.com-access"


def test_env_token_precedes_enrolled_accounts_and_both_are_siblings(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  upsert_anthropic_oauth_record(path, _record("stored@example.com"))
  sources = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={
      "ANTHROPIC_AUTH_STORE_PATH": str(path),
      "ANTHROPIC_AUTH_TOKEN": "sk-ant-oat01-existing-session",
      "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-setup-env",
    }
  )
  assert sources.store_path == path
  assert sources.tokens == (
    "sk-ant-oat01-existing-session",
    "sk-ant-oat01-setup-env",
    "sk-ant-oat01-stored@example.com-access",
  )
  # Parking remains account-level for enrolled grants and token-level for env
  # members; durable source identity does not change pool cooldown semantics.
  assert sources.keys[-1] == "stored@example.com"
  env_credential = sources.by_token("sk-ant-oat01-existing-session")
  assert env_credential is not None
  assert env_credential.record is not None
  assert env_credential.record.source.startswith("env:ANTHROPIC_AUTH_TOKEN:")
  assert env_credential.store_path == path


def test_env_token_that_is_an_enrolled_access_token_resolves_to_that_account(
  tmp_path: Path,
) -> None:
  path = tmp_path / "oauth.json"
  upsert_anthropic_oauth_record(path, _record("shared@example.com"))
  sources = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={
      "ANTHROPIC_AUTH_STORE_PATH": str(path),
      "ANTHROPIC_AUTH_TOKEN": "sk-ant-oat01-shared@example.com-access",
    }
  )
  assert len(sources.credentials) == 1
  assert sources.credentials[0].key == "shared@example.com"
  assert sources.credentials[0].record is not None


def test_legacy_single_record_store_still_serves_as_one_account(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  path.write_text(
    '{"auth_token": "sk-ant-oat01-legacy", "expires_at": 4000.0, '
    '"source": "claude-setup-token"}\n',
    encoding="utf-8",
  )
  sources = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)}
  )
  assert sources.tokens == ("sk-ant-oat01-legacy",)
  record = sources.credentials[0].record
  assert record is not None
  # No refresh grant: it is used as-is and never refreshed.
  assert record.refresh_token == ""
  assert record.needs_refresh(now=9_999_999_999.0) is False


def test_login_enrolls_the_account_the_token_response_names(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  request = start_anthropic_login()
  posted: list[tuple[str, dict]] = []

  def post(url, body):
    posted.append((url, dict(body)))
    return {
      "access_token": "sk-ant-oat01-new",
      "refresh_token": "sk-ant-ort01-new",
      "expires_in": 28800,
      "scope": "user:profile user:inference",
      "account": {"email_address": "henry@example.com", "uuid": "acct-1"},
    }

  record = complete_anthropic_login(
    request,
    f"auth-code-1#{request.state}",
    store_path=path,
    now=1000.0,
    post=post,
  )
  assert record.identity == "henry@example.com"
  assert record.expires_at == 1000.0 + 28800
  _url, body = posted[0]
  assert body["grant_type"] == "authorization_code"
  assert body["code"] == "auth-code-1"
  assert body["code_verifier"] == request.code_verifier
  assert [stored.identity for stored in load_anthropic_oauth_store(path)] == [
    "henry@example.com"
  ]


def test_login_refuses_a_code_bound_to_another_request(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  request = start_anthropic_login()

  def post(url, body):  # pragma: no cover - must not be reached
    raise AssertionError("the code must not be exchanged when the state mismatches")

  with pytest.raises(AnthropicOAuthError, match="state does not match"):
    complete_anthropic_login(
      request, "auth-code-1#someone-elses-state", store_path=path, post=post
    )
  assert load_anthropic_oauth_store(path) == ()


def test_login_without_a_refresh_token_is_not_enrolled(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  request = start_anthropic_login()

  with pytest.raises(AnthropicOAuthError, match="no refresh token"):
    complete_anthropic_login(
      request,
      f"code#{request.state}",
      store_path=path,
      post=lambda url, body: {"access_token": "sk-ant-oat01-x", "expires_in": 3600},
    )
  assert load_anthropic_oauth_store(path) == ()


def test_login_identity_falls_back_to_the_profile_endpoint(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  request = start_anthropic_login()
  record = complete_anthropic_login(
    request,
    f"code#{request.state}",
    store_path=path,
    now=500.0,
    post=lambda url, body: {
      "access_token": "sk-ant-oat01-p",
      "refresh_token": "sk-ant-ort01-p",
      "expires_in": 100,
    },
    get_profile=lambda url, token: {"account": {"uuid": "acct-42"}},
  )
  assert record.identity == "acct-42"


def test_callback_paste_forms() -> None:
  assert parse_anthropic_callback("code-1#state-1") == ("code-1", "state-1")
  assert parse_anthropic_callback(
    "https://console.anthropic.com/oauth/code/callback?code=code-2&state=state-2"
  ) == ("code-2", "state-2")
  assert parse_anthropic_callback("?code=code-3&state=state-3") == ("code-3", "state-3")
  assert parse_anthropic_callback("  bare-code  ") == ("bare-code", "")


def test_anthropic_cli_login_enrolls_lists_and_removes_one_account(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  store = tmp_path / "oauth.json"
  opened: list[str] = []
  monkeypatch.setattr(agent_cli.webbrowser, "open", lambda url: opened.append(url))
  monkeypatch.setattr(
    agent_cli.getpass,
    "getpass",
    lambda _prompt: "code-9#" + opened[0].split("state=")[1],
  )
  monkeypatch.setattr(
    anthropic_oauth,
    "_post_token_endpoint",
    lambda url, body: {
      "access_token": "sk-ant-oat01-cli-access-token-value",
      "refresh_token": "sk-ant-ort01-cli",
      "expires_in": 28800,
      "account": {"email_address": "cli@example.com"},
    },
  )

  stdout = io.StringIO()
  assert agent_cli.main(
    ["auth", "login", "anthropic", "--store", str(store)], stdout=stdout
  ) == 0
  assert opened and opened[0].startswith("https://claude.ai/oauth/authorize?")
  assert "Enrolled cli@example.com" in stdout.getvalue()
  assert "Existing Claude Code and gateway sessions were not modified" in stdout.getvalue()

  listed = io.StringIO()
  assert agent_cli.main(
    ["auth", "list", "anthropic", "--store", str(store)], stdout=listed
  ) == 0
  # Masked: the operator sees which account and which credential, not the secret.
  assert "cli@example.com" in listed.getvalue()
  assert "sk-ant-oat01-cli-access-token-value" not in listed.getvalue()
  assert "sk-ant-oat01…alue" in listed.getvalue()

  removed = io.StringIO()
  assert agent_cli.main(
    ["auth", "remove", "anthropic", "cli@example.com", "--store", str(store)],
    stdout=removed,
  ) == 0
  assert load_anthropic_oauth_store(store) == ()
  assert agent_cli.main(
    ["auth", "list", "anthropic", "--store", str(store)], stdout=io.StringIO()
  ) == 1


def test_enrolling_an_account_does_not_mutate_an_existing_gateway_session_config(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
  monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
  monkeypatch.setenv("ANTHROPIC_AUTH_STORE_PATH", str(tmp_path / "oauth.json"))
  app = create_agent(
    "test",
    provider="anthropic",
    auth_token="sk-ant-oat01-existing",
  )
  config = app.state.gateway_config
  assert config.service_auth_config_resolver is not None
  [handle] = config.service_provider_handles.values()
  before = dict(config.service_auth_config_resolver(handle).auth_config)
  upsert_anthropic_oauth_record(tmp_path / "oauth.json", _record("new@example.com"))
  after = config.service_auth_config_resolver(handle).auth_config
  assert after == before
  assert after["auth_token"] == "sk-ant-oat01-existing"


def test_openai_login_without_identity_does_not_change_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("OPENAI_API_KEY", "existing-key")
  stderr = io.StringIO()
  assert agent_cli.main(["auth", "login", "openai"], stderr=stderr) == 1
  assert "identity_unresolved" in stderr.getvalue()
  assert "existing-key" == os.environ["OPENAI_API_KEY"]


def test_codex_login_preserves_existing_login(monkeypatch: pytest.MonkeyPatch) -> None:
  calls = []

  class Result:
    returncode = 0
    stdout = "Logged in using ChatGPT"
    stderr = ""

  monkeypatch.setattr(
    agent_cli.subprocess,
    "run",
    lambda args, **kwargs: calls.append(args) or Result(),
  )
  stdout = io.StringIO()
  assert agent_cli.main(["auth", "login", "codex"], stdout=stdout) == 0
  assert calls == [["codex", "login", "status"]]
  assert "Existing credentials and sessions were not modified" in stdout.getvalue()


def test_codex_login_uses_transactional_cx_enrollment_when_logged_out(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  calls = []

  class Result:
    def __init__(self, returncode):
      self.returncode = returncode
      self.stdout = ""
      self.stderr = ""

  results = iter([Result(1), Result(0)])
  monkeypatch.setattr(
    agent_cli.subprocess,
    "run",
    lambda args, **kwargs: calls.append(args) or next(results),
  )
  assert agent_cli.main(
    [
      "auth", "login", "codex",
      "--profile", "work-account",
      "--email", "work@example.com",
    ],
    stdout=io.StringIO(),
  ) == 0
  assert calls == [
    ["codex", "login", "status"],
    ["cx", "enroll", "work-account", "--email", "work@example.com"],
  ]


def test_codex_logged_out_requires_explicit_safe_enrollment_identity(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  class Result:
    returncode = 1
    stdout = ""
    stderr = "not logged in"

  monkeypatch.setattr(agent_cli.subprocess, "run", lambda *args, **kwargs: Result())
  stderr = io.StringIO()
  assert agent_cli.main(["auth", "login", "codex"], stderr=stderr) == 2
  assert "requires both --profile and --email" in stderr.getvalue()


def test_store_path_defaults_under_user_data_dir(tmp_path: Path) -> None:
  assert resolve_anthropic_auth_store_path(environ={"USER_DATA_DIR": str(tmp_path)}) == (
    tmp_path / "anthropic" / "oauth.json"
  )


def test_expired_account_refreshes_before_use_and_persists_the_rotated_token(
  tmp_path: Path,
) -> None:
  path = tmp_path / "oauth.json"
  upsert_anthropic_oauth_record(path, _record("stale@example.com", expires_at=500.0))
  bodies: list[dict] = []

  def post(url, body):
    bodies.append(dict(body))
    return {
      "access_token": "sk-ant-oat01-rotated-access",
      "refresh_token": "sk-ant-ort01-rotated-refresh",
      "expires_in": 28800,
    }

  sources = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)}
  )
  record = sources.credentials[0].record
  assert record is not None and record.needs_refresh(now=1000.0)
  refreshed = refresh_anthropic_oauth_record(
    record, store_path=path, now=1000.0, post=post
  )

  assert refreshed.access_token == "sk-ant-oat01-rotated-access"
  assert refreshed.expires_at == 1000.0 + 28800
  assert bodies == [
    {
      "grant_type": "refresh_token",
      "refresh_token": "sk-ant-ort01-stale@example.com-refresh",
      "client_id": ANTHROPIC_OAUTH_CLIENT_ID,
    }
  ]
  # The rotated refresh token is the one on disk: presenting the previous one
  # again would be rejected and would strand the account.
  [stored] = load_anthropic_oauth_store(path)
  assert stored.refresh_token == "sk-ant-ort01-rotated-refresh"
  assert stored.access_token == "sk-ant-oat01-rotated-access"
  assert stored.last_error == ""


def test_selection_refreshes_the_expired_account_it_is_about_to_bind(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  path = tmp_path / "oauth.json"
  upsert_anthropic_oauth_record(path, _record("stale@example.com", expires_at=0.0))
  monkeypatch.setattr(
    anthropic_oauth,
    "_post_token_endpoint",
    lambda url, body: {
      "access_token": "sk-ant-oat01-bound-fresh",
      "refresh_token": "sk-ant-ort01-bound-fresh",
      "expires_in": 28800,
    },
  )
  sources = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)}
  )

  selected = select_anthropic_credential_source(sources)
  assert selected is not None
  assert selected.token == "sk-ant-oat01-bound-fresh"
  [stored] = load_anthropic_oauth_store(path)
  assert selected.record == stored
  assert selected.store_path == path
  assert selected.source_metadata() == {**stored.source_metadata(), "automatic": True}


def test_failed_refresh_marks_the_account_and_serves_the_next_sibling(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  path = tmp_path / "oauth.json"
  upsert_anthropic_oauth_record(path, _record("stale@example.com", expires_at=0.0))
  upsert_anthropic_oauth_record(path, _record("healthy@example.com"))

  def failing_post(url, body):
    raise AnthropicOAuthError("Anthropic OAuth token request failed (400): invalid_grant")

  monkeypatch.setattr(anthropic_oauth, "_post_token_endpoint", failing_post)
  sources = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)}
  )
  selected = select_anthropic_credential_source(sources)
  assert selected is not None
  assert selected.token == "sk-ant-oat01-healthy@example.com-access"
  stale, healthy = load_anthropic_oauth_store(path)
  # The record is marked, never deleted: re-enrolling is the operator's remedy.
  assert stale.identity == "stale@example.com"
  assert stale.last_error
  assert stale.refresh_token == "sk-ant-ort01-stale@example.com-refresh"
  assert healthy.last_error == ""


def test_user_store_lives_under_that_users_private_data_root(tmp_path: Path) -> None:
  environ = {"USER_DATA_DIR": str(tmp_path)}

  assert resolve_anthropic_auth_store_path(environ=environ, user_scope=1) == (
    tmp_path / "users" / "1" / "anthropic" / "oauth.json"
  )
  # The scope is a property of the credential material, so a bound credential
  # finds the same store without being told the identity a second time.
  assert resolve_anthropic_auth_store_path(
    {ANTHROPIC_USER_SCOPE_FIELD: "1"}, environ=environ
  ) == (tmp_path / "users" / "1" / "anthropic" / "oauth.json")
  # No user: the org store every user's pool ends with.
  assert resolve_anthropic_auth_store_path(environ=environ) == (
    tmp_path / "anthropic" / "oauth.json"
  )


def test_a_users_pool_is_their_accounts_then_the_org_and_never_another_users(
  tmp_path: Path,
) -> None:
  """The pool order, stated as one derivation and checked for both users.

  Henry's personal Claude subscription may serve his own turns and nothing
  else: a credential enrolled under `risk_user_id` 1 must never appear in the
  pool resolved for user 2, and user 2 — who has enrolled nothing — must see
  no credentials, including the deployment owner's seats.
  """

  environ = {
    "USER_DATA_DIR": str(tmp_path),
    "ANTHROPIC_AUTH_TOKEN": "sk-ant-oat01-org-primary",
    # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: only user 1 owns these seats.
    "GATEWAY_USER_KEYS": json.dumps([{"slug": "henry", "risk_user_id": 1, "role": "owner"}]),
  }
  upsert_anthropic_oauth_record(
    resolve_anthropic_auth_store_path(environ=environ, user_scope=1),
    _record("henry@example.com"),
  )
  upsert_anthropic_oauth_record(
    resolve_anthropic_auth_store_path(environ=environ),
    _record("org@example.com"),
  )

  first = resolve_anthropic_credentials(environ=environ, user_scope=1)
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: the owner includes the org tier.
  assert first.keys == ("henry@example.com", "sk-ant-oat01-org-primary", "org@example.com")

  second = resolve_anthropic_credentials(environ=environ, user_scope=2)
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: user 2 cannot use user 1's seats.
  assert second.keys == ()
  assert "sk-ant-oat01-henry@example.com-access" not in second.tokens



def test_setup_token_enrolls_as_a_sibling_keyed_by_its_account(tmp_path: Path) -> None:
  """`claude setup-token` accounts join a pool without a refresh grant.

  Anthropic's profile endpoint refuses a setup token's scope, so the account
  key is derived from the token: two users who enroll the same account share
  one key, and one usage-limited account is therefore parked for both.
  """

  environ = {"USER_DATA_DIR": str(tmp_path)}
  token = "sk-ant-oat01-shared-subscription-token"
  first = enroll_anthropic_setup_token(
    token,
    store_path=resolve_anthropic_auth_store_path(environ=environ, user_scope=1),
  )
  second = enroll_anthropic_setup_token(
    token,
    store_path=resolve_anthropic_auth_store_path(environ=environ, user_scope=2),
  )

  assert first.identity == second.identity
  assert token not in first.identity
  assert first.refresh_token == ""
  assert first.needs_refresh(now=9_999_999_999.0) is False
  assert resolve_anthropic_credentials(environ=environ, user_scope=1).keys == (
    first.identity,
  )


def test_refresh_is_written_back_to_the_store_that_owns_the_account(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  """A user's expired account refreshes into the user's store, not the org's."""

  environ = {"USER_DATA_DIR": str(tmp_path)}
  user_store = resolve_anthropic_auth_store_path(environ=environ, user_scope=4)
  org_store = resolve_anthropic_auth_store_path(environ=environ)
  upsert_anthropic_oauth_record(user_store, _record("stale@example.com", expires_at=0.0))
  upsert_anthropic_oauth_record(org_store, _record("org@example.com"))
  monkeypatch.setattr(
    anthropic_oauth,
    "_post_token_endpoint",
    lambda url, body: {
      "access_token": "sk-ant-oat01-user-fresh",
      "refresh_token": "sk-ant-ort01-user-fresh",
      "expires_in": 28800,
    },
  )

  sources = resolve_anthropic_credentials(environ=environ, user_scope=4)
  selected = select_anthropic_credential_source(sources)
  assert selected is not None
  assert selected.token == "sk-ant-oat01-user-fresh"
  assert selected.store_path == user_store

  [stored] = load_anthropic_oauth_store(user_store)
  assert stored.access_token == "sk-ant-oat01-user-fresh"
  [org] = load_anthropic_oauth_store(org_store)
  assert org.access_token == "sk-ant-oat01-org@example.com-access"


def test_cli_enrolls_a_setup_token_from_stdin_into_one_users_pool(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  """`auth enroll anthropic --setup-token --user 1`, the production recipe.

  The token is never an argument and never echoed: it arrives on stdin and the
  command reports the account key and a masked token. It lands in that user's
  store, so the org pool other users are served is unchanged.
  """

  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  monkeypatch.delenv("ANTHROPIC_AUTH_STORE_PATH", raising=False)
  token = "sk-ant-oat01-henry-personal-subscription-token"
  monkeypatch.setattr(agent_cli.sys, "stdin", io.StringIO(f"{token}\n"))
  stdout = io.StringIO()

  assert agent_cli.main(
    ["auth", "enroll", "anthropic", "--setup-token", "--user", "1"], stdout=stdout
  ) == 0

  printed = stdout.getvalue()
  assert token not in printed
  assert "sk-ant-oat01…oken" in printed
  [record] = load_anthropic_oauth_store(
    tmp_path / "users" / "1" / "anthropic" / "oauth.json"
  )
  assert record.access_token == token
  assert load_anthropic_oauth_store(tmp_path / "anthropic" / "oauth.json") == ()
  assert resolve_anthropic_credentials(
    environ={"USER_DATA_DIR": str(tmp_path)}, user_scope=1
  ).tokens == (token,)


@pytest.mark.parametrize("user", ["alice", "seat@example.com", "0", "01"])
def test_cli_enroll_with_a_user_that_names_no_risk_user_id_is_refused_and_writes_no_store(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, user: str,
) -> None:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  monkeypatch.delenv("ANTHROPIC_AUTH_STORE_PATH", raising=False)
  token = "sk-ant-oat01-misrouted-personal-subscription-token"
  monkeypatch.setattr(agent_cli.sys, "stdin", io.StringIO(f"{token}\n"))
  stderr = io.StringIO()

  assert agent_cli.main(
    ["auth", "enroll", "anthropic", "--setup-token", "--user", user],
    stdout=io.StringIO(), stderr=stderr,
  ) == 2

  assert stderr.getvalue().startswith("agent: --user: auth_user_scope must be a positive risk_user_id")
  assert token not in stderr.getvalue()
  assert not (tmp_path / "anthropic").exists() and not (tmp_path / "users").exists()


@pytest.mark.parametrize("legacy", [True, False])
def test_legacy_migration_persists_one_generation_across_reload(
  tmp_path: Path, legacy: bool,
) -> None:
  path = tmp_path / "oauth.json"
  original = _record("migrated@example.com")
  if legacy:
    payload = {"auth_token": original.access_token, "source": "claude-setup-token"}
    grant_material = original.access_token
  else:
    entry = original.to_payload()
    for name in ("generation_id", "grant_hash", "credential_kind"):
      entry.pop(name)
    payload = {"version": 2, "accounts": [entry]}
    grant_material = original.refresh_token
  path.write_text(json.dumps(payload), encoding="utf-8")
  path.chmod(0o644)

  [first] = load_anthropic_oauth_store(path)
  migrated_bytes = path.read_bytes()
  [second] = load_anthropic_oauth_store(path)
  assert first.source_metadata() == second.source_metadata()
  assert first.grant_hash == hashlib.sha256(grant_material.encode()).hexdigest()
  assert first.generation_id
  assert path.read_bytes() == migrated_bytes
  assert stat.S_IMODE(path.stat().st_mode) == 0o600
  recovered = resolve_anthropic_credentials(
    {"credential_source": first.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)},
  ).credentials[0]
  assert recovered.token == original.access_token
  assert recovered.source_metadata() == first.source_metadata()


def test_exact_materialization_refreshes_material_without_changing_source_grant(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  path = tmp_path / "oauth.json"
  [original] = upsert_anthropic_oauth_record(
    path, _record("grant@example.com", expires_at=0.0),
  )
  metadata = original.source_metadata()
  env = {"ANTHROPIC_AUTH_STORE_PATH": str(path)}
  monkeypatch.setattr(
    anthropic_oauth, "_post_token_endpoint",
    lambda url, body: {
      "access_token": "fixture-rotated-access",
      "refresh_token": "fixture-rotated-refresh",
      "expires_in": 28800,
    },
  )
  sources = resolve_anthropic_credentials({"credential_source": metadata, ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env)
  materialized = select_anthropic_credential_source(sources, now=1000.0)
  assert materialized is not None
  assert materialized.token == "fixture-rotated-access"
  assert materialized.source_metadata() == {**metadata, "automatic": True}
  assert set(metadata) == {"account_identity", "grant_hash", "generation_id", "generation_ref"}
  assert original.access_token not in metadata["generation_ref"]
  assert str(path) not in metadata["generation_ref"]
  assert metadata["grant_hash"] == hashlib.sha256(original.refresh_token.encode()).hexdigest()
  recovered = resolve_anthropic_credentials(
    {"credential_source": metadata, ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env,
  ).credentials[0]
  assert not recovered.prepared
  assert replace(recovered, automatic=True, prepared=True) == materialized
  [stored] = load_anthropic_oauth_store(path)
  assert stored.refresh_token == "fixture-rotated-refresh"
  assert stored.source_metadata() == metadata
  assert original.refresh_token not in path.read_text()


def test_same_account_reconsent_supersedes_original_generation_in_its_pool_slot(
  tmp_path: Path,
) -> None:
  path = tmp_path / "oauth.json"
  env = {"ANTHROPIC_AUTH_STORE_PATH": str(path)}

  def consent(access: str, refresh: str) -> AnthropicOAuthRecord:
    request = start_anthropic_login()
    return complete_anthropic_login(
      request, f"fixture-code#{request.state}", store_path=path, now=1000.0,
      post=lambda url, body: {
        "access_token": access,
        "refresh_token": refresh,
        "expires_in": 28800,
        "account": {"email_address": "same@example.com"},
      },
    )

  original = consent("fixture-first-access", "fixture-first-grant")
  upsert_anthropic_oauth_record(path, _record("sibling@example.com"))
  replacement = consent("fixture-next-access", "fixture-next-grant")

  assert replacement.identity == original.identity
  assert replacement.grant_hash != original.grant_hash
  assert replacement.generation_id != original.generation_id
  active = load_anthropic_oauth_store(path)
  assert [record.identity for record in active] == ["same@example.com", "sibling@example.com"]
  assert active[0] == replacement
  with pytest.raises(AnthropicSourceError) as missing:
    resolve_anthropic_credentials({"credential_source": original.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env)
  assert missing.value.code == "credential_unavailable"
  assert missing.value.reason == "superseded"
  assert missing.value.next_call
  assert resolve_anthropic_credentials(
    {"credential_source": replacement.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env,
  ).credentials[0].token == replacement.access_token
  assert original.access_token not in path.read_text()
  assert original.refresh_token not in path.read_text()


def test_static_api_key_reobservation_and_replacement_have_exact_source_generations(
  tmp_path: Path,
) -> None:
  source = "env:ANTHROPIC_API_KEY"
  env = {"USER_DATA_DIR": str(tmp_path), "ANTHROPIC_API_KEY": "fixture-api-key-first"}
  original = register_anthropic_static_credential(
    env["ANTHROPIC_API_KEY"], source=source, environ=env, user_scope=7,
  )
  assert original is not None and original.record is not None
  path = resolve_anthropic_auth_store_path(environ=env)
  assert original.store_path == path
  assert original.account_identity == "api-key-" + hashlib.sha256(original.token.encode()).hexdigest()[:16]
  assert original.grant_hash == hashlib.sha256(original.token.encode()).hexdigest()
  repeated = register_anthropic_static_credential(
    original.token, source=source, environ=env, user_scope=7,
  )
  assert repeated is not None
  assert repeated.source_metadata() == original.source_metadata()
  assert load_anthropic_oauth_store(path) == ()
  # Deployment keys are never ambient members of a user's subscription pool.
  assert resolve_anthropic_credentials(environ=env, user_scope=7).credentials == ()

  env["ANTHROPIC_API_KEY"] = "fixture-api-key-replacement"
  replacement = register_anthropic_static_credential(
    env["ANTHROPIC_API_KEY"], source=source, environ=env, user_scope=7,
  )
  assert replacement is not None
  assert replacement.generation_id != original.generation_id
  assert load_anthropic_oauth_store(path) == ()
  assert original.token not in path.read_text()
  assert stat.S_IMODE(path.stat().st_mode) == 0o600
  assert not resolve_anthropic_auth_store_path(environ=env, user_scope=7).exists()


def test_empty_static_source_does_not_invent_a_generation_and_removal_discards_material(
  tmp_path: Path,
) -> None:
  env = {"USER_DATA_DIR": str(tmp_path)}
  assert register_anthropic_static_credential("", environ=env) is None
  path = resolve_anthropic_auth_store_path(environ=env)
  assert not path.exists()
  key = register_anthropic_static_credential(
    "fixture-deployment-key", environ=env,
  )
  assert key is not None
  assert register_anthropic_static_credential(
    "", environ=env,
  ) is None
  assert key.store_path is not None
  saved = json.loads(key.store_path.read_text())
  assert saved["static_credentials"] == []
  assert key.token not in key.store_path.read_text()


@pytest.mark.parametrize("malformed", [7, True, "   "])
def test_malformed_stored_workspace_id_fails_load_and_never_truncates_other_records(
  tmp_path: Path, malformed: object,
) -> None:
  env = {"USER_DATA_DIR": str(tmp_path)}
  assert register_anthropic_static_credential("fixture-key-valid", environ=env) is not None
  path = resolve_anthropic_auth_store_path(environ=env)
  payload = json.loads(path.read_text())
  damaged = {
    **payload["static_credentials"][0],
    "identity": "api-key-damaged",
    "access_token": "fixture-key-damaged",
    "workspace_id": malformed,
  }
  payload["static_credentials"].append(damaged)
  path.write_text(json.dumps(payload))
  before = path.read_text()

  with pytest.raises(AnthropicOAuthError, match="workspace_id"):
    load_anthropic_oauth_store(path)
  with pytest.raises(AnthropicOAuthError, match="workspace_id"):
    register_anthropic_static_credential("fixture-key-other", environ=env)

  assert path.read_text() == before


def test_exact_generation_lookup_never_crosses_user_custody_or_matches_same_account(
  tmp_path: Path,
) -> None:
  env = {
    "USER_DATA_DIR": str(tmp_path),
    # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: user 1 owns the org account.
    "GATEWAY_USER_KEYS": json.dumps([{"slug": "henry", "risk_user_id": 1, "role": "owner"}]),
  }
  user_path = resolve_anthropic_auth_store_path(environ=env, user_scope=1)
  org_path = resolve_anthropic_auth_store_path(environ=env)
  [private] = upsert_anthropic_oauth_record(user_path, _record("same@example.com"))
  [shared] = upsert_anthropic_oauth_record(
    org_path, replace(_record("same@example.com"), access_token="fixture-org-access"),
  )
  assert resolve_anthropic_credentials(
    {"credential_source": private.source_metadata()}, environ=env, user_scope=1,
  ).credentials[0].token == private.access_token
  with pytest.raises(AnthropicSourceError) as missing:
    resolve_anthropic_credentials(
      {"credential_source": private.source_metadata()}, environ=env, user_scope=2,
    )
  assert missing.value.reason == "missing"
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: only its owner can observe the org grant.
  with pytest.raises(AnthropicSourceError) as unobservable:
    resolve_anthropic_credentials(
      {"credential_source": shared.source_metadata()}, environ=env, user_scope=2,
    )
  assert unobservable.value.reason == "unobservable"
  assert resolve_anthropic_credentials(
    {"credential_source": shared.source_metadata()}, environ=env, user_scope=1,
  ).credentials[0].token == shared.access_token
  with pytest.raises(AnthropicSourceError) as unknown:
    resolve_anthropic_credentials(
      {"credential_source": {"generation_ref": "fixture-secret-ref-not-enrolled"}},
      environ=env, user_scope=1,
    )
  assert "fixture-secret-ref-not-enrolled" not in str(unknown.value)


def test_environment_array_sources_keep_membership_identity_across_reordering_and_removal_from_the_array(
  tmp_path: Path,
) -> None:
  env = {
    "USER_DATA_DIR": str(tmp_path),
    "ANTHROPIC_AUTH_TOKENS": json.dumps(["fixture-member-a", "fixture-member-b"]),
    # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: both scopes own these seats.
    "GATEWAY_USER_KEYS": json.dumps([
      {"slug": "user-one", "risk_user_id": 1, "role": "owner"},
      {"slug": "user-two", "risk_user_id": 2, "role": "owner"},
    ]),
  }
  original = resolve_anthropic_credentials(environ=env, user_scope=1)
  first, second = original.credentials
  assert first.store_path == second.store_path == original.store_path
  assert load_anthropic_oauth_store(original.store_path) == ()
  assert original.user_store_path is not None and not original.user_store_path.exists()
  env["ANTHROPIC_AUTH_TOKENS"] = json.dumps(["fixture-member-b", "fixture-member-a"])
  reordered = resolve_anthropic_credentials(environ=env, user_scope=2)
  assert reordered.tokens == ("fixture-member-b", "fixture-member-a")
  assert [credential.generation_ref for credential in reordered.credentials] == [
    second.generation_ref, first.generation_ref,
  ]
  env["ANTHROPIC_AUTH_TOKENS"] = json.dumps(["fixture-member-b", "fixture-member-c"])
  updated = resolve_anthropic_credentials(environ=env, user_scope=2)
  assert updated.tokens == ("fixture-member-b", "fixture-member-c")
  assert updated.credentials[0].generation_ref == second.generation_ref
  assert updated.credentials[1].generation_ref not in (first.generation_ref, second.generation_ref)
  # Removed from the array is superseded for the exact lookup, never retired.
  with pytest.raises(AnthropicSourceError) as superseded:
    resolve_anthropic_credentials(
      {"credential_source": first.source_metadata()}, environ=env, user_scope=2,
    )
  assert superseded.value.reason == "superseded"
  assert resolve_anthropic_credentials(
    {"credential_source": second.source_metadata()}, environ=env, user_scope=2,
  ).credentials[0].token == second.token
  assert first.token in original.store_path.read_text()
  env["ANTHROPIC_AUTH_TOKENS"] = json.dumps(["fixture-member-a", "fixture-member-b"])
  restored = resolve_anthropic_credentials(environ=env, user_scope=1)
  assert [credential.generation_ref for credential in restored.credentials] == [
    first.generation_ref, second.generation_ref,
  ]


def test_environment_singleton_replacement_preserves_other_env_source_members(
  tmp_path: Path,
) -> None:
  env = {
    "USER_DATA_DIR": str(tmp_path),
    "ANTHROPIC_AUTH_TOKEN": "fixture-primary-env-token",
    "CLAUDE_CODE_OAUTH_TOKEN": "fixture-other-env-token",
  }
  first, other = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env).credentials
  env["ANTHROPIC_AUTH_TOKEN"] = "fixture-replacement-env-token"
  replacement, retained = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env).credentials
  assert retained.generation_ref == other.generation_ref
  assert replacement.generation_ref != first.generation_ref
  with pytest.raises(AnthropicSourceError) as missing:
    resolve_anthropic_credentials({"credential_source": first.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env)
  assert missing.value.reason == "superseded"
  assert resolve_anthropic_credentials(
    {"credential_source": retained.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env,
  ).credentials[0].token == other.token


def test_captured_refresh_record_cannot_overwrite_new_consent(
  tmp_path: Path,
) -> None:
  path = tmp_path / "oauth.json"
  [original] = upsert_anthropic_oauth_record(path, _record("same@example.com", expires_at=0.0))
  [replacement] = upsert_anthropic_oauth_record(
    path, replace(_record("same@example.com"), access_token="fixture-new-consent", refresh_token="fixture-new-grant"),
  )
  posts: list[object] = []
  with pytest.raises(AnthropicSourceError) as missing:
    refresh_anthropic_oauth_record(
      original, store_path=path, now=1000.0,
      post=lambda url, body: posts.append(body) or {},
    )
  assert missing.value.reason == "superseded"
  assert posts == []
  assert load_anthropic_oauth_store(path) == (replacement,)


def test_concurrent_refreshers_never_reuse_a_captured_rotating_refresh_token(
  tmp_path: Path,
) -> None:
  path = tmp_path / "oauth.json"
  [original] = upsert_anthropic_oauth_record(path, _record("same@example.com", expires_at=0.0))
  entered = Event()
  release = Event()
  second_started = Event()
  posted: list[str] = []

  def post(url, body):
    posted.append(body["refresh_token"])
    entered.set()
    assert release.wait(5)
    return {"access_token": "fixture-fresh-access", "refresh_token": "fixture-fresh-refresh", "expires_in": 28800}

  def second_refresh():
    second_started.set()
    return refresh_anthropic_oauth_record(original, store_path=path, now=1000.0, post=post)

  with ThreadPoolExecutor(max_workers=2) as executor:
    first = executor.submit(refresh_anthropic_oauth_record, original, store_path=path, now=1000.0, post=post)
    try:
      assert entered.wait(5)
      second = executor.submit(second_refresh)
      assert second_started.wait(5)
    finally:
      release.set()
    first_result, second_result = first.result(5), second.result(5)
  assert posted == [original.refresh_token]
  assert first_result == second_result
  assert first_result.source_metadata() == original.source_metadata()
  assert load_anthropic_oauth_store(path) == (first_result,)


@pytest.mark.parametrize("mutation", ["consent", "remove"])
def test_consent_and_removal_serialize_after_the_refresh_exchange(
  tmp_path: Path, mutation: str,
) -> None:
  """Consent/removal waits for the shared refresh lock, then replaces or retires
  the refreshed generation without leaving any of its token material active."""

  path = tmp_path / "oauth.json"
  env = {"ANTHROPIC_AUTH_STORE_PATH": str(path)}
  [original] = upsert_anthropic_oauth_record(path, _record("same@example.com", expires_at=0.0))
  entered = Event()
  release = Event()
  mutation_started = Event()
  mutation_finished = Event()

  def post(url, body):
    entered.set()
    assert release.wait(5)
    return {"access_token": "fixture-refreshed-access", "refresh_token": "fixture-refreshed-refresh", "expires_in": 28800}

  def mutate():
    mutation_started.set()
    try:
      if mutation == "remove":
        return remove_anthropic_oauth_record(path, original.identity)
      return upsert_anthropic_oauth_record(
        path, replace(_record(original.identity), access_token="fixture-consent-access", refresh_token="fixture-consent-grant"),
      )
    finally:
      mutation_finished.set()

  with ThreadPoolExecutor(max_workers=2) as executor:
    refresh = executor.submit(refresh_anthropic_oauth_record, original, store_path=path, now=1000.0, post=post)
    try:
      assert entered.wait(5)
      mutation_future = executor.submit(mutate)
      assert mutation_started.wait(5)
      assert not mutation_finished.wait(0.2)
    finally:
      release.set()
    refreshed = refresh.result(5)
    mutation_future.result(5)
  assert refreshed.access_token == "fixture-refreshed-access"
  assert refreshed.generation_id == original.generation_id
  active = load_anthropic_oauth_store(path)
  if mutation == "remove":
    assert active == ()
  else:
    assert len(active) == 1
    assert active[0].access_token == "fixture-consent-access"
    assert active[0].generation_id != original.generation_id
  with pytest.raises(AnthropicSourceError) as missing:
    resolve_anthropic_credentials({"credential_source": original.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env)
  assert missing.value.reason == ("removed" if mutation == "remove" else "superseded")
  assert "fixture-refreshed-access" not in path.read_text()
  assert "fixture-refreshed-refresh" not in path.read_text()


def test_source_repr_and_refresh_failure_never_expose_credential_material(
  tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
  path = tmp_path / "oauth.json"
  [record] = upsert_anthropic_oauth_record(path, _record("private@example.com", expires_at=0.0))
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)})
  for material in (record.access_token, record.refresh_token):
    assert material not in repr(record)
    assert material not in repr(sources)

  def failure(url, body):
    raise AnthropicOAuthError(f"fixture endpoint echoed {record.refresh_token}")

  with pytest.raises(AnthropicOAuthError) as failed:
    refresh_anthropic_oauth_record(record, store_path=path, now=1000.0, post=failure)
  monkeypatch.setattr(anthropic_oauth, "_post_token_endpoint", failure)
  caplog.set_level("INFO", logger=anthropic_oauth.__name__)
  selected = select_anthropic_credential_source(sources, now=1000.0)
  assert selected is not None
  assert selected.source_metadata() == {**record.source_metadata(), "automatic": True}
  assert caplog.records
  [stored] = load_anthropic_oauth_store(path)
  for material in (record.access_token, record.refresh_token):
    assert material not in str(failed.value)
    assert material not in stored.last_error
    assert material not in caplog.text


def test_empty_pool_selection_returns_no_source_or_invented_generation(tmp_path: Path) -> None:
  env = {"USER_DATA_DIR": str(tmp_path)}
  sources = resolve_anthropic_credentials(environ=env, user_scope=3)
  assert select_anthropic_credential_source(sources) is None
  assert not sources.store_path.exists()
  assert sources.user_store_path is not None and not sources.user_store_path.exists()


def test_reconsent_with_identical_returned_material_still_creates_a_new_generation(
  tmp_path: Path,
) -> None:
  path = tmp_path / "oauth.json"
  request = start_anthropic_login()

  def login():
    return complete_anthropic_login(
      request, f"fixture-code#{request.state}", store_path=path, now=1000.0,
      post=lambda url, body: {
        "access_token": "fixture-consent-access",
        "refresh_token": "fixture-consent-refresh",
        "expires_in": 28800,
        "account": {"email_address": "same@example.com"},
      },
    )

  original, replacement = login(), login()
  assert original.grant_hash == replacement.grant_hash
  assert original.generation_id != replacement.generation_id
  assert load_anthropic_oauth_store(path) == (replacement,)
  with pytest.raises(AnthropicSourceError) as missing:
    resolve_anthropic_credentials(
      {"credential_source": original.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
      environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)},
    )
  assert missing.value.reason == "superseded"


@pytest.mark.parametrize("with_metadata", [False, True])
def test_bound_environment_config_preserves_original_org_source_without_user_clone(
  tmp_path: Path, with_metadata: bool,
) -> None:
  env = {"USER_DATA_DIR": str(tmp_path), "ANTHROPIC_AUTH_TOKEN": "fixture-org-token"}
  original_sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env, user_scope=7)
  original = select_anthropic_credential_source(original_sources)
  assert original is not None
  cfg: dict[str, object] = {"auth_token": original.token, ANTHROPIC_USER_SCOPE_FIELD: "7", ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}
  if with_metadata:
    cfg["credential_source"] = original.source_metadata()

  repeated_sources = resolve_anthropic_credentials(cfg, environ=env)
  repeated = select_anthropic_credential_source(repeated_sources)
  assert repeated is not None
  assert repeated.generation_ref == original.generation_ref
  assert repeated.store_path == original_sources.store_path
  assert repeated.record is not None and repeated.record.source.startswith("env:ANTHROPIC_AUTH_TOKEN:")
  assert anthropic_oauth.ensure_fresh_anthropic_credential(original.token, config=cfg, environ=env) == original.token
  assert original_sources.user_store_path is not None
  assert not original_sources.user_store_path.exists()
  saved = json.loads(original_sources.store_path.read_text())
  assert saved["static_credentials"][0]["source"].startswith("env:ANTHROPIC_AUTH_TOKEN:")

  saved_bytes = original_sources.store_path.read_bytes()
  env["ANTHROPIC_AUTH_TOKEN"] = ""
  # An emptied env name only limits this process's view: nothing is retired.
  with pytest.raises(AnthropicSourceError) as unobservable:
    resolve_anthropic_credentials(cfg, environ=env)
  assert unobservable.value.reason == "unobservable"
  with pytest.raises(AnthropicSourceError) as exact:
    resolve_anthropic_credentials(
      {"credential_source": original.source_metadata()}, environ=env, user_scope=7,
    )
  assert exact.value.reason == "unobservable"
  assert not original_sources.user_store_path.exists()
  assert original_sources.store_path.read_bytes() == saved_bytes
  assert original.token in original_sources.store_path.read_text()


def test_bound_source_metadata_retains_original_grant_after_access_token_refresh(
  tmp_path: Path,
) -> None:
  env = {"USER_DATA_DIR": str(tmp_path)}
  user_path = resolve_anthropic_auth_store_path(environ=env, user_scope=7)
  [original] = upsert_anthropic_oauth_record(
    user_path, _record("same@example.com", expires_at=0.0),
  )
  cfg: dict[str, object] = {
    "auth_token": original.access_token,
    ANTHROPIC_USER_SCOPE_FIELD: "7",
    "credential_source": original.source_metadata(),
  }
  refreshed = refresh_anthropic_oauth_record(
    original, store_path=user_path, now=1000.0,
    post=lambda url, body: {
      "access_token": "fixture-grant-refreshed-access",
      "refresh_token": "fixture-grant-refreshed-refresh",
      "expires_in": 28800,
    },
  )
  resolved = resolve_anthropic_credentials(cfg, environ=env)
  assert len(resolved.credentials) == 1
  assert resolved.credentials[0].token == refreshed.access_token
  assert resolved.credentials[0].source_metadata() == original.source_metadata()
  assert anthropic_oauth.ensure_fresh_anthropic_credential(
    original.access_token, config=cfg, environ=env, now=1000.0,
  ) == refreshed.access_token
  saved = json.loads(user_path.read_text())
  assert saved["static_credentials"] == []

  [replacement] = upsert_anthropic_oauth_record(
    user_path,
    replace(_record(original.identity), access_token="fixture-new-consent", refresh_token="fixture-new-consent-grant"),
  )
  # Even bytes matching the current successor cannot substitute for known X.
  cfg["auth_token"] = replacement.access_token
  with pytest.raises(AnthropicSourceError) as superseded:
    resolve_anthropic_credentials(cfg, environ=env)
  assert superseded.value.reason == "superseded"
  with pytest.raises(AnthropicSourceError):
    anthropic_oauth.ensure_fresh_anthropic_credential(
      replacement.access_token, config=cfg, environ=env, now=1000.0,
    )
  assert load_anthropic_oauth_store(user_path) == (replacement,)
  assert json.loads(user_path.read_text())["static_credentials"] == []


@pytest.mark.parametrize("name", [
  "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_AUTH_TOKENS",
  "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY",
])
def test_process_without_source_environment_cannot_retire_durable_generation(
  tmp_path: Path, name: str,
) -> None:
  token = "fixture-authoritative-material"
  authoritative_env = {
    "USER_DATA_DIR": str(tmp_path),
    name: json.dumps([token]) if name == "ANTHROPIC_AUTH_TOKENS" else token,
  }
  if name == "ANTHROPIC_API_KEY":
    original = register_anthropic_static_credential(token, environ=authoritative_env)
  else:
    [original] = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=authoritative_env).credentials
  assert original is not None and original.store_path is not None
  saved_bytes = original.store_path.read_bytes()
  unobserving_env = {"USER_DATA_DIR": str(tmp_path)}

  assert resolve_anthropic_credentials(environ=unobserving_env).credentials == ()
  assert original.store_path.read_bytes() == saved_bytes
  if name != "ANTHROPIC_API_KEY":
    for with_metadata in (False, True):
      cfg: dict[str, object] = {"auth_token": token, ANTHROPIC_USER_SCOPE_FIELD: "7"}
      if with_metadata:
        cfg["credential_source"] = original.source_metadata()
      with pytest.raises(AnthropicSourceError) as unavailable_bound:
        resolve_anthropic_credentials(cfg, environ=unobserving_env)
      assert unavailable_bound.value.reason == "unobservable"
      assert original.store_path.read_bytes() == saved_bytes
      assert not resolve_anthropic_auth_store_path(environ=unobserving_env, user_scope=7).exists()
    [recovered] = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=authoritative_env).credentials
  else:
    recovered = register_anthropic_static_credential(token, environ=authoritative_env)
  assert recovered is not None
  assert recovered.source_metadata() == original.source_metadata()
  assert original.store_path.read_bytes() == saved_bytes


def test_partial_environment_never_retires_an_unobserved_or_emptied_source(
  tmp_path: Path,
) -> None:
  env = {
    "USER_DATA_DIR": str(tmp_path),
    "ANTHROPIC_AUTH_TOKEN": "fixture-first-visible-token",
    "CLAUDE_CODE_OAUTH_TOKEN": "fixture-second-visible-token",
  }
  first, second = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env).credentials
  assert second.store_path is not None
  saved_bytes = second.store_path.read_bytes()
  partial_env = {"USER_DATA_DIR": str(tmp_path), "ANTHROPIC_AUTH_TOKEN": ""}
  # The partial process sees nothing and serves nothing, but retires nothing.
  assert resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=partial_env).credentials == ()
  assert second.store_path.read_bytes() == saved_bytes
  assert first.token in second.store_path.read_text()
  for credential in (first, second):
    with pytest.raises(AnthropicSourceError) as unobservable:
      resolve_anthropic_credentials({"credential_source": credential.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=partial_env)
    assert unobservable.value.reason == "unobservable"
  assert second.store_path.read_bytes() == saved_bytes
  restored = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env).credentials
  assert [credential.generation_ref for credential in restored] == [
    first.generation_ref, second.generation_ref,
  ]
  assert second.store_path.read_bytes() == saved_bytes


@pytest.mark.parametrize("observation", ["subset", "empty"])
def test_environment_array_subset_or_empty_never_retires_unobserved_generations(
  tmp_path: Path, observation: str,
) -> None:
  members = ["fixture-array-a", "fixture-array-b", "fixture-array-c"]
  env = {"USER_DATA_DIR": str(tmp_path), "ANTHROPIC_AUTH_TOKENS": json.dumps(members)}
  seat_cfg = {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}
  original = resolve_anthropic_credentials(seat_cfg, environ=env).credentials
  assert len(original) == 3
  store_path = original[0].store_path
  assert store_path is not None
  saved_bytes = store_path.read_bytes()
  assert len(json.loads(saved_bytes)["static_credentials"]) == 3

  observed = members[:1] if observation == "subset" else []
  partial_env = {"USER_DATA_DIR": str(tmp_path), "ANTHROPIC_AUTH_TOKENS": json.dumps(observed)}
  visible = resolve_anthropic_credentials(seat_cfg, environ=partial_env).credentials
  assert [credential.token for credential in visible] == observed
  assert store_path.read_bytes() == saved_bytes

  expected_reason = "superseded" if observed else "unobservable"
  for credential in original[len(observed):]:
    with pytest.raises(AnthropicSourceError) as lookup:
      resolve_anthropic_credentials(
        {"credential_source": credential.source_metadata(), **seat_cfg}, environ=partial_env,
      )
    assert lookup.value.reason == expected_reason
    assert store_path.read_bytes() == saved_bytes
  for credential in original[:len(observed)]:
    assert resolve_anthropic_credentials(
      {"credential_source": credential.source_metadata(), **seat_cfg}, environ=partial_env,
    ).credentials[0].token == credential.token

  restored = resolve_anthropic_credentials(seat_cfg, environ=env).credentials
  assert [credential.generation_ref for credential in restored] == [
    credential.generation_ref for credential in original
  ]
  assert store_path.read_bytes() == saved_bytes



def test_generation_auth_config_materializes_exact_source_and_rejects_retirement(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  frozen = register_anthropic_static_credential(
    "frozen-material", credential_kind="auth_token",
    source="request:test:frozen", user_scope=7,
  )
  assert frozen is not None
  register_anthropic_static_credential(
    "other-material", credential_kind="auth_token",
    source="request:test:other", user_scope=7,
  )
  config = anthropic_oauth.anthropic_generation_auth_config(
    frozen.generation_ref, user_scope=7,
    base_config={"max_tokens": 123, "api_key": "wrong", "auth_token": "wrong"},
  )
  assert config["max_tokens"] == 123
  assert config["credential_source"] == frozen.source_metadata()
  assert config["auth_user_scope"] == "7"
  assert config["api_key"] == ""
  assert config["auth_token"] == "frozen-material"
  register_anthropic_static_credential(
    "replacement", credential_kind="auth_token",
    source="request:test:frozen", user_scope=7,
  )
  with pytest.raises(AnthropicSourceError):
    anthropic_oauth.anthropic_generation_auth_config(
      frozen.generation_ref, user_scope=7, base_config=config,
    )


def test_request_enrollment_without_material_preserves_existing_generation(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  existing = register_anthropic_static_credential(
    "existing-material", credential_kind="auth_token",
    source="request:anthropic:auth_token", user_scope=7,
  )
  assert existing is not None
  path = resolve_anthropic_auth_store_path(user_scope=7)
  before = path.read_bytes()
  assert anthropic_oauth.enroll_request_anthropic_token(
    "  ", user_scope=7,
  ) is None
  assert path.read_bytes() == before
  config = anthropic_oauth.anthropic_generation_auth_config(
    existing.generation_ref, user_scope=7, base_config={},
  )
  assert config["credential_source"] == existing.source_metadata()


def test_enroll_request_token_owned_by_the_org_is_refused_for_a_non_owner(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: only user 1 owns this org grant.
  monkeypatch.setenv("GATEWAY_USER_KEYS", json.dumps([
    {"slug": "owner", "risk_user_id": 1, "role": "owner"},
  ]))
  org_path = resolve_anthropic_auth_store_path()
  record = _record("org-enrollment@example.com")
  upsert_anthropic_oauth_record(org_path, record)
  org = resolve_anthropic_credentials(user_scope=1).by_token(record.access_token)
  assert org is not None

  with pytest.raises(AnthropicSourceError) as refused:
    anthropic_oauth.enroll_request_anthropic_token(
      record.access_token, user_scope=2,
    )
  assert refused.value.reason == "unobservable"
  assert not resolve_anthropic_auth_store_path(user_scope=2).exists()

  enrolled = anthropic_oauth.enroll_request_anthropic_token(
    record.access_token, user_scope=1,
  )
  assert enrolled is not None and enrolled.record is not None
  assert enrolled.generation_ref == org.generation_ref
  assert enrolled.record.refresh_token == record.refresh_token
  assert enrolled.store_path == org_path
  assert not resolve_anthropic_auth_store_path(user_scope=1).exists()


# SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: unscoped requests cannot reuse an org grant.
@pytest.mark.parametrize("account_scope", [7])
def test_request_enrollment_retains_oauth_account_refresh_authority(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, account_scope: int,
) -> None:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  path = resolve_anthropic_auth_store_path(user_scope=account_scope)
  record = _record("request-account", expires_at=900.0)
  upsert_anthropic_oauth_record(path, record)
  owned = resolve_anthropic_credentials(user_scope=7).by_token(record.access_token)
  assert owned is not None and owned.record is not None
  entered = anthropic_oauth.enroll_request_anthropic_token(
    record.access_token, user_scope=7,
  )
  assert entered is not None and entered.record is not None
  assert entered.generation_ref == owned.generation_ref
  assert entered.record.refresh_token == record.refresh_token
  posts = []

  def post(url, body):
    posts.append(body)
    return {"access_token": "fresh-bearer", "expires_in": 3600}

  monkeypatch.setattr(anthropic_oauth, "_post_token_endpoint", post)
  config = anthropic_oauth.anthropic_generation_auth_config(
    entered.generation_ref, user_scope=7, base_config={},
  )
  assert anthropic_oauth.ensure_fresh_anthropic_credential(
    entered.token, config=config, now=1000.0,
  ) == "fresh-bearer"
  assert len(posts) == 1
  assert posts[0]["refresh_token"] == record.refresh_token


@pytest.mark.parametrize("user_scope", [None, "7"])
def test_bare_bound_tokens_of_different_requests_never_retire_each_other(
  tmp_path: Path, user_scope: str | None,
) -> None:
  env = {"USER_DATA_DIR": str(tmp_path)}
  generations: list[str] = []
  for token in ("fixture-user-a-token", "fixture-user-b-token", "fixture-user-a-token"):
    cfg: dict[str, object] = {"auth_mode": "oauth", "auth_token": token}
    if user_scope is not None:
      cfg[ANTHROPIC_USER_SCOPE_FIELD] = user_scope
    bound = resolve_anthropic_credentials(cfg, environ=env).credentials[0]
    assert bound.token == token
    generations.append(bound.generation_ref)
    assert anthropic_oauth.ensure_fresh_anthropic_credential(token, config=cfg, environ=env) == token
  first_a, b, second_a = generations
  assert first_a == second_a and first_a != b
  if user_scope is None:
    # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: unscoped bearers stay transient.
    org_store = resolve_anthropic_auth_store_path(environ=env)
    if org_store.exists():
      saved = json.loads(org_store.read_text())
      assert saved["static_credentials"] == []
      assert saved["retirements"] == {}
      assert saved["retired_auth_token_grants"] == {}
    return
  path = resolve_anthropic_auth_store_path(environ=env, user_scope=user_scope)
  saved = json.loads(path.read_text())
  assert saved["retirements"] == {}
  assert saved["retired_auth_token_grants"] == {}
  assert len(saved["static_credentials"]) == 2
  for ref in (first_a, b):
    resolved = resolve_anthropic_credentials(
      {"credential_source": {"generation_ref": ref}}, environ=env, user_scope=user_scope,
    ).credentials[0]
    assert resolved.generation_ref == ref


@pytest.mark.parametrize("user_scope", [None, 7])
def test_request_enrollment_of_different_material_keeps_every_generation(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
  user_scope: int | None,
) -> None:
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
  first, second, again = (
    anthropic_oauth.enroll_request_anthropic_token(
      material, user_scope=user_scope,
    )
    for material in ("first-session-material", "second-session-material", "first-session-material")
  )
  if user_scope is None:
    # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: no unscoped request is enrolled.
    assert first is not None and second is not None and again is not None
    assert first.token == again.token == "first-session-material"
    assert second.token == "second-session-material"
    assert again.generation_ref == first.generation_ref != second.generation_ref
    assert not resolve_anthropic_auth_store_path().exists()
    return
  assert first is not None and second is not None and again is not None
  assert again.generation_ref == first.generation_ref != second.generation_ref
  for enrolled in (first, second):
    config = anthropic_oauth.anthropic_generation_auth_config(
      enrolled.generation_ref, user_scope=user_scope, base_config={},
    )
    assert config["credential_source"] == enrolled.source_metadata()


@pytest.mark.parametrize("source", ["request:anthropic:api_key", "user:7"])
def test_user_api_key_registration_is_not_a_file_store_route(tmp_path: Path, source: str) -> None:
  with pytest.raises(AnthropicOAuthError, match="enrolled in Risk"):
    register_anthropic_static_credential(
      "legacy-user-key", source=source, user_scope=7,
      environ={"USER_DATA_DIR": str(tmp_path)},
    )
  assert not (tmp_path / "users").exists()


def test_legacy_private_store_api_key_resolves_with_user_and_owner_seats(tmp_path: Path) -> None:
  env = {
    "USER_DATA_DIR": str(tmp_path),
    "GATEWAY_USER_KEYS": '[{"slug":"owner","risk_user_id":7,"role":"owner"}]',
  }
  user_path = resolve_anthropic_auth_store_path(environ=env, user_scope=7)
  org_path = resolve_anthropic_auth_store_path(environ=env)
  user_seat = _record("user-seat")
  owner_seat = _record("owner-seat")
  legacy_key = AnthropicOAuthRecord(
    identity="legacy-key", access_token="legacy-api-key", credential_kind="api_key",
    source="request:anthropic:api_key",
  )
  upsert_anthropic_oauth_record(user_path, user_seat)
  upsert_anthropic_oauth_record(user_path, legacy_key)
  upsert_anthropic_oauth_record(org_path, owner_seat)
  sources = resolve_anthropic_credentials(environ=env, user_scope=7)
  assert sources.tokens == (user_seat.access_token, "legacy-api-key", owner_seat.access_token)
  assert [credential.tier for credential in sources.credentials] == ["private", "private", "org"]
  saved = json.loads(user_path.read_text())
  assert saved["static_credentials"][0]["access_token"] == "legacy-api-key"
  exact = resolve_anthropic_credentials(
    {"credential_source": {"generation_ref": "anthropic-generation-" + saved["static_credentials"][0]["generation_id"]}},
    environ=env, user_scope=7,
  )
  assert exact.credentials[0].token == "legacy-api-key"
  assert exact.credentials[0].private is True
  assert exact.credentials[0].generation_ref.endswith(saved["static_credentials"][0]["generation_id"])


def test_exact_lookup_and_read_paths_never_write_a_read_only_store(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Regression a: a read path opens the store read-only, never a raw OSError.

  A store directory and lock file this process cannot open for write is exactly
  a read-only deployment. The exact lookup reads through it; the pool writer
  raises the owner's typed store error. The store bytes never change.
  """
  path = tmp_path / "anthropic" / "oauth.json"
  [record] = upsert_anthropic_oauth_record(path, _record("readonly@example.com"))
  saved = path.read_bytes()
  lock_path = path.with_name(f".{path.name}.lock")
  # Deny every write to the store's directory and lock file while leaving the
  # store itself readable: `os.open(..., O_WRONLY)` and `mkdir` both fail.
  real_open = os.open

  def guarded_open(target, flags, *args, **kwargs):
    target_path = Path(target)
    if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) and (
      target_path == lock_path or target_path == path
      or target_path.parent == path.parent
    ):
      raise PermissionError(13, "Permission denied", str(target))
    return real_open(target, flags, *args, **kwargs)

  real_mkdir = Path.mkdir

  def guarded_mkdir(self, *args, **kwargs):
    if self == path.parent:
      raise PermissionError(13, "Permission denied", str(self))
    return real_mkdir(self, *args, **kwargs)

  monkeypatch.setattr(os, "open", guarded_open)
  monkeypatch.setattr(Path, "mkdir", guarded_mkdir)

  # The exact lookup only reads: it succeeds and leaves the store unchanged.
  resolved = resolve_anthropic_credentials(
    {"credential_source": record.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)},
  )
  assert resolved.credentials[0].generation_ref == record.generation_ref
  assert path.read_bytes() == saved
  # A pool resolve reconciles env and therefore writes: an unwritable store is
  # the owner's typed error, never a raw PermissionError.
  from hank_model_transport.providers.anthropic_oauth import AnthropicStoreError

  with pytest.raises(AnthropicStoreError) as unreadable:
    resolve_anthropic_credentials(
      environ={"ANTHROPIC_AUTH_STORE_PATH": str(path), "ANTHROPIC_AUTH_TOKEN": "fixture"},
    )
  assert unreadable.value.code == "store_unreadable"


def test_exact_lookup_does_not_sync_environment_or_mutate_the_store(
  tmp_path: Path,
) -> None:
  """Regression b: an exact generation resolve reports the bound generation, no sync."""
  path = tmp_path / "anthropic" / "oauth.json"
  [record] = upsert_anthropic_oauth_record(path, _record("bound@example.com"))
  saved = path.read_bytes()
  cfg = {"auth_token": record.access_token, "credential_source": record.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}
  env = {"ANTHROPIC_AUTH_STORE_PATH": str(path), "ANTHROPIC_AUTH_TOKEN": "fixture-env-token"}
  resolved = resolve_anthropic_credentials(cfg, environ=env)
  assert len(resolved.credentials) == 1
  assert resolved.credentials[0].token == record.access_token
  assert resolved.credentials[0].generation_ref == record.generation_ref
  # No env sync happened: the store bytes are exactly as enrolled.
  assert path.read_bytes() == saved


def test_exact_transient_lookup_never_retires_unrelated_generations(
  tmp_path: Path,
) -> None:
  path = tmp_path / "anthropic" / "oauth.json"
  env = {
    "ANTHROPIC_AUTH_STORE_PATH": str(path),
    "ANTHROPIC_AUTH_TOKEN": "fixture-org-env-token",
  }
  [env_credential] = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=env,
  ).credentials
  [transient] = resolve_anthropic_credentials(
    {"auth_token": "fixture-transient-caller-token"}, environ=env,
  ).credentials
  saved = path.read_bytes()
  env["ANTHROPIC_AUTH_TOKEN"] = ""

  resolved = resolve_anthropic_credentials(
    {"auth_token": transient.token, "credential_source": transient.source_metadata()},
    environ=env,
  )

  assert len(resolved.credentials) == 1
  assert resolved.credentials[0].token == transient.token
  assert resolved.credentials[0].generation_ref == transient.generation_ref
  # The exact transient read neither syncs the empty env name nor retires its seat.
  assert path.read_bytes() == saved
  store = json.loads(path.read_text())
  assert any(
    record["generation_id"] == env_credential.generation_id
    for record in store["static_credentials"]
  )
  assert env_credential.generation_id not in store["retirements"]


def test_two_processes_with_different_env_tokens_do_not_retire_each_other(
  tmp_path: Path,
) -> None:
  """Regression c: differing env tokens sharing one org store stay resolvable."""
  path = tmp_path / "anthropic" / "oauth.json"
  base = {"ANTHROPIC_AUTH_STORE_PATH": str(path)}
  first = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={**base, "ANTHROPIC_AUTH_TOKEN": "fixture-token-a"},
  ).by_token("fixture-token-a")
  assert first is not None
  second = resolve_anthropic_credentials(
    {ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
    environ={**base, "ANTHROPIC_AUTH_TOKEN": "fixture-token-b"},
  ).by_token("fixture-token-b")
  assert second is not None
  # Both generations remain resolvable by their own exact source.
  for credential, env_token in ((first, "fixture-token-a"), (second, "fixture-token-b")):
    again = resolve_anthropic_credentials(
      {"credential_source": credential.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True},
      environ={**base, "ANTHROPIC_AUTH_TOKEN": env_token},
    )
    assert again.credentials[0].generation_ref == credential.generation_ref


def _scoped_pools(
  tmp_path: Path, *, private: tuple[str, ...] = (), org: tuple[str, ...] = (), user: int = 1,
) -> tuple[dict[str, str], Path, Path]:
  environ = {
    "USER_DATA_DIR": str(tmp_path),
    # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: this pool's user owns its org seats.
    "GATEWAY_USER_KEYS": json.dumps([{"slug": f"user-{user}", "risk_user_id": user, "role": "owner"}]),
  }
  user_store = resolve_anthropic_auth_store_path(environ=environ, user_scope=user)
  org_store = resolve_anthropic_auth_store_path(environ=environ)
  for identity in private:
    upsert_anthropic_oauth_record(user_store, _record(identity))
  for identity in org:
    upsert_anthropic_oauth_record(org_store, _record(identity))
  return environ, user_store, org_store


def _isolate_anthropic_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  for name in (
    "ANTHROPIC_AUTH_STORE_PATH", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_AUTH_TOKENS",
    "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY",
  ):
    monkeypatch.delenv(name, raising=False)
  monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))


def _forbid_exchange(monkeypatch: pytest.MonkeyPatch) -> list[str]:
  exchanged: list[str] = []

  def post(url, body):
    exchanged.append(body["refresh_token"])
    raise AnthropicOAuthError("token request failed (400): invalid_grant")

  monkeypatch.setattr(anthropic_oauth, "_post_token_endpoint", post)
  return exchanged


def test_credential_tier_and_locator_follow_the_owning_store(tmp_path: Path) -> None:
  environ, user_store, org_store = _scoped_pools(
    tmp_path, private=("mine@example.com",), org=("shared@example.com",),
  )
  environ = {**environ, "ANTHROPIC_AUTH_TOKEN": "sk-ant-oat01-env-seat"}
  mine, env_seat, shared = resolve_anthropic_credentials(environ=environ, user_scope=1).credentials

  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: user 1 owns both org sources.
  assert [credential.tier for credential in (mine, env_seat, shared)] == ["private", "org", "org"]
  assert mine.locator == quota.locator_for_record(user_store, "mine@example.com")
  assert shared.locator == quota.locator_for_record(org_store, "shared@example.com")
  # An environment member has no enrolled identity: it is named by a fingerprint
  # of its token, in the org store's sidecar.
  assert env_seat.locator == quota.locator_for_env_token("sk-ant-oat01-env-seat")
  assert env_seat.sidecar_store_path == org_store
  assert mine.sidecar_store_path == user_store
  assert "sk-ant-oat01-env-seat" not in env_seat.locator.id
  sources = resolve_anthropic_credentials(environ=environ, user_scope=1)
  assert sources.affinity_store_path == user_store
  assert resolve_anthropic_credentials(environ=environ).affinity_store_path == org_store


def test_same_identity_under_two_users_and_the_org_are_separate_locators(tmp_path: Path) -> None:
  environ = {
    "USER_DATA_DIR": str(tmp_path),
    # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: both scopes own this account.
    "GATEWAY_USER_KEYS": json.dumps([
      {"slug": "user-one", "risk_user_id": 1, "role": "owner"},
      {"slug": "user-two", "risk_user_id": 2, "role": "owner"},
    ]),
  }
  stores = {
    "user-one": resolve_anthropic_auth_store_path(environ=environ, user_scope=1),
    "user-two": resolve_anthropic_auth_store_path(environ=environ, user_scope=2),
    "org": resolve_anthropic_auth_store_path(environ=environ),
  }
  for label, path in stores.items():
    upsert_anthropic_oauth_record(path, replace(
      _record("same@example.com"),
      access_token=f"sk-ant-oat01-{label}", refresh_token=f"sk-ant-ort01-{label}",
    ))

  one = resolve_anthropic_credentials(environ=environ, user_scope=1)
  two = resolve_anthropic_credentials(environ=environ, user_scope=2)
  # The bare identity both records share is what the old dedup collapsed on:
  # the private record and the org record are both still members.
  assert [credential.key for credential in one.credentials] == ["same@example.com"] * 2
  assert [credential.tier for credential in one.credentials] == ["private", "org"]
  assert one.tokens == ("sk-ant-oat01-user-one", "sk-ant-oat01-org")
  assert two.tokens == ("sk-ant-oat01-user-two", "sk-ant-oat01-org")
  ids = {credential.locator.id for credential in (*one.credentials, *two.credentials)}
  assert len(ids) == 3
  # The org record is one account for every user it serves.
  assert one.credentials[1].locator == two.credentials[1].locator


def test_private_account_leads_the_org_fallback_and_recovery_restores_precedence(
  tmp_path: Path,
) -> None:
  environ, user_store, org_store = _scoped_pools(
    tmp_path, private=("mine@example.com",), org=("shared@example.com",),
  )
  sources = resolve_anthropic_credentials(environ=environ, user_scope=1)
  mine = sources.credentials[0]
  now = time.time()

  first = select_anthropic_credential_source(sources, now=now)
  assert first is not None
  assert (first.account_identity, first.tier) == ("mine@example.com", "private")

  quota.record_cooldown(user_store, mine.locator, quota.Cooldown("shared", now + 3600, "quota"))
  fallback = select_anthropic_credential_source(sources, now=now)
  assert fallback is not None
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: the private owner's seat is the fallback.
  assert (fallback.account_identity, fallback.tier) == ("shared@example.com", "org")
  # The cooldown belongs to the sidecar of the store that owns the account.
  assert not quota.load_selection_state(org_store).cooldowns
  assert anthropic_oauth.anthropic_credential_blocked_until(mine, now=now) == pytest.approx(now + 3600)

  recovered = select_anthropic_credential_source(sources, now=now + 3601)
  assert recovered is not None
  assert (recovered.account_identity, recovered.tier) == ("mine@example.com", "private")
  assert anthropic_oauth.anthropic_credential_blocked_until(mine, now=now + 3601) == 0.0


def test_selection_marks_its_source_automatic_and_an_exact_source_has_no_marker(
  tmp_path: Path,
) -> None:
  environ, _user_store, _org_store = _scoped_pools(tmp_path, org=("shared@example.com",))
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=environ)
  selected = select_anthropic_credential_source(sources)
  assert selected is not None
  assert selected.source_metadata()["automatic"] is True
  assert "automatic" not in sources.credentials[0].source_metadata()
  exact = resolve_anthropic_credentials(
    {"credential_source": sources.credentials[0].source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ=environ,
  )
  assert "automatic" not in exact.credentials[0].source_metadata()


def test_removed_automatic_bound_account_is_not_resurrected_by_its_bearer(tmp_path: Path) -> None:
  environ, user_store, _org_store = _scoped_pools(
    tmp_path, private=("mine@example.com",), org=("shared@example.com",),
  )
  selected = select_anthropic_credential_source(
    resolve_anthropic_credentials(environ=environ, user_scope=1),
  )
  assert selected is not None and selected.account_identity == "mine@example.com"
  config = {
    "auth_token": selected.token,
    "credential_source": selected.source_metadata(),
    ANTHROPIC_USER_SCOPE_FIELD: "1",
  }
  assert remove_anthropic_oauth_record(user_store, "mine@example.com")

  # The exact pin reports the removal; the automatic hint is re-resolved from
  # the trusted scope and the current stores, and its stale bearer never
  # re-enters membership as a request-carried token.
  with pytest.raises(AnthropicSourceError) as removed:
    resolve_anthropic_credentials(config, environ=environ)
  assert removed.value.reason == "removed"
  pooled = resolve_anthropic_credentials(
    anthropic_oauth.anthropic_pool_config(config), environ=environ,
  )
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: scope 1 still owns the remaining seat.
  assert pooled.tokens == ("sk-ant-oat01-shared@example.com-access",)
  assert json.loads(user_store.read_text())["static_credentials"] == []
  after = select_anthropic_credential_source(pooled)
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: owner-scoped fallback excludes the removed grant.
  assert after is not None and after.account_identity == "shared@example.com"

  # An exact (non-automatic) source keeps its bearer: it is the caller's own material.
  assert anthropic_oauth.anthropic_pool_config(
    {"auth_token": "x", "credential_source": {"generation_ref": "g"}},
  ) == {"auth_token": "x"}
  assert anthropic_oauth.anthropic_pool_config(
    {"auth_token": "x", "credential_source": {"generation_ref": "g", "automatic": True}},
  ) == {}


def test_cached_affinity_for_an_account_outside_the_pool_is_ignored(tmp_path: Path) -> None:
  environ, _user_store, _org_store = _scoped_pools(
    tmp_path, private=("henry@example.com",), org=("org-a@example.com", "org-b@example.com"),
  )
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: user 2 owns these org seats, not Henry.
  environ["GATEWAY_USER_KEYS"] = json.dumps([{"slug": "user-two", "risk_user_id": 2, "role": "owner"}])
  henrys = resolve_anthropic_credentials(environ=environ, user_scope=1).credentials[0]
  sources = resolve_anthropic_credentials(environ=environ, user_scope=2)
  assert henrys.locator.id not in {credential.locator.id for credential in sources.credentials}
  now = time.time()
  key = quota.affinity_key("2", "session-two")
  assert key is not None
  # User two's own sidecar names user one's private account as warm: membership
  # is resolved anew, so the cached locator is not honored.
  quota.record_success(sources.affinity_store_path, henrys.locator, key, now=now)

  selected = select_anthropic_credential_source(sources, now=now, session_id="session-two")
  assert selected is not None
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: only user 2's seats can serve this pool.
  assert selected.tier == "org"
  assert selected.account_identity in {"org-a@example.com", "org-b@example.com"}
  assert selected.locator != henrys.locator


def test_request_binding_records_success_as_warm_affinity_for_that_session(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  _isolate_anthropic_env(monkeypatch, tmp_path)
  environ, _user_store, _org_store = _scoped_pools(
    tmp_path, org=("org-a@example.com", "org-b@example.com"), user=2,
  )
  monkeypatch.setenv("GATEWAY_USER_KEYS", environ["GATEWAY_USER_KEYS"])
  sources = resolve_anthropic_credentials(environ=environ, user_scope=2)
  org_b = sources.credentials[1]
  key = quota.affinity_key("2", "session-two")
  now = time.time()
  config = {
    "auth_token": org_b.token,
    ANTHROPIC_USER_SCOPE_FIELD: "2",
    anthropic_oauth.CREDENTIAL_AFFINITY_KEY_FIELD: key,
  }

  binding = anthropic_oauth.anthropic_request_binding(config, org_b.token)
  assert binding is not None
  assert binding.locator == org_b.locator
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: this binding belongs to seat owner 2.
  assert (binding.tier, binding.generation_id) == ("org", org_b.generation_id)
  assert binding.affinity_store_path == sources.user_store_path
  assert binding.sidecar_store_path == org_b.sidecar_store_path
  assert binding.affinity_key == key

  anthropic_oauth.record_anthropic_success(binding, now=now)
  warm = select_anthropic_credential_source(sources, now=now + 60, session_id="session-two")
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: the owner's seat is warm for their session.
  assert warm is not None and warm.account_identity == "org-b@example.com"
  # A stateless request has no affinity: resolver order stands.
  stateless = select_anthropic_credential_source(sources, now=now + 60)
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: stateless selection still serves only the owner.
  assert stateless is not None and stateless.account_identity == "org-a@example.com"


def test_request_binding_follows_the_generation_and_never_raises(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  _isolate_anthropic_env(monkeypatch, tmp_path)
  path = resolve_anthropic_auth_store_path()
  [original] = upsert_anthropic_oauth_record(path, _record("grant@example.com", expires_at=0.0))
  refreshed = refresh_anthropic_oauth_record(
    original, store_path=path, now=1000.0,
    post=lambda url, body: {
      "access_token": "fixture-bound-refreshed", "refresh_token": "fixture-bound-grant",
      "expires_in": 28800,
    },
  )
  config = {"credential_source": original.source_metadata(), ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}

  # The bearer actually sent is the refreshed one; the generation names the account.
  binding = anthropic_oauth.anthropic_request_binding(config, refreshed.access_token)
  assert binding is not None
  assert binding.locator == quota.locator_for_record(path, "grant@example.com")
  assert binding.generation_id == original.generation_id
  assert binding.affinity_key is None

  unknown = anthropic_oauth.anthropic_request_binding({}, "sk-ant-oat01-not-in-any-store")
  assert unknown is not None
  assert unknown.locator == quota.locator_for_env_token("sk-ant-oat01-not-in-any-store")
  assert (unknown.tier, unknown.generation_id) == ("org", None)
  assert anthropic_oauth.anthropic_request_binding(config, "") is None

  path.write_text("{not json", encoding="utf-8")
  assert anthropic_oauth.anthropic_request_binding(config, refreshed.access_token) is None


def test_refresh_failure_on_the_ranked_first_candidate_falls_through_tiers(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  environ = {
    "USER_DATA_DIR": str(tmp_path),
    # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: user 1 owns the fallback seat.
    "GATEWAY_USER_KEYS": json.dumps([{"slug": "henry", "risk_user_id": 1, "role": "owner"}]),
  }
  user_store = resolve_anthropic_auth_store_path(environ=environ, user_scope=1)
  org_store = resolve_anthropic_auth_store_path(environ=environ)
  upsert_anthropic_oauth_record(user_store, _record("stale-a@example.com", expires_at=0.0))
  upsert_anthropic_oauth_record(user_store, _record("stale-b@example.com", expires_at=0.0))
  upsert_anthropic_oauth_record(org_store, _record("shared@example.com"))
  exchanged = _forbid_exchange(monkeypatch)
  sources = resolve_anthropic_credentials(environ=environ, user_scope=1)

  selected = select_anthropic_credential_source(sources)
  assert selected is not None
  # SEAT-SERVES-RUN-IFF-OWNER-EQUALS-RUN-OWNER: failed private grants fall through to their owner's seat.
  assert (selected.account_identity, selected.tier) == ("shared@example.com", "org")
  assert selected.prepared
  assert len(exchanged) == 2


def test_all_blocked_pool_binds_the_earliest_reset_account_without_refreshing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  path = tmp_path / "oauth.json"
  upsert_anthropic_oauth_record(path, _record("late@example.com", expires_at=0.0))
  upsert_anthropic_oauth_record(path, _record("early@example.com", expires_at=0.0))
  exchanged = _forbid_exchange(monkeypatch)
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)})
  late, early = sources.credentials
  now = time.time()
  quota.record_cooldown(path, late.locator, quota.Cooldown("shared", now + 500, "quota"))
  quota.record_cooldown(path, early.locator, quota.Cooldown("shared", now + 100, "quota"))

  selected = select_anthropic_credential_source(sources, now=now)
  assert selected is not None
  # Never withheld: the earliest-reset account binds as it is, with no refresh.
  assert selected.account_identity == "early@example.com"
  assert selected.token == early.token
  assert not selected.prepared
  assert exchanged == []

  solo_store = tmp_path / "solo.json"
  upsert_anthropic_oauth_record(solo_store, _record("only@example.com", expires_at=0.0))
  solo = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ={"ANTHROPIC_AUTH_STORE_PATH": str(solo_store)})
  only = solo.credentials[0]
  quota.record_cooldown(solo_store, only.locator, quota.Cooldown("shared", now + 500, "quota"))
  withheld = select_anthropic_credential_source(solo, now=now)
  # A pool of one is never withheld, even cooling down and past its expiry.
  assert withheld is not None and withheld.token == only.token
  assert not withheld.prepared
  assert exchanged == []


def test_rotation_records_a_scoped_cooldown_and_never_circles_back(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  for identity in ("a@example.com", "b@example.com", "c@example.com"):
    upsert_anthropic_oauth_record(path, _record(identity))
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)})
  first = sources.credentials[0]
  now = time.time()
  opus, sonnet = "claude-opus-4-5", "claude-sonnet-4-5"

  second = anthropic_oauth.rotate_anthropic_credential_source(
    sources, current=first.token, until=now + 3600, now=now, model=opus, scope="opus", reason="quota",
  )
  assert second is not None and second.account_identity == "b@example.com"
  assert second.source_metadata()["automatic"] is True
  [row] = quota.load_selection_state(path).cooldowns[first.locator.id]
  assert (row.scope, row.reason) == ("opus", "quota")
  # The cooldown is scoped: Opus is blocked for that account, Sonnet is not.
  blocked_until = anthropic_oauth.anthropic_credential_blocked_until
  assert blocked_until(first, now=now, model=opus) == pytest.approx(now + 3600)
  assert blocked_until(first, now=now, model=sonnet) == 0.0
  assert blocked_until(first, now=now) == 0.0

  third = anthropic_oauth.rotate_anthropic_credential_source(
    sources, current=second.token, until=now + 3600, now=now, model=opus, scope="opus",
  )
  assert third is not None and third.account_identity == "c@example.com"
  # Every sibling is cooling down: rotation yields nothing instead of circling.
  assert anthropic_oauth.rotate_anthropic_credential_source(
    sources, current=third.token, until=now + 3600, now=now, model=opus, scope="opus",
  ) is None
  # An unrelated model family is still served by the first account.
  served = select_anthropic_credential_source(sources, now=now, model=sonnet)
  assert served is not None and served.account_identity == "a@example.com"


def test_corrupt_sidecar_still_binds_and_rotates(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  upsert_anthropic_oauth_record(path, _record("a@example.com"))
  upsert_anthropic_oauth_record(path, _record("b@example.com"))
  quota.selection_sidecar_path(path).write_text("{not json", encoding="utf-8")
  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)})

  selected = select_anthropic_credential_source(sources)
  assert selected is not None and selected.account_identity == "a@example.com"
  assert anthropic_oauth.anthropic_credential_blocked_until(selected) == 0.0
  rotated = anthropic_oauth.rotate_anthropic_credential_source(
    sources, current=selected.token, until=time.time() + 600,
  )
  assert rotated is not None and rotated.account_identity == "b@example.com"


def test_distinct_custom_stores_in_one_directory_have_independent_state(tmp_path: Path) -> None:
  first_store, second_store = tmp_path / "first.json", tmp_path / "second.json"
  for path in (first_store, second_store):
    upsert_anthropic_oauth_record(path, _record("same@example.com"))
  first, second = (
    resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)}).credentials[0]
    for path in (first_store, second_store)
  )
  assert first.locator != second.locator
  now = time.time()
  quota.record_cooldown(first_store, first.locator, quota.Cooldown("shared", now + 600, "quota"))

  assert anthropic_oauth.anthropic_credential_blocked_until(first, now=now) == pytest.approx(now + 600)
  assert anthropic_oauth.anthropic_credential_blocked_until(second, now=now) == 0.0
  assert quota.selection_sidecar_path(first_store).exists()
  assert not quota.selection_sidecar_path(second_store).exists()


_REFRESH_WORKER = textwrap.dedent('''
  import sys, time
  from pathlib import Path
  from hank_model_transport.providers import anthropic_oauth as oauth

  store, ready, exchanges, name = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
  [record] = oauth.load_anthropic_oauth_store(store)
  (ready / name).write_text("ready")
  deadline = time.monotonic() + 30
  while len(list(ready.iterdir())) < 2:
    if time.monotonic() > deadline:
      raise SystemExit("peer never became ready")
    time.sleep(0.02)

  def post(url, body):
    with exchanges.open("a") as handle:
      handle.write(body["refresh_token"] + "\\n")
    time.sleep(0.5)
    return {"access_token": "fixture-once-access", "refresh_token": "fixture-once-refresh", "expires_in": 28800}

  refreshed = oauth.refresh_anthropic_oauth_record(record, store_path=store, now=1000.0, post=post)
  print(refreshed.access_token, refreshed.refresh_token)
''')


def test_two_processes_refreshing_one_rotating_grant_exchange_once(tmp_path: Path) -> None:
  path = tmp_path / "oauth.json"
  [original] = upsert_anthropic_oauth_record(path, _record("same@example.com", expires_at=0.0))
  ready = tmp_path / "ready"
  ready.mkdir()
  exchanges = tmp_path / "exchanges.txt"
  env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
  workers = [
    subprocess.Popen(
      [sys.executable, "-c", _REFRESH_WORKER, str(path), str(ready), str(exchanges), name],
      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    for name in ("first", "second")
  ]
  outputs = [worker.communicate(timeout=60) for worker in workers]
  for worker, (_stdout, stderr) in zip(workers, outputs):
    assert worker.returncode == 0, stderr

  # Both processes started from the same stale record and met at the lock: the
  # rotating refresh token was spent once, and the waiter returned the winner.
  assert exchanges.read_text().splitlines() == [original.refresh_token]
  assert {stdout.strip() for stdout, _stderr in outputs} == {
    "fixture-once-access fixture-once-refresh"
  }
  [stored] = load_anthropic_oauth_store(path)
  assert stored.refresh_token == "fixture-once-refresh"


@pytest.mark.parametrize("published_first", [True, False], ids=["old-first", "new-first"])
def test_published_store_lock_refresh_and_new_refresher_exchange_once(
  tmp_path: Path, published_first: bool,
) -> None:
  path = tmp_path / "oauth.json"
  [original] = upsert_anthropic_oauth_record(path, _record("same@example.com", expires_at=0.0))
  entered = Event()
  release = Event()
  published_started = Event()
  published_finished = Event()
  new_started = Event()
  new_finished = Event()
  posted: list[str] = []

  def old_protocol_refresh() -> AnthropicOAuthRecord:
    # Use the published lock filename/protocol, independently of the current helper.
    try:
      with (path.parent / f".{path.name}.lock").open("a+b") as lock:
        published_started.set()
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
          store = anthropic_oauth._load_store_unlocked(path)
          current = store.accounts[0]
          posted.append(current.refresh_token)
          entered.set()
          assert release.wait(5)
          refreshed = replace(
            current, access_token="fixture-peer-access",
            refresh_token="fixture-peer-refresh", expires_at=9_999_999_999.0,
          )
          store.accounts[0] = refreshed
          anthropic_oauth._write_store_unlocked(path, store)
          return refreshed
        finally:
          fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    finally:
      published_finished.set()

  def new_post(url, body):
    posted.append(body["refresh_token"])
    entered.set()
    assert release.wait(5)
    return {
      "access_token": "fixture-new-access",
      "refresh_token": "fixture-new-refresh",
      "expires_in": 28800,
    }

  def new_protocol_refresh() -> AnthropicOAuthRecord:
    new_started.set()
    try:
      return refresh_anthropic_oauth_record(
        original, store_path=path, now=1000.0, post=new_post,
      )
    finally:
      new_finished.set()

  first_refresh, second_refresh = (
    (old_protocol_refresh, new_protocol_refresh) if published_first
    else (new_protocol_refresh, old_protocol_refresh)
  )
  second_started = new_started if published_first else published_started
  second_finished = new_finished if published_first else published_finished
  with ThreadPoolExecutor(max_workers=2) as executor:
    first = executor.submit(first_refresh)
    try:
      assert entered.wait(5)
      second = executor.submit(second_refresh)
      assert second_started.wait(5)
      assert not second_finished.wait(0.2)
    finally:
      release.set()
    first_result, second_result = first.result(5), second.result(5)

  old_result, new_result = (
    (first_result, second_result) if published_first else (second_result, first_result)
  )
  assert posted.count(original.refresh_token) == 1
  if published_first:
    assert posted == [original.refresh_token]
    assert new_result == old_result
  else:
    # The published peer must reread the new gateway's committed generation,
    # not spend the original rotating grant while its exchange is in flight.
    assert posted == [original.refresh_token, "fixture-new-refresh"]
    assert posted[1] == new_result.refresh_token
    assert new_result.access_token == "fixture-new-access"
    assert old_result != new_result
  assert old_result.access_token == "fixture-peer-access"
  assert old_result.refresh_token == "fixture-peer-refresh"
  assert load_anthropic_oauth_store(path) == (old_result,)


def test_cancelled_refresh_worker_keeps_the_store_lock_until_its_exchange_ends(
  tmp_path: Path,
) -> None:
  path = tmp_path / "oauth.json"
  [original] = upsert_anthropic_oauth_record(path, _record("same@example.com", expires_at=0.0))
  entered = Event()
  release = Event()

  def post(url, body):
    entered.set()
    assert release.wait(10)
    return {"access_token": "fixture-rotated-access", "refresh_token": "fixture-rotated-refresh", "expires_in": 28800}

  def second_exchange(url, body):
    raise AssertionError("the cancelled caller's exchange is still rotating this grant")

  async def scenario() -> AnthropicOAuthRecord:
    worker = asyncio.ensure_future(asyncio.to_thread(
      refresh_anthropic_oauth_record, original, store_path=path, now=1000.0, post=post,
    ))
    assert await asyncio.to_thread(entered.wait, 5)
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
      await worker
    # The awaiting caller is gone but its thread is still inside the exchange:
    # the lock is not free for another caller.
    with pytest.raises(anthropic_oauth.AnthropicRefreshBusy):
      refresh_anthropic_oauth_record(
        original, store_path=path, now=1000.0, post=second_exchange, lock_wait_seconds=0.2,
      )
    release.set()
    # The lock frees only once that exchange finished; the waiter rereads its winner.
    return await asyncio.to_thread(
      refresh_anthropic_oauth_record, original, store_path=path, now=1000.0,
      post=second_exchange, lock_wait_seconds=5,
    )

  winner = asyncio.run(scenario())
  assert winner.access_token == "fixture-rotated-access"
  assert load_anthropic_oauth_store(path) == (winner,)


def test_selection_moves_to_a_sibling_when_the_refresh_lock_stays_busy(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  path = tmp_path / "oauth.json"
  [stale] = upsert_anthropic_oauth_record(path, _record("stale@example.com", expires_at=0.0))
  upsert_anthropic_oauth_record(path, _record("healthy@example.com"))
  monkeypatch.setattr(anthropic_oauth, "REFRESH_LOCK_WAIT_SECONDS", 0.2)
  entered = Event()
  release = Event()

  def holder_post(url, body):
    entered.set()
    assert release.wait(10)
    return {"access_token": "fixture-holder-access", "refresh_token": "fixture-holder-refresh", "expires_in": 28800}

  sources = resolve_anthropic_credentials({ANTHROPIC_OPERATOR_SEATS_ADMITTED_FIELD: True}, environ={"ANTHROPIC_AUTH_STORE_PATH": str(path)})
  with ThreadPoolExecutor(max_workers=1) as executor:
    holder = executor.submit(
      refresh_anthropic_oauth_record, stale, store_path=path, now=1000.0, post=holder_post,
    )
    try:
      assert entered.wait(5)
      started = time.monotonic()
      selected = select_anthropic_credential_source(sources, now=1000.0)
      waited = time.monotonic() - started
    finally:
      release.set()
    holder.result(10)

  assert selected is not None and selected.account_identity == "healthy@example.com"
  # The wait is the shared preparation budget, spent once.
  assert waited < 5
  # A peer mid-exchange says nothing about the account: no cooldown is recorded.
  assert not quota.load_selection_state(path).cooldowns


def _seed_source(path: Path, **top_level: object) -> None:
  rotating = _record("rotating@example.com")
  setup = replace(_record("setup@example.com"), refresh_token="", credential_kind="auth_token")
  api_key = replace(
    _record("api-key-seed"), access_token="sk-ant-api03-seed", refresh_token="",
    credential_kind="api_key", scope="",
  )
  for record in (rotating, setup, api_key):
    upsert_anthropic_oauth_record(path, record)
  if top_level:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(top_level)
    path.write_text(json.dumps(payload), encoding="utf-8")


_SEED_OWNER = {
  "user_scope": "1",
  "environ": {
    "GATEWAY_USER_KEYS": json.dumps([{"slug": "henry", "risk_user_id": 1, "role": "owner"}]),
  },
}


def test_seed_non_rotating_org_store_keeps_only_refresh_free_material(tmp_path: Path) -> None:
  source = tmp_path / "source" / "oauth.json"
  target = tmp_path / "target" / "anthropic" / "oauth.json"
  _seed_source(source)
  # Retire a static grant so the source carries retirement maps.
  register_anthropic_static_credential(
    "sk-ant-api03-old", credential_kind="api_key", source="env:ANTHROPIC_API_KEY",
    config={"auth_store_path": str(source)},
  )
  register_anthropic_static_credential(
    "", credential_kind="api_key", source="env:ANTHROPIC_API_KEY",
    config={"auth_store_path": str(source)},
  )
  before = source.read_bytes()
  assert json.loads(before)["retirements"]

  assert anthropic_oauth.seed_non_rotating_org_store(source, target, **_SEED_OWNER) is True

  assert source.read_bytes() == before
  assert stat.S_IMODE(target.stat().st_mode) == 0o600
  assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700
  seeded = json.loads(target.read_text(encoding="utf-8"))
  assert [entry["identity"] for entry in seeded["accounts"]] == ["setup@example.com"]
  assert [entry["access_token"] for entry in seeded["static_credentials"]] == ["sk-ant-api03-seed"]
  assert seeded["retirements"] == {} and seeded["retired_auth_token_grants"] == {}
  text = target.read_text(encoding="utf-8")
  assert "rotating@example.com" not in text and "sk-ant-ort01" not in text
  original = {r.identity: r for r in load_anthropic_oauth_store(source)}
  assert seeded["accounts"][0]["generation_id"] == original["setup@example.com"].generation_id



def test_seed_non_rotating_org_store_non_owner_keeps_only_api_keys(tmp_path: Path) -> None:
  source = tmp_path / "source" / "oauth.json"
  _seed_source(source)
  before = source.read_bytes()
  non_owner_environ = {
    "GATEWAY_USER_KEYS": json.dumps([{"slug": "henry", "risk_user_id": 1, "role": "owner"}]),
  }

  for index, kwargs in enumerate((
    {},
    {"user_scope": "17", "environ": non_owner_environ},
  )):
    target = tmp_path / f"target-{index}" / "anthropic" / "oauth.json"
    assert anthropic_oauth.seed_non_rotating_org_store(source, target, **kwargs) is True
    seeded = json.loads(target.read_text(encoding="utf-8"))
    assert seeded["accounts"] == []
    assert [entry["access_token"] for entry in seeded["static_credentials"]] == ["sk-ant-api03-seed"]
    text = target.read_text(encoding="utf-8")
    assert "setup@example.com" not in text and "rotating@example.com" not in text

  assert source.read_bytes() == before


def test_seed_non_rotating_org_store_non_owner_with_only_setup_tokens_writes_nothing(
  tmp_path: Path,
) -> None:
  source = tmp_path / "source.json"
  target = tmp_path / "target" / "oauth.json"
  upsert_anthropic_oauth_record(
    source, replace(_record("setup@example.com"), refresh_token="", credential_kind="auth_token"),
  )

  assert anthropic_oauth.seed_non_rotating_org_store(source, target, user_scope="17") is False
  assert not target.exists() and not target.parent.exists()
  assert anthropic_oauth.seed_non_rotating_org_store(source, target, **_SEED_OWNER) is True


def test_seed_non_rotating_org_store_with_only_rotating_material_writes_nothing(
  tmp_path: Path,
) -> None:
  source = tmp_path / "oauth.json"
  target = tmp_path / "target" / "oauth.json"
  upsert_anthropic_oauth_record(source, _record("rotating@example.com"))

  assert anthropic_oauth.seed_non_rotating_org_store(source, target) is False
  assert not target.exists() and not target.parent.exists()
  assert anthropic_oauth.seed_non_rotating_org_store(None, target) is False
  assert anthropic_oauth.seed_non_rotating_org_store(tmp_path / "absent.json", target) is False


def test_seed_non_rotating_org_store_leaves_an_existing_target_alone(tmp_path: Path) -> None:
  source = tmp_path / "source.json"
  target = tmp_path / "target" / "oauth.json"
  _seed_source(source)
  target.parent.mkdir()
  target.write_text("{}", encoding="utf-8")

  assert anthropic_oauth.seed_non_rotating_org_store(source, target) is False
  assert target.read_text(encoding="utf-8") == "{}"


def test_seed_non_rotating_org_store_does_not_mirror_top_level_refresh_material(
  tmp_path: Path,
) -> None:
  # A legacy store: top-level access token + rotating refresh token, no accounts list.
  source = tmp_path / "legacy.json"
  target = tmp_path / "target" / "oauth.json"
  source.write_text(
    json.dumps({"auth_token": "sk-ant-oat01-legacy", "refresh_token": "sk-ant-ort01-legacy"}),
    encoding="utf-8",
  )

  assert anthropic_oauth.seed_non_rotating_org_store(source, target) is False
  assert not target.exists()

  # The same legacy shape without a refresh token is non-rotating and is kept,
  # and the seeded store never grows top-level refresh material.
  source.write_text(json.dumps({"auth_token": "sk-ant-oat01-legacy"}), encoding="utf-8")
  assert anthropic_oauth.seed_non_rotating_org_store(source, target, **_SEED_OWNER) is True
  seeded = json.loads(target.read_text(encoding="utf-8"))
  assert "refresh_token" not in seeded and "auth_token" not in seeded
  assert [entry["access_token"] for entry in seeded["accounts"]] == ["sk-ant-oat01-legacy"]

  # A modern store carrying stray top-level refresh material seeds without it.
  modern_source = tmp_path / "modern.json"
  modern_target = tmp_path / "modern-target" / "oauth.json"
  _seed_source(modern_source, refresh_token="sk-ant-ort01-stray")
  assert anthropic_oauth.seed_non_rotating_org_store(
    modern_source, modern_target, **_SEED_OWNER,
  ) is True
  assert "sk-ant-ort01-stray" not in modern_target.read_text(encoding="utf-8")
