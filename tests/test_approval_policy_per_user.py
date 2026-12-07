"""`approval_policy` is each user's own row in the approval store, bound at every entry."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sqlite3
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from agent_gateway.approval_audit import ApprovalAuditEmitter
from agent_gateway.approval_remote import (
  ApprovalRemoteProtocolError,
  decode_remote_error,
  encode_remote_error,
)
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.direct_turn import compose_session_runtime
from agent_gateway.session import GatewaySession
from agent_gateway import run_settings
from agent_gateway.server_chat_helpers import _dispatch_chat_turn
from agent_gateway.server_tool_routes import ApprovalPolicyRequest, approval_policy_response
from agent_gateway.single_user_policy import (
  ApprovalSettings,
  ApprovalSettingsUnbound,
  current_approval_settings,
  launching_for_owner,
  needs_human_approval,
  pin_approval_settings,
  tenant_approval_settings,
)
from agent_gateway_cli.control.client import ControlClient, ControlSession
from agent_gateway_cli.control.commands import control_approval_policy
from agent_gateway_cli.control.renderers import RenderOptions


def _store(tmp_path: Path, *, audit_emitter: Any = None) -> SQLiteApprovalStore:
  root = tmp_path / "ledger"
  root.mkdir(mode=0o700)
  os.chmod(root, 0o700)
  return SQLiteApprovalStore(root / "approvals.db", audit_emitter=audit_emitter)


def _session(store: Any, tenant: str, *, channel: str | None = "excel") -> GatewaySession:
  return GatewaySession(
    session_id=f"session-{tenant}-{channel}",
    api_key_hash="hash",
    created_at=0,
    expires_at=3600,
    user_id=tenant,
    owner_user_id=tenant,
    channel=channel,
    approval_store=store,
    approval_policy=None,
  )


class _Dispatcher:
  run_context = None

  def bind_research_file_activity_owner(self, _owner: Any) -> None:
    return None


class _Runtime:
  def build_runner(self, *_args: Any) -> Any:
    return SimpleNamespace(
      dispatcher=_Dispatcher(), ensure_research_file_activity=lambda: None,
      _release_write_lease=lambda: None, release_research_file_activity_lease_if_owned=lambda: None,
    )

  async def on_disconnect(self) -> None:
    return None


async def _direct_turn_asks(session: Any, prepared: list[str]) -> bool:
  """Open the real tool-door entry and ask the real rule about a non-money write."""

  def prepare(session: Any, _inputs: Any, *, build_chat_runtime: Any) -> Any:
    prepared.append(session.session_id)
    return SimpleNamespace(request=None, channel=session.channel)

  async def build_runtime(*_args: Any, **_kwargs: Any) -> _Runtime:
    return _Runtime()

  app_state = SimpleNamespace(
    gateway_build_chat_runtime=None, auth=None, autonomous_storage_root=None,
  )
  async with compose_session_runtime(
    session, app_state=app_state, request_id="req",
    prepare_turn_fn=prepare, build_runtime_fn=build_runtime,
  ):
    return needs_human_approval("state_write")


def test_unbound_read_is_an_error_at_the_owner() -> None:
  with pytest.raises(ApprovalSettingsUnbound, match="no approval policy is bound"):
    current_approval_settings()
  with pytest.raises(ApprovalSettingsUnbound):
    needs_human_approval("state_write")


def test_two_tenants_on_one_gateway_each_decide_under_their_own_row(tmp_path: Path) -> None:
  store = _store(tmp_path)

  async def run() -> tuple[bool, bool]:
    await store.set_approval_policy(
      tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
      caller_kind="human", channel="cli",
    )
    prepared: list[str] = []
    alice = await _direct_turn_asks(_session(store, "alice"), prepared)
    bob = await _direct_turn_asks(_session(store, "bob"), prepared)
    return alice, bob

  assert asyncio.run(run()) == (True, False)
  # A live order asks under either row.
  for tenant in ("alice", "bob"):
    settings = asyncio.run(tenant_approval_settings(store, tenant, entry="test"))
    with pin_approval_settings(settings):
      assert needs_human_approval("irreversible") is True


def test_one_user_set_on_one_channel_is_in_force_on_another_at_its_next_turn(tmp_path: Path) -> None:
  store = _store(tmp_path)

  async def run() -> tuple[bool, bool]:
    pane = _session(store, "alice", channel="excel")
    before = await _direct_turn_asks(pane, [])
    await store.set_approval_policy(
      tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
      caller_kind="human", channel="cli",
    )
    return before, await _direct_turn_asks(pane, [])

  assert asyncio.run(run()) == (False, True)


def test_a_launch_decides_under_its_owners_row_as_launched_after_the_user_flips(tmp_path: Path) -> None:
  store = _store(tmp_path)

  async def run() -> tuple[bool, bool, bool]:
    await store.set_approval_policy(
      tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
      caller_kind="human", channel="cli",
    )
    async with launching_for_owner(store, "alice", entry="test launch"):
      launched = current_approval_settings().record()
      # The user flips while the run is running; the run decides under its launch copy.
      await store.set_approval_policy(
        tenant_storage_id="alice", approval_policy="approve_all", decider_id="alice",
        caller_kind="human", channel="excel",
      )
      in_run = needs_human_approval("state_write")
    # A successor binds the source's stored record, not the row as it is now.
    with pin_approval_settings(ApprovalSettings.from_record(launched)):
      in_successor = needs_human_approval("state_write")
    async with launching_for_owner(store, "alice", entry="test launch"):
      next_launch = needs_human_approval("state_write")
    return in_run, in_successor, next_launch

  assert asyncio.run(run()) == (True, True, False)


def test_nothing_reads_the_operator_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  operator_file = tmp_path / "run-settings.json"
  operator_file.write_text(json.dumps({"approval_policy": "ask_all"}))
  monkeypatch.setenv(run_settings.SETTINGS_PATH_ENV, str(operator_file))
  run_settings._cache.clear()
  store = _store(tmp_path)
  assert asyncio.run(_direct_turn_asks(_session(store, "carol"), [])) is False
  setting = asyncio.run(store.get_approval_policy(tenant_storage_id="carol"))
  assert (setting.approval_policy, setting.is_default) == ("approve_all", True)


class _UnreadableStore:
  def __init__(self, error: BaseException) -> None:
    self.error = error

  async def get_approval_policy(self, *, tenant_storage_id: str) -> Any:
    raise self.error


def _keeper_without_the_operation() -> BaseException:
  _status, body = encode_remote_error(ApprovalRemoteProtocolError(
    "approval operation does not match the remote contract", code="operation_mismatch",
  ))
  return decode_remote_error(body)


@pytest.mark.parametrize("error", [
  RuntimeError("ledger cannot be read"), _keeper_without_the_operation(),
], ids=["local", "remote_unknown_operation"])
def test_a_store_that_cannot_be_read_refuses_the_turn_at_entry(error: BaseException) -> None:
  store = _UnreadableStore(error)
  prepared: list[str] = []
  with pytest.raises(type(error)):
    asyncio.run(_direct_turn_asks(_session(store, "alice"), prepared))
  assert prepared == []

  built: list[Any] = []

  async def build_chat_runtime(*args: Any, **kwargs: Any) -> Any:
    built.append(args)
    raise AssertionError("no runtime is built for a refused turn")

  turn = SimpleNamespace(event_log=SimpleNamespace(defer_terminal_close=False))
  inputs = SimpleNamespace(commercial_dispatch_owner=None, turn_slot_owner=None)

  async def on_event(_event: dict[str, Any]) -> None:
    raise AssertionError("a refused turn emits nothing")

  with pytest.raises(type(error)):
    asyncio.run(_dispatch_chat_turn(
      _session(store, "alice"), inputs,  # type: ignore[arg-type]
      turn=turn, on_event=on_event, build_chat_runtime=build_chat_runtime,  # type: ignore[arg-type]
      transcript_dir=None,
    ))
  assert built == []


def test_an_entry_that_reaches_no_store_cannot_read_the_setting() -> None:
  with pytest.raises(ApprovalSettingsUnbound, match="reaches no approval store"):
    asyncio.run(tenant_approval_settings(None, "alice", entry="chat turn"))


class _FailingWriter:
  async def write(self, _entry: Any) -> None:
    raise OSError("audit volume is full")


class _RecordingWriter:
  def __init__(self) -> None:
    self.entries: list[Any] = []

  async def write(self, entry: Any) -> None:
    self.entries.append(entry)


def _emitter(writer: Any) -> ApprovalAuditEmitter:
  return ApprovalAuditEmitter(writer=writer, deployment_secret=b"s" * 32, key_id="k1")


def test_a_setting_change_is_audited_like_a_vote(tmp_path: Path) -> None:
  writer = _RecordingWriter()
  store = _store(tmp_path, audit_emitter=_emitter(writer))
  stored = asyncio.run(store.set_approval_policy(
    tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
    caller_kind="human", channel="cli",
  ))
  [entry] = writer.entries
  assert (entry.event_type, entry.user_id, entry.decider_id, entry.channel) == (
    "approval_policy_set", "alice", "alice", "cli",
  )
  assert entry.tool_args_redacted == {
    "approval_policy": "ask_all", "set_by_caller_kind": "human", "version": stored.version,
  }


def test_a_failed_audit_write_logs_and_returns_the_committed_setting(
  tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
  store = _store(tmp_path, audit_emitter=_emitter(_FailingWriter()))
  with caplog.at_level("ERROR", logger="agent_gateway.approval_store"):
    returned = asyncio.run(store.set_approval_policy(
      tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
      caller_kind="human", channel="cli",
    ))
  assert (returned.approval_policy, returned.version) == ("ask_all", 1)
  assert any("alice" in rec.getMessage() and "version=1" in rec.getMessage() for rec in caplog.records)
  setting = asyncio.run(store.get_approval_policy(tenant_storage_id="alice"))
  assert (setting.approval_policy, setting.version) == ("ask_all", 1)


def test_the_store_refuses_any_caller_but_a_human(tmp_path: Path) -> None:
  store = _store(tmp_path)
  for caller_kind in ("agent", ""):
    with pytest.raises(ValueError, match="human caller"):
      asyncio.run(store.set_approval_policy(
        tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
        caller_kind=caller_kind, channel="mcp",
      ))
  assert asyncio.run(store.get_approval_policy(tenant_storage_id="alice")).is_default


class _Auth:
  def __init__(self, sessions: dict[str, tuple[Any, Any]]) -> None:
    self.sessions = sessions

  def verify_token_caller_kind(self, token: str) -> tuple[Any, Any]:
    return self.sessions[token]


def _route_app(store: SQLiteApprovalStore, auth: _Auth) -> TestClient:
  app = FastAPI()
  app.state.gateway_approval_store = store
  app.state.gateway_approval_policy = None

  @app.get("/api/approval-policy")
  async def get_policy(request: Request) -> JSONResponse:
    return await approval_policy_response(request, None, auth=auth)  # type: ignore[arg-type]

  @app.put("/api/approval-policy")
  async def put_policy(request: Request, payload: ApprovalPolicyRequest) -> JSONResponse:
    return await approval_policy_response(request, payload, auth=auth)  # type: ignore[arg-type]

  return TestClient(app)


def test_the_route_reads_for_any_caller_and_writes_for_a_human_only(tmp_path: Path) -> None:
  writer = _RecordingWriter()
  store = _store(tmp_path, audit_emitter=_emitter(writer))
  auth = _Auth({
    "alice-cli": (_session(None, "alice", channel="cli"), "human"),
    "alice-mcp": (_session(None, "alice", channel="mcp"), "agent"),
    "alice-unknown": (_session(None, "alice", channel="web"), None),
    "bob-web": (_session(None, "bob", channel="web"), "human"),
  })
  client = _route_app(store, auth)

  def call(method: str, token: str, body: Any = None) -> Any:
    return client.request(
      method, "/api/approval-policy", headers={"Authorization": f"Bearer {token}"}, json=body,
    )

  for token in ("alice-cli", "alice-mcp"):
    shown = call("GET", token)
    assert shown.status_code == 200
    assert shown.json() == {
      "approval_policy": "approve_all", "is_default": True, "set_at": None, "set_from_channel": None,
    }
  for token, code in (("alice-mcp", "approval_requires_human_caller"), ("alice-unknown", "caller_kind_unresolved")):
    refused = call("PUT", token, {"approval_policy": "ask_all"})
    assert refused.status_code == 403
    assert refused.json()["code"] == code
  assert writer.entries == []
  assert call("PUT", "alice-cli", {"approval_policy": "sometimes"}).status_code == 422
  written = call("PUT", "alice-cli", {"approval_policy": "ask_all"})
  assert written.status_code == 200
  body = written.json()
  assert (body["approval_policy"], body["is_default"], body["set_from_channel"]) == ("ask_all", False, "cli")
  assert [entry.event_type for entry in writer.entries] == ["approval_policy_set"]
  assert call("GET", "alice-mcp").json()["approval_policy"] == "ask_all"
  assert call("GET", "bob-web").json()["is_default"] is True


def test_a_session_whose_connection_is_gone_is_refused_in_a_persons_words(tmp_path: Path) -> None:
  store = _store(tmp_path)
  gone = _session(None, "alice", channel="excel")
  gone.connection_id = "e" * 32
  client = _route_app(store, _Auth({"alice-excel": (gone, "human")}))

  refused = client.request(
    "PUT", "/api/approval-policy", headers={"Authorization": "Bearer alice-excel"},
    json={"approval_policy": "ask_all"},
  )

  assert refused.status_code == 403
  body = refused.json()
  assert body["code"] == "connection_not_live"
  assert body["error"] != body["code"] and " " in body["error"]
  assert asyncio.run(store.get_approval_policy(tenant_storage_id="alice")).is_default is True


def test_a_live_connection_that_may_not_decide_is_refused_in_its_own_words(tmp_path: Path) -> None:
  """A live deny-only connection is told its level may not decide, not that it is gone; each code has its sentence."""
  import hashlib

  store = _store(tmp_path)
  gone = _session(None, "alice", channel="excel")
  gone.connection_id = "e" * 32
  not_live = _route_app(store, _Auth({"alice-excel": (gone, "human")})).request(
    "PUT", "/api/approval-policy", headers={"Authorization": "Bearer alice-excel"},
    json={"approval_policy": "ask_all"},
  ).json()

  code = asyncio.run(store.connection_code_mint(
    tenant_storage_id="alice", channel="telegram", level="deny_only",
    created_by_session=hashlib.sha256(b"web-session").hexdigest(),
  )).code
  connection = asyncio.run(store.connection_redeem(
    code=code, channel="telegram", subject="tg-1", subject_display="@alice",
  ))
  lowered = _session(None, "alice", channel="telegram")
  lowered.connection_id = connection.connection_id
  refused = _route_app(store, _Auth({"alice-telegram": (lowered, "human")})).request(
    "PUT", "/api/approval-policy", headers={"Authorization": "Bearer alice-telegram"},
    json={"approval_policy": "ask_all"},
  )

  assert refused.status_code == 403
  body = refused.json()
  assert body["code"] == "connection_level_refused" and not_live["code"] == "connection_not_live"
  assert body["error"] != not_live["error"]
  assert "no longer live" not in body["error"]
  assert asyncio.run(store.get_approval_policy(tenant_storage_id="alice")).is_default is True


def test_a_store_that_cannot_answer_is_told_to_the_person_and_named_for_programs(tmp_path: Path) -> None:
  """A busy ledger, an unownable one and a missing store each answer 503 with a sentence; the name is in `code`."""
  from agent_gateway.approval_store import ApprovalLedgerUnavailable

  store = _store(tmp_path)
  auth = _Auth({"alice-excel": (_session(None, "alice", channel="excel"), "human")})
  headers = {"Authorization": "Bearer alice-excel"}
  answers = []
  for retryable in (True, False):
    async def unavailable(**_kwargs: Any) -> Any:
      raise ApprovalLedgerUnavailable("ledger", retryable=retryable)

    store.get_approval_policy = unavailable
    store.set_approval_policy = unavailable
    client = _route_app(store, auth)
    read = client.request("GET", "/api/approval-policy", headers=headers)
    written = client.request("PUT", "/api/approval-policy", headers=headers, json={"approval_policy": "ask_all"})
    assert read.status_code == written.status_code == 503
    assert read.json() == written.json()
    body = read.json()
    assert (body["code"], body["retryable"]) == ("approval_ledger_unavailable", retryable)
    assert body["error"] != body["code"] and " " in body["error"]
    answers.append(body["error"])
  assert answers[0] != answers[1], "a busy ledger and one a retry cannot fix are told apart"

  missing = _route_app(store, auth)
  missing.app.state.gateway_approval_store = None  # type: ignore[attr-defined]
  body = missing.request("GET", "/api/approval-policy", headers=headers).json()
  assert body == {"error": answers[1], "code": "approval_subsystem_unavailable", "retryable": False}


def test_a_human_login_with_no_channel_sets_the_users_own_row(tmp_path: Path) -> None:
  """An unpinned human key (no channel) sets the user's row; the channel is recorded absent."""
  writer = _RecordingWriter()
  store = _store(tmp_path, audit_emitter=_emitter(writer))
  auth = _Auth({
    "alice-unpinned": (_session(None, "alice", channel=None), "human"),
    "alice-excel": (_session(None, "alice", channel="excel"), "human"),
  })
  client = _route_app(store, auth)
  written = client.put(
    "/api/approval-policy", headers={"Authorization": "Bearer alice-unpinned"},
    json={"approval_policy": "ask_all"},
  )
  assert written.status_code == 200
  assert (written.json()["approval_policy"], written.json()["set_from_channel"]) == ("ask_all", None)
  # One row per user: the same user on a channel reads what the unpinned login set.
  shown = client.get("/api/approval-policy", headers={"Authorization": "Bearer alice-excel"})
  assert (shown.json()["approval_policy"], shown.json()["is_default"]) == ("ask_all", False)
  assert [(entry.event_type, entry.channel) for entry in writer.entries] == [("approval_policy_set", None)]
  # A later write from a channel records that channel on the same row.
  again = client.put(
    "/api/approval-policy", headers={"Authorization": "Bearer alice-excel"},
    json={"approval_policy": "approve_all"},
  )
  assert (again.json()["approval_policy"], again.json()["set_from_channel"]) == ("approve_all", "excel")
  assert asyncio.run(store.get_approval_policy(tenant_storage_id="alice")).version == 2


def test_the_store_refuses_a_blank_channel_and_stores_none_as_absent(tmp_path: Path) -> None:
  store = _store(tmp_path)
  for blank in ("", "  "):
    with pytest.raises(ValueError, match="channel"):
      asyncio.run(store.set_approval_policy(
        tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
        caller_kind="human", channel=blank,
      ))
  assert asyncio.run(store.get_approval_policy(tenant_storage_id="alice")).is_default
  stored = asyncio.run(store.set_approval_policy(
    tenant_storage_id="alice", approval_policy="ask_all", decider_id="alice",
    caller_kind="human", channel=None,
  ))
  assert stored.set_from_channel is None
  assert asyncio.run(store.get_approval_policy(tenant_storage_id="alice")) == stored


def test_a_store_made_with_a_required_channel_opens_and_keeps_its_rows(tmp_path: Path) -> None:
  """A ledger created while the channel was NOT NULL is rebuilt once, rows as stored."""
  store = _store(tmp_path)
  ledger = store.path
  with sqlite3.connect(ledger) as conn:
    conn.execute("DROP TABLE approval_policy_settings")
    conn.execute(
      "CREATE TABLE approval_policy_settings (tenant_storage_id TEXT PRIMARY KEY, "
      "approval_policy TEXT NOT NULL CHECK (approval_policy IN ('approve_all', 'ask_all')), "
      "set_at TEXT NOT NULL, set_by TEXT NOT NULL, set_by_caller_kind TEXT NOT NULL, "
      "set_from_channel TEXT NOT NULL, version INTEGER NOT NULL CHECK (version > 0))"
    )
    conn.execute(
      "INSERT INTO approval_policy_settings VALUES "
      "('alice', 'ask_all', '2026-11-11T00:00:00+00:00', 'alice', 'human', 'cli', 3)"
    )
  reopened = SQLiteApprovalStore(ledger)
  kept = asyncio.run(reopened.get_approval_policy(tenant_storage_id="alice"))
  assert (kept.approval_policy, kept.version, kept.set_from_channel) == ("ask_all", 3, "cli")
  written = asyncio.run(reopened.set_approval_policy(
    tenant_storage_id="alice", approval_policy="approve_all", decider_id="alice",
    caller_kind="human", channel=None,
  ))
  assert (written.version, written.set_from_channel) == (4, None)


def test_the_cli_verb_sets_the_users_row_through_the_real_route_from_an_unpinned_login(
  tmp_path: Path,
) -> None:
  store = _store(tmp_path)
  app_client = _route_app(store, _Auth({"cli-token": (_session(None, "alice", channel=None), "human")}))
  cli = ControlClient(
    base_url="http://127.0.0.1:8000", route_prefix="/api", control_api_key="control-key",
    control_channel="cli", user_id="alice", state_dir=tmp_path / "cli-state",
  )

  def forward(request: httpx.Request) -> httpx.Response:
    served = app_client.request(
      request.method, request.url.path, headers=dict(request.headers), content=request.content,
    )
    return httpx.Response(served.status_code, headers=served.headers, content=served.content)

  cli._http.close()
  cli._http = httpx.Client(transport=httpx.MockTransport(forward))
  cli.ensure_session = lambda **_kwargs: ControlSession(
    token="cli-token", session_id="cli-session", expires_at=2**31, owner_user_id="alice",
    mcp_authority=None,
  )
  code, out, err = _cli(cli, Namespace(approval_policy_action="set", mode="ask_all"))
  assert (code, err) == (0, "")
  assert (json.loads(out)["approval_policy"], json.loads(out)["set_from_channel"]) == ("ask_all", None)
  setting = asyncio.run(store.get_approval_policy(tenant_storage_id="alice"))
  assert (setting.approval_policy, setting.set_by_caller_kind, setting.set_from_channel) == (
    "ask_all", "human", None,
  )


class _CliClient:
  def __init__(self, *, refuse: bool = False) -> None:
    self.refuse = refuse
    self.calls: list[Any] = []

  def _refusal(self) -> httpx.HTTPStatusError:
    request = httpx.Request("PUT", "http://gateway/api/approval-policy")
    response = httpx.Response(403, json={
      "error": "Only a login you use yourself can change when you are asked to approve.",
      "code": "approval_requires_human_caller",
    }, request=request)
    return httpx.HTTPStatusError("403", request=request, response=response)

  def approval_policy(self) -> dict[str, Any]:
    self.calls.append("show")
    return {"approval_policy": "approve_all", "is_default": True, "set_at": None, "set_from_channel": None}

  def set_approval_policy(self, mode: str) -> dict[str, Any]:
    self.calls.append(("set", mode))
    if self.refuse:
      raise self._refusal()
    return {"approval_policy": mode, "is_default": False, "set_at": "2026-11-11T00:00:00+00:00", "set_from_channel": "cli"}


def _cli(client: _CliClient | ControlClient, args: Namespace) -> tuple[int, str, str]:
  stdout, stderr = io.StringIO(), io.StringIO()
  code = control_approval_policy(
    client,  # type: ignore[arg-type]
    args=args, opts=RenderOptions(fmt="json", color=False), stdout=stdout, stderr=stderr,
  )
  return code, stdout.getvalue(), stderr.getvalue()


def test_the_cli_verb_shows_sets_and_exits_5_on_a_refusal() -> None:
  shown = _cli(_CliClient(), Namespace(approval_policy_action=None))
  assert shown[0] == 0 and json.loads(shown[1])["approval_policy"] == "approve_all"
  client = _CliClient()
  written = _cli(client, Namespace(approval_policy_action="set", mode="ask_all"))
  assert written[0] == 0 and json.loads(written[1])["approval_policy"] == "ask_all"
  assert client.calls == [("set", "ask_all")]
  refused = _cli(_CliClient(refuse=True), Namespace(approval_policy_action="set", mode="ask_all"))
  assert refused[0] == 5
  assert "login you use yourself" in refused[2]


def test_post_commit_audit_emit_failure_still_returns_committed_setting(tmp_path: Path) -> None:
  class _FailingEmitter:
    async def emit_approval_policy_set(self, **_kwargs: Any) -> None:
      raise RuntimeError("audit sink offline")

  store = _store(tmp_path, audit_emitter=_FailingEmitter())
  auth = _Auth({"alice-web": (_session(None, "alice", channel="web"), "human")})
  client = _route_app(store, auth)

  written = client.put(
    "/api/approval-policy",
    headers={"Authorization": "Bearer alice-web"},
    json={"approval_policy": "ask_all"},
  )
  assert written.status_code == 200
  assert written.json()["approval_policy"] == "ask_all"
  assert written.json()["is_default"] is False
  reread = asyncio.run(store.get_approval_policy(tenant_storage_id="alice"))
  assert (reread.approval_policy, reread.version) == ("ask_all", 1)


@pytest.mark.parametrize(
  ("exc_factory", "expected_retryable"),
  [
    (lambda: ApprovalRemoteProtocolError("keeper unreachable", code="unavailable"), True),
    (lambda: sqlite3.OperationalError("disk I/O error"), False),
    (lambda: OSError("filesystem read-only"), False),
  ],
)
def test_approval_policy_route_translates_store_and_keeper_faults(
  exc_factory: Any, expected_retryable: bool,
) -> None:
  class _FaultingStore:
    async def get_approval_policy(self, **_kwargs: Any) -> Any:
      raise exc_factory()

    async def set_approval_policy(self, **_kwargs: Any) -> Any:
      raise exc_factory()

  auth = _Auth({"alice-web": (_session(None, "alice", channel="web"), "human")})
  client = _route_app(_FaultingStore(), auth)  # type: ignore[arg-type]

  put_resp = client.put(
    "/api/approval-policy",
    headers={"Authorization": "Bearer alice-web"},
    json={"approval_policy": "ask_all"},
  )
  assert put_resp.status_code == 503
  assert put_resp.json()["code"] == "approval_policy_outcome_uncertain"
  assert put_resp.json()["retryable"] is expected_retryable
  assert "may or may not have been saved" in put_resp.json()["error"]

  get_resp = client.get(
    "/api/approval-policy",
    headers={"Authorization": "Bearer alice-web"},
  )
  assert get_resp.status_code == 503
  assert get_resp.json()["code"] == "approval_ledger_unavailable"
  assert get_resp.json()["retryable"] is expected_retryable


def test_a_carried_record_is_validated_by_the_approval_owner() -> None:
  assert ApprovalSettings.from_record({"approval_policy": "ask_all"}) == ApprovalSettings("ask_all")
  for bad in ({"approval_policy": "sometimes"}, {"approval_policy": True}, {}):
    with pytest.raises(run_settings.RunSettingsError):
      ApprovalSettings.from_record(bad)
