"""Doubles, a harness and the leak scan for tests of a money call's claim.

``RecordingRiskMcp`` is Risk's side of the wire: it records the ``meta`` each
call is sent and answers with a fixed reply. ``MoneyCallHarness`` parks a money
call on a real ledger, lets its owner decide it and runs the decided call.
``scan_for_claim_token`` looks for a claim token everywhere a run could have
written it down.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields as dataclass_fields, replace
from pathlib import Path
from typing import Any

from agent_gateway import EventLog, ToolDispatcher
from agent_gateway.admission import capture_job_context, root_context
from agent_gateway.agent_session_log import AgentSessionLog
from agent_gateway.approval_policy import ApprovalVote, RunContext, utc_now
from agent_gateway.approval_route import DurableLocalApprovalRoute
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.mcp_client import McpClientManager
from agent_gateway.registry_scope import RegistryScope
from agent_gateway.session import GatewaySession
from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark
from agent_gateway.tool_policy_registry import PreparedToolCall
from gateway_test_support.approval_policy_test_support import FixedOutcomeApprovalPolicy
from gateway_test_support.capability_execution_test_support import (
  stub_capability_execution_resolver,
)
from gateway_test_support.mcp_meta_transport import AnsweredMcpReporting

MONEY_TOOL = "execute_trade"
CANCEL_TOOL = "cancel_order"
READ_TOOL = "read_quote"
MONEY_SERVER = "portfolio-trades-mcp"
READS_SERVER = "portfolio-reads-mcp"
TRADE_CONFIRMATION_TOOL = "get_trade_confirmation"
CANCEL_CONFIRMATION_TOOL = "compose_cancel_confirmation"
CHAT_JOB_ID = "job-chat"
_SQLITE_HEADER = b"SQLite format 3\x00"
_MONEY_TOOLS = frozenset({
  MONEY_TOOL,
  CANCEL_TOOL,
  "execute_option_trade",
  "execute_futures_roll",
  "execute_basket_trade",
})
_CONFIRMATION_TOOLS = frozenset({TRADE_CONFIRMATION_TOOL, CANCEL_CONFIRMATION_TOOL})


def money_tool_class(_server: str | None, name: str) -> str:
  """The host policy's class for the tools ``RecordingRiskMcp`` serves."""

  return "irreversible" if name in _MONEY_TOOLS else "read"


def money_trade_act(name: str, _server: str | None = None) -> str | None:
  """The act each money tool declares, as the host policy's ``get_trade_act`` answers it."""

  if name == CANCEL_TOOL:
    return "cancel_order"
  return "place_order" if name in _MONEY_TOOLS else None


def declare_money_policy(policy: Any) -> None:
  """Declare the money tools' class and act on a test host policy."""

  policy.get_tool_class = money_tool_class
  policy.get_trade_act = money_trade_act


def placement_reply(preview_id: str = "p1", **overrides: Any) -> dict[str, Any]:
  """What Risk's ``get_trade_confirmation`` serves for an executable preview."""

  reply: dict[str, Any] = {
    "preview_id": preview_id,
    "category": "equity",
    "ticker": "SGOV",
    "side": "BUY",
    "quantity": 10,
    "order_type": "Market",
    "limit_price": None,
    "stop_price": None,
    "time_in_force": "Day",
    "estimated_price": 100.25,
    "estimated_total": 1002.5,
    "estimated_commission": 0.0,
    "price_currency": "USD",
    "commission_currency": "USD",
    "fee_unknown": False,
    "execution_price_uncertain": False,
    "instruction_sha256": "a" * 64,
    "status": "pending",
    "is_executable": True,
    "disclosure": {
      "document_type": "trade_disclosure",
      "title": "Trade disclosure",
      "version": "2026-08-01",
      "content_sha256": "c" * 64,
      "disclosure_body": "Estimates are not guaranteed.",
      "consent_line": "I consent to proceed without exact figures.",
      "disclosure_text_sha256": "d" * 64,
    },
  }
  reply.update(overrides)
  return reply


def cancel_reply(**overrides: Any) -> dict[str, Any]:
  """What Risk's ``compose_cancel_confirmation`` serves for an order it holds."""

  reply: dict[str, Any] = {
    "instruction_id": "11111111-1111-4111-8111-111111111111",
    "instruction_sha256": "b" * 64,
    "expires_at": "2099-01-01T00:00:00Z",
    "account_id": "acct-1",
    "provider": "ibkr",
    "brokerage_order_id": "brk-77",
    "order": {
      "ticker": "SGOV", "side": "BUY", "quantity": 10, "status": "OPEN",
    },
    "order_statement": None,
  }
  reply.update(overrides)
  return reply


def default_read_reply(name: str, arguments: dict[str, Any]) -> tuple[Any, Any]:
  if name == TRADE_CONFIRMATION_TOOL:
    return placement_reply(arguments["preview_id"]), None
  return cancel_reply(), None


class RecordingRiskMcp(AnsweredMcpReporting, McpClientManager):
  """An MCP client whose tools record what the gateway sent them.

  The money tools answer ``reply``. Risk's two confirmation reads are on
  ``portfolio-reads-mcp``: each is recorded in ``reads``, never in ``sent``, and
  answered by ``read_reply``.
  """

  def __init__(
    self,
    *,
    reply: tuple[Any, Any] | None = None,
    server_name: str = MONEY_SERVER,
    read_reply: Callable[[str, dict[str, Any]], tuple[Any, Any]] = default_read_reply,
  ) -> None:
    super().__init__(config_path=None)
    self.server_name = server_name
    self.reply: tuple[Any, Any] = reply or ({"status": "success"}, None)
    self.read_reply = read_reply
    self.sent: list[dict[str, Any]] = []
    self.reads: list[dict[str, Any]] = []

  def is_mcp_tool(self, name: str) -> bool:
    return name in _MONEY_TOOLS or name == READ_TOOL or name in _CONFIRMATION_TOOLS

  def get_server_for_tool(self, name: str) -> str | None:
    if name in _CONFIRMATION_TOOLS:
      return READS_SERVER
    return self.server_name if self.is_mcp_tool(name) else None

  def resolve_tool_name(self, server_name: str, original_name: str) -> str | None:
    if server_name == READS_SERVER and original_name in _CONFIRMATION_TOOLS:
      return original_name
    return super().resolve_tool_name(server_name, original_name)

  async def call_tool(
    self,
    name: str,
    tool_input: Any,
    meta: dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: object | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
  ) -> tuple[Any, Any]:
    _ = abort_event, trusted_dispatch_scope
    arguments = (
      tool_input.materialize_input()
      if isinstance(tool_input, PreparedToolCall) else dict(tool_input)
    )
    if name in _CONFIRMATION_TOOLS:
      self.reads.append({
        "name": name,
        "arguments": arguments,
        "meta": dict(meta or {}),
        "allow_uncertain_replay": allow_uncertain_replay,
        "gateway_session": gateway_session,
      })
      return self.read_reply(name, arguments)
    self.sent.append({"name": name, "arguments": arguments, "meta": dict(meta or {})})
    return self.reply


def _scan_sqlite(path: Path, text: str, raw: bytes) -> list[str]:
  """Query every column of every table; the WAL is read as bytes by the caller."""

  hits: list[str] = []
  connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
  try:
    connection.text_factory = bytes
    tables = [
      row[0].decode("utf-8")
      for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
      )
    ]
    for table in tables:
      quoted = table.replace('"', '""')
      columns = [
        row[1].decode("utf-8") if isinstance(row[1], bytes) else row[1]
        for row in connection.execute(f'PRAGMA table_info("{quoted}")')
      ]
      for column in columns:
        column_quoted = column.replace('"', '""')
        for (value,) in connection.execute(
          f'SELECT "{column_quoted}" FROM "{quoted}"'
        ):
          if isinstance(value, bytes):
            found = raw in value
          elif value is None:
            found = False
          else:
            found = text in str(value)
          if found:
            hits.append(f"{path.name}:{table}.{column}")
  finally:
    connection.close()
  return hits


def scan_for_claim_token(
  root: Path,
  token: str,
  *,
  outputs: Iterable[tuple[str, str]] = (),
) -> list[str]:
  """Every place under ``root`` and in ``outputs`` that holds ``token``.

  A SQLite file is read by query over every table and column, and its WAL as
  bytes; every other file is read as bytes. ``outputs`` are the captured
  surfaces that are not files (log records, stdout and stderr, the results and
  provider requests the model saw), each given as ``(label, text)``.
  """

  text, raw = token, token.encode("utf-8")
  hits: list[str] = []
  for path in sorted(root.rglob("*")):
    if not path.is_file():
      continue
    data = path.read_bytes()
    if data.startswith(_SQLITE_HEADER):
      hits.extend(_scan_sqlite(path, text, raw))
    elif raw in data:
      hits.append(str(path.relative_to(root)))
  for label, captured in outputs:
    if text in captured:
      hits.append(label)
  return hits


def checkpoint_ledger(path: Path) -> None:
  """Fold the ledger's WAL into its file, so its one allowed copy is the column."""

  connection = sqlite3.connect(path)
  try:
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
  finally:
    connection.close()


def jsonable(value: Any) -> str:
  """A surface's content as text, for the output scan."""

  return json.dumps(value, default=repr, sort_keys=True)


def money_gateway_session() -> GatewaySession:
  now = time.time()
  names = {f.name for f in dataclass_fields(GatewaySession)}
  defaults: dict[str, Any] = {
    "session_id": "sess-money",
    "api_key_hash": "hash",
    "created_at": now,
    "expires_at": now + 600,
    "user_id": "alice",
    "owner_user_id": "alice",
    "channel": "web",
    "role": "owner",
  }
  return GatewaySession(**{k: v for k, v in defaults.items() if k in names})


@dataclass
class MoneyCallHarness:
  """One admitted job's dispatcher over a real ledger and a recording Risk."""

  dispatcher: ToolDispatcher
  store: SQLiteApprovalStore
  session: GatewaySession
  mcp: RecordingRiskMcp
  event_log: EventLog

  async def park(
    self,
    tool_call_id: str,
    arguments: dict[str, Any],
    *,
    tool_name: str = MONEY_TOOL,
  ) -> ApprovalPark:
    """Dispatch the money call; it asks, parks and sends nothing."""

    try:
      await self.dispatcher.dispatch_prepared(
        tool_call_id, tool_name, PreparedToolCall(arguments),
      )
    except ApprovalPark as park:
      assert self.mcp.sent == []
      return park
    raise AssertionError("the money call did not park for its owner's decision")

  async def decide(self, park: ApprovalPark, *, approved: bool = True) -> None:
    request = await self.store.get(park.approval_id)
    assert request is not None
    # The owner's vote as a fresh web sign-in casts it; for an approved money call
    # this claim-token harness promotes the stored decision to action grade (RFC 3 Part B).
    await self.store.record_vote(park.approval_id, ApprovalVote(
      vote_id=f"vote-{park.approval_id}", approval_id=park.approval_id,
      decider_id="alice", decider_role="owner",
      decision="approved" if approved else "denied", decision_reason=None,
      decided_at=utc_now(), caller_kind="human", decider_signed_in=True,
    ))
    if approved:
      with self.store._connection() as conn:
        conn.execute(
          "UPDATE approval_requests SET approval_grade = 'action', "
          "decider_passkey_credential_id = 'test-harness-passkey', "
          "passkey_authenticator_data = X'01', "
          "passkey_client_data_json = X'7b7d', "
          "passkey_signature = X'01' "
          "WHERE approval_id = ?",
          (park.approval_id,),
        )
        conn.commit()

  async def execute(self, park: ApprovalPark) -> Any:
    """Run the decided call, as a continuation does, and return its result."""

    return await self.dispatcher.execute_approved_binding(
      approval_id=park.approval_id,
      job_id=park.job_id, tool_call_id=park.original_tool_call_id,
      nonce=park.nonce, abort_event=None, on_executed_prepared_call=None,
    )

  def ledger_claim_token(self, approval_id: str) -> str | None:
    with self.store._connection() as conn:
      row = conn.execute(
        "SELECT execution_claim_token FROM approval_executable_bindings "
        "WHERE approval_id = ?",
        (approval_id,),
      ).fetchone()
    return None if row is None else row["execution_claim_token"]


def money_call_harness(
  root: Path,
  mcp: RecordingRiskMcp | None = None,
  *,
  store: SQLiteApprovalStore | None = None,
  session_log: Path | None = None,
  **dispatcher_kwargs: Any,
) -> MoneyCallHarness:
  """A chat-door dispatcher: a durable route whose policy always asks the owner.

  ``store`` is the ledger (default: a bare one under ``root``) and ``session_log``
  the path of the session's durable journal, when a test wants those writers.
  """

  root.mkdir(parents=True, exist_ok=True)
  recorder = mcp if mcp is not None else RecordingRiskMcp()
  ledger = store if store is not None else SQLiteApprovalStore(root / "approvals.sqlite3")
  session = money_gateway_session()
  if session_log is not None:
    session.agent_session_log = AgentSessionLog(path=session_log)
  route = DurableLocalApprovalRoute(
    ledger, FixedOutcomeApprovalPolicy("request_user_approval"), session,
  )
  session.approval_route = route
  context = root_context(
    session, withheld_tools=frozenset(), research_file_id=None,
    selection_provenance=None,
  )
  capture_job_context(session, replace(context, job_id=CHAT_JOB_ID))
  events = EventLog()
  dispatcher = ToolDispatcher(
    capability_bind=stub_capability_execution_resolver().resolve(
      "session.driver",
    ).bind.model_copy(update={"credential_ref": "service:openai"}),
    mcp_client=recorder,
    needs_approval=lambda *_args, **_kwargs: True,
    session=session,
    role="owner",
    approval_route=route,
    event_log=events,
    run_context=RunContext(
      user_id="alice", request_id="money-request",
      registry_scope=RegistryScope("run", "money-run", str(root / "registry")),
    ),
    **dispatcher_kwargs,
  )
  return MoneyCallHarness(dispatcher, ledger, session, recorder, events)
