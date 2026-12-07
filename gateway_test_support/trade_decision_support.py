"""Ledgers in the states Risk's trade decision read tells apart, written by the real writers.

Route R's end-to-end test and the keeper's own tests ask the read about money calls
and web decisions in each state it names. Each helper here writes one state through
the operations a runtime or the web door uses, and returns the handle to ask with:

- ``record_approved_money_call``: approved by a person and claimed (``decided``).
- ``record_web_decision``: a person's web decision, with its ``decision_reference``.
- ``record_pending_money_call``: undecided (``not_approved``).
- ``record_agent_decided_money_call``: approved by an agent vote, claimed
  (``not_a_persons_decision``).
- ``record_other_users_money_call``: a second user's approved, claimed call in the
  ledger of ``storage_id`` (``other_user``).

The other refusals come from varying Risk's question against these handles
(``trade_decision_request``). Every helper is synchronous: the approval service
refuses a call from a running event loop.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_gateway.approval_policy import (
  ApprovalRequest,
  ApprovalVote,
  TradeAct,
  TradeInstruction,
  TradeRecord,
  VoteCallerKind,
)
from agent_gateway.approval_remote import OPERATION_METHODS
from agent_gateway.approval_store import SQLiteApprovalStore
from agent_gateway.tool_policy_registry import PreparedToolCall
from api.runtime_approval_service import RuntimeApprovalService, storage_ledger_path

FIXTURE_AUDIT_HMAC_SECRET = b"trade-decision-fixture-audit-secret"
FIXTURE_AUDIT_HMAC_KEY_ID = "trade-decision-fixture"
_DECIDED_AT = datetime(2026, 11, 12, tzinfo=UTC)

# One operation, as the keeper dispatches it: `call("request.create", {"request": ...})`.
_Call = Callable[[str, Mapping[str, Any]], Any]


@dataclass(frozen=True)
class RecordedMoneyCall:
  """A money call's ask as Risk's client holds it: the claim it asks with, and what was recorded."""

  storage_id: str
  # The user the ask belongs to: `storage_id` for a placed storage, another user for the shared shape.
  user_id: str
  approval_id: str
  claim: str
  act: TradeAct
  instructions: tuple[TradeInstruction, ...]

  def claim_handle(self) -> dict[str, str]:
    return {"kind": "claim", "approval_id": self.approval_id, "claim": self.claim}


@dataclass(frozen=True)
class RecordedWebDecision:
  """A person's web decision as Risk's server holds it: the reference, and what was recorded."""

  storage_id: str
  user_id: str
  reference: str
  act: TradeAct
  instructions: tuple[TradeInstruction, ...]

  def reference_handle(self) -> dict[str, str]:
    return {"kind": "reference", "reference": self.reference}


def _digest(*parts: str) -> str:
  return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def placement_instruction(instruction_id: str) -> TradeInstruction:
  return TradeInstruction(
    instruction_id=instruction_id,
    instruction_sha256=_digest("instruction", instruction_id),
    disclosure_version="disclosure-v1",
    disclosure_sha256=_digest("disclosure", "disclosure-v1"),
  )


def cancel_instruction(instruction_id: str) -> TradeInstruction:
  return TradeInstruction(
    instruction_id=instruction_id,
    instruction_sha256=_digest("instruction", instruction_id),
    expires_at="2026-11-13T00:00:00Z",
  )


def trade_record(act: TradeAct, instruction_ids: tuple[str, ...]) -> TradeRecord:
  build = placement_instruction if act == "place_order" else cancel_instruction
  return TradeRecord(act=act, instructions=tuple(build(item) for item in instruction_ids))


def trade_decision_request(
  subject: RecordedMoneyCall | RecordedWebDecision,
  *,
  instruction: TradeInstruction | None = None,
  user_id: str | None = None,
  act: TradeAct | None = None,
) -> dict[str, object]:
  """The body Risk's client sends for one instruction of ``subject``, as route R passes it.

  The asker defaults to the ledger's own user (route R maps Risk's user id to the storage id),
  ``act`` to the recorded act and ``instruction`` to the first recorded one. A placement carries
  its instruction's disclosure; a cancel carries none.
  """

  asked_act = subject.act if act is None else act
  asked = subject.instructions[0] if instruction is None else instruction
  request: dict[str, object] = {
    "user_id": int(subject.storage_id if user_id is None else user_id),
    "act": asked_act,
    "handle": (
      subject.claim_handle() if isinstance(subject, RecordedMoneyCall) else subject.reference_handle()
    ),
    "instruction_id": asked.instruction_id,
    "instruction_sha256": asked.instruction_sha256,
  }
  if asked_act == "place_order":
    request["disclosure_version"] = asked.disclosure_version
    request["disclosure_sha256"] = asked.disclosure_sha256
  return request


def promote_money_call_action_grade(ledger_path: Path, approval_id: str) -> None:
  """Promote a fixture's approved money-call row to action grade (RFC 3 Part B)."""

  conn = sqlite3.connect(ledger_path)
  try:
    conn.execute(
      "UPDATE approval_requests "
      "SET approval_grade = 'action', "
      "    decision_kind = 'person_on_the_spot', "
      "    decider_passkey_credential_id = 'test-harness-passkey', "
      "    passkey_authenticator_data = X'01', "
      "    passkey_client_data_json = X'7b7d', "
      "    passkey_signature = X'01' "
      "WHERE approval_id = ?",
      (approval_id,),
    )
    conn.commit()
  finally:
    conn.close()


def _write_money_call(
  call: _Call,
  *,
  ledger_path: Path,
  user_id: str,
  approval_id: str,
  record: TradeRecord,
  voted_by: VoteCallerKind | None,
  signed_in: bool | None,
  claim: str | None,
) -> None:
  """Ask, bind, optionally vote, and optionally claim: the order a runtime does it in."""

  tool_name = "cancel_order" if record.act == "cancel_order" else "execute_trade"
  request = ApprovalRequest(
    approval_id=approval_id,
    tool_call_id=f"tool-{approval_id}",
    parent_approval_id=None,
    approval_chain_id=approval_id,
    request_id=f"run-{approval_id}",
    session_id=f"session-{approval_id}",
    run_id=f"run-{approval_id}",
    user_id=user_id,
    profile="analyst",
    channel="web",
    tool_name=tool_name,
    tool_class="irreversible",
    tool_args_redacted={"preview_id": record.instructions[0].instruction_id},
    args_hash=f"args-{approval_id}",
    reason="money call",
    blast_radius_summary=f"irreversible:{tool_name}",
    state="pending_user",
    requested_at=_DECIDED_AT,
    approval_constraint="standard",
    trade_act=record.act,
    trade_instructions=record.instructions,
  )
  call("request.create", {"request": request})
  identity = {
    "approval_id": approval_id,
    "job_id": f"job-{approval_id}",
    "tool_call_id": request.tool_call_id,
    "nonce": f"nonce-{approval_id}",
    "tenant_storage_id": user_id,
  }
  call("executable.record", {
    **identity,
    "tool_name": tool_name,
    "prepared_call": PreparedToolCall(
      prepared_input={"preview_id": record.instructions[0].instruction_id}, exact_backend="remote",
    ),
    "dispatch_context": {
      "registry_scope": {"scope_type": "run", "scope_id": f"run-{approval_id}", "store_dir": "/tmp/store"},
      "call_index": 1,
      "capture_readable_resource_snapshot": False,
      "allow_uncertain_mcp_replay": False,
    },
    "credential_generation_ref": None,
  })
  if voted_by is not None:
    call("request.vote", {
      "approval_id": approval_id,
      "vote": ApprovalVote(
        vote_id=f"vote-{approval_id}",
        approval_id=approval_id,
        decider_id=user_id if voted_by == "human" else f"agent-{approval_id}",
        decider_role="owner",
        decision="approved",
        decision_reason="decided in the fixture",
        decided_at=_DECIDED_AT,
        caller_kind=voted_by,
        decider_signed_in=signed_in,
      ),
    })
    if voted_by == "human" and signed_in is True:
      promote_money_call_action_grade(ledger_path, approval_id)
  if claim is not None:
    binding, decision = call("executable.read_for_ask", identity)
    call("executable.claim", {
      "binding": binding, "decision_state_version": decision.state_version, "claim_token": claim,
    })


def _through_keeper(services_root: Path, storage_id: str, work: Callable[[_Call], Any]) -> Any:
  """Run ``work`` against ``storage_id``'s ledger through a real, started ``RuntimeApprovalService``."""

  with RuntimeApprovalService(
    services_root=services_root,
    audit_hmac_secret=FIXTURE_AUDIT_HMAC_SECRET,
    audit_hmac_key_id=FIXTURE_AUDIT_HMAC_KEY_ID,
    maintenance_interval_seconds=3600,
  ) as service:
    return work(service.bind(storage_id, 1).call)


def _through_store(services_root: Path, storage_id: str, work: Callable[[_Call], Any]) -> Any:
  """Run ``work`` on the ledger's store directly: the shared shape, with no keeper to refuse a foreign user.

  The keeper refuses any ask whose user is not the storage's (``ApprovalRemoteIdentityMismatch``),
  so a second user's ask can only reach a ledger the way an unplaced gateway writes it. The
  operations are the same store methods the keeper dispatches to.
  """

  ledger = storage_ledger_path(services_root, storage_id)
  ledger.parent.mkdir(parents=True, exist_ok=True)
  ledger.parent.chmod(0o700)
  loop = asyncio.new_event_loop()
  try:
    store = SQLiteApprovalStore(ledger)

    def call(operation: str, payload: Mapping[str, Any]) -> Any:
      return loop.run_until_complete(getattr(store, OPERATION_METHODS[operation])(**payload))

    return work(call)
  finally:
    loop.close()


def _claim_token() -> str:
  return os.urandom(16).hex()


def record_approved_money_call(
  services_root: Path,
  storage_id: str,
  *,
  approval_id: str = "approval-money-1",
  act: TradeAct = "place_order",
  instruction_ids: tuple[str, ...] = ("preview-1",),
  claim: str | None = None,
  claimed: bool = True,
  record: TradeRecord | None = None,
  signed_in: bool | None = True,
) -> RecordedMoneyCall:
  """An approved, person-decided, claimed money call: the one state that reads ``decided``.

  ``signed_in`` is the vote's `decider_signed_in`: True is a fresh web sign-in's decision; None or
  False is a roster key's or a record from before the fact (``not_a_persons_decision``).
  ``claimed=False`` leaves it approved and unclaimed; ``claim`` is then a token no runtime holds.
  ``record`` is the trade the ask carries when a test builds it itself (money-calls S3 builds
  it from Risk's served confirmation); by default it is built from ``act`` and ``instruction_ids``.
  """

  asked = trade_record(act, instruction_ids) if record is None else record
  held = _claim_token() if claim is None else claim
  ledger_path = storage_ledger_path(services_root, storage_id)
  _through_keeper(services_root, storage_id, lambda call: _write_money_call(
    call, ledger_path=ledger_path, user_id=storage_id, approval_id=approval_id, record=asked,
    voted_by="human",
    # A money call no fresh sign-in decided is not executable, so it can never be claimed.
    signed_in=signed_in, claim=held if claimed and signed_in is True else None,
  ))
  return RecordedMoneyCall(
    storage_id=storage_id, user_id=storage_id, approval_id=approval_id, claim=held,
    act=asked.act, instructions=asked.instructions,
  )


def record_pending_money_call(
  services_root: Path,
  storage_id: str,
  *,
  approval_id: str = "approval-pending-1",
  act: TradeAct = "place_order",
  instruction_ids: tuple[str, ...] = ("preview-1",),
) -> RecordedMoneyCall:
  """An ask nobody has decided (``not_approved``). Its claim is one no runtime holds."""

  record = trade_record(act, instruction_ids)
  ledger_path = storage_ledger_path(services_root, storage_id)
  _through_keeper(services_root, storage_id, lambda call: _write_money_call(
    call, ledger_path=ledger_path, user_id=storage_id, approval_id=approval_id, record=record,
    voted_by=None, signed_in=None, claim=None,
  ))
  return RecordedMoneyCall(
    storage_id=storage_id, user_id=storage_id, approval_id=approval_id, claim=_claim_token(),
    act=record.act, instructions=record.instructions,
  )


def record_agent_decided_money_call(
  services_root: Path,
  storage_id: str,
  *,
  approval_id: str = "approval-agent-1",
  act: TradeAct = "place_order",
  instruction_ids: tuple[str, ...] = ("preview-1",),
) -> RecordedMoneyCall:
  """An ask an agent's vote approved, then claimed (``not_a_persons_decision``)."""

  record = trade_record(act, instruction_ids)
  held = _claim_token()
  ledger_path = storage_ledger_path(services_root, storage_id)
  _through_keeper(services_root, storage_id, lambda call: _write_money_call(
    call, ledger_path=ledger_path, user_id=storage_id, approval_id=approval_id, record=record,
    voted_by="agent", signed_in=False, claim=None,
  ))
  return RecordedMoneyCall(
    storage_id=storage_id, user_id=storage_id, approval_id=approval_id, claim=held,
    act=record.act, instructions=record.instructions,
  )


def record_other_users_money_call(
  services_root: Path,
  storage_id: str,
  *,
  other_user_id: str = "22",
  approval_id: str = "approval-other-1",
  act: TradeAct = "place_order",
  instruction_ids: tuple[str, ...] = ("preview-1",),
) -> RecordedMoneyCall:
  """A second user's approved, claimed call written into ``storage_id``'s ledger (``other_user``).

  Ask it as ``storage_id``'s own user, which is what ``trade_decision_request`` defaults to.
  """

  record = trade_record(act, instruction_ids)
  held = _claim_token()
  ledger_path = storage_ledger_path(services_root, storage_id)
  _through_store(services_root, storage_id, lambda call: _write_money_call(
    call, ledger_path=ledger_path, user_id=other_user_id, approval_id=approval_id, record=record,
    voted_by="human", signed_in=True, claim=held,
  ))
  return RecordedMoneyCall(
    storage_id=storage_id, user_id=other_user_id, approval_id=approval_id, claim=held,
    act=record.act, instructions=record.instructions,
  )


def record_web_decision(
  services_root: Path,
  storage_id: str,
  *,
  act: TradeAct = "place_order",
  instruction_ids: tuple[str, ...] = ("preview-1",),
  confirmation_id: str | None = None,
  signed_in: bool = True,
) -> RecordedWebDecision:
  """A person's web decision, recorded as the door records it; ``reference`` is its ``decision_reference``."""

  record = trade_record(act, instruction_ids)
  reference = _through_keeper(services_root, storage_id, lambda call: call("trade_decision.record", {
    "tenant_storage_id": storage_id,
    "user_id": storage_id,
    "decider_id": storage_id,
    "channel": "web",
    "confirmation_id": os.urandom(16).hex() if confirmation_id is None else confirmation_id,
    "record": record,
    "decider_signed_in": signed_in,
  }))
  return RecordedWebDecision(
    storage_id=storage_id, user_id=storage_id, reference=str(reference),
    act=record.act, instructions=record.instructions,
  )
