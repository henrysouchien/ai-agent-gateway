from __future__ import annotations

import asyncio
import copy
import logging
import multiprocessing
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec
from typing import Any

import json
import os
import socket
import struct

import pytest
from agent_workflow_contracts.ids import JobId

from agent_gateway.autonomous_approval_channel import (
  AutonomousApprovalChannelAuthority,
  AutonomousApprovalChannelProtocolError,
  AutonomousApprovalChannelStateError,
  AutonomousApprovalChannelTimeout,
  AutonomousApprovalChannelTransportError,
  AutonomousApprovalDecision,
  AutonomousCallAcknowledgement,
  adopt_inherited_autonomous_approval_channel,
  create_autonomous_approval_channel,
)
from agent_gateway import AgentRunner, EventLog, SessionContextBuilder, ToolDispatcher
from agent_gateway.admission import capture_job_context, root_context
from agent_gateway.agent_session_log import AgentSessionLog
from gateway_test_support.trade_decision_support import promote_money_call_action_grade
from agent_gateway.approval_policy import (
  ApprovalVote,
  RunContext,
  TradeInstruction,
  TradeRecord,
  approval_request_projection,
  build_approval_request,
)
from agent_gateway.money_confirmation import MoneyConfirmationRefused, require_recorded_trade
from gateway_test_support.approval_policy_test_support import launching_under
from agent_gateway.registry_scope import NoRegistryScope, RegistryScope
from agent_gateway.approval_route import ParentDelegatedApprovalRoute, child_approval_route
from agent_gateway.approval_store import ApprovalExecutableBindingError, SQLiteApprovalStore
from agent_gateway.autonomous_claim_broker import AutonomousClaimBroker
from agent_gateway.autonomous_launch_envelope import (
  sign_autonomous_launch_envelope,
  verify_autonomous_launch_envelope,
)
from agent_gateway.autonomous_runner import AutonomousRegistry, AutonomousTask
from agent_gateway.claim_signing_authority import GatewayClaimSigningAuthority
from agent_gateway.control_run_lifecycle import canonical_control_run_state
from agent_gateway.control_plane.autonomous_approval_delivery import (
  DecidedApprovalContinuation,
  admit_delegated_executable_capture,
  autonomous_decision_unavailable,
  autonomous_approval_delivery_context,
  create_delegated_autonomous_approval,
  claim_continued_executable_attempt,
  decided_approval_continuation,
  deliver_autonomous_approval_outbox,
  record_continued_executable_result,
)
from agent_gateway.autonomous_credential_handoff import claim_token_sha256
from gateway_test_support.money_call_claim_support import (
  RecordingRiskMcp,
  checkpoint_ledger,
  jsonable,
  declare_money_policy,
  scan_for_claim_token,
)
from agent_gateway.mcp_client import McpClientManager
from hank_model_transport.providers import ModelInfo, ModelProvider, StreamEvent
from agent_gateway.sub_agent import ApprovedCallRef
from agent_gateway.tool_dispatcher_approval_lifecycle import (
  ApprovalPark,
  ExecutableCapture,
  await_user_approval_via_pending_tools,
  run_approval_lifecycle,
)
from agent_gateway.tool_policy_registry import PreparedToolCall
from gateway_test_support.autonomous_launch_test_support import (
  _ordinary_session_authority,
  _workload,
)
from gateway_test_support.capability_execution_test_support import (
  stub_bound_capability_execution,
)
from gateway_test_support.host_policy import owner_session_host_policy  # noqa: F401


from control_plane.manifest_helpers import read_run_manifest, write_v6_manifest  # noqa: E402


_HEADER = struct.Struct("!I")


def _authority(
  *,
  task_id: str = "bg_7",
) -> AutonomousApprovalChannelAuthority:
  return AutonomousApprovalChannelAuthority(
    launch_nonce="a" * 32,
    task_id=task_id,
    control_run_id="run-7",
    session_id="bg_7",
    channel_id="b" * 64,
  )


def _decision(
  authority: AutonomousApprovalChannelAuthority,
  *,
  sequence: int = 1,
  approval_id: str = "approval-1",
  approved: bool = True,
) -> AutonomousApprovalDecision:
  return AutonomousApprovalDecision(
    authority=authority,
    delivery_sequence=sequence,
    approval_id=approval_id,
    tool_call_id=f"tool-{approval_id}",
    nonce=f"nonce-{approval_id}",
    approved=approved,
    decided_at_ns=1_900_000_000_000_000_000,
  )


def _canonical_frame(
  value: dict[str, object],
) -> bytes:
  body = json.dumps(
    value,
    sort_keys=True,
    separators=(",", ":"),
  ).encode("utf-8")
  return _HEADER.pack(len(body)) + body


def _raw_child(
  authority: AutonomousApprovalChannelAuthority,
):
  parent_sock, child_sock = socket.socketpair(
    socket.AF_UNIX,
    socket.SOCK_STREAM,
  )
  parent_sock.shutdown(socket.SHUT_RD)
  child_sock.shutdown(socket.SHUT_WR)
  child_fd = child_sock.detach()
  child = adopt_inherited_autonomous_approval_channel(
    child_fd,
    authority=authority,
    receive_timeout_seconds=0.2,
  )
  return parent_sock, child


def test_channel_delivers_exact_decision_and_exact_duplicate() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(
    authority=authority,
  )
  decision = _decision(authority)
  try:
    assert pair.parent.send(decision) is decision
    received = pair.child.receive()
    assert received.decision == decision
    assert received.duplicate is False

    assert pair.parent.send(decision) is decision
    duplicate = pair.child.receive()
    assert duplicate.decision is received.decision
    assert duplicate.duplicate is True
    pair.parent.require_sent(decision)
  finally:
    pair.close()


def test_channel_delivers_past_the_former_decision_quota_and_reports_it() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(
    authority=authority,
  )
  try:
    last = None
    for sequence in range(1, 258):
      last = _decision(
        authority,
        sequence=sequence,
        approval_id=f"approval-{sequence}",
      )
      pair.parent.send(last)
      assert pair.child.receive().decision == last
    assert last is not None
    assert pair.parent.decisions_sent == 257
    last_body = json.dumps(
      last.frame(),
      sort_keys=True,
      separators=(",", ":"),
      ensure_ascii=False,
    ).encode("utf-8")
    assert pair.parent.sent_frame_bytes(257) == len(last_body)
  finally:
    pair.close()


def test_channel_descriptors_are_noninheritable_and_one_way() -> None:
  pair = create_autonomous_approval_channel(
    authority=_authority(),
  )
  try:
    assert os.get_inheritable(pair.parent.fileno()) is False
    assert os.get_inheritable(pair.child.fileno()) is False
    duplicate_fd = os.dup(pair.child.fileno())
    child_probe = socket.socket(fileno=duplicate_fd)
    try:
      with pytest.raises(OSError):
        child_probe.send(b"forged-parent-frame")
    finally:
      child_probe.close()
  finally:
    pair.close()


def test_child_descriptor_transfer_preserves_inherited_connection() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(
    authority=authority,
  )
  inherited_child = None
  inherited_fd = pair.child.take_inherited_fd()
  try:
    assert pair.child.fileno() == -1
    inherited_child = adopt_inherited_autonomous_approval_channel(
      inherited_fd,
      authority=authority,
    )
    decision = _decision(authority)

    pair.parent.send(decision)

    assert inherited_child.receive().decision == decision
    with pytest.raises(
      AutonomousApprovalChannelStateError,
      match="unavailable",
    ):
      pair.child.take_inherited_fd()
  finally:
    if inherited_child is not None:
      inherited_child.close()
    else:
      os.close(inherited_fd)
    pair.close()


def test_parent_rejects_conflicting_reuse_and_fails_closed() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(
    authority=authority,
  )
  first = _decision(authority)
  conflict = AutonomousApprovalDecision(
    authority=authority,
    delivery_sequence=first.delivery_sequence,
    approval_id=first.approval_id,
    tool_call_id=first.tool_call_id,
    nonce=first.nonce,
    approved=False,
    decided_at_ns=first.decided_at_ns,
  )
  try:
    pair.parent.send(first)
    assert pair.child.receive().decision == first
    with pytest.raises(
      AutonomousApprovalChannelProtocolError,
      match="reused",
    ):
      pair.parent.send(conflict)
    assert pair.parent.fileno() == -1
  finally:
    pair.close()


def test_child_rejects_cross_run_frame() -> None:
  authority = _authority()
  parent_sock, child = _raw_child(authority)
  try:
    forged = _decision(_authority(task_id="bg_8")).frame()
    parent_sock.sendall(_canonical_frame(forged))
    with pytest.raises(
      AutonomousApprovalChannelProtocolError,
      match="changed admitted authority",
    ):
      child.receive()
    assert child.fileno() == -1
  finally:
    parent_sock.close()
    child.close()


def test_child_rejects_noncanonical_and_duplicate_key_json() -> None:
  authority = _authority()
  parent_sock, child = _raw_child(authority)
  try:
    canonical_body = json.dumps(
      _decision(authority).frame(),
      sort_keys=True,
      separators=(",", ":"),
    )
    body = (
      canonical_body[:-1]
      + ',"approved":true}'
    ).encode("utf-8")
    parent_sock.sendall(_HEADER.pack(len(body)) + body)
    with pytest.raises(
      AutonomousApprovalChannelProtocolError,
      match="malformed",
    ):
      child.receive()
  finally:
    parent_sock.close()
    child.close()


@pytest.mark.parametrize("body_length", [0])
def test_child_rejects_invalid_frame_length(
  body_length: int,
) -> None:
  authority = _authority()
  parent_sock, child = _raw_child(authority)
  try:
    parent_sock.sendall(_HEADER.pack(body_length))
    with pytest.raises(
      AutonomousApprovalChannelProtocolError,
      match="length",
    ):
      child.receive()
  finally:
    parent_sock.close()
    child.close()


def test_child_rejects_partial_frame_eof() -> None:
  authority = _authority()
  parent_sock, child = _raw_child(authority)
  parent_sock.sendall(_HEADER.pack(100) + b"{")
  parent_sock.close()
  try:
    with pytest.raises(
      AutonomousApprovalChannelTransportError,
      match="closed during frame body",
    ):
      child.receive()
  finally:
    child.close()


def test_child_receive_is_bounded_without_polling() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(
    authority=authority,
    receive_timeout_seconds=0.01,
  )
  try:
    with pytest.raises(AutonomousApprovalChannelTimeout):
      pair.child.receive()
    assert pair.child.fileno() == -1
  finally:
    pair.close()


def test_parent_send_fails_closed_on_child_backpressure() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(
    authority=authority,
    send_timeout_seconds=0.01,
  )
  probe = socket.socket(fileno=os.dup(pair.parent.fileno()))
  probe.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
  probe.close()
  timed_out = False
  try:
    for sequence in range(1, 257):
      decision = _decision(
        authority,
        sequence=sequence,
        approval_id=f"approval-{sequence}-" + ("x" * 400),
      )
      try:
        pair.parent.send(decision)
      except AutonomousApprovalChannelTimeout:
        timed_out = True
        break
    assert timed_out is True
    assert pair.parent.fileno() == -1
  finally:
    pair.close()


def _ack(
  authority: AutonomousApprovalChannelAuthority,
  *,
  call_seq: int = 1,
  recorded: bool = True,
  refusal: str | None = None,
) -> AutonomousCallAcknowledgement:
  return AutonomousCallAcknowledgement(
    authority=authority, call_seq=call_seq, recorded=recorded, refusal=refusal,
  )


def test_an_acknowledgement_is_its_own_frame_kind_with_its_own_exact_field_set() -> None:
  frame = _ack(_authority()).frame()

  assert set(frame) == {
    "kind", "version", "launch_nonce", "task_id", "control_run_id", "session_id",
    "channel_id", "call_seq", "recorded", "refusal",
  }
  assert frame["kind"] == "CALL_ACKNOWLEDGEMENT"
  assert not {"approval_id", "nonce", "delivery_sequence", "tool_call_id"} & set(frame)
  with pytest.raises(ValueError):
    _ack(_authority(), recorded=False, refusal=None)
  with pytest.raises(ValueError):
    _ack(_authority(), recorded=True, refusal="why")
  with pytest.raises(ValueError):
    _ack(_authority(), call_seq=0)


def test_an_acknowledgement_between_decisions_takes_no_number_from_their_sequence() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(authority=authority, receive_timeout_seconds=1)
  first, second = _decision(authority, sequence=1), _decision(authority, sequence=2, approval_id="approval-2")
  acknowledgement = _ack(authority, call_seq=7, recorded=False, refusal="intent_not_recorded")
  handed: list[AutonomousCallAcknowledgement] = []
  pair.child.bind_acknowledgement_handler(handed.append)
  try:
    pair.parent.send(first)
    assert pair.parent.send_call_acknowledgement(acknowledgement, timeout_seconds=1) is acknowledgement
    pair.parent.send(second)

    received_first = pair.child.receive()
    assert handed == []
    # The reader hands the acknowledgement, decoded, to its handler and goes on to the next decision.
    received_second = pair.child.receive()

    assert handed == [acknowledgement]
    assert (received_first.decision, received_first.duplicate) == (first, False)
    assert (received_second.decision, received_second.duplicate) == (second, False)
    # Neither the acknowledgement nor its send is a decision: nothing counted, nothing to replay.
    assert pair.parent.decisions_sent == 2
    pair.parent.send(first)
    assert pair.child.receive().duplicate is True
  finally:
    pair.close()


def test_an_acknowledgement_with_no_handler_bound_is_dropped_and_the_next_decision_is_delivered() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(authority=authority, receive_timeout_seconds=1)
  decision = _decision(authority)
  try:
    pair.parent.send_call_acknowledgement(_ack(authority, call_seq=99), timeout_seconds=1)
    pair.parent.send(decision)

    assert pair.child.receive().decision == decision
  finally:
    pair.close()


def test_an_acknowledgement_whose_authority_differs_from_the_channels_is_refused() -> None:
  authority = _authority()
  parent_sock, child = _raw_child(authority)
  try:
    parent_sock.sendall(_canonical_frame(_ack(_authority(task_id="bg_8")).frame()))
    with pytest.raises(AutonomousApprovalChannelProtocolError, match="changed admitted authority"):
      child.receive()
    assert child.fileno() == -1
  finally:
    parent_sock.close()
    child.close()


def test_the_parent_refuses_to_send_an_acknowledgement_of_another_authority() -> None:
  pair = create_autonomous_approval_channel(authority=_authority())
  try:
    with pytest.raises(AutonomousApprovalChannelProtocolError, match="changed admitted authority"):
      pair.parent.send_call_acknowledgement(_ack(_authority(task_id="bg_8")), timeout_seconds=1)
  finally:
    pair.close()


@pytest.mark.parametrize(("frame_change", "message"), [
  ({"kind": "SOMETHING_ELSE"}, "closed contract"),
  ({"unexpected": True}, "acknowledgement violates its closed contract"),
  ({"version": 2}, "acknowledgement violates its closed contract"),
])
def test_an_unknown_kind_or_a_malformed_acknowledgement_is_still_a_protocol_error(
  frame_change: dict[str, object], message: str,
) -> None:
  authority = _authority()
  parent_sock, child = _raw_child(authority)
  try:
    parent_sock.sendall(_canonical_frame({**_ack(authority).frame(), **frame_change}))
    with pytest.raises(AutonomousApprovalChannelProtocolError, match=message):
      child.receive()
  finally:
    parent_sock.close()
    child.close()


def test_a_decision_frame_is_unchanged_by_the_acknowledgement_kind() -> None:
  """An acknowledgement-shaped frame under the decision kind is a decision frame that violates the decision's field set."""
  authority = _authority()
  parent_sock, child = _raw_child(authority)
  try:
    parent_sock.sendall(_canonical_frame({**_ack(authority).frame(), "kind": "APPROVAL_DECISION"}))
    with pytest.raises(AutonomousApprovalChannelProtocolError, match="closed contract"):
      child.receive()
  finally:
    parent_sock.close()
    child.close()


def test_the_parents_acknowledgement_send_is_bounded_by_its_own_timeout() -> None:
  authority = _authority()
  pair = create_autonomous_approval_channel(authority=authority)
  try:
    for call_seq in range(1, 200_000):
      try:
        pair.parent.send_call_acknowledgement(_ack(authority, call_seq=call_seq), timeout_seconds=0.01)
      except AutonomousApprovalChannelTimeout:
        break
    else:
      pytest.fail("the child never read and no send was bounded")
    assert pair.parent.fileno() == -1
  finally:
    pair.close()


_CONTINUATION_SECRET = "detached-approval-tests-signing-key-at-least-32-bytes"


class _ContinuationProvider(ModelProvider):
  name = "anthropic"

  def __init__(self) -> None:
    self.requests: list[dict[str, Any]] = []

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    return True

  def create_client(self, config: dict[str, Any], *, timeout: float | None = None) -> object:
    return object()

  async def close_client(self, client: Any, timeout: float = 2.0) -> None:
    return None

  def get_model_info(self, model: str) -> ModelInfo:
    return ModelInfo(id=model, provider=self.name, max_output_tokens=16_384)

  def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
    return dict(kwargs)

  async def stream(self, client: Any, params: dict[str, Any]):
    self.requests.append(json.loads(json.dumps(params, default=str)))
    restored_note = any(
      block.get("type") == "tool_result" and block.get("tool_use_id") == "call-before"
      for message in params.get("messages", [])
      if isinstance(message.get("content"), list)
      for block in message["content"]
    )
    if not restored_note:
      # Without the restored transcript the model re-requests the completed
      # effect, which the dispatcher test double refuses to run twice.
      yield StreamEvent(type="tool_use_start", tool_id="call-replayed", tool_name="record_note")
      yield StreamEvent(
        type="tool_use_end", tool_id="call-replayed", tool_name="record_note", tool_input={},
        raw_block={"type": "tool_use", "id": "call-replayed", "name": "record_note", "input": {}},
      )
      yield StreamEvent(type="message_end", stop_reason="tool_use")
      return
    yield StreamEvent(type="text_delta", text="Original order decision handled.")
    yield StreamEvent(
      type="text_end",
      raw_block={"type": "text", "text": "Original order decision handled."},
    )
    yield StreamEvent(type="message_end", stop_reason="end_turn")


# What each money fixture param parks: the tool and, for a cancel, its instruction's expiry.
_PARKED_TOOLS: dict[str, tuple[str, str | None]] = {
  "money_call": ("execute_trade", None),
  "cancel_call": ("cancel_order", "2099-01-01T00:00:00Z"),
  "lapsed_cancel_call": ("cancel_order", "2020-01-01T00:00:00Z"),
}
_MONEY_PARAMS = frozenset(_PARKED_TOOLS)
_CANCEL_INSTRUCTION_ID = "11111111-1111-4111-8111-111111111111"


def _child_trade_record(tool_name: str, expires_at: str | None) -> TradeRecord | None:
  """What a child's ask records for a money call, as the real ask builds it from Risk's reply."""
  if tool_name == "execute_trade":
    return TradeRecord(act="place_order", instructions=(TradeInstruction(
      instruction_id="p1", instruction_sha256="a" * 64,
      disclosure_version="2026-08-01", disclosure_sha256="d" * 64,
    ),))
  if tool_name == "cancel_order":
    return TradeRecord(act="cancel_order", instructions=(TradeInstruction(
      instruction_id=_CANCEL_INSTRUCTION_ID, instruction_sha256="b" * 64,
      expires_at=expires_at,
    ),))
  return None


def _park_approval_process(
  connection: Any, session_authority: Any, log_path: str, root: str, capability_bind: dict[str, Any] | None,
  tool_name: str = "native_write", expires_at: str | None = None, capture_job_id: str = "bg_7",
) -> None:
  """Run the real delegated lifecycle in a disposable OS process, without a voter."""
  async def scenario() -> None:
    session = session_authority.to_gateway_session()
    journal = AgentSessionLog(path=Path(log_path))
    session.agent_session_log = journal
    # A completed effect before the money-boundary call must never be replayed.
    Path(root, "preceding-effect.txt").write_text("completed once\n", encoding="utf-8")
    await journal.append({"type": "user_message", "content": "Record the note, then place the order."})
    await journal.append({
      "type": "assistant_message",
      "content_blocks": [{
        "type": "tool_use", "id": "call-before", "name": "record_note", "input": {},
      }],
      "stop_reason": "tool_use",
    })
    await journal.append({
      "type": "tool_call_complete", "tool_call_id": "call-before",
      "tool_name": "record_note", "result": {"note": "completed once"},
      "error": None, "is_error": False,
      "final_tool_result_blocks": [{
        "type": "tool_result", "tool_use_id": "call-before",
        "content": '{"note":"completed once"}',
      }],
    })
    await journal.append({
      "type": "assistant_message",
      "content_blocks": [{
        "type": "tool_use", "id": "call-original", "name": tool_name,
        # The journal is a public projection, not an executable operand source.
        "input": {"units": 999, "account": "[redacted]"},
      }],
      "stop_reason": "tool_use",
    })
    await journal.append({
      "type": "tool_call_start", "tool_call_id": "call-original",
      "tool_name": tool_name, "tool_input": {"units": 999, "account": "[redacted]"},
    })

    async def capture(payload: dict[str, Any]) -> None:
      connection.send(("capture", payload))
      assert connection.recv() == "captured"

    def publish(event: dict[str, Any]) -> None:
      connection.send(("ask", event))
      assert connection.recv() == "persisted"

    async def ask(request: Any, decision: Any, **kwargs: Any) -> dict[str, Any]:
      return await await_user_approval_via_pending_tools(
        session=session, append_event_fn=publish,
        request=request, decision=decision, log=logging.getLogger(__name__), **kwargs,
      )

    pair = create_autonomous_approval_channel(authority=_authority())
    try:
      route: Any = ParentDelegatedApprovalRoute(pair.child, session, private_capture_writer=capture)
      if capture_job_id != "bg_7":
        route = child_approval_route(route)
      original = PreparedToolCall(
        {"units": 7, "account": "private-original-account"},
        exact_backend="original-order-backend",
      )
      try:
        await run_approval_lifecycle(
          route=route, session=session, producer_session=session,
          executable_capture=ExecutableCapture(
            prepared_call=original,
            dispatch_context={
              "registry_scope": {"scope_type": "run", "scope_id": "run-7", "store_dir": root},
              "call_index": 7,
              "advertised_tool_names": None,
              "skill_run_id": None,
              "step_id": None,
              "workspace_dir": None,
              "batch_id": None,
              "capture_readable_resource_snapshot": False,
              "allow_uncertain_mcp_replay": False,
            },
            job_id=capture_job_id, tenant_storage_id="42",
            credential_generation_ref=None, root_turn=None,
          ),
          tool_call_id="call-original", tool_name=tool_name,
          tool_input=original.materialize_input(), qualifier="", reason="Place the order",
          allow_persistent=False,
          trade_record=_child_trade_record(tool_name, expires_at),
          resolve_run_context_fn=lambda: RunContext(
            registry_scope=RegistryScope("run", "run-7", root),
            user_id="42", request_id="run-7", session_id="bg_7",
            profile="analyst", channel="cli", decider_role="owner",
          ),
          current_skill_admission_fn=lambda: None,
          redact_for_approval_request_fn=lambda *_args: (
            {"units": 7, "account": "[redacted]"}, "original-args-hash",
          ),
          resolve_tool_class_fn=lambda _name: "irreversible",
          await_user_approval_via_pending_tools_fn=ask,
        )
      except ApprovalPark as park:
        # A park from before parks recorded their bind has no such key at all.
        await journal.append({
          "type": "stream_complete", "terminal_disposition": "awaiting_approval",
          "job_id": park.job_id, "approval_id": park.approval_id,
          "original_tool_call_id": park.original_tool_call_id,
          **({} if capability_bind is None else {"capability_bind": capability_bind}),
        })
        connection.send(("parked", {
          "job_id": park.job_id, "tool_call_id": park.original_tool_call_id,
          "approval_id": park.approval_id, "nonce": park.nonce,
          "pending_tools": session.pending_tools, "approval_queues": session.approval_queues,
        }))
      else:
        raise AssertionError("The human ask returned without parking or a decision")
    finally:
      pair.close()
      connection.close()

  # The child binds its launch record; this process stands in for it.
  with launching_under("approve_all"):
    asyncio.run(scenario())


def _receive_process_message(connection: Any) -> tuple[str, dict[str, Any]]:
  assert connection.poll(10), "Delegated approval process did not publish its next lifecycle event"
  return connection.recv()


@pytest.fixture
def parked_detached_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
  """Durable request and original operands left behind by an exited process."""
  param = getattr(request, "param", None)
  if param in _MONEY_PARAMS:
    # The parent records the request under its own declaration of the money tool.
    declare_money_policy(request.getfixturevalue("owner_session_host_policy"))
  import sys
  tests_dir = str(Path(__file__).resolve().parent)
  pkg_dir = str(Path(__file__).resolve().parents[1])
  monkeypatch.syspath_prepend(pkg_dir)
  monkeypatch.syspath_prepend(tests_dir)
  monkeypatch.setitem(sys.modules, "test_autonomous_approval_channel", sys.modules[__name__])
  monkeypatch.setattr(_park_approval_process, "__module__", "test_autonomous_approval_channel")
  provider = _ContinuationProvider()
  execution = stub_bound_capability_execution(
    provider=provider, model="claude-test", effort="none",
    run_mode="autonomous", credential_ref="autonomous-service:test-handle",
  )
  authority = _ordinary_session_authority(bind=execution.bind)
  authority = replace(authority, ordinary_authority=replace(
    authority.ordinary_authority,
    created_at=int(time.time()) - 1, expires_at=int(time.time()) + 600,
  ))
  workload = _workload()
  assert workload.session_log_authority is not None
  workload = replace(workload, session_log_authority=replace(
    workload.session_log_authority, base_path=str(tmp_path / "sessions"),
  ))
  assert workload.session_log_authority is not None
  # Use the journal path the authenticated launch's own layout resolves.
  from agent_gateway.agent_session_log_records import AgentSessionRef, resolve_agent_session_id
  from hank_model_transport.openai_history_fence import scope_provider_session_id
  agent_id = scope_provider_session_id(
    workload.profile, provider=execution.bind.provider, durable=True, openai_epoch=None,
  )
  journal_path = AgentSessionLog.path_for_session(
    workload.session_log_authority.base_path,
    AgentSessionRef(
      user_id="42", agent_id=agent_id,
      agent_session_id=resolve_agent_session_id("42", agent_id),
    ),
  )
  write_v6_manifest(
    tmp_path, "bg_7", control_run_id="run-7", user_id="42", owner_user_id="42",
    mode="once", skill=None, channel="cli", capability_bind=execution.bind.to_json(),
  )
  registry = AutonomousRegistry(
    api_dir=Path(__file__).resolve().parents[3] / "api",
    log_dir=tmp_path, approval_store=SQLiteApprovalStore(tmp_path / "approvals.sqlite3"),
  )
  source = registry._tasks["bg_7"]
  raw = sign_autonomous_launch_envelope(
    _CONTINUATION_SECRET, task_id=source.task_id, control_run_id=source.control_run_id,
    owner_user_id="42", channel_id=source.channel_id, bind=execution.bind,
    workload=workload, session_authority=authority, control_authority=source.control_authority,
  )
  envelope = verify_autonomous_launch_envelope(_CONTINUATION_SECRET, raw)
  broker = AutonomousClaimBroker(GatewayClaimSigningAuthority(_CONTINUATION_SECRET), raw)
  pair = create_autonomous_approval_channel(authority=AutonomousApprovalChannelAuthority(
    launch_nonce=envelope.nonce, task_id=source.task_id,
    control_run_id=source.control_run_id, session_id=source.session_id,
    channel_id=source.channel_id,
  ))
  source.claim_broker = broker
  source.approval_channel = pair.parent
  setattr(source, "event_channel", SimpleNamespace(channel_id=source.channel_id))
  source.launch_nonce = envelope.nonce
  context = multiprocessing.get_context("spawn")
  parent_connection, child_connection = context.Pipe()
  process = context.Process(
    target=_park_approval_process,
    args=(
      child_connection, authority, str(journal_path), str(tmp_path),
      None if getattr(request, "param", None) == "pre_revision_park" else execution.bind.to_json(),
      *_PARKED_TOOLS.get(str(param), ("native_write", None)),
      "child-task-1" if param == "child_job" else "bg_7",
    ),
  )
  process.start()
  child_connection.close()

  async def persist_ask() -> dict[str, Any]:
    kind, private = await asyncio.to_thread(_receive_process_message, parent_connection)
    assert kind == "capture"
    capture = admit_delegated_executable_capture(source, private)
    parent_connection.send("captured")
    kind, event = await asyncio.to_thread(_receive_process_message, parent_connection)
    assert kind == "ask"
    assert "private-original-account" not in json.dumps(event)
    request = await create_delegated_autonomous_approval(
      store=registry._approval_store, policy=None, record=source,
      event=event, private_executable_capture=capture,
    )
    assert request.state == "pending_user"
    parent_connection.send("persisted")
    kind, parked = await asyncio.to_thread(_receive_process_message, parent_connection)
    assert kind == "parked"
    return parked

  try:
    parked = asyncio.run(persist_ask())
    process.join(timeout=10)
    assert process.exitcode == 0
    assert not process.is_alive()
    # Closed transports are intentionally retained: a continuation may not use them.
    pair.close()
    source.event_channel = None
    source.state = "completed"
    source.exit_code = process.exitcode
    source.event_channel_projected_events = [{
      "type": "stream_complete", "terminal_disposition": "awaiting_approval",
    }]
    assert registry._apply_terminal_event_state(source)
    yield SimpleNamespace(
      registry=registry, source=source, store=registry._approval_store,
      parked=parked, execution=execution, provider=provider,
      envelope=envelope, journal_path=journal_path, root=tmp_path,
      process_exitcode=process.exitcode,
    )
  finally:
    if process.is_alive():
      process.terminate()
      process.join(timeout=10)
    process.close()
    parent_connection.close()
    pair.close()
    broker.close()


_JOB_ID = JobId("job_" + "0123456789abcdef" * 2)


@pytest.mark.parametrize("job_id", [None, _JOB_ID])
def test_an_executable_capture_binds_the_job_its_run_executes_as(
  tmp_path: Path,
  job_id: JobId | None,
) -> None:
  """The parked row's ``job_id`` is the job the signed launch names, else the task."""
  execution = stub_bound_capability_execution(
    provider=_ContinuationProvider(), model="claude-test", effort="none",
    run_mode="autonomous", credential_ref="autonomous-service:test-handle",
  )
  authority = _ordinary_session_authority(bind=execution.bind)
  authority = replace(authority, ordinary_authority=replace(
    authority.ordinary_authority,
    created_at=int(time.time()) - 1, expires_at=int(time.time()) + 600,
  ))
  write_v6_manifest(
    tmp_path, "bg_7", control_run_id="run-7", user_id="42", owner_user_id="42",
    mode="once", skill=None, channel="cli", capability_bind=execution.bind.to_json(),
  )
  registry = AutonomousRegistry(
    api_dir=Path(__file__).resolve().parents[3] / "api", log_dir=tmp_path,
  )
  source = registry._tasks["bg_7"]
  raw = sign_autonomous_launch_envelope(
    _CONTINUATION_SECRET, task_id=source.task_id, control_run_id=source.control_run_id,
    owner_user_id="42", channel_id=source.channel_id, bind=execution.bind,
    workload=_workload(), session_authority=authority,
    control_authority=source.control_authority, job_id=job_id,
  )
  envelope = verify_autonomous_launch_envelope(_CONTINUATION_SECRET, raw)
  broker = AutonomousClaimBroker(GatewayClaimSigningAuthority(_CONTINUATION_SECRET), raw)
  pair = create_autonomous_approval_channel(authority=AutonomousApprovalChannelAuthority(
    launch_nonce=envelope.nonce, task_id=source.task_id,
    control_run_id=source.control_run_id, session_id=source.session_id,
    channel_id=source.channel_id,
  ))
  try:
    source.claim_broker = broker
    source.approval_channel = pair.parent
    setattr(source, "event_channel", SimpleNamespace(channel_id=source.channel_id))
    expected, other = ("bg_7", _JOB_ID) if job_id is None else (_JOB_ID, "bg_7")

    def private(job: str) -> dict[str, Any]:
      return {
        "approval_id": "approval-1", "tool_call_id": "call-original", "nonce": "nonce-1",
        "tool_name": "native_write", "job_id": job, "tenant_storage_id": "42",
        "prepared_input": {"units": 7}, "exact_backend": "original-order-backend",
        "dispatch_context": {"call_index": 7},
      }

    assert admit_delegated_executable_capture(source, private(expected)).job_id == expected
    child_capture = admit_delegated_executable_capture(
      source, {**private("child-task-1"), "owner_job_id": expected},
    )
    assert child_capture.job_id == "child-task-1"
    assert child_capture.owner_job_id == expected
    with pytest.raises(ApprovalExecutableBindingError, match="call_identity_mismatch"):
      admit_delegated_executable_capture(source, private(other))
    with pytest.raises(ApprovalExecutableBindingError, match="call_identity_mismatch"):
      admit_delegated_executable_capture(
        source, {**private("child-task-1"), "owner_job_id": other},
      )
  finally:
    pair.close()
    broker.close()


def test_in_process_child_of_a_detached_run_parks_with_a_capture_for_its_own_job(
  tmp_path: Path,
) -> None:
  """An in-process child of a detached run captures its own job under the run's owner_job_id and parks."""
  captures: list[dict[str, Any]] = []
  asks: list[Any] = []

  async def capture(payload: dict[str, Any]) -> None:
    captures.append(payload)

  async def ask(request: Any, decision: Any, **kwargs: Any) -> dict[str, Any]:
    asks.append(kwargs.get("park"))
    return {"approved": True, "approval_id": request.approval_id}

  async def scenario() -> dict[str, Any]:
    execution = stub_bound_capability_execution(
      provider=_ContinuationProvider(), model="claude-test", effort="none",
      run_mode="autonomous", credential_ref="autonomous-service:test-handle",
    )
    session = _ordinary_session_authority(bind=execution.bind).to_gateway_session()
    session.agent_session_log = AgentSessionLog(path=tmp_path / "journal.jsonl")
    pair = create_autonomous_approval_channel(authority=_authority())
    try:
      run_route = ParentDelegatedApprovalRoute(
        pair.child, session, private_capture_writer=capture,
      )
      child_route = child_approval_route(run_route)
      original = PreparedToolCall({"code": "print(1)"})
      return await run_approval_lifecycle(
        route=child_route, session=session, producer_session=session,
        executable_capture=ExecutableCapture(
          prepared_call=original,
          dispatch_context={
            "registry_scope": {"scope_type": "none"},
            "call_index": 0,
            "advertised_tool_names": None,
            "skill_run_id": None,
            "step_id": None,
            "workspace_dir": None,
            "batch_id": None,
            "capture_readable_resource_snapshot": False,
            "allow_uncertain_mcp_replay": False,
          },
          job_id="child-task-1", tenant_storage_id="42",
          credential_generation_ref=None, root_turn=None,
        ),
        tool_call_id="call-child", tool_name="execute_trade",
        tool_input=original.materialize_input(), qualifier="", reason="Run code",
        allow_persistent=False,
        resolve_run_context_fn=lambda: RunContext(
          registry_scope=NoRegistryScope(),
          user_id="42", request_id="run-7", session_id="bg_7",
          profile="analyst", channel="cli", decider_role="owner",
        ),
        current_skill_admission_fn=lambda: None,
        redact_for_approval_request_fn=lambda *_args: ({"code": "print(1)"}, "args-hash"),
        resolve_tool_class_fn=lambda _name: "irreversible",
        await_user_approval_via_pending_tools_fn=ask,
      )
    finally:
      pair.close()

  with launching_under("approve_all"):
    lifecycle = asyncio.run(scenario())

  assert lifecycle["approved"] is True
  assert len(captures) == 1
  [captured] = captures
  assert captured["job_id"] == "child-task-1"
  assert captured["owner_job_id"] == "bg_7"
  assert len(asks) == 1
  [park] = asks
  assert isinstance(park, ApprovalPark)
  assert park.job_id == "child-task-1"
  assert park.approval_id == captured["approval_id"]
  assert park.original_tool_call_id == captured["tool_call_id"] == "call-child"
  assert park.nonce == captured["nonce"]


def test_human_ask_parks_with_durable_binding_and_releases_original_process(
  parked_detached_approval: Any,
) -> None:
  parked = parked_detached_approval

  async def scenario() -> None:
    request = await parked.store.get(parked.parked["approval_id"])
    assert request is not None and request.state == "pending_user"
    binding, _ = await SQLiteApprovalStore(parked.store.path)._read_executable_binding_for_executor(approval_id=parked.parked["approval_id"], job_id="bg_7", tool_call_id="call-original", nonce=parked.parked["nonce"],
    tenant_storage_id="42",)
    assert binding.prepared_input == {"units": 7, "account": "private-original-account"}
    assert binding.exact_backend == "original-order-backend"
    assert binding.dispatch_context == {
      "registry_scope": {"scope_type": "run", "scope_id": "run-7", "store_dir": str(parked.root)},
      "call_index": 7,
      "advertised_tool_names": None,
      "skill_run_id": None,
      "step_id": None,
      "workspace_dir": None,
      "batch_id": None,
      "capture_readable_resource_snapshot": False,
      "allow_uncertain_mcp_replay": False,
    }
    assert parked.parked["pending_tools"] == parked.parked["approval_queues"] == {}
    assert parked.process_exitcode == 0
    assert parked.source.approval_channel.fileno() == -1
    assert parked.source.state == "awaiting_approval"
    assert parked.source.completed_at is None
    assert not parked.registry._is_active_process_state(parked.source)
    assert autonomous_decision_unavailable(parked.source) is None
    # The ledger's location is never handed to the contained child.
    assert parked.source.approval_continuation == {
      "approval_id": request.approval_id, "job_id": "bg_7", "owner_job_id": "bg_7",
      "tool_call_id": "call-original", "nonce": parked.parked["nonce"],
      "tenant_storage_id": "42",
      "session_log_path": str(parked.journal_path), "pack_cursor": None,
    }
    # The control plane represents a parked run as the approval wait.
    assert canonical_control_run_state(parked.source.state) == "approval_pending"
    assert parked.registry._write_task_manifest(parked.source, checked=True)
    persisted = read_run_manifest(parked.root, "bg_7")
    assert persisted["state"] == "awaiting_approval"
    assert persisted["completed_at"] is None
    assert persisted["approval_continuation"] == parked.source.approval_continuation
    recovered = AutonomousRegistry(
      api_dir=parked.registry._api_dir, log_dir=parked.root,
      approval_store=SQLiteApprovalStore(parked.store.path),
    )._tasks["bg_7"]
    assert recovered.state == "awaiting_approval"
    assert recovered.approval_continuation == parked.source.approval_continuation
    assert recovered.approval_channel is None
    assert not parked.registry._is_active_process_state(recovered)

  asyncio.run(scenario())


@pytest.mark.parametrize(
  "parked_detached_approval", ["recorded_bind", "pre_revision_park"], indirect=True,
)
@pytest.mark.parametrize("approved", [True, False], ids=["approve", "deny"])
def test_detached_decision_resumes_captured_call_without_replaying_preceding_effects(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  approved: bool,
) -> None:
  parked = parked_detached_approval

  async def scenario() -> None:
    request = await parked.store.get(parked.parked["approval_id"])
    assert request is not None
    # The owner's vote as a fresh web sign-in casts it: the one decision an order executes on.
    await parked.store.record_vote(request.approval_id, ApprovalVote(
      vote_id="owner-decision", approval_id=request.approval_id, decider_id="42",
      decider_role="owner", decision="approved" if approved else "denied",
      decision_reason=None, decided_at=datetime.now(UTC),
      caller_kind="human", decider_signed_in=True,
    ))
    if approved:
      promote_money_call_action_grade(parked.store.path, request.approval_id)
    # The parent alone reads its ledger and signs the decided call into the launch.
    binding, decision = await parked.store._read_executable_binding_for_executor(approval_id=parked.parked["approval_id"], job_id="bg_7", tool_call_id="call-original", nonce=parked.parked["nonce"],
    tenant_storage_id="42",)
    decided = decided_approval_continuation(
      parked=parked.source.approval_continuation,
      binding=binding, decision=decision,
    )
    assert isinstance(decided, DecidedApprovalContinuation)
    signed, claim_token = decided.signed, decided.claim_token
    assert signed["decision"] == ("approved" if approved else "denied")
    assert signed["prepared_input"] == {"units": 7, "account": "private-original-account"}
    assert signed["exact_backend"] == "original-order-backend"
    assert signed["session_log_path"] == str(parked.journal_path)
    if approved:
      # Signing claims nothing: the launch commits the one attempt itself, and a
      # second claim is then refused.
      assert await parked.store._read_completed_executable_result_for_executor(
        binding=binding,
      ) is None
      await claim_continued_executable_attempt(
        store=parked.store, continuation=signed, claim_token=claim_token,
      )
      with pytest.raises(ApprovalExecutableBindingError) as refused:
        await claim_continued_executable_attempt(
          store=parked.store, continuation=signed, claim_token=claim_token,
        )
      assert refused.value.code == "execution_outcome_unknown"
    else:
      assert signed["claim_token_sha256"] is None
      assert claim_token is None
    resumed_session = parked.envelope.session_authority.to_gateway_session()
    resumed_channel = create_autonomous_approval_channel(authority=_authority())
    returned: list[dict[str, Any]] = []

    async def return_result(payload: dict[str, Any]) -> None:
      returned.append(copy.deepcopy(payload))

    # The contained successor holds no ledger: only its private capture writer.
    resumed_session.approval_route = ParentDelegatedApprovalRoute(
      resumed_channel.child, resumed_session, private_capture_writer=return_result,
    )
    resumed_channel.close()
    capture_job_context(resumed_session, replace(
      root_context(resumed_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None),
      job_id="bg_7",
    ))
    executions: list[dict[str, Any]] = []
    replays: list[dict[str, Any]] = []

    async def execute_original(tool_input: dict[str, Any], *, tool_ctx: Any, **_kwargs: Any):
      assert tool_ctx.registry_scope == RegistryScope("run", "run-7", str(parked.root))
      executions.append(dict(tool_input))
      units = tool_input["units"]
      (parked.root / "order-effect.txt").write_text(str(units), encoding="utf-8")
      return {"executed_units": units}, None

    async def reject_preceding_replay(tool_input: dict[str, Any], **_kwargs: Any):
      replays.append(dict(tool_input))
      raise AssertionError("The completed preceding effect was replayed")

    events = EventLog()
    dispatcher = ToolDispatcher(
      capability_bind=parked.execution.bind, mcp_client=McpClientManager(config_path=None),
      local_tool_handlers={"native_write": execute_original, "record_note": reject_preceding_replay},
      needs_approval=lambda *_args: True, session=resumed_session, role="owner",
      approval_route=resumed_session.approval_route,
      run_context=RunContext(
        registry_scope=RegistryScope("run", "run-successor", str(parked.root / "successor")),
        user_id="42", request_id="run-successor",
      ),
    )
    assert dispatcher._approval_store is None
    runner = AgentRunner(
      capability_execution=parked.execution, dispatcher=dispatcher, event_log=events,
      session_id="bg_successor", user_id="42", billing_mode="byok", rate_table_version="unknown",
    )
    runner.bind_resume_approved_call(
      ApprovedCallRef(parked.parked["approval_id"], "bg_7", "call-original", parked.parked["nonce"]),
      dispatcher.parent_decided_executor(signed, claim_token=claim_token),
    )
    messages = await SessionContextBuilder(
      agent_session_log=AgentSessionLog(path=parked.journal_path),
    ).build()
    try:
      await runner.run(messages=messages)
      # A lost transcript would make the model re-request the completed record_note.
      assert replays == []
      assert len(parked.provider.requests) == 1
      sent = parked.provider.requests[0]["messages"]
      results = [
        block for message in sent if isinstance(message.get("content"), list)
        for block in message["content"]
        if block.get("type") == "tool_result" and block.get("tool_use_id") == "call-original"
      ]
      assert len(results) == 1
      if approved:
        assert executions == [{"units": 7, "account": "private-original-account"}]
        assert (parked.root / "order-effect.txt").read_text(encoding="utf-8") == "7"
        assert "executed_units" in json.dumps(results[0])
        assert not results[0].get("is_error", False)
        assert len(returned) == 1
        completed = returned[0]["completed_executable_result"]
        assert completed["approval_id"] == request.approval_id
        successor = SimpleNamespace(
          launch_approval_continuation=signed, launch_approval_claim_token=claim_token,
        )
        forged = {**completed, "nonce": "another-nonce"}
        with pytest.raises(ApprovalExecutableBindingError):
          await record_continued_executable_result(
            store=parked.store, record=successor, completed=forged,  # type: ignore[arg-type]
          )
        await record_continued_executable_result(
          store=parked.store, record=successor, completed=completed,  # type: ignore[arg-type]
        )
        # The parent's ledger now holds the exact result, so a delivery retry
        # reports it rather than relaunching or executing twice.
        assert await parked.store._read_completed_executable_result_for_executor(
          binding=binding,
        ) == ({"executed_units": 7}, None)
        duplicate = await parked.registry.continue_approval(
          approval_id=request.approval_id, tenant_storage_id="42",
        )
        assert duplicate is not None and duplicate.status == "already_delivered"
        assert len(executions) == 1
      else:
        assert executions == []
        assert returned == []
        assert not (parked.root / "order-effect.txt").exists()
        assert results[0]["is_error"] is True
        assert "user_denied" in json.dumps(results[0])
      assert (parked.root / "preceding-effect.txt").read_text(encoding="utf-8") == "completed once\n"
      assert any(
        entry.event.get("type") == "stream_complete"
        and entry.event.get("terminal_disposition") == "completed"
        for entry in events.entries
      )
      assert parked.source.approval_channel.fileno() == -1
    finally:
      resumed_channel.close()

  asyncio.run(scenario())


@pytest.mark.parametrize("approved", [True, False], ids=["approve", "deny"])
def test_signed_continuation_round_trip_authenticates_decided_call_and_journal(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  approved: bool,
) -> None:
  parked = parked_detached_approval
  envelope = parked.envelope

  async def decided() -> dict[str, Any]:
    await _decide_original(parked, approved=approved)
    binding, decision = await parked.store._read_executable_binding_for_executor(approval_id=parked.parked["approval_id"], job_id="bg_7", tool_call_id="call-original", nonce=parked.parked["nonce"],
    tenant_storage_id="42",)
    decided = decided_approval_continuation(
      parked=parked.source.approval_continuation,
      binding=binding, decision=decision,
    )
    assert isinstance(decided, DecidedApprovalContinuation)
    # The signed launch holds the claim's digest and never the token itself.
    assert "claim_token" not in decided.signed
    if decided.claim_token is not None:
      assert decided.claim_token not in json.dumps(decided.signed)
    signed = decided.signed
    return signed

  continuation = asyncio.run(decided())
  raw = sign_autonomous_launch_envelope(
    _CONTINUATION_SECRET, task_id="bg_successor", control_run_id="run-successor",
    owner_user_id="42", channel_id=envelope.channel_id, bind=envelope.bind,
    workload=replace(envelope.workload, approval_continuation=continuation),
    session_authority=replace(envelope.session_authority, ordinary_authority=replace(
      envelope.session_authority.ordinary_authority, session_id="bg_successor",
    )),
    control_authority=envelope.control_authority,
  )
  verified = verify_autonomous_launch_envelope(_CONTINUATION_SECRET, raw)
  assert verified.workload.approval_continuation == continuation
  assert "approval_store_path" not in continuation
  for field, forged in (
    ("job_id", "another-job"), ("tool_call_id", "another-call"),
    ("decision", "denied" if approved else "approved"),
    ("prepared_input", {"units": 9999, "account": "forged"}),
    ("session_log_path", str(parked.root / "another-session.jsonl")),
  ):
    payload = json.loads(raw)
    payload["workload"]["approval_continuation"][field] = forged
    with pytest.raises(ValueError, match="signature is invalid"):
      verify_autonomous_launch_envelope(
        _CONTINUATION_SECRET,
        json.dumps(payload, separators=(",", ":"), sort_keys=True),
      )


def test_pre_pin_park_is_refused_by_name_and_stays_awaiting_approval(
  parked_detached_approval: Any,
  caplog: pytest.LogCaptureFixture,
) -> None:
  """A park from before the approval-settings pin cannot continue; the approver is told why."""
  parked = parked_detached_approval
  assert parked.source.launch_approval_settings is None

  async def scenario() -> None:
    store = parked.store
    parked.registry._claim_signing_authority = GatewayClaimSigningAuthority(
      _CONTINUATION_SECRET,
    )
    parked.registry._approval_store = store
    await store.record_vote_with_autonomous_delivery(
      parked.parked["approval_id"],
      ApprovalVote(
        vote_id="owner-decision", approval_id=parked.parked["approval_id"],
        decider_id="42", decider_role="owner",
        decision="approved", decision_reason="Reviewed original call",
        decided_at=datetime.now(UTC),
        caller_kind="human", decider_signed_in=True,
      ),
      delivery=autonomous_approval_delivery_context(
        parked.source, tool_call_id="call-original", nonce=parked.parked["nonce"],
      ),
    )
    promote_money_call_action_grade(store.path, parked.parked["approval_id"])
    with caplog.at_level("ERROR", logger="agent_gateway.autonomous_runner"):
      outcome = await parked.registry.continue_approval(
        approval_id=parked.parked["approval_id"], tenant_storage_id="42",
      )

    assert outcome is not None
    assert outcome.status == "not_restorable"
    assert outcome.detail is not None
    assert parked.source.control_run_id in outcome.detail
    assert "predates the approval-settings pin" in outcome.detail
    assert "Re-run it from the start" in outcome.detail
    assert outcome.detail in caplog.text
    assert parked.source.state == "awaiting_approval"
    assert parked.source.resumed_as == []

  asyncio.run(scenario())


@pytest.mark.parametrize("approved", [True, False], ids=["approve", "deny"])
def test_outbox_continuation_waits_for_original_reaper_and_launches_once(
  parked_detached_approval: Any,
  monkeypatch: pytest.MonkeyPatch,
  approved: bool,
) -> None:
  parked = parked_detached_approval

  async def scenario() -> None:
    audited: list[str] = []

    class _AuditEmitter:
      async def emit_audit_for_lifecycle_event(self, **kwargs: Any) -> None:
        audited.append(kwargs["event_type"])

    store = SQLiteApprovalStore(
      parked.store.path,
      audit_emitter=_AuditEmitter(),
    )
    parked.registry._approval_store = store
    request = await store.record_vote_with_autonomous_delivery(
      parked.parked["approval_id"],
      ApprovalVote(
        vote_id="owner-decision", approval_id=parked.parked["approval_id"],
        decider_id="42", decider_role="owner",
        decision="approved" if approved else "denied", decision_reason="Reviewed original call",
        decided_at=datetime.now(UTC),
        caller_kind="human", decider_signed_in=True,
      ),
      delivery=autonomous_approval_delivery_context(
        parked.source, tool_call_id="call-original", nonce=parked.parked["nonce"],
      ),
    )
    if approved:
      promote_money_call_action_grade(store.path, request.approval_id)
      refreshed = await store.get(request.approval_id)
      assert refreshed is not None
      request = refreshed
    delivery = await store.get_autonomous_approval_delivery(
      request.approval_id, tool_call_id="call-original", nonce=parked.parked["nonce"],
    )
    assert delivery is not None and delivery["state"] == "pending"
    reaper_started, release_reaper = asyncio.Event(), asyncio.Event()
    binding_checked = asyncio.Event()
    read_completed = store._read_completed_executable_result_for_executor

    async def observe_binding_read(**kwargs: Any):
      result = await read_completed(**kwargs)
      binding_checked.set()
      return result

    monkeypatch.setattr(
      store, "_read_completed_executable_result_for_executor", observe_binding_read,
    )

    async def finish_reaping() -> None:
      reaper_started.set()
      await release_reaper.wait()

    parked.source.reaper_task = asyncio.create_task(finish_reaping())
    launches: list[dict[str, Any]] = []

    async def launch_process(**kwargs: Any) -> dict[str, str]:
      assert parked.source.reaper_task.done()
      assert parked.source.approval_channel.fileno() == -1
      launches.append(kwargs)
      successor = replace(
        parked.source, task_id="bg_successor", session_id="bg_successor",
        control_run_id="run-successor", state="running",
        resumed_from=kwargs["resumed_from"], reaper_task=None,
        approval_continuation=None,
        launch_approval_continuation=kwargs["approval_continuation"],
        resumed_approval_id=kwargs["approval_continuation"]["approval_id"],
      )
      parked.registry._tasks[successor.task_id] = successor
      from agent_gateway.autonomous_run_store import LaunchCause, Reserved
      launch_payload = {
        **parked.registry._manifest_payload(successor),
        "task_id": "bg_99",
        "session_id": "bg_99",
      }
      res = parked.registry._run_store.reserve_launch(
        "42",
        {**launch_payload, "state": "starting"},
        LaunchCause.approval(kwargs["approval_continuation"]["approval_id"]),
      )
      assert isinstance(res, Reserved)
      parked.registry._run_store.begin_handoff(res.launch_id)
      parked.registry._run_store.finish_handoff(res.launch_id, {**launch_payload, "state": "running"})
      return {"run_id": successor.control_run_id, "task_id": successor.task_id}

    async def reject_closed_socket_delivery(*_args: Any, **_kwargs: Any) -> None:
      raise AssertionError("Parked approval delivery attempted the original closed socket")

    async def deliver() -> None:
      await deliver_autonomous_approval_outbox(
        registry=parked.registry, store=store, record=parked.source,
        request_record=request, delivery=delivery, approval_id=request.approval_id,
        tool_call_id="call-original", nonce=parked.parked["nonce"],
        approved=approved, user_id="42", channel="cli",
      )

    monkeypatch.setattr(parked.registry, "start", launch_process)
    monkeypatch.setattr(parked.registry, "send_approval_decision", reject_closed_socket_delivery)
    first = asyncio.create_task(deliver())
    await reaper_started.wait()
    await asyncio.wait_for(binding_checked.wait(), timeout=10)
    assert not first.done()
    assert launches == []
    release_reaper.set()
    await first
    await deliver()
    published = await store.get_autonomous_approval_delivery(
      request.approval_id, tool_call_id="call-original", nonce=parked.parked["nonce"],
    )
    assert published is not None and published["state"] == "published"
    assert published["attempt_count"] == 1
    assert ("approved" if approved else "denied") in audited
    assert parked.source.state == "continued"
    assert not parked.registry._is_active_process_state(parked.source)
    duplicate = await parked.registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id="42",
    )
    assert duplicate is not None and duplicate.status == "already_delivered"
    assert len(launches) == 1
    assert launches[0]["resumed_from"] == "run-7"
    assert launches[0]["approval_continuation"]["approval_id"] == request.approval_id
    assert launches[0]["approval_continuation"]["decision"] == (
      "approved" if approved else "denied"
    )
    assert launches[0]["approval_continuation"]["decision_reason"] == "Reviewed original call"
    assert launches[0]["approval_continuation"]["prepared_input"] == {
      "units": 7, "account": "private-original-account",
    }
    assert launches[0]["approval_continuation"]["session_log_path"] == str(parked.journal_path)
    assert launches[0]["owner_user_id"] == "42"
    assert launches[0]["profile"] == parked.source.profile
    assert launches[0]["channel"] == parked.source.channel
    assert parked.source.resumed_as == ["run-successor"]
    assert await parked.registry.continue_approval(
      approval_id="not-owned", tenant_storage_id="42",
    ) is None

  asyncio.run(scenario())


def _decide_original(parked: Any, *, approved: bool):
  async def decide() -> Any:
    request = await parked.store.get(parked.parked["approval_id"])
    assert request is not None
    # The owner's vote as a fresh web sign-in casts it: the one decision an order executes on.
    await parked.store.record_vote(request.approval_id, ApprovalVote(
      vote_id="owner-decision", approval_id=request.approval_id, decider_id="42",
      decider_role="owner", decision="approved" if approved else "denied",
      decision_reason=None, decided_at=datetime.now(UTC),
      caller_kind="human", decider_signed_in=True,
    ))
    if approved:
      promote_money_call_action_grade(parked.store.path, request.approval_id)
    return request
  return decide()


@pytest.mark.parametrize("approved", [True, False], ids=["approve", "deny"])
@pytest.mark.parametrize("later", ["parked-again", "cancelled"])
def test_redelivered_decision_never_launches_a_second_successor(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
  approved: bool,
  later: str,
) -> None:
  parked = parked_detached_approval

  async def scenario() -> None:
    request = await _decide_original(parked, approved=approved)
    launches: list[dict[str, Any]] = []

    async def launch_process(**kwargs: Any) -> dict[str, str]:
      launches.append(kwargs)
      continuation = kwargs["approval_continuation"]
      successor = replace(
        parked.source, task_id="bg_successor", session_id="bg_successor",
        control_run_id="run-successor", state="running",
        resumed_from=kwargs["resumed_from"], reaper_task=None,
        approval_continuation=None, launch_approval_continuation=continuation,
        resumed_approval_id=continuation["approval_id"],
      )
      parked.registry._tasks[successor.task_id] = successor
      from agent_gateway.autonomous_run_store import LaunchCause, Reserved
      launch_payload = {
        **parked.registry._manifest_payload(successor),
        "task_id": "bg_99",
        "session_id": "bg_99",
      }
      res = parked.registry._run_store.reserve_launch(
        "42",
        {**launch_payload, "state": "starting"},
        LaunchCause.approval(kwargs["approval_continuation"]["approval_id"]),
      )
      assert isinstance(res, Reserved)
      parked.registry._run_store.begin_handoff(res.launch_id)
      parked.registry._run_store.finish_handoff(res.launch_id, {**launch_payload, "state": "running"})
      return {"run_id": successor.control_run_id, "task_id": successor.task_id}

    monkeypatch.setattr(parked.registry, "start", launch_process)
    first = await parked.registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id="42",
    )
    assert first is not None and first.status == "delivered"
    assert len(launches) == 1
    signed = launches[0]["approval_continuation"]
    assert signed["decision"] == ("approved" if approved else "denied")
    assert signed["decision_reason"] is None
    assert signed["prepared_input"] == {"units": 7, "account": "private-original-account"}
    assert (signed["claim_token_sha256"] is not None) is approved
    assert (launches[0]["approval_claim_token"] is not None) is approved
    if approved:
      assert claim_token_sha256(launches[0]["approval_claim_token"]) == signed["claim_token_sha256"]
    successor = parked.registry._tasks["bg_successor"]
    if later == "parked-again":
      # The successor reached a second ask, overwriting its own continuation.
      successor.state = "awaiting_approval"
      successor.approval_continuation = {
        **parked.source.approval_continuation, "approval_id": "second-approval",
      }
    else:
      successor.state = "killed"
    assert canonical_control_run_state("continued") == "completed"
    # The delivery row was not marked published before the process died: a
    # re-delivery finds the one successor, whatever it has since become.
    again = await parked.registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id="42",
    )
    assert again is not None and again.status == "already_delivered"
    assert len(launches) == 1
    assert parked.source.resumed_as == ["run-successor"]

  asyncio.run(scenario())


def test_repeated_decision_on_unknown_launch_returns_outcome_unknown_and_keeps_parent_parked(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Wave 5 Finding 1: an unknown launch MUST NOT mark parent continued or return already_delivered."""
  parked = parked_detached_approval

  async def scenario() -> None:
    from agent_gateway.autonomous_run_store import LaunchCause, Reserved

    request = await _decide_original(parked, approved=True)

    async def failing_handoff_start(**kwargs: Any) -> dict[str, str]:
      continuation = kwargs["approval_continuation"]
      successor = replace(
        parked.source, task_id="bg_98", session_id="bg_98",
        control_run_id="run-unknown-succ", state="starting",
        resumed_from=kwargs["resumed_from"], reaper_task=None,
        approval_continuation=None, launch_approval_continuation=continuation,
        resumed_approval_id=continuation["approval_id"],
      )
      parked.registry._tasks[successor.task_id] = successor
      res = parked.registry._run_store.reserve_launch(
        "42",
        parked.registry._manifest_payload(successor),
        LaunchCause.approval(continuation["approval_id"]),
      )
      assert isinstance(res, Reserved)
      parked.registry._run_store.begin_handoff(res.launch_id)
      parked.registry._run_store.fail_handoff(res.launch_id)
      raise BrokenPipeError("child closed pipe during handoff")

    monkeypatch.setattr(parked.registry, "start", failing_handoff_start)
    first = await parked.registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id="42",
    )
    assert first is not None and first.status == "outcome_unknown"
    assert parked.source.state == "awaiting_approval"

    # Repeated decision MUST STILL return outcome_unknown and keep parent parked!
    second = await parked.registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id="42",
    )
    assert second is not None and second.status == "outcome_unknown"
    assert parked.source.state == "awaiting_approval"
    assert parked.source.resumed_as == []

  asyncio.run(scenario())


def test_continued_approval_successor_is_started_with_the_parked_runs_capabilities(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """An enrolled run's approval continuation keeps the capabilities admission sealed on it."""
  parked = parked_detached_approval
  parked.source.capabilities = frozenset({"enrolled_idea_workbench_write"})

  async def scenario() -> None:
    request = await _decide_original(parked, approved=True)
    launches: list[dict[str, Any]] = []

    async def launch_process(**kwargs: Any) -> dict[str, str]:
      launches.append(kwargs)
      continuation = kwargs["approval_continuation"]
      successor = replace(
        parked.source, task_id="bg_successor", session_id="bg_successor",
        control_run_id="run-successor", state="running",
        resumed_from=kwargs["resumed_from"], reaper_task=None,
        approval_continuation=None, launch_approval_continuation=continuation,
        resumed_approval_id=continuation["approval_id"],
        capabilities=frozenset(kwargs["capabilities"]),
      )
      parked.registry._tasks[successor.task_id] = successor
      from agent_gateway.autonomous_run_store import LaunchCause, Reserved
      launch_payload = {
        **parked.registry._manifest_payload(successor),
        "task_id": "bg_99",
        "session_id": "bg_99",
      }
      res = parked.registry._run_store.reserve_launch(
        "42",
        {**launch_payload, "state": "starting"},
        LaunchCause.approval(kwargs["approval_continuation"]["approval_id"]),
      )
      assert isinstance(res, Reserved)
      parked.registry._run_store.begin_handoff(res.launch_id)
      parked.registry._run_store.finish_handoff(res.launch_id, {**launch_payload, "state": "running"})
      return {"run_id": successor.control_run_id, "task_id": successor.task_id}

    monkeypatch.setattr(parked.registry, "start", launch_process)
    outcome = await parked.registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id="42",
    )
    assert outcome is not None and outcome.status == "delivered"
    assert len(launches) == 1
    assert parked.registry._tasks["bg_successor"].capabilities == frozenset(
      {"enrolled_idea_workbench_write"}
    )

  asyncio.run(scenario())



async def _resume_signed_call(
  parked: Any,
  signed: dict[str, Any],
  handler: Any,
  claim_token: str | None = None,
  *,
  mcp_client: McpClientManager | None = None,
  journal: AgentSessionLog | None = None,
  call_row_reporter: Any | None = None,
) -> SimpleNamespace:
  """Run the contained successor's resumed call; return what it sent and saw."""

  resumed_session = parked.envelope.session_authority.to_gateway_session()
  resumed_channel = create_autonomous_approval_channel(authority=_authority())
  returned: list[dict[str, Any]] = []

  async def return_result(payload: dict[str, Any]) -> None:
    returned.append(copy.deepcopy(payload))

  resumed_session.approval_route = ParentDelegatedApprovalRoute(
    resumed_channel.child, resumed_session, private_capture_writer=return_result,
  )
  resumed_channel.close()
  capture_job_context(resumed_session, replace(
    root_context(resumed_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None),
    job_id="bg_7",
  ))

  async def reject_replay(_tool_input: dict[str, Any], **_kwargs: Any):
    raise AssertionError("The completed preceding effect was replayed")

  dispatcher = ToolDispatcher(
    capability_bind=parked.execution.bind,
    mcp_client=McpClientManager(config_path=None) if mcp_client is None else mcp_client,
    local_tool_handlers={"native_write": handler, "record_note": reject_replay},
    needs_approval=lambda *_args: True, session=resumed_session, role="owner",
    approval_route=resumed_session.approval_route,
    run_context=RunContext(
      registry_scope=RegistryScope("run", "run-successor", str(parked.root / "successor")),
      user_id="42", request_id="run-successor",
    ),
  )
  events = EventLog()
  runner = AgentRunner(
    capability_execution=parked.execution, dispatcher=dispatcher, event_log=events,
    agent_session_log=journal,
    session_id="bg_successor", user_id="42", billing_mode="byok", rate_table_version="unknown",
  )
  runner.bind_resume_approved_call(
    ApprovedCallRef(parked.parked["approval_id"], "bg_7", "call-original", parked.parked["nonce"]),
    dispatcher.parent_decided_executor(signed, claim_token=claim_token),
  )
  if call_row_reporter is not None:
    runner.bind_call_row_reporter(call_row_reporter)
  messages = await SessionContextBuilder(
    agent_session_log=AgentSessionLog(path=parked.journal_path),
  ).build()
  try:
    await runner.run(messages=messages)
  finally:
    resumed_channel.close()
  results = [
    block for message in parked.provider.requests[-1]["messages"]
    if isinstance(message.get("content"), list)
    for block in message["content"]
    if block.get("type") == "tool_result" and block.get("tool_use_id") == "call-original"
  ]
  assert len(results) == 1
  return SimpleNamespace(
    returned=returned, result=results[0], events=events,
    requests=parked.provider.requests,
  )


async def _approved_claimed_continuation(parked: Any) -> tuple[Any, dict[str, Any], str]:
  await _decide_original(parked, approved=True)
  binding, decision = await parked.store._read_executable_binding_for_executor(approval_id=parked.parked["approval_id"], job_id="bg_7", tool_call_id="call-original", nonce=parked.parked["nonce"],
  tenant_storage_id="42",)
  decided = decided_approval_continuation(
    parked=parked.source.approval_continuation, binding=binding, decision=decision,
  )
  assert isinstance(decided, DecidedApprovalContinuation)
  assert decided.claim_token is not None
  # The successor's launch commits this claim before the call can run.
  await claim_continued_executable_attempt(
    store=parked.store, continuation=decided.signed, claim_token=decided.claim_token,
  )
  return binding, decided.signed, decided.claim_token


@pytest.mark.parametrize("refusal", ["handler_raised_after_effect", "never_executed"])
def test_successor_outcome_that_is_not_a_known_result_is_never_recorded_as_completed(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  refusal: str,
) -> None:
  parked = parked_detached_approval

  async def scenario() -> None:
    binding, signed, claim_token = await _approved_claimed_continuation(parked)
    executions: list[dict[str, Any]] = []

    async def effect_then_raise(tool_input: dict[str, Any], **_kwargs: Any):
      executions.append(dict(tool_input))
      (parked.root / "order-effect.txt").write_text("7", encoding="utf-8")
      raise RuntimeError("connection lost after the order was sent")

    if refusal == "never_executed":
      # The successor holds another credential generation than the one the
      # call was authorized under: refused before the claim frontier, so the
      # handler never runs.
      signed = {**signed, "credential_generation_ref": "anthropic-generation-other"}
    seen = await _resume_signed_call(parked, signed, effect_then_raise, claim_token)
    # Only a call that returned an outcome sends the parent a frame to record.
    assert seen.returned == []
    assert seen.result["is_error"] is True
    text = json.dumps(seen.result)
    if refusal == "handler_raised_after_effect":
      assert executions == [{"units": 7, "account": "private-original-account"}]
      assert "execution_outcome" in text and "unknown" in text
      assert "do not retry or reauthorize" in text
      # No invitation to repeat the same operands.
      assert "arguments" not in text and "private-original-account" not in text
    else:
      assert executions == []
      assert "execution_outcome" not in text
    # The parent's claim stands with no result: the ledger reads outcome-unknown.
    with pytest.raises(ApprovalExecutableBindingError) as unknown:
      await parked.store._read_completed_executable_result_for_executor(binding=binding)
    assert unknown.value.code == "execution_outcome_unknown"

  asyncio.run(scenario())


@pytest.mark.parametrize("scope", [None, {}, {"scope_type": "run"}, {"scope_type": "none", "scope_id": "other"}])
def test_successor_refuses_missing_or_malformed_original_registry_scope(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  scope: Any,
) -> None:
  parked = parked_detached_approval

  async def scenario() -> None:
    _binding, signed, claim_token = await _approved_claimed_continuation(parked)
    signed = copy.deepcopy(signed)
    if scope is None:
      del signed["dispatch_context"]["registry_scope"]
    else:
      signed["dispatch_context"]["registry_scope"] = scope
    executions: list[dict[str, Any]] = []

    async def handler(tool_input: dict[str, Any], **_kwargs: Any):
      executions.append(dict(tool_input))
      return {"executed": True}, None

    seen = await _resume_signed_call(parked, signed, handler, claim_token)
    assert executions == []
    assert seen.returned == []
    assert seen.result["is_error"] is True

  asyncio.run(scenario())


def test_failed_successor_launch_leaves_the_approved_call_redeliverable(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  parked = parked_detached_approval

  async def scenario() -> None:
    request = await _decide_original(parked, approved=True)

    async def failing_launch(**_kwargs: Any) -> dict[str, str]:
      raise RuntimeError("successor launch failed before it could run the call")

    monkeypatch.setattr(parked.registry, "start", failing_launch)
    with pytest.raises(RuntimeError, match="successor launch failed"):
      await parked.registry.continue_approval(
        approval_id=request.approval_id, tenant_storage_id="42",
      )
    binding, _ = await parked.store._read_executable_binding_for_executor(approval_id=parked.parked["approval_id"], job_id="bg_7", tool_call_id="call-original", nonce=parked.parked["nonce"],
    tenant_storage_id="42",)
    # Nothing ran, so nothing is claimed: the decision stays deliverable.
    assert await parked.store._read_completed_executable_result_for_executor(
      binding=binding,
    ) is None
    assert parked.source.state == "awaiting_approval"
    launches: list[dict[str, Any]] = []

    async def launch_process(**kwargs: Any) -> dict[str, str]:
      launches.append(kwargs)
      continuation = kwargs["approval_continuation"]
      await claim_continued_executable_attempt(
        store=parked.store, continuation=continuation,
        claim_token=kwargs["approval_claim_token"],
      )
      successor = replace(
        parked.source, task_id="bg_successor", session_id="bg_successor",
        control_run_id="run-successor", state="running",
        resumed_from=kwargs["resumed_from"], reaper_task=None,
        approval_continuation=None, launch_approval_continuation=continuation,
        resumed_approval_id=continuation["approval_id"],
      )
      parked.registry._tasks[successor.task_id] = successor
      from agent_gateway.autonomous_run_store import LaunchCause, Reserved
      launch_payload = {
        **parked.registry._manifest_payload(successor),
        "task_id": "bg_99",
        "session_id": "bg_99",
      }
      res = parked.registry._run_store.reserve_launch(
        "42",
        {**launch_payload, "state": "starting"},
        LaunchCause.approval(kwargs["approval_continuation"]["approval_id"]),
      )
      assert isinstance(res, Reserved)
      parked.registry._run_store.begin_handoff(res.launch_id)
      parked.registry._run_store.finish_handoff(res.launch_id, {**launch_payload, "state": "running"})
      return {"run_id": successor.control_run_id, "task_id": successor.task_id}

    monkeypatch.setattr(parked.registry, "start", launch_process)
    redelivered = await parked.registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id="42",
    )
    assert redelivered is not None and redelivered.status == "delivered"
    assert len(launches) == 1
    with pytest.raises(ApprovalExecutableBindingError) as unknown:
      await parked.store._read_completed_executable_result_for_executor(binding=binding)
    assert unknown.value.code == "execution_outcome_unknown"

  asyncio.run(scenario())


def test_launch_whose_claim_finds_the_call_attempted_reports_outcome_unknown(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  parked = parked_detached_approval

  async def scenario() -> None:
    request = await _decide_original(parked, approved=True)

    async def refused_launch(**_kwargs: Any) -> dict[str, str]:
      raise ApprovalExecutableBindingError("execution_outcome_unknown")

    monkeypatch.setattr(parked.registry, "start", refused_launch)
    outcome = await parked.registry.continue_approval(
      approval_id=request.approval_id, tenant_storage_id="42",
    )
    assert outcome is not None and outcome.status == "outcome_unknown"
    assert parked.source.state == "awaiting_approval"

  asyncio.run(scenario())


def test_parked_and_continued_runs_have_control_run_states() -> None:
  assert canonical_control_run_state("awaiting_approval") == "approval_pending"
  assert canonical_control_run_state("continued") == "completed"


# ---------------------------------------------------------------------------
# A delegated child names its parent's claim, for one call, once.
# ---------------------------------------------------------------------------

def _money_child(parked: Any, mcp: RecordingRiskMcp) -> tuple[ToolDispatcher, list[dict[str, Any]]]:
  """The contained successor's dispatcher: no ledger, a private writer, Risk's stub."""

  resumed_session = parked.envelope.session_authority.to_gateway_session()
  resumed_channel = create_autonomous_approval_channel(authority=_authority())
  returned: list[dict[str, Any]] = []

  async def return_result(payload: dict[str, Any]) -> None:
    returned.append(copy.deepcopy(payload))

  resumed_session.approval_route = ParentDelegatedApprovalRoute(
    resumed_channel.child, resumed_session, private_capture_writer=return_result,
  )
  resumed_channel.close()
  capture_job_context(resumed_session, replace(
    root_context(resumed_session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None),
    job_id="bg_7",
  ))
  dispatcher = ToolDispatcher(
    capability_bind=parked.execution.bind, mcp_client=mcp,
    needs_approval=lambda *_args: True, session=resumed_session, role="owner",
    approval_route=resumed_session.approval_route,
    run_context=RunContext(
      registry_scope=RegistryScope("run", "run-successor", str(parked.root / "successor")),
      user_id="42", request_id="run-successor",
    ),
  )
  return dispatcher, returned


async def _run_money_executor(parked: Any, executor: Any) -> Any:
  admitted, error = await executor.admit_approved_binding(
    approval_id=parked.parked["approval_id"], job_id="bg_7",
    tool_call_id="call-original", nonce=parked.parked["nonce"],
  )
  assert error is None and admitted is not None
  return admitted


@pytest.mark.parametrize("parked_detached_approval", ["money_call"], indirect=True)
@pytest.mark.parametrize(
  "reply",
  [({"status": "success"}, None), (None, {"code": "risk_refused", "message": "no"})],
  ids=["accepted", "refused"],
)
def test_delegated_child_sends_the_parents_claim_once_and_a_second_send_is_refused(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  reply: tuple[Any, Any],
) -> None:
  declare_money_policy(owner_session_host_policy)
  parked = parked_detached_approval

  async def scenario() -> None:
    binding, signed, token = await _approved_claimed_continuation(parked)
    mcp = RecordingRiskMcp(reply=reply)
    dispatcher, returned = _money_child(parked, mcp)
    executor = dispatcher.parent_decided_executor(signed, claim_token=token)
    admitted = await _run_money_executor(parked, executor)

    first = await executor.execute_admitted_binding(
      admitted, abort_event=None, on_executed_prepared_call=None,
    )
    assert first == reply
    [sent] = mcp.sent
    # The child sends the continuation's exact call under the parent's claim.
    assert sent["name"] == "execute_trade"
    assert sent["arguments"] == {"units": 7, "account": "private-original-account"}
    assert sent["meta"]["hank/approval-id"] == parked.parked["approval_id"]
    assert sent["meta"]["hank/approval-claim"] == token
    assert len(returned) == 1
    # The attempt is spent: a second send finds no claim and is refused by name,
    # before Risk, and sends no second frame for the parent to record.
    second = await executor.execute_admitted_binding(
      admitted, abort_event=None, on_executed_prepared_call=None,
    )
    assert second[0] is None
    assert second[1] is not None
    assert second[1]["code"] == "money_call_without_captured_approval"
    assert len(mcp.sent) == 1
    assert len(returned) == 1

  asyncio.run(scenario())


@pytest.mark.parametrize("parked_detached_approval", ["money_call"], indirect=True)
def test_delegated_child_without_the_parents_claim_sends_no_money_call(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
) -> None:
  """A child that lost its token (a restart) cannot send the call at all."""

  declare_money_policy(owner_session_host_policy)
  parked = parked_detached_approval

  async def scenario() -> None:
    binding, signed, _token = await _approved_claimed_continuation(parked)
    mcp = RecordingRiskMcp()
    dispatcher, returned = _money_child(parked, mcp)
    executor = dispatcher.parent_decided_executor(signed)
    admitted = await _run_money_executor(parked, executor)
    result, error = await executor.execute_admitted_binding(
      admitted, abort_event=None, on_executed_prepared_call=None,
    )
    assert result is None
    assert error is not None and error["code"] == "money_call_without_captured_approval"
    assert mcp.sent == []
    # Nothing is recorded as an outcome: the parent's claim reads back unknown.
    assert returned == []
    with pytest.raises(ApprovalExecutableBindingError) as unknown:
      await parked.store._read_completed_executable_result_for_executor(binding=binding)
    assert unknown.value.code == "execution_outcome_unknown"

  asyncio.run(scenario())


@pytest.mark.parametrize("parked_detached_approval", ["money_call"], indirect=True)
def test_a_parents_claim_is_named_only_by_the_call_the_continuation_names(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
) -> None:
  """Another call, or another approval, finds no claim in the attempt."""

  declare_money_policy(owner_session_host_policy)
  parked = parked_detached_approval

  async def scenario() -> None:
    binding, signed, token = await _approved_claimed_continuation(parked)
    dispatcher, _returned = _money_child(parked, RecordingRiskMcp())
    executor = dispatcher.parent_decided_executor(signed, claim_token=token)
    attempt = executor.attempt  # type: ignore[attr-defined]
    for other in (
      replace(binding, tool_call_id="another-call"),
      replace(binding, nonce="another-nonce"),
      replace(binding, approval_id="another-approval"),
    ):
      assert attempt.take_claim(other) is None
    claim = attempt.take_claim(binding)
    assert claim is not None and claim.token == token
    assert claim.approval_id == binding.approval_id
    assert attempt.take_claim(binding) is None

  asyncio.run(scenario())


class _LaunchStdin:
  """The credential pipe of a launched child, as the parent's ``start()`` writes it."""

  def __init__(self) -> None:
    self.buffer = bytearray()

  def write(self, payload: bytes) -> None:
    self.buffer.extend(payload)

  async def drain(self) -> None:
    return None

  def close(self) -> None:
    return None

  async def wait_closed(self) -> None:
    return None


class _LaunchProcess:
  pid = 91_001

  def __init__(self) -> None:
    self.returncode: int | None = None
    self.stdin = _LaunchStdin()

  async def wait(self) -> int:
    while self.returncode is None:
      await asyncio.sleep(0.01)
    return self.returncode

  def terminate(self) -> None:
    self.returncode = -15

  def kill(self) -> None:
    self.returncode = -9


def _launch_through_real_start(parked: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
  """Make the parked run's registry launchable; return the coroutine that launches.

  The launch is ``continue_approval``: the parent reads the decided binding, mints
  the continuation and claim, and runs the real ``start()``, which signs and writes
  the launch envelope file, writes the successor's manifest, commits the claim and
  writes the credential pipe. Only the spawn is faked (a process with a recording
  pipe), as test_autonomous_runner.py does.
  """
  from agent_gateway import autonomous_runner
  from agent_gateway.autonomous_capability_handoff import AutonomousCapabilityBinding
  from agent_gateway.tool_availability import parse_tool_answer_record
  from .test_autonomous_runner import _TOOL_ANSWER
  from gateway_test_support.control_plane_identity import (
    fake_identity_resolver, fake_mcp_user_key_lookup,
  )
  from hank_model_transport.capability_execution import MaterializedCredential
  from model_authority.binding import CredentialHandle

  spawned: list[tuple[dict[str, str], _LaunchProcess]] = []

  async def fake_exec(*_args: Any, **kwargs: Any) -> _LaunchProcess:
    process = _LaunchProcess()
    spawned.append((dict(kwargs["env"]), process))
    return process

  monkeypatch.setattr(autonomous_runner.asyncio, "create_subprocess_exec", fake_exec)
  monkeypatch.setattr(autonomous_runner, "_get_process_group_id", lambda pid: pid)
  monkeypatch.setattr(
    autonomous_runner, "_signal_process_group", lambda pid, signal_number: None,
  )
  monkeypatch.setenv("AGENT_API_USER_CLAIM_HMAC_KEY", _CONTINUATION_SECRET)
  handle = CredentialHandle(
    handle_id=parked.execution.bind.credential_ref, provider=parked.execution.bind.provider,
    principal="service", tenant_id="detached-approval-tests", actor_id=None,
  )

  def resolve_binding(request: Any) -> AutonomousCapabilityBinding:
    assert request.required_bind == parked.execution.bind
    return AutonomousCapabilityBinding(
      bind=request.required_bind,
      materialized_credential=MaterializedCredential(
        handle=handle,
        auth_config={"provider": handle.provider, "auth_mode": "api", "api_key": "test-service-secret"},
      ),
    )

  registry = parked.registry
  registry._claim_signing_authority = GatewayClaimSigningAuthority(_CONTINUATION_SECRET)
  registry._autonomous_capability_binding_resolver = resolve_binding
  registry._service_provider_handles = {handle.provider: handle}
  registry._identity_resolver = fake_identity_resolver
  registry._mcp_user_key_lookup = fake_mcp_user_key_lookup
  registry._tenant_id = "detached-approval-tests"
  # The parked run is a task launch pinned to the owner's approval setting.
  source = parked.source
  source.launch_approval_settings = {"approval_policy": "approve_all"}
  source.launch_tool_answer = parse_tool_answer_record(_TOOL_ANSWER, source="parked test run")
  source.mode = "task"
  source.task = "execute the approved order"
  source.ticker = None
  source.context = None

  async def launch(expect_status: str = "delivered") -> SimpleNamespace:
    await parked.store.record_vote_with_autonomous_delivery(
      parked.parked["approval_id"],
      ApprovalVote(
        vote_id="owner-decision", approval_id=parked.parked["approval_id"],
        decider_id="42", decider_role="owner",
        decision="approved", decision_reason="Reviewed original call",
        decided_at=datetime.now(UTC),
        caller_kind="human", decider_signed_in=True,
      ),
      delivery=autonomous_approval_delivery_context(
        source, tool_call_id="call-original", nonce=parked.parked["nonce"],
      ),
    )
    promote_money_call_action_grade(parked.store.path, parked.parked["approval_id"])
    with launching_under("approve_all"):
      outcome = await registry.continue_approval(
        approval_id=parked.parked["approval_id"], tenant_storage_id="42",
      )
    if expect_status != "delivered":
      # Refused before start(): no process was spawned and no successor exists.
      assert outcome is not None and outcome.status == expect_status, outcome
      assert spawned == []
      return SimpleNamespace(outcome=outcome, spawned=spawned)
    assert outcome is not None and outcome.status == "delivered", outcome
    [(env, process)] = spawned
    [successor] = [
      task for task in registry._tasks.values()
      if task.resumed_from == source.control_run_id
    ]
    return SimpleNamespace(env=env, process=process, successor=successor)

  return launch


@pytest.mark.parametrize("parked_detached_approval", ["money_call"], indirect=True)
@pytest.mark.parametrize(
  "reply",
  [({"status": "success"}, None), (None, {"code": "risk_refused", "message": "no"})],
  ids=["accepted", "refused"],
)
def test_a_delegated_money_calls_claim_is_written_nowhere_but_the_ledger(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  caplog: pytest.LogCaptureFixture,
  capfd: pytest.CaptureFixture[str],
  monkeypatch: pytest.MonkeyPatch,
  reply: tuple[Any, Any],
) -> None:
  """The run's whole data root, logs, output and the model's view hold the token once.

  Every writer that touches the claim runs for real: the child process that parked the
  call (journal, manifest, events, ledger rows), the parent's continuation and claim,
  the successor's launch through ``start()`` (signed launch envelope file, successor
  manifest, credential pipe), the resumed call through its dispatcher with the call-row
  reporter bound to the parent's run store, the resumed run's own journal, and the
  result frame recorded in the ledger. Only the process spawn is faked; the child's
  pipe is the one place besides the ledger that carries the token, and it is not a file.
  """

  from agent_gateway.autonomous_launch_envelope import (
    AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV,
  )
  from agent_gateway.call_row_lane import CallRowReporter, handle_call_row_frame
  from agent_gateway.artifact_paths import autonomous_run_store_path
  import sqlite3

  declare_money_policy(owner_session_host_policy)
  caplog.set_level(logging.DEBUG)
  parked = parked_detached_approval
  data_root = Path(os.environ["USER_DATA_DIR"])
  launch = _launch_through_real_start(parked, monkeypatch)

  journal_size_before: list[int] = []
  envelope_files: list[Path] = []
  successor_ids: list[str] = []

  async def scenario() -> tuple[str, RecordingRiskMcp, SimpleNamespace]:
    launched = await launch()
    successor = launched.successor
    # The child's one copy of the claim arrives on its credential pipe, after the claim committed.
    token = json.loads(bytes(launched.process.stdin.buffer))["approval_claim_token"]
    envelope_file = Path(launched.env[AUTONOMOUS_CAPABILITY_ENVELOPE_FILE_ENV])
    assert envelope_file.is_file()
    envelope_files.append(envelope_file)
    successor_ids.append(successor.task_id)
    signed = verify_autonomous_launch_envelope(
      _CONTINUATION_SECRET, envelope_file.read_text(encoding="utf-8"),
    ).workload.approval_continuation
    assert signed is not None
    assert parked.registry._write_task_manifest(successor, checked=True)
    mcp = RecordingRiskMcp(reply=reply)

    async def handler(*_args: Any, **_kwargs: Any):
      raise AssertionError("the parked call is an MCP money call")

    pending: list[asyncio.Future[None]] = []
    reporter: CallRowReporter | None = None

    async def acknowledge(call_seq: int, refusal: str | None) -> None:
      assert reporter is not None
      reporter.deliver_acknowledgement(AutonomousCallAcknowledgement(
        authority=_authority(), call_seq=call_seq, recorded=refusal is None, refusal=refusal,
      ))

    def send_frame(frame: dict[str, Any]) -> None:
      pending.append(asyncio.ensure_future(handle_call_row_frame(
        frame, store=parked.registry._run_store,
        control_run_id=successor.control_run_id, acknowledge=acknowledge,
       continuation=None)))

    reporter = CallRowReporter(has_approval_channel=True, send_frame=send_frame)
    journal_size_before.append(parked.journal_path.stat().st_size)
    seen = await _resume_signed_call(
      parked, signed, handler, token, mcp_client=mcp,
      journal=AgentSessionLog(path=parked.journal_path), call_row_reporter=reporter,
    )
    await asyncio.gather(*pending)
    [frame] = seen.returned
    await record_continued_executable_result(
      store=parked.store, record=successor,
      completed=frame["completed_executable_result"],
    )
    await parked.registry.cancel(successor.task_id)
    await parked.registry.shutdown(grace_sec=0.1)
    return token, mcp, seen

  token, mcp, seen = asyncio.run(scenario())

  [sent] = mcp.sent
  assert sent["meta"]["hank/approval-id"] == parked.parked["approval_id"]
  assert sent["meta"]["hank/approval-claim"] == token
  # Each writer that could hold the claim ran: the resumed run's journal grew, the
  # launch envelope is on disk, the successor's manifest is a row in the run store,
  # and the resumed call's row is beside it.
  assert parked.journal_path.stat().st_size > journal_size_before[0]
  assert envelope_files and all(path.is_file() for path in envelope_files)
  with sqlite3.connect(autonomous_run_store_path(parked.root)) as conn:
    manifests = conn.execute(
      "SELECT task_id FROM autonomous_runs WHERE task_id = ?", (successor_ids[0],),
    ).fetchall()
    rows = conn.execute("SELECT tool_name FROM autonomous_calls").fetchall()
  assert manifests == [(successor_ids[0],)]
  assert rows == [("execute_trade",)]
  checkpoint_ledger(parked.store.path)
  captured = capfd.readouterr()
  outputs = [
    ("log records", caplog.text),
    ("stdout", captured.out),
    ("stderr", captured.err),
    ("tool result", jsonable(seen.result)),
    ("events", jsonable([entry.event for entry in seen.events.entries])),
    ("provider requests", jsonable(seen.requests)),
  ]
  assert scan_for_claim_token(parked.root, token, outputs=outputs) == [
    "approvals.sqlite3:approval_executable_bindings.execution_claim_token",
  ]
  assert scan_for_claim_token(data_root, token) == []


# ---------------------------------------------------------------------------
# A delegated money call's request carries Risk's record, and the parent holds the act.
# ---------------------------------------------------------------------------

_PLACEMENT_RECORD = TradeRecord(act="place_order", instructions=(TradeInstruction(
  instruction_id="p1", instruction_sha256="a" * 64,
  disclosure_version="2026-08-01", disclosure_sha256="d" * 64,
),))
_CANCEL_RECORD = TradeRecord(act="cancel_order", instructions=(TradeInstruction(
  instruction_id=_CANCEL_INSTRUCTION_ID, instruction_sha256="b" * 64,
  expires_at="2099-01-01T00:00:00Z",
),))


class _NoLedger:
  """A ledger the parent must never reach for a refused request."""

  async def create_or_get_by_approval_id(self, _request: Any) -> Any:
    raise AssertionError("a refused child request must not be recorded")


@pytest.mark.parametrize(
  ("tool_name", "record", "code"),
  [
    ("execute_trade", _CANCEL_RECORD, "money_call_act_differs"),
    ("cancel_order", _PLACEMENT_RECORD, "money_call_act_differs"),
    ("mcp__portfolio-trades-mcp__execute_trade", _CANCEL_RECORD, "money_call_act_differs"),
    ("native_write", _PLACEMENT_RECORD, "money_call_act_differs"),
    ("execute_trade", None, "money_call_without_record"),
    ("mcp__portfolio-trades-mcp__cancel_order", None, "money_call_without_record"),
  ],
)
def test_the_parent_refuses_a_child_request_whose_act_differs_or_whose_money_call_has_no_record(
  owner_session_host_policy: Any, tool_name: str, record: TradeRecord | None, code: str,
) -> None:
  declare_money_policy(owner_session_host_policy)
  request = build_approval_request(
    tool_call_id="call-1", tool_name=tool_name, tool_class="irreversible",
    tool_args_redacted={}, args_hash="args-hash",
    run_context=RunContext(
      registry_scope=NoRegistryScope(), user_id="42", request_id="run-7", session_id="bg_7",
    ),
    trade_record=record,
  )
  event = {
    "approval_id": request.approval_id, "tool_call_id": "call-1", "nonce": "nonce-1",
    "tool_name": tool_name, "durable_request": approval_request_projection(request),
  }

  async def scenario() -> None:
    with pytest.raises(MoneyConfirmationRefused) as refused:
      await create_delegated_autonomous_approval(
        store=_NoLedger(), policy=None,
        # The refusal comes before the run's record is read.
        record=create_autospec(AutonomousTask, instance=True), event=event,
      )
    assert refused.value.error["code"] == code

  asyncio.run(scenario())


def test_the_parent_refuses_a_money_call_its_own_registration_declares_no_act_for(
  owner_session_host_policy: Any,
) -> None:
  declare_money_policy(owner_session_host_policy)
  owner_session_host_policy.get_trade_act = lambda _name, _server=None: None
  with pytest.raises(MoneyConfirmationRefused) as refused:
    require_recorded_trade(
      "execute_trade", _PLACEMENT_RECORD.act, _PLACEMENT_RECORD.instructions,
    )
  assert refused.value.error["code"] == "money_call_without_declared_act"


def test_the_parent_accepts_the_record_its_own_declaration_names_and_a_tool_with_none(
  owner_session_host_policy: Any,
) -> None:
  declare_money_policy(owner_session_host_policy)
  require_recorded_trade("execute_trade", "place_order", _PLACEMENT_RECORD.instructions)
  require_recorded_trade("cancel_order", "cancel_order", _CANCEL_RECORD.instructions)
  require_recorded_trade("native_write", None, None)


@pytest.mark.parametrize("parked_detached_approval", ["cancel_call"], indirect=True)
def test_a_delegated_cancel_sends_the_instruction_id_its_recorded_request_names(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
) -> None:
  declare_money_policy(owner_session_host_policy)
  parked = parked_detached_approval

  async def scenario() -> None:
    binding, signed, token = await _approved_claimed_continuation(parked)
    # The signed continuation carries the recorded instruction in its decision's projection.
    assert signed["decision_request"]["trade_act"] == "cancel_order"
    assert signed["decision_request"]["trade_instructions"] == [{
      "instruction_id": _CANCEL_INSTRUCTION_ID, "instruction_sha256": "b" * 64,
      "expires_at": "2099-01-01T00:00:00Z",
    }]
    mcp = RecordingRiskMcp()
    dispatcher, returned = _money_child(parked, mcp)
    executor = dispatcher.parent_decided_executor(signed, claim_token=token)
    admitted = await _run_money_executor(parked, executor)
    await executor.execute_admitted_binding(
      admitted, abort_event=None, on_executed_prepared_call=None,
    )
    [sent] = mcp.sent
    assert sent["name"] == "cancel_order"
    assert sent["arguments"] == {"units": 7, "account": "private-original-account"}
    assert sent["meta"]["hank/cancel-instruction-id"] == _CANCEL_INSTRUCTION_ID
    assert sent["meta"]["hank/approval-id"] == parked.parked["approval_id"]
    assert sent["meta"]["hank/approval-claim"] == token
    assert len(returned) == 1

  asyncio.run(scenario())


@pytest.mark.parametrize("parked_detached_approval", ["cancel_call"], indirect=True)
def test_a_delegated_cancel_whose_decision_projection_records_no_instruction_names_none(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
) -> None:
  declare_money_policy(owner_session_host_policy)
  parked = parked_detached_approval

  async def scenario() -> None:
    _binding, signed, token = await _approved_claimed_continuation(parked)
    bare = {
      key: value for key, value in signed["decision_request"].items()
      if key not in {"trade_act", "trade_instructions"}
    }
    mcp = RecordingRiskMcp()
    dispatcher, _returned = _money_child(parked, mcp)
    executor = dispatcher.parent_decided_executor(
      {**signed, "decision_request": bare}, claim_token=token,
    )
    admitted = await _run_money_executor(parked, executor)
    await executor.execute_admitted_binding(
      admitted, abort_event=None, on_executed_prepared_call=None,
    )
    [sent] = mcp.sent
    assert "hank/cancel-instruction-id" not in sent["meta"]
    assert sent["meta"]["hank/approval-claim"] == token

  asyncio.run(scenario())


@pytest.mark.parametrize("parked_detached_approval", ["lapsed_cancel_call"], indirect=True)
def test_a_delegated_cancel_approved_after_its_recorded_expiry_is_refused_before_start(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  declare_money_policy(owner_session_host_policy)
  parked = parked_detached_approval
  launch = _launch_through_real_start(parked, monkeypatch)

  async def start_must_not_run(**_kwargs: Any) -> dict[str, str]:
    raise AssertionError("a lapsed cancel must not spawn a successor")

  monkeypatch.setattr(parked.registry, "start", start_must_not_run)

  async def scenario() -> None:
    launched = await launch("not_restorable")
    refusal = launched.outcome.refusal
    assert refusal is not None and refusal.reason_code == "instruction_lapsed"
    assert launched.outcome.job_id == "bg_7"
    assert launched.outcome.tool_call_id == "call-original"
    # No successor, and the parked source is settled as a failed run, not left parked.
    assert parked.source.state == "failed"
    assert (parked.source.error or "").startswith("instruction_lapsed")
    assert parked.source.terminal_manifest_committed
    assert [
      task for task in parked.registry._tasks.values()
      if task.resumed_from == parked.source.control_run_id
    ] == []
    # The person's decision stands, and nothing was claimed: no token, an unclaimed binding.
    approval_id = parked.parked["approval_id"]
    with parked.store._connection() as conn:
      binding = conn.execute(
        "SELECT execution_state, execution_claim_token FROM approval_executable_bindings "
        "WHERE approval_id = ?", (approval_id,),
      ).fetchone()
    assert binding["execution_state"] == "unclaimed"
    assert binding["execution_claim_token"] is None
    request = await parked.store.get(approval_id)
    assert request is not None and request.state == "approved"
    # The refusal is recorded where the approvals read model finds it, and is not retryable.
    located = await parked.store._locate_request_for_decision(
      approval_id=approval_id, tenant_storage_id="42",
    )
    assert located is not None
    assert located[1].continuation_refusal == {
      "reason_code": "instruction_lapsed",
      "message": launched.outcome.refusal.message,
      "resolvable_by_retry": False,
    }

  asyncio.run(scenario())


@pytest.mark.parametrize("parked_detached_approval", ["cancel_call"], indirect=True)
def test_a_delegated_cancel_approved_inside_its_expiry_is_continued(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  declare_money_policy(owner_session_host_policy)
  parked = parked_detached_approval
  launch = _launch_through_real_start(parked, monkeypatch)

  async def scenario() -> None:
    launched = await launch()
    assert launched.successor.resumed_from == parked.source.control_run_id
    await parked.registry.cancel(launched.successor.task_id)
    await parked.registry.shutdown(grace_sec=0.1)

  asyncio.run(scenario())


@pytest.mark.parametrize("parked_detached_approval", ["child_job"], indirect=True)
def test_detached_child_process_ask_parks_under_child_job_and_resumes_once_post_exit(
  parked_detached_approval: Any,
  owner_session_host_policy: Any,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A detached child process parks durably under its own job_id, exits cleanly, and resumes once."""
  parked = parked_detached_approval
  launch = _launch_through_real_start(parked, monkeypatch)

  async def scenario() -> None:
    approval_id = parked.parked["approval_id"]
    assert parked.process_exitcode == 0
    assert parked.source.state == "awaiting_approval"
    assert parked.source.approval_channel.fileno() == -1
    assert parked.source.approval_continuations[approval_id] == {
      "approval_id": approval_id, "job_id": "child-task-1", "owner_job_id": "bg_7",
      "tool_call_id": "call-original", "nonce": parked.parked["nonce"],
      "tenant_storage_id": "42",
      "session_log_path": str(parked.journal_path), "pack_cursor": None,
    }
    request = await parked.store.get(approval_id)
    assert request is not None and request.state == "pending_user"

    launched = await launch()
    successor = launched.successor
    assert successor.resumed_from == parked.source.control_run_id
    signed = successor.launch_approval_continuation
    claim_token = successor.launch_approval_claim_token
    assert signed is not None and claim_token is not None
    assert signed["job_id"] == "child-task-1"
    assert signed["owner_job_id"] == "bg_7"

    resumed_session = parked.envelope.session_authority.to_gateway_session()
    resumed_channel = create_autonomous_approval_channel(authority=_authority())
    returned: list[dict[str, Any]] = []

    async def return_result(payload: dict[str, Any]) -> None:
      returned.append(copy.deepcopy(payload))

    resumed_session.approval_route = child_approval_route(ParentDelegatedApprovalRoute(
      resumed_channel.child, resumed_session, private_capture_writer=return_result,
    ))
    resumed_channel.close()
    capture_job_context(resumed_session, replace(
      root_context(
        resumed_session, withheld_tools=frozenset(),
        research_file_id=None, selection_provenance=None,
      ),
      job_id="child-task-1",
    ))

    executions: list[dict[str, Any]] = []
    replays: list[dict[str, Any]] = []

    async def execute_original(tool_input: dict[str, Any], *, tool_ctx: Any, **_kwargs: Any):
      assert tool_ctx.registry_scope == RegistryScope("run", "run-7", str(parked.root))
      executions.append(dict(tool_input))
      return {"executed_units": tool_input["units"]}, None

    async def reject_preceding_replay(tool_input: dict[str, Any], **_kwargs: Any):
      replays.append(dict(tool_input))
      raise AssertionError("The completed preceding effect was replayed")

    dispatcher = ToolDispatcher(
      capability_bind=parked.execution.bind, mcp_client=McpClientManager(config_path=None),
      local_tool_handlers={"native_write": execute_original, "record_note": reject_preceding_replay},
      needs_approval=lambda *_args: True, session=resumed_session, role="owner",
      approval_route=resumed_session.approval_route,
      run_context=RunContext(
        registry_scope=RegistryScope("run", "run-successor", str(parked.root / "successor")),
        user_id="42", request_id="run-successor",
      ),
    )
    runner = AgentRunner(
      capability_execution=parked.execution, dispatcher=dispatcher, event_log=EventLog(),
      session_id="bg_successor", user_id="42", billing_mode="byok", rate_table_version="unknown",
    )
    runner.bind_resume_approved_call(
      ApprovedCallRef(approval_id, "child-task-1", "call-original", parked.parked["nonce"]),
      dispatcher.parent_decided_executor(signed, claim_token=claim_token),
    )
    messages = await SessionContextBuilder(
      agent_session_log=AgentSessionLog(path=parked.journal_path),
    ).build()
    await runner.run(messages=messages)

    assert replays == []
    assert executions == [{"units": 7, "account": "private-original-account"}]
    assert (parked.root / "preceding-effect.txt").read_text(encoding="utf-8") == "completed once\n"
    assert len(returned) == 1
    await record_continued_executable_result(
      store=parked.store, record=successor,
      completed=returned[0]["completed_executable_result"],
    )
    duplicate = await parked.registry.continue_approval(
      approval_id=approval_id, tenant_storage_id="42",
    )
    assert duplicate is not None and duplicate.status == "already_delivered"
    assert len(executions) == 1
    await parked.registry.cancel(successor.task_id)
    await parked.registry.shutdown(grace_sec=0.1)

  asyncio.run(scenario())

