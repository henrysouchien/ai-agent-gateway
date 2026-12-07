import asyncio
import functools
import pytest
from agent_gateway.autonomous_approval_channel import create_autonomous_approval_channel, AutonomousApprovalDecision
from agent_gateway.call_row_lane import handle_call_row_frame
from agent_gateway.single_user_policy import ApprovalSettings, pin_approval_settings, resolve_approval_class, needs_human_approval
from agent_gateway.tool_dispatcher import ToolDispatcher
from agent_gateway.tool_policy_registry import PreparedToolCall
from .test_call_row_lane import _owner_and_record, _product_risk_classes
from .test_registered_approval_dispatch import _NoMcp, _local_handler, TEST_CAPABILITY_BIND, run_context_for_test, RegistryScope


@pytest.mark.asyncio
async def test_input_round_trip_never_advances_approval_decisions(tmp_path):
  registry,record,authority = _owner_and_record(tmp_path)
  registry._run_store.insert({'task_id':record.task_id,'control_run_id':record.control_run_id,'state':'running'})
  registry._run_store.record_call_intent(control_run_id=record.control_run_id,call_seq=1,tool_call_id='call-1',tool_name='request_input',tool_risk='idempotent_write',intent_at=1.0)
  pair = create_autonomous_approval_channel(authority=authority)
  record.approval_channel = pair.parent
  acknowledgements = []
  pair.child.bind_acknowledgement_handler(acknowledgements.append)
  def decision(sequence):
    return AutonomousApprovalDecision(authority=authority,delivery_sequence=sequence,approval_id=f'approval-{sequence}',tool_call_id=f'tool-{sequence}',nonce=f'nonce-{sequence}',approved=True,decided_at_ns=1_900_000_000_000_000_000)
  try:
    pair.parent.send(decision(1))
    assert pair.child.receive().decision.delivery_sequence == 1
    before = pair.parent.decisions_sent
    ack = functools.partial(registry._acknowledge_call_intent,record)
    decision_id = 'dec_'+'a'*32
    await handle_call_row_frame(dict(kind='input_request',call_seq=1,ack_seq=2,decision_id=decision_id,request={'kind':'boolean','prompt':'Proceed?'},requested_at=2.0),store=registry._run_store,control_run_id=record.control_run_id,acknowledge=ack, continuation=None)
    registry._run_store.deliver_input_answer(decision_id,'sha256:a',3.0)
    await handle_call_row_frame(dict(kind='input_answer_received',call_seq=1,ack_seq=3,decision_id=decision_id,answer_digest='sha256:a',received_at=4.0),store=registry._run_store,control_run_id=record.control_run_id,acknowledge=ack, continuation=None)
    assert pair.parent.decisions_sent == before
    pair.parent.send(decision(2))
    assert pair.child.receive().decision.delivery_sequence == 2
    assert [(item.call_seq,item.recorded) for item in acknowledgements] == [(2,True),(3,True)]
  finally:
    pair.close()


@pytest.mark.asyncio
async def test_request_input_under_ask_all_needs_no_approval_or_park():
  with pin_approval_settings(ApprovalSettings('ask_all')):
    tool_class = resolve_approval_class('request_input')
    assert tool_class == 'support'
    assert not needs_human_approval(tool_class)
    dispatcher = ToolDispatcher(capability_bind=TEST_CAPABILITY_BIND,mcp_client=_NoMcp(),
      local_tool_handlers={'request_input':_local_handler},
      run_context=run_context_for_test(registry_scope=RegistryScope('run','input-test','/tmp/input-test-store')),
      needs_approval=lambda name,*args: needs_human_approval(resolve_approval_class(name)))
    result,error = await dispatcher.dispatch_prepared('call-1','request_input',PreparedToolCall({'kind':'boolean','prompt':'Proceed?'}))
    assert error is None
    assert result is not None
    assert result['received']['kind'] == 'boolean'
