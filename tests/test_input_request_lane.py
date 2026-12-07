import pytest
from agent_gateway.call_row_lane import handle_call_row_frame
from .test_input_request_store import store


@pytest.mark.asyncio
async def test_live_frames_record_request_and_acknowledgement(store):
  acknowledgements = []
  async def ack(seq, refusal):
    acknowledgements.append((seq, refusal))
  decision = 'dec_' + 'a' * 32
  await handle_call_row_frame(dict(kind='input_request', call_seq=1, ack_seq=2, decision_id=decision, request={'kind':'boolean','prompt':'Proceed?'}, requested_at=2.0), store=store, control_run_id='run-bg_0', acknowledge=ack, continuation=None)
  assert acknowledgements == [(2, None)]
  assert store.deliver_input_answer(decision, 'sha256:a', 3.0)
  await handle_call_row_frame(dict(kind='input_answer_received', call_seq=1, ack_seq=3, decision_id=decision, answer_digest='sha256:a', received_at=4.0), store=store, control_run_id='run-bg_0', acknowledge=ack, continuation=None)
  assert acknowledgements == [(2, None), (3, None)]
  assert store.input_requests('run-bg_0')[0]['acknowledged_at'] == 4.0


@pytest.mark.asyncio
async def test_bad_request_receives_named_refusal(store):
  acknowledgements = []
  async def ack(seq, refusal):
    acknowledgements.append((seq, refusal))
  await handle_call_row_frame(dict(kind='input_request', call_seq=1, ack_seq=2, decision_id='dec_'+'a'*32, request={'kind':'boolean','prompt':False}, requested_at=2.0), store=store, control_run_id='run-bg_0', acknowledge=ack, continuation=None)
  assert acknowledgements == [(2, 'input_request_unparseable')]
  assert store.input_requests('run-bg_0') == []


@pytest.mark.asyncio
@pytest.mark.parametrize('extra,recorded', [(0,True),(1,False)])
async def test_tool_request_caps_are_enforced_before_insert(store, extra, recorded):
  acknowledgements = []
  async def ack(seq, refusal):
    acknowledgements.append((seq, refusal))
  options = [f'{index:03d}' + 'x' * 125 for index in range(16 + extra)]
  frame = dict(kind='input_request',call_seq=1,ack_seq=2,decision_id='dec_'+'a'*32,
               request={'kind':'choice','prompt':'p'*512,'options':options},requested_at=2.0)
  await handle_call_row_frame(frame,store=store,control_run_id='run-bg_0',acknowledge=ack, continuation=None)
  assert acknowledgements == [(2, None if recorded else 'input_request_unparseable')]
  assert bool(store.input_requests('run-bg_0')) is recorded


@pytest.mark.asyncio
@pytest.mark.parametrize('digest,refusal', [('sha256:a',None),('sha256:b','input_answer_digest_mismatch')])
async def test_answer_acknowledgement_duplicate_and_mismatch(store,digest,refusal):
  acknowledgements = []
  async def ack(seq,reason):
    acknowledgements.append((seq,reason))
  decision = 'dec_'+'a'*32
  frame = dict(kind='input_request',call_seq=1,ack_seq=2,decision_id=decision,request={'kind':'boolean','prompt':'Proceed?'},requested_at=2.0)
  await handle_call_row_frame(frame,store=store,control_run_id='run-bg_0',acknowledge=ack, continuation=None)
  assert store.deliver_input_answer(decision,'sha256:a',3.0)
  received = dict(kind='input_answer_received',call_seq=1,ack_seq=3,decision_id=decision,answer_digest='sha256:a',received_at=4.0)
  await handle_call_row_frame(received,store=store,control_run_id='run-bg_0',acknowledge=ack, continuation=None)
  await handle_call_row_frame({**received,'ack_seq':4,'answer_digest':digest,'received_at':5.0},store=store,control_run_id='run-bg_0',acknowledge=ack, continuation=None)
  assert acknowledgements == [(2,None),(3,None),(4,refusal)]
  assert store.input_requests('run-bg_0')[0]['acknowledged_at'] == 4.0


@pytest.mark.asyncio
@pytest.mark.parametrize('failure,expected', [('identity','input_request_unparseable'),('store','input_request_not_recorded')])
async def test_request_parse_and_store_failures_are_distinct(store,failure,expected):
  import sqlite3
  if failure == 'store':
    with sqlite3.connect(store.path) as connection:
      connection.execute('DROP TABLE autonomous_input_requests')
  acknowledgements = []
  async def ack(seq,reason):
    acknowledgements.append((seq,reason))
  frame = dict(kind='input_request',call_seq=1,ack_seq=2,decision_id='invalid' if failure == 'identity' else 'dec_'+'a'*32,request={'kind':'boolean','prompt':'Proceed?'},requested_at=2.0)
  await handle_call_row_frame(frame,store=store,control_run_id='run-bg_0',acknowledge=ack, continuation=None)
  assert acknowledgements == [(2,expected)]
