import pytest

from agent_gateway.call_row_lane import InputContinuationFacts, handle_call_row_frame
from .test_input_request_store import store


@pytest.mark.asyncio
@pytest.mark.parametrize('chain,decision,expected', [
  (('run-bg_2', 'run-bg_1', 'run-bg_0'), 'a', None),
  (('run-bg_2', 'run-bg_1'), 'a', 'input_continuation_mismatch'),
  (('run-bg_2', 'run-bg_1', 'run-bg_0'), 'b', 'input_continuation_mismatch'),
])
async def test_continuation_acknowledges_only_admitted_decision_and_chain(store, chain, decision, expected):
  original = 'dec_' + 'a' * 32
  assert store.record_input_request(control_run_id='run-bg_0', call_seq=1,
    decision_id=original, request_json='{"kind":"boolean","prompt":"Proceed?"}', requested_at=2.0) is None
  assert store.deliver_input_answer(original, 'sha256:a', 3.0)
  before_calls = store.unresolved_calls('run-bg_0')
  acknowledgements = []
  async def ack(seq, refusal):
    acknowledgements.append((seq, refusal))
  await handle_call_row_frame(
    dict(kind='input_answer_received', ack_seq=1, decision_id='dec_' + decision * 32,
         answer_digest='sha256:a', received_at=4.0),
    store=store, control_run_id='run-bg_2', acknowledge=ack,
    continuation=InputContinuationFacts(decision_id=original, chain=chain),
  )
  assert acknowledgements == [(1, expected)]
  row = store.input_requests('run-bg_0')[0]
  assert row['acknowledged_at'] == (4.0 if expected is None else None)
  assert row['acknowledged_by'] == ('run-bg_2' if expected is None else None)
  assert store.unresolved_calls('run-bg_0') == before_calls


@pytest.mark.parametrize('ack_first', [False, True])
def test_withdrawal_and_acknowledgement_first_writer_wins(store, ack_first):
  decision = 'dec_' + 'a' * 32
  assert store.record_input_request(control_run_id='run-bg_0', call_seq=1,
    decision_id=decision, request_json='{"kind":"boolean","prompt":"Proceed?"}', requested_at=2.0) is None
  assert store.deliver_input_answer(decision, 'sha256:a', 3.0)
  if ack_first:
    assert store.acknowledge_input_continuation('run-bg_1', decision, 'sha256:a', ('run-bg_0',), 4.0) is None
    before = store.input_requests('run-bg_0')
    assert store.withdraw_input_requests('run-bg_0', 5.0) == []
    assert store.input_requests('run-bg_0') == before
  else:
    assert store.withdraw_input_requests('run-bg_0', 4.0) == [decision]
    before = store.input_requests('run-bg_0')
    assert store.acknowledge_input_continuation('run-bg_1', decision, 'sha256:a', ('run-bg_0',), 5.0) == 'input_request_withdrawn'
    assert store.acknowledge_input_request('run-bg_0', 1, decision, 'sha256:a', 5.0) == 'input_request_withdrawn'
    assert store.input_requests('run-bg_0') == before
    assert store.withdraw_input_requests('run-bg_0', 6.0) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('delivered,digest,expected', [
  (False, 'sha256:a', 'input_answer_not_delivered'),
  (True, 'sha256:b', 'input_answer_digest_mismatch'),
])
async def test_continuation_lane_refuses_undelivered_and_mismatched_answers(store, delivered, digest, expected):
  decision = 'dec_' + 'a' * 32
  assert store.record_input_request(control_run_id='run-bg_0', call_seq=1,
    decision_id=decision, request_json='{"kind":"boolean","prompt":"Proceed?"}', requested_at=2.0) is None
  if delivered:
    assert store.deliver_input_answer(decision, 'sha256:a', 3.0)
  acknowledgements = []
  async def ack(seq, refusal):
    acknowledgements.append((seq, refusal))
  await handle_call_row_frame(
    dict(kind='input_answer_received', ack_seq=1, decision_id=decision,
         answer_digest=digest, received_at=4.0),
    store=store, control_run_id='run-bg_1', acknowledge=ack,
    continuation=InputContinuationFacts(decision_id=decision, chain=('run-bg_1', 'run-bg_0')),
  )
  assert acknowledgements == [(1, expected)]
  assert store.input_requests('run-bg_0')[0]['acknowledged_at'] is None
