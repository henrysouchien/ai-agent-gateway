import json
import sqlite3

import pytest
from agent_gateway.autonomous_run_store import AutonomousRunStore
from .test_autonomous_run_rows import _payload


@pytest.fixture
def store(tmp_path):
  result = AutonomousRunStore(tmp_path / 'runs.sqlite3')
  result.insert(_payload())
  result.record_call_intent(control_run_id='run-bg_0', call_seq=1, tool_call_id='call-1', tool_name='request_input', tool_risk='idempotent_write', intent_at=1.0)
  return result


def request(store, **overrides):
  arguments = dict(control_run_id='run-bg_0', call_seq=1, decision_id='dec_' + 'a' * 32, request_json=json.dumps({'kind':'boolean','prompt':'Proceed?'}), requested_at=2.0)
  arguments.update(overrides)
  return store.record_input_request(**arguments)


def test_request_and_answer_round_trip(store):
  assert request(store) is None
  assert request(store) == 'input_request_conflict'
  assert store.deliver_input_answer('dec_' + 'a' * 32, 'sha256:a', 3.0)
  assert store.deliver_input_answer('dec_' + 'a' * 32, 'sha256:a', 4.0)
  assert not store.deliver_input_answer('dec_' + 'a' * 32, 'sha256:b', 4.0)
  assert store.acknowledge_input_request('run-bg_0', 1, 'dec_' + 'a' * 32, 'sha256:b', 5.0) == 'input_answer_digest_mismatch'
  assert store.acknowledge_input_request('run-bg_0', 1, 'dec_' + 'a' * 32, 'sha256:a', 5.0) is None
  assert store.acknowledge_input_request('run-bg_0', 1, 'dec_' + 'a' * 32, 'sha256:a', 6.0) is None
  row = store.input_requests('run-bg_0')[0]
  assert row['delivered_at'] == 3.0
  assert row['acknowledged_at'] == 5.0
  assert store.unresolved_calls('run-bg_0') == []


@pytest.mark.parametrize('mutation', ['closed', 'wrong_tool', 'other_run'])
def test_request_guard(store, mutation):
  if mutation == 'closed':
    store.record_call_outcome(control_run_id='run-bg_0', call_seq=1, outcome='completed', outcome_at=2.0)
  elif mutation == 'wrong_tool':
    store._write("UPDATE autonomous_calls SET tool_name='other'", ())
  else:
    store._write("UPDATE autonomous_calls SET control_run_id='other'", ())
  assert request(store) == 'input_request_not_this_call'
  assert store.input_requests('run-bg_0') == []


def test_acknowledgement_rolls_back_if_call_already_closed(store):
  assert request(store) is None
  decision = 'dec_' + 'a' * 32
  assert store.acknowledge_input_request('run-bg_0', 1, decision, 'sha256:a', 3.0) == 'input_answer_not_delivered'
  assert store.deliver_input_answer(decision, 'sha256:a', 3.0)
  store.record_call_outcome(control_run_id='run-bg_0', call_seq=1, outcome='completed', outcome_at=4.0)
  assert store.acknowledge_input_request('run-bg_0', 1, decision, 'sha256:a', 5.0) == 'input_request_not_this_call'
  assert store.input_requests('run-bg_0')[0]['acknowledged_at'] is None


def test_older_store_gains_request_table_without_losing_runs(tmp_path):
  path = tmp_path / 'runs.sqlite3'
  store = AutonomousRunStore(path)
  store.insert(_payload())
  with sqlite3.connect(path) as connection:
    connection.execute('DROP TABLE autonomous_input_requests')
  reopened = AutonomousRunStore(path)
  row = reopened.row('bg_0')
  assert row is not None
  assert row.control_run_id == 'run-bg_0'
  assert reopened.input_requests('run-bg_0') == []


@pytest.mark.parametrize('assignments', [
  "answer_digest='digest'",
  "delivered_at=1",
  "acknowledged_at=1",
  "acknowledged_by='run-bg_0'",
  "acknowledged_at=1, acknowledged_by='run-bg_0'",
  "call_seq=0",
])
def test_request_table_rejects_inconsistent_facts(store, assignments):
  assert request(store) is None
  with sqlite3.connect(store.path) as connection:
    with pytest.raises(sqlite3.IntegrityError):
      connection.execute('UPDATE autonomous_input_requests SET ' + assignments)


def test_input_requests_read_complete_two_hop_registry_chain(store):
  chain = {'run-bg_2':'run-bg_1','run-bg_1':'run-bg_0','run-bg_0':None}
  for index in range(3):
    run_id = f'run-bg_{index}'
    if index:
      store.insert(_payload(task_id=f'bg_{index}'))
      store.record_call_intent(control_run_id=run_id,call_seq=1,tool_call_id=f'call-{index}',tool_name='request_input',tool_risk='idempotent_write',intent_at=1.0)
    assert request(store,control_run_id=run_id,decision_id='dec_'+str(index)*32) is None
  rows = store.input_requests_for_chain('run-bg_2',chain.__getitem__)
  assert [row['control_run_id'] for row in rows] == ['run-bg_0','run-bg_1','run-bg_2']


@pytest.mark.parametrize('failure', ['missing','unreadable'])
def test_input_chain_refuses_an_unreadable_predecessor(store,failure):
  from agent_gateway.autonomous_run_store import InputRequestReadRefused
  assert request(store) is None
  def predecessor(run_id):
    if run_id == 'tip':
      return 'run-bg_0'
    if failure == 'missing':
      raise KeyError(run_id)
    raise OSError('registry record cannot be read')
  with pytest.raises(InputRequestReadRefused) as refused:
    store.input_requests_for_chain('tip',predecessor)
  assert refused.value.reason == 'unreadable'
  assert refused.value.control_run_id == 'run-bg_0'


@pytest.mark.parametrize("predecessor_state", ["readable", "missing", "unreadable"])
def test_input_chain_without_additive_table_reads_no_requests(store, predecessor_state):
  with sqlite3.connect(store.path) as connection:
    connection.execute('DROP TABLE autonomous_input_requests')
  def predecessor(run_id):
    if predecessor_state == "missing":
      raise KeyError(run_id)
    if predecessor_state == "unreadable":
      raise ValueError("unreadable predecessor")
    return None
  assert store.input_requests_for_chain('run-bg_0', predecessor) == []


def test_input_chain_cycle_refuses_instead_of_reading_a_prefix(store):
  from agent_gateway.autonomous_run_store import InputRequestReadRefused
  chain = {'run-bg_0':'run-bg_1','run-bg_1':'run-bg_0'}
  with pytest.raises(InputRequestReadRefused) as refused:
    store.input_requests_for_chain('run-bg_0',chain.__getitem__)
  assert refused.value.reason == 'unreadable'


@pytest.mark.parametrize("quarantined", [False, True])
@pytest.mark.parametrize("with_request", [False, True])
def test_resolved_chain_keeps_quarantined_links_requests(store, quarantined, with_request):
  store.insert(_payload(task_id="bg_1", resumed_from="run-bg_0", manifest_version=0))
  store.insert(_payload(task_id="bg_2", resumed_from="run-bg_1"))
  assert request(store) is None
  if with_request:
    assert store.record_call_intent(
      control_run_id="run-bg_1", call_seq=1, tool_call_id="old-call",
      tool_name="request_input", tool_risk="idempotent_write", intent_at=1.0,
    )
    assert request(store, control_run_id="run-bg_1", decision_id="dec_" + "b" * 32) is None
  if quarantined:
    store.quarantine("bg_1")
  def predecessor(run_id):
    return {"run-bg_2": "run-bg_1", "run-bg_1": "run-bg_0", "run-bg_0": None}[run_id]
  rows = store.input_requests_for_chain("run-bg_2", predecessor)
  expected = ["run-bg_0", "run-bg_1"] if with_request else ["run-bg_0"]
  assert [row["control_run_id"] for row in rows] == expected
  assert all(row["acknowledged_at"] is None for row in rows)


def test_older_request_table_gains_withdrawal_without_changing_call(store):
  assert request(store) is None
  before_calls = store.unresolved_calls('run-bg_0')
  with sqlite3.connect(store.path) as connection:
    connection.execute('ALTER TABLE autonomous_input_requests DROP COLUMN withdrawn_at')
  reopened = AutonomousRunStore(store.path)
  assert reopened.input_requests('run-bg_0')[0]['withdrawn_at'] is None
  decision = 'dec_' + 'a' * 32
  assert reopened.withdraw_input_requests('run-bg_0', 3.0) == [decision]
  assert reopened.input_requests('run-bg_0')[0]['withdrawn_at'] == 3.0
  assert reopened.unresolved_calls('run-bg_0') == before_calls
