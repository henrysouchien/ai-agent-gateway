from types import SimpleNamespace
import pytest
from agent_gateway.control_plane.runs_models import AutonomousInputAnswer
from agent_gateway.named_refusal import NamedRefusal
from .test_autonomous_runner import _live_skill_run, _pause_owner_session, _inbox_lines, USER_ID


@pytest.fixture
def live(tmp_path):
  registry, record = _live_skill_run(tmp_path)
  from agent_workflow_contracts.ids import parse_job_id
  record.job_id = parse_job_id("job_" + "a" * 32)
  store = registry._run_store
  store.record_call_intent(control_run_id=record.control_run_id,call_seq=1,tool_call_id='call-1',tool_name='request_input',tool_risk='idempotent_write',intent_at=1.0)
  decision = 'dec_'+'a'*32
  assert store.record_input_request(control_run_id=record.control_run_id,call_seq=1,decision_id=decision,request_json='{"kind":"boolean","prompt":"Proceed?"}',requested_at=2.0) is None
  return registry,record,AutonomousInputAnswer(decision_id=decision,tool_call_id='call-1',answer={'kind':'boolean','value':True})


@pytest.mark.asyncio
async def test_answer_inbox_replay_and_different_answer_refusal(live):
  from agent_gateway.control_plane.runs_helpers import answer_autonomous_input_request, _input_requests
  registry,record,answer = live
  first = await registry.send_operator_answer(record.control_run_id,user_id=USER_ID,channel=record.channel,answer=answer)
  second = await registry.send_operator_answer(record.control_run_id,user_id=USER_ID,channel=record.channel,answer=answer)
  assert first['delivery_status'] == 'delivered'
  assert second['delivery_status'] == 'duplicate'
  assert len(_inbox_lines(record)) == 1
  with pytest.raises(ValueError):
    await registry.send_operator_answer(record.control_run_id,user_id=USER_ID,channel=record.channel,answer=answer.model_copy(update={'answer':{'kind':'boolean','value':False}}))
  assert len(_inbox_lines(record)) == 1
  assert _input_requests(record, registry)[0].delivered
  assert _input_requests(record, registry)[0].acknowledged_at is None


@pytest.mark.asyncio
async def test_live_owner_answer_and_acknowledged_replay(live):
  from agent_gateway.control_plane.runs_helpers import answer_autonomous_input_request, _input_requests
  registry,record,answer = live
  session = _pause_owner_session()
  session.channel = record.channel
  result = await answer_autonomous_input_request(registry,session,SimpleNamespace(),record.control_run_id,answer)
  assert result.delivery_status == 'delivered'
  row = registry._run_store.input_requests(record.control_run_id)[0]
  assert registry._run_store.acknowledge_input_request(record.control_run_id,1,answer.decision_id,row['answer_digest'],4.0) is None
  record.state = 'interrupted'
  result = await answer_autonomous_input_request(registry,session,SimpleNamespace(),record.control_run_id,answer)
  assert result.delivery_status == 'duplicate'


def test_withdrawn_request_is_retained_at_owner_read(live):
  from agent_gateway.control_plane.runs_helpers import answer_autonomous_input_request, _input_requests
  registry,record,answer = live
  assert len(_input_requests(record, registry)) == 1
  registry._run_store.record_call_outcome(control_run_id=record.control_run_id,call_seq=1,outcome='completed',outcome_at=3.0)
  rows = _input_requests(record, registry)
  assert len(rows) == 1
  assert rows[0].state == 'withdrawn'
  assert rows[0].answer_digest is None


def test_resume_notification_is_not_answer_acknowledgement(live):
  from agent_gateway.control_plane.runs_helpers import answer_autonomous_input_request, _input_requests
  registry,record,answer = live
  record.event_lines.append({'type':'run_resumed','request_id':answer.decision_id})
  assert _input_requests(record, registry)[0].acknowledged_at is None


@pytest.mark.asyncio
async def test_missing_predecessor_is_unreadable_on_get_and_list_but_answer_refuses(live):
  from agent_gateway.control_plane.runs_helpers import read_autonomous_run, list_autonomous_runs, answer_autonomous_input_request
  registry,record,answer = live
  record.resumed_from = 'absent-predecessor'
  session = _pause_owner_session()
  session.channel = record.channel
  run = await read_autonomous_run(registry,session,SimpleNamespace(),record.control_run_id)
  listed = await list_autonomous_runs(registry,session,SimpleNamespace(),channel=record.channel)
  assert run.input_requests == [] and run.input_requests_status == 'unreadable'
  assert len(listed) == 1 and listed[0].input_requests_status == 'unreadable'
  with pytest.raises(NamedRefusal):
    await answer_autonomous_input_request(registry,session,SimpleNamespace(),record.control_run_id,answer)
  assert _inbox_lines(record) == []


@pytest.mark.asyncio
async def test_jobless_run_does_not_walk_input_chain(tmp_path,monkeypatch):
  from agent_gateway.control_plane.runs_helpers import read_autonomous_run
  registry,record = _live_skill_run(tmp_path)
  assert record.job_id is None
  record.resumed_from = 'absent-predecessor'
  def no_walk(*args):
    raise AssertionError('a jobless run must not walk the input-request chain')
  monkeypatch.setattr(registry._run_store,'input_requests_for_chain',no_walk)
  session = _pause_owner_session()
  session.channel = record.channel
  run = await read_autonomous_run(registry,session,SimpleNamespace(),record.control_run_id)
  assert run.input_requests == [] and run.input_requests_status == 'ok'


@pytest.mark.asyncio
@pytest.mark.parametrize("with_request", [False, True])
@pytest.mark.parametrize("quarantined", [False, True])
async def test_declined_predecessor_stored_rows_still_reach_public_read(live, with_request, quarantined):
  from .test_autonomous_run_rows import _payload
  from agent_gateway.control_plane.runs_helpers import read_autonomous_run
  registry, record, answer = live
  store = registry._run_store
  predecessor = "run-bg_99"
  store.insert(_payload(task_id="bg_99", manifest_version=0, resumed_from=None))
  if with_request:
    assert store.record_call_intent(
      control_run_id=predecessor, call_seq=1, tool_call_id="old-call",
      tool_name="request_input", tool_risk="idempotent_write", intent_at=1.0,
    )
    assert store.record_input_request(
      control_run_id=predecessor, call_seq=1, decision_id="dec_" + "b" * 32,
      request_json='{"kind":"boolean","prompt":"Old question?"}', requested_at=2.0,
    ) is None
  if quarantined:
    assert store.quarantine("bg_99")
  assert registry._find_by_control_run_id(predecessor) is None
  record.resumed_from = predecessor
  session = _pause_owner_session()
  session.channel = record.channel
  result = await read_autonomous_run(registry, session, SimpleNamespace(), record.control_run_id)
  assert result.input_requests_status == "ok"
  assert [row.control_run_id for row in result.input_requests] == (
    [predecessor, record.control_run_id] if with_request else [record.control_run_id]
  )
  assert all(row.acknowledged_at is None for row in result.input_requests)


@pytest.mark.asyncio
async def test_corrupt_question_json_is_unreadable_not_an_unhandled_read(live):
  import sqlite3
  from agent_gateway.control_plane.runs_helpers import read_autonomous_run
  registry, record, answer = live
  with sqlite3.connect(registry._run_store.path) as connection:
    connection.execute("UPDATE autonomous_input_requests SET request_json='{'")
  session = _pause_owner_session()
  session.channel = record.channel
  result = await read_autonomous_run(registry, session, SimpleNamespace(), record.control_run_id)
  assert result.input_requests_status == "unreadable"
  assert result.input_requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("field", [{}, {"resumed_from": None}, {"resumed_from": 123}])
async def test_stored_predecessor_uses_manifest_string_contract(live, field):
  from .test_autonomous_run_rows import _payload
  from agent_gateway.control_plane.runs_helpers import read_autonomous_run
  registry, record, answer = live
  predecessor = "run-bg_99"
  registry._run_store.insert(_payload(task_id="bg_99", manifest_version=0, **field))
  record.resumed_from = predecessor
  session = _pause_owner_session()
  session.channel = record.channel
  result = await read_autonomous_run(registry, session, SimpleNamespace(), record.control_run_id)
  assert result.input_requests_status == ("unreadable" if field.get("resumed_from") is not None else "ok")
  assert len(result.input_requests) == (0 if field.get("resumed_from") is not None else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_value", [True, False])
async def test_quota_refusal_keeps_answer_undelivered_and_retryable(live, monkeypatch, retry_value):
  import agent_gateway.autonomous_runner as runner
  registry, record, answer = live
  limit = runner.AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT
  monkeypatch.setattr(runner, "AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT", 1)
  with pytest.raises(RuntimeError, match="aggregate byte quota"):
    await registry.send_operator_answer(record.control_run_id, user_id=USER_ID, channel=record.channel, answer=answer)
  row = registry._run_store.input_requests(record.control_run_id)[0]
  assert row["delivered_at"] is None
  assert row["answer_digest"] is None
  assert _inbox_lines(record) == []
  monkeypatch.setattr(runner, "AUTONOMOUS_OPERATOR_AGGREGATE_BYTES_LIMIT", limit)
  retry = answer.model_copy(update={"answer": {"kind": "boolean", "value": retry_value}})
  result = await registry.send_operator_answer(record.control_run_id, user_id=USER_ID, channel=record.channel, answer=retry)
  assert result["delivery_status"] == "delivered"
  assert registry._run_store.input_requests(record.control_run_id)[0]["delivered_at"] is not None
  assert _inbox_lines(record)[0]["answer"] == retry.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", ['{}', '{"kind":"boolean","prompt":"Proceed?","extra":1}', '{"kind":"unknown","prompt":"Proceed?"}'])
async def test_invalid_stored_question_is_unreadable(live, stored):
  import sqlite3
  from agent_gateway.control_plane.runs_helpers import read_autonomous_run, list_autonomous_runs
  registry, record, _ = live
  with sqlite3.connect(registry._run_store.path) as connection:
    connection.execute("UPDATE autonomous_input_requests SET request_json=?", (stored,))
  session = _pause_owner_session()
  session.channel = record.channel
  result = await read_autonomous_run(registry, session, SimpleNamespace(), record.control_run_id)
  listed = await list_autonomous_runs(registry, session, SimpleNamespace(), channel=record.channel)
  assert result.input_requests_status == "unreadable"
  assert result.input_requests == []
  assert listed[0].input_requests_status == "unreadable"


@pytest.mark.parametrize("requested", [
  {"kind": "boolean", "prompt": "Proceed?"},
  {"kind": "text", "prompt": "Which assumption?", "max_length": 64},
  {"kind": "choice", "prompt": "Which case?", "options": ["base", "upside"]},
  {"kind": "number", "prompt": "What rate?", "minimum": 0.0, "maximum": 1.0},
])
def test_owner_read_parses_closed_request_and_preserves_wire_shape(live, requested):
  import json
  import sqlite3
  from pydantic import ValidationError
  from agent_gateway.control_plane.runs_helpers import _input_requests
  from agent_gateway.control_plane.runs_models import InputRequestResponse
  registry, record, _ = live
  with sqlite3.connect(registry._run_store.path) as connection:
    connection.execute("UPDATE autonomous_input_requests SET request_json=?", (json.dumps(requested),))
  [result] = _input_requests(record, registry)
  assert result.request.kind == requested["kind"]
  wire = result.model_dump(mode="json")
  assert wire["request"] == requested
  assert InputRequestResponse.model_validate_json(json.dumps(wire)).request == result.request
  with pytest.raises(ValidationError):
    InputRequestResponse.model_validate_json(json.dumps({**wire, "extra": 1}))


@pytest.mark.asyncio
async def test_quarantined_ancestor_uses_same_parent_for_read_and_ack(live):
  from .test_autonomous_run_rows import _payload
  from agent_gateway.call_row_lane import InputContinuationFacts, handle_call_row_frame
  from agent_gateway.control_plane.runs_helpers import _input_requests
  registry, record, answer = live
  store = registry._run_store
  predecessor = 'run-bg_99'
  store.insert(_payload(task_id='bg_99', manifest_version=0, resumed_from=None))
  assert store.quarantine('bg_99')
  record.resumed_from = predecessor
  assert _input_requests(record, registry)[0].decision_id == answer.decision_id
  chain = [record.control_run_id]
  parent = registry.input_request_parent(record.control_run_id)
  while parent is not None:
    chain.append(parent)
    parent = registry.input_request_parent(parent)
  assert chain == [record.control_run_id, predecessor]
  assert store.deliver_input_answer(answer.decision_id, 'sha256:a', 3.0)
  replies = []
  async def acknowledge(seq, refusal):
    replies.append((seq, refusal))
  await handle_call_row_frame(
    dict(kind='input_answer_received', ack_seq=1, decision_id=answer.decision_id,
      answer_digest='sha256:a', received_at=4.0),
    store=store, control_run_id=record.control_run_id, acknowledge=acknowledge,
    continuation=InputContinuationFacts(decision_id=answer.decision_id, chain=tuple(chain)),
  )
  assert replies == [(1, None)]
  assert _input_requests(record, registry)[0].state == 'acknowledged'
