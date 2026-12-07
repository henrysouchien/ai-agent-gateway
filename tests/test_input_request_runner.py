import asyncio
import pytest
from agent_gateway.call_row_lane import CURRENT_INPUT_CALL, CallReport, CallRowReporter
from .test_call_row_lane import _Owner, _store, _RUN, _product_risk_classes
from .test_runner_tool_execution import _RecordedDispatcher, _dispatch_runner, declared_read_effects, owner_session_host_policy
from agent_workflow_contracts.models import sha256_digest


@pytest.mark.parametrize('answered,in_flight,expected', [(True,False,[]), (False,False,[(1,'completed')]), (False,True,[])])
def test_input_closure_distinguishes_answer_error_and_cancel(answered, in_flight, expected):
  frames: list[dict[str, object]] = []
  runner = _dispatch_runner(_RecordedDispatcher([]))
  runner.bind_call_row_reporter(CallRowReporter(has_approval_channel=False, send_frame=frames.append))
  runner._report_call_closed(CallReport(1,None), in_flight=in_flight, began=True, input_answered=answered)
  assert [(frame["call_seq"], frame["outcome"]) for frame in frames] == expected


@pytest.mark.asyncio
async def test_refused_answer_acknowledgement_raises_named_terminal_error():
  from agent_gateway.runner_session_lifecycle import InputAnswerNotRecorded
  runner = _dispatch_runner(_RecordedDispatcher([]))
  runner.bind_call_row_reporter(CallRowReporter(has_approval_channel=False, send_frame=lambda frame: None))
  with pytest.raises(InputAnswerNotRecorded, match='^input_answer_not_recorded:'):
    await runner._acknowledge_input_answer(1, 'decision', 'digest')


@pytest.mark.asyncio
@pytest.mark.parametrize("lose_ack", [False, True])
async def test_answer_is_acknowledged_only_after_durable_tool_complete(tmp_path, lose_ack):
  from agent_gateway.runner_session_lifecycle import RunnerSessionLifecycleMixin, InputAnswerNotRecorded
  store = _store(tmp_path)
  owner = _Owner(store)
  answer = {'kind':'boolean','value':True}
  digest = sha256_digest(answer)
  decision = 'dec_'+'a'*32
  class Dispatcher(_RecordedDispatcher):
    async def dispatch(self, tool_id, tool_name, tool_input, *, call_index=0, allow_uncertain_mcp_replay=True, on_executed_prepared_call=None):
      assert CURRENT_INPUT_CALL.get() == (1, "tool-1")
      assert store.record_input_request(control_run_id=_RUN, call_seq=1, decision_id=decision, request_json='{"kind":"boolean","prompt":"Proceed?"}', requested_at=1.0) is None
      assert store.deliver_input_answer(decision, digest, 2.0)
      return await super().dispatch(tool_id, tool_name, tool_input, call_index=call_index)
  dispatcher = Dispatcher([({'decision_id':decision,'answer':answer,'answer_digest':digest},None)])
  runner = _dispatch_runner(dispatcher)
  reporter = owner.reporter_for_child(acknowledgement_wait_seconds=0.05)
  runner.bind_call_row_reporter(reporter)
  durable = []
  original_append = runner._append_durable_event
  async def append(event):
    await original_append(event)
    durable.append(event)
  runner._append_durable_event = append
  original_send = reporter._send_frame
  def send(frame):
    if frame['kind'] == 'input_answer_received':
      assert any(event.get('type') == 'tool_call_complete' for event in durable)
      assert store.unresolved_calls(_RUN)
      if lose_ack:
        async def drop_ack(call_seq: int, refusal: str | None) -> None:
          pass
        owner._acknowledge = drop_ack
    original_send(frame)
  reporter._send_frame = send
  if lose_ack:
    with pytest.raises(InputAnswerNotRecorded, match='^input_answer_not_recorded:'):
      await runner._execute_single_tool('tool-1','request_input',{}, {'tools':[]})
  else:
    await runner._execute_single_tool('tool-1','request_input',{}, {'tools':[]})
  await owner.settled()
  assert [frame['kind'] for frame in owner.frames] == ['call_intent','input_answer_received']
  assert CURRENT_INPUT_CALL.get() is None
  assert store.input_requests(_RUN)[0]['acknowledged_at'] is not None


def test_task_terminal_reports_unrecorded_answer_prefix():
  from agent_gateway.runner_session_lifecycle import InputAnswerNotRecorded
  from agent_gateway.runner_session_events import terminal_closure_decision
  failure = InputAnswerNotRecorded('input_answer_not_recorded: refused')
  decision = terminal_closure_decision(clean_detach_reason='completed',run_error=failure,terminal_event=None,server_terminal_cause=None)
  assert decision.terminal is not None
  assert decision.terminal['type'] == 'error'
  assert decision.terminal['error'].startswith('input_answer_not_recorded:')


@pytest.mark.asyncio
async def test_skill_terminal_retains_unrecorded_answer_exception_class():
  from agent_gateway.runner_session_lifecycle import InputAnswerNotRecorded
  from agent_gateway.skill_lifecycle import TopLevelSkillLifecycleMetadata
  terminals: list[dict[str, object]] = []
  async def finalize(terminal_event: dict[str, object]) -> bool:
    terminals.append(terminal_event)
    return True
  runner = _dispatch_runner(_RecordedDispatcher([]))
  runner._top_level_skill_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="skill-1", skill="review", scope="ticker", ticker="PCTY",
  )
  runner._top_level_skill_started_committed = True
  runner._prepare_final_top_level_skill_result = finalize
  await runner._prepare_top_level_skill_closure(run_error=InputAnswerNotRecorded('input_answer_not_recorded: refused'),clean_detach_reason='completed')
  assert terminals[0]['error_type'] == 'InputAnswerNotRecorded'
