import pytest
from agent_gateway.completion_reads import UnresolvedCall


@pytest.mark.parametrize('risk', ['idempotent_write','side_effecting'])
def test_input_call_outcome_is_decided_without_a_process_effect(risk):
  call = UnresolvedCall(tool_call_id='call-1',tool_name='request_input',tool_risk=risk,approval='not_gated')
  assert call.outcome_decided()
  other = call.model_copy(update={'tool_name':'external_write'})
  assert not other.outcome_decided()


@pytest.mark.parametrize('basis', ['confirmed_kill','observed_empty'])
def test_reaped_waiting_input_has_no_live_children_or_unknown_call(basis):
  from .test_completion_reads import _reap, _read
  from agent_gateway.completion_reads import ProcessReap
  call = UnresolvedCall(tool_call_id='call-1',tool_name='request_input',tool_risk='idempotent_write',approval='not_gated')
  reap = _reap(fenced=basis == 'confirmed_kill',calls=[call])
  if basis == 'observed_empty':
    reap = reap.model_copy(update={'group_observation':'observed_empty'})
  assert ProcessReap.model_validate_json(reap.model_dump_json()).schema_version == 3
  completion = _read(reap)
  assert completion.consistency == 'current'
  assert completion.unknown_calls == []
  assert completion.children is not None
  assert completion.children['coverage'] == 'current'
  assert completion.children['live_count'] == 0
