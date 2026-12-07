import asyncio
from types import SimpleNamespace

import pytest
from agent_workflow_contracts.ids import parse_job_id
from agent_gateway.control_plane.runs_helpers import (
  resume_autonomous_run, answer_autonomous_input_request, autonomous_run_resumable,
)
from agent_gateway.control_plane.runs_models import AutonomousInputAnswer, AutonomousResumeRequest
from agent_gateway.named_refusal import NamedRefusal
from .test_autonomous_runner import (
  _fake_subprocess_ownership_and_event_channel, _start_and_capture_env, _registry,
  _pause_owner_session, _read_manifest, _replace_manifest_payload,
  _TOOL_ANSWER,
)


async def stopped_task(monkeypatch, tmp_path, *, skill=False):
  from agent_gateway import autonomous_runner
  from .test_autonomous_runner import _FAKE_PROCESSES
  signal_group = autonomous_runner._signal_process_group
  def probe_group(group, signal):
    process = _FAKE_PROCESSES.get(group)
    if signal == 0 and process is not None and process.returncode is not None:
      raise ProcessLookupError(group)
    signal_group(group, signal)
  monkeypatch.setattr(autonomous_runner, '_signal_process_group', probe_group)
  monkeypatch.setenv('AGENT_SESSION_LOG_LAYOUT', 'v2')
  monkeypatch.setenv('AGENT_SESSION_LOG_BASE_DIR', str(tmp_path / 'session-logs'))
  (tmp_path / 'session-logs').mkdir(mode=0o700)
  await _start_and_capture_env(monkeypatch, tmp_path, start_overrides={
    'job_id': parse_job_id('job_' + 'a' * 32), 'channel': 'cli',
    **({'mode': 'skill', 'task': None, 'skill': 'risk.scan'} if skill else {}),
  })
  manifest = _read_manifest(tmp_path)
  manifest["launch_tool_answer"] = _TOOL_ANSWER
  _replace_manifest_payload(tmp_path, manifest)
  registry = _registry(tmp_path)
  source = registry._tasks['bg_0']
  source.state = 'interrupted'
  assert source.session_log_authority is not None
  assert source.session_log_authority.layout == 'v2'
  assert _read_manifest(tmp_path)['launch_session_log_authority'] == source.session_log_authority.receipt()
  store = registry._run_store
  assert store.record_call_intent(control_run_id=source.control_run_id, call_seq=1,
    tool_call_id='call-1', tool_name='request_input', tool_risk='idempotent_write', intent_at=1.0)
  answer = AutonomousInputAnswer(decision_id='dec_' + 'a' * 32, tool_call_id='call-1',
    answer={'kind': 'boolean', 'value': True})
  assert store.record_input_request(control_run_id=source.control_run_id, call_seq=1,
    decision_id=answer.decision_id, request_json='{"kind":"boolean","prompt":"Proceed?"}', requested_at=2.0) is None
  return registry, source, answer


@pytest.mark.asyncio
async def test_task_input_resume_once_per_source_and_crashed_successor(monkeypatch, tmp_path):
  registry, source, answer = await stopped_task(monkeypatch, tmp_path)
  session = _pause_owner_session()
  assert autonomous_run_resumable(source) is False
  request = AutonomousResumeRequest(input_answer=answer, request_id=answer.decision_id)
  first, replay = await asyncio.gather(*(
    resume_autonomous_run(registry, session, SimpleNamespace(), source.control_run_id, request)
    for _ in range(2)
  ))
  assert first.run_id == replay.run_id
  successor = registry._find_by_control_run_id(first.run_id)
  assert successor is not None
  await registry.wait(successor.task_id, timeout_sec=1)
  successor.state = 'interrupted'
  second, second_replay = await asyncio.gather(*(
    resume_autonomous_run(registry, session, SimpleNamespace(), successor.control_run_id, request)
    for _ in range(2)
  ))
  assert second.run_id == second_replay.run_id != first.run_id
  last = registry._find_by_control_run_id(second.run_id)
  assert last is not None
  await registry.wait(last.task_id, timeout_sec=1)
  assert last.resumed_from == successor.control_run_id
  assert last.resumed_input_decision_id == answer.decision_id
  assert last.launch_approval_settings == source.launch_approval_settings
  assert last.context is None
  assert last.launch_input_continuation is not None
  assert source.session_log_authority is not None
  assert last.launch_input_continuation['session_log_path'] == source.session_log_authority.active_path
  assert registry._run_store.input_requests(source.control_run_id)[0]['acknowledged_at'] is None
  restarted = _registry(tmp_path)
  assert restarted._tasks[last.task_id].resumed_input_decision_id == answer.decision_id
  assert restarted._tasks[last.task_id].session_log_authority == last.session_log_authority


@pytest.mark.asyncio
@pytest.mark.parametrize('missing', ['authority', 'legacy', 'pin', 'approval', 'pending_approval', 'parked_call'])
async def test_input_resume_refuses_missing_authority_pin_and_approval(monkeypatch, tmp_path, missing):
  registry, source, answer = await stopped_task(monkeypatch, tmp_path)
  if missing == 'authority':
    source.session_log_authority = None
  elif missing == 'legacy':
    manifest = _read_manifest(tmp_path)
    manifest.pop('launch_session_log_authority')
    manifest['session_log_authority'] = {'layout': 'v1', 'base_path': str(tmp_path / 'sessions')}
    _replace_manifest_payload(tmp_path, manifest)
    registry = _registry(tmp_path)
    source = registry._tasks[source.task_id]
    assert source.session_log_authority is None
  elif missing == 'pin':
    source.launch_approval_settings = None
  elif missing == 'approval':
    source.state = 'awaiting_approval'
  elif missing == 'pending_approval':
    source.approval_continuation = {'approval_id': 'pending'}
  else:
    registry._run_store.record_call_intent(
      control_run_id=source.control_run_id, call_seq=2, tool_call_id='parked',
      tool_name='memory_write', tool_risk='idempotent_write', intent_at=1.0,
    )
    assert registry._run_store.record_call_parked(
      control_run_id=source.control_run_id, call_seq=2, approval_id='pending',
    )
  expected = {
    'authority': 'input_continuation_missing_v2_session_log_authority',
    'legacy': 'input_continuation_missing_v2_session_log_authority',
    'pin': 'input_continuation_missing_approval_settings_pin',
    'approval': 'input_continuation_pending_approval',
    'pending_approval': 'input_continuation_pending_approval',
    'parked_call': 'input_continuation_pending_approval',
  }[missing]
  with pytest.raises(NamedRefusal, match=expected) as refused:
    await answer_autonomous_input_request(registry, _pause_owner_session(), SimpleNamespace(), source.control_run_id, answer)
  assert refused.value.code == "not_restorable"
  assert str(refused.value) == expected
  assert len(registry._tasks) == 1
  assert registry._run_store.input_requests(source.control_run_id)[0]['acknowledged_at'] is None


@pytest.mark.asyncio
async def test_prose_resume_refused_and_answer_replay_reuses_source(monkeypatch, tmp_path):
  registry, source, answer = await stopped_task(monkeypatch, tmp_path, skill=True)
  source.skill_resume_allowed = True
  assert autonomous_run_resumable(source)
  session = _pause_owner_session()
  from agent_gateway.approval_store import SQLiteApprovalStore
  policy_dir = tmp_path / 'policy'
  policy_dir.mkdir(mode=0o700)
  app_state = SimpleNamespace(gateway_approval_store=SQLiteApprovalStore(policy_dir / 'approvals.db'))
  with pytest.raises(NamedRefusal, match='open input request'):
    await resume_autonomous_run(registry, session, app_state, source.control_run_id,
      AutonomousResumeRequest(message='continue'))
  first = await answer_autonomous_input_request(registry, session, SimpleNamespace(), source.control_run_id, answer)
  successor = registry._find_by_control_run_id(first.run.run_id)
  assert successor is not None
  successor.state = 'running'
  replay = await answer_autonomous_input_request(registry, session, SimpleNamespace(), source.control_run_id, answer)
  assert first.run.run_id == replay.run.run_id
  assert len(registry._tasks) == 2
  assert first.run.kind == "autonomous"
  await registry.wait(first.run.task_id, timeout_sec=1)
  successor = registry._find_by_control_run_id(first.run.run_id)
  assert successor is not None
  successor.state = 'interrupted'
  continued = await answer_autonomous_input_request(registry, session, SimpleNamespace(), source.control_run_id, answer)
  assert continued.run.kind == "autonomous"
  assert continued.run.resumed_from == successor.control_run_id
  assert len(registry._tasks) == 3
  await registry.wait(continued.run.task_id, timeout_sec=1)


@pytest.mark.asyncio
async def test_owner_reports_all_states_and_rejects_different_acknowledged_answer(monkeypatch, tmp_path):
  from agent_gateway.control_plane.runs_helpers import _input_requests
  from agent_workflow_contracts.models import sha256_digest
  registry, source, answer = await stopped_task(monkeypatch, tmp_path)
  store = registry._run_store
  assert _input_requests(source, registry)[0].state == 'pending'
  digest = sha256_digest({'kind': 'boolean', 'value': True})
  assert store.deliver_input_answer(answer.decision_id, digest, 3.0)
  assert _input_requests(source, registry)[0].state == 'delivered'
  assert store.acknowledge_input_request(source.control_run_id, 1, answer.decision_id, digest, 4.0) is None
  assert _input_requests(source, registry)[0].state == 'acknowledged'
  assert _input_requests(source, registry)[0].answer_digest == digest
  result = await answer_autonomous_input_request(registry, _pause_owner_session(), SimpleNamespace(), source.control_run_id, answer)
  assert result.delivery_status == 'duplicate'
  different = answer.model_copy(update={'answer': {'kind': 'boolean', 'value': False}})
  with pytest.raises(NamedRefusal, match='input_answer_digest_mismatch'):
    await answer_autonomous_input_request(registry, _pause_owner_session(), SimpleNamespace(), source.control_run_id, different)


@pytest.mark.asyncio
async def test_owner_reports_withdrawn_question(monkeypatch, tmp_path):
  from agent_gateway.control_plane.runs_helpers import _input_requests
  registry, source, answer = await stopped_task(monkeypatch, tmp_path)
  assert registry.withdraw_input_requests(source.control_run_id) == [answer.decision_id]
  assert _input_requests(source, registry)[0].state == 'withdrawn'
  with pytest.raises(NamedRefusal, match='withdrawn'):
    await answer_autonomous_input_request(registry, _pause_owner_session(), SimpleNamespace(), source.control_run_id, answer)


@pytest.mark.asyncio
@pytest.mark.parametrize("admitted", [False, True])
async def test_an_answerless_input_source_requires_an_admitted_grant(
  monkeypatch, tmp_path, admitted,
):
  from agent_gateway.control_plane.runs_helpers import _input_requests
  from agent_workflow_contracts.models import AdmittedResearchBinding, AdmittedTenant
  from .test_autonomous_launch_envelope import _admitted_authority
  from .test_autonomous_runner import TENANT_ID, USER_ID

  registry, source, answer = await stopped_task(monkeypatch, tmp_path)
  source.launch_tool_answer = None
  if admitted:
    assert source.capability_bind is not None
    wire, authority = _admitted_authority(source.capability_bind)
    source.admitted_context = wire.model_copy(update={
      "tenant": AdmittedTenant(tenant_id=TENANT_ID, storage_id=USER_ID, role="owner"),
      "research_binding": AdmittedResearchBinding(),
    })
    source.tool_authority = authority

  if admitted:
    result = await answer_autonomous_input_request(
      registry, _pause_owner_session(), SimpleNamespace(), source.control_run_id, answer,
    )
    assert result.delivery_status == "continued"
    successor = registry._find_by_control_run_id(result.run.run_id)
    assert successor is not None
    await registry.wait(successor.task_id, timeout_sec=1)
    assert successor.admitted_context == source.admitted_context
    assert successor.launch_tool_answer is None
    assert successor.control_run_id in source.resumed_as
    return

  with pytest.raises(NamedRefusal, match="input_continuation_missing_tool_answer") as refused:
    await answer_autonomous_input_request(
      registry, _pause_owner_session(), SimpleNamespace(), source.control_run_id, answer,
    )
  assert refused.value.http_status == 409
  assert refused.value.code == "not_restorable"
  assert source.state == "failed"
  assert source.error is not None and "tool_answer_unpinned" in source.error
  assert source.completed_at is not None
  assert _input_requests(source, registry)[0].state == "withdrawn"
  row = registry._run_store.input_requests(source.control_run_id)[0]
  assert row["answer_digest"] is None and row["delivered_at"] is None
  assert row["acknowledged_at"] is None
  manifest = _read_manifest(tmp_path)
  assert manifest["state"] == "failed" and manifest["error"] == source.error
  assert manifest.get("launch_tool_answer") is None
  assert len(registry._tasks) == 1


@pytest.mark.asyncio
async def test_start_failure_unpins_answer_for_corrected_retry(monkeypatch, tmp_path):
  from dataclasses import replace
  registry, source, answer = await stopped_task(monkeypatch, tmp_path)
  authority = source.session_log_authority
  assert authority is not None
  other = tmp_path / 'session-logs' / 'other-root'
  other.mkdir()
  source.session_log_authority = replace(authority,
    root_path=str(other), active_path=str(other / 'session.jsonl'),
    meta_path=str(other / 'session.meta.json'))
  with pytest.raises(ValueError, match='outside session-log root'):
    await answer_autonomous_input_request(registry, _pause_owner_session(), SimpleNamespace(), source.control_run_id, answer)
  row = registry._run_store.input_requests(source.control_run_id)[0]
  assert row['answer_digest'] is None
  assert row['delivered_at'] is None
  source.session_log_authority = authority
  corrected = answer.model_copy(update={'answer': {'kind': 'boolean', 'value': False}})
  result = await answer_autonomous_input_request(registry, _pause_owner_session(), SimpleNamespace(), source.control_run_id, corrected)
  assert result.delivery_status == 'continued'
  assert result.run.kind == "autonomous"
  await registry.wait(result.run.task_id, timeout_sec=1)


@pytest.mark.parametrize('mutation', ['extra', 'missing', 'path', 'answer', 'approval'])
def test_input_continuation_envelope_validation(mutation):
  from dataclasses import replace
  from gateway_test_support.autonomous_launch_test_support import _workload
  continuation: dict[str, object] = dict(decision_id='dec_'+'a'*32, tool_call_id='call-1',
    answer={'kind':'boolean','value':True}, session_log_path='/tmp/session.jsonl')
  if mutation == 'extra':
    continuation['extra'] = True
  elif mutation == 'missing':
    del continuation['tool_call_id']
  elif mutation == 'path':
    continuation['session_log_path'] = 1
  elif mutation == 'answer':
    continuation['answer'] = []
  expected = {'extra': 'invalid input continuation fields', 'missing': 'invalid input continuation fields',
    'path': 'invalid input continuation session log', 'answer': 'validation error',
    'approval': 'one continuation kind per successor'}[mutation]
  with pytest.raises(ValueError, match=expected):
    replace(_workload(mode='task', task='resume'), input_continuation=continuation,
      approval_continuation={} if mutation == 'approval' else None)


def test_input_continuation_signed_envelope_refuses_outside_root(tmp_path):
  from dataclasses import replace
  from gateway_test_support.autonomous_launch_test_support import _workload, _bind, _control_authority, _ordinary_session_authority
  from agent_gateway.agent_session_log_layout import AutonomousSessionLogAuthority, derive_v2_agent_session_log_paths
  from agent_gateway.autonomous_launch_envelope import sign_autonomous_launch_envelope
  root, active, meta, digest = derive_v2_agent_session_log_paths(str(tmp_path),
    tenant='tenant-ordinary', owner='42', workload_profile='analyst', provider='anthropic', provider_session_epoch=None)
  authority = AutonomousSessionLogAuthority(layout='v2', provider_session_epoch=None, base_path=str(tmp_path),
    root_path=str(root), root_device=1, root_inode=1, active_path=str(active), active_device=1, active_inode=1,
    meta_path=str(meta), meta_device=1, meta_inode=1, storage_identity_digest=digest)
  workload = replace(_workload(mode='task', task='resume'), session_log_authority=authority,
    input_continuation=dict(decision_id='dec_'+'a'*32, tool_call_id='call-1',
      answer={'kind':'boolean','value':True}, session_log_path=str(tmp_path / 'outside.jsonl')))
  with pytest.raises(ValueError, match='input continuation outside admitted session-log root'):
    sign_autonomous_launch_envelope('launch-envelope-test-secret-at-least-32-bytes', task_id='bg_7',
      control_run_id='run-7', owner_user_id='42', channel_id='12'*32, bind=_bind(), workload=workload,
      control_authority=_control_authority(), session_authority=_ordinary_session_authority(),
      now_ns=1_800_000_000_000_000_000, nonce='0123456789abcdef0123456789abcdef')
