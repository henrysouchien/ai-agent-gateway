"""Build lineage of a ``run_agent`` child: the job, control run, skill run and call it carries."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from agent_gateway.approval_policy import RunContext
from agent_gateway.mcp_client import McpClientManager
from agent_gateway.registry_scope import RegistryScope
from agent_gateway.session import GatewaySession
from agent_gateway.sub_agent import _child_job_id, _child_run_context
from agent_gateway.tool_dispatcher import ToolDispatcher
from agent_gateway.tool_dispatcher_helpers import ToolExecutionContext
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND


_SCOPE = RegistryScope("run", "test-run", "/tmp/test-store")
_CONTROL_RUN = "control-run-7"
_JOB = "jobs-store-job-7"


def _parent_session(
  *,
  control_run_id: str | None = None,
  jobs_store_job_id: str | None = None,
  run_context: RunContext | None = None,
) -> GatewaySession:
  session = GatewaySession(
    session_id="parent-session",
    api_key_hash="hash",
    created_at=1,
    expires_at=2,
    user_id="henry",
    owner_user_id="7",
    role="invite",
    channel="autonomous" if control_run_id else "web",
  )
  session.autonomous_control_run_id = control_run_id
  session.autonomous_jobs_store_job_id = jobs_store_job_id
  if run_context is not None:
    session.run_context = run_context
  return session


def _parent_tool_ctx(**fields: Any) -> ToolExecutionContext:
  return ToolExecutionContext(
    registry_scope=_SCOPE,
    tool_call_id="tc-run-agent",
    tool_name="run_agent",
    event_log=None,
    profile="autonomous",
    profile_name="autonomous",
    **fields,
  )


def _child_context(
  parent_session: GatewaySession, tool_ctx: Any, *, job_id: str | None,
) -> RunContext:
  return _child_run_context(
    registry_scope=_SCOPE,
    parent_session=parent_session,
    tool_ctx=tool_ctx,
    skill_run_id="child-skill-run",
    job_id=job_id,
    skill_name="build-model",
    admitted_skill_execution_limits=None,
    research_file_id=17,
    user_id="henry",
    session_id="parent-session",
    approval_policy=None,
  )


def _tool_context(
  session: Any, run_context: RunContext, *, skill_run_id: str | None, tool_call_id: str,
) -> ToolExecutionContext:
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=McpClientManager(inline_servers={}),
    run_context=run_context,
    session=session,
  )
  return dispatcher._new_tool_execution_context(
    registry_scope=_SCOPE,
    tool_call_id=tool_call_id,
    tool_name="build_model",
    qualifier="build_model",
    abort_event=None,
    skill_run_id=skill_run_id,
    step_id=None,
    workspace_dir=None,
    batch_id=None,
  )


def test_child_inside_a_jobs_store_run_carries_job_control_run_skill_run_and_call() -> None:
  parent_session = _parent_session(control_run_id=_CONTROL_RUN, jobs_store_job_id=_JOB)
  parent_run_context = RunContext(
    registry_scope=_SCOPE,
    user_id="7",
    request_id=_CONTROL_RUN,
    run_id="parent-skill-run",
    autonomous=True,
  )
  parent_ctx = _tool_context(
    parent_session, parent_run_context, skill_run_id="parent-skill-run",
    tool_call_id="tc-run-agent",
  )
  assert (parent_ctx.job_id, parent_ctx.run_id) == (_JOB, _CONTROL_RUN)

  runner = SimpleNamespace(_gateway_session=parent_session, _job_id=None)
  job_id = _child_job_id(tool_ctx=parent_ctx, runner=runner, fallback="ordinary-task")
  child_run_context = _child_context(parent_session, parent_ctx, job_id=job_id)
  assert child_run_context.run_id == _CONTROL_RUN
  assert child_run_context.job_id == _JOB
  assert child_run_context.autonomous is True

  # The child dispatches on its parent's session (its approval route's ledger).
  child_ctx = _tool_context(
    parent_session, child_run_context, skill_run_id="child-skill-run",
    tool_call_id="tc-child-build",
  )
  assert child_ctx.job_id == _JOB
  assert child_ctx.run_id == _CONTROL_RUN
  assert child_ctx.skill_run_id == "child-skill-run"
  assert child_ctx.tool_call_id == "tc-child-build"


def test_child_job_id_falls_back_to_the_runners_jobs_store_job() -> None:
  parent_session = _parent_session(control_run_id=_CONTROL_RUN, jobs_store_job_id=_JOB)

  assert _child_job_id(
    tool_ctx=SimpleNamespace(job_id=None),
    runner=SimpleNamespace(_gateway_session=parent_session, _job_id="runner-job"),
    fallback="ordinary-task",
  ) == _JOB
  assert _child_job_id(
    tool_ctx=SimpleNamespace(job_id="  tool-job  "),
    runner=SimpleNamespace(_gateway_session=parent_session, _job_id="runner-job"),
    fallback="ordinary-task",
  ) == "tool-job"
  assert _child_job_id(
    tool_ctx=None,
    runner=SimpleNamespace(_gateway_session=_parent_session(), _job_id="runner-job"),
    fallback="ordinary-task",
  ) == "runner-job"
  assert _child_job_id(
    tool_ctx=None, runner=SimpleNamespace(), fallback="ordinary-task",
  ) == "ordinary-task"


def test_autonomous_parent_without_a_session_control_run_uses_its_tool_context_run() -> None:
  parent_run_context = RunContext(
    registry_scope=_SCOPE, user_id="7", request_id="r", run_id="skill", autonomous=True,
  )
  parent_session = _parent_session(run_context=parent_run_context)

  child = _child_context(
    parent_session, _parent_tool_ctx(run_id="ctx-control-run", job_id="parent-job"),
    job_id="parent-job",
  )

  assert (child.run_id, child.job_id, child.autonomous) == (
    "ctx-control-run", "parent-job", True,
  )


def test_interactive_child_keeps_its_skill_run_as_run_identity() -> None:
  parent_session = _parent_session()

  child = _child_context(
    parent_session, _parent_tool_ctx(run_id="interactive-session-run"), job_id=None,
  )

  assert child.run_id == "child-skill-run"
  assert child.job_id == "child-skill-run"
  assert child.autonomous is False
  child_ctx = _tool_context(
    parent_session, child, skill_run_id="child-skill-run", tool_call_id="tc-child",
  )
  assert (child_ctx.job_id, child_ctx.run_id) == ("child-skill-run", "child-skill-run")


def test_top_level_interactive_skill_run_is_its_own_binding() -> None:
  run_context = RunContext(
    registry_scope=_SCOPE, user_id="7", request_id="request", run_id="chat-session",
  )

  tool_ctx = _tool_context(
    _parent_session(), run_context, skill_run_id="skill-run-1", tool_call_id="tc-1",
  )

  assert tool_ctx.job_id == "skill-run-1"
  assert tool_ctx.run_id == "chat-session"
  assert tool_ctx.skill_run_id == "skill-run-1"
