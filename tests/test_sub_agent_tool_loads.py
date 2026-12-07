"""A ``run_agent`` child admitted through the tool-availability owner loads inside its available set.

The child is spawned through the real handler on a real runner and session log;
only the model run (``spawn_sub_agent`` / ``resume_sub_agent``) is stubbed, so
the test drives the child's real dispatcher exactly as its run loop would.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_gateway import EventLog
from agent_gateway.admission import ToolQuestion
from agent_gateway.autonomous_run_store import AutonomousRunStore
from agent_gateway.call_row_lane import CallRowReporter, PartyLoad, handle_call_row_frame
from agent_gateway.mcp_activation import LoadRecord, McpActivationFold
from agent_gateway.registry_scope import RegistryScope
from agent_gateway.session import GatewaySession, child_gateway_session
from agent_gateway.skills import SkillLoader
from agent_gateway.sub_agent import make_run_agent_handler, seal_admitted_task_payload
from agent_gateway.sub_agent_tool_loads import registry_tool_load_recorder
from agent_gateway.tool_availability import ToolAnswer, ToolAnswerSituation
from agent_workflow_contracts.models import AdmittedTenant
from agent_gateway.runner_fork_agents import _construct_fork_runner
from agent_gateway.task_registry import TaskEntry
from agent_workflow_contracts import AdmittedTask, AttemptRef, sha256_digest
from gateway_test_support.admitted_authority_test_support import sealed_admitted_task
from agent_gateway.tool_dispatcher import ToolDispatcher
from gateway_test_support.capability_execution_test_support import (
  stub_capability_execution_resolver,
)
from gateway_test_support.host_policy import owner_session_host_policy  # noqa: F401
from gateway_test_support.run_context_test_support import run_context_for_test

from test_sub_agent_resume import (
  _NullMcpClient,
  _run,
  _runner,
  _successful_resume_task_result,
  _write_skill,
  make_resume_handler,
)

_SKILL = "tool-load-skill"
_ON_DEMAND = "memory_read"


def _definition(name: str, **properties: Any) -> dict[str, Any]:
  return {
    "name": name,
    "description": f"{name} for the test.",
    "input_schema": {"type": "object", "properties": properties},
  }


_DEFINITIONS = [
  _definition("web_search"),
  _definition("memory_read"),
  _definition(
    "load_tools",
    servers={"type": "array", "items": {"type": "string"}},
    pack={"type": "string"},
    unload={"type": "boolean"},
  ),
]

# Available: the skill's own tool, the base ``load_tools`` and one on-demand tool.
_ANSWER = ToolAnswer(
  available=frozenset({"web_search", "load_tools", _ON_DEMAND}),
  shown=("load_tools", "web_search"),
  on_demand={"memory": (_ON_DEMAND,)},
  not_here=(),
  connect=(),
  overrides=(),
  defaults_version=1,
  defaults_hash="test",
  situation=ToolAnswerSituation(agent_type="analyst", surface="web", run_kind="chat_turn"),
)


class _Calls:
  """What the parent's own handlers and the child's tools were asked to do."""

  def __init__(self) -> None:
    self.parent_load_tools: list[dict[str, Any]] = []
    self.web_search = 0
    self.memory_read = 0

  def handlers(self) -> dict[str, Any]:
    async def web_search(_input: dict[str, Any], **_: Any):
      self.web_search += 1
      return {"ok": "web_search"}, None

    async def memory_read(_input: dict[str, Any], **_: Any):
      self.memory_read += 1
      return {"ok": "memory_read"}, None

    async def parent_load_tools(tool_input: dict[str, Any], **_: Any):
      # The parent's own session load: a sealed child must never reach it.
      self.parent_load_tools.append(dict(tool_input))
      return {"loaded": "into the parent session"}, None

    return {
      "web_search": web_search,
      "memory_read": memory_read,
      "load_tools": parent_load_tools,
    }


def _host_policy(policy: Any) -> None:
  policy.get_local_tool_effect = lambda _name: "read"
  policy.get_read_capability = lambda name, _server: (
    "web.read/v1" if name == "web_search" else None
  )


def _parent_session() -> GatewaySession:
  return GatewaySession(
    session_id="parent",
    api_key_hash="hash",
    created_at=1,
    expires_at=2,
    user_id="alice",
    owner_user_id="alice",
    role="owner",
  )


def _skill_loader(tmp_path: Path) -> tuple[SkillLoader, dict[str, Any]]:
  skills_dir = tmp_path / "skills"
  _write_skill(
    skills_dir,
    _SKILL,
    """
allowed_tools:
  - web_search
mcp_tools: {}
semantic_metadata:
  required_context: []
  tool_refs:
    - kind: local
      tool_id: web_search
  capability_requirements:
    - name: web.read/v1
      required: true
      binding_modes: [live_tool]
""",
    body="Read the admitted evidence.",
  )
  loader = SkillLoader(skills_dir)
  operation = next(
    item.snapshot.operation.model_dump(mode="json")
    for item in loader.list_callable_operations()
    if item.snapshot.operation.name == _SKILL
  )
  return loader, operation


class _Child:
  """One spawned child: its real dispatcher, runner and the questions it asked."""

  def __init__(self) -> None:
    self.questions: list[ToolQuestion] = []
    self.spawn: dict[str, Any] = {}
    self.sub_runner: Any = None
    self.entry: Any = None
    self.runner: Any = None
    self.resolver: Any = None
    self.session: GatewaySession = _parent_session()
    self.foreground_call: asyncio.Future[Any] | None = None

  @property
  def dispatcher(self) -> ToolDispatcher:
    return self.spawn["dispatcher"]

  def names(self) -> list[str]:
    return [definition["name"] for definition in self.dispatcher.get_tool_definitions()]


async def _spawn_child(
  tmp_path: Path,
  calls: _Calls,
  *,
  session: GatewaySession | None = None,
  background: bool = True,
) -> _Child:
  child = _Child()
  if session is not None:
    child.session = session
  loader, operation = _skill_loader(tmp_path)

  def answer(question: ToolQuestion) -> ToolAnswer:
    child.questions.append(question)
    return _ANSWER

  child.resolver = stub_capability_execution_resolver(
    default_protocol_profile="messages.adaptive",
  )
  runner = _runner(tmp_path, capability_execution=child.resolver.resolve("session.driver"))
  runner._runner_id = "runner-initial"
  runner._get_tool_definitions = lambda: [dict(item) for item in _DEFINITIONS]
  child.runner = runner
  started = asyncio.Event()

  async def spawn_sub_agent(task: str, **kwargs: Any):
    child.spawn.update({"task": task, **kwargs})
    child.sub_runner = SimpleNamespace(_mcp_activation_fold=kwargs["mcp_activation_fold"])
    kwargs["bind_job_runner"](child.sub_runner)
    started.set()
    await asyncio.Event().wait()

  runner.spawn_sub_agent = spawn_sub_agent  # type: ignore[method-assign]
  handler = make_run_agent_handler(
    [runner],
    parent_session=child.session,
    skill_loader=loader,
    mcp_client=_NullMcpClient(),
    local_tool_handlers=calls.handlers(),
    capability_execution_resolver=child.resolver,
    tool_answerer=answer,
  )
  parent = ToolDispatcher(
    capability_bind=runner.capability_execution.bind,
    mcp_client=_NullMcpClient(),
    local_tool_handlers={"run_agent": handler},
    session_id="parent",
    role="owner",
    run_context=run_context_for_test(
      registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
      profile_name="analyst",
    ),
  )
  call = asyncio.ensure_future(parent.dispatch(
    "parent-run-agent",
    "run_agent",
    {"operation": operation, "objective": "Read the evidence.", "background": background},
  ))
  child.foreground_call = call
  if background:
    result, error = await call
    assert error is None, error
    assert result is not None
    child.entry = runner._task_registry.get(result["task_id"])
    await asyncio.wait_for(started.wait(), timeout=2.0)
    return child
  await asyncio.wait_for(started.wait(), timeout=2.0)
  child.entry = child.spawn["task_entry"]
  return child


async def _stop(child: _Child) -> None:
  foreground_call = child.foreground_call
  if foreground_call is not None and not child.entry.asyncio_task:
    foreground_call.cancel()
    await asyncio.gather(foreground_call, return_exceptions=True)
    return
  child.entry.termination_intent = "killed"
  child.entry.asyncio_task.cancel()
  await asyncio.gather(child.entry.asyncio_task, return_exceptions=True)


def test_admitted_child_loads_inside_its_available_set_only(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls)

    # Admission asked the owner, with the operation's facts and no parent answer.
    (question,) = child.questions
    (declaration,) = question.skills
    assert declaration.name == _SKILL
    assert question.run_kind == "operation_child"
    assert question.agent_type == "analyst"
    assert declaration.tools == ("web_search",)
    assert question.parent_answer is None
    assert {"web_search", "load_tools", _ON_DEMAND} <= question.local_routes

    # The grant is the available set, the first tools array the shown part.
    wire = child.entry.admitted_task.execution_snapshot.admitted_context
    assert wire.tool_grant == ("load_tools", _ON_DEMAND, "web_search")
    assert wire.on_demand_tool_ids == (_ON_DEMAND,)
    assert child.names() == ["load_tools", "web_search"]
    assert child.sub_runner.sealed_tools is not None
    assert child.sub_runner.sealed_tools.loaded == ()
    fold = child.spawn["mcp_activation_fold"]
    assert isinstance(fold, McpActivationFold)
    assert child.sub_runner._mcp_activation_fold is fold
    assert child.spawn["sub_session"].mcp_activation_fold is fold
    assert fold is not child.session.mcp_activation_fold
    assert fold.records == ()

    # A load of a group outside its on-demand set is refused, and loads nothing.
    for refused in ({"pack": "web_search"}, {"servers": ["nowhere"]}):
      result, error = await child.dispatcher.dispatch("bad-load", "load_tools", refused)
      assert result is None
      assert error is not None and error["code"] == "tool_not_available", error
    assert child.names() == ["load_tools", "web_search"]

    # A call to the on-demand tool before loading is refused with its load call.
    result, error = await child.dispatcher.dispatch("early", _ON_DEMAND, {})
    assert result is None
    assert error is not None and error["code"] == "tool_not_loaded", error
    assert error["next_call"]["tool_name"] == "load_tools"
    assert error["next_call"]["arguments"] == {"pack": _ON_DEMAND}
    assert calls.memory_read == 0

    # Loading through the child's own load_tools adds it after the shown ones.
    result, error = await child.dispatcher.dispatch(
      "load", "load_tools", {"pack": _ON_DEMAND},
    )
    assert error is None, error
    assert result is not None
    assert result["loaded"] == {_ON_DEMAND: [_ON_DEMAND]}
    assert child.names() == ["load_tools", "web_search", _ON_DEMAND]
    assert fold.loaded_local_tools == frozenset({_ON_DEMAND})
    assert len(fold.records) == 1
    assert child.session.mcp_activation_fold.records == ()
    result, error = await child.dispatcher.dispatch("late", _ON_DEMAND, {})
    assert error is None, error
    assert result == {"ok": "memory_read"}
    assert calls.memory_read == 1
    # The shown tools stay callable, and the parent's session was never loaded into.
    result, error = await child.dispatcher.dispatch("shown", "web_search", {})
    assert error is None, error
    assert calls.parent_load_tools == []

    await _stop(child)

  _run(case())


def _fork_of_sealed_child(child: _Child) -> Any:
  """Construct the real fork dispatcher from a sealed child's advertised array."""
  parent = type(child.runner)(
    event_log=EventLog(),
    dispatcher=child.dispatcher,
    session_id="sealed-parent",
    capability_execution=child.runner.capability_execution,
    get_tool_definitions=child.dispatcher.get_tool_definitions,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
    mcp_activation_fold=child.spawn["mcp_activation_fold"],
  )
  child.spawn["bind_job_runner"](parent)
  attempt = AttemptRef(
    attempt_number=1, attempt_id="attempt:sealed-fork:1",
    physical_task_id="sealed-fork",
  )
  definitions = child.dispatcher.get_tool_definitions()
  admitted = sealed_admitted_task(
    logical_task=child.entry.admitted_task.logical_task,
    attempt=attempt,
    result_requirement=child.entry.admitted_task.result_requirement,
  )
  payload = admitted.model_dump(mode="json", exclude={"admitted_task_digest"})
  payload["schema_version"] = "1.1"
  payload["execution_snapshot"]["provider_tool_definitions"] = [
    {"definition": definition} for definition in definitions
  ]
  payload["tool_grant"]["tools"] = [
    {
      "tool_id": definition["name"],
      "route_id": "route-1" if definition["name"] == "web_search" else f"route:{definition['name']}",
      "effect": "read",
    }
    for definition in definitions
  ]
  digest = sha256_digest(payload["tool_grant"]["tools"])
  payload["tool_grant"]["digest"] = digest
  payload["tool_grant_digest"] = digest
  seal_admitted_task_payload(payload)
  admitted = AdmittedTask.model_validate(payload)
  entry = TaskEntry(task_id=attempt.physical_task_id, task_type="agent", admitted_task=admitted)
  return _construct_fork_runner(
    parent,
    spawning_turn=child.dispatcher.capture_spawning_turn(),
    billing_mode="byok", tenant_id=None,
    capability_execution=parent.capability_execution,
    attempt=attempt, result_requirement=admitted.result_requirement,
    dispatcher=child.dispatcher, sub_session=None, identity=None,
    approval_route=None, local_handler_scopes=None,
    call_index=1, parent_turn_id=None, task_entry=entry,
    tool_definitions=definitions, agent_session_log=child.runner._agent_session_log,
    admitted_self_task=entry, independent_accounting=False,
  ).runner


@pytest.mark.parametrize("registry_child", [False, True])
def test_a_fork_of_a_sealed_child_cannot_load_into_its_parent(
  tmp_path: Path, owner_session_host_policy, registry_child: bool,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    session = _parent_session()
    frames: list[dict[str, Any]] = []
    if registry_child:
      reporter = CallRowReporter(has_approval_channel=False, send_frame=frames.append)
      session.autonomous_call_row_reporter = reporter
      session.mcp_activation_fold.bind_sink(
        registry_tool_load_recorder(reporter, session.autonomous_load_rows, "run-1"),
      )
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls, session=session)
    try:
      fork = _fork_of_sealed_child(child)
      fold = child.spawn["mcp_activation_fold"]
      assert fork._mcp_activation_fold is not fold
      assert fork._mcp_activation_fold.records == fold.records
      before_records = fold.records
      before_loaded = fold.loaded_local_tools
      before_set = child.sub_runner.sealed_tools.loaded
      before_names = child.names()
      before_durable, _ = await child.runner._agent_session_log.query(event_types={"tool_load"})
      result, error = await fork._dispatcher.dispatch(
        "fork-load", "load_tools", {"pack": _ON_DEMAND},
      )
      assert result is None
      assert error == {
        "code": "tool_not_available",
        "message": "a fork has its parent's tools as last advertised",
      }
      assert fold.records == before_records
      assert fold.loaded_local_tools == before_loaded
      assert child.sub_runner.sealed_tools.loaded == before_set
      assert child.names() == before_names
      after_durable, _ = await child.runner._agent_session_log.query(event_types={"tool_load"})
      assert after_durable == before_durable
      assert frames == []
      assert calls.parent_load_tools == []
      assert calls.memory_read == 0
    finally:
      await _stop(child)

  _run(case())


@pytest.mark.parametrize("loaded_before_fork", [False, True])
def test_a_forks_by_name_calls_keep_its_own_ceiling(
  tmp_path: Path, owner_session_host_policy, loaded_before_fork: bool,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls)
    try:
      fork = None
      initial_result, initial_error = None, None
      if not loaded_before_fork:
        fork = _fork_of_sealed_child(child)
        initial_result, initial_error = await fork._dispatcher.dispatch("unloaded", _ON_DEMAND, {})
      # A later parent load must not widen a fork already constructed.
      _, error = await child.dispatcher.dispatch(
        "parent-load", "load_tools", {"pack": _ON_DEMAND},
      )
      assert error is None, error
      if loaded_before_fork:
        fork = _fork_of_sealed_child(child)
      assert fork is not None
      result, error = await fork._dispatcher.dispatch("by-name", _ON_DEMAND, {})
      if loaded_before_fork:
        assert error is None, error
        assert result == {"ok": "memory_read"}
        assert calls.memory_read == 1
      else:
        assert result is None
        assert error is not None and error["code"] == "tool_not_available"
        assert calls.memory_read == 0
        assert initial_result is None
        assert initial_error is not None and initial_error["code"] == "tool_not_available"
      result, error = await fork._dispatcher.dispatch("shown", "web_search", {})
      assert error is None, error
      assert result == {"ok": "web_search"}
      assert calls.web_search == 1
    finally:
      await _stop(child)

  _run(case())


def test_a_load_is_recorded_in_the_parents_log_before_it_takes_effect(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls)
    runner = child.runner
    at_append: list[tuple[str, ...]] = []
    fold = child.spawn["mcp_activation_fold"]
    fold_at_append: list[tuple[LoadRecord, ...]] = []
    real_append = runner._append_durable_event_sync

    def spy(event: dict[str, Any]) -> Any:
      if event.get("type") == "tool_load":
        at_append.append(child.sub_runner.sealed_tools.loaded)
        fold_at_append.append(fold.records)
      return real_append(event)

    runner._append_durable_event_sync = spy
    result, error = await child.dispatcher.dispatch(
      "load", "load_tools", {"pack": _ON_DEMAND},
    )
    assert error is None, error
    # When the record was written the load had not taken effect; afterwards it has.
    assert at_append == [()]
    assert fold_at_append == [()]
    assert len(fold.records) == 1
    assert child.sub_runner.sealed_tools.loaded == (_ON_DEMAND,)
    entries, _ = await runner._agent_session_log.query(event_types={"tool_load"})
    (entry,) = entries
    assert entry.event["task_id"] == child.entry.task_id
    load = entry.event["load"]
    assert load["group"] == _ON_DEMAND
    assert load["tools"] == [_ON_DEMAND]
    assert (load["action"], load["source"]) == ("load", "load_tools")
    assert set(load["definitions"]) == {_ON_DEMAND}
    await _stop(child)

  _run(case())


@pytest.mark.parametrize("append_returns_none", [False, True])
def test_a_load_that_cannot_be_recorded_is_refused(
  tmp_path: Path, owner_session_host_policy, append_returns_none: bool,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls)
    fold = child.spawn["mcp_activation_fold"]
    before_records = fold.records
    before_loaded = fold.loaded_local_tools

    def failing_append(_event: dict[str, Any]) -> Any:
      if append_returns_none:
        return None
      raise OSError("disk full")

    child.runner._append_durable_event_sync = failing_append
    result, error = await child.dispatcher.dispatch(
      "load", "load_tools", {"pack": _ON_DEMAND},
    )
    assert result is None
    assert error is not None and error["code"] == "tool_load_not_recorded", error
    assert child.sub_runner.sealed_tools.loaded == ()
    assert child.names() == ["load_tools", "web_search"]
    assert fold.records == before_records
    assert fold.loaded_local_tools == before_loaded
    entries, _ = await child.runner._agent_session_log.query(event_types={"tool_load"})
    assert entries == []
    result, error = await child.dispatcher.dispatch("still", _ON_DEMAND, {})
    assert error is not None and error["code"] == "tool_not_loaded"
    assert calls.memory_read == 0
    await _stop(child)

  _run(case())


@pytest.mark.parametrize(
  ("registry_child", "background"),
  [(False, True), (True, True), (False, False), (True, False)],
  ids=[
    "chat-replayed-fold", "registry-envelope-lineage-rows",
    "foreground-chat-replayed-fold", "foreground-registry-envelope-lineage-rows",
  ],
)
def test_child_resume_replays_its_own_lineage_rows_only(
  tmp_path: Path, owner_session_host_policy, registry_child: bool, background: bool,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    session = _parent_session()
    if registry_child:
      session.autonomous_call_row_reporter = CallRowReporter(
        has_approval_channel=False, send_frame=lambda _frame: None,
      )
      session.mcp_activation_fold.bind_sink(registry_tool_load_recorder(
        session.autonomous_call_row_reporter, session.autonomous_load_rows, "run-1",
      ))
    child = await _spawn_child(tmp_path, calls, session=session, background=background)
    if registry_child:
      fold = child.spawn["mcp_activation_fold"]
      assert fold is not session.mcp_activation_fold
      assert child.sub_runner._mcp_activation_fold is fold
      assert child.spawn["sub_session"].mcp_activation_fold is fold
      assert (
        child.spawn["sub_session"].autonomous_call_row_reporter
        is session.autonomous_call_row_reporter
      )
    result, error = await child.dispatcher.dispatch(
      "load", "load_tools", {"pack": _ON_DEMAND},
    )
    assert error is None, error

    # Another runner on the same session log continues the parked child.
    own_records: tuple[LoadRecord, ...] | None = None
    if registry_child:
      # The envelope carries the whole run's rows: the root's and a sibling's
      # are not this child's lineage and must not reach its fold.
      # The run's own sink recorded the child's load; no row is hand-set for it.
      (own_row,) = session.autonomous_load_rows
      own_party, own_record = own_row.party, own_row.record
      assert own_party == child.entry.task_id
      foreign = McpActivationFold()
      foreign.load_local(
        "other_pack", tools=["other_tool"], source="load_tools",
        definitions=[_definition("other_tool")],
      )
      (foreign_record,) = foreign.records
      session.autonomous_load_rows.extend([
        PartyLoad("run-0", 1, "root", foreign_record),
        PartyLoad("run-0", 2, "sibling-task", foreign_record),
      ])
      own_records = (own_record,)

    resume_runner = _runner(tmp_path)
    resume_runner._runner_id = "runner-resumed"
    resumed: dict[str, Any] = {}
    resumed_sub_runner = SimpleNamespace()

    async def resume_sub_agent(**kwargs: Any):
      resumed.update(kwargs)
      kwargs["bind_job_runner"](resumed_sub_runner)
      resumed_sub_runner._mcp_activation_fold = kwargs["mcp_activation_fold"]
      return await _successful_resume_task_result(
        kwargs, "continued", workspace_dir=tmp_path,
      ), None

    resume_runner.resume_sub_agent = resume_sub_agent
    resume_handler = make_resume_handler(
      [resume_runner],
      operation_resume_bindings=None,
      parent_session=child.session,
      mcp_client=_NullMcpClient(),
      local_tool_handlers=calls.handlers(),
      excluded_tools_resolver=frozenset,
    )
    result, error = await resume_handler({"task_id": child.entry.task_id})
    assert error is None, error
    successor = resume_runner._task_registry.get(result["task_id"])
    assert successor is not None
    assert successor.asyncio_task is not None
    await successor.asyncio_task

    dispatcher = resumed["dispatcher"]
    # The continuation's first request shows the loaded tool after the shown ones.
    names = [definition["name"] for definition in dispatcher.get_tool_definitions()]
    assert names == ["load_tools", "web_search", _ON_DEMAND]
    assert resumed_sub_runner.sealed_tools.loaded == (_ON_DEMAND,)
    fold = resumed["mcp_activation_fold"]
    assert resumed_sub_runner._mcp_activation_fold is fold
    assert resumed["sub_session"].mcp_activation_fold is fold
    assert fold.loaded_local_tools == frozenset({_ON_DEMAND})
    assert len(fold.records) == 1
    assert fold is not child.spawn["mcp_activation_fold"]
    assert fold.records == child.spawn["mcp_activation_fold"].records
    if own_records is not None:
      assert fold.records == own_records
    assert session.mcp_activation_fold.records == ()
    result, error = await dispatcher.dispatch("after-resume", _ON_DEMAND, {})
    assert error is None, error
    assert calls.memory_read == 1
    # The continued child's load_tools is the sealed one, not the parent's.
    result, error = await dispatcher.dispatch("again", "load_tools", {"pack": "web_search"})
    assert error is not None and error["code"] == "tool_not_available", error
    assert calls.parent_load_tools == []

    await _stop(child)

  _run(case())


def test_a_session_derived_before_a_load_sees_the_run_load_rows(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    session = _parent_session()
    session.autonomous_call_row_reporter = CallRowReporter(
      has_approval_channel=False, send_frame=lambda _frame: None,
    )
    session.mcp_activation_fold.bind_sink(registry_tool_load_recorder(
      session.autonomous_call_row_reporter, session.autonomous_load_rows, "run-1",
    ))
    derived = child_gateway_session(
      session,
      session_id="derived-early",
      tenant=AdmittedTenant(tenant_id=None, storage_id="alice", role="owner"),
      auth_config={},
      user_id=session.user_id,
      user_email=session.user_email,
    )
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls, session=session)
    result, error = await child.dispatcher.dispatch(
      "load", "load_tools", {"pack": _ON_DEMAND},
    )
    assert error is None, error
    assert [row.party for row in derived.autonomous_load_rows] == [child.entry.task_id]
    assert derived.autonomous_load_rows is session.autonomous_load_rows
    await _stop(child)

  _run(case())


def test_the_run_sink_numbers_a_row_with_the_seq_it_sent_and_adds_none_for_a_failed_send() -> None:
  sent: list[dict[str, Any]] = []
  failures = [False, True, False]

  def send(frame: dict[str, Any]) -> None:
    if failures.pop(0):
      raise OSError("channel closed")
    sent.append(frame)

  reporter = CallRowReporter(has_approval_channel=False, send_frame=send)
  rows: list[PartyLoad] = []
  sink = registry_tool_load_recorder(reporter, rows, "run-9")
  first, lost, third = _local_load("first_tool"), _local_load("lost_tool"), _local_load("third_tool")
  for load in (first, lost, third):
    sink("root", load)
  # The second send failed after its number (2) was drawn: the owner holds no
  # row for it and neither does the list; the third keeps its own number.
  assert [frame["load_seq"] for frame in sent] == [1, 3]
  assert rows == [PartyLoad("run-9", 1, "root", first), PartyLoad("run-9", 3, "root", third)]


def test_a_sealed_child_of_a_registry_fork_records_loads_through_the_existing_reporter(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
    control_run_id = "registry-root"
    assert store.insert({
      "task_id": "bg_1", "control_run_id": control_run_id, "state": "running",
    })
    root = _parent_session()
    frames: list[dict[str, Any]] = []
    reporter = CallRowReporter(has_approval_channel=False, send_frame=frames.append)
    root.autonomous_call_row_reporter = reporter
    parties: list[str] = []
    def sink(party_key: str, record: LoadRecord) -> None:
      parties.append(party_key)
      reporter.report_load(record, party=party_key)
    root.mcp_activation_fold.bind_sink(sink)
    # A real session fork is the sealed child's parent, not the registry root.
    fork = child_gateway_session(
      root,
      session_id="parent-fork",
      tenant=AdmittedTenant(tenant_id=None, storage_id="alice", role="owner"),
      auth_config={},
      user_id=root.user_id,
      user_email=root.user_email,
    )
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls, session=fork)
    try:
      assert fork.autonomous_call_row_reporter is reporter
      assert fork.mcp_activation_fold is not root.mcp_activation_fold
      assert child.spawn["mcp_activation_fold"] is not fork.mcp_activation_fold
      assert child.spawn["sub_session"].autonomous_call_row_reporter is reporter
      result, error = await child.dispatcher.dispatch(
        "nested-load", "load_tools", {"pack": _ON_DEMAND},
      )
      assert error is None, error
      assert result is not None and result["loaded"] == {_ON_DEMAND: [_ON_DEMAND]}
      (frame,) = frames
      assert frame["kind"] == "load"
      assert frame["load_seq"] == 1
      record = LoadRecord.from_json(frame["record"])
      assert root.mcp_activation_fold.records == ()
      assert fork.mcp_activation_fold.records == ()
      assert child.spawn["mcp_activation_fold"].records == (record,)
      assert parties == [child.entry.task_id]
      assert record.group == _ON_DEMAND
      assert record.tools == frozenset({_ON_DEMAND})
      async def unexpected_acknowledgement(_call_seq: int, _refusal: str | None) -> None:
        raise AssertionError("a load frame needs no call acknowledgement")

      await handle_call_row_frame(
        frame, store=store, control_run_id=control_run_id,
        acknowledge=unexpected_acknowledgement,
       continuation=None)
      (row,) = store.loads(control_run_id)
      assert row.load_seq == 1
      assert LoadRecord.from_json(json.loads(row.record_json)) == record
      assert child.names() == ["load_tools", "web_search", _ON_DEMAND]
      entries, _ = await child.runner._agent_session_log.query(event_types={"tool_load"})
      assert entries == []
      assert calls.parent_load_tools == []
    finally:
      await _stop(child)

  _run(case())


def test_two_parties_loads_in_one_registry_run_are_stored_with_their_own_party(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
    control_run_id = "registry-root"
    assert store.insert({
      "task_id": "bg_1", "control_run_id": control_run_id, "state": "running",
    })
    root = _parent_session()
    frames: list[dict[str, Any]] = []
    reporter = CallRowReporter(has_approval_channel=False, send_frame=frames.append)
    root.autonomous_call_row_reporter = reporter
    root.mcp_activation_fold.bind_sink(
      registry_tool_load_recorder(reporter, root.autonomous_load_rows, control_run_id)
    )
    root.mcp_activation_fold.load_local(
      "root_pack", tools=["root_tool"], source="load_tools",
      definitions=[_definition("root_tool")],
    )
    child = await _spawn_child(tmp_path, _Calls(), session=root)
    try:
      _, error = await child.dispatcher.dispatch(
        "child-load", "load_tools", {"pack": _ON_DEMAND},
      )
      assert error is None, error

      async def unexpected_acknowledgement(_call_seq: int, _refusal: str | None) -> None:
        raise AssertionError("a load frame needs no call acknowledgement")

      for frame in frames:
        await handle_call_row_frame(
          frame, store=store, control_run_id=control_run_id,
          acknowledge=unexpected_acknowledgement,
         continuation=None)
      assert [(row.load_seq, row.party) for row in store.loads(control_run_id)] == [
        (1, "root"), (2, child.entry.task_id),
      ]
    finally:
      await _stop(child)

  _run(case())


@pytest.mark.parametrize("foreign_party", ["root", "sibling", "same-task-other-child"])
def test_a_continued_child_without_a_recorded_load_is_shown_only_its_first_array(
  tmp_path: Path, owner_session_host_policy, foreign_party: str,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls)
    foreign = McpActivationFold()
    foreign.load_local(
      _ON_DEMAND, tools=[_ON_DEMAND], source="load_tools",
      definitions=[_definition(_ON_DEMAND)],
    )
    for record in foreign.records:
      child.runner._append_durable_event_sync({
        "type": "tool_load",
        "task_id": child.entry.task_id if foreign_party == "same-task-other-child" else foreign_party,
        "sub_agent_id": f"sub:{foreign_party}", "load": record.to_json(),
      })

    resume_runner = _runner(tmp_path)
    resume_runner._runner_id = "runner-resumed"
    resumed: dict[str, Any] = {}

    async def resume_sub_agent(**kwargs: Any):
      resumed.update(kwargs)
      kwargs["bind_job_runner"](SimpleNamespace())
      return await _successful_resume_task_result(
        kwargs, "continued", workspace_dir=tmp_path,
      ), None

    resume_runner.resume_sub_agent = resume_sub_agent
    result, error = await make_resume_handler(
      [resume_runner],
      operation_resume_bindings=None,
      parent_session=child.session,
      mcp_client=_NullMcpClient(),
      local_tool_handlers=calls.handlers(),
      excluded_tools_resolver=frozenset,
    )({"task_id": child.entry.task_id})
    assert error is None, error
    successor = resume_runner._task_registry.get(result["task_id"])
    assert successor is not None and successor.asyncio_task is not None
    await successor.asyncio_task
    names = [definition["name"] for definition in resumed["dispatcher"].get_tool_definitions()]
    assert names == ["load_tools", "web_search"]
    child.entry.asyncio_task.cancel()
    await asyncio.gather(child.entry.asyncio_task, return_exceptions=True)

  _run(case())


def test_a_tool_denied_after_admission_is_refused_by_the_dispatcher(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  # The authority may change after admission; dispatch still enforces it.
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls)
    grant = tuple(entry.tool_id for entry in child.entry.admitted_task.tool_grant.tools)
    assert "web_search" in grant
    owner_session_host_policy.get_forbidden_tools_for_session = (
      lambda _session, *, profile_name=None, role=None: frozenset({"web_search"})
    )
    owner_session_host_policy.authority_denies_tool = (
      lambda _session, tool_name, **_kwargs: tool_name == "web_search"
    )
    result, error = await child.dispatcher.dispatch("denied", "web_search", {})
    assert result is None
    assert error is not None and error["code"] == "role_policy_denied", error
    assert calls.web_search == 0
    await _stop(child)

  _run(case())


def test_a_load_in_a_child_refreshes_its_tools_array_for_the_next_request(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  """The child's own runner re-advertises after a load, as an autonomous run's does."""
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls)
    # The runner `spawn_sub_agent` builds: it reads its tools from the child's dispatcher.
    child_runner = type(child.runner)(
      event_log=EventLog(),
      dispatcher=child.dispatcher,
      session_id="sess-child",
      capability_execution=child.runner._capability_execution,
      get_tool_definitions=child.dispatcher.get_tool_definitions,
      user_id="alice",
      billing_mode="byok",
      rate_table_version="unknown",
      mcp_activation_fold=child.spawn["mcp_activation_fold"],
    )
    assert child_runner._mcp_activation_fold is child.spawn["mcp_activation_fold"]
    base_kwargs: dict[str, Any] = {"tools": child_runner._default_tool_definitions()}
    assert [tool["name"] for tool in base_kwargs["tools"]] == ["load_tools", "web_search"]

    entry, _name, _extra = await child_runner._execute_single_tool(
      "load", "load_tools", {"pack": _ON_DEMAND}, base_kwargs,
    )

    assert not entry.get("is_error"), entry
    # The loaded tool is in the definitions the next request carries, after the shown ones.
    assert [tool["name"] for tool in base_kwargs["tools"]] == [
      "load_tools", "web_search", _ON_DEMAND,
    ]
    # The control fields the runner pops never reach the model's result.
    assert "_load_local_tools" not in entry["content"]
    assert "_load_servers" not in entry["content"]
    await _stop(child)

  _run(case())


@pytest.mark.parametrize(
  "servers",
  [[""], ["  "], [_ON_DEMAND, ""], [None], [7]],
)
def test_a_load_with_an_empty_or_invalid_server_entry_is_refused_and_loads_nothing(
  tmp_path: Path, owner_session_host_policy, servers: object,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls)
    result, error = await child.dispatcher.dispatch(
      "bad", "load_tools", {"servers": servers},
    )
    assert result is None
    assert error is not None and error["code"] == "invalid_input", error
    assert child.sub_runner.sealed_tools.loaded == ()
    assert child.names() == ["load_tools", "web_search"]
    await _stop(child)

  _run(case())


@pytest.mark.parametrize("loader", ["parent", "sibling"])
def test_other_parties_loads_leave_a_sealed_childs_array_unchanged(
  tmp_path: Path, owner_session_host_policy, loader: str,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    session = _parent_session()
    session.autonomous_call_row_reporter = CallRowReporter(
      has_approval_channel=False, send_frame=lambda _frame: None,
    )
    recorded: list[tuple[str, LoadRecord]] = []
    session.mcp_activation_fold.bind_sink(lambda key, record: recorded.append((key, record)))
    child = await _spawn_child(tmp_path / "child", _Calls(), session=session)
    sibling = await _spawn_child(tmp_path / "sibling", _Calls(), session=session)
    try:
      before = child.dispatcher.get_tool_definitions()
      if loader == "parent":
        session.mcp_activation_fold.load_local(
          _ON_DEMAND, tools=[_ON_DEMAND], source="load_tools",
          definitions=[_definition(_ON_DEMAND)],
        )
      else:
        _, error = await sibling.dispatcher.dispatch(
          "sibling-load", "load_tools", {"pack": _ON_DEMAND},
        )
        assert error is None
      assert recorded
      assert child.dispatcher.get_tool_definitions() == before
      _, error = await child.dispatcher.dispatch("not-loaded", _ON_DEMAND, {})
      assert error is not None and error["code"] == "tool_not_loaded"
    finally:
      await _stop(child)
      await _stop(sibling)

  _run(case())


def test_unsealed_parent_unload_does_not_remove_a_sealed_childs_tool(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    session = _parent_session()
    session.autonomous_call_row_reporter = CallRowReporter(
      has_approval_channel=False, send_frame=lambda _frame: None,
    )
    session.mcp_activation_fold.bind_sink(lambda _key, _record: None)
    session.mcp_activation_fold.load_local(
      _ON_DEMAND, tools=[_ON_DEMAND], source="load_tools",
      definitions=[_definition(_ON_DEMAND)],
    )
    calls = _Calls()
    child = await _spawn_child(tmp_path, calls, session=session)
    try:
      _, error = await child.dispatcher.dispatch("load", "load_tools", {"pack": _ON_DEMAND})
      assert error is None
      session.mcp_activation_fold.unload_local(
        _ON_DEMAND, tools=[_ON_DEMAND], source="load_tools",
      )
      assert _ON_DEMAND in child.names()
      _, error = await child.dispatcher.dispatch("still-loaded", _ON_DEMAND, {})
      assert error is None and calls.memory_read == 1
      assert session.loaded_local_tools == set()
    finally:
      await _stop(child)

  _run(case())


def test_a_sealed_childs_load_does_not_show_the_tool_in_the_root(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  from agent_gateway.sub_agent_tool_loads import sealed_tool_set_for_child
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    session = _parent_session()
    session.autonomous_call_row_reporter = CallRowReporter(
      has_approval_channel=False, send_frame=lambda _frame: None,
    )
    session.mcp_activation_fold.bind_sink(lambda _key, _record: None)
    root_tools = sealed_tool_set_for_child(
      _DEFINITIONS, grant=["load_tools", "web_search", _ON_DEMAND],
      on_demand=[_ON_DEMAND], mcp_scope={}, activation_fold=session.mcp_activation_fold,
    )
    child = await _spawn_child(tmp_path, _Calls(), session=session)
    try:
      before = root_tools.definitions()
      _, error = await child.dispatcher.dispatch("load", "load_tools", {"pack": _ON_DEMAND})
      assert error is None and _ON_DEMAND in child.names()
      assert root_tools.definitions() == before
      assert not root_tools.is_shown(_ON_DEMAND)
      refusal = root_tools.unloaded_call_refusal(_ON_DEMAND)
      assert refusal is not None and refusal["code"] == "tool_not_loaded"
    finally:
      await _stop(child)

  _run(case())


def test_registry_fork_cold_replay_refuses_without_a_recorded_launch_cut_point(
  tmp_path: Path, owner_session_host_policy,
) -> None:
  from agent_gateway.runner_fork_agents import learning_fork_host_runner
  from agent_gateway.sub_agent_tool_loads import RegistryPartyLoadReplayRefused
  _host_policy(owner_session_host_policy)

  async def case() -> None:
    session = _parent_session()
    session.autonomous_call_row_reporter = CallRowReporter(
      has_approval_channel=False, send_frame=lambda _frame: None,
    )
    session.mcp_activation_fold.bind_sink(lambda _key, _record: None)
    child = await _spawn_child(tmp_path, _Calls(), session=session)
    child.runner._gateway_session = session
    try:
      with pytest.raises(RegistryPartyLoadReplayRefused) as refused:
        await learning_fork_host_runner(
          child.runner, child.runner._agent_session_log, fork_id=child.entry.task_id,
        )
      assert refused.value.code == "fork_load_cut_unavailable"
    finally:
      await _stop(child)

  _run(case())


_COLD_FORK_ID = "bg_cold_fork"
_COLD_CUT = {"control_run_id": "run-2", "load_seq": 1, "parent_party_keys": ["root"]}


def _local_load(tool: str) -> LoadRecord:
  fold = McpActivationFold()
  fold.load_local(tool, tools=[tool], source="load_tools", definitions=[_definition(tool)])
  (record,) = fold.records
  return record


def _row(run: str, seq: int, party: str, tool: str) -> PartyLoad:
  return PartyLoad(run, seq, party, _local_load(tool))


async def _cold_fork_host(
  tmp_path: Path, rows: tuple[PartyLoad, ...], cut: dict[str, Any] | None,
  run_chain: tuple[str, ...] = ("run-1", "run-2", "run-3", "run-4"),
) -> Any:
  """A learning fork rebuilt cold in a resumed run whose envelope holds ``rows``."""

  from agent_gateway.admission import capture_job_context, root_context
  from agent_gateway.runner_fork_agents import LearningForkConfig, learning_fork_host_runner
  from agent_gateway.sub_agent_tool_loads import FORK_LOAD_CUT_METADATA_KEY
  from agent_workflow_contracts.models import (
    AdmittedContextWire, AdmittedLineage, AdmittedResearchBinding,
  )
  from test_sub_agent_resume import _append_interrupted_skill_task

  resolver = stub_capability_execution_resolver(default_protocol_profile="messages.adaptive")
  restoring = resolver.resolve("session.driver")
  fork_bind = restoring.bind.model_copy(
    update={"capability_id": "node.fork", "selection_source": "parent_binding"},
  )
  session = GatewaySession(
    session_id="sess-parent", api_key_hash="hash", created_at=1, expires_at=2,
    user_id="alice", owner_user_id="alice", tenant_id="tenant-test", role="owner",
  )
  session.autonomous_call_row_reporter = CallRowReporter(
    has_approval_channel=False, send_frame=lambda _frame: None,
  )
  session.autonomous_control_run_id = run_chain[-1]
  session.autonomous_run_chain = run_chain
  session.autonomous_load_rows.extend(rows)
  parent = root_context(
    session, withheld_tools=frozenset(), research_file_id=None, selection_provenance=None,
  )
  capture_job_context(session, parent)
  context = AdmittedContextWire(
    tenant=parent.tenant, research_binding=AdmittedResearchBinding(),
    capability_bind=fork_bind, selection_lane=None,
    children=(), tool_grant=(), withheld_tools=(), budget_share=None,
    env_projection=(), approval_route="parent_delegated", handle_grants=(),
    placement="in_process",
    lineage=AdmittedLineage(parent_job_id="sess-parent", depth=1),
  )
  await _append_interrupted_skill_task(
    _runner(tmp_path), task_id=_COLD_FORK_ID, agent_name="learning-fork",
    user_message="Continue the fork.", capability_bind_receipt=fork_bind.to_json(),
    admitted_context=context, required_context=(), ticker=None,
    registration_metadata={FORK_LOAD_CUT_METADATA_KEY: cut} if cut is not None else None,
  )
  runner = _runner(tmp_path, capability_execution=restoring)
  runner._runner_id = "runner-restored"
  runner._gateway_session = session
  journal = runner._agent_session_log
  assert journal is not None
  runner._dispatcher = ToolDispatcher(
    run_context=run_context_for_test(registry_scope=RegistryScope("run", "test-run", "/tmp/test-store")),
    capability_bind=restoring.bind, mcp_client=_NullMcpClient(),
    local_tool_handlers={"memory_write": lambda *_args, **_kwargs: pytest.fail("restore must not execute tools")},
    session_id=session.session_id,
  )
  session.learning_fork_config = LearningForkConfig(
    directive="Continue the fork.",
    scope_memory_write=lambda handler, **_kwargs: handler,
    ledger_path=lambda _owner: tmp_path / "fork-ledger.sqlite3",
    operation_snapshot_builder=lambda *_args: pytest.fail("restore must not readmit"),
    child_session_log_builder=lambda _session: journal,
    fork_journal_reader=lambda _fork_id: journal,
  )
  return await learning_fork_host_runner(runner, journal, fork_id=_COLD_FORK_ID)


def test_a_cold_rebuilt_registry_fork_holds_its_parents_loads_up_to_the_cut_and_its_own(
  tmp_path: Path,
) -> None:
  rows = (
    _row("run-1", 1, "root", "before_one"),
    _row("run-1", 2, "sibling-task", "sibling_tool"),
    _row("run-1", 3, "root", "before_two"),
    _row("run-2", 1, "root", "at_the_cut"),
    _row("run-2", 2, "root", "after_the_cut"),
    _row("run-2", 3, _COLD_FORK_ID, "fork_own_one"),
    _row("run-3", 1, "root", "later_run"),
    _row("run-3", 2, _COLD_FORK_ID, "fork_own_two"),
  )

  async def case() -> None:
    host = await _cold_fork_host(tmp_path, rows, _COLD_CUT)
    fold = host._mcp_activation_fold
    # Exactly the root's rows through (run-2, 1) and the fork's own, in envelope
    # order: no sibling's, none the root wrote after the cut.
    assert fold.records == tuple(
      row.record for row in rows
      if row.record.tools & {"before_one", "before_two", "at_the_cut", "fork_own_one", "fork_own_two"}
    )
    assert fold.loaded_local_tools == frozenset({
      "before_one", "before_two", "at_the_cut", "fork_own_one", "fork_own_two",
    })

  _run(case())


def test_a_fork_cut_in_this_run_reads_the_rows_this_run_reported(tmp_path: Path) -> None:
  # The cut's run is the resumed run itself: its rows are the shared list's live
  # tail, and a cut of 0 means the parent had reported none when the fork left.
  rows = (
    _row("run-3", 1, "root", "before_the_run"),
    _row("run-4", 1, "root", "after_the_cut"),
    _row("run-4", 2, _COLD_FORK_ID, "fork_own"),
  )
  cut = {"control_run_id": "run-4", "load_seq": 0, "parent_party_keys": ["root"]}

  async def case() -> None:
    host = await _cold_fork_host(tmp_path, rows, cut)
    assert host._mcp_activation_fold.loaded_local_tools == frozenset({"before_the_run", "fork_own"})

  _run(case())


def test_a_fork_cut_in_this_run_before_it_reported_any_row_still_applies(tmp_path: Path) -> None:
  # This run holds no row, so it is placed last in the chain by being the run
  # itself; the predecessors' rows all precede the cut.
  rows = (_row("run-3", 1, "root", "before_the_run"), _row("run-3", 2, "sibling-task", "sibling_tool"))
  cut = {"control_run_id": "run-4", "load_seq": 0, "parent_party_keys": ["root"]}

  async def case() -> None:
    host = await _cold_fork_host(tmp_path, rows, cut)
    assert host._mcp_activation_fold.loaded_local_tools == frozenset({"before_the_run"})

  _run(case())


def test_a_parent_load_after_the_cut_is_absent_from_a_cold_rebuilt_fork(tmp_path: Path) -> None:
  rows = (
    _row("run-1", 1, "root", "before_the_cut"),
    _row("run-2", 1, "root", "at_the_cut"),
    _row("run-2", 2, "root", "same_run_after"),
    _row("run-3", 1, "root", "later_run_after"),
  )

  async def case() -> None:
    host = await _cold_fork_host(tmp_path, rows, _COLD_CUT)
    loaded = host._mcp_activation_fold.loaded_local_tools
    assert loaded == frozenset({"before_the_cut", "at_the_cut"})
    assert not loaded & {"same_run_after", "later_run_after"}

  _run(case())


def test_a_cold_registry_fork_with_no_stored_cut_refuses_by_name(tmp_path: Path) -> None:
  from agent_gateway.sub_agent_tool_loads import RegistryPartyLoadReplayRefused

  rows = (_row("run-1", 1, "root", "before_the_cut"), _row("run-2", 1, "root", "at_the_cut"))

  async def case() -> None:
    with pytest.raises(RegistryPartyLoadReplayRefused) as refused:
      await _cold_fork_host(tmp_path, rows, None)
    assert refused.value.code == "fork_load_cut_unavailable"

  _run(case())


@pytest.mark.parametrize(
  "cut",
  [
    {"control_run_id": "run-9", "load_seq": 1, "parent_party_keys": ["root"]},
    {"control_run_id": "run-2", "load_seq": 1},
    {"control_run_id": "run-2", "load_seq": -1, "parent_party_keys": ["root"]},
    {"control_run_id": "run-2", "load_seq": 1, "parent_party_keys": []},
    {"control_run_id": "run-2", "load_seq": 1, "parent_party_keys": ["roo\x00t"]},
    "run-2",
  ],
  ids=[
    "run-not-in-the-chain", "no-party-keys-field", "negative-seq", "no-party-keys",
    "nul-party-key", "not-an-object",
  ],
)
def test_a_cut_that_cannot_be_applied_refuses_rather_than_guessing(cut: Any) -> None:
  from agent_gateway.sub_agent_tool_loads import (
    RegistryPartyLoadReplayRefused, registry_fork_loads_for_replay,
  )

  rows = (_row("run-1", 1, "root", "before_the_cut"), _row("run-2", 1, "root", "at_the_cut"))
  with pytest.raises(RegistryPartyLoadReplayRefused) as refused:
    registry_fork_loads_for_replay(rows, _COLD_FORK_ID, cut, ("run-1", "run-2", "run-3"))
  assert refused.value.code == "fork_load_cut_unavailable"


def test_a_load_row_outside_the_run_chain_refuses_rather_than_guessing() -> None:
  from agent_gateway.sub_agent_tool_loads import (
    RegistryPartyLoadReplayRefused, registry_fork_loads_for_replay,
  )

  rows = (_row("run-0", 1, "root", "from_an_unlisted_run"), _row("run-2", 1, "root", "at_the_cut"))
  with pytest.raises(RegistryPartyLoadReplayRefused) as refused:
    registry_fork_loads_for_replay(rows, _COLD_FORK_ID, _COLD_CUT, ("run-1", "run-2", "run-3"))
  assert refused.value.code == "fork_load_cut_unavailable"


def test_a_fork_cut_in_a_run_that_loaded_nothing_inherits_only_the_earlier_runs_rows(
  tmp_path: Path,
) -> None:
  # R0 loads; R1 loads nothing and launches the fork (cut (R1, 0)); R2 loads; the
  # fork is rebuilt cold in R3. R1 appears in no row: only the chain places it.
  rows = (
    _row("run-0", 1, "root", "r0_load"),
    _row("run-2", 1, "root", "r2_load_after_the_cut"),
  )
  cut = {"control_run_id": "run-1", "load_seq": 0, "parent_party_keys": ["root"]}

  async def case() -> None:
    host = await _cold_fork_host(
      tmp_path, rows, cut, run_chain=("run-0", "run-1", "run-2", "run-3"),
    )
    assert host._mcp_activation_fold.loaded_local_tools == frozenset({"r0_load"})

  _run(case())
