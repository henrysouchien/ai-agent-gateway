import asyncio
import math
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import (
  AgentRunner,
  EventLog,
  NotificationQueue,
  TaskEntry,
  TaskNotification,
  TaskProgress,
  TaskRegistry,
  WorkflowTaskMetadata,
)
from hank_model_transport.providers import (
  ModelProvider,
)
import agent_gateway.runner as gateway_runner  # noqa: E402
from agent_gateway.containment_settings import ContainmentSettings  # noqa: E402
from agent_gateway.runner_background_tasks import (  # noqa: E402
  BackgroundResultRequest,
  background_asyncio_tasks,
  background_task_call_index,
  background_elapsed_seconds,
  background_task_payload,
  background_task_ids,
  background_task_ids_for_asyncio_tasks,
  background_task_registration_metadata,
  background_task_reminder_text,
  background_result_task,
  background_task_started_result,
  background_timeout_value,
  background_wait_tasks,
  call_before_background_task_start_hook,
  drain_cancelled_background_tasks,
  drain_still_pending_background_tasks,
  entry_aware_background_handler,
  ensure_sub_agent_semaphore,
  kill_background_tasks,
  kill_background_tasks_for_asyncio_tasks,
  parse_background_result_request,
  parse_cost_observation_threshold_usd,
  prepare_background_task_registration,
  resume_chain_depth,
  resume_root_task_id,
  resume_root_task_id_from_registry,
  resume_task_id_override,
  resumed_task_ids,
  resumed_task_ids_from_registry,
  task_completed_event_payload,
  task_correlation_payload,
  task_registered_event_payload,
  wait_for_background_tasks,
  workflow_owns_terminal_notification,
  WORKFLOW_TASK_METADATA_KEY,
)
from agent_gateway.task_registry import TaskState, task_state_for_result  # noqa: E402
from agent_gateway.agent_session_log import AgentSessionLog  # noqa: E402
from agent_gateway.sub_agent import seal_admitted_task_payload  # noqa: E402
from agent_workflow_contracts import (  # noqa: E402
  AgentOperationRef,
  AdmittedTask,
  AttemptRef,
  LogicalTaskRef,
  OrdinaryDelegationTaskRef,
  OutcomeRequirement,
  ResultRequirement,
  sha256_digest,
  terminal_task_result,
)
from agent_workflow_contracts.models import (  # noqa: E402
  AdmittedContextWire,
  AdmittedLineage,
  AdmittedResearchBinding,
  AdmittedTenant,
)
from gateway_test_support.admitted_authority_test_support import sealed_admitted_task  # noqa: E402


def _progress(**overrides: Any) -> TaskProgress:
  progress = TaskProgress()
  for field_name, value in overrides.items():
    setattr(progress, field_name, value)
  return progress


def _bind_receipt(**overrides: str) -> dict[str, str]:
  values = {
    "capability_id": "node.implement",
    "provider": "anthropic",
    "model": "claude-sonnet-4-6",
    "effort": "high",
    "policy_id": "test-policy",
    "policy_version": "1",
    "credential_principal": "user",
    "run_mode": "interactive",
  }
  values.update(overrides)
  return values


def _report_submission(
  summary: str,
  *,
  submission_id: str,
) -> dict[str, Any]:
  return {
    "submission_id": submission_id,
    "projection": {
      "summary": summary,
      "findings": [],
      "artifacts": [],
      "caveats": [],
    },
  }


def _task(**overrides: Any) -> TaskEntry:
  entry = TaskEntry(
    task_id="bg_1",
    task_type="background_agent",
    state=TaskState.RUNNING,
    started_at=100.0,
    capability_bind_receipt=_bind_receipt(),
  )
  for field_name, value in overrides.items():
    setattr(entry, field_name, value)
  return entry


def _entry(event: dict[str, Any]) -> SimpleNamespace:
  return SimpleNamespace(event=event)




def test_wait_for_background_notification_wakes_before_child_callback_returns() -> None:
  async def case() -> None:
    runner = object.__new__(AgentRunner)
    runner._sid = "sess_wait_notification"
    runner._notification_queue = NotificationQueue()
    runner._task_registry = TaskRegistry()
    runner._operator_pause_event = asyncio.Event()

    release_child = asyncio.Event()

    async def child() -> None:
      await release_child.wait()

    entry = runner._task_registry.register("background_agent")
    child_task = asyncio.create_task(child())
    entry.asyncio_task = child_task
    runner._task_registry.transition(entry.task_id, TaskState.RUNNING)

    wait_task = asyncio.create_task(
      AgentRunner._wait_for_background_notification(runner)
    )
    await asyncio.sleep(0)
    runner._notification_queue.push(
      TaskNotification(
        task_id=entry.task_id,
        agent_name=None,
        event="completed",
        summary="durable completion committed",
        timestamp=1.0,
        payload={"kind": "report"},
      )
    )

    assert await asyncio.wait_for(wait_task, timeout=0.1) is True
    assert not child_task.done()

    release_child.set()
    await child_task

  asyncio.run(case())


def test_wait_for_background_notification_rescans_after_interruption() -> None:
  async def case() -> None:
    runner = object.__new__(AgentRunner)
    runner._sid = "sess_wait_rescan"
    runner._notification_queue = NotificationQueue()
    runner._task_registry = TaskRegistry()
    runner._operator_pause_event = asyncio.Event()

    begin = asyncio.Event()
    release_second = asyncio.Event()
    first_entry = runner._task_registry.register("background_agent")
    second_entry = runner._task_registry.register("background_agent")

    async def interrupt_first() -> None:
      await begin.wait()
      runner._task_registry.transition(
        first_entry.task_id,
        TaskState.INTERRUPTED,
      )

    async def complete_second() -> None:
      await begin.wait()
      await release_second.wait()
      runner._task_registry.transition(
        second_entry.task_id,
        TaskState.COMPLETED,
        result={"kind": "report", "report": {"summary": "second done"}},
      )
      runner._notification_queue.push(
        TaskNotification(
          task_id=second_entry.task_id,
          agent_name=None,
          event="completed",
          summary="second done",
          timestamp=1.0,
          payload={"kind": "report"},
        )
      )

    first_task = asyncio.create_task(interrupt_first())
    second_task = asyncio.create_task(complete_second())
    first_entry.asyncio_task = first_task
    second_entry.asyncio_task = second_task
    runner._task_registry.transition(first_entry.task_id, TaskState.RUNNING)
    runner._task_registry.transition(second_entry.task_id, TaskState.RUNNING)

    wait_task = asyncio.create_task(
      AgentRunner._wait_for_background_notification(runner)
    )
    await asyncio.sleep(0)
    begin.set()
    await first_task
    await asyncio.sleep(0)
    assert not wait_task.done()

    release_second.set()
    assert await asyncio.wait_for(wait_task, timeout=0.1) is True
    await second_task

  asyncio.run(case())


def test_wait_for_background_notification_ignores_done_handles_and_honors_pause() -> None:
  async def case() -> None:
    runner = object.__new__(AgentRunner)
    runner._sid = "sess_wait_pause"
    runner._notification_queue = NotificationQueue()
    runner._task_registry = TaskRegistry()
    runner._operator_pause_event = asyncio.Event()

    async def already_done() -> None:
      return

    done_entry = runner._task_registry.register("background_agent")
    done_task = asyncio.create_task(already_done())
    await done_task
    done_entry.asyncio_task = done_task
    runner._task_registry.transition(done_entry.task_id, TaskState.RUNNING)
    assert (
      await asyncio.wait_for(
        AgentRunner._wait_for_background_notification(runner),
        timeout=0.1,
      )
      is False
    )

    runner._task_registry.transition(
      done_entry.task_id,
      TaskState.INTERRUPTED,
    )
    release_live = asyncio.Event()

    async def live_child() -> None:
      await release_live.wait()

    live_entry = runner._task_registry.register("background_agent")
    live_task = asyncio.create_task(live_child())
    live_entry.asyncio_task = live_task
    runner._task_registry.transition(live_entry.task_id, TaskState.RUNNING)

    pause_wait = asyncio.create_task(
      AgentRunner._wait_for_background_notification(runner)
    )
    await asyncio.sleep(0)
    assert not pause_wait.done()
    runner._operator_pause_event.set()
    assert await asyncio.wait_for(pause_wait, timeout=0.1) is False
    assert not live_task.done()

    release_live.set()
    await live_task

  asyncio.run(case())


def test_runner_background_registration_resolves_parent_module_helpers(monkeypatch: Any) -> None:
  transitions: list[tuple[str, TaskState]] = []
  registered_types: list[str] = []
  workflow_metadata_seen: list[WorkflowTaskMetadata | None] = []

  class Registry(TaskRegistry):
    def register(
      self,
      task_type: str,
      agent_name: str | None = None,
      *,
      task_id: str | None = None,
      original_task_id: str | None = None,
      **metadata_kwargs: Any,
    ) -> TaskEntry:
      registered_types.append(task_type)
      return super().register(
        task_type,
        agent_name=agent_name,
        task_id=task_id or "bg_5",
        original_task_id=original_task_id,
        **metadata_kwargs,
      )

    def transition(
      self,
      task_id: str,
      new_state: TaskState,
      *,
      result: dict[str, Any] | None = None,
      error: dict[str, Any] | None = None,
    ) -> TaskEntry:
      transitions.append((task_id, new_state))
      return super().transition(
        task_id,
        new_state,
        result=result,
        error=error,
      )

  class Provider(ModelProvider):
    name = "stub-provider"

  runner = object.__new__(AgentRunner)
  runner._task_registry = Registry(max_inflight=3)
  runner._max_background_tasks = 3
  runner._provider = Provider()
  runner._auth_config = {"model": "stub-model"}
  runner._runner_id = "runner-1"
  runner._role = "writer"
  runner._gateway_session_id = "sess"
  runner._parent_turn_id = "turn-1"
  runner._sid = "sess"
  runner._log = EventLog()

  durable_events: list[dict[str, Any]] = []

  async def _append_durable_event(event: dict[str, Any]) -> None:
    durable_events.append(event)

  runner._append_durable_event = _append_durable_event

  def _prepare_background_task_registration(entry: Any, **kwargs: Any) -> int:
    workflow_metadata_seen.append(kwargs["workflow_task_metadata"])
    entry.metadata["patched_sub_agent_id"] = kwargs["sub_agent_id_for_call_index"](5)
    entry.capability_bind_receipt = kwargs["capability_bind_receipt"]
    return 5

  created_tasks: list[Any] = []

  def _create_task(coro: Any, *, name: str | None = None) -> SimpleNamespace:
    if hasattr(coro, "close"):
      coro.close()
    task = SimpleNamespace(name=name)
    created_tasks.append(task)
    return task

  monkeypatch.setattr(gateway_runner, "_prepare_background_task_registration", _prepare_background_task_registration)
  monkeypatch.setattr(gateway_runner, "_derive_sub_agent_id", lambda session_id, call_index: f"patched-{session_id}-{call_index}")
  monkeypatch.setattr(gateway_runner, "_task_registered_event_payload", lambda entry, **_kwargs: {"type": "patched_registered", "sub": entry.metadata["patched_sub_agent_id"]})
  monkeypatch.setattr(gateway_runner, "_background_task_started_result", lambda entry, *, agent_name: {"patched": entry.task_id, "agent": agent_name})
  monkeypatch.setattr(gateway_runner, "_entry_aware_background_handler", lambda handler, _entry: handler)
  monkeypatch.setattr(gateway_runner, "asyncio", SimpleNamespace(create_task=_create_task))

  async def handler(_tool_input: dict[str, Any], **_kwargs: Any) -> tuple[None, None]:
    return None, None

  workflow_task_metadata = _workflow_task_metadata()
  result, error = asyncio.run(
    AgentRunner._register_background_task(
      runner,
      capability_bind_receipt=_bind_receipt(),
      tool_input={},
      handler=handler,
      task_type="plan_run",
      agent_name="Analyst",
      workflow_task_metadata=workflow_task_metadata,
    )
  )

  assert error is None
  assert created_tasks[0].name == "bg_5"
  assert registered_types == ["plan_run"]
  assert transitions == [("bg_5", TaskState.RUNNING)]
  assert [entry.event for entry in runner._log.entries] == [{
    "type": "interceptor_measurement",
    "measurement": {"concurrent_sub_agents": 1},
  }]
  assert workflow_metadata_seen == [workflow_task_metadata]




def test_background_timeout_and_elapsed_helpers_bound_values() -> None:
  assert background_timeout_value(None) == 60.0
  assert background_timeout_value(-5) == 0.0
  assert background_timeout_value(300) == 120.0
  assert background_timeout_value("45") == 45.0
  assert background_elapsed_seconds(_task(started_at=100.4), now=110.9) == 10
  assert background_elapsed_seconds(_task(started_at=120.0), now=110.0) == 0
  assert background_elapsed_seconds(_task(started_at=100.0, completed_at=105.9), now=110.0) == 5


def test_ensure_sub_agent_semaphore_creates_once() -> None:
  created: list[int] = []

  def factory(limit: int) -> dict[str, int]:
    created.append(limit)
    return {"limit": limit}

  existing = {"limit": 2}

  assert ensure_sub_agent_semaphore(existing, 5, semaphore_factory=factory) is existing
  assert created == []
  assert ensure_sub_agent_semaphore(None, 3, semaphore_factory=factory) == {"limit": 3}
  assert created == [3]


def test_parse_background_result_request_normalizes_valid_inputs() -> None:
  request, error = parse_background_result_request({
    "task_id": " bg_1 ",
    "wait": True,
    "timeout": 300,
    "cursor": " next-page ",
  })

  assert error is None
  assert request == BackgroundResultRequest(
    task_id="bg_1",
    wait=True,
    timeout=120.0,
    cursor="next-page",
  )

  request, error = parse_background_result_request({"task_id": "*"})

  assert error is None
  assert request == BackgroundResultRequest(
    task_id="*",
    wait=False,
    timeout=60.0,
    cursor=None,
  )


def test_parse_background_result_request_preserves_legacy_errors() -> None:
  assert parse_background_result_request({}) == (
    None,
    {"code": "invalid_input", "message": "task_id is required"},
  )
  assert parse_background_result_request({"task_id": "bg_1", "wait": "yes"}) == (
    None,
    {"code": "invalid_input", "message": "wait must be a boolean"},
  )
  assert parse_background_result_request({"task_id": "bg_1", "timeout": "5"}) == (
    None,
    {"code": "invalid_input", "message": "timeout must be a number"},
  )
  assert parse_background_result_request({"task_id": "bg_1", "timeout": True}) == (
    None,
    {"code": "invalid_input", "message": "timeout must be a number"},
  )
  assert parse_background_result_request({"task_id": "bg_1", "timeout": math.inf}) == (
    None,
    {"code": "invalid_input", "message": "timeout must be finite"},
  )
  assert parse_background_result_request({"task_id": "bg_1", "timeout": -math.inf}) == (
    None,
    {"code": "invalid_input", "message": "timeout must be finite"},
  )
  assert parse_background_result_request({"task_id": "bg_1", "timeout": math.nan}) == (
    None,
    {"code": "invalid_input", "message": "timeout must be finite"},
  )
  assert parse_background_result_request({"task_id": "bg_1", "cursor": 3}) == (
    None,
    {
      "code": "invalid_input",
      "message": "cursor must be a non-empty string",
    },
  )
  assert parse_background_result_request({"task_id": "*", "cursor": "next"}) == (
    None,
    {
      "code": "invalid_input",
      "message": "cursor requires one exact task_id",
    },
  )


def test_background_shutdown_selection_helpers_filter_task_handles_and_ids() -> None:
  task_a = object()
  task_b = object()
  task_c = object()
  entries = [
    _task(task_id="bg_1", asyncio_task=task_a),
    _task(task_id="bg_2", asyncio_task=None),
    _task(task_id="bg_3", asyncio_task=task_b),
    _task(task_id="bg_4", asyncio_task=task_c, state=TaskState.COMPLETED),
  ]

  assert background_asyncio_tasks(entries) == [task_a, task_b, task_c]
  assert background_wait_tasks(entries) == [task_a, task_b]
  assert background_task_ids(entries) == ["bg_1", "bg_2", "bg_3", "bg_4"]
  assert background_task_ids_for_asyncio_tasks(entries, [task_b]) == ["bg_3"]


def test_background_shutdown_kill_helpers_preserve_selection_order() -> None:
  task_a = object()
  task_b = object()
  task_c = object()
  entries = [
    _task(task_id="bg_1", asyncio_task=task_a),
    _task(task_id="bg_2", asyncio_task=None),
    _task(task_id="bg_3", asyncio_task=task_b),
    _task(task_id="bg_4", asyncio_task=task_c),
  ]
  killed: list[str] = []

  kill_background_tasks(entries, kill_task=killed.append)

  assert gateway_runner.kill_background_tasks is kill_background_tasks
  assert gateway_runner._kill_background_tasks is kill_background_tasks
  assert killed == ["bg_1", "bg_2", "bg_3", "bg_4"]

  killed.clear()
  kill_background_tasks_for_asyncio_tasks(entries, [task_c, task_a], kill_task=killed.append)

  assert gateway_runner.kill_background_tasks_for_asyncio_tasks is kill_background_tasks_for_asyncio_tasks
  assert gateway_runner._kill_background_tasks_for_asyncio_tasks is kill_background_tasks_for_asyncio_tasks
  assert killed == ["bg_1", "bg_4"]


def test_drain_cancelled_background_tasks_kills_then_drains_pending() -> None:
  task_a = object()
  task_b = object()
  entries = [
    _task(task_id="bg_1", asyncio_task=task_a),
    _task(task_id="bg_2", asyncio_task=task_b),
  ]
  events: list[str] = []

  def kill_task(task_id: str) -> None:
    events.append(f"kill:{task_id}")

  async def wait_fn(
    pending: list[object],
    *,
    timeout: float,
  ) -> tuple[list[object], list[object]]:
    assert pending == [task_a, task_b]
    events.append(f"wait:{timeout}")
    return [task_a], [task_b]

  remaining = asyncio.run(
    drain_cancelled_background_tasks(
      entries,
      [task_a, task_b],
      kill_task=kill_task,
      wait_fn=wait_fn,
      timeout=5.0,
    )
  )

  assert gateway_runner._drain_cancelled_background_tasks is drain_cancelled_background_tasks
  assert events == ["kill:bg_1", "kill:bg_2", "wait:5.0"]
  assert remaining == {task_b}


def test_drain_still_pending_background_tasks_returns_when_all_done() -> None:
  task_a = object()
  task_b = object()
  entries = [
    _task(task_id="bg_1", asyncio_task=task_a),
    _task(task_id="bg_2", asyncio_task=task_b),
  ]
  events: list[str] = []

  def kill_task(task_id: str) -> None:
    events.append(f"kill:{task_id}")

  async def wait_fn(pending: list[object], *, timeout: float) -> tuple[list[object], list[object]]:
    assert pending == [task_a, task_b]
    events.append(f"wait:{timeout}")
    return [task_a, task_b], []

  remaining = asyncio.run(
    drain_still_pending_background_tasks(
      entries,
      [task_a, task_b],
      kill_task=kill_task,
      wait_fn=wait_fn,
      wait_timeout=30.0,
      drain_timeout=5.0,
    )
  )

  assert gateway_runner._drain_still_pending_background_tasks is drain_still_pending_background_tasks
  assert events == ["wait:30.0"]
  assert remaining == set()


def test_drain_still_pending_background_tasks_kills_then_drains_selected_pending() -> None:
  task_a = object()
  task_b = object()
  task_c = object()
  entries = [
    _task(task_id="bg_1", asyncio_task=task_a),
    _task(task_id="bg_2", asyncio_task=task_b),
    _task(task_id="bg_3", asyncio_task=task_c),
  ]
  still_pending = [task_c, task_a]
  events: list[str] = []
  wait_count = 0

  def kill_task(task_id: str) -> None:
    events.append(f"kill:{task_id}")

  async def wait_fn(pending: list[object], *, timeout: float) -> tuple[list[object], list[object]]:
    nonlocal wait_count
    wait_count += 1
    events.append(f"wait:{timeout}")
    if wait_count == 1:
      assert pending == [task_a, task_b, task_c]
      return [task_b], still_pending
    assert set(pending) == {task_a, task_c}
    return [], list(pending)

  remaining = asyncio.run(
    drain_still_pending_background_tasks(
      entries,
      [task_a, task_b, task_c],
      kill_task=kill_task,
      wait_fn=wait_fn,
      wait_timeout=30.0,
      drain_timeout=5.0,
    )
  )

  assert gateway_runner._drain_still_pending_background_tasks is drain_still_pending_background_tasks
  assert events == ["wait:30.0", "kill:bg_1", "kill:bg_3", "wait:5.0"]
  assert remaining == {task_a, task_c}


def test_cancelled_drain_has_hard_elapsed_bound_for_stubborn_task() -> None:
  async def _case() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def _stubborn_worker() -> None:
      started.set()
      while not release.is_set():
        try:
          await release.wait()
        except asyncio.CancelledError:
          continue

    task = asyncio.create_task(_stubborn_worker())
    await started.wait()
    entry = _task(task_id="bg_stubborn", asyncio_task=task)
    def kill_task(_task_id: str) -> None:
      task.cancel()


    started_at = asyncio.get_running_loop().time()
    remaining = await drain_cancelled_background_tasks(
      [entry],
      [task],
      kill_task=kill_task,
      wait_fn=asyncio.wait,
      timeout=0.01,
    )
    elapsed = asyncio.get_running_loop().time() - started_at

    assert task in remaining
    assert elapsed < 0.2

    release.set()
    await asyncio.wait_for(task, timeout=1.0)

  asyncio.run(_case())


def test_grace_then_kill_drain_has_hard_total_bound_for_stubborn_task() -> None:
  async def _case() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def _stubborn_worker() -> None:
      started.set()
      while not release.is_set():
        try:
          await release.wait()
        except asyncio.CancelledError:
          continue

    task = asyncio.create_task(_stubborn_worker())
    await started.wait()
    entry = _task(task_id="bg_stubborn", asyncio_task=task)
    def kill_task(_task_id: str) -> None:
      task.cancel()


    started_at = asyncio.get_running_loop().time()
    remaining = await drain_still_pending_background_tasks(
      [entry],
      [task],
      kill_task=kill_task,
      wait_fn=asyncio.wait,
      wait_timeout=0.01,
      drain_timeout=0.01,
    )
    elapsed = asyncio.get_running_loop().time() - started_at

    assert task in remaining
    assert elapsed < 0.2

    release.set()
    await asyncio.wait_for(task, timeout=1.0)

  asyncio.run(_case())


def test_wait_for_background_tasks_short_circuits_or_waits_for_pending_handles() -> None:
  task_a = object()
  task_b = object()
  task_parked = object()
  task_approval = object()
  entries = [
    _task(task_id="bg_1", asyncio_task=task_a),
    _task(task_id="bg_2", asyncio_task=None),
    _task(task_id="bg_3", asyncio_task=task_b, state=TaskState.COMPLETED),
    # A parked job holds a handle but owes no completion: never waited.
    _task(task_id="bg_5", asyncio_task=task_parked, state=TaskState.PARKED),
    _task(task_id="bg_6", asyncio_task=task_approval, state=TaskState.AWAITING_APPROVAL),
  ]
  calls: list[tuple[list[Any], float]] = []

  async def wait_fn(pending: list[Any], *, timeout: float) -> None:
    calls.append((pending, timeout))

  asyncio.run(wait_for_background_tasks(entries, wait=False, timeout=1.5, wait_fn=wait_fn))
  assert calls == []

  asyncio.run(
    wait_for_background_tasks(
      [_task(task_id="bg_4", asyncio_task=None)],
      wait=True,
      timeout=2.5,
      wait_fn=wait_fn,
    )
  )
  assert calls == []

  asyncio.run(wait_for_background_tasks(entries, wait=True, timeout=3.5, wait_fn=wait_fn))
  assert calls == [([task_a], 3.5)]


def test_a_wait_spans_a_settlement_overrun_until_the_child_reads_completed() -> None:
  # R35 POOL: a child's skill-result settlement outlasted the 5 s wait, its
  # finalizer detached and its asyncio task ended while the entry still read
  # RUNNING; a get_background_result(wait=true) released there and returned
  # `running` 4 s before the late commit. The wait spans that window.
  async def _case() -> None:
    entry = _task(
      task_id="bg_overrun",
      asyncio_task=object(),
      completion_finalizer_detached=True,
      completion_persistence_state="committed",
    )

    async def wait_fn(pending: list[Any], *, timeout: float) -> None:
      return None

    async def late_commit() -> None:
      await asyncio.sleep(0.2)
      entry.state = TaskState.COMPLETED
      entry.completion_finalizer_detached = False

    committer = asyncio.create_task(late_commit())
    await wait_for_background_tasks([entry], wait=True, timeout=5.0, wait_fn=wait_fn)
    assert entry.state is TaskState.COMPLETED
    await committer

    stuck = _task(
      task_id="bg_stuck",
      asyncio_task=object(),
      completion_finalizer_detached=True,
      completion_persistence_state="committed",
    )
    await asyncio.wait_for(
      wait_for_background_tasks([stuck], wait=True, timeout=0.2, wait_fn=wait_fn),
      timeout=2.0,
    )
    assert stuck.state is TaskState.RUNNING

  asyncio.run(_case())


def test_background_result_task_uses_registry_before_log_fallback() -> None:
  registry_task = _task(task_id="bg_registry")
  log_task = _task(task_id="bg_log")
  log_lookups: list[str] = []

  async def log_lookup(task_id: str) -> TaskEntry | None:
    log_lookups.append(task_id)
    if task_id == "bg_log":
      return log_task
    return None

  task, error = asyncio.run(
    background_result_task(
      "bg_registry",
      registry_lookup={"bg_registry": registry_task}.get,
      log_lookup=log_lookup,
    )
  )

  assert task is registry_task
  assert error is None
  assert log_lookups == []

  task, error = asyncio.run(
    background_result_task(
      "bg_log",
      registry_lookup={}.get,
      log_lookup=log_lookup,
    )
  )

  assert task is log_task
  assert error is None
  assert log_lookups == ["bg_log"]


def test_background_result_task_returns_legacy_not_found_error() -> None:
  log_lookups: list[str] = []

  async def log_lookup(task_id: str) -> None:
    log_lookups.append(task_id)
    return None

  task, error = asyncio.run(
    background_result_task(
      "missing",
      registry_lookup={}.get,
      log_lookup=log_lookup,
    )
  )

  assert task is None
  assert error == {"code": "not_found", "message": "Unknown background task: missing"}
  assert log_lookups == ["missing"]


def test_call_before_background_task_start_hook_handles_none_success_and_failure() -> None:
  class Logger:
    def __init__(self) -> None:
      self.warnings: list[tuple[str, tuple[Any, ...]]] = []

    def warning(self, message: str, *args: Any) -> None:
      self.warnings.append((message, args))

  logger = Logger()
  calls: list[str] = []
  resolved_sessions: list[str] = []

  def session_id() -> str:
    resolved_sessions.append("resolved")
    return "sid-2"

  call_before_background_task_start_hook(None, log_session_id=session_id, logger=logger)
  call_before_background_task_start_hook(lambda: calls.append("started"), log_session_id=session_id, logger=logger)

  def failing_hook() -> None:
    calls.append("failing")
    raise RuntimeError("boom")

  call_before_background_task_start_hook(failing_hook, log_session_id=session_id, logger=logger)

  assert calls == ["started", "failing"]
  assert resolved_sessions == ["resolved"]
  assert len(logger.warnings) == 1
  message, args = logger.warnings[0]
  assert message == "[%s] on_before_start hook failed (non-fatal): %s"
  assert args[0] == "sid-2"
  assert isinstance(args[1], RuntimeError)
  assert str(args[1]) == "boom"


def test_entry_aware_background_handler_injects_entry_and_preserves_kwargs() -> None:
  entry = _task(task_id="bg_7")
  seen: dict[str, Any] = {}

  async def handler(tool_input: dict[str, Any], **kwargs: Any) -> tuple[dict[str, Any], None]:
    seen["tool_input"] = tool_input
    seen["kwargs"] = kwargs
    return {"response": "done"}, None

  wrapped = entry_aware_background_handler(handler, entry)

  async def run_wrapped() -> tuple[dict[str, Any], None]:
    return await wrapped(
      {"task": "Collect"},
      call_index=7,
      task_entry="stale-entry",
    )

  result, error = asyncio.run(run_wrapped())

  assert gateway_runner._entry_aware_background_handler is entry_aware_background_handler
  assert result == {"response": "done"}
  assert error is None
  assert seen == {
    "tool_input": {"task": "Collect"},
    "kwargs": {
      "call_index": 7,
      "task_entry": entry,
    },
  }


def test_resume_chain_depth_counts_parents_and_breaks_cycles() -> None:
  tasks = {
    "bg_root": _task(task_id="bg_root"),
    "bg_r1": _task(task_id="bg_r1", original_task_id="bg_root"),
    "bg_r2": _task(task_id="bg_r2", original_task_id="bg_r1"),
  }

  async def lookup(task_id: str) -> TaskEntry | None:
    return tasks.get(task_id)

  assert asyncio.run(resume_chain_depth("bg_r2", task_lookup=lookup)) == 2
  assert asyncio.run(resume_chain_depth("missing", task_lookup=lookup)) == 0

  cycle_tasks = {
    "a": _task(task_id="a", original_task_id="b"),
    "b": _task(task_id="b", original_task_id="a"),
  }

  async def cycle_lookup(task_id: str) -> TaskEntry | None:
    return cycle_tasks.get(task_id)

  assert asyncio.run(resume_chain_depth("a", task_lookup=cycle_lookup)) == 2


def test_resume_root_task_id_follows_parents_and_breaks_cycles() -> None:
  tasks = {
    "bg_root": _task(task_id="bg_root"),
    "bg_r1": _task(task_id="bg_r1", original_task_id="bg_root"),
    "bg_r2": _task(task_id="bg_r2", original_task_id="bg_r1"),
  }

  async def lookup(task_id: str) -> TaskEntry | None:
    return tasks.get(task_id)

  assert asyncio.run(resume_root_task_id("bg_r2", task_lookup=lookup)) == "bg_root"
  assert asyncio.run(resume_root_task_id("missing", task_lookup=lookup)) == "missing"

  cycle_tasks = {
    "a": _task(task_id="a", original_task_id="b"),
    "b": _task(task_id="b", original_task_id="a"),
  }

  async def cycle_lookup(task_id: str) -> TaskEntry | None:
    return cycle_tasks.get(task_id)

  assert asyncio.run(resume_root_task_id("a", task_lookup=cycle_lookup)) == "a"


def test_resumed_task_ids_returns_descendants_in_entry_order() -> None:
  tasks = {
    "bg_root": _task(task_id="bg_root"),
    "bg_r1": _task(task_id="bg_r1", original_task_id="bg_root"),
    "bg_other": _task(task_id="bg_other"),
    "bg_r2": _task(task_id="bg_r2", original_task_id="bg_r1"),
  }

  async def lookup(task_id: str) -> TaskEntry | None:
    return tasks.get(task_id)

  async def root(task_id: str) -> str:
    return await resume_root_task_id(task_id, task_lookup=lookup)

  assert asyncio.run(
    resumed_task_ids(
      "bg_r2",
      task_entries=tasks.values,
      resume_root=root,
    )
  ) == ["bg_r1", "bg_r2"]


def test_resumed_task_ids_lists_entries_after_root_resolution() -> None:
  events: list[str] = []

  async def root(task_id: str) -> str:
    events.append(f"root:{task_id}")
    return "bg_root"

  def entries() -> list[TaskEntry]:
    events.append("list")
    return [
      _task(task_id="bg_root"),
      _task(task_id="bg_r1", original_task_id="bg_root"),
    ]

  assert asyncio.run(
    resumed_task_ids(
      "bg_r1",
      task_entries=entries,
      resume_root=root,
    )
  ) == ["bg_r1"]
  assert events[:2] == ["root:bg_r1", "list"]


def test_resume_task_id_override_handles_absent_original_without_callbacks() -> None:
  calls: list[str] = []

  async def depth(task_id: str) -> int:
    calls.append(f"depth:{task_id}")
    return 0

  async def root(task_id: str) -> str:
    calls.append(f"root:{task_id}")
    return task_id

  assert asyncio.run(
    resume_task_id_override(
      None,
      resume_chain_depth=depth,
      resume_root=root,
    )
  ) is None
  assert calls == []


def test_resume_task_id_override_builds_next_id_at_any_depth() -> None:
  calls: list[str] = []

  async def depth(task_id: str) -> int:
    calls.append(f"depth:{task_id}")
    return 7

  async def root(task_id: str) -> str:
    calls.append(f"root:{task_id}")
    return "bg_root"

  assert asyncio.run(
    resume_task_id_override(
      "bg_root_r7",
      resume_chain_depth=depth,
      resume_root=root,
    )
  ) == "bg_root_r8"
  assert calls == ["depth:bg_root_r7", "root:bg_root_r7"]


def test_resume_root_task_id_from_registry_follows_parents_and_breaks_cycles() -> None:
  tasks = {
    "bg_root": _task(task_id="bg_root"),
    "bg_r1": _task(task_id="bg_r1", original_task_id="bg_root"),
    "bg_r2": _task(task_id="bg_r2", original_task_id="bg_r1"),
  }

  assert resume_root_task_id_from_registry("bg_r2", task_lookup=tasks.get) == "bg_root"
  assert resume_root_task_id_from_registry("missing", task_lookup=tasks.get) == "missing"

  cycle_tasks = {
    "a": _task(task_id="a", original_task_id="b"),
    "b": _task(task_id="b", original_task_id="a"),
  }

  assert resume_root_task_id_from_registry("a", task_lookup=cycle_tasks.get) == "a"


def test_resumed_task_ids_from_registry_returns_descendants_in_entry_order() -> None:
  tasks = {
    "bg_root": _task(task_id="bg_root"),
    "bg_r1": _task(task_id="bg_r1", original_task_id="bg_root"),
    "bg_other": _task(task_id="bg_other"),
    "bg_r2": _task(task_id="bg_r2", original_task_id="bg_r1"),
  }

  assert resumed_task_ids_from_registry(
    "bg_r2",
    task_entries=tasks.values(),
    task_lookup=tasks.get,
  ) == ["bg_r1", "bg_r2"]


def test_background_task_payload_formats_running_completed_and_failed_states() -> None:
  running = _task(
    agent_name="Analyst",
    progress=_progress(
      tool_use_count=2,
      turn_count=3,
      last_tool_name="lookup",
      last_activity_at=115.0,
      output_tokens=42,
    ),
  )
  completed = _task(
    state=TaskState.COMPLETED,
    result={"task_id": "ignored", "status": "ignored", "agent": "ignored", "response": "done"},
  )
  failed = _task(state=TaskState.FAILED, error={"code": "boom"})
  abandoned = _task(
    state=TaskState.FAILED,
    result={
      "kind": "unstructured",
      "version": "1",
      "response": "Resume chain cannot continue",
      "reason": "resume_abandoned",
      "error_detail": "contract drift",
      "fms_results": [],
      "artifact_events": [],
      "usage": {},
      "tools_used": [],
      "warning": "resume_abandoned_code=contract_drift",
    },
  )

  assert background_task_payload(running, elapsed_seconds=25, now=120.0) == {
    "task_id": "bg_1",
    "status": "running",
    "agent": "Analyst",
    "elapsed_seconds": 25,
    "progress": {
      "tools_used": 2,
      "turns": 3,
      "last_tool": "lookup",
      "idle_seconds": 5,
      "output_tokens": 42,
    },
  }
  assert background_task_payload(completed, elapsed_seconds=8, now=120.0) == {
    "task_id": "bg_1",
    "status": "completed",
    "elapsed_seconds": 8,
    "response": "done",
  }
  assert background_task_payload(failed, elapsed_seconds=8, now=120.0) == {
      "task_id": "bg_1",
      "status": "error",
      "elapsed_seconds": 8,
      "error": {"code": "boom", "message": "boom"},
    }
  assert background_task_payload(
    abandoned,
    elapsed_seconds=9,
    now=120.0,
  ) == {
    "task_id": "bg_1",
    "status": "error",
    "elapsed_seconds": 9,
    "kind": "unstructured",
    "version": "1",
    "response": "Resume chain cannot continue",
    "reason": "resume_abandoned",
    "error_detail": "contract drift",
    "fms_results": [],
    "artifact_events": [],
    "usage": {},
    "tools_used": [],
    "warning": "resume_abandoned_code=contract_drift",
  }


def test_background_task_payload_formats_interrupted_and_killed_states() -> None:
  interrupted = _task(
    state=TaskState.INTERRUPTED,
    error={
      "code": "background_completion_persistence_uncertain",
      "message": "completion durability is uncertain",
    },
    metadata={
      "owner_runner_id": "runner-1",
      "owner_role": "writer",
      "sub_agent_id": "sub-1",
      "parent_turn_id": "turn-1",
      "call_index": 2,
      "task_type": "sub_agent",
      "capability_bind": _bind_receipt(model="claude"),
      "resume_chain_depth": 1,
    },
    original_task_id="bg_root",
  )
  killed = _task(
    state=TaskState.KILLED,
    result={
      "kind": "unstructured",
      "version": "1",
      "response": "",
      "reason": "killed",
      "error_detail": "Background task was killed before completion",
      "fms_results": None,
      "artifact_events": None,
      "usage": {},
      "tools_used": [],
      "warning": None,
    },
  )

  interrupted_payload = background_task_payload(
    interrupted,
    elapsed_seconds=12,
    resumed_task_ids=["bg_root_r1"],
    now=120.0,
  )

  assert interrupted_payload["status"] == "interrupted"
  assert interrupted_payload["completed"] is True
  assert interrupted_payload["owner_runner_id"] == "runner-1"
  assert "resumable" not in interrupted_payload
  assert interrupted_payload["resume_chain_depth"] == 1
  assert interrupted_payload["resumed_as"] == ["bg_root_r1"]
  assert interrupted_payload["latest_resume_task_id"] == "bg_root_r1"
  assert interrupted_payload["message"] == "completion durability is uncertain"
  assert interrupted_payload["error"] == {
    "code": "background_completion_persistence_uncertain",
    "message": "completion durability is uncertain",
  }
  assert background_task_payload(killed, elapsed_seconds=6, now=120.0) == {
    "task_id": "bg_1",
    "status": "killed",
    "elapsed_seconds": 6,
    "kind": "unstructured",
    "version": "1",
    "response": "",
    "reason": "killed",
    "error_detail": "Background task was killed before completion",
    "fms_results": None,
    "artifact_events": None,
    "usage": {},
    "tools_used": [],
    "warning": None,
  }

def test_a_completed_child_payload_counts_observed_sources_instead_of_listing_them() -> None:
  # The records are provenance the runtime keeps; a parent reading the reply
  # needs the handle in `values`, which used to sit behind them on page two.
  records = [
    {"document_id": f"edgar:{index:04d}", "source_kind": "filing", "produced_by_tool": "get_filings"}
    for index in range(3)
  ]
  result = {
    "evidence": {"observed_sources": records, "tools_used": ["get_filings"]},
    "values": {"terminal_narrative": {"content_id": "sha256:abc"}},
  }
  completed = _task(state=TaskState.COMPLETED, result=result)

  payload = background_task_payload(completed, elapsed_seconds=8, now=120.0)

  assert payload["evidence"] == {"tools_used": ["get_filings"], "observed_source_count": 3}
  assert payload["values"] == {"terminal_narrative": {"content_id": "sha256:abc"}}
  # The durable result is not changed by what the model is shown.
  assert result["evidence"]["observed_sources"] == records



def test_background_task_payload_formats_parked_state() -> None:
  parked = _task(
    state=TaskState.PARKED,
    metadata={"owner_runner_id": "runner-1", "resume_chain_depth": 0},
  )

  payload = background_task_payload(
    parked,
    elapsed_seconds=12,
    resumed_task_ids=[],
    now=120.0,
  )

  assert payload["status"] == "parked"
  assert payload["completed"] is False
  assert payload["owner_runner_id"] == "runner-1"
  assert payload["resumed_as"] == []
  assert payload["latest_resume_task_id"] is None
  assert payload["message"] == (
    "Background task is parked; resume_background_agent continues it from "
    "its transcript."
  )
  assert "error" not in payload


def test_approval_park_payload_is_not_yet_terminal() -> None:
  # A parent read of an approval park before the continuation's terminal
  # write must not look like a settled run. Absence of a persist is not final.
  parked = _task(
    task_id="c896fd5cef607672918a99aac08d91af",
    state=TaskState.AWAITING_APPROVAL,
    agent_name="postcompile-valuation",
    metadata={"owner_runner_id": "runner-1", "resume_chain_depth": 0},
  )

  payload = background_task_payload(
    parked,
    elapsed_seconds=30,
    resumed_task_ids=[],
    now=120.0,
  )

  assert payload["status"] == "awaiting_approval"
  assert payload["status"] != "running"
  assert payload["status"] != "completed"
  assert payload["completed"] is False
  assert payload["resumed_as"] == []
  assert "not a final outcome" in payload["message"]
  assert "never persisted" not in payload["message"]
  assert "error" not in payload

def test_an_approved_park_read_names_its_successor_not_a_pending_approval() -> None:
  # c77204218d75 audit P2: once the human decides, the work continues as a
  # successor and the source keeps its park state. A read of the source that
  # still said "awaiting approval" told the parent a decision was pending.
  for state in (TaskState.AWAITING_APPROVAL, TaskState.PARKED):
    parked = _task(
      task_id="c896",
      state=state,
      agent_name="postcompile-valuation",
      metadata={"owner_runner_id": "runner-1", "resume_chain_depth": 0},
    )

    payload = background_task_payload(
      parked,
      elapsed_seconds=30,
      resumed_task_ids=["c896_r1", "c896_r2"],
      now=120.0,
    )

    assert payload["completed"] is False
    assert payload["latest_resume_task_id"] == "c896_r2"
    assert "awaiting approval" not in payload["message"]
    assert "resume_background_agent continues it" not in payload["message"]
    assert "c896_r2" in payload["message"]

def test_a_read_inside_the_settlement_window_says_completing_not_running() -> None:
  # R36 runner-f0129-b1231-r36: a wait=true read whose caller timeout ran out
  # while the child's skill-result settlement overran the completion wait
  # returned `running` 41 s after task_completed, and the parent narrated
  # "still running". The work ended; only its terminal commit is pending.
  entry = _task(
    task_id="bg_settling",
    asyncio_task=None,
    completion_finalizer_detached=True,
    completion_persistence_state="committed",
  )

  payload = background_task_payload(entry, elapsed_seconds=150, now=120.0)

  assert payload["status"] == "completing"
  assert payload["completed"] is False
  assert "read again" in payload["message"]


def test_f6_wildcard_read_inside_settlement_window_says_completing_not_running() -> None:
  async def case() -> None:
    runner = object.__new__(AgentRunner)
    runner._task_registry = TaskRegistry()
    runner._task_registry_rebuilt = True
    runner._agent_session_log = None
    runner._background_result_page_state = None
    entry = runner._task_registry.register("background_agent", task_id="bg_settling")
    entry.agent_name = "analyst"
    runner._task_registry.transition(entry.task_id, TaskState.RUNNING)
    entry.completion_finalizer_detached = True
    entry.completion_persistence_state = "committed"

    exact, exact_err = await AgentRunner.get_background_result(
      runner, {"task_id": "bg_settling", "wait": False},
    )
    wildcard, wildcard_err = await AgentRunner.get_background_result(
      runner, {"task_id": "*", "wait": False},
    )
    assert exact_err is None and exact is not None
    assert wildcard_err is None and wildcard is not None
    assert exact["status"] == "completing"
    assert wildcard["tasks"][0]["task_id"] == "bg_settling"
    assert wildcard["tasks"][0]["status"] == "completing"

  asyncio.run(case())



def test_get_background_result_wait_on_approval_park_returns_promptly() -> None:
  async def case() -> None:
    runner = object.__new__(AgentRunner)
    runner._task_registry = TaskRegistry()
    runner._task_registry_rebuilt = True
    runner._agent_session_log = None
    runner._background_result_page_state = None
    parked = runner._task_registry.register("background_agent", task_id="child")
    parked.agent_name = "postcompile-valuation"
    runner._task_registry.transition(parked.task_id, TaskState.AWAITING_APPROVAL)
    held = asyncio.create_task(asyncio.sleep(30))
    parked.asyncio_task = held
    started = asyncio.get_running_loop().time()
    result, error = await AgentRunner.get_background_result(
      runner,
      {"task_id": "child", "wait": True, "timeout": 30},
    )
    elapsed = asyncio.get_running_loop().time() - started
    held.cancel()
    assert error is None
    assert result is not None
    assert elapsed < 1
    assert result["status"] == "awaiting_approval"
    assert result["completed"] is False
    assert result["status"] != "running"
    assert "awaiting approval" in result["message"]
    assert "not a final outcome" in result["message"]
    assert "never persisted" not in result["message"]

    inflight = object.__new__(AgentRunner)
    inflight._task_registry = TaskRegistry()
    inflight._task_registry_rebuilt = True
    inflight._agent_session_log = None
    inflight._background_result_page_state = None
    running = inflight._task_registry.register("background_agent", task_id="live")
    running.agent_name = "postcompile-valuation"
    inflight._task_registry.transition(running.task_id, TaskState.RUNNING)
    release = asyncio.Event()

    async def still_running() -> None:
      await release.wait()

    handle = asyncio.create_task(still_running())
    running.asyncio_task = handle

    async def park_during_wait() -> None:
      await asyncio.sleep(0.05)
      inflight._task_registry.transition(running.task_id, TaskState.AWAITING_APPROVAL)

    asyncio.create_task(park_during_wait())
    started = asyncio.get_running_loop().time()
    parked_result, parked_error = await AgentRunner.get_background_result(
      inflight,
      {"task_id": "live", "wait": True, "timeout": 30},
    )
    elapsed = asyncio.get_running_loop().time() - started
    release.set()
    handle.cancel()
    assert parked_error is None
    assert parked_result is not None
    assert elapsed < 1
    assert parked_result["status"] == "awaiting_approval"
    assert parked_result["completed"] is False

  asyncio.run(case())




def test_background_task_reminder_text_formats_running_tasks() -> None:
  assert background_task_reminder_text([], elapsed_seconds=lambda _task: 0) == ""

  reminder = background_task_reminder_text(
    [
      _task(task_id="bg_1", agent_name="Analyst", progress=_progress(tool_use_count=1, last_tool_name="lookup")),
      _task(task_id="bg_2", agent_name=None, progress=_progress()),
    ],
    elapsed_seconds=lambda task: 7 if task.task_id == "bg_1" else 3,
  )

  assert reminder == "[Background tasks active: bg_1 (Analyst, running, 7s, 1 tools, last: lookup), bg_2 (running, 3s)]"


def test_runner_background_task_payload_delegate_injects_resumed_ids(monkeypatch) -> None:
  monkeypatch.setattr(gateway_runner.time, "time", lambda: 120.0)
  runner = object.__new__(AgentRunner)
  runner._resumed_task_ids_from_registry = lambda _task_id: ["bg_root_r1"]  # type: ignore[method-assign]
  interrupted = _task(
    task_id="bg_root",
    state=TaskState.INTERRUPTED,
    started_at=100.0,
    metadata={"resumable": True},
  )

  payload = AgentRunner._background_task_payload(runner, interrupted)

  assert payload["elapsed_seconds"] == 20
  assert payload["resumed_as"] == ["bg_root_r1"]
  assert payload["latest_resume_task_id"] == "bg_root_r1"


def test_runner_ensure_sub_agent_semaphore_delegates_and_reuses_existing(monkeypatch) -> None:
  created: list[int] = []

  def fake_semaphore(limit: int) -> dict[str, int]:
    created.append(limit)
    return {"limit": limit}

  monkeypatch.setattr(gateway_runner.asyncio, "Semaphore", fake_semaphore)

  runner = object.__new__(AgentRunner)
  runner._sub_agent_semaphore = None
  runner._containment = ContainmentSettings(max_concurrent_children=2)

  semaphore = runner._ensure_sub_agent_semaphore()

  assert semaphore is runner._sub_agent_semaphore
  assert semaphore == {"limit": 2}
  assert created == [2]
  assert runner._ensure_sub_agent_semaphore() is semaphore
  assert created == [2]


def test_runner_resume_chain_depth_delegates_to_background_helper() -> None:
  tasks = {
    "bg_root": _task(task_id="bg_root"),
    "bg_r1": _task(task_id="bg_r1", original_task_id="bg_root"),
    "bg_r2": _task(task_id="bg_r2", original_task_id="bg_r1"),
  }

  async def lookup(task_id: str) -> TaskEntry | None:
    return tasks.get(task_id)

  runner = object.__new__(AgentRunner)
  runner._task_entry_for_chain = lookup

  assert asyncio.run(runner._resume_chain_depth("bg_r2")) == 2


def test_runner_resume_root_task_id_delegates_to_background_helper() -> None:
  tasks = {
    "bg_root": _task(task_id="bg_root"),
    "bg_r1": _task(task_id="bg_r1", original_task_id="bg_root"),
    "bg_r2": _task(task_id="bg_r2", original_task_id="bg_r1"),
  }

  async def lookup(task_id: str) -> TaskEntry | None:
    return tasks.get(task_id)

  runner = object.__new__(AgentRunner)
  runner._task_entry_for_chain = lookup

  assert asyncio.run(runner._resume_root_task_id("bg_r2")) == "bg_root"


def test_runner_resumed_task_ids_delegates_after_registry_rebuild() -> None:
  registry = TaskRegistry()
  registry.register("background_agent", task_id="bg_root")
  registry.register(
    "background_agent",
    task_id="bg_r1",
    original_task_id="bg_root",
  )
  registry.register("background_agent", task_id="bg_other")
  registry.register(
    "background_agent",
    task_id="bg_r2",
    original_task_id="bg_r1",
  )

  rebuilt: list[bool] = []

  async def rebuild() -> None:
    rebuilt.append(True)

  runner = object.__new__(AgentRunner)
  runner._task_registry = registry
  runner._rebuild_task_registry_from_log = rebuild

  async def lookup(task_id: str) -> TaskEntry | None:
    return runner._task_registry.get(task_id)

  runner._task_entry_for_chain = lookup

  assert asyncio.run(runner._resumed_task_ids("bg_root")) == ["bg_r1", "bg_r2"]
  assert rebuilt == [True]


def test_runner_resume_registry_helpers_delegate_to_background_helpers() -> None:
  registry = TaskRegistry()
  registry.register("background_agent", task_id="bg_root")
  registry.register(
    "background_agent",
    task_id="bg_r1",
    original_task_id="bg_root",
  )
  registry.register(
    "background_agent",
    task_id="bg_r2",
    original_task_id="bg_r1",
  )

  runner = object.__new__(AgentRunner)
  runner._task_registry = registry

  assert runner._resume_root_task_id_from_registry("bg_r2") == "bg_root"
  assert runner._resumed_task_ids_from_registry("bg_root") == ["bg_r1", "bg_r2"]


def test_task_correlation_payload_prefers_metadata_and_preserves_original_id() -> None:
  entry = _task(
    task_id="bg_2",
    capability_bind_receipt=_bind_receipt(provider="openai", model="gpt-5.2"),
    original_task_id="bg_root",
    metadata={
      "owner_runner_id": "runner-meta",
      "owner_role": "sub_agent",
      "sub_agent_id": "sub-2:sess",
      "parent_turn_id": "turn-1",
      "call_index": 2,
      "task_type": "resume",
      "capability_bind": _bind_receipt(provider="xai", model="grok-4"),
    },
  )

  assert task_correlation_payload(entry, runner_id="runner-fallback", role="writer") == {
    "task_id": "bg_2",
    "owner_runner_id": "runner-meta",
    "owner_role": "sub_agent",
    "sub_agent_id": "sub-2:sess",
    "parent_turn_id": "turn-1",
    "call_index": 2,
    "task_type": "resume",
    "capability_bind": _bind_receipt(provider="openai", model="gpt-5.2"),
    "original_task_id": "bg_root",
  }


def _workflow_task_metadata(**overrides: Any) -> WorkflowTaskMetadata:
  values: dict[str, Any] = {
    "workflow_run_id": "wfr_123",
    "plan_id": "plan_456",
    "phase_number": 1,
    "revision": 2,
    "node_id": "research-competitors",
    "attempt_number": 3,
    "attempt_id": "attempt-3",
    "operation": AgentOperationRef(
      namespace="agent-operation",
      name="research-competitors",
      version="v1",
      digest="sha256:" + "1" * 64,
    ),
    "admitted_plan_digest": "sha256:" + "2" * 64,
    "admitted_task_digest": "sha256:" + "3" * 64,
    "model_bind_digest": "sha256:" + "4" * 64,
    "capability_binding_digest": "sha256:" + "5" * 64,
    "tool_grant_digest": "sha256:" + "6" * 64,
    "result_requirement": ResultRequirement(
      mode="narrative",
      terminal_narrative="required",
      outcome=OutcomeRequirement(
        required=False,
        source="none",
      ),
    ),
    "item_key": "competitor:ACME",
  }
  values.update(overrides)
  return WorkflowTaskMetadata(**values)


def test_workflow_terminal_delivery_is_coalesced_at_workflow_boundary() -> None:
  workflow_entry = _task(
    metadata={
      WORKFLOW_TASK_METADATA_KEY: _workflow_task_metadata().payload(),
    },
  )
  ordinary_entry = _task(metadata={"task_type": "background"})

  assert workflow_owns_terminal_notification(workflow_entry) is True
  assert workflow_owns_terminal_notification(ordinary_entry) is False


def test_workflow_task_metadata_is_frozen_closed_and_canonical() -> None:
  metadata = _workflow_task_metadata()
  assert metadata.payload() == {
    "workflow_run_id": "wfr_123",
    "plan_id": "plan_456",
    "phase_number": 1,
    "revision": 2,
    "node_id": "research-competitors",
    "attempt_number": 3,
    "attempt_id": "attempt-3",
    "operation": metadata.operation.model_dump(mode="json"),
    "admitted_plan_digest": "sha256:" + "2" * 64,
    "admitted_task_digest": "sha256:" + "3" * 64,
    "model_bind_digest": "sha256:" + "4" * 64,
    "capability_binding_digest": "sha256:" + "5" * 64,
    "tool_grant_digest": "sha256:" + "6" * 64,
    "result_requirement": metadata.result_requirement.model_dump(mode="json"),
    "item_key": "competitor:ACME",
  }
  assert WorkflowTaskMetadata.from_payload(metadata.payload()) == metadata
  assert not hasattr(metadata, "__dict__")
  with pytest.raises(FrozenInstanceError):
    metadata.node_id = "forged"  # type: ignore[misc]
  with pytest.raises(TypeError):
    # Intentional checker laundering: mapping expansion prevents the checker from
    # treating "unexpected" as a constructor keyword so runtime closure is exercised.
    WorkflowTaskMetadata(
      **{
        **metadata.payload(),
        "unexpected": "open-metadata",
      }
    )
  with pytest.raises(ValueError, match="exact schema"):
    WorkflowTaskMetadata.from_payload({
      **metadata.payload(),
      "unexpected": "open-metadata",
    })


@pytest.mark.parametrize(
  ("field_name", "value", "message"),
  [
    ("workflow_run_id", " wfr_123", "workflow_run_id"),
    ("plan_id", "", "plan_id"),
    ("node_id", "bad\nnode", "control characters"),
    ("item_key", " ", "item_key"),
    ("phase_number", 0, "positive integer"),
    ("revision", True, "positive integer"),
    ("attempt_number", -1, "positive integer"),
    ("attempt_id", " attempt-3", "attempt_id"),
    ("admitted_task_digest", "sha256:not-a-digest", "canonical sha256"),
  ],
)
def test_workflow_task_metadata_rejects_noncanonical_values(
  field_name: str,
  value: Any,
  message: str,
) -> None:
  with pytest.raises(ValueError, match=message):
    _workflow_task_metadata(**{field_name: value})


def test_workflow_task_metadata_is_server_owned_and_correlates_both_events() -> None:
  trusted = _workflow_task_metadata()
  forged = _workflow_task_metadata(
    workflow_run_id="wfr_forged",
    plan_id="plan_forged",
    node_id="forged-node",
  ).payload()
  tool_input = {
    WORKFLOW_TASK_METADATA_KEY: forged,
    "workflow_run_id": "wfr_forged",
    "plan_id": "plan_forged",
    "phase_number": 99,
    "revision": 99,
    "node_id": "forged-node",
    "attempt_number": 99,
    "item_key": "forged:item",
  }
  registration_metadata = background_task_registration_metadata(
    owner_runner_id="runner-1",
    owner_role="writer",
    sub_agent_id="sub3:sess",
    parent_turn_id="turn-1",
    call_index=3,
    capability_bind_receipt=_bind_receipt(),
    cost_observation_threshold_usd=2.0,
    original_task_id=None,
    tool_input=tool_input,
    workflow_task_metadata=trusted,
  )
  assert registration_metadata[WORKFLOW_TASK_METADATA_KEY] == trusted.payload()

  entry = _task(metadata=registration_metadata)
  correlation = task_correlation_payload(
    entry,
    runner_id="runner-fallback",
    role="writer",
  )
  for field_name, expected in trusted.payload().items():
    assert correlation[field_name] == expected

  registered = task_registered_event_payload(
    entry,
    correlation_payload=correlation,
    agent_name="Analyst",
    parent_session_id="sess-parent",
  )
  entry.metadata[WORKFLOW_TASK_METADATA_KEY]["node_id"] = "mutated-later"
  completed = task_completed_event_payload(
    entry,
    TaskState.COMPLETED,
    correlation_payload=correlation,
    completed_at=123.5,
  )
  assert registered["metadata"][WORKFLOW_TASK_METADATA_KEY] == trusted.payload()
  for event in (registered, completed):
    for field_name, expected in trusted.payload().items():
      assert event[field_name] == expected

  untrusted_only = background_task_registration_metadata(
    owner_runner_id="runner-1",
    owner_role="writer",
    sub_agent_id="sub3:sess",
    parent_turn_id="turn-1",
    call_index=3,
    capability_bind_receipt=_bind_receipt(),
    cost_observation_threshold_usd=2.0,
    original_task_id=None,
    tool_input=tool_input,
  )
  assert WORKFLOW_TASK_METADATA_KEY not in untrusted_only
  assert "workflow_run_id" not in task_correlation_payload(
    _task(metadata=untrusted_only),
    runner_id="runner-fallback",
    role="writer",
  )


def test_task_completed_event_payload_extends_correlation_without_mutating_it() -> None:
  entry = _task(
    result={"response": "done"},
    error=None,
  )
  correlation = {
    "task_id": "bg_1",
    "owner_runner_id": "runner-1",
    "owner_role": "writer",
  }

  payload = task_completed_event_payload(
    entry,
    TaskState.COMPLETED,
    correlation_payload=correlation,
    completed_at=123.5,
  )

  assert payload == {
    "task_id": "bg_1",
    "owner_runner_id": "runner-1",
    "owner_role": "writer",
    "type": "task_completed",
    "final_state": "completed",
    "completed_at": 123.5,
    "result": {"response": "done"},
    "error": None,
  }
  assert correlation == {
    "task_id": "bg_1",
    "owner_runner_id": "runner-1",
    "owner_role": "writer",
  }


def test_task_registered_payload_and_started_result_shape_outputs() -> None:
  entry = _task(
    task_id="bg_4",
    started_at=42.5,
    metadata={"sub_agent_id": "sub-4"},
  )
  correlation = {
    "task_id": "bg_4",
    "owner_runner_id": "runner-1",
    "owner_role": "writer",
    "capability_bind": _bind_receipt(),
  }

  payload = task_registered_event_payload(
    entry,
    correlation_payload=correlation,
    agent_name="Analyst",
    parent_session_id="sess-parent",
  )
  entry.metadata["sub_agent_id"] = "mutated"

  assert payload == {
    "type": "task_registered",
    "task_id": "bg_4",
    "owner_runner_id": "runner-1",
    "owner_role": "writer",
    "capability_bind": _bind_receipt(),
    "task_type": "background_agent",
    "agent_name": "Analyst",
    "parent_session_id": "sess-parent",
    "metadata": {"sub_agent_id": "sub-4"},
    "started_at": 42.5,
  }
  assert background_task_started_result(entry, agent_name="Analyst") == {
    "task_id": "bg_4",
    "status": "running",
    "agent": "Analyst",
  }
  assert background_task_started_result(entry, agent_name=None) == {
    "task_id": "bg_4",
    "status": "running",
  }


def test_runner_task_correlation_delegate_supplies_runner_defaults() -> None:
  runner = object.__new__(AgentRunner)
  runner._runner_id = "runner-default"
  runner._role = "writer"

  assert AgentRunner._task_correlation_payload(runner, _task(task_id="bg_3", metadata={})) == {
    "task_id": "bg_3",
    "owner_runner_id": "runner-default",
    "owner_role": "writer",
    "sub_agent_id": None,
    "parent_turn_id": None,
    "call_index": None,
    "task_type": "background",
    "capability_bind": _bind_receipt(),
  }


def test_background_registration_helpers_parse_observation_threshold_and_call_index() -> None:
  assert parse_cost_observation_threshold_usd("1.25") == 1.25
  assert parse_cost_observation_threshold_usd(0) is None
  assert parse_cost_observation_threshold_usd(-1) is None
  assert parse_cost_observation_threshold_usd(True) is None
  assert parse_cost_observation_threshold_usd("bad") is None
  assert parse_cost_observation_threshold_usd(math.inf) is None

  assert background_task_call_index("bg_3") == 3
  assert background_task_call_index("bg_3_r2") == 3
  assert background_task_call_index("custom") == 0


def test_background_registration_metadata_includes_optional_fields() -> None:
  bind_receipt = _bind_receipt()
  metadata = background_task_registration_metadata(
    owner_runner_id="runner-1",
    owner_role="writer",
    sub_agent_id="sub3:sess",
    parent_turn_id="turn-1",
    call_index=3,
    capability_bind_receipt=bind_receipt,
    cost_observation_threshold_usd=1.25,
    original_task_id="bg_root",
    tool_input={
      "resume_chain_depth": 2,
    },
  )

  assert metadata == {
    "owner_runner_id": "runner-1",
    "owner_role": "writer",
    "sub_agent_id": "sub3:sess",
    "parent_turn_id": "turn-1",
    "call_index": 3,
    "task_type": "background",
    "capability_bind": bind_receipt,
    "cost_observation_threshold_usd": 1.25,
    "original_task_id": "bg_root",
    "resume_chain_depth": 2,
  }
  correlation = task_correlation_payload(
    _task(metadata=metadata),
    runner_id="runner-fallback",
    role="writer",
  )
  assert correlation["cost_observation_threshold_usd"] == 1.25


@pytest.mark.parametrize("missing_bind", [None, {}, "receipt", 7])
def test_background_registration_metadata_requires_capability_bind(
  missing_bind: object,
) -> None:
  """Durable registrations must carry the exact binding (B7).

  A bind-less durable record could only fail late at resume, so the write
  path refuses it up front instead of persisting it.
  """

  with pytest.raises(ValueError, match="capability_bind"):
    background_task_registration_metadata(
      owner_runner_id="runner-1",
      owner_role="writer",
      sub_agent_id="sub3:sess",
      parent_turn_id="turn-1",
      call_index=3,
      capability_bind_receipt=missing_bind,  # type: ignore[arg-type]
      cost_observation_threshold_usd=None,
      original_task_id=None,
      tool_input={},
    )


@pytest.mark.parametrize("missing_bind", [None, {}])
def test_prepare_background_task_registration_requires_capability_bind(
  missing_bind: object,
) -> None:
  entry = _task(task_id="bg_3", metadata={})

  with pytest.raises(ValueError, match="capability_bind"):
    prepare_background_task_registration(
      entry,
      tool_input={},
      capability_bind_receipt=missing_bind,  # type: ignore[arg-type]
      owner_runner_id="runner-1",
      owner_role="writer",
      sub_agent_id_for_call_index=lambda call_index: f"sub-{call_index}",
      parent_turn_id="turn-1",
      original_task_id=None,
    )


def test_task_registered_event_payload_refuses_bind_less_correlation() -> None:
  entry = _task(task_id="bg_4", metadata={})

  with pytest.raises(ValueError, match="capability_bind"):
    task_registered_event_payload(
      entry,
      correlation_payload={
        "task_id": "bg_4",
        "owner_runner_id": "runner-1",
        "owner_role": "writer",
      },
      agent_name="Analyst",
      parent_session_id="sess-parent",
    )


def test_register_background_task_requires_capability_bind_before_registration() -> None:
  class Registry(TaskRegistry):
    def register(
      self,
      task_type: str,
      agent_name: str | None = None,
      *,
      task_id: str | None = None,
      original_task_id: str | None = None,
      **metadata_kwargs: Any,
    ) -> TaskEntry:
      raise AssertionError(
        "bind-less registration must refuse before reserving a task"
      )

  runner = object.__new__(AgentRunner)
  runner._task_registry = Registry(max_inflight=3)
  runner._max_background_tasks = 3

  async def handler(_tool_input: dict[str, Any], **_kwargs: Any):
    return None, None

  with pytest.raises(ValueError, match="capability_bind"):
    asyncio.run(
      AgentRunner._register_background_task(
        runner,
        tool_input={},
        handler=handler,
        capability_bind_receipt=None,  # type: ignore[arg-type]
      )
    )
  # Intentional checker laundering: resolving __call__ dynamically hides the
  # deliberately omitted required keyword while preserving the runtime contract test.
  invoke_registration = getattr(
    AgentRunner._register_background_task,
    "__call__",
  )
  with pytest.raises(TypeError, match="capability_bind_receipt"):
    asyncio.run(
      invoke_registration(
        runner,
        tool_input={},
        handler=handler,
      )
    )


def test_prepare_background_task_registration_mutates_entry_and_returns_call_index() -> None:
  entry = _task(
    task_id="bg_3_r2",
    metadata={"existing": "kept"},
  )

  call_indexes: list[int] = []

  def sub_agent_id(call_index: int) -> str:
    call_indexes.append(call_index)
    return f"sub-{call_index}:sess"

  call_index = prepare_background_task_registration(
    entry,
    tool_input={
      "provider": " anthropic ",
      "model": " claude ",
      "cost_observation_threshold_usd": "1.5",
      "resume_chain_depth": 1,
    },
    capability_bind_receipt=_bind_receipt(),
    owner_runner_id="runner-1",
    owner_role="writer",
    sub_agent_id_for_call_index=sub_agent_id,
    parent_turn_id="turn-1",
    original_task_id="bg_3",
    workflow_task_metadata=_workflow_task_metadata(),
  )

  assert gateway_runner._prepare_background_task_registration is prepare_background_task_registration
  assert call_index == 3
  assert call_indexes == [3]
  assert entry.capability_bind_receipt == _bind_receipt()
  assert entry.metadata == {
    "existing": "kept",
    "owner_runner_id": "runner-1",
    "owner_role": "writer",
    "sub_agent_id": "sub-3:sess",
    "parent_turn_id": "turn-1",
    "call_index": 3,
    "task_type": "background",
    "capability_bind": _bind_receipt(),
    "cost_observation_threshold_usd": 1.5,
    "original_task_id": "bg_3",
    "resume_chain_depth": 1,
    WORKFLOW_TASK_METADATA_KEY: _workflow_task_metadata().payload(),
  }


def test_register_background_task_rejects_untyped_workflow_metadata_before_registration() -> None:
  class Registry(TaskRegistry):
    def register(
      self,
      task_type: str,
      agent_name: str | None = None,
      *,
      task_id: str | None = None,
      original_task_id: str | None = None,
      **metadata_kwargs: Any,
    ) -> TaskEntry:
      pytest.fail("invalid workflow metadata must reject before registration")

  runner = object.__new__(AgentRunner)
  runner._task_registry = Registry(max_inflight=2)
  runner._max_background_tasks = 2

  async def handler(_tool_input: dict[str, Any], **_: Any) -> tuple[None, None]:
    pytest.fail("invalid workflow metadata must reject before dispatch")

  with pytest.raises(TypeError, match="exact WorkflowTaskMetadata"):
    asyncio.run(
      runner._register_background_task(
        capability_bind_receipt=_bind_receipt(),
        tool_input={},
        handler=handler,
        workflow_task_metadata=_workflow_task_metadata().payload(),  # type: ignore[arg-type]
      )
    )


def test_runner_cancel_background_task_requests_idempotent_cancellation() -> None:
  class CancellationProbe:
    calls = 0

    def cancel(self) -> None:
      self.calls += 1

  registry = TaskRegistry()
  entry = registry.register("background_agent")
  probe = CancellationProbe()
  entry.asyncio_task = probe  # type: ignore[assignment]
  runner = object.__new__(AgentRunner)
  runner._task_registry = registry

  assert runner.cancel_background_task(entry.task_id) is True
  assert entry.termination_intent == "cancelled"
  assert probe.calls == 1
  assert runner.cancel_background_task(entry.task_id) is False
  assert runner.cancel_background_task("bg_missing") is False
  with pytest.raises(ValueError, match="canonical non-empty"):
    runner.cancel_background_task(" bg_1")


def _resume_lineage_admission(
  task_id: str,
  *,
  resume_of: AdmittedTask | None = None,
  restart_of_attempt_id: str | None = None,
  storage_id: str = "alice",
  logical_task: LogicalTaskRef | None = None,
) -> AdmittedTask:
  if logical_task is None:
    logical_task = (
      resume_of.logical_task
      if resume_of is not None
      else OrdinaryDelegationTaskRef(
        delegation_id="delegation:approval-lineage",
        operation=AgentOperationRef(
          namespace="agent-operation",
          name="research",
          version="1",
          digest=sha256_digest({"operation": "research"}),
        ),
      )
    )
  base = sealed_admitted_task(
    logical_task=logical_task,
    attempt=AttemptRef(
      attempt_number=1,
      attempt_id=f"attempt:{task_id}",
      physical_task_id=task_id,
      restart_of_attempt_id=restart_of_attempt_id,
    ),
    result_requirement=ResultRequirement(outcome=OutcomeRequirement()),
  )
  assert base.model_bind is not None
  payload = base.model_dump(mode="json", exclude={"admitted_task_digest"})
  payload["operation"]["resumable"] = True
  payload["execution_snapshot"]["resume_mechanics"]["resumable"] = True
  payload["execution_snapshot"]["admitted_context"] = AdmittedContextWire(
    tenant=AdmittedTenant(
      tenant_id=f"tenant:{storage_id}",
      storage_id=storage_id,
      role="owner",
    ),
    research_binding=AdmittedResearchBinding(research_file_id=None),
    capability_bind=base.model_bind,
    children=(),
    tool_grant=tuple(tool.tool_id for tool in base.tool_grant.tools),
    budget_share=None,
    env_projection=(),
    approval_route="parent_delegated",
    handle_grants=(),
    placement="in_process",
    lineage=AdmittedLineage(parent_job_id="root:approval-lineage", depth=1),
  ).model_dump(mode="json")
  if resume_of is not None:
    payload["attempt"]["attempt_number"] = resume_of.attempt.attempt_number + 1
    payload["attempt"]["resume_of_task_id"] = resume_of.attempt.physical_task_id
    payload["execution_snapshot"]["resume_instruction"] = "Continue the exact admitted task."
  seal_admitted_task_payload(payload)
  return AdmittedTask.model_validate(payload)


def _resume_lineage_runner(*tasks: AdmittedTask) -> AgentRunner:
  runner = object.__new__(AgentRunner)
  runner._task_registry = TaskRegistry()
  runner._agent_session_log = None
  for admitted in tasks:
    entry = runner._task_registry.register(
      "background_agent",
      task_id=admitted.attempt.physical_task_id,
      original_task_id=admitted.attempt.resume_of_task_id,
    )
    entry.admitted_task = admitted
  return runner


def test_runner_resume_successor_matches_exact_direct_and_multihop_admission() -> None:
  async def _case() -> None:
    original = _resume_lineage_admission("bg_original")
    first = _resume_lineage_admission("bg_first", resume_of=original)
    successor = _resume_lineage_admission("bg_successor", resume_of=first)
    runner = _resume_lineage_runner(original, first, successor)

    assert await runner._is_resume_successor(first, "bg_original") is True
    assert await runner._is_resume_successor(successor, "bg_original") is True
    assert await runner._is_resume_successor(successor, "bg_first") is True
    assert await runner._is_resume_successor(first, "bg_successor") is False
    assert await runner._is_resume_successor(successor, "bg_successor") is False

  asyncio.run(_case())


@pytest.mark.parametrize(
  "invalid_lineage",
  [
    "sibling",
    "restart",
    "restart_and_resume",
    "cross_tenant",
    "cross_tenant_intermediate",
    "unrelated_logical_task",
    "cycle",
    "registration_link_mismatch",
    "physical_id_mismatch",
    "missing_tenant",
    "missing_admission",
    "executing_admission_mismatch",
  ],
)
def test_runner_resume_successor_rejects_non_resume_authority(
  invalid_lineage: str,
) -> None:
  async def _case() -> None:
    original = _resume_lineage_admission("bg_original")
    successor = _resume_lineage_admission("bg_successor", resume_of=original)
    target_id = "bg_original"
    extra_tasks: tuple[AdmittedTask, ...] = ()
    if invalid_lineage == "sibling":
      sibling = _resume_lineage_admission("bg_sibling", resume_of=original)
      extra_tasks = (sibling,)
      target_id = "bg_sibling"
    elif invalid_lineage == "restart":
      successor = _resume_lineage_admission(
        "bg_successor",
        restart_of_attempt_id=original.attempt.attempt_id,
      )
    elif invalid_lineage == "restart_and_resume":
      successor = _resume_lineage_admission(
        "bg_successor",
        resume_of=original,
        restart_of_attempt_id=original.attempt.attempt_id,
      )
    elif invalid_lineage == "cross_tenant":
      successor = _resume_lineage_admission(
        "bg_successor", resume_of=original, storage_id="bob",
      )
    elif invalid_lineage == "cross_tenant_intermediate":
      first = _resume_lineage_admission(
        "bg_first", resume_of=original, storage_id="bob",
      )
      successor = _resume_lineage_admission("bg_successor", resume_of=first)
      extra_tasks = (first,)
    elif invalid_lineage == "unrelated_logical_task":
      successor = _resume_lineage_admission(
        "bg_successor",
        resume_of=original,
        logical_task=OrdinaryDelegationTaskRef(
          delegation_id="delegation:unrelated",
          operation=original.logical_task.operation,
        ),
      )
    elif invalid_lineage == "cycle":
      original = _resume_lineage_admission("bg_original", resume_of=successor)
    elif invalid_lineage == "missing_tenant":
      payload = successor.model_dump(mode="json", exclude={"admitted_task_digest"})
      payload["execution_snapshot"]["admitted_context"]["tenant"] = None
      seal_admitted_task_payload(payload)
      successor = AdmittedTask.model_validate(payload)
    runner = _resume_lineage_runner(original, successor, *extra_tasks)
    successor_entry = runner._task_registry.get("bg_successor")
    original_entry = runner._task_registry.get("bg_original")
    assert successor_entry is not None and original_entry is not None
    if invalid_lineage == "registration_link_mismatch":
      successor_entry.original_task_id = "bg_unrelated"
    elif invalid_lineage == "physical_id_mismatch":
      original_entry.task_id = "bg_different_physical_id"
    elif invalid_lineage == "missing_admission":
      original_entry.admitted_task = None
    elif invalid_lineage == "executing_admission_mismatch":
      payload = successor.model_dump(mode="json", exclude={"admitted_task_digest"})
      payload["objective"] = "A different admission at the same physical id."
      seal_admitted_task_payload(payload)
      successor_entry.admitted_task = AdmittedTask.model_validate(payload)

    assert await runner._is_resume_successor(successor, target_id) is False

  asyncio.run(_case())


@pytest.mark.parametrize("durable_link_matches", [True, False])
def test_runner_resume_successor_uses_evicted_canonical_durable_predecessors(
  tmp_path: Path,
  durable_link_matches: bool,
) -> None:
  async def _case() -> None:
    original = _resume_lineage_admission("bg_original")
    first = _resume_lineage_admission("bg_first", resume_of=original)
    successor = _resume_lineage_admission("bg_successor", resume_of=first)
    runner = _resume_lineage_runner()
    runner._task_registry = TaskRegistry(max_retained=0)
    durable_log = AgentSessionLog(path=tmp_path / "lineage.jsonl")
    runner._agent_session_log = durable_log
    for admitted in (original, first):
      task_id = admitted.attempt.physical_task_id
      entry = runner._task_registry.register(
        "background_agent",
        task_id=task_id,
        original_task_id=admitted.attempt.resume_of_task_id,
      )
      entry.admitted_task = admitted
      registration = {
        "type": "task_registered",
        "event_schema_version": 2,
        "task_id": task_id,
        "task_type": "background_agent",
        "started_at": 100.0,
        "original_task_id": (
          "bg_unrelated"
          if task_id == "bg_first" and not durable_link_matches
          else admitted.attempt.resume_of_task_id
        ),
        "metadata": {"admitted_task": admitted.model_dump(mode="json")},
      }
      await durable_log.append(registration)
      result = terminal_task_result(
        admitted,
        status="interrupted",
        reason="The admitted attempt requires continuation.",
      )
      await durable_log.append({
        "type": "task_completed",
        "task_id": task_id,
        "final_state": "interrupted",
        "completed_at": 125.0,
        "result": result.model_dump(mode="json"),
        "error": None,
      })
      runner._task_registry.transition(
        task_id, TaskState.INTERRUPTED, result=result.model_dump(mode="json"),
      )
    successor_entry = runner._task_registry.register(
      "background_agent",
      task_id="bg_successor",
      original_task_id="bg_first",
    )
    successor_entry.admitted_task = successor
    assert runner._task_registry.get("bg_original") is None
    assert runner._task_registry.get("bg_first") is None

    assert (
      await runner._is_resume_successor(successor, "bg_original")
      is durable_link_matches
    )

  asyncio.run(_case())


def test_parked_completion_commits_parked_and_journals_the_park_without_publication() -> None:
  async def _case() -> None:
    admitted = _resume_lineage_admission("bg_parked")
    runner = _resume_lineage_runner(admitted)
    entry = runner._task_registry.get("bg_parked")
    assert entry is not None
    runner._task_registry.transition("bg_parked", TaskState.RUNNING)
    result = terminal_task_result(
      admitted,
      status="interrupted",
      reason="turns_exhausted",
    )
    entry.task_result = result
    entry.completion_persistence_state = "committed"
    parked: list[tuple[str, str]] = []

    async def append_task_parked(task_id: str, reason: str) -> None:
      parked.append((task_id, reason))

    async def settlement_not_owed(bg_task: TaskEntry) -> bool:
      raise AssertionError("a parked job owes no completion")

    async def publication_not_owed(bg_task: TaskEntry) -> None:
      raise AssertionError("a parked job owes no completion")

    runner._append_task_parked = append_task_parked
    runner._ensure_required_skill_result_settled = settlement_not_owed
    runner._ensure_agent_completion_published = publication_not_owed

    await runner._settle_and_commit_background_completion_live(
      entry,
      final_state=task_state_for_result(result),
      result=result.model_dump(mode="json"),
      error=None,
    )

    assert entry.state is TaskState.PARKED
    assert entry.completed is False
    assert parked == [("bg_parked", "turns_exhausted")]

  asyncio.run(_case())
