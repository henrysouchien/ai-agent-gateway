from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agent_gateway.agent_session_log import AgentSessionLog
from agent_workflow_contracts import AgentCompletionEnvelope
from agent_gateway.skills import SkillLoader
from agent_gateway.sub_agent_narrative_result import task_result_from_execution
from agent_gateway.task_registry import TaskRegistry

from .test_sub_agent import _Runner, _handler


def test_f4_foreground_child_uses_single_registry_entry_with_committed_receipts(
  tmp_path: Path,
) -> None:
  """Foreground child must journal and publish against its registry-owned TaskEntry."""

  class _ForegroundDurableRunner(_Runner):
    def __init__(self) -> None:
      super().__init__()
      self._task_registry = TaskRegistry()
      self._gateway_session_id = "session-f4"
      self._full_session_id = "session-f4"
      self._runner_id = "parent-runner-f4"
      self._role = "writer"
      self._workspace_dir = tmp_path
      self.session_log = AgentSessionLog(tmp_path / "session.jsonl")
      self._agent_session_log = self.session_log

    async def _append_durable_event(self, event: dict[str, Any]) -> object:
      return await self.session_log.append(event)

    async def spawn_sub_agent(self, task: str, **kwargs: Any):
      _ = task
      result = task_result_from_execution(
        [
          {"type": "tool_call_start", "tool_name": "fetch_financials"},
          {"type": "interrupted", "reason": "soft_budget_abort"},
        ],
        logical_task=kwargs["logical_task"],
        attempt=kwargs["attempt"],
        requirement=kwargs["result_requirement"],
        provenance=kwargs["result_provenance"],
        final_narrative=None,
        stalled=False,
      )
      return result, None

  runner = _ForegroundDurableRunner()
  result, error = asyncio.run(
    _handler(
      runner,
      loader=SkillLoader(tmp_path / "skills"),
    )(
      {
        "objective": "Verify foreground single attempt.",
        "background": False,
      }
    )
  )

  assert error is None
  AgentCompletionEnvelope.model_validate(result)
  tasks = runner._task_registry.list_tasks()
  assert len(tasks) == 1
  task_id = tasks[0].task_id

  entry = runner._task_registry.get(task_id)
  assert entry is not None
  assert entry.metadata.get("sub_agent_id") is not None

  completion_read = runner._task_registry.completion_read()
  assert len(completion_read["children"]) == 1
  child_facts = completion_read["children"][0]
  assert child_facts["task_id"] == task_id
  assert child_facts["sub_agent_id"] is not None
  assert child_facts["registration_persistence_state"] == "committed"
  assert child_facts["completion_persistence_state"] == "committed"
