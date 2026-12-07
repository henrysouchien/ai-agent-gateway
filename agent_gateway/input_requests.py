"""A child's typed input waiters, shared with its operator-inbox reader."""

import asyncio
from collections.abc import Mapping

from agent_workflow_contracts.input_requests import AnswerValue, AnswerValueAdapter
from pydantic import BaseModel, ConfigDict


class InputContinuation(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)
  decision_id: str
  tool_call_id: str
  answer: AnswerValue
  session_log_path: str


class InputAnswerWaiters:
  def __init__(self) -> None:
    self.answers: dict[str, tuple[str, dict[str, object]]] = {}
    self.pending: dict[str, asyncio.Future[tuple[str, dict[str, object]]]] = {}

  def deliver(self, decision_id: str, tool_call_id: str, answer: Mapping[str, object]) -> None:
    value = AnswerValueAdapter.validate_python(answer)
    payload = (tool_call_id, value.model_dump(mode="json"))
    previous = self.answers.get(decision_id)
    if previous is not None and previous != payload:
      raise RuntimeError("input_answer_conflict")
    self.answers[decision_id] = payload
    waiter = self.pending.get(decision_id)
    if waiter is not None and not waiter.done():
      waiter.set_result(payload)

  async def wait(self, decision_id: str) -> tuple[str, dict[str, object]]:
    if decision_id in self.answers:
      return self.answers[decision_id]
    future: asyncio.Future[tuple[str, dict[str, object]]] = asyncio.get_running_loop().create_future()
    self.pending[decision_id] = future
    try:
      return await future
    finally:
      self.pending.pop(decision_id, None)
