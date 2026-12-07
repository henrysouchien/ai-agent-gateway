"""Canonical construction of immutable child execution prompts and mechanics."""

from __future__ import annotations

import datetime
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from agent_workflow_contracts import (
  AgentExecutionSnapshot,
  AgentOperationSnapshot,
  AgentResumeMechanics,
  ProviderToolDefinition,
  ResultRequirement,
  ToolGrant,
)
from agent_workflow_contracts.models import AdmittedContextWire


class MissingGrantedToolDefinitionsError(ValueError):
  """Raised when an admitted ToolGrant names tool(s) absent from provider definitions."""

  code: str = "missing_granted_tool_definitions"

  def __init__(self, missing_tools: Iterable[str]) -> None:
    self.missing_tools: tuple[str, ...] = tuple(sorted(missing_tools))
    super().__init__(
      "provider tool definitions are missing for grant: " + ", ".join(self.missing_tools)
    )


def provider_tool_definitions_for_grant(
  definitions: Sequence[Mapping[str, Any]],
  *,
  grant: ToolGrant,
) -> tuple[ProviderToolDefinition, ...]:
  """Freeze exactly the provider definitions named by one resolved grant.

  The grant is the child's *available* set, so every granted tool has its
  definition frozen here, shown or not. Which of them the child is first shown
  is not recorded in this tuple: the snapshot's
  ``admitted_context.on_demand_tool_ids`` marks the on-demand part, and a load
  reads the frozen definition (``sealed_tool_loads.SealedToolSet``), so a
  resume replays the same schemas.
  """

  if not isinstance(grant, ToolGrant):
    raise TypeError("grant must be a ToolGrant")
  exact_granted_tools = tuple(entry.tool_id for entry in grant.tools)
  granted_set = frozenset(exact_granted_tools)
  by_name: dict[str, ProviderToolDefinition] = {}
  for definition in definitions:
    name = definition.get("name")
    if name not in granted_set:
      continue
    if name in by_name:
      raise ValueError(f"duplicate provider tool definition: {name}")
    snapshot = ProviderToolDefinition(definition=dict(definition))
    by_name[snapshot.name] = snapshot
  missing = granted_set - by_name.keys()
  if missing:
    raise MissingGrantedToolDefinitionsError(missing)
  return tuple(by_name[name] for name in exact_granted_tools if name in by_name)


def render_result_instructions(requirement: ResultRequirement) -> str:
  """Render the ordinary child guidance for a substantive final message."""

  if not isinstance(requirement, ResultRequirement):
    raise TypeError("requirement must be a ResultRequirement")
  return "\n".join((
    "## Child Result",
    "",
    "Return the complete substantive result in your final assistant message.",
    "Your final assistant message is the authoritative child result.",
  ))


def build_agent_execution_snapshot(
  *,
  operation: AgentOperationSnapshot,
  result_instructions: str,
  admission_date: str | None = None,
  persisted_methodology_state: Any | None = None,
  methodology_state_instructions: str | None = None,
  context_instructions: str | None = None,
  max_tokens: int | None = None,
  cost_observation_threshold_usd: float | None,
  provider_tool_definitions: tuple[ProviderToolDefinition, ...],
  resume_instruction: str | None = None,
  admitted_context: AdmittedContextWire | None = None,
) -> AgentExecutionSnapshot:
  """Freeze every model-visible prompt byte and execution mechanic at admission."""

  if not isinstance(operation, AgentOperationSnapshot):
    raise TypeError("operation must be an AgentOperationSnapshot")
  exact_date = (
    datetime.date.today().isoformat()
    if admission_date is None
    else admission_date
  )
  sections = [operation.instructions, f"Current date: {exact_date}"]
  if persisted_methodology_state is not None:
    state_instructions = str(methodology_state_instructions or "").strip()
    if not state_instructions:
      raise ValueError(
        "persisted methodology state requires exact rendered instructions"
      )
    sections.append(state_instructions)
  elif methodology_state_instructions is not None:
    raise ValueError(
      "methodology state instructions require persisted methodology state"
    )
  if context_instructions is not None:
    exact_context = context_instructions.strip()
    if not exact_context:
      raise ValueError("context instructions must be non-empty when provided")
    sections.append(exact_context)
  exact_result_instructions = result_instructions.strip()
  if not exact_result_instructions:
    raise ValueError("result instructions must be non-empty")
  sections.append(exact_result_instructions)
  exact_resume_instruction = (
    resume_instruction.strip() if resume_instruction is not None else None
  )
  if resume_instruction is not None and not exact_resume_instruction:
    raise ValueError("resume instruction must be non-empty when provided")
  return AgentExecutionSnapshot(
    system_prompt="\n\n".join(sections),
    admission_date=exact_date,
    persisted_methodology_state=persisted_methodology_state,
    max_tokens=max_tokens,
    result_instructions=exact_result_instructions,
    cost_observation_threshold_usd=cost_observation_threshold_usd,
    provider_tool_definitions=provider_tool_definitions,
    resume_mechanics=AgentResumeMechanics(
      resumable=operation.resumable,
      transcript_strategy="durable_reconstruction",
      prompt_strategy="reuse_exact",
      tool_grant_strategy="reissue_exact",
      control_message_strategy="admitted_exact",
    ),
    resume_instruction=exact_resume_instruction,
    admitted_context=admitted_context,
  )


def resume_agent_execution_snapshot(
  snapshot: AgentExecutionSnapshot,
  *,
  resume_instruction: str,
) -> AgentExecutionSnapshot:
  """Bind one exact continuation instruction without rebuilding prior config."""

  if not isinstance(snapshot, AgentExecutionSnapshot):
    raise TypeError("snapshot must be an AgentExecutionSnapshot")
  exact_instruction = resume_instruction.strip()
  if not exact_instruction:
    raise ValueError("resume instruction must be non-empty")
  return snapshot.model_copy(update={"resume_instruction": exact_instruction})


__all__ = [
  "build_agent_execution_snapshot",
  "provider_tool_definitions_for_grant",
  "render_result_instructions",
  "resume_agent_execution_snapshot",
]
