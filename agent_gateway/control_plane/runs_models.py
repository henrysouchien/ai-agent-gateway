from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from fastapi import Body
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agent_workflow_contracts.input_requests import RequestedInput
from agent_workflow_contracts.models import DeclaredToolNotHeld
from agent_workflow_contracts.research_file_contract import is_research_file_id
from agent_gateway.control_run_lifecycle import ControlRunState
from agent_gateway.events import Confidence
from agent_gateway.completion_reads import CompletionRead
from agent_workflow_contracts.exact_refs import (
  ArtifactRef,
  CriticalFactorsArtifactRef,
  ForecastAssumptionSetRef,
  ScenarioSetRef,
  SourceBundleId,
)
from agent_gateway.launch_facts import IndustryName, LaunchModelVersionRef
from agent_gateway.tool_availability import ToolRulesDocument, ToolRulesField
from model_authority.thinking import parse_effort

ChatRunState = ControlRunState
AutonomousRunState = ControlRunState

MAX_OPERATOR_MESSAGE_ID_LEN = 2048
MAX_PENDING_APPROVALS_CLOSE_REASON_LEN = 20_000


def validate_operator_message_id(value: object) -> str:
  if not isinstance(value, str) or not 1 <= len(value) <= MAX_OPERATOR_MESSAGE_ID_LEN:
    raise ValueError("operator message_id must contain 1 to 2048 characters")
  if value[0].isspace() or value[-1].isspace():
    raise ValueError("operator message_id must not contain leading or trailing whitespace")
  return value


def validate_pending_approvals_close_reason(
  status: Literal["closed", "not_yet_closed"],
  reason: str | None,
) -> None:
  if status == "closed":
    if reason is not None:
      raise ValueError("closed pending_approvals_close cannot carry a reason")
  else:
    if not isinstance(reason, str) or not 1 <= len(reason) <= MAX_PENDING_APPROVALS_CLOSE_REASON_LEN:
      raise ValueError("not_yet_closed pending_approvals_close reason must contain 1 to 20000 characters")
    if reason[0].isspace() or reason[-1].isspace():
      raise ValueError("not_yet_closed pending_approvals_close reason must not contain leading or trailing whitespace")
    if "\x00" in reason:
      raise ValueError("not_yet_closed pending_approvals_close reason must not contain NUL")


class VerdictSummaryResponse(BaseModel):
  verdict_token: str
  confidence: Confidence | None
  one_line_summary: str
  skill_run_id: str


class StagedProposalResponse(BaseModel):
  """A proposal staged by the run that still requires an apply step (LH-26)."""

  proposal_id: str
  status: str
  requires_apply: bool = True
  expires_at: str | None = None
  subcommand: str | None = None
  ticker: str | None = None
  research_file_id: int | None = None
  skill_run_id: str | None = None


class PendingApprovalResponse(BaseModel):
  pending_id: str
  approval_id: str
  tool_name: str
  tool_input: dict[str, Any]
  planned_change: dict[str, Any] | None = None
  resolved_qualifier: str | None
  reason: str | None
  allow_persistent_approval: bool
  requested_at: str


class ToolResultSummaryResponse(BaseModel):
  """Bounded server-observed summary of the latest completed tool call."""

  tool_call_id: str
  tool_name: str
  status: str | None = None
  succeeded: bool
  subcommand: str | None = None
  gate_code: str | None = None
  artifact_ref: str | None = None
  proposal_id: str | None = None
  verdict: str | None = None
  stage_receipt_status: str | None = None
  error_code: str | None = None
  error_message: str | None = None
  error_recoverable: bool | None = None


class AutonomousResultReference(BaseModel):
  model_config = ConfigDict(extra="forbid")

  kind: Literal["skill_run", "artifact", "proposal", "output_memory"]
  ref: str = Field(..., min_length=1)
  skill_run_id: str | None = None


class AutonomousTerminalFailureCause(BaseModel):
  model_config = ConfigDict(extra="forbid")

  tool_name: str | None = None
  code: str | None = None
  invariant: str | None = None
  message: str | None = None
  next_call: dict[str, Any] | str | None = None


class AutonomousTerminalReceipt(BaseModel):
  model_config = ConfigDict(extra="forbid")

  run_id: str = Field(..., min_length=1)
  disposition: Literal[
    "completed",
    "failed",
    "interrupted",
    "cancelled",
    "paused",
  ]
  # The last process's exit status; `disposition` is the outcome (a cancelled run carries 0 here).
  exit_code: int | None
  error: str | None
  failure_cause: AutonomousTerminalFailureCause | None = None
  terminal_reason: Literal["writer_lease_already_held"] | None
  completed_at: str
  log_ref: str = Field(..., min_length=1)
  result_refs: list[AutonomousResultReference] = Field(default_factory=list)

  @model_validator(mode="after")
  def _validate_terminal_outcome(self) -> AutonomousTerminalReceipt:
    if self.disposition == "completed" and (
      self.exit_code != 0 or self.error is not None or self.failure_cause is not None
    ):
      raise ValueError(
        "completed terminal receipt requires exit_code=0 and error=null"
      )
    if (
      self.terminal_reason is not None
      and self.disposition != "interrupted"
    ):
      raise ValueError(
        "terminal receipt reason requires an interrupted disposition"
      )
    return self

class AutonomousRunRecordPaths(BaseModel):
  model_config = ConfigDict(extra="forbid")

  log: str | None = None
  events: str | None = None
  tool_result_spill: str | None = None


class DispatchScope(BaseModel):
  """Redacted, browser-safe structured scope for control-plane dispatches."""

  model_config = ConfigDict(extra="forbid")

  kind: Literal["portfolio"]
  source: Literal["active_default", "user_selected"]
  portfolio_name: str
  portfolio_id: str | None = None
  display_name: str | None = None

  @field_validator("portfolio_name")
  @classmethod
  def _validate_portfolio_name(cls, value: str) -> str:
    if not value.strip():
      raise ValueError("portfolio_name must be a non-empty string")
    return value

  @field_validator("portfolio_id", "display_name")
  @classmethod
  def _validate_optional_scope_string(cls, value: str | None, info: Any) -> str | None:
    if value is None:
      return value
    if not value.strip():
      raise ValueError(f"{info.field_name} must be omitted, null, or a non-empty string")
    return value


class ChatRunResponse(BaseModel):
  kind: Literal["chat"]
  run_id: str
  session_id: str
  agent: Literal["hank"]
  channel: str
  user_id: str
  owner_user_id: str | None = None
  raw_user_id: str | None = None
  user_slug: str | None = None
  risk_user_id: int | None = None
  user_email: str | None = None
  user_aliases: list[str] = Field(default_factory=list)
  identity_status: str | None = None
  state: ChatRunState
  started_at: str
  ended_at: str | None
  cost_usd: float | None
  initial_message: str
  skill_run_ids: list[str]
  current_verdict: VerdictSummaryResponse | None
  pending_approval: PendingApprovalResponse | None
  latest_tool_result: ToolResultSummaryResponse | None = None
  dispatch_scope: DispatchScope | None = None
  completion: CompletionRead | None = None


class PendingApprovalsClose(BaseModel):
  model_config = ConfigDict(extra="forbid")

  status: Literal["closed", "not_yet_closed"]
  reason: str | None = None

  @model_validator(mode="after")
  def _validate_reason(self) -> "PendingApprovalsClose":
    validate_pending_approvals_close_reason(self.status, self.reason)
    return self


class AutonomousInputAnswer(BaseModel):
  model_config = ConfigDict(extra="forbid", strict=True)
  decision_id: str
  tool_call_id: str
  answer: dict[str, Any]


class InputRequestResponse(BaseModel):
  model_config = ConfigDict(extra="forbid", strict=True)
  decision_id: str
  tool_call_id: str
  control_run_id: str
  request: RequestedInput
  requested_at: str
  delivered: bool
  state: Literal["pending", "delivered", "acknowledged", "withdrawn"]
  answer_digest: str | None
  acknowledged_at: str | None


class AutonomousRunResponse(BaseModel):
  input_requests: list[InputRequestResponse] = Field(default_factory=list)
  input_requests_status: Literal["ok", "unreadable"] = "ok"
  kind: Literal["autonomous"]
  run_id: str
  task_id: str
  agent: Literal["hank"]
  profile: str
  mode: str
  skill: str | None
  task: str | None
  ticker: str | None
  channel: str
  user_id: str
  owner_user_id: str | None = None
  raw_user_id: str | None = None
  user_slug: str | None = None
  risk_user_id: int | None = None
  user_email: str | None = None
  user_aliases: list[str] = Field(default_factory=list)
  identity_status: str | None = None
  state: AutonomousRunState
  exit_code: int | None = None
  pending_approvals_close: PendingApprovalsClose | None = None
  error: str | None = None
  terminal_receipt: AutonomousTerminalReceipt | None = None
  record_paths: AutonomousRunRecordPaths | None = None
  messageable: bool = False
  started_at: str
  ended_at: str | None
  cost_usd: float | None
  skill_run_ids: list[str]
  current_verdict: VerdictSummaryResponse | None
  staged_proposals: list[StagedProposalResponse] = Field(default_factory=list)
  resumable: bool = False
  # The run is live and the owner could resume it once stopped: pause is offered.
  pausable: bool = False
  pause_requested: bool = False
  resumed_from: str | None = None
  resumed_as: list[str] = Field(default_factory=list)
  latest_resume_run_id: str | None = None
  dispatch_scope: DispatchScope | None = None
  schedule_id: str | None = None
  schedule_name: str | None = None
  completion: CompletionRead | None = None
  # Declared tools the launch cap did not hold. Empty when the cap held every
  # declared tool, or when the record predates the field.
  declared_tools_not_held: list[DeclaredToolNotHeld] = Field(default_factory=list)
  consumed_operator_message_ids: list[str] = Field(default_factory=list)

  @field_validator("consumed_operator_message_ids")
  @classmethod
  def _validate_consumed_operator_message_ids(cls, values: list[str]) -> list[str]:
    for value in values:
      validate_operator_message_id(value)
    return values


class ChatMessage(BaseModel):
  role: str
  content: str


class ChatDispatchRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  kind: Literal["chat"]
  message: str = Field(..., min_length=1)
  channel: str = Field(..., min_length=1)
  model_key: str | None = None
  effort: str | None = None
  catalog_revision: str | None = None
  skill: str | None = None
  ticker: str | None = None
  deadline_sec: int | None = Field(default=None, ge=1)
  context: dict[str, Any] = Field(default_factory=dict)
  dispatch_scope: DispatchScope | None = None

  @field_validator("effort", mode="before")
  @classmethod
  def _normalize_effort(cls, value: Any) -> str | None:
    parsed = parse_effort(value)
    return parsed.value if parsed is not None else None

  @model_validator(mode="after")
  def _require_complete_selection(self) -> "ChatDispatchRequest":
    if self.catalog_revision is not None and self.model_key is None:
      raise ValueError("catalog_revision requires an explicit model_key")
    return self


class AutonomousDispatchRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  kind: Literal["autonomous"]
  profile: str | None = None
  mode: Literal["once", "task", "skill", "pack"] | None = None
  skill: str | None = None
  task: str | None = None
  pack: str | None = None
  ticker: str | None = None
  context: str | None = None
  channel: str | None = None
  research_file_id: int | None = Field(default=None, ge=1)
  dispatch_start_decision_id: int | None = Field(default=None, ge=0, strict=True)
  dispatch_scope: DispatchScope | None = None
  # False runs the child with --no-deliver: no external delivery of the output.
  deliver: bool = Field(default=True, strict=True)
  # A published preset name the skill launch's subtree admits under.
  model_preset: str | None = None
  # The caller's instruction for a skill run, rendered in its first message
  # between the binding header and the skill's own invocation. Never parsed
  # for a binding: ticker and research file ride their typed fields.
  objective: str | None = None
  # Exact refs an earlier step already produced. Admission counts a present
  # value; the child receives the same value and fetches that artifact.
  model_version_ref: LaunchModelVersionRef | None = None
  source_bundle_id: SourceBundleId | None = None
  forecast_assumption_set_ref: ForecastAssumptionSetRef | None = None
  scenario_set_ref: ScenarioSetRef | None = None
  critical_factors_ref: CriticalFactorsArtifactRef | None = None
  industry: IndustryName | None = None
  artifact_ref: ArtifactRef | None = None
  # Rules that narrow this run's tools: a rules document, parsed here into the
  # tool-availability owner's typed document and carried as that to the run
  # owner, which stores it with the run. Absent, the run carries no launch rules.
  tool_rules: Annotated[ToolRulesDocument, ToolRulesField("control-door launch tool_rules")] | None = None

  @field_validator("research_file_id", mode="before")
  @classmethod
  def _reject_coerced_research_file_id(cls, value: Any) -> Any:
    if value is None:
      return None
    if not is_research_file_id(value):
      raise ValueError("research_file_id must be a positive integer")
    return value

  @field_validator("model_preset")
  @classmethod
  def _require_named_model_preset(cls, value: str | None) -> str | None:
    if value is None:
      return None
    name = value.strip()
    if not name:
      raise ValueError("model_preset must be a published preset name")
    return name

  @field_validator("objective")
  @classmethod
  def _require_objective_text(cls, value: str | None) -> str | None:
    if value is None:
      return None
    text = value.strip()
    if not text:
      raise ValueError("objective must be non-empty text")
    if "\x00" in text:
      raise ValueError("objective must not contain NUL")
    return text

  @model_validator(mode="after")
  def _require_exclusive_mode_payload(self) -> "AutonomousDispatchRequest":
    if self.objective is not None and self.mode != "skill":
      raise ValueError("objective requires mode='skill'")
    if self.mode is None:
      return self
    skill = (self.skill or "").strip()
    task = (self.task or "").strip()
    pack = (self.pack or "").strip()
    ticker = (self.ticker or "").strip()
    context = (self.context or "").strip()
    if self.mode == "once":
      if skill or task or pack or ticker or context:
        raise ValueError("mode='once' does not accept skill, task, pack, ticker, or context")
      if self.research_file_id is not None:
        raise ValueError("mode='once' does not accept research_file_id")
      return self
    if self.mode == "task":
      if not task:
        raise ValueError("mode='task' requires task")
      if skill or pack:
        raise ValueError("mode='task' does not accept skill or pack")
      return self
    if self.mode == "pack":
      if not pack:
        raise ValueError("mode='pack' requires pack")
      if skill or task or ticker or context:
        raise ValueError("mode='pack' does not accept skill, task, ticker, or context")
      return self
    if not skill:
      raise ValueError("mode='skill' requires skill")
    if task or pack:
      raise ValueError("mode='skill' does not accept task or pack")
    return self


ControlRunDispatchRequest = Annotated[
  Union[ChatDispatchRequest, AutonomousDispatchRequest],
  Body(discriminator="kind"),
]


class AutonomousDispatchResponse(BaseModel):
  run: AutonomousRunResponse
  task_id: str
  run_id: str
  log_path: str
  started_at: int
  cmd: list[str]
  resumed_from: str | None = None


class ChatDispatchResponse(BaseModel):
  run: ChatRunResponse
  chat_session_token: str
  chat_session_id: str
  chat_session_expires_at: int


RunDispatchResponse = Union[ChatDispatchResponse, AutonomousDispatchResponse]
RunResponse = Union[ChatRunResponse, AutonomousRunResponse]


class RunsListResponse(BaseModel):
  runs: list[RunResponse]


class RunLogsResponse(BaseModel):
  run_id: str
  log_lines: list[str]
  more_available: bool


class ChatContinuationRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  messages: list[ChatMessage]
  request_id: str | None = None
  context: dict[str, Any] = Field(default_factory=dict)
  model_key: str | None = None
  effort: str | None = None
  catalog_revision: str | None = None
  deadline_sec: int | None = Field(default=None, ge=1)

  @field_validator("effort", mode="before")
  @classmethod
  def _normalize_effort(cls, value: Any) -> str | None:
    parsed = parse_effort(value)
    return parsed.value if parsed is not None else None

  @model_validator(mode="after")
  def _require_complete_selection(self) -> "ChatContinuationRequest":
    if self.catalog_revision is not None and self.model_key is None:
      raise ValueError("catalog_revision requires an explicit model_key")
    return self


class AutonomousRunMessageRequest(BaseModel):
  message: str = Field(..., min_length=1)
  message_id: str | None = None

  @field_validator("message_id")
  @classmethod
  def _validate_message_id(cls, value: str | None) -> str | None:
    return validate_operator_message_id(value) if value is not None else None


class AutonomousResumeRequest(BaseModel):
  context: str | None = None
  message: str | None = None
  request_id: str | None = None
  input_answer: AutonomousInputAnswer | None = None


RunMessageRequest = Union[ChatContinuationRequest, AutonomousRunMessageRequest]


class RunEnvelopeResponse(BaseModel):
  run: RunResponse
  message_id: str | None = None
  delivery_status: Literal["delivered", "continued", "duplicate"] | None = None


__all__ = [
  "AutonomousDispatchRequest",
  "AutonomousDispatchResponse",
  "AutonomousResumeRequest",
  "AutonomousResultReference",
  "AutonomousRunMessageRequest",
  "AutonomousRunRecordPaths",
  "AutonomousRunResponse",
  "AutonomousRunState",
  "AutonomousTerminalFailureCause",
  "AutonomousTerminalReceipt",
  "ChatContinuationRequest",
  "ChatDispatchRequest",
  "ChatDispatchResponse",
  "ChatMessage",
  "ChatRunResponse",
  "ChatRunState",
  "ControlRunDispatchRequest",
  "DispatchScope",
  "PendingApprovalResponse",
  "PendingApprovalsClose",
  "RunDispatchResponse",
  "RunEnvelopeResponse",
  "RunLogsResponse",
  "RunMessageRequest",
  "RunResponse",
  "RunsListResponse",
  "ToolResultSummaryResponse",
  "VerdictSummaryResponse",
  "MAX_OPERATOR_MESSAGE_ID_LEN",
  "MAX_PENDING_APPROVALS_CLOSE_REASON_LEN",
  "validate_operator_message_id",
  "validate_pending_approvals_close_reason",
]
