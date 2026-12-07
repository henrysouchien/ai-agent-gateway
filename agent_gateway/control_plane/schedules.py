from __future__ import annotations

import asyncio
from contextlib import contextmanager
import fcntl
import hashlib
import inspect
import json
import logging
import os
import re
import secrets
import time as monotonic_time

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Mapping, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, ValidationInfo, field_validator, model_validator
from model_authority.selection import capture_selection_snapshot

from agent_gateway.admission import (
  ParentContext,
  default_root_provenance,
  root_context,
  root_context_from_identity,
)
from agent_gateway.approval_route import ControlPlaneApprovalRoute
from agent_workflow_contracts.models import AdmittedResearchBinding, AdmittedTenant
from agent_gateway.autonomous_capability_handoff import AutonomousLaunchAdmissionRefused
from agent_gateway.artifact_paths import user_data_dir
from agent_gateway.autonomous_run_store import (
  LaunchCause,
  LegacyLaunches,
  NoLaunch,
  StoredLaunch,
)
from agent_gateway.autonomous_runner import AutonomousAdmissionClosed, AutonomousRegistry
from agent_gateway.autonomous_runner_start import LaunchCauseAlreadyReserved
from agent_gateway.launch_facts import IndustryName, LaunchFacts, LaunchModelVersionRef, context_with_refs
from agent_workflow_contracts.exact_refs import (
  ArtifactRef,
  CriticalFactorsArtifactRef,
  ForecastAssumptionSetRef,
  ScenarioSetRef,
  SourceBundleId,
)
from agent_gateway.session import AuthManager, GatewaySession
from agent_gateway.role_validation import require_exact_role
from agent_gateway.named_refusal import NamedRefusal
from agent_gateway.tool_availability import ToolRulesDocument, ToolRulesField, parse_tool_rules_document

from .runs_chat_helpers import _require_control_session
from .runs_helpers import (
  AutonomousDispatchResponse,
  _autonomous_pending_approval_refs,
  _autonomous_run_from_task,
  _autonomous_task_for_user,
)
from .runs_models import DispatchScope
from agent_gateway.artifact_paths import user_desk_root
from agent_gateway.user_identity_mapping import parse_storage_identity
from agent_gateway.session import session_owner_user_id
from agent_gateway.single_user_policy import ApprovalPolicyReader, launching_for_owner


logger = logging.getLogger(__name__)


ScheduleSource = Literal["launchd", "jobs-mcp"]
AgentScheduleSource = Literal["agent-gateway"]
_AGENT_RUN_SCHEDULE_KIND = "agent_run_schedule"

_AGENT_RUN_SCHEDULE_BACKEND = "agent-gateway"
_AGENT_RUN_SCHEDULE_FILENAME = "agent-run-schedules.json"
_SCHEDULE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_TIME_OF_DAY_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_TICKER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,31}$")
_AGENT_SCHEDULE_POLL_INTERVAL_ENV = "AGENT_GATEWAY_AGENT_RUN_SCHEDULE_POLL_SECONDS"
# Retry delay for a same-root claimed occurrence with no recorded launch.
_AGENT_SCHEDULE_CLAIM_STALE_AFTER_SECONDS = 15 * 60

OccurrencePhase = Literal["claimed", "launched", "handled", "not_launched", "unknown"]
OccurrenceEvent = Literal[
  "claim",
  "launch_delivered",
  "standing_lane_handled",
  "launch_aborted",
  "refused",
  "schedule_unavailable",
  "launch_unknown",
  "launch_legacy",
  "unprovable",
  "deferred",
]

OCCURRENCE_PHASES: frozenset[str] = frozenset({
  "claimed", "launched", "handled", "not_launched", "unknown",
})
FINAL_OCCURRENCE_PHASES: frozenset[str] = frozenset({
  "launched", "handled", "not_launched", "unknown",
})
OCCURRENCE_EVENTS: frozenset[str] = frozenset({
  "claim",
  "launch_delivered",
  "standing_lane_handled",
  "launch_aborted",
  "refused",
  "schedule_unavailable",
  "launch_unknown",
  "launch_legacy",
  "unprovable",
  "deferred",
})

_OCCURRENCE_TRANSITIONS: dict[tuple[OccurrencePhase | None, OccurrenceEvent], OccurrencePhase | None] = {
  (None, "claim"): "claimed",
  ("claimed", "launch_delivered"): "launched",
  ("claimed", "standing_lane_handled"): "handled",
  ("claimed", "launch_aborted"): "not_launched",
  ("claimed", "refused"): "not_launched",
  ("claimed", "schedule_unavailable"): "not_launched",
  ("claimed", "launch_unknown"): "unknown",
  ("claimed", "launch_legacy"): "unknown",
  ("claimed", "unprovable"): "unknown",
  ("claimed", "deferred"): None,
}


class InvalidOccurrenceTransitionError(ValueError):
  """A timer-occurrence lifecycle transition refused by the transition table."""

  def __init__(self, phase: str | None, event: str) -> None:
    self.phase = phase
    self.event = event
    super().__init__(f"invalid occurrence transition: phase={phase!r}, event={event!r}")


def next_occurrence_phase(
  phase: OccurrencePhase | None,
  event: OccurrenceEvent,
) -> OccurrencePhase | None:
  """Pure transition table for schedule timer occurrences; refuses every unlisted pair."""
  key = (phase, event)
  if key not in _OCCURRENCE_TRANSITIONS:
    raise InvalidOccurrenceTransitionError(phase, event)
  return _OCCURRENCE_TRANSITIONS[key]


@dataclass(frozen=True, slots=True)
class Claimed:
  """An occurrence claimed by a firer token."""

  due_at: str
  claim_id: str
  record: dict[str, Any]


@dataclass(frozen=True, slots=True)
class NotClaimable:
  """The schedule occurrence could not be claimed right now."""

  reason: str


@dataclass(frozen=True, slots=True)
class OccurrenceApplied:
  """An occurrence settlement applied."""

  record: dict[str, Any] | None
  occurrence: dict[str, Any]


@dataclass(frozen=True, slots=True)
class OccurrenceLost:
  """An occurrence settlement lost the token or phase race."""

  current: dict[str, Any] | None


def _record_timer_occurrence(record: Mapping[str, Any]) -> dict[str, Any] | None:
  """Read ``timer_occurrence``; legacy ``running_claim_id`` maps to claimed with root=None."""
  raw_occ = record.get("timer_occurrence")
  if isinstance(raw_occ, Mapping):
    return dict(raw_occ)
  legacy_claim_id = str(record.get("running_claim_id") or "").strip()
  if legacy_claim_id:
    return {
      "due_at": str(record.get("running_due_at") or record.get("next_run_at") or "").strip(),
      "phase": "claimed",
      "claim_id": legacy_claim_id,
      "claimed_at": str(record.get("running_claimed_at") or "").strip() or None,
      "root": None,
      "run_id": None,
      "reason": None,
    }
  return None


def _strip_legacy_running_fields(record: dict[str, Any]) -> None:
  record.pop("running_claim_id", None)
  record.pop("running_claimed_at", None)
  record.pop("running_due_at", None)
  record.pop("running_dispatch_run_id", None)
_WEB_SAFE_SCHEDULE_FIELDS = frozenset({
  "schedule_id",
  "id",
  "name",
  "kind",
  "enabled",
  "state",
  "source",
  "profile",
  "skill",
  "task",
  "ticker",
  "run_id",
  "last_run_id",
  "last_status",
  "last_error",
  "last_fire_warning",
  "schedule_description",
  "description",
  "cadence_summary",
  "timezone",
  "last_exit_status",
  "last_run_at",
  "next_run_at",
  "created_at",
  "updated_at",
  "owned_by_current_user",
  "editable",
  "can_edit",
  "can_delete",
  "can_enable",
  "can_disable",
  "can_run_now",
  "cadence",
  "dispatch",
  "dispatch_text_lengths",
  "standing_lane",
})


def _utc_now() -> datetime:
  return datetime.now(timezone.utc)


def _iso_from_datetime(value: datetime) -> str:
  return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_utc_datetime(value: Any) -> datetime | None:
  if not isinstance(value, str) or not value.strip():
    return None
  normalized = value.strip()
  if normalized.endswith("Z"):
    normalized = f"{normalized[:-1]}+00:00"
  try:
    parsed = datetime.fromisoformat(normalized)
  except ValueError:
    return None
  if parsed.tzinfo is None:
    parsed = parsed.replace(tzinfo=timezone.utc)
  return parsed.astimezone(timezone.utc)


def schedule_store_path_for(owner_user_id: str) -> Path:
  return user_desk_root(user_data_dir(), owner_user_id) / _AGENT_RUN_SCHEDULE_FILENAME


def schedule_store_for(owner_user_id: str) -> "AgentRunScheduleStore":
  return AgentRunScheduleStore(schedule_store_path_for(owner_user_id))


def agent_run_schedule_users_root() -> Path:
  return user_data_dir() / "users"


@dataclass(frozen=True)
class OperatorScheduleBackend:
  """Application-supplied operator scheduler and jobs API."""

  scheduler: Any
  jobs: Any
  label_prefix: str = ""


def _require_operator_backend(
  backend: OperatorScheduleBackend | None,
) -> OperatorScheduleBackend:
  if backend is None:
    raise HTTPException(status_code=503, detail="Operator schedule backend is not configured")
  return backend


class ScheduleBaseResponse(BaseModel):
  name: str
  enabled: bool
  schedule_description: str
  last_run_at: str | None = None
  next_run_at: str | None = None


class LaunchdScheduleResponse(ScheduleBaseResponse):
  source: Literal["launchd"]
  label: str
  command: list[str]
  working_directory: str
  last_exit_status: int | None = None
  recent_log_lines: list[str] = Field(default_factory=list)


class JobsMcpScheduleResponse(ScheduleBaseResponse):
  source: Literal["jobs-mcp"]
  schedule_id: str
  job_type: str
  frequency: str
  time_of_day: str | None = None
  day_of_week: int | None = None
  day_of_month: int | None = None
  params: dict[str, Any] = Field(default_factory=dict)


class AgentRunScheduleCadence(BaseModel):
  model_config = ConfigDict(extra="forbid")

  type: Literal["daily", "weekly", "monthly"]
  time_of_day: StrictStr
  days_of_week: list[StrictInt] | None = None
  days_of_month: list[StrictInt] | None = None

  @field_validator("time_of_day")
  @classmethod
  def _require_time_of_day(cls, value: str) -> str:
    if _TIME_OF_DAY_RE.fullmatch(value) is None:
      raise ValueError("time_of_day must use 24-hour HH:MM format")
    return value

  @field_validator("days_of_week")
  @classmethod
  def _validate_days_of_week(cls, value: list[int] | None) -> list[int] | None:
    if value is None:
      return value
    if not value:
      raise ValueError("days_of_week must contain at least one day")
    if len(value) > 7 or len(set(value)) != len(value):
      raise ValueError("days_of_week must contain unique ISO weekday values")
    if any(day < 1 or day > 7 for day in value):
      raise ValueError("days_of_week values must be between 1 and 7")
    return value

  @field_validator("days_of_month")
  @classmethod
  def _validate_days_of_month(cls, value: list[int] | None) -> list[int] | None:
    if value is None:
      return value
    if not value:
      raise ValueError("days_of_month must contain at least one day")
    if len(value) > 31 or len(set(value)) != len(value):
      raise ValueError("days_of_month must contain unique month-day values")
    if any(day < 1 or day > 31 for day in value):
      raise ValueError("days_of_month values must be between 1 and 31")
    return value

  @model_validator(mode="after")
  def _require_matching_day_fields(self) -> "AgentRunScheduleCadence":
    if self.type == "daily":
      if self.days_of_week is not None or self.days_of_month is not None:
        raise ValueError("daily cadence must not include days_of_week or days_of_month")
    elif self.type == "weekly":
      if self.days_of_week is None:
        raise ValueError("weekly cadence requires days_of_week")
      if self.days_of_month is not None:
        raise ValueError("weekly cadence must not include days_of_month")
    elif self.type == "monthly":
      if self.days_of_month is None:
        raise ValueError("monthly cadence requires days_of_month")
      if self.days_of_week is not None:
        raise ValueError("monthly cadence must not include days_of_week")
    return self


class AgentRunScheduleDispatch(BaseModel):
  model_config = ConfigDict(extra="forbid")

  kind: Literal["autonomous"]
  profile: StrictStr
  mode: Literal["task", "skill"]
  skill: StrictStr | None = None
  ticker: StrictStr | None = None
  task: StrictStr | None = None
  context: StrictStr | None = None
  dispatch_scope: DispatchScope | None = None
  model_version_ref: LaunchModelVersionRef | None = None
  source_bundle_id: SourceBundleId | None = None
  forecast_assumption_set_ref: ForecastAssumptionSetRef | None = None
  scenario_set_ref: ScenarioSetRef | None = None
  critical_factors_ref: CriticalFactorsArtifactRef | None = None
  industry: IndustryName | None = None
  artifact_ref: ArtifactRef | None = None
  # Rules that narrow each fire's tools: a rules document, parsed here and
  # stored on the schedule as its canonical document (omitted when absent, as
  # every unset dispatch field is); each fire parses it again for the run owner.
  tool_rules: Annotated[ToolRulesDocument, ToolRulesField("schedule dispatch tool_rules")] | None = None
  # Henry 2026-12-03 decision (1c): scheduled daily risk/briefing runs stay strictly
  # focused on portfolio risk and attribution monitoring unless trade_ideas_opt_in is True.
  trade_ideas_opt_in: StrictBool | None = None

  @field_validator("profile", "skill")
  @classmethod
  def _validate_short_token(cls, value: str | None, info: ValidationInfo) -> str | None:
    if value is None:
      return value
    if not value.strip():
      raise ValueError(f"{info.field_name} must be omitted, null, or a non-empty string")
    return value

  @field_validator("ticker")
  @classmethod
  def _validate_ticker(cls, value: str | None) -> str | None:
    if value is None:
      return value
    if _TICKER_RE.fullmatch(value.strip()) is None:
      raise ValueError("ticker must be a non-empty ticker token")
    return value

  @field_validator("task")
  @classmethod
  def _validate_task(cls, value: str | None) -> str | None:
    if value is None:
      return value
    if not value.strip():
      raise ValueError("task must be omitted, null, or a non-empty string")
    return value

  @field_validator("context")
  @classmethod
  def _validate_context(cls, value: str | None) -> str | None:
    if value is None:
      return value
    if not value.strip():
      raise ValueError("context must be omitted, null, or a non-empty string")
    return value

  @model_validator(mode="after")
  def _require_mode_payload(self) -> "AgentRunScheduleDispatch":
    if self.mode == "task":
      if not (self.task or "").strip():
        raise ValueError("task-mode schedule dispatch requires task")
      if (self.skill or "").strip():
        raise ValueError("task-mode schedule dispatch does not accept skill")
      return self
    if not (self.skill or "").strip():
      raise ValueError("skill-mode schedule dispatch requires skill")
    if (self.task or "").strip():
      raise ValueError("skill-mode schedule dispatch does not accept task")
    return self


class CreateAgentRunScheduleRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  kind: Literal["agent_run_schedule"]
  name: StrictStr
  enabled: StrictBool | None = None
  timezone: StrictStr
  cadence: AgentRunScheduleCadence
  dispatch: AgentRunScheduleDispatch
  request_id: StrictStr | None = None

  @field_validator("enabled", mode="before")
  @classmethod
  def _reject_null_enabled(cls, value: Any) -> Any:
    if value is None:
      raise ValueError("enabled must be omitted or a boolean")
    return value

  @field_validator("request_id", mode="before")
  @classmethod
  def _reject_null_request_id(cls, value: Any) -> Any:
    if value is None:
      raise ValueError("request_id must be omitted or a safe non-empty identifier")
    return value

  @field_validator("name", "request_id")
  @classmethod
  def _validate_schedule_token(cls, value: str | None, info: ValidationInfo) -> str | None:
    if value is None:
      return value
    if _SCHEDULE_NAME_RE.fullmatch(value) is None:
      raise ValueError(f"{info.field_name} must be a safe non-empty identifier")
    return value

  @field_validator("timezone")
  @classmethod
  def _validate_timezone(cls, value: str) -> str:
    if not value.strip():
      raise ValueError("timezone must be a non-empty IANA timezone")
    try:
      ZoneInfo(value)
    except (ZoneInfoNotFoundError, OSError) as exc:
      raise ValueError("timezone must be a valid IANA timezone") from exc
    return value


class UpdateAgentRunScheduleRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  kind: Literal["agent_run_schedule"] | None = None
  name: StrictStr | None = None
  enabled: StrictBool | None = None
  timezone: StrictStr | None = None
  cadence: AgentRunScheduleCadence | None = None
  dispatch: AgentRunScheduleDispatch | None = None
  request_id: StrictStr | None = None

  @field_validator(
    "kind",
    "name",
    "enabled",
    "timezone",
    "cadence",
    "dispatch",
    "request_id",
    mode="before",
  )
  @classmethod
  def _reject_null_update_field(cls, value: Any, info: ValidationInfo) -> Any:
    if value is None:
      raise ValueError(f"{info.field_name} must be omitted or a concrete value")
    return value

  @field_validator("name", "request_id")
  @classmethod
  def _validate_schedule_token(cls, value: str | None, info: ValidationInfo) -> str | None:
    if value is None:
      return value
    if _SCHEDULE_NAME_RE.fullmatch(value) is None:
      raise ValueError(f"{info.field_name} must be a safe non-empty identifier")
    return value

  @field_validator("timezone")
  @classmethod
  def _validate_timezone(cls, value: str | None) -> str | None:
    if value is None:
      return value
    return CreateAgentRunScheduleRequest._validate_timezone(value)

  @model_validator(mode="after")
  def _require_update_field(self) -> "UpdateAgentRunScheduleRequest":
    if not any(
      value is not None
      for value in (self.name, self.enabled, self.timezone, self.cadence, self.dispatch)
    ):
      raise ValueError("schedule update must include at least one mutable field")
    return self


class BrowserSafeScheduleResponse(BaseModel):
  model_config = ConfigDict(extra="allow")

  schedule_id: str | None = None
  id: str | None = None
  name: str | None = None
  kind: str | None = None
  source: str | None = None
  enabled: bool | None = None
  schedule_description: str | None = None
  last_run_at: str | None = None
  next_run_at: str | None = None
  owned_by_current_user: bool | None = None
  editable: bool | None = None
  can_edit: bool | None = None
  can_delete: bool | None = None
  can_enable: bool | None = None
  can_disable: bool | None = None
  can_run_now: bool | None = None

  @model_validator(mode="after")
  def _require_schedule_identity(self) -> "BrowserSafeScheduleResponse":
    for value in (self.schedule_id, self.id, self.name):
      if isinstance(value, str) and value.strip():
        return self
    raise ValueError("schedule_id, id, or name must be a non-empty string")


OperatorScheduleResponse = Union[LaunchdScheduleResponse, JobsMcpScheduleResponse]
ScheduleResponse = Union[OperatorScheduleResponse, BrowserSafeScheduleResponse]


class SchedulesListResponse(BaseModel):
  schedules: list[ScheduleResponse]


class ScheduleEnvelopeResponse(BaseModel):
  schedule: ScheduleResponse


class ScheduleLogsResponse(BaseModel):
  name: str
  log_lines: list[str]


class ScheduleDeleteResponse(BaseModel):
  deleted: bool
  name: str
  source: ScheduleSource | AgentScheduleSource


class CreateJobsMcpScheduleRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  source: Literal["jobs-mcp"]
  name: str = Field(..., min_length=1)
  job_type: str = Field(..., min_length=1)
  frequency: str = Field(..., min_length=1)
  time_of_day: str | None = None
  day_of_week: StrictInt | None = None
  day_of_month: StrictInt | None = None
  params: dict[str, Any] = Field(default_factory=dict)



CreateScheduleRequest = Annotated[
  Union[CreateJobsMcpScheduleRequest, CreateAgentRunScheduleRequest],
  Body(),
]


class ScheduleEnabledRequest(BaseModel):
  model_config = ConfigDict(extra="forbid")

  enabled: StrictBool


def _hhmm(value: str) -> tuple[int, int]:
  if _TIME_OF_DAY_RE.fullmatch(value) is None:
    raise ValueError("time_of_day must use 24-hour HH:MM format")
  hour, minute = value.split(":", 1)
  return int(hour), int(minute)


def _local_candidate(day: date, time_of_day: str, zone: ZoneInfo) -> datetime:
  hour, minute = _hhmm(time_of_day)
  return datetime.combine(day, time(hour=hour, minute=minute), tzinfo=zone)


def _next_month(first_of_month: date) -> date:
  year = first_of_month.year + (1 if first_of_month.month == 12 else 0)
  month = 1 if first_of_month.month == 12 else first_of_month.month + 1
  return date(year, month, 1)


def compute_agent_schedule_next_run_at(
  cadence: AgentRunScheduleCadence | dict[str, Any],
  timezone_name: str,
  *,
  after: datetime | None = None,
) -> str:
  parsed_cadence = (
    cadence if isinstance(cadence, AgentRunScheduleCadence) else AgentRunScheduleCadence.model_validate(cadence)
  )
  zone = ZoneInfo(timezone_name)
  reference_utc = (after or _utc_now()).astimezone(timezone.utc)
  reference_local = reference_utc.astimezone(zone)

  if parsed_cadence.type == "daily":
    for offset in range(0, 3):
      candidate = _local_candidate(reference_local.date() + timedelta(days=offset), parsed_cadence.time_of_day, zone)
      if candidate > reference_local:
        return _iso_from_datetime(candidate)

  if parsed_cadence.type == "weekly":
    days = set(parsed_cadence.days_of_week or ())
    for offset in range(0, 15):
      candidate_day = reference_local.date() + timedelta(days=offset)
      if candidate_day.isoweekday() not in days:
        continue
      candidate = _local_candidate(candidate_day, parsed_cadence.time_of_day, zone)
      if candidate > reference_local:
        return _iso_from_datetime(candidate)

  if parsed_cadence.type == "monthly":
    days = sorted(parsed_cadence.days_of_month or ())
    month_cursor = date(reference_local.year, reference_local.month, 1)
    for _ in range(0, 24):
      for day_number in days:
        try:
          candidate_day = date(month_cursor.year, month_cursor.month, day_number)
        except ValueError:
          continue
        candidate = _local_candidate(candidate_day, parsed_cadence.time_of_day, zone)
        if candidate > reference_local:
          return _iso_from_datetime(candidate)
      month_cursor = _next_month(month_cursor)

  raise ValueError("Unable to compute next schedule run")


def _schedule_owner_user_id(session: GatewaySession) -> str:
  return session_owner_user_id(session)


def _capability_fields(*, owned: bool, enabled: bool) -> dict[str, bool]:
  return {
    "owned_by_current_user": bool(owned),
    "editable": bool(owned),
    "can_edit": bool(owned),
    "can_delete": bool(owned),
    "can_enable": bool(owned and not enabled),
    "can_disable": bool(owned and enabled),
    "can_run_now": bool(owned),
  }


def _canonical_json(value: Any) -> str:
  return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _request_body_hash(value: dict[str, Any]) -> str:
  return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _dispatch_text_lengths(dispatch: dict[str, Any]) -> dict[str, int]:
  return {
    field: len(value)
    for field in ("profile", "skill", "task", "context")
    if isinstance(value := dispatch.get(field), str)
  }



class StandingLaneConflictError(ValueError):
  """Raised when a standing-lane commission or retirement conflicts with stored state."""


class StandingLaneNotFoundError(LookupError):
  """Raised when a standing-lane identifier does not exist for the owner."""


class StandingLaneQuietRule(BaseModel):
  model_config = ConfigDict(extra="forbid")

  kind: Literal["no_material_change", "within_thresholds", "explicit_quiet_signal"] = "no_material_change"
  summary: StrictStr | None = None

  @field_validator("summary")
  @classmethod
  def _validate_summary(cls, value: str | None) -> str | None:
    if value is not None and not value.strip():
      raise ValueError("quiet_rule.summary must be omitted, null, or non-empty text")
    return value


class StandingLaneEscalationRule(BaseModel):
  model_config = ConfigDict(extra="forbid")

  triggers: list[StrictStr] = Field(min_length=1)
  admit_exception_job: StrictBool = True
  summary: StrictStr | None = None

  @field_validator("triggers")
  @classmethod
  def _validate_triggers(cls, value: list[str]) -> list[str]:
    if not value or any(not item.strip() for item in value):
      raise ValueError("escalation_rule.triggers must contain non-empty strings")
    if len(set(value)) != len(value):
      raise ValueError("escalation_rule.triggers must be distinct")
    return value

  @field_validator("summary")
  @classmethod
  def _validate_summary(cls, value: str | None) -> str | None:
    if value is not None and not value.strip():
      raise ValueError("escalation_rule.summary must be omitted, null, or non-empty text")
    return value


class StandingLaneAuthorityBounds(BaseModel):
  model_config = ConfigDict(extra="forbid")

  authority_classes: list[StrictStr] = Field(default_factory=list)
  max_open_exception_jobs: StrictInt | None = Field(default=None, ge=1)
  allow_external_writes: StrictBool = False
  tool_rules: Annotated[ToolRulesDocument, ToolRulesField("standing lane authority_bounds.tool_rules")] | None = None

  @field_validator("authority_classes")
  @classmethod
  def _validate_classes(cls, value: list[str]) -> list[str]:
    if any(not item.strip() for item in value):
      raise ValueError("authority_classes entries must be non-empty strings")
    if len(set(value)) != len(value):
      raise ValueError("authority_classes entries must be distinct")
    return value


class StandingLaneBriefTemplate(BaseModel):
  model_config = ConfigDict(extra="forbid")

  goal: StrictStr
  deliverables: list[StrictStr] = Field(default_factory=list)
  quality_bar: list[StrictStr] = Field(default_factory=list)
  evidence_scope: list[StrictStr] = Field(default_factory=list)
  constraints: list[StrictStr] = Field(default_factory=list)

  @field_validator("goal")
  @classmethod
  def _validate_goal(cls, value: str) -> str:
    if not value.strip():
      raise ValueError("brief_template.goal must be non-empty text")
    return value

  @field_validator("deliverables", "quality_bar", "evidence_scope", "constraints")
  @classmethod
  def _validate_items(cls, value: list[str], info: ValidationInfo) -> list[str]:
    if any(not item.strip() for item in value):
      raise ValueError(f"brief_template.{info.field_name} entries must be non-empty text")
    return value


class StandingLaneSpec(BaseModel):
  model_config = ConfigDict(extra="forbid")

  owner: StrictStr
  brief_template: StandingLaneBriefTemplate
  deadline_seconds: StrictInt = Field(default=3600, ge=1, le=7 * 24 * 3600)
  authority_bounds: StandingLaneAuthorityBounds = Field(default_factory=StandingLaneAuthorityBounds)
  quiet_rule: StandingLaneQuietRule = Field(default_factory=StandingLaneQuietRule)
  escalation_rule: StandingLaneEscalationRule
  expires_at: StrictStr | None = None
  abandon_after: StrictStr | None = None
  open_job_retirement_policy: Literal["keep_running", "pause_open", "cancel_open"] = "keep_running"

  @field_validator("owner")
  @classmethod
  def _validate_owner(cls, value: str) -> str:
    if not value.strip():
      raise ValueError("standing_lane.owner must be non-empty text")
    return value

  @field_validator("expires_at", "abandon_after")
  @classmethod
  def _validate_optional_instant(cls, value: str | None, info: ValidationInfo) -> str | None:
    if value is None:
      return None
    parsed = _parse_utc_datetime(value)
    if parsed is None:
      raise ValueError(f"standing_lane.{info.field_name} must be a valid ISO-8601 instant")
    return _iso_from_datetime(parsed)


def _iter_cadence_occurrences_between(
  cadence: AgentRunScheduleCadence | dict[str, Any],
  timezone_name: str,
  *,
  start_after: datetime,
  end_inclusive: datetime,
  max_ticks: int = 1024,
) -> list[datetime]:
  """Enumerate scheduled occurrence instants in `(start_after, end_inclusive]`."""
  after_utc = start_after.astimezone(timezone.utc)
  end_utc = end_inclusive.astimezone(timezone.utc)
  if after_utc >= end_utc:
    return []
  parsed = (
    cadence
    if isinstance(cadence, AgentRunScheduleCadence)
    else AgentRunScheduleCadence.model_validate(cadence)
  )
  out: list[datetime] = []
  cursor = after_utc
  for _ in range(max_ticks):
    nxt = _parse_utc_datetime(
      compute_agent_schedule_next_run_at(parsed, timezone_name, after=cursor)
    )
    if nxt is None or nxt > end_utc:
      break
    out.append(nxt)
    cursor = nxt
  return out


def _standing_lane_clock_cutoff(standing_lane: Mapping[str, Any]) -> datetime | None:
  spec = standing_lane.get("spec")
  cutoffs: list[datetime] = []
  if isinstance(spec, Mapping):
    for key in ("expires_at", "abandon_after"):
      dt = _parse_utc_datetime(spec.get(key))
      if dt is not None:
        cutoffs.append(dt)
  retired_dt = _parse_utc_datetime(standing_lane.get("retired_at"))
  if retired_dt is not None:
    cutoffs.append(retired_dt)
  return min(cutoffs) if cutoffs else None


def _instant_in_pause_intervals(
  instant: datetime,
  pause_intervals: list[dict[str, Any]],
  *,
  as_of: datetime,
) -> bool:
  for interval in pause_intervals:
    if not isinstance(interval, Mapping):
      continue
    paused_at = _parse_utc_datetime(interval.get("paused_at"))
    if paused_at is None or paused_at > as_of:
      continue
    resumed_raw = interval.get("resumed_at")
    resumed_at = _parse_utc_datetime(resumed_raw) if resumed_raw is not None else None
    if resumed_at is not None and resumed_at > as_of:
      resumed_at = None
    if instant >= paused_at and (resumed_at is None or instant <= resumed_at):
      return True
  return False


def compute_standing_lane_occurrences(
  record: Mapping[str, Any],
  *,
  as_of: datetime,
) -> list[dict[str, Any]]:
  """Pure read-only computation of standing-lane occurrences at `as_of`."""
  standing = record.get("standing_lane")
  if not isinstance(standing, Mapping):
    return []
  lane_id = str(record.get("schedule_id") or "")
  if not lane_id:
    return []
  as_of_utc = as_of.astimezone(timezone.utc)
  commissioned_at = _parse_utc_datetime(standing.get("commissioned_at")) or _parse_utc_datetime(record.get("created_at"))
  if commissioned_at is None or commissioned_at > as_of_utc:
    return []

  cutoff = _standing_lane_clock_cutoff(standing)
  horizon = min(as_of_utc, cutoff) if cutoff is not None else as_of_utc

  revisions_raw = standing.get("cadence_revisions")
  revisions: list[dict[str, Any]] = [
    dict(item) for item in (revisions_raw or []) if isinstance(item, Mapping)
  ]
  if not revisions:
    spec = standing.get("spec")
    deadline_default = (
      int(spec.get("deadline_seconds", 3600))
      if isinstance(spec, Mapping) and type(spec.get("deadline_seconds")) is int
      else 3600
    )
    revisions = [{
      "revision": 1,
      "effective_at": _iso_from_datetime(commissioned_at),
      "timezone": str(record.get("timezone") or "UTC"),
      "cadence": record.get("cadence"),
      "deadline_seconds": deadline_default,
    }]

  pause_intervals = [
    dict(item) for item in (standing.get("pause_intervals") or []) if isinstance(item, Mapping)
  ]
  durable_by_due: dict[str, dict[str, Any]] = {}
  for item in standing.get("occurrences") or ():
    if not isinstance(item, Mapping):
      continue
    due_dt = _parse_utc_datetime(item.get("due_at"))
    recorded_dt = _parse_utc_datetime(item.get("recorded_at"))
    if due_dt is None or due_dt > as_of_utc:
      continue
    if recorded_dt is not None and recorded_dt > as_of_utc:
      continue
    durable_by_due[_iso_from_datetime(due_dt)] = dict(item)

  scheduled_deadlines: dict[str, tuple[datetime, int]] = {}
  for idx, rev in enumerate(revisions):
    eff_start = _parse_utc_datetime(rev.get("effective_at")) or commissioned_at
    if eff_start > horizon:
      continue
    next_eff = (
      _parse_utc_datetime(revisions[idx + 1].get("effective_at"))
      if idx + 1 < len(revisions)
      else None
    )
    seg_end = min(horizon, next_eff) if next_eff is not None else horizon
    if eff_start >= seg_end:
      continue
    cadence_val = rev.get("cadence")
    tz_val = str(rev.get("timezone") or record.get("timezone") or "UTC")
    deadline_sec = int(rev.get("deadline_seconds") or 3600)
    if not isinstance(cadence_val, Mapping):
      continue
    for tick_dt in _iter_cadence_occurrences_between(
      dict(cadence_val),
      tz_val,
      start_after=eff_start,
      end_inclusive=seg_end,
    ):
      if next_eff is not None and tick_dt > next_eff:
        continue
      if _instant_in_pause_intervals(tick_dt, pause_intervals, as_of=as_of_utc):
        continue
      iso = _iso_from_datetime(tick_dt)
      scheduled_deadlines[iso] = (tick_dt, deadline_sec)

  # Include any durable occurrences recorded <= as_of even if cadence was later revised.
  for due_iso, item in durable_by_due.items():
    if due_iso not in scheduled_deadlines:
      due_dt = _parse_utc_datetime(due_iso)
      if due_dt is not None:
        scheduled_deadlines[due_iso] = (due_dt, 3600)

  timer_occ = _record_timer_occurrence(record)
  running_claim_id = (
    str(timer_occ.get("claim_id") or "") or None
    if timer_occ is not None and timer_occ.get("phase") == "claimed"
    else None
  )
  running_claimed_at = (
    _parse_utc_datetime(timer_occ.get("claimed_at"))
    if timer_occ is not None and timer_occ.get("phase") == "claimed"
    else None
  )
  claimed_due_iso_norm: str | None = None
  if timer_occ is not None and timer_occ.get("phase") == "claimed":
    occ_due_dt = _parse_utc_datetime(timer_occ.get("due_at"))
    if occ_due_dt is not None:
      claimed_due_iso_norm = _iso_from_datetime(occ_due_dt)
  next_run_iso_norm: str | None = None
  next_run_dt = _parse_utc_datetime(record.get("next_run_at"))
  if next_run_dt is not None:
    next_run_iso_norm = _iso_from_datetime(next_run_dt)

  occurrences: list[dict[str, Any]] = []
  for due_iso in sorted(scheduled_deadlines):
    due_dt, deadline_sec = scheduled_deadlines[due_iso]
    durable = durable_by_due.get(due_iso)
    if durable is not None:
      status_val = str(durable.get("status") or "")
      entry: dict[str, Any] = {
        "lane_id": lane_id,
        "due_at": due_iso,
        "status": status_val,
      }
      if isinstance(durable.get("claim_id"), str) and durable["claim_id"]:
        entry["claim_id"] = durable["claim_id"]
      if isinstance(durable.get("exception_job_id"), str) and durable["exception_job_id"]:
        entry["exception_job_id"] = durable["exception_job_id"]
      occurrences.append(entry)
      continue
    if (
      running_claim_id is not None
      and (claimed_due_iso_norm == due_iso or next_run_iso_norm == due_iso)
      and running_claimed_at is not None
      and running_claimed_at <= as_of_utc
      and as_of_utc - running_claimed_at < timedelta(seconds=_AGENT_SCHEDULE_CLAIM_STALE_AFTER_SECONDS)
    ):
      occurrences.append({
        "lane_id": lane_id,
        "due_at": due_iso,
        "status": "claimed",
        "claim_id": running_claim_id,
      })
    elif as_of_utc > due_dt + timedelta(seconds=deadline_sec):
      occurrences.append({
        "lane_id": lane_id,
        "due_at": due_iso,
        "status": "missed",
      })
    else:
      occurrences.append({
        "lane_id": lane_id,
        "due_at": due_iso,
        "status": "due",
      })
  return occurrences


class ScheduleStoreUnreadableError(RuntimeError):
  def __init__(self, path: Path, cause: BaseException) -> None:
    self.path = path
    self.cause = cause
    super().__init__(
      f"Schedule store at {path} is unreadable and was left untouched: {cause}"
    )


class AgentRunScheduleStore:
  def __init__(
    self,
    path: Path,
    *,
    clock: Callable[[], float] | None = None,
  ) -> None:
    self.path = path
    self._clock = clock or monotonic_time.monotonic
    self._store_unreadable = False
    self._last_unreadable_summary_at: float | None = None

  def _empty_payload(self) -> dict[str, Any]:
    return {"version": 1, "write_seq": 0, "schedules": [], "idempotency": {}}

  def _mark_unreadable(self, cause: BaseException) -> None:
    now = self._clock()
    if not self._store_unreadable:
      logger.error("Schedule store became unreadable at %s: %s", self.path, cause)
      self._store_unreadable = True
      self._last_unreadable_summary_at = now
      return
    last_summary_at = self._last_unreadable_summary_at
    if last_summary_at is None or now - last_summary_at >= 60.0:
      logger.warning("Schedule store remains unreadable at %s: %s", self.path, cause)
      self._last_unreadable_summary_at = now

  def _mark_readable(self) -> None:
    if self._store_unreadable:
      logger.info("Schedule store recovered at %s", self.path)
      self._store_unreadable = False
      self._last_unreadable_summary_at = None

  def _load(self) -> dict[str, Any]:
    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
      seen: set[str] = set()
      for key, _value in pairs:
        if key in seen:
          raise ValueError(f"duplicate JSON object member: {key!r}")
        seen.add(key)
      return dict(pairs)

    try:
      payload = json.loads(
        self.path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
      )
      # A payload this loader cannot read is corruption: the store is left
      # untouched and this user's schedules are skipped rather than overwritten,
      # because saving over it would destroy the user's schedules.
      if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
      version = payload.get("version")
      if type(version) is not int or version != 1:
        logger.warning(
          "Schedule store %s has version %r; reading it as version 1",
          self.path,
          version,
        )
      if "schedules" not in payload:
        raise ValueError("schedules is required")
      schedules = payload["schedules"]
      if not isinstance(schedules, list):
        raise ValueError("schedules must be a list")
      if "idempotency" not in payload:
        raise ValueError("idempotency is required")
      if not isinstance(payload["idempotency"], dict):
        raise ValueError("idempotency must be an object")
      if any(not isinstance(item, dict) for item in schedules):
        raise ValueError("every schedules element must be an object")
      if "write_seq" in payload and payload["write_seq"] is not None:
        raw_seq = payload["write_seq"]
        if type(raw_seq) is not int or raw_seq < 0:
          raise ValueError("write_seq must be a non-negative integer")
      else:
        payload["write_seq"] = len(schedules)
    except FileNotFoundError:
      self._mark_readable()
      return self._empty_payload()
    except (OSError, ValueError) as exc:
      self._mark_unreadable(exc)
      raise ScheduleStoreUnreadableError(self.path, exc) from exc
    for item in schedules:
      if item.get("kind") == _AGENT_RUN_SCHEDULE_KIND:
        item["owner_user_id"] = parse_storage_identity(item.get("owner_user_id")).storage_id
    self._mark_readable()
    return payload

  @property
  def lock_path(self) -> Path:
    return self.path.with_name(f"{self.path.name}.lock")

  @contextmanager
  def _file_lock(self) -> Iterator[None]:
    """Exclusive flock over the schedule file's sidecar lock for load-check-save."""
    self.path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
      flags |= os.O_NOFOLLOW
    fd = os.open(self.lock_path, flags, 0o600)
    try:
      fcntl.flock(fd, fcntl.LOCK_EX)
      try:
        yield
      finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
      os.close(fd)

  def _save(self, payload: dict[str, Any]) -> None:
    prev_seq = payload.get("write_seq")
    if type(prev_seq) is int and prev_seq >= 0:
      payload["write_seq"] = prev_seq + 1
    else:
      existing = payload.get("schedules")
      base_seq = len(existing) if isinstance(existing, list) else 0
      payload["write_seq"] = base_seq + 1
    self.path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = self.path.with_name(f"{self.path.name}.{secrets.token_hex(8)}.tmp")
    tmp_path.write_text(_canonical_json(payload) + "\n", encoding="utf-8")
    os.replace(tmp_path, self.path)

  def write_seq(self) -> int:
    """Monotonic write count for this owner's schedule store (0 if absent; pure read-only)."""
    stored = self._load()
    seq = stored.get("write_seq")
    return seq if type(seq) is int and seq >= 0 else 0

  def _all_records(self) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in self._load().get("schedules") or []:
      if (
        isinstance(item, dict)
        and item.get("kind") == _AGENT_RUN_SCHEDULE_KIND
        and item.get("_tombstone") is not True
      ):
        records.append(dict(item))
    return records

  def claimed_records(self) -> list[dict[str, Any]]:
    """Every schedule record and tombstone whose timer occurrence is currently ``claimed``."""
    claimed: list[dict[str, Any]] = []
    for item in self._load().get("schedules") or []:
      if not isinstance(item, dict) or item.get("kind") != _AGENT_RUN_SCHEDULE_KIND:
        continue
      occ = _record_timer_occurrence(item)
      if occ is not None and occ.get("phase") == "claimed":
        claimed.append(dict(item))
    return claimed

  def list_for_owner(self, owner_user_id: str) -> list[dict[str, Any]]:
    return [record for record in self._all_records() if record["owner_user_id"] == owner_user_id]

  def get_for_owner(self, owner_user_id: str, identifier: str) -> dict[str, Any] | None:
    normalized = str(identifier or "").strip()
    if not normalized:
      return None
    for record in self.list_for_owner(owner_user_id):
      if normalized in {str(record.get("schedule_id") or ""), str(record.get("name") or "")}:
        return record
    return None

  def create(self, payload: CreateAgentRunScheduleRequest, session: GatewaySession) -> dict[str, Any]:
    owner_user_id = _schedule_owner_user_id(session)
    dispatch_role = require_exact_role(getattr(session, "role", None))
    request_body = payload.model_dump(mode="json", exclude_unset=True)
    request_hash = _request_body_hash(request_body)
    idempotency_key = (
      f"{owner_user_id}:{payload.request_id}"
      if isinstance(payload.request_id, str) and payload.request_id.strip()
      else None
    )
    with self._file_lock():
      stored = self._load()
      idempotency = dict(stored.get("idempotency") or {})
      if idempotency_key is not None and idempotency_key in idempotency:
        entry = idempotency.get(idempotency_key)
        if isinstance(entry, dict) and entry.get("body_hash") == request_hash:
          existing_id = str(entry.get("schedule_id") or "")
          for item in stored.get("schedules") or []:
            if (
              isinstance(item, dict)
              and item.get("_tombstone") is not True
              and item.get("owner_user_id") == owner_user_id
              and str(item.get("schedule_id") or "") == existing_id
            ):
              return dict(item)
        raise HTTPException(
          status_code=status.HTTP_409_CONFLICT,
          detail={
            "error": "schedule_request_id_conflict",
            "message": "request_id already exists for a different schedule body.",
          },
        )

      schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
      if any(
        item.get("_tombstone") is not True
        and item.get("owner_user_id") == owner_user_id
        and str(item.get("name") or "") == payload.name
        for item in schedules
      ):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Schedule name already exists")

      now = _utc_now()
      enabled = payload.enabled if payload.enabled is not None else True
      cadence_payload = payload.cadence.model_dump(mode="json", exclude_none=True)
      dispatch_payload = payload.dispatch.model_dump(mode="json", exclude_none=True)
      record = {
        "schedule_id": f"sched_{secrets.token_hex(8)}",
        "id": None,
        "name": payload.name,
        "kind": _AGENT_RUN_SCHEDULE_KIND,
        "source": _AGENT_RUN_SCHEDULE_BACKEND,
        "enabled": enabled,
        "timezone": payload.timezone,
        "cadence": cadence_payload,
        "dispatch": dispatch_payload,
        "dispatch_text_lengths": _dispatch_text_lengths(dispatch_payload),
        "owner_user_id": owner_user_id,
        "dispatch_role": dispatch_role,
        "dispatch_revision": 1,
        "dispatch_authored_by": owner_user_id,
        "raw_user_id": getattr(session, "raw_user_id", None) or session.user_id,
        "user_email": session.user_email,
        "user_slug": getattr(session, "user_slug", None),
        "risk_user_id": int(getattr(session, "risk_user_id", 0) or 0),
        "user_aliases": list(getattr(session, "user_aliases", ()) or (owner_user_id,)),
        "identity_status": getattr(session, "identity_status", None),
        "channel": _normalize_channel(getattr(session, "channel", None)) or "web",
        "created_by": owner_user_id,
        "updated_by": owner_user_id,
        "created_at": _iso_from_datetime(now),
        "updated_at": _iso_from_datetime(now),
        "next_run_at": compute_agent_schedule_next_run_at(payload.cadence, payload.timezone, after=now),
        "last_run_id": None,
        "last_run_at": None,
        "last_status": None,
      }
      record.update(_capability_fields(owned=True, enabled=enabled))
      schedules.append(record)
      if idempotency_key is not None:
        idempotency[idempotency_key] = {
          "schedule_id": record["schedule_id"],
          "body_hash": request_hash,
        }
      stored["schedules"] = schedules
      stored["idempotency"] = idempotency
      self._save(stored)
      return record

  def update(
    self,
    owner_user_id: str,
    identifier: str,
    payload: UpdateAgentRunScheduleRequest,
    *,
    updated_by: str,
    live_role: str,
  ) -> dict[str, Any]:
    exact_live_role = require_exact_role(live_role)
    with self._file_lock():
      stored = self._load()
      schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
      target_index: int | None = None
      for index, item in enumerate(schedules):
        if item.get("_tombstone") is True or item.get("owner_user_id") != owner_user_id:
          continue
        if identifier in {str(item.get("schedule_id") or ""), str(item.get("name") or "")}:
          target_index = index
          break
      if target_index is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Schedule not found")

      record = dict(schedules[target_index])
      if payload.name is not None and payload.name != record.get("name"):
        if any(
          index != target_index
          and item.get("_tombstone") is not True
          and item.get("owner_user_id") == owner_user_id
          and str(item.get("name") or "") == payload.name
          for index, item in enumerate(schedules)
        ):
          raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Schedule name already exists")
        record["name"] = payload.name
      if payload.timezone is not None:
        record["timezone"] = payload.timezone
      if payload.cadence is not None:
        record["cadence"] = payload.cadence.model_dump(mode="json", exclude_none=True)
      if payload.dispatch is not None:
        record["dispatch"] = payload.dispatch.model_dump(mode="json", exclude_none=True)
        record["dispatch_text_lengths"] = _dispatch_text_lengths(record["dispatch"])
        revision = record.get("dispatch_revision")
        record["dispatch_revision"] = (
          revision + 1
          if type(revision) is int and revision >= 1
          else 1
        )
        record["dispatch_role"] = exact_live_role
        record["dispatch_authored_by"] = owner_user_id
      # The fire runs under the stored dispatch_role, so enabling records the
      # enabling session's live role exactly as a dispatch PATCH does: arming a
      # schedule never carries authority the enabling session does not hold.
      if payload.enabled is True and record.get("enabled") is False:
        record["dispatch_role"] = exact_live_role
        record["dispatch_authored_by"] = owner_user_id
      if payload.enabled is not None:
        record["enabled"] = payload.enabled
      record["updated_by"] = updated_by
      record["updated_at"] = _iso_from_datetime(_utc_now())
      record["next_run_at"] = compute_agent_schedule_next_run_at(record["cadence"], str(record["timezone"]))
      record.update(_capability_fields(owned=True, enabled=bool(record.get("enabled"))))
      schedules[target_index] = record
      stored["schedules"] = schedules
      self._save(stored)
      return record

  def set_enabled(
    self,
    owner_user_id: str,
    identifier: str,
    *,
    enabled: bool,
    updated_by: str,
    live_role: str,
  ) -> dict[str, Any]:
    return self.update(
      owner_user_id,
      identifier,
      UpdateAgentRunScheduleRequest(kind=_AGENT_RUN_SCHEDULE_KIND, enabled=enabled),
      updated_by=updated_by,
      live_role=live_role,
    )

  def delete(self, owner_user_id: str, identifier: str) -> dict[str, Any]:
    with self._file_lock():
      stored = self._load()
      schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
      remaining: list[dict[str, Any]] = []
      deleted: dict[str, Any] | None = None
      for item in schedules:
        if (
          deleted is None
          and item.get("_tombstone") is not True
          and item.get("owner_user_id") == owner_user_id
          and identifier in {str(item.get("schedule_id") or ""), str(item.get("name") or "")}
        ):
          deleted = dict(item)
          occ = _record_timer_occurrence(item)
          if occ is not None and occ.get("phase") == "claimed":
            # Keep a hidden tombstone until the claimed occurrence settles final.
            remaining.append({
              "schedule_id": str(item.get("schedule_id") or ""),
              "owner_user_id": owner_user_id,
              "kind": _AGENT_RUN_SCHEDULE_KIND,
              "_tombstone": True,
              "timer_occurrence": occ,
              "deleted_at": _iso_from_datetime(_utc_now()),
            })
          continue
        remaining.append(item)
      if deleted is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Schedule not found")
      stored["schedules"] = remaining
      self._save(stored)
      return deleted

  def commission_standing_lane(
    self,
    *,
    owner_user_id: str,
    live_role: object,
    action: Literal["arm", "update", "pause", "resume"] = "arm",
    identifier: str | None = None,
    name: str | None = None,
    timezone_name: str | None = None,
    cadence: AgentRunScheduleCadence | None = None,
    dispatch: AgentRunScheduleDispatch | None = None,
    standing_lane: StandingLaneSpec | None = None,
    request_id: str | None = None,
    reason: str | None = None,
    session_fields: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
  ) -> tuple[dict[str, Any], Literal["created", "updated", "paused", "resumed", "replayed", "dry_run"]]:
    with self._file_lock():
      return self._commission_standing_lane_locked(
        owner_user_id=owner_user_id,
        live_role=live_role,
        action=action,
        identifier=identifier,
        name=name,
        timezone_name=timezone_name,
        cadence=cadence,
        dispatch=dispatch,
        standing_lane=standing_lane,
        request_id=request_id,
        reason=reason,
        session_fields=session_fields,
        now=now,
        dry_run=dry_run,
      )

  def _commission_standing_lane_locked(
    self,
    *,
    owner_user_id: str,
    live_role: object,
    action: Literal["arm", "update", "pause", "resume"] = "arm",
    identifier: str | None = None,
    name: str | None = None,
    timezone_name: str | None = None,
    cadence: AgentRunScheduleCadence | None = None,
    dispatch: AgentRunScheduleDispatch | None = None,
    standing_lane: StandingLaneSpec | None = None,
    request_id: str | None = None,
    reason: str | None = None,
    session_fields: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
  ) -> tuple[dict[str, Any], Literal["created", "updated", "paused", "resumed", "replayed", "dry_run"]]:
    exact_live_role = require_exact_role(live_role)
    timestamp = (now or _utc_now()).astimezone(timezone.utc)
    now_iso = _iso_from_datetime(timestamp)
    stored = self._load()
    idempotency = dict(stored.get("idempotency") or {})
    request_payload = {
      "action": action,
      "identifier": identifier,
      "name": name,
      "timezone": timezone_name,
      "cadence": cadence.model_dump(mode="json", exclude_none=True) if cadence is not None else None,
      "dispatch": dispatch.model_dump(mode="json", exclude_none=True) if dispatch is not None else None,
      "standing_lane": standing_lane.model_dump(mode="json", exclude_none=True) if standing_lane is not None else None,
      "reason": reason,
    }
    request_hash = _request_body_hash(request_payload)
    idem_key = (
      f"{owner_user_id}:lane_commission:{request_id.strip()}"
      if isinstance(request_id, str) and request_id.strip()
      else None
    )
    if idem_key is not None and idem_key in idempotency:
      entry = idempotency[idem_key]
      if isinstance(entry, Mapping) and entry.get("body_hash") == request_hash:
        existing = self.get_for_owner(owner_user_id, str(entry.get("schedule_id") or ""))
        if existing is not None:
          return existing, "dry_run" if dry_run else "replayed"
      raise StandingLaneConflictError(
        "request_id already exists for a different standing-lane commission payload."
      )

    schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]

    if action == "arm":
      if (
        name is None
        or timezone_name is None
        or cadence is None
        or dispatch is None
        or standing_lane is None
      ):
        raise ValueError("commission action 'arm' requires name, timezone, cadence, dispatch, and standing_lane")
      if _SCHEDULE_NAME_RE.fullmatch(name) is None:
        raise ValueError("name must be a safe non-empty identifier")
      CreateAgentRunScheduleRequest._validate_timezone(timezone_name)
      for idx, item in enumerate(schedules):
        if item.get("owner_user_id") == owner_user_id and str(item.get("name") or "") == name:
          raise StandingLaneConflictError(f"Standing lane {name!r} already exists.")
      cadence_payload = cadence.model_dump(mode="json", exclude_none=True)
      dispatch_payload = dispatch.model_dump(mode="json", exclude_none=True)
      spec_payload = standing_lane.model_dump(mode="json", exclude_none=True)
      sess = dict(session_fields or {})
      if identifier is None:
        schedule_id = f"sched_{secrets.token_hex(8)}"
      elif isinstance(identifier, str) and re.fullmatch(r"sched_[0-9a-f]{16}", identifier):
        schedule_id = identifier
      else:
        raise ValueError(
          f"Invalid standing-lane identifier {identifier!r}; expected 'sched_<16 lowercase hex>'"
        )
      if any(str(item.get("schedule_id") or "") == schedule_id for item in schedules):
        raise StandingLaneConflictError(f"Standing lane id {schedule_id!r} already exists.")
      next_run_iso = compute_agent_schedule_next_run_at(cadence, timezone_name, after=timestamp)
      cutoff = _standing_lane_clock_cutoff({"spec": spec_payload, "retired_at": None})
      enabled = True
      if cutoff is not None and _parse_utc_datetime(next_run_iso) is not None:
        nxt_dt = _parse_utc_datetime(next_run_iso)
        if nxt_dt is not None and nxt_dt > cutoff:
          enabled = False
          next_run_iso = None
      record: dict[str, Any] = {
        "schedule_id": schedule_id,
        "id": None,
        "name": name,
        "kind": _AGENT_RUN_SCHEDULE_KIND,
        "source": _AGENT_RUN_SCHEDULE_BACKEND,
        "enabled": enabled,
        "timezone": timezone_name,
        "cadence": cadence_payload,
        "dispatch": dispatch_payload,
        "dispatch_text_lengths": _dispatch_text_lengths(dispatch_payload),
        "owner_user_id": owner_user_id,
        "dispatch_role": exact_live_role,
        "dispatch_revision": 1,
        "dispatch_authored_by": owner_user_id,
        "raw_user_id": str(sess.get("raw_user_id") or owner_user_id),
        "user_email": sess.get("user_email"),
        "user_slug": sess.get("user_slug"),
        "risk_user_id": int(sess.get("risk_user_id") or 0),
        "user_aliases": list(sess.get("user_aliases") or [owner_user_id]),
        "identity_status": sess.get("identity_status"),
        "channel": _normalize_channel(sess.get("channel")) or "cli",
        "created_by": owner_user_id,
        "updated_by": owner_user_id,
        "created_at": now_iso,
        "updated_at": now_iso,
        "next_run_at": next_run_iso,
        "last_run_id": None,
        "last_run_at": None,
        "last_status": None,
        "standing_lane": {
          "commissioned_at": now_iso,
          "spec": spec_payload,
          "cadence_revisions": [{
            "revision": 1,
            "effective_at": now_iso,
            "timezone": timezone_name,
            "cadence": cadence_payload,
            "deadline_seconds": standing_lane.deadline_seconds,
          }],
          "pause_intervals": [],
          "retired_at": None,
          "retired_by": None,
          "retired_reason": None,
          "applied_open_job_policy": None,
          "occurrences": [],
        },
      }
      record.update(_capability_fields(owned=True, enabled=enabled))
      if dry_run:
        return record, "dry_run"
      schedules.append(record)
      if idem_key is not None:
        idempotency[idem_key] = {"schedule_id": schedule_id, "body_hash": request_hash}
      stored["schedules"] = schedules
      stored["idempotency"] = idempotency
      self._save(stored)
      return record, "created"

    lookup = (identifier or name or "").strip()
    if not lookup:
      raise ValueError(f"commission action {action!r} requires a lane identifier or name")
    target_index: int | None = None
    for idx, item in enumerate(schedules):
      if item.get("owner_user_id") != owner_user_id:
        continue
      if lookup in {str(item.get("schedule_id") or ""), str(item.get("name") or "")}:
        target_index = idx
        break
    if target_index is None:
      raise StandingLaneNotFoundError(f"Standing lane {lookup!r} not found")

    record = dict(schedules[target_index])
    standing = dict(record.get("standing_lane") or {})
    if not standing:
      raise StandingLaneConflictError(f"Schedule {lookup!r} is not a commissioned standing lane.")
    if standing.get("retired_at") is not None:
      raise StandingLaneConflictError(f"Standing lane {lookup!r} is retired and cannot be modified.")

    pause_intervals = [dict(p) for p in (standing.get("pause_intervals") or []) if isinstance(p, Mapping)]
    revisions = [dict(r) for r in (standing.get("cadence_revisions") or []) if isinstance(r, Mapping)]
    currently_paused = any(p.get("resumed_at") is None for p in pause_intervals)

    if action == "pause":
      if currently_paused and not bool(record.get("enabled")):
        return record, "dry_run" if dry_run else "replayed"
      pause_intervals.append({
        "paused_at": now_iso,
        "resumed_at": None,
        "reason": reason,
        "actor": owner_user_id,
      })
      standing["pause_intervals"] = pause_intervals
      record["standing_lane"] = standing
      record["enabled"] = False
      record["next_run_at"] = None
      record["updated_by"] = owner_user_id
      record["updated_at"] = now_iso
      record.update(_capability_fields(owned=True, enabled=False))
      if dry_run:
        return record, "dry_run"
      schedules[target_index] = record
      if idem_key is not None:
        idempotency[idem_key] = {"schedule_id": record["schedule_id"], "body_hash": request_hash}
      stored["schedules"] = schedules
      stored["idempotency"] = idempotency
      self._save(stored)
      return record, "paused"

    if action == "resume":
      if not currently_paused and bool(record.get("enabled")):
        return record, "dry_run" if dry_run else "replayed"
      for p in reversed(pause_intervals):
        if p.get("resumed_at") is None:
          p["resumed_at"] = now_iso
          break
      standing["pause_intervals"] = pause_intervals
      record["standing_lane"] = standing
      record["enabled"] = True
      record["dispatch_role"] = exact_live_role
      record["dispatch_authored_by"] = owner_user_id
      record["next_run_at"] = compute_agent_schedule_next_run_at(
        record["cadence"], str(record["timezone"]), after=timestamp,
      )
      record["updated_by"] = owner_user_id
      record["updated_at"] = now_iso
      record.update(_capability_fields(owned=True, enabled=True))
      if dry_run:
        return record, "dry_run"
      schedules[target_index] = record
      if idem_key is not None:
        idempotency[idem_key] = {"schedule_id": record["schedule_id"], "body_hash": request_hash}
      stored["schedules"] = schedules
      stored["idempotency"] = idempotency
      self._save(stored)
      return record, "resumed"

    # action == "update"
    if not any(v is not None for v in (name, timezone_name, cadence, dispatch, standing_lane)):
      raise ValueError("commission action 'update' requires at least one updated field")
    if name is not None and name != record.get("name"):
      if _SCHEDULE_NAME_RE.fullmatch(name) is None:
        raise ValueError("name must be a safe non-empty identifier")
      if any(
        i != target_index
        and item.get("owner_user_id") == owner_user_id
        and str(item.get("name") or "") == name
        for i, item in enumerate(schedules)
      ):
        raise StandingLaneConflictError(f"Standing lane {name!r} already exists.")
      record["name"] = name
    cadence_changed = False
    if timezone_name is not None and timezone_name != record.get("timezone"):
      CreateAgentRunScheduleRequest._validate_timezone(timezone_name)
      record["timezone"] = timezone_name
      cadence_changed = True
    if cadence is not None:
      new_cadence = cadence.model_dump(mode="json", exclude_none=True)
      if new_cadence != record.get("cadence"):
        record["cadence"] = new_cadence
        cadence_changed = True
    if dispatch is not None:
      dispatch_payload = dispatch.model_dump(mode="json", exclude_none=True)
      record["dispatch"] = dispatch_payload
      record["dispatch_text_lengths"] = _dispatch_text_lengths(dispatch_payload)
      rev = record.get("dispatch_revision")
      record["dispatch_revision"] = (rev + 1) if type(rev) is int and rev >= 1 else 1
      record["dispatch_role"] = exact_live_role
      record["dispatch_authored_by"] = owner_user_id
    current_spec = dict(standing.get("spec") or {})
    if standing_lane is not None:
      new_spec = standing_lane.model_dump(mode="json", exclude_none=True)
      if new_spec.get("deadline_seconds") != current_spec.get("deadline_seconds"):
        cadence_changed = True
      standing["spec"] = new_spec
      current_spec = new_spec
    if cadence_changed:
      next_rev_num = (int(revisions[-1].get("revision", 0)) + 1) if revisions else 1
      revisions.append({
        "revision": next_rev_num,
        "effective_at": now_iso,
        "timezone": str(record["timezone"]),
        "cadence": dict(record["cadence"]),
        "deadline_seconds": int(current_spec.get("deadline_seconds") or 3600),
      })
      standing["cadence_revisions"] = revisions
    record["standing_lane"] = standing
    if bool(record.get("enabled")) and not currently_paused:
      record["next_run_at"] = compute_agent_schedule_next_run_at(
        record["cadence"], str(record["timezone"]), after=timestamp,
      )
    record["updated_by"] = owner_user_id
    record["updated_at"] = now_iso
    record.update(_capability_fields(owned=True, enabled=bool(record.get("enabled"))))
    if dry_run:
      return record, "dry_run"
    schedules[target_index] = record
    if idem_key is not None:
      idempotency[idem_key] = {"schedule_id": record["schedule_id"], "body_hash": request_hash}
    stored["schedules"] = schedules
    stored["idempotency"] = idempotency
    self._save(stored)
    return record, "updated"

  def retire_standing_lane(
    self,
    *,
    owner_user_id: str,
    identifier: str,
    actor: str,
    reason: str | None = None,
    open_job_policy: Literal["keep_running", "pause_open", "cancel_open"] | None = None,
    request_id: str | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
  ) -> tuple[dict[str, Any], Literal["retired", "replayed", "dry_run"]]:
    with self._file_lock():
      return self._retire_standing_lane_locked(
        owner_user_id=owner_user_id,
        identifier=identifier,
        actor=actor,
        reason=reason,
        open_job_policy=open_job_policy,
        request_id=request_id,
        now=now,
        dry_run=dry_run,
      )

  def _retire_standing_lane_locked(
    self,
    *,
    owner_user_id: str,
    identifier: str,
    actor: str,
    reason: str | None = None,
    open_job_policy: Literal["keep_running", "pause_open", "cancel_open"] | None = None,
    request_id: str | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
  ) -> tuple[dict[str, Any], Literal["retired", "replayed", "dry_run"]]:
    timestamp = (now or _utc_now()).astimezone(timezone.utc)
    now_iso = _iso_from_datetime(timestamp)
    stored = self._load()
    idempotency = dict(stored.get("idempotency") or {})
    schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
    lookup = identifier.strip()
    target_index: int | None = None
    for idx, item in enumerate(schedules):
      if item.get("owner_user_id") != owner_user_id:
        continue
      if lookup in {str(item.get("schedule_id") or ""), str(item.get("name") or "")}:
        target_index = idx
        break
    if target_index is None:
      raise StandingLaneNotFoundError(f"Standing lane {lookup!r} not found")

    record = dict(schedules[target_index])
    standing = dict(record.get("standing_lane") or {})
    if not standing:
      raise StandingLaneConflictError(f"Schedule {lookup!r} is not a commissioned standing lane.")
    spec = dict(standing.get("spec") or {})
    effective_policy = open_job_policy or str(spec.get("open_job_retirement_policy") or "keep_running")
    if effective_policy not in ("keep_running", "pause_open", "cancel_open"):
      raise ValueError(f"Unsupported open_job_policy: {effective_policy!r}")

    if standing.get("retired_at") is not None:
      recorded_policy = standing.get("applied_open_job_policy") or "keep_running"
      if open_job_policy is not None and open_job_policy != recorded_policy:
        raise StandingLaneConflictError(
          f"Standing lane {lookup!r} was already retired with open_job_policy={recorded_policy!r}."
        )
      return record, "dry_run" if dry_run else "replayed"

    request_hash = _request_body_hash({
      "identifier": str(record.get("schedule_id") or lookup),
      "open_job_policy": effective_policy,
      "reason": reason,
    })
    idem_key = (
      f"{owner_user_id}:lane_retire:{request_id.strip()}"
      if isinstance(request_id, str) and request_id.strip()
      else None
    )
    if idem_key is not None and idem_key in idempotency:
      entry = idempotency[idem_key]
      if not isinstance(entry, Mapping) or entry.get("body_hash") != request_hash:
        raise StandingLaneConflictError(
          "request_id already exists for a different standing-lane retirement payload."
        )

    pause_intervals = [dict(p) for p in (standing.get("pause_intervals") or []) if isinstance(p, Mapping)]
    for p in reversed(pause_intervals):
      if p.get("resumed_at") is None:
        p["resumed_at"] = now_iso
        break
    standing["pause_intervals"] = pause_intervals
    standing["retired_at"] = now_iso
    standing["retired_by"] = actor
    standing["retired_reason"] = reason
    standing["applied_open_job_policy"] = effective_policy
    record["standing_lane"] = standing
    record["enabled"] = False
    record["next_run_at"] = None
    record["updated_by"] = actor
    record["updated_at"] = now_iso
    record.update(_capability_fields(owned=True, enabled=False))
    if dry_run:
      return record, "dry_run"
    schedules[target_index] = record
    if idem_key is not None:
      idempotency[idem_key] = {"schedule_id": record["schedule_id"], "body_hash": request_hash}
    stored["schedules"] = schedules
    stored["idempotency"] = idempotency
    self._save(stored)
    return record, "retired"

  def record_lane_occurrence(
    self,
    schedule_id: str,
    *,
    due_at: datetime | str,
    status: Literal["claimed", "quiet", "exception"],
    now: datetime | None = None,
    claim_id: str | None = None,
    run_id: str | None = None,
    exception_job_id: str | None = None,
    summary: str | None = None,
  ) -> dict[str, Any] | None:
    with self._file_lock():
      return self._record_lane_occurrence_locked(
        schedule_id,
        due_at=due_at,
        status=status,
        now=now,
        claim_id=claim_id,
        run_id=run_id,
        exception_job_id=exception_job_id,
        summary=summary,
      )

  def _record_lane_occurrence_locked(
    self,
    schedule_id: str,
    *,
    due_at: datetime | str,
    status: Literal["claimed", "quiet", "exception"],
    now: datetime | None = None,
    claim_id: str | None = None,
    run_id: str | None = None,
    exception_job_id: str | None = None,
    summary: str | None = None,
  ) -> dict[str, Any] | None:
    timestamp = (now or _utc_now()).astimezone(timezone.utc)
    now_iso = _iso_from_datetime(timestamp)
    due_dt = due_at.astimezone(timezone.utc) if isinstance(due_at, datetime) else _parse_utc_datetime(due_at)
    if due_dt is None:
      raise ValueError("due_at must be a valid UTC datetime or ISO-8601 string")
    due_iso = _iso_from_datetime(due_dt)

    stored = self._load()
    schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
    for index, item in enumerate(schedules):
      if str(item.get("schedule_id") or "") != schedule_id:
        continue
      record = dict(item)
      standing = dict(record.get("standing_lane") or {})
      if not standing:
        return None
      occurrences = [dict(o) for o in (standing.get("occurrences") or []) if isinstance(o, Mapping)]
      existing_idx: int | None = None
      for o_idx, occ in enumerate(occurrences):
        occ_dt = _parse_utc_datetime(occ.get("due_at"))
        if occ_dt is not None and _iso_from_datetime(occ_dt) == due_iso:
          existing_idx = o_idx
          break
      if existing_idx is not None:
        prev = occurrences[existing_idx]
        # Never overwrite an already-admitted exception_job_id for the same (lane_id, due_at)
        kept_job_id = prev.get("exception_job_id") or exception_job_id
        if prev.get("status") == "exception" and status != "exception":
          return record
        updated_occ: dict[str, Any] = {
          "due_at": due_iso,
          "status": status,
          "recorded_at": str(prev.get("recorded_at") or now_iso),
        }
        if claim_id or prev.get("claim_id"):
          updated_occ["claim_id"] = claim_id or prev.get("claim_id")
        if run_id or prev.get("run_id"):
          updated_occ["run_id"] = run_id or prev.get("run_id")
        if kept_job_id:
          updated_occ["exception_job_id"] = kept_job_id
        if summary or prev.get("summary"):
          updated_occ["summary"] = summary or prev.get("summary")
        occurrences[existing_idx] = updated_occ
      else:
        new_occ: dict[str, Any] = {
          "due_at": due_iso,
          "status": status,
          "recorded_at": now_iso,
        }
        if claim_id:
          new_occ["claim_id"] = claim_id
        if run_id:
          new_occ["run_id"] = run_id
        if exception_job_id:
          new_occ["exception_job_id"] = exception_job_id
        if summary:
          new_occ["summary"] = summary
        occurrences.append(new_occ)
      occurrences.sort(key=lambda entry: str(entry.get("due_at") or ""))
      standing["occurrences"] = occurrences
      record["standing_lane"] = standing
      record["updated_at"] = now_iso
      schedules[index] = record
      stored["schedules"] = schedules
      self._save(stored)
      return record
    return None

  def due_records(self, *, now: datetime | None = None) -> list[dict[str, Any]]:
    reference = (now or _utc_now()).astimezone(timezone.utc)
    due: list[dict[str, Any]] = []
    for record in self._all_records():
      if not bool(record.get("enabled")):
        continue
      standing = record.get("standing_lane")
      if isinstance(standing, Mapping):
        if standing.get("retired_at") is not None:
          continue
        cutoff = _standing_lane_clock_cutoff(standing)
        next_run_check = _parse_utc_datetime(record.get("next_run_at"))
        if cutoff is not None and (reference > cutoff or (next_run_check is not None and next_run_check > cutoff)):
          continue
      next_run = _parse_utc_datetime(record.get("next_run_at"))
      if next_run is None or next_run > reference:
        continue
      due_at_iso = _iso_from_datetime(next_run)
      occ = _record_timer_occurrence(record)
      if occ is not None:
        if occ.get("phase") == "claimed":
          continue
        if occ.get("due_at") == due_at_iso and occ.get("phase") in FINAL_OCCURRENCE_PHASES:
          continue
      due.append(record)
    return due

  def claim_occurrence(
    self,
    schedule_id: str,
    token: str,
    *,
    root: tuple[int, int] | None = None,
    now: datetime | None = None,
  ) -> Claimed | NotClaimable:
    """Claim one due occurrence under the schedule file flock."""
    reference = (now or _utc_now()).astimezone(timezone.utc)
    with self._file_lock():
      stored = self._load()
      schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
      for index, item in enumerate(schedules):
        if item.get("_tombstone") is True or str(item.get("schedule_id") or "") != schedule_id:
          continue
        record = dict(item)
        if not bool(record.get("enabled")):
          return NotClaimable("disabled")
        standing = record.get("standing_lane")
        if isinstance(standing, Mapping):
          if standing.get("retired_at") is not None:
            return NotClaimable("retired")
          cutoff = _standing_lane_clock_cutoff(standing)
          next_run_check = _parse_utc_datetime(record.get("next_run_at"))
          if cutoff is not None and (reference > cutoff or (next_run_check is not None and next_run_check > cutoff)):
            return NotClaimable("past_cutoff")
        next_run = _parse_utc_datetime(record.get("next_run_at"))
        if next_run is None or next_run > reference:
          return NotClaimable("not_due")
        due_at_iso = _iso_from_datetime(next_run)
        occ = _record_timer_occurrence(record)
        if occ is not None:
          if occ.get("phase") == "claimed":
            return NotClaimable("already_claimed")
          if occ.get("due_at") == due_at_iso and occ.get("phase") in FINAL_OCCURRENCE_PHASES:
            return NotClaimable("already_settled")
        target_phase = next_occurrence_phase(None, "claim")
        assert target_phase == "claimed"
        _strip_legacy_running_fields(record)
        record["timer_occurrence"] = {
          "due_at": due_at_iso,
          "phase": target_phase,
          "claim_id": token,
          "claimed_at": _iso_from_datetime(reference),
          "root": [int(root[0]), int(root[1])] if root is not None else None,
          "run_id": None,
          "reason": None,
        }
        record["updated_at"] = _iso_from_datetime(reference)
        record.update(_capability_fields(owned=True, enabled=True))
        schedules[index] = record
        stored["schedules"] = schedules
        self._save(stored)
        return Claimed(due_at=due_at_iso, claim_id=token, record=record)
      return NotClaimable("not_found")

  def takeover_claim(
    self,
    schedule_id: str,
    due_at: str,
    *,
    old_token: str,
    new_token: str,
    root: tuple[int, int] | None = None,
    now: datetime | None = None,
  ) -> Claimed | NotClaimable:
    """Rotate the claim token of an existing ``claimed`` occurrence on the same root."""
    reference = (now or _utc_now()).astimezone(timezone.utc)
    with self._file_lock():
      stored = self._load()
      schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
      for index, item in enumerate(schedules):
        if item.get("_tombstone") is True or str(item.get("schedule_id") or "") != schedule_id:
          continue
        record = dict(item)
        occ = _record_timer_occurrence(record)
        if (
          occ is None
          or occ.get("phase") != "claimed"
          or str(occ.get("due_at") or "") != due_at
          or str(occ.get("claim_id") or "") != old_token
        ):
          return NotClaimable("claim_lost")
        _strip_legacy_running_fields(record)
        record["timer_occurrence"] = {
          "due_at": due_at,
          "phase": "claimed",
          "claim_id": new_token,
          "claimed_at": _iso_from_datetime(reference),
          "root": (
            [int(root[0]), int(root[1])]
            if root is not None
            else occ.get("root")
          ),
          "run_id": None,
          "reason": None,
        }
        record["updated_at"] = _iso_from_datetime(reference)
        schedules[index] = record
        stored["schedules"] = schedules
        self._save(stored)
        return Claimed(due_at=due_at, claim_id=new_token, record=record)
      return NotClaimable("not_found")

  def settle_occurrence(
    self,
    schedule_id: str,
    due_at: str,
    token: str,
    *,
    event: OccurrenceEvent,
    run_id: str | None = None,
    status_text: str | None = None,
    reason: str | None = None,
    error: str | None = None,
    warning: str | None = None,
    settled_at: datetime | None = None,
  ) -> OccurrenceApplied | OccurrenceLost:
    """Settle a ``claimed`` occurrence (including tombstones) under the schedule file flock.

    Advances cadence in the same write unless the schedule was retimed meanwhile,
    in which case the new ``next_run_at`` is preserved. A tombstone is removed
    once its occurrence becomes final.
    """
    timestamp = (settled_at or _utc_now()).astimezone(timezone.utc)
    with self._file_lock():
      stored = self._load()
      schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
      for index, item in enumerate(schedules):
        if str(item.get("schedule_id") or "") != schedule_id:
          continue
        record = dict(item)
        occ = _record_timer_occurrence(record)
        if (
          occ is None
          or occ.get("phase") != "claimed"
          or str(occ.get("due_at") or "") != due_at
          or str(occ.get("claim_id") or "") != token
        ):
          return OccurrenceLost(current=occ)
        target_phase = next_occurrence_phase("claimed", event)
        is_tombstone = record.get("_tombstone") is True
        _strip_legacy_running_fields(record)
        if target_phase is None:
          # Deferred admission: return to due at T without advancing cadence or overwriting last fire.
          if is_tombstone:
            schedules.pop(index)
            stored["schedules"] = schedules
            self._save(stored)
            return OccurrenceApplied(record=None, occurrence={"due_at": due_at, "phase": None})
          record.pop("timer_occurrence", None)
          record["last_status"] = status_text or "deferred"
          if error:
            record["last_error"] = error
          else:
            record.pop("last_error", None)
          if warning:
            record["last_fire_warning"] = warning
          else:
            record.pop("last_fire_warning", None)
          record["updated_at"] = _iso_from_datetime(timestamp)
          record.update(_capability_fields(owned=True, enabled=bool(record.get("enabled"))))
          schedules[index] = record
          stored["schedules"] = schedules
          self._save(stored)
          return OccurrenceApplied(record=record, occurrence={"due_at": due_at, "phase": None})

        final_occ: dict[str, Any] = {
          "due_at": due_at,
          "phase": target_phase,
          "claim_id": token,
          "claimed_at": occ.get("claimed_at"),
          "root": occ.get("root"),
          "run_id": run_id,
          "reason": reason,
          "settled_at": _iso_from_datetime(timestamp),
        }
        if is_tombstone:
          schedules.pop(index)
          stored["schedules"] = schedules
          self._save(stored)
          return OccurrenceApplied(record=None, occurrence=final_occ)

        default_status = {
          "launched": "started",
          "handled": "handled",
          "not_launched": "failed",
          "unknown": "unknown",
        }[target_phase]
        record["timer_occurrence"] = final_occ
        record["last_run_id"] = run_id
        record["last_run_at"] = _iso_from_datetime(timestamp)
        record["last_status"] = status_text or default_status
        if error:
          record["last_error"] = error
        else:
          record.pop("last_error", None)
        if warning:
          record["last_fire_warning"] = warning
        else:
          record.pop("last_fire_warning", None)

        # Advance cadence unless the schedule was retimed meanwhile.
        current_next_dt = _parse_utc_datetime(record.get("next_run_at"))
        current_next_iso = (
          _iso_from_datetime(current_next_dt)
          if current_next_dt is not None
          else None
        )
        if current_next_iso == due_at:
          try:
            record["next_run_at"] = compute_agent_schedule_next_run_at(
              record["cadence"],
              str(record["timezone"]),
              after=timestamp + timedelta(seconds=1),
            )
          except (KeyError, ValueError, ZoneInfoNotFoundError):
            record["enabled"] = False
            record["last_status"] = "failed"
            record["last_error"] = error or "Unable to compute next run"
        record["updated_at"] = _iso_from_datetime(timestamp)
        record.update(_capability_fields(owned=True, enabled=bool(record.get("enabled"))))
        schedules[index] = record
        stored["schedules"] = schedules
        self._save(stored)
        return OccurrenceApplied(record=record, occurrence=final_occ)
      return OccurrenceLost(current=None)

  def record_manual_fire(
    self,
    schedule_id: str,
    *,
    run_id: str | None,
    status_text: str,
    error: str | None = None,
    warning: str | None = None,
    fired_at: datetime | None = None,
  ) -> dict[str, Any] | None:
    """Record a run-now manual fire apart from timer occurrences and without advancing cadence."""
    timestamp = (fired_at or _utc_now()).astimezone(timezone.utc)
    with self._file_lock():
      stored = self._load()
      schedules = [item for item in stored.get("schedules") or [] if isinstance(item, dict)]
      for index, item in enumerate(schedules):
        if item.get("_tombstone") is True or str(item.get("schedule_id") or "") != schedule_id:
          continue
        record = dict(item)
        if status_text != "deferred":
          record["last_run_id"] = run_id
          record["last_run_at"] = _iso_from_datetime(timestamp)
        record["last_status"] = status_text
        if error:
          record["last_error"] = error
        else:
          record.pop("last_error", None)
        if warning:
          record["last_fire_warning"] = warning
        else:
          record.pop("last_fire_warning", None)
        record["updated_at"] = _iso_from_datetime(timestamp)
        record.update(_capability_fields(owned=True, enabled=bool(record.get("enabled"))))
        schedules[index] = record
        stored["schedules"] = schedules
        self._save(stored)
        return record
      return None


class AgentRunScheduleRunner:
  def __init__(
    self,
    *,
    store_for: Callable[[str], AgentRunScheduleStore] = schedule_store_for,
    users_root: Path | None = None,
    autonomous_registry: AutonomousRegistry,
    approval_store: ApprovalPolicyReader | None,
    user_event_bus_factory: Callable[[], Any | None] | None = None,
    poll_interval_seconds: float | None = None,
    standing_lane_tick_handler: Callable[
      [AgentRunScheduleStore, dict[str, Any], datetime, str | None], Any
    ] | None = None,
  ) -> None:
    self.store_for = store_for
    self.users_root = users_root or agent_run_schedule_users_root()
    self._stores_by_path: dict[Path, AgentRunScheduleStore] = {}
    self.autonomous_registry: AutonomousRegistry = autonomous_registry
    # The gateway's approval store: a fire copies its owner's approval_policy row.
    self.approval_store = approval_store
    self.user_event_bus_factory = user_event_bus_factory
    self.standing_lane_tick_handler = standing_lane_tick_handler
    self.poll_interval_seconds = (
      poll_interval_seconds
      if poll_interval_seconds is not None
      else self._configured_poll_interval_seconds()
    )
    self._task: asyncio.Task[Any] | None = None
    self._stopped = asyncio.Event()

  def _configured_poll_interval_seconds(self) -> float:
    raw = os.getenv(_AGENT_SCHEDULE_POLL_INTERVAL_ENV, "").strip()
    if not raw:
      return 60.0
    try:
      interval = float(raw)
    except ValueError:
      return 60.0
    return max(0.0, interval)

  def start(self) -> None:
    if self.poll_interval_seconds <= 0:
      return
    if self._task is not None and not self._task.done():
      return
    self._stopped.clear()
    self._task = asyncio.create_task(self._run_loop())

  async def shutdown(self) -> None:
    self._stopped.set()
    if self._task is None:
      return
    self._task.cancel()
    await asyncio.gather(self._task, return_exceptions=True)
    self._task = None

  async def _run_loop(self) -> None:
    while not self._stopped.is_set():
      try:
        await self.fire_due()
      except asyncio.CancelledError:
        raise
      except Exception:
        logger.exception("Schedule runner poll failed")
      try:
        await asyncio.wait_for(self._stopped.wait(), timeout=self.poll_interval_seconds)
      except asyncio.TimeoutError:
        continue

  def _registry_root(self) -> tuple[int, int] | None:
    root_fn = getattr(self.autonomous_registry, "mutation_lock_root", None)
    if callable(root_fn):
      raw = root_fn()
      if isinstance(raw, tuple) and len(raw) == 2:
        return (int(raw[0]), int(raw[1]))
    return None

  def _close_abandoned_launches(self) -> None:
    closer = getattr(self.autonomous_registry, "close_abandoned_launches", None)
    if callable(closer):
      closer(non_blocking=True)

  def _launch_for_occurrence(self, owner_user_id: str, schedule_id: str, due_at: str) -> Any:
    lookup = getattr(self.autonomous_registry, "launch_for", None)
    if callable(lookup):
      return lookup(owner_user_id, LaunchCause.schedule_occurrence(schedule_id, due_at))
    return NoLaunch()

  async def _settle_claimed_record(
    self,
    store: AgentRunScheduleStore,
    record: dict[str, Any],
    *,
    current_root: tuple[int, int] | None,
    reference: datetime,
    now: datetime | None,
  ) -> dict[str, Any] | None:
    occ = _record_timer_occurrence(record)
    if occ is None or occ.get("phase") != "claimed":
      return None
    schedule_id = str(record.get("schedule_id") or "")
    owner_user_id = str(record.get("owner_user_id") or "")
    due_at = str(occ.get("due_at") or "").strip()
    claim_id = str(occ.get("claim_id") or "").strip()
    if not schedule_id or not owner_user_id or not due_at or not claim_id:
      return None

    raw_root = occ.get("root")
    occ_root: tuple[int, int] | None = (
      (int(raw_root[0]), int(raw_root[1]))
      if isinstance(raw_root, (list, tuple)) and len(raw_root) == 2
      else None
    )

    launch_res = self._launch_for_occurrence(owner_user_id, schedule_id, due_at)
    if isinstance(launch_res, StoredLaunch) and launch_res.phase in ("reserved", "handing"):
      self._close_abandoned_launches()
      launch_res = self._launch_for_occurrence(owner_user_id, schedule_id, due_at)

    # Always read the launch's answer before checking schedule availability:
    # disabling or deleting a schedule never turns DELIVERED or UNKNOWN into NOT_LAUNCHED.
    if isinstance(launch_res, StoredLaunch) and launch_res.phase == "delivered":
      store.settle_occurrence(
        schedule_id,
        due_at,
        claim_id,
        event="launch_delivered",
        run_id=launch_res.control_run_id,
        status_text="started",
        settled_at=reference,
      )
      return {
        "schedule_id": schedule_id,
        "status": "started",
        "run_id": launch_res.control_run_id,
      }

    if isinstance(launch_res, StoredLaunch) and launch_res.phase == "unknown":
      store.settle_occurrence(
        schedule_id,
        due_at,
        claim_id,
        event="launch_unknown",
        run_id=launch_res.control_run_id,
        status_text="unknown",
        reason="launch_outcome_unknown",
        settled_at=reference,
      )
      return {
        "schedule_id": schedule_id,
        "status": "unknown",
        "run_id": launch_res.control_run_id,
      }

    if isinstance(launch_res, LegacyLaunches):
      legacy_run_id = launch_res.runs[0] if launch_res.runs else None
      store.settle_occurrence(
        schedule_id,
        due_at,
        claim_id,
        event="launch_legacy",
        run_id=legacy_run_id,
        status_text="unknown",
        reason="launch_legacy",
        settled_at=reference,
      )
      return {
        "schedule_id": schedule_id,
        "status": "unknown",
        "run_id": legacy_run_id,
      }

    if isinstance(launch_res, StoredLaunch) and launch_res.phase in ("reserved", "handing"):
      # Still held by a live launcher.
      return None

    if (
      isinstance(launch_res, StoredLaunch)
      and launch_res.phase == "aborted"
      and launch_res.abort_reason != "launcher_gone"
    ):
      reason = launch_res.abort_reason or "aborted"
      store.settle_occurrence(
        schedule_id,
        due_at,
        claim_id,
        event="launch_aborted",
        run_id=None,
        status_text="failed",
        reason=reason,
        error=reason,
        settled_at=reference,
      )
      return {
        "schedule_id": schedule_id,
        "status": "not_launched",
        "reason": reason,
      }

    # Here: launch is either NoLaunch or ABORTED(launcher_gone).
    if isinstance(launch_res, NoLaunch):
      if occ_root is None or current_root is None or occ_root != current_root:
        store.settle_occurrence(
          schedule_id,
          due_at,
          claim_id,
          event="unprovable",
          run_id=None,
          status_text="unknown",
          reason="claim_from_other_root",
          settled_at=reference,
        )
        return {
          "schedule_id": schedule_id,
          "status": "unknown",
          "reason": "claim_from_other_root",
        }

    # Before relaunching, check whether the schedule was deleted, disabled, or retired.
    is_tombstone = record.get("_tombstone") is True
    standing = record.get("standing_lane")
    is_retired = isinstance(standing, Mapping) and standing.get("retired_at") is not None
    is_disabled = not bool(record.get("enabled"))
    if is_tombstone or is_retired or is_disabled:
      reason = "deleted" if is_tombstone else ("retired" if is_retired else "disabled")
      store.settle_occurrence(
        schedule_id,
        due_at,
        claim_id,
        event="schedule_unavailable",
        run_id=None,
        status_text="not_launched",
        reason=reason,
        settled_at=reference,
      )
      return {
        "schedule_id": schedule_id,
        "status": "not_launched",
        "reason": reason,
      }

    # For NoLaunch on this root, respect the 15-minute retry delay before taking over.
    if isinstance(launch_res, NoLaunch):
      claimed_at = _parse_utc_datetime(occ.get("claimed_at"))
      if (
        claimed_at is not None
        and reference - claimed_at < timedelta(seconds=_AGENT_SCHEDULE_CLAIM_STALE_AFTER_SECONDS)
      ):
        return None

    new_claim_id = f"claim_{secrets.token_hex(8)}"
    taken = store.takeover_claim(
      schedule_id,
      due_at,
      old_token=claim_id,
      new_token=new_claim_id,
      root=current_root,
      now=reference,
    )
    if not isinstance(taken, Claimed):
      return None
    return await self._fire_record(
      store,
      taken.record,
      live_role=None,
      now=now,
      claim_id=taken.claim_id,
      due_at=taken.due_at,
    )

  async def fire_due(self, *, now: datetime | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    reference = (now or _utc_now()).astimezone(timezone.utc)
    self._close_abandoned_launches()
    current_root = self._registry_root()

    # Pass 1: settle any claimed occurrences (including tombstones and disabled/retimed schedules).
    for store in self._existing_stores():
      try:
        claimed_records = store.claimed_records()
      except ScheduleStoreUnreadableError:
        continue
      for record in claimed_records:
        try:
          settled_result = await self._settle_claimed_record(
            store,
            record,
            current_root=current_root,
            reference=reference,
            now=now,
          )
        except ScheduleStoreUnreadableError:
          continue
        if settled_result is not None:
          results.append(settled_result)

    # Pass 2: claim and fire due schedules.
    for store in self._existing_stores():
      try:
        due_records = store.due_records(now=now)
      except ScheduleStoreUnreadableError:
        continue
      for record in due_records:
        schedule_id = str(record.get("schedule_id") or "")
        if not schedule_id:
          continue
        claim_id = f"claim_{secrets.token_hex(8)}"
        try:
          claimed = store.claim_occurrence(
            schedule_id,
            claim_id,
            root=current_root,
            now=now,
          )
        except ScheduleStoreUnreadableError:
          continue
        if not isinstance(claimed, Claimed):
          continue
        result = await self._fire_record(
          store,
          claimed.record,
          live_role=None,
          now=now,
          claim_id=claimed.claim_id,
          due_at=claimed.due_at,
        )
        if result is not None:
          results.append(result)
    return results

  def _existing_stores(self) -> list[AgentRunScheduleStore]:
    stores: list[AgentRunScheduleStore] = []
    for path in sorted(
      self.users_root.glob(f"*/{_AGENT_RUN_SCHEDULE_FILENAME}"),
      key=lambda candidate: candidate.as_posix(),
    ):
      if not path.is_file():
        continue
      canonical = path.resolve(strict=False)
      store = self._stores_by_path.get(canonical)
      if store is None:
        try:
          owner_user_id = parse_storage_identity(path.parent.name).storage_id
          resolved = self.store_for(owner_user_id)
        except (TypeError, ValueError):
          logger.error("Skipping schedule store with invalid owner path: %s", path)
          continue
        if resolved.path.resolve(strict=False) != canonical:
          logger.error("Skipping schedule store outside canonical owner path: %s", path)
          continue
        store = resolved
        self._stores_by_path[canonical] = store
      stores.append(store)
    return stores

  async def fire_record_now(
    self,
    record: dict[str, Any],
    *,
    live_role: str,
    parent: ParentContext | None = None,
    now: datetime | None = None,
  ) -> dict[str, Any] | None:
    exact_live_role = require_exact_role(live_role)
    store = self.store_for(record["owner_user_id"])
    return await self._fire_record(
      store,
      record,
      live_role=exact_live_role,
      parent=parent,
      now=now,
      claim_id=None,
      due_at=None,
    )

  async def _fire_record(
    self,
    store: AgentRunScheduleStore,
    record: dict[str, Any],
    *,
    live_role: Literal["owner", "invite"] | None,
    parent: ParentContext | None = None,
    now: datetime | None = None,
    claim_id: str | None = None,
    due_at: str | None = None,
  ) -> dict[str, Any] | None:
    registry = self.autonomous_registry
    schedule_id = str(record.get("schedule_id") or "")
    if not schedule_id:
      return None
    effective_now = (now or _utc_now()).astimezone(timezone.utc)
    standing = record.get("standing_lane")
    due_at_iso = due_at or str(record.get("next_run_at") or _iso_from_datetime(effective_now))

    def _persist_outcome(
      *,
      event: OccurrenceEvent,
      run_id: str | None,
      status_text: str,
      reason: str | None = None,
      error: str | None = None,
      warning: str | None = None,
    ) -> tuple[bool, bool]:
      """Persist either a claimed occurrence settlement or a manual fire record.

      Returns ``(persisted, claim_lost)``.
      """
      if claim_id is None:
        updated = store.record_manual_fire(
          schedule_id,
          run_id=run_id,
          status_text=status_text,
          error=error,
          warning=warning,
          fired_at=effective_now,
        )
        return (updated is not None, False)
      settled = store.settle_occurrence(
        schedule_id,
        due_at_iso,
        claim_id,
        event=event,
        run_id=run_id,
        status_text=status_text,
        reason=reason,
        error=error,
        warning=warning,
        settled_at=effective_now,
      )
      if isinstance(settled, OccurrenceApplied):
        return (True, False)
      return (False, True)

    admitted_exception_job_id: str | None = None
    if isinstance(standing, Mapping) and self.standing_lane_tick_handler is not None:
      handled = self.standing_lane_tick_handler(store, record, effective_now, claim_id)
      if inspect.isawaitable(handled):
        handled = await handled
      if isinstance(handled, dict) and handled.get("handled") is True:
        status_text = str(handled.get("status") or "quiet")
        exception_job_id = handled.get("exception_job_id")
        run_id_handled = handled.get("run_id")
        occ_status: Literal["claimed", "quiet", "exception"] | None = (
          "quiet"
          if status_text == "quiet"
          else "exception"
          if status_text == "exception"
          else "claimed"
          if status_text == "claimed"
          else None
        )
        if occ_status is not None:
          store.record_lane_occurrence(
            schedule_id,
            due_at=due_at_iso,
            status=occ_status,
            now=effective_now,
            claim_id=claim_id,
            run_id=str(run_id_handled) if isinstance(run_id_handled, str) else None,
            exception_job_id=str(exception_job_id) if isinstance(exception_job_id, str) else None,
            summary=str(handled["summary"]) if isinstance(handled.get("summary"), str) else None,
          )
        persisted, claim_lost = _persist_outcome(
          event="standing_lane_handled",
          run_id=str(run_id_handled) if isinstance(run_id_handled, str) else None,
          status_text=status_text,
        )
        outcome = dict(handled)
        if not persisted:
          outcome["result_persisted"] = False
          if claim_lost:
            outcome["claim_lost"] = True
        return outcome
      if isinstance(handled, dict) and isinstance(handled.get("exception_job_id"), str):
        admitted_exception_job_id = str(handled["exception_job_id"])
    warning: str | None = None
    owner_id = str(record.get("owner_user_id") or "").strip()
    created_by = str(record.get("created_by") or "").strip()
    authored_by = str(record.get("dispatch_authored_by") or "").strip()
    if (
      not owner_id
      or (created_by and created_by != owner_id)
      or (authored_by and authored_by != owner_id)
    ):
      refusal_msg = (
        "Scheduled analysis must be authored by its recipient user "
        "(pull-based policy; ST.S8)."
      )
      logger.warning(
        "Schedule %s refused (owner=%r created_by=%r authored_by=%r): %s",
        schedule_id,
        owner_id,
        created_by,
        authored_by,
        refusal_msg,
      )
      result = {
        "schedule_id": schedule_id,
        "status": "failed",
        "error": refusal_msg,
        "reason": "operator_schedule_cross_user_refused",
      }
      try:
        persisted, claim_lost = _persist_outcome(
          event="refused",
          run_id=None,
          status_text="failed",
          reason="operator_schedule_cross_user_refused",
          error=refusal_msg,
          warning=refusal_msg,
        )
        if not persisted:
          result["result_persisted"] = False
          if claim_lost:
            result["claim_lost"] = True
      except ScheduleStoreUnreadableError:
        result["result_persisted"] = False
      return result
    user_id = str(record.get("raw_user_id") or record.get("owner_user_id") or "")
    user_email = record.get("user_email") if isinstance(record.get("user_email"), str) else None
    if live_role is not None:
      dispatch_role = live_role
    else:
      stored_role = record.get("dispatch_role")
      roster_role = registry.live_user_role(user_id, user_email)
      if stored_role == "owner" and roster_role == "owner":
        dispatch_role = "owner"
      elif stored_role == "invite":
        dispatch_role = "invite"
      else:
        if roster_role is None:
          warning = (
            f"Stored schedule has no live roster entry for {user_id!r}; not started."
          )
          logger.warning("Schedule %s: %s", schedule_id, warning)
          result = {
            "schedule_id": schedule_id,
            "status": "failed",
            "error": warning,
          }
          try:
            persisted, claim_lost = _persist_outcome(
              event="refused",
              run_id=None,
              status_text="failed",
              reason="no_live_roster_entry",
              error=warning,
              warning=warning,
            )
            if not persisted:
              result["result_persisted"] = False
              if claim_lost:
                result["claim_lost"] = True
          except ScheduleStoreUnreadableError:
            result["result_persisted"] = False
          return result
        warning = (
          f"Stored dispatch_role 'owner' exceeds the owner's live role ({roster_role!r}); "
          "fired as invite."
          if stored_role == "owner"
          else f"Stored schedule has no valid dispatch_role ({stored_role!r}); fired as invite. "
          "Re-submit the dispatch to record its authoring role."
        )
        logger.warning("Schedule %s: %s", schedule_id, warning)
        dispatch_role = "invite"
    dispatch = record.get("dispatch")
    if not isinstance(dispatch, dict):
      result: dict[str, Any] = {"schedule_id": schedule_id, "status": "failed", "error": "Schedule dispatch is missing"}
      try:
        persisted, claim_lost = _persist_outcome(
          event="refused",
          run_id=None,
          status_text="failed",
          reason="missing_dispatch",
          error="Schedule dispatch is missing",
          warning=warning,
        )
        if not persisted:
          result["result_persisted"] = False
          if claim_lost:
            result["claim_lost"] = True
      except ScheduleStoreUnreadableError:
        result["result_persisted"] = False
      return result

    launch_cause = (
      LaunchCause.schedule_occurrence(schedule_id, due_at_iso)
      if claim_id is not None
      else LaunchCause.direct()
    )
    try:
      if parent is None:
        selection_policy = registry.selection_policy
        parent = root_context_from_identity(
          tenant=AdmittedTenant(
            tenant_id=registry._tenant_id,
            storage_id=record["owner_user_id"],
            role=dispatch_role,
          ),
          job_id=admitted_exception_job_id or claim_id or schedule_id,
          tool_ids=None,
          withheld_tools=frozenset(),
          research_binding=AdmittedResearchBinding(),
          approval_route=ControlPlaneApprovalRoute(
            registry._approval_store,
            registry._approval_policy,
          ),
          remaining_usd=None,
          selection_snapshot=(
            capture_selection_snapshot(selection_policy)
            if selection_policy is not None
            else None
          ),
          selection_provenance=default_root_provenance(selection_policy),
        )
      dispatch_scope = dispatch.get("dispatch_scope")
      if not isinstance(dispatch_scope, dict):
        dispatch_scope = (
          record.get("dispatch_scope")
          if isinstance(record.get("dispatch_scope"), dict)
          else None
        )
      registry.set_user_event_bus(self.user_event_bus_factory() if self.user_event_bus_factory else None)
      facts = LaunchFacts.from_dispatch({**dispatch, "dispatch_scope": dispatch_scope})
      stored_context = dispatch.get("context") if isinstance(dispatch.get("context"), str) else None
      effective_context = context_with_refs(stored_context, facts)
      raw_scheduled_skill = dispatch.get("skill")
      scheduled_skill = (
        raw_scheduled_skill.strip()
        if str(dispatch.get("mode") or "") == "skill" and isinstance(raw_scheduled_skill, str)
        else ""
      )
      if scheduled_skill in {"risk-review", "morning-briefing"}:
        if dispatch.get("trade_ideas_opt_in") is True:
          opt_in_note = (
            "Scope policy (1c): user explicitly opted into trade ideas "
            "(trade_ideas_opt_in=true)."
          )
        else:
          opt_in_note = (
            "Scope policy (1c): keep this scheduled run strictly focused on portfolio risk, "
            "limit compliance, and attribution monitoring. Do not generate unsolicited trade "
            "ideas or security-selection recommendations unless trade_ideas_opt_in is "
            "explicitly enabled."
          )
        effective_context = (
          f"{effective_context}\n\n{opt_in_note}" if effective_context else opt_in_note
        )
      stored_tool_rules = dispatch.get("tool_rules")
      launch_tool_rules = (
        parse_tool_rules_document(
          stored_tool_rules, source=f"schedule {schedule_id} stored dispatch.tool_rules",
        )
        if stored_tool_rules is not None
        else None
      )
      start_kwargs: dict[str, Any] = {
        "parent": parent,
        "role": dispatch_role,
        "profile": str(dispatch.get("profile") or ""),
        "mode": str(dispatch.get("mode") or ""),
        "task": (
          dispatch.get("task")
          if isinstance(dispatch.get("task"), str)
          else None
        ),
        "skill": (
          dispatch.get("skill")
          if isinstance(dispatch.get("skill"), str)
          else None
        ),
        "context": effective_context,
        "ticker": (
          dispatch.get("ticker")
          if isinstance(dispatch.get("ticker"), str)
          else None
        ),
        "channel": str(record.get("channel") or "web"),
        "user_id": user_id,
        "user_email": user_email,
        "owner_user_id": record["owner_user_id"],
        "user_slug": record.get("user_slug") if isinstance(record.get("user_slug"), str) else None,
        "risk_user_id": record.get("risk_user_id") if isinstance(record.get("risk_user_id"), int) else None,
        "user_aliases": record.get("user_aliases") if isinstance(record.get("user_aliases"), list) else None,
        "identity_status": record.get("identity_status") if isinstance(record.get("identity_status"), str) else None,
        "dispatch_scope": dispatch_scope,
        "launch_facts": facts,
        "schedule_id": schedule_id,
        "schedule_name": str(record.get("name") or ""),
        "tool_rules": launch_tool_rules,
        "launch_cause": launch_cause,
      }
      async with launching_for_owner(
        self.approval_store, record["owner_user_id"], entry="schedule fire",
      ):
        start_payload = await registry.start(**start_kwargs)
    except LaunchCauseAlreadyReserved as exc:
      if exc.launch.phase == "delivered":
        run_id = exc.launch.control_run_id
        _persist_outcome(
          event="launch_delivered",
          run_id=run_id,
          status_text="started",
          warning=warning,
        )
        return {"schedule_id": schedule_id, "status": "started", "run_id": run_id}
      if exc.launch.phase == "unknown":
        _persist_outcome(
          event="launch_unknown",
          run_id=exc.launch.control_run_id,
          status_text="unknown",
          reason="launch_outcome_unknown",
          warning=warning,
        )
        return {"schedule_id": schedule_id, "status": "unknown", "run_id": exc.launch.control_run_id}
      return None
    except Exception as exc:
      restart_deferred = isinstance(exc, AutonomousAdmissionClosed)
      # Check if launch reached unknown (failed after begin_handoff) rather than aborted/refused.
      launch_after = (
        self._launch_for_occurrence(record["owner_user_id"], schedule_id, due_at_iso)
        if claim_id is not None
        else NoLaunch()
      )
      if isinstance(launch_after, StoredLaunch) and launch_after.phase == "delivered":
        result = {
          "schedule_id": schedule_id,
          "status": "started",
          "run_id": launch_after.control_run_id,
        }
        try:
          persisted, claim_lost = _persist_outcome(
            event="launch_delivered",
            run_id=launch_after.control_run_id,
            status_text="started",
            reason=None,
            error=None,
            warning=warning,
          )
          if not persisted:
            result["result_persisted"] = False
            if claim_lost:
              result["claim_lost"] = True
        except ScheduleStoreUnreadableError:
          result["result_persisted"] = False
        return result
      if isinstance(launch_after, StoredLaunch) and launch_after.phase in ("reserved", "handing"):
        return {
          "schedule_id": schedule_id,
          "status": "in_flight",
          "run_id": launch_after.control_run_id,
        }
      if isinstance(launch_after, StoredLaunch) and launch_after.phase == "unknown":
        result = {
          "schedule_id": schedule_id,
          "status": "unknown",
          "run_id": launch_after.control_run_id,
          "error": str(exc),
        }
        try:
          persisted, claim_lost = _persist_outcome(
            event="launch_unknown",
            run_id=launch_after.control_run_id,
            status_text="unknown",
            reason="launch_outcome_unknown",
            error=str(exc),
            warning=warning,
          )
          if not persisted:
            result["result_persisted"] = False
            if claim_lost:
              result["claim_lost"] = True
        except ScheduleStoreUnreadableError:
          result["result_persisted"] = False
        return result
      status_text = "deferred" if restart_deferred else "failed"
      occ_event: OccurrenceEvent = (
        "deferred"
        if restart_deferred
        else (
          "launch_aborted"
          if isinstance(launch_after, StoredLaunch) and launch_after.phase == "aborted"
          else "refused"
        )
      )
      result = {
        "schedule_id": schedule_id,
        "status": status_text,
        "error": exc.payload() if isinstance(exc, AutonomousLaunchAdmissionRefused) else str(exc),
      }
      if isinstance(exc, (AutonomousLaunchAdmissionRefused, NamedRefusal)):
        result["error_status"] = exc.http_status
      try:
        persisted, claim_lost = _persist_outcome(
          event=occ_event,
          run_id=None,
          status_text=status_text,
          reason=(
            launch_after.abort_reason
            if isinstance(launch_after, StoredLaunch) and launch_after.phase == "aborted"
            else status_text
          ),
          error=str(exc),
          warning=warning,
        )
        if not persisted:
          result["result_persisted"] = False
          if claim_lost:
            result["claim_lost"] = True
      except ScheduleStoreUnreadableError:
        result["result_persisted"] = False
      return result

    run_id = str(start_payload.get("run_id") or start_payload.get("task_id") or "")
    result = {"schedule_id": schedule_id, "status": "started", "run_id": run_id}
    if admitted_exception_job_id is not None:
      result["exception_job_id"] = admitted_exception_job_id
    try:
      if isinstance(standing, Mapping) and admitted_exception_job_id is not None:
        store.record_lane_occurrence(
          schedule_id,
          due_at=due_at_iso,
          status="exception",
          now=effective_now,
          claim_id=claim_id,
          run_id=run_id,
          exception_job_id=admitted_exception_job_id,
        )
      persisted, claim_lost = _persist_outcome(
        event="launch_delivered",
        run_id=run_id,
        status_text="started",
        warning=warning,
      )
      if not persisted:
        result["result_persisted"] = False
        if claim_lost:
          result["claim_lost"] = True
    except ScheduleStoreUnreadableError:
      result["result_persisted"] = False
    return result


def _require_bearer_session(request: Request, auth: AuthManager) -> GatewaySession:
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  session = auth.verify_token(token)
  return session


def _normalize_channel(channel: str | None) -> str | None:
  if not isinstance(channel, str):
    return None
  normalized = channel.strip().lower()
  return normalized or None


def _is_web_session(session: GatewaySession) -> bool:
  return _normalize_channel(getattr(session, "channel", None)) == "web"


def _error_message(result: dict[str, Any], fallback: str) -> str:
  raw = result.get("message") or result.get("error") or fallback
  return str(raw)


def _backend_error_code(result: dict[str, Any]) -> str:
  raw = result.get("code")
  if isinstance(raw, str) and raw.strip():
    return raw.strip()
  return ""


def _require_backend_success(
  result: dict[str, Any],
  *,
  action: str,
  not_found_status: int = status.HTTP_400_BAD_REQUEST,
) -> dict[str, Any]:
  if not isinstance(result, dict):
    raise HTTPException(status_code=502, detail=f"{action} returned an invalid response")
  if str(result.get("status") or "").lower() in {"ok", "success"}:
    return result

  message = _error_message(result, f"{action} failed")
  if _backend_error_code(result) == "service_unavailable":
    raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=message)
  status_code = not_found_status if _backend_error_code(result) == "not_found" else status.HTTP_400_BAD_REQUEST
  raise HTTPException(status_code=status_code, detail=message)


def _optional_text(value: Any) -> str | None:
  if value is None:
    return None
  return str(value)


def _optional_int(value: Any) -> int | None:
  if value is None or isinstance(value, bool):
    return None
  try:
    return int(value)
  except (TypeError, ValueError):
    return None


def _as_string_list(value: Any) -> list[str]:
  if not isinstance(value, list):
    return []
  return [str(item) for item in value]


def _launchd_name(raw: dict[str, Any], *, label_prefix: str) -> str:
  if raw.get("name") is not None:
    return str(raw["name"])
  label = str(raw.get("label") or "")
  return label[len(label_prefix):] if label.startswith(label_prefix) else label


def _normalize_operator_schedule(
  raw: dict[str, Any], *, label_prefix: str = "",
) -> OperatorScheduleResponse:
  source = raw.get("source")
  if source == "launchd":
    return LaunchdScheduleResponse(
      source="launchd",
      name=_launchd_name(raw, label_prefix=label_prefix),
      label=str(raw.get("label") or ""),
      enabled=bool(raw.get("enabled")),
      schedule_description=str(raw.get("schedule_description") or ""),
      last_run_at=_optional_text(raw.get("last_run_at")),
      next_run_at=_optional_text(raw.get("next_run_at")),
      command=_as_string_list(raw.get("command")),
      working_directory=str(raw.get("working_directory") or ""),
      last_exit_status=_optional_int(raw.get("last_exit_status")),
      recent_log_lines=_as_string_list(raw.get("recent_log_lines")),
    )

  if source == "jobs-mcp":
    return JobsMcpScheduleResponse(
      source="jobs-mcp",
      name=str(raw.get("name") or ""),
      enabled=bool(raw.get("enabled")),
      schedule_description=str(raw.get("schedule_description") or ""),
      last_run_at=_optional_text(raw.get("last_run_at")),
      next_run_at=_optional_text(raw.get("next_run_at")),
      schedule_id=str(raw.get("schedule_id") or raw.get("name") or ""),
      job_type=str(raw.get("job_type") or ""),
      frequency=str(raw.get("frequency") or ""),
      time_of_day=_optional_text(raw.get("time_of_day")),
      day_of_week=_optional_int(raw.get("day_of_week")),
      day_of_month=_optional_int(raw.get("day_of_month")),
      params=dict(raw.get("params") or {}),
    )

  raise HTTPException(status_code=400, detail=f"Unsupported schedule source: {source!r}")


def _normalize_schedule(raw: dict[str, Any]) -> ScheduleResponse:
  if raw.get("kind") == "agent_run_schedule":
    return _project_schedule_for_web(raw)
  return _normalize_operator_schedule(raw)


async def _show_schedule(
  name: str, *, backend: OperatorScheduleBackend | None, source: ScheduleSource | None = None,
) -> OperatorScheduleResponse:
  if backend is None:
    raise HTTPException(status_code=404, detail=f"Schedule not found: {name}")
  result = await backend.scheduler.schedule_show(name, source=source)
  return _normalize_operator_schedule(
    _require_backend_success(result, action="schedule_show", not_found_status=status.HTTP_404_NOT_FOUND),
    label_prefix=backend.label_prefix,
  )


async def _show_jobs_schedule(
  name: str, *, backend: OperatorScheduleBackend | None,
) -> JobsMcpScheduleResponse:
  schedule = await _show_schedule(name, backend=backend, source="jobs-mcp")
  if not isinstance(schedule, JobsMcpScheduleResponse):
    raise HTTPException(status_code=400, detail=f"Schedule is not a jobs-mcp schedule: {name}")
  return schedule


async def _list_schedules(
  source: ScheduleSource | None, *, backend: OperatorScheduleBackend | None,
) -> list[ScheduleResponse]:
  if backend is None:
    return []
  result = await backend.scheduler.schedule_list(source=source)
  payload = _require_backend_success(result, action="schedule_list")
  schedules: list[ScheduleResponse] = []
  for raw in payload.get("schedules") or []:
    if not isinstance(raw, dict):
      continue
    schedules.append(_normalize_operator_schedule(raw, label_prefix=backend.label_prefix))
  return schedules


def _schedule_to_dict(schedule: ScheduleResponse | dict[str, Any]) -> dict[str, Any]:
  if isinstance(schedule, BaseModel):
    return schedule.model_dump(mode="json")
  return dict(schedule)


def _project_schedule_for_web(schedule: ScheduleResponse | dict[str, Any]) -> BrowserSafeScheduleResponse:
  raw = _schedule_to_dict(schedule)
  projected = {
    key: value
    for key, value in raw.items()
    if key in _WEB_SAFE_SCHEDULE_FIELDS and value is not None
  }
  source = raw.get("source")
  if source in {"launchd", "jobs-mcp"}:
    projected.setdefault("kind", "operator_schedule")
    projected["source"] = source
    projected["owned_by_current_user"] = False
    projected["editable"] = False
    projected["can_edit"] = False
    projected["can_delete"] = False
    projected["can_enable"] = False
    projected["can_disable"] = False
    projected["can_run_now"] = False
  return BrowserSafeScheduleResponse(**projected)


def build_schedules_router(
  *,
  auth: AuthManager,
  operator_schedule_backend: OperatorScheduleBackend | None = None,
  agent_schedule_store_for: Callable[[str], AgentRunScheduleStore] | None = None,
  agent_schedule_runner: AgentRunScheduleRunner | None = None,
  dispatch_scope_validator: Callable[[Any, dict[str, Any]], Any] | None = None,
  profile_names_provider: Callable[[], Iterable[str]] | None = None,
) -> APIRouter:
  router = APIRouter(prefix="/schedules")
  backend = operator_schedule_backend
  store_for = agent_schedule_store_for or schedule_store_for
  operator_global_description = (
    "Owner-only operator-global launchd and jobs-mcp schedule management."
  )

  def _can_access_operator_schedules(session: GatewaySession) -> bool:
    # Operator schedules are the deployment's host-wide launchd and jobs-mcp jobs,
    # shared by every user rather than stored per user. Only an owner control session
    # can see or change them (§3.6); chat-kind and non-owner sessions receive 404 to
    # hide that the schedule exists.
    return getattr(session, "kind", None) == "control" and require_exact_role(getattr(session, "role", None)) == "owner"

  def _operator_schedule_not_found(name: str) -> HTTPException:
    return HTTPException(
      status_code=status.HTTP_404_NOT_FOUND,
      detail=f"Schedule not found: {name}. GET /control/schedules lists the schedules this session can manage.",
    )

  async def _validated_agent_schedule_dispatch(
    dispatch: AgentRunScheduleDispatch,
    *,
    session: GatewaySession,
  ) -> AgentRunScheduleDispatch:
    """Store the scope the product validator canonicalizes.

    The validator owns its outcome: it returns a redacted scope (``None`` keeps
    the requested one) or raises its own ``HTTPException``.
    """
    if profile_names_provider is not None:
      known = frozenset(str(name) for name in profile_names_provider())
      if dispatch.profile.strip() not in known:
        raise HTTPException(
          status_code=422,
          detail=f"Unknown profile: {dispatch.profile!r}",
        )
    scope = dispatch.dispatch_scope
    if scope is None or dispatch_scope_validator is None:
      return dispatch
    validation_result = dispatch_scope_validator(session, scope.model_dump())
    if inspect.isawaitable(validation_result):
      validation_result = await validation_result
    if validation_result is None:
      return dispatch
    validated_scope = DispatchScope.model_validate(validation_result)
    return dispatch.model_copy(update={"dispatch_scope": validated_scope})

  @router.get(
    "",
    response_model=SchedulesListResponse,
    description=operator_global_description,
  )
  async def list_schedules(
    request: Request,
    source: ScheduleSource | None = Query(default=None),
  ) -> SchedulesListResponse:
    session = _require_bearer_session(request, auth)
    schedules = []
    if _can_access_operator_schedules(session):
      schedules = await _list_schedules(source, backend=backend)
    if source is None:
      owner_user_id = _schedule_owner_user_id(session)
      schedules.extend(
        _normalize_schedule(record)
        for record in store_for(owner_user_id).list_for_owner(owner_user_id)
      )
    if _is_web_session(session):
      return SchedulesListResponse(schedules=[_project_schedule_for_web(schedule) for schedule in schedules])
    return SchedulesListResponse(schedules=schedules)

  @router.get(
    "/{name}",
    response_model=ScheduleResponse,
    description=operator_global_description,
  )
  async def get_schedule(request: Request, name: str) -> ScheduleResponse:
    session = _require_bearer_session(request, auth)
    owner_user_id = _schedule_owner_user_id(session)
    owned_schedule = store_for(owner_user_id).get_for_owner(owner_user_id, name)
    if owned_schedule is not None:
      return _project_schedule_for_web(owned_schedule)
    if not _can_access_operator_schedules(session):
      raise _operator_schedule_not_found(name)
    schedule = await _show_schedule(name, backend=backend)
    return _project_schedule_for_web(schedule) if _is_web_session(session) else schedule

  @router.get(
    "/{name}/logs",
    response_model=ScheduleLogsResponse,
    description=f"{operator_global_description} Logs are available for launchd schedules only.",
  )
  async def get_schedule_logs(
    request: Request,
    name: str,
    lines: int = Query(default=50, ge=0),
  ) -> ScheduleLogsResponse:
    session = _require_bearer_session(request, auth)
    if not _can_access_operator_schedules(session):
      raise _operator_schedule_not_found(name)
    result = await _require_operator_backend(backend).scheduler.schedule_logs(name, lines=lines)
    payload = _require_backend_success(result, action="schedule_logs", not_found_status=status.HTTP_404_NOT_FOUND)
    return ScheduleLogsResponse(name=name, log_lines=_as_string_list(payload.get("lines")))

  @router.post(
    "",
    response_model=ScheduleEnvelopeResponse,
    status_code=status.HTTP_201_CREATED,
    description=operator_global_description,
  )
  async def create_schedule(request: Request, payload: CreateScheduleRequest) -> ScheduleEnvelopeResponse:
    session = _require_bearer_session(request, auth)
    if isinstance(payload, CreateAgentRunScheduleRequest):
      dispatch = await _validated_agent_schedule_dispatch(payload.dispatch, session=session)
      payload = payload.model_copy(update={"dispatch": dispatch})
      created = store_for(_schedule_owner_user_id(session)).create(payload, session)
      return ScheduleEnvelopeResponse(schedule=_project_schedule_for_web(created))

    if not _can_access_operator_schedules(session):
      raise _operator_schedule_not_found(payload.name)

    if isinstance(payload.params, dict):
      operator_ids = {
        value
        for value in (
          _schedule_owner_user_id(session),
          str(getattr(session, "user_id", "") or "").strip(),
          str(getattr(session, "raw_user_id", "") or "").strip(),
          str(getattr(session, "risk_user_id", "") or "").strip(),
        )
        if value and value != "0"
      }
      for target_key in (
        "user_id",
        "owner_user_id",
        "target_user_id",
        "recipient_user_id",
        "risk_user_id",
      ):
        raw_target = payload.params.get(target_key)
        target_str = str(raw_target).strip() if raw_target is not None else ""
        if target_str and target_str not in operator_ids:
          raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
              "error": "operator_schedule_pull_only_refused",
              "message": (
                "Operator schedules cannot target another user; portfolio analysis "
                "and trade ideas must be pull-based or user-created (ST.S8)."
              ),
            },
          )

    jobs = _require_operator_backend(backend).jobs
    result = await jobs.create_schedule(
      payload.name,
      payload.job_type,
      payload.frequency,
      time_of_day=payload.time_of_day,
      day_of_week=payload.day_of_week,
      day_of_month=payload.day_of_month,
      params=payload.params,
    )
    _require_backend_success(result, action="jobs-mcp create_schedule")
    schedule = await _show_jobs_schedule(payload.name, backend=backend)
    return ScheduleEnvelopeResponse(schedule=_project_schedule_for_web(schedule) if _is_web_session(session) else schedule)

  @router.patch(
    "/{name}",
    response_model=ScheduleEnvelopeResponse,
    description="User-scoped browser-safe agent-run schedule update.",
  )
  async def update_agent_run_schedule(
    request: Request,
    name: str,
    payload: UpdateAgentRunScheduleRequest,
  ) -> ScheduleEnvelopeResponse:
    session = _require_bearer_session(request, auth)
    owner_user_id = _schedule_owner_user_id(session)
    agent_store = store_for(owner_user_id)
    existing = agent_store.get_for_owner(owner_user_id, name)
    if existing is None:
      raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Schedule not found")
    if payload.dispatch is not None:
      dispatch = await _validated_agent_schedule_dispatch(payload.dispatch, session=session)
      payload = payload.model_copy(update={"dispatch": dispatch})
    updated = agent_store.update(
      owner_user_id,
      name,
      payload,
      updated_by=owner_user_id,
      live_role=require_exact_role(getattr(session, "role", None)),
    )
    return ScheduleEnvelopeResponse(schedule=_project_schedule_for_web(updated))

  @router.post(
    "/{name}/run-now",
    response_model=AutonomousDispatchResponse,
    description="Run a user-owned browser-safe agent-run schedule immediately without advancing cadence.",
  )
  async def run_agent_run_schedule_now(request: Request, name: str) -> AutonomousDispatchResponse:
    session = _require_bearer_session(request, auth)
    owner_user_id = _schedule_owner_user_id(session)
    record = store_for(owner_user_id).get_for_owner(owner_user_id, name)
    if record is None:
      raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Schedule not found")
    if agent_schedule_runner is None:
      raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Agent schedule runner unavailable")
    result = await agent_schedule_runner.fire_record_now(
      record,
      live_role=require_exact_role(getattr(session, "role", None)),
      parent=root_context(
        session,
        withheld_tools=frozenset(),
        research_file_id=None,
        selection_snapshot=(
          capture_selection_snapshot(agent_schedule_runner.autonomous_registry.selection_policy)
          if agent_schedule_runner.autonomous_registry.selection_policy is not None
          else None
        ),
        selection_provenance=default_root_provenance(
          agent_schedule_runner.autonomous_registry.selection_policy,
        ),
      ),
    )
    if result is None:
      raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Schedule run-now did not start")
    if result.get("status") != "started":
      error = result.get("error") or "Schedule run-now failed"
      status_code = result.get("error_status", status.HTTP_409_CONFLICT)
      raise HTTPException(status_code=status_code, detail=error)
    registry = agent_schedule_runner.autonomous_registry
    task = _autonomous_task_for_user(registry, str(result.get("run_id") or ""), owner_user_id)
    run = _autonomous_run_from_task(task, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(task, request.app.state),)
    return AutonomousDispatchResponse(
      run=run,
      task_id=task.task_id,
      run_id=task.control_run_id,
      log_path=str(task.log_path),
      started_at=int(task.started_at),
      cmd=list(task.cmd),
    )

  @router.put(
    "/{name}/enabled",
    response_model=ScheduleEnvelopeResponse,
    description=operator_global_description,
  )
  async def set_schedule_enabled(
    request: Request,
    name: str,
    payload: ScheduleEnabledRequest,
  ) -> ScheduleEnvelopeResponse:
    session = _require_bearer_session(request, auth)
    owner_user_id = _schedule_owner_user_id(session)
    agent_store = store_for(owner_user_id)
    owned_schedule = agent_store.get_for_owner(owner_user_id, name)
    if owned_schedule is not None:
      updated = agent_store.set_enabled(
        owner_user_id,
        name,
        enabled=payload.enabled,
        updated_by=owner_user_id,
        live_role=require_exact_role(getattr(session, "role", None)),
      )
      return ScheduleEnvelopeResponse(schedule=_project_schedule_for_web(updated))
    if not _can_access_operator_schedules(session):
      raise _operator_schedule_not_found(name)
    schedule = await _show_schedule(name, backend=backend)
    if isinstance(schedule, LaunchdScheduleResponse):
      result = (
        await _require_operator_backend(backend).scheduler.schedule_enable(name)
        if payload.enabled
        else await _require_operator_backend(backend).scheduler.schedule_disable(name)
      )
      _require_backend_success(result, action="schedule_enable" if payload.enabled else "schedule_disable")
      schedule = await _show_schedule(name, backend=backend, source="launchd")
      return ScheduleEnvelopeResponse(schedule=_project_schedule_for_web(schedule) if _is_web_session(session) else schedule)

    result = await _require_operator_backend(backend).jobs.update_schedule(schedule.schedule_id, enabled=payload.enabled)
    _require_backend_success(
      result,
      action="jobs-mcp update_schedule",
      not_found_status=status.HTTP_404_NOT_FOUND,
    )
    jobs_schedule = await _show_jobs_schedule(name, backend=backend)
    return ScheduleEnvelopeResponse(
      schedule=_project_schedule_for_web(jobs_schedule) if _is_web_session(session) else jobs_schedule,
    )

  @router.delete(
    "/{name}",
    response_model=ScheduleDeleteResponse,
    description=operator_global_description,
  )
  async def delete_schedule(request: Request, name: str) -> ScheduleDeleteResponse:
    session = _require_bearer_session(request, auth)
    owner_user_id = _schedule_owner_user_id(session)
    agent_store = store_for(owner_user_id)
    owned_schedule = agent_store.get_for_owner(owner_user_id, name)
    if owned_schedule is not None:
      deleted = agent_store.delete(owner_user_id, name)
      return ScheduleDeleteResponse(
        deleted=True,
        name=str(deleted.get("name") or name),
        source=_AGENT_RUN_SCHEDULE_BACKEND,
      )
    if not _can_access_operator_schedules(session):
      raise _operator_schedule_not_found(name)

    schedule = await _show_schedule(name, backend=backend)
    if isinstance(schedule, LaunchdScheduleResponse):
      result = await _require_operator_backend(backend).scheduler.schedule_delete(name, confirm=True)
      _require_backend_success(result, action="schedule_delete", not_found_status=status.HTTP_404_NOT_FOUND)
      return ScheduleDeleteResponse(deleted=True, name=schedule.name, source="launchd")

    result = await _require_operator_backend(backend).jobs.delete_schedule(schedule.schedule_id, dry_run=False)
    _require_backend_success(
      result,
      action="jobs-mcp delete_schedule",
      not_found_status=status.HTTP_404_NOT_FOUND,
    )
    return ScheduleDeleteResponse(deleted=True, name=schedule.name, source="jobs-mcp")

  return router


__all__ = [
  "AgentRunScheduleCadence",
  "AgentRunScheduleDispatch",
  "AgentRunScheduleRunner",
  "AgentRunScheduleStore",
  "BrowserSafeScheduleResponse",
  "CreateJobsMcpScheduleRequest",
  "CreateScheduleRequest",
  "JobsMcpScheduleResponse",
  "LaunchdScheduleResponse",
  "ScheduleDeleteResponse",
  "ScheduleEnvelopeResponse",
  "ScheduleLogsResponse",
  "ScheduleResponse",
  "SchedulesListResponse",
  "StandingLaneAuthorityBounds",
  "StandingLaneBriefTemplate",
  "StandingLaneConflictError",
  "StandingLaneEscalationRule",
  "StandingLaneNotFoundError",
  "StandingLaneQuietRule",
  "StandingLaneSpec",
  "build_schedules_router",
  "compute_standing_lane_occurrences",
]
