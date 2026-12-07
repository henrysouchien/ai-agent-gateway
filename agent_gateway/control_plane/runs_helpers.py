from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import time
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import quote

from fastapi import HTTPException, Request

from agent_workflow_contracts.input_requests import RequestedInputAdapter
from agent_workflow_contracts.ids import JobId, parse_job_id
from agent_workflow_contracts.models import DeclaredToolNotHeld, SelectionProvenance
from model_authority.selection import capture_selection_snapshot

from agent_gateway.admission import root_context, root_preset_layer
from agent_gateway.channel_profile_policy import require_profile_permitted_on_channel
from agent_gateway.autonomous_launch_envelope import (
  AUTONOMOUS_RUNTIME_SESSION_PURPOSE,
)
from agent_gateway.autonomous_runner import (
  AutonomousCancelUnsettledError,
  AutonomousRegistry,
  AutonomousTask,
)
from agent_gateway.launch_facts import LaunchFacts, context_with_refs
from agent_gateway.named_refusal import NamedRefusal
from agent_gateway.tool_availability import ToolAnswerPinError
from agent_gateway.autonomous_runner_state import (
  is_root_run_event,
  is_root_terminal_event,
)
from agent_gateway.completion_reads import read_chat_completion, read_workflow_completion
from agent_gateway.session import AuthManager, GatewaySession
from agent_gateway.session_recap import _verdict_summary_from_skill_result
from agent_gateway.skill_result_events import extract_last_failed_door_answer
from agent_gateway.single_user_policy import ApprovalSettings, pin_approval_settings, launching_for_owner
from agent_gateway.control_run_lifecycle import (
  CONTROL_ACTIVE_RUN_STATES,
  CONTROL_RUN_STATE_CLASSIFICATION,
  CONTROL_TERMINAL_RUN_STATES,
  canonical_control_run_state,
  coerce_control_run_state,
  is_autonomous_run_internal_messageable_state,
  is_control_run_active_state,
)
from .runs_models import (
  InputRequestResponse,
  AutonomousInputAnswer,
  AutonomousDispatchRequest,
  AutonomousDispatchResponse,
  AutonomousResultReference,
  AutonomousResumeRequest,
  AutonomousRunMessageRequest,
  AutonomousRunRecordPaths,
  AutonomousRunResponse,
  AutonomousRunState,
  AutonomousTerminalFailureCause,
  AutonomousTerminalReceipt,
  ChatContinuationRequest,
  ChatDispatchRequest,
  ChatDispatchResponse,
  ChatMessage,
  ChatRunResponse,
  ChatRunState,
  ControlRunDispatchRequest,
  DispatchScope,
  PendingApprovalResponse,
  PendingApprovalsClose,
  RunDispatchResponse,
  RunEnvelopeResponse,
  RunLogsResponse,
  RunMessageRequest,
  RunResponse,
  RunsListResponse,
  StagedProposalResponse,
  ToolResultSummaryResponse,
  VerdictSummaryResponse,
)

log = logging.getLogger(__name__)

__all__ = [
  "AutonomousDispatchRequest",
  "AutonomousDispatchResponse",
  "AutonomousResultReference",
  "AutonomousResumeRequest",
  "AutonomousRunMessageRequest",
  "AutonomousRunRecordPaths",
  "AutonomousRunResponse",
  "AutonomousRunState",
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
  "RunDispatchResponse",
  "RunEnvelopeResponse",
  "RunLogsResponse",
  "RunMessageRequest",
  "RunResponse",
  "RunsListResponse",
  "StagedProposalResponse",
  "VerdictSummaryResponse",
  "AutonomousRunNotFound",
  "AutonomousRunUnreadable",
  "InvalidJobId",
  "RunNotPausable",
  "autonomous_run_resumable",
  "cancel_autonomous_run",
  "dispatch_autonomous_run",
  "list_autonomous_runs",
  "pause_autonomous_run",
  "read_autonomous_run",
  "read_owned_autonomous_run",
  "resume_autonomous_run",
  "send_autonomous_operator_message",
]


_TERMINAL_RUN_STATES = set(CONTROL_TERMINAL_RUN_STATES)
_CONTROL_CHAT_TASK_PREFIX = "control_chat_turn:"


def _iso_from_unix(timestamp: int | float | None) -> str:
  try:
    value = float(timestamp if timestamp is not None else 0)
  except (TypeError, ValueError):
    value = 0
  return datetime.fromtimestamp(value, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _require_bearer_session(request: Request, auth: AuthManager) -> GatewaySession:
  token = AuthManager.get_bearer_token(request.headers.get("Authorization"))
  return auth.verify_token(token)


def _session_owner_user_id(session: GatewaySession) -> str:
  owner_user_id = getattr(session, "owner_user_id", None)
  if isinstance(owner_user_id, str) and owner_user_id.strip():
    return owner_user_id.strip()
  risk_user_id = int(getattr(session, "risk_user_id", 0) or 0)
  if risk_user_id > 0:
    return str(risk_user_id)
  return str(session.user_id)


def _record_owner_user_id(record: AutonomousTask) -> str:
  owner_user_id = getattr(record, "owner_user_id", None)
  if isinstance(owner_user_id, str) and owner_user_id.strip():
    return owner_user_id.strip()
  return ""


def _positive_risk_user_id(value: Any) -> int | None:
  try:
    risk_user_id = int(value or 0)
  except (TypeError, ValueError):
    return None
  return risk_user_id if risk_user_id > 0 else None


def _identity_aliases(raw_aliases: Any, owner_user_id: str) -> list[str]:
  aliases = [owner_user_id]
  if isinstance(raw_aliases, (list, tuple)):
    for alias in raw_aliases:
      normalized = str(alias).strip()
      if normalized and normalized not in aliases:
        aliases.append(normalized)
  return aliases


def _session_matches_owner(session: GatewaySession, owner_user_id: str) -> bool:
  return _session_owner_user_id(session) == owner_user_id


def _state_from_session(session: GatewaySession, events: list[dict[str, Any]]) -> ChatRunState:
  if any(pending.get("status") == "approval_pending" for pending in session.pending_tools.values()):
    return "approval_pending"
  if session.turn_phase() != "idle":
    return "running"
  for event in reversed(events):
    if is_root_run_event(event) and event.get("type") == "run_state_changed":
      state = coerce_control_run_state(event.get("state"))
      if state is not None:
        return state

  for event in events:
    if not is_root_terminal_event(event):
      continue
    event_type = event.get("type")
    if event_type != "stream_complete":
      return "failed"
    disposition = event.get("terminal_disposition")
    if disposition == "completed":
      return "completed"
    if disposition == "interrupted":
      return "interrupted"
    if disposition == "awaiting_approval":
      # A parked turn leaves the logical job open for durable continuation, so
      # its run state is the existing approval_pending, not a failure.  The
      # transient pending_tools entry is gone once the turn has parked; the
      # root terminal event is the durable record of the wait.
      return "approval_pending"
    return "failed"
  return "starting"


def _ended_at_from_events(events: list[dict[str, Any]]) -> str | None:
  for event in reversed(events):
    if not is_root_run_event(event) or event.get("type") != "run_state_changed":
      continue
    state = coerce_control_run_state(event.get("state"))
    if state not in CONTROL_TERMINAL_RUN_STATES:
      continue
    return _iso_from_unix(event.get("ts"))
  return None


def _skill_run_ids(events: list[dict[str, Any]]) -> list[str]:
  seen: set[str] = set()
  ordered: list[str] = []
  for event in events:
    raw = event.get("skill_run_id")
    if not isinstance(raw, str) or raw in seen:
      continue
    seen.add(raw)
    ordered.append(raw)
  return ordered


def _autonomous_result_refs(events: list[dict[str, Any]]) -> list[AutonomousResultReference]:
  seen: set[tuple[str, str, str | None]] = set()
  refs: list[AutonomousResultReference] = []

  def add(kind: str, ref: Any, *, skill_run_id: str | None) -> None:
    if not isinstance(ref, str) or not ref.strip():
      return
    normalized_ref = ref.strip()
    key = (kind, normalized_ref, skill_run_id)
    if key in seen:
      return
    seen.add(key)
    refs.append(
      AutonomousResultReference(
        kind=kind,  # type: ignore[arg-type]
        ref=normalized_ref,
        skill_run_id=skill_run_id,
      )
    )

  for event in events:
    if event.get("type") != "skill_result_captured":
      continue
    raw_skill_run_id = event.get("skill_run_id")
    skill_run_id = (
      raw_skill_run_id.strip()
      if isinstance(raw_skill_run_id, str) and raw_skill_run_id.strip()
      else None
    )
    if skill_run_id is not None:
      add("skill_run", skill_run_id, skill_run_id=skill_run_id)
    artifact_refs = event.get("artifact_refs")
    if isinstance(artifact_refs, list):
      for artifact_ref in artifact_refs:
        add("artifact", artifact_ref, skill_run_id=skill_run_id)
    proposal_ids = event.get("proposal_ids")
    if isinstance(proposal_ids, list):
      for proposal_id in proposal_ids:
        add("proposal", proposal_id, skill_run_id=skill_run_id)
    add("output_memory", event.get("output_memory_file"), skill_run_id=skill_run_id)
  return refs


def _nonempty_str(value: Any) -> str | None:
  return value.strip() if type(value) is str and value.strip() else None


def _structured_next_call(value: Any) -> dict[str, Any] | str | None:
  if isinstance(value, dict):
    return dict(value)
  if type(value) is str and value.strip():
    return value.strip()
  return None


def _failure_cause_from_fms_item(item: dict[str, Any]) -> AutonomousTerminalFailureCause | None:
  nested = item.get("error")
  if isinstance(nested, dict):
    data = nested.get("data")
    code = _nonempty_str(nested.get("code")) or _nonempty_str(nested.get("error_type"))
    invariant = (
      _nonempty_str(data.get("invariant"))
      if isinstance(data, dict)
      else None
    ) or _nonempty_str(nested.get("invariant"))
    message = _nonempty_str(nested.get("message"))
    next_call = (
      _structured_next_call(data.get("next_call"))
      if isinstance(data, dict) and "next_call" in data
      else _structured_next_call(nested.get("next_call"))
    )
    tool_name = _nonempty_str(item.get("tool_name"))
    if any(val is not None for val in (code, invariant, next_call)):
      return AutonomousTerminalFailureCause(
        tool_name=tool_name,
        code=code,
        invariant=invariant,
        message=message,
        next_call=next_call,
      )
  if item.get("status") in {"error", "blocked"} or item.get("invariant") is not None or item.get("next_call") is not None:
    code = _nonempty_str(item.get("error_type")) or _nonempty_str(item.get("code"))
    invariant = _nonempty_str(item.get("invariant"))
    message = _nonempty_str(item.get("message")) or _nonempty_str(item.get("error"))
    next_call = _structured_next_call(item.get("next_call"))
    tool_name = _nonempty_str(item.get("tool_name"))
    if any(val is not None for val in (code, invariant, next_call)):
      return AutonomousTerminalFailureCause(
        tool_name=tool_name,
        code=code,
        invariant=invariant,
        message=message,
        next_call=next_call,
      )
  return None


def _autonomous_failure_cause(
  events: list[dict[str, Any]],
) -> AutonomousTerminalFailureCause | None:
  for event in reversed(events):
    if event.get("type") != "skill_result_captured":
      continue
    fms_results = event.get("fms_results")
    if isinstance(fms_results, list):
      for item in reversed(fms_results):
        if isinstance(item, dict):
          cause = _failure_cause_from_fms_item(item)
          if cause is not None:
            return cause
    failed_door = event.get("last_failed_door_answer")
    if isinstance(failed_door, dict):
      tool_name = _nonempty_str(failed_door.get("tool_name"))
      code = _nonempty_str(failed_door.get("code"))
      invariant = _nonempty_str(failed_door.get("invariant"))
      message = _nonempty_str(failed_door.get("message"))
      next_call = _structured_next_call(failed_door.get("next_call"))
      if any(val is not None for val in (code, invariant, next_call)):
        return AutonomousTerminalFailureCause(
          tool_name=tool_name,
          code=code,
          invariant=invariant,
          message=message,
          next_call=next_call,
        )
  fallback_door = extract_last_failed_door_answer(events)
  if isinstance(fallback_door, dict):
    tool_name = _nonempty_str(fallback_door.get("tool_name"))
    code = _nonempty_str(fallback_door.get("code"))
    next_call = _structured_next_call(fallback_door.get("next_call"))
    if any(val is not None for val in (code, next_call)):
      return AutonomousTerminalFailureCause(
        tool_name=tool_name,
        code=code,
        next_call=next_call,
      )
  return None


def _autonomous_terminal_receipt(
  record: AutonomousTask,
  *,
  state: AutonomousRunState,
  events: list[dict[str, Any]],
) -> AutonomousTerminalReceipt | None:
  if state not in CONTROL_TERMINAL_RUN_STATES or record.completed_at is None:
    return None
  raw_error = record.error
  failure_cause = (
    _autonomous_failure_cause(events)
    if state in {"failed", "interrupted"}
    else None
  )
  return AutonomousTerminalReceipt(
    run_id=record.control_run_id,
    disposition=state,  # type: ignore[arg-type]
    exit_code=record.exit_code,
    error=str(raw_error) if raw_error is not None else None,
    failure_cause=failure_cause,
    terminal_reason=getattr(record, "terminal_reason", None),
    completed_at=_iso_from_unix(record.completed_at),
    log_ref=f"/control/runs/{quote(record.control_run_id, safe='')}/logs",
    result_refs=_autonomous_result_refs(events),
  )


def _current_verdict(events: list[dict[str, Any]]) -> VerdictSummaryResponse | None:
  for event in reversed(events):
    if event.get("type") != "skill_result_captured":
      continue
    skill_run_id = event.get("skill_run_id")
    if not isinstance(skill_run_id, str):
      continue
    verdict = _verdict_summary_from_skill_result(event)
    if verdict is None:
      continue
    return VerdictSummaryResponse(
      verdict_token=verdict["verdict_token"],
      confidence=verdict["confidence"],
      one_line_summary=str(verdict.get("one_line_summary") or ""),
      skill_run_id=skill_run_id,
    )
  return None


def _bounded_summary_text(value: Any, *, limit: int = 1000) -> str | None:
  if not isinstance(value, str) or not value.strip():
    return None
  normalized = value.strip()
  return normalized if len(normalized) <= limit else normalized[:limit] + "...<truncated>"


def _verdict_token(value: Any) -> str | None:
  if isinstance(value, dict):
    value = value.get("verdict") or value.get("verdict_token")
  return _bounded_summary_text(value, limit=128)


def _stage_receipt_status(
  result: dict[str, Any],
  *,
  readback: dict[str, Any],
  typed_outputs: dict[str, Any],
) -> str | None:
  raw_business_model_receipt = typed_outputs.get("business_model_stage_receipt")
  business_model_receipt = (
    raw_business_model_receipt
    if isinstance(raw_business_model_receipt, dict)
    else {}
  )
  raw_readback_receipt = readback.get("stage_receipt")
  readback_receipt = (
    raw_readback_receipt
    if isinstance(raw_readback_receipt, dict)
    else {}
  )
  raw_result_receipt = result.get("receipt")
  result_receipt = (
    raw_result_receipt
    if isinstance(raw_result_receipt, dict)
    else {}
  )
  raw_persisted_receipt = result_receipt.get("stage_receipt")
  persisted_receipt = (
    raw_persisted_receipt
    if isinstance(raw_persisted_receipt, dict)
    else {}
  )
  candidates = [
    status
    for status in (
      _bounded_summary_text(business_model_receipt.get("status"), limit=128),
      _bounded_summary_text(readback.get("stage_receipt_status"), limit=128),
      _bounded_summary_text(readback_receipt.get("status"), limit=128),
      _bounded_summary_text(persisted_receipt.get("status"), limit=128),
    )
    if status is not None
  ]
  # A projected receipt must not hide disagreement between deterministic
  # readback and the persisted receipt. Returning no status makes stage
  # validation fail closed on the control-plane summary.
  if len(set(candidates)) > 1:
    return None
  return candidates[0] if candidates else None


def _latest_tool_result(events: list[dict[str, Any]]) -> ToolResultSummaryResponse | None:
  for event in reversed(events):
    if event.get("type") != "tool_call_complete":
      continue
    tool_call_id = _bounded_summary_text(event.get("tool_call_id"), limit=256)
    tool_name = _bounded_summary_text(event.get("tool_name"), limit=256)
    if tool_call_id is None or tool_name is None:
      continue
    raw_result = event.get("result")
    result = raw_result if isinstance(raw_result, dict) else {}
    raw_result_error = result.get("error")
    result_error = raw_result_error if isinstance(raw_result_error, dict) else None
    raw_event_error = event.get("error")
    event_error = raw_event_error if isinstance(raw_event_error, dict) else None
    raw_semantic_error = event.get("semantic_error")
    semantic_error = raw_semantic_error if isinstance(raw_semantic_error, dict) else None
    error = result_error or event_error or semantic_error
    status = _bounded_summary_text(result.get("status"), limit=128)
    succeeded = not bool(event.get("is_error"))
    raw_verdict_echo = result.get("verdict_echo")
    verdict_echo = raw_verdict_echo if isinstance(raw_verdict_echo, dict) else {}
    raw_readback = result.get("readback")
    readback = raw_readback if isinstance(raw_readback, dict) else {}
    raw_readback_verdict = readback.get("verdict")
    readback_verdict = (
      raw_readback_verdict
      if isinstance(raw_readback_verdict, dict)
      else {}
    )
    raw_typed_outputs = readback.get("typed_outputs")
    typed_outputs = raw_typed_outputs if isinstance(raw_typed_outputs, dict) else {}
    verdict = next(
      (
        token
        for token in (
          _verdict_token(result.get("verdict")),
          _verdict_token(verdict_echo),
          _verdict_token(readback_verdict),
        )
        if token is not None
      ),
      None,
    )
    return ToolResultSummaryResponse(
      tool_call_id=tool_call_id,
      tool_name=tool_name,
      status=status,
      succeeded=succeeded,
      subcommand=_bounded_summary_text(result.get("subcommand"), limit=128),
      gate_code=_bounded_summary_text(result.get("gate_code"), limit=128),
      artifact_ref=_bounded_summary_text(result.get("artifact_ref"), limit=1000),
      proposal_id=_bounded_summary_text(result.get("proposal_id"), limit=256),
      verdict=verdict,
      stage_receipt_status=_stage_receipt_status(
        result,
        readback=readback,
        typed_outputs=typed_outputs,
      ),
      error_code=(
        _bounded_summary_text(error.get("type") or error.get("code"), limit=128)
        if error is not None
        else None
      ),
      error_message=(
        _bounded_summary_text(error.get("message"), limit=1000)
        if error is not None
        else None
      ),
      error_recoverable=(
        error.get("recoverable")
        if error is not None and isinstance(error.get("recoverable"), bool)
        else None
      ),
    )
  return None


def _staged_proposals(events: list[dict[str, Any]]) -> list[StagedProposalResponse]:
  staged: dict[str, StagedProposalResponse] = {}
  applied: set[str] = set()
  for event in events:
    if event.get("type") != "skill_result_captured":
      continue
    skill_run_id = event.get("skill_run_id")
    fms_results = event.get("fms_results")
    if not isinstance(fms_results, list):
      continue
    for result in fms_results:
      if not isinstance(result, dict):
        continue
      proposal_id = result.get("proposal_id")
      if not isinstance(proposal_id, str) or not proposal_id:
        continue
      status = str(result.get("status") or "")
      if status == "applied":
        applied.add(proposal_id)
        continue
      if status != "staged":
        continue
      raw_expires = result.get("expires_at")
      expires_at_iso: str | None = None
      if isinstance(raw_expires, (int, float)) and not isinstance(raw_expires, bool):
        try:
          if math.isfinite(raw_expires):
            expires_at_iso = _iso_from_unix(raw_expires)
        except (OverflowError, OSError, ValueError):
          expires_at_iso = None
      readback = result.get("readback")
      raw_research_file_id = readback.get("research_file_id") if isinstance(readback, dict) else None
      research_file_id: int | None = (
        int(raw_research_file_id)
        if isinstance(raw_research_file_id, int)
        and not isinstance(raw_research_file_id, bool)
        else None
      )
      subcommand = result.get("subcommand")
      ticker = result.get("ticker")
      staged[proposal_id] = StagedProposalResponse(
        proposal_id=proposal_id,
        status=status,
        expires_at=expires_at_iso,
        subcommand=str(subcommand) if subcommand else None,
        ticker=str(ticker) if ticker else None,
        research_file_id=research_file_id,
        skill_run_id=skill_run_id if isinstance(skill_run_id, str) else None,
      )
  return [proposal for proposal_id, proposal in staged.items() if proposal_id not in applied]


def _coerce_cost_usd(value: Any) -> float | None:
  if value is None:
    return None
  try:
    cost = float(value)
  except (TypeError, ValueError):
    return None
  return cost if cost >= 0 and cost < float("inf") else None


def _usage_cost_usd(usage: Any) -> float | None:
  if not isinstance(usage, dict):
    return None
  for key in ("cost_usd", "total_cost_usd", "estimated_cost_usd", "estimated_cost"):
    cost = _coerce_cost_usd(usage.get(key))
    if cost is not None:
      return cost
  return None


def _events_cost_usd(events: list[dict[str, Any]]) -> float | None:
  stream_total = 0.0
  has_stream_cost = False
  partial_skill_total = 0.0
  has_partial_skill_cost = False
  partial_turn_total = 0.0
  has_partial_turn_cost = False

  for event in events:
    event_type = event.get("type")
    if event_type == "stream_complete":
      cost = _usage_cost_usd(event.get("usage"))
      if cost is not None:
        stream_total += cost
        has_stream_cost = True
        partial_skill_total = 0.0
        has_partial_skill_cost = False
        partial_turn_total = 0.0
        has_partial_turn_cost = False
    elif event_type == "skill_result_captured":
      cost = _coerce_cost_usd(event.get("cost_usd"))
      if cost is not None:
        partial_skill_total += cost
        has_partial_skill_cost = True
    elif event_type == "turn_complete":
      cost = _usage_cost_usd(event.get("usage"))
      if cost is not None:
        partial_turn_total += cost
        has_partial_turn_cost = True

  if has_stream_cost:
    partial_total = partial_skill_total if has_partial_skill_cost else partial_turn_total
    return round(stream_total + partial_total, 6)
  if has_partial_skill_cost:
    return round(partial_skill_total, 6)
  if has_partial_turn_cost:
    return round(partial_turn_total, 6)
  return None


def _autonomous_state(state: str) -> AutonomousRunState:
  return canonical_control_run_state(state)


def _pending_approval(session: GatewaySession) -> PendingApprovalResponse | None:
  for approval_id, pending in sorted(session.pending_tools.items()):
    # An ask is listed only by its own ids: an entry naming no provider call, or not
    # the ask it is keyed under, is no ask a vote can reach (the vote door 404s it).
    tool_call_id = pending.get("tool_call_id")
    if (
      pending.get("status") != "approval_pending"
      or pending.get("approval_id") != approval_id
      or not isinstance(tool_call_id, str)
      or not tool_call_id
    ):
      continue
    return PendingApprovalResponse(
      pending_id=tool_call_id,
      approval_id=approval_id,
      tool_name=str(pending.get("tool_name") or ""),
      tool_input=dict(pending.get("tool_input") or {}),
      planned_change=(
        dict(pending["planned_change"])
        if isinstance(pending.get("planned_change"), dict)
        else None
      ),
      resolved_qualifier=(
        str(pending["resolved_qualifier"]) if pending.get("resolved_qualifier") is not None else None
      ),
      reason=str(pending["reason"]) if pending.get("reason") is not None else None,
      allow_persistent_approval=bool(pending.get("allow_persistent_approval", False)),
      requested_at=_iso_from_unix(pending.get("requested_at")),
    )
  return None

def _dispatch_scope_response(
  dispatch_scope: dict[str, Any] | None,
) -> DispatchScope | None:
  if dispatch_scope is None:
    return None
  return DispatchScope.model_validate(dispatch_scope)


def _chat_run_from_session(session: GatewaySession) -> ChatRunResponse:
  events = session.event_history.snapshot()
  state = _state_from_session(session, events)
  owner_user_id = _session_owner_user_id(session)
  return ChatRunResponse(
    kind="chat",
    run_id=session.session_id,
    session_id=session.session_id,
    agent="hank",
    channel=session.channel or "web",
    user_id=owner_user_id,
    owner_user_id=owner_user_id,
    raw_user_id=getattr(session, "raw_user_id", None) or session.user_id,
    user_slug=getattr(session, "user_slug", None),
    risk_user_id=_positive_risk_user_id(getattr(session, "risk_user_id", None)),
    user_email=session.user_email,
    user_aliases=_identity_aliases(getattr(session, "user_aliases", None), owner_user_id),
    identity_status=getattr(session, "identity_status", None),
    state=state,
    started_at=_iso_from_unix(session.created_at),
    ended_at=_ended_at_from_events(events) if state in _TERMINAL_RUN_STATES else None,
    cost_usd=_events_cost_usd(events),
    initial_message=session.initial_message,
    skill_run_ids=_skill_run_ids(events),
    current_verdict=_current_verdict(events),
    pending_approval=_pending_approval(session),
    latest_tool_result=_latest_tool_result(events),
    dispatch_scope=_dispatch_scope_response(session.dispatch_scope),
    completion=read_chat_completion(session),
  )


def _chat_session_has_run_activity(session: GatewaySession) -> bool:
  if session.initial_message.strip():
    return True
  if len(session.event_history) > 0:
    return True
  if session.turn_phase() != "idle" or session.replayable_turn() is not None:
    return True
  if session.pending_tools:
    return True
  return any(str(task_key).startswith(_CONTROL_CHAT_TASK_PREFIX) for task_key in session.control_chat_tasks)


def _autonomous_events(record: AutonomousTask) -> list[dict[str, Any]]:
  return list(record.event_lines or [])


def _autonomous_has_pending_approval(events: list[dict[str, Any]]) -> bool:
  requested: set[str] = set()
  decided: set[str] = set()
  for event in events:
    tool_call_id = event.get("tool_call_id")
    if not isinstance(tool_call_id, str) or not tool_call_id:
      continue
    if event.get("type") == "tool_approval_request":
      requested.add(tool_call_id)
    elif event.get("type") == "tool_approval_decided":
      decided.add(tool_call_id)
  return bool(requested - decided)


def autonomous_run_resumable(record: AutonomousTask) -> bool:
  """Whether the owner can continue this run in a successor once it stops.

  A named skill admitted with skill resume, under a capability bind; a
  task-mode run is not. Pause is offered only where this holds, because a
  paused run continues only through the owner's resume.
  """
  return (
    record.capability_bind is not None
    and record.mode == "skill"
    and bool(record.skill)
    and record.skill_resume_allowed
  )


def _autonomous_task_resumable(record: AutonomousTask) -> bool:
  """Resumable now: the owner can resume it and its public state is resumable."""
  return (
    autonomous_run_resumable(record)
    and CONTROL_RUN_STATE_CLASSIFICATION[_autonomous_state(record.state)]["resumable"]
  )


def _autonomous_task_messageable(
  record: AutonomousTask,
  *,
  state: AutonomousRunState,
  events: list[dict[str, Any]],
) -> bool:
  if not is_control_run_active_state(state):
    return False
  if not is_autonomous_run_internal_messageable_state(record.state):
    return False
  if record.operator_inbox_path is None:
    return False
  if record.proc is not None and record.proc.returncode is not None:
    return False
  return not any(
    is_root_terminal_event(event) and event.get("type") == "stream_complete"
    for event in events
  )


async def _autonomous_pending_approval_refs(
  record: AutonomousTask,
  app_state: Any,
) -> list[dict[str, Any]] | None:
  """The run's undecided asks, as the approval store's rows hold them.

  The approval store's rows are the truth (`list_pending_requests_for_run`),
  queried by user, request, run and session: a cancel denies the row without a
  decision event, and a run rehydrated onto a new placement root has no local
  event log. ``None`` is unknown: no approval store, or one that did not answer,
  which the read names in ``unknown`` instead of failing the run read, list or a
  dispatch whose launch already happened.
  """
  store = getattr(app_state, "gateway_approval_store", None)
  if store is None:
    return None
  owner_user_id = _record_owner_user_id(record)
  try:
    rows = await store.list_pending_requests_for_run(
      user_id=owner_user_id,
      request_id=record.control_run_id,
      run_id=record.control_run_id,
      session_id=record.session_id,
    )
  except Exception:
    log.warning(
      "Approval store read failed for autonomous run %s; pending approvals unknown",
      record.control_run_id,
      exc_info=True,
    )
    return None
  return [
    {"tool_call_id": row.tool_call_id, "approval_id": row.approval_id}
    for row in rows
    if row is not None
    and row.state == "pending_user"
    and row.request_id == record.control_run_id
  ]


def _declared_tools_not_held(record: AutonomousTask) -> list[DeclaredToolNotHeld]:
  """The entries the admitted grant recorded. Absence is none."""

  wire = record.admitted_context
  if wire is None:
    return []
  return list(wire.declared_tools_not_held)


def _consumed_operator_message_ids(events: list[dict[str, Any]]) -> list[str]:
  seen: set[str] = set()
  out: list[str] = []
  for event in events:
    if event.get("type") != "user_message":
      continue
    raw = event.get("operator_messages")
    if not isinstance(raw, list):
      continue
    for entry in raw:
      if not isinstance(entry, dict):
        continue
      mid = entry.get("message_id")
      if mid is None:
        continue
      if not isinstance(mid, str):
        raise ValueError("operator message_id must be a string")
      if mid not in seen:
        seen.add(mid)
        out.append(mid)
  return out


def _input_requests(record: AutonomousTask, registry: AutonomousRegistry) -> list[InputRequestResponse]:
  if record.job_id is None:
    return []

  from ..autonomous_run_store import InputRequestReadRefused
  try:
    rows = registry._run_store.input_requests_for_chain(record.control_run_id, registry.input_request_parent)
    return [InputRequestResponse(
      decision_id=row["decision_id"], tool_call_id=row["tool_call_id"],
      control_run_id=row["control_run_id"], request=RequestedInputAdapter.validate_json(row["request_json"]),
      requested_at=_iso_from_unix(row["requested_at"]),
      delivered=row["delivered_at"] is not None,
      state=("acknowledged" if row["acknowledged_at"] is not None else
             "withdrawn" if row["withdrawn_at"] is not None or row["outcome"] is not None else
             "delivered" if row["delivered_at"] is not None else "pending"),
      answer_digest=row["answer_digest"],
      acknowledged_at=_iso_from_unix(row["acknowledged_at"]) if row["acknowledged_at"] is not None else None,
    ) for row in rows]
  except (ValueError, TypeError, KeyError) as exc:
    raise InputRequestReadRefused(record.control_run_id) from exc


def _autonomous_run_from_task(
  record: AutonomousTask,
  *,
  registry: AutonomousRegistry,
  pending_approval_refs: list[dict[str, Any]] | None,
  pending_approvals_close: PendingApprovalsClose | None = None,
) -> AutonomousRunResponse:
  events = _autonomous_events(record)
  resumed_as = list(record.resumed_as)
  state = _autonomous_state(record.state)
  if state in CONTROL_ACTIVE_RUN_STATES and _autonomous_has_pending_approval(events):
    state = "approval_pending"
  owner_user_id = _record_owner_user_id(record)
  terminal_receipt = _autonomous_terminal_receipt(record, state=state, events=events)
  messageable = _autonomous_task_messageable(record, state=state, events=events)
  from ..autonomous_run_store import InputRequestReadRefused
  input_requests_status: Literal["ok", "unreadable"] = "ok"
  try:
    input_requests = _input_requests(record, registry)
  except InputRequestReadRefused:
    input_requests = []
    input_requests_status = "unreadable"
  return AutonomousRunResponse(
    input_requests=input_requests,
    input_requests_status=input_requests_status,
    kind="autonomous",
    run_id=record.control_run_id,
    task_id=record.task_id,
    agent="hank",
    profile=record.profile,
    mode=record.mode,
    skill=record.skill,
    task=record.task,
    ticker=record.ticker,
    channel=record.channel or "web",
    user_id=owner_user_id,
    owner_user_id=owner_user_id,
    raw_user_id=record.raw_user_id or record.user_id,
    user_slug=record.user_slug,
    risk_user_id=_positive_risk_user_id(record.risk_user_id),
    user_email=record.user_email,
    user_aliases=_identity_aliases(record.user_aliases, owner_user_id),
    identity_status=record.identity_status,
    state=state,
    exit_code=record.exit_code,
    pending_approvals_close=pending_approvals_close,
    error=record.error,
    terminal_receipt=terminal_receipt,
    completion=read_workflow_completion(
      record,
      terminal_receipt=terminal_receipt.model_dump(mode="json") if terminal_receipt is not None else None,
      pending_approval_refs=pending_approval_refs,
    ),
    record_paths=AutonomousRunRecordPaths(
      log=str(record.log_path),
      events=str(record.events_path) if record.events_path else None,
      tool_result_spill=(
        str(record.tool_result_spill_dir) if record.tool_result_spill_dir else None
      ),
    ),
    messageable=messageable,
    started_at=_iso_from_unix(record.started_at),
    ended_at=_iso_from_unix(record.completed_at) if record.completed_at is not None else None,
    cost_usd=_events_cost_usd(events),
    skill_run_ids=_skill_run_ids(events),
    current_verdict=_current_verdict(events),
    staged_proposals=_staged_proposals(events),
    resumable=_autonomous_task_resumable(record),
    # Pause rides the operator inbox the live child tails, as messages do.
    pausable=messageable and autonomous_run_resumable(record),
    pause_requested=(
      record.pause_requested_at_ns is not None
      and state in {"running", "approval_pending", "paused"}
    ),
    resumed_from=record.resumed_from,
    resumed_as=resumed_as,
    latest_resume_run_id=resumed_as[-1] if resumed_as else None,
    dispatch_scope=_dispatch_scope_response(record.dispatch_scope),
    schedule_id=record.schedule_id,
    schedule_name=record.schedule_name,
    declared_tools_not_held=_declared_tools_not_held(record),
    consumed_operator_message_ids=_consumed_operator_message_ids(events),
  )


def _interactive_chat_session(
  auth: AuthManager,
  run_id: str,
  *,
  require_run_activity: bool,
) -> GatewaySession | None:
  """Resolve only user-facing chat runs, never auth-only runtime sessions."""

  session = auth.session_store.get_session(run_id)
  if (
    session is None
    or session.kind != "chat"
    or session.purpose == AUTONOMOUS_RUNTIME_SESSION_PURPOSE
    or (
      require_run_activity
      and not _chat_session_has_run_activity(session)
    )
  ):
    return None
  return session


def _interactive_chat_session_for_user(
  auth: AuthManager,
  run_id: str,
  user_id: str,
  *,
  require_run_activity: bool,
) -> GatewaySession | None:
  session = _interactive_chat_session(
    auth,
    run_id,
    require_run_activity=require_run_activity,
  )
  if session is None or not _session_matches_owner(session, user_id):
    return None
  return session


def _message_delivery_target(
  auth: AuthManager,
  registry: AutonomousRegistry | None,
  run_id: str,
  user_id: str,
) -> GatewaySession | AutonomousTask:
  """Resolve the sole control-run owner for operator message delivery.

  Chat sessions authenticate by session id rather than owner match, so only the
  autonomous side carries a tenancy filter. Filtering after the collision check
  keeps a foreign-owned task that collides with a chat session a real collision,
  and refusing here rather than at delivery keeps another operator's run as
  opaque as a run id that was never issued.
  """

  chat_session = _interactive_chat_session(
    auth,
    run_id,
    require_run_activity=True,
  )
  autonomous_task = (
    registry._find_by_control_run_id(run_id)
    if registry is not None
    else None
  )
  if chat_session is not None and autonomous_task is not None:
    raise RuntimeError(
      "control run id is owned by both chat and autonomous delivery targets"
    )
  if chat_session is not None:
    return chat_session
  if autonomous_task is not None and _record_owner_user_id(autonomous_task) == user_id:
    return autonomous_task
  raise HTTPException(status_code=404, detail="Run not found")


def _chat_session_for_user(auth: AuthManager, run_id: str, user_id: str) -> GatewaySession:
  session = _interactive_chat_session_for_user(
    auth,
    run_id,
    user_id,
    require_run_activity=True,
  )
  if session is None:
    raise HTTPException(status_code=404, detail="Run not found")
  return session


def _require_autonomous_registry(registry: AutonomousRegistry | None) -> AutonomousRegistry:
  if registry is None:
    raise HTTPException(status_code=503, detail="Autonomous registry unavailable")
  return registry


def _owned_autonomous_run(
  registry: AutonomousRegistry,
  control_run_id: str,
  owner_user_id: str,
) -> AutonomousTask:
  """The run this owner may see. Absent and other-owner are the same fact.

  A row of this owner's run that the registry declined to register is not absent:
  ``AutonomousRunUnreadable`` (an ``AutonomousRunNotFound``) names why it cannot be read.
  """
  record = registry.run_for_owner(control_run_id, owner_user_id)
  if record is None:
    declined = registry.declined_run_for_owner(control_run_id, owner_user_id)
    if declined is not None:
      raise AutonomousRunUnreadable(control_run_id, declined.reason)
    raise AutonomousRunNotFound(control_run_id)
  return record


def _autonomous_task_for_user(
  registry: AutonomousRegistry | None,
  control_run_id: str,
  user_id: str,
) -> AutonomousTask:
  resolved_registry = _require_autonomous_registry(registry)
  try:
    return _owned_autonomous_run(resolved_registry, control_run_id, user_id)
  except AutonomousRunNotFound as exc:
    raise HTTPException(status_code=404, detail="Run not found") from exc


def _render_log_line(event: dict[str, Any]) -> str:
  return json.dumps(event, sort_keys=True, default=str)


def _session_has_cancel_event(session: GatewaySession) -> bool:
  return any(
    event.get("type") == "run_state_changed" and event.get("state") == "cancelled"
    for event in session.event_history.snapshot()
  )


def _normalize_channel(channel: str | None) -> str | None:
  if not isinstance(channel, str):
    return None
  normalized = channel.strip().lower()
  return normalized or None


def _run_channel_matches(run_channel: str | None, authenticated_channel: str | None) -> bool:
  normalized_run_channel = _normalize_channel(run_channel)
  if normalized_run_channel is None:
    return True
  return _normalize_channel(authenticated_channel) == normalized_run_channel


def _require_run_channel(run_channel: str | None, authenticated_channel: str | None) -> None:
  """Answer a cross-channel lookup exactly like a miss; tell only the operator which it was."""
  if not _run_channel_matches(run_channel, authenticated_channel):
    log.warning(
      "control run lookup refused: run exists on channel %r, caller authenticated on channel %r; answered 404",
      run_channel,
      authenticated_channel,
    )
    raise HTTPException(status_code=404, detail="Run not found")


def _require_autonomous_channel(record: AutonomousTask, channel: str | None) -> None:
  _require_run_channel(record.channel, channel)


class AutonomousRunNotFound(Exception):
  """The control run is absent, or it is owned by someone else."""

  def __init__(self, control_run_id: str, message: str = "Run not found") -> None:
    self.control_run_id = control_run_id
    super().__init__(message)


class AutonomousRunUnreadable(AutonomousRunNotFound):
  """The run owner holds a stored row of this owner's control run that it cannot read.

  A kind of not found for every reader that only needs the run (the routes answer
  404 as before); a reader that states what the owner holds reads ``reason``, the
  defect of the row's manifest that rehydrate declined it for.
  """

  def __init__(self, control_run_id: str, reason: str) -> None:
    self.reason = reason
    super().__init__(
      control_run_id,
      f"The run owner holds a row of run {control_run_id} that it cannot read: {reason}",
    )


class InvalidJobId(NamedRefusal):
  """A launch named a job whose id is not ``job_<32 lowercase hex>``.

  Refused before anything starts: the id is stamped into the run's signed
  launch, its manifest and every approval row it parks on.
  """

  def __init__(self, detail: str) -> None:
    super().__init__("invalid_job_id", detail, transport="invalid")


def _autonomous_run_id_claimed(
  registry: AutonomousRegistry | None,
  control_run_id: str,
) -> bool:
  """Whether any run is addressed by this id, without disclosing whose.

  Chat and autonomous share the run URL. ``run_for_owner`` hides another
  owner's run, so a colliding chat session would be returned in its place.
  The unowned lookup is what keeps that collision on the autonomous 404 path.
  """
  if registry is None:
    return False
  return registry._find_by_control_run_id(control_run_id) is not None


def _bind_user_event_bus(registry: AutonomousRegistry, app_state: Any) -> None:
  registry.set_user_event_bus(getattr(app_state, "user_event_bus", None))


async def _validated_dispatch_scope(
  scope: DispatchScope | None,
  *,
  session: Any,
  validator: Any | None,
) -> dict[str, Any] | None:
  """Dispatch the scope the product validator canonicalizes.

  The validator owns its outcome: it returns a redacted scope (``None`` keeps
  the requested one) or raises its own ``HTTPException``.
  """
  if scope is None:
    return None
  payload = scope.model_dump()
  if validator is None:
    return payload
  validation_result = validator(session, dict(payload))
  if inspect.isawaitable(validation_result):
    validation_result = await validation_result
  if validation_result is None:
    return payload
  return DispatchScope.model_validate(validation_result).model_dump()


def _dispatch_launch_facts(
  request: AutonomousDispatchRequest,
  dispatch_scope: dict[str, Any] | None,
) -> LaunchFacts:
  return LaunchFacts.from_dispatch({
    "ticker": request.ticker,
    "research_file_id": request.research_file_id,
    "model_version_ref": request.model_version_ref,
    "source_bundle_id": request.source_bundle_id,
    "forecast_assumption_set_ref": request.forecast_assumption_set_ref,
    "scenario_set_ref": request.scenario_set_ref,
    "critical_factors_ref": request.critical_factors_ref,
    "industry": request.industry,
    "artifact_ref": request.artifact_ref,
    "dispatch_scope": dispatch_scope,
  })


def _require_known_profile(
  profile_names_provider: Any | None,
  *,
  profile: str,
) -> str:
  normalized = str(profile or "").strip()
  if not normalized:
    raise ValueError("profile is required")
  if profile_names_provider is None:
    return normalized
  known = frozenset(str(name) for name in profile_names_provider())
  if normalized not in known:
    raise ValueError(f"Unknown profile: {profile!r}")
  return normalized


async def dispatch_autonomous_run(
  registry: AutonomousRegistry,
  session: GatewaySession,
  app_state: Any,
  request: AutonomousDispatchRequest,
  *,
  channel: str | None,
  control_run_id: str | None = None,
  dispatch_scope_validator: Any | None = None,
  job_id: str | None = None,
) -> AutonomousDispatchResponse:
  """Start one autonomous run. ``control_run_id=None`` mints ``bg_N``.

  ``job_id`` names the job the run is launched for; the run executes as that
  job and carries it in its signed launch, its manifest and its approval rows.
  """
  try:
    launch_job_id: JobId | None = parse_job_id(job_id) if job_id is not None else None
  except ValueError as exc:
    raise InvalidJobId(str(exc)) from exc
  if not request.profile or not request.mode:
    raise ValueError("profile and mode are required")
  _require_known_profile(
    getattr(app_state, "control_profile_names_provider", None),
    profile=request.profile,
  )
  # The session is the caller: its channel's profile allowlist binds the
  # profile a run is launched under, as it binds a chat turn's.
  require_profile_permitted_on_channel(
    getattr(app_state, "channel_profile_allowlist", None),
    channel=channel,
    profile=request.profile,
  )
  # Only a skill launch admits through the selection snapshot a preset scopes.
  if request.model_preset is not None and request.mode != "skill":
    raise ValueError(
      "model_preset applies only to mode='skill': only skill launches admit "
      "through the selection snapshot a preset scopes"
    )
  _bind_user_event_bus(registry, app_state)
  dispatch_scope = await _validated_dispatch_scope(
    request.dispatch_scope,
    session=session,
    validator=dispatch_scope_validator,
  )
  owner_user_id = _session_owner_user_id(session)
  facts = _dispatch_launch_facts(request, dispatch_scope)
  # The launch copies its owner's approval_policy row as the gateway's store
  # holds it now; the run keeps that copy for its whole life.
  async with launching_for_owner(
    getattr(app_state, "gateway_approval_store", None), owner_user_id,
    entry="autonomous dispatch",
  ):
    start_payload = await _start_dispatched_run(
      registry, session, request,
      profile=request.profile, mode=request.mode,
      channel=channel, control_run_id=control_run_id, launch_job_id=launch_job_id,
      owner_user_id=owner_user_id, dispatch_scope=dispatch_scope, facts=facts,
    )
  record = _owned_autonomous_run(registry, str(start_payload["task_id"]), owner_user_id)
  return AutonomousDispatchResponse(
    run=_autonomous_run_from_task(record, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(record, app_state),),
    task_id=record.task_id,
    run_id=record.control_run_id,
    log_path=str(record.log_path),
    started_at=int(record.started_at),
    cmd=list(record.cmd),
  )


async def _start_dispatched_run(
  registry: AutonomousRegistry,
  session: GatewaySession,
  request: AutonomousDispatchRequest,
  *,
  profile: str,
  mode: str,
  channel: str | None,
  control_run_id: str | None,
  launch_job_id: JobId | None,
  owner_user_id: str,
  dispatch_scope: Any,
  facts: LaunchFacts,
) -> dict[str, Any]:
  return await registry.start(
    parent=root_context(
      session,
      withheld_tools=frozenset(),
      research_file_id=request.research_file_id,
      selection_snapshot=(
        capture_selection_snapshot(registry.selection_policy)
        if registry.selection_policy is not None
        else None
      ),
      selection_provenance=SelectionProvenance(
        role=None,
        role_source="spawn",
        effort_source="spawn",
        preset=None,
        preset_layer=root_preset_layer(
          registry.selection_policy, chosen_by_session=False,
        ),
      ),
      job_id=launch_job_id,
    ),
    role=session.role,
    capabilities=session.capabilities,
    profile=profile,
    mode=mode,
    model_preset=request.model_preset,
    task=request.task,
    skill=request.skill,
    pack=request.pack,
    context=context_with_refs(request.context, facts),
    objective=request.objective,
    run_attribution=dict(session.run_attribution),
    ticker=request.ticker,
    research_file_id=request.research_file_id,
    deliver=request.deliver,
    dispatch_start_decision_id=request.dispatch_start_decision_id,
    channel=channel,
    user_id=session.user_id,
    user_email=session.user_email,
    owner_user_id=owner_user_id,
    user_slug=getattr(session, "user_slug", None),
    risk_user_id=session.risk_user_id,
    user_aliases=list(getattr(session, "user_aliases", ()) or (owner_user_id,)),
    identity_status=getattr(session, "identity_status", None),
    dispatch_scope=dispatch_scope,
    control_run_id=control_run_id,
    job_id=launch_job_id,
    launch_facts=facts,
    tool_rules=request.tool_rules,
  )


async def read_autonomous_run(
  registry: AutonomousRegistry,
  session: GatewaySession,
  app_state: Any,
  control_run_id: str,
) -> AutonomousRunResponse:
  return await read_owned_autonomous_run(
    registry, app_state, control_run_id, _session_owner_user_id(session),
  )


async def read_owned_autonomous_run(
  registry: AutonomousRegistry,
  app_state: Any,
  control_run_id: str,
  owner_user_id: str,
) -> AutonomousRunResponse:
  """The run as ``read_autonomous_run`` reads it, for the run's stored owner id.

  For a reader in the gateway process acting on records it holds under that
  owner id, with no session. Another owner's run is ``AutonomousRunNotFound``,
  as a missing one is.
  """
  record = _owned_autonomous_run(registry, control_run_id, owner_user_id)
  return _autonomous_run_from_task(record, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(record, app_state),)


async def list_autonomous_runs(
  registry: AutonomousRegistry,
  session: GatewaySession,
  app_state: Any,
  *,
  channel: str | None,
) -> list[AutonomousRunResponse]:
  """This owner's runs, channel-filtered before projection.

  The response coerces a missing channel to ``web``. Filtering the record's
  channel first keeps a channel-less run visible to every channel, as the
  list route did.
  """
  owner_user_id = _session_owner_user_id(session)
  return [
    _autonomous_run_from_task(record, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(record, app_state),)
    for record in registry.runs_for_owner(owner_user_id)
    if _run_channel_matches(record.channel, channel)
  ]


async def resume_autonomous_run(
  registry: AutonomousRegistry,
  session: GatewaySession,
  app_state: Any,
  control_run_id: str,
  resume: AutonomousResumeRequest,
  *,
  successor_control_run_id: str | None = None,
) -> AutonomousDispatchResponse:
  """Resume an owned run; job continuations name their successor or answer an input.

  Unbound runs with ``successor_control_run_id=None`` mint ``bg_N``.
  """
  from .runs_resume_helpers import _build_autonomous_resume_context

  _bind_user_event_bus(registry, app_state)
  owner_user_id = _session_owner_user_id(session)
  record = _owned_autonomous_run(registry, control_run_id, owner_user_id)
  async with record.resume_lock, registry.run_mutation_lock:
    input_answer = resume.input_answer
    if input_answer is None and any(
      row.state in {"pending", "delivered"} for row in _input_requests(record, registry)
    ):
      raise NamedRefusal("autonomous_input_request_open", "Run has an open input request", transport="conflict")
    if record.job_id is not None and successor_control_run_id is None and input_answer is None:
      verb = "steer" if is_control_run_active_state(_autonomous_state(record.state)) else "resume"
      raise NamedRefusal(
        "autonomous_run_job_bound",
        f"Run belongs to job {record.job_id}; use hank job {verb} {record.job_id}",
        transport="conflict",
      )
    if input_answer is not None:
      from agent_workflow_contracts.input_requests import AnswerValueAdapter
      from agent_workflow_contracts.models import sha256_digest
      offered_digest = sha256_digest(AnswerValueAdapter.validate_python(input_answer.answer).model_dump(mode="json"))
      existing = next((item for item in _input_requests(record, registry)
                       if item.decision_id == input_answer.decision_id), None)
      if existing is not None and existing.answer_digest is not None and existing.answer_digest != offered_digest:
        raise NamedRefusal("input_answer_digest_mismatch", "input_answer_digest_mismatch", transport="conflict")
      for successor in registry._tasks.values():
        if (successor.resumed_from == record.control_run_id
            and successor.resumed_input_decision_id == input_answer.decision_id):
          return AutonomousDispatchResponse(
            run=_autonomous_run_from_task(successor, registry=registry, pending_approval_refs=None),
            task_id=successor.task_id, run_id=successor.control_run_id,
            log_path=str(successor.log_path), started_at=int(successor.started_at),
            cmd=list(successor.cmd), resumed_from=record.control_run_id,
          )
    if not (
      _autonomous_input_answerable(record, input_answer.decision_id, registry)
      if input_answer is not None else _autonomous_task_resumable(record)
    ):
      raise NamedRefusal(
        "autonomous_run_not_resumable",
        "Autonomous run is not resumable",
        transport="conflict",
      )

    for resumed_run_id in reversed(record.resumed_as):
      resumed_record = registry._find_by_control_run_id(resumed_run_id)
      resumed_state = (
        # Only the public state is read; it does not depend on approval rows.
        _autonomous_run_from_task(resumed_record, registry=registry, pending_approval_refs=None).state
        if resumed_record is not None
        else None
      )
      if is_control_run_active_state(resumed_state):
        raise NamedRefusal(
          "autonomous_resume_already_active",
          "Autonomous run already has an active resume",
          transport="conflict",
        )

    input_continuation = None
    newly_pinned_answer = False
    if input_answer is not None:
      from agent_workflow_contracts.input_requests import AnswerValueAdapter, answer_fits
      from agent_workflow_contracts.models import sha256_digest
      if (record.approval_continuation is not None or record.state == "awaiting_approval"
          or any(call.approval_id is not None for call in registry._run_store.unresolved_calls(record.control_run_id))):
        raise NamedRefusal("not_restorable", "input_continuation_pending_approval", transport="conflict")
      authority = record.session_log_authority
      if authority is None or authority.layout != "v2":
        raise NamedRefusal("not_restorable", "input_continuation_missing_v2_session_log_authority", transport="conflict")
      if record.launch_approval_settings is None:
        raise NamedRefusal("not_restorable", "input_continuation_missing_approval_settings_pin", transport="conflict")
      if record.admitted_context is None and record.launch_tool_answer is None:
        # The run parked before its tool answer was recorded: no retry can run
        # this continuation, so the source ends and its question is withdrawn.
        record.state = "failed"
        record.error = (
          "tool_answer_unpinned: the run parked before its tool answer was recorded; start the run again"
        )
        record.completed_at = time.time()
        registry.withdraw_input_requests(record.control_run_id)
        if not registry._commit_terminal_manifest_or_fence(record):
          raise RuntimeError("failed to persist autonomous input continuation refusal")
        await registry._publish_run_state(record, "failed")
        await registry._cleanup_run_buffer(record)
        raise NamedRefusal("not_restorable", "input_continuation_missing_tool_answer", transport="conflict")
      row = next(
        item for item in _input_requests(record, registry)
        if item.decision_id == input_answer.decision_id
      )
      if row.tool_call_id != input_answer.tool_call_id:
        raise NamedRefusal("not_restorable", "input_continuation_call_mismatch", transport="conflict")
      value = AnswerValueAdapter.validate_python(input_answer.answer)
      answer_fits(row.request, value)
      if not registry._run_store.deliver_input_answer(
        input_answer.decision_id, sha256_digest(value.model_dump(mode="json")), time.time(),
      ):
        raise NamedRefusal("not_restorable", "input_answer_digest_mismatch", transport="conflict")
      newly_pinned_answer = row.answer_digest is None
      input_continuation = {
        **input_answer.model_dump(mode="json"), "session_log_path": authority.active_path,
      }
    resume_context = None if input_answer is not None else _build_autonomous_resume_context(record, resume)
    # A successor copies its source's stored record; a source launched before
    # records existed copies its owner's row as the gateway's store holds it now.
    async with AsyncExitStack() as launch_scope:
      if input_answer is not None:
        assert record.launch_approval_settings is not None
        launch_scope.enter_context(pin_approval_settings(
          ApprovalSettings.from_record(record.launch_approval_settings),
        ))
      else:
        await launch_scope.enter_async_context(launching_for_owner(
          getattr(app_state, "gateway_approval_store", None), owner_user_id,
          entry="autonomous resume",
        ))
      try:
        start_payload = await registry.start(
          # Resume follows current authority in both promotion and revocation directions.
          role=session.role,
          capabilities=session.capabilities,
          profile=record.profile,
          mode=record.mode,
          task=record.task,
          skill=record.skill,
          context=resume_context,
          run_attribution=dict(session.run_attribution),
          ticker=record.ticker,
          research_file_id=record.research_file_id,
          dispatch_start_decision_id=record.dispatch_start_decision_id,
          channel=record.channel,
          user_id=getattr(record, "raw_user_id", None) or session.user_id,
          user_email=session.user_email,
          owner_user_id=owner_user_id,
          user_slug=getattr(session, "user_slug", None) or record.user_slug,
          risk_user_id=session.risk_user_id or record.risk_user_id,
          user_aliases=list(
            getattr(session, "user_aliases", ()) or record.user_aliases or (owner_user_id,),
          ),
          identity_status=getattr(session, "identity_status", None) or record.identity_status,
          dispatch_scope=record.dispatch_scope,
          launch_facts=LaunchFacts.from_record(record),
          resumed_from=record.control_run_id,
          control_run_id=successor_control_run_id,
          input_continuation=input_continuation,
        )
      except Exception as exc:
        if input_answer is not None and newly_pinned_answer:
          registry._run_store.clear_undelivered_continuation_answer(input_answer.decision_id)
        if input_answer is not None and isinstance(exc, ToolAnswerPinError):
          # The defaults changed since the source was answered: the captured
          # call cannot re-run under them, so the source ends.
          record.state = "failed"
          record.error = f"{exc.code}: {exc}"
          record.completed_at = time.time()
          registry.withdraw_input_requests(record.control_run_id)
          if not registry._commit_terminal_manifest_or_fence(record):
            raise RuntimeError("failed to persist autonomous input continuation refusal") from exc
          await registry._publish_run_state(record, "failed")
          await registry._cleanup_run_buffer(record)
          raise NamedRefusal("not_restorable", exc.code, transport="conflict") from exc
        raise

    resumed_record = _owned_autonomous_run(
      registry, str(start_payload["task_id"]), owner_user_id,
    )
    record.resumed_as.append(resumed_record.control_run_id)
    resume_event = {
      "type": "run_resumed",
      "run_id": record.control_run_id,
      "control_run_id": record.control_run_id,
      "resumed_run_id": resumed_record.control_run_id,
      "resumed_task_id": resumed_record.task_id,
      "request_id": resume.request_id,
      "ts": int(time.time()),
    }
    resumed_event = {
      "type": "run_resumed_from",
      "run_id": resumed_record.control_run_id,
      "control_run_id": resumed_record.control_run_id,
      "resumed_from": record.control_run_id,
      "resumed_from_task_id": record.task_id,
      "request_id": resume.request_id,
      "ts": int(time.time()),
    }
    await registry._record_and_publish_event(record, resume_event)
    await registry._record_and_publish_event(resumed_record, resumed_event)

    return AutonomousDispatchResponse(
      run=_autonomous_run_from_task(resumed_record, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(
        resumed_record, app_state,
      ),),
      task_id=resumed_record.task_id,
      run_id=resumed_record.control_run_id,
      log_path=str(resumed_record.log_path),
      started_at=int(resumed_record.started_at),
      cmd=list(resumed_record.cmd),
      resumed_from=record.control_run_id,
    )


def _autonomous_input_answerable(record: AutonomousTask, decision_id: str, registry: AutonomousRegistry) -> bool:
  return (not is_control_run_active_state(_autonomous_state(record.state))
          and any(item.decision_id == decision_id and item.state in {"pending", "delivered"}
                  for item in _input_requests(record, registry)))


async def answer_autonomous_input_request(
  registry: AutonomousRegistry, session: GatewaySession, app_state: Any,
  control_run_id: str, answer: AutonomousInputAnswer,
) -> RunEnvelopeResponse:
  owner_user_id = _session_owner_user_id(session)
  record = _owned_autonomous_run(registry, control_run_id, owner_user_id)
  _require_autonomous_channel(record, session.channel)
  from ..autonomous_run_store import InputRequestReadRefused
  try:
    requests = _input_requests(record, registry)
  except InputRequestReadRefused as exc:
    raise NamedRefusal(
      "autonomous_input_requests_unreadable", "question state unreadable", transport="conflict",
    ) from exc
  request = next((item for item in requests if item.decision_id == answer.decision_id), None)
  if request is None or request.tool_call_id != answer.tool_call_id:
    raise NamedRefusal("autonomous_input_request_not_answerable", "No matching input request", transport="conflict")
  from agent_workflow_contracts.input_requests import AnswerValueAdapter, answer_fits
  from agent_workflow_contracts.models import sha256_digest
  value = AnswerValueAdapter.validate_python(answer.answer)
  answer_fits(request.request, value)
  digest = sha256_digest(value.model_dump(mode="json"))
  if request.answer_digest is not None and request.answer_digest != digest:
    raise NamedRefusal("input_answer_digest_mismatch", "input_answer_digest_mismatch", transport="conflict")
  source = _owned_autonomous_run(registry, request.control_run_id, owner_user_id)
  candidates = [source]
  for candidate in registry._tasks.values():
    if (candidate.resumed_input_decision_id == answer.decision_id
        and candidate.resumed_from in {item.control_run_id for item in candidates}):
      candidates.append(candidate)
  record = candidates[-1]
  if request.state == "withdrawn":
    raise NamedRefusal("autonomous_input_request_not_answerable", "Input request withdrawn", transport="conflict")
  if request.acknowledged_at is not None:
    status = "duplicate"
  elif len(candidates) > 1 and is_control_run_active_state(_autonomous_state(record.state)):
    # A published starting record is not an accepted launch yet. Re-enter its
    # source's locked dedupe so a racing replay observes launch success/failure.
    assert record.resumed_from is not None
    resumed = await resume_autonomous_run(
      registry, session, app_state, record.resumed_from,
      AutonomousResumeRequest(input_answer=answer, request_id=answer.decision_id),
    )
    return RunEnvelopeResponse(run=resumed.run, delivery_status="continued")
  elif record.state == "awaiting_approval":
    raise NamedRefusal("not_restorable", "input_continuation_pending_approval", transport="conflict")
  elif is_control_run_active_state(_autonomous_state(record.state)):
    _bind_user_event_bus(registry, app_state)
    delivery = await registry.send_operator_answer(
      record.control_run_id, user_id=owner_user_id, channel=session.channel, answer=answer,
    )
    status = delivery["delivery_status"]
  else:
    resumed = await resume_autonomous_run(
      registry, session, app_state, record.control_run_id,
      AutonomousResumeRequest(input_answer=answer, request_id=answer.decision_id),
    )
    return RunEnvelopeResponse(run=resumed.run, delivery_status="continued")
  return RunEnvelopeResponse(
    run=_autonomous_run_from_task(record, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(record, app_state)),
    delivery_status=status,
  )


async def send_autonomous_operator_message(
  registry: AutonomousRegistry,
  session: GatewaySession,
  app_state: Any,
  control_run_id: str,
  message: AutonomousRunMessageRequest,
) -> RunEnvelopeResponse:
  owner_user_id = _session_owner_user_id(session)
  record = _owned_autonomous_run(registry, control_run_id, owner_user_id)
  if not is_control_run_active_state(_autonomous_state(record.state)):
    # A parked or exhausted-resumable run takes the message as its
    # continuation instruction. A settled run has nothing to continue.
    if not _autonomous_task_resumable(record):
      raise NamedRefusal(
        "autonomous_run_settled",
        "Run has settled and is not resumable; start a new run",
        transport="conflict",
      )
    _bind_user_event_bus(registry, app_state)
    _require_autonomous_channel(record, session.channel)
    resumed = await resume_autonomous_run(
      registry,
      session,
      app_state,
      control_run_id,
      AutonomousResumeRequest(
        message=message.message,
        request_id=message.message_id,
      ),
    )
    return RunEnvelopeResponse(
      run=resumed.run,
      message_id=message.message_id,
      delivery_status="delivered",
    )

  _bind_user_event_bus(registry, app_state)
  delivery = await registry.send_operator_message(
    control_run_id,
    user_id=owner_user_id,
    channel=session.channel,
    message=message.message,
    message_id=message.message_id,
  )
  return RunEnvelopeResponse(
    run=_autonomous_run_from_task(record, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(record, app_state),),
    message_id=str(delivery.get("message_id") or ""),
    delivery_status=delivery.get("delivery_status"),
  )


async def cancel_autonomous_run(
  registry: AutonomousRegistry,
  session: GatewaySession,
  app_state: Any,
  control_run_id: str,
) -> AutonomousRunResponse:
  """Stop the run first, then report whether its pending asks were closed."""
  record = _owned_autonomous_run(
    registry, control_run_id, _session_owner_user_id(session),
  )

  store = getattr(app_state, "gateway_approval_store", None)
  cancel_error: AutonomousCancelUnsettledError | None = None
  try:
    await asyncio.shield(registry.cancel(record.task_id))
  except AutonomousCancelUnsettledError as exc:
    cancel_error = exc
    raise
  finally:
    close_error = await registry.close_pending_approvals_for_cancel(
      record, approval_store=store,
    )
    if cancel_error is not None:
      cancel_error.pending_approvals_close_error = close_error
  pending_approvals_close = (
    PendingApprovalsClose(status="closed")
    if close_error is None
    else PendingApprovalsClose(status="not_yet_closed", reason=close_error)
  )
  return _autonomous_run_from_task(record, registry=registry, pending_approval_refs=(
    [] if close_error is None else await _autonomous_pending_approval_refs(record, app_state)
  ),
  pending_approvals_close=pending_approvals_close,)


class RunNotPausable(NamedRefusal):
  """The run cannot take a pause; ``alternatives`` names what it can take.

  ``autonomous_run_not_resumable``: the owner could never resume it, so a
  pause would strand it (``cancel``, ``steer``). ``autonomous_run_settled``:
  it already stopped (``resume`` when its state is resumable).
  ``autonomous_run_not_running``: its child is not tailing the operator inbox
  (starting, parked on an approval, or past its terminal), so nothing can
  reach it (``cancel``). Nothing is sent to the child in any case.
  """

  def __init__(
    self,
    code: str,
    message: str,
    *,
    state: AutonomousRunState,
    alternatives: tuple[str, ...],
  ) -> None:
    super().__init__(code, message, transport="conflict")
    self.state = state
    self.alternatives = alternatives

  def to_detail(self) -> dict[str, Any]:
    return {
      "error": self.code,
      "message": str(self),
      "state": self.state,
      "alternatives": list(self.alternatives),
    }


async def pause_autonomous_run(
  registry: AutonomousRegistry,
  session: GatewaySession,
  app_state: Any,
  control_run_id: str,
) -> AutonomousRunResponse:
  """Ask one owned, resumable, live run to stop at its next safe boundary.

  Returns the run as it reads once the owner's pause intent is recorded and
  the pause record is on its operator inbox; it reads ``paused`` only after
  the child acknowledges its paused terminal and that intent is recorded. An
  OS signal alone leaves the run ``interrupted``. A paused run returns
  itself, and a repeated request appends nothing. The successor is started
  by ``resume_autonomous_run``.
  """
  record = _owned_autonomous_run(
    registry, control_run_id, _session_owner_user_id(session),
  )
  run = _autonomous_run_from_task(record, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(record, app_state),)
  if run.state == "paused":
    return run
  if run.state in CONTROL_TERMINAL_RUN_STATES:
    raise RunNotPausable(
      "autonomous_run_settled",
      f"Run has already stopped ({run.state}); there is nothing to pause",
      state=run.state,
      alternatives=("resume",) if run.resumable else (),
    )
  if not autonomous_run_resumable(record):
    raise RunNotPausable(
      "autonomous_run_not_resumable",
      "Run cannot be resumed, so it cannot be paused; cancel or steer it",
      state=run.state,
      alternatives=("cancel", "steer"),
    )
  if await registry.pause(record.task_id) == "not_accepting":
    raise RunNotPausable(
      "autonomous_run_not_running",
      "Run is not running a child that can take a pause; cancel it",
      state=run.state,
      alternatives=("cancel",),
    )
  return _autonomous_run_from_task(record, registry=registry, pending_approval_refs=await _autonomous_pending_approval_refs(record, app_state),)
