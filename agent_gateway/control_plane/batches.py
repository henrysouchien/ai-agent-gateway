from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
import logging
import os
import socket
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Collection, Literal, NamedTuple, Protocol, Sequence

from fastapi import APIRouter, Body, HTTPException, Query, Request
from pydantic import Field

from agent_gateway.approval_route import (
  DurableLocalApprovalRoute,
  bind_session_approval_route,
)
from agent_gateway.approvals import (
  ApprovalActionError,
  _cancel_pending_approval_and_unblock,
  _release_cancelled_approval,
)
from agent_gateway.approval_store import (
  BATCH_CANCELLED_REASON,
  GATEWAY_SHUTDOWN_REASON,
  ApprovalLedgerUnavailable,
)
from agent_gateway.tool_settings_store import ToolSettingsStoreUnavailable, ToolSettingsUnreadable
from agent_gateway.batch_approval_projection import (
  ApprovalProjection,
  BatchApprovalProjectionRegistry,
  BatchApprovalScope,
  BoundApprovalAuthorizationSubject,
  approval_record_matches_projection,
  bind_batch_approval_scope,
)
from model_authority.bind import CapabilityBind
from model_authority.binding import AuthContext, CapabilityResolutionError, CredentialHandle
from model_authority.capabilities import SESSION_DRIVER_CAPABILITY
from hank_model_transport.capability_execution import (
  BoundCapabilityExecution,
  CapabilityAdapterResolver,
  CapabilityExecutionResolver,
  MaterializedCredential,
)
from hank_model_transport.user_provider_keys import (
  USER_KEY_PROVIDERS,
  NO_API_KEY_CONSUMER,
  IdentityUnresolved,
  ResolveContext,
  UserProviderKeyError,
  installed_user_key_pools,
  parse_user_key_handle_id,
  user_key_handle_id,
)
from model_authority.capabilities import GATEWAY_EXECUTED_CAPABILITY_IDS
from model_authority.registry import ProductModelRegistry
from model_authority.selection import ProductModelSelectionPolicy
from agent_gateway.claim_signing_authority import (
  GatewayClaimSigningAuthority,
)
from agent_gateway.role_validation import require_exact_role
from agent_gateway.run_settings import RunSettingsError
from agent_gateway.session import AuthManager, GatewaySession
from agent_gateway.single_user_policy import (
  ApprovalSettings,
  ApprovalSettingsPinError,
  pin_approval_settings,
  launching_for_owner,
)
from agent_gateway.user_identity_mapping import RunOwnerUnresolved, risk_user_id_for

from agent_gateway.admission import (
  AdmittedContext,
  ParentContext,
  Refusal,
  SpawnRequest,
  default_root_provenance,
  root_context,
)
from agent_workflow_contracts import OperationUnavailable, ResolvedAuthority
from agent_workflow_contracts.research_file_contract import MAX_RESEARCH_FILE_ID, is_research_file_id
from .corpus_readiness import (
  CORPUS_REQUIREMENTS_FIELD,
  CorpusReadinessGateError,
  require_corpus_readiness,
)
from .runs import _require_bearer_session, _require_control_session, _session_owner_user_id

SqliteInt64Id = Annotated[int, Field(ge=1, le=MAX_RESEARCH_FILE_ID)]

_TERMINAL_BATCH_STATUSES = frozenset({
  "completed",
  "failed",
  "cancelled",
  "blocked",
})
_ACTIVE_BATCH_STATUSES = frozenset({"running", "cancelling"})
_DURABLE_CORPUS_REJECTION_CODES = frozenset({
  "invalid_corpus_requirements",
})
log = logging.getLogger("agent_gateway.control_plane.batches")
_SERVICE_BATCH_SESSION_LIFETIME_SECONDS = 24 * 60 * 60


class BatchDispatchReplayError(RuntimeError):
  """Backend exception carrying the already-admitted durable batch identity."""

  batch_id: int


class BatchDispatchRejectedError(RuntimeError):
  """Backend exception carrying a durable dispatch rejection response."""

  status_code: int
  detail: object


ChildRetryDisposition = Literal[
  "unchanged", "retried", "needs_human_decision", "act_unavailable",
]
ChildCancelDisposition = Literal[
  "cancel_requested", "needs_human_decision", "already_terminal",
]


@dataclass(frozen=True, slots=True)
class BatchChildOutcome:
  child_key: str | None
  run_seq: int
  ticker: str | None
  stage: str | None
  skill: str | None
  job_id: str | None
  run_id: str | None
  status: str | None
  terminal: bool
  error: str | None
  dispatch_status: str | None
  gate_code: str | None
  agent_id_shard: str | None
  cancel_requested: bool
  durable_receipt_json: str | None
  child_cancelled: bool
  retry_disposition: ChildRetryDisposition
  retry_reason: str | None


@dataclass(frozen=True, slots=True)
class BatchChildCancelOutcome:
  child_key: str
  job_id: str | None
  run_id: str | None
  status: str | None
  terminal: bool
  requested: bool
  refused: bool
  disposition: ChildCancelDisposition


class BatchStoredRecordCorrupt(ValueError):
  """A stored batch record does not parse: a spec, its retry ancestry, a pipeline
  result or a run row.

  The one error the registry's read boundary raises for stored data. It is corrupt
  internal state, never a client error: a door answers it 500 and records nothing.
  """


def parse_stored_spec(batch_id: object, raw_spec: object) -> dict[str, Any] | None:
  """A batch's stored `spec_json` as its object; None when the batch stored none.

  The one parse of a stored batch spec for the registry and these routes: anything
  else is a corrupt record and raises BatchStoredRecordCorrupt, never read as an
  empty spec.
  """
  if raw_spec is None:
    return None
  if not isinstance(raw_spec, str):
    raise BatchStoredRecordCorrupt(f"stored spec_json for batch {batch_id} is invalid")
  try:
    spec = json.loads(raw_spec)
  except json.JSONDecodeError as exc:
    raise BatchStoredRecordCorrupt(f"stored spec_json for batch {batch_id} is invalid") from exc
  if not isinstance(spec, dict):
    raise BatchStoredRecordCorrupt(f"stored spec_json for batch {batch_id} is invalid")
  return spec


class BatchUnkeyedRun(NamedTuple):
  """A run row stored without a child key, named by what the row holds."""

  batch_id: int
  run_seq: int
  ticker: str
  stage: str | None
  skill: str | None


class BatchRetryUnrecordedChildren(ValueError):
  """A retry would re-run unchanged children no stored result can preserve.

  An unchanged child (completed, or stopped by a person) is preserved, by its child
  key, from the stored pipeline result that holds its attempt. With no such result, a
  result without its stage, a result in the older stored form (no compiled plan), or
  a run stored without a child key, a retry could only run it again. It refuses
  instead, naming each child: by its key, or an unkeyed run by the batch that stored
  it and its run sequence there, with its ticker, stage and skill.
  """

  def __init__(
    self, batch_id: int, child_keys: Collection[str], unkeyed_runs: Collection[BatchUnkeyedRun],
  ):
    self.batch_id = batch_id
    self.child_keys = tuple(child_keys)
    self.unkeyed_runs = tuple(unkeyed_runs)
    names = (
      *self.child_keys,
      *(f"{run.ticker} batch {run.batch_id} run {run.run_seq}" for run in self.unkeyed_runs),
    )
    super().__init__(
      f"retry of batch {batch_id} refused: no stored pipeline result preserves unchanged "
      f"children {', '.join(names)}"
    )

  def detail(self) -> dict[str, Any]:
    """The one 409 body every door that can start a retry answers this refusal with."""
    return {
      "error": "retry_unrecorded_children",
      "batch_id": self.batch_id,
      "child_keys": list(self.child_keys),
      "unkeyed_runs": [run._asdict() for run in self.unkeyed_runs],
      "message": str(self),
    }


class BatchRegistryProtocol(Protocol):
  def list_batches(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]: ...

  def get_batch_digest(self, batch_id: int) -> dict[str, Any]: ...

  def list_active_batches(self, user_id: str) -> list[dict[str, Any]]: ...

  def lookup_batch_dispatch(
    self, *, user_id: str, dispatch_key: str, request_spec: dict[str, Any],
  ) -> Any: ...

  def record_batch_dispatch_rejection(
    self, *, user_id: str, dispatch_key: str, request_spec: dict[str, Any],
    status_code: int, detail: Any,
  ) -> Any: ...

  def launch_approval_settings(self, batch_id: int) -> dict[str, Any]: ...

  def transition_status_if_current(
    self, batch_id: int, status: str, *, expected_statuses: Collection[str],
    error: str | None = None,
  ) -> bool: ...

  def list_child_outcomes(self, batch_id: int) -> list[BatchChildOutcome]: ...

  def cancel_batch_children(self, batch_id: int) -> list[BatchChildCancelOutcome]: ...

  def child_cancel_outcomes(self, batch_id: int) -> list[BatchChildCancelOutcome]: ...

  def get_batch_verdict_matrix(self, batch_id: int) -> list[dict[str, Any]]: ...

  def get_batch_candidates(self, batch_id: int, top_n: int) -> list[dict[str, Any]]: ...

  def get_batch_proposals(self, batch_id: int) -> list[dict[str, Any]]: ...

  def get_batch_failures(self, batch_id: int) -> list[dict[str, Any]]: ...

  def close(self) -> None: ...


def _render_child_outcome(outcome: BatchChildOutcome) -> dict[str, Any]:
  return asdict(outcome)


def _render_child_cancel_outcome(outcome: BatchChildCancelOutcome) -> dict[str, Any]:
  return asdict(outcome)


def _render_retry_child_outcome(outcome: BatchChildOutcome) -> dict[str, Any]:
  return {
    "child_key": outcome.child_key,
    "ticker": outcome.ticker,
    "job_id": outcome.job_id,
    "run_id": outcome.run_id,
    "status": outcome.status,
    "disposition": outcome.retry_disposition,
    "reason": outcome.retry_reason,
  }


@dataclass(frozen=True)
class BatchBackend:
  """Application-owned batch execution and durable storage dependencies."""

  registry_for_user: Callable[[str], BatchRegistryProtocol]
  controller: Any
  open_captured_run_context: Callable[..., Any]
  stage_admitter: Callable[
    [ParentContext, CapabilityExecutionResolver, Any],
    Callable[[SpawnRequest], AdmittedContext[ResolvedAuthority] | Refusal | OperationUnavailable],
  ]
  terminal_event_payload: Callable[[int, dict[str, Any]], dict[str, Any]]
  active_batch_error: type[Exception]
  dispatch_replay: type[BatchDispatchReplayError]
  dispatch_rejected: type[BatchDispatchRejectedError]
  dispatch_rejection_record: type


def _batch_backend(app_state: Any) -> BatchBackend:
  backend = getattr(app_state, "batch_backend", None)
  if backend is None:
    raise HTTPException(status_code=503, detail="Batch backend is not configured")
  return backend


class _PublishBatchTerminalEvent(Protocol):
  async def __call__(
    self,
    user_id: str,
    control_run_id: str,
    event: dict[str, Any],
  ) -> bool: ...


@dataclass
class _BatchCancellationProgress:
  boundary_crossed: bool = False


@dataclass(frozen=True)
class _BatchCancellationFence:
  projections: tuple[Any, ...]
  authorization_subjects: tuple[Any, ...]
  progress: _BatchCancellationProgress


class _BatchDispatchNotAdmitted(RuntimeError):
  def __init__(
    self,
    status_code: int,
    detail: Any,
    *,
    durable_rejection: bool = False,
  ) -> None:
    self.status_code = int(status_code)
    self.detail = detail
    self.durable_rejection = bool(durable_rejection)
    super().__init__(str(detail))


class _BatchDispatchValidationError(ValueError):
  def __init__(self, status_code: int, detail: Any) -> None:
    self.status_code = status_code
    self.detail = detail
    super().__init__(str(detail))


class _BatchDispatchReconciliationError(RuntimeError):
  pass


class _BatchCancellationAlreadyInProgress(RuntimeError):
  def __init__(
    self,
    *,
    boundary_crossed: bool,
  ) -> None:
    self.boundary_crossed = bool(boundary_crossed)
    super().__init__("batch cancellation is already in progress")


class BatchTaskRegistry:
  def __init__(self) -> None:
    self._tasks: dict[tuple[str, int], asyncio.Task[Any]] = {}
    self._monitors: dict[tuple[str, int], asyncio.Task[Any]] = {}
    self._cancel_admission_fences: set[tuple[str, int]] = set()
    # The session whose token each admitted batch runs on; the batch keeps it
    # live (``GatewaySession.admitted_batches``) until cancel or terminal.
    self._live_sessions: dict[tuple[str, int], GatewaySession] = {}
    self._cancellation_progress: dict[
      tuple[str, int],
      _BatchCancellationProgress,
    ] = {}
    self._shutdown_started = False
    self.approval_projections = BatchApprovalProjectionRegistry()

  def start(
    self,
    *,
    owner_user_id: str,
    batch_id: int,
    task: asyncio.Task[Any],
    registry: BatchRegistryProtocol,
    live_session: GatewaySession | None,
    app_state: Any | None = None,
  ) -> None:
    """Own an admitted batch's task, and keep ``live_session`` live while it runs.

    ``live_session`` is the authenticated session whose token the batch
    carries, or ``None`` for a sessionless dispatch.
    """
    key = self._key(owner_user_id, batch_id)
    if self._shutdown_started or key in self._cancel_admission_fences:
      if not task.done():
        task.cancel()
      raise RuntimeError("batch task admission is closed")
    existing = self._tasks.get(key)
    if existing is not None and not existing.done():
      raise RuntimeError("batch task is already registered")
    self._tasks[key] = task
    if live_session is not None:
      live_session.admitted_batches.add(key)
      self._live_sessions[key] = live_session
    self._monitors[key] = asyncio.create_task(
      self._consume(
        key,
        task,
        registry,
        app_state=app_state,
      )
    )

  def assert_accepting(self) -> None:
    if self._shutdown_started:
      raise RuntimeError("batch task registry is shutting down")

  def has_admitted_batch(
    self,
    *,
    owner_user_id: str,
    batch_id: int,
  ) -> bool:
    key = self._key(owner_user_id, batch_id)
    return key in self._tasks or key in self._monitors

  def begin_batch_cancellation(
    self,
    *,
    owner_user_id: str,
    batch_id: int,
  ) -> _BatchCancellationFence:
    key = self._key(owner_user_id, batch_id)
    self.assert_accepting()
    if key in self._cancel_admission_fences:
      progress = self._cancellation_progress.get(key)
      if progress is None:
        raise RuntimeError("batch cancellation progress is unavailable")
      raise _BatchCancellationAlreadyInProgress(
        boundary_crossed=progress.boundary_crossed,
      )
    progress = _BatchCancellationProgress()
    self._cancel_admission_fences.add(key)
    self._cancellation_progress[key] = progress
    try:
      projections = self.approval_projections.close_batch_admission(
        owner_user_id=key[0],
        batch_id=key[1],
      )
      bound_subjects = (
        self.approval_projections.bound_authorization_subjects_for_fenced_batch(
          owner_user_id=key[0],
          batch_id=key[1],
        )
      )
      authorization_by_id: dict[
        str,
        BoundApprovalAuthorizationSubject | ApprovalProjection,
      ] = {
        subject.approval_id: subject
        for subject in bound_subjects
      }
      authorization_by_id.update({
        projection.approval_id: projection
        for projection in projections
      })
      return _BatchCancellationFence(
        projections=projections,
        authorization_subjects=tuple(sorted(
          authorization_by_id.values(),
          key=lambda subject: subject.approval_id,
        )),
        progress=progress,
      )
    except BaseException:
      self._cancel_admission_fences.discard(key)
      self._cancellation_progress.pop(key, None)
      self.approval_projections.release_batch_fence(
        owner_user_id=key[0],
        batch_id=key[1],
        rollback=True,
      )
      raise

  def abort_batch_cancellation(self, *, owner_user_id: str, batch_id: int) -> None:
    key = self._key(owner_user_id, batch_id)
    self._cancel_admission_fences.discard(key)
    self._cancellation_progress.pop(key, None)
    self.approval_projections.release_batch_fence(
      owner_user_id=key[0],
      batch_id=key[1],
      rollback=True,
    )

  def finish_batch_cancellation(self, *, owner_user_id: str, batch_id: int) -> None:
    key = self._key(owner_user_id, batch_id)
    self._cancel_admission_fences.discard(key)
    self._cancellation_progress.pop(key, None)
    self.approval_projections.release_batch_fence(
      owner_user_id=key[0],
      batch_id=key[1],
    )

  def get(self, *, owner_user_id: str, batch_id: int) -> asyncio.Task[Any] | None:
    return self._tasks.get(self._key(owner_user_id, batch_id))

  async def cancel(self, *, owner_user_id: str, batch_id: int) -> bool:
    key = self._key(owner_user_id, batch_id)
    # Cancel admission ends the batch's claim on its session, as chat cancel
    # clears the turn; the task's unwind does not keep the token alive.
    self._release_live_session(key)
    task = self._tasks.get(key)
    monitor = self._monitors.get(key)
    if task is None:
      if key not in self._cancel_admission_fences:
        self.approval_projections.close_batch(
          owner_user_id=key[0],
          batch_id=key[1],
        )
      return False
    if not task.done():
      task.cancel()
    if monitor is not None:
      await asyncio.gather(monitor, return_exceptions=True)
    return True

  def live_count(self) -> int:
    return sum(1 for task in self._tasks.values() if not task.done())

  async def publish_terminal_event(
    self,
    *,
    app_state: Any,
    event: dict[str, Any],
  ) -> bool:
    batch_id = event.get("batch_id")
    owner_user_id = str(event.get("user_id") or "").strip()
    if (
      isinstance(batch_id, bool)
      or not isinstance(batch_id, int)
      or not owner_user_id
    ):
      raise ValueError("batch terminal event requires owner_user_id and positive batch_id")
    self._key(owner_user_id, batch_id)
    return await _publish_batch_terminal_event_for_user(
      _require_batch_user_event_bus(app_state),
      event,
      user_id=owner_user_id,
    )

  async def shutdown(self, *, app_state: Any | None = None) -> None:
    _ = app_state
    self._shutdown_started = True
    projection_snapshots_before_cancel = (
      self.approval_projections.close_admission_for_shutdown()
    )
    for task in tuple(self._tasks.values()):
      if not task.done():
        task.cancel()
    projection_snapshots_after_drain = (
      await self.approval_projections.snapshot_after_shutdown_drain()
    )
    projection_snapshots = self.approval_projections._merge_projection_snapshots(
      projection_snapshots_before_cancel,
      projection_snapshots_after_drain,
    )
    approval_error = await self._quarantine_shutdown_approvals_until_stable(
      projection_snapshots,
    )
    while self._monitors:
      monitors = tuple(self._monitors.values())
      await asyncio.gather(*monitors, return_exceptions=True)
    late_approval_error = await self._quarantine_shutdown_approvals_until_stable({})
    if approval_error is None:
      approval_error = late_approval_error
    self._tasks.clear()
    self._monitors.clear()
    self._cancel_admission_fences.clear()
    self._cancellation_progress.clear()
    self.approval_projections.clear()
    if approval_error is not None:
      log.error(
        "Batch approval shutdown quarantine failed: %s",
        approval_error.payload.get("error"),
      )

  async def _quarantine_shutdown_approvals_until_stable(
    self,
    projection_snapshots: dict[tuple[str, int], tuple[Any, ...]],
  ) -> ApprovalActionError | None:
    seeds = dict(projection_snapshots)
    approval_error: ApprovalActionError | None = None
    stable_empty_passes = 0
    while stable_empty_passes < 2:
      found_projection = False
      attempted_ids: set[tuple[str, int, str]] = set()
      batch_keys = (
        set(self._tasks)
        | set(seeds)
        | self.approval_projections.batch_keys()
      )
      for owner_user_id, batch_id in sorted(batch_keys):
        projections = self.approval_projections.merge_projection_sets(
          seeds.pop((owner_user_id, batch_id), ()),
          self.approval_projections.snapshot_fenced_batch(
            owner_user_id=owner_user_id,
            batch_id=batch_id,
          ),
        )
        if not projections:
          continue
        found_projection = True
        for projection in projections:
          attempted_ids.add((owner_user_id, batch_id, str(projection.approval_id)))
        try:
          warning = await _deny_batch_pending_approvals_for_cancel(
            projections=projections,
            owner_user_id=owner_user_id,
            batch_id=batch_id,
            authenticated=None,
            app_state=None,
            reason=GATEWAY_SHUTDOWN_REASON,
          )
          if approval_error is None:
            approval_error = warning
        except ApprovalActionError as exc:
          if approval_error is None:
            approval_error = exc
        except asyncio.CancelledError:
          if approval_error is None:
            approval_error = ApprovalActionError(
              503,
              {"error": "Batch approval shutdown quarantine was interrupted"},
            )
        except Exception:
          log.exception(
            "Unexpected batch approval shutdown quarantine failure for batch %s",
            batch_id,
          )
          if approval_error is None:
            approval_error = ApprovalActionError(
              503,
              {"error": "Batch approval shutdown quarantine failed"},
            )
      if found_projection:
        remaining_ids: set[tuple[str, int, str]] = set()
        for owner_user_id, batch_id in self.approval_projections.batch_keys():
          for projection in self.approval_projections.snapshot_fenced_batch(
            owner_user_id=owner_user_id,
            batch_id=batch_id,
          ):
            remaining_ids.add((owner_user_id, batch_id, str(projection.approval_id)))
        if remaining_ids and not seeds and remaining_ids == attempted_ids:
          log.warning(
            "Batch approval shutdown quarantine made zero progress on %s; breaking shutdown loop",
            sorted(remaining_ids),
          )
          if approval_error is None:
            approval_error = ApprovalActionError(
              503,
              {"error": "Batch approval shutdown quarantine made no progress"},
            )
          break
        stable_empty_passes = 0
        continue
      stable_empty_passes += 1
      if stable_empty_passes < 2:
        await asyncio.sleep(0)
    return approval_error

  async def _consume(
    self,
    key: tuple[str, int],
    task: asyncio.Task[Any],
    registry: BatchRegistryProtocol,
    *,
    app_state: Any | None = None,
  ) -> None:
    owner_user_id, batch_id = key
    try:
      try:
        await task
      except asyncio.CancelledError:
        _set_status_if_not_terminal(registry, batch_id, "cancelled")
      except Exception as exc:
        _set_status_if_not_terminal(registry, batch_id, "failed", error=str(exc))
      if (
        app_state is not None
        and not self._shutdown_started
        and key not in self._cancel_admission_fences
      ):
        digest = registry.get_batch_digest(batch_id)
        if str(digest.get("status") or "") not in _TERMINAL_BATCH_STATUSES:
          _set_status_if_not_terminal(
            registry,
            batch_id,
            "failed",
            error="batch_task_exited_without_terminal_state",
          )
          digest = registry.get_batch_digest(batch_id)
        if str(digest.get("status") or "") not in _TERMINAL_BATCH_STATUSES:
          raise RuntimeError("batch task monitor did not reach a terminal state")
        event = _batch_backend(app_state).terminal_event_payload(
          batch_id,
          digest,
        )
        await self.publish_terminal_event(
          app_state=app_state,
          event=event,
        )
    except Exception:
      log.exception(
        "Batch task terminal publication failed batch_id=%s owner_user_id=%s",
        batch_id,
        owner_user_id,
      )
    finally:
      if self._tasks.get(key) is task:
        self._tasks.pop(key, None)
        # Terminal: the gateway has learned the batch ended.
        self._release_live_session(key)
      self._monitors.pop(key, None)
      if not self._shutdown_started and key not in self._cancel_admission_fences:
        self.approval_projections.close_batch(
          owner_user_id=owner_user_id,
          batch_id=batch_id,
        )
      registry.close()

  @staticmethod
  def _key(owner_user_id: str, batch_id: int) -> tuple[str, int]:
    owner = str(owner_user_id or "").strip()
    if not owner or not is_research_file_id(batch_id):
      raise ValueError("batch task owner and positive batch_id are required")
    return owner, batch_id

  def _release_live_session(self, key: tuple[str, int]) -> None:
    session = self._live_sessions.pop(key, None)
    if session is not None:
      session.admitted_batches.discard(key)


def build_batches_router(*, auth: AuthManager) -> APIRouter:
  router = APIRouter(prefix="/batches")

  @router.post("")
  async def dispatch_batch(request: Request, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    return await _dispatch_batch_for_authenticated(
      request,
      payload,
      authenticated,
      dispatch_key=_required_batch_dispatch_key(request),
    )

  @router.get("")
  async def list_batches(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
  ) -> dict[str, Any]:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)
    registry = _batch_backend(request.app.state).registry_for_user(owner_user_id)
    try:
      rows = registry.list_batches(owner_user_id, limit=limit)
      batches = [registry.get_batch_digest(int(row["batch_id"])) for row in rows]
      return {"batches": batches}
    finally:
      registry.close()

  @router.get("/workflows")
  async def list_batch_workflows(request: Request) -> dict[str, Any]:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    return {
      "workflows": _batch_workflow_catalog(request.app.state)
    }

  @router.get("/{batch_id}")
  async def get_batch(
    request: Request,
    batch_id: SqliteInt64Id,
    top_n: int = Query(default=10, ge=1, le=100),
  ) -> dict[str, Any]:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    return read_batch_for_user(
      batch_id,
      app_state=request.app.state,
      user_id=_session_owner_user_id(authenticated),
      top_n=top_n,
    )

  @router.delete("/{batch_id}")
  async def cancel_batch(request: Request, batch_id: SqliteInt64Id) -> dict[str, Any]:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)
    registry = _batch_backend(request.app.state).registry_for_user(owner_user_id)
    try:
      existing_batch = _require_batch_owner(
        registry,
        batch_id,
        owner_user_id,
      )
      if existing_batch["status"] in _TERMINAL_BATCH_STATUSES:
        child_outcomes = [
          _render_child_cancel_outcome(item)
          for item in registry.child_cancel_outcomes(batch_id)
        ]
        return {
          "batch": {**existing_batch, "child_outcomes": child_outcomes},
          "child_outcomes": child_outcomes,
        }
      task_registry = _task_registry(request)
      try:
        cancellation_fence = task_registry.begin_batch_cancellation(
          owner_user_id=owner_user_id,
          batch_id=batch_id,
        )
      except _BatchCancellationAlreadyInProgress as exc:
        raise HTTPException(
          status_code=409,
          detail=str(exc),
          headers=(
            {"X-Batch-Cancellation-Committed": "true"}
            if exc.boundary_crossed
            else None
          ),
        ) from exc
      except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
      try:
        await _preflight_batch_approval_cancellation(
          projections=cancellation_fence.authorization_subjects,
        )
      except ApprovalActionError as exc:
        task_registry.abort_batch_cancellation(
          owner_user_id=owner_user_id,
          batch_id=batch_id,
        )
        raise HTTPException(
          status_code=exc.status_code,
          detail=exc.payload,
        ) from exc
      except asyncio.CancelledError:
        task_registry.abort_batch_cancellation(
          owner_user_id=owner_user_id,
          batch_id=batch_id,
        )
        raise
      except Exception as exc:
        task_registry.abort_batch_cancellation(
          owner_user_id=owner_user_id,
          batch_id=batch_id,
        )
        raise HTTPException(
          status_code=503,
          detail={"error": "Batch approval cancellation preflight failed"},
        ) from exc
      cancellation_progress = cancellation_fence.progress
      completion_task = asyncio.create_task(
        _complete_authorized_batch_cancellation(
          task_registry=task_registry,
          registry=registry,
          projections=cancellation_fence.projections,
          owner_user_id=owner_user_id,
          batch_id=batch_id,
          authenticated=authenticated,
          app_state=request.app.state,
          progress=cancellation_progress,
        )
      )
      try:
        try:
          approval_error, batch_digest = await asyncio.shield(completion_task)
        except asyncio.CancelledError as cancellation:
          while not completion_task.done():
            try:
              await asyncio.shield(completion_task)
            except asyncio.CancelledError:
              continue
          try:
            completion_task.result()
          except BaseException:
            log.exception(
              "Batch cancellation completion failed after caller cancellation for batch %s",
              batch_id,
            )
          raise cancellation
        except Exception as exc:
          raise HTTPException(
            status_code=503,
            detail={"error": "Batch cancellation completion failed"},
            headers=(
              {"X-Batch-Cancellation-Committed": "true"}
              if cancellation_progress.boundary_crossed
              else None
            ),
          ) from exc
        if approval_error is not None:
          raise HTTPException(
            status_code=approval_error.status_code,
            detail=approval_error.payload,
            headers=(
              {"X-Batch-Cancellation-Committed": "true"}
              if cancellation_progress.boundary_crossed
              else None
            ),
          ) from approval_error
        return {"batch": batch_digest, "child_outcomes": batch_digest["child_outcomes"]}
      finally:
        task_registry.finish_batch_cancellation(
          owner_user_id=owner_user_id,
          batch_id=batch_id,
        )
    finally:
      registry.close()

  @router.post("/{batch_id}/retry-failed")
  async def retry_failed_batch(request: Request, batch_id: SqliteInt64Id) -> dict[str, Any]:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)
    source_registry = _batch_backend(request.app.state).registry_for_user(owner_user_id)
    try:
      prior = _require_batch_owner(source_registry, batch_id, owner_user_id)
      outcomes = source_registry.list_child_outcomes(batch_id)
      child_outcomes = [_render_retry_child_outcome(item) for item in outcomes]
      tickers = sorted({
        outcome.ticker.strip().upper()
        for outcome in outcomes
        if outcome.retry_disposition == "retried"
        and outcome.ticker is not None and outcome.ticker.strip()
      })
      ticker_set = set(tickers)
      excluded_children = sorted({
        outcome.child_key
        for outcome in outcomes
        if outcome.retry_disposition in ("needs_human_decision", "act_unavailable")
        and outcome.child_key is not None
        and outcome.ticker is not None
        and outcome.ticker.strip().upper() in ticker_set
      })
      if not tickers:
        non_retryable = ", ".join(
          f"{outcome.child_key if outcome.child_key is not None else outcome.ticker}:{outcome.retry_disposition}"
          for outcome in outcomes
          if outcome.retry_disposition in ("needs_human_decision", "act_unavailable")
        )
        detail = "batch has no failed tickers to retry"
        if non_retryable:
          detail = f"{detail} ({non_retryable})"
        raise HTTPException(status_code=422, detail=detail)
      spec = _retry_spec(
        prior, tickers,
        prior_batch_id=batch_id,
        excluded_children=excluded_children,
      )
      required_bind, prior_bind_state = _batch_bind_from_row(prior)
    finally:
      source_registry.close()

    dispatch_payload = dict(spec)
    result = await _dispatch_batch_for_authenticated(
      request,
      dispatch_payload,
      authenticated,
      dispatch_key=f"batch-retry-failed-{batch_id}",
      required_bind=required_bind,
    )
    result = {**result, "child_outcomes": child_outcomes}
    if prior_bind_state is not None:
      result = {**result, "prior_capability_bind": prior_bind_state}
    return result

  return router


def _batch_user_key_context(authenticated_session: GatewaySession | None) -> ResolveContext:
  """The one resolve context a batch's enrollment probe and its lease share."""

  return ResolveContext(
    consumer_key_hash=(authenticated_session.api_key_hash[:16] if authenticated_session is not None else NO_API_KEY_CONSUMER),
    channel=authenticated_session.channel if authenticated_session is not None else None,
    session_id=authenticated_session.session_id if authenticated_session is not None else None,
  )


def _enrolled_batch_user_key_providers(
  *,
  risk_user_id: int,
  authenticated_session: GatewaySession,
) -> frozenset[str]:
  """Providers Risk holds an enrolled key for, read without leasing.

  ``UserKeyPools.enrolled`` is the probe. A Risk outage or pools that are not
  installed is not enrolled, never an error: the session's deployment handle
  keeps serving it, exactly as before user-owned keys.
  """

  enrolled: set[str] = set()
  for provider in USER_KEY_PROVIDERS:
    try:
      if installed_user_key_pools().enrolled(
        risk_user_id=risk_user_id,
        provider=provider,
        context=_batch_user_key_context(authenticated_session),
      ):
        enrolled.add(provider)
    except UserProviderKeyError:
      continue
  return frozenset(enrolled)


def _batch_capability_execution_context(
  *,
  app_state: Any,
  user_id: str,
  authenticated_session: GatewaySession | None,
  required_bind: CapabilityBind | None = None,
) -> tuple[CapabilityExecutionResolver, BoundCapabilityExecution]:
  """Resolve one exact server-owned batch execution before task admission."""

  actor_id = str(user_id or "").strip()
  if not actor_id:
    raise ValueError("batch user_id is required")
  gateway_config = getattr(app_state, "gateway_config", None)
  if gateway_config is None:
    raise RuntimeError("gateway batch capability configuration is unavailable")

  selection_policy = getattr(
    gateway_config,
    "model_selection_policy",
    None,
  )
  model_registry = getattr(
    gateway_config,
    "model_registry",
    None,
  )
  if not isinstance(selection_policy, ProductModelSelectionPolicy):
    raise RuntimeError(
      "batch model-selection policy is not configured"
    )
  if not isinstance(model_registry, ProductModelRegistry):
    raise RuntimeError(
      "batch product model registry is not configured"
    )

  tenant_id = str(getattr(gateway_config, "tenant_id", None) or "").strip()
  if not tenant_id:
    raise RuntimeError("tenant_id is required for capability-bound batch")

  service_admission = getattr(gateway_config, "service_admission", None)
  service_handles: dict[str, CredentialHandle] = {}
  user_handles: dict[str, CredentialHandle] = {}
  session_handle: CredentialHandle | None = None

  if authenticated_session is not None:
    if not isinstance(authenticated_session, GatewaySession):
      raise TypeError(
        "authenticated batch dispatch requires a GatewaySession"
      )
    session_owner = _session_owner_user_id(authenticated_session)
    if session_owner != actor_id:
      raise RuntimeError(
        "authenticated batch session owner does not match the batch user"
      )
    session_tenant = str(authenticated_session.tenant_id or "").strip()
    if session_tenant and session_tenant != tenant_id:
      raise RuntimeError("batch session tenant does not match gateway tenant")
    session_handle = authenticated_session.session_credential_handle
    if (
      authenticated_session.auth_config is not None
      and session_handle is None
    ):
      raise RuntimeError(
        "authenticated batch session credential provenance is missing"
      )
    if session_handle is not None:
      if session_handle.tenant_id != tenant_id:
        raise RuntimeError(
          "batch session credential tenant does not match gateway tenant"
        )
      if not isinstance(authenticated_session.auth_config, dict):
        raise RuntimeError(
          "selected batch session credential has no credential material"
        )
      if session_handle.principal == "user":
        user_handles[session_handle.provider] = session_handle
  try:
    if authenticated_session is None:
      try:
        risk_user_id = risk_user_id_for(actor_id)
      except RunOwnerUnresolved as exc:
        raise IdentityUnresolved(None) from exc
    else:
      risk_user_id = authenticated_session.risk_user_id
    if risk_user_id is None:
      raise IdentityUnresolved(None)
    # Legacy fallback identities carry 0. That is not a user-key lease: R4,
    # Bedrock, and owner-seat binds keep their service handles. A lease is
    # refused only when one is actually selected.
    positive_risk_user_id = (
      risk_user_id if type(risk_user_id) is int and risk_user_id >= 1 else None
    )
    # An authenticated session serves a provider the user has not enrolled from
    # its deployment handle (no lease is attempted). A sessionless dispatch has
    # no deployment fallback (N2): every provider stays a user-key handle, and
    # one with no enrolled key is the typed credential_unavailable at the lease.
    user_key_handles: dict[str, CredentialHandle] = {}
    if positive_risk_user_id is not None:
      if authenticated_session is None:
        key_providers = frozenset(USER_KEY_PROVIDERS)
      else:
        key_providers = _enrolled_batch_user_key_providers(
          risk_user_id=positive_risk_user_id,
          authenticated_session=authenticated_session,
        )
      user_key_handles = {
        provider: CredentialHandle(
          handle_id=user_key_handle_id(risk_user_id=positive_risk_user_id, provider=provider),
          provider=provider,
          principal="user",
          tenant_id=tenant_id,
          actor_id=actor_id,
        )
        for provider in USER_KEY_PROVIDERS
        if provider in key_providers
      }
  except UserProviderKeyError as exc:
    raise CapabilityResolutionError(
      "credential_unavailable",
      exc.user_message,
      capability_id=SESSION_DRIVER_CAPABILITY,
      model_key=required_bind.model_key if required_bind is not None else None,
    ) from exc
  for provider, handle in user_key_handles.items():
    user_handles.setdefault(provider, handle)

  def _deployment_served(provider: str) -> bool:
    # Only an authenticated session keeps the deployment handle for a provider
    # with no enrolled key; sessionless dispatch never does (N2).
    return (
      authenticated_session is not None
      and provider in USER_KEY_PROVIDERS
      and provider not in user_key_handles
    )

  for provider, handle in (
    getattr(gateway_config, "service_provider_handles", {}) or {}
  ).items():
    if (
      provider not in {*USER_KEY_PROVIDERS, "anthropic_bedrock"}
      or _deployment_served(provider)
      or (
        service_admission is not None
        and service_admission(handle, risk_user_id=risk_user_id)
      )
    ):
      service_handles[provider] = handle
  if session_handle is not None and session_handle.principal == "service":
    if (
      session_handle.provider not in {*USER_KEY_PROVIDERS, "anthropic_bedrock"}
      or _deployment_served(session_handle.provider)
      or (
        service_admission is not None
        and service_admission(
          session_handle,
          risk_user_id=risk_user_id,
          auth_config=authenticated_session.auth_config if authenticated_session is not None else None,
        )
      )
    ):
      service_handles[session_handle.provider] = session_handle
    else:
      session_handle = None
  for provider in service_handles:
    if provider in user_key_handles and user_handles.get(provider) == user_key_handles[provider]:
      del user_handles[provider]

  entitled_capabilities = frozenset(GATEWAY_EXECUTED_CAPABILITY_IDS)
  entitled_model_keys = frozenset(
    key
    for capability_id in entitled_capabilities
    if capability_id in selection_policy.capabilities
    for key in selection_policy.capabilities[capability_id].allowed_model_keys
  )

  auth_context = AuthContext(
    run_mode="batch",
    actor_id=actor_id,
    tenant_id=tenant_id,
    user_provider_handles=user_handles,
    service_provider_handles=service_handles,
    entitled_capabilities=entitled_capabilities,
    entitled_model_keys=entitled_model_keys,
    run_scoped_user_providers=frozenset(user_handles),
  )
  service_materializer = getattr(
    gateway_config,
    "service_auth_config_resolver",
    None,
  )
  adapter_resolver: CapabilityAdapterResolver | None = getattr(
    gateway_config,
    "capability_adapter_resolver",
    None,
  )
  if not callable(adapter_resolver):
    raise RuntimeError("batch capability adapter resolver is not configured")

  def _materialize(handle: CredentialHandle) -> MaterializedCredential:
    key_identity = parse_user_key_handle_id(handle.handle_id)
    if user_key_handles.get(handle.provider) == handle and key_identity is not None:
      try:
        lease = installed_user_key_pools().lease(
          risk_user_id=key_identity[0],
          provider=key_identity[1],
          context=_batch_user_key_context(authenticated_session),
        )
      except UserProviderKeyError as exc:
        raise CapabilityResolutionError(
          "credential_unavailable",
          exc.user_message,
          capability_id=SESSION_DRIVER_CAPABILITY,
          model_key=required_bind.model_key if required_bind is not None else None,
        ) from exc
      return MaterializedCredential(handle=handle, auth_config=lease.auth_config())
    if session_handle is not None and handle is session_handle:
      if authenticated_session is None:
        raise RuntimeError(
          "batch session credential material is unavailable"
        )
      auth_config = authenticated_session.auth_config
      if not isinstance(auth_config, dict):
        raise RuntimeError(
          "selected batch session credential has no credential material"
        )
      return MaterializedCredential(
        handle=handle,
        auth_config=auth_config,
      )
    if handle.principal != "service":
      raise RuntimeError(
        "non-session batch user credential handles are not supported"
      )
    if service_materializer is None:
      raise RuntimeError(
        f"batch service credential materializer is missing for {handle.provider}"
      )
    materialized = service_materializer(
      handle,
      user_scope=positive_risk_user_id,
    )
    if not isinstance(materialized, MaterializedCredential):
      raise RuntimeError(
        "batch service credential materializer must return MaterializedCredential"
      )
    if materialized.handle is not handle:
      raise RuntimeError(
        "batch service credential materializer returned a different handle"
      )
    return materialized

  resolver = CapabilityExecutionResolver(
    registry=model_registry,
    selection_policy=selection_policy,
    auth_context=auth_context,
    credential_materializer=_materialize,
    adapter_resolver=adapter_resolver,
    executable_capability_ids=GATEWAY_EXECUTED_CAPABILITY_IDS,
    trusted_channel=(
      authenticated_session.channel
      if authenticated_session is not None
      else None
    ),
    risk_user_id=positive_risk_user_id,
    user_key_handles=user_key_handles,
  )
  execution = (
    resolver.materialize_bind(required_bind)
    if required_bind is not None
    else resolver.resolve(SESSION_DRIVER_CAPABILITY)
  )
  if execution.bind.run_mode != "batch":
    raise RuntimeError("batch session.driver resolved with the wrong run mode")
  execution.validate()
  return resolver, execution


def build_service_batch_session(
  *,
  user_id: str,
  user_email: str | None,
  role: str,
  tenant_id: str | None,
  channel: str | None,
  session_driver_execution: BoundCapabilityExecution,
  risk_user_id: int | None = None,
  raw_user_id: str | None = None,
  user_slug: str | None = None,
  user_aliases: tuple[str, ...] | list[str] | None = None,
  identity_status: str | None = None,
  session_token: str | None = None,
  tool_callback_token_issuer: Any | None = None,
  tool_callback_binding_keeper: Any | None = None,
) -> GatewaySession:
  """Build the only parent session permitted for sessionless batch dispatch."""
  normalized_user_id = str(user_id or "").strip()
  if not normalized_user_id:
    raise ValueError("service batch user_id is required")
  normalized_risk_user_id = int(risk_user_id or 0)
  if normalized_risk_user_id <= 0:
    try:
      normalized_risk_user_id = int(normalized_user_id)
    except ValueError:
      normalized_risk_user_id = 0
  if normalized_risk_user_id < 0:
    normalized_risk_user_id = 0
  exact_role = require_exact_role(role)
  if not isinstance(
    session_driver_execution,
    BoundCapabilityExecution,
  ):
    raise TypeError(
      "service batch execution must be BoundCapabilityExecution"
    )
  session_driver_execution.validate()
  if session_driver_execution.bind.capability_id != SESSION_DRIVER_CAPABILITY:
    raise ValueError(
      "service batch execution must bind session.driver"
    )
  auth_config = dict(session_driver_execution.auth_config)
  if (
    str(auth_config.get("provider") or "").strip()
    != session_driver_execution.bind.provider
  ):
    raise ValueError(
      "service batch auth provider does not match its execution bind"
    )
  created_at = int(time.time())
  return GatewaySession(
    session_id=f"service_batch_{uuid.uuid4().hex}",
    api_key_hash=hashlib.sha256(
      f"service-batch:{normalized_user_id}".encode("utf-8")
    ).hexdigest(),
    created_at=created_at,
    expires_at=(
      created_at + _SERVICE_BATCH_SESSION_LIFETIME_SECONDS
    ),
    user_id=normalized_user_id,
    user_email=user_email,
    risk_user_id=normalized_risk_user_id,
    role=exact_role,
    kind="control",
    auth_config=auth_config,
    tenant_id=tenant_id,
    session_token=session_token,
    session_credential_handle=None,
    channel=channel,
    owner_user_id=normalized_user_id,
    raw_user_id=raw_user_id,
    user_slug=user_slug,
    user_aliases=tuple(user_aliases or (normalized_user_id,)),
    identity_status=identity_status,
    dispatch_scope=None,
    tool_callback_token_issuer=tool_callback_token_issuer,
    tool_callback_binding_keeper=tool_callback_binding_keeper,
  )


def _batch_parent_session(
  *,
  user_id: str,
  user_email: str | None,
  role: str,
  tenant_id: str | None,
  channel: str | None,
  authenticated_session: GatewaySession | None,
  session_driver_execution: BoundCapabilityExecution,
) -> GatewaySession:
  """Bind admitted batch authority to its canonical durable owner."""

  normalized_user_id = str(user_id or "").strip()
  if not normalized_user_id:
    raise ValueError("batch parent user_id is required")
  if (
    authenticated_session is not None
    and authenticated_session.user_id == normalized_user_id
  ):
    return authenticated_session
  callback_issuer = (
    authenticated_session.tool_callback_token_issuer
    if authenticated_session is not None
    else None
  )
  callback_keeper = (
    authenticated_session.tool_callback_binding_keeper
    if authenticated_session is not None
    else None
  )
  return build_service_batch_session(
    user_id=normalized_user_id,
    user_email=user_email,
    role=require_exact_role(role),
    tenant_id=tenant_id,
    channel=channel,
    session_driver_execution=session_driver_execution,
    risk_user_id=(
      authenticated_session.risk_user_id
      if authenticated_session is not None
      else None
    ),
    raw_user_id=(
      authenticated_session.raw_user_id
      if authenticated_session is not None
      else None
    ),
    user_slug=(
      authenticated_session.user_slug
      if authenticated_session is not None
      else None
    ),
    user_aliases=(
      authenticated_session.user_aliases
      if authenticated_session is not None
      else None
    ),
    identity_status=(
      authenticated_session.identity_status
      if authenticated_session is not None
      else None
    ),
    session_token=(
      authenticated_session.session_token
      if authenticated_session is not None and callback_issuer is None
      else None
    ),
    tool_callback_token_issuer=callback_issuer,
    tool_callback_binding_keeper=callback_keeper,
  )


async def _dispatch_batch_for_authenticated(
  request: Request,
  payload: dict[str, Any],
  authenticated: Any,
  *,
  dispatch_key: str,
  required_bind: CapabilityBind | None = None,
) -> dict[str, Any]:
  try:
    return await dispatch_batch_in_process(
      payload,
      app_state=request.app.state,
      user_id=_session_owner_user_id(authenticated),
      user_email=authenticated.user_email,
      channel=getattr(authenticated, "channel", None),
      authenticated_session=authenticated,
      dispatch_key=dispatch_key,
      required_bind=required_bind,
    )
  except _batch_backend(request.app.state).active_batch_error as exc:
    raise HTTPException(
      status_code=409,
      detail=str(exc),
    ) from exc
  except _BatchDispatchNotAdmitted as exc:
    raise HTTPException(
      status_code=exc.status_code,
      detail=exc.detail,
      headers=(
        {"X-Batch-Dispatch-Admitted": "false"}
        if exc.durable_rejection
        else None
      ),
    ) from exc
  except _BatchDispatchReconciliationError as exc:
    raise HTTPException(status_code=503, detail=str(exc)) from exc
  except CorpusReadinessGateError as exc:
    raise HTTPException(
      status_code=exc.status_code,
      detail=exc.to_payload(),
    ) from exc
  except (ApprovalLedgerUnavailable, ToolSettingsUnreadable, ToolSettingsStoreUnavailable):
    # The owner's approval and tool settings are read at admission: the
    # stores' own refusals reach the app's named handlers, not a 409.
    raise
  except RuntimeError as exc:
    raise HTTPException(status_code=409, detail=str(exc)) from exc
  except ValueError as exc:
    raise HTTPException(status_code=422, detail=str(exc)) from exc


async def dispatch_batch_in_process(
  payload: dict[str, Any],
  *,
  app_state: Any,
  user_id: str,
  dispatch_key: str,
  user_email: str | None = None,
  role: str | None = None,
  channel: str | None = None,
  authenticated_session: GatewaySession | None = None,
  required_bind: CapabilityBind | None = None,
) -> dict[str, Any]:
  if not isinstance(payload, dict):
    raise ValueError("batch spec must be an object")
  if not isinstance(dispatch_key, str) or not dispatch_key.strip():
    raise ValueError("batch dispatch requires a non-empty dispatch_key")
  exact_role = (
    require_exact_role(getattr(authenticated_session, "role", None))
    if authenticated_session is not None
    else require_exact_role(role)
  )
  if required_bind is not None:
    if not isinstance(required_bind, CapabilityBind):
      raise TypeError("required_bind must be CapabilityBind")
    if required_bind.capability_id != SESSION_DRIVER_CAPABILITY:
      raise ValueError("batch retry requires a session.driver bind")
    if required_bind.run_mode != "batch":
      raise ValueError("batch retry requires a batch-mode bind")
  dispatch_request_spec = deepcopy(payload)
  replay_registry = _batch_backend(app_state).registry_for_user(user_id)
  try:
    task_registry = _task_registry_for_state(app_state)
    replay = replay_registry.lookup_batch_dispatch(
      user_id=user_id,
      dispatch_key=dispatch_key,
      request_spec=dispatch_request_spec,
    )
    if replay is not None:
      if isinstance(replay, _batch_backend(app_state).dispatch_rejection_record):
        raise _BatchDispatchNotAdmitted(
          replay.status_code,
          replay.detail,
          durable_rejection=True,
        )
      return await _reconcile_batch_dispatch_replay(
        registry=replay_registry,
        task_registry=task_registry,
        app_state=app_state,
        user_id=user_id,
        batch_id=replay.batch_id,
      )
    await _reconcile_active_batches_before_fresh_admission(
      registry=replay_registry,
      task_registry=task_registry,
      app_state=app_state,
      user_id=user_id,
    )
  finally:
    replay_registry.close()
  gateway_config = getattr(app_state, "gateway_config", None)
  if (
    authenticated_session is not None
    and getattr(gateway_config, "credentials_resolver", None) is not None
    and not _has_active_credential(
      _authenticated_batch_auth_config(authenticated_session)
    )
  ):
    raise _BatchDispatchNotAdmitted(
      503,
      "authenticated batch credential unavailable",
    )
  try:
    (
      capability_execution_resolver,
      session_driver_execution,
    ) = await asyncio.to_thread(
      _batch_capability_execution_context,
      app_state=app_state,
      user_id=user_id,
      authenticated_session=authenticated_session,
      required_bind=required_bind,
    )
  except CapabilityResolutionError as exc:
    if exc.code == "credential_unavailable":
      raise _BatchDispatchNotAdmitted(503, str(exc)) from exc
    raise _BatchDispatchNotAdmitted(422, str(exc)) from exc
  except ValueError as exc:
    raise _BatchDispatchNotAdmitted(422, str(exc)) from exc
  except RuntimeError as exc:
    raise _BatchDispatchNotAdmitted(503, str(exc)) from exc
  try:
    payload, corpus_readiness = await require_corpus_readiness(
      payload,
      app_state=app_state,
    )
  except CorpusReadinessGateError as exc:
    if (
      exc.status_code != 422
      or exc.code not in _DURABLE_CORPUS_REJECTION_CODES
    ):
      raise
    rejection_registry = _batch_backend(app_state).registry_for_user(user_id)
    try:
      return await _record_or_reconcile_batch_dispatch_rejection(
        registry=rejection_registry,
        task_registry=_task_registry_for_state(app_state),
        app_state=app_state,
        user_id=user_id,
        dispatch_key=dispatch_key,
        request_spec=dispatch_request_spec,
        status_code=exc.status_code,
        detail=exc.to_payload(),
      )
    finally:
      rejection_registry.close()
  registry = _batch_backend(app_state).registry_for_user(user_id)
  try:
    task_registry = _task_registry_for_state(app_state)
    try:
      task_registry.assert_accepting()
    except RuntimeError as exc:
      raise _BatchDispatchNotAdmitted(409, str(exc)) from exc
    try:
      # The batch copies its user's approval_policy row at admission
      # (`acquire_batch` stores it) and keeps that copy for its whole life.
      async with launching_for_owner(
        getattr(app_state, "gateway_approval_store", None), user_id, entry="batch dispatch",
      ):
        batch_id = _acquire_and_start_batch(
          payload,
          app_state=app_state,
          registry=registry,
          task_registry=task_registry,
          dispatch_key=dispatch_key,
          dispatch_request_spec=dispatch_request_spec,
          user_id=user_id,
          user_email=user_email,
          role=exact_role,
          channel=channel,
          authenticated_session=authenticated_session,
          capability_execution_resolver=capability_execution_resolver,
          session_driver_execution=session_driver_execution,
        )
    except _batch_backend(app_state).dispatch_replay as exc:
      response = await _reconcile_batch_dispatch_replay(
        registry=registry,
        task_registry=task_registry,
        app_state=app_state,
        user_id=user_id,
        batch_id=int(exc.batch_id),
      )
      registry.close()
      return response
    except _batch_backend(app_state).dispatch_rejected as exc:
      raise _BatchDispatchNotAdmitted(
        exc.status_code,
        exc.detail,
        durable_rejection=True,
      ) from exc
    except _BatchDispatchValidationError as exc:
      response = await _record_or_reconcile_batch_dispatch_rejection(
        registry=registry,
        task_registry=task_registry,
        app_state=app_state,
        user_id=user_id,
        dispatch_key=dispatch_key,
        request_spec=dispatch_request_spec,
        status_code=exc.status_code,
        detail=exc.detail,
      )
      registry.close()
      return response
    response: dict[str, Any] = {
      "batch_id": batch_id,
      "status": "running",
      "replayed": False,
    }
    if corpus_readiness is not None:
      response["corpus_readiness"] = corpus_readiness
    return response
  except Exception:
    registry.close()
    raise


async def _record_or_reconcile_batch_dispatch_rejection(
  *,
  registry: BatchRegistryProtocol,
  task_registry: BatchTaskRegistry,
  app_state: Any,
  user_id: str,
  dispatch_key: str,
  request_spec: dict[str, Any],
  status_code: int,
  detail: Any,
) -> dict[str, Any]:
  outcome = registry.record_batch_dispatch_rejection(
    user_id=user_id,
    dispatch_key=dispatch_key,
    request_spec=request_spec,
    status_code=status_code,
    detail=detail,
  )
  if isinstance(outcome, _batch_backend(app_state).dispatch_rejection_record):
    raise _BatchDispatchNotAdmitted(
      outcome.status_code,
      outcome.detail,
      durable_rejection=True,
    )
  return await _reconcile_batch_dispatch_replay(
    registry=registry,
    task_registry=task_registry,
    app_state=app_state,
    user_id=user_id,
    batch_id=outcome.batch_id,
  )


async def _reconcile_active_batches_before_fresh_admission(
  *,
  registry: BatchRegistryProtocol,
  task_registry: BatchTaskRegistry,
  app_state: Any,
  user_id: str,
) -> None:
  for active in registry.list_active_batches(user_id):
    batch_id = int(active["batch_id"])
    if task_registry.has_admitted_batch(
      owner_user_id=user_id,
      batch_id=batch_id,
    ):
      continue
    _set_status_if_not_terminal(
      registry,
      batch_id,
      "failed",
      error="batch_dispatch_orphaned_before_fresh_admission",
    )
    digest = registry.get_batch_digest(batch_id)
    if str(digest.get("status") or "") not in _TERMINAL_BATCH_STATUSES:
      raise _BatchDispatchReconciliationError(
        "active orphan could not be terminalized before fresh admission"
      )
    try:
      await task_registry.publish_terminal_event(
        app_state=app_state,
        event=_batch_backend(app_state).terminal_event_payload(
          batch_id,
          digest,
        ),
      )
    except Exception:
      log.exception(
        "Fresh-admission orphan terminal publication failed batch_id=%s",
        batch_id,
      )


async def _reconcile_batch_dispatch_replay(
  *,
  registry: BatchRegistryProtocol,
  task_registry: BatchTaskRegistry,
  app_state: Any,
  user_id: str,
  batch_id: int,
) -> dict[str, Any]:
  digest = registry.get_batch_digest(batch_id)
  if (
    str(digest.get("status") or "") in _ACTIVE_BATCH_STATUSES
    and not task_registry.has_admitted_batch(
      owner_user_id=user_id,
      batch_id=batch_id,
    )
  ):
    _set_status_if_not_terminal(
      registry,
      batch_id,
      "failed",
      error="batch_dispatch_replay_orphaned_after_gateway_restart",
    )
    digest = registry.get_batch_digest(batch_id)
    if str(digest.get("status") or "") not in _TERMINAL_BATCH_STATUSES:
      raise _BatchDispatchReconciliationError(
        "orphaned batch replay could not be terminalized"
      )
    event = _batch_backend(app_state).terminal_event_payload(
      batch_id,
      digest,
    )
    try:
      await task_registry.publish_terminal_event(
        app_state=app_state,
        event=event,
      )
    except Exception:
      log.exception(
        "Orphaned replay terminal publication failed batch_id=%s",
        batch_id,
      )
  return {
    "batch_id": batch_id,
    "status": str(digest.get("status") or ""),
    "replayed": True,
  }


def batch_launch_approval_settings(registry: BatchRegistryProtocol, batch_id: int) -> ApprovalSettings:
  """The snapshot the batch row holds, parsed by the approval owner.

  A missing or malformed record is refused. This does not read the live file.
  Both launch entries (the detached `POST /batches` task and the CLI
  `run_batch` path through `run_acquired_batch`) pin what this returns.
  """

  try:
    return ApprovalSettings.from_record(registry.launch_approval_settings(batch_id))
  except RunSettingsError as exc:
    raise ApprovalSettingsPinError(
      f"Batch {batch_id} carries invalid approval settings ({exc}); "
      "re-run it from the start."
    ) from exc


def _acquire_and_start_batch(
  payload: dict[str, Any],
  *,
  app_state: Any,
  registry: BatchRegistryProtocol,
  task_registry: BatchTaskRegistry,
  dispatch_key: str,
  dispatch_request_spec: dict[str, Any],
  user_id: str,
  user_email: str | None,
  role: str,
  channel: str | None,
  authenticated_session: GatewaySession | None,
  capability_execution_resolver: Any,
  session_driver_execution: Any,
) -> int:
  """Atomically bridge durable admission to process-local task ownership.

  This is intentionally synchronous: gateway workers use one event loop per
  process, so no same-process replay can observe the admitted row before
  ``task_registry.start`` records its task.
  """

  parent_session = _batch_parent_session(
    user_id=user_id,
    user_email=user_email,
    role=role,
    tenant_id=str(
      getattr(app_state.gateway_config, "tenant_id", None) or ""
    ) or None,
    channel=channel,
    authenticated_session=authenticated_session,
    session_driver_execution=session_driver_execution,
  )
  if type(parent_session) is not GatewaySession:
    raise TypeError("batch admission parent must be exact GatewaySession")
  claim_signing_authority = getattr(
    app_state,
    "gateway_claim_signing_authority",
    None,
  )
  if type(claim_signing_authority) is not GatewayClaimSigningAuthority:
    raise RuntimeError(
      "batch admission claim-signing authority is unavailable"
    )
  claim_signer = claim_signing_authority.bind_user(
    user_id=parent_session.user_id,
    user_email=parent_session.user_email,
  )
  storage_root = getattr(app_state, "autonomous_storage_root", None)
  if not isinstance(storage_root, Path):
    raise RuntimeError("batch autonomous storage root is unavailable")
  skill_application = getattr(
    app_state,
    "gateway_skill_application",
    None,
  )
  if skill_application is None:
    raise RuntimeError("batch compiled skill application is unavailable")

  try:
    batch_id, _user_id, _user_email = _batch_backend(app_state).controller.acquire_batch_run(
      payload,
      registry=registry,
      host=socket.gethostname(),
      pid=os.getpid(),
      dispatch_key=dispatch_key,
      dispatch_request_spec=dispatch_request_spec,
      capability_bind=session_driver_execution.bind.to_json(),
      skill_application=skill_application,
      user_id=user_id,
      user_email=user_email,
    )
  except _batch_backend(app_state).dispatch_replay:
    raise
  except _batch_backend(app_state).dispatch_rejected:
    raise
  except BatchRetryUnrecordedChildren as exc:
    # The retry gate's answer about the stored state now, before anything is acquired.
    # A result stored later changes it, so it is answered and never recorded against
    # the dispatch key (the same standing as the active-batch 409).
    raise _BatchDispatchNotAdmitted(409, exc.detail()) from exc
  except BatchStoredRecordCorrupt as exc:
    # A corrupt record in the retry chain is internal state, never a client error.
    log.error("batch retry chain holds a corrupt stored record", exc_info=True)
    raise _BatchDispatchNotAdmitted(500, str(exc)) from exc
  except (TypeError, ValueError) as exc:
    raise _BatchDispatchValidationError(422, str(exc)) from exc
  # One decision, stamped on the batch's own durable owner session: this
  # process either owns the ledger a batch approval is recorded in or it does
  # not. Each run's route is folded from this scope at admission.
  approval_route = bind_session_approval_route(
    parent_session,
    getattr(app_state, "gateway_approval_store", None),
    getattr(app_state, "gateway_approval_policy", None),
  )
  scope = (
    BatchApprovalScope(
      batch_id=batch_id,
      owner_user_id=user_id,
      channel=channel,
      store=approval_route.store,
      policy=approval_route.policy,
      registry=task_registry.approval_projections,
    )
    if isinstance(approval_route, DurableLocalApprovalRoute)
    else None
  )

  run_id = f"batch_{batch_id}"

  def _create_batch_task() -> asyncio.Task[Any]:
    async def _captured_run_context_factory(
      *,
      task_id: str,
      session_driver_execution: BoundCapabilityExecution,
      admitted: AdmittedContext[ResolvedAuthority],
    ) -> Any:
      return await _batch_backend(app_state).open_captured_run_context(
        parent_session=parent_session,
        origin="batch" if scope is not None else "service",
        run_id=run_id,
        task_id=task_id,
        tool_call_id=None,
        session_driver_execution=session_driver_execution,
        admitted=admitted,
        claim_signer=claim_signer,
        storage_root=storage_root,
      )

    def _admit_stage_factory(plan: Any):
      from model_authority.selection import capture_selection_snapshot

      parent = root_context(
        parent_session,
        withheld_tools=frozenset(),
        research_file_id=plan.research_file_id,
        ticker=getattr(plan, "ticker", None),
        selection_snapshot=capture_selection_snapshot(
          capability_execution_resolver.selection_policy,
        ),
        selection_provenance=default_root_provenance(
          capability_execution_resolver.selection_policy,
        ),
      )
      return _batch_backend(app_state).stage_admitter(
        parent, capability_execution_resolver, skill_application.operation_catalog
      )

    launch_settings = batch_launch_approval_settings(registry, batch_id)

    async def _run_pinned_batch() -> Any:
      # The detached task is a headless run. Pin the row's launch snapshot
      # for its whole body, including every stage and a parked continuation,
      # so a later flip of the operator file cannot change a decision.
      with pin_approval_settings(launch_settings):
        return await _run_acquired_batch_containing_system_exit(
          _batch_backend(app_state).controller,
          batch_id,
          payload,
          registry=registry,
          _identity=(user_id, user_email),
          _on_finalize=None,
          capability_execution_resolver=capability_execution_resolver,
          session_driver_execution=session_driver_execution,
          captured_run_context_factory=(
            _captured_run_context_factory
          ),
          admit_stage_factory=_admit_stage_factory,
          skill_application=skill_application,
        )

    return asyncio.create_task(_run_pinned_batch())

  if scope is None:
    task = _create_batch_task()
  else:
    # asyncio tasks copy their creation context. Bind only for construction so
    # nested stages inherit this batch's approval scope without process globals.
    with bind_batch_approval_scope(scope):
      task = _create_batch_task()
  task_registry.start(
    owner_user_id=user_id,
    batch_id=batch_id,
    task=task,
    registry=registry,
    live_session=authenticated_session,
    app_state=app_state,
  )
  return batch_id


async def _run_acquired_batch_containing_system_exit(
  controller: Any,
  batch_id: int,
  payload: dict[str, Any],
  **kwargs: Any,
) -> Any:
  try:
    return await controller.run_acquired_batch(batch_id, payload, **kwargs)
  except SystemExit as exc:
    log.error(
      "Batch %s exited during in-process execution: %s",
      batch_id,
      exc,
    )
    return None


async def _complete_authorized_batch_cancellation(
  *,
  task_registry: BatchTaskRegistry,
  registry: BatchRegistryProtocol,
  projections: tuple[Any, ...],
  owner_user_id: str,
  batch_id: int,
  authenticated: Any,
  app_state: Any,
  progress: _BatchCancellationProgress,
) -> tuple[ApprovalActionError | None, dict[str, Any]]:
  """Finish quarantine and task teardown after the mutation boundary."""
  approval_error: ApprovalActionError | None = None
  cancel_records = registry.cancel_batch_children(batch_id)
  if any(item.requested for item in cancel_records):
    progress.boundary_crossed = True
  task = task_registry.get(owner_user_id=owner_user_id, batch_id=batch_id)
  if task is not None and not task.done():
    transitioned = registry.transition_status_if_current(
      batch_id,
      "cancelling",
      expected_statuses={"running"},
    )
    if transitioned is True:
      progress.boundary_crossed = True
  cancelled_task = await task_registry.cancel(
    owner_user_id=owner_user_id,
    batch_id=batch_id,
  )
  if cancelled_task:
    progress.boundary_crossed = True
  try:
    drained_projections = (
      await task_registry.approval_projections.snapshot_after_batch_drain(
        owner_user_id=owner_user_id,
        batch_id=batch_id,
      )
    )
  except asyncio.CancelledError:
    raise
  except Exception as exc:
    drained_projections = ()
    approval_error = ApprovalActionError(
      503,
      {"error": "Batch approval admission drain failed"},
    )
    log.exception(
      "Batch approval admission drain failed for batch %s",
      batch_id,
      exc_info=exc,
    )
  try:
    if projections:
      progress.boundary_crossed = True
    warning = await _deny_batch_pending_approvals_for_cancel(
      projections=projections,
      owner_user_id=owner_user_id,
      batch_id=batch_id,
      authenticated=authenticated,
      app_state=app_state,
      reason=BATCH_CANCELLED_REASON,
    )
    if approval_error is None:
      approval_error = warning
  except ApprovalActionError as exc:
    if approval_error is None:
      approval_error = exc
  except asyncio.CancelledError:
    raise
  except Exception:
    log.exception(
      "Unexpected batch approval cancellation quarantine failure for batch %s",
      batch_id,
    )
    if approval_error is None:
      approval_error = ApprovalActionError(
        503,
        {"error": "Batch approval cancellation quarantine failed"},
      )
  late_passes = 0
  late_seed = drained_projections
  while late_passes < 2:
    try:
      late_projections = task_registry.approval_projections.merge_projection_sets(
        late_seed,
        task_registry.approval_projections.snapshot_fenced_batch(
          owner_user_id=owner_user_id,
          batch_id=batch_id,
        ),
      )
    except asyncio.CancelledError:
      if approval_error is None:
        approval_error = ApprovalActionError(
          503,
          {"error": "Late batch approval quarantine was interrupted"},
        )
      break
    except Exception:
      log.exception(
        "Late batch approval quarantine snapshot failed for batch %s",
        batch_id,
      )
      if approval_error is None:
        approval_error = ApprovalActionError(
          503,
          {"error": "Late batch approval quarantine failed"},
        )
      break
    late_seed = ()
    if not late_projections:
      late_passes += 1
      if late_passes < 2:
        await asyncio.sleep(0)
      continue
    late_passes = 0
    try:
      progress.boundary_crossed = True
      warning = await _deny_batch_pending_approvals_for_cancel(
        projections=late_projections,
        owner_user_id=owner_user_id,
        batch_id=batch_id,
        authenticated=None,
        app_state=app_state,
        reason=BATCH_CANCELLED_REASON,
      )
      if approval_error is None:
        approval_error = warning
    except ApprovalActionError as exc:
      if approval_error is None:
        approval_error = exc
    except asyncio.CancelledError:
      if approval_error is None:
        approval_error = ApprovalActionError(
          503,
          {"error": "Late batch approval quarantine was interrupted"},
        )
    except Exception:
      log.exception(
        "Unexpected late batch approval quarantine failure for batch %s",
        batch_id,
      )
      if approval_error is None:
        approval_error = ApprovalActionError(
          503,
          {"error": "Late batch approval quarantine failed"},
        )
  try:
    task_registry.approval_projections.close_batch(
      owner_user_id=owner_user_id,
      batch_id=batch_id,
    )
  except asyncio.CancelledError:
    if approval_error is None:
      approval_error = ApprovalActionError(
        503,
        {"error": "Batch approval quarantine close was interrupted"},
      )
  except Exception:
    log.exception(
      "Batch approval quarantine close failed for batch %s",
      batch_id,
    )
    if approval_error is None:
      approval_error = ApprovalActionError(
        503,
        {"error": "Batch approval quarantine close failed"},
      )
  batch_digest = registry.get_batch_digest(batch_id)
  if str(batch_digest.get("status") or "") not in _TERMINAL_BATCH_STATUSES:
    transitioned = registry.transition_status_if_current(
      batch_id,
      "cancelled",
      expected_statuses=set(_ACTIVE_BATCH_STATUSES),
    )
    if transitioned is True:
      progress.boundary_crossed = True
    batch_digest = registry.get_batch_digest(batch_id)
    if str(batch_digest.get("status") or "") in _TERMINAL_BATCH_STATUSES:
      progress.boundary_crossed = True
  else:
    progress.boundary_crossed = True
  if str(batch_digest.get("status") or "") not in _TERMINAL_BATCH_STATUSES:
    raise RuntimeError("batch cancellation did not reach a terminal state")
  child_outcomes = [_render_child_cancel_outcome(item) for item in cancel_records]
  batch_digest = {**batch_digest, "child_outcomes": child_outcomes}
  terminal_event = _batch_backend(app_state).terminal_event_payload(
    batch_id,
    batch_digest,
  )
  await task_registry.publish_terminal_event(
    app_state=app_state,
    event=terminal_event,
  )
  return approval_error, batch_digest


async def _deny_batch_pending_approvals_for_cancel(
  *,
  projections: tuple[Any, ...],
  owner_user_id: str,
  batch_id: int,
  authenticated: Any | None,
  app_state: Any,
  reason: str,
) -> ApprovalActionError | None:
  run_id = f"batch_{int(batch_id)}"
  pending_entries: dict[str, tuple[Any, dict[str, Any]]] = {}
  releasable: dict[str, tuple[Any, dict[str, Any]]] = {}
  first_error: ApprovalActionError | None = None
  identity_warning: ApprovalActionError | None = None

  def _quarantine_unmatched_projection(
    projection: Any,
    pending_entry: dict[str, Any],
  ) -> None:
    pending_entry["status"] = "approval_received"
    pending_entry["_approval_cancelled"] = True
    approval_queue = projection.session.approval_queues.get(projection.approval_id)
    if approval_queue is not None and approval_queue.empty():
      try:
        approval_queue.put_nowait(
          {
            "approved": False,
            "allow_tool_type": False,
            "approval_id": projection.approval_id,
          }
        )
      except asyncio.QueueFull:
        pass

  def release_processed() -> None:
    for approval_id, (projection, pending_entry) in pending_entries.items():
      if approval_id in releasable:
        _release_cancelled_approval(
          target_session=projection.session,
          pending_entry=pending_entry,
          tool_call_id=projection.tool_call_id,
          approval_id=projection.approval_id,
        )
      else:
        _quarantine_unmatched_projection(projection, pending_entry)

  candidates = [
    projection
    for projection in projections
    if projection.run_id == run_id
  ]
  for projection in candidates:
    pending_entry = projection.session.pending_tools.get(projection.approval_id)
    if not isinstance(pending_entry, dict):
      pending_entry = {
        "approval_id": projection.approval_id,
        "nonce": projection.nonce,
        "status": "approval_pending",
      }
    pending_entries[projection.approval_id] = (projection, pending_entry)

  for projection in candidates:
    _, pending_entry = pending_entries[projection.approval_id]
    if projection.store is None or projection.policy is None:
      if first_error is None:
        first_error = ApprovalActionError(
          503,
          {"error": "Approval subsystem unavailable", "approval_id": projection.approval_id},
        )
      continue
    try:
      # The row's run_id and request_id both carry the batch's control run id.
      request_record = await projection.store.get(projection.approval_id)
      if request_record is None:
        request_record = getattr(projection, "request", None)
      expected_run_id = (
        str(request_record.run_id)
        if request_record is not None
        and approval_record_matches_projection(request_record, projection)
        else projection.run_id
      )
      result = await _cancel_pending_approval_and_unblock(
        target_session=projection.session,
        pending_entry=pending_entry,
        tool_call_id=projection.tool_call_id,
        nonce=projection.nonce,
        decider_id=(
          "gateway_shutdown"
          if authenticated is None
          else owner_user_id
        ),
        decider_role=(
          "system"
          if authenticated is None
          else getattr(authenticated, "role", None)
        ),
        reason=reason,
        app_state=app_state,
        authoritative_store=projection.store,
        authoritative_policy=projection.policy,
        expected_owner_user_id=projection.owner_user_id,
        expected_request_id=projection.run_id,
        expected_run_id=expected_run_id,
        expected_session_id=projection.session_id,
        expected_channel=projection.channel,
        release_queue=False,
      )
    except asyncio.CancelledError:
      release_processed()
      raise
    except ApprovalActionError as exc:
      if exc.payload.get("transitioned") is True:
        releasable[projection.approval_id] = (projection, pending_entry)
      if (
        exc.payload.get("code") == "cancellation_resolve_hook_failed"
        and exc.payload.get("transitioned") is True
      ):
        log.warning(
          "Batch %s cancellation follow-up hook failed after durable commit for %s; effects_done left false for redrive",
          batch_id,
          projection.approval_id,
        )
        continue
      if first_error is None:
        first_error = exc
      continue
    except Exception:
      if first_error is None:
        first_error = ApprovalActionError(
          503,
          {
            "error": "Batch approval cancellation quarantine failed",
            "approval_id": projection.approval_id,
          },
        )
      continue
    if result["identity_matches"]:
      releasable[projection.approval_id] = (projection, pending_entry)
    elif identity_warning is None:
      identity_warning = ApprovalActionError(
        409,
        {
          "error": "Batch approval durable identity mismatch quarantined",
          "approval_id": projection.approval_id,
        },
      )
  release_processed()
  if first_error is not None:
    raise first_error
  return identity_warning


async def _preflight_batch_approval_cancellation(
  *,
  projections: tuple[Any, ...],
) -> None:
  """Require the approval subsystem for every projection before mutating live state."""
  for projection in projections:
    if projection.store is None or projection.policy is None:
      raise ApprovalActionError(
        503,
        {"error": "Approval subsystem unavailable", "approval_id": projection.approval_id},
      )


def _authenticated_batch_auth_config(authenticated: Any) -> dict[str, Any] | None:
  auth_config = getattr(authenticated, "auth_config", None)
  if auth_config is None:
    return None
  to_dict = getattr(auth_config, "to_dict", None)
  if callable(to_dict):
    auth_config = to_dict()
  if not isinstance(auth_config, dict):
    raise HTTPException(status_code=503, detail="authenticated batch credential unavailable")
  return dict(auth_config)


def _has_active_credential(auth_config: dict[str, Any] | None) -> bool:
  if not auth_config:
    return False
  auth_mode = str(auth_config.get("auth_mode") or "").strip().lower()
  if auth_mode == "oauth":
    return bool(str(auth_config.get("auth_token") or "").strip())
  if auth_mode == "api":
    return bool(str(auth_config.get("api_key") or "").strip())
  return bool(
    str(auth_config.get("auth_token") or "").strip()
    or str(auth_config.get("api_key") or "").strip()
  )


def read_batch_for_user(
  batch_id: int, *, app_state: Any, user_id: str, top_n: int = 10,
) -> dict[str, Any]:
  registry = _batch_backend(app_state).registry_for_user(user_id)
  try:
    _require_batch_owner(registry, batch_id, user_id)
    return _batch_detail_payload(registry, batch_id, top_n=top_n)
  finally:
    registry.close()


def _retry_spec(
  batch_row: dict[str, Any],
  tickers: list[str],
  *,
  prior_batch_id: int | None = None,
  excluded_children: Sequence[str] = (),
) -> dict[str, Any]:
  # spec_json is written by the batch registry at admission (json.dumps of a dict in
  # BatchRegistry.acquire_batch), so a parse failure here is corrupt internal state,
  # never a client error.
  batch_id = batch_row.get("batch_id")
  effective_prior = prior_batch_id if prior_batch_id is not None else batch_id
  if type(effective_prior) is not int or effective_prior <= 0:
    raise HTTPException(status_code=500, detail=f"stored batch_id {effective_prior!r} is invalid")
  if batch_id is not None and (
    type(batch_id) is not int or batch_id <= 0 or effective_prior != batch_id
  ):
    raise HTTPException(status_code=500, detail="retry source does not match stored batch identity")
  try:
    spec = parse_stored_spec(batch_id, batch_row.get("spec_json"))
  except BatchStoredRecordCorrupt as exc:
    log.error("batch %s spec_json in registry is corrupt", batch_id, exc_info=True)
    raise HTTPException(status_code=500, detail=str(exc)) from exc
  if spec is None:
    raise HTTPException(status_code=500, detail=f"stored spec for batch {batch_id} is absent")
  spec = dict(spec)
  _set_retry_universe(spec, tickers)
  spec.pop("prior_batch_id", None)
  spec.pop("retry_child_keys", None)
  spec.pop("preserved_completed_children", None)
  spec.pop("excluded_children", None)
  spec["prior_batch_id"] = effective_prior
  if excluded_children:
    spec["excluded_children"] = list(excluded_children)
  return spec


def _batch_bind_from_row(
  batch_row: dict[str, Any],
) -> tuple[CapabilityBind | None, str | None]:
  """Return the prior batch's execution bind for same-admission retry.

  A prior row with no bind retries under the session's current bind (the authority
  a fresh dispatch of that batch gets); the second element records that on the
  response as ``"absent"``. A stored bind that does not parse is a corrupt record:
  the retry refuses rather than run under a different authority.
  """

  raw_bind = batch_row.get("capability_bind")
  if raw_bind is None:
    return None, "absent"
  try:
    return CapabilityBind.from_json(raw_bind), None
  except (TypeError, ValueError) as exc:
    log.error("batch %s durable capability bind is corrupt", batch_row.get("batch_id"), exc_info=True)
    raise HTTPException(
      status_code=500,
      detail=f"stored capability bind for batch {batch_row.get('batch_id')} is corrupt",
    ) from exc


def _set_retry_universe(spec: dict[str, Any], tickers: list[str]) -> None:
  prior_universe = spec.get("universe")
  prior_entries_by_ticker: dict[str, dict[str, Any]] = {}
  if isinstance(prior_universe, list):
    for entry in prior_universe:
      if isinstance(entry, dict):
        key = str(entry.get("ticker") or "").strip().upper()
        if key and key not in prior_entries_by_ticker:
          prior_entries_by_ticker[key] = dict(entry)
  rebuilt: list[Any] = []
  for ticker in tickers:
    key = str(ticker or "").strip().upper()
    preserved = prior_entries_by_ticker.get(key)
    rebuilt.append(dict(preserved) if preserved is not None else ticker)
  spec["universe"] = rebuilt
  requirements = spec.get(CORPUS_REQUIREMENTS_FIELD)
  if not isinstance(requirements, list):
    return
  retry_tickers = {str(ticker or "").strip().upper() for ticker in tickers}
  spec[CORPUS_REQUIREMENTS_FIELD] = [
    dict(requirement)
    for requirement in requirements
    if isinstance(requirement, dict)
    and str(requirement.get("ticker") or "").strip().upper() in retry_tickers
  ]


def _require_batch_owner(registry: BatchRegistryProtocol, batch_id: int, user_id: str) -> dict[str, Any]:
  try:
    digest = registry.get_batch_digest(batch_id)
  except KeyError as exc:
    raise HTTPException(status_code=404, detail="Batch not found") from exc
  # Tenant partition: a batch belongs to the user who dispatched it. Another
  # user's batch answers the same 404 as an absent id, so a caller cannot
  # learn that someone else's batch exists.
  if str(digest.get("user_id") or "") != str(user_id):
    raise HTTPException(status_code=404, detail="Batch not found")
  return digest


def _batch_detail_payload(registry: BatchRegistryProtocol, batch_id: int, *, top_n: int) -> dict[str, Any]:
  batch = registry.get_batch_digest(batch_id)
  return {
    "batch": batch,
    "child_outcomes": [
      _render_child_outcome(item) for item in registry.list_child_outcomes(batch_id)
    ],
    "verdict_matrix": registry.get_batch_verdict_matrix(batch_id),
    "candidates": registry.get_batch_candidates(batch_id, top_n),
    "proposals": registry.get_batch_proposals(batch_id),
    "failures": _annotate_batch_failures(registry.get_batch_failures(batch_id), batch=batch),
  }


def _annotate_batch_failures(failures: list[dict[str, Any]], *, batch: dict[str, Any]) -> list[dict[str, Any]]:
  return [_annotate_batch_failure(row, batch=batch) for row in failures]


def _annotate_batch_failure(row: dict[str, Any], *, batch: dict[str, Any]) -> dict[str, Any]:
  annotated = dict(row)
  if str(annotated.get("error") or "").strip() != "skipped_existing_unroutable":
    return annotated
  ticker = str(annotated.get("ticker") or "").strip().upper()
  annotated["repair_hint"] = (
    "This ticker already has a research file that could not be routed for this batch source. "
    "Rerun it by calling start_diligence_batch with gates.force_rerun_existing=true."
  )
  annotated["retry_spec"] = _force_rerun_retry_spec(batch, ticker=ticker)
  return annotated


def _force_rerun_retry_spec(batch: dict[str, Any], *, ticker: str) -> dict[str, Any]:
  try:
    spec = parse_stored_spec(batch.get("batch_id"), batch.get("spec_json"))
  except BatchStoredRecordCorrupt as exc:
    raise HTTPException(status_code=500, detail=str(exc)) from exc
  if spec is None:
    raise HTTPException(status_code=500, detail=f"stored spec for batch {batch.get('batch_id')} is absent")
  retry_spec = dict(spec)
  _set_retry_universe(retry_spec, [ticker] if ticker else [])
  gates_value = retry_spec.get("gates")
  gates = gates_value if isinstance(gates_value, dict) else {}
  retry_spec["gates"] = {**gates, "force_rerun_existing": True}
  retry_spec["force_rerun_existing"] = True
  return retry_spec


def _set_status_if_not_terminal(registry: BatchRegistryProtocol, batch_id: int, status: str, *, error: str | None = None) -> None:
  registry.transition_status_if_current(
    batch_id,
    status,
    expected_statuses=set(_ACTIVE_BATCH_STATUSES),
    error=error,
  )


def _require_batch_user_event_bus(app_state: Any) -> object:
  user_event_bus = getattr(app_state, "user_event_bus", None)
  if user_event_bus is None:
    raise RuntimeError("batch terminal event bus authority is unavailable")
  return user_event_bus


async def _publish_batch_terminal_event_for_user(
  user_event_bus: object,
  event: dict[str, Any],
  *,
  user_id: str,
) -> bool:
  batch_id = event.get("batch_id")
  control_run_id = str(event.get("control_run_id") or f"batch_{batch_id}")
  payload = dict(event)
  payload.setdefault("type", "run_state_changed")
  payload.setdefault("run_id", control_run_id)
  payload.setdefault("control_run_id", control_run_id)
  payload.setdefault("ts", time.time())
  publish_terminal: _PublishBatchTerminalEvent | None = getattr(
    user_event_bus,
    "publish_terminal_if_absent",
    None,
  )
  if not callable(publish_terminal):
    raise RuntimeError("batch terminal event bus authority is unavailable")
  return await publish_terminal(
    user_id,
    control_run_id,
    payload,
  )


async def _publish_batch_terminal_event(
  app_state: Any,
  event: dict[str, Any],
) -> bool | None:
  user_event_bus = _require_batch_user_event_bus(app_state)
  user_id = str(event.get("user_id") or "").strip()
  if not user_id:
    return None
  return await _publish_batch_terminal_event_for_user(
    user_event_bus,
    event,
    user_id=user_id,
  )


def terminal_batch_event_for_user(
  run_id: str,
  *,
  app_state: Any,
  user_id: str,
) -> dict[str, Any] | None:
  if not run_id.startswith("batch_"):
    return None
  raw_batch_id = run_id.removeprefix("batch_")
  if not raw_batch_id.isdigit() or str(int(raw_batch_id)) != raw_batch_id:
    raise HTTPException(status_code=404, detail="Run not found")
  batch_id = int(raw_batch_id)
  if batch_id < 1:
    raise HTTPException(status_code=404, detail="Run not found")
  detail = read_batch_for_user(batch_id, app_state=app_state, user_id=user_id)
  batch = detail.get("batch")
  if not isinstance(batch, dict):
    raise HTTPException(status_code=503, detail="Batch event authority unavailable")
  status = str(batch.get("status") or "").strip().lower()
  if status not in _TERMINAL_BATCH_STATUSES:
    return None
  return _batch_backend(app_state).terminal_event_payload(
    batch_id,
    batch,
  )




def _batch_workflow_catalog(app_state: Any) -> dict[str, Any]:
  skill_application = getattr(
    app_state,
    "gateway_skill_application",
    None,
  )
  if skill_application is None:
    raise RuntimeError("batch compiled skill application is unavailable")
  workflows = _batch_backend(app_state).controller.batch_workflow_catalog(
    skill_application=skill_application,
  )
  if type(workflows) is not dict:
    raise TypeError("batch workflow catalog must be an exact dict")
  return workflows




def _required_batch_dispatch_key(request: Request) -> str:
  raw_key = request.headers.get("Idempotency-Key")
  if raw_key is None:
    raise HTTPException(
      status_code=400,
      detail="Idempotency-Key is required for batch dispatch",
    )
  if (
    not raw_key
    or raw_key != raw_key.strip()
    or len(raw_key) > 128
    or any(ord(character) < 33 or ord(character) > 126 for character in raw_key)
  ):
    raise HTTPException(
      status_code=422,
      detail="Idempotency-Key must contain 1-128 visible ASCII characters",
    )
  return raw_key


def _task_registry(request: Request) -> BatchTaskRegistry:
  return _task_registry_for_state(request.app.state)


def _task_registry_for_state(app_state: Any) -> BatchTaskRegistry:
  registry = getattr(app_state, "batch_task_registry", None)
  if registry is None:
    registry = BatchTaskRegistry()
    app_state.batch_task_registry = registry
  return registry


__all__ = [
  "BatchBackend",
  "BatchDispatchRejectedError",
  "BatchDispatchReplayError",
  "BatchTaskRegistry",
  "build_batches_router",
  "dispatch_batch_in_process",
  "read_batch_for_user",
]
