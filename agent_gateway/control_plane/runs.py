from __future__ import annotations

from typing import Any, cast

from fastapi import APIRouter, Body, HTTPException, Query, Request, Response
from agent_gateway.autonomous_capability_handoff import AutonomousLaunchAdmissionRefused
from agent_gateway.approval_route import bind_session_approval_route
from agent_gateway.approvals import (
  ApprovalActionError,
  _cancel_pending_approval_and_unblock,
)
from agent_gateway.approval_store import RUN_CANCELLED_REASON, ApprovalLedgerUnavailable
from agent_gateway.autonomous_runner import AutonomousRegistry, AutonomousTask
from agent_gateway.autonomous_runner_start import DuplicateControlRunId
from agent_gateway.session import AuthManager
from agent_gateway.named_refusal import NamedRefusal
from agent_gateway.tool_settings_store import ToolSettingsStoreUnavailable, ToolSettingsUnreadable
from agent_gateway.control_run_lifecycle import is_control_run_active_state


from .runs_helpers import (  # noqa: F401
  ChatRunResponse,
  AutonomousRunResponse,
  ChatMessage,
  ChatDispatchRequest,
  AutonomousDispatchRequest,
  ControlRunDispatchRequest,
  AutonomousDispatchResponse,
  ChatDispatchResponse,
  RunDispatchResponse,
  RunResponse,
  RunsListResponse,
  RunLogsResponse,
  ChatContinuationRequest,
  AutonomousRunMessageRequest,
  AutonomousResumeRequest,
  RunMessageRequest,
  RunEnvelopeResponse,
  AutonomousRunNotFound,
  cancel_autonomous_run,
  dispatch_autonomous_run,
  list_autonomous_runs,
  pause_autonomous_run,
  read_autonomous_run,
  resume_autonomous_run as resume_owned_run,
  send_autonomous_operator_message,
  _require_bearer_session,
  _autonomous_state,
  _chat_run_from_session,
  _chat_session_has_run_activity,
  _autonomous_run_from_task,
  _autonomous_run_id_claimed,
  _chat_session_for_user,
  _message_delivery_target,
  _owned_autonomous_run,
  _require_autonomous_registry,
  _autonomous_task_for_user,
  _render_log_line,
  _session_matches_owner,
  _session_owner_user_id,
  _normalize_channel,
  _run_channel_matches,
  _require_run_channel,
  _require_autonomous_channel,
  _validated_dispatch_scope,
)
from .runs_resume_helpers import (  # noqa: F401
  _build_autonomous_resume_context,
)
from .runs_chat_helpers import (
  _require_control_session,
  _require_chat_session_for_run,
  _run_state_event,
  _refuse_message_to_ended_chat_run,
  _latest_user_message_content,
  _control_message_id,
  _has_parent_message_event,
  _publish_control_event,
  _cleanup_run_buffer,
  _cancel_control_chat_background_tasks,
  cleanup_control_chat_tasks,
  _dispatch_control_chat_turn,
)


async def _cancel_chat_pending_approval(
  *,
  session: Any,
  tool_call_id: str,
  pending_entry: dict[str, Any],
  authenticated: Any,
  owner_user_id: str,
  app_state: Any,
) -> None:
  """Cancel one pending chat approval through the lifecycle cancel, never a vote."""
  store = getattr(app_state, "gateway_approval_store", None)
  policy = getattr(app_state, "gateway_approval_policy", None)
  if store is None or policy is None:
    raise ApprovalActionError(503, {"error": "Approval subsystem unavailable"})
  approval_id = str(pending_entry.get("approval_id") or "")
  durable = await store.get(approval_id)
  if durable is None:
    raise ApprovalActionError(
      404,
      {"error": "Approval request not found", "approval_id": approval_id},
    )
  await _cancel_pending_approval_and_unblock(
    target_session=session,
    pending_entry=pending_entry,
    tool_call_id=tool_call_id,
    nonce=str(pending_entry.get("nonce") or ""),
    decider_id=owner_user_id,
    decider_role=getattr(authenticated, "role", None),
    reason=RUN_CANCELLED_REASON,
    app_state=app_state,
    authoritative_store=store,
    authoritative_policy=policy,
    expected_owner_user_id=durable.user_id,
    expected_request_id=durable.request_id,
    expected_run_id=durable.run_id,
    expected_session_id=durable.session_id,
    expected_channel=durable.channel,
  )


async def _durable_parked_chat_approvals(
  *,
  session: Any,
  owner_user_id: str,
  app_state: Any,
  listed_approval_ids: set[str],
) -> list[tuple[str, dict[str, Any]]]:
  """Durable parked approvals of this chat run; `ApprovalPark` pops `pending_tools`."""
  store = getattr(app_state, "gateway_approval_store", None)
  if store is None:
    return []
  return [
    (parked.tool_call_id, {"approval_id": parked.approval_id, "nonce": ""})
    for parked in await store.list_parked_requests(owner_user_id)
    if parked.session_id == session.session_id and parked.approval_id not in listed_approval_ids
  ]


def _raise_collected_cancel_approval_error(
  approval_error: Exception | None,
  *,
  subject: str,
) -> None:
  """Re-raise an approval error collected while the run cancel still ran."""
  if isinstance(approval_error, ApprovalActionError):
    raise HTTPException(
      status_code=approval_error.status_code,
      detail=approval_error.payload,
    ) from approval_error
  if approval_error is not None:
    raise HTTPException(
      status_code=503,
      detail={
        "error": f"{subject} was cancelled but pending approval settlement failed",
      },
    ) from approval_error


def build_runs_router(
  *,
  auth: AuthManager,
  autonomous_registry: AutonomousRegistry | None = None,
  dispatch_scope_validator: Any | None = None,
) -> APIRouter:
  router = APIRouter(prefix="/runs")

  @router.post("", response_model=RunDispatchResponse)
  async def dispatch_run(
    request: Request,
    payload: ControlRunDispatchRequest,
    http_response: Response,
  ) -> RunDispatchResponse:
    authenticated = _require_bearer_session(request, auth)
    owner_user_id = _session_owner_user_id(authenticated)
    if payload.kind == "chat":
      _require_control_session(authenticated)
      requested_channel = _normalize_channel(payload.channel)
      session_channel = _normalize_channel(authenticated.channel)
      # Auth: the session's channel comes from the gateway key it was minted with
      # (CP4, auth.py ChannelMismatchError), so it cannot dispatch a run into another channel.
      if session_channel is not None and requested_channel is not None and session_channel != requested_channel:
        raise HTTPException(status_code=401, detail="Channel mismatch")
      channel = session_channel or requested_channel
      context: dict[str, Any] = dict(payload.context or {})
      if channel is not None:
        context["channel"] = channel
      # The control session's run attribution is the dispatched run's claim.
      context["run"] = dict(authenticated.run_attribution)
      stage_skill_route: dict[str, str] | None = None
      if payload.skill is not None:
        context["skill"] = payload.skill
        stage_skill_route = {
          "route_kind": "stage",
          "skill_name": payload.skill,
        }
        context["stage_skill_route"] = dict(stage_skill_route)
      if payload.ticker is not None:
        context["ticker"] = payload.ticker
      dispatch_scope = await _validated_dispatch_scope(
        payload.dispatch_scope,
        session=authenticated,
        validator=dispatch_scope_validator,
      )
      if dispatch_scope is not None:
        context["dispatch_scope"] = dispatch_scope
        context["portfolio_name"] = dispatch_scope["portfolio_name"]

      chat_session = auth.session_store.create_session(
        api_key_hash=authenticated.api_key_hash,
        user_id=owner_user_id,
        user_email=authenticated.user_email,
        risk_user_id=authenticated.risk_user_id,
        role=authenticated.role,
        capabilities=authenticated.capabilities,
        kind="chat",
        auth_config=authenticated.auth_config,
        model_entitled_capabilities=authenticated.model_entitled_capabilities,
        model_entitled_keys=authenticated.model_entitled_keys,
        enrolled_user_key_providers=authenticated.enrolled_user_key_providers,
        unavailable_user_key_providers=authenticated.unavailable_user_key_providers,
        tenant_id=authenticated.tenant_id,
        session_credential_handle=authenticated.session_credential_handle,
        allow_service_for_interactive=(
          authenticated.allow_service_for_interactive
        ),
      )
      # A dispatched run is an agent's session, never a human at a product door.
      chat_session.caller_kind = "agent"
      chat_session.metered_pending_provider = authenticated.metered_pending_provider
      chat_session.owner_user_id = owner_user_id
      chat_session.raw_user_id = authenticated.user_id
      chat_session.user_slug = getattr(authenticated, "user_slug", None)
      chat_session.user_aliases = tuple(getattr(authenticated, "user_aliases", ()) or (owner_user_id,))
      chat_session.identity_status = getattr(authenticated, "identity_status", None)
      chat_session.channel = channel
      chat_session.run_attribution = dict(authenticated.run_attribution)
      chat_session.is_public = channel == "public"
      bind_session_approval_route(
        chat_session,
        getattr(request.app.state, "gateway_approval_store", None),
        getattr(request.app.state, "gateway_approval_policy", None),
      )
      chat_session.initial_message = payload.message
      chat_session.stage_skill_route = (
        dict(stage_skill_route) if stage_skill_route is not None else None
      )
      if dispatch_scope is not None:
        chat_session.dispatch_scope = dispatch_scope

      try:
        # The bearer lands on the session first: the dispatcher injects it as
        # MCP meta.session_token for producer tools during the turn.
        chat_session_token = auth.issue_token(chat_session)
        run = await _dispatch_control_chat_turn(
          request=request,
          session=chat_session,
          messages=[ChatMessage(role="user", content=payload.message)],
          request_id=None,
          context=context,
          model_key=payload.model_key,
          effort=payload.effort,
          catalog_revision=payload.catalog_revision,
          deadline_sec=payload.deadline_sec,
        )
        response = ChatDispatchResponse(
          run=run,
          chat_session_token=chat_session_token,
          chat_session_id=chat_session.session_id,
          chat_session_expires_at=chat_session.expires_at,
        )
      except BaseException:
        await auth.session_store.expire_session_async(chat_session.session_id)
        raise
      http_response.headers["Cache-Control"] = "private, no-store"
      return response

    _require_control_session(authenticated)
    requested_channel = _normalize_channel(payload.channel)
    session_channel = _normalize_channel(authenticated.channel)
    # Auth: the session's channel comes from the gateway key it was minted with
    # (CP4, auth.py ChannelMismatchError), so it cannot dispatch a run into another channel.
    if session_channel is not None and requested_channel is not None and session_channel != requested_channel:
      raise HTTPException(status_code=401, detail="Channel mismatch")
    channel = session_channel or requested_channel
    registry = _require_autonomous_registry(autonomous_registry)
    try:
      return await dispatch_autonomous_run(
        registry,
        authenticated,
        request.app.state,
        cast(AutonomousDispatchRequest, payload),
        channel=channel,
        control_run_id=None,
        dispatch_scope_validator=dispatch_scope_validator,
      )
    except HTTPException:
      raise
    except DuplicateControlRunId as exc:
      raise HTTPException(status_code=409, detail=str(exc)) from exc
    except AutonomousRunNotFound as exc:
      raise HTTPException(status_code=404, detail="Run not found") from exc
    except AutonomousLaunchAdmissionRefused as exc:
      raise HTTPException(status_code=exc.http_status, detail=exc.payload()) from exc
    except ValueError as exc:
      raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NamedRefusal as exc:
      raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc
    except (ApprovalLedgerUnavailable, ToolSettingsUnreadable, ToolSettingsStoreUnavailable):
      # The owner's approval and tool settings are read at launch: the stores'
      # own refusals reach the app's named handlers, not a 500.
      raise
    except RuntimeError as exc:
      raise HTTPException(status_code=500, detail=str(exc)) from exc

  @router.post("/{control_run_id}/messages", response_model=RunEnvelopeResponse)
  async def continue_chat_run(
    request: Request,
    control_run_id: str,
    payload: RunMessageRequest = Body(...),
  ) -> RunEnvelopeResponse:
    authenticated = _require_bearer_session(request, auth)
    owner_user_id = _session_owner_user_id(authenticated)
    delivery_target = _message_delivery_target(
      auth,
      autonomous_registry,
      control_run_id,
      owner_user_id,
    )
    if isinstance(delivery_target, AutonomousTask):
      _require_control_session(authenticated)
      if not isinstance(payload, AutonomousRunMessageRequest):
        raise HTTPException(status_code=422, detail="Autonomous runs require message")
      registry = _require_autonomous_registry(autonomous_registry)
      try:
        if delivery_target.job_id is not None and is_control_run_active_state(
          _autonomous_state(delivery_target.state)
        ):
          _require_autonomous_channel(delivery_target, authenticated.channel)
          raise NamedRefusal(
            "autonomous_run_job_bound",
            f"Run belongs to job {delivery_target.job_id}; use hank job steer {delivery_target.job_id}",
            transport="conflict",
          )
        return await send_autonomous_operator_message(
          registry,
          authenticated,
          request.app.state,
          control_run_id,
          payload,
        )
      except HTTPException:
        raise
      except AutonomousRunNotFound as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
      except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
      except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
      except NamedRefusal as exc:
        raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc
      except (ApprovalLedgerUnavailable, ToolSettingsUnreadable, ToolSettingsStoreUnavailable):
        # Resuming a parked run reads the owner's approval and tool settings.
        raise
      except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    target_session = delivery_target
    _require_chat_session_for_run(authenticated, target_session)
    if not isinstance(payload, ChatContinuationRequest):
      raise HTTPException(status_code=422, detail="Chat runs require messages")

    context = dict(payload.context or {})
    if target_session.channel is not None:
      context["channel"] = target_session.channel
    context["run"] = dict(target_session.run_attribution)
    dispatch_scope = getattr(target_session, "dispatch_scope", None)
    if isinstance(dispatch_scope, dict):
      context["dispatch_scope"] = dict(dispatch_scope)
      portfolio_name = dispatch_scope.get("portfolio_name")
      if isinstance(portfolio_name, str) and portfolio_name.strip():
        context["portfolio_name"] = portfolio_name
    latest_user_message = _latest_user_message_content(list(payload.messages))
    message_id = _control_message_id(payload.request_id) if latest_user_message is not None else None
    if message_id is not None and _has_parent_message_event(target_session, message_id):
      return RunEnvelopeResponse(
        run=_chat_run_from_session(target_session),
        message_id=message_id,
        delivery_status="duplicate",
      )
    # The lifecycle owner says from which states a chat takes a next message; a state that ends
    # the run is refused here, and a follower of the run stops at the same states.
    _refuse_message_to_ended_chat_run(control_run_id, _chat_run_from_session(target_session).state)
    run = await _dispatch_control_chat_turn(
      request=request,
      session=target_session,
      messages=list(payload.messages),
      request_id=message_id or payload.request_id,
      context=context,
      model_key=payload.model_key,
      effort=payload.effort,
      catalog_revision=payload.catalog_revision,
      deadline_sec=payload.deadline_sec,
      record_parent_message=True,
    )
    return RunEnvelopeResponse(
      run=run,
      message_id=message_id,
      delivery_status="delivered" if message_id is not None else None,
    )

  @router.post("/{control_run_id}/resume", response_model=AutonomousDispatchResponse)
  async def resume_autonomous_run(
    request: Request,
    control_run_id: str,
    payload: AutonomousResumeRequest | None = Body(default=None),
  ) -> AutonomousDispatchResponse:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)

    registry = _require_autonomous_registry(autonomous_registry)
    registry.set_user_event_bus(getattr(request.app.state, "user_event_bus", None))
    try:
      record = _owned_autonomous_run(registry, control_run_id, owner_user_id)
    except AutonomousRunNotFound as exc:
      raise HTTPException(status_code=404, detail="Run not found") from exc
    _require_autonomous_channel(record, authenticated.channel)
    try:
      return await resume_owned_run(
        registry,
        authenticated,
        request.app.state,
        control_run_id,
        payload or AutonomousResumeRequest(),
        successor_control_run_id=None,
      )
    except ValueError as exc:
      raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NamedRefusal as exc:
      raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc
    except (ApprovalLedgerUnavailable, ToolSettingsUnreadable, ToolSettingsStoreUnavailable):
      # The resume reads the owner's approval and tool settings as the launch does.
      raise
    except RuntimeError as exc:
      raise HTTPException(status_code=500, detail=str(exc)) from exc

  @router.post("/{control_run_id}/pause", response_model=AutonomousRunResponse)
  async def pause_run(request: Request, control_run_id: str) -> AutonomousRunResponse:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)
    registry = _require_autonomous_registry(autonomous_registry)
    try:
      record = _owned_autonomous_run(registry, control_run_id, owner_user_id)
    except AutonomousRunNotFound as exc:
      raise HTTPException(status_code=404, detail="Run not found") from exc
    _require_autonomous_channel(record, authenticated.channel)
    try:
      return await pause_autonomous_run(
        registry, authenticated, request.app.state, control_run_id,
      )
    except NamedRefusal as exc:
      to_detail = getattr(exc, "to_detail", None)
      detail = to_detail() if callable(to_detail) else str(exc)
      raise HTTPException(status_code=exc.http_status, detail=detail) from exc

  @router.get("", response_model=RunsListResponse)
  async def list_runs(
    request: Request,
    state: str | None = Query(default=None),
    kind: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
  ) -> RunsListResponse:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)
    if kind is not None and kind not in {"chat", "autonomous"}:
      return RunsListResponse(runs=[])

    runs: list[RunResponse] = []
    if kind in {None, "chat"}:
      runs.extend(
        _chat_run_from_session(session)
        for session in auth.session_store.visible_sessions_snapshot()
        if (
          session.kind == "chat"
          and _session_matches_owner(session, owner_user_id)
          and _run_channel_matches(session.channel, authenticated.channel)
          and _chat_session_has_run_activity(session)
        )
      )
    if kind in {None, "autonomous"} and autonomous_registry is not None:
      runs.extend(
        await list_autonomous_runs(
          autonomous_registry,
          authenticated,
          request.app.state,
          channel=authenticated.channel,
        )
      )
    if state is not None:
      runs = [run for run in runs if run.state == state]
    runs.sort(key=lambda run: run.started_at, reverse=True)
    return RunsListResponse(runs=runs[:limit])

  @router.get("/{control_run_id}", response_model=RunResponse)
  async def get_run(request: Request, control_run_id: str) -> RunResponse:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)
    if control_run_id.startswith("bg_") or _autonomous_run_id_claimed(autonomous_registry, control_run_id):
      registry = _require_autonomous_registry(autonomous_registry)
      try:
        record = _owned_autonomous_run(registry, control_run_id, owner_user_id)
        _require_autonomous_channel(record, authenticated.channel)
        return await read_autonomous_run(
          registry, authenticated, request.app.state, control_run_id,
        )
      except AutonomousRunNotFound as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    session = _chat_session_for_user(auth, control_run_id, owner_user_id)
    _require_run_channel(session.channel, authenticated.channel)
    return _chat_run_from_session(session)

  @router.get("/{control_run_id}/logs", response_model=RunLogsResponse)
  async def get_run_logs(
    request: Request,
    control_run_id: str,
    tail: int = Query(default=200, ge=0, le=5000),
  ) -> RunLogsResponse:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)
    if control_run_id.startswith("bg_") or _autonomous_run_id_claimed(autonomous_registry, control_run_id):
      registry = _require_autonomous_registry(autonomous_registry)
      record = _autonomous_task_for_user(registry, control_run_id, owner_user_id)
      _require_autonomous_channel(record, authenticated.channel)
      logs = registry.logs(record.task_id, tail=tail)
      total_lines = int(logs.get("total_lines", 0) or 0)
      return RunLogsResponse(
        run_id=record.control_run_id,
        log_lines=list(logs.get("lines", [])),
        more_available=total_lines > tail,
      )
    session = _chat_session_for_user(auth, control_run_id, owner_user_id)
    _require_run_channel(session.channel, authenticated.channel)
    total_events = len(session.event_history)
    events = session.event_history.snapshot(tail=tail)
    return RunLogsResponse(
      run_id=session.session_id,
      log_lines=[_render_log_line(event) for event in events],
      more_available=total_events > tail,
    )

  @router.delete("/{control_run_id}", response_model=RunResponse)
  async def delete_run(request: Request, control_run_id: str) -> RunResponse:
    authenticated = _require_bearer_session(request, auth)
    _require_control_session(authenticated)
    owner_user_id = _session_owner_user_id(authenticated)
    if not control_run_id.startswith("bg_"):
      session = auth.session_store.get_session(control_run_id)
      if session is not None:
        if session.kind != "chat" or not _session_matches_owner(session, owner_user_id):
          raise HTTPException(status_code=404, detail="Run not found")
        _require_run_channel(session.channel, authenticated.channel)
        arrival = _chat_run_from_session(session)
        if not is_control_run_active_state(arrival.state):
          # Nothing of this run is live: the cancel stops nothing and answers the run's own
          # terminal state, never a `cancelled` written over a turn that already ended.
          return arrival
        pending_snapshot = [
          (str(entry.get("tool_call_id") or ""), entry)
          for entry in session.pending_tools.values()
          if entry.get("approval_id")
        ]
        approval_error: Exception | None = None
        try:
          pending_snapshot.extend(
            await _durable_parked_chat_approvals(
              session=session,
              owner_user_id=owner_user_id,
              app_state=request.app.state,
              listed_approval_ids={entry["approval_id"] for _, entry in pending_snapshot},
            )
          )
        except Exception as exc:
          approval_error = exc
        for tool_call_id, pending_entry in pending_snapshot:
          try:
            await _cancel_chat_pending_approval(
              session=session,
              tool_call_id=tool_call_id,
              pending_entry=pending_entry,
              authenticated=authenticated,
              owner_user_id=owner_user_id,
              app_state=request.app.state,
            )
          except Exception as exc:
            if approval_error is None:
              approval_error = exc

        cancelled_event = _run_state_event(control_run_id, "cancelled")
        session.event_history.append(cancelled_event)
        await _publish_control_event(
          request.app.state,
          session,
          control_run_id,
          cancelled_event,
          scope=session.incarnation,
        )
        await _cancel_control_chat_background_tasks(
          session,
          settle_timeout=0.05 if pending_snapshot else 0.0,
        )
        await auth.session_store.expire_session_async(control_run_id)
        # Expiry is what stops a turn dispatched through `/chat`; the answer is the state
        # after the cancel acted, not the live turn it was about to stop.
        run = _chat_run_from_session(session)
        await _cleanup_run_buffer(
          request.app.state,
          session,
          control_run_id,
        )
        _raise_collected_cancel_approval_error(approval_error, subject="Chat run")
        return run
    registry = _require_autonomous_registry(autonomous_registry)
    try:
      record = _owned_autonomous_run(registry, control_run_id, owner_user_id)
    except AutonomousRunNotFound as exc:
      raise HTTPException(status_code=404, detail="Run not found") from exc
    _require_autonomous_channel(record, authenticated.channel)
    try:
      return await cancel_autonomous_run(
        registry, authenticated, request.app.state, control_run_id,
      )
    except AutonomousRunNotFound as exc:
      raise HTTPException(status_code=404, detail="Run not found") from exc
    except ApprovalActionError as exc:
      raise HTTPException(status_code=exc.status_code, detail=exc.payload) from exc
    except NamedRefusal as exc:
      to_detail = getattr(exc, "to_detail", None)
      detail = to_detail() if callable(to_detail) else str(exc)
      raise HTTPException(status_code=exc.http_status, detail=detail) from exc

  return router


__all__ = [
  "ChatRunResponse",
  "ChatDispatchRequest",
  "ChatDispatchResponse",
  "ChatContinuationRequest",
  "AutonomousDispatchResponse",
  "AutonomousDispatchRequest",
  "AutonomousResumeRequest",
  "AutonomousRunResponse",
  "RunLogsResponse",
  "RunsListResponse",
  "build_runs_router",
  "cleanup_control_chat_tasks",
]
