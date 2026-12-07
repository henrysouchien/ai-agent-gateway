from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Callable, cast

from .approval_policy import RunContext, approval_reuse_fields
from .approval_enrichment import enrich_trade_approval_args
from .approval_route import (
  NoApprovalRoute,
  route_carries_prepared_authorization,
)
from .mcp_client import registered_mcp_dispatch_scope
from .registry_scope import DeclaredRegistryScope
from hank_model_transport.policy_imports import (
  authority_policy_denies_tool,
  load_server_policy_module,
  resolve_effective_role,
)
from hank_model_transport.providers.agent_sdk import (
  SDK_KNOWN_BUILTINS,
  admitted_sdk_builtin_tools,
)
from .sdk_runner_helpers import (
  catalogless_policy_owner_mismatch,
  catalogless_tool_name,
  server_for_tool,
)
from .skill_limits import ActiveSkillAdmission
from .single_user_policy import (
  MONEY_CALL_WITHOUT_CAPTURED_APPROVAL,
  approval_constraint_for_mode,
  needs_human_approval,
  resolve_approval_class,
  resolve_approval_constraint,
)
from . import tool_dispatcher_approval_lifecycle as _approval_lifecycle_helpers
from hank_model_transport.tool_errors import make_error_result
from . import tool_redaction as _redaction

log = logging.getLogger("agent_gateway.sdk_runner_approval")


def resolve_run_context(
  *,
  run_context: RunContext | None,
  registry_scope: DeclaredRegistryScope,
  run_id: str | None = None,
  usage_user_id: str,
  session: Any | None,
  approval_policy: Any | None,
  request_id: str,
  session_id: str,
  channel: str | None,
) -> RunContext:
  if run_context is not None:
    owner_user_id = str(getattr(session, "owner_user_id", None) or "").strip()
    if owner_user_id and run_context.user_id != owner_user_id:
      return replace(run_context, user_id=owner_user_id)
    return run_context
  return RunContext(
    registry_scope=registry_scope,
    user_id=str(
      getattr(session, "owner_user_id", None)
      or usage_user_id
      or getattr(session, "user_id", "")
      or "unknown"
    ),
    request_id=request_id,
    session_id=session_id,
    profile="chat",
    channel=str(channel or getattr(session, "channel", None) or "web"),
    decider_role=resolve_effective_role(getattr(session, "role", None)),
    policy_bundle_hash=str(getattr(approval_policy, "policy_bundle_hash", "unknown")),
    run_id=run_id,
  )


def resolve_catalogless_approval_identity(
  tool_name: str,
  *,
  resolve_server_policy_tool_class_fn: Callable[..., str] = resolve_approval_class,
) -> tuple[str, str]:
  """Return the legacy lifecycle identity for an explicit catalog-free route."""

  policy_tool = catalogless_tool_name(tool_name)
  return (
    policy_tool,
    resolve_server_policy_tool_class_fn(
      tool_name,
      policy_tool_name=policy_tool,
      runtime_server=server_for_tool(tool_name),
    ),
  )


def is_catalogless_approval_route(runner: Any, tool_name: str) -> bool:
  """Select the construction-owned SDK-local and builtin approval route."""

  return (
    runner._registered_mcp_descriptor_for_sdk_tool is None
    or not tool_name.startswith("mcp__")
    or tool_name in runner._catalogless_mcp_tool_ids
  )


def registered_policy_owner_mismatch(
  runner: Any,
  tool_name: str,
) -> tuple[str, str, str] | None:
  """Retain catalog-free ownership checks only for its explicit routes."""

  if is_catalogless_approval_route(runner, tool_name):
    return catalogless_policy_owner_mismatch(tool_name)
  return None


def redact_for_approval_request(
  tool_name: str,
  tool_input: dict[str, Any],
) -> tuple[dict[str, Any], str]:
  secret = _redaction.get_audit_hmac_secret()
  key_id = _redaction.get_audit_hmac_key_id()
  return (
    _redaction.redact_tool_input(tool_name, tool_input, deployment_secret=secret, key_id=key_id),
    _redaction.hmac_value(tool_input, deployment_secret=secret, key_id=key_id),
  )


def approval_args_hash(tool_input: dict[str, Any]) -> str:
  secret = _redaction.get_audit_hmac_secret()
  key_id = _redaction.get_audit_hmac_key_id()
  return _redaction.hmac_value(
    tool_input,
    deployment_secret=secret,
    key_id=key_id,
  )


def _deny_message(code: str, message: str, next_call: str) -> str:
  """A deny's model-visible text is the native error object (code, message, next_call)."""

  return make_error_result("", code, message, data={"next_call": next_call})["content"]


async def can_use_tool_callback(
  runner: Any,
  tool_name: str,
  input_data: dict[str, Any],
  _context: Any,
  *,
  current_skill_admission_fn: Callable[[], ActiveSkillAdmission | None],
  enrich_trade_approval_args_fn: Callable[..., dict[str, Any]] = enrich_trade_approval_args,
  uuid_hex_fn: Callable[[], str],
) -> Any:
  import claude_agent_sdk
  # The SDK has no trusted-plan branch, so nothing legitimately sets the dispatcher-only
  # approval keys: a call carrying one is refused by name, before redaction and the args hash.
  forged = _redaction.dispatcher_only_keys_in(input_data)
  if forged:
    return getattr(claude_agent_sdk, "PermissionResultDeny")(
      message=_deny_message(
        _redaction.DISPATCHER_ONLY_KEY_CODE,
        _redaction.dispatcher_only_key_message(tool_name, forged),
        "Call the tool again without the dispatcher-only key(s) named here.",
      )
    )

  allow_cls = getattr(claude_agent_sdk, "PermissionResultAllow")
  deny_cls = getattr(claude_agent_sdk, "PermissionResultDeny")
  # CLI built-ins outside the admitted set and session-authority-denied MCP
  # tools are refused independently of the SDK's disallowed_tools enforcement.
  if not tool_name.startswith("mcp__"):
    admitted_builtins = getattr(runner, "_admitted_sdk_builtins", None)
    if admitted_builtins is None:
      admitted_builtins = admitted_sdk_builtin_tools(getattr(runner, "_channel", None))
    if tool_name in admitted_builtins:
      is_sdk_builtin = True
    else:
      is_sdk_builtin = False
      policy_module = load_server_policy_module()
      classify_fn = (
        getattr(policy_module, "tool_is_policy_classified", None)
        if policy_module is not None else None
      )
      is_classified_hank_tool = callable(classify_fn) and bool(classify_fn(tool_name))
      if tool_name in SDK_KNOWN_BUILTINS or not is_classified_hank_tool:
        return deny_cls(
          message=_deny_message(
            "sdk_builtin_denied",
            f"Agent SDK built-in tool '{tool_name}' is disabled outside Hank handlers.",
            "Use Hank's registered MCP and workspace tools instead of CLI built-ins.",
          )
        )
  else:
    is_sdk_builtin = False

  if not is_sdk_builtin:
    runtime_server = server_for_tool(tool_name) if tool_name.startswith("mcp__") else None
    tool_parts = tool_name.split("__", 2) if tool_name.startswith("mcp__") else [tool_name]
    bare_tool = tool_parts[2] if runtime_server and len(tool_parts) == 3 else tool_name
    policy_module = load_server_policy_module()
    get_policy_server = (
      getattr(policy_module, "get_server_for_policy_tool", None)
      if policy_module is not None else None
    )
    raw_policy_server = (
      get_policy_server(bare_tool) if callable(get_policy_server) else None
    )
    policy_server = (
      raw_policy_server
      if isinstance(raw_policy_server, str) and raw_policy_server
      else None
    )
    is_local_tool = policy_server is None and (
      not tool_name.startswith("mcp__")
      or tool_name in getattr(runner, "_catalogless_mcp_tool_ids", ())
    )
    session = getattr(runner, "_session", None)
    raw_role = (
      session.get("role")
      if isinstance(session, dict)
      else getattr(session, "role", None)
    )
    session_role = raw_role if isinstance(raw_role, str) else None
    if authority_policy_denies_tool(
      session=session,
      role=session_role,
      tool_name=bare_tool,
      is_local=is_local_tool,
      profile_name=getattr(runner._resolve_run_context(), "profile_name", None),
      mcp_server=None if is_local_tool else (runtime_server or policy_server),
    ):
      return deny_cls(
        message=_deny_message(
          "role_policy_denied",
          f"Session authority denies '{tool_name}'.",
          "Do not retry this restricted tool in the current session.",
        )
      )
  registered_call = None
  if is_catalogless_approval_route(runner, tool_name):
    policy_tool, tool_class = runner._resolve_sdk_approval_identity(tool_name)
    approval_constraint = resolve_approval_constraint(
      tool_name,
      policy_tool_name=policy_tool,
      runtime_server=server_for_tool(tool_name),
    )
    prepared_input = input_data
  else:
    preparer = cast(
      Callable[..., Any],
      runner._prepare_registered_mcp_tool_call_for_sdk_tool,
    )
    trusted_scope = registered_mcp_dispatch_scope(
      user_id=runner._resolve_run_context().user_id,
      dispatch_scope={
        **dict(getattr(runner._session, "dispatch_scope", None) or {}),
        "registry_scope": runner._resolve_run_context().registry_scope,
      },
    )
    registered_call = preparer(
      tool_name,
      input_data,
      trusted_scope,
    )
    descriptor = registered_call.descriptor
    policy_tool = descriptor.identity.logical_name
    tool_class = descriptor.declaration.semantics.effect
    approval_constraint = approval_constraint_for_mode(
      descriptor.declaration.semantics.approval.mode,
    )
    prepared_input = registered_call.prepared_call.materialize_input()
  # The SDK calls its MCP servers itself, so this gate is the gateway's only
  # hold on a money call. This route captures no approval and so holds no claim
  # to name: the call is refused by name, before any ask, whatever a person
  # would answer and whether or not the call needs approval.
  if tool_class == "irreversible":
    return deny_cls(
      message=_deny_message(
        MONEY_CALL_WITHOUT_CAPTURED_APPROVAL,
        f"'{tool_name}' is a money call, and this run captures no approval "
        "claim for it; nothing was sent.",
        "Do not retry this call. A money call runs only from an approval a "
        "person decided on a route that captured it.",
      )
    )
  if registered_call is not None and not registered_call.approval_required:
    return allow_cls(updated_input=prepared_input)
  prepared_authorization = (
    registered_call.prepared_authorization
    if registered_call is not None
    else None
  )
  route = runner._approval_route
  if isinstance(route, NoApprovalRoute):
    # The policy owner decides which calls need a human. Without an admitted
    # route, those calls cannot obtain that decision.
    if needs_human_approval(tool_class, approval_constraint):
      return deny_cls(
        message=_deny_message(
          "approval_route_absent",
          f"This run has no admitted approval route for '{tool_name}'.",
          f"The approval policy requires a human decision for this "
          f"'{tool_class}' call, and this run has none. Report that the "
          "call was not executed and let the owner run it from a session "
          "that can approve it.",
        )
      )
    if prepared_authorization is None:
      return allow_cls(updated_input=prepared_input)
  if prepared_authorization is not None and not route_carries_prepared_authorization(
    route,
    human_hold=needs_human_approval(tool_class, approval_constraint),
  ):
    # The authorized input references a prepared row and bytes only a ledger
    # owner writes; this route has no path for either.
    return deny_cls(
      message=_deny_message(
        "planned_write_prepared_custody_unsupported",
        f"'{tool_name}' needs durable prepared-payload custody, which this "
        "run's approval route does not carry.",
        "Run this write from a session with a durable-local approval route; "
        "do not retry it here.",
      )
    )
  approval_input = (
    prepared_authorization.materialize_approval_display()
    if prepared_authorization is not None
    else prepared_input
  )
  redacted, default_args_hash = runner._redact_for_approval_request(
    tool_name,
    approval_input,
  )
  args_hash = (
    prepared_authorization.approval_arguments_hash
    if prepared_authorization is not None
    else default_args_hash
  )
  redacted = enrich_trade_approval_args_fn(policy_tool, redacted)
  computed_reuse_key = (
    registered_call.approval_reuse_key
    if registered_call is not None
    else None
  )
  approval_reuse_mode, approval_reuse_key = approval_reuse_fields(
    approval_constraint,
    (
      "legacy"
      if registered_call is None
      else "exact"
      if computed_reuse_key is not None
      else "disabled"
    ),
    computed_reuse_key,
  )
  tool_call_id = f"sdk-{uuid_hex_fn()}"
  lifecycle = await _approval_lifecycle_helpers.run_approval_lifecycle(
    route=route,
    session=runner._session,
    producer_session=runner._session,
    executable_capture=None,
    root_turn_admission=runner._root_turn_admission,
    tool_call_id=tool_call_id,
    tool_name=policy_tool,
    tool_input=prepared_input,
    qualifier="",
    reason="",
    allow_persistent=approval_reuse_mode != "disabled",
    approval_constraint=approval_constraint,
    approval_reuse_mode=approval_reuse_mode,
    approval_reuse_key=approval_reuse_key,
    approval_identity=(
      prepared_authorization.approval_identity
      if prepared_authorization is not None
      else None
    ),
    prepared_authorization_payload=(
      prepared_authorization.prepared_payload
      if prepared_authorization is not None
      else None
    ),
    approval_args_redacted=redacted,
    approval_args_hash=args_hash,
    resolve_run_context_fn=runner._resolve_run_context,
    current_skill_admission_fn=current_skill_admission_fn,
    redact_for_approval_request_fn=runner._redact_for_approval_request,
    resolve_tool_class_fn=lambda _policy_tool: tool_class,
    await_user_approval_via_pending_tools_fn=runner._await_user_approval_via_pending_tools,
    secret_boundary=getattr(runner, "_secret_boundary", None),
  )
  if lifecycle["approved"]:
    lifecycle_input = lifecycle["tool_input"]
    if registered_call is None or prepared_authorization is None:
      return allow_cls(updated_input=lifecycle_input)
    return allow_cls(
      updated_input=registered_call.materialize_authorized_input(
        lifecycle["request"].approval_id
      )
    )
  request = lifecycle["request"]
  if request.state == "auto_denied":
    return deny_cls(
      message=_deny_message(
        "approval_auto_denied",
        str(request.reason or "The approval was settled without a human."),
        "Do not retry this call; continue with work that needs no approval "
        "or report that it was not run.",
      )
    )
  return deny_cls(
    message=_deny_message(
      "user_denied",
      "The owner denied this call.",
      "Do not retry this call; continue without it or ask the owner how to proceed.",
    )
  )


__all__ = [
  "approval_args_hash",
  "can_use_tool_callback",
  "redact_for_approval_request",
  "is_catalogless_approval_route",
  "registered_policy_owner_mismatch",
  "resolve_catalogless_approval_identity",
  "resolve_run_context",
]
