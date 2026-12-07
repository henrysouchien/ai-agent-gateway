from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from model_authority.binding import validate_reported_identity
from hank_model_transport.capability_execution import BoundCapabilityExecution
from .context_capture import request_hashes
from .runner_hooks_lifecycle import prepare_session_id, rebind_refreshed_credential
from model_authority.thinking import parse_effort
from .runner_stream_turn import STREAM_PROGRESS_LOG_INTERVAL
from hank_model_transport.runtime_helpers import (
  credential_identity,
  rotated_execution,
  select_run_max_tokens,
)
from .runner_streaming import _stream_with_stall_timeout
from hank_model_transport.spend_metering import ProviderCallMeter
from .transport_runtime import GATEWAY_SEND_PROMPT_RUNTIME

LOGGER = logging.getLogger(__name__)


DEFAULT_SUMMARY_SYSTEM_PROMPT = "You write cumulative narrative summaries of autonomous analyst sessions."


@dataclass(frozen=True)
class ProviderSummarizeResult:
  text: str
  usage: dict[str, Any]
  saw_tool_use: bool = False
  # How the reply ended and what it spent, for a consumer that judges a reply
  # cut off at ``max_tokens`` (the output limit this request carried): a
  # reasoning model can spend that whole limit thinking before it writes text.
  stop_reason: str | None = None
  saw_reasoning: bool = False
  max_tokens: int = 0


def _empty_usage() -> dict[str, Any]:
  return {
    "input_tokens": 0,
    "output_tokens": 0,
    "reasoning_tokens_observed": 0,
    "provider_units": 0,
    "provider_unit_deltas": {},
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
  }


def _apply_provider_unit_deltas(usage: dict[str, Any], deltas: dict[str, int] | None) -> None:
  accumulated = usage.setdefault("provider_unit_deltas", {})
  if not isinstance(accumulated, dict):
    accumulated = {}
    usage["provider_unit_deltas"] = accumulated
  for operation, count in (deltas or {}).items():
    accumulated[str(operation)] = int(accumulated.get(str(operation), 0) or 0) + int(count or 0)


def _add_usage_from_event(usage: dict[str, Any], event: Any) -> None:
  event_type = getattr(event, "type", "")
  if event_type == "message_start":
    usage["input_tokens"] = int(usage.get("input_tokens", 0) or 0) + int(getattr(event, "input_tokens", 0) or 0)
    usage["cache_creation_input_tokens"] = (
      int(usage.get("cache_creation_input_tokens", 0) or 0)
      + int(getattr(event, "cache_creation_tokens", 0) or 0)
    )
    usage["cache_read_input_tokens"] = (
      int(usage.get("cache_read_input_tokens", 0) or 0)
      + int(getattr(event, "cache_read_tokens", 0) or 0)
    )
    usage["provider_units"] = int(usage.get("provider_units", 0) or 0) + int(getattr(event, "provider_units", 0) or 0)
    _apply_provider_unit_deltas(usage, getattr(event, "provider_unit_deltas", None))
    wait_ms = int(getattr(event, "provider_wait_ms", 0) or 0)
    if wait_ms:
      usage["provider_wait_ms"] = int(usage.get("provider_wait_ms", 0) or 0) + wait_ms
    return

  if event_type == "usage_update":
    usage["input_tokens"] = int(usage.get("input_tokens", 0) or 0) + int(getattr(event, "input_tokens", 0) or 0)
    usage["cache_creation_input_tokens"] = (
      int(usage.get("cache_creation_input_tokens", 0) or 0)
      + int(getattr(event, "cache_creation_tokens", 0) or 0)
    )
    usage["cache_read_input_tokens"] = (
      int(usage.get("cache_read_input_tokens", 0) or 0)
      + int(getattr(event, "cache_read_tokens", 0) or 0)
    )
    usage["output_tokens"] = int(usage.get("output_tokens", 0) or 0) + int(getattr(event, "output_tokens", 0) or 0)
    usage["reasoning_tokens_observed"] = (
      int(usage.get("reasoning_tokens_observed", 0) or 0)
      + int(getattr(event, "reasoning_tokens", 0) or 0)
    )
    usage["provider_units"] = int(usage.get("provider_units", 0) or 0) + int(getattr(event, "provider_units", 0) or 0)
    _apply_provider_unit_deltas(usage, getattr(event, "provider_unit_deltas", None))


def _resolve_attempt(
  capability_execution: BoundCapabilityExecution,
  max_tokens: int,
) -> tuple[dict[str, Any], Any, int, Any, Any]:
  """Run config, model info, output limit, requested effort and resolution for one bind."""
  provider = capability_execution.provider
  model = capability_execution.bind.upstream_model
  requested_effort = parse_effort(
    capability_execution.bind.effort,
    field_name="capability_execution.effort",
  )
  if requested_effort is None:
    raise ValueError("provider summarize requires an explicitly bound effort")
  run_config = dict(capability_execution.auth_config)
  run_config["auth_mode"] = str(run_config.get("auth_mode", "api")).strip().lower() or "api"
  if not provider.has_active_credential(run_config):
    raise RuntimeError(f"No active credential configured for provider={provider.name}")

  model_info = provider.get_model_info(model)
  token_limit = select_run_max_tokens(
    run_config,
    model_info=model_info,
    requested=max_tokens,
  ).value
  effort_resolution = provider.resolve_effort(
    requested=requested_effort,
    model=model,
    model_info=model_info,
    max_tokens=token_limit,
    auth_mode=run_config.get("auth_mode"),
    base_url=run_config.get("base_url") or run_config.get("baseURL"),
    compat=run_config.get("compat"),
  )
  if (
    effort_resolution.requested != requested_effort
    or effort_resolution.effective != requested_effort
  ):
    raise ValueError(
      (
        f"provider summarize cannot preserve bound effort "
        f"{requested_effort.value!r} for {provider.name}:{model} "
        f"with max_tokens={token_limit}"
      )
    )
  return run_config, model_info, token_limit, requested_effort, effort_resolution


async def provider_summarize(
  *,
  capability_execution: BoundCapabilityExecution,
  messages: list[dict[str, Any]],
  system_prompt: str | list[tuple[str, bool]] | None,
  tools: list[dict[str, Any]] | None = None,
  max_tokens: int,
  request_kwargs: dict[str, Any] | None = None,
  on_event: Callable[[dict[str, Any]], object] | None = None,
  session_id: str | None = None,
  call_site: str = "compaction",
) -> ProviderSummarizeResult:
  if not isinstance(capability_execution, BoundCapabilityExecution):
    raise TypeError(
      "provider summarize requires a BoundCapabilityExecution"
    )
  capability_execution.validate()
  provider = capability_execution.provider
  if int(max_tokens) <= 0:
    raise ValueError("provider summarize max_tokens must be positive")
  run_config, model_info, token_limit, requested_effort, effort_resolution = _resolve_attempt(
    capability_execution, int(max_tokens),
  )

  capability_execution.revalidate()
  model = capability_execution.bind.upstream_model
  prepared = await provider.prepare_credential(
    run_config,
    model=model,
    session_id=prepare_session_id(session_id),
  )
  if prepared:
    rebound = rebind_refreshed_credential(capability_execution, run_config, prepared)
    if rebound is not None:
      capability_execution = rebound
      run_config = dict(rebound.auth_config)
      run_config["auth_mode"] = str(run_config.get("auth_mode", "api")).strip().lower() or "api"
  attempted_credentials = {credential_identity(run_config)}
  client: Any = None
  try:
    while True:
      bind = capability_execution.bind
      meter = ProviderCallMeter(
        runtime=GATEWAY_SEND_PROMPT_RUNTIME,
        provider=provider,
        provider_name=bind.provider,
        model=model,
        model_key=bind.model_key,
        config=run_config,
        call_site=call_site,
        session_id=session_id,
        attrs={"capability_id": bind.capability_id, **capability_execution.answer_attribution},
      )
      meter.enforce()
      client = provider.create_client(run_config)
      kwargs = dict(request_kwargs or {})
      kwargs.update(
        {
          "auth_mode": run_config["auth_mode"],
          "base_url": run_config.get("base_url") or run_config.get("baseURL"),
          "compat": run_config.get("compat"),
          "compaction_trigger": None,
          "compaction_instructions": None,
        }
      )
      params = provider.build_request_params(
        model=model,
        messages=messages,
        system_prompt=system_prompt,
        tools=list(tools or []),
        max_tokens=token_limit,
        thinking_level=requested_effort,
        effort_resolution=effort_resolution,
        **kwargs,
      )

      pieces: list[str] = []
      fallback_blocks: list[str] = []
      usage = _empty_usage()
      usage.update({
        "capability_bind": bind.to_json(),
        **capability_execution.answer_attribution,
      })
      try:
        # Observability, read from the summary event's ``usage``: what this
        # request sent, as hashes. Never a reason to skip the request.
        usage["request_hashes"] = request_hashes(
          params,
          system=system_prompt,
          tools=list(tools or []),
          messages=messages,
        )
      except Exception as exc:
        LOGGER.warning(
          "summary request hashes suppressed | exception_type=%s",
          type(exc).__name__,
        )
      saw_tool_use = False
      saw_reasoning = False
      stop_reason: str | None = None
      stream_started_at = time.monotonic()
      next_heartbeat_at = stream_started_at + STREAM_PROGRESS_LOG_INTERVAL
      stream_events = 0
      try:
        async for event in _stream_with_stall_timeout(
          meter.stream(client, params),
          config=run_config,
          model_info=model_info,
          max_tokens=token_limit,
          effort_resolution=effort_resolution,
        ):
          event_type = getattr(event, "type", "")
          now = time.monotonic()
          # A provider heartbeat (an SSE keepalive ping) is not progress, as in
          # the turn stream's _consume_stream: a summary that only pings stays
          # silent to the parent's guard.
          if event_type != "heartbeat":
            stream_events += 1
            if on_event is not None and now >= next_heartbeat_at:
              # Liveness signal, same shape as the turn stream's: a parent's
              # activity guard stamps a child from it while the child streams a
              # summary, which appends nothing else until it ends.
              on_event({
                "type": "heartbeat",
                "elapsed_s": int(now - stream_started_at),
                "last_progress_s": 0,
                "events": stream_events,
              })
              next_heartbeat_at = now + STREAM_PROGRESS_LOG_INTERVAL
          reported_model = getattr(event, "provider_reported_model", None)
          if event_type == "message_start" and reported_model is not None:
            usage["provider_reported_model"] = validate_reported_identity(
              bind,
              reported_model,
              registry=capability_execution.registry,
            )
          _add_usage_from_event(usage, event)
          if event_type == "text_delta":
            text = str(getattr(event, "text", "") or "")
            if text:
              pieces.append(text)
          elif event_type == "text_end" and isinstance(getattr(event, "raw_block", None), dict):
            block_text = str(event.raw_block.get("text") or "").strip()
            if block_text:
              fallback_blocks.append(block_text)
          elif event_type in {"tool_use_start", "tool_use_end"}:
            saw_tool_use = True
          elif event_type in {"thinking_delta", "thinking_end"}:
            saw_reasoning = True
          elif event_type == "message_end":
            stop_reason = getattr(event, "stop_reason", None) or None
      except Exception as exc:
        rotated = await asyncio.to_thread(
          rotated_execution, capability_execution, exc, attempted_credentials,
        )
        if rotated is None:
          raise
        await provider.close_client(client, timeout=5.0)
        client = None
        capability_execution = rotated
        provider = rotated.provider
        model = rotated.bind.upstream_model
        run_config, model_info, token_limit, requested_effort, effort_resolution = _resolve_attempt(
          rotated, int(max_tokens),
        )
        continue
      break

    summary_text = "".join(pieces).strip()
    if not summary_text:
      summary_text = "\n".join(fallback_blocks).strip()
    # An empty summary is the provider's answer, not a failure of the turn: each
    # consumer decides (portable compaction records it as summary_too_short).
    return ProviderSummarizeResult(
      text=summary_text,
      usage=usage,
      saw_tool_use=saw_tool_use,
      stop_reason=stop_reason,
      saw_reasoning=saw_reasoning or int(usage.get("reasoning_tokens_observed", 0) or 0) > 0,
      max_tokens=token_limit,
    )
  finally:
    await provider.close_client(client, timeout=5.0)


async def _provider_summarize(
  prompt_text: str,
  *,
  capability_execution: BoundCapabilityExecution,
  system_prompt: str | list[tuple[str, bool]] | None = DEFAULT_SUMMARY_SYSTEM_PROMPT,
  max_tokens: int = 4096,
  session_id: str | None = None,
) -> str:
  result = await provider_summarize(
    capability_execution=capability_execution,
    messages=[{"role": "user", "content": prompt_text}],
    system_prompt=system_prompt,
    tools=[],
    max_tokens=max_tokens,
    session_id=session_id,
  )
  return result.text


__all__ = [
  "DEFAULT_SUMMARY_SYSTEM_PROMPT",
  "ProviderSummarizeResult",
  "_provider_summarize",
  "provider_summarize",
]
