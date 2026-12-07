from __future__ import annotations

import asyncio
import html
import inspect
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from itertools import islice
from typing import AbstractSet, Any, Callable, Dict, List, Optional

from agent_workflow_contracts.models import AdmittedTenant
from ..agent_telemetry import make_prepare_env_with_agent_telemetry
from ..runner import ToolResultContext
from ..secret_boundary import (
  SecretBoundary,
  sanitization_failure_tool_input,
  sanitize_boundary_value,
  sanitize_tool_event,
)
from ..session import GatewaySession, session_owner_user_id
from ..task_registry import TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES, TaskState
from ..tool_dispatch_classification import (
  build_dispatch_record_from_sources, classify_semantic_tool_error, resolve_dispatch_entry,
)
from ..tool_dispatcher import ApprovalKeyQualifier, LocalToolHandler
from ..tool_policy_registry import PreparedToolCall, ToolInputPreparationError
from ..tool_result_compaction import (
  project_tool_call_complete_for_stream,
  truncate_model_tool_result_content,
)
from ._backends import DockerBackend, ExecutionBackend
from ._backends._kernel import KernelBackend, KernelState
from ._config import CodeExecutionConfig
from ._frame_reader import (
  CatalogMetadata, CodeCallable, FrameReader, SourceExtractor, SourceKey,
)
from ._helpers import (
  _boolean_input, _host_wait_ms_input, _prepare_code_execute_env, _string_input, _timeout_ms_input, code_execute,
)
from ._hooks import strip_code_execute_base64_content, strip_code_execute_base64_hook
from ._provenance import AGENT_CODE_EXECUTE_WORK_DIR_ENV, collect_native_computations
from ._tool_defs import (
  CODE_EXECUTE_TOOL_NAME,
  CODE_JOB_COMPLETE_EVENT_TYPE,
  make_code_execute_tool_def,
)


@dataclass
class CodeExecutionBundle:
  """Bundle returned by `build_code_execution()`.

  It contains local handlers, tool schemas, approval helpers, a result hook
  and the session-owned `frame_reader` used by running cells. Request-scoped
  bundles share execution state, not dispatcher/configuration authority.
  """

  handlers: Dict[str, LocalToolHandler]
  tool_definitions: List[Dict[str, Any]]
  approval_qualifier: ApprovalKeyQualifier
  sanitize_hook: Callable[[ToolResultContext], None]
  ensure_work_dir: Callable[[], str]
  prepare_call: Callable[[Dict[str, Any]], PreparedToolCall]
  frame_reader: FrameReader

  def bind_dispatcher(
    self,
    dispatcher: Any,
    *,
    tool_definitions: Callable[[], List[Dict[str, Any]]],
    extract_sources: SourceExtractor | None = None,
    source_key: SourceKey | None = None,
    code_callable: CodeCallable | None = None,
    catalog_metadata: CatalogMetadata | None = None,
  ) -> None:
    """Bind the dispatcher (and its tool catalog) that nested cell calls go through.

    Each request's builder binds its own dispatcher; the latest bind wins, and
    a cell keeps the binding it opened under.
    `tool_definitions` is the turn's grant and `code_callable(operation)` the
    product registration's decision for that exact route; a nested call needs both.
    `extract_sources(operation, result)` is the product's per-tool source-handle
    extractor; its handles for successful nested calls become the outer
    result's `sources`, alongside the canonical dispatch settlement's sources.
    `source_key` is the citation registry's identity: equal keys are one source.
    `catalog_metadata` projects the installed route's producer identities;
    it neither resolves aliases nor grants an operation.
    """
    host_tools = frozenset(self.handlers) | frozenset(
      str(definition["name"])
      for definition in self.tool_definitions
      if definition.get("name")
    )
    self.frame_reader.bind_dispatcher(
      dispatcher,
      tool_definitions=tool_definitions,
      extract_sources=extract_sources,
      source_key=source_key,
      code_callable=code_callable,
      catalog_metadata=catalog_metadata,
      host_tools=host_tools,
    )


def _code_job_model_result(runner: Any, task_id: str, result: Dict[str, Any]) -> Any:
  """The model-facing form of a background cell's result, stored on its job.

  The projection a foreground cell's result entry gets — runner annotation,
  image bytes stripped, bulk spilled through the runner's sink — bounded by
  what the registry delivers inline.

  This value is the model's result and is also stored on the job, so the whole
  serialized content crosses the runner's secret boundary before compaction:
  the model cut and the spill write are then taken from redacted text, and
  neither the returned preview nor a spill file can carry a secret or a prefix.
  """
  boundary = getattr(runner, "_secret_boundary", None) or SecretBoundary()
  content = boundary.redact_text(
    strip_code_execute_base64_content(
      json.dumps(runner._annotate_result(result, tool_name="code_execute"), default=str),
    )
  )
  max_chars = TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES
  live_entry, _ = runner._compact_model_tool_result_entry(
    {"type": "tool_result", "tool_use_id": task_id, "content": content},
    tool_name="code_execute",
    max_chars=max_chars,
  )
  model_result = json.loads(live_entry["content"])
  spill_attempted = len(content) > max_chars
  for attempt in range(1, 8):
    try:
      payload_json = json.dumps(
        model_result, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True,
      )
      size = len(html.escape(payload_json).encode("utf-8"))
    except (TypeError, ValueError, RecursionError, UnicodeEncodeError):
      # The registry owns the measure and its failure names (non_json_payload,
      # non_utf8_payload); a result it cannot measure is delivered to it as is.
      return model_result
    if size <= TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES:
      return model_result
    max_chars = (
      max(1024, int(max_chars * TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES / size * 0.9))
      if attempt < 7 else 1024
    )
    if not spill_attempted:
      live_entry, _ = runner._compact_model_tool_result_entry(
        {"type": "tool_result", "tool_use_id": task_id, "content": content},
        tool_name="code_execute",
        max_chars=max_chars,
      )
      compacted_content = live_entry["content"]
      spill_attempted = len(content) > max_chars
    else:
      # Recut the redacted source with the same pointer, without publishing it again.
      compacted_content, _ = truncate_model_tool_result_content(
        content,
        tool_name="code_execute",
        max_chars=max_chars,
        spill_ref=model_result.get("spill_ref"),
        spill_summary=model_result.get("spill_summary"),
      )
    model_result = json.loads(compacted_content)
  return model_result


def _code_job_result_context(
  runner: Any,
  *,
  prepared_call: PreparedToolCall,
  result: Dict[str, Any],
  model_result: Any,
  tool_call_id: str,
  duration_ms: int,
) -> ToolResultContext:
  """The `on_tool_result` context of a completed background cell.

  Settled through the runner's dispatcher as the foreground call settles, so
  the citation hooks mint the cell's sources and computations.
  """
  dispatcher = runner._dispatcher
  dispatch_entry = resolve_dispatch_entry(
    "code_execute", origin=dispatcher.route_origin_for_tool("code_execute"),
  )
  settlement = dispatcher.settle_tool_result(
    "code_execute", dispatch_entry, result, None, classify_semantic_tool_error(result),
    prepared_call=prepared_call,
  )
  boundary = getattr(runner, "_secret_boundary", None)
  redacted = sanitize_boundary_value(
    dispatcher.redact_prepared_tool_input("code_execute", prepared_call),
    sink="tool_input",
    boundary=boundary,
  )
  return ToolResultContext(
    registry_scope=replace(dispatcher.run_context.registry_scope),
    tool_name="code_execute",
    tool_input=prepared_call.materialize_input(),
    redacted_tool_input=redacted if isinstance(redacted, dict) else sanitization_failure_tool_input(),
    result=result,
    error=None,
    duration_ms=duration_ms,
    tool_call_id=tool_call_id,
    session_id=runner._full_session_id,
    server=None,
    result_entry={
      "type": "tool_result",
      "tool_use_id": tool_call_id,
      "content": json.dumps(model_result, default=str),
    },
    skill_run_id=runner._skill_run_id,
    workspace_dir=runner._workspace_dir,
    batch_id=getattr(runner, "_batch_id", None),
    dispatch=build_dispatch_record_from_sources(
      entry=dispatch_entry, outcome=settlement.outcome, sources=settlement.sources,
    ),
    boundary_sanitizer=lambda value, sink: sanitize_boundary_value(value, sink=sink, boundary=boundary),
  )


def build_code_execution(
  session: GatewaySession,
  config: CodeExecutionConfig | None = None,
  *,
  job_runner: Callable[[], Any] | None = None,
) -> CodeExecutionBundle:
  """Create built-in code execution tools for a session.

  The session runs one Python kernel, placed by `config.placement`: the local
  kernel (`KernelBackend`) or the same kernel in a Docker container
  (`DockerBackend`, with `config.readonly_mounts` mounted read-only).
  Reader, persistent interpreter state and work directory belong to the
  session. Each bundle carries the current request's config.

  `job_runner()` answers the `AgentRunner` that owns this request's task
  registry, or None, at call time: runners are built after their bundles.
  The bound accessor keeps the last runner a call returned, so a continuation
  whose accessor answers None still reaches that registry. The approval
  qualifier and registered preparation both ask it before a kernel approval
  park. A `background=true` cell is a `code` job on that registry, inspected,
  waited on and killed through the registry; without a runner it is refused.
  """
  cfg = config or CodeExecutionConfig()

  def _session_kernel(name: str) -> KernelState:
    state = session.code_execution_kernels.get(name)
    if state is None:
      state = KernelState()
      session.code_execution_kernels[name] = state
    return state

  backend: ExecutionBackend
  if cfg.placement == "docker":
    backend = DockerBackend(
      image=cfg.docker_image or None,
      config=cfg,
      state=_session_kernel("docker"),
      readonly_mounts=cfg.readonly_mounts,
    )
  else:
    backend = KernelBackend(config=cfg, state=_session_kernel("kernel"))

  def _backend_identity() -> Dict[str, Any]:
    """What a code_execute result says about where it ran."""
    return {"backend": backend.name, "sandboxed": backend.sandboxed}

  work_dir_lock = threading.Lock()
  if session.code_execution_frame_reader is None:
    job_context = getattr(session, "admitted_job_context", None)
    admitted_tenant = (
      job_context.tenant
      if job_context is not None and isinstance(job_context.tenant, AdmittedTenant)
      else None
    )
    session.code_execution_frame_reader = FrameReader(
      principal={
        "user_id": session.user_id,
        "owner_user_id": session_owner_user_id(session),
        "user_email": session.user_email,
        "risk_user_id": session.risk_user_id,
      },
      session_id=session.session_id,
      tenant=admitted_tenant,
    )
  frame_reader = session.code_execution_frame_reader
  remembered_runner: Any | None = None

  def _cached_job_runner() -> Any | None:
    """The request runner, kept when a continuation's accessor answers None.

    Each call asks the supplied accessor. A runner it returns replaces the
    cache; None returns the last runner seen. A kernel approval park that
    clears the live turn therefore still leaves that runner for background
    cells and `hank.wait`.
    """
    nonlocal remembered_runner
    current = job_runner() if job_runner is not None else None
    if current is not None:
      remembered_runner = current
    return remembered_runner

  frame_reader.bind_job_runner(_cached_job_runner)

  def _ensure_code_execution_work_dir() -> str:
    if session.code_execution_work_dir:
      return session.code_execution_work_dir
    with work_dir_lock:
      if not session.code_execution_work_dir:
        session.code_execution_work_dir = tempfile.mkdtemp(
          prefix=cfg.work_dir_prefix,
          dir=cfg.work_dir_root,
        )
    return session.code_execution_work_dir

  def _handle_has_exited(handle: Any) -> bool:
    backend_data = getattr(handle, "_backend_data", None)
    if not isinstance(backend_data, dict):
      return False
    process = backend_data.get("process")
    return process is not None and getattr(process, "returncode", None) is not None

  def _sandbox_work_dir_for_env(work_dir: str) -> str:
    if cfg.placement == "docker":
      return "/workspace"
    return work_dir

  def _output_redactor(tool_ctx: Any | None) -> Callable[[str], str]:
    # The dispatcher binds this one-string projection on the tool context
    # (`ToolExecutionContext.redact_text`); nothing else may answer to the name.
    redact: Callable[[str], str] | None = getattr(tool_ctx, "redact_text", None)
    if callable(redact):
      return redact
    return SecretBoundary().redact_text

  def _redact_execution_output(
    result: Any,
    redact: Callable[[str], str],
  ) -> Any:
    """Redact the child's own bytes before they leave this handler.

    A child can print or display a credential read from disk, and errors,
    sources and native provenance can carry those same bytes. Redact the whole
    model-visible result, including mapping keys, at this producer boundary.
    """
    # Child results can be deeper than Python's call stack. Project them
    # post-order without recursion, preserving containers and mapping keys.
    pending: list[tuple[Any, bool]] = [(result, False)]
    values: list[Any] = []
    while pending:
      value, expanded = pending.pop()
      if isinstance(value, str):
        values.append(redact(value))
      elif isinstance(value, (list, tuple, dict)):
        if not expanded:
          pending.append((value, True))
          if isinstance(value, dict):
            for key, item in reversed(value.items()):
              pending.append((item, False))
              pending.append((key, False))
          else:
            pending.extend((item, False) for item in reversed(value))
          continue
        count = len(value) * 2 if isinstance(value, dict) else len(value)
        start = len(values) - count
        projected: Any
        if isinstance(value, dict):
          projected = {
            values[index]: values[index + 1]
            for index in range(start, len(values), 2)
          }
        elif isinstance(value, tuple):
          projected = tuple(islice(values, start, None))
        else:
          projected = values[start:]
        del values[start:]
        values.append(projected)
      else:
        values.append(value)
    return values[0]

  def _prepare_config_for_call(
    *,
    tool_ctx: Any | None,
    work_dir: str,
  ) -> CodeExecutionConfig:
    telemetry_prepare_env = make_prepare_env_with_agent_telemetry(cfg.prepare_env, tool_ctx)
    sandbox_work_dir = _sandbox_work_dir_for_env(work_dir)

    def _prepare_env(env: Dict[str, str]) -> Dict[str, str]:
      prepared = telemetry_prepare_env(env)
      prepared[AGENT_CODE_EXECUTE_WORK_DIR_ENV] = sandbox_work_dir
      return prepared

    return replace(cfg, prepare_env=_prepare_env)

  async def _handle_code_execute(tool_input: Dict[str, Any], **kwargs: Any):
    tool_ctx = kwargs.get("tool_ctx")
    # The outer call every nested `hank.call` of this cell is recorded under.
    outer_call_id = str(getattr(tool_ctx, "tool_call_id", "") or "")

    try:
      backend_available = backend.available()
    except Exception as exc:
      return None, {
        "code": "backend_unavailable",
        "message": f"Backend '{backend.name}' unavailable: {type(exc).__name__}: {exc}; retry, or check the backend image/daemon",
      }
    if not backend_available:
      return None, {
        "code": "backend_unavailable",
        "message": f"Backend '{backend.name}' unavailable; retry, or check the backend image/daemon",
      }

    work_dir = _ensure_code_execution_work_dir()
    per_call_config = _prepare_config_for_call(tool_ctx=tool_ctx, work_dir=work_dir)
    background, error = _boolean_input(tool_input, "background", default=False)
    if error is not None:
      return None, error
    assert background is not None
    if background:
      code, error = _string_input(
        tool_input,
        "code",
        required_message="code is required",
        non_empty=True,
      )
      if error is not None:
        return None, error
      assert code is not None
      timeout_ms, error = _timeout_ms_input(tool_input, cfg)
      if error is not None:
        return None, error
      assert timeout_ms is not None
      host_wait_ms, error = _host_wait_ms_input(tool_input, cfg)
      if error is not None:
        return None, error
      runner = _cached_job_runner()
      if runner is None:
        return None, {
          "code": "code_execution_unavailable",
          "message": "background cells need the session's job runner; none is bound here, so re-run this cell in the foreground with background=false",
        }
      env = _prepare_code_execute_env(per_call_config)
      task_id = f"ce_{os.urandom(4).hex()}"
      identity = _backend_identity()
      job_redact = _output_redactor(tool_ctx)
      prepared_call = PreparedToolCall(dict(tool_input), backend.name)
      launched_at = time.time()
      # The cell's own result: its model projection drops the native
      # computations and may elide the sources the citation hooks mint.
      cell_result: List[Dict[str, Any]] = []

      async def _run_code_job(_job_input: Dict[str, Any], **_job_kwargs: Any):
        # The registry owns this job's lifetime: its kill cancels this
        # coroutine, which stops the process and closes the cell.
        cell = frame_reader.open_cell(
          outer_call_id, abort_event=None, active=False, tool_ctx=tool_ctx, host_wait_ms=host_wait_ms,
        )
        cell.job = (runner, task_id)
        try:
          handle = await backend.start_bridged(
            code,
            work_dir,
            bridge=cell,
            task_id=task_id,
            timeout_ms=timeout_ms,
            env=env,
          )
        except BaseException:
          await cell.aclose()
          raise
        try:
          while True:
            poll_result = await backend.poll(handle)
            if poll_result.get("status") == "completed" or _handle_has_exited(handle):
              break
            await asyncio.sleep(0.25)
          result = await backend.collect(handle)
        except BaseException:
          try:
            await backend.cancel(handle)
            await backend.cleanup(handle.work_dir, task_id=task_id)
          finally:
            await cell.aclose()
          raise
        try:
          await backend.cleanup(handle.work_dir, task_id=task_id)
        finally:
          await cell.aclose()
        result.update(identity)
        if result.get("return_code") == 0 and not result.get("error"):
          cell.note_typed_copies(code, result)
        result.update(cell.summary())
        collect_native_computations(result)
        result = _redact_execution_output(result, job_redact)
        model_result = _code_job_model_result(runner, task_id, result)
        duration_ms = int((time.time() - launched_at) * 1000)
        boundary = getattr(runner, "_secret_boundary", None)
        job_complete_event = {
          "type": CODE_JOB_COMPLETE_EVENT_TYPE,
          "tool_call_id": task_id,
          "outer_call_id": outer_call_id,
          "tool_name": CODE_EXECUTE_TOOL_NAME,
          "result": result,
          "duration_ms": duration_ms,
        }
        sanitized_job_event = sanitize_tool_event(
          job_complete_event,
          sink="tool_complete",
          boundary=boundary,
        )
        streamed_job_event = project_tool_call_complete_for_stream(
          sanitized_job_event,
          result_entry={"type": "tool_result", "tool_use_id": task_id, "content": ""},
          live_entry={"type": "tool_result", "tool_use_id": task_id, "content": ""},
        )
        append_durable = getattr(runner, "_append_durable_event", None)
        if callable(append_durable):
          append_result = append_durable(sanitized_job_event)
          if inspect.isawaitable(append_result):
            await append_result
        append_stream = getattr(runner, "_append", None)
        if callable(append_stream):
          append_stream(streamed_job_event)
        await runner._call_on_tool_result(_code_job_result_context(
          runner,
          prepared_call=prepared_call,
          result=result,
          model_result=model_result,
          tool_call_id=outer_call_id,
          duration_ms=duration_ms,
        ))
        cell_result.append(result)
        return model_result, None

      async def _on_code_job_complete(entry: Any) -> None:
        # Already delivered synchronously before `_run_code_job` returned.
        _ = entry
        return

      launched, error = await runner._register_background_task(
        tool_input=dict(tool_input),
        handler=_run_code_job,
        task_type="code",
        task_id_override=task_id,
        capability_bind_receipt=runner.capability_execution.bind.to_json(),
        on_complete=_on_code_job_complete,
      )
      if error is not None:
        return None, error
      assert launched is not None
      return {
        **launched,
        "message": (
          "The cell runs as a background job; its result arrives as a task "
          "notification, or via get_background_result(task_id=...) when "
          "notifications are off."
        ),
        **identity,
      }, None

    chunk_seq = [0]
    redact = _output_redactor(tool_ctx)

    def _on_chunk(stream_name: str, text: str) -> None:
      if tool_ctx is None:
        return
      chunk_seq[0] += 1
      tool_ctx.emit(
        {
          "type": "tool_output_chunk",
          "tool_call_id": tool_ctx.tool_call_id,
          "tool_name": "code_execute",
          "stream": stream_name,
          "text": redact(text),
          "seq": chunk_seq[0],
        }
      )

    # An invalid operand is refused by `code_execute`'s own input parse below.
    host_wait_ms, _ = _host_wait_ms_input(tool_input, per_call_config)
    cell = frame_reader.open_cell(
      outer_call_id,
      abort_event=getattr(tool_ctx, "abort_event", None),
      active=False,
      tool_ctx=tool_ctx,
      host_wait_ms=host_wait_ms,
    )
    try:
      result, error = await code_execute(
        tool_input,
        session_work_dir=work_dir,
        on_output=_on_chunk,
        backend=backend,
        config=per_call_config,
        bridge=cell,
      )
    finally:
      await cell.aclose()
    if result is not None:
      raw_code = tool_input.get("code")
      if isinstance(raw_code, str) and result.get("return_code") == 0 and not result.get("error"):
        cell.note_typed_copies(raw_code, result)
      result.update(_backend_identity())
      result.update(cell.summary())
      collect_native_computations(result)
    return _redact_execution_output(result, redact), error

  def _approval_qualifier(tool_name: str, tool_input: Dict[str, Any]) -> str:
    # Capture the runner before a kernel approval park clears the live turn.
    _cached_job_runner()
    return backend.name if tool_name == "code_execute" else ""

  def _prepare_call(raw_input: Dict[str, Any]) -> PreparedToolCall:
    # Registered kernel approval prepares here before the park, and that
    # path does not call the qualifier. Ask now so the continuation keeps
    # the runner the live turn still holds.
    _cached_job_runner()
    if not isinstance(raw_input, dict):
      raise ToolInputPreparationError({
        "code": "invalid_input",
        "message": "code_execute input must be an object",
      })
    prepared = dict(raw_input)
    _, error = _boolean_input(prepared, "background", default=False)
    if error is not None:
      raise ToolInputPreparationError(error)
    _, error = _string_input(
      prepared,
      "code",
      required_message="code is required",
      non_empty=True,
    )
    if error is not None:
      raise ToolInputPreparationError(error)
    _, error = _timeout_ms_input(prepared, cfg)
    if error is not None:
      raise ToolInputPreparationError(error)
    _, error = _host_wait_ms_input(prepared, cfg)
    if error is not None:
      raise ToolInputPreparationError(error)
    return PreparedToolCall(prepared, backend.name)

  # No approval door on `code_execute`: posture decides whether the local
  # kernel or the Docker placement runs (`CodeExecutionConfig.placement`), so
  # the session's one backend runs without a card.
  return CodeExecutionBundle(
    handlers={
      CODE_EXECUTE_TOOL_NAME: _handle_code_execute,
    },
    tool_definitions=[
      make_code_execute_tool_def(cfg),
    ],
    approval_qualifier=_approval_qualifier,
    sanitize_hook=strip_code_execute_base64_hook,
    ensure_work_dir=_ensure_code_execution_work_dir,
    prepare_call=_prepare_call,
    frame_reader=frame_reader,
  )


_docker_availability_cache: Dict[Optional[str], tuple[Optional[str], float]] = {}
_docker_availability_lock = threading.Lock()


def docker_backend_unavailable_reason(
  config: CodeExecutionConfig | None = None,
  *,
  ttl_s: float = 15.0,
) -> Optional[str]:
  """Why the Docker backend `config` names cannot run, or `None` when it can.

  Read-only: builds the same `DockerBackend` `build_code_execution` registers
  and returns its `unavailable_reason()` (`docker` on PATH plus a `docker image
  inspect` with a 3 s timeout). The answer is memoised per image name for
  `ttl_s` seconds so one turn does not pay the inspect twice.
  """
  cfg = config or CodeExecutionConfig()
  image = cfg.docker_image or None
  now = time.monotonic()
  with _docker_availability_lock:
    cached = _docker_availability_cache.get(image)
    if cached is not None and cached[1] > now:
      return cached[0]
  reason = DockerBackend(image=image, config=cfg).unavailable_reason()
  with _docker_availability_lock:
    _docker_availability_cache[image] = (reason, time.monotonic() + ttl_s)
  return reason


def clear_docker_availability_cache() -> None:
  """Forget every memoised Docker availability answer."""
  with _docker_availability_lock:
    _docker_availability_cache.clear()
