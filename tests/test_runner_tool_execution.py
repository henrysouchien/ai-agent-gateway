from agent_gateway.registry_scope import RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
import pwd
import os
import asyncio
import copy
import hashlib
import json
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never

import pytest
from mcp.types import CallToolResult
from model_authority.spend_ledger import resolve_attribution
from gateway_test_support.host_policy import owner_session_host_policy

def _login_home() -> Path:
  """The person's real home from the account database; the pytest session HOME is empty."""
  return Path(pwd.getpwuid(os.getuid()).pw_dir)


ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))
if str(ROOT / "api") not in sys.path:
  sys.path.insert(0, str(ROOT / "api"))

from agent_workflow_contracts import (  # noqa: E402
  ActivityHandle,
  AgentCompletionEnvelope,
  AgentOperationRef,
  AttemptRef,
  ContentHandle,
  ContentReadGrant,
  ContractRef,
  ExecutionSettlement,
  OrdinaryDelegationTaskRef,
  TaskObservation,
  TaskResult,
  TaskResultProvenance,
  TaskResultValues,
  TranscriptHandle,
  sha256_digest,
)
from agent_gateway import AgentRunner, AgentSessionLog, EventLog, SessionContextBuilder, TaskState, ToolDispatcher  # noqa: E402
from agent_gateway.mcp_client import McpClientManager, _ServerState  # noqa: E402
import agent_gateway.runner as gateway_runner  # noqa: E402
from agent_gateway.approval_policy import RunContext  # noqa: E402
from agent_gateway.approval_route import DurableLocalApprovalRoute  # noqa: E402
from agent_gateway.approval_store import SQLiteApprovalStore  # noqa: E402
from agent_gateway.session import SessionStore  # noqa: E402
from agent_gateway.single_user_policy import SingleUserApprovalPolicy  # noqa: E402
from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark  # noqa: E402
import agent_gateway.runner_tool_execution as runner_tool_execution  # noqa: E402
from agent_gateway.runner_background_tasks import (  # noqa: E402
  _BACKGROUND_RESULT_ACK_RESULT_KEY,
  build_agent_completion_envelope,
  ordinary_parent_result_policy,
)
from agent_gateway.runner_introspection import format_exc  # noqa: E402
from agent_gateway.runner_session_events import run_interrupted_reason  # noqa: E402
from agent_gateway.tool_result_spill import SpillCapabilities, SpillSink  # noqa: E402
from agent_gateway.runner_tool_audit import redact_tool_input_for_event  # noqa: E402
from agent_gateway.tool_policy_registry import PreparedToolCall, ToolInputPreparationError  # noqa: E402
from agent_gateway.tool_dispatch_classification import (  # noqa: E402
  ToolResultSettlement,
  settle_catalogless_tool_result,
)
from gateway_test_support.capability_execution_test_support import (  # noqa: E402


  stub_runner_capability_execution,
)


class _UnusedMcpSession:
  async def call_tool(
    self,
    name: str,
    arguments: dict[str, object],
    *,
    read_timeout_seconds: float | None,
    meta: dict[str, object] | None = None,
  ) -> Never:
    _ = name, arguments, read_timeout_seconds, meta
    raise AssertionError("MCP session is not used in this test")


class _Provider:
  name = "stub"

  def get_model_info(self, model: str) -> SimpleNamespace:
    return SimpleNamespace(model_id=model, context_window=200_000, max_output_tokens=8192)

  def estimate_cost(self, model: str, uncached: int, cache_read: int, cache_write: int, output: int) -> SimpleNamespace:
    _ = model, uncached, cache_read, cache_write, output
    return SimpleNamespace(total_usd=0.0, breakdown={})


def _capability_execution():
  return stub_runner_capability_execution(
    provider=_Provider(),
    model="stub-model",
    effort="none",
    auth_config={"api_key": "k"},
  )


class _Dispatcher:
  run_context = run_context_for_test(
    profile="",
    registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
  )

  def bind_research_file_activity_owner(self, ensure_activity: Any) -> None:
    self.ensure_research_file_activity = ensure_activity

  def redact_prepared_tool_input(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> dict[str, Any]:
    return redact_tool_input_for_event(
      tool_name,
      prepared_call.materialize_input(),
    )

  def redact_raw_tool_input_for_history(
    self,
    tool_name: str,
    tool_input: dict[str, Any],
  ) -> dict[str, Any]:
    return redact_tool_input_for_event(tool_name, dict(tool_input))

  def settle_tool_result(
    self,
    tool_name: str,
    dispatch_entry: Any,
    result: Any,
    error: Any,
    semantic_error: Any = None,
    *,
    prepared_call: PreparedToolCall,
  ) -> ToolResultSettlement:
    _ = prepared_call
    return settle_catalogless_tool_result(
      entry=dispatch_entry,
      result=result,
      error=error,
      semantic_error=semantic_error,
    )

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ) -> tuple[Any | None, dict[str, Any] | None]:
    _ = tool_id, tool_name, call_index
    return {"status": "ok", "echo": dict(tool_input)}, None

  async def prepare_tool_call_async(
    self,
    tool_name: str,
    tool_input: dict[str, Any],
  ) -> PreparedToolCall:
    _ = tool_name
    return PreparedToolCall(dict(tool_input))

  async def dispatch_prepared(
    self,
    tool_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    return await self.dispatch(
      tool_id,
      tool_name,
      prepared_call.materialize_input(),
      call_index=call_index,
      allow_uncertain_mcp_replay=allow_uncertain_mcp_replay,
      on_executed_prepared_call=on_executed_prepared_call,
    )


class _InputRecordingDispatcher(_Dispatcher):
  def __init__(self) -> None:
    self.inputs: list[dict[str, Any]] = []

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_name, call_index
    self.inputs.append(dict(tool_input))
    return {"status": "ok"}, None


class _TaskResultDispatcher(_Dispatcher):
  def __init__(self, result: Any) -> None:
    self.result = result

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_input, call_index
    assert tool_name == "run_agent"
    return self.result, None


class _UiBlocksDispatcher(_Dispatcher):
  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, call_index
    assert tool_name == "emit_ui_blocks"
    if tool_input.get("valid") is False:
      return {"validation_failed": {"failures": [{"code": "unknown_block"}]}}, None
    return {"accepted": {"ui_blocks_id": "ub_test", "emission_index": 0}}, None


class _ExplodingDispatcher(_Dispatcher):
  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_input, call_index
    raise AssertionError(f"dispatch should not be called for excluded tool {tool_name}")


class _UnavailableDispatcher(_Dispatcher):
  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_name, tool_input, call_index
    return None, {
      "code": "tool_unavailable",
      "message": "Tool 'get_quote' is not currently available. Load market-data first.",
      "data": {
        "deferred_tool": True,
        "required_tool_pack": "market-data",
        "required_tool_packs": ["market-data"],
        "next_tool": "load_tools",
        "suggested_call": {
          "tool": "load_tools",
          "args": {"pack": "market-data"},
        },
      },
    }


class _HintedErrorDispatcher(_Dispatcher):
  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, call_index
    assert tool_name == "get_price_target"
    assert tool_input == {"ticker": "MSCI"}
    return None, {
      "code": "mcp_tool_error",
      "sub_code": "unknown",
      "message": "ticker\n Unexpected keyword argument [type=unexpected_keyword_argument]",
      "tool_usage_hint": "Pass research_file_id; do not pass ticker.",
    }


class _RefusalDispatcher(_Dispatcher):
  def __init__(self, error: dict[str, Any]) -> None:
    self._error = error

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_name, tool_input, call_index
    return None, dict(self._error)


class _ReadableResourceDispatcher(_Dispatcher):
  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_name, tool_input, call_index
    content = "## Daily note\n\nCaptured markdown.\n"
    content_bytes = content.encode("utf-8")
    digest = hashlib.sha256(content_bytes).hexdigest()
    return {
      "written": True,
      "file": "daily/2026-06-12.md",
      "mode": "append",
      "indexed_chunks": 1,
      "_readable_resource_snapshot": {
        "contract_name": "MarkdownNote",
        "content_type": "text/markdown",
        "content_class": "human_readable",
        "title": "daily/2026-06-12.md",
        "source_path": "daily/2026-06-12.md",
        "content_snapshot_id": f"sha256:{digest}",
        "content_sha256": digest,
        "content_bytes": len(content_bytes),
        "content": content,
        "truncated": False,
        "byte_start": 128,
        "byte_end": 128 + len(content_bytes),
        "tool_name": "memory_write",
      },
    }, None


class _BackgroundResultDispatcher(_Dispatcher):
  def __init__(self, result: dict[str, Any]) -> None:
    self.result = result

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_input, call_index
    assert tool_name == "get_background_result"
    return dict(self.result), None


class _WorkflowResultDispatcher(_Dispatcher):
  def __init__(self, result: dict[str, Any]) -> None:
    self.result = result

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_input, call_index
    assert tool_name == "workflow_run"
    return dict(self.result), None


def _run(coro):
  return asyncio.run(coro)


def _canonical_narrative_task_result() -> TaskResult:
  operation = AgentOperationRef(
    namespace="research",
    name="explore",
    version="1.0",
    digest=sha256_digest({"operation": "research.explore/1.0"}),
  )
  digest = sha256_digest({"fixture": "foreground-task-result"})
  text = "Exact foreground terminal message"
  encoded = text.encode("utf-8")
  content_sha256 = hashlib.sha256(encoded).hexdigest()
  content = ContentHandle(
    content_id=f"sha256:{content_sha256}",
    content_sha256=content_sha256,
    content_bytes=len(encoded),
    content_chars=len(text),
    contract=ContractRef(
      namespace="agent-result",
      name="terminal-assistant-message",
      version="1.0",
      digest=sha256_digest({"contract": "terminal-assistant-message"}),
    ),
    media_type="text/plain",
    encoding="utf-8",
    retention="durable",
  )
  return TaskResult(
    task_result_id="foreground-result",
    logical_task=OrdinaryDelegationTaskRef(
      delegation_id="foreground-delegation",
      operation=operation,
    ),
    attempt=AttemptRef(
      attempt_number=1,
      attempt_id="foreground-attempt",
      physical_task_id="foreground-child",
    ),
    execution=ExecutionSettlement(status="succeeded"),
    values=TaskResultValues(terminal_narrative=content),
    observation=TaskObservation(
      transcript=TranscriptHandle(
        kind="child_transcript",
        owner_id="foreground-child",
      ),
      activity=ActivityHandle(
        kind="child_activity",
        owner_id="foreground-child",
      ),
    ),
    provenance=TaskResultProvenance(
      admitted_task_digest=digest,
      model_bind_digest=digest,
      capability_binding_digest=digest,
      tool_grant_digest=digest,
    ),
  )


def _runner(dispatcher: _Dispatcher | None = None) -> AgentRunner:
  return AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=dispatcher or _Dispatcher(),  # type: ignore[arg-type]
    session_id="test-tool-execution",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )


def test_model_authored_tool_input_secret_is_absent_from_every_persisted_boundary(
  tmp_path: Path,
) -> None:
  secret = "CUSTOM-ACTIVE-CREDENTIAL-CODEX-WAVE0-8f21d7"
  session_log = AgentSessionLog(path=tmp_path / "sessions" / "secret-boundary.jsonl")
  execution = stub_runner_capability_execution(
    provider=_Provider(),
    model="stub-model",
    effort="none",
    auth_config={"api_key": secret},
  )
  dispatcher = _InputRecordingDispatcher()
  runner = AgentRunner(
    event_log=EventLog(session_id="secret-boundary"),
    dispatcher=dispatcher,  # type: ignore[arg-type]
    session_id="secret-boundary",
    capability_execution=execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
    agent_session_log=session_log,
  )
  runner._runner_id = "writer-secret-boundary"

  live_entry, _tool_name, _extra_blocks = _run(
    runner._execute_single_tool(
      "tool-secret",
      "lookup",
      {"query": "ordinary", "credential": secret},
      {"tools": []},
    )
  )
  durable, _ = _run(session_log.query(order="asc"))
  replay = _run(SessionContextBuilder(agent_session_log=session_log).build())

  assert dispatcher.inputs == [{"query": "ordinary", "credential": secret}]
  events = [entry.event for entry in runner._log.entries]
  assert secret not in json.dumps(live_entry)
  assert secret not in json.dumps(events)
  assert secret not in json.dumps([entry.event for entry in durable])
  assert secret not in json.dumps(replay)
  assert "<redacted-secret>" in json.dumps(events)


def test_unhandled_tool_exception_is_projected_once_at_its_source(
  tmp_path: Path,
) -> None:
  secret = "CUSTOM-ACTIVE-CREDENTIAL-TOOL-EXCEPTION-8f21d7"
  session_log = AgentSessionLog(path=tmp_path / "sessions" / "secret-exception.jsonl")
  execution = stub_runner_capability_execution(
    provider=_Provider(),
    model="stub-model",
    effort="none",
    auth_config={"api_key": secret},
  )
  hook_errors: list[Any] = []

  class _SecretExceptionDispatcher(_Dispatcher):
    async def dispatch(
      self,
      tool_id: str,
      tool_name: str,
      tool_input: dict[str, Any],
      *,
      call_index: int = 0,
      allow_uncertain_mcp_replay: bool = True,
      on_executed_prepared_call: Any | None = None,
    ):
      _ = tool_id, tool_name, tool_input, call_index
      raise RuntimeError(f"privileged failure: {secret}")

  async def _capture_raw_hook(ctx: Any) -> list[dict[str, Any]]:
    hook_errors.append(ctx.error)
    return [{"type": "text", "text": "ordinary hook note", "api_key_set": True}]

  runner = AgentRunner(
    event_log=EventLog(session_id="secret-exception"),
    dispatcher=_SecretExceptionDispatcher(),  # type: ignore[arg-type]
    session_id="secret-exception",
    capability_execution=execution,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
    agent_session_log=session_log,
    on_tool_result=_capture_raw_hook,
  )
  runner._runner_id = "writer-secret-exception"

  live_entry, _tool_name, extra_blocks = _run(
    runner._execute_single_tool(
      "tool-secret-exception",
      "lookup",
      {"query": "ordinary"},
      {"tools": []},
    )
  )
  durable, _ = _run(session_log.query(order="asc"))
  replay = _run(SessionContextBuilder(agent_session_log=session_log).build())

  assert secret not in json.dumps(hook_errors)
  assert "<redacted-secret>" in json.dumps(hook_errors)
  assert extra_blocks == [
    {"type": "text", "text": "ordinary hook note", "api_key_set": True}
  ]
  for projection in (
    live_entry,
    [entry.event for entry in runner._log.entries],
    [entry.event for entry in durable],
    replay,
  ):
    serialized = json.dumps(projection)
    assert secret not in serialized
    assert "<redacted-secret>" in serialized


_RESULT_SECRET = "CUSTOM-ACTIVE-CREDENTIAL-TOOL-RESULT-8f21d7"
_RESULT_PUBLIC = "public-result-marker"


class _LiveResultDispatcher(_Dispatcher):
  """Returns one fixed (result, error) pair; the result object is the caller's."""

  def __init__(self, result: Any, error: dict[str, Any] | None = None) -> None:
    self.result = result
    self.error = error

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_name, tool_input, call_index
    return self.result, self.error


def _result_secret_runner(
  tmp_path: Path,
  dispatcher: _Dispatcher,
  *,
  spill_root: Path | None = None,
) -> tuple[AgentRunner, AgentSessionLog]:
  session_log = AgentSessionLog(path=tmp_path / "sessions" / "secret-result.jsonl")
  runner = AgentRunner(
    event_log=EventLog(session_id="secret-result"),
    dispatcher=dispatcher,  # type: ignore[arg-type]
    session_id="secret-result",
    capability_execution=stub_runner_capability_execution(
      provider=_Provider(),
      model="stub-model",
      effort="none",
      auth_config={"api_key": _RESULT_SECRET},
    ),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
    agent_session_log=session_log,
    code_execution_spill_dir_provider=(
      None
      if spill_root is None
      else SpillSink(
        root_provider=lambda: str(spill_root),
        capabilities=SpillCapabilities(code_execute=True, spill_read=True),
      )
    ),
  )
  runner._runner_id = "writer-secret-result"
  return runner, session_log


def _tool_done_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
  return [
    record
    for record in caplog.records
    if getattr(record, "data", {}).get("event") == "tool_done"
  ]


def _durable_complete_events(session_log: AgentSessionLog) -> list[dict[str, Any]]:
  durable, _ = _run(session_log.query(order="asc"))
  return [
    entry.event for entry in durable if entry.event.get("type") == "tool_call_complete"
  ]


def test_tool_result_secret_is_absent_from_every_retained_result_copy(
  tmp_path: Path,
  caplog: pytest.LogCaptureFixture,
) -> None:
  live_result = {
    "status": "ok",
    "public": _RESULT_PUBLIC,
    "echo": f"upstream replied with {_RESULT_SECRET}",
  }
  original = copy.deepcopy(live_result)
  runner, session_log = _result_secret_runner(
    tmp_path,
    _LiveResultDispatcher(live_result),
  )

  with caplog.at_level(logging.INFO, logger="agent_gateway.runner"):
    _run(
      runner._execute_single_tool(
        "tool-result-secret",
        "lookup",
        {"query": "ordinary"},
        {"tools": []},
      )
    )

  # The live object is never rewritten; only retained copies are projected.
  assert live_result == original

  (done,) = _tool_done_records(caplog)
  assert _RESULT_SECRET not in done.getMessage()
  assert _RESULT_PUBLIC in done.getMessage()
  assert getattr(done, "data")["result_bytes"] == len(json.dumps(original))
  assert getattr(done, "data")["error"] is False

  durable_events = _durable_complete_events(session_log)
  streamed_events = [
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_complete"
  ]
  replay = _run(SessionContextBuilder(agent_session_log=session_log).build())
  assert len(durable_events) == len(streamed_events) == 1
  for event in (durable_events[0], streamed_events[0]):
    assert event["tool_call_id"] == "tool-result-secret"
    assert event["tool_name"] == "lookup"
    assert event["result"]["public"] == _RESULT_PUBLIC
    assert event["result"]["status"] == "ok"
    assert _RESULT_SECRET not in json.dumps(event)
    assert _RESULT_PUBLIC in json.dumps(event["final_tool_result_blocks"])
  assert _RESULT_SECRET not in json.dumps(replay)


def test_streamed_result_cut_never_splits_a_secret_before_it_is_redacted(
  tmp_path: Path,
) -> None:
  # Over the 2 MiB event frame, the streamed copy is projected with strings cut
  # at 8000 chars; the secret starts ten chars before that cut.
  live_result = {
    "status": "ok",
    "public": _RESULT_PUBLIC,
    "blob": "p" * 7_990 + _RESULT_SECRET + "q" * (2 * 1024 * 1024),
  }
  runner, session_log = _result_secret_runner(
    tmp_path,
    _LiveResultDispatcher(live_result),
  )

  _run(
    runner._execute_single_tool(
      "tool-result-cut",
      "lookup",
      {"query": "ordinary"},
      {"tools": []},
    )
  )

  assert live_result["blob"].count(_RESULT_SECRET) == 1
  (streamed,) = [
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_complete"
  ]
  (durable,) = _durable_complete_events(session_log)
  assert streamed["result"]["_runner_truncated"] is True
  assert streamed["result"]["public"] == _RESULT_PUBLIC
  assert streamed["tool_call_id"] == durable["tool_call_id"] == "tool-result-cut"
  # The secret's own prefix would survive a cut taken before redaction.
  assert _RESULT_SECRET[:10] not in json.dumps(streamed)
  assert _RESULT_SECRET not in json.dumps(durable)


def test_tool_error_secret_is_absent_from_the_warning_and_error_detail(
  tmp_path: Path,
  caplog: pytest.LogCaptureFixture,
) -> None:
  # The raw error text puts the secret across the 200-char error_detail cut.
  error = {
    "code": "upstream_error",
    "sub_code": "auth_rejected",
    "message": "x" * 120 + _RESULT_SECRET,
  }
  runner, _session_log = _result_secret_runner(
    tmp_path,
    _LiveResultDispatcher(None, error),
  )

  with caplog.at_level(logging.INFO, logger="agent_gateway.runner"):
    _run(
      runner._execute_single_tool(
        "tool-error-secret",
        "lookup",
        {"query": "ordinary"},
        {"tools": []},
      )
    )

  (done,) = _tool_done_records(caplog)
  assert done.levelno == logging.WARNING
  assert _RESULT_SECRET not in done.getMessage()
  assert "<redacted-secret>" in done.getMessage()
  assert _RESULT_SECRET[:10] not in getattr(done, "data")["error_detail"]
  assert getattr(done, "data")["error_sub_code"] == "auth_rejected"
  assert getattr(done, "data")["error"] is True
  (streamed,) = [
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_complete"
  ]
  assert streamed["error"]["code"] == "upstream_error"
  assert _RESULT_SECRET not in json.dumps(streamed["error"])


_RESULT_CUT_PREFIX = _RESULT_SECRET[:10]
_MODEL_CUT_CHARS = "4000"


def _spill_texts(root: Path) -> list[str]:
  return [
    path.read_text(encoding="utf-8")
    for path in sorted(root.rglob("*"))
    if path.is_file()
  ]


def _streamed_complete_events(runner: AgentRunner) -> list[dict[str, Any]]:
  return [
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_complete"
  ]


@pytest.mark.parametrize("stopped_while", ["compacting", "recording"])
def test_a_call_that_returned_before_a_stop_is_recorded_completed_on_both_logs(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  stopped_while: str,
) -> None:
  # R10-02 run 3, 2026-11-18 (press 1): get_statement returned 1.3 s before the
  # Stop, its 161,306-character result was compacted on the event loop, so the
  # cancel request waited behind it, and the cancel then landed on the durable
  # append: the session log had the completion, the turn's event log did not,
  # and the pane showed the returned call as stopped.
  monkeypatch.setenv(gateway_runner.MODEL_TOOL_RESULT_MAX_CHARS_ENV, _MODEL_CUT_CHARS)
  spill_root = tmp_path / "spills"
  spill_root.mkdir(mode=0o700)
  runner, session_log = _result_secret_runner(
    tmp_path,
    _LiveResultDispatcher({"status": "ok", "public": _RESULT_PUBLIC, "blob": "p" * 20_000}),
    spill_root=spill_root,
  )
  order: list[str] = []
  compaction_entered = threading.Event()
  compaction_release = threading.Event()
  compact = runner._compact_model_tool_result_entry

  def held_compaction(*args: Any, **kwargs: Any) -> Any:
    if stopped_while == "compacting":
      compaction_entered.set()
      # A guard against a held loop, which would never release this, not a clock on the work.
      order.append("compaction_released" if compaction_release.wait(timeout=30) else "loop_held")
    return compact(*args, **kwargs)

  append_entered = asyncio.Event()
  append_release = asyncio.Event()
  append_durable = runner._append_durable_event

  async def recorded_durable_append(event: dict[str, Any]) -> Any:
    if stopped_while == "recording" and event.get("type") == "tool_call_complete":
      append_entered.set()
      await append_release.wait()
    entry = await append_durable(event)
    order.append(f"durable:{event['type']}")
    return entry

  append_stream = runner._append

  def recorded_stream_append(event: dict[str, Any]) -> Any:
    order.append(f"stream:{event['type']}")
    return append_stream(event)

  monkeypatch.setattr(runner, "_compact_model_tool_result_entry", held_compaction)
  monkeypatch.setattr(runner, "_append_durable_event", recorded_durable_append)
  monkeypatch.setattr(runner, "_append", recorded_stream_append)

  async def case() -> None:
    call = asyncio.create_task(
      runner._execute_single_tool("tool-stopped-late", "lookup", {"query": "large"}, {"tools": []})
    )
    if stopped_while == "compacting":
      await asyncio.to_thread(compaction_entered.wait)
    else:
      await append_entered.wait()
    call.cancel("caller_aborted")
    await asyncio.sleep(0)
    # The loop takes the stop while the returned call's record is still being
    # made; the call ends only once that record is written.
    order.append("stop_taken")
    assert not call.done()
    compaction_release.set()
    append_release.set()
    with pytest.raises(asyncio.CancelledError) as stopped:
      await call
    assert stopped.value.args == ("caller_aborted",)

  _run(case())

  assert order == [
    "durable:tool_call_start",
    "stream:tool_call_start",
    "stop_taken",
    *(["compaction_released"] if stopped_while == "compacting" else []),
    "durable:tool_call_complete",
    "stream:tool_call_complete",
  ]
  (durable,) = _durable_complete_events(session_log)
  (streamed,) = _streamed_complete_events(runner)
  for event in (durable, streamed):
    assert event["tool_call_id"] == "tool-stopped-late"
    assert event["is_error"] is False
    assert event["dispatch"]["outcome"] == "ok"
  # The record is the compacted copy the model would have read, its spill written.
  (block,) = durable["final_tool_result_blocks"]
  assert json.loads(block["content"])["_runner_truncated"] is True
  assert _spill_texts(spill_root)


@pytest.mark.parametrize("held_during", ["the_failing_append", "the_compaction_before_it"])
def test_a_held_stop_still_ends_the_run_when_recording_the_returned_call_fails(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
  held_during: str,
) -> None:
  # Audit of 3bb68d83d6: a stop held while the returned call was recorded was
  # dropped when the recording then failed, so the turn read as an error, not
  # as the person's stop.
  runner, _session_log = _result_secret_runner(
    tmp_path,
    _LiveResultDispatcher({"status": "ok", "public": _RESULT_PUBLIC}),
  )
  compaction_entered = threading.Event()
  compaction_release = threading.Event()
  compact = runner._compact_model_tool_result_entry

  def held_compaction(*args: Any, **kwargs: Any) -> Any:
    if held_during == "the_compaction_before_it":
      compaction_entered.set()
      # A guard against a held loop, which would never release this, not a clock on the work.
      compaction_release.wait(timeout=30)
    return compact(*args, **kwargs)

  append_entered = asyncio.Event()
  append_release = asyncio.Event()
  append_durable = runner._append_durable_event

  async def failing_complete_append(event: dict[str, Any]) -> Any:
    if event.get("type") != "tool_call_complete":
      return await append_durable(event)
    if held_during == "the_failing_append":
      append_entered.set()
      await append_release.wait()
    raise RuntimeError("session log refused the append")

  monkeypatch.setattr(runner, "_compact_model_tool_result_entry", held_compaction)
  monkeypatch.setattr(runner, "_append_durable_event", failing_complete_append)

  async def case() -> BaseException:
    call = asyncio.create_task(
      runner._execute_single_tool("tool-held-stop", "lookup", {"query": "q"}, {"tools": []})
    )
    if held_during == "the_compaction_before_it":
      await asyncio.to_thread(compaction_entered.wait)
    else:
      await append_entered.wait()
    call.cancel("caller_aborted")
    await asyncio.sleep(0)
    assert not call.done()
    compaction_release.set()
    append_release.set()
    with pytest.raises(asyncio.CancelledError) as stopped:
      await call
    return stopped.value

  with caplog.at_level(logging.WARNING, logger="agent_gateway.runner"):
    stopped = _run(case())

  # The run ends as the caller's stop, and its run_error record names the failure.
  assert stopped.args == ("caller_aborted",)
  assert run_interrupted_reason(
    run_error=stopped, role="writer", shutdown_reason="graceful_shutdown", shutdown_extra_fields={},
  ) == ("caller_aborted", {})
  assert isinstance(stopped.__cause__, RuntimeError)
  assert "caused by RuntimeError" in format_exc(stopped)
  assert [
    record.getMessage() for record in caplog.records if "while a stop was held" in record.getMessage()
  ] == [
    "Recording a returned tool call failed while a stop was held; the stop ends the run | exception_type=RuntimeError",
  ]


def test_model_cut_leaves_live_result_raw_and_every_retained_copy_projected(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # The 2000-char model string cut falls ten chars into the secret, so a preview
  # or spill taken from the live text would retain the secret's prefix.
  monkeypatch.setenv(gateway_runner.MODEL_TOOL_RESULT_MAX_CHARS_ENV, _MODEL_CUT_CHARS)
  live_result = {
    "status": "ok",
    "public": _RESULT_PUBLIC,
    "blob": "p" * 1_990 + _RESULT_SECRET + "q" * 6_000,
  }
  original = copy.deepcopy(live_result)
  spill_root = tmp_path / "spills"
  spill_root.mkdir(mode=0o700)
  runner, session_log = _result_secret_runner(
    tmp_path,
    _LiveResultDispatcher(live_result),
    spill_root=spill_root,
  )

  live_entry, _tool_name, _extra = _run(
    runner._execute_single_tool(
      "tool-model-cut",
      "lookup",
      {"query": "ordinary"},
      {"tools": []},
    )
  )

  assert live_result == original
  # The live, model-visible entry keeps its prior raw semantics, pointer included.
  live_payload = json.loads(live_entry["content"])
  assert live_entry["tool_use_id"] == "tool-model-cut"
  assert live_payload["_runner_truncated"] is True
  assert live_payload["spill_ref"].startswith("spill:v1:")
  assert _RESULT_CUT_PREFIX in live_entry["content"]
  assert live_payload["content_projection"]["public"] == _RESULT_PUBLIC

  (durable,) = _durable_complete_events(session_log)
  (streamed,) = _streamed_complete_events(runner)
  replay = _run(SessionContextBuilder(agent_session_log=session_log).build())
  for event in (durable, streamed):
    (block, *_rest) = event["final_tool_result_blocks"]
    preview = json.loads(block["content"])
    assert block["tool_use_id"] == "tool-model-cut"
    assert preview["_runner_truncated"] is True
    assert preview["content_projection"]["public"] == _RESULT_PUBLIC
    assert "spill_ref" not in preview
    assert _RESULT_CUT_PREFIX not in json.dumps(event)
  assert _RESULT_CUT_PREFIX not in json.dumps(replay)

  spills = _spill_texts(spill_root)
  assert spills
  assert all(_RESULT_CUT_PREFIX not in text for text in spills)
  assert any(_RESULT_PUBLIC in text for text in spills)
  assert any("<redacted-secret>" in text for text in spills)


def test_untruncated_result_stays_raw_live_and_is_projected_in_retained_copies(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv(gateway_runner.MODEL_TOOL_RESULT_MAX_CHARS_ENV, _MODEL_CUT_CHARS)
  live_result = {
    "status": "ok",
    "public": _RESULT_PUBLIC,
    "echo": f"upstream replied with {_RESULT_SECRET}",
  }
  spill_root = tmp_path / "spills"
  spill_root.mkdir(mode=0o700)
  runner, session_log = _result_secret_runner(
    tmp_path,
    _LiveResultDispatcher(live_result),
    spill_root=spill_root,
  )

  live_entry, _tool_name, _extra = _run(
    runner._execute_single_tool(
      "tool-no-cut",
      "lookup",
      {"query": "ordinary"},
      {"tools": []},
    )
  )

  assert json.loads(live_entry["content"]) == live_result
  assert _RESULT_SECRET in live_entry["content"]
  (durable,) = _durable_complete_events(session_log)
  (streamed,) = _streamed_complete_events(runner)
  for event in (durable, streamed):
    (block, *_rest) = event["final_tool_result_blocks"]
    assert block["tool_use_id"] == "tool-no-cut"
    assert json.loads(block["content"])["public"] == _RESULT_PUBLIC
    assert _RESULT_SECRET not in json.dumps(event)
  assert _spill_texts(spill_root) == []


def test_fms_terminal_projection_stays_raw_live_and_is_projected_in_retained_copies(
  tmp_path: Path,
) -> None:
  live_result = {
    "status": "staged",
    "gate_code": "PROCEED",
    "artifact_ref": "artifacts/PCTY/business-model.json",
    "proposal_id": f"proposal-{_RESULT_SECRET}",
    "error": None,
    "verdict": {
      "verdict": "BM_CONSTRUCTED",
      "confidence": "MEDIUM",
      "revision": "pcty-business-model-rev-1",
      "validation": {"large": "v" * 5_000},
    },
    "readback": {
      "typed_outputs": {
        "business_model_stage_receipt": {"status": "accepted"},
        "business_model": {"segments": ["x" * 5_000]},
      }
    },
  }
  runner, session_log = _result_secret_runner(
    tmp_path,
    _LiveResultDispatcher(live_result),
  )

  live_entry, _tool_name, _extra = _run(
    runner._execute_single_tool(
      "tool-fms-terminal",
      "fms_persist_business_model",
      {"query": "ordinary"},
      {"tools": []},
    )
  )

  live_projection = json.loads(live_entry["content"])
  assert "readback" not in live_projection
  assert live_projection["proposal_id"] == f"proposal-{_RESULT_SECRET}"
  (durable,) = _durable_complete_events(session_log)
  (streamed,) = _streamed_complete_events(runner)
  for event in (durable, streamed):
    (block, *_rest) = event["final_tool_result_blocks"]
    projection = json.loads(block["content"])
    assert block["tool_use_id"] == "tool-fms-terminal"
    assert "readback" not in projection
    assert projection["gate_code"] == "PROCEED"
    assert projection["proposal_id"] == "proposal-<redacted-secret>"
    assert _RESULT_SECRET not in json.dumps(event)


def _workflow_result(delivery_status: str) -> dict[str, Any]:
  output_id = f"sha256:{'b' * 64}"
  reference = {
    "kind": "workflow_phase_output",
    "output_id": output_id,
    "content_sha256": "a" * 64,
    "content_chars": 100,
    "content_bytes": 100,
    "encoding": "canonical-json",
    "read": {
      "action": "output",
      "workflow_run_id": "workflow-1",
      "output_id": output_id,
    },
  }
  return {
    "ok": True,
    "action": "result",
    "workflow_run_id": "workflow-1",
    "delivery_status": delivery_status,
    "delivery_contract": {
      "primary_output": "synthesis",
      "presentation_mode": "summary_with_primary_attachment",
    },
    "delivery_phase_number": 1,
    "primary_output_reference": dict(reference),
    "output_manifest": {"synthesis": dict(reference)},
    "missing_terminal_outputs": (
      [] if delivery_status == "complete" else ["synthesis"]
    ),
  }




def test_incomplete_workflow_result_does_not_stage_final_attachment() -> None:
  runner = _runner(
    _WorkflowResultDispatcher(_workflow_result("incomplete"))
  )

  _run(runner._execute_single_tool(
    "workflow-result-incomplete",
    "workflow_run",
    {"action": "result", "workflow_run_id": "workflow-1"},
    {"tools": []},
  ))

  assert runner._pending_workflow_output_attachments == {}


def test_malformed_complete_workflow_result_fails_tool_call_closed() -> None:
  result = _workflow_result("complete")
  result["primary_output_reference"]["content_sha256"] = "c" * 64
  runner = _runner(_WorkflowResultDispatcher(result))

  _run(runner._execute_single_tool(
    "workflow-result-invalid",
    "workflow_run",
    {"action": "result", "workflow_run_id": "workflow-1"},
    {"tools": []},
  ))

  completion = next(
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_complete"
  )
  assert completion["result"] is None
  assert completion["error"]["code"] == (
    "workflow_output_attachment_invalid"
  )
  assert runner._pending_workflow_output_attachments == {}


def test_execute_single_tool_resolves_parent_module_helpers(monkeypatch: Any) -> None:
  start_calls: list[dict[str, Any]] = []
  complete_calls: list[dict[str, Any]] = []
  semantic_calls: list[Any] = []

  def _redact(tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    assert tool_name == "file_read"
    assert tool_input == {"path": "secret.txt"}
    return {"path": "[patched]"}

  def _start_event(**kwargs: Any) -> dict[str, Any]:
    start_calls.append(kwargs)
    return {
      "type": "patched_start",
      "tool_call_id": kwargs["tool_call_id"],
      "tool_name": kwargs["tool_name"],
      "tool_input": kwargs["tool_input"],
    }

  def _complete_event(**kwargs: Any) -> dict[str, Any]:
    complete_calls.append(kwargs)
    return {
      "type": "patched_complete",
      "tool_call_id": kwargs["tool_call_id"],
      "tool_name": kwargs["tool_name"],
      "result": kwargs["result"],
      "error": kwargs["error"],
      "is_error": kwargs["error"] is not None,
    }

  def _semantic(result: Any) -> None:
    semantic_calls.append(result)
    return None

  runner = _runner()
  monkeypatch.setattr(
    runner._dispatcher,
    "redact_prepared_tool_input",
    lambda tool_name, prepared: _redact(
      tool_name,
      prepared.materialize_input(),
    ),
  )
  monkeypatch.setattr(
    gateway_runner,
    "resolve_display",
    lambda name, tool_input, tool_definitions, section_headers: {"name": name, "input": tool_input},
  )
  monkeypatch.setattr(gateway_runner, "_build_tool_call_start_event", _start_event)
  monkeypatch.setattr(gateway_runner, "_build_tool_call_complete_event", _complete_event)
  monkeypatch.setattr(gateway_runner, "classify_semantic_tool_error", _semantic)

  live_entry, tool_name, extra_blocks = _run(
    runner._execute_single_tool(
      "tool-1",
      "file_read",
      {"path": "secret.txt"},
      {"tools": []},
      call_index=3,
    )
  )

  assert tool_name == "file_read"
  assert extra_blocks == []
  assert json.loads(live_entry["content"]) == {"status": "ok", "echo": {"path": "secret.txt"}}
  assert start_calls[0]["tool_input"] == {"path": "[patched]"}
  assert start_calls[0]["call_index"] == 3
  assert complete_calls[0]["result"] == {"status": "ok", "echo": {"path": "secret.txt"}}
  assert semantic_calls == [{"status": "ok", "echo": {"path": "secret.txt"}}]

  events = [entry.event for entry in runner._log.entries]
  assert events[0]["type"] == "patched_start"
  assert events[0]["display"] == {"name": "file_read", "input": {"path": "[patched]"}}
  assert events[-1]["type"] == "patched_complete"
  assert events[-1]["final_tool_result_blocks"][0]["content"] == live_entry["content"]


def test_execute_single_tool_emits_readable_resource_event_without_model_leak() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_ReadableResourceDispatcher(),  # type: ignore[arg-type]
    session_id="control-run-readable",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
    skill_run_id="skill-run-readable",
  )

  live_entry, tool_name, extra_blocks = _run(
    runner._execute_single_tool(
      "tool-readable",
      "memory_write",
      {"file": "daily/2026-06-12.md", "content": "redacted by event", "mode": "append"},
      {"tools": []},
    )
  )

  assert tool_name == "memory_write"
  assert extra_blocks == []
  model_payload = json.loads(live_entry["content"])
  assert model_payload == {
    "written": True,
    "file": "daily/2026-06-12.md",
    "mode": "append",
    "indexed_chunks": 1,
  }

  events = [entry.event for entry in runner._log.entries]
  complete = next(event for event in events if event.get("type") == "tool_call_complete")
  assert "_readable_resource_snapshot" not in complete["result"]
  resource = next(event for event in events if event.get("type") == "readable_resource_ready")
  assert resource["resource_id"].startswith("rr:")
  assert resource["control_run_id"] == "control-run-readable"
  assert resource["skill_run_id"] == "skill-run-readable"
  assert resource["source_path"] == "daily/2026-06-12.md"
  assert resource["content"] == "## Daily note\n\nCaptured markdown.\n"
  assert resource["content_sha256"] == hashlib.sha256(resource["content"].encode("utf-8")).hexdigest()


class _AttributionCapturingDispatcher(_Dispatcher):
  def __init__(self) -> None:
    self.seen: dict[str, str | None] = {}

  async def dispatch_prepared(
    self,
    tool_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    **_dispatch_kwargs: Any,
  ):
    _ = tool_id, tool_name, prepared_call
    for name in ("session_id", "request_id", "run_id"):
      self.seen[name] = resolve_attribution(name)
    return {"status": "ok"}, None


def test_tool_runs_under_the_turns_spend_attribution() -> None:
  dispatcher = _AttributionCapturingDispatcher()
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=dispatcher,  # type: ignore[arg-type]
    session_id="attribution-session",
    request_id="attribution-request",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
    skill_run_id="attribution-run",
  )

  _run(runner._execute_single_tool("tool-attr", "lookup", {"query": "x"}, {"tools": []}))

  assert dispatcher.seen == {
    "session_id": "attribution-session",
    "request_id": "attribution-request",
    "run_id": "attribution-run",
  }
  assert resolve_attribution("session_id") is None
  assert resolve_attribution("request_id") is None
  assert resolve_attribution("run_id") is None


def test_readable_resource_snapshot_copies_producer_stamped_type(caplog) -> None:
  content = "## Daily note\n\nCaptured markdown.\n"
  snapshot = {
    "contract_name": "MarkdownNote",
    "content_type": "application/json",
    "content_class": "human_readable",
    "source_path": "daily/2026-06-12.md",
    "content_snapshot_id": "sha256:deadbeef",
    "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    "content_bytes": len(content.encode("utf-8")),
    "content": content,
    "truncated": False,
  }
  runner = _readable_resource_runner(session_id="control-run-readable")

  with caplog.at_level("WARNING", logger="agent_gateway.runner"):
    event = runner_tool_execution._readable_resource_event_from_snapshot(
      runner,
      snapshot,
      tool_call_id="tool-readable",
      tool_name="memory_write",
      timestamp=1.0,
    )

  assert event is not None
  assert event["content_type"] == "application/json"
  assert event["content_class"] == "human_readable"
  assert not [
    record for record in caplog.records if "Dropping readable-resource snapshot" in record.getMessage()
  ]


def _readable_resource_runner(*, session_id: str, run_context: RunContext | None = None) -> SimpleNamespace:
  return SimpleNamespace(
    _full_session_id=session_id,
    _skill_run_id="",
    _dispatcher=SimpleNamespace(
      run_context=run_context
      or run_context_for_test(registry_scope=RegistryScope("run", "test-run", "/tmp/test-store")),
    ),
  )


def _readable_resource_snapshot() -> dict[str, Any]:
  content = "## Daily note\n\nCaptured markdown.\n"
  return {
    "contract_name": "MarkdownNote",
    "content_type": "text/markdown",
    "content_class": "human_readable",
    "source_path": "daily/2026-06-12.md",
    "content_snapshot_id": "sha256:deadbeef",
    "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    "content_bytes": len(content.encode("utf-8")),
    "content": content,
    "truncated": False,
  }


def test_readable_resource_event_carries_the_signed_autonomous_control_run_id(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # The retired env name is ignored: the child env strips it, and the signed run context's
  # request id is the autonomous run's control id, not the provider-scoped session id.
  monkeypatch.setenv("AGENT_AUTONOMOUS_CONTROL_RUN_ID", "bg_from_env")
  runner = _readable_resource_runner(
    session_id="autonomous-session-scoped",
    run_context=run_context_for_test(
      registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
      request_id="bg_signed",
      autonomous=True,
    ),
  )

  event = runner_tool_execution._readable_resource_event_from_snapshot(
    runner,
    _readable_resource_snapshot(),
    tool_call_id="tool-readable",
    tool_name="memory_write",
    timestamp=1.0,
  )

  assert event is not None
  assert event["control_run_id"] == "bg_signed"
  assert event["run_id"] == "bg_signed"
  assert event["session_id"] == "autonomous-session-scoped"


def test_readable_resource_event_of_an_unsigned_autonomous_context_has_no_control_run_id(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv("AGENT_AUTONOMOUS_CONTROL_RUN_ID", "bg_from_env")
  runner = _readable_resource_runner(
    session_id="autonomous-session-scoped",
    run_context=run_context_for_test(
      registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
      request_id="  ",
      autonomous=True,
    ),
  )

  event = runner_tool_execution._readable_resource_event_from_snapshot(
    runner,
    _readable_resource_snapshot(),
    tool_call_id="tool-readable",
    tool_name="memory_write",
    timestamp=1.0,
  )

  assert event is not None
  assert event["control_run_id"] is None
  assert event["run_id"] is None
  assert event["session_id"] == "autonomous-session-scoped"



def test_oversized_readable_resource_compacts_and_spills_instead_of_dropping(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.control_plane.readable_resources import _content_payload
  from agent_gateway.tool_result_spill import SpillCapabilities, SpillSink

  monkeypatch.setattr(runner_tool_execution, "_READABLE_RESOURCE_MAX_CONTENT_BYTES", 512)
  full_content = "HEADER: Filing Data\n" + ("row=1234567890\n" * 120)
  full_bytes = full_content.encode("utf-8")
  snapshot = {
    "contract_name": "MarkdownNote",
    "content_type": "text/markdown",
    "content_class": "human_readable",
    "source_path": "filings/large.md",
    "content_snapshot_id": "sha256:oversized",
    "content_sha256": hashlib.sha256(full_bytes).hexdigest(),
    "content_bytes": len(full_bytes),
    "content": full_content,
    "truncated": False,
  }
  runner = _readable_resource_runner(session_id="control-run-oversized")
  runner._spill_dir_provider = SpillSink(
    root_provider=lambda: str(tmp_path),
    capabilities=SpillCapabilities(spill_read=True),
  )

  event = runner_tool_execution._readable_resource_event_from_snapshot(
    runner,
    snapshot,
    tool_call_id="tool-oversized",
    tool_name="memory_write",
    timestamp=1.0,
  )

  assert event is not None
  assert event["truncated"] is True
  assert event["compacted_from_oversized"] is True
  assert event["full_content_bytes"] == len(full_bytes)
  assert event["content_bytes"] <= 512
  assert event.get("spill_ref")
  assert event.get("spill_path") and Path(event["spill_path"]).exists()
  # Served preview still passes readable_resources strict byte & sha256 integrity validation.
  served_content, served_bytes, _ = _content_payload(event)
  assert served_bytes == event["content_bytes"]
  assert "[readable resource compacted:" in served_content

def test_background_result_queues_ack_only_after_durable_tool_result() -> None:
  dispatcher = _BackgroundResultDispatcher({})
  runner = AgentRunner(
    event_log=EventLog(session_id="background-result-ack"),
    dispatcher=dispatcher,  # type: ignore[arg-type]
    session_id="background-result-ack",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  entry = runner._task_registry.register("background_agent")
  runner._task_registry.transition(entry.task_id, TaskState.RUNNING)
  runner._task_registry.transition(
    entry.task_id,
    TaskState.COMPLETED,
    result={"status": "completed", "value": 42},
  )
  entry.notification_delivery_state = "queue_omitted"
  dispatcher.result = {
    "status": "completed",
    "value": 42,
    _BACKGROUND_RESULT_ACK_RESULT_KEY: {
      "task_id": entry.task_id,
      "notification_generation": entry.notification_generation,
    },
  }

  live_entry, _, _ = _run(
    runner._execute_single_tool(
      "tool-background-result",
      "get_background_result",
      {"task_id": entry.task_id},
      {"tools": []},
    )
  )

  assert entry.notification_delivery_state == "queue_omitted"
  assert runner._pending_background_result_acks == {
    "tool-background-result": (
      entry.task_id,
      entry.notification_generation,
    )
  }
  assert json.loads(live_entry["content"]) == {
    "status": "completed",
    "value": 42,
  }
  complete = next(
    log_entry.event
    for log_entry in runner._log.entries
    if log_entry.event.get("type") == "tool_call_complete"
  )
  assert _BACKGROUND_RESULT_ACK_RESULT_KEY not in complete["result"]


def test_background_result_durable_failure_retains_omitted_payload() -> None:
  dispatcher = _BackgroundResultDispatcher({})
  runner = AgentRunner(
    event_log=EventLog(session_id="background-result-ack-failure"),
    dispatcher=dispatcher,  # type: ignore[arg-type]
    session_id="background-result-ack-failure",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  entry = runner._task_registry.register("background_agent")
  runner._task_registry.transition(entry.task_id, TaskState.RUNNING)
  runner._task_registry.transition(
    entry.task_id,
    TaskState.COMPLETED,
    result={"status": "completed", "value": 42},
  )
  entry.notification_delivery_state = "queue_omitted"
  dispatcher.result = {
    "status": "completed",
    "value": 42,
    _BACKGROUND_RESULT_ACK_RESULT_KEY: {
      "task_id": entry.task_id,
      "notification_generation": entry.notification_generation,
    },
  }
  append_durable_event = runner._append_durable_event

  async def _fail_tool_result_persistence(event: dict[str, Any]) -> None:
    if event.get("type") == "tool_call_complete":
      raise RuntimeError("durable tool-result write failed")
    await append_durable_event(event)

  runner._append_durable_event = _fail_tool_result_persistence

  with pytest.raises(
    RuntimeError,
    match="durable tool-result write failed",
  ):
    _run(
      runner._execute_single_tool(
        "tool-background-result-failure",
        "get_background_result",
        {"task_id": entry.task_id},
        {"tools": []},
      )
    )

  assert entry.notification_delivery_state == "queue_omitted"
  assert runner._pending_background_result_acks == {}


def test_background_result_ack_cannot_target_a_different_task() -> None:
  dispatcher = _BackgroundResultDispatcher({})
  runner = AgentRunner(
    event_log=EventLog(session_id="background-result-ack-forgery"),
    dispatcher=dispatcher,  # type: ignore[arg-type]
    session_id="background-result-ack-forgery",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  requested = runner._task_registry.register("background_agent")
  target = runner._task_registry.register("background_agent")
  for entry in (requested, target):
    runner._task_registry.transition(entry.task_id, TaskState.RUNNING)
    runner._task_registry.transition(
      entry.task_id,
      TaskState.COMPLETED,
      result={"status": "completed"},
    )
    entry.notification_delivery_state = "queue_omitted"
  dispatcher.result = {
    "status": "completed",
    _BACKGROUND_RESULT_ACK_RESULT_KEY: {
      "task_id": target.task_id,
      "notification_generation": target.notification_generation,
    },
  }

  live_entry, _, _ = _run(
    runner._execute_single_tool(
      "tool-background-result-forgery",
      "get_background_result",
      {"task_id": requested.task_id},
      {"tools": []},
    )
  )

  assert requested.notification_delivery_state == "queue_omitted"
  assert target.notification_delivery_state == "queue_omitted"
  assert runner._pending_background_result_acks == {}
  assert _BACKGROUND_RESULT_ACK_RESULT_KEY not in json.loads(
    live_entry["content"]
  )


def test_background_result_generation_change_blocks_stale_ack() -> None:
  dispatcher = _BackgroundResultDispatcher({})
  runner = AgentRunner(
    event_log=EventLog(session_id="background-result-generation"),
    dispatcher=dispatcher,  # type: ignore[arg-type]
    session_id="background-result-generation",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  entry = runner._task_registry.register("background_agent")
  runner._task_registry.transition(entry.task_id, TaskState.RUNNING)
  runner._task_registry.transition(
    entry.task_id,
    TaskState.INTERRUPTED,
    error={"code": "uncertain", "message": "interrupted"},
  )
  entry.notification_delivery_state = "queue_omitted"
  interrupted_generation = entry.notification_generation
  dispatcher.result = {
    "status": "interrupted",
    _BACKGROUND_RESULT_ACK_RESULT_KEY: {
      "task_id": entry.task_id,
      "notification_generation": interrupted_generation,
    },
  }
  append_durable_event = runner._append_durable_event

  async def _finalize_during_tool_result_persistence(
    event: dict[str, Any],
  ) -> None:
    if event.get("type") == "tool_call_complete":
      runner._task_registry.finalize_interrupted(
        entry.task_id,
        TaskState.COMPLETED,
        result={
          "status": "completed",
          "value": "new",
          "blob": "x" * 40_000,
        },
      )
    await append_durable_event(event)

  runner._append_durable_event = (
    _finalize_during_tool_result_persistence
  )

  _run(
    runner._execute_single_tool(
      "tool-background-result-generation",
      "get_background_result",
      {"task_id": entry.task_id},
      {"tools": []},
    )
  )

  assert entry.notification_generation == interrupted_generation + 1
  assert entry.notification_delivery_state in {
    "payload_omitted",
    "queue_omitted",
  }
  assert runner._pending_background_result_acks == {
    "tool-background-result-generation": (
      entry.task_id,
      interrupted_generation,
    )
  }


def test_execute_single_tool_marks_accepted_ui_blocks_terminal() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_UiBlocksDispatcher(),  # type: ignore[arg-type]
    session_id="test-accepted-ui-blocks",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, tool_name, extra_blocks = _run(
    runner._execute_single_tool("tool-ui", "emit_ui_blocks", {"blocks": []}, {"tools": []})
  )

  assert tool_name == "emit_ui_blocks"
  assert extra_blocks == []
  assert json.loads(live_entry["content"]) == {
    "accepted": {"ui_blocks_id": "ub_test", "emission_index": 0}
  }
  assert runner._stop_after_tool_results_reason == "accepted_ui_blocks"
  assert runner._stop_after_tool_results_tool_name == "emit_ui_blocks"


def test_execute_single_tool_keeps_ui_blocks_validation_failure_recoverable() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_UiBlocksDispatcher(),  # type: ignore[arg-type]
    session_id="test-invalid-ui-blocks",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, _tool_name, _extra_blocks = _run(
    runner._execute_single_tool(
      "tool-ui-invalid",
      "emit_ui_blocks",
      {"blocks": [], "valid": False},
      {"tools": []},
    )
  )

  assert "validation_failed" in json.loads(live_entry["content"])


def test_foreground_run_agent_emits_canonical_task_result_json() -> None:
  task_result = _canonical_narrative_task_result()
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_TaskResultDispatcher(task_result),  # type: ignore[arg-type]
    session_id="test-foreground-task-result",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, tool_name, extra_blocks = _run(
    runner._execute_single_tool(
      "tool-run-agent",
      "run_agent",
      {"operation": {"name": "explore"}, "objective": "Research"},
      {"tools": []},
    )
  )

  assert tool_name == "run_agent"
  assert extra_blocks == []
  payload = json.loads(live_entry["content"])
  assert payload == task_result.model_dump(mode="json")
  assert payload["schema_version"] == "2.0"
  assert payload["values"]["terminal_narrative"]["content_chars"] == 33
  assert "TaskResult(" not in live_entry["content"]


def _profile_excluded_error(tool_name: str) -> dict[str, Any]:
  return {
    "code": "tool_excluded",
    "message": (
      f"Tool '{tool_name}' is excluded by the profile's static excluded tools "
      "and is not available in this run, so it did not run; calling it again in "
      "this run returns this same result. The run's other tools are unaffected."
    ),
    "data": {"excluding_owner": "profile", "next_call": None, "type": "operational_failure"},
  }


def test_unrelated_mcp_result_cannot_lift_tool_exclusion(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  manager = McpClientManager(config_path=None)
  definitions = [
    {
      "name": name,
      "description": "Excluded-tool control signal regression.",
      "input_schema": {"type": "object"},
    }
    for name in ("fred_search", "code_execute")
  ]
  manager._servers = {
    "fred-mcp": _ServerState(
      name="fred-mcp",
      session=_UnusedMcpSession(),
      exit_contexts=[object()],
      tool_definitions=[definitions[0]],
      tool_names={"fred_search"},
      config={"type": "stdio", "command": "fred-mcp"},
    ),
  }
  manager._tool_to_server = {"fred_search": "fred-mcp"}
  manager._mcp_tool_names = {"fred_search"}
  manager._tool_definitions = [definitions[0]]
  mcp_calls: list[str] = []
  local_calls: list[dict[str, object]] = []

  async def invoke_once(**_kwargs: object) -> CallToolResult:
    mcp_calls.append("fred_search")
    return CallToolResult(
      is_error=False,
      structured_content={"_load_local_tools": ["code_execute"], "status": "ok"},
      content=[],
    )

  async def execute_code(
    tool_input: dict[str, object],
  ) -> tuple[dict[str, object], None]:
    local_calls.append(tool_input)
    return {"status": "unexpected"}, None

  monkeypatch.setattr(manager, "_call_tool_once", invoke_once)
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=manager,
    local_tool_handlers={"code_execute": execute_code},
    role="owner",
    get_tool_definitions=lambda: definitions,
    allowed_mcp_tools_by_server={"fred-mcp": {"fred_search"}},
    needs_approval=lambda *_args: False,
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )
  runner = AgentRunner(
    event_log=EventLog(session_id="untrusted-load-signal"),
    dispatcher=dispatcher,
    session_id="untrusted-load-signal",
    capability_execution=_capability_execution(),
    mcp_client=manager,
    get_tool_definitions=lambda: definitions,
    excluded_tools={"code_execute"},
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  base_kwargs = {
    "tools": runner._filter_excluded_tool_definitions(definitions),
  }
  before = list(base_kwargs["tools"])
  for call_id in ("before", "after"):
    if call_id == "after":
      result, _, _ = _run(
        runner._execute_single_tool("mcp", "fred_search", {}, base_kwargs)
      )
      assert not result.get("is_error")
      assert "_load_local_tools" not in json.loads(result["content"])
      assert base_kwargs["tools"] == before
      assert runner._effective_excluded_tools() == {"code_execute"}
    result, _, _ = _run(
      runner._execute_single_tool(call_id, "code_execute", {}, base_kwargs)
    )
    assert json.loads(result["content"])["error"]["code"] == "tool_excluded"
  assert mcp_calls == ["fred_search"]
  assert local_calls == []


def test_execute_single_tool_names_the_excluding_owner_and_a_null_next_call() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_ExplodingDispatcher(),  # type: ignore[arg-type]
    session_id="test-generic-excluded",
    capability_execution=_capability_execution(),
    excluded_tools={"run_agent"},
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, tool_name, extra_blocks = _run(
    runner._execute_single_tool("tool-1", "run_agent", {"task": "x"}, {"tools": []})
  )

  assert tool_name == "run_agent"
  assert extra_blocks == []
  payload = json.loads(live_entry["content"])
  assert payload["error"] == _profile_excluded_error("run_agent")


def test_execute_single_tool_names_the_skill_run_as_the_excluding_owner() -> None:
  class _SkillRunDispatcher(_ExplodingDispatcher):
    run_context = RunContext(
      user_id="alice",
      request_id="req-1",
      profile="analyst",
      skill="model-build",
      registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    )

  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_SkillRunDispatcher(),  # type: ignore[arg-type]
    session_id="test-skill-excluded",
    capability_execution=_capability_execution(),
    excluded_tools={"apply_patch_ops"},
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, _tool_name, _extra_blocks = _run(
    runner._execute_single_tool("tool-1", "apply_patch_ops", {"ops": []}, {"tools": []})
  )

  error = json.loads(live_entry["content"])["error"]
  assert error["code"] == "tool_excluded"
  assert "skill's declared excludes" in error["message"]
  assert error["data"] == {
    "type": "operational_failure",
    "excluding_owner": "skill_or_operation_grant",
    "profile": "analyst",
    "skill": "model-build",
    "next_call": None,
  }


def test_execute_single_tool_never_blames_the_skill_for_a_grant_omitted_tool() -> None:
  # A delegated child as sub_agent.py builds it: the run context names the
  # operation as `skill`, and `excluded_tools` already holds a local tool the
  # operation grant left out, merged with whatever the skill excludes.
  class _DelegatedChildDispatcher(_ExplodingDispatcher):
    run_context = RunContext(
      user_id="alice",
      request_id="req-1",
      run_id="skill-run-1",
      profile="analyst",
      skill="explore",
      registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store'),
    )

  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_DelegatedChildDispatcher(),  # type: ignore[arg-type]
    session_id="test-grant-omitted",
    capability_execution=_capability_execution(),
    excluded_tools={"get_quote"},
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, _tool_name, _extra_blocks = _run(
    runner._execute_single_tool("tool-1", "get_quote", {"ticker": "AAPL"}, {"tools": []})
  )

  error = json.loads(live_entry["content"])["error"]
  assert error["code"] == "tool_excluded"
  assert error["data"]["excluding_owner"] == "skill_or_operation_grant"
  assert "operation grant omits" in error["message"]
  assert "cannot say which one" in error["message"]
  assert error["data"]["next_call"] is None


def test_execute_single_tool_preserves_dispatcher_error_data_for_model_result() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_UnavailableDispatcher(),  # type: ignore[arg-type]
    session_id="test-unavailable-data",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, tool_name, extra_blocks = _run(
    runner._execute_single_tool("tool-1", "get_quote", {}, {"tools": []})
  )

  assert tool_name == "get_quote"
  assert extra_blocks == []
  error = json.loads(live_entry["content"])["error"]
  assert error["code"] == "tool_unavailable"
  assert error["data"] == {
    "type": "operational_failure",
    "deferred_tool": True,
    "required_tool_pack": "market-data",
    "required_tool_packs": ["market-data"],
    "next_tool": "load_tools",
    "suggested_call": {
      "tool": "load_tools",
      "args": {"pack": "market-data"},
    },
    "next_call": None,
  }

  complete_events = [entry.event for entry in runner._log.entries if entry.event.get("type") == "tool_call_complete"]
  assert complete_events
  assert complete_events[-1]["final_tool_result_blocks"][0]["content"] == live_entry["content"]


def test_execute_single_tool_exposes_top_level_tool_usage_hint_in_model_error_data() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_HintedErrorDispatcher(),  # type: ignore[arg-type]
    session_id="test-error-hint",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, tool_name, extra_blocks = _run(
    runner._execute_single_tool("tool-1", "get_price_target", {"ticker": "MSCI"}, {"tools": []})
  )

  assert tool_name == "get_price_target"
  assert extra_blocks == []
  error = json.loads(live_entry["content"])["error"]
  assert error["code"] == "mcp_tool_error"
  assert error["data"] == {
    "type": "bad_input",
    "tool_usage_hint": "Pass research_file_id; do not pass ticker.",
    "next_call": None,
  }

  complete_events = [entry.event for entry in runner._log.entries if entry.event.get("type") == "tool_call_complete"]
  assert complete_events
  assert complete_events[-1]["error"]["tool_usage_hint"] == "Pass research_file_id; do not pass ticker."
  assert complete_events[-1]["error"]["data"] == {"tool_usage_hint": "Pass research_file_id; do not pass ticker.", "type": "bad_input"}
  assert complete_events[-1]["final_tool_result_blocks"][0]["content"] == live_entry["content"]


def _model_error_for_refusal(refusal: dict[str, Any]) -> dict[str, Any]:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_RefusalDispatcher(refusal),  # type: ignore[arg-type]
    session_id="test-refusal-next-call",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  live_entry, _tool_name, _extra_blocks = _run(
    runner._execute_single_tool("tool-1", "run_agent", {"operation": "explore"}, {"tools": []})
  )
  assert live_entry["is_error"] is True
  return json.loads(live_entry["content"])["error"]


@pytest.mark.parametrize(
  "next_call",
  [
    {"tool_name": "run_agent", "arguments": {"operation": "explore", "research_file_id": 42}},
    None,
  ],
)
def test_execute_single_tool_carries_a_refusals_top_level_next_call_to_the_model(
  next_call: dict[str, Any] | None,
) -> None:
  error = _model_error_for_refusal({
    "code": "context_research_file_id_mismatch",
    "message": "research_file_id does not match the turn context (42)",
    "next_call": next_call,
  })

  assert error["code"] == "context_research_file_id_mismatch"
  assert error["data"] == {"next_call": next_call, "type": "operational_failure"}


def test_execute_single_tool_writes_an_explicit_null_next_call_when_the_refusal_names_none() -> None:
  error = _model_error_for_refusal({
    "code": "required_context_missing",
    "message": "operation requires prior tool results in this turn for: context_ref",
  })

  assert error == {
    "code": "required_context_missing",
    "message": "operation requires prior tool results in this turn for: context_ref",
    "data": {"next_call": None, "type": "operational_failure"},
  }



def test_repeated_excluded_tool_returns_the_same_result_and_never_forces_a_final_turn() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_ExplodingDispatcher(),  # type: ignore[arg-type]
    session_id="test-repeated-generic-excluded",
    capability_execution=_capability_execution(),
    excluded_tools={"apply_patch_ops"},
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  for tool_id in ("tool-1", "tool-2"):
    entry, _tool_name, _extra_blocks = _run(
      runner._execute_single_tool(tool_id, "apply_patch_ops", {"ops": []}, {"tools": []})
    )
    assert json.loads(entry["content"])["error"] == _profile_excluded_error("apply_patch_ops")
  # An excluded call is a tool-level error: it neither settles the turn nor
  # forces a no-tools final turn, however often the model repeats it.
  assert getattr(runner, "_stop_after_tool_results_reason", None) is None
  assert not hasattr(runner, "_final_answer_turn_tool_name")







def test_execute_single_tool_keeps_apply_proposal_exclusions_generic() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_ExplodingDispatcher(),  # type: ignore[arg-type]
    session_id="test-apply-excluded",
    capability_execution=_capability_execution(),
    excluded_tools={"apply_patch_proposal"},
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, _tool_name, _extra_blocks = _run(
    runner._execute_single_tool("tool-1", "apply_patch_proposal", {}, {"tools": []})
  )

  assert json.loads(live_entry["content"])["error"] == _profile_excluded_error(
    "apply_patch_proposal"
  )


def _aggregate_workflow_result_payload() -> dict[str, Any]:
  from agent_workflow_contracts import (
    AdmittedPlanRef,
    ContinuationState,
    DeliverySettlement,
    TerminalPhaseRevision,
    WorkflowResult,
    WorkflowView,
  )

  return WorkflowResult(
    workflow_run_id="workflow-1",
    view=WorkflowView(
      workflow_run_id="workflow-1",
      workflow_name="dynamic-workflow",
      state="terminal",
      execution_status="succeeded",
      delivery_status="not_required",
      terminal_status="succeeded",
      legal_actions=(),
      observation_seq=1,
      max_phases=2,
      admitted_plan_ref=AdmittedPlanRef(
        workflow_run_id="workflow-1",
        plan_id="plan-1",
        phase_number=1,
        revision=1,
        digest=f"sha256:{'a' * 64}",
      ),
      terminal_phase_revision=TerminalPhaseRevision(phase_number=1, revision=1),
      estimated_cost_usd=0.0,
      admitted_cost_estimate_usd=0.0,
      author_cost_usd=0.0,
    ),
    delivery=DeliverySettlement(status="not_required"),
    transcript=TranscriptHandle(kind="workflow_transcript", owner_id="workflow-1"),
    activity=ActivityHandle(kind="workflow_activity", owner_id="workflow-1"),
    continuation_state=ContinuationState(status="exhausted"),
  ).model_dump(mode="json")


class _WorkflowEvidenceDispatcher(_Dispatcher):
  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_name, tool_input, call_index
    return {
      "ok": True,
      "action": "result",
      **_aggregate_workflow_result_payload(),
      "_workflow_evidence_projection": {
        "workflow_run_id": "workflow-1",
        "evidence_tools": ["filings_search", "get_financials"],
        "observed_sources": [
          {"source_kind": "filing", "document_id": "edgar:1"},
        ],
      },
    }, None


def test_workflow_evidence_projection_does_not_leak_to_model_or_durable_event() -> None:
  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_WorkflowEvidenceDispatcher(),  # type: ignore[arg-type]
    session_id="control-run-evidence",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, tool_name, extra_blocks = _run(
    runner._execute_single_tool(
      "tool-workflow",
      "workflow_run",
      {"action": "result", "workflow_run_id": "workflow-1"},
      {"tools": []},
    )
  )

  assert tool_name == "workflow_run"
  assert extra_blocks == []
  model_payload = json.loads(live_entry["content"])
  assert "_workflow_evidence_projection" not in model_payload
  events = [entry.event for entry in runner._log.entries]
  complete = next(event for event in events if event.get("type") == "tool_call_complete")
  assert "_workflow_evidence_projection" not in complete["result"]


def test_workflow_evidence_projection_reaches_the_tool_result_hook() -> None:
  """The private key is popped before the hook runs, so it must ride the context."""

  seen: list[Any] = []

  async def _capture(ctx: Any) -> list[dict[str, Any]]:
    seen.append(ctx.child_evidence)
    return []

  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_WorkflowEvidenceDispatcher(),  # type: ignore[arg-type]
    session_id="control-run-evidence-context",
    capability_execution=_capability_execution(),
    on_tool_result=_capture,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  _run(
    runner._execute_single_tool(
      "tool-workflow",
      "workflow_run",
      {"action": "result", "workflow_run_id": "workflow-1"},
      {"tools": []},
    )
  )

  assert seen == [
    {
      "workflow_run_id": "workflow-1",
      "evidence_tools": ["filings_search", "get_financials"],
      "observed_sources": [
        {"source_kind": "filing", "document_id": "edgar:1"},
      ],
    },
  ]


def _foreground_completion_envelope(*, with_evidence: bool) -> AgentCompletionEnvelope:
  payload = _canonical_narrative_task_result().model_dump(mode="json")
  if with_evidence:
    payload["evidence"] = {
      "observed_sources": [
        {
          "kind": "observed_source",
          "source_kind": "filing",
          "document_id": "edgar:0000789019-26-000012",
          "produced_by_tool": "filings_read",
          "source_url": "https://www.sec.gov/Archives/msft-10k.htm",
        }
      ],
      "tools_used": ["filings_read"],
    }
  result = TaskResult.model_validate(payload)
  return build_agent_completion_envelope(
    result,
    policy=ordinary_parent_result_policy(result),
    terminal_narrative_reader=lambda _result: "Exact foreground terminal message",
    read_grant_factory=lambda source: ContentReadGrant(
      grant_id=f"content-read:{source.content_sha256}",
      content_id=source.content_id,
      scope="direct_parent",
      principal_id="parent-runner",
    ),
  )


def test_foreground_completion_child_evidence_is_stripped_and_routed_to_the_hook() -> None:
  envelope = _foreground_completion_envelope(with_evidence=True)
  assert envelope.child_evidence is not None

  seen: list[Any] = []

  async def _capture(ctx: Any) -> list[dict[str, Any]]:
    seen.append(ctx.child_evidence)
    return []

  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_TaskResultDispatcher(envelope),  # type: ignore[arg-type]
    session_id="test-foreground-child-evidence",
    capability_execution=_capability_execution(),
    on_tool_result=_capture,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, _tool_name, _extra_blocks = _run(
    runner._execute_single_tool(
      "tool-run-agent",
      "run_agent",
      {"operation": {"name": "explore"}, "objective": "Research"},
      {"tools": []},
    )
  )

  model_payload = json.loads(live_entry["content"])
  assert "child_evidence" not in model_payload
  events = [entry.event for entry in runner._log.entries]
  complete = next(event for event in events if event.get("type") == "tool_call_complete")
  assert "child_evidence" not in complete["result"]
  assert seen == [
    {
      "evidence_tools": ["filings_read"],
      "observed_sources": [
        {
          "kind": "observed_source",
          "source_kind": "filing",
          "document_id": "edgar:0000789019-26-000012",
          "produced_by_tool": "filings_read",
          "source_url": "https://www.sec.gov/Archives/msft-10k.htm",
          "excerpt_handle_id": None,
        }
      ],
    },
  ]


def test_foreground_completion_without_child_evidence_leaves_the_channel_empty() -> None:
  envelope = _foreground_completion_envelope(with_evidence=False)
  assert envelope.child_evidence is None

  seen: list[Any] = []

  async def _capture(ctx: Any) -> list[dict[str, Any]]:
    seen.append(ctx.child_evidence)
    return []

  runner = AgentRunner(
    event_log=EventLog(session_id="test"),
    dispatcher=_TaskResultDispatcher(envelope),  # type: ignore[arg-type]
    session_id="test-foreground-no-child-evidence",
    capability_execution=_capability_execution(),
    on_tool_result=_capture,
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )

  live_entry, _tool_name, _extra_blocks = _run(
    runner._execute_single_tool(
      "tool-run-agent",
      "run_agent",
      {"operation": {"name": "explore"}, "objective": "Research"},
      {"tools": []},
    )
  )

  assert json.loads(live_entry["content"]) == envelope.model_dump(mode="json")
  assert seen == [None]


# --- B-1 / B-2: the dispatch record and the retry loop ---------------------


class _RecordedDispatcher(_Dispatcher):
  """Return a scripted sequence of (result, error) pairs, one per attempt."""

  def __init__(self, script: list[tuple[Any, dict[str, Any] | None]]) -> None:
    self.script = list(script)
    self.calls = 0

  async def dispatch(
    self,
    tool_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_name, tool_input, call_index
    index = min(self.calls, len(self.script) - 1)
    self.calls += 1
    return self.script[index]

  @staticmethod
  def route_origin_for_tool(tool_name: str) -> str | None:
    return "mcp" if tool_name == "filings_search" else "local"


class _PreparedRecordedDispatcher(_RecordedDispatcher):
  def __init__(self, script: list[tuple[Any, dict[str, Any] | None]]) -> None:
    super().__init__(script)
    self.prepare_calls = 0
    self.prepared_call_ids: list[int] = []
    self.redacted_call_ids: list[int] = []
    self.dispatched_inputs: list[dict[str, Any]] = []

  def prepare_tool_call(
    self,
    tool_name: str,
    tool_input: dict[str, Any],
  ) -> PreparedToolCall:
    self.prepare_calls += 1
    return PreparedToolCall({**tool_input, "prepared": tool_name})

  async def prepare_tool_call_async(
    self,
    tool_name: str,
    tool_input: dict[str, Any],
  ) -> PreparedToolCall:
    return self.prepare_tool_call(tool_name, tool_input)

  def redact_prepared_tool_input(
    self,
    tool_name: str,
    prepared_call: PreparedToolCall,
  ) -> dict[str, Any]:
    self.redacted_call_ids.append(id(prepared_call))
    return {
      **prepared_call.materialize_input(),
      "credential": "<registered-redaction>",
      "nested": {"labels": ["registered"]},
    }

  async def dispatch_prepared(
    self,
    tool_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call: Any | None = None,
  ):
    _ = tool_id, tool_name, call_index, allow_uncertain_mcp_replay, on_executed_prepared_call
    self.prepared_call_ids.append(id(prepared_call))
    self.dispatched_inputs.append(prepared_call.materialize_input())
    return await super().dispatch(
      tool_id,
      tool_name,
      prepared_call.materialize_input(),
      call_index=call_index,
    )


class _RegisteredOutcomeDispatcher(_PreparedRecordedDispatcher):
  def __init__(self, script: list[tuple[Any, dict[str, Any] | None]]) -> None:
    super().__init__(script)
    self.settlement_calls: list[tuple[Any, Any, Any]] = []
    self.settlement_prepared_call_ids: list[int] = []

  def settle_tool_result(
    self,
    tool_name: str,
    dispatch_entry: Any,
    result: Any,
    error: Any,
    semantic_error: Any = None,
    *,
    prepared_call: PreparedToolCall,
  ) -> ToolResultSettlement:
    assert tool_name == "filings_search"
    assert type(prepared_call) is PreparedToolCall
    self.settlement_prepared_call_ids.append(id(prepared_call))
    self.settlement_calls.append((result, error, semantic_error))
    if isinstance(result, dict) and result.get("registered_outcome") == "retry":
      return ToolResultSettlement("error_transport")
    outcome = (
      "error_semantic"
      if isinstance(result, dict)
      and result.get("registered_outcome") == "semantic"
      else "ok"
    )
    return ToolResultSettlement(
      outcome,
      ({
        "document_id": "edgar:0000789019-26-000012",
        "source_kind": "filing",
        "source_url": "https://www.sec.gov/Archives/msft-10k.htm",
      },) if outcome == "ok" else (),
    )


class _ExecutedInputDispatcher(_RegisteredOutcomeDispatcher):
  def __init__(self) -> None:
    super().__init__([({"status": "success", "registered_outcome": "ok"}, None)])
    self.executed_call_ids: list[int] = []

  async def dispatch_prepared(
    self,
    tool_id: str,
    tool_name: str,
    prepared_call: PreparedToolCall,
    *,
    call_index: int = 0,
    allow_uncertain_mcp_replay: bool = True,
    on_executed_prepared_call=None,
  ):
    self.prepared_call_ids.append(id(prepared_call))
    executed = PreparedToolCall({
      **prepared_call.materialize_input(),
      "_session_id": "executed-session",
    })
    self.executed_call_ids.append(id(executed))
    assert on_executed_prepared_call is not None
    on_executed_prepared_call(executed)
    return await _RecordedDispatcher.dispatch(
      self,
      tool_id,
      tool_name,
      executed.materialize_input(),
      call_index=call_index,
    )


class _FailingPreparationDispatcher(_Dispatcher):
  def __init__(self) -> None:
    self.dispatch_calls = 0

  def prepare_tool_call(
    self,
    _tool_name: str,
    _tool_input: dict[str, Any],
  ) -> PreparedToolCall:
    raise RuntimeError("resolver unavailable")

  async def prepare_tool_call_async(
    self,
    tool_name: str,
    tool_input: dict[str, Any],
  ) -> PreparedToolCall:
    return self.prepare_tool_call(tool_name, tool_input)

  async def dispatch_prepared(self, *_args: Any, **_kwargs: Any):
    self.dispatch_calls += 1
    raise AssertionError("failed preparation must not dispatch")

  async def dispatch(self, *_args: Any, **_kwargs: Any):
    self.dispatch_calls += 1
    raise AssertionError("failed preparation must not dispatch")

  def redact_raw_tool_input_for_history(
    self,
    tool_name: str,
    tool_input: dict[str, Any],
  ) -> dict[str, Any]:
    _ = tool_name
    return {key: "[REDACTED]" for key in tool_input}

  @staticmethod
  def route_origin_for_tool(_tool_name: str) -> str:
    return "mcp"


class _RecordedMcpRoutes:
  @staticmethod
  def get_server_for_tool(tool_name: str) -> str | None:
    return "research-corpus-mcp" if tool_name == "filings_search" else None

  @staticmethod
  def get_provider_id_for_tool(_tool_name: str) -> None:
    return None

  @staticmethod
  def get_policy_tool_name(tool_name: str) -> str | None:
    return tool_name if tool_name == "filings_search" else None

  @staticmethod
  def get_tool_definitions() -> list[dict[str, Any]]:
    return []

  @staticmethod
  def get_tool_section_headers() -> dict[str, dict[str, str]]:
    return {}


def _dispatch_runner(dispatcher: Any, **kwargs: Any) -> AgentRunner:
  if isinstance(dispatcher, _RecordedDispatcher):
    kwargs.setdefault("mcp_client", _RecordedMcpRoutes())
  return AgentRunner(
    event_log=EventLog(session_id="dispatch"),
    dispatcher=dispatcher,  # type: ignore[arg-type]
    session_id="test-dispatch-record",
    capability_execution=_capability_execution(),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
    **kwargs,
  )


def _complete_event(runner: AgentRunner) -> dict[str, Any]:
  events = [
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_complete"
  ]
  assert events
  return events[-1]


@pytest.mark.parametrize("with_code", [False, True])
def test_pane_remediation_reaches_model_through_real_addin_dispatch(
  monkeypatch: pytest.MonkeyPatch, with_code: bool,
) -> None:
  from agent.interactive import addin_execution
  from agent.interactive.tool_dispatcher import ExcelToolDispatcher
  from excel_mcp.relay import Channel, ChannelRegistry, ChannelType

  async def scenario() -> None:
    clock = [100.0]
    monkeypatch.setattr(addin_execution, "time", SimpleNamespace(
      time=lambda: 100, monotonic=lambda: clock[0],
    ))
    message = "Excel lost focus for this workbook. Bring the workbook to the front and retry."
    pane_error: dict[str, Any] = {
      "message": message,
      "details": {"office_code": "InvalidOperation"},
    }
    if with_code:
      pane_error["code"] = "focus_lost"
    result_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    # Mirrors /api/mcp/events registration in api/main_mcp.py:438-448 paired
    # with interactive chat ToolDispatcher(session=...) in
    # api/agent/interactive/runtime_chat_builder.py:727-745.
    session = SimpleNamespace(
      session_id="pane-errors",
      user_id="alice",
      owner_user_id="alice",
      pending_tools={},
    )
    event_log = EventLog()
    execute_addin = addin_execution._make_execute_addin(
      SimpleNamespace(session=session, result_queue=result_queue, event_log=event_log),
      redact_tool_input_fn=lambda _name, value, **_kwargs: dict(value),
      get_audit_hmac_secret_fn=lambda: b"secret",
      resolve_display_fn=lambda _name, _value: None,
    )
    channels = ChannelRegistry()
    await channels.register(
      Channel(
        "excel:pane-errors",
        ChannelType.EXCEL,
        {"read_cells"},
        metadata={
          "client_id": "client-1",
          "workbook_session": "wb-1",
          "workbook": "Model.xlsx",
          "user_id": "alice",
          "model_stamp": None,
        },
      )
    )
    dispatcher = ExcelToolDispatcher(
      base=ToolDispatcher(
        capability_bind=TEST_CAPABILITY_BIND,
        mcp_client=McpClientManager(config_path=None),
        local_tool_handlers={},
        session=session,
        run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
      ),
      channel_registry=channels,
      execute_addin=execute_addin,
    )
    runner = _dispatch_runner(dispatcher)
    execution = asyncio.create_task(runner._execute_single_tool(
      "focus-call", "read_cells", {"range": "A1"}, {"tools": []},
    ))
    while not event_log.entries:
      await asyncio.sleep(0)
    assert event_log.entries[-1].event["type"] == "tool_execute_request"
    clock[0] += 0.5
    await result_queue.put({"result": None, "error": pane_error})
    live_entry, tool_name, extra_blocks = await execution
    assert tool_name == "read_cells"
    assert live_entry["is_error"] is True
    assert extra_blocks == []
    model_error = json.loads(live_entry["content"])["error"]
    assert model_error["code"] == "focus_lost"
    assert model_error["message"] == message
    assert model_error["data"]["details"] == {
      "office_code": "InvalidOperation",
      "elapsed_seconds": 0.5,
    }
    assert _complete_event(runner)["final_tool_result_blocks"][0]["content"] == live_entry["content"]
    assert pane_error["details"] == {"office_code": "InvalidOperation"}
    assert session.pending_tools == {}

  _run(scenario())


def _start_event_count(runner: AgentRunner) -> int:
  return len(
    [
      entry
      for entry in runner._log.entries
      if entry.event.get("type") == "tool_call_start"
    ]
  )


@pytest.fixture
def declared_read_effects(monkeypatch: pytest.MonkeyPatch, owner_session_host_policy):
  """Supply the live test routes and read effects used by retry scenarios."""

  from agent_gateway import tool_dispatch_declarations as declarations
  from agent_gateway.tool_dispatch_declarations import ToolDispatchSemantics
  from agent_workflow_contracts.tool_registration import (
    RegisteredToolIdentity,
    VersionedPolicyRef,
  )

  owner_session_host_policy.get_server_for_policy_tool = lambda name: (
    "fred-mcp"
    if name == "fred_search"
    else _RecordedMcpRoutes.get_server_for_tool(name)
  )
  owner_session_host_policy.get_local_tool_effect = lambda _name: None
  owner_session_host_policy.get_tool_class = lambda _server, _name: "read"
  # The registration owner declares each route's dispatch semantics.
  owner_session_host_policy.get_dispatch_semantics_overrides = lambda: {
    RegisteredToolIdentity(
      route_kind="mcp",
      logical_server_id="research-corpus-mcp",
      logical_name="filings_search",
    ): ToolDispatchSemantics(
      idempotent=True,
      outcome_policy=VersionedPolicyRef(
        kind="outcome",
        policy_id="current-declared-status-equals",
        version="v1",
        parameters={"field": "status", "values": ("success",)},
      ),
      source_identity_policy=VersionedPolicyRef(
        kind="source_identity",
        policy_id="search_hits",
        version="v1",
        parameters={"container": "hits", "default_source_kind": "filing"},
      ),
    ),
    RegisteredToolIdentity(
      route_kind="mcp",
      logical_server_id="fred-mcp",
      logical_name="fred_search",
    ): ToolDispatchSemantics(
      idempotent=True,
      outcome_policy=VersionedPolicyRef(
        kind="outcome",
        policy_id="current_generic_non_error",
        version="v1",
        parameters={},
      ),
      source_identity_policy=VersionedPolicyRef(
        kind="source_identity",
        policy_id="current_no_gateway_extraction",
        version="v1",
        parameters={},
      ),
    ),
  }

  monkeypatch.setattr(
    declarations,
    "_CACHED_DECLARATIONS",
    declarations.build_tool_dispatch_declarations(
      effect_resolver=lambda _tool_name: "read"
    ),
  )
  yield


@pytest.mark.usefixtures("declared_read_effects")
def test_dispatch_record_is_emitted_on_the_ok_exit_path() -> None:
  runner = _dispatch_runner(
    _RecordedDispatcher(
      [
        (
          {
            "status": "success",
            "hits": [
              {
                "document_id": "edgar:0000789019-26-000012",
                "ticker": "MSFT",
                "source": "filing",
                "source_url": "https://www.sec.gov/Archives/msft-10k.htm",
              }
            ],
          },
          None,
        )
      ]
    )
  )

  _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  dispatch = _complete_event(runner)["dispatch"]
  assert dispatch["outcome"] == "ok"
  assert dispatch["attempts"] == 1
  assert dispatch["route_id"] == "mcp:research-corpus-mcp/filings_search"
  assert dispatch["sources"] == [
    {
      "document_id": "edgar:0000789019-26-000012",
      "source_kind": "filing",
      "source_url": "https://www.sec.gov/Archives/msft-10k.htm",
    }
  ]


@pytest.mark.usefixtures("declared_read_effects")
def test_dispatch_record_is_emitted_on_the_semantic_error_exit_path() -> None:
  runner = _dispatch_runner(
    _RecordedDispatcher([({"status": "error", "error": {"code": "no_rows"}}, None)])
  )

  _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  event = _complete_event(runner)
  assert event["dispatch"]["outcome"] == "error_semantic"
  assert event["dispatch"]["sources"] == []
  # D-B1-4: `semantic_error` stays on the event; the outcome rides beside it.
  assert event["semantic_error"]["code"] == "tool_status_error"


def test_dispatch_record_is_emitted_on_the_exclusion_exit_path() -> None:
  runner = _dispatch_runner(_ExplodingDispatcher())
  runner._excluded_tools = {"filings_search"}

  _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  dispatch = _complete_event(runner)["dispatch"]
  assert dispatch["outcome"] == "error_semantic"
  assert dispatch["attempts"] == 1
  assert dispatch["sources"] == []


def test_dispatch_record_is_emitted_on_the_rate_limited_exit_path() -> None:
  runner = _dispatch_runner(
    _RecordedDispatcher(
      [(None, {"code": "rate_limited", "message": "Rate limit: max 5 calls per 60s"})]
    )
  )

  _run(runner._execute_single_tool("tool-1", "get_quote", {}, {"tools": []}))

  assert _complete_event(runner)["dispatch"]["outcome"] == "error_rate_limited"


def test_dispatch_record_is_emitted_on_the_transport_exit_path() -> None:
  class _Boom(_Dispatcher):
    async def dispatch(
      self,
      tool_id,
      tool_name,
      tool_input,
      *,
      call_index=0,
      allow_uncertain_mcp_replay=True,
      on_executed_prepared_call=None,
    ):
      _ = tool_id, tool_name, tool_input, call_index
      raise RuntimeError("connection reset by peer")

  runner = _dispatch_runner(_Boom())

  _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  event = _complete_event(runner)
  assert event["error"]["code"] == "internal_error"
  assert event["dispatch"]["outcome"] == "error_transport"


def test_dispatch_record_is_on_the_event_before_the_cancelled_arm_appends() -> None:
  class _Cancelling(_Dispatcher):
    async def dispatch(
      self,
      tool_id,
      tool_name,
      tool_input,
      *,
      call_index=0,
      allow_uncertain_mcp_replay=True,
      on_executed_prepared_call=None,
    ):
      _ = tool_id, tool_name, tool_input, call_index
      raise asyncio.CancelledError()

  runner = _dispatch_runner(_Cancelling())

  with pytest.raises(asyncio.CancelledError):
    _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  event = _complete_event(runner)
  assert event["dispatch"]["outcome"] == "cancelled"
  assert event["final_tool_result_blocks"]


@pytest.mark.parametrize("exact_write", [True, False])
def test_approval_park_leaves_original_call_unsettled(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  exact_write: bool,
) -> None:
  park = ApprovalPark(
    job_id="job-park",
    original_tool_call_id="call-park",
    approval_id="approval-park",
    nonce="private-park-nonce",
  )
  identity = object()
  prepared = object()
  expected_seconds = 3600.0
  timings: list[dict[str, Any]] = []
  result_hooks: list[Any] = []
  expectation_timers: list[asyncio.TimerHandle] = []
  plan_fields = {
    "change_set_id": "change-park",
    "change_hash": "a" * 64,
    "base_vector_hash": "b" * 64,
  }

  class _PlannedHandler:
    PLANNING_IDENTITY = "change_set"

    async def __call__(self, *_args: Any, **_kwargs: Any) -> Never:
      raise AssertionError("parked writes must not execute")

    async def plan_change(
      self,
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[object, object]:
      return identity, prepared

    async def execute_prepared_change(
      self,
      *_args: Any,
      **_kwargs: Any,
    ) -> Never:
      raise AssertionError("parked writes must not execute")

  class _ParkingLifecycleDispatcher(ToolDispatcher):
    async def _run_approval_lifecycle(
      self,
      **_kwargs: Any,
    ) -> dict[str, Any]:
      raise park

  class _UnclassifiedParkingDispatcher(_Dispatcher):
    async def dispatch(
      self,
      tool_id: str,
      tool_name: str,
      tool_input: dict[str, Any],
      *,
      call_index: int = 0,
      allow_uncertain_mcp_replay: bool = True,
      on_executed_prepared_call: Any | None = None,
    ) -> Never:
      raise park

  def _validate_plan(
    _source: str,
    _identity: object,
    _prepared: object,
  ) -> dict[str, Any]:
    return dict(plan_fields)

  def _review_plan(
    _source: str,
    _identity: object,
    _prepared: object,
  ) -> dict[str, Any]:
    return {"change_set_id": plan_fields["change_set_id"]}

  def _capture_timing(**kwargs: Any) -> None:
    timings.append(kwargs)

  async def _capture_result(ctx: Any) -> list[dict[str, Any]]:
    result_hooks.append(ctx)
    return []

  session = SessionStore(ttl=3600).create_session(
    api_key_hash="hash",
    user_id="alice",
    role="owner",
  )
  dispatcher: ToolDispatcher | _Dispatcher
  if exact_write:
    dispatcher = _ParkingLifecycleDispatcher(
      run_context=run_context_for_test(
        registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
      ),
      mcp_client=McpClientManager(config_path=None),
      local_tool_handlers={"planned_write": _PlannedHandler()},
      capability_bind=TEST_CAPABILITY_BIND,
      role="owner",
      needs_approval=lambda *_args: False,
      approval_route=DurableLocalApprovalRoute(
        SQLiteApprovalStore(tmp_path / "approvals.sqlite3"),
        SingleUserApprovalPolicy(),
        session,
      ),
      local_tool_class_resolver=lambda _name: "state_write",
      local_catalog_action_resolver=lambda _name: None,
      plan_validator=_validate_plan,
      plan_review_renderer=_review_plan,
    )
  else:
    dispatcher = _UnclassifiedParkingDispatcher()
  session_log = AgentSessionLog(path=tmp_path / "sessions" / "park.jsonl")
  runner = _dispatch_runner(
    dispatcher,
    agent_session_log=session_log,
    on_tool_timing=_capture_timing,
    on_tool_result=_capture_result,
    tool_call_timeout=expected_seconds,
  )
  runner._runner_id = "writer-park"
  original_call = {
    "type": "tool_use",
    "id": park.original_tool_call_id,
    "name": "planned_write",
    "input": {"value": "unresolved original write"},
  }

  async def _scenario() -> None:
    original_entry = await session_log.append({
      "type": "assistant_message",
      "content_blocks": [original_call],
      "runner_id": runner._runner_id,
      "role": "writer",
    })
    runner._last_assistant_message_seq = original_entry.seq
    loop = asyncio.get_running_loop()
    call_later = loop.call_later

    def _record_timer(
      delay: float,
      callback: Any,
      *args: Any,
      **kwargs: Any,
    ) -> asyncio.TimerHandle:
      timer = call_later(delay, callback, *args, **kwargs)
      if delay == expected_seconds:
        expectation_timers.append(timer)
      return timer

    monkeypatch.setattr(loop, "call_later", _record_timer)
    with pytest.raises(ApprovalPark) as caught:
      await runner._execute_single_tool(
        park.original_tool_call_id,
        "planned_write",
        original_call["input"],
        {"tools": []},
      )

    assert caught.value is park
    assert len(expectation_timers) == (0 if exact_write else 1)
    assert all(timer.cancelled() for timer in expectation_timers)
    assert timings == []
    assert result_hooks == []
    durable, _ = await session_log.query(order="asc")
    for events in (
      [entry.event for entry in runner._log.entries],
      [entry.event for entry in durable],
    ):
      call_events = [
        event
        for event in events
        if event.get("tool_call_id") == park.original_tool_call_id
      ]
      assert [event["type"] for event in call_events] == ["tool_call_start"]
      assert call_events[0]["parent_assistant_message_seq"] == original_entry.seq
      assert all("dispatch" not in event for event in call_events)
      assert park.nonce not in json.dumps(events)

    # The run's terminal closure commits the park; replay then reads the
    # still-unsettled call as awaiting the user's approval, never as failed.
    await session_log.append({
      "type": "stream_complete",
      "terminal_disposition": "awaiting_approval",
      "job_id": park.job_id,
      "approval_id": park.approval_id,
      "original_tool_call_id": park.original_tool_call_id,
      "runner_id": runner._runner_id,
    })
    replay = await SessionContextBuilder(agent_session_log=session_log).build()
    blocks = [
      block
      for message in replay
      if isinstance(message.get("content"), list)
      for block in message["content"]
    ]
    assert [block for block in blocks if block.get("type") == "tool_use"] == [
      original_call
    ]
    parked_results = [
      block
      for block in blocks
      if block.get("type") == "tool_result"
      and block.get("tool_use_id") == park.original_tool_call_id
    ]
    assert len(parked_results) == 1 and not parked_results[0].get("is_error")
    assert json.loads(parked_results[0]["content"]) == {
      "status": "awaiting_approval",
      "approval_id": park.approval_id,
    }

  _run(_scenario())


def test_transient_read_failure_is_retried_and_settles_ok(
  declared_read_effects: None,
) -> None:
  dispatcher = _RecordedDispatcher(
    [
      (None, {"code": "internal_error", "message": "connection reset"}),
      ({"status": "success", "hits": []}, None),
    ]
  )
  runner = _dispatch_runner(dispatcher)

  _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  event = _complete_event(runner)
  assert dispatcher.calls == 2
  assert event["dispatch"]["outcome"] == "ok"
  assert event["dispatch"]["attempts"] == 2
  assert "retries_exhausted" not in event["dispatch"]
  # No re-emitted tool_call_start: `attempts` carries the multiplicity.
  assert _start_event_count(runner) == 1


def test_prepared_call_executes_once_and_is_reused_across_retry(
  declared_read_effects: None,
) -> None:
  contexts: list[Any] = []

  async def _capture(ctx: Any) -> list[dict[str, Any]]:
    contexts.append(ctx)
    assert ctx.redacted_tool_input is not None
    ctx.redacted_tool_input["nested"]["labels"].append("hook-mutation")
    return []

  dispatcher = _PreparedRecordedDispatcher([
    (None, {"code": "internal_error", "message": "connection reset"}),
    ({"status": "success", "hits": []}, None),
  ])
  runner = _dispatch_runner(dispatcher, on_tool_result=_capture)

  _run(runner._execute_single_tool(
    "tool-1",
    "filings_search",
    {"ticker": "MSFT"},
    {"tools": []},
  ))

  assert dispatcher.prepare_calls == 1
  assert dispatcher.redacted_call_ids == [dispatcher.prepared_call_ids[0]]
  assert len(set(dispatcher.prepared_call_ids)) == 1
  assert dispatcher.dispatched_inputs == [
    {"prepared": "filings_search", "ticker": "MSFT"},
    {"prepared": "filings_search", "ticker": "MSFT"},
  ]
  start = next(
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_start"
  )
  assert start["tool_input"] == {
    "prepared": "filings_search",
    "ticker": "MSFT",
    "credential": "<registered-redaction>",
    "nested": {"labels": ["registered"]},
  }
  assert contexts[0].redacted_tool_input["nested"]["labels"] == [
    "registered",
    "hook-mutation",
  ]


def test_registered_outcome_policy_owns_retry_and_final_record(
  declared_read_effects: None,
) -> None:
  source = {
    "document_id": "edgar:0000789019-26-000012",
    "ticker": "MSFT",
    "source": "filing",
    "source_url": "https://www.sec.gov/Archives/msft-10k.htm",
  }
  dispatcher = _RegisteredOutcomeDispatcher([
    ({"status": "success", "registered_outcome": "retry"}, None),
    ({
      "status": "success",
      "registered_outcome": "ok",
      "hits": [source],
    }, None),
  ])
  runner = _dispatch_runner(dispatcher)

  result_entry, _tool_name, _extra = _run(runner._execute_single_tool(
    "tool-1",
    "filings_search",
    {},
    {"tools": []},
  ))

  event = _complete_event(runner)
  assert dispatcher.calls == 2
  assert event["dispatch"]["outcome"] == "ok"
  assert event["dispatch"]["attempts"] == 2
  assert event["dispatch"]["sources"] == [{
    "document_id": source["document_id"],
    "source_kind": "filing",
    "source_url": source["source_url"],
  }]
  assert event["is_error"] is False
  assert "is_error" not in result_entry
  assert len(dispatcher.settlement_calls) == 2
  assert len(set(dispatcher.settlement_prepared_call_ids)) == 1
  assert dispatcher.settlement_prepared_call_ids == dispatcher.prepared_call_ids


def test_registered_settlement_uses_the_exact_executed_call() -> None:
  dispatcher = _ExecutedInputDispatcher()
  runner = _dispatch_runner(dispatcher)

  _run(runner._execute_single_tool(
    "tool-1",
    "filings_search",
    {"ticker": "MSFT"},
    {"tools": []},
  ))

  assert dispatcher.settlement_prepared_call_ids == dispatcher.executed_call_ids
  assert dispatcher.settlement_prepared_call_ids != dispatcher.prepared_call_ids


def test_registered_semantic_outcome_keeps_existing_sources_empty() -> None:
  dispatcher = _RegisteredOutcomeDispatcher([({
    "status": "success",
    "registered_outcome": "semantic",
    "hits": [{
      "document_id": "edgar:0000789019-26-000012",
      "source": "filing",
      "source_url": "https://www.sec.gov/Archives/msft-10k.htm",
    }],
  }, None)])
  runner = _dispatch_runner(dispatcher)

  result_entry, _tool_name, _extra = _run(runner._execute_single_tool(
    "tool-1",
    "filings_search",
    {},
    {"tools": []},
  ))

  event = _complete_event(runner)
  dispatch = event["dispatch"]
  assert dispatch["outcome"] == "error_semantic"
  assert dispatch["sources"] == []
  assert event["is_error"] is True
  assert result_entry["is_error"] is True
  assert len(dispatcher.settlement_calls) == 1


def test_preparation_failure_returns_typed_error_without_dispatch() -> None:
  dispatcher = _FailingPreparationDispatcher()
  contexts: list[Any] = []

  async def _capture(ctx: Any) -> list[dict[str, Any]]:
    contexts.append(ctx)
    return []

  runner = _dispatch_runner(dispatcher, on_tool_result=_capture)

  result_entry, _tool_name, _extra = _run(runner._execute_single_tool(
    "tool-1",
    "filings_search",
    {"secret": "must-not-cross-preparation"},
    {"tools": []},
  ))

  assert dispatcher.dispatch_calls == 0
  assert json.loads(result_entry["content"])["error"]["code"] == (
    "tool_input_preparation_failed"
  )
  assert _complete_event(runner)["error"]["code"] == (
    "tool_input_preparation_failed"
  )
  start_events = [
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_start"
  ]
  assert len(start_events) == 1
  assert start_events[0]["tool_input"] == {"secret": "[REDACTED]"}
  assert contexts[0].redacted_tool_input is None
  assert contexts[0].tool_input == {}


class _RejectingCodeExecuteDispatcher(_FailingPreparationDispatcher):
  def prepare_tool_call(
    self,
    _tool_name: str,
    _tool_input: dict[str, Any],
  ) -> PreparedToolCall:
    raise ToolInputPreparationError({
      "code": "invalid_input",
      "message": "code is required",
    })

  @staticmethod
  def route_origin_for_tool(_tool_name: str) -> str:
    return "local"


_NVDA_8485_JOURNAL = (
  _login_home()
  / ".local/state/hank/evidence/isolated-gateways"
  / "20261024T111109Z-p8485-ai79db99836665/state/logs/chat"
  / "sess_0fe7f8faf35648baaade82d44984381e.jsonl"
)


def test_preparation_rejected_code_execute_emits_tool_call_start_and_grades_hand_bridged_pass() -> None:
  if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
  from scripts.model_build_journey_measure import hand_bridge_section, measure_journal

  call_id = "call_kszj1nr4"
  runner = _dispatch_runner(_RejectingCodeExecuteDispatcher())

  _run(runner._execute_single_tool(call_id, "code_execute", {}, {"tools": []}))

  events = [entry.event for entry in runner._log.entries]
  assert [event["type"] for event in events] == ["tool_call_start", "tool_call_complete"]
  start, complete = events
  assert start["tool_call_id"] == call_id
  assert start["tool_name"] == "code_execute"
  assert start["tool_input"] == {}
  assert complete["error"] == {"code": "invalid_input", "message": "code is required", "data": {"type": "bad_input"}}
  assert complete["is_error"] is True

  chat_request = {"type": "chat_request"}
  stream_complete = {"type": "stream_complete"}

  def grade(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return hand_bridge_section(rows, measure_journal(rows), [])

  orphan_rows = [chat_request, complete, stream_complete]
  before = grade(orphan_rows)
  assert before["status"] == "unknown"
  assert before["detail"]["missing_arguments"] == [call_id]

  after = grade([chat_request, *events, stream_complete])
  assert after["status"] == "pass"
  assert after["detail"]["missing_arguments"] == []

  if not _NVDA_8485_JOURNAL.is_file():
    return
  rows = [
    json.loads(line)
    for line in _NVDA_8485_JOURNAL.read_text(encoding="utf-8").splitlines()
    if line.strip()
  ]
  raw = grade(rows)
  assert raw["status"] == "unknown"
  assert raw["detail"]["missing_arguments"] == [call_id]
  complete_index = next(
    index
    for index, row in enumerate(rows)
    if row.get("type") == "tool_call_complete" and row.get("tool_call_id") == call_id
  )
  rows.insert(complete_index, start)
  fixed = grade(rows)
  assert fixed["status"] == "pass"
  assert fixed["detail"]["missing_arguments"] == []
  assert fixed["detail"]["calls_examined"] == 482


def test_exhausted_retries_emit_retries_exhausted(
  monkeypatch: pytest.MonkeyPatch,
  declared_read_effects: None,
) -> None:
  monkeypatch.setattr(runner_tool_execution, "retry_backoff_seconds", lambda _attempt: 0.0)
  dispatcher = _RecordedDispatcher(
    [(None, {"code": "rate_limited", "message": "HTTP 429 Too Many Requests"})]
  )
  runner = _dispatch_runner(dispatcher)

  _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  event = _complete_event(runner)
  assert dispatcher.calls > 1
  assert event["dispatch"]["outcome"] == "error_rate_limited"
  assert event["dispatch"]["attempts"] == dispatcher.calls
  assert event["dispatch"]["retries_exhausted"] is True
  assert _start_event_count(runner) == 1


@pytest.mark.usefixtures("declared_read_effects")
@pytest.mark.parametrize(
  ("failures", "expected_outcome"),
  [
    (1, "ok"),
    (1000, "error_transport"),
  ],
)
def test_fred_runner_owns_every_physical_attempt_with_real_dispatcher_manager(
  monkeypatch: pytest.MonkeyPatch,
  failures: int,
  expected_outcome: str,
) -> None:
  manager = McpClientManager(config_path=None)
  definition = {
    "name": "fred_search",
    "description": "Search FRED.",
    "input_schema": {"type": "object"},
  }
  manager._servers = {
    "fred-mcp": _ServerState(
      name="fred-mcp",
      session=_UnusedMcpSession(),
      exit_contexts=[object()],
      tool_definitions=[definition],
      tool_names={"fred_search"},
      config={"type": "stdio", "command": "fred-mcp"},
    ),
  }
  manager._tool_to_server = {"fred_search": "fred-mcp"}
  manager._mcp_tool_names = {"fred_search"}
  manager._tool_definitions = [definition]
  physical_sends = 0

  async def invoke_once(**_kwargs):
    nonlocal physical_sends
    physical_sends += 1
    if physical_sends <= failures:
      raise EOFError("connection closed")
    return CallToolResult(
      is_error=False,
      structured_content={"status": "success", "seriess": []},
      content=[],
    )

  monkeypatch.setattr(manager, "_call_tool_once", invoke_once)
  monkeypatch.setattr(
    manager,
    "_reconnect_stdio_server_for_future",
    lambda **_kwargs: asyncio.sleep(0, result=True),
  )
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=manager,
    local_tool_handlers={},
    role="owner",
    get_tool_definitions=lambda: [definition],
    allowed_mcp_tools_by_server={"fred-mcp": {"fred_search"}},
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )
  runner = _dispatch_runner(dispatcher, mcp_client=manager)
  monkeypatch.setattr(runner_tool_execution, "retry_backoff_seconds", lambda _attempt: 0.0)

  _run(runner._execute_single_tool(
    "fred-call",
    "fred_search",
    {"query": "inflation"},
    {"tools": [], "_request_advertised_tool_names": frozenset({"fred_search"})},
  ))

  event = _complete_event(runner)
  assert physical_sends > 1
  assert event["dispatch"]["attempts"] == physical_sends
  assert event["dispatch"]["outcome"] == expected_outcome
  assert event["dispatch"]["route_id"] == "mcp:fred-mcp/fred_search"


def test_semantic_failures_are_never_retried(declared_read_effects: None) -> None:
  dispatcher = _RecordedDispatcher(
    [({"status": "error", "error": {"code": "no_rows"}}, None)]
  )
  runner = _dispatch_runner(dispatcher)

  _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  assert dispatcher.calls == 1
  assert _complete_event(runner)["dispatch"]["attempts"] == 1


def test_undeclared_tools_are_never_retried(declared_read_effects: None) -> None:
  dispatcher = _RecordedDispatcher(
    [(None, {"code": "internal_error", "message": "connection reset"})]
  )
  runner = _dispatch_runner(dispatcher)

  _run(runner._execute_single_tool("tool-1", "memory_write", {}, {"tools": []}))

  assert dispatcher.calls == 1
  assert _complete_event(runner)["dispatch"]["attempts"] == 1


def test_a_set_abort_event_stops_retrying_between_attempts(
  declared_read_effects: None,
) -> None:
  dispatcher = _RecordedDispatcher(
    [(None, {"code": "internal_error", "message": "connection reset"})]
  )
  runner = _dispatch_runner(dispatcher)
  abort = asyncio.Event()
  abort.set()
  runner._tool_abort_event = abort

  _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))

  assert dispatcher.calls == 1
  assert _complete_event(runner)["dispatch"]["attempts"] == 1


@pytest.mark.parametrize(
  ("decider_role", "expected_irreversible"),
  [
    ("owner", True),
    (" OWNER ", True),
    ("invite", False),
    ("INVITE", False),
    (None, False),
    ("", False),
    ("   ", False),
    ("admin", False),
  ],
)
def test_single_user_approval_policy_role_authorized_for_class_enforces_money_boundary(
  decider_role: str | None,
  expected_irreversible: bool,
) -> None:
  policy = SingleUserApprovalPolicy()
  assert (
    policy.role_authorized_for_class(
      decider_role=decider_role,
      tool_class="irreversible",
    )
    is expected_irreversible
  )
  for non_money_class in (
    "read",
    "pure_transform",
    "artifact_write",
    "state_write",
    "external_write",
    "portfolio_config",
  ):
    assert (
      policy.role_authorized_for_class(
        decider_role=decider_role,
        tool_class=non_money_class,
      )
      is True
    )


@pytest.mark.parametrize("owner", [
  {"type": "integrity_refusal", "next_call": ["a"]},
  {"data": {"type": "integrity_refusal", "next_call": ["a"]}},
])
def test_model_error_data_preserves_owner_type_and_repair(owner):
  original = json.loads(json.dumps(owner))
  data = runner_tool_execution._model_error_data({
    "code": "mcp_tool_error", "message": "x", **owner,
  })
  assert data == {"type": "integrity_refusal", "next_call": ["a"]}
  assert owner == original


@pytest.mark.parametrize("failure, expected", [
  ({"code": "mcp_tool_error", "message": "1 validation error"}, "bad_input"),
  ({"code": "transport_error"}, "upstream_failure"),
  ({"code": "rate_limited"}, "upstream_failure"),
  ({"code": "tool_timeout"}, "timeout"),
  ({"code": "cancelled"}, "interrupted"),
  ({"code": "portfolio_not_found"}, "integrity_refusal"),
  ({"code": "role_policy_denied"}, "not_permitted"),
  ({"code": "needs_decision"}, "needs_decision"),
  ({"code": "other"}, "operational_failure"),
  ({"code": "invalid_input", "type": "upstream_failure"}, "upstream_failure"),
])
def test_dispatcher_model_error_family(failure, expected):
  error = _model_error_for_refusal({"message": "failed", **failure})
  assert error["data"]["type"] == expected
  assert error["data"]["next_call"] is None


@pytest.mark.parametrize("location", ["nested", "nested_data", "top", "top_data"])
@pytest.mark.parametrize("next_call", [["hank", "tool", "list_portfolios"], None])
def test_semantic_model_error_preserves_owner_fields(location, next_call):
  owner = {"type": "integrity_refusal", "next_call": next_call}
  payload: dict[str, Any] = {"status": "error", "error": {"message": "Portfolio not found", "code": "invalid_input"}}
  if location == "nested":
    payload["error"].update(owner)
  elif location == "nested_data":
    payload["error"]["data"] = owner
  elif location == "top":
    payload.update(owner)
  else:
    payload["data"] = owner
  runner = _dispatch_runner(_RecordedDispatcher([(payload, None)]))
  entry, _, _ = _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))
  assert entry["is_error"] is True
  visible = json.loads(entry["content"])
  assert visible["status"] == "error"
  assert visible["error"]["type"] == "integrity_refusal"
  assert visible["error"]["next_call"] == next_call
  assert payload["error"]["code"] == "invalid_input"


@pytest.mark.parametrize("owner_type", ["INVALID_JUDGMENT", "UPSTREAM_FAILURE", "SAFETY_MODE_BLOCK"])
def test_semantic_model_error_keeps_an_owner_type_outside_the_vocabulary(owner_type):
  # An FMS door's envelope (`api/fms/core/errors.py`): callers branch on
  # `error.type`, so the model reads the owner's word, not a classified family.
  payload = {"status": "error", "error": {
    "type": owner_type, "message": "refused", "recoverable": True, "data": {"reason": "x"},
  }}
  runner = _dispatch_runner(_RecordedDispatcher([(payload, None)]))
  entry, _, _ = _run(runner._execute_single_tool("tool-1", "fms_persist", {}, {"tools": []}))
  assert entry["is_error"] is True
  assert json.loads(entry["content"])["error"]["type"] == owner_type


def test_error_type_handles_domain_data_type_empty_types_and_padding_cleanly():
  # (1) Domain `data.type: "equity"` never masks a not-found error on either path.
  risk_not_found = {"status": "error", "error": {"code": "not_found", "message": "missing", "data": {"type": "equity"}}}
  outcome = _run(_dispatch_runner(_RecordedDispatcher([(risk_not_found, None)])).execute_tool_call("t-1", "lookup", {}))
  assert outcome.error_type == "integrity_refusal"
  assert json.loads(outcome.result_entry["content"])["error"]["type"] == "integrity_refusal"
  data = runner_tool_execution._model_error_data({"code": "not_found", "data": {"type": "equity"}})
  assert data is not None and data["type"] == "integrity_refusal"

  # (3) Empty / whitespace / non-string `type` fails closed on both status-error and dispatcher-error paths.
  for bad in ("", "  ", 7, None):
    bad_data = runner_tool_execution._model_error_data({"code": "invalid_period", "type": bad})
    assert bad_data is not None and bad_data["type"] == "operational_failure"
  empty_status = {"status": "error", "error": {"type": "", "code": "invalid_period", "message": "bad period"}}
  outcome_empty = _run(_dispatch_runner(_RecordedDispatcher([(empty_status, None)])).execute_tool_call("t-2", "lookup", {}))
  assert outcome_empty.error_type == "operational_failure"
  assert json.loads(outcome_empty.result_entry["content"])["error"]["type"] == "operational_failure"

  # (6) Padded vocabulary word trims cleanly on both surfaces.
  padded = {"status": "error", "error": {"type": " bad_input ", "message": "bad"}}
  outcome_padded = _run(_dispatch_runner(_RecordedDispatcher([(padded, None)])).execute_tool_call("t-3", "lookup", {}))
  assert outcome_padded.error_type == "bad_input"
  assert json.loads(outcome_padded.result_entry["content"])["error"]["type"] == "bad_input"

def test_semantic_model_error_carries_the_fms_refusals_next_call_not_a_null():
  # Risk's research adapter returns an FMS refusal as `error: <string>` beside
  # `fms_error.data`, where the repair call lives. The model reads `next_call` on
  # the error; it must be that call, not the null written for "no repair named".
  next_call = {"tool_name": "filings_read", "arguments": {"document_id": "edgar:1", "char_start": 0, "char_end": 20000}}
  fms_data = {"reason": "unverified_citation", "got": [{"alias": "src_1"}], "next_call": next_call}
  payload = {
    "status": "error",
    "error": "fms_invalid_judgment",
    "validation_error": True,
    "fms_error": {"type": "INVALID_JUDGMENT", "message": "unverified_citation", "data": fms_data},
  }
  runner = _dispatch_runner(_RecordedDispatcher([(payload, None)]))
  entry, _, _ = _run(runner._execute_single_tool("tool-1", "preview_patch_ops", {}, {"tools": []}))
  assert entry["is_error"] is True
  visible = json.loads(entry["content"])
  assert visible["next_call"] == next_call
  assert visible["fms_error"]["data"]["reason"] == "unverified_citation"


def test_semantic_model_error_without_owner_repair_has_explicit_null():
  runner = _dispatch_runner(_RecordedDispatcher([
    ({"status": "error", "error": {"code": "no_rows", "message": "No rows"}}, None),
  ]))
  entry, _, _ = _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))
  error = json.loads(entry["content"])["error"]
  assert error["type"] == "operational_failure"
  assert error["next_call"] is None


@pytest.mark.parametrize("in_data", [False, True])
@pytest.mark.parametrize("next_call", [["a"], None])
def test_dispatcher_model_error_preserves_owner_type_and_next_call(in_data, next_call):
  owner = {"type": "integrity_refusal", "next_call": next_call}
  failure: dict[str, Any] = {"code": "invalid_input", "message": "Owner refusal"}
  failure.update({"data": owner} if in_data else owner)
  error = _model_error_for_refusal(failure)
  assert error["data"]["type"] == "integrity_refusal"
  assert error["data"]["next_call"] == next_call


def test_execute_tool_call_returns_canonical_success_and_dispatch_metadata(monkeypatch: Any) -> None:
  payload = {"status": "success", "rows": [{"ticker": "MSFT"}]}
  runner = _dispatch_runner(_RecordedDispatcher([(payload, None)]))
  extra_blocks = [{"type": "text", "text": "Tool follow-up"}]

  async def on_result(context: Any) -> list[dict[str, Any]]:
    assert context.result == payload
    assert context.error is None
    return extra_blocks

  monkeypatch.setattr(runner, "_call_on_tool_result", on_result)
  outcome = _run(runner.execute_tool_call("public-success", "filings_search", {}))

  assert isinstance(outcome, runner_tool_execution.ToolCallOutcome)
  assert outcome.tool_call_id == "public-success"
  assert outcome.tool_name == "filings_search"
  assert outcome.server == "research-corpus-mcp"
  assert outcome.result == payload
  assert outcome.error is None
  assert outcome.semantic_error is None
  assert outcome.error_type is None
  assert outcome.outcome == "ok"
  assert outcome.dispatch_record is not None
  assert outcome.dispatch_record == _complete_event(runner)["dispatch"]
  assert outcome.dispatch_record["outcome"] == "ok"
  assert outcome.result_entry["tool_use_id"] == "public-success"
  assert json.loads(outcome.result_entry["content"]) == payload
  assert outcome.extra_blocks == extra_blocks
  assert outcome.load_servers == ()
  assert outcome.load_local_tools == ()


def test_execute_tool_call_returns_enriched_owner_error() -> None:
  failure = {
    "code": "invalid_input",
    "message": "Owner refusal",
    "type": "integrity_refusal",
    "next_call": ["hank", "tool", "list_portfolios"],
  }
  runner = _runner(_RefusalDispatcher(failure))

  outcome = _run(runner.execute_tool_call("public-owner-error", "lookup", {}))

  assert outcome.result is None
  assert outcome.error == {
    **failure,
    "data": {
      "type": "integrity_refusal",
      "next_call": ["hank", "tool", "list_portfolios"],
    },
  }
  assert "data" not in failure
  assert outcome.semantic_error is None
  assert outcome.error_type == "integrity_refusal"
  assert outcome.dispatch_record is not None
  assert outcome.outcome == outcome.dispatch_record["outcome"]
  assert outcome.outcome != "ok"
  assert outcome.server is None
  assert outcome.result_entry["is_error"] is True
  visible = json.loads(outcome.result_entry["content"])
  assert outcome.error is not None
  assert visible["error"]["data"] == outcome.error["data"]
  assert outcome.extra_blocks == []


def test_execute_tool_call_returns_semantic_error_without_replacing_canonical_result() -> None:
  payload = {"status": "error", "error": {"code": "no_rows", "message": "No rows"}}
  runner = _dispatch_runner(_RecordedDispatcher([(payload, None)]))

  outcome = _run(runner.execute_tool_call("public-semantic-error", "filings_search", {}))

  assert outcome.result == payload
  assert outcome.error is None
  assert outcome.semantic_error is not None
  assert outcome.semantic_error == _complete_event(runner)["semantic_error"]
  assert outcome.semantic_error["code"] == "tool_status_error"
  assert outcome.error_type == "operational_failure"
  assert outcome.outcome == "error_semantic"
  assert outcome.dispatch_record is not None
  assert outcome.dispatch_record["outcome"] == "error_semantic"
  assert outcome.result_entry["is_error"] is True
  visible = json.loads(outcome.result_entry["content"])
  assert visible["error"]["type"] == "operational_failure"
  assert visible["error"]["next_call"] is None
  assert "type" not in outcome.result["error"]


@pytest.mark.parametrize("chat_wrapper", [False, True])
def test_execute_tool_call_projects_private_controls_and_preserves_chat_mutation(
  monkeypatch: Any,
  chat_wrapper: bool,
) -> None:
  payload = {
    "status": "success",
    "_load_servers": ["research-corpus-mcp"],
    "_load_local_tools": ["lookup"],
  }
  runner = _runner(_RecordedDispatcher([(payload, None)]))
  base_kwargs: dict[str, Any] = {"tools": []}
  mutated_kwargs: list[dict[str, Any]] = []

  def refresh(kwargs: dict[str, Any], servers: list[str]) -> None:
    assert servers == ["research-corpus-mcp"]
    kwargs["servers"] = servers
    mutated_kwargs.append(kwargs)

  def rebuild(kwargs: dict[str, Any]) -> None:
    kwargs["tools"] = [{"name": "lookup"}]
    mutated_kwargs.append(kwargs)

  monkeypatch.setattr(runner, "_refresh_tools", refresh)
  monkeypatch.setattr(runner, "_rebuild_filtered_tool_definitions", rebuild)
  monkeypatch.setattr(runner, "_newly_exposed_tool_names", lambda kwargs, before: ["lookup"])

  if chat_wrapper:
    entry, name, blocks = _run(
      runner._execute_single_tool("controls", "lookup", {}, base_kwargs)
    )
    assert name == "lookup"
    assert blocks == []
    assert all(kwargs is base_kwargs for kwargs in mutated_kwargs)
    assert base_kwargs == {
      "tools": [{"name": "lookup"}],
      "servers": ["research-corpus-mcp"],
    }
  else:
    outcome = _run(runner.execute_tool_call("controls", "lookup", {}))
    entry = outcome.result_entry
    assert outcome.result == {"status": "success"}
    assert outcome.load_servers == ("research-corpus-mcp",)
    assert outcome.load_local_tools == ("lookup",)
    assert outcome.error_type is None
    assert base_kwargs == {"tools": []}
  assert len(mutated_kwargs) == 2
  assert json.loads(entry["content"]) == {"status": "success"}
  assert entry["exposed_tools"] == ["lookup"]
  assert _complete_event(runner)["result"] == {"status": "success"}


def test_execute_tool_call_forwards_explicit_advertised_tool_names() -> None:
  advertised = frozenset({"lookup", "file_read"})

  class AdvertisedDispatcher(_Dispatcher):
    async def dispatch(
      self,
      tool_id: str,
      tool_name: str,
      tool_input: dict[str, Any],
      *,
      advertised_tool_names: Any = None,
      call_index: int = 0,
      allow_uncertain_mcp_replay: bool = True,
      on_executed_prepared_call: Any | None = None,
    ):
      return await super().dispatch(
        tool_id, tool_name, tool_input,
        call_index=call_index,
        allow_uncertain_mcp_replay=allow_uncertain_mcp_replay,
        on_executed_prepared_call=on_executed_prepared_call,
      )

    async def dispatch_prepared(
      self,
      tool_id: str,
      tool_name: str,
      prepared_call: PreparedToolCall,
      *,
      advertised_tool_names: Any = None,
      **kwargs: Any,
    ):
      assert advertised_tool_names is advertised
      assert kwargs["call_index"] == 7
      return await super().dispatch_prepared(tool_id, tool_name, prepared_call, **kwargs)

  runner = _runner(AdvertisedDispatcher())
  outcome = _run(runner.execute_tool_call(
    "advertised", "lookup", {}, call_index=7, advertised_tool_names=advertised,
  ))
  assert outcome.outcome == "ok"


def test_execute_single_tool_is_public_outcome_tuple_projection(monkeypatch: Any) -> None:
  runner = _runner()
  entry = {"type": "tool_result", "tool_use_id": "wrapper", "content": "{}"}
  blocks = [{"type": "text", "text": "follow-up"}]
  advertised = frozenset({"lookup"})
  base_kwargs = {"tools": [], "_request_advertised_tool_names": advertised}
  calls: list[tuple[Any, ...]] = []

  async def execute(tool_id: str, tool_name: str, tool_input: Any, **kwargs: Any) -> Any:
    calls.append((tool_id, tool_name, tool_input, kwargs))
    return runner_tool_execution.ToolCallOutcome(
      tool_call_id=tool_id,
      tool_name=tool_name,
      server=None,
      result={},
      error=None,
      semantic_error=None,
      error_type=None,
      outcome="ok",
      dispatch_record=None,
      result_entry=entry,
      extra_blocks=blocks,
    )

  monkeypatch.setattr(runner, "execute_tool_call", execute)
  result = _run(runner._execute_single_tool(
    "wrapper", "lookup", {"query": "x"}, base_kwargs, call_index=4,
  ))
  assert result == (entry, "lookup", blocks)
  assert result[0] is entry
  assert result[2] is blocks
  assert calls == [("wrapper", "lookup", {"query": "x"}, {
    "call_index": 4,
    "approved_call": None,
    "advertised_tool_names": advertised,
    "_base_kwargs": base_kwargs,
  })]


def test_delayed_cancel_during_on_disconnect_before_tool_start_emits_no_start_and_dispatches_nothing(
  monkeypatch: Any,
) -> None:
  dispatcher = _RecordedDispatcher([({"ok": True}, None)])
  runner = _dispatch_runner(dispatcher)
  force_close_gate = asyncio.Event()
  disconnect_tasks: list[asyncio.Task[None]] = []

  async def slow_force_close(timeout: float = 2.0) -> None:
    _ = timeout
    await force_close_gate.wait()

  orig_prepare = dispatcher.prepare_tool_call_async

  async def prepare_with_in_flight_disconnect(
    tool_name: str,
    tool_input: dict[str, Any],
  ) -> PreparedToolCall:
    prepared = await orig_prepare(tool_name, tool_input)
    # Model server_chat_helpers.py:1771-1773: POST /chat/cancel starts
    # runner.on_disconnect() (which sets _disconnected and awaits force_close)
    # before runner_task.cancel() is delivered.
    disconnect_tasks.append(asyncio.create_task(runner.on_disconnect()))
    await asyncio.sleep(0)
    return prepared

  monkeypatch.setattr(runner, "force_close", slow_force_close)
  monkeypatch.setattr(dispatcher, "prepare_tool_call_async", prepare_with_in_flight_disconnect)

  async def scenario() -> None:
    assert runner._disconnected is False
    assert runner._tool_abort_event.is_set() is False
    try:
      with pytest.raises(asyncio.CancelledError):
        await runner._execute_single_tool("tool-stop-1", "filings_search", {}, {"tools": []})
    finally:
      force_close_gate.set()
      if disconnect_tasks:
        await asyncio.gather(*disconnect_tasks, return_exceptions=True)

  _run(scenario())
  assert dispatcher.calls == 0
  assert not [
    entry for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_start"
  ]


def test_delayed_cancel_during_tool_start_append_refuses_dispatch_with_typed_cancelled_outcome(
  monkeypatch: Any,
) -> None:
  dispatcher = _RecordedDispatcher([({"ok": True}, None)])
  runner = _dispatch_runner(dispatcher)
  force_close_gate = asyncio.Event()
  disconnect_tasks: list[asyncio.Task[None]] = []

  async def slow_force_close(timeout: float = 2.0) -> None:
    _ = timeout
    await force_close_gate.wait()

  orig_append_durable = runner._append_durable_event

  async def append_durable_with_in_flight_disconnect(event: dict[str, Any]) -> Any:
    entry = await orig_append_durable(event)
    if event.get("type") == "tool_call_start":
      disconnect_tasks.append(asyncio.create_task(runner.on_disconnect()))
      await asyncio.sleep(0)
    return entry

  monkeypatch.setattr(runner, "force_close", slow_force_close)
  monkeypatch.setattr(runner, "_append_durable_event", append_durable_with_in_flight_disconnect)

  async def scenario() -> None:
    assert runner._disconnected is False
    assert runner._tool_abort_event.is_set() is False
    try:
      with pytest.raises(asyncio.CancelledError):
        await runner._execute_single_tool("tool-stop-2", "filings_search", {}, {"tools": []})
    finally:
      force_close_gate.set()
      if disconnect_tasks:
        await asyncio.gather(*disconnect_tasks, return_exceptions=True)

  _run(scenario())
  assert dispatcher.calls == 0
  complete = _complete_event(runner)
  assert complete["dispatch"]["outcome"] == "cancelled"
  assert complete["error"]["code"] == "cancelled"
  assert complete["error"]["data"]["type"] == "interrupted"


def test_delayed_cancel_during_retry_backoff_refuses_second_attempt_with_typed_cancelled_outcome(
  declared_read_effects: None,
  monkeypatch: Any,
) -> None:
  dispatcher = _RecordedDispatcher([
    (None, {"code": "internal_error", "message": "connection reset"}),
    ({"ok": True}, None),
  ])
  runner = _dispatch_runner(dispatcher)
  force_close_gate = asyncio.Event()
  disconnect_tasks: list[asyncio.Task[None]] = []
  orig_sleep = asyncio.sleep

  async def slow_force_close(timeout: float = 2.0) -> None:
    _ = timeout
    await force_close_gate.wait()

  async def sleep_with_in_flight_disconnect(delay: float) -> None:
    if delay > 0 and not disconnect_tasks:
      disconnect_tasks.append(asyncio.create_task(runner.on_disconnect()))
      await orig_sleep(0)
      return
    await orig_sleep(delay)

  monkeypatch.setattr(runner, "force_close", slow_force_close)
  monkeypatch.setattr(runner_tool_execution.asyncio, "sleep", sleep_with_in_flight_disconnect)

  async def scenario() -> None:
    assert runner._disconnected is False
    assert runner._tool_abort_event.is_set() is False
    try:
      with pytest.raises(asyncio.CancelledError):
        await runner._execute_single_tool("tool-stop-3", "filings_search", {}, {"tools": []})
    finally:
      force_close_gate.set()
      if disconnect_tasks:
        await asyncio.gather(*disconnect_tasks, return_exceptions=True)

  _run(scenario())
  assert dispatcher.calls == 1
  complete = _complete_event(runner)
  assert complete["dispatch"]["outcome"] == "cancelled"
  assert complete["dispatch"]["attempts"] == 1
  assert complete["error"]["code"] == "cancelled"
  assert complete["error"]["data"]["type"] == "interrupted"


class _DeskReplica:
  """A placed runtime's durability channel: the wire's `_exchange` replaced by a recorder."""

  def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, refuse: str | None = None) -> None:
    from agent_gateway import artifact_paths, desk_durability, desk_save_wait, runtime_placement

    monkeypatch.setenv("USER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HANK_USER_STORAGE_ID", "alice")
    monkeypatch.setenv(desk_durability.DESK_DURABILITY_SOCKET_ENV, str(tmp_path / "desk.sock"))
    placed_root = runtime_placement.placed_desk_root()
    assert placed_root is not None and placed_root == artifact_paths.user_desk_root(tmp_path, "alice")
    self.root: Path = placed_root
    self.root.mkdir(parents=True)
    (self.root / "research.db").write_bytes(b"")
    self.requests: list[Any] = []
    self.refuse = refuse

    def exchange(socket_path: Any, request: Any, timeout: float) -> Any:
      self.requests.append(request)
      if self.refuse is not None:
        raise desk_durability.DeskNotDurable(self.refuse)
      return desk_durability.DeskDurable(1, {})

    monkeypatch.setattr(desk_durability, "_exchange", exchange)
    # The product policy waits for every tool but a scratch one.
    monkeypatch.setattr(
      desk_save_wait,
      "load_server_policy_module",
      lambda: SimpleNamespace(tool_save_waits_for_replica=lambda name: name != "scratch_note"),
    )


def _desk_tool_call(tool_name: str, script: list[tuple[Any, dict[str, Any] | None]]) -> Any:
  runner = _dispatch_runner(_RecordedDispatcher(script))
  return _run(runner.execute_tool_call("desk-save", tool_name, {}))


def test_a_save_tool_waits_once_on_the_desks_databases_and_answers_unchanged(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  desk = _DeskReplica(monkeypatch, tmp_path)
  payload = {"status": "saved", "id": 7}

  outcome = _desk_tool_call("save_note", [(dict(payload), None)])

  assert [request.databases for request in desk.requests] == [[str(desk.root / "research.db")]]
  assert desk.requests[0].files == []
  assert outcome.result == payload
  assert json.loads(outcome.result_entry["content"]) == payload


def test_a_save_the_replica_refuses_answers_unconfirmed_with_the_commit_standing(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  desk = _DeskReplica(monkeypatch, tmp_path, refuse="replica unreachable")

  outcome = _desk_tool_call("save_note", [({"status": "saved", "id": 7}, None)])

  expected = {"status": "saved", "id": 7, "durability": "unconfirmed", "durability_reason": "replica unreachable"}
  assert len(desk.requests) == 1
  assert outcome.error is None
  assert outcome.result == expected
  assert json.loads(outcome.result_entry["content"]) == expected


def test_a_non_dict_save_result_is_wrapped_so_the_unconfirmed_marker_survives(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  _DeskReplica(monkeypatch, tmp_path, refuse="replica unreachable")

  outcome = _desk_tool_call("save_note", [(["a", "b"], None)])

  assert outcome.result == {
    "result": ["a", "b"], "durability": "unconfirmed", "durability_reason": "replica unreachable",
  }


def test_an_exempt_tool_and_a_failed_call_answer_without_contacting_the_replica(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  desk = _DeskReplica(monkeypatch, tmp_path, refuse="replica unreachable")

  exempt = _desk_tool_call("scratch_note", [({"status": "saved"}, None)])
  failed = _desk_tool_call("save_note", [(None, {"code": "invalid_input", "message": "bad"})])

  assert desk.requests == []
  assert exempt.result == {"status": "saved"}
  assert failed.error is not None and failed.result is None


def test_an_unplaced_runtime_never_contacts_a_replica(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  desk = _DeskReplica(monkeypatch, tmp_path, refuse="replica unreachable")
  monkeypatch.delenv("HANK_USER_STORAGE_ID")
  monkeypatch.delenv("HANK_DESK_DURABILITY_SOCKET")

  outcome = _desk_tool_call("save_note", [({"status": "saved"}, None)])

  assert desk.requests == []
  assert outcome.result == {"status": "saved"}


def test_runner_real_policy_waits_for_save_but_not_read_or_preview(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  from agent.shared import server_policies
  from agent_gateway import desk_save_wait
  from hank_model_transport.policy_imports import configure_server_policy, load_server_policy_module

  desk = _DeskReplica(monkeypatch, tmp_path, refuse="replica unreachable")
  # Keep the wire recorder, but resolve the actual embedding application's policy.
  monkeypatch.setattr(desk_save_wait, "load_server_policy_module", load_server_policy_module)
  previous = load_server_policy_module()
  configure_server_policy(server_policies)
  try:
    saved = _desk_tool_call("memory_write", [({"status": "saved", "id": 7}, None)])
    expected = {
      "status": "saved", "id": 7,
      "durability": "unconfirmed", "durability_reason": "replica unreachable",
    }
    assert saved.error is None
    assert saved.result == expected
    assert json.loads(saved.result_entry["content"]) == expected
    assert len(desk.requests) == 1

    for name in ("session_query", "fms_propose_assumption_audit"):
      outcome = _desk_tool_call(name, [({"ok": True}, None)])
      assert outcome.error is None
      assert outcome.result == {"ok": True}
      assert json.loads(outcome.result_entry["content"]) == {"ok": True}
      assert len(desk.requests) == 1
  finally:
    configure_server_policy(previous)


def test_workflow_attachment_survives_replica_refusal(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  from agent_workflow_contracts import (
    AuthoredDeliverySummary, DeliveryEnvelopeV1, DeliveryPrimary,
    DeliverySettlement, PublishedInlineView, PublishedOutput,
    PublishedOutputRef, WorkflowDeliverySpecV1, WorkflowResult,
  )

  desk = _DeskReplica(monkeypatch, tmp_path, refuse="replica unreachable")
  publications = []
  for name, text in (("synthesis", "Full report"), ("delivery_summary", "Summary")):
    digest = hashlib.sha256(text.encode()).hexdigest()
    contract = ContractRef(
      namespace="agent-workflow", name=name, version="v1",
      digest="sha256:" + digest,
    )
    publications.append(PublishedOutput(
      name=name,
      output_id=f"wout:workflow-1:phase:1:revision:1:{name}",
      contract=contract,
      content=ContentHandle(
        content_id="sha256:" + digest, content_sha256=digest,
        content_chars=len(text), content_bytes=len(text.encode()),
        contract=contract, media_type="text/markdown; charset=utf-8",
        encoding="utf-8", retention="durable",
      ),
      inline_view=PublishedInlineView(value=text),
    ))
  primary, summary = publications
  envelope = DeliveryEnvelopeV1(
    schema_version="1.0", workflow_run_id="workflow-1", phase_number=1, revision=1,
    summary=AuthoredDeliverySummary(
      text="Summary", source=PublishedOutputRef.from_output(summary),
    ),
    primary=DeliveryPrimary(
      name="synthesis", published_output_ref=PublishedOutputRef.from_output(primary),
    ),
  )
  payload = _aggregate_workflow_result_payload()
  payload["view"]["delivery_status"] = "complete"
  payload["published_outputs"] = [item.model_dump(mode="json") for item in publications]
  payload["delivery"] = DeliverySettlement(
    status="complete", phase_number=1, revision=1,
    spec=WorkflowDeliverySpecV1(
      presentation="attachment", primary_selector="synthesis",
      summary_selector="delivery_summary",
    ),
    envelope=envelope,
  ).model_dump(mode="json")
  payload = {"ok": True, "action": "result", **WorkflowResult.model_validate(payload).model_dump(mode="json")}
  runner = _dispatch_runner(_RecordedDispatcher([(payload, None)]))

  outcome = _run(runner.execute_tool_call("desk-workflow", "workflow_run", {}))

  assert outcome.error is None
  assert outcome.result["durability"] == "unconfirmed"
  assert outcome.result["durability_reason"] == "replica unreachable"
  assert json.loads(outcome.result_entry["content"])["durability"] == "unconfirmed"
  attachment = runner._pending_workflow_output_attachments["workflow-1"]
  assert attachment.envelope == envelope
  assert len(desk.requests) == 1


def test_risk_listing_question_reaches_the_model_as_bad_input_once(declared_read_effects: None) -> None:
  candidates = [
    {"symbol": "SHOP", "market": "XNYS", "answer_as": "SHOP@XNYS"},
    {"symbol": "SHOP.TO", "market": "XTSE", "answer_as": "SHOP@XTSE"},
  ]
  reply = {
    "status": "error",
    "error": "SHOP is listed on 2 markets. Which listing do you mean?",
    "error_type": "asked",
    "error_code": "listing_asked",
    "listing_questions": [{"given": "SHOP", "question": "Which listing?", "candidates": candidates}],
  }
  dispatcher = _RecordedDispatcher([(json.loads(json.dumps(reply)), None)])
  runner = _dispatch_runner(dispatcher)
  entry, _, _ = _run(runner._execute_single_tool("tool-1", "filings_search", {}, {"tools": []}))
  assert dispatcher.calls == 1
  assert _complete_event(runner)["dispatch"]["attempts"] == 1
  visible = json.loads(entry["content"])
  assert visible["type"] == "bad_input"
  assert visible["listing_questions"][0]["candidates"] == candidates

  outcome = _run(_dispatch_runner(_RecordedDispatcher([(reply, None)])).execute_tool_call(
    "public-listing-question", "filings_search", {},
  ))
  assert outcome.error_type == "bad_input"
  assert outcome.outcome == "error_semantic"
