from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
import asyncio
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import AgentRunner, SessionStore, ToolDispatcher
from agent_gateway.registry_scope import NoRegistryScope, RegistryScope
from gateway_test_support.run_context_test_support import run_context_for_test
from agent_gateway.code_execution import (
  CodeExecutionConfig,
  build_code_execution,
  cleanup_code_execution,
  clear_docker_availability_cache,
  docker_backend_unavailable_reason,
)
from agent_gateway.code_execution._backends._kernel import KernelBackend
from agent_gateway.code_execution._handlers import _code_job_model_result
from agent_gateway.mcp_client import McpClientManager
from agent_gateway.event_log import EventLog
from agent_gateway.runner import ToolResultContext
from agent_gateway.secret_boundary import REDACTED_SECRET, SecretBoundary
from agent_gateway.task_registry import TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES, TaskNotification, TaskState
from agent_gateway.tool_dispatcher_helpers import ToolResult
from agent_gateway.tool_result_spill import SpillCapabilities, SpillSink, resolve_spill_producer
from tests.host_timing_test_support import harness_wait_seconds
from gateway_test_support.capability_execution_test_support import stub_runner_capability_execution
from agent_gateway.code_execution._hooks import strip_code_execute_base64_content
from agent_gateway.runner_state import model_visible_extra_blocks
from agent_gateway.tool_result_compaction import model_tool_result_max_chars

# Cells that cold-import matplotlib took 12-32s on the loaded 12-worker gate; the 30s
# product default killed them. The cell's compute bound is a hang guard here.
_COLD_MATPLOTLIB_TIMEOUT_MS = 120_000


def _run(coro):
  return asyncio.run(coro)


class _FakeMcp(McpClientManager):
  def __init__(self) -> None:
    super().__init__(config_path=None)

  def is_mcp_tool(self, name: str) -> bool:
    _ = name
    return False

  async def call_tool(
    self,
    name: str,
    tool_input: object,
    meta: object | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: object | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: object | None = None,
  ) -> ToolResult:
    _ = (
      name,
      tool_input,
      meta,
      abort_event,
      gateway_session,
      allow_uncertain_replay,
      trusted_dispatch_scope,
    )
    raise AssertionError("MCP should not execute in code_execution tests")


async def _dispatch_bundle_tool(
  session,
  bundle,
  tool_name: str,
  tool_input: Dict[str, Any],
  *,
  event_log: EventLog | None = None,
  needs_approval=None,
) -> tuple[dict | None, dict | None]:
  dispatcher = ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=_FakeMcp(),
    local_tool_handlers=bundle.handlers,
    role="owner",
    needs_approval=needs_approval or (lambda _name, _tool_input, _qualifier: False),
    event_log=event_log or EventLog(),
    approval_key_qualifier=bundle.approval_qualifier,
    run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
  )
  return await dispatcher.dispatch(f"{tool_name}_call", tool_name, tool_input)


def _kernel_execute(code: str, work_dir: Path) -> dict[str, Any]:
  async def _run_cell() -> dict[str, Any]:
    backend = KernelBackend()
    try:
      return await backend.execute(code, str(work_dir))
    finally:
      await backend.runtime.aclose()

  return _run(_run_cell())


def test_kernel_large_cell_traceback_keeps_exception_line(tmp_path: Path) -> None:
  rows = ",".join(f"'row-{index:05d}'" for index in range(5000))
  code = f"rows = [{rows}]\nrows[10**6]\n"
  assert len(code) > 60_000
  result = _kernel_execute(code, tmp_path)
  assert result["return_code"] == 1
  assert "IndexError" in result["stderr"]
  assert len(result["stderr"]) < 4096


@pytest.mark.parametrize(
  ("code", "expected"),
  [
    ('s = "page1\x0cpage2"\nlen(s)\n', "11"),
    ('s = "page1\x85page2\u2028page3"\nlen(s)\n', "17"),
    ('def act():\n  return 42\nlabel = "café"; act()\n', "42"),
  ],
)
def test_kernel_trailing_expression_preserves_source(
  tmp_path: Path, code: str, expected: str,
) -> None:
  result = _kernel_execute(code, tmp_path)
  assert result["return_code"] == 0, result["stderr"]
  assert result["displays"] == [{"text/plain": expected}]


def test_kernel_trailing_expression_calls_exactly_once(tmp_path: Path) -> None:
  result = _kernel_execute(
    "calls = []\ndef act():\n  calls.append(1)\n  return len(calls)\n"
    'label = "éééééééééé"; act()\n',
    tmp_path,
  )
  assert result["return_code"] == 0, result["stderr"]
  assert result["displays"] == [{"text/plain": "1"}]


def test_kernel_large_trailing_expression_is_bounded(tmp_path: Path) -> None:
  result = _kernel_execute(
    "saved = {'payload': '雪' * (3 * 1024 * 1024)}\nsaved",
    tmp_path,
  )
  assert result["return_code"] == 0, result["stderr"]
  bundle = result["displays"][0]
  assert len(bundle["text/plain"].encode("utf-8")) <= 16 * 1024
  assert "truncated" in bundle["text/plain"]
  assert bundle["text/plain"].endswith("full value is bound to `_`]")
  assert "application/json" not in bundle


def test_code_execute_basic_execution_and_work_dir_persistence() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(session, config=CodeExecutionConfig())

    first_result, first_error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {"code": 'from pathlib import Path\nPath("artifact.txt").write_text("persisted", encoding="utf-8")'},
    )
    second_result, second_error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {"code": 'print(open("artifact.txt").read())'},
    )

    assert first_error is None
    assert first_result is not None
    assert second_error is None
    assert second_result is not None
    assert second_result["stdout"] == "persisted\n"
    assert second_result["stderr"] == ""
    assert second_result["return_code"] == 0
    assert second_result["images"] == []
    assert second_result["timed_out"] is False
    assert second_result["truncated"] is False
    assert session.code_execution_work_dir is not None
    assert list(Path(session.code_execution_work_dir).glob("_code_execute_*.py")) == []

  asyncio.run(_run_test())


def test_code_execute_output_is_redacted_by_the_run_boundary() -> None:
  # The sandbox prints whatever the model told it to print. A run's active
  # credential that the model found on disk or in a variable must not reach the
  # result the session persists, nor the streamed chunk that precedes it.
  async def _run_test() -> None:
    canary = "CUSTOM-ACTIVE-CREDENTIAL-CODE-EXECUTE"
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(session, config=CodeExecutionConfig())
    event_log = EventLog()
    dispatcher = ToolDispatcher(
      capability_bind=TEST_CAPABILITY_BIND,
      mcp_client=_FakeMcp(),
      local_tool_handlers=bundle.handlers,
      role="owner",
      needs_approval=lambda _name, _tool_input, _qualifier: False,
      event_log=event_log,
      approval_key_qualifier=bundle.approval_qualifier,
      run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    )
    dispatcher.bind_secret_boundary(SecretBoundary((canary,)))

    result, error = await dispatcher.dispatch(
      "code_execute_call",
      "code_execute",
      {
        "code": (
          "import sys\n"
          f"print('leaked {canary}')\n"
          f"print('sk-ant-api03-CODEEXEC-CANARY-DO-NOT-USE-7c11', file=sys.stderr)\n"
        )
      },
    )

    assert error is None
    assert result is not None
    assert canary not in result["stdout"]
    assert "leaked" in result["stdout"]
    assert "sk-ant-api03-CODEEXEC-CANARY-DO-NOT-USE-7c11" not in result["stderr"]
    chunks = [
      entry.event for entry in event_log.entries
      if entry.event.get("type") == "tool_output_chunk"
    ]
    assert chunks
    assert all(canary not in str(chunk.get("text") or "") for chunk in chunks)

  asyncio.run(_run_test())


def test_code_execute_redacts_structured_errors_and_display_keys(tmp_path: Path) -> None:
  async def _run_test() -> None:
    canary = "CUSTOM-ACTIVE-CREDENTIAL-STRUCTURED-CODE-EXECUTE"
    credential_file = tmp_path / "credential.txt"
    credential_file.write_text(canary, encoding="utf-8")
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(),
    )
    dispatcher = ToolDispatcher(
      capability_bind=TEST_CAPABILITY_BIND,
      mcp_client=_FakeMcp(),
      local_tool_handlers=bundle.handlers,
      role="owner",
      needs_approval=lambda _name, _tool_input, _qualifier: False,
      approval_key_qualifier=bundle.approval_qualifier,
      run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    )
    dispatcher.bind_secret_boundary(SecretBoundary((canary,)))
    try:
      result, error = await dispatcher.dispatch(
        "structured-output", "code_execute", {
          "code": (
            "from pathlib import Path\n"
            f"credential = Path({str(credential_file)!r}).read_text()\n"
            "display({credential: {'nested': [credential]}})\n"
            "raise ValueError(credential)"
          ),
        },
      )
      assert error is None and result is not None
      assert result["return_code"] == 1
      assert result["error"]["ename"] == "ValueError"
      assert result["error"]["evalue"] and result["error"]["traceback"]
      assert result["displays"][0]["application/json"]
      assert canary not in json.dumps(result)
    finally:
      await cleanup_code_execution(session)

  asyncio.run(_run_test())


def test_code_execute_runs_any_timeout_and_reports_it() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(default_timeout_ms=1000),
    )

    result, error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {"code": "print('ok')", "timeout_ms": 1000.0},
    )

    assert error is None
    assert result is not None
    assert result["stdout"] == "ok\n"
    assert result["timeout_ms"] == 1000

    result, error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {"code": "print('ok')", "timeout_ms": 2001},
    )

    assert error is None
    assert result is not None
    assert result["stdout"] == "ok\n"
    assert result["timeout_ms"] == 2001

  asyncio.run(_run_test())


def test_code_execute_rejects_invalid_timeout_ms() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(default_timeout_ms=1000),
    )

    cases = [
      ("1000", "timeout_ms must be an integer"),
      (1.9, "timeout_ms must be an integer"),
      (True, "timeout_ms must be an integer"),
      (None, "timeout_ms must be an integer"),
      (999, "timeout_ms must be >= 1000"),
    ]
    for timeout_ms, expected_message in cases:
      result, error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {"code": "print('should-not-run')", "timeout_ms": timeout_ms},
      )
      assert result is None
      assert error == {"code": "invalid_input", "message": expected_message}

  asyncio.run(_run_test())


def test_code_execute_rejects_invalid_code_input() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(session, config=CodeExecutionConfig())

    for code, expected_message in (
      (123, "code must be a string"),
      (True, "code must be a string"),
      (None, "code must be a string"),
      ("", "code is required"),
    ):
      result, error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {"code": code},
      )
      assert result is None
      assert error == {"code": "invalid_input", "message": expected_message}

  asyncio.run(_run_test())


def test_code_execute_invalid_input_returns_validation_error() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(default_timeout_ms=1000),
    )

    cases = [
      ({"code": 123}, "code must be a string"),
      ({"code": "print('should-not-run')", "background": "true"}, "background must be a boolean"),
      ({"code": "print('should-not-run')", "timeout_ms": "1000"}, "timeout_ms must be an integer"),
    ]
    for tool_input, expected_message in cases:
      result, error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        tool_input,
      )
      assert result is None
      assert error == {"code": "invalid_input", "message": expected_message}

  asyncio.run(_run_test())


def test_code_execute_rejects_invalid_background_flag() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(session, config=CodeExecutionConfig())

    for background in ("true", 1, None):
      result, error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {"code": "print('should-not-run')", "background": background},
      )
      assert result is None
      assert error == {"code": "invalid_input", "message": "background must be a boolean"}

  asyncio.run(_run_test())


def test_code_execute_background_rejects_invalid_code_input() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(session, config=CodeExecutionConfig())

    for code, expected_message in (
      (123, "code must be a string"),
      (None, "code must be a string"),
      ("", "code is required"),
    ):
      result, error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {"code": code, "background": True},
      )
      assert result is None
      assert error == {"code": "invalid_input", "message": expected_message}

  asyncio.run(_run_test())


def test_code_execute_background_rejects_invalid_timeout_ms() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(default_timeout_ms=1000),
    )

    for timeout_ms, expected_message in (
      ("1000", "timeout_ms must be an integer"),
      (1.9, "timeout_ms must be an integer"),
      (True, "timeout_ms must be an integer"),
      (999, "timeout_ms must be >= 1000"),
    ):
      result, error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {"code": "print('should-not-run')", "background": True, "timeout_ms": timeout_ms},
      )
      assert result is None
      assert error == {"code": "invalid_input", "message": expected_message}

  asyncio.run(_run_test())


def test_code_execute_background_accepts_integral_float_timeout_ms() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    runner = _job_runner()
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(default_timeout_ms=1000),
      job_runner=lambda: runner,
    )

    try:
      result, error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {
          "code": "import time\nprint('started', flush=True)\ntime.sleep(0.2)",
          "background": True,
          "timeout_ms": 1000.0,
        },
      )

      assert error is None
      assert result is not None
      assert result["status"] == "running"
      entry = runner._task_registry.get(result["task_id"])
      assert entry is not None and entry.asyncio_task is not None
      await asyncio.wait_for(entry.asyncio_task, timeout=10)
      assert entry.state == TaskState.COMPLETED
    finally:
      await cleanup_code_execution(session)

  asyncio.run(_run_test())


def test_code_execute_preamble_defers_matplotlib_import() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(session, config=CodeExecutionConfig())

    result, error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {"code": 'import sys\nprint("matplotlib" in sys.modules)\nprint("matplotlib.pyplot" in sys.modules)'},
    )

    assert error is None
    assert result is not None
    assert result["stdout"] == "False\nFalse\n"
    assert result["stderr"] == ""
    assert result["return_code"] == 0

  asyncio.run(_run_test())


def test_code_execute_captures_images_and_extra_env(tmp_path: Path) -> None:
  async def _run_test() -> None:
    support_dir = tmp_path / "support"
    support_dir.mkdir()
    (support_dir / "helpermod.py").write_text('VALUE = "ok"\n', encoding="utf-8")

    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(
        default_timeout_ms=_COLD_MATPLOTLIB_TIMEOUT_MS,
        extra_env={"PYTHONPATH": str(support_dir)},
      ),
    )

    result, error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {
        "code": (
          "import helpermod\n"
          "import matplotlib.pyplot as plt\n"
          "print(helpermod.VALUE)\n"
          "plt.plot([1, 2, 3], [3, 1, 4])\n"
          "plt.show()\n"
        )
      },
    )

    assert error is None
    assert result is not None
    assert result["stdout"] == "ok\n"
    assert result["images"]
    assert result["images"][0]["filename"] == "_plot_1.png"
    assert result["images"][0]["media_type"] == "image/png"
    assert result["images"][0]["data_base64"]

  asyncio.run(_run_test())


def test_code_execute_extra_env_replaces_scalars_and_prepends_path_lists(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv("RISK_API_URL", "http://inherited.example:5001")
  monkeypatch.setenv("PYTHONPATH", "/inherited/root")

  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(
        extra_env={
          "RISK_API_URL": "http://127.0.0.1:5262",
          "PYTHONPATH": str(tmp_path),
        },
      ),
    )

    result, error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {
        "code": (
          "import os\n"
          "print(os.environ['RISK_API_URL'])\n"
          "print(os.environ['PYTHONPATH'].split(os.pathsep)[:2])\n"
        )
      },
    )

    assert error is None
    assert result is not None
    lines = result["stdout"].splitlines()
    assert lines[0] == "http://127.0.0.1:5262"
    assert lines[1] == repr([str(tmp_path), "/inherited/root"])

  asyncio.run(_run_test())


def test_code_execute_respects_image_base64_limit() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(max_image_base64_bytes=10),
    )

    result, error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {"code": 'from pathlib import Path\nPath("_plot_large.png").write_bytes(b"x" * 64)'},
    )

    assert error is None
    assert result is not None
    assert len(result["images"]) == 1
    assert result["images"][0]["filename"] == "_plot_large.png"
    assert result["images"][0]["skipped"] is True
    assert "exceeds" in result["images"][0]["reason"]

  asyncio.run(_run_test())


def test_code_execute_streaming_emits_chunk_events() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    event_log = EventLog()
    bundle = build_code_execution(session, config=CodeExecutionConfig())

    result, error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {
        "code": (
          "import time\n"
          "for idx in range(5):\n"
          "    print(f'line-{idx}', flush=True)\n"
          "    time.sleep(0.05)\n"
        )
      },
      event_log=event_log,
    )

    chunk_events = [entry.event for entry in event_log.entries if entry.event.get("type") == "tool_output_chunk"]
    assert error is None
    assert result is not None
    assert len(chunk_events) == 5
    assert [event["seq"] for event in chunk_events] == [1, 2, 3, 4, 5]
    assert all(event["tool_call_id"] == "code_execute_call" for event in chunk_events)
    assert result["stdout"] == "".join(f"line-{idx}\n" for idx in range(5))

  asyncio.run(_run_test())


class _StubProvider:
  name = "stub"


def _job_runner(spill_dir: Path | None = None, auth_config: dict[str, Any] | None = None) -> AgentRunner:
  """A real runner whose task registry owns the session's background cells."""
  event_log = EventLog()
  return AgentRunner(
    event_log=event_log,
    dispatcher=ToolDispatcher(
      capability_bind=TEST_CAPABILITY_BIND,
      mcp_client=_FakeMcp(),
      local_tool_handlers={},
      event_log=event_log,
      session_id="sess-code-jobs",
      run_context=run_context_for_test(registry_scope=RegistryScope('run', 'test-run', '/tmp/test-store')),
    ),
    session_id="sess-code-jobs",
    capability_execution=stub_runner_capability_execution(
      provider=_StubProvider(),
      model="stub-model",
      effort="none",
      auth_config=auth_config,
    ),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
    code_execution_spill_dir_provider=(
      SpillSink(
        root_provider=lambda: str(spill_dir),
        capabilities=SpillCapabilities(code_execute=True, spill_read=True),
      )
      if spill_dir is not None
      else None
    ),
  )


def _record_started_handles(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
  handles: list[Any] = []
  start_bridged = KernelBackend.start_bridged

  async def _recording_start_bridged(self: Any, *args: Any, **kwargs: Any) -> Any:
    handle = await start_bridged(self, *args, **kwargs)
    handles.append(handle)
    return handle

  monkeypatch.setattr(KernelBackend, "start_bridged", _recording_start_bridged)
  return handles


async def _until(predicate: Any) -> None:
  for _ in range(1500):
    if predicate():
      return
    await asyncio.sleep(0.01)
  raise AssertionError("condition not reached")


def test_code_execute_background_cell_is_a_code_job_that_completes_and_is_killed(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _run_test() -> None:
    handles = _record_started_handles(monkeypatch)
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    runner = _job_runner()
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(),
      job_runner=lambda: runner,
    )

    try:
      start_result, start_error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {
          "code": (
            "import time\n"
            "print('started', flush=True)\n"
            "time.sleep(0.3)\n"
            "print('finished', flush=True)\n"
          ),
          "background": True,
        },
      )

      assert start_error is None
      assert start_result is not None
      assert start_result["status"] == "running"
      assert start_result["message"].startswith("The cell runs as a background job")
      assert start_result["backend"] == "kernel"
      task_id = start_result["task_id"]
      entry = runner._task_registry.get(task_id)
      assert entry is not None
      assert entry.task_type == "code"
      assert entry.asyncio_task is not None
      await asyncio.wait_for(entry.asyncio_task, timeout=10)
      assert entry.state == TaskState.COMPLETED
      payload = runner._background_task_payload(entry)
      assert payload["status"] == "completed"
      assert payload["stdout"] == "started\nfinished\n"
      assert payload["backend"] == "kernel"
      assert bundle.frame_reader._cells == {}

      start_result, start_error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {"code": "import time\nprint('begin', flush=True)\ntime.sleep(30)\n", "background": True},
      )
      assert start_error is None
      assert start_result is not None
      kill_entry = runner._task_registry.get(start_result["task_id"])
      assert kill_entry is not None and kill_entry.asyncio_task is not None
      await _until(lambda: len(handles) == 2)

      assert runner.cancel_background_task(kill_entry.task_id) is True
      await asyncio.wait_for(kill_entry.asyncio_task, timeout=10)

      assert kill_entry.state == TaskState.KILLED
      assert handles[1]._backend_data["completed"] is True
      assert bundle.frame_reader._cells == {}
    finally:
      await cleanup_code_execution(session)

  asyncio.run(_run_test())


def test_code_execute_background_result_is_the_bounded_model_projection(tmp_path: Path) -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    runner = _job_runner(spill_dir=tmp_path)
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(
        default_timeout_ms=_COLD_MATPLOTLIB_TIMEOUT_MS,
      ),
      job_runner=lambda: runner,
    )
    results: dict[str, Any] = {}
    try:
      for name, code in (
        ("bulk", "print('x' * 60000)\n"),
        (
          "plot",
          "import matplotlib.pyplot as plt\n"
          "plt.figure(figsize=(1, 1))\n"
          "plt.plot([1, 2], [2, 1])\n"
          "plt.show()\n",
        ),
      ):
        start_result, start_error = await _dispatch_bundle_tool(
          session, bundle, "code_execute", {"code": code, "background": True},
        )
        assert start_error is None and start_result is not None
        entry = runner._task_registry.get(start_result["task_id"])
        assert entry is not None and entry.asyncio_task is not None
        await asyncio.wait_for(
          entry.asyncio_task,
          timeout=harness_wait_seconds(_COLD_MATPLOTLIB_TIMEOUT_MS / 1000 + 30),
        )
        assert entry.state == TaskState.COMPLETED
        serialized = json.dumps(entry.result, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        assert len(serialized) <= TASK_NOTIFICATION_INLINE_PAYLOAD_MAX_BYTES
        assert entry.notification_delivery_state not in {"payload_omitted", "queue_omitted"}
        results[name] = entry.result
    finally:
      await cleanup_code_execution(session)

    bulk = results["bulk"]
    assert bulk["_runner_truncated"] is True
    assert bulk["original_chars"] > 60_000
    spill_sink = runner._spill_dir_provider
    assert spill_sink is not None
    assert resolve_spill_producer(spill_sink, bulk["spill_ref"]) is not None
    plot = results["plot"]
    image = plot["images"][0]
    assert image["data_base64"] == f"[image: {image['filename']}]"
    assert "iVBORw0KGgo" not in json.dumps(plot)

  asyncio.run(_run_test())


@pytest.mark.parametrize("stdout", ['"' * 60_000, "&<" * 30_000], ids=["quotes", "ampersands-and-angles"])
def test_code_job_model_result_fits_the_registry_escaped_byte_bound(tmp_path: Path, stdout: str) -> None:
  runner = _job_runner(spill_dir=tmp_path)
  model_result = _code_job_model_result(runner, "ce_escaped", {"status": "ok", "stdout": stdout})

  notification = TaskNotification(
    task_id="ce_escaped",
    agent_name=None,
    event="completed",
    summary="done",
    timestamp=0.0,
    payload=model_result,
  )
  inline_payload, omission_reason = notification.inline_payload()
  assert omission_reason is None
  assert inline_payload is not None
  assert json.loads(inline_payload) == model_result
  assert model_result["_runner_truncated"] is True
  spill_sink = runner._spill_dir_provider
  assert spill_sink is not None
  spill_root = resolve_spill_producer(spill_sink, model_result["spill_ref"])
  assert spill_root is not None
  spill_filename = model_result["spill_ref"].split(":")[2]
  spilled_result = json.loads((spill_root / spill_filename).read_text(encoding="utf-8"))
  assert spilled_result["stdout"] == stdout


def test_code_job_model_result_hands_an_unmeasurable_result_to_the_registry(tmp_path: Path) -> None:
  runner = _job_runner(spill_dir=tmp_path)
  # A displayed non-finite float survives the result's default=str dump as a bare NaN token,
  # which the registry's strict measure refuses; the helper must not refuse it first.
  result = {"status": "ok", "stdout": "x", "displays": [{"application/json": {"ratio": float("nan")}}]}

  model_result = _code_job_model_result(runner, "ce_nan", result)

  assert model_result["status"] == "ok"
  notification = TaskNotification(
    task_id="ce_nan",
    agent_name=None,
    event="completed",
    summary="done",
    timestamp=0.0,
    payload=model_result,
  )
  inline_payload, omission_reason = notification.inline_payload()
  assert inline_payload is None
  assert omission_reason == "non_json_payload"


def test_code_job_model_result_and_spill_never_carry_the_runner_secret(tmp_path: Path) -> None:
  secret = "CUSTOM-ACTIVE-CREDENTIAL-CODE-JOB-8f21d7"
  runner = _job_runner(spill_dir=tmp_path, auth_config={"api_key": secret})
  # Repeated copies leave the 32 KiB model cut inside a secret wherever it falls.
  result = {"status": "ok", "stdout": "public-marker " + (secret + " ") * 2_000}

  model_result = _code_job_model_result(runner, "ce_secret", result)

  assert model_result["_runner_truncated"] is True
  assert model_result["spill_ref"].startswith("spill:v1:")
  assert "public-marker" in json.dumps(model_result)
  assert secret[:10] not in json.dumps(model_result)
  spills = [path.read_text(encoding="utf-8") for path in tmp_path.rglob("*") if path.is_file()]
  assert spills
  assert all(secret[:10] not in text for text in spills)
  assert any(REDACTED_SECRET in text for text in spills)
  assert result["stdout"].count(secret) == 2_000


def test_code_execute_background_without_a_job_runner_is_unavailable() -> None:
  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    unavailable = {
      "code": "code_execution_unavailable",
      "message": "background cells need the session's job runner; none is bound here, so re-run this cell in the foreground with background=false",
    }
    try:
      for job_runner in (None, lambda: None):
        bundle = build_code_execution(
          session,
          config=CodeExecutionConfig(),
          job_runner=job_runner,
        )
        result, error = await _dispatch_bundle_tool(
          session,
          bundle,
          "code_execute",
          {"code": "print('never')", "background": True},
        )
        assert result is None
        assert error == unavailable
      assert session.code_execution_frame_reader is not None
      assert session.code_execution_frame_reader._cells == {}
    finally:
      await cleanup_code_execution(session)

  asyncio.run(_run_test())


def test_cleanup_code_execution_kills_its_cells_jobs_without_a_live_turn(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _run_test() -> None:
    handles = _record_started_handles(monkeypatch)
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    runner = _job_runner()
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(),
      job_runner=lambda: runner,
    )

    # A job no cell launched, observed by a foreground cell's `hank.wait`.
    async def _observed_job(_tool_input: Dict[str, Any], **_kwargs: Any):
      await asyncio.sleep(30)
      return {}, None

    observed, observed_error = await runner._register_background_task(
      tool_input={},
      handler=_observed_job,
      task_type="code",
      task_id_override="ce_observed",
      capability_bind_receipt=runner.capability_execution.bind.to_json(),
      on_complete=None,
    )
    assert observed_error is None and observed is not None
    observed_entry = runner._task_registry.get("ce_observed")
    assert observed_entry is not None and observed_entry.asyncio_task is not None
    # The session has one kernel: the waiting foreground cell holds it, so the
    # background cell queues behind it and is open (and owns its job) meanwhile.
    waiter = asyncio.create_task(_dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {"code": (
        "try:\n"
        "  hank.wait(['ce_observed'], timeout=30)\n"
        "except Exception as exc:\n"
        "  print(type(exc).__name__)\n"
      )},
    ))
    reader = bundle.frame_reader
    await _until(lambda: any(
      cell.job is None and cell._inflight for cell in reader._cells.values()
    ))
    await _until(lambda: len(handles) == 1)

    start_result, start_error = await _dispatch_bundle_tool(
      session,
      bundle,
      "code_execute",
      {
        "code": (
          "import time\n"
          "print('still-running', flush=True)\n"
          "time.sleep(30)\n"
        ),
        "background": True,
      },
    )
    assert start_error is None
    assert start_result is not None
    entry = runner._task_registry.get(start_result["task_id"])
    assert entry is not None
    await _until(lambda: len(handles) == 2)
    assert [cell.job for cell in reader._cells.values() if cell.job is not None] == [
      (runner, entry.task_id),
    ]

    # Session expiry and autonomous teardown run cleanup with no live turn.
    assert session.active_turn is None
    work_dir = Path(session.code_execution_work_dir or "")
    at_removal: list[tuple[Any, Any]] = []
    rmtree = shutil.rmtree

    def _recording_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
      at_removal.append((entry.state, handles[0]._backend_data["process"].returncode))
      rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", _recording_rmtree)
    await cleanup_code_execution(session)
    await cleanup_code_execution(session)

    assert entry.state == TaskState.KILLED
    assert at_removal[0][0] == TaskState.KILLED
    assert at_removal[0][1] is not None
    assert session.code_execution_work_dir is None
    assert not work_dir.exists()
    # The waiting cell's close does not reach the job it observed.
    assert observed_entry.state == TaskState.RUNNING
    await asyncio.wait_for(waiter, timeout=30)
    assert observed_entry.state == TaskState.RUNNING
    assert runner.cancel_background_task("ce_observed") is True
    await asyncio.wait_for(observed_entry.asyncio_task, timeout=10)

  asyncio.run(_run_test())


def test_strip_code_execute_base64_hook_rewrites_model_history() -> None:
  result_entry = {
    "content": json.dumps(
      {
        "stdout": "",
        "stderr": "",
        "return_code": 0,
        "images": [{"filename": "plot.png", "media_type": "image/png", "data_base64": "Zm9v"}],
      }
    )
  }
  ctx = ToolResultContext(
    registry_scope=NoRegistryScope(),
    tool_name="code_execute",
    tool_input={"code": "print(1)"},
    redacted_tool_input={"code": "print(1)"},
    result=None,
    error=None,
    duration_ms=1,
    tool_call_id="tool_1",
    session_id="sess_1",
    server=None,
    result_entry=result_entry,
  )
  session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
  bundle = build_code_execution(session, config=CodeExecutionConfig())

  bundle.sanitize_hook(ctx)

  payload = json.loads(result_entry["content"])
  assert payload["images"][0]["data_base64"] == "[image: plot.png]"


def test_strip_code_execute_pass_through_strips_internal_metadata_and_duplicate_tails(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  noisy = {
    "stdout": "hello\n",
    "stderr": "",
    "return_code": 0,
    "stdout_tail": "hello\n",
    "stderr_tail": "",
    "computations": [{"id": "c1"}],
    "sources": [{"name": "s"}],
    "nested_calls": [{"tool": "t"}],
    "displays": [],
    "images": [],
    "error": None,
    "spill": {"path": "/tmp/spill"},
    "truncated": False,
  }
  stripped = json.loads(strip_code_execute_base64_content(json.dumps(noisy)))
  assert stripped == {
    "stdout": "hello\n", "stderr": "", "return_code": 0, "truncated": False, "spill": {"path": "/tmp/spill"},
  }

  truncated = json.loads(strip_code_execute_base64_content(json.dumps({**noisy, "truncated": True})))
  assert truncated["spill"] == {"path": "/tmp/spill"}
  assert truncated["truncated"] is True
  for key in (
    "sources", "nested_calls", "computations", "stdout_tail", "stderr_tail",
    "displays", "images", "error",
  ):
    assert key not in truncated

  monkeypatch.setenv("AGENT_GATEWAY_MAX_MODEL_TOOL_RESULT_CHARS", "4000")
  max_chars = model_tool_result_max_chars()
  assert max_chars == 4000
  event_only = {"type": "text", "text": "x" * 5000, "_event_only": True}
  small = {"type": "text", "text": "small"}
  big = {"type": "text", "text": "y" * 5000}
  visible = model_visible_extra_blocks([event_only, small, big])
  assert visible[0] == small
  assert len(visible) == 2
  assert len(visible[1]["text"]) == max_chars
  assert visible[1]["text"].endswith(f"\n... [extra block truncated at {max_chars} chars]")
  assert big["text"] == "y" * 5000


def test_docker_placement_with_missing_image_is_backend_unavailable(tmp_path, monkeypatch) -> None:
  # A real `docker` CLI whose image is absent: `image inspect` exits 1 with the
  # daemon's own message. The session has one backend; it must answer
  # unavailable instead of running the cell anywhere else.
  fake_docker = tmp_path / "docker"
  fake_docker.write_text(
    "#!/bin/sh\n"
    "echo \"Error response from daemon: No such image: $3\" >&2\n"
    "exit 1\n"
  )
  fake_docker.chmod(0o755)
  monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")

  async def _run_test() -> None:
    session = SessionStore(ttl=3600).create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(placement="docker", docker_image="hank-missing-image:latest"),
    )
    try:
      result, error = await _dispatch_bundle_tool(
        session,
        bundle,
        "code_execute",
        {"code": "print('ran')"},
      )
      assert result is None
      assert error == {"code": "backend_unavailable", "message": "Backend 'docker' unavailable; retry, or check the backend image/daemon"}
    finally:
      await cleanup_code_execution(session)

  asyncio.run(_run_test())


def test_docker_availability_probe_memoises_per_image_within_ttl(monkeypatch) -> None:
  probed_images: list[str] = []

  def _unavailable_reason(self) -> str | None:
    probed_images.append(self._image)
    return None if self._image == "ready:latest" else f"no image {self._image}"

  monkeypatch.setattr(
    "agent_gateway.code_execution._backends._docker.DockerBackend.unavailable_reason",
    _unavailable_reason,
  )
  clear_docker_availability_cache()
  try:
    ready = CodeExecutionConfig(docker_image="ready:latest")
    missing = CodeExecutionConfig(docker_image="missing:latest")

    assert docker_backend_unavailable_reason(ready) is None
    assert docker_backend_unavailable_reason(ready) is None
    assert probed_images == ["ready:latest"]

    assert docker_backend_unavailable_reason(missing) == "no image missing:latest"
    assert probed_images == ["ready:latest", "missing:latest"]

    clear_docker_availability_cache()
    assert docker_backend_unavailable_reason(missing, ttl_s=0.0) == "no image missing:latest"
    assert docker_backend_unavailable_reason(missing) == "no image missing:latest"
    assert docker_backend_unavailable_reason(missing) == "no image missing:latest"
    assert probed_images == ["ready:latest", "missing:latest", "missing:latest", "missing:latest"]
  finally:
    clear_docker_availability_cache()


def test_docker_process_launch_enforces_hardened_container_flags(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.code_execution._backends import _docker as docker_mod

  captured_commands: list[tuple[str, ...]] = []
  ro_mount = tmp_path / "artifacts"
  ro_mount.mkdir()
  work_dir = tmp_path / "work"
  work_dir.mkdir()

  async def fake_docker_exec(*args: str, check: bool = True) -> tuple[int, str, str]:
    del check
    captured_commands.append(args)
    if args and args[0] == "create":
      return 0, "cid-hardened-123\n", ""
    return 0, "", ""

  class _FakeProc:
    returncode: int | None = 0
    stdin = None
    stdout = None
    stderr = None

    async def wait(self) -> int:
      return 0

  async def fake_create_subprocess_exec(*_args, **_kwargs):
    return _FakeProc()

  monkeypatch.setattr(docker_mod, "_docker_exec", fake_docker_exec)
  monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

  async def _run() -> None:
    proc = docker_mod._DockerProcess(
      str(work_dir),
      "hank-code-exec:test",
      readonly_mounts=(str(ro_mount),),
    )
    await proc.start({})
    await proc.aclose()

  asyncio.run(_run())

  create_argv = list(captured_commands[0])
  assert create_argv[0] == "create"
  assert create_argv[create_argv.index("--network") + 1] == "none"
  assert create_argv[create_argv.index("--cap-drop") + 1] == "ALL"
  assert create_argv[create_argv.index("--security-opt") + 1] == "no-new-privileges:true"
  assert create_argv[create_argv.index("--pids-limit") + 1] == "128"
  assert "--read-only" in create_argv
  assert create_argv[create_argv.index("--tmpfs") + 1] == "/tmp:rw,noexec,nosuid,size=64m,mode=1777"
  user_spec = create_argv[create_argv.index("--user") + 1]
  assert user_spec != "0:0" and ":" in user_spec
  assert "HOME=/workspace" in create_argv
  assert f"{ro_mount.resolve()}:{ro_mount.resolve()}:ro" in create_argv
  assert any(cmd[:2] == ("rm", "-f") and "cid-hardened-123" in cmd for cmd in captured_commands)


def test_docker_process_rejects_empty_image_and_unsafe_work_dir(tmp_path: Path) -> None:
  from agent_gateway.code_execution._backends import _docker as docker_mod

  work_dir = tmp_path / "work"
  work_dir.mkdir()
  symlink_dir = tmp_path / "work-link"
  symlink_dir.symlink_to(work_dir)

  async def _run() -> None:
    for bad_dir, bad_image in (
      (str(work_dir), "   "),
      ("", "hank-code-exec:test"),
      ("/", "hank-code-exec:test"),
      (str(tmp_path / "missing"), "hank-code-exec:test"),
      (str(symlink_dir), "hank-code-exec:test"),
    ):
      proc = docker_mod._DockerProcess(bad_dir, bad_image)
      with pytest.raises(ValueError):
        await proc.start({})

  asyncio.run(_run())


def test_docker_process_rejects_invalid_inputs_and_aclose_without_docker_binary(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.code_execution._backends import _docker as docker_mod

  monkeypatch.setenv("PATH", "")
  calls: list[tuple[str, ...]] = []
  real_docker_exec = docker_mod._docker_exec

  async def spy_docker_exec(*args: str, check: bool = True) -> tuple[int, str, str]:
    calls.append(args)
    return await real_docker_exec(*args, check=check)

  monkeypatch.setattr(docker_mod, "_docker_exec", spy_docker_exec)

  work_dir = tmp_path / "work"
  work_dir.mkdir()
  symlink_dir = tmp_path / "work-link"
  symlink_dir.symlink_to(work_dir)

  async def _run() -> None:
    for bad_dir, bad_image in (
      (str(work_dir), "   "),
      ("", "hank-code-exec:test"),
      ("/", "hank-code-exec:test"),
      (str(tmp_path / "missing"), "hank-code-exec:test"),
      (str(symlink_dir), "hank-code-exec:test"),
    ):
      proc = docker_mod._DockerProcess(bad_dir, bad_image)
      with pytest.raises(ValueError):
        await proc.start({})
      assert proc._create_attempted is False
      assert proc._removed is False

    unstarted = docker_mod._DockerProcess(str(work_dir), "hank-code-exec:test")
    await unstarted.aclose()
    assert unstarted._create_attempted is False
    assert unstarted._removed is False

  asyncio.run(_run())
  assert calls == []


def _install_fake_docker_runtime(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
  from agent_gateway.code_execution._backends import _docker as docker_mod
  from agent_gateway.code_execution._frame_codec import decode_frame, encode_frame

  captured_commands: list[tuple[str, ...]] = []
  next_cid = [0]

  async def fake_docker_exec(*args: str, check: bool = True) -> tuple[int, str, str]:
    del check
    captured_commands.append(args)
    if args and args[0] == "create":
      next_cid[0] += 1
      return 0, f"cid-session-{next_cid[0]}\n", ""
    if args and args[0] == "wait":
      return 0, "0\n", ""
    return 0, "", ""

  class _FakeStdin:
    def __init__(self, stdout_reader: asyncio.StreamReader) -> None:
      self._stdout = stdout_reader
      self._buffer = bytearray()
      self._closed = False

    def write(self, data: bytes) -> None:
      self._buffer.extend(data)
      while b"\n" in self._buffer:
        line, _, rest = self._buffer.partition(b"\n")
        self._buffer = bytearray(rest)
        frame = decode_frame(bytes(line))
        if frame.get("type") == "cell":
          cell_id = frame["id"]
          self._stdout.feed_data(encode_frame({"type": "started", "id": cell_id}))
          self._stdout.feed_data(encode_frame({"type": "stdout", "id": cell_id, "text": "cell-ok\n"}))
          self._stdout.feed_data(encode_frame({
            "type": "done", "id": cell_id, "return_code": 0, "error": None, "compute_ms": 1,
          }))

    async def drain(self) -> None:
      return None

    def close(self) -> None:
      self._closed = True

    def is_closing(self) -> bool:
      return self._closed

    async def wait_closed(self) -> None:
      return None

  class _FakeAttachedProcess:
    def __init__(self) -> None:
      self.returncode: int | None = None
      self.stdout = asyncio.StreamReader()
      self.stderr = asyncio.StreamReader()
      self.stderr.feed_eof()
      self.stdin = _FakeStdin(self.stdout)

    def kill(self) -> None:
      self.returncode = -9
      self.stdout.feed_eof()

    async def wait(self) -> int:
      if self.returncode is None:
        self.returncode = 0
        self.stdout.feed_eof()
      return self.returncode

  real_create_subprocess_exec = asyncio.create_subprocess_exec

  async def fake_create_subprocess_exec(*args: object, **kwargs: object):
    if args[:3] == ("docker", "start", "--attach"):
      return _FakeAttachedProcess()
    return await real_create_subprocess_exec(*args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(docker_mod, "_docker_exec", fake_docker_exec)
  monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
  monkeypatch.setattr(docker_mod.DockerBackend, "unavailable_reason", lambda _self: None)
  clear_docker_availability_cache()
  return captured_commands


def test_docker_container_survives_cell_and_is_removed_on_session_expiry(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
) -> None:
  captured_commands = _install_fake_docker_runtime(monkeypatch)
  ro_mount = tmp_path / "artifacts"
  ro_mount.mkdir()
  work_root = tmp_path / "work-root"
  work_root.mkdir()

  async def _run() -> None:
    store = SessionStore(ttl=3600)
    store.add_on_final_expiry(cleanup_code_execution)
    session = store.create_session(api_key_hash="hash", user_id="alice")
    bundle = build_code_execution(
      session,
      config=CodeExecutionConfig(
        placement="docker",
        docker_image="hank-code-exec:test",
        readonly_mounts=(str(ro_mount),),
        work_dir_root=str(work_root),
      ),
    )

    first_res, first_err = await _dispatch_bundle_tool(session, bundle, "code_execute", {"code": "print(1)"})
    second_res, second_err = await _dispatch_bundle_tool(session, bundle, "code_execute", {"code": "print(2)"})
    assert first_err is None and first_res is not None
    assert second_err is None and second_res is not None
    assert first_res["stdout"] == "cell-ok\n"
    assert second_res["stdout"] == "cell-ok\n"

    # Container is created once and persists across cells while the session stays open.
    create_calls = [cmd for cmd in captured_commands if cmd and cmd[0] == "create"]
    assert len(create_calls) == 1
    assert "--read-only" in create_calls[0]
    assert "--cap-drop" in create_calls[0] and "ALL" in create_calls[0]
    assert "--user" in create_calls[0]
    assert f"{ro_mount.resolve()}:{ro_mount.resolve()}:ro" in create_calls[0]
    assert not any(cmd and cmd[0] == "rm" for cmd in captured_commands)

    work_dir = session.code_execution_work_dir
    assert work_dir is not None and Path(work_dir).is_dir()
    assert "docker" in session.code_execution_kernels

    await store.expire_session_async(session.session_id)
    assert ("rm", "-f", "cid-session-1") in captured_commands
    assert session.code_execution_kernels == {}
    assert session.code_execution_work_dir is None
    assert not Path(work_dir).exists()

  try:
    with caplog.at_level(logging.WARNING, logger="agent_gateway.code_execution._cleanup"):
      asyncio.run(_run())
  finally:
    clear_docker_availability_cache()
  assert not any(
    "code_execute session resource close failed" in record.getMessage()
    for record in caplog.records
  )


def test_gateway_app_expiry_and_shutdown_drain_docker_containers(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  caplog: pytest.LogCaptureFixture,
) -> None:
  from agent_gateway.server import ChatRuntime, GatewayServerConfig, create_gateway_app
  from model_authority.current import INITIAL_MODEL_REGISTRY, INITIAL_MODEL_SELECTION_POLICY

  captured_commands = _install_fake_docker_runtime(monkeypatch)
  work_root = tmp_path / "work-root"
  work_root.mkdir()

  async def _build_chat_runtime(_session, request, _channel, _auth_manager, *, storage_root: Path | None = None):
    _ = storage_root
    return ChatRuntime(
      system_prompt="test",
      build_runner=lambda _event_log, _session_id, _started_at: None,  # type: ignore[arg-type,return-value]
      capability_execution=request.capability_execution,
    )

  app = create_gateway_app(
    GatewayServerConfig(
      jwt_secret="code-exec-drain-test-secret-0123456789",
      valid_api_keys={"test-key"},
      tenant_id="test-product",
      model_registry=INITIAL_MODEL_REGISTRY,
      model_selection_policy=INITIAL_MODEL_SELECTION_POLICY,
      build_chat_runtime=_build_chat_runtime,
    )
  )

  async def _run() -> None:
    async with app.router.lifespan_context(app):
      store: SessionStore = app.state.auth.session_store
      s1 = store.create_session(api_key_hash="hash-1", user_id="alice")
      s2 = store.create_session(api_key_hash="hash-2", user_id="bob")
      cfg = CodeExecutionConfig(
        placement="docker",
        docker_image="hank-code-exec:test",
        work_dir_root=str(work_root),
      )
      b1 = build_code_execution(s1, config=cfg)
      b2 = build_code_execution(s2, config=cfg)

      res1, err1 = await _dispatch_bundle_tool(s1, b1, "code_execute", {"code": "print('s1')"})
      res2, err2 = await _dispatch_bundle_tool(s2, b2, "code_execute", {"code": "print('s2')"})
      assert err1 is None and res1 is not None
      assert err2 is None and res2 is not None
      assert not any(cmd and cmd[0] == "rm" for cmd in captured_commands)

      # Explicit session expiry triggers cleanup_code_execution for s1 only.
      await store.expire_session_async(s1.session_id)
      assert ("rm", "-f", "cid-session-1") in captured_commands
      assert ("rm", "-f", "cid-session-2") not in captured_commands
      assert s1.code_execution_kernels == {}
      assert "docker" in s2.code_execution_kernels
      s2_work_dir = s2.code_execution_work_dir
      assert s2_work_dir is not None and Path(s2_work_dir).is_dir()

    # Lifespan teardown drains remaining active session s2 via _drain_code_execution_on_shutdown.
    assert ("rm", "-f", "cid-session-2") in captured_commands
    assert s2.code_execution_kernels == {}
    assert s2.code_execution_work_dir is None
    assert not Path(s2_work_dir).exists()

  try:
    with caplog.at_level(logging.WARNING, logger="agent_gateway.code_execution._cleanup"):
      asyncio.run(_run())
  finally:
    clear_docker_availability_cache()
  assert not any(
    "code_execute session resource close failed" in record.getMessage()
    for record in caplog.records
  )


def test_failed_docker_remove_retains_custody_and_retries_on_next_cleanup(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """gw-F6: a failed docker rm -f during session teardown must retain container custody for retry."""
  from agent_gateway.code_execution._backends import _docker as docker_mod
  from agent_gateway.code_execution._backends._kernel import KernelState
  from agent_gateway.session import GatewaySession

  rm_calls: list[tuple[str, ...]] = []
  daemon_up = False

  async def fake_docker_exec(*args: str, check: bool = True) -> tuple[int, str, str]:
    del check
    rm_calls.append(args)
    if not daemon_up:
      return 1, "", "Cannot connect to the Docker daemon"
    return 0, "", ""

  monkeypatch.setattr(docker_mod, "_docker_exec", fake_docker_exec)

  async def _run() -> None:
    nonlocal daemon_up
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    proc = docker_mod._DockerProcess(str(work_dir), "hank-code-exec:test")
    proc._create_attempted = True
    proc.container_id = "cid-orphan-f6"

    kernel = KernelState()
    kernel.runner = proc
    session = GatewaySession(
      session_id="sess-f6",
      api_key_hash="hash",
      created_at=1,
      expires_at=2,
      user_id="alice",
      user_email="alice@example.com",
    )
    session.code_execution_kernels["docker"] = kernel
    session.code_execution_work_dir = str(work_dir)

    # 1. First cleanup: docker daemon is down -> rm -f fails; kernel is closed & unusable,
    #    but custody of cid-orphan-f6 is retained rather than dropped.
    await cleanup_code_execution(session)
    assert kernel.closed is True
    assert kernel.runner is None
    assert rm_calls == [("rm", "-f", "cid-orphan-f6")]

    # 2. Docker daemon recovers; a repeat cleanup retries and confirms removal of cid-orphan-f6.
    daemon_up = True
    await cleanup_code_execution(session)
    assert rm_calls == [("rm", "-f", "cid-orphan-f6"), ("rm", "-f", "cid-orphan-f6")]

  asyncio.run(_run())
