# ruff: noqa: E402

import asyncio
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

import pytest

import agent_gateway.mcp_client as mcp_client_module
from agent_gateway.mcp_client import McpClientManager
from agent_gateway.mcp_client_runtime import McpConfigError, extract_text, read_claude_config


class _CaptureLogger(logging.Logger):
  def __init__(self) -> None:
    super().__init__("_capture")
    self.debugs: list[tuple[object, ...]] = []
    self.warnings: list[tuple[object, ...]] = []

  def debug(self, msg: object, *args: object, **kwargs: object) -> None:
    _ = kwargs
    self.debugs.append((msg, *args))

  def warning(self, msg: object, *args: object, **kwargs: object) -> None:
    _ = kwargs
    self.warnings.append((msg, *args))


def test_extract_text_combines_nonblank_content() -> None:
  content = [
    {"text": " alpha "},
    {"text": "   "},
    SimpleNamespace(text="beta"),
    SimpleNamespace(text=None),
  ]

  assert extract_text(content) == "alpha \nbeta"


def test_parent_close_contexts_routes_suppression_and_logger(monkeypatch) -> None:
  logger = _CaptureLogger()
  events: list[str] = []

  @contextmanager
  def fake_suppress():
    events.append("enter")
    try:
      yield
    finally:
      events.append("exit")

  class _FailingContext:
    async def __aexit__(self, exc_type, exc, tb):
      events.append("close")
      raise RuntimeError("close failed")

  monkeypatch.setattr(mcp_client_module, "log", logger)
  monkeypatch.setattr(
    mcp_client_module,
    "_suppress_mcp_stdio_termination_fallback_warnings",
    fake_suppress,
  )

  asyncio.run(McpClientManager._close_contexts([_FailingContext()]))

  assert events == ["enter", "close", "exit"]
  assert logger.debugs[0][0] == "MCP context close failed: %s"
  assert str(logger.debugs[0][1]) == "close failed"


def test_parent_close_contexts_exits_in_calling_task_and_enforces_timeout(monkeypatch) -> None:
  logger = _CaptureLogger()
  seen_tasks: list[asyncio.Task[object] | None] = []

  class _SameTaskContext:
    async def __aexit__(self, exc_type, exc, tb):
      seen_tasks.append(asyncio.current_task())

  class _HangingContext:
    async def __aexit__(self, exc_type, exc, tb):
      await asyncio.sleep(60)

  monkeypatch.setattr(mcp_client_module, "log", logger)

  async def _run() -> asyncio.Task[object] | None:
    caller = asyncio.current_task()
    await McpClientManager._close_contexts([_SameTaskContext()])
    await McpClientManager._close_contexts([_HangingContext()], close_timeout_seconds=0.01)
    return caller

  caller_task = asyncio.run(_run())
  assert seen_tasks == [caller_task]
  assert any("timed out" in str(args[0]) for args in logger.warnings)


def test_parent_suppression_wrapper_uses_parent_filter_alias_and_logger(monkeypatch) -> None:
  events: list[object] = []

  class _FakeLogger:
    def addFilter(self, log_filter):
      events.append(("add", log_filter))

    def removeFilter(self, log_filter):
      events.append(("remove", log_filter))

  class _FakeFilter:
    def __init__(self):
      events.append("filter_init")

  def fake_get_logger(name):
    events.append(("logger", name))
    return _FakeLogger()

  monkeypatch.setattr(mcp_client_module, "logging", SimpleNamespace(getLogger=fake_get_logger))
  monkeypatch.setattr(mcp_client_module, "_McpStdioTerminationFallbackFilter", _FakeFilter)

  with mcp_client_module._suppress_mcp_stdio_termination_fallback_warnings():
    events.append("inside")

  assert events[0] == ("logger", "mcp.os.posix.utilities")
  assert events[1] == "filter_init"
  assert isinstance(events[2], tuple)
  assert events[2][0] == "add"
  assert events[3] == "inside"
  assert isinstance(events[4], tuple)
  assert events[4][0] == "remove"
  assert events[2][1] is events[4][1]


def test_parent_cancel_tool_call_uses_parent_consume_callback(monkeypatch) -> None:
  consumed: list[asyncio.Task] = []

  async def stubborn_task() -> str:
    try:
      await asyncio.sleep(60)
      return "completed"
    except asyncio.CancelledError:
      await asyncio.sleep(0.02)
      return "late"

  async def run_cancel() -> None:
    task = asyncio.create_task(stubborn_task())
    await asyncio.sleep(0)
    await McpClientManager._cancel_mcp_tool_call(task, tool_name="slow", reason="test")
    assert await task == "late"
    await asyncio.sleep(0)

  monkeypatch.setattr(mcp_client_module, "_MCP_TOOL_CANCEL_GRACE_SECONDS", 0.001)
  monkeypatch.setattr(
    mcp_client_module,
    "_consume_mcp_tool_call_result",
    lambda task: consumed.append(task),
  )

  asyncio.run(run_cancel())

  assert len(consumed) == 1
  assert consumed[0].done() is True


def test_parent_read_claude_config_refuses_malformed_file(tmp_path: Path) -> None:
  config_path = tmp_path / "mcp.json"
  config_path.write_text("{not json", encoding="utf-8")
  manager = McpClientManager(config_path=config_path)

  with pytest.raises(McpConfigError, match="not valid JSON"):
    manager._read_claude_config()
  with pytest.raises(McpConfigError):
    manager._configured_server_configs()
  assert config_path.read_text(encoding="utf-8") == "{not json"


def test_runtime_read_claude_config_refuses_every_non_config_document(tmp_path: Path) -> None:
  config_path = tmp_path / "mcp.json"
  load = __import__("json").load

  def read_config(path: Path | None):
    return read_claude_config(path, json_load=load, read_bytes=mcp_client_module.mcp_config_snapshot)

  assert read_config(None) == {}
  assert read_config(tmp_path / "absent.json") == {}

  for stored in ("[]", '"text"', "null", '{"mcpServers": []}', '{"mcpServers": null}', "", "{"):
    mcp_client_module.reset_mcp_config_snapshots()
    config_path.write_text(stored, encoding="utf-8")
    with pytest.raises(McpConfigError):
      read_config(config_path)
  config_path.write_bytes(b"\xff\xfe")
  mcp_client_module.reset_mcp_config_snapshots()
  with pytest.raises(McpConfigError):
    read_config(config_path)

  config_path.write_text('{"mcpServers": {}}', encoding="utf-8")
  mcp_client_module.reset_mcp_config_snapshots()
  assert read_config(config_path) == {"mcpServers": {}}
  config_path.write_text("{}", encoding="utf-8")
  mcp_client_module.reset_mcp_config_snapshots()
  assert read_config(config_path) == {}
