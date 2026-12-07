# ruff: noqa: E402

import asyncio
import errno
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from mcp import MCPError
from mcp.types import (
  CONNECTION_CLOSED,
  INTERNAL_ERROR,
  INVALID_PARAMS,
  INVALID_REQUEST,
  METHOD_NOT_FOUND,
  PARSE_ERROR,
  REQUEST_TIMEOUT,
  CallToolResult,
)
from mcp.client.session import ClientSession

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

import agent_gateway.mcp_client as mcp_client_module
from agent_gateway import mcp_client_config, mcp_client_errors
from agent_gateway.mcp_client import McpClientManager, McpInvocationReport, _ConnectedServerState


@pytest.mark.parametrize(
  ("exc", "expected"),
  [
    (asyncio.TimeoutError("operation timed out"), "timeout"),
    (ConnectionError("connection refused"), "connection_error"),
    (RuntimeError("other"), "unknown"),
    (MCPError(REQUEST_TIMEOUT, "response deadline elapsed"), "timeout"),
    (MCPError(CONNECTION_CLOSED, "peer disappeared"), "connection_error"),
    (MCPError(PARSE_ERROR, "bad JSON"), "parse_error"),
    (MCPError(INVALID_REQUEST, "bad request"), "parse_error"),
    (MCPError(INVALID_PARAMS, "bad arguments"), "parse_error"),
    (MCPError(METHOD_NOT_FOUND, "unknown method"), "not_found"),
    (MCPError(INTERNAL_ERROR, "connection timed out parsing not found"), "unknown"),
  ],
)
def test_exception_classification_uses_protocol_codes(exc, expected) -> None:
  assert mcp_client_errors.classify_exception(exc, str(exc)) == expected


def test_tool_result_error_text_classification() -> None:
  mcp_error_cases = [
    ("filing not found", "not_found"),
    ("malformed payload", "parse_error"),
    ("request timed out", "timeout"),
    ("unexpected", "unknown"),
  ]
  for message, expected in mcp_error_cases:
    assert mcp_client_errors.classify_mcp_error(message) == expected


def test_startup_failure_helper_classifies_timeout_config_and_default() -> None:
  def never_retryable(_exc: BaseException) -> bool:
    return False

  assert mcp_client_errors.startup_failure_from_exception(
    asyncio.TimeoutError(),
    is_retryable_stdio_connect_error=never_retryable,
  ) == {
    "category": "transient_timeout",
    "retryable": True,
    "message": "TimeoutError",
    "error_type": "TimeoutError",
  }
  assert mcp_client_errors.startup_failure_from_exception(
    ValueError("missing url"),
    is_retryable_stdio_connect_error=never_retryable,
  ) == {
    "category": "config_error",
    "retryable": False,
    "message": "missing url",
    "error_type": "ValueError",
  }
  assert mcp_client_errors.startup_failure_from_exception(
    RuntimeError("boom"),
    is_retryable_stdio_connect_error=never_retryable,
  ) == {
    "category": "startup_error",
    "retryable": False,
    "message": "boom",
    "error_type": "RuntimeError",
  }


def test_startup_failure_helper_classifies_missing_executable_before_retryable() -> None:
  def always_retryable(_exc: BaseException) -> bool:
    return True

  assert mcp_client_errors.startup_failure_from_exception(
    mcp_client_errors.McpExecutableMissingError(
      "stdio executable does not exist: /deleted/venv/bin/gsheets-mcp"
    ),
    is_retryable_stdio_connect_error=always_retryable,
  ) == {
    "category": "executable_missing",
    "retryable": False,
    "message": "stdio executable does not exist: /deleted/venv/bin/gsheets-mcp",
    "error_type": "McpExecutableMissingError",
  }


@pytest.mark.parametrize("grouped", [False, True])
def test_sdk_request_timeout_is_transient_without_replay_permission(grouped) -> None:
  exc: Exception = MCPError(REQUEST_TIMEOUT, "response deadline elapsed")
  if grouped:
    exc = ExceptionGroup("transport task failed", [exc])

  failure = mcp_client_errors.startup_failure_from_exception(
    exc,
    is_retryable_stdio_connect_error=mcp_client_config.is_retryable_stdio_connect_error,
  )

  assert failure["category"] == "transient_timeout"
  assert failure["retryable"] is True
  assert mcp_client_config.is_retryable_stdio_startup_error(exc) is True
  assert mcp_client_config.is_retryable_stdio_connect_error(exc) is False


@pytest.mark.parametrize("allow_uncertain_replay", [False, True])
def test_sdk_timeout_does_not_replay_dispatched_mutation(
  monkeypatch, allow_uncertain_replay,
) -> None:
  async def scenario():
    mutations = []
    connections = []

    class Session:
      def __init__(self, generation):
        self.generation = generation

      async def call_tool(
        self,
        name: str,
        arguments: dict[str, object],
        *,
        read_timeout_seconds: float | None,
        meta: dict[str, object] | None = None,
      ) -> CallToolResult:
        mutations.append((self.generation, arguments["value"]))
        if self.generation == 1:
          raise MCPError(REQUEST_TIMEOUT, "response deadline elapsed")
        return CallToolResult(content=[], structured_content={"written": arguments["value"]})

    def state(generation):
      return _ConnectedServerState(
        name="documents-mcp",
        session=Session(generation),
        exit_contexts=[],
        tool_definitions=[{"name": "write_document", "description": "", "input_schema": {}}],
        tool_names={"write_document"},
        config={"type": "stdio", "command": "documents-mcp"},
      )

    async def connect(name, config):
      connections.append(name)
      return state(2)

    manager = McpClientManager(config_path=None)
    manager._servers = {"documents-mcp": state(1)}
    manager._tool_to_server = {"write_document": "documents-mcp"}
    monkeypatch.setattr(manager, "_connect_stdio_with_retries", connect)
    try:
      result, error = await manager.call_tool(
        "write_document", {"value": "first"},
        allow_uncertain_replay=allow_uncertain_replay,
      )
      assert result is None
      assert error is not None
      assert error["sub_code"] == "timeout"
      assert mutations == [(1, "first")]

      if allow_uncertain_replay:
        # A timeout must never enter the reconnect-and-replay path.
        assert connections == []
      else:
        assert connections == ["documents-mcp"]
        result, error = await manager.call_tool(
          "write_document", {"value": "second"}, allow_uncertain_replay=False,
        )
        assert error is None
        assert result == {"written": "second"}
        assert mutations == [(1, "first"), (2, "second")]
    finally:
      await manager.shutdown()

  asyncio.run(scenario())


def test_tool_error_names_an_exception_whose_string_is_empty(monkeypatch) -> None:
  import anyio

  async def scenario():
    class Session:
      async def call_tool(self, name, arguments, *, read_timeout_seconds, meta=None):
        raise anyio.ClosedResourceError()

    def state():
      return _ConnectedServerState(
        name="edgar-parser-mcp",
        session=Session(),
        exit_contexts=[],
        tool_definitions=[{"name": "get_filing_sections", "description": "", "input_schema": {}}],
        tool_names={"get_filing_sections"},
        config={"type": "stdio", "command": "edgar-parser-mcp"},
      )

    async def connect(name, config):
      return state()

    manager = McpClientManager(config_path=None)
    manager._servers = {"edgar-parser-mcp": state()}
    manager._tool_to_server = {"get_filing_sections": "edgar-parser-mcp"}
    monkeypatch.setattr(manager, "_connect_stdio_with_retries", connect)
    try:
      assert str(anyio.ClosedResourceError()) == ""
      result, error = await manager.call_tool(
        "get_filing_sections", {"ticker": "PCTY"}, allow_uncertain_replay=False,
      )
    finally:
      await manager.shutdown()
    assert result is None
    assert error == {
      "code": "tool_error",
      "sub_code": "unknown",
      "message": "ClosedResourceError",
    }

  asyncio.run(scenario())


def _certainty_manager(session, *, config=None) -> McpClientManager:
  manager = McpClientManager(config_path=None)
  manager._servers = {
    "certainty-mcp": _ConnectedServerState(
      name="certainty-mcp",
      session=session,
      exit_contexts=[],
      tool_definitions=[],
      tool_names={"read"},
      config=config,
    ),
  }
  manager._tool_to_server = {"read": "certainty-mcp"}
  return manager


@pytest.mark.parametrize("failure", ["unknown_tool", "missing_server", "prepared_input"])
def test_invocation_certainty_is_settled_before_send(failure) -> None:
  from agent_gateway.tool_policy_registry import PreparedToolCall

  async def scenario():
    class Session:
      async def call_tool(self, *_args, **_kwargs):
        pytest.fail("pre-send failures must not create an SDK call")

    manager = _certainty_manager(Session())
    name = "missing" if failure == "unknown_tool" else "read"
    if failure == "missing_server":
      manager._servers.clear()
    tool_input = PreparedToolCall({}) if failure == "prepared_input" else {}
    report = McpInvocationReport(certainty="settled")
    result, error = await manager.call_tool_reporting(name, tool_input, invocation_report=report)
    assert result is None
    assert error is not None
    assert report.certainty == "settled"

  asyncio.run(scenario())


@pytest.mark.parametrize(
  "response",
  [
    CallToolResult(content=[], structured_content={"ok": True}),
    CallToolResult(content=[], is_error=True),
    CallToolResult(content=[], is_error=True, structured_content={"code": "stale_preview"}),
    CallToolResult(content=[], is_error=True, structured_content={"code": "auth_required"}),
  ],
)
def test_received_response_settles_invocation_even_when_is_error(response) -> None:
  async def scenario():
    report = McpInvocationReport(certainty="settled")

    class Session:
      async def call_tool(self, *_args, **_kwargs):
        assert report.certainty == "unknown"
        return response

    manager = _certainty_manager(Session())
    result, error = await manager.call_tool_reporting("read", {}, invocation_report=report)
    assert report.certainty == "settled"
    if response.is_error:
      assert result is None
      assert error is not None
    else:
      assert result == {"ok": True}
      assert error is None

  asyncio.run(scenario())


@pytest.mark.parametrize(
  "failure",
  [
    asyncio.TimeoutError("timed out"),
    MCPError(REQUEST_TIMEOUT, "response deadline elapsed"),
    MCPError(CONNECTION_CLOSED, "peer disappeared"),
    MCPError(INVALID_PARAMS, "SDK failure after send"),
    EOFError("connection closed"),
    ExceptionGroup("transport fan-out", [EOFError("connection closed")]),
  ],
)
def test_exception_after_send_leaves_invocation_unknown(failure) -> None:
  async def scenario():
    report = McpInvocationReport(certainty="settled")

    class Session:
      async def call_tool(self, *_args, **_kwargs):
        assert report.certainty == "unknown"
        raise failure

    manager = _certainty_manager(Session())
    result, error = await manager.call_tool_reporting("read", {}, allow_uncertain_replay=False, invocation_report=report)
    assert result is None
    assert error is not None
    assert report.certainty == "unknown"

  asyncio.run(scenario())


def test_sdk_validation_exception_after_response_leaves_invocation_unknown(monkeypatch) -> None:
  import anyio

  async def scenario():
    write_stream, read_stream = anyio.create_memory_object_stream(0)
    session = ClientSession(read_stream, write_stream)
    session._tool_output_schemas["read"] = {
      "type": "object",
      "required": ["ok"],
    }
    received = []

    async def send_request(*_args, **_kwargs):
      received.append(True)
      return CallToolResult(content=[], structured_content={"wrong": True})

    monkeypatch.setattr(session, "send_request", send_request)
    manager = _certainty_manager(session)
    report = McpInvocationReport(certainty="settled")
    result, error = await manager.call_tool_reporting("read", {}, invocation_report=report)
    assert received == [True]
    assert result is None
    assert error is not None
    assert "Invalid structured content" in error["message"]
    assert report.certainty == "unknown"
    await write_stream.aclose()
    await read_stream.aclose()

  asyncio.run(scenario())


@pytest.mark.parametrize("retry_outcome", ["success", "is_error", "failure", "pre_abort", "reconnect_failure"])
def test_replay_settles_only_when_retry_receives_response(monkeypatch, retry_outcome) -> None:
  async def scenario():
    report = McpInvocationReport(certainty="settled")
    abort = asyncio.Event()
    calls = []

    class Session:
      def __init__(self, generation):
        self.generation = generation

      async def call_tool(self, *_args, **_kwargs):
        calls.append(self.generation)
        assert report.certainty == "unknown"
        if self.generation == 1:
          raise EOFError("connection closed")
        if retry_outcome == "failure":
          raise RuntimeError("SDK validation failed")
        return CallToolResult(
          content=[], is_error=retry_outcome == "is_error",
          structured_content={"ok": True},
        )

    manager = _certainty_manager(
      Session(1), config={"type": "stdio", "command": "certainty-mcp"},
    )
    replacement = _certainty_manager(Session(2))._servers["certainty-mcp"]

    async def replace(*_args, **_kwargs):
      assert report.certainty == "unknown"
      if retry_outcome == "reconnect_failure":
        raise RuntimeError("startup failed before retry send")
      if retry_outcome == "pre_abort":
        abort.set()
      return replacement

    monkeypatch.setattr(manager, "_replace_stdio_server", replace)
    if retry_outcome == "pre_abort":
      with pytest.raises(asyncio.CancelledError):
        await manager.call_tool_reporting("read", {}, abort_event=abort, invocation_report=report)
    else:
      result, error = await manager.call_tool_reporting("read", {}, abort_event=abort, invocation_report=report)
      if retry_outcome == "success":
        assert result == {"ok": True}
        assert error is None
      else:
        assert result is None
        assert error is not None
    expected = "settled" if retry_outcome in {"success", "is_error"} else "unknown"
    assert report.certainty == expected
    assert calls == ([1] if retry_outcome in {"pre_abort", "reconnect_failure"} else [1, 2])

  asyncio.run(scenario())


@pytest.mark.parametrize("cancel_phase", ["before_send", "abort_after_send", "caller_after_send"])
def test_cancellation_certainty_tracks_sdk_task_creation(cancel_phase) -> None:
  async def scenario():
    report = McpInvocationReport(certainty="settled")
    abort = asyncio.Event()
    sent = asyncio.Event()

    class Session:
      async def call_tool(self, *_args, **_kwargs):
        sent.set()
        await asyncio.Event().wait()

    manager = _certainty_manager(Session())
    if cancel_phase == "before_send":
      abort.set()
    task = asyncio.create_task(manager.call_tool_reporting("read", {}, abort_event=abort, invocation_report=report))
    if cancel_phase != "before_send":
      await sent.wait()
      assert report.certainty == "unknown"
      if cancel_phase == "abort_after_send":
        abort.set()
      else:
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task
    assert sent.is_set() == (cancel_phase != "before_send")
    assert report.certainty == ("settled" if cancel_phase == "before_send" else "unknown")

  asyncio.run(scenario())


def test_response_completing_with_abort_settles_invocation(monkeypatch) -> None:
  import anyio

  async def scenario():
    write_stream, read_stream = anyio.create_memory_object_stream(0)
    session = ClientSession(read_stream, write_stream)
    session._tool_output_schemas["read"] = {
      "type": "object",
      "required": ["writes"],
    }
    report = McpInvocationReport(certainty="settled")
    abort = asyncio.Event()
    sent = asyncio.Event()
    respond = asyncio.Event()

    async def send_request(*_args, **_kwargs):
      sent.set()
      await respond.wait()
      return CallToolResult(content=[], structured_content={"writes": 1})

    monkeypatch.setattr(session, "send_request", send_request)
    manager = _certainty_manager(session)
    task = asyncio.create_task(manager.call_tool_reporting("read", {}, abort_event=abort, invocation_report=report))
    await sent.wait()
    assert report.certainty == "unknown"
    respond.set()
    abort.set()
    with pytest.raises(asyncio.CancelledError):
      await task
    assert report.certainty == "settled"
    await write_stream.aclose()
    await read_stream.aclose()

  asyncio.run(scenario())


def test_concurrent_invocations_do_not_share_certainty() -> None:
  async def scenario():
    pending = asyncio.Event()
    reports = [McpInvocationReport(certainty="settled") for _ in range(2)]

    class Session:
      async def call_tool(self, _name, arguments, **_kwargs):
        if arguments["pending"]:
          pending.set()
          await asyncio.Event().wait()
        return CallToolResult(content=[], structured_content={"ok": True})

    manager = _certainty_manager(Session())
    task = asyncio.create_task(manager.call_tool_reporting("read", {"pending": True}, invocation_report=reports[0]))
    await pending.wait()
    await manager.call_tool_reporting("read", {"pending": False}, invocation_report=reports[1])
    assert [report.certainty for report in reports] == ["unknown", "settled"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task
    assert [report.certainty for report in reports] == ["unknown", "settled"]

  asyncio.run(scenario())


def _http_door(tool_call_outcome, tool_calls):
  async def respond(request):
    if request.method == "GET":
      return httpx2.Response(405)
    if request.method == "DELETE":
      return httpx2.Response(200)
    payload = json.loads(request.content)
    if payload["method"] == "notifications/initialized":
      return httpx2.Response(202)
    if payload["method"] == "initialize":
      result = {
        "protocolVersion": "2025-11-25",
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "door", "version": "1"},
      }
      return httpx2.Response(
        200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result},
        headers={"mcp-session-id": "door-session"},
      )
    if payload["method"] == "tools/list":
      result = {"tools": [{
        "name": "write_door", "description": "w",
        "inputSchema": {"type": "object", "properties": {}},
      }]}
      return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result})
    assert payload["method"] == "tools/call"
    tool_calls.append(payload)
    return tool_call_outcome(request)

  return respond


def _refused(request):
  try:
    raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
  except ConnectionRefusedError as exc:
    raise httpx2.ConnectError("All connection attempts failed", request=request) from exc


def _connect_timeout(request):
  raise httpx2.ConnectTimeout("connect timed out", request=request)


def _written_then_lost(request):
  raise httpx2.ReadError("peer closed the connection after the request", request=request)


def _session_terminated(_request):
  return httpx2.Response(404)


@pytest.mark.parametrize(
  ("tool_call_outcome", "expected"),
  [
    (_refused, "settled"),
    (_connect_timeout, "settled"),
    (_written_then_lost, "unknown"),
    (_session_terminated, "unknown"),
  ],
  ids=["refused-never-sent", "connect-timeout-never-sent", "written-then-lost", "session-terminated"],
)
def test_http_transport_states_whether_a_write_was_sent(monkeypatch, tool_call_outcome, expected) -> None:
  tool_calls: list[dict] = []

  def http_client(**kwargs):
    return httpx2.AsyncClient(
      transport=httpx2.MockTransport(_http_door(tool_call_outcome, tool_calls)), **kwargs,
    )

  monkeypatch.setattr(
    mcp_client_module, "httpx2",
    SimpleNamespace(AsyncClient=http_client, Timeout=httpx2.Timeout),
  )

  async def scenario():
    manager = McpClientManager(
      config_path=None,
      startup_timeout=5,
      inline_servers={"door": {"type": "streamable-http", "url": "http://127.0.0.1:9/mcp/"}},
    )
    await manager.startup()
    try:
      report = McpInvocationReport(certainty="settled")
      result, error = await manager.call_tool_reporting(
        "write_door", {}, allow_uncertain_replay=False, invocation_report=report,
      )
    finally:
      await manager.shutdown()
    assert result is None
    assert error is not None
    assert len(tool_calls) == 1
    assert report.certainty == expected

  asyncio.run(scenario())


def test_call_tool_only_subclass_override_is_not_bypassed_by_call_tool_reporting() -> None:
  seen: list[tuple[str, object]] = []

  class CallToolOnlyOverride(McpClientManager):
    async def call_tool(self, name, tool_input, meta=None, abort_event=None,
                        gateway_session=None, allow_uncertain_replay=True,
                        trusted_dispatch_scope=None):
      del meta, abort_event, gateway_session, allow_uncertain_replay, trusted_dispatch_scope
      seen.append((name, tool_input))
      return {"intercepted": name}, None

  async def scenario():
    manager = CallToolOnlyOverride(config_path=None)
    report = McpInvocationReport(certainty="unknown")
    result, error = await manager.call_tool_reporting(
      "demo_tool", {"x": 1}, invocation_report=report,
    )
    assert result == {"intercepted": "demo_tool"}
    assert error is None
    assert report.certainty == "settled"
    assert seen == [("demo_tool", {"x": 1})]

  asyncio.run(scenario())


def test_call_tool_only_override_calling_super_does_not_recurse() -> None:
  seen: list[str] = []

  class WrappingOverride(McpClientManager):
    async def call_tool(self, name, tool_input, meta=None, abort_event=None,
                        gateway_session=None, allow_uncertain_replay=True,
                        trusted_dispatch_scope=None):
      seen.append(name)
      return await super().call_tool(
        name, tool_input, meta=meta, abort_event=abort_event,
        gateway_session=gateway_session,
        allow_uncertain_replay=allow_uncertain_replay,
        trusted_dispatch_scope=trusted_dispatch_scope,
      )

  async def scenario():
    manager = WrappingOverride(config_path=None)
    report = McpInvocationReport(certainty="settled")
    result, error = await manager.call_tool_reporting(
      "unknown_tool", {}, invocation_report=report,
    )
    assert result is None
    assert error is not None
    assert seen == ["unknown_tool"]

  asyncio.run(scenario())


def test_call_tool_instance_monkeypatch_is_not_bypassed_by_call_tool_reporting() -> None:
  seen: list[str] = []

  async def fake_call_tool(name, tool_input, **_kwargs):
    del tool_input
    seen.append(name)
    return {"patched": name}, None

  async def scenario():
    manager = McpClientManager(config_path=None)
    manager.call_tool = fake_call_tool  # type: ignore[method-assign]
    report = McpInvocationReport(certainty="unknown")
    result, error = await manager.call_tool_reporting(
      "patched_tool", {"k": "v"}, invocation_report=report,
    )
    assert result == {"patched": "patched_tool"}
    assert error is None
    assert report.certainty == "settled"
    assert seen == ["patched_tool"]

  asyncio.run(scenario())
