"""A streamable-HTTP tool result reaches the model only while its SSE event fits the client's bound.

The MCP SDK reads a POST's SSE response with httpx2's ``EventSource``, whose
default ``max_event_size`` is 1 MiB; an event past it raises ``SSEError``, which
the SDK logs at debug and answers as ``SSE stream ended without a response``.
The server has finished and written its response by then, so a write has
already happened. The gateway raises that debug record to one WARNING line, so
the cause reaches its log. Live case (:8010, 2026-11-17):
``capture_model_source`` for ETN 0001551182-26-000007 on Risk's stateless
``portfolio-producers-mcp`` answered a gap whose one note embedded the strict
decoder's whole validation error, 5148 ``extra_forbidden`` lines for edgar's
new ``printed`` field (a 1.16 MB note, a 2.37 MB event); the model was told the
capture failed.
"""

import asyncio
import inspect
import logging
import socket
import sys

import httpx2
import pytest

from agent_gateway.mcp_client import McpClientManager
from test_mcp_client_connections import _identity_policy_registry, _registered_catalog


ACCESSION = "0001551182-26-000007"
# Occurrence cells in ETN's FY2025 10-K occurrence response, each carrying the
# field the run's decoder forbade.
CELLS = 5148
# The bound the SDK reads every POST's SSE response under: it builds
# ``EventSource(response)`` with the default.
EVENT_BOUND = inspect.signature(httpx2.EventSource).parameters["max_event_size"].default

# Risk's shape: a FastMCP server mounted stateless (mcp_user_endpoint.py
# ``http_app(stateless_http=True)``) whose sync tool returns the gateway's
# capture wire unchanged. The tool answers the capture door's gap wire; its
# note is ``_occurrence_shape_gap``'s text over a real strict-model error. An
# ASGI wrapper records the largest SSE event the server wrote.
_PRODUCER_SERVER = """
import json
import sys
from pathlib import Path

import uvicorn
from fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, ValidationError

ACCESSION = sys.argv[3]
CELLS = int(sys.argv[4])


class Cell(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    occurrence_kind: str


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    occurrences: tuple[Cell, ...]


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    results: tuple[Result, ...]


def shape_note() -> str:
    cell = {"occurrence_kind": "filing_presentation_cell", "printed": None}
    try:
        Envelope.model_validate_json(json.dumps({"results": [{"occurrences": [cell] * CELLS}]}))
    except ValidationError as exc:
        if sys.argv[2] == "whole":
            detail = f"invalid filing_facts.v1 response: {exc}"
        else:
            first = exc.errors()[0]
            detail = (
                f"invalid filing_facts.v1 response: {exc.error_count()} validation errors; "
                f"first {'.'.join(map(str, first['loc']))}: {first['msg']}"
            )
        return f"edgar_updater filing-facts response for {ACCESSION} is not a strict occurrence set: {detail}"
    raise AssertionError("the cells must fail the strict model")


mcp = FastMCP("producers")


@mcp.tool()
def capture_model_source(research_file_id: int, kind: str, selector: dict | None = None) -> dict:
    with Path("writes").open("a") as stream:
        stream.write("x\\n")
    return {
        "schema_version": "capture_model_source.v1",
        "research_file_id": research_file_id,
        "runtime_corpus_id": f"etn_annual_rf{research_file_id}",
        "ticker": "ETN",
        "kind": kind,
        "capture_id": None,
        "provider": "edgar_updater",
        "request_sha256": "0" * 64,
        "reused": False,
        "retrieved_at": None,
        "as_of": None,
        "captures": [],
        "absent": [{"code": "occurrence_shape_incomplete", "key": ACCESSION}],
        "read": [f"POST /api/filing/facts/query {ACCESSION}"],
        "produced": {"files": 0, "absences": 1},
        "wall_seconds": 3.012,
        "notes": [shape_note()],
        "findings": [],
        "next_call": None,
    }


inner = mcp.http_app(path="/mcp", stateless_http=True)


async def app(scope, receive, send):
    if scope["type"] != "http" or scope["method"] != "POST":
        await inner(scope, receive, send)
        return

    async def recording(message):
        # sse_starlette writes each event as one body message; the result's is
        # recorded before it leaves, so the size is known however the client ends.
        if message["type"] == "http.response.body" and b"structuredContent" in message.get("body", b""):
            Path("event_bytes").write_text(str(len(message["body"])))
        await send(message)

    await inner(scope, receive, recording)


uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
"""


async def _producer_server(tmp_path, note: str):
  with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
  script = tmp_path / "producer_server.py"
  script.write_text(_PRODUCER_SERVER)
  process = await asyncio.create_subprocess_exec(
    sys.executable, str(script), str(port), note, ACCESSION, str(CELLS), cwd=str(tmp_path),
    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
  )
  async with asyncio.timeout(30):
    while True:
      try:
        _reader, writer = await asyncio.open_connection("127.0.0.1", port)
      except OSError:
        await asyncio.sleep(0.05)
        continue
      writer.close()
      return process, port


@pytest.mark.parametrize(
  ("note", "delivered"),
  [("bounded", True), ("whole", False)],
  ids=["bounded-note-delivered", "whole-validation-error-dropped"],
)
def test_capture_result_reaches_the_model_only_inside_the_sse_event_bound(tmp_path, caplog, note, delivered):
  async def scenario():
    process, port = await _producer_server(tmp_path, note)
    manager = McpClientManager(
      config_path=None,
      inline_servers={"producers": {"type": "streamable-http", "url": f"http://127.0.0.1:{port}/mcp"}},
      tool_registration_catalog=_registered_catalog(
        "producers", {"capture_model_source": ("external_write", False)},
      ),
      tool_policy_implementations=_identity_policy_registry(),
      input_preparation_context_factory=lambda _descriptor, _scope: None,
      redaction_context_factory=lambda _descriptor: None,
    )
    try:
      await manager.startup()
      result, error = await manager.call_tool(
        "capture_model_source",
        {"kind": "filing_facts", "research_file_id": 1, "selector": {"accession": ACCESSION}},
      )
      event_bytes = int((tmp_path / "event_bytes").read_text())
      # The tool ran exactly once either way: a write is never replayed.
      assert len((tmp_path / "writes").read_text().split()) == 1
      if delivered:
        assert error is None
        assert result is not None
        assert event_bytes < EVENT_BOUND
        assert result["absent"] == [{"code": "occurrence_shape_incomplete", "key": ACCESSION}]
        assert f"{CELLS} validation errors" in result["notes"][0]
      else:
        # The server wrote its whole answer; the client discarded the event.
        assert event_bytes > EVENT_BOUND
        assert result is None
        assert error is not None
        assert error["sub_code"] == "connection_error"
        assert "SSE stream ended without a response" in error["message"]
      sdk_records = [record for record in caplog.records if record.name == "mcp.client.streamable_http"]
      causes = [
        record for record in sdk_records
        if record.getMessage().startswith("MCP response stream ended without a response")
      ]
      # The SDK's other debug records (whole payloads among them) stay below the log's floor.
      assert not any(record.getMessage().startswith("SSE message:") for record in sdk_records)
      if delivered:
        assert causes == []
      else:
        assert [record.levelno for record in causes] == [logging.WARNING]
        assert causes[0].getMessage() == (
          f"MCP response stream ended without a response from http://127.0.0.1:{port}/mcp: "
          f"SSEError: Server-sent event exceeded the {EVENT_BOUND} byte limit."
        )
    finally:
      await manager.shutdown()
      process.terminate()
      await process.wait()

  asyncio.run(scenario())
