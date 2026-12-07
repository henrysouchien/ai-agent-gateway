"""Replica confirmation on SDK and nested-cell success, plus database discovery."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_gateway import desk_save_wait
from agent_gateway.runtime_placement import placed_desk_root
from test_runner_tool_execution import _DeskReplica
from test_code_execution_kernel import _BoundDispatcher, _bound_reader
from test_sdk_runner_enforcement import _make_runner, _seed_tool_call


def test_a_save_waits_on_every_desk_database_and_the_gateway_databases(tmp_path: Path) -> None:
  env = {"USER_DATA_DIR": str(tmp_path), "HANK_USER_STORAGE_ID": "alice"}
  root = placed_desk_root(env)
  assert root is not None
  root.mkdir(parents=True)
  expected = {root / "research.db", root / "analyst_memory.db"}
  for path in expected:
    path.touch()
  # Stores no list names: the batch registry a job cancel writes and an FMS lineage store.
  for relative in ("workspace/batch_registry.db", "fms/effect-lineage.sqlite3"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"SQLite format 3\x00" + b"rows")
    expected.add(path)
  gateway = tmp_path / "gateway" / "desks" / "alice"
  gateway.mkdir(parents=True)
  for name in ("jobs.sqlite3", "autonomous-runs.sqlite3", "relay_requests.sqlite3"):
    path = gateway / name
    path.touch()
    expected.add(path)
  (root / "workspace" / "batch_registry.db-wal").write_bytes(b"SQLite format 3\x00")
  (root / "notes.txt").write_text("not a database")
  (root / "linked.db").symlink_to(root / "workspace" / "batch_registry.db")

  assert desk_save_wait.desk_save_databases(env) == tuple(sorted(expected))
  assert desk_save_wait.desk_save_databases({}) == ()


@pytest.mark.parametrize("unreadable", ["the database", "its directory"])
def test_an_unreadable_desk_database_answers_the_save_unconfirmed_never_confirmed_without_it(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unreadable: str,
) -> None:
  """Backstop on a2b8a1cbc7: a database the barrier cannot read, or one in a directory it cannot
  list, was dropped from the wait, so the save answered confirmed with no proof for it."""
  import os

  from agent_gateway.desk_durability import DeskNotDurable

  if os.geteuid() == 0:
    pytest.skip("root reads a file whatever its mode")
  env = {"USER_DATA_DIR": str(tmp_path), "HANK_USER_STORAGE_ID": "alice"}
  root = placed_desk_root(env)
  assert root is not None
  database = root / "workspace" / "batch_registry.db"
  database.parent.mkdir(parents=True)
  database.write_bytes(b"SQLite format 3\x00" + b"rows")
  asked: list[object] = []
  monkeypatch.setattr(desk_save_wait, "desk_replica_expected", lambda environ=None: True)
  monkeypatch.setattr(desk_save_wait, "require_desk_durable", lambda **kwargs: asked.append(kwargs))
  locked = database if unreadable == "the database" else database.parent
  mode = locked.stat().st_mode
  locked.chmod(0)
  try:
    with pytest.raises(DeskNotDurable, match="could not be read"):
      desk_save_wait.confirm_desk_saves(env)
  finally:
    locked.chmod(mode)
  assert asked == []


@pytest.mark.parametrize("refuse", [None, "replica unreachable"])
def test_sdk_mcp_save_waits_and_returns_refusal_to_model(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path, refuse: str | None,
) -> None:
  desk = _DeskReplica(monkeypatch, tmp_path, refuse=refuse)
  monkeypatch.setattr(desk_save_wait, "load_server_policy_module", lambda: SimpleNamespace(
    tool_save_waits_for_replica=lambda name: name == "idea_capture_manual",
  ))
  runner = _make_runner()
  name = "mcp__idea-workbench-mcp__idea_capture_manual"
  _seed_tool_call(runner, "save-1", name, {})
  result = asyncio.run(runner._post_tool_use_hook({
    "tool_name": name, "tool_input": {},
    "tool_response": {"content": [{"type": "text", "text": json.dumps({"status": "saved", "id": 7})}]},
  }, "save-1", None))

  assert len(desk.requests) == 1
  if refuse:
    assert json.loads(result["hookSpecificOutput"]["updatedMCPToolOutput"]) == {
      "status": "saved", "id": 7,
      "durability": "unconfirmed", "durability_reason": refuse,
    }
  else:
    assert "updatedMCPToolOutput" not in result.get("hookSpecificOutput", {})


@pytest.mark.parametrize("response", [
  {"status": "error", "message": "not saved"},
  {"ok": False, "error": "not saved"},
  {"isError": True, "content": [{"type": "text", "text": "not saved"}]},
])
def test_sdk_failed_save_does_not_confirm_replica(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path, response: dict[str, Any],
) -> None:
  desk = _DeskReplica(monkeypatch, tmp_path, refuse="replica unreachable")
  runner = _make_runner()
  name = "mcp__idea-workbench-mcp__idea_capture_manual"
  _seed_tool_call(runner, "save-1", name, {})
  asyncio.run(runner._post_tool_use_hook({
    "tool_name": name, "tool_input": {}, "tool_response": response,
  }, "save-1", None))
  assert desk.requests == []


@pytest.mark.parametrize(("payload", "error", "waits"), [
  ({"status": "saved", "id": 7}, None, True),
  ({"status": "error", "message": "not saved"}, None, False),
  (None, {"code": "invalid_input", "message": "not saved"}, False),
])
def test_nested_cell_save_returns_replica_confirmation(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
  payload: Any, error: Any, waits: bool,
) -> None:
  desk = _DeskReplica(monkeypatch, tmp_path, refuse="replica unreachable")
  monkeypatch.setattr(desk_save_wait, "load_server_policy_module", lambda: SimpleNamespace(
    tool_save_waits_for_replica=lambda name: name == "memory_write",
  ))

  async def scenario() -> dict[str, Any]:
    async def dispatch(*_args: Any, **_kwargs: Any) -> tuple[Any, Any]:
      return payload, error

    dispatcher = _BoundDispatcher(dispatch)
    reader, cell = _bound_reader(dispatcher)
    try:
      operation = "mcp__memory__memory_write"
      entry = cell._new_entry(operation)
      return await cell._dispatch_granted("tool_result", "cell-save", entry, dispatcher, operation, {})
    finally:
      await reader.aclose()

  reply = asyncio.run(scenario())
  assert len(desk.requests) == int(waits)
  if waits:
    assert reply["ok"] is True
    assert reply["result"] == {
      **payload, "durability": "unconfirmed", "durability_reason": "replica unreachable",
    }
  elif error is None:
    assert reply["result"] == payload
  else:
    assert reply["ok"] is False
