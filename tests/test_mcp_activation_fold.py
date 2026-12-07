"""The activation fold and its derivations (T3-I12 / D-B7-1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
GATEWAY_DIR = Path(__file__).resolve().parents[1]
if str(GATEWAY_DIR) not in sys.path:
  sys.path.insert(0, str(GATEWAY_DIR))

from agent_gateway.mcp_activation import (
  LoadRecord,
  McpActivationError,
  McpActivationFold,
)
from agent_gateway.tool_definition import OriginatedToolDefinition  # noqa: E402


SERVER_CATALOG = {
  "portfolio-reads-mcp": {"tools": ["get_positions", "get_returns"]},
  "market-data-mcp": {"tools": ["screen_stocks", "compare_peers"]},
}


class _Profile:
  def __init__(
    self,
    *,
    core_mcp_tools=None,
    mcp_tool_ceilings=None,
    unscoped_active_mcp_servers=frozenset(),
    denied_mcp_servers=frozenset(),
  ) -> None:
    self.core_mcp_tools = core_mcp_tools or {}
    self.mcp_tool_ceilings = mcp_tool_ceilings or {}
    self.unscoped_active_mcp_servers = unscoped_active_mcp_servers
    self.denied_mcp_servers = denied_mcp_servers




def test_fold_is_append_only_and_orders_its_records() -> None:
  fold = McpActivationFold()
  first = fold.record("market-data-mcp", tools=["screen_stocks"], source="load_tools", definitions=())
  second = fold.record("market-data-mcp", tools=["compare_peers"], source="load_tools", definitions=())

  assert fold.records == (first, second)
  assert fold.activated_servers == frozenset({"market-data-mcp"})
  assert fold.granted_tools("market-data-mcp") == frozenset(
    {"screen_stocks", "compare_peers"}
  )
  assert not hasattr(fold, "remove")
  assert not hasattr(fold, "difference_update")


def test_fold_rejects_an_empty_server_id() -> None:
  with pytest.raises(McpActivationError):
    McpActivationFold().record(
      "   ", tools=["screen_stocks"], source="load_tools", definitions=(),
    )


def test_local_loads_and_unloads_fold_in_order_beside_server_loads() -> None:
  fold = McpActivationFold()
  fold.load_local("fms-report", tools={"fms_report_a", "fms_report_b"}, source="load_tools", definitions=())
  fold.record("market-data-mcp", tools=["screen_stocks"], source="load_tools", definitions=())
  fold.unload_local("fms-report", tools={"fms_report_a", "not_loaded"}, source="load_tools")
  assert fold.load_local("fms-report", tools={"fms_report_b"}, source="load_tools", definitions=()) is None
  assert fold.unload_local("fms-report", tools={"not_loaded"}, source="load_tools") is None

  assert [(record.action, record.group_kind, record.tools) for record in fold.records] == [
    ("load", "local_pack", frozenset({"fms_report_a", "fms_report_b"})),
    ("load", "mcp_server", frozenset({"screen_stocks"})),
    ("unload", "local_pack", frozenset({"fms_report_a"})),
  ]
  assert fold.loaded_local_tools == frozenset({"fms_report_b"})
  assert fold.activated_servers == frozenset({"market-data-mcp"})
  assert fold.granted_tool_names == frozenset({"screen_stocks"})


def test_a_load_record_round_trips_through_json_with_its_definitions() -> None:
  fold = McpActivationFold()
  server_load = fold.record(
    "market-data-mcp",
    tools=["screen_stocks"],
    source="run_agent",
    definitions=[
      OriginatedToolDefinition(
        definition={
          "name": "screen_stocks",
          "description": "Screen stocks.",
          "input_schema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1.5}},
            "required": ["limit"],
          },
        },
        origin="mcp",
        server_id="market-data-mcp",
      ),
      OriginatedToolDefinition(
        definition={"name": "compare_peers", "input_schema": {"type": "object"}},
        origin="mcp",
        server_id="market-data-mcp",
      ),
    ],
  )
  pack_load = fold.load_local(
    "fms-report",
    tools={"fms_report_a"},
    source="invoke_skill",
    definitions=[{"name": "fms_report_a", "description": "A.", "input_schema": {"type": "object"}}],
  )
  unload = fold.unload_local("fms-report", tools={"fms_report_a"}, source="load_tools")
  assert pack_load is not None and unload is not None
  # The record keeps the definitions of the tools it grants, nothing more.
  assert set(server_load.definitions) == {"screen_stocks"}

  for record in (server_load, pack_load, unload):
    stored = json.loads(json.dumps(record.to_json()))
    assert LoadRecord.from_json(stored) == record
    assert LoadRecord.from_json(stored).to_json() == stored
  assert McpActivationFold(
    LoadRecord.from_json(json.loads(json.dumps(record.to_json()))) for record in fold.records
  ) == fold


def test_whole_server_activation_is_distinct_from_a_scoped_one() -> None:
  fold = McpActivationFold()
  fold.record("market-data-mcp", tools=None, source="run_agent", definitions=())

  assert fold.whole_servers == frozenset({"market-data-mcp"})
  assert fold.granted_tools("market-data-mcp") == frozenset()


def _market_data_definitions() -> list[OriginatedToolDefinition]:
  return [
    OriginatedToolDefinition(
      definition={"name": name, "input_schema": {"type": "object"}},
      origin="mcp",
      server_id="market-data-mcp",
    )
    for name in ("screen_stocks", "compare_peers")
  ]


@pytest.mark.parametrize("tools", [None, ["screen_stocks"]])
def test_a_whole_server_load_keeps_every_definition_it_read_and_replays_with_them(tools) -> None:
  # run_agent's activation passes whole_server=True together with the tools it
  # names; the record must still be a whole-server record with every definition.
  fold = McpActivationFold()
  record = fold.record(
    "market-data-mcp",
    tools=tools,
    whole_server=True,
    source="run_agent",
    definitions=_market_data_definitions(),
  )

  assert record.whole_server
  assert set(record.definitions) == {"screen_stocks", "compare_peers"}
  replayed = LoadRecord.from_json(json.loads(json.dumps(record.to_json())))
  assert set(replayed.definitions) == {"screen_stocks", "compare_peers"}
  assert fold.covers("market-data-mcp", tools=tools, whole_server=True)


def _sinked_fold(seed=()):
  fold = McpActivationFold(seed)
  seen: list[LoadRecord] = []

  def sink(_party_key: str, record: LoadRecord) -> None:
    seen.append(record)

  fold.bind_sink(sink)
  return fold, seen


def test_the_sink_sees_exactly_the_committed_records_in_order() -> None:
  replayed = McpActivationFold()
  replayed.load_local("pack", tools={"a"}, source="load_tools", definitions=())
  fold, seen = _sinked_fold(replayed.records)
  # The replay is the fold's state and is never reported again.
  assert seen == []

  outside = fold.load_local("pack", tools={"b"}, source="load_tools", definitions=())
  mark = fold.open_stage()
  fold.record("market-data-mcp", tools=["screen_stocks"], source="load_tools", definitions=())
  fold.load_local("pack", tools={"c"}, source="load_tools", definitions=())
  # Appends inside a stage are not reported; taking them back closes the stage.
  assert seen == [outside]
  staged = fold.take_since(mark)
  assert len(staged) == 2 and fold.records == (*replayed.records, outside)

  fold.commit(staged)
  assert seen == [outside, *staged]
  assert fold.records == (*replayed.records, outside, *staged)

  # A stage taken back and never committed reports nothing.
  mark = fold.open_stage()
  fold.load_local("pack", tools={"d"}, source="load_tools", definitions=())
  fold.take_since(mark)
  assert seen == [outside, *staged]


def test_a_raising_sink_refuses_the_load_and_stops_a_commit_at_that_record() -> None:
  fold = McpActivationFold()
  refused = {"b"}

  def sink(_party_key: str, record: LoadRecord) -> None:
    if record.tools & refused:
      raise RuntimeError("tool_load_not_recorded")

  fold.bind_sink(sink)
  with pytest.raises(RuntimeError):
    fold.load_local("pack", tools={"b"}, source="load_tools", definitions=())
  assert fold.records == ()

  mark = fold.open_stage()
  fold.load_local("pack", tools={"a"}, source="load_tools", definitions=())
  fold.load_local("pack", tools={"b"}, source="load_tools", definitions=())
  fold.load_local("pack", tools={"c"}, source="load_tools", definitions=())
  staged = fold.take_since(mark)
  with pytest.raises(RuntimeError):
    fold.commit(staged)
  assert fold.records == staged[:1]


def test_the_sink_binds_once_and_a_stage_opens_once() -> None:
  fold, _ = _sinked_fold()
  with pytest.raises(McpActivationError):
    fold.bind_sink(lambda _party_key, record: None)
  fold.open_stage()
  with pytest.raises(McpActivationError):
    fold.open_stage()
  with pytest.raises(McpActivationError):
    fold.commit(())


def test_party_folds_forward_to_one_sink_without_sharing_state_or_stages() -> None:
  root = McpActivationFold()
  seen: list[tuple[str, LoadRecord]] = []
  root.bind_sink(lambda key, record: seen.append((key, record)))
  child = root.for_party("child")
  sibling = root.for_party("sibling")
  mark = child.open_stage()
  child.load_local("pack", tools={"child_tool"}, source="load_tools", definitions=())
  root.load_local("pack", tools={"root_tool"}, source="load_tools", definitions=())
  sibling.load_local("pack", tools={"sibling_tool"}, source="load_tools", definitions=())
  assert [key for key, _ in seen] == ["root", "sibling"]
  staged = child.take_since(mark)
  child.commit(staged)
  assert [key for key, _ in seen] == ["root", "sibling", "child"]
  assert root.loaded_local_tools == {"root_tool"}
  assert child.loaded_local_tools == {"child_tool"}
  assert sibling.loaded_local_tools == {"sibling_tool"}
  assert all("party_key" not in record.to_json() for _, record in seen)

  fork = child.for_party("fork", records=child.records)
  child.unload_local("pack", tools={"child_tool"}, source="load_tools")
  assert fork.loaded_local_tools == {"child_tool"}
  assert child.loaded_local_tools == set()
  fork.load_local("pack", tools={"fork_tool"}, source="load_tools", definitions=())
  assert seen[-1][0] == "fork"
  assert child.loaded_local_tools == set()


@pytest.mark.parametrize("party_key", ["", "x" * 257, None, 1])
def test_party_keys_refuse_outside_the_d7_contract(party_key) -> None:
  fold = McpActivationFold()
  with pytest.raises(McpActivationError):
    fold.bind_sink(lambda _key, _record: None, party_key=party_key)
  with pytest.raises(McpActivationError):
    fold.for_party(party_key)
