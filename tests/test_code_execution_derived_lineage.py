"""Derived observations travel through the real sticky kernel and bridge frames."""
import asyncio
import copy
import json
import math
import pickle
import statistics
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pydantic
import pytest


from test_code_execution_bridge import (
  FRED_SERIES, GET_FILINGS, _filings_extractor, _policy, _run_cell, _setup,
  _CaptureMcp, _DISPATCH_SEMANTICS, _bind, _numeric_setup, numeric_series,
  cleanup_code_execution,
)

from agent_gateway import tool_dispatch_declarations
from agent_gateway.code_execution import _bridge_client as client
from agent_gateway.code_execution._frame_codec import encode_frame
from agent_gateway.tool_dispatch_declarations import ToolDispatchSemantics
from agent_workflow_contracts.tool_registration import RegisteredToolIdentity, VersionedPolicyRef


class _SeriesMcp(_CaptureMcp):
  async def call_tool(self, name: str, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
    if name != FRED_SERIES:
      return await super().call_tool(name, tool_input, *args, **kwargs)
    self.calls.append((name, dict(tool_input)))
    series_id = tool_input["series_id"]
    return {
      "status": "success", "series_id": series_id,
      "observations": [{"date": "2025-01-01", "value": 100},
                       {"date": "2026-01-01", "value": 125}],
      "sources": [{
        "source_kind": "vendor", "provider": "fred", "endpoint": "fred_get_series",
        "key_fields": {"series_id": series_id},
        "source_url": f"https://fred.stlouisfed.org/series/{series_id}",
      }],
    }, None


@pytest.fixture
def series_policy(monkeypatch: pytest.MonkeyPatch, _policy: Any) -> None:
  monkeypatch.setitem(_DISPATCH_SEMANTICS, RegisteredToolIdentity(
    route_kind="mcp", logical_server_id="fred-mcp", logical_name="fred_get_series",
  ), ToolDispatchSemantics(
    idempotent=True,
    outcome_policy=VersionedPolicyRef(
      kind="outcome", policy_id="current-declared-status-equals", version="v1",
      parameters={"field": "status", "values": ("success",)},
    ),
    source_identity_policy=VersionedPolicyRef(
      kind="source_identity", policy_id="producer_vendor_sources", version="v1", parameters={},
    ),
  ))
  monkeypatch.setattr(tool_dispatch_declarations, "_CACHED_DECLARATIONS", None)


def test_retained_bridge_list_publishes_selected_derived_observation() -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193", limit=2)
        retained = filings["filings"]
        print(len(retained))
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      assert fetched["stdout"] == "2\n"
      result, error = await _run_cell(dispatcher, '''
        import json
        selected = hank.input(retained[0], "form")
        print(json.dumps(selected))
        hank.derive("selected_form", selected["value"], expression="filings[0].form", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      selected = json.loads(result["stdout"])
      assert selected["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
      assert selected["source_refs"] == fetched["nested_calls"][0]["source_refs"]
      assert selected["path"] == ["filings", 0, "form"]
      row, = result["derived"]
      assert row["name"] == "selected_form"
      assert row["value"] == "10-K"
      assert row["expression"] == "filings[0].form"
      assert row["status"] == "derived"
      operand, = row["inputs"]
      assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
      assert operand["path"] == ["filings", 0, "form"]
      assert operand["value"] == "10-K"
      assert operand["sources"] == fetched["sources"]
      assert row["findings"] == []
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


def test_literal_derive_publishes_unsourced_finding() -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup()
    try:
      result, error = await _run_cell(dispatcher, '''
        hank.derive("literal", 3, expression="1 + 2", inputs=[1, 2])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      row, = result["derived"]
      assert row["status"] == "derived" and row["value"] == 3
      assert [(item["code"], item["input"]) for item in row["findings"]] == [
        ("input_unsourced", 0), ("input_unsourced", 1),
      ]
      assert [(item["value"], item["sources"]) for item in row["inputs"]] == [(1, []), (2, [])]
      assert mcp.calls == []
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize("split_cells", [False, True])
def test_selected_inputs_match_in_one_or_two_sticky_cells(split_cells: bool) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    fetch = f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193", limit=2)
        unused = hank.call({FRED_SERIES!r}, series_id="UNRATE")
        retained = filings["filings"]
    '''
    derive = '''
        selected = hank.input(retained, 0)
        hank.derive("filing", selected["value"]["form"],
                    expression="filings[0].form", inputs=[selected])
    '''
    try:
      if split_cells:
        fetched, error = await _run_cell(dispatcher, fetch)
        assert error is None, error
        assert fetched["return_code"] == 0, fetched["stderr"]
        result, error = await _run_cell(dispatcher, derive)
      else:
        result, error = await _run_cell(dispatcher, fetch + derive)
        fetched = result
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      row, = result["derived"]
      assert (row["name"], row["value"], row["expression"], row["status"], row["findings"]) == (
        "filing", "10-K", "filings[0].form", "derived", [],
      )
      assert row["inputs"] == [{
        "nested_call_id": fetched["nested_calls"][0]["nested_call_id"],
        "path": ["filings", 0],
        "value": {"document_id": "edgar:0000320193-24-000123",
                  "accession": "0000320193-24-000123",
                  "accession_number": "0000320193-24-000123", "form": "10-K"},
        "sources": fetched["sources"],
      }]
      assert row["inputs"][0]["nested_call_id"] != fetched["nested_calls"][1]["nested_call_id"]
      assert all(source.get("produced_by_tool") != "fred_get_series"
                 for source in row["inputs"][0]["sources"])
      assert json.loads(json.dumps(row)) == row
      assert len(mcp.calls) == 2
      assert all(source.get("status") != "derived" for source in fetched["sources"])
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


def test_unissued_input_reference_is_a_finding_not_a_refusal() -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      result, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        selected = hank.input(filings["filings"], 0)
        literal = hank.input({{"value": 99}}, "value")
        hank.derive("mixed", 100, expression="selected + literal + 1",
                    inputs=[selected, literal, 1])
        forged = hank.input(filings, "ticker")
        forged["source_refs"] = ["src_never_issued"]
        hank.derive("unissued", 2, expression="x", inputs=[forged])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      mixed, unissued = result["derived"]
      assert mixed["status"] == unissued["status"] == "derived"
      assert [(item["code"], item["input"]) for item in mixed["findings"]] == [
        ("input_unsourced", 1), ("input_unsourced", 2),
      ]
      assert mixed["inputs"][0]["sources"] == result["sources"]
      assert [(item["value"], item["sources"]) for item in mixed["inputs"][1:]] == [(99, []), (1, [])]
      assert unissued["inputs"][0]["sources"] == []
      assert [item["code"] for item in unissued["findings"]] == ["input_unsourced"]
      assert len(result["sources"]) == len(result["nested_calls"][0]["source_refs"])
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize("split_cells", [False, True])
def test_growth_selects_exact_observations_and_excludes_unused_series(
  series_policy: None, split_cells: bool,
) -> None:
  async def run() -> None:
    session, bundle, _mcp, _dispatcher = _setup()
    mcp = _SeriesMcp(frame_reader=bundle.frame_reader)
    dispatcher = _bind(bundle, mcp)
    fetch = f'''
        cpi = hank.call({FRED_SERIES!r}, series_id="CPIAUCSL")
        unused = hank.call({FRED_SERIES!r}, series_id="UNRATE")
        observations = cpi["observations"]
        print(observations[-1]["value"] / observations[0]["value"] - 1)
    '''
    derive = '''
        latest = hank.input(observations, -1)
        prior = hank.input(observations, 0)
        hank.derive("growth", latest["value"]["value"] / prior["value"]["value"] - 1,
                    expression="observations[-1].value / observations[0].value - 1",
                    inputs=[latest, prior])
    '''
    try:
      if split_cells:
        fetched, error = await _run_cell(dispatcher, fetch)
        assert error is None, error
        assert fetched["return_code"] == 0, fetched["stderr"]
        result, error = await _run_cell(dispatcher, derive)
      else:
        result, error = await _run_cell(dispatcher, fetch + derive)
        fetched = result
      assert error is None, error
      assert fetched["stdout"] == "0.25\n"
      assert result["return_code"] == 0, result["stderr"]
      cpi_source, = [source for source in fetched["sources"]
                     if source.get("key_fields") == {"series_id": "CPIAUCSL"}]
      unused_source, = [source for source in fetched["sources"]
                        if source.get("key_fields") == {"series_id": "UNRATE"}]
      first, second = fetched["nested_calls"]
      assert first["source_refs"] and second["source_refs"]
      assert first["source_refs"] != second["source_refs"]
      row, = result["derived"]
      assert row["value"] == 0.25 and row["status"] == "derived" and row["findings"] == []
      assert row["expression"] == "observations[-1].value / observations[0].value - 1"
      assert row["inputs"] == [
        {"nested_call_id": first["nested_call_id"], "path": ["observations", 1],
         "value": {"date": "2026-01-01", "value": 125}, "sources": [cpi_source]},
        {"nested_call_id": first["nested_call_id"], "path": ["observations", 0],
         "value": {"date": "2025-01-01", "value": 100}, "sources": [cpi_source]},
      ]
      assert unused_source not in [source for operand in row["inputs"] for source in operand["sources"]]
      assert len(mcp.calls) == 2
      assert len(fetched["sources"]) == 2
      assert "derived" not in fetched or fetched is result
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


def test_carriers_preserve_child_identity_mutation_and_live_dict_views() -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      first, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        retained = filings["filings"]
        first_row = retained[0]
        items_view = filings.items()
        values_view = filings.values()
        assert retained is filings["filings"]
        assert first_row is retained[0]
        assert dict(items_view)["filings"] is retained
        assert next(value for value in values_view if isinstance(value, list)) is retained
        first_row["note"] = "ordinary mutation"
        assert filings["filings"][0]["note"] == "ordinary mutation"
        filings["added"] = "visible through views"
        assert ("added", "visible through views") in items_view
        assert "visible through views" in values_view
        assert len(items_view) == len(values_view) == len(filings)
        assert next(reversed(items_view)) == ("added", "visible through views")
        assert next(reversed(values_view)) == "visible through views"
      ''')
      assert error is None, error
      assert first["return_code"] == 0, first["stderr"]
      second, error = await _run_cell(dispatcher, '''
        assert retained is filings["filings"]
        assert first_row is retained[0]
        assert first_row["note"] == "ordinary mutation"
        del filings["added"]
        assert "visible through views" not in values_view
        assert all(key != "added" for key, value in items_view)
      ''')
      assert error is None, error
      assert second["return_code"] == 0, second["stderr"]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


def test_retained_slice_normalizes_bounds_and_selected_index() -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      first, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        retained = filings["filings"]
        window = retained[-2:]
        assert isinstance(window, list)
        assert window == retained
        assert window[0] is retained[0]
      ''')
      assert error is None, error
      assert first["return_code"] == 0, first["stderr"]
      result, error = await _run_cell(dispatcher, '''
        selected = hank.input(window, -1)
        hank.derive("last_form", selected["value"]["form"],
                    expression="filings[-2:][-1].form", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      row, = result["derived"]
      assert row["findings"] == []
      operand, = row["inputs"]
      assert operand["nested_call_id"] == first["nested_calls"][0]["nested_call_id"]
      assert operand["path"] == ["filings", 1]
      assert operand["value"]["form"] == row["value"] == "10-Q"
      assert operand["sources"] == first["sources"]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize(("mutation", "selection", "expected"), [
  ('filings["added"] = 99', 'hank.input(filings, "added")', 99),
  ('filings["added"] = {"value": 99}', 'hank.input(filings, "added")', {"value": 99}),
  ('filings["ticker"] = "MSFT"', 'hank.input(filings, "ticker")', "MSFT"),
  ('rows.append(99)', 'hank.input(rows, -1)', 99),
  ('rows.append({"value": 99})', 'hank.input(rows, -1)', {"value": 99}),
  ('rows.insert(0, 99)', 'hank.input(rows, 0)', 99),
  ('rows.insert(0, {"value": 99})', 'hank.input(rows, 0)', {"value": 99}),
])
def test_mutated_selected_values_publish_unsourced_findings(
  mutation: str, selection: str, expected: Any,
) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        rows = filings["filings"]
        {mutation}
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      assert fetched["sources"]
      result, error = await _run_cell(dispatcher, f'''
        selected = {selection}
        hank.derive("changed", selected["value"], expression="selected", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      row, = result["derived"]
      assert row["status"] == "derived"
      assert row["value"] == expected
      operand, = row["inputs"]
      assert operand["value"] == expected
      assert operand["sources"] == []
      assert [(item["code"], item["input"]) for item in row["findings"]] == [
        ("input_unsourced", 0),
      ]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize("mutation", [
  'rows.insert(0, {"form": "invented"})',
  'rows.reverse()',
  'rows[:] = rows[::-1]',
  'rows.sort(key=lambda row: row["form"], reverse=True)',
])
def test_original_container_moves_keep_their_issued_origin(mutation: str) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        rows = filings["filings"]
        original = rows[0]
        {mutation}
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, '''
        index = next(i for i, row in enumerate(rows) if row is original)
        selected = hank.input(rows, index - len(rows))
        hank.derive("original", selected["value"]["form"],
                    expression="original.form", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      row, = result["derived"]
      operand, = row["inputs"]
      assert row["value"] == "10-K"
      assert row["findings"] == []
      assert operand["sources"] == fetched["sources"]
      assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
      assert operand["path"] == ["filings", 0]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize("selection", [
  'hank.input(filings, "filings")',
  'hank.input(rows, 0)',
  'hank.input(rows[0], "form")',
])
def test_changed_nested_values_do_not_keep_original_container_sources(selection: str) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      result, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        rows = filings["filings"]
        rows[0]["form"] = "invented"
        selected = {selection}
        hank.derive("changed_nested", selected["value"], expression="selected", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      row, = result["derived"]
      assert row["status"] == "derived"
      assert row["inputs"][0]["sources"] == []
      assert [(item["code"], item["input"]) for item in row["findings"]] == [
        ("input_unsourced", 0),
      ]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


def test_equal_scalar_list_slots_travel_with_origin_through_mutation_and_slicing() -> None:
  class ScalarSlotsMcp(_CaptureMcp):
    async def call_tool(self, name: str, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
      result, error = await super().call_tool(name, tool_input, *args, **kwargs)
      assert error is None, error
      assert isinstance(result, dict)
      return {**result, "slots": [7, 7]}, error

  async def run() -> None:
    session, bundle, _mcp, _dispatcher = _setup(extract_sources=_filings_extractor)
    mcp = ScalarSlotsMcp(frame_reader=bundle.frame_reader)
    dispatcher = _bind(bundle, mcp, extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        slots = filings["slots"]
        slots.insert(0, 7)
        slots.append(7)
        slots.reverse()
        window = slots[:]
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, '''
        for index in range(len(window)):
            selected = hank.input(window, index - len(window))
            hank.derive("slot_" + str(index), selected["value"],
                        expression="window[index]", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      appended, second, first, inserted = result["derived"]
      for row in (appended, inserted):
        assert row["value"] == 7
        assert row["inputs"][0]["sources"] == []
        assert [(item["code"], item["input"]) for item in row["findings"]] == [
          ("input_unsourced", 0),
        ]
      for row, original_index in ((first, 0), (second, 1)):
        assert row["value"] == 7
        assert row["findings"] == []
        operand, = row["inputs"]
        assert operand["path"] == ["slots", original_index]
        assert operand["sources"] == fetched["sources"]
        assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize(("selection", "mutation", "expected"), [
  ('hank.input(filings["filings"], 0)', 'selected["value"]["form"] = "changed"',
   "changed"),
  ('hank.input(filings, "ticker")', 'selected["value"] = "MSFT"', "MSFT"),
])
def test_changed_selected_input_envelope_publishes_unsourced_finding(
  selection: str, mutation: str, expected: str,
) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        selected = {selection}
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, f'''
        {mutation}
        value = selected["value"]
        if isinstance(value, dict):
            value = value["form"]
        hank.derive("changed_selection", value, expression="selected", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      row, = result["derived"]
      assert row["status"] == "derived"
      assert row["value"] == expected
      assert row["inputs"][0]["sources"] == []
      assert [(item["code"], item["input"]) for item in row["findings"]] == [
        ("input_unsourced", 0),
      ]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize(("mutation", "normalized"), [
  ("", [0, 2, 1]),
  ("rows.reverse()", [1, -1, -1]),
])
def test_original_whole_slice_retains_normalized_slice_lineage(
  mutation: str, normalized: list[int],
) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        rows = filings["filings"]
        {mutation}
        window = rows[-2:]
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, '''
        hank.derive("original_window", len(window),
                    expression="len(window)", inputs=[window])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      row, = result["derived"]
      assert row["value"] == 2
      assert row["findings"] == []
      operand, = row["inputs"]
      assert operand["path"] == ["filings", {"slice": normalized}]
      assert operand["sources"] == fetched["sources"]
      assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
      original_forms = ["10-K", "10-Q"]
      selected_indices = range(normalized[0], normalized[1], normalized[2])
      assert [value["form"] for value in operand["value"]] == [
        original_forms[index] for index in selected_indices
      ]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize("carrier", ["filings", 'filings["filings"]', 'filings["filings"][0]'])
def test_pickle_roundtrip_retains_nested_carrier_origins(carrier: str) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        import pickle
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        filings["filings"][0]["invented"] = 99
        original = {carrier}
        restored = pickle.loads(pickle.dumps(original))
        assert restored == original and restored is not original
        if isinstance(restored, list):
            restored_row = restored[0]
            assert restored_row is not original[0]
        elif "filings" in restored:
            restored_row = restored["filings"][0]
            assert restored["filings"] is not original["filings"]
            assert restored_row is not original["filings"][0]
        else:
            restored_row = restored
        selected = hank.input(restored_row, "form")
        hank.derive("restored", selected["value"], expression="restored.form", inputs=[selected])
        selected = hank.input(restored_row, "invented")
        hank.derive("before_pickle", selected["value"], expression="invented", inputs=[selected])
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, '''
        restored_row["added"] = "invented"
        selected = hank.input(restored_row, "added")
        hank.derive("added", selected["value"], expression="restored.added", inputs=[selected])
        original_row = original[0] if isinstance(original, list) else original.get("filings", [original])[0]
        assert "added" not in original_row
        selected = hank.input(original_row, "form")
        hank.derive("original", selected["value"], expression="original.form", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      for row in (fetched["derived"][0], result["derived"][1]):
        assert row["value"] == "10-K"
        assert row["findings"] == []
        operand, = row["inputs"]
        assert operand["path"] == ["filings", 0, "form"]
        assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
        assert operand["sources"] == fetched["sources"]
      added = result["derived"][0]
      assert added["inputs"][0]["sources"] == []
      assert [(item["code"], item["input"]) for item in added["findings"]] == [
        ("input_unsourced", 0),
      ]
      before_pickle = fetched["derived"][1]
      assert before_pickle["value"] == 99
      assert before_pickle["inputs"][0]["sources"] == []
      assert [(item["code"], item["input"]) for item in before_pickle["findings"]] == [
        ("input_unsourced", 0),
      ]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize("protocol", ["0", "pickle.HIGHEST_PROTOCOL"])
def test_scalar_list_pickle_preserves_equal_original_slots_only(protocol: str) -> None:
  class ScalarSlotsMcp(_CaptureMcp):
    async def call_tool(self, name: str, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
      result, error = await super().call_tool(name, tool_input, *args, **kwargs)
      assert error is None, error
      assert isinstance(result, dict)
      return {**result, "slots": [7, 7]}, error

  async def run() -> None:
    session, bundle, _mcp, _dispatcher = _setup(extract_sources=_filings_extractor)
    mcp = ScalarSlotsMcp(frame_reader=bundle.frame_reader)
    dispatcher = _bind(bundle, mcp, extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        import pickle
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        slots = filings["slots"]
        slots.insert(0, 7)
        restored = pickle.loads(pickle.dumps(slots, protocol={protocol}))
        assert restored == slots and restored is not slots
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, '''
        restored.append(7)
        restored.reverse()
        assert slots == [7, 7, 7]
        for index in range(len(restored)):
            selected = hank.input(restored, index)
            hank.derive("slot_" + str(index), selected["value"],
                        expression="restored[index]", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      appended, second, first, inserted = result["derived"]
      for row, original_index in ((first, 0), (second, 1)):
        assert row["value"] == 7
        assert row["findings"] == []
        operand, = row["inputs"]
        assert operand["path"] == ["slots", original_index]
        assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
        assert operand["sources"] == fetched["sources"]
      for row in (appended, inserted):
        assert row["value"] == 7
        assert row["inputs"][0]["sources"] == []
        assert [(item["code"], item["input"]) for item in row["findings"]] == [
          ("input_unsourced", 0),
        ]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


def test_deepcopy_nested_carriers_and_selection_preserves_origins_and_memo() -> None:
  class ScalarSlotsMcp(_CaptureMcp):
    async def call_tool(self, name: str, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
      result, error = await super().call_tool(name, tool_input, *args, **kwargs)
      assert error is None, error
      assert isinstance(result, dict)
      return {**result, "slots": [7, 7]}, error

  async def run() -> None:
    session, bundle, _mcp, _dispatcher = _setup(extract_sources=_filings_extractor)
    mcp = ScalarSlotsMcp(frame_reader=bundle.frame_reader)
    dispatcher = _bind(bundle, mcp, extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        import copy
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        selected = hank.input(filings["filings"], 0)
        graph = {{"filings": filings, "rows": filings["filings"], "selected": selected}}
        graph["cycle"] = graph
        copied = copy.deepcopy(graph)
        assert copied is not graph and copied["cycle"] is copied
        assert copied["rows"] is copied["filings"]["filings"]
        assert copied["rows"] is not filings["filings"]
        assert copied["rows"][0] is not filings["filings"][0]
        assert copied["selected"]["value"] is copied["rows"][0]
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, '''
        selections = [
            ("nested", hank.input(copied["rows"][0], "form")),
            ("first", hank.input(copied["filings"]["slots"], 0)),
            ("second", hank.input(copied["filings"]["slots"], 1)),
            ("selection", copied["selected"]),
        ]
        for name, operand in selections:
            hank.derive(name, operand["value"], expression=name, inputs=[operand])
        copied["rows"][0]["form"] = "changed"
        copied["filings"]["slots"].append(7)
        assert filings["filings"][0]["form"] == "10-K"
        assert filings["slots"] == [7, 7]
        changed = hank.input(copied["rows"][0], "form")
        added = hank.input(copied["filings"]["slots"], 2)
        for name, operand in (("changed", changed), ("added", added),
                              ("changed_selection", copied["selected"])):
            hank.derive(name, operand["value"], expression=name, inputs=[operand])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      rows = {row["name"]: row for row in result["derived"]}
      for name, path in (
        ("nested", ["filings", 0, "form"]),
        ("first", ["slots", 0]), ("second", ["slots", 1]),
        ("selection", ["filings", 0]),
      ):
        row = rows[name]
        assert row["findings"] == []
        operand, = row["inputs"]
        assert operand["path"] == path
        assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
        assert operand["sources"] == fetched["sources"]
      assert rows["first"]["value"] == rows["second"]["value"] == 7
      for name in ("changed", "added", "changed_selection"):
        row = rows[name]
        assert row["inputs"][0]["sources"] == []
        assert [(item["code"], item["input"]) for item in row["findings"]] == [
          ("input_unsourced", 0),
        ]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


def test_shallow_copy_owns_dict_and_equal_scalar_list_slot_metadata() -> None:
  class ScalarSlotsMcp(_CaptureMcp):
    async def call_tool(self, name: str, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
      result, error = await super().call_tool(name, tool_input, *args, **kwargs)
      assert error is None, error
      assert isinstance(result, dict)
      return {**result, "slots": [7, 7]}, error

  async def run() -> None:
    session, bundle, _mcp, _dispatcher = _setup(extract_sources=_filings_extractor)
    mcp = ScalarSlotsMcp(frame_reader=bundle.frame_reader)
    dispatcher = _bind(bundle, mcp, extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        import copy
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        copied = copy.copy(filings)
        assert copied is not filings and copied == filings
        assert copied["filings"] is filings["filings"]
        keys = copied.keys()
        copied["added"] = 7
        assert "added" in keys and "added" not in filings
        copied["ticker"] = "MSFT"
        slots = filings["slots"]
        copied_slots = copy.copy(slots)
        assert copied_slots is not slots and copied_slots == slots
        copied_slots.insert(0, 7)
        copied_slots.append(7)
        copied_slots.reverse()
        assert slots == [7, 7]
        copied_rows = copy.copy(filings["filings"])
        assert copied_rows[0] is filings["filings"][0]
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, '''
        selections = [
            ("original_ticker", hank.input(filings, "ticker")),
            ("changed_ticker", hank.input(copied, "ticker")),
            ("added_key", hank.input(copied, "added")),
            ("original_0", hank.input(slots, 0)),
            ("original_1", hank.input(slots, 1)),
        ]
        selections.extend(("copy_" + str(i), hank.input(copied_slots, i)) for i in range(4))
        for name, selected in selections:
            hank.derive(name, selected["value"], expression=name, inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      rows = {row["name"]: row for row in result["derived"]}
      for name, path in (
        ("original_ticker", ["ticker"]),
        ("original_0", ["slots", 0]), ("original_1", ["slots", 1]),
        ("copy_1", ["slots", 1]), ("copy_2", ["slots", 0]),
      ):
        row = rows[name]
        assert row["findings"] == []
        operand, = row["inputs"]
        assert operand["path"] == path
        assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
        assert operand["sources"] == fetched["sources"]
      for name in ("changed_ticker", "added_key", "copy_0", "copy_3"):
        row = rows[name]
        assert row["inputs"][0]["sources"] == []
        assert [(item["code"], item["input"]) for item in row["findings"]] == [
          ("input_unsourced", 0),
        ]
      assert rows["changed_ticker"]["value"] == "MSFT"
      assert all(rows[name]["value"] == 7 for name in (
        "original_0", "original_1", "copy_0", "copy_1", "copy_2", "copy_3",
      ))
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


@pytest.mark.parametrize("operation", ["pickle.loads(pickle.dumps(selected))", "copy.copy(selected)"])
def test_selected_input_lifecycle_preserves_origin_and_independent_value(operation: str) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _setup(extract_sources=_filings_extractor)
    try:
      fetched, error = await _run_cell(dispatcher, f'''
        import copy
        import pickle
        filings = hank.call({GET_FILINGS!r}, cik="0000320193")
        selected = hank.input(filings, "ticker")
        restored = {operation}
        assert restored == selected and restored is not selected
        hank.derive("restored", restored["value"], expression="restored", inputs=[restored])
      ''')
      assert error is None, error
      assert fetched["return_code"] == 0, fetched["stderr"]
      result, error = await _run_cell(dispatcher, '''
        restored["value"] = "MSFT"
        hank.derive("changed", restored["value"], expression="restored", inputs=[restored])
        hank.derive("original", selected["value"], expression="selected", inputs=[selected])
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      for row in (fetched["derived"][0], result["derived"][1]):
        assert row["findings"] == []
        operand, = row["inputs"]
        assert operand["path"] == ["ticker"]
        assert operand["sources"] == fetched["sources"]
        assert operand["nested_call_id"] == fetched["nested_calls"][0]["nested_call_id"]
      changed = result["derived"][0]
      assert changed["value"] == "MSFT"
      assert changed["inputs"][0]["sources"] == []
      assert [(item["code"], item["input"]) for item in changed["findings"]] == [
        ("input_unsourced", 0),
      ]
      assert len(mcp.calls) == 1
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


# --- Part A: a number read from a tool result remembers its row ------------

_CALL = "toolu_outer_1.1"
_ROWS = ("src_income",)


def _income() -> Any:
  """A wrapped tool result, as a cell receives it from `hank.call`."""
  return client.HankBridge.carry({
    "data": [
      {"revenue": 3134459000, "operatingIncome": 1713567000, "margin": 0.5467,
       "audited": True, "note": None, "zero": 0, "zerof": 0.0},
      {"revenue": 2856128000, "operatingIncome": 1528518000, "margin": 0.5352,
       "audited": False, "note": None, "zero": 0, "zerof": 0.0},
    ],
  }, _CALL, _ROWS)


def _figure(value: Any) -> Any:
  return client._hank_figure(value, str(value))


def _leaf(year: int, key: str, value: Any, name: str) -> dict[str, Any]:
  return {"name": name, "nested_call_id": _CALL, "source_refs": list(_ROWS),
          "path": ["data", year, key], "value": value}


def test_a_read_number_prints_compares_hashes_pickles_copies_and_encodes_as_the_plain_number() -> None:
  row = _income()["data"][0]
  for key, plain in (("revenue", 3134459000), ("margin", 0.5467)):
    number = row[key]
    assert isinstance(number, type(plain)) and type(number).__name__ == type(plain).__name__
    assert number == plain and hash(number) == hash(plain) and {number: "k"}[plain] == "k"
    assert (number < plain, number <= plain, number != plain) == (False, True, False)
    assert [str(number), repr(number), f"{number}", f"{number:,.2f}", f"{number:>12}", "%s" % number, "%.3f" % number] == [
      str(plain), repr(plain), f"{plain}", f"{plain:,.2f}", f"{plain:>12}", "%s" % plain, "%.3f" % plain,
    ]
    assert json.dumps({"v": number, "w": [number]}) == json.dumps({"v": plain, "w": [plain]})
    assert encode_frame({"input": {"v": number}}) == encode_frame({"input": {"v": plain}})
    restored = pickle.loads(pickle.dumps(number))
    assert restored == plain and type(restored) is type(plain)
    assert copy.copy(number) is number and copy.deepcopy(number) is number
    assert _figure(number) is None
  assert row["audited"] is True and type(row["audited"]) is bool
  assert row["note"] is None
  assert type(row["audited"] + 1) is int and _figure(row["audited"] + 1) is None


_OPERATIONS = [
  ("a + b", "a + b"), ("a - b", "a - b"), ("a * b", "a * b"), ("a / b", "a / b"),
  ("a // b", "a // b"), ("a % b", "a % b"), ("-a", "-a"), ("abs(a - b)", "abs(a - b)"),
  ("(a - b) / b", "(a - b) / b"), ("a / (a - b)", "a / (a - b)"), ("-(a - b)", "-(a - b)"),
  ("max(a, b) / min(a, b)", "a / b"), ("sum([a, b])", "a + b"), ("a - b - (a - b)", "a - b - (a - b)"),
]


@pytest.mark.parametrize(("source", "expression"), _OPERATIONS)
def test_each_operator_returns_the_plain_value_and_remembers_its_inputs(source: str, expression: str) -> None:
  first, prior = _income()["data"]
  a, b = first["revenue"], prior["revenue"]
  value = eval(source, {"a": a, "b": b})
  plain = eval(source, {"a": int(a), "b": int(b)})
  assert value == plain and type(value).__name__ == type(plain).__name__
  assert str(value) == str(plain)
  figure = _figure(value)
  assert figure["kind"] == "computed" and figure["expression"] == expression
  assert figure["value"] == plain and figure["typed"] == []
  assert figure["inputs"] == [
    _leaf(0, "revenue", 3134459000, "a"), _leaf(1, "revenue", 2856128000, "b"),
  ][:len(figure["inputs"])]
  assert {row["name"] for row in figure["inputs"]} == {"a", "b"} & set(expression)


def test_powers_rounding_and_typed_numbers_are_recorded_as_typed() -> None:
  first, _prior = _income()["data"]
  a, margin = first["operatingIncome"], first["margin"]
  cases = [
    (a ** 2, "a ** 2", [2]), (2 ** (margin * 10), "2 ** (a * 10)", [2, 10]),
    (round(margin, 2), "round(a, 2)", []), (round(margin * 100), "round(a * 100)", [100]),
    (a * 0.21 + 1e6, "a * 0.21 + 1000000.0", [0.21, 1000000.0]),
    (100 - margin * -5, "100 - a * -5", [100, -5]), ((-a) ** 2, "(-a) ** 2", [2]),
  ]
  for value, expression, typed in cases:
    figure = _figure(value)
    assert (figure["expression"], figure["typed"]) == (expression, typed)
    assert len(figure["inputs"]) == 1 and figure["inputs"][0]["path"][:2] == ["data", 0]
  assert type(round(margin)).__name__ == "int" and round(margin) == 1


def test_a_figure_from_several_results_names_each_call_and_its_rows() -> None:
  income = _income()["data"][0]
  prices = client.HankBridge.carry({"close": 482.5}, "toolu_outer_1.2", ("src_price",))
  value = prices["close"] * 1000000 / income["revenue"]
  figure = _figure(value)
  assert figure["expression"] == "a * 1000000 / b"
  assert [(row["name"], row["nested_call_id"], row["source_refs"]) for row in figure["inputs"]] == [
    ("a", "toolu_outer_1.2", ["src_price"]), ("b", _CALL, ["src_income"]),
  ]


def test_a_number_times_or_over_a_power_of_ten_restates_its_row() -> None:
  revenue = _income()["data"][0]["revenue"]
  for value in (revenue / 1e6, revenue / 1000 / 1000, 100 * revenue, revenue * 1e-3):
    assert _figure(value)["kind"] == "restatement"
  for value in (revenue / 3, revenue * -1000, revenue / 1e6 + 1, 1000 / revenue):
    assert _figure(value)["kind"] == "computed"


def test_where_the_trail_ends_the_value_is_plain_and_nothing_raises() -> None:
  first, prior = _income()["data"]
  revenue, margin = first["revenue"], first["margin"]
  ended = [
    float(revenue), int(margin * 10), math.sqrt(revenue), math.log10(revenue), math.floor(margin),
    math.fsum([margin, margin]), Decimal(revenue) / 3, Fraction(revenue) / 2, divmod(revenue, 7)[0],
    np.float64(margin) + 1, margin * np.float64(2), np.array([revenue, prior["revenue"]]).sum(),
    np.mean([margin, prior["margin"]]), pd.Series([revenue, prior["revenue"]]).sum(),
    statistics.mean([margin, prior["margin"]]),
    # A typed float on the left of a remembered int: float's own operator runs first.
    0.5 * revenue,
  ]
  for value in ended:
    assert _figure(value) is None, value
  assert type(0.5 * revenue) is float and 0.5 * revenue == 0.5 * 3134459000
  assert type(margin * np.float64(2)) is np.float64


def test_an_overwritten_slot_reads_a_typed_number() -> None:
  row = _income()["data"][0]
  row["revenue"] = 5
  assert _figure(row["revenue"] * 2) is None
  row["margin"] = row["margin"] * 2
  assert _figure(row["margin"])["expression"] == "a * 2"


def test_division_by_zero_and_overflow_raise_exactly_what_plain_python_raises() -> None:
  row = _income()["data"][0]
  remembered = {"a": row["revenue"], "m": row["margin"], "z": row["zero"], "zf": row["zerof"]}
  plain = {"a": 3134459000, "m": 0.5467, "z": 0, "zf": 0.0}
  for source in ("a / z", "a // z", "a % z", "m / zf", "m // z", "divmod(a, z)", "z ** -1", "zf ** -1",
                 "a / 0", "1 / z", "(m + 1) ** 5000", "a + 'x'", "'x' * m"):
    outcomes = []
    for names in (remembered, plain):
      try:
        eval(source, dict(names))
      except Exception as exc:
        outcomes.append((type(exc), str(exc)))
      else:
        outcomes.append(None)
    assert outcomes[0] is not None and outcomes[0] == outcomes[1], source


def test_a_nan_or_infinite_result_is_a_plain_value_and_never_a_figure() -> None:
  margin = _income()["data"][0]["margin"]
  infinite = margin * float("inf")
  missing = infinite - infinite
  assert math.isinf(infinite) and math.isnan(missing)
  assert (str(infinite), str(missing), json.dumps([infinite, missing])) == ("inf", "nan", "[Infinity, NaN]")
  assert _figure(infinite) is None and _figure(missing) is None


def test_one_hundred_thousand_additions_keep_one_row_not_a_list_of_inputs() -> None:
  first, prior = _income()["data"]
  revenue = first["revenue"]
  total = 0
  for _ in range(100_000):
    total = total + revenue
  assert total == 100_000 * 3134459000
  figure = _figure(total)
  assert figure["expression"] == "sum of 100000 values of a"
  assert figure["inputs"] == [
    {"name": "a", "nested_call_id": _CALL, "source_refs": list(_ROWS), "path": None, "value": None},
  ]
  ratio = _figure(total / prior["revenue"])
  assert ratio["expression"] == "(sum of 100000 values of a) / b"
  assert [row["path"] for row in ratio["inputs"]] == [None, ["data", 1, "revenue"]]


def test_the_operand_bound_holds_and_a_mixed_trail_past_it_is_described() -> None:
  values = client.HankBridge.carry({"v": list(range(1, 41))}, _CALL, _ROWS)["v"]
  within = sum(values[:32])
  assert _figure(within)["expression"] == " + ".join(client._hank_name(index) for index in range(32))
  assert len(_figure(within)["inputs"]) == 32
  beyond = sum(values)
  assert _figure(beyond)["expression"] == "sum of 40 values of a"
  assert len(_figure(beyond)["inputs"]) == 1
  mixed = values[0]
  for value in values[1:]:
    mixed = mixed * 1.01 - value / 3
  described = _figure(mixed)
  # Past the bound the trail keeps its rows and a count; the operations after
  # that point are kept again, up to the bound.
  assert "computation over " in described["expression"]
  assert len(described["inputs"]) <= client._HANK_TRAIL_NODES
  assert {row["nested_call_id"] for row in described["inputs"]} == {_CALL}


def test_pydantic_numpy_and_pandas_take_a_remembering_number_as_the_plain_one() -> None:
  first, prior = _income()["data"]
  revenue, margin = first["revenue"], first["margin"]

  class Line(pydantic.BaseModel):
    revenue: int
    margin: float

  class StrictLine(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(strict=True)
    revenue: int
    margin: float

  for model in (Line, StrictLine):
    line = model(revenue=revenue, margin=margin)
    plain = model(revenue=3134459000, margin=0.5467)
    assert line == plain and line.model_dump() == plain.model_dump()
    assert line.model_dump_json() == plain.model_dump_json()
    # Whether a validated field still remembers its row.
    assert (type(line.revenue), type(line.margin)) == (int, float), model
    assert _figure(line.margin * 2) is None
  array = np.array([revenue, prior["revenue"]])
  assert array.dtype == np.int64 and type(array[0]) is np.int64
  assert np.array([margin, prior["margin"]]).dtype == np.float64
  frame = pd.DataFrame(list(_income()["data"]))
  assert str(frame["revenue"].dtype) == "int64" and str(frame["margin"].dtype) == "float64"
  assert frame["revenue"].sum() == 3134459000 + 2856128000
  assert _figure(frame["margin"].iloc[0]) is None


def test_a_remembered_number_passed_as_a_tool_argument_arrives_as_the_plain_json_number(
  numeric_series: None,
) -> None:
  async def run() -> None:
    session, _bundle, mcp, dispatcher = _numeric_setup()
    try:
      result, error = await _run_cell(dispatcher, f'''
        cpi = hank.call({FRED_SERIES!r}, series_id="CPIAUCSL")
        limit = cpi["observations"][0]["value"] // 50
        hank.call({GET_FILINGS!r}, cik="0000320193", limit=limit, ratio=limit / 4)
        print(type(limit).__name__, limit)
      ''')
      assert error is None, error
      assert result["return_code"] == 0, result["stderr"]
      assert result["stdout"] == "int 2\n"
      name, arguments = mcp.calls[-1]
      assert name == GET_FILINGS and arguments == {"cik": "0000320193", "limit": 2, "ratio": 0.5}
      assert type(arguments["limit"]) is int and type(arguments["ratio"]) is float
    finally:
      await cleanup_code_execution(session)

  asyncio.run(run())


def _written_figures(text: str) -> list[tuple[str, str]]:
  client._HANK_FIGURES.written(text)
  figures, _more = client._HANK_FIGURES.end()
  return [(figure["text"], figure["expression"]) for figure in figures]


def test_percent_formatting_notes_each_number_it_formats_and_returns_the_operator_text() -> None:
  first, prior = _income()["data"]
  a, b, margin = first["revenue"], prior["revenue"], first["margin"]
  cases = [
    ("%.2f%%", (a / b - 1) * 100, "9.75%", [("9.75", "(a / b - 1) * 100")]),
    ("%5d|%e|%-8.3g|%+.1f", (a // 1000, margin / 3, margin * 7, -margin),
     "3134459|1.822333e-01|3.83    |-0.5",
     [("3134459", "a // 1000"), ("1.822333e-01", "a / 3"), ("3.83", "a * 7"), ("-0.5", "-a")]),
    ("%(m).1f and %(n)d", {"m": margin * 100, "n": a - b}, "54.7 and 278331000",
     [("54.7", "a * 100"), ("278331000", "a - b")]),
    ("%*.*f", (8, 3, a / b), "   1.097", [("1.097", "a / b")]),
    ("%s / %r", (a / b, b / a), f"{3134459000 / 2856128000} / {2856128000 / 3134459000!r}",
     [(str(3134459000 / 2856128000), "a / b"), (repr(2856128000 / 3134459000), "a / b")]),
    ("%.1f", margin, "0.5", []),
  ]
  for template, values, text, figures in cases:
    client._HANK_FIGURES.begin()
    assert client._hank_percent(template, values) == template % values == text
    assert _written_figures(text) == figures, template
  client._HANK_FIGURES.begin()
  with pytest.raises(TypeError) as raised:
    client._hank_percent("%d %d", (a / b,))
  with pytest.raises(TypeError) as plain:
    "%d %d" % (1.5,)
  assert str(raised.value) == str(plain.value)
  assert client._HANK_FIGURES.end() == ([], 0)
