from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from agent_gateway import AgentRunner, EventLog
from agent_gateway.event_adapter import adapt_control_event, adapt_event
from agent_gateway.registry_scope import RegistryScope
from agent_gateway.tool_display import DETAIL_MAX_CHARS, enrich_display_from_result, resolve_display
from agent_gateway.tool_dispatch_classification import (
  ToolResultSettlement,
  settle_catalogless_tool_result,
)
from agent_gateway.tool_policy_registry import PreparedToolCall
from gateway_test_support.capability_execution_test_support import (
  stub_runner_capability_execution,
)
from gateway_test_support.run_context_test_support import run_context_for_test


def _titled(name: str, title: str | None = "Reader title") -> list[dict[str, Any]]:
  definition: dict[str, Any] = {"name": name, "description": "", "input_schema": {"type": "object"}}
  if title is not None:
    definition["title"] = title
  return [definition]


def test_display_label_is_the_title_the_producer_declared() -> None:
  display = resolve_display(
    "mcp__edgar-parser-mcp__read_statement",
    {
      "ticker": "msft",
      "statement": "income_statement",
      "period": "Q3 FY2026",
    },
    _titled("read_statement", "Read financial statement"),
    {},
  )

  assert display == {
    "label": "Read financial statement",
    "detail": "MSFT - income_statement - Q3 FY2026",
  }


@pytest.mark.parametrize("prefix", ["", "mcp__research__"])
def test_declared_title_is_found_by_the_tool_name_without_its_mcp_prefix(prefix: str) -> None:
  assert resolve_display(
    prefix + "fms_report_sniff_test",
    {"ticker": "pcty"},
    [*_titled("memory_recall", "Recall memory"), *_titled("fms_report_sniff_test", "Write sniff-test report")],
    {},
  ) == {"label": "Write sniff-test report", "detail": "PCTY"}


@pytest.mark.parametrize(
  "tool_name",
  [
    "fms_report_sniff_test",
    "read_line_item",
    "load_tools",
    "list_skills",
    "docs_fetch",
    "transcripts_read",
    "invoke_skill",
    "custom_lookup_tool",
  ],
)
def test_tool_without_a_declared_title_has_no_display_never_a_recased_identifier(tool_name: str) -> None:
  tool_input = {"ticker": "PCTY", "line": "us-gaap:OperatingIncomeLoss", "skill": "sniff-test"}

  assert resolve_display(tool_name, tool_input, _titled(tool_name, None), {}) is None
  assert resolve_display(tool_name, tool_input, [], {}) is None
  assert resolve_display("mcp__research__" + tool_name, tool_input, _titled("other_tool"), {}) is None


@pytest.mark.parametrize("title", ["", "   ", None, 7])
def test_a_title_that_is_not_text_is_no_label(title: Any) -> None:
  definitions = [{"name": "get_quote", "title": title}]

  assert resolve_display("get_quote", {"ticker": "PCTY"}, definitions, {}) is None


@pytest.mark.parametrize("line_key", ["line", "lines", "concept", "tag"])
@pytest.mark.parametrize("namespace", ["", "us-gaap:"])
@pytest.mark.parametrize("period_key", ["period", "periods"])
def test_line_item_card_never_shows_the_concept_code_name(
  line_key: str, namespace: str, period_key: str,
) -> None:
  display = resolve_display(
    "mcp__edgar-parser-mcp__read_line_item",
    {
      "ticker": "pcty",
      line_key: namespace + "WeightedAverageNumberOfDilutedSharesOutstanding",
      period_key: "FY2022..FY2026",
    },
    _titled("read_line_item", "Read statement line item"),
    {},
  )

  assert display == {"label": "Read statement line item", "detail": "PCTY - FY2022..FY2026"}
  assert "Weighted" not in str(display)


def test_find_line_items_card_shows_ticker_query_and_period() -> None:
  display = resolve_display(
    "mcp__edgar-parser-mcp__find_line_items",
    {"ticker": "pcty", "query": "recurring revenue", "period": "FY2026"},
    _titled("find_line_items", "Find statement line items"),
    {},
  )

  assert display == {
    "label": "Find statement line items",
    "detail": "PCTY - recurring revenue - FY2026",
  }


@pytest.mark.parametrize(
  ("period_args", "detail"),
  [
    # Pane sitting A1 (MSCI): fiscal-year requests read as their year, never a fourth quarter.
    ({"quarter": 4, "year": 2025, "full_year_mode": True}, "MSCI - income_statement - FY 2025"),
    ({"quarter": 4, "year": 2021, "full_year_mode": True}, "MSCI - income_statement - FY 2021"),
    ({"quarter": 4, "year": 2025, "date_type": "FY"}, "MSCI - income_statement - FY 2025"),
    ({"quarter": 4, "year": 2025, "full_year_mode": False}, "MSCI - income_statement - Q4 2025"),
    ({"quarter": 2, "year": 2026, "date_type": "Q"}, "MSCI - income_statement - Q2 2026"),
  ],
  ids=["full-year-2025", "full-year-2021", "date-type-fy", "quarter-4-asked", "quarter-2-asked"],
)
def test_financials_card_detail_names_the_fiscal_year_when_the_year_was_asked(
  period_args: dict[str, Any], detail: str,
) -> None:
  display = resolve_display(
    "mcp__edgar-parser-mcp__get_financials",
    {"ticker": "MSCI", "statement": "income_statement", **period_args},
    _titled("get_financials", "Pull financial statements"),
    {},
  )

  assert display == {"label": "Pull financial statements", "detail": detail}


_SECTION_HEADERS = {
  "get_filing_sections": {
    "item_1": "Item 1. Business",
    "item_7": "Item 7. Management's Discussion and Analysis",
  },
}


@pytest.mark.parametrize(
  ("sections", "section_headers", "detail"),
  [
    # Pane sitting A1: the "Read filing sections" card read `MSCI - item_1`.
    (["item_1"], _SECTION_HEADERS, "MSCI - Item 1. Business"),
    ("item_1", _SECTION_HEADERS, "MSCI - Item 1. Business"),
    (["item_1", "item_7"], _SECTION_HEADERS, "MSCI - Item 1. Business, Item 7. Management's Discussion and Analysis"),
    (["item_1", "item_1a"], _SECTION_HEADERS, "MSCI - Item 1. Business, item_1a"),
    (["item_1"], {}, "MSCI - item_1"),
    (["item_1"], {"get_filing_document": {"item_1": "Item 1. Business"}}, "MSCI - item_1"),
  ],
  ids=["one-declared", "bare-key-declared", "several-declared", "undeclared-key-as-sent", "no-declaration", "other-tool-declares"],
)
def test_section_card_detail_names_each_section_by_its_declared_heading(
  sections: Any, section_headers: dict[str, dict[str, str]], detail: str,
) -> None:
  display = resolve_display(
    "mcp__edgar-parser-mcp__get_filing_sections",
    {"ticker": "MSCI", "year": 2025, "quarter": 4, "sections": sections},
    _titled("get_filing_sections", "Read filing sections"),
    section_headers,
  )

  assert display == {"label": "Read filing sections", "detail": detail}


def test_metric_trend_dashboard_card_never_shows_the_concept_code_name() -> None:
  display = resolve_display(
    "fms_report_metric_trend_dashboard",
    {"ticker": "pcty", "metric_name": "us-gaap:PaymentsForRepurchaseOfCommonStock"},
    _titled("fms_report_metric_trend_dashboard", "Write metric trend dashboard"),
    {},
  )

  assert display == {"label": "Write metric trend dashboard", "detail": "PCTY"}


@pytest.mark.parametrize(
  ("tool_name", "title", "detail"),
  [
    ("write_cells", "Write cells", "PCTY Comps - C4:C6"),
    ("read_cells", "Read cells", "PCTY Comps - C4:C6"),
    ("list_sheets", "List workbook sheets", None),
    ("get_selection", "Read current selection", "PCTY Comps"),
    ("get_used_range", "Read used range", "PCTY Comps"),
  ],
)
@pytest.mark.parametrize("prefix", ["", "mcp__excel__"])
def test_excel_display_omits_workbook_routing_session(
  tool_name: str, title: str, detail: str | None, prefix: str,
) -> None:
  tool_input = {
    "_workbook": "a77b9ec6-b2ab-4d63-9245-5dced32baf78",
    "sheet_name": "PCTY Comps",
    "range": "C4:C6",
  }
  expected = {"label": title}
  if detail is not None:
    expected["detail"] = detail

  assert resolve_display(prefix + tool_name, tool_input, _titled(tool_name, title), {}) == expected
  assert tool_input["_workbook"] == "a77b9ec6-b2ab-4d63-9245-5dced32baf78"


@pytest.mark.parametrize("workbook_key", ["workbook", "workbook_name"])
def test_excel_display_preserves_human_workbook_names(workbook_key: str) -> None:
  display = resolve_display("write_cells", {
    "_workbook": "a77b9ec6-b2ab-4d63-9245-5dced32baf78",
    workbook_key: "Coverage Model.xlsx",
    "sheet": "PCTY Comps",
    "range": "C4:C6",
  }, _titled("write_cells", "Write cells"), {})

  assert display == {
    "label": "Write cells",
    "detail": "Coverage Model.xlsx - PCTY Comps - C4:C6",
  }


@pytest.mark.parametrize(
  "tool_name",
  ["write_cells", "read_cells", "list_sheets", "get_selection", "get_used_range"],
)
def test_excel_display_omits_detail_with_only_routing_session(tool_name: str) -> None:
  display = resolve_display(tool_name, {
    "_workbook": "a77b9ec6-b2ab-4d63-9245-5dced32baf78",
  }, _titled(tool_name), {})

  assert display == {"label": "Reader title"}


def test_excel_display_prefers_workbook_name_over_injected_routing_session() -> None:
  assert resolve_display("list_sheets", {
    "_workbook": "a77b9ec6-b2ab-4d63-9245-5dced32baf78",
    "workbook": "",
    "workbook_name": "Coverage Model.xlsx",
  }, _titled("list_sheets", "List workbook sheets"), {}) == {
    "label": "List workbook sheets", "detail": "Coverage Model.xlsx",
  }


def test_apply_render_plan_display_names_the_sheets_the_plan_carries() -> None:
  tool_input = {
    "_workbook": "a77b9ec6-b2ab-4d63-9245-5dced32baf78",
    "sheets": [
      {"name": "PCTY Comps", "column_widths": {"A": 28}},
      {"name": "Peers"},
    ],
    "writes": [{"sheet": "PCTY Comps", "range": "A1:B2", "values": [[1, 2], [3, 4]]}],
    "formats": [],
    "conflict_strategy": "overwrite",
  }

  assert resolve_display(
    "mcp__excel__apply_render_plan", tool_input, _titled("apply_render_plan", "Apply workbook updates"), {},
  ) == {
    "label": "Apply workbook updates",
    "detail": "PCTY Comps, Peers",
  }


def test_invoke_skill_detail_names_the_skill_argument_and_ticker() -> None:
  assert resolve_display(
    "invoke_skill", {"skill": "sniff-test", "ticker": "PCTY"}, _titled("invoke_skill", "Run research workflow"), {},
  ) == {"label": "Open sniff test workflow", "detail": "PCTY"}


def test_housekeeping_and_portfolio_mcp_tools_render_human_labels_without_raw_paths_or_ids() -> None:
  assert resolve_display(
    "declare_unit",
    {"unit": "E2", "summary": "Triage inbox"},
    _titled("declare_unit", "Name unit of work"),
    {},
  ) == {"label": "Scope request"}

  assert resolve_display(
    "load_tools",
    {"pack": "edgar-core"},
    _titled("load_tools", "Prepare research tools"),
    {},
  ) == {"label": "Load filing tools"}

  assert resolve_display(
    "load_tools",
    {"pack": "fmp-screening"},
    _titled("load_tools", "Prepare research tools"),
    {},
  ) == {"label": "Load market screening tools"}

  assert resolve_display(
    "load_tools",
    {"packs": ["portfolio-reads", "thesis-core"]},
    _titled("load_tools", "Prepare research tools"),
    {},
  ) == {"label": "Load portfolio and thesis tools"}

  assert resolve_display(
    "memory_read",
    {"file": "api/memory/workspace/notes/skills/valuation/SKILL.md"},
    _titled("memory_read", "Read memory file"),
    {},
  ) == {"label": "Open valuation workflow"}

  for raw_tool, expected_label in [
    ("mcp__portfolio-reads-mcp__get_target_allocation", "Get target allocation"),
    ("mcp__portfolio-reads-mcp__run_whatif", "Run what-if scenario"),
    ("mcp__portfolio-reads-mcp__preview_rebalance_trades", "Preview rebalance trades"),
    ("mcp__portfolio-reads-mcp__compare_scenarios", "Compare scenarios"),
    ("mcp__portfolio-reads-mcp__get_performance_view", "Get performance view"),
    ("mcp__portfolio-reads-mcp__get_risk_analysis", "Analyze portfolio risk"),
    ("mcp__portfolio-reads-mcp__get_risk_score", "Get risk score"),
    ("mcp__portfolio-reads-mcp__get_leverage_capacity", "Check leverage capacity"),
    ("mcp__portfolio-reads-mcp__run_monte_carlo", "Run Monte Carlo simulation"),
    ("mcp__portfolio-reads-mcp__run_stress_test", "Run stress test"),
    ("mcp__market-data-mcp__get_events_calendar", "Get events calendar"),
    ("mcp__market-data-mcp__get_news", "Get market news"),
    ("mcp__research-corpus-mcp__idea_inbox_list", "List idea inbox"),
    ("mcp__research-corpus-mcp__idea_triage_decide", "Record idea decision"),
  ]:
    resolved = resolve_display(raw_tool, {"ticker": "NVDA"}, [], {})
    assert resolved is not None
    assert resolved["label"] == expected_label


def test_resolve_display_price_target_uses_research_identity_not_ticker() -> None:
  display = resolve_display(
    "mcp__portfolio-reads-mcp__get_price_target",
    {"ticker": "MSCI", "research_file_id": 42, "handoff_id": 314},
    _titled("get_price_target", "Pull price target"),
    {},
  )

  assert display == {
    "label": "Pull price target",
    "detail": "42 - 314",
  }


def test_resolve_display_model_insights_uses_research_identity_not_ticker() -> None:
  display = resolve_display(
    "mcp__portfolio-reads-mcp__get_model_insights",
    {"ticker": "MSCI", "research_file_id": 42, "model_insights_id": "mi_123"},
    _titled("get_model_insights", "Review model insights"),
    {},
  )

  assert display == {
    "label": "Review model insights",
    "detail": "42 - mi_123",
  }


def test_resolve_display_unlisted_tool_uses_salient_arg_for_detail() -> None:
  display = resolve_display(
    "mcp__research-corpus-mcp__custom_lookup_tool",
    {"query": "Azure gross margin inflection"},
    _titled("custom_lookup_tool", "Look up research"),
    {},
  )

  assert display == {
    "label": "Look up research",
    "detail": "Azure gross margin inflection",
  }


def test_resolve_display_url_detail_uses_origin_and_path_without_query_string() -> None:
  display = resolve_display(
    "fetch_remote_page",
    {"url": "https://example.com/research/reports/msft-quarterly-review.pdf?token=secret#frag"},
    _titled("fetch_remote_page"),
    {},
  )

  assert display is not None
  assert display["detail"] == "https://example.com/research/reports/msft-quarterly-review.pdf"
  assert "token" not in display["detail"]
  assert "secret" not in display["detail"]
  assert "?" not in display["detail"]


def test_resolve_display_bounds_detail_length() -> None:
  display = resolve_display("custom_lookup", {"query": "x" * 200}, _titled("custom_lookup"), {})

  assert display is not None
  assert len(display["detail"]) <= DETAIL_MAX_CHARS
  assert display["detail"].endswith("...")


def test_resolve_display_uses_only_redacted_input_values() -> None:
  display = resolve_display(
    "memory_write",
    {"file": "<redacted>", "mode": "append", "content": "raw secret should not be read"},
    _titled("memory_write", "Write memory file"),
    {},
  )

  assert display == {"label": "Write memory file", "detail": "<redacted> - append"}
  assert "raw secret" not in str(display)


def test_display_is_preserved_when_present_on_chat_and_control_projections() -> None:
  display = {"label": "Read statement line item", "detail": "MSFT - Q3 FY2026"}
  tool_call_start = {
    "type": "tool_call_start",
    "tool_call_id": "toolu_1",
    "tool_name": "read_line_item",
    "tool_input": {"ticker": "MSFT"},
    "display": display,
    "run_id": "run-1",
    "control_run_id": "run-1",
    "sub_agent_id": "sub-1",
    "future_only": "strip",
  }
  tool_execute_request = {
    "type": "tool_execute_request",
    "tool_call_id": "toolu_2",
    "nonce": "nonce-1",
    "expires_at": 123,
    "tool_name": "read_cells",
    "tool_input": {"range": "A1:B2"},
    "display": {"label": "Read cells", "detail": "A1:B2"},
    "run_id": "run-1",
    "control_run_id": "run-1",
    "future_only": "strip",
  }

  assert adapt_event(tool_call_start, 1) == {
    "type": "tool_call_start",
    "tool_call_id": "toolu_1",
    "tool_name": "read_line_item",
    "tool_input": {"ticker": "MSFT"},
    "display": display,
  }
  assert adapt_control_event(tool_call_start, 1) == {
    "type": "tool_call_start",
    "tool_call_id": "toolu_1",
    "tool_name": "read_line_item",
    "tool_input": {"ticker": "MSFT"},
    "display": display,
    "run_id": "run-1",
    "control_run_id": "run-1",
    "sub_agent_id": "sub-1",
  }
  assert adapt_event(tool_execute_request, 1) == {
    "type": "tool_execute_request",
    "tool_call_id": "toolu_2",
    "nonce": "nonce-1",
    "expires_at": 123,
    "tool_name": "read_cells",
    "tool_input": {"range": "A1:B2"},
    "display": {"label": "Read cells", "detail": "A1:B2"},
  }
  assert adapt_control_event(tool_execute_request, 1) == {
    "type": "tool_execute_request",
    "tool_call_id": "toolu_2",
    "nonce": "nonce-1",
    "expires_at": 123,
    "tool_name": "read_cells",
    "tool_input": {"range": "A1:B2"},
    "display": {"label": "Read cells", "detail": "A1:B2"},
    "run_id": "run-1",
    "control_run_id": "run-1",
  }


def test_absent_display_keeps_existing_projection_shape() -> None:
  event = {
    "type": "tool_call_start",
    "tool_call_id": "toolu_1",
    "tool_name": "code_execute",
    "tool_input": {"code": "<redacted>"},
    "execution_location": "local",
    "call_index": 2,
    "server": "local",
    "started_at": 123.4,
    "parent_assistant_message_seq": 7,
    "run_id": "run-1",
    "control_run_id": "run-1",
    "sub_agent_id": "sub-1",
    "future_only": "strip",
  }
  expected_chat = {
    "type": "tool_call_start",
    "tool_call_id": "toolu_1",
    "tool_name": "code_execute",
    "tool_input": {"code": "<redacted>"},
    "execution_location": "local",
    "call_index": 2,
    "server": "local",
    "started_at": 123.4,
    "parent_assistant_message_seq": 7,
  }

  assert adapt_event(event, 1) == expected_chat
  assert adapt_control_event(event, 1) == {
    **expected_chat,
    "run_id": "run-1",
    "control_run_id": "run-1",
    "sub_agent_id": "sub-1",
  }


def _memory_write_tool_call_start(tool_definitions: list[dict[str, Any]]) -> dict[str, Any]:
  raw_input = {
    "file": "secret.txt",
    "mode": "append",
    "content": "raw secret should not be read",
  }
  redacted_input = {
    "file": "<redacted>",
    "mode": "append",
    "content": "<redacted>",
  }

  class _Provider:
    name = "stub"

    def get_model_info(self, model: str) -> SimpleNamespace:
      return SimpleNamespace(
        model_id=model,
        context_window=200_000,
        max_output_tokens=8192,
      )

    def estimate_cost(
      self,
      model: str,
      uncached: int,
      cache_read: int,
      cache_write: int,
      output: int,
    ) -> SimpleNamespace:
      _ = model, uncached, cache_read, cache_write, output
      return SimpleNamespace(total_usd=0.0, breakdown={})

  class _Dispatcher:
    run_context = run_context_for_test(
      registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
    )

    def bind_research_file_activity_owner(self, ensure_activity: Any) -> None:
      self.ensure_research_file_activity = ensure_activity

    @staticmethod
    def redact_prepared_tool_input(
      tool_name: str,
      prepared_call: PreparedToolCall,
    ) -> dict[str, object]:
      assert tool_name == "memory_write"
      assert prepared_call.materialize_input() == raw_input
      return dict(redacted_input)


    @staticmethod
    def redact_raw_tool_input_for_history(
      tool_name: str,
      tool_input: dict[str, object],
    ) -> dict[str, object]:
      _ = tool_name, tool_input
      return dict(redacted_input)
    @staticmethod
    def settle_tool_result(
      _tool_name: str,
      dispatch_entry: Any,
      result: Any,
      error: Any,
      semantic_error: Any = None,
      **_kwargs: Any,
    ) -> ToolResultSettlement:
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
      **_kwargs: Any,
    ):
      _ = tool_id, tool_name, tool_input
      return {"status": "ok"}, None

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
      **kwargs: Any,
    ):
      return await self.dispatch(
        tool_id,
        tool_name,
        prepared_call.materialize_input(),
        **kwargs,
      )

    def requires_approval(self, tool_name: str, tool_input: dict[str, Any]) -> bool:
      _ = tool_name, tool_input
      return False

  runner = AgentRunner(
    get_tool_definitions=lambda: tool_definitions,
    event_log=EventLog(session_id="display-redaction"),
    dispatcher=_Dispatcher(),  # type: ignore[arg-type]
    session_id="display-redaction",
    capability_execution=stub_runner_capability_execution(
      provider=_Provider(),
      model="stub-model",
      effort="none",
      auth_config={"api_key": "k"},
    ),
    user_id="alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )
  asyncio.run(runner._execute_single_tool(
    "tool-1",
    "memory_write",
    raw_input,
    {"tools": []},
  ))

  start = next(
    entry.event
    for entry in runner._log.entries
    if entry.event.get("type") == "tool_call_start"
  )
  serialized = str(start)
  assert start["tool_input"] == redacted_input
  assert "raw secret" not in serialized
  assert "secret.txt" not in serialized
  return start


def test_tool_call_start_display_reads_the_title_the_tool_surface_declares() -> None:
  start = _memory_write_tool_call_start(_titled("memory_write", "Write memory file"))

  assert start["display"] == {"label": "Write memory file", "detail": "<redacted> - append"}


def test_tool_call_start_has_no_display_when_the_surface_declares_no_title() -> None:
  start = _memory_write_tool_call_start(_titled("memory_write", None))

  assert "display" not in start


def test_enrich_display_from_result_reads_producer_line_label_only() -> None:
  dash_base = {"label": "Read statement line item", "detail": "PCTY - FY2022..FY2026"}
  enriched_dash = enrich_display_from_result(
    dash_base,
    "mcp__edgar-parser-mcp__read_line_item",
    {"lines": [{"line": "us-gaap:Revenues", "label": "Recurring and other revenue"}]},
  )
  assert enriched_dash == {
    "label": "Read statement line item",
    "detail": "PCTY - Recurring and other revenue - FY2022..FY2026",
  }

  dot_base = {"label": "Read statement line item", "detail": "PCTY · Q1 FY2026"}
  enriched_dot = enrich_display_from_result(
    dot_base,
    "read_line_item",
    {"lines": [{"line": "us-gaap:NetIncomeLoss", "label": "Net income"}]},
  )
  assert enriched_dot == {
    "label": "Read statement line item",
    "detail": "PCTY · Net income · Q1 FY2026",
  }

  # Never guesses from line handle when producer supplies no label.
  assert enrich_display_from_result(
    dash_base,
    "read_line_item",
    {"lines": [{"line": "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding"}]},
  ) is None
  # Non-line-item tools emit no redundant completion display.
  assert enrich_display_from_result(
    {"label": "Read filing", "detail": "PCTY"},
    "get_filing_sections",
    {"lines": [{"label": "Revenue"}]},
  ) is None
