from __future__ import annotations

import re
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit


DETAIL_MAX_CHARS = 80

_WHITESPACE_RE = re.compile(r"\s+")
_SKILL_PATH_RE = re.compile(r"(?:^|/)skills/(?:drafts/[^/]+/)?([^/]+?)(?:/SKILL)?\.md$", re.IGNORECASE)
_SLUG_SPLIT_RE = re.compile(r"[_\-.:/\s]+")

_PACK_DOMAINS: tuple[tuple[re.Pattern[str], str], ...] = (
  (re.compile(r"^edgar(?:-|$)", re.IGNORECASE), "filing"),
  (re.compile(r"^portfolio(?:-|$)", re.IGNORECASE), "portfolio"),
  (re.compile(r"^fmp-screening$", re.IGNORECASE), "market screening"),
  (re.compile(r"^(?:fmp(?:-|$)|market(?:-|$))", re.IGNORECASE), "market data"),
  (re.compile(r"^memory(?:-|$)", re.IGNORECASE), "memory"),
  (re.compile(r"^thesis(?:-|$)", re.IGNORECASE), "thesis"),
  (re.compile(r"^(?:model|fms|workbook)(?:-|$)", re.IGNORECASE), "model"),
  (re.compile(r"^forecasting(?:-|$)", re.IGNORECASE), "forecasting"),
  (re.compile(r"^methodology(?:-|$)", re.IGNORECASE), "methodology"),
  (re.compile(r"^(?:research|corpus|transcripts|docs)(?:-|$)", re.IGNORECASE), "research"),
)

# Human reader labels for external MCP tools (portfolio-reads-mcp, market-data-mcp,
# research-corpus-mcp) whose MCP definitions omit `title`.
_FALLBACK_TITLES: dict[str, str] = {
  "get_positions": "Get positions",
  "get_orders": "Get orders",
  "get_portfolio_summary": "Get portfolio summary",
  "get_target_allocation": "Get target allocation",
  "get_allocation_drift": "Check allocation drift",
  "get_exposure_breakdown": "Get exposure breakdown",
  "get_factor_exposures": "Get factor exposures",
  "get_correlation_matrix": "Get correlation matrix",
  "get_drawdown_analysis": "Analyze drawdowns",
  "get_performance_view": "Get performance view",
  "get_attribution": "Analyze return attribution",
  "get_benchmark_comparison": "Compare against benchmark",
  "get_leverage_capacity": "Check leverage capacity",
  "get_cash_balance": "Check cash balance",
  "get_dividend_schedule": "Get dividend schedule",
  "get_tax_lots": "Get tax lots",
  "get_watchlist": "Get watchlist",
  "run_whatif": "Run what-if scenario",
  "preview_rebalance_trades": "Preview rebalance trades",
  "compare_scenarios": "Compare scenarios",
  "run_monte_carlo": "Run Monte Carlo simulation",
  "run_stress_test": "Run stress test",
  "get_risk_score": "Get risk score",
  "get_risk_analysis": "Analyze portfolio risk",
  "get_events_calendar": "Get events calendar",
  "get_portfolio_events_calendar": "Get portfolio events calendar",
  "get_news": "Get market news",
  "get_portfolio_news": "Get portfolio news",
  "get_market_context": "Get market context",
  "get_economic_data": "Get economic data",
  "get_technical_analysis": "Run technical analysis",
  "check_exit_signals": "Check exit signals",
  "get_action_history": "Get action history",
  "get_sector_overview": "Get sector overview",
  "get_institutional_ownership": "Get institutional ownership",
  "get_insider_trades": "Get insider trades",
  "compare_peers": "Compare peers",
  "get_estimate_revisions": "Get estimate revisions",
  "screen_stocks": "Screen stocks",
  "idea_inbox_list": "List idea inbox",
  "idea_inbox_get": "Read idea",
  "idea_inbox_add": "Add idea to inbox",
  "idea_inbox_update": "Update idea",
  "idea_triage_decide": "Record idea decision",
  "thesis_list": "List theses",
  "list_research_files": "List research files",
  "corpus_state": "Check research corpus",
}

# The detail a card shows beside its producer-declared title: which of a call's
# arguments name the thing it acted on. A tool not listed shows its first
# salient argument. The title itself is never derived here; the tool's producer
# declares it (`declared_title`).
_DETAIL_KEYS: dict[str, tuple[str, ...]] = {
  # EDGAR / filings.
  "read_statement": ("ticker", "statement", "period"),
  "read_line_item": ("ticker", "period"),
  "find_line_items": ("ticker", "query", "period"),
  "get_financials": ("ticker", "statement", "quarter+year"),
  "get_filings": ("ticker", "form", "quarter+year"),
  "get_filing_sections": ("ticker", "form", "sections"),
  "get_filing_document": ("ticker", "form", "sections"),
  "search_filing_text": ("ticker", "query", "form"),
  "filings_search": ("ticker", "query"),
  "filings_read": ("ticker", "form"),
  "filings_list": ("ticker", "form"),
  "filings_outline": ("ticker", "form"),
  # Market data.
  "check_market_cap": ("ticker",),
  "get_quote": ("ticker",),
  "describe_market_data_endpoint": ("endpoint",),
  "fetch_company_profile": ("ticker",),
  "fetch_financials": ("ticker", "statement", "period"),
  "list_market_data_endpoints": ("category",),
  "search_companies": ("query",),
  "get_news": ("ticker", "query"),
  "get_market_context": ("ticker", "query"),
  "get_economic_data": ("symbol", "query"),
  "compare_peers": ("ticker", "peer_tickers"),
  "get_estimate_revisions": ("ticker", "period"),
  # Model / spreadsheet work.
  "model_forecast": ("ticker", "scenario"),
  "model_find": ("ticker", "query"),
  "model_values": ("ticker", "range"),
  "model_sensitivity": ("ticker", "scenario"),
  "get_model_insights": ("research_file_id", "model_insights_id"),
  "get_price_target": ("research_file_id", "handoff_id"),
  # Excel add-in.
  "read_cells": ("workbook", "sheet", "range"),
  "write_cells": ("workbook", "sheet", "range"),
  "list_sheets": ("workbook",),
  "get_selection": ("workbook", "sheet"),
  "get_used_range": ("workbook", "sheet"),
  "apply_render_plan": ("sheets",),
  "persist_workbook_update": ("ticker", "sheet"),
  "find_cells": ("query", "sheet"),
  # Portfolio & idea inbox MCP tools.
  "get_positions": ("ticker",),
  "get_orders": ("ticker", "status"),
  "get_portfolio_summary": (),
  "get_target_allocation": ("ticker",),
  "get_allocation_drift": ("ticker",),
  "get_performance_view": ("period", "window"),
  "get_risk_analysis": ("ticker",),
  "get_risk_score": ("ticker",),
  "get_leverage_capacity": (),
  "run_whatif": ("ticker", "scenario"),
  "preview_rebalance_trades": ("ticker",),
  "compare_scenarios": ("scenario",),
  "run_monte_carlo": ("ticker",),
  "run_stress_test": ("scenario",),
  "get_events_calendar": ("ticker", "window"),
  "get_portfolio_events_calendar": ("window",),
  "idea_inbox_list": ("status", "ticker"),
  "idea_inbox_get": ("idea_id", "ticker"),
  "idea_inbox_add": ("ticker", "name"),
  "idea_inbox_update": ("idea_id", "ticker"),
  "idea_triage_decide": ("idea_id", "ticker", "verdict"),
  # Local / orchestration / memory.
  "declare_unit": (),
  "code_execute": (),
  "run_agent": ("agent", "task"),
  "get_agent_result_content": ("content_id",),
  "get_workflow_input_content": ("input_name",),
  "session_query": ("query",),
  "docs_fetch": ("url", "file"),
  "load_tools": (),
  "list_skills": (),
  "transcripts_read": ("ticker", "period"),
  "transcripts_search": ("ticker", "query"),
  "transcripts_list": ("ticker", "period"),
  "transcripts_outline": ("ticker", "period"),
  "memory_write": ("file", "mode"),
  "memory_read": ("file",),
  "memory_recall": ("query", "ticker"),
  "memory_store": ("ticker",),
  "invoke_skill": ("ticker", "task"),
}

_ALIASES: dict[str, tuple[str, ...]] = {
  "agent": ("agent", "agent_name", "skill", "skill_name", "name"),
  "command": ("command", "cmd"),
  "file": ("file", "path", "file_path", "filename", "artifact_path", "source_path"),
  "form": ("form", "form_type", "filing_type", "source"),
  "model": ("model", "model_name", "model_id", "view_model_id"),
  "mode": ("mode", "mutation_mode", "write_mode"),
  "name": ("name", "title"),
  "peer_tickers": ("peer_tickers", "peers", "peer_symbols"),
  "period": ("period", "periods", "fiscal_period", "date", "as_of"),
  "query": ("query", "search", "search_text", "prompt"),
  "range": ("range", "address", "cell_range", "target_range", "source_range"),
  "role": ("role", "statement", "statement_type", "section"),
  "scenario": ("scenario", "scenario_name", "case"),
  "sections": ("sections", "section", "items", "item"),
  "sheet": ("sheet", "sheet_name", "worksheet"),
  "skill": ("skill", "skill_name", "workflow_name"),
  "statement": ("statement", "statement_type", "role"),
  "symbol": ("symbol", "ticker"),
  "task": ("task", "prompt", "message", "description"),
  "task_id": ("task_id", "background_task_id", "run_id"),
  "ticker": ("ticker", "symbol", "company_ticker"),
  "url": ("url", "uri", "href"),
  "workbook": ("workbook", "workbook_name"),
}

_GLOBAL_SALIENT_KEYS: tuple[str, ...] = (
  "ticker",
  "query",
  "file",
  "range",
  "sheet",
  "symbol",
  "url",
  "name",
)


def resolve_display(
  tool_name: str,
  redacted_input: Mapping[str, Any] | None,
  tool_definitions: Iterable[Mapping[str, Any]],
  section_headers: Mapping[str, Mapping[str, str]],
) -> dict[str, str] | None:
  """Return a card's display: the title its producer declared and a detail read from the input.

  The title is the reader label the tool's producer declares as ``title`` on the
  tool definition beside its machine name; a tool whose producer declared none
  has no display. ``section_headers`` maps a tool's name to the heading its
  producer declares for each section key it accepts (`hank/section-headers` in
  the tool's MCP metadata, never on the definition the model is sent); a
  section argument it names reads as that heading, any other as sent.
  """
  canonical = _canonical_tool_name(tool_name)
  declared = _clean_text(_declared_title(tool_definitions, canonical) or "")
  label = declared or _FALLBACK_TITLES.get(canonical, "")
  if not canonical or not label:
    return None

  data = redacted_input if isinstance(redacted_input, Mapping) else {}
  housekeeping = _resolve_housekeeping_display(canonical, label, data)
  if housekeeping is not None:
    return housekeeping

  headers = section_headers.get(canonical) or {}
  detail_keys = _DETAIL_KEYS.get(canonical)
  detail = (
    _build_detail(data, detail_keys, headers) if detail_keys is not None else _first_salient_detail(data)
  )

  display = {"label": label}
  if detail:
    display["detail"] = detail
  return display


def _humanize_slug(raw: str) -> str:
  cleaned = re.sub(r"\.md$", "", raw.strip(), flags=re.IGNORECASE)
  return _SLUG_SPLIT_RE.sub(" ", cleaned).strip().lower()


def _pack_domain(pack: str) -> str:
  cleaned = pack.strip()
  for pattern, domain in _PACK_DOMAINS:
    if pattern.search(cleaned):
      return domain
  return _humanize_slug(cleaned) or "research"


def _extract_skill_slug_from_path(value: str | None) -> str | None:
  if not value:
    return None
  normalized = value.replace("\\", "/").strip()
  match = _SKILL_PATH_RE.search(normalized)
  return match.group(1) if match else None


def _resolve_housekeeping_display(
  canonical: str,
  declared_label: str,
  data: Mapping[str, Any],
) -> dict[str, str] | None:
  if canonical == "declare_unit":
    label = (
      declared_label
      if declared_label not in {"Name unit of work", "Declare unit"}
      else "Scope request"
    )
    return {"label": label}

  if canonical == "load_tools":
    raw_packs = data.get("pack") if "pack" in data else data.get("packs")
    packs: list[str] = []
    if isinstance(raw_packs, str) and raw_packs.strip():
      packs = [raw_packs.strip()]
    elif isinstance(raw_packs, (list, tuple)):
      packs = [str(item).strip() for item in raw_packs if isinstance(item, str) and item.strip()]
    domains: list[str] = []
    for pack in packs:
      domain = _pack_domain(pack)
      if domain not in domains:
        domains.append(domain)
    if domains:
      return {"label": f"Load {' and '.join(domains)} tools"}
    if declared_label in {"Prepare research tools", "Load tools"}:
      return {"label": "Load research tools"}
    return {"label": declared_label}

  if canonical == "invoke_skill":
    raw_skill = _lookup_text(data, "skill")
    skill_from_path = _extract_skill_slug_from_path(raw_skill)
    skill_words = _humanize_slug(skill_from_path or raw_skill or "")
    label = f"Open {skill_words} workflow" if skill_words else "Open workflow"
    detail_parts: list[str] = []
    raw_section = data.get("section")
    if isinstance(raw_section, str) and raw_section.strip() and raw_section.strip().lower() != "full":
      detail_parts.append(_humanize_slug(raw_section))
    ticker = _lookup_text(data, "ticker")
    if ticker:
      detail_parts.append(ticker)
    task = _lookup_text(data, "task")
    if task and not detail_parts:
      detail_parts.append(task)
    display = {"label": label}
    if detail_parts:
      display["detail"] = _truncate_detail(" - ".join(detail_parts))
    return display

  if canonical in {"memory_read", "file_read", "read_file", "read", "docs_fetch"}:
    file_val = _lookup_text(data, "file") or (
      str(data["note_path"]).strip()
      if isinstance(data.get("note_path"), str) and str(data["note_path"]).strip()
      else None
    )
    skill_slug = _extract_skill_slug_from_path(file_val)
    if skill_slug:
      skill_words = _humanize_slug(skill_slug)
      return {"label": f"Open {skill_words} workflow" if skill_words else "Open workflow"}

  return None


def _declared_title(tool_definitions: Iterable[Mapping[str, Any]], canonical: str) -> str | None:
  for definition in tool_definitions:
    if _canonical_tool_name(str(definition.get("name") or "")) == canonical:
      title = definition.get("title")
      return title if isinstance(title, str) else None
  return None


def _canonical_tool_name(tool_name: str) -> str:
  value = str(tool_name or "").strip()
  if value.startswith("mcp__"):
    parts = value.split("__", 2)
    if len(parts) == 3:
      value = parts[2]
  return value.strip()


def _build_detail(
  data: Mapping[str, Any],
  keys: tuple[str, ...],
  section_headers: Mapping[str, str],
) -> str | None:
  parts: list[str] = []
  seen: set[str] = set()
  for key in keys:
    value = _section_text(data, section_headers) if key == "sections" else _lookup_text(data, key)
    if not value:
      continue
    normalized = value.casefold()
    if normalized in seen:
      continue
    seen.add(normalized)
    parts.append(value)
  if not parts:
    return None
  return _truncate_detail(" - ".join(parts))


def _first_salient_detail(data: Mapping[str, Any]) -> str | None:
  for key in _GLOBAL_SALIENT_KEYS:
    value = _lookup_text(data, key)
    if value:
      return _truncate_detail(value)
  return None


def _lookup_text(data: Mapping[str, Any], key: str) -> str | None:
  if key == "quarter+year":
    return _format_quarter_year(data)
  aliases = _ALIASES.get(key, (key,))
  for alias in aliases:
    if alias not in data:
      continue
    value = _format_value(alias, data.get(alias))
    if value:
      return value
  return None


def _section_text(data: Mapping[str, Any], section_headers: Mapping[str, str]) -> str | None:
  """The sections a call names, each as the heading its producer declares for that key."""
  for alias in _ALIASES["sections"]:
    if alias not in data:
      continue
    raw = data.get(alias)
    if isinstance(raw, (list, tuple)):
      named: Any = [_section_heading(item, section_headers) for item in raw]
    else:
      named = _section_heading(raw, section_headers)
    value = _format_value(alias, named)
    if value:
      return value
  return None


def _section_heading(value: Any, section_headers: Mapping[str, str]) -> Any:
  if isinstance(value, str):
    return section_headers.get(value.strip(), value)
  return value


# A call that asked for the fiscal year (`full_year_mode`, or a `date_type` of FY) names that
# year; its quarter argument only addresses the annual filing. A quarter reads as one only
# when a quarter was asked.
def _format_quarter_year(data: Mapping[str, Any]) -> str | None:
  quarter = _lookup_raw(data, ("quarter", "fiscal_quarter"))
  year = _lookup_raw(data, ("year", "fiscal_year"))
  if quarter is None and year is None:
    return _lookup_text(data, "period")
  year_text = _format_value("year", year) if year is not None else None
  full_year = data.get("full_year_mode") is True or str(data.get("date_type") or "").strip().upper() == "FY"
  if full_year and year_text:
    return f"FY {year_text}"
  quarter_text = _format_value("quarter", quarter) if quarter is not None else None
  if quarter_text and quarter_text.isdigit():
    quarter_text = f"Q{quarter_text}"
  parts = [part for part in (quarter_text, year_text) if part]
  return " ".join(parts) if parts else None


def _lookup_raw(data: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
  for key in keys:
    if key in data and data.get(key) is not None:
      return data.get(key)
  return None


def _format_value(key: str, value: Any) -> str | None:
  if value is None:
    return None
  if key in {"url", "uri", "href"}:
    return _format_url(value)
  if isinstance(value, bool):
    return "true" if value else "false"
  if isinstance(value, (int, float)):
    text = str(value)
  elif isinstance(value, str):
    text = value.strip()
  elif isinstance(value, (list, tuple)):
    parts = [part for item in value[:3] if (part := _format_value(key, item))]
    text = ", ".join(parts)
    if len(value) > 3 and text:
      text = f"{text}, ..."
  elif isinstance(value, Mapping):
    text = ""
    for nested_key in ("name", "label", "title", "id"):
      nested_text = _format_value(nested_key, value.get(nested_key))
      if nested_text:
        text = nested_text
        break
  else:
    text = str(value).strip()
  text = _clean_text(text)
  if key in {"ticker", "symbol", "company_ticker"}:
    text = text.upper()
  return text or None


def _format_url(value: Any) -> str | None:
  raw = str(value or "").strip()
  if not raw:
    return None
  parsed = urlsplit(raw)
  if not parsed.scheme or not parsed.netloc:
    path = raw.split("?", 1)[0].split("#", 1)[0]
    return _truncate_detail(path)

  origin = f"{parsed.scheme}://{parsed.netloc}"
  path = parsed.path or ""
  if not path or path == "/":
    return origin
  max_path = max(0, DETAIL_MAX_CHARS - len(origin))
  if max_path <= 4:
    return _truncate_detail(origin)
  if len(path) > max_path:
    path = path[: max_path - 3].rstrip("/") + "..."
  return _truncate_detail(f"{origin}{path}")


def _clean_text(value: str) -> str:
  text = _WHITESPACE_RE.sub(" ", value).strip()
  text = re.sub(r"\s+([,.;:!?])", r"\1", text)
  return text


def _truncate_detail(value: str) -> str:
  text = _clean_text(value)
  if len(text) <= DETAIL_MAX_CHARS:
    return text
  return text[: DETAIL_MAX_CHARS - 3].rstrip() + "..."


_LINE_LABEL_TOOLS = frozenset({"read_line_item"})


def _producer_concept_label(result: Any) -> str | None:
  """Read a producer-declared line or concept label from a line-item result, never guessing."""
  if not isinstance(result, Mapping):
    return None
  lines = result.get("lines")
  if isinstance(lines, list):
    labels = [
      cleaned
      for line in lines
      if isinstance(line, Mapping)
      and isinstance(line.get("label"), str)
      and (cleaned := _clean_text(line["label"]))
    ]
    if labels:
      return _format_value("label", labels)
  top_label = result.get("concept_label")
  if isinstance(top_label, str):
    cleaned = _clean_text(top_label)
    if cleaned:
      return cleaned
  facts = result.get("facts")
  if isinstance(facts, list):
    for fact in facts:
      if not isinstance(fact, Mapping):
        continue
      fact_label = fact.get("concept_label")
      if isinstance(fact_label, str):
        cleaned = _clean_text(fact_label)
        if cleaned:
          return cleaned
  return None


def enrich_display_from_result(
  display: Mapping[str, str] | None,
  tool_name: str,
  result: Any,
) -> dict[str, str] | None:
  """Enrich a start-time tool card display with producer-declared completion metadata.

  Only returns a new display dict when the producer result adds a declared
  line or concept label for line-item reads (``read_line_item``);
  returns ``None`` otherwise so other completions emit no redundant display.
  """
  if not display or not isinstance(display.get("label"), str):
    return None
  canonical = _canonical_tool_name(tool_name)
  if canonical not in _LINE_LABEL_TOOLS:
    return None
  concept_label = _producer_concept_label(result)
  if not concept_label:
    return None
  existing_detail = _clean_text(str(display.get("detail") or ""))
  if existing_detail:
    if concept_label.lower() in existing_detail.lower():
      return None
    parts = [part.strip() for part in existing_detail.split("·") if part.strip()]
    if len(parts) >= 2:
      new_detail = _truncate_detail(" · ".join([parts[0], concept_label, *parts[1:]]))
    else:
      dash_parts = [part.strip() for part in existing_detail.split(" - ") if part.strip()]
      if len(dash_parts) >= 2:
        new_detail = _truncate_detail(" - ".join([dash_parts[0], concept_label, *dash_parts[1:]]))
      else:
        new_detail = _truncate_detail(f"{existing_detail} · {concept_label}")
  else:
    new_detail = _truncate_detail(concept_label)
  return {"label": display["label"], "detail": new_detail}


__all__ = ["DETAIL_MAX_CHARS", "enrich_display_from_result", "resolve_display"]
