"""Gateway-local reader for the declarative ``source_identity`` descriptors.

The dispatch record settles at the tool boundary inside ``agent_gateway``,
which never imports product policy modules (policy reads go through
:mod:`hank_model_transport.policy_imports` explicit application binding). The api-side extraction
chain in ``agent.shared.citation_source_extractors`` therefore cannot be
called from here, so :mod:`agent_gateway.tool_dispatch_declarations` declares
*what* a tool's source identity looks like and this module interprets that
declaration.

Only the identity triple survives the boundary — ``document_id``,
``source_kind`` and ``source_url`` — because that is exactly the compaction
the evidence fold consumes (the api side compacts to the same triple before
emitting a ``source_observation`` block).  Everything the api extractors also
compute (offsets, snippets, citation readiness, raw citation items) belongs to
the citation-minting path and is deliberately not duplicated here.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import hashlib
from itertools import chain
import logging
import re
from typing import Any

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Canonical identity vocabulary (single canonical owner for accepted live EDGAR
# forms; ``research.source_identity`` imports ``CANONICAL_LIVE_EDGAR_FORMS`` and
# ``LIVE_EDGAR_DOCUMENT_ID_RE`` from here because ``agent_gateway`` never
# imports ``api``).
# --------------------------------------------------------------------------

SEC_ACCESSION_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
CANONICAL_EDGAR_DOCUMENT_ID_RE = re.compile(r"^edgar:(\d{10}-\d{2}-\d{6})$")
CANONICAL_EDGAR_DOCUMENT_FILE_ID_RE = re.compile(
  r"^edgar:(\d{10}-\d{2}-\d{6})/[A-Za-z0-9._-]+\.[A-Za-z0-9]+$"
)
EDGAR_DOCUMENT_ID_WITH_LOCATOR_RE = re.compile(
  r"^edgar:(\d{10}-\d{2}-\d{6})(?::.+)$", re.IGNORECASE
)
CANONICAL_LIVE_EDGAR_FORMS: tuple[str, ...] = (
  "10-K",
  "10-K/A",
  "10-KT",
  "10-KT/A",
  "10-Q",
  "10-Q/A",
  "10-QT",
  "10-QT/A",
  "8-K",
  "8-K/A",
  "20-F",
  "20-F/A",
  "40-F",
  "40-F/A",
  "6-K",
  "6-K/A",
  "DEF14A",
  "DEF 14A",
  "DEF14A/A",
  "DEF 14A/A",
  "DEFR14A",
  "DEFA14A",
  "S-1",
  "S-1/A",
  "S-1MEF",
  "F-1",
  "F-1/A",
  "F-1MEF",
  "424B4",
  "424B1",
  "3",
  "3/A",
  "4",
  "4/A",
  "5",
  "5/A",
  "13F-HR",
  "13F-HR/A",
  "SC 13D",
  "SC 13D/A",
  "SC 13G",
  "SC 13G/A",
  "SCHEDULE 13D",
  "SCHEDULE 13D/A",
  "SCHEDULE 13G",
  "SCHEDULE 13G/A",
)
_LIVE_EDGAR_FORM_PATTERN = "|".join(
  re.escape(form) for form in sorted(CANONICAL_LIVE_EDGAR_FORMS, key=len, reverse=True)
)
LIVE_EDGAR_DOCUMENT_ID_RE = re.compile(
  rf"^edgar:(?:[A-Z]{{1,16}}|\d{{10}}):(?:{_LIVE_EDGAR_FORM_PATTERN}):(\d{{10}}-\d{{2}}-\d{{6}})(?::.+)?$",
  re.IGNORECASE,
)
CANONICAL_TRANSCRIPT_DOCUMENT_ID_RE = re.compile(
  r"^fmp_transcripts:[A-Z][A-Z0-9.-]{0,15}_[0-9]{4}-Q[1-4]$"
)
CANONICAL_DOC_DOCUMENT_ID_RE = re.compile(r"^doc:[0-9a-f]{32}$")
CANONICAL_WEB_DOCUMENT_ID_RE = re.compile(r"^web:([0-9a-fA-F]{64})$")
HANDLE_ELIGIBLE_SANDBOX_COMPUTATION_FUNCTIONS = frozenset(
  {"load_statements", "render_sourced_table"}
)
SANDBOX_COMPUTATION_DOCUMENT_ID_PREFIX = "sandbox:"

_CANONICAL_EDGAR_DOCUMENT_ACCESSION_RE = re.compile(
  r"^edgar:(\d{10}-\d{2}-\d{6})(?:/[A-Za-z0-9._-]+\.[A-Za-z0-9]+)?$"
)


def _text(value: Any) -> str | None:
  if value is None:
    return None
  normalized = str(value).strip()
  return normalized or None


def _required_str(value: Any) -> str | None:
  if value is None:
    return None
  text = str(value).strip()
  return text or None


def sandbox_computation_document_id(function: str, output_sha256: str) -> str:
  """Mint the stable document id for one sandbox computation result."""

  return (
    f"{SANDBOX_COMPUTATION_DOCUMENT_ID_PREFIX}{function}:"
    f"sha={output_sha256[:12]}"
  )


def sandbox_computation_source_rows(
  result: Any,
) -> tuple[tuple[str, dict[str, Any]], ...]:
  """Return eligible computation document ids with normalized sidecars."""

  if not isinstance(result, dict):
    return ()
  if result.get("return_code") != 0 or result.get("timed_out"):
    return ()
  computations = result.get("computations")
  if not isinstance(computations, list) or not computations:
    return ()

  rows: list[tuple[str, dict[str, Any]]] = []
  for entry in computations:
    if not isinstance(entry, dict):
      continue
    function = _required_str(entry.get("function"))
    if function not in HANDLE_ELIGIBLE_SANDBOX_COMPUTATION_FUNCTIONS:
      continue
    output_hash = _required_str(entry.get("output_sha256"))
    tool_version = _required_str(entry.get("tool_version"))
    if not output_hash or not tool_version:
      continue
    normalized_entry = dict(entry)
    normalized_entry.update({
      "function": function,
      "output_sha256": output_hash,
      "tool_version": tool_version,
    })
    rows.append((
      sandbox_computation_document_id(function, output_hash),
      normalized_entry,
    ))
  return tuple(rows)


def _optional_str(value: Any) -> str | None:
  if value is None:
    return None
  text = str(value)
  return text if text != "" else None


def _first_present(*values: Any) -> Any:
  for value in values:
    if value is None or value == "":
      continue
    return value
  return None


def _first_non_empty_field_text(payload: Mapping[str, Any], *keys: str) -> str | None:
  for key in keys:
    value = _optional_str(payload.get(key))
    if value:
      return value
  return None


def canonicalize_filing_document_id(value: Any) -> str | None:
  normalized = _text(value)
  if normalized is None:
    return None
  if SEC_ACCESSION_RE.fullmatch(normalized):
    return f"edgar:{normalized}"
  if CANONICAL_EDGAR_DOCUMENT_ID_RE.fullmatch(normalized) is not None:
    return normalized
  if CANONICAL_EDGAR_DOCUMENT_FILE_ID_RE.fullmatch(normalized) is not None:
    return normalized
  match = EDGAR_DOCUMENT_ID_WITH_LOCATOR_RE.fullmatch(normalized)
  if match is not None:
    return f"edgar:{match.group(1)}"
  match = LIVE_EDGAR_DOCUMENT_ID_RE.fullmatch(normalized)
  if match is not None:
    return f"edgar:{match.group(1)}"
  return None


def canonicalize_transcript_document_id(value: Any) -> str | None:
  normalized = _text(value)
  if normalized is None:
    return None
  return (
    normalized
    if CANONICAL_TRANSCRIPT_DOCUMENT_ID_RE.fullmatch(normalized)
    else None
  )


def canonicalize_doc_document_id(value: Any) -> str | None:
  normalized = _text(value)
  if normalized is None:
    return None
  return normalized if CANONICAL_DOC_DOCUMENT_ID_RE.fullmatch(normalized) else None


def canonicalize_web_document_id(value: Any) -> str | None:
  normalized = _text(value)
  if normalized is None:
    return None
  match = CANONICAL_WEB_DOCUMENT_ID_RE.fullmatch(normalized)
  if match is None:
    return None
  return f"web:{match.group(1).lower()}"


def normalize_citation_document_id(source_kind: Any, document_id: Any) -> str | None:
  normalized_kind = str(source_kind or "").strip().lower()
  normalized_id = _text(document_id)
  if normalized_id is None:
    return None
  if normalized_kind == "vendor":
    return normalized_id if normalized_id.lower().startswith("fmp:") else None
  if normalized_kind == "web":
    return canonicalize_web_document_id(normalized_id)
  if "transcript" in normalized_kind:
    return canonicalize_transcript_document_id(normalized_id)
  if normalized_kind in {"document", "doc"}:
    return canonicalize_doc_document_id(normalized_id)
  if normalized_kind in {
    "filing",
    "edgar",
    "filing_document",
    "filing_evidence",
    "section_text",
    "concept_citation",
  }:
    return canonicalize_filing_document_id(normalized_id)
  return (
    canonicalize_filing_document_id(normalized_id)
    or canonicalize_transcript_document_id(normalized_id)
    or canonicalize_doc_document_id(normalized_id)
    or canonicalize_web_document_id(normalized_id)
  )


# --------------------------------------------------------------------------
# Shared shape helpers
# --------------------------------------------------------------------------


def _as_mapping(value: Any) -> dict[str, Any]:
  return dict(value) if isinstance(value, Mapping) else {}


def _identity(
  *,
  document_id: Any,
  source_kind: Any,
  source_url: Any = None,
) -> dict[str, Any] | None:
  """Build one compacted identity record, rejecting malformed identities."""

  document_text = _required_str(document_id)
  kind_text = _required_str(source_kind)
  if not document_text or not kind_text:
    return None
  record: dict[str, Any] = {
    "document_id": document_text,
    "source_kind": kind_text,
  }
  url_text = _required_str(source_url)
  if url_text:
    record["source_url"] = url_text
  return record


def _source_url_from_payload(
  *payloads: Mapping[str, Any],
  prefer_url: bool = True,
) -> str | None:
  keys = (
    ("url", "source_url", "sourceUrl", "filing_url", "filingUrl")
    if prefer_url
    else ("source_url", "sourceUrl", "filing_url", "filingUrl", "url")
  )
  for payload in payloads:
    value = _first_non_empty_field_text(payload, *keys)
    if value:
      return value
  return None


def _normalize_search_hit_source_kind(
  value: str | None,
  *,
  default_source_kind: str,
  preserve_unknown: bool,
) -> str:
  default_kind = str(default_source_kind or "").strip() or "filing"
  raw = str(value or "").strip()
  if not raw:
    return default_kind
  normalized = raw.lower().replace("-", "_")
  default_normalized = default_kind.lower().replace("-", "_")
  if normalized == default_normalized:
    return default_kind
  if default_normalized == "filing" and normalized in {
    "edgar",
    "sec",
    "sec_edgar",
    "sec_filings",
    "filings",
  }:
    return "filing"
  if default_normalized == "transcript" and normalized in {
    "earnings_call",
    "earnings_transcript",
    "fmp_transcripts",
    "transcripts",
  }:
    return "transcript"
  return raw if preserve_unknown else default_kind


def _search_hit_source_kind(
  hit: Mapping[str, Any],
  *,
  default_source_kind: str,
) -> str:
  explicit = _optional_str(hit.get("source_kind"))
  if explicit:
    return _normalize_search_hit_source_kind(
      explicit,
      default_source_kind=default_source_kind,
      preserve_unknown=True,
    )
  return _normalize_search_hit_source_kind(
    _optional_str(hit.get("source")),
    default_source_kind=default_source_kind,
    preserve_unknown=False,
  )


# --------------------------------------------------------------------------
# Parser identity resolution
# --------------------------------------------------------------------------


def _filing_accession_component(document_id: str | None) -> str | None:
  canonical = canonicalize_filing_document_id(document_id)
  if canonical is None:
    return None
  match = _CANONICAL_EDGAR_DOCUMENT_ACCESSION_RE.fullmatch(canonical)
  return match.group(1) if match is not None else None


def _more_specific_filing_document_id(first: str, second: str) -> str:
  if "/" in first:
    return first
  if "/" in second:
    return second
  return first


def _parser_document_id(
  raw_document_id: str | None,
  accession: str | None,
) -> str | None:
  accession_document_id = canonicalize_filing_document_id(accession)
  raw_canonical_id = canonicalize_filing_document_id(raw_document_id)
  if accession_document_id is not None and raw_canonical_id is not None:
    accession_component = _filing_accession_component(accession_document_id)
    raw_component = _filing_accession_component(raw_canonical_id)
    if (
      accession_component is None
      or raw_component is None
      or accession_component != raw_component
    ):
      return None
    return _more_specific_filing_document_id(raw_canonical_id, accession_document_id)
  return accession_document_id or raw_canonical_id


def _consistent_parser_document_id(*payloads: Mapping[str, Any]) -> str | None:
  resolved: str | None = None
  saw_identity = False
  for payload in payloads:
    raw_document_id = _optional_str(payload.get("document_id"))
    accession = _optional_str(payload.get("accession"))
    if raw_document_id is None and accession is None:
      continue
    saw_identity = True
    candidate = _parser_document_id(raw_document_id, accession)
    if candidate is None:
      return None
    if resolved is None:
      resolved = candidate
      continue
    resolved = _parser_document_id(candidate, resolved)
    if resolved is None:
      return None
  return resolved if saw_identity else None


def _source_id_token(value: Any) -> str:
  text = str(value or "").strip()
  token = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")
  return token or "unknown"


def _period_from_query(query: Mapping[str, Any]) -> str | None:
  year = query.get("year")
  quarter = query.get("quarter")
  if year is None or quarter is None:
    return None
  return f"{year}-Q{quarter}"


def _parser_fallback_document_id(
  item: Mapping[str, Any],
  filing: Mapping[str, Any],
  query: Mapping[str, Any],
) -> str | None:
  ticker = _optional_str(
    _first_present(item.get("ticker"), filing.get("ticker"), query.get("ticker"))
  )
  period = _optional_str(
    _first_present(
      item.get("fiscal_period"),
      item.get("period"),
      _period_from_query(query),
    )
  )
  form_type = _optional_str(
    _first_present(
      item.get("form_type"),
      item.get("filing_type"),
      filing.get("form_type"),
      filing.get("form"),
      query.get("form_type"),
    )
  )
  if not ticker or not (period or form_type):
    return None
  parts = [
    "parser-filing",
    _source_id_token(ticker),
    _source_id_token(form_type or "unknown-form"),
  ]
  if period:
    parts.append(_source_id_token(period))
  return ":".join(parts)


def _first_source_citation(item: Mapping[str, Any]) -> dict[str, Any]:
  citations = item.get("source_citations")
  if not isinstance(citations, list):
    return {}
  for citation in citations:
    if isinstance(citation, Mapping):
      return dict(citation)
  return {}


def _parser_item_identity(
  item: Mapping[str, Any],
  *,
  default_source_kind: str,
  filing: Mapping[str, Any] | None = None,
  query: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
  filing = filing or {}
  query = query or {}
  nested_citation = _first_source_citation(item)

  accession = _optional_str(
    _first_present(
      item.get("accession"),
      nested_citation.get("accession"),
      filing.get("accession"),
      query.get("accession"),
    )
  )
  raw_document_id = _optional_str(
    _first_present(item.get("document_id"), nested_citation.get("document_id"))
  )
  document_id = _parser_document_id(raw_document_id, accession)
  if document_id is None:
    if raw_document_id is not None or accession is not None:
      return None
    document_id = _parser_fallback_document_id(item, filing, query)
  if document_id is None:
    return None

  source_url = _optional_str(
    _first_present(
      item.get("source_url"),
      item.get("document_url"),
      item.get("filing_url"),
      item.get("url"),
      nested_citation.get("source_url"),
      nested_citation.get("document_url"),
      nested_citation.get("filing_url"),
      nested_citation.get("url"),
      filing.get("filing_url"),
      filing.get("url"),
    )
  )
  return _identity(
    document_id=document_id,
    source_kind=_optional_str(item.get("source_kind")) or default_source_kind,
    source_url=source_url,
  )


# --------------------------------------------------------------------------
# Metric identity resolution
# --------------------------------------------------------------------------


def _metric_citation_items(
  match: Mapping[str, Any],
) -> list[tuple[str | None, Mapping[str, Any]]]:
  citations = match.get("citations")
  if isinstance(citations, Mapping):
    return [
      (_optional_str(key), citation)
      for key, citation in citations.items()
      if isinstance(citation, Mapping)
    ]
  if isinstance(citations, list):
    return [(None, citation) for citation in citations if isinstance(citation, Mapping)]
  citation = match.get("citation")
  return [(None, citation)] if isinstance(citation, Mapping) else []


def _metric_document_id(
  citation: Mapping[str, Any],
  *,
  source_kind: str,
) -> str | None:
  document_ids: list[str] = []
  for key in ("document_id", "source_id", "accession"):
    raw = _optional_str(citation.get(key))
    if raw is None:
      continue
    normalized = normalize_citation_document_id(source_kind, raw)
    if normalized is None:
      return None
    document_ids.append(normalized)
  if not document_ids:
    return None
  first = document_ids[0]
  if any(document_id != first for document_id in document_ids[1:]):
    return None
  return first


# --------------------------------------------------------------------------
# Descriptor readers
# --------------------------------------------------------------------------


def _read_web_fetch(result: Mapping[str, Any]) -> list[dict[str, Any]]:
  raw_results = result.get("results")
  items: list[Mapping[str, Any]] = (
    [item for item in raw_results if isinstance(item, Mapping)]
    if isinstance(raw_results, list)
    else [result]
  )
  records: list[dict[str, Any]] = []
  for item in items:
    final_url = _required_str(item.get("final_url"))
    content_hash = _required_str(item.get("content_hash"))
    text = _optional_str(item.get("text"))
    if not final_url or not content_hash or not text:
      continue
    digest = hashlib.sha256(final_url.encode("utf-8")).hexdigest()
    record = _identity(
      document_id=f"web:{digest}",
      source_kind="web",
      source_url=final_url,
    )
    if record is not None:
      records.append(record)
  return records

def _read_search_hits(
  result: Mapping[str, Any],
  descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  container = str(descriptor.get("container") or "hits")
  default_source_kind = str(descriptor.get("default_source_kind") or "filing")
  value = result.get(container)
  if not isinstance(value, list) or not value:
    return []
  identities: list[dict[str, Any]] = []
  for hit in value:
    if not isinstance(hit, Mapping):
      continue
    document_id = _required_str(hit.get("document_id"))
    if document_id is None:
      continue
    document_id = normalize_citation_document_id(default_source_kind, document_id)
    if document_id is None:
      continue
    record = _identity(
      document_id=document_id,
      source_kind=_search_hit_source_kind(
        hit,
        default_source_kind=default_source_kind,
      ),
      source_url=_optional_str(hit.get("source_url")),
    )
    if record is not None:
      identities.append(record)
  return identities


def _read_documents(
  result: Mapping[str, Any],
  descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  container = str(descriptor.get("container") or "documents")
  source_kind = str(descriptor.get("source_kind") or "filing")
  value = result.get(container)
  if not isinstance(value, list) or not value:
    return []
  identities: list[dict[str, Any]] = []
  for document in value:
    if not isinstance(document, Mapping):
      continue
    document_id = _required_str(document.get("document_id"))
    if document_id is None:
      continue
    document_id = normalize_citation_document_id(source_kind, document_id)
    if document_id is None:
      continue
    record = _identity(
      document_id=document_id,
      source_kind=source_kind,
      source_url=_source_url_from_payload(document, prefer_url=False),
    )
    if record is not None:
      identities.append(record)
  return identities


def _read_single_document(
  result: Mapping[str, Any],
  descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  source_kind = str(descriptor.get("source_kind") or "filing")
  document_id = _required_str(result.get("document_id"))
  if document_id is None:
    return []
  document_id = normalize_citation_document_id(source_kind, document_id)
  if document_id is None:
    return []
  record = _identity(
    document_id=document_id,
    source_kind=source_kind,
    source_url=_source_url_from_payload(result),
  )
  return [record] if record is not None else []


def _read_parser_items(
  result: Mapping[str, Any],
  descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  container = str(descriptor.get("container") or "hits")
  default_source_kind = str(descriptor.get("default_source_kind") or "filing")
  value = result.get(container)
  if not isinstance(value, list) or not value:
    return []
  identities: list[dict[str, Any]] = []
  for item in value:
    if not isinstance(item, Mapping):
      continue
    record = _parser_item_identity(item, default_source_kind=default_source_kind)
    if record is not None:
      identities.append(record)
  return identities


def _read_parser_document(result: Mapping[str, Any]) -> list[dict[str, Any]]:
  filing = _as_mapping(result.get("filing"))
  query = _as_mapping(result.get("query"))
  record = _parser_item_identity(
    result,
    default_source_kind="filing_document",
    filing=filing,
    query=query,
  )
  return [record] if record is not None else []


def _read_parser_filings(result: Mapping[str, Any]) -> list[dict[str, Any]]:
  filings = result.get("filings")
  if not isinstance(filings, list) or not filings:
    return []
  query = {
    "ticker": result.get("ticker"),
    "year": result.get("year"),
    "quarter": result.get("quarter"),
  }
  identities: list[dict[str, Any]] = []
  for filing in filings:
    if not isinstance(filing, Mapping):
      continue
    document_id = _consistent_parser_document_id(filing)
    if document_id is None:
      continue
    item = {**dict(filing), "document_id": document_id, "source_kind": "filing"}
    record = _parser_item_identity(
      item,
      default_source_kind="filing",
      filing=filing,
      query=query,
    )
    if record is not None:
      identities.append(record)
  return identities


def _read_parser_filing_sections(result: Mapping[str, Any]) -> list[dict[str, Any]]:
  sections = result.get("sections")
  if not isinstance(sections, Mapping) or not sections:
    return []
  filing = _as_mapping(result.get("filing"))
  query = {
    "ticker": result.get("ticker"),
    "year": result.get("year"),
    "quarter": result.get("quarter"),
    "form_type": _first_present(result.get("filing_type"), result.get("form")),
  }
  identities: list[dict[str, Any]] = []
  for raw_section_key, section_payload in sections.items():
    section_key = _required_str(raw_section_key)
    if section_key is None or not isinstance(section_payload, Mapping):
      continue
    document_id = _consistent_parser_document_id(result, filing, section_payload)
    if document_id is None:
      continue
    raw_section_text = section_payload.get("text")
    section_text = raw_section_text if isinstance(raw_section_text, str) else None
    if section_text is not None and not section_text.strip():
      section_text = None
    if section_text is not None:
      content_sha256 = hashlib.sha256(section_text.encode("utf-8")).hexdigest()
      declared_content_sha256 = _optional_str(section_payload.get("content_sha256"))
      if (
        declared_content_sha256 is not None
        and declared_content_sha256 != content_sha256
      ):
        continue
    item = {
      **dict(section_payload),
      "document_id": document_id,
      "source_kind": "section_text",
    }
    record = _parser_item_identity(
      item,
      default_source_kind="section_text",
      filing=filing,
      query=query,
    )
    if record is not None:
      identities.append(record)
  return identities


def metric_citation_source_rows(
  items: Iterable[Any],
) -> Iterator[tuple[Mapping[str, Any], str | None, Mapping[str, Any], dict[str, Any]]]:
  """Convert parser citations once; consumers add presentation to these identities."""
  for match in items:
    if not isinstance(match, Mapping):
      continue
    for citation_key, citation in _metric_citation_items(match):
      source_kind = _optional_str(citation.get("source_kind")) or "xbrl_fact"
      document_id = _metric_document_id(citation, source_kind=source_kind)
      if document_id is None:
        continue
      identity = _identity(
        document_id=document_id,
        source_kind=source_kind,
        source_url=_source_url_from_payload(citation),
      )
      if identity is not None:
        yield match, citation_key, citation, identity


def financial_read_source_rows(
  result: Mapping[str, Any],
) -> Iterator[tuple[tuple[int, int, int | None], Mapping[str, Any], Mapping[str, Any], dict[str, Any], dict[str, Any]]]:
  """Resolve shared producer citation fields without substituting request identity."""
  filing = result.get("filing") or {}
  statement = result.get("statement") or {}
  shared = statement.get("cited_fields") or {}
  columns = result.get("columns") or []
  for row_index, row in enumerate(result.get("rows") or result.get("lines") or []):
    if row.get("abstract"):
      continue
    for column_index, cell in enumerate(row.get("cells") or []):
      operands = (cell.get("derived") or {}).get("operands")
      if not operands and (
        cell.get("state") in ("not_reported", "unbound_blank")
        or (
          cell.get("printed") is None
          and cell.get("value") is None
          and not cell.get("citation")
          and not cell.get("fact_id")
        )
      ):
        continue
      column = columns[column_index] if column_index < len(columns) else {}
      by_column = next((
        item for item in shared.get("by_column", [])
        if item.get("printed_column") == column.get("printed_column")
      ), {})
      citation = {
        **{key: value for key, value in shared.items() if key in ("accession", "document_url")},
        **{key: value for key, value in by_column.items() if key in ("accession", "document_url")},
        **column,
        **(cell.get("citation") or {}),
      }
      # A line-item column owns its document; the final filing in a range does not.
      if "rows" in result:
        citation.setdefault("accession", filing.get("accession"))
        citation.setdefault("document_url", filing.get("document_url"))
      if filing.get("filing_date"):
        cell_accession = citation.get("accession")
        filing_accession = filing.get("accession")
        if "rows" in result and (not cell_accession or cell_accession == filing_accession):
          citation.setdefault("filing_date", filing.get("filing_date"))
        elif cell_accession and cell_accession == filing_accession:
          citation.setdefault("filing_date", filing.get("filing_date"))
      citation.setdefault("form", filing.get("form"))
      citation.setdefault("fact_id", cell.get("fact_id"))
      bound = cell.get("bound_fact") or {}
      if bound.get("period"):
        period = bound["period"]
        if period.get("kind") == "instant":
          citation.update(date_type="instant", period_end=period.get("instant"))
        elif period.get("kind") == "duration":
          citation.update(date_type="duration", period_start=period.get("start"), period_end=period.get("end"))
        else:
          raise ValueError("bound fact period has invalid kind")
        citation["fiscal_period"] = f"{citation['date_type']} {citation['period_end']}"
      operands = (cell.get("derived") or {}).get("operands")
      if operands:
        candidates = []
        for index, operand in enumerate(operands):
          operand_citation = dict(operand)
          if (
            filing.get("filing_date")
            and operand_citation.get("accession")
            and operand_citation.get("accession") == filing.get("accession")
          ):
            operand_citation.setdefault("filing_date", filing.get("filing_date"))
          candidates.append((index, operand_citation))
      else:
        candidates = [(None, citation)]
      for operand_index, candidate in candidates:
        document_id = _parser_document_id(candidate.get("document_id"), candidate.get("accession"))
        if document_id is None:
          continue
        identity = _identity(
          document_id=document_id,
          source_kind="xbrl_fact",
          source_url=_optional_str(candidate.get("document_url")),
        )
        if identity is not None:
          yield (row_index, column_index, operand_index), row, cell, candidate, identity


def _read_statement_citations(result: Mapping[str, Any]) -> list[dict[str, Any]]:
  rows = result.get("rows")
  if not isinstance(rows, list):
    return []
  identities: list[dict[str, Any]] = []
  for row in rows:
    values = row.get("values") if isinstance(row, Mapping) else None
    items = chain((row,), values.values() if isinstance(values, dict) else ())
    identities.extend(
      identity for _item, _key, _citation, identity in metric_citation_source_rows(items)
    )
  return identities


def _read_financials_citations(result: Mapping[str, Any]) -> list[dict[str, Any]]:
  facts = result.get("facts")
  if not isinstance(facts, list):
    return []
  return [identity for _fact, _key, _citation, identity in metric_citation_source_rows(facts)]


def _read_positioning_filing_sources(
  result: Mapping[str, Any],
  _descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  filing_sources = result.get("filing_sources")
  if not isinstance(filing_sources, list):
    return []
  identities: list[dict[str, Any]] = []
  for filing in filing_sources:
    if not isinstance(filing, Mapping):
      continue
    coordinates = {
      field: filing[field]
      for field in ("manager_cik", "year", "quarter")
      if field in filing
    }
    missing = [
      field for field in ("manager_cik", "year", "quarter", "source_url")
      if not _required_str(filing.get(field))
    ]
    if missing:
      log.warning("get_topdown_positioning source row missing fields: %s", ", ".join(missing))
    document_id = (
      f"fmp:13f:{coordinates['manager_cik']}:{coordinates['year']}:Q{coordinates['quarter']}"
      if all(_required_str(coordinates.get(field)) for field in ("manager_cik", "year", "quarter"))
      else None
    )
    key_fields = dict(coordinates)
    accession = _required_str(filing.get("accession"))
    if accession:
      if document_id is not None:
        document_id += f":{accession}"
      key_fields["accession"] = accession
    record = {
      **({"document_id": document_id} if document_id is not None else {}),
      "source_kind": "vendor",
      "provider": "fmp",
      "endpoint": "get_topdown_positioning",
      "key_fields": key_fields,
      **({"source_url": filing["source_url"]} if "source_url" in filing else {}),
    }
    identities.append(record)
  return identities


def producer_vendor_source_rows(
  result: Mapping[str, Any],
) -> Iterator[tuple[int, dict[str, Any]]]:
  sources = result.get("sources")
  if not isinstance(sources, list):
    return
  for position, source in enumerate(sources):
    if not isinstance(source, Mapping):
      continue
    missing = [
      field for field in ("source_kind", "provider", "endpoint", "source_url")
      if not _required_str(source.get(field))
    ]
    if not source.get("key_fields"):
      missing.append("key_fields")
    if missing:
      log.warning(
        "producer_vendor_sources (%s) source row missing fields: %s",
        source.get("endpoint"), ", ".join(missing),
      )
    record: dict[str, Any] = {
      field: source[field]
      for field in ("source_kind", "provider", "endpoint", "key_fields", "source_url")
      if field in source
    }
    if "source_url" in source:
      record["document_id"] = source["source_url"]
    for field in ("section_label", "as_of", "as_of_basis"):
      if field in source:
        record[field] = source[field]
    yield position, record


def _read_producer_vendor_sources(
  result: Mapping[str, Any],
  _descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  return [identity for _position, identity in producer_vendor_source_rows(result)]


def _sec_accession_index_url(accession: str) -> str:
  cik = accession.split("-", 1)[0].lstrip("0") or "0"
  return (
    f"https://www.sec.gov/Archives/edgar/data/{cik}/"
    f"{accession.replace('-', '')}/{accession}-index.htm"
  )


def _read_resolved_source_handles(
  result: Mapping[str, Any],
  _descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  if result.get("status") != "resolved":
    return []
  handles = result.get("source_handles")
  if isinstance(handles, list) and handles:
    identities: list[dict[str, Any]] = []
    ticker = _required_str(result.get("ticker"))
    capture_kind = _required_str(result.get("capture_kind"))
    for handle in handles:
      if not isinstance(handle, Mapping):
        continue
      source_id = _required_str(handle.get("source_id"))
      if not source_id:
        continue
      locator = _required_str(handle.get("producer_locator")) or source_id
      acc_match = _CANONICAL_EDGAR_DOCUMENT_ACCESSION_RE.match(source_id)
      source_url = _sec_accession_index_url(acc_match.group(1)) if acc_match else source_id
      provider = "fmp" if source_id.startswith("fmp_transcripts:") else "edgar"
      key_fields: dict[str, Any] = {"source_id": source_id, "producer_locator": locator}
      if capture_kind:
        key_fields["capture_kind"] = capture_kind
      if ticker:
        key_fields["ticker"] = ticker
      identities.append({
        "document_id": source_id,
        "source_kind": "vendor",
        "provider": provider,
        "endpoint": "resolve_source",
        "key_fields": key_fields,
        "source_url": source_url,
        "section_label": locator,
      })
    return identities
  resolved = result.get("resolved")
  citation = result.get("citation")
  accession = (
    (_required_str(resolved.get("accession")) if isinstance(resolved, Mapping) else None)
    or (_required_str(citation.get("accession")) if isinstance(citation, Mapping) else None)
  )
  if accession and SEC_ACCESSION_RE.match(accession):
    doc_id = f"edgar:{accession}"
    return [{
      "document_id": doc_id,
      "source_kind": "vendor",
      "provider": "edgar",
      "endpoint": "resolve_source",
      "key_fields": {
        "accession": accession,
        "kind": _required_str(result.get("kind")) or "resolved",
      },
      "source_url": _sec_accession_index_url(accession),
      "section_label": doc_id,
    }]
  return []


def _read_edgar_typed_sources(
  result: Mapping[str, Any],
  _descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  """Extract resolving SEC accession identities from stateless Wave 6-9 EDGAR DTOs."""
  if result.get("status") == "error":
    return []

  accessions: list[str] = []
  seen: set[str] = set()

  def _add_accession(raw: Any) -> None:
    acc = _required_str(raw)
    if not acc:
      return
    if acc.startswith("edgar:"):
      acc_match = (
        _CANONICAL_EDGAR_DOCUMENT_ACCESSION_RE.match(acc)
        or EDGAR_DOCUMENT_ID_WITH_LOCATOR_RE.match(acc)
        or LIVE_EDGAR_DOCUMENT_ID_RE.match(acc)
      )
      acc = acc_match.group(1) if acc_match else acc.removeprefix("edgar:")
    if SEC_ACCESSION_RE.match(acc) and acc not in seen:
      seen.add(acc)
      accessions.append(acc)

  _add_accession(result.get("accession"))
  _add_accession(result.get("base_accession"))
  _add_accession(result.get("source_document_id"))
  for acc in result.get("effective_accessions") or ():
    _add_accession(acc)

  for item in result.get("items") or ():
    if isinstance(item, Mapping):
      _add_accession(item.get("accession"))
      _add_accession(item.get("source_document_id"))

  chain = result.get("chain")
  if isinstance(chain, Mapping):
    _add_accession(chain.get("active_financial_accession"))
    _add_accession(chain.get("pricing_accession"))
    _add_accession(chain.get("upsize_accession"))
    for entry in chain.get("filings") or ():
      if isinstance(entry, Mapping):
        _add_accession(entry.get("accession"))

  for entry in result.get("filings") or ():
    if isinstance(entry, Mapping):
      _add_accession(entry.get("accession"))

  for holder in result.get("holders") or ():
    if isinstance(holder, Mapping):
      for acc in holder.get("source_accessions") or ():
        _add_accession(acc)

  for lineage in result.get("restatements") or ():
    if isinstance(lineage, Mapping):
      _add_accession(lineage.get("restating_accession"))
      _add_accession(lineage.get("restated_accession"))

  for conflict in result.get("conflicts") or ():
    if isinstance(conflict, Mapping):
      for candidate in conflict.get("candidates") or ():
        if isinstance(candidate, Mapping):
          _add_accession(candidate.get("accession"))

  ticker = _required_str(result.get("ticker")) or (
    _required_str(chain.get("ticker")) if isinstance(chain, Mapping) else None
  )
  identities: list[dict[str, Any]] = []
  for acc in accessions:
    doc_id = f"edgar:{acc}"
    key_fields: dict[str, Any] = {"accession": acc, "source_id": doc_id}
    if ticker:
      key_fields["ticker"] = ticker
    identities.append({
      "document_id": doc_id,
      "source_kind": "vendor",
      "provider": "edgar",
      "endpoint": "edgar_typed_sources",
      "key_fields": key_fields,
      "source_url": _sec_accession_index_url(acc),
      "section_label": doc_id,
    })

  if identities:
    return identities

  # Legitimate empty-set answers (e.g. 0 open-market insider trades in window, 0 restatements)
  # still carry issuer CIK identity so "none [S1]" resolves cleanly to SEC EDGAR.
  cik_raw = (
    _required_str(result.get("issuer_cik"))
    or _required_str(result.get("cik"))
    or (_required_str(chain.get("cik")) if isinstance(chain, Mapping) else None)
  )
  if cik_raw and cik_raw.isdigit():
    cik_padded = cik_raw.zfill(10)
    contract = _required_str(result.get("contract_version")) or "edgar_typed"
    doc_id = f"sec_edgar:cik:{cik_padded}:{contract}"
    key_fields = {"cik": cik_padded, "contract_version": contract}
    if ticker:
      key_fields["ticker"] = ticker
    return [{
      "document_id": doc_id,
      "source_kind": "vendor",
      "provider": "edgar",
      "endpoint": "edgar_typed_sources",
      "key_fields": key_fields,
      "source_url": f"https://www.sec.gov/edgar/browse/?CIK={int(cik_padded)}",
      "section_label": doc_id,
    }]
  return []


def _read_sandbox_computations(
  result: Mapping[str, Any],
  _descriptor: Mapping[str, Any],
) -> list[dict[str, Any]]:
  return [
    {"document_id": document_id, "source_kind": "computation"}
    for document_id, _entry in sandbox_computation_source_rows(result)
  ]


_READERS = {
  "web_fetch": lambda result, descriptor: _read_web_fetch(result),
  "search_hits": _read_search_hits,
  "documents": _read_documents,
  "single_document": _read_single_document,
  "parser_items": _read_parser_items,
  "parser_document": lambda result, descriptor: _read_parser_document(result),
  "parser_filings": lambda result, descriptor: _read_parser_filings(result),
  "parser_filing_sections": (
    lambda result, descriptor: _read_parser_filing_sections(result)
  ),
  "statement_citations": lambda result, descriptor: _read_statement_citations(result),
  "financials_citations": lambda result, descriptor: _read_financials_citations(result),
  "financial_read_cells": lambda result, descriptor: [
    identity for _position, _row, _cell, _citation, identity in financial_read_source_rows(result)
  ],
  "positioning_filing_sources": _read_positioning_filing_sources,
  "producer_vendor_sources": _read_producer_vendor_sources,
  "resolved_source_handles": _read_resolved_source_handles,
  "edgar_typed_sources": _read_edgar_typed_sources,
  "sandbox_computations": _read_sandbox_computations,
}


class UnknownSourceIdentityDescriptor(ValueError):
  """Raised when a declaration names a descriptor kind with no reader."""


def read_source_identities(
  descriptor: Mapping[str, Any] | None,
  result: Any,
) -> tuple[dict[str, Any], ...]:
  """Interpret one declarative ``source_identity`` descriptor.

  Returns the compacted identity triples in the same order the api-side
  extraction chain produces them.  A tool with no declared descriptor
  contributes no identities — silence, never a guess.
  """

  if descriptor is None:
    return ()
  if not isinstance(result, Mapping):
    return ()
  kind = str(descriptor.get("kind") or "")
  reader = _READERS.get(kind)
  if reader is None:
    raise UnknownSourceIdentityDescriptor(
      f"unknown source_identity descriptor kind: {kind!r}"
    )
  return tuple(reader(result, descriptor))


__all__ = [
  "HANDLE_ELIGIBLE_SANDBOX_COMPUTATION_FUNCTIONS",
  "SANDBOX_COMPUTATION_DOCUMENT_ID_PREFIX",
  "UnknownSourceIdentityDescriptor",
  "canonicalize_filing_document_id",
  "canonicalize_transcript_document_id",
  "canonicalize_web_document_id",
  "metric_citation_source_rows",
  "normalize_citation_document_id",
  "read_source_identities",
  "sandbox_computation_document_id",
  "sandbox_computation_source_rows",
]
