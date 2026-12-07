"""Canonical Python mirror of the shared `hank_evidence_blocks.v1` contract.

Mirrors `packages/gateway-chat-client/src/evidence-blocks.ts` and is verified
against `packages/gateway-chat-client/tests/fixtures/evidence-blocks-contract.json`
so backend emitters, handle-integrity checks, and all TypeScript surfaces share
one strict schema and byte-for-byte identical deterministic formatting.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Any, Mapping, Sequence, TypeGuard

EVIDENCE_BLOCKS_KIND = "hank_evidence_blocks.v1"
EVIDENCE_BLOCKS_CONTRACT_VERSION = 1

_VALUE_KINDS = frozenset({"text", "currency", "percent", "multiple", "bps", "number", "integer", "date"})
_SCALES = frozenset({"raw", "thousands", "millions", "billions"})
_TONES = frozenset({"positive", "negative", "warning", "neutral"})
_ALIGNS = frozenset({"left", "right", "center"})

_SCALE_SUFFIX: dict[str, str] = {
  "raw": "",
  "thousands": "K",
  "millions": "M",
  "billions": "B",
}

_CURRENCY_SYMBOLS: dict[str, str] = {
  "USD": "$",
  "EUR": "€",
  "GBP": "£",
  "JPY": "¥",
}

_SOURCE_REF_KEYS = frozenset({"source_index", "tool_call_id", "excerpt_id", "field_path"})
_CELL_KEYS = frozenset({
  "value",
  "value_kind",
  "unit",
  "scale",
  "decimals",
  "as_of",
  "source_refs",
  "derived_from",
  "note",
})
_COLUMN_KEYS = frozenset({"key", "label", "value_kind", "unit", "scale", "decimals", "align"})
_ROW_KEYS = frozenset({"id", "label", "cells", "source_refs"})
_TABLE_KEYS = frozenset({"kind", "id", "title", "subtitle", "as_of", "columns", "rows", "footnotes"})
_KPI_ITEM_KEYS = frozenset({"label", "cell", "delta", "tone"})
_KPI_STRIP_KEYS = frozenset({"kind", "id", "title", "as_of", "items"})
_CHOICE_OPTION_KEYS = frozenset({"id", "label", "rationale"})
_CHOICE_CARD_KEYS = frozenset({
  "kind",
  "id",
  "decision_kind",
  "question",
  "recommended_option_id",
  "options",
  "allow_other",
  "context",
})
_ENVELOPE_KEYS = frozenset({"kind", "contract_version", "lead_text", "blocks", "tail_text"})


class EvidenceBlockContractError(ValueError):
  """Raised when an evidence-blocks payload violates `hank_evidence_blocks.v1`."""

  def __init__(self, path: str, detail: str) -> None:
    super().__init__(f"{path}: {detail}")
    self.path = path
    self.detail = detail


@dataclass(frozen=True)
class EvidenceHandleIntegrityIssue:
  code: str
  block_index: int
  path: str
  detail: str
  source_index: int | None = None


def _reject_unknown_keys(obj: Mapping[str, Any], allowed: frozenset[str], path: str) -> None:
  for key in obj:
    if key not in allowed:
      raise EvidenceBlockContractError(f"{path}.{key}", "field is not permitted")


def _require_non_empty_str(value: Any, path: str) -> str:
  if not isinstance(value, str) or not value.strip():
    raise EvidenceBlockContractError(path, "must be a non-empty string")
  return value


def _optional_non_empty_str(obj: Mapping[str, Any], key: str, path: str) -> str | None:
  if key not in obj:
    return None
  return _require_non_empty_str(obj[key], f"{path}.{key}")


def _is_int(value: Any) -> TypeGuard[int]:
  return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
  return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_decimals(obj: Mapping[str, Any], path: str) -> int | None:
  if "decimals" not in obj:
    return None
  value = obj["decimals"]
  if not _is_int(value) or value < 0 or value > 6:
    raise EvidenceBlockContractError(f"{path}.decimals", "must be an integer between 0 and 6")
  return int(value)


def _parse_value_kind(value: Any, path: str) -> str:
  if not isinstance(value, str) or value not in _VALUE_KINDS:
    raise EvidenceBlockContractError(path, "invalid value_kind")
  return value


def _parse_scale(obj: Mapping[str, Any], path: str) -> str | None:
  if "scale" not in obj:
    return None
  value = obj["scale"]
  if not isinstance(value, str) or value not in _SCALES:
    raise EvidenceBlockContractError(f"{path}.scale", "invalid scale")
  return value


def _parse_source_ref(value: Any, path: str) -> dict[str, Any]:
  if not isinstance(value, dict):
    raise EvidenceBlockContractError(path, "must be an object")
  _reject_unknown_keys(value, _SOURCE_REF_KEYS, path)
  idx = value.get("source_index")
  if not _is_int(idx) or idx < 1:
    raise EvidenceBlockContractError(f"{path}.source_index", "must be a positive integer")
  ref: dict[str, Any] = {"source_index": int(idx)}
  for opt in ("tool_call_id", "excerpt_id", "field_path"):
    parsed = _optional_non_empty_str(value, opt, path)
    if parsed is not None:
      ref[opt] = parsed
  return ref


def _parse_source_ref_list(value: Any, path: str) -> list[dict[str, Any]]:
  if not isinstance(value, list):
    raise EvidenceBlockContractError(path, "must be an array")
  return [_parse_source_ref(item, f"{path}[{idx}]") for idx, item in enumerate(value)]


def _parse_cell(value: Any, path: str) -> dict[str, Any]:
  if not isinstance(value, dict):
    raise EvidenceBlockContractError(path, "must be an object")
  _reject_unknown_keys(value, _CELL_KEYS, path)
  if "value" not in value:
    raise EvidenceBlockContractError(f"{path}.value", "must be a finite number, string, or null")
  raw = value["value"]
  if raw is not None and not isinstance(raw, str) and not _is_finite_number(raw):
    raise EvidenceBlockContractError(f"{path}.value", "must be a finite number, string, or null")
  source_refs = _parse_source_ref_list(value.get("source_refs"), f"{path}.source_refs")
  cell: dict[str, Any] = {"value": raw, "source_refs": source_refs}
  if "value_kind" in value:
    cell["value_kind"] = _parse_value_kind(value["value_kind"], f"{path}.value_kind")
  unit = _optional_non_empty_str(value, "unit", path)
  if unit is not None:
    cell["unit"] = unit
  scale = _parse_scale(value, path)
  if scale is not None:
    cell["scale"] = scale
  decimals = _parse_decimals(value, path)
  if decimals is not None:
    cell["decimals"] = decimals
  as_of = _optional_non_empty_str(value, "as_of", path)
  if as_of is not None:
    cell["as_of"] = as_of
  if "derived_from" in value:
    cell["derived_from"] = _parse_source_ref_list(value["derived_from"], f"{path}.derived_from")
  note = _optional_non_empty_str(value, "note", path)
  if note is not None:
    cell["note"] = note
  return cell


def _parse_column(value: Any, path: str) -> dict[str, Any]:
  if not isinstance(value, dict):
    raise EvidenceBlockContractError(path, "must be an object")
  _reject_unknown_keys(value, _COLUMN_KEYS, path)
  col: dict[str, Any] = {
    "key": _require_non_empty_str(value.get("key"), f"{path}.key"),
    "label": _require_non_empty_str(value.get("label"), f"{path}.label"),
    "value_kind": _parse_value_kind(value.get("value_kind"), f"{path}.value_kind"),
  }
  unit = _optional_non_empty_str(value, "unit", path)
  if unit is not None:
    col["unit"] = unit
  scale = _parse_scale(value, path)
  if scale is not None:
    col["scale"] = scale
  decimals = _parse_decimals(value, path)
  if decimals is not None:
    col["decimals"] = decimals
  if "align" in value:
    align = value["align"]
    if not isinstance(align, str) or align not in _ALIGNS:
      raise EvidenceBlockContractError(f"{path}.align", "invalid align")
    col["align"] = align
  return col


def _parse_row(value: Any, column_keys: set[str], path: str) -> dict[str, Any]:
  if not isinstance(value, dict):
    raise EvidenceBlockContractError(path, "must be an object")
  _reject_unknown_keys(value, _ROW_KEYS, path)
  raw_cells = value.get("cells")
  if not isinstance(raw_cells, dict):
    raise EvidenceBlockContractError(f"{path}.cells", "must be an object")
  cells: dict[str, dict[str, Any]] = {}
  for col_key, cell_val in raw_cells.items():
    if col_key not in column_keys:
      raise EvidenceBlockContractError(f"{path}.cells.{col_key}", "references undeclared column")
    cells[col_key] = _parse_cell(cell_val, f"{path}.cells.{col_key}")
  row: dict[str, Any] = {"cells": cells}
  for opt in ("id", "label"):
    parsed = _optional_non_empty_str(value, opt, path)
    if parsed is not None:
      row[opt] = parsed
  if "source_refs" in value:
    row["source_refs"] = _parse_source_ref_list(value["source_refs"], f"{path}.source_refs")
  return row


def parse_evidence_block(value: Any, path: str = "$") -> dict[str, Any]:
  """Parse and validate one `evidence-table` or `kpi-strip` block."""

  if not isinstance(value, dict):
    raise EvidenceBlockContractError(path, "must be an object")
  kind = value.get("kind")
  if kind == "evidence-table":
    _reject_unknown_keys(value, _TABLE_KEYS, path)
    title = _require_non_empty_str(value.get("title"), f"{path}.title")
    raw_columns = value.get("columns")
    if not isinstance(raw_columns, list) or not raw_columns:
      raise EvidenceBlockContractError(f"{path}.columns", "must be a non-empty array")
    columns = [_parse_column(col, f"{path}.columns[{idx}]") for idx, col in enumerate(raw_columns)]
    column_keys: set[str] = set()
    for idx, col in enumerate(columns):
      if col["key"] in column_keys:
        raise EvidenceBlockContractError(
          f"{path}.columns[{idx}].key", f"duplicate column key '{col['key']}'"
        )
      column_keys.add(col["key"])
    raw_rows = value.get("rows")
    if not isinstance(raw_rows, list):
      raise EvidenceBlockContractError(f"{path}.rows", "must be an array")
    rows = [_parse_row(row, column_keys, f"{path}.rows[{idx}]") for idx, row in enumerate(raw_rows)]
    block: dict[str, Any] = {"kind": "evidence-table", "title": title, "columns": columns, "rows": rows}
    for opt in ("id", "subtitle", "as_of"):
      parsed = _optional_non_empty_str(value, opt, path)
      if parsed is not None:
        block[opt] = parsed
    if "footnotes" in value:
      raw_notes = value["footnotes"]
      if not isinstance(raw_notes, list):
        raise EvidenceBlockContractError(f"{path}.footnotes", "must be an array")
      block["footnotes"] = [
        _require_non_empty_str(note, f"{path}.footnotes[{idx}]")
        for idx, note in enumerate(raw_notes)
      ]
    return block

  if kind == "kpi-strip":
    _reject_unknown_keys(value, _KPI_STRIP_KEYS, path)
    raw_items = value.get("items")
    if not isinstance(raw_items, list) or not raw_items:
      raise EvidenceBlockContractError(f"{path}.items", "must be a non-empty array")
    items: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(raw_items):
      item_path = f"{path}.items[{idx}]"
      if not isinstance(raw_item, dict):
        raise EvidenceBlockContractError(item_path, "must be an object")
      _reject_unknown_keys(raw_item, _KPI_ITEM_KEYS, item_path)
      item: dict[str, Any] = {
        "label": _require_non_empty_str(raw_item.get("label"), f"{item_path}.label"),
        "cell": _parse_cell(raw_item.get("cell"), f"{item_path}.cell"),
      }
      if "delta" in raw_item:
        item["delta"] = _parse_cell(raw_item["delta"], f"{item_path}.delta")
      if "tone" in raw_item:
        tone = raw_item["tone"]
        if not isinstance(tone, str) or tone not in _TONES:
          raise EvidenceBlockContractError(f"{item_path}.tone", "invalid tone")
        item["tone"] = tone
      items.append(item)
    block = {"kind": "kpi-strip", "items": items}
    for opt in ("id", "title", "as_of"):
      parsed = _optional_non_empty_str(value, opt, path)
      if parsed is not None:
        block[opt] = parsed
    return block

  if kind == "choice-card":
    _reject_unknown_keys(value, _CHOICE_CARD_KEYS, path)
    decision_kind = _require_non_empty_str(value.get("decision_kind"), f"{path}.decision_kind")
    question = _require_non_empty_str(value.get("question"), f"{path}.question")
    recommended_option_id = _require_non_empty_str(
      value.get("recommended_option_id"), f"{path}.recommended_option_id"
    )
    raw_options = value.get("options")
    if not isinstance(raw_options, list) or len(raw_options) < 2:
      raise EvidenceBlockContractError(f"{path}.options", "must be an array with at least 2 options")
    options: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw_opt in enumerate(raw_options):
      opt_path = f"{path}.options[{idx}]"
      if not isinstance(raw_opt, dict):
        raise EvidenceBlockContractError(opt_path, "must be an object")
      _reject_unknown_keys(raw_opt, _CHOICE_OPTION_KEYS, opt_path)
      opt_id = _require_non_empty_str(raw_opt.get("id"), f"{opt_path}.id")
      if opt_id in seen_ids:
        raise EvidenceBlockContractError(f"{opt_path}.id", f"duplicate option id '{opt_id}'")
      seen_ids.add(opt_id)
      opt_obj: dict[str, Any] = {
        "id": opt_id,
        "label": _require_non_empty_str(raw_opt.get("label"), f"{opt_path}.label"),
      }
      rationale = _optional_non_empty_str(raw_opt, "rationale", opt_path)
      if rationale is not None:
        opt_obj["rationale"] = rationale
      options.append(opt_obj)
    if recommended_option_id not in seen_ids:
      raise EvidenceBlockContractError(
        f"{path}.recommended_option_id",
        f"must match one of options[*].id ({sorted(seen_ids)})",
      )
    allow_other = value.get("allow_other", True)
    if not isinstance(allow_other, bool):
      raise EvidenceBlockContractError(f"{path}.allow_other", "must be a boolean")
    block = {
      "kind": "choice-card",
      "decision_kind": decision_kind,
      "question": question,
      "recommended_option_id": recommended_option_id,
      "options": options,
      "allow_other": allow_other,
    }
    block_id = _optional_non_empty_str(value, "id", path)
    if block_id is not None:
      block["id"] = block_id
    if "context" in value:
      ctx_val = value["context"]
      if not isinstance(ctx_val, (str, dict)):
        raise EvidenceBlockContractError(f"{path}.context", "must be a string or object")
      block["context"] = ctx_val
    return block

  raise EvidenceBlockContractError(f"{path}.kind", "unsupported evidence block kind")


def parse_evidence_blocks_envelope(value: Any) -> dict[str, Any]:
  """Parse and validate a `hank_evidence_blocks.v1` envelope."""

  if not isinstance(value, dict):
    raise EvidenceBlockContractError("$", "must be an object")
  _reject_unknown_keys(value, _ENVELOPE_KEYS, "$")
  if value.get("kind") != EVIDENCE_BLOCKS_KIND:
    raise EvidenceBlockContractError("$.kind", f"expected '{EVIDENCE_BLOCKS_KIND}'")
  if value.get("contract_version") != EVIDENCE_BLOCKS_CONTRACT_VERSION or isinstance(
    value.get("contract_version"), bool
  ):
    raise EvidenceBlockContractError(
      "$.contract_version", f"expected {EVIDENCE_BLOCKS_CONTRACT_VERSION}"
    )
  raw_blocks = value.get("blocks")
  if not isinstance(raw_blocks, list) or not raw_blocks:
    raise EvidenceBlockContractError("$.blocks", "must be a non-empty array")
  blocks = [parse_evidence_block(block, f"$.blocks[{idx}]") for idx, block in enumerate(raw_blocks)]
  envelope: dict[str, Any] = {
    "kind": EVIDENCE_BLOCKS_KIND,
    "contract_version": EVIDENCE_BLOCKS_CONTRACT_VERSION,
    "blocks": blocks,
  }
  for opt in ("lead_text", "tail_text"):
    if opt in value:
      if not isinstance(value[opt], str):
        raise EvidenceBlockContractError(f"$.{opt}", "must be a string")
      envelope[opt] = value[opt]
  return envelope


def _format_fixed_grouped(value: float | int, decimals: int) -> str:
  negative = value < 0
  dec = Decimal(str(abs(value)))
  quantum = Decimal("1") if decimals == 0 else Decimal("1." + ("0" * decimals))
  rounded = dec.quantize(quantum, rounding=ROUND_HALF_UP)
  is_zero = rounded == 0
  sign = "-" if negative and not is_zero else ""
  return f"{sign}{rounded:,.{decimals}f}"


def _default_decimals(kind: str, scale: str) -> int:
  if kind == "currency":
    return 2 if scale == "raw" else 1
  if kind in ("percent", "multiple"):
    return 1
  if kind in ("bps", "integer", "text", "date"):
    return 0
  return 2


def format_evidence_cell_value(
  cell: Mapping[str, Any],
  column: Mapping[str, Any] | None = None,
) -> str:
  """Format an `EvidenceCell` deterministically (byte-for-byte identical to TS)."""

  raw = cell.get("value")
  if raw is None:
    return "—"
  if isinstance(raw, str):
    return raw
  kind = str(cell.get("value_kind") or (column.get("value_kind") if column else None) or "number")
  scale = str(cell.get("scale") or (column.get("scale") if column else None) or "raw")
  unit = cell.get("unit") if cell.get("unit") is not None else (column.get("unit") if column else None)
  decimals = (
    int(cell["decimals"])
    if cell.get("decimals") is not None
    else int(column["decimals"])
    if column and column.get("decimals") is not None
    else _default_decimals(kind, scale)
  )
  suffix = _SCALE_SUFFIX[scale]

  if kind == "currency":
    code = str(unit or "USD").upper()
    symbol = _CURRENCY_SYMBOLS.get(code)
    formatted = _format_fixed_grouped(raw, decimals)
    negative = formatted.startswith("-")
    magnitude = formatted[1:] if negative else formatted
    prefix = symbol if symbol is not None else f"{code} "
    return f"{'-' if negative else ''}{prefix}{magnitude}{suffix}"
  if kind == "percent":
    return f"{_format_fixed_grouped(raw, decimals)}%"
  if kind == "multiple":
    return f"{_format_fixed_grouped(raw, decimals)}x"
  if kind == "bps":
    return f"{_format_fixed_grouped(raw, decimals)} bps"
  if kind == "integer":
    return f"{_format_fixed_grouped(raw, 0)}{suffix}"
  if kind == "number":
    return f"{_format_fixed_grouped(raw, decimals)}{suffix}"
  return str(raw)


def _check_cell_integrity(
  cell: Mapping[str, Any],
  block_index: int,
  path: str,
  known_source_indices: set[int] | frozenset[int],
  issues: list[EvidenceHandleIntegrityIssue],
  row_refs: Sequence[Mapping[str, Any]] = (),
) -> None:
  source_refs = cell.get("source_refs") or []
  derived_from = cell.get("derived_from") or []
  if _is_finite_number(cell.get("value")) and not source_refs and not derived_from and not row_refs:
    issues.append(
      EvidenceHandleIntegrityIssue(
        code="missing_numeric_provenance",
        block_index=block_index,
        path=path,
        detail="numeric cell has neither source_refs nor derived_from provenance",
      )
    )
  for idx, ref in enumerate(source_refs):
    s_idx = int(ref["source_index"])
    if s_idx not in known_source_indices:
      issues.append(
        EvidenceHandleIntegrityIssue(
          code="unresolved_source_index",
          block_index=block_index,
          path=f"{path}.source_refs[{idx}]",
          source_index=s_idx,
          detail=f"[S{s_idx}] does not resolve to a session source",
        )
      )
  for idx, ref in enumerate(derived_from):
    s_idx = int(ref["source_index"])
    if s_idx not in known_source_indices:
      issues.append(
        EvidenceHandleIntegrityIssue(
          code="unresolved_source_index",
          block_index=block_index,
          path=f"{path}.derived_from[{idx}]",
          source_index=s_idx,
          detail=f"[S{s_idx}] does not resolve to a session source",
        )
      )


def validate_evidence_block_handles(
  envelope: Mapping[str, Any],
  known_source_indices: set[int] | frozenset[int],
) -> list[EvidenceHandleIntegrityIssue]:
  """Deterministic live handle-integrity gate over all cells in an envelope."""

  issues: list[EvidenceHandleIntegrityIssue] = []
  for block_index, block in enumerate(envelope.get("blocks") or []):
    kind = block.get("kind")
    if kind == "evidence-table":
      for row_index, row in enumerate(block.get("rows") or []):
        row_refs = row.get("source_refs") or []
        for ref_idx, ref in enumerate(row_refs):
          s_idx = int(ref["source_index"])
          if s_idx not in known_source_indices:
            issues.append(
              EvidenceHandleIntegrityIssue(
                code="unresolved_source_index",
                block_index=block_index,
                path=f"$.blocks[{block_index}].rows[{row_index}].source_refs[{ref_idx}]",
                source_index=s_idx,
                detail=f"[S{s_idx}] does not resolve to a session source",
              )
            )
        for col_key, cell in (row.get("cells") or {}).items():
          _check_cell_integrity(
            cell,
            block_index,
            f"$.blocks[{block_index}].rows[{row_index}].cells.{col_key}",
            known_source_indices,
            issues,
            row_refs,
          )
    elif kind == "kpi-strip":
      for item_index, item in enumerate(block.get("items") or []):
        _check_cell_integrity(
          item["cell"],
          block_index,
          f"$.blocks[{block_index}].items[{item_index}].cell",
          known_source_indices,
          issues,
        )
        if "delta" in item:
          _check_cell_integrity(
            item["delta"],
            block_index,
            f"$.blocks[{block_index}].items[{item_index}].delta",
            known_source_indices,
            issues,
          )
  return issues


def _escape_md(text: str) -> str:
  return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


def _format_ref_markers(cell_or_refs: Sequence[Mapping[str, Any]]) -> str:
  seen: set[int] = set()
  labels: list[str] = []
  for ref in cell_or_refs:
    s_idx = int(ref["source_index"])
    if s_idx in seen:
      continue
    seen.add(s_idx)
    labels.append(f"[S{s_idx}]")
  return "".join(labels)


def _cell_markers(cell: Mapping[str, Any]) -> str:
  refs = list(cell.get("source_refs") or []) + list(cell.get("derived_from") or [])
  return _format_ref_markers(refs)


def render_evidence_blocks_markdown(envelope: Mapping[str, Any]) -> str:
  """Render a validated `hank_evidence_blocks.v1` envelope as deterministic Markdown."""

  parts: list[str] = []
  if envelope.get("lead_text"):
    parts.append(str(envelope["lead_text"]))
  for block in envelope.get("blocks") or []:
    kind = block.get("kind")
    as_of = block.get("as_of")
    if kind == "evidence-table":
      title = block["title"]
      header = f"### {title} (as of {as_of})" if as_of else f"### {title}"
      lines = [header]
      if block.get("subtitle"):
        lines.append(f"_{block['subtitle']}_")
      columns = block["columns"]
      lines.append("| " + " | ".join(_escape_md(col["label"]) for col in columns) + " |")
      lines.append("| " + " | ".join("---" for _ in columns) + " |")
      for row in block["rows"]:
        row_markers = _format_ref_markers(row.get("source_refs") or [])
        rendered_cells: list[str] = []
        row_cells = row["cells"]
        for idx, col in enumerate(columns):
          cell = row_cells.get(col["key"])
          if cell is None:
            rendered_cells.append("—")
            continue
          formatted = format_evidence_cell_value(cell, col)
          markers = _cell_markers(cell)
          suffix = f" {markers}" if markers else (f" {row_markers}" if idx == len(columns) - 1 and row_markers else "")
          rendered_cells.append(_escape_md(f"{formatted}{suffix}"))
        lines.append("| " + " | ".join(rendered_cells) + " |")
      for note in block.get("footnotes") or []:
        lines.append(f"_{note}_")
      parts.append("\n".join(lines))
    elif kind == "kpi-strip":
      lines = []
      if block.get("title"):
        title = block["title"]
        lines.append(f"### {title} (as of {as_of})" if as_of else f"### {title}")
      for item in block["items"]:
        cell = item["cell"]
        formatted = format_evidence_cell_value(cell)
        markers = _cell_markers(cell)
        delta_text = ""
        if "delta" in item:
          delta = item["delta"]
          d_fmt = format_evidence_cell_value(delta)
          d_markers = _cell_markers(delta)
          delta_text = f" ({d_fmt} {d_markers})" if d_markers else f" ({d_fmt})"
        as_of_text = f" [as of {cell['as_of']}]" if not as_of and cell.get("as_of") else ""
        chip_text = f" {markers}" if markers else ""
        lines.append(f"- **{item['label']}:** {formatted}{delta_text}{as_of_text}{chip_text}")
      parts.append("\n".join(lines))
    elif kind == "choice-card":
      lines = [f"### {block['question']}"]
      rec_id = block["recommended_option_id"]
      for idx, opt in enumerate(block["options"], start=1):
        rec_tag = " **(Recommended)**" if opt["id"] == rec_id else ""
        rat = f" — {opt['rationale']}" if opt.get("rationale") else ""
        lines.append(f"{idx}. **{opt['label']}**{rec_tag}{rat}")
      if block.get("allow_other", True):
        lines.append("- **Other:** provide a 1-line note")
      parts.append("\n".join(lines))
  if envelope.get("tail_text"):
    parts.append(str(envelope["tail_text"]))
  return "\n\n".join(parts)


__all__ = [
  "EVIDENCE_BLOCKS_CONTRACT_VERSION",
  "EVIDENCE_BLOCKS_KIND",
  "EvidenceBlockContractError",
  "EvidenceHandleIntegrityIssue",
  "format_evidence_cell_value",
  "parse_evidence_block",
  "parse_evidence_blocks_envelope",
  "render_evidence_blocks_markdown",
  "validate_evidence_block_handles",
]
