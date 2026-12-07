"""Cross-language contract tests for `hank_evidence_blocks.v1` against the TS fixture."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from agent_gateway.evidence_blocks_contract import (
  EVIDENCE_BLOCKS_CONTRACT_VERSION,
  EVIDENCE_BLOCKS_KIND,
  EvidenceBlockContractError,
  format_evidence_cell_value,
  parse_evidence_blocks_envelope,
  render_evidence_blocks_markdown,
  validate_evidence_block_handles,
)

_FIXTURE_PATH = (
  Path(__file__).resolve().parents[2]
  / "gateway-chat-client"
  / "tests"
  / "fixtures"
  / "evidence-blocks-contract.json"
)
_FIXTURE = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixture_constants_match_python_contract() -> None:
  assert _FIXTURE["kind"] == EVIDENCE_BLOCKS_KIND
  assert _FIXTURE["contract_version"] == EVIDENCE_BLOCKS_CONTRACT_VERSION


@pytest.mark.parametrize("sample", _FIXTURE["valid_envelopes"], ids=lambda s: s["name"])
def test_valid_envelopes_parse_validate_and_render_identically(sample: dict) -> None:
  parsed = parse_evidence_blocks_envelope(sample["envelope"])
  issues = validate_evidence_block_handles(parsed, set(sample["known_source_indices"]))
  assert issues == sample["expected_integrity_issues"]
  assert render_evidence_blocks_markdown(parsed) == sample["expected_markdown"]


@pytest.mark.parametrize("fmt", _FIXTURE["formatting_cases"], ids=lambda c: c["name"])
def test_deterministic_numeric_formatting_matches_ts_fixture(fmt: dict) -> None:
  assert format_evidence_cell_value(fmt["cell"]) == fmt["expected"]


@pytest.mark.parametrize("case", _FIXTURE["integrity_cases"], ids=lambda c: c["name"])
def test_handle_integrity_gate_detects_faults(case: dict) -> None:
  parsed = parse_evidence_blocks_envelope(case["envelope"])
  issues = validate_evidence_block_handles(parsed, set(case["known_source_indices"]))
  assert [issue.code for issue in issues] == case["expected_codes"]


@pytest.mark.parametrize("invalid", _FIXTURE["invalid_envelopes"], ids=lambda c: c["name"])
def test_fail_closed_parser_rejects_invalid_envelopes(invalid: dict) -> None:
  with pytest.raises(EvidenceBlockContractError) as exc_info:
    parse_evidence_blocks_envelope(invalid["payload"])
  assert exc_info.value.path == invalid["error_path"]


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf, True])
def test_rejects_non_finite_or_boolean_values(bad_value: object) -> None:
  with pytest.raises(EvidenceBlockContractError):
    parse_evidence_blocks_envelope({
      "kind": EVIDENCE_BLOCKS_KIND,
      "contract_version": EVIDENCE_BLOCKS_CONTRACT_VERSION,
      "blocks": [
        {
          "kind": "kpi-strip",
          "items": [{"label": "Bad", "cell": {"value": bad_value, "source_refs": [{"source_index": 1}]}}],
        }
      ],
    })


def test_choice_card_block_validates_recommended_option_and_renders_markdown():
  """w-9fd71d §3.4: choice-card enforces >=2 unique options + valid recommended_option_id and renders Markdown."""
  from agent_gateway.evidence_blocks_contract import (
    EvidenceBlockContractError,
    parse_evidence_blocks_envelope,
    render_evidence_blocks_markdown,
  )

  envelope = parse_evidence_blocks_envelope({
    "kind": "hank_evidence_blocks.v1",
    "contract_version": 1,
    "blocks": [{
      "kind": "choice-card",
      "id": "fork-1",
      "decision_kind": "thesis_architecture_fork",
      "question": "How should we treat FY27 gross margin compression?",
      "recommended_option_id": "temp_ramp",
      "options": [
        {"id": "temp_ramp", "label": "Temporary ramp", "rationale": "New fab yield normalizes by FY28"},
        {"id": "structural_reset", "label": "Structural reset", "rationale": "Permanent mix shift"},
      ],
      "allow_other": True,
      "context": {"ticker": "NVDA", "research_file_id": 13},
    }],
  })
  md = render_evidence_blocks_markdown(envelope)
  assert "### How should we treat FY27 gross margin compression?" in md
  assert "**Temporary ramp** **(Recommended)**" in md
  assert "**Structural reset**" in md
  assert "**Other:**" in md

  # Fail-closed when recommended_option_id does not match options[*].id
  with pytest.raises(EvidenceBlockContractError):
    parse_evidence_blocks_envelope({
      "kind": "hank_evidence_blocks.v1",
      "contract_version": 1,
      "blocks": [{
        "kind": "choice-card",
        "decision_kind": "idea_selection",
        "question": "Which idea?",
        "recommended_option_id": "missing_id",
        "options": [
          {"id": "a", "label": "Idea A"},
          {"id": "b", "label": "Idea B"},
        ],
      }],
    })
