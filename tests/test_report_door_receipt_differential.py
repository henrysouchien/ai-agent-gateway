import json


class _NullLogger:
  def __getattr__(self, _name):
    return lambda *_args, **_kwargs: None


def test_report_door_result_shown_to_the_model_carries_no_artifact_path_or_citation_instruction(tmp_path) -> None:
  from agent_gateway.tool_result_compaction import compact_model_tool_result_entry

  path = "artifacts/PCTY/business-quality-assessment/2026-11-05T023057.655-93bac72e.json"
  warning = {
    "message": "source-map ref S17 quote was not found in the verified handle text",
    "reason": "quote_not_found",
    "data": {"outcome": "handle_only", "fix": "Replace the submitted quote with one contiguous exact quote."},
  }
  payload = {
    "status": "applied",
    "artifact_ref": path,
    "typed_artifact_ref": path,
    "artifact_id": "2026-11-05T023057.655-93bac72e",
    "verdict": {"verdict": "HIGH_QUALITY", "confidence": "MEDIUM", "composite": 4.2, "findings": []},
    "readback": {
      "citation_degradation_warnings": [warning, warning],
      "typed_outputs": {"bulk": "x" * 80_000},
    },
  }
  entry = {"type": "tool_result", "tool_use_id": "tool-bq", "content": json.dumps(payload)}

  live_entry, _ = compact_model_tool_result_entry(
    entry,
    tool_name="fms_report_business_quality_assessment",
    spill_dir_provider=lambda: str(tmp_path),
    log_session_id="sess-report",
    logger=_NullLogger(),
  )

  text = live_entry["content"]
  assert "artifacts/" not in text
  assert "source-map ref" not in text
  assert "contiguous exact quote" not in text
  receipt = json.loads(text)
  assert receipt["status"] == "applied"
  assert receipt["verdict"] == "HIGH_QUALITY"
  assert receipt["artifact_id"] == payload["artifact_id"]
