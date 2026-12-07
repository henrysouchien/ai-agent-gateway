"""A rules document is applied as written or refused with the place that is wrong."""
from __future__ import annotations

import json
from typing import Annotated

import pytest
from pydantic import BaseModel, ValidationError

from agent_gateway.tool_availability import (
  ToolRulesDocument,
  ToolRulesError,
  ToolRulesField,
  parse_tool_rules,
  parse_tool_rules_document,
)


def _document(*rules: dict) -> dict:
  return {"version": 1, "rules": list(rules)}


def test_a_rule_applies_only_to_the_situations_it_names() -> None:
  (rule,) = parse_tool_rules(
    _document({
      "when": {"agent_type": "analyst", "run_kind": "skill_run"},
      "groups": {"gsheets-mcp": "off"},
    }),
    source="test",
  )

  assert rule.applies_to({"agent_type": "analyst", "run_kind": "skill_run", "surface": "web"})
  assert not rule.applies_to({"agent_type": "analyst", "run_kind": "chat_turn"})
  assert not rule.applies_to({"agent_type": "advisor", "run_kind": "skill_run"})


def test_a_more_specific_rule_is_not_a_conflict_with_a_general_one() -> None:
  general, specific = parse_tool_rules(
    _document(
      {"groups": {"gsheets-mcp": "on_demand"}},
      {"when": {"skill": "comp-sheet"}, "groups": {"gsheets-mcp": "shown"}},
    ),
    source="test",
  )

  assert specific.specificity > general.specificity


def test_two_equally_specific_rules_that_disagree_on_a_group_are_refused() -> None:
  with pytest.raises(ToolRulesError) as refused:
    parse_tool_rules(
      _document(
        {"when": {"agent_type": "analyst"}, "groups": {"gsheets-mcp": "off"}},
        {"when": {"surface": "web"}, "groups": {"gsheets-mcp": "shown"}},
      ),
      source="users/u1/tool-settings.json",
    )

  assert refused.value.source == "users/u1/tool-settings.json"
  assert refused.value.where == "rules[1].groups.gsheets-mcp"


def test_equally_specific_rules_that_can_never_meet_are_both_kept() -> None:
  rules = parse_tool_rules(
    _document(
      {"when": {"agent_type": "analyst"}, "groups": {"gsheets-mcp": "off"}},
      {"when": {"agent_type": "advisor"}, "groups": {"gsheets-mcp": "shown"}},
    ),
    source="test",
  )

  assert len(rules) == 2


@pytest.mark.parametrize(
  ("document", "where"),
  [
    ({"version": 2, "rules": []}, "version"),
    ({"version": [1], "rules": []}, "version"),
    (_document({"groups": {"a": ["off"]}}), "rules[0].groups.a"),
    (_document({"groups": {"a": {}}}), "rules[0].groups.a"),
    (_document({"when": {"run_kind": ["skill_run"]}, "groups": {"a": "off"}}), "rules[0].when.run_kind"),
    ({"version": 1, "rules": [], "approval_policy": "approve_all"}, "document"),
    (_document({"groups": {"gsheets-mcp": "hidden"}}), "rules[0].groups.gsheets-mcp"),
    (_document({"when": {"run_kind": "nightly"}, "groups": {"a": "off"}}), "rules[0].when.run_kind"),
    (_document({"when": {"channel": "web"}, "groups": {"a": "off"}}), "rules[0].when"),
    (_document({"when": {"skill": ""}, "groups": {"a": "off"}}), "rules[0].when.skill"),
    (_document({"when": {}, "groups": {}}), "rules[0].groups"),
    (_document({"groups": {"a": "off"}, "tools": ["x"]}), "rules[0]"),
  ],
)
def test_a_document_that_cannot_be_applied_names_where_it_is_wrong(
  document: dict, where: str,
) -> None:
  with pytest.raises(ToolRulesError) as refused:
    parse_tool_rules(document, source="test")

  assert refused.value.where == where


def test_a_documents_json_parses_back_to_an_equal_document() -> None:
  document = parse_tool_rules_document(
    _document(
      {"when": {}, "groups": {"fred-mcp": "on_demand", "edgar": "shown"}},
      {"when": {"skill": "comp-sheet", "agent_type": "analyst"}, "groups": {"fred-mcp": "off"}},
    ),
    source="test",
  )

  canonical = document.to_json()

  assert parse_tool_rules_document(canonical, source="test") == document
  assert canonical == _document(
    {"groups": {"fred-mcp": "on_demand", "edgar": "shown"}},
    {"when": {"agent_type": "analyst", "skill": "comp-sheet"}, "groups": {"fred-mcp": "off"}},
  )
  assert ToolRulesDocument().to_json() == _document()


class _Entry(BaseModel):
  tool_rules: Annotated[ToolRulesDocument, ToolRulesField("entry tool_rules")] | None = None


def test_a_model_field_parses_its_document_and_serialises_it_back() -> None:
  raw = _document({"when": {"run_kind": "skill_run"}, "groups": {"fred-mcp": "off"}})
  entry = _Entry.model_validate_json(json.dumps({"tool_rules": raw}))

  assert entry.tool_rules == parse_tool_rules_document(raw, source="test")
  assert _Entry(tool_rules=entry.tool_rules).tool_rules is entry.tool_rules
  assert entry.model_dump(mode="json") == {"tool_rules": raw}
  assert _Entry.model_json_schema()["properties"]["tool_rules"]["anyOf"][0] == {
    "additionalProperties": True, "type": "object",
  }
  with pytest.raises(ValidationError):
    _Entry.model_validate({"tool_rules": {"version": 2, "rules": []}})
