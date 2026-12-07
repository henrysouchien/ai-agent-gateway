"""The one owner answers which tools a situation has, from its three arguments alone."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent_workflow_contracts.tool_registration import ToolRouteKind
from agent_gateway.tool_availability import (
  AuthorityView,
  Placement,
  Posture,
  ProductDefaultsError,
  RegisteredTool,
  SkillDeclaration,
  SurfaceFacts,
  SurfaceRow,
  SurfaceTable,
  ToolSettings,
  ToolSituation,
  UnknownSurfaceError,
  ToolAnswer,
  ToolAnswerRecordError,
  ordered_tool_ids,
  on_demand_group_of,
  answer_tools,
  answer_tool_id,
  load_product_defaults,
  parse_tool_rules_document,
)

TOOLS = (
  RegisteredTool("write_cell", "addin_relay", None),
  RegisteredTool("load_tools", "local_handler", None),
  RegisteredTool("file_read", "local_handler", None),
  RegisteredTool("code_execute", "local_handler", None, frozenset({"code_backend"})),
  RegisteredTool("emit_ui_blocks", "local_handler", None, frozenset({"ui_blocks"})),
  RegisteredTool("run_bash", "local_handler", None, frozenset({"host_shell"})),
  RegisteredTool("memory_read", "local_handler", None),
  RegisteredTool("fms_apply", "local_handler", None),
  RegisteredTool("mcp__sheets__read_range", "mcp", "sheets"),
  RegisteredTool("mcp__sheets__write_range", "mcp", "sheets"),
  RegisteredTool("mcp__edgar__get_filing", "mcp", "edgar"),
  RegisteredTool("mcp__edgar__search", "mcp", "edgar"),
)
SURFACES = ("web", "excel", "unattended")


def _defaults(*rules: dict, packs: dict | None = None, core: dict | None = None):
  document = {
    "defaults_version": 3,
    "base": ["load_tools", "file_read", "code_execute"],
    "packs": packs if packs is not None else {"fms": ["fms_apply"]},
    "agent_types": {
      "analyst": {"core": core if core is not None else {"edgar": ["get_filing"]}},
      "advisor": {"core": {}},
    },
    "rules": {"version": 1, "rules": list(rules)},
  }
  return load_product_defaults(
    json.dumps(document).encode(), source="defaults.json", tools=TOOLS, surfaces=SURFACES,
  )


ANALYST = {
  "when": {"agent_type": "analyst"},
  "groups": {
    "local": "shown", "fms": "on_demand", "addin": "shown",
    "edgar:core": "shown", "edgar": "on_demand", "sheets": "on_demand",
  },
}


def _situation(**overrides) -> ToolSituation:
  values = {
    "surface": SurfaceFacts("web", frozenset(), renders_ui_blocks=True),
    "posture": Posture(host_shell=False, code_backend=True),
    "placement": Placement(servers=frozenset({"edgar", "sheets"}), canvas_build=False),
    "run_kind": "chat_turn",
    "person_present": True,
    "agent_type": "analyst",
  }
  values.update(overrides)
  return ToolSituation(**values)


def _rules(*rules: dict):
  return parse_tool_rules_document({"version": 1, "rules": list(rules)}, source="test")


def _ask(situation=None, authority=None, **settings):
  return answer_tools(
    situation or _situation(),
    authority or AuthorityView(),
    ToolSettings(product_defaults=settings.pop("defaults", None) or _defaults(ANALYST), **settings),
  )


def _state(answer, tool: str) -> str:
  if tool in answer.shown:
    return "shown"
  if tool in answer.available:
    return "on_demand"
  return "absent"


def _not_here(answer, tool: str):
  return next(entry for entry in answer.not_here if entry.tool == tool)


def test_the_answer_orders_the_base_set_first_and_groups_on_demand_tools_by_their_group() -> None:
  answer = _ask()

  assert answer.shown[:3] == ("load_tools", "file_read", "code_execute")
  assert "mcp__edgar__get_filing" in answer.shown
  assert answer.on_demand["edgar"] == ("mcp__edgar__search",)
  assert answer.on_demand["fms"] == ("fms_apply",)
  assert answer.defaults_version == 3 and len(answer.defaults_hash) == 64


def test_answer_record_round_trip_preserves_situation_and_refusals() -> None:
  answer = _ask(user_rules=_rules({"groups": {"memory_read": "off"}}))
  assert ToolAnswer.from_json(answer.to_json()) == answer
  assert answer.situation.agent_type == "analyst"
  assert answer.situation.surface == "web"
  assert _not_here(answer, "memory_read").reason == "setting"
  with pytest.raises(ToolAnswerRecordError):
    ToolAnswer.from_json({"version": -1}, source="parked")


def test_a_stored_answer_without_its_situation_is_refused_by_name() -> None:
  record = _ask().to_json()
  del record["situation"]
  with pytest.raises(ToolAnswerRecordError) as refused:
    ToolAnswer.from_json(record, source="parked")
  assert refused.value.source == "parked"
  assert refused.value.where == "answer"
  assert "'situation'" in refused.value.problem


def test_undeclared_off_tools_are_explained() -> None:
  answer = _ask(defaults=_defaults({"groups": {"edgar": "shown", "memory_read": "off"}}))
  assert _not_here(answer, "memory_read").reason == "setting"


def test_answer_tool_id_matches_a_startup_failed_servers_declared_registration() -> None:
  manager = SimpleNamespace(
    is_mcp_tool=lambda name: name == "read_range",
    get_server_for_tool=lambda name: "sheets" if name == "read_range" else None,
    get_policy_tool_name=lambda name: None,
  )
  answer = _ask()
  tool_id = answer_tool_id(manager, "read_range")
  assert tool_id == "mcp__sheets__read_range"
  assert tool_id in answer.available
  assert answer_tool_id(manager, "file_read") == "file_read"


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("refusal", ["placement", "authority", "parent", "setting"])
def test_an_off_tool_reports_other_refusals_before_its_setting(declared: bool, refusal: str) -> None:
  tool_id = "mcp__sheets__read_range"
  skill = SkillDeclaration("sheet", tools=(tool_id,), essential=frozenset({tool_id}))
  situation = _situation(
    skills=(skill,) if declared else (),
    placement=Placement(servers=frozenset() if refusal == "placement" else frozenset({"sheets", "edgar"}), canvas_build=False),
    parent_answer=_ask(launch_rules=_rules({"groups": {"sheets": "off"}})) if refusal == "parent" else None,
  )
  authority = AuthorityView(denied_servers={"sheets": "operator credentials"} if refusal in {"placement", "authority"} else {})
  answer = _ask(situation, authority, user_rules=_rules({"groups": {"sheets": "off"}}))
  entry = _not_here(answer, tool_id)
  assert (entry.reason, entry.layer, entry.essential) == (refusal, "user", declared)
  assert tool_id not in answer.available


def test_ordered_ids_keep_load_arrival_order_and_apply_local_unloads() -> None:
  from agent_gateway.mcp_activation import McpActivationFold
  answer = _ask()
  fold = McpActivationFold()
  assert ordered_tool_ids(answer, fold) == answer.shown
  assert on_demand_group_of(answer, "fms_apply") == "fms"
  assert on_demand_group_of(answer, "file_read") is None
  fold.load_local("fms", tools={"fms_apply"}, source="load_tools", definitions=())
  fold.record("sheets", tools={"write_range"}, whole_server=False, source="load_tools", definitions=())
  assert ordered_tool_ids(answer, fold) == (*answer.shown, "fms_apply", "mcp__sheets__write_range")
  fold.unload_local("fms", tools={"fms_apply"}, source="load_tools")
  assert ordered_tool_ids(answer, fold) == (*answer.shown, "mcp__sheets__write_range")


def test_a_users_rule_replaces_the_products_and_a_launch_rule_only_narrows() -> None:
  user = _rules({"groups": {"sheets": "shown", "memory_read": "off"}})
  launch = _rules({"groups": {"sheets": "on_demand", "memory_read": "shown", "edgar": "off"}})

  answer = _ask(user_rules=user, launch_rules=launch)

  assert _state(answer, "mcp__sheets__read_range") == "on_demand"  # user shown, launch narrowed
  assert _state(answer, "memory_read") == "absent"  # off after the user stays off
  assert _state(answer, "mcp__edgar__search") == "absent"
  assert _state(answer, "mcp__edgar__get_filing") == "absent"  # the server's core is part of the server
  assert {(o.group, o.layer) for o in answer.overrides} >= {("sheets", "user"), ("sheets", "launch")}


def test_within_a_layer_the_rule_naming_more_keys_wins() -> None:
  defaults = _defaults(
    ANALYST,
    {"when": {"agent_type": "analyst", "run_kind": "skill_run"}, "groups": {"local": "on_demand"}},
  )

  chat = _ask(defaults=defaults)
  skill_run = _ask(_situation(run_kind="skill_run"), defaults=defaults)

  assert _state(chat, "memory_read") == "shown"
  assert _state(skill_run, "memory_read") == "on_demand"


def test_the_narrowest_group_naming_a_tool_decides_it() -> None:
  defaults = _defaults({**ANALYST, "groups": {**ANALYST["groups"], "mcp__sheets__write_range": "off"}})

  answer = _ask(defaults=defaults)

  assert _state(answer, "mcp__sheets__read_range") == "on_demand"
  assert _state(answer, "mcp__sheets__write_range") == "absent"


def test_no_layer_switches_off_the_base_set() -> None:
  answer = _ask(user_rules=_rules({"groups": {"local": "off"}}), launch_rules=_rules({"groups": {"file_read": "off"}}))

  assert {"load_tools", "file_read", "code_execute"} <= set(answer.shown)
  assert _state(answer, "memory_read") == "absent"


def test_a_skills_declared_tool_is_shown_unless_a_layer_switched_it_off() -> None:
  skill = SkillDeclaration("comp-sheet", tools=("mcp__sheets__write_range", "memory_read"), essential=frozenset({"memory_read"}))

  answer = _ask(_situation(skills=(skill,)), user_rules=_rules({"groups": {"memory_read": "off"}}))

  assert "mcp__sheets__write_range" in answer.shown
  off = _not_here(answer, "memory_read")
  assert (off.reason, off.layer, off.essential) == ("setting", "user", True)


def test_a_launch_off_switches_off_a_declared_tool_no_earlier_layer_names() -> None:
  defaults = _defaults({"when": {"agent_type": "analyst"}, "groups": {"sheets": "on_demand"}})
  skill = SkillDeclaration("comp-sheet", tools=("memory_read", "fms_apply"))

  answer = _ask(
    _situation(skills=(skill,)), defaults=defaults,
    launch_rules=_rules({"groups": {"local": "off", "fms": "shown"}}),
  )

  off = _not_here(answer, "memory_read")
  assert (off.reason, off.layer) == ("setting", "launch")
  assert _state(answer, "memory_read") == "absent"
  assert _state(answer, "fms_apply") == "shown"  # launch never widens, and the declared tool stays shown


def test_a_missing_fact_makes_a_tool_not_here_with_its_reason() -> None:
  situation = _situation(
    surface=SurfaceFacts("unattended", frozenset(), renders_ui_blocks=False),
    placement=Placement(servers=frozenset({"edgar"}), canvas_build=False),
    missing_prerequisites={"fms_apply": "no claim authority"},
  )
  defaults = _defaults({**ANALYST, "groups": {**ANALYST["groups"], "run_bash": "shown", "emit_ui_blocks": "shown"}})

  answer = _ask(situation, defaults=defaults)

  assert {entry.tool: entry.reason for entry in answer.not_here} == {
    "write_cell": "surface",
    "emit_ui_blocks": "surface",
    "run_bash": "posture",
    "fms_apply": "prerequisite",
    "mcp__sheets__read_range": "placement",
    "mcp__sheets__write_range": "placement",
  }
  assert "sheets" not in answer.connect


def test_an_announced_addin_tool_is_shown_where_the_surface_provides_it() -> None:
  table = SurfaceTable({
    "excel": SurfaceRow("excel", frozenset({"addin_relay"}), False),
    "web": SurfaceRow("web", frozenset(), True),
  })

  on_excel = _ask(_situation(surface=table.facts("excel", announced={"addin_relay": {"write_cell"}})))
  on_web = _ask(_situation(surface=table.facts("web", announced={"addin_relay": {"write_cell"}})))

  assert "write_cell" in on_excel.shown
  assert _not_here(on_web, "write_cell").reason == "surface"
  with pytest.raises(UnknownSurfaceError):
    table.facts("unknown_typo", announced={})


def test_a_client_local_tool_is_shown_only_where_its_surface_provides_that_route() -> None:
  tools = (*TOOLS, RegisteredTool("local_bash", "client_local", None))
  surfaces = ("web", "excel", "terminal_local")
  document = {
    "defaults_version": 1,
    "base": ["load_tools"],
    "packs": {},
    "agent_types": {"analyst": {"core": {}}},
    "rules": {"version": 1, "rules": [
      {"when": {"agent_type": "analyst"}, "groups": {"local": "shown", "addin": "shown"}},
      {"when": {"surface": "terminal_local"}, "groups": {"terminal": "shown"}},
    ]},
  }
  defaults = load_product_defaults(json.dumps(document).encode(), source="d.json", tools=tools, surfaces=surfaces)
  table = SurfaceTable({
    "excel": SurfaceRow("excel", frozenset({"addin_relay"}), False),
    "web": SurfaceRow("web", frozenset(), True),
    "terminal_local": SurfaceRow("terminal_local", frozenset({"client_local"}), False),
  })
  announced: dict[ToolRouteKind, set[str]] = {"addin_relay": {"write_cell"}, "client_local": {"local_bash"}}

  def ask(surface: str):
    return answer_tools(
      _situation(surface=table.facts(surface, announced=announced)),
      AuthorityView(), ToolSettings(product_defaults=defaults),
    )

  assert defaults.groups["terminal"].kind == "terminal"
  assert defaults.groups["terminal"].tools == frozenset({"local_bash"})
  on_terminal = ask("terminal_local")
  assert "local_bash" in on_terminal.shown
  assert _not_here(on_terminal, "write_cell").reason == "surface"
  for other in ("web", "excel"):
    assert "local_bash" not in ask(other).available
  with pytest.raises(ValueError, match="not client route kinds"):
    SurfaceRow("bad", frozenset({"mcp"}), False)


def test_the_authority_view_is_applied_after_every_layer() -> None:
  authority = AuthorityView(
    denied_servers={"sheets": "operator credentials"},
    denied_tools={"memory_read": "invite role"},
    allowed_tools_by_server={"edgar": frozenset({"mcp__edgar__search"})},
  )

  answer = _ask(authority=authority, user_rules=_rules({"groups": {"sheets": "shown", "memory_read": "shown"}}))

  refused = {entry.tool: (entry.reason, entry.detail) for entry in answer.not_here if entry.reason == "authority"}
  assert refused["mcp__sheets__write_range"] == ("authority", "operator credentials")
  assert refused["memory_read"] == ("authority", "invite role")
  assert "mcp__edgar__get_filing" in refused
  assert answer.available.isdisjoint(refused)


def test_a_child_has_nothing_its_parent_lacks_beyond_its_private_routes() -> None:
  parent = _ask(launch_rules=_rules({"groups": {"sheets": "off"}}))
  skill = SkillDeclaration(
    "comp-sheet", tools=("mcp__sheets__read_range", "mcp__sheets__write_range"),
    private_tools=frozenset({"mcp__sheets__write_range"}),
  )

  child = _ask(_situation(run_kind="operation_child", parent_answer=parent, skills=(skill,)))

  assert _not_here(child, "mcp__sheets__read_range").reason == "parent"
  assert "mcp__sheets__write_range" in child.shown


def test_connect_names_the_servers_of_available_tools_and_a_skills_servers() -> None:
  skill = SkillDeclaration("external", servers=frozenset({"sheets", "drive"}))

  answer = _ask(_situation(skills=(skill,)), user_rules=_rules({"groups": {"sheets": "off"}}))

  assert answer.connect == ("edgar", "sheets")
  assert _not_here(answer, "drive").reason == "placement"


def test_an_unknown_group_in_a_users_rule_is_reported_not_refused() -> None:
  answer = _ask(user_rules=_rules({"groups": {"retired-server": "shown", "sheets": "shown"}}))

  entry = _not_here(answer, "retired-server")
  assert (entry.reason, entry.layer) == ("unknown_group", "user")
  assert "mcp__sheets__read_range" in answer.shown


def test_the_owner_refuses_to_answer_without_an_authority_view() -> None:
  with pytest.raises(TypeError):
    answer_tools(_situation(), None, ToolSettings(product_defaults=_defaults(ANALYST)))  # type: ignore[arg-type]  # the missing view is the case under test


@pytest.mark.parametrize(
  ("change", "where"),
  [
    ({"base": ["load_tools", "not_a_tool"]}, "base"),
    ({"packs": {"fms": ["fms_apply", "gone"]}}, "packs.fms"),
    ({"core": {"edgar": ["not_on_edgar"]}}, "agent_types.analyst.core.edgar"),
    ({"rules": [{"when": {"agent_type": "quant"}, "groups": {"local": "shown"}}]}, "rules.rules[0].when.agent_type"),
    ({"rules": [{"when": {"surface": "fax"}, "groups": {"local": "shown"}}]}, "rules.rules[0].when.surface"),
    ({"rules": [{"groups": {"retired-server": "shown"}}]}, "rules.rules[0].groups.retired-server"),
    ({"rules": [{"when": {"skill": "comp-sheet"}, "groups": {"sheets": "off"}}]}, "rules.rules[0].when.skill"),
  ],
)
def test_a_name_no_registration_owns_fails_the_defaults_at_parse(change: dict, where: str) -> None:
  document = {
    "defaults_version": 1,
    "base": change.get("base", ["load_tools"]),
    "packs": change.get("packs", {}),
    "agent_types": {"analyst": {"core": change.get("core", {})}},
    "rules": {"version": 1, "rules": change.get("rules", [])},
  }

  with pytest.raises(ProductDefaultsError) as refused:
    load_product_defaults(json.dumps(document).encode(), source="defaults.json", tools=TOOLS, surfaces=SURFACES)

  assert refused.value.where == where
