"""Which tools an agent has, decided in one place.

The design is ``docs/design/tool-availability-settings-one-owner-2026-11-11.md``.
A tool setting is never a safety control: what a call may do is authority's,
approval's and containment's. This module holds the settings' vocabulary and
their one parser; a product default, a user's settings file and a launch's
rules are all written in it. A user's or launch's rules cross every internal
boundary as a ``ToolRulesDocument``, parsed once where they enter. It also
holds the one owner, ``answer_tools``, and the typed values it is asked with.

**Groups.** A setting switches a group: a named set of tools a load brings in.

- ``<server>``: every tool registration places on that MCP server.
- ``<server>:core``: an agent type's chosen part of a server, defined per agent
  type in the defaults and switched by their rules like any group. It is not a
  profile's ``core_mcp_tools``, which is authority's reach, not what is shown.
- a pack: a named set of local tools or of one server's tools, product-wide.
- ``local``: every registered local tool; ``addin``: every add-in tool;
  ``terminal``: every tool the terminal's local runner runs on the user's machine.
- a tool id (a local tool's name, or ``mcp__<server>__<tool>``) names that tool.

Groups nest, so a tool's state in a layer is decided by the narrowest group
that layer names for it (a tool, then a core, then a pack, then a server,
``local`` or ``addin``; two packs of one tool: the more open state), and for
that group by the applying rule naming the most keys. The product layer
applies first; wherever a user's rule names a group holding a tool, the
user's state replaces the product's for that tool; a launch rule only narrows
(shown, then on demand, then off). A group no layer names is not available.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, get_args

from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema

from agent_workflow_contracts.next_call import next_call
from agent_workflow_contracts.tool_registration import CLIENT_ROUTE_KINDS, ToolNeed, ToolRouteKind

if TYPE_CHECKING:
  from .mcp_activation import McpActivationFold
  from .sealed_tool_loads import SealedToolSet

GroupState = Literal["shown", "on_demand", "off"]
RunKind = Literal["chat_turn", "unattended_run", "skill_run", "operation_child"]
RuleKey = Literal["agent_type", "surface", "run_kind", "skill", "model_route"]

GROUP_STATES: frozenset[str] = frozenset(get_args(GroupState))
RUN_KINDS: frozenset[str] = frozenset(get_args(RunKind))
RULE_KEYS: tuple[str, ...] = get_args(RuleKey)

TOOL_RULES_VERSION = 1


class ToolRulesError(ValueError):
  """A rules document that cannot be applied, with the place that is wrong."""

  def __init__(self, source: str, where: str, problem: str) -> None:
    super().__init__(f"{source}: {where}: {problem}")
    self.source = source
    self.where = where
    self.problem = problem


@dataclass(frozen=True, slots=True)
class ToolRule:
  """One rule: for the situations it names, the state of some groups.

  A key left ``None`` matches any value. A rule that names more keys is more
  specific and wins within its layer.
  """

  groups: Mapping[str, GroupState]
  agent_type: str | None = None
  surface: str | None = None
  run_kind: RunKind | None = None
  skill: str | None = None
  model_route: str | None = None

  @property
  def specificity(self) -> int:
    return sum(getattr(self, key) is not None for key in RULE_KEYS)

  def applies_to(self, when: Mapping[str, str | None]) -> bool:
    """Whether this rule matches a situation's five key values."""
    return all(
      getattr(self, key) is None or getattr(self, key) == when.get(key)
      for key in RULE_KEYS
    )

  def can_meet(self, other: ToolRule) -> bool:
    """Whether some situation matches both rules."""
    return all(
      getattr(self, key) is None
      or getattr(other, key) is None
      or getattr(self, key) == getattr(other, key)
      for key in RULE_KEYS
    )


def parse_tool_rules(raw: object, *, source: str) -> tuple[ToolRule, ...]:
  """Parse one rules document; refuse what cannot be applied as written.

  The document is ``{"version": 1, "rules": [{"when": {...}, "groups": {...}}]}``.
  ``when`` may name any of the five keys; ``groups`` maps a group name to a
  state. Extra keys are refused. Two rules of one document that name the same
  number of keys, can apply to one situation and give a group different states
  are refused, because neither wins. Whether a group name exists is not decided
  here: a name the product or the placement no longer has is reported by the
  answer, not refused at parse.
  """

  if not isinstance(raw, Mapping):
    raise ToolRulesError(source, "document", "must be an object")
  extra = set(raw) - {"version", "rules"}
  if extra:
    raise ToolRulesError(source, "document", f"unknown key {sorted(extra)[0]!r}")
  version = raw.get("version")
  if type(version) is not int or version != TOOL_RULES_VERSION:
    raise ToolRulesError(source, "version", f"must be {TOOL_RULES_VERSION}")
  raw_rules = raw.get("rules")
  if not isinstance(raw_rules, list):
    raise ToolRulesError(source, "rules", "must be a list")

  rules: list[ToolRule] = []
  for index, raw_rule in enumerate(raw_rules):
    where = f"rules[{index}]"
    if not isinstance(raw_rule, Mapping):
      raise ToolRulesError(source, where, "must be an object")
    extra = set(raw_rule) - {"when", "groups"}
    if extra:
      raise ToolRulesError(source, where, f"unknown key {sorted(extra)[0]!r}")
    when = raw_rule.get("when", {})
    if not isinstance(when, Mapping):
      raise ToolRulesError(source, f"{where}.when", "must be an object")
    extra = set(when) - set(RULE_KEYS)
    if extra:
      raise ToolRulesError(source, f"{where}.when", f"unknown key {sorted(extra)[0]!r}")
    keys: dict[str, str] = {}
    for key, value in when.items():
      if type(value) is not str or not value or value != value.strip():
        raise ToolRulesError(source, f"{where}.when.{key}", "must be a non-empty string")
      keys[key] = value
    if "run_kind" in keys and keys["run_kind"] not in RUN_KINDS:
      raise ToolRulesError(
        source, f"{where}.when.run_kind", f"must be one of {sorted(RUN_KINDS)}",
      )
    raw_groups = raw_rule.get("groups")
    if not isinstance(raw_groups, Mapping) or not raw_groups:
      raise ToolRulesError(source, f"{where}.groups", "must be a non-empty object")
    groups: dict[str, GroupState] = {}
    for group, state in raw_groups.items():
      if type(group) is not str or not group or group != group.strip():
        raise ToolRulesError(source, f"{where}.groups", "a group name must be a non-empty string")
      if type(state) is not str or state not in GROUP_STATES:
        raise ToolRulesError(
          source, f"{where}.groups.{group}", f"must be one of {sorted(GROUP_STATES)}",
        )
      groups[group] = state  # type: ignore[assignment]  # checked against GROUP_STATES above
    rules.append(ToolRule(groups=MappingProxyType(groups), **keys))  # type: ignore[arg-type]  # run_kind checked above

  for index, rule in enumerate(rules):
    for other_index in range(index):
      other = rules[other_index]
      if rule.specificity != other.specificity or not rule.can_meet(other):
        continue
      for group in sorted(set(rule.groups) & set(other.groups)):
        if rule.groups[group] != other.groups[group]:
          raise ToolRulesError(
            source,
            f"rules[{index}].groups.{group}",
            f"conflicts with rules[{other_index}]: both apply to one situation "
            "with the same number of keys and give different states",
          )
  return tuple(rules)


@dataclass(frozen=True, slots=True)
class ToolRulesDocument:
  """One parsed rules document: the value a user's or launch's rules travel as.

  Built from outside input only by ``parse_tool_rules_document``; the empty
  document (no rules of one's own) is ``ToolRulesDocument()``. ``to_json`` is the
  canonical document, which parses back to an equal value: ``version``, then
  ``rules``, each rule's ``when`` (omitted when the rule names no key) in
  ``RULE_KEYS`` order and its ``groups`` in the order written.
  """

  rules: tuple[ToolRule, ...] = ()

  def to_json(self) -> dict[str, Any]:
    return {"version": TOOL_RULES_VERSION, "rules": [_rule_json(rule) for rule in self.rules]}


def _rule_json(rule: ToolRule) -> dict[str, Any]:
  when = {key: getattr(rule, key) for key in RULE_KEYS if getattr(rule, key) is not None}
  if when:
    return {"when": when, "groups": dict(rule.groups)}
  return {"groups": dict(rule.groups)}


def parse_tool_rules_document(raw: object, *, source: str) -> ToolRulesDocument:
  """Parse one rules document from outside input; ``ToolRulesError`` names ``source``."""
  return ToolRulesDocument(parse_tool_rules(raw, source=source))


@dataclass(frozen=True, slots=True)
class ToolRulesField:
  """A model field carrying rules: ``Annotated[ToolRulesDocument, ToolRulesField(source)]``.

  JSON or a mapping is parsed with ``parse_tool_rules_document`` naming
  ``source`` (its refusal is the field's validation error); a document already
  parsed is the value itself. The field serialises as ``to_json()``, and its JSON
  schema is an object.
  """

  source: str

  def __get_pydantic_core_schema__(
    self, source_type: Any, handler: GetCoreSchemaHandler,
  ) -> core_schema.CoreSchema:
    document_schema = core_schema.dict_schema(core_schema.str_schema(), core_schema.any_schema())
    return core_schema.no_info_plain_validator_function(
      self._validate,
      json_schema_input_schema=document_schema,
      serialization=core_schema.plain_serializer_function_ser_schema(
        ToolRulesDocument.to_json, return_schema=document_schema,
      ),
    )

  def _validate(self, value: object) -> ToolRulesDocument:
    if isinstance(value, ToolRulesDocument):
      return value
    return parse_tool_rules_document(value, source=self.source)


# ---------------------------------------------------------------- groups and registration

GroupKind = Literal["tool", "core", "pack", "server", "local", "addin", "terminal"]
Layer = Literal["product", "user", "launch"]
NotHereReason = Literal[
  "surface",        # the surface lacks the tool, or a need of it (UI blocks)
  "posture",        # containment's posture lacks a need (host shell, code backend)
  "placement",      # no route to its server here, or no canvas build
  "prerequisite",   # a session prerequisite of its handler is missing this turn
  "setting",        # a layer switched it off
  "parent",         # the parent's answer does not have it
  "authority",      # the authority view refuses it
  "unknown_group",  # a rule names a group this product or placement does not have
  "unregistered",   # a skill declares a tool no registration owns
]

LOCAL_GROUP = "local"
ADDIN_GROUP = "addin"
TERMINAL_GROUP = "terminal"
CORE_SUFFIX = ":core"
PRODUCT_DEFAULTS_KEYS = ("defaults_version", "base", "packs", "agent_types", "rules")

_GROUP_RANK: Mapping[str, int] = MappingProxyType({
  "tool": 0, "core": 1, "pack": 2, "server": 3, "local": 3, "addin": 3, "terminal": 3,
})
_OPENNESS: Mapping[str, int] = MappingProxyType({"off": 0, "on_demand": 1, "shown": 2})


def mcp_tool_id(server: str, name: str) -> str:
  """The id an MCP tool has in an answer: unambiguous across servers."""
  return f"mcp__{server}__{name}"


def answer_tool_id(mcp: Any, tool_name: str) -> str:
  """The id an answer keys the tool a caller named under.

  An MCP tool the client serves is ``mcp__<server>__<logical name>``; any other
  name (a local or add-in tool, or a name no server serves) is its own id.
  """
  if mcp.is_mcp_tool(tool_name):
    server = mcp.get_server_for_tool(tool_name)
    if server is not None:
      policy_name = mcp.get_policy_tool_name(tool_name)
      return mcp_tool_id(server, tool_name if policy_name is None else policy_name)
  return tool_name


@dataclass(frozen=True, slots=True)
class RegisteredTool:
  """One registration row as the owner reads it: its id, route and needs."""

  tool_id: str
  route_kind: ToolRouteKind
  server: str | None
  needs: frozenset[ToolNeed] = frozenset()


@dataclass(frozen=True, slots=True)
class ToolGroup:
  name: str
  kind: GroupKind
  tools: frozenset[str]


class ProductDefaultsError(ToolRulesError):
  """The product defaults file cannot be used; a build-time refusal."""


@dataclass(frozen=True, slots=True)
class ProductDefaults:
  """The parsed product defaults file, checked against registration.

  ``version`` is the file's declared version and ``content_hash`` the sha256
  of its bytes; every answer names both.
  """

  version: int
  content_hash: str
  source: str
  tools: Mapping[str, RegisteredTool]
  base: tuple[str, ...]
  groups: Mapping[str, ToolGroup]
  agent_type_groups: Mapping[str, Mapping[str, ToolGroup]]
  rules: tuple[ToolRule, ...]

  @property
  def agent_types(self) -> frozenset[str]:
    return frozenset(self.agent_type_groups)

  def group(self, name: str, agent_type: str) -> ToolGroup | None:
    """The group a rule's name means for one agent type, or None."""
    found = self.agent_type_groups.get(agent_type, {}).get(name) or self.groups.get(name)
    if found is not None:
      return found
    if name in self.tools:
      return ToolGroup(name=name, kind="tool", tools=frozenset({name}))
    return None


def _string_list(raw: object, *, source: str, where: str) -> list[str]:
  if not isinstance(raw, list):
    raise ProductDefaultsError(source, where, "must be a list")
  for item in raw:
    if type(item) is not str or not item or item != item.strip():
      raise ProductDefaultsError(source, where, "every entry must be a non-empty string")
  if len(set(raw)) != len(raw):
    raise ProductDefaultsError(source, where, "names a tool twice")
  return list(raw)


def load_product_defaults(
  data: bytes,
  *,
  source: str,
  tools: Sequence[RegisteredTool],
  surfaces: Collection[str],
) -> ProductDefaults:
  """Parse the product defaults file's bytes, checking every name it uses.

  ``tools`` is registration, in its order; ``surfaces`` the surface table's
  names. A tool, server, pack, agent type or surface the file names that
  neither owns is refused here, so a wrong name fails the build, not a session.
  """

  try:
    raw = json.loads(data)
  except ValueError as exc:
    raise ProductDefaultsError(source, "document", f"is not JSON: {exc}") from None
  if not isinstance(raw, Mapping):
    raise ProductDefaultsError(source, "document", "must be an object")
  if set(raw) != set(PRODUCT_DEFAULTS_KEYS):
    wrong = sorted(set(raw) ^ set(PRODUCT_DEFAULTS_KEYS))[0]
    raise ProductDefaultsError(
      source, "document", f"keys must be exactly {list(PRODUCT_DEFAULTS_KEYS)} (not {wrong!r})",
    )
  version = raw["defaults_version"]
  if type(version) is not int or version < 1:
    raise ProductDefaultsError(source, "defaults_version", "must be a positive integer")

  by_id: dict[str, RegisteredTool] = {}
  for tool in tools:
    if tool.tool_id in by_id:
      raise ProductDefaultsError(source, "registration", f"tool id {tool.tool_id!r} is registered twice")
    by_id[tool.tool_id] = tool
  servers: dict[str, set[str]] = {}
  for tool in by_id.values():
    if tool.route_kind == "mcp":
      if not tool.server:
        raise ProductDefaultsError(source, "registration", f"MCP tool {tool.tool_id!r} has no server")
      servers.setdefault(tool.server, set()).add(tool.tool_id)

  def known_tool(name: str, where: str) -> str:
    if name not in by_id:
      raise ProductDefaultsError(source, where, f"{name!r} is not a registered tool")
    return name

  base = tuple(known_tool(name, "base") for name in _string_list(raw["base"], source=source, where="base"))

  groups: dict[str, ToolGroup] = {
    LOCAL_GROUP: ToolGroup(LOCAL_GROUP, "local", frozenset(
      t.tool_id for t in by_id.values() if t.route_kind == "local_handler")),
    ADDIN_GROUP: ToolGroup(ADDIN_GROUP, "addin", frozenset(
      t.tool_id for t in by_id.values() if t.route_kind == "addin_relay")),
    TERMINAL_GROUP: ToolGroup(TERMINAL_GROUP, "terminal", frozenset(
      t.tool_id for t in by_id.values() if t.route_kind == "client_local")),
  }
  for server, members in servers.items():
    if server in groups or server in by_id:
      raise ProductDefaultsError(source, "registration", f"server {server!r} collides with a group or tool name")
    groups[server] = ToolGroup(server, "server", frozenset(members))

  raw_packs = raw["packs"]
  if not isinstance(raw_packs, Mapping):
    raise ProductDefaultsError(source, "packs", "must be an object")
  for name, members in raw_packs.items():
    where = f"packs.{name}"
    if type(name) is not str or not name or name != name.strip() or CORE_SUFFIX in name:
      raise ProductDefaultsError(source, "packs", f"pack name {name!r} is not a plain non-empty name")
    if name in groups or name in by_id:
      raise ProductDefaultsError(source, where, "collides with a server, a built-in group or a tool")
    names = _string_list(members, source=source, where=where)
    if not names:
      raise ProductDefaultsError(source, where, "must name at least one tool")
    groups[name] = ToolGroup(name, "pack", frozenset(known_tool(n, where) for n in names))

  raw_types = raw["agent_types"]
  if not isinstance(raw_types, Mapping) or not raw_types:
    raise ProductDefaultsError(source, "agent_types", "must be a non-empty object")
  agent_type_groups: dict[str, Mapping[str, ToolGroup]] = {}
  for agent_type, spec in raw_types.items():
    where = f"agent_types.{agent_type}"
    if type(agent_type) is not str or not agent_type or agent_type != agent_type.strip():
      raise ProductDefaultsError(source, "agent_types", "an agent type must be a non-empty name")
    if not isinstance(spec, Mapping) or set(spec) != {"core"} or not isinstance(spec["core"], Mapping):
      raise ProductDefaultsError(source, where, "must be exactly {\"core\": {<server>: [<tool>, ...]}}")
    own: dict[str, ToolGroup] = {}
    for server, names in spec["core"].items():
      if server not in servers:
        raise ProductDefaultsError(source, f"{where}.core", f"{server!r} is not a registered server")
      core_where = f"{where}.core.{server}"
      members = frozenset(mcp_tool_id(server, n) for n in _string_list(names, source=source, where=core_where))
      unknown = sorted(members - servers[server])
      if unknown:
        raise ProductDefaultsError(source, core_where, f"{unknown[0]!r} is not registered on {server}")
      own[server + CORE_SUFFIX] = ToolGroup(server + CORE_SUFFIX, "core", members)
    agent_type_groups[agent_type] = MappingProxyType(own)

  rules = parse_tool_rules(raw["rules"], source=f"{source} rules")
  for index, rule in enumerate(rules):
    where = f"rules.rules[{index}]"
    if rule.agent_type is not None and rule.agent_type not in agent_type_groups:
      raise ProductDefaultsError(source, f"{where}.when.agent_type", f"{rule.agent_type!r} is not an agent type of this file")
    if rule.surface is not None and rule.surface not in surfaces:
      raise ProductDefaultsError(source, f"{where}.when.surface", f"{rule.surface!r} is not in the surface table")
    if rule.skill is not None and "off" in rule.groups.values():
      raise ProductDefaultsError(source, f"{where}.when.skill", "a product default never switches a group off for one skill")
    scope = [rule.agent_type] if rule.agent_type is not None else list(agent_type_groups)
    for name in rule.groups:
      if not any(
        name in agent_type_groups[a] or name in groups or name in by_id for a in scope
      ):
        raise ProductDefaultsError(source, f"{where}.groups.{name}", "names no group or registered tool")

  return ProductDefaults(
    version=version,
    content_hash=hashlib.sha256(data).hexdigest(),
    source=source,
    tools=MappingProxyType(by_id),
    base=base,
    groups=MappingProxyType(groups),
    agent_type_groups=MappingProxyType(agent_type_groups),
    rules=rules,
  )


# ---------------------------------------------------------------- the situation

@dataclass(frozen=True, slots=True)
class SurfaceRow:
  """One row of the surface table: what a surface itself can provide.

  ``provides`` is the set of client route kinds the surface runs for itself
  (``CLIENT_ROUTE_KINDS``): the Excel add-in's relay, or the tools a terminal's
  local runner runs on the user's machine.
  """

  name: str
  provides: frozenset[ToolRouteKind]
  renders_ui_blocks: bool

  def __post_init__(self) -> None:
    if not self.provides <= CLIENT_ROUTE_KINDS:
      raise ValueError(
        f"surface {self.name!r} provides {sorted(self.provides - CLIENT_ROUTE_KINDS)}, "
        f"which are not client route kinds {sorted(CLIENT_ROUTE_KINDS)}",
      )


class UnknownSurfaceError(ValueError):
  """A surface name the table does not have; refused at the turn's entry."""

  def __init__(self, name: str, known: Collection[str]) -> None:
    super().__init__(f"unknown surface {name!r}; the surface table has {sorted(known)}")
    self.name = name


@dataclass(frozen=True, slots=True)
class SurfaceFacts:
  """A surface as one situation has it: what it announced for this user."""

  name: str
  announced_tools: frozenset[str]
  renders_ui_blocks: bool


@dataclass(frozen=True, slots=True)
class SurfaceTable:
  rows: Mapping[str, SurfaceRow]

  def facts(
    self,
    name: str,
    *,
    announced: Mapping[ToolRouteKind, Collection[str]],
  ) -> SurfaceFacts:
    """The surface facts for one entry; an unknown name is refused, never guessed.

    ``announced`` maps a client route kind to the tool ids the caller found
    announced for it; only the kinds this surface provides are kept.
    """
    row = self.rows.get(name)
    if row is None:
      raise UnknownSurfaceError(name, self.rows)
    return SurfaceFacts(
      name=row.name,
      announced_tools=frozenset(
        tool_id
        for kind, tool_ids in announced.items()
        if kind in row.provides
        for tool_id in tool_ids
      ),
      renders_ui_blocks=row.renders_ui_blocks,
    )


@dataclass(frozen=True, slots=True)
class Posture:
  """Containment's posture for the session.

  Whether a host shell is bound and a code backend exists; ``projection_drops``
  are the tools containment's schema projection drops for this posture.
  """

  host_shell: bool
  code_backend: bool
  projection_drops: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class Placement:
  """The machine's facts: the MCP servers configured for it; whether a canvas build exists."""

  servers: frozenset[str]
  canvas_build: bool

  def routes(self, server_id: str | None) -> bool:
    return server_id in self.servers


@dataclass(frozen=True, slots=True)
class SkillDeclaration:
  """A skill in play and what it declares, as tool ids in declaration order.

  ``private_tools`` are the operation's private routes, which a child holds
  beyond its parent's set; ``servers`` are servers it names to be connected.
  """

  name: str
  tools: tuple[str, ...] = ()
  essential: frozenset[str] = frozenset()
  private_tools: frozenset[str] = frozenset()
  servers: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ToolSituation:
  """Everything an answer depends on, parsed once where the turn or run enters.

  ``missing_prerequisites`` maps a tool to the session prerequisite its handler
  lacks this turn, as the handler installer publishes it.
  """

  surface: SurfaceFacts
  posture: Posture
  placement: Placement
  run_kind: RunKind
  person_present: bool
  agent_type: str
  skills: tuple[SkillDeclaration, ...] = ()
  model_route: str | None = None
  tenant: str | None = None
  parent_answer: ToolAnswer | None = None
  missing_prerequisites: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class AuthorityView:
  """What this session may use at all, as authority built it, with each reason.

  ``allowed_tools_by_server`` is a ceiling: on a server named there, only those
  tool ids. The owner applies the view after every layer and reports what it
  refuses; it never decides authority.
  """

  denied_servers: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
  denied_tools: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
  allowed_tools_by_server: Mapping[str, frozenset[str]] = field(default_factory=lambda: MappingProxyType({}))
  ceiling_reasons: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

  def refusal(self, tool: RegisteredTool) -> str | None:
    if tool.server is not None and tool.server in self.denied_servers:
      return self.denied_servers[tool.server]
    if tool.tool_id in self.denied_tools:
      return self.denied_tools[tool.tool_id]
    ceiling = self.allowed_tools_by_server.get(tool.server) if tool.server is not None else None
    if ceiling is not None and tool.tool_id not in ceiling:
      return self.ceiling_reasons.get(tool.server or "", f"outside the ceiling on {tool.server}")
    return None


@dataclass(frozen=True, slots=True)
class ToolSettings:
  """The three layers: the product's defaults, the user's rules (none: no settings), a launch's rules (none: the launch carried none)."""

  product_defaults: ProductDefaults
  user_rules: ToolRulesDocument | None = None
  launch_rules: ToolRulesDocument | None = None


# ---------------------------------------------------------------- the answer

@dataclass(frozen=True, slots=True)
class NotHere:
  """A tool the situation asked for and did not get, with its one reason.

  ``layer`` names the layer that asked for it (or switched it off); ``None``
  for the base set and a skill's declaration.
  """

  tool: str
  reason: NotHereReason
  detail: str
  layer: Layer | None
  essential: bool = False


@dataclass(frozen=True, slots=True)
class GroupOverride:
  """A group a user's or launch rule set for this situation, and to what."""

  group: str
  state: GroupState
  layer: Layer


@dataclass(frozen=True, slots=True)
class ToolAnswerSituation:
  """The situation keys an answer was asked with, recorded alongside it."""

  agent_type: str
  surface: str
  run_kind: RunKind
  model_route: str | None = None
  tenant: str | None = None
  skills: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolAnswer:
  available: frozenset[str]
  shown: tuple[str, ...]
  on_demand: Mapping[str, tuple[str, ...]]
  not_here: tuple[NotHere, ...]
  connect: tuple[str, ...]
  overrides: tuple[GroupOverride, ...]
  defaults_version: int
  defaults_hash: str
  situation: ToolAnswerSituation

  def to_json(self) -> dict[str, Any]:
    return tool_answer_record(self)

  @classmethod
  def from_json(cls, raw: object, *, source: str = "tool_answer") -> ToolAnswer:
    return parse_tool_answer_record(raw, source=source)


class ToolAnswerRecordError(ValueError):
  """A stored answer record that cannot be read as a ``ToolAnswer``, with the place that is wrong."""

  def __init__(self, source: str, where: str, problem: str) -> None:
    super().__init__(f"{source}: {where}: {problem}")
    self.source = source
    self.where = where
    self.problem = problem


class ToolAnswerPinError(RuntimeError):
  """A continuation that cannot run on its source's answer: none was recorded
  (``tool_answer_unpinned``) or the product defaults changed since
  (``tool_defaults_changed``). Nobody can retry it; the source ends."""

  def __init__(self, code: Literal["tool_answer_unpinned", "tool_defaults_changed"], message: str) -> None:
    super().__init__(message)
    self.code = code


def tool_answer_record(answer: ToolAnswer) -> dict[str, Any]:
  """The JSON form of an answer, as a run's admission record keeps it.

  ``parse_tool_answer_record`` reads it back to an equal answer.
  """

  payload: dict[str, Any] = {
    "available": sorted(answer.available),
    "shown": list(answer.shown),
    "on_demand": {group: list(tools) for group, tools in answer.on_demand.items()},
    "not_here": [
      {
        "tool": entry.tool,
        "reason": entry.reason,
        "detail": entry.detail,
        "layer": entry.layer,
        "essential": entry.essential,
      }
      for entry in answer.not_here
    ],
    "connect": list(answer.connect),
    "overrides": [
      {"group": entry.group, "state": entry.state, "layer": entry.layer}
      for entry in answer.overrides
    ],
    "defaults_version": answer.defaults_version,
    "defaults_hash": answer.defaults_hash,
  }
  payload["situation"] = {
    "agent_type": answer.situation.agent_type,
    "surface": answer.situation.surface,
    "run_kind": answer.situation.run_kind,
    "model_route": answer.situation.model_route,
    "tenant": answer.situation.tenant,
    "skills": list(answer.situation.skills),
  }
  return payload


_ANSWER_KEYS = frozenset({
  "available", "shown", "on_demand", "not_here", "connect", "overrides",
  "defaults_version", "defaults_hash", "situation",
})
_SITUATION_KEYS = frozenset({
  "agent_type", "surface", "run_kind", "model_route", "tenant", "skills",
})
_NOT_HERE_KEYS = frozenset({"tool", "reason", "detail", "layer", "essential"})
_OVERRIDE_KEYS = frozenset({"group", "state", "layer"})


def parse_tool_answer_record(raw: object, *, source: str) -> ToolAnswer:
  """Parse one stored answer record from outside input; ``ToolAnswerRecordError`` names ``source``.

  The record is exactly what ``tool_answer_record`` writes: every key present,
  no other key, each value of its own type. A record that is not that is
  refused, never repaired.
  """

  reasons: frozenset[str] = frozenset(get_args(NotHereReason))
  layers: frozenset[str] = frozenset(get_args(Layer))

  def refuse(where: str, problem: str) -> ToolAnswerRecordError:
    return ToolAnswerRecordError(source, where, problem)

  def mapping(value: object, where: str, keys: frozenset[str] | None) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
      raise refuse(where, "must be an object")
    if keys is not None:
      missing = sorted(keys - set(value))
      if missing:
        raise refuse(where, f"missing key {missing[0]!r}")
      extra = sorted(set(value) - keys)
      if extra:
        raise refuse(where, f"unknown key {extra[0]!r}")
    return value

  def text(value: object, where: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str or (not value and not allow_empty):
      raise refuse(where, "must be a string" if allow_empty else "must be a non-empty string")
    return value

  def texts(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
      raise refuse(where, "must be a list")
    return tuple(text(item, f"{where}[{index}]") for index, item in enumerate(value))

  if not isinstance(raw, Mapping):
    raise refuse("answer", "must be an object")
  missing_keys = sorted(_ANSWER_KEYS - set(raw))
  if missing_keys:
    raise refuse("answer", f"missing key {missing_keys[0]!r}")
  extra_keys = sorted(set(raw) - _ANSWER_KEYS)
  if extra_keys:
    raise refuse("answer", f"unknown key {extra_keys[0]!r}")
  record = raw
  version = record["defaults_version"]
  if type(version) is not int:
    raise refuse("defaults_version", "must be an integer")
  available = texts(record["available"], "available")
  if len(set(available)) != len(available):
    raise refuse("available", "must not repeat a tool")
  raw_on_demand = mapping(record["on_demand"], "on_demand", None)
  on_demand = {
    text(group, "on_demand"): texts(tools, f"on_demand.{group}")
    for group, tools in raw_on_demand.items()
  }
  raw_not_here = record["not_here"]
  if not isinstance(raw_not_here, list):
    raise refuse("not_here", "must be a list")
  not_here: list[NotHere] = []
  for index, item in enumerate(raw_not_here):
    where = f"not_here[{index}]"
    entry = mapping(item, where, _NOT_HERE_KEYS)
    reason = entry["reason"]
    if type(reason) is not str or reason not in reasons:
      raise refuse(f"{where}.reason", f"must be one of {sorted(reasons)}")
    layer = entry["layer"]
    if layer is not None and (type(layer) is not str or layer not in layers):
      raise refuse(f"{where}.layer", f"must be null or one of {sorted(layers)}")
    if type(entry["essential"]) is not bool:
      raise refuse(f"{where}.essential", "must be a boolean")
    not_here.append(NotHere(
      tool=text(entry["tool"], f"{where}.tool"),
      reason=reason,  # type: ignore[arg-type]  # checked against NotHereReason above
      detail=text(entry["detail"], f"{where}.detail", allow_empty=True),
      layer=layer,  # type: ignore[arg-type]  # checked against Layer above
      essential=entry["essential"],
    ))
  raw_overrides = record["overrides"]
  if not isinstance(raw_overrides, list):
    raise refuse("overrides", "must be a list")
  overrides: list[GroupOverride] = []
  for index, item in enumerate(raw_overrides):
    where = f"overrides[{index}]"
    entry = mapping(item, where, _OVERRIDE_KEYS)
    state = entry["state"]
    if type(state) is not str or state not in GROUP_STATES:
      raise refuse(f"{where}.state", f"must be one of {sorted(GROUP_STATES)}")
    layer = entry["layer"]
    if type(layer) is not str or layer not in layers:
      raise refuse(f"{where}.layer", f"must be one of {sorted(layers)}")
    overrides.append(GroupOverride(
      group=text(entry["group"], f"{where}.group"),
      state=state,  # type: ignore[arg-type]  # checked against GROUP_STATES above
      layer=layer,  # type: ignore[arg-type]  # checked against Layer above
    ))
  sit = mapping(record["situation"], "situation", _SITUATION_KEYS)
  raw_run_kind = sit["run_kind"]
  if type(raw_run_kind) is not str or raw_run_kind not in RUN_KINDS:
    raise refuse("situation.run_kind", f"must be one of {sorted(RUN_KINDS)}")
  raw_model_route = sit["model_route"]
  if raw_model_route is not None:
    raw_model_route = text(raw_model_route, "situation.model_route")
  raw_tenant = sit["tenant"]
  if raw_tenant is not None:
    raw_tenant = text(raw_tenant, "situation.tenant")
  parsed_situation = ToolAnswerSituation(
    agent_type=text(sit["agent_type"], "situation.agent_type"),
    surface=text(sit["surface"], "situation.surface"),
    run_kind=raw_run_kind,  # type: ignore[arg-type]  # checked against RUN_KINDS above
    model_route=raw_model_route,
    tenant=raw_tenant,
    skills=texts(sit["skills"], "situation.skills"),
  )
  return ToolAnswer(
    available=frozenset(available),
    shown=texts(record["shown"], "shown"),
    on_demand=MappingProxyType(on_demand),
    not_here=tuple(not_here),
    connect=texts(record["connect"], "connect"),
    overrides=tuple(overrides),
    defaults_version=version,
    defaults_hash=text(record["defaults_hash"], "defaults_hash"),
    situation=parsed_situation,
  )


def on_demand_group_of(answer: ToolAnswer, tool_id: str) -> str | None:
  """The on-demand group whose load brings ``tool_id`` in, or ``None``."""
  for group, tools in answer.on_demand.items():
    if tool_id in tools:
      return group
  return None


def load_arguments(answer: ToolAnswer, tool_id: str) -> dict[str, Any] | None:
  """The ``load_tools`` arguments that load ``tool_id``: ``{"servers": [S]}`` for
  an MCP server group, ``{"pack": P}`` for any other group; ``None`` when the
  tool is not on demand."""
  group = on_demand_group_of(answer, tool_id)
  if group is None:
    return None
  if all(tool.startswith(f"mcp__{group}__") for tool in answer.on_demand[group]):
    return {"servers": [group]}
  return {"pack": group}


def ordered_tool_ids(
  answer: ToolAnswer,
  fold: McpActivationFold | None = None,
) -> tuple[str, ...]:
  """The one tools-array order: ``answer.shown``, then the session's loads in order.

  Only tools in ``answer.available`` enter, never duplicating ``answer.shown``
  or an earlier still-loaded tool, with local unloads removing their tools.
  """
  if fold is None or not fold.records:
    return answer.shown
  shown_set = frozenset(answer.shown)
  available = answer.available
  on_demand_rank: dict[str, int] = {}
  for group_tools in answer.on_demand.values():
    for tool_id in group_tools:
      on_demand_rank.setdefault(tool_id, len(on_demand_rank))

  def _record_order_key(tool_id: str) -> tuple[int, int, str]:
    if tool_id in on_demand_rank:
      return (0, on_demand_rank[tool_id], "")
    return (1, 0, tool_id)

  loaded: dict[str, None] = {}
  for record in fold.records:
    if record.group_kind == "mcp_server":
      prefix = f"mcp__{record.group}__"
      if record.whole_server:
        candidates = [
          tool_id
          for tool_id in available
          if tool_id.startswith(prefix) and tool_id not in shown_set
        ]
      else:
        raw_ids = [
          name if name.startswith("mcp__") else mcp_tool_id(record.group, name)
          for name in record.tools
        ]
        group_order = answer.on_demand.get(record.group)
        if group_order is not None:
          group_rank = {tid: idx for idx, tid in enumerate(group_order)}
          candidates = sorted(
            (tid for tid in raw_ids if tid in available and tid not in shown_set),
            key=lambda tid: (
              0 if tid in group_rank else 1,
              group_rank.get(tid, 0),
              _record_order_key(tid),
            ),
          )
        else:
          candidates = sorted(
            (tid for tid in raw_ids if tid in available and tid not in shown_set),
            key=_record_order_key,
          )
      if record.whole_server:
        candidates.sort(key=_record_order_key)
      for tool_id in candidates:
        loaded.setdefault(tool_id, None)
    else:
      if record.action == "load":
        group_order = answer.on_demand.get(record.group)
        if group_order is not None:
          group_rank = {tid: idx for idx, tid in enumerate(group_order)}
          candidates = sorted(
            (tid for tid in record.tools if tid in available and tid not in shown_set),
            key=lambda tid: (
              0 if tid in group_rank else 1,
              group_rank.get(tid, 0),
              _record_order_key(tid),
            ),
          )
        else:
          candidates = sorted(
            (tid for tid in record.tools if tid in available and tid not in shown_set),
            key=_record_order_key,
          )
        for tool_id in candidates:
          loaded.setdefault(tool_id, None)
      else:
        for tool_id in record.tools:
          loaded.pop(tool_id, None)
  return answer.shown + tuple(loaded)


# The one tool source a session's handlers and code cell read: a turn's or an
# unattended run's answer, or an admitted run's sealed set.
ToolSource: TypeAlias = "ToolAnswer | SealedToolSet"


def root_withheld_tools(answer: ToolAnswer) -> frozenset[str]:
  """What a root withholds from its children: the tools its answer refused for a
  setting or authority. A child checks session prerequisites itself."""
  return frozenset(entry.tool for entry in answer.not_here if entry.reason in {"setting", "authority"})


def call_name(tool_id: str) -> str:
  """The name a model calls a tool by: an MCP tool's bare name, else the id."""
  if tool_id.startswith("mcp__"):
    parts = tool_id.split("__", 2)
    if len(parts) == 3:
      return parts[2]
  return tool_id


def answer_excluded_tool_names(answer: ToolAnswer, registered: Collection[RegisteredTool]) -> set[str]:
  """The registered tools the answer does not make available, by call name."""
  return {call_name(tool.tool_id) for tool in registered} - {call_name(tool_id) for tool_id in answer.available}


def answer_call_refusal(
  answer: ToolAnswer,
  fold: McpActivationFold | None,
  tool_id: str,
  *,
  name: str | None = None,
) -> dict[str, Any] | None:
  """The refusal of a call the answer does not allow now, or ``None``.

  A tool outside ``answer.available`` is refused with its ``not_here`` entry
  (``unregistered`` when it has none); an on-demand tool not yet loaded is
  refused with the ``load_tools`` call for its group. ``name`` is the name the
  model called it by, for the message; it defaults to ``tool_id``.
  """
  shown_name = name if name is not None else tool_id
  if tool_id not in answer.available:
    entry = next((e for e in answer.not_here if e.tool == tool_id), None)
    reason, detail, layer = (
      (entry.reason, entry.detail, entry.layer) if entry is not None
      else ("unregistered", "not a tool of this session", None)
    )
    return {
      "code": "tool_unavailable", "reason": reason, "detail": detail,
      "message": f"Tool '{shown_name}' is not available ({reason}: {detail}).",
      "data": {"reason": reason, "detail": detail, **({"layer": layer} if layer is not None else {})},
    }
  arguments = load_arguments(answer, tool_id)
  if arguments is None or tool_id in ordered_tool_ids(answer, fold):
    return None
  group = arguments["servers"][0] if "servers" in arguments else arguments["pack"]
  return {
    "code": "tool_not_loaded",
    "message": f"Tool '{shown_name}' is available on demand and is not loaded; load it with load_tools and retry.",
    "details": {"tool_name": shown_name, "group": group},
    "next_call": next_call("load_tools", arguments),
  }


@dataclass(frozen=True, slots=True)
class _Decision:
  state: GroupState
  group: str
  layer: Layer


def _rule_applies(rule: ToolRule, situation: ToolSituation) -> bool:
  """A rule naming a skill applies when that skill is one of the skills in play."""
  when = {
    "agent_type": situation.agent_type,
    "surface": situation.surface.name,
    "run_kind": situation.run_kind,
    "model_route": situation.model_route,
  }
  skills = [skill.name for skill in situation.skills] or [None]
  return any(rule.applies_to({**when, "skill": skill}) for skill in skills)


def _layer_decisions(
  rules: Sequence[ToolRule],
  layer: Layer,
  situation: ToolSituation,
  defaults: ProductDefaults,
) -> tuple[dict[str, _Decision], dict[str, GroupState], list[str]]:
  """One layer's state for each tool it reaches, the groups it set, and the names it could not resolve."""

  best: dict[str, tuple[int, int, GroupState]] = {}
  for rule in rules:
    if not _rule_applies(rule, situation):
      continue
    for name, state in rule.groups.items():
      entry: tuple[int, int, GroupState] = (rule.specificity, _OPENNESS[state], state)
      if name not in best or entry[:2] > best[name][:2]:
        best[name] = entry
  chosen: dict[str, tuple[int, int, str, GroupState]] = {}
  unknown: list[str] = []
  for name in sorted(best):
    state = best[name][2]
    group = defaults.group(name, situation.agent_type)
    if group is None:
      unknown.append(name)
      continue
    rank = _GROUP_RANK[group.kind]
    for tool_id in group.tools:
      candidate = (rank, -_OPENNESS[state], name, state)
      if tool_id not in chosen or candidate < chosen[tool_id]:
        chosen[tool_id] = candidate
  decisions = {
    tool_id: _Decision(state=state, group=name, layer=layer)
    for tool_id, (_, _, name, state) in chosen.items()
  }
  set_groups: dict[str, GroupState] = {name: entry[2] for name, entry in best.items() if name not in unknown}
  return decisions, set_groups, unknown


def _fact_refusal(tool: RegisteredTool, situation: ToolSituation) -> tuple[NotHereReason, str] | None:
  if tool.route_kind == "mcp" and not situation.placement.routes(tool.server):
    return "placement", f"no route to {tool.server} on this placement"
  if tool.route_kind in CLIENT_ROUTE_KINDS and tool.tool_id not in situation.surface.announced_tools:
    return "surface", f"surface {situation.surface.name} has not announced it"
  for need in sorted(tool.needs):
    if need == "host_shell" and not situation.posture.host_shell:
      return "posture", "no host shell is bound"
    if need == "code_backend" and not situation.posture.code_backend:
      return "posture", "no code backend exists"
    if need == "canvas_build" and not situation.placement.canvas_build:
      return "placement", "no canvas build on this placement"
    if need == "ui_blocks" and not situation.surface.renders_ui_blocks:
      return "surface", f"surface {situation.surface.name} does not render UI blocks"
  if tool.tool_id in situation.posture.projection_drops:
    return "posture", "this posture's schema projection drops it"
  prerequisite = situation.missing_prerequisites.get(tool.tool_id)
  if prerequisite is not None:
    return "prerequisite", prerequisite
  return None


def _registered_tool_refusal(
  tool: RegisteredTool,
  situation: ToolSituation,
  authority: AuthorityView,
  private: set[str],
) -> tuple[NotHereReason, str] | None:
  """The refusal of a registered tool apart from its setting."""
  refusal = _fact_refusal(tool, situation)
  if refusal is not None:
    return refusal
  parent = situation.parent_answer
  if parent is not None and tool.tool_id not in parent.available and tool.tool_id not in private:
    return "parent", "the parent's answer does not have it"
  denied = authority.refusal(tool)
  return ("authority", denied) if denied is not None else None


def answer_tools(
  situation: ToolSituation,
  authority: AuthorityView,
  settings: ToolSettings,
) -> ToolAnswer:
  """Which tools this situation has, which it is shown, and how it reaches the rest.

  Pure: it reads only its three arguments. The base set is always shown; a
  skill's declared tools are shown unless a layer switched them off; every
  other tool has the state the layers give it. Then facts decide (the tool's
  route and needs against the surface, posture and placement; a missing
  session prerequisite), then the parent's answer bounds a child, and the
  authority view is applied last. Each tool asked for and not given is in
  ``not_here`` with its one reason.
  """

  if not isinstance(authority, AuthorityView):
    raise TypeError("answer_tools requires the session's AuthorityView; there is no default")
  defaults = settings.product_defaults
  if situation.agent_type not in defaults.agent_types:
    raise ValueError(
      f"agent type {situation.agent_type!r} is not in the product defaults ({defaults.source})",
    )

  state, _, _ = _layer_decisions(defaults.rules, "product", situation, defaults)
  user, user_groups, user_unknown = _layer_decisions(
    settings.user_rules.rules if settings.user_rules is not None else (), "user", situation, defaults,
  )
  launch, launch_groups, launch_unknown = _layer_decisions(
    settings.launch_rules.rules if settings.launch_rules is not None else (), "launch", situation, defaults,
  )
  state.update(user)
  declared_tools = {tool_id for skill in situation.skills for tool_id in skill.tools}
  for tool_id, decision in launch.items():
    current = state.get(tool_id)
    if current is not None:
      current_state = current.state
    elif tool_id in declared_tools:
      current_state = "shown"  # a declared tool is shown unless a layer switched it off
    else:
      continue
    if _OPENNESS[decision.state] < _OPENNESS[current_state]:
      state[tool_id] = decision

  base = set(defaults.base)
  declared: dict[str, None] = {}
  essential: set[str] = set()
  private: set[str] = set()
  for skill in situation.skills:
    declared.update(dict.fromkeys(skill.tools))
    essential |= skill.essential
    private |= skill.private_tools

  not_here: list[NotHere] = []
  wanted: dict[str, tuple[GroupState, str | None, Layer | None]] = {}
  for tool_id in declared:
    if tool_id not in defaults.tools:
      not_here.append(NotHere(tool_id, "unregistered", "no registration owns it", None, tool_id in essential))
  for tool_id in defaults.tools:
    decision = state.get(tool_id)
    if tool_id in base:
      wanted[tool_id] = ("shown", None, None)
    elif tool_id in declared:
      if decision is not None and decision.state == "off":
        refusal = _registered_tool_refusal(defaults.tools[tool_id], situation, authority, private)
        reason, detail = refusal if refusal is not None else ("setting", f"group {decision.group} is off")
        not_here.append(NotHere(
          tool_id, reason, detail, decision.layer, tool_id in essential,
        ))
      else:
        wanted[tool_id] = ("shown", None, None)
    elif decision is not None:
      if decision.state == "off":
        refusal = _registered_tool_refusal(defaults.tools[tool_id], situation, authority, private)
        reason, detail = refusal if refusal is not None else ("setting", f"group {decision.group} is off")
        not_here.append(NotHere(
          tool_id, reason, detail, decision.layer, False,
        ))
      else:
        wanted[tool_id] = (decision.state, decision.group, decision.layer)
  shown: list[str] = []
  on_demand: dict[str, list[str]] = {}
  for tool_id, (tool_state, group, layer) in wanted.items():
    tool = defaults.tools[tool_id]
    refusal = _registered_tool_refusal(tool, situation, authority, private)
    if refusal is not None:
      not_here.append(NotHere(tool_id, refusal[0], refusal[1], layer, tool_id in essential))
    elif tool_state == "shown":
      shown.append(tool_id)
    else:
      on_demand.setdefault(group or tool_id, []).append(tool_id)

  first = [t for t in defaults.base if t in shown]
  first += [t for t in declared if t in shown and t not in base]
  ordered = first + [t for t in shown if t not in base and t not in declared]
  available = frozenset(shown) | frozenset(t for tools in on_demand.values() for t in tools)

  later: tuple[tuple[Layer, dict[str, GroupState], list[str]], ...] = (
    ("user", user_groups, user_unknown),
    ("launch", launch_groups, launch_unknown),
  )
  for layer, _, unknown in later:
    for name in unknown:
      not_here.append(NotHere(name, "unknown_group", "no group or tool of this name here", layer))
  connect = {server for t in available if (server := defaults.tools[t].server) is not None}
  for skill in situation.skills:
    for server in sorted(skill.servers):
      if situation.placement.routes(server):
        connect.add(server)
      else:
        not_here.append(NotHere(server, "placement", f"skill {skill.name} names a server not configured here", None))
  overrides = tuple(
    GroupOverride(group=name, state=group_state, layer=layer)
    for layer, groups, _ in later
    for name, group_state in sorted(groups.items())
  )
  return ToolAnswer(
    available=available,
    shown=tuple(ordered),
    on_demand=MappingProxyType({name: tuple(tools) for name, tools in sorted(on_demand.items())}),
    not_here=tuple(not_here),
    connect=tuple(sorted(connect)),
    overrides=overrides,
    defaults_version=defaults.version,
    defaults_hash=defaults.content_hash,
    situation=ToolAnswerSituation(
      agent_type=situation.agent_type,
      surface=situation.surface.name,
      run_kind=situation.run_kind,
      model_route=situation.model_route,
      tenant=situation.tenant,
      skills=tuple(skill.name for skill in situation.skills),
    ),
  )


__all__ = [
  "ADDIN_GROUP",
  "AuthorityView",
  "CORE_SUFFIX",
  "GROUP_STATES",
  "GroupKind",
  "GroupOverride",
  "GroupState",
  "LOCAL_GROUP",
  "Layer",
  "NotHere",
  "NotHereReason",
  "Placement",
  "Posture",
  "ProductDefaults",
  "ProductDefaultsError",
  "RULE_KEYS",
  "RUN_KINDS",
  "RegisteredTool",
  "RuleKey",
  "RunKind",
  "SkillDeclaration",
  "SurfaceFacts",
  "SurfaceRow",
  "SurfaceTable",
  "TERMINAL_GROUP",
  "TOOL_RULES_VERSION",
  "ToolAnswer",
  "ToolAnswerRecordError",
  "ToolAnswerSituation",
  "ToolGroup",
  "ToolRule",
  "ToolRulesDocument",
  "ToolRulesError",
  "ToolRulesField",
  "ToolSettings",
  "ToolSituation",
  "UnknownSurfaceError",
  "answer_tools",
  "load_product_defaults",
  "answer_tool_id",
  "load_arguments",
  "mcp_tool_id",
  "on_demand_group_of",
  "ordered_tool_ids",
  "parse_tool_answer_record",
  "parse_tool_rules",
  "parse_tool_rules_document",
  "tool_answer_record",
]
