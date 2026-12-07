"""What a sealed child has, and what it loads.

A sealed child's grant is its *available* set, the tool-availability owner's
answer at its admission (``docs/design/tool-availability-settings-one-owner-2026-11-11.md``,
*Loading inside a sealed child is new work*). Its sealed ``on_demand_tool_ids``
are the part of the grant it is not first shown. Its tools array is the grant
minus that set, in the grant's order, and every load appends after it, in the
order loads were made (invariant I1: the cacheable prefix stays byte-stable).

A definition exists for every granted tool, frozen at admission: a load reads
the frozen definition, so a resume replays the same schemas. A load outside
the on-demand set is refused; a call to an on-demand tool not yet loaded is
refused with its ``load_tools`` call. A tool's handler and scope are the
dispatcher's; :class:`SealedToolSet` decides only whether the tool is in the
child's tools array.

Each load is one session ``LoadRecord`` (``agent_gateway/mcp_activation.py``),
recorded by the session fold's sink before it takes effect. A resume constructs
that fold from its durable records. The sealed snapshot holds
the definition of every granted tool, MCP tools included. Loads and replay
decide availability only; the snapshot's definitions always win, including
host-specific projections such as hosted-confined schemas.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from agent_workflow_contracts.next_call import next_call as build_next_call

from .mcp_activation import LoadSource, McpActivationFold
from .tool_definition import OriginatedToolDefinition


# The durable session-log event a ``run_agent`` child appends for each load.
TOOL_LOAD_EVENT_TYPE = "tool_load"
LOAD_TOOLS_TOOL_NAME = "load_tools"


class SealedToolSetError(ValueError):
  """A sealed record that cannot be read as a tool set: refused, never guessed."""


class ToolLoadNotRecorded(RuntimeError):
  """A load's durable record could not be written, so the load is refused."""


def sealed_load_groups(
  grant: Sequence[str],
  on_demand: Iterable[str],
  *,
  servers: Mapping[str, str | None],
  packs: Mapping[str, Iterable[str]] = MappingProxyType({}),
) -> Mapping[str, tuple[str, ...]]:
  """The groups a sealed child's ``load_tools`` names, each with its on-demand tools.

  ``servers`` maps a granted tool to its MCP server (``None`` for a local
  tool): an MCP tool loads with its server. ``packs`` are the named tool packs
  of the child's agent type: a local tool loads with its pack. A local tool in
  no pack loads by its own name. Every group lists tools in grant order.
  """

  pending = frozenset(on_demand)
  order = [tool_id for tool_id in grant if tool_id in pending]
  groups: dict[str, list[str]] = {}
  in_pack: set[str] = set()
  for pack, members in packs.items():
    member_set = frozenset(members)
    held = [tool_id for tool_id in order if tool_id in member_set and servers.get(tool_id) is None]
    if held:
      groups[pack] = held
      in_pack.update(held)
  for tool_id in order:
    server = servers.get(tool_id)
    if server is not None:
      groups.setdefault(server, []).append(tool_id)
    elif tool_id not in in_pack:
      groups.setdefault(tool_id, []).append(tool_id)
  return MappingProxyType({name: tuple(tools) for name, tools in sorted(groups.items())})


class SealedToolSet:
  """A sealed child's tools array: shown first, then its loads in load order."""

  def __init__(
    self,
    definitions: Iterable[Mapping[str, Any]],
    *,
    grant: Sequence[str],
    on_demand: Iterable[str],
    groups: Mapping[str, Sequence[str]],
    server_groups: Iterable[str] = (),
    activation_fold: McpActivationFold,
  ) -> None:
    by_name: dict[str, Mapping[str, Any]] = {}
    for definition in definitions:
      name = definition.get("name")
      if type(name) is str and name in grant:
        by_name[name] = definition
    missing = [tool_id for tool_id in grant if tool_id not in by_name]
    if missing:
      raise SealedToolSetError(
        "provider tool definitions are missing for grant: " + ", ".join(sorted(missing))
      )
    pending = frozenset(on_demand)
    outside = sorted(pending - frozenset(grant))
    if outside:
      raise SealedToolSetError(
        "on-demand tools outside the grant: " + ", ".join(outside)
      )
    for group, members in groups.items():
      stray = sorted(frozenset(members) - pending)
      if stray:
        raise SealedToolSetError(f"load group {group!r} names tools not on demand: {', '.join(stray)}")
    self._grant = tuple(grant)
    self._definitions = MappingProxyType(dict(by_name))
    self._on_demand = pending
    self._groups = MappingProxyType({name: tuple(members) for name, members in groups.items()})
    self._server_groups = frozenset(server_groups)
    self._fold = activation_fold

  @classmethod
  def for_grant(
    cls,
    definitions: Iterable[Mapping[str, Any]],
    *,
    grant: Sequence[str],
    on_demand: Iterable[str],
    servers: Mapping[str, str | None],
    packs: Mapping[str, Iterable[str]] = MappingProxyType({}),
    activation_fold: McpActivationFold,
  ) -> SealedToolSet:
    """The tool set of one sealed grant, its load groups derived from its routes and packs."""
    pending = frozenset(on_demand)
    return cls(
      definitions,
      grant=grant,
      on_demand=pending,
      groups=sealed_load_groups(grant, pending, servers=servers, packs=packs),
      server_groups=frozenset(server for server in servers.values() if server is not None),
      activation_fold=activation_fold,
    )

  @property
  def grant(self) -> tuple[str, ...]:
    return self._grant

  @property
  def on_demand(self) -> frozenset[str]:
    return self._on_demand

  @property
  def loaded(self) -> tuple[str, ...]:
    loaded: dict[str, None] = {}
    for record in self._fold.records:
      for tool_id in self._grant:
        if tool_id not in self._on_demand:
          continue
        if tool_id not in record.tools and not (
          record.whole_server and tool_id in record.definitions
        ):
          continue
        if record.action == "load":
          loaded.setdefault(tool_id, None)
        else:
          loaded.pop(tool_id, None)
    return tuple(loaded)

  @property
  def server_groups(self) -> frozenset[str]:
    """The load groups that are MCP servers (loaded with ``servers``, not ``pack``)."""
    return self._server_groups

  def shown_names(self) -> tuple[str, ...]:
    """The tools array's names: the grant minus on demand, then loads in load order."""
    first = tuple(tool_id for tool_id in self._grant if tool_id not in self._on_demand)
    return first + self.loaded

  def is_shown(self, tool_name: str) -> bool:
    return tool_name in self._definitions and (
      tool_name not in self._on_demand or tool_name in self.loaded
    )

  def definitions(self) -> list[dict[str, Any]]:
    """The provider definitions of the tools array, in its order."""
    return [dict(self._definitions[tool_id]) for tool_id in self.shown_names()]

  def granted_definitions(self) -> list[dict[str, Any]]:
    """The frozen definition of every granted tool, in grant order, loaded or not."""
    return [dict(self._definitions[tool_id]) for tool_id in self._grant]

  def load_menu(self) -> dict[str, list[str]]:
    """Each group with the on-demand tools it would still add."""
    return {
      group: [tool_id for tool_id in members if tool_id not in self.loaded]
      for group, members in self._groups.items()
      if any(tool_id not in self.loaded for tool_id in members)
    }

  def group_of(self, tool_name: str) -> str | None:
    for group, members in self._groups.items():
      if tool_name in members:
        return group
    return None

  def load_arguments(self, tool_name: str) -> dict[str, Any] | None:
    """The ``load_tools`` arguments that load an on-demand tool not yet loaded, or ``None``."""
    if tool_name not in self._on_demand or tool_name in self.loaded:
      return None
    group = self.group_of(tool_name) or tool_name
    return {"servers": [group]} if group in self._server_groups else {"pack": group}

  def unloaded_call_refusal(self, tool_name: str) -> dict[str, Any] | None:
    """The refusal of a call to an on-demand tool not yet loaded, with its load call."""
    arguments = self.load_arguments(tool_name)
    if arguments is None:
      return None
    group = arguments["servers"][0] if "servers" in arguments else arguments["pack"]
    return {
      "code": "tool_not_loaded",
      "message": (
        f"Tool '{tool_name}' is available on demand and is not loaded; "
        f"load it with load_tools and retry."
      ),
      "details": {"tool_name": tool_name, "group": group},
      "next_call": build_next_call(LOAD_TOOLS_TOOL_NAME, arguments),
    }

  def load(
    self,
    *,
    servers: Sequence[str] = (),
    pack: str | None = None,
    tools: Collection[str] | None = None,
    source: LoadSource = "load_tools",
  ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load the named groups; a name outside the on-demand menu is refused.

    Each group that adds a tool is recorded by the fold before it takes
    effect; a sink that fails leaves the tool set as it was.
    """

    names = [*servers, *([pack] if pack is not None else [])]
    if not names:
      return None, {
        "code": "invalid_input",
        "message": "load_tools needs servers or a pack.",
        "load_menu": self.load_menu(),
      }
    unknown = [name for name in names if name not in self._groups]
    if unknown:
      return None, {
        "code": "tool_not_available",
        "message": (
          "Not on demand in this run: " + ", ".join(unknown)
          + ". Load only a group the load menu names."
        ),
        "details": {"refused": unknown},
        "load_menu": self.load_menu(),
      }
    added: dict[str, list[str]] = {}
    already: list[str] = []
    for name in dict.fromkeys(names):
      new = tuple(
        tool_id for tool_id in self._groups[name]
        if tool_id not in self.loaded and (tools is None or tool_id in tools)
      )
      if not new:
        already.append(name)
        continue
      is_server = name in self._server_groups
      if is_server:
        self._fold.record(
          name, tools=new, source=source,
          definitions=(
            OriginatedToolDefinition(
              definition=self._definitions[tool_id], origin="mcp", server_id=name,
            )
            for tool_id in new
          ),
        )
      else:
        self._fold.load_local(
          name, tools=new, source=source,
          definitions=(self._definitions[tool_id] for tool_id in new),
        )
      added[name] = list(new)
    return {"loaded": added, "already_loaded": already, "tools": self.definitions_for(added)}, None

  def definitions_for(self, added: Mapping[str, Sequence[str]]) -> list[dict[str, Any]]:
    return [
      dict(self._definitions[tool_id])
      for tools in added.values()
      for tool_id in tools
    ]


def make_sealed_load_tools_handler(
  sealed: SealedToolSet,
  *,
  on_loaded: Callable[[Sequence[str]], None] | None = None,
) -> Callable[..., Awaitable[tuple[dict[str, Any] | None, dict[str, Any] | None]]]:
  """``load_tools`` for every sealed child: the sealed load, never its parent's session.

  The one handler an autonomous run and an in-process ``run_agent`` child both
  bind. It refuses an ``unload``, a ``servers`` that is not a list of non-empty
  strings and a ``pack`` that is not a string; a group the load menu does not
  name is refused by the set (``tool_not_available``), and a load whose record
  cannot be written is refused (``tool_load_not_recorded``). ``on_loaded``
  receives the tools a load added, so a caller that binds handlers per tool
  installs theirs; a tool has none until it is loaded.

  The result carries ``_load_servers`` and ``_load_local_tools``: the signals
  the runner pops to re-advertise its tools array, so a loaded tool joins it
  after the shown ones, in load order.
  """

  async def _load_tools(
    tool_input: Mapping[str, Any],
    **_: Any,
  ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if tool_input.get("unload"):
      return None, {
        "code": "invalid_input",
        "message": "unload is not supported in a sealed run; a loaded tool stays loaded.",
      }
    raw_servers = tool_input.get("servers", [])
    if not isinstance(raw_servers, list) or any(
      not isinstance(name, str) or not name.strip() for name in raw_servers
    ):
      return None, {
        "code": "invalid_input",
        "message": "servers must be a list of non-empty strings",
      }
    raw_pack = tool_input.get("pack")
    if raw_pack is not None and not isinstance(raw_pack, str):
      return None, {"code": "invalid_input", "message": "pack must be a string"}
    pack = raw_pack.strip() if isinstance(raw_pack, str) else ""
    try:
      result, error = sealed.load(
        servers=[name.strip() for name in raw_servers],
        pack=pack or None,
      )
    except ToolLoadNotRecorded as exc:
      return None, {"code": "tool_load_not_recorded", "message": str(exc)}
    if error is not None or result is None:
      return None, error
    loaded: dict[str, list[str]] = result["loaded"]
    if on_loaded is not None:
      on_loaded([tool_id for tools in loaded.values() for tool_id in tools])
    return {
      "loaded": loaded,
      "already_loaded": result["already_loaded"],
      "_load_servers": [group for group in loaded if group in sealed.server_groups],
      "_load_local_tools": [
        tool_id
        for group, tools in loaded.items()
        if group not in sealed.server_groups
        for tool_id in tools
      ],
    }, None

  return _load_tools


__all__ = [
  "LOAD_TOOLS_TOOL_NAME",
  "SealedToolSet",
  "SealedToolSetError",
  "TOOL_LOAD_EVENT_TYPE",
  "ToolLoadNotRecorded",
  "make_sealed_load_tools_handler",
  "sealed_load_groups",
]
