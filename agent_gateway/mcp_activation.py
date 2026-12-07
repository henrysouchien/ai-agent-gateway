"""Session-owned load records and their append-only activation fold.

The tool-availability answer or sealed grant owns availability. This module
records loads and unloads, including their frozen definitions, for replay.
DerivedToolNames exposes the session's loaded locals without a second writer.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Set as AbstractSet
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Literal, TypeVar, TypedDict, get_args

from .tool_definition import OriginatedToolDefinition

_SetElementT = TypeVar("_SetElementT")


#: What a load record did: a load grants its tools, an unload removes them.
LoadAction = Literal["load", "unload"]
#: What a load record's ``group`` names: an MCP server, or a named group of
#: local tools.
LoadGroupKind = Literal["mcp_server", "local_pack"]
#: The writer that appended a load record, recorded for provenance only. The
#: fold's arithmetic never branches on it: one load is one load.
LoadSource = Literal[
  "load_tools",
  "invoke_skill",
  "research_door_grant",
  "run_agent",
  "sdk_bridge",
]


def _parsed_literal(value: object, allowed: tuple[Any, ...], field_name: str) -> Any:
  for known in allowed:
    if type(value) is str and value == known:
      return known
  raise McpActivationError(f"load record {field_name} must be one of {sorted(allowed)}")


ACTIVATION_SOURCE_LOAD_TOOLS: LoadSource = "load_tools"
ACTIVATION_SOURCE_RUN_AGENT: LoadSource = "run_agent"

RunAgentMcpActivationErrorCode = Literal[
  "mcp_server_denied",
  "mcp_server_unavailable",
  "mcp_tool_unavailable",
]


class RunAgentMcpActivationError(TypedDict):
  """Visible refusal returned by a named-operation MCP activator."""

  code: RunAgentMcpActivationErrorCode
  message: str


class McpActivationError(ValueError):
  """A load record was not an exact group/tool fact."""


def _exact_server_id(server_id: Any) -> str:
  text = str(server_id or "").strip()
  if not text:
    raise McpActivationError("a load record requires a non-empty group")
  return text


def _exact_tool_names(tools: Any) -> frozenset[str]:
  if tools is None:
    return frozenset()
  if isinstance(tools, str):
    raise McpActivationError("load record tools must be a collection, not a string")
  names: set[str] = set()
  for tool in tools:
    text = str(tool or "").strip()
    if text:
      names.add(text)
  return frozenset(names)


def _definition_origin(group_kind: LoadGroupKind, group: str) -> tuple[Literal["local", "mcp"], str | None]:
  if group_kind == "mcp_server":
    return "mcp", group
  return "local", None


@dataclass(frozen=True)
class LoadRecord:
  """One load or unload of a session, in the order it took effect.

  ``group`` is what was loaded: an MCP server id (``group_kind="mcp_server"``)
  or, for local tools (``"local_pack"``), the name the writer loaded them
  under — a tool pack, the skill whose inline ``invoke_skill`` or stage join
  granted them, or the research-corpus server whose load granted its doors.
  ``tools`` are exactly the tool ids the load granted or the unload removed.
  ``whole_server`` is true only for an MCP load that granted the server's
  whole advertised surface. ``definitions`` maps a loaded tool id to the
  provider definition read at that load, and a replay serves it in place of
  whatever the server's catalog says later; an unload carries none.

  An unload is a later record, never an edit of an earlier one. Only local
  tools are unloaded: no writer unloads an MCP server.

  The record carries no id and no sequence: whoever stores it owns its order
  and identity. ``to_json``/``from_json`` are its one serialisation. Every
  definition is an ``OriginatedToolDefinition``, whose constructor admits
  only JSON values (string keys, finite floats, ``None``/bool/int/str, lists
  frozen to tuples), so nothing a definition holds fails to round-trip:
  ``LoadRecord.from_json(record.to_json()) == record`` for every record.
  """

  action: LoadAction
  group: str
  group_kind: LoadGroupKind
  tools: frozenset[str]
  whole_server: bool
  source: LoadSource
  definitions: Mapping[str, OriginatedToolDefinition] = field(hash=False)

  def __post_init__(self) -> None:
    if not self.group or self.group != self.group.strip():
      raise McpActivationError("a load record requires an exact non-empty group")
    if self.whole_server and (self.action != "load" or self.group_kind != "mcp_server"):
      raise McpActivationError("only an MCP server load grants a whole server")
    if self.action == "unload" and self.group_kind != "local_pack":
      raise McpActivationError("only local tools are unloaded")
    if self.action == "unload" and self.definitions:
      raise McpActivationError("an unload carries no definitions")
    origin, server_id = _definition_origin(self.group_kind, self.group)
    definitions: dict[str, OriginatedToolDefinition] = {}
    for name, definition in self.definitions.items():
      if type(definition) is not OriginatedToolDefinition or definition.name != name:
        raise McpActivationError(
          f"load record definition {name!r} must be that tool's OriginatedToolDefinition"
        )
      if not self.whole_server and name not in self.tools:
        raise McpActivationError(
          f"load record definition {name!r} is not a tool the record loads"
        )
      definitions[name] = (
        definition
        if (definition.origin, definition.server_id) == (origin, server_id)
        else OriginatedToolDefinition(
          definition=definition.definition,
          origin=origin,
          server_id=server_id,
        )
      )
    object.__setattr__(self, "definitions", MappingProxyType(definitions))

  def to_json(self) -> dict[str, Any]:
    return {
      "action": self.action,
      "group": self.group,
      "group_kind": self.group_kind,
      "tools": sorted(self.tools),
      "whole_server": self.whole_server,
      "source": self.source,
      "definitions": {
        name: self.definitions[name].materialize()
        for name in sorted(self.definitions)
      },
    }

  @classmethod
  def from_json(cls, raw: object) -> LoadRecord:
    """Parse one stored record: exactly its keys, exact JSON types."""

    keys = {record_field.name for record_field in fields(cls)}
    if type(raw) is not dict or set(raw) != keys:
      raise McpActivationError(f"a load record is a JSON object with exactly the keys {sorted(keys)}")
    group = raw["group"]
    tools = raw["tools"]
    whole_server = raw["whole_server"]
    definitions = raw["definitions"]
    if type(group) is not str:
      raise McpActivationError("load record group must be a string")
    if (
      type(tools) is not list
      or any(type(tool) is not str or not tool or tool != tool.strip() for tool in tools)
      or len(set(tools)) != len(tools)
    ):
      raise McpActivationError("load record tools must be a list of distinct exact tool ids")
    if type(whole_server) is not bool:
      raise McpActivationError("load record whole_server must be a boolean")
    if type(definitions) is not dict:
      raise McpActivationError("load record definitions must map tool ids to definitions")
    group_kind: LoadGroupKind = _parsed_literal(raw["group_kind"], get_args(LoadGroupKind), "group_kind")
    origin, server_id = _definition_origin(group_kind, group)
    try:
      parsed_definitions = {
        name: OriginatedToolDefinition(
          definition=definition,
          origin=origin,
          server_id=server_id,
        )
        for name, definition in definitions.items()
      }
    except (TypeError, ValueError) as exc:
      raise McpActivationError(f"load record definition is not a provider definition: {exc}") from exc
    return cls(
      action=_parsed_literal(raw["action"], get_args(LoadAction), "action"),
      group=group,
      group_kind=group_kind,
      tools=frozenset(tools),
      whole_server=whole_server,
      source=_parsed_literal(raw["source"], get_args(LoadSource), "source"),
      definitions=parsed_definitions,
    )


def grants_whole_server(tools: Iterable[Any] | None, whole_server: bool) -> bool:
  """Whether a server load grants the server's whole surface.

  The one predicate for it: a caller that says ``whole_server``, or one that
  names no tools. The record, the definitions read at the load and the
  fold's no-op check all ask this, so a whole-server load is never recorded
  with a filtered set of definitions.
  """
  return bool(whole_server) or tools is None



def mcp_load_definitions(
  mcp_client_manager: Any,
  server_id: Any,
  *,
  tools: Iterable[Any] | None,
  whole_server: bool,
) -> tuple[OriginatedToolDefinition, ...]:
  """The provider definitions an MCP server load records, read at the load.

  The server catalog lists tool names only; the definitions are the
  manager's. A load that grants no tool records none, so it reads none.
  """

  if not grants_whole_server(tools, whole_server) and not _exact_tool_names(tools):
    return ()
  return tuple(
    mcp_client_manager.get_server_tool_definition_records({_exact_server_id(server_id)})
  )


def require_load_party(party: object) -> str:
  """The one check of a load's party: a string of 1 to 256 characters with no NUL.

  The store's CHECK uses SQLite ``length()``, which stops at U+0000, so a party
  holding a NUL must be refused here; a NUL-bearing key would otherwise reach the
  CHECK and read as a key clash.
  """

  if type(party) is not str or not 1 <= len(party) <= 256 or "\x00" in party:
    raise McpActivationError("a load party must be a string of 1-256 characters without NUL")
  return party


def _validate_party_key(party_key: str) -> None:
  require_load_party(party_key)


@dataclass(frozen=True, slots=True)
class _PartyLoadSink:
  sink: Callable[[str, LoadRecord], None]
  party_key: str

  def __call__(self, record: LoadRecord) -> None:
    self.sink(self.party_key, record)


class McpActivationFold:
  """Append-only load state for one session: every load and unload, in order.

  There is no removal and no in-place edit: an unload is a later record, and
  every view folds the records in order. The MCP views (active servers,
  grants) read the MCP server loads, which are monotone within a session;
  ``loaded_local_tools`` folds the local loads and unloads. That is what
  makes "advertised" and "allowed" derivable from the same fact instead of
  maintained in parallel. The name dates from when it held MCP activations
  only (build plan 3a S1 keeps it).
  """

  __slots__ = ("_records", "_sink", "_stage_open")

  def __init__(self, records: Iterable[LoadRecord] = ()) -> None:
    """Replay ``records``: the fold's state, never reported to a sink."""

    self._records: list[LoadRecord] = []
    self._sink: _PartyLoadSink | None = None
    self._stage_open = False
    for record in records:
      if not isinstance(record, LoadRecord):
        raise McpActivationError("fold records must be LoadRecord")
      self._records.append(record)

  def bind_sink(
    self, sink: Callable[[str, LoadRecord], None], *, party_key: str = "root",
  ) -> None:
    """Bind the run's one sink through this party's adapter, once.

    The sink receives the party key beside each record before it is appended,
    outside a stage and at a stage's commit. If it raises, the record is not
    appended and the raise reaches the writer: the load is refused.
    """

    if self._sink is not None:
      raise McpActivationError("the fold's record sink is already bound")
    _validate_party_key(party_key)
    self._sink = _PartyLoadSink(sink, party_key)

  def for_party(
    self, party_key: str, *, records: Iterable[LoadRecord] = (),
  ) -> McpActivationFold:
    """A new party's own state, forwarding to the same run sink.

    Inheritance, when requested, is an explicit snapshot of records. Neither
    later writes nor an open stage in either party affect the other.
    """
    _validate_party_key(party_key)
    child = McpActivationFold(records)
    if self._sink is not None:
      child._sink = _PartyLoadSink(self._sink.sink, party_key)
    return child

  def _append(self, record: LoadRecord) -> None:
    if self._sink is not None and not self._stage_open:
      self._sink(record)
    self._records.append(record)

  def record(
    self,
    server_id: Any,
    *,
    tools: Iterable[Any] | None = None,
    whole_server: bool = False,
    source: LoadSource,
    definitions: Iterable[OriginatedToolDefinition],
  ) -> LoadRecord:
    """Append one MCP server load and return it.

    ``definitions`` are the server's provider definitions read at this load
    (``mcp_load_definitions``); the record keeps those of the tools it grants,
    or all of them for a whole-server load (``grants_whole_server``).
    """

    granted = _exact_tool_names(tools)
    whole = grants_whole_server(tools, whole_server)
    activation = LoadRecord(
      action="load",
      group=_exact_server_id(server_id),
      group_kind="mcp_server",
      tools=granted,
      whole_server=whole,
      source=source,
      definitions={
        definition.name: definition
        for definition in definitions
        if whole or definition.name in granted
      },
    )
    self._append(activation)
    return activation

  def load_local(
    self,
    group: str,
    *,
    tools: Iterable[str],
    source: LoadSource,
    definitions: Iterable[Mapping[str, Any]],
  ) -> LoadRecord | None:
    """Append the load of those local ``tools`` not already loaded.

    The record names exactly the tools it adds; when every tool is already
    loaded nothing is appended and the result is ``None``. ``definitions``
    are the local handlers' provider definitions at this load; the record
    keeps those of the tools it adds.
    """

    added = _exact_tool_names(tools) - self.loaded_local_tools
    if not added:
      return None
    load = LoadRecord(
      action="load",
      group=_exact_server_id(group),
      group_kind="local_pack",
      tools=added,
      whole_server=False,
      source=source,
      definitions={
        str(definition["name"]): OriginatedToolDefinition(
          definition=definition,
          origin="local",
          server_id=None,
        )
        for definition in definitions
        if definition.get("name") in added
      },
    )
    self._append(load)
    return load

  def unload_local(
    self,
    group: str,
    *,
    tools: Iterable[str],
    source: LoadSource,
  ) -> LoadRecord | None:
    """Append the unload of those local ``tools`` that are loaded.

    The record names exactly the tools it removes; when none is loaded
    nothing is appended and the result is ``None``.
    """

    removed = _exact_tool_names(tools) & self.loaded_local_tools
    if not removed:
      return None
    unload = LoadRecord(
      action="unload",
      group=_exact_server_id(group),
      group_kind="local_pack",
      tools=removed,
      whole_server=False,
      source=source,
      definitions={},
    )
    self._append(unload)
    return unload

  @property
  def records(self) -> tuple[LoadRecord, ...]:
    return tuple(self._records)

  def _server_loads(self) -> Iterator[LoadRecord]:
    return (record for record in self._records if record.group_kind == "mcp_server")

  @property
  def loaded_local_tools(self) -> frozenset[str]:
    """The local tools loaded now: the local loads and unloads, folded in order."""

    loaded: set[str] = set()
    for record in self._records:
      if record.group_kind != "local_pack":
        continue
      if record.action == "load":
        loaded |= record.tools
      else:
        loaded -= record.tools
    return frozenset(loaded)

  @property
  def activated_servers(self) -> frozenset[str]:
    return frozenset(record.group for record in self._server_loads())

  @property
  def whole_servers(self) -> frozenset[str]:
    return frozenset(
      record.group for record in self._server_loads() if record.whole_server
    )

  def granted_tools(self, server_id: str) -> frozenset[str]:
    """Return the tools explicitly granted for one server (empty if whole)."""

    wanted = str(server_id or "").strip()
    granted: set[str] = set()
    for record in self._server_loads():
      if record.group == wanted:
        granted.update(record.tools)
    return frozenset(granted)

  @property
  def granted_tool_names(self) -> frozenset[str]:
    """Every explicitly granted MCP tool name, across servers."""

    names: set[str] = set()
    for record in self._server_loads():
      names.update(record.tools)
    return frozenset(names)

  def covers(
    self,
    server_id: Any,
    *,
    tools: Iterable[Any] | None = None,
    whole_server: bool = False,
  ) -> bool:
    """Whether this MCP server load would change nothing.

    Server loads are monotone, so a repeat of a grant the fold already
    carries is a no-op. Callers use this to avoid redundant records.
    """

    wanted = str(server_id or "").strip()
    if wanted not in self.activated_servers:
      return False
    if grants_whole_server(tools, whole_server) and wanted not in self.whole_servers:
      return False
    return _exact_tool_names(tools) <= self.granted_tools(wanted) | (
      frozenset() if wanted not in self.whole_servers else _exact_tool_names(tools)
    )

  # --- staged writes ----------------------------------------------------
  # The SDK runner must not leave load state behind when the query rebuild
  # that would advertise the new tools fails.  It opens a stage, runs the
  # handler, takes the new records back (which closes the stage), and
  # re-appends them with ``commit`` only once the rebuild succeeded.  Inside
  # a stage the writers append without calling the sink; ``commit`` calls it
  # before each record.  So a sink sees exactly the fold's committed records,
  # in order.  This is the *only* sanctioned removal, it happens under the
  # manager's lock before any reader runs, and it keeps the fold the single
  # writer instead of snapshotting collections and restoring them by hand.

  def open_stage(self) -> int:
    """Open a stage and return the mark :meth:`take_since` closes it at."""

    if self._stage_open:
      raise McpActivationError("a fold stage is already open")
    self._stage_open = True
    return len(self._records)

  def take_since(self, mark: int) -> tuple[LoadRecord, ...]:
    """Remove and return every record appended after ``mark``; close any stage."""

    if mark < 0 or mark > len(self._records):
      raise McpActivationError("activation checkpoint is out of range")
    self._stage_open = False
    taken = tuple(self._records[mark:])
    del self._records[mark:]
    return taken

  def commit(self, records: Iterable[LoadRecord]) -> None:
    """Re-append records taken back, in order, calling the sink before each.

    A sink that raises stops the commit at that record: the records before it
    are committed, it and the rest are not appended.
    """

    if self._stage_open:
      raise McpActivationError("a fold stage is open; take its records back first")
    for record in records:
      if not isinstance(record, LoadRecord):
        raise McpActivationError("fold records must be LoadRecord")
      self._append(record)

  def __len__(self) -> int:
    return len(self._records)

  def __bool__(self) -> bool:
    return bool(self._records)

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, McpActivationFold):
      return NotImplemented
    return self._records == other._records

  def __repr__(self) -> str:  # pragma: no cover - diagnostics only
    return f"McpActivationFold({self._records!r})"


class DerivedToolNames(AbstractSet):
  """A read-only set recomputed from the fold on every read.

  It wears the ``Set`` interface every prompt and catalog reader already uses
  (``in``, ``|``, ``-``, ``set(...)``, iteration) and deliberately has no
  ``update``, ``difference_update`` or ``clear``: a second writer is a
  ``AttributeError``, not a silent desync.
  """

  __slots__ = ("_compute",)

  def __init__(self, compute: Callable[[], AbstractSet]) -> None:
    self._compute = compute

  @classmethod
  def _from_iterable(
    cls,
    iterable: Iterable[_SetElementT],
  ) -> set[_SetElementT]:
    # Set algebra over a derived view produces an ordinary set, not another
    # view: the result is a value, and values do not re-derive.
    return set(iterable)

  def _value(self) -> frozenset[str]:
    return frozenset(self._compute())

  def __contains__(self, item: object) -> bool:
    return item in self._value()

  def __iter__(self):
    return iter(sorted(self._value()))

  def __len__(self) -> int:
    return len(self._value())

  def __eq__(self, other: object) -> bool:
    if isinstance(other, (set, frozenset, DerivedToolNames, AbstractSet)):
      return set(self._value()) == set(other)
    return NotImplemented

  def __hash__(self) -> int:  # pragma: no cover - equality is by value
    return hash(self._value())

  def __repr__(self) -> str:  # pragma: no cover - diagnostics only
    return f"DerivedToolNames({sorted(self._value())!r})"




def record_shown_mcp_grants(
  fold: McpActivationFold,
  *,
  mcp_scope: Mapping[str, Iterable[str]],
  on_demand: Collection[str],
  definitions_by_name: Mapping[str, Mapping[str, Any]],
  source: LoadSource,
) -> None:
  """Record initially-shown declared MCP tool grants onto ``fold`` (idempotent on resume)."""

  pending = frozenset(on_demand)
  for server_id in sorted(mcp_scope):
    shown_names = sorted({
      str(name)
      for name in mcp_scope[server_id]
      if str(name) not in pending
    })
    if not shown_names:
      continue
    if fold.covers(server_id, tools=shown_names, whole_server=False):
      continue
    definitions: list[OriginatedToolDefinition] = []
    for name in shown_names:
      raw_def = definitions_by_name.get(name)
      if raw_def is None:
        raise McpActivationError(
          f"shown MCP tool {name!r} on server {server_id!r} has no provider definition"
        )
      definitions.append(
        OriginatedToolDefinition(
          definition=raw_def,
          origin="mcp",
          server_id=server_id,
        )
      )
    fold.record(
      server_id,
      tools=shown_names,
      whole_server=False,
      source=source,
      definitions=definitions,
    )


__all__ = [
  "require_load_party",
  "ACTIVATION_SOURCE_LOAD_TOOLS",
  "ACTIVATION_SOURCE_RUN_AGENT",
  "DerivedToolNames",
  "LoadAction",
  "LoadGroupKind",
  "LoadRecord",
  "LoadSource",
  "McpActivationError",
  "McpActivationFold",
  "RunAgentMcpActivationError",
  "RunAgentMcpActivationErrorCode",
  "grants_whole_server",
  "mcp_load_definitions",
  "record_shown_mcp_grants",
]
