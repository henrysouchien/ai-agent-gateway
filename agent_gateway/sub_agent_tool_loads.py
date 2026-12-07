"""Loading inside an in-process ``run_agent`` child.

A child admitted through the tool-availability owner holds an *available* set
(its sealed ``tool_grant``) and is first shown the part of it that is not in
its sealed ``on_demand_tool_ids``. :class:`SealedToolSet` decides what its
tools array holds; this module wires it to the child: the sealed ``load_tools``
handler, the chat child's durable record in the parent's session log (written
before the load takes effect), and the read of those records when the child
is continued. Registry children forward their own fold to the run's one sink.
Design: ``docs/design/tool-availability-settings-one-owner-2026-11-11.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .call_row_lane import CallRowReporter, PartyLoad
from .mcp_activation import LoadRecord, McpActivationError, McpActivationFold, require_load_party
from .sealed_tool_loads import (
  LOAD_TOOLS_TOOL_NAME,
  TOOL_LOAD_EVENT_TYPE,
  SealedToolSet,
  SealedToolSetError,
  ToolLoadNotRecorded,
)


def sealed_loads_apply(grant: Collection[str], on_demand: Collection[str]) -> bool:
  """Whether a child's tools array is a sealed set.

  A child with something on demand, or holding ``load_tools``, loads through
  its sealed set and never through its parent's session. A record sealed with
  neither resumes exactly as it was sealed.
  """

  return bool(on_demand) or LOAD_TOOLS_TOOL_NAME in grant


def sealed_tool_set_for_child(
  definitions: Iterable[Mapping[str, Any]],
  *,
  grant: Sequence[str],
  on_demand: Iterable[str],
  mcp_scope: Mapping[str, Collection[str]],
  activation_fold: McpActivationFold,
) -> SealedToolSet:
  """The child's tool set: an MCP tool loads with its server, a local tool by its own name."""

  servers: dict[str, str | None] = {tool_id: None for tool_id in grant}
  for server_id, tool_ids in mcp_scope.items():
    for tool_id in tool_ids:
      if tool_id in servers:
        servers[tool_id] = server_id
  return SealedToolSet.for_grant(
    definitions,
    grant=grant,
    on_demand=on_demand,
    servers=servers,
    activation_fold=activation_fold,
  )


def task_entry_sub_agent_id(entry: Any) -> str | None:
  """The sub-agent id a task registration carries, when its entry has one."""

  metadata = getattr(entry, "metadata", None)
  value = metadata.get("sub_agent_id") if isinstance(metadata, dict) else None
  return value if isinstance(value, str) and value else None


def registry_tool_load_recorder(
  reporter: CallRowReporter,
  load_rows: list[PartyLoad],
  control_run_id: str,
) -> Callable[[str, LoadRecord], None]:
  """The one run sink; per-party adapters keep identity beside the record.

  A load the reporter sent joins ``load_rows`` (the session's shared
  ``autonomous_load_rows``) as a ``PartyLoad`` of this run, numbered with the
  ``load_seq`` ``report_load`` returned, so an in-process resume replays this
  run's loads as well as the launch envelope's rows and a learning fork's cut
  can place them. A load whose send failed after its number was drawn returns
  ``None``: the owner holds no row for it, so none joins the list.
  """
  def record(party_key: str, load: LoadRecord) -> None:
    load_seq = reporter.report_load(load, party=party_key)
    if load_seq is not None:
      load_rows.append(PartyLoad(control_run_id, load_seq, party_key, load))
  return record


def tool_load_recorder(
  runner: Any,
  *,
  sub_agent_id: Callable[[], str | None],
) -> Callable[[str, LoadRecord], None]:
  """Record each load in the parent's session log, durably, before it takes effect.

  The event goes through the same runner and log as the child's
  ``task_registered`` event, keyed by the attempt's physical ``task_id`` so a
  continuation reads the loads of its whole lineage. ``append_sync`` returns
  only once the entry is fsynced; any failure raises and the load is refused.
  """

  def record(party_key: str, load: LoadRecord) -> None:
    append = getattr(runner, "_append_durable_event_sync", None)
    if getattr(runner, "_agent_session_log", None) is None or not callable(append):
      raise ToolLoadNotRecorded("this run has no durable session log to record a load in")
    event: dict[str, Any] = {"type": TOOL_LOAD_EVENT_TYPE, "task_id": party_key}
    child = sub_agent_id()
    if isinstance(child, str) and child:
      event["sub_agent_id"] = child
    event["load"] = load.to_json()
    try:
      entry = append(event)
    except Exception as exc:
      raise ToolLoadNotRecorded(f"the load could not be recorded: {exc}") from exc
    if entry is None:
      raise ToolLoadNotRecorded("the load could not be recorded: no durable entry")

  return record


def _load_record_of(event: Mapping[str, Any]) -> LoadRecord:
  """The ``LoadRecord`` a ``tool_load`` event carries under ``load``, beside its attempt keys."""

  try:
    return LoadRecord.from_json(event.get("load"))
  except McpActivationError as exc:
    raise SealedToolSetError(f"a tool_load record cannot be read: {exc}") from exc


def _load_party(event: Mapping[str, Any]) -> tuple[Any, Any]:
  sub_agent_id = event.get("sub_agent_id")
  if not sub_agent_id:
    metadata = event.get("metadata")
    if isinstance(metadata, Mapping):
      sub_agent_id = metadata.get("sub_agent_id")
  return event.get("task_id"), sub_agent_id


async def restored_tool_loads(
  durable_log: Any,
  registrations: Iterable[Mapping[str, Any]],
) -> list[LoadRecord]:
  """Only this lineage's task/sub-agent parties, in durable log order."""

  wanted = frozenset(_load_party(event) for event in registrations)
  entries, _ = await durable_log.query(event_types={TOOL_LOAD_EVENT_TYPE}, order="asc")
  return [
    _load_record_of(entry.event)
    for entry in entries
    if _load_party(entry.event) in wanted
  ]


class RegistryPartyLoadReplayRefused(SealedToolSetError):
  """A registry fork's cold replay has no usable durable launch cut point (A38 D7)."""

  code = "fork_load_cut_unavailable"


# The key a learning fork's registration carries its cut under.
FORK_LOAD_CUT_METADATA_KEY = "fork_load_cut"
_FORK_LOAD_CUT_KEYS = frozenset({"control_run_id", "load_seq", "parent_party_keys"})


@dataclass(frozen=True, slots=True)
class ForkLoadCut:
  """Where a learning fork's inherited loads end: its launch fact, durable with its registration.

  ``control_run_id`` and ``load_seq`` are the run's id and the reporter's
  ``last_load_seq()`` when the fork was launched. ``parent_party_keys`` are the
  party keys the parent's fold held then: the fork inherited those parties' rows
  up to and including that point, and nothing after it.
  """

  control_run_id: str
  load_seq: int
  parent_party_keys: tuple[str, ...]

  def __post_init__(self) -> None:
    if type(self.control_run_id) is not str or not self.control_run_id:
      raise ValueError("a fork load cut names its run")
    if type(self.load_seq) is not int or self.load_seq < 0:
      raise ValueError("a fork load cut's load_seq is a non-negative integer")
    if type(self.parent_party_keys) is not tuple or not self.parent_party_keys:
      raise ValueError("a fork load cut names its parent's party keys")
    for key in self.parent_party_keys:
      require_load_party(key)

  def to_json(self) -> dict[str, Any]:
    return {
      "control_run_id": self.control_run_id,
      "load_seq": self.load_seq,
      "parent_party_keys": list(self.parent_party_keys),
    }

  @classmethod
  def from_json(cls, raw: object) -> ForkLoadCut:
    """Parse a stored cut: exactly its keys, exact JSON types."""

    if type(raw) is not dict or set(raw) != _FORK_LOAD_CUT_KEYS:
      raise ValueError("a fork load cut is exactly {control_run_id, load_seq, parent_party_keys}")
    keys = raw["parent_party_keys"]
    if type(keys) is not list:
      raise ValueError("a fork load cut's parent_party_keys is a JSON array")
    return cls(raw["control_run_id"], raw["load_seq"], tuple(keys))


def registry_party_loads_for_replay(
  records: Iterable[PartyLoad],
  party_keys: Iterable[str],
) -> list[LoadRecord]:
  """The envelope's rows whose party is in this lineage's task ids, in envelope order.

  A sibling's and the root's rows are never this party's: selection is by the
  party each row was written with (A38 D7), never inferred from grants.
  """

  wanted = frozenset(party_keys)
  return [row.record for row in records if row.party in wanted]


def registry_fork_loads_for_replay(
  rows: Sequence[PartyLoad],
  party_key: str,
  stored_cut: object,
  run_chain: Sequence[str],
) -> list[LoadRecord]:
  """A cold-rebuilt registry fork's records: its parent's up to the cut, then its own.

  A live fork inherits its parent's in-memory records at launch
  (``_construct_fork_runner``). A rebuilt fork reads the cut it recorded at
  launch (``ForkLoadCut``, in its registration) and applies it to the run's
  rows (``autonomous_load_rows``: the envelope's, then those this run reported)
  by the run's own chain, ``run_chain`` (``autonomous_run_chain``: the runs it
  resumed from, oldest first, then itself; every run, whether it loaded or not).
  A row of the parent's lineage is inherited when its run precedes the cut's run
  in that chain, or is the cut's run and its ``load_seq`` is at most the cut's.
  A row the fork itself wrote is its own. Every other row is a sibling's, the
  root's, or the parent's after the fork left it, and is never the fork's. The
  chain is never derived from the rows.

  Refuses (``RegistryPartyLoadReplayRefused``, ``fork_load_cut_unavailable``)
  when no cut was recorded (a fork launched before it was), when the stored cut
  does not parse, when the cut's run is not in ``run_chain``, and when a
  parent-lineage row's run is not in it.
  """

  if stored_cut is None:
    raise RegistryPartyLoadReplayRefused(
      f"Cannot replay registry fork {party_key!r}: its launch load cut point is "
      "not recorded."
    )
  try:
    cut = ForkLoadCut.from_json(stored_cut)
  except ValueError as exc:
    raise RegistryPartyLoadReplayRefused(
      f"Cannot replay registry fork {party_key!r}: its recorded launch load cut "
      f"point is unreadable ({exc})."
    ) from exc
  position = {run_id: index for index, run_id in enumerate(run_chain)}
  if cut.control_run_id not in position:
    raise RegistryPartyLoadReplayRefused(
      f"Cannot replay registry fork {party_key!r}: it was launched in run "
      f"{cut.control_run_id!r}, which is not in this run's chain."
    )
  cut_run = position[cut.control_run_id]
  inherited = frozenset(cut.parent_party_keys)

  def in_fold(row: PartyLoad) -> bool:
    if row.party == party_key:
      return True
    if row.party not in inherited:
      return False
    run = position.get(row.control_run_id)
    if run is None:
      raise RegistryPartyLoadReplayRefused(
        f"Cannot replay registry fork {party_key!r}: a load row of run "
        f"{row.control_run_id!r} is outside this run's chain."
      )
    return run < cut_run or (run == cut_run and row.load_seq <= cut.load_seq)

  return [row.record for row in rows if in_fold(row)]


__all__ = [
  "FORK_LOAD_CUT_METADATA_KEY",
  "ForkLoadCut",
  "RegistryPartyLoadReplayRefused",
  "registry_fork_loads_for_replay",
  "registry_tool_load_recorder",
  "registry_party_loads_for_replay",
  "restored_tool_loads",
  "sealed_loads_apply",
  "sealed_tool_set_for_child",
  "task_entry_sub_agent_id",
  "tool_load_recorder",
]
