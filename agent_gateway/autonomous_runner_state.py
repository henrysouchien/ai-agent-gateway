from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import logging
import os
import re
import secrets
import shutil
import stat
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, SupportsIndex, TYPE_CHECKING, TypedDict, cast

from pydantic import ValidationError

from agent_workflow_contracts import ResolvedAuthority
from agent_workflow_contracts.ids import JobId, parse_job_id, parse_decision_id
from agent_workflow_contracts.models import AdmittedContextWire, SelectionProvenance
from .autonomous_event_channel import (
  AutonomousEventAcknowledgement,
  AutonomousEventChannelParent,
  AutonomousEventRecord,
  ReceivedAutonomousEventStream,
)
from .autonomous_approval_channel import (
  AutonomousApprovalChannelParent,
)
from .autonomous_launch_envelope import AutonomousControlAuthority
from .agent_session_log_layout import AutonomousSessionLogAuthority
from .launch_facts import LaunchFacts
from .autonomous_run_store import (
  AutonomousRunStore,
  AutonomousRunStoreSchemaError,
  StoredRun,
  StoredRunOwnerError,
  parse_run_identity,
  stored_run_owner,
)
from .autonomous_claim_broker import AutonomousClaimBroker
from hank_model_transport.user_runtime_credentials import TookOver
from model_authority.bind import CapabilityBind
from model_authority.capabilities import SESSION_DRIVER_CAPABILITY
from .control_run_lifecycle import read_persisted_autonomous_state
from .event_log import TERMINAL_EVENT_TYPES
from .completion_reads import (
  ChildCompletion,
  GroupObservation,
  EdgeClock,
  HandedEpochFacts,
  LifetimeBound,
  ProcessReap,
  ShutdownWindowExpiry,
  TerminalBasis,
  TerminalWriter,
  parse_child_completion,
  parse_stored_group_observation,
  parse_stored_process_reap,
  parse_stored_shutdown_window_expiry,
  parse_stored_terminal_basis,
  parse_stored_terminal_writer,
)
from .role_validation import require_exact_role
from .tool_availability import (
  ToolAnswer,
  ToolAnswerRecordError,
  ToolRulesDocument,
  ToolRulesError,
  parse_tool_answer_record,
  parse_tool_rules_document,
  tool_answer_record,
)
from .skill_limits import (
  AutonomousSkillAdmissionPolicy,
  SkillExecutionLimits,
  skill_execution_limits_from_mapping,
  skill_execution_limits_to_mapping,
)

_AUTONOMOUS_TASK_ID_RE = re.compile(r"^bg_\d+$")
_AUTONOMOUS_RUN_FILE_RE = re.compile(r"^bg_(\d+)\..+")


class AutonomousRunStateClassification(TypedDict):
  active_process: bool
  rehydrated_active: bool
  terminal: bool


AUTONOMOUS_RUN_STATE_CLASSIFICATION: MappingProxyType[
  str, AutonomousRunStateClassification
] = MappingProxyType({
  "starting": {
    "active_process": True,
    "rehydrated_active": False,
    "terminal": False,
  },
  "queued": {
    "active_process": True,
    "rehydrated_active": True,
    "terminal": False,
  },
  "waiting": {
    "active_process": True,
    "rehydrated_active": True,
    "terminal": False,
  },
  "running": {
    "active_process": True,
    "rehydrated_active": True,
    "terminal": False,
  },
  "approval_pending": {
    "active_process": True,
    "rehydrated_active": True,
    "terminal": False,
  },
  "remediating": {
    "active_process": True,
    "rehydrated_active": True,
    "terminal": False,
  },
  "awaiting_approval": {
    "active_process": False,
    "rehydrated_active": False,
    "terminal": False,
  },
  "continued": {
    "active_process": False,
    "rehydrated_active": False,
    "terminal": True,
  },
  "completed": {
    "active_process": False,
    "rehydrated_active": False,
    "terminal": True,
  },
  "failed": {
    "active_process": False,
    "rehydrated_active": False,
    "terminal": True,
  },
  "killed": {
    "active_process": False,
    "rehydrated_active": False,
    "terminal": True,
  },
  "interrupted": {
    "active_process": False,
    "rehydrated_active": False,
    "terminal": True,
  },
  "blocked": {
    "active_process": False,
    "rehydrated_active": False,
    "terminal": True,
  },
  # The child stopped on the operator's pause and acknowledged its paused
  # terminal; the owner's resume continues it in a successor.
  "paused": {
    "active_process": False,
    "rehydrated_active": False,
    "terminal": True,
  },
})


def _autonomous_states_where(
  classifier: str,
) -> frozenset[str]:
  return frozenset(
    state
    for state, classification in AUTONOMOUS_RUN_STATE_CLASSIFICATION.items()
    if classification[classifier]
  )


_ACTIVE_AUTONOMOUS_PROCESS_STATES = _autonomous_states_where("active_process")
_REHYDRATED_ACTIVE_STATES = _autonomous_states_where("rehydrated_active")
AUTONOMOUS_TERMINAL_STATES = _autonomous_states_where("terminal")
_REHYDRATION_INTERRUPTED_ERROR = "gateway restarted while run was active"
_REHYDRATION_OWNER_LEASE_ABSENT_ERROR = (
  "gateway restarted while run was active; its owner lease is not on this host, "
  "so whether its process ended is not known"
)
_REHYDRATION_OWNER_LEASE_UNREADABLE_ERROR = (
  "gateway restarted while run was active; its owner lease could not be read on this host, "
  "so whether its process ended is not known"
)
_REHYDRATE_EVENTS_SIZE_CAP_BYTES = 32 * 1024 * 1024
_REHYDRATE_EVENTS_TAIL_LINES = 10_000
_TASK_MANIFEST_VERSION = 8
_TOOL_SURFACE_FIELDS = (
  "active_servers",
  "allowed_mcp_tools_by_server",
  "allowed_tools",
  # What the run holds but is not first shown (the sealed on-demand part of
  # `allowed_tools`); absent when nothing is on demand.
  "on_demand_tools",
  "visible_tool_names",
  "visible_tool_count",
)
_RUN_SEQUENCE_CURSOR_FILE = ".autonomous-sequence.json"
_SKIP_WARNED_FILE = ".manifest-skip-warned.json"
_SKIP_WARNED: set[str] = set()
_SKIP_WARNED_LOADED_DIRS: set[str] = set()
_LOGGER = logging.getLogger("agent_gateway.autonomous_runner")


def _tool_surface_from_mapping(source: dict[str, Any]) -> dict[str, Any] | None:
  """The tool-surface fields `source` (a manifest or the child's event) carries.

  None when it carries none: records written before the fields existed, and
  runs whose child has not reported yet.
  """

  surface = {
    field_name: source[field_name]
    for field_name in _TOOL_SURFACE_FIELDS
    if source.get(field_name) is not None
  }
  return surface or None


def _tool_surface_names(value: Any) -> set[str]:
  if not isinstance(value, list):
    return set()
  return {item for item in value if isinstance(item, str)}


def _tool_surface_by_server(value: Any) -> dict[str, set[str]]:
  if not isinstance(value, dict):
    return {}
  return {
    server: _tool_surface_names(tools)
    for server, tools in value.items()
    if isinstance(server, str)
  }


def _declared_visible_tool_count(surface: dict[str, Any]) -> int | None:
  value = surface.get("visible_tool_count")
  if isinstance(value, bool) or not isinstance(value, int):
    return None
  return value


def _fold_tool_surface(
  prior: dict[str, Any],
  incoming: dict[str, Any],
) -> dict[str, Any]:
  """Union a later declaration into the run's reach.

  Servers and per-server tools are the sorted union. `allowed_tools` is a
  ceiling: it is unioned only when every declaration carries the field. If any
  declaration lacks it, the merged surface lacks it too (no ceiling) — never
  an empty list, which would mean nothing is allowed. When both declarations
  carry `visible_tool_names`, those names are the sorted union and
  `visible_tool_count` is the size of that union. When either lacks names (an
  older child or manifest), the count stays the max of the declared counts and
  no names are invented or half-adopted. A later declaration that adds a
  server, a tool, a name, a dropped ceiling, or a higher count, or drops names,
  is written. One that changes nothing leaves `prior` unchanged, including
  list order and a single declaration's verbatim count. `on_demand_tools` (what
  the run holds but is not first shown) is the sorted union of the declarations
  that carry it; a declaration without it has nothing on demand.
  """

  prior_servers = _tool_surface_names(prior.get("active_servers"))
  prior_by_server = _tool_surface_by_server(prior.get("allowed_mcp_tools_by_server"))
  servers = prior_servers | _tool_surface_names(incoming.get("active_servers"))
  by_server = {
    server: set(names)
    for server, names in prior_by_server.items()
  }
  for server, names in _tool_surface_by_server(
    incoming.get("allowed_mcp_tools_by_server")
  ).items():
    by_server.setdefault(server, set()).update(names)
  prior_has_ceiling = "allowed_tools" in prior
  incoming_has_ceiling = "allowed_tools" in incoming
  both_have_ceiling = prior_has_ceiling and incoming_has_ceiling
  prior_tools = _tool_surface_names(prior.get("allowed_tools"))
  tools = prior_tools | _tool_surface_names(incoming.get("allowed_tools"))
  prior_has_names = isinstance(prior.get("visible_tool_names"), list)
  incoming_has_names = isinstance(incoming.get("visible_tool_names"), list)
  both_have_names = prior_has_names and incoming_has_names
  prior_names = _tool_surface_names(prior.get("visible_tool_names"))
  names = prior_names | _tool_surface_names(incoming.get("visible_tool_names"))
  prior_count = _declared_visible_tool_count(prior)
  incoming_count = _declared_visible_tool_count(incoming)
  if both_have_names:
    merged_count: int | None = len(names)
  else:
    counts = [count for count in (prior_count, incoming_count) if count is not None]
    merged_count = max(counts) if counts else None
  servers_grew = servers != prior_servers
  by_server_grew = by_server != prior_by_server
  tools_grew = both_have_ceiling and tools != prior_tools
  names_grew = both_have_names and names != prior_names
  ceiling_dropped = prior_has_ceiling and not incoming_has_ceiling
  names_dropped = prior_has_names and not incoming_has_names
  count_grew = merged_count is not None and merged_count != prior_count
  prior_on_demand = _tool_surface_names(prior.get("on_demand_tools"))
  on_demand = prior_on_demand | _tool_surface_names(incoming.get("on_demand_tools"))
  on_demand_grew = on_demand != prior_on_demand
  if not (
    servers_grew
    or by_server_grew
    or tools_grew
    or names_grew
    or ceiling_dropped
    or names_dropped
    or count_grew
    or on_demand_grew
  ):
    return prior
  folded: dict[str, Any] = {}
  if servers or "active_servers" in prior or "active_servers" in incoming:
    folded["active_servers"] = (
      sorted(servers) if servers_grew else prior.get("active_servers", sorted(servers))
    )
  if by_server or "allowed_mcp_tools_by_server" in prior or "allowed_mcp_tools_by_server" in incoming:
    folded["allowed_mcp_tools_by_server"] = (
      {
        server: sorted(tool_names)
        for server, tool_names in sorted(by_server.items())
      }
      if by_server_grew
      else prior.get("allowed_mcp_tools_by_server", {})
    )
  if both_have_ceiling:
    folded["allowed_tools"] = (
      sorted(tools) if tools_grew else prior.get("allowed_tools", sorted(tools))
    )
  if on_demand or "on_demand_tools" in prior:
    folded["on_demand_tools"] = (
      sorted(on_demand) if on_demand_grew else prior.get("on_demand_tools", sorted(on_demand))
    )
  if both_have_names:
    folded["visible_tool_names"] = (
      sorted(names) if names_grew else prior.get("visible_tool_names", sorted(names))
    )
    folded["visible_tool_count"] = len(names)
  elif merged_count is not None:
    folded["visible_tool_count"] = merged_count
  return folded



@dataclass(frozen=True)
class _RunRowSource:
  """Where a stored run came from, for its skip warnings.

  ``label`` starts with the registry's log dir so the per-dir skip sidecar keeps
  it; ``stamp`` is the row's last write, so a rewritten row can warn again.
  ``task_id`` and ``control_run_id`` are the row's own key columns.
  """

  label: str
  stamp: int
  task_id: str
  control_run_id: str
  writer_epoch: int | None = None
  took_over: TookOver | None = None


def _is_recorded_owner(recorded_owner_user_id: str | None, owner_user_id: str) -> bool:
  """The one ownership rule of a run record: only its recorded owner holds it."""
  owner = (recorded_owner_user_id or "").strip()
  return owner != "" and owner == owner_user_id


@dataclass(frozen=True)
class DeclinedRun:
  """A stored run row that rehydrate declined to register, and why.

  The row stays in the store as written; the registry holds no run for it. It
  names the row's task id and control run id, the recorded owner (empty when the
  row names none, which owns it by nobody) and ``reason``, the text the skip
  warning logs: a defect of the row's own manifest, never a condition of the
  moment.
  """

  task_id: str
  control_run_id: str
  owner_user_id: str
  reason: str

  def is_owned_by(self, owner_user_id: str) -> bool:
    return _is_recorded_owner(self.owner_user_id, owner_user_id)


def _skip_warned_key(source: _RunRowSource, message: str) -> str:
  return f"{message}\0{source.label}\0{source.stamp}"


def _skip_warned_key_belongs_to_dir(key: str, dir_key: str) -> bool:
  parts = key.split("\0")
  if len(parts) < 2:
    return False
  path_text = parts[1]
  if path_text == dir_key:
    return True
  return path_text.startswith(dir_key + "/") or path_text.startswith(dir_key + "\\")


_DISPATCH_SCOPE_KEYS = frozenset({"kind", "source", "portfolio_name", "portfolio_id", "display_name"})
_ROOT_TERMINAL_EVENT_TYPES = TERMINAL_EVENT_TYPES
_AUTONOMOUS_TERMINAL_REASONS = frozenset({"writer_lease_already_held"})


def is_root_run_event(event: Any) -> bool:
  """Return whether an event belongs to the parent run rather than a child."""
  return isinstance(event, dict) and event.get("sub_agent_id") is None


def is_root_terminal_event(event: Any) -> bool:
  """Return whether an event may settle the parent autonomous run."""
  return (
    is_root_run_event(event)
    and event.get("type") in _ROOT_TERMINAL_EVENT_TYPES
  )


MAX_DIAGNOSTIC_REASON_LEN = 20_000


def bound_diagnostic_reason_text(text: str) -> str:
  cleaned = text.replace("\x00", "\\x00").strip()
  if len(cleaned) <= MAX_DIAGNOSTIC_REASON_LEN:
    return cleaned
  return f"{cleaned[:MAX_DIAGNOSTIC_REASON_LEN - 3].rstrip()}..."


def _terminal_cause_text(
  event: dict[str, Any],
  fields: tuple[str, str],
) -> str | None:
  """``code: message`` from a terminal, each part once, or None if neither."""
  parts: list[str] = []
  for field in fields:
    value = event.get(field)
    if not value:
      continue
    text = str(value).replace("\x00", "\\x00").strip()
    if not text or any(text in part for part in parts):
      continue
    parts.append(text)
  return bound_diagnostic_reason_text(": ".join(parts)) or None


def _runtime_module() -> Any:
  for module_name in ("agent_gateway.autonomous_runner", "autonomous_runner"):
    module = sys.modules.get(module_name)
    if module is not None:
      return module
  return sys.modules[__name__]


@dataclass
class _SpillCleanupLease:
  directory: Path
  fd: int
  directory_fd: int

  def is_current(self) -> bool:
    try:
      held_directory = os.fstat(self.directory_fd)
      visible_directory = os.lstat(self.directory)
      held_lease = os.fstat(self.fd)
      visible_lease = os.stat(".lease", dir_fd=self.directory_fd, follow_symlinks=False)
    except OSError:
      return False
    return (
      stat.S_ISDIR(held_directory.st_mode)
      and stat.S_ISDIR(visible_directory.st_mode)
      and (held_directory.st_dev, held_directory.st_ino)
      == (visible_directory.st_dev, visible_directory.st_ino)
      and stat.S_ISREG(held_lease.st_mode)
      and stat.S_ISREG(visible_lease.st_mode)
      and (held_lease.st_dev, held_lease.st_ino) == (visible_lease.st_dev, visible_lease.st_ino)
    )

  def close(self) -> None:
    try:
      fcntl.flock(self.fd, fcntl.LOCK_UN)
    except OSError:
      pass
    try:
      os.close(self.fd)
    finally:
      os.close(self.directory_fd)


class AutonomousOwnerLeaseError(RuntimeError):
  """The owner lease check could not answer whether the lease is held."""


class AutonomousOwnerLeaseAbsent(AutonomousOwnerLeaseError):
  """No file is at the lease path, or a parent of the path is not a directory."""


class AutonomousOwnerLeaseReplaced(AutonomousOwnerLeaseError):
  """Another file is at the lease path: a symlink or a directory, or a file whose identity, mode, owner or link count is not the recorded lease's."""


class AutonomousOwnerLeaseUnreadable(AutonomousOwnerLeaseError):
  """The lease file could not be opened, or its lock could not be inspected."""


def autonomous_owner_lease_is_released(
  path: Path,
  *,
  expected_device: int,
  expected_inode: int,
) -> bool:
  """Return whether the exact sentinel-held run ownership lease is free.

  Raises ``AutonomousOwnerLeaseAbsent``, ``AutonomousOwnerLeaseReplaced`` or
  ``AutonomousOwnerLeaseUnreadable`` when it cannot answer.
  """
  flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
  if hasattr(os, "O_NOFOLLOW"):
    flags |= os.O_NOFOLLOW
  try:
    fd = os.open(path, flags)
  except OSError as exc:
    # A parent that is not a directory means no file is at the path; a symlink (refused by
    # O_NOFOLLOW) or a directory at the path is another file there.
    if exc.errno in (errno.ENOENT, errno.ENOTDIR):
      raise AutonomousOwnerLeaseAbsent(
        "autonomous owner lease is absent"
      ) from exc
    if exc.errno in (errno.ELOOP, errno.EISDIR):
      raise AutonomousOwnerLeaseReplaced(
        "autonomous owner lease identity changed"
      ) from exc
    raise AutonomousOwnerLeaseUnreadable(
      "autonomous owner lease could not be opened"
    ) from exc
  try:
    held = os.fstat(fd)
    visible = os.lstat(path)
    if (
      not stat.S_ISREG(held.st_mode)
      or not stat.S_ISREG(visible.st_mode)
      or stat.S_IMODE(held.st_mode) != 0o600
      or stat.S_IMODE(visible.st_mode) != 0o600
      or held.st_nlink != 1
      or visible.st_nlink != 1
      or held.st_uid != os.geteuid()
      or visible.st_uid != os.geteuid()
      or (held.st_dev, held.st_ino)
      != (expected_device, expected_inode)
      or (visible.st_dev, visible.st_ino)
      != (expected_device, expected_inode)
    ):
      raise AutonomousOwnerLeaseReplaced(
        "autonomous owner lease identity changed"
      )
    try:
      fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
      if exc.errno in {errno.EACCES, errno.EAGAIN}:
        return False
      raise AutonomousOwnerLeaseUnreadable(
        "autonomous owner lease could not be inspected"
      ) from exc
    return True
  finally:
    os.close(fd)


def _runtime_attr(name: str, default: Any) -> Any:
  return getattr(_runtime_module(), name, default)


def _time_time() -> float:
  return _runtime_attr("time", time).time()


def _os_replace(src: Path, dst: Path) -> None:
  _runtime_attr("os", os).replace(src, dst)


class _ManifestTrackedList(list[str]):
  def __init__(self, values: list[str], on_change) -> None:
    super().__init__(values)
    self._on_change = on_change

  def _changed(self) -> None:
    self._on_change()

  def append(self, item: str) -> None:
    super().append(item)
    self._changed()

  def extend(self, values) -> None:
    super().extend(values)
    self._changed()

  def insert(self, index: SupportsIndex, item: str) -> None:
    super().insert(index, item)
    self._changed()

  def remove(self, item: str) -> None:
    super().remove(item)
    self._changed()

  def pop(self, index: SupportsIndex = -1) -> str:
    item = super().pop(index)
    self._changed()
    return item

  def clear(self) -> None:
    super().clear()
    self._changed()

  def sort(self, *args, **kwargs) -> None:
    super().sort(*args, **kwargs)
    self._changed()

  def reverse(self) -> None:
    super().reverse()
    self._changed()

  def __setitem__(self, index, value) -> None:
    super().__setitem__(index, value)
    self._changed()

  def __delitem__(self, index) -> None:
    super().__delitem__(index)
    self._changed()

  def __iadd__(self, values):
    result = super().__iadd__(values)
    self._changed()
    return result


@dataclass
class AutonomousTask:
  task_id: str
  control_run_id: str
  session_id: str
  channel_id: str
  user_id: str
  user_email: str | None
  profile: str
  mode: Literal["once", "task", "skill", "pack"]
  task: str | None
  skill: str | None
  pack: str | None
  deliver: bool
  context: str | None
  ticker: str | None
  channel: str | None
  dev_mode: bool
  dispatch_scope: dict[str, Any] | None
  cmd: list[str]
  log_path: Path
  operator_inbox_path: Path | None
  approval_decisions_path: Path | None
  control_authority: AutonomousControlAuthority
  owner_lease_path: Path
  owner_lease_device: int
  owner_lease_inode: int
  started_at: float
  skill_resume_allowed: bool = field(kw_only=True)
  admitted_skill_execution_limits: SkillExecutionLimits | None = field(
    kw_only=True
  )
  events_path: Path | None = None
  events_device: int | None = None
  events_inode: int | None = None
  events_evidence_status: str = "missing"
  events_truncation_metadata: dict[str, Any] | None = None
  manifest_version: int = _TASK_MANIFEST_VERSION
  research_file_id: int | None = None
  dispatch_start_decision_id: int | None = None
  autonomous_in_flight_at_start: int | None = None
  owner_run_limit: int | None = None
  credential_handoff_bytes: int | None = None
  state: str = "running"
  # True once the run has committed its transition out of `starting` (or was
  # rehydrated from a post-`starting` manifest). A merely reserved `starting`
  # successor row is not a launched successor.
  launch_committed: bool = True
  # The last child process's exit status. `state` (and `terminal_reason`) carry the run's
  # outcome: a run cancelled while parked on approval is `killed` with the parked process's
  # clean `0` here, so a consumer that reads `exit_code` alone misreads it as success.
  exit_code: int | None = None
  error: str | None = None
  terminal_reason: str | None = None
  proc: Any | None = None
  reaper_task: Any | None = None
  sentinel_status_task: Any | None = None
  event_channel: AutonomousEventChannelParent | None = None
  event_channel_task: Any | None = None
  event_channel_records: list[AutonomousEventRecord] = field(default_factory=list)
  event_channel_projected_events: list[dict[str, Any]] = field(default_factory=list)
  event_channel_stream: ReceivedAutonomousEventStream | None = None
  event_channel_acknowledgement: AutonomousEventAcknowledgement | None = None
  event_channel_ack_started: bool = False
  cancellation_requested: bool = False
  shutdown_requested: bool = False
  # A cancel's shutdown window is open: the owner has requested shutdown and
  # still receives and acknowledges the child's root terminal. Cleared only
  # when the window closes unanswered, before the channel is interrupted.
  cancel_window_open: bool = False
  process_group_pid: int | None = None
  process_group_id: int | None = None
  # This host's boot identity when the group was claimed (`host_boot_id`); a
  # group id names a group only within the boot that made it.
  host_boot_id: str | None = None
  # SIGKILL was delivered to the owned process group while it was verified live,
  # by whichever owner path sent it. Set only by `_signal_owned_process_group`.
  process_group_kill_delivered: bool = False
  owner_lifeline_fd: int | None = None
  completed_at: float | None = None
  terminal_manifest_committed: bool = False
  # Who wrote the terminal record, stored with it. None until a terminal
  # record is written, and on every record written before commits named their
  # writer (the receipt then names the reaper only where the record holds its
  # reap).
  terminal_writer: TerminalWriter | None = None
  # A successor stores the handed epoch separately from the run's original
  # writer epoch, and its fence separately from a group observation.
  terminal_writer_epoch: int | None = None
  terminal_basis: TerminalBasis | None = None
  predecessor_bound: LifetimeBound | None = None
  # The edge clock the successor held when it wrote the record, stored beside
  # the bound; None when none was handed and on older records.
  edge_clock: EdgeClock | None = None
  # The rehydrating owner's observation that the recorded process group is
  # gone (a probe answered "no such process", or the host's boot differs from
  # the one the group was claimed in); None when it made none. The run's facts
  # rest on it with the terminal record committed.
  group_observation: GroupObservation | None = None
  successor_placement: Literal["local", "agentcore"] | None = None
  successor_took_over: Literal["first", "termination_proven", "expired"] | None = None
  predecessor_stopped_generation: int | None = None
  # This process inserted the run's row (its first write); only then may an
  # uncommitted start delete it.
  run_row_inserted: bool = False
  # The writer epoch and how it was won, stamped on the run's row at its first
  # write (None: no epoch was handed) and read back from the row at rehydrate.
  writer_epoch: int | None = None
  took_over: TookOver | None = None
  approval_delivery_quarantined: bool = False
  log_handle: Any | None = None
  slot_reserved: bool = False
  event_lines: list[dict[str, Any]] | None = None
  delivered_messages: set[str] = field(default_factory=set)
  owner_user_id: str | None = None
  raw_user_id: str | None = None
  user_slug: str | None = None
  risk_user_id: int = 0
  user_aliases: list[str] = field(default_factory=list)
  identity_status: str = "legacy_user_id_fallback"
  # The launching session's enrolled capabilities: launch-only, sealed into the child's
  # session authority and never written to the manifest (a control resume takes the
  # resuming session's current ones; `continue_approval` passes this run's own).
  capabilities: frozenset[str] = frozenset()
  # The launching control session's run attribution: launch-only, sealed into
  # the signed launch envelope (never the child environment, never AGENT_NAME),
  # never written to the manifest. A control resume takes the resuming
  # session's; continue_approval passes this run's own.
  run_attribution: dict[str, str] | None = None
  role: str = field(kw_only=True)
  operator_message_lock: Any = field(default_factory=lambda: _runtime_attr("asyncio", asyncio).Lock())
  event_record_lock: Any = field(default_factory=lambda: _runtime_attr("asyncio", asyncio).Lock())
  approval_decision_lock: Any = field(default_factory=lambda: _runtime_attr("asyncio", asyncio).Lock())
  resume_lock: Any = field(default_factory=lambda: _runtime_attr("asyncio", asyncio).Lock())
  launch_ready: Any = field(default_factory=lambda: _runtime_attr("asyncio", asyncio).Event())
  resumed_from: str | None = None
  resumed_as: list[str] = field(default_factory=list)
  # The job this run was admitted for, signed into its launch and persisted:
  # a successor inherits its predecessor's. None for a run no job launched.
  job_id: JobId | None = None
  # The launcher's instruction for a skill run, signed into its workload and
  # persisted: a successor inherits its predecessor's. None when none was given.
  objective: str | None = None
  schedule_id: str | None = None
  schedule_name: str | None = None
  tool_result_spill_dir: Path | None = None
  capability_bind: CapabilityBind | None = None
  commercial_billing_mode: Literal["unmetered", "byok", "metered"] | None = None
  admitted_context: AdmittedContextWire | None = None
  # This run's provenance, including roots with no admitted context.
  selection_provenance: SelectionProvenance | None = None
  tool_authority: ResolvedAuthority | None = None
  claim_broker: AutonomousClaimBroker | None = None
  launch_nonce: str | None = None
  approval_channel: AutonomousApprovalChannelParent | None = None
  tool_surface: dict[str, Any] | None = None
  approval_continuation: dict[str, Any] | None = None
  approval_continuations: dict[str, dict[str, Any]] = field(
    default_factory=dict,
    init=False,
  )
  # The one approval decision this run was launched to continue. Set once at
  # launch, never rewritten: a re-delivered decision finds its successor here
  # whatever state that successor has since reached.
  resumed_approval_id: str | None = None
  resumed_input_decision_id: str | None = None
  launch_input_continuation: dict[str, Any] | None = None
  session_log_authority: AutonomousSessionLogAuthority | None = None
  # The signed pre-authorized call this launch carries. The parent holds it in
  # memory only; it is never persisted to the manifest.
  launch_approval_continuation: dict[str, Any] | None = None
  # The claim that continuation names, as the plain bearer token. Memory only,
  # like the continuation: never persisted, never in a repr, and written to
  # the child's credential pipe alone. The continuation holds only its digest.
  launch_approval_claim_token: str | None = field(default=None, repr=False)
  # The parent-owned approval settings snapshot taken at first launch and
  # copied by every successor. Unlike the continuation it is persisted: a
  # resume after a restart reads it back. None marks a run that predates the pin.
  launch_approval_settings: dict[str, Any] | None = None
  # The tool rules the launch carried: the document its entry parsed with the
  # tool-availability owner, copied by every successor and persisted as that
  # document's canonical JSON. None: the launch carried none, and the manifest
  # omits the key.
  launch_tool_rules: ToolRulesDocument | None = None
  # The tool-availability answer the run was started on: an admission's, or an
  # unadmitted root's asked at the run owner's start. What the run was shown,
  # has on demand, and was refused with each reason. Copied by a successor
  # unless a plain resume asked afresh, and persisted as its admission record
  # (``tool_availability.tool_answer_record``). An unadmitted root's is also
  # signed into its launch workload. None: no answer was recorded (a run
  # started before answers were recorded), and the manifest omits the key.
  launch_tool_answer: ToolAnswer | None = None
  # Claims this broker served. Written into the task manifest when the
  # broker closes; unset until that close.
  claims_served: int | None = None
  # The child's own runner facts, taken from its root terminal and set only
  # once the event channel ACK covers that terminal; persisted with the
  # terminal manifest. None for a run that never delivered an acknowledged
  # terminal.
  child_completion: ChildCompletion | None = None
  # The owner's own record of a cancel whose shutdown window closed with no
  # acknowledged child terminal; persisted with the terminal manifest. None
  # for every other run.
  shutdown_window_expiry: ShutdownWindowExpiry | None = None
  # The reaper's own observation of the owned process, made as it settles the
  # run; persisted with the terminal manifest. None until a reaper settles the
  # run, and on manifests written before the field existed.
  process_reap: ProcessReap | None = None
  # The owner's recorded pause, set once by ``AutonomousRegistry.pause`` when
  # its inbox record is appended. The reaper settles ``paused`` only when this
  # is set; a SIGUSR1 stop leaves it unset and reads ``interrupted``.
  pause_requested_at_ns: int | None = None
  # Dispatch refs this launch was admitted on. Absent on a run that predates
  # the field, and on a launch that carried none. A resume reads them back.
  launch_facts: dict[str, Any] | None = None

  def __post_init__(self) -> None:
    if self.resumed_input_decision_id is not None:
      parse_decision_id(self.resumed_input_decision_id)
      if self.resumed_approval_id is not None:
        raise ValueError("one continuation kind per successor")
    if self.launch_input_continuation is not None and self.launch_approval_continuation is not None:
      raise ValueError("one continuation kind per successor")
    if self.approval_continuation is not None:
      validated_single = _validate_single_approval_continuation(
        self.approval_continuation
      )
      if _is_complete_parked_continuation(validated_single):
        entry = _validate_parked_continuation_entry(
          validated_single,
          expected_approval_id=validated_single["approval_id"],
        )
        object.__setattr__(
          self,
          "approval_continuations",
          {entry["approval_id"]: entry},
        )
    if self.mode not in {"once", "task", "skill", "pack"}:
      raise ValueError("autonomous task mode must be once, task, skill, or pack")
    if (
      type(self.control_run_id) is not str
      or not self.control_run_id
      or self.control_run_id != self.control_run_id.strip()
      or len(self.control_run_id) > 512
      or any(
        ord(character) < 0x20
        for character in self.control_run_id
      )
    ):
      raise ValueError(
        "autonomous task control_run_id must be canonical"
      )
    if (
      not isinstance(self.session_id, str)
      or not self.session_id
      or self.session_id != self.session_id.strip()
      or self.session_id != self.task_id
    ):
      raise ValueError("autonomous task session_id must be canonical")
    if (
      not isinstance(self.channel_id, str)
      or re.fullmatch(r"[0-9a-f]{64}", self.channel_id) is None
    ):
      raise ValueError("autonomous task channel_id is invalid")
    if type(self.control_authority) is not AutonomousControlAuthority:
      raise ValueError(
        "autonomous task requires exact signed control authority"
      )
    if self.control_authority.control_mode != "file":
      raise ValueError(
        "ordinary autonomous task requires file control authority"
      )
    if (
      not isinstance(self.owner_lease_path, Path)
      or not self.owner_lease_path.is_absolute()
      or isinstance(self.owner_lease_device, bool)
      or not isinstance(self.owner_lease_device, int)
      or self.owner_lease_device < 0
      or isinstance(self.owner_lease_inode, bool)
      or not isinstance(self.owner_lease_inode, int)
      or self.owner_lease_inode <= 0
    ):
      raise ValueError(
        "autonomous task requires exact owner lease authority"
      )
    if (
      self.operator_inbox_path is None
      or str(self.operator_inbox_path)
      != self.control_authority.operator_inbox_path
    ):
      raise ValueError(
        "autonomous task control paths do not match signed authority"
      )
    if self.launch_nonce is not None and (
      type(self.launch_nonce) is not str
      or re.fullmatch(r"[0-9a-f]{32}", self.launch_nonce) is None
    ):
      raise ValueError("autonomous task launch_nonce is invalid")
    if (
      self.approval_channel is not None
      and type(self.approval_channel)
      is not AutonomousApprovalChannelParent
    ):
      raise ValueError(
        "autonomous task approval channel must be exact or None"
      )
    if (
      self.approval_channel is not None
      and self.launch_nonce is None
    ):
      raise ValueError(
        "autonomous task approval channel requires launch_nonce"
      )
    if not isinstance(self.deliver, bool):
      raise ValueError("autonomous task deliver must be a bool")
    if type(self.skill_resume_allowed) is not bool:
      raise ValueError("autonomous task skill_resume_allowed must be an exact bool")
    if self.mode != "skill" and self.skill_resume_allowed:
      raise ValueError("non-skill autonomous task cannot enable skill resume")
    if self.pack is not None and (
      not isinstance(self.pack, str)
      or not self.pack
      or self.pack != self.pack.strip()
    ):
      raise ValueError("autonomous task pack must be a normalized non-empty string")
    if self.mode == "pack":
      if self.pack is None:
        raise ValueError("autonomous pack task requires pack")
      if (
        self.task is not None
        or self.skill is not None
        or self.context is not None
        or self.ticker is not None
        or self.dev_mode
      ):
        raise ValueError("autonomous pack task has incompatible launch fields")
    elif self.pack is not None:
      raise ValueError("autonomous task pack is only valid for mode='pack'")
    if self.owner_user_id is None:
      self.owner_user_id = self.user_id
    self.role = require_exact_role(self.role)
    if self.commercial_billing_mode not in ("unmetered", "byok", "metered", None):
      raise ValueError("autonomous task commercial_billing_mode is invalid")
    if self.raw_user_id is None:
      self.raw_user_id = self.user_id
    if not self.user_aliases:
      self.user_aliases = _normalize_identity_aliases(
        self.owner_user_id,
        self.raw_user_id,
        self.user_slug,
        self.user_email,
      )
    if (self.admitted_context is None) != (self.tool_authority is None):
      raise ValueError("autonomous task admitted context and tool authority must both be present or absent")
    if self.admitted_context is not None:
      if not isinstance(self.admitted_context, AdmittedContextWire) or not isinstance(self.tool_authority, ResolvedAuthority):
        raise TypeError("autonomous task requires typed admitted authority")
      if self.capability_bind != self.admitted_context.capability_bind:
        raise ValueError("autonomous task bind does not match admitted context")
    if self.capability_bind is not None:
      if self.admitted_context is None and self.capability_bind.capability_id != SESSION_DRIVER_CAPABILITY:
        raise ValueError("autonomous task requires a session.driver capability bind")
      if self.capability_bind.run_mode not in {"autonomous", "cron"}:
        raise ValueError("autonomous task bind must use autonomous or cron run mode")
    if (
      isinstance(self.manifest_version, bool)
      or not isinstance(self.manifest_version, int)
      or self.manifest_version != _TASK_MANIFEST_VERSION
    ):
      raise ValueError("autonomous task manifest_version is unsupported")
    if self.capability_bind is None:
      raise ValueError(
        "v7 autonomous tasks require a complete capability bind"
      )
    if (
      self.terminal_reason is not None
      and (
        not isinstance(self.terminal_reason, str)
        or self.terminal_reason not in _AUTONOMOUS_TERMINAL_REASONS
      )
    ):
      raise ValueError("autonomous task terminal_reason is invalid")
    if self.terminal_reason is not None:
      if self.state != "interrupted":
        raise ValueError(
          "autonomous task terminal_reason requires an interrupted settlement"
        )
      if self.exit_code == 0 and self.error is not None:
        raise ValueError(
          "autonomous task terminal_reason with clean exit cannot carry an error"
        )
      if self.exit_code != 0 and self.error is None:
        raise ValueError(
          "autonomous task terminal_reason without clean exit must record the exit gap"
        )

  @property
  def elapsed_sec(self) -> int:
    end_time = self.completed_at if self.completed_at is not None else _time_time()
    return max(0, int(end_time - self.started_at))

  def is_owned_by(self, owner_user_id: str) -> bool:
    """The run's one ownership rule: only its recorded owner holds it."""
    return _is_recorded_owner(self.owner_user_id, owner_user_id)

  def __setattr__(self, name: str, value: Any) -> None:
    if name == "approval_continuation" and value is not None:
      value = _validate_single_approval_continuation(value)
    object.__setattr__(self, name, value)
    if name == "approval_continuation" and "approval_continuations" in self.__dict__:
      if value is None:
        object.__setattr__(self, "approval_continuations", {})
      elif _is_complete_parked_continuation(value):
        entry = _validate_parked_continuation_entry(
          value,
          expected_approval_id=value["approval_id"],
        )
        object.__setattr__(
          self,
          "approval_continuations",
          {entry["approval_id"]: entry},
        )
      else:
        object.__setattr__(self, "approval_continuations", {})

  def put_approval_continuation(self, continuation: dict[str, Any]) -> None:
    entry = _validate_parked_continuation_entry(continuation)
    approval_id = entry["approval_id"]
    updated = dict(self.approval_continuations)
    updated[approval_id] = entry
    object.__setattr__(self, "approval_continuations", updated)
    object.__setattr__(self, "approval_continuation", entry)

  def set_approval_continuations(
    self,
    continuations: Mapping[str, dict[str, Any]],
  ) -> None:
    if not isinstance(continuations, Mapping):
      raise ValueError("autonomous approval_continuations must be a mapping")
    updated: dict[str, dict[str, Any]] = {}
    for key, value in continuations.items():
      if type(key) is not str or not key or key != key.strip():
        raise ValueError(
          "autonomous approval_continuations key must be a canonical non-empty string"
        )
      updated[key] = _validate_parked_continuation_entry(
        value,
        expected_approval_id=key,
      )
    object.__setattr__(self, "approval_continuations", updated)
    object.__setattr__(
      self,
      "approval_continuation",
      next(reversed(updated.values())) if updated else None,
    )


_PARKED_CONTINUATION_REQUIRED_STR_FIELDS = frozenset({
  "approval_id",
  "job_id",
  "tool_call_id",
  "nonce",
  "tenant_storage_id",
  "session_log_path",
})
_PARKED_CONTINUATION_OPTIONAL_STR_FIELDS = frozenset({"owner_job_id"})
_PARKED_CONTINUATION_ALLOWED_FIELDS = (
  _PARKED_CONTINUATION_REQUIRED_STR_FIELDS
  | _PARKED_CONTINUATION_OPTIONAL_STR_FIELDS
  | frozenset({"pack_cursor"})
)


def _require_continuation_str(value: object, *, field_name: str) -> str:
  if type(value) is not str or not value or value != value.strip():
    raise ValueError(
      f"autonomous approval continuation {field_name} must be a canonical non-empty string"
    )
  return value


def _is_complete_parked_continuation(value: Mapping[str, Any]) -> bool:
  return (
    _PARKED_CONTINUATION_REQUIRED_STR_FIELDS <= set(value)
    and set(value) <= _PARKED_CONTINUATION_ALLOWED_FIELDS
  )


def _validate_single_approval_continuation(value: object) -> dict[str, Any]:
  if not isinstance(value, dict):
    raise ValueError("autonomous task approval_continuation must be an object or null")
  _require_continuation_str(value.get("approval_id"), field_name="approval_id")
  for field_name in (
    _PARKED_CONTINUATION_REQUIRED_STR_FIELDS
    | _PARKED_CONTINUATION_OPTIONAL_STR_FIELDS
  ):
    if field_name in value:
      _require_continuation_str(value[field_name], field_name=field_name)
  if "pack_cursor" in value and value["pack_cursor"] is not None:
    if not isinstance(value["pack_cursor"], Mapping):
      raise ValueError(
        "autonomous approval continuation pack_cursor must be an object or null"
      )
  return value


def _validate_parked_continuation_entry(
  value: object,
  *,
  expected_approval_id: str | None = None,
) -> dict[str, Any]:
  if not isinstance(value, dict):
    raise ValueError("autonomous approval continuation entry must be an object")
  extra = set(value) - _PARKED_CONTINUATION_ALLOWED_FIELDS
  if extra:
    raise ValueError(
      f"autonomous approval continuation entry has unexpected fields: {sorted(extra)!r}"
    )
  normalized: dict[str, Any] = {}
  for field_name in _PARKED_CONTINUATION_REQUIRED_STR_FIELDS:
    if field_name not in value:
      raise ValueError(
        f"autonomous approval continuation entry missing {field_name}"
      )
    normalized[field_name] = _require_continuation_str(
      value[field_name], field_name=field_name,
    )
  if (
    expected_approval_id is not None
    and normalized["approval_id"] != expected_approval_id
  ):
    raise ValueError(
      "autonomous approval continuation entry approval_id does not match map key"
    )
  if "owner_job_id" in value:
    normalized["owner_job_id"] = _require_continuation_str(
      value["owner_job_id"], field_name="owner_job_id",
    )
  raw_pack_cursor = value.get("pack_cursor")
  if raw_pack_cursor is not None and not isinstance(raw_pack_cursor, Mapping):
    raise ValueError(
      "autonomous approval continuation entry pack_cursor must be an object or null"
    )
  normalized["pack_cursor"] = (
    dict(raw_pack_cursor) if raw_pack_cursor is not None else None
  )
  return normalized


def task_approval_continuations(record: Any) -> dict[str, dict[str, Any]]:
  """Project all open parked approval continuations held on ``record``."""

  raw_map = getattr(record, "approval_continuations", None)
  if isinstance(raw_map, dict) and raw_map:
    return {
      key: value
      for key, value in raw_map.items()
      if type(key) is str and key and isinstance(value, dict)
    }
  single = getattr(record, "approval_continuation", None)
  if isinstance(single, dict):
    approval_id = single.get("approval_id")
    if type(approval_id) is str and approval_id:
      return {approval_id: single}
  return {}


def autonomous_child_channel(record: Any) -> str:
  """The concrete channel an autonomous run's child authority and approval rows carry.

  The run's optional ``record.channel`` is an operator restriction where ``None``
  means unrestricted; the child's signed session authority and every approval row
  written or compared for the run carry ``record.channel or "cli"``.
  """
  return str(getattr(record, "channel", None) or "cli").strip() or "cli"


def release_claim_broker(record: AutonomousTask) -> None:
  """Close the run's claim broker and keep its served count on the record."""
  broker = record.claim_broker
  if broker is None:
    return
  try:
    broker.close()
  finally:
    record.claims_served = broker.claims_served
    record.claim_broker = None


def _manifest_objective(value: object) -> str | None:
  """A persisted objective: null or the canonical text the launch signed."""
  if value is None:
    return None
  if (
    not isinstance(value, str)
    or not value
    or value != value.strip()
    or "\x00" in value
  ):
    raise ValueError("autonomous manifest objective must be null or canonical text")
  return value


def _positive_int(value: Any) -> int | None:
  if isinstance(value, bool):
    return None
  if isinstance(value, int):
    return value if value > 0 else None
  if isinstance(value, str):
    cleaned = value.strip()
    if cleaned.isdecimal():
      parsed = int(cleaned)
      return parsed if parsed > 0 else None
  return None


def _normalize_identity_aliases(*values: Any) -> list[str]:
  aliases: list[str] = []
  for value in values:
    for item in (value if isinstance(value, (list, tuple)) else (value,)):
      normalized = parse_run_identity(item, field="user_aliases")
      if normalized is not None and normalized not in aliases:
        aliases.append(normalized)
  return aliases


def _normalize_dispatch_scope(value: Any) -> dict[str, Any] | None:
  if value is None:
    return None
  if not isinstance(value, dict):
    return None
  if set(value) - _DISPATCH_SCOPE_KEYS:
    return None
  if value.get("kind") != "portfolio":
    return None
  if value.get("source") not in {"active_default", "user_selected"}:
    return None
  portfolio_name = value.get("portfolio_name")
  if not isinstance(portfolio_name, str) or not portfolio_name.strip():
    return None
  normalized: dict[str, Any] = {
    "kind": "portfolio",
    "source": value["source"],
    "portfolio_name": portfolio_name,
    "portfolio_id": None,
    "display_name": None,
  }
  for key in ("portfolio_id", "display_name"):
    raw = value.get(key)
    if raw is None:
      continue
    if not isinstance(raw, str) or not raw.strip():
      return None
    normalized[key] = raw
  return normalized




def _fallback_identity_payload(
  *,
  user_id: str,
  user_email: str | None,
  identity_status: str,
  risk_user_id: Any = None,
  raw_user_id: Any = None,
  user_slug: Any = None,
  user_aliases: Any = None,
) -> dict[str, Any]:
  normalized_owner = parse_run_identity(user_id, field="user_id") or ""
  normalized_raw = parse_run_identity(raw_user_id, field="raw_user_id") or parse_run_identity(user_id, field="user_id")
  normalized_slug = parse_run_identity(user_slug, field="user_slug")
  normalized_risk = _positive_int(risk_user_id) or _positive_int(normalized_owner) or 0
  aliases = _normalize_identity_aliases(
    normalized_owner,
    normalized_raw,
    normalized_slug,
    user_email,
    user_aliases if isinstance(user_aliases, list) else None,
  )
  return {
    "owner_user_id": normalized_owner,
    "raw_user_id": normalized_raw,
    "user_slug": normalized_slug,
    "risk_user_id": normalized_risk,
    "user_aliases": aliases,
    "identity_status": identity_status,
  }


def _manifest_identity_payload(manifest: dict[str, Any], *, run_id: str, user_email: str | None) -> dict[str, Any]:
  owner_user_id = stored_run_owner(run_id, manifest)
  return _fallback_identity_payload(
    user_id=owner_user_id,
    user_email=user_email,
    identity_status=(
      parse_run_identity(manifest.get("identity_status"), field="identity_status")
      or "manifest_v5"
    ),
    risk_user_id=manifest.get("risk_user_id"),
    raw_user_id=manifest.get("raw_user_id"),
    user_slug=manifest.get("user_slug"),
    user_aliases=manifest.get("user_aliases"),
  )


class AutonomousRegistryStateMixin:
  if TYPE_CHECKING:
    _log_dir: Path
    _seq: int
    _tasks: dict[str, AutonomousTask]
    _declined_runs: dict[str, DeclinedRun]
    _run_store: AutonomousRunStore
    _handed_epoch: HandedEpochFacts | None
    _host_boot_id: str | None

    def _observe_recorded_group(self, record: AutonomousTask) -> GroupObservation | None: ...

  def _resolve_initial_skill_admission_policy(
    self,
    *,
    mode: str,
    skill: str | None,
  ) -> AutonomousSkillAdmissionPolicy | None:
    if mode != "skill" or not skill:
      return None
    resolver = getattr(
      self,
      "_autonomous_skill_admission_policy_resolver",
      None,
    )
    if resolver is None:
      raise RuntimeError(
        "skill admission policy resolver is required for skill admission"
      )
    resolved = resolver(skill)
    if type(resolved) is not AutonomousSkillAdmissionPolicy:
      raise TypeError(
        "skill admission policy resolver must return exact "
        "AutonomousSkillAdmissionPolicy"
      )
    return resolved

  def _skip_warned_path(self) -> Path:
    return self._log_dir / _runtime_attr("_SKIP_WARNED_FILE", _SKIP_WARNED_FILE)

  def _skip_warned_dir_key(self) -> str:
    return str(self._log_dir)

  def _load_skip_warned(self) -> set[str]:
    """Load the process-wide skip set for this log dir, hydrating from disk once."""

    skip_warned = _runtime_attr("_SKIP_WARNED", _SKIP_WARNED)
    loaded_dirs = _runtime_attr("_SKIP_WARNED_LOADED_DIRS", _SKIP_WARNED_LOADED_DIRS)
    dir_key = self._skip_warned_dir_key()
    if dir_key in loaded_dirs:
      return skip_warned

    loaded_dirs.add(dir_key)
    path = self._skip_warned_path()
    try:
      payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
      return skip_warned
    except (OSError, json.JSONDecodeError):
      _LOGGER.warning("Failed to read autonomous manifest skip-warned set: %s", path, exc_info=True)
      return skip_warned
    if isinstance(payload, list):
      skip_warned.update(str(item) for item in payload if isinstance(item, str))
    return skip_warned

  def _persist_skip_warned(self, seen: set[str]) -> None:
    """Persist skip keys for this log dir so a later process does not re-flood."""

    dir_key = self._skip_warned_dir_key()
    prefix = dir_key.rstrip("/\\")
    keys = sorted(
      item
      for item in seen
      if _skip_warned_key_belongs_to_dir(item, prefix)
    )
    path = self._skip_warned_path()
    tmp_path = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    try:
      path.parent.mkdir(parents=True, exist_ok=True)
      tmp_path.write_text(json.dumps(keys) + "\n", encoding="utf-8")
      _os_replace(tmp_path, path)
    except Exception:
      try:
        tmp_path.unlink()
      except OSError:
        pass
      _LOGGER.warning("Failed to write autonomous manifest skip-warned set: %s", path, exc_info=True)

  def _warn_once(self, source: _RunRowSource, message: str) -> None:
    """Log a run-row skip once per row write, not once per registry instance.

    Rehydrate only runs from ``AutonomousRegistry.__init__``, so an
    instance-local dedup set cannot implement a once-per-row contract.
    Standing skip conditions (unsupported versions, invalid fields) must
    survive both a new registry in the same process and a later process
    start. The durable sidecar is keyed by the row and its last write so a
    rewritten row can warn again. Re-logging every construction produced
    a 353 MB error log and, later, a 67 MB ``chat.jsonl`` flood.
    """

    seen = self._load_skip_warned()
    key = _skip_warned_key(source, message)
    if key in seen:
      return
    seen.add(key)
    self._persist_skip_warned(seen)
    _LOGGER.warning(message, source.label)

  def _row_source(self, stored: StoredRun) -> _RunRowSource:
    return _RunRowSource(
      label=f"{self._log_dir}/{stored.task_id} (row in {self._run_store.path})",
      stamp=int(stored.updated_at * 1_000_000_000),
      task_id=stored.task_id,
      control_run_id=stored.control_run_id,
      writer_epoch=stored.writer_epoch,
      took_over=cast(TookOver | None, stored.took_over),
    )

  def _decline(
    self,
    source: _RunRowSource,
    manifest: dict[str, Any],
    reason: str,
    *,
    exc_info: bool = False,
  ) -> DeclinedRun:
    """Name a row this registry will not register: log its skip and return it as declined.

    ``reason`` is the one text of the decline; the warning reads ``Skipping
    <reason>: <row>``. A decline that carries an exception logs it every time;
    the others warn once per row write (``_warn_once``).
    """
    if exc_info:
      _LOGGER.warning("Skipping %s: %s", reason, source.label, exc_info=True)
    else:
      self._warn_once(source, f"Skipping {reason}: %s")
    # The owner is the one parse of a stored run's owner (``stored_run_owner``), so a
    # declined row and a registered one name the same user. A malformed slug or alias
    # still names the owner; an absent or malformed owner cannot be named, and the row
    # is owned by nobody (its ``user_id`` included).
    try:
      owner_user_id = stored_run_owner(source.control_run_id, manifest)
    except StoredRunOwnerError:
      owner_user_id = ""
    return DeclinedRun(
      task_id=source.task_id,
      control_run_id=source.control_run_id,
      owner_user_id=owner_user_id,
      reason=reason,
    )

  def _initial_task_seq(self) -> int:
    """The next run's sequence: past every stored row, every local run file and the cursor.

    Rows carry the sequence across a new root, where the local files and the
    cursor are absent; the local scan keeps a new run off the names of the files
    a run left here.
    """
    max_existing = -1
    if self._log_dir.exists():
      try:
        for path in self._log_dir.iterdir():
          if not path.is_file():
            continue
          match = _runtime_attr("_AUTONOMOUS_RUN_FILE_RE", _AUTONOMOUS_RUN_FILE_RE).match(path.name)
          if match is None:
            continue
          max_existing = max(max_existing, int(match.group(1)))
      except OSError:
        _LOGGER.warning(
          "Failed to scan autonomous log directory for existing run ids: %s",
          self._log_dir,
          exc_info=True,
        )
    stored_max = self._run_store.max_seq()
    return max(
      max_existing + 1,
      self._read_sequence_cursor(),
      0 if stored_max is None else stored_max + 1,
    )

  def _sequence_cursor_path(self) -> Path:
    return self._log_dir / _runtime_attr("_RUN_SEQUENCE_CURSOR_FILE", _RUN_SEQUENCE_CURSOR_FILE)

  def _read_sequence_cursor(self) -> int:
    path = self._sequence_cursor_path()
    try:
      payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
      return 0
    except (OSError, json.JSONDecodeError):
      _LOGGER.warning("Failed to read autonomous run sequence cursor: %s", path, exc_info=True)
      return 0
    if not isinstance(payload, dict):
      return 0
    next_seq = payload.get("next_seq")
    return int(next_seq) if isinstance(next_seq, int) and next_seq > 0 else 0

  def _write_sequence_cursor(self) -> bool:
    path = self._sequence_cursor_path()
    tmp_path = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    try:
      path.parent.mkdir(parents=True, exist_ok=True)
      tmp_path.write_text(json.dumps({"next_seq": self._seq}, sort_keys=True) + "\n", encoding="utf-8")
      _os_replace(tmp_path, path)
      return True
    except Exception:
      try:
        tmp_path.unlink()
      except OSError:
        pass
      _LOGGER.warning("Failed to write autonomous run sequence cursor: %s", path, exc_info=True)
      return False

  def _expected_tool_result_spill_dir(self, task_id: str) -> Path:
    return self._log_dir.expanduser().resolve() / f"{task_id}.tool_result_spill"

  def _registered_tool_result_spill_dir(
    self,
    task_id: str,
    raw_path: Any,
    *,
    require_exists: bool,
  ) -> Path | None:
    if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
      return None
    path = Path(raw_path).expanduser()
    expected = self._expected_tool_result_spill_dir(task_id)
    try:
      if not path.is_absolute() or path != expected or path.resolve(strict=False) != expected:
        return None
      if require_exists:
        info = path.lstat()
        if path.is_symlink() or not stat.S_ISDIR(info.st_mode):
          return None
    except OSError:
      return None
    return path

  def _acquire_tool_result_spill_cleanup_lease(
    self,
    spill_dir: Path,
  ) -> _SpillCleanupLease | None:
    directory_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
      directory_flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
      directory_flags |= os.O_NOFOLLOW
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
      flags |= os.O_NOFOLLOW
    directory_fd: int | None = None
    fd: int | None = None
    try:
      directory_fd = os.open(spill_dir, directory_flags)
      held_directory = os.fstat(directory_fd)
      visible_directory = os.lstat(spill_dir)
      if (
        not stat.S_ISDIR(held_directory.st_mode)
        or not stat.S_ISDIR(visible_directory.st_mode)
        or (held_directory.st_dev, held_directory.st_ino)
        != (visible_directory.st_dev, visible_directory.st_ino)
      ):
        raise OSError("spill directory identity mismatch")
      fd = os.open(".lease", flags, 0o600, dir_fd=directory_fd)
      fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
      held = os.fstat(fd)
      visible = os.stat(".lease", dir_fd=directory_fd, follow_symlinks=False)
      if (
        not stat.S_ISREG(held.st_mode)
        or not stat.S_ISREG(visible.st_mode)
        or (held.st_dev, held.st_ino) != (visible.st_dev, visible.st_ino)
      ):
        raise OSError("spill lease identity mismatch")
      lease = _SpillCleanupLease(
        directory=spill_dir,
        fd=fd,
        directory_fd=directory_fd,
      )
      if not lease.is_current():
        raise OSError("spill cleanup directory was replaced")
      return lease
    except OSError:
      if fd is not None:
        try:
          os.close(fd)
        except OSError:
          pass
      if directory_fd is not None:
        try:
          os.close(directory_fd)
        except OSError:
          pass
      return None

  def _remove_registered_tool_result_spill_dir(
    self,
    task_id: str,
    raw_path: Any,
    *,
    require_starting_manifest: bool = False,
  ) -> bool:
    spill_dir = self._registered_tool_result_spill_dir(
      task_id,
      raw_path,
      require_exists=True,
    )
    if spill_dir is None:
      return not Path(str(raw_path or "")).exists()
    lease = self._acquire_tool_result_spill_cleanup_lease(spill_dir)
    if lease is None:
      return False
    try:
      if require_starting_manifest:
        stored = self._run_store.row(task_id)
        if (
          stored is None
          or stored.payload.get("manifest_version") != _TASK_MANIFEST_VERSION
          or stored.state != "starting"
        ):
          return False
      if not lease.is_current():
        return False
      shutil.rmtree(spill_dir)
      return True
    except OSError:
      _LOGGER.warning("Failed to remove autonomous tool-result spill dir: %s", spill_dir, exc_info=True)
      return False
    finally:
      lease.close()

  def _cleanup_uncommitted_spill_starts(self) -> None:
    self._spill_start_cleanup_skipped: set[str] = set()
    for stored in self._run_store.rows():
      if (
        stored.payload.get("manifest_version") != _TASK_MANIFEST_VERSION
        or stored.state != "starting"
      ):
        continue
      task_id = stored.task_id
      raw_path = stored.payload.get("tool_result_spill_dir")
      spill_dir = self._registered_tool_result_spill_dir(task_id, raw_path, require_exists=False)
      if spill_dir is None or not spill_dir.exists():
        continue
      if not self._remove_registered_tool_result_spill_dir(
        task_id,
        raw_path,
        require_starting_manifest=True,
      ):
        self._spill_start_cleanup_skipped.add(task_id)

  def _manifest_payload(self, record: AutonomousTask) -> dict[str, Any]:
    owner_user_id = parse_run_identity(record.owner_user_id, field="owner_user_id") or record.user_id
    raw_user_id = parse_run_identity(record.raw_user_id, field="raw_user_id") or record.user_id
    payload = {
      "manifest_version": record.manifest_version,
      "task_id": record.task_id,
      "control_run_id": record.control_run_id,
      "session_id": record.session_id,
      "channel_id": record.channel_id,
      "owner_user_id": owner_user_id,
      "user_id": owner_user_id,
      "raw_user_id": raw_user_id,
      "user_slug": record.user_slug,
      "risk_user_id": record.risk_user_id,
      "user_email": record.user_email,
      "user_aliases": list(record.user_aliases),
      "identity_status": record.identity_status,
      "role": record.role,
      "profile": record.profile,
      "mode": record.mode,
      "task": record.task,
      "skill": record.skill,
      "pack": record.pack,
      "deliver": record.deliver,
      "skill_resume_allowed": record.skill_resume_allowed,
      "admitted_skill_execution_limits": (
        skill_execution_limits_to_mapping(
          record.admitted_skill_execution_limits
        )
        if record.admitted_skill_execution_limits is not None
        else None
      ),
      "context": record.context,
      "ticker": record.ticker,
      "channel": record.channel,
      "dev_mode": record.dev_mode,
      "research_file_id": record.research_file_id,
      "dispatch_start_decision_id": record.dispatch_start_decision_id,
      "autonomous_in_flight_at_start": record.autonomous_in_flight_at_start,
      "owner_run_limit": record.owner_run_limit,
      "credential_handoff_bytes": record.credential_handoff_bytes,
      "claims_served": record.claims_served,
      "dispatch_scope": _normalize_dispatch_scope(record.dispatch_scope),
      "launch_facts": record.launch_facts,
      # The Landlock version is the kernel's and the placement's (G6 Part A): the child's
      # receipt names it as landlock-v<abi>; the parent expects only the family.
      "containment_expectation": {
        "platform": sys.platform,
        "expected_backend": (
          "landlock"
          if sys.platform == "linux"
          else "darwin-degraded"
        ),
        "expected_degraded": sys.platform == "darwin",
      },
      "cmd": list(record.cmd),
      "log_path": str(record.log_path),
      "events_path": (
        str(record.events_path) if record.events_path is not None else None
      ),
      "operator_inbox_path": (
        str(record.operator_inbox_path) if record.operator_inbox_path is not None else None
      ),
      "approval_decisions_path": (
        str(record.approval_decisions_path) if record.approval_decisions_path is not None else None
      ),
      "owner_lease_path": str(record.owner_lease_path),
      "owner_lease_device": record.owner_lease_device,
      "owner_lease_inode": record.owner_lease_inode,
      # The owned process group, claimed at spawn (the leader is the sentinel,
      # pid == pgid), and the host boot it was claimed in; null until then.
      # Stored so an owner after a restart can name the group it would probe;
      # nothing reads it back into an act yet.
      "process_group_id": record.process_group_id,
      "process_group_pid": record.process_group_pid,
      "host_boot_id": record.host_boot_id,
      # Who wrote the terminal record, and the rehydrating owner's observation
      # that the group above is gone; null until written and made.
      "terminal_writer": record.terminal_writer,
      "terminal_writer_epoch": record.terminal_writer_epoch,
      "terminal_basis": record.terminal_basis,
      "predecessor_bound": (
        record.predecessor_bound.model_dump(mode="json")
        if record.predecessor_bound is not None else None
      ),
      "edge_clock": (
        record.edge_clock.model_dump(mode="json") if record.edge_clock is not None else None
      ),
      "group_observation": record.group_observation,
      "successor_placement": record.successor_placement,
      "successor_took_over": record.successor_took_over,
      "predecessor_stopped_generation": record.predecessor_stopped_generation,
      "control_authority": record.control_authority.receipt(),
      "started_at": record.started_at,
      "state": record.state,
      "exit_code": record.exit_code,
      "error": record.error,
      "terminal_reason": record.terminal_reason,
      "completed_at": record.completed_at,
      "child_completion": (
        record.child_completion.model_dump(mode="json")
        if record.child_completion is not None
        else None
      ),
      "shutdown_window_expiry": (
        record.shutdown_window_expiry.model_dump(mode="json")
        if record.shutdown_window_expiry is not None
        else None
      ),
      "process_reap": (
        record.process_reap.model_dump(mode="json")
        if record.process_reap is not None
        else None
      ),
      "pause_requested_at_ns": record.pause_requested_at_ns,
      "resumed_from": record.resumed_from,
      "resumed_as": list(record.resumed_as),
      "job_id": record.job_id,
      "objective": record.objective,
      "approval_continuation": record.approval_continuation,
      "launch_approval_settings": record.launch_approval_settings,
      "commercial_billing_mode": record.commercial_billing_mode,
      "resumed_approval_id": record.resumed_approval_id,
      "resumed_input_decision_id": record.resumed_input_decision_id,
      "launch_session_log_authority": (
        record.session_log_authority.receipt() if record.session_log_authority is not None else None
      ),
      "schedule_id": record.schedule_id,
      "schedule_name": record.schedule_name,
      "tool_result_spill_dir": (
        str(record.tool_result_spill_dir) if record.tool_result_spill_dir is not None else None
      ),
    }
    # Omitted when the launch carried none, so such a run's row keeps its bytes.
    if record.launch_tool_rules is not None:
      payload["launch_tool_rules"] = record.launch_tool_rules.to_json()
    if record.launch_tool_answer is not None:
      payload["launch_tool_answer"] = tool_answer_record(record.launch_tool_answer)
    if record.approval_continuations:
      payload["approval_continuations"] = dict(record.approval_continuations)
    if record.shutdown_requested:
      payload["shutdown_requested"] = True
    if record.cancellation_requested:
      payload["cancellation_requested"] = True
    # The durable bind is written unconditionally: a manifest without the
    # capability_bind field is not a decodable v7 record, and gating the write
    # on a test-patchable version compare could silently persist bind-less
    # manifests that fail only at rehydrate.
    payload["capability_bind"] = (
      record.capability_bind.to_json()
      if record.capability_bind is not None
      else None
    )
    payload["admitted_context"] = (
      record.admitted_context.model_dump(mode="json")
      if record.admitted_context is not None else None
    )
    payload["selection_provenance"] = (
      record.selection_provenance.model_dump(mode="json")
      if record.selection_provenance is not None else None
    )
    payload["tool_authority"] = (
      record.tool_authority.model_dump(mode="json")
      if record.tool_authority is not None else None
    )
    # The tool surface the child launched with, reported by its
    # `tool_surface_declared` event; null until reported and on records
    # written before the field existed.
    surface = record.tool_surface or {}
    for field_name in _TOOL_SURFACE_FIELDS:
      payload[field_name] = surface.get(field_name)
    return payload

  def _attach_manifest_tracking(self, record: AutonomousTask) -> None:
    if isinstance(record.resumed_as, _runtime_attr("_ManifestTrackedList", _ManifestTrackedList)):
      return
    record.resumed_as = _runtime_attr("_ManifestTrackedList", _ManifestTrackedList)(
      list(record.resumed_as),
      lambda: self._write_task_manifest(record),
    )

  def _insert_task_manifest(self, record: AutonomousTask) -> bool:
    """Commit a new run's first row; False when it was not written.

    The INSERT refuses a task or control run id that already has a row, so a new
    run can never overwrite another run's record.
    """
    try:
      if self._run_store.insert(
        self._manifest_payload(record),
        writer_epoch=record.writer_epoch,
        took_over=record.took_over,
      ):
        record.run_row_inserted = True
        return True
      _LOGGER.warning(
        "Autonomous run row for %s was refused: its task or control run id already has a row",
        record.task_id,
      )
    except Exception:
      _LOGGER.warning(
        "Failed to write autonomous run row for %s",
        record.task_id,
        exc_info=True,
      )
    return False

  def _write_task_manifest(self, record: AutonomousTask, *, checked: bool = False) -> bool:
    """Commit the run's manifest to its row; False when it was not written.

    ``checked`` callers act on False; the rest log it. Never raises.
    """
    try:
      if self._run_store.update(self._manifest_payload(record)):
        return True
      _LOGGER.warning(
        "Autonomous run row for %s was not written: no live row holds this run",
        record.task_id,
      )
    except Exception:
      _LOGGER.warning(
        "Failed to write autonomous run row for %s",
        record.task_id,
        exc_info=True,
      )
    return False

  def _delete_task_manifest(self, task_id: str) -> bool:
    try:
      self._run_store.delete(task_id)
      return True
    except Exception:
      _LOGGER.warning(
        "Failed to delete autonomous run row for %s",
        task_id,
        exc_info=True,
      )
      return False

  def _quarantine_task_manifest(self, task_id: str) -> bool:
    """Take a fenced run's row out of rehydrate's reads; True when no live row remains."""
    try:
      self._run_store.quarantine(task_id)
      return self._run_store.row(task_id) is None
    except Exception:
      _LOGGER.critical(
        "Failed to quarantine autonomous run row for fenced run %s",
        task_id,
        exc_info=True,
      )
      return False

  def _path_from_manifest(
    self,
    manifest: dict[str, Any],
    field_name: str,
    *,
    fallback: Path | None = None,
  ) -> Path | None:
    raw = manifest.get(field_name)
    if isinstance(raw, str) and raw.strip():
      return Path(raw).expanduser()
    return fallback

  @staticmethod
  def _event_timestamp(event: dict[str, Any]) -> float | None:
    for key in ("ts", "sent_at", "decided_at", "timestamp", "created_at"):
      raw = event.get(key)
      if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
      if isinstance(raw, str):
        try:
          return float(raw)
        except ValueError:
          continue
    return None

  def _last_event_timestamp(self, events: list[dict[str, Any]]) -> float | None:
    for event in reversed(events):
      timestamp = self._event_timestamp(event)
      if timestamp is not None:
        return timestamp
    return None

  def _parse_event_lines(
    self,
    lines: list[str],
    *,
    path: Path,
  ) -> tuple[list[dict[str, Any]], int]:
    events: list[dict[str, Any]] = []
    skipped = 0
    for line in lines:
      stripped = line.strip()
      if not stripped:
        continue
      try:
        event = json.loads(stripped)
      except json.JSONDecodeError:
        skipped += 1
        continue
      if isinstance(event, dict):
        events.append(event)
      else:
        skipped += 1
    if skipped:
      _LOGGER.warning(
        "Skipped %d malformed autonomous event line(s) while rehydrating %s",
        skipped,
        path,
      )
    return events, skipped

  def _load_rehydrated_events(
    self,
    events_path: Path,
  ) -> tuple[list[dict[str, Any]], str]:
    flags = (
      os.O_RDONLY
      | getattr(os, "O_CLOEXEC", 0)
      | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
      fd = os.open(events_path, flags)
    except FileNotFoundError:
      return [], "missing"
    except OSError:
      _LOGGER.warning(
        "Failed to open autonomous events file for rehydration: %s",
        events_path,
        exc_info=True,
      )
      return [], "unreadable"
    try:
      file_stat = os.fstat(fd)
      if (
        not stat.S_ISREG(file_stat.st_mode)
        or file_stat.st_uid != os.geteuid()
        or file_stat.st_nlink != 1
      ):
        _LOGGER.warning(
          "Autonomous events file has unsafe read identity: %s",
          events_path,
        )
        return [], "unreadable"
      size_cap_bytes = int(
        _runtime_attr(
          "_REHYDRATE_EVENTS_SIZE_CAP_BYTES",
          _REHYDRATE_EVENTS_SIZE_CAP_BYTES,
        )
      )
      tail_lines_cap = int(
        _runtime_attr(
          "_REHYDRATE_EVENTS_TAIL_LINES",
          _REHYDRATE_EVENTS_TAIL_LINES,
        )
      )
      oversized = file_stat.st_size > size_cap_bytes
      total_lines = 0
      with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as handle:
        fd = -1
        if oversized:
          recent = deque(maxlen=tail_lines_cap)
          for line in handle:
            total_lines += 1
            recent.append(line)
          lines = list(recent)
          dropped_lines = max(0, total_lines - len(lines))
          truncation_meta: dict[str, Any] = {
            "status": "tail_truncated",
            "events_path": str(events_path),
            "file_size_bytes": file_stat.st_size,
            "size_cap_bytes": size_cap_bytes,
            "tail_lines_cap": tail_lines_cap,
            "total_lines": total_lines,
            "retained_lines": len(lines),
            "dropped_lines": dropped_lines,
          }
          truncation_store = getattr(self, "_rehydrate_truncation_by_path", None)
          if truncation_store is None:
            truncation_store = {}
            setattr(self, "_rehydrate_truncation_by_path", truncation_store)
          truncation_store[str(events_path)] = truncation_meta
          _LOGGER.warning(
            "Autonomous events file exceeds rehydrate cap; loading tail only | "
            "path=%s file_size_bytes=%d size_cap_bytes=%d total_lines=%d "
            "retained_lines=%d dropped_lines=%d",
            events_path,
            file_stat.st_size,
            size_cap_bytes,
            total_lines,
            len(lines),
            dropped_lines,
          )
        else:
          lines = handle.readlines()
      events, skipped = self._parse_event_lines(lines, path=events_path)
      if oversized:
        return events, "tail_truncated"
      if skipped:
        return events, "partial_malformed"
      return events, "complete"
    except OSError:
      _LOGGER.warning(
        "Failed to load autonomous events for rehydration: %s",
        events_path,
        exc_info=True,
      )
      return [], "unreadable"
    finally:
      if fd >= 0:
        os.close(fd)

  @staticmethod
  def _terminal_event_outcome(
    events: list[dict[str, Any]] | None,
    *,
    pause_requested: bool,
  ) -> tuple[str | None, str | None, str | None]:
    for event in events or []:
      if not is_root_terminal_event(event):
        continue
      event_type = event.get("type")
      terminal_reason = event.get("terminal_reason")
      if (
        terminal_reason is not None
        and (
          not isinstance(terminal_reason, str)
          or terminal_reason not in _AUTONOMOUS_TERMINAL_REASONS
        )
      ):
        return (
          "failed",
          f"Invalid autonomous terminal_reason: {terminal_reason!r}",
          None,
        )
      if event_type != "stream_complete":
        if terminal_reason is not None:
          return (
            "failed",
            "Error terminal cannot carry autonomous terminal_reason",
            None,
          )
        return (
          "failed",
          _terminal_cause_text(event, ("error", "message")) or event_type,
          None,
        )
      disposition = event.get("terminal_disposition")
      if disposition == "awaiting_approval":
        return "awaiting_approval", None, None
      if disposition == "completed":
        if terminal_reason is not None:
          return (
            "failed",
            "Successful terminal cannot carry autonomous terminal_reason",
            None,
          )
        return "completed", None, None
      if (
        disposition == "interrupted"
        and terminal_reason is None
        and event.get("reason") == "operator_pause"
        and pause_requested
      ):
        # The owner recorded the pause; the runner stopped at a safe boundary.
        return "paused", None, None
      if disposition == "interrupted":
        # The enum reason is the record's typed field; any other reason the
        # child ended on is the run's stated cause and rides `error`.
        return (
          "interrupted",
          None
          if terminal_reason is not None
          else _terminal_cause_text(event, ("reason", "message")),
          terminal_reason,
        )
      return (
        "failed",
        f"Invalid stream_complete terminal_disposition: {disposition!r}",
        None,
      )
    return None, "Process exited without a terminal stream event", None

  @staticmethod
  def _terminal_settlement(
    outcome: str | None,
    *,
    exit_code: int | None,
    terminal_error: str | None,
    terminal_reason: str | None,
    existing_error: str | None = None,
  ) -> tuple[str, str | None, str | None] | None:
    """Map one terminal-event outcome to ``(state, error, terminal_reason)``.

    The single owner of that table: the live reaper and both rehydration arms
    read it here. ``None`` means the events settle nothing and the caller's own
    fallback (manifest state, or an abandoned run) decides.
    """
    if outcome == "interrupted":
      if terminal_reason is not None and exit_code != 0:
        return (
          "interrupted",
          existing_error
          or (
            "interrupted stream without a committed process exit"
            if exit_code is None
            else f"Process exited with code {exit_code}"
          ),
          terminal_reason,
        )
      return "interrupted", terminal_error, terminal_reason
    if outcome in {"completed", "awaiting_approval", "paused"}:
      if exit_code == 0:
        return outcome, None, None
      return (
        "failed",
        existing_error
        or (
          f"{outcome} stream without a committed process exit"
          if exit_code is None
          else f"Process exited with code {exit_code}"
        ),
        None,
      )
    if outcome == "failed":
      return "failed", terminal_error, None
    return None

  def _apply_terminal_event_state(self, record: AutonomousTask) -> bool:
    if record.state not in {"completed", "finished", "failed"}:
      return False

    prior = (record.state, record.error, record.terminal_reason)
    outcome, terminal_error, terminal_reason = self._terminal_event_outcome(
      record.event_channel_projected_events,
      pause_requested=record.pause_requested_at_ns is not None,
    )
    settlement = self._terminal_settlement(
      outcome,
      exit_code=record.exit_code,
      terminal_error=terminal_error,
      terminal_reason=terminal_reason,
      existing_error=record.error,
    )
    if settlement is None:
      record.state = "failed"
      record.terminal_reason = None
      if record.error is None:
        record.error = (
          terminal_error or f"Process exited with code {record.exit_code}"
        )
    else:
      record.state, record.error, record.terminal_reason = settlement
    if record.state == "awaiting_approval":
      if record.cancellation_requested:
        record.state = "killed"
        record.error = record.error or (
          "Process terminated during gateway shutdown"
          if record.shutdown_requested
          else "Process terminated by user"
        )
      else:
        record.completed_at = None
    return prior != (record.state, record.error, record.terminal_reason)

  def _coerce_manifest_str(self, manifest: dict[str, Any], field_name: str) -> str | None:
    value = manifest.get(field_name)
    return value if isinstance(value, str) else None

  def _record_tool_surface(
    self,
    record: AutonomousTask,
    event: dict[str, Any],
  ) -> None:
    """Fold every `tool_surface_declared` into the run's reachable surface.

    Pack skills each declare their own surface. The manifest's fields answer
    what the run could reach: servers and per-server tools are the union.
    `allowed_tools` is unioned only when every declaration carries it; if any
    lacks it, the run has no ceiling and the field is omitted. The first
    declaration is stored verbatim. A later declaration that adds reach — a
    server, a tool, a dropped ceiling, a visible-tool name, or a higher
    `visible_tool_count` — is folded in. When both declarations carry
    `visible_tool_names`, the merged count is the size of that name union;
    otherwise it is the max of the declared counts and any prior names are
    discarded. An identical retry, or a later declaration that changes nothing,
    leaves the record unchanged.
    """

    incoming = _tool_surface_from_mapping(event)
    if incoming is None:
      return
    if record.tool_surface is None:
      record.tool_surface = incoming
    else:
      folded = _fold_tool_surface(record.tool_surface, incoming)
      if folded == record.tool_surface:
        return
      record.tool_surface = folded
    if not self._write_task_manifest(record, checked=True):
      record.error = (
        "autonomous tool surface manifest write failed; "
        f"run continues but its record omits the declared tool surface for {record.task_id}"
      )
      _LOGGER.warning(
        "Autonomous tool surface manifest write failed for %s",
        record.task_id,
      )

  def _task_from_manifest(
    self,
    manifest: dict[str, Any],
    *,
    source: _RunRowSource,
    rehydrate_time: float,
  ) -> AutonomousTask | DeclinedRun:
    manifest_version = manifest.get("manifest_version")
    current_manifest_version = _runtime_attr(
      "_TASK_MANIFEST_VERSION",
      _TASK_MANIFEST_VERSION,
    )
    if (
      isinstance(manifest_version, bool)
      or not isinstance(manifest_version, int)
      or manifest_version != current_manifest_version
    ):
      return self._decline(source, manifest, "autonomous manifest with unsupported version")
    retired_binding_fields = {
      "execution_transport",
      "capability_credential_handle_id",
    }.intersection(manifest)
    if retired_binding_fields:
      return self._decline(
        source, manifest, "autonomous manifest with retired parallel binding fields",
      )

    task_id = self._coerce_manifest_str(manifest, "task_id")
    control_run_id = self._coerce_manifest_str(manifest, "control_run_id")
    user_id = self._coerce_manifest_str(manifest, "user_id")
    profile = self._coerce_manifest_str(manifest, "profile")
    mode = self._coerce_manifest_str(manifest, "mode")
    if (
      not task_id
      or _runtime_attr("_AUTONOMOUS_TASK_ID_RE", _AUTONOMOUS_TASK_ID_RE).fullmatch(task_id) is None
      or not control_run_id
      or not user_id
      or not profile
      or not mode
    ):
      return self._decline(source, manifest, "autonomous manifest missing required fields")
    if "pack" not in manifest or "deliver" not in manifest:
      return self._decline(source, manifest, "v7 autonomous manifest missing pack/deliver fields")
    # A run's local scratch is named by its task id in this registry's log dir;
    # paths a row recorded on another root are only compared against these.
    canonical_events_path = self._log_dir / f"{task_id}.events.jsonl"
    events_path_status: str | None = None
    raw_events_path = manifest.get("events_path")
    if "events_path" in manifest and raw_events_path is not None:
      if not isinstance(raw_events_path, str) or not raw_events_path.strip():
        events_path_status = "path_mismatch"
      else:
        try:
          supplied_events_path = Path(raw_events_path).expanduser().resolve()
          resolved_canonical_events_path = canonical_events_path.resolve()
        except OSError:
          events_path_status = "path_mismatch"
        else:
          if supplied_events_path != resolved_canonical_events_path:
            events_path_status = "path_mismatch"
    events_truncation_metadata: dict[str, Any] | None = None
    if events_path_status == "path_mismatch":
      _LOGGER.warning(
        "Autonomous manifest events_path does not match the canonical path: %s",
        source.label,
      )
      events: list[dict[str, Any]] = []
      events_evidence_status = "path_mismatch"
    else:
      events, events_evidence_status = self._load_rehydrated_events(
        canonical_events_path
      )
      truncation_store = getattr(self, "_rehydrate_truncation_by_path", None)
      if isinstance(truncation_store, dict):
        events_truncation_metadata = truncation_store.pop(str(canonical_events_path), None)
      if events_evidence_status == "tail_truncated":
        if events_truncation_metadata is None:
          events_truncation_metadata = {
            "status": "tail_truncated",
            "events_path": str(canonical_events_path),
            "retained_lines": len(events),
          }
        _LOGGER.warning(
          "Rehydrated autonomous run with tail-truncated event history | "
          "task_id=%s control_run_id=%s events_path=%s retained_events=%d metadata=%s",
          task_id,
          control_run_id,
          canonical_events_path,
          len(events),
          events_truncation_metadata,
        )
    session_id = self._coerce_manifest_str(manifest, "session_id")
    channel_id = self._coerce_manifest_str(manifest, "channel_id")
    owner_lease_path = self._path_from_manifest(
      manifest,
      "owner_lease_path",
    )
    owner_lease_device = manifest.get("owner_lease_device")
    owner_lease_inode = manifest.get("owner_lease_inode")
    try:
      control_authority = AutonomousControlAuthority.from_receipt(
        manifest.get("control_authority")
      )
    except (TypeError, ValueError):
      return self._decline(
        source, manifest, "v7 autonomous manifest with invalid control authority", exc_info=True,
      )
    if (
      session_id is None
      or channel_id is None
      or re.fullmatch(r"[0-9a-f]{64}", channel_id) is None
      or owner_lease_path is None
      or not owner_lease_path.is_absolute()
      or isinstance(owner_lease_device, bool)
      or not isinstance(owner_lease_device, int)
      or owner_lease_device < 0
      or isinstance(owner_lease_inode, bool)
      or not isinstance(owner_lease_inode, int)
      or owner_lease_inode <= 0
    ):
      return self._decline(
        source, manifest, "v7 autonomous manifest with invalid session/channel/owner authority",
      )
    raw_pack = manifest.get("pack")
    deliver = manifest.get("deliver")
    if (
      mode not in {"once", "task", "skill", "pack"}
      or (
        raw_pack is not None
        and (
          not isinstance(raw_pack, str)
          or not raw_pack
          or raw_pack != raw_pack.strip()
        )
      )
      or not isinstance(deliver, bool)
      or (mode == "pack" and raw_pack is None)
      or (mode != "pack" and raw_pack is not None)
      or (
        mode == "pack"
        and (
          any(
            manifest.get(field_name) is not None
            for field_name in (
              "task",
              "skill",
              "context",
              "ticker",
            )
          )
          or manifest.get("dev_mode") is not False
        )
      )
    ):
      return self._decline(source, manifest, "autonomous manifest with invalid pack/deliver contract")

    raw_manifest_state = read_persisted_autonomous_state(
      self._coerce_manifest_str(manifest, "state") or "running"
    )
    raw_exit_code = manifest.get("exit_code")
    exit_code = (
      int(raw_exit_code)
      if isinstance(raw_exit_code, int) and not isinstance(raw_exit_code, bool)
      else None
    )
    raw_state = raw_manifest_state
    was_interrupted = False
    completed_at = manifest.get("completed_at")
    completed_at = float(completed_at) if isinstance(completed_at, (int, float)) else None
    error = self._coerce_manifest_str(manifest, "error")
    terminal_reason = self._coerce_manifest_str(manifest, "terminal_reason")
    if (
      terminal_reason is not None
      and terminal_reason not in _AUTONOMOUS_TERMINAL_REASONS
    ):
      return self._decline(source, manifest, "autonomous manifest with invalid terminal_reason")
    terminal_states = _runtime_attr(
      "AUTONOMOUS_TERMINAL_STATES",
      AUTONOMOUS_TERMINAL_STATES,
    )
    rehydrated_active_states = _runtime_attr("_REHYDRATED_ACTIVE_STATES", _REHYDRATED_ACTIVE_STATES)
    # Null until the owner records a pause (and on manifests written before
    # the field existed). Anything other than an exact positive int is a
    # corrupt manifest, skipped like the other malformed owner fields.
    raw_pause_requested_at_ns = manifest.get("pause_requested_at_ns")
    if raw_pause_requested_at_ns is None:
      record_pause_requested_at_ns = None
    elif (
      type(raw_pause_requested_at_ns) is int
      and raw_pause_requested_at_ns > 0
    ):
      record_pause_requested_at_ns = raw_pause_requested_at_ns
    else:
      return self._decline(
        source, manifest, "autonomous manifest with invalid pause_requested_at_ns",
      )

    terminal_outcome, terminal_error, event_terminal_reason = (
      self._terminal_event_outcome(
        events,
        pause_requested=record_pause_requested_at_ns is not None,
      )
    )
    preserved_states = {"killed", "blocked", "interrupted", "continued", "awaiting_approval"}
    is_active_or_unknown = (
      raw_manifest_state in rehydrated_active_states
      or raw_manifest_state not in terminal_states
    )
    if (
      raw_manifest_state == "failed" and error is not None
    ) or raw_manifest_state in preserved_states:
      pass
    elif raw_manifest_state in {"completed", "failed"}:
      settlement = self._terminal_settlement(
        terminal_outcome,
        exit_code=exit_code,
        terminal_error=terminal_error,
        terminal_reason=event_terminal_reason,
      )
      if settlement is not None:
        raw_state, error, terminal_reason = settlement
    elif is_active_or_unknown:
      completed_at = self._last_event_timestamp(events) or rehydrate_time
      settlement = self._terminal_settlement(
        terminal_outcome,
        exit_code=exit_code,
        terminal_error=terminal_error,
        terminal_reason=event_terminal_reason,
      )
      if settlement is not None:
        raw_state, error, terminal_reason = settlement
      else:
        raw_state = "interrupted"
        was_interrupted = True
        error = _runtime_attr(
          "_REHYDRATION_INTERRUPTED_ERROR",
          _REHYDRATION_INTERRUPTED_ERROR,
        )
        terminal_reason = None
    if raw_state == "awaiting_approval":
      completed_at = None

    cmd = manifest.get("cmd")
    resumed_as = manifest.get("resumed_as")
    user_email = manifest.get("user_email")
    user_email = user_email if isinstance(user_email, str) else None
    try:
      identity = _manifest_identity_payload(manifest, run_id=control_run_id, user_email=user_email)
    except AutonomousRunStoreSchemaError as exc:
      # One row with a malformed identity is that run's defect: it is declined
      # and named, never a reason to stop the registry (765c399e8e).
      return self._decline(source, manifest, f"autonomous manifest with invalid identity ({exc})")
    started_at = manifest.get("started_at")
    raw_capability_bind = manifest.get("capability_bind")
    capability_bind: CapabilityBind | None = None
    if raw_capability_bind is None:
      return self._decline(source, manifest, "v7 autonomous manifest without a capability bind")
    try:
      capability_bind = CapabilityBind.from_json(raw_capability_bind)
    except (TypeError, ValueError):
      return self._decline(
        source, manifest, "autonomous manifest with invalid capability bind", exc_info=True,
      )
    raw_admitted_context = manifest.get("admitted_context")
    raw_tool_authority = manifest.get("tool_authority")
    raw_selection_provenance = manifest.get("selection_provenance")
    try:
      admitted_context = (
        AdmittedContextWire.model_validate(raw_admitted_context)
        if raw_admitted_context is not None else None
      )
      tool_authority = (
        ResolvedAuthority.model_validate(raw_tool_authority)
        if raw_tool_authority is not None else None
      )
      selection_provenance = (
        SelectionProvenance.model_validate(raw_selection_provenance)
        if raw_selection_provenance is not None
        else admitted_context.selection_provenance if admitted_context is not None else None
      )
    except (TypeError, ValueError):
      return self._decline(source, manifest, "autonomous manifest with invalid admitted authority")
    if capability_bind.run_mode not in {"autonomous", "cron"}:
      return self._decline(
        source, manifest, "autonomous manifest with non-autonomous capability bind",
      )

    # Every current-version manifest has carried both skill admission facts
    # since they were added (the payload writes them unconditionally); a row
    # without either is malformed, skipped like the other invalid fields.
    if (
      "skill_resume_allowed" not in manifest
      or "admitted_skill_execution_limits" not in manifest
    ):
      return self._decline(
        source, manifest, "autonomous manifest without its skill admission facts",
      )
    skill_resume_allowed = manifest.get("skill_resume_allowed")
    if type(skill_resume_allowed) is not bool:
      return self._decline(
        source, manifest, "autonomous manifest with invalid skill_resume_allowed",
      )
    if mode != "skill" and skill_resume_allowed:
      return self._decline(
        source, manifest, "non-skill autonomous manifest with skill resume enabled",
      )

    raw_admitted_limits = manifest.get("admitted_skill_execution_limits")
    admitted_skill_execution_limits: SkillExecutionLimits | None
    if mode == "skill":
      try:
        admitted_skill_execution_limits = (
          skill_execution_limits_from_mapping(
            raw_admitted_limits
          )
        )
      except (TypeError, ValueError):
        return self._decline(
          source, manifest,
          "autonomous manifest with invalid admitted skill execution limits",
        )
    else:
      if raw_admitted_limits is not None:
        return self._decline(
          source, manifest,
          "non-skill autonomous manifest with admitted skill execution limits",
        )
      admitted_skill_execution_limits = None

    record_user_id = str(identity["owner_user_id"])
    if mode == "once":
      record_mode = "once"
    elif mode == "task":
      record_mode = "task"
    elif mode == "skill":
      record_mode = "skill"
    else:
      record_mode = "pack"
    record_task = self._coerce_manifest_str(manifest, "task")
    record_skill = self._coerce_manifest_str(manifest, "skill")
    record_context = self._coerce_manifest_str(manifest, "context")
    record_ticker = self._coerce_manifest_str(manifest, "ticker")
    record_channel = self._coerce_manifest_str(manifest, "channel")
    record_dev_mode = bool(manifest.get("dev_mode", False))
    record_dispatch_scope = _normalize_dispatch_scope(
      manifest.get("dispatch_scope")
    )
    record_cmd = [
      str(part) for part in cmd
    ] if isinstance(cmd, list) else []
    record_log_path = self._path_from_manifest(
      manifest,
      "log_path",
      fallback=self._log_dir / f"{task_id}.log",
    ) or self._log_dir / f"{task_id}.log"
    record_operator_inbox_path = self._path_from_manifest(
      manifest,
      "operator_inbox_path",
      fallback=self._log_dir / (
        f"{task_id}.operator-messages.jsonl"
      ),
    )
    record_approval_decisions_path = self._path_from_manifest(
      manifest,
      "approval_decisions_path",
      fallback=None,
    )
    record_started_at = (
      float(started_at)
      if isinstance(started_at, (int, float))
      else rehydrate_time
    )
    record_research_file_id = _positive_int(
      manifest.get("research_file_id")
    )
    record_dispatch_start_decision_id = manifest.get("dispatch_start_decision_id")
    if record_dispatch_start_decision_id is not None and (
      type(record_dispatch_start_decision_id) is not int
      or record_dispatch_start_decision_id < 0
    ):
      return self._decline(
        source, manifest, "autonomous manifest with invalid dispatch_start_decision_id",
      )
    record_autonomous_in_flight_at_start = _positive_int(
      manifest.get("autonomous_in_flight_at_start")
    )
    record_owner_run_limit = manifest.get("owner_run_limit")
    if (
      type(record_owner_run_limit) is not int
      or record_owner_run_limit < 0
    ):
      record_owner_run_limit = None
    record_credential_handoff_bytes = _positive_int(
      manifest.get("credential_handoff_bytes")
    )
    # Parsed here, at the manifest's entry: null until the broker closes
    # (absent on manifests written before the field existed), otherwise the
    # non-negative count the broker served. Any other value is a corrupt
    # manifest, skipped like the other malformed fields above.
    record_claims_served = manifest.get("claims_served")
    if record_claims_served is not None and (
      type(record_claims_served) is not int or record_claims_served < 0
    ):
      return self._decline(source, manifest, "autonomous manifest with invalid claims_served")
    # Parsed here, at the manifest's entry: null when the run never took an
    # acknowledged report (and on manifests written before the field
    # existed); a stored report that fails the model stays a named malformed
    # status, never facts.
    raw_child_completion = manifest.get("child_completion")
    record_child_completion = (
      parse_child_completion(raw_child_completion)
      if raw_child_completion is not None
      else None
    )
    # The owner wrote this fact itself: null on every run whose cancel window
    # was answered or never opened (and on manifests written before the
    # field existed); any value that fails the model is a corrupt manifest,
    # skipped like the other malformed owner fields above. A schema-1 expiry
    # also carried the reaper's observation; it loads as that ProcessReap.
    raw_shutdown_window_expiry = manifest.get("shutdown_window_expiry")
    try:
      record_shutdown_window_expiry, expiry_process_reap = (
        parse_stored_shutdown_window_expiry(raw_shutdown_window_expiry)
        if raw_shutdown_window_expiry is not None
        else (None, None)
      )
    except ValidationError:
      return self._decline(
        source, manifest, "autonomous manifest with invalid shutdown_window_expiry",
      )
    # The reaper wrote this observation itself: null on a run no reaper has
    # settled (and on manifests written before the field existed); any value
    # that fails the model, or one beside a schema-1 expiry's, is a corrupt
    # manifest.
    raw_process_reap = manifest.get("process_reap")
    try:
      record_process_reap = (
        expiry_process_reap
        if raw_process_reap is None
        else parse_stored_process_reap(raw_process_reap)
      )
    except ValidationError:
      return self._decline(source, manifest, "autonomous manifest with invalid process_reap")
    if raw_process_reap is not None and expiry_process_reap is not None:
      return self._decline(source, manifest, "autonomous manifest with two reap observations")
    record_successor_placement: Literal["local", "agentcore"] | None = None
    raw_successor_placement = manifest.get("successor_placement")
    if raw_successor_placement is not None:
      if raw_successor_placement == "local":
        record_successor_placement = "local"
      elif raw_successor_placement == "agentcore":
        record_successor_placement = "agentcore"
      else:
        return self._decline(source, manifest, "autonomous manifest with invalid successor_placement")
    record_successor_took_over: Literal["first", "termination_proven", "expired"] | None = None
    raw_successor_took_over = manifest.get("successor_took_over")
    if raw_successor_took_over is not None:
      if raw_successor_took_over == "first":
        record_successor_took_over = "first"
      elif raw_successor_took_over == "termination_proven":
        record_successor_took_over = "termination_proven"
      elif raw_successor_took_over == "expired":
        record_successor_took_over = "expired"
      else:
        return self._decline(source, manifest, "autonomous manifest with invalid successor_took_over")
    record_predecessor_stopped_generation: int | None = None
    raw_stopped_generation = manifest.get("predecessor_stopped_generation")
    if raw_stopped_generation is not None:
      if type(raw_stopped_generation) is not int or raw_stopped_generation < 1:
        return self._decline(source, manifest, "autonomous manifest with invalid predecessor_stopped_generation")
      record_predecessor_stopped_generation = raw_stopped_generation
    # Null on a run whose terminal record names no writer (none is written
    # yet, or it was written before commits named their writer) and on a run
    # no owner observed gone; any other value is a corrupt manifest, skipped
    # like the other malformed owner fields above.
    try:
      record_terminal_writer = parse_stored_terminal_writer(manifest.get("terminal_writer"))
      record_group_observation = parse_stored_group_observation(manifest.get("group_observation"))
      record_terminal_basis = parse_stored_terminal_basis(manifest.get("terminal_basis"))
      raw_terminal_writer_epoch = manifest.get("terminal_writer_epoch")
      if raw_terminal_writer_epoch is None:
        record_terminal_writer_epoch = None
      elif type(raw_terminal_writer_epoch) is int and raw_terminal_writer_epoch > 0:
        record_terminal_writer_epoch = raw_terminal_writer_epoch
      else:
        raise ValueError("not a terminal writer epoch")
      raw_predecessor_bound = manifest.get("predecessor_bound")
      record_predecessor_bound = (
        LifetimeBound.model_validate(raw_predecessor_bound) if raw_predecessor_bound is not None else None
      )
      raw_edge_clock = manifest.get("edge_clock")
      record_edge_clock = EdgeClock.model_validate(raw_edge_clock) if raw_edge_clock is not None else None
      if record_terminal_writer == "successor":
        if (
          record_terminal_writer_epoch is None
          or source.writer_epoch is None
          or source.writer_epoch >= record_terminal_writer_epoch
          or record_terminal_basis != "fenced_by_epoch"
          or record_group_observation is not None
        ):
          raise ValueError("a successor record requires its later epoch and handed fence, not an observation")
      elif (
        record_terminal_writer_epoch is not None
        or record_terminal_basis is not None
        or record_predecessor_bound is not None
        or record_edge_clock is not None
      ):
        raise ValueError("handed terminal facts require a successor writer")
    except ValueError:
      return self._decline(
        source, manifest, "autonomous manifest with invalid terminal writer, basis, epoch, bound or group observation",
      )
    # A row an earlier rehydrate rewrote `interrupted` with no observation
    # names no writer, holds no reap and carries the rehydration error. Nothing
    # shows an owner committed it as a terminal record, so it loads
    # uncommitted: its stored state alone must not make the receipt appear at
    # the next restart with no new fact. Its record is still owed, so the lease
    # check and observation below treat it like a row found active.
    unobserved_rehydrate_rewrite = (
      raw_manifest_state == "interrupted"
      and record_terminal_writer is None
      and record_process_reap is None
      and error == _runtime_attr("_REHYDRATION_INTERRUPTED_ERROR", _REHYDRATION_INTERRUPTED_ERROR)
    )
    # The terminal commit also writes a parked run's awaiting_approval outcome.
    record_terminal_manifest_committed = (
      not was_interrupted
      and not unobserved_rehydrate_rewrite
      and (raw_state in terminal_states or raw_state == "awaiting_approval")
    )
    # Null on a run no job launched (and on manifests written before the
    # field existed); a value off the job grammar is a corrupt manifest.
    raw_job_id = manifest.get("job_id")
    try:
      record_job_id = parse_job_id(raw_job_id) if raw_job_id is not None else None
    except ValueError:
      return self._decline(source, manifest, "autonomous manifest with invalid job_id")
    # Null when the launch carried no objective (and on manifests written
    # before the field existed); anything but canonical text is corrupt.
    try:
      record_objective = _manifest_objective(manifest.get("objective"))
    except ValueError:
      return self._decline(source, manifest, "autonomous manifest with invalid objective")
    try:
      record_launch_facts = LaunchFacts.from_receipt(manifest.get("launch_facts")).ref_receipt()
    except (TypeError, ValueError):
      return self._decline(source, manifest, "autonomous manifest with invalid launch_facts")
    # Absent when the launch carried none (and on manifests written before the
    # field existed); a stored document that does not parse is corrupt.
    raw_launch_tool_rules = manifest.get("launch_tool_rules")
    try:
      record_launch_tool_rules = (
        parse_tool_rules_document(raw_launch_tool_rules, source=f"{source.label} launch_tool_rules")
        if raw_launch_tool_rules is not None
        else None
      )
    except ToolRulesError:
      return self._decline(
        source, manifest, "autonomous manifest with invalid launch_tool_rules",
      )
    # The answer the launch was admitted on: absent for a run no admitted
    # context carried one; a stored one that does not parse is corrupt.
    raw_launch_tool_answer = manifest.get("launch_tool_answer")
    try:
      record_launch_tool_answer = (
        parse_tool_answer_record(
          raw_launch_tool_answer, source=f"{source.label} launch_tool_answer",
        )
        if raw_launch_tool_answer is not None
        else None
      )
    except ToolAnswerRecordError:
      return self._decline(
        source, manifest, "autonomous manifest with invalid launch_tool_answer",
      )
    record_owner_user_id = str(identity["owner_user_id"])
    record_raw_user_id = identity["raw_user_id"]
    record_user_slug = identity["user_slug"]
    record_risk_user_id = int(identity["risk_user_id"])
    record_user_aliases = list(identity["user_aliases"])
    record_identity_status = str(identity["identity_status"])
    record_resumed_from = self._coerce_manifest_str(
      manifest,
      "resumed_from",
    )
    record_resumed_as = [
      str(item) for item in resumed_as
    ] if isinstance(resumed_as, list) else []
    record_schedule_id = self._coerce_manifest_str(
      manifest,
      "schedule_id",
    )
    record_schedule_name = self._coerce_manifest_str(
      manifest,
      "schedule_name",
    )
    record_tool_result_spill_dir = (
      self._registered_tool_result_spill_dir(
        task_id,
        manifest.get("tool_result_spill_dir"),
        require_exists=False,
      )
    )
    record_tool_surface = _tool_surface_from_mapping(manifest)
    # The owned process group the run's leader was claimed into: null until
    # the spawn (and on manifests written before the field existed), else the
    # leader pid and its equal group id, the claim's own invariant.
    raw_process_group_id = manifest.get("process_group_id")
    raw_process_group_pid = manifest.get("process_group_pid")
    if raw_process_group_id is None and raw_process_group_pid is None:
      record_process_group_id: int | None = None
    elif (
      type(raw_process_group_id) is int
      and raw_process_group_id > 0
      and type(raw_process_group_pid) is int
      and raw_process_group_pid == raw_process_group_id
    ):
      record_process_group_id = raw_process_group_id
    else:
      return self._decline(source, manifest, "autonomous manifest with invalid process group")
    raw_host_boot_id = manifest.get("host_boot_id")
    if raw_host_boot_id is not None and (
      type(raw_host_boot_id) is not str or not raw_host_boot_id
    ):
      return self._decline(source, manifest, "autonomous manifest with invalid host_boot_id")
    raw_shutdown_requested = manifest.get("shutdown_requested", False)
    if type(raw_shutdown_requested) is not bool:
      return self._decline(
        source, manifest, "autonomous manifest with invalid shutdown_requested",
      )
    raw_cancellation_requested = manifest.get("cancellation_requested", False)
    if type(raw_cancellation_requested) is not bool:
      return self._decline(
        source, manifest, "autonomous manifest with invalid cancellation_requested",
      )
    commercial_billing_mode = manifest.get("commercial_billing_mode")
    if commercial_billing_mode not in ("unmetered", "byok", "metered", None):
      return self._decline(
        source, manifest, "autonomous manifest with invalid commercial_billing_mode",
      )
    try:
      record_role = require_exact_role(manifest.get("role"))
      record = AutonomousTask(
        task_id=task_id,
        control_run_id=control_run_id,
        session_id=session_id,
        channel_id=channel_id,
        user_id=record_user_id,
        user_email=user_email,
        role=record_role,
        profile=profile,
        mode=record_mode,
        task=record_task,
        skill=record_skill,
        pack=raw_pack,
        deliver=deliver,
        context=record_context,
        ticker=record_ticker,
        channel=record_channel,
        dev_mode=record_dev_mode,
        dispatch_scope=record_dispatch_scope,
        cmd=record_cmd,
        log_path=record_log_path,
        events_path=canonical_events_path,
        events_device=None,
        events_inode=None,
        events_evidence_status=events_evidence_status,
        events_truncation_metadata=events_truncation_metadata,
        operator_inbox_path=record_operator_inbox_path,
        approval_decisions_path=record_approval_decisions_path,
        control_authority=control_authority,
        shutdown_requested=raw_shutdown_requested,
        cancellation_requested=raw_cancellation_requested,
        owner_lease_path=owner_lease_path,
        owner_lease_device=owner_lease_device,
        owner_lease_inode=owner_lease_inode,
        started_at=record_started_at,
        skill_resume_allowed=skill_resume_allowed,
        admitted_skill_execution_limits=admitted_skill_execution_limits,
        manifest_version=manifest_version,
        research_file_id=record_research_file_id,
        dispatch_start_decision_id=record_dispatch_start_decision_id,
        autonomous_in_flight_at_start=record_autonomous_in_flight_at_start,
        owner_run_limit=record_owner_run_limit,
        credential_handoff_bytes=record_credential_handoff_bytes,
        claims_served=record_claims_served,
        child_completion=record_child_completion,
        shutdown_window_expiry=record_shutdown_window_expiry,
        process_reap=record_process_reap,
        state=raw_state,
        launch_committed=raw_manifest_state != "starting",
        exit_code=exit_code,
        error=error,
        terminal_reason=terminal_reason,
        proc=None,
        reaper_task=None,
        completed_at=completed_at,
        terminal_manifest_committed=record_terminal_manifest_committed,
        log_handle=None,
        slot_reserved=False,
        event_lines=events,
        owner_user_id=record_owner_user_id,
        raw_user_id=record_raw_user_id,
        user_slug=record_user_slug,
        risk_user_id=record_risk_user_id,
        user_aliases=record_user_aliases,
        identity_status=record_identity_status,
        resumed_from=record_resumed_from,
        resumed_as=record_resumed_as,
        job_id=record_job_id,
        objective=record_objective,
        launch_facts=record_launch_facts,
        pause_requested_at_ns=record_pause_requested_at_ns,
        approval_continuation=manifest.get("approval_continuation"),
        launch_approval_settings=manifest.get("launch_approval_settings"),
        commercial_billing_mode=commercial_billing_mode,
        launch_tool_rules=record_launch_tool_rules,
        launch_tool_answer=record_launch_tool_answer,
        resumed_approval_id=self._coerce_manifest_str(
          manifest, "resumed_approval_id",
        ),
        resumed_input_decision_id=self._coerce_manifest_str(
          manifest, "resumed_input_decision_id",
        ),
        session_log_authority=(
          AutonomousSessionLogAuthority.from_receipt(manifest["launch_session_log_authority"])
          if manifest.get("launch_session_log_authority") is not None else None
        ),
        schedule_id=record_schedule_id,
        schedule_name=record_schedule_name,
        capability_bind=capability_bind,
        admitted_context=admitted_context,
        selection_provenance=selection_provenance,
        tool_authority=tool_authority,
        tool_result_spill_dir=record_tool_result_spill_dir,
        tool_surface=record_tool_surface,
        process_group_pid=record_process_group_id,
        process_group_id=record_process_group_id,
        host_boot_id=raw_host_boot_id,
        writer_epoch=source.writer_epoch,
        took_over=source.took_over,
        terminal_writer=record_terminal_writer,
        terminal_writer_epoch=record_terminal_writer_epoch,
        terminal_basis=record_terminal_basis,
        predecessor_bound=record_predecessor_bound,
        edge_clock=record_edge_clock,
        group_observation=record_group_observation,
        successor_placement=record_successor_placement,
        successor_took_over=record_successor_took_over,
        predecessor_stopped_generation=record_predecessor_stopped_generation,
      )
    except (TypeError, ValueError):
      return self._decline(
        source, manifest, "autonomous manifest with invalid task invariants", exc_info=True,
      )
    if (
      "approval_continuations" in manifest
      and manifest["approval_continuations"] is not None
    ):
      raw_continuations = manifest["approval_continuations"]
      if not isinstance(raw_continuations, dict):
        return self._decline(
          source, manifest, "autonomous manifest with invalid approval_continuations",
        )
      try:
        record.set_approval_continuations(raw_continuations)
      except (TypeError, ValueError):
        return self._decline(
          source,
          manifest,
          "autonomous manifest with invalid approval_continuations",
          exc_info=True,
        )
    self._attach_manifest_tracking(record)
    # An interrupted run's owner lease says whether its sentinel still holds it
    # on this host. Released: the run reads interrupted and the owner observes
    # its process group (`_commit_observed_interruption`); only an observation
    # writes the terminal record.
    # Held: the prior owner's cleanup is active; the run reads interrupted
    # and its row is left as written. Absent, another file at its path (a
    # new root, or the lease file is gone), or a lease that could not be read:
    # the run is named, reads interrupted with nothing stated about its process
    # or children, and its row is left as the prior owner wrote it; resume
    # refuses on the same lease (`_require_resume_admission`).
    lease_released = True
    # A row an earlier rehydrate rewrote `interrupted` with no observation
    # still owes its terminal record: it is observed like a row found active.
    owes_observed_record = was_interrupted or unobserved_rehydrate_rewrite
    handed = self._handed_epoch
    if (
      owes_observed_record
      and handed is not None and handed.fence
      and record.writer_epoch is not None and record.writer_epoch < handed.writer_epoch
    ):
      # The prior disk's lease and process group are not on this host. Only
      # the handed fence supports this terminal record; the read decides
      # whether the stored instance lifetime bound has since passed.
      self._commit_successor_interruption(record, source, handed)
      return record
    if owes_observed_record:
      try:
        lease_released = autonomous_owner_lease_is_released(
          record.owner_lease_path,
          expected_device=record.owner_lease_device,
          expected_inode=record.owner_lease_inode,
        )
      except AutonomousOwnerLeaseUnreadable as exc:
        lease_released = False
        record.error = _REHYDRATION_OWNER_LEASE_UNREADABLE_ERROR
        cause = exc.__cause__
        reason = (
          errno.errorcode.get(cause.errno, "unknown errno")
          if isinstance(cause, OSError) and cause.errno is not None
          else "unknown errno"
        )
        self._warn_once(
          source,
          f"Autonomous run rehydrated interrupted: its owner lease could not be read on this host ({reason}): %s",
        )
      except (AutonomousOwnerLeaseAbsent, AutonomousOwnerLeaseReplaced):
        lease_released = False
        record.error = _REHYDRATION_OWNER_LEASE_ABSENT_ERROR
        self._warn_once(
          source,
          "Autonomous run rehydrated interrupted: its owner lease is not on this host: %s",
        )
    if lease_released and (record.state != raw_manifest_state or unobserved_rehydrate_rewrite):
      if owes_observed_record:
        self._commit_observed_interruption(record, source)
      else:
        # The child's own terminal events settled the run: the rehydrating
        # owner writes that record, and names itself.
        record.terminal_writer = "owner_rehydrate"
        if not self._write_task_manifest(record):
          record.terminal_writer = None
          record.terminal_manifest_committed = False
          self._warn_once(
            source,
            "Autonomous run rehydrated with its terminal events settled, but its terminal record was not written, so its receipt reads missing: %s",
          )
    return record

  def _commit_successor_interruption(
    self, record: AutonomousTask, source: _RunRowSource, handed: HandedEpochFacts,
  ) -> None:
    """Write an earlier epoch's interrupted record on the handed write fence."""
    record.terminal_writer = "successor"
    record.terminal_writer_epoch = handed.writer_epoch
    record.terminal_basis = "fenced_by_epoch"
    record.predecessor_bound = handed.predecessor_bound
    record.edge_clock = handed.edge_clock
    record.group_observation = None
    record.terminal_manifest_committed = self._write_task_manifest(record)
    if not record.terminal_manifest_committed:
      record.terminal_writer = None
      record.terminal_writer_epoch = None
      record.terminal_basis = None
      record.predecessor_bound = None
      record.edge_clock = None
      self._warn_once(
        source,
        "Autonomous run rehydrated interrupted under a handed fence, but its terminal record was not written, so its receipt reads missing: %s",
      )

  def _commit_observed_interruption(self, record: AutonomousTask, source: _RunRowSource) -> None:
    """Write an interrupted run's terminal record, only on an observation.

    The run's lease is released: its sentinel no longer holds it on this host.
    That does not say its process group is gone, so the owner observes it
    (``_observe_recorded_group``: the recorded host boot differs, or a bounded
    probe of the recorded group answers "no such process"). On an observation
    the record is committed, naming this owner as its writer and the
    observation as the basis of the run's facts. With none (the group is alive,
    the probe cannot be made, no group was recorded) nothing is written: the
    run reads interrupted with no terminal record and its row is left as the
    prior owner wrote it, so a later restart observes again.
    """
    observation = self._observe_recorded_group(record)
    if observation is None:
      self._warn_once(
        source,
        "Autonomous run rehydrated interrupted: nothing observed its process group gone, so no terminal record was written: %s",
      )
      return
    record.terminal_writer = "owner_rehydrate"
    record.group_observation = observation
    if self._handed_epoch is not None:
      record.successor_placement = self._handed_epoch.placement
      record.successor_took_over = self._handed_epoch.took_over
      record.predecessor_stopped_generation = self._handed_epoch.predecessor_stopped_generation
    record.terminal_manifest_committed = True
    if not self._write_task_manifest(record):
      record.terminal_writer = None
      record.group_observation = None
      record.terminal_manifest_committed = False

  def rehydrate(self) -> None:
    rehydrate_time = _time_time()
    for stored in self._run_store.rows():
      if stored.task_id in getattr(self, "_spill_start_cleanup_skipped", set()):
        continue
      result = self._task_from_manifest(
        stored.payload,
        source=self._row_source(stored),
        rehydrate_time=rehydrate_time,
      )
      if isinstance(result, DeclinedRun):
        self._declined_runs[result.control_run_id] = result
        continue
      result.launch_ready.set()
      self._tasks[result.task_id] = result


__all__ = [
  "AUTONOMOUS_RUN_STATE_CLASSIFICATION",
  "AUTONOMOUS_TERMINAL_STATES",
  "AutonomousRegistryStateMixin",
  "AutonomousTask",
  "DeclinedRun",
]
