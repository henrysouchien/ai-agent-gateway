from __future__ import annotations

import errno
import hashlib
import hmac
import json
import os
import re
import stat
import threading
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from agent_workflow_contracts.next_call import next_call as build_next_call

from .model_bound_wire import model_bound_result_fits


SPILL_LANE_CODE_EXECUTE = "code_execute"
SPILL_LANE_FILE_TOOLS = "file_tools"
SPILL_LANE_NO_READER = "no_reader"
SPILL_MANIFEST_VERSION = 1
SPILL_READER_PATTERN_RESERVE = 1024
SPILL_READER_TARGET_MAX_CHARS = 48_000
SPILL_READER_TARGET_FRACTION = 0.8
SPILL_ROOT_CONTROL_FILES = frozenset({".lease", ".spill_fresh"})
SPILL_REF_PREFIX = "spill:v1:"
SPILL_READ_DEFAULT_MAX_CHARS = 20_000
SPILL_READ_MAX_CHARS = 40_000
SPILL_READ_DEFAULT_MAX_RESULTS = 10
SPILL_READ_MAX_RESULTS = 20
SPILL_READ_DEFAULT_CONTEXT_CHARS = 120
SPILL_READ_MAX_CONTEXT_CHARS = 500
SPILL_READ_MAX_QUERY_CHARS = 1_024
SPILL_READ_MAX_WIRE_BYTES = 48_000
SPILL_READ_DEFAULT_FILE_MAX_BYTES = 64 * 1024 * 1024
_SPILL_REF_RE = re.compile(
  r"^spill:v1:([A-Za-z0-9][A-Za-z0-9._-]{0,254}):([0-9a-f]{64})$"
)


TOOL_RESULT_READ_TOOL_DEF: dict[str, Any] = {
  "name": "tool_result_read",
  "title": "Read full tool result",
  "description": (
    "Read or search the full content behind an opaque spill_ref from a truncated "
    "tool result. Reads cover this job's outputs, its read custody, and handles "
    "explicitly passed to it within the same tenant; filesystem paths are not "
    "accepted. Omit query to read a bounded character page. Provide query for a bounded literal search."
  ),
  "input_schema": {
    "type": "object",
    "properties": {
      "spill_ref": {"type": "string"},
      "member_ref": {
        "type": "string",
        "description": "Optional member_ref from spill_summary; defaults to the referenced root member.",
      },
      "offset": {"type": "integer", "minimum": 0, "default": 0},
      "max_chars": {
        "type": "integer",
        "minimum": 1,
        "default": SPILL_READ_DEFAULT_MAX_CHARS,
        "description": f"Page size; values above {SPILL_READ_MAX_CHARS} are served at {SPILL_READ_MAX_CHARS}.",
      },
      "query": {
        "type": "string",
        "minLength": 1,
        "maxLength": SPILL_READ_MAX_QUERY_CHARS,
        "description": "Optional case-sensitive literal search text.",
      },
      "max_results": {
        "type": "integer",
        "minimum": 1,
        "default": SPILL_READ_DEFAULT_MAX_RESULTS,
        "description": f"Values above {SPILL_READ_MAX_RESULTS} are served at {SPILL_READ_MAX_RESULTS}.",
      },
      "context_chars": {
        "type": "integer",
        "minimum": 0,
        "default": SPILL_READ_DEFAULT_CONTEXT_CHARS,
        "description": (
          f"Characters around each match; values above {SPILL_READ_MAX_CONTEXT_CHARS} "
          f"are served at {SPILL_READ_MAX_CONTEXT_CHARS}."
        ),
      },
    },
    "required": ["spill_ref"],
    "additionalProperties": False,
  },
}


class SpillError(RuntimeError):
  pass


class SpillLimitExceeded(SpillError):
  pass


class SpillPublicationUnsupported(SpillError):
  pass


class SpillReadError(SpillError):
  code = "spill_unavailable"
  error_type: str | None = None


class SpillReadInvalidInput(SpillReadError):
  code = "invalid_input"
  error_type = "bad_input"


class SpillReadAccessDenied(SpillReadError):
  code = "spill_access_denied"
  error_type = "integrity_refusal"


class SpillReadUnavailable(SpillReadError):
  code = "spill_unavailable"
  error_type = "bad_input"


class SpillReadOperationalFailure(SpillReadUnavailable):
  """Owner I/O, integrity, or reader-limit fault on an admitted spill read."""

  error_type = "operational_failure"


@dataclass(frozen=True)
class SpillCapabilities:
  code_execute: bool = False
  file_read: bool = False
  file_grep: bool = False
  spill_read: bool = False

  @property
  def lane(self) -> str:
    if self.code_execute:
      return SPILL_LANE_CODE_EXECUTE
    if self.file_read or self.file_grep:
      return SPILL_LANE_FILE_TOOLS
    return SPILL_LANE_NO_READER


class SpillBudget:
  """A thread-safe, lazily rehydrated byte budget shared by one run tree."""

  def __init__(self, max_bytes: int | None = None) -> None:
    self.max_bytes = max_bytes if max_bytes is None else max(0, int(max_bytes))
    self.used_bytes = 0
    self._initialized_key: tuple[str, str] | None = None
    self._lock = threading.RLock()

  def reserve(self, root: Path, lane: str, amount: int) -> bool:
    if amount < 0:
      raise ValueError("spill reservation must be non-negative")
    with self._lock:
      self._ensure_initialized(root, lane)
      if self.max_bytes is not None and self.used_bytes + amount > self.max_bytes:
        return False
      self.used_bytes += amount
      return True

  def rollback(self, amount: int) -> None:
    if amount <= 0:
      return
    with self._lock:
      self.used_bytes = max(0, self.used_bytes - amount)

  def _ensure_initialized(self, root: Path, lane: str) -> None:
    key = (str(root), lane)
    if self._initialized_key == key:
      return
    if self._initialized_key is not None and self._initialized_key != key:
      raise SpillError("one SpillBudget cannot span multiple spill roots or lanes")
    self.used_bytes = _scan_existing_spill_bytes(root, lane)
    self._initialized_key = key


@dataclass
class SpillSink:
  root_provider: Callable[[], str]
  capabilities: SpillCapabilities = field(default_factory=SpillCapabilities)
  budget: SpillBudget = field(default_factory=SpillBudget)
  max_file_bytes: int | None = None
  after_commit: Callable[[], None] | None = None
  # A job-scoped sink's parent job sink; ``None`` at the tree root.
  job_parent: "SpillSink | None" = None

  def __call__(self) -> str:
    return self.root_provider()

  @property
  def lane(self) -> str:
    return self.capabilities.lane

  def tree_root(self) -> "SpillSink":
    sink = self
    while sink.job_parent is not None:
      sink = sink.job_parent
    return sink


# Each job's spills live under its parent's root at ``jobs/<job digest>``, so
# a root directory holds exactly the spills of its job and its descendants.
SPILL_JOB_DIRECTORY = "jobs"


class _JobSpillBudget(SpillBudget):
  """A job sink's reservations against its tree root's one budget."""

  def __init__(self, parent: SpillSink) -> None:
    super().__init__(parent.budget.max_bytes)
    self._parent = parent

  def reserve(self, root: Path, lane: str, amount: int) -> bool:
    del root
    return self._parent.budget.reserve(
      _sink_root(self._parent),
      lane,
      amount,
    )

  def rollback(self, amount: int) -> None:
    self._parent.budget.rollback(amount)


def _job_directory_name(job_id: str) -> str:
  return hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:32]


def job_spill_sink(
  parent: SpillSink,
  job_id: str,
  *,
  spill_read: bool | None = None,
) -> SpillSink:
  """Locate one child's spill root; ``_sink_root`` validates (and on publish creates) it.

  ``spill_read`` states whether the child's own admitted surface carries the
  reader; ``None`` inherits the parent's capability.
  """

  if not job_id:
    raise ValueError("job spill sink requires a job id")

  def _root() -> str:
    return str(Path(parent()) / SPILL_JOB_DIRECTORY / _job_directory_name(job_id))

  capabilities = parent.capabilities
  if spill_read is not None and capabilities.spill_read != spill_read:
    capabilities = replace(capabilities, spill_read=spill_read)
  return SpillSink(
    root_provider=_root,
    capabilities=capabilities,
    budget=_JobSpillBudget(parent),
    max_file_bytes=parent.max_file_bytes,
    after_commit=parent.after_commit,
    job_parent=parent,
  )


def _job_roots(root: Path) -> list[Path]:
  """``root`` and every descendant job root below it, never via a symlink."""

  roots = [root]
  index = 0
  while index < len(roots):
    jobs = roots[index] / SPILL_JOB_DIRECTORY
    index += 1
    try:
      if jobs.is_symlink() or not jobs.is_dir():
        continue
      with os.scandir(jobs) as entries:
        for entry in entries:
          if entry.is_dir(follow_symlinks=False):
            roots.append(Path(entry.path))
    except OSError:
      continue
  return roots


def resolve_spill_producer(sink: SpillSink, spill_ref: Any) -> Path | None:
  """The job root under ``sink`` that published ``spill_ref``, if any.

  Membership is content-bound: the pointer file must hash to the ref's
  digest. Searching ``sink``'s own root and its descendants' roots is exactly
  the reader's ``outputs of the job and its descendants`` for spills.
  """

  pointer_ref, pointer_digest = _parse_spill_ref(spill_ref)
  try:
    base = _sink_root(sink)
  except Exception:  # noqa: BLE001 - an absent root holds no spills
    return None
  failures: list[SpillReadOperationalFailure] = []
  for root in _job_roots(base):
    if _spill_pointer_matches(
      root, pointer_ref, pointer_digest, sink=sink, failures=failures,
    ):
      return root
  if failures:
    raise failures[0]
  return None


def _spill_read_file_cap(sink: SpillSink | None) -> int:
  return (sink.max_file_bytes if sink is not None else None) or SPILL_READ_DEFAULT_FILE_MAX_BYTES


def _spill_pointer_matches(
  root: Path,
  pointer_ref: str,
  pointer_digest: str,
  *,
  sink: SpillSink | None,
  failures: list[SpillReadOperationalFailure] | None = None,
) -> bool:
  try:
    data = _read_spill_member_bytes(
      root, pointer_ref, max_bytes=_spill_read_file_cap(sink),
    )
  except SpillReadOperationalFailure as exc:
    if failures is None:
      raise
    failures.append(exc)
    return False
  except SpillReadError:
    return False
  return hmac.compare_digest(hashlib.sha256(data).hexdigest(), pointer_digest)


async def resolve_job_spill_producer(
  sink: SpillSink | None,
  spill_ref: str,
  *,
  durable_log: Any | None,
) -> tuple[Path, ...]:
  """Locate every content-bound publication in the authenticated journal/tree.

  Locations are facts, not read grants. Identical references may name several
  physical publications; admission reads their output/custody projection.
  """

  pointer_ref, pointer_digest = _parse_spill_ref(spill_ref)
  roots: dict[Path, None] = {}
  failures: list[SpillReadOperationalFailure] = []
  if durable_log is not None:
    publications, _ = await durable_log.query(event_types={"tool_call_complete"})
    for item in publications:
      publication = item.event.get("spill_publication")
      if not isinstance(publication, dict) or publication.get("spill_ref") != spill_ref:
        continue
      producer_root = publication.get("producer_root")
      if not isinstance(producer_root, str) or not Path(producer_root).is_absolute():
        continue
      root = Path(producer_root)
      if root not in roots and _spill_pointer_matches(
        root, pointer_ref, pointer_digest, sink=sink, failures=failures,
      ):
        roots[root] = None
  if sink is not None:
    try:
      base = _sink_root(sink.tree_root())
    except Exception:  # noqa: BLE001 - an absent root holds no spills
      base = None
    if base is not None:
      for root in _job_roots(base):
        if root not in roots and _spill_pointer_matches(
          root, pointer_ref, pointer_digest, sink=sink, failures=failures,
        ):
          roots[root] = None
  if not roots and failures:
    raise failures[0]
  return tuple(roots)


async def job_spill_output_handles(
  sink: SpillSink | None,
  spill_ref: str,
  *,
  job_id: str,
  durable_log: Any | None,
) -> frozenset[str]:
  """Project a requested spill's output facts, like ``job_output_handles``.

  The job sink preserves physical own/descendant outputs. Cross-root outputs
  and continuation custody derive from ``job_read_subtree`` in the reader's
  tenant-scoped journal; neither session aliases nor cited refs add outputs.
  Only admission combines these facts with explicitly passed handle grants.
  """
  from .task_registry import job_read_subtree

  _parse_spill_ref(spill_ref)
  outputs: set[str] = set()
  sink_failure: SpillReadOperationalFailure | None = None
  if sink is not None:
    try:
      if resolve_spill_producer(sink, spill_ref) is not None:
        outputs.add(spill_ref)
    except SpillReadOperationalFailure as exc:
      sink_failure = exc
  if durable_log is not None:
    subtree = await job_read_subtree(durable_log, job_id=job_id)
    publications, _ = await durable_log.query(event_types={"tool_call_complete"})
    for item in publications:
      publication = item.event.get("spill_publication")
      if (
        isinstance(publication, dict)
        and publication.get("spill_ref") == spill_ref
        and publication.get("producer_job_id") in subtree
      ):
        outputs.add(spill_ref)
  if not outputs and sink_failure is not None:
    raise sink_failure
  return frozenset(outputs)


@dataclass(frozen=True)
class SpillPublication:
  filename: str
  abspath: str
  spill_ref: str
  lane: str
  payload_kind: str
  member_count: int
  total_chars: int
  largest_members: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class _PreparedMember:
  filename: str
  role: str
  data: bytes

  @property
  def chars(self) -> int:
    return len(self.data.decode("utf-8"))

  def manifest_entry(self) -> dict[str, Any]:
    return {
      "filename": self.filename,
      "role": self.role,
      "bytes": len(self.data),
      "chars": self.chars,
      "sha256": hashlib.sha256(self.data).hexdigest(),
    }


@dataclass(frozen=True)
class _PreparedSet:
  stem: str
  payload_kind: str
  members: tuple[_PreparedMember, ...]
  commit_member: _PreparedMember | None

  @property
  def publish_order(self) -> tuple[_PreparedMember, ...]:
    if self.commit_member is None:
      return self.members
    return (*self.members, self.commit_member)


@dataclass(frozen=True)
class _PublishedMember:
  device: int
  inode: int
  guard_fd: int

  @property
  def identity(self) -> tuple[int, int]:
    return (self.device, self.inode)


def normalize_spill_sink(value: Callable[[], str] | SpillSink | None) -> SpillSink | None:
  if value is None or isinstance(value, SpillSink):
    return value
  if not callable(value):
    raise TypeError("spill provider must be callable")
  return SpillSink(
    root_provider=value,
    capabilities=SpillCapabilities(code_execute=True),
    budget=SpillBudget(max_bytes=None),
    max_file_bytes=None,
  )


def _sink_root(sink: SpillSink, *, create: bool = False) -> Path:
  """``sink``'s root, validating each job boundary; never reached via a symlink.

  A job root is ``<parent root>/jobs/<job digest>``: the parent root, ``jobs``
  and the job directory must each be an existing non-symlink directory. Only
  publication (``create=True``) makes the job directories; a read locates them.
  """

  if sink.job_parent is None:
    return _validated_root(Path(sink()))
  parent_root = _sink_root(sink.job_parent, create=create)
  jobs = parent_root / SPILL_JOB_DIRECTORY
  if create:
    jobs.mkdir(mode=0o700, exist_ok=True)
  root = _validated_root(jobs) / Path(sink()).name
  if create:
    root.mkdir(mode=0o700, exist_ok=True)
  return _validated_root(root)


def write_spill_set(
  *,
  sink: SpillSink,
  tool_name: str,
  tool_use_id: Any,
  content: str,
  model_max_chars: int,
  uuid_factory: Callable[[], Any] | None = None,
) -> SpillPublication:
  uuid_factory = uuid_factory or uuid.uuid4
  root = _sink_root(sink, create=True)
  raw = f"{tool_name}_{tool_use_id or uuid_factory().hex}"
  base_stem = re.sub(r"[^A-Za-z0-9._-]", "_", raw)[:120]

  last_collision: FileExistsError | None = None
  for attempt in range(2):
    stem = base_stem if attempt == 0 else f"{base_stem}_{uuid_factory().hex[:8]}"
    prepared = _prepare_set(
      root=root,
      stem=stem,
      content=content,
      lane=sink.lane,
      model_max_chars=model_max_chars,
    )
    emitted = prepared.publish_order
    if sink.max_file_bytes is not None:
      oversized = next((member for member in emitted if len(member.data) > sink.max_file_bytes), None)
      if oversized is not None:
        raise SpillLimitExceeded(
          f"spill member {oversized.filename} exceeds per-file cap ({len(oversized.data)} > {sink.max_file_bytes})"
        )
    reserved_total = sum(len(member.data) for member in emitted)
    if not sink.budget.reserve(root, sink.lane, reserved_total):
      raise SpillLimitExceeded(
        f"spill run budget exceeded ({sink.budget.used_bytes} + {reserved_total} > {sink.budget.max_bytes})"
      )

    linked: list[tuple[Path, int, _PublishedMember]] = []
    try:
      for member in emitted:
        final_path = _contained_member_path(root, member.filename)
        published = _publish_no_clobber(root, final_path, member.data, uuid_factory=uuid_factory)
        linked.append((final_path, len(member.data), published))
    except FileExistsError as exc:
      retained = _remove_attempt_members(linked)
      sink.budget.rollback(reserved_total - retained)
      last_collision = exc
      if attempt == 0:
        continue
      raise
    except Exception:
      retained = _remove_attempt_members(linked)
      sink.budget.rollback(reserved_total - retained)
      raise

    _release_attempt_guards(linked)
    if sink.after_commit is not None:
      sink.after_commit()
    pointer = prepared.commit_member or prepared.members[0]
    summary_members = sorted(
      (member.manifest_entry() for member in emitted),
      key=lambda item: (-int(item["chars"]), str(item["filename"])),
    )[:3]
    return SpillPublication(
      filename=pointer.filename,
      abspath=str(_contained_member_path(root, pointer.filename)),
      spill_ref=_format_spill_ref(pointer),
      lane=sink.lane,
      payload_kind=prepared.payload_kind,
      member_count=len(emitted),
      total_chars=sum(member.chars for member in emitted),
      largest_members=tuple(
        {
          "member_ref": item["filename"],
          "role": item["role"],
          "chars": item["chars"],
        }
        for item in summary_members
      ),
    )
  if last_collision is not None:
    raise last_collision
  raise FileExistsError(base_stem)


def _format_spill_ref(member: _PreparedMember) -> str:
  return f"{SPILL_REF_PREFIX}{member.filename}:{hashlib.sha256(member.data).hexdigest()}"


def _parse_spill_ref(spill_ref: Any) -> tuple[str, str]:
  if not isinstance(spill_ref, str):
    raise SpillReadInvalidInput("spill_ref must be a string")
  match = _SPILL_REF_RE.fullmatch(spill_ref)
  if match is None:
    raise SpillReadInvalidInput("spill_ref is malformed")
  return match.group(1), match.group(2)


def _read_int(
  value: Any,
  *,
  name: str,
  default: int,
  minimum: int,
) -> int:
  if value is None:
    return default
  if isinstance(value, bool) or not isinstance(value, int):
    raise SpillReadInvalidInput(f"{name} must be an integer")
  if value < minimum:
    raise SpillReadInvalidInput(f"{name} must be >= {minimum}")
  return value


def _bounded_int(
  value: Any,
  *,
  name: str,
  default: int,
  minimum: int,
  maximum: int,
  notes: list[str],
) -> int:
  """Read an integer limit; a value above ``maximum`` is served at it, with a note."""
  read = _read_int(value, name=name, default=default, minimum=minimum)
  if read <= maximum:
    return read
  notes.append(f"{name}={read} exceeds the reader limit; served with {name}={maximum}")
  return maximum


def _read_spill_member_bytes(
  root: Path,
  member_ref: str,
  *,
  max_bytes: int,
) -> bytes:
  if (
    not isinstance(member_ref, str)
    or Path(member_ref).name != member_ref
    or member_ref in {"", ".", ".."}
    or member_ref in SPILL_ROOT_CONTROL_FILES
  ):
    raise SpillReadAccessDenied("spill member is not admitted")

  directory_flags = os.O_RDONLY
  if hasattr(os, "O_DIRECTORY"):
    directory_flags |= os.O_DIRECTORY
  if hasattr(os, "O_NOFOLLOW"):
    directory_flags |= os.O_NOFOLLOW
  member_flags = os.O_RDONLY
  if hasattr(os, "O_NOFOLLOW"):
    member_flags |= os.O_NOFOLLOW
  root_fd: int | None = None
  member_fd: int | None = None
  try:
    root_fd = os.open(root, directory_flags)
    held_root = os.fstat(root_fd)
    visible_root = os.lstat(root)
    if (
      not stat.S_ISDIR(held_root.st_mode)
      or not stat.S_ISDIR(visible_root.st_mode)
      or (held_root.st_dev, held_root.st_ino)
      != (visible_root.st_dev, visible_root.st_ino)
    ):
      raise SpillReadOperationalFailure("spill root identity changed")
    member_fd = os.open(member_ref, member_flags, dir_fd=root_fd)
    held_member = os.fstat(member_fd)
    visible_member = os.stat(
      member_ref,
      dir_fd=root_fd,
      follow_symlinks=False,
    )
    if (
      not stat.S_ISREG(held_member.st_mode)
      or not stat.S_ISREG(visible_member.st_mode)
      or (held_member.st_dev, held_member.st_ino)
      != (visible_member.st_dev, visible_member.st_ino)
    ):
      raise SpillReadAccessDenied("spill member is not a regular published file")
    if held_member.st_size < 0 or held_member.st_size > max_bytes:
      raise SpillReadOperationalFailure("spill member exceeds the reader limit")
    chunks: list[bytes] = []
    remaining = held_member.st_size
    while remaining:
      chunk = os.read(member_fd, min(remaining, 1024 * 1024))
      if not chunk:
        raise SpillReadUnavailable("spill member changed while reading")
      chunks.append(chunk)
      remaining -= len(chunk)
    if os.read(member_fd, 1):
      raise SpillReadUnavailable("spill member changed while reading")
    return b"".join(chunks)
  except SpillReadError:
    raise
  except FileNotFoundError as exc:
    raise SpillReadUnavailable("spill is missing or expired") from exc
  except OSError as exc:
    if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
      raise SpillReadAccessDenied("spill member is not admitted") from exc
    raise SpillReadOperationalFailure("spill is unavailable") from exc
  finally:
    if member_fd is not None:
      os.close(member_fd)
    if root_fd is not None:
      os.close(root_fd)


def _decode_spill_text(data: bytes) -> str:
  try:
    return data.decode("utf-8")
  except UnicodeDecodeError as exc:
    raise SpillReadOperationalFailure("spill member integrity mismatch") from exc


def _loads_member(text: str, what: str) -> Any:
  try:
    return json.loads(text)
  except ValueError as exc:
    raise SpillError(f"{what} is not valid JSON") from exc


def _parse_manifest(data: bytes) -> dict[str, Any]:
  """The one reader of a committed manifest's bytes: UTF-8 JSON object with exact integer version 1."""
  try:
    text = data.decode("utf-8")
  except UnicodeDecodeError as exc:
    raise SpillError("spill manifest is not UTF-8") from exc
  manifest = _loads_member(text, "spill manifest")
  version = manifest.get("schema_version") if isinstance(manifest, dict) else None
  if type(version) is not int or version != SPILL_MANIFEST_VERSION:
    raise SpillError("unsupported spill manifest schema_version")
  return manifest


def _manifest_member_entry(
  manifest_data: bytes,
  *,
  pointer_ref: str,
  requested_member_ref: str,
) -> dict[str, Any] | None:
  if not pointer_ref.endswith(".manifest.json"):
    if requested_member_ref != pointer_ref:
      raise SpillReadAccessDenied("spill member is not admitted by this reference")
    return None
  try:
    manifest = _parse_manifest(manifest_data)
  except SpillError as exc:
    raise SpillReadOperationalFailure(str(exc)) from exc
  if manifest.get("lane") != SPILL_LANE_FILE_TOOLS or not isinstance(manifest.get("members"), list):
    raise SpillReadOperationalFailure("spill manifest integrity mismatch")
  if requested_member_ref == pointer_ref:
    return None
  matches = [
    entry
    for entry in manifest["members"]
    if isinstance(entry, dict)
    and entry.get("filename") == requested_member_ref
  ]
  if len(matches) != 1:
    raise SpillReadAccessDenied("spill member is not admitted by this reference")
  entry = matches[0]
  if (
    not isinstance(entry.get("bytes"), int)
    or not isinstance(entry.get("chars"), int)
    or not isinstance(entry.get("sha256"), str)
    or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
  ):
    raise SpillReadOperationalFailure("spill manifest integrity mismatch")
  return entry


def _spill_read_result_fits(payload: dict[str, Any]) -> bool:
  return model_bound_result_fits(
    payload,
    max_bytes=SPILL_READ_MAX_WIRE_BYTES,
  )


def read_spill_result(
  sink: SpillSink | None,
  *,
  spill_ref: Any,
  member_ref: Any = None,
  offset: Any = None,
  max_chars: Any = None,
  query: Any = None,
  max_results: Any = None,
  context_chars: Any = None,
  producer_root: Path | None = None,
) -> dict[str, Any]:
  """Read a content-bound member at the server-resolved publication root.

  Without ``producer_root``, this is the original sink-only byte reader.
  Journal-resolved reads need no live producer sink or writer lease and use
  the current reader's file cap, or the standard read cap without a sink.
  """

  if producer_root is None and (
    sink is None or not sink.capabilities.spill_read
  ):
    raise SpillReadUnavailable("spill reader is unavailable for this run")
  pointer_ref, pointer_digest = _parse_spill_ref(spill_ref)
  requested_member_ref = pointer_ref if member_ref is None else member_ref
  if not isinstance(requested_member_ref, str):
    raise SpillReadInvalidInput("member_ref must be a string")
  read_offset = _read_int(offset, name="offset", default=0, minimum=0)
  # The page/result/context limits bound this reader's response; a request above
  # one is served at the limit and says so, never refused.
  notes: list[str] = []
  page_chars = _bounded_int(
    max_chars,
    name="max_chars",
    default=SPILL_READ_DEFAULT_MAX_CHARS,
    minimum=1,
    maximum=SPILL_READ_MAX_CHARS,
    notes=notes,
  )
  result_limit = _bounded_int(
    max_results,
    name="max_results",
    default=SPILL_READ_DEFAULT_MAX_RESULTS,
    minimum=1,
    maximum=SPILL_READ_MAX_RESULTS,
    notes=notes,
  )
  search_context = _bounded_int(
    context_chars,
    name="context_chars",
    default=SPILL_READ_DEFAULT_CONTEXT_CHARS,
    minimum=0,
    maximum=SPILL_READ_MAX_CONTEXT_CHARS,
    notes=notes,
  )
  if query is not None and (
    not isinstance(query, str)
    or not query
    or len(query) > SPILL_READ_MAX_QUERY_CHARS
  ):
    raise SpillReadInvalidInput("query must be a non-empty bounded string")
  if query is None and (max_results is not None or context_chars is not None):
    notes.append("max_results and context_chars apply to a query; ignored for this page read")
  if query is not None and max_chars is not None:
    notes.append("max_chars applies to a page read; ignored for this query")

  try:
    if producer_root is not None:
      root = _validated_root(producer_root)
    elif sink is not None:
      root = _sink_root(sink)
    else:
      raise SpillReadUnavailable("spill reader is unavailable for this run")
  except Exception as exc:
    raise SpillReadUnavailable("spill is missing or expired") from exc
  file_cap = _spill_read_file_cap(sink)
  pointer_data = _read_spill_member_bytes(root, pointer_ref, max_bytes=file_cap)
  if not hmac.compare_digest(
    hashlib.sha256(pointer_data).hexdigest(),
    pointer_digest,
  ):
    raise SpillReadUnavailable("spill reference integrity mismatch")
  entry = _manifest_member_entry(
    pointer_data,
    pointer_ref=pointer_ref,
    requested_member_ref=requested_member_ref,
  )
  data = (
    pointer_data
    if requested_member_ref == pointer_ref
    else _read_spill_member_bytes(root, requested_member_ref, max_bytes=file_cap)
  )
  if entry is not None and (
    len(data) != entry["bytes"]
    or not hmac.compare_digest(
      hashlib.sha256(data).hexdigest(),
      entry["sha256"],
    )
  ):
    raise SpillReadOperationalFailure("spill member integrity mismatch")
  text = _decode_spill_text(data)
  if entry is not None and len(text) != entry["chars"]:
    raise SpillReadOperationalFailure("spill member integrity mismatch")
  if read_offset > len(text):
    raise SpillReadInvalidInput("offset exceeds spill member length")

  base = {
    "spill_ref": spill_ref,
    "member_ref": requested_member_ref,
    "offset": read_offset,
    **({"notes": notes} if notes else {}),
  }
  if query is None:
    requested_end = min(len(text), read_offset + page_chars)

    def _page_response(end: int) -> dict[str, Any]:
      return {
        **base,
        "content": text[read_offset:end],
        "next_offset": end if end < len(text) else None,
        "truncated": end < len(text),
      }

    low = read_offset
    high = requested_end
    while low < high:
      candidate_end = (low + high + 1) // 2
      if _spill_read_result_fits(_page_response(candidate_end)):
        low = candidate_end
      else:
        high = candidate_end - 1
    response = _page_response(low)
    if not _spill_read_result_fits(response):
      raise SpillReadOperationalFailure("spill reader response metadata exceeds its limit")
    return response

  matches: list[dict[str, Any]] = []
  cursor = read_offset
  budget_resume_offset: int | None = None
  while len(matches) < result_limit:
    match_offset = text.find(query, cursor)
    if match_offset < 0:
      break
    start = max(0, match_offset - search_context)
    end = min(len(text), match_offset + len(query) + search_context)
    candidate = {
      "match_offset": match_offset,
      "start_offset": start,
      "end_offset": end,
      "content": text[start:end],
    }
    resume_offset = match_offset + max(1, len(query))
    if not _spill_read_result_fits({
      **base,
      "query": query,
      "matches": [*matches, candidate],
      "next_offset": resume_offset,
      "truncated": True,
    }):
      budget_resume_offset = match_offset
      break
    matches.append(candidate)
    cursor = resume_offset
  has_more = (
    budget_resume_offset is not None
    or (len(matches) == result_limit and text.find(query, cursor) >= 0)
  )
  response = {
    **base,
    "query": query,
    "matches": matches,
    "next_offset": (
      budget_resume_offset
      if budget_resume_offset is not None
      else cursor if has_more else None
    ),
    "truncated": has_more,
  }
  if not _spill_read_result_fits(response):
    raise SpillReadOperationalFailure("spill reader response metadata exceeds its limit")
  return response


def make_tool_result_read_handler(
  sink_provider: Callable[[], SpillSink | None],
  *,
  caller: Callable[[], Any],
  journal: Callable[[], Any | None],
) -> Any:
  """Build ``tool_result_read`` for one executing job.

  ``caller`` returns the reading job's admitted context; ``journal`` lazily
  supplies its authenticated durable log. Locations and own/descendant/custody
  outputs are separate facts; shared admission combines those outputs with
  explicit grants before the existing byte/manifest integrity read.
  The result is a ``JobScopedHandler``.
  """

  # admission imports session, which imports this module.
  from .job_caller import JobScope, JobScopedHandler

  return JobScopedHandler(
    lambda scope: _tool_result_read_handler(scope.spill_sink, scope.caller, journal),
    JobScope(caller=caller, spill_sink=sink_provider),
  )


async def _spill_producing_call_lookup(durable_log: Any | None, spill_ref: Any) -> dict[str, Any] | None:
  """The read-only call that returns the input and outcome of the call that published ``spill_ref``'s set.

  Stored spill bytes that are lost, expired or changed cannot be re-read; the
  authenticated journal still names the publishing call, whose recorded input
  lets the model re-run the producing tool with a narrower request. The set
  is identified by its published name (the reference without its digest, which
  a changed pointer no longer matches). ``None`` when the journal holds no
  publication of that set: its producing call is then not identifiable.
  """

  if durable_log is None or not isinstance(spill_ref, str):
    return None
  published_name = spill_ref.rpartition(":")[0]
  publications, _ = await durable_log.query(event_types={"tool_call_complete"})
  for item in publications:
    publication = item.event.get("spill_publication")
    tool_call_id = item.event.get("tool_call_id")
    if (
      isinstance(publication, dict)
      and isinstance(publication.get("spill_ref"), str)
      and publication["spill_ref"].rpartition(":")[0] == published_name
      and isinstance(tool_call_id, str)
    ):
      return build_next_call("session_query", {"tool_call_id": tool_call_id})
  return None


def _tool_result_read_handler(
  sink_provider: Callable[[], SpillSink | None],
  caller: Callable[[], Any],
  journal: Callable[[], Any | None],
) -> Callable[..., Any]:
  from .admission import HandleOwners, HandleRequest, Refusal, admit

  async def _handle(tool_input: dict[str, Any], **_: Any) -> tuple[Any, Any]:
    try:
      sink = sink_provider()
      reader = caller()
      if reader is None or reader.job_id is None:
        raise SpillReadUnavailable("spill reader is unavailable for this run")
      args = dict(tool_input or {})
      spill_ref = args.get("spill_ref")
      if not isinstance(spill_ref, str):
        raise SpillReadInvalidInput("spill_ref must be a string")
      _parse_spill_ref(spill_ref)
      durable_log = journal()
      producers = await resolve_job_spill_producer(
        sink, spill_ref, durable_log=durable_log,
      )
      if not producers:
        raise SpillReadUnavailable("spill is missing or expired")
      admitted = admit(
        HandleRequest(handle=spill_ref, reader_job_id=reader.job_id),
        reader,
        owners=HandleOwners(
          outputs=await job_spill_output_handles(
            sink, spill_ref, job_id=reader.job_id, durable_log=durable_log,
          ),
        ),
      )
      if isinstance(admitted, Refusal):
        return None, {
          "code": admitted.reason,
          "message": admitted.detail,
          "owner": admitted.owner,
        }
      args["producer_root"] = producers[0]
      return read_spill_result(sink, **args), None
    except SpillReadError as exc:
      error: dict[str, Any] = {
        "code": exc.code,
        "message": str(exc),
        "state_unchanged": True,
      }
      if exc.error_type is not None:
        error["type"] = exc.error_type
      if isinstance(exc, SpillReadUnavailable):
        error["next_call"] = await _spill_producing_call_lookup(
          journal(), (tool_input or {}).get("spill_ref"),
        )
      return None, error
    except TypeError:
      return None, {
        "code": "invalid_input",
        "type": "bad_input",
        "message": "tool_result_read received unsupported input fields",
        "state_unchanged": True,
      }

  return _handle


def reconstruct_spill_manifest(manifest_path: str | Path) -> Any:
  """Reconstruct and verify a committed file-tools spill using disk only."""

  path = Path(manifest_path)
  if path.is_symlink() or not _is_regular_file(path):
    raise SpillError("spill manifest must be a regular non-symlink file")
  manifest = _parse_manifest(path.read_bytes())
  if manifest.get("lane") != SPILL_LANE_FILE_TOOLS:
    raise SpillError("spill manifest lane mismatch")
  stem = manifest.get("stem")
  if not isinstance(stem, str) or path.name != f"{stem}.manifest.json":
    raise SpillError("spill manifest stem mismatch")
  payload_kind = manifest.get("payload_kind")
  if payload_kind not in {"json", "text"}:
    raise SpillError("unsupported spill payload kind")
  root = path.parent.resolve()
  member_entries = manifest.get("members")
  if (
    not isinstance(member_entries, list)
    or manifest.get("member_count") != len(member_entries)
  ):
    raise SpillError("spill manifest members missing")
  members: dict[str, dict[str, Any]] = {}
  for entry in member_entries:
    if not isinstance(entry, dict) or not isinstance(entry.get("filename"), str):
      raise SpillError("invalid spill manifest member")
    filename = entry["filename"]
    role = entry.get("role")
    if (
      filename in members
      or not filename.startswith(f"{stem}.")
      or role not in {"index", "sidecar", "chunks", "canonical"}
      or not isinstance(entry.get("bytes"), int)
      or not isinstance(entry.get("chars"), int)
      or not isinstance(entry.get("sha256"), str)
    ):
      raise SpillError("invalid spill manifest member")
    member_path = _contained_member_path(root, filename)
    if member_path.is_symlink() or not _is_regular_file(member_path):
      raise SpillError(f"spill member is not a regular file: {filename}")
    data = member_path.read_bytes()
    if len(data) != entry.get("bytes") or hashlib.sha256(data).hexdigest() != entry.get("sha256"):
      raise SpillError(f"spill member integrity mismatch: {filename}")
    try:
      member_text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
      raise SpillError(f"spill member is not UTF-8: {filename}") from exc
    if len(member_text) != entry.get("chars"):
      raise SpillError(f"spill member character count mismatch: {filename}")
    members[filename] = {**entry, "path": member_path, "data": data, "text": member_text}

  role_counts = {
    role: sum(1 for entry in members.values() if entry.get("role") == role)
    for role in ("index", "sidecar", "chunks", "canonical")
  }
  if payload_kind == "json" and (role_counts["index"] != 1 or role_counts["canonical"] != 0):
    raise SpillError("JSON spill member roles are invalid")
  if payload_kind == "text" and (
    role_counts["canonical"] != 1
    or role_counts["index"] != 0
    or role_counts["sidecar"] != 0
  ):
    raise SpillError("text spill member roles are invalid")

  refs = manifest.get("refs")
  if not isinstance(refs, list):
    raise SpillError("spill manifest refs missing")
  ref_values: dict[str, str] = {}
  referenced_projection_members: set[str] = set()
  for ref in refs:
    if not isinstance(ref, dict):
      raise SpillError("invalid spill ref")
    ref_id = ref.get("ref_id")
    filename = ref.get("member_filename")
    role = ref.get("role")
    if not isinstance(ref_id, str) or not isinstance(filename, str) or filename not in members:
      raise SpillError("spill ref target missing")
    if ref_id in ref_values or role != members[filename].get("role") or not isinstance(ref.get("chars"), int):
      raise SpillError("invalid or duplicate spill ref")
    data = members[filename]["data"]
    if role in {"sidecar", "canonical"}:
      ref_values[ref_id] = data.decode("utf-8")
    elif role == "chunks":
      ref_values[ref_id] = _decode_chunk_records(data.decode("utf-8"), ref_id)
    else:
      raise SpillError(f"unsupported spill ref role: {role}")
    if len(ref_values[ref_id]) != ref.get("chars"):
      raise SpillError(f"spill ref character count mismatch: {ref_id}")
    if role in {"sidecar", "chunks"}:
      referenced_projection_members.add(filename)

  if payload_kind == "text":
    if len(ref_values) != 1 or next(iter(refs), {}).get("role") != "canonical":
      raise SpillError("text spill must contain exactly one ref")
    return next(iter(ref_values.values()))

  expected_projection_members = {
    filename
    for filename, entry in members.items()
    if entry.get("role") in {"sidecar", "chunks"}
  }
  if referenced_projection_members != expected_projection_members:
    raise SpillError("JSON spill projection refs do not match members")

  index_entry = next((entry for entry in members.values() if entry.get("role") == "index"), None)
  if index_entry is None:
    raise SpillError("JSON spill index missing")
  index = _loads_member(index_entry["data"].decode("utf-8"), "spill index")
  counts = {ref_id: 0 for ref_id in ref_values}

  def _restore(value: Any) -> Any:
    if isinstance(value, dict):
      if set(value) == {"$spill_ref"} and value.get("$spill_ref") in ref_values:
        ref_id = str(value["$spill_ref"])
        counts[ref_id] += 1
        return ref_values[ref_id]
      return {key: _restore(item) for key, item in value.items()}
    if isinstance(value, list):
      return [_restore(item) for item in value]
    return value

  restored = _restore(index)
  mismatched = {ref_id: count for ref_id, count in counts.items() if count != 1}
  if mismatched:
    raise SpillError(f"spill ref occurrence mismatch: {mismatched}")
  return restored


def _prepare_set(
  *,
  root: Path,
  stem: str,
  content: str,
  lane: str,
  model_max_chars: int,
) -> _PreparedSet:
  try:
    parsed = json.loads(content)
  except Exception:
    parsed = None
    is_json = False
  else:
    is_json = True

  if lane != SPILL_LANE_FILE_TOOLS:
    if is_json:
      canonical = json.dumps(parsed, indent=1, ensure_ascii=False, default=str).encode("utf-8")
      member = _PreparedMember(f"{stem}.json", "canonical", canonical)
      return _PreparedSet(stem, "json", (member,), None)
    member = _PreparedMember(f"{stem}.txt", "canonical", content.encode("utf-8"))
    return _PreparedSet(stem, "text", (member,), None)

  line_budget = _reader_line_budget(
    _contained_member_path(root, f"{stem}.c99999999.ffffffff.chunks.txt"),
    model_max_chars=model_max_chars,
  )
  if is_json:
    return _prepare_file_tools_json(root, stem, parsed, content, line_budget)
  return _prepare_file_tools_text(root, stem, content, line_budget)


def _prepare_file_tools_json(
  root: Path,
  stem: str,
  parsed: Any,
  original_content: str,
  line_budget: int,
) -> _PreparedSet:
  refs: list[dict[str, Any]] = []
  members: list[_PreparedMember] = []

  def _walk(value: Any, pointer: str, field_name: str) -> Any:
    if isinstance(value, str) and _string_requires_externalization(value, line_budget):
      ordinal = len(refs)
      pointer_hash = hashlib.sha256(pointer.encode("utf-8")).hexdigest()[:8]
      raw_lines = value.splitlines() or [value]
      use_sidecar = "\n" in value or "\r" in value
      use_sidecar = use_sidecar and all(_reader_encoded_line_chars(line) <= line_budget for line in raw_lines)
      if use_sidecar:
        ref_id = f"s{ordinal}-{pointer_hash}"
        lowered = field_name.lower()
        ext = "md" if lowered == "markdown" or lowered.endswith(("_markdown", "_md")) else "txt"
        filename = f"{stem}.s{ordinal}.{pointer_hash}.{ext}"
        role = "sidecar"
        data = value.encode("utf-8")
      else:
        ref_id = f"c{ordinal}-{pointer_hash}"
        filename = f"{stem}.c{ordinal}.{pointer_hash}.chunks.txt"
        role = "chunks"
        data = _encode_chunk_records(value, ref_id, line_budget).encode("utf-8")
      members.append(_PreparedMember(filename, role, data))
      refs.append(
        {
          "ref_id": ref_id,
          "member_filename": filename,
          "role": role,
          "chars": len(value),
          "pointer_value": pointer,
        }
      )
      return {"$spill_ref": ref_id}
    if isinstance(value, dict):
      return {
        key: _walk(item, f"{pointer}/{_json_pointer_escape(str(key))}", str(key))
        for key, item in value.items()
      }
    if isinstance(value, list):
      return [_walk(item, f"{pointer}/{index}", str(index)) for index, item in enumerate(value)]
    return value

  index_value = _walk(parsed, "", "")
  for ref in refs:
    if _count_ref_markers(index_value, str(ref["ref_id"])) != 1:
      raise SpillError(f"ambiguous spill ref marker: {ref['ref_id']}")
  index_text = json.dumps(index_value, indent=1, ensure_ascii=False, default=str)
  _require_reader_lines(index_text, line_budget, role="index")
  index_member = _PreparedMember(f"{stem}.index.json", "index", index_text.encode("utf-8"))
  members.insert(0, index_member)
  manifest_member = _build_manifest_member(
    root=root,
    stem=stem,
    payload_kind="json",
    original_chars=len(original_content),
    members=members,
    refs=refs,
    line_budget=line_budget,
  )
  return _PreparedSet(stem, "json", tuple(members), manifest_member)


def _prepare_file_tools_text(root: Path, stem: str, content: str, line_budget: int) -> _PreparedSet:
  canonical = _PreparedMember(f"{stem}.txt", "canonical", content.encode("utf-8"))
  members = [canonical]
  ref_id = f"r0-{hashlib.sha256(stem.encode('utf-8')).hexdigest()[:8]}"
  any_overlong = any(
    _reader_encoded_line_chars(line) > line_budget
    for line in (content.splitlines() or [content])
  )
  ref_role = "canonical"
  ref_filename = canonical.filename
  if any_overlong:
    chunks = _PreparedMember(
      f"{stem}.c0.{hashlib.sha256(stem.encode('utf-8')).hexdigest()[:8]}.chunks.txt",
      "chunks",
      _encode_chunk_records(content, ref_id, line_budget).encode("utf-8"),
    )
    members.append(chunks)
  refs = [
    {
      "ref_id": ref_id,
      "member_filename": ref_filename,
      "role": ref_role,
      "chars": len(content),
      "pointer_value": "$",
    }
  ]
  manifest_member = _build_manifest_member(
    root=root,
    stem=stem,
    payload_kind="text",
    original_chars=len(content),
    members=members,
    refs=refs,
    line_budget=line_budget,
  )
  return _PreparedSet(stem, "text", tuple(members), manifest_member)


def _build_manifest_member(
  *,
  root: Path,
  stem: str,
  payload_kind: str,
  original_chars: int,
  members: Iterable[_PreparedMember],
  refs: list[dict[str, Any]],
  line_budget: int,
) -> _PreparedMember:
  manifest_refs: list[dict[str, Any]] = []
  for raw_ref in refs:
    pointer = str(raw_ref["pointer_value"])
    ref = {key: value for key, value in raw_ref.items() if key != "pointer_value"}
    ref["pointer"] = pointer
    probe = json.dumps(ref, ensure_ascii=False, default=str)
    if _reader_encoded_line_chars(probe) > line_budget:
      prefix_chars = max(16, min(256, line_budget // 8))
      ref.pop("pointer", None)
      ref["pointer_prefix"] = pointer[:prefix_chars]
      ref["pointer_sha256"] = hashlib.sha256(pointer.encode("utf-8")).hexdigest()
    manifest_refs.append(ref)
  member_entries = [member.manifest_entry() for member in members]
  payload = {
    "schema_version": SPILL_MANIFEST_VERSION,
    "stem": stem,
    "lane": SPILL_LANE_FILE_TOOLS,
    "payload_kind": payload_kind,
    "original_chars": original_chars,
    "member_count": len(member_entries),
    "members": member_entries,
    "refs": manifest_refs,
  }
  text = json.dumps(payload, indent=1, ensure_ascii=False, default=str)
  try:
    _require_reader_lines(text, line_budget, role="manifest")
  except SpillLimitExceeded:
    for ref in manifest_refs:
      pointer = ref.pop("pointer", None)
      if pointer is None:
        continue
      prefix_chars = max(16, min(64, line_budget // 12))
      ref["pointer_prefix"] = str(pointer)[:prefix_chars]
      ref["pointer_sha256"] = hashlib.sha256(str(pointer).encode("utf-8")).hexdigest()
    text = json.dumps(payload, indent=1, ensure_ascii=False, default=str)
    _require_reader_lines(text, line_budget, role="manifest")
  filename = f"{stem}.manifest.json"
  _contained_member_path(root, filename)
  return _PreparedMember(filename, "manifest", text.encode("utf-8"))


def _reader_line_budget(final_path: Path, *, model_max_chars: int) -> int:
  target = min(
    SPILL_READER_TARGET_MAX_CHARS,
    int(max(0, model_max_chars) * SPILL_READER_TARGET_FRACTION),
  )
  path_chars = len(json.dumps(str(final_path), ensure_ascii=True))
  wrapper_overhead = (6 * path_chars) + SPILL_READER_PATTERN_RESERVE + 2_000
  remaining = target - wrapper_overhead
  if remaining < 768:
    raise SpillLimitExceeded("spill reader wrapper overhead exceeds model-safe target")
  return remaining // 3


def _reader_encoded_line_chars(line: str) -> int:
  return len(json.dumps(line, ensure_ascii=True))


def _string_requires_externalization(value: str, line_budget: int) -> bool:
  return len(json.dumps(value, ensure_ascii=True)) + 128 > line_budget


def _require_reader_lines(text: str, line_budget: int, *, role: str) -> None:
  for line in text.splitlines() or [text]:
    if _reader_encoded_line_chars(line) > line_budget:
      raise SpillLimitExceeded(f"{role} contains an overlong reader line")


def _encode_chunk_records(value: str, ref_id: str, line_budget: int) -> str:
  records: list[str] = []
  start = 0
  while start < len(value):
    low = start + 1
    high = len(value)
    best: tuple[int, str] | None = None
    while low <= high:
      end = (low + high) // 2
      segment = value[start:end]
      record = f"@{ref_id} {start}-{end} {json.dumps(segment, ensure_ascii=True)}"
      if _reader_encoded_line_chars(record) <= line_budget:
        best = (end, record)
        low = end + 1
      else:
        high = end - 1
    if best is None:
      raise SpillLimitExceeded("chunk line budget cannot encode one code point")
    end, record = best
    records.append(record)
    start = end
  if not records:
    records.append(f"@{ref_id} 0-0 \"\"")
  return "\n".join(records) + "\n"


def _decode_chunk_records(text: str, expected_ref_id: str) -> str:
  cursor = 0
  segments: list[str] = []
  pattern = re.compile(r"^@(\S+) (\d+)-(\d+) (.+)$")
  for line in text.splitlines():
    match = pattern.fullmatch(line)
    if match is None:
      raise SpillError("invalid spill chunk record")
    ref_id, start_raw, end_raw, literal = match.groups()
    start = int(start_raw)
    end = int(end_raw)
    if ref_id != expected_ref_id or start != cursor or end < start:
      raise SpillError("non-contiguous spill chunk record")
    segment = _loads_member(literal, "spill chunk record")
    if not isinstance(segment, str) or len(segment) != end - start:
      raise SpillError("spill chunk offset mismatch")
    segments.append(segment)
    cursor = end
  return "".join(segments)


def _json_pointer_escape(value: str) -> str:
  return value.replace("~", "~0").replace("/", "~1")


def _count_ref_markers(value: Any, ref_id: str) -> int:
  if isinstance(value, dict):
    own = 1 if set(value) == {"$spill_ref"} and value.get("$spill_ref") == ref_id else 0
    return own + sum(_count_ref_markers(item, ref_id) for item in value.values())
  if isinstance(value, list):
    return sum(_count_ref_markers(item, ref_id) for item in value)
  return 0


def _validated_root(path: Path) -> Path:
  expanded = path.expanduser()
  try:
    if expanded.is_symlink() or not expanded.is_dir():
      raise SpillError("spill root must be an existing non-symlink directory")
    resolved = expanded.resolve(strict=True)
  except OSError as exc:
    raise SpillError(f"spill root unavailable: {expanded}") from exc
  return resolved


def _contained_member_path(root: Path, filename: str) -> Path:
  if Path(filename).name != filename or filename in {"", ".", ".."}:
    raise SpillError("invalid spill member filename")
  path = root / filename
  if path.parent.resolve() != root.resolve():
    raise SpillError("spill member escapes root")
  return path


def _publish_no_clobber(
  root: Path,
  final_path: Path,
  data: bytes,
  *,
  uuid_factory: Callable[[], Any],
) -> _PublishedMember:
  _ = uuid_factory
  temp_path = _contained_member_path(root, f".{final_path.name}.{uuid.uuid4().hex}.tmp")
  flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
  if hasattr(os, "O_NOFOLLOW"):
    flags |= os.O_NOFOLLOW
  fd: int | None = None
  guard_fd: int | None = None
  guard_transferred = False
  linked_final = False
  temp_info: os.stat_result | None = None
  try:
    fd = os.open(temp_path, flags, 0o600)
    with os.fdopen(fd, "wb", closefd=True) as handle:
      fd = None
      handle.write(data)
      handle.flush()
      os.fsync(handle.fileno())
    temp_info = os.lstat(temp_path)
    if not stat.S_ISREG(temp_info.st_mode):
      raise SpillPublicationUnsupported("spill temp publication member is not a regular file")
    try:
      os.link(temp_path, final_path, follow_symlinks=False)
      linked_final = True
    except OSError as exc:
      if exc.errno in {errno.EPERM, getattr(errno, "EOPNOTSUPP", errno.EPERM)}:
        raise SpillPublicationUnsupported("spill filesystem does not support no-clobber hard-link publication") from exc
      raise
    guard_flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
      guard_flags |= os.O_NOFOLLOW
    guard_fd = os.open(temp_path, guard_flags)
    guard_info = os.fstat(guard_fd)
    if (guard_info.st_dev, guard_info.st_ino) != (temp_info.st_dev, temp_info.st_ino):
      raise SpillError("spill publication ownership guard changed unexpectedly")
    published = _PublishedMember(
      device=temp_info.st_dev,
      inode=temp_info.st_ino,
      guard_fd=guard_fd,
    )
    guard_transferred = True
    return published
  except Exception:
    if linked_final and temp_info is not None:
      try:
        visible = final_path.lstat()
        if (visible.st_dev, visible.st_ino) == (temp_info.st_dev, temp_info.st_ino):
          final_path.unlink()
      except FileNotFoundError:
        pass
    raise
  finally:
    if fd is not None:
      os.close(fd)
    if guard_fd is not None and not guard_transferred:
      os.close(guard_fd)
    try:
      temp_path.unlink()
    except FileNotFoundError:
      pass


def _release_attempt_guards(linked: list[tuple[Path, int, _PublishedMember]]) -> None:
  for _path, _size, published in linked:
    os.close(published.guard_fd)


def _remove_attempt_members(linked: list[tuple[Path, int, _PublishedMember]]) -> int:
  retained = 0
  for path, size, published in reversed(linked):
    try:
      visible = path.lstat()
      if (visible.st_dev, visible.st_ino) != published.identity:
        continue
      path.unlink()
    except FileNotFoundError:
      pass
    except OSError:
      retained += size
    finally:
      os.close(published.guard_fd)
  return retained


def _scan_existing_spill_bytes(root: Path, lane: str) -> int:
  """Bytes one tree's budget already holds: ``root`` and every job root below.

  Child jobs spill under ``jobs/<digest>`` and reserve against the tree
  root's one budget, so a rehydrated budget counts their retained bytes too.
  """

  if not root.exists():
    return 0
  return sum(_scan_root_spill_bytes(job_root, lane) for job_root in _job_roots(root))


def _scan_root_spill_bytes(root: Path, lane: str) -> int:
  if lane != SPILL_LANE_FILE_TOOLS:
    return _scan_canonical_spill_bytes(root)

  committed: set[str] = set()
  # Anything a manifest CLAIMS, even one we could not fully validate. The
  # reconcile pass never deletes these: an unreadable manifest is a reason to
  # leave bytes alone, not a licence to garbage-collect a live tool result.
  protected: set[str] = set()
  total = 0
  for manifest_path in root.glob("*.manifest.json"):
    if manifest_path.is_symlink() or not _is_regular_file(manifest_path):
      continue
    protected.add(manifest_path.name)
    try:
      claimed = json.loads(manifest_path.read_text(encoding="utf-8"))
      for entry in claimed.get("members") or ():
        name = entry.get("filename") if isinstance(entry, dict) else None
        if isinstance(name, str) and Path(name).name == name:
          protected.add(name)
    except Exception:
      pass
    try:
      payload = json.loads(manifest_path.read_text(encoding="utf-8"))
      entries = payload["members"]
      # Version floor, never equality: an unrecognized (newer or older) manifest
      # must not make its members look uncommitted — the reconcile pass below
      # unlinks anything absent from `committed`, so exact-version matching here
      # silently DELETES every spill written under a different version.
      version = payload.get("schema_version")
      if not isinstance(version, int) or version < 1 or not isinstance(entries, list):
        raise ValueError("invalid manifest")
      names = [entry["filename"] for entry in entries]
      if not all(isinstance(name, str) and Path(name).name == name for name in names):
        raise ValueError("invalid member name")
      paths = [_contained_member_path(root, name) for name in names]
      if not all(_is_regular_file(path) and not path.is_symlink() for path in paths):
        raise ValueError("missing member")
    except Exception:
      continue
    committed.add(manifest_path.name)
    committed.update(names)
    total += manifest_path.stat().st_size + sum(path.stat().st_size for path in paths)

  for path in root.iterdir():
    if (
      path.name in SPILL_ROOT_CONTROL_FILES
      or path.name in committed
      or path.name in protected
      or path.is_dir()
    ):
      continue
    if path.is_symlink() or not _is_regular_file(path):
      continue
    size = path.stat().st_size
    try:
      path.unlink()
    except OSError:
      total += size
  return total


def _scan_canonical_spill_bytes(root: Path) -> int:
  total = 0
  for path in root.iterdir():
    if path.name in SPILL_ROOT_CONTROL_FILES or path.is_dir() or path.is_symlink():
      continue
    if not _is_regular_file(path):
      continue
    if path.name.endswith(".tmp"):
      try:
        path.unlink()
      except OSError:
        total += path.stat().st_size
      continue
    total += path.stat().st_size
  return total


def _is_regular_file(path: Path) -> bool:
  try:
    return stat.S_ISREG(path.lstat().st_mode)
  except OSError:
    return False


__all__ = [
  "SPILL_LANE_CODE_EXECUTE",
  "SPILL_LANE_FILE_TOOLS",
  "SPILL_LANE_NO_READER",
  "SPILL_REF_PREFIX",
  "TOOL_RESULT_READ_TOOL_DEF",
  "SpillBudget",
  "SpillCapabilities",
  "SpillError",
  "SpillLimitExceeded",
  "SpillPublication",
  "SpillPublicationUnsupported",
  "SpillReadAccessDenied",
  "SpillReadError",
  "SpillReadInvalidInput",
  "SpillReadOperationalFailure",
  "SpillReadUnavailable",
  "SpillSink",
  "make_tool_result_read_handler",
  "normalize_spill_sink",
  "read_spill_result",
  "reconstruct_spill_manifest",
  "write_spill_set",
]
