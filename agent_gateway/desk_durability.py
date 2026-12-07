"""The gateway's side of the hosted desk durability channel (site A of
docs/design/hosted-desk-row-and-files-durability-2026-11-11.md).

On a per-user runtime `deploy/user-runtime/desk_sync.py` owns the replica: it mirrors the
desk's files and runs Litestream for its databases. It serves one Unix socket, named to the
gateway by `DESK_DURABILITY_SOCKET_ENV`, and answers a barrier request only once what was
named is on the replica. A writer that tells the user a save succeeded calls
`require_desk_durable` first; it does not re-implement the confirmation.

Where the variable is absent in an unplaced process (a local or shared-host gateway with no placement
identity) there is no replica: the local disk is the durable store and the call returns at once, having
contacted nothing (design invariant I4). A placed process with no channel (a placement that runs no
replicator) has a replica it cannot ask, and is not a supported state for a save: the call raises
`DeskNotDurable(kind="channel_missing")`.

A reply is durable only when it is a well-formed `status: "ok"` naming the writer epoch.
A timeout, a refusal, a connection failure or a malformed reply raises `DeskNotDurable`.
This module owns the wire and the variable name; `desk_sync` imports both from here.
"""

from __future__ import annotations

import hashlib
import os
import socket
import stat
import tempfile
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

DESK_DURABILITY_SOCKET_ENV = "HANK_DESK_DURABILITY_SOCKET"

# A Unix socket path must fit `sun_path` (104 bytes on macOS, 108 on Linux, both counting the NUL).
SOCKET_PATH_LIMIT = 100
# A barrier's timeout is a floor for a few small files plus the bytes named at a minimum
# upload rate. Both are the A2 default of the design (open question 1: the hosted upload
# rate is not yet measured); a measured rate replaces `DESK_BARRIER_MIN_BYTES_PER_SECOND`.
DESK_BARRIER_BASE_SECONDS = 10.0
DESK_BARRIER_MIN_BYTES_PER_SECOND = 4 * 1024 * 1024
MAX_REPLY_BYTES = 1 << 20

_SHA256 = r"^[0-9a-f]{64}$"


DeskNotDurableKind = Literal["not_confirmed", "channel_missing"]


class DeskNotDurable(RuntimeError):
  """The replica did not confirm the save: the commit may stand, but it is not known durable.

  `kind` says what the caller may offer next. `not_confirmed`: the replica was asked and did not
  confirm (timeout, refusal, a reply that is not `ok`); asking again may succeed. `channel_missing`:
  a placed process has no durability channel, because its placement runs no replicator; no retry or
  rebuild in that process can succeed, and the fault is the placement's.
  """

  def __init__(
    self, reason: str, *, epoch: int | None = None, kind: DeskNotDurableKind = "not_confirmed",
  ) -> None:
    self.reason = reason
    self.epoch = epoch
    self.kind: DeskNotDurableKind = kind
    super().__init__(f"desk not durable: {reason}")


class DeskFile(NamedTuple):
  """A desk file the barrier must hold on the replica, optionally with the sha256 its bytes must have."""

  path: str | os.PathLike[str]
  sha256: str | None = None


class DeskFileRequest(BaseModel):
  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  path: str = Field(min_length=1)
  sha256: str | None = Field(default=None, pattern=_SHA256)


class DeskBarrierRequest(BaseModel):
  """One barrier: the named files, then the named databases; or the whole desk."""

  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  files: list[DeskFileRequest] = []
  databases: list[str] = []
  whole_desk: bool = False
  # The client's budget in seconds: the server bounds its replica wait by it.
  timeout: float = Field(gt=0, allow_inf_nan=False)


class DeskBarrierReply(BaseModel):
  model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

  status: Literal["ok", "refused"]
  epoch: int | None = Field(default=None, ge=1)
  reason: str | None = None
  # Replica key of the database (`research`, `analyst_memory`, `dbs/<desk path>` or, for the
  # parent's own databases, `gateway/<name>`) -> the highest transaction on the replica.
  replicated_txids: dict[str, int] = {}


class DeskDurable(NamedTuple):
  """What a confirmed barrier names: the writer epoch it ran under and each database's replicated txid."""

  epoch: int
  replicated_txids: Mapping[str, int]


def desk_barrier_timeout(byte_count: int) -> float:
  """Seconds a barrier naming `byte_count` bytes may take: the base plus the bytes at the minimum rate."""
  return DESK_BARRIER_BASE_SECONDS + max(0, byte_count) / DESK_BARRIER_MIN_BYTES_PER_SECOND


def sha256_file(path: str | os.PathLike[str]) -> str:
  digest = hashlib.sha256()
  with open(path, "rb") as source:
    for block in iter(lambda: source.read(1 << 20), b""):
      digest.update(block)
  return digest.hexdigest()


def _private_directory(directory: Path) -> Path:
  directory.mkdir(mode=0o700, parents=True, exist_ok=True)
  status = directory.lstat()
  if status.st_uid != os.getuid() or status.st_mode & 0o077 or not stat.S_ISDIR(status.st_mode):
    raise PermissionError(f"desk durability directory {directory} is not private to this user")
  return directory


def desk_durability_socket_path(private_dir: Path) -> Path:
  """The placement's durability socket: in its private directory, outside the mirrored desk.

  A directory whose socket path would exceed `SOCKET_PATH_LIMIT` falls back to a private
  directory under `/tmp`, named by a hash of `private_dir` so a reloaded edge finds the same
  socket. Litestream serves no control socket. Created `0700`.
  """
  direct = private_dir / "durability"
  # The threshold is the longer name Litestream's own socket once had beside this one; it is kept
  # so no placement's socket path moves (A50: `desk.sock` is unchanged).
  if len(os.fsencode(direct / "litestream.sock")) <= SOCKET_PATH_LIMIT:
    return _private_directory(direct) / "desk.sock"
  token = hashlib.sha256(os.fsencode(private_dir.resolve())).hexdigest()[:10]
  root = Path("/tmp") if os.path.isdir("/tmp") else Path(tempfile.gettempdir())
  return _private_directory(_private_directory(root / f"hank-d{os.getuid()}") / token) / "desk.sock"


def _exchange(socket_path: str | os.PathLike[str], request: DeskBarrierRequest, timeout: float) -> DeskDurable:
  deadline = time.monotonic() + timeout
  try:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
      channel.settimeout(timeout)
      channel.connect(os.fspath(socket_path))
      channel.sendall(request.model_dump_json().encode() + b"\n")
      received = bytearray()
      while not received.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          raise TimeoutError("no reply before the deadline")
        channel.settimeout(remaining)
        block = channel.recv(65536)
        if not block:
          break
        received.extend(block)
        if len(received) > MAX_REPLY_BYTES:
          raise DeskNotDurable("reply exceeds the size bound")
  except DeskNotDurable:
    raise
  except (OSError, TimeoutError) as exc:
    raise DeskNotDurable(f"no reply from the desk replica ({type(exc).__name__})") from exc
  if not received.endswith(b"\n"):
    raise DeskNotDurable("reply from the desk replica was cut off")
  try:
    reply = DeskBarrierReply.model_validate_json(bytes(received))
  except ValidationError as exc:
    raise DeskNotDurable("malformed reply from the desk replica") from exc
  if reply.status != "ok":
    raise DeskNotDurable(reply.reason or "refused", epoch=reply.epoch)
  if reply.epoch is None:
    raise DeskNotDurable("reply does not name the writer epoch")
  return DeskDurable(reply.epoch, dict(reply.replicated_txids))


def _entries(files: Iterable[DeskFile | str | os.PathLike[str]]) -> tuple[list[DeskFileRequest], int]:
  entries: list[DeskFileRequest] = []
  size = 0
  for item in files:
    path, digest = item if isinstance(item, DeskFile) else (item, None)
    location = os.fspath(path)
    if not os.path.isabs(location):
      raise ValueError(f"desk file {location!r} must be an absolute path: its size sets the timeout")
    try:
      size += os.stat(location).st_size
    except FileNotFoundError as exc:
      raise DeskNotDurable(f"desk file {location} does not exist") from exc
    entries.append(DeskFileRequest(path=location, sha256=digest))
  return entries, size


def desk_replica_expected(environ: Mapping[str, str] | None = None) -> bool:
  """Whether this process's saves must be confirmed on a desk replica before they are answered.

  True for every placed process, whether or not its durability channel reached it: a writer
  that splits its transaction on this answer then meets `require_desk_durable`'s refusal before
  it commits, instead of committing as if unplaced. False only where the process is unplaced (no
  placement identity), where the local disk is the durable store (I4). The placement's one owner
  (`placed_desk_root`) decides; the channel's presence alone does not.
  """
  source = os.environ if environ is None else environ
  if source.get(DESK_DURABILITY_SOCKET_ENV):
    return True
  from .runtime_placement import placed_desk_root

  return placed_desk_root(source) is not None


def require_desk_durable(
  *,
  files: Iterable[DeskFile | str | os.PathLike[str]] = (),
  database: str | os.PathLike[str] | Iterable[str | os.PathLike[str]] = (),
  environ: Mapping[str, str] | None = None,
) -> DeskDurable | None:
  """Confirm the named desk files, then the named databases, are on the replica; else `DeskNotDurable`.

  `files` are absolute paths under the desk, each optionally a `DeskFile` carrying the sha256 its
  bytes must have. `database` is one path or several; a transaction committed before the call
  is confirmed once the replica holds it (desk_sync reads Litestream's local and replica LTX
  files). Returns `None`, contacting nothing, where
  the process is unplaced (the local disk is the durable store); a placed process with no
  channel published raises `DeskNotDurable`.
  """
  source = os.environ if environ is None else environ
  socket_path = source.get(DESK_DURABILITY_SOCKET_ENV)
  if not socket_path:
    # Unplaced (no placement identity): there is no replica and the local disk is the durable
    # store. A placed process the channel never reached has a replica it cannot ask, so it
    # fails closed. The placement's one owner says which this is.
    from .runtime_placement import placed_desk_root

    if placed_desk_root(source) is not None:
      raise DeskNotDurable(
        "durability channel missing in a placed process: its placement runs no replicator",
        epoch=None, kind="channel_missing",
      )
    return None
  entries, size = _entries(files)
  databases = (
    [os.fspath(database)] if isinstance(database, (str, os.PathLike)) else [os.fspath(item) for item in database]
  )
  if not entries and not databases:
    raise ValueError("require_desk_durable names no file and no database")
  timeout = desk_barrier_timeout(size)
  return _exchange(
    socket_path, DeskBarrierRequest(files=entries, databases=databases, timeout=timeout), timeout,
  )


def flush_desk_durable(socket_path: str | os.PathLike[str], *, desk_bytes: int) -> DeskDurable:
  """The whole-desk barrier: every changed file, then every database. Raises `DeskNotDurable`."""
  timeout = desk_barrier_timeout(desk_bytes)
  return _exchange(socket_path, DeskBarrierRequest(whole_desk=True, timeout=timeout), timeout)


def desk_tree_bytes(root: str | os.PathLike[str]) -> int:
  """Bytes of the regular files under `root`: the most a whole-desk barrier can have to upload."""
  total = 0
  for directory, _names, filenames in os.walk(root):
    for name in filenames:
      try:
        status = os.lstat(os.path.join(directory, name))
      except OSError:
        continue
      if stat.S_ISREG(status.st_mode):
        total += status.st_size
  return total
