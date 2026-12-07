"""The desk marker: which desk a run control root belongs to.

A desk is one person's replicated unit (``users/<storage id>``). Its inode is
not its identity: a restart that copies the desk, a carry to another instance
and a re-placement that restores it from its replica each give the same desk a
new directory. The marker is the identity those moves keep: one small file in
the desk's control root, minted once and copied with every other desk file.

It holds a random 256-bit id and the storage identity it was minted for, and
nothing a move rewrites (no path, host, inode or time). Two desks hold the same
id only when one is a copy of the other, and a copy placed under another
person's storage id is refused by the person the marker names.

``ensure_desk_marker`` is the one creator. It runs when an effect is first
bound to the desk (a completion effect plan, an operator's rebind), never when
a stored effect is applied: a directory that has no marker then is not the
desk the effect recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import secrets
import stat
from typing import Any

from .canonical_json_target_lock import (
  lock_canonical_json_target,
  write_locked_canonical_json_target,
)

DESK_MARKER_NAME = "desk-marker.json"
_DESK_MARKER_FORMAT = 1
_DESK_ID_HEX_CHARS = 64
_MAX_DESK_MARKER_BYTES = 4096


class DeskMarkerError(RuntimeError):
  """A desk marker exists but cannot be trusted as this desk's identity."""


class DeskMarkerPersonMismatch(DeskMarkerError):
  """The desk marker was minted for another person."""


@dataclass(frozen=True, slots=True)
class DeskMarker:
  desk_id: str
  person: str | None

  def __post_init__(self) -> None:
    if (
      type(self.desk_id) is not str
      or len(self.desk_id) != _DESK_ID_HEX_CHARS
      or self.desk_id != self.desk_id.lower()
    ):
      raise ValueError("desk id must be 64 lowercase hex characters")
    try:
      bytes.fromhex(self.desk_id)
    except ValueError as exc:
      raise ValueError(
        "desk id must be 64 lowercase hex characters"
      ) from exc
    if self.person is not None and (
      type(self.person) is not str or not self.person
    ):
      raise ValueError("desk person must be a non-empty string or None")

  def binding(self) -> dict[str, Any]:
    """The two facts an effect records to name this desk."""

    return {"desk_id": self.desk_id, "person": self.person}

  @classmethod
  def from_binding(cls, value: Any) -> "DeskMarker":
    if type(value) is not dict or set(value) != {"desk_id", "person"}:
      raise ValueError("desk binding fields are invalid")
    return cls(desk_id=value["desk_id"], person=value["person"])


def _parse_marker(raw: bytes) -> DeskMarker:
  try:
    value = json.loads(raw.decode("utf-8"))
  except (UnicodeDecodeError, json.JSONDecodeError) as exc:
    raise DeskMarkerError("desk marker is unreadable") from exc
  if (
    type(value) is not dict
    or set(value) != {"schema_version", "desk_id", "person"}
    or type(value["schema_version"]) is not int
    or value["schema_version"] != _DESK_MARKER_FORMAT
  ):
    raise DeskMarkerError("desk marker fields are invalid")
  try:
    return DeskMarker(desk_id=value["desk_id"], person=value["person"])
  except ValueError as exc:
    raise DeskMarkerError(f"desk marker is invalid: {exc}") from exc


def read_desk_marker(control_fd: int) -> DeskMarker | None:
  """The marker of the directory ``control_fd`` holds, or None when it has none.

  Takes no lock and creates nothing, so it is safe against a directory that
  may not be the caller's desk: the marker is only ever replaced whole.
  """

  flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
  flags |= getattr(os, "O_NOFOLLOW", 0)
  try:
    fd = os.open(DESK_MARKER_NAME, flags, dir_fd=control_fd)
  except FileNotFoundError:
    return None
  except OSError as exc:
    raise DeskMarkerError("desk marker cannot be opened") from exc
  try:
    info = os.fstat(fd)
    if (
      not stat.S_ISREG(info.st_mode)
      or info.st_uid != os.geteuid()
      or info.st_nlink != 1
      or stat.S_IMODE(info.st_mode) & 0o022
    ):
      raise DeskMarkerError(
        "desk marker is not a private regular file of the service user"
      )
    chunks: list[bytes] = []
    total = 0
    while True:
      chunk = os.read(fd, _MAX_DESK_MARKER_BYTES + 1 - total)
      if not chunk:
        break
      chunks.append(chunk)
      total += len(chunk)
      if total > _MAX_DESK_MARKER_BYTES:
        raise DeskMarkerError("desk marker exceeds its bounded size")
  finally:
    os.close(fd)
  return _parse_marker(b"".join(chunks))


def _mint_desk_marker(control_fd: int, *, person: str | None) -> DeskMarker:
  with lock_canonical_json_target(
    control_fd,
    DESK_MARKER_NAME,
  ) as locked:
    # Another first use may have minted it while this one waited.
    existing = read_desk_marker(control_fd)
    if existing is not None:
      return existing
    minted = DeskMarker(
      desk_id=secrets.token_hex(_DESK_ID_HEX_CHARS // 2),
      person=person,
    )
    write_locked_canonical_json_target(
      locked,
      {"schema_version": _DESK_MARKER_FORMAT, **minted.binding()},
    )
    if read_desk_marker(control_fd) != minted:
      raise DeskMarkerError("desk marker readback mismatch")
    return minted


def ensure_desk_marker(
  control_fd: int,
  *,
  person: str | None,
) -> DeskMarker:
  """Return this desk's marker for ``person``, minting it when the desk has none.

  Minting is serialised by the marker's own cross-process lock, not by any
  session's writer lease: two sessions of one person hold different leases
  and share this control root. A marker minted for another person refuses.
  """

  marker = read_desk_marker(control_fd)
  if marker is None:
    marker = _mint_desk_marker(control_fd, person=person)
  if marker.person != person:
    raise DeskMarkerPersonMismatch(
      "desk marker was minted for another person"
    )
  return marker


__all__ = [
  "DESK_MARKER_NAME",
  "DeskMarker",
  "DeskMarkerError",
  "DeskMarkerPersonMismatch",
  "ensure_desk_marker",
  "read_desk_marker",
]
