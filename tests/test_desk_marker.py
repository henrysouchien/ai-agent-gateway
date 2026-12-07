from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading

import pytest

from agent_gateway.desk_marker import (
  DESK_MARKER_NAME,
  DeskMarker,
  DeskMarkerError,
  DeskMarkerPersonMismatch,
  ensure_desk_marker,
  read_desk_marker,
)


def _ensure(root: Path, person: str | None) -> DeskMarker:
  fd = os.open(root, os.O_RDONLY)
  try:
    return ensure_desk_marker(fd, person=person)
  finally:
    os.close(fd)


def _read(root: Path) -> DeskMarker | None:
  fd = os.open(root, os.O_RDONLY)
  try:
    return read_desk_marker(fd)
  finally:
    os.close(fd)


def _names(root: Path) -> list[str]:
  return sorted(path.name for path in root.iterdir())


def test_a_desk_without_a_marker_reads_as_none_and_is_left_untouched(
  tmp_path: Path,
) -> None:
  assert _read(tmp_path) is None
  assert _names(tmp_path) == []


def test_the_marker_is_minted_once_and_names_its_person(tmp_path: Path) -> None:
  minted = _ensure(tmp_path, "alice")

  assert minted.person == "alice"
  assert len(minted.desk_id) == 64
  assert _ensure(tmp_path, "alice") == minted
  assert _read(tmp_path) == minted
  marker = tmp_path / DESK_MARKER_NAME
  assert marker.stat().st_mode & 0o777 == 0o600
  # Nothing in it names where the desk is: a move rewrites none of it.
  assert json.loads(marker.read_text(encoding="utf-8")) == {
    "schema_version": 1,
    "desk_id": minted.desk_id,
    "person": "alice",
  }


def test_two_desks_never_mint_the_same_marker(tmp_path: Path) -> None:
  first, second = tmp_path / "first", tmp_path / "second"
  first.mkdir()
  second.mkdir()

  assert _ensure(first, "alice").desk_id != _ensure(second, "alice").desk_id


def test_a_copied_desk_keeps_its_marker(tmp_path: Path) -> None:
  desk = tmp_path / "desk"
  desk.mkdir()
  minted = _ensure(desk, "alice")

  copy = tmp_path / "copy"
  shutil.copytree(desk, copy)

  assert _read(copy) == minted
  assert _ensure(copy, "alice") == minted


@pytest.mark.parametrize("other", ["bob", None])
def test_a_marker_minted_for_another_person_refuses_and_is_kept(
  tmp_path: Path,
  other: str | None,
) -> None:
  minted = _ensure(tmp_path, "alice")
  before = (tmp_path / DESK_MARKER_NAME).read_bytes()

  with pytest.raises(DeskMarkerPersonMismatch):
    _ensure(tmp_path, other)

  assert (tmp_path / DESK_MARKER_NAME).read_bytes() == before
  assert _read(tmp_path) == minted


def test_concurrent_first_uses_mint_one_marker(tmp_path: Path) -> None:
  start = threading.Barrier(8)
  minted: list[DeskMarker] = []
  errors: list[BaseException] = []

  def first_use() -> None:
    try:
      start.wait()
      minted.append(_ensure(tmp_path, "alice"))
    except BaseException as exc:
      errors.append(exc)

  threads = [threading.Thread(target=first_use) for _ in range(8)]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join()

  assert errors == []
  assert len(set(minted)) == 1
  assert _read(tmp_path) == minted[0]


@pytest.mark.parametrize(
  "damage",
  ["not_json", "unknown_field", "short_id", "symlink", "group_writable"],
)
def test_an_untrustworthy_marker_is_refused_and_never_replaced(
  tmp_path: Path,
  damage: str,
) -> None:
  desk = tmp_path / "desk"
  desk.mkdir()
  minted = _ensure(desk, "alice")
  marker = desk / DESK_MARKER_NAME
  valid = {"schema_version": 1, "desk_id": minted.desk_id, "person": "alice"}
  if damage == "not_json":
    marker.write_text("{", encoding="utf-8")
  elif damage == "unknown_field":
    marker.write_text(json.dumps({**valid, "path": str(desk)}), encoding="utf-8")
  elif damage == "short_id":
    marker.write_text(json.dumps({**valid, "desk_id": "ab"}), encoding="utf-8")
  elif damage == "symlink":
    elsewhere = tmp_path / "elsewhere.json"
    marker.rename(elsewhere)
    marker.symlink_to(elsewhere)
  else:
    marker.chmod(0o620)
  before = marker.read_bytes()

  with pytest.raises(DeskMarkerError):
    _read(desk)
  with pytest.raises(DeskMarkerError):
    _ensure(desk, "alice")

  assert marker.read_bytes() == before
