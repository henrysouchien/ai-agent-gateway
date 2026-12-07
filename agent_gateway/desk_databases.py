"""Which files under a placed desk are SQLite databases: the one classifier.

`desk_sync` replicates what this names, and an acknowledged save (`desk_save_wait`) waits on
the same set, so the two never disagree about what is durable. A file that vanishes between
the walk and its stat or open is skipped; any other error reading a file is raised (or handed
to `on_permission_error`), never taken as "not a database".
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sys
import unicodedata

from hank_model_transport.providers.credential_pool import is_user_credential_store_path

from .runtime_placement import DESK_DATABASES

SQLITE_HEADER = b"SQLite format 3\x00"
SQLITE_SIDECARS = ("-wal", "-shm", "-journal")

# (size, mtime_ns, ctime_ns, inode, is_sqlite): a rewrite that keeps size and mtime still moves ctime or inode.
Classified = tuple[int, int, int, int, bool]

_UNREPRESENTABLE_REPORTED: set[Path] = set()


def desk_files(
  user_root: Path, *, on_unreadable_dir: Callable[[OSError], None] | None = None,
) -> list[Path]:
  """Every regular, non-symlink file under the desk: the one walk a pass makes.

  With `on_unreadable_dir`, a directory that cannot be listed is handed to it (which may raise);
  without, it is passed over, as `Path.rglob` does.
  """
  if on_unreadable_dir is None:
    return [path for path in user_root.rglob("*") if not path.is_symlink() and path.is_file()]
  files: list[Path] = []
  for directory, _names, filenames in user_root.walk(on_error=on_unreadable_dir):
    for name in filenames:
      path = directory / name
      if not path.is_symlink() and path.is_file():
        files.append(path)
  return files


def representable(path: Path) -> bool:
  """Whether the path can be written into the Litestream config: UTF-8 and no control character."""
  name = str(path)
  try:
    name.encode("utf-8")
  except UnicodeEncodeError:
    return False
  return all(unicodedata.category(char) not in ("Cc", "Cs") for char in name)


def desk_databases(
  user_root: Path,
  files: list[Path] | None = None,
  cache: dict[Path, Classified] | None = None,
  unrepresentable: set[Path] | None = None,
  *,
  on_permission_error: Callable[[Path, PermissionError], None] | None = None,
) -> list[Path]:
  """The desk's SQLite databases: the defaults, then every file with a SQLite header.

  `files` is an already-walked `desk_files` list. `cache` maps path to
  (size, mtime_ns, ctime_ns, inode, is_sqlite) and is updated in place: a header
  is read only when a file's stat key changed, and a file shorter than the
  header is never opened. Paths no longer under the desk leave the cache. A
  file that vanishes between the walk and its stat or open is skipped.

  A SQLite file whose name cannot be written into the Litestream config (not UTF-8, or
  a control character) is not a database to replicate: one line per such path names it,
  and `unrepresentable`, when given, is replaced by the set of them so the caller keeps
  them out of the file mirror.
  """
  if files is None:
    files = desk_files(user_root)
  previous = {} if cache is None else cache
  classified: dict[Path, Classified] = {}
  for path in files:
    if (
      path.name.endswith(SQLITE_SIDECARS)
      or is_user_credential_store_path(path.relative_to(user_root).as_posix())
    ):
      continue
    try:
      stat = path.stat()
      key = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
      entry = previous.get(path)
      if entry is None or entry[:4] != key:
        is_sqlite = False
        if stat.st_size >= len(SQLITE_HEADER):
          with path.open("rb") as source:
            is_sqlite = source.read(len(SQLITE_HEADER)) == SQLITE_HEADER
        entry = (*key, is_sqlite)
    except FileNotFoundError:
      continue
    except PermissionError as exc:
      if on_permission_error is None:
        raise
      on_permission_error(path, exc)
      continue
    classified[path] = entry
  previous.clear()
  previous.update(classified)
  databases = [user_root / name for name in DESK_DATABASES]
  skipped: set[Path] = set()
  for path in sorted(classified):
    if not classified[path][4] or path in databases:
      continue
    if representable(path):
      databases.append(path)
      continue
    skipped.add(path)
    if path not in _UNREPRESENTABLE_REPORTED:
      _UNREPRESENTABLE_REPORTED.add(path)
      print(
        f"desk_sync: SQLite database {path!r} cannot be replicated "
        "(name not representable in the Litestream config); rename it",
        file=sys.stderr, flush=True,
      )
  if unrepresentable is not None:
    unrepresentable.clear()
    unrepresentable.update(skipped)
  return databases
