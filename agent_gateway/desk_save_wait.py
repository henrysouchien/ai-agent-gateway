"""Where an acknowledged save waits for the desk replica (site A) before it is answered.

`desk_durability.require_desk_durable` is the wire. This module is the one place that names what
a save waits on and what a tool owner does with a refusal, so the HTTP route layer
(`research.route_durability`) and the runner's tool-result point (`runner_tool_execution`)
neither re-derive the databases nor shape the unconfirmed answer twice.

The databases are what `desk_sync` replicates, named by the one classifier both use
(`desk_databases.desk_databases`): the named stores `research.db` and `analyst_memory.db`, and
every other regular file under the placed desk root whose first 16 bytes are a SQLite header, plus
the gateway databases beside the desk (`placed_desk_gateway_databases`). Sidecars, symlinks,
credential stores and names the Litestream config cannot represent are not databases. Only files
that exist are named. A file that cannot be read is never taken as "not a database": the save is
answered unconfirmed instead. An unplaced process contacts nothing (design invariant I4).

Which tools wait is the embedding application's answer, read from its policy module as
`tool_save_waits_for_replica(tool_name)`; a gateway with no policy waits for no tool.

Native producers use `confirm_tool_save_sync` at cell settlement. The native authority
awaits that synchronous settlement in a worker and returns its durability fields beside
the correlation; the producer must carry those fields into its business reply.
"""

from __future__ import annotations

import asyncio
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hank_model_transport.policy_imports import load_server_policy_module

from .desk_databases import desk_databases, desk_files, representable
from .desk_durability import DeskNotDurable, desk_replica_expected, require_desk_durable
from .runtime_placement import placed_desk_gateway_databases, placed_desk_root

UNCONFIRMED = "unconfirmed"


def _existing_regular_file(path: Path) -> bool:
  """Whether `path` is a regular file now; only its absence answers no, any other error is raised."""
  try:
    return stat.S_ISREG(path.lstat().st_mode)
  except FileNotFoundError:
    return False


def _unlistable_directory(exc: OSError) -> None:
  """A desk directory that vanished mid-walk holds nothing to wait on; one that cannot be listed may."""
  if not isinstance(exc, FileNotFoundError):
    raise exc


def desk_save_databases(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
  """Existing databases a save is confirmed on: the desk's own, then its gateway databases.

  Raises `OSError` when a file or directory under the desk cannot be read; `confirm_desk_saves`
  answers that as not confirmed rather than leaving what it holds out of the wait.
  """
  root = placed_desk_root(environ)
  if root is None:
    return ()
  found = {
    path for path in placed_desk_gateway_databases(environ)
    if representable(path) and _existing_regular_file(path)
  }
  if root.is_dir():
    files = desk_files(root, on_unreadable_dir=_unlistable_directory)
    found.update(path for path in desk_databases(root, files) if _existing_regular_file(path))
  return tuple(sorted(found))


def confirm_desk_files(paths: Sequence[Path]) -> str | None:
  """Confirm files under the placed desk, in order; keep writes and return any refusal.

  Local files outside the desk do not need its replica. A desk path escaping through
  a symlink is refused rather than silently omitted. Unplaced processes contact nothing.
  """
  if not paths or not desk_replica_expected():
    return None
  desk = placed_desk_root()
  if desk is None:
    return None
  root = desk.resolve()
  under: list[Path] = []
  for path in paths:
    absolute = path.absolute()
    resolved = path.resolve()
    if resolved.is_relative_to(root):
      under.append(resolved)
    elif absolute.is_relative_to(desk.absolute()):
      return f"desk file {absolute} resolves outside the desk"
  if not under:
    return None
  try:
    require_desk_durable(files=under)
  except DeskNotDurable as exc:
    return exc.reason
  return None


def confirm_desk_saves(environ: Mapping[str, str] | None = None) -> None:
  """Block until the replica holds every commit in the desk's databases; raise `DeskNotDurable` if not.

  Returns at once, contacting nothing, where the process is unplaced.
  """
  source = os.environ if environ is None else environ
  if not desk_replica_expected(source):
    return
  try:
    databases = desk_save_databases(source)
  except OSError as exc:
    raise DeskNotDurable(f"a desk database could not be read ({type(exc).__name__})") from None
  if databases:
    require_desk_durable(database=databases, environ=source)


def tool_save_waits_for_replica(tool_name: str) -> bool:
  """Whether the application's policy says a successful `tool_name` is a save that waits."""
  policy = load_server_policy_module()
  resolver = getattr(policy, "tool_save_waits_for_replica", None)
  return bool(resolver(tool_name)) if resolver is not None else False


def _confirm_tool_save(result: Any) -> tuple[Any, bool]:
  if isinstance(result, Mapping) and result.get("durability") == UNCONFIRMED:
    return result, False
  try:
    confirm_desk_saves()
  except DeskNotDurable as exc:
    marker = {"durability": UNCONFIRMED, "durability_reason": exc.reason}
    return ({**result, **marker} if isinstance(result, dict) else {"result": result, **marker}), True
  return result, False


def confirm_tool_save_sync(tool_name: str, result: Any) -> tuple[Any, bool]:
  """The synchronous save boundary; shares the async boundary's refusal marker."""
  if not desk_replica_expected() or not tool_save_waits_for_replica(tool_name):
    return result, False
  return _confirm_tool_save(result)


async def confirm_tool_save(tool_name: str, result: Any) -> tuple[Any, bool]:
  """A successful tool call's result after its save is confirmed on the replica, and whether it changed.

  The caller passes only a success. A tool that does not wait, or an unplaced process, gets
  `result` back untouched (`False`) and nothing is contacted. When the replica does not confirm,
  the commit stands and the result says so (`True`): a dict result gains `durability:
  "unconfirmed"` and `durability_reason`; any other result is wrapped as `{"result": <it>,
  "durability": ..., "durability_reason": ...}`, so the unconfirmed marker is never dropped.
  """
  if not desk_replica_expected() or not tool_save_waits_for_replica(tool_name):
    return result, False
  return await asyncio.to_thread(_confirm_tool_save, result)
