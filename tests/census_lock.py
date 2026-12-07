"""Machine-wide lock for tests that run desk_sync's replica-writer census, shared by one revision.

The census (`deploy/user-runtime/desk_sync.py` `_ReplicaWriters`) is strict: it reads every
same-uid litestream/desk_sync process on the machine and parses each replicator config with
THIS revision's schema. A replicator another checkout started at a different revision (a config
this revision's parser refuses) is an UNPROVEN writer that refuses a takeover.

Runs of one revision cannot do that to each other: they render the same configs, and every
process a census-bearing test leaves visible is private to that test (a deliberately unreadable or
unidentifiable process is made so by stubbing `psutil` in the test's own worker, never on disk).
So the lock is a room by revision: any number of one revision's tests (the xdist workers of one
gate or one local run, in whichever checkout) are inside together, and a test of another revision
waits, with no timeout and no skip, until none of this revision's is inside. The kernel drops a
holder's lock if it dies.

The revision is the content of `desk_sync.py` and its Litestream template, the two files that
decide what a config looks like and how the census reads it. It is read ONCE, at import: the
`desk_sync` a session loaded is the one its config schema belongs to, whatever is edited in the
checkout while it runs.

Mechanism, over `flock` (a lock per open file description, so two threads of one process are two
holders): a gate file serialises entry; inside the gate a test waits until no other revision's
file can be locked exclusively (nobody of that revision holds it shared), then takes its own
revision's file shared, then the legacy lock shared, and leaves the gate. A waiting revision
holds the gate, so no further test of the revision it waits for can enter: it drains and the
waiter goes in.

The legacy lock is the one revisions before this helper took exclusively around every test
(`hank-desk-census-tests.lock`). Those revisions know nothing of the gate or the revision files, so
this one meets them there: shared against their exclusive, blocking. Shared locks coexist, so
this revision's tests still run together; an older checkout's test waits for a gap (macOS grants a
shared lock while an exclusive request is queued), and an older test already inside holds this
revision's tests out until it leaves.
"""
from __future__ import annotations

import fcntl
import hashlib
import os
import pwd
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

GATE_NAME = "hank-desk-census-gate.lock"
LEGACY_LOCK_NAME = "hank-desk-census-tests.lock"
REVISION_PREFIX = "hank-desk-census-rev-"
REVISION_SUFFIX = ".lock"
POLL_SECONDS = 0.05
_REPO = Path(__file__).resolve().parents[3]
# The account's real home, read from the password database once at import. The package
# conftest gives every test a private $HOME, and a lock under it would exclude nothing;
# $XDG_CACHE_HOME is ignored for the same reason.
_ACCOUNT_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)


def lock_directory() -> Path:
  if sys.platform == "darwin":
    return _ACCOUNT_HOME / "Library" / "Caches" / "hank"
  return _ACCOUNT_HOME / ".cache" / "hank"


def revision_key() -> str:
  """What the census of this checkout reads and writes configs by: the content of its two owners."""
  digest = hashlib.sha256()
  for name in ("desk_sync.py", "litestream.yml.tmpl"):
    digest.update((_REPO / "deploy" / "user-runtime" / name).read_bytes())
  return digest.hexdigest()[:16]


# This session's revision, fixed when the module loads (see the module docstring).
REVISION = revision_key()


def _other_revision_holder(directory: Path, mine: Path) -> str | None:
  """The revision of a test inside, if any is another's: its file cannot be taken exclusively."""
  for path in sorted(directory.glob(f"{REVISION_PREFIX}*{REVISION_SUFFIX}")):
    if path == mine:
      continue
    with open(path, "a") as handle:
      try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
      except BlockingIOError:
        return path.name.removeprefix(REVISION_PREFIX).removesuffix(REVISION_SUFFIX)
      fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
  return None


@contextmanager
def desk_census_exclusive(revision: str | None = None) -> Iterator[None]:
  """Inside, no test of another revision runs a census; tests of this revision may."""
  directory = lock_directory()
  directory.mkdir(parents=True, exist_ok=True)
  mine = directory / f"{REVISION_PREFIX}{revision or REVISION}{REVISION_SUFFIX}"
  with (
    open(directory / GATE_NAME, "a") as gate, open(mine, "a") as held,
    open(directory / LEGACY_LOCK_NAME, "a") as legacy,
  ):
    fcntl.flock(gate.fileno(), fcntl.LOCK_EX)
    try:
      announced = False
      while (other := _other_revision_holder(directory, mine)) is not None:
        if not announced:
          announced = True
          print(f"census lock: waiting for revision {other} to leave", file=sys.stderr, flush=True)
        time.sleep(POLL_SECONDS)
      fcntl.flock(held.fileno(), fcntl.LOCK_SH)
      fcntl.flock(legacy.fileno(), fcntl.LOCK_SH)
    finally:
      fcntl.flock(gate.fileno(), fcntl.LOCK_UN)
    try:
      yield
    finally:
      fcntl.flock(legacy.fileno(), fcntl.LOCK_UN)
      fcntl.flock(held.fileno(), fcntl.LOCK_UN)


@pytest.fixture
def desk_census_lock() -> Iterator[None]:
  with desk_census_exclusive():
    yield
