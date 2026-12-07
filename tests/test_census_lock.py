"""The census lock is a room by revision: one revision's tests share it, another revision's wait."""
from __future__ import annotations

import fcntl
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import census_lock


@pytest.fixture(autouse=True)
def private_lock_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(census_lock, "lock_directory", lambda: tmp_path)


def _join(*threads: threading.Thread) -> None:
  for thread in threads:
    thread.join(timeout=60)
    assert not thread.is_alive()


def test_tests_of_one_revision_are_inside_together() -> None:
  # Neither may leave before both are inside: an exclusive lock would break the barrier.
  both_inside = threading.Barrier(2, timeout=30)
  inside: list[str] = []

  def run(name: str) -> None:
    with census_lock.desk_census_exclusive("rev-a"):
      both_inside.wait()
      inside.append(name)

  threads = [threading.Thread(target=run, args=(name,)) for name in ("one", "two")]
  for thread in threads:
    thread.start()
  _join(*threads)
  assert sorted(inside) == ["one", "two"]


def test_a_test_of_another_revision_waits_until_none_of_the_first_is_inside(
  monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
  order: list[str] = []
  first_inside = threading.Event()
  release_first = threading.Event()
  second_polled = threading.Event()
  sleep = time.sleep

  def polled(seconds: float) -> None:
    second_polled.set()  # the second test found the first inside and is waiting
    sleep(0.01)

  monkeypatch.setattr(census_lock.time, "sleep", polled)

  def first() -> None:
    with census_lock.desk_census_exclusive("rev-a"):
      order.append("first in")
      first_inside.set()
      assert release_first.wait(timeout=60)
      order.append("first out")

  def second() -> None:
    assert first_inside.wait(timeout=60)
    with census_lock.desk_census_exclusive("rev-b"):
      order.append("second in")

  threads = [threading.Thread(target=first), threading.Thread(target=second)]
  for thread in threads:
    thread.start()
  assert second_polled.wait(timeout=60)
  assert order == ["first in"]
  release_first.set()
  _join(*threads)
  assert order == ["first in", "first out", "second in"]
  # The first poll said which revision it waits on, once.
  assert capsys.readouterr().err.count("census lock: waiting for revision rev-a to leave") == 1


def test_a_waiting_revision_keeps_further_tests_of_the_revision_it_waits_for_out() -> None:
  # The waiter holds the gate, so the revision it waits on drains instead of being refilled.
  first_inside = threading.Event()
  release_first = threading.Event()
  waiter_polling = threading.Event()
  latecomer_done = threading.Event()
  order: list[str] = []
  real = census_lock._other_revision_holder

  def watching(directory: Path, mine: Path) -> str | None:
    held = real(directory, mine)
    if held:
      waiter_polling.set()
    return held

  def first() -> None:
    with census_lock.desk_census_exclusive("rev-a"):
      first_inside.set()
      assert release_first.wait(timeout=60)

  def waiter() -> None:
    assert first_inside.wait(timeout=60)
    with census_lock.desk_census_exclusive("rev-b"):
      order.append("waiter in")

  def latecomer() -> None:
    assert waiter_polling.wait(timeout=60)
    with census_lock.desk_census_exclusive("rev-a"):
      order.append("latecomer in")
      latecomer_done.set()

  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(census_lock, "_other_revision_holder", watching)
    threads = [threading.Thread(target=target) for target in (first, waiter, latecomer)]
    for thread in threads:
      thread.start()
    assert waiter_polling.wait(timeout=60)
    release_first.set()
    _join(*threads)
  assert order == ["waiter in", "latecomer in"]


def test_a_lock_released_by_its_holder_lets_the_other_revision_in() -> None:
  with census_lock.desk_census_exclusive("rev-a"):
    pass
  with census_lock.desk_census_exclusive("rev-b"):
    pass
  with census_lock.desk_census_exclusive("rev-a"):
    pass


def test_the_revision_key_is_a_stable_short_digest_of_the_two_files_that_decide_a_config() -> None:
  key = census_lock.revision_key()
  assert len(key) == 16 and key == census_lock.revision_key()


_LEGACY_HOLDER = """
import fcntl, sys
handle = open(sys.argv[1], "a")
print("waiting", flush=True)
fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
print("holding", flush=True)
sys.stdin.readline()
"""


def _legacy_holder(directory: Path) -> subprocess.Popen[str]:
  """A checkout from before this helper: it takes the legacy lock exclusively around a test."""
  return subprocess.Popen(
    [sys.executable, "-c", _LEGACY_HOLDER, str(directory / census_lock.LEGACY_LOCK_NAME)],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
  )


def _gate_is_held(directory: Path) -> bool:
  with open(directory / census_lock.GATE_NAME, "a") as gate:
    try:
      fcntl.flock(gate.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      return True
    fcntl.flock(gate.fileno(), fcntl.LOCK_UN)
    return False


def test_a_test_of_a_revision_before_the_helper_is_met_at_the_legacy_lock_old_one_first(
  tmp_path: Path,
) -> None:
  inside = threading.Event()
  old = _legacy_holder(tmp_path)
  assert old.stdout is not None and old.stdin is not None
  try:
    assert old.stdout.readline().strip() == "waiting"
    assert old.stdout.readline().strip() == "holding"

    def new() -> None:
      with census_lock.desk_census_exclusive("rev-new"):
        inside.set()

    thread = threading.Thread(target=new)
    thread.start()
    # The new test holds the gate while it waits on the old one's exclusive lock: it is not inside.
    deadline = time.monotonic() + 60
    while not _gate_is_held(tmp_path):
      assert time.monotonic() < deadline
      time.sleep(0.01)
    assert not inside.is_set()
    old.stdin.write("\n")
    old.stdin.flush()
    assert old.wait(timeout=60) == 0
    _join(thread)
    assert inside.is_set()
  finally:
    if old.poll() is None:
      old.kill()
    old.wait(timeout=30)


def test_a_test_of_a_revision_before_the_helper_waits_for_ours_to_leave_new_one_first(
  tmp_path: Path,
) -> None:
  with census_lock.desk_census_exclusive("rev-new"):
    old = _legacy_holder(tmp_path)
    assert old.stdout is not None and old.stdin is not None
    try:
      assert old.stdout.readline().strip() == "waiting"
      # Ours holds the legacy lock shared, so the old test's exclusive request is queued, not granted: a
      # shared probe still gets in (an old test already holding it exclusively would refuse it), and an
      # exclusive probe cannot.
      with open(tmp_path / census_lock.LEGACY_LOCK_NAME, "a") as probe:
        fcntl.flock(probe.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
        with pytest.raises(BlockingIOError):
          fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
      old.kill()
      raise
  try:
    assert old.stdout.readline().strip() == "holding"
    old.stdin.write("\n")
    old.stdin.flush()
    assert old.wait(timeout=60) == 0
  finally:
    if old.poll() is None:
      old.kill()
    old.wait(timeout=30)


def test_the_revision_is_read_once_so_an_edit_of_the_checkout_does_not_move_the_key(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  loaded = census_lock.REVISION
  edited = tmp_path / "checkout"
  (edited / "deploy" / "user-runtime").mkdir(parents=True)
  for name in ("desk_sync.py", "litestream.yml.tmpl"):
    (edited / "deploy" / "user-runtime" / name).write_text("edited after the session loaded desk_sync")
  monkeypatch.setattr(census_lock, "_REPO", edited)
  assert census_lock.revision_key() != loaded  # the live tree now says something else ...

  with census_lock.desk_census_exclusive():
    held = {path.name for path in tmp_path.glob(f"{census_lock.REVISION_PREFIX}*")}

  # ... and the lock still names the revision the session loaded.
  assert held == {f"{census_lock.REVISION_PREFIX}{loaded}{census_lock.REVISION_SUFFIX}"}
