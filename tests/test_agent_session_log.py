# ruff: noqa: E402

import asyncio
import hashlib
import json
import logging
import multiprocessing
import sys
import threading
import time
from io import BufferedRandom
from multiprocessing.synchronize import Event as ProcessEvent
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from agent_gateway import AgentSessionLog, AgentSessionRef, QueryCursor, resolve_agent_session_id
import agent_gateway.agent_session_log as session_log_module
import agent_gateway.agent_session_log_records as session_log_records
from agent_gateway.agent_session_log import agent_session_logical_path_for_jsonl, slugify


def test_terminal_pair_rolls_back_a_failed_fsync_before_retry(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
  import os

  log = AgentSessionLog(tmp_path / "terminal-pair.jsonl")
  first = log.append_sync({"type": "attach", "role": "writer"})
  before = log.path.read_bytes()
  inode = log.path.stat().st_ino
  fsync = os.fsync
  failed = False

  def fail_pair_fsync(fd: int) -> None:
    nonlocal failed
    info = os.fstat(fd)
    if info.st_ino == inode and info.st_size > len(before) and not failed:
      failed = True
      raise OSError("terminal pair fsync failed")
    fsync(fd)

  monkeypatch.setattr(os, "fsync", fail_pair_fsync)
  with pytest.raises(OSError, match="terminal pair fsync failed"):
    log.append_terminal_pair_sync(
      {"type": "session_recap", "failures": []},
      {"type": "detach", "reason": "completed"},
    )
  assert log.path.read_bytes() == before
  entries, _ = _run(log.query(order="asc"))
  assert [entry.seq for entry in entries] == [first.seq]
  recap, detach = log.append_terminal_pair_sync(
    {"type": "session_recap", "failures": [{"detail": "actual failure"}]},
    {"type": "detach", "reason": "error"},
  )
  assert (recap.seq, detach.seq) == (first.seq + 1, first.seq + 2)
  entries, _ = _run(log.query(order="asc"))
  assert [entry.event for entry in entries[1:]] == [recap.event, detach.event]


def test_terminal_pair_does_not_overwrite_a_line_longer_than_the_reverse_scan_chunk(
  tmp_path: Path,
) -> None:
  # The seq scan reads the active handle backwards in 64KiB chunks and
  # returns as soon as it parses the last line. When that line is longer
  # than one chunk, the handle is left inside it. The pair must still
  # append at the end captured before the scan.
  log = AgentSessionLog(tmp_path / "long-tail.jsonl")
  log.append_sync({"type": "attach", "runner_id": "parent"})
  text = "A" * (session_log_records._REVERSE_SCAN_CHUNK_SIZE + 4096)
  captured = log.append_sync({
    "type": "skill_result_captured",
    "text": text,
  })
  assert len(log.path.read_bytes().splitlines()[-1]) > (
    session_log_records._REVERSE_SCAN_CHUNK_SIZE
  )

  recap, detach = log.append_terminal_pair_sync(
    {"type": "session_recap", "session_id": "sess", "text": "recap"},
    {"type": "detach", "reason": "completed"},
  )

  rows = _load_jsonl(log.path)
  assert [row["seq"] for row in rows] == [
    1,
    captured.seq,
    recap.seq,
    detach.seq,
  ]
  assert rows[1]["event"]["text"] == text
  assert [row["event"]["type"] for row in rows[2:]] == [
    "session_recap",
    "detach",
  ]
  strict_entries, _ = _run(log.query_current_strict(order="asc"))
  assert [entry.seq for entry in strict_entries] == [
    1,
    captured.seq,
    recap.seq,
    detach.seq,
  ]
  assert log.latest_seq_current_strict_sync() == detach.seq


class _MisplacedWriteHandle:
  """The writable active handle with every write parked inside old bytes.

  The pre-fix terminal pair wrote where its reverse scan had left the
  handle, one chunk short of the end.
  """

  def __init__(self, inner: BufferedRandom) -> None:
    self._inner = inner

  def write(self, data: bytes) -> int:
    self._inner.seek(max(0, self._inner.tell() - 70_000))
    return self._inner.write(data)

  def __getattr__(self, name: str) -> object:
    return getattr(self._inner, name)

  def __enter__(self) -> "_MisplacedWriteHandle":
    return self

  def __exit__(self, *_exc: object) -> None:
    self._inner.close()


def _arm_growth_interference(
  monkeypatch: pytest.MonkeyPatch,
  log: AgentSessionLog,
  interference: str,
) -> None:
  import os

  if interference == "misplaced_write":
    open_active = log._open_active_file

    def open_misplaced(**kwargs: bool):
      opened = open_active(**kwargs)
      if opened is None or not kwargs.get("writable"):
        return opened
      handle, info, created = opened
      return _MisplacedWriteHandle(handle), info, created

    monkeypatch.setattr(log, "_open_active_file", open_misplaced)
    return
  inode = log.path.stat().st_ino
  fsync = os.fsync
  disturbed = False

  def disturb_then_fsync(fd: int) -> None:
    nonlocal disturbed
    info = os.fstat(fd)
    if info.st_ino == inode and not disturbed:
      disturbed = True
      if interference == "unlocked_writer_appends":
        with log.path.open("ab") as other:
          other.write(b"{}\n")
      else:
        os.ftruncate(fd, info.st_size - 1)
    fsync(fd)

  monkeypatch.setattr(os, "fsync", disturb_then_fsync)


def _append_once(log: AgentSessionLog, append: str) -> None:
  if append == "append_sync":
    log.append_sync({"type": "assistant_message", "text": "next"})
    return
  log.append_terminal_pair_sync(
    {"type": "session_recap", "text": "recap"},
    {"type": "detach", "reason": "completed"},
  )


def _log_with_a_long_last_line(tmp_path: Path) -> AgentSessionLog:
  log = AgentSessionLog(tmp_path / "growth.jsonl")
  log.append_sync({"type": "attach", "runner_id": "run-1"})
  log.append_sync({
    "type": "skill_result_captured",
    "text": "A" * (session_log_records._REVERSE_SCAN_CHUNK_SIZE + 4096),
  })
  return log


def test_append_growth_failure_rolls_back_only_a_verified_exact_tail(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  log = _log_with_a_long_last_line(tmp_path)
  before = log.path.read_bytes()

  def reject_growth(*_args: object, **_kwargs: object) -> None:
    raise session_log_module.AgentSessionLogCurrentIntegrityError("growth rejected")

  monkeypatch.setattr(log, "_require_exact_append_growth", reject_growth)
  with pytest.raises(session_log_module.AgentSessionLogCurrentIntegrityError):
    _append_once(log, "append_sync")
  assert log.path.read_bytes() == before


def test_exact_tail_rollback_keeps_bytes_another_writer_put_before_this_append(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  # An unlocked writer appends between this append's size capture and its write: this append's
  # bytes still end the file, so only they are rolled back, and the other writer's bytes stay.
  log = session_log_module.AgentSessionLog(tmp_path / "interleaved.jsonl")
  log.append_sync({"type": "attach"})
  before = log.path.read_bytes()
  encode = log._encode_entry

  def insert_before_own_write(entry: session_log_module.LogEntry) -> bytes:
    payload = encode(entry)
    with log.path.open("ab") as handle:
      handle.write(b"foreign\n")
    return payload

  monkeypatch.setattr(log, "_encode_entry", insert_before_own_write)
  with pytest.raises(session_log_module.AgentSessionLogCurrentIntegrityError):
    log.append_sync({"type": "assistant_message", "text": "new"})
  assert log.path.read_bytes() == before + b"foreign\n"


@pytest.mark.parametrize("append", ("append_sync", "terminal_pair"))
@pytest.mark.parametrize(
  "interference",
  ("misplaced_write", "unlocked_writer_appends", "file_shrinks"),
)
def test_append_fails_closed_unless_the_file_grew_by_exactly_the_bytes_written(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  append: str,
  interference: str,
) -> None:
  log = _log_with_a_long_last_line(tmp_path)
  before = log.path.read_bytes()
  encoded: list[bytes] = []
  encode_entry = log._encode_entry

  def capture_entry(entry: session_log_module.LogEntry) -> bytes:
    payload = encode_entry(entry)
    encoded.append(payload)
    return payload

  monkeypatch.setattr(log, "_encode_entry", capture_entry)
  _arm_growth_interference(monkeypatch, log, interference)

  with pytest.raises(
    session_log_module.AgentSessionLogCurrentIntegrityError,
  ) as raised:
    _append_once(log, append)
  if append == "append_sync" and interference != "misplaced_write":
    if interference == "unlocked_writer_appends":
      assert log.path.read_bytes() == before + encoded[0] + b"{}\n"
      assert "IS durable" in str(raised.value)
      assert "do not retry" in str(raised.value)
    else:
      assert log.path.read_bytes() == before + encoded[0][:-1]
      assert "incomplete or changed" in str(raised.value)
    assert "file left unchanged" in str(raised.value)


@pytest.mark.parametrize(
  "interference",
  ("unlocked_writer_appends", "file_shrinks"),
)
def test_terminal_pair_growth_mismatch_rolls_back_both_lines_before_retry(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  interference: str,
) -> None:
  log = _log_with_a_long_last_line(tmp_path)
  before = log.path.read_bytes()
  _arm_growth_interference(monkeypatch, log, interference)

  with pytest.raises(
    session_log_module.AgentSessionLogCurrentIntegrityError,
    match="grew the active file by",
  ):
    _append_once(log, "terminal_pair")
  assert log.path.read_bytes() == before

  recap, detach = log.append_terminal_pair_sync(
    {"type": "session_recap", "text": "retry"},
    {"type": "detach", "reason": "completed"},
  )
  assert (recap.seq, detach.seq) == (3, 4)
  assert log.latest_seq_current_strict_sync() == detach.seq


def _record(seq: int, **event: object) -> bytes:
  return session_log_records._encode_entry(
    session_log_records.LogEntry(
      seq=seq,
      timestamp=float(seq),
      event={"type": "assistant_message", **event},
    )
  )


def _spliced_torn_line(seq: int) -> bytes:
  """Record ``seq`` cut mid-JSON with record ``seq + 1`` spliced in whole."""

  return _record(seq, text="A" * 400)[:200] + _record(seq + 1)


def _log_with_one_torn_mid_file_line(
  tmp_path: Path,
) -> tuple[AgentSessionLog, bytes, int]:
  log = AgentSessionLog(tmp_path / "torn-mid-file.jsonl")
  log.append_sync({"type": "attach", "runner_id": "run-1"})
  log.append_sync({"type": "assistant_message", "runner_id": "run-1"})
  offset = log.path.stat().st_size
  torn = _spliced_torn_line(3)
  with log.path.open("ab") as handle:
    handle.write(torn + _record(5))
  return log, torn, offset


def test_strict_scan_quarantines_one_torn_mid_file_line_and_terminal_pairs_still_append(
  tmp_path: Path,
) -> None:
  log, torn, offset = _log_with_one_torn_mid_file_line(tmp_path)
  assert log.latest_seq_current_strict_sync() == 5

  recap, detach = log.append_terminal_pair_sync(
    {"type": "session_recap", "failures": []},
    {"type": "detach", "reason": "completed"},
  )

  assert (recap.seq, detach.seq) == (6, 7)
  strict_entries, _ = _run(log.query_current_strict(order="asc"))
  assert [entry.seq for entry in strict_entries] == [1, 2, 5, 6, 7]
  assert log.latest_seq_current_strict_sync() == detach.seq
  (finding,) = log.quarantined_lines
  assert finding.path == log.path
  assert (finding.offset, finding.length) == (offset, len(torn))
  assert finding.sha256 == hashlib.sha256(torn).hexdigest()
  assert (finding.after_seq, finding.before_seq) == (2, 5)
  assert finding.reason
  assert log.path.read_bytes()[offset:offset + len(torn)] == torn


@pytest.mark.parametrize("second", ("adjacent", "after_a_valid_line"))
def test_strict_scan_rejects_a_second_torn_line(
  tmp_path: Path,
  second: str,
) -> None:
  active = tmp_path / "second-torn.jsonl"
  log = AgentSessionLog(active)
  first = _record(1) + _record(2) + _spliced_torn_line(3)
  tail = (
    _spliced_torn_line(5) + _record(7)
    if second == "adjacent"
    else _record(5) + _spliced_torn_line(6) + _record(8)
  )
  active.write_bytes(first + tail)

  # Callers report the error by class name; it must stay the public type.
  with pytest.raises(
    session_log_module.AgentSessionLogCurrentIntegrityError
  ) as latest_failure:
    log.latest_seq_current_strict_sync()
  assert latest_failure.type is (
    session_log_module.AgentSessionLogCurrentIntegrityError
  )
  with pytest.raises(
    session_log_module.AgentSessionLogCurrentIntegrityError
  ) as query_failure:
    _run(log.query_current_strict(order="asc"))
  assert query_failure.type is (
    session_log_module.AgentSessionLogCurrentIntegrityError
  )
  assert log.quarantined_lines == ()
  # The writer's own scan is lenient, so the terminal pair is not blocked.
  recap, detach = log.append_terminal_pair_sync(
    {"type": "session_recap", "failures": []},
    {"type": "detach", "reason": "completed"},
  )
  assert detach.seq == recap.seq + 1


@pytest.mark.parametrize(
  "read",
  ("query_sync", "query_async", "latest_sync", "latest_async"),
)
def test_short_torn_line_cannot_hide_a_large_sequence_gap(
  tmp_path: Path,
  read: str,
) -> None:
  log = AgentSessionLog(tmp_path / "short-torn.jsonl")
  log.path.write_bytes(_record(1) + _record(2) + b"garbag\n" + _record(1000))

  with pytest.raises(
    session_log_module.AgentSessionLogCurrentIntegrityError
  ) as failure:
    if read == "query_sync":
      log.query_current_strict_sync()
    elif read == "query_async":
      _run(log.query_current_strict())
    elif read == "latest_sync":
      log.latest_seq_current_strict_sync()
    else:
      _run(log.latest_seq_current_strict())
  assert all(value in str(failure.value) for value in ("2", "1000", "7"))


@pytest.mark.parametrize(
  ("tail_seqs", "accepted"),
  (
    pytest.param((3,), [1, 2, 3], id="advance-by-one"),
    pytest.param((5, 6), [1, 2, 5, 6], id="advance-across-the-torn-sequences"),
    pytest.param((2,), None, id="no-advance"),
    pytest.param((5, 7), None, id="second-gap"),
    pytest.param((5, 5), None, id="duplicate-after-the-bridge"),
  ),
)
def test_quarantine_bridges_only_the_sequences_the_torn_line_carried(
  tmp_path: Path,
  tail_seqs: tuple[int, ...],
  accepted: list[int] | None,
) -> None:
  active = tmp_path / "bridge.jsonl"
  log = AgentSessionLog(active)
  active.write_bytes(
    _record(1)
    + _record(2)
    + _spliced_torn_line(3)
    + b"".join(_record(seq) for seq in tail_seqs)
  )

  if accepted is None:
    with pytest.raises(
      session_log_module.AgentSessionLogCurrentIntegrityError,
      match="sequence order is ambiguous",
    ):
      _run(log.query_current_strict(order="asc"))
    return
  strict_entries, _ = _run(log.query_current_strict(order="asc"))
  assert [entry.seq for entry in strict_entries] == accepted


def test_strict_scan_quarantines_a_torn_final_line_until_the_next_append(
  tmp_path: Path,
) -> None:
  active = tmp_path / "final-torn.jsonl"
  log = AgentSessionLog(active)
  active.write_bytes(_record(1) + _record(2) + _spliced_torn_line(3))

  assert log.latest_seq_current_strict_sync() == 2
  (finding,) = log.quarantined_lines
  assert (finding.after_seq, finding.before_seq) == (2, None)

  appended = log.append_sync({"type": "assistant_message", "text": "next"})
  assert appended.seq == 3
  assert log.latest_seq_current_strict_sync() == 3
  (finding,) = log.quarantined_lines
  assert (finding.after_seq, finding.before_seq) == (2, 3)


_PROCESS_STEP_TIMEOUT_S = 60.0
_LONG_LINE_TEXT = "L" * 178_000
_RECAP_TEXT = "R" * 1_000


def _append_in_two_process_race(
  path: str,
  role: str,
  holds_the_append_mutex: bool,
  waiter_ready: ProcessEvent,
  holder_locked: ProcessEvent,
  waiter_at_flock: ProcessEvent,
) -> None:
  # The holder pauses inside the append mutex, right after acquiring it,
  # until the waiter reports it is about to block on that same mutex. The
  # waiter's append therefore starts only after the holder's has finished.
  import fcntl

  log = AgentSessionLog(Path(path))
  real_flock = fcntl.flock

  def hold_after_acquiring(fd: int, operation: int) -> None:
    real_flock(fd, operation)
    if operation == fcntl.LOCK_EX:
      setattr(fcntl, "flock", real_flock)
      holder_locked.set()
      assert waiter_at_flock.wait(_PROCESS_STEP_TIMEOUT_S)

  def announce_before_blocking(fd: int, operation: int) -> None:
    if operation == fcntl.LOCK_EX:
      waiter_at_flock.set()
    real_flock(fd, operation)

  if holds_the_append_mutex:
    assert waiter_ready.wait(_PROCESS_STEP_TIMEOUT_S)
    setattr(fcntl, "flock", hold_after_acquiring)
  else:
    waiter_ready.set()
    assert holder_locked.wait(_PROCESS_STEP_TIMEOUT_S)
    setattr(fcntl, "flock", announce_before_blocking)
  if role == "long_line":
    log.append_sync({
      "type": "skill_result_captured",
      "runner_id": role,
      "text": _LONG_LINE_TEXT,
    })
  else:
    log.append_terminal_pair_sync(
      {"type": "session_recap", "runner_id": role, "text": _RECAP_TEXT},
      {"type": "detach", "runner_id": role, "reason": "completed"},
    )


@pytest.mark.parametrize("holder", ("long_line", "terminal_pair"))
def test_two_processes_appending_a_178kb_line_never_overwrite_or_splice(
  tmp_path: Path,
  holder: str,
) -> None:
  path = tmp_path / "two-process.jsonl"
  AgentSessionLog(path).append_sync({"type": "attach", "runner_id": "seed"})
  context = multiprocessing.get_context("spawn")
  waiter_ready = context.Event()
  holder_locked = context.Event()
  waiter_at_flock = context.Event()
  waiter = "terminal_pair" if holder == "long_line" else "long_line"
  processes = [
    context.Process(
      target=_append_in_two_process_race,
      args=(
        str(path),
        role,
        holds_the_append_mutex,
        waiter_ready,
        holder_locked,
        waiter_at_flock,
      ),
    )
    for role, holds_the_append_mutex in ((holder, True), (waiter, False))
  ]
  for process in processes:
    process.start()
  for process in processes:
    process.join(2 * _PROCESS_STEP_TIMEOUT_S)
    if process.is_alive():
      process.terminate()
      process.join(10)
  assert [process.exitcode for process in processes] == [0, 0]

  # Whichever process appended last, its successor must scan back past the
  # 178 KB line: run one more terminal pair from a third instance.
  AgentSessionLog(path).append_terminal_pair_sync(
    {"type": "session_recap", "runner_id": "final", "text": _RECAP_TEXT},
    {"type": "detach", "runner_id": "final", "reason": "completed"},
  )

  rows = _load_jsonl(path)
  assert path.read_bytes().count(b"\n") == len(rows)
  assert [row["seq"] for row in rows] == list(range(1, len(rows) + 1))
  assert [row["event"]["runner_id"] for row in rows[1:]] == (
    ["long_line", "terminal_pair", "terminal_pair", "final", "final"]
    if holder == "long_line"
    else ["terminal_pair", "terminal_pair", "long_line", "final", "final"]
  )
  long_row = next(row for row in rows if row["event"]["runner_id"] == "long_line")
  assert long_row["event"]["text"] == _LONG_LINE_TEXT
  assert [row["event"]["type"] for row in rows[1:]].count("session_recap") == 2
  log = AgentSessionLog(path)
  strict_entries, _ = _run(log.query_current_strict(order="asc"))
  assert [entry.seq for entry in strict_entries] == [row["seq"] for row in rows]
  assert log.quarantined_lines == ()


def test_session_rotation_unset_uses_64_mib_default(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  monkeypatch.delenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", raising=False)
  session_log = AgentSessionLog(tmp_path / "default-rotation.jsonl")
  assert session_log._max_active_bytes == 64 * 1024 * 1024


def _run(coro):
  return asyncio.run(coro)


def _load_jsonl(path: Path) -> list[dict]:
  rows: list[dict] = []
  for raw_line in path.read_text(encoding="utf-8").splitlines():
    if raw_line.strip():
      rows.append(json.loads(raw_line))
  return rows


def _build_sample_log(tmp_path: Path) -> tuple[AgentSessionLog, list]:
  log = AgentSessionLog(tmp_path / "sample.jsonl")
  entries = []
  sample_events = [
    {"type": "attach", "runner_id": "run-0", "role": "writer", "client_kind": "cron"},
    {
      "type": "assistant_message",
      "runner_id": "run-1",
      "role": "writer",
      "content_blocks": [{"type": "text", "text": "Alpha briefing"}],
    },
    {
      "type": "tool_call_start",
      "tool_name": "screen_estimate_revisions",
      "tool_call_id": "tc-1",
      "sub_agent_id": "sub-1",
      "runner_id": "run-1",
      "role": "sub_agent",
      "tool_input": {"query": "Alpha ticker scan"},
    },
    {
      "type": "tool_call_complete",
      "tool_name": "screen_estimate_revisions",
      "tool_call_id": "tc-1",
      "sub_agent_id": "sub-1",
      "runner_id": "run-1",
      "role": "sub_agent",
      "result": {"text": "Alpha results"},
    },
    {
      "type": "tool_call_complete",
      "tool_name": "get_news",
      "tool_call_id": "tc-2",
      "sub_agent_id": "sub-2",
      "runner_id": "run-2",
      "role": "writer",
      "error": {"code": "quota", "message": "Quota exceeded"},
      "details": {"text": "quota failure"},
    },
    {
      "type": "summary",
      "runner_id": "run-2",
      "role": "writer",
      "text": "Macro wrap-up for beta",
    },
  ]

  for event in sample_events:
    entries.append(_run(log.append(event)))
    time.sleep(0.01)
  return log, entries


def test_append_sync_is_fsynced_and_immediately_queryable(
  tmp_path: Path,
) -> None:
  log = AgentSessionLog(tmp_path / "terminal-sync.jsonl")

  appended = log.append_sync({
    "type": "skill_result_captured",
    "skill_run_id": "skill-run-sync",
    "outcome": "success",
  })
  entries, _ = _run(log.query(order="asc"))

  assert appended.seq == 1
  assert [entry.seq for entry in entries] == [1]
  assert entries[0].event["type"] == "skill_result_captured"
  assert entries[0].event["skill_run_id"] == "skill-run-sync"
  assert entries[0].event["outcome"] == "success"


def test_cancelled_append_joins_one_durable_write_before_propagating(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def _case() -> None:
    log = AgentSessionLog(tmp_path / "cancelled-append.jsonl")
    append_sync = log._append_sync
    sync_started = threading.Event()
    release_sync = threading.Event()

    def _blocked_append(event: dict) -> object:
      sync_started.set()
      assert release_sync.wait(timeout=2.0)
      return append_sync(event)

    monkeypatch.setattr(log, "_append_sync", _blocked_append)
    append_task = asyncio.create_task(
      log.append({"type": "task_completed", "task_id": "bg_0"})
    )
    assert await asyncio.to_thread(sync_started.wait, 1.0)

    append_task.cancel()
    append_task.cancel()
    await asyncio.sleep(0)
    assert not append_task.done()

    pending = log.pending_append_futures
    assert len(pending) == 1
    assert not pending[0].done()

    release_sync.set()
    with pytest.raises(asyncio.CancelledError):
      await append_task

    assert log.pending_append_futures == ()
    entries, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    assert len(entries) == 1
    assert entries[0].event["task_id"] == "bg_0"
    await asyncio.sleep(0.01)
    replayed, _ = await log.query(
      event_types={"task_completed"},
      order="asc",
    )
    assert [entry.seq for entry in replayed] == [1]

  _run(_case())


def test_agent_session_log_creates_parent_dirs_and_file_from_session_ref(tmp_path: Path) -> None:
  base_dir = tmp_path / "api" / "sessions"
  session_ref = AgentSessionRef(
    user_id="Henry",
    agent_id="Analyst",
    agent_session_id=resolve_agent_session_id("Henry", "Analyst"),
  )

  log = AgentSessionLog(session_ref=session_ref, base_dir=base_dir)

  assert log.path == base_dir / "analyst" / "agentsess_analyst_henry.jsonl"
  assert log.path.parent.is_dir()
  assert log.path.is_file()


def test_agent_session_log_record_helpers_are_parent_aliases() -> None:
  assert session_log_module.AgentSessionRef is session_log_records.AgentSessionRef
  assert session_log_module.LogEntry is session_log_records.LogEntry
  assert session_log_module.QueryCursor is session_log_records.QueryCursor
  assert session_log_module._QuerySpec is session_log_records._QuerySpec
  assert session_log_module._Segment is session_log_records._Segment
  assert session_log_module._SEGMENT_FILE_RE is session_log_records._SEGMENT_FILE_RE
  assert session_log_module._REVERSE_SCAN_CHUNK_SIZE == session_log_records._REVERSE_SCAN_CHUNK_SIZE
  assert session_log_module._MANIFEST_SCHEMA_VERSION == session_log_records._MANIFEST_SCHEMA_VERSION
  assert session_log_module.slugify is session_log_records.slugify
  assert session_log_module.resolve_agent_session_id is session_log_records.resolve_agent_session_id
  assert session_log_module.agent_session_logical_path_for_jsonl is session_log_records.agent_session_logical_path_for_jsonl
  assert session_log_module._atomic_write_sidecar is session_log_records._atomic_write_sidecar


def test_append_assigns_seq_timestamp_and_schema_version(tmp_path: Path) -> None:
  log = AgentSessionLog(tmp_path / "append.jsonl")

  first = _run(log.append({"type": "attach", "runner_id": "run-1"}))
  second = _run(log.append({"type": "assistant_message", "runner_id": "run-2"}))

  assert first.seq == 1
  assert second.seq == 2
  assert first.timestamp > 0
  assert second.timestamp >= first.timestamp
  assert first.event["event_schema_version"] == session_log_records.EVENT_SCHEMA_VERSION
  assert second.event["event_schema_version"] == session_log_records.EVENT_SCHEMA_VERSION
  assert _run(log.latest_seq()) == 2

  iterated = list(_run(_collect_async(log.iter_from(after_seq=1))))
  assert [entry.seq for entry in iterated] == [2]

  rows = _load_jsonl(log.path)
  assert [row["seq"] for row in rows] == [1, 2]
  assert rows[0]["event"]["event_schema_version"] == session_log_records.EVENT_SCHEMA_VERSION
  assert rows[1]["event"]["event_schema_version"] == session_log_records.EVENT_SCHEMA_VERSION


async def _collect_async(iterator):
  return [entry async for entry in iterator]


def test_query_supports_all_filters_and_combined_filters(tmp_path: Path) -> None:
  log, entries = _build_sample_log(tmp_path)

  only_assistant, _ = _run(log.query(event_types={"assistant_message"}))
  assert [entry.seq for entry in only_assistant] == [entries[1].seq]

  by_tool_name, _ = _run(log.query(tool_name="screen_estimate_revisions"))
  assert [entry.seq for entry in by_tool_name] == [entries[2].seq, entries[3].seq]

  by_tool_call_id, _ = _run(log.query(tool_call_id="tc-2"))
  assert [entry.seq for entry in by_tool_call_id] == [entries[4].seq]

  by_sub_agent, _ = _run(log.query(sub_agent_id="sub-1"))
  assert [entry.seq for entry in by_sub_agent] == [entries[2].seq, entries[3].seq]

  by_runner, _ = _run(log.query(runner_id="run-2"))
  assert [entry.seq for entry in by_runner] == [entries[4].seq, entries[5].seq]

  by_role, _ = _run(log.query(role="sub_agent"))
  assert [entry.seq for entry in by_role] == [entries[2].seq, entries[3].seq]

  after_seq_entries, _ = _run(log.query(after_seq=entries[3].seq))
  assert [entry.seq for entry in after_seq_entries] == [entries[3].seq, entries[4].seq, entries[5].seq]

  before_seq_entries, _ = _run(log.query(before_seq=entries[2].seq))
  assert [entry.seq for entry in before_seq_entries] == [entries[0].seq, entries[1].seq, entries[2].seq]

  after_ts_entries, _ = _run(log.query(after_ts=entries[2].timestamp))
  assert [entry.seq for entry in after_ts_entries] == [entries[2].seq, entries[3].seq, entries[4].seq, entries[5].seq]

  before_ts_entries, _ = _run(log.query(before_ts=entries[4].timestamp))
  assert [entry.seq for entry in before_ts_entries] == [
    entries[0].seq,
    entries[1].seq,
    entries[2].seq,
    entries[3].seq,
    entries[4].seq,
  ]

  by_text, _ = _run(log.query(contains_text="quota"))
  assert [entry.seq for entry in by_text] == [entries[4].seq]

  error_only, _ = _run(log.query(has_error=True))
  assert [entry.seq for entry in error_only] == [entries[4].seq]

  no_error, _ = _run(log.query(has_error=False))
  assert [entry.seq for entry in no_error] == [entry.seq for entry in entries if entry.seq != entries[4].seq]

  combined, _ = _run(
    log.query(
      event_types={"tool_call_complete"},
      tool_name="screen_estimate_revisions",
      sub_agent_id="sub-1",
      has_error=False,
    )
  )
  assert [entry.seq for entry in combined] == [entries[3].seq]

  text_and_role, _ = _run(log.query(role="sub_agent", contains_text="alpha"))
  assert [entry.seq for entry in text_and_role] == [entries[2].seq, entries[3].seq]


def test_query_honors_asc_desc_ordering_and_pagination(tmp_path: Path) -> None:
  log, entries = _build_sample_log(tmp_path)

  asc_entries, _ = _run(log.query(order="asc"))
  desc_entries, _ = _run(log.query(order="desc"))

  assert [entry.seq for entry in asc_entries] == [entry.seq for entry in entries]
  assert [entry.seq for entry in desc_entries] == [entry.seq for entry in reversed(entries)]

  first_page, cursor = _run(log.query(order="asc", limit=2))
  assert [entry.seq for entry in first_page] == [entries[0].seq, entries[1].seq]
  assert cursor == QueryCursor(after_seq=entries[1].seq, direction="asc")

  second_page, second_cursor = _run(log.query(order="asc", limit=2, cursor=cursor))
  assert [entry.seq for entry in second_page] == [entries[2].seq, entries[3].seq]
  assert second_cursor == QueryCursor(after_seq=entries[3].seq, direction="asc")

  third_page, third_cursor = _run(log.query(order="asc", limit=2, cursor=second_cursor))
  assert [entry.seq for entry in third_page] == [entries[4].seq, entries[5].seq]
  assert third_cursor is None


def test_desc_query_uses_reverse_scan_and_stops_early(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  log = AgentSessionLog(tmp_path / "reverse.jsonl")
  for idx in range(1200):
    _run(log.append({"type": "assistant_message", "index": idx, "text": f"event-{idx}"}))

  seen_lines = 0
  original_reverse = log._iter_lines_reverse

  def _counting_reverse(*args, **kwargs):
    nonlocal seen_lines
    for item in original_reverse(*args, **kwargs):
      seen_lines += 1
      yield item

  def _unexpected_forward(*_args, **_kwargs):
    raise AssertionError("descending queries should not use the forward scan path")

  monkeypatch.setattr(log, "_iter_lines_reverse", _counting_reverse)
  monkeypatch.setattr(log, "_query_asc_sync", _unexpected_forward)

  entries, _ = _run(log.query(order="desc", limit=1))

  assert len(entries) == 1
  assert entries[0].seq == 1200
  assert entries[0].event["index"] == 1199
  assert seen_lines <= 3


def test_query_past_active_tail_uses_fast_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  path = tmp_path / "large-active.jsonl"
  rows = [
    json.dumps(
      {
        "seq": seq,
        "timestamp": float(seq),
        "event": {"type": "assistant_message", "index": seq},
      },
      separators=(",", ":"),
    )
    for seq in range(1, 5001)
  ]
  path.write_text("\n".join(rows) + "\n", encoding="utf-8")
  log = AgentSessionLog(path)

  parsed_entries = 0
  original_parse_entry = log._parse_entry

  def _counting_parse_entry(raw: bytes, *, is_last_line: bool):
    nonlocal parsed_entries
    parsed_entries += 1
    return original_parse_entry(raw, is_last_line=is_last_line)

  monkeypatch.setattr(log, "_parse_entry", _counting_parse_entry)

  entries, _ = _run(log.query(after_seq=5001, order="asc"))

  assert entries == []
  assert parsed_entries <= 4


def test_active_offset_cache_invalidates_after_external_rotation(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", "1")
  path = tmp_path / "rotated-by-peer.jsonl"
  cached_reader = AgentSessionLog(path)
  rotating_writer = AgentSessionLog(path)

  _run(cached_reader.append({"type": "assistant_message", "text": "first"}))
  first_entries, _ = _run(cached_reader.query(after_seq=1, order="asc"))
  assert [entry.seq for entry in first_entries] == [1]

  _run(rotating_writer.append({"type": "assistant_message", "text": "second"}))
  second_entries, _ = _run(cached_reader.query(after_seq=2, order="asc"))

  assert [entry.seq for entry in second_entries] == [2]


def test_torn_trailing_garbage_is_truncated_on_open(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
  path = tmp_path / "truncated.jsonl"
  valid_row = {
    "seq": 1,
    "timestamp": 123.0,
    "event": {"type": "attach", "runner_id": "run-1", "event_schema_version": 1},
  }
  valid_line = json.dumps(valid_row) + "\n"
  path.write_text(valid_line + '{"seq": 2, "timestamp": 124.0, "event": {"type": "', encoding="utf-8")

  with caplog.at_level(logging.WARNING, logger="agent_gateway.agent_session_log"):
    log = AgentSessionLog(path)

  assert "torn unacknowledged tail bytes" in caplog.text
  assert path.read_text(encoding="utf-8") == valid_line
  entries, _ = _run(log.query(order="asc"))
  assert [entry.seq for entry in entries] == [1]
  strict_entries, _ = _run(log.query_current_strict(order="asc"))
  assert [entry.seq for entry in strict_entries] == [1]
  assert _run(log.latest_seq()) == 1


def test_unterminated_complete_trailing_line_is_adopted_on_open(tmp_path: Path) -> None:
  path = tmp_path / "unterminated.jsonl"
  rows = [
    {"seq": 1, "timestamp": 123.0, "event": {"type": "attach", "event_schema_version": 1}},
    {"seq": 2, "timestamp": 124.0, "event": {"type": "assistant_message", "event_schema_version": 1}},
  ]
  path.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[1]), encoding="utf-8")

  log = AgentSessionLog(path)

  assert path.read_bytes().endswith(b"}\n")
  strict_entries, _ = _run(log.query_current_strict(order="asc"))
  assert [entry.seq for entry in strict_entries] == [1, 2]
  appended = log.append_sync({"type": "assistant_message", "text": "third"})
  assert appended.seq == 3
  assert [row["seq"] for row in _load_jsonl(path)] == [1, 2, 3]


def test_append_after_torn_tail_recovers_without_fossilizing(tmp_path: Path) -> None:
  path = tmp_path / "torn-append.jsonl"
  log = AgentSessionLog(path)
  log.append_sync({"type": "attach", "runner_id": "run-1"})
  with path.open("ab") as handle:
    handle.write(b'{"seq":2,"timestamp":')

  appended = log.append_sync({"type": "assistant_message", "text": "second"})

  assert appended.seq == 2
  strict_entries, _ = _run(log.query_current_strict(order="asc"))
  assert [entry.seq for entry in strict_entries] == [1, 2]
  rows = _load_jsonl(path)
  assert [row["seq"] for row in rows] == [1, 2]


def test_concurrent_appends_remain_well_formed_jsonl(tmp_path: Path) -> None:
  log = AgentSessionLog(tmp_path / "concurrent.jsonl")

  async def _append_many() -> None:
    await asyncio.gather(*(log.append({"type": "assistant_message", "index": idx}) for idx in range(200)))

  _run(_append_many())

  rows = _load_jsonl(log.path)
  assert len(rows) == 200
  assert [row["seq"] for row in rows] == list(range(1, 201))
  assert all(
    row["event"]["event_schema_version"]
    == session_log_records.EVENT_SCHEMA_VERSION
    for row in rows
  )
  assert _run(log.latest_seq()) == 200


def test_rotation_keeps_query_pagination_iter_and_latest_seq(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  monkeypatch.setenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", "1")
  log = AgentSessionLog(tmp_path / "rotating.jsonl")

  for idx in range(5):
    _run(log.append({"type": "assistant_message", "index": idx, "text": f"event-{idx}"}))

  manifest = json.loads(log.manifest_path.read_text(encoding="utf-8"))
  assert manifest["latest_seq"] == 5
  assert len(manifest["segments"]) == 4
  assert [item["first_seq"] for item in manifest["segments"]] == [1, 2, 3, 4]
  assert [item["last_seq"] for item in manifest["segments"]] == [1, 2, 3, 4]
  assert [row["seq"] for row in _load_jsonl(log.path)] == [5]

  asc_entries, _ = _run(log.query(order="asc"))
  desc_entries, _ = _run(log.query(order="desc"))
  assert [entry.seq for entry in asc_entries] == [1, 2, 3, 4, 5]
  assert [entry.seq for entry in desc_entries] == [5, 4, 3, 2, 1]

  desc_page, desc_cursor = _run(log.query(order="desc", limit=2))
  assert [entry.seq for entry in desc_page] == [5, 4]
  assert desc_cursor == QueryCursor(after_seq=4, direction="desc")
  desc_second_page, desc_second_cursor = _run(log.query(order="desc", limit=2, cursor=desc_cursor))
  assert [entry.seq for entry in desc_second_page] == [3, 2]
  assert desc_second_cursor == QueryCursor(after_seq=2, direction="desc")

  first_page, cursor = _run(log.query(order="asc", limit=3))
  assert [entry.seq for entry in first_page] == [1, 2, 3]
  assert cursor == QueryCursor(after_seq=3, direction="asc")
  second_page, second_cursor = _run(log.query(order="asc", limit=3, cursor=cursor))
  assert [entry.seq for entry in second_page] == [4, 5]
  assert second_cursor is None

  filtered, _ = _run(log.query(contains_text="event-3", order="asc"))
  assert [entry.seq for entry in filtered] == [4]
  iterated = list(_run(_collect_async(log.iter_from(after_seq=2))))
  assert [entry.seq for entry in iterated] == [3, 4, 5]
  assert _run(log.latest_seq()) == 5


def test_rotation_writes_v2_active_and_segment_sidecars(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", "1")
  ref = AgentSessionRef(
    user_id="alice",
    agent_id="analyst",
    agent_session_id=resolve_agent_session_id("alice", "analyst"),
  )
  log = AgentSessionLog(session_ref=ref, base_dir=tmp_path / "sessions")

  _run(log.append({"type": "assistant_message", "text": "first"}))
  _run(log.append({"type": "assistant_message", "text": "second"}))

  active_meta = json.loads(log.path.with_suffix(".meta.json").read_text(encoding="utf-8"))
  manifest = json.loads(log.manifest_path.read_text(encoding="utf-8"))
  segment_path = log.segments_dir / manifest["segments"][0]["path"]
  segment_meta = json.loads(segment_path.with_suffix(".meta.json").read_text(encoding="utf-8"))

  assert active_meta["schema_version"] == 2
  assert active_meta["file_role"] == "active"
  assert active_meta["active_generation"] == 1
  assert active_meta["agent_session_id"] == ref.agent_session_id
  assert segment_meta["schema_version"] == 2
  assert segment_meta["file_role"] == "segment"
  assert segment_meta["segment_id"] == manifest["segments"][0]["segment_id"]
  assert segment_meta["first_seq"] == 1
  assert segment_meta["last_seq"] == 1
  assert segment_meta["rotated_from_source_id"] == manifest["segments"][0]["rotated_from_source_id"]
  assert set(segment_meta["rotated_from_file_identity"]) == {"mtime_ns", "size", "st_dev", "st_ino"}
  assert agent_session_logical_path_for_jsonl(log.path) == log.path.resolve()
  assert agent_session_logical_path_for_jsonl(segment_path) == log.path.resolve()

  orphan_segment = log.segments_dir / "orphan.jsonl"
  orphan_segment.write_text("", encoding="utf-8")
  assert agent_session_logical_path_for_jsonl(orphan_segment) is None


def test_repair_rebuilds_missing_manifest_and_segment_sidecar(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", "1")
  ref = AgentSessionRef(
    user_id="alice",
    agent_id="analyst",
    agent_session_id=resolve_agent_session_id("alice", "analyst"),
  )
  log = AgentSessionLog(session_ref=ref, base_dir=tmp_path / "sessions")
  _run(log.append({"type": "assistant_message", "text": "first"}))
  _run(log.append({"type": "assistant_message", "text": "second"}))
  manifest = json.loads(log.manifest_path.read_text(encoding="utf-8"))
  segment_path = log.segments_dir / manifest["segments"][0]["path"]

  log.manifest_path.unlink()
  segment_path.with_suffix(".meta.json").unlink()

  repaired = AgentSessionLog(path=log.path)
  repaired_manifest = json.loads(repaired.manifest_path.read_text(encoding="utf-8"))
  repaired_segment_meta = json.loads(segment_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
  entries, _ = _run(repaired.query(order="asc"))

  assert [entry.seq for entry in entries] == [1, 2]
  assert repaired_manifest["active_generation"] == 1
  assert repaired_manifest["latest_seq"] == 2
  assert repaired_manifest["segments"][0]["segment_id"] == "000000000001-000000000001-g000000"
  assert repaired_segment_meta["schema_version"] == 2
  assert repaired_segment_meta["file_role"] == "segment"
  assert repaired_segment_meta["agent_session_id"] == ref.agent_session_id
  assert repaired_segment_meta["agent_id"] == ref.agent_id
  assert repaired_segment_meta["user_id"] == ref.user_id


def test_repair_rewrites_missing_segment_sidecar_and_recreates_active(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
) -> None:
  monkeypatch.setenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", "1")
  ref = AgentSessionRef(
    user_id="alice",
    agent_id="analyst",
    agent_session_id=resolve_agent_session_id("alice", "analyst"),
  )
  log = AgentSessionLog(session_ref=ref, base_dir=tmp_path / "sessions")
  _run(log.append({"type": "assistant_message", "text": "first"}))
  log._rotate_active_if_needed_locked()
  manifest = json.loads(log.manifest_path.read_text(encoding="utf-8"))
  segment_path = log.segments_dir / manifest["segments"][0]["path"]

  segment_path.with_suffix(".meta.json").unlink()
  log.path.unlink()
  log.path.with_suffix(".meta.json").unlink()

  repaired = AgentSessionLog(path=log.path)
  assert repaired.path.exists()
  assert repaired.path.read_text(encoding="utf-8") == ""
  assert segment_path.with_suffix(".meta.json").exists()
  active_meta = json.loads(repaired.path.with_suffix(".meta.json").read_text(encoding="utf-8"))
  assert active_meta["schema_version"] == 2
  assert active_meta["file_role"] == "active"
  assert active_meta["active_generation"] == 1

  second = _run(repaired.append({"type": "assistant_message", "text": "second"}))
  entries, _ = _run(repaired.query(order="asc"))
  assert second.seq == 2
  assert [entry.seq for entry in entries] == [1, 2]


def test_slugify_normalizes_and_rejects_empty() -> None:
  assert slugify("Henry C.") == "henry_c_"
  assert slugify("Already_OK-123") == "already_ok-123"
  assert slugify("A" * 80) == "a" * 64
  with pytest.raises(ValueError):
    slugify("")


def test_resolve_agent_session_id_uses_canonical_format() -> None:
  assert resolve_agent_session_id("Henry C.", "Analyst") == "agentsess_analyst_henry_c_"
