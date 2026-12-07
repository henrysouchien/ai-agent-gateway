"""Run-owner records are rows: the store, the one-time import, and rehydrate from rows.

Every test drives the real ``AutonomousRunStore`` and the real ``AutonomousRegistry``.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from agent_gateway.artifact_paths import AUTONOMOUS_RUNS_DB_ENV, autonomous_run_store_path
from agent_gateway.autonomous_run_store import (
  AutonomousRunStore,
  AutonomousRunStoreError,
  AutonomousRunStoreSchemaError,
  AutonomousRunStoreImportPendingError,
  AutonomousRunStoreAbsentError,
  AutonomousRunStoreUnavailableError,
  ManifestFileImport,
  PlacedRunStoreLocationError,
  StoredCall,
  read_stored_runs,
)
import agent_gateway.autonomous_run_store as store_module
import agent_gateway.autonomous_runner as autonomous_runner_module
from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.autonomous_runner_start import host_boot_id
from agent_gateway.autonomous_runner_state import (
  AutonomousOwnerLeaseAbsent,
  AutonomousOwnerLeaseReplaced,
  autonomous_owner_lease_is_released,
  _REHYDRATION_OWNER_LEASE_ABSENT_ERROR,
  _REHYDRATION_OWNER_LEASE_UNREADABLE_ERROR,
)
from agent_gateway.completion_reads import read_workflow_completion

from .control_plane.manifest_helpers import (
  TASK_MANIFEST_VERSION,
  read_run_manifest,
  run_store,
  write_v6_manifest,
)


def _payload(task_id: str = "bg_0", **overrides: Any) -> dict[str, Any]:
  payload: dict[str, Any] = {
    "manifest_version": TASK_MANIFEST_VERSION,
    "task_id": task_id,
    "control_run_id": f"run-{task_id}",
    "state": "running",
  }
  payload.update(overrides)
  return payload


def _registry(log_dir: Path) -> AutonomousRegistry:
  return AutonomousRegistry(api_dir=log_dir, log_dir=log_dir)


# --- the store ---------------------------------------------------------------


def test_a_new_store_is_a_private_wal_database_at_the_log_dir_path(tmp_path: Path, monkeypatch) -> None:
  monkeypatch.delenv(AUTONOMOUS_RUNS_DB_ENV, raising=False)
  path = autonomous_run_store_path(tmp_path)
  assert path == tmp_path / "autonomous-runs.sqlite3"
  AutonomousRunStore(path)
  assert stat.S_IMODE(path.stat().st_mode) == 0o600
  connection = sqlite3.connect(path)
  try:
    assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
  finally:
    connection.close()


def _placed(tmp_path: Path, **extra: str) -> dict[str, str]:
  return {"HANK_USER_STORAGE_ID": "17", "USER_DATA_DIR": str(tmp_path / "data"), **extra}


def test_a_placed_runtime_keeps_its_run_store_at_exactly_the_registered_path(tmp_path: Path) -> None:
  registered = tmp_path / "data" / "gateway" / "desks" / "17" / "autonomous-runs.sqlite3"
  assert autonomous_run_store_path(
    tmp_path / "logs", environ=_placed(tmp_path, **{AUTONOMOUS_RUNS_DB_ENV: str(registered)}),
  ) == registered


@pytest.mark.parametrize("configured", [
  None,
  "data/gateway/desks/17/other.sqlite3",
  "elsewhere/autonomous-runs.sqlite3",
  "data/gateway/desks/17/../../desks/18/autonomous-runs.sqlite3",
  # The child-writable desk path that held the database before A47 is no longer registered.
  "data/users/17/gateway/autonomous-runs.sqlite3",
])
def test_a_placed_runtime_refuses_a_run_store_off_its_registered_path(tmp_path: Path, configured) -> None:
  extra = {} if configured is None else {AUTONOMOUS_RUNS_DB_ENV: str(tmp_path / configured)}
  with pytest.raises(
    PlacedRunStoreLocationError,
    match="HANK_USER_STORAGE_ID.*HANK_AUTONOMOUS_RUNS_DB_PATH.*the registered path placed_state_path answers",
  ) as refused:
    autonomous_run_store_path(tmp_path / "logs", environ=_placed(tmp_path, **extra))
  # JOBS-BIND-2's N1: the refusal names the registered path, which is no longer a desk path.
  assert "desk path" not in str(refused.value)


def test_a_placed_registry_creates_its_run_store_at_the_registered_path(tmp_path: Path, monkeypatch) -> None:
  registered = tmp_path / "data" / "gateway" / "desks" / "17" / "autonomous-runs.sqlite3"
  for name, value in _placed(tmp_path, **{AUTONOMOUS_RUNS_DB_ENV: str(registered)}).items():
    monkeypatch.setenv(name, value)

  _registry(tmp_path / "logs")

  assert registered.is_file()
  assert not (tmp_path / "logs" / "autonomous-runs.sqlite3").exists()
  assert not (tmp_path / "data" / "users" / "17").exists()


def _litestream_reached_first(path: Path, *, foreign_table: bool = False) -> None:
  """What a replicating Litestream writes into a database file before its owner does (its DDL as read from a replicated store)."""
  path.parent.mkdir(parents=True, exist_ok=True)
  connection = sqlite3.connect(path, isolation_level=None)
  try:
    connection.execute("PRAGMA journal_mode = wal")
    connection.execute("CREATE TABLE IF NOT EXISTS _litestream_seq (id INTEGER PRIMARY KEY, seq INTEGER)")
    connection.execute("CREATE TABLE IF NOT EXISTS _litestream_lock (id INTEGER)")
    connection.execute(
      "INSERT INTO _litestream_seq (id, seq) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET seq = seq + 1"
    )
    if foreign_table:
      connection.execute("CREATE TABLE unrelated (value TEXT)")
  finally:
    connection.close()


def test_a_store_litestream_reached_before_its_schema_is_created_and_works(tmp_path: Path) -> None:
  # desk_sync configures this database before it exists, so Litestream can write its own two
  # tables first; the store refused that file as "schema version 0" and the runtime exited at boot.
  path = tmp_path / "autonomous-runs.sqlite3"
  _litestream_reached_first(path)
  store = AutonomousRunStore(path)
  assert store.insert(_payload("bg_3"))
  assert [row.control_run_id for row in AutonomousRunStore(path).rows()] == ["run-bg_3"]


def test_a_store_holding_litestreams_tables_and_another_table_is_still_refused(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  _litestream_reached_first(path, foreign_table=True)
  with pytest.raises(AutonomousRunStoreSchemaError, match="schema version 0"):
    AutonomousRunStore(path)


def test_a_database_not_in_wal_mode_is_refused(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  AutonomousRunStore(path)
  connection = sqlite3.connect(path)
  try:
    connection.execute("PRAGMA journal_mode = DELETE")
  finally:
    connection.close()
  with pytest.raises(AutonomousRunStoreSchemaError):
    AutonomousRunStore(path)


def test_a_row_whose_payload_is_not_json_is_refused_by_the_stores_own_error(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  assert store.insert(_payload("bg_3"))
  connection = sqlite3.connect(path)
  try:
    connection.execute("PRAGMA ignore_check_constraints = ON")
    connection.execute("UPDATE autonomous_runs SET payload = 'not json'")
    connection.commit()
  finally:
    connection.close()
  with pytest.raises(AutonomousRunStoreSchemaError, match="bg_3"):
    store.rows()


def test_a_first_write_never_overwrites_another_runs_row(tmp_path: Path) -> None:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  assert store.insert(_payload("bg_3"))
  assert not store.insert(_payload("bg_3", control_run_id="another-run"))
  assert not store.insert(_payload("bg_4", control_run_id="run-bg_3"))
  assert [row.control_run_id for row in store.rows()] == ["run-bg_3"]
  assert store.max_seq() == 3


@pytest.mark.parametrize("overrides", [
  {"task_id": "bg_007"},
  {"task_id": "bg_\u0663"},
  {"task_id": f"bg_{2**63}"},
  {"control_run_id": "\x00run"},
  {"control_run_id": ""},
])
def test_a_payload_that_is_not_a_storable_run_key_is_refused_before_any_sql(tmp_path: Path, overrides: dict[str, Any]) -> None:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  refused = {**_payload("bg_7"), **overrides}
  with pytest.raises(ValueError):
    store.insert(refused)
  assert store.insert(_payload("bg_7"))
  with pytest.raises(ValueError):
    store.update(refused)
  assert [row.task_id for row in store.rows()] == ["bg_7"]


def test_a_payload_holding_a_non_finite_number_is_refused_before_any_sql(tmp_path: Path) -> None:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  not_finite_nan = _payload("bg_1", note=float("nan"))
  not_finite_inf = _payload("bg_1", note=float("inf"))
  with pytest.raises(ValueError):
    store.insert(not_finite_nan)
  assert store.insert(_payload("bg_1"))
  with pytest.raises(ValueError):
    store.update(not_finite_inf)
  assert store.rows()[0].payload == _payload("bg_1")


def test_a_control_run_id_is_held_by_any_row_quarantined_or_live(tmp_path: Path) -> None:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  assert not store.holds_control_run_id("run-bg_1")
  assert store.insert(_payload("bg_1"))
  assert store.holds_control_run_id("run-bg_1")
  assert store.quarantine("bg_1")
  assert store.run_by_control_run_id("run-bg_1") is None
  assert store.holds_control_run_id("run-bg_1")
  assert not store.holds_control_run_id("run-bg_2")


def test_a_registry_does_not_start_on_a_store_holding_a_row_that_is_not_a_run_record(tmp_path: Path) -> None:
  path = autonomous_run_store_path(tmp_path)
  assert AutonomousRunStore(path).insert(_payload("bg_3"))
  connection = sqlite3.connect(path)
  try:
    connection.execute("PRAGMA ignore_check_constraints = ON")
    connection.execute("UPDATE autonomous_runs SET payload = '[]'")
    connection.commit()
  finally:
    connection.close()

  with pytest.raises(AutonomousRunStoreSchemaError, match="bg_3"):
    _registry(tmp_path)


def test_an_update_writes_only_a_live_row_of_the_same_run(tmp_path: Path) -> None:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  assert not store.update(_payload("bg_1"))
  assert store.insert(_payload("bg_1"))
  assert not store.update(_payload("bg_1", control_run_id="another-run"))
  assert store.update(_payload("bg_1", state="completed"))
  stored = store.row("bg_1")
  assert stored is not None and stored.state == "completed" and stored.payload["state"] == "completed"
  assert stored.writer_epoch is None and stored.took_over is None
  assert store.quarantine("bg_1")
  assert store.row("bg_1") is None
  assert store.rows() == []
  assert not store.update(_payload("bg_1"))
  assert store.max_seq() == 1


def test_the_epoch_columns_refuse_values_off_their_contract(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  AutonomousRunStore(path).insert(_payload("bg_0"))
  connection = sqlite3.connect(path)
  try:
    for epoch, took_over in ((0, "first"), (1, "guessed"), (1, None), (None, "first")):
      with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
          "UPDATE autonomous_runs SET writer_epoch = ?, took_over = ? WHERE task_id = 'bg_0'",
          (epoch, took_over),
        )
  finally:
    connection.close()


_WRITER = """
import json, os, sqlite3, sys, time
path, first, last, progress, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
conn = sqlite3.connect(path, isolation_level=None, timeout=5)
if mode == "leave-wal":
  conn.execute("PRAGMA wal_autocheckpoint = 0")
for seq in range(first, last):
  payload = json.dumps({"task_id": f"bg_{seq}", "control_run_id": f"run-bg_{seq}", "state": "completed"})
  conn.execute(
    "INSERT INTO autonomous_runs (task_seq, task_id, control_run_id, state, payload, created_at, updated_at) "
    "VALUES (?, ?, ?, 'completed', ?, ?, ?)",
    (seq, f"bg_{seq}", f"run-bg_{seq}", payload, time.time(), time.time()),
  )
  with open(progress, "w") as handle:
    handle.write(str(seq + 1))
if mode == "leave-wal":
  os._exit(0)
conn.close()
"""


def _committed_store(tmp_path: Path) -> Path:
  path = tmp_path / "autonomous-runs.sqlite3"
  AutonomousRunStore(path).import_manifest_files(tmp_path, manifest_version=TASK_MANIFEST_VERSION)
  return path


def _writer(path: Path, first: int, last: int, progress: Path, mode: str) -> subprocess.Popen[bytes]:
  return subprocess.Popen([sys.executable, "-c", _WRITER, str(path), str(first), str(last), str(progress), mode])


def test_the_reader_leaves_the_main_file_untouched_when_a_killed_writer_left_frames_in_the_wal(tmp_path: Path) -> None:
  path = _committed_store(tmp_path)
  assert _writer(path, 0, 3, tmp_path / "progress", "leave-wal").wait(timeout=30) == 0
  assert path.with_name(f"{path.name}-wal").stat().st_size > 0
  before = (path.read_bytes(), path.stat().st_mtime_ns)

  result = read_stored_runs(path)

  assert [row.task_id for row in result.rows] == ["bg_0", "bg_1", "bg_2"]
  assert result.read == "in_place"
  assert (path.read_bytes(), path.stat().st_mtime_ns) == before
  assert sorted(child.name for child in tmp_path.iterdir() if "?" in child.name) == []


def _listing(directory: Path) -> list[tuple[str, int, int]]:
  return sorted((child.name, child.stat().st_size, child.stat().st_mtime_ns) for child in directory.iterdir())


def _store_with_one_row_and_no_sidecars(root: Path) -> Path:
  root.mkdir()
  path = _committed_store(root)
  assert AutonomousRunStore(path).insert(_payload("bg_0", state="completed"))
  for sidecar in ("-wal", "-shm", "-journal"):
    path.with_name(f"{path.name}{sidecar}").unlink(missing_ok=True)
  return path


def _read_with_the_directory_read_only(root: Path, path: Path) -> Any:
  root.chmod(0o500)
  try:
    if os.access(root, os.W_OK):
      pytest.skip("this user can write a mode-500 directory")
    return read_stored_runs(path)
  finally:
    root.chmod(0o700)


@pytest.mark.parametrize("empty_wal", [False, True])
@pytest.mark.parametrize("read_only_directory", [False, True])
def test_a_store_with_no_wal_frame_is_read_from_a_copy_and_its_directory_is_unchanged(
  tmp_path: Path, empty_wal: bool, read_only_directory: bool,
) -> None:
  root = tmp_path / "root"
  path = _store_with_one_row_and_no_sidecars(root)
  if empty_wal:
    path.with_name(f"{path.name}-wal").write_bytes(b"")
  before = _listing(root)

  result = _read_with_the_directory_read_only(root, path) if read_only_directory else read_stored_runs(path)

  assert [row.task_id for row in result.rows] == ["bg_0"]
  assert result.read == "copy"
  assert _listing(root) == before


def test_a_read_that_raises_leaves_a_read_only_directory_unchanged(tmp_path: Path) -> None:
  root = tmp_path / "root"
  root.mkdir()
  path = root / "autonomous-runs.sqlite3"
  path.write_bytes(b"not a database at all" * 100)
  before = _listing(root)

  with pytest.raises(AutonomousRunStoreSchemaError):
    _read_with_the_directory_read_only(root, path)

  assert _listing(root) == before


def test_a_store_with_an_empty_journal_beside_it_is_read_in_place_not_from_the_copy(tmp_path: Path) -> None:
  path = _store_with_one_row_and_no_sidecars(tmp_path / "root")
  path.with_name(f"{path.name}-journal").write_bytes(b"")

  result = read_stored_runs(path)

  assert [row.task_id for row in result.rows] == ["bg_0"]
  assert result.read == "in_place"


def test_a_store_with_a_journal_that_is_not_one_is_named_unavailable_not_copied(tmp_path: Path) -> None:
  path = _store_with_one_row_and_no_sidecars(tmp_path / "root")
  path.with_name(f"{path.name}-journal").write_bytes(b"not a journal" * 64)

  with pytest.raises(AutonomousRunStoreUnavailableError):
    read_stored_runs(path)


_BOUNDARY_HOLDER = """
import json, sqlite3, sys, time
conn = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=5)
conn.execute("PRAGMA synchronous = FULL")
def insert(seq):
  payload = json.dumps({"task_id": f"bg_{seq}", "control_run_id": f"run-bg_{seq}", "state": "completed"})
  conn.execute("BEGIN IMMEDIATE")
  conn.execute(
    "INSERT INTO autonomous_runs (task_seq, task_id, control_run_id, state, payload, created_at, updated_at) "
    "VALUES (?, ?, ?, 'completed', ?, ?, ?)",
    (seq, f"bg_{seq}", f"run-bg_{seq}", payload, time.time(), time.time()),
  )
  conn.execute("COMMIT")
insert(0); print("t1", flush=True); sys.stdin.readline()
insert(1); print("t2", flush=True); sys.stdin.readline()
conn.close()
"""


def test_the_reader_returns_only_the_published_rows_at_the_publish_boundary(tmp_path: Path) -> None:
  # One holder connection commits row 0, then row 1. The -shm bytes saved after
  # commit 0 are written back over the live -shm while the holder stays open:
  # the -wal holds row 1's transaction whole and the wal-index has not
  # published it, as between "commit frame written" and "header published".
  path = _committed_store(tmp_path)
  wal, shm = path.with_name(f"{path.name}-wal"), path.with_name(f"{path.name}-shm")
  holder = subprocess.Popen(
    [sys.executable, "-c", _BOUNDARY_HOLDER, str(path)],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
  )
  assert holder.stdin is not None and holder.stdout is not None
  try:
    assert holder.stdout.readline().strip() == "t1"
    shm_after_first, wal_after_first = shm.read_bytes(), wal.stat().st_size
    holder.stdin.write("\n")
    holder.stdin.flush()
    assert holder.stdout.readline().strip() == "t2"
    assert wal.stat().st_size > wal_after_first
    descriptor = os.open(shm, os.O_RDWR)
    try:
      os.pwrite(descriptor, shm_after_first, 0)
    finally:
      os.close(descriptor)

    result = read_stored_runs(path)
  finally:
    holder.stdin.write("\n")
    holder.stdin.flush()
    holder.wait(timeout=30)

  assert [row.task_id for row in result.rows] == ["bg_0"]
  assert result.read == "in_place"


def _main_file_that_differs_at_every_read(monkeypatch) -> Any:
  reads = iter(range(1000))
  monkeypatch.setattr(store_module, "_read_main_file", lambda path: str(next(reads)).encode())
  return reads


def test_a_main_file_that_differs_between_the_two_reads_of_every_attempt_is_read_in_place(
  tmp_path: Path, monkeypatch,
) -> None:
  reads = _main_file_that_differs_at_every_read(monkeypatch)
  path = _store_with_one_row_and_no_sidecars(tmp_path / "root")

  result = read_stored_runs(path)

  assert [row.task_id for row in result.rows] == ["bg_0"]
  assert result.read == "in_place"
  assert next(reads) == 6  # each of the three attempts read the main file twice


@pytest.mark.parametrize("sidecars", ["none", "frame_without_shm"])
def test_a_read_only_directory_that_sqlite_cannot_open_in_place_is_named_unavailable(
  tmp_path: Path, monkeypatch, sidecars: str,
) -> None:
  # "none": no sidecar, and the main file differs at every read. "frame_without_shm":
  # a killed writer's -wal holds a frame (writer exits with os._exit and no
  # checkpoint) and its -shm is removed. Either way SQLite must create the -shm.
  _main_file_that_differs_at_every_read(monkeypatch)
  root = tmp_path / "root"
  path = _store_with_one_row_and_no_sidecars(root)
  if sidecars == "frame_without_shm":
    assert _writer(path, 1, 2, tmp_path / "progress", "leave-wal").wait(timeout=30) == 0
    path.with_name(f"{path.name}-shm").unlink()
    assert path.with_name(f"{path.name}-wal").stat().st_size > 32

  with pytest.raises(AutonomousRunStoreUnavailableError):
    _read_with_the_directory_read_only(root, path)


def test_the_reader_sees_every_committed_row_while_another_process_writes(tmp_path: Path) -> None:
  path = _committed_store(tmp_path)
  progress = tmp_path / "progress"
  writer = _writer(path, 0, 300, progress, "commit-each")
  reads = 0
  while True:
    done = writer.poll() is not None
    committed = int(progress.read_text() or 0) if progress.exists() else 0
    rows = read_stored_runs(path).rows
    assert len(rows) >= committed
    assert [row.task_seq for row in rows] == list(range(len(rows)))
    reads += 1
    if done:
      break
  assert writer.returncode == 0
  assert len(read_stored_runs(path).rows) == 300
  print(f"observation: {reads} reads ran while the writer process committed 300 rows")


def test_a_reader_names_an_absent_foreign_or_uncommitted_store(tmp_path: Path) -> None:
  with pytest.raises(AutonomousRunStoreAbsentError):
    read_stored_runs(tmp_path / "absent.sqlite3")
  garbage = tmp_path / "garbage.sqlite3"
  garbage.write_bytes(b"not a database at all" * 100)
  with pytest.raises(AutonomousRunStoreError):
    read_stored_runs(garbage)
  pending = tmp_path / "pending" / "autonomous-runs.sqlite3"
  AutonomousRunStore(pending)
  with pytest.raises(AutonomousRunStoreImportPendingError):
    read_stored_runs(pending)
  assert not [child for child in tmp_path.rglob("*") if "?" in child.name]


def test_a_reader_names_a_missing_store_as_absent(tmp_path: Path) -> None:
  with pytest.raises(AutonomousRunStoreAbsentError):
    read_stored_runs(tmp_path / "absent.sqlite3")
  with pytest.raises(AutonomousRunStoreAbsentError):
    read_stored_runs(tmp_path / "no-such-directory" / "autonomous-runs.sqlite3")


def test_a_reader_names_a_store_in_a_directory_it_cannot_enter_as_unavailable(tmp_path: Path) -> None:
  root = tmp_path / "sealed"
  root.mkdir()
  path = _committed_store(root)
  root.chmod(0)
  try:
    if os.access(root, os.X_OK):
      pytest.skip("this user can enter a mode-000 directory")
    with pytest.raises(AutonomousRunStoreUnavailableError) as raised:
      read_stored_runs(path)
    assert not isinstance(raised.value, AutonomousRunStoreAbsentError)
  finally:
    root.chmod(0o700)


def test_one_run_write_takes_one_commit_observed_not_gated(tmp_path: Path) -> None:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  payload = write_v6_manifest(tmp_path / "logs", "bg_0")
  store.insert(payload)
  started = time.perf_counter()
  rounds = 50
  for _ in range(rounds):
    assert store.update(payload)
  per_write_ms = (time.perf_counter() - started) * 1000 / rounds
  print(f"observation: one run-row UPDATE (synchronous=FULL) took {per_write_ms:.2f} ms on average over {rounds}")


# --- the one-time import -----------------------------------------------------


def _manifest_file(log_dir: Path, task_id: str, **overrides: Any) -> dict[str, Any]:
  """A manifest file as an earlier revision left it: written as a row, then moved to its file."""
  manifest = write_v6_manifest(log_dir, task_id, **overrides)
  run_store(log_dir).delete(task_id)
  (log_dir / f"{task_id}.task.json").write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
  return manifest


def _clear_store(log_dir: Path) -> None:
  for name in ("autonomous-runs.sqlite3", "autonomous-runs.sqlite3-wal", "autonomous-runs.sqlite3-shm"):
    (log_dir / name).unlink(missing_ok=True)


def test_the_registry_imports_manifest_files_once_and_renames_them(tmp_path: Path) -> None:
  _manifest_file(tmp_path, "bg_2", state="completed")
  _manifest_file(tmp_path, "bg_5", state="awaiting_approval", completed_at=None,
                 approval_continuation={"approval_id": "appr-1", "tool_call_id": "call-1"})
  _manifest_file(tmp_path, "bg_6", state="interrupted", skill_resume_allowed=True,
                 error="gateway restarted while run was active")
  _manifest_file(tmp_path, "bg_1", manifest_version=7)
  _clear_store(tmp_path)

  registry = _registry(tmp_path)

  assert {task_id: registry._tasks[task_id].state for task_id in ("bg_2", "bg_5", "bg_6")} == {
    "bg_2": "completed", "bg_5": "awaiting_approval", "bg_6": "interrupted",
  }
  assert registry._tasks["bg_5"].approval_continuation == {"approval_id": "appr-1", "tool_call_id": "call-1"}
  assert registry._tasks["bg_6"].skill_resume_allowed is True
  assert "bg_1" not in registry._tasks
  assert sorted(path.name for path in tmp_path.glob("bg_*.task.json*")) == [
    "bg_1.task.json", "bg_2.task.json.imported", "bg_5.task.json.imported", "bg_6.task.json.imported",
  ]
  for imported in tmp_path.glob("*.imported"):
    imported.unlink()

  again = _registry(tmp_path)

  assert {"bg_2", "bg_5", "bg_6"} <= set(again._tasks)
  assert again._next_task_id() == "bg_7"


def _manifest_name(task_id: str) -> str:
  return f"{task_id}.task.json"


def _write_manifest_file(log_dir: Path, task_id: str, payload: dict[str, Any] | None = None) -> Path:
  path = log_dir / _manifest_name(task_id)
  path.write_text(json.dumps(_payload(task_id) if payload is None else payload, sort_keys=True), encoding="utf-8")
  return path


def _import(store: AutonomousRunStore, log_dir: Path) -> ManifestFileImport:
  return store.import_manifest_files(log_dir, manifest_version=TASK_MANIFEST_VERSION)


def _skip_unless_mode_zero_hides(path: Path) -> None:
  path.chmod(0)
  if os.access(path, os.R_OK):
    path.chmod(0o600)
    pytest.skip("this user can read a mode-000 file")


def test_a_manifest_file_that_cannot_be_read_holds_the_import_marker_back_until_it_is_read(tmp_path: Path) -> None:
  for task_id in ("bg_1", "bg_2", "bg_3"):
    _write_manifest_file(tmp_path, task_id)
  locked = tmp_path / _manifest_name("bg_2")
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  _skip_unless_mode_zero_hides(locked)
  try:
    first = _import(store, tmp_path)
    with pytest.raises(AutonomousRunStoreImportPendingError):
      read_stored_runs(path)
  finally:
    locked.chmod(0o600)

  assert first == ManifestFileImport(
    imported=(_manifest_name("bg_1"), _manifest_name("bg_3")),
    refused=(),
    undecided=(_manifest_name("bg_2"),),
    marker_committed=False,
  )
  assert [row.task_id for row in store.rows()] == ["bg_1", "bg_3"]
  assert sorted(child.name for child in tmp_path.glob("bg_*.task.json*")) == [
    "bg_1.task.json.imported", "bg_2.task.json", "bg_3.task.json.imported",
  ]

  second = _import(store, tmp_path)

  assert second == ManifestFileImport(
    imported=(_manifest_name("bg_2"),), refused=(), undecided=(), marker_committed=True,
  )
  assert [row.task_id for row in read_stored_runs(path).rows] == ["bg_1", "bg_2", "bg_3"]
  assert _import(store, tmp_path) == ManifestFileImport(
    imported=(), refused=(), undecided=(), marker_committed=True,
  )


def test_a_registry_that_could_not_read_a_run_file_names_the_run_on_its_next_construction(tmp_path: Path) -> None:
  _manifest_file(tmp_path, "bg_2", state="completed")
  _manifest_file(tmp_path, "bg_5", state="awaiting_approval", completed_at=None,
                 approval_continuation={"approval_id": "appr-1", "tool_call_id": "call-1"})
  _clear_store(tmp_path)
  locked = tmp_path / _manifest_name("bg_5")
  _skip_unless_mode_zero_hides(locked)
  try:
    first = _registry(tmp_path)
  finally:
    locked.chmod(0o600)

  assert first.manifest_file_import.undecided == (_manifest_name("bg_5"),)
  assert first.manifest_file_import.marker_committed is False
  assert "bg_2" in first._tasks and "bg_5" not in first._tasks

  second = _registry(tmp_path)

  assert second.manifest_file_import.undecided == ()
  assert second.manifest_file_import.marker_committed is True
  assert second._tasks["bg_5"].state == "awaiting_approval"
  assert second._tasks["bg_5"].approval_continuation == {"approval_id": "appr-1", "tool_call_id": "call-1"}


def test_files_that_are_not_current_run_records_are_refused_by_content_and_the_marker_commits(tmp_path: Path) -> None:
  _write_manifest_file(tmp_path, "bg_1", _payload("bg_1", manifest_version=7))
  (tmp_path / _manifest_name("bg_2")).write_text("not json {", encoding="utf-8")
  _write_manifest_file(tmp_path, "bg_3")
  (tmp_path / _manifest_name("bg_4")).write_bytes(b"\xff\xfe\x00 not utf-8")
  (tmp_path / _manifest_name("bg_5")).write_text("[]", encoding="utf-8")
  untouched = {name: (tmp_path / name).read_bytes() for name in map(_manifest_name, ("bg_1", "bg_2", "bg_4", "bg_5"))}
  path = tmp_path / "autonomous-runs.sqlite3"

  result = _import(AutonomousRunStore(path), tmp_path)

  assert result == ManifestFileImport(
    imported=(_manifest_name("bg_3"),),
    refused=tuple(map(_manifest_name, ("bg_1", "bg_2", "bg_4", "bg_5"))),
    undecided=(),
    marker_committed=True,
  )
  assert {name: (tmp_path / name).read_bytes() for name in untouched} == untouched
  assert [row.task_id for row in read_stored_runs(path).rows] == ["bg_3"]


def test_a_file_holding_a_non_finite_number_is_refused_by_content(tmp_path: Path) -> None:
  name = _manifest_name("bg_1")
  _write_manifest_file(tmp_path, "bg_1", {**_payload("bg_1"), "note": float("nan")})
  path = tmp_path / "autonomous-runs.sqlite3"

  result = _import(AutonomousRunStore(path), tmp_path)

  assert result == ManifestFileImport(imported=(), refused=(name,), undecided=(), marker_committed=True)
  assert (tmp_path / name).is_file()
  assert read_stored_runs(path).rows == []


def test_a_file_whose_task_id_is_not_the_canonical_bg_number_is_refused_by_content(tmp_path: Path) -> None:
  name = _manifest_name("bg_007")
  _write_manifest_file(tmp_path, "bg_007")
  _write_manifest_file(tmp_path, "bg_8")
  path = tmp_path / "autonomous-runs.sqlite3"

  result = _import(AutonomousRunStore(path), tmp_path)

  assert result == ManifestFileImport(
    imported=(_manifest_name("bg_8"),), refused=(name,), undecided=(), marker_committed=True,
  )
  assert (tmp_path / name).is_file()
  assert [row.task_id for row in read_stored_runs(path).rows] == ["bg_8"]


@pytest.mark.parametrize("overrides", [
  {"task_id": "bg_2"},
  {"control_run_id": ""},
  {"state": None},
])
def test_a_file_whose_record_is_not_its_own_is_refused_by_content(tmp_path: Path, overrides: dict[str, Any]) -> None:
  name = _manifest_name("bg_1")
  _write_manifest_file(tmp_path, "bg_1", {**_payload("bg_1"), **overrides})
  path = tmp_path / "autonomous-runs.sqlite3"

  result = _import(AutonomousRunStore(path), tmp_path)

  assert result == ManifestFileImport(imported=(), refused=(name,), undecided=(), marker_committed=True)
  assert (tmp_path / name).is_file()
  assert read_stored_runs(path).rows == []


def test_a_file_whose_run_already_has_a_row_is_renamed_and_the_marker_commits(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  assert store.insert(_payload("bg_1", state="completed"))
  _write_manifest_file(tmp_path, "bg_1", _payload("bg_1", state="running"))

  result = _import(store, tmp_path)

  assert result == ManifestFileImport(
    imported=(_manifest_name("bg_1"),), refused=(), undecided=(), marker_committed=True,
  )
  assert not (tmp_path / _manifest_name("bg_1")).exists()
  assert (tmp_path / f"{_manifest_name('bg_1')}.imported").is_file()
  assert [(row.task_id, row.state) for row in read_stored_runs(path).rows] == [("bg_1", "completed")]


@pytest.mark.parametrize(("file_task_id", "file_control_run_id"), [
  ("bg_1", "another-run"),
  ("bg_2", "run-bg_1"),
])
def test_a_file_whose_key_is_held_by_a_different_run_is_undecided_and_the_marker_waits(
  tmp_path: Path, file_task_id: str, file_control_run_id: str,
) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  assert store.insert(_payload("bg_1"))
  name = _manifest_name(file_task_id)
  _write_manifest_file(tmp_path, file_task_id, _payload(file_task_id, control_run_id=file_control_run_id))

  result = _import(store, tmp_path)

  assert result == ManifestFileImport(imported=(), refused=(), undecided=(name,), marker_committed=False)
  assert (tmp_path / name).is_file()
  assert [(row.task_id, row.control_run_id) for row in store.rows()] == [("bg_1", "run-bg_1")]
  with pytest.raises(AutonomousRunStoreImportPendingError):
    read_stored_runs(path)


# --- rehydrate from rows: same disk and a new root (done-criterion 1) -----------


# --- payload migrations ------------------------------------------------------


def _settings(**extra: Any) -> dict[str, Any]:
  return {"approval_policy": "ask", **extra}


def _raw_rows(path: Path) -> list[tuple[Any, ...]]:
  connection = sqlite3.connect(path)
  try:
    return connection.execute(
      "SELECT task_id, state, payload, created_at, updated_at, quarantined_at "
      "FROM autonomous_runs ORDER BY task_seq"
    ).fetchall()
  finally:
    connection.close()


def _migration_meta(path: Path) -> list[tuple[str, str]]:
  connection = sqlite3.connect(path)
  try:
    return connection.execute(
      "SELECT key, value FROM store_meta WHERE key LIKE '%drop_approve_live_orders%'"
    ).fetchall()
  finally:
    connection.close()


@pytest.mark.parametrize("approve_live_orders", [True, False])
def test_a_reopened_store_drops_approve_live_orders_and_keeps_every_other_payload_field(
  tmp_path: Path, approve_live_orders: bool,
) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  stored = _payload(
    "bg_1", note="kept", nested={"list": [1, 2, {"deep": None}]},
    launch_approval_settings=_settings(approve_live_orders=approve_live_orders),
  )
  assert AutonomousRunStore(path).insert(stored)

  [row] = AutonomousRunStore(path).rows()

  assert row.payload == {**stored, "launch_approval_settings": _settings()}


def test_a_reopened_store_leaves_a_null_launch_approval_settings_byte_for_byte(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  assert store.insert(_payload("bg_1", launch_approval_settings=None))
  assert store.insert(_payload("bg_2"))
  before = _raw_rows(path)

  AutonomousRunStore(path)

  assert _raw_rows(path) == before
  assert _migration_meta(path) == []


def test_a_second_reopen_changes_nothing(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  assert store.insert(_payload("bg_1", launch_approval_settings=_settings(approve_live_orders=True)))
  assert store.insert(_payload("bg_2", launch_approval_settings=None))
  AutonomousRunStore(path)
  after_first = _raw_rows(path)
  meta_after_first = _migration_meta(path)
  assert len(meta_after_first) == 1

  AutonomousRunStore(path)
  AutonomousRunStore(path)

  assert _raw_rows(path) == after_first
  assert _migration_meta(path) == meta_after_first


def test_a_restored_database_no_migration_touched_shows_no_stale_row_to_its_first_read(tmp_path: Path) -> None:
  source = tmp_path / "replica" / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(source)
  assert store.insert(_payload("bg_1", launch_approval_settings=_settings(approve_live_orders=True)))
  assert store.insert(_payload("bg_2", launch_approval_settings=_settings(approve_live_orders=False)))
  assert store.insert(_payload("bg_3", launch_approval_settings=None))
  restored = tmp_path / "restored" / "autonomous-runs.sqlite3"
  restored.parent.mkdir()
  for suffix in ("", "-wal"):
    sidecar = source.with_name(f"{source.name}{suffix}")
    if sidecar.exists():
      shutil.copyfile(sidecar, restored.with_name(f"{restored.name}{suffix}"))

  first_read = AutonomousRunStore(restored).rows()

  assert [row.task_id for row in first_read] == ["bg_1", "bg_2", "bg_3"]
  assert [row.payload["launch_approval_settings"] for row in first_read] == [_settings(), _settings(), None]


def test_a_quarantined_row_is_migrated_too_and_stays_quarantined(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  stored = _payload("bg_1", state="completed", launch_approval_settings=_settings(approve_live_orders=True))
  assert store.insert(stored)
  assert store.quarantine("bg_1")
  [(_, _, _, _, _, quarantined_at)] = _raw_rows(path)

  reopened = AutonomousRunStore(path)

  assert reopened.rows() == []
  [(_, state, payload, _, _, still_quarantined_at)] = _raw_rows(path)
  assert json.loads(payload) == {**stored, "launch_approval_settings": _settings()}
  assert state == "completed"
  assert still_quarantined_at == quarantined_at is not None


def test_a_migration_changes_no_column_but_the_payload(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  assert store.insert(_payload("bg_1", state="completed", launch_approval_settings=_settings(approve_live_orders=True)))
  assert store.insert(_payload("bg_2", launch_approval_settings=_settings(approve_live_orders=False)))
  assert store.quarantine("bg_2")
  before = _raw_rows(path)

  AutonomousRunStore(path)
  after = _raw_rows(path)

  assert [payload for _, _, payload, *_ in after] != [payload for _, _, payload, *_ in before]
  assert [(task_id, state, *times) for task_id, state, _, *times in after] == [
    (task_id, state, *times) for task_id, state, _, *times in before
  ]


def test_a_manifest_file_carrying_approve_live_orders_becomes_a_row_without_it(tmp_path: Path) -> None:
  path = tmp_path / "autonomous-runs.sqlite3"
  store = AutonomousRunStore(path)
  assert _migration_meta(path) == []
  stored = _payload("bg_1", launch_approval_settings=_settings(approve_live_orders=True), note="kept")
  _write_manifest_file(tmp_path, "bg_1", stored)

  result = _import(store, tmp_path)

  assert result.imported == (_manifest_name("bg_1"),)
  assert result.marker_committed
  [row] = store.rows()
  assert row.payload == {**stored, "launch_approval_settings": _settings()}
  [(_, _, payload, *_rest)] = _raw_rows(path)
  assert "approve_live_orders" not in payload


def _hold(lease: Path) -> int:
  fd = os.open(lease, os.O_RDWR)
  fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  return fd


def test_a_restored_store_on_an_empty_root_names_every_run(tmp_path: Path) -> None:
  old_root = tmp_path / "old-root"
  write_v6_manifest(old_root, "bg_3", state="awaiting_approval", completed_at=None,
                    approval_continuation={"approval_id": "appr-3", "tool_call_id": "call-3"})
  write_v6_manifest(old_root, "bg_4", state="interrupted", skill_resume_allowed=True,
                    error="gateway restarted while run was active")
  write_v6_manifest(old_root, "bg_5", state="running", exit_code=None, completed_at=None)
  new_root = tmp_path / "new-root"
  new_root.mkdir()
  shutil.copyfile(old_root / "autonomous-runs.sqlite3", new_root / "autonomous-runs.sqlite3")
  wal = old_root / "autonomous-runs.sqlite3-wal"
  if wal.exists():
    shutil.copyfile(wal, new_root / "autonomous-runs.sqlite3-wal")
  shutil.rmtree(old_root)

  registry = _registry(new_root)

  parked = registry._tasks["bg_3"]
  assert parked.state == "awaiting_approval"
  assert parked.approval_continuation == {"approval_id": "appr-3", "tool_call_id": "call-3"}
  resumable = registry._tasks["bg_4"]
  assert (resumable.state, resumable.skill_resume_allowed) == ("interrupted", True)
  active = registry._tasks["bg_5"]
  assert active.state == "interrupted"
  assert active.error == _REHYDRATION_OWNER_LEASE_ABSENT_ERROR
  assert active.process_reap is None and active.terminal_manifest_committed is False
  completion = read_workflow_completion(active, terminal_receipt=None, pending_approval_refs=None)
  assert completion.children is None
  assert read_run_manifest(new_root, "bg_5")["state"] == "running"
  with pytest.raises(RuntimeError):
    registry._require_resume_admission(active)
  assert registry._next_task_id() == "bg_6"


def test_an_active_run_whose_lease_file_is_gone_is_named_interrupted_and_its_row_kept(tmp_path: Path) -> None:
  write_v6_manifest(tmp_path, "bg_2", state="running", exit_code=None, completed_at=None)
  (tmp_path / "bg_2.owner-lease").unlink()

  registry = _registry(tmp_path)

  record = registry._tasks["bg_2"]
  assert (record.state, record.error) == ("interrupted", _REHYDRATION_OWNER_LEASE_ABSENT_ERROR)
  assert record.process_reap is None
  assert read_run_manifest(tmp_path, "bg_2")["state"] == "running"
  with pytest.raises(RuntimeError):
    registry._require_resume_admission(record)


def test_an_active_run_whose_lease_cannot_be_checked_is_named_interrupted_by_what_was_observed(tmp_path: Path) -> None:
  for task_id in ("bg_0", "bg_1", "bg_2"):
    write_v6_manifest(tmp_path, task_id, state="running", exit_code=None, completed_at=None)
  (tmp_path / "bg_0.owner-lease").unlink()
  # Another file at the path: made beside it first, so it cannot reuse the old inode.
  replacement = tmp_path / "bg_1.replacement"
  replacement.touch()
  replacement.chmod(0o600)
  os.replace(replacement, tmp_path / "bg_1.owner-lease")
  unreadable = tmp_path / "bg_2.owner-lease"
  try:
    _skip_unless_mode_zero_hides(unreadable)
    registry = _registry(tmp_path)
  finally:
    unreadable.chmod(0o600)

  for task_id, error in (
    ("bg_0", _REHYDRATION_OWNER_LEASE_ABSENT_ERROR),
    ("bg_1", _REHYDRATION_OWNER_LEASE_ABSENT_ERROR),
    ("bg_2", _REHYDRATION_OWNER_LEASE_UNREADABLE_ERROR),
  ):
    record = registry._tasks[task_id]
    assert (record.state, record.error) == ("interrupted", error)
    assert read_run_manifest(tmp_path, task_id)["state"] == "running"


def test_a_symlink_or_a_directory_at_the_lease_path_is_another_file_and_a_file_for_a_parent_is_absent(tmp_path: Path) -> None:
  for task_id in ("bg_0", "bg_1"):
    write_v6_manifest(tmp_path, task_id, state="running", exit_code=None, completed_at=None)
  symlinked = tmp_path / "bg_0.owner-lease"
  elsewhere = tmp_path / "bg_0.elsewhere"
  os.replace(symlinked, elsewhere)
  symlinked.symlink_to(elsewhere)
  directory = tmp_path / "bg_1.owner-lease"
  directory.unlink()
  directory.mkdir()
  not_a_directory = tmp_path / "a-file"
  not_a_directory.touch()

  registry = _registry(tmp_path)

  for task_id in ("bg_0", "bg_1"):
    record = registry._tasks[task_id]
    assert (record.state, record.error) == ("interrupted", _REHYDRATION_OWNER_LEASE_ABSENT_ERROR)
    assert read_run_manifest(tmp_path, task_id)["state"] == "running"
  for path, error in (
    (symlinked, AutonomousOwnerLeaseReplaced),
    (directory, AutonomousOwnerLeaseReplaced),
    (not_a_directory / "bg_2.owner-lease", AutonomousOwnerLeaseAbsent),
  ):
    with pytest.raises(error):
      autonomous_owner_lease_is_released(path, expected_device=1, expected_inode=1)


def test_an_active_run_whose_lease_is_released_or_held_rehydrates_as_today(tmp_path: Path, monkeypatch) -> None:
  # The released run's group was claimed in an earlier boot, so the owner observes it gone and writes the record.
  write_v6_manifest(
    tmp_path, "bg_0", state="running", exit_code=None, completed_at=None, host_boot_id="boot-before-restart",
  )
  write_v6_manifest(tmp_path, "bg_1", state="running", exit_code=None, completed_at=None)
  monkeypatch.setattr(autonomous_runner_module, "host_boot_id", lambda: "boot-after-restart")
  held = _hold(tmp_path / "bg_1.owner-lease")
  try:
    registry = _registry(tmp_path)
  finally:
    os.close(held)

  assert (registry._tasks["bg_0"].state, registry._tasks["bg_0"].error) == (
    "interrupted", "gateway restarted while run was active",
  )
  assert read_run_manifest(tmp_path, "bg_0")["state"] == "interrupted"
  assert registry._tasks["bg_1"].state == "interrupted"
  assert read_run_manifest(tmp_path, "bg_1")["state"] == "running"


@pytest.mark.parametrize(
  "fields",
  [
    {"process_group_id": 4242, "process_group_pid": 4243},
    {"process_group_id": 4242},
    {"process_group_id": True, "process_group_pid": True},
    {"host_boot_id": ""},
    {"host_boot_id": 7},
  ],
)
def test_a_row_with_a_malformed_process_identity_is_skipped(tmp_path: Path, fields: dict[str, Any]) -> None:
  write_v6_manifest(tmp_path, "bg_0", **fields)

  assert "bg_0" not in _registry(tmp_path)._tasks


def test_a_row_carries_its_process_identity_back_onto_the_record(tmp_path: Path) -> None:
  write_v6_manifest(tmp_path, "bg_0", process_group_id=4242, process_group_pid=4242, host_boot_id="boot-a")
  write_v6_manifest(tmp_path, "bg_1")

  registry = _registry(tmp_path)

  record = registry._tasks["bg_0"]
  assert (record.process_group_id, record.process_group_pid, record.host_boot_id) == (4242, 4242, "boot-a")
  assert record.proc is None
  assert not registry._signal_owned_process_group(record, 0)
  unstated = registry._tasks["bg_1"]
  assert (unstated.process_group_id, unstated.process_group_pid, unstated.host_boot_id) == (None, None, None)


def test_a_row_without_its_skill_admission_facts_is_skipped_not_migrated(tmp_path: Path) -> None:
  manifest = write_v6_manifest(tmp_path, "bg_0")
  del manifest["skill_resume_allowed"]
  run_store(tmp_path).update(manifest)

  assert "bg_0" not in _registry(tmp_path)._tasks
  assert "skill_resume_allowed" not in read_run_manifest(tmp_path, "bg_0")


# --- host boot identity ---------------------------------------------------------


def test_the_host_boot_identity_is_stable_within_one_boot() -> None:
  first = host_boot_id()
  assert isinstance(first, str) and first
  assert host_boot_id() == first


# --- call rows (autonomous_calls) -------------------------------------------------


def _store_with_run(tmp_path: Path, task_id: str = "bg_1") -> tuple[AutonomousRunStore, str]:
  store = AutonomousRunStore(tmp_path / "autonomous-runs.sqlite3")
  assert store.insert(_payload(task_id))
  return store, f"run-{task_id}"


def _intent(store: AutonomousRunStore, run: str, call_seq: int, *, tool_call_id: str = "call-a", tool_risk: str = "side_effecting") -> bool:
  return store.record_call_intent(
    control_run_id=run, call_seq=call_seq, tool_call_id=tool_call_id,
    tool_name="run_bash", tool_risk=tool_risk, intent_at=100.0 + call_seq,
  )


def test_a_calls_intent_is_an_open_row_read_back_in_the_order_the_child_assigned(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)

  assert _intent(store, run, 2, tool_call_id="call-b", tool_risk="read_only")
  assert _intent(store, run, 1, tool_call_id="call-a")

  assert store.unresolved_calls(run) == [
    StoredCall(call_seq=1, tool_call_id="call-a", tool_name="run_bash", tool_risk="side_effecting", intent_at=101.0),
    StoredCall(call_seq=2, tool_call_id="call-b", tool_name="run_bash", tool_risk="read_only", intent_at=102.0),
  ]
  assert store.unresolved_calls("another-run") == []


def test_two_calls_sharing_a_provider_tool_call_id_are_two_rows(tmp_path: Path) -> None:
  """A provider that sends no id makes `call_0` every turn; the child's sequence is the key."""
  store, run = _store_with_run(tmp_path)

  assert _intent(store, run, 1, tool_call_id="call_0")
  assert _intent(store, run, 2, tool_call_id="call_0")
  assert store.record_call_outcome(control_run_id=run, call_seq=1, outcome="completed", outcome_at=200.0)

  assert [call.call_seq for call in store.unresolved_calls(run)] == [2]


def test_a_repeated_run_and_sequence_is_not_recorded_and_keeps_the_first_row(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  assert _intent(store, run, 1, tool_call_id="call-first")

  assert not _intent(store, run, 1, tool_call_id="call-second")

  assert [call.tool_call_id for call in store.unresolved_calls(run)] == ["call-first"]


def test_an_intent_is_recorded_only_for_a_run_with_a_live_row(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)

  assert not _intent(store, "run-unknown", 1)
  assert store.quarantine("bg_1")
  assert not _intent(store, run, 1)
  assert store.unresolved_calls(run) == []


def test_an_outcome_closes_an_unresolved_row_once(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  assert _intent(store, run, 1)
  assert _intent(store, run, 2)

  assert store.record_call_outcome(control_run_id=run, call_seq=1, outcome="completed", outcome_at=200.0)
  assert not store.record_call_outcome(control_run_id=run, call_seq=1, outcome="not_dispatched", outcome_at=201.0)
  assert not store.record_call_outcome(control_run_id=run, call_seq=9, outcome="completed", outcome_at=200.0)
  assert store.record_call_outcome(control_run_id=run, call_seq=2, outcome="not_dispatched", outcome_at=202.0)

  assert store.unresolved_calls(run) == []
  connection = sqlite3.connect(store.path)
  try:
    assert connection.execute(
      "SELECT call_seq, outcome, outcome_at FROM autonomous_calls ORDER BY call_seq"
    ).fetchall() == [(1, "completed", 200.0), (2, "not_dispatched", 202.0)]
  finally:
    connection.close()


@pytest.mark.parametrize("arguments", [
  {"call_seq": 0},
  {"call_seq": True},
  {"tool_risk": "writes_things"},
  {"tool_call_id": ""},
])
def test_an_intent_off_the_tables_contract_is_refused_before_any_sql(tmp_path: Path, arguments: dict[str, Any]) -> None:
  store, run = _store_with_run(tmp_path)
  fields: dict[str, Any] = {
    "control_run_id": run, "call_seq": 1, "tool_call_id": "call-a",
    "tool_name": "run_bash", "tool_risk": "side_effecting", "intent_at": 100.0,
  }

  with pytest.raises(ValueError):
    store.record_call_intent(**{**fields, **arguments})

  assert store.unresolved_calls(run) == []


def test_an_outcome_outside_the_two_is_refused_by_the_method_and_by_the_table(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  assert _intent(store, run, 1)

  with pytest.raises(ValueError):
    store.record_call_outcome(control_run_id=run, call_seq=1, outcome="interrupted", outcome_at=200.0)

  connection = sqlite3.connect(store.path)
  try:
    for statement in (
      "UPDATE autonomous_calls SET outcome = 'interrupted', outcome_at = 1.0",
      "UPDATE autonomous_calls SET outcome = 'completed'",
      "UPDATE autonomous_calls SET outcome_at = 1.0",
      "UPDATE autonomous_calls SET tool_risk = 'writes_things'",
      "UPDATE autonomous_calls SET call_seq = 0",
    ):
      with pytest.raises(sqlite3.IntegrityError):
        connection.execute(statement)
  finally:
    connection.close()
  assert [call.call_seq for call in store.unresolved_calls(run)] == [1]


def test_call_rows_outlive_the_deletion_or_quarantine_of_their_run_row(tmp_path: Path) -> None:
  store, deleted_run = _store_with_run(tmp_path, "bg_1")
  assert store.insert(_payload("bg_2"))
  assert _intent(store, deleted_run, 1)
  assert _intent(store, "run-bg_2", 1)

  store.delete("bg_1")
  assert store.quarantine("bg_2")

  assert [call.call_seq for call in store.unresolved_calls(deleted_run)] == [1]
  assert [call.call_seq for call in store.unresolved_calls("run-bg_2")] == [1]


def test_a_store_made_before_the_call_table_gains_it_at_open_and_keeps_its_runs(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  connection = sqlite3.connect(store.path, isolation_level=None)
  try:
    connection.execute("DROP TABLE autonomous_calls")
  finally:
    connection.close()

  reopened = AutonomousRunStore(store.path)

  assert reopened.unresolved_calls(run) == []
  assert _intent(reopened, run, 1)
  assert [row.task_id for row in reopened.rows()] == ["bg_1"]


def test_a_park_names_its_approval_on_one_unresolved_row_only_and_once(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  assert _intent(store, run, 1, tool_call_id="call_0")
  assert _intent(store, run, 2, tool_call_id="call_0")
  assert _intent(store, run, 3)
  assert store.record_call_outcome(control_run_id=run, call_seq=3, outcome="completed", outcome_at=200.0)

  assert store.record_call_parked(control_run_id=run, call_seq=1, approval_id="appr-1")
  assert not store.record_call_parked(control_run_id=run, call_seq=1, approval_id="appr-other")
  assert not store.record_call_parked(control_run_id=run, call_seq=3, approval_id="appr-3")
  assert not store.record_call_parked(control_run_id=run, call_seq=9, approval_id="appr-9")
  assert not store.record_call_parked(control_run_id="run-unknown", call_seq=1, approval_id="appr-x")

  assert [(call.call_seq, call.approval_id) for call in store.unresolved_calls(run)] == [(1, "appr-1"), (2, None)]


def test_a_park_without_an_approval_is_refused_before_any_sql(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  assert _intent(store, run, 1)

  with pytest.raises(ValueError):
    store.record_call_parked(control_run_id=run, call_seq=1, approval_id="")
  connection = sqlite3.connect(store.path)
  try:
    with pytest.raises(sqlite3.IntegrityError):
      connection.execute("UPDATE autonomous_calls SET approval_id = ''")
  finally:
    connection.close()


def test_a_load_row_is_written_while_the_run_row_is_live_and_read_in_load_seq_order(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)

  assert store.record_load(control_run_id=run, load_seq=2, party="root", record_json='{"b":1}', recorded_at=11.0)
  assert store.record_load(control_run_id=run, load_seq=1, party="root", record_json='{"a":1}', recorded_at=10.0)

  assert [(row.load_seq, row.record_json, row.recorded_at) for row in store.loads(run)] == [
    (1, '{"a":1}', 10.0),
    (2, '{"b":1}', 11.0),
  ]


def test_a_load_row_is_refused_without_a_live_run_row_and_on_a_key_clash_and_never_overwrites(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  assert store.insert(_payload("bg_2"))
  assert store.quarantine("bg_2")

  assert not store.record_load(control_run_id="run-unknown", load_seq=1, party="root", record_json="{}", recorded_at=1.0)
  assert not store.record_load(control_run_id="run-bg_2", load_seq=1, party="root", record_json="{}", recorded_at=1.0)
  assert store.record_load(control_run_id=run, load_seq=1, party="root", record_json='{"first":1}', recorded_at=1.0)
  assert not store.record_load(control_run_id=run, load_seq=1, party="root", record_json='{"second":1}', recorded_at=2.0)

  assert [row.record_json for row in store.loads(run)] == ['{"first":1}']
  assert store.loads("run-bg_2") == []


def test_a_store_made_before_the_load_table_gains_it_at_open_and_keeps_its_runs(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  connection = sqlite3.connect(store.path, isolation_level=None)
  try:
    connection.execute("DROP TABLE autonomous_loads")
  finally:
    connection.close()

  reopened = AutonomousRunStore(store.path)

  assert reopened.loads(run) == []
  assert reopened.record_load(control_run_id=run, load_seq=1, party="root", record_json="{}", recorded_at=1.0)
  assert [row.task_id for row in reopened.rows()] == ["bg_1"]


def test_a_store_made_before_the_party_column_gains_it_and_preserves_unattributed_rows(tmp_path: Path) -> None:
  store, run = _store_with_run(tmp_path)
  connection = sqlite3.connect(store.path, isolation_level=None)
  try:
    connection.execute("DROP TABLE autonomous_loads")
    connection.execute(
      "CREATE TABLE autonomous_loads (control_run_id TEXT NOT NULL, "
      "load_seq INTEGER NOT NULL CHECK (load_seq > 0), record TEXT NOT NULL, "
      "recorded_at REAL NOT NULL, PRIMARY KEY (control_run_id, load_seq)) WITHOUT ROWID"
    )
    connection.execute("INSERT INTO autonomous_loads VALUES (?, 1, '{}', 1.0)", (run,))
  finally:
    connection.close()

  reopened = AutonomousRunStore(store.path)
  assert [(row.load_seq, row.party, row.record_json) for row in reopened.loads(run)] == [(1, None, "{}")]
  assert reopened.record_load(control_run_id=run, load_seq=2, party="task-a", record_json="{}", recorded_at=2.0)
  assert [(row.load_seq, row.party) for row in reopened.loads(run)] == [(1, None), (2, "task-a")]
  assert [row.task_id for row in reopened.rows()] == ["bg_1"]


@pytest.mark.parametrize("party", ["", "a" * 257, "\x00a"])
def test_record_load_refuses_an_invalid_party(tmp_path: Path, party: str) -> None:
  store, run = _store_with_run(tmp_path)
  with pytest.raises(ValueError):
    store.record_load(control_run_id=run, load_seq=1, party=party, record_json="{}", recorded_at=1.0)
  assert store.loads(run) == []
