"""The gateway's durability client: a reply is durable only as a literal well-formed `ok`."""
from __future__ import annotations

import os
import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from agent_gateway import desk_durability
from agent_gateway.desk_durability import (
  DESK_DURABILITY_SOCKET_ENV, DeskDurable, DeskFile, DeskNotDurable, desk_barrier_timeout,
  desk_durability_socket_path, flush_desk_durable, require_desk_durable,
)


@pytest.fixture
def short_dir() -> Iterator[Path]:
  # A Unix socket path must be short; pytest's tmp_path is not.
  import shutil
  import tempfile

  directory = Path(tempfile.mkdtemp(prefix="dd-", dir="/tmp"))
  try:
    yield directory
  finally:
    shutil.rmtree(directory, ignore_errors=True)


@contextmanager
def _server(path: Path, reply: Callable[[bytes], bytes | None]) -> Iterator[list[bytes]]:
  """A one-line-in, one-line-out Unix server; `reply` None means read and never answer."""
  listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
  listener.bind(str(path))
  listener.listen(8)
  requests: list[bytes] = []
  stop = threading.Event()
  held: list[socket.socket] = []

  def serve() -> None:
    listener.settimeout(0.05)
    while not stop.is_set():
      try:
        connection, _ = listener.accept()
      except TimeoutError:
        continue
      held.append(connection)
      line = b""
      while not line.endswith(b"\n"):
        block = connection.recv(65536)
        if not block:
          break
        line += block
      requests.append(line)
      answer = reply(line)
      if answer is not None:
        connection.sendall(answer)
        connection.close()

  thread = threading.Thread(target=serve, daemon=True)
  thread.start()
  try:
    yield requests
  finally:
    stop.set()
    thread.join(timeout=2)
    for connection in held:
      connection.close()
    listener.close()


def _environ(path: Path) -> dict[str, str]:
  return {DESK_DURABILITY_SOCKET_ENV: str(path)}


OK = b'{"status":"ok","epoch":7,"reason":null,"replicated_txids":{"research.db":42}}\n'


def test_unplaced_call_returns_at_once_and_contacts_no_replica(monkeypatch, tmp_path: Path) -> None:
  def refuse(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("an unplaced call opened a socket")

  monkeypatch.setattr(socket, "socket", refuse)
  monkeypatch.delenv(DESK_DURABILITY_SOCKET_ENV, raising=False)
  missing = tmp_path / "never-written.json"
  assert require_desk_durable(files=[missing], database="research.db") is None
  assert require_desk_durable(files=[missing], environ={}) is None
  assert require_desk_durable(database="research.db", environ={DESK_DURABILITY_SOCKET_ENV: ""}) is None


def test_ok_reply_names_the_writer_epoch_and_each_replicated_transaction(short_dir: Path, tmp_path: Path) -> None:
  payload = tmp_path / "model.xlsx"
  payload.write_bytes(b"workbook")
  with _server(short_dir / "d.sock", lambda _line: OK) as requests:
    durable = require_desk_durable(
      files=[DeskFile(payload, "a" * 64)], database="research.db", environ=_environ(short_dir / "d.sock"),
    )
  assert durable == DeskDurable(7, {"research.db": 42})
  sent = requests[0].decode()
  assert str(payload) in sent and "a" * 64 in sent and '"research.db"' in sent and '"whole_desk":false' in sent


@pytest.mark.parametrize("reply", [
  pytest.param(b'{"status":"refused","epoch":7,"reason":"the replica is behind"}\n', id="refusal"),
  pytest.param(b'{"status":"OK","epoch":7}\n', id="wrong-case-status"),
  pytest.param(b'{"status":"ok"}\n', id="ok-without-an-epoch"),
  pytest.param(b'{"status":"ok","epoch":0}\n', id="epoch-below-one"),
  pytest.param(b'{"status":"ok","epoch":7,"durable":true}\n', id="unknown-field"),
  pytest.param(b'{"status":true,"epoch":7}\n', id="truthy-status"),
  pytest.param(b'not json\n', id="not-json"),
  pytest.param(b'{"status":"ok","epoch":7}', id="no-newline-then-eof"),
  pytest.param(b'', id="closed-without-a-reply"),
  pytest.param(b'[]\n', id="not-an-object"),
])
def test_anything_but_a_literal_ok_is_not_durable(reply: bytes, short_dir: Path, tmp_path: Path) -> None:
  payload = tmp_path / "f"
  payload.write_bytes(b"x")
  with _server(short_dir / "d.sock", lambda _line: reply):
    with pytest.raises(DeskNotDurable):
      require_desk_durable(files=[payload], environ=_environ(short_dir / "d.sock"))


def test_a_refusal_carries_its_reason_and_the_epoch(short_dir: Path, tmp_path: Path) -> None:
  payload = tmp_path / "f"
  payload.write_bytes(b"x")
  line = b'{"status":"refused","epoch":9,"reason":"semantic.json does not exist"}\n'
  with _server(short_dir / "d.sock", lambda _line: line):
    with pytest.raises(DeskNotDurable) as raised:
      require_desk_durable(files=[payload], environ=_environ(short_dir / "d.sock"))
  assert raised.value.reason == "semantic.json does not exist"
  assert raised.value.epoch == 9
  assert raised.value.kind == "not_confirmed"


def test_a_timeout_is_not_durable(monkeypatch, short_dir: Path, tmp_path: Path) -> None:
  monkeypatch.setattr(desk_durability, "DESK_BARRIER_BASE_SECONDS", 0.3)
  payload = tmp_path / "f"
  payload.write_bytes(b"x")
  with _server(short_dir / "d.sock", lambda _line: None):
    with pytest.raises(DeskNotDurable, match="no reply"):
      require_desk_durable(files=[payload], environ=_environ(short_dir / "d.sock"))


def test_a_socket_that_is_not_there_is_not_durable(short_dir: Path, tmp_path: Path) -> None:
  payload = tmp_path / "f"
  payload.write_bytes(b"x")
  with pytest.raises(DeskNotDurable, match="no reply"):
    require_desk_durable(files=[payload], environ=_environ(short_dir / "gone.sock"))


def test_a_named_file_that_does_not_exist_is_not_durable_and_is_not_sent(short_dir: Path, tmp_path: Path) -> None:
  with _server(short_dir / "d.sock", lambda _line: OK) as requests:
    with pytest.raises(DeskNotDurable, match="does not exist"):
      require_desk_durable(files=[tmp_path / "absent"], environ=_environ(short_dir / "d.sock"))
  assert requests == []


def test_the_timeout_is_sized_to_the_bytes_named(monkeypatch, short_dir: Path, tmp_path: Path) -> None:
  small, large = tmp_path / "small", tmp_path / "large"
  small.write_bytes(b"x" * 10)
  large.write_bytes(b"x" * (3 * desk_durability.DESK_BARRIER_MIN_BYTES_PER_SECOND))
  seen: list[float] = []

  def record(path: object, request: object, timeout: float) -> DeskDurable:
    seen.append(timeout)
    return DeskDurable(1, {})

  monkeypatch.setattr(desk_durability, "_exchange", record)
  env = _environ(short_dir / "x.sock")
  require_desk_durable(files=[small], environ=env)
  require_desk_durable(files=[small, large], environ=env)
  assert seen[0] == pytest.approx(desk_barrier_timeout(10))
  assert seen[1] == pytest.approx(desk_barrier_timeout(10 + 3 * desk_durability.DESK_BARRIER_MIN_BYTES_PER_SECOND))
  assert seen[1] - seen[0] == pytest.approx(3.0, abs=1e-3)
  assert desk_barrier_timeout(0) == desk_durability.DESK_BARRIER_BASE_SECONDS


def test_a_relative_file_path_is_refused_because_its_size_sets_the_timeout(tmp_path: Path) -> None:
  with pytest.raises(ValueError, match="absolute"):
    require_desk_durable(files=["model-versions/m/v1/model.xlsx"], environ={DESK_DURABILITY_SOCKET_ENV: "/x"})


def test_a_call_that_names_nothing_is_refused(short_dir: Path) -> None:
  with pytest.raises(ValueError, match="names no file"):
    require_desk_durable(environ=_environ(short_dir / "d.sock"))


def test_flush_asks_for_the_whole_desk(short_dir: Path) -> None:
  with _server(short_dir / "d.sock", lambda _line: OK) as requests:
    assert flush_desk_durable(short_dir / "d.sock", desk_bytes=0).epoch == 7
  assert '"whole_desk":true' in requests[0].decode()


def test_the_socket_path_stays_under_the_limit_and_is_private_whatever_the_directory(tmp_path: Path) -> None:
  shallow = desk_durability_socket_path(Path("/tmp") / f"dd-{os.getpid()}")
  try:
    assert shallow == Path("/tmp") / f"dd-{os.getpid()}" / "durability" / "desk.sock"
  finally:
    import shutil

    shutil.rmtree(Path("/tmp") / f"dd-{os.getpid()}")
  deep = tmp_path / ("nested-" * 12) / "placement"
  chosen = desk_durability_socket_path(deep)
  assert len(os.fsencode(chosen.with_name("litestream.sock"))) <= desk_durability.SOCKET_PATH_LIMIT
  assert chosen.name == "desk.sock"
  assert chosen.parent.stat().st_mode & 0o777 == 0o700
  assert desk_durability_socket_path(deep) == chosen
  assert desk_durability_socket_path(tmp_path / "other" / ("n-" * 40)) != chosen


PLACED = {"HANK_USER_STORAGE_ID": "17", "USER_DATA_DIR": "/nonexistent/user-data"}


def test_a_placed_process_the_channel_never_reached_fails_closed(monkeypatch) -> None:
  def refuse(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("no replica was contactable")

  monkeypatch.setattr(socket, "socket", refuse)
  with pytest.raises(DeskNotDurable, match="channel missing in a placed process") as raised:
    require_desk_durable(database="research.db", environ=PLACED)
  assert raised.value.epoch is None
  # A caller must not offer a retry or rebuild: no replica exists for this process to confirm on.
  assert raised.value.kind == "channel_missing"
  with pytest.raises(DeskNotDurable):
    require_desk_durable(database="research.db", environ={**PLACED, DESK_DURABILITY_SOCKET_ENV: ""})


def test_an_unplaced_process_with_no_channel_is_still_a_no_op() -> None:
  assert require_desk_durable(database="research.db", environ={"USER_DATA_DIR": "/x"}) is None


def test_a_placement_with_a_malformed_storage_id_is_a_fault_not_unplaced() -> None:
  from agent_gateway.user_identity_mapping import StorageIdentityFinding

  with pytest.raises(StorageIdentityFinding):
    require_desk_durable(database="research.db", environ={"HANK_USER_STORAGE_ID": "042"})


@pytest.mark.parametrize(
  ("environ", "expected"),
  [
    ({"USER_DATA_DIR": "/x"}, False),
    (PLACED, True),
    ({**PLACED, DESK_DURABILITY_SOCKET_ENV: "/run/d.sock"}, True),
  ],
  ids=["unplaced", "placed-channel-missing", "placed-with-channel"],
)
def test_a_replica_is_expected_for_every_placed_process_channel_or_not(environ, expected) -> None:
  # A writer that split its transaction only on the channel's presence would commit a placed
  # process's row as if unplaced when the channel never reached it.
  assert desk_durability.desk_replica_expected(environ) is expected


def test_replica_expectation_treats_a_malformed_storage_id_as_a_fault() -> None:
  from agent_gateway.user_identity_mapping import StorageIdentityFinding

  with pytest.raises(StorageIdentityFinding):
    desk_durability.desk_replica_expected({"HANK_USER_STORAGE_ID": "042"})


def test_the_autonomous_child_environment_carries_the_channel_and_no_other_purpose_does(short_dir: Path) -> None:
  from agent_gateway.child_environment import (
    AUTONOMOUS_CHILD_ENVIRONMENT, CODE_EXECUTE_ENVIRONMENT, RUN_BASH_ENVIRONMENT, filter_child_environment,
  )

  env = {DESK_DURABILITY_SOCKET_ENV: str(short_dir / "d.sock")}
  assert filter_child_environment(env, purpose=AUTONOMOUS_CHILD_ENVIRONMENT) == env
  assert filter_child_environment(env, purpose=RUN_BASH_ENVIRONMENT) == {}
  assert filter_child_environment(env, purpose=CODE_EXECUTE_ENVIRONMENT) == {}


def test_a_placed_child_launched_with_the_runtimes_projected_environment_is_confirmed_durable(
  short_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The child's side of the channel: the environment the run owner projects reaches a real process.

  The run owner's projection (`_positive_autonomous_child_env`) is applied to a placed runtime's
  environment; a separate Python process started with exactly that environment calls
  `require_desk_durable` against a live server and gets `DeskDurable`.
  """
  import subprocess
  import sys

  from agent_gateway.autonomous_runner_start import _positive_autonomous_child_env

  payload = tmp_path / "model.xlsx"
  payload.write_bytes(b"workbook")
  # The child imports the same agent_gateway this test runs, not another checkout's installed copy.
  import_root = {"PYTHONPATH": str(Path(desk_durability.__file__).parents[1])}
  # A host that is itself placed or carries a channel must not decide the outcome: the child's placement
  # identity and channel are exactly what the run owner projected, so the host's own are set to wrong
  # values and then dropped from the base environment.
  monkeypatch.setenv(DESK_DURABILITY_SOCKET_ENV, str(short_dir / "host-not-the-childs.sock"))
  monkeypatch.setenv("HANK_USER_STORAGE_ID", "9999")
  host = {name: value for name, value in os.environ.items() if name not in (DESK_DURABILITY_SOCKET_ENV, "HANK_USER_STORAGE_ID")}
  gateway_env = {**PLACED, "USER_DATA_DIR": str(tmp_path), DESK_DURABILITY_SOCKET_ENV: str(short_dir / "d.sock")}
  child_env = _positive_autonomous_child_env(
    gateway_env, provider="anthropic", profile="research_producer", deliver=False, env_projection=None,
  )
  assert child_env[DESK_DURABILITY_SOCKET_ENV] == gateway_env[DESK_DURABILITY_SOCKET_ENV]
  code = (
    "import json,sys;from agent_gateway.desk_durability import require_desk_durable;"
    f"d=require_desk_durable(files=[{str(payload)!r}],database='research.db');"
    "print(json.dumps([d.epoch,dict(d.replicated_txids)]))"
  )
  with _server(short_dir / "d.sock", lambda _line: OK):
    done = subprocess.run(
      [sys.executable, "-c", code], env={**host, **import_root, **child_env}, capture_output=True, text=True, timeout=60,
    )
  assert done.returncode == 0, done.stderr
  assert done.stdout.strip() == '[7, {"research.db": 42}]'
  missing = {name: value for name, value in child_env.items() if name != DESK_DURABILITY_SOCKET_ENV}
  failed = subprocess.run(
    [sys.executable, "-c", code], env={**host, **import_root, **missing}, capture_output=True, text=True, timeout=60,
  )
  assert failed.returncode != 0 and "channel missing in a placed process" in failed.stderr
