"""The two `_signal_owned_process_group` cases that need Darwin's killpg on an all-zombie group.

XNU skips zombies in a process-group walk, so `killpg` on a group whose only members are exited,
unreaped processes is EPERM there; Linux returns 0. Each case stages that kernel answer for real, so
they run only on the Mac leg of the gate (`tests/LINUX_INELIGIBLE.txt`); the rest of
`test_autonomous_runner.py` runs on the EC2 box. The registry, the record shape and the autouse
subprocess fakes are that module's own.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from .test_autonomous_runner import (
  _fake_subprocess_ownership_and_event_channel,  # noqa: F401 -- the module's autouse fixture
  _private_group_record,
  _registry,
  _test_service_credential_handle,
)


@pytest.mark.skipif(
  sys.platform != "darwin",
  reason="killpg on an all-zombie group is EPERM only on Darwin (Linux returns 0)",
)
def test_signal_owned_process_group_treats_all_zombie_group_eperm_as_no_live_member(
  monkeypatch,
  tmp_path,
) -> None:
  """Darwin killpg returns EPERM on a same-uid private group whose only
  member is an exited-but-unreaped leader (XNU skips zombies in the group
  walk). That is the sentinel-zombie window before asyncio's returncode
  catches up: no live member remains, so it is not a signalling failure."""
  from agent_gateway import autonomous_runner
  from agent_gateway import autonomous_runner_start

  proc = subprocess.Popen(
    [sys.executable, "-c", "pass"],
    start_new_session=True,
  )
  pgid = proc.pid
  try:
    # Confirm the leader is a zombie without reaping it, so proc.returncode
    # stays None exactly as asyncio's lagging returncode does in production.
    deadline = time.monotonic() + 10
    while os.waitid(
      os.P_PID,
      pgid,
      os.WEXITED | os.WNOHANG | os.WNOWAIT,
    ) is None:
      assert time.monotonic() < deadline, "leader did not exit"
      time.sleep(0.01)
    assert proc.returncode is None
    # The kernel really does refuse to signal the all-zombie group.
    with pytest.raises(PermissionError):
      os.killpg(pgid, 0)

    # Staged race: the live-group lookup in _signal_owned_process_group
    # succeeded while the sentinel was still alive; the cross-check lookup
    # after EPERM is the real getpgid (ESRCH on a Darwin zombie leader).
    lookups = {"count": 0}

    def lookup_succeeds_once_then_real(pid: int) -> int:
      lookups["count"] += 1
      if lookups["count"] == 1:
        return pgid
      return os.getpgid(pid)

    monkeypatch.setattr(
      autonomous_runner,
      "_get_process_group_id",
      lookup_succeeds_once_then_real,
    )
    monkeypatch.setattr(
      autonomous_runner,
      "_signal_process_group",
      autonomous_runner_start._signal_process_group,
    )
    registry = _registry(tmp_path)

    assert registry._signal_owned_process_group(
      _private_group_record(proc),
      signal.SIGTERM,
    ) is False
    assert lookups["count"] == 2
  finally:
    proc.wait(timeout=5)
  with pytest.raises(ProcessLookupError):
    os.killpg(pgid, 0)


@pytest.mark.skipif(
  sys.platform != "darwin",
  reason="killpg on an all-zombie group is EPERM only on Darwin (Linux returns 0)",
)
def test_sentinel_startup_death_cleanup_is_terminal_and_leak_free(
  monkeypatch,
  tmp_path,
) -> None:
  import errno
  import select

  from agent_gateway import autonomous_runner
  from agent_gateway import autonomous_runner_start
  from agent_gateway.autonomous_credential_handoff import (
    AUTONOMOUS_CREDENTIAL_HANDOFF_ENV,
    AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN,
    encode_autonomous_credential_handoff,
  )
  from hank_model_transport.capability_execution import MaterializedCredential

  handoff = encode_autonomous_credential_handoff(MaterializedCredential(
    handle=_test_service_credential_handle(),
    auth_config={
      "provider": "anthropic",
      "billing_mode": "byok",
      "api_key": "startup-death-test-credential",
    },
  ))
  grandchild_pid_path = tmp_path / "startup-death-grandchild.pid"
  target_source = """
import os
import select
from pathlib import Path
import sys
import time

grandchild_source = (
    "import os, pathlib, sys, time; "
    "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); "
    "time.sleep(60)"
)
if os.fork() == 0:
    null_fd = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null_fd, fd)
    os.close(null_fd)
    os.execl(sys.executable, sys.executable, "-c", grandchild_source, sys.argv[1])
pid_path = Path(sys.argv[1])
deadline = time.monotonic() + 5
while not pid_path.exists() or not pid_path.read_text():
    if time.monotonic() >= deadline:
        raise RuntimeError("grandchild did not publish its pid")
    time.sleep(0.01)
# Deliberately never read the credential handoff from stdin; die only once it sits
# in the pipe. A child gone before the sentinel writes makes the write a broken pipe,
# which the sentinel reports as a handoff failure: under load that raced this exit
# (add-in gate 3040304308db, DEFECT-DESK 242a651fcb3d).
if not select.select([sys.stdin], [], [], 10)[0]:
    raise RuntimeError("the credential handoff never arrived")
sys.exit(3)
"""
  event_read, event_write = os.pipe()
  claim_read, claim_write = os.pipe()
  owner_read, owner_write = os.pipe()
  status_read, status_write = os.pipe()
  lease_fd = os.open(
    tmp_path / "startup-death.lease",
    os.O_RDWR | os.O_CREAT | os.O_EXCL,
    0o600,
  )
  env = dict(os.environ)
  env[AUTONOMOUS_CREDENTIAL_HANDOFF_ENV] = AUTONOMOUS_CREDENTIAL_HANDOFF_STDIN
  env["AGENT_AUTONOMOUS_EVENT_CHANNEL_FD"] = str(event_write)
  env["AGENT_AUTONOMOUS_CLAIM_BROKER_FD"] = str(claim_write)
  package_dir = Path(__file__).resolve().parents[1]
  env["PYTHONPATH"] = os.pathsep.join(
    [str(package_dir), env.get("PYTHONPATH", "")]
  ).rstrip(os.pathsep)
  proc = None
  status_pipe = None
  grandchild_pid = None
  try:
    with (tmp_path / "startup-death.log").open("wb") as log_handle:
      proc = subprocess.Popen(
        [
          sys.executable,
          "-c",
          autonomous_runner_start._OWNED_PROCESS_SENTINEL_SOURCE,
          str(autonomous_runner_start._CHILD_OUTPUT_LINE_MAX_BYTES),
          str(owner_read),
          str(lease_fd),
          "0.01",
          str(status_write),
          sys.executable,
          "-c",
          target_source,
          str(grandchild_pid_path),
        ],
        stdin=subprocess.PIPE,
        stdout=log_handle,
        stderr=log_handle,
        env=env,
        pass_fds=(event_write, claim_write, owner_read, lease_fd, status_write),
        start_new_session=True,
      )
      os.close(status_write)
      status_write = -1
      assert proc.stdin is not None
      proc.stdin.write(handoff)
      proc.stdin.close()
      status_pipe = os.fdopen(status_read, "rb")
      status_read = -1
      assert select.select([status_pipe], [], [], 10)[0], "sentinel did not report exit"
      assert json.loads(status_pipe.readline()) == {
        "kind": "exited",
        "returncode": 3,
        "version": 1,
      }
      grandchild_pid = int(grandchild_pid_path.read_text())
      assert proc.returncode is None
      os.kill(grandchild_pid, 0)

      registry = _registry(tmp_path)
      record = _private_group_record(proc)
      record.process_group_pid = None
      record.process_group_id = None
      registry._claim_owned_process_group(record)
      pgid = proc.pid
      assert record.process_group_pid == record.process_group_id == pgid

      real_signal_process_group = autonomous_runner_start._signal_process_group
      lookups = 0
      signal_errnos = []

      def lookup_then_close_lifeline(pid: int) -> int:
        nonlocal owner_write, lookups
        genuine_pgid = os.getpgid(pid)
        lookups += 1
        if lookups == 1:
          assert owner_write is not None
          os.close(owner_write)
          owner_write = None
          deadline = time.monotonic() + 5
          while os.waitid(
            os.P_PID,
            pid,
            os.WEXITED | os.WNOHANG | os.WNOWAIT,
          ) is None:
            assert time.monotonic() < deadline, "sentinel did not become a zombie"
            time.sleep(0.01)
          assert proc.returncode is None
        return genuine_pgid

      def record_real_signal_errno(process_group_id: int, signal_number: int) -> None:
        try:
          real_signal_process_group(process_group_id, signal_number)
        except PermissionError as exc:
          signal_errnos.append(exc.errno)
          raise

      # Schedule event-loop lag between the genuine lookup and signal, closing
      # the lifeline first as _terminate_owned_process does. No syscall result
      # is fabricated: the unstaged race measured 0/40 on this host.
      # The autouse fixture passes real pids through, but its runner overrides
      # mask start-module patches; replace both with these call-through wrappers.
      for module in (autonomous_runner_start, autonomous_runner):
        monkeypatch.setattr(module, "_get_process_group_id", lookup_then_close_lifeline)
        monkeypatch.setattr(module, "_signal_process_group", record_real_signal_errno)

      assert registry._signal_owned_process_group(record, signal.SIGKILL) is False
      assert signal_errnos == [errno.EPERM]
      # monitor_owner -> terminate_owned_group self-kills the sentinel with
      # SIGKILL after its grace period (autonomous_runner_start.py:444-473).
      assert proc.wait(timeout=5) == -signal.SIGKILL
      deadline = time.monotonic() + 5
      while True:
        try:
          os.kill(grandchild_pid, 0)
        except ProcessLookupError:
          break
        assert time.monotonic() < deadline, "owned grandchild survived cleanup"
        time.sleep(0.01)
      with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
  finally:
    if owner_write is not None:
      os.close(owner_write)
    try:
      if proc is not None:
        try:
          os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
          pass
      if grandchild_pid is None and grandchild_pid_path.exists():
        raw_pid = grandchild_pid_path.read_text()
        if raw_pid:
          grandchild_pid = int(raw_pid)
      if grandchild_pid is not None:
        try:
          os.kill(grandchild_pid, signal.SIGKILL)
        except ProcessLookupError:
          pass
      if proc is not None:
        try:
          proc.kill()
        except ProcessLookupError:
          pass
        proc.wait(timeout=5)
    finally:
      if proc is not None and proc.stdin is not None:
        proc.stdin.close()
      if status_pipe is not None:
        status_pipe.close()
      for fd in (
        event_read,
        event_write,
        claim_read,
        claim_write,
        owner_read,
        lease_fd,
        status_read,
        status_write,
      ):
        if fd < 0:
          continue
        try:
          os.close(fd)
        except OSError:
          pass
