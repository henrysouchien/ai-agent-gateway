import errno
import os
import socket
import sys

import pytest

from agent_gateway.child_signal_supervisor import (
  HANDOFF_MESSAGE,
  ChildSignalSupervisor,
  ChildSignalSupervisorError,
  Judge,
  decode_pid,
  parse_stat,
  parse_tgid,
  validate_handoff,
)

SENTINEL = 50
CHILD = 100


class FakeProc:
  def __init__(self):
    self.stats = {}
    self.statuses = {}

  def add(self, pid, ppid, pgrp, comm="proc", tgid=None):
    self.stats[pid] = f"{pid} ({comm}) S {ppid} {pgrp} {pgrp} 0 -1 4194304"
    self.statuses[pid] = f"Name:\t{comm}\nTgid:\t{tgid if tgid is not None else pid}\nPid:\t{pid}\n"

  def read(self, pid, name):
    return (self.stats if name == "stat" else self.statuses).get(pid)

  def pids(self):
    return tuple(self.stats)


def make_judge(proc, alive=True):
  state = {"alive": alive}
  judge = Judge(proc, CHILD, lambda: state["alive"], SENTINEL)
  return judge, state


def tree():
  proc = FakeProc()
  proc.add(1, 0, 1)
  proc.add(10, 1, 10, "gateway")
  proc.add(SENTINEL, 1, SENTINEL, "sentinel")
  proc.add(CHILD, SENTINEL, SENTINEL, "child")
  proc.add(200, CHILD, 200, "descendant")
  proc.add(201, 200, 200, "grandchild")
  proc.add(300, SENTINEL, SENTINEL, "sibling")
  return proc


def kill(judge, pid, sig=15, caller=CHILD):
  return judge.decide("kill", (pid & 0xFFFFFFFF, sig, 0, 0, 0, 0), caller)


def test_descendant_and_child_itself_are_admitted():
  judge, _ = make_judge(tree())
  assert kill(judge, 200).action == "process"
  assert kill(judge, 201).tgid == 201
  assert kill(judge, CHILD).action == "process"


def test_ancestor_sibling_and_unrelated_are_refused():
  judge, _ = make_judge(tree())
  for pid in (SENTINEL, 10, 300, 1):
    decision = kill(judge, pid)
    assert (decision.action, decision.errno) == ("refuse", errno.EPERM)


def test_missing_target_is_esrch():
  judge, _ = make_judge(tree())
  assert kill(judge, 999).errno == errno.ESRCH


def test_thread_of_an_ancestor_is_refused_and_thread_of_descendant_admitted():
  proc = tree()
  proc.add(11, 1, 10, "gateway-thread", tgid=10)
  proc.add(202, CHILD, 200, "desc-thread", tgid=200)
  judge, _ = make_judge(proc)
  refused = judge.decide("tkill", (11, 15, 0, 0, 0, 0), CHILD)
  assert (refused.action, refused.errno) == ("refuse", errno.EPERM)
  refused = judge.decide("tgkill", (0, 11, 15, 0, 0, 0), CHILD)
  assert refused.errno == errno.EPERM
  # a kill() naming a thread id is judged by that thread's group
  assert kill(judge, 11).errno == errno.EPERM
  admitted = judge.decide("tkill", (202, 15, 0, 0, 0, 0), CHILD)
  assert (admitted.action, admitted.tgid, admitted.tid) == ("thread", 200, 202)
  admitted = judge.decide("tgkill", (0, 202, 15, 0, 0, 0), CHILD)
  assert admitted.tgid == 200


def test_comm_cannot_forge_the_parent_pid():
  proc = tree()
  proc.add(400, 10, 10, "x) S 100")
  proc.stats[400] = "400 (x) S 100 ) S 10 10 10 0 -1"
  assert parse_stat(proc.stats[400]) == (10, 10)
  judge, _ = make_judge(proc)
  assert kill(judge, 400).errno == errno.EPERM


def test_group_led_by_descendant_is_admitted():
  judge, _ = make_judge(tree())
  decision = kill(judge, -200)
  assert (decision.action, decision.pgid) == ("group", 200)
  # kill(0) from a descendant that leads its own group
  assert kill(judge, 0, caller=200).pgid == 200


def test_sentinels_own_group_is_refused():
  judge, _ = make_judge(tree())
  assert kill(judge, 0, caller=CHILD).errno == errno.EPERM
  assert kill(judge, -SENTINEL).errno == errno.EPERM
  assert kill(judge, -10).errno == errno.EPERM


def test_leaderless_descendant_group_is_admitted_by_scan():
  proc = tree()
  proc.add(500, 200, 777, "member")
  judge, _ = make_judge(proc)
  assert kill(judge, -777).pgid == 777


def test_leaderless_group_with_no_live_member_is_esrch():
  judge, _ = make_judge(tree())
  assert kill(judge, -777).errno == errno.ESRCH


def test_leaderless_group_with_foreign_member_is_refused():
  proc = tree()
  proc.add(500, 10, 777, "foreign")
  judge, _ = make_judge(proc)
  assert kill(judge, -777).errno == errno.EPERM


def test_after_reap_everything_is_refused():
  judge, state = make_judge(tree())
  assert kill(judge, 200).action == "process"
  state["alive"] = False
  assert kill(judge, 200).errno == errno.EPERM
  assert kill(judge, -200).errno == errno.EPERM
  assert judge.decide("tkill", (200, 15, 0, 0, 0, 0), CHILD).errno == errno.EPERM
  assert judge.decide("pidfd_open", (200, 0, 0, 0, 0, 0), CHILD).errno == errno.EPERM
  assert not judge.admits_process(200)


def test_int_min_and_all_processes_are_refused():
  judge, _ = make_judge(tree())
  assert decode_pid(0x80000000) == -(2**31)
  assert decode_pid(0xFFFFFFFF) == -1
  assert kill(judge, -(2**31)).errno == errno.EPERM
  assert kill(judge, -1).errno == errno.EPERM
  assert judge.decide("tkill", (0x80000000, 15, 0, 0, 0, 0), CHILD).errno == errno.EPERM
  assert judge.decide("tgkill", (200, 0x80000000, 15, 0, 0, 0), CHILD).errno == errno.EPERM
  # upper 32 bits of the 64-bit slot are ignored
  assert judge.decide("kill", (0xFFFFFFFF00000000 | 200, 15, 0, 0, 0, 0), CHILD).tgid == 200


def test_pidfd_open_is_judged_and_needs_a_thread_group_leader():
  proc = tree()
  proc.add(202, CHILD, 200, "desc-thread", tgid=200)
  judge, _ = make_judge(proc)
  assert judge.decide("pidfd_open", (200, 0, 0, 0, 0, 0), CHILD).action == "pidfd_open"
  assert judge.decide("pidfd_open", (202, 0, 0, 0, 0, 0), CHILD).errno == errno.ESRCH
  assert judge.decide("pidfd_open", (10, 0, 0, 0, 0, 0), CHILD).errno == errno.EPERM
  assert judge.decide("pidfd_open", (200, 1, 0, 0, 0, 0), CHILD).errno == errno.EPERM


def test_bad_signal_number_is_einval():
  judge, _ = make_judge(tree())
  assert kill(judge, 200, sig=65).errno == errno.EINVAL
  assert kill(judge, 200, sig=0).sig == 0


def test_parse_helpers_reject_malformed_text():
  assert parse_stat(None) is None
  assert parse_stat("no parens") is None
  assert parse_stat("1 (a) S x y") is None
  assert parse_tgid("Name:\tx\n") is None
  assert parse_tgid("Tgid:\t42\n") == 42


def test_malformed_handoff_messages_are_rejected():
  assert validate_handoff(HANDOFF_MESSAGE, [7], 0) == 7
  with pytest.raises(ChildSignalSupervisorError):
    validate_handoff(b"seccomp-listener.v2", [7], 0)
  with pytest.raises(ChildSignalSupervisorError):
    validate_handoff(HANDOFF_MESSAGE, [], 0)
  with pytest.raises(ChildSignalSupervisorError):
    validate_handoff(HANDOFF_MESSAGE, [7, 8], 0)
  with pytest.raises(ChildSignalSupervisorError):
    validate_handoff(HANDOFF_MESSAGE, [7], socket.MSG_CTRUNC)


@pytest.mark.skipif(sys.platform != "linux", reason="seqpacket fd passing is Linux")
def test_supervisor_stops_on_a_descriptor_that_is_not_a_notifier():
  supervisor_end, child_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  read_end, write_end = os.pipe()
  try:
    supervisor = ChildSignalSupervisor(supervisor_end, os.getpid(), -1)
    supervisor.start()
    socket.send_fds(child_end, [HANDOFF_MESSAGE], [read_end])
    supervisor._thread.join(timeout=10)
    assert not supervisor._thread.is_alive()
    assert isinstance(supervisor.error, ChildSignalSupervisorError)
  finally:
    for fd in (read_end, write_end):
      os.close(fd)
    child_end.close()


@pytest.mark.skipif(sys.platform != "linux", reason="seqpacket fd passing is Linux")
def test_supervisor_stops_quietly_when_the_child_closes_unused():
  supervisor_end, child_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  supervisor = ChildSignalSupervisor(supervisor_end, os.getpid(), -1)
  supervisor.start()
  child_end.close()
  supervisor._thread.join(timeout=10)
  assert not supervisor._thread.is_alive()
  assert supervisor.error is None


class _RecvStub:
  """The owner's ioctl call shape: ``ioctl(listener, request, buffer)`` raising ENOENT."""

  def __init__(self, on_call):
    self.calls = 0
    self._on_call = on_call

  def ioctl(self, listener, request, buffer):
    self.calls += 1
    self._on_call(self.calls)
    raise OSError(errno.ENOENT, "No such file or directory")


@pytest.mark.skipif(sys.platform != "linux", reason="seccomp notification is Linux")
def test_recv_loop_leaves_on_enoent_once_the_listener_reports_hangup(monkeypatch):
  from agent_gateway import child_signal_supervisor

  # A pipe's read end reports POLLHUP once the write end is closed, as the seccomp listener
  # does once no task carries the filter any more.
  listener, write_end = os.pipe()
  os.close(write_end)
  stub = _RecvStub(lambda _call: None)
  monkeypatch.setattr(child_signal_supervisor, "fcntl", stub)
  supervisor_end, child_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  try:
    supervisor = ChildSignalSupervisor(supervisor_end, os.getpid(), -1)
    supervisor._loop(listener)
  finally:
    os.close(listener)
    supervisor_end.close()
    child_end.close()
  assert stub.calls == 1


@pytest.mark.skipif(sys.platform != "linux", reason="seccomp notification is Linux")
def test_recv_loop_retries_enoent_while_the_listener_has_no_hangup(monkeypatch):
  from agent_gateway import child_signal_supervisor

  listener, write_end = os.pipe()
  open_ends = [write_end]

  def hang_up_on_third_call(call):
    if call == 3:
      os.close(open_ends.pop())

  stub = _RecvStub(hang_up_on_third_call)
  monkeypatch.setattr(child_signal_supervisor, "fcntl", stub)
  supervisor_end, child_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  try:
    supervisor = ChildSignalSupervisor(supervisor_end, os.getpid(), -1)
    supervisor._loop(listener)
  finally:
    for fd in (listener, *open_ends):
      os.close(fd)
    supervisor_end.close()
    child_end.close()
  assert stub.calls == 3


@pytest.mark.skipif(sys.platform != "linux", reason="seccomp notification is Linux")
def test_recv_loop_fails_on_an_unexpected_errno(monkeypatch):
  from agent_gateway import child_signal_supervisor

  class Stub:
    @staticmethod
    def ioctl(listener, request, buffer):
      raise OSError(errno.EBADF, "Bad file descriptor")

  monkeypatch.setattr(child_signal_supervisor, "fcntl", Stub)
  supervisor_end, child_end = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  try:
    supervisor = ChildSignalSupervisor(supervisor_end, os.getpid(), -1)
    with pytest.raises(OSError) as raised:
      supervisor._loop(-1)
  finally:
    supervisor_end.close()
    child_end.close()
  assert raised.value.errno == errno.EBADF
