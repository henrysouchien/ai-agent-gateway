"""The sentinel's half of hosted child signal mediation (design Part B2).

On a placed child whose kernel has no Landlock signal scope (ABI < 6), the
child's seccomp filter hands every ``kill``, ``tkill``, ``tgkill`` and
``pidfd_open`` to this module's thread through a user-notification listener.
The thread admits a target only when its thread group descends from the child,
then performs the call itself: it never answers ``CONTINUE``, so the child's
own syscall never reaches the kernel's signal path.

The decision logic (``Judge``) reads ``/proc`` through a ``ProcView`` and holds
no kernel state, so tests drive it with a fake. ``ChildSignalSupervisor`` owns
the hand-off, the ioctl loop and the delivery.
"""

import ctypes
import errno
import fcntl
import os
import select
import signal
import socket
import sys
import threading
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Protocol

from agent_gateway import seccomp_bpf

HANDOFF_MESSAGE = b"seccomp-listener.v1"
SECCOMP_NOTIFIER_LINK = "anon_inode:seccomp notify"

_SECCOMP_GET_NOTIF_SIZES = 3

_IOC_WRITE = 1
_IOC_READ = 2
_INT32_MIN = -(2**31)
_SIGNAL_MAX = 64
_CHAIN_LIMIT = 4096


def _ioc(direction: int, number: int, size: int) -> int:
  return (direction << 30) | (size << 16) | (ord("!") << 8) | number


class _SeccompData(ctypes.Structure):
  _fields_ = [
    ("nr", ctypes.c_int32),
    ("arch", ctypes.c_uint32),
    ("instruction_pointer", ctypes.c_uint64),
    ("args", ctypes.c_uint64 * 6),
  ]


class _Notif(ctypes.Structure):
  _fields_ = [
    ("id", ctypes.c_uint64),
    ("pid", ctypes.c_uint32),
    ("flags", ctypes.c_uint32),
    ("data", _SeccompData),
  ]


class _NotifResp(ctypes.Structure):
  _fields_ = [
    ("id", ctypes.c_uint64),
    ("val", ctypes.c_int64),
    ("error", ctypes.c_int32),
    ("flags", ctypes.c_uint32),
  ]


class _NotifAddfd(ctypes.Structure):
  _fields_ = [
    ("id", ctypes.c_uint64),
    ("flags", ctypes.c_uint32),
    ("srcfd", ctypes.c_uint32),
    ("newfd", ctypes.c_uint32),
    ("newfd_flags", ctypes.c_uint32),
  ]


class _NotifSizes(ctypes.Structure):
  _fields_ = [
    ("seccomp_notif", ctypes.c_uint16),
    ("seccomp_notif_resp", ctypes.c_uint16),
    ("seccomp_data", ctypes.c_uint16),
  ]


_IOCTL_NOTIF_RECV = _ioc(_IOC_READ | _IOC_WRITE, 0, ctypes.sizeof(_Notif))
_IOCTL_NOTIF_SEND = _ioc(_IOC_READ | _IOC_WRITE, 1, ctypes.sizeof(_NotifResp))
_IOCTL_NOTIF_ID_VALID = _ioc(_IOC_WRITE, 2, ctypes.sizeof(ctypes.c_uint64))
_IOCTL_NOTIF_ADDFD = _ioc(_IOC_WRITE, 3, ctypes.sizeof(_NotifAddfd))


class ChildSignalSupervisorError(RuntimeError):
  """The mediation channel cannot be served; the child fails closed."""


class ProcView(Protocol):
  """Read access to /proc: file text by pid and name, and the live pids."""

  def read(self, pid: int, name: str) -> Optional[str]: ...

  def pids(self) -> Iterable[int]: ...


class LiveProc:
  def read(self, pid: int, name: str) -> Optional[str]:
    try:
      with open(f"/proc/{pid}/{name}", "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()
    except OSError:
      return None

  def pids(self) -> Iterable[int]:
    try:
      names = os.listdir("/proc")
    except OSError:
      return ()
    return tuple(int(name) for name in names if name.isdigit())


@dataclass(frozen=True)
class Decision:
  """What the sentinel will do for one notification.

  ``action`` is ``refuse`` (answer ``-errno``), ``process``, ``thread``,
  ``group`` or ``pidfd_open``.
  """

  action: str
  errno: int = 0
  tgid: int = 0
  tid: int = 0
  pgid: int = 0
  sig: int = 0


def _refuse(code: int) -> Decision:
  return Decision("refuse", errno=code)


def decode_pid(raw: int) -> int:
  """A pid argument: the low 32 bits of the 64-bit slot, sign-extended."""
  value = raw & 0xFFFFFFFF
  return value - (1 << 32) if value & 0x80000000 else value


def parse_stat(text: Optional[str]) -> Optional[tuple[int, int]]:
  """(ppid, pgrp) from a /proc/<pid>/stat line, read after the LAST ')'.

  The command name sits between the first '(' and the last ')' and may hold
  anything, so no field before that last ')' is trusted.
  """
  if not text:
    return None
  _, close, rest = text.rpartition(")")
  if not close:
    return None
  fields = rest.split()
  if len(fields) < 3:
    return None
  try:
    return int(fields[1]), int(fields[2])
  except ValueError:
    return None


def parse_tgid(status_text: Optional[str]) -> Optional[int]:
  if not status_text:
    return None
  for line in status_text.splitlines():
    if line.startswith("Tgid:"):
      try:
        return int(line.split(":", 1)[1].strip())
      except ValueError:
        return None
  return None


def validate_handoff(message: bytes, fds: list[int], flags: int) -> int:
  """The one listener descriptor of a well-formed hand-off, else an error.

  The caller closes ``fds`` on error; this function touches no descriptor.
  """
  if flags & getattr(socket, "MSG_CTRUNC", 0):
    raise ChildSignalSupervisorError("hand-off control data was truncated")
  if message != HANDOFF_MESSAGE:
    raise ChildSignalSupervisorError("hand-off message is not seccomp-listener.v1")
  if len(fds) != 1:
    raise ChildSignalSupervisorError("hand-off must carry exactly one descriptor")
  return fds[0]


class Judge:
  """Decides each mediated call from /proc and the child's liveness."""

  def __init__(
    self,
    proc: ProcView,
    child_pid: int,
    child_alive: Callable[[], bool],
    sentinel_pgid: int,
  ):
    self._proc = proc
    self._child_pid = child_pid
    self._child_alive = child_alive
    self._sentinel_pgid = sentinel_pgid

  def descends(self, tgid: int) -> bool:
    """Whether the parent chain of ``tgid`` reaches the live child."""
    if not self._child_alive():
      return False
    current = tgid
    for _ in range(_CHAIN_LIMIT):
      if current == self._child_pid:
        return True
      if current <= 1:
        return False
      stat = parse_stat(self._proc.read(current, "stat"))
      if stat is None:
        return False
      current = stat[0]
    return False

  def admits_process(self, tgid: int) -> bool:
    return self.descends(tgid)

  def group_verdict(self, pgid: int) -> int:
    """0 admit, else the errno to answer."""
    if not self._child_alive():
      return errno.EPERM
    if pgid <= 0 or pgid == self._sentinel_pgid:
      return errno.EPERM
    leader = parse_stat(self._proc.read(pgid, "stat"))
    if leader is not None and leader[1] == pgid:
      return 0 if self.descends(pgid) else errno.EPERM
    members = []
    for pid in self._proc.pids():
      stat = parse_stat(self._proc.read(pid, "stat"))
      if stat is not None and stat[1] == pgid:
        members.append(pid)
    if not members:
      return errno.ESRCH
    return 0 if all(self.descends(member) for member in members) else errno.EPERM

  def _thread_group(self, tid: int) -> Optional[int]:
    return parse_tgid(self._proc.read(tid, "status"))

  def decide(
    self, name: str, args: tuple[int, ...], caller_tid: int
  ) -> Decision:
    if not self._child_alive():
      return _refuse(errno.EPERM)
    if name == "kill":
      return self._decide_kill(args, caller_tid)
    if name == "tkill":
      tid, sig = decode_pid(args[0]), decode_pid(args[1])
      if tid == _INT32_MIN:
        return _refuse(errno.EPERM)
      return self._decide_thread(None, tid, sig)
    if name == "tgkill":
      tgid, tid, sig = decode_pid(args[0]), decode_pid(args[1]), decode_pid(args[2])
      if tgid == _INT32_MIN or tid == _INT32_MIN:
        return _refuse(errno.EPERM)
      return self._decide_thread(tgid, tid, sig)
    if name == "pidfd_open":
      pid = decode_pid(args[0])
      if pid == _INT32_MIN or args[1] & 0xFFFFFFFF:
        return _refuse(errno.EPERM)
      if pid <= 0:
        return _refuse(errno.EINVAL)
      tgid = self._thread_group(pid)
      if tgid is None or tgid != pid:
        return _refuse(errno.ESRCH)
      if not self.admits_process(tgid):
        return _refuse(errno.EPERM)
      return Decision("pidfd_open", tgid=tgid)
    return _refuse(errno.EPERM)

  def _decide_kill(self, args: tuple[int, ...], caller_tid: int) -> Decision:
    pid, sig = decode_pid(args[0]), decode_pid(args[1])
    if pid == _INT32_MIN or pid == -1:
      return _refuse(errno.EPERM)
    if not 0 <= sig <= _SIGNAL_MAX:
      return _refuse(errno.EINVAL)
    if pid > 0:
      tgid = self._thread_group(pid)
      if tgid is None:
        return _refuse(errno.ESRCH)
      if not self.admits_process(tgid):
        return _refuse(errno.EPERM)
      return Decision("process", tgid=tgid, sig=sig)
    if pid == 0:
      stat = parse_stat(self._proc.read(caller_tid, "stat")) if caller_tid > 0 else None
      if stat is None:
        return _refuse(errno.EPERM)
      pgid = stat[1]
    else:
      pgid = -pid
    verdict = self.group_verdict(pgid)
    if verdict:
      return _refuse(verdict)
    return Decision("group", pgid=pgid, sig=sig)

  def _decide_thread(
    self, tgid: Optional[int], tid: int, sig: int
  ) -> Decision:
    if tid <= 0:
      return _refuse(errno.EINVAL)
    if not 0 <= sig <= _SIGNAL_MAX:
      return _refuse(errno.EINVAL)
    if tgid is None or tgid <= 0:
      tgid = self._thread_group(tid)
      if tgid is None:
        return _refuse(errno.ESRCH)
    if not self.admits_process(tgid):
      return _refuse(errno.EPERM)
    return Decision("thread", tgid=tgid, tid=tid, sig=sig)


class ChildSignalSupervisor:
  """Serves the child's seccomp listener on a daemon thread."""

  def __init__(self, supervisor_end: socket.socket, child_pid: int, child_pidfd: int):
    self._socket = supervisor_end
    self._child_pidfd = child_pidfd
    self._reaped = threading.Event()
    self._listener = -1
    self._judge = Judge(
      LiveProc(), child_pid, self._child_alive, os.getpgrp()
    )
    self._thread = threading.Thread(
      target=self._serve,
      name="autonomous-child-signal-supervisor",
      daemon=True,
    )
    self.error: Optional[BaseException] = None

  def start(self) -> None:
    self._thread.start()

  def child_reaped(self) -> None:
    """The sentinel has reaped the child: every later call is refused."""
    self._reaped.set()

  def _child_alive(self) -> bool:
    if sys.platform != "linux":
      return False
    if self._reaped.is_set():
      return False
    try:
      signal.pidfd_send_signal(self._child_pidfd, 0)
    except OSError:
      return False
    return not self._reaped.is_set()

  def _serve(self) -> None:
    try:
      listener = self._receive_listener()
      if listener is None:
        return
      self._listener = listener
      try:
        self._check_sizes()
        self._loop(listener)
      except BaseException as exc:
        # Recorded before the listener closes: closing it makes the child's next mediated call
        # fail with ENOSYS, and the sentinel may read `error` as soon as that child is reaped.
        self.error = exc
      finally:
        os.close(listener)
    except BaseException as exc:  # the child fails closed when the listener closes
      self.error = exc
    finally:
      try:
        self._socket.close()
      except OSError:
        pass

  def _receive_listener(self) -> Optional[int]:
    message, fds, flags, _ = socket.recv_fds(self._socket, 64, 4)
    if not message and not fds:
      return None  # the child closed the socket without sending: no mediation
    try:
      listener = validate_handoff(message, fds, flags)
      link = os.readlink(f"/proc/self/fd/{listener}")
      if link != SECCOMP_NOTIFIER_LINK:
        raise ChildSignalSupervisorError(
          "hand-off descriptor is not a seccomp notifier"
        )
    except BaseException:
      for fd in fds:
        try:
          os.close(fd)
        except OSError:
          pass
      raise
    return listener

  @staticmethod
  def _check_sizes() -> None:
    sizes = _NotifSizes()
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(
      ctypes.c_long(seccomp_bpf.syscall_number("seccomp")),
      ctypes.c_uint(_SECCOMP_GET_NOTIF_SIZES),
      ctypes.c_uint(0),
      ctypes.byref(sizes),
    )
    if result != 0:
      raise ChildSignalSupervisorError(
        f"SECCOMP_GET_NOTIF_SIZES failed: errno {ctypes.get_errno()}"
      )
    if (
      sizes.seccomp_notif != ctypes.sizeof(_Notif)
      or sizes.seccomp_notif_resp != ctypes.sizeof(_NotifResp)
      or sizes.seccomp_data != ctypes.sizeof(_SeccompData)
    ):
      raise ChildSignalSupervisorError(
        "kernel seccomp notification sizes differ from the supervisor's structs"
      )

  def _loop(self, listener: int) -> None:
    numbers = {
      seccomp_bpf.syscall_number(name): name
      for name in ("kill", "tkill", "tgkill", "pidfd_open")
    }
    while True:
      notif = _Notif()
      try:
        fcntl.ioctl(listener, _IOCTL_NOTIF_RECV, notif)
      except InterruptedError:
        continue
      except OSError as exc:
        if exc.errno != errno.ENOENT:
          raise  # an unexpected RECV failure ends the thread; the sentinel reports `error`
        # ENOENT is the kernel's answer both for a woken notification whose task died
        # (retry) and, on kernels that report it, for a listener with no filter users
        # left. Only POLLHUP tells them apart: it is set once every task that carried
        # the filter is gone, and then nothing can send another notification.
        if self._no_filter_users(listener):
          return
        continue
      name = numbers.get(notif.data.nr)
      if name is None:
        self._reply(listener, notif.id, 0, errno.EPERM)
        continue
      args = tuple(int(value) for value in notif.data.args)
      decision = self._judge.decide(name, args, int(notif.pid))
      value, error = self._act(listener, notif.id, decision)
      self._reply(listener, notif.id, value, error)

  @staticmethod
  def _no_filter_users(listener: int) -> bool:
    poller = select.poll()
    poller.register(listener, select.POLLIN)
    return any(events & select.POLLHUP for _fd, events in poller.poll(0))

  @staticmethod
  def _reply(listener: int, notif_id: int, value: int, error: int) -> None:
    response = _NotifResp()
    response.id = notif_id
    response.val = value if not error else 0
    response.error = -error if error else 0
    response.flags = 0  # CONTINUE is never set: the sentinel acts, the child does not
    try:
      fcntl.ioctl(listener, _IOCTL_NOTIF_SEND, response)
    except OSError:
      pass  # the caller is gone

  @staticmethod
  def _still_waiting(listener: int, notif_id: int) -> bool:
    try:
      fcntl.ioctl(listener, _IOCTL_NOTIF_ID_VALID, ctypes.c_uint64(notif_id))
    except OSError:
      return False
    return True

  def _pin_process(self, tgid: int) -> int:
    """A pidfd to an admitted thread group, or an OSError to answer with."""
    if sys.platform != "linux":
      raise OSError(errno.ENOSYS, "pidfds are Linux-only")
    pidfd = os.pidfd_open(tgid)
    try:
      if not self._judge.admits_process(tgid):
        raise PermissionError(errno.EPERM, "target does not descend from the child")
      signal.pidfd_send_signal(pidfd, 0)
    except BaseException:
      os.close(pidfd)
      raise
    return pidfd

  def _act(self, listener: int, notif_id: int, decision: Decision) -> tuple[int, int]:
    """(value, errno) for the child's syscall."""
    if sys.platform != "linux":
      return 0, errno.ENOSYS
    if decision.action == "refuse":
      return 0, decision.errno
    try:
      if decision.action == "process":
        pidfd = self._pin_process(decision.tgid)
        try:
          if not self._still_waiting(listener, notif_id):
            return 0, errno.EINTR
          if decision.sig:
            signal.pidfd_send_signal(pidfd, decision.sig)
        finally:
          os.close(pidfd)
        return 0, 0
      if decision.action == "thread":
        if not self._judge.admits_process(decision.tgid):
          return 0, errno.EPERM
        if not self._still_waiting(listener, notif_id):
          return 0, errno.EINTR
        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.syscall(
          ctypes.c_long(seccomp_bpf.syscall_number("tgkill")),
          ctypes.c_int(decision.tgid),
          ctypes.c_int(decision.tid),
          ctypes.c_int(decision.sig),
        )
        return (0, 0) if result == 0 else (0, ctypes.get_errno())
      if decision.action == "group":
        verdict = self._judge.group_verdict(decision.pgid)
        if verdict:
          return 0, verdict
        if not self._still_waiting(listener, notif_id):
          return 0, errno.EINTR
        os.killpg(decision.pgid, decision.sig)
        return 0, 0
      if decision.action == "pidfd_open":
        pidfd = self._pin_process(decision.tgid)
        try:
          if not self._still_waiting(listener, notif_id):
            return 0, errno.EINTR
          addfd = _NotifAddfd()
          addfd.id = notif_id
          addfd.flags = 0
          addfd.srcfd = pidfd
          addfd.newfd = 0
          addfd.newfd_flags = os.O_CLOEXEC
          new_fd = fcntl.ioctl(listener, _IOCTL_NOTIF_ADDFD, addfd)
        finally:
          os.close(pidfd)
        return int(new_fd), 0
    except ProcessLookupError:
      return 0, errno.ESRCH
    except OSError as exc:
      return 0, exc.errno or errno.EPERM
    return 0, errno.EPERM
