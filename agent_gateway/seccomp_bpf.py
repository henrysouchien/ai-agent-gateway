"""One seccomp-bpf assembler and installer for filters built from rules.

A program is a list of rules, each naming a syscall, optional conditions on its
arguments and an action. The first matching rule decides; a syscall no rule
names is allowed. The program opens with an architecture prologue: a foreign
audit architecture is refused with ``EPERM`` and, on x86_64, so is any syscall
number carrying ``__X32_SYSCALL_BIT`` (x32 calls report the x86_64 audit
architecture, so a number-matched rule would never see them).

Conditions compare the low 32 bits of an argument, except ``arg_nonzero64``,
which a pointer argument needs: a valid pointer can have zero low bits.
Only aarch64 and x86_64 are built; any other architecture raises
``SeccompUnavailable``. Installation goes through ``seccomp(2)`` under an
already-set ``PR_SET_NO_NEW_PRIVS``.
"""
from __future__ import annotations

import ctypes
import errno as _errno
import platform
import struct
import sys
from dataclasses import dataclass
from typing import Sequence

SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_USER_NOTIF = 0x7FC00000
SECCOMP_RET_ALLOW = 0x7FFF0000

SECCOMP_SET_MODE_FILTER = 1
SECCOMP_FILTER_FLAG_NEW_LISTENER = 1 << 3
SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV = 1 << 5

_BPF_LD_W_ABS = 0x20
_BPF_ALU_AND_K = 0x54
_BPF_JMP_JEQ_K = 0x15
_BPF_JMP_JSET_K = 0x45
_BPF_RET_K = 0x06

_AUDIT_ARCH_AARCH64 = 0xC00000B7
_AUDIT_ARCH_X86_64 = 0xC000003E
_X32_SYSCALL_BIT = 0x40000000

_OFFSET_NR = 0
_OFFSET_ARCH = 4
_OFFSET_ARGS = 16
_MAX_INSTRUCTIONS = 4096
_MAX_JUMP = 255

_SYSCALLS: dict[str, dict[str, int]] = {
  "aarch64": {
    "fcntl": 25,
    "ioctl": 29,
    "ioprio_set": 30,
    "truncate": 45,
    "openat": 56,
    "ptrace": 117,
    "sched_setparam": 118,
    "sched_setscheduler": 119,
    "sched_setaffinity": 122,
    "kill": 129,
    "tkill": 130,
    "tgkill": 131,
    "rt_sigqueueinfo": 138,
    "setpriority": 140,
    "rt_tgsigqueueinfo": 240,
    "prlimit64": 261,
    "process_vm_readv": 270,
    "process_vm_writev": 271,
    "sched_setattr": 274,
    "seccomp": 277,
    "pidfd_send_signal": 424,
    "io_uring_setup": 425,
    "pidfd_open": 434,
    "openat2": 437,
  },
  "x86_64": {
    "ioctl": 16,
    "open": 2,
    "kill": 62,
    "fcntl": 72,
    "truncate": 76,
    "ptrace": 101,
    "rt_sigqueueinfo": 129,
    "setpriority": 141,
    "sched_setparam": 142,
    "sched_setscheduler": 144,
    "tkill": 200,
    "sched_setaffinity": 203,
    "tgkill": 234,
    "ioprio_set": 251,
    "openat": 257,
    "rt_tgsigqueueinfo": 297,
    "prlimit64": 302,
    "process_vm_readv": 310,
    "process_vm_writev": 311,
    "sched_setattr": 314,
    "seccomp": 317,
    "pidfd_send_signal": 424,
    "io_uring_setup": 425,
    "pidfd_open": 434,
    "openat2": 437,
  },
}
_AUDIT_ARCH = {"aarch64": _AUDIT_ARCH_AARCH64, "x86_64": _AUDIT_ARCH_X86_64}
_ARCH_ALIASES = {"arm64": "aarch64", "amd64": "x86_64"}


class SeccompUnavailable(RuntimeError):
  """A seccomp facility this program needs is not available here."""


def running_architecture() -> str:
  machine = platform.machine().strip().lower()
  machine = _ARCH_ALIASES.get(machine, machine)
  if machine not in _SYSCALLS:
    raise SeccompUnavailable(f"seccomp: unsupported architecture {machine!r}")
  return machine


def _architecture(arch: str | None) -> str:
  if arch is None:
    return running_architecture()
  if arch not in _SYSCALLS:
    raise SeccompUnavailable(f"seccomp: unsupported architecture {arch!r}")
  return arch


def has_syscall(name: str, *, arch: str | None = None) -> bool:
  return name in _SYSCALLS[_architecture(arch)]


def syscall_number(name: str, *, arch: str | None = None) -> int:
  """The number of syscall ``name`` on the running architecture (or ``arch``)."""
  architecture = _architecture(arch)
  try:
    return _SYSCALLS[architecture][name]
  except KeyError:
    raise SeccompUnavailable(f"seccomp: syscall {name!r} is unknown on {architecture}") from None


def errno_action(error_number: int) -> int:
  return SECCOMP_RET_ERRNO | (error_number & 0xFFFF)


@dataclass(frozen=True, slots=True)
class Condition:
  """One test on syscall argument ``index``; ``kind`` picks how ``mask``/``value`` apply."""

  index: int
  kind: str
  value: int = 0
  mask: int = 0xFFFFFFFF

  def __post_init__(self) -> None:
    if not 0 <= self.index <= 5:
      raise ValueError("seccomp argument index must be 0..5")
    if self.kind not in {"eq", "ne", "mask_eq", "mask_set", "nonzero64"}:
      raise ValueError(f"unknown seccomp condition {self.kind!r}")


def arg_eq(index: int, value: int) -> Condition:
  return Condition(index, "eq", value & 0xFFFFFFFF)


def arg_ne(index: int, value: int) -> Condition:
  return Condition(index, "ne", value & 0xFFFFFFFF)


def arg_mask_eq(index: int, mask: int, value: int) -> Condition:
  """``(low32 & mask) == value``."""
  return Condition(index, "mask_eq", value & 0xFFFFFFFF, mask & 0xFFFFFFFF)


def arg_mask_set(index: int, mask: int) -> Condition:
  """``low32 & mask != 0``."""
  return Condition(index, "mask_set", 0, mask & 0xFFFFFFFF)


def arg_nonzero64(index: int) -> Condition:
  """The whole 64-bit argument is not zero (a non-NULL pointer)."""
  return Condition(index, "nonzero64")


@dataclass(frozen=True, slots=True)
class Rule:
  """``action`` applies to ``syscall`` when every condition holds."""

  syscall: str
  action: int
  conditions: tuple[Condition, ...] = ()


@dataclass(frozen=True, slots=True)
class Program:
  """Assembled classic-BPF instructions as ``(code, jt, jf, k)``."""

  instructions: tuple[tuple[int, int, int, int], ...]

  def to_bytes(self) -> bytes:
    return b"".join(struct.pack("=HBBI", *instruction) for instruction in self.instructions)


# During assembly a jump field holds _FAIL, replaced by the distance to the end of its rule.
_FAIL = -1


def _arg_offset(index: int, *, high: bool = False) -> int:
  # Both supported architectures are little-endian: the low half comes first.
  return _OFFSET_ARGS + 8 * index + (4 if high else 0)


def _rule_body(rule: Rule, arch: str) -> list[list[int]]:
  body: list[list[int]] = [
    [_BPF_LD_W_ABS, 0, 0, _OFFSET_NR],
    [_BPF_JMP_JEQ_K, 0, _FAIL, syscall_number(rule.syscall, arch=arch)],
  ]
  for condition in rule.conditions:
    low = _arg_offset(condition.index)
    if condition.kind == "nonzero64":
      body += [
        [_BPF_LD_W_ABS, 0, 0, low],
        [_BPF_JMP_JEQ_K, 0, 2, 0],
        [_BPF_LD_W_ABS, 0, 0, _arg_offset(condition.index, high=True)],
        [_BPF_JMP_JEQ_K, _FAIL, 0, 0],
      ]
      continue
    body.append([_BPF_LD_W_ABS, 0, 0, low])
    if condition.kind == "eq":
      body.append([_BPF_JMP_JEQ_K, 0, _FAIL, condition.value])
    elif condition.kind == "ne":
      body.append([_BPF_JMP_JEQ_K, _FAIL, 0, condition.value])
    elif condition.kind == "mask_eq":
      body.append([_BPF_ALU_AND_K, 0, 0, condition.mask])
      body.append([_BPF_JMP_JEQ_K, 0, _FAIL, condition.value])
    else:
      body.append([_BPF_JMP_JSET_K, 0, _FAIL, condition.mask])
  body.append([_BPF_RET_K, 0, 0, rule.action & 0xFFFFFFFF])
  for position, instruction in enumerate(body):
    for field in (1, 2):
      if instruction[field] == _FAIL:
        distance = len(body) - (position + 1)
        if distance > _MAX_JUMP:
          raise ValueError("seccomp rule is too long for one BPF jump")
        instruction[field] = distance
  return body


def assemble(rules: Sequence[Rule], *, arch: str | None = None) -> Program:
  """Build a program: architecture prologue, then ``rules`` in order, else allow."""
  architecture = _architecture(arch)
  eperm = errno_action(_errno.EPERM)
  instructions: list[list[int]] = [
    [_BPF_LD_W_ABS, 0, 0, _OFFSET_ARCH],
    [_BPF_JMP_JEQ_K, 1, 0, _AUDIT_ARCH[architecture]],
    [_BPF_RET_K, 0, 0, eperm],
  ]
  if architecture == "x86_64":
    instructions += [
      [_BPF_LD_W_ABS, 0, 0, _OFFSET_NR],
      [_BPF_JMP_JSET_K, 0, 1, _X32_SYSCALL_BIT],
      [_BPF_RET_K, 0, 0, eperm],
    ]
  for rule in rules:
    instructions += _rule_body(rule, architecture)
  instructions.append([_BPF_RET_K, 0, 0, SECCOMP_RET_ALLOW])
  if len(instructions) > _MAX_INSTRUCTIONS:
    raise ValueError("seccomp program exceeds the kernel's instruction limit")
  return Program(tuple((code, jt, jf, k) for code, jt, jf, k in instructions))


class _SockFilter(ctypes.Structure):
  _fields_ = [
    ("code", ctypes.c_uint16),
    ("jt", ctypes.c_uint8),
    ("jf", ctypes.c_uint8),
    ("k", ctypes.c_uint32),
  ]


class _SockFprog(ctypes.Structure):
  _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(_SockFilter))]


def install(program: Program, *, flags: int = 0) -> int | None:
  """Install ``program`` on this thread through ``seccomp(2)``.

  ``PR_SET_NO_NEW_PRIVS`` must already be set. With
  ``SECCOMP_FILTER_FLAG_NEW_LISTENER`` the notification descriptor is returned;
  otherwise None. Any failure raises ``SeccompUnavailable`` naming the step.
  """
  if sys.platform != "linux":
    raise SeccompUnavailable("seccomp: requires Linux")
  number = syscall_number("seccomp")
  try:
    libc = ctypes.CDLL(None, use_errno=True)
  except OSError as exc:
    raise SeccompUnavailable(f"seccomp: libc unavailable: {exc}") from exc
  libc.syscall.restype = ctypes.c_long
  filters = (_SockFilter * len(program.instructions))(
    *(_SockFilter(*instruction) for instruction in program.instructions)
  )
  fprog = _SockFprog(len(program.instructions), filters)
  ctypes.set_errno(0)
  result = int(
    libc.syscall(
      ctypes.c_long(number),
      ctypes.c_ulong(SECCOMP_SET_MODE_FILTER),
      ctypes.c_ulong(flags),
      ctypes.byref(fprog),
    )
  )
  if result < 0:
    error_number = ctypes.get_errno()
    detail = _errno.errorcode.get(error_number, str(error_number))
    raise SeccompUnavailable(
      f"seccomp(SET_MODE_FILTER, flags={flags:#x}) failed: {detail}"
    )
  if flags & SECCOMP_FILTER_FLAG_NEW_LISTENER:
    return result
  return None
