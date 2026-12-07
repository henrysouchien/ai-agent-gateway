import errno
import struct

import pytest

from agent_gateway import seccomp_bpf as bpf

AARCH64 = 0xC00000B7
X86_64 = 0xC000003E
X32_BIT = 0x40000000
ALLOW = bpf.SECCOMP_RET_ALLOW
EPERM = bpf.errno_action(errno.EPERM)
NOTIFY = bpf.SECCOMP_RET_USER_NOTIF


def _run(program: bpf.Program, *, arch: int, nr: int, args: tuple[int, ...] = ()) -> int:
  """Interpret the classic-BPF program over one synthetic ``seccomp_data``."""
  padded = tuple(args) + (0,) * (6 - len(args))
  data = struct.pack("=IIQ6Q", nr, arch, 0, *padded)
  accumulator = 0
  counter = 0
  instructions = program.instructions
  while True:
    code, jt, jf, k = instructions[counter]
    counter += 1
    if code == 0x20:
      (accumulator,) = struct.unpack_from("=I", data, k)
    elif code == 0x54:
      accumulator &= k
    elif code == 0x15:
      counter += jt if accumulator == k else jf
    elif code == 0x45:
      counter += jt if accumulator & k else jf
    elif code == 0x06:
      return k
    else:
      raise AssertionError(f"unexpected opcode {code:#x}")


def _x86(rules: list[bpf.Rule]) -> bpf.Program:
  return bpf.assemble(rules, arch="x86_64")


def _arm(rules: list[bpf.Rule]) -> bpf.Program:
  return bpf.assemble(rules, arch="aarch64")


def test_syscall_numbers_are_the_architectures_own() -> None:
  assert bpf.syscall_number("kill", arch="x86_64") == 62
  assert bpf.syscall_number("kill", arch="aarch64") == 129
  assert bpf.syscall_number("prlimit64", arch="x86_64") == 302
  assert bpf.syscall_number("prlimit64", arch="aarch64") == 261
  assert bpf.syscall_number("pidfd_open", arch="x86_64") == bpf.syscall_number(
    "pidfd_open", arch="aarch64"
  ) == 434
  assert bpf.syscall_number("seccomp", arch="x86_64") == 317
  assert bpf.syscall_number("seccomp", arch="aarch64") == 277
  assert bpf.has_syscall("open", arch="x86_64")
  assert not bpf.has_syscall("open", arch="aarch64")


def test_unknown_syscall_and_architecture_are_named_refusals() -> None:
  with pytest.raises(bpf.SeccompUnavailable, match="open"):
    bpf.syscall_number("open", arch="aarch64")
  with pytest.raises(bpf.SeccompUnavailable, match="riscv64"):
    bpf.assemble([], arch="riscv64")
  with pytest.raises(bpf.SeccompUnavailable, match="riscv64"):
    bpf.syscall_number("kill", arch="riscv64")


def test_unsupported_running_architecture_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(bpf.platform, "machine", lambda: "riscv64")
  with pytest.raises(bpf.SeccompUnavailable, match="riscv64"):
    bpf.syscall_number("kill")
  with pytest.raises(bpf.SeccompUnavailable, match="riscv64"):
    bpf.assemble([])


def test_program_shape_and_serialization() -> None:
  empty = _arm([])
  assert empty.instructions == (
    (0x20, 0, 0, 4),
    (0x15, 1, 0, AARCH64),
    (0x06, 0, 0, EPERM),
    (0x06, 0, 0, ALLOW),
  )
  assert len(empty.to_bytes()) == 8 * len(empty.instructions)
  code, jt, jf, k = struct.unpack("=HBBI", empty.to_bytes()[8:16])
  assert (code, jt, jf, k) == (0x15, 1, 0, AARCH64)

  x86_empty = _x86([])
  assert x86_empty.instructions[:6] == (
    (0x20, 0, 0, 4),
    (0x15, 1, 0, X86_64),
    (0x06, 0, 0, EPERM),
    (0x20, 0, 0, 0),
    (0x45, 0, 1, X32_BIT),
    (0x06, 0, 0, EPERM),
  )


@pytest.mark.parametrize(("build", "arch"), ((_arm, AARCH64), (_x86, X86_64)))
def test_foreign_audit_architecture_is_refused_even_for_unlisted_syscalls(build, arch) -> None:
  program = build([bpf.Rule("ptrace", EPERM)])
  foreign = X86_64 if arch == AARCH64 else AARCH64
  assert _run(program, arch=foreign, nr=0) == EPERM
  assert _run(program, arch=0x40000028, nr=3) == EPERM


def test_x32_numbers_are_refused_on_x86_64_only() -> None:
  program = _x86([bpf.Rule("ptrace", EPERM)])
  assert _run(program, arch=X86_64, nr=X32_BIT | 62) == EPERM
  assert _run(program, arch=X86_64, nr=X32_BIT) == EPERM
  assert _run(program, arch=X86_64, nr=62) == ALLOW
  arm = _arm([bpf.Rule("ptrace", EPERM)])
  assert _run(arm, arch=AARCH64, nr=X32_BIT | 117) == ALLOW


def test_rules_match_by_number_and_the_first_match_decides() -> None:
  program = _x86([
    bpf.Rule("kill", EPERM, (bpf.arg_eq(0, -1),)),
    bpf.Rule("kill", NOTIFY),
    bpf.Rule("ptrace", EPERM),
  ])
  kill = bpf.syscall_number("kill", arch="x86_64")
  assert _run(program, arch=X86_64, nr=kill, args=(0xFFFFFFFF,)) == EPERM
  # Only the low 32 bits are compared: a 64-bit value with the same low half matches.
  assert _run(program, arch=X86_64, nr=kill, args=(0xFFFFFFFF_FFFFFFFF,)) == EPERM
  assert _run(program, arch=X86_64, nr=kill, args=(0x1_FFFFFFFF,)) == EPERM
  assert _run(program, arch=X86_64, nr=kill, args=(1234,)) == NOTIFY
  assert _run(program, arch=X86_64, nr=kill, args=(0,)) == NOTIFY
  assert _run(program, arch=X86_64, nr=bpf.syscall_number("ptrace", arch="x86_64")) == EPERM
  assert _run(program, arch=X86_64, nr=39) == ALLOW


def test_ne_requires_every_condition_to_hold() -> None:
  program = _arm([
    bpf.Rule("sched_setattr", EPERM, (bpf.arg_ne(0, 0),)),
    bpf.Rule("prlimit64", EPERM, (bpf.arg_ne(0, 0), bpf.arg_nonzero64(2))),
  ])
  setattr_nr = bpf.syscall_number("sched_setattr", arch="aarch64")
  prlimit = bpf.syscall_number("prlimit64", arch="aarch64")
  assert _run(program, arch=AARCH64, nr=setattr_nr, args=(77,)) == EPERM
  assert _run(program, arch=AARCH64, nr=setattr_nr, args=(0,)) == ALLOW
  assert _run(program, arch=AARCH64, nr=prlimit, args=(77, 7, 0xDEAD)) == EPERM
  # Reading another process's limits (no new limit) and setting one's own stay allowed.
  assert _run(program, arch=AARCH64, nr=prlimit, args=(77, 7, 0)) == ALLOW
  assert _run(program, arch=AARCH64, nr=prlimit, args=(0, 7, 0xDEAD)) == ALLOW


def test_nonzero64_sees_a_pointer_whose_low_half_is_zero() -> None:
  program = _arm([bpf.Rule("prlimit64", EPERM, (bpf.arg_nonzero64(2),))])
  prlimit = bpf.syscall_number("prlimit64", arch="aarch64")
  assert _run(program, arch=AARCH64, nr=prlimit, args=(1, 7, 0x7F00_0000_0000)) == EPERM
  assert _run(program, arch=AARCH64, nr=prlimit, args=(1, 7, 0x1_0000_0000)) == EPERM
  assert _run(program, arch=AARCH64, nr=prlimit, args=(1, 7, 8)) == EPERM
  assert _run(program, arch=AARCH64, nr=prlimit, args=(1, 7, 0)) == ALLOW


def test_mask_conditions_select_read_only_truncating_opens() -> None:
  o_accmode, o_trunc, o_wronly, o_rdwr = 3, 0o1000, 1, 2
  program = _x86([
    bpf.Rule(
      "openat",
      bpf.errno_action(errno.EACCES),
      (bpf.arg_mask_eq(2, o_accmode, 0), bpf.arg_mask_set(2, o_trunc)),
    ),
  ])
  openat = bpf.syscall_number("openat", arch="x86_64")
  refused = bpf.errno_action(errno.EACCES)
  assert _run(program, arch=X86_64, nr=openat, args=(0, 0, o_trunc)) == refused
  assert _run(program, arch=X86_64, nr=openat, args=(0, 0, o_trunc | 0o100)) == refused
  assert _run(program, arch=X86_64, nr=openat, args=(0, 0, 0)) == ALLOW
  assert _run(program, arch=X86_64, nr=openat, args=(0, 0, o_trunc | o_wronly)) == ALLOW
  assert _run(program, arch=X86_64, nr=openat, args=(0, 0, o_trunc | o_rdwr)) == ALLOW


def test_equality_on_a_command_argument() -> None:
  program = _arm([
    bpf.Rule("fcntl", EPERM, (bpf.arg_eq(1, 8), bpf.arg_ne(2, 0))),
    bpf.Rule("ioctl", EPERM, (bpf.arg_eq(1, 0x8901),)),
  ])
  fcntl = bpf.syscall_number("fcntl", arch="aarch64")
  ioctl = bpf.syscall_number("ioctl", arch="aarch64")
  assert _run(program, arch=AARCH64, nr=fcntl, args=(3, 8, 99)) == EPERM
  assert _run(program, arch=AARCH64, nr=fcntl, args=(3, 8, 0)) == ALLOW
  assert _run(program, arch=AARCH64, nr=fcntl, args=(3, 9, 99)) == ALLOW
  assert _run(program, arch=AARCH64, nr=ioctl, args=(3, 0x8901)) == EPERM
  assert _run(program, arch=AARCH64, nr=ioctl, args=(3, 0x5401)) == ALLOW


def test_condition_rejects_bad_arguments() -> None:
  with pytest.raises(ValueError):
    bpf.Condition(6, "eq")
  with pytest.raises(ValueError):
    bpf.Condition(0, "gt")


def test_install_refuses_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(bpf.sys, "platform", "darwin")
  with pytest.raises(bpf.SeccompUnavailable, match="Linux"):
    bpf.install(_x86([]))
