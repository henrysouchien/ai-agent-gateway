"""The placement lifeline watcher survives group-directed teardown and still reaps.

Recorded teardown sequence (the inbox note's inferred cause, reproduced here; the
edge-only kill in ``test_runtime_placement.py`` already passed before the repair and
is not failing-before proof):

1. An edge process in its own session runs the real ``LocalProcessRuntimeBackend._spawn``,
   so the placement boots under ``_EDGE_LIFELINE`` with the lifeline pipe's only write
   end in the edge.
2. SIGTERM reaches the placement's process group while the edge still lives: the signal
   ``_terminate`` and operator tooling address to the group. The leader, a gateway still
   draining (modelled by a product that ignores SIGTERM), survives it.
3. The edge's process group is SIGKILLed.
4. The leader must be gone within the stop grace and the watcher must have exited.

Before the repair the watcher, blocked in its lifeline read with SIGTERM at its default
disposition and sharing the leader's group, died at step 2; at step 3 nothing was left to
reap the leader, which outlived its edge as a ppid-1 orphan.

The repair detaches the watcher from the leader's group, so a group-directed signal cannot
reach it. The detached watcher must then still exit when its leader dies on its own (the
group SIGKILLed) while the edge lives, rather than linger until the edge goes away.
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
from textwrap import dedent
import time

_CHECKOUT = Path(__file__).resolve().parents[3]

ORG_KEY = "placement-lifeline-test-org-authority-at-least-32-bytes"

_ProcessTable = dict[int, tuple[int, int, str]]


def _process_table() -> _ProcessTable:
  """pid -> (ppid, pgid, stat) for every process the OS lists."""
  listing = subprocess.run(
    ["ps", "-axo", "pid=,ppid=,pgid=,stat="], capture_output=True, text=True, check=True,
  ).stdout
  table: _ProcessTable = {}
  for line in listing.splitlines():
    fields = line.split()
    if len(fields) < 4:
      continue
    table[int(fields[0])] = (int(fields[1]), int(fields[2]), fields[3])
  return table


def _running(pid: int, table: _ProcessTable | None = None) -> bool:
  """A pid is running when the OS lists it and it is not a zombie awaiting reap."""
  entry = (table if table is not None else _process_table()).get(pid)
  return entry is not None and not entry[2].startswith("Z")


def _descendants(root: int, table: _ProcessTable) -> set[int]:
  found: set[int] = set()
  frontier = {root}
  while frontier:
    frontier = {
      pid for pid, (ppid, _, _) in table.items() if ppid in frontier and pid not in found and pid != root
    }
    found |= frontier
  return found


def _killpg_quietly(group: int, signum: int) -> None:
  # Only a group this test created: never 0 (the caller's own group) or 1.
  if group <= 1 or group == os.getpgrp():
    return
  try:
    os.killpg(group, signum)
  except (ProcessLookupError, PermissionError):
    pass


def _kill_quietly(pid: int, signum: int) -> None:
  if pid <= 1 or pid == os.getpid():
    return
  try:
    os.kill(pid, signum)
  except (ProcessLookupError, PermissionError):
    pass


class _Placement:
  """One placement spawned by a disposable edge through the real preamble.

  Identifiers are filled in as setup learns them (0 = not learned yet), so a failure
  part-way through setup still cleans every child known so far.
  """

  def __init__(self, edge: subprocess.Popen[bytes]) -> None:
    self.edge = edge
    self.leader = 0
    self.group = 0
    self.watcher = 0

  def kill_edge_group(self) -> None:
    _killpg_quietly(self.edge.pid, signal.SIGKILL)
    self.edge.wait(timeout=10)

  def cleanup(self) -> None:
    """Leave no child of this test behind, whatever the test observed.

    Freezes the edge so it cannot spawn more, SIGKILLs it with every descendant it has
    and every identifier setup captured (the watcher may sit in a group of its own),
    and fails when anything is still running afterwards.
    """
    edge_live = self.edge.poll() is None  # a reaped edge's pid may belong to someone else now
    if edge_live:
      _kill_quietly(self.edge.pid, signal.SIGSTOP)
    family: set[int] = set()
    for _ in range(5):
      table = _process_table()
      found = _descendants(self.edge.pid, table) if edge_live else set()
      found = {pid for pid in found | {self.leader, self.watcher} if pid > 1}
      if found <= family:
        break
      family |= found
      for pid in found:
        _kill_quietly(pid, signal.SIGKILL)
      _killpg_quietly(self.group, signal.SIGKILL)
    if edge_live:
      _killpg_quietly(self.edge.pid, signal.SIGKILL)
      _kill_quietly(self.edge.pid, signal.SIGKILL)
    leftovers: list[str] = []
    try:
      self.edge.wait(timeout=10)
    except subprocess.TimeoutExpired:
      leftovers.append(f"edge {self.edge.pid}")
    deadline = time.monotonic() + 10
    alive = sorted(family)
    while alive and time.monotonic() < deadline:
      table = _process_table()
      alive = [pid for pid in alive if _running(pid, table)]
      if alive:
        time.sleep(0.05)
    leftovers.extend(f"process {pid}" for pid in alive)
    if leftovers:
      raise AssertionError(f"test cleanup left running: {', '.join(leftovers)}")


def _placement_under_a_session_edge(tmp_path: Path, *, grace: float) -> _Placement:
  """An edge in its own session spawns one placement whose product ignores SIGTERM.

  The product spawns nothing, so the leader's only child is the lifeline watcher.
  """
  pids = tmp_path / "placement-pids"
  product = tmp_path / "placement_product.py"
  product.write_text(dedent(f"""
    import os, signal, time
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    open({str(pids)!r} + ".tmp", "w").write(f"{{os.getpid()}} {{os.getpgrp()}}")
    os.replace({str(pids)!r} + ".tmp", {str(pids)!r})
    while True:
      time.sleep(0.05)
  """))
  edge_script = tmp_path / "edge.py"
  edge_script.write_text(dedent(f"""
    import os, sys, time
    from agent_gateway.runtime_placement import LocalProcessRuntimeBackend
    backend = LocalProcessRuntimeBackend(
      checkout={str(_CHECKOUT)!r},
      placement_root={str(tmp_path / "placements")!r}, org_claim_key={ORG_KEY!r},
      stop_grace={grace!r},
    )
    backend._spawn("17", [sys.executable, {str(product)!r}], {{
      "GATEWAY_LOG_DIR": {str(tmp_path / "logs" / "gateway")!r}, "PATH": os.environ["PATH"],
    }})
    time.sleep(600)
  """))
  (tmp_path / "logs" / "gateway").mkdir(parents=True)
  edge = subprocess.Popen(
    [sys.executable, str(edge_script)],
    env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    start_new_session=True,
  )
  placement = _Placement(edge)
  try:
    deadline = time.monotonic() + 30
    while not pids.exists():
      assert time.monotonic() < deadline and edge.poll() is None, "the edge did not spawn its placement"
      time.sleep(0.02)
    placement.leader, placement.group = (int(value) for value in pids.read_text().split())
    while not placement.watcher:
      table = _process_table()
      children = [pid for pid, (ppid, _, _) in table.items() if ppid == placement.leader]
      if children:
        # Record every child before asserting, so a failure still cleans them all.
        placement.watcher = children[0]
        assert len(children) == 1, f"the leader has children besides its watcher: {children}"
      else:
        assert time.monotonic() < deadline, "no lifeline watcher under the placement leader"
        time.sleep(0.02)
  except BaseException:
    placement.cleanup()
    raise
  return placement


def _wait_gone(placement: _Placement, timeout: float, after: str) -> None:
  deadline = time.monotonic() + timeout
  alive: list[int] = []
  while time.monotonic() < deadline:
    table = _process_table()
    alive = [pid for pid in (placement.leader, placement.watcher) if _running(pid, table)]
    if not alive:
      return
    time.sleep(0.05)
  roles = {placement.leader: "placement leader", placement.watcher: "lifeline watcher"}
  raise AssertionError(f"{', '.join(roles[pid] for pid in alive)} still running {timeout}s after {after}")


def test_edge_group_sigkill_reaps_placement_leader(tmp_path: Path) -> None:
  grace = 1.0
  placement = _placement_under_a_session_edge(tmp_path, grace=grace)
  try:
    # Step 2: group-directed SIGTERM the leader survives, while the edge lives.
    os.killpg(placement.group, signal.SIGTERM)
    time.sleep(0.3)
    assert _running(placement.leader), "the SIGTERM-ignoring leader must survive group teardown"
    # Step 3: the edge group dies.
    placement.kill_edge_group()
    # Step 4: the watcher reaps the placement past the grace, then exits.
    _wait_gone(placement, timeout=grace + 10, after="the edge group was SIGKILLed")
  finally:
    placement.cleanup()


def test_group_teardown_cannot_disable_watcher(tmp_path: Path) -> None:
  grace = 1.0
  placement = _placement_under_a_session_edge(tmp_path, grace=grace)
  try:
    os.killpg(placement.group, signal.SIGTERM)
    settle = time.monotonic() + 0.5
    while time.monotonic() < settle:
      table = _process_table()
      assert _running(placement.watcher, table), "group-directed SIGTERM disabled the lifeline watcher"
      assert _running(placement.leader, table)
      time.sleep(0.05)
    # The surviving watcher still completes cleanup once its edge is gone.
    placement.kill_edge_group()
    _wait_gone(placement, timeout=grace + 10, after="the edge group was SIGKILLed")
  finally:
    placement.cleanup()


def test_watcher_exits_when_leader_group_is_killed_while_edge_lives(tmp_path: Path) -> None:
  grace = 1.0
  placement = _placement_under_a_session_edge(tmp_path, grace=grace)
  try:
    # The watcher is detached: the leader's group does not contain it.
    table = _process_table()
    assert table[placement.watcher][1] != placement.group, "the lifeline watcher shares the leader's group"
    # The leader dies on its own while the edge, and so the lifeline pipe, stays open.
    os.killpg(placement.group, signal.SIGKILL)
    _wait_gone(placement, timeout=grace + 10, after="the leader's group was SIGKILLed")
    assert placement.edge.poll() is None, "the edge must outlive its placement in this scenario"
  finally:
    placement.cleanup()
