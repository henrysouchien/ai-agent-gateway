"""Dynamic Adaptive Team tools, warm IDLE wakeup loop, and TeamCoordinator.

Exposes the 6 composable tools from RFC §2.1:
- team_add_member (Lead only)
- team_retire_member (Lead only)
- team_status (Lead & members)
- post_team_message (Lead & members)
- read_team_board (Lead & members)
- wait_team_board (Lead & members)
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
import inspect
import time
from typing import Any

from agent_workflow_contracts.team_contracts import (
  TeamEnvelope,
  TeamMemberSnapshot,
  TeamPost,
  TeamPostKind,
  TeamResourceKey,
  TeamRoleMode,
  TeamRunPhase,
  TeamStatusSnapshot,
  TeamSurfaceTier,
  WriteScope,
)

from .admission import narrow_tools_for_write_scope
from .containment_settings import ContainmentSettings
from .runner_soft_budget import SoftBudgetLadder
from .team_board import (
  TeamBoard,
  TeamBoardValidationError,
  TeamRoster,
  TeamWatchdog,
  resolve_default_team_envelope,
)
MemberTurnHandler = Callable[[str, list[TeamPost], int], Awaitable[bool]]

CURRENT_TEAM_CALLER_ROLE: ContextVar[str] = ContextVar("team_caller_role", default="lead")


def get_current_team_caller_role() -> str:
  """Return the active Adaptive Team role for the current async execution context."""
  return CURRENT_TEAM_CALLER_ROLE.get()


@dataclass(frozen=True, slots=True)
class TeamChildRuntimeOverride:
  """Host-only mechanical overrides for a team-spawned child sub-agent (TEAM-INV-1/2/3/4)."""

  role: str
  write_scope: str = "none"
  mode: str = "analyst_readonly"
  admitted_tools: frozenset[str] | None = None
  turn_budget: int | None = None
  board_tool_handlers: Mapping[str, Any] = field(default_factory=dict)
  board_tool_defs: tuple[dict[str, Any], ...] = ()
  on_activity: Callable[[str], None] | None = None


CURRENT_TEAM_CHILD_OVERRIDE: ContextVar[TeamChildRuntimeOverride | None] = ContextVar(
  "team_child_runtime_override",
  default=None,
)


def get_current_team_child_override() -> TeamChildRuntimeOverride | None:
  """Return the active host-bound Adaptive Team child runtime override, if any."""
  return CURRENT_TEAM_CHILD_OVERRIDE.get()


def bind_team_caller_role_handler(
  handler: Callable[..., Any],
  role: str,
) -> Callable[..., Any]:
  """Wrap a team board tool handler so child invocations run with CURRENT_TEAM_CALLER_ROLE=role."""

  async def _wrapped(*args: Any, **kwargs: Any) -> Any:
    token = CURRENT_TEAM_CALLER_ROLE.set(role)
    try:
      result = handler(*args, **kwargs)
      if inspect.isawaitable(result):
        return await result
      return result
    finally:
      CURRENT_TEAM_CALLER_ROLE.reset(token)

  return _wrapped


@dataclass(frozen=True, slots=True)
class WarmMemberResult:
  role: str
  turns_used: int
  stop_reason: str


class TeamCoordinator:
  """Coordinates TeamBoard, TeamRoster, TeamWatchdog, and warm IDLE member loops."""

  def __init__(
    self,
    team_run_id: str,
    *,
    envelope: TeamEnvelope | None = None,
    tier: TeamSurfaceTier = "interactive",
    containment: ContainmentSettings | None = None,
    playbook: str | None = None,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
    status_callback: Callable[[TeamStatusSnapshot], None] | None = None,
    task_registry: Any | None = None,
    clock: Callable[[], float] = time.time,
  ) -> None:
    self.team_run_id = team_run_id
    self._containment = containment if containment is not None else ContainmentSettings()
    self.envelope = (
      envelope
      if envelope is not None
      else resolve_default_team_envelope(tier, containment=self._containment)
    )
    self._status_callback = status_callback
    self._task_registry = task_registry
    self._clock = clock
    self.roster = TeamRoster(
      team_run_id,
      envelope=self.envelope,
      tier=tier,
      containment=self._containment,
      playbook=playbook,
      event_sink=event_sink,
      clock=clock,
    )
    self.board = TeamBoard(team_run_id, event_sink=event_sink, clock=clock)
    self.watchdog = TeamWatchdog(self.board, self.roster, clock=clock)
    self._member_tasks: dict[str, asyncio.Task[WarmMemberResult]] = {}
    self._slot_condition = asyncio.Condition()

  async def _notify_slot_available(self) -> None:
    async with self._slot_condition:
      self._slot_condition.notify_all()
  def status_snapshot(self) -> TeamStatusSnapshot:
    return self.roster.status_snapshot(
      board_head_seq=self.board.head_seq,
      latest_summary=self.board.latest_narrator_summary(),
      open_findings=self.board.open_findings_count(),
    )

  def record_member_activity(self, role: str) -> None:
    """Record a liveness heartbeat for an active specialist so TeamWatchdog tracks real progress."""
    self.roster.record_activity(role)

  def _notify_status(self) -> TeamStatusSnapshot:
    snap = self.status_snapshot()
    if self._status_callback is not None:
      self._status_callback(snap)
    return snap

  def _require_lead(self, caller_role: str, tool_name: str) -> None:
    if caller_role != "lead":
      raise TeamBoardValidationError(f"{tool_name} may only be called by 'lead', not {caller_role!r}")

  def _sync_registry_idle(self, task_id: str | None, *, idle: bool) -> None:
    if self._task_registry is None or not task_id:
      return
    if idle and hasattr(self._task_registry, "mark_task_idle"):
      self._task_registry.mark_task_idle(task_id)
    elif not idle and hasattr(self._task_registry, "wake_task_from_idle"):
      self._task_registry.wake_task_from_idle(task_id)

  async def team_add_member(
    self,
    *,
    caller_role: str,
    role: str,
    brief: str,
    mode: TeamRoleMode,
    operation: str | None = None,
    methodology_docs: Iterable[str] = (),
    write_scope: WriteScope = "none",
    resource_key: TeamResourceKey | None = None,
    turn_budget: int | None = None,
    handles: Iterable[str] = (),
    candidate_tools: Iterable[str] = (),
    task_id: str | None = None,
    member_handler: MemberTurnHandler | None = None,
  ) -> dict[str, Any]:
    self._require_lead(caller_role, "team_add_member")
    member: TeamMemberSnapshot = self.roster.add_member(
      role=role,
      mode=mode,
      operation=operation,
      write_scope=write_scope,
      resource_key=resource_key,
      turn_budget=turn_budget,
      task_id=task_id,
    )
    admitted_tools = narrow_tools_for_write_scope(
      candidate_tools,
      write_scope=write_scope,
      mode=mode,
    )
    post = await self.board.post(
      sender_role="lead",
      mentions=(role,),
      kind="brief",
      text=f"@{role} {brief}",
      refs=tuple(handles),
      valid_roles=self.roster.live_role_names(),
    )
    queued = member.status == "queued"
    if not queued:
      member = self.roster.set_member_status(role, "running", task_id=task_id)
    self._notify_status()

    if member_handler is not None:
      task = asyncio.create_task(
        self.run_warm_member_loop(role=role, handler=member_handler, start_since_seq=post.seq - 1)
      )
      self._member_tasks[role] = task

    return {
      "status": "queued" if queued else "added",
      "member": member.model_dump(mode="json"),
      "brief_seq": post.seq,
      "admitted_tools": list(admitted_tools),
      "methodology_docs": list(methodology_docs),
    }
  async def team_retire_member(
    self,
    *,
    caller_role: str,
    role: str,
    reason: str = "completed",
  ) -> dict[str, Any]:
    self._require_lead(caller_role, "team_retire_member")
    snap = self.roster.retire_member(role, reason=reason)
    task = self._member_tasks.pop(role, None)
    if task is not None and not task.done():
      task.cancel()
      try:
        await task
      except asyncio.CancelledError:
        pass
    await self._notify_slot_available()
    self._notify_status()
    return {
      "status": "retired",
      "member": snap.model_dump(mode="json"),
      "reason": reason,
    }

  def team_status(self) -> dict[str, Any]:
    return self.status_snapshot().model_dump(mode="json")

  async def post_team_message(
    self,
    *,
    caller_role: str,
    text: str,
    mentions: Iterable[str] = (),
    kind: TeamPostKind = "handoff",
    refs: Iterable[str] = (),
    sender_task_id: str | None = None,
  ) -> dict[str, Any]:
    post = await self.board.post(
      sender_role=caller_role,
      text=text,
      mentions=mentions,
      kind=kind,
      refs=refs,
      sender_task_id=sender_task_id,
      valid_roles=self.roster.live_role_names(),
    )
    if kind == "handoff":
      self.roster.record_handoff_round()
    self._notify_status()
    return post.model_dump(mode="json")

  def read_team_board(self, *, since_seq: int = 0, limit: int = 50) -> list[dict[str, Any]]:
    return [p.model_dump(mode="json") for p in self.board.read(since_seq=since_seq, limit=limit)]

  async def wait_team_board(
    self,
    *,
    caller_role: str,
    since_seq: int,
    mentions_only: bool = True,
    timeout: float | None = None,
  ) -> list[dict[str, Any]]:
    member = self.roster.get_member(caller_role)
    if member is not None:
      self.roster.set_member_status(caller_role, "idle")
      self._sync_registry_idle(member.task_id, idle=True)
      self._notify_status()
    try:
      posts = await self.board.wait_for_wakeup(
        role=caller_role,
        since_seq=since_seq,
        mentions_only=mentions_only,
        timeout=timeout,
      )
    finally:
      current = self.roster.get_member(caller_role)
      if current is not None and current.status == "idle":
        self.roster.set_member_status(caller_role, "running")
        self._sync_registry_idle(current.task_id, idle=False)
        self._notify_status()
    return [p.model_dump(mode="json") for p in posts]

  async def run_warm_member_loop(
    self,
    *,
    role: str,
    handler: MemberTurnHandler,
    start_since_seq: int = 0,
  ) -> WarmMemberResult:
    """Keep a team member warm across IDLE <-> RUNNING wakeup rounds without cold respawns."""
    cursor = start_since_seq
    initial_member = self.roster.get_member(role)
    ladder = SoftBudgetLadder(
      turn_threshold=initial_member.turn_budget if initial_member is not None else None,
      final_factor=self._containment.soft_budget_final_factor,
      grace_turns=self._containment.soft_budget_grace_turns,
    )
    while not self.board.closed:
      member = self.roster.get_member(role)
      if member is None or member.status in ("retired", "failed"):
        return WarmMemberResult(role=role, turns_used=member.turns_used if member else 0, stop_reason="retired")
      if member.status == "queued":
        async with self._slot_condition:
          while not self.board.closed:
            current = self.roster.get_member(role)
            if current is None or current.status != "queued":
              break
            await self._slot_condition.wait()
        member = self.roster.get_member(role)
        if self.board.closed or member is None or member.status in ("retired", "failed"):
          return WarmMemberResult(
            role=role,
            turns_used=member.turns_used if member else 0,
            stop_reason="board_closed" if self.board.closed else "retired",
          )
        if member.status == "spawning":
          member = self.roster.set_member_status(role, "running")
          self._notify_status()

      action = ladder.observe(turn_count=member.turns_used)
      if action is not None:
        self.roster.budget_wrap_up_requested = True
        if action.stage in ("steer", "final"):
          await self.board.post(
            sender_role="watchdog",
            mentions=(role, "lead"),
            kind="budget",
            text=(
              f"@{role} @lead [budget] Soft turn threshold ({action.stage}: "
              f"{int(action.observed)}/{int(action.threshold)} turns) reached. "
              "Wrap up current work and post final findings."
            ),
          )
        elif action.stage == "abort":
          self.roster.retire_member(role, reason="turn_budget_exhausted")
          await self._notify_slot_available()
          self._notify_status()
          return WarmMemberResult(role=role, turns_used=member.turns_used, stop_reason="turn_budget_exhausted")

      unread = self.board.read(since_seq=cursor)
      relevant = [
        p
        for p in unread
        if p.sender_role != role and (role in p.mentions or "all" in p.mentions)
      ]
      if not relevant:
        # Park in IDLE at zero token cost until mentioned or closed.
        woke = await self.wait_team_board(caller_role=role, since_seq=cursor, mentions_only=True)
        if not woke:
          current = self.roster.get_member(role)
          return WarmMemberResult(
            role=role,
            turns_used=current.turns_used if current else 0,
            stop_reason="board_closed",
          )
        unread = self.board.read(since_seq=cursor)

      cursor = max(cursor, unread[-1].seq) if unread else cursor
      member_turns, _ = self.roster.record_turn(role)
      self._notify_status()

      try:
        role_token = CURRENT_TEAM_CALLER_ROLE.set(role)
        try:
          keep_warm = await handler(role, unread, member_turns)
        finally:
          CURRENT_TEAM_CALLER_ROLE.reset(role_token)
      except asyncio.CancelledError:
        raise
      except Exception:
        self.roster.set_member_status(role, "failed", reason="handler_error")
        await self._notify_slot_available()
        self._notify_status()
        return WarmMemberResult(role=role, turns_used=member_turns, stop_reason="handler_error")

      if not keep_warm:
        self.roster.retire_member(role, reason="completed")
        await self._notify_slot_available()
        self._notify_status()
        return WarmMemberResult(role=role, turns_used=member_turns, stop_reason="completed")

    current = self.roster.get_member(role)
    return WarmMemberResult(
      role=role,
      turns_used=current.turns_used if current else 0,
      stop_reason="board_closed",
    )

  async def shutdown(self, *, final_phase: TeamRunPhase = "completed") -> TeamStatusSnapshot:
    await self.watchdog.stop()
    await self.board.close()
    await self._notify_slot_available()
    for role, task in list(self._member_tasks.items()):
      if not task.done():
        task.cancel()
        try:
          await task
        except asyncio.CancelledError:
          pass
      self._member_tasks.pop(role, None)
    for member in list(self.roster.active_members()) + list(self.roster.queued_members()):
      self.roster.retire_member(member.role, reason="team_shutdown")
    self.roster.phase = final_phase
    return self._notify_status()


__all__ = [
  "CURRENT_TEAM_CALLER_ROLE",
  "MemberTurnHandler",
  "TeamCoordinator",
  "WarmMemberResult",
  "get_current_team_caller_role",
]
