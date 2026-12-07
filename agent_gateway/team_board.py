"""Hank Adaptive Teams (TeamBoard v1): Board, Roster (1-Writer Gate), and Watchdog.

Implements TEAM-INV-1 through TEAM-INV-6 from
``docs/design/hank-adaptive-teams-implementation-rfc-2026-11-25.md``:
- Single-Writer / Multi-Reader per TeamResourceKey (TEAM-INV-1)
- Zero Authority Relaxation: analyst_readonly always write_scope="none" (TEAM-INV-2)
- Tiered Surface Envelope & bounded turns/rounds (TEAM-INV-3)
- Push-driven IDLE wakeups via asyncio.Condition, zero polling (TEAM-INV-4)
- Wall-clock & global-IDLE deadlock TeamWatchdog independent of tools_in_flight (TEAM-INV-5)
- Compact <= 16 KiB reference-by-ID payloads persisted to AgentSessionLog (TEAM-INV-6)
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import re
import time
from typing import Any

from agent_workflow_contracts.team_contracts import (
  TEAM_POST_MAX_BYTES,
  TEAM_SUMMARY_MAX_CHARS,
  TeamEnvelope,
  TeamMemberSnapshot,
  TeamMemberStatus,
  TeamPost,
  TeamPostKind,
  TeamResourceKey,
  TeamRoleMode,
  TeamRunPhase,
  TeamStatusSnapshot,
  TeamSurfaceTier,
  WriteScope,
)

from .containment_settings import ContainmentSettings

_ACTIVE_MEMBER_STATUSES: frozenset[TeamMemberStatus] = frozenset({"spawning", "running"})
_LIVE_MEMBER_STATUSES: frozenset[TeamMemberStatus] = frozenset({"queued", "spawning", "running", "idle"})
_ROLE_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")
_RESERVED_ROLES: frozenset[str] = frozenset({"lead", "all", "watchdog"})
_MENTION_STRIP_RE = re.compile(r"(?:^|\s)@[a-zA-Z0-9_-]+")


def resolve_default_team_envelope(
  tier: TeamSurfaceTier = "interactive",
  *,
  containment: ContainmentSettings | None = None,
) -> TeamEnvelope:
  """Build a TeamEnvelope from ContainmentSettings (run-settings.json)."""
  settings = containment if containment is not None else ContainmentSettings()
  return TeamEnvelope(
    tier=tier,
    max_active_members=settings.team_max_active_members,
    max_total_spawns=settings.team_max_total_spawns,
    default_member_turn_budget=settings.team_member_soft_turn_budget,
    team_max_total_turns=settings.team_soft_turn_budget,
    max_handoff_rounds=settings.team_max_handoff_rounds,
    stall_timeout_seconds=settings.team_stall_timeout_seconds,
  )


class TeamError(RuntimeError):
  """Base typed error for Hank Adaptive Teams."""

  code: str = "team_error"

  def __init__(self, message: str, *, code: str | None = None) -> None:
    super().__init__(message)
    if code is not None:
      self.code = code


class TeamWriterConflictError(TeamError):
  """Raised when a second active writer is requested for the same mutable resource (TEAM-INV-1)."""

  code = "team_writer_conflict"


class TeamReadOnlyViolationError(TeamError):
  """Raised when an analyst_readonly member requests a write scope (TEAM-INV-2)."""

  code = "team_readonly_violation"


class TeamEnvelopeExceededError(TeamError):
  """Raised when a spawn/turn/round cap in TeamEnvelope is exceeded (TEAM-INV-3)."""

  code = "team_envelope_exceeded"


class TeamBoardValidationError(TeamError):
  """Raised on invalid role names, mentions, or oversized board posts (TEAM-INV-6)."""

  code = "team_board_validation_error"


@dataclass
class _MutableMember:
  role: str
  mode: TeamRoleMode
  operation: str | None
  write_scope: WriteScope
  resource_key: TeamResourceKey | None
  status: TeamMemberStatus
  turns_used: int
  turn_budget: int | None
  task_id: str | None
  last_activity_at: float

  def snapshot(self) -> TeamMemberSnapshot:
    return TeamMemberSnapshot(
      role=self.role,
      mode=self.mode,
      operation=self.operation,
      write_scope=self.write_scope,
      resource_key=self.resource_key,
      status=self.status,
      turns_used=self.turns_used,
      turn_budget=self.turn_budget,
      task_id=self.task_id,
      last_activity_at=self.last_activity_at,
    )


def summarize_post_for_narrator(post: TeamPost) -> str:
  """Deterministically extract a clean 1-line analyst summary without internal chatter."""
  cleaned = _MENTION_STRIP_RE.sub(" ", post.text)
  cleaned = " ".join(cleaned.split()).strip()
  if not cleaned:
    return f"{post.sender_role} posted {post.kind}."
  # First sentence boundary if short enough.
  first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
  summary = first_sentence if len(first_sentence) <= TEAM_SUMMARY_MAX_CHARS else cleaned
  if len(summary) > TEAM_SUMMARY_MAX_CHARS:
    summary = summary[: TEAM_SUMMARY_MAX_CHARS - 1].rstrip() + "…"
  return summary


class TeamRoster:
  """Owns active/retired team members, Single-Writer isolation, and envelope accounting."""

  def __init__(
    self,
    team_run_id: str,
    *,
    envelope: TeamEnvelope | None = None,
    tier: TeamSurfaceTier = "interactive",
    containment: ContainmentSettings | None = None,
    playbook: str | None = None,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
    clock: Callable[[], float] = time.time,
  ) -> None:
    self.team_run_id = team_run_id
    self.envelope = (
      envelope
      if envelope is not None
      else resolve_default_team_envelope(tier, containment=containment)
    )
    self.playbook = playbook
    self._event_sink = event_sink
    self._clock = clock
    self._members: dict[str, _MutableMember] = {}
    self.total_spawns: int = 0
    self.team_turns_used: int = 0
    self.handoff_rounds: int = 0
    self.phase: TeamRunPhase = "active"
    self.budget_wrap_up_requested: bool = False
    self.writer_conflict_refusals: int = 0
    self.readonly_write_attempts: int = 0
  def _emit_roster_event(self, action: str, payload: dict[str, Any]) -> None:
    if self._event_sink is None:
      return
    self._event_sink({
      "type": "team_roster_event",
      "team_run_id": self.team_run_id,
      "action": action,
      "created_at": self._clock(),
      **payload,
    })

  def active_members(self) -> list[TeamMemberSnapshot]:
    return [m.snapshot() for m in self._members.values() if m.status in _ACTIVE_MEMBER_STATUSES]

  def queued_members(self) -> list[TeamMemberSnapshot]:
    return [m.snapshot() for m in self._members.values() if m.status == "queued"]

  def all_members(self) -> tuple[TeamMemberSnapshot, ...]:
    return tuple(m.snapshot() for m in self._members.values())

  def active_role_names(self) -> frozenset[str]:
    return frozenset(
      role for role, member in self._members.items() if member.status in _ACTIVE_MEMBER_STATUSES
    )

  def live_role_names(self) -> frozenset[str]:
    return frozenset(
      role for role, member in self._members.items() if member.status in _LIVE_MEMBER_STATUSES
    )

  def get_member(self, role: str) -> TeamMemberSnapshot | None:
    member = self._members.get(role)
    return member.snapshot() if member is not None else None

  def active_writer_for(self, resource_key: TeamResourceKey) -> str | None:
    canonical = resource_key.canonical_key()
    for role, member in self._members.items():
      if (
        member.status in _LIVE_MEMBER_STATUSES
        and member.write_scope != "none"
        and member.resource_key is not None
        and member.resource_key.canonical_key() == canonical
      ):
        return role
    return None

  def add_member(
    self,
    *,
    role: str,
    mode: TeamRoleMode,
    operation: str | None = None,
    write_scope: WriteScope = "none",
    resource_key: TeamResourceKey | None = None,
    turn_budget: int | None = None,
    task_id: str | None = None,
  ) -> TeamMemberSnapshot:
    if role in _RESERVED_ROLES or not _ROLE_NAME_RE.match(role):
      raise TeamBoardValidationError(f"Invalid team member role name: {role!r}")

    existing = self._members.get(role)
    if existing is not None and existing.status in _LIVE_MEMBER_STATUSES:
      raise TeamBoardValidationError(f"Team member {role!r} is already active")

    # TEAM-INV-2: analyst_readonly can never hold write_scope != "none".
    if mode == "analyst_readonly" and write_scope != "none":
      self.readonly_write_attempts += 1
      self._emit_roster_event("readonly_refusal", {"role": role, "write_scope": write_scope})
      raise TeamReadOnlyViolationError(
        f"analyst_readonly member {role!r} cannot request write_scope={write_scope!r}"
      )

    if mode == "skill" and not (operation and operation.strip()):
      raise TeamBoardValidationError(f"skill-backed member {role!r} requires a non-empty operation")

    # TEAM-INV-1: Single-Writer / Multi-Reader per mutable resource.
    if write_scope != "none":
      if resource_key is None:
        raise TeamBoardValidationError(
          f"Writer member {role!r} with write_scope={write_scope!r} must declare resource_key"
        )
      holder = self.active_writer_for(resource_key)
      if holder is not None:
        self.writer_conflict_refusals += 1
        self._emit_roster_event(
          "writer_conflict",
          {
            "role": role,
            "existing_writer": holder,
            "write_scope": write_scope,
            "resource_key": resource_key.canonical_key(),
          },
        )
        raise TeamWriterConflictError(
          f"Resource {resource_key.canonical_key()!r} already has active writer {holder!r}; "
          f"cannot admit second writer {role!r}"
        )

    # TEAM-INV-3: Tiered surface envelope caps; excess concurrency queues instead of refusing.
    if (
      self.envelope.max_total_spawns is not None
      and self.total_spawns >= self.envelope.max_total_spawns
    ):
      raise TeamEnvelopeExceededError(
        f"max_total_spawns ({self.envelope.max_total_spawns}) reached for "
        f"{self.envelope.tier} envelope"
      )

    initial_status: TeamMemberStatus = (
      "queued"
      if len(self.active_members()) >= self.envelope.max_active_members
      else "spawning"
    )

    if turn_budget is None:
      resolved_budget = self.envelope.default_member_turn_budget
    else:
      requested_budget = max(1, int(turn_budget))
      resolved_budget = (
        min(requested_budget, self.envelope.team_max_total_turns)
        if self.envelope.team_max_total_turns is not None
        else requested_budget
      )
    now = self._clock()
    member = _MutableMember(
      role=role,
      mode=mode,
      operation=operation.strip() if operation else None,
      write_scope=write_scope,
      resource_key=resource_key,
      status=initial_status,
      turns_used=0,
      turn_budget=resolved_budget,
      task_id=task_id,
      last_activity_at=now,
    )
    self._members[role] = member
    self.total_spawns += 1
    snap = member.snapshot()
    self._emit_roster_event("member_added", {"member": snap.model_dump(mode="json")})
    return snap

  def promote_queued_members(self) -> list[TeamMemberSnapshot]:
    """Promote queued members to spawning while active slots are available."""
    promoted: list[TeamMemberSnapshot] = []
    active_count = len(self.active_members())
    if active_count >= self.envelope.max_active_members:
      return promoted
    for role, member in self._members.items():
      if active_count >= self.envelope.max_active_members:
        break
      if member.status != "queued":
        continue
      member.status = "spawning"
      member.last_activity_at = self._clock()
      active_count += 1
      snap = member.snapshot()
      self._emit_roster_event(
        "member_status",
        {"role": role, "status": "spawning", "reason": "slot_available", "task_id": member.task_id},
      )
      promoted.append(snap)
    return promoted

  def set_member_status(
    self,
    role: str,
    status: TeamMemberStatus,
    *,
    task_id: str | None = None,
    reason: str | None = None,
  ) -> TeamMemberSnapshot:
    member = self._members.get(role)
    if member is None:
      raise TeamBoardValidationError(f"Unknown team member role: {role!r}")
    member.status = status
    if task_id is not None:
      member.task_id = task_id
    member.last_activity_at = self._clock()
    snap = member.snapshot()
    self._emit_roster_event(
      "member_status",
      {"role": role, "status": status, "reason": reason, "task_id": member.task_id},
    )
    if status in ("retired", "failed"):
      self.promote_queued_members()
    return snap

  def retire_member(self, role: str, *, reason: str = "completed") -> TeamMemberSnapshot:
    return self.set_member_status(role, "retired", reason=reason)

  def record_turn(self, role: str, *, turns: int = 1) -> tuple[int, int]:
    """Increment member and aggregate team turn counts; return (member_turns, team_turns)."""
    if turns < 1:
      raise ValueError("turns must be >= 1")
    member = self._members.get(role)
    if member is None:
      raise TeamBoardValidationError(f"Unknown team member role: {role!r}")
    member.turns_used += turns
    member.last_activity_at = self._clock()
    self.team_turns_used += turns
    if (
      self.envelope.team_max_total_turns is not None
      and self.team_turns_used >= self.envelope.team_max_total_turns
    ):
      if not self.budget_wrap_up_requested:
        self.budget_wrap_up_requested = True
        self._emit_roster_event(
          "budget_wrap_up_requested",
          {
            "role": role,
            "team_turns_used": self.team_turns_used,
            "team_max_total_turns": self.envelope.team_max_total_turns,
          },
        )
      if self.phase == "active":
        self.phase = "synthesizing"
    return member.turns_used, self.team_turns_used

  def member_budget_exhausted(self, role: str) -> bool:
    member = self._members.get(role)
    if member is None:
      return True
    member_hit = member.turn_budget is not None and member.turns_used >= member.turn_budget
    team_hit = (
      self.envelope.team_max_total_turns is not None
      and self.team_turns_used >= self.envelope.team_max_total_turns
    )
    return member_hit or team_hit

  def record_handoff_round(self) -> int:
    self.handoff_rounds += 1
    if (
      self.envelope.max_handoff_rounds is not None
      and self.handoff_rounds >= self.envelope.max_handoff_rounds
    ):
      self.budget_wrap_up_requested = True
      if self.phase == "active":
        self.phase = "synthesizing"
    return self.handoff_rounds

  def budget_exhausted(self) -> bool:
    turns_hit = (
      self.envelope.team_max_total_turns is not None
      and self.team_turns_used >= self.envelope.team_max_total_turns
    )
    rounds_hit = (
      self.envelope.max_handoff_rounds is not None
      and self.handoff_rounds >= self.envelope.max_handoff_rounds
    )
    return turns_hit or rounds_hit
  def record_activity(self, role: str, *, at: float | None = None) -> float | None:
    """Record a liveness heartbeat (tool call / turn event) for a team member."""
    member = self._members.get(role)
    if member is None:
      return None
    ts = self._clock() if at is None else float(at)
    if ts > member.last_activity_at:
      member.last_activity_at = ts
    return member.last_activity_at

  def last_running_activity_at(self) -> float | None:
    """Return the latest liveness timestamp among currently RUNNING/SPAWNING members, if any."""
    running_ts = [
      m.last_activity_at
      for m in self._members.values()
      if m.status in ("spawning", "running")
    ]
    return max(running_ts) if running_ts else None

  def all_active_idle(self) -> bool:
    spawned = [
      m for m in self._members.values() if m.status in ("spawning", "running", "idle")
    ]
    return bool(spawned) and all(m.status == "idle" for m in spawned)

  def status_snapshot(
    self,
    *,
    board_head_seq: int = 0,
    latest_summary: str = "",
    open_findings: int = 0,
  ) -> TeamStatusSnapshot:
    return TeamStatusSnapshot(
      team_run_id=self.team_run_id,
      phase=self.phase,
      envelope_tier=self.envelope.tier,
      playbook=self.playbook,
      round=max(1, self.handoff_rounds) if board_head_seq > 0 else 0,
      max_rounds=self.envelope.max_handoff_rounds,
      turns_used=self.team_turns_used,
      turns_budget=self.envelope.team_max_total_turns,
      budget_wrap_up_requested=self.budget_wrap_up_requested,
      board_head_seq=board_head_seq,
      open_findings=open_findings,
      members=self.all_members(),
    )


class TeamBoard:
  """Append-only horizontal coordination board with zero-polling asyncio.Condition wakeups."""

  def __init__(
    self,
    team_run_id: str,
    *,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
    clock: Callable[[], float] = time.time,
  ) -> None:
    self.team_run_id = team_run_id
    self._event_sink = event_sink
    self._clock = clock
    self._posts: list[TeamPost] = []
    self._condition = asyncio.Condition()
    self._closed = False
    self._last_post_at: float = clock()

  @property
  def head_seq(self) -> int:
    return self._posts[-1].seq if self._posts else 0

  @property
  def last_post_at(self) -> float:
    return self._last_post_at

  @property
  def closed(self) -> bool:
    return self._closed

  def open_findings_count(self) -> int:
    findings = sum(1 for p in self._posts if p.kind in ("finding", "challenge"))
    resolved = sum(1 for p in self._posts if p.kind == "done")
    return max(0, findings - resolved)

  def latest_narrator_summary(self) -> str:
    for post in reversed(self._posts):
      if post.kind in ("handoff", "finding", "challenge", "done", "stall", "budget", "brief"):
        return summarize_post_for_narrator(post)
    return ""

  async def post(
    self,
    *,
    sender_role: str,
    text: str,
    mentions: Iterable[str] = (),
    kind: TeamPostKind = "handoff",
    refs: Iterable[str] = (),
    sender_task_id: str | None = None,
    valid_roles: frozenset[str] | None = None,
  ) -> TeamPost:
    encoded = text.encode("utf-8")
    if len(encoded) > TEAM_POST_MAX_BYTES:
      raise TeamBoardValidationError(
        f"Board post exceeds TEAM_POST_MAX_BYTES ({len(encoded)} > {TEAM_POST_MAX_BYTES})"
      )

    normalized_mentions = tuple(
      dict.fromkeys(m.lstrip("@").strip() for m in mentions if m and m.lstrip("@").strip())
    )
    if valid_roles is not None:
      allowed = valid_roles | {"lead", "all"}
      unknown = [m for m in normalized_mentions if m not in allowed]
      if unknown:
        raise TeamBoardValidationError(f"Unknown @mention target(s): {', '.join(unknown)}")

    normalized_refs = tuple(dict.fromkeys(r.strip() for r in refs if r and r.strip()))
    now = self._clock()
    async with self._condition:
      seq = len(self._posts) + 1
      post = TeamPost(
        seq=seq,
        team_run_id=self.team_run_id,
        channel="main",
        sender_role=sender_role,
        sender_task_id=sender_task_id,
        mentions=normalized_mentions,
        kind=kind,
        text=text,
        refs=normalized_refs,
        created_at=now,
      )
      self._posts.append(post)
      self._last_post_at = now
      if self._event_sink is not None:
        self._event_sink({
          "type": "team_board_post",
          **post.model_dump(mode="json"),
        })
      self._condition.notify_all()
      return post

  def read(self, *, since_seq: int = 0, limit: int = 50) -> list[TeamPost]:
    if since_seq < 0:
      since_seq = 0
    if limit < 1:
      return []
    matching = [p for p in self._posts if p.seq > since_seq]
    return matching[:limit]

  def _matching_unread(self, role: str, since_seq: int, mentions_only: bool) -> list[TeamPost]:
    unread = [p for p in self._posts if p.seq > since_seq and p.sender_role != role]
    if not mentions_only:
      return unread
    return [
      p
      for p in unread
      if (role in p.mentions or "all" in p.mentions)
    ]

  async def wait_for_wakeup(
    self,
    *,
    role: str,
    since_seq: int,
    mentions_only: bool = True,
    timeout: float | None = None,
  ) -> list[TeamPost]:
    """Park caller at zero token cost until matching post at seq > since_seq or shutdown."""
    async with self._condition:
      async def _wait_loop() -> list[TeamPost]:
        while True:
          matched = self._matching_unread(role, since_seq, mentions_only)
          if matched:
            return self.read(since_seq=since_seq)
          if self._closed:
            return []
          await self._condition.wait()

      if timeout is None:
        return await _wait_loop()
      try:
        return await asyncio.wait_for(_wait_loop(), timeout=timeout)
      except asyncio.TimeoutError:
        return []

  async def close(self) -> None:
    async with self._condition:
      self._closed = True
      self._condition.notify_all()

  @classmethod
  def from_session_events(
    cls,
    team_run_id: str,
    events: Iterable[Mapping[str, Any]],
    *,
    clock: Callable[[], float] = time.time,
  ) -> TeamBoard:
    """Deterministically reconstruct TeamBoard from AgentSessionLog entries."""
    board = cls(team_run_id, clock=clock)
    raw_posts: list[TeamPost] = []
    for event in events:
      if event.get("type") != "team_board_post":
        continue
      if event.get("team_run_id") != team_run_id:
        continue
      payload = {k: v for k, v in event.items() if k != "type"}
      raw_posts.append(TeamPost.model_validate(payload))
    raw_posts.sort(key=lambda p: p.seq)
    board._posts = raw_posts
    if raw_posts:
      board._last_post_at = raw_posts[-1].created_at
    return board


class TeamWatchdog:
  """Monitors TeamBoard + TeamRoster independently of tools_in_flight (TEAM-INV-5).

  Detects:
  1. Global-IDLE deadlocks (all active members idle with no unread wakeups).
  2. Wall-clock silence > envelope.stall_timeout_seconds.
  3. Aggregate turn/round budget exhaustion.
  """

  def __init__(
    self,
    board: TeamBoard,
    roster: TeamRoster,
    *,
    check_interval_seconds: float = 1.0,
    clock: Callable[[], float] = time.time,
  ) -> None:
    self.board = board
    self.roster = roster
    self.check_interval_seconds = max(0.01, check_interval_seconds)
    self._clock = clock
    self._task: asyncio.Task[None] | None = None
    self._stopped = asyncio.Event()
    self.stall_events_emitted: int = 0
    self.budget_events_emitted: int = 0
    self._budget_notified = False
    self._last_stall_at: float = 0.0

  async def check_once(self) -> TeamPost | None:
    """Run one deterministic watchdog check; emit @lead [budget] or [stall] if triggered."""
    if self.board.closed:
      return None
    now = self._clock()

    if self.roster.budget_exhausted() and not self._budget_notified:
      self._budget_notified = True
      self.budget_events_emitted += 1
      self.roster.budget_wrap_up_requested = True
      if self.roster.phase == "active":
        self.roster.phase = "synthesizing"
      return await self.board.post(
        sender_role="watchdog",
        mentions=("lead",),
        kind="budget",
        text=(
          f"@lead [budget] Soft team budget threshold reached "
          f"(turns={self.roster.team_turns_used}/{self.roster.envelope.team_max_total_turns}, "
          f"rounds={self.roster.handoff_rounds}/{self.roster.envelope.max_handoff_rounds}). "
          "Start wrapping up, synthesize final deliverable, and retire active members when ready."
        ),
      )

    # An empty team (before any member is spawned, or after all members are retired)
    # cannot be stalled.
    if not self.roster.live_role_names():
      return None

    stall_timeout = self.roster.envelope.stall_timeout_seconds

    # Deadlock check: every active member is IDLE; throttle stall pings by stall_timeout_seconds.
    stall_elapsed = now - self._last_stall_at
    if (
      self.roster.all_active_idle()
      and (
        self._last_stall_at == 0.0
        or (stall_timeout > 0 and stall_elapsed >= stall_timeout)
      )
    ):
      self._last_stall_at = now
      self.stall_events_emitted += 1
      return await self.board.post(
        sender_role="watchdog",
        mentions=("lead",),
        kind="stall",
        text=(
          "@lead [stall] Global-IDLE deadlock detected: all active members are parked in IDLE. "
          "Wake the next owner or synthesize final output."
        ),
      )

    # Liveness-aware wall-clock silence check: active RUNNING/SPAWNING members emitting
    # tool/turn heartbeats count as live progress, preventing false-positive [stall] spam
    # during long specialist tool runs while still firing when workers are wedged or silent.
    if stall_timeout <= 0:
      return None
    running_activity_at = self.roster.last_running_activity_at()
    last_progress_at = (
      max(self.board.last_post_at, running_activity_at)
      if running_activity_at is not None
      else self.board.last_post_at
    )
    silence = now - last_progress_at
    if (
      silence >= stall_timeout
      and (now - self._last_stall_at) >= stall_timeout
    ):
      self._last_stall_at = now
      self.stall_events_emitted += 1
      return await self.board.post(
        sender_role="watchdog",
        mentions=("lead",),
        kind="stall",
        text=(
          f"@lead [stall] Wall-clock silence ({int(silence)}s >= "
          f"{int(stall_timeout)}s) with no board or active-member progress. "
          "Inspect roster via team_status and unstick or synthesize."
        ),
      )
    return None

  async def _loop(self) -> None:
    while not self._stopped.is_set() and not self.board.closed:
      await self.check_once()
      try:
        await asyncio.wait_for(self._stopped.wait(), timeout=self.check_interval_seconds)
      except asyncio.TimeoutError:
        continue

  def start(self) -> asyncio.Task[None]:
    if self._task is None or self._task.done():
      self._stopped.clear()
      self._task = asyncio.create_task(self._loop())
    return self._task

  async def stop(self) -> None:
    self._stopped.set()
    if self._task is not None:
      try:
        await self._task
      except asyncio.CancelledError:
        pass
      self._task = None


__all__ = [
  "TeamBoard",
  "TeamBoardValidationError",
  "TeamEnvelopeExceededError",
  "TeamError",
  "TeamReadOnlyViolationError",
  "TeamRoster",
  "TeamWatchdog",
  "TeamWriterConflictError",
  "resolve_default_team_envelope",
  "summarize_post_for_narrator",
]
