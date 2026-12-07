"""Unit tests for Hank Adaptive Teams (TeamBoard v1): Board, Roster, Envelope, Replay."""

from __future__ import annotations

import asyncio
import pytest

from agent_workflow_contracts.team_contracts import (
  DEFAULT_TEAM_ENVELOPES,
  TEAM_POST_MAX_BYTES,
  TeamEnvelope,
  TeamPost,
  TeamResourceKey,
)
from agent_gateway.admission import narrow_tools_for_write_scope
from agent_gateway.team_board import (
  TeamBoard,
  TeamBoardValidationError,
  TeamEnvelopeExceededError,
  TeamReadOnlyViolationError,
  TeamRoster,
  TeamWatchdog,
  TeamWriterConflictError,
  summarize_post_for_narrator,
)


def test_single_writer_gate_refuses_second_writer_for_same_resource() -> None:
  events: list[dict[str, object]] = []
  roster = TeamRoster("tm_1", event_sink=events.append)
  res = TeamResourceKey(kind="research_file", resource_id="rf:42:NVDA")

  writer = roster.add_member(
    role="model_writer",
    mode="skill",
    operation="build-model",
    write_scope="fms_commit",
    resource_key=res,
  )
  assert writer.write_scope == "fms_commit"
  assert roster.active_writer_for(res) == "model_writer"

  # Second writer on same resource must fail closed (TEAM-INV-1).
  with pytest.raises(TeamWriterConflictError) as exc_info:
    roster.add_member(
      role="valuation_lead",
      mode="skill",
      operation="valuation-modeling",
      write_scope="fms_staging",
      resource_key=res,
    )
  assert exc_info.value.code == "team_writer_conflict"
  assert roster.writer_conflict_refusals == 1

  # Read-only verifier on same resource succeeds.
  verifier = roster.add_member(
    role="tieout_verifier",
    mode="skill",
    operation="model-review",
    write_scope="none",
    resource_key=res,
  )
  assert verifier.write_scope == "none"

  # Writer on a DIFFERENT resource succeeds.
  other_res = TeamResourceKey(kind="research_file", resource_id="rf:43:MSCI")
  msci_writer = roster.add_member(
    role="msci_writer",
    mode="skill",
    operation="build-model",
    write_scope="fms_commit",
    resource_key=other_res,
  )
  assert msci_writer.resource_key == other_res

  # Retiring first writer releases the lock cleanly.
  roster.retire_member("model_writer", reason="done")
  assert roster.active_writer_for(res) is None
  replacement = roster.add_member(
    role="valuation_lead",
    mode="skill",
    operation="valuation-modeling",
    write_scope="fms_staging",
    resource_key=res,
  )
  assert replacement.role == "valuation_lead"


def test_analyst_readonly_cannot_hold_write_scope() -> None:
  roster = TeamRoster("tm_ro")
  with pytest.raises(TeamReadOnlyViolationError) as exc_info:
    roster.add_member(
      role="bear_advocate",
      mode="analyst_readonly",
      write_scope="thesis_write",
      resource_key=TeamResourceKey(kind="research_file", resource_id="rf:1:NVDA"),
    )
  assert exc_info.value.code == "team_readonly_violation"
  assert roster.readonly_write_attempts == 1


def test_narrow_tools_for_write_scope_enforces_invariants() -> None:
  tools = [
    "edgar_get_filing",
    "fms_commit_version",
    "fms_stage_cell",
    "thesis_write_section",
    "execute_trade",
    "place_order",
  ]
  # analyst_readonly strips all write & money-boundary tools.
  assert narrow_tools_for_write_scope(tools, write_scope="fms_commit", mode="analyst_readonly") == (
    "edgar_get_filing",
  )
  # fms_staging allows only fms_stage_* + reads, never fms_commit_* or money-boundary.
  assert narrow_tools_for_write_scope(tools, write_scope="fms_staging", mode="skill") == (
    "edgar_get_filing",
    "fms_stage_cell",
  )
  # fms_commit allows fms_* + reads, never thesis_write or money-boundary.
  assert narrow_tools_for_write_scope(tools, write_scope="fms_commit", mode="skill") == (
    "edgar_get_filing",
    "fms_commit_version",
    "fms_stage_cell",
  )


def test_envelope_caps_queue_excess_members_and_honor_explicit_spawns() -> None:
  env = TeamEnvelope(
    tier="interactive",
    max_active_members=2,
    max_total_spawns=3,
    default_member_turn_budget=10,
    team_max_total_turns=20,
    max_handoff_rounds=2,
    stall_timeout_seconds=30,
  )
  roster = TeamRoster("tm_cap", envelope=env)
  r1 = roster.add_member(role="r1", mode="analyst_readonly")
  r2 = roster.add_member(role="r2", mode="analyst_readonly")
  assert (r1.status, r2.status) == ("spawning", "spawning")

  # Excess active member queues instead of raising TeamEnvelopeExceededError.
  r3 = roster.add_member(role="r3", mode="analyst_readonly")
  assert r3.status == "queued"
  assert len(roster.active_members()) == 2
  assert [m.role for m in roster.queued_members()] == ["r3"]

  # Retiring r1 frees a slot and promotes r3 to spawning automatically.
  roster.retire_member("r1")
  promoted_r3 = roster.get_member("r3")
  assert promoted_r3 is not None and promoted_r3.status == "spawning"
  assert len(roster.active_members()) == 2

  roster.retire_member("r2")
  # 4th spawn still honors an explicit max_total_spawns=3 cap.
  with pytest.raises(TeamEnvelopeExceededError):
    roster.add_member(role="r4", mode="analyst_readonly")


def test_default_team_envelope_resolves_from_containment_settings_and_unbounded_turns() -> None:
  from agent_gateway.containment_settings import ContainmentSettings

  pinned = ContainmentSettings(
    team_max_active_members=10,
    team_max_total_spawns=None,
    team_member_soft_turn_budget=90,
    team_soft_turn_budget=None,
    team_max_handoff_rounds=12,
    team_stall_timeout_seconds=300,
  )
  roster = TeamRoster("tm_settings", containment=pinned)
  assert roster.envelope.max_active_members == 10
  assert roster.envelope.max_total_spawns is None
  assert roster.envelope.default_member_turn_budget == 90
  assert roster.envelope.team_max_total_turns is None
  assert roster.envelope.max_handoff_rounds == 12
  assert roster.envelope.stall_timeout_seconds == 300.0

  # 9 active specialists succeed without hitting the old 4-member / 6-spawn walls.
  for idx in range(9):
    snap = roster.add_member(role=f"spec_{idx}", mode="analyst_readonly")
    assert snap.status == "spawning"

  # Recording >80 turns never hard-stops the team when team_max_total_turns is None.
  roster.record_turn("spec_0", turns=120)
  assert roster.phase == "active"
  assert roster.budget_wrap_up_requested is False

def test_board_monotonic_seq_size_cap_and_session_log_replay() -> None:
  async def _run() -> None:
    session_events: list[dict[str, object]] = []
    board = TeamBoard("tm_replay", event_sink=session_events.append)

    p1 = await board.post(
      sender_role="lead",
      mentions=("model_writer",),
      kind="brief",
      text="@model_writer Build NVDA FY26 model from cited 10-K.",
      refs=("handle:edgar:nvda-10k",),
      valid_roles=frozenset({"model_writer"}),
    )
    p2 = await board.post(
      sender_role="model_writer",
      mentions=("lead",),
      kind="handoff",
      text="@lead Built v1 with 0 validation blockers. Ready for tieout.",
      refs=("#1", "mv:nvda:v1"),
      valid_roles=frozenset({"model_writer"}),
    )
    assert (p1.seq, p2.seq) == (1, 2)

    # Oversized post rejected (> 16 KiB).
    with pytest.raises(TeamBoardValidationError):
      await board.post(
        sender_role="lead",
        mentions=("model_writer",),
        kind="handoff",
        text="x" * (TEAM_POST_MAX_BYTES + 1),
      )

    # Unknown @mention rejected.
    with pytest.raises(TeamBoardValidationError):
      await board.post(
        sender_role="lead",
        mentions=("ghost_role",),
        kind="handoff",
        text="hello ghost",
        valid_roles=frozenset({"model_writer"}),
      )

    # Deterministic replay from AgentSessionLog entries.
    rebuilt = TeamBoard.from_session_events("tm_replay", session_events)
    assert rebuilt.head_seq == 2
    posts = rebuilt.read(since_seq=0)
    assert [p.seq for p in posts] == [1, 2]
    assert posts[1].refs == ("#1", "mv:nvda:v1")

  asyncio.run(_run())


def test_narrator_summary_strips_internal_mentions() -> None:
  post = TeamPost(
    seq=5,
    team_run_id="tm_1",
    sender_role="tieout_verifier",
    mentions=("lead", "model_writer"),
    kind="done",
    text="@lead @model_writer Verified v2 balance sheet tie-out (0 blockers). Extra details here.",
    created_at=100.0,
  )
  summary = summarize_post_for_narrator(post)
  assert "@lead" not in summary
  assert "@model_writer" not in summary
  assert summary == "Verified v2 balance sheet tie-out (0 blockers)."
  assert DEFAULT_TEAM_ENVELOPES["interactive"].max_active_members == 8
  assert DEFAULT_TEAM_ENVELOPES["detached"].max_active_members == 12
  assert DEFAULT_TEAM_ENVELOPES["interactive"].max_total_spawns is None
  assert DEFAULT_TEAM_ENVELOPES["interactive"].team_max_total_turns is None


def test_event_adapter_projects_team_status_v1_wire_event() -> None:
  from agent_gateway.event_adapter import V1Adapter

  projected = V1Adapter().transform({
    "type": "team_status",
    "team_run_id": "tm_99",
    "phase": "active",
    "envelope_tier": "interactive",
    "playbook": "model-build-audit",
    "round": 2,
    "max_rounds": 3,
    "turns_used": 14,
    "turns_budget": 80,
    "board_head_seq": 9,
    "latest_summary": "Verified v2 tie-out.",
    "open_findings": 0,
    "members": [{"role": "model_writer", "status": "idle"}],
    "internal_secret_field": "must_be_stripped",
  })
  assert projected is not None
  assert projected["type"] == "team_status"
  assert projected["team_run_id"] == "tm_99"
  assert projected["board_head_seq"] == 9
  assert "internal_secret_field" not in projected


def test_watchdog_liveness_suppresses_stall_while_running_member_emits_activity() -> None:
  async def _run() -> None:
    now = [1000.0]
    clock = lambda: now[0]
    env = TeamEnvelope(
      tier="interactive",
      max_active_members=4,
      max_total_spawns=8,
      default_member_turn_budget=10,
      team_max_total_turns=40,
      max_handoff_rounds=4,
      stall_timeout_seconds=120,
    )
    roster = TeamRoster("tm_live", envelope=env, clock=clock)
    board = TeamBoard("tm_live", clock=clock)
    watchdog = TeamWatchdog(board, roster, clock=clock)

    # Empty roster (e.g., after a read-only team_status before any spawn) must never fire [stall].
    now[0] = 1600.0
    assert await watchdog.check_once() is None
    assert watchdog.stall_events_emitted == 0

    now[0] = 1000.0
    roster.add_member(role="edgar_analyst", mode="analyst_readonly")
    roster.set_member_status("edgar_analyst", "running", task_id="sub_1")

    # Worker runs for 300s without posting to the board, emitting tool/turn heartbeats every 60s.
    for step in range(1, 6):
      now[0] = 1000.0 + step * 60.0
      roster.record_activity("edgar_analyst")
      post = await watchdog.check_once()
      assert post is None
    assert watchdog.stall_events_emitted == 0

    # Once the RUNNING worker goes genuinely silent for >= 120s, watchdog fires [stall].
    now[0] += 125.0
    stall_post = await watchdog.check_once()
    assert stall_post is not None
    assert stall_post.kind == "stall"
    assert "no board or active-member progress" in stall_post.text
    assert watchdog.stall_events_emitted == 1

    # Global-IDLE deadlock still fires independently when all active members park in IDLE.
    roster.set_member_status("edgar_analyst", "idle", task_id="sub_1")
    now[0] += 125.0
    idle_post = await watchdog.check_once()
    assert idle_post is not None
    assert idle_post.kind == "stall"
    assert "Global-IDLE deadlock" in idle_post.text
    assert watchdog.stall_events_emitted == 2

    # Once all members are retired, watchdog must never fire [stall] again.
    roster.retire_member("edgar_analyst", reason="done")
    now[0] += 600.0
    assert await watchdog.check_once() is None
    assert watchdog.stall_events_emitted == 2

  asyncio.run(_run())


def test_watchdog_stall_for_lead_never_wakes_idle_specialists() -> None:
  """Global-IDLE @lead [stall] posts must wake only lead, never parked idle specialists."""
  async def _run() -> None:
    board = TeamBoard("tm_stall_mention")
    await board.post(
      sender_role="watchdog",
      mentions=("lead",),
      kind="stall",
      text="@lead [stall] Global-IDLE deadlock detected: all active members are parked in IDLE.",
    )
    # Lead is mentioned -> wakes immediately.
    lead_posts = await board.wait_for_wakeup(role="lead", since_seq=0, mentions_only=True, timeout=0.1)
    assert len(lead_posts) == 1
    assert lead_posts[0].kind == "stall"

    # Parked specialist is NOT mentioned -> must stay asleep (timeout -> []).
    scout_posts = await board.wait_for_wakeup(role="nvda_scout", since_seq=0, mentions_only=True, timeout=0.05)
    assert scout_posts == []

    # Team-wide @all [budget] post still wakes everyone.
    await board.post(
      sender_role="watchdog",
      mentions=("all",),
      kind="budget",
      text="@all [budget] Wrap up now.",
    )
    scout_budget = await board.wait_for_wakeup(role="nvda_scout", since_seq=1, mentions_only=True, timeout=0.1)
    assert len(scout_budget) == 1
    assert scout_budget[0].kind == "budget"

  asyncio.run(_run())
