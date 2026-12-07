"""Integration tests for warm TaskState.IDLE wakeups, TeamWatchdog, and playbooks."""

from __future__ import annotations

import asyncio

from agent_workflow_contracts.team_contracts import (
  TeamEnvelope,
  TeamPost,
  TeamResourceKey,
  TeamStatusSnapshot,
)
from agent_gateway.team_tools import TeamCoordinator
from api.agent.teams import (
  ADAPTIVE_TEAM_FORMATION_DOC_ID,
  render_team_formation_kernel,
  resolve_team_envelope,
  teams_enabled_for_run,
)


def test_warm_idle_two_round_maker_checker_loop() -> None:
  """Proves 2-round model_writer <-> tieout_verifier warm IDLE wakeup without cold respawn."""

  async def _run() -> None:
    snapshots: list[TeamStatusSnapshot] = []
    coord = TeamCoordinator(
      "tm_maker_checker",
      playbook="model-build-audit",
      status_callback=snapshots.append,
    )
    res = TeamResourceKey(kind="research_file", resource_id="rf:10:NVDA")
    writer_rounds: list[int] = []
    verifier_rounds: list[int] = []

    async def writer_handler(role: str, unread: list[TeamPost], turn: int) -> bool:
      writer_rounds.append(turn)
      if turn == 1:
        await coord.post_team_message(
          caller_role=role,
          mentions=("tieout_verifier",),
          kind="handoff",
          text="@tieout_verifier Built v1 model; please audit BS/CF tie-out.",
          refs=("mv:nvda:v1",),
        )
        return True  # stay warm in IDLE for review feedback
      await coord.post_team_message(
        caller_role=role,
        mentions=("lead",),
        kind="done",
        text="@lead Fixed v2 WC sign convention; tie-out verified.",
        refs=("mv:nvda:v2",),
      )
      return False  # retire cleanly

    async def verifier_handler(role: str, unread: list[TeamPost], turn: int) -> bool:
      handoffs = [p for p in unread if p.kind == "handoff"]
      if not handoffs:
        return True  # park in IDLE until model_writer hands off
      verifier_rounds.append(turn)
      await coord.post_team_message(
        caller_role=role,
        mentions=("model_writer",),
        kind="finding",
        text="@model_writer Found 1 WC sign issue in FY26 CF; please fix.",
        refs=(f"#{handoffs[-1].seq}",),
      )
      return False

    await coord.team_add_member(
      caller_role="lead",
      role="tieout_verifier",
      brief="Wait for model_writer handoff and audit tie-outs.",
      mode="skill",
      operation="model-review",
      write_scope="none",
      resource_key=res,
      member_handler=verifier_handler,
    )
    await coord.team_add_member(
      caller_role="lead",
      role="model_writer",
      brief="Build NVDA v1 model and hand off to tieout_verifier.",
      mode="skill",
      operation="build-model",
      write_scope="fms_commit",
      resource_key=res,
      member_handler=writer_handler,
    )

    # Wait for Lead wakeup when model_writer posts final done.
    woke = await coord.wait_team_board(caller_role="lead", since_seq=0, mentions_only=True, timeout=3.0)
    assert any(p["kind"] == "done" and p["sender_role"] == "model_writer" for p in woke)
    assert writer_rounds == [1, 2]
    assert verifier_rounds == [2]

    final = await coord.shutdown()
    assert final.phase == "completed"
    assert final.turns_used == 4
    assert len(snapshots) >= 4

  asyncio.run(_run())


def test_watchdog_detects_global_idle_deadlock_and_wall_clock_stall() -> None:
  async def _run() -> None:
    now = [1000.0]
    env = TeamEnvelope(
      tier="interactive",
      max_active_members=4,
      max_total_spawns=6,
      default_member_turn_budget=10,
      team_max_total_turns=20,
      max_handoff_rounds=3,
      stall_timeout_seconds=10,
    )
    coord = TeamCoordinator("tm_watchdog", envelope=env, clock=lambda: now[0])
    await coord.team_add_member(
      caller_role="lead",
      role="bear_advocate",
      brief="Challenge thesis assumptions.",
      mode="analyst_readonly",
    )
    # Mark only active member IDLE -> deadlock trigger.
    coord.roster.set_member_status("bear_advocate", "idle")
    now[0] += 1.0
    deadlock_post = await coord.watchdog.check_once()
    assert deadlock_post is not None
    assert deadlock_post.kind == "stall"
    assert "deadlock" in deadlock_post.text.lower()

    # Now member is running (simulating long tools_in_flight), advance clock past stall_timeout.
    coord.roster.set_member_status("bear_advocate", "running")
    now[0] += 15.0
    silence_post = await coord.watchdog.check_once()
    assert silence_post is not None
    assert silence_post.kind == "stall"
    assert "wall-clock silence" in silence_post.text.lower()

    # Reaching aggregate team_max_total_turns emits a soft wrap-up signal (synthesizing), not hard budget_stopped.
    coord.roster.record_turn("bear_advocate", turns=20)
    budget_post = await coord.watchdog.check_once()
    assert budget_post is not None
    assert budget_post.kind == "budget"
    assert coord.roster.phase == "synthesizing"
    assert coord.roster.budget_wrap_up_requested is True
    await coord.shutdown(final_phase="completed")

  asyncio.run(_run())


def test_team_kernel_pure_subtraction_and_reversible_default_d1() -> None:
  import api.agent.teams as teams_pkg
  import api.agent.teams.playbooks as playbooks_mod

  assert teams_enabled_for_run(env={}) is False
  assert teams_enabled_for_run(env={"HANK_ADAPTIVE_TEAMS_ENABLED": "true"}) is True
  assert teams_enabled_for_run(env={"HANK_ADAPTIVE_TEAMS_ENABLED": "true"}, user_override=False) is False
  assert teams_enabled_for_run(env={}, user_override=True) is True

  assert resolve_team_envelope("excel").tier == "interactive"
  assert resolve_team_envelope("web").tier == "interactive"
  assert resolve_team_envelope("detached").tier == "detached"
  assert resolve_team_envelope("job").tier == "detached"

  kernel = render_team_formation_kernel()
  assert "## Adaptive Teams (TeamBoard v1)" in kernel
  assert "1. Stay solo:" in kernel
  assert "2. Delegated subagent fleet (`run_agent`):" in kernel
  assert "3. Adaptive Team (" in kernel
  assert "team_add_member" in kernel
  assert f'docs_fetch({{"doc_id": "{ADAPTIVE_TEAM_FORMATION_DOC_ID}"}})' in kernel

  for retired in (
    "STARTER_PLAYBOOKS",
    "INVESTMENT_TEAM_ARCHETYPES",
    "PlaybookRoleHint",
    "TeamPlaybook",
    "get_playbook",
    "render_playbook_guidance",
    "render_team_formation_guidance",
  ):
    assert not hasattr(playbooks_mod, retired), f"{retired} must be deleted from api.agent.teams.playbooks"
    assert not hasattr(teams_pkg, retired), f"{retired} must be deleted from api.agent.teams"


def test_queued_team_member_runs_automatically_when_active_slot_frees() -> None:
  async def _run() -> None:
    env = TeamEnvelope(
      tier="interactive",
      max_active_members=1,
      max_total_spawns=None,
      default_member_turn_budget=80,
      team_max_total_turns=None,
      max_handoff_rounds=10,
      stall_timeout_seconds=600,
    )
    coord = TeamCoordinator("tm_queue", envelope=env)
    order: list[str] = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def first_handler(role: str, unread: list[TeamPost], turn: int) -> bool:
      order.append(f"start:{role}")
      first_started.set()
      await release_first.wait()
      order.append(f"done:{role}")
      return False

    async def second_handler(role: str, unread: list[TeamPost], turn: int) -> bool:
      order.append(f"start:{role}")
      await coord.post_team_message(
        caller_role=role,
        mentions=("lead",),
        kind="done",
        text="@lead Queued specialist completed.",
      )
      order.append(f"done:{role}")
      return False

    res1 = await coord.team_add_member(
      caller_role="lead",
      role="spec_a",
      brief="Run first.",
      mode="analyst_readonly",
      member_handler=first_handler,
    )
    assert res1["status"] == "added"
    await asyncio.wait_for(first_started.wait(), timeout=2.0)

    res2 = await coord.team_add_member(
      caller_role="lead",
      role="spec_b",
      brief="Queue behind spec_a and run once promoted.",
      mode="analyst_readonly",
      member_handler=second_handler,
    )
    assert res2["status"] == "queued"
    assert res2["member"]["status"] == "queued"
    assert order == ["start:spec_a"]

    release_first.set()
    woke = await coord.wait_team_board(caller_role="lead", since_seq=0, mentions_only=True, timeout=3.0)
    assert any(p["kind"] == "done" and p["sender_role"] == "spec_b" for p in woke)
    assert order == ["start:spec_a", "done:spec_a", "start:spec_b", "done:spec_b"]

    final = await coord.shutdown()
    assert final.phase == "completed"

  asyncio.run(_run())
