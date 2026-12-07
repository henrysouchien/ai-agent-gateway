"""Standing lane commissioning, pure occurrence derivation, pause/resume, and runner hook (`w-6dbd8d`)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from agent_gateway.control_plane.schedules import (
  AgentRunScheduleCadence,
  AgentRunScheduleDispatch,
  AgentRunScheduleRunner,
  AgentRunScheduleStore,
  StandingLaneAuthorityBounds,
  StandingLaneBriefTemplate,
  StandingLaneConflictError,
  StandingLaneEscalationRule,
  StandingLaneQuietRule,
  StandingLaneSpec,
  compute_standing_lane_occurrences,
)


T0 = datetime(2026, 11, 9, 8, 0, tzinfo=timezone.utc)
USER = "1001"


def _cadence(hour: str = "09:00") -> AgentRunScheduleCadence:
  return AgentRunScheduleCadence(type="daily", time_of_day=hour)


def _dispatch() -> AgentRunScheduleDispatch:
  return AgentRunScheduleDispatch(
    kind="autonomous",
    profile="analyst",
    mode="task",
    ticker="MSFT",
    task="Check filings for material guidance updates.",
  )


def _spec(
  *,
  admit_exception_job: bool = True,
  deadline_seconds: int = 1800,
) -> StandingLaneSpec:
  return StandingLaneSpec(
    owner="analyst:desk",
    brief_template=StandingLaneBriefTemplate(
      goal="Monitor MSFT 8-K filings",
      deliverables=["File exception note when guidance changes"],
      quality_bar=["Cite filing accession"],
    ),
    deadline_seconds=deadline_seconds,
    authority_bounds=StandingLaneAuthorityBounds(
      authority_classes=["draft", "read_only"],
      max_open_exception_jobs=2,
    ),
    quiet_rule=StandingLaneQuietRule(
      kind="no_material_change",
      summary="No filing delta.",
    ),
    escalation_rule=StandingLaneEscalationRule(
      triggers=["guidance_revision"],
      admit_exception_job=admit_exception_job,
    ),
  )


def test_commission_arm_idempotent_replay_and_conflict(tmp_path: Path) -> None:
  store = AgentRunScheduleStore(tmp_path / "agent_run_schedules.json")
  assert store.write_seq() == 0

  rec1, disp1 = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="arm",
    name="msft-filing-watch",
    timezone_name="UTC",
    cadence=_cadence("09:00"),
    dispatch=_dispatch(),
    standing_lane=_spec(),
    request_id="req-arm-1",
    now=T0,
  )
  assert disp1 == "created"
  assert store.write_seq() == 1
  lane_id = rec1["schedule_id"]
  assert rec1["next_run_at"] == "2026-11-09T09:00:00Z"

  rec2, disp2 = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="arm",
    name="msft-filing-watch",
    timezone_name="UTC",
    cadence=_cadence("09:00"),
    dispatch=_dispatch(),
    standing_lane=_spec(),
    request_id="req-arm-1",
    now=T0 + timedelta(minutes=5),
  )
  assert disp2 == "replayed"
  assert rec2["schedule_id"] == lane_id
  assert store.write_seq() == 1

  with pytest.raises(StandingLaneConflictError):
    store.commission_standing_lane(
      owner_user_id=USER,
      live_role="owner",
      action="arm",
      name="different-lane-name",
      timezone_name="UTC",
      cadence=_cadence("09:00"),
      dispatch=_dispatch(),
      standing_lane=_spec(),
      request_id="req-arm-1",
      now=T0 + timedelta(minutes=5),
    )


def test_pure_occurrence_derivation_detects_due_and_missed_without_writing(tmp_path: Path) -> None:
  path = tmp_path / "agent_run_schedules.json"
  store = AgentRunScheduleStore(path)
  rec, _ = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="arm",
    name="daily-watch",
    timezone_name="UTC",
    cadence=_cadence("09:00"),
    dispatch=_dispatch(),
    standing_lane=_spec(deadline_seconds=1800),
    now=T0,
  )
  before_bytes = path.read_bytes()

  # Within deadline window (09:15 <= 09:30): status is "due"
  within = compute_standing_lane_occurrences(
    rec, as_of=datetime(2026, 11, 9, 9, 15, tzinfo=timezone.utc),
  )
  assert within == [{
    "lane_id": rec["schedule_id"],
    "due_at": "2026-11-09T09:00:00Z",
    "status": "due",
  }]

  # Past deadline window when poller was down (10:00 > 09:30): status is "missed"
  past = compute_standing_lane_occurrences(
    rec, as_of=datetime(2026, 11, 9, 10, 0, tzinfo=timezone.utc),
  )
  assert past == [{
    "lane_id": rec["schedule_id"],
    "due_at": "2026-11-09T09:00:00Z",
    "status": "missed",
  }]
  assert path.read_bytes() == before_bytes


def test_pause_and_resume_suppress_missed_ticks_and_skip_backfill(tmp_path: Path) -> None:
  store = AgentRunScheduleStore(tmp_path / "agent_run_schedules.json")
  rec, _ = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="arm",
    name="daily-watch",
    timezone_name="UTC",
    cadence=_cadence("09:00"),
    dispatch=_dispatch(),
    standing_lane=_spec(deadline_seconds=1800),
    now=T0,
  )
  lane_id = rec["schedule_id"]

  paused_rec, disp = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="pause",
    identifier=lane_id,
    reason="Desk holiday",
    now=datetime(2026, 11, 9, 8, 30, tzinfo=timezone.utc),
  )
  assert disp == "paused"
  assert paused_rec["enabled"] is False
  assert store.due_records(now=datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc)) == []

  # Resume two days later at 10:00: zero backfill of Nov 9 / Nov 10 ticks, next fire is Nov 12 09:00
  resume_at = datetime(2026, 11, 11, 10, 0, tzinfo=timezone.utc)
  resumed_rec, r_disp = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="resume",
    identifier=lane_id,
    now=resume_at,
  )
  assert r_disp == "resumed"
  assert resumed_rec["enabled"] is True
  assert resumed_rec["next_run_at"] == "2026-11-12T09:00:00Z"

  # Ticks inside [paused_at, resumed_at] never appear as missed
  occs = compute_standing_lane_occurrences(
    resumed_rec, as_of=datetime(2026, 11, 11, 12, 0, tzinfo=timezone.utc),
  )
  assert occs == []


def test_cadence_update_and_retire_preserve_prior_occurrence_history(tmp_path: Path) -> None:
  store = AgentRunScheduleStore(tmp_path / "agent_run_schedules.json")
  rec, _ = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="arm",
    name="daily-watch",
    timezone_name="UTC",
    cadence=_cadence("09:00"),
    dispatch=_dispatch(),
    standing_lane=_spec(deadline_seconds=1800),
    now=T0,
  )
  lane_id = rec["schedule_id"]
  store.record_lane_occurrence(
    lane_id,
    due_at="2026-11-09T09:00:00Z",
    status="quiet",
    now=datetime(2026, 11, 9, 9, 5, tzinfo=timezone.utc),
  )

  updated, u_disp = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="update",
    identifier=lane_id,
    cadence=_cadence("14:00"),
    now=datetime(2026, 11, 9, 10, 0, tzinfo=timezone.utc),
  )
  assert u_disp == "updated"
  assert len(updated["standing_lane"]["cadence_revisions"]) == 2
  assert updated["next_run_at"] == "2026-11-09T14:00:00Z"

  retired, ret_disp = store.retire_standing_lane(
    owner_user_id=USER,
    identifier=lane_id,
    actor="analyst:desk",
    reason="Coverage transferred",
    now=datetime(2026, 11, 9, 15, 0, tzinfo=timezone.utc),
  )
  assert ret_disp == "retired"
  assert retired["enabled"] is False
  assert store.due_records(now=datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)) == []

  # Prior quiet occurrence at 09:00 and missed 14:00 tick before 15:00 retirement remain intact;
  # nothing after 15:00 retirement is synthesized.
  occs = compute_standing_lane_occurrences(
    retired, as_of=datetime(2026, 11, 11, 16, 0, tzinfo=timezone.utc),
  )
  assert [o["status"] for o in occs] == ["quiet", "missed"]
  assert [o["due_at"] for o in occs] == [
    "2026-11-09T09:00:00Z",
    "2026-11-09T14:00:00Z",
  ]


@pytest.mark.asyncio
async def test_runner_quiet_tick_records_quiet_without_starting_autonomous_run(
  tmp_path: Path,
) -> None:
  from agent_gateway.artifact_paths import user_desk_root

  users_root = tmp_path / "users"
  store_path = user_desk_root(tmp_path, USER) / "agent-run-schedules.json"
  store = AgentRunScheduleStore(store_path)
  rec, _ = store.commission_standing_lane(
    owner_user_id=USER,
    live_role="owner",
    action="arm",
    name="quiet-watch",
    timezone_name="UTC",
    cadence=_cadence("09:00"),
    dispatch=_dispatch(),
    standing_lane=_spec(admit_exception_job=False),
    now=T0,
  )

  class _ForbidRegistry:
    async def start_run(self, **_kwargs: Any) -> Any:
      raise AssertionError("quiet standing-lane tick must not start an autonomous run")

  runner = AgentRunScheduleRunner(
    store_for=lambda uid: AgentRunScheduleStore(
      user_desk_root(tmp_path, uid) / "agent-run-schedules.json"
    ),
    users_root=users_root,
    autonomous_registry=_ForbidRegistry(),  # type: ignore[arg-type]
    approval_store=None,
    poll_interval_seconds=0.0,
    standing_lane_tick_handler=lambda _s, _r, _now, _cid: {
      "handled": True,
      "status": "quiet",
      "summary": "No material delta.",
    },
  )
  fired = await runner.fire_due(now=datetime(2026, 11, 9, 9, 1, tzinfo=timezone.utc))
  assert len(fired) == 1
  assert fired[0]["status"] == "quiet"
  persisted = store.get_for_owner(USER, rec["schedule_id"])
  assert persisted is not None
  assert persisted["last_status"] == "quiet"
  occs = compute_standing_lane_occurrences(
    persisted, as_of=datetime(2026, 11, 9, 9, 5, tzinfo=timezone.utc),
  )
  assert len(occs) == 1
  assert occs[0]["lane_id"] == rec["schedule_id"]
  assert occs[0]["due_at"] == "2026-11-09T09:00:00Z"
  assert occs[0]["status"] == "quiet"
  assert str(occs[0].get("claim_id") or "").startswith("claim_")


def test_pre_cutover_write_seq_monotonic_malformed_write_seq_and_invalid_arm_identifier(
  tmp_path: Path,
) -> None:
  import json
  from agent_gateway.control_plane.schedules import ScheduleStoreUnreadableError

  path = tmp_path / "lanes.json"
  store = AgentRunScheduleStore(path)
  for idx in range(3):
    store.commission_standing_lane(
      owner_user_id=USER,
      live_role="owner",
      action="arm",
      name=f"lane-{idx}",
      timezone_name="UTC",
      cadence=_cadence(f"0{idx + 7}:00"),
      dispatch=_dispatch(),
      standing_lane=_spec(),
      now=T0,
    )
  # Strip write_seq to simulate a pre-cutover store holding 3 schedules.
  raw = json.loads(path.read_text(encoding="utf-8"))
  del raw["write_seq"]
  path.write_text(json.dumps(raw) + "\n", encoding="utf-8")

  assert store.write_seq() == 3
  # Even deleting one schedule (3 -> 2 schedules) advances write_seq monotonically (3 -> 4).
  first_id = str(raw["schedules"][0]["schedule_id"])
  assert store.delete(USER, first_id) is not None
  assert store.write_seq() == 4

  # Malformed present write_seq fails closed as ScheduleStoreUnreadableError (zero fallback).
  for bad_seq in ("corrupt", -1, True):
    corrupt = json.loads(path.read_text(encoding="utf-8"))
    corrupt["write_seq"] = bad_seq
    path.write_text(json.dumps(corrupt) + "\n", encoding="utf-8")
    with pytest.raises(ScheduleStoreUnreadableError):
      store.write_seq()

  # Invalid non-None identifier on arm raises ValueError rather than silently minting sched_<hex>.
  clean_store = AgentRunScheduleStore(tmp_path / "clean-lanes.json")
  with pytest.raises(ValueError, match="Invalid standing-lane identifier"):
    clean_store.commission_standing_lane(
      owner_user_id=USER,
      live_role="owner",
      action="arm",
      identifier="my-lane",
      name="bad-id-lane",
      timezone_name="UTC",
      cadence=_cadence(),
      dispatch=_dispatch(),
      standing_lane=_spec(),
      now=T0,
    )
