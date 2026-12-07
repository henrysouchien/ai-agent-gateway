"""Run-and-loop diagnostic bounds: packaged defaults under one live operator file."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from agent_gateway import run_settings
from agent_gateway.run_settings import (
  RunSettingsError,
  load_run_settings,
  operator_overrides,
  pinned_run_settings,
  set_operator_setting,
  settings_lock_path,
  settings_path,
)

PACKAGED = json.loads(Path(run_settings.__file__).with_name("run_settings.defaults.json").read_text())


@pytest.fixture(autouse=True)
def operator_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  path = tmp_path / "config" / "run-settings.json"
  monkeypatch.setenv("HANK_RUN_SETTINGS_PATH", str(path))
  run_settings._cache.clear()
  return path


def test_without_an_operator_file_the_packaged_defaults_apply(operator_file: Path) -> None:
  assert not operator_file.exists()
  assert settings_path() == operator_file
  assert load_run_settings().to_dict() == PACKAGED
  assert operator_overrides() == {}


def test_set_is_seen_by_the_next_load_and_written_in_place(operator_file: Path) -> None:
  assert load_run_settings().writer_soft_turn_budget is None

  assert set_operator_setting("writer_soft_turn_budget", 30).writer_soft_turn_budget == 30
  inode = operator_file.stat().st_ino
  set_operator_setting("context_warning_pct", 90)

  assert operator_file.stat().st_ino == inode
  assert operator_overrides() == {"writer_soft_turn_budget": 30, "context_warning_pct": 90}
  assert settings_lock_path() == operator_file.with_name("run-settings.json.lock")
  assert load_run_settings().context_warning_pct == 90


def test_a_hand_edited_file_is_seen_without_a_restart(operator_file: Path) -> None:
  operator_file.parent.mkdir(parents=True)
  operator_file.write_text('{"fork_soft_turn_budget": 4}\n')
  assert load_run_settings().fork_soft_turn_budget == 4

  operator_file.write_text('{"fork_soft_turn_budget": 7}\n')
  stat = operator_file.stat()
  os.utime(operator_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))

  assert load_run_settings().fork_soft_turn_budget == 7


def test_the_cli_text_form_parses_json_and_null(operator_file: Path) -> None:
  assert set_operator_setting("writer_soft_turn_budget", "40").writer_soft_turn_budget == 40
  assert set_operator_setting("soft_budget_final_factor", "2.5").soft_budget_final_factor == 2.5

  assert set_operator_setting("writer_soft_turn_budget", "null").writer_soft_turn_budget is None
  assert operator_overrides()["writer_soft_turn_budget"] is None
  set_operator_setting("repeat_tool_error_limit", "3")
  assert set_operator_setting("repeat_tool_error_limit", "none").repeat_tool_error_limit is None


@pytest.mark.parametrize(
  ("key", "value"),
  [
    ("writer_soft_turn_budget", 0),
    ("autonomous_soft_turn_budget", 0),
    ("child_soft_turn_budget", "many"),
    ("child_soft_turn_budget", 1.5),
    ("child_soft_turn_budget", True),
    ("child_soft_turn_budget", 0),
    ("fork_soft_turn_budget", 0),
    ("advisor_soft_call_budget", 0),
    ("soft_budget_final_factor", 0.9),
    ("soft_budget_grace_turns", -1),
    ("child_silence_timeout_seconds", -1),
    ("max_spawn_depth", 1.5),
    ("max_concurrent_children", 0),
    ("team_max_active_members", 0),
    ("team_max_active_members", None),
    ("team_max_total_spawns", 0),
    ("team_member_soft_turn_budget", 0),
    ("team_soft_turn_budget", 0),
    ("team_max_handoff_rounds", 0),
    ("team_stall_timeout_seconds", -1),
    ("context_warning_pct", 101),
    ("compaction_trigger_pct", 0),
    ("tool_result_aging_after_replies", 0),
    ("tool_result_aging_min_chars", 0),
    ("tool_result_aging_step_replies", 0),
    ("model_context_limit", 0),
    ("child_soft_turn_budget", {"nested": 1}),
    ("not_a_setting", 1),
    ("context_warning_pct.nested", 1),
  ],
)
def test_a_rejected_set_leaves_the_file_bytes_unchanged(operator_file: Path, key: str, value: object) -> None:
  set_operator_setting("fork_soft_turn_budget", 5)
  before = operator_file.read_bytes()

  with pytest.raises(RunSettingsError):
    set_operator_setting(key, value)

  assert operator_file.read_bytes() == before
  assert load_run_settings().fork_soft_turn_budget == 5


def test_a_negative_spawn_depth_is_accepted_as_the_disabled_bound(operator_file: Path) -> None:
  assert set_operator_setting("max_spawn_depth", -1).max_spawn_depth == -1
  assert pinned_run_settings(max_spawn_depth=-1).max_spawn_depth == -1


def test_a_rejected_set_creates_no_file(operator_file: Path) -> None:
  with pytest.raises(RunSettingsError):
    set_operator_setting("max_spawn_depth", "deep")

  assert not operator_file.exists()


def test_pinned_ignores_the_operator_file(operator_file: Path) -> None:
  set_operator_setting("writer_soft_turn_budget", 9)
  operator_file.write_text("not json at all")

  pinned = pinned_run_settings(max_spawn_depth=1)

  assert pinned.max_spawn_depth == 1
  assert pinned.writer_soft_turn_budget is None
  assert {**pinned.to_dict(), "max_spawn_depth": 2} == PACKAGED
  with pytest.raises(RunSettingsError):
    pinned_run_settings(max_concurrent_children=0)
  with pytest.raises(RunSettingsError):
    pinned_run_settings(unknown_bound=1)


def test_soft_turn_threshold_by_kind(operator_file: Path) -> None:
  settings = load_run_settings()
  assert settings.soft_turn_threshold("writer") is None
  assert settings.soft_turn_threshold("fork") == 40
  assert settings.soft_turn_threshold("sub_agent") == 200
  assert settings.soft_turn_threshold("autonomous") == 200

  set_operator_setting("writer_soft_turn_budget", 25)
  set_operator_setting("autonomous_soft_turn_budget", 120)
  set_operator_setting("child_soft_turn_budget", 50)
  set_operator_setting("fork_soft_turn_budget", 3)
  settings = load_run_settings()

  assert settings.soft_turn_threshold("writer") == 25
  assert settings.soft_turn_threshold("fork") == 3
  assert settings.soft_turn_threshold("sub_agent") == 50
  assert settings.soft_turn_threshold("autonomous") == 120
  assert pinned_run_settings(writer_soft_turn_budget=2).soft_turn_threshold("writer") == 2

  # Nullable child, fork, and autonomous budgets disable the soft ladder cleanly.
  set_operator_setting("autonomous_soft_turn_budget", None)
  set_operator_setting("child_soft_turn_budget", None)
  set_operator_setting("fork_soft_turn_budget", None)
  disabled = load_run_settings()
  assert disabled.soft_turn_threshold("autonomous") is None
  assert disabled.soft_turn_threshold("sub_agent") is None
  assert disabled.soft_turn_threshold("fork") is None

@pytest.mark.parametrize(
  ("content", "expected_depth", "expected_pct"),
  [
    ("{not json", 2, 80),                                   # not JSON: every default
    ("[1, 2]", 2, 80),                                      # not an object: every default
    ('{"unknown_bound": 1, "max_spawn_depth": 5}', 5, 80),  # unknown key dropped, valid key applies
    ('{"max_spawn_depth": "deep", "context_warning_pct": 90}', 2, 90),  # bad value keeps ITS default
    ('{"context_warning_pct": 500}', 2, 80),                # out of range keeps its default
  ],
)
def test_a_bad_operator_file_is_observed_never_refused(
  operator_file: Path, content: str, expected_depth: int, expected_pct: int, caplog: pytest.LogCaptureFixture,
) -> None:
  # Operator config inside the trust boundary is observed, never refused (ruled 2026-10-10):
  # the run keeps going on the packaged default for the bad setting, with one warning per
  # file change, and the writer is the only place a bad value is rejected.
  operator_file.parent.mkdir(parents=True)
  operator_file.write_text(content)

  with caplog.at_level(logging.WARNING, logger="agent_gateway.run_settings"):
    first = load_run_settings()
    second = load_run_settings()
  assert first.max_spawn_depth == expected_depth
  assert first.context_warning_pct == expected_pct
  assert second == first
  warnings = [rec for rec in caplog.records if "run settings file" in rec.getMessage()]
  assert len(warnings) == 1, [rec.getMessage() for rec in warnings]
  assert str(operator_file) in warnings[0].getMessage()


def test_an_int_too_large_for_a_float_setting_is_observed_not_raised(
  operator_file: Path, caplog: pytest.LogCaptureFixture,
) -> None:
  operator_file.parent.mkdir(parents=True)
  operator_file.write_text(json.dumps({"child_silence_timeout_seconds": 10 ** 400, "max_spawn_depth": 3}))

  with caplog.at_level(logging.WARNING, logger="agent_gateway.run_settings"):
    settings = load_run_settings()
  assert settings.child_silence_timeout_seconds == 600.0
  assert settings.max_spawn_depth == 3
  assert any("child_silence_timeout_seconds" in rec.getMessage() for rec in caplog.records)
  with pytest.raises(RunSettingsError):
    set_operator_setting("child_silence_timeout_seconds", 10 ** 400)


def test_the_writer_still_rejects_a_bad_value(operator_file: Path) -> None:
  with pytest.raises(RunSettingsError):
    set_operator_setting("context_warning_pct", 500)
  assert not operator_file.exists()


def test_run_settings_carry_no_approval_policy(operator_file: Path) -> None:
  assert "approval_policy" not in PACKAGED
  assert "approve_live_orders" not in PACKAGED
  assert "approval_policy" not in load_run_settings().to_dict()
  assert "approval_policy" not in pinned_run_settings().to_dict()


@pytest.mark.parametrize("mode", ["approve_all", "ask_all", "unknown", True, None])
def test_an_operator_file_holding_approval_policy_has_it_ignored_with_a_warning(
  operator_file: Path, caplog: pytest.LogCaptureFixture, mode: object,
) -> None:
  operator_file.parent.mkdir(parents=True)
  operator_file.write_text(json.dumps({"approval_policy": mode, "context_warning_pct": 90}))
  with caplog.at_level(logging.WARNING, logger=run_settings.logger.name):
    settings = load_run_settings()
  assert settings.context_warning_pct == 90
  assert "approval_policy" not in settings.to_dict()
  assert any(
    "unknown key approval_policy ignored" in rec.getMessage() for rec in caplog.records
  )


def _stale_operator_file(operator_file: Path) -> bytes:
  operator_file.parent.mkdir(parents=True)
  operator_file.write_text(json.dumps({
    "approval_policy": "ask_all", "approve_live_orders": True, "context_warning_pct": 90,
  }))
  return operator_file.read_bytes()


def test_a_file_that_still_holds_deleted_keys_can_be_written_and_keeps_them(
  operator_file: Path, caplog: pytest.LogCaptureFixture,
) -> None:
  _stale_operator_file(operator_file)
  with caplog.at_level(logging.WARNING, logger=run_settings.logger.name):
    written = set_operator_setting("context_warning_pct", 85)
  assert written.context_warning_pct == 85
  assert load_run_settings().context_warning_pct == 85
  stored = json.loads(operator_file.read_bytes())
  assert stored == {"approval_policy": "ask_all", "approve_live_orders": True, "context_warning_pct": 85}
  messages = [rec.getMessage() for rec in caplog.records]
  assert any("unknown key approval_policy ignored" in message for message in messages)
  assert any("unknown key approve_live_orders ignored" in message for message in messages)


def test_a_file_with_stale_keys_still_refuses_a_bad_value_for_a_known_key(operator_file: Path) -> None:
  before = _stale_operator_file(operator_file)
  with pytest.raises(RunSettingsError, match="context_warning_pct"):
    set_operator_setting("context_warning_pct", 500)
  assert operator_file.read_bytes() == before


@pytest.mark.parametrize("key", ["approval_policy", "approve_live_orders"])
def test_a_deleted_key_is_refused_as_an_unknown_setting_and_the_file_is_unchanged(
  operator_file: Path, key: str,
) -> None:
  before = _stale_operator_file(operator_file)
  with pytest.raises(RunSettingsError, match=f"unknown run setting '{key}'"):
    set_operator_setting(key, "ask_all")
  assert operator_file.read_bytes() == before
  with pytest.raises(RunSettingsError, match=key):
    pinned_run_settings(**{key: "ask_all"})
