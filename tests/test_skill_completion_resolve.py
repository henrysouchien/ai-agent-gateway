from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import pytest

from agent_gateway import AgentRunner, AgentSessionLog
from agent_gateway.desk_marker import DESK_MARKER_NAME
from agent_gateway.skill_completion_resolve import (
  CompletionRecordRefusal,
  close_completion_record,
  inspect_completion_record,
  main,
  rebind_completion_intent,
)
from agent_gateway.skill_completion_wal import (
  SkillCompletionEffectConflict,
  SkillCompletionWal,
  SkillCompletionWalBlocked,
  SkillCompletionWorkspaceChanged,
  TopLevelSkillCompletionEffectPlan,
)
from test_runner_top_level_skill_lifecycle import (
  _control_root_intent_case,
  _copy_desk_in_place,
  _metadata,
  _recover_once,
  _run,
  _tree,
)

RUN_ID = _metadata().skill_run_id


def _state(state_path: Path) -> Any:
  return json.loads(state_path.read_text(encoding="utf-8"))


def _mismatched_intent(
  tmp_path: Path,
  *,
  effect_schema: int = 1,
) -> tuple[
  Callable[..., AgentRunner],
  AgentSessionLog,
  SkillCompletionWal,
  dict[str, Any],
  Path,
  Path,
]:
  """Alice's unapplied intent after her desk was copied: tonight's block.

  A schema-1 intent no longer matches the copy's inode. A schema-2 intent
  matches a copy, so its mismatch is a desk that lost its marker.
  """

  later_run, log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
    effect_schema=effect_schema,
  )
  control = state_path.parents[2]
  _copy_desk_in_place(control)
  if effect_schema == 2:
    (control / DESK_MARKER_NAME).unlink()
  with pytest.raises(SkillCompletionWorkspaceChanged):
    _recover_once(later_run())
  assert wal.load() == intent
  return later_run, log, wal, intent, state_path, control


def _results(log: AgentSessionLog) -> list[dict[str, Any]]:
  entries, _ = _run(log.query(order="asc"))
  return [
    entry.event
    for entry in entries
    if entry.event.get("type") == "skill_result_captured"
    and entry.event.get("skill_run_id") == RUN_ID
  ]


def _terminals(log: AgentSessionLog) -> list[dict[str, Any]]:
  entries, _ = _run(log.query(order="asc"))
  return [
    entry.event
    for entry in entries
    if entry.event.get("type") in {"stream_complete", "error"}
    and entry.event.get("skill_run_id") == RUN_ID
  ]


def test_show_reports_the_record_and_the_target_and_writes_nothing(
  tmp_path: Path,
) -> None:
  _later_run, log, _wal, intent, _state_path, control = _mismatched_intent(
    tmp_path,
  )
  desk_before = _tree(control)
  sessions_before = _tree(log.path.parent)

  view = inspect_completion_record(
    log.path,
    effect_root=control,
    person="alice",
  )

  assert view["record_type"] == "intent"
  assert view["skill_run_id"] == RUN_ID
  assert view["effect"]["target"] == "notes/default/skill_state.json"
  assert view["effect"]["bound_to"] == {
    "workspace_identity": intent["effect"]["workspace_identity"],
  }
  assert view["binding"] == {
    "matches": False,
    "reason": "workspace_identity_changed",
  }
  assert view["target"]["equals_before"] is True
  assert view["target"]["equals_after"] is False
  assert view["desk_marker"] is None
  assert view["actions"]["rebind"]["allowed"] is True
  assert view["actions"]["close"]["allowed"] is True
  assert _tree(control) == desk_before
  assert _tree(log.path.parent) == sessions_before


@pytest.mark.parametrize("effect_schema", [1, 2])
def test_rebind_binds_an_unapplied_intent_and_the_next_run_applies_it(
  tmp_path: Path,
  effect_schema: int,
) -> None:
  later_run, log, wal, intent, state_path, control = _mismatched_intent(
    tmp_path,
    effect_schema=effect_schema,
  )

  outcome = rebind_completion_intent(
    log.path,
    effect_root=control,
    person="alice",
    skill_run_id=RUN_ID,
  )

  assert outcome["outcome"] == "rebound"
  assert outcome["binding"] == {"matches": True, "reason": None}
  rebound = wal.load()
  assert rebound is not None
  assert rebound["record_type"] == "intent"
  assert rebound["effect"]["schema_version"] == 2
  assert rebound["effect"]["desk"]["person"] == "alice"
  assert rebound["result"] == intent["result"]
  assert rebound["terminal"] == intent["terminal"]
  # Rebinding applies nothing itself.
  assert _state(state_path) == {"run_count": 3}

  _recover_once(later_run())

  settled = wal.load()
  assert settled is not None
  assert settled["record_type"] == "settled"
  assert _state(state_path) == {"run_count": 4}
  assert [result["outcome"] for result in _results(log)] == ["success"]
  # The person is unblocked: the next run recovers nothing and is admitted.
  _recover_once(later_run())


def test_rebind_settles_an_intent_whose_effect_the_desk_already_holds(
  tmp_path: Path,
) -> None:
  later_run, log, wal, _intent, state_path, control = _mismatched_intent(
    tmp_path,
  )
  # The desk was copied after the state write and before the result was
  # recorded: the target equals the after digest.
  state_path.write_text('{"run_count":4}\n', encoding="utf-8")

  view = inspect_completion_record(
    log.path, effect_root=control, person="alice",
  )
  assert view["target"]["equals_after"] is True
  with pytest.raises(CompletionRecordRefusal, match="rebind settles it"):
    close_completion_record(
      log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
    )
  rebind_completion_intent(
    log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
  )
  _recover_once(later_run())

  settled = wal.load()
  assert settled is not None
  assert settled["record_type"] == "settled"
  assert _state(state_path) == {"run_count": 4}
  assert [result["outcome"] for result in _results(log)] == ["success"]


def test_close_applies_nothing_and_the_next_run_records_the_run_as_failed(
  tmp_path: Path,
) -> None:
  later_run, log, wal, _intent, state_path, control = _mismatched_intent(
    tmp_path,
  )
  desk_before = _tree(control)

  outcome = close_completion_record(
    log.path,
    effect_root=control,
    person="alice",
    skill_run_id=RUN_ID,
  )

  assert outcome["outcome"] == "closed"
  closed = wal.load()
  assert closed is not None
  assert closed["record_type"] == "closed"
  assert closed["reason"] == "operator_closed_not_applied"

  _recover_once(later_run())

  settled = wal.load()
  assert settled is not None
  assert settled["record_type"] == "settled"
  # Closing and settling the closure wrote nothing to the desk.
  assert _tree(control) == desk_before
  assert _state(state_path) == {"run_count": 3}
  [result] = _results(log)
  assert result["outcome"] == "error"
  assert "closed by an operator" in result["error"]
  assert "operator_closed_not_applied" in result["error"]
  _recover_once(later_run())


@pytest.mark.parametrize("resolve", [rebind_completion_intent, close_completion_record])
def test_resolution_refuses_a_target_that_matches_neither_digest(
  tmp_path: Path,
  resolve: Callable[..., dict[str, Any]],
) -> None:
  later_run, log, wal, intent, state_path, control = _mismatched_intent(
    tmp_path,
  )
  state_path.write_text('{"run_count":9}\n', encoding="utf-8")
  desk_before = _tree(control)

  view = inspect_completion_record(
    log.path, effect_root=control, person="alice",
  )
  assert view["target"]["equals_before"] is False
  assert view["target"]["equals_after"] is False
  with pytest.raises(CompletionRecordRefusal, match="matches neither"):
    resolve(
      log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
    )

  assert wal.load() == intent
  assert _tree(control) == desk_before
  # Still refused, still kept: the block is the operator's to judge.
  with pytest.raises(SkillCompletionWorkspaceChanged):
    _recover_once(later_run())
  assert wal.load() == intent


def test_resolution_refuses_another_person_another_run_and_a_held_lease(
  tmp_path: Path,
) -> None:
  later_run, log, wal, intent, _state_path, control = _mismatched_intent(
    tmp_path,
    effect_schema=2,
  )
  desk_before = _tree(control)

  # The record names alice: no operator statement rebinds it for bob.
  with pytest.raises(CompletionRecordRefusal, match="another person"):
    rebind_completion_intent(
      log.path, effect_root=control, person="bob", skill_run_id=RUN_ID,
    )
  with pytest.raises(CompletionRecordRefusal, match="another person"):
    close_completion_record(
      log.path, effect_root=control, person="bob", skill_run_id=RUN_ID,
    )
  with pytest.raises(CompletionRecordRefusal, match="not skill-run-other"):
    rebind_completion_intent(
      log.path, effect_root=control, person="alice",
      skill_run_id="skill-run-other",
    )
  holder = later_run()
  try:
    with pytest.raises(CompletionRecordRefusal, match="writer lease"):
      rebind_completion_intent(
        log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
      )
  finally:
    assert holder._top_level_skill_admission is not None
    holder._top_level_skill_admission.release()

  assert wal.load() == intent
  assert _tree(control) == desk_before


def test_resolution_refuses_a_desk_minted_for_another_person(
  tmp_path: Path,
) -> None:
  # A schema-1 record names no person: the desk the operator points at does.
  _later_run, log, wal, intent, state_path, control = _mismatched_intent(
    tmp_path,
  )
  bobs = tmp_path / "user-data" / "users" / "bob" / "control"
  bobs_state = bobs / state_path.relative_to(control)
  bobs_state.parent.mkdir(parents=True)
  bobs_state.write_text('{"run_count":3}\n', encoding="utf-8")
  # Bob's desk holds his own marker and, by coincidence, the same state.
  TopLevelSkillCompletionEffectPlan.canonical_json_update(
    workspace_path=bobs,
    target_path=bobs_state,
    update=lambda _exists, before: before,
    person="bob",
  )
  desk_before = _tree(bobs)

  view = inspect_completion_record(log.path, effect_root=bobs, person="alice")
  assert view["target"]["equals_before"] is True
  with pytest.raises(CompletionRecordRefusal, match="made for another person"):
    rebind_completion_intent(
      log.path, effect_root=bobs, person="alice", skill_run_id=RUN_ID,
    )

  assert wal.load() == intent
  assert _tree(bobs) == desk_before


def test_a_record_bound_to_this_desk_is_not_the_operators_to_resolve(
  tmp_path: Path,
) -> None:
  later_run, log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
  )
  control = state_path.parents[2]

  for resolve in (rebind_completion_intent, close_completion_record):
    with pytest.raises(CompletionRecordRefusal, match="bound to this desk"):
      resolve(
        log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
      )
  assert wal.load() == intent

  _recover_once(later_run())
  assert _state(state_path) == {"run_count": 4}


def test_close_unblocks_an_ambiguous_record_once_its_target_is_proven(
  tmp_path: Path,
) -> None:
  later_run, log, wal, _intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
  )
  control = state_path.parents[2]
  state_path.write_text('{"run_count":9}\n', encoding="utf-8")
  with pytest.raises(SkillCompletionEffectConflict, match="neither"):
    _recover_once(later_run())
  with pytest.raises(SkillCompletionWalBlocked) as blocked:
    _recover_once(later_run())
  assert f"--session-log {log.path}" in str(blocked.value)
  ambiguous = wal.load()
  assert ambiguous is not None
  assert ambiguous["record_type"] == "ambiguous"

  # While the target matches neither digest nothing can be proven.
  with pytest.raises(CompletionRecordRefusal, match="matches neither"):
    close_completion_record(
      log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
    )
  assert wal.load() == ambiguous

  state_path.write_text('{"run_count":3}\n', encoding="utf-8")
  desk_before = _tree(control)
  sessions_before = _tree(log.path.parent)
  view = inspect_completion_record(
    log.path, effect_root=control, person="alice",
  )
  assert view["record_type"] == "ambiguous"
  assert view["reason"] == "effect_target_digest_conflict"
  assert view["effect"]["target"] == "notes/default/skill_state.json"
  assert view["target"]["equals_before"] is True
  # Reading the effect back from the session log's guard event wrote nothing.
  assert _tree(control) == desk_before
  assert _tree(log.path.parent) == sessions_before
  # The tombstone kept no intent: there is nothing left to rebind.
  with pytest.raises(CompletionRecordRefusal, match="only be closed"):
    rebind_completion_intent(
      log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
    )
  outcome = close_completion_record(
    log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
  )
  assert outcome["outcome"] == "closed"

  _recover_once(later_run())

  assert _state(state_path) == {"run_count": 3}
  [result] = _results(log)
  assert result["outcome"] == "error"
  assert "operator_closed_not_applied" in result["error"]
  _recover_once(later_run())


def test_close_refuses_an_intent_whose_result_is_already_recorded(
  tmp_path: Path,
) -> None:
  # The completion applied its effect and appended its result, then stopped
  # before its terminal; the desk was then restored from an earlier copy, so
  # the target equals the before digest while the log already says success.
  later_run, log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
    effect_schema=1,
  )
  control = state_path.parents[2]
  log.append_sync(intent["result"])
  _copy_desk_in_place(control)
  with pytest.raises(SkillCompletionWorkspaceChanged):
    _recover_once(later_run())

  # Closing as not applied would leave a recorded success without its effect.
  with pytest.raises(CompletionRecordRefusal, match="already recorded"):
    close_completion_record(
      log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
    )
  assert wal.load() == intent
  assert _terminals(log) == []
  view = inspect_completion_record(
    log.path, effect_root=control, person="alice",
  )
  assert view["target"]["equals_before"] is True
  assert view["recorded_result"] == {"outcome": "success"}
  assert view["actions"]["close"]["allowed"] is False
  assert view["actions"]["rebind"]["allowed"] is True

  rebind_completion_intent(
    log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
  )
  _recover_once(later_run())

  settled = wal.load()
  assert settled is not None
  assert settled["record_type"] == "settled"
  # The recorded success now has its effect and its terminal, once each.
  assert _state(state_path) == {"run_count": 4}
  assert [result["outcome"] for result in _results(log)] == ["success"]
  assert [
    terminal["terminal_disposition"] for terminal in _terminals(log)
  ] == ["completed"]
  _recover_once(later_run())


def test_an_ambiguous_record_with_a_recorded_result_closes_only_as_applied(
  tmp_path: Path,
) -> None:
  later_run, log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
  )
  control = state_path.parents[2]
  # The result was appended, then the target was found matching neither
  # digest: the tombstone replaced an intent whose outcome is published.
  log.append_sync(intent["result"])
  state_path.write_text('{"run_count":9}\n', encoding="utf-8")
  with pytest.raises(SkillCompletionEffectConflict, match="neither"):
    _recover_once(later_run())
  ambiguous = wal.load()
  assert ambiguous is not None
  assert ambiguous["record_type"] == "ambiguous"

  # Back at its before state the recorded success has no effect, and the
  # tombstone kept nothing that could apply it.
  state_path.write_text('{"run_count":3}\n', encoding="utf-8")
  with pytest.raises(CompletionRecordRefusal, match="already recorded"):
    close_completion_record(
      log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
    )
  assert wal.load() == ambiguous
  with pytest.raises(SkillCompletionWalBlocked):
    _recover_once(later_run())

  # With the effect on the desk the recorded result stands.
  state_path.write_text('{"run_count":4}\n', encoding="utf-8")
  outcome = close_completion_record(
    log.path, effect_root=control, person="alice", skill_run_id=RUN_ID,
  )
  assert outcome["outcome"] == "closed"
  closed = wal.load()
  assert closed is not None
  assert closed["reason"] == "operator_closed_effect_applied"

  _recover_once(later_run())

  assert _state(state_path) == {"run_count": 4}
  assert [result["outcome"] for result in _results(log)] == ["success"]
  assert [
    terminal["terminal_disposition"] for terminal in _terminals(log)
  ] == ["completed"]
  _recover_once(later_run())


def test_the_command_shows_then_rebinds_and_reports_a_refusal(
  tmp_path: Path,
  capsys: pytest.CaptureFixture[str],
) -> None:
  later_run, log, wal, intent, state_path, _control = _mismatched_intent(
    tmp_path,
  )
  where = [
    "--session-log", str(log.path),
    "--user-data-dir", str(tmp_path / "user-data"),
  ]

  assert main(["show", *where, "--person", "alice", "--json"]) == 0
  shown = json.loads(capsys.readouterr().out)
  assert shown["skill_run_id"] == RUN_ID
  assert shown["target"]["equals_before"] is True
  assert shown["actions"]["rebind"]["allowed"] is True

  assert main(["show", *where, "--person", "alice"]) == 0
  text = capsys.readouterr().out
  assert f"intent (skill run {RUN_ID})" in text
  assert "equals before digest: True; equals after digest: False" in text

  # Bob has no desk in this user-data directory: unreadable, nothing written.
  assert main([
    "rebind", *where, "--person", "bob", "--skill-run-id", RUN_ID,
  ]) == 2
  assert capsys.readouterr().err.startswith("error: ")
  assert main([
    "close", *where, "--person", "alice", "--skill-run-id", "skill-run-other",
  ]) == 1
  assert capsys.readouterr().err.startswith("refused: ")
  assert wal.load() == intent

  assert main([
    "rebind", *where, "--person", "alice", "--skill-run-id", RUN_ID, "--json",
  ]) == 0
  assert json.loads(capsys.readouterr().out)["outcome"] == "rebound"
  _recover_once(later_run())
  assert _state(state_path) == {"run_count": 4}
