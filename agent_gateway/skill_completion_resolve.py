"""Operator resolution of a completion WAL record that blocks a session log.

  python -m agent_gateway.skill_completion_resolve show   --session-log LOG --user-data-dir DIR --person ID [--json]
  python -m agent_gateway.skill_completion_resolve rebind --session-log LOG --user-data-dir DIR --person ID --skill-run-id RUN [--json]
  python -m agent_gateway.skill_completion_resolve close  --session-log LOG --user-data-dir DIR --person ID --skill-run-id RUN [--json]

Two records refuse every top-level run of a session log: an intent whose
effect is not bound to the desk now at the person's control root (a schema-1
effect after the desk was copied or re-placed, or a schema-2 effect whose desk
marker differs), and an ambiguous tombstone. ``show`` prints the record, the
desk and whether the effect target there equals the before or the after
digest, and writes nothing. ``rebind`` and ``close`` act under the session
log's writer lease and only on what those digests prove:

- ``rebind`` binds an intent to the present desk when its target equals the
  before digest (unapplied) or the after digest (applied, result unsettled);
  the next top-level run applies it or finds it applied, and settles it.
- ``close`` replaces the record with a ``closed`` one when the target proves
  the effect's state. Closing as not applied needs an unapplied effect and a
  skill run with no result on the session log yet: the next top-level run
  then records that run as failed with the closure's reason and applies
  nothing. A result already recorded cannot be taken back, so such an intent
  is rebound instead. An ambiguous record whose effect is on the desk closes
  as applied, and a result it already recorded stands.

Neither acts when the target matches neither digest, when the record names
another person than ``--person``, or when the desk was made for another
person. The desk is ``<user-data-dir>/users/<person>``; the person is the
storage identity, never a login alias. Run it with the interpreter of the
gateway that serves the desk, so the record is written in that gateway's
format.

Exit 0 on success, 1 when the record does not permit the act (the reason is on
stderr and nothing was written), 2 for a usage error or an unreadable store.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

from .agent_session_log import AgentSessionLog
from .artifact_paths import user_desk_root
from .desk_marker import DeskMarkerError
from .run_control import run_control_root
from .skill_completion_wal import (
  COMPLETION_CLOSED_EFFECT_APPLIED,
  COMPLETION_CLOSED_NOT_APPLIED,
  COMPLETION_RECORD_COMMAND,
  SkillCompletionEffectConflict,
  SkillCompletionWal,
  SkillCompletionWalError,
  completion_effect_target_digest,
  completion_effect_workspace_refusal,
  envelope_digest,
  read_completion_effect_desk,
  rebind_completion_effect,
)
from .skill_lifecycle import (
  TopLevelSkillAdmission,
  WriterLeaseAlreadyHeldError,
)
from .user_identity_mapping import (
  StorageIdentityFinding,
  parse_storage_identity,
)

_AMBIGUITY_GUARD = "top_level_skill_completion_ambiguous"


class CompletionRecordRefusal(RuntimeError):
  """The record, as it is now, does not permit the requested resolution."""


def _skill_run_events(
  session_log_path: Path,
  skill_run_id: str,
  event_type: str,
) -> list[dict[str, Any]]:
  """One skill run's events of a type, read without changing the session log."""

  log = AgentSessionLog(
    path=session_log_path,
    _create_active_on_open=False,
    _repair_manifest_on_open=False,
  )
  entries, _cursor = log.query_sync(
    event_types={event_type},
    contains_text=skill_run_id,
    order="asc",
  )
  return [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id") == skill_run_id
  ]


def _recorded_result(
  session_log_path: Path,
  skill_run_id: str,
) -> dict[str, Any] | None:
  """The result the session log already holds for a skill run, if any.

  A completion appends its result after its effect and before its terminal,
  so a run that stopped between the two has published its outcome.
  """

  results = _skill_run_events(
    session_log_path,
    skill_run_id,
    "skill_result_captured",
  )
  if not results:
    return None
  return {"outcome": results[0].get("outcome")}


def _ambiguous_effect_facts(
  session_log_path: Path,
  skill_run_id: str,
) -> dict[str, Any] | None:
  """The effect an ambiguous tombstone replaced, from its guard event.

  The tombstone keeps digests of the result only; the runner wrote the
  effect's target and digests on the session log before it stored it.
  """

  guards = [
    event
    for event in _skill_run_events(
      session_log_path,
      skill_run_id,
      "runtime_guard",
    )
    if event.get("guard") == _AMBIGUITY_GUARD
  ]
  if len(guards) != 1:
    return None
  guard = guards[0]
  facts = {
    "kind": guard.get("effect_kind"),
    "target": guard.get("effect_target"),
    "before_digest": guard.get("effect_before_digest"),
    "after_digest": guard.get("effect_after_digest"),
  }
  if facts["kind"] != "canonical_json_replace_v1" or any(
    type(value) is not str or not value for value in facts.values()
  ):
    return None
  return {**facts, "schema_version": None, "bound_to": None}


def _refused(view: dict[str, Any], why: str) -> dict[str, Any]:
  view["actions"] = {
    "rebind": {"allowed": False, "why": why},
    "close": {"allowed": False, "why": why},
  }
  return view


def _describe(
  wal: SkillCompletionWal,
  record: dict[str, Any] | None,
  *,
  effect_root: Path,
  person: str | None,
) -> dict[str, Any]:
  view: dict[str, Any] = {
    "session_log": str(wal.session_log_path),
    "effect_root": str(effect_root),
    "person": person,
    "record_type": None,
    "skill_run_id": None,
    "reason": None,
    "effect": None,
    "recorded_result": None,
    "target": None,
    "binding": None,
    "desk_marker": None,
    "actions": {},
  }
  if record is None:
    return _refused(view, "the session log has no completion record")
  record_type = record["record_type"]
  skill_run_id = record["skill_run_id"]
  view["record_type"] = record_type
  view["skill_run_id"] = skill_run_id
  view["reason"] = record.get("reason")
  recorded_person: str | None = None
  person_recorded = False
  if record_type == "intent":
    effect = record["effect"]
    if effect["kind"] != "canonical_json_replace_v1":
      return _refused(
        view,
        "the intent carries no effect; the next top-level run of this "
        "session log settles it",
      )
    desk_binding = effect.get("desk")
    if desk_binding is not None:
      person_recorded = True
      recorded_person = desk_binding["person"]
    facts = {
      "schema_version": effect["schema_version"],
      "kind": effect["kind"],
      "target": effect["target"],
      "before_digest": effect["before_digest"],
      "after_digest": effect["after_digest"],
      "bound_to": (
        {"desk": desk_binding}
        if desk_binding is not None
        else {"workspace_identity": effect["workspace_identity"]}
      ),
    }
  elif record_type == "ambiguous":
    found = _ambiguous_effect_facts(wal.session_log_path, skill_run_id)
    if found is None:
      return _refused(
        view,
        f"the session log holds no single {_AMBIGUITY_GUARD} guard event "
        "for this skill run, so its effect cannot be proven",
      )
    facts = found
  else:
    return _refused(view, f"a {record_type} record blocks no run")
  view["effect"] = facts
  recorded_result = _recorded_result(wal.session_log_path, skill_run_id)
  view["recorded_result"] = recorded_result

  person_refusal: str | None = None
  if person_recorded and recorded_person != person:
    person_refusal = "the record is bound to another person"
  try:
    marker = read_completion_effect_desk(effect_root)
  except DeskMarkerError as exc:
    marker = None
    view["desk_marker"] = {"unusable": str(exc)}
    person_refusal = person_refusal or f"the desk marker is unusable: {exc}"
  else:
    view["desk_marker"] = marker.binding() if marker is not None else None
    if marker is not None and marker.person != person:
      person_refusal = person_refusal or (
        "the desk at the effect root was made for another person"
      )

  try:
    digest: str | None = completion_effect_target_digest(
      workspace_path=effect_root,
      target=facts["target"],
    )
  except SkillCompletionEffectConflict:
    digest = None
  equals_before = digest is not None and digest == facts["before_digest"]
  equals_after = digest is not None and digest == facts["after_digest"]
  view["target"] = {
    "path": facts["target"],
    "digest": digest,
    "equals_before": equals_before,
    "equals_after": equals_after,
  }

  if record_type == "intent":
    refusal = completion_effect_workspace_refusal(
      record["effect"],
      expected_workspace=effect_root,
      expected_person=person,
    )
    view["binding"] = {
      "matches": refusal is None,
      "reason": refusal.reason if refusal is not None else None,
    }
    if refusal is None:
      return _refused(
        view,
        "the record is bound to this desk; the next top-level run of this "
        "session log applies and settles it",
      )
  if person_refusal is not None:
    return _refused(view, person_refusal)
  if not equals_before and not equals_after:
    return _refused(
      view,
      "the effect target matches neither the before nor the after digest",
    )
  if record_type == "intent":
    if equals_after:
      close: dict[str, Any] = {
        "allowed": False,
        "why": "the effect is applied here; rebind settles it",
      }
    elif recorded_result is not None:
      close = {
        "allowed": False,
        "why": "this skill run's result is already recorded on the "
        "session log and cannot be taken back; rebind applies its effect "
        "here and settles its terminal",
      }
    else:
      close = {
        "allowed": True,
        "why": "the target equals the before digest: nothing was applied",
        "reason": COMPLETION_CLOSED_NOT_APPLIED,
      }
    view["actions"] = {
      "rebind": {
        "allowed": True,
        "why": (
          "the target equals the after digest: the effect is applied here "
          "and the next run settles its result"
          if equals_after
          else "the target equals the before digest: the effect is "
          "unapplied and the next run applies and settles it"
        ),
      },
      "close": close,
    }
  else:
    if equals_after:
      close = {
        "allowed": True,
        "why": "the target equals the after digest: the effect is applied "
        "here",
        "reason": COMPLETION_CLOSED_EFFECT_APPLIED,
      }
    elif recorded_result is not None:
      close = {
        "allowed": False,
        "why": "this skill run's result is already recorded on the "
        "session log but its effect is not on this desk, and the "
        "tombstone kept no intent to apply it",
      }
    else:
      close = {
        "allowed": True,
        "why": "the target equals the before digest: nothing was applied",
        "reason": COMPLETION_CLOSED_NOT_APPLIED,
      }
    view["actions"] = {
      "rebind": {
        "allowed": False,
        "why": "an ambiguous record no longer holds its intent; it can "
        "only be closed",
      },
      "close": close,
    }
  return view


def inspect_completion_record(
  session_log_path: str | Path,
  *,
  effect_root: str | Path,
  person: str | None,
) -> dict[str, Any]:
  """Describe a session log's completion record against a desk; writes nothing."""

  wal = SkillCompletionWal(session_log_path)
  return _describe(
    wal,
    wal.load(),
    effect_root=Path(effect_root),
    person=person,
  )


def _resolve(
  action: str,
  session_log_path: str | Path,
  *,
  effect_root: str | Path,
  person: str | None,
  skill_run_id: str,
) -> dict[str, Any]:
  root = Path(effect_root)
  wal = SkillCompletionWal(session_log_path)
  # Checked before the lease is taken: acquiring creates the lease file, and
  # a path that names no record must be left exactly as it was.
  if wal.load() is None:
    raise CompletionRecordRefusal(
      "the session log has no completion record"
    )
  try:
    admission = TopLevelSkillAdmission.acquire(wal.session_log_path)
  except WriterLeaseAlreadyHeldError as exc:
    raise CompletionRecordRefusal(
      "a run holds this session log's writer lease; retry when it ends"
    ) from exc
  try:
    record = wal.load()
    view = _describe(wal, record, effect_root=root, person=person)
    if record is None or record["skill_run_id"] != skill_run_id:
      raise CompletionRecordRefusal(
        f"the record is for skill run {view['skill_run_id']}, not "
        f"{skill_run_id}"
      )
    decision = view["actions"][action]
    if not decision["allowed"]:
      raise CompletionRecordRefusal(decision["why"])
    if action == "rebind":
      replacement = {
        "record_type": "intent",
        "skill_run_id": record["skill_run_id"],
        "lifecycle": record["lifecycle"],
        "result": record["result"],
        "terminal": record["terminal"],
        "effect": rebind_completion_effect(
          record["effect"],
          workspace_path=root,
          person=person,
        ),
        "fence": admission.fence,
      }
    else:
      replacement = {
        "record_type": "closed",
        "skill_run_id": record["skill_run_id"],
        "result_digest": (
          envelope_digest(record["result"])
          if record["record_type"] == "intent"
          else record["result_digest"]
        ),
        "terminal_digest": (
          envelope_digest(record["terminal"])
          if record["record_type"] == "intent"
          else record["terminal_digest"]
        ),
        "fence": admission.fence,
        "reason": decision["reason"],
      }
    admission.validate_fence()
    stored = wal.store(replacement)
    return {
      **_describe(wal, stored, effect_root=root, person=person),
      "outcome": "rebound" if action == "rebind" else "closed",
      "resolved": {"why": decision["why"]},
    }
  finally:
    admission.release()


def rebind_completion_intent(
  session_log_path: str | Path,
  *,
  effect_root: str | Path,
  person: str | None,
  skill_run_id: str,
) -> dict[str, Any]:
  """Bind a mismatched intent to the desk now at ``effect_root``.

  Under the session log's writer lease, and only when the target there
  equals the intent's before or after digest and the person matches.
  """

  return _resolve(
    "rebind",
    session_log_path,
    effect_root=effect_root,
    person=person,
    skill_run_id=skill_run_id,
  )


def close_completion_record(
  session_log_path: str | Path,
  *,
  effect_root: str | Path,
  person: str | None,
  skill_run_id: str,
) -> dict[str, Any]:
  """Replace a blocked or mismatched record with a ``closed`` one.

  Under the session log's writer lease, and only when the target at
  ``effect_root`` proves the effect's state.
  """

  return _resolve(
    "close",
    session_log_path,
    effect_root=effect_root,
    person=person,
    skill_run_id=skill_run_id,
  )


def _render(view: dict[str, Any]) -> str:
  lines = [
    f"session log:  {view['session_log']}",
    f"effect root:  {view['effect_root']}",
    f"person:       {view['person']}",
    (
      "record:       none"
      if view["record_type"] is None
      else f"record:       {view['record_type']} "
      f"(skill run {view['skill_run_id']}"
      + (f", {view['reason']}" if view["reason"] else "")
      + ")"
    ),
  ]
  effect = view["effect"]
  if effect is not None:
    lines.append(f"effect:       {effect['kind']} -> {effect['target']}")
    if effect["bound_to"] is not None:
      lines.append(f"bound to:     {json.dumps(effect['bound_to'], sort_keys=True)}")
  marker = view["desk_marker"]
  lines.append(
    "desk marker:  "
    + (json.dumps(marker, sort_keys=True) if marker is not None else "none")
  )
  binding = view["binding"]
  if binding is not None:
    lines.append(
      "binding:      "
      + ("matches this desk" if binding["matches"] else binding["reason"])
    )
  target = view["target"]
  if target is not None:
    lines.append(
      f"target:       equals before digest: {target['equals_before']}; "
      f"equals after digest: {target['equals_after']}"
    )
    recorded = view["recorded_result"]
    lines.append(
      "result:       "
      + (
        f"recorded on the session log ({recorded['outcome']})"
        if recorded is not None
        else "not recorded"
      )
    )
  for action in ("rebind", "close"):
    decision = view["actions"].get(action)
    if decision is not None:
      lines.append(
        f"{action + ':':13} "
        + ("allowed" if decision["allowed"] else "refused")
        + f" ({decision['why']})"
      )
  if "outcome" in view:
    lines.append(f"outcome:      {view['outcome']} ({view['resolved']['why']})")
  return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog=COMPLETION_RECORD_COMMAND,
    description=(__doc__ or "").split("\n\n")[0],
  )
  sub = parser.add_subparsers(dest="command", required=True)
  for name, summary in (
    ("show", "print the record, the desk and the effect target's state; writes nothing"),
    ("rebind", "bind a mismatched intent to the present desk, under the writer lease"),
    ("close", "close a blocked or mismatched record, under the writer lease"),
  ):
    command = sub.add_parser(name, help=summary)
    command.add_argument(
      "--session-log", required=True, type=Path,
      help="the session log whose completion record blocks its runs (the refusal names it)",
    )
    command.add_argument(
      "--user-data-dir", required=True, type=Path,
      help="the user-data directory of the gateway that serves the desk",
    )
    command.add_argument(
      "--person", required=True,
      help="the storage identity whose desk the effect belongs to",
    )
    if name != "show":
      command.add_argument(
        "--skill-run-id", required=True,
        help="the record's skill run id, as show printed it",
      )
    command.add_argument("--json", action="store_true", help="print the result as JSON")
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  try:
    person = parse_storage_identity(args.person).storage_id
    effect_root = run_control_root(
      user_desk_root(args.user_data_dir.expanduser(), person) / "workspace"
    )
    if args.command == "show":
      view = inspect_completion_record(
        args.session_log, effect_root=effect_root, person=person,
      )
    else:
      view = _resolve(
        args.command, args.session_log, effect_root=effect_root,
        person=person, skill_run_id=args.skill_run_id,
      )
  except CompletionRecordRefusal as exc:
    print(f"refused: {exc}", file=sys.stderr)
    return 1
  except (
    SkillCompletionWalError,
    DeskMarkerError,
    StorageIdentityFinding,
    OSError,
    RuntimeError,
  ) as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 2
  print(json.dumps(view, indent=2, sort_keys=True) if args.json else _render(view))
  return 0


if __name__ == "__main__":
  sys.exit(main())
