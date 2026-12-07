"""The run owner holds the epoch facts the bundle hands and stamps each run's row with them."""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import pytest

from hank_model_transport.user_runtime_credentials import (
  USER_RUNTIME_CREDENTIALS_FILE_ENV,
  DeskReplica,
  PredecessorInstance,
  TookOver,
  UserRuntimeCredentials,
  UserRuntimeIdentity,
  mint_user_runtime_credentials,
  write_user_runtime_credentials,
)

from agent_gateway.autonomous_runner import AutonomousRegistry
from agent_gateway.completion_reads import EdgeClock, HandedEpochFacts, LifetimeBound, handed_epoch_from_bundle, read_edge_clock
from agent_gateway.runtime_placement import runtime_credential_files
from agent_gateway.server import handed_epoch_from_environment

from .control_plane.manifest_helpers import write_v6_manifest


def _bundle(
  *,
  took_over: TookOver | None = None,
  predecessor_released: bool | None = None,
  fence: bool = False,
  predecessor_instance: PredecessorInstance | None = None,
) -> UserRuntimeCredentials:
  return mint_user_runtime_credentials(
    org_claim_key="handed-epoch-test-org-key-at-least-32-bytes",
    identity=UserRuntimeIdentity(
      slug="alice",
      email="alice@example.test", risk_user_id=17, role="invite", capabilities=("research",),
    ),
    storage_id="17",
    generation=4,
    desk=DeskReplica("s3://test-desk", None, None, None, None),
    took_over=took_over,
    predecessor_released=predecessor_released,
    fence=fence,
    predecessor_instance=predecessor_instance,
  )


def test_no_took_over_hands_no_facts() -> None:
  assert handed_epoch_from_bundle(_bundle()) is None


_CLOCK = EdgeClock(
  edge_sent_at=1700.25, edge_sent_maxerror_s=0.125, received_monotonic=42.5, boot_id="boot-a",
  session_id="session-a",
)


def test_capped_predecessor_gives_the_bound() -> None:
  facts = handed_epoch_from_bundle(_bundle(
    took_over="expired", predecessor_released=False, fence=True,
    predecessor_instance=PredecessorInstance(
      generation=3, instance_seen_at=1000.5, max_lifetime_s=600, instance_seen_maxerror_s=0.25,
    ),
  ), _CLOCK)
  assert facts is not None
  assert (facts.writer_epoch, facts.took_over, facts.predecessor_released, facts.fence) == (
    4, "expired", False, True,
  )
  assert facts.predecessor_bound is not None
  assert facts.predecessor_bound.instance_seen_at == 1000.5
  assert facts.predecessor_bound.lifetime_cap_seconds == 600
  assert facts.predecessor_bound.instance_seen_maxerror_s == 0.25
  # seen + cap + 15 s of termination, on the edge's clock and before error terms.
  assert facts.predecessor_bound.passes_at == 1000.5 + 600 + 15
  assert facts.edge_clock == _CLOCK


def test_a_predecessor_recorded_without_maxerror_hands_none() -> None:
  facts = handed_epoch_from_bundle(_bundle(
    took_over="expired", predecessor_released=False, fence=True,
    predecessor_instance=PredecessorInstance(generation=3, instance_seen_at=1000.5, max_lifetime_s=600),
  ))
  assert facts is not None and facts.predecessor_bound is not None
  assert facts.predecessor_bound.instance_seen_maxerror_s is None
  assert facts.edge_clock is None


def test_a_stored_bound_without_the_maxerror_field_loads_with_none() -> None:
  bound = LifetimeBound.model_validate({"instance_seen_at": 1.0, "lifetime_cap_seconds": 60, "passes_at": 76.0})
  assert bound.instance_seen_maxerror_s is None


def test_uncapped_predecessor_gives_no_bound() -> None:
  facts = handed_epoch_from_bundle(_bundle(
    took_over="termination_proven", predecessor_released=True,
    predecessor_instance=PredecessorInstance(generation=3, instance_seen_at=1000.0, max_lifetime_s=None),
  ))
  assert facts is not None and facts.predecessor_bound is None


def test_first_takeover_has_no_predecessor() -> None:
  facts = handed_epoch_from_bundle(_bundle(took_over="first", predecessor_released=True))
  assert facts is not None
  assert facts.took_over == "first" and facts.predecessor_bound is None and facts.fence is False


_FACTS = HandedEpochFacts(
  writer_epoch=4, took_over="expired", predecessor_released=False, fence=True, predecessor_bound=None,
)


def _registry(log_dir: Path, facts: HandedEpochFacts | None) -> AutonomousRegistry:
  return AutonomousRegistry(api_dir=log_dir, log_dir=log_dir, handed_epoch=facts)


def _template(tmp_path: Path):
  """A valid run record, rehydrated from a manifest, to insert as a new run elsewhere."""
  source = tmp_path / "source"
  write_v6_manifest(source, "bg_10", control_run_id="run-bg_10", user_id="u", user_email="u@example.com",
                    started_at=100.0, state="running")
  return _registry(source, None)._tasks["bg_10"]


@pytest.mark.parametrize("facts", [_FACTS, None])
def test_first_row_is_stamped_and_rehydrate_reads_it_from_the_row(
  tmp_path: Path, facts: HandedEpochFacts | None,
) -> None:
  record = dataclasses.replace(
    _template(tmp_path),
    writer_epoch=None if facts is None else facts.writer_epoch,
    took_over=None if facts is None else facts.took_over,
  )
  log_dir = tmp_path / "owner"
  registry = _registry(log_dir, facts)
  assert registry._handed_epoch == facts
  assert registry._insert_task_manifest(record)
  expected = (None, None) if facts is None else (4, "expired")

  stored = registry._run_store.row("bg_10")
  assert stored is not None and (stored.writer_epoch, stored.took_over) == expected

  # A later state write leaves the stamp alone, even from a record claiming another.
  record.state = "completed"
  record.writer_epoch, record.took_over = (9, "first")
  assert registry._write_task_manifest(record)
  stored = registry._run_store.row("bg_10")
  assert stored is not None and (stored.writer_epoch, stored.took_over) == expected

  rehydrated = _registry(log_dir, None)._tasks["bg_10"]
  assert (rehydrated.writer_epoch, rehydrated.took_over) == expected


def test_composition_maps_the_environment_bundle(tmp_path: Path) -> None:
  path = tmp_path / "credentials.json"
  write_user_runtime_credentials(_bundle(took_over="first", predecessor_released=True), path)
  facts = handed_epoch_from_environment({USER_RUNTIME_CREDENTIALS_FILE_ENV: str(path)})
  assert facts is not None and facts.writer_epoch == 4 and facts.took_over == "first"
  assert handed_epoch_from_environment({}) is None


def test_composition_hands_the_edge_clock_file_beside_the_bundle(tmp_path: Path) -> None:
  root = tmp_path / "runtime"
  root.mkdir()
  files = runtime_credential_files(root)
  write_user_runtime_credentials(_bundle(took_over="first", predecessor_released=True), files.bundle)
  environ = {USER_RUNTIME_CREDENTIALS_FILE_ENV: str(files.bundle)}

  without = handed_epoch_from_environment(environ)
  assert without is not None and without.edge_clock is None

  files.edge_clock.write_text(json.dumps(_CLOCK.model_dump()), encoding="utf-8")
  with_clock = handed_epoch_from_environment(environ)
  assert with_clock is not None and with_clock.edge_clock == _CLOCK


def test_an_absent_edge_clock_file_reads_none(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
  with caplog.at_level(logging.WARNING):
    assert read_edge_clock(tmp_path / "edge-clock.json") is None
  assert caplog.records == []


def test_a_good_edge_clock_file_round_trips(tmp_path: Path) -> None:
  path = tmp_path / "edge-clock.json"
  path.write_text(json.dumps(_CLOCK.model_dump()), encoding="utf-8")
  assert read_edge_clock(path) == _CLOCK


def test_a_file_written_before_the_session_id_reads_with_none(tmp_path: Path) -> None:
  path = tmp_path / "edge-clock.json"
  path.write_text(json.dumps(_GOOD_CLOCK), encoding="utf-8")
  clock = read_edge_clock(path)
  assert clock is not None and clock.session_id is None


_GOOD_CLOCK = {"edge_sent_at": 1700.25, "edge_sent_maxerror_s": 0.125, "received_monotonic": 42.5, "boot_id": "boot-a"}


@pytest.mark.parametrize("content", [
  "",
  "not json",
  "[]",
  json.dumps({key: value for key, value in _GOOD_CLOCK.items() if key != "boot_id"}),
  json.dumps({**_GOOD_CLOCK, "extra": 1}),
  json.dumps({**_GOOD_CLOCK, "edge_sent_maxerror_s": -0.5}),
  json.dumps({**_GOOD_CLOCK, "boot_id": ""}),
  json.dumps({**_GOOD_CLOCK, "boot_id": 7}),
  json.dumps({**_GOOD_CLOCK, "edge_sent_at": "1700.25"}),
  json.dumps({**_GOOD_CLOCK, "edge_sent_at": float("nan")}),
  json.dumps({**_GOOD_CLOCK, "received_monotonic": float("inf")}),
  json.dumps({**_GOOD_CLOCK, "edge_sent_maxerror_s": float("inf")}),
  json.dumps({**_GOOD_CLOCK, "session_id": ""}),
  json.dumps({**_GOOD_CLOCK, "session_id": 7}),
], ids=[
  "empty", "not-json", "not-an-object", "missing-key", "extra-key", "negative-maxerror", "empty-boot-id",
  "boot-id-not-text", "stamp-not-a-number", "nan-stamp", "infinite-monotonic", "infinite-maxerror",
  "empty-session-id", "session-id-not-text",
])
def test_a_malformed_edge_clock_file_reads_none_with_one_warning(
  tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str,
) -> None:
  path = tmp_path / "edge-clock.json"
  path.write_text(content, encoding="utf-8")
  with caplog.at_level(logging.WARNING, logger="agent_gateway.completion_reads"):
    assert read_edge_clock(path) is None
  assert len([record for record in caplog.records if record.levelno == logging.WARNING]) == 1


def test_an_unreadable_edge_clock_path_reads_none(tmp_path: Path) -> None:
  assert read_edge_clock(tmp_path) is None
