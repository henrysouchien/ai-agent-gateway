from __future__ import annotations

import json
from importlib import resources
from types import SimpleNamespace
from typing import cast, get_args

import pytest

from agent_gateway.control_run_lifecycle import (
  CONTROL_ACTIVE_RUN_STATES,
  CONTROL_CHAT_MESSAGEABLE_RUN_STATES,
  CONTROL_RUN_CONTRACT_VERSION,
  CONTROL_RUN_FINAL_STATES_BY_KIND,
  CONTROL_RUN_KINDS,
  CONTROL_RUN_STATE_CLASSIFICATION,
  CONTROL_TERMINAL_RUN_STATES,
  ControlRunState,
  canonical_control_run_state,
  coerce_control_run_state,
  read_persisted_autonomous_state,
)
from agent_gateway.control_run_lifecycle_contract import (
  control_run_lifecycle_contract_payload,
  render_control_run_lifecycle_contract,
)
from agent_gateway.control_plane.runs_models import (
  AutonomousRunResponse,
  AutonomousRunState,
  ChatRunResponse,
  ChatRunState,
)
from agent_gateway.autonomous_runner_events import event_for_record
from agent_gateway.autonomous_runner_state import AutonomousTask
from agent_gateway.control_plane.runs_chat_helpers import _run_state_event
from agent_gateway.event_adapter import adapt_control_event
from agent_gateway.server_chat_helpers import _chat_run_state_event


CONTRACT_RESOURCE = resources.files("agent_gateway").joinpath(
  "contracts/control-run-v1/control_run_lifecycle.json"
)




def test_packaged_control_run_lifecycle_contract_matches_python_owner() -> None:
  resource_text = CONTRACT_RESOURCE.read_text(encoding="utf-8")
  payload = json.loads(resource_text)

  assert resource_text == render_control_run_lifecycle_contract()
  assert payload == control_run_lifecycle_contract_payload()
  assert payload["contract_version"] == CONTROL_RUN_CONTRACT_VERSION


def test_control_run_response_literals_match_python_owner() -> None:
  contract_states = set(CONTROL_RUN_STATE_CLASSIFICATION)

  assert set(get_args(ControlRunState)) == contract_states
  assert set(get_args(ChatRunState)) == contract_states
  assert set(get_args(AutonomousRunState)) == contract_states
  assert "budget_limited" not in contract_states
  assert "blocked" not in contract_states
  assert "remediating" not in contract_states


def test_canonical_control_run_state_refuses_unknown_states() -> None:
  assert canonical_control_run_state("finished") == "completed"
  assert canonical_control_run_state("killed") == "cancelled"
  assert canonical_control_run_state("blocked") == "failed"
  assert canonical_control_run_state("remediating") == "running"
  assert canonical_control_run_state(" Running ") == "running"

  assert coerce_control_run_state("not-a-state") is None
  with pytest.raises(ValueError, match="unknown control run state"):
    canonical_control_run_state("not-a-state")
  with pytest.raises(ValueError, match="unknown control run state"):
    canonical_control_run_state(None)


def test_retired_budget_stop_states_read_as_interrupted() -> None:
  assert canonical_control_run_state("budget_limited") == "interrupted"
  assert canonical_control_run_state("budget_exceeded") == "interrupted"
  assert read_persisted_autonomous_state("budget_exceeded") == "interrupted"
  assert read_persisted_autonomous_state("budget_limited") == "interrupted"
  assert read_persisted_autonomous_state("killed") == "killed"


def test_final_states_are_owned_per_run_kind() -> None:
  # One row per kind; the run responses' kinds are among them (a batch has no run response).
  response_kinds = {
    kind
    for model in (ChatRunResponse, AutonomousRunResponse)
    for kind in get_args(model.model_fields["kind"].annotation)
  }
  assert set(CONTROL_RUN_FINAL_STATES_BY_KIND) == CONTROL_RUN_KINDS == response_kinds | {"batch"}
  for final in CONTROL_RUN_FINAL_STATES_BY_KIND.values():
    assert final <= set(CONTROL_RUN_STATE_CLASSIFICATION)
    assert final <= CONTROL_TERMINAL_RUN_STATES
  assert CONTROL_RUN_FINAL_STATES_BY_KIND["autonomous"] == CONTROL_TERMINAL_RUN_STATES
  assert CONTROL_RUN_FINAL_STATES_BY_KIND["batch"] == CONTROL_TERMINAL_RUN_STATES
  # A chat turn that ended `completed`, `failed` or `interrupted` takes the next message, so it does
  # not end the run; the message route refuses the rest for good (`test_runs_chat_pr4`).
  assert CONTROL_CHAT_MESSAGEABLE_RUN_STATES == {"completed", "failed", "interrupted"}
  assert CONTROL_RUN_FINAL_STATES_BY_KIND["chat"] == {"cancelled", "paused"}
  # Every state is active (a message waits), messageable, or ends the chat: exactly one.
  partition = (CONTROL_ACTIVE_RUN_STATES, CONTROL_CHAT_MESSAGEABLE_RUN_STATES, CONTROL_RUN_FINAL_STATES_BY_KIND["chat"])
  assert sum(len(part) for part in partition) == len(CONTROL_RUN_STATE_CLASSIFICATION)
  assert frozenset().union(*partition) == set(CONTROL_RUN_STATE_CLASSIFICATION)


def test_each_gateway_publisher_states_its_run_kind_through_the_control_projection() -> None:
  # A follower reads the kind from the event to know which states end the run. (The batch
  # publisher is `api/agent/batch`'s; its test is `tests/api/agent/batch/test_controller.py`.)
  record = cast(AutonomousTask, SimpleNamespace(control_run_id="bg_1"))
  published = {
    "chat": _chat_run_state_event("sess-1", "completed"),
    "chat (control route)": _run_state_event("sess-1", "cancelled"),
    "autonomous": event_for_record(record, {"type": "run_state_changed", "state": "completed"}),
  }
  projected = {source: adapt_control_event(event, 1) for source, event in published.items()}
  assert {source: (event or {}).get("kind") for source, event in projected.items()} == {
    "chat": "chat",
    "chat (control route)": "chat",
    "autonomous": "autonomous",
  }
  assert {(event or {}).get("kind") for event in projected.values()} <= CONTROL_RUN_KINDS
  # The runner states its kind only on state events.
  assert "kind" not in event_for_record(record, {"type": "text_delta", "text": "x"})
