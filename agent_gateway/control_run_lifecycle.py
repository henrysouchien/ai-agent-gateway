from __future__ import annotations

from types import MappingProxyType
from typing import Literal, TypedDict, cast, get_args


CONTROL_RUN_CONTRACT_VERSION = "control-run-v1"


ControlRunState = Literal[
  "starting",
  "queued",
  "waiting",
  "running",
  "approval_pending",
  "completed",
  "failed",
  "interrupted",
  "cancelled",
  "paused",
]


class ControlRunStateClassification(TypedDict):
  active: bool
  terminal: bool
  resumable: bool
  cancellable: bool


CONTROL_RUN_STATE_CLASSIFICATION: MappingProxyType[str, ControlRunStateClassification] = MappingProxyType(
  {
    "starting": {"active": True, "terminal": False, "resumable": False, "cancellable": True},
    "queued": {"active": True, "terminal": False, "resumable": False, "cancellable": True},
    "waiting": {"active": True, "terminal": False, "resumable": False, "cancellable": True},
    "running": {"active": True, "terminal": False, "resumable": False, "cancellable": True},
    "approval_pending": {
      "active": True,
      "terminal": False,
      "resumable": False,
      "cancellable": True,
    },
    "completed": {"active": False, "terminal": True, "resumable": False, "cancellable": False},
    "failed": {"active": False, "terminal": True, "resumable": True, "cancellable": False},
    "interrupted": {"active": False, "terminal": True, "resumable": True, "cancellable": False},
    "cancelled": {"active": False, "terminal": True, "resumable": True, "cancellable": False},
    # Stopped on the operator's pause at a safe boundary; resume continues it.
    "paused": {"active": False, "terminal": True, "resumable": True, "cancellable": False},
  }
)

_INTERNAL_AUTONOMOUS_STATE_ALIASES: MappingProxyType[str, ControlRunState] = MappingProxyType(
  {
    "finished": "completed",
    "killed": "cancelled",
    "blocked": "failed",
    "remediating": "running",
    # A parked run has released its process and awaits a human decision: it is
    # the approval wait, cancellable and not resumable. A continued run handed
    # its work to the successor `resumed_as` names; it is finished, not failed.
    "awaiting_approval": "approval_pending",
    "continued": "completed",
  }
)
# Records written before 61babe3020a6 name the retired budget stop; it reads as the interrupt it was.
_RETIRED_BUDGET_STOP_STATES = frozenset({"budget_exceeded", "budget_limited"})
_AUTONOMOUS_RUN_MESSAGEABLE_INTERNAL_STATES = frozenset({"running", "waiting", "approval_pending"})


def _states_where(classifier: str) -> frozenset[str]:
  return frozenset(
    state
    for state, classification in CONTROL_RUN_STATE_CLASSIFICATION.items()
    if classification[classifier]
  )


def _normalized_state_text(value: object) -> str | None:
  if not isinstance(value, str):
    return None
  normalized = value.strip().lower()
  return normalized or None


CONTROL_RUN_STATES = frozenset(CONTROL_RUN_STATE_CLASSIFICATION)
CONTROL_ACTIVE_RUN_STATES = _states_where("active")
CONTROL_TERMINAL_RUN_STATES = _states_where("terminal")

# Chat-kind control runs are continuable conversations: the states whose next user message starts a
# new turn on the same run. A turn that ended `failed` (a provider or tool error) or `interrupted`
# (stopped) does not end the conversation; the message route (`control_plane/runs.py`
# `continue_chat_run`) refuses a message from every other state. An active chat refuses it for now
# (one writer per session: `turn_already_running`; or an approval awaiting a decision), never for
# good; a cancelled chat is expired with its session, and a chat never pauses.
CONTROL_CHAT_MESSAGEABLE_RUN_STATES = frozenset({"completed", "failed", "interrupted"})

# The kinds of run whose state `run_state_changed` reports; each publisher states its own on the
# event (`kind`).
ControlRunKind = Literal["chat", "autonomous", "batch"]
CONTROL_RUN_KINDS: frozenset[str] = frozenset(get_args(ControlRunKind))

# The states after which a run of each kind never changes again. An autonomous run and a batch end
# at any terminal state. A chat run ends only at a terminal state that is not messageable, the
# states the message route refuses for good: after any other, the next message publishes `running`.
CONTROL_RUN_FINAL_STATES_BY_KIND: MappingProxyType[ControlRunKind, frozenset[str]] = MappingProxyType(
  {
    "autonomous": CONTROL_TERMINAL_RUN_STATES,
    "batch": CONTROL_TERMINAL_RUN_STATES,
    "chat": CONTROL_TERMINAL_RUN_STATES - CONTROL_CHAT_MESSAGEABLE_RUN_STATES,
  }
)


def read_persisted_autonomous_state(raw_state: str) -> str:
  """Project a persisted autonomous record's raw state; the retired budget stop reads as interrupted."""
  return "interrupted" if raw_state in _RETIRED_BUDGET_STOP_STATES else raw_state


def coerce_control_run_state(value: object) -> ControlRunState | None:
  normalized = _normalized_state_text(value)
  if normalized is None:
    return None
  if normalized in _RETIRED_BUDGET_STOP_STATES:
    return "interrupted"
  alias = _INTERNAL_AUTONOMOUS_STATE_ALIASES.get(normalized)
  if alias is not None:
    return alias
  if normalized in CONTROL_RUN_STATES:
    return cast(ControlRunState, normalized)
  return None


def canonical_control_run_state(value: object) -> ControlRunState:
  state = coerce_control_run_state(value)
  if state is None:
    raise ValueError(f"unknown control run state: {value!r}")
  return state


def is_control_run_active_state(value: object) -> bool:
  return isinstance(value, str) and value in CONTROL_ACTIVE_RUN_STATES


def is_control_run_terminal_state(value: object) -> bool:
  return isinstance(value, str) and value in CONTROL_TERMINAL_RUN_STATES


def is_autonomous_run_internal_messageable_state(value: object) -> bool:
  normalized = _normalized_state_text(value)
  return normalized in _AUTONOMOUS_RUN_MESSAGEABLE_INTERNAL_STATES
