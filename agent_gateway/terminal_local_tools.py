"""The three tools the terminal's local runner runs on the user's machine.

Their route is ``client_local``: the client surface that provides them (the
surface ``terminal_local``) runs them itself, as the Excel add-in's relay is
run by the add-in. This module owns what a model is told about them (their
provider definitions) and their registration facts; the product composes the
fragments into its registration catalog and the runner binds a handler to
each name. A definition lives here once, so the capability read, the runner's
array and the registration cannot disagree about it.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from agent_workflow_contracts.tool_registration import VersionedPolicyRef

TERMINAL_LOCAL_SURFACE = "terminal_local"

_PATH = {"type": "string"}


def _definition(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
  return {
    "name": name,
    "description": description,
    "input_schema": {"type": "object", "properties": properties, "required": list(properties)},
  }


# In the order the runner shows them.
TERMINAL_LOCAL_TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
  _definition(
    "local_file_read",
    "Read a file in the local working tree on this machine (not the cloud desk).",
    {"path": _PATH},
  ),
  _definition(
    "local_file_write",
    "Write a file in the local working tree on this machine; it is not published to the cloud desk.",
    {"path": _PATH, "content": {"type": "string"}},
  ),
  _definition(
    "local_bash",
    "Run a shell command in the local working tree on this machine.",
    {"command": {"type": "string"}},
  ),
)

TERMINAL_LOCAL_TOOL_NAMES: tuple[str, ...] = tuple(
  definition["name"] for definition in TERMINAL_LOCAL_TOOL_DEFINITIONS
)

_EFFECTS: MappingProxyType[str, Literal["read", "state_write", "external_write"]] = MappingProxyType({
  "local_file_read": "read",
  "local_file_write": "state_write",
  "local_bash": "external_write",
})


def terminal_local_tool_definitions() -> list[dict[str, Any]]:
  """Fresh copies of the three provider definitions, in display order."""
  return copy.deepcopy(list(TERMINAL_LOCAL_TOOL_DEFINITIONS))


@dataclass(frozen=True, slots=True)
class TerminalLocalRegistrationFragment:
  """Registration facts owned by one terminal-local tool."""

  route_kind: Literal["client_local"]
  logical_server_id: None
  logical_name: str
  effect: Literal["read", "state_write", "external_write"]
  audience: Literal["ordinary"]
  planning_policy: VersionedPolicyRef
  input_preparation_policy: VersionedPolicyRef
  declaration_mode_exception: None


def terminal_local_registration_fragments() -> tuple[TerminalLocalRegistrationFragment, ...]:
  """Exact registration fragments for the three terminal-local tools."""
  return tuple(
    TerminalLocalRegistrationFragment(
      route_kind="client_local",
      logical_server_id=None,
      logical_name=name,
      effect=_EFFECTS[name],
      audience="ordinary",
      planning_policy=VersionedPolicyRef(kind="planning", policy_id="none", version="v1"),
      input_preparation_policy=VersionedPolicyRef(
        kind="input_preparation", policy_id="identity", version="v1",
      ),
      declaration_mode_exception=None,
    )
    for name in TERMINAL_LOCAL_TOOL_NAMES
  )


__all__ = [
  "TERMINAL_LOCAL_SURFACE",
  "TERMINAL_LOCAL_TOOL_DEFINITIONS",
  "TERMINAL_LOCAL_TOOL_NAMES",
  "TerminalLocalRegistrationFragment",
  "terminal_local_registration_fragments",
  "terminal_local_tool_definitions",
]
