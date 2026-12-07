"""Dependency-neutral control-plane skill catalog contract."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Literal, Protocol, runtime_checkable


ControlSkillUnavailableCode = Literal[
  "invalid_selector",
  "invalid",
  "unknown",
]
_CONTROL_SKILL_UNAVAILABLE_CODES = frozenset({
  "invalid_selector",
  "invalid",
  "unknown",
})
_CONTROL_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def is_control_skill_name(value: object) -> bool:
  """Return whether *value* is an exact reusable control skill name."""

  return (
    type(value) is str
    and _CONTROL_SKILL_NAME_RE.fullmatch(value) is not None
  )


def _require_string(value: object, *, field_name: str) -> str:
  if type(value) is not str:
    raise TypeError(f"{field_name} must be an exact str")
  return value


def _require_text(value: object, *, field_name: str) -> None:
  text = _require_string(value, field_name=field_name)
  if not text or text != text.strip():
    raise ValueError(f"{field_name} must be canonical non-empty text")


def _require_optional_text(value: object, *, field_name: str) -> None:
  if value is None:
    return
  _require_text(value, field_name=field_name)


def _snapshot_text_sequence(value: object, *, field_name: str) -> tuple[str, ...]:
  if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
    raise TypeError(f"{field_name} must be a sequence of exact strings")
  snapshot = tuple(value)
  for item in snapshot:
    _require_text(item, field_name=f"{field_name} item")
  return snapshot


@dataclass(frozen=True, slots=True)
class ControlSkillLaunchRefusal:
  """The launcher's own refusal of every launch of one skill: its code and sentence."""

  code: str
  message: str

  def __post_init__(self) -> None:
    _require_text(self.code, field_name="launch_refusal code")
    _require_text(self.message, field_name="launch_refusal message")


@dataclass(frozen=True, slots=True)
class ControlSkillSummary:
  """Exact immutable metadata exposed by the control skill wire.

  ``catalog`` reports whether a skill is advertised in the listing.  It is a
  reported fact, not a precondition of this record: a skill withheld from the
  listing still has a launch verdict, and the control plane reads it here.
  ``launch_refusal`` is the refusal the launcher gives every launch of the
  skill, when the adapter derives one; a record carrying it reports
  ``can_launch`` false.
  """

  name: str
  label: str
  description: str
  agent_description: str | None
  version: str
  scope: str
  requires_portfolio_context: bool
  required_context: tuple[str, ...]
  agent_callable: bool
  resumable: bool
  persist_state: bool
  typed_contract: str | None
  catalog: bool
  profiles: tuple[str, ...] | None
  modes: tuple[str, ...]
  outputs: tuple[str, ...]
  action_class: str
  approval_policy: str
  tier_availability: tuple[str, ...]
  credential_requirements: tuple[str, ...]
  schedule_eligible: bool
  can_launch: bool
  launch_refusal: ControlSkillLaunchRefusal | None
  can_schedule: bool
  blocked_reason: str | None
  path: str

  def __post_init__(self) -> None:
    for field_name in (
      "name",
      "label",
      "scope",
      "action_class",
      "approval_policy",
      "path",
    ):
      _require_text(getattr(self, field_name), field_name=field_name)
    for field_name in ("description", "version"):
      _require_string(getattr(self, field_name), field_name=field_name)
    for field_name in ("agent_description", "blocked_reason"):
      _require_optional_text(getattr(self, field_name), field_name=field_name)
    for field_name in (
      "requires_portfolio_context",
      "agent_callable",
      "resumable",
      "persist_state",
      "catalog",
      "schedule_eligible",
      "can_launch",
      "can_schedule",
    ):
      if type(getattr(self, field_name)) is not bool:
        raise TypeError(f"{field_name} must be an exact bool")
    if self.typed_contract is not None and type(self.typed_contract) is not str:
      raise TypeError("typed_contract must be None or an exact str")
    if self.launch_refusal is not None:
      if type(self.launch_refusal) is not ControlSkillLaunchRefusal:
        raise TypeError(
          "launch_refusal must be None or an exact ControlSkillLaunchRefusal"
        )
      if self.can_launch:
        raise ValueError("launch_refusal requires can_launch to be false")
    for field_name in (
      "required_context",
      "modes",
      "outputs",
      "tier_availability",
      "credential_requirements",
    ):
      object.__setattr__(
        self,
        field_name,
        _snapshot_text_sequence(
          getattr(self, field_name),
          field_name=field_name,
        ),
      )
    if self.profiles is not None:
      object.__setattr__(
        self,
        "profiles",
        _snapshot_text_sequence(self.profiles, field_name="profiles"),
      )


@dataclass(frozen=True, slots=True)
class ControlSkillDetail(ControlSkillSummary):
  """One control skill summary plus its selected resolved body."""

  body: str

  def __post_init__(self) -> None:
    ControlSkillSummary.__post_init__(self)
    _require_string(self.body, field_name="body")


@runtime_checkable
class ControlSkillCatalog(Protocol):
  """The control plane's read side over one adapter's skill definitions.

  ``list_skills`` is the advertised subset — what an operator browses.
  Advertising is not admission: dispatch launches any skill the adapter
  defines, so ``list_unlisted_skill_names`` names every defined skill the
  listing withholds (``catalog: false``), and the listing says why each is
  absent rather than hiding a launchable skill. ``resolve_skill`` answers for
  every skill the adapter defines, advertised or not, so an operator reads a
  withheld skill's launch verdict before dispatching it.
  """

  def list_skills(self) -> tuple[ControlSkillSummary, ...]: ...

  def list_unlisted_skill_names(self) -> tuple[str, ...]: ...

  def resolve_skill(self, selector: object) -> ControlSkillDetail: ...


class ControlSkillUnavailableError(LookupError):
  """Typed non-enumerating refusal from a control skill catalog."""

  def __init__(
    self,
    *,
    code: ControlSkillUnavailableCode,
    selector: object,
  ) -> None:
    if type(code) is not str:
      raise TypeError("code must be an exact str")
    if code not in _CONTROL_SKILL_UNAVAILABLE_CODES:
      raise ValueError("code must be a recognized control skill refusal code")
    self.code = code
    self.selector = selector
    super().__init__("control skill is unavailable")


__all__ = [
  "ControlSkillCatalog",
  "ControlSkillDetail",
  "ControlSkillLaunchRefusal",
  "ControlSkillSummary",
  "ControlSkillUnavailableCode",
  "ControlSkillUnavailableError",
  "is_control_skill_name",
]
