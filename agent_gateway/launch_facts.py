"""Typed facts a launch already holds, and the only keys those facts can supply.

Admission derives context keys from this object. A required key that is not a
field here cannot be launched autonomously: there is no second list of names.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, TypeVar

from agent_workflow_contracts.exact_refs import (
  LAUNCH_REF_MODELS,
  ArtifactRef,
  CriticalFactorsArtifactRef,
  ForecastAssumptionSetRef,
  ModelVersionRef,
  ScenarioSetRef,
  SourceBundleId,
)
from pydantic import BaseModel, BeforeValidator, StrictStr, TypeAdapter

if TYPE_CHECKING:
  from .autonomous_runner_state import AutonomousTask

_BINDING_FIELDS = frozenset({"ticker", "research_file_id", "dispatch_scope"})
# A portfolio dispatch scope supplies these names. They are the expansion of
# the ``dispatch_scope`` field, so they live on the carrier with that field.
_Ref = TypeVar("_Ref", bound=BaseModel)
_SOURCE_BUNDLE_ID = TypeAdapter(SourceBundleId)
_PORTFOLIO_KEYS = ("portfolio", "portfolio_context", "portfolio_name")
_CONTEXT_KEY_ALIASES: Mapping[str, str] = MappingProxyType({
  "artifact_ref": "artifact",
})


def _validate_industry(value: object) -> str:
  if type(value) is not str:
    raise TypeError("industry must be a string")
  stripped = value.strip()
  if (
    not stripped
    or len(stripped) > 128
    or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in stripped)
  ):
    raise ValueError("industry must be a non-empty single line of at most 128 characters")
  return stripped


IndustryName = Annotated[StrictStr, BeforeValidator(_validate_industry)]


def exact_model_version_ref(value: object) -> ModelVersionRef:
  """A launch's ModelVersionRef, held strict.

  ``ModelVersionRef`` is the product's one model and coerces ``"1"`` to ``1``; a
  launch names the exact version, so a string or a bool is refused here.
  """
  return ModelVersionRef.model_validate(value, strict=True)


LaunchModelVersionRef = Annotated[ModelVersionRef, BeforeValidator(exact_model_version_ref)]


def value_present(value: object) -> bool:
  """A typed fact counts only when it carries a value admission can read."""
  if value is None or value is False:
    return False
  if isinstance(value, str):
    return bool(value.strip())
  if isinstance(value, dict):
    return any(item not in (None, "") for item in value.values())
  return True


def _wire(value: object) -> object:
  """A typed ref as its JSON wire value; a string is stripped."""
  if isinstance(value, BaseModel):
    return value.model_dump(mode="json")
  return value.strip() if isinstance(value, str) else value


def _optional(model: type[_Ref], value: object) -> _Ref | None:
  """One stored ref into its typed owner; a malformed one raises ``ValueError``."""
  return None if value is None else model.model_validate(value)


@dataclass(frozen=True, slots=True)
class LaunchFacts:
  """One launch's typed binding, portfolio scope, and dispatch refs."""

  ticker: str | None = None
  research_file_id: int | None = None
  dispatch_scope: Mapping[str, Any] | None = None
  model_version_ref: ModelVersionRef | None = None
  source_bundle_id: str | None = None
  forecast_assumption_set_ref: ForecastAssumptionSetRef | None = None
  scenario_set_ref: ScenarioSetRef | None = None
  critical_factors_ref: CriticalFactorsArtifactRef | None = None
  industry: str | None = None
  artifact_ref: ArtifactRef | None = None

  def __post_init__(self) -> None:
    for name, model in LAUNCH_REF_MODELS.items():
      value = getattr(self, name)
      if value is not None and type(value) is not model:
        raise TypeError(f"{name} must be {model.__name__}")
    if self.source_bundle_id is not None:
      _SOURCE_BUNDLE_ID.validate_python(self.source_bundle_id)
    if self.industry is not None:
      object.__setattr__(self, "industry", _validate_industry(self.industry))

  @classmethod
  def ref_fields(cls) -> tuple[str, ...]:
    return tuple(item.name for item in fields(cls) if item.name not in _BINDING_FIELDS)

  @classmethod
  def portfolio_keys(cls) -> tuple[str, ...]:
    return _PORTFOLIO_KEYS

  @classmethod
  def suppliable_keys(cls) -> frozenset[str]:
    """Every context key a populated carrier of this type can supply."""
    return frozenset(
      _CONTEXT_KEY_ALIASES.get(name, name)
      for name in (
        *(item.name for item in fields(cls) if item.name != "dispatch_scope"),
        *cls.portfolio_keys(),
      )
    )

  def supplied(self) -> dict[str, object]:
    """The keys this instance holds, for the one admission check."""
    supplied: dict[str, object] = {}
    if isinstance(self.ticker, str) and self.ticker.strip():
      supplied["ticker"] = self.ticker.strip()
    if (
      type(self.research_file_id) is int
      and not isinstance(self.research_file_id, bool)
      and self.research_file_id > 0
    ):
      supplied["research_file_id"] = self.research_file_id
    scope = self.dispatch_scope
    if (
      isinstance(scope, Mapping)
      and scope.get("kind") == "portfolio"
      and isinstance(scope.get("portfolio_name"), str)
      and str(scope.get("portfolio_name")).strip()
    ):
      name = str(scope["portfolio_name"]).strip()
      for key in self.portfolio_keys():
        supplied[key] = name
    for name in self.ref_fields():
      value = getattr(self, name)
      if not value_present(value):
        continue
      context_key = _CONTEXT_KEY_ALIASES.get(name, name)
      supplied[context_key] = value.strip() if isinstance(value, str) else value
    return supplied

  def ref_receipt(self) -> dict[str, Any] | None:
    """The ref fields, for the run record and a schedule's stored dispatch."""
    receipt: dict[str, Any] = {}
    for name in self.ref_fields():
      value = getattr(self, name)
      if value_present(value):
        receipt[name] = _wire(value)
    return receipt or None

  @classmethod
  def from_receipt(cls, value: object) -> "LaunchFacts":
    if value is None:
      return cls()
    if not isinstance(value, Mapping):
      raise ValueError("launch_facts must be a mapping")
    unknown = set(value) - set(cls.ref_fields())
    if unknown:
      raise ValueError(
        "launch_facts has unknown fields: " + ", ".join(sorted(unknown))
      )
    bundle = value.get("source_bundle_id")
    raw_industry = value.get("industry")
    return cls(
      model_version_ref=(
        None
        if value.get("model_version_ref") is None
        else exact_model_version_ref(value["model_version_ref"])
      ),
      source_bundle_id=None if bundle is None else _SOURCE_BUNDLE_ID.validate_python(bundle),
      forecast_assumption_set_ref=_optional(
        ForecastAssumptionSetRef, value.get("forecast_assumption_set_ref"),
      ),
      scenario_set_ref=_optional(ScenarioSetRef, value.get("scenario_set_ref")),
      critical_factors_ref=_optional(
        CriticalFactorsArtifactRef, value.get("critical_factors_ref"),
      ),
      industry=None if raw_industry is None else _validate_industry(raw_industry),
      artifact_ref=_optional(ArtifactRef, value.get("artifact_ref")),
    )

  def with_binding(
    self,
    *,
    ticker: str | None,
    research_file_id: int | None,
    dispatch_scope: Mapping[str, Any] | None,
  ) -> "LaunchFacts":
    return replace(
      self,
      ticker=ticker,
      research_file_id=research_file_id,
      dispatch_scope=dispatch_scope,
    )

  @classmethod
  def from_record(cls, record: AutonomousTask) -> "LaunchFacts":
    """The carrier a later start reads off a run record."""
    from .autonomous_runner_state import AutonomousTask as RunRecord

    if type(record) is not RunRecord:
      raise TypeError("launch facts record must be AutonomousTask")
    return cls.from_receipt(record.launch_facts).with_binding(
      ticker=record.ticker,
      research_file_id=record.research_file_id,
      dispatch_scope=record.dispatch_scope,
    )

  @classmethod
  def from_dispatch(cls, payload: Mapping[str, Any]) -> "LaunchFacts":
    """Parse one stored or requested dispatch into the carrier."""
    if not isinstance(payload, Mapping):
      raise TypeError("dispatch facts must be a mapping")
    ticker = payload.get("ticker")
    research_file_id = payload.get("research_file_id")
    dispatch_scope = payload.get("dispatch_scope")
    return cls.from_receipt(
      {name: payload.get(name) for name in cls.ref_fields() if name in payload} or None
    ).with_binding(
      ticker=ticker if isinstance(ticker, str) else None,
      research_file_id=(
        research_file_id
        if type(research_file_id) is int and not isinstance(research_file_id, bool) and research_file_id > 0
        else None
      ),
      dispatch_scope=dispatch_scope if isinstance(dispatch_scope, Mapping) else None,
    )


def context_with_refs(context: str | None, facts: LaunchFacts) -> str | None:
  """Carry present ref values to the child. Admission does not read this text."""
  lines: list[str] = []
  for name in LaunchFacts.ref_fields():
    value = getattr(facts, name)
    if not value_present(value):
      continue
    rendered = value.strip() if isinstance(value, str) else json.dumps(_wire(value), sort_keys=True)
    lines.append(f"{name}: {rendered}")
  if not lines:
    return context
  base = context.strip() if isinstance(context, str) and context.strip() else ""
  joined = "\n".join(lines)
  return f"{base}\n{joined}" if base else joined
