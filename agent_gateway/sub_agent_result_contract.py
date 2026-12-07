from __future__ import annotations

import datetime
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import (
  Annotated,
  Any,
  Literal,
  Mapping,
  Protocol,
  Sequence,
  TypeAlias,
  runtime_checkable,
)
from uuid import UUID

from agent_workflow_contracts import (
  ActivityHandle,
  AnalyticalOutcome,
  AttemptRef,
  CanonicalProjection,
  ContentHandle,
  ContractRef,
  EvidenceObservation,
  ExecutionSettlement,
  LogicalTaskRef,
  NamedArtifact,
  ResultRequirement,
  TaskObservation,
  TaskResult,
  TaskResultProvenance,
  TaskResultValues,
  TERMINAL_NARRATIVE_CONTRACT,
  TranscriptHandle,
  UsageObservation,
  canonical_json_bytes,
  sha256_digest,
)
from pydantic import (
  BaseModel,
  ConfigDict,
  Field,
  model_validator,
  StringConstraints,
)

from .tool_result_spill import SpillSink, write_spill_set

DEFAULT_SUBAGENT_RETURN_CONTRACT = "report-base-v1"
EXPLORE_FINDINGS_RETURN_CONTRACT = "explore-findings-v1"
VERIFY_FINDING_RETURN_CONTRACT = "verify-finding-v1"
ARTIFACT_BRIEF_RETURN_CONTRACT = "artifact-brief-v1"
TERMINAL_TOOL_RESULT_RETURN_CONTRACT = "terminal-tool-result-v1"

# Generous reference bounds; inline parent-visible projections exceeding
# REPORT_SERIALIZED_MAX_BYTES are compacted/spilled via project_report_for_parent
# rather than failing Pydantic validation after the child finishes work.
REPORT_SUMMARY_MAX_CHARS = 32_000
REPORT_FINDING_CLAIM_MAX_CHARS = 16_000
REPORT_FINDINGS_MAX_ITEMS = 128
REPORT_CONFIDENCE_MAX_CHARS = 256
REPORT_ARTIFACTS_MAX_ITEMS = 128
REPORT_CAVEAT_MAX_CHARS = 8_000
REPORT_CAVEATS_MAX_ITEMS = 64
REPORT_REFERENCE_VALUE_MAX_CHARS = 2_048
REPORT_SERIALIZED_MAX_BYTES = 24_000
CHILD_EVIDENCE_EXTERNALIZATION_MAX_BYTES = 64 * 1024 * 1024
CHILD_EVIDENCE_EXTERNALIZATION_MAX_NODES = 100_000
CHILD_EVIDENCE_EXTERNALIZATION_MAX_DEPTH = 64
def report_contract_ref(contract_name: str) -> ContractRef:
  """Return the immutable wire identity for one gateway projection contract."""

  normalized = str(contract_name or "").strip()
  if not normalized:
    raise ValueError("report contract name must be non-empty")
  return ContractRef(
    namespace="agent-gateway",
    name=normalized,
    version="1.0",
    digest=sha256_digest({
      "namespace": "agent-gateway",
      "name": normalized,
      "version": "1.0",
    }),
  )


def terminal_narrative_content_handle(
  reference: FinalNarrativeArtifactReference,
) -> ContentHandle:
  """Project a private artifact locator to the public canonical handle."""

  if not isinstance(reference, FinalNarrativeArtifactReference):
    raise TypeError("terminal narrative requires a typed artifact reference")
  return ContentHandle(
    content_id=f"sha256:{reference.content_sha256}",
    content_sha256=reference.content_sha256,
    content_chars=reference.content_chars,
    content_bytes=reference.content_bytes,
    contract=TERMINAL_NARRATIVE_CONTRACT,
    media_type=reference.media_type,
    encoding="utf-8",
    retention="durable",
  )


def canonical_projection(
  *,
  contract: ContractRef,
  value: Any,
) -> CanonicalProjection:
  """Bind one exact JSON projection to its immutable content identity."""

  encoded = canonical_json_bytes(value)
  decoded = encoded.decode("utf-8")
  content_sha256 = hashlib.sha256(encoded).hexdigest()
  return CanonicalProjection(
    contract=contract,
    content=ContentHandle(
      content_id=f"sha256:{content_sha256}",
      content_sha256=content_sha256,
      content_chars=len(decoded),
      content_bytes=len(encoded),
      contract=contract,
      media_type="application/json",
      encoding="utf-8",
      retention="durable",
    ),
    inline_view=value,
  )


def _usage_observation(value: Mapping[str, Any] | None) -> UsageObservation:
  usage = value or {}

  def _counter(*names: str) -> int:
    for name in names:
      raw = usage.get(name)
      if type(raw) is int and raw >= 0:
        return raw
    return 0

  raw_cost = usage.get("cost_usd", usage.get("estimated_cost", 0.0))
  cost_usd = (
    float(raw_cost)
    if (
      not isinstance(raw_cost, bool)
      and isinstance(raw_cost, (int, float))
      and math.isfinite(float(raw_cost))
      and float(raw_cost) >= 0
    )
    else 0.0
  )

  return UsageObservation(
    input_tokens=_counter("input_tokens", "prompt_tokens"),
    output_tokens=_counter("output_tokens", "completion_tokens"),
    cached_input_tokens=_counter(
      "cached_input_tokens",
      "cache_read_input_tokens",
    ),
    tool_calls=_counter("tool_calls"),
    **({"turns": _counter("turns")} if "turns" in usage else {}),
    cost_usd=cost_usd,
  )


def build_task_result(
  *,
  logical_task: LogicalTaskRef,
  attempt: AttemptRef,
  requirement: ResultRequirement,
  provenance: TaskResultProvenance,
  execution: ExecutionSettlement,
  outcome: AnalyticalOutcome | None,
  terminal_narrative: FinalNarrativeArtifactReference | None,
  projection: CanonicalProjection | None,
  runtime_projection: CanonicalProjection | None = None,
  artifacts: Sequence[NamedArtifact] = (),
  observed_sources: Sequence[Any] = (),
  tools_used: Sequence[str] = (),
  usage: Mapping[str, Any] | None = None,
  runtime_outcome: AnalyticalOutcome | None = None,
) -> TaskResult:
  """Build and validate the sole canonical child settlement envelope.

  Result-mode validation belongs at acquisition, while :class:`TaskResult`
  remains reusable by deterministic operations that have no agent narrative.
  No prose is parsed to infer an outcome or projection.

  ``outcome`` remains the strict authored door: with the Literal-frozen
  ``OutcomeRequirement`` (``required=False``/``source="none"``) it may only
  ever carry ``not_assessed``, which is what keeps a child from authoring its
  own verdict.  ``runtime_outcome`` is the separate *mechanical* door
  (D-B3-4): this function cannot see its caller, so the restriction is
  structural — a distinct keyword, accepted only for a ``mechanically_derived``
  assessment, and mutually exclusive with ``outcome``.
  """

  if runtime_outcome is not None:
    if outcome is not None:
      raise ValueError(
        "task result cannot carry both an authored and a runtime outcome"
      )
    if runtime_outcome.assessment_source != "mechanically_derived":
      raise ValueError("runtime outcome must be mechanically derived")
  settled_outcome = outcome if outcome is not None else runtime_outcome

  narrative_handle = (
    terminal_narrative_content_handle(terminal_narrative)
    if terminal_narrative is not None
    else None
  )
  successful = execution.status == "succeeded"
  if projection is not None and runtime_projection is not None:
    raise ValueError(
      "task result cannot carry both authored and runtime projections"
    )
  if runtime_projection is not None and not successful:
    raise ValueError("runtime projection requires successful execution")
  if requirement.projection is None and projection is not None:
    raise ValueError("result contract does not declare a projection")
  if requirement.outcome.source == "none" and outcome is not None:
    if not (
      outcome.disposition == "not_assessed"
      and outcome.assessment_source == "none"
    ):
      raise ValueError("non-assessing result may only carry not_assessed")

  values = TaskResultValues(
    terminal_narrative=narrative_handle,
    projection=(
      runtime_projection
      if runtime_projection is not None
      else projection
    ),
    artifacts=tuple(artifacts),
  )
  evidence_value = EvidenceObservation(
    observed_sources=tuple(observed_sources),
    tools_used=tuple(dict.fromkeys(
      str(tool).strip() for tool in tools_used if str(tool).strip()
    )),
  )
  usage_payload = dict(usage or {})
  usage_payload.setdefault("tool_calls", len(tuple(tools_used)))
  observation_value = TaskObservation(
    transcript=TranscriptHandle(
      kind="child_transcript",
      owner_id=attempt.physical_task_id,
    ),
    activity=ActivityHandle(
      kind="child_activity",
      owner_id=attempt.physical_task_id,
    ),
    usage=_usage_observation(usage_payload),
  )
  identity_payload = {
    "schema_version": "2.0",
    "logical_task": logical_task.model_dump(mode="json"),
    "attempt": attempt.model_dump(mode="json"),
    "execution": execution.model_dump(mode="json"),
    "outcome": (
      settled_outcome.model_dump(mode="json")
      if settled_outcome is not None
      else None
    ),
    "evidence": evidence_value.model_dump(mode="json"),
    "values": values.model_dump(mode="json"),
    "observation": observation_value.model_dump(mode="json"),
    "provenance": provenance.model_dump(mode="json"),
  }
  result = TaskResult(
    task_result_id=f"task-result:{sha256_digest(identity_payload)}",
    logical_task=logical_task,
    attempt=attempt,
    execution=execution,
    outcome=settled_outcome,
    evidence=evidence_value,
    values=values,
    observation=observation_value,
    provenance=provenance,
  )
  return result


NonEmptyReferenceValue: TypeAlias = Annotated[
  str,
  StringConstraints(strip_whitespace=True, min_length=1, max_length=REPORT_REFERENCE_VALUE_MAX_CHARS),
]
SummaryText: TypeAlias = Annotated[
  str,
  StringConstraints(strip_whitespace=True, min_length=1),
]
FindingClaim: TypeAlias = Annotated[
  str,
  StringConstraints(strip_whitespace=True, min_length=1),
]
ConfidenceText: TypeAlias = Annotated[
  str,
  StringConstraints(strip_whitespace=True, min_length=1),
]
CaveatText: TypeAlias = Annotated[
  str,
  StringConstraints(strip_whitespace=True, min_length=1),
]

class CitationReference(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  kind: Literal["citation"] = "citation"
  handle: NonEmptyReferenceValue
  retention: Literal["durable"] = "durable"


class FmsArtifactReference(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  kind: Literal["fms_artifact"] = "fms_artifact"
  artifact_ref: NonEmptyReferenceValue
  retention: Literal["durable"] = "durable"


class ArtifactReference(BaseModel):
  """Generic durable artifact-store reference.

  This is intentionally distinct from :class:`FmsArtifactReference`: promoted
  spill evidence is a platform artifact and must not acquire FMS semantics
  merely because both references are durable.
  """

  model_config = ConfigDict(extra="forbid", frozen=True)

  kind: Literal["artifact"] = "artifact"
  artifact_ref: NonEmptyReferenceValue
  retention: Literal["durable"] = "durable"


class FinalNarrativeArtifactReference(BaseModel):
  """Immutable exact terminal assistant narrative promoted at settlement."""

  model_config = ConfigDict(extra="forbid", frozen=True)

  kind: Literal["final_narrative"] = "final_narrative"
  artifact_id: NonEmptyReferenceValue
  artifact_ref: NonEmptyReferenceValue
  content_sha256: Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{64}$"),
  ]
  content_chars: int = Field(ge=1)
  content_bytes: int = Field(ge=1)
  terminal_event_seq: int = Field(ge=1, le=9_007_199_254_740_991)
  media_type: Literal["text/plain; charset=utf-8"] = (
    "text/plain; charset=utf-8"
  )
  retention: Literal["durable"] = "durable"

  @model_validator(mode="after")
  def _validate_artifact_identity(self) -> FinalNarrativeArtifactReference:
    if not self.artifact_id.startswith("sha256:") or len(self.artifact_id) != 71:
      raise ValueError("final narrative artifact_id must be a sha256 identity")
    return self


class PlanJournalReference(BaseModel):
  model_config = ConfigDict(extra="forbid", frozen=True)

  kind: Literal["plan_journal"] = "plan_journal"
  run_id: NonEmptyReferenceValue
  artifact_id: NonEmptyReferenceValue
  retention: Literal["run"] = "run"


ReportReference: TypeAlias = Annotated[
  (
    CitationReference
    | FmsArtifactReference
    | ArtifactReference
    | PlanJournalReference
  ),
  Field(discriminator="kind"),
]


class Finding(BaseModel):
  model_config = ConfigDict(extra="forbid")

  claim: FindingClaim
  evidence_ref: ReportReference | None = None
  # A child's free-text note on how sure it is, not a stated judgment confidence on the
  # one scale (schema/confidence.py); named apart so no reader takes it for one.
  confidence_note: ConfidenceText | None = None


class ReportBase(BaseModel):
  """Common projection implemented by every child report contract.

  ``extra="allow"`` is intentional: consumers of the common projection can
  validate specialized report instances without discarding their additional
  fields. The default compact contract below closes the shape again.
  """

  model_config = ConfigDict(extra="allow")

  summary: SummaryText
  findings: list[Finding] = Field(default_factory=list)
  artifacts: list[ReportReference] = Field(default_factory=list)
  caveats: list[CaveatText] = Field(default_factory=list)


class ArtifactBriefReport(ReportBase):
  """Typed compression of one document, spill, or durable artifact."""

  model_config = ConfigDict(extra="forbid")

  artifact_title: FindingClaim
  key_points: list[FindingClaim] = Field(default_factory=list)
  omissions: list[CaveatText] = Field(default_factory=list)

def _evidence_fits_externalization_bound(
  *,
  usage: Mapping[str, Any] | None,
  tools_used: Sequence[str] | None,
  fms_results: Sequence[Mapping[str, Any]] | None,
  artifact_events: Sequence[Mapping[str, Any]] | None,
  max_bytes: int = CHILD_EVIDENCE_EXTERNALIZATION_MAX_BYTES,
) -> bool:
  remaining = max_bytes
  node_count = 0
  active_containers: set[int] = set()

  def _visit(
    value: Any,
    depth: int,
    *,
    mapping_key: bool = False,
  ) -> bool:
    nonlocal node_count, remaining
    node_count += 1
    if (
      node_count > CHILD_EVIDENCE_EXTERNALIZATION_MAX_NODES
      or depth > CHILD_EVIDENCE_EXTERNALIZATION_MAX_DEPTH
    ):
      return False
    if (
      mapping_key
      and isinstance(
        value,
        (Mapping, list, tuple, set, frozenset),
      )
    ):
      return False

    if value is None:
      remaining -= 4
    elif isinstance(value, bool):
      remaining -= 5
    elif isinstance(value, Enum):
      projected_value = value.value
      if projected_value is value:
        return False
      return _visit(
        projected_value,
        depth + 1,
        mapping_key=mapping_key,
      )
    elif isinstance(value, str):
      remaining = _subtract_json_utf8_string(
        remaining,
        value,
      )
    elif isinstance(value, (bytes, bytearray)):
      try:
        decoded = bytes(value).decode("utf-8")
      except UnicodeDecodeError:
        return False
      remaining = _subtract_json_utf8_string(
        remaining,
        decoded,
      )
    elif isinstance(value, int):
      decimal_digits = max(
        1,
        math.ceil(value.bit_length() * math.log10(2)),
      )
      integer_digit_limit = sys.get_int_max_str_digits()
      if (
        integer_digit_limit > 0
        and decimal_digits > integer_digit_limit
      ):
        return False
      remaining -= decimal_digits + (1 if value < 0 else 0)
    elif isinstance(value, float):
      remaining -= 24
    elif isinstance(value, Mapping):
      if (
        node_count + (2 * len(value))
        > CHILD_EVIDENCE_EXTERNALIZATION_MAX_NODES
      ):
        return False
      container_id = id(value)
      if container_id in active_containers:
        return False
      active_containers.add(container_id)
      remaining -= 2 + max(0, len(value) - 1)
      try:
        for key, item in value.items():
          if not _visit(
            key,
            depth + 1,
            mapping_key=True,
          ):
            return False
          if not _visit(item, depth + 1):
            return False
      finally:
        active_containers.discard(container_id)
    elif isinstance(value, (list, tuple)):
      if (
        node_count + len(value)
        > CHILD_EVIDENCE_EXTERNALIZATION_MAX_NODES
      ):
        return False
      container_id = id(value)
      if container_id in active_containers:
        return False
      active_containers.add(container_id)
      remaining -= 2 + max(0, len(value) - 1)
      try:
        for item in value:
          if not _visit(item, depth + 1):
            return False
      finally:
        active_containers.discard(container_id)
    elif isinstance(value, (set, frozenset)):
      # Set iteration is hash-seed dependent and cannot define one canonical
      # durable artifact identity. Producers must use an ordered sequence.
      return False
    elif isinstance(
      value,
      (
        datetime.date,
        datetime.time,
        datetime.timedelta,
        Decimal,
        Path,
        UUID,
      ),
    ):
      remaining = _subtract_json_utf8_string(
        remaining,
        str(value),
      )
    else:
      return False
    return remaining >= 0

  return all(
    _visit(value, 0)
    for value in (
      usage or {},
      tools_used or (),
      fms_results or (),
      artifact_events or (),
    )
  )


def _subtract_json_utf8_string(
  remaining: int,
  value: str,
) -> int:
  remaining -= 2
  for character in value:
    codepoint = ord(character)
    if character in {'"', "\\"}:
      remaining -= 2
    elif codepoint < 0x20:
      remaining -= 6
    elif codepoint < 0x80:
      remaining -= 1
    else:
      try:
        remaining -= len(character.encode("utf-8"))
      except UnicodeEncodeError:
        return -1
    if remaining < 0:
      break
  return remaining


def child_evidence_fits_externalization_bound(
  *,
  usage: Mapping[str, Any] | None,
  tools_used: Sequence[str] | None,
  fms_results: Sequence[Mapping[str, Any]] | None,
  artifact_events: Sequence[Mapping[str, Any]] | None,
) -> bool:
  """Check the canonical evidence resource contract without copying it."""

  try:
    return _evidence_fits_externalization_bound(
      usage=usage,
      tools_used=tools_used,
      fms_results=fms_results,
      artifact_events=artifact_events,
    )
  except Exception:
    # Evidence is untrusted tool output. A custom Mapping/Sequence may raise
    # from len(), iteration, or scalar projection; inspection failure must be
    # indistinguishable from an over-bound value and must never preserve the
    # raw object for a later copy or serialization attempt.
    return False


ContractValidationErrorCode: TypeAlias = Literal[
  "unknown_contract",
  "invalid_report",
  "report_too_large",
]


@dataclass(frozen=True)
class ContractValidationError:
  code: ContractValidationErrorCode
  message: str
  details: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContractValidationResult:
  report: ReportBase | None = None
  error: ContractValidationError | None = None

  def __post_init__(self) -> None:
    if (self.report is None) == (self.error is None):
      raise ValueError("ContractValidationResult requires exactly one of report or error")

  @property
  def ok(self) -> bool:
    return self.report is not None


@runtime_checkable
class ReportContractAdapter(Protocol):
  @property
  def contract_name(self) -> str: ...

  @property
  def report_type(self) -> type[ReportBase]: ...

  def validate_report(self, payload: Mapping[str, Any]) -> ContractValidationResult: ...


@runtime_checkable
class ReportContractRegistry(Protocol):
  def resolve(self, contract_name: str) -> ReportContractAdapter | None: ...

  def validate_report(
    self,
    contract_name: str,
    payload: Mapping[str, Any],
  ) -> ContractValidationResult: ...


def _canonical_json_text(payload: Mapping[str, Any]) -> str:
  return json.dumps(
    payload,
    ensure_ascii=True,
    allow_nan=False,
    separators=(",", ":"),
    sort_keys=True,
  )


def canonical_report_size_bytes(report: ReportBase) -> int:
  payload = report.model_dump(mode="json", serialize_as_any=True)
  return len(_canonical_json_text(payload).encode("utf-8"))


def _truncate_inline_text(text: str, max_chars: int) -> str:
  if len(text) <= max_chars:
    return text
  suffix = "… [truncated]"
  if max_chars <= len(suffix):
    return text[:max_chars]
  return text[: max_chars - len(suffix)].rstrip() + suffix


def project_report_for_parent(
  report: ReportBase,
  *,
  max_bytes: int = REPORT_SERIALIZED_MAX_BYTES,
  spill_sink: SpillSink | None = None,
  spill_dir: str | Path | None = None,
  tool_use_id: str | None = None,
) -> dict[str, Any]:
  """Project a validated report for parent consumption, spilling/compacting if oversized.

  Reports within ``max_bytes`` return their exact JSON payload unchanged.
  Larger reports are never rejected: full JSON is spilled when ``spill_sink``
  or ``spill_dir`` is available, and the returned inline projection is
  compacted with explicit truncation metadata (``held_back_findings_count``,
  ``spill_path`` / ``spill_ref``).
  """
  full_payload: dict[str, Any] = report.model_dump(mode="json", serialize_as_any=True)
  full_text = _canonical_json_text(full_payload)
  full_bytes = len(full_text.encode("utf-8"))
  if full_bytes <= max_bytes:
    return full_payload

  spill_path: str | None = None
  spill_ref: str | None = None
  if spill_sink is not None:
    try:
      publication = write_spill_set(
        sink=spill_sink,
        tool_name="sub_agent_report",
        tool_use_id=tool_use_id or hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        content=full_text,
        model_max_chars=max(1_024, max_bytes),
      )
      spill_path = publication.abspath
      spill_ref = publication.spill_ref
    except Exception:
      spill_path = None
      spill_ref = None
  elif spill_dir is not None:
    try:
      target_dir = Path(spill_dir)
      target_dir.mkdir(parents=True, exist_ok=True)
      digest = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]
      target_file = target_dir / f"sub_agent_report_{digest}.json"
      target_file.write_text(full_text, encoding="utf-8")
      spill_path = str(target_file)
    except OSError:
      spill_path = None

  projected: dict[str, Any] = dict(full_payload)
  projected["truncated"] = True
  projected["full_serialized_bytes"] = full_bytes
  if spill_path is not None:
    projected["spill_path"] = spill_path
  if spill_ref is not None:
    projected["spill_ref"] = spill_ref

  def _current_bytes() -> int:
    return len(_canonical_json_text(projected).encode("utf-8"))

  # 1. Trim overly long summary first so metadata and findings retain room.
  summary = projected.get("summary")
  if isinstance(summary, str) and len(summary) > max(512, max_bytes // 3):
    projected["summary"] = _truncate_inline_text(summary, max(512, max_bytes // 3))

  # 2. Drop trailing findings until within budget, tracking held_back_findings_count.
  held_back_findings = 0
  findings = list(projected.get("findings") or [])
  while findings and _current_bytes() > max_bytes:
    findings.pop()
    held_back_findings += 1
    projected["findings"] = findings
    projected["held_back_findings_count"] = held_back_findings

  # If a single finding claim or remaining fields still exceed budget, clip claims.
  if _current_bytes() > max_bytes and findings:
    clipped_findings: list[dict[str, Any]] = []
    for item in findings:
      if isinstance(item, dict) and isinstance(item.get("claim"), str):
        clipped = dict(item)
        clipped["claim"] = _truncate_inline_text(clipped["claim"], 400)
        clipped_findings.append(clipped)
      else:
        clipped_findings.append(item)
    projected["findings"] = clipped_findings
    while projected["findings"] and _current_bytes() > max_bytes:
      projected["findings"].pop()
      held_back_findings += 1
      projected["held_back_findings_count"] = held_back_findings

  # 3. Trim secondary list fields if still above budget.
  for list_key in ("caveats", "coverage", "follow_ups", "key_points", "omissions"):
    items = projected.get(list_key)
    if not isinstance(items, list):
      continue
    items_copy = list(items)
    held_back = 0
    while items_copy and _current_bytes() > max_bytes:
      items_copy.pop()
      held_back += 1
      projected[list_key] = items_copy
    if held_back:
      projected[f"held_back_{list_key}_count"] = held_back

  # 4. Final summary clamp if metadata + summary alone exceeded max_bytes.
  if _current_bytes() > max_bytes and isinstance(projected.get("summary"), str):
    projected["summary"] = _truncate_inline_text(projected["summary"], max(128, max_bytes // 4))

  if held_back_findings:
    projected["held_back_findings_count"] = held_back_findings
  else:
    projected.setdefault("held_back_findings_count", 0)
  return projected


__all__ = [
  "ARTIFACT_BRIEF_RETURN_CONTRACT",
  "ArtifactReference",
  "ArtifactBriefReport",
  "CHILD_EVIDENCE_EXTERNALIZATION_MAX_BYTES",
  "CHILD_EVIDENCE_EXTERNALIZATION_MAX_DEPTH",
  "CHILD_EVIDENCE_EXTERNALIZATION_MAX_NODES",
  "CitationReference",
  "ContractValidationError",
  "ContractValidationErrorCode",
  "ContractValidationResult",
  "DEFAULT_SUBAGENT_RETURN_CONTRACT",
  "EXPLORE_FINDINGS_RETURN_CONTRACT",
  "Finding",
  "FinalNarrativeArtifactReference",
  "FmsArtifactReference",
  "PlanJournalReference",
  "REPORT_ARTIFACTS_MAX_ITEMS",
  "REPORT_CAVEATS_MAX_ITEMS",
  "REPORT_FINDINGS_MAX_ITEMS",
  "REPORT_SERIALIZED_MAX_BYTES",
  "ReportBase",
  "ReportContractAdapter",
  "ReportContractRegistry",
  "ReportReference",
  "VERIFY_FINDING_RETURN_CONTRACT",
  "canonical_report_size_bytes",
  "canonical_projection",
  "build_task_result",
  "child_evidence_fits_externalization_bound",
  "project_report_for_parent",
  "report_contract_ref",
  "terminal_narrative_content_handle",
]
