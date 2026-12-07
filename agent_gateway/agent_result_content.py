from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal
from typing import Any

from agent_workflow_contracts import (
  AgentCompletionEnvelope,
  AuthoredSummaryWithResultHandle,
  ContentHandle,
  ContentReadGrant,
  ProjectionInline,
  ResultHandle,
  TaskResult,
  TaskResultRef,
  TerminalNarrativeInlineExact,
  canonical_json_bytes,
)

from .admission import HandleOwners, HandleRequest, Refusal, admit
from .job_caller import CallerContext, JobScope, JobScopedHandler
from .final_narrative_artifact import (
  FinalNarrativeArtifactError,
  read_final_narrative_by_content_handle,
)
from .runner_background_tasks import WORKFLOW_TASK_METADATA_KEY
from .task_registry import job_output_handles
from .text_paging import json_bounded_text_prefix


AGENT_RESULT_CONTENT_CHUNK_MAX_WIRE_CHARS = 24_000
# A page that would stop this close to the end carries the rest instead. Child
# reports run 20-35k characters, so a fixed 24k page left tails of 3-7k, and in
# three of seven live reads the reader took the first page for the whole report,
# once with `remaining_chars` in front of it. Page plus tail stays well inside
# the model-bound result cap (`MODEL_TOOL_RESULT_MAX_CHARS`).
AGENT_RESULT_CONTENT_TAIL_MAX_WIRE_CHARS = 12_000
AGENT_RESULT_CONTENT_MAX_SEQUENCE = 9_007_199_254_740_991
_CONTENT_ID_RE = re.compile(r"sha256:[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class _AuthorizedResultContent:
  handle: ContentHandle
  task_result: TaskResult
  value_kind: Literal["terminal_narrative", "projection"]
  #: The durably recovered owning task — carried so a successful read can be
  #: recorded against the live registry entry (CUR-E2E-08), best-effort.
  task_id: str


def make_get_agent_result_content_tool_def() -> dict[str, Any]:
  return {
    "name": "get_agent_result_content",
    "title": "Read agent result",
    "description": (
      "Read exact canonical result content of an agent job by its content "
      "handle: a result of a job you started (or its descendants), or a "
      "handle passed to you when you were started. This supports terminal "
      "narrative text and canonical projection JSON. Continue with "
      "next_cursor.after_char until end=true."
    ),
    "input_schema": {
      "type": "object",
      "properties": {
        "content_id": {
          "type": "string",
          "pattern": r"^sha256:[0-9a-f]{64}$",
          "description": "Exact parent_materialization.source.content_id.",
        },
        "read_grant_id": {
          "type": "string",
          "minLength": 1,
          "maxLength": 512,
          "description": (
            "Optional exact parent_materialization.read_grant.grant_id; "
            "when given it selects that materialization."
          ),
        },
        "after_char": {
          "type": "integer",
          "minimum": 0,
          "maximum": AGENT_RESULT_CONTENT_MAX_SEQUENCE,
          "description": (
            "Character cursor from the prior page's next_cursor.after_char."
          ),
        },
      },
      "required": ["content_id"],
      "additionalProperties": False,
    },
  }


def make_get_agent_result_content_handler(
  runner_ref: list[Any],
  *,
  caller: CallerContext,
) -> JobScopedHandler:
  """Build the ordinary result reader for one executing job.

  ``caller`` returns the reading job's admitted context; the read is
  ``admit(HandleRequest)`` over that job's grants and the outputs of it and
  its descendants, then the durable materialization is verified byte-exact.
  """

  return JobScopedHandler(
    lambda scope: _result_content_handler(runner_ref, scope.caller),
    JobScope(caller=caller, spill_sink=lambda: None),
  )


def _result_content_handler(runner_ref: list[Any], caller: CallerContext):
  async def _handle_get_agent_result_content(
    tool_input: dict[str, Any],
    **_kwargs: Any,
  ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    runner = runner_ref[0]
    if runner is None:
      return None, {
        "code": "internal_error",
        "message": "Agent runner not initialized",
      }
    parsed, error = _parse_request(tool_input)
    if error is not None:
      return None, error
    assert parsed is not None
    content_id, read_grant_id, after_char = parsed
    reader = caller()
    durable_log = getattr(runner, "_agent_session_log", None)
    workspace_dir = getattr(runner, "_workspace_dir", None)
    if (
      reader is None
      or reader.job_id is None
      or durable_log is None
      or workspace_dir is None
    ):
      return None, {
        "code": "result_content_unavailable",
        "message": "Durable agent result content storage is unavailable",
      }
    admitted = admit(
      HandleRequest(handle=content_id, reader_job_id=reader.job_id),
      reader,
      owners=HandleOwners(
        outputs=await job_output_handles(durable_log, job_id=reader.job_id),
      ),
    )
    if isinstance(admitted, Refusal):
      return None, {
        "code": admitted.reason,
        "message": admitted.detail,
        "owner": admitted.owner,
      }
    authorized, authorization_error = await _durable_result_content(
      durable_log,
      content_id=content_id,
      read_grant_id=read_grant_id,
      after_char=after_char,
    )
    if authorization_error is not None:
      return None, authorization_error
    assert authorized is not None
    try:
      text = _materialize_exact_content(
        authorized,
        workspace_dir=workspace_dir,
      )
      page = _page_result_content(
        authorized=authorized,
        text=text,
        after_char=after_char,
      )
    except (FinalNarrativeArtifactError, ValueError):
      return None, {
        "code": "result_content_unavailable",
        "message": "Agent result content is unavailable or failed verification",
      }
    # Record the redemption on the live registry entry when one exists
    # (CUR-E2E-08). Strictly best-effort: authorization above is durable-log
    # only, and the entry may be evicted, rebuilt, or absent — a miss is not
    # an error, and no failure here may break the read the parent just made.
    try:
      registry = getattr(runner, "_task_registry", None)
      if registry is not None:
        registry.mark_result_content_read(
          authorized.task_id,
          content_id=content_id,
        )
    except Exception:  # noqa: BLE001 - reads must never fail on bookkeeping
      pass
    return page, None

  return _handle_get_agent_result_content


def _parse_request(
  tool_input: Any,
) -> tuple[tuple[str, str | None, int] | None, dict[str, Any] | None]:
  if type(tool_input) is not dict:
    return None, {
      "code": "invalid_input",
      "message": "get_agent_result_content input must be an exact object",
    }
  unexpected = sorted(
    set(tool_input) - {"content_id", "read_grant_id", "after_char"}
  )
  if unexpected:
    return None, {
      "code": "invalid_input",
      "message": "Unexpected fields: " + ", ".join(unexpected),
    }
  content_id = tool_input.get("content_id")
  if (
    type(content_id) is not str
    or _CONTENT_ID_RE.fullmatch(content_id) is None
  ):
    return None, {
      "code": "invalid_input",
      "message": "content_id must be an exact sha256 content identity",
    }
  read_grant_id = tool_input.get("read_grant_id")
  if read_grant_id is not None and (
    type(read_grant_id) is not str
    or not read_grant_id.strip()
    or len(read_grant_id) > 512
  ):
    return None, {
      "code": "invalid_input",
      "message": "read_grant_id must be a non-empty grant ID when given",
    }
  after_char = tool_input.get("after_char", 0)
  if (
    type(after_char) is not int
    or after_char < 0
    or after_char > AGENT_RESULT_CONTENT_MAX_SEQUENCE
  ):
    return None, {
      "code": "invalid_input",
      "message": "after_char must be a non-negative integer",
    }
  return (
    content_id,
    read_grant_id.strip() if read_grant_id is not None else None,
    after_char,
  ), None


async def _durable_result_content(
  durable_log: Any,
  *,
  content_id: str,
  read_grant_id: str | None,
  after_char: int = 0,
) -> tuple[_AuthorizedResultContent | None, dict[str, Any] | None]:
  """Locate the one durable ordinary materialization of ``content_id``.

  Authority is admission's (the caller admitted the ``HandleRequest``);
  this resolves and verifies the producing completion only.
  """
  candidates: list[_AuthorizedResultContent] = []
  unfiltered_candidates: list[tuple[_AuthorizedResultContent, str | None]] = []
  completion_entries, _ = await durable_log.query(
    event_types={"agent_completion"},
    contains_text=content_id,
    order="desc",
  )
  for completion_entry in completion_entries:
    completion = completion_entry.event
    if completion.get("type") != "agent_completion":
      continue
    task_id = completion.get("task_id")
    if not isinstance(task_id, str) or not task_id:
      continue
    try:
      envelope = AgentCompletionEnvelope.model_validate(
        completion.get("envelope")
      )
    except Exception:
      continue
    handle_and_grant = _completion_handle_and_grant(envelope)
    if handle_and_grant is None:
      continue
    content, grant = handle_and_grant
    if (
      content.content_id != content_id
      or (grant is not None and grant.content_id != content_id)
    ):
      continue
    registration_entries, _ = await durable_log.query(
      event_types={"task_registered"},
      contains_text=task_id,
      order="desc",
    )
    registrations = [
      item.event
      for item in registration_entries
      if item.event.get("task_id") == task_id
    ]
    if len(registrations) != 1:
      continue
    registration = registrations[0]
    if _workflow_owned(registration, registration.get("metadata")):
      continue
    task_result = await _durable_task_result(
      durable_log,
      task_id=task_id,
      expected_ref=envelope.task_result_ref,
    )
    if task_result is None:
      continue
    value_kind = _result_content_kind(task_result, content)
    if value_kind is None:
      continue
    candidate = _AuthorizedResultContent(
      handle=content,
      task_result=task_result,
      value_kind=value_kind,
      task_id=task_id,
    )
    unfiltered_candidates.append((candidate, grant.grant_id if grant is not None else None))
    if read_grant_id is None or (grant is not None and grant.grant_id == read_grant_id):
      candidates.append(candidate)

  if not candidates:
    if read_grant_id is not None and unfiltered_candidates:
      other_grant_entries, _ = await durable_log.query(
        event_types={"agent_completion"},
        contains_text=read_grant_id,
        order="desc",
      )
      belongs_to_other = False
      for other_entry in other_grant_entries:
        try:
          other_envelope = AgentCompletionEnvelope.model_validate(
            other_entry.event.get("envelope")
          )
        except Exception:
          continue
        other_pair = _completion_handle_and_grant(other_envelope)
        if other_pair is not None:
          other_content, other_grant = other_pair
          if (
            other_grant is not None
            and other_grant.grant_id == read_grant_id
            and other_content.content_id != content_id
          ):
            belongs_to_other = True
            break
      next_args: dict[str, Any] = {"content_id": content_id}
      if after_char:
        next_args["after_char"] = after_char
      if belongs_to_other:
        detail = (
          f"read_grant_id '{read_grant_id}' belongs to a different agent result "
          f"(not content_id '{content_id}'); omit read_grant_id to read this authorized content."
        )
      else:
        known_grants = sorted({gid for _, gid in unfiltered_candidates if gid})
        if known_grants:
          detail = (
            f"read_grant_id '{read_grant_id}' does not match content_id '{content_id}' "
            f"(expected {known_grants[0]!r}, or omit read_grant_id to read this authorized content)."
          )
        else:
          detail = (
            f"read_grant_id '{read_grant_id}' does not match inline content_id '{content_id}' "
            "(which has no read_grant_id); omit read_grant_id to read this authorized content."
          )
      return None, {
        "code": "result_content_unavailable",
        "message": detail,
        "next_call": {
          "tool_name": "get_agent_result_content",
          "arguments": next_args,
        },
      }
    return None, {
      "code": "result_content_unavailable",
      "message": "No ordinary agent completion materializes this content",
    }
  # Two jobs may publish byte-identical content under one content_id; without
  # a grant id naming one materialization, they agree when handle and value
  # kind agree (the bytes are verified against the content_id on read).
  canonical = {
    json.dumps(
      {
        "handle": candidate.handle.model_dump(mode="json"),
        "value_kind": candidate.value_kind,
        **(
          {
            "task_result_ref": TaskResultRef.from_result(
              candidate.task_result
            ).model_dump(mode="json"),
          }
          if read_grant_id is not None
          else {}
        ),
      },
      sort_keys=True,
      separators=(",", ":"),
    )
    for candidate in candidates
  }
  if len(canonical) != 1:
    return None, {
      "code": "result_content_unavailable",
      "message": "Conflicting durable content handles exist for this content",
    }
  return candidates[0], None


async def _durable_task_result(
  durable_log: Any,
  *,
  task_id: str,
  expected_ref: TaskResultRef,
) -> TaskResult | None:
  completion_entries, _ = await durable_log.query(
    event_types={"task_completed"},
    contains_text=task_id,
    order="desc",
  )
  results: list[TaskResult] = []
  for entry in completion_entries:
    event = entry.event
    if event.get("type") != "task_completed" or event.get("task_id") != task_id:
      continue
    try:
      task_result = TaskResult.model_validate(event.get("result"))
    except Exception:
      continue
    if (
      task_result.attempt.physical_task_id != task_id
      or TaskResultRef.from_result(task_result) != expected_ref
    ):
      continue
    results.append(task_result)
  if not results:
    return None
  canonical = {
    json.dumps(
      result.model_dump(mode="json"),
      sort_keys=True,
      separators=(",", ":"),
    )
    for result in results
  }
  if len(canonical) != 1:
    return None
  return results[0]


def _result_content_kind(
  result: TaskResult,
  source: ContentHandle,
) -> Literal["terminal_narrative", "projection"] | None:
  if result.values.terminal_narrative == source:
    return "terminal_narrative"
  projection = result.values.projection
  if (
    projection is not None
    and projection.content == source
    and projection.inline_view is not None
  ):
    return "projection"
  # NamedArtifact currently carries no byte source or registered content-store
  # identity. Completion publication therefore rejects artifact-only handles
  # instead of minting a grant that this reader cannot honor.
  return None


def _materialize_exact_content(
  authorized: _AuthorizedResultContent,
  *,
  workspace_dir: Any,
) -> str:
  handle = authorized.handle
  if authorized.value_kind == "terminal_narrative":
    text = read_final_narrative_by_content_handle(
      workspace_dir=workspace_dir,
      content=handle,
    )
    raw = text.encode(handle.encoding or "utf-8")
  else:
    projection = authorized.task_result.values.projection
    if projection is None or projection.inline_view is None:
      raise ValueError("canonical projection content is unavailable")
    raw = canonical_json_bytes(projection.inline_view)
    text = raw.decode("utf-8")
  if (
    len(raw) != handle.content_bytes
    or hashlib.sha256(raw).hexdigest() != handle.content_sha256
    or handle.content_id != f"sha256:{handle.content_sha256}"
    or (
      handle.content_chars is not None
      and len(text) != handle.content_chars
    )
  ):
    raise ValueError("materialized result content conflicts with its handle")
  return text


def _completion_handle_and_grant(
  envelope: AgentCompletionEnvelope,
) -> tuple[ContentHandle, ContentReadGrant | None] | None:
  materialization = envelope.parent_materialization
  if isinstance(
    materialization,
    (ResultHandle, AuthoredSummaryWithResultHandle),
  ):
    return materialization.source, materialization.read_grant
  if isinstance(materialization, (TerminalNarrativeInlineExact, ProjectionInline)):
    return materialization.source, None
  return None


def _workflow_owned(registration: Mapping[str, Any], metadata: Any) -> bool:
  return (
    registration.get("workflow_run_id") is not None
    or (
      isinstance(metadata, Mapping)
      and metadata.get(WORKFLOW_TASK_METADATA_KEY) is not None
    )
  )


def _page_result_content(
  *,
  authorized: _AuthorizedResultContent,
  text: str,
  after_char: int,
) -> dict[str, Any]:
  if after_char > len(text):
    raise ValueError("after_char is outside the result content")
  rest = text[after_char:]
  content = json_bounded_text_prefix(
    rest,
    max_wire_chars=AGENT_RESULT_CONTENT_CHUNK_MAX_WIRE_CHARS + AGENT_RESULT_CONTENT_TAIL_MAX_WIRE_CHARS,
  )
  if len(content) < len(rest):
    content = json_bounded_text_prefix(rest, max_wire_chars=AGENT_RESULT_CONTENT_CHUNK_MAX_WIRE_CHARS)
  delivered_end = after_char + len(content)
  end = delivered_end == len(text)
  page: dict[str, Any] = {
    "kind": "agent_result_content",
    # The task whose result this is: the notice that carried the handle is
    # shown on one request, and a reader looking back for where the handle
    # came from otherwise finds only its own call.
    "task_id": authorized.task_id,
    "value_kind": authorized.value_kind,
    "content_id": authorized.handle.content_id,
    "contract": authorized.handle.contract.model_dump(mode="json"),
    "media_type": authorized.handle.media_type,
    "encoding": authorized.handle.encoding,
    "after_char": after_char,
    "content": content,
    "content_sha256": authorized.handle.content_sha256,
    "content_chars": authorized.handle.content_chars,
    "content_bytes": authorized.handle.content_bytes,
    # How much of the report this page did not deliver: `end: false` alone
    # was read as a finished report with a quarter of it unread.
    "remaining_chars": len(text) - delivered_end,
    "next_cursor": None if end else {"after_char": delivered_end},
    "end": end,
  }
  return page


class ResultContentUnavailable(Exception):
  """The durable reader could not materialize an already-admitted handle."""

  def __init__(self, code: str, detail: str) -> None:
    super().__init__(detail)
    self.code = code
    self.detail = detail


async def read_admitted_result_content(
  durable_log: Any,
  *,
  content_id: str,
  workspace_dir: Any,
) -> str:
  """Materialize one ordinary completion the caller has already admitted.

  Authority stays with ``admit(HandleRequest)``. This is the same durable
  lookup and byte check ``get_agent_result_content`` uses after that admit.
  """

  authorized, error = await _durable_result_content(
    durable_log,
    content_id=content_id,
    read_grant_id=None,
  )
  if error is not None or authorized is None:
    code = error.get("code") if isinstance(error, dict) else None
    detail = error.get("message") if isinstance(error, dict) else None
    raise ResultContentUnavailable(
      code if isinstance(code, str) and code else "result_content_unavailable",
      detail if isinstance(detail, str) and detail else "Agent result content is unavailable",
    )
  try:
    return _materialize_exact_content(authorized, workspace_dir=workspace_dir)
  except (FinalNarrativeArtifactError, ValueError) as exc:
    raise ResultContentUnavailable(
      "result_content_unavailable",
      "Agent result content is unavailable or failed verification",
    ) from exc



__all__ = [
  "AGENT_RESULT_CONTENT_CHUNK_MAX_WIRE_CHARS",
  "AGENT_RESULT_CONTENT_MAX_SEQUENCE",
  "ResultContentUnavailable",
  "make_get_agent_result_content_handler",
  "make_get_agent_result_content_tool_def",
  "read_admitted_result_content",
]
