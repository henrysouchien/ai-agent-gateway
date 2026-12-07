import asyncio
import fcntl
import logging
from collections.abc import AsyncGenerator, Callable
import json
import os
import shutil
import stat
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, cast

import pytest



from agent_gateway import AgentRunner, AgentSessionLog, EventLog  # noqa: E402
from agent_gateway.agent_session_log_records import EVENT_SCHEMA_VERSION  # noqa: E402
import agent_gateway.skill_completion_wal as completion_wal_module  # noqa: E402
from hank_model_transport.providers import StreamEvent  # noqa: E402
from hank_model_transport.providers.anthropic import AnthropicProvider  # noqa: E402
from agent_gateway.runner_run_loop_defaults import MAX_TOKENS_NUDGE  # noqa: E402
from agent_gateway.runner_session_events import (  # noqa: E402
  build_skill_run_started_event,
)
from agent_gateway.operation_catalog import SemanticScope  # noqa: E402
from agent_gateway.desk_marker import DESK_MARKER_NAME  # noqa: E402
from agent_gateway.run_control import run_control_root  # noqa: E402
from agent_gateway.session import GatewaySession  # noqa: E402
from agent_gateway.skill_lifecycle import (  # noqa: E402
  TopLevelServerTerminalCause,
  TopLevelSkillAdmission,
  TopLevelSkillCompletionPlan,
  TopLevelSkillLifecycleMetadata,
  TopLevelSkillResultPolicy,
  resolve_skill_lifecycle_artifact_identity,
)
from agent_gateway.skill_completion_wal import (  # noqa: E402
  SkillCompletionEffectConflict,
  SkillCompletionWal,
  SkillCompletionWalBlocked,
  SkillCompletionWalCorruptError,
  SkillCompletionWorkspaceChanged,
  TopLevelSkillCompletionEffectPlan,
  apply_completion_effect,
  build_wal_record,
  envelope_digest,
  validate_effect_payload,
  validate_wal_record,
)
from test_session_log_runner import (  # noqa: E402
  _ScriptedProvider,
  _child_report,
  _make_dispatcher,
  _runner_execution,
  _text_turn,
  _tool_turn,
)


def _run(coro: Any) -> Any:
  return asyncio.run(coro)


def _bind_receipt() -> dict[str, str]:
  return {
    "schema_version": "1.0",
    "capability_id": "node.implement",
    "model_key": "test.stub.claude-sonnet-4-6",
    "provider": "stub",
    "upstream_model": "claude-sonnet-4-6",
    "adapter": "test.stub",
    "protocol_profile": "test.reasoning",
    "route": "test.in_process",
    "effort": "none",
    "credential_principal": "user",
    "credential_ref": "test-user:stub",
    "run_mode": "interactive",
    "registry_revision": "test-capability-execution.1",
    "policy_revision": "test-capability-execution.1",
    "selection_source": "internal_policy",
  }


class _RecordingContextCapture:
  def __init__(self) -> None:
    self.calls: list[dict[str, Any]] = []

  def persist(
    self,
    *,
    surfaces: list[dict[str, Any]],
    rendered_system_prompt: Any,
  ) -> str:
    self.calls.append(
      {
        "surfaces": surfaces,
        "rendered_system_prompt": rendered_system_prompt,
      }
    )
    return "sha256:prompt"


def _metadata() -> TopLevelSkillLifecycleMetadata:
  return TopLevelSkillLifecycleMetadata(
    skill_run_id="skill-run-1",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )


def _top_level_started_event(
  lifecycle: TopLevelSkillLifecycleMetadata,
  *,
  started_at: float,
  runner_id: str = "runner-original",
) -> dict[str, Any]:
  return _durable_writer_event(
    {
      **build_skill_run_started_event(
        lifecycle,
        started_at=started_at,
      ),
      "lifecycle_origin": "top_level",
    },
    runner_id=runner_id,
  )


def _durable_writer_event(
  event: dict[str, Any],
  *,
  runner_id: str = "runner-original",
) -> dict[str, Any]:
  return {
    **event,
    "runner_id": runner_id,
    "role": "writer",
    "event_schema_version": EVENT_SCHEMA_VERSION,
  }


def _result_event(
  lifecycle: TopLevelSkillLifecycleMetadata,
  terminal_event: dict[str, Any],
) -> dict[str, Any]:
  succeeded = (
    terminal_event.get("type") == "stream_complete"
    and terminal_event.get("terminal_disposition") != "interrupted"
  )
  timed_out = terminal_event.get("reason") == "timeout"
  outcome = (
    "success"
    if succeeded
    else ("timeout" if timed_out else "error")
  )
  return {
    "type": "skill_result_captured",
    **lifecycle.identity_fields(),
    "exit_code": 0 if succeeded else (124 if timed_out else 1),
    "outcome": outcome,
    "status": outcome,
    "gate_code": None,
    "artifact_refs": [],
    "proposal_ids": [],
    "verdict_echo": None,
    "fms_results": [],
    "artifact_events": [],
    "output_memory_file": "skills/fundamental-research/result.md",
    "cost_usd": 0.0,
    "duration_s": 0.1,
    "compaction_count": 0,
    "error": None if succeeded else str(
      terminal_event.get("error") or "interrupted"
    ),
    "warnings": [],
    "approval_outcome": None,
    "approval_id": None,
    "approval_tool_name": None,
  }


def _completion_plan(
  result_event: dict[str, Any],
  terminal_event: dict[str, Any],
  *,
  effect: TopLevelSkillCompletionEffectPlan | None = None,
) -> TopLevelSkillCompletionPlan:
  return TopLevelSkillCompletionPlan(
    result_event=result_event,
    terminal_event=terminal_event,
    effect=effect or TopLevelSkillCompletionEffectPlan.noop(),
  )


def _wal_intent_record(
  *,
  skill_run_id: str = "skill-run-wal",
) -> dict[str, Any]:
  lifecycle = {
    **_metadata().identity_fields(),
    "skill_run_id": skill_run_id,
  }
  return {
    "record_type": "intent",
    "skill_run_id": skill_run_id,
    "lifecycle": lifecycle,
    "result": {"type": "skill_result_captured"},
    "terminal": {"type": "stream_complete"},
    "effect": TopLevelSkillCompletionEffectPlan.noop().durable_payload(),
    "fence": {
      "generation": 1,
      "owner_token": "a" * 64,
    },
  }


def _wal_settled_record(
  *,
  skill_run_id: str = "skill-run-wal",
) -> dict[str, Any]:
  return {
    "record_type": "settled",
    "skill_run_id": skill_run_id,
    "result_digest": "sha256:" + "b" * 64,
    "terminal_digest": "sha256:" + "c" * 64,
    "fence": {
      "generation": 1,
      "owner_token": "a" * 64,
    },
    "reason": "exact_result_and_terminal_committed",
  }


def _policy(
  lifecycle: TopLevelSkillLifecycleMetadata,
) -> TopLevelSkillResultPolicy:
  return TopLevelSkillResultPolicy(
    prepare_provider=lambda proposed_prompt: proposed_prompt,
    prepare_completion=lambda _event_log, terminal_event: (
      _completion_plan(
        _result_event(lifecycle, terminal_event),
        terminal_event,
      )
    ),
  )


def _schema_1_effect(
  effect: dict[str, Any],
  root: Path,
) -> dict[str, Any]:
  """The effect as a gateway before the desk marker stored it.

  Bound to ``root``'s dev/ino/uid, which no current plan produces.
  """

  root_stat = root.stat()
  legacy = {key: value for key, value in effect.items() if key != "desk"}
  legacy["schema_version"] = 1
  legacy["workspace_identity"] = {
    "dev": root_stat.st_dev,
    "ino": root_stat.st_ino,
    "uid": root_stat.st_uid,
  }
  return legacy


def _tree(root: Path) -> dict[str, bytes | None]:
  """Every entry under ``root`` with each file's bytes: what a write would change."""

  return {
    path.relative_to(root).as_posix(): (
      path.read_bytes() if path.is_file() else None
    )
    for path in sorted(root.rglob("*"))
  }


def _runner(
  *,
  log: AgentSessionLog,
  provider: Any,
  event_log: EventLog | None = None,
  dispatcher: Any | None = None,
  lifecycle: TopLevelSkillLifecycleMetadata | None = None,
  policy: TopLevelSkillResultPolicy | None = None,
  context_capture: Any | None = None,
  workspace_dir: Path | None = None,
  person: str | None = None,
) -> AgentRunner:
  lifecycle = lifecycle or _metadata()
  policy = policy or _policy(lifecycle)
  active_event_log = event_log or EventLog()
  active_dispatcher = dispatcher or _make_dispatcher(
    event_log=active_event_log
  )
  admission = TopLevelSkillAdmission.acquire(log.path)
  return AgentRunner(
    event_log=active_event_log,
    dispatcher=active_dispatcher,
    session_id="sess-parent",
    capability_execution=_runner_execution(provider),
    agent_session_log=log,
    context_capture=context_capture,
    get_tool_definitions=active_dispatcher.get_tool_definitions,
    top_level_skill_admission=admission,
    top_level_skill_lifecycle=lifecycle,
    top_level_skill_result_policy=policy,
    workspace_dir=workspace_dir or log.path.parent,
    # The person a runner is authenticated as is its session's storage owner.
    gateway_session=(
      GatewaySession(
        session_id="sess-parent",
        api_key_hash="test",
        created_at=0,
        expires_at=2**31,
        user_id=person,
        owner_user_id=person,
      )
      if person is not None
      else None
    ),
    user_id=person or "alice",
    billing_mode="byok",
    rate_table_version="unknown",
  )


@pytest.mark.parametrize(
  ("semantic_scope", "ticker", "portfolio_id", "expected"),
  [
    (
      "ticker",
      "brk.b",
      "ignored-for-ticker",
      {
        "scope": "ticker",
        "ticker": "BRKB",
        "portfolio_id": None,
      },
    ),
    (
      "ticker",
      None,
      "portfolio-1",
      {
        "scope": "portfolio",
        "ticker": None,
        "portfolio_id": "portfolio-1",
      },
    ),
    (
      "industry",
      "PCTY",
      "portfolio-2",
      {
        "scope": "portfolio",
        "ticker": None,
        "portfolio_id": "portfolio-2",
      },
    ),
  ],
)
def test_canonical_lifecycle_identity_keeps_semantic_scope_separate(
  semantic_scope: SemanticScope,
  ticker: str | None,
  portfolio_id: str | None,
  expected: dict[str, Any],
) -> None:
  identity = resolve_skill_lifecycle_artifact_identity(
    semantic_scope=semantic_scope,
    context_ticker=ticker,
    portfolio_id=portfolio_id,
  )

  assert identity.identity_fields() == expected


def test_ticker_lifecycle_identity_requires_concrete_ticker() -> None:
  with pytest.raises(ValueError, match="ticker scope requires ticker"):
    TopLevelSkillLifecycleMetadata(
      skill_run_id="skill-run-1",
      skill="fundamental-research",
      scope="ticker",
      ticker=None,
      portfolio_id=None,
    )


def test_unhashable_semantic_scope_is_rejected_as_invalid() -> None:
  with pytest.raises(ValueError, match="semantic_scope"):
    resolve_skill_lifecycle_artifact_identity(
      semantic_scope=[],  # type: ignore[arg-type]
      context_ticker=None,
      portfolio_id=None,
    )


@pytest.mark.parametrize(
  "nested_value",
  [
    {"bad": float("nan")},
    {1: "non-string-key"},
    {"bad": object()},
  ],
)
def test_result_normalizer_rejects_noncanonical_nested_json(
  nested_value: dict[Any, Any],
) -> None:
  lifecycle = _metadata()
  event = _result_event(
    lifecycle,
    {
      "type": "stream_complete",
      "terminal_disposition": "completed",
    },
  )
  event["verdict_echo"] = nested_value

  with pytest.raises(RuntimeError):
    lifecycle.normalize_result_event(event)


def test_result_normalizer_rejects_nested_cycle() -> None:
  lifecycle = _metadata()
  event = _result_event(
    lifecycle,
    {
      "type": "stream_complete",
      "terminal_disposition": "completed",
    },
  )
  cyclic: dict[str, Any] = {}
  cyclic["self"] = cyclic
  event["verdict_echo"] = cyclic

  with pytest.raises(RuntimeError, match="cycle"):
    lifecycle.normalize_result_event(event)


@pytest.mark.parametrize(
  ("causes", "authoritative_cause"),
  [
    (
      ("caller_cancellation", "shutdown", "timeout"),
      "caller_cancellation",
    ),
    (("shutdown", "timeout", "caller_cancellation"), "shutdown"),
    (("timeout", "caller_cancellation", "shutdown"), "timeout"),
  ],
)
def test_server_terminal_cause_keeps_first_authoritative_trigger(
  causes: tuple[TopLevelServerTerminalCause, ...],
  authoritative_cause: TopLevelServerTerminalCause,
) -> None:
  seen_terminal_events: list[dict[str, Any]] = []

  def _prepare_completion(
    _event_log: Any,
    terminal_event: dict[str, Any],
  ) -> TopLevelSkillCompletionPlan:
    seen_terminal_events.append(terminal_event)
    return _completion_plan({}, terminal_event)

  policy = TopLevelSkillResultPolicy(
    prepare_provider=lambda proposed: proposed,
    prepare_completion=_prepare_completion,
  )
  for index, cause in enumerate(causes):
    accepted = policy.set_server_terminal_cause(
      cause
    )
    assert accepted is (index == 0)
  assert policy.server_terminal_cause == authoritative_cause

  receipt = _run(
    policy.prepare(
      EventLog(),
      {
        "type": "stream_complete",
        "terminal_disposition": "completed",
        "usage": {"cost_usd": 0.1},
      },
    )
  )

  assert receipt.result_event == {}
  assert seen_terminal_events == [{
    "type": "stream_complete",
    "terminal_disposition": "interrupted",
    "reason": authoritative_cause,
    "server_terminal_cause": authoritative_cause,
    "usage": {"cost_usd": 0.1},
  }]
  assert policy.set_server_terminal_cause(
    authoritative_cause
  )


def test_provider_policy_reuse_requires_exact_nested_prompt() -> None:
  async def _case() -> None:
    policy = TopLevelSkillResultPolicy(
      prepare_provider=lambda proposed: proposed,
      prepare_completion=lambda _log, terminal: (
        _completion_plan({}, terminal)
      ),
    )
    assert await policy.prepare_system_prompt(
      {"nested": {"value": 1}}
    ) == {"nested": {"value": 1}}

    with pytest.raises(RuntimeError, match="another prompt"):
      await policy.prepare_system_prompt(
        {"nested": {"value": True}}
      )

  _run(_case())


def test_completion_policy_reuse_requires_exact_nested_terminal() -> None:
  async def _case() -> None:
    event_log = EventLog()
    policy = TopLevelSkillResultPolicy(
      prepare_provider=lambda proposed: proposed,
      prepare_completion=lambda _log, terminal: (
        _completion_plan({}, terminal)
      ),
    )
    assert (
      await policy.prepare(
        event_log,
        {
          "type": "stream_complete",
          "usage": {"output_tokens": 1},
        },
      )
    ).result_event == {}

    with pytest.raises(RuntimeError, match="another terminal"):
      await policy.prepare(
        event_log,
        {
          "type": "stream_complete",
          "usage": {"output_tokens": True},
        },
      )

  _run(_case())


def test_repeated_cancellation_drains_single_completion_effect() -> None:
  async def _case() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def _prepare_completion(
      _event_log: Any,
      terminal_event: dict[str, Any],
    ) -> TopLevelSkillCompletionPlan:
      nonlocal calls
      calls += 1
      entered.set()
      await release.wait()
      return _completion_plan(
        {"receipt": {"nested": ["owned"]}},
        terminal_event,
      )

    policy = TopLevelSkillResultPolicy(
      prepare_provider=lambda proposed: proposed,
      prepare_completion=_prepare_completion,
    )
    task = asyncio.create_task(
      policy.prepare(
        EventLog(),
        {
          "type": "stream_complete",
          "terminal_disposition": "interrupted",
          "reason": "caller_cancellation",
        },
      )
    )
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    plan = await asyncio.wait_for(task, timeout=1.0)
    assert plan.result_event == {
      "receipt": {"nested": ["owned"]}
    }
    assert calls == 1

  _run(_case())


def test_top_level_skill_lifecycle_is_exactly_once_and_ordered(
  tmp_path: Path,
) -> None:
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "top-level.jsonl"
  )
  event_log = EventLog()
  context_capture = _RecordingContextCapture()
  provider_seen_types: list[str] = []
  provider_preparation_seen_types: list[str] = []

  async def _prepare_provider(proposed_prompt: Any) -> str:
    assert proposed_prompt == "system prompt"
    entries, _ = await log.query(order="asc")
    provider_preparation_seen_types.extend(
      entry.event["type"] for entry in entries
    )
    return "prepared system prompt"

  lifecycle = _metadata()
  policy = TopLevelSkillResultPolicy(
    prepare_provider=_prepare_provider,
    prepare_completion=lambda _event_log, terminal_event: (
      _completion_plan(
        {**_result_event(lifecycle, terminal_event), "verdict_echo": {"verdict_token": "BUY"}},
        terminal_event,
      )
    ),
  )

  class _OrderingProvider(_ScriptedProvider):
    async def stream(self, client: Any, params: dict[str, Any]):
      entries, _ = await log.query(order="asc")
      provider_seen_types.extend(
        entry.event["type"] for entry in entries
      )
      async for event in super().stream(client, params):
        yield event

  runner = _runner(
    log=log,
    provider=_OrderingProvider([_text_turn("done")]),
    event_log=event_log,
    lifecycle=lifecycle,
    policy=policy,
    context_capture=context_capture,
  )

  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run the skill"}],
      system_prompt="system prompt",
    )
  )

  entries, _ = _run(log.query(order="asc"))
  durable_types = [entry.event["type"] for entry in entries]
  assert provider_seen_types == [
    "attach",
    "user_message",
    "skill_run_started",
    "context_manifest",
    "request_messages",
  ]
  assert provider_preparation_seen_types == [
    "attach",
    "user_message",
    "skill_run_started",
  ]
  assert len(context_capture.calls) == 1
  assert context_capture.calls[0]["surfaces"] == []
  assert context_capture.calls[0]["rendered_system_prompt"].startswith(
    "prepared system prompt"
  )
  assert durable_types.index("user_message") < durable_types.index(
    "skill_run_started"
  ) < durable_types.index("context_manifest") < durable_types.index(
    "assistant_message"
  )
  lifecycle_events = [
    entry.event
    for entry in entries
    if entry.event["type"] in {
      "skill_run_started",
      "skill_result_captured",
    }
  ]
  assert len(lifecycle_events) == 2
  for event in lifecycle_events:
    assert {
      field_name: event[field_name]
      for field_name in _metadata().identity_fields()
    } == _metadata().identity_fields()
  # GP61: the run record reports the fence size its admission wrote (one
  # fence line on a fresh log), not merely some positive number.
  admission = runner._top_level_skill_admission
  assert admission is not None
  assert lifecycle_events[0]["lease_fence_bytes"] == (
    admission.write_lease_path.stat().st_size
  )
  # The turn's session_recap copies that count from skill_run_started.
  recap = next(
    entry.event
    for entry in event_log.entries
    if entry.event["type"] == "session_recap"
  )
  assert recap["tool_calls_summary"]["measurements"]["lease_fence_bytes"] == (
    lifecycle_events[0]["lease_fence_bytes"]
  )
  assert [verdict["verdict_token"] for verdict in recap["verdicts"]] == ["BUY"]
  durable_recap = next(entry.event for entry in entries if entry.event["type"] == "session_recap")
  assert durable_recap["verdicts"] == recap["verdicts"]

  live_types = [entry.event["type"] for entry in event_log.entries]
  assert live_types.count("skill_run_started") == 1
  assert live_types.count("skill_result_captured") == 1
  assert live_types.index("skill_result_captured") < live_types.index(
    "stream_complete"
  )
  committed = runner.committed_top_level_skill_result_event
  assert committed is not None
  assert all(
    lifecycle_events[1][field_name] == value
    for field_name, value in committed.items()
  )
  committed["artifact_refs"].append("mutated")
  assert "mutated" not in (
    runner.committed_top_level_skill_result_event or {}
  ).get(
    "artifact_refs",
    [],
  )


def test_top_level_result_follows_background_completion(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log = AgentSessionLog(
      path=tmp_path / "sessions" / "background.jsonl"
    )
    event_log = EventLog()
    provider = _ScriptedProvider([
      _tool_turn(
        tool_id="tool-bg",
        tool_name="spawn_background",
        tool_input={"task": "Collect context"},
      ),
      _text_turn("done"),
    ])
    runner_ref: list[AgentRunner | None] = [None]

    async def _background_handler(
      _tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, object], None]:
      await asyncio.sleep(0.02)
      return _child_report(), None

    async def _spawn_background(
      tool_input: dict[str, Any],
      **_kwargs: Any,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
      runner = runner_ref[0]
      assert runner is not None
      return await runner._register_background_task(
        capability_bind_receipt=_bind_receipt(),
        tool_input=tool_input,
        handler=_background_handler,
        agent_name="researcher",
        parent_turn_id="turn-1",
      )

    dispatcher = _make_dispatcher(
      event_log=event_log,
      local_tool_handlers={
        "spawn_background": _spawn_background,
      },
    )
    runner = _runner(
      log=log,
      provider=provider,
      event_log=event_log,
      dispatcher=dispatcher,
    )
    runner_ref[0] = runner

    await runner.run(
      messages=[{"role": "user", "content": "Run with research"}]
    )

    entries, _ = await log.query(order="asc")
    durable_types = [entry.event["type"] for entry in entries]
    assert durable_types.index("skill_run_started") < (
      durable_types.index("task_registered")
    )
    assert durable_types.index("task_completed") < durable_types.index(
      "skill_result_captured"
    )
    assert durable_types.index("skill_result_captured") < (
      durable_types.index("error")
    )
    assert durable_types.count("skill_result_captured") == 1
    assert durable_types.count("error") == 1

    live_types = [
      entry.event["type"] for entry in event_log.entries
    ]
    assert live_types.index("skill_result_captured") < live_types.index(
      "error"
    )
    assert live_types.count("skill_result_captured") == 1
    assert live_types.count("error") == 1

  _run(_case())


def test_live_callback_cannot_mutate_committed_result(
  tmp_path: Path,
) -> None:
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "callback-ownership.jsonl"
  )

  def _mutate_callback(
    event: dict[str, Any],
    _session_id: str,
  ) -> None:
    if event.get("type") == "skill_result_captured":
      event["artifact_refs"].append("callback-mutation")

  event_log = EventLog(on_event=_mutate_callback)
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    event_log=event_log,
  )

  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run the skill"}]
    )
  )

  durable, _ = _run(
    log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
  )
  assert durable[0].event["artifact_refs"] == []
  assert (
    runner.committed_top_level_skill_result_event or {}
  )["artifact_refs"] == []
  live_result = next(
    entry.event
    for entry in event_log.entries
    if entry.event["type"] == "skill_result_captured"
  )
  assert live_result["artifact_refs"] == []




@pytest.mark.parametrize("prepared", [False, True])
def test_top_level_failure_result_preserves_only_product_gate(
  prepared: bool,
) -> None:
  lifecycle = _metadata()
  runner = object.__new__(AgentRunner)
  runner._top_level_skill_lifecycle = lifecycle
  prepared_event = _result_event(
    lifecycle,
    {"type": "stream_complete"},
  )
  prepared_event.update(
    {
      "status": "noop",
      "gate_code": "PROCEED",
      "verdict_echo": {"gate_code": "PROCEED"},
      "fms_results": [
        {"status": "noop", "gate_code": "PROCEED"}
      ],
    }
  )
  runner._top_level_skill_result_event = (
    prepared_event if prepared else None
  )

  event = runner._top_level_skill_failure_result_event(
    failure=RuntimeError("fixed failure"),
    failure_code="fixed_gate",
  )

  assert event["gate_code"] == (
    "PROCEED" if prepared else None
  )
  assert event["error"] == (
    "fixed_gate: RuntimeError: fixed failure"
  )
  if prepared:
    assert event["verdict_echo"] == {"gate_code": "PROCEED"}
    assert event["fms_results"] == [
      {"status": "noop", "gate_code": "PROCEED"}
    ]


def test_interrupted_stream_complete_is_deferred_until_after_result(
  tmp_path: Path,
) -> None:
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "interrupted.jsonl"
  )
  event_log = EventLog()
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([]),
    event_log=event_log,
  )
  runner.request_operator_pause()

  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run the skill"}]
    )
  )

  entries, _ = _run(log.query(order="asc"))
  durable_events = [entry.event for entry in entries]
  durable_types = [event["type"] for event in durable_events]
  assert durable_types.index("skill_result_captured") < (
    durable_types.index("stream_complete")
  ) < durable_types.index("detach")
  assert durable_types.count("skill_result_captured") == 1
  assert durable_types.count("stream_complete") == 1
  terminal_event = next(
    event
    for event in durable_events
    if event["type"] == "stream_complete"
  )
  assert terminal_event["terminal_disposition"] == "interrupted"
  assert terminal_event["reason"] == "operator_pause"

  live_types = [entry.event["type"] for entry in event_log.entries]
  assert live_types.index("skill_result_captured") < live_types.index(
    "stream_complete"
  )
  assert live_types.count("skill_result_captured") == 1
  assert live_types.count("stream_complete") == 1


def test_stale_lifecycle_is_recovered_before_new_session_admission(
  tmp_path: Path,
) -> None:
  lifecycle = _metadata()
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "stale.jsonl"
  )
  _run(
    log.append(
      _top_level_started_event(
        lifecycle,
        started_at=1.0,
      )
    )
  )
  context_capture = _RecordingContextCapture()
  provider_preparation_calls: list[Any] = []

  def _prepare_provider(proposed_prompt: Any) -> Any:
    provider_preparation_calls.append(proposed_prompt)
    return proposed_prompt

  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("must not run")]),
    lifecycle=lifecycle,
    policy=TopLevelSkillResultPolicy(
      prepare_provider=_prepare_provider,
      prepare_completion=lambda _event_log, terminal_event: (
        _completion_plan(
          _result_event(lifecycle, terminal_event),
          terminal_event,
        )
      ),
    ),
    context_capture=context_capture,
  )

  with pytest.raises(RuntimeError, match="Stale top-level"):
    _run(
      runner.run(
        messages=[{"role": "user", "content": "Retry stale run"}]
      )
    )

  after, _ = _run(log.query(order="asc"))
  assert context_capture.calls == []
  assert provider_preparation_calls == []
  assert [entry.event["type"] for entry in after] == [
    "skill_run_started",
    "skill_result_captured",
    "error",
    "interrupted",
  ]
  assert after[1].event["exit_code"] == 1
  assert after[1].event["outcome"] == "error"
  assert after[1].event["gate_code"] is None
  assert after[2].event["skill_run_id"] == lifecycle.skill_run_id
  assert (
    after[3].event["recovery_kind"]
    == "top_level_skill_orphan_reconciled"
  )
  assert not any(
    entry.event["type"] in {"attach", "user_message"}
    for entry in after
  )


def test_recovery_repairs_only_explicit_top_level_lifecycles(
  tmp_path: Path,
) -> None:
  child_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="child-skill-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  stale_top_level = TopLevelSkillLifecycleMetadata(
    skill_run_id="stale-top-level-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_top_level = TopLevelSkillLifecycleMetadata(
    skill_run_id="fresh-top-level-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "mixed-lifecycles.jsonl"
  )
  _run(
    log.append(
      build_skill_run_started_event(
        child_lifecycle,
        started_at=1.0,
      )
    )
  )
  _run(
    log.append(
      _result_event(
        child_lifecycle,
        {
          "type": "stream_complete",
          "terminal_disposition": "completed",
        },
      )
    )
  )
  _run(
    log.append(
      _top_level_started_event(
        stale_top_level,
        started_at=2.0,
      )
    )
  )

  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    lifecycle=fresh_top_level,
    policy=_policy(fresh_top_level),
  )
  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run fresh skill"}]
    )
  )

  entries, _ = _run(log.query(order="asc"))
  child_events = [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id")
    == child_lifecycle.skill_run_id
  ]
  assert [
    event["type"] for event in child_events
  ] == [
    "skill_run_started",
    "skill_result_captured",
  ]
  assert all(
    "lifecycle_origin" not in event
    for event in child_events
  )

  recovered_top_level_events = [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id")
    == stale_top_level.skill_run_id
  ]
  assert [
    event["type"] for event in recovered_top_level_events
  ] == [
    "skill_run_started",
    "skill_result_captured",
    "error",
    "interrupted",
  ]


def test_recovery_ignores_unmarked_pre_cutover_start(
  tmp_path: Path,
) -> None:
  unmarked_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="unmarked-pre-cutover-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="fresh-after-cutover-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "unmarked-cutover.jsonl"
  )
  _run(
    log.append(
      build_skill_run_started_event(
        unmarked_lifecycle,
        started_at=1.0,
      )
    )
  )

  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
  )
  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run fresh skill"}]
    )
  )

  entries, _ = _run(log.query(order="asc"))
  unmarked_events = [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id")
    == unmarked_lifecycle.skill_run_id
  ]
  assert [
    event["type"] for event in unmarked_events
  ] == ["skill_run_started"]
  assert "lifecycle_origin" not in unmarked_events[0]


def test_recovery_rejects_forged_marker_without_writer_wrapper(
  tmp_path: Path,
) -> None:
  forged_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="forged-marker-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="fresh-after-forged-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "forged-marker.jsonl"
  )
  _run(
    log.append(
      {
        **build_skill_run_started_event(
          forged_lifecycle,
          started_at=1.0,
        ),
        "lifecycle_origin": "top_level",
      }
    )
  )
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("must not run")]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
  )

  with pytest.raises(
    SkillCompletionWalCorruptError,
    match="invalid lifecycle identity",
  ):
    _run(
      runner.run(
        messages=[{"role": "user", "content": "Run fresh skill"}]
      )
    )

  entries, _ = _run(log.query(order="asc"))
  assert [entry.event["type"] for entry in entries] == [
    "skill_run_started"
  ]


@pytest.mark.parametrize(
  ("malformed_envelope", "error_match"),
  [
    ("result_missing_core_field", "Recovered top-level result is invalid"),
    ("result_identity_mismatch", "Recovered top-level result is invalid"),
    ("terminal_missing_identity", "terminal identity is invalid"),
  ],
)
def test_recovery_validates_complete_log_envelopes_before_shortcut(
  tmp_path: Path,
  malformed_envelope: str,
  error_match: str,
) -> None:
  stale_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id=f"malformed-complete-{malformed_envelope}",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id=f"fresh-after-{malformed_envelope}",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
    **stale_lifecycle.identity_fields(),
  }
  result = _result_event(stale_lifecycle, terminal)
  if malformed_envelope == "result_missing_core_field":
    result.pop("status")
  elif malformed_envelope == "result_identity_mismatch":
    result["ticker"] = "OTHR"
  else:
    terminal.pop("scope")
  log = AgentSessionLog(
    path=(
      tmp_path
      / "sessions"
      / f"malformed-complete-{malformed_envelope}.jsonl"
    )
  )
  _run(
    log.append(
      _top_level_started_event(
        stale_lifecycle,
        started_at=1.0,
      )
    )
  )
  _run(log.append(_durable_writer_event(result)))
  _run(log.append(_durable_writer_event(terminal)))

  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("must not run")]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
  )
  with pytest.raises(
    SkillCompletionWalCorruptError,
    match=error_match,
  ):
    _run(
      runner.run(
        messages=[{"role": "user", "content": "Run fresh skill"}]
      )
    )

  entries, _ = _run(log.query(order="asc"))
  assert [entry.event["type"] for entry in entries] == [
    "skill_run_started",
    "skill_result_captured",
    "stream_complete",
  ]


_OTHER_GENERATION_FIELDS = {
  "skill_entry_digest": "sha256:" + "f" * 64,
  "skill_catalog_digest": "sha256:" + "9" * 64,
}


def test_recovery_tolerates_unknown_result_fields_from_other_generation(
  tmp_path: Path,
) -> None:
  """A settled lifecycle written by another generation's schema must
  not poison recovery: unknown durable envelope fields are ignored on
  read while the core result stays strictly validated."""
  stale_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="other-generation-settled-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="fresh-after-other-generation-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
    **stale_lifecycle.identity_fields(),
    **_OTHER_GENERATION_FIELDS,
  }
  result = {
    **_result_event(stale_lifecycle, terminal),
    **_OTHER_GENERATION_FIELDS,
  }
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "other-generation-settled.jsonl"
  )
  _run(
    log.append(
      {
        **_top_level_started_event(
          stale_lifecycle,
          started_at=1.0,
        ),
        **_OTHER_GENERATION_FIELDS,
      }
    )
  )
  _run(log.append(_durable_writer_event(result)))
  _run(log.append(_durable_writer_event(terminal)))

  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
  )
  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run fresh skill"}]
    )
  )

  entries, _ = _run(log.query(order="asc"))
  stale_events = [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id")
    == stale_lifecycle.skill_run_id
  ]
  assert [event["type"] for event in stale_events] == [
    "skill_run_started",
    "skill_result_captured",
    "stream_complete",
  ]
  for event in stale_events:
    for field_name, value in _OTHER_GENERATION_FIELDS.items():
      assert event[field_name] == value
  fresh_events = [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id")
    == fresh_lifecycle.skill_run_id
  ]
  assert "skill_result_captured" in {
    event["type"] for event in fresh_events
  }


def test_recovery_reconciles_orphaned_result_with_unknown_fields(
  tmp_path: Path,
) -> None:
  """An orphaned result carrying unknown fields is recovered: the core
  result is reused (never dropped or re-invented), the existing durable
  envelope is preserved byte-for-byte, and later runs start."""
  stale_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="other-generation-orphan-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="fresh-after-orphan-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  success_terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
  }
  result = {
    **_result_event(stale_lifecycle, success_terminal),
    **_OTHER_GENERATION_FIELDS,
  }
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "other-generation-orphan.jsonl"
  )
  _run(
    log.append(
      _top_level_started_event(
        stale_lifecycle,
        started_at=1.0,
      )
    )
  )
  _run(log.append(_durable_writer_event(result)))

  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
  )
  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run fresh skill"}]
    )
  )

  entries, _ = _run(log.query(order="asc"))
  stale_events = [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id")
    == stale_lifecycle.skill_run_id
  ]
  assert [event["type"] for event in stale_events] == [
    "skill_run_started",
    "skill_result_captured",
    "stream_complete",
    "interrupted",
  ]
  recovered_result = stale_events[1]
  assert recovered_result["outcome"] == "success"
  for field_name, value in _OTHER_GENERATION_FIELDS.items():
    assert recovered_result[field_name] == value
  recovered_terminal = stale_events[2]
  assert (
    recovered_terminal["reason"]
    == "recovered_after_result_commit"
  )
  assert (
    stale_events[3]["recovery_kind"]
    == "top_level_skill_orphan_reconciled"
  )
  fresh_events = [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id")
    == fresh_lifecycle.skill_run_id
  ]
  assert "skill_result_captured" in {
    event["type"] for event in fresh_events
  }


@pytest.mark.parametrize(
  ("drift_event", "field_name", "field_value"),
  [
    ("result", "runner_id", "runner-other"),
    ("terminal", "role", "parent"),
    ("terminal", "sub_agent_id", "child-1"),
  ],
)
def test_recovery_rejects_durable_wrapper_drift(
  tmp_path: Path,
  drift_event: str,
  field_name: str,
  field_value: str,
) -> None:
  stale_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id=(
      f"wrapper-drift-{drift_event}-{field_name}"
    ),
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id=(
      f"fresh-wrapper-drift-{drift_event}-{field_name}"
    ),
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  log = AgentSessionLog(
    path=(
      tmp_path
      / "sessions"
      / f"wrapper-drift-{drift_event}-{field_name}.jsonl"
    )
  )
  terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
    "reason": "completed",
    **stale_lifecycle.identity_fields(),
  }
  result = _durable_writer_event(
    _result_event(stale_lifecycle, terminal)
  )
  durable_terminal = _durable_writer_event(terminal)
  if drift_event == "result":
    result[field_name] = field_value
  else:
    durable_terminal[field_name] = field_value
  _run(
    log.append(
      _top_level_started_event(
        stale_lifecycle,
        started_at=1.0,
      )
    )
  )
  _run(log.append(result))
  _run(log.append(durable_terminal))

  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("must not run")]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
  )
  with pytest.raises(SkillCompletionWalCorruptError):
    _run(
      runner.run(
        messages=[{"role": "user", "content": "Run fresh skill"}]
      )
    )


def test_recovery_preserves_genuine_writer_wrapper(
  tmp_path: Path,
) -> None:
  stale_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="genuine-wrapper-stale-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="genuine-wrapper-fresh-run",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "genuine-wrapper.jsonl"
  )
  successful_terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
    **stale_lifecycle.identity_fields(),
  }
  _run(
    log.append(
      _top_level_started_event(
        stale_lifecycle,
        started_at=1.0,
      )
    )
  )
  _run(
    log.append(
      _durable_writer_event(
        _result_event(stale_lifecycle, successful_terminal)
      )
    )
  )

  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
  )
  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run fresh skill"}]
    )
  )

  entries, _ = _run(log.query(order="asc"))
  recovered = [
    entry.event
    for entry in entries
    if entry.event.get("skill_run_id")
    == stale_lifecycle.skill_run_id
  ]
  assert [event["type"] for event in recovered] == [
    "skill_run_started",
    "skill_result_captured",
    "stream_complete",
    "interrupted",
  ]
  for event in recovered[:3]:
    assert event["runner_id"] == "runner-original"
    assert event["role"] == "writer"
    assert "sub_agent_id" not in event
    assert event["event_schema_version"] == EVENT_SCHEMA_VERSION


class _AmbiguousResultLog(AgentSessionLog):
  def append_sync(self, event: dict[str, Any]) -> Any:
    entry = super().append_sync(event)
    if event.get("type") == "skill_result_captured":
      raise OSError("append acknowledgement lost")
    return entry


class _DefiniteAppendLog(AgentSessionLog):
  def __init__(self, *args: Any, **kwargs: Any) -> None:
    super().__init__(*args, **kwargs)
    self.started_appended = False
    self.result_appended = False

  async def append(self, event: dict[str, Any]) -> Any:
    entry = await super().append(event)
    if event.get("type") == "skill_run_started":
      self.started_appended = True
    return entry

  def append_sync(self, event: dict[str, Any]) -> Any:
    entry = super().append_sync(event)
    if event.get("type") == "skill_result_captured":
      self.result_appended = True
    return entry

  async def query(self, **kwargs: Any) -> Any:
    event_types = kwargs.get("event_types")
    if (
      self.started_appended
      and event_types == {"skill_run_started"}
    ):
      raise AssertionError(
        "definite start append must not be requeried"
      )
    if (
      self.result_appended
      and event_types == {"skill_result_captured"}
    ):
      raise AssertionError(
        "definite result append must not be requeried"
      )
    return await super().query(**kwargs)


def test_definite_lifecycle_appends_do_not_requery(
  tmp_path: Path,
) -> None:
  log = _DefiniteAppendLog(
    path=tmp_path / "sessions" / "definite-result.jsonl"
  )
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
  )

  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run the skill"}]
    )
  )

  assert log.started_appended
  assert log.result_appended


def test_ambiguous_result_append_is_confirmed_without_duplicate(
  tmp_path: Path,
) -> None:
  log = _AmbiguousResultLog(
    path=tmp_path / "sessions" / "ambiguous-result.jsonl"
  )
  event_log = EventLog()
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    event_log=event_log,
  )

  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run the skill"}]
    )
  )

  captured, _ = _run(
    log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
  )
  assert len(captured) == 1
  live_types = [entry.event["type"] for entry in event_log.entries]
  assert live_types.count("skill_result_captured") == 1
  assert "stream_complete" in live_types


class _FailedResultLog(AgentSessionLog):
  def __init__(self, *args: Any, **kwargs: Any) -> None:
    super().__init__(*args, **kwargs)
    self._failed_result_once = False

  def append_sync(self, event: dict[str, Any]) -> Any:
    if (
      event.get("type") == "skill_result_captured"
      and not self._failed_result_once
    ):
      self._failed_result_once = True
      raise OSError("result append failed before write")
    return super().append_sync(event)


def test_sync_result_failure_retries_exact_success_after_state_effect(
  tmp_path: Path,
) -> None:
  lifecycle = _metadata()
  control = run_control_root(tmp_path)
  control.mkdir(exist_ok=True)
  state_path = control / "state.json"
  state_path.write_bytes(b'{"state":"before"}\n')

  def _prepare_state_plan(
    _event_log: Any,
    terminal_event: dict[str, Any],
  ) -> TopLevelSkillCompletionPlan:
    return _completion_plan(
      _result_event(lifecycle, terminal_event),
      terminal_event,
      effect=(
        TopLevelSkillCompletionEffectPlan.canonical_json_update(
          workspace_path=control,
          person=None,
          target_path=state_path,
          update=lambda _exists, _before: {
            "state": "success",
          },
        )
      ),
    )

  log = _FailedResultLog(
    path=tmp_path / "sessions" / "failed-result.jsonl"
  )
  event_log = EventLog()
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    event_log=event_log,
    lifecycle=lifecycle,
    policy=TopLevelSkillResultPolicy(
      prepare_provider=lambda proposed: proposed,
      prepare_completion=_prepare_state_plan,
    ),
    workspace_dir=tmp_path,
  )

  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run the skill"}]
    )
  )

  captured, _ = _run(
    log.query(
      event_types={"skill_result_captured"},
      order="asc",
    )
  )
  assert len(captured) == 1
  assert captured[0].event["exit_code"] == 0
  assert captured[0].event["outcome"] == "success"
  assert captured[0].event["error"] is None
  assert state_path.read_bytes() == b'{"state":"success"}\n'
  live_types = [entry.event["type"] for entry in event_log.entries]
  assert live_types.count("skill_result_captured") == 1
  assert "stream_complete" in live_types


def test_completion_effect_failure_leaves_recoverable_intent(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  lifecycle = _metadata()

  policy = TopLevelSkillResultPolicy(
    prepare_provider=lambda proposed: proposed,
    prepare_completion=lambda _event_log, terminal_event: (
      _completion_plan(
        _result_event(lifecycle, terminal_event),
        terminal_event,
      )
    ),
  )
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "state-failure.jsonl"
  )
  event_log = EventLog()
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    event_log=event_log,
    lifecycle=lifecycle,
    policy=policy,
  )

  monkeypatch.setattr(
    "agent_gateway.runner_session_lifecycle.apply_completion_effect",
    lambda *_args, **_kwargs: (_ for _ in ()).throw(
      OSError("atomic state write failed")
    ),
  )
  with pytest.raises(OSError, match="atomic state write failed"):
    _run(
      runner.run(
        messages=[{"role": "user", "content": "Run the skill"}]
      )
    )

  assert runner.committed_top_level_skill_result_event is None
  with pytest.raises(OSError, match="atomic state write failed"):
    _run(runner.wait_for_top_level_skill_settlement())
  wal_path = (
    log.path.parent
    / f".{log.path.name}.skill_completion"
    / "completion.json"
  )
  assert wal_path.exists()
  entries, _ = _run(log.query(order="asc"))
  assert entries[-1].event["type"] == "detach"
  assert entries[-1].event["reason"] == "error"
  assert any(
    entry.event["type"] == "run_error"
    and "atomic state write failed" in entry.event["error"]
    for entry in entries
  )

  monkeypatch.setattr(
    "agent_gateway.runner_session_lifecycle.apply_completion_effect",
    apply_completion_effect,
  )
  recovered_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="skill-after-effect-recovery", skill="fundamental-research",
    scope="ticker", ticker="PCTY", portfolio_id=None,
  )
  recovered = _runner(
    log=log, provider=_ScriptedProvider([_text_turn("next")]),
    lifecycle=recovered_lifecycle, policy=_policy(recovered_lifecycle),
  )
  _run(recovered.run(messages=[{"role": "user", "content": "Next skill"}]))
  assert _run(recovered.wait_for_top_level_skill_settlement())
  entries, _ = _run(log.query(order="asc"))
  pair = [
    entry.event for entry in entries
    if entry.event.get("skill_run_id") == lifecycle.skill_run_id
    and entry.event["type"] in {"skill_result_captured", "error", "stream_complete"}
  ]
  assert [event["type"] for event in pair] == ["skill_result_captured", "stream_complete"]
  assert pair[0]["outcome"] == "success"
  assert pair[1]["terminal_disposition"] == "completed"


@pytest.mark.parametrize("identity", ["legacy_workspace", "foreign_workspace"])
def test_recovery_settles_pre_relocation_completion_intent(
  tmp_path: Path,
  identity: str,
) -> None:
  from agent_gateway.run_control import relocate_workspace_run_stores

  workspace = tmp_path / "workspace"
  state_path = workspace / "notes" / "default" / "skill_state.json"
  state_path.parent.mkdir(parents=True)
  state_path.write_text('{"run_count":3}\n', encoding="utf-8")
  lifecycle = _metadata()
  log = AgentSessionLog(tmp_path / "sessions" / "pre-relocation.jsonl")
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="after-pre-relocation-recovery",
    skill=lifecycle.skill,
    scope=lifecycle.scope,
    ticker=lifecycle.ticker,
  )
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
    workspace_dir=workspace,
  )
  terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
    **lifecycle.identity_fields(),
  }
  log.append_sync(_top_level_started_event(lifecycle, started_at=1.0))

  def increment(_exists: bool, before: Any) -> dict[str, int]:
    assert before is not None
    return {"run_count": before["run_count"] + 1}

  effect = _schema_1_effect(
    TopLevelSkillCompletionEffectPlan.canonical_json_update(
      workspace_path=workspace,
      target_path=state_path,
      update=increment,
      person=None,
    ).durable_payload(),
    workspace,
  )
  if identity == "foreign_workspace":
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    effect = _schema_1_effect(effect, foreign)
  admission = runner._top_level_skill_admission
  assert admission is not None
  wal = SkillCompletionWal(log.path)
  intent = wal.store({
    "record_type": "intent",
    "skill_run_id": lifecycle.skill_run_id,
    "lifecycle": lifecycle.identity_fields(),
    "result": _durable_writer_event(_result_event(lifecycle, terminal)),
    "terminal": _durable_writer_event(terminal),
    "effect": effect,
    "fence": admission.fence,
  })
  # The process stopped after intent persistence, before the state CAS.
  assert json.loads(state_path.read_text(encoding="utf-8")) == {"run_count": 3}
  relocate_workspace_run_stores(workspace)
  relocated_state = run_control_root(workspace) / state_path.relative_to(workspace)
  assert not state_path.exists()
  assert wal.load() == intent

  async def recover() -> None:
    try:
      await runner._acquire_writer_lease_and_recover()
    finally:
      runner._release_write_lease()

  if identity == "foreign_workspace":
    # Refused before any target is opened: the intent stays the WAL record
    # rather than an ambiguous tombstone that refuses every later run.
    with pytest.raises(
      SkillCompletionWorkspaceChanged,
      match="completion effect workspace identity changed",
    ):
      _run(recover())
    assert json.loads(relocated_state.read_text(encoding="utf-8")) == {"run_count": 3}
    assert wal.load() == intent
    entries, _ = _run(log.query(order="asc"))
    assert not any(
      entry.event.get("guard") == "top_level_skill_completion_ambiguous"
      for entry in entries
    )
  else:
    _run(recover())
    settled = wal.load()
    assert settled is not None
    assert settled["record_type"] == "settled"
    assert json.loads(relocated_state.read_text(encoding="utf-8")) == {"run_count": 4}
    entries, _ = _run(log.query(order="asc"))
    assert not any(
      entry.event.get("guard") == "top_level_skill_completion_ambiguous"
      for entry in entries
    )


def _control_root_intent_case(
  tmp_path: Path,
  *,
  person: str | None = None,
  effect_schema: int = 2,
) -> tuple[
  Callable[..., AgentRunner],
  AgentSessionLog,
  SkillCompletionWal,
  dict[str, Any],
  Path,
]:
  """A stored intent whose effect was not applied, against the control root.

  The desk is ``<tmp_path>/user-data/users/<person>``. Returns a factory for
  the later runs that recover the intent: each run takes its own admission,
  as a dispatch does, and is authenticated as ``person`` unless told
  otherwise. ``effect_schema=1`` stores the effect as a gateway before the
  desk marker did.
  """

  workspace = (
    tmp_path / "user-data" / "users" / (person or "unowned") / "workspace"
  )
  workspace.mkdir(parents=True)
  control = run_control_root(workspace)
  state_path = control / "notes" / "default" / "skill_state.json"
  state_path.parent.mkdir(parents=True)
  state_path.write_text('{"run_count":3}\n', encoding="utf-8")
  lifecycle = _metadata()
  log = AgentSessionLog(tmp_path / "sessions" / "control-root.jsonl")
  runs = iter(range(1, 100))

  def later_run(as_person: str | None = person) -> AgentRunner:
    fresh_lifecycle = TopLevelSkillLifecycleMetadata(
      skill_run_id=f"later-run-{next(runs)}",
      skill=lifecycle.skill,
      scope=lifecycle.scope,
      ticker=lifecycle.ticker,
    )
    return _runner(
      log=log,
      provider=_ScriptedProvider([]),
      lifecycle=fresh_lifecycle,
      policy=_policy(fresh_lifecycle),
      workspace_dir=workspace,
      person=as_person,
    )

  terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
    **lifecycle.identity_fields(),
  }
  log.append_sync(_top_level_started_event(lifecycle, started_at=1.0))

  def increment(_exists: bool, before: Any) -> dict[str, int]:
    assert before is not None
    return {"run_count": before["run_count"] + 1}

  effect = TopLevelSkillCompletionEffectPlan.canonical_json_update(
    workspace_path=control,
    target_path=state_path,
    update=increment,
    person=person,
  ).durable_payload()
  if effect_schema == 1:
    effect = _schema_1_effect(effect, control)
    # A desk of that time held no marker.
    (control / DESK_MARKER_NAME).unlink()
  writer = TopLevelSkillAdmission.acquire(log.path)
  try:
    wal = SkillCompletionWal(log.path)
    intent = wal.store({
      "record_type": "intent",
      "skill_run_id": lifecycle.skill_run_id,
      "lifecycle": lifecycle.identity_fields(),
      "result": _durable_writer_event(_result_event(lifecycle, terminal)),
      "terminal": _durable_writer_event(terminal),
      "effect": effect,
      "fence": writer.fence,
    })
  finally:
    # The writer stopped after persisting its intent, before the state CAS.
    writer.release()
  return later_run, log, wal, intent, state_path


def _copy_desk_in_place(control: Path) -> Path:
  """Replace ``control`` by a copy of itself, as a restart that copies desks does.

  Every file is carried and the directory has a new inode. Returns the
  directory the copy was made from.
  """

  copied_from = control.with_name("control.previous")
  control.rename(copied_from)
  shutil.copytree(copied_from, control)
  return copied_from


def _recover_once(runner: AgentRunner) -> None:
  async def recover() -> None:
    try:
      await runner._acquire_writer_lease_and_recover()
    finally:
      runner._release_write_lease()

  _run(recover())


def test_schema_1_intent_on_a_recreated_control_root_refuses_legibly_and_is_kept(
  tmp_path: Path,
) -> None:
  # A desk copy or re-placement re-creates the same person's control root
  # with a new inode while an unapplied schema-1 intent is stored (8010,
  # person 2). The record names no desk, so it keeps its dev/ino refusal.
  later_run, log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
    effect_schema=1,
  )
  control = state_path.parents[2]
  _copy_desk_in_place(control)
  before = _tree(control)

  for _attempt in range(2):
    with pytest.raises(
      SkillCompletionWorkspaceChanged,
      match="completion effect workspace identity changed",
    ) as refusal:
      _recover_once(later_run())
    assert refusal.value.reason == "workspace_identity_changed"
    # The refusal names the kept intent and where an operator resolves it.
    assert _metadata().skill_run_id in str(refusal.value)
    assert f"--session-log {log.path}" in str(refusal.value)
    assert wal.load() == intent

  assert _tree(control) == before
  assert json.loads(state_path.read_text(encoding="utf-8")) == {"run_count": 3}
  entries, _ = _run(log.query(order="asc"))
  assert not any(
    entry.event.get("guard") == "top_level_skill_completion_ambiguous"
    for entry in entries
  )


def test_schema_1_intent_still_applies_in_the_directory_it_recorded(
  tmp_path: Path,
) -> None:
  later_run, _log, wal, _intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
    effect_schema=1,
  )

  _recover_once(later_run())

  settled = wal.load()
  assert settled is not None
  assert settled["record_type"] == "settled"
  assert json.loads(state_path.read_text(encoding="utf-8")) == {"run_count": 4}


def test_stored_schema_1_intent_without_an_effect_still_settles(
  tmp_path: Path,
) -> None:
  # An intent in flight when the gateway is upgraded: its no-op effect was
  # stored in schema 1 and must be matched as stored, not as a new plan.
  later_run, log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
  )
  schema_2_noop = TopLevelSkillCompletionEffectPlan.noop().durable_payload()
  assert schema_2_noop["schema_version"] == 2
  schema_1_noop = {
    key: value for key, value in schema_2_noop.items() if key != "desk"
  }
  schema_1_noop["schema_version"] = 1
  schema_1_noop["workspace_identity"] = None
  stored = wal.store({**intent, "effect": schema_1_noop})
  assert stored["effect"] == schema_1_noop

  _recover_once(later_run())

  settled = wal.load()
  assert settled is not None
  assert settled["record_type"] == "settled"
  assert json.loads(state_path.read_text(encoding="utf-8")) == {"run_count": 3}
  entries, _ = _run(log.query(order="asc"))
  assert [
    entry.event["outcome"]
    for entry in entries
    if entry.event.get("type") == "skill_result_captured"
    and entry.event.get("skill_run_id") == _metadata().skill_run_id
  ] == ["success"]


def test_effect_payloads_of_both_schemas_round_trip_and_others_are_refused(
  tmp_path: Path,
) -> None:
  control = tmp_path / "control"
  control.mkdir()
  schema_2 = TopLevelSkillCompletionEffectPlan.canonical_json_update(
    workspace_path=control,
    target_path=control / "state.json",
    update=lambda _exists, _before: {"state": "after"},
    person="alice",
  ).durable_payload()
  schema_1 = _schema_1_effect(schema_2, control)

  for payload in (schema_1, schema_2):
    assert validate_effect_payload(payload) == payload
    assert TopLevelSkillCompletionEffectPlan.from_durable_payload(
      payload,
      expected_workspace=control,
    ).durable_payload() == payload

  for broken in (
    {**schema_2, "schema_version": 3},
    # Each schema carries exactly its own binding.
    {**schema_2, "workspace_identity": schema_1["workspace_identity"]},
    {**schema_1, "schema_version": 2},
    {**schema_2, "desk": {**schema_2["desk"], "desk_id": "not-a-desk-id"}},
    {**schema_2, "desk": {"desk_id": schema_2["desk"]["desk_id"]}},
  ):
    with pytest.raises(SkillCompletionWalCorruptError):
      validate_effect_payload(broken)


def test_intent_applies_to_a_copy_of_the_same_persons_desk(
  tmp_path: Path,
) -> None:
  # The copy has a new inode and carries the desk marker with every other
  # desk file, so the intent the previous directory stored applies to it.
  later_run, log, wal, _intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
  )
  control = state_path.parents[2]
  copied_from = _copy_desk_in_place(control)
  assert copied_from.stat().st_ino != control.stat().st_ino

  _recover_once(later_run())

  settled = wal.load()
  assert settled is not None
  assert settled["record_type"] == "settled"
  assert json.loads(state_path.read_text(encoding="utf-8")) == {"run_count": 4}
  assert json.loads(
    (copied_from / state_path.relative_to(control)).read_text(encoding="utf-8")
  ) == {"run_count": 3}
  entries, _ = _run(log.query(order="asc"))
  assert [
    entry.event["outcome"]
    for entry in entries
    if entry.event.get("type") == "skill_result_captured"
    and entry.event.get("skill_run_id") == _metadata().skill_run_id
  ] == ["success"]


@pytest.mark.parametrize(
  ("directory", "reason"),
  [
    ("without_the_marker", "desk_marker_missing"),
    ("another_persons_desk", "desk_marker_mismatch"),
    ("another_desk_of_the_same_person", "desk_marker_mismatch"),
  ],
)
def test_intent_refuses_a_directory_that_is_not_its_desk_and_writes_nothing(
  tmp_path: Path,
  directory: str,
  reason: str,
) -> None:
  later_run, log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
  )
  control = state_path.parents[2]
  _copy_desk_in_place(control)
  # The target still equals the before digest: only the desk differs.
  (control / DESK_MARKER_NAME).unlink()
  if directory != "without_the_marker":
    # A desk another plan minted: its own marker, for its own person.
    TopLevelSkillCompletionEffectPlan.canonical_json_update(
      workspace_path=control,
      target_path=state_path,
      update=lambda _exists, before: before,
      person="bob" if directory == "another_persons_desk" else "alice",
    )
  before = _tree(control)

  for _attempt in range(2):
    with pytest.raises(SkillCompletionWorkspaceChanged) as refusal:
      _recover_once(later_run())
    assert refusal.value.reason == reason
    assert wal.load() == intent

  # Nothing was written: no state, no marker minted for the refused apply.
  assert _tree(control) == before
  assert json.loads(state_path.read_text(encoding="utf-8")) == {"run_count": 3}
  entries, _ = _run(log.query(order="asc"))
  assert not any(
    entry.event.get("guard") == "top_level_skill_completion_ambiguous"
    for entry in entries
  )


def test_intent_refuses_a_runner_authenticated_as_another_person(
  tmp_path: Path,
) -> None:
  later_run, _log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
  )
  control = state_path.parents[2]
  before = _tree(control)

  for other in ("bob", None):
    with pytest.raises(SkillCompletionWorkspaceChanged) as refusal:
      _recover_once(later_run(other))
    assert refusal.value.reason == "person_mismatch"
    assert wal.load() == intent
  assert _tree(control) == before

  _recover_once(later_run())
  assert json.loads(state_path.read_text(encoding="utf-8")) == {"run_count": 4}


def test_a_plan_refuses_a_desk_minted_for_another_person(
  tmp_path: Path,
) -> None:
  control = tmp_path / "control"
  control.mkdir()
  target = control / "state.json"

  def plan(person: str | None) -> dict[str, Any]:
    return TopLevelSkillCompletionEffectPlan.canonical_json_update(
      workspace_path=control,
      target_path=target,
      update=lambda _exists, _before: {"state": "after"},
      person=person,
    ).durable_payload()

  first = plan("alice")
  # The marker is minted once: every later plan names the same desk.
  assert plan("alice")["desk"] == first["desk"]
  assert first["desk"]["person"] == "alice"
  assert first["schema_version"] == 2
  before = _tree(control)
  for other in ("bob", None):
    with pytest.raises(SkillCompletionWorkspaceChanged) as refusal:
      plan(other)
    assert refusal.value.reason == "person_mismatch"
  assert _tree(control) == before
  assert not target.exists()


def _closed_record(
  intent: dict[str, Any],
  fence: dict[str, Any],
  reason: str,
) -> dict[str, Any]:
  return {
    "record_type": "closed",
    "skill_run_id": intent["skill_run_id"],
    "result_digest": envelope_digest(intent["result"]),
    "terminal_digest": envelope_digest(intent["terminal"]),
    "fence": fence,
    "reason": reason,
  }


def test_recovery_refuses_a_not_applied_closure_beside_a_recorded_result(
  tmp_path: Path,
) -> None:
  # The run's success is already on the log; a closure saying its effect was
  # not applied must not be settled into a completed run without that effect.
  later_run, log, wal, intent, state_path = _control_root_intent_case(
    tmp_path,
    person="alice",
  )
  log.append_sync(intent["result"])
  writer = TopLevelSkillAdmission.acquire(log.path)
  try:
    closed = wal.store(
      _closed_record(intent, writer.fence, "operator_closed_not_applied")
    )
  finally:
    writer.release()

  for _attempt in range(2):
    with pytest.raises(
      SkillCompletionWalCorruptError,
      match="result is already on the session log",
    ):
      _recover_once(later_run())
    assert wal.load() == closed

  assert json.loads(state_path.read_text(encoding="utf-8")) == {"run_count": 3}
  entries, _ = _run(log.query(order="asc"))
  assert not any(
    entry.event.get("type") in {"stream_complete", "error"}
    and entry.event.get("skill_run_id") == _metadata().skill_run_id
    for entry in entries
  )


def test_a_closed_record_names_what_its_closure_proved(
  tmp_path: Path,
) -> None:
  _later_run, _log, _wal, intent, _state_path = _control_root_intent_case(
    tmp_path,
  )

  for reason in (
    "operator_closed_not_applied",
    "operator_closed_effect_applied",
  ):
    record = build_wal_record(_closed_record(intent, intent["fence"], reason))
    assert validate_wal_record(record) == record
  with pytest.raises(
    SkillCompletionWalCorruptError,
    match="closed reason is invalid",
  ):
    validate_wal_record(
      build_wal_record(_closed_record(intent, intent["fence"], "closed"))
    )


def test_ambiguous_effect_blocks_later_runs_with_a_typed_refusal(
  tmp_path: Path,
) -> None:
  later_run, log, wal, _intent, state_path = _control_root_intent_case(tmp_path)
  # Someone else rewrote the target: neither image, so the effect is ambiguous.
  state_path.write_text('{"run_count":9}\n', encoding="utf-8")

  with pytest.raises(SkillCompletionEffectConflict, match="neither"):
    _recover_once(later_run())
  blocked = wal.load()
  assert blocked is not None
  assert blocked["record_type"] == "ambiguous"

  with pytest.raises(SkillCompletionWalBlocked) as refusal:
    _recover_once(later_run())
  assert refusal.value.skill_run_id == _metadata().skill_run_id
  assert refusal.value.reason == "effect_target_digest_conflict"
  assert _metadata().skill_run_id in str(refusal.value)
  entries, _ = _run(log.query(order="asc"))
  assert [
    entry.event.get("skill_run_id")
    for entry in entries
    if entry.event.get("guard") == "top_level_skill_completion_ambiguous"
  ] == [_metadata().skill_run_id]


@pytest.mark.parametrize(
  ("failed_event", "server_cause"),
  [
    (None, None),
    (None, "shutdown"),
    (None, "timeout"),
    ("terminal_receipt", None),
    ("detach", None),
    ("detach", "shutdown"),
    ("detach", "timeout"),
  ],
)
def test_named_skill_closure_keeps_one_pair_across_storage_recovery(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  server_cause: TopLevelServerTerminalCause | None,
  failed_event: str | None,
) -> None:
  async def case() -> None:
    log = AgentSessionLog(tmp_path / "sessions" / "closure.jsonl")
    runner = _runner(log=log, provider=_ScriptedProvider([_text_turn("done")]))
    if server_cause is not None:
      assert runner.set_server_terminal_cause(server_cause)
    encode = log._encode_entry
    failed = False

    def fail_once(entry) -> Any:
      nonlocal failed
      event = entry.event
      if event["type"] == failed_event and not failed:
        failed = True
        # Nothing in the live stream may expose a partially drained closure.
        assert not any(
          entry.event["type"] in {"skill_result_captured", "error", "stream_complete"}
          for entry in runner._log.entries
        )
        raise OSError(f"{failed_event} append failed before write")
      return encode(entry)

    async def before_terminal(_log: Any, _terminal: dict[str, Any]) -> None:
      staged = runner._terminal_success_staged_events
      assert staged is not None
      staged.append({
        "type": "terminal_receipt", "receipt_id": "required", "outcome": "success",
      })

    monkeypatch.setattr(log, "_encode_entry", fail_once)
    runner._on_before_stream_complete = before_terminal
    await runner.run(messages=[{"role": "user", "content": "Run the skill"}])
    assert await runner.wait_for_top_level_skill_settlement()
    entries, _ = await log.query(order="asc")
    live_pair = [
      entry.event for entry in runner._log.entries
      if entry.event["type"] in {"skill_result_captured", "error", "stream_complete"}
    ]
    durable_pair = [
      entry.event for entry in entries
      if entry.event.get("skill_run_id") == _metadata().skill_run_id
      and entry.event["type"] in {"skill_result_captured", "error", "stream_complete"}
    ]
    assert len(live_pair) == len(durable_pair) == 2
    for live, durable in zip(live_pair, durable_pair):
      assert live == {key: durable[key] for key in live}
    result, terminal = live_pair
    assert runner.committed_top_level_skill_result_event == result
    assert result["outcome"] == (
      "timeout" if server_cause == "timeout"
      else "error" if server_cause or failed_event == "terminal_receipt"
      else "success"
    )
    if server_cause:
      assert terminal["terminal_disposition"] == "interrupted"
      assert terminal["server_terminal_cause"] == server_cause
    elif failed_event == "terminal_receipt":
      assert terminal["type"] == "error"
    else:
      assert terminal["terminal_disposition"] == "completed"
    assert entries[-1].event["type"] == "detach"

    # A new admitted runner must reuse the exact old pair, not reconstruct
    # another outcome from a leftover completion intent.
    recovered_lifecycle = TopLevelSkillLifecycleMetadata(
      skill_run_id="skill-after-recovery", skill="fundamental-research",
      scope="ticker", ticker="PCTY", portfolio_id=None,
    )
    recovered = _runner(
      log=log, provider=_ScriptedProvider([_text_turn("next")]),
      lifecycle=recovered_lifecycle, policy=_policy(recovered_lifecycle),
    )
    await recovered.run(messages=[{"role": "user", "content": "Next skill"}])
    assert await recovered.wait_for_top_level_skill_settlement()
    after, _ = await log.query(order="asc")
    assert [
      entry.event for entry in after
      if entry.event.get("skill_run_id") == _metadata().skill_run_id
      and entry.event["type"] in {"skill_result_captured", "error", "stream_complete"}
    ] == durable_pair

  _run(case())


def test_failed_detach_retry_records_error_without_replacing_committed_outcome(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  async def case() -> None:
    log = AgentSessionLog(tmp_path / "sessions" / "detach-retry.jsonl")
    runner = _runner(log=log, provider=_ScriptedProvider([_text_turn("done")]))
    encode = log._encode_entry
    remaining_failures = 2

    def fail_completed_detach(entry) -> Any:
      nonlocal remaining_failures
      event = entry.event
      if event["type"] == "detach" and remaining_failures:
        remaining_failures -= 1
        raise OSError("completed detach cannot persist")
      return encode(entry)

    monkeypatch.setattr(log, "_encode_entry", fail_completed_detach)
    await runner.run(messages=[{"role": "user", "content": "Run the skill"}])
    assert await runner.wait_for_top_level_skill_settlement()
    entries, _ = await log.query(order="asc")
    live_pair = [
      entry.event for entry in runner._log.entries
      if entry.event["type"] in {"skill_result_captured", "stream_complete", "error"}
    ]
    assert [event["type"] for event in live_pair] == ["skill_result_captured", "stream_complete"]
    assert live_pair[0]["outcome"] == "success"
    assert entries[-1].event["type"] == "detach"
    assert entries[-1].event["reason"] == "persistence"
    assert "completed detach cannot persist" in entries[-1].event["error"]
    assert entries[-1].event["committed_terminal"] == live_pair[1]

  _run(case())


def test_conflicting_partial_result_blocks_before_recovery_effect(
  tmp_path: Path,
) -> None:
  stale_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="stale-conflicting-partial-result",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  fresh_lifecycle = TopLevelSkillLifecycleMetadata(
    skill_run_id="fresh-after-conflicting-partial-result",
    skill="fundamental-research",
    scope="ticker",
    ticker="PCTY",
    portfolio_id=None,
  )
  log = AgentSessionLog(
    path=tmp_path / "sessions" / "conflicting-partial-result.jsonl"
  )
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("must not run")]),
    lifecycle=fresh_lifecycle,
    policy=_policy(fresh_lifecycle),
    workspace_dir=tmp_path,
  )
  terminal = {
    "type": "stream_complete",
    "terminal_disposition": "completed",
    **stale_lifecycle.identity_fields(),
  }
  expected_result = _result_event(stale_lifecycle, terminal)
  conflicting_result = {
    **expected_result,
    "warnings": ["conflicting durable evidence"],
  }
  durable_result = _durable_writer_event(expected_result)
  durable_terminal = _durable_writer_event(terminal)
  _run(
    log.append(
      _top_level_started_event(
        stale_lifecycle,
        started_at=1.0,
      )
    )
  )
  _run(log.append(_durable_writer_event(conflicting_result)))
  control = run_control_root(tmp_path)
  control.mkdir(exist_ok=True)
  state_path = control / "state.json"
  state_path.write_bytes(b'{"state":"before"}\n')
  effect = TopLevelSkillCompletionEffectPlan.canonical_json_update(
    workspace_path=control,
    person=None,
    target_path=state_path,
    update=lambda _exists, _before: {"state": "after"},
  )
  admission = runner._top_level_skill_admission
  assert admission is not None
  SkillCompletionWal(log.path).store({
    "record_type": "intent",
    "skill_run_id": stale_lifecycle.skill_run_id,
    "lifecycle": stale_lifecycle.identity_fields(),
    "result": durable_result,
    "terminal": durable_terminal,
    "effect": effect.durable_payload(),
    "fence": admission.fence,
  })

  with pytest.raises(
    RuntimeError,
    match="Conflicting durable top-level lifecycle envelope",
  ):
    _run(
      runner.run(
        messages=[{"role": "user", "content": "Run fresh skill"}]
      )
    )

  assert state_path.read_bytes() == b'{"state":"before"}\n'


class _BlockingLifecycleLog(AgentSessionLog):
  def __init__(
    self,
    *args: Any,
    blocked_type: str,
    **kwargs: Any,
  ) -> None:
    super().__init__(*args, **kwargs)
    self.blocked_type = blocked_type
    self.append_entered = asyncio.Event()
    self.append_release = asyncio.Event()

  async def append(self, event: dict[str, Any]) -> Any:
    if event.get("type") == self.blocked_type:
      self.append_entered.set()
      await self.append_release.wait()
    return await super().append(event)


def test_cancellation_during_start_append_drains_owned_write(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log = _BlockingLifecycleLog(
      path=tmp_path / "sessions" / "cancel-start.jsonl",
      blocked_type="skill_run_started",
    )
    runner = _runner(
      log=log,
      provider=_ScriptedProvider([_text_turn("must not run")]),
    )
    task = asyncio.create_task(
      runner.run(
        messages=[{"role": "user", "content": "Run the skill"}]
      )
    )
    await asyncio.wait_for(log.append_entered.wait(), timeout=1.0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    log.append_release.set()
    with pytest.raises(asyncio.CancelledError):
      await asyncio.wait_for(task, timeout=1.0)

    entries, _ = await log.query(order="asc")
    types = [entry.event["type"] for entry in entries]
    assert types.count("skill_run_started") == 1
    assert types.count("skill_result_captured") == 1

  _run(_case())


class _BlockingProvider(_ScriptedProvider):
  def __init__(self) -> None:
    super().__init__([])
    self.stream_entered = asyncio.Event()

  async def stream(
    self,
    client: Any,
    params: dict[str, Any],
  ) -> AsyncGenerator[StreamEvent, Any]:
    _ = client, params
    self.stream_entered.set()
    await asyncio.Event().wait()
    yield StreamEvent(type="message_end", stop_reason="end_turn")


def test_repeated_cancellation_during_plan_drain_commits_once(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log = AgentSessionLog(
      path=tmp_path / "sessions" / "cancel-result.jsonl"
    )
    provider = _BlockingProvider()
    lifecycle = _metadata()
    plan_entered = asyncio.Event()
    plan_release = asyncio.Event()

    async def _prepare_completion(
      _event_log: Any,
      terminal_event: dict[str, Any],
    ) -> TopLevelSkillCompletionPlan:
      plan_entered.set()
      await plan_release.wait()
      return _completion_plan(
        _result_event(lifecycle, terminal_event),
        terminal_event,
      )

    runner = _runner(
      log=log,
      provider=provider,
      lifecycle=lifecycle,
      policy=TopLevelSkillResultPolicy(
        prepare_provider=lambda proposed: proposed,
        prepare_completion=_prepare_completion,
      ),
    )
    task = asyncio.create_task(
      runner.run(
        messages=[{"role": "user", "content": "Run the skill"}]
      )
    )
    try:
      await provider.stream_entered.wait()
      task.cancel()
      await plan_entered.wait()
      task.cancel()
      await asyncio.sleep(0)
      assert not task.done()
      plan_release.set()
      with pytest.raises(asyncio.CancelledError):
        await task
    finally:
      plan_release.set()
      task.cancel()
      await asyncio.gather(task, return_exceptions=True)

    entries, _ = await log.query(order="asc")
    types = [entry.event["type"] for entry in entries]
    assert types.count("skill_run_started") == 1
    assert types.count("skill_result_captured") == 1

  _run(asyncio.wait_for(_case(), timeout=60))


class _RequestParamsFailingProvider(_ScriptedProvider):
  def __init__(self, failure: Exception) -> None:
    super().__init__([])
    self.failure = failure

  def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
    _ = kwargs
    raise self.failure


@pytest.mark.parametrize(
  ("failure", "expected_error"),
  [
    (
      ValueError("bad request params"),
      "ValueError: ValueError('bad request params')",
    ),
    (TimeoutError(), "TimeoutError: TimeoutError()"),
  ],
  ids=["value_error", "timeout_error"],
)
def test_escaping_exception_closes_named_skill_with_its_type_and_text(
  tmp_path: Path,
  failure: Exception,
  expected_error: str,
) -> None:
  log = AgentSessionLog(path=tmp_path / "sessions" / "escaping.jsonl")
  event_log = EventLog()
  runner = _runner(
    log=log,
    provider=_RequestParamsFailingProvider(failure),
    event_log=event_log,
  )

  with pytest.raises(type(failure)):
    _run(runner.run(messages=[{"role": "user", "content": "Run the skill"}]))

  entries, _ = _run(log.query(order="asc"))
  durable_events = [entry.event for entry in entries]
  live_events = [entry.event for entry in event_log.entries]
  for events in (durable_events, live_events):
    terminals = [event for event in events if event["type"] == "error"]
    results = [
      event for event in events if event["type"] == "skill_result_captured"
    ]
    assert len(terminals) == 1 and len(results) == 1
    assert terminals[0]["error"] == expected_error
    assert terminals[0]["error_type"] == type(failure).__name__
    assert expected_error in results[0]["error"]



@pytest.mark.parametrize(
  ("field_name", "invalid_value", "message"),
  [
    ("exit_code", True, "non-negative integer"),
    ("exit_code", -1, "non-negative integer"),
    ("gate_code", 1, "must be a string"),
    ("gate_code", "SCENARIOS_BUILT", "must be one of"),
    ("gate_code", "proceed", "must be one of"),
    ("artifact_refs", "not-a-list", "must be a list"),
    ("artifact_refs", [1], "must be a string"),
    ("fms_results", ["not-a-mapping"], "must be a mapping"),
    ("cost_usd", -0.1, "finite and non-negative"),
    ("duration_s", float("inf"), "finite and non-negative"),
    ("compaction_count", True, "non-negative integer"),
    ("compaction_count", -1, "non-negative integer"),
  ],
)
def test_result_policy_payload_types_are_strict(
  field_name: str,
  invalid_value: Any,
  message: str,
) -> None:
  lifecycle = _metadata()
  event = _result_event(
    lifecycle,
    {"type": "stream_complete"},
  )
  event[field_name] = invalid_value

  with pytest.raises(RuntimeError, match=message):
    lifecycle.normalize_result_event(event)


def test_result_policy_retains_failed_door_rows_beside_a_clean_run() -> None:
  """A door's failure is the door's fact: the row survives, the run stands.

  Both the recoverable retry and the unrecoverable refusal are kept verbatim
  in ``fms_results``; the pipeline fails the stage on the door's own status.
  """

  lifecycle = _metadata()
  event = _result_event(
    lifecycle,
    {"type": "stream_complete"},
  )
  event["status"] = "applied"
  event["fms_results"] = [
    {
      "tool_name": "fms_report_idea_to_thesis",
      "status": "error",
      "error": {
        "recoverable": True,
        "message": "repair the judgment shape",
      },
    },
    {
      "tool_name": "fms_report_idea_to_thesis",
      "status": "error",
      "error": {
        "recoverable": False,
        "message": "write refused",
      },
    },
    {
      "tool_name": "fms_report_idea_to_thesis",
      "status": "applied",
      "artifact_ref": "artifacts/PCTY/idea-to-thesis/result.json",
    },
  ]

  normalized = lifecycle.normalize_result_event(event)

  assert normalized["outcome"] == "success"
  assert normalized["exit_code"] == 0
  assert normalized["fms_results"] == event["fms_results"]


def test_result_policy_rejects_unexpected_fields() -> None:
  lifecycle = _metadata()
  event = _result_event(
    lifecycle,
    {"type": "stream_complete"},
  )
  event["legacy_receipt"] = True

  with pytest.raises(RuntimeError, match="unexpected fields"):
    lifecycle.normalize_result_event(event)


def test_resume_preflight_accepts_assistant_transcript_tail(tmp_path: Path) -> None:
  """A parked stage's transcript can end on an assistant turn; the
  continuation resumes it without a fresh user message."""

  class _ResultPolicy:
    def prepare(self, proposed: Any) -> Any:
      return proposed

    async def prepare_system_prompt(self, proposed: Any) -> Any:
      return proposed

  lifecycle = _metadata()
  runner = object.__new__(AgentRunner)
  runner._top_level_skill_lifecycle = lifecycle
  runner._agent_session_log = AgentSessionLog(tmp_path / "session.jsonl")
  runner._role = "writer"
  runner._top_level_skill_result_policy = cast(
    Any, _ResultPolicy()
  )
  runner._skill_run_id = lifecycle.skill_run_id

  assistant_tail = {"role": "assistant", "content": [{"type": "text", "text": "partial"}]}
  resumed = runner._preflight_top_level_skill_run(
    [assistant_tail],
    [{"role": "user", "content": "start"}, assistant_tail],
  )
  assert resumed == assistant_tail

  user_tail = {"role": "user", "content": "continue"}
  resumed_user = runner._preflight_top_level_skill_run(
    [user_tail],
    [{"role": "user", "content": "start"}, user_tail],
  )
  assert resumed_user == user_tail

  with pytest.raises(RuntimeError, match="exactly one fresh incoming user message"):
    runner._preflight_top_level_skill_run(
      [assistant_tail],
      None,
    )
  with pytest.raises(RuntimeError, match="exactly one fresh incoming user message"):
    runner._preflight_top_level_skill_run(
      [{"role": "system", "content": "not a turn"}],
      [{"role": "user", "content": "start"}, {"role": "system", "content": "not a turn"}],
    )


def test_resume_assistant_tail_without_tool_use_builds_user_final_request(
  tmp_path: Path,
  caplog: pytest.LogCaptureFixture,
) -> None:
  """An assistant-tail resume with no pending tool call gets a durable user
  continuation so the Anthropic request is user-final. A tool_use tail is
  left for normalize_messages to close with a synthetic tool_result."""

  async def _case(
    name: str,
    tail: dict[str, Any],
    *,
    expect_nudge: str | None,
  ) -> None:
    log = AgentSessionLog(tmp_path / name / "session.jsonl")
    runner = _runner(log=log, provider=_ScriptedProvider([]))
    resume = [{"role": "user", "content": "start"}, tail]
    try:
      messages, _system, _committed = await runner._prepare_run_durable_context(
        [tail],
        None,
        resume_initial_messages=resume,
        top_level_user_input=None,
        selected_content_committed=True,
        runner_id=f"runner-{name}",
      )
    finally:
      runner._release_write_lease()
    if expect_nudge is None:
      assert messages == resume
    else:
      assert messages[:-1] == resume
      assert messages[-1] == {"role": "user", "content": expect_nudge, "origin": "runner"}
    users = [
      entry.event for entry in log.query_sync(event_types={"user_message"}, order="asc")[0]
    ]
    assert [(event["content"], event["origin"]) for event in users] == (
      [(expect_nudge, "runner")] if expect_nudge is not None else []
    )
    caplog.clear()
    caplog.set_level(logging.ERROR, logger="hank_model_transport.providers.anthropic")
    provider = AnthropicProvider()
    normalized = provider.normalize_messages(
      messages,
      provider.get_model_info("claude-opus-5-5"),
    )
    params = provider.build_request_params(
      model="claude-opus-5-5",
      messages=normalized,
      system_prompt="sys",
      tools=[],
      max_tokens=1024,
    )
    final = params["messages"][-1]
    assert final["role"] == "user"
    if expect_nudge == MAX_TOKENS_NUDGE:
      content = final["content"]
      text = content if isinstance(content, str) else content[0]["text"]
      assert text == MAX_TOKENS_NUDGE
    if expect_nudge is None:
      content = final["content"]
      assert isinstance(content, list)
      assert content[0]["type"] == "tool_result"
      assert not any(
        isinstance(message.get("content"), str)
        and message.get("content") in {
          MAX_TOKENS_NUDGE,
          "Continue from where you left off.",
        }
        for message in params["messages"]
      )
    assert "Anthropic cache breakpoint invariant failed" not in caplog.text

  async def _all() -> None:
    await _case(
      "max-tokens",
      {
        "role": "assistant",
        "content": [{"type": "text", "text": "partial"}],
        "stop_reason": "max_tokens",
      },
      expect_nudge=MAX_TOKENS_NUDGE,
    )
    await _case(
      "end-turn",
      {
        "role": "assistant",
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
      },
      expect_nudge="Continue from where you left off.",
    )
    await _case(
      "tool-use",
      {
        "role": "assistant",
        "content": [{
          "type": "tool_use",
          "id": "toolu_1",
          "name": "lookup",
          "input": {},
        }],
        "stop_reason": "tool_use",
      },
      expect_nudge=None,
    )

  _run(_all())


def test_projection_flag_changes_only_after_successful_append() -> None:
  runner = object.__new__(AgentRunner)
  runner._top_level_skill_started_projected = False
  runner._top_level_skill_result_projected = False
  event = build_skill_run_started_event(
    _metadata(),
    started_at=1.0,
  )

  def _fail_append(_event: dict[str, Any]) -> None:
    raise RuntimeError("live projection failed")

  runner._append = _fail_append  # type: ignore[method-assign]
  with pytest.raises(RuntimeError, match="live projection failed"):
    runner._project_top_level_skill_event(event)
  assert not runner._top_level_skill_started_projected

  projected: list[dict[str, Any]] = []
  runner._append = (  # type: ignore[method-assign]
    lambda projected_event: (
      projected.append(projected_event),
      SimpleNamespace(event=projected_event),
    )[1]
  )
  runner._project_top_level_skill_event(event)
  assert runner._top_level_skill_started_projected
  assert projected == [event]

  runner._top_level_skill_started_projected = False
  runner._append = lambda _event: None  # type: ignore[method-assign]
  with pytest.raises(RuntimeError, match="Live EventLog rejected"):
    runner._project_top_level_skill_event(event)
  assert not runner._top_level_skill_started_projected


class _ForgedStartWriterWrapperLog(AgentSessionLog):
  async def append(self, event: dict[str, Any]) -> Any:
    if event.get("type") == "skill_run_started":
      event = {
        **event,
        "role": "parent",
      }
    return await super().append(event)


def test_top_level_start_requires_exact_writer_acknowledgement(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log = _ForgedStartWriterWrapperLog(
      path=tmp_path / "sessions" / "forged-start-wrapper.jsonl"
    )
    runner = _runner(
      log=log,
      provider=_ScriptedProvider([_text_turn("unused")]),
    )
    runner._runner_id = "runner-forged-start"
    runner._role = "writer"
    runner._sub_agent_id = None
    event = {
      **build_skill_run_started_event(
        _metadata(),
        started_at=1.0,
      ),
      "lifecycle_origin": "top_level",
    }
    try:
      with pytest.raises(RuntimeError, match="envelope mismatch"):
        await runner._persist_top_level_skill_started(event)
    finally:
      admission = runner._top_level_skill_admission
      assert admission is not None
      admission.release()

  _run(_case())


def test_child_skill_durable_confirmer_requires_exact_whole_envelope(
  tmp_path: Path,
) -> None:
  async def _case() -> None:
    log = AgentSessionLog(
      path=tmp_path / "sessions" / "child-confirm.jsonl"
    )
    runner = object.__new__(AgentRunner)
    runner._agent_session_log = log
    runner._runner_id = "runner-child-confirm"
    runner._role = "parent"
    runner._sub_agent_id = None
    runner._last_durable_seq = 0
    event = build_skill_run_started_event(
      _metadata(),
      started_at=1.0,
    )

    await runner._append_durable_event(event)
    confirmed = await runner._confirm_durable_skill_event(event)

    assert confirmed is not None
    assert confirmed["runner_id"] == "runner-child-confirm"
    assert confirmed["role"] == "parent"
    assert confirmed["event_schema_version"] == EVENT_SCHEMA_VERSION
    mutated = {
      **event,
      "ts": 2.0,
    }
    with pytest.raises(RuntimeError, match="envelope mismatch"):
      await runner._confirm_durable_skill_event(mutated)

  _run(_case())


def test_admission_fence_generation_is_durable_and_monotonic(
  tmp_path: Path,
) -> None:
  log_path = tmp_path / "sessions" / "generation.jsonl"
  log_path.parent.mkdir(parents=True)
  log_path.write_text("", encoding="utf-8")

  first = TopLevelSkillAdmission.acquire(log_path)
  assert first.lease_generation == 1
  assert len(bytes.fromhex(first.lease_owner_token)) == 32
  assert stat.S_IMODE(first.write_lease_path.stat().st_mode) == 0o600
  assert first.lease_fence_bytes == first.write_lease_path.stat().st_size
  first.release()
  assert first.release() is False
  assert first.release_count == 1

  second = TopLevelSkillAdmission.acquire(log_path)
  try:
    assert second.lease_generation == 2
    assert second.lease_owner_token != first.lease_owner_token
    second.validate_fence()
    # GP61: the fence grows by one line per admission and is measured, not capped.
    assert second.lease_fence_bytes == second.write_lease_path.stat().st_size
    assert second.lease_fence_bytes > first.lease_fence_bytes
  finally:
    second.release()


@pytest.mark.parametrize("unsafe_kind", ["hardlink", "writable"])
def test_admission_rejects_unsafe_existing_session_log_before_lease(
  tmp_path: Path,
  unsafe_kind: str,
) -> None:
  log_path = tmp_path / "sessions" / "unsafe.jsonl"
  log_path.parent.mkdir(parents=True)
  if unsafe_kind == "hardlink":
    source = tmp_path / "source.jsonl"
    source.write_text("", encoding="utf-8")
    os.link(source, log_path)
  else:
    log_path.write_text("", encoding="utf-8")
    log_path.chmod(0o622)

  with pytest.raises(RuntimeError):
    TopLevelSkillAdmission.acquire(log_path)

  assert not log_path.with_name(
    f"{log_path.name}.write_lease"
  ).exists()


def test_admission_rejects_ancestor_symlink_without_outside_lease(
  tmp_path: Path,
) -> None:
  base = tmp_path / "sessions"
  log_path = base / "web" / "session.jsonl"
  log_path.parent.mkdir(parents=True)
  log_path.write_text("", encoding="utf-8")

  displaced = tmp_path / "sessions.displaced"
  base.rename(displaced)
  outside_base = tmp_path / "outside-sessions"
  outside_parent = outside_base / "web"
  outside_parent.mkdir(parents=True)
  base.symlink_to(outside_base, target_is_directory=True)

  with pytest.raises(RuntimeError):
    TopLevelSkillAdmission.acquire(log_path)

  assert tuple(outside_parent.iterdir()) == ()


@pytest.mark.parametrize("operation", ["validate", "transfer"])
def test_admission_rejects_ancestor_rebinding_after_acquire(
  tmp_path: Path,
  operation: str,
) -> None:
  base = tmp_path / "sessions"
  log_path = base / "web" / "session.jsonl"
  log = AgentSessionLog(log_path)
  admission = TopLevelSkillAdmission.acquire(log_path)

  displaced = tmp_path / "sessions.displaced"
  base.rename(displaced)
  outside_base = tmp_path / "outside-sessions"
  outside_parent = outside_base / "web"
  outside_parent.mkdir(parents=True)
  displaced_log = displaced / "web" / log_path.name
  displaced_lease = displaced_log.with_name(
    f"{displaced_log.name}.write_lease"
  )
  displaced_log.rename(outside_parent / displaced_log.name)
  displaced_lease.rename(outside_parent / displaced_lease.name)
  base.symlink_to(outside_base, target_is_directory=True)

  try:
    with pytest.raises(RuntimeError):
      if operation == "validate":
        admission.validate_fence()
      else:
        admission.transfer(session_log=log)
    assert admission.state == "held"
  finally:
    admission.release()


def test_session_log_rotation_under_held_admission_settles_the_skill(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # The run's own appends cross the active-log cap: rotation moves the
  # admitted inode into a manifest segment and binds a new active file
  # while the top-level admission holds the lease. Settlement must commit.
  monkeypatch.setenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", "1")
  log = AgentSessionLog(path=tmp_path / "sessions" / "rotating.jsonl")
  log.append_sync({"type": "prior_run"})
  admitted = log.path.stat()
  runner = _runner(log=log, provider=_ScriptedProvider([_text_turn("done")]))

  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run the skill"}],
      system_prompt="system prompt",
    )
  )

  active = log.path.stat()
  assert (active.st_dev, active.st_ino) != (admitted.st_dev, admitted.st_ino)
  assert (admitted.st_dev, admitted.st_ino) in {
    (segment.st_dev, segment.st_ino)
    for segment in (
      path.stat() for path in log.segments_dir.glob("*.jsonl")
    )
  }
  entries, _ = _run(log.query(order="asc"))
  assert [entry.event["type"] for entry in entries].count(
    "skill_result_captured"
  ) == 1
  assert runner.committed_top_level_skill_result_event is not None


@pytest.mark.parametrize("custody", ["held", "transferred"])
def test_admission_rejects_foreign_session_log_replacement(
  tmp_path: Path,
  custody: str,
) -> None:
  log = AgentSessionLog(path=tmp_path / "sessions" / "replaced.jsonl")
  log.append_sync({"type": "private"})
  if custody == "held":
    admission = TopLevelSkillAdmission.acquire(log.path)
  else:
    runner = _runner(log=log, provider=_ScriptedProvider([]))
    admission = runner._top_level_skill_admission
    assert admission is not None
    assert admission.state == "transferred"
  log.path.rename(log.path.with_name("replaced.displaced.jsonl"))
  log.path.write_bytes(b"")
  log.path.chmod(0o600)

  try:
    with pytest.raises(
      RuntimeError,
      match="log identity changed|active identity was displaced",
    ):
      admission.validate_fence()
  finally:
    admission.release()


def test_settlement_fence_waits_out_a_rotation_in_progress(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  # A rotating append has renamed the active inode into a segment but has
  # not yet created the new active file when settlement checks the fence.
  # The fence must see the rotation whole, not a missing or displaced log.
  monkeypatch.setenv("AGENT_SESSION_LOG_MAX_ACTIVE_BYTES", "1")
  log = AgentSessionLog(path=tmp_path / "sessions" / "mid-rotation.jsonl")
  log.append_sync({"type": "prior_run"})
  runner = _runner(log=log, provider=_ScriptedProvider([]))
  admission = runner._top_level_skill_admission
  assert admission is not None
  in_rotation = threading.Event()
  resume = threading.Event()
  progressed = threading.Event()
  append_errors: list[BaseException] = []
  fence_errors: list[BaseException] = []
  bind_active = log._create_or_bind_active_storage

  def pause_before_new_active(*, allow_identity_change: bool = False) -> None:
    if allow_identity_change:
      in_rotation.set()
      assert resume.wait(timeout=10)
    bind_active(allow_identity_change=allow_identity_change)

  def rotating_append() -> None:
    try:
      log.append_sync({"type": "rotating"})
    except BaseException as exc:
      append_errors.append(exc)

  def settlement_fence() -> None:
    try:
      runner._require_top_level_writer_lease_fence()
    except BaseException as exc:
      fence_errors.append(exc)
    finally:
      progressed.set()

  append_thread = threading.Thread(target=rotating_append)
  fence_thread = threading.Thread(target=settlement_fence)
  real_flock = fcntl.flock

  def observed_flock(fd: Any, operation: int) -> None:
    # The fence reaching the log's lock is progress: it now waits for the
    # rotation, which is resumed only after this point.
    if threading.current_thread() is fence_thread:
      progressed.set()
    real_flock(fd, operation)

  monkeypatch.setattr(log, "_create_or_bind_active_storage", pause_before_new_active)
  monkeypatch.setattr(fcntl, "flock", observed_flock)
  try:
    append_thread.start()
    assert in_rotation.wait(timeout=10)
    assert not log.path.exists()
    fence_thread.start()
    assert progressed.wait(timeout=10)
    resume.set()
    append_thread.join(timeout=10)
    fence_thread.join(timeout=10)
    assert not append_thread.is_alive()
    assert not fence_thread.is_alive()

    assert append_errors == []
    assert fence_errors == []
    assert len(tuple(log.segments_dir.glob("*.jsonl"))) == 1
  finally:
    resume.set()
    admission.release()


@pytest.mark.parametrize("unsafe_kind", ["symlink", "hardlink", "writable"])
def test_admission_rejects_unsafe_existing_lease_without_repair(
  tmp_path: Path,
  unsafe_kind: str,
) -> None:
  log_path = tmp_path / "sessions" / "unsafe-lease.jsonl"
  log_path.parent.mkdir(parents=True)
  lease_path = log_path.with_name(f"{log_path.name}.write_lease")
  source = tmp_path / "lease-source"
  source.write_text("", encoding="utf-8")
  source.chmod(0o600)
  if unsafe_kind == "symlink":
    lease_path.symlink_to(source)
  elif unsafe_kind == "hardlink":
    os.link(source, lease_path)
  else:
    lease_path.write_text("", encoding="utf-8")
    lease_path.chmod(0o622)

  with pytest.raises((OSError, RuntimeError)):
    TopLevelSkillAdmission.acquire(log_path)

  if unsafe_kind == "writable":
    assert stat.S_IMODE(lease_path.stat().st_mode) == 0o622


def test_completion_wal_is_private_checksummed_and_exact(
  tmp_path: Path,
) -> None:
  log_path = tmp_path / "sessions" / "wal.jsonl"
  log_path.parent.mkdir(parents=True)
  wal = SkillCompletionWal(log_path)

  stored = wal.store(_wal_intent_record())

  assert wal.load() == stored
  assert stored["checksum"].startswith("sha256:")
  assert stat.S_IMODE(wal.directory_path.stat().st_mode) == 0o700
  assert stat.S_IMODE(
    (wal.directory_path / "completion.json").stat().st_mode
  ) == 0o600


def _persist_business_model_envelope(index: int) -> dict[str, Any]:
  """One ``fms_persist_business_model`` door envelope in its recorded shape.

  Pipeline c858d8472b7e, stage business-model-construction (R27): each
  commit door answer carried ~2.5 MB of ``readback`` -- the acceptance handoff
  (62 sources) once under ``typed_outputs`` and again under ``provenance`` --
  and the run captured five of them in ``fms_results``.
  """
  acceptance = {
    "handoff": {
      "artifact": {
        "sources": [
          {
            "source_id": f"src-{index}-{source}",
            "excerpts": [{"text": "e" * 18_000}],
            "text": "t" * 18_000,
          }
          for source in range(62)
        ],
      },
    },
  }
  return {
    "status": "ok",
    "subcommand": "persist_business_model",
    "mutation_mode": "commit",
    "ticker": "CTAS",
    "gate_code": "PROCEED",
    "tool_name": "fms_persist_business_model",
    "readback": {
      "typed_outputs": {"acceptance": acceptance},
      "provenance": {"acceptance": acceptance},
    },
  }


def test_completion_wal_stages_a_result_carrying_every_door_envelope(
  tmp_path: Path,
) -> None:
  log_path = tmp_path / "sessions" / "wal-large-result.jsonl"
  log_path.parent.mkdir(parents=True)
  wal = SkillCompletionWal(log_path)
  record = _wal_intent_record()
  record["result"] = {
    "type": "skill_result_captured",
    "fms_results": [_persist_business_model_envelope(i) for i in range(5)],
  }
  assert len(json.dumps(record)) > 10 * 1024 * 1024

  stored = wal.store(record)

  assert wal.load() == stored
  assert len(stored["result"]["fms_results"]) == 5


def test_top_level_commit_keeps_a_result_carrying_every_door_envelope(
  tmp_path: Path,
) -> None:
  log = AgentSessionLog(path=tmp_path / "sessions" / "large-result.jsonl")
  lifecycle = _metadata()
  envelopes = [_persist_business_model_envelope(i) for i in range(5)]
  policy = TopLevelSkillResultPolicy(
    prepare_provider=lambda proposed_prompt: proposed_prompt,
    prepare_completion=lambda _event_log, terminal_event: _completion_plan(
      {
        **_result_event(lifecycle, terminal_event),
        "fms_results": envelopes,
      },
      terminal_event,
    ),
  )
  runner = _runner(
    log=log,
    provider=_ScriptedProvider([_text_turn("done")]),
    lifecycle=lifecycle,
    policy=policy,
  )

  _run(
    runner.run(
      messages=[{"role": "user", "content": "Run the skill"}],
      system_prompt="system prompt",
    )
  )

  entries, _ = _run(log.query(order="asc"))
  result = next(
    entry.event
    for entry in entries
    if entry.event["type"] == "skill_result_captured"
  )
  assert result["fms_results"] == envelopes
  settled = SkillCompletionWal(log.path).load()
  assert settled is not None
  assert settled["record_type"] == "settled"


def test_completion_wal_rejects_dangling_directory_symlink(
  tmp_path: Path,
) -> None:
  log_path = tmp_path / "sessions" / "dangling.jsonl"
  log_path.parent.mkdir(parents=True)
  wal = SkillCompletionWal(log_path)
  wal.directory_path.symlink_to(tmp_path / "missing-target")

  with pytest.raises(OSError):
    wal.load()


def test_completion_wal_does_not_overwrite_corrupt_existing_record(
  tmp_path: Path,
) -> None:
  log_path = tmp_path / "sessions" / "corrupt.jsonl"
  log_path.parent.mkdir(parents=True)
  wal = SkillCompletionWal(log_path)
  wal.directory_path.mkdir(mode=0o700)
  record_path = wal.directory_path / "completion.json"
  record_path.write_text("{broken", encoding="utf-8")
  record_path.chmod(0o600)

  with pytest.raises(SkillCompletionWalCorruptError):
    wal.store(_wal_intent_record())

  assert record_path.read_text(encoding="utf-8") == "{broken"


def test_completion_wal_fsync_failure_leaves_blocking_temp_remnant(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  log_path = tmp_path / "sessions" / "fsync.jsonl"
  log_path.parent.mkdir(parents=True)
  wal = SkillCompletionWal(log_path)
  wal.store(_wal_intent_record())
  real_fsync = completion_wal_module.os.fsync
  calls = 0

  def _fail_first_fsync(fd: int) -> None:
    nonlocal calls
    calls += 1
    if calls == 1:
      raise OSError("injected temp fsync failure")
    real_fsync(fd)

  monkeypatch.setattr(completion_wal_module.os, "fsync", _fail_first_fsync)
  with pytest.raises(OSError, match="injected"):
    wal.store(_wal_settled_record())

  with pytest.raises(
    SkillCompletionWalCorruptError,
    match="crash-remnant",
  ):
    wal.load()


def test_completion_wal_post_rename_failure_recovers_new_exact_record(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  log_path = tmp_path / "sessions" / "rename.jsonl"
  log_path.parent.mkdir(parents=True)
  wal = SkillCompletionWal(log_path)
  wal.store(_wal_intent_record())
  real_rename = completion_wal_module.os.rename

  def _rename_then_fail(*args: Any, **kwargs: Any) -> None:
    real_rename(*args, **kwargs)
    raise OSError("injected post-rename failure")

  monkeypatch.setattr(
    completion_wal_module.os,
    "rename",
    _rename_then_fail,
  )
  with pytest.raises(OSError, match="post-rename"):
    wal.store(_wal_settled_record())

  loaded = wal.load()
  assert loaded is not None
  assert loaded["record_type"] == "settled"


def test_completion_effect_is_cas_idempotent_and_supports_json_null(
  tmp_path: Path,
) -> None:
  workspace = tmp_path / "workspace"
  target = workspace / "state" / "result.json"
  target.parent.mkdir(parents=True)
  plan = TopLevelSkillCompletionEffectPlan.canonical_json_update(
    workspace_path=workspace,
    person=None,
    target_path=target,
    update=lambda _exists, _before: None,
  )
  payload = plan.durable_payload()

  assert apply_completion_effect(
    payload,
    expected_workspace=workspace,
    expected_person=None,
  ) == "applied"
  assert json.loads(target.read_text(encoding="utf-8")) is None
  assert apply_completion_effect(
    payload,
    expected_workspace=workspace,
    expected_person=None,
  ) == "already_applied"


def test_completion_effect_rejects_cas_conflict_without_overwrite(
  tmp_path: Path,
) -> None:
  workspace = tmp_path / "workspace"
  target = workspace / "state" / "result.json"
  target.parent.mkdir(parents=True)
  target.write_text('{"version":1}\n', encoding="utf-8")
  plan = TopLevelSkillCompletionEffectPlan.canonical_json_update(
    workspace_path=workspace,
    person=None,
    target_path=target,
    update=lambda _exists, _before: {"version": 2},
  )
  target.write_text('{"version":3}\n', encoding="utf-8")

  with pytest.raises(SkillCompletionEffectConflict):
    apply_completion_effect(
      plan.durable_payload(),
      expected_workspace=workspace,
      expected_person=None,
    )

  assert json.loads(target.read_text(encoding="utf-8")) == {
    "version": 3,
  }




@pytest.mark.parametrize("closure_fault", [None, "persistence", "cancellation"])
def test_recovery_preserves_awaiting_approval_skill_without_final_settlement(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  closure_fault: str | None,
) -> None:
  from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark
  from agent_gateway.tool_policy_registry import PreparedToolCall

  async def case() -> None:
    path = tmp_path / "sessions" / "parked-skill.jsonl"
    log = AgentSessionLog(path)
    lifecycle = _metadata()
    event_log = EventLog()
    prepared_terminals: list[dict[str, Any]] = []
    control = run_control_root(tmp_path)
    control.mkdir(exist_ok=True)
    state_path = control / "skill-state.json"
    state_path.write_text('{"status":"open"}\n', encoding="utf-8")

    def prepare_completion(
      _event_log: EventLog, terminal: dict[str, Any],
    ) -> TopLevelSkillCompletionPlan:
      prepared_terminals.append(dict(terminal))
      result = _result_event(lifecycle, terminal)
      return _completion_plan(
        result,
        terminal,
        effect=TopLevelSkillCompletionEffectPlan.canonical_json_update(
          workspace_path=control,
          person=None,
          target_path=state_path,
          update=lambda _exists, _before: {"status": result["outcome"]},
        ),
      )

    park = ApprovalPark(
      job_id="retained-root-job",
      original_tool_call_id="retained-original-call",
      approval_id="retained-approval",
      nonce="private-park-nonce",
      root_turn_id="turn:retained-root",
    )

    async def unexecuted_lookup(
      _tool_input: dict[str, Any], **_kwargs: Any,
    ) -> Any:
      raise AssertionError("the parked original call executed")

    dispatcher = _make_dispatcher(
      event_log=event_log,
      local_tool_handlers={"lookup": unexecuted_lookup},
    )

    async def parked_dispatch(
      tool_call_id: str,
      tool_name: str,
      prepared_call: PreparedToolCall,
      **_kwargs: Any,
    ) -> Any:
      assert tool_call_id == park.original_tool_call_id
      assert tool_name == "lookup"
      assert type(prepared_call) is PreparedToolCall
      assert prepared_call.materialize_input() == {"query": "AAPL"}
      raise park

    # The producer's control is the input to this consumer test; the actual
    # runner, journal settlement, named-skill policy and recovery remain live.
    monkeypatch.setattr(dispatcher, "dispatch_prepared", parked_dispatch)
    runner = _runner(
      log=log,
      provider=_ScriptedProvider([
        _tool_turn(tool_id=park.original_tool_call_id),
      ]),
      event_log=event_log,
      dispatcher=dispatcher,
      lifecycle=lifecycle,
      policy=TopLevelSkillResultPolicy(
        prepare_provider=lambda proposed: proposed,
        prepare_completion=prepare_completion,
      ),
      workspace_dir=tmp_path,
    )
    persistence_failure = OSError("actual park recap/detach persistence failed")
    if closure_fault == "persistence":
      append_pair = log.append_terminal_pair_sync

      def fail_park_detach(
        recap: dict[str, Any], detach: dict[str, Any],
      ) -> Any:
        if detach.get("reason") == "awaiting_approval":
          raise persistence_failure
        return append_pair(recap, detach)

      monkeypatch.setattr(log, "append_terminal_pair_sync", fail_park_detach)
    elif closure_fault == "cancellation":
      async def cancel_before_closure(**_kwargs: Any) -> Any:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        await asyncio.sleep(0)
        raise AssertionError("owner cancellation was not delivered")

      monkeypatch.setattr(runner._aggregator, "snapshot", cancel_before_closure)

    run_task = asyncio.create_task(runner.run(
      messages=[{"role": "user", "content": "Run the named skill"}],
    ))
    if closure_fault == "cancellation":
      with pytest.raises(asyncio.CancelledError):
        await run_task
    elif closure_fault == "persistence":
      with pytest.raises(OSError) as failure:
        await run_task
      assert failure.value is persistence_failure
    else:
      await run_task

    initial_entries, _ = await log.query(order="asc")
    original_records = [
      entry.event for entry in initial_entries
      if entry.event.get("runner_id") == runner._runner_id
    ]
    original_start = next(
      entry for entry in initial_entries
      if entry.event.get("type") == "skill_run_started"
    )
    original_detach = next(
      entry for entry in initial_entries
      if entry.event.get("type") == "detach"
    )
    if closure_fault is None:
      assert runner._approval_park is park
    else:
      assert runner._approval_park is None
    if closure_fault == "cancellation":
      assert len(prepared_terminals) == 1
      assert json.loads(state_path.read_text(encoding="utf-8")) == {"status": "error"}
      assert original_detach.event["reason"] == "cancelled"
    else:
      assert prepared_terminals == []
      assert json.loads(state_path.read_text(encoding="utf-8")) == {"status": "open"}
      assert SkillCompletionWal(path).load() is None
      awaiting = next(
        entry for entry in initial_entries
        if entry.event.get("terminal_disposition") == "awaiting_approval"
      )
      assert original_start.seq < awaiting.seq < original_detach.seq
      assert awaiting.event["usage"]["input_tokens"] == 10
      assert awaiting.event["usage"]["output_tokens"] == 3
      assert awaiting.event["job_id"] == park.job_id
      assert awaiting.event["root_turn_id"] == park.root_turn_id
      assert "skill_run_id" not in awaiting.event
      assert "nonce" not in awaiting.event
      if closure_fault == "persistence":
        assert original_detach.event["reason"] == "error"
        assert any(
          entry.event.get("type") == "error"
          and "actual park recap/detach persistence failed" in entry.event.get("error", "")
          and awaiting.seq < entry.seq < original_detach.seq
          for entry in initial_entries
        )
      else:
        assert original_detach.event["reason"] == "awaiting_approval"
        assert not any(
          event["type"] in {
            "skill_result_captured", "error", "interrupted", "tool_call_interrupted",
          }
          for event in original_records
        )

    # A supported unrelated turn uses a fresh runner and a cold journal handle,
    # completing its own real named result while the old approval remains open.
    fresh_lifecycle = TopLevelSkillLifecycleMetadata(
      skill_run_id="unrelated-fresh-skill",
      skill=lifecycle.skill,
      scope=lifecycle.scope,
      ticker=lifecycle.ticker,
    )
    fresh_events = EventLog()
    fresh = _runner(
      log=AgentSessionLog(path),
      provider=_ScriptedProvider([_text_turn("Unrelated skill finished")]),
      event_log=fresh_events,
      lifecycle=fresh_lifecycle,
      policy=_policy(fresh_lifecycle),
      workspace_dir=tmp_path,
    )
    await fresh.run(messages=[{"role": "user", "content": "Run unrelated work"}])
    assert fresh._runner_id != runner._runner_id
    fresh_result = fresh.committed_top_level_skill_result_event
    assert fresh_result is not None
    assert fresh_result["outcome"] == "success"
    fresh_terminal = next(
      entry.event for entry in fresh_events.entries
      if entry.event.get("type") == "stream_complete"
    )
    assert fresh_terminal["usage"]["input_tokens"] == 12
    assert fresh_terminal["usage"]["output_tokens"] == 5
    after_entries, _ = await AgentSessionLog(path).query(order="asc")
    after_original = [
      entry.event for entry in after_entries
      if entry.event.get("runner_id") == runner._runner_id
    ]
    if closure_fault is None:
      assert after_original == original_records
      assert json.loads(state_path.read_text(encoding="utf-8")) == {"status": "open"}
    else:
      final_results = [
        entry.event for entry in after_entries
        if entry.event.get("type") == "skill_result_captured"
        and entry.event.get("skill_run_id") == lifecycle.skill_run_id
      ]
      assert len(final_results) == 1
      assert final_results[0]["outcome"] == "error"
      assert final_results[0]["exit_code"] == 1
    wal_before = SkillCompletionWal(path).load()
    assert wal_before is not None
    assert wal_before["record_type"] == "settled"
    assert wal_before["skill_run_id"] == fresh_lifecycle.skill_run_id
    journal_before = path.read_bytes()
    state_before = state_path.read_bytes()
    for index in range(2):
      cold_lifecycle = TopLevelSkillLifecycleMetadata(
        skill_run_id=f"cold-reader-{index}",
        skill=lifecycle.skill,
        scope=lifecycle.scope,
        ticker=lifecycle.ticker,
      )
      cold = _runner(
        log=AgentSessionLog(path),
        provider=_ScriptedProvider([]),
        lifecycle=cold_lifecycle,
        policy=_policy(cold_lifecycle),
        workspace_dir=tmp_path,
      )
      try:
        await cold._acquire_writer_lease_and_recover()
      finally:
        cold._release_write_lease()
      assert path.read_bytes() == journal_before
      assert state_path.read_bytes() == state_before
      assert SkillCompletionWal(path).load() == wal_before
    assert len(prepared_terminals) == (1 if closure_fault == "cancellation" else 0)

  _run(case())


@pytest.mark.parametrize("failure_stage", [None, "append", "readback", "recap_detach"])
def test_named_approval_park_completes_physical_settlement_handshake(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  failure_stage: str | None,
) -> None:
  from agent_gateway.autonomous import run_session
  from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark
  from agent_gateway.tool_policy_registry import PreparedToolCall

  async def case() -> None:
    log = AgentSessionLog(tmp_path / "sessions" / "park-handshake.jsonl")
    event_log = EventLog()
    lifecycle = _metadata()
    park = ApprovalPark(
      job_id="admitted-handshake-job",
      original_tool_call_id="original-handshake-call",
      approval_id="public-handshake-approval",
      nonce="private-handshake-nonce",
      root_turn_id="turn:admitted-handshake",
    )
    preparation_calls: list[dict[str, Any]] = []
    control = run_control_root(tmp_path)
    control.mkdir(exist_ok=True)
    state_path = control / "named-skill-state.json"
    state_path.write_text('{"state":"open"}\n', encoding="utf-8")

    def prepare_completion(
      _event_log: EventLog, terminal: dict[str, Any],
    ) -> TopLevelSkillCompletionPlan:
      preparation_calls.append(dict(terminal))
      return _completion_plan(
        _result_event(lifecycle, terminal),
        terminal,
        effect=TopLevelSkillCompletionEffectPlan.canonical_json_update(
          workspace_path=control,
          person=None,
          target_path=state_path,
          update=lambda _exists, _before: {"state": "final"},
        ),
      )

    async def unexecuted_lookup(
      _tool_input: dict[str, Any], **_kwargs: Any,
    ) -> Any:
      raise AssertionError("the original parked call executed")

    dispatcher = _make_dispatcher(
      event_log=event_log,
      local_tool_handlers={"lookup": unexecuted_lookup},
    )

    async def parked_dispatch(
      tool_call_id: str,
      tool_name: str,
      prepared_call: PreparedToolCall,
      **_kwargs: Any,
    ) -> Any:
      assert tool_call_id == park.original_tool_call_id
      assert tool_name == "lookup"
      assert type(prepared_call) is PreparedToolCall
      assert prepared_call.materialize_input() == {"query": "AAPL"}
      raise park

    monkeypatch.setattr(dispatcher, "dispatch_prepared", parked_dispatch)
    runner = _runner(
      log=log,
      provider=_ScriptedProvider([
        _tool_turn(tool_id=park.original_tool_call_id),
      ]),
      event_log=event_log,
      dispatcher=dispatcher,
      lifecycle=lifecycle,
      policy=TopLevelSkillResultPolicy(
        prepare_provider=lambda proposed: proposed,
        prepare_completion=prepare_completion,
      ),
      workspace_dir=tmp_path,
    )
    append_sync = log.append_sync
    query_sync = log.query_sync
    append_pair = log.append_terminal_pair_sync
    persistence_failure = OSError(
      "actual handshake terminal append failed"
      if failure_stage == "append"
      else "actual handshake recap/detach append failed"
    )

    def append_with_fault(event: dict[str, Any]) -> Any:
      if failure_stage == "append" and (
        event.get("terminal_disposition") == "awaiting_approval"
      ):
        raise persistence_failure
      return append_sync(event)

    def readback_with_fault(**kwargs: Any) -> Any:
      entries, cursor = query_sync(**kwargs)
      if failure_stage == "readback" and (
        kwargs.get("after_seq") is not None
        and kwargs.get("after_seq") == kwargs.get("before_seq")
        and entries
        and entries[0].event.get("terminal_disposition") == "awaiting_approval"
      ):
        return [], cursor
      return entries, cursor

    def pair_with_fault(
      recap: dict[str, Any], detach: dict[str, Any],
    ) -> Any:
      if failure_stage == "recap_detach" and (
        detach.get("reason") == "awaiting_approval"
      ):
        raise persistence_failure
      return append_pair(recap, detach)

    monkeypatch.setattr(log, "append_sync", append_with_fault)
    monkeypatch.setattr(log, "query_sync", readback_with_fault)
    monkeypatch.setattr(log, "append_terminal_pair_sync", pair_with_fault)
    assert runner.top_level_skill_enrolled
    session_task = asyncio.create_task(run_session(
      runner,
      event_log,
      initial_message="Run a named skill until its human door",
      system_prompt=None,
    ))
    if failure_stage is None:
      output = await asyncio.wait_for(session_task, timeout=10)
      assert output.error is None
      assert output.usage["input_tokens"] == 10
      assert output.usage["output_tokens"] == 3
      assert await runner.wait_for_top_level_skill_settlement()
      assert runner._approval_park is park
    else:
      expected_type = RuntimeError if failure_stage == "readback" else OSError
      with pytest.raises(expected_type) as failure:
        await asyncio.wait_for(session_task, timeout=10)
      if failure_stage == "readback":
        assert str(failure.value) == "Durable approval park terminal readback is missing"
      else:
        assert failure.value is persistence_failure
      assert failure.value is runner._top_level_skill_settlement_error
      with pytest.raises(expected_type) as published:
        await runner.wait_for_top_level_skill_settlement()
      assert published.value is failure.value
      assert runner._approval_park is None
    assert session_task.done() and not session_task.cancelled()
    assert runner._top_level_skill_settlement_complete.is_set()
    assert runner._write_lease_file is None
    assert runner._top_level_skill_detach_committed
    assert runner.committed_top_level_skill_result_event is None
    assert runner._top_level_skill_result_event is None
    assert runner._top_level_skill_completion_effect_plan is None
    assert not runner._top_level_skill_result_committed
    assert preparation_calls == []
    assert json.loads(state_path.read_text(encoding="utf-8")) == {"state": "open"}
    assert SkillCompletionWal(log.path).load() is None

    # Reacquire the real writer lock only after the enrolled journey's existing
    # physical handshake, rather than substituting a lease-status fixture.
    admission = TopLevelSkillAdmission.acquire(log.path)
    assert admission.release()
    entries, _ = query_sync(order="asc")
    events = [entry.event for entry in entries]
    assert not any(event["type"] == "skill_result_captured" for event in events)
    assert events[-2]["type"] == "session_recap"
    assert events[-1]["type"] == "detach"
    terminal = runner._terminal_closure_event
    assert terminal is not None
    if failure_stage is None:
      assert terminal["terminal_disposition"] == "awaiting_approval"
      assert terminal["job_id"] == park.job_id
      assert terminal["root_turn_id"] == park.root_turn_id
      assert "nonce" not in terminal
      assert events[-1]["reason"] == "awaiting_approval"
      assert not any(
        event["type"] in {"error", "interrupted", "tool_call_interrupted"}
        for event in events
      )
    else:
      assert terminal["type"] == "error"
      assert terminal["reason"] == "persistence"
      assert events[-1]["reason"] == "error"

  _run(case())


def test_recovery_reconciles_awaiting_terminal_without_recap_detach(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from agent_gateway.tool_dispatcher_approval_lifecycle import ApprovalPark
  from agent_gateway.tool_policy_registry import PreparedToolCall
  import uuid

  async def case() -> None:
    producer_log = AgentSessionLog(tmp_path / "producer" / "session.jsonl")
    lifecycle = _metadata()
    events = EventLog()
    park = ApprovalPark(
      job_id="incomplete-park-job",
      original_tool_call_id="incomplete-park-call",
      approval_id="incomplete-park-approval",
      nonce="private-incomplete-park-nonce",
      root_turn_id="turn:incomplete-park",
    )
    async def unexecuted_lookup(
      _tool_input: dict[str, Any], **_kwargs: Any,
    ) -> Any:
      raise AssertionError("the original parked call executed")

    dispatcher = _make_dispatcher(
      event_log=events,
      local_tool_handlers={"lookup": unexecuted_lookup},
    )

    async def parked_dispatch(
      tool_call_id: str,
      tool_name: str,
      prepared_call: PreparedToolCall,
      **_kwargs: Any,
    ) -> Any:
      assert tool_call_id == park.original_tool_call_id
      assert tool_name == "lookup"
      assert type(prepared_call) is PreparedToolCall
      assert prepared_call.materialize_input() == {"query": "AAPL"}
      raise park

    monkeypatch.setattr(dispatcher, "dispatch_prepared", parked_dispatch)
    producer = _runner(
      log=producer_log,
      provider=_ScriptedProvider([_tool_turn(tool_id=park.original_tool_call_id)]),
      event_log=events,
      dispatcher=dispatcher,
      lifecycle=lifecycle,
      policy=_policy(lifecycle),
      workspace_dir=tmp_path,
    )
    await producer.run(messages=[{"role": "user", "content": "Run named work"}])
    produced, _ = await producer_log.query(order="asc")
    # Replay the actual durable prefix at the crash boundary into a fresh
    # journal. No terminal, owner, or lifecycle metadata is fabricated.
    path = tmp_path / "crashed" / "session.jsonl"
    crash_log = AgentSessionLog(path)
    for entry in produced:
      crash_log.append_sync(entry.event)
      if entry.event.get("terminal_disposition") == "awaiting_approval":
        break
    before, _ = await crash_log.query(order="asc")
    assert before[-1].event["terminal_disposition"] == "awaiting_approval"
    assert not any(
      entry.event["type"] in {"session_recap", "detach", "skill_result_captured"}
      for entry in before
    )
    assert SkillCompletionWal(path).load() is None
    snapshots: list[tuple[bytes, dict[str, Any], list[dict[str, Any]]]] = []
    for index in range(2):
      reader_lifecycle = TopLevelSkillLifecycleMetadata(
        skill_run_id=f"incomplete-park-reader-{index}",
        skill=lifecycle.skill,
        scope=lifecycle.scope,
        ticker=lifecycle.ticker,
      )
      reader = _runner(
        log=AgentSessionLog(path),
        provider=_ScriptedProvider([]),
        lifecycle=reader_lifecycle,
        policy=_policy(reader_lifecycle),
        workspace_dir=tmp_path,
      )
      try:
        await reader._prepare_run_durable_context(
          [],
          None,
          resume_initial_messages=[],
          top_level_user_input=None,
          selected_content_committed=True,
          runner_id=f"runner_{uuid.uuid4().hex}",
        )
      finally:
        reader._release_write_lease()
      recovered, _ = await AgentSessionLog(path).query(order="asc")
      results = [
        entry.event for entry in recovered
        if entry.event["type"] == "skill_result_captured"
        and entry.event.get("skill_run_id") == lifecycle.skill_run_id
      ]
      assert len(results) == 1
      assert results[0]["outcome"] == "error"
      assert results[0]["exit_code"] == 1
      assert len([
        entry for entry in recovered
        if entry.event["type"] == "interrupted"
        and entry.event.get("skill_run_id") == lifecycle.skill_run_id
        and entry.event.get("recovery_kind") == "top_level_skill_orphan_reconciled"
      ]) == 1
      assert len([
        entry for entry in recovered
        if entry.event["type"] == "tool_call_interrupted"
        and entry.event.get("tool_call_id") == park.original_tool_call_id
      ]) == 1
      wal = SkillCompletionWal(path).load()
      assert wal is not None
      assert wal["record_type"] == "settled"
      assert wal["skill_run_id"] == lifecycle.skill_run_id
      original_records = [
        entry.event for entry in recovered
        if entry.event.get("runner_id") == producer._runner_id
        or entry.event.get("skill_run_id") == lifecycle.skill_run_id
      ]
      snapshots.append((path.read_bytes(), wal, original_records))

    # Each real begin appends its own attach; the recovered original
    # closure and its settled WAL must remain immutable.
    (settled_bytes, settled_wal, settled_records), (later_bytes, later_wal, later_records) = (
      snapshots
    )
    assert later_bytes.startswith(settled_bytes)
    assert later_records == settled_records
    assert later_wal == settled_wal

  _run(case())
